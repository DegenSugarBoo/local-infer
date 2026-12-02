const std = @import("std");
const gguf_mod = @import("gguf.zig");
const metal_mod = @import("metal.zig");
const repack_mod = @import("repack.zig");

const GgufFile = gguf_mod.GgufFile;
const RepackCache = repack_mod.RepackCache;
const MetalBuffer = metal_mod.MetalBuffer;
const MetalLibrary = metal_mod.MetalLibrary;
const MetalPipeline = metal_mod.MetalPipeline;
const MetalResidencySet = metal_mod.MetalResidencySet;
const Device = metal_mod.Device;

const kernels_mvp_src = @embedFile("kernels_mvp.metal");

pub const WeightRef = struct {
    q2_off: u64,
    pq2_qs_off: u64,
    pq2_sc_off: u64,
    has_pq2: bool,
};

pub const AttnLayerOffsets = struct {
    attn_norm: u64,
    attn_q: WeightRef,
    attn_k: WeightRef,
    attn_v: WeightRef,
    attn_q_norm: u64,
    attn_k_norm: u64,
    attn_output: WeightRef,
    post_attn_norm: u64,
    ffn_gate: WeightRef,
    ffn_up: WeightRef,
    ffn_down: WeightRef,
};

pub const GdnLayerOffsets = struct {
    attn_norm: u64,
    attn_qkv: WeightRef,
    attn_gate: WeightRef,
    ssm_alpha: u64,
    ssm_beta: u64,
    ssm_conv1d: u64,
    ssm_dt_bias: u64,
    ssm_a: u64,
    ssm_norm: u64,
    ssm_out: WeightRef,
    post_attn_norm: u64,
    ffn_gate: WeightRef,
    ffn_up: WeightRef,
    ffn_down: WeightRef,
};

pub const Layer = union(enum) {
    attn: struct {
        w: AttnLayerOffsets,
        k_cache: *MetalBuffer,
        v_cache: *MetalBuffer,
    },
    gdn: struct {
        w: GdnLayerOffsets,
        conv_checkpoints: ?*MetalBuffer = null,
        ssm_checkpoints: ?*MetalBuffer = null,
        conv_state: [5]?*MetalBuffer,
        ssm_state: [5]?*MetalBuffer,
    },
};

pub const Q4WeightRef = struct {
    qs_off: u64,
    sc_off: u64,
};

pub const MtpState = struct {
    weights_buf: *MetalBuffer,
    eh_proj: Q4WeightRef,
    attn_q: Q4WeightRef,
    attn_k: Q4WeightRef,
    attn_v: Q4WeightRef,
    attn_output: Q4WeightRef,
    ffn_gate: Q4WeightRef,
    ffn_up: Q4WeightRef,
    ffn_down: Q4WeightRef,
    enorm_off: u64,
    hnorm_off: u64,
    attn_norm_off: u64,
    attn_q_norm_off: u64,
    attn_k_norm_off: u64,
    post_attn_norm_off: u64,
    shared_head_norm_off: u64,
    k_cache: *MetalBuffer,
    v_cache: *MetalBuffer,
    verify_h: *MetalBuffer, // shared [2 * n_embd] f32: [0] = pending_h / acc_h, [1] = cur_h
    // Deferred MTP K/V upkeep: hidden states and tokens of lookup-round positions not yet recorded
    // in the MTP layer's cache. Flushed in one batch before the next MTP-drafted round.
    pend_h: *MetalBuffer, // shared [mtp_pend_cap * n_embd] f32
    pend_toks: *MetalBuffer, // shared [mtp_pend_cap] u32
};

pub const mtp_pend_cap: u32 = 48;

pub const Pipelines = struct {
    embed_q2_0_inv_had: *MetalPipeline,
    rmsnorm_add_f32: *MetalPipeline,
    hadamard_fwd_f32: *MetalPipeline,
    mul_mv_q2_0_f32: *MetalPipeline,
    mul_mv_pq2_vt8_f32: *MetalPipeline,
    mul_mv_pq2_vt8_pair_swiglu_f32: *MetalPipeline,
    mul_mv_f32_f32: *MetalPipeline,
    mul_mv_f32_pair: *MetalPipeline,
    gdn_conv_silu: *MetalPipeline,
    gdn_qk_l2norm: *MetalPipeline,
    gdn_recurrence_norm_gated: *MetalPipeline,
    gdn_norm_gated: *MetalPipeline,
    attn_prep_norm_rope_kv: *MetalPipeline,
    attn_gqa_decode_gated: *MetalPipeline,
    attn_gqa_split_kv: *MetalPipeline,
    attn_gqa_split_merge: *MetalPipeline,
    argmax_stage1: *MetalPipeline,
    argmax_stage2: *MetalPipeline,
    init_kv_bench: *MetalPipeline,
    embed_q2_0_inv_had_batch: *MetalPipeline,
    rmsnorm_add_batch_f32: *MetalPipeline,
    hadamard_fwd_batch_f32: *MetalPipeline,
    hadamard_fwd_batch_dual: *MetalPipeline,
    attn_flash_pipe: *MetalPipeline,
    attn_flash_pv: *MetalPipeline,
    ane_pack_x: *MetalPipeline,
    ane_unpack_y: *MetalPipeline,
    ane_unpack_split2: *MetalPipeline,
    ane_unpack_split3: *MetalPipeline,
    mm_pq2_h64: *MetalPipeline,
    hadamard_fwd_batch_f16: *MetalPipeline,
    pq2_matmul: [4]*MetalPipeline,
    pq2_bm8_bk128: *MetalPipeline,
    lut_ffn_gu: *MetalPipeline,
    lut_ffn_down: *MetalPipeline,
    mul_mm_f32_pair: *MetalPipeline,
    gdn_conv_silu_batch: *MetalPipeline,
    gdn_qk_l2norm_batch: *MetalPipeline,
    gdn_recurrence_batch: *MetalPipeline,
    gdn_norm_gated_batch: *MetalPipeline,
    attn_prep_norm_rope_kv_batch: *MetalPipeline,
    attn_gqa_causal_batch_gated: *MetalPipeline,
    attn_gqa_flash_prefill_gated: *MetalPipeline,
    attn_gqa_flash_prefill_gated_rb2: *MetalPipeline,
    attn_gqa_flash_prefill_gated_rb4: *MetalPipeline,
    attn_cmp_stats: *MetalPipeline,
    mul_mv_t2_pq2_vt8_f32: *MetalPipeline,
    gdn_conv_silu_t2: *MetalPipeline,
    gdn_recurrence_t2: *MetalPipeline,
    mtp_prep_h_batch: *MetalPipeline,
    mtp_concat_rmsnorm: *MetalPipeline,
    silu_mul_f32: *MetalPipeline,
    mul_mv_q4_0_soa: *MetalPipeline,
    mul_mv_q4_0_soa_t2: *MetalPipeline,
    mul_mm_q4_0_soa_simd64: *MetalPipeline,
    attn_gqa_split_kv_t2: *MetalPipeline,
    attn_gqa_split_merge_t2: *MetalPipeline,
    mul_mv_t3_pq2_vt8_f16: *MetalPipeline,
    mul_mv_t4_pq2_vt8_f16: *MetalPipeline,
    mul_mv_t5_pq2_vt8_f16: *MetalPipeline,
    mul_mv_t4r8_pq2_vt8_f16: *MetalPipeline,
    mul_mv_t3r8_pq2_vt8_f16: *MetalPipeline,
    mul_mv_t2r8_pq2_vt8_f16: *MetalPipeline,
    ablate_dir_f32: *MetalPipeline,
    top1_prob_stage1: *MetalPipeline,
    mm_pq2_n128: *MetalPipeline,
    top1_prob_stage2: *MetalPipeline,
    gdn_conv_silu_tN: *MetalPipeline,
    gdn_recurrence_tN: *MetalPipeline,
    attn_gqa_split_kv_tN: *MetalPipeline,
    attn_gqa_split_kv_t3: *MetalPipeline,
    attn_gqa_split_kv_t4: *MetalPipeline,
    attn_gqa_split_kv_t5: *MetalPipeline,

    pub fn init(dev: *const Device, lib: *MetalLibrary) !Pipelines {
        return .{
            .embed_q2_0_inv_had = try dev.createPipeline(lib, "embed_q2_0_inv_had"),
            .rmsnorm_add_f32 = try dev.createPipeline(lib, "rmsnorm_add_f32"),
            .hadamard_fwd_f32 = try dev.createPipeline(lib, "hadamard_fwd_f32"),
            .mul_mv_q2_0_f32 = try dev.createPipeline(lib, "mul_mv_q2_0_f32"),
            .mul_mv_pq2_vt8_f32 = try dev.createPipeline(lib, "mul_mv_pq2_vt8_f32"),
            .mul_mv_pq2_vt8_pair_swiglu_f32 = try dev.createPipeline(lib, "mul_mv_pq2_vt8_pair_swiglu_f32"),
            .mul_mv_f32_f32 = try dev.createPipeline(lib, "mul_mv_f32_f32"),
            .mul_mv_f32_pair = try dev.createPipeline(lib, "mul_mv_f32_pair"),
            .gdn_conv_silu = try dev.createPipeline(lib, "gdn_conv_silu"),
            .gdn_qk_l2norm = try dev.createPipeline(lib, "gdn_qk_l2norm"),
            .gdn_recurrence_norm_gated = try dev.createPipeline(lib, "gdn_recurrence_norm_gated"),
            .gdn_norm_gated = try dev.createPipeline(lib, "gdn_norm_gated"),
            .attn_prep_norm_rope_kv = try dev.createPipeline(lib, "attn_prep_norm_rope_kv"),
            .attn_gqa_decode_gated = try dev.createPipeline(lib, "attn_gqa_decode_gated"),
            .attn_gqa_split_kv = try dev.createPipeline(lib, "attn_gqa_split_kv"),
            .attn_gqa_split_merge = try dev.createPipeline(lib, "attn_gqa_split_merge"),
            .argmax_stage1 = try dev.createPipeline(lib, "argmax_stage1"),
            .argmax_stage2 = try dev.createPipeline(lib, "argmax_stage2"),
            .init_kv_bench = try dev.createPipeline(lib, "init_kv_bench"),
            .embed_q2_0_inv_had_batch = try dev.createPipeline(lib, "embed_q2_0_inv_had_batch"),
            .rmsnorm_add_batch_f32 = try dev.createPipeline(lib, "rmsnorm_add_batch_f32"),
            .hadamard_fwd_batch_f32 = try dev.createPipeline(lib, "hadamard_fwd_batch_f32"),
            .hadamard_fwd_batch_dual = try dev.createPipeline(lib, "hadamard_fwd_batch_dual"),
            .attn_flash_pipe = try dev.createPipeline(lib, "attn_gqa_flash_prefill_pipe_rb2"),
            .attn_flash_pv = try dev.createPipeline(lib, "attn_gqa_flash_prefill_pv64_rb2"),
            .ane_pack_x = try dev.createPipeline(lib, "ane_pack_x"),
            .ane_unpack_y = try dev.createPipeline(lib, "ane_unpack_y"),
            .ane_unpack_split2 = try dev.createPipeline(lib, "ane_unpack_split2"),
            .ane_unpack_split3 = try dev.createPipeline(lib, "ane_unpack_split3"),
            .mm_pq2_h64 = try dev.createPipeline(lib, "mm_pq2_h64"),
            .hadamard_fwd_batch_f16 = try dev.createPipeline(lib, "hadamard_fwd_batch_f16"),
            .pq2_bm8_bk128 = try dev.createPipeline(lib, "mul_mm_pq2_bm8_bk128"),
            .lut_ffn_gu = try dev.createPipeline(lib, "lut_vt8_b_mp8_g16_n4_l1_xf32"),
            .lut_ffn_down = try dev.createPipeline(lib, "lut_vt8_b_mp8_g8_n1_l1_xf32"),
            .pq2_matmul = .{
                try dev.createPipeline(lib, "mul_mm_pq2_vt8_bm8_f32"),
                try dev.createPipeline(lib, "mul_mm_pq2_vt8_bm16_f32"),
                try dev.createPipeline(lib, "mul_mm_pq2_vt8_bm32_f32"),
                try dev.createPipeline(lib, "mul_mm_pq2_vt8_f32"),
            },
            .mul_mm_f32_pair = try dev.createPipeline(lib, "mul_mm_f32_pair"),
            .gdn_conv_silu_batch = try dev.createPipeline(lib, "gdn_conv_silu_batch"),
            .gdn_qk_l2norm_batch = try dev.createPipeline(lib, "gdn_qk_l2norm_batch"),
            .gdn_recurrence_batch = try dev.createPipeline(lib, "gdn_recurrence_batch"),
            .gdn_norm_gated_batch = try dev.createPipeline(lib, "gdn_norm_gated_batch"),
            .attn_prep_norm_rope_kv_batch = try dev.createPipeline(lib, "attn_prep_norm_rope_kv_batch"),
            .attn_gqa_causal_batch_gated = try dev.createPipeline(lib, "attn_gqa_causal_batch_gated"),
            .attn_gqa_flash_prefill_gated = try dev.createPipeline(lib, "attn_gqa_flash_prefill_gated"),
            .attn_gqa_flash_prefill_gated_rb2 = try dev.createPipeline(lib, "attn_gqa_flash_prefill_gated_rb2"),
            .attn_gqa_flash_prefill_gated_rb4 = try dev.createPipeline(lib, "attn_gqa_flash_prefill_gated_rb4"),
            .attn_cmp_stats = try dev.createPipeline(lib, "attn_cmp_stats"),
            .mul_mv_t2_pq2_vt8_f32 = try dev.createPipeline(lib, "mul_mv_t2_pq2_vt8_f32"),
            .gdn_conv_silu_t2 = try dev.createPipeline(lib, "gdn_conv_silu_t2"),
            .gdn_recurrence_t2 = try dev.createPipeline(lib, "gdn_recurrence_t2"),
            .mtp_prep_h_batch = try dev.createPipeline(lib, "mtp_prep_h_batch"),
            .mtp_concat_rmsnorm = try dev.createPipeline(lib, "mtp_concat_rmsnorm"),
            .silu_mul_f32 = try dev.createPipeline(lib, "silu_mul_f32"),
            .mul_mv_q4_0_soa = try dev.createPipeline(lib, "mul_mv_q4_0_soa"),
            .mul_mv_q4_0_soa_t2 = try dev.createPipeline(lib, "mul_mv_q4_0_soa_t2"),
            .mul_mm_q4_0_soa_simd64 = try dev.createPipeline(lib, "mul_mm_q4_0_soa_simd64"),
            .attn_gqa_split_kv_t2 = try dev.createPipeline(lib, "attn_gqa_split_kv_t2"),
            .attn_gqa_split_merge_t2 = try dev.createPipeline(lib, "attn_gqa_split_merge_t2"),
            .mul_mv_t3_pq2_vt8_f16 = try dev.createPipeline(lib, "mul_mv_t3_pq2_vt8_f16"),
            .mul_mv_t4_pq2_vt8_f16 = try dev.createPipeline(lib, "mul_mv_t4_pq2_vt8_f16"),
            .mul_mv_t5_pq2_vt8_f16 = try dev.createPipeline(lib, "mul_mv_t5_pq2_vt8_f16"),
            .mul_mv_t4r8_pq2_vt8_f16 = try dev.createPipeline(lib, "mul_mv_t4r8_pq2_vt8_f16"),
            .mul_mv_t3r8_pq2_vt8_f16 = try dev.createPipeline(lib, "mul_mv_t3r8_pq2_vt8_f16"),
            .mul_mv_t2r8_pq2_vt8_f16 = try dev.createPipeline(lib, "mul_mv_t2r8_pq2_vt8_f16"),
            .ablate_dir_f32 = try dev.createPipeline(lib, "ablate_dir_f32"),
            .top1_prob_stage1 = try dev.createPipeline(lib, "top1_prob_stage1"),
            .mm_pq2_n128 = try dev.createPipeline(lib, "mm_pq2_n128_k32"),
            .top1_prob_stage2 = try dev.createPipeline(lib, "top1_prob_stage2"),
            .gdn_conv_silu_tN = try dev.createPipeline(lib, "gdn_conv_silu_tN"),
            .gdn_recurrence_tN = try dev.createPipeline(lib, "gdn_recurrence_tN"),
            .attn_gqa_split_kv_tN = try dev.createPipeline(lib, "attn_gqa_split_kv_tN"),
            .attn_gqa_split_kv_t3 = try dev.createPipeline(lib, "attn_gqa_split_kv_t3"),
            .attn_gqa_split_kv_t4 = try dev.createPipeline(lib, "attn_gqa_split_kv_t4"),
            .attn_gqa_split_kv_t5 = try dev.createPipeline(lib, "attn_gqa_split_kv_t5"),
        };
    }

    pub fn deinit(self: *const Pipelines) void {
        metal_mod.metal_pipeline_destroy(self.embed_q2_0_inv_had);
        metal_mod.metal_pipeline_destroy(self.rmsnorm_add_f32);
        metal_mod.metal_pipeline_destroy(self.hadamard_fwd_f32);
        metal_mod.metal_pipeline_destroy(self.mul_mv_q2_0_f32);
        metal_mod.metal_pipeline_destroy(self.mul_mv_pq2_vt8_f32);
        metal_mod.metal_pipeline_destroy(self.mul_mv_pq2_vt8_pair_swiglu_f32);
        metal_mod.metal_pipeline_destroy(self.mul_mv_f32_f32);
        metal_mod.metal_pipeline_destroy(self.mul_mv_f32_pair);
        metal_mod.metal_pipeline_destroy(self.gdn_conv_silu);
        metal_mod.metal_pipeline_destroy(self.gdn_qk_l2norm);
        metal_mod.metal_pipeline_destroy(self.gdn_recurrence_norm_gated);
        metal_mod.metal_pipeline_destroy(self.gdn_norm_gated);
        metal_mod.metal_pipeline_destroy(self.attn_prep_norm_rope_kv);
        metal_mod.metal_pipeline_destroy(self.attn_gqa_decode_gated);
        metal_mod.metal_pipeline_destroy(self.attn_gqa_split_kv);
        metal_mod.metal_pipeline_destroy(self.attn_gqa_split_merge);
        metal_mod.metal_pipeline_destroy(self.argmax_stage1);
        metal_mod.metal_pipeline_destroy(self.argmax_stage2);
        metal_mod.metal_pipeline_destroy(self.init_kv_bench);
        metal_mod.metal_pipeline_destroy(self.embed_q2_0_inv_had_batch);
        metal_mod.metal_pipeline_destroy(self.rmsnorm_add_batch_f32);
        metal_mod.metal_pipeline_destroy(self.hadamard_fwd_batch_f32);
        metal_mod.metal_pipeline_destroy(self.hadamard_fwd_batch_dual);
        metal_mod.metal_pipeline_destroy(self.attn_flash_pipe);
        metal_mod.metal_pipeline_destroy(self.attn_flash_pv);
        metal_mod.metal_pipeline_destroy(self.ane_pack_x);
        metal_mod.metal_pipeline_destroy(self.ane_unpack_y);
        metal_mod.metal_pipeline_destroy(self.ane_unpack_split2);
        metal_mod.metal_pipeline_destroy(self.ane_unpack_split3);
        metal_mod.metal_pipeline_destroy(self.mm_pq2_h64);
        metal_mod.metal_pipeline_destroy(self.hadamard_fwd_batch_f16);
        metal_mod.metal_pipeline_destroy(self.pq2_bm8_bk128);
        metal_mod.metal_pipeline_destroy(self.lut_ffn_gu);
        metal_mod.metal_pipeline_destroy(self.lut_ffn_down);
        for (self.pq2_matmul) |pipe| metal_mod.metal_pipeline_destroy(pipe);
        metal_mod.metal_pipeline_destroy(self.mul_mm_f32_pair);
        metal_mod.metal_pipeline_destroy(self.gdn_conv_silu_batch);
        metal_mod.metal_pipeline_destroy(self.gdn_qk_l2norm_batch);
        metal_mod.metal_pipeline_destroy(self.gdn_recurrence_batch);
        metal_mod.metal_pipeline_destroy(self.gdn_norm_gated_batch);
        metal_mod.metal_pipeline_destroy(self.attn_prep_norm_rope_kv_batch);
        metal_mod.metal_pipeline_destroy(self.attn_gqa_causal_batch_gated);
        metal_mod.metal_pipeline_destroy(self.attn_gqa_flash_prefill_gated);
        metal_mod.metal_pipeline_destroy(self.attn_gqa_flash_prefill_gated_rb2);
        metal_mod.metal_pipeline_destroy(self.attn_gqa_flash_prefill_gated_rb4);
        metal_mod.metal_pipeline_destroy(self.attn_cmp_stats);
        metal_mod.metal_pipeline_destroy(self.mul_mv_t2_pq2_vt8_f32);
        metal_mod.metal_pipeline_destroy(self.gdn_conv_silu_t2);
        metal_mod.metal_pipeline_destroy(self.gdn_recurrence_t2);
        metal_mod.metal_pipeline_destroy(self.mtp_prep_h_batch);
        metal_mod.metal_pipeline_destroy(self.mtp_concat_rmsnorm);
        metal_mod.metal_pipeline_destroy(self.silu_mul_f32);
        metal_mod.metal_pipeline_destroy(self.mul_mv_q4_0_soa);
        metal_mod.metal_pipeline_destroy(self.mul_mv_q4_0_soa_t2);
        metal_mod.metal_pipeline_destroy(self.mul_mm_q4_0_soa_simd64);
        metal_mod.metal_pipeline_destroy(self.attn_gqa_split_kv_t2);
        metal_mod.metal_pipeline_destroy(self.attn_gqa_split_merge_t2);
        metal_mod.metal_pipeline_destroy(self.mul_mv_t3_pq2_vt8_f16);
        metal_mod.metal_pipeline_destroy(self.mul_mv_t4_pq2_vt8_f16);
        metal_mod.metal_pipeline_destroy(self.mul_mv_t5_pq2_vt8_f16);
        metal_mod.metal_pipeline_destroy(self.mul_mv_t4r8_pq2_vt8_f16);
        metal_mod.metal_pipeline_destroy(self.mul_mv_t3r8_pq2_vt8_f16);
        metal_mod.metal_pipeline_destroy(self.mul_mv_t2r8_pq2_vt8_f16);
        metal_mod.metal_pipeline_destroy(self.ablate_dir_f32);
        metal_mod.metal_pipeline_destroy(self.top1_prob_stage1);
        metal_mod.metal_pipeline_destroy(self.mm_pq2_n128);
        metal_mod.metal_pipeline_destroy(self.top1_prob_stage2);
        metal_mod.metal_pipeline_destroy(self.gdn_conv_silu_tN);
        metal_mod.metal_pipeline_destroy(self.gdn_recurrence_tN);
        metal_mod.metal_pipeline_destroy(self.attn_gqa_split_kv_tN);
        metal_mod.metal_pipeline_destroy(self.attn_gqa_split_kv_t3);
        metal_mod.metal_pipeline_destroy(self.attn_gqa_split_kv_t4);
        metal_mod.metal_pipeline_destroy(self.attn_gqa_split_kv_t5);
    }
};

/// prefill attention: 0 = flash 8-row tile (default), 1 = old naive kernel, 2 = skip (timing only), 4 = flash 16-row tile, 5 = flash 32-row tile
fn aneNowNs() i128 {
    var ts: std.c.timespec = undefined;
    _ = std.c.clock_gettime(.MONOTONIC, &ts);
    return @as(i128, ts.sec) * 1_000_000_000 + @as(i128, ts.nsec);
}

pub var attn_mode: u32 = 7; // 7 = 64-key tiles, K staged, V from device (fa_pv);  6 = pipelined flash prefill rb2 (QK of tile t+1 interleaved with PV of tile t, lazy rescale); 4 = rb2, 0 = rb1
/// Profiling only: bitmask of stage groups to skip in stepPrefillBatch (output is garbage when set).
pub var t4r8_enabled: bool = true; // LOCAL_INFER_NO_T4R8=1 disables (A/B)
pub var prof_skip: u32 = 0;
/// Profiling only: skip mask for stepToken / stepVerifyN stage groups (1 gdn_proj, 2 attn_proj,
/// 4 ffn_gate_up, 8 ffn_down, 16 lm_head, 32 attn_core, 64 gdn_core, 128 norms+hadamard).
pub var prof_skip2: u32 = 0;
inline fn sk2(bit: u32) bool {
    return prof_skip2 & bit != 0;
}
inline fn sk(bit: u32) bool {
    return prof_skip & bit != 0;
}
/// debug: also run the old kernel and print diff stats vs the flash output (per attention layer)
pub var attn_compare: bool = false;
pub var dump_logits: bool = false;

pub var mm_n128_off: bool = false;
/// f16-activation prefill GEMM (mm_pq2_h64). LOCAL_INFER_MMH16=0 turns it off (A/B).
pub var mm_h16: bool = true;
/// The buffer whose f16 copy is in p_x16 (set by the last dual-output batched Hadamard; cleared
/// by any batched matmul that writes it). The f16 GEMM runs only when its input is this buffer.
var x16_src: ?*MetalBuffer = null;
/// Prefill chunk capacity (rows). 256-row chunks keep the GPU fed on the N=n_embd matmuls
/// (9B down/out: 2.05 TFLOPS at 64 rows, 2.74 at 256). LOCAL_INFER_PCHUNK=64|128|192|256 overrides.
pub const prefill_bm: u32 = 512;
fn prefillChunk() usize {
    if (std.c.getenv("LOCAL_INFER_PCHUNK")) |p| {
        const v = std.fmt.parseInt(usize, std.mem.span(p), 10) catch return 256;
        if (v >= 1 and v <= prefill_bm) return v;
    }
    return 256;
}

pub const BonsaiModel = struct {
    wide_bk128: bool = false,
    wide_attn: bool = false,
    lut_ffn: bool = false,
    alloc: std.mem.Allocator,
    dev: Device,
    lib: *MetalLibrary,
    pipes: Pipelines,
    max_ctx: u32,
    hparams: gguf_mod.ModelHparams,
    use_pq2: bool,

    /// Refusal-direction ablation (LOCAL_INFER_ABLATE=<5120 x f32 file>): unit direction, alpha.
    ablate_dir: ?*MetalBuffer = null,
    ablate_alpha: f32 = 1.0,
    weights_buf: *MetalBuffer,
    pq2_buf: ?*MetalBuffer,
    residency: ?*MetalResidencySet,
    token_embd_off: u64,
    output_norm_off: u64,
    output_w: WeightRef,

    signs_buf: *MetalBuffer,
    sign_5120_off: u64 = 0,
    sign_6144_off: u64,
    sign_17408_off: u64,

    hidden: *MetalBuffer,
    x_norm: *MetalBuffer,
    x_had: *MetalBuffer,
    buf_a: *MetalBuffer,
    buf_b: *MetalBuffer,
    buf_c: *MetalBuffer,
    buf_d: *MetalBuffer,
    buf_alpha: *MetalBuffer,
    buf_beta: *MetalBuffer,
    attn_split_buf: *MetalBuffer,
    proj_out: *MetalBuffer,
    logits: *MetalBuffer,
    argmax_part: *MetalBuffer,
    argmax_out: *MetalBuffer,
    draft_prob: *MetalBuffer, // softmax prob of each MTP draft (slot = draft index)

    // Batched prefill scratch (B <= 32, ~9.8 MB)
    p_toks: *MetalBuffer,
    p_hidden: *MetalBuffer,
    p_x16: *MetalBuffer,
    p_xnorm: *MetalBuffer,
    p_xhad: *MetalBuffer,
    p_a: *MetalBuffer,
    p_b: *MetalBuffer,
    p_c: *MetalBuffer,
    p_d: *MetalBuffer,
    cmp_d: *MetalBuffer,
    cmp_stats: *MetalBuffer,
    p_alpha: *MetalBuffer,
    p_beta: *MetalBuffer,
    p_proj: *MetalBuffer,

    layers: []Layer,
    gdn_buf_idx: u2 = 0,
    gdn_slots: u32 = 1,
    mtp: ?MtpState = null,
    mtp_pend_n: u32 = 0,
    mtp_pend_start: u32 = 0,
    all_bufs: std.ArrayList(*MetalBuffer),

    /// ANE FFN co-processor (LOCAL_INFER_ANE=<dir of ffn_L<i>_T128.mlmodelc>): on full prefill chunks the
    /// GPU runs the FFN of rows [0, m - ane_rows) while the ANE runs rows [m - ane_rows, m).
    ane_models: [64]?*anyopaque = @splat(null),
    ane_proj_models: [64]?*anyopaque = @splat(null),
    ane_on: bool = false,
    ane_proj_on: bool = false,
    ane_rows: u32 = 128,
    p_ane_x: ?*MetalBuffer = null,
    p_ane_y: ?*MetalBuffer = null,
    p_ane_proj_y: ?*MetalBuffer = null,
    ane_ms: f64 = 0, // wall ms the CPU spent in ANE predictions (stats)

    pub fn initAne(self: *BonsaiModel, dir: []const u8) !void {
        const hp = self.hparams;
        if (self.layers.len > self.ane_models.len) return;
        const pc: u32 = @intCast(prefillChunk());
        if (std.c.getenv("LOCAL_INFER_ANE_ROWS")) |p| {
            const v = std.fmt.parseInt(u32, std.mem.span(p), 10) catch self.ane_rows;
            if (v >= 128 and v <= pc and v % 128 == 0) self.ane_rows = v;
        }
        if (self.ane_rows > pc) self.ane_rows = (pc / 128) * 128;
        if (self.ane_rows == 0) return;
        var pbuf: [1024]u8 = undefined;
        const t0 = aneNowNs();
        for (0..self.layers.len) |li| {
            const path = try std.fmt.bufPrintSentinel(&pbuf, "{s}/ffn_L{d}_T128.mlmodelc", .{ dir, li }, 0);
            self.ane_models[li] = metal_mod.ane_model_load(path.ptr) orelse {
                std.debug.print("[ane] missing or bad {s}; ANE FFN disabled\n", .{path});
                self.deinitAne();
                return;
            };
        }
        const bytes = @as(usize, hp.n_embd) * self.ane_rows * 2;
        inline for (.{ &self.p_ane_x, &self.p_ane_y }) |pb| {
            const b = try self.dev.allocShared(bytes);
            try self.all_bufs.append(self.alloc, b);
            pb.* = b;
        }
        self.ane_on = true;
        std.debug.print("[ane] {d} FFN models loaded in {d} ms ({d} of {d} prefill rows per chunk on the ANE)\n", .{ self.layers.len, @divTrunc(aneNowNs() - t0, 1_000_000), self.ane_rows, pc });

        const no_proj = if (std.c.getenv("LOCAL_INFER_NO_ANE_PROJ")) |p| p[0] == '1' else false;
        if (!no_proj) {
            const tp0 = aneNowNs();
            var all_proj = true;
            for (0..self.layers.len) |li| {
                const path = try std.fmt.bufPrintSentinel(&pbuf, "{s}/proj_L{d}_T128.mlmodelc", .{ dir, li }, 0);
                self.ane_proj_models[li] = metal_mod.ane_model_load(path.ptr) orelse {
                    all_proj = false;
                    break;
                };
            }
            if (all_proj) {
                const conv_dim = hp.ssm_n_group * hp.ssm_d_state * 2 + hp.ssm_d_inner;
                const c_max = @max(conv_dim + hp.ssm_d_inner, hp.n_head * hp.head_dim * 2 + hp.n_head_kv * hp.head_dim * 2);
                const pbytes = @as(usize, c_max) * self.ane_rows * 2;
                const b = try self.dev.allocShared(pbytes);
                try self.all_bufs.append(self.alloc, b);
                self.p_ane_proj_y = b;
                self.ane_proj_on = true;
                std.debug.print("[ane] {d} proj models loaded in {d} ms\n", .{ self.layers.len, @divTrunc(aneNowNs() - tp0, 1_000_000) });
            } else {
                for (&self.ane_proj_models) |*mp| if (mp.*) |mm| {
                    metal_mod.ane_model_free(mm);
                    mp.* = null;
                };
            }
        }
    }

    fn deinitAne(self: *BonsaiModel) void {
        for (&self.ane_models) |*mp| if (mp.*) |mm| {
            metal_mod.ane_model_free(mm);
            mp.* = null;
        };
        for (&self.ane_proj_models) |*mp| if (mp.*) |mm| {
            metal_mod.ane_model_free(mm);
            mp.* = null;
        };
        self.ane_on = false;
        self.ane_proj_on = false;
    }

    fn makeWeightRef(gguf: *const GgufFile, cache: ?*const RepackCache, name: []const u8) !WeightRef {
        const ti = try gguf.getTensor(name);
        const q2_off = gguf.tensorOffsetInFile(ti);
        if (cache) |rc| {
            if (rc.get(name)) |e| {
                return .{ .q2_off = q2_off, .pq2_qs_off = e.qs_offset, .pq2_sc_off = e.sc_offset, .has_pq2 = true };
            }
        }
        return .{ .q2_off = q2_off, .pq2_qs_off = 0, .pq2_sc_off = 0, .has_pq2 = false };
    }

    fn layerWeightRef(gguf: *const GgufFile, cache: ?*const RepackCache, buf: *[96]u8, layer: u32, suffix: []const u8) !WeightRef {
        const name = std.fmt.bufPrint(buf, "blk.{d}.{s}", .{ layer, suffix }) catch unreachable;
        return makeWeightRef(gguf, cache, name);
    }

    pub fn init(alloc: std.mem.Allocator, dev: Device, gguf: *const GgufFile, cache: ?*const RepackCache, max_ctx: u32, mtp_path: ?[]const u8, mtp_max_drafts: u32, no_residency_set: bool, lookup_width: u32, io: std.Io) !BonsaiModel {
        const hp = gguf.hparams;
        // Model shape constants for the kernels (27B literals before the 9B port; every value
        // here equals the old literal for Bonsai 2.5 27B, so its kernels compile unchanged).
        const gqa = hp.n_head / hp.n_head_kv;
        if (gqa % 2 != 0 or hp.ssm_dt_rank % hp.ssm_n_group != 0 or
            (hp.hadamard_block_size != 1024 and hp.hadamard_block_size != 4096)) return error.UnsupportedModelShape;
        const prelude = try std.fmt.allocPrint(alloc,
            \\#define N_EMBD {d}u
            \\#define N_FF {d}u
            \\#define D_INNER {d}u
            \\#define Q_DIM {d}u
            \\#define N_HEAD {d}u
            \\#define N_HEAD_KV {d}u
            \\#define KV_DIM {d}u
            \\#define GQA {d}u
            \\#define KV_ROWS {d}u
            \\#define N_VH {d}u
            \\#define N_KH {d}u
            \\#define VH_PER_KH {d}u
            \\#define GDN_KOFF {d}u
            \\#define GDN_VOFF {d}u
            \\#define HAD_BLK {d}
            \\
        , .{
            hp.n_embd,                            hp.n_ff,                 hp.ssm_d_inner,
            hp.n_head * hp.head_dim,              hp.n_head,               hp.n_head_kv,
            hp.n_head_kv * hp.head_dim,           gqa,                     gqa / 2,
            hp.ssm_dt_rank,                       hp.ssm_n_group,          hp.ssm_dt_rank / hp.ssm_n_group,
            hp.ssm_n_group * hp.ssm_d_state,      2 * hp.ssm_n_group * hp.ssm_d_state, hp.hadamard_block_size,
        });
        defer alloc.free(prelude);
        const ksrc = try std.mem.concat(alloc, u8, &.{ prelude, kernels_mvp_src });
        defer alloc.free(ksrc);
        const lib = try dev.compileLibrary(ksrc, true);
        errdefer metal_mod.metal_library_destroy(lib);
        const pipes = try Pipelines.init(&dev, lib);
        errdefer pipes.deinit();

        const mkShared = struct {
            fn f(d: *const Device, a: std.mem.Allocator, list: *std.ArrayList(*MetalBuffer), bytes: usize) !*MetalBuffer {
                const b = try d.allocShared(bytes);
                @memset(@as([*]u8, @ptrCast(metal_mod.metal_buffer_contents(b).?))[0..bytes], 0);
                try list.append(a, b);
                return b;
            }
        }.f;

        const mkPrivate = struct {
            fn f(d: *const Device, a: std.mem.Allocator, list: *std.ArrayList(*MetalBuffer), bytes: usize) !*MetalBuffer {
                const b = try d.allocPrivate(bytes);
                try list.append(a, b);
                return b;
            }
        }.f;

        var all_bufs: std.ArrayList(*MetalBuffer) = .empty;
        errdefer {
            for (all_bufs.items) |b| metal_mod.metal_buffer_destroy(b);
            all_bufs.deinit(alloc);
        }

        // Map ONLY the active weight buffer(s) into Metal (`< 7.3 GB` total!) so we stay well below 10.67 GiB WorkingSet.
        var weights_buf: *MetalBuffer = undefined;
        var pq2_buf: ?*MetalBuffer = null;
        var gguf_aux_offsets: std.StringHashMapUnmanaged(u64) = .empty;
        defer gguf_aux_offsets.deinit(alloc);

        if (cache) |rc| {
            const aligned_cache_sz = std.mem.alignForward(usize, rc.file_size, 16384);
            const pb = try dev.wrapNoCopy(rc.mmapPtrMut(), aligned_cache_sz);
            try all_bufs.append(alloc, pb);
            pq2_buf = pb;

            // Pack all F32 tensors + token_embd.weight into one compact ~463 MB shared Metal buffer
            var aux_total: u64 = 0;
            for (gguf.tensor_list) |t| {
                if (t.dtype != .q2_0 or std.mem.eql(u8, t.name, "token_embd.weight")) {
                    aux_total = std.mem.alignForward(u64, aux_total + t.n_bytes, 32);
                }
            }
            const ab = try mkShared(&dev, alloc, &all_bufs, @intCast(aux_total));
            const ab_ptr: [*]u8 = @ptrCast(metal_mod.metal_buffer_contents(ab).?);
            try gguf_aux_offsets.ensureTotalCapacity(alloc, @intCast(gguf.tensor_list.len));
            var cur_aux: u64 = 0;
            for (gguf.tensor_list) |t| {
                if (t.dtype != .q2_0 or std.mem.eql(u8, t.name, "token_embd.weight")) {
                    const dst_slice = ab_ptr[@intCast(cur_aux)..][0..@intCast(t.n_bytes)];
                    @memcpy(dst_slice, gguf.tensorBytes(t));
                    gguf_aux_offsets.putAssumeCapacity(t.name, cur_aux);
                    cur_aux = std.mem.alignForward(u64, cur_aux + t.n_bytes, 32);
                }
            }
            weights_buf = ab;
        } else {
            const aligned_file_sz = std.mem.alignForward(usize, gguf.file_size, 16384);
            weights_buf = try dev.wrapNoCopy(gguf.mmapPtrMut(), aligned_file_sz);
            try all_bufs.append(alloc, weights_buf);
        }

        const auxOff = struct {
            fn f(g: *const GgufFile, map: *const std.StringHashMapUnmanaged(u64), name: []const u8) !u64 {
                if (map.get(name)) |o| return o;
                return g.tensorOffsetInFile(try g.getTensor(name));
            }
            fn layer(g: *const GgufFile, map: *const std.StringHashMapUnmanaged(u64), buf: *[96]u8, l: u32, suffix: []const u8) !u64 {
                const name = std.fmt.bufPrint(buf, "blk.{d}.{s}", .{ l, suffix }) catch unreachable;
                return f(g, map, name);
            }
        };

        const n_signs = hp.n_embd + hp.ssm_d_inner + hp.n_ff;
        const signs_buf = try mkShared(&dev, alloc, &all_bufs, n_signs * 4);
        const signs_slice = Device.contentsSlice(f32, signs_buf, n_signs);
        @memcpy(signs_slice[0..hp.n_embd], gguf.sign_5120);
        @memcpy(signs_slice[hp.n_embd..][0..hp.ssm_d_inner], gguf.sign_6144);
        @memcpy(signs_slice[hp.n_embd + hp.ssm_d_inner ..][0..hp.n_ff], gguf.sign_17408);

        const hidden = try mkShared(&dev, alloc, &all_bufs, hp.n_embd * 4);
        const x_norm = try mkShared(&dev, alloc, &all_bufs, hp.n_embd * 4);
        const x_had = try mkShared(&dev, alloc, &all_bufs, hp.n_embd * 4);
        const buf_a = try mkShared(&dev, alloc, &all_bufs, hp.n_ff * 4);
        const buf_b = try mkShared(&dev, alloc, &all_bufs, hp.n_ff * 4);
        const buf_c = try mkShared(&dev, alloc, &all_bufs, hp.n_ff * 4);
        const buf_d = try mkShared(&dev, alloc, &all_bufs, hp.ssm_d_inner * 4);
        const buf_alpha = try mkShared(&dev, alloc, &all_bufs, hp.ssm_dt_rank * 4);
        const buf_beta = try mkShared(&dev, alloc, &all_bufs, hp.ssm_dt_rank * 4);
        const n_mtp_slots: usize = if (mtp_path != null) @min(5, mtp_max_drafts + 1) else 1;
        const n_logits_slots: usize = @max(n_mtp_slots, lookup_width);
        const gdn_slots: u32 = @intCast(n_mtp_slots);
        const attn_split_buf = try mkPrivate(&dev, alloc, &all_bufs, n_logits_slots * hp.n_head * 32 * (hp.head_dim + 2) * 4);
        const proj_out = try mkShared(&dev, alloc, &all_bufs, hp.n_embd * 4);
        const logits = try mkShared(&dev, alloc, &all_bufs, n_logits_slots * hp.n_vocab * 4);
        const argmax_part = try mkShared(&dev, alloc, &all_bufs, n_logits_slots * 256 * 8);
        const argmax_out = try mkShared(&dev, alloc, &all_bufs, @max(16, n_logits_slots * 4));
        const draft_prob = try mkShared(&dev, alloc, &all_bufs, 64);

        const bm: usize = prefillChunk();
        const p_toks = try mkShared(&dev, alloc, &all_bufs, bm * 4);
        const p_hidden = try mkPrivate(&dev, alloc, &all_bufs, bm * hp.n_embd * 4);
        const p_xnorm = try mkPrivate(&dev, alloc, &all_bufs, bm * hp.n_embd * 4);
        const p_xhad = try mkPrivate(&dev, alloc, &all_bufs, bm * hp.n_embd * 4);
        const p_a = try mkPrivate(&dev, alloc, &all_bufs, bm * hp.n_ff * 4);
        const p_b = try mkPrivate(&dev, alloc, &all_bufs, bm * hp.n_ff * 4);
        const p_c = try mkPrivate(&dev, alloc, &all_bufs, bm * hp.n_ff * 4);
        const p_d = try mkPrivate(&dev, alloc, &all_bufs, bm * hp.ssm_d_inner * 4);
        const cmp_d = try mkPrivate(&dev, alloc, &all_bufs, bm * hp.ssm_d_inner * 4);
        const cmp_stats = try mkShared(&dev, alloc, &all_bufs, 64);
        const p_alpha = try mkPrivate(&dev, alloc, &all_bufs, bm * hp.ssm_dt_rank * 4);
        const p_beta = try mkPrivate(&dev, alloc, &all_bufs, bm * hp.ssm_dt_rank * 4);
        const p_proj = try mkPrivate(&dev, alloc, &all_bufs, bm * hp.n_embd * 4);
        const p_x16 = try mkPrivate(&dev, alloc, &all_bufs, bm * @max(hp.n_ff, hp.ssm_d_inner) * 2);

        if (std.c.getenv("LOCAL_INFER_NO_T4R8") != null) t4r8_enabled = false;
        var ablate_dir: ?*MetalBuffer = null;
        var ablate_alpha: f32 = 1.0;
        if (std.c.getenv("LOCAL_INFER_ABLATE")) |ap| {
            if (std.c.getenv("LOCAL_INFER_ABLATE_ALPHA")) |aa| ablate_alpha = std.fmt.parseFloat(f32, std.mem.span(aa)) catch 1.0;
            const fd = std.c.open(ap, .{ .ACCMODE = .RDONLY });
            if (fd < 0) return error.AblateFileOpen;
            defer _ = std.c.close(fd);
            const ab = try mkShared(&dev, alloc, &all_bufs, hp.n_embd * 4);
            const dst = Device.contentsSlice(f32, ab, hp.n_embd);
            const bytes = std.mem.sliceAsBytes(dst);
            var got: usize = 0;
            while (got < bytes.len) {
                const r = std.c.read(fd, bytes[got..].ptr, bytes.len - got);
                if (r <= 0) return error.AblateFileShort;
                got += @intCast(r);
            }
            var nrm: f64 = 0;
            for (dst) |v| nrm += @as(f64, v) * v;
            const inv: f32 = @floatCast(1.0 / @sqrt(@max(nrm, 1e-24)));
            for (dst) |*v| v.* *= inv;
            ablate_dir = ab;
            std.debug.print("[local-infer] refusal ablation on: alpha {d:.2}, |d| was {d:.4}\n", .{ ablate_alpha, @sqrt(nrm) });
        }
        const conv_dim = hp.ssm_n_group * hp.ssm_d_state * 2 + hp.ssm_d_inner;
        // Slice test mode: LOCAL_INFER_LAYERS=N builds and runs only the first N layers,
        // so only their weight pages and KV become resident. Outputs are not meaningful
        // tokens; use it to time and A/B-compare kernels on real weights cheaply.
        const n_active: u32 = blk: {
            if (std.c.getenv("LOCAL_INFER_LAYERS")) |p| {
                const v = std.fmt.parseInt(u32, std.mem.span(p), 10) catch break :blk hp.n_layers;
                if (v >= 1 and v < hp.n_layers) {
                    std.debug.print("[slice] running only the first {d} of {d} layers\n", .{ v, hp.n_layers });
                    break :blk v;
                }
            }
            break :blk hp.n_layers;
        };
        const layers = try alloc.alloc(Layer, n_active);
        errdefer alloc.free(layers);

        var name_buf: [96]u8 = undefined;
        for (0..n_active) |li| {
            const l: u32 = @intCast(li);
            const is_full = ((l + 1) % hp.full_attn_interval) == 0;
            if (is_full) {
                const kv_bytes = (@as(usize, max_ctx) + 64) / 64 * 64 * hp.n_head_kv * hp.head_dim * 2;
                const kc = try mkPrivate(&dev, alloc, &all_bufs, kv_bytes);
                const vc = try mkPrivate(&dev, alloc, &all_bufs, kv_bytes);
                // 64-key flash tiles read V rows past kmax (P=0 there): keep them finite.
                _ = metal_mod.metal_blit_fill(dev.ctx, kc, 0, kv_bytes, 0);
                _ = metal_mod.metal_blit_fill(dev.ctx, vc, 0, kv_bytes, 0);
                layers[li] = .{ .attn = .{
                    .w = .{
                        .attn_norm = try auxOff.layer(gguf, &gguf_aux_offsets, &name_buf, l, "attn_norm.weight"),
                        .attn_q = try layerWeightRef(gguf, cache, &name_buf, l, "attn_q.weight"),
                        .attn_k = try layerWeightRef(gguf, cache, &name_buf, l, "attn_k.weight"),
                        .attn_v = try layerWeightRef(gguf, cache, &name_buf, l, "attn_v.weight"),
                        .attn_q_norm = try auxOff.layer(gguf, &gguf_aux_offsets, &name_buf, l, "attn_q_norm.weight"),
                        .attn_k_norm = try auxOff.layer(gguf, &gguf_aux_offsets, &name_buf, l, "attn_k_norm.weight"),
                        .attn_output = try layerWeightRef(gguf, cache, &name_buf, l, "attn_output.weight"),
                        .post_attn_norm = try auxOff.layer(gguf, &gguf_aux_offsets, &name_buf, l, "post_attention_norm.weight"),
                        .ffn_gate = try layerWeightRef(gguf, cache, &name_buf, l, "ffn_gate.weight"),
                        .ffn_up = try layerWeightRef(gguf, cache, &name_buf, l, "ffn_up.weight"),
                        .ffn_down = try layerWeightRef(gguf, cache, &name_buf, l, "ffn_down.weight"),
                    },
                    .k_cache = kc,
                    .v_cache = vc,
                } };
            } else {
                var cs_arr: [5]?*MetalBuffer = .{ null, null, null, null, null };
                var ss_arr: [5]?*MetalBuffer = .{ null, null, null, null, null };
                for (0..gdn_slots) |bi| {
                    cs_arr[bi] = try mkShared(&dev, alloc, &all_bufs, conv_dim * 16);
                    ss_arr[bi] = try mkShared(&dev, alloc, &all_bufs, hp.ssm_dt_rank * hp.ssm_d_state * hp.ssm_d_state * 2);
                }
                layers[li] = .{ .gdn = .{
                    .w = .{
                        .attn_norm = try auxOff.layer(gguf, &gguf_aux_offsets, &name_buf, l, "attn_norm.weight"),
                        .attn_qkv = try layerWeightRef(gguf, cache, &name_buf, l, "attn_qkv.weight"),
                        .attn_gate = try layerWeightRef(gguf, cache, &name_buf, l, "attn_gate.weight"),
                        .ssm_alpha = try auxOff.layer(gguf, &gguf_aux_offsets, &name_buf, l, "ssm_alpha.weight"),
                        .ssm_beta = try auxOff.layer(gguf, &gguf_aux_offsets, &name_buf, l, "ssm_beta.weight"),
                        .ssm_conv1d = try auxOff.layer(gguf, &gguf_aux_offsets, &name_buf, l, "ssm_conv1d.weight"),
                        .ssm_dt_bias = try auxOff.layer(gguf, &gguf_aux_offsets, &name_buf, l, "ssm_dt.bias"),
                        .ssm_a = try auxOff.layer(gguf, &gguf_aux_offsets, &name_buf, l, "ssm_a"),
                        .ssm_norm = try auxOff.layer(gguf, &gguf_aux_offsets, &name_buf, l, "ssm_norm.weight"),
                        .ssm_out = try layerWeightRef(gguf, cache, &name_buf, l, "ssm_out.weight"),
                        .post_attn_norm = try auxOff.layer(gguf, &gguf_aux_offsets, &name_buf, l, "post_attention_norm.weight"),
                        .ffn_gate = try layerWeightRef(gguf, cache, &name_buf, l, "ffn_gate.weight"),
                        .ffn_up = try layerWeightRef(gguf, cache, &name_buf, l, "ffn_up.weight"),
                        .ffn_down = try layerWeightRef(gguf, cache, &name_buf, l, "ffn_down.weight"),
                    },
                    .conv_state = cs_arr,
                    .ssm_state = ss_arr,
                    .conv_checkpoints = if (lookup_width > 1) try mkShared(&dev, alloc, &all_bufs, @min(7, lookup_width - 1) * conv_dim * 16) else null,
                    .ssm_checkpoints = if (lookup_width > 1) try mkShared(&dev, alloc, &all_bufs, @min(7, lookup_width - 1) * hp.ssm_dt_rank * hp.ssm_d_state * hp.ssm_d_state * 2) else null,
                } };
            }
        }

        var mtp_opt: ?MtpState = null;
        if (mtp_path) |mp| {
            const mtp_file = try std.Io.Dir.cwd().openFile(io, mp, .{});
            defer mtp_file.close(io);
            const st = try mtp_file.stat(io);
            // Sidecar = the MTP layer's GGUF tensors in name order, tightly packed: Q4_0 matrices, F32 norms.
            // Offsets follow from the model shape (27B: 238,983,168 bytes; matches the old fixed offsets).
            const q4b = struct {
                fn f(k: u64, n: u64) u64 {
                    return n * (k / 32) * 18;
                }
            }.f;
            const E: u64 = hp.n_embd;
            const QD: u64 = @as(u64, hp.n_head) * hp.head_dim;
            const KVD: u64 = @as(u64, hp.n_head_kv) * hp.head_dim;
            const FF: u64 = hp.n_ff;
            const HD: u64 = hp.head_dim;
            const o_attn_k: u64 = 0;
            const o_knorm = o_attn_k + q4b(E, KVD);
            const o_attn_norm = o_knorm + HD * 4;
            const o_attn_out = o_attn_norm + E * 4;
            const o_attn_q = o_attn_out + q4b(QD, E);
            const o_qnorm = o_attn_q + q4b(E, QD * 2);
            const o_attn_v = o_qnorm + HD * 4;
            const o_down = o_attn_v + q4b(E, KVD);
            const o_gate = o_down + q4b(FF, E);
            const o_up = o_gate + q4b(E, FF);
            const o_eh = o_up + q4b(E, FF);
            const o_enorm = o_eh + q4b(E * 2, E);
            const o_hnorm = o_enorm + E * 4;
            const o_shared = o_hnorm + E * 4;
            const o_post = o_shared + E * 4;
            const mtp_size = o_post + E * 4;
            if (st.size != mtp_size) {
                std.debug.print("[mtp] sidecar {s} is {d} bytes, expected {d} for this model\n", .{ mp, st.size, mtp_size });
                return error.InvalidMtpFile;
            }

            const preadExact = struct {
                fn readAt(fd: std.posix.fd_t, dst: []u8, file_off: u64) !void {
                    var done: usize = 0;
                    while (done < dst.len) {
                        const n = std.c.pread(fd, dst.ptr + done, dst.len - done, @intCast(file_off + done));
                        if (n <= 0) return error.UnexpectedEof;
                        done += @intCast(n);
                    }
                }
            }.readAt;

            // Compute aligned size for 8 Q4_0 SoA matrices (238.90 MB) + 7 F32 norms + alignment padding
            const total_mtp_bytes: usize = @intCast(mtp_size + 32 * 64);
            const mtp_wbuf = try mkShared(&dev, alloc, &all_bufs, total_mtp_bytes);
            const mtp_ptr: [*]u8 = @ptrCast(metal_mod.metal_buffer_contents(mtp_wbuf).?);
            const scratch = try alloc.alloc(u8, @intCast(@max(q4b(E, FF), @max(q4b(FF, E), q4b(E * 2, E)))));
            defer alloc.free(scratch);
            var cur_mtp: u64 = 0;

            const packQ4 = struct {
                fn pack(fd: std.posix.fd_t, raw_buf: []u8, base_ptr: [*]u8, cur: *u64, off: u64, k: u32, n: u32, pread_fn: *const fn (std.posix.fd_t, []u8, u64) anyerror!void) !Q4WeightRef {
                    const nb: usize = k / 32;
                    const raw_len: usize = @as(usize, n) * nb * 18;
                    try pread_fn(fd, raw_buf[0..raw_len], off);
                    const qs_off = std.mem.alignForward(u64, cur.*, 32);
                    const qs_bytes: usize = @as(usize, n) * nb * 16;
                    const sc_off = std.mem.alignForward(u64, qs_off + qs_bytes, 32);
                    const sc_bytes: usize = @as(usize, n) * nb * 2;
                    cur.* = std.mem.alignForward(u64, sc_off + sc_bytes, 32);

                    const qs_dst = base_ptr[@intCast(qs_off)..][0..qs_bytes];
                    const sc_dst = base_ptr[@intCast(sc_off)..][0..sc_bytes];
                    const total_blks: usize = @as(usize, n) * nb;
                    for (0..total_blks) |bi| {
                        const sb = raw_buf[bi * 18 ..][0..18];
                        @memcpy(sc_dst[bi * 2 ..][0..2], sb[0..2]);
                        @memcpy(qs_dst[bi * 16 ..][0..16], sb[2..18]);
                    }
                    return .{ .qs_off = qs_off, .sc_off = sc_off };
                }
            }.pack;

            const copyF32 = struct {
                fn copyNorm(fd: std.posix.fd_t, base_ptr: [*]u8, cur: *u64, off: u64, bytes: usize, pread_fn: *const fn (std.posix.fd_t, []u8, u64) anyerror!void) !u64 {
                    const dst_off = std.mem.alignForward(u64, cur.*, 32);
                    cur.* = std.mem.alignForward(u64, dst_off + bytes, 32);
                    try pread_fn(fd, base_ptr[@intCast(dst_off)..][0..bytes], off);
                    return dst_off;
                }
            }.copyNorm;

            const mtp_eh_proj = try packQ4(mtp_file.handle, scratch, mtp_ptr, &cur_mtp, o_eh, hp.n_embd * 2, hp.n_embd, &preadExact);
            const mtp_attn_q = try packQ4(mtp_file.handle, scratch, mtp_ptr, &cur_mtp, o_attn_q, hp.n_embd, hp.n_head * hp.head_dim * 2, &preadExact);
            const mtp_attn_k = try packQ4(mtp_file.handle, scratch, mtp_ptr, &cur_mtp, o_attn_k, hp.n_embd, hp.n_head_kv * hp.head_dim, &preadExact);
            const mtp_attn_v = try packQ4(mtp_file.handle, scratch, mtp_ptr, &cur_mtp, o_attn_v, hp.n_embd, hp.n_head_kv * hp.head_dim, &preadExact);
            const mtp_attn_output = try packQ4(mtp_file.handle, scratch, mtp_ptr, &cur_mtp, o_attn_out, hp.n_head * hp.head_dim, hp.n_embd, &preadExact);
            const mtp_ffn_gate = try packQ4(mtp_file.handle, scratch, mtp_ptr, &cur_mtp, o_gate, hp.n_embd, hp.n_ff, &preadExact);
            const mtp_ffn_up = try packQ4(mtp_file.handle, scratch, mtp_ptr, &cur_mtp, o_up, hp.n_embd, hp.n_ff, &preadExact);
            const mtp_ffn_down = try packQ4(mtp_file.handle, scratch, mtp_ptr, &cur_mtp, o_down, hp.n_ff, hp.n_embd, &preadExact);

            const mtp_enorm_off = try copyF32(mtp_file.handle, mtp_ptr, &cur_mtp, o_enorm, hp.n_embd * 4, &preadExact);
            const mtp_hnorm_off = try copyF32(mtp_file.handle, mtp_ptr, &cur_mtp, o_hnorm, hp.n_embd * 4, &preadExact);
            const mtp_attn_norm_off = try copyF32(mtp_file.handle, mtp_ptr, &cur_mtp, o_attn_norm, hp.n_embd * 4, &preadExact);
            const mtp_qnorm_off = try copyF32(mtp_file.handle, mtp_ptr, &cur_mtp, o_qnorm, hp.head_dim * 4, &preadExact);
            const mtp_knorm_off = try copyF32(mtp_file.handle, mtp_ptr, &cur_mtp, o_knorm, hp.head_dim * 4, &preadExact);
            const mtp_post_attn_norm_off = try copyF32(mtp_file.handle, mtp_ptr, &cur_mtp, o_post, hp.n_embd * 4, &preadExact);
            const mtp_shared_norm_off = try copyF32(mtp_file.handle, mtp_ptr, &cur_mtp, o_shared, hp.n_embd * 4, &preadExact);
            std.debug.assert(cur_mtp <= total_mtp_bytes);

            const kv_bytes = (@as(usize, max_ctx) + 64) / 64 * 64 * hp.n_head_kv * hp.head_dim * 2;
            const mtp_kc = try mkPrivate(&dev, alloc, &all_bufs, kv_bytes);
            const mtp_vc = try mkPrivate(&dev, alloc, &all_bufs, kv_bytes);
            // 64-key flash tiles read V rows past kmax (P=0 there): keep them finite.
            _ = metal_mod.metal_blit_fill(dev.ctx, mtp_kc, 0, kv_bytes, 0);
            _ = metal_mod.metal_blit_fill(dev.ctx, mtp_vc, 0, kv_bytes, 0);
            const mtp_vh = try mkShared(&dev, alloc, &all_bufs, @as(usize, gdn_slots) * hp.n_embd * 4);
            const mtp_ph = try mkShared(&dev, alloc, &all_bufs, @as(usize, mtp_pend_cap) * hp.n_embd * 4);
            const mtp_pt = try mkShared(&dev, alloc, &all_bufs, @as(usize, mtp_pend_cap) * 4);
            mtp_opt = .{
                .weights_buf = mtp_wbuf,
                .eh_proj = mtp_eh_proj,
                .attn_q = mtp_attn_q,
                .attn_k = mtp_attn_k,
                .attn_v = mtp_attn_v,
                .attn_output = mtp_attn_output,
                .ffn_gate = mtp_ffn_gate,
                .ffn_up = mtp_ffn_up,
                .ffn_down = mtp_ffn_down,
                .enorm_off = mtp_enorm_off,
                .hnorm_off = mtp_hnorm_off,
                .attn_norm_off = mtp_attn_norm_off,
                .attn_q_norm_off = mtp_qnorm_off,
                .attn_k_norm_off = mtp_knorm_off,
                .post_attn_norm_off = mtp_post_attn_norm_off,
                .shared_head_norm_off = mtp_shared_norm_off,
                .k_cache = mtp_kc,
                .v_cache = mtp_vc,
                .verify_h = mtp_vh,
                .pend_h = mtp_ph,
                .pend_toks = mtp_pt,
            };
        }

        const rset = if (no_residency_set) null else metal_mod.metal_residency_create(dev.ctx, all_bufs.items.ptr, all_bufs.items.len);

        return .{
            .alloc = alloc,
            .dev = dev,
            .lib = lib,
            .pipes = pipes,
            .max_ctx = max_ctx,
            .hparams = hp,
            .use_pq2 = pq2_buf != null,
            .weights_buf = weights_buf,
            .pq2_buf = pq2_buf,
            .residency = rset,
            .token_embd_off = try auxOff.f(gguf, &gguf_aux_offsets, "token_embd.weight"),
            .output_norm_off = try auxOff.f(gguf, &gguf_aux_offsets, "output_norm.weight"),
            .output_w = try makeWeightRef(gguf, cache, "output.weight"),
            .signs_buf = signs_buf,
            .sign_6144_off = @as(u64, hp.n_embd) * 4,
            .sign_17408_off = @as(u64, hp.n_embd + hp.ssm_d_inner) * 4,
            .hidden = hidden,
            .x_norm = x_norm,
            .x_had = x_had,
            .buf_a = buf_a,
            .buf_b = buf_b,
            .buf_c = buf_c,
            .buf_d = buf_d,
            .buf_alpha = buf_alpha,
            .buf_beta = buf_beta,
            .attn_split_buf = attn_split_buf,
            .proj_out = proj_out,
            .logits = logits,
            .argmax_part = argmax_part,
            .argmax_out = argmax_out,
            .draft_prob = draft_prob,
            .p_toks = p_toks,
            .p_hidden = p_hidden,
            .p_x16 = p_x16,
            .p_xnorm = p_xnorm,
            .p_xhad = p_xhad,
            .p_a = p_a,
            .p_b = p_b,
            .p_c = p_c,
            .p_d = p_d,
            .cmp_d = cmp_d,
            .cmp_stats = cmp_stats,
            .p_alpha = p_alpha,
            .p_beta = p_beta,
            .p_proj = p_proj,
            .ablate_dir = ablate_dir,
            .ablate_alpha = ablate_alpha,
            .layers = layers,
            .gdn_slots = gdn_slots,
            .mtp = mtp_opt,
            .all_bufs = all_bufs,
        };
    }

    pub fn deinit(self: *BonsaiModel) void {
        self.deinitAne();
        if (self.residency) |rs| metal_mod.metal_residency_destroy(self.dev.ctx, rs);
        self.alloc.free(self.layers);
        for (self.all_bufs.items) |b| metal_mod.metal_buffer_destroy(b);
        self.all_bufs.deinit(self.alloc);
        self.pipes.deinit();
        metal_mod.metal_library_destroy(self.lib);
    }

    /// Restore GDN state to the state after batch row `row` (saved by stepPrefillBatch with all_ids).
    pub fn restoreBatchCheckpoint(self: *BonsaiModel, row: usize) void {
        for (self.layers) |layer| {
            if (layer != .gdn) continue;
            const g = layer.gdn;
            for ([_]*MetalBuffer{ g.conv_state[self.gdn_buf_idx].?, g.ssm_state[self.gdn_buf_idx].? },
                 [_]*MetalBuffer{ g.conv_checkpoints.?, g.ssm_checkpoints.? }) |state, checkpoints| {
                const size: usize = @intCast(metal_mod.metal_buffer_length(state));
                const from = Device.contentsSlice(u8, checkpoints, (row + 1) * size);
                @memcpy(Device.contentsSlice(u8, state, size), from[row * size ..][0..size]);
            }
        }
    }

    /// Debug: copy all GDN state (current slot) to/from host memory.
    pub fn snapshotGdn(self: *BonsaiModel, alloc: std.mem.Allocator, restore: bool, store: *std.ArrayList(u8)) !void {
        var off: usize = 0;
        for (self.layers) |layer| {
            if (layer != .gdn) continue;
            const g = layer.gdn;
            for ([_]*MetalBuffer{ g.conv_state[self.gdn_buf_idx].?, g.ssm_state[self.gdn_buf_idx].? }) |state| {
                const size: usize = @intCast(metal_mod.metal_buffer_length(state));
                const buf = Device.contentsSlice(u8, state, size);
                if (restore) {
                    @memcpy(buf, store.items[off..][0..size]);
                } else {
                    try store.appendSlice(alloc, buf);
                }
                off += size;
            }
        }
    }

    pub fn compareGdn(self: *BonsaiModel, a: []const u8, b: []const u8) void {
        var off: usize = 0;
        var li: usize = 0;
        for (self.layers) |layer| {
            li += 1;
            if (layer != .gdn) continue;
            const g = layer.gdn;
            const cs: usize = @intCast(metal_mod.metal_buffer_length(g.conv_state[self.gdn_buf_idx].?));
            const ss: usize = @intCast(metal_mod.metal_buffer_length(g.ssm_state[self.gdn_buf_idx].?));
            var cmax: f32 = 0;
            for (0..cs / 4) |i| {
                const x: f32 = @bitCast(std.mem.readInt(u32, a[off + i * 4 ..][0..4], .little));
                const y: f32 = @bitCast(std.mem.readInt(u32, b[off + i * 4 ..][0..4], .little));
                cmax = @max(cmax, @abs(x - y));
            }
            off += cs;
            var smax: f32 = 0;
            var ndiff: usize = 0;
            for (0..ss / 2) |i| {
                const x: f16 = @bitCast(std.mem.readInt(u16, a[off + i * 2 ..][0..2], .little));
                const y: f16 = @bitCast(std.mem.readInt(u16, b[off + i * 2 ..][0..2], .little));
                const d = @abs(@as(f32, x) - @as(f32, y));
                if (d != 0) ndiff += 1;
                smax = @max(smax, d);
            }
            off += ss;
            if (li <= 12 or li % 16 == 0) std.debug.print("  L{d} conv maxdiff {e:.2} ssm maxdiff {e:.2} ndiff {d}/{d}\n", .{ li - 1, cmax, smax, ndiff, ss / 2 });
        }
    }

    pub fn rollbackGdnTo(self: *BonsaiModel, n_acc: u32) void {
        self.gdn_buf_idx = @intCast((@as(u32, self.gdn_buf_idx) + 1 + n_acc) % self.gdn_slots);
    }

    pub fn rollbackGdn(self: *BonsaiModel) void {
        self.rollbackGdnTo(0);
    }

    /// Bytes needed by gdnSnapshotSave: GDN conv+ssm state of every GDN layer plus MTP verify_h row 0.
    pub fn gdnSnapshotSize(self: *const BonsaiModel) usize {
        var total: usize = 0;
        for (self.layers) |layer| switch (layer) {
            .gdn => |g| {
                total += @intCast(metal_mod.metal_buffer_length(g.conv_state[0].?));
                total += @intCast(metal_mod.metal_buffer_length(g.ssm_state[0].?));
            },
            .attn => {},
        };
        if (self.mtp != null) total += self.hparams.n_embd * 4;
        return total;
    }

    /// Copy the recurrent state (current slot) to host memory. Attention/MTP K/V are positional and
    /// stay valid for positions below the snapshot point as long as they are not overwritten.
    pub fn gdnSnapshotSave(self: *BonsaiModel, dst: []u8) void {
        var off: usize = 0;
        const slot = self.gdn_buf_idx;
        for (self.layers) |layer| switch (layer) {
            .gdn => |g| {
                inline for (.{ g.conv_state[slot].?, g.ssm_state[slot].? }) |b| {
                    const n: usize = @intCast(metal_mod.metal_buffer_length(b));
                    @memcpy(dst[off..][0..n], @as([*]const u8, @ptrCast(metal_mod.metal_buffer_contents(b).?))[0..n]);
                    off += n;
                }
            },
            .attn => {},
        };
        if (self.mtp) |mtp| {
            const n: usize = self.hparams.n_embd * 4;
            @memcpy(dst[off..][0..n], @as([*]const u8, @ptrCast(metal_mod.metal_buffer_contents(mtp.verify_h).?))[0..n]);
        }
    }

    pub fn gdnSnapshotRestore(self: *BonsaiModel, src: []const u8) void {
        var off: usize = 0;
        self.gdn_buf_idx = 0;
        self.mtp_pend_n = 0;
        for (self.layers) |layer| switch (layer) {
            .gdn => |g| {
                inline for (.{ g.conv_state[0].?, g.ssm_state[0].? }) |b| {
                    const n: usize = @intCast(metal_mod.metal_buffer_length(b));
                    @memcpy(@as([*]u8, @ptrCast(metal_mod.metal_buffer_contents(b).?))[0..n], src[off..][0..n]);
                    off += n;
                }
            },
            .attn => {},
        };
        if (self.mtp) |mtp| {
            const n: usize = self.hparams.n_embd * 4;
            @memcpy(@as([*]u8, @ptrCast(metal_mod.metal_buffer_contents(mtp.verify_h).?))[0..n], src[off..][0..n]);
        }
    }

    /// Record deferred MTP upkeep positions now (before prefilling past them).
    pub fn flushMtpPending(self: *BonsaiModel) !void {
        if (self.mtp_pend_n == 0) return;
        const mtp = self.mtp.?;
        const cb = try self.dev.beginCmd(true, false);
        self.dispatchMtpLayer(cb, self.mtp_pend_n, self.mtp_pend_start, mtp.pend_h, mtp.pend_toks, 0, 0, false);
        var gpu_ms: f64 = 0;
        metal_mod.metal_cmd_end_and_wait(cb, &gpu_ms);
        self.mtp_pend_n = 0;
    }

    pub fn resetState(self: *BonsaiModel) void {
        self.gdn_buf_idx = 0;
        for (self.layers) |layer| {
            switch (layer) {
                .gdn => |g| {
                    for (0..4) |bi| {
                        if (g.conv_state[bi]) |cs| {
                            const cs_len = metal_mod.metal_buffer_length(cs);
                            @memset(@as([*]u8, @ptrCast(metal_mod.metal_buffer_contents(cs).?))[0..@intCast(cs_len)], 0);
                        }
                        if (g.ssm_state[bi]) |ss| {
                            const ss_len = metal_mod.metal_buffer_length(ss);
                            @memset(@as([*]u8, @ptrCast(metal_mod.metal_buffer_contents(ss).?))[0..@intCast(ss_len)], 0);
                        }
                    }
                },
                .attn => {},
            }
        }
        self.mtp_pend_n = 0;
        if (self.mtp) |mtp| {
            const vh_len = metal_mod.metal_buffer_length(mtp.verify_h);
            @memset(@as([*]u8, @ptrCast(metal_mod.metal_buffer_contents(mtp.verify_h).?))[0..@intCast(vh_len)], 0);
        }
    }

    /// Populate `0..depth` slots in KV cache cleanly for depth benchmarking (--bd).
    pub fn touchKvForDepth(self: *BonsaiModel, depth: u32) !void {
        if (depth == 0) return;
        const cb = try self.dev.beginCmd(false, false);
        const n_halfs: u32 = depth * self.hparams.n_head_kv * self.hparams.head_dim;
        metal_mod.metal_cmd_set_pipeline(cb, self.pipes.init_kv_bench);
        metal_mod.metal_cmd_set_bytes(cb, &n_halfs, @sizeOf(u32), 2);
        for (self.layers) |layer| {
            switch (layer) {
                .attn => |a| {
                    metal_mod.metal_cmd_set_buffer(cb, a.k_cache, 0, 0);
                    metal_mod.metal_cmd_set_buffer(cb, a.v_cache, 0, 1);
                    metal_mod.metal_cmd_dispatch(cb, (n_halfs + 255) / 256, 1, 1, 256, 1, 1);
                },
                .gdn => {},
            }
        }
        if (self.mtp) |mtp| {
            metal_mod.metal_cmd_set_buffer(cb, mtp.k_cache, 0, 0);
            metal_mod.metal_cmd_set_buffer(cb, mtp.v_cache, 0, 1);
            metal_mod.metal_cmd_dispatch(cb, (n_halfs + 255) / 256, 1, 1, 256, 1, 1);
        }
        metal_mod.metal_cmd_end_and_wait(cb, null);
    }

    /// After a residual-stream write: project the refusal direction out of `m` rows of `y_buf`.
    /// Only fires for main-model writers (n == n_embd into proj_out/p_proj/hidden/p_hidden).
    fn maybeAblate(self: *const BonsaiModel, cb: *metal_mod.MetalCmdBuf, y_buf: *MetalBuffer, n: u32, m: u32) void {
        const d = self.ablate_dir orelse return;
        if (n != self.hparams.n_embd) return;
        if (y_buf != self.p_proj and y_buf != self.proj_out and y_buf != self.hidden and y_buf != self.p_hidden) return;
        metal_mod.metal_cmd_barrier(cb);
        metal_mod.metal_cmd_set_pipeline(cb, self.pipes.ablate_dir_f32);
        metal_mod.metal_cmd_set_buffer(cb, y_buf, 0, 0);
        metal_mod.metal_cmd_set_buffer(cb, d, 0, 1);
        metal_mod.metal_cmd_set_bytes(cb, &self.ablate_alpha, @sizeOf(f32), 2);
        metal_mod.metal_cmd_set_bytes(cb, &self.hparams.n_embd, @sizeOf(u32), 3);
        metal_mod.metal_cmd_dispatch(cb, m, 1, 1, 256, 1, 1);
    }

    fn dispatchTernaryMatVec(self: *const BonsaiModel, cb: *metal_mod.MetalCmdBuf, w: WeightRef, x_buf: *MetalBuffer, y_buf: *MetalBuffer, k: u32, n: u32) void {
        defer self.maybeAblate(cb, y_buf, n, 1);
        const dims: [2]u32 = .{ k, n };
        if (self.pq2_buf) |pb| {
            if (w.has_pq2) {
                metal_mod.metal_cmd_set_pipeline(cb, self.pipes.mul_mv_pq2_vt8_f32);
                metal_mod.metal_cmd_set_buffer(cb, pb, w.pq2_qs_off, 0);
                metal_mod.metal_cmd_set_buffer(cb, pb, w.pq2_sc_off, 1);
                metal_mod.metal_cmd_set_buffer(cb, x_buf, 0, 2);
                metal_mod.metal_cmd_set_buffer(cb, y_buf, 0, 3);
                metal_mod.metal_cmd_set_bytes(cb, &dims, @sizeOf([2]u32), 4);
                metal_mod.metal_cmd_dispatch(cb, (n + 15) / 16, 1, 1, 32, 2, 1);
                return;
            }
        }
        metal_mod.metal_cmd_set_pipeline(cb, self.pipes.mul_mv_q2_0_f32);
        metal_mod.metal_cmd_set_buffer(cb, self.weights_buf, w.q2_off, 0);
        metal_mod.metal_cmd_set_buffer(cb, x_buf, 0, 1);
        metal_mod.metal_cmd_set_buffer(cb, y_buf, 0, 2);
        metal_mod.metal_cmd_set_bytes(cb, &dims, @sizeOf([2]u32), 3);
        metal_mod.metal_cmd_dispatch(cb, (n + 7) / 8, 1, 1, 32, 2, 1);
    }

    fn dispatchF32MatVec(self: *const BonsaiModel, cb: *metal_mod.MetalCmdBuf, w_off: u64, x_buf: *MetalBuffer, y_buf: *MetalBuffer, k: u32, n: u32) void {
        const dims: [2]u32 = .{ k, n };
        metal_mod.metal_cmd_set_pipeline(cb, self.pipes.mul_mv_f32_f32);
        metal_mod.metal_cmd_set_buffer(cb, self.weights_buf, w_off, 0);
        metal_mod.metal_cmd_set_buffer(cb, x_buf, 0, 1);
        metal_mod.metal_cmd_set_buffer(cb, y_buf, 0, 2);
        metal_mod.metal_cmd_set_bytes(cb, &dims, @sizeOf([2]u32), 3);
        metal_mod.metal_cmd_dispatch(cb, n, 1, 1, 256, 1, 1);
    }

    fn dispatchF32MatVecPair(self: *const BonsaiModel, cb: *metal_mod.MetalCmdBuf, wa_off: u64, wb_off: u64, x_buf: *MetalBuffer, dst_a: *MetalBuffer, dst_b: *MetalBuffer, k: u32, n: u32) void {
        const dims: [2]u32 = .{ k / 4, n };
        metal_mod.metal_cmd_set_pipeline(cb, self.pipes.mul_mv_f32_pair);
        metal_mod.metal_cmd_set_buffer(cb, self.weights_buf, wa_off, 0);
        metal_mod.metal_cmd_set_buffer(cb, self.weights_buf, wb_off, 1);
        metal_mod.metal_cmd_set_buffer(cb, x_buf, 0, 2);
        metal_mod.metal_cmd_set_buffer(cb, dst_a, 0, 3);
        metal_mod.metal_cmd_set_buffer(cb, dst_b, 0, 4);
        metal_mod.metal_cmd_set_bytes(cb, &dims, @sizeOf([2]u32), 5);
        metal_mod.metal_cmd_dispatch(cb, n, 1, 1, 128, 1, 1);
    }

    fn dispatchRmsNormAddOnly(self: *const BonsaiModel, cb: *metal_mod.MetalCmdBuf, norm_w_off: u64, do_add: bool) void {
        const args: [2]u32 = .{ self.hparams.n_embd, if (do_add) 1 else 0 };
        const eps: f32 = self.hparams.rms_eps;
        metal_mod.metal_cmd_set_pipeline(cb, self.pipes.rmsnorm_add_f32);
        metal_mod.metal_cmd_set_buffer(cb, self.hidden, 0, 0);
        metal_mod.metal_cmd_set_buffer(cb, self.proj_out, 0, 1);
        metal_mod.metal_cmd_set_buffer(cb, self.weights_buf, norm_w_off, 2);
        metal_mod.metal_cmd_set_buffer(cb, self.hidden, 0, 3);
        metal_mod.metal_cmd_set_buffer(cb, self.x_norm, 0, 4);
        metal_mod.metal_cmd_set_bytes(cb, &eps, @sizeOf(f32), 5);
        metal_mod.metal_cmd_set_bytes(cb, &args, @sizeOf([2]u32), 6);
        metal_mod.metal_cmd_dispatch(cb, 1, 1, 1, 256, 1, 1);
    }

    fn dispatchRmsNormAddHad(self: *const BonsaiModel, cb: *metal_mod.MetalCmdBuf, norm_w_off: u64, do_add: bool, write_norm: bool) void {
        _ = write_norm;
        self.dispatchRmsNormAddOnly(cb, norm_w_off, do_add);
        metal_mod.metal_cmd_barrier(cb);
        self.dispatchHadamardFwd(cb, self.x_norm, self.x_norm, self.sign_5120_off, self.x_had, self.hparams.n_embd, 0);
    }

    fn dispatchHadamardFwd(self: *const BonsaiModel, cb: *metal_mod.MetalCmdBuf, inp: *MetalBuffer, aux: *MetalBuffer, signs_off: u64, out: *MetalBuffer, width: u32, mode: u32) void {
        metal_mod.metal_cmd_set_pipeline(cb, self.pipes.hadamard_fwd_f32);
        metal_mod.metal_cmd_set_buffer(cb, inp, 0, 0);
        metal_mod.metal_cmd_set_buffer(cb, aux, 0, 1);
        metal_mod.metal_cmd_set_buffer(cb, self.signs_buf, signs_off, 2);
        metal_mod.metal_cmd_set_buffer(cb, out, 0, 3);
        metal_mod.metal_cmd_set_bytes(cb, &mode, @sizeOf(u32), 4);
        metal_mod.metal_cmd_dispatch(cb, width / self.hparams.hadamard_block_size, 1, 1, self.hparams.hadamard_block_size / 4, 1, 1);
    }

    fn dispatchAttnGqaDecodeBuf(
        self: *const BonsaiModel,
        cb: *metal_mod.MetalCmdBuf,
        q_buf: *MetalBuffer,
        q_off: u64,
        g_buf: *MetalBuffer,
        g_off: u64,
        k_cache: *MetalBuffer,
        v_cache: *MetalBuffer,
        dst_buf: *MetalBuffer,
        seq_len: u32,
        is_concurrent: bool,
    ) void {
        const hp = self.hparams;
        if (seq_len >= 128) {
            const p_splits: u32 = @min(32, @max(8, (seq_len + 127) / 128));
            const params: [2]u32 = .{ seq_len, p_splits };
            metal_mod.metal_cmd_set_pipeline(cb, self.pipes.attn_gqa_split_kv);
            metal_mod.metal_cmd_set_buffer(cb, q_buf, q_off, 0);
            metal_mod.metal_cmd_set_buffer(cb, k_cache, 0, 1);
            metal_mod.metal_cmd_set_buffer(cb, v_cache, 0, 2);
            metal_mod.metal_cmd_set_buffer(cb, self.attn_split_buf, 0, 3);
            metal_mod.metal_cmd_set_bytes(cb, &params, @sizeOf([2]u32), 4);
            metal_mod.metal_cmd_dispatch(cb, hp.n_head_kv, p_splits, 1, 32, hp.n_head / hp.n_head_kv, 1);
            if (is_concurrent) metal_mod.metal_cmd_barrier(cb);

            metal_mod.metal_cmd_set_pipeline(cb, self.pipes.attn_gqa_split_merge);
            metal_mod.metal_cmd_set_buffer(cb, self.attn_split_buf, 0, 0);
            metal_mod.metal_cmd_set_buffer(cb, g_buf, g_off, 1);
            metal_mod.metal_cmd_set_buffer(cb, dst_buf, 0, 2);
            metal_mod.metal_cmd_set_bytes(cb, &p_splits, @sizeOf(u32), 3);
            metal_mod.metal_cmd_dispatch(cb, hp.n_head, 1, 1, hp.head_dim, 1, 1);
        } else {
            metal_mod.metal_cmd_set_pipeline(cb, self.pipes.attn_gqa_decode_gated);
            metal_mod.metal_cmd_set_buffer(cb, q_buf, q_off, 0);
            metal_mod.metal_cmd_set_buffer(cb, g_buf, g_off, 1);
            metal_mod.metal_cmd_set_buffer(cb, k_cache, 0, 2);
            metal_mod.metal_cmd_set_buffer(cb, v_cache, 0, 3);
            metal_mod.metal_cmd_set_buffer(cb, dst_buf, 0, 4);
            metal_mod.metal_cmd_set_bytes(cb, &seq_len, @sizeOf(u32), 5);
            metal_mod.metal_cmd_dispatch(cb, hp.n_head, 1, 1, hp.head_dim, 1, 1);
        }
    }

    fn dispatchAttnGqaDecode(self: *const BonsaiModel, cb: *metal_mod.MetalCmdBuf, k_cache: *MetalBuffer, v_cache: *MetalBuffer, seq_len: u32, is_concurrent: bool) void {
        self.dispatchAttnGqaDecodeBuf(cb, self.buf_b, 0, self.buf_c, 4096 * 4, k_cache, v_cache, self.buf_d, seq_len, is_concurrent);
    }

    fn dispatchFfn(self: *const BonsaiModel, cb: *metal_mod.MetalCmdBuf, post_attn_norm: u64, w_gate: WeightRef, w_up: WeightRef, w_down: WeightRef) void {
        const hp = self.hparams;
        if (!sk2(128)) self.dispatchRmsNormAddHad(cb, post_attn_norm, true, false);
        metal_mod.metal_cmd_barrier(cb);

        // Concurrent high-occupancy kernels beat single-kernel register-heavy gate+up fusion on M4
        if (!sk2(4)) self.dispatchTernaryMatVec(cb, w_gate, self.x_had, self.buf_a, hp.n_embd, hp.n_ff);
        if (!sk2(4)) self.dispatchTernaryMatVec(cb, w_up, self.x_had, self.buf_b, hp.n_embd, hp.n_ff);
        metal_mod.metal_cmd_barrier(cb);
        if (!sk2(128)) self.dispatchHadamardFwd(cb, self.buf_a, self.buf_b, self.sign_17408_off, self.buf_c, hp.n_ff, 1);
        metal_mod.metal_cmd_barrier(cb);
        if (!sk2(8)) self.dispatchTernaryMatVec(cb, w_down, self.buf_c, self.proj_out, hp.n_ff, hp.n_embd);
        metal_mod.metal_cmd_barrier(cb);
    }

    pub fn stepToken(self: *BonsaiModel, token_id: u32, pos: u32, compute_logits: bool) !struct { next_token: u32, gpu_ms: f64 } {
        const hp = self.hparams;
        const cb = try self.dev.beginCmd(true, false);

        {
            const params: [2]u32 = .{ hp.n_embd, token_id };
            metal_mod.metal_cmd_set_pipeline(cb, self.pipes.embed_q2_0_inv_had);
            metal_mod.metal_cmd_set_buffer(cb, self.weights_buf, self.token_embd_off, 0);
            metal_mod.metal_cmd_set_buffer(cb, self.signs_buf, self.sign_5120_off, 1);
            metal_mod.metal_cmd_set_buffer(cb, self.hidden, 0, 2);
            metal_mod.metal_cmd_set_bytes(cb, &params, @sizeOf([2]u32), 3);
            metal_mod.metal_cmd_dispatch(cb, hp.n_embd / self.hparams.hadamard_block_size, 1, 1, self.hparams.hadamard_block_size / 4, 1, 1);
            self.maybeAblate(cb, self.hidden, hp.n_embd, 1); // embedding is a residual writer
            metal_mod.metal_cmd_barrier(cb);
        }

        const conv_dim = hp.ssm_n_group * hp.ssm_d_state * 2 + hp.ssm_d_inner;
        const eps: f32 = hp.rms_eps;

        for (self.layers, 0..) |layer, li| {
            switch (layer) {
                .gdn => |g| {
                    if (!sk2(128)) self.dispatchRmsNormAddOnly(cb, g.w.attn_norm, li > 0);
                    metal_mod.metal_cmd_barrier(cb);

                    // Concurrent: x_had + vectorized alpha/beta pair both read x_norm
                    if (!sk2(128)) self.dispatchHadamardFwd(cb, self.x_norm, self.x_norm, self.sign_5120_off, self.x_had, hp.n_embd, 0);
                    if (!sk2(64)) self.dispatchF32MatVecPair(cb, g.w.ssm_alpha, g.w.ssm_beta, self.x_norm, self.buf_alpha, self.buf_beta, hp.n_embd, hp.ssm_dt_rank);
                    metal_mod.metal_cmd_barrier(cb);

                    // Concurrent: attn_qkv and attn_gate both read x_had
                    if (!sk2(1)) self.dispatchTernaryMatVec(cb, g.w.attn_qkv, self.x_had, self.buf_a, hp.n_embd, conv_dim);
                    if (!sk2(1)) self.dispatchTernaryMatVec(cb, g.w.attn_gate, self.x_had, self.buf_b, hp.n_embd, hp.ssm_d_inner);
                    metal_mod.metal_cmd_barrier(cb);

                    metal_mod.metal_cmd_set_pipeline(cb, self.pipes.gdn_conv_silu);
                    metal_mod.metal_cmd_set_buffer(cb, self.buf_a, 0, 0);
                    metal_mod.metal_cmd_set_buffer(cb, self.weights_buf, g.w.ssm_conv1d, 1);
                    metal_mod.metal_cmd_set_buffer(cb, g.conv_state[self.gdn_buf_idx].?, 0, 2);
                    metal_mod.metal_cmd_set_buffer(cb, self.buf_c, 0, 3);
                    metal_mod.metal_cmd_set_bytes(cb, &conv_dim, @sizeOf(u32), 4);
                    if (!sk2(64)) metal_mod.metal_cmd_dispatch(cb, (conv_dim + 255) / 256, 1, 1, 256, 1, 1);
                    metal_mod.metal_cmd_barrier(cb);

                    metal_mod.metal_cmd_set_pipeline(cb, self.pipes.gdn_qk_l2norm);
                    metal_mod.metal_cmd_set_buffer(cb, self.buf_c, 0, 0);
                    metal_mod.metal_cmd_set_bytes(cb, &eps, @sizeOf(f32), 1);
                    if (!sk2(64)) metal_mod.metal_cmd_dispatch(cb, hp.ssm_n_group * 2, 1, 1, 128, 1, 1);
                    metal_mod.metal_cmd_barrier(cb);

                    metal_mod.metal_cmd_set_pipeline(cb, self.pipes.gdn_recurrence_norm_gated);
                    metal_mod.metal_cmd_set_buffer(cb, self.buf_c, 0, 0);
                    metal_mod.metal_cmd_set_buffer(cb, self.buf_alpha, 0, 1);
                    metal_mod.metal_cmd_set_buffer(cb, self.buf_beta, 0, 2);
                    metal_mod.metal_cmd_set_buffer(cb, self.weights_buf, g.w.ssm_a, 3);
                    metal_mod.metal_cmd_set_buffer(cb, self.weights_buf, g.w.ssm_dt_bias, 4);
                    metal_mod.metal_cmd_set_buffer(cb, self.buf_b, 0, 5);
                    metal_mod.metal_cmd_set_buffer(cb, self.weights_buf, g.w.ssm_norm, 6);
                    metal_mod.metal_cmd_set_buffer(cb, g.ssm_state[self.gdn_buf_idx].?, 0, 7);
                    metal_mod.metal_cmd_set_buffer(cb, self.buf_d, 0, 8);
                    metal_mod.metal_cmd_set_bytes(cb, &eps, @sizeOf(f32), 9);
                    if (!sk2(64)) metal_mod.metal_cmd_dispatch(cb, 32, hp.ssm_dt_rank, 1, 32, 4, 1);
                    metal_mod.metal_cmd_barrier(cb);

                    metal_mod.metal_cmd_set_pipeline(cb, self.pipes.gdn_norm_gated);
                    metal_mod.metal_cmd_set_buffer(cb, self.buf_d, 0, 0);
                    metal_mod.metal_cmd_set_buffer(cb, self.buf_b, 0, 1);
                    metal_mod.metal_cmd_set_buffer(cb, self.weights_buf, g.w.ssm_norm, 2);
                    metal_mod.metal_cmd_set_buffer(cb, self.signs_buf, self.sign_6144_off, 3);
                    metal_mod.metal_cmd_set_buffer(cb, self.buf_c, 0, 4);
                    metal_mod.metal_cmd_set_bytes(cb, &eps, @sizeOf(f32), 5);
                    if (!sk2(64)) metal_mod.metal_cmd_dispatch(cb, hp.ssm_dt_rank, 1, 1, 128, 1, 1);
                    metal_mod.metal_cmd_barrier(cb);

                    if (!sk2(128)) self.dispatchHadamardFwd(cb, self.buf_c, self.buf_c, self.sign_6144_off, self.buf_d, hp.ssm_d_inner, 3);
                    metal_mod.metal_cmd_barrier(cb);
                    if (!sk2(1)) self.dispatchTernaryMatVec(cb, g.w.ssm_out, self.buf_d, self.proj_out, hp.ssm_d_inner, hp.n_embd);
                    metal_mod.metal_cmd_barrier(cb);

                    self.dispatchFfn(cb, g.w.post_attn_norm, g.w.ffn_gate, g.w.ffn_up, g.w.ffn_down);
                },
                .attn => |a| {
                    if (!sk2(128)) self.dispatchRmsNormAddHad(cb, a.w.attn_norm, li > 0, false);
                    metal_mod.metal_cmd_barrier(cb);

                    // Concurrent: Q, K, V projections all read x_had
                    if (!sk2(2)) self.dispatchTernaryMatVec(cb, a.w.attn_q, self.x_had, self.buf_a, hp.n_embd, hp.n_head * hp.head_dim * 2);
                    if (!sk2(2)) self.dispatchTernaryMatVec(cb, a.w.attn_k, self.x_had, self.buf_c, hp.n_embd, hp.n_head_kv * hp.head_dim);
                    if (!sk2(2)) self.dispatchTernaryMatVec(cb, a.w.attn_v, self.x_had, self.buf_d, hp.n_embd, hp.n_head_kv * hp.head_dim);
                    metal_mod.metal_cmd_barrier(cb);

                    const pos_rope: [2]u32 = .{ pos, hp.rope_dim_count };
                    const rp_params: [2]f32 = .{ eps, hp.rope_freq_base };
                    metal_mod.metal_cmd_set_pipeline(cb, self.pipes.attn_prep_norm_rope_kv);
                    metal_mod.metal_cmd_set_buffer(cb, self.buf_a, 0, 0);
                    metal_mod.metal_cmd_set_buffer(cb, self.buf_c, 0, 1);
                    metal_mod.metal_cmd_set_buffer(cb, self.buf_d, 0, 2);
                    metal_mod.metal_cmd_set_buffer(cb, self.weights_buf, a.w.attn_q_norm, 3);
                    metal_mod.metal_cmd_set_buffer(cb, self.weights_buf, a.w.attn_k_norm, 4);
                    metal_mod.metal_cmd_set_buffer(cb, self.buf_b, 0, 5);
                    metal_mod.metal_cmd_set_buffer(cb, self.buf_c, 4096 * 4, 6);
                    metal_mod.metal_cmd_set_buffer(cb, a.k_cache, 0, 7);
                    metal_mod.metal_cmd_set_buffer(cb, a.v_cache, 0, 8);
                    metal_mod.metal_cmd_set_bytes(cb, &pos_rope, @sizeOf([2]u32), 9);
                    metal_mod.metal_cmd_set_bytes(cb, &rp_params, @sizeOf([2]f32), 10);
                    if (!sk2(32)) metal_mod.metal_cmd_dispatch(cb, hp.n_head + hp.n_head_kv, 1, 1, hp.head_dim, 1, 1);
                    metal_mod.metal_cmd_barrier(cb);

                    const seq_len: u32 = pos + 1;
                    if (!sk2(32)) self.dispatchAttnGqaDecode(cb, a.k_cache, a.v_cache, seq_len, true);
                    metal_mod.metal_cmd_barrier(cb);

                    if (!sk2(128)) self.dispatchHadamardFwd(cb, self.buf_d, self.buf_d, self.sign_6144_off, self.buf_c, hp.n_head * hp.head_dim, 0);
                    metal_mod.metal_cmd_barrier(cb);
                    if (!sk2(2)) self.dispatchTernaryMatVec(cb, a.w.attn_output, self.buf_c, self.proj_out, hp.n_head * hp.head_dim, hp.n_embd);
                    metal_mod.metal_cmd_barrier(cb);

                    self.dispatchFfn(cb, a.w.post_attn_norm, a.w.ffn_gate, a.w.ffn_up, a.w.ffn_down);
                },
            }
        }

        if (compute_logits) {
            if (!sk2(128)) self.dispatchRmsNormAddHad(cb, self.output_norm_off, true, false);
            metal_mod.metal_cmd_barrier(cb);
            if (!sk2(16)) self.dispatchTernaryMatVec(cb, self.output_w, self.x_had, self.logits, hp.n_embd, hp.n_vocab);
            metal_mod.metal_cmd_barrier(cb);

            const nv: u32 = hp.n_vocab;
            const n_part: u32 = 256;
            metal_mod.metal_cmd_set_pipeline(cb, self.pipes.argmax_stage1);
            metal_mod.metal_cmd_set_buffer(cb, self.logits, 0, 0);
            metal_mod.metal_cmd_set_buffer(cb, self.argmax_part, 0, 1);
            metal_mod.metal_cmd_set_bytes(cb, &nv, @sizeOf(u32), 2);
            metal_mod.metal_cmd_dispatch(cb, n_part, 1, 1, 256, 1, 1);
            metal_mod.metal_cmd_barrier(cb);

            metal_mod.metal_cmd_set_pipeline(cb, self.pipes.argmax_stage2);
            metal_mod.metal_cmd_set_buffer(cb, self.argmax_part, 0, 0);
            metal_mod.metal_cmd_set_buffer(cb, self.argmax_out, 0, 1);
            metal_mod.metal_cmd_set_bytes(cb, &n_part, @sizeOf(u32), 2);
            metal_mod.metal_cmd_dispatch(cb, 1, 1, 1, 256, 1, 1);
        }

        var gpu_ms: f64 = 0;
        metal_mod.metal_cmd_end_and_wait(cb, &gpu_ms);
        if (std.c.getenv("LOCAL_INFER_DUMP_H") != null) {
            const h = Device.contentsSlice(f32, self.hidden, hp.n_embd);
            var ss: f64 = 0;
            for (h) |x| ss += @as(f64, x);
            std.debug.print("DUMPH pos={d} sum={e:.6} h[0..6]={e:.4} {e:.4} {e:.4} {e:.4} {e:.4} {e:.4}\n", .{ pos, ss, h[0], h[1], h[2], h[3], h[4], h[5] });
        }
        if (dump_logits and compute_logits) {
            for (Device.contentsSlice(f32, self.logits, hp.n_vocab)) |x| std.debug.print("LOGIT {e:.6}\n", .{x});
        }
        const out_id = if (compute_logits) Device.contentsSlice(u32, self.argmax_out, 1)[0] else 0;
        return .{ .next_token = out_id, .gpu_ms = gpu_ms };
    }

    fn dispatchBatchNorm(self: *const BonsaiModel, cb: *metal_mod.MetalCmdBuf, norm_w_off: u64, do_add: bool, m: u32) void {
        const args: [2]u32 = .{ self.hparams.n_embd, if (do_add) 1 else 0 };
        const eps: f32 = self.hparams.rms_eps;
        metal_mod.metal_cmd_set_pipeline(cb, self.pipes.rmsnorm_add_batch_f32);
        metal_mod.metal_cmd_set_buffer(cb, self.p_hidden, 0, 0);
        metal_mod.metal_cmd_set_buffer(cb, self.p_proj, 0, 1);
        metal_mod.metal_cmd_set_buffer(cb, self.weights_buf, norm_w_off, 2);
        metal_mod.metal_cmd_set_buffer(cb, self.p_hidden, 0, 3);
        metal_mod.metal_cmd_set_buffer(cb, self.p_xnorm, 0, 4);
        metal_mod.metal_cmd_set_bytes(cb, &eps, @sizeOf(f32), 5);
        metal_mod.metal_cmd_set_bytes(cb, &args, @sizeOf([2]u32), 6);
        metal_mod.metal_cmd_dispatch(cb, 1, m, 1, 256, 1, 1);
    }

    fn dispatchBatchHad(self: *const BonsaiModel, cb: *metal_mod.MetalCmdBuf, inp: *MetalBuffer, aux: *MetalBuffer, signs_off: u64, out: *MetalBuffer, width: u32, mode: u32, m: u32) void {
        const params: [2]u32 = .{ mode, width };
        const dual = mm_h16 and m % 64 == 0 and m <= prefill_bm and width % 64 == 0;
        metal_mod.metal_cmd_set_pipeline(cb, if (dual) self.pipes.hadamard_fwd_batch_dual else self.pipes.hadamard_fwd_batch_f32);
        metal_mod.metal_cmd_set_buffer(cb, inp, 0, 0);
        metal_mod.metal_cmd_set_buffer(cb, aux, 0, 1);
        metal_mod.metal_cmd_set_buffer(cb, self.signs_buf, signs_off, 2);
        metal_mod.metal_cmd_set_buffer(cb, out, 0, 3);
        metal_mod.metal_cmd_set_bytes(cb, &params, @sizeOf([2]u32), 4);
        if (dual) metal_mod.metal_cmd_set_buffer(cb, self.p_x16, 0, 5);
        x16_src = if (dual) out else null;
        metal_mod.metal_cmd_dispatch(cb, width / self.hparams.hadamard_block_size, m, 1, self.hparams.hadamard_block_size / 4, 1, 1);
    }

    fn dispatchBatchHadF16(self: *const BonsaiModel, cb: *metal_mod.MetalCmdBuf, inp: *MetalBuffer, aux: *MetalBuffer, signs_off: u64, out: *MetalBuffer, width: u32, mode: u32, m: u32) void {
        const params: [2]u32 = .{ mode, width };
        metal_mod.metal_cmd_set_pipeline(cb, self.pipes.hadamard_fwd_batch_f16);
        metal_mod.metal_cmd_set_buffer(cb, inp, 0, 0);
        metal_mod.metal_cmd_set_buffer(cb, aux, 0, 1);
        metal_mod.metal_cmd_set_buffer(cb, self.signs_buf, signs_off, 2);
        metal_mod.metal_cmd_set_buffer(cb, out, 0, 3);
        metal_mod.metal_cmd_set_bytes(cb, &params, @sizeOf([2]u32), 4);
        metal_mod.metal_cmd_dispatch(cb, width / self.hparams.hadamard_block_size, m, 1, self.hparams.hadamard_block_size / 4, 1, 1);
    }

    /// SINGLE SWAP POINT for the 5..8-row (wide verify) projection kernel. All batch
    /// projections (incl. the output head) funnel through dispatchBatchPq2MatMul, which
    /// calls this for m <= 8 when verifying wide. Currently mul_mm_pq2_vt8_bm8.
    fn dispatchVerifyProj(self: *const BonsaiModel, cb: *metal_mod.MetalCmdBuf, w: WeightRef, x_buf: *MetalBuffer, y_buf: *MetalBuffer, k: u32, n: u32, m: u32) void {
        defer self.maybeAblate(cb, y_buf, n, m);
        const dims: [3]u32 = .{ k, n, m };
        const pb = self.pq2_buf.?;
        const bk128 = self.wide_bk128 and n % 32 == 0;
        metal_mod.metal_cmd_set_pipeline(cb, if (bk128) self.pipes.pq2_bm8_bk128 else self.pipes.pq2_matmul[0]); // mul_mm_pq2_bm8_bk128 / mul_mm_pq2_vt8_bm8
        metal_mod.metal_cmd_set_buffer(cb, pb, w.pq2_qs_off, 0);
        metal_mod.metal_cmd_set_buffer(cb, pb, w.pq2_sc_off, 1);
        metal_mod.metal_cmd_set_buffer(cb, x_buf, 0, 2);
        metal_mod.metal_cmd_set_buffer(cb, y_buf, 0, 3);
        metal_mod.metal_cmd_set_bytes(cb, &dims, @sizeOf([3]u32), 4);
        if (bk128) metal_mod.metal_cmd_dispatch(cb, n / 32, 1, 1, 128, 1, 1) else metal_mod.metal_cmd_dispatch(cb, (n + 63) / 64, 1, 1, 32, 4, 1);
    }

    fn dispatchBatchPq2MatMul(self: *const BonsaiModel, cb: *metal_mod.MetalCmdBuf, w: WeightRef, x_buf: *MetalBuffer, y_buf: *MetalBuffer, k: u32, n: u32, m: u32) void {
        if (m <= 8) return self.dispatchVerifyProj(cb, w, x_buf, y_buf, k, n, m);
        defer self.maybeAblate(cb, y_buf, n, m);
        const dims: [3]u32 = .{ k, n, m };
        const pb = self.pq2_buf.?;
        defer {
            if (x16_src == y_buf) x16_src = null;
        }
        if (m % 64 == 0 and n % 128 == 0 and k % 128 == 0 and !mm_n128_off) {
            const h16 = mm_h16 and x16_src == x_buf;
            metal_mod.metal_cmd_set_pipeline(cb, if (h16) self.pipes.mm_pq2_h64 else self.pipes.mm_pq2_n128);
            metal_mod.metal_cmd_set_buffer(cb, pb, w.pq2_qs_off, 0);
            metal_mod.metal_cmd_set_buffer(cb, pb, w.pq2_sc_off, 1);
            metal_mod.metal_cmd_set_buffer(cb, if (h16) self.p_x16 else x_buf, 0, 2);
            metal_mod.metal_cmd_set_buffer(cb, y_buf, 0, 3);
            metal_mod.metal_cmd_set_bytes(cb, &dims, @sizeOf([3]u32), 4);
            metal_mod.metal_cmd_dispatch(cb, n / 128, m / 64, 1, 256, 1, 1);
            return;
        }
        const tile_index: u2 = if (m <= 8) 0 else if (m <= 16) 1 else if (m <= 32) 2 else 3;
        const tile_m = @as(u32, 8) << tile_index;
        metal_mod.metal_cmd_set_pipeline(cb, self.pipes.pq2_matmul[tile_index]);
        metal_mod.metal_cmd_set_buffer(cb, pb, w.pq2_qs_off, 0);
        metal_mod.metal_cmd_set_buffer(cb, pb, w.pq2_sc_off, 1);
        metal_mod.metal_cmd_set_buffer(cb, x_buf, 0, 2);
        metal_mod.metal_cmd_set_buffer(cb, y_buf, 0, 3);
        metal_mod.metal_cmd_set_bytes(cb, &dims, @sizeOf([3]u32), 4);
        metal_mod.metal_cmd_dispatch(cb, (n + 63) / 64, (m + tile_m - 1) / tile_m, 1, 32, 4, 1);
    }

    /// LUT projection (PQ2-vt8 weights read directly) for 5..8 rows; down=true selects the K=17408 kernel.
    fn dispatchLutProj(self: *const BonsaiModel, cb: *metal_mod.MetalCmdBuf, w: WeightRef, x_buf: *MetalBuffer, y_buf: *MetalBuffer, k: u32, n: u32, m: u32, down: bool) void {
        defer self.maybeAblate(cb, y_buf, n, m);
        const dims: [4]u32 = .{ k, n, m, 8 };
        const pb = self.pq2_buf.?;
        metal_mod.metal_cmd_set_pipeline(cb, if (down) self.pipes.lut_ffn_down else self.pipes.lut_ffn_gu);
        metal_mod.metal_cmd_set_buffer(cb, pb, w.pq2_qs_off, 0);
        metal_mod.metal_cmd_set_buffer(cb, pb, w.pq2_sc_off, 1);
        metal_mod.metal_cmd_set_buffer(cb, x_buf, 0, 2);
        metal_mod.metal_cmd_set_buffer(cb, y_buf, 0, 3);
        metal_mod.metal_cmd_set_bytes(cb, &dims, @sizeOf([4]u32), 4);
        metal_mod.metal_cmd_dispatch(cb, if (down) n / 256 else n / 1024, 1, 1, 256, 1, 1);
    }

    fn dispatchBatchFfn(self: *const BonsaiModel, cb: *metal_mod.MetalCmdBuf, post_attn_norm: u64, w_gate: WeightRef, w_up: WeightRef, w_down: WeightRef, m: u32) void {
        const hp = self.hparams;
        self.dispatchBatchNorm(cb, post_attn_norm, true, m);
        metal_mod.metal_cmd_barrier(cb);
        self.dispatchBatchHad(cb, self.p_xnorm, self.p_xnorm, self.sign_5120_off, self.p_xhad, hp.n_embd, 0, m);
        metal_mod.metal_cmd_barrier(cb);

        const lut = self.lut_ffn and m >= 5 and m <= 8;
        if (lut) {
            self.dispatchLutProj(cb, w_gate, self.p_xhad, self.p_a, hp.n_embd, hp.n_ff, m, false);
            self.dispatchLutProj(cb, w_up, self.p_xhad, self.p_b, hp.n_embd, hp.n_ff, m, false);
        } else {
            self.dispatchBatchPq2MatMul(cb, w_gate, self.p_xhad, self.p_a, hp.n_embd, hp.n_ff, m);
            self.dispatchBatchPq2MatMul(cb, w_up, self.p_xhad, self.p_b, hp.n_embd, hp.n_ff, m);
        }
        metal_mod.metal_cmd_barrier(cb);

        self.dispatchBatchHad(cb, self.p_a, self.p_b, self.sign_17408_off, self.p_c, hp.n_ff, 1, m);
        metal_mod.metal_cmd_barrier(cb);
        if (lut) {
            self.dispatchLutProj(cb, w_down, self.p_c, self.p_proj, hp.n_ff, hp.n_embd, m, true);
        } else {
            self.dispatchBatchPq2MatMul(cb, w_down, self.p_c, self.p_proj, hp.n_ff, hp.n_embd, m);
        }
        metal_mod.metal_cmd_barrier(cb);
    }

    /// FFN with the last ane_rows rows on the ANE. Ends the current command buffer (after the FFN input is
    /// ready), runs the GPU half in a second one while the ANE runs, and returns a fresh one in cbp.
    fn dispatchBatchFfnAne(self: *BonsaiModel, cbp: **metal_mod.MetalCmdBuf, gpu_ms: *f64, li: usize, post_attn_norm: u64, w_gate: WeightRef, w_up: WeightRef, w_down: WeightRef, m: u32) !void {
        const hp = self.hparams;
        const ar = @min(self.ane_rows, (m / 128) * 128);
        const mg = m - ar;
        const n_slices = ar / 128;
        const slice_bytes: u64 = @as(u64, hp.n_embd) * 128 * 2;
        var cb = cbp.*;
        self.dispatchBatchNorm(cb, post_attn_norm, true, m);
        metal_mod.metal_cmd_barrier(cb);
        self.dispatchBatchHad(cb, self.p_xnorm, self.p_xnorm, self.sign_5120_off, self.p_xhad, hp.n_embd, 0, m);
        metal_mod.metal_cmd_barrier(cb);
        for (0..n_slices) |si| {
            const pp: [2]u32 = .{ mg + @as(u32, @intCast(si)) * 128, 128 };
            metal_mod.metal_cmd_set_pipeline(cb, self.pipes.ane_pack_x);
            metal_mod.metal_cmd_set_buffer(cb, self.p_x16, 0, 0);
            metal_mod.metal_cmd_set_buffer(cb, self.p_ane_x.?, @as(u64, si) * slice_bytes, 1);
            metal_mod.metal_cmd_set_bytes(cb, &pp, @sizeOf([2]u32), 2);
            metal_mod.metal_cmd_dispatch(cb, hp.n_embd / 64, 128, 1, 64, 1, 1);
        }
        var ms: f64 = 0;
        metal_mod.metal_cmd_end_and_wait(cb, &ms);
        gpu_ms.* += ms;

        if (mg > 0) {
            cb = try self.dev.beginCmd(true, false);
            x16_src = self.p_xhad; // p_x16 still holds the f16 copy of p_xhad (rows 0..m)
            self.dispatchBatchPq2MatMul(cb, w_gate, self.p_xhad, self.p_a, hp.n_embd, hp.n_ff, mg);
            x16_src = self.p_xhad;
            self.dispatchBatchPq2MatMul(cb, w_up, self.p_xhad, self.p_b, hp.n_embd, hp.n_ff, mg);
            metal_mod.metal_cmd_barrier(cb);
            self.dispatchBatchHad(cb, self.p_a, self.p_b, self.sign_17408_off, self.p_c, hp.n_ff, 1, mg);
            metal_mod.metal_cmd_barrier(cb);
            self.dispatchBatchPq2MatMul(cb, w_down, self.p_c, self.p_proj, hp.n_ff, hp.n_embd, mg);
            metal_mod.metal_cmd_commit(cb);
        }

        const ax_base: [*]u8 = @ptrCast(metal_mod.metal_buffer_contents(self.p_ane_x.?).?);
        const ay_base: [*]u8 = @ptrCast(metal_mod.metal_buffer_contents(self.p_ane_y.?).?);
        const t0 = aneNowNs();
        var ok = true;
        for (0..n_slices) |si| {
            const off = si * @as(usize, @intCast(slice_bytes));
            if (!metal_mod.ane_model_predict(self.ane_models[li].?, ax_base + off, ay_base + off, hp.n_embd, hp.n_embd, 128)) {
                ok = false;
                break;
            }
        }
        self.ane_ms += @as(f64, @floatFromInt(aneNowNs() - t0)) / 1e6;
        if (mg > 0) {
            metal_mod.metal_cmd_wait_release(cb, &ms);
            gpu_ms.* += ms;
        }

        cb = try self.dev.beginCmd(true, false);
        if (ok) {
            for (0..n_slices) |si| {
                const pp: [2]u32 = .{ mg + @as(u32, @intCast(si)) * 128, 128 };
                metal_mod.metal_cmd_set_pipeline(cb, self.pipes.ane_unpack_y);
                metal_mod.metal_cmd_set_buffer(cb, self.p_ane_y.?, @as(u64, si) * slice_bytes, 0);
                metal_mod.metal_cmd_set_buffer(cb, self.p_proj, 0, 1);
                metal_mod.metal_cmd_set_bytes(cb, &pp, @sizeOf([2]u32), 2);
                metal_mod.metal_cmd_dispatch(cb, hp.n_embd / 64, 128, 1, 64, 1, 1);
            }
        } else {
            std.debug.print("[ane] prediction failed at layer {d}; ANE FFN disabled, GPU fallback\n", .{li});
            self.ane_on = false;
            // recompute the ANE rows on the GPU: rerun the whole FFN (rows 0..m) from p_xnorm
            self.dispatchBatchHad(cb, self.p_xnorm, self.p_xnorm, self.sign_5120_off, self.p_xhad, hp.n_embd, 0, m);
            metal_mod.metal_cmd_barrier(cb);
            self.dispatchBatchPq2MatMul(cb, w_gate, self.p_xhad, self.p_a, hp.n_embd, hp.n_ff, m);
            self.dispatchBatchPq2MatMul(cb, w_up, self.p_xhad, self.p_b, hp.n_embd, hp.n_ff, m);
            metal_mod.metal_cmd_barrier(cb);
            self.dispatchBatchHad(cb, self.p_a, self.p_b, self.sign_17408_off, self.p_c, hp.n_ff, 1, m);
            metal_mod.metal_cmd_barrier(cb);
            self.dispatchBatchPq2MatMul(cb, w_down, self.p_c, self.p_proj, hp.n_ff, hp.n_embd, m);
        }
        metal_mod.metal_cmd_barrier(cb);
        cbp.* = cb;
    }

    fn dispatchBatchGdnProjAne(self: *BonsaiModel, cbp: **metal_mod.MetalCmdBuf, gpu_ms: *f64, li: usize, w_qkv: WeightRef, w_gate: WeightRef, conv_dim: u32, m: u32) !void {
        const hp = self.hparams;
        const ar = @min(self.ane_rows, (m / 128) * 128);
        const mg = m - ar;
        const n_slices = ar / 128;
        const x_slice_bytes: u64 = @as(u64, hp.n_embd) * 128 * 2;
        const c_out = conv_dim + hp.ssm_d_inner;
        const y_slice_bytes: u64 = @as(u64, c_out) * 128 * 2;
        var cb = cbp.*;
        for (0..n_slices) |si| {
            const pp: [2]u32 = .{ mg + @as(u32, @intCast(si)) * 128, 128 };
            metal_mod.metal_cmd_set_pipeline(cb, self.pipes.ane_pack_x);
            metal_mod.metal_cmd_set_buffer(cb, self.p_x16, 0, 0);
            metal_mod.metal_cmd_set_buffer(cb, self.p_ane_x.?, @as(u64, si) * x_slice_bytes, 1);
            metal_mod.metal_cmd_set_bytes(cb, &pp, @sizeOf([2]u32), 2);
            metal_mod.metal_cmd_dispatch(cb, hp.n_embd / 64, 128, 1, 64, 1, 1);
        }
        var ms: f64 = 0;
        metal_mod.metal_cmd_end_and_wait(cb, &ms);
        gpu_ms.* += ms;

        if (mg > 0) {
            cb = try self.dev.beginCmd(true, false);
            x16_src = self.p_xhad;
            self.dispatchBatchPq2MatMul(cb, w_qkv, self.p_xhad, self.p_a, hp.n_embd, conv_dim, mg);
            x16_src = self.p_xhad;
            self.dispatchBatchPq2MatMul(cb, w_gate, self.p_xhad, self.p_b, hp.n_embd, hp.ssm_d_inner, mg);
            metal_mod.metal_cmd_commit(cb);
        }

        const ax_base: [*]u8 = @ptrCast(metal_mod.metal_buffer_contents(self.p_ane_x.?).?);
        const ay_base: [*]u8 = @ptrCast(metal_mod.metal_buffer_contents(self.p_ane_proj_y.?).?);
        const t0 = aneNowNs();
        var ok = true;
        for (0..n_slices) |si| {
            const xoff = si * @as(usize, @intCast(x_slice_bytes));
            const yoff = si * @as(usize, @intCast(y_slice_bytes));
            if (!metal_mod.ane_model_predict(self.ane_proj_models[li].?, ax_base + xoff, ay_base + yoff, hp.n_embd, c_out, 128)) {
                ok = false;
                break;
            }
        }
        self.ane_ms += @as(f64, @floatFromInt(aneNowNs() - t0)) / 1e6;
        if (mg > 0) {
            metal_mod.metal_cmd_wait_release(cb, &ms);
            gpu_ms.* += ms;
        }

        cb = try self.dev.beginCmd(true, false);
        if (ok) {
            for (0..n_slices) |si| {
                const pp: [4]u32 = .{ mg + @as(u32, @intCast(si)) * 128, 128, conv_dim, hp.ssm_d_inner };
                metal_mod.metal_cmd_set_pipeline(cb, self.pipes.ane_unpack_split2);
                metal_mod.metal_cmd_set_buffer(cb, self.p_ane_proj_y.?, @as(u64, si) * y_slice_bytes, 0);
                metal_mod.metal_cmd_set_buffer(cb, self.p_a, 0, 1);
                metal_mod.metal_cmd_set_buffer(cb, self.p_b, 0, 2);
                metal_mod.metal_cmd_set_bytes(cb, &pp, @sizeOf([4]u32), 3);
                metal_mod.metal_cmd_dispatch(cb, c_out / 64, 128, 1, 64, 1, 1);
            }
        } else {
            std.debug.print("[ane] proj prediction failed at GDN layer {d}; ANE proj disabled\n", .{li});
            self.ane_proj_on = false;
            self.dispatchBatchPq2MatMul(cb, w_qkv, self.p_xhad, self.p_a, hp.n_embd, conv_dim, m);
            self.dispatchBatchPq2MatMul(cb, w_gate, self.p_xhad, self.p_b, hp.n_embd, hp.ssm_d_inner, m);
        }
        metal_mod.metal_cmd_barrier(cb);
        cbp.* = cb;
    }

    fn dispatchBatchAttnProjAne(self: *BonsaiModel, cbp: **metal_mod.MetalCmdBuf, gpu_ms: *f64, li: usize, w_q: WeightRef, w_k: WeightRef, w_v: WeightRef, m: u32) !void {
        const hp = self.hparams;
        const ar = @min(self.ane_rows, (m / 128) * 128);
        const mg = m - ar;
        const n_slices = ar / 128;
        const x_slice_bytes: u64 = @as(u64, hp.n_embd) * 128 * 2;
        const q2_dim = hp.n_head * hp.head_dim * 2;
        const kv_dim = hp.n_head_kv * hp.head_dim;
        const c_out = q2_dim + 2 * kv_dim;
        const y_slice_bytes: u64 = @as(u64, c_out) * 128 * 2;
        var cb = cbp.*;
        for (0..n_slices) |si| {
            const pp: [2]u32 = .{ mg + @as(u32, @intCast(si)) * 128, 128 };
            metal_mod.metal_cmd_set_pipeline(cb, self.pipes.ane_pack_x);
            metal_mod.metal_cmd_set_buffer(cb, self.p_x16, 0, 0);
            metal_mod.metal_cmd_set_buffer(cb, self.p_ane_x.?, @as(u64, si) * x_slice_bytes, 1);
            metal_mod.metal_cmd_set_bytes(cb, &pp, @sizeOf([2]u32), 2);
            metal_mod.metal_cmd_dispatch(cb, hp.n_embd / 64, 128, 1, 64, 1, 1);
        }
        var ms: f64 = 0;
        metal_mod.metal_cmd_end_and_wait(cb, &ms);
        gpu_ms.* += ms;

        if (mg > 0) {
            cb = try self.dev.beginCmd(true, false);
            x16_src = self.p_xhad;
            self.dispatchBatchPq2MatMul(cb, w_q, self.p_xhad, self.p_a, hp.n_embd, q2_dim, mg);
            x16_src = self.p_xhad;
            self.dispatchBatchPq2MatMul(cb, w_k, self.p_xhad, self.p_c, hp.n_embd, kv_dim, mg);
            x16_src = self.p_xhad;
            self.dispatchBatchPq2MatMul(cb, w_v, self.p_xhad, self.p_d, hp.n_embd, kv_dim, mg);
            metal_mod.metal_cmd_commit(cb);
        }

        const ax_base: [*]u8 = @ptrCast(metal_mod.metal_buffer_contents(self.p_ane_x.?).?);
        const ay_base: [*]u8 = @ptrCast(metal_mod.metal_buffer_contents(self.p_ane_proj_y.?).?);
        const t0 = aneNowNs();
        var ok = true;
        for (0..n_slices) |si| {
            const xoff = si * @as(usize, @intCast(x_slice_bytes));
            const yoff = si * @as(usize, @intCast(y_slice_bytes));
            if (!metal_mod.ane_model_predict(self.ane_proj_models[li].?, ax_base + xoff, ay_base + yoff, hp.n_embd, c_out, 128)) {
                ok = false;
                break;
            }
        }
        self.ane_ms += @as(f64, @floatFromInt(aneNowNs() - t0)) / 1e6;
        if (mg > 0) {
            metal_mod.metal_cmd_wait_release(cb, &ms);
            gpu_ms.* += ms;
        }

        cb = try self.dev.beginCmd(true, false);
        if (ok) {
            for (0..n_slices) |si| {
                const pp: [4]u32 = .{ mg + @as(u32, @intCast(si)) * 128, 128, q2_dim, kv_dim };
                metal_mod.metal_cmd_set_pipeline(cb, self.pipes.ane_unpack_split3);
                metal_mod.metal_cmd_set_buffer(cb, self.p_ane_proj_y.?, @as(u64, si) * y_slice_bytes, 0);
                metal_mod.metal_cmd_set_buffer(cb, self.p_a, 0, 1);
                metal_mod.metal_cmd_set_buffer(cb, self.p_c, 0, 2);
                metal_mod.metal_cmd_set_buffer(cb, self.p_d, 0, 3);
                metal_mod.metal_cmd_set_bytes(cb, &pp, @sizeOf([4]u32), 4);
                metal_mod.metal_cmd_dispatch(cb, c_out / 64, 128, 1, 64, 1, 1);
            }
        } else {
            std.debug.print("[ane] proj prediction failed at attn layer {d}; ANE proj disabled\n", .{li});
            self.ane_proj_on = false;
            self.dispatchBatchPq2MatMul(cb, w_q, self.p_xhad, self.p_a, hp.n_embd, q2_dim, m);
            self.dispatchBatchPq2MatMul(cb, w_k, self.p_xhad, self.p_c, hp.n_embd, kv_dim, m);
            self.dispatchBatchPq2MatMul(cb, w_v, self.p_xhad, self.p_d, hp.n_embd, kv_dim, m);
        }
        metal_mod.metal_cmd_barrier(cb);
        cbp.* = cb;
    }

    pub fn stepPrefillBatch(self: *BonsaiModel, tokens: []const u32, start_pos: u32, compute_last_logits: bool, all_ids: ?[]u32) !struct { next_token: u32, gpu_ms: f64 } {
        const hp = self.hparams;
        const m: u32 = @intCast(tokens.len);
        std.debug.assert(m >= 1 and m <= prefill_bm and self.pq2_buf != null);

        @memcpy(Device.contentsSlice(u32, self.p_toks, m), tokens);
        var cb = try self.dev.beginCmd(true, false);
        var ane_gpu_ms: f64 = 0;

        {
            metal_mod.metal_cmd_set_pipeline(cb, self.pipes.embed_q2_0_inv_had_batch);
            metal_mod.metal_cmd_set_buffer(cb, self.weights_buf, self.token_embd_off, 0);
            metal_mod.metal_cmd_set_buffer(cb, self.signs_buf, self.sign_5120_off, 1);
            metal_mod.metal_cmd_set_buffer(cb, self.p_toks, 0, 2);
            metal_mod.metal_cmd_set_buffer(cb, self.p_hidden, 0, 3);
            metal_mod.metal_cmd_set_bytes(cb, &hp.n_embd, @sizeOf(u32), 4);
            metal_mod.metal_cmd_dispatch(cb, hp.n_embd / self.hparams.hadamard_block_size, m, 1, self.hparams.hadamard_block_size / 4, 1, 1);
            self.maybeAblate(cb, self.p_hidden, hp.n_embd, m); // embedding is a residual writer
            metal_mod.metal_cmd_barrier(cb);
        }

        const conv_dim = hp.ssm_n_group * hp.ssm_d_state * 2 + hp.ssm_d_inner;
        const eps: f32 = hp.rms_eps;
        const ar_m = @min(self.ane_rows, (m / 128) * 128);
        const use_ane_m = m >= 128 and (m - ar_m) % 64 == 0 and mm_h16;

        for (self.layers, 0..) |layer, li| {
            switch (layer) {
                .gdn => |g| {
                    self.dispatchBatchNorm(cb, g.w.attn_norm, li > 0, m);
                    metal_mod.metal_cmd_barrier(cb);

                    self.dispatchBatchHad(cb, self.p_xnorm, self.p_xnorm, self.sign_5120_off, self.p_xhad, hp.n_embd, 0, m);
                    {
                        const ab_dims: [3]u32 = .{ hp.n_embd / 4, hp.ssm_dt_rank, m };
                        metal_mod.metal_cmd_set_pipeline(cb, self.pipes.mul_mm_f32_pair);
                        metal_mod.metal_cmd_set_buffer(cb, self.weights_buf, g.w.ssm_alpha, 0);
                        metal_mod.metal_cmd_set_buffer(cb, self.weights_buf, g.w.ssm_beta, 1);
                        metal_mod.metal_cmd_set_buffer(cb, self.p_xnorm, 0, 2);
                        metal_mod.metal_cmd_set_buffer(cb, self.p_alpha, 0, 3);
                        metal_mod.metal_cmd_set_buffer(cb, self.p_beta, 0, 4);
                        metal_mod.metal_cmd_set_bytes(cb, &ab_dims, @sizeOf([3]u32), 5);
                        if (!sk(32)) metal_mod.metal_cmd_dispatch(cb, hp.ssm_dt_rank, (m + 7) / 8, 1, 128, 1, 1);
                    }
                    metal_mod.metal_cmd_barrier(cb);

                    if (!sk(1)) {
                        if (self.ane_proj_on and use_ane_m and self.ane_proj_models[li] != null)
                            try self.dispatchBatchGdnProjAne(&cb, &ane_gpu_ms, li, g.w.attn_qkv, g.w.attn_gate, conv_dim, m)
                        else {
                            self.dispatchBatchPq2MatMul(cb, g.w.attn_qkv, self.p_xhad, self.p_a, hp.n_embd, conv_dim, m);
                            self.dispatchBatchPq2MatMul(cb, g.w.attn_gate, self.p_xhad, self.p_b, hp.n_embd, hp.ssm_d_inner, m);
                            metal_mod.metal_cmd_barrier(cb);
                        }
                    } else metal_mod.metal_cmd_barrier(cb);

                    const conv_m: [3]u32 = .{ conv_dim, m, if (all_ids != null and g.conv_checkpoints != null) @min(7, m - 1) else 0 };
                    metal_mod.metal_cmd_set_pipeline(cb, self.pipes.gdn_conv_silu_batch);
                    metal_mod.metal_cmd_set_buffer(cb, self.p_a, 0, 0);
                    metal_mod.metal_cmd_set_buffer(cb, self.weights_buf, g.w.ssm_conv1d, 1);
                    metal_mod.metal_cmd_set_buffer(cb, g.conv_state[self.gdn_buf_idx].?, 0, 2);
                    metal_mod.metal_cmd_set_buffer(cb, self.p_c, 0, 3);
                    metal_mod.metal_cmd_set_bytes(cb, &conv_m, @sizeOf([3]u32), 4);
                    metal_mod.metal_cmd_set_buffer(cb, g.conv_checkpoints orelse g.conv_state[self.gdn_buf_idx].?, 0, 5);
                    if (!sk(32)) metal_mod.metal_cmd_dispatch(cb, (conv_dim + 255) / 256, 1, 1, 256, 1, 1);
                    metal_mod.metal_cmd_barrier(cb);

                    metal_mod.metal_cmd_set_pipeline(cb, self.pipes.gdn_qk_l2norm_batch);
                    metal_mod.metal_cmd_set_buffer(cb, self.p_c, 0, 0);
                    metal_mod.metal_cmd_set_bytes(cb, &eps, @sizeOf(f32), 1);
                    metal_mod.metal_cmd_set_bytes(cb, &conv_dim, @sizeOf(u32), 2);
                    if (!sk(32)) metal_mod.metal_cmd_dispatch(cb, hp.ssm_n_group * 2, m, 1, 128, 1, 1);
                    metal_mod.metal_cmd_barrier(cb);

                    metal_mod.metal_cmd_set_pipeline(cb, self.pipes.gdn_recurrence_batch);
                    metal_mod.metal_cmd_set_buffer(cb, self.p_c, 0, 0);
                    metal_mod.metal_cmd_set_buffer(cb, self.p_alpha, 0, 1);
                    metal_mod.metal_cmd_set_buffer(cb, self.p_beta, 0, 2);
                    metal_mod.metal_cmd_set_buffer(cb, self.weights_buf, g.w.ssm_a, 3);
                    metal_mod.metal_cmd_set_buffer(cb, self.weights_buf, g.w.ssm_dt_bias, 4);
                    metal_mod.metal_cmd_set_buffer(cb, g.ssm_state[self.gdn_buf_idx].?, 0, 5);
                    metal_mod.metal_cmd_set_buffer(cb, self.p_d, 0, 6);
                    metal_mod.metal_cmd_set_bytes(cb, &conv_m, @sizeOf([3]u32), 7);
                    metal_mod.metal_cmd_set_buffer(cb, g.ssm_checkpoints orelse g.ssm_state[self.gdn_buf_idx].?, 0, 8);
                    if (!sk(32)) metal_mod.metal_cmd_dispatch(cb, 32, hp.ssm_dt_rank, 1, 32, 4, 1);
                    metal_mod.metal_cmd_barrier(cb);

                    metal_mod.metal_cmd_set_pipeline(cb, self.pipes.gdn_norm_gated_batch);
                    metal_mod.metal_cmd_set_buffer(cb, self.p_d, 0, 0);
                    metal_mod.metal_cmd_set_buffer(cb, self.p_b, 0, 1);
                    metal_mod.metal_cmd_set_buffer(cb, self.weights_buf, g.w.ssm_norm, 2);
                    metal_mod.metal_cmd_set_buffer(cb, self.signs_buf, self.sign_6144_off, 3);
                    metal_mod.metal_cmd_set_buffer(cb, self.p_c, 0, 4);
                    metal_mod.metal_cmd_set_bytes(cb, &eps, @sizeOf(f32), 5);
                    if (!sk(32)) metal_mod.metal_cmd_dispatch(cb, hp.ssm_dt_rank, m, 1, 128, 1, 1);
                    metal_mod.metal_cmd_barrier(cb);

                    self.dispatchBatchHad(cb, self.p_c, self.p_c, self.sign_6144_off, self.p_d, hp.ssm_d_inner, 3, m);
                    metal_mod.metal_cmd_barrier(cb);
                    if (!sk(1)) self.dispatchBatchPq2MatMul(cb, g.w.ssm_out, self.p_d, self.p_proj, hp.ssm_d_inner, hp.n_embd, m);
                    metal_mod.metal_cmd_barrier(cb);

                    if (!sk(4)) {
                        if (self.ane_on and use_ane_m and self.ane_models[li] != null)
                            try self.dispatchBatchFfnAne(&cb, &ane_gpu_ms, li, g.w.post_attn_norm, g.w.ffn_gate, g.w.ffn_up, g.w.ffn_down, m)
                        else
                            self.dispatchBatchFfn(cb, g.w.post_attn_norm, g.w.ffn_gate, g.w.ffn_up, g.w.ffn_down, m);
                    }
                },
                .attn => |a| {
                    self.dispatchBatchNorm(cb, a.w.attn_norm, li > 0, m);
                    metal_mod.metal_cmd_barrier(cb);
                    self.dispatchBatchHad(cb, self.p_xnorm, self.p_xnorm, self.sign_5120_off, self.p_xhad, hp.n_embd, 0, m);
                    metal_mod.metal_cmd_barrier(cb);

                    if (!sk(2)) {
                        if (self.ane_proj_on and use_ane_m and self.ane_proj_models[li] != null)
                            try self.dispatchBatchAttnProjAne(&cb, &ane_gpu_ms, li, a.w.attn_q, a.w.attn_k, a.w.attn_v, m)
                        else {
                            self.dispatchBatchPq2MatMul(cb, a.w.attn_q, self.p_xhad, self.p_a, hp.n_embd, hp.n_head * hp.head_dim * 2, m);
                            self.dispatchBatchPq2MatMul(cb, a.w.attn_k, self.p_xhad, self.p_c, hp.n_embd, hp.n_head_kv * hp.head_dim, m);
                            self.dispatchBatchPq2MatMul(cb, a.w.attn_v, self.p_xhad, self.p_d, hp.n_embd, hp.n_head_kv * hp.head_dim, m);
                            metal_mod.metal_cmd_barrier(cb);
                        }
                    } else metal_mod.metal_cmd_barrier(cb);

                    const pos_rope: [2]u32 = .{ start_pos, hp.rope_dim_count };
                    const rp_params: [2]f32 = .{ eps, hp.rope_freq_base };
                    const gate_byte_off: u64 = @as(u64, m) * hp.n_head_kv * hp.head_dim * 4;
                    metal_mod.metal_cmd_set_pipeline(cb, self.pipes.attn_prep_norm_rope_kv_batch);
                    metal_mod.metal_cmd_set_buffer(cb, self.p_a, 0, 0);
                    metal_mod.metal_cmd_set_buffer(cb, self.p_c, 0, 1);
                    metal_mod.metal_cmd_set_buffer(cb, self.p_d, 0, 2);
                    metal_mod.metal_cmd_set_buffer(cb, self.weights_buf, a.w.attn_q_norm, 3);
                    metal_mod.metal_cmd_set_buffer(cb, self.weights_buf, a.w.attn_k_norm, 4);
                    metal_mod.metal_cmd_set_buffer(cb, self.p_b, 0, 5);
                    metal_mod.metal_cmd_set_buffer(cb, self.p_c, gate_byte_off, 6);
                    metal_mod.metal_cmd_set_buffer(cb, a.k_cache, 0, 7);
                    metal_mod.metal_cmd_set_buffer(cb, a.v_cache, 0, 8);
                    metal_mod.metal_cmd_set_bytes(cb, &pos_rope, @sizeOf([2]u32), 9);
                    metal_mod.metal_cmd_set_bytes(cb, &rp_params, @sizeOf([2]f32), 10);
                    if (!sk(16)) metal_mod.metal_cmd_dispatch(cb, hp.n_head + hp.n_head_kv, m, 1, hp.head_dim, 1, 1);
                    metal_mod.metal_cmd_barrier(cb);

                    if (self.wide_attn and all_ids != null and start_pos + m >= 128) {
                        const splits: u32 = 32;
                        const params: [3]u32 = .{ start_pos, splits, m };
                        metal_mod.metal_cmd_set_pipeline(cb, self.pipes.attn_gqa_split_kv_tN);
                        metal_mod.metal_cmd_set_buffer(cb, self.p_b, 0, 0);
                        metal_mod.metal_cmd_set_buffer(cb, a.k_cache, 0, 1);
                        metal_mod.metal_cmd_set_buffer(cb, a.v_cache, 0, 2);
                        metal_mod.metal_cmd_set_buffer(cb, self.attn_split_buf, 0, 3);
                        metal_mod.metal_cmd_set_bytes(cb, &params, @sizeOf([3]u32), 4);
                        if (!sk(16)) metal_mod.metal_cmd_dispatch(cb, hp.n_head_kv, splits, (m + 3) / 4, 32, hp.n_head / hp.n_head_kv, 1);
                        metal_mod.metal_cmd_barrier(cb);
                        metal_mod.metal_cmd_set_pipeline(cb, self.pipes.attn_gqa_split_merge_t2);
                        metal_mod.metal_cmd_set_buffer(cb, self.attn_split_buf, 0, 0);
                        metal_mod.metal_cmd_set_buffer(cb, self.p_c, gate_byte_off, 1);
                        metal_mod.metal_cmd_set_buffer(cb, self.p_d, 0, 2);
                        metal_mod.metal_cmd_set_bytes(cb, &splits, @sizeOf(u32), 3);
                        if (!sk(16)) metal_mod.metal_cmd_dispatch(cb, hp.n_head, m, 1, hp.head_dim, 1, 1);
                    } else {
                    const run_old = (attn_mode == 1) or attn_compare;
                    if (attn_mode != 1 and attn_mode != 2) {
                        const fp = switch (attn_mode) {
                            4 => self.pipes.attn_gqa_flash_prefill_gated_rb2,
                            5 => self.pipes.attn_gqa_flash_prefill_gated_rb4,
                            6 => self.pipes.attn_flash_pipe,
                            7 => self.pipes.attn_flash_pv,
                            else => self.pipes.attn_gqa_flash_prefill_gated,
                        };
                        const rb: u32 = switch (attn_mode) {
                            4, 6, 7 => 2,
                            5 => 4,
                            else => 1,
                        };
                        metal_mod.metal_cmd_set_pipeline(cb, fp);
                        metal_mod.metal_cmd_set_buffer(cb, self.p_b, 0, 0);
                        metal_mod.metal_cmd_set_buffer(cb, self.p_c, gate_byte_off, 1);
                        metal_mod.metal_cmd_set_buffer(cb, a.k_cache, 0, 2);
                        metal_mod.metal_cmd_set_buffer(cb, a.v_cache, 0, 3);
                        metal_mod.metal_cmd_set_buffer(cb, self.p_d, 0, 4);
                        metal_mod.metal_cmd_set_bytes(cb, &start_pos, @sizeOf(u32), 5);
                        metal_mod.metal_cmd_set_bytes(cb, &m, @sizeOf(u32), 6);
                        if (!sk(16)) metal_mod.metal_cmd_dispatch(cb, hp.n_head_kv, (m + 8 * rb - 1) / (8 * rb), 1, (hp.n_head / hp.n_head_kv) * 32 * rb, 1, 1);
                        metal_mod.metal_cmd_barrier(cb);
                    }
                    if (run_old) {
                        const out_buf = if (attn_compare) self.cmp_d else self.p_d;
                        metal_mod.metal_cmd_set_pipeline(cb, self.pipes.attn_gqa_causal_batch_gated);
                        metal_mod.metal_cmd_set_buffer(cb, self.p_b, 0, 0);
                        metal_mod.metal_cmd_set_buffer(cb, self.p_c, gate_byte_off, 1);
                        metal_mod.metal_cmd_set_buffer(cb, a.k_cache, 0, 2);
                        metal_mod.metal_cmd_set_buffer(cb, a.v_cache, 0, 3);
                        metal_mod.metal_cmd_set_buffer(cb, out_buf, 0, 4);
                        metal_mod.metal_cmd_set_bytes(cb, &start_pos, @sizeOf(u32), 5);
                        metal_mod.metal_cmd_dispatch(cb, hp.n_head, m, 1, hp.head_dim, 1, 1);
                        if (attn_compare) {
                            metal_mod.metal_cmd_barrier(cb);
                            const nn: u32 = m * hp.n_head * hp.head_dim;
                            metal_mod.metal_cmd_set_pipeline(cb, self.pipes.attn_cmp_stats);
                            metal_mod.metal_cmd_set_buffer(cb, self.cmp_d, 0, 0);
                            metal_mod.metal_cmd_set_buffer(cb, self.p_d, 0, 1);
                            metal_mod.metal_cmd_set_bytes(cb, &nn, @sizeOf(u32), 2);
                            metal_mod.metal_cmd_set_buffer(cb, self.cmp_stats, 0, 3);
                            metal_mod.metal_cmd_dispatch(cb, 1, 1, 1, 1024, 1, 1);
                        }
                        }
                    }
                    metal_mod.metal_cmd_barrier(cb);

                    self.dispatchBatchHad(cb, self.p_d, self.p_d, self.sign_6144_off, self.p_c, hp.n_head * hp.head_dim, 0, m);
                    metal_mod.metal_cmd_barrier(cb);
                    if (!sk(2)) self.dispatchBatchPq2MatMul(cb, a.w.attn_output, self.p_c, self.p_proj, hp.n_head * hp.head_dim, hp.n_embd, m);
                    metal_mod.metal_cmd_barrier(cb);

                    if (!sk(4)) {
                        if (self.ane_on and use_ane_m and self.ane_models[li] != null)
                            try self.dispatchBatchFfnAne(&cb, &ane_gpu_ms, li, a.w.post_attn_norm, a.w.ffn_gate, a.w.ffn_up, a.w.ffn_down, m)
                        else
                            self.dispatchBatchFfn(cb, a.w.post_attn_norm, a.w.ffn_gate, a.w.ffn_up, a.w.ffn_down, m);
                    }
                },
            }
        }

        if (all_ids != null) {
            self.dispatchBatchNorm(cb, self.output_norm_off, true, m);
            metal_mod.metal_cmd_barrier(cb);
            self.dispatchBatchHad(cb, self.p_xnorm, self.p_xnorm, self.sign_5120_off, self.p_xhad, hp.n_embd, 0, m);
            metal_mod.metal_cmd_barrier(cb);
            if (!sk(8)) self.dispatchBatchPq2MatMul(cb, self.output_w, self.p_xhad, self.logits, hp.n_embd, hp.n_vocab, m);
            metal_mod.metal_cmd_barrier(cb);
            const n_part: u32 = 256;
            metal_mod.metal_cmd_set_pipeline(cb, self.pipes.argmax_stage1);
            for (0..m) |row| {
                metal_mod.metal_cmd_set_buffer(cb, self.logits, @as(u64, row) * hp.n_vocab * 4, 0);
                metal_mod.metal_cmd_set_buffer(cb, self.argmax_part, @as(u64, row) * n_part * 8, 1);
                metal_mod.metal_cmd_set_bytes(cb, &hp.n_vocab, @sizeOf(u32), 2);
                metal_mod.metal_cmd_dispatch(cb, n_part, 1, 1, 256, 1, 1);
            }
            metal_mod.metal_cmd_barrier(cb);
            metal_mod.metal_cmd_set_pipeline(cb, self.pipes.argmax_stage2);
            for (0..m) |row| {
                metal_mod.metal_cmd_set_buffer(cb, self.argmax_part, @as(u64, row) * n_part * 8, 0);
                metal_mod.metal_cmd_set_buffer(cb, self.argmax_out, @as(u64, row) * 4, 1);
                metal_mod.metal_cmd_set_bytes(cb, &n_part, @sizeOf(u32), 2);
                metal_mod.metal_cmd_dispatch(cb, 1, 1, 1, 256, 1, 1);
            }
        } else if (self.mtp) |mtp| {
            self.dispatchBatchNorm(cb, self.output_norm_off, true, m);
            metal_mod.metal_cmd_barrier(cb);

            metal_mod.metal_cmd_set_pipeline(cb, self.pipes.mtp_prep_h_batch);
            metal_mod.metal_cmd_set_buffer(cb, mtp.verify_h, 0, 0);
            metal_mod.metal_cmd_set_buffer(cb, self.p_xnorm, 0, 1);
            metal_mod.metal_cmd_set_buffer(cb, self.p_xhad, 0, 2);
            metal_mod.metal_cmd_set_bytes(cb, &m, @sizeOf(u32), 3);
            metal_mod.metal_cmd_dispatch(cb, hp.n_embd / 256, 1, 1, 256, 1, 1);

            if (compute_last_logits) {
                const last_off: u64 = @as(u64, m - 1) * hp.n_embd * 4;
                const mode_zero: u32 = 0;
                metal_mod.metal_cmd_set_pipeline(cb, self.pipes.hadamard_fwd_f32);
                metal_mod.metal_cmd_set_buffer(cb, self.p_xnorm, last_off, 0);
                metal_mod.metal_cmd_set_buffer(cb, self.p_xnorm, last_off, 1);
                metal_mod.metal_cmd_set_buffer(cb, self.signs_buf, self.sign_5120_off, 2);
                metal_mod.metal_cmd_set_buffer(cb, self.x_had, 0, 3);
                metal_mod.metal_cmd_set_bytes(cb, &mode_zero, @sizeOf(u32), 4);
                metal_mod.metal_cmd_dispatch(cb, hp.n_embd / self.hparams.hadamard_block_size, 1, 1, self.hparams.hadamard_block_size / 4, 1, 1);
                metal_mod.metal_cmd_barrier(cb);

                self.dispatchTernaryMatVec(cb, self.output_w, self.x_had, self.logits, hp.n_embd, hp.n_vocab);
                metal_mod.metal_cmd_barrier(cb);

                const nv: u32 = hp.n_vocab;
                const n_part: u32 = 256;
                metal_mod.metal_cmd_set_pipeline(cb, self.pipes.argmax_stage1);
                metal_mod.metal_cmd_set_buffer(cb, self.logits, 0, 0);
                metal_mod.metal_cmd_set_buffer(cb, self.argmax_part, 0, 1);
                metal_mod.metal_cmd_set_bytes(cb, &nv, @sizeOf(u32), 2);
                metal_mod.metal_cmd_dispatch(cb, n_part, 1, 1, 256, 1, 1);
                metal_mod.metal_cmd_barrier(cb);

                metal_mod.metal_cmd_set_pipeline(cb, self.pipes.argmax_stage2);
                metal_mod.metal_cmd_set_buffer(cb, self.argmax_part, 0, 0);
                metal_mod.metal_cmd_set_buffer(cb, self.argmax_out, 0, 1);
                metal_mod.metal_cmd_set_bytes(cb, &n_part, @sizeOf(u32), 2);
                metal_mod.metal_cmd_dispatch(cb, 1, 1, 1, 256, 1, 1);
            }
            metal_mod.metal_cmd_barrier(cb);
            if (!sk(64)) self.dispatchMtpLayer(cb, m, start_pos, self.p_xhad, self.p_toks, 0, 0, false);
        } else if (compute_last_logits) {
            const last_off: u64 = @as(u64, m - 1) * hp.n_embd * 4;
            const args: [2]u32 = .{ hp.n_embd, 1 };
            metal_mod.metal_cmd_set_pipeline(cb, self.pipes.rmsnorm_add_f32);
            metal_mod.metal_cmd_set_buffer(cb, self.p_hidden, last_off, 0);
            metal_mod.metal_cmd_set_buffer(cb, self.p_proj, last_off, 1);
            metal_mod.metal_cmd_set_buffer(cb, self.weights_buf, self.output_norm_off, 2);
            metal_mod.metal_cmd_set_buffer(cb, self.p_hidden, last_off, 3);
            metal_mod.metal_cmd_set_buffer(cb, self.x_norm, 0, 4);
            metal_mod.metal_cmd_set_bytes(cb, &eps, @sizeOf(f32), 5);
            metal_mod.metal_cmd_set_bytes(cb, &args, @sizeOf([2]u32), 6);
            metal_mod.metal_cmd_dispatch(cb, 1, 1, 1, 256, 1, 1);
            metal_mod.metal_cmd_barrier(cb);

            self.dispatchHadamardFwd(cb, self.x_norm, self.x_norm, self.sign_5120_off, self.x_had, hp.n_embd, 0);
            metal_mod.metal_cmd_barrier(cb);
            self.dispatchTernaryMatVec(cb, self.output_w, self.x_had, self.logits, hp.n_embd, hp.n_vocab);
            metal_mod.metal_cmd_barrier(cb);

            const nv: u32 = hp.n_vocab;
            const n_part: u32 = 256;
            metal_mod.metal_cmd_set_pipeline(cb, self.pipes.argmax_stage1);
            metal_mod.metal_cmd_set_buffer(cb, self.logits, 0, 0);
            metal_mod.metal_cmd_set_buffer(cb, self.argmax_part, 0, 1);
            metal_mod.metal_cmd_set_bytes(cb, &nv, @sizeOf(u32), 2);
            metal_mod.metal_cmd_dispatch(cb, n_part, 1, 1, 256, 1, 1);
            metal_mod.metal_cmd_barrier(cb);

            metal_mod.metal_cmd_set_pipeline(cb, self.pipes.argmax_stage2);
            metal_mod.metal_cmd_set_buffer(cb, self.argmax_part, 0, 0);
            metal_mod.metal_cmd_set_buffer(cb, self.argmax_out, 0, 1);
            metal_mod.metal_cmd_set_bytes(cb, &n_part, @sizeOf(u32), 2);
            metal_mod.metal_cmd_dispatch(cb, 1, 1, 1, 256, 1, 1);
        }

        var gpu_ms: f64 = 0;
        metal_mod.metal_cmd_end_and_wait(cb, &gpu_ms);
        gpu_ms += ane_gpu_ms;
        if (attn_compare) {
            const st = Device.contentsSlice(f32, self.cmp_stats, 4);
            const nn: f32 = @floatFromInt(m * self.hparams.n_head * self.hparams.head_dim);
            std.debug.print("[attn-cmp] start_pos={d} m={d} maxabs_diff={e:.3} max|ref|={e:.3} rel_to_max={e:.3} rms_diff/rms_ref={e:.3}\n", .{ start_pos, m, st[0], st[1], st[0] / @max(st[1], 1e-30), @sqrt(st[2] / nn) / @max(@sqrt(st[3] / nn), 1e-30) });
        }
        if (dump_logits and compute_last_logits) {
            for (Device.contentsSlice(f32, self.logits, hp.n_vocab)) |x| std.debug.print("LOGIT {e:.6}\n", .{x});
        }
        if (all_ids) |ids| @memcpy(ids, Device.contentsSlice(u32, self.argmax_out, m)[0..m]);
        const out_id = if (compute_last_logits) Device.contentsSlice(u32, self.argmax_out, 1)[0] else 0;
        return .{ .next_token = out_id, .gpu_ms = gpu_ms };
    }

    pub fn evalPromptTokens(self: *BonsaiModel, tokens: []const u32, start_pos: u32, compute_last_logits: bool) !u32 {
        const chunk_log = std.c.getenv("LOCAL_INFER_CHUNK_LOG") != null;
        var idx: usize = 0;
        var out_tok: u32 = 0;
        while (idx < tokens.len) {
            const rem = tokens.len - idx;
            if (self.pq2_buf == null or (rem == 1 and self.mtp == null) or std.c.getenv("LOCAL_INFER_FORCE_STEP") != null) {
                const is_last = (idx + 1 == tokens.len) and compute_last_logits;
                const r = try self.stepToken(tokens[idx], start_pos + @as(u32, @intCast(idx)), is_last);
                if (is_last) out_tok = r.next_token;
                idx += 1;
            } else {
                const chunk = @min(rem, prefillChunk());
                const is_last = (idx + chunk == tokens.len) and compute_last_logits;
                const r = try self.stepPrefillBatch(tokens[idx .. idx + chunk], start_pos + @as(u32, @intCast(idx)), is_last, null);
                if (is_last) out_tok = r.next_token;
                if (chunk_log) std.debug.print("[chunk] pos {d} n {d} gpu_ms {d:.1}\n", .{ start_pos + idx, chunk, r.gpu_ms });
                idx += chunk;
            }
        }
        return out_tok;
    }

    fn dispatchPq2T2(self: *const BonsaiModel, cb: *metal_mod.MetalCmdBuf, w: WeightRef, x_buf: *MetalBuffer, y_buf: *MetalBuffer, k: u32, n: u32) void {
        self.dispatchPq2Verify(cb, w, x_buf, y_buf, k, n, 2);
    }

    fn dispatchPq2Verify(self: *const BonsaiModel, cb: *metal_mod.MetalCmdBuf, w: WeightRef, x_buf: *MetalBuffer, y_buf: *MetalBuffer, k: u32, n: u32, n_tok: u32) void {
        defer self.maybeAblate(cb, y_buf, n, n_tok);
        const dims: [2]u32 = .{ k, n };
        const pb = self.pq2_buf.?;
        if (n_tok == 2 and t4r8_enabled) {
            metal_mod.metal_cmd_set_pipeline(cb, self.pipes.mul_mv_t2r8_pq2_vt8_f16);
            metal_mod.metal_cmd_set_buffer(cb, pb, w.pq2_qs_off, 0);
            metal_mod.metal_cmd_set_buffer(cb, pb, w.pq2_sc_off, 1);
            metal_mod.metal_cmd_set_buffer(cb, x_buf, 0, 2);
            metal_mod.metal_cmd_set_buffer(cb, y_buf, 0, 3);
            metal_mod.metal_cmd_set_bytes(cb, &dims, @sizeOf([2]u32), 4);
            metal_mod.metal_cmd_dispatch(cb, (n + 7) / 8, 1, 1, 32, 1, 1);
        } else if (n_tok == 3 and t4r8_enabled) {
            metal_mod.metal_cmd_set_pipeline(cb, self.pipes.mul_mv_t3r8_pq2_vt8_f16);
            metal_mod.metal_cmd_set_buffer(cb, pb, w.pq2_qs_off, 0);
            metal_mod.metal_cmd_set_buffer(cb, pb, w.pq2_sc_off, 1);
            metal_mod.metal_cmd_set_buffer(cb, x_buf, 0, 2);
            metal_mod.metal_cmd_set_buffer(cb, y_buf, 0, 3);
            metal_mod.metal_cmd_set_bytes(cb, &dims, @sizeOf([2]u32), 4);
            metal_mod.metal_cmd_dispatch(cb, (n + 7) / 8, 1, 1, 32, 1, 1);
        } else if (n_tok == 2) {
            metal_mod.metal_cmd_set_pipeline(cb, self.pipes.mul_mv_t2_pq2_vt8_f32);
            metal_mod.metal_cmd_set_buffer(cb, pb, w.pq2_qs_off, 0);
            metal_mod.metal_cmd_set_buffer(cb, pb, w.pq2_sc_off, 1);
            metal_mod.metal_cmd_set_buffer(cb, x_buf, 0, 2);
            metal_mod.metal_cmd_set_buffer(cb, y_buf, 0, 3);
            metal_mod.metal_cmd_set_bytes(cb, &dims, @sizeOf([2]u32), 4);
            metal_mod.metal_cmd_dispatch(cb, (n + 15) / 16, 1, 1, 32, 4, 1);
        } else if (n_tok == 3) {
            metal_mod.metal_cmd_set_pipeline(cb, self.pipes.mul_mv_t3_pq2_vt8_f16);
            metal_mod.metal_cmd_set_buffer(cb, pb, w.pq2_qs_off, 0);
            metal_mod.metal_cmd_set_buffer(cb, pb, w.pq2_sc_off, 1);
            metal_mod.metal_cmd_set_buffer(cb, x_buf, 0, 2);
            metal_mod.metal_cmd_set_buffer(cb, y_buf, 0, 3);
            metal_mod.metal_cmd_set_bytes(cb, &dims, @sizeOf([2]u32), 4);
            metal_mod.metal_cmd_dispatch(cb, (n + 7) / 8, 1, 1, 32, 4, 1);
        } else if (n_tok == 4 and t4r8_enabled) {
            // One simdgroup per 8-row tile: ~4-5% faster end to end than t4 on every 4-row shape.
            metal_mod.metal_cmd_set_pipeline(cb, self.pipes.mul_mv_t4r8_pq2_vt8_f16);
            metal_mod.metal_cmd_set_buffer(cb, pb, w.pq2_qs_off, 0);
            metal_mod.metal_cmd_set_buffer(cb, pb, w.pq2_sc_off, 1);
            metal_mod.metal_cmd_set_buffer(cb, x_buf, 0, 2);
            metal_mod.metal_cmd_set_buffer(cb, y_buf, 0, 3);
            metal_mod.metal_cmd_set_bytes(cb, &dims, @sizeOf([2]u32), 4);
            metal_mod.metal_cmd_dispatch(cb, (n + 7) / 8, 1, 1, 32, 1, 1);
        } else {
            metal_mod.metal_cmd_set_pipeline(cb, if (n_tok == 5) self.pipes.mul_mv_t5_pq2_vt8_f16 else self.pipes.mul_mv_t4_pq2_vt8_f16);
            metal_mod.metal_cmd_set_buffer(cb, pb, w.pq2_qs_off, 0);
            metal_mod.metal_cmd_set_buffer(cb, pb, w.pq2_sc_off, 1);
            metal_mod.metal_cmd_set_buffer(cb, x_buf, 0, 2);
            metal_mod.metal_cmd_set_buffer(cb, y_buf, 0, 3);
            metal_mod.metal_cmd_set_bytes(cb, &dims, @sizeOf([2]u32), 4);
            metal_mod.metal_cmd_dispatch(cb, (n + 7) / 8, 1, 1, 32, 4, 1);
        }
    }

    fn dispatchVerifyFfn(self: *const BonsaiModel, cb: *metal_mod.MetalCmdBuf, post_attn_norm: u64, w_gate: WeightRef, w_up: WeightRef, w_down: WeightRef, n_tok: u32) void {
        const hp = self.hparams;
        if (!sk2(128)) self.dispatchBatchNorm(cb, post_attn_norm, true, n_tok);
        metal_mod.metal_cmd_barrier(cb);
        if (!sk2(128)) self.dispatchBatchHadF16(cb, self.p_xnorm, self.p_xnorm, self.sign_5120_off, self.p_xhad, hp.n_embd, 0, n_tok);
        metal_mod.metal_cmd_barrier(cb);

        if (!sk2(4)) self.dispatchPq2Verify(cb, w_gate, self.p_xhad, self.p_a, hp.n_embd, hp.n_ff, n_tok);
        if (!sk2(4)) self.dispatchPq2Verify(cb, w_up, self.p_xhad, self.p_b, hp.n_embd, hp.n_ff, n_tok);
        metal_mod.metal_cmd_barrier(cb);

        if (!sk2(128)) self.dispatchBatchHadF16(cb, self.p_a, self.p_b, self.sign_17408_off, self.p_c, hp.n_ff, 1, n_tok);
        metal_mod.metal_cmd_barrier(cb);
        if (!sk2(8)) self.dispatchPq2Verify(cb, w_down, self.p_c, self.p_proj, hp.n_ff, hp.n_embd, n_tok);
        metal_mod.metal_cmd_barrier(cb);
    }

    fn dispatchT2Ffn(self: *const BonsaiModel, cb: *metal_mod.MetalCmdBuf, post_attn_norm: u64, w_gate: WeightRef, w_up: WeightRef, w_down: WeightRef) void {
        self.dispatchVerifyFfn(cb, post_attn_norm, w_gate, w_up, w_down, 2);
    }

    fn dispatchMtpQ4Mat(
        self: *const BonsaiModel,
        cb: *metal_mod.MetalCmdBuf,
        w: Q4WeightRef,
        x_buf: *MetalBuffer,
        x_off: u64,
        y_buf: *MetalBuffer,
        y_off: u64,
        k: u32,
        n: u32,
        m: u32,
    ) void {
        const mtp = self.mtp.?;
        if (m == 1) {
            const dims: [2]u32 = .{ k, n };
            metal_mod.metal_cmd_set_pipeline(cb, self.pipes.mul_mv_q4_0_soa);
            metal_mod.metal_cmd_set_buffer(cb, mtp.weights_buf, w.qs_off, 0);
            metal_mod.metal_cmd_set_buffer(cb, mtp.weights_buf, w.sc_off, 1);
            metal_mod.metal_cmd_set_buffer(cb, x_buf, x_off, 2);
            metal_mod.metal_cmd_set_buffer(cb, y_buf, y_off, 3);
            metal_mod.metal_cmd_set_bytes(cb, &dims, @sizeOf([2]u32), 4);
            metal_mod.metal_cmd_dispatch(cb, (n + 15) / 16, 1, 1, 32, 4, 1);
        } else if (m == 2) {
            const dims: [2]u32 = .{ k, n };
            metal_mod.metal_cmd_set_pipeline(cb, self.pipes.mul_mv_q4_0_soa_t2);
            metal_mod.metal_cmd_set_buffer(cb, mtp.weights_buf, w.qs_off, 0);
            metal_mod.metal_cmd_set_buffer(cb, mtp.weights_buf, w.sc_off, 1);
            metal_mod.metal_cmd_set_buffer(cb, x_buf, x_off, 2);
            metal_mod.metal_cmd_set_buffer(cb, y_buf, y_off, 3);
            metal_mod.metal_cmd_set_bytes(cb, &dims, @sizeOf([2]u32), 4);
            metal_mod.metal_cmd_dispatch(cb, (n + 15) / 16, 1, 1, 32, 4, 1);
        } else {
            const dims: [3]u32 = .{ k, n, m };
            metal_mod.metal_cmd_set_pipeline(cb, self.pipes.mul_mm_q4_0_soa_simd64);
            metal_mod.metal_cmd_set_buffer(cb, mtp.weights_buf, w.qs_off, 0);
            metal_mod.metal_cmd_set_buffer(cb, mtp.weights_buf, w.sc_off, 1);
            metal_mod.metal_cmd_set_buffer(cb, x_buf, x_off, 2);
            metal_mod.metal_cmd_set_buffer(cb, y_buf, y_off, 3);
            metal_mod.metal_cmd_set_bytes(cb, &dims, @sizeOf([3]u32), 4);
            metal_mod.metal_cmd_dispatch(cb, (n + 63) / 64, (m + 63) / 64, 1, 32, 4, 1);
        }
    }

    fn dispatchMtpLayer(self: *const BonsaiModel, cb: *metal_mod.MetalCmdBuf, m: u32, start_pos: u32, h_buf: *MetalBuffer, tok_buf: *MetalBuffer, tok_off: u64, out_argmax_slot: u32, need_logits: bool) void {
        const hp = self.hparams;
        const mtp = self.mtp.?;
        const eps: f32 = hp.rms_eps;
        const gate_byte_off: u64 = 64 * 4096 * 4;

        metal_mod.metal_cmd_set_pipeline(cb, self.pipes.embed_q2_0_inv_had_batch);
        metal_mod.metal_cmd_set_buffer(cb, self.weights_buf, self.token_embd_off, 0);
        metal_mod.metal_cmd_set_buffer(cb, self.signs_buf, self.sign_5120_off, 1);
        metal_mod.metal_cmd_set_buffer(cb, tok_buf, tok_off, 2);
        metal_mod.metal_cmd_set_buffer(cb, self.p_hidden, 0, 3);
        metal_mod.metal_cmd_set_bytes(cb, &hp.n_embd, @sizeOf(u32), 4);
        metal_mod.metal_cmd_dispatch(cb, hp.n_embd / self.hparams.hadamard_block_size, m, 1, self.hparams.hadamard_block_size / 4, 1, 1);
        metal_mod.metal_cmd_barrier(cb);

        metal_mod.metal_cmd_set_pipeline(cb, self.pipes.mtp_concat_rmsnorm);
        metal_mod.metal_cmd_set_buffer(cb, self.p_hidden, 0, 0);
        metal_mod.metal_cmd_set_buffer(cb, h_buf, 0, 1);
        metal_mod.metal_cmd_set_buffer(cb, mtp.weights_buf, mtp.enorm_off, 2);
        metal_mod.metal_cmd_set_buffer(cb, mtp.weights_buf, mtp.hnorm_off, 3);
        metal_mod.metal_cmd_set_buffer(cb, self.p_a, 0, 4);
        metal_mod.metal_cmd_set_bytes(cb, &eps, @sizeOf(f32), 5);
        metal_mod.metal_cmd_dispatch(cb, 2, m, 1, 256, 1, 1);
        metal_mod.metal_cmd_barrier(cb);

        self.dispatchMtpQ4Mat(cb, mtp.eh_proj, self.p_a, 0, self.p_hidden, 0, hp.n_embd * 2, hp.n_embd, m);
        metal_mod.metal_cmd_barrier(cb);

        const norm_args: [2]u32 = .{ hp.n_embd, 0 };
        metal_mod.metal_cmd_set_pipeline(cb, self.pipes.rmsnorm_add_batch_f32);
        metal_mod.metal_cmd_set_buffer(cb, self.p_hidden, 0, 0);
        metal_mod.metal_cmd_set_buffer(cb, self.p_proj, 0, 1);
        metal_mod.metal_cmd_set_buffer(cb, mtp.weights_buf, mtp.attn_norm_off, 2);
        metal_mod.metal_cmd_set_buffer(cb, self.p_hidden, 0, 3);
        metal_mod.metal_cmd_set_buffer(cb, self.p_xnorm, 0, 4);
        metal_mod.metal_cmd_set_bytes(cb, &eps, @sizeOf(f32), 5);
        metal_mod.metal_cmd_set_bytes(cb, &norm_args, @sizeOf([2]u32), 6);
        metal_mod.metal_cmd_dispatch(cb, 1, m, 1, 256, 1, 1);
        metal_mod.metal_cmd_barrier(cb);

        if (!need_logits) {
            self.dispatchMtpQ4Mat(cb, mtp.attn_k, self.p_xnorm, 0, self.p_c, 0, hp.n_embd, hp.n_head_kv * hp.head_dim, m);
            self.dispatchMtpQ4Mat(cb, mtp.attn_v, self.p_xnorm, 0, self.p_d, 0, hp.n_embd, hp.n_head_kv * hp.head_dim, m);
            metal_mod.metal_cmd_barrier(cb);

            const pos_rope: [2]u32 = .{ start_pos, hp.rope_dim_count };
            const rp_params: [2]f32 = .{ eps, hp.rope_freq_base };
            metal_mod.metal_cmd_set_pipeline(cb, self.pipes.attn_prep_norm_rope_kv_batch);
            metal_mod.metal_cmd_set_buffer(cb, self.p_a, 0, 0);
            metal_mod.metal_cmd_set_buffer(cb, self.p_c, 0, 1);
            metal_mod.metal_cmd_set_buffer(cb, self.p_d, 0, 2);
            metal_mod.metal_cmd_set_buffer(cb, mtp.weights_buf, mtp.attn_q_norm_off, 3);
            metal_mod.metal_cmd_set_buffer(cb, mtp.weights_buf, mtp.attn_k_norm_off, 4);
            metal_mod.metal_cmd_set_buffer(cb, self.p_b, 0, 5);
            metal_mod.metal_cmd_set_buffer(cb, self.p_c, gate_byte_off, 6);
            metal_mod.metal_cmd_set_buffer(cb, mtp.k_cache, 0, 7);
            metal_mod.metal_cmd_set_buffer(cb, mtp.v_cache, 0, 8);
            metal_mod.metal_cmd_set_bytes(cb, &pos_rope, @sizeOf([2]u32), 9);
            metal_mod.metal_cmd_set_bytes(cb, &rp_params, @sizeOf([2]f32), 10);
            metal_mod.metal_cmd_dispatch(cb, hp.n_head + hp.n_head_kv, m, 1, hp.head_dim, 1, 1);
            return;
        }

        if (m > 1) {
            self.dispatchMtpQ4Mat(cb, mtp.attn_q, self.p_xnorm, @as(u64, m - 1) * hp.n_embd * 4, self.p_a, @as(u64, m - 1) * hp.n_head * hp.head_dim * 2 * 4, hp.n_embd, hp.n_head * hp.head_dim * 2, 1);
        } else {
            self.dispatchMtpQ4Mat(cb, mtp.attn_q, self.p_xnorm, 0, self.p_a, 0, hp.n_embd, hp.n_head * hp.head_dim * 2, 1);
        }
        self.dispatchMtpQ4Mat(cb, mtp.attn_k, self.p_xnorm, 0, self.p_c, 0, hp.n_embd, hp.n_head_kv * hp.head_dim, m);
        self.dispatchMtpQ4Mat(cb, mtp.attn_v, self.p_xnorm, 0, self.p_d, 0, hp.n_embd, hp.n_head_kv * hp.head_dim, m);
        metal_mod.metal_cmd_barrier(cb);

        const pos_rope: [2]u32 = .{ start_pos, hp.rope_dim_count };
        const rp_params: [2]f32 = .{ eps, hp.rope_freq_base };
        metal_mod.metal_cmd_set_pipeline(cb, self.pipes.attn_prep_norm_rope_kv_batch);
        metal_mod.metal_cmd_set_buffer(cb, self.p_a, 0, 0);
        metal_mod.metal_cmd_set_buffer(cb, self.p_c, 0, 1);
        metal_mod.metal_cmd_set_buffer(cb, self.p_d, 0, 2);
        metal_mod.metal_cmd_set_buffer(cb, mtp.weights_buf, mtp.attn_q_norm_off, 3);
        metal_mod.metal_cmd_set_buffer(cb, mtp.weights_buf, mtp.attn_k_norm_off, 4);
        metal_mod.metal_cmd_set_buffer(cb, self.p_b, 0, 5);
        metal_mod.metal_cmd_set_buffer(cb, self.p_c, gate_byte_off, 6);
        metal_mod.metal_cmd_set_buffer(cb, mtp.k_cache, 0, 7);
        metal_mod.metal_cmd_set_buffer(cb, mtp.v_cache, 0, 8);
        metal_mod.metal_cmd_set_bytes(cb, &pos_rope, @sizeOf([2]u32), 9);
        metal_mod.metal_cmd_set_bytes(cb, &rp_params, @sizeOf([2]f32), 10);
        metal_mod.metal_cmd_dispatch(cb, hp.n_head + hp.n_head_kv, m, 1, hp.head_dim, 1, 1);
        metal_mod.metal_cmd_barrier(cb);

        const last_h_off: u64 = @as(u64, m - 1) * hp.n_embd * 4;
        const last_qg_off: u64 = @as(u64, m - 1) * hp.n_head * hp.head_dim * 4;
        self.dispatchAttnGqaDecodeBuf(cb, self.p_b, last_qg_off, self.p_c, gate_byte_off + last_qg_off, mtp.k_cache, mtp.v_cache, self.p_d, start_pos + m, true);
        metal_mod.metal_cmd_barrier(cb);

        self.dispatchMtpQ4Mat(cb, mtp.attn_output, self.p_d, 0, self.p_proj, 0, hp.n_head * hp.head_dim, hp.n_embd, 1);
        metal_mod.metal_cmd_barrier(cb);

        const add_args: [2]u32 = .{ hp.n_embd, 1 };
        metal_mod.metal_cmd_set_pipeline(cb, self.pipes.rmsnorm_add_f32);
        metal_mod.metal_cmd_set_buffer(cb, self.p_hidden, last_h_off, 0);
        metal_mod.metal_cmd_set_buffer(cb, self.p_proj, 0, 1);
        metal_mod.metal_cmd_set_buffer(cb, mtp.weights_buf, mtp.post_attn_norm_off, 2);
        metal_mod.metal_cmd_set_buffer(cb, self.p_hidden, last_h_off, 3);
        metal_mod.metal_cmd_set_buffer(cb, self.p_xnorm, 0, 4);
        metal_mod.metal_cmd_set_bytes(cb, &eps, @sizeOf(f32), 5);
        metal_mod.metal_cmd_set_bytes(cb, &add_args, @sizeOf([2]u32), 6);
        metal_mod.metal_cmd_dispatch(cb, 1, 1, 1, 256, 1, 1);
        metal_mod.metal_cmd_barrier(cb);

        self.dispatchMtpQ4Mat(cb, mtp.ffn_gate, self.p_xnorm, 0, self.p_a, 0, hp.n_embd, hp.n_ff, 1);
        self.dispatchMtpQ4Mat(cb, mtp.ffn_up, self.p_xnorm, 0, self.p_b, 0, hp.n_embd, hp.n_ff, 1);
        metal_mod.metal_cmd_barrier(cb);

        metal_mod.metal_cmd_set_pipeline(cb, self.pipes.silu_mul_f32);
        metal_mod.metal_cmd_set_buffer(cb, self.p_a, 0, 0);
        metal_mod.metal_cmd_set_buffer(cb, self.p_b, 0, 1);
        metal_mod.metal_cmd_set_buffer(cb, self.p_c, 0, 2);
        metal_mod.metal_cmd_set_bytes(cb, &hp.n_ff, @sizeOf(u32), 3);
        metal_mod.metal_cmd_dispatch(cb, (hp.n_ff + 255) / 256, 1, 1, 256, 1, 1);
        metal_mod.metal_cmd_barrier(cb);

        self.dispatchMtpQ4Mat(cb, mtp.ffn_down, self.p_c, 0, self.p_proj, 0, hp.n_ff, hp.n_embd, 1);
        metal_mod.metal_cmd_barrier(cb);

        metal_mod.metal_cmd_set_pipeline(cb, self.pipes.rmsnorm_add_f32);
        metal_mod.metal_cmd_set_buffer(cb, self.p_hidden, last_h_off, 0);
        metal_mod.metal_cmd_set_buffer(cb, self.p_proj, 0, 1);
        metal_mod.metal_cmd_set_buffer(cb, mtp.weights_buf, mtp.shared_head_norm_off, 2);
        metal_mod.metal_cmd_set_buffer(cb, self.p_hidden, last_h_off, 3);
        metal_mod.metal_cmd_set_buffer(cb, self.x_norm, 0, 4);
        metal_mod.metal_cmd_set_bytes(cb, &eps, @sizeOf(f32), 5);
        metal_mod.metal_cmd_set_bytes(cb, &add_args, @sizeOf([2]u32), 6);
        metal_mod.metal_cmd_dispatch(cb, 1, 1, 1, 256, 1, 1);
        metal_mod.metal_cmd_barrier(cb);

        self.dispatchHadamardFwd(cb, self.x_norm, self.x_norm, self.sign_5120_off, self.x_had, hp.n_embd, 0);
        metal_mod.metal_cmd_barrier(cb);
        self.dispatchTernaryMatVec(cb, self.output_w, self.x_had, self.logits, hp.n_embd, hp.n_vocab);
        metal_mod.metal_cmd_barrier(cb);

        const nv: u32 = hp.n_vocab;
        const n_part: u32 = 256;
        metal_mod.metal_cmd_set_pipeline(cb, self.pipes.argmax_stage1);
        metal_mod.metal_cmd_set_buffer(cb, self.logits, 0, 0);
        metal_mod.metal_cmd_set_buffer(cb, self.argmax_part, 0, 1);
        metal_mod.metal_cmd_set_bytes(cb, &nv, @sizeOf(u32), 2);
        metal_mod.metal_cmd_dispatch(cb, n_part, 1, 1, 256, 1, 1);
        metal_mod.metal_cmd_barrier(cb);

        metal_mod.metal_cmd_set_pipeline(cb, self.pipes.argmax_stage2);
        metal_mod.metal_cmd_set_buffer(cb, self.argmax_part, 0, 0);
        metal_mod.metal_cmd_set_buffer(cb, self.argmax_out, @as(u64, out_argmax_slot) * 4, 1);
        metal_mod.metal_cmd_set_bytes(cb, &n_part, @sizeOf(u32), 2);
        metal_mod.metal_cmd_dispatch(cb, 1, 1, 1, 256, 1, 1);
        metal_mod.metal_cmd_barrier(cb);

        // Draft confidence: softmax probability of the drafted token (reuses argmax_part as scratch).
        metal_mod.metal_cmd_set_pipeline(cb, self.pipes.top1_prob_stage1);
        metal_mod.metal_cmd_set_buffer(cb, self.logits, 0, 0);
        metal_mod.metal_cmd_set_buffer(cb, self.argmax_out, @as(u64, out_argmax_slot) * 4, 1);
        metal_mod.metal_cmd_set_buffer(cb, self.argmax_part, 0, 2);
        metal_mod.metal_cmd_set_bytes(cb, &nv, @sizeOf(u32), 3);
        metal_mod.metal_cmd_dispatch(cb, n_part, 1, 1, 256, 1, 1);
        metal_mod.metal_cmd_barrier(cb);
        metal_mod.metal_cmd_set_pipeline(cb, self.pipes.top1_prob_stage2);
        metal_mod.metal_cmd_set_buffer(cb, self.argmax_part, 0, 0);
        metal_mod.metal_cmd_set_buffer(cb, self.draft_prob, @as(u64, out_argmax_slot) * 4, 1);
        metal_mod.metal_cmd_set_bytes(cb, &n_part, @sizeOf(u32), 2);
        metal_mod.metal_cmd_dispatch(cb, 1, 1, 1, 256, 1, 1);
    }

    pub fn stepMtpDraftChain(self: *BonsaiModel, cur_tok: u32, pos: u32, prev_acc: []const u32, n_drafts: u32) !struct { drafts: [3]u32, probs: [3]f32, gpu_ms: f64 } {
        const mtp = self.mtp.?;
        std.debug.assert(n_drafts >= 1 and n_drafts <= 3);
        const m: u32 = @intCast(prev_acc.len + 1);
        const start_pos: u32 = pos - @as(u32, @intCast(prev_acc.len));
        const toks_ptr = Device.contentsSlice(u32, self.p_toks, m);
        for (prev_acc, 0..) |pt, pi| toks_ptr[pi] = pt;
        toks_ptr[prev_acc.len] = cur_tok;

        const cb = try self.dev.beginCmd(true, false);
        if (self.mtp_pend_n > 0) {
            std.debug.assert(self.mtp_pend_start + self.mtp_pend_n == start_pos);
            self.dispatchMtpLayer(cb, self.mtp_pend_n, self.mtp_pend_start, mtp.pend_h, mtp.pend_toks, 0, 0, false);
            metal_mod.metal_cmd_barrier(cb);
            self.mtp_pend_n = 0;
        }
        self.dispatchMtpLayer(cb, m, start_pos, mtp.verify_h, self.p_toks, 0, 0, true);
        var s: u32 = 1;
        while (s < n_drafts) : (s += 1) {
            metal_mod.metal_cmd_barrier(cb);
            self.dispatchMtpLayer(cb, 1, pos + s, self.x_norm, self.argmax_out, @as(u64, s - 1) * 4, s, true);
        }
        var gpu_ms: f64 = 0;
        metal_mod.metal_cmd_end_and_wait(cb, &gpu_ms);
        const out_sl = Device.contentsSlice(u32, self.argmax_out, n_drafts);
        const pr_sl = Device.contentsSlice(f32, self.draft_prob, n_drafts);
        var drafts: [3]u32 = .{ 0, 0, 0 };
        var probs: [3]f32 = .{ 0, 0, 0 };
        for (0..n_drafts) |di| {
            drafts[di] = out_sl[di];
            probs[di] = pr_sl[di];
        }
        return .{ .drafts = drafts, .probs = probs, .gpu_ms = gpu_ms };
    }

    /// MTP K/V cache upkeep only (no draft, no output head): records prev_acc + cur_tok in the MTP
    /// layer's cache, for rounds whose drafts come from prompt lookup.
    pub fn stepMtpUpkeep(self: *BonsaiModel, cur_tok: u32, pos: u32, prev_acc: []const u32) !f64 {
        const mtp = self.mtp.?;
        const m: u32 = @intCast(prev_acc.len + 1);
        const start_pos: u32 = pos - @as(u32, @intCast(prev_acc.len));
        var gpu_ms: f64 = 0;
        if (self.mtp_pend_n + m > mtp_pend_cap) {
            const cb = try self.dev.beginCmd(true, false);
            self.dispatchMtpLayer(cb, self.mtp_pend_n, self.mtp_pend_start, mtp.pend_h, mtp.pend_toks, 0, 0, false);
            metal_mod.metal_cmd_end_and_wait(cb, &gpu_ms);
            self.mtp_pend_n = 0;
        }
        if (self.mtp_pend_n == 0) self.mtp_pend_start = start_pos;
        std.debug.assert(self.mtp_pend_start + self.mtp_pend_n == start_pos);
        const n_embd: usize = self.hparams.n_embd;
        const ph = Device.contentsSlice(f32, mtp.pend_h, mtp_pend_cap * n_embd);
        const vh = Device.contentsSlice(f32, mtp.verify_h, m * n_embd);
        @memcpy(ph[self.mtp_pend_n * n_embd ..][0 .. m * n_embd], vh);
        const pt = Device.contentsSlice(u32, mtp.pend_toks, mtp_pend_cap);
        for (prev_acc, 0..) |t, pi| pt[self.mtp_pend_n + pi] = t;
        pt[self.mtp_pend_n + prev_acc.len] = cur_tok;
        self.mtp_pend_n += m;
        return gpu_ms;
    }

    pub fn stepMtpDraft(self: *BonsaiModel, cur_tok: u32, pos: u32, prev_acc_tok: ?u32) !struct { draft_tok: u32, gpu_ms: f64 } {
        var acc_buf: [1]u32 = undefined;
        const acc_slice: []const u32 = if (prev_acc_tok) |pt| blk: {
            acc_buf[0] = pt;
            break :blk &acc_buf;
        } else &.{};
        const r = try self.stepMtpDraftChain(cur_tok, pos, acc_slice, 1);
        return .{ .draft_tok = r.drafts[0], .gpu_ms = r.gpu_ms };
    }

    pub fn stepVerifyN(self: *BonsaiModel, tokens: []const u32, pos: u32) !struct { toks: [5]u32, gpu_ms: f64 } {
        const hp = self.hparams;
        const mtp = self.mtp.?;
        const n_tok: u32 = @intCast(tokens.len);
        std.debug.assert(self.pq2_buf != null and n_tok >= 2 and n_tok <= self.gdn_slots);
        if (n_tok == 2 and self.gdn_slots == 2) {
            const r2 = try self.stepVerify2(tokens[0], tokens[1], pos);
            return .{ .toks = .{ r2.t0, r2.t1, 0, 0, 0 }, .gpu_ms = r2.gpu_ms };
        }

        @memcpy(Device.contentsSlice(u32, self.p_toks, n_tok), tokens);
        const cb = try self.dev.beginCmd(true, false);

        metal_mod.metal_cmd_set_pipeline(cb, self.pipes.embed_q2_0_inv_had_batch);
        metal_mod.metal_cmd_set_buffer(cb, self.weights_buf, self.token_embd_off, 0);
        metal_mod.metal_cmd_set_buffer(cb, self.signs_buf, self.sign_5120_off, 1);
        metal_mod.metal_cmd_set_buffer(cb, self.p_toks, 0, 2);
        metal_mod.metal_cmd_set_buffer(cb, self.p_hidden, 0, 3);
        metal_mod.metal_cmd_set_bytes(cb, &hp.n_embd, @sizeOf(u32), 4);
        metal_mod.metal_cmd_dispatch(cb, hp.n_embd / self.hparams.hadamard_block_size, n_tok, 1, self.hparams.hadamard_block_size / 4, 1, 1);
        self.maybeAblate(cb, self.p_hidden, hp.n_embd, n_tok); // embedding is a residual writer
        metal_mod.metal_cmd_barrier(cb);

        const conv_dim = hp.ssm_n_group * hp.ssm_d_state * 2 + hp.ssm_d_inner;
        const eps: f32 = hp.rms_eps;
        const cur_idx: u32 = self.gdn_buf_idx;
        const s0_idx: u32 = (cur_idx + 1) % self.gdn_slots;
        const s1_idx: u32 = (cur_idx + 2) % self.gdn_slots;
        const s2_idx: u32 = if (self.gdn_slots > 3) (cur_idx + 3) % self.gdn_slots else cur_idx;
        const s3_idx: u32 = if (self.gdn_slots > 4) (cur_idx + 4) % self.gdn_slots else cur_idx;

        for (self.layers, 0..) |layer, li| {
            switch (layer) {
                .gdn => |g| {
                    if (!sk2(128)) self.dispatchBatchNorm(cb, g.w.attn_norm, li > 0, n_tok);
                    metal_mod.metal_cmd_barrier(cb);

                    if (!sk2(128)) self.dispatchBatchHadF16(cb, self.p_xnorm, self.p_xnorm, self.sign_5120_off, self.p_xhad, hp.n_embd, 0, n_tok);
                    {
                        const ab_dims: [3]u32 = .{ hp.n_embd / 4, hp.ssm_dt_rank, n_tok };
                        metal_mod.metal_cmd_set_pipeline(cb, self.pipes.mul_mm_f32_pair);
                        metal_mod.metal_cmd_set_buffer(cb, self.weights_buf, g.w.ssm_alpha, 0);
                        metal_mod.metal_cmd_set_buffer(cb, self.weights_buf, g.w.ssm_beta, 1);
                        metal_mod.metal_cmd_set_buffer(cb, self.p_xnorm, 0, 2);
                        metal_mod.metal_cmd_set_buffer(cb, self.p_alpha, 0, 3);
                        metal_mod.metal_cmd_set_buffer(cb, self.p_beta, 0, 4);
                        metal_mod.metal_cmd_set_bytes(cb, &ab_dims, @sizeOf([3]u32), 5);
                        if (!sk2(64)) metal_mod.metal_cmd_dispatch(cb, hp.ssm_dt_rank, 1, 1, 128, 1, 1);
                    }
                    metal_mod.metal_cmd_barrier(cb);

                    if (!sk2(1)) self.dispatchPq2Verify(cb, g.w.attn_qkv, self.p_xhad, self.p_a, hp.n_embd, conv_dim, n_tok);
                    if (!sk2(1)) self.dispatchPq2Verify(cb, g.w.attn_gate, self.p_xhad, self.p_b, hp.n_embd, hp.ssm_d_inner, n_tok);
                    metal_mod.metal_cmd_barrier(cb);

                    const gdn_params: [2]u32 = .{ conv_dim, n_tok };
                    metal_mod.metal_cmd_set_pipeline(cb, self.pipes.gdn_conv_silu_tN);
                    metal_mod.metal_cmd_set_buffer(cb, self.p_a, 0, 0);
                    metal_mod.metal_cmd_set_buffer(cb, self.weights_buf, g.w.ssm_conv1d, 1);
                    metal_mod.metal_cmd_set_buffer(cb, g.conv_state[cur_idx].?, 0, 2);
                    metal_mod.metal_cmd_set_buffer(cb, g.conv_state[s0_idx].?, 0, 3);
                    metal_mod.metal_cmd_set_buffer(cb, g.conv_state[s1_idx].?, 0, 4);
                    metal_mod.metal_cmd_set_buffer(cb, g.conv_state[s2_idx].?, 0, 5);
                    metal_mod.metal_cmd_set_buffer(cb, self.p_c, 0, 6);
                    metal_mod.metal_cmd_set_bytes(cb, &gdn_params, @sizeOf([2]u32), 7);
                    metal_mod.metal_cmd_set_buffer(cb, g.conv_state[s3_idx].?, 0, 8);
                    if (!sk2(64)) metal_mod.metal_cmd_dispatch(cb, (conv_dim + 255) / 256, 1, 1, 256, 1, 1);
                    metal_mod.metal_cmd_barrier(cb);

                    metal_mod.metal_cmd_set_pipeline(cb, self.pipes.gdn_qk_l2norm_batch);
                    metal_mod.metal_cmd_set_buffer(cb, self.p_c, 0, 0);
                    metal_mod.metal_cmd_set_bytes(cb, &eps, @sizeOf(f32), 1);
                    metal_mod.metal_cmd_set_bytes(cb, &conv_dim, @sizeOf(u32), 2);
                    if (!sk2(64)) metal_mod.metal_cmd_dispatch(cb, hp.ssm_n_group * 2, n_tok, 1, 128, 1, 1);
                    metal_mod.metal_cmd_barrier(cb);

                    metal_mod.metal_cmd_set_pipeline(cb, self.pipes.gdn_recurrence_tN);
                    metal_mod.metal_cmd_set_buffer(cb, self.p_c, 0, 0);
                    metal_mod.metal_cmd_set_buffer(cb, self.p_alpha, 0, 1);
                    metal_mod.metal_cmd_set_buffer(cb, self.p_beta, 0, 2);
                    metal_mod.metal_cmd_set_buffer(cb, self.weights_buf, g.w.ssm_a, 3);
                    metal_mod.metal_cmd_set_buffer(cb, self.weights_buf, g.w.ssm_dt_bias, 4);
                    metal_mod.metal_cmd_set_buffer(cb, g.ssm_state[cur_idx].?, 0, 5);
                    metal_mod.metal_cmd_set_buffer(cb, g.ssm_state[s0_idx].?, 0, 6);
                    metal_mod.metal_cmd_set_buffer(cb, g.ssm_state[s1_idx].?, 0, 7);
                    metal_mod.metal_cmd_set_buffer(cb, g.ssm_state[s2_idx].?, 0, 8);
                    metal_mod.metal_cmd_set_buffer(cb, self.p_d, 0, 9);
                    metal_mod.metal_cmd_set_bytes(cb, &gdn_params, @sizeOf([2]u32), 10);
                    metal_mod.metal_cmd_set_buffer(cb, g.ssm_state[s3_idx].?, 0, 11);
                    if (!sk2(64)) metal_mod.metal_cmd_dispatch(cb, 32, hp.ssm_dt_rank, 1, 32, 4, 1);
                    metal_mod.metal_cmd_barrier(cb);

                    metal_mod.metal_cmd_set_pipeline(cb, self.pipes.gdn_norm_gated_batch);
                    metal_mod.metal_cmd_set_buffer(cb, self.p_d, 0, 0);
                    metal_mod.metal_cmd_set_buffer(cb, self.p_b, 0, 1);
                    metal_mod.metal_cmd_set_buffer(cb, self.weights_buf, g.w.ssm_norm, 2);
                    metal_mod.metal_cmd_set_buffer(cb, self.signs_buf, self.sign_6144_off, 3);
                    metal_mod.metal_cmd_set_buffer(cb, self.p_c, 0, 4);
                    metal_mod.metal_cmd_set_bytes(cb, &eps, @sizeOf(f32), 5);
                    if (!sk2(64)) metal_mod.metal_cmd_dispatch(cb, hp.ssm_dt_rank, n_tok, 1, 128, 1, 1);
                    metal_mod.metal_cmd_barrier(cb);

                    if (!sk2(128)) self.dispatchBatchHadF16(cb, self.p_c, self.p_c, self.sign_6144_off, self.p_d, hp.ssm_d_inner, 3, n_tok);
                    metal_mod.metal_cmd_barrier(cb);
                    if (!sk2(1)) self.dispatchPq2Verify(cb, g.w.ssm_out, self.p_d, self.p_proj, hp.ssm_d_inner, hp.n_embd, n_tok);
                    metal_mod.metal_cmd_barrier(cb);

                    self.dispatchVerifyFfn(cb, g.w.post_attn_norm, g.w.ffn_gate, g.w.ffn_up, g.w.ffn_down, n_tok);
                },
                .attn => |a| {
                    if (!sk2(128)) self.dispatchBatchNorm(cb, a.w.attn_norm, li > 0, n_tok);
                    metal_mod.metal_cmd_barrier(cb);
                    if (!sk2(128)) self.dispatchBatchHadF16(cb, self.p_xnorm, self.p_xnorm, self.sign_5120_off, self.p_xhad, hp.n_embd, 0, n_tok);
                    metal_mod.metal_cmd_barrier(cb);

                    if (!sk2(2)) self.dispatchPq2Verify(cb, a.w.attn_q, self.p_xhad, self.p_a, hp.n_embd, hp.n_head * hp.head_dim * 2, n_tok);
                    if (!sk2(2)) self.dispatchPq2Verify(cb, a.w.attn_k, self.p_xhad, self.p_c, hp.n_embd, hp.n_head_kv * hp.head_dim, n_tok);
                    if (!sk2(2)) self.dispatchPq2Verify(cb, a.w.attn_v, self.p_xhad, self.p_d, hp.n_embd, hp.n_head_kv * hp.head_dim, n_tok);
                    metal_mod.metal_cmd_barrier(cb);

                    const pos_rope: [2]u32 = .{ pos, hp.rope_dim_count };
                    const rp_params: [2]f32 = .{ eps, hp.rope_freq_base };
                    const gate_byte_off: u64 = 64 * 4096 * 4;
                    metal_mod.metal_cmd_set_pipeline(cb, self.pipes.attn_prep_norm_rope_kv_batch);
                    metal_mod.metal_cmd_set_buffer(cb, self.p_a, 0, 0);
                    metal_mod.metal_cmd_set_buffer(cb, self.p_c, 0, 1);
                    metal_mod.metal_cmd_set_buffer(cb, self.p_d, 0, 2);
                    metal_mod.metal_cmd_set_buffer(cb, self.weights_buf, a.w.attn_q_norm, 3);
                    metal_mod.metal_cmd_set_buffer(cb, self.weights_buf, a.w.attn_k_norm, 4);
                    metal_mod.metal_cmd_set_buffer(cb, self.p_b, 0, 5);
                    metal_mod.metal_cmd_set_buffer(cb, self.p_c, gate_byte_off, 6);
                    metal_mod.metal_cmd_set_buffer(cb, a.k_cache, 0, 7);
                    metal_mod.metal_cmd_set_buffer(cb, a.v_cache, 0, 8);
                    metal_mod.metal_cmd_set_bytes(cb, &pos_rope, @sizeOf([2]u32), 9);
                    metal_mod.metal_cmd_set_bytes(cb, &rp_params, @sizeOf([2]f32), 10);
                    if (!sk2(32)) metal_mod.metal_cmd_dispatch(cb, hp.n_head + hp.n_head_kv, n_tok, 1, hp.head_dim, 1, 1);
                    metal_mod.metal_cmd_barrier(cb);

                    const seq_end: u32 = pos + n_tok;
                    if (seq_end >= 128) {
                        const p_splits: u32 = @min(32, @max(8, (seq_end + 127) / 128));
                        const sp_params: [3]u32 = .{ pos, p_splits, n_tok };
                        metal_mod.metal_cmd_set_pipeline(cb, if (n_tok == 3) self.pipes.attn_gqa_split_kv_t3 else if (n_tok == 4) self.pipes.attn_gqa_split_kv_t4 else if (n_tok == 5) self.pipes.attn_gqa_split_kv_t5 else self.pipes.attn_gqa_split_kv_tN);
                        metal_mod.metal_cmd_set_buffer(cb, self.p_b, 0, 0);
                        metal_mod.metal_cmd_set_buffer(cb, a.k_cache, 0, 1);
                        metal_mod.metal_cmd_set_buffer(cb, a.v_cache, 0, 2);
                        metal_mod.metal_cmd_set_buffer(cb, self.attn_split_buf, 0, 3);
                        metal_mod.metal_cmd_set_bytes(cb, &sp_params, @sizeOf([3]u32), 4);
                        if (!sk2(32)) metal_mod.metal_cmd_dispatch(cb, hp.n_head_kv, p_splits, 1, 32, hp.n_head / hp.n_head_kv, 1);
                        metal_mod.metal_cmd_barrier(cb);

                        metal_mod.metal_cmd_set_pipeline(cb, self.pipes.attn_gqa_split_merge_t2);
                        metal_mod.metal_cmd_set_buffer(cb, self.attn_split_buf, 0, 0);
                        metal_mod.metal_cmd_set_buffer(cb, self.p_c, gate_byte_off, 1);
                        metal_mod.metal_cmd_set_buffer(cb, self.p_d, 0, 2);
                        metal_mod.metal_cmd_set_bytes(cb, &p_splits, @sizeOf(u32), 3);
                        if (!sk2(32)) metal_mod.metal_cmd_dispatch(cb, hp.n_head, n_tok, 1, hp.head_dim, 1, 1);
                    } else {
                        metal_mod.metal_cmd_set_pipeline(cb, self.pipes.attn_gqa_causal_batch_gated);
                        metal_mod.metal_cmd_set_buffer(cb, self.p_b, 0, 0);
                        metal_mod.metal_cmd_set_buffer(cb, self.p_c, gate_byte_off, 1);
                        metal_mod.metal_cmd_set_buffer(cb, a.k_cache, 0, 2);
                        metal_mod.metal_cmd_set_buffer(cb, a.v_cache, 0, 3);
                        metal_mod.metal_cmd_set_buffer(cb, self.p_d, 0, 4);
                        metal_mod.metal_cmd_set_bytes(cb, &pos, @sizeOf(u32), 5);
                        if (!sk2(32)) metal_mod.metal_cmd_dispatch(cb, hp.n_head, n_tok, 1, hp.head_dim, 1, 1);
                    }
                    metal_mod.metal_cmd_barrier(cb);

                    if (!sk2(128)) self.dispatchBatchHadF16(cb, self.p_d, self.p_d, self.sign_6144_off, self.p_c, hp.n_head * hp.head_dim, 0, n_tok);
                    metal_mod.metal_cmd_barrier(cb);
                    if (!sk2(2)) self.dispatchPq2Verify(cb, a.w.attn_output, self.p_c, self.p_proj, hp.n_head * hp.head_dim, hp.n_embd, n_tok);
                    metal_mod.metal_cmd_barrier(cb);

                    self.dispatchVerifyFfn(cb, a.w.post_attn_norm, a.w.ffn_gate, a.w.ffn_up, a.w.ffn_down, n_tok);
                },
            }
        }

        const out_args: [2]u32 = .{ hp.n_embd, 1 };
        metal_mod.metal_cmd_set_pipeline(cb, self.pipes.rmsnorm_add_batch_f32);
        metal_mod.metal_cmd_set_buffer(cb, self.p_hidden, 0, 0);
        metal_mod.metal_cmd_set_buffer(cb, self.p_proj, 0, 1);
        metal_mod.metal_cmd_set_buffer(cb, self.weights_buf, self.output_norm_off, 2);
        metal_mod.metal_cmd_set_buffer(cb, self.p_hidden, 0, 3);
        metal_mod.metal_cmd_set_buffer(cb, mtp.verify_h, 0, 4);
        metal_mod.metal_cmd_set_bytes(cb, &eps, @sizeOf(f32), 5);
        metal_mod.metal_cmd_set_bytes(cb, &out_args, @sizeOf([2]u32), 6);
        if (!sk2(128)) metal_mod.metal_cmd_dispatch(cb, 1, n_tok, 1, 256, 1, 1);
        metal_mod.metal_cmd_barrier(cb);

        if (!sk2(128)) self.dispatchBatchHadF16(cb, mtp.verify_h, mtp.verify_h, self.sign_5120_off, self.p_xhad, hp.n_embd, 0, n_tok);
        metal_mod.metal_cmd_barrier(cb);
        if (!sk2(16)) self.dispatchPq2Verify(cb, self.output_w, self.p_xhad, self.logits, hp.n_embd, hp.n_vocab, n_tok);
        metal_mod.metal_cmd_barrier(cb);

        const nv: u32 = hp.n_vocab;
        const n_part: u32 = 256;
        metal_mod.metal_cmd_set_pipeline(cb, self.pipes.argmax_stage1);
        for (0..n_tok) |mi| {
            metal_mod.metal_cmd_set_buffer(cb, self.logits, @as(u64, mi) * hp.n_vocab * 4, 0);
            metal_mod.metal_cmd_set_buffer(cb, self.argmax_part, @as(u64, mi) * 256 * 8, 1);
            metal_mod.metal_cmd_set_bytes(cb, &nv, @sizeOf(u32), 2);
            metal_mod.metal_cmd_dispatch(cb, n_part, 1, 1, 256, 1, 1);
        }
        metal_mod.metal_cmd_barrier(cb);

        metal_mod.metal_cmd_set_pipeline(cb, self.pipes.argmax_stage2);
        for (0..n_tok) |mi| {
            metal_mod.metal_cmd_set_buffer(cb, self.argmax_part, @as(u64, mi) * 256 * 8, 0);
            metal_mod.metal_cmd_set_buffer(cb, self.argmax_out, @as(u64, mi) * 4, 1);
            metal_mod.metal_cmd_set_bytes(cb, &n_part, @sizeOf(u32), 2);
            metal_mod.metal_cmd_dispatch(cb, 1, 1, 1, 256, 1, 1);
        }

        var gpu_ms: f64 = 0;
        metal_mod.metal_cmd_end_and_wait(cb, &gpu_ms);
        const out_ids = Device.contentsSlice(u32, self.argmax_out, n_tok);
        var res: [5]u32 = .{ 0, 0, 0, 0, 0 };
        for (0..n_tok) |mi| res[mi] = out_ids[mi];
        return .{ .toks = res, .gpu_ms = gpu_ms };
    }

    pub fn stepVerify2(self: *BonsaiModel, tok0: u32, tok1: u32, pos: u32) !struct { t0: u32, t1: u32, gpu_ms: f64 } {
        const hp = self.hparams;
        const mtp = self.mtp.?;
        std.debug.assert(self.pq2_buf != null);

        const toks = Device.contentsSlice(u32, self.p_toks, 2);
        toks[0] = tok0;
        toks[1] = tok1;

        const cb = try self.dev.beginCmd(true, false);

        metal_mod.metal_cmd_set_pipeline(cb, self.pipes.embed_q2_0_inv_had_batch);
        metal_mod.metal_cmd_set_buffer(cb, self.weights_buf, self.token_embd_off, 0);
        metal_mod.metal_cmd_set_buffer(cb, self.signs_buf, self.sign_5120_off, 1);
        metal_mod.metal_cmd_set_buffer(cb, self.p_toks, 0, 2);
        metal_mod.metal_cmd_set_buffer(cb, self.p_hidden, 0, 3);
        metal_mod.metal_cmd_set_bytes(cb, &hp.n_embd, @sizeOf(u32), 4);
        metal_mod.metal_cmd_dispatch(cb, hp.n_embd / self.hparams.hadamard_block_size, 2, 1, self.hparams.hadamard_block_size / 4, 1, 1);
        self.maybeAblate(cb, self.p_hidden, hp.n_embd, 2); // embedding is a residual writer
        metal_mod.metal_cmd_barrier(cb);

        const conv_dim = hp.ssm_n_group * hp.ssm_d_state * 2 + hp.ssm_d_inner;
        const eps: f32 = hp.rms_eps;
        const cur_idx = self.gdn_buf_idx;
        const mid_idx = 1 - cur_idx;

        for (self.layers, 0..) |layer, li| {
            switch (layer) {
                .gdn => |g| {
                    self.dispatchBatchNorm(cb, g.w.attn_norm, li > 0, 2);
                    metal_mod.metal_cmd_barrier(cb);

                    self.dispatchBatchHadF16(cb, self.p_xnorm, self.p_xnorm, self.sign_5120_off, self.p_xhad, hp.n_embd, 0, 2);
                    {
                        const ab_dims: [3]u32 = .{ hp.n_embd / 4, hp.ssm_dt_rank, 2 };
                        metal_mod.metal_cmd_set_pipeline(cb, self.pipes.mul_mm_f32_pair);
                        metal_mod.metal_cmd_set_buffer(cb, self.weights_buf, g.w.ssm_alpha, 0);
                        metal_mod.metal_cmd_set_buffer(cb, self.weights_buf, g.w.ssm_beta, 1);
                        metal_mod.metal_cmd_set_buffer(cb, self.p_xnorm, 0, 2);
                        metal_mod.metal_cmd_set_buffer(cb, self.p_alpha, 0, 3);
                        metal_mod.metal_cmd_set_buffer(cb, self.p_beta, 0, 4);
                        metal_mod.metal_cmd_set_bytes(cb, &ab_dims, @sizeOf([3]u32), 5);
                        metal_mod.metal_cmd_dispatch(cb, hp.ssm_dt_rank, 1, 1, 128, 1, 1);
                    }
                    metal_mod.metal_cmd_barrier(cb);

                    self.dispatchPq2T2(cb, g.w.attn_qkv, self.p_xhad, self.p_a, hp.n_embd, conv_dim);
                    self.dispatchPq2T2(cb, g.w.attn_gate, self.p_xhad, self.p_b, hp.n_embd, hp.ssm_d_inner);
                    metal_mod.metal_cmd_barrier(cb);

                    metal_mod.metal_cmd_set_pipeline(cb, self.pipes.gdn_conv_silu_t2);
                    metal_mod.metal_cmd_set_buffer(cb, self.p_a, 0, 0);
                    metal_mod.metal_cmd_set_buffer(cb, self.weights_buf, g.w.ssm_conv1d, 1);
                    metal_mod.metal_cmd_set_buffer(cb, g.conv_state[cur_idx].?, 0, 2);
                    metal_mod.metal_cmd_set_buffer(cb, g.conv_state[mid_idx].?, 0, 3);
                    metal_mod.metal_cmd_set_buffer(cb, self.p_c, 0, 4);
                    metal_mod.metal_cmd_set_bytes(cb, &conv_dim, @sizeOf(u32), 5);
                    metal_mod.metal_cmd_dispatch(cb, (conv_dim + 255) / 256, 1, 1, 256, 1, 1);
                    metal_mod.metal_cmd_barrier(cb);

                    metal_mod.metal_cmd_set_pipeline(cb, self.pipes.gdn_qk_l2norm_batch);
                    metal_mod.metal_cmd_set_buffer(cb, self.p_c, 0, 0);
                    metal_mod.metal_cmd_set_bytes(cb, &eps, @sizeOf(f32), 1);
                    metal_mod.metal_cmd_set_bytes(cb, &conv_dim, @sizeOf(u32), 2);
                    metal_mod.metal_cmd_dispatch(cb, hp.ssm_n_group * 2, 2, 1, 128, 1, 1);
                    metal_mod.metal_cmd_barrier(cb);

                    metal_mod.metal_cmd_set_pipeline(cb, self.pipes.gdn_recurrence_t2);
                    metal_mod.metal_cmd_set_buffer(cb, self.p_c, 0, 0);
                    metal_mod.metal_cmd_set_buffer(cb, self.p_alpha, 0, 1);
                    metal_mod.metal_cmd_set_buffer(cb, self.p_beta, 0, 2);
                    metal_mod.metal_cmd_set_buffer(cb, self.weights_buf, g.w.ssm_a, 3);
                    metal_mod.metal_cmd_set_buffer(cb, self.weights_buf, g.w.ssm_dt_bias, 4);
                    metal_mod.metal_cmd_set_buffer(cb, g.ssm_state[cur_idx].?, 0, 5);
                    metal_mod.metal_cmd_set_buffer(cb, g.ssm_state[mid_idx].?, 0, 6);
                    metal_mod.metal_cmd_set_buffer(cb, self.p_d, 0, 7);
                    metal_mod.metal_cmd_set_bytes(cb, &conv_dim, @sizeOf(u32), 8);
                    metal_mod.metal_cmd_dispatch(cb, 32, hp.ssm_dt_rank, 1, 32, 4, 1);
                    metal_mod.metal_cmd_barrier(cb);

                    metal_mod.metal_cmd_set_pipeline(cb, self.pipes.gdn_norm_gated_batch);
                    metal_mod.metal_cmd_set_buffer(cb, self.p_d, 0, 0);
                    metal_mod.metal_cmd_set_buffer(cb, self.p_b, 0, 1);
                    metal_mod.metal_cmd_set_buffer(cb, self.weights_buf, g.w.ssm_norm, 2);
                    metal_mod.metal_cmd_set_buffer(cb, self.signs_buf, self.sign_6144_off, 3);
                    metal_mod.metal_cmd_set_buffer(cb, self.p_c, 0, 4);
                    metal_mod.metal_cmd_set_bytes(cb, &eps, @sizeOf(f32), 5);
                    metal_mod.metal_cmd_dispatch(cb, hp.ssm_dt_rank, 2, 1, 128, 1, 1);
                    metal_mod.metal_cmd_barrier(cb);

                    self.dispatchBatchHadF16(cb, self.p_c, self.p_c, self.sign_6144_off, self.p_d, hp.ssm_d_inner, 3, 2);
                    metal_mod.metal_cmd_barrier(cb);
                    self.dispatchPq2T2(cb, g.w.ssm_out, self.p_d, self.p_proj, hp.ssm_d_inner, hp.n_embd);
                    metal_mod.metal_cmd_barrier(cb);

                    self.dispatchT2Ffn(cb, g.w.post_attn_norm, g.w.ffn_gate, g.w.ffn_up, g.w.ffn_down);
                },
                .attn => |a| {
                    self.dispatchBatchNorm(cb, a.w.attn_norm, li > 0, 2);
                    metal_mod.metal_cmd_barrier(cb);
                    self.dispatchBatchHadF16(cb, self.p_xnorm, self.p_xnorm, self.sign_5120_off, self.p_xhad, hp.n_embd, 0, 2);
                    metal_mod.metal_cmd_barrier(cb);

                    self.dispatchPq2T2(cb, a.w.attn_q, self.p_xhad, self.p_a, hp.n_embd, hp.n_head * hp.head_dim * 2);
                    self.dispatchPq2T2(cb, a.w.attn_k, self.p_xhad, self.p_c, hp.n_embd, hp.n_head_kv * hp.head_dim);
                    self.dispatchPq2T2(cb, a.w.attn_v, self.p_xhad, self.p_d, hp.n_embd, hp.n_head_kv * hp.head_dim);
                    metal_mod.metal_cmd_barrier(cb);

                    const pos_rope: [2]u32 = .{ pos, hp.rope_dim_count };
                    const rp_params: [2]f32 = .{ eps, hp.rope_freq_base };
                    const gate_byte_off: u64 = 64 * 4096 * 4;
                    metal_mod.metal_cmd_set_pipeline(cb, self.pipes.attn_prep_norm_rope_kv_batch);
                    metal_mod.metal_cmd_set_buffer(cb, self.p_a, 0, 0);
                    metal_mod.metal_cmd_set_buffer(cb, self.p_c, 0, 1);
                    metal_mod.metal_cmd_set_buffer(cb, self.p_d, 0, 2);
                    metal_mod.metal_cmd_set_buffer(cb, self.weights_buf, a.w.attn_q_norm, 3);
                    metal_mod.metal_cmd_set_buffer(cb, self.weights_buf, a.w.attn_k_norm, 4);
                    metal_mod.metal_cmd_set_buffer(cb, self.p_b, 0, 5);
                    metal_mod.metal_cmd_set_buffer(cb, self.p_c, gate_byte_off, 6);
                    metal_mod.metal_cmd_set_buffer(cb, a.k_cache, 0, 7);
                    metal_mod.metal_cmd_set_buffer(cb, a.v_cache, 0, 8);
                    metal_mod.metal_cmd_set_bytes(cb, &pos_rope, @sizeOf([2]u32), 9);
                    metal_mod.metal_cmd_set_bytes(cb, &rp_params, @sizeOf([2]f32), 10);
                    metal_mod.metal_cmd_dispatch(cb, hp.n_head + hp.n_head_kv, 2, 1, hp.head_dim, 1, 1);
                    metal_mod.metal_cmd_barrier(cb);

                    const seq_end: u32 = pos + 2;
                    if (seq_end >= 128) {
                        const p_splits: u32 = @min(32, @max(8, (seq_end + 127) / 128));
                        const sp_params: [2]u32 = .{ pos, p_splits };
                        metal_mod.metal_cmd_set_pipeline(cb, self.pipes.attn_gqa_split_kv_t2);
                        metal_mod.metal_cmd_set_buffer(cb, self.p_b, 0, 0);
                        metal_mod.metal_cmd_set_buffer(cb, a.k_cache, 0, 1);
                        metal_mod.metal_cmd_set_buffer(cb, a.v_cache, 0, 2);
                        metal_mod.metal_cmd_set_buffer(cb, self.attn_split_buf, 0, 3);
                        metal_mod.metal_cmd_set_bytes(cb, &sp_params, @sizeOf([2]u32), 4);
                        metal_mod.metal_cmd_dispatch(cb, hp.n_head_kv, p_splits, 1, 32, hp.n_head / hp.n_head_kv, 1);
                        metal_mod.metal_cmd_barrier(cb);

                        metal_mod.metal_cmd_set_pipeline(cb, self.pipes.attn_gqa_split_merge_t2);
                        metal_mod.metal_cmd_set_buffer(cb, self.attn_split_buf, 0, 0);
                        metal_mod.metal_cmd_set_buffer(cb, self.p_c, gate_byte_off, 1);
                        metal_mod.metal_cmd_set_buffer(cb, self.p_d, 0, 2);
                        metal_mod.metal_cmd_set_bytes(cb, &p_splits, @sizeOf(u32), 3);
                        metal_mod.metal_cmd_dispatch(cb, hp.n_head, 2, 1, hp.head_dim, 1, 1);
                    } else {
                        metal_mod.metal_cmd_set_pipeline(cb, self.pipes.attn_gqa_causal_batch_gated);
                        metal_mod.metal_cmd_set_buffer(cb, self.p_b, 0, 0);
                        metal_mod.metal_cmd_set_buffer(cb, self.p_c, gate_byte_off, 1);
                        metal_mod.metal_cmd_set_buffer(cb, a.k_cache, 0, 2);
                        metal_mod.metal_cmd_set_buffer(cb, a.v_cache, 0, 3);
                        metal_mod.metal_cmd_set_buffer(cb, self.p_d, 0, 4);
                        metal_mod.metal_cmd_set_bytes(cb, &pos, @sizeOf(u32), 5);
                        metal_mod.metal_cmd_dispatch(cb, hp.n_head, 2, 1, hp.head_dim, 1, 1);
                    }
                    metal_mod.metal_cmd_barrier(cb);

                    self.dispatchBatchHadF16(cb, self.p_d, self.p_d, self.sign_6144_off, self.p_c, hp.n_head * hp.head_dim, 0, 2);
                    metal_mod.metal_cmd_barrier(cb);
                    self.dispatchPq2T2(cb, a.w.attn_output, self.p_c, self.p_proj, hp.n_head * hp.head_dim, hp.n_embd);
                    metal_mod.metal_cmd_barrier(cb);

                    self.dispatchT2Ffn(cb, a.w.post_attn_norm, a.w.ffn_gate, a.w.ffn_up, a.w.ffn_down);
                },
            }
        }

        const out_args: [2]u32 = .{ hp.n_embd, 1 };
        metal_mod.metal_cmd_set_pipeline(cb, self.pipes.rmsnorm_add_batch_f32);
        metal_mod.metal_cmd_set_buffer(cb, self.p_hidden, 0, 0);
        metal_mod.metal_cmd_set_buffer(cb, self.p_proj, 0, 1);
        metal_mod.metal_cmd_set_buffer(cb, self.weights_buf, self.output_norm_off, 2);
        metal_mod.metal_cmd_set_buffer(cb, self.p_hidden, 0, 3);
        metal_mod.metal_cmd_set_buffer(cb, mtp.verify_h, 0, 4);
        metal_mod.metal_cmd_set_bytes(cb, &eps, @sizeOf(f32), 5);
        metal_mod.metal_cmd_set_bytes(cb, &out_args, @sizeOf([2]u32), 6);
        metal_mod.metal_cmd_dispatch(cb, 1, 2, 1, 256, 1, 1);
        metal_mod.metal_cmd_barrier(cb);

        self.dispatchBatchHadF16(cb, mtp.verify_h, mtp.verify_h, self.sign_5120_off, self.p_xhad, hp.n_embd, 0, 2);
        metal_mod.metal_cmd_barrier(cb);
        self.dispatchPq2T2(cb, self.output_w, self.p_xhad, self.logits, hp.n_embd, hp.n_vocab);
        metal_mod.metal_cmd_barrier(cb);

        const nv: u32 = hp.n_vocab;
        const n_part: u32 = 256;
        const logits_row1_off: u64 = @as(u64, hp.n_vocab) * 4;
        const part_row1_off: u64 = 256 * 8;
        metal_mod.metal_cmd_set_pipeline(cb, self.pipes.argmax_stage1);
        metal_mod.metal_cmd_set_buffer(cb, self.logits, 0, 0);
        metal_mod.metal_cmd_set_buffer(cb, self.argmax_part, 0, 1);
        metal_mod.metal_cmd_set_bytes(cb, &nv, @sizeOf(u32), 2);
        metal_mod.metal_cmd_dispatch(cb, n_part, 1, 1, 256, 1, 1);

        metal_mod.metal_cmd_set_buffer(cb, self.logits, logits_row1_off, 0);
        metal_mod.metal_cmd_set_buffer(cb, self.argmax_part, part_row1_off, 1);
        metal_mod.metal_cmd_set_bytes(cb, &nv, @sizeOf(u32), 2);
        metal_mod.metal_cmd_dispatch(cb, n_part, 1, 1, 256, 1, 1);
        metal_mod.metal_cmd_barrier(cb);

        metal_mod.metal_cmd_set_pipeline(cb, self.pipes.argmax_stage2);
        metal_mod.metal_cmd_set_buffer(cb, self.argmax_part, 0, 0);
        metal_mod.metal_cmd_set_buffer(cb, self.argmax_out, 0, 1);
        metal_mod.metal_cmd_set_bytes(cb, &n_part, @sizeOf(u32), 2);
        metal_mod.metal_cmd_dispatch(cb, 1, 1, 1, 256, 1, 1);

        metal_mod.metal_cmd_set_buffer(cb, self.argmax_part, part_row1_off, 0);
        metal_mod.metal_cmd_set_buffer(cb, self.argmax_out, 4, 1);
        metal_mod.metal_cmd_set_bytes(cb, &n_part, @sizeOf(u32), 2);
        metal_mod.metal_cmd_dispatch(cb, 1, 1, 1, 256, 1, 1);

        var gpu_ms: f64 = 0;
        metal_mod.metal_cmd_end_and_wait(cb, &gpu_ms);
        const out_ids = Device.contentsSlice(u32, self.argmax_out, 2);
        return .{ .t0 = out_ids[0], .t1 = out_ids[1], .gpu_ms = gpu_ms };
    }

    pub const ProfileStats = struct {
        embed_ms: f64 = 0,
        norm_had_ms: f64 = 0,
        gdn_proj_ms: f64 = 0,
        gdn_alpha_beta_ms: f64 = 0,
        gdn_conv_qk_ms: f64 = 0,
        gdn_rec_norm_ms: f64 = 0,
        gdn_out_ms: f64 = 0,
        attn_qkv_ms: f64 = 0,
        attn_prep_gqa_ms: f64 = 0,
        attn_out_ms: f64 = 0,
        ffn_gate_up_ms: f64 = 0,
        ffn_down_ms: f64 = 0,
        lm_head_ms: f64 = 0,
        argmax_ms: f64 = 0,
    };

    /// Measure per-category GPU execution time by flushing tiny stage CBs (for diagnostics only).
    pub fn profileStep(self: *BonsaiModel, token_id: u32, pos: u32) !ProfileStats {
        const hp = self.hparams;
        var st: ProfileStats = .{};
        const conv_dim = hp.ssm_n_group * hp.ssm_d_state * 2 + hp.ssm_d_inner;
        const eps: f32 = hp.rms_eps;

        const runOne = struct {
            fn end(cb: *metal_mod.MetalCmdBuf, acc: *f64) void {
                var ms: f64 = 0;
                metal_mod.metal_cmd_end_and_wait(cb, &ms);
                acc.* += ms;
            }
        }.end;

        {
            const cb = try self.dev.beginCmd(false, false);
            const params: [2]u32 = .{ hp.n_embd, token_id };
            metal_mod.metal_cmd_set_pipeline(cb, self.pipes.embed_q2_0_inv_had);
            metal_mod.metal_cmd_set_buffer(cb, self.weights_buf, self.token_embd_off, 0);
            metal_mod.metal_cmd_set_buffer(cb, self.signs_buf, self.sign_5120_off, 1);
            metal_mod.metal_cmd_set_buffer(cb, self.hidden, 0, 2);
            metal_mod.metal_cmd_set_bytes(cb, &params, @sizeOf([2]u32), 3);
            metal_mod.metal_cmd_dispatch(cb, hp.n_embd / self.hparams.hadamard_block_size, 1, 1, self.hparams.hadamard_block_size / 4, 1, 1);
            runOne(cb, &st.embed_ms);
        }

        for (self.layers, 0..) |layer, li| {
            switch (layer) {
                .gdn => |g| {
                    var cb = try self.dev.beginCmd(false, false);
                    self.dispatchRmsNormAddHad(cb, g.w.attn_norm, li > 0, true);
                    runOne(cb, &st.norm_had_ms);

                    cb = try self.dev.beginCmd(false, false);
                    self.dispatchTernaryMatVec(cb, g.w.attn_qkv, self.x_had, self.buf_a, hp.n_embd, conv_dim);
                    self.dispatchTernaryMatVec(cb, g.w.attn_gate, self.x_had, self.buf_b, hp.n_embd, hp.ssm_d_inner);
                    runOne(cb, &st.gdn_proj_ms);

                    cb = try self.dev.beginCmd(false, false);
                    self.dispatchF32MatVecPair(cb, g.w.ssm_alpha, g.w.ssm_beta, self.x_norm, self.buf_alpha, self.buf_beta, hp.n_embd, hp.ssm_dt_rank);
                    runOne(cb, &st.gdn_alpha_beta_ms);

                    cb = try self.dev.beginCmd(false, false);
                    metal_mod.metal_cmd_set_pipeline(cb, self.pipes.gdn_conv_silu);
                    metal_mod.metal_cmd_set_buffer(cb, self.buf_a, 0, 0);
                    metal_mod.metal_cmd_set_buffer(cb, self.weights_buf, g.w.ssm_conv1d, 1);
                    metal_mod.metal_cmd_set_buffer(cb, g.conv_state[self.gdn_buf_idx].?, 0, 2);
                    metal_mod.metal_cmd_set_buffer(cb, self.buf_c, 0, 3);
                    metal_mod.metal_cmd_set_bytes(cb, &conv_dim, @sizeOf(u32), 4);
                    metal_mod.metal_cmd_dispatch(cb, (conv_dim + 255) / 256, 1, 1, 256, 1, 1);
                    metal_mod.metal_cmd_set_pipeline(cb, self.pipes.gdn_qk_l2norm);
                    metal_mod.metal_cmd_set_buffer(cb, self.buf_c, 0, 0);
                    metal_mod.metal_cmd_set_bytes(cb, &eps, @sizeOf(f32), 1);
                    metal_mod.metal_cmd_dispatch(cb, hp.ssm_n_group * 2, 1, 1, 128, 1, 1);
                    runOne(cb, &st.gdn_conv_qk_ms);

                    cb = try self.dev.beginCmd(false, false);
                    metal_mod.metal_cmd_set_pipeline(cb, self.pipes.gdn_recurrence_norm_gated);
                    metal_mod.metal_cmd_set_buffer(cb, self.buf_c, 0, 0);
                    metal_mod.metal_cmd_set_buffer(cb, self.buf_alpha, 0, 1);
                    metal_mod.metal_cmd_set_buffer(cb, self.buf_beta, 0, 2);
                    metal_mod.metal_cmd_set_buffer(cb, self.weights_buf, g.w.ssm_a, 3);
                    metal_mod.metal_cmd_set_buffer(cb, self.weights_buf, g.w.ssm_dt_bias, 4);
                    metal_mod.metal_cmd_set_buffer(cb, self.buf_b, 0, 5);
                    metal_mod.metal_cmd_set_buffer(cb, self.weights_buf, g.w.ssm_norm, 6);
                    metal_mod.metal_cmd_set_buffer(cb, g.ssm_state[self.gdn_buf_idx].?, 0, 7);
                    metal_mod.metal_cmd_set_buffer(cb, self.buf_d, 0, 8);
                    metal_mod.metal_cmd_set_bytes(cb, &eps, @sizeOf(f32), 9);
                    metal_mod.metal_cmd_dispatch(cb, 32, hp.ssm_dt_rank, 1, 32, 4, 1);
                    metal_mod.metal_cmd_set_pipeline(cb, self.pipes.gdn_norm_gated);
                    metal_mod.metal_cmd_set_buffer(cb, self.buf_d, 0, 0);
                    metal_mod.metal_cmd_set_buffer(cb, self.buf_b, 0, 1);
                    metal_mod.metal_cmd_set_buffer(cb, self.weights_buf, g.w.ssm_norm, 2);
                    metal_mod.metal_cmd_set_buffer(cb, self.signs_buf, self.sign_6144_off, 3);
                    metal_mod.metal_cmd_set_buffer(cb, self.buf_c, 0, 4);
                    metal_mod.metal_cmd_set_bytes(cb, &eps, @sizeOf(f32), 5);
                    metal_mod.metal_cmd_dispatch(cb, hp.ssm_dt_rank, 1, 1, 128, 1, 1);
                    runOne(cb, &st.gdn_rec_norm_ms);

                    cb = try self.dev.beginCmd(false, false);
                    self.dispatchHadamardFwd(cb, self.buf_c, self.buf_c, self.sign_6144_off, self.buf_d, hp.ssm_d_inner, 3);
                    runOne(cb, &st.norm_had_ms);

                    cb = try self.dev.beginCmd(false, false);
                    self.dispatchTernaryMatVec(cb, g.w.ssm_out, self.buf_d, self.proj_out, hp.ssm_d_inner, hp.n_embd);
                    runOne(cb, &st.gdn_out_ms);

                    cb = try self.dev.beginCmd(false, false);
                    self.dispatchRmsNormAddHad(cb, g.w.post_attn_norm, true, false);
                    runOne(cb, &st.norm_had_ms);

                    cb = try self.dev.beginCmd(false, false);
                    self.dispatchTernaryMatVec(cb, g.w.ffn_gate, self.x_had, self.buf_a, hp.n_embd, hp.n_ff);
                    self.dispatchTernaryMatVec(cb, g.w.ffn_up, self.x_had, self.buf_b, hp.n_embd, hp.n_ff);
                    runOne(cb, &st.ffn_gate_up_ms);

                    cb = try self.dev.beginCmd(false, false);
                    self.dispatchHadamardFwd(cb, self.buf_a, self.buf_b, self.sign_17408_off, self.buf_c, hp.n_ff, 1);
                    runOne(cb, &st.norm_had_ms);

                    cb = try self.dev.beginCmd(false, false);
                    self.dispatchTernaryMatVec(cb, g.w.ffn_down, self.buf_c, self.proj_out, hp.n_ff, hp.n_embd);
                    runOne(cb, &st.ffn_down_ms);
                },
                .attn => |a| {
                    var cb = try self.dev.beginCmd(false, false);
                    self.dispatchRmsNormAddHad(cb, a.w.attn_norm, li > 0, false);
                    runOne(cb, &st.norm_had_ms);

                    cb = try self.dev.beginCmd(false, false);
                    self.dispatchTernaryMatVec(cb, a.w.attn_q, self.x_had, self.buf_a, hp.n_embd, hp.n_head * hp.head_dim * 2);
                    self.dispatchTernaryMatVec(cb, a.w.attn_k, self.x_had, self.buf_c, hp.n_embd, hp.n_head_kv * hp.head_dim);
                    self.dispatchTernaryMatVec(cb, a.w.attn_v, self.x_had, self.buf_d, hp.n_embd, hp.n_head_kv * hp.head_dim);
                    runOne(cb, &st.attn_qkv_ms);

                    cb = try self.dev.beginCmd(false, false);
                    const pos_rope: [2]u32 = .{ pos, hp.rope_dim_count };
                    const rp_params: [2]f32 = .{ eps, hp.rope_freq_base };
                    metal_mod.metal_cmd_set_pipeline(cb, self.pipes.attn_prep_norm_rope_kv);
                    metal_mod.metal_cmd_set_buffer(cb, self.buf_a, 0, 0);
                    metal_mod.metal_cmd_set_buffer(cb, self.buf_c, 0, 1);
                    metal_mod.metal_cmd_set_buffer(cb, self.buf_d, 0, 2);
                    metal_mod.metal_cmd_set_buffer(cb, self.weights_buf, a.w.attn_q_norm, 3);
                    metal_mod.metal_cmd_set_buffer(cb, self.weights_buf, a.w.attn_k_norm, 4);
                    metal_mod.metal_cmd_set_buffer(cb, self.buf_b, 0, 5);
                    metal_mod.metal_cmd_set_buffer(cb, self.buf_c, 4096 * 4, 6);
                    metal_mod.metal_cmd_set_buffer(cb, a.k_cache, 0, 7);
                    metal_mod.metal_cmd_set_buffer(cb, a.v_cache, 0, 8);
                    metal_mod.metal_cmd_set_bytes(cb, &pos_rope, @sizeOf([2]u32), 9);
                    metal_mod.metal_cmd_set_bytes(cb, &rp_params, @sizeOf([2]f32), 10);
                    metal_mod.metal_cmd_dispatch(cb, hp.n_head + hp.n_head_kv, 1, 1, hp.head_dim, 1, 1);
                    const seq_len: u32 = pos + 1;
                    self.dispatchAttnGqaDecode(cb, a.k_cache, a.v_cache, seq_len, false);
                    runOne(cb, &st.attn_prep_gqa_ms);

                    cb = try self.dev.beginCmd(false, false);
                    self.dispatchHadamardFwd(cb, self.buf_d, self.buf_d, self.sign_6144_off, self.buf_c, hp.n_head * hp.head_dim, 0);
                    runOne(cb, &st.norm_had_ms);

                    cb = try self.dev.beginCmd(false, false);
                    self.dispatchTernaryMatVec(cb, a.w.attn_output, self.buf_c, self.proj_out, hp.n_head * hp.head_dim, hp.n_embd);
                    runOne(cb, &st.attn_out_ms);

                    cb = try self.dev.beginCmd(false, false);
                    self.dispatchRmsNormAddHad(cb, a.w.post_attn_norm, true, false);
                    runOne(cb, &st.norm_had_ms);

                    cb = try self.dev.beginCmd(false, false);
                    self.dispatchTernaryMatVec(cb, a.w.ffn_gate, self.x_had, self.buf_a, hp.n_embd, hp.n_ff);
                    self.dispatchTernaryMatVec(cb, a.w.ffn_up, self.x_had, self.buf_b, hp.n_embd, hp.n_ff);
                    runOne(cb, &st.ffn_gate_up_ms);

                    cb = try self.dev.beginCmd(false, false);
                    self.dispatchHadamardFwd(cb, self.buf_a, self.buf_b, self.sign_17408_off, self.buf_c, hp.n_ff, 1);
                    runOne(cb, &st.norm_had_ms);

                    cb = try self.dev.beginCmd(false, false);
                    self.dispatchTernaryMatVec(cb, a.w.ffn_down, self.buf_c, self.proj_out, hp.n_ff, hp.n_embd);
                    runOne(cb, &st.ffn_down_ms);
                },
            }
        }

        {
            var cb = try self.dev.beginCmd(false, false);
            self.dispatchRmsNormAddHad(cb, self.output_norm_off, true, false);
            runOne(cb, &st.norm_had_ms);

            cb = try self.dev.beginCmd(false, false);
            self.dispatchTernaryMatVec(cb, self.output_w, self.x_had, self.logits, hp.n_embd, hp.n_vocab);
            runOne(cb, &st.lm_head_ms);

            cb = try self.dev.beginCmd(false, false);
            const nv: u32 = hp.n_vocab;
            const n_part: u32 = 256;
            metal_mod.metal_cmd_set_pipeline(cb, self.pipes.argmax_stage1);
            metal_mod.metal_cmd_set_buffer(cb, self.logits, 0, 0);
            metal_mod.metal_cmd_set_buffer(cb, self.argmax_part, 0, 1);
            metal_mod.metal_cmd_set_bytes(cb, &nv, @sizeOf(u32), 2);
            metal_mod.metal_cmd_dispatch(cb, n_part, 1, 1, 256, 1, 1);
            metal_mod.metal_cmd_set_pipeline(cb, self.pipes.argmax_stage2);
            metal_mod.metal_cmd_set_buffer(cb, self.argmax_part, 0, 0);
            metal_mod.metal_cmd_set_buffer(cb, self.argmax_out, 0, 1);
            metal_mod.metal_cmd_set_bytes(cb, &n_part, @sizeOf(u32), 2);
            metal_mod.metal_cmd_dispatch(cb, 1, 1, 1, 256, 1, 1);
            runOne(cb, &st.argmax_ms);
        }
        return st;
    }

    pub fn profileVerify2(self: *BonsaiModel, tok0: u32, tok1: u32, pos: u32) !ProfileStats {
        const hp = self.hparams;
        const mtp = self.mtp.?;
        var st: ProfileStats = .{};
        const conv_dim = hp.ssm_n_group * hp.ssm_d_state * 2 + hp.ssm_d_inner;
        const eps: f32 = hp.rms_eps;
        const cur_idx = self.gdn_buf_idx;
        const mid_idx = 1 - cur_idx;

        const toks = Device.contentsSlice(u32, self.p_toks, 2);
        toks[0] = tok0;
        toks[1] = tok1;

        const runOne = struct {
            fn end(cb: *metal_mod.MetalCmdBuf, acc: *f64) void {
                var ms: f64 = 0;
                metal_mod.metal_cmd_end_and_wait(cb, &ms);
                acc.* += ms;
            }
        }.end;

        {
            const cb = try self.dev.beginCmd(false, false);
            metal_mod.metal_cmd_set_pipeline(cb, self.pipes.embed_q2_0_inv_had_batch);
            metal_mod.metal_cmd_set_buffer(cb, self.weights_buf, self.token_embd_off, 0);
            metal_mod.metal_cmd_set_buffer(cb, self.signs_buf, self.sign_5120_off, 1);
            metal_mod.metal_cmd_set_buffer(cb, self.p_toks, 0, 2);
            metal_mod.metal_cmd_set_buffer(cb, self.p_hidden, 0, 3);
            metal_mod.metal_cmd_set_bytes(cb, &hp.n_embd, @sizeOf(u32), 4);
            metal_mod.metal_cmd_dispatch(cb, hp.n_embd / self.hparams.hadamard_block_size, 2, 1, self.hparams.hadamard_block_size / 4, 1, 1);
            runOne(cb, &st.embed_ms);
        }

        for (self.layers, 0..) |layer, li| {
            switch (layer) {
                .gdn => |g| {
                    var cb = try self.dev.beginCmd(false, false);
                    self.dispatchBatchNorm(cb, g.w.attn_norm, li > 0, 2);
                    runOne(cb, &st.norm_had_ms);

                    cb = try self.dev.beginCmd(false, false);
                    self.dispatchBatchHadF16(cb, self.p_xnorm, self.p_xnorm, self.sign_5120_off, self.p_xhad, hp.n_embd, 0, 2);
                    runOne(cb, &st.norm_had_ms);

                    cb = try self.dev.beginCmd(false, false);
                    const ab_dims: [3]u32 = .{ hp.n_embd / 4, hp.ssm_dt_rank, 2 };
                    metal_mod.metal_cmd_set_pipeline(cb, self.pipes.mul_mm_f32_pair);
                    metal_mod.metal_cmd_set_buffer(cb, self.weights_buf, g.w.ssm_alpha, 0);
                    metal_mod.metal_cmd_set_buffer(cb, self.weights_buf, g.w.ssm_beta, 1);
                    metal_mod.metal_cmd_set_buffer(cb, self.p_xnorm, 0, 2);
                    metal_mod.metal_cmd_set_buffer(cb, self.p_alpha, 0, 3);
                    metal_mod.metal_cmd_set_buffer(cb, self.p_beta, 0, 4);
                    metal_mod.metal_cmd_set_bytes(cb, &ab_dims, @sizeOf([3]u32), 5);
                    metal_mod.metal_cmd_dispatch(cb, hp.ssm_dt_rank, 1, 1, 128, 1, 1);
                    runOne(cb, &st.gdn_alpha_beta_ms);

                    cb = try self.dev.beginCmd(false, false);
                    self.dispatchPq2T2(cb, g.w.attn_qkv, self.p_xhad, self.p_a, hp.n_embd, conv_dim);
                    self.dispatchPq2T2(cb, g.w.attn_gate, self.p_xhad, self.p_b, hp.n_embd, hp.ssm_d_inner);
                    runOne(cb, &st.gdn_proj_ms);

                    cb = try self.dev.beginCmd(false, false);
                    metal_mod.metal_cmd_set_pipeline(cb, self.pipes.gdn_conv_silu_t2);
                    metal_mod.metal_cmd_set_buffer(cb, self.p_a, 0, 0);
                    metal_mod.metal_cmd_set_buffer(cb, self.weights_buf, g.w.ssm_conv1d, 1);
                    metal_mod.metal_cmd_set_buffer(cb, g.conv_state[cur_idx].?, 0, 2);
                    metal_mod.metal_cmd_set_buffer(cb, g.conv_state[mid_idx].?, 0, 3);
                    metal_mod.metal_cmd_set_buffer(cb, self.p_c, 0, 4);
                    metal_mod.metal_cmd_set_bytes(cb, &conv_dim, @sizeOf(u32), 5);
                    metal_mod.metal_cmd_dispatch(cb, (conv_dim + 255) / 256, 1, 1, 256, 1, 1);
                    metal_mod.metal_cmd_set_pipeline(cb, self.pipes.gdn_qk_l2norm_batch);
                    metal_mod.metal_cmd_set_buffer(cb, self.p_c, 0, 0);
                    metal_mod.metal_cmd_set_bytes(cb, &eps, @sizeOf(f32), 1);
                    metal_mod.metal_cmd_set_bytes(cb, &conv_dim, @sizeOf(u32), 2);
                    metal_mod.metal_cmd_dispatch(cb, hp.ssm_n_group * 2, 2, 1, 128, 1, 1);
                    runOne(cb, &st.gdn_conv_qk_ms);

                    cb = try self.dev.beginCmd(false, false);
                    metal_mod.metal_cmd_set_pipeline(cb, self.pipes.gdn_recurrence_t2);
                    metal_mod.metal_cmd_set_buffer(cb, self.p_c, 0, 0);
                    metal_mod.metal_cmd_set_buffer(cb, self.p_alpha, 0, 1);
                    metal_mod.metal_cmd_set_buffer(cb, self.p_beta, 0, 2);
                    metal_mod.metal_cmd_set_buffer(cb, self.weights_buf, g.w.ssm_a, 3);
                    metal_mod.metal_cmd_set_buffer(cb, self.weights_buf, g.w.ssm_dt_bias, 4);
                    metal_mod.metal_cmd_set_buffer(cb, g.ssm_state[cur_idx].?, 0, 5);
                    metal_mod.metal_cmd_set_buffer(cb, g.ssm_state[mid_idx].?, 0, 6);
                    metal_mod.metal_cmd_set_buffer(cb, self.p_d, 0, 7);
                    metal_mod.metal_cmd_set_bytes(cb, &conv_dim, @sizeOf(u32), 8);
                    metal_mod.metal_cmd_dispatch(cb, 32, hp.ssm_dt_rank, 1, 32, 4, 1);
                    metal_mod.metal_cmd_set_pipeline(cb, self.pipes.gdn_norm_gated_batch);
                    metal_mod.metal_cmd_set_buffer(cb, self.p_d, 0, 0);
                    metal_mod.metal_cmd_set_buffer(cb, self.p_b, 0, 1);
                    metal_mod.metal_cmd_set_buffer(cb, self.weights_buf, g.w.ssm_norm, 2);
                    metal_mod.metal_cmd_set_buffer(cb, self.signs_buf, self.sign_6144_off, 3);
                    metal_mod.metal_cmd_set_buffer(cb, self.p_c, 0, 4);
                    metal_mod.metal_cmd_set_bytes(cb, &eps, @sizeOf(f32), 5);
                    metal_mod.metal_cmd_dispatch(cb, hp.ssm_dt_rank, 2, 1, 128, 1, 1);
                    runOne(cb, &st.gdn_rec_norm_ms);

                    cb = try self.dev.beginCmd(false, false);
                    self.dispatchBatchHadF16(cb, self.p_c, self.p_c, self.sign_6144_off, self.p_d, hp.ssm_d_inner, 3, 2);
                    runOne(cb, &st.norm_had_ms);

                    cb = try self.dev.beginCmd(false, false);
                    self.dispatchPq2T2(cb, g.w.ssm_out, self.p_d, self.p_proj, hp.ssm_d_inner, hp.n_embd);
                    runOne(cb, &st.gdn_out_ms);

                    cb = try self.dev.beginCmd(false, false);
                    self.dispatchBatchNorm(cb, g.w.post_attn_norm, true, 2);
                    runOne(cb, &st.norm_had_ms);
                    cb = try self.dev.beginCmd(false, false);
                    self.dispatchBatchHadF16(cb, self.p_xnorm, self.p_xnorm, self.sign_5120_off, self.p_xhad, hp.n_embd, 0, 2);
                    runOne(cb, &st.norm_had_ms);
                    cb = try self.dev.beginCmd(false, false);
                    self.dispatchPq2T2(cb, g.w.ffn_gate, self.p_xhad, self.p_a, hp.n_embd, hp.n_ff);
                    self.dispatchPq2T2(cb, g.w.ffn_up, self.p_xhad, self.p_b, hp.n_embd, hp.n_ff);
                    runOne(cb, &st.ffn_gate_up_ms);
                    cb = try self.dev.beginCmd(false, false);
                    self.dispatchBatchHadF16(cb, self.p_a, self.p_b, self.sign_17408_off, self.p_c, hp.n_ff, 1, 2);
                    runOne(cb, &st.norm_had_ms);
                    cb = try self.dev.beginCmd(false, false);
                    self.dispatchPq2T2(cb, g.w.ffn_down, self.p_c, self.p_proj, hp.n_ff, hp.n_embd);
                    runOne(cb, &st.ffn_down_ms);
                },
                .attn => |a| {
                    var cb = try self.dev.beginCmd(false, false);
                    self.dispatchBatchNorm(cb, a.w.attn_norm, li > 0, 2);
                    runOne(cb, &st.norm_had_ms);
                    cb = try self.dev.beginCmd(false, false);
                    self.dispatchBatchHadF16(cb, self.p_xnorm, self.p_xnorm, self.sign_5120_off, self.p_xhad, hp.n_embd, 0, 2);
                    runOne(cb, &st.norm_had_ms);

                    cb = try self.dev.beginCmd(false, false);
                    self.dispatchPq2T2(cb, a.w.attn_q, self.p_xhad, self.p_a, hp.n_embd, hp.n_head * hp.head_dim * 2);
                    self.dispatchPq2T2(cb, a.w.attn_k, self.p_xhad, self.p_c, hp.n_embd, hp.n_head_kv * hp.head_dim);
                    self.dispatchPq2T2(cb, a.w.attn_v, self.p_xhad, self.p_d, hp.n_embd, hp.n_head_kv * hp.head_dim);
                    runOne(cb, &st.attn_qkv_ms);

                    cb = try self.dev.beginCmd(false, false);
                    const pos_rope: [2]u32 = .{ pos, hp.rope_dim_count };
                    const rp_params: [2]f32 = .{ eps, hp.rope_freq_base };
                    const gate_byte_off: u64 = 64 * 4096 * 4;
                    metal_mod.metal_cmd_set_pipeline(cb, self.pipes.attn_prep_norm_rope_kv_batch);
                    metal_mod.metal_cmd_set_buffer(cb, self.p_a, 0, 0);
                    metal_mod.metal_cmd_set_buffer(cb, self.p_c, 0, 1);
                    metal_mod.metal_cmd_set_buffer(cb, self.p_d, 0, 2);
                    metal_mod.metal_cmd_set_buffer(cb, self.weights_buf, a.w.attn_q_norm, 3);
                    metal_mod.metal_cmd_set_buffer(cb, self.weights_buf, a.w.attn_k_norm, 4);
                    metal_mod.metal_cmd_set_buffer(cb, self.p_b, 0, 5);
                    metal_mod.metal_cmd_set_buffer(cb, self.p_c, gate_byte_off, 6);
                    metal_mod.metal_cmd_set_buffer(cb, a.k_cache, 0, 7);
                    metal_mod.metal_cmd_set_buffer(cb, a.v_cache, 0, 8);
                    metal_mod.metal_cmd_set_bytes(cb, &pos_rope, @sizeOf([2]u32), 9);
                    metal_mod.metal_cmd_set_bytes(cb, &rp_params, @sizeOf([2]f32), 10);
                    metal_mod.metal_cmd_dispatch(cb, hp.n_head + hp.n_head_kv, 2, 1, hp.head_dim, 1, 1);
                    const seq_end: u32 = pos + 2;
                    if (seq_end >= 128) {
                        const p_splits: u32 = @min(32, @max(8, (seq_end + 127) / 128));
                        const sp_params: [2]u32 = .{ pos, p_splits };
                        metal_mod.metal_cmd_set_pipeline(cb, self.pipes.attn_gqa_split_kv_t2);
                        metal_mod.metal_cmd_set_buffer(cb, self.p_b, 0, 0);
                        metal_mod.metal_cmd_set_buffer(cb, a.k_cache, 0, 1);
                        metal_mod.metal_cmd_set_buffer(cb, a.v_cache, 0, 2);
                        metal_mod.metal_cmd_set_buffer(cb, self.attn_split_buf, 0, 3);
                        metal_mod.metal_cmd_set_bytes(cb, &sp_params, @sizeOf([2]u32), 4);
                        metal_mod.metal_cmd_dispatch(cb, hp.n_head_kv, p_splits, 1, 32, hp.n_head / hp.n_head_kv, 1);
                        metal_mod.metal_cmd_set_pipeline(cb, self.pipes.attn_gqa_split_merge_t2);
                        metal_mod.metal_cmd_set_buffer(cb, self.attn_split_buf, 0, 0);
                        metal_mod.metal_cmd_set_buffer(cb, self.p_c, gate_byte_off, 1);
                        metal_mod.metal_cmd_set_buffer(cb, self.p_d, 0, 2);
                        metal_mod.metal_cmd_set_bytes(cb, &p_splits, @sizeOf(u32), 3);
                        metal_mod.metal_cmd_dispatch(cb, hp.n_head, 2, 1, hp.head_dim, 1, 1);
                    } else {
                        metal_mod.metal_cmd_set_pipeline(cb, self.pipes.attn_gqa_causal_batch_gated);
                        metal_mod.metal_cmd_set_buffer(cb, self.p_b, 0, 0);
                        metal_mod.metal_cmd_set_buffer(cb, self.p_c, gate_byte_off, 1);
                        metal_mod.metal_cmd_set_buffer(cb, a.k_cache, 0, 2);
                        metal_mod.metal_cmd_set_buffer(cb, a.v_cache, 0, 3);
                        metal_mod.metal_cmd_set_buffer(cb, self.p_d, 0, 4);
                        metal_mod.metal_cmd_set_bytes(cb, &pos, @sizeOf(u32), 5);
                        metal_mod.metal_cmd_dispatch(cb, hp.n_head, 2, 1, hp.head_dim, 1, 1);
                    }
                    runOne(cb, &st.attn_prep_gqa_ms);

                    cb = try self.dev.beginCmd(false, false);
                    self.dispatchBatchHadF16(cb, self.p_d, self.p_d, self.sign_6144_off, self.p_c, hp.n_head * hp.head_dim, 0, 2);
                    runOne(cb, &st.norm_had_ms);
                    cb = try self.dev.beginCmd(false, false);
                    self.dispatchPq2T2(cb, a.w.attn_output, self.p_c, self.p_proj, hp.n_head * hp.head_dim, hp.n_embd);
                    runOne(cb, &st.attn_out_ms);

                    cb = try self.dev.beginCmd(false, false);
                    self.dispatchBatchNorm(cb, a.w.post_attn_norm, true, 2);
                    runOne(cb, &st.norm_had_ms);
                    cb = try self.dev.beginCmd(false, false);
                    self.dispatchBatchHadF16(cb, self.p_xnorm, self.p_xnorm, self.sign_5120_off, self.p_xhad, hp.n_embd, 0, 2);
                    runOne(cb, &st.norm_had_ms);
                    cb = try self.dev.beginCmd(false, false);
                    self.dispatchPq2T2(cb, a.w.ffn_gate, self.p_xhad, self.p_a, hp.n_embd, hp.n_ff);
                    self.dispatchPq2T2(cb, a.w.ffn_up, self.p_xhad, self.p_b, hp.n_embd, hp.n_ff);
                    runOne(cb, &st.ffn_gate_up_ms);
                    cb = try self.dev.beginCmd(false, false);
                    self.dispatchBatchHadF16(cb, self.p_a, self.p_b, self.sign_17408_off, self.p_c, hp.n_ff, 1, 2);
                    runOne(cb, &st.norm_had_ms);
                    cb = try self.dev.beginCmd(false, false);
                    self.dispatchPq2T2(cb, a.w.ffn_down, self.p_c, self.p_proj, hp.n_ff, hp.n_embd);
                    runOne(cb, &st.ffn_down_ms);
                },
            }
        }

        {
            var cb = try self.dev.beginCmd(false, false);
            const out_args: [2]u32 = .{ hp.n_embd, 1 };
            metal_mod.metal_cmd_set_pipeline(cb, self.pipes.rmsnorm_add_batch_f32);
            metal_mod.metal_cmd_set_buffer(cb, self.p_hidden, 0, 0);
            metal_mod.metal_cmd_set_buffer(cb, self.p_proj, 0, 1);
            metal_mod.metal_cmd_set_buffer(cb, self.weights_buf, self.output_norm_off, 2);
            metal_mod.metal_cmd_set_buffer(cb, self.p_hidden, 0, 3);
            metal_mod.metal_cmd_set_buffer(cb, mtp.verify_h, 0, 4);
            metal_mod.metal_cmd_set_bytes(cb, &eps, @sizeOf(f32), 5);
            metal_mod.metal_cmd_set_bytes(cb, &out_args, @sizeOf([2]u32), 6);
            metal_mod.metal_cmd_dispatch(cb, 1, 2, 1, 256, 1, 1);
            runOne(cb, &st.norm_had_ms);

            cb = try self.dev.beginCmd(false, false);
            self.dispatchBatchHadF16(cb, mtp.verify_h, mtp.verify_h, self.sign_5120_off, self.p_xhad, hp.n_embd, 0, 2);
            runOne(cb, &st.norm_had_ms);

            cb = try self.dev.beginCmd(false, false);
            self.dispatchPq2T2(cb, self.output_w, self.p_xhad, self.logits, hp.n_embd, hp.n_vocab);
            runOne(cb, &st.lm_head_ms);
        }
        return st;
    }
};
