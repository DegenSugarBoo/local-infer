const std = @import("std");
const gguf_mod = @import("gguf.zig");
const tok_mod = @import("tokenizer.zig");
const metal_mod = @import("metal.zig");
const model_mod = @import("model.zig");
const repack_mod = @import("repack.zig");
const sc = @import("state_cache.zig");

const Io = std.Io;

fn nowNs() i128 {
    var ts: std.c.timespec = undefined;
    _ = std.c.clock_gettime(.MONOTONIC, &ts);
    return @as(i128, ts.sec) * 1_000_000_000 + @as(i128, ts.nsec);
}

const MtpProfile = struct {
    const Depth = struct {
        rounds_by_match: [5]u32 = @splat(0),
        draft_wall_ns: i128 = 0,
        draft_gpu_ms: f64 = 0,
        verify_wall_ns: i128 = 0,
        verify_gpu_ms: f64 = 0,
        decision_ns: i128 = 0,
    };

    by_depth: [4]Depth = @splat(.{}),

    fn print(self: MtpProfile) void {
        for (self.by_depth, 1..) |bucket, depth| {
            var rounds: u32 = 0;
            var committed: u32 = 0;
            for (bucket.rounds_by_match, 1..) |count, tokens| {
                rounds += count;
                committed += count * @as(u32, @intCast(tokens));
            }
            if (rounds == 0) continue;
            std.debug.print(
                "[mtp-profile] depth={d} rounds={d} committed={d} matches={d},{d},{d},{d} draft_wall_ms={d:.3} draft_gpu_ms={d:.3} verify_wall_ms={d:.3} verify_gpu_ms={d:.3} decision_ms={d:.3}\n",
                .{
                    depth,
                    rounds,
                    committed,
                    bucket.rounds_by_match[0],
                    bucket.rounds_by_match[1],
                    bucket.rounds_by_match[2],
                    bucket.rounds_by_match[3],
                    nsToMs(bucket.draft_wall_ns),
                    bucket.draft_gpu_ms,
                    nsToMs(bucket.verify_wall_ns),
                    bucket.verify_gpu_ms,
                    nsToMs(bucket.decision_ns),
                },
            );
        }
    }
};

fn nsToMs(ns: i128) f64 {
    return @as(f64, @floatFromInt(ns)) / 1e6;
}

/// Prompt-lookup drafting: longest recent suffix n-gram (n = 12 down to 3... capped by history)
/// whose earlier occurrence is followed by >= min(cap,5) tokens; returns those following tokens.
fn Device_contents(buf: *metal_mod.MetalBuffer, n: usize) []f32 {
    return metal_mod.Device.contentsSlice(f32, buf, n);
}

fn lookupDraft(history: []const u32, cap: usize) []const u32 {
    var width = @min(12, history.len / 2);
    while (width >= 3) : (width -= 1) {
        const start = history.len - width;
        const suffix = history[start..];
        var cursor = start;
        while (cursor > width) {
            cursor -= 1;
            if (suffix[width - 1] != history[cursor - 1]) continue;
            const available = @min(cap, start - cursor);
            if (available < @min(cap, 5)) continue;
            if (std.mem.eql(u32, suffix, history[cursor - width .. cursor])) {
                return history[cursor .. cursor + available];
            }
        }
    }
    return &.{};
}

// Adaptive verify width: verify only the draft prefix that maximizes expected tokens per ms.
// Costs (ms) of a verify pass with 2/3/4 rows and of the 3-draft chain; override with
// LOCAL_INFER_VCOST="v2,v3,v4,draft". LOCAL_INFER_ADAPT=0 disables.
var adapt_on: bool = true;
var vcost: [5]f32 = .{ 0, 73, 82, 93, 116 };
var draft_cost: f32 = 20;
// Calibration: per draft position, 10 probability bins of (proposed, accepted).
var calib: [3][10][2]u32 = std.mem.zeroes([3][10][2]u32);

// 9B (32 layers) costs measured from --mtp-profile on the M4 Air: verify 2/3/4 rows, draft chain.
fn adaptInit(n_layers: u32) void {
    if (n_layers <= 32) {
        vcost = .{ 0, 26, 26, 28.5, 35.5 };
        draft_cost = 12;
    }
    if (std.c.getenv("LOCAL_INFER_MM128")) |v| model_mod.mm_n128_off = (v[0] == '0');
    if (std.c.getenv("LOCAL_INFER_MMH16")) |v| model_mod.mm_h16 = (v[0] != '0');
    if (std.c.getenv("LOCAL_INFER_ADAPT")) |v| adapt_on = !(v[0] == '0');
    if (std.c.getenv("LOCAL_INFER_VCOST")) |v| {
        var it = std.mem.splitScalar(u8, std.mem.span(v), ',');
        var i: usize = 2;
        while (it.next()) |f| : (i += 1) {
            const x = std.fmt.parseFloat(f32, f) catch continue;
            if (i <= 4) vcost[i] = x else draft_cost = x;
        }
    }
}

fn adaptiveWidth(probs: []const f32, depth: u32) u32 {
    var best_k: u32 = depth;
    var best_rate: f32 = -1;
    var e: f32 = 1;
    var run: f32 = 1;
    var k: u32 = 1;
    while (k <= depth) : (k += 1) {
        run *= probs[k - 1];
        e += run;
        const rate = e / (draft_cost + vcost[k + 1]);
        if (rate > best_rate) {
            best_rate = rate;
            best_k = k;
        }
    }
    return best_k;
}

fn calibPrint() void {
    for (0..3) |d| {
        var any = false;
        for (calib[d]) |b| any = any or b[0] > 0;
        if (!any) continue;
        std.debug.print("[calib] draft{d}:", .{d + 1});
        for (calib[d], 0..) |b, bi| if (b[0] > 0) std.debug.print(" p{d}x:{d}/{d}", .{ bi, b[1], b[0] });
        std.debug.print("\n", .{});
    }
}

const MtpRound = struct {
    drafts: [4]u32,
    depth: u32,
    matched: u32,
    next: u32,
    gpu_ms: f64,
};

fn runMtpRound(
    model: *model_mod.BonsaiModel,
    token: u32,
    pos: u32,
    prev_acc: []const u32,
    depth_in: u32,
    profile: ?*MtpProfile,
    lookup: ?[]const u32,
) !MtpRound {
    const start = if (profile != null) nowNs() else 0;
    // With lookup drafts, run one MTP step anyway: it records this round's accepted tokens in the
    // MTP layer's KV cache, so later MTP drafts stay as good as without the hybrid.
    var draft: struct { drafts: [4]u32, gpu_ms: f64 } = .{ .drafts = .{ 0, 0, 0, 0 }, .gpu_ms = 0 };
    var probs: [3]f32 = .{ 1, 1, 1 };
    var depth = depth_in;
    if (lookup) |l| {
        draft.gpu_ms = try model.stepMtpUpkeep(token, pos, prev_acc);
        @memcpy(draft.drafts[0..depth], l[0..depth]);
    } else {
        const d = try model.stepMtpDraftChain(token, pos, prev_acc, depth);
        draft.gpu_ms = d.gpu_ms;
        @memcpy(draft.drafts[0..depth], d.drafts[0..depth]);
        probs = d.probs;
        if (adapt_on and depth >= 2) depth = adaptiveWidth(probs[0..depth], depth);
    }
    const draft_end = if (profile != null) nowNs() else 0;

    var inputs: [5]u32 = undefined;
    inputs[0] = token;
    @memcpy(inputs[1..][0..depth], draft.drafts[0..depth]);
    const verify = try model.stepVerifyN(inputs[0 .. depth + 1], pos);
    const verify_end = if (profile != null) nowNs() else 0;

    var matched: u32 = 0;
    while (matched < depth and verify.toks[matched] == draft.drafts[matched]) : (matched += 1) {}
    if (lookup == null) {
        var j: usize = 0;
        while (j < depth and j <= matched) : (j += 1) {
            const bin: usize = @min(9, @as(usize, @intFromFloat(@max(0, probs[j]) * 10)));
            calib[j][bin][0] += 1;
            if (j < matched) calib[j][bin][1] += 1;
        }
    }
    // Full acceptance leaves the final recurrent state in the current slot.
    if (matched < depth) model.rollbackGdnTo(matched);
    if (profile) |stats| {
        const decision_end = nowNs();
        const bucket = &stats.by_depth[depth - 1];
        bucket.rounds_by_match[matched] += 1;
        bucket.draft_wall_ns += draft_end - start;
        bucket.draft_gpu_ms += draft.gpu_ms;
        bucket.verify_wall_ns += verify_end - draft_end;
        bucket.verify_gpu_ms += verify.gpu_ms;
        bucket.decision_ns += decision_end - verify_end;
    }
    return .{
        .drafts = draft.drafts,
        .depth = depth,
        .matched = matched,
        .next = verify.toks[matched],
        .gpu_ms = draft.gpu_ms + verify.gpu_ms,
    };
}

extern "c" fn read(fd: c_int, buf: [*]u8, n: usize) isize;

const StdinReader = struct {
    buf: [65536]u8 = undefined,
    start: usize = 0,
    end: usize = 0,

    fn fill(self: *StdinReader) bool {
        if (self.start > 0) {
            std.mem.copyForwards(u8, self.buf[0 .. self.end - self.start], self.buf[self.start..self.end]);
            self.end -= self.start;
            self.start = 0;
        }
        if (self.end == self.buf.len) return false;
        const r = read(0, self.buf[self.end..].ptr, self.buf.len - self.end);
        if (r <= 0) return false;
        self.end += @intCast(r);
        return true;
    }

    /// Next line without the newline; null at EOF. The slice is valid until the next call.
    fn line(self: *StdinReader, dst: []u8) ?[]u8 {
        while (true) {
            if (std.mem.indexOfScalar(u8, self.buf[self.start..self.end], '\n')) |i| {
                const l = self.buf[self.start .. self.start + i];
                const n = @min(l.len, dst.len);
                @memcpy(dst[0..n], l[0..n]);
                self.start += i + 1;
                return dst[0..n];
            }
            if (!self.fill()) return null;
        }
    }

    fn exact(self: *StdinReader, dst: []u8) bool {
        var got: usize = 0;
        while (got < dst.len) {
            if (self.start == self.end and !self.fill()) return false;
            const n = @min(dst.len - got, self.end - self.start);
            @memcpy(dst[got..][0..n], self.buf[self.start..][0..n]);
            self.start += n;
            got += n;
        }
        return true;
    }
};

fn isPrefix(pre: []const u32, full: []const u32) bool {
    return pre.len < full.len and std.mem.eql(u32, pre, full[0..pre.len]);
}

/// Persistent generation server over stdin/stdout (driven by tools/bonsai_server.py).
///   request:  "GEN <max_new_tokens> <n_bytes>\n" followed by n_bytes of prompt text (special tokens parsed)
///   stream:   "T <token_id> <hex of token bytes>\n" per generated token
///   finish:   "END <stop|length|ctx> <prompt_tokens> <reused_tokens> <prefill_ms> <decode_ms> <gen_tokens>\n"
///   errors:   "ERR <message>\n"; "QUIT\n" or EOF exits.
/// Reuses state across requests: continues from the current sequence when it is a prefix of the new
/// prompt, else restores an in-memory snapshot taken at the end of the previous prompt, else the
/// on-disk prompt cache (--state-cache), else prefills cold. Greedy output is the same either way.
fn serveLoop(
    gpa: std.mem.Allocator,
    model: *model_mod.BonsaiModel,
    tokenizer: *const tok_mod.Tokenizer,
    out: *std.Io.Writer,
    eos_id: u32,
    mtp_drafts: u32,
    hybrid_depth: u32,
    max_ctx: u32,
    state_cache_dir: ?[]const u8,
    ident: u64,
) !void {
    var stop_ids: [3]u32 = .{ eos_id, eos_id, eos_id };
    inline for (.{ "<|im_end|>", "<|endoftext|>" }, 1..) |st, si| {
        const t = try tokenizer.encode(gpa, st, true);
        defer gpa.free(t);
        if (t.len == 1) stop_ids[si] = t[0];
    }
    var im_start_id: u32 = std.math.maxInt(u32);
    {
        const t = try tokenizer.encode(gpa, "<|im_start|>", true);
        defer gpa.free(t);
        if (t.len == 1) im_start_id = t[0];
    }
    var state_ids: std.ArrayList(u32) = .empty;
    defer state_ids.deinit(gpa);
    var anchor_ids: std.ArrayList(u32) = .empty;
    defer anchor_ids.deinit(gpa);
    var anchor_valid = false;
    const snap = try gpa.alloc(u8, model.gdnSnapshotSize());
    defer gpa.free(snap);
    var hist: std.ArrayList(u32) = .empty;
    defer hist.deinit(gpa);
    var text: std.ArrayList(u8) = .empty;
    defer text.deinit(gpa);

    model.resetState();
    var rd: StdinReader = .{};
    var lb: [256]u8 = undefined;
    try out.print("READY {d} {d}\n", .{ max_ctx, stop_ids[1] });
    try out.flush();
    std.debug.print("[serve] ready (ctx {d}, snapshot {d:.1} MiB)\n", .{ max_ctx, @as(f64, @floatFromInt(snap.len)) / 1048576.0 });

    while (rd.line(&lb)) |ln| {
        if (std.mem.eql(u8, ln, "QUIT")) break;
        var it = std.mem.tokenizeScalar(u8, ln, ' ');
        const cmd = it.next() orelse continue;
        if (!std.mem.eql(u8, cmd, "GEN")) {
            try out.print("ERR unknown command\n", .{});
            try out.flush();
            continue;
        }
        const max_req = std.fmt.parseInt(u32, it.next() orelse "0", 10) catch 0;
        const nbytes = std.fmt.parseInt(usize, it.next() orelse "0", 10) catch 0;
        try text.resize(gpa, nbytes);
        if (!rd.exact(text.items)) break;
        const ids = try tokenizer.encode(gpa, text.items, true);
        defer gpa.free(ids);
        if (ids.len == 0 or max_req == 0 or ids.len + 1 >= max_ctx) {
            try out.print("ERR prompt {d} tokens does not fit context {d}\n", .{ ids.len, max_ctx });
            try out.flush();
            continue;
        }
        const max_new: u32 = @min(max_req, max_ctx - @as(u32, @intCast(ids.len)));
        const t0 = nowNs();

        // Pick the longest reusable prefix.
        var base: usize = 0;
        var from_scratch = false;
        const st_ok = isPrefix(state_ids.items, ids) and state_ids.items.len > 0;
        const an_ok = anchor_valid and isPrefix(anchor_ids.items, ids) and anchor_ids.items.len > 0;
        if (st_ok and (!an_ok or state_ids.items.len >= anchor_ids.items.len)) {
            try model.flushMtpPending();
            base = state_ids.items.len;
        } else if (an_ok) {
            model.gdnSnapshotRestore(snap);
            base = anchor_ids.items.len;
        } else {
            from_scratch = true;
            model.resetState();
            anchor_valid = false;
            if (state_cache_dir) |dir| {
                if (sc.findBest(gpa, dir, ident, ids)) |f| {
                    if (sc.load(model, f)) |n| base = n else |_| model.resetState();
                }
            }
        }
        state_ids.clearRetainingCapacity();

        const reused = base;
        const split = ids.len - 1;
        // Disk snapshot at the end of the system message (the start of the 2nd chat turn), so every
        // new session with the same system prompt + tools starts warm whatever its first message is.
        if (from_scratch and state_cache_dir != null) {
            var nth: u32 = 0;
            var cut: usize = 0;
            for (ids, 0..) |t, ti| if (t == im_start_id) {
                nth += 1;
                if (nth == 2) {
                    cut = ti;
                    break;
                }
            };
            if (cut > base + 256 and cut < split) {
                _ = try model.evalPromptTokens(ids[base..cut], @intCast(base), false);
                base = cut;
                _ = sc.save(model, state_cache_dir.?, ident, ids[0..cut]) catch |err| blk: {
                    std.debug.print("[serve] state-cache save failed: {}\n", .{err});
                    break :blk 0;
                };
            }
        }
        if (split > base) _ = try model.evalPromptTokens(ids[base..split], @intCast(base), false);
        model.gdnSnapshotSave(snap);
        anchor_ids.clearRetainingCapacity();
        try anchor_ids.appendSlice(gpa, ids[0..split]);
        anchor_valid = true;
        var cur_tok = try model.evalPromptTokens(ids[split..], @intCast(split), true);
        try state_ids.appendSlice(gpa, ids);
        const t_dec = nowNs();

        var n_gen: u32 = 0;
        var reason: []const u8 = "length";
        var pos: u32 = @intCast(ids.len);
        hist.clearRetainingCapacity();
        try hist.appendSlice(gpa, ids);
        var prev_acc: [4]u32 = undefined;
        var prev_acc_len: usize = 0;
        var acc_hist: [2][5][5]u32 = std.mem.zeroes([2][5][5]u32); // [lookup?][depth][matched]
        gen: while (true) {
            // cur_tok is generated but not yet fed to the model.
            try serveEmit(gpa, tokenizer, out, cur_tok);
            n_gen += 1;
            try hist.append(gpa, cur_tok);
            if (std.mem.indexOfScalar(u32, &stop_ids, cur_tok) != null) {
                reason = "stop";
                break;
            }
            if (n_gen >= max_new) break;
            if (pos + 1 >= max_ctx) {
                reason = "ctx";
                break;
            }
            const rem_gen: u32 = max_new - n_gen;
            const rem_ctx: u32 = max_ctx - pos;
            const d_cnt: u32 = if (model.mtp != null) @min(mtp_drafts, @min(rem_gen, rem_ctx - 1)) else 0;
            if (d_cnt == 0) {
                const r = try model.stepToken(cur_tok, pos, true);
                try state_ids.append(gpa, cur_tok);
                pos += 1;
                cur_tok = r.next_token;
                prev_acc_len = 0;
                continue;
            }
            var lk: ?[]const u32 = null;
            var depth_now = d_cnt;
            if (hybrid_depth > 0) {
                const l = lookupDraft(hist.items, d_cnt);
                if (l.len >= d_cnt) lk = l else depth_now = @min(d_cnt, hybrid_depth);
            }
            const round = try runMtpRound(model, cur_tok, pos, prev_acc[0..prev_acc_len], depth_now, null, lk);
            acc_hist[@intFromBool(lk != null)][round.depth][round.matched] += 1;
            try state_ids.append(gpa, cur_tok);
            try state_ids.appendSlice(gpa, round.drafts[0..round.matched]);
            pos += round.matched + 1;
            prev_acc = round.drafts;
            prev_acc_len = round.matched;
            for (round.drafts[0..round.matched]) |dt| {
                try serveEmit(gpa, tokenizer, out, dt);
                n_gen += 1;
                try hist.append(gpa, dt);
                if (std.mem.indexOfScalar(u32, &stop_ids, dt) != null) {
                    reason = "stop";
                    break :gen;
                }
                if (n_gen >= max_new) break :gen;
            }
            try out.flush();
            cur_tok = round.next;
        }
        const t_end = nowNs();
        for (0..2) |li| for (1..5) |dd| {
            const hrow = acc_hist[li][dd];
            var tot: u32 = 0;
            for (hrow) |c| tot += c;
            if (tot > 0) std.debug.print("[accept] {s} depth {d}: rounds {d} matched0..4 {d},{d},{d},{d},{d}\n", .{ if (li == 1) "lookup" else "mtp", dd, tot, hrow[0], hrow[1], hrow[2], hrow[3], hrow[4] });
        };
        calibPrint();
        try out.print("END {s} {d} {d} {d:.1} {d:.1} {d}\n", .{ reason, ids.len, reused, nsToMs(t_dec - t0), nsToMs(t_end - t_dec), n_gen });
        try out.flush();
        std.debug.print("[serve] prompt {d} (reused {d}) prefill {d:.0} ms | gen {d} in {d:.0} ms ({d:.1} tok/s) | {s}\n", .{
            ids.len, reused, nsToMs(t_dec - t0), n_gen, nsToMs(t_end - t_dec),
            1000.0 * @as(f64, @floatFromInt(n_gen)) / @max(nsToMs(t_end - t_dec), 1e-3), reason,
        });
    }
}

fn serveEmit(gpa: std.mem.Allocator, tokenizer: *const tok_mod.Tokenizer, out: *std.Io.Writer, id: u32) !void {
    const piece = try tokenizer.decodeToken(gpa, id, true);
    defer gpa.free(piece);
    try out.print("T {d} ", .{id});
    for (piece) |b| try out.print("{x:0>2}", .{b});
    try out.print("\n", .{});
}

extern "c" fn mach_host_self() c_uint;
extern "c" fn host_statistics64(host: c_uint, flavor: c_int, info: [*]u32, count: *c_uint) c_int;
extern "c" var vm_page_size: usize;

/// Free + inactive + purgeable + speculative bytes via host_statistics64; null on failure.
fn availableMemBytes() ?u64 {
    var info: [64]u32 = @splat(0);
    var count: c_uint = 64;
    if (host_statistics64(mach_host_self(), 4, &info, &count) != 0) return null;
    // vm_statistics64: free[0] active[1] inactive[2] wire[3], 9 x u64 counters [4..21], purgeable[22] speculative[23]
    const pages: u64 = @as(u64, info[0]) + info[2] + info[22] + info[23];
    return pages * vm_page_size;
}

fn memoryGuard(gguf: *const gguf_mod.GgufFile, cache: ?*const repack_mod.RepackCache, max_ctx: *u32, has_mtp: bool, drafts: u32, prompt_len: u32, n_gen: u32, auto: bool) void {
    const hp = gguf.hparams;
    const MiB: f64 = 1048576.0;
    const n_active: u64 = blk: {
        if (std.c.getenv("LOCAL_INFER_LAYERS")) |p| {
            const v = std.fmt.parseInt(u32, std.mem.span(p), 10) catch break :blk hp.n_layers;
            if (v >= 1 and v < hp.n_layers) break :blk v;
        }
        break :blk hp.n_layers;
    };
    const full_w: u64 = (if (cache) |c| @as(u64, c.file_size) + 463 * 1048576 else gguf.file_size);
    // slice mode: only the active layers' weights (+ ~1 GiB for embedding/output head) become resident
    const weights_main: u64 = if (n_active < hp.n_layers) @min(full_w, full_w * n_active / hp.n_layers + (1 << 30)) else full_w;
    const weights: u64 = weights_main + (if (has_mtp) @as(u64, 239) * 1048576 else 0);
    const slots: u64 = if (has_mtp) @min(4, drafts + 1) else 1;
    const n_gdn: u64 = n_active - n_active / hp.full_attn_interval;
    const conv_dim: u64 = @as(u64, hp.ssm_n_group) * hp.ssm_d_state * 2 + hp.ssm_d_inner;
    const gdn_state = n_gdn * slots * (conv_dim * 16 + @as(u64, hp.ssm_dt_rank) * hp.ssm_d_state * hp.ssm_d_state * 2);
    const scratch: u64 = 64 * 1048576 + slots * hp.n_vocab * 4 + 64 * @as(u64, hp.n_ff) * 4 * 3;
    const fixed = weights + gdn_state + scratch;
    const kv_layers: u64 = n_active / hp.full_attn_interval + (if (has_mtp) @as(u64, 1) else 0);
    const per_ctx: u64 = kv_layers * 2 * hp.n_head_kv * hp.head_dim * 2;
    const footprint = fixed + per_ctx * max_ctx.*;
    // LOCAL_INFER_MEM_AVAIL_MB overrides the probe (testing the guard without exhausting memory)
    const avail_probe: ?u64 = if (std.c.getenv("LOCAL_INFER_MEM_AVAIL_MB")) |p| (std.fmt.parseInt(u64, std.mem.span(p), 10) catch 0) * 1048576 else availableMemBytes();
    const avail = avail_probe orelse {
        std.debug.print("[mem-guard] could not query free memory (expected footprint {d:.0} MiB)\n", .{@as(f64, @floatFromInt(footprint)) / MiB});
        return;
    };
    const margin: u64 = 3 << 29; // 1.5 GiB
    const budget: u64 = if (avail > margin) avail - margin else 0;
    if (footprint <= budget and !auto) return;
    if (footprint > budget) std.debug.print(
        "[mem-guard] WARNING (layers {d}): expected resident footprint {d:.0} MiB (weights {d:.0} + state/scratch {d:.0} + KV {d:.0} for -c {d}) exceeds available {d:.0} MiB (free+inactive+speculative+purgeable) minus 1.5 GiB margin; expect swapping. Use --max-ctx-auto or lower -c.\n",
        .{ n_active, @as(f64, @floatFromInt(footprint)) / MiB, @as(f64, @floatFromInt(weights)) / MiB, @as(f64, @floatFromInt(gdn_state + scratch)) / MiB, @as(f64, @floatFromInt(per_ctx * max_ctx.*)) / MiB, max_ctx.*, @as(f64, @floatFromInt(avail)) / MiB },
    );
    if (auto) {
        const fit: u64 = if (budget > fixed) (budget - fixed) / per_ctx else 0;
        var nc: u32 = @intCast(@min(@as(u64, max_ctx.*), fit));
        nc = nc / 64 * 64;
        if (nc < 256) {
            std.debug.print("[mem-guard] WARNING: even weights+state alone exceed the memory budget; clamping -c to minimum 256\n", .{});
            nc = @min(max_ctx.*, 256);
        }
        if (nc != max_ctx.*) {
            std.debug.print("[mem-guard] --max-ctx-auto: lowering -c {d} -> {d} (KV {d:.0} MiB)\n", .{ max_ctx.*, nc, @as(f64, @floatFromInt(per_ctx * nc)) / MiB });
            if (nc < prompt_len + n_gen) std.debug.print("[mem-guard] WARNING: new context {d} is below prompt {d} + n {d}; generation will be truncated\n", .{ nc, prompt_len, n_gen });
            max_ctx.* = nc;
        }
    }
}

extern "c" fn fopen(path: [*:0]const u8, mode: [*:0]const u8) ?*anyopaque;
extern "c" fn fread(p: [*]u8, sz: usize, n: usize, f: *anyopaque) usize;
extern "c" fn fwrite(p: [*]const u8, sz: usize, n: usize, f: *anyopaque) usize;
extern "c" fn fclose(f: *anyopaque) c_int;

/// STATE_CACHE_CHECK=<path>: first run writes final logits (+MTP hidden) to <path>; later runs compare against it.
fn stateCacheCheck(model: *model_mod.BonsaiModel, path_z: [:0]const u8) void {
    const nv = model.hparams.n_vocab;
    const ne = model.hparams.n_embd;
    const total = nv + (if (model.mtp != null) ne else 0);
    var cur = std.heap.c_allocator.alloc(f32, total) catch return;
    defer std.heap.c_allocator.free(cur);
    @memcpy(cur[0..nv], @as([*]const f32, @ptrCast(@alignCast(metal_mod.metal_buffer_contents(model.logits).?)))[0..nv]);
    if (model.mtp) |m| @memcpy(cur[nv..], @as([*]const f32, @ptrCast(@alignCast(metal_mod.metal_buffer_contents(m.verify_h).?)))[0..ne]);
    var sum: f64 = 0;
    for (cur) |v| sum += v;
    const bytes = std.mem.sliceAsBytes(cur);
    if (fopen(path_z.ptr, "rb")) |f| {
        defer _ = fclose(f);
        const ref = std.heap.c_allocator.alloc(f32, total) catch return;
        defer std.heap.c_allocator.free(ref);
        if (fread(std.mem.sliceAsBytes(ref).ptr, 1, bytes.len, f) != bytes.len) {
            std.debug.print("[state-check] reference file short/mismatched layout\n", .{});
            return;
        }
        var md_l: f32 = 0;
        var md_h: f32 = 0;
        for (cur, ref, 0..) |a, b, k| {
            const d = @abs(a - b);
            if (k < nv) md_l = @max(md_l, d) else md_h = @max(md_h, d);
        }
        std.debug.print("[state-check] COMPARE vs {s}: logits max_abs_diff {e} | mtp_hidden max_abs_diff {e} | checksum {d:.6}\n", .{ path_z, md_l, md_h, sum });
    } else if (fopen(path_z.ptr, "wb")) |f| {
        _ = fwrite(bytes.ptr, 1, bytes.len, f);
        _ = fclose(f);
        std.debug.print("[state-check] WROTE reference {s} checksum {d:.6}\n", .{ path_z, sum });
    }
}

fn readWholeFile(alloc: std.mem.Allocator, io: Io, path: []const u8) ![]u8 {
    const f = try Io.Dir.cwd().openFile(io, path, .{});
    defer f.close(io);
    const st = try f.stat(io);
    const buf = try alloc.alloc(u8, @intCast(st.size));
    errdefer alloc.free(buf);
    var total: usize = 0;
    while (total < buf.len) {
        const n = std.c.read(f.handle, buf.ptr + total, buf.len - total);
        if (n <= 0) break;
        total += @intCast(n);
    }
    return buf[0..total];
}

pub fn main(init: std.process.Init) !void {
    const gpa = std.heap.c_allocator;
    const io = init.io;
    const args = try init.minimal.args.toSlice(init.arena.allocator());

    var model_path: []const u8 = "models/Ternary-Bonsai-2.5-27B-Q2_0.gguf";
    var cache_path: []const u8 = "models/Ternary-Bonsai-2.5-27B-PQ2_vt8.zbonsai";
    var prompt: []const u8 = "The capital of France is";
    var prompt_file: ?[]const u8 = null;
    var n_gen: u32 = 32;
    var max_ctx: u32 = 4096;
    var only_tokenize = false;
    var build_cache = false;
    var use_q2 = false;
    var bench_mode = false;
    var profile_mode = false;
    var mtp_path: ?[]const u8 = null;
    var mtp_drafts: u32 = 1;
    var mtp_profile = false;
    var lookup_width: u32 = 0;
    var acc_n: u32 = 0;
    var lookup_variant: u32 = 3;
    var vbench = false;
    var pprof = false;
    var serve = false;
    var hybrid_depth: u32 = 0;
    var lut_ffn = false;
    var no_residency_set = false;
    var bench_reps: u32 = 3;
    var bench_p: u32 = 8;
    var bench_n: u32 = 128;
    var bench_d: u32 = 0;
    var print_ids = false;
    var state_cache_dir: ?[]const u8 = null;
    var max_ctx_auto = false;
    var cache_set = false;
    const mtp27_default = "models/bonsai25_mtp_blk64.bin";

    var i: usize = 1;
    while (i < args.len) : (i += 1) {
        const a = args[i];
        if (std.mem.eql(u8, a, "--model") or std.mem.eql(u8, a, "-m")) {
            i += 1;
            model_path = args[i];
        } else if (std.mem.eql(u8, a, "--cache")) {
            i += 1;
            cache_path = args[i];
            cache_set = true;
        } else if (std.mem.eql(u8, a, "--prompt") or std.mem.eql(u8, a, "-p")) {
            i += 1;
            prompt = args[i];
        } else if (std.mem.eql(u8, a, "--prompt-file") or std.mem.eql(u8, a, "-f")) {
            i += 1;
            prompt_file = args[i];
        } else if (std.mem.eql(u8, a, "-n")) {
            i += 1;
            n_gen = try std.fmt.parseInt(u32, args[i], 10);
        } else if (std.mem.eql(u8, a, "-c")) {
            i += 1;
            max_ctx = try std.fmt.parseInt(u32, args[i], 10);
        } else if (std.mem.eql(u8, a, "--tokenize")) {
            only_tokenize = true;
        } else if (std.mem.eql(u8, a, "--build-cache")) {
            build_cache = true;
        } else if (std.mem.eql(u8, a, "--use-q2")) {
            use_q2 = true;
        } else if (std.mem.eql(u8, a, "--ids")) {
            print_ids = true;
        } else if (std.mem.eql(u8, a, "--bench")) {
            bench_mode = true;
        } else if (std.mem.eql(u8, a, "--profile")) {
            profile_mode = true;
        } else if (std.mem.eql(u8, a, "--reps")) {
            i += 1;
            bench_reps = try std.fmt.parseInt(u32, args[i], 10);
        } else if (std.mem.eql(u8, a, "--bp")) {
            i += 1;
            bench_p = try std.fmt.parseInt(u32, args[i], 10);
        } else if (std.mem.eql(u8, a, "--bn")) {
            i += 1;
            bench_n = try std.fmt.parseInt(u32, args[i], 10);
        } else if (std.mem.eql(u8, a, "--mtp")) {
            mtp_path = mtp27_default;
        } else if (std.mem.eql(u8, a, "--mtp-drafts")) {
            i += 1;
            mtp_drafts = try std.fmt.parseInt(u32, args[i], 10);
            if (mtp_path == null) mtp_path = mtp27_default;
        } else if (std.mem.eql(u8, a, "--lookup-width")) {
            i += 1;
            lookup_width = try std.fmt.parseInt(u32, args[i], 10);
            if (lookup_width != 0 and (lookup_width < 2 or lookup_width > 8)) return error.InvalidWidth;
        } else if (std.mem.eql(u8, a, "--lut-ffn")) {
            lut_ffn = true;
        } else if (std.mem.eql(u8, a, "--lookup-variant")) {
            i += 1;
            lookup_variant = try std.fmt.parseInt(u32, args[i], 10);
        } else if (std.mem.eql(u8, a, "--no-residency-set")) {
            no_residency_set = true;
        } else if (std.mem.eql(u8, a, "--mtp-profile")) {
            mtp_profile = true;
        } else if (std.mem.eql(u8, a, "--mtp-path")) {
            i += 1;
            mtp_path = args[i];
        } else if (std.mem.eql(u8, a, "--attn-compare")) {
            model_mod.attn_compare = true;
        } else if (std.mem.eql(u8, a, "--dump-logits")) {
            model_mod.dump_logits = true;
        } else if (std.mem.eql(u8, a, "--attn")) {
            i += 1;
            model_mod.attn_mode = try std.fmt.parseInt(u32, args[i], 10);
        } else if (std.mem.eql(u8, a, "--hybrid")) {
            // --hybrid D: prompt-lookup drafts (up to --mtp-drafts tokens) when the n-gram matches,
            // MTP drafts at depth D otherwise.
            i += 1;
            hybrid_depth = try std.fmt.parseInt(u32, args[i], 10);
        } else if (std.mem.eql(u8, a, "--serve")) {
            serve = true;
        } else if (std.mem.eql(u8, a, "--vbench")) {
            vbench = true;
        } else if (std.mem.eql(u8, a, "--pprof")) {
            pprof = true;
        } else if (std.mem.eql(u8, a, "--acc")) {
            // --acc N: teacher-forced next-token top-1 accuracy over the first N prompt tokens (needs --lookup-width 8).
            i += 1;
            acc_n = try std.fmt.parseInt(u32, args[i], 10);
        } else if (std.mem.eql(u8, a, "--state-cache")) {
            i += 1;
            state_cache_dir = args[i];
        } else if (std.mem.eql(u8, a, "--max-ctx-auto")) {
            max_ctx_auto = true;
        } else if (std.mem.eql(u8, a, "--bd")) {
            i += 1;
            bench_d = try std.fmt.parseInt(u32, args[i], 10);
        }
    }

    // A model other than the default 27B gets its own repack cache next to it, and never the 27B
    // MTP sidecar by default (it must come from --mtp-path).
    const is_default_model = std.mem.endsWith(u8, model_path, "Ternary-Bonsai-2.5-27B-Q2_0.gguf");
    if (!is_default_model) {
        if (!cache_set) {
            const stem = if (std.mem.endsWith(u8, model_path, ".gguf")) model_path[0 .. model_path.len - 5] else model_path;
            cache_path = try std.fmt.allocPrint(init.arena.allocator(), "{s}.PQ2_vt8.zbonsai", .{stem});
        }
        if (mtp_path != null and mtp_path.?.ptr == mtp27_default.ptr) mtp_path = null;
    }

    // Depth 4 is for lookup rounds only (5-row verify); MTP-drafted rounds stay at depth <= 3.
    if (mtp_path != null and (mtp_drafts < 1 or mtp_drafts > 4)) return error.InvalidMtpDepth;
    if (mtp_drafts == 4 and (hybrid_depth < 1 or hybrid_depth > 3)) return error.InvalidMtpDepth;
    if (mtp_profile and mtp_path == null) return error.MtpRequired;
    if (profile_mode and mtp_profile) return error.ConflictingMtpProfileMode;

    var loaded_prompt: ?[]u8 = null;
    defer if (loaded_prompt) |p| gpa.free(p);
    if (prompt_file) |pf| {
        loaded_prompt = try readWholeFile(gpa, io, pf);
        prompt = loaded_prompt.?;
    }

    const t_load0 = nowNs();
    var gguf = try gguf_mod.GgufFile.open(gpa, io, model_path);
    defer gguf.deinit();

    if (build_cache) {
        const t0 = nowNs();
        std.debug.print("[repack] Building verified lossless PQ2_0-vt8 cache at {s} ...\n", .{cache_path});
        try repack_mod.buildPq2Vt8Cache(gpa, io, &gguf, cache_path);
        const dt_ms = @as(f64, @floatFromInt(nowNs() - t0)) / 1e6;
        std.debug.print("[repack] Built & bit-exact verified all 401 matrices in {d:.1} ms!\n", .{dt_ms});
        return;
    }

    var tokenizer = try tok_mod.Tokenizer.init(
        gpa,
        gguf.tokens,
        gguf.token_types,
        gguf.merges,
        gguf.eos_token_id,
        gguf.bos_token_id,
        gguf.pad_token_id,
    );
    defer tokenizer.deinit();

    const prompt_ids = try tokenizer.encode(gpa, prompt, true);
    defer gpa.free(prompt_ids);

    var stdout_buf: [4096]u8 = undefined;
    var stdout_w: Io.File.Writer = .init(.stdout(), io, &stdout_buf);
    const out = &stdout_w.interface;

    if (only_tokenize) {
        for (prompt_ids, 0..) |id, idx| {
            if (idx > 0) try out.print(",", .{});
            try out.print("{d}", .{id});
        }
        try out.print("\n", .{});
        try out.flush();
        return;
    }

    var cache_opt: ?repack_mod.RepackCache = null;
    defer if (cache_opt) |*c| c.deinit();
    if (!use_q2) {
        cache_opt = repack_mod.RepackCache.open(gpa, io, cache_path) catch |err| blk: {
            std.debug.print("[local-infer] Note: cache open ({s}) returned {}, using Q2_0\n", .{ cache_path, err });
            break :blk null;
        };
    }

    var dev = try metal_mod.Device.init();
    defer dev.deinit();
    const cache_ptr: ?*const repack_mod.RepackCache = if (cache_opt) |*c| c else null;
    if ((bench_mode or profile_mode) and bench_d + bench_p + bench_n > max_ctx) {
        max_ctx = bench_d + bench_p + bench_n + 64;
    }
    memoryGuard(&gguf, cache_ptr, &max_ctx, mtp_path != null, mtp_drafts, @intCast(prompt_ids.len), n_gen, max_ctx_auto);
    adaptInit(gguf.hparams.n_layers);
    var model = try model_mod.BonsaiModel.init(gpa, dev, &gguf, cache_ptr, max_ctx, mtp_path, mtp_drafts, no_residency_set, lookup_width, io);
    defer model.deinit();
    if (std.c.getenv("LOCAL_INFER_ANE")) |d| {
        if (d[0] != 0 and d[0] != '0') try model.initAne(std.mem.span(d));
    }
    const load_ms = @as(f64, @floatFromInt(nowNs() - t_load0)) / 1e6;

    std.debug.print(
        "[local-infer] Device: {s} | Format: {s}{s} | WorkingSet: {d:.1} MB | ctx: {d} | Loaded in {d:.1} ms\n",
        .{
            dev.info.nameSlice(),
            if (model.use_pq2) "PQ2_0-vt8 (2.125 bpw)" else "Q2_0 (2.25 bpw)",
            if (model.mtp != null) " + MTP(blk.64 Q4_0)" else "",
            @as(f64, @floatFromInt(dev.info.recommended_max_working_set_bytes)) / (1024.0 * 1024.0),
            max_ctx,
            load_ms,
        },
    );

    if (serve) {
        const ident: u64 = if (state_cache_dir != null) sc.identity(&model, model_path, gguf.file_size) else 0;
        return serveLoop(gpa, &model, &tokenizer, out, gguf.eos_token_id, mtp_drafts, hybrid_depth, max_ctx, state_cache_dir, ident);
    }

    if (acc_n > 0) {
        if (lookup_width < 8) return error.AccNeedsLookupWidth8;
        const n: usize = @min(acc_n, prompt_ids.len);
        var ids: [8]u32 = undefined;
        var hits: usize = 0;
        var total: usize = 0;
        var hash: u64 = 1469598103934665603;
        var pos: usize = 0;
        std.debug.print("ACC_IDS:", .{});
        while (pos + 1 < n) {
            const acc_w: usize = if (std.c.getenv("LOCAL_INFER_ACC_W")) |v| (std.fmt.parseInt(usize, std.mem.span(v), 10) catch 8) else 8;
            const w: usize = @min(acc_w, n - pos);
            if (w == 1) {
                ids[0] = (try model.stepToken(prompt_ids[pos], @intCast(pos), true)).next_token;
            } else _ = try model.stepPrefillBatch(prompt_ids[pos .. pos + w], @intCast(pos), true, ids[0..w]);
            for (0..w) |j| {
                if (pos + j + 1 < n) {
                    total += 1;
                    if (ids[j] == prompt_ids[pos + j + 1]) hits += 1;
                }
                hash = (hash ^ ids[j]) *% 1099511628211;
                std.debug.print(" {d}", .{ids[j]});
            }
            pos += w;
        }
        std.debug.print("\n[acc] tokens {d} top1 {d}/{d} = {d:.2}% | argmax hash {x}\n", .{ n, hits, total, 100.0 * @as(f64, @floatFromInt(hits)) / @as(f64, @floatFromInt(@max(total, 1))), hash });
        return;
    }

    if (pprof) {
        // Prefill breakdown: one 64-token chunk at depth bench_d, with stage groups skipped.
        if (bench_d > 0) try model.touchKvForDepth(bench_d);
        var toks: [64]u32 = undefined;
        for (&toks, 0..) |*t, ti| t.* = 1000 + @as(u32, @intCast(ti * 7));
        const Cfg = struct { mask: u32, name: []const u8 };
        const cfgs = [_]Cfg{
            .{ .mask = 0, .name = "full" },          .{ .mask = 1, .name = "-gdn_proj" },
            .{ .mask = 2, .name = "-attn_proj" },    .{ .mask = 4, .name = "-ffn (norm+had+3 mm)" },
            .{ .mask = 16, .name = "-attn_core" },   .{ .mask = 32, .name = "-gdn_core" },
            .{ .mask = 64, .name = "-mtp_layer" },   .{ .mask = 127, .name = "-all (norms/had/embed left)" },
        };
        for (cfgs) |c| {
            model_mod.prof_skip = c.mask;
            var t: [5]f64 = undefined;
            for (0..7) |r| {
                const res = try model.stepPrefillBatch(toks[0..64], bench_d, false, null);
                if (r >= 2) t[r - 2] = res.gpu_ms;
            }
            std.mem.sort(f64, &t, {}, std.sort.asc(f64));
            std.debug.print("[pprof] d={d} {s:<30} median {d:8.1} ms  ({d:5.1} tok/s)\n", .{ bench_d, c.name, t[2], 64000.0 / t[2] });
        }
        model_mod.prof_skip = 0;
        return;
    }
    if (vbench) {
        // Times the batched verify pass at synthetic depth bench_d, per width and with stage groups skipped.
        if (bench_d > 0) try model.touchKvForDepth(bench_d);
        model.resetState();
        if (model.mtp != null) {
            // Decode-path profile: single-token step (W1) and the 3-4 row MTP verifier, per stage group.
            const names = [_][]const u8{ "full", "-gdn_proj", "-attn_proj", "-ffn_gate_up", "-ffn_down", "-lm_head", "-attn_core", "-gdn_core", "-norm_had", "-all" };
            const masks = [_]u32{ 0, 1, 2, 4, 8, 16, 32, 64, 128, 255 };
            var vt: [4]u32 = .{ 1000, 1001, 1002, 1003 };
            for ([_]u32{ 4, 3 }) |w| {
                for (masks, names) |mk, nm| {
                    model_mod.prof_skip2 = mk;
                    var t: [7]f64 = undefined;
                    for (0..9) |r| {
                        const g = if (w == 1) (try model.stepToken(vt[0], bench_d, true)).gpu_ms else (try model.stepVerifyN(vt[0..w], bench_d)).gpu_ms;
                        if (r >= 2) t[r - 2] = g;
                    }
                    std.mem.sort(f64, &t, {}, std.sort.asc(f64));
                    std.debug.print("[vprof] d={d} W{d} {s:<14} median {d:7.2} ms  min {d:7.2}\n", .{ bench_d, w, nm, t[3], t[0] });
                }
            }
            var dt: [7]f64 = undefined;
            for (0..9) |r| {
                const g = (try model.stepMtpDraftChain(vt[0], bench_d, &.{}, 1)).gpu_ms;
                if (r >= 2) dt[r - 2] = g;
            }
            std.mem.sort(f64, &dt, {}, std.sort.asc(f64));
            std.debug.print("[vprof] d={d} mtp draft x1      median {d:7.2} ms\n", .{ bench_d, dt[3] });
            for (0..9) |r| {
                const g = (try model.stepMtpDraftChain(vt[0], bench_d, &.{}, 3)).gpu_ms;
                if (r >= 2) dt[r - 2] = g;
            }
            std.mem.sort(f64, &dt, {}, std.sort.asc(f64));
            std.debug.print("[vprof] d={d} mtp draft x3      median {d:7.2} ms\n", .{ bench_d, dt[3] });
            model_mod.prof_skip2 = 0;
            return;
        }
        model.wide_bk128 = lookup_variant & 1 != 0;
        model.wide_attn = lookup_variant & 2 != 0;
        model.lut_ffn = lut_ffn;
        var toks: [16]u32 = undefined;
        for (&toks, 0..) |*t, ti| t.* = 1000 + @as(u32, @intCast(ti));
        var ids: [16]u32 = undefined;
        const Cfg = struct { w: u32, mask: u32, name: []const u8 };
        const cfgs = [_]Cfg{
            .{ .w = 1, .mask = 0, .name = "W1 full" },     .{ .w = 2, .mask = 0, .name = "W2 full" },
            .{ .w = 3, .mask = 0, .name = "W3 full" },     .{ .w = 4, .mask = 0, .name = "W4 full" },
            .{ .w = 8, .mask = 0, .name = "W8 full" },
            .{ .w = 8, .mask = 1, .name = "W8 -gdn_proj" }, .{ .w = 8, .mask = 2, .name = "W8 -attn_proj" },
            .{ .w = 8, .mask = 4, .name = "W8 -ffn" },     .{ .w = 8, .mask = 8, .name = "W8 -lm_head" },
            .{ .w = 8, .mask = 16, .name = "W8 -attn_core" }, .{ .w = 8, .mask = 32, .name = "W8 -gdn_core" },
            .{ .w = 8, .mask = 63, .name = "W8 -all(norms,embed,argmax left)" },
        };
        for (cfgs) |c| {
            model_mod.prof_skip = c.mask;
            var t: [7]f64 = undefined;
            for (0..9) |r| {
                const res = try model.stepPrefillBatch(toks[0..c.w], bench_d, true, ids[0..c.w]);
                if (r >= 2) t[r - 2] = res.gpu_ms;
            }
            std.mem.sort(f64, &t, {}, std.sort.asc(f64));
            std.debug.print("[vbench] d={d} {s:<34} median {d:7.2} ms  min {d:7.2}\n", .{ bench_d, c.name, t[3], t[0] });
        }
        model_mod.prof_skip = 0;
        return;
    }

    if (profile_mode) {
        if (bench_d > 0) try model.touchKvForDepth(bench_d);
        model.resetState();
        _ = try model.stepToken(100, bench_d, true);
        if (model.mtp != null) {
            const d1 = try model.stepMtpDraft(100, bench_d + 1, null);
            const d2 = try model.stepMtpDraft(101, bench_d + 2, 100);
            const v2 = try model.stepVerify2(101, d2.draft_tok, bench_d + 2);
            const s = try model.profileVerify2(101, d2.draft_tok, bench_d + 4);
            const tot = s.embed_ms + s.norm_had_ms + s.gdn_proj_ms + s.gdn_alpha_beta_ms +
                s.gdn_conv_qk_ms + s.gdn_rec_norm_ms + s.gdn_out_ms +
                s.attn_qkv_ms + s.attn_prep_gqa_ms + s.attn_out_ms +
                s.ffn_gate_up_ms + s.ffn_down_ms + s.lm_head_ms + s.argmax_ms;
            std.debug.print(
                \\--- MTP GPU Timing (d={d}) ---
                \\  draft(M=1): {d:6.2} ms | draft(M=2): {d:6.2} ms | verify(T=2) CB: {d:6.2} ms
                \\--- Verify(T=2) Stage Breakdown (sum={d:.2} ms) ---
                \\  embed:         {d:6.2} ms | norm+hadamard: {d:6.2} ms
                \\  gdn_qkv+gate:  {d:6.2} ms | gdn_a+b (F32): {d:6.2} ms | gdn_conv+qk: {d:6.2} ms | gdn_rec+norm: {d:6.2} ms | gdn_out: {d:6.2} ms
                \\  attn_qkv:      {d:6.2} ms | attn_prep+gqa: {d:6.2} ms | attn_out: {d:6.2} ms
                \\  ffn_gate+up:   {d:6.2} ms | ffn_down:      {d:6.2} ms | lm_head: {d:6.2} ms
                \\
            , .{
                bench_d, d1.gpu_ms, d2.gpu_ms, v2.gpu_ms, tot,
                s.embed_ms, s.norm_had_ms,
                s.gdn_proj_ms, s.gdn_alpha_beta_ms, s.gdn_conv_qk_ms, s.gdn_rec_norm_ms, s.gdn_out_ms,
                s.attn_qkv_ms, s.attn_prep_gqa_ms, s.attn_out_ms,
                s.ffn_gate_up_ms, s.ffn_down_ms, s.lm_head_ms,
            });
            return;
        }
        const s = try model.profileStep(100, bench_d + 1);
        const tot = s.embed_ms + s.norm_had_ms + s.gdn_proj_ms + s.gdn_alpha_beta_ms +
            s.gdn_conv_qk_ms + s.gdn_rec_norm_ms + s.gdn_out_ms +
            s.attn_qkv_ms + s.attn_prep_gqa_ms + s.attn_out_ms +
            s.ffn_gate_up_ms + s.ffn_down_ms + s.lm_head_ms + s.argmax_ms;
        std.debug.print(
            \\--- GPU Stage Breakdown (d={d}, sum={d:.2} ms across stage CBs) ---
            \\  embed:         {d:6.2} ms
            \\  norm+hadamard: {d:6.2} ms
            \\  gdn_qkv+gate:  {d:6.2} ms
            \\  gdn_a+b (F32): {d:6.2} ms
            \\  gdn_conv+qk:   {d:6.2} ms
            \\  gdn_rec+norm:  {d:6.2} ms
            \\  gdn_ssm_out:   {d:6.2} ms
            \\  attn_qkv:      {d:6.2} ms
            \\  attn_prep+gqa: {d:6.2} ms
            \\  attn_out:      {d:6.2} ms
            \\  ffn_gate+up:   {d:6.2} ms
            \\  ffn_down:      {d:6.2} ms
            \\  lm_head:       {d:6.2} ms
            \\  argmax:        {d:6.2} ms
            \\
        , .{
            bench_d,            tot,
            s.embed_ms,         s.norm_had_ms,
            s.gdn_proj_ms,      s.gdn_alpha_beta_ms,
            s.gdn_conv_qk_ms,   s.gdn_rec_norm_ms,
            s.gdn_out_ms,       s.attn_qkv_ms,
            s.attn_prep_gqa_ms, s.attn_out_ms,
            s.ffn_gate_up_ms,   s.ffn_down_ms,
            s.lm_head_ms,       s.argmax_ms,
        });
        return;
    }

    if (bench_mode) {
        if (bench_d > 0) try model.touchKvForDepth(bench_d);
        model.resetState();
        _ = try model.stepToken(100, bench_d, true);

        var tg_times = try gpa.alloc(f64, bench_reps);
        defer gpa.free(tg_times);
        var pp_buf = try gpa.alloc(u32, bench_p);
        defer gpa.free(pp_buf);
        for (0..bench_p) |pi| {
            pp_buf[pi] = if (pi < prompt_ids.len) prompt_ids[pi] else (100 + @as(u32, @intCast(pi & 1023)));
        }

        for (0..bench_reps) |rep| {
            model.resetState();
            const t_p0 = nowNs();
            var cur_tok: u32 = if (bench_p > 0) try model.evalPromptTokens(pp_buf, bench_d, true) else 100;
            const t_g0 = nowNs();
            const pp_s = @as(f64, @floatFromInt(t_g0 - t_p0)) / 1e9;
            var sum_gpu_ms: f64 = 0;
            var n_drafts: u32 = 0;
            var n_acc: u32 = 0;
            var mtp_stats: MtpProfile = .{};
            if (model.mtp != null) {
                var pos_b: u32 = bench_d + bench_p;
                var produced: u32 = 0;
                var prev_acc: [4]u32 = undefined;
                var prev_acc_len: usize = 0;
                while (produced < bench_n) {
                    const rem = bench_n - produced;
                    const d_cnt: u32 = @min(mtp_drafts, rem - 1);
                    if (d_cnt == 0) {
                        const r = try model.stepToken(cur_tok, pos_b, true);
                        cur_tok = r.next_token;
                        sum_gpu_ms += r.gpu_ms;
                        pos_b += 1;
                        produced += 1;
                        break;
                    }
                    const round = try runMtpRound(&model, cur_tok, pos_b, prev_acc[0..prev_acc_len], d_cnt, if (mtp_profile) &mtp_stats else null, null);
                    sum_gpu_ms += round.gpu_ms;
                    n_drafts += d_cnt;
                    n_acc += round.matched;
                    prev_acc = round.drafts;
                    prev_acc_len = round.matched;
                    cur_tok = round.next;
                    pos_b += round.matched + 1;
                    produced += round.matched + 1;
                }
            } else {
                for (0..bench_n) |gi| {
                    const r = try model.stepToken(cur_tok, bench_d + bench_p + @as(u32, @intCast(gi)), true);
                    cur_tok = r.next_token;
                    sum_gpu_ms += r.gpu_ms;
                }
            }
            const tg_s = @as(f64, @floatFromInt(nowNs() - t_g0)) / 1e9;
            tg_times[rep] = @as(f64, @floatFromInt(bench_n)) / tg_s;
            if (mtp_profile) mtp_stats.print();
            if (model.mtp != null) {
                const acc_pct = if (n_drafts > 0) @as(f64, @floatFromInt(n_acc)) * 100.0 / @as(f64, @floatFromInt(n_drafts)) else 0.0;
                std.debug.print(
                    "[bench rep {d} d={d} MTP] pp{d}: {d:.2} tok/s | tg{d}: {d:.2} tok/s ({d:.2} ms/tok wall, {d:.2} ms GPU) | acc {d}/{d} ({d:.1}%)\n",
                    .{
                        rep + 1,
                        bench_d,
                        bench_p,
                        if (bench_p > 0) @as(f64, @floatFromInt(bench_p)) / pp_s else 0.0,
                        bench_n,
                        tg_times[rep],
                        (tg_s * 1000.0) / @as(f64, @floatFromInt(bench_n)),
                        sum_gpu_ms / @as(f64, @floatFromInt(bench_n)),
                        n_acc,
                        n_drafts,
                        acc_pct,
                    },
                );
            } else {
                std.debug.print(
                    "[bench rep {d} d={d}] pp{d}: {d:.2} tok/s ({d:.2} ms/tok) | tg{d}: {d:.2} tok/s ({d:.2} ms/tok wall, {d:.2} ms GPU)\n",
                    .{
                        rep + 1,
                        bench_d,
                        bench_p,
                        if (bench_p > 0) @as(f64, @floatFromInt(bench_p)) / pp_s else 0.0,
                        if (bench_p > 0) (pp_s * 1000.0) / @as(f64, @floatFromInt(bench_p)) else 0.0,
                        bench_n,
                        tg_times[rep],
                        (tg_s * 1000.0) / @as(f64, @floatFromInt(bench_n)),
                        sum_gpu_ms / @as(f64, @floatFromInt(bench_n)),
                    },
                );
            }
        }
        std.mem.sort(f64, tg_times, {}, std.sort.asc(f64));
        std.debug.print("RESULT (d={d}) tg{d} median: {d:.3} tok/s (min={d:.3}, max={d:.3})\n", .{
            bench_d, bench_n, tg_times[tg_times.len / 2], tg_times[0], tg_times[tg_times.len - 1],
        });
        return;
    }

    if (lookup_width > 0) {
        if (model.mtp != null or model.pq2_buf == null) return error.IncompatibleLookupModel;
        if (prompt_ids.len == 0 or prompt_ids.len >= max_ctx) return error.InvalidPrompt;
        var history: std.ArrayList(u32) = .empty;
        defer history.deinit(gpa);
        try history.appendSlice(gpa, prompt_ids);
        model.resetState();
        const prefill_t0 = nowNs();
        const first = try model.evalPromptTokens(prompt_ids, 0, true);
        const decode_t0 = nowNs();
        std.debug.print("LOOKUP prefilled {d} tokens in {d:.1} ms\n", .{ prompt_ids.len, @as(f64, @floatFromInt(decode_t0 - prefill_t0)) / 1e6 });
        if (n_gen > 0) try history.append(gpa, first);
        model.wide_bk128 = lookup_variant & 1 != 0;
        model.wide_attn = lookup_variant & 2 != 0;
        model.lut_ffn = lut_ffn;
        var steps: u32 = 0;
        var plain_steps: u32 = 0;
        var proposed: u32 = 0;
        var accepted: u32 = 0;
        var verify_ms: f64 = 0;
        var rollback_ms: f64 = 0;
        const out_limit = @min(n_gen, max_ctx - @as(u32, @intCast(prompt_ids.len)) + 1);
        outer: while (history.items.len - prompt_ids.len < out_limit and history.items[history.items.len - 1] != gguf.eos_token_id) {
            const pos: u32 = @intCast(history.items.len - 1);
            const cur = history.items[pos];
            const cap = @min(lookup_width - 1, out_limit - @as(u32, @intCast(history.items.len - prompt_ids.len)) - 1);
            const draft = lookupDraft(history.items, cap);
            if (draft.len < @min(lookup_width - 1, 5)) {
                const r = try model.stepToken(cur, pos, true);
                plain_steps += 1;
                try history.append(gpa, r.next_token);
                continue;
            }
            var tokens: [8]u32 = undefined;
            var predictions: [8]u32 = undefined;
            tokens[0] = cur;
            @memcpy(tokens[1..][0..draft.len], draft);
            if (std.c.getenv("LOOKUP_CORRUPT") != null) {
                // debug: force a rejection at draft index (steps % len) to exercise rollback
                const k = steps % draft.len;
                tokens[k + 1] = (tokens[k + 1] +% 7) % 1000;
            }
            var dbg_snap: std.ArrayList(u8) = .empty;
            defer dbg_snap.deinit(gpa);
            const dbg = std.c.getenv("LOOKUP_CHECK") != null;
            const dbg2 = std.c.getenv("LOOKUP_CHECK2") != null;
            if (dbg or dbg2 or std.c.getenv("LOOKUP_CHECK3") != null) try model.snapshotGdn(gpa, false, &dbg_snap);
            const r = try model.stepPrefillBatch(tokens[0 .. draft.len + 1], pos, false, predictions[0 .. draft.len + 1]);
            if (std.c.getenv("LOOKUP_CHECK3") != null) {
                // compare per-row batch logits against sequential single-token logits
                const nv = model.hparams.n_vocab;
                const rows = draft.len + 1;
                const bl = try gpa.alloc(f32, rows * nv);
                defer gpa.free(bl);
                @memcpy(bl, Device_contents(model.logits, rows * nv)[0 .. rows * nv]);
                var post: std.ArrayList(u8) = .empty;
                defer post.deinit(gpa);
                try model.snapshotGdn(gpa, false, &post);
                try model.snapshotGdn(gpa, true, &dbg_snap);
                for (0..rows) |ri| {
                    const sg = try model.stepToken(tokens[ri], pos + @as(u32, @intCast(ri)), true);
                    const lg = Device_contents(model.logits, nv);
                    const brow = bl[ri * nv ..][0..nv];
                    var md: f32 = 0;
                    var t1: f32 = -1e30;
                    var t2: f32 = -1e30;
                    var bi: usize = 0;
                    for (lg, 0..) |v, vi| {
                        md = @max(md, @abs(v - brow[vi]));
                        if (v > t1) { t2 = t1; t1 = v; } else if (v > t2) t2 = v;
                    }
                    for (brow, 0..) |v, vi| if (v > brow[bi]) { bi = vi; };
                    std.debug.print("LOGITS pos={d} row={d} maxabsdiff={d:.5} top1 seq={d} batch={d} margin={d:.4} (top1 val {d:.3})\n", .{ pos, ri, md, sg.next_token, bi, t1 - t2, t1 });
                }
                try model.snapshotGdn(gpa, true, &post);
            }
            if (dbg) {
                var post: std.ArrayList(u8) = .empty;
                defer post.deinit(gpa);
                try model.snapshotGdn(gpa, false, &post);
                try model.snapshotGdn(gpa, true, &dbg_snap);
                const single = try model.stepToken(cur, pos, true);
                const lg = Device_contents(model.logits, model.hparams.n_vocab);
                var b1: f32 = -1e30;
                var b2: f32 = -1e30;
                var top_i: usize = 0;
                for (lg, 0..) |v, vi| {
                    if (v > b1) { b2 = b1; b1 = v; top_i = vi; } else if (v > b2) b2 = v;
                }
                std.debug.print("TOP1 {d} {d:.4} gap {d:.5}\n", .{ top_i, b1, b1 - b2 });
                std.debug.print("CHECK pos={d} batch_row0={d} single={d}\n", .{ pos, predictions[0], single.next_token });
                try model.snapshotGdn(gpa, true, &post);
            }

            steps += 1;
            proposed += @intCast(draft.len);
            verify_ms += r.gpu_ms;
            if (std.c.getenv("LOOKUP_DEBUG") != null) std.debug.print("PASS pos={d} tokens={any} preds={any}\n", .{ pos, tokens[0 .. draft.len + 1], predictions[0 .. draft.len + 1] });
            var matched: usize = 0;
            while (matched < draft.len and tokens[matched + 1] == predictions[matched]) : (matched += 1) {
                try history.append(gpa, tokens[matched + 1]);
                accepted += 1;
                if (tokens[matched + 1] == gguf.eos_token_id) break :outer;
            }
            if (std.c.getenv("LOOKUP_CHECK2") != null and matched < draft.len) {
                // compare checkpoint-restored state against sequential stepToken state
                model.restoreBatchCheckpoint(matched);
                var ck: std.ArrayList(u8) = .empty;
                defer ck.deinit(gpa);
                try model.snapshotGdn(gpa, false, &ck);
                try model.snapshotGdn(gpa, true, &dbg_snap);
                for (0..matched + 1) |ri| _ = try model.stepToken(tokens[ri], pos + @as(u32, @intCast(ri)), true);
                var sq: std.ArrayList(u8) = .empty;
                defer sq.deinit(gpa);
                try model.snapshotGdn(gpa, false, &sq);
                std.debug.print("STATE COMPARE pass pos={d} matched={d}\n", .{ pos, matched });
                model.compareGdn(ck.items, sq.items);
                return;
            }
            if (matched < draft.len) {
                // GDN state currently holds the state after all rows; restore the checkpoint after row `matched`.
                const t0 = nowNs();
                model.restoreBatchCheckpoint(matched);
                rollback_ms += @as(f64, @floatFromInt(nowNs() - t0)) / 1e6;
            }
            try history.append(gpa, predictions[matched]);
        }
        const decode_ms = @as(f64, @floatFromInt(nowNs() - decode_t0)) / 1e6;
        const generated = history.items[prompt_ids.len..];
        if (print_ids) {
            std.debug.print("GEN_IDS:", .{});
            for (generated, 0..) |id, token_index| std.debug.print("{s}{d}", .{ if (token_index == 0) "" else ",", id });
            std.debug.print("\n", .{});
        }
        for (generated) |id| {
            const piece = try tokenizer.decodeToken(gpa, id, true);
            defer gpa.free(piece);
            try out.print("{s}", .{piece});
        }
        try out.flush();
        const decoded = generated.len -| 1;
        const fsteps: f64 = @floatFromInt(@max(steps, 1));
        std.debug.print("LOOKUP decode {d} tokens, {d:.2} tok/s, accepted {d}/{d} in {d} verify passes + {d} plain steps | tokens/pass {d:.2} | verify GPU {d:.1} ms total ({d:.1} ms/pass) | rollback {d:.1} ms\n", .{
            decoded, 1000.0 * @as(f64, @floatFromInt(decoded)) / decode_ms, accepted, proposed, steps, plain_steps,
            @as(f64, @floatFromInt(accepted + steps)) / fsteps, verify_ms, verify_ms / fsteps, rollback_ms,
        });
        return;
    }

    model.resetState();
    var start_n: u32 = 0;
    var ident: u64 = 0;
    if (state_cache_dir) |dir| {
        ident = sc.identity(&model, model_path, gguf.file_size);
        if (sc.findBest(gpa, dir, ident, prompt_ids)) |f| {
            const tl = nowNs();
            if (sc.load(&model, f)) |n| {
                start_n = n;
                std.debug.print("[state-cache] restored snapshot of {d}/{d} prompt tokens from {s} in {d:.1} ms\n", .{ n, prompt_ids.len, std.mem.sliceTo(&f.path, 0), nsToMs(nowNs() - tl) });
            } else |err| {
                std.debug.print("[state-cache] restore failed ({}); cold prefill\n", .{err});
                model.resetState();
            }
        } else std.debug.print("[state-cache] no usable snapshot (cold prefill)\n", .{});
    }
    var save_ns: i128 = 0;
    const t_prefill0 = nowNs();
    var next_tok: u32 = 0;
    if (prompt_ids.len > 0) {
        if (state_cache_dir != null and prompt_ids.len >= 2) {
            const split = prompt_ids.len - 1;
            if (split > start_n) {
                _ = try model.evalPromptTokens(prompt_ids[start_n..split], start_n, false);
                const ts = nowNs();
                if (sc.save(&model, state_cache_dir.?, ident, prompt_ids[0..split])) |bytes| {
                    std.debug.print("[state-cache] saved snapshot of {d} tokens ({d:.1} MiB) in {d:.1} ms\n", .{ split, @as(f64, @floatFromInt(bytes)) / 1048576.0, nsToMs(nowNs() - ts) });
                } else |err| std.debug.print("[state-cache] save failed: {}\n", .{err});
                save_ns = nowNs() - ts;
            }
            next_tok = try model.evalPromptTokens(prompt_ids[split..], @intCast(split), true);
        } else {
            next_tok = try model.evalPromptTokens(prompt_ids[start_n..], start_n, true);
        }
    }
    const t_decode0 = nowNs();
    const prefill_ms = @as(f64, @floatFromInt(t_decode0 - t_prefill0 - save_ns)) / 1e6;
    if (std.c.getenv("STATE_CACHE_CHECK")) |p| stateCacheCheck(&model, std.mem.span(p));

    var gen_ids: std.ArrayList(u32) = .empty;
    defer gen_ids.deinit(gpa);
    var sum_gpu_ms: f64 = 0;
    var mtp_drafts_total: u32 = 0;
    var mtp_acc: u32 = 0;
    var mtp_stats: MtpProfile = .{};
    var hy_rounds: u32 = 0;
    var hy_acc: u32 = 0;
    var hy_prop: u32 = 0;

    var pos: u32 = @intCast(prompt_ids.len);
    if (model.mtp != null) {
        if (n_gen > 0) {
            try gen_ids.append(gpa, next_tok);
            const p0 = try tokenizer.decodeToken(gpa, next_tok, true);
            defer gpa.free(p0);
            try out.print("{s}", .{p0});
            try out.flush();
        }
        var cur_tok = next_tok;
        var prev_acc: [4]u32 = undefined;
        var prev_acc_len: usize = 0;
        var hist: std.ArrayList(u32) = .empty;
        defer hist.deinit(gpa);
        try hist.appendSlice(gpa, prompt_ids);
        while (gen_ids.items.len < n_gen and cur_tok != gguf.eos_token_id and pos < max_ctx) {
            const rem_gen: u32 = @intCast(n_gen - gen_ids.items.len);
            const rem_ctx: u32 = max_ctx - pos;
            const d_cnt: u32 = @min(mtp_drafts, @min(rem_gen - 1, rem_ctx - 1));
            if (d_cnt == 0) {
                const r = try model.stepToken(cur_tok, pos, true);
                sum_gpu_ms += r.gpu_ms;
                pos += 1;
                cur_tok = r.next_token;
                try gen_ids.append(gpa, cur_tok);
                const piece = try tokenizer.decodeToken(gpa, cur_tok, true);
                defer gpa.free(piece);
                try out.print("{s}", .{piece});
                try out.flush();
                break;
            }
            var lk: ?[]const u32 = null;
            var depth_now = d_cnt;
            if (hybrid_depth > 0) {
                hist.items.len = prompt_ids.len;
                try hist.appendSlice(gpa, gen_ids.items);
                const l = lookupDraft(hist.items, d_cnt);
                if (l.len >= d_cnt) {
                    lk = l;
                } else depth_now = @min(d_cnt, hybrid_depth);
            }
            const round = try runMtpRound(&model, cur_tok, pos, prev_acc[0..prev_acc_len], depth_now, if (mtp_profile) &mtp_stats else null, lk);
            sum_gpu_ms += round.gpu_ms;
            mtp_drafts_total += depth_now;
            mtp_acc += round.matched;
            if (lk != null) {
                hy_rounds += 1;
                hy_acc += round.matched;
                hy_prop += depth_now;
            }
            prev_acc = round.drafts;
            prev_acc_len = round.matched;
            pos += round.matched + 1;

            var hit_eos = false;
            for (0..round.matched) |mi| {
                const dt = round.drafts[mi];
                try gen_ids.append(gpa, dt);
                const piece = try tokenizer.decodeToken(gpa, dt, true);
                defer gpa.free(piece);
                try out.print("{s}", .{piece});
                try out.flush();
                if (dt == gguf.eos_token_id or gen_ids.items.len >= n_gen) {
                    hit_eos = true;
                    break;
                }
            }
            if (hit_eos) break;
            cur_tok = round.next;
            try gen_ids.append(gpa, cur_tok);
            const piece = try tokenizer.decodeToken(gpa, cur_tok, true);
            defer gpa.free(piece);
            try out.print("{s}", .{piece});
            try out.flush();
        }
    } else {
        for (0..n_gen) |gi| {
            try gen_ids.append(gpa, next_tok);
            const piece = try tokenizer.decodeToken(gpa, next_tok, true);
            defer gpa.free(piece);
            try out.print("{s}", .{piece});
            try out.flush();

            if (next_tok == gguf.eos_token_id) break;
            if (gi + 1 < n_gen and pos < max_ctx) {
                const r = try model.stepToken(next_tok, pos, true);
                next_tok = r.next_token;
                sum_gpu_ms += r.gpu_ms;
                pos += 1;
            }
        }
    }
    const decode_ms = @as(f64, @floatFromInt(nowNs() - t_decode0)) / 1e6;
    if (mtp_profile) mtp_stats.print();
    if (hybrid_depth > 0) std.debug.print("[hybrid] lookup rounds {d}, accepted {d}/{d} lookup drafts\n", .{ hy_rounds, hy_acc, hy_prop });

    try out.print("\n", .{});
    try out.flush();

    if (print_ids) {
        std.debug.print("PROMPT_IDS:", .{});
        for (prompt_ids, 0..) |id, idx| {
            std.debug.print("{s}{d}", .{ if (idx == 0) "" else ",", id });
        }
        std.debug.print("\nGEN_IDS:", .{});
        for (gen_ids.items, 0..) |id, idx| {
            std.debug.print("{s}{d}", .{ if (idx == 0) "" else ",", id });
        }
        std.debug.print("\n", .{});
    }

    const n_dec_steps = if (gen_ids.items.len > 1) gen_ids.items.len - 1 else 1;
    if (model.mtp != null) {
        const acc_pct = if (mtp_drafts_total > 0) @as(f64, @floatFromInt(mtp_acc)) * 100.0 / @as(f64, @floatFromInt(mtp_drafts_total)) else 0.0;
        std.debug.print(
            "[perf] prefill {d} toks (computed) in {d:.1} ms ({d:.2} tok/s) | decode {d} toks in {d:.1} ms ({d:.2} tok/s wall, {d:.2} ms/tok GPU) | mtp acc {d}/{d} ({d:.1}%)\n",
            .{
                prompt_ids.len - start_n,
                prefill_ms,
                @as(f64, @floatFromInt(prompt_ids.len - start_n)) * 1000.0 / prefill_ms,
                gen_ids.items.len,
                decode_ms,
                @as(f64, @floatFromInt(n_dec_steps)) * 1000.0 / decode_ms,
                sum_gpu_ms / @as(f64, @floatFromInt(n_dec_steps)),
                mtp_acc,
                mtp_drafts_total,
                acc_pct,
            },
        );
    } else {
        std.debug.print(
            "[perf] prefill {d} toks (computed) in {d:.1} ms ({d:.2} tok/s) | decode {d} toks in {d:.1} ms ({d:.2} tok/s wall, {d:.2} ms/tok GPU)\n",
            .{
                prompt_ids.len - start_n,
                prefill_ms,
                @as(f64, @floatFromInt(prompt_ids.len - start_n)) * 1000.0 / prefill_ms,
                gen_ids.items.len,
                decode_ms,
                @as(f64, @floatFromInt(n_dec_steps)) * 1000.0 / decode_ms,
                sum_gpu_ms / @as(f64, @floatFromInt(n_dec_steps)),
            },
        );
    }
}
