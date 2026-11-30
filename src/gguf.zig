const std = @import("std");

pub const GgmlType = enum(u32) {
    f32 = 0,
    f16 = 1,
    q4_0 = 2,
    q4_1 = 3,
    q5_0 = 6,
    q5_1 = 7,
    q8_0 = 8,
    q8_1 = 9,
    q2_k = 10,
    q3_k = 11,
    q4_k = 12,
    q5_k = 13,
    q6_k = 14,
    q8_k = 15,
    bf16 = 30,
    q1_0 = 24,
    q2_0 = 42,
    pq2_0 = 43,
    ptq1_0 = 44,
    _,

    pub fn byteSize(self: GgmlType, n_elem: u64) u64 {
        return switch (self) {
            .f32 => n_elem * 4,
            .f16, .bf16 => n_elem * 2,
            .q8_0 => (n_elem / 32) * 34,
            .q2_0 => (n_elem / 64) * 18,
            .pq2_0 => (n_elem / 128) * 34,
            .ptq1_0 => (n_elem / 128) * 28,
            else => @panic("unsupported ggml dtype in byteSize"),
        };
    }
};

pub const TensorInfo = struct {
    name: []const u8,
    n_dims: u32,
    dims: [4]u64, // dims[0] is innermost contiguous dim (e.g. K)
    dtype: GgmlType,
    offset: u64, // relative to data_offset
    n_elem: u64,
    n_bytes: u64,
};

pub const ModelHparams = struct {
    n_layers: u32 = 64,
    n_embd: u32 = 5120,
    n_ff: u32 = 17408,
    n_vocab: u32 = 248320,
    n_head: u32 = 24,
    n_head_kv: u32 = 4,
    head_dim: u32 = 256,
    full_attn_interval: u32 = 4,
    rms_eps: f32 = 1e-6,
    rope_dim_count: u32 = 64,
    rope_freq_base: f32 = 10_000_000.0,
    rope_sections: [4]u32 = .{ 11, 11, 10, 0 },
    ssm_d_conv: u32 = 4,
    ssm_d_state: u32 = 128,
    ssm_n_group: u32 = 16,
    ssm_dt_rank: u32 = 48,
    ssm_d_inner: u32 = 6144,
    hadamard_block_size: u32 = 1024,
    gdn_v_grouped: bool = true,
};

pub const GgufFile = struct {
    alloc: std.mem.Allocator,
    mapped: []align(std.heap.page_size_min) const u8,
    file_size: usize,
    data_offset: u64,
    alignment: u64,
    hparams: ModelHparams,

    // Tokenizer data (slices zero-copy into mapped file!)
    tokens: [][]const u8,
    token_types: []i32,
    merges: [][]const u8,
    eos_token_id: u32,
    bos_token_id: u32,
    pad_token_id: u32,

    // Hadamard explicit sign vectors converted to f32
    sign_5120: []f32,
    sign_6144: []f32,
    sign_17408: []f32,
    hadamard_names: std.StringHashMapUnmanaged(void),

    // Tensor index
    tensor_list: []TensorInfo,
    tensors: std.StringHashMapUnmanaged(TensorInfo),

    pub fn open(alloc: std.mem.Allocator, io: std.Io, path: []const u8) !GgufFile {
        const file = try std.Io.Dir.cwd().openFile(io, path, .{});
        defer file.close(io);
        const st = try file.stat(io);
        const fsz: usize = @intCast(st.size);
        const mapped = try std.posix.mmap(
            null,
            fsz,
            .{ .READ = true },
            .{ .TYPE = .SHARED },
            file.handle,
            0,
        );
        errdefer std.posix.munmap(mapped);

        var cur = Cursor{ .buf = mapped, .pos = 0 };
        const magic = try cur.bytes(4);
        if (!std.mem.eql(u8, magic, "GGUF")) return error.InvalidGgufMagic;
        const version = try cur.int(u32);
        if (version != 3) return error.UnsupportedGgufVersion;
        const n_tensors = try cur.int(u64);
        const n_kv = try cur.int(u64);

        var hp = ModelHparams{};
        var alignment: u64 = 32;
        var tokens: [][]const u8 = &.{};
        var token_types: []i32 = &.{};
        var merges: [][]const u8 = &.{};
        var eos_id: u32 = 248046;
        var bos_id: u32 = 248044;
        var pad_id: u32 = 248044;

        var sign_widths: [8]u32 = .{ 5120, 6144, 17408, 0, 0, 0, 0, 0 };
        var n_sign_widths: usize = 3;
        var sign_vals_raw: []i32 = &.{};
        defer if (sign_vals_raw.len > 0) alloc.free(sign_vals_raw);
        var had_names: std.StringHashMapUnmanaged(void) = .empty;
        errdefer had_names.deinit(alloc);

        for (0..@intCast(n_kv)) |_| {
            const key = try cur.str();
            const vtype = try cur.int(u32);

            if (std.mem.eql(u8, key, "general.alignment")) {
                alignment = try cur.valIntAs(u64, vtype);
            } else if (std.mem.eql(u8, key, "qwen35.block_count")) {
                hp.n_layers = try cur.valIntAs(u32, vtype);
            } else if (std.mem.eql(u8, key, "qwen35.embedding_length")) {
                hp.n_embd = try cur.valIntAs(u32, vtype);
            } else if (std.mem.eql(u8, key, "qwen35.feed_forward_length")) {
                hp.n_ff = try cur.valIntAs(u32, vtype);
            } else if (std.mem.eql(u8, key, "qwen35.attention.head_count")) {
                hp.n_head = try cur.valIntAs(u32, vtype);
            } else if (std.mem.eql(u8, key, "qwen35.attention.head_count_kv")) {
                hp.n_head_kv = try cur.valIntAs(u32, vtype);
            } else if (std.mem.eql(u8, key, "qwen35.attention.key_length")) {
                hp.head_dim = try cur.valIntAs(u32, vtype);
            } else if (std.mem.eql(u8, key, "qwen35.full_attention_interval")) {
                hp.full_attn_interval = try cur.valIntAs(u32, vtype);
            } else if (std.mem.eql(u8, key, "qwen35.attention.layer_norm_rms_epsilon")) {
                hp.rms_eps = try cur.int(f32);
            } else if (std.mem.eql(u8, key, "qwen35.rope.dimension_count")) {
                hp.rope_dim_count = try cur.valIntAs(u32, vtype);
            } else if (std.mem.eql(u8, key, "qwen35.rope.freq_base")) {
                hp.rope_freq_base = try cur.int(f32);
            } else if (std.mem.eql(u8, key, "qwen35.rope.dimension_sections")) {
                const et = try cur.int(u32);
                const cnt = try cur.int(u64);
                for (0..@intCast(cnt)) |si| {
                    const v = try cur.valIntAs(u32, et);
                    if (si < 4) hp.rope_sections[si] = v;
                }
            } else if (std.mem.eql(u8, key, "qwen35.ssm.conv_kernel")) {
                hp.ssm_d_conv = try cur.valIntAs(u32, vtype);
            } else if (std.mem.eql(u8, key, "qwen35.ssm.state_size")) {
                hp.ssm_d_state = try cur.valIntAs(u32, vtype);
            } else if (std.mem.eql(u8, key, "qwen35.ssm.group_count")) {
                hp.ssm_n_group = try cur.valIntAs(u32, vtype);
            } else if (std.mem.eql(u8, key, "qwen35.ssm.time_step_rank")) {
                hp.ssm_dt_rank = try cur.valIntAs(u32, vtype);
            } else if (std.mem.eql(u8, key, "qwen35.ssm.inner_size")) {
                hp.ssm_d_inner = try cur.valIntAs(u32, vtype);
            } else if (std.mem.eql(u8, key, "prism.hadamard.block_size")) {
                hp.hadamard_block_size = try cur.valIntAs(u32, vtype);
            } else if (std.mem.eql(u8, key, "prism.hadamard.gdn_v_grouped")) {
                hp.gdn_v_grouped = (try cur.int(u8)) != 0;
            } else if (std.mem.eql(u8, key, "prism.hadamard.sign_widths")) {
                const et = try cur.int(u32);
                const cnt = try cur.int(u64);
                n_sign_widths = @min(@as(usize, @intCast(cnt)), sign_widths.len);
                for (0..@intCast(cnt)) |si| {
                    const v = try cur.valIntAs(u32, et);
                    if (si < sign_widths.len) sign_widths[si] = v;
                }
            } else if (std.mem.eql(u8, key, "prism.hadamard.sign_values")) {
                const et = try cur.int(u32);
                const cnt = try cur.int(u64);
                sign_vals_raw = try alloc.alloc(i32, @intCast(cnt));
                for (0..@intCast(cnt)) |si| {
                    sign_vals_raw[si] = try cur.valIntAs(i32, et);
                }
            } else if (std.mem.eql(u8, key, "prism.hadamard.weight_names")) {
                const et = try cur.int(u32);
                if (et != 8) return error.InvalidGgufType;
                const cnt = try cur.int(u64);
                try had_names.ensureTotalCapacity(alloc, @intCast(cnt));
                for (0..@intCast(cnt)) |_| {
                    had_names.putAssumeCapacity(try cur.str(), {});
                }
            } else if (std.mem.eql(u8, key, "tokenizer.ggml.tokens")) {
                const et = try cur.int(u32);
                if (et != 8) return error.InvalidGgufType;
                const cnt = try cur.int(u64);
                hp.n_vocab = @intCast(cnt);
                tokens = try alloc.alloc([]const u8, @intCast(cnt));
                for (0..@intCast(cnt)) |ti| {
                    tokens[ti] = try cur.str();
                }
            } else if (std.mem.eql(u8, key, "tokenizer.ggml.token_type")) {
                const et = try cur.int(u32);
                const cnt = try cur.int(u64);
                token_types = try alloc.alloc(i32, @intCast(cnt));
                for (0..@intCast(cnt)) |ti| {
                    token_types[ti] = try cur.valIntAs(i32, et);
                }
            } else if (std.mem.eql(u8, key, "tokenizer.ggml.merges")) {
                const et = try cur.int(u32);
                if (et != 8) return error.InvalidGgufType;
                const cnt = try cur.int(u64);
                merges = try alloc.alloc([]const u8, @intCast(cnt));
                for (0..@intCast(cnt)) |mi| {
                    merges[mi] = try cur.str();
                }
            } else if (std.mem.eql(u8, key, "tokenizer.ggml.eos_token_id")) {
                eos_id = try cur.valIntAs(u32, vtype);
            } else if (std.mem.eql(u8, key, "tokenizer.ggml.bos_token_id")) {
                bos_id = try cur.valIntAs(u32, vtype);
            } else if (std.mem.eql(u8, key, "tokenizer.ggml.padding_token_id")) {
                pad_id = try cur.valIntAs(u32, vtype);
            } else {
                try cur.skipVal(vtype);
            }
        }

        // Convert sign slices. sign_values holds one segment per distinct input width (sign_widths, in
        // order); each needed width (n_embd, ssm_d_inner, n_ff) takes the segment of the same width
        // (Bonsai 2.5 27B: 5120/6144/17408; Bonsai 2 9B: 4096 shared by n_embd and d_inner, 12288).
        const s5120 = try alloc.alloc(f32, hp.n_embd);
        const s6144 = try alloc.alloc(f32, hp.ssm_d_inner);
        const s17408 = try alloc.alloc(f32, hp.n_ff);
        const outs = [3][]f32{ s5120, s6144, s17408 };
        for (outs) |o| {
            var off_s: usize = 0;
            var found = false;
            for (sign_widths[0..n_sign_widths]) |w| {
                if (w == o.len and off_s + w <= sign_vals_raw.len) {
                    for (0..o.len) |i| o[i] = @floatFromInt(sign_vals_raw[off_s + i]);
                    found = true;
                    break;
                }
                off_s += w;
            }
            if (!found) {
                if (sign_vals_raw.len > 0) std.debug.print("[gguf] WARNING: no Hadamard sign segment of width {d}; using +1\n", .{o.len});
                @memset(o, 1.0);
            }
        }

        const tensor_list = try alloc.alloc(TensorInfo, @intCast(n_tensors));
        var tensors: std.StringHashMapUnmanaged(TensorInfo) = .empty;
        try tensors.ensureTotalCapacity(alloc, @intCast(n_tensors));

        for (0..@intCast(n_tensors)) |i| {
            const tname = try cur.str();
            const nd = try cur.int(u32);
            var dims: [4]u64 = .{ 1, 1, 1, 1 };
            var n_elem: u64 = 1;
            for (0..nd) |di| {
                const d = try cur.int(u64);
                if (di < 4) dims[di] = d;
                n_elem *= d;
            }
            const dt: GgmlType = @fromBackingInt(@intCast(try cur.int(u32)));
            const off = try cur.int(u64);
            const info = TensorInfo{
                .name = tname,
                .n_dims = nd,
                .dims = dims,
                .dtype = dt,
                .offset = off,
                .n_elem = n_elem,
                .n_bytes = dt.byteSize(n_elem),
            };
            tensor_list[i] = info;
            tensors.putAssumeCapacity(tname, info);
        }

        const data_offset = std.mem.alignForward(u64, cur.pos, alignment);

        return .{
            .alloc = alloc,
            .mapped = mapped,
            .file_size = fsz,
            .data_offset = data_offset,
            .alignment = alignment,
            .hparams = hp,
            .tokens = tokens,
            .token_types = token_types,
            .merges = merges,
            .eos_token_id = eos_id,
            .bos_token_id = bos_id,
            .pad_token_id = pad_id,
            .sign_5120 = s5120,
            .sign_6144 = s6144,
            .sign_17408 = s17408,
            .hadamard_names = had_names,
            .tensor_list = tensor_list,
            .tensors = tensors,
        };
    }

    pub fn deinit(self: *GgufFile) void {
        self.tensors.deinit(self.alloc);
        self.alloc.free(self.tensor_list);
        self.hadamard_names.deinit(self.alloc);
        self.alloc.free(self.sign_5120);
        self.alloc.free(self.sign_6144);
        self.alloc.free(self.sign_17408);
        if (self.tokens.len > 0) self.alloc.free(self.tokens);
        if (self.token_types.len > 0) self.alloc.free(self.token_types);
        if (self.merges.len > 0) self.alloc.free(self.merges);
        std.posix.munmap(self.mapped);
    }

    pub fn getTensor(self: *const GgufFile, name: []const u8) !TensorInfo {
        return self.tensors.get(name) orelse {
            std.debug.print("Missing tensor: {s}\n", .{name});
            return error.TensorNotFound;
        };
    }

    pub fn layerTensor(self: *const GgufFile, buf: *[96]u8, layer: u32, suffix: []const u8) !TensorInfo {
        const name = std.fmt.bufPrint(buf, "blk.{d}.{s}", .{ layer, suffix }) catch unreachable;
        return self.getTensor(name);
    }

    pub fn tensorOffsetInFile(self: *const GgufFile, info: TensorInfo) u64 {
        return self.data_offset + info.offset;
    }

    pub fn tensorBytes(self: *const GgufFile, info: TensorInfo) []const u8 {
        const start: usize = @intCast(self.data_offset + info.offset);
        return self.mapped[start..][0..@intCast(info.n_bytes)];
    }

    pub fn mmapPtrMut(self: *const GgufFile) *anyopaque {
        return @ptrFromInt(@intFromPtr(self.mapped.ptr));
    }
};

const Cursor = struct {
    buf: []const u8,
    pos: usize,

    fn bytes(self: *Cursor, n: usize) ![]const u8 {
        if (self.pos + n > self.buf.len) return error.UnexpectedEof;
        const s = self.buf[self.pos..][0..n];
        self.pos += n;
        return s;
    }

    fn int(self: *Cursor, comptime T: type) !T {
        const sz = @sizeOf(T);
        const s = try self.bytes(sz);
        return std.mem.bytesToValue(T, s[0..sz]);
    }

    fn str(self: *Cursor) ![]const u8 {
        const len: usize = @intCast(try self.int(u64));
        return self.bytes(len);
    }

    fn valIntAs(self: *Cursor, comptime T: type, vtype: u32) !T {
        return switch (vtype) {
            0 => @intCast(try self.int(u8)),
            1 => @intCast(try self.int(i8)),
            2 => @intCast(try self.int(u16)),
            3 => @intCast(try self.int(i16)),
            4 => @intCast(try self.int(u32)),
            5 => @intCast(try self.int(i32)),
            10 => @intCast(try self.int(u64)),
            11 => @intCast(try self.int(i64)),
            else => error.InvalidGgufType,
        };
    }

    fn skipVal(self: *Cursor, vtype: u32) !void {
        switch (vtype) {
            0, 1, 7 => _ = try self.bytes(1),
            2, 3 => _ = try self.bytes(2),
            4, 5, 6 => _ = try self.bytes(4),
            10, 11, 12 => _ = try self.bytes(8),
            8 => _ = try self.str(),
            9 => {
                const et = try self.int(u32);
                const cnt = try self.int(u64);
                for (0..@intCast(cnt)) |_| try self.skipVal(et);
            },
            else => return error.InvalidGgufType,
        }
    }
};
