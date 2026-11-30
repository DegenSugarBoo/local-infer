//! Persistent prompt-state snapshots: tokens + attention KV [0,n) + GDN conv/ssm state at n + MTP KV/hidden.
const std = @import("std");
const metal_mod = @import("metal.zig");
const model_mod = @import("model.zig");
const MetalBuffer = metal_mod.MetalBuffer;
const BonsaiModel = model_mod.BonsaiModel;

extern "c" fn open(path: [*:0]const u8, oflag: c_int, ...) c_int;
extern "c" fn close(fd: c_int) c_int;
extern "c" fn read(fd: c_int, buf: [*]u8, n: usize) isize;
extern "c" fn write(fd: c_int, buf: [*]const u8, n: usize) isize;
extern "c" fn rename(a: [*:0]const u8, b: [*:0]const u8) c_int;
extern "c" fn unlink(a: [*:0]const u8) c_int;
extern "c" fn mkdir(a: [*:0]const u8, mode: u16) c_int;
const Dirent = extern struct { ino: u64, seekoff: u64, reclen: u16, namlen: u16, typ: u8, name: [1024]u8 };
extern "c" fn opendir(p: [*:0]const u8) ?*anyopaque;
extern "c" fn readdir(d: *anyopaque) ?*Dirent;
extern "c" fn closedir(d: *anyopaque) c_int;

const MAGIC: u64 = 0x31504E534C494C; // "LILSNP1"
const Header = extern struct { magic: u64, identity: u64, n: u32, has_mtp: u32 };

fn readAll(fd: c_int, dst: []u8) !void {
    var t: usize = 0;
    while (t < dst.len) {
        const r = read(fd, dst.ptr + t, dst.len - t);
        if (r <= 0) return error.ShortRead;
        t += @intCast(r);
    }
}
fn writeAll(fd: c_int, src: []const u8) !void {
    var t: usize = 0;
    while (t < src.len) {
        const r = write(fd, src.ptr + t, src.len - t);
        if (r <= 0) return error.ShortWrite;
        t += @intCast(r);
    }
}

pub fn identity(model: *const BonsaiModel, model_path: []const u8, model_size: u64) u64 {
    var h = std.hash.Wyhash.init(0x5eed);
    h.update(model_path);
    h.update(std.mem.asBytes(&model_size));
    const hp = model.hparams;
    h.update(std.mem.asBytes(&hp.n_layers));
    h.update(std.mem.asBytes(&hp.n_head_kv));
    h.update(std.mem.asBytes(&hp.head_dim));
    h.update(std.mem.asBytes(&hp.ssm_dt_rank));
    h.update(std.mem.asBytes(&hp.ssm_d_state));
    const nl: u32 = @intCast(model.layers.len); // active layers (slice mode differs from full)
    h.update(std.mem.asBytes(&nl));
    const mt: u8 = if (model.mtp != null) 1 else 0;
    h.update(std.mem.asBytes(&mt));
    h.update("kv-f16-v2");
    return h.final();
}

const Io = struct {
    model: *BonsaiModel,
    staging: *MetalBuffer,
    fd: c_int,
    n: u32,
    kv_bytes: usize,

    fn kvOut(self: *Io, buf: *MetalBuffer) !void {
        if (!metal_mod.metal_blit_copy(self.model.dev.ctx, buf, 0, self.staging, 0, self.kv_bytes)) return error.BlitFailed;
        try writeAll(self.fd, @as([*]const u8, @ptrCast(metal_mod.metal_buffer_contents(self.staging).?))[0..self.kv_bytes]);
    }
    fn kvIn(self: *Io, buf: *MetalBuffer) !void {
        try readAll(self.fd, @as([*]u8, @ptrCast(metal_mod.metal_buffer_contents(self.staging).?))[0..self.kv_bytes]);
        if (!metal_mod.metal_blit_copy(self.model.dev.ctx, self.staging, 0, buf, 0, self.kv_bytes)) return error.BlitFailed;
    }
    fn sharedOut(self: *Io, buf: *MetalBuffer, len: usize) !void {
        try writeAll(self.fd, @as([*]const u8, @ptrCast(metal_mod.metal_buffer_contents(buf).?))[0..len]);
    }
    fn sharedIn(self: *Io, buf: *MetalBuffer, len: usize) !void {
        try readAll(self.fd, @as([*]u8, @ptrCast(metal_mod.metal_buffer_contents(buf).?))[0..len]);
    }
};

fn pathZ(buf: []u8, comptime fmt: []const u8, args: anytype) ![:0]u8 {
    return std.fmt.bufPrintSentinel(buf, fmt, args, 0);
}

pub fn save(model: *BonsaiModel, dir: []const u8, ident: u64, tokens: []const u32) !u64 {
    const n: u32 = @intCast(tokens.len);
    var pb: [1024]u8 = undefined;
    _ = mkdir(try pathZ(&pb, "{s}", .{dir}), 0o755);
    const hash = std.hash.Wyhash.hash(ident, std.mem.sliceAsBytes(tokens));
    var fb: [1100]u8 = undefined;
    const final_path = try pathZ(&fb, "{s}/snap-{x:0>16}-{d}.bin", .{ dir, hash, n });
    var tb: [1120]u8 = undefined;
    const tmp_path = try pathZ(&tb, "{s}.tmp", .{final_path});
    const fd = open(tmp_path.ptr, 0x601, @as(c_int, 0o644));
    if (fd < 0) return error.OpenFailed;
    errdefer {
        _ = close(fd);
        _ = unlink(tmp_path.ptr);
    }
    const hp = model.hparams;
    const kv_bytes = @as(usize, n) * hp.n_head_kv * hp.head_dim * 2;
    const staging = try model.dev.allocShared(kv_bytes);
    defer metal_mod.metal_buffer_destroy(staging);
    var io = Io{ .model = model, .staging = staging, .fd = fd, .n = n, .kv_bytes = kv_bytes };

    const hdr = Header{ .magic = MAGIC, .identity = ident, .n = n, .has_mtp = if (model.mtp != null) 1 else 0 };
    try writeAll(fd, std.mem.asBytes(&hdr));
    try writeAll(fd, std.mem.sliceAsBytes(tokens));
    var total: u64 = @sizeOf(Header) + tokens.len * 4;
    const slot = model.gdn_buf_idx;
    for (model.layers) |layer| switch (layer) {
        .attn => |a| {
            try io.kvOut(a.k_cache);
            try io.kvOut(a.v_cache);
            total += 2 * kv_bytes;
        },
        .gdn => |g| {
            const cs = g.conv_state[slot].?;
            const ss = g.ssm_state[slot].?;
            const cl: usize = @intCast(metal_mod.metal_buffer_length(cs));
            const sl: usize = @intCast(metal_mod.metal_buffer_length(ss));
            try io.sharedOut(cs, cl);
            try io.sharedOut(ss, sl);
            total += cl + sl;
        },
    };
    if (model.mtp) |mtp| {
        try io.kvOut(mtp.k_cache);
        try io.kvOut(mtp.v_cache);
        try io.sharedOut(mtp.verify_h, hp.n_embd * 4);
        total += 2 * kv_bytes + hp.n_embd * 4;
    }
    _ = close(fd);
    if (rename(tmp_path.ptr, final_path.ptr) != 0) return error.RenameFailed;
    return total;
}

pub const Found = struct { path: [1100]u8, n: u32 };

/// Find the snapshot with the longest token list that is a strict prefix of `tokens` (n < tokens.len).
pub fn findBest(alloc: std.mem.Allocator, dir: []const u8, ident: u64, tokens: []const u32) ?Found {
    var pb: [1024]u8 = undefined;
    const dz = pathZ(&pb, "{s}", .{dir}) catch return null;
    const d = opendir(dz.ptr) orelse return null;
    defer _ = closedir(d);
    var best: ?Found = null;
    while (readdir(d)) |ent| {
        const name = std.mem.sliceTo(&ent.name, 0);
        if (!std.mem.startsWith(u8, name, "snap-") or !std.mem.endsWith(u8, name, ".bin")) continue;
        var fb: [1100]u8 = @splat(0);
        _ = std.fmt.bufPrintSentinel(&fb, "{s}/{s}", .{ dir, name }, 0) catch continue;
        const fd = open(@ptrCast(&fb), 0);
        if (fd < 0) continue;
        defer _ = close(fd);
        var hdr: Header = undefined;
        readAll(fd, std.mem.asBytes(&hdr)) catch continue;
        if (hdr.magic != MAGIC or hdr.identity != ident or hdr.n == 0 or hdr.n >= tokens.len) continue;
        if (best) |b| if (b.n >= hdr.n) continue;
        const toks = alloc.alloc(u32, hdr.n) catch continue;
        defer alloc.free(toks);
        readAll(fd, std.mem.sliceAsBytes(toks)) catch continue;
        if (!std.mem.eql(u32, toks, tokens[0..hdr.n])) continue;
        best = .{ .path = fb, .n = hdr.n };
    }
    return best;
}

/// Restore snapshot into the (freshly reset) model. Returns n tokens covered.
pub fn load(model: *BonsaiModel, found: Found) !u32 {
    const fd = open(@ptrCast(&found.path), 0);
    if (fd < 0) return error.OpenFailed;
    defer _ = close(fd);
    var hdr: Header = undefined;
    try readAll(fd, std.mem.asBytes(&hdr));
    const n = hdr.n;
    if (n > model.max_ctx) return error.SnapshotExceedsContext;
    // skip tokens
    var skip: [4096]u8 = undefined;
    var rem: usize = @as(usize, n) * 4;
    while (rem > 0) {
        const c = @min(rem, skip.len);
        try readAll(fd, skip[0..c]);
        rem -= c;
    }
    const hp = model.hparams;
    const kv_bytes = @as(usize, n) * hp.n_head_kv * hp.head_dim * 2;
    const staging = try model.dev.allocShared(kv_bytes);
    defer metal_mod.metal_buffer_destroy(staging);
    var io = Io{ .model = model, .staging = staging, .fd = fd, .n = n, .kv_bytes = kv_bytes };
    model.gdn_buf_idx = 0;
    for (model.layers) |layer| switch (layer) {
        .attn => |a| {
            try io.kvIn(a.k_cache);
            try io.kvIn(a.v_cache);
        },
        .gdn => |g| {
            const cs = g.conv_state[0].?;
            const ss = g.ssm_state[0].?;
            try io.sharedIn(cs, @intCast(metal_mod.metal_buffer_length(cs)));
            try io.sharedIn(ss, @intCast(metal_mod.metal_buffer_length(ss)));
        },
    };
    if (model.mtp) |mtp| {
        try io.kvIn(mtp.k_cache);
        try io.kvIn(mtp.v_cache);
        try io.sharedIn(mtp.verify_h, hp.n_embd * 4);
    }
    return n;
}
