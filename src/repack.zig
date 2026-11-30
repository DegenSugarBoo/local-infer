const std = @import("std");
const gguf_mod = @import("gguf.zig");

const Io = std.Io;
const GgufFile = gguf_mod.GgufFile;

pub const ZBONSAI_MAGIC = "ZBNS";
pub const ZBONSAI_VER: u32 = 2; // PQ2_0_vt8 (2.125 bpw, coalesced uint4x2 per 8-row tile)

pub const RepackEntry = extern struct {
    name_hash: u64,
    qs_offset: u64,
    sc_offset: u64,
    qs_bytes: u64,
    sc_bytes: u64,
    k: u32,
    n: u32,
};

pub fn hashName(name: []const u8) u64 {
    return std.hash.Wyhash.hash(0x9e3779b97f4a7c15, name);
}

/// Repack one Q2_0 matrix [N rows x K cols] into PQ2_0-vtile8:
/// - `qs` layout: [(N/8) tiles][K/128 blocks][8 lanes it][8 rows] of u32 (i.e. 2 uint4 per (tile, ib, it))
///   Within each u32 word (16 weights for lane `it`, block `ib`, row `r`):
///     pair p=0..7: weight 2p in bits (2p..2p+1), weight 2p+1 in bits (16+2p..16+2p+1)
/// - `sc` layout: [(N/8) tiles][K/128 blocks][8 rows] of u16 (FP16)
/// Strictly asserts 100% ternary invariant (`code in {0,1,2}` and `d0 == d1` for every g128 pair)
/// and verifies lossless bit-exact round-trip on every single weight!
pub fn repackMatrixPq2Vt8(src_q2: []const u8, k: u32, n: u32, dst_qs: []u32, dst_sc: []u16) !void {
    if (k % 128 != 0 or n % 8 != 0) return error.InvalidShapeForVt8;
    const nb64: usize = k / 64;
    const nb128: usize = k / 128;
    const row_bytes_q2 = nb64 * 18;
    const n_tiles8: usize = n / 8;
    if (dst_qs.len != n_tiles8 * nb128 * 8 * 8) return error.InvalidDstSize;
    if (dst_sc.len != n_tiles8 * nb128 * 8) return error.InvalidDstSize;

    var r: usize = 0;
    while (r < n) : (r += 1) {
        const tile = r / 8;
        const rr = r % 8;
        const row_ptr = src_q2[r * row_bytes_q2 ..][0..row_bytes_q2];

        var ib: usize = 0;
        while (ib < nb128) : (ib += 1) {
            const b0 = row_ptr[(2 * ib + 0) * 18 ..][0..18];
            const b1 = row_ptr[(2 * ib + 1) * 18 ..][0..18];
            const d0: u16 = std.mem.bytesToValue(u16, b0[0..2]);
            const d1: u16 = std.mem.bytesToValue(u16, b1[0..2]);
            if (d0 != d1) return error.ScaleMismatchBetween64Blocks;

            var codes: [128]u8 = undefined;
            for (0..64) |j| {
                const c0: u8 = (b0[2 + (j >> 2)] >> @as(u3, @intCast((j & 3) * 2))) & 3;
                const c1: u8 = (b1[2 + (j >> 2)] >> @as(u3, @intCast((j & 3) * 2))) & 3;
                if (c0 == 3 or c1 == 3) return error.NonTernaryCodeFound;
                codes[j] = c0;
                codes[64 + j] = c1;
            }

            dst_sc[(tile * nb128 + ib) * 8 + rr] = d0;
            for (0..8) |it| {
                var w: u32 = 0;
                for (0..8) |p| {
                    const c_lo: u32 = codes[it * 16 + 2 * p + 0];
                    const c_hi: u32 = codes[it * 16 + 2 * p + 1];
                    w |= (c_lo << @as(u5, @intCast(2 * p))) | (c_hi << @as(u5, @intCast(16 + 2 * p)));
                }
                dst_qs[((tile * nb128 + ib) * 8 + it) * 8 + rr] = w;
                // Bit-exact round-trip check
                for (0..8) |p| {
                    const dec_lo: u8 = @intCast((w >> @as(u5, @intCast(2 * p))) & 3);
                    const dec_hi: u8 = @intCast((w >> @as(u5, @intCast(16 + 2 * p))) & 3);
                    if (dec_lo != codes[it * 16 + 2 * p + 0] or dec_hi != codes[it * 16 + 2 * p + 1]) {
                        return error.RoundTripMismatch;
                    }
                }
            }
        }
    }
}

pub fn buildPq2Vt8Cache(alloc: std.mem.Allocator, io: Io, gguf: *const GgufFile, out_path: []const u8) !void {
    var count: usize = 0;
    for (gguf.tensor_list) |t| {
        if (t.dtype == .q2_0 and !std.mem.eql(u8, t.name, "token_embd.weight")) count += 1;
    }

    var entries = try alloc.alloc(RepackEntry, count);
    defer alloc.free(entries);

    const header_bytes = 16 + count * @sizeOf(RepackEntry);
    var cur_off: u64 = std.mem.alignForward(u64, header_bytes, 16384);

    var ei: usize = 0;
    for (gguf.tensor_list) |t| {
        if (t.dtype == .q2_0 and !std.mem.eql(u8, t.name, "token_embd.weight")) {
            const k: u32 = @intCast(t.dims[0]);
            const n: u32 = @intCast(t.dims[1]);
            const n_tiles8: u64 = n / 8;
            const nb128: u64 = k / 128;
            const qs_b: u64 = n_tiles8 * nb128 * 8 * 8 * 4;
            const sc_b: u64 = n_tiles8 * nb128 * 8 * 2;
            const qs_off = cur_off;
            const sc_off = std.mem.alignForward(u64, qs_off + qs_b, 32);
            cur_off = std.mem.alignForward(u64, sc_off + sc_b, 32);
            entries[ei] = .{
                .name_hash = hashName(t.name),
                .qs_offset = qs_off,
                .sc_offset = sc_off,
                .qs_bytes = qs_b,
                .sc_bytes = sc_b,
                .k = k,
                .n = n,
            };
            ei += 1;
        }
    }
    const total_size: usize = @intCast(std.mem.alignForward(u64, cur_off, 16384));

    const tmp_path = try std.fmt.allocPrint(alloc, "{s}.tmp", .{out_path});
    defer alloc.free(tmp_path);

    const out_file = try Io.Dir.cwd().createFile(io, tmp_path, .{});
    defer out_file.close(io);

    var hdr: [16]u8 = undefined;
    @memcpy(hdr[0..4], ZBONSAI_MAGIC);
    std.mem.writeInt(u32, hdr[4..8], ZBONSAI_VER, .little);
    std.mem.writeInt(u64, hdr[8..16], count, .little);
    try writeAll(out_file.handle, &hdr);
    try writeAll(out_file.handle, std.mem.sliceAsBytes(entries));

    var scratch_qs: std.ArrayList(u32) = .empty;
    defer scratch_qs.deinit(alloc);
    var scratch_sc: std.ArrayList(u16) = .empty;
    defer scratch_sc.deinit(alloc);

    var zeros_buf: [16384]u8 = @splat(0);
    var file_pos: u64 = header_bytes;
    const pad_to = struct {
        fn f(fd: std.posix.fd_t, cur: *u64, target: u64, zb: []const u8) !void {
            while (cur.* < target) {
                const chunk: usize = @intCast(@min(target - cur.*, zb.len));
                try writeAll(fd, zb[0..chunk]);
                cur.* += chunk;
            }
        }
    }.f;

    ei = 0;
    for (gguf.tensor_list) |t| {
        if (t.dtype == .q2_0 and !std.mem.eql(u8, t.name, "token_embd.weight")) {
            const e = entries[ei];
            try pad_to(out_file.handle, &file_pos, e.qs_offset, &zeros_buf);

            try scratch_qs.resize(alloc, @intCast(e.qs_bytes / 4));
            try scratch_sc.resize(alloc, @intCast(e.sc_bytes / 2));
            try repackMatrixPq2Vt8(gguf.tensorBytes(t), e.k, e.n, scratch_qs.items, scratch_sc.items);

            const qs_raw = std.mem.sliceAsBytes(scratch_qs.items);
            try writeAll(out_file.handle, qs_raw);
            file_pos += qs_raw.len;

            try pad_to(out_file.handle, &file_pos, e.sc_offset, &zeros_buf);
            const sc_raw = std.mem.sliceAsBytes(scratch_sc.items);
            try writeAll(out_file.handle, sc_raw);
            file_pos += sc_raw.len;

            ei += 1;
        }
    }
    try pad_to(out_file.handle, &file_pos, total_size, &zeros_buf);
    try Io.Dir.cwd().rename(tmp_path, Io.Dir.cwd(), out_path, io);
}

pub const RepackCache = struct {
    alloc: std.mem.Allocator,
    mapped: []align(std.heap.page_size_min) const u8,
    file_size: usize,
    entries: std.AutoHashMapUnmanaged(u64, RepackEntry),

    pub fn open(alloc: std.mem.Allocator, io: Io, path: []const u8) !RepackCache {
        const file = try Io.Dir.cwd().openFile(io, path, .{});
        defer file.close(io);
        const st = try file.stat(io);
        const fsz: usize = @intCast(st.size);
        const mapped = try std.posix.mmap(null, fsz, .{ .READ = true }, .{ .TYPE = .SHARED }, file.handle, 0);
        errdefer std.posix.munmap(mapped);

        if (fsz < 16 or !std.mem.eql(u8, mapped[0..4], ZBONSAI_MAGIC)) return error.InvalidCacheMagic;
        const ver = std.mem.bytesToValue(u32, mapped[4..8]);
        if (ver != ZBONSAI_VER) return error.InvalidCacheVersion;
        const count: usize = @intCast(std.mem.bytesToValue(u64, mapped[8..16]));
        const table_end = 16 + count * @sizeOf(RepackEntry);
        if (table_end > fsz) return error.CorruptCache;

        var map: std.AutoHashMapUnmanaged(u64, RepackEntry) = .empty;
        try map.ensureTotalCapacity(alloc, @intCast(count));
        const raw_entries = std.mem.bytesAsSlice(RepackEntry, @as([]align(8) const u8, @alignCast(mapped[16..table_end])));
        for (raw_entries) |e| {
            map.putAssumeCapacity(e.name_hash, e);
        }

        return .{
            .alloc = alloc,
            .mapped = mapped,
            .file_size = fsz,
            .entries = map,
        };
    }

    pub fn deinit(self: *RepackCache) void {
        self.entries.deinit(self.alloc);
        std.posix.munmap(self.mapped);
    }

    pub fn get(self: *const RepackCache, name: []const u8) ?RepackEntry {
        return self.entries.get(hashName(name));
    }

    pub fn mmapPtrMut(self: *const RepackCache) *anyopaque {
        return @ptrFromInt(@intFromPtr(self.mapped.ptr));
    }
};

fn writeAll(fd: std.posix.fd_t, bytes: []const u8) !void {
    var off: usize = 0;
    while (off < bytes.len) {
        const rc = std.c.write(fd, bytes.ptr + off, bytes.len - off);
        if (rc <= 0) return error.WriteFailed;
        off += @intCast(rc);
    }
}
