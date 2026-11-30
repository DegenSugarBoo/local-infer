const std = @import("std");

pub const SpecialToken = struct {
    text: []const u8,
    id: u32,
};

pub const Tokenizer = struct {
    alloc: std.mem.Allocator,
    tokens: []const []const u8,
    token_types: []const i32,
    token_to_id: std.StringHashMapUnmanaged(u32),
    merges: std.StringHashMapUnmanaged(u32),
    specials: []SpecialToken, // sorted descending by len
    byte_to_gpt2: [256][]const u8,
    gpt2_char_to_byte: std.AutoHashMapUnmanaged(u21, u8),
    eos_id: u32,
    bos_id: u32,
    pad_id: u32,

    pub fn init(
        alloc: std.mem.Allocator,
        tokens: []const []const u8,
        token_types: []const i32,
        merges_list: []const []const u8,
        eos_id: u32,
        bos_id: u32,
        pad_id: u32,
    ) !Tokenizer {
        var tok_map: std.StringHashMapUnmanaged(u32) = .empty;
        try tok_map.ensureTotalCapacity(alloc, @intCast(tokens.len));
        var spec_list: std.ArrayList(SpecialToken) = .empty;
        defer spec_list.deinit(alloc);

        for (tokens, 0..) |t, i| {
            const id: u32 = @intCast(i);
            // If duplicate strings exist (rare), keep lowest ID unless special
            if (!tok_map.contains(t)) {
                tok_map.putAssumeCapacity(t, id);
            }
            if (i < token_types.len and (token_types[i] == 3 or token_types[i] == 4)) {
                try spec_list.append(alloc, .{ .text = t, .id = id });
                try tok_map.put(alloc, t, id);
            }
        }

        // Longest special token first for greedy match
        std.mem.sort(SpecialToken, spec_list.items, {}, struct {
            fn lessThan(_: void, a: SpecialToken, b: SpecialToken) bool {
                return a.text.len > b.text.len;
            }
        }.lessThan);
        const specials = try spec_list.toOwnedSlice(alloc);

        var merge_map: std.StringHashMapUnmanaged(u32) = .empty;
        try merge_map.ensureTotalCapacity(alloc, @intCast(merges_list.len));
        for (merges_list, 0..) |m, rank| {
            merge_map.putAssumeCapacity(m, @intCast(rank));
        }

        // Build GPT-2 bytes_to_unicode bijection
        var b2g: [256][]const u8 = undefined;
        var g2b: std.AutoHashMapUnmanaged(u21, u8) = .empty;
        try g2b.ensureTotalCapacity(alloc, 256);

        var next_extra: u21 = 256;
        for (0..256) |bi| {
            const b: u8 = @intCast(bi);
            const is_direct = (b >= '!' and b <= '~') or (b >= 0xA1 and b <= 0xAC) or (b >= 0xAE);
            const cp: u21 = if (is_direct) @as(u21, b) else blk: {
                const c = next_extra;
                next_extra += 1;
                break :blk c;
            };
            var tmp: [4]u8 = undefined;
            const n = std.unicode.utf8Encode(cp, &tmp) catch unreachable;
            b2g[bi] = try alloc.dupe(u8, tmp[0..n]);
            g2b.putAssumeCapacity(cp, b);
        }

        return .{
            .alloc = alloc,
            .tokens = tokens,
            .token_types = token_types,
            .token_to_id = tok_map,
            .merges = merge_map,
            .specials = specials,
            .byte_to_gpt2 = b2g,
            .gpt2_char_to_byte = g2b,
            .eos_id = eos_id,
            .bos_id = bos_id,
            .pad_id = pad_id,
        };
    }

    pub fn deinit(self: *Tokenizer) void {
        self.token_to_id.deinit(self.alloc);
        self.merges.deinit(self.alloc);
        self.alloc.free(self.specials);
        for (self.byte_to_gpt2) |s| self.alloc.free(s);
        self.gpt2_char_to_byte.deinit(self.alloc);
    }

    pub fn encode(self: *const Tokenizer, alloc: std.mem.Allocator, text: []const u8, parse_special: bool) ![]u32 {
        var out: std.ArrayList(u32) = .empty;
        errdefer out.deinit(alloc);

        var pos: usize = 0;
        var chunk_start: usize = 0;

        while (pos < text.len) {
            if (parse_special and text[pos] == '<') {
                var matched: ?SpecialToken = null;
                for (self.specials) |sp| {
                    if (pos + sp.text.len <= text.len and std.mem.eql(u8, text[pos..][0..sp.text.len], sp.text)) {
                        matched = sp;
                        break;
                    }
                }
                if (matched) |sp| {
                    if (pos > chunk_start) {
                        try self.encodeRegularSegment(alloc, text[chunk_start..pos], &out);
                    }
                    try out.append(alloc, sp.id);
                    pos += sp.text.len;
                    chunk_start = pos;
                    continue;
                }
            }
            pos += 1;
        }
        if (pos > chunk_start) {
            try self.encodeRegularSegment(alloc, text[chunk_start..pos], &out);
        }
        return out.toOwnedSlice(alloc);
    }

    pub fn decodeToken(self: *const Tokenizer, alloc: std.mem.Allocator, id: u32, special: bool) ![]u8 {
        if (id >= self.tokens.len) return alloc.dupe(u8, "");
        if (id < self.token_types.len and (self.token_types[id] == 3 or self.token_types[id] == 4)) {
            if (special) return alloc.dupe(u8, self.tokens[id]);
            return alloc.dupe(u8, "");
        }
        const s = self.tokens[id];
        var out: std.ArrayList(u8) = .empty;
        errdefer out.deinit(alloc);
        var i: usize = 0;
        while (i < s.len) {
            const len = std.unicode.utf8ByteSequenceLength(s[i]) catch {
                try out.append(alloc, s[i]);
                i += 1;
                continue;
            };
            if (i + len > s.len) break;
            const cp = std.unicode.utf8Decode(s[i..][0..len]) catch {
                try out.append(alloc, s[i]);
                i += 1;
                continue;
            };
            if (self.gpt2_char_to_byte.get(cp)) |b| {
                try out.append(alloc, b);
            } else {
                try out.appendSlice(alloc, s[i..][0..len]);
            }
            i += len;
        }
        return out.toOwnedSlice(alloc);
    }

    fn encodeRegularSegment(self: *const Tokenizer, alloc: std.mem.Allocator, seg: []const u8, out: *std.ArrayList(u32)) !void {
        // Pre-tokenize with Qwen2 regex:
        // '(?i:[sdmt]|ll|ve|re)|[^\r\n\p{L}\p{N}]?+\p{L}+|\p{N}| ?[^\s\p{L}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+
        var idx: usize = 0;
        while (idx < seg.len) {
            const next_idx = nextQwen2Piece(seg, idx);
            try self.bpePiece(alloc, seg[idx..next_idx], out);
            idx = next_idx;
        }
    }

    fn bpePiece(self: *const Tokenizer, alloc: std.mem.Allocator, piece: []const u8, out: *std.ArrayList(u32)) !void {
        // Convert raw bytes to GPT-2 unicode pieces
        var gpt2_buf: std.ArrayList(u8) = .empty;
        defer gpt2_buf.deinit(alloc);
        for (piece) |b| {
            try gpt2_buf.appendSlice(alloc, self.byte_to_gpt2[b]);
        }

        // Fast path: whole piece already in vocab
        if (self.token_to_id.get(gpt2_buf.items)) |tid| {
            try out.append(alloc, tid);
            return;
        }

        // Build word slice list pointing into gpt2_buf
        var parts: std.ArrayList([]const u8) = .empty;
        defer parts.deinit(alloc);
        {
            var i: usize = 0;
            while (i < gpt2_buf.items.len) {
                const len = std.unicode.utf8ByteSequenceLength(gpt2_buf.items[i]) catch 1;
                const end = @min(i + len, gpt2_buf.items.len);
                try parts.append(alloc, gpt2_buf.items[i..end]);
                i = end;
            }
        }

        if (parts.items.len <= 1) {
            if (parts.items.len == 1) {
                if (self.token_to_id.get(parts.items[0])) |tid| {
                    try out.append(alloc, tid);
                }
            }
            return;
        }

        var pair_buf: std.ArrayList(u8) = .empty;
        defer pair_buf.deinit(alloc);

        // Iterative lowest-rank adjacent BPE merge
        while (parts.items.len >= 2) {
            var best_rank: u32 = std.math.maxInt(u32);
            var best_idx: ?usize = null;

            for (0..parts.items.len - 1) |i| {
                pair_buf.clearRetainingCapacity();
                try pair_buf.appendSlice(alloc, parts.items[i]);
                try pair_buf.append(alloc, ' ');
                try pair_buf.appendSlice(alloc, parts.items[i + 1]);
                if (self.merges.get(pair_buf.items)) |rank| {
                    if (rank < best_rank) {
                        best_rank = rank;
                        best_idx = i;
                    }
                }
            }

            const bi = best_idx orelse break;
            // Notice all parts are contiguous slices of gpt2_buf.items!
            const merged_start = parts.items[bi].ptr;
            const merged_len = parts.items[bi].len + parts.items[bi + 1].len;
            parts.items[bi] = merged_start[0..merged_len];
            _ = parts.orderedRemove(bi + 1);
        }

        for (parts.items) |p| {
            if (self.token_to_id.get(p)) |tid| {
                try out.append(alloc, tid);
            } else {
                // Byte-level fallback (all 256 byte tokens are in vocab)
                var i: usize = 0;
                while (i < p.len) {
                    const len = std.unicode.utf8ByteSequenceLength(p[i]) catch 1;
                    const end = @min(i + len, p.len);
                    if (self.token_to_id.get(p[i..end])) |tid| {
                        try out.append(alloc, tid);
                    }
                    i = end;
                }
            }
        }
    }
};

fn decodeCp(s: []const u8, pos: usize) struct { cp: u21, next: usize } {
    const len = std.unicode.utf8ByteSequenceLength(s[pos]) catch return .{ .cp = s[pos], .next = pos + 1 };
    if (pos + len > s.len) return .{ .cp = s[pos], .next = pos + 1 };
    const cp = std.unicode.utf8Decode(s[pos..][0..len]) catch return .{ .cp = s[pos], .next = pos + 1 };
    return .{ .cp = cp, .next = pos + len };
}

fn isLetter(cp: u21) bool {
    if (cp < 128) return (cp >= 'A' and cp <= 'Z') or (cp >= 'a' and cp <= 'z');
    // Common Latin-1 / Latin Extended letters (non-punctuation, non-space)
    if (cp >= 0xC0 and cp <= 0x2AF and cp != 0xD7 and cp != 0xF7) return true;
    // General fallback for non-ASCII letters (excluding punctuation/symbol blocks & CJK punctuation)
    if (cp >= 0x370 and cp < 0x2000) return true;
    if (cp >= 0x2C00 and cp <= 0x2FEF) return true;
    if (cp >= 0x3040 and cp <= 0xD7FF) return true;
    if (cp >= 0xF900 and cp <= 0xFFEF) return true;
    if (cp >= 0x10000) return true;
    return false;
}

fn isNumber(cp: u21) bool {
    return (cp >= '0' and cp <= '9');
}

fn isSpace(cp: u21) bool {
    return cp == ' ' or cp == '\t' or cp == '\n' or cp == '\r' or cp == 0x0B or cp == 0x0C or cp == 0xA0;
}

fn lowerAscii(c: u8) u8 {
    return if (c >= 'A' and c <= 'Z') c + 32 else c;
}

fn nextQwen2Piece(s: []const u8, start: usize) usize {
    // 1. '(?i:[sdmt]|ll|ve|re)
    if (s[start] == '\'' and start + 1 < s.len) {
        const c1 = lowerAscii(s[start + 1]);
        if (c1 == 's' or c1 == 'd' or c1 == 'm' or c1 == 't') return start + 2;
        if (start + 2 < s.len) {
            const c2 = lowerAscii(s[start + 2]);
            if ((c1 == 'l' and c2 == 'l') or (c1 == 'v' and c2 == 'e') or (c1 == 'r' and c2 == 'e')) {
                return start + 3;
            }
        }
    }

    const d0 = decodeCp(s, start);

    // 2. [^\r\n\p{L}\p{N}]?+\p{L}+
    if (isLetter(d0.cp)) {
        var cur = d0.next;
        while (cur < s.len) {
            const dc = decodeCp(s, cur);
            if (!isLetter(dc.cp)) break;
            cur = dc.next;
        }
        return cur;
    }
    if (d0.cp != '\r' and d0.cp != '\n' and !isNumber(d0.cp) and d0.next < s.len) {
        const d1 = decodeCp(s, d0.next);
        if (isLetter(d1.cp)) {
            var cur = d1.next;
            while (cur < s.len) {
                const dc = decodeCp(s, cur);
                if (!isLetter(dc.cp)) break;
                cur = dc.next;
            }
            return cur;
        }
    }

    // 3. \p{N} (single digit)
    if (isNumber(d0.cp)) return d0.next;

    // 4.  ?[^\s\p{L}\p{N}]+[\r\n]*
    {
        var scan = start;
        if (s[scan] == ' ' and scan + 1 < s.len) {
            const d_after = decodeCp(s, scan + 1);
            if (!isSpace(d_after.cp) and !isLetter(d_after.cp) and !isNumber(d_after.cp)) {
                scan += 1;
            }
        }
        const ds = decodeCp(s, scan);
        if (!isSpace(ds.cp) and !isLetter(ds.cp) and !isNumber(ds.cp)) {
            var cur = ds.next;
            while (cur < s.len) {
                const dc = decodeCp(s, cur);
                if (isSpace(dc.cp) or isLetter(dc.cp) or isNumber(dc.cp)) break;
                cur = dc.next;
            }
            while (cur < s.len and (s[cur] == '\r' or s[cur] == '\n')) cur += 1;
            return cur;
        }
    }

    // 5. \s*[\r\n]+
    if (isSpace(d0.cp)) {
        var cur = start;
        var last_nl_end: ?usize = null;
        while (cur < s.len) {
            const dc = decodeCp(s, cur);
            if (!isSpace(dc.cp)) break;
            cur = dc.next;
            if (dc.cp == '\r' or dc.cp == '\n') last_nl_end = cur;
        }
        if (last_nl_end) |nl_end| return nl_end;

        // 6. \s+(?!\S)
        // cur is now at first non-space or s.len
        if (cur == s.len) return cur; // all whitespace to EOF
        // Otherwise s[cur..] starts with \S, so backtrack 1 whitespace char (cur - 1 if > start+1 else wait: if 1 space only, fall through to branch 7!)
        if (cur > start + 1) {
            // Back up by 1 UTF-8 space char before cur (handle ASCII space/tab/etc.)
            var back = cur - 1;
            while (back > start and (s[back] & 0xC0) == 0x80) back -= 1;
            if (back > start) return back;
        }
        // 7. \s+
        return cur;
    }

    return d0.next;
}
