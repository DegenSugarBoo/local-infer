const std = @import("std");

pub const MetalCtx = opaque {};
pub const MetalBuffer = opaque {};
pub const MetalLibrary = opaque {};
pub const MetalPipeline = opaque {};
pub const MetalCmdBuf = opaque {};
pub const MetalResidencySet = opaque {};

pub const MetalDeviceInfo = extern struct {
    name: [256]u8,
    recommended_max_working_set_bytes: u64,
    max_threadgroup_memory_length: u64,
    max_threads_per_threadgroup: u32,
    has_unified_memory: bool,

    pub fn nameSlice(self: *const MetalDeviceInfo) []const u8 {
        return std.mem.sliceTo(&self.name, 0);
    }
};

pub extern "c" fn metal_init(out_info: *MetalDeviceInfo) ?*MetalCtx;
pub extern "c" fn metal_deinit(ctx: *MetalCtx) void;

pub extern "c" fn metal_compile_library(
    ctx: *MetalCtx,
    source: [*]const u8,
    source_len: usize,
    fast_math: bool,
    err_buf: ?[*]u8,
    err_cap: usize,
) ?*MetalLibrary;
pub extern "c" fn metal_library_destroy(lib: *MetalLibrary) void;

pub extern "c" fn metal_create_pipeline(
    ctx: *MetalCtx,
    lib: *MetalLibrary,
    fn_name: [*:0]const u8,
    err_buf: ?[*]u8,
    err_cap: usize,
) ?*MetalPipeline;
pub extern "c" fn metal_pipeline_destroy(pipe: *MetalPipeline) void;
pub extern "c" fn metal_pipeline_max_threads(pipe: *const MetalPipeline) u32;

pub extern "c" fn metal_alloc_shared(ctx: *MetalCtx, bytes: usize) ?*MetalBuffer;
pub extern "c" fn metal_alloc_private(ctx: *MetalCtx, bytes: usize) ?*MetalBuffer;
pub extern "c" fn metal_wrap_nocopy(ctx: *MetalCtx, ptr: *anyopaque, bytes: usize) ?*MetalBuffer;
pub extern "c" fn metal_blit_copy(ctx: *MetalCtx, src: *MetalBuffer, src_off: u64, dst: *MetalBuffer, dst_off: u64, bytes: u64) bool;
pub extern "c" fn metal_blit_fill(ctx: *MetalCtx, dst: *MetalBuffer, off: u64, bytes: u64, value: u8) bool;
pub extern "c" fn metal_buffer_destroy(buf: *MetalBuffer) void;
pub extern "c" fn metal_buffer_contents(buf: *MetalBuffer) ?*anyopaque;
pub extern "c" fn metal_buffer_length(buf: *const MetalBuffer) u64;

pub extern "c" fn metal_residency_create(
    ctx: *MetalCtx,
    buffers: [*]const *MetalBuffer,
    count: usize,
) ?*MetalResidencySet;
pub extern "c" fn metal_residency_destroy(ctx: *MetalCtx, rset: *MetalResidencySet) void;

pub extern "c" fn metal_cmd_begin(ctx: *MetalCtx, concurrent_dispatch: bool, retained_refs: bool) ?*MetalCmdBuf;
pub extern "c" fn metal_cmd_set_pipeline(cmd: *MetalCmdBuf, pipe: *MetalPipeline) void;
pub extern "c" fn metal_cmd_set_bytes(cmd: *MetalCmdBuf, data: *const anyopaque, size: usize, index: u32) void;
pub extern "c" fn metal_cmd_set_buffer(cmd: *MetalCmdBuf, buf: *MetalBuffer, offset: u64, index: u32) void;
pub extern "c" fn metal_cmd_set_threadgroup_mem(cmd: *MetalCmdBuf, bytes: usize, index: u32) void;
pub extern "c" fn metal_cmd_barrier(cmd: *MetalCmdBuf) void;
pub extern "c" fn metal_cmd_dispatch(cmd: *MetalCmdBuf, gx: u32, gy: u32, gz: u32, tx: u32, ty: u32, tz: u32) void;
pub extern "c" fn metal_cmd_end_and_wait(cmd: *MetalCmdBuf, out_gpu_ms: ?*f64) void;
pub extern "c" fn metal_cmd_commit(cmd: *MetalCmdBuf) void;
pub extern "c" fn metal_cmd_wait_release(cmd: *MetalCmdBuf, out_gpu_ms: ?*f64) void;
pub extern "c" fn ane_model_load(path: [*:0]const u8) ?*anyopaque;
pub extern "c" fn ane_model_free(m: *anyopaque) void;
pub extern "c" fn ane_model_predict(m: *anyopaque, x: *anyopaque, y: *anyopaque, c_in: u32, c_out: u32, t: u32) bool;

pub const Device = struct {
    ctx: *MetalCtx,
    info: MetalDeviceInfo,

    pub fn init() !Device {
        var info: MetalDeviceInfo = undefined;
        const ctx = metal_init(&info) orelse return error.MetalInitFailed;
        return .{ .ctx = ctx, .info = info };
    }

    pub fn deinit(self: *Device) void {
        metal_deinit(self.ctx);
    }

    pub fn compileLibrary(self: *const Device, source: []const u8, fast_math: bool) !*MetalLibrary {
        var err_buf: [4096]u8 = undefined;
        @memset(&err_buf, 0);
        const lib = metal_compile_library(self.ctx, source.ptr, source.len, fast_math, &err_buf, err_buf.len);
        if (lib) |l| return l;
        const msg = std.mem.sliceTo(&err_buf, 0);
        std.debug.print("Metal compile error:\n{s}\n", .{msg});
        return error.MetalCompileFailed;
    }

    pub fn createPipeline(self: *const Device, lib: *MetalLibrary, name: [*:0]const u8) !*MetalPipeline {
        var err_buf: [1024]u8 = undefined;
        @memset(&err_buf, 0);
        const pipe = metal_create_pipeline(self.ctx, lib, name, &err_buf, err_buf.len);
        if (pipe) |p| return p;
        const msg = std.mem.sliceTo(&err_buf, 0);
        std.debug.print("Metal pipeline '{s}' error: {s}\n", .{ name, msg });
        return error.MetalPipelineFailed;
    }

    pub fn allocShared(self: *const Device, bytes: usize) !*MetalBuffer {
        return metal_alloc_shared(self.ctx, bytes) orelse error.MetalAllocFailed;
    }

    pub fn allocPrivate(self: *const Device, bytes: usize) !*MetalBuffer {
        return metal_alloc_private(self.ctx, bytes) orelse error.MetalAllocFailed;
    }

    pub fn wrapNoCopy(self: *const Device, ptr: *anyopaque, bytes: usize) !*MetalBuffer {
        return metal_wrap_nocopy(self.ctx, ptr, bytes) orelse error.MetalWrapFailed;
    }

    pub fn contentsSlice(comptime T: type, buf: *MetalBuffer, len: usize) []T {
        const p: [*]T = @ptrCast(@alignCast(metal_buffer_contents(buf).?));
        return p[0..len];
    }

    pub fn beginCmd(self: *const Device, concurrent: bool, retained_refs: bool) !*MetalCmdBuf {
        return metal_cmd_begin(self.ctx, concurrent, retained_refs) orelse error.MetalCmdFailed;
    }
};
