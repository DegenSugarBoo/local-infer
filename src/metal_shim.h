#ifndef METAL_SHIM_H
#define METAL_SHIM_H

#include <stddef.h>
#include <stdint.h>
#include <stdbool.h>

#ifdef __cplusplus
extern "C" {
#endif

typedef struct MetalCtx MetalCtx;
typedef struct MetalBuffer MetalBuffer;
typedef struct MetalLibrary MetalLibrary;
typedef struct MetalPipeline MetalPipeline;
typedef struct MetalCmdBuf MetalCmdBuf;
typedef struct MetalResidencySet MetalResidencySet;

typedef struct {
    char name[256];
    uint64_t recommended_max_working_set_bytes;
    uint64_t max_threadgroup_memory_length;
    uint32_t max_threads_per_threadgroup;
    bool has_unified_memory;
} MetalDeviceInfo;

MetalCtx *metal_init(MetalDeviceInfo *out_info);
void metal_deinit(MetalCtx *ctx);

MetalLibrary *metal_compile_library(
    MetalCtx *ctx,
    const char *source,
    size_t source_len,
    bool fast_math,
    char *err_buf,
    size_t err_cap
);
void metal_library_destroy(MetalLibrary *lib);

MetalPipeline *metal_create_pipeline(
    MetalCtx *ctx,
    MetalLibrary *lib,
    const char *fn_name,
    char *err_buf,
    size_t err_cap
);
void metal_pipeline_destroy(MetalPipeline *pipe);
uint32_t metal_pipeline_max_threads(const MetalPipeline *pipe);

MetalBuffer *metal_alloc_shared(MetalCtx *ctx, size_t bytes);
MetalBuffer *metal_alloc_private(MetalCtx *ctx, size_t bytes);
MetalBuffer *metal_wrap_nocopy(MetalCtx *ctx, void *ptr, size_t bytes);
bool metal_blit_copy(MetalCtx *ctx, MetalBuffer *src, uint64_t src_off, MetalBuffer *dst, uint64_t dst_off, uint64_t bytes);
void metal_buffer_destroy(MetalBuffer *buf);
void *metal_buffer_contents(MetalBuffer *buf);
uint64_t metal_buffer_length(const MetalBuffer *buf);

MetalResidencySet *metal_residency_create(
    MetalCtx *ctx,
    MetalBuffer *const *buffers,
    size_t count
);
void metal_residency_destroy(MetalCtx *ctx, MetalResidencySet *rset);

MetalCmdBuf *metal_cmd_begin(MetalCtx *ctx, bool concurrent_dispatch, bool retained_refs);
void metal_cmd_set_pipeline(MetalCmdBuf *cmd, MetalPipeline *pipe);
void metal_cmd_set_bytes(MetalCmdBuf *cmd, const void *data, size_t size, uint32_t index);
void metal_cmd_set_buffer(MetalCmdBuf *cmd, MetalBuffer *buf, uint64_t offset, uint32_t index);
void metal_cmd_set_threadgroup_mem(MetalCmdBuf *cmd, size_t bytes, uint32_t index);
void metal_cmd_barrier(MetalCmdBuf *cmd);
void metal_cmd_dispatch(
    MetalCmdBuf *cmd,
    uint32_t gx, uint32_t gy, uint32_t gz,
    uint32_t tx, uint32_t ty, uint32_t tz
);
void metal_cmd_end_and_wait(MetalCmdBuf *cmd, double *out_gpu_ms);

#ifdef __cplusplus
}
#endif

#endif // METAL_SHIM_H
