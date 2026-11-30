#import "metal_shim.h"
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#include <stdlib.h>
#include <string.h>
#include <stdio.h>

struct MetalCtx {
    id<MTLDevice> device;
    id<MTLCommandQueue> queue;
};

struct MetalLibrary {
    id<MTLLibrary> lib;
};

struct MetalPipeline {
    id<MTLComputePipelineState> pso;
};

struct MetalBuffer {
    id<MTLBuffer> buf;
};

struct MetalResidencySet {
    id<MTLResidencySet> rset;
};

struct MetalCmdBuf {
    id<MTLCommandBuffer> cb;
    id<MTLComputeCommandEncoder> enc;
};

static void copy_nserror(NSError *err, char *err_buf, size_t err_cap) {
    if (!err_buf || err_cap == 0) return;
    if (!err) {
        err_buf[0] = '\0';
        return;
    }
    const char *utf8 = [[err localizedDescription] UTF8String];
    if (!utf8) utf8 = "unknown Metal error";
    snprintf(err_buf, err_cap, "%s", utf8);
}

MetalCtx *metal_init(MetalDeviceInfo *out_info) {
    @autoreleasepool {
        id<MTLDevice> dev = MTLCreateSystemDefaultDevice();
        if (!dev) return NULL;
        id<MTLCommandQueue> queue = [dev newCommandQueue];
        if (!queue) return NULL;

        MetalCtx *ctx = (MetalCtx *)calloc(1, sizeof(MetalCtx));
        ctx->device = [dev retain];
        ctx->queue = [queue retain];

        if (out_info) {
            memset(out_info, 0, sizeof(*out_info));
            const char *name = [[dev name] UTF8String];
            if (name) snprintf(out_info->name, sizeof(out_info->name), "%s", name);
            out_info->recommended_max_working_set_bytes = (uint64_t)[dev recommendedMaxWorkingSetSize];
            out_info->max_threadgroup_memory_length = (uint64_t)[dev maxThreadgroupMemoryLength];
            MTLSize sz = [dev maxThreadsPerThreadgroup];
            out_info->max_threads_per_threadgroup = (uint32_t)sz.width;
            out_info->has_unified_memory = [dev hasUnifiedMemory];
        }
        return ctx;
    }
}

void metal_deinit(MetalCtx *ctx) {
    if (!ctx) return;
    @autoreleasepool {
        if (ctx->queue) [ctx->queue release];
        if (ctx->device) [ctx->device release];
        free(ctx);
    }
}

MetalLibrary *metal_compile_library(
    MetalCtx *ctx,
    const char *source,
    size_t source_len,
    bool fast_math,
    char *err_buf,
    size_t err_cap
) {
    @autoreleasepool {
        NSString *ns_src = [[NSString alloc] initWithBytes:source length:source_len encoding:NSUTF8StringEncoding];
        if (!ns_src) {
            if (err_buf && err_cap) snprintf(err_buf, err_cap, "invalid UTF-8 Metal source");
            return NULL;
        }
        MTLCompileOptions *opts = [[MTLCompileOptions alloc] init];
        if (@available(macOS 15.0, *)) {
            opts.mathMode = fast_math ? MTLMathModeFast : MTLMathModeSafe;
        } else {
            #pragma clang diagnostic push
            #pragma clang diagnostic ignored "-Wdeprecated-declarations"
            opts.fastMathEnabled = fast_math;
            #pragma clang diagnostic pop
        }
        opts.languageVersion = MTLLanguageVersion3_2;

        NSError *err = nil;
        id<MTLLibrary> lib = [ctx->device newLibraryWithSource:ns_src options:opts error:&err];
        [opts release];
        [ns_src release];

        if (!lib) {
            copy_nserror(err, err_buf, err_cap);
            return NULL;
        }
        MetalLibrary *out = (MetalLibrary *)calloc(1, sizeof(MetalLibrary));
        out->lib = [lib retain];
        [lib release];
        return out;
    }
}

void metal_library_destroy(MetalLibrary *lib) {
    if (!lib) return;
    @autoreleasepool {
        if (lib->lib) [lib->lib release];
        free(lib);
    }
}

MetalPipeline *metal_create_pipeline(
    MetalCtx *ctx,
    MetalLibrary *lib,
    const char *fn_name,
    char *err_buf,
    size_t err_cap
) {
    @autoreleasepool {
        NSString *ns_name = [NSString stringWithUTF8String:fn_name];
        id<MTLFunction> fn = [lib->lib newFunctionWithName:ns_name];
        if (!fn) {
            if (err_buf && err_cap) snprintf(err_buf, err_cap, "Metal function not found: %s", fn_name);
            return NULL;
        }
        NSError *err = nil;
        id<MTLComputePipelineState> pso = [ctx->device newComputePipelineStateWithFunction:fn error:&err];
        [fn release];
        if (!pso) {
            copy_nserror(err, err_buf, err_cap);
            return NULL;
        }
        MetalPipeline *out = (MetalPipeline *)calloc(1, sizeof(MetalPipeline));
        out->pso = [pso retain];
        [pso release];
        return out;
    }
}

void metal_pipeline_destroy(MetalPipeline *pipe) {
    if (!pipe) return;
    @autoreleasepool {
        if (pipe->pso) [pipe->pso release];
        free(pipe);
    }
}

uint32_t metal_pipeline_max_threads(const MetalPipeline *pipe) {
    return (uint32_t)[pipe->pso maxTotalThreadsPerThreadgroup];
}

MetalBuffer *metal_alloc_shared(MetalCtx *ctx, size_t bytes) {
    @autoreleasepool {
        size_t sz = bytes > 0 ? bytes : 16;
        id<MTLBuffer> buf = [ctx->device newBufferWithLength:sz options:MTLResourceStorageModeShared];
        if (!buf) return NULL;
        MetalBuffer *out = (MetalBuffer *)calloc(1, sizeof(MetalBuffer));
        out->buf = [buf retain];
        [buf release];
        return out;
    }
}

MetalBuffer *metal_alloc_private(MetalCtx *ctx, size_t bytes) {
    @autoreleasepool {
        size_t sz = bytes > 0 ? bytes : 16;
        id<MTLBuffer> buf = [ctx->device newBufferWithLength:sz options:MTLResourceStorageModePrivate];
        if (!buf) return NULL;
        MetalBuffer *out = (MetalBuffer *)calloc(1, sizeof(MetalBuffer));
        out->buf = [buf retain];
        [buf release];
        return out;
    }
}

MetalBuffer *metal_wrap_nocopy(MetalCtx *ctx, void *ptr, size_t bytes) {
    @autoreleasepool {
        id<MTLBuffer> buf = [ctx->device newBufferWithBytesNoCopy:ptr
                                                            length:bytes
                                                           options:MTLResourceStorageModeShared
                                                       deallocator:nil];
        if (!buf) return NULL;
        MetalBuffer *out = (MetalBuffer *)calloc(1, sizeof(MetalBuffer));
        out->buf = [buf retain];
        [buf release];
        return out;
    }
}

void metal_buffer_destroy(MetalBuffer *buf) {
    if (!buf) return;
    @autoreleasepool {
        if (buf->buf) [buf->buf release];
        free(buf);
    }
}

void *metal_buffer_contents(MetalBuffer *buf) {
    return [buf->buf contents];
}

uint64_t metal_buffer_length(const MetalBuffer *buf) {
    return (uint64_t)[buf->buf length];
}

MetalResidencySet *metal_residency_create(
    MetalCtx *ctx,
    MetalBuffer *const *buffers,
    size_t count
) {
    @autoreleasepool {
        if (@available(macOS 15.0, *)) {
            MTLResidencySetDescriptor *desc = [[MTLResidencySetDescriptor alloc] init];
            desc.initialCapacity = (NSUInteger)count;
            NSError *err = nil;
            id<MTLResidencySet> rset = [ctx->device newResidencySetWithDescriptor:desc error:&err];
            [desc release];
            if (!rset) return NULL;
            for (size_t i = 0; i < count; i++) {
                if (buffers[i] && buffers[i]->buf) {
                    [rset addAllocation:buffers[i]->buf];
                }
            }
            [rset commit];
            [ctx->queue addResidencySet:rset];
            [rset requestResidency];
            MetalResidencySet *out = (MetalResidencySet *)calloc(1, sizeof(MetalResidencySet));
            out->rset = [rset retain];
            [rset release];
            return out;
        }
        return NULL;
    }
}

void metal_residency_destroy(MetalCtx *ctx, MetalResidencySet *rset) {
    if (!rset) return;
    @autoreleasepool {
        if (@available(macOS 15.0, *)) {
            if (ctx && ctx->queue && rset->rset) {
                [ctx->queue removeResidencySet:rset->rset];
            }
        }
        if (rset->rset) [rset->rset release];
        free(rset);
    }
}

MetalCmdBuf *metal_cmd_begin(MetalCtx *ctx, bool concurrent_dispatch, bool retained_refs) {
    @autoreleasepool {
        id<MTLCommandBuffer> cb = retained_refs
            ? [ctx->queue commandBuffer]
            : [ctx->queue commandBufferWithUnretainedReferences];
        if (!cb) return NULL;
        MTLDispatchType dtype = concurrent_dispatch ? MTLDispatchTypeConcurrent : MTLDispatchTypeSerial;
        id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoderWithDispatchType:dtype];
        if (!enc) return NULL;

        MetalCmdBuf *out = (MetalCmdBuf *)calloc(1, sizeof(MetalCmdBuf));
        out->cb = [cb retain];
        out->enc = [enc retain];
        return out;
    }
}

void metal_cmd_set_pipeline(MetalCmdBuf *cmd, MetalPipeline *pipe) {
    [cmd->enc setComputePipelineState:pipe->pso];
}

void metal_cmd_set_bytes(MetalCmdBuf *cmd, const void *data, size_t size, uint32_t index) {
    [cmd->enc setBytes:data length:size atIndex:index];
}

void metal_cmd_set_buffer(MetalCmdBuf *cmd, MetalBuffer *buf, uint64_t offset, uint32_t index) {
    [cmd->enc setBuffer:buf->buf offset:offset atIndex:index];
}

void metal_cmd_set_threadgroup_mem(MetalCmdBuf *cmd, size_t bytes, uint32_t index) {
    [cmd->enc setThreadgroupMemoryLength:bytes atIndex:index];
}

void metal_cmd_barrier(MetalCmdBuf *cmd) {
    [cmd->enc memoryBarrierWithScope:MTLBarrierScopeBuffers];
}

void metal_cmd_dispatch(
    MetalCmdBuf *cmd,
    uint32_t gx, uint32_t gy, uint32_t gz,
    uint32_t tx, uint32_t ty, uint32_t tz
) {
    [cmd->enc dispatchThreadgroups:MTLSizeMake(gx, gy, gz)
             threadsPerThreadgroup:MTLSizeMake(tx, ty, tz)];
}

void metal_cmd_end_and_wait(MetalCmdBuf *cmd, double *out_gpu_ms) {
    @autoreleasepool {
        [cmd->enc endEncoding];
        [cmd->cb commit];
        [cmd->cb waitUntilCompleted];
        if ([cmd->cb status] == MTLCommandBufferStatusError) {
            NSError *err = [cmd->cb error];
            fprintf(stderr, "[metal error] command buffer failed: %s\n",
                    err ? [[err localizedDescription] UTF8String] : "unknown");
        }
        if (out_gpu_ms) {
            double dt = [cmd->cb GPUStartTime] > 0.0 && [cmd->cb GPUEndTime] >= [cmd->cb GPUStartTime]
                ? ([cmd->cb GPUEndTime] - [cmd->cb GPUStartTime]) * 1000.0
                : 0.0;
            *out_gpu_ms = dt;
        }
        [cmd->enc release];
        [cmd->cb release];
        free(cmd);
    }
}

bool metal_blit_copy(MetalCtx *ctx, MetalBuffer *src, uint64_t src_off, MetalBuffer *dst, uint64_t dst_off, uint64_t bytes) {
    @autoreleasepool {
        id<MTLCommandBuffer> cb = [ctx->queue commandBuffer];
        if (!cb) return false;
        id<MTLBlitCommandEncoder> enc = [cb blitCommandEncoder];
        if (!enc) return false;
        [enc copyFromBuffer:src->buf sourceOffset:src_off toBuffer:dst->buf destinationOffset:dst_off size:bytes];
        [enc endEncoding];
        [cb commit];
        [cb waitUntilCompleted];
        return cb.status == MTLCommandBufferStatusCompleted;
    }
}

bool metal_blit_fill(MetalCtx *ctx, MetalBuffer *dst, uint64_t off, uint64_t bytes, uint8_t value) {
    @autoreleasepool {
        id<MTLCommandBuffer> cb = [ctx->queue commandBuffer];
        if (!cb) return false;
        id<MTLBlitCommandEncoder> enc = [cb blitCommandEncoder];
        if (!enc) return false;
        [enc fillBuffer:dst->buf range:NSMakeRange(off, bytes) value:value];
        [enc endEncoding];
        [cb commit];
        [cb waitUntilCompleted];
        return cb.status == MTLCommandBufferStatusCompleted;
    }
}

// Commit without waiting; pair with metal_cmd_wait_release.
void metal_cmd_commit(MetalCmdBuf *cmd) {
    [cmd->enc endEncoding];
    [cmd->cb commit];
}

void metal_cmd_wait_release(MetalCmdBuf *cmd, double *out_gpu_ms) {
    @autoreleasepool {
        [cmd->cb waitUntilCompleted];
        if ([cmd->cb status] == MTLCommandBufferStatusError) {
            NSError *err = [cmd->cb error];
            fprintf(stderr, "[metal error] command buffer failed: %s\n", err ? [[err localizedDescription] UTF8String] : "unknown");
        }
        if (out_gpu_ms) *out_gpu_ms = [cmd->cb GPUEndTime] >= [cmd->cb GPUStartTime] && [cmd->cb GPUStartTime] > 0.0
            ? ([cmd->cb GPUEndTime] - [cmd->cb GPUStartTime]) * 1000.0 : 0.0;
        [cmd->enc release];
        [cmd->cb release];
        free(cmd);
    }
}
