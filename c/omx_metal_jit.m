/*
 * Wave 7A (F-213 + F-215): Native Apple Silicon Metal JIT + Zero-Copy Unified Memory Runtime.
 *
 * Compiled on macOS arm64 only:
 *   clang -O3 -fobjc-arc -shared -framework Metal -framework Foundation \
 *         c/omx_metal_jit.m -o build/libomxmetal.dylib
 *
 * Loaded dynamically by mojo/omxcore/metal_jit.mojo via dlopen so Linux builds and
 * -D MXFRAME_NO_GPU builds carry zero Metal link dependencies.
 */

#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#include <os/lock.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>
#include <unistd.h>

#define OMX_AGG_ISUM 53
#define OMX_AGG_IMIN 54
#define OMX_AGG_IMAX 55
#define OMX_METAL_MAX_COLS 24
#define OMX_METAL_BLOCK_DIM 256
#define OMX_METAL_RPT 8
#define OMX_METAL_MAX_BLOCKS 640

static os_unfair_lock g_lock = OS_UNFAIR_LOCK_INIT;
static id<MTLDevice> g_dev = nil;
static id<MTLCommandQueue> g_queue = nil;
static id<MTLBuffer> g_dummy = nil;
static NSMutableDictionary<NSString *, id<MTLComputePipelineState>> *g_pso_cache = nil;
static NSString *g_cache_dir = nil;
static int g_init_done = 0;

static void omx_metal_init_locked(void) {
    if (g_init_done) return;
    g_init_done = 1;
    id<MTLDevice> dev = MTLCreateSystemDefaultDevice();
    if (!dev || ![dev hasUnifiedMemory]) return;
    id<MTLCommandQueue> q = [dev newCommandQueue];
    if (!q) return;
    id<MTLBuffer> dummy = [dev newBufferWithLength:64 options:MTLResourceStorageModeShared];
    if (!dummy) return;
    memset([dummy contents], 0, 64);

    g_dev = dev;
    g_queue = q;
    g_dummy = dummy;
    g_pso_cache = [[NSMutableDictionary alloc] init];

    const char *home = getenv("HOME");
    const char *tmp = getenv("TMPDIR");
    NSString *base = home && home[0] ? [NSString stringWithUTF8String:home]
                   : (tmp && tmp[0] ? [NSString stringWithUTF8String:tmp] : @"/tmp");
    NSString *dir = [base stringByAppendingPathComponent:@".cache/omxcore-metal"];
    [[NSFileManager defaultManager] createDirectoryAtPath:dir
                              withIntermediateDirectories:YES
                                               attributes:nil
                                                    error:nil];
    g_cache_dir = dir;
}

int omx_metal_available(void) {
    @autoreleasepool {
        os_unfair_lock_lock(&g_lock);
        omx_metal_init_locked();
        int ok = (g_dev != nil && g_queue != nil) ? 1 : 0;
        os_unfair_lock_unlock(&g_lock);
        return ok;
    }
}

static id<MTLComputePipelineState> get_or_compile_pso(uint64_t key_hash, const char *msl_src, const char *fn_name) {
    NSString *src = [NSString stringWithUTF8String:msl_src];
    NSString *fname = [NSString stringWithUTF8String:fn_name];
    if (!src || !fname) return nil;

    os_unfair_lock_lock(&g_lock);
    omx_metal_init_locked();
    id<MTLDevice> dev = g_dev;
    id<MTLComputePipelineState> cached = g_pso_cache ? g_pso_cache[src] : nil;
    NSString *cache_dir = g_cache_dir;
    os_unfair_lock_unlock(&g_lock);

    if (cached) return cached;
    if (!dev) return nil;

    NSError *err = nil;
    MTLCompileOptions *opts = [[MTLCompileOptions alloc] init];
    id<MTLLibrary> lib = [dev newLibraryWithSource:src options:opts error:&err];
    if (!lib) return nil;
    id<MTLFunction> fn = [lib newFunctionWithName:fname];
    if (!fn) return nil;

    MTLComputePipelineDescriptor *desc = [[MTLComputePipelineDescriptor alloc] init];
    desc.computeFunction = fn;

    id<MTLComputePipelineState> pso = nil;
    NSString *arch_path = cache_dir
        ? [cache_dir stringByAppendingPathComponent:[NSString stringWithFormat:@"v1_%016llx_%lu.metallib", (unsigned long long)key_hash, (unsigned long)[src length]]]
        : nil;

    // 1. Try on-disk MTLBinaryArchive for sub-millisecond cold-process PSO creation.
    if (arch_path && [[NSFileManager defaultManager] fileExistsAtPath:arch_path]) {
        MTLBinaryArchiveDescriptor *ad = [[MTLBinaryArchiveDescriptor alloc] init];
        ad.url = [NSURL fileURLWithPath:arch_path];
        id<MTLBinaryArchive> arch = [dev newBinaryArchiveWithDescriptor:ad error:&err];
        if (arch) {
            desc.binaryArchives = @[arch];
            pso = [dev newComputePipelineStateWithDescriptor:desc
                                                     options:MTLPipelineOptionFailOnBinaryArchiveMiss
                                                  reflection:nil
                                                       error:&err];
        }
    }

    // 2. Cache miss: compile PSO and atomically persist binary archive for future processes.
    if (!pso) {
        desc.binaryArchives = @[];
        pso = [dev newComputePipelineStateWithDescriptor:desc options:MTLPipelineOptionNone reflection:nil error:&err];
        if (!pso) return nil;
        if (arch_path) {
            MTLBinaryArchiveDescriptor *ad = [[MTLBinaryArchiveDescriptor alloc] init];
            id<MTLBinaryArchive> arch = [dev newBinaryArchiveWithDescriptor:ad error:&err];
            if (arch && [arch addComputePipelineFunctionsWithDescriptor:desc error:&err]) {
                NSString *tmp_path = [arch_path stringByAppendingFormat:@".tmp.%d", (int)getpid()];
                NSURL *tmp_url = [NSURL fileURLWithPath:tmp_path];
                if ([arch serializeToURL:tmp_url error:&err]) {
                    rename([tmp_path UTF8String], [arch_path UTF8String]);
                } else {
                    unlink([tmp_path UTF8String]);
                }
            }
        }
    }

    os_unfair_lock_lock(&g_lock);
    if (g_pso_cache) {
        g_pso_cache[src] = pso;
    }
    os_unfair_lock_unlock(&g_lock);
    return pso;
}

static id<MTLBuffer> wrap_readonly(id<MTLDevice> dev, uint64_t addr, uint64_t nbytes, size_t page, NSUInteger *out_off) {
    if (addr == 0 || nbytes == 0) {
        *out_off = 0;
        return g_dummy;
    }
    uintptr_t p = (uintptr_t)addr;
    uintptr_t base = p & ~(page - 1);
    size_t off = (size_t)(p - base);
    size_t span = ((off + (size_t)nbytes) + page - 1) & ~(page - 1);
    id<MTLBuffer> buf = [dev newBufferWithBytesNoCopy:(void *)base
                                               length:span
                                              options:MTLResourceStorageModeShared
                                          deallocator:nil];
    if (buf) {
        *out_off = (NSUInteger)off;
        return buf;
    }
    // Safe fallback if the host memory mapping cannot be wrapped zero-copy.
    *out_off = 0;
    return [dev newBufferWithBytes:(const void *)p
                            length:(NSUInteger)nbytes
                           options:MTLResourceStorageModeShared];
}

int omx_metal_run_agg(
    uint64_t key_hash,
    const char *msl_src,
    const char *fn_name,
    const uint64_t *col_addrs,
    const uint64_t *col_bytes,
    int n_cols,
    const void *set_bytes_ptr,
    uint64_t set_bytes_len,
    const void *set_meta_ptr,
    uint64_t set_meta_len,
    uint64_t n_rows,
    int n_groups,
    int n_slots,
    const int32_t *agg_kinds,
    const int64_t *ident,
    int64_t *out_vals,
    int64_t *out_cnt,
    int64_t *out_ovf
) {
    if (n_cols < 0 || n_cols > OMX_METAL_MAX_COLS || n_groups < 1 || n_slots < 0) {
        return -2;
    }
    *out_ovf = 0;
    for (int g = 0; g < n_groups; ++g) {
        out_cnt[g] = 0;
    }
    for (int a = 0; a < n_slots; ++a) {
        int64_t idv = ident[a];
        for (int g = 0; g < n_groups; ++g) {
            out_vals[a * n_groups + g] = idv;
        }
    }
    if (n_rows == 0) {
        return 0;
    }

    @autoreleasepool {
        id<MTLComputePipelineState> pso = get_or_compile_pso(key_hash, msl_src, fn_name);
        if (!pso) return -3;

        id<MTLDevice> dev = g_dev;
        id<MTLCommandQueue> queue = g_queue;
        size_t page = (size_t)getpagesize();

        id<MTLBuffer> col_bufs[OMX_METAL_MAX_COLS];
        NSUInteger col_offs[OMX_METAL_MAX_COLS];
        for (int i = 0; i < n_cols; ++i) {
            col_bufs[i] = wrap_readonly(dev, col_addrs[i], col_bytes[i], page, &col_offs[i]);
            if (!col_bufs[i]) return -4;
        }

        NSUInteger sb_off = 0, sm_off = 0;
        id<MTLBuffer> sb_buf = wrap_readonly(dev, (uint64_t)(uintptr_t)set_bytes_ptr, set_bytes_len, page, &sb_off);
        id<MTLBuffer> sm_buf = wrap_readonly(dev, (uint64_t)(uintptr_t)set_meta_ptr, set_meta_len, page, &sm_off);
        if (!sb_buf || !sm_buf) return -4;

        uint64_t tile = (uint64_t)OMX_METAL_BLOCK_DIM * (uint64_t)OMX_METAL_RPT;
        uint64_t need_blocks = (n_rows + tile - 1) / tile;
        uint32_t blocks = (uint32_t)(need_blocks > OMX_METAL_MAX_BLOCKS ? OMX_METAL_MAX_BLOCKS : need_blocks);
        if (blocks == 0) blocks = 1;

        int ns = (n_slots + 1) * n_groups;
        size_t out_bytes = (size_t)blocks * (size_t)ns * sizeof(int64_t);
        size_t ovf_bytes = (size_t)blocks * sizeof(int64_t);
        id<MTLBuffer> b_out = [dev newBufferWithLength:out_bytes options:MTLResourceStorageModeShared];
        id<MTLBuffer> b_ovf = [dev newBufferWithLength:ovf_bytes options:MTLResourceStorageModeShared];
        if (!b_out || !b_ovf) return -5;
        memset([b_ovf contents], 0, ovf_bytes);

        id<MTLCommandBuffer> cb = [queue commandBuffer];
        if (!cb) return -6;
        id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
        if (!enc) return -6;

        [enc setComputePipelineState:pso];
        for (int i = 0; i < n_cols; ++i) {
            [enc setBuffer:col_bufs[i] offset:col_offs[i] atIndex:(NSUInteger)i];
        }
        [enc setBuffer:sb_buf offset:sb_off atIndex:(NSUInteger)n_cols];
        [enc setBuffer:sm_buf offset:sm_off atIndex:(NSUInteger)(n_cols + 1)];
        [enc setBytes:&n_rows length:sizeof(uint64_t) atIndex:(NSUInteger)(n_cols + 2)];
        [enc setBuffer:b_out offset:0 atIndex:(NSUInteger)(n_cols + 3)];
        [enc setBuffer:b_ovf offset:0 atIndex:(NSUInteger)(n_cols + 4)];

        [enc dispatchThreadgroups:MTLSizeMake(blocks, 1, 1)
            threadsPerThreadgroup:MTLSizeMake(OMX_METAL_BLOCK_DIM, 1, 1)];
        [enc endEncoding];
        [cb commit];
        [cb waitUntilCompleted];

        if ([cb status] != MTLCommandBufferStatusCompleted) {
            return -7;
        }

        const int64_t *ovf_p = (const int64_t *)[b_ovf contents];
        for (uint32_t b = 0; b < blocks; ++b) {
            if (ovf_p[b] != 0) {
                *out_ovf = 1;
                break;
            }
        }

        const int64_t *partials = (const int64_t *)[b_out contents];
        for (uint32_t b = 0; b < blocks; ++b) {
            const int64_t *row = partials + (size_t)b * (size_t)ns;
            for (int g = 0; g < n_groups; ++g) {
                out_cnt[g] += row[n_slots * n_groups + g];
            }
            for (int a = 0; a < n_slots; ++a) {
                int32_t kind = agg_kinds[a];
                for (int g = 0; g < n_groups; ++g) {
                    int idx = a * n_groups + g;
                    int64_t v = row[idx];
                    if (kind == OMX_AGG_ISUM) {
                        int64_t s = 0;
                        if (__builtin_add_overflow(out_vals[idx], v, &s)) {
                            *out_ovf = 1;
                        }
                        out_vals[idx] = s;
                    } else if (kind == OMX_AGG_IMIN) {
                        if (v < out_vals[idx]) out_vals[idx] = v;
                    } else if (kind == OMX_AGG_IMAX) {
                        if (v > out_vals[idx]) out_vals[idx] = v;
                    }
                }
            }
        }
    }
    return 0;
}
