/*
 * Wave 7A (F-213 + F-215): Native Apple Silicon Metal JIT + Zero-Copy Unified Memory Runtime.
 *
 * Compiled on macOS arm64 only:
 *   clang -O3 -fobjc-arc -shared -install_name @rpath/libomxmetal.dylib \
 *         -framework Metal -framework Foundation \
 *         c/omx_metal_jit.m -o build/libomxmetal.dylib
 *
 * Loaded dynamically by mojo/omxcore/metal_jit.mojo via dlopen so Linux builds and
 * -D MXFRAME_NO_GPU builds carry zero Metal link dependencies.
 */

#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#include <os/lock.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>
#include <unistd.h>

#define OMX_AGG_ISUM 53
#define OMX_AGG_IMIN 54
#define OMX_AGG_IMAX 55
#define OMX_METAL_MAX_COLS 48
#define OMX_METAL_MAX_STAGES 4
#define OMX_METAL_STAGE_WORDS 22
#define OMX_METAL_STAGE_BUFS 9
#define OMX_METAL_MAX_BLOCK_DIM 256
#define OMX_METAL_RPT 8
#define OMX_METAL_MAX_BLOCKS 640
#define OMX_METAL_DENSE_MAX_BLOCKS 64
#define OMX_METAL_NOCOPY_MIN_BYTES (4ULL * 1024ULL * 1024ULL)

static os_unfair_lock g_lock = OS_UNFAIR_LOCK_INIT;
static id<MTLDevice> g_dev = nil;
static id<MTLCommandQueue> g_queue = nil;
static id<MTLBuffer> g_dummy = nil;
static NSMutableDictionary<NSString *, id<MTLComputePipelineState>> *g_pso_cache = nil;
static NSString *g_cache_dir = nil;
static int g_init_done = 0;
static uint64_t g_tmp_seq = 0;

@interface OmxMetalPinnedTable : NSObject {
@public
    int count;
    uint64_t *addrs;
    uint64_t *bytes;
    NSUInteger *offs;
    NSMutableArray<id<MTLBuffer>> *bufs;
}
@end

@implementation OmxMetalPinnedTable
- (void)dealloc {
    free(addrs);
    free(bytes);
    free(offs);
}
@end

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

static id<MTLBuffer> wrap_readonly(id<MTLDevice> dev, uint64_t addr, uint64_t nbytes, size_t elem_align, size_t page, NSUInteger *out_off) {
    if (addr == 0 || nbytes == 0) {
        *out_off = 0;
        return g_dummy;
    }
    uintptr_t p = (uintptr_t)addr;
    // Small buffers (< 4 MiB) or unaligned pointers copy cheaply into dedicated shared Metal memory,
    // avoiding zero-copy page-sharing with unrelated small heap allocations.
    if (nbytes >= OMX_METAL_NOCOPY_MIN_BYTES && (elem_align <= 1 || (p & (elem_align - 1)) == 0)) {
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
    }
    *out_off = 0;
    return [dev newBufferWithBytes:(const void *)p
                            length:(NSUInteger)nbytes
                           options:MTLResourceStorageModeShared];
}

void *omx_metal_pin_table(
    const uint64_t *addrs,
    const uint64_t *bytes,
    const int32_t *aligns,
    int n_cols
) {
    if (n_cols <= 0) return NULL;
    @autoreleasepool {
        os_unfair_lock_lock(&g_lock);
        omx_metal_init_locked();
        id<MTLDevice> dev = g_dev;
        os_unfair_lock_unlock(&g_lock);
        if (!dev) return NULL;

        OmxMetalPinnedTable *tbl = [[OmxMetalPinnedTable alloc] init];
        tbl->count = n_cols;
        tbl->addrs = (uint64_t *)calloc((size_t)n_cols, sizeof(uint64_t));
        tbl->bytes = (uint64_t *)calloc((size_t)n_cols, sizeof(uint64_t));
        tbl->offs = (NSUInteger *)calloc((size_t)n_cols, sizeof(NSUInteger));
        tbl->bufs = [[NSMutableArray alloc] initWithCapacity:(NSUInteger)n_cols];
        if (!tbl->addrs || !tbl->bytes || !tbl->offs) return NULL;

        size_t page = (size_t)getpagesize();
        for (int i = 0; i < n_cols; ++i) {
            size_t al = (aligns && aligns[i] > 0) ? (size_t)aligns[i] : 1;
            NSUInteger off = 0;
            id<MTLBuffer> buf = wrap_readonly(dev, addrs[i], bytes[i], al, page, &off);
            if (!buf) return NULL;
            tbl->addrs[i] = addrs[i];
            tbl->bytes[i] = bytes[i];
            tbl->offs[i] = off;
            [tbl->bufs addObject:buf];
        }
        return (__bridge_retained void *)tbl;
    }
}

void omx_metal_unpin_table(void *handle) {
    if (!handle) return;
    @autoreleasepool {
        OmxMetalPinnedTable *tbl = (__bridge_transfer OmxMetalPinnedTable *)handle;
        (void)tbl;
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

    int dbg = (getenv("OMXCORE_METAL_DEBUG") != NULL);
    NSError *err = nil;
    MTLCompileOptions *opts = [[MTLCompileOptions alloc] init];
    if (@available(macOS 15.0, *)) {
        opts.languageVersion = MTLLanguageVersion3_2;
    }
    id<MTLLibrary> lib = [dev newLibraryWithSource:src options:opts error:&err];
    if (!lib) {
        if (dbg && err) fprintf(stderr, "[omx_metal] library compile error: %s\n", [[err localizedDescription] UTF8String]);
        return nil;
    }
    id<MTLFunction> fn = [lib newFunctionWithName:fname];
    if (!fn) return nil;

    MTLComputePipelineDescriptor *desc = [[MTLComputePipelineDescriptor alloc] init];
    desc.computeFunction = fn;

    id<MTLComputePipelineState> pso = nil;
    NSString *arch_path = cache_dir
        ? [cache_dir stringByAppendingPathComponent:[NSString stringWithFormat:@"v3_%016llx_%lu.metallib", (unsigned long long)key_hash, (unsigned long)[src length]]]
        : nil;

    // 1. Try on-disk MTLBinaryArchive to skip AIR -> GPU codegen on cold processes.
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
        err = nil;
        pso = [dev newComputePipelineStateWithDescriptor:desc options:MTLPipelineOptionNone reflection:nil error:&err];
        if (!pso) {
            if (dbg && err) fprintf(stderr, "[omx_metal] PSO error: %s\n", [[err localizedDescription] UTF8String]);
            return nil;
        }
        if (arch_path) {
            MTLBinaryArchiveDescriptor *ad = [[MTLBinaryArchiveDescriptor alloc] init];
            id<MTLBinaryArchive> arch = [dev newBinaryArchiveWithDescriptor:ad error:&err];
            if (arch && [arch addComputePipelineFunctionsWithDescriptor:desc error:&err]) {
                uint64_t seq = __atomic_fetch_add(&g_tmp_seq, 1, __ATOMIC_RELAXED);
                NSString *tmp_path = [arch_path stringByAppendingFormat:@".tmp.%d.%llu", (int)getpid(), (unsigned long long)seq];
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

int omx_metal_run_agg(
    uint64_t key_hash,
    const char *msl_src,
    const char *fn_name,
    const uint64_t *col_addrs,
    const uint64_t *col_bytes,
    const int32_t *col_aligns,
    int n_cols,
    const int64_t *consts_ptr,
    uint64_t consts_len,
    const void *set_bytes_ptr,
    uint64_t set_bytes_len,
    const void *set_meta_ptr,
    uint64_t set_meta_len,
    uint64_t n_rows,
    int n_groups,
    int n_slots,
    int dense_mode,
    void *pinned_handle,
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

        // Pick largest power-of-2 threadgroup size <= min(256, maxTotalThreadsPerThreadgroup).
        NSUInteger max_t = [pso maxTotalThreadsPerThreadgroup];
        uint32_t bdim = OMX_METAL_MAX_BLOCK_DIM;
        while (bdim > max_t && bdim > 0) {
            bdim >>= 1;
        }
        if (bdim < 32) {
            return -8;
        }

        id<MTLDevice> dev = g_dev;
        id<MTLCommandQueue> queue = g_queue;
        size_t page = (size_t)getpagesize();
        OmxMetalPinnedTable *pinned = pinned_handle ? (__bridge OmxMetalPinnedTable *)pinned_handle : nil;

        id<MTLBuffer> col_bufs[OMX_METAL_MAX_COLS];
        NSUInteger col_offs[OMX_METAL_MAX_COLS];
        for (int i = 0; i < n_cols; ++i) {
            id<MTLBuffer> found = nil;
            NSUInteger foff = 0;
            if (pinned && col_addrs[i] != 0 && col_bytes[i] > 0) {
                for (int j = 0; j < pinned->count; ++j) {
                    if (pinned->addrs[j] == col_addrs[i] && pinned->bytes[j] == col_bytes[i]) {
                        found = pinned->bufs[(NSUInteger)j];
                        foff = pinned->offs[j];
                        break;
                    }
                }
            }
            if (found) {
                col_bufs[i] = found;
                col_offs[i] = foff;
            } else {
                size_t al = (col_aligns && col_aligns[i] > 0) ? (size_t)col_aligns[i] : 1;
                col_bufs[i] = wrap_readonly(dev, col_addrs[i], col_bytes[i], al, page, &col_offs[i]);
                if (!col_bufs[i]) return -4;
            }
        }

        NSUInteger c_off = 0, sb_off = 0, sm_off = 0;
        id<MTLBuffer> c_buf = wrap_readonly(dev, (uint64_t)(uintptr_t)consts_ptr, consts_len, 8, page, &c_off);
        id<MTLBuffer> sb_buf = wrap_readonly(dev, (uint64_t)(uintptr_t)set_bytes_ptr, set_bytes_len, 8, page, &sb_off);
        id<MTLBuffer> sm_buf = wrap_readonly(dev, (uint64_t)(uintptr_t)set_meta_ptr, set_meta_len, 8, page, &sm_off);
        if (!c_buf || !sb_buf || !sm_buf) return -4;

        int ns = (n_slots + 1) * n_groups;
        uint32_t blocks = 1;
        if (dense_mode) {
            uint64_t need_blocks = (n_rows + (uint64_t)bdim - 1) / (uint64_t)bdim;
            uint64_t cap_mem = (16ULL * 1024ULL * 1024ULL) / ((uint64_t)ns * sizeof(int64_t));
            uint64_t max_b = cap_mem < OMX_METAL_DENSE_MAX_BLOCKS ? cap_mem : OMX_METAL_DENSE_MAX_BLOCKS;
            if (max_b < 1) max_b = 1;
            blocks = (uint32_t)(need_blocks > max_b ? max_b : need_blocks);
        } else {
            uint64_t tile = (uint64_t)bdim * (uint64_t)OMX_METAL_RPT;
            uint64_t need_blocks = (n_rows + tile - 1) / tile;
            blocks = (uint32_t)(need_blocks > OMX_METAL_MAX_BLOCKS ? OMX_METAL_MAX_BLOCKS : need_blocks);
        }
        if (blocks == 0) blocks = 1;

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
        [enc setBuffer:c_buf offset:c_off atIndex:(NSUInteger)n_cols];
        [enc setBuffer:sb_buf offset:sb_off atIndex:(NSUInteger)(n_cols + 1)];
        [enc setBuffer:sm_buf offset:sm_off atIndex:(NSUInteger)(n_cols + 2)];
        [enc setBytes:&n_rows length:sizeof(uint64_t) atIndex:(NSUInteger)(n_cols + 3)];
        [enc setBuffer:b_out offset:0 atIndex:(NSUInteger)(n_cols + 4)];
        [enc setBuffer:b_ovf offset:0 atIndex:(NSUInteger)(n_cols + 5)];

        [enc dispatchThreadgroups:MTLSizeMake(blocks, 1, 1)
            threadsPerThreadgroup:MTLSizeMake(bdim, 1, 1)];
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

static uint64_t resolve_gpu_buf(
    id<MTLDevice> dev,
    uint64_t addr,
    uint64_t nbytes,
    size_t elem_align,
    size_t page,
    void *const *pins,
    int n_pins,
    NSMutableArray<id<MTLBuffer>> *used_bufs
) {
    if (addr == 0 || nbytes == 0) {
        return 0;
    }
    id<MTLBuffer> found = nil;
    NSUInteger foff = 0;
    for (int p = 0; p < n_pins && !found; ++p) {
        if (!pins[p]) continue;
        OmxMetalPinnedTable *pt = (__bridge OmxMetalPinnedTable *)pins[p];
        for (int j = 0; j < pt->count; ++j) {
            if (pt->addrs[j] == addr && pt->bytes[j] == nbytes) {
                found = pt->bufs[(NSUInteger)j];
                foff = pt->offs[j];
                break;
            }
        }
    }
    if (!found) {
        found = wrap_readonly(dev, addr, nbytes, elem_align, page, &foff);
        if (!found) return UINT64_MAX;
    }
    [used_bufs addObject:found];
    return [found gpuAddress] + (uint64_t)foff;
}

// Stage pointer field indices matching JOIN_STAGE_WORDS layout:
//   [0]=3(pk), [1]=4(po), [2]=8(bm), [3]=9(bl), [4]=11(dir), [5]=12(eoff), [6]=13(ent), [7]=15(csr), [8]=16(pk2)
static const int kStagePtrField[OMX_METAL_STAGE_BUFS] = {3, 4, 8, 9, 11, 12, 13, 15, 16};
static const size_t kStagePtrAlign[OMX_METAL_STAGE_BUFS] = {1, 1, 1, 8, 4, 8, 8, 4, 1};

static int bind_cols_and_stages(
    id<MTLDevice> dev,
    size_t page,
    const uint64_t *col_addrs,
    const uint64_t *col_bytes,
    const int32_t *col_aligns,
    int n_cols,
    int n_stages,
    const int64_t *stages_host,
    const uint64_t *stage_buf_bytes,
    void *const *pins,
    int n_pins,
    NSMutableArray<id<MTLBuffer>> *used_bufs,
    id<MTLBuffer> __strong *out_col_ptrs,
    id<MTLBuffer> __strong *out_stages
) {
    int nc = n_cols > 0 ? n_cols : 1;
    id<MTLBuffer> b_cp = [dev newBufferWithLength:(NSUInteger)nc * sizeof(uint64_t) options:MTLResourceStorageModeShared];
    if (!b_cp) return -4;
    uint64_t *cp = (uint64_t *)[b_cp contents];
    cp[0] = 0;
    for (int i = 0; i < n_cols; ++i) {
        size_t al = (col_aligns && col_aligns[i] > 0) ? (size_t)col_aligns[i] : 1;
        uint64_t ga = resolve_gpu_buf(dev, col_addrs[i], col_bytes[i], al, page, pins, n_pins, used_bufs);
        if (ga == UINT64_MAX) return -4;
        cp[i] = ga;
    }

    int st_words = (n_stages > 0 ? n_stages : 1) * OMX_METAL_STAGE_WORDS;
    id<MTLBuffer> b_st = [dev newBufferWithLength:(NSUInteger)st_words * sizeof(int64_t) options:MTLResourceStorageModeShared];
    if (!b_st) return -4;
    int64_t *st_dst = (int64_t *)[b_st contents];
    memset(st_dst, 0, (size_t)st_words * sizeof(int64_t));
    if (n_stages > 0 && stages_host) {
        memcpy(st_dst, stages_host, (size_t)(n_stages * OMX_METAL_STAGE_WORDS) * sizeof(int64_t));
        for (int s = 0; s < n_stages; ++s) {
            int base = s * OMX_METAL_STAGE_WORDS;
            int bbase = s * OMX_METAL_STAGE_BUFS;
            for (int f = 0; f < OMX_METAL_STAGE_BUFS; ++f) {
                int fld = kStagePtrField[f];
                uint64_t ha = (uint64_t)st_dst[base + fld];
                uint64_t nb = stage_buf_bytes ? stage_buf_bytes[bbase + f] : 0;
                if (ha != 0 && nb > 0) {
                    uint64_t ga = resolve_gpu_buf(dev, ha, nb, kStagePtrAlign[f], page, pins, n_pins, used_bufs);
                    if (ga == UINT64_MAX) return -4;
                    st_dst[base + fld] = (int64_t)ga;
                } else {
                    st_dst[base + fld] = 0;
                }
            }
        }
    }
    *out_col_ptrs = b_cp;
    *out_stages = b_st;
    return 0;
}

int omx_metal_run_join_agg(
    uint64_t key_hash,
    const char *msl_src,
    const char *fn_name,
    const uint64_t *col_addrs,
    const uint64_t *col_bytes,
    const int32_t *col_aligns,
    int n_cols,
    int n_stages,
    const int64_t *stages_host,
    const uint64_t *stage_buf_bytes,
    const int64_t *consts_ptr,
    uint64_t consts_len,
    const void *set_bytes_ptr,
    uint64_t set_bytes_len,
    const void *set_meta_ptr,
    uint64_t set_meta_len,
    uint64_t n_rows,
    int n_groups,
    int n_slots,
    int dense_mode,
    void *const *pins,
    int n_pins,
    const int32_t *agg_kinds,
    const int64_t *ident,
    int64_t *out_vals,
    int64_t *out_cnt,
    int64_t *out_ovf
) {
    if (n_cols < 0 || n_cols > OMX_METAL_MAX_COLS || n_stages < 1 || n_stages > OMX_METAL_MAX_STAGES || n_groups < 1 || n_groups > 4096 || n_slots < 0 || n_slots > 64) {
        return -2;
    }
    *out_ovf = 0;
    for (int g = 0; g < n_groups; ++g) out_cnt[g] = 0;
    for (int a = 0; a < n_slots; ++a) {
        int64_t idv = ident[a];
        for (int g = 0; g < n_groups; ++g) out_vals[a * n_groups + g] = idv;
    }
    if (n_rows == 0) return 0;

    @autoreleasepool {
        id<MTLComputePipelineState> pso = get_or_compile_pso(key_hash, msl_src, fn_name);
        if (!pso) return -3;
        NSUInteger max_t = [pso maxTotalThreadsPerThreadgroup];
        uint32_t bdim = OMX_METAL_MAX_BLOCK_DIM;
        while (bdim > max_t && bdim > 0) bdim >>= 1;
        if (bdim < 32) return -8;

        id<MTLDevice> dev = g_dev;
        id<MTLCommandQueue> queue = g_queue;
        size_t page = (size_t)getpagesize();

        NSMutableArray<id<MTLBuffer>> *used_bufs = [[NSMutableArray alloc] init];
        id<MTLBuffer> b_col_ptrs = nil;
        id<MTLBuffer> b_stages = nil;
        int rc_b = bind_cols_and_stages(dev, page, col_addrs, col_bytes, col_aligns, n_cols,
                                        n_stages, stages_host, stage_buf_bytes, pins, n_pins,
                                        used_bufs, &b_col_ptrs, &b_stages);
        if (rc_b != 0) return rc_b;

        NSUInteger c_off = 0, sb_off = 0, sm_off = 0;
        id<MTLBuffer> c_buf = wrap_readonly(dev, (uint64_t)(uintptr_t)consts_ptr, consts_len, 8, page, &c_off);
        id<MTLBuffer> sb_buf = wrap_readonly(dev, (uint64_t)(uintptr_t)set_bytes_ptr, set_bytes_len, 8, page, &sb_off);
        id<MTLBuffer> sm_buf = wrap_readonly(dev, (uint64_t)(uintptr_t)set_meta_ptr, set_meta_len, 8, page, &sm_off);
        if (!c_buf || !sb_buf || !sm_buf) return -4;

        int ns = (n_slots + 1) * n_groups;
        uint32_t blocks = 1;
        if (dense_mode) {
            uint64_t need_blocks = (n_rows + (uint64_t)bdim - 1) / (uint64_t)bdim;
            uint64_t cap_mem = (16ULL * 1024ULL * 1024ULL) / ((uint64_t)ns * sizeof(int64_t));
            uint64_t max_b = cap_mem < OMX_METAL_DENSE_MAX_BLOCKS ? cap_mem : OMX_METAL_DENSE_MAX_BLOCKS;
            if (max_b < 1) max_b = 1;
            blocks = (uint32_t)(need_blocks > max_b ? max_b : need_blocks);
        } else {
            uint64_t tile = (uint64_t)bdim * (uint64_t)OMX_METAL_RPT;
            uint64_t need_blocks = (n_rows + tile - 1) / tile;
            blocks = (uint32_t)(need_blocks > OMX_METAL_MAX_BLOCKS ? OMX_METAL_MAX_BLOCKS : need_blocks);
        }
        if (blocks == 0) blocks = 1;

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
        for (id<MTLBuffer> ub in used_bufs) {
            [enc useResource:ub usage:MTLResourceUsageRead];
        }
        [enc setBuffer:b_col_ptrs offset:0 atIndex:0];
        [enc setBuffer:c_buf offset:c_off atIndex:1];
        [enc setBuffer:sb_buf offset:sb_off atIndex:2];
        [enc setBuffer:sm_buf offset:sm_off atIndex:3];
        [enc setBuffer:b_stages offset:0 atIndex:4];
        [enc setBytes:&n_rows length:sizeof(uint64_t) atIndex:5];
        [enc setBuffer:b_out offset:0 atIndex:6];
        [enc setBuffer:b_ovf offset:0 atIndex:7];

        [enc dispatchThreadgroups:MTLSizeMake(blocks, 1, 1)
            threadsPerThreadgroup:MTLSizeMake(bdim, 1, 1)];
        [enc endEncoding];
        [cb commit];
        [cb waitUntilCompleted];
        if ([cb status] != MTLCommandBufferStatusCompleted) return -7;

        const int64_t *ovf_p = (const int64_t *)[b_ovf contents];
        for (uint32_t b = 0; b < blocks; ++b) {
            if (ovf_p[b] != 0) { *out_ovf = 1; break; }
        }
        const int64_t *partials = (const int64_t *)[b_out contents];
        for (uint32_t b = 0; b < blocks; ++b) {
            const int64_t *row = partials + (size_t)b * (size_t)ns;
            for (int g = 0; g < n_groups; ++g) out_cnt[g] += row[n_slots * n_groups + g];
            for (int a = 0; a < n_slots; ++a) {
                int32_t kind = agg_kinds[a];
                for (int g = 0; g < n_groups; ++g) {
                    int idx = a * n_groups + g;
                    int64_t v = row[idx];
                    if (kind == OMX_AGG_ISUM) {
                        int64_t s = 0;
                        if (__builtin_add_overflow(out_vals[idx], v, &s)) *out_ovf = 1;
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

int omx_metal_run_hashed(
    uint64_t key_hash,
    const char *msl_src,
    const char *fn_name,
    const uint64_t *col_addrs,
    const uint64_t *col_bytes,
    const int32_t *col_aligns,
    int n_cols,
    int n_stages,
    const int64_t *stages_host,
    const uint64_t *stage_buf_bytes,
    const int64_t *consts_ptr,
    uint64_t consts_len,
    const void *set_bytes_ptr,
    uint64_t set_bytes_len,
    const void *set_meta_ptr,
    uint64_t set_meta_len,
    uint64_t n_rows,
    int nkw,
    int n_slots,
    int ht_cap,
    void *const *pins,
    int n_pins,
    const int32_t *agg_kinds,
    int64_t *out_ngroups,
    int64_t *out_full,
    int64_t *out_ovf,
    void **out_kw_buf,
    void **out_vals_buf,
    void **out_cnt_buf
) {
    if (n_cols < 0 || n_cols > OMX_METAL_MAX_COLS || n_stages < 0 || n_stages > OMX_METAL_MAX_STAGES || nkw < 1 || nkw > 16 || n_slots < 0 || n_slots > 64 || ht_cap < 16 || (ht_cap & (ht_cap - 1)) != 0) {
        return -2;
    }
    *out_ngroups = 0;
    *out_full = 0;
    *out_ovf = 0;
    *out_kw_buf = NULL;
    *out_vals_buf = NULL;
    *out_cnt_buf = NULL;
    if (n_rows == 0) return 0;

    @autoreleasepool {
        id<MTLComputePipelineState> pso = get_or_compile_pso(key_hash, msl_src, fn_name);
        if (!pso) return -3;
        NSUInteger max_t = [pso maxTotalThreadsPerThreadgroup];
        uint32_t bdim = OMX_METAL_MAX_BLOCK_DIM;
        while (bdim > max_t && bdim > 0) bdim >>= 1;
        if (bdim < 32) return -8;

        id<MTLDevice> dev = g_dev;
        id<MTLCommandQueue> queue = g_queue;
        size_t page = (size_t)getpagesize();

        NSMutableArray<id<MTLBuffer>> *used_bufs = [[NSMutableArray alloc] init];
        id<MTLBuffer> b_col_ptrs = nil;
        id<MTLBuffer> b_stages = nil;
        int rc_b = bind_cols_and_stages(dev, page, col_addrs, col_bytes, col_aligns, n_cols,
                                        n_stages, stages_host, stage_buf_bytes, pins, n_pins,
                                        used_bufs, &b_col_ptrs, &b_stages);
        if (rc_b != 0) return rc_b;

        NSUInteger c_off = 0, sb_off = 0, sm_off = 0;
        id<MTLBuffer> c_buf = wrap_readonly(dev, (uint64_t)(uintptr_t)consts_ptr, consts_len, 8, page, &c_off);
        id<MTLBuffer> sb_buf = wrap_readonly(dev, (uint64_t)(uintptr_t)set_bytes_ptr, set_bytes_len, 8, page, &sb_off);
        id<MTLBuffer> sm_buf = wrap_readonly(dev, (uint64_t)(uintptr_t)set_meta_ptr, set_meta_len, 8, page, &sm_off);
        if (!c_buf || !sb_buf || !sm_buf) return -4;

        size_t st_bytes = (size_t)ht_cap * sizeof(uint32_t);
        size_t k_bytes = (size_t)ht_cap * (size_t)nkw * 2 * sizeof(uint32_t);
        size_t cnt_bytes = (size_t)ht_cap * 2 * sizeof(uint32_t);
        // 16 bytes per (slot, agg): either 3x uint32 (96-bit signed sum) or 1x uint64 (sign-flipped min/max)
        size_t v_bytes = (n_slots > 0 ? (size_t)ht_cap * (size_t)n_slots * 16 : 16);
        id<MTLBuffer> b_state = [dev newBufferWithLength:st_bytes options:MTLResourceStorageModeShared];
        id<MTLBuffer> b_keys = [dev newBufferWithLength:k_bytes options:MTLResourceStorageModeShared];
        id<MTLBuffer> b_cnt = [dev newBufferWithLength:cnt_bytes options:MTLResourceStorageModeShared];
        id<MTLBuffer> b_vals = [dev newBufferWithLength:v_bytes options:MTLResourceStorageModeShared];
        id<MTLBuffer> b_meta = [dev newBufferWithLength:16 options:MTLResourceStorageModeShared];
        if (!b_state || !b_keys || !b_cnt || !b_vals || !b_meta) return -5;

        memset([b_state contents], 0, st_bytes);
        memset([b_cnt contents], 0, cnt_bytes);
        memset([b_vals contents], 0, v_bytes);
        memset([b_meta contents], 0, 16);

        // Initialize MIN/MAX slots with sign-bit-flipped identities (INT64_MAX ^ signbit = 0xFFFFFFFFFFFFFFFFULL; INT64_MIN ^ signbit = 0)
        int need_init = 0;
        for (int a = 0; a < n_slots; ++a) {
            if (agg_kinds[a] == OMX_AGG_IMIN) need_init = 1;
        }
        if (need_init) {
            uint64_t *vp = (uint64_t *)[b_vals contents];
            for (int sl = 0; sl < ht_cap; ++sl) {
                for (int a = 0; a < n_slots; ++a) {
                    if (agg_kinds[a] == OMX_AGG_IMIN) {
                        vp[((size_t)sl * (size_t)n_slots + (size_t)a) * 2] = UINT64_MAX;
                    }
                }
            }
        }

        uint64_t tile = (uint64_t)bdim * (uint64_t)OMX_METAL_RPT;
        uint64_t need_blocks = (n_rows + tile - 1) / tile;
        uint32_t blocks = (uint32_t)(need_blocks > OMX_METAL_MAX_BLOCKS ? OMX_METAL_MAX_BLOCKS : need_blocks);
        if (blocks == 0) blocks = 1;
        uint64_t ht_mask = (uint64_t)(ht_cap - 1);

        id<MTLCommandBuffer> cb = [queue commandBuffer];
        if (!cb) return -6;
        id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
        if (!enc) return -6;

        [enc setComputePipelineState:pso];
        for (id<MTLBuffer> ub in used_bufs) {
            [enc useResource:ub usage:MTLResourceUsageRead];
        }
        [enc setBuffer:b_col_ptrs offset:0 atIndex:0];
        [enc setBuffer:c_buf offset:c_off atIndex:1];
        [enc setBuffer:sb_buf offset:sb_off atIndex:2];
        [enc setBuffer:sm_buf offset:sm_off atIndex:3];
        [enc setBuffer:b_stages offset:0 atIndex:4];
        [enc setBytes:&n_rows length:sizeof(uint64_t) atIndex:5];
        [enc setBytes:&ht_mask length:sizeof(uint64_t) atIndex:6];
        [enc setBuffer:b_state offset:0 atIndex:7];
        [enc setBuffer:b_keys offset:0 atIndex:8];
        [enc setBuffer:b_vals offset:0 atIndex:9];
        [enc setBuffer:b_cnt offset:0 atIndex:10];
        [enc setBuffer:b_meta offset:0 atIndex:11];

        [enc dispatchThreadgroups:MTLSizeMake(blocks, 1, 1)
            threadsPerThreadgroup:MTLSizeMake(bdim, 1, 1)];
        [enc endEncoding];
        [cb commit];
        [cb waitUntilCompleted];
        if ([cb status] != MTLCommandBufferStatusCompleted) return -7;

        const uint32_t *meta = (const uint32_t *)[b_meta contents];
        if (meta[1] != 0) {
            *out_ovf = 1;
            return 0;
        }
        if (meta[0] != 0) {
            *out_full = 1;
            return 0;
        }

        const uint32_t *stp = (const uint32_t *)[b_state contents];
        int64_t ng = 0;
        for (int sl = 0; sl < ht_cap; ++sl) {
            if (stp[sl] == 2u) ng += 1;
        }
        *out_ngroups = ng;
        if (ng == 0) return 0;

        int64_t *kw_out = (int64_t *)malloc((size_t)nkw * (size_t)ng * sizeof(int64_t));
        int64_t *val_out = n_slots > 0 ? (int64_t *)malloc((size_t)n_slots * (size_t)ng * sizeof(int64_t)) : NULL;
        int64_t *cnt_out = (int64_t *)malloc((size_t)ng * sizeof(int64_t));
        if (!kw_out || (n_slots > 0 && !val_out) || !cnt_out) {
            free(kw_out); free(val_out); free(cnt_out);
            return -5;
        }

        const uint32_t *kp = (const uint32_t *)[b_keys contents];
        const uint32_t *cp = (const uint32_t *)[b_cnt contents];
        const uint32_t *vp32 = (const uint32_t *)[b_vals contents];
        const uint64_t *vp64 = (const uint64_t *)[b_vals contents];
        int64_t gi = 0;
        for (int sl = 0; sl < ht_cap; ++sl) {
            if (stp[sl] != 2u) continue;
            for (int k = 0; k < nkw; ++k) {
                size_t ki = ((size_t)sl * (size_t)nkw + (size_t)k) * 2;
                uint64_t u = (uint64_t)kp[ki] | ((uint64_t)kp[ki + 1] << 32);
                kw_out[(size_t)k * (size_t)ng + (size_t)gi] = (int64_t)u;
            }
            uint64_t c64 = (uint64_t)cp[(size_t)sl * 2] | ((uint64_t)cp[(size_t)sl * 2 + 1] << 32);
            cnt_out[gi] = (int64_t)c64;
            for (int a = 0; a < n_slots; ++a) {
                size_t vi = ((size_t)sl * (size_t)n_slots + (size_t)a);
                int32_t kind = agg_kinds[a];
                if (kind == OMX_AGG_ISUM) {
                    uint32_t w0 = vp32[vi * 4 + 0];
                    uint32_t w1 = vp32[vi * 4 + 1];
                    uint32_t w2 = vp32[vi * 4 + 2];
                    int64_t v = (int64_t)((uint64_t)w0 | ((uint64_t)w1 << 32));
                    uint32_t exp_w2 = (v < 0) ? 0xFFFFFFFFu : 0u;
                    if (w2 != exp_w2) *out_ovf = 1;
                    val_out[(size_t)a * (size_t)ng + (size_t)gi] = v;
                } else {
                    uint64_t u = vp64[vi * 2] ^ 0x8000000000000000ULL;
                    val_out[(size_t)a * (size_t)ng + (size_t)gi] = (int64_t)u;
                }
            }
            gi += 1;
        }
        *out_kw_buf = kw_out;
        *out_vals_buf = val_out;
        *out_cnt_buf = cnt_out;
    }
    return 0;
}

void omx_metal_free_buf(void *p) {
    if (p) free(p);
}
