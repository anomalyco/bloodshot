// Custom Metal shader field baking, pipeline cache and VRAM LRU eviction.
// Compiled with: -std=c23 -fobjc-arc -Wall -Wextra -Werror

#import "shader_custom_internal.h"
#import "pathtrace_cache.h"
#import <ImageIO/ImageIO.h>
#import <MetalKit/MetalKit.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

#define BS_CU_MAP_MAX_SIDE 16384u

#pragma GCC visibility push(hidden)

pthread_mutex_t g_cu_mu = PTHREAD_MUTEX_INITIALIZER;
// Leaf lock protecting g_cu_err; never held across g_cu_mu or external calls.
static pthread_mutex_t g_cu_err_mu = PTHREAD_MUTEX_INITIALIZER;
static char g_cu_err[BS_ERR_CAP];
static BsCustomSlot g_cu_slots[BS_CU_MAX];
static uint64_t g_cu_tick = 0u;

// FNV-1a over the source and the entry name: the compile table's first probe.
static uint64_t cu_hash(const uint8_t *a, size_t an, const uint8_t *b, size_t bn) {
    uint64_t h = 1469598103934665603ull;
    for (size_t i = 0; i < an + bn + 1u; i++) {
        const uint8_t v = i < an ? a[i] : (i == an ? 0xffu : b[i - an - 1u]);
        h ^= (uint64_t)v;
        h *= 1099511628211ull;
    }
    return h;
}

static bool cu_inputs_match(id<MTLBuffer> stored, const float *data, NSUInteger bytes) {
    return stored.length == bytes && (!bytes || memcmp(stored.contents,data,bytes) == 0);
}

static bool cu_bake_matches(const BsCustomSlot *s, const BsFieldSource *field) {
    if (!field) return s->planes.data == nil;
    return s->planes.data && [s->model isEqualToString:field->model]
        && memcmp(&s->timeline,&field->timeline,sizeof(BsFieldLayout)) == 0
        && s->planes.map.width == field->width && s->planes.map.height == field->height
        && cu_inputs_match(s->planes.data,field->data,field->bytes);
}

static uint64_t cu_planes_bytes(const BsFieldPlanes *p) {
    return p->map.allocatedSize + p->cover.allocatedSize + p->derived.allocatedSize
        + p->gather.allocatedSize + p->history.allocatedSize + p->tracer.allocatedSize
        + p->detail.allocatedSize + p->data.allocatedSize + p->index.allocatedSize;
}

static uint64_t cu_private_bytes(const BsCustomSlot *s) {
    return s->volume.field.allocatedSize + s->volume.illumination.allocatedSize
        + s->view_data.allocatedSize + s->deposits.allocatedSize;
}

static uint64_t cu_vram_budget(id<MTLDevice> dev) {
    const uint64_t ws = dev.recommendedMaxWorkingSetSize;
    return MIN(2ull << 30, MAX(512ull << 20, ws / 8));
}

static uint64_t cu_vram_locked(const BsCustomSlot *incoming) {
    uint64_t total = incoming ? cu_planes_bytes(&incoming->planes) + cu_private_bytes(incoming) : 0;
    id seen[BS_CU_MAX + 1];
    uint32_t n_seen = 0;
    if (incoming && (incoming->planes.map || incoming->planes.data))
        seen[n_seen++] = incoming->planes.map ?: (id)incoming->planes.data;
    for (uint32_t i = 0; i < BS_CU_MAX; ++i) {
        const BsCustomSlot *s = &g_cu_slots[i];
        if (!s->pipe) continue;
        total += cu_private_bytes(s);
        id key = s->planes.map ?: (id)s->planes.data;
        if (!key) continue;
        bool dup = false;
        for (uint32_t j = 0; j < n_seen; ++j)
            if (seen[j] == key) { dup = true; break; }
        if (!dup) { seen[n_seen++] = key; total += cu_planes_bytes(&s->planes); }
    }
    return total;
}

static void cu_evict_locked(uint32_t ix) {
    const uint32_t next_gen = g_cu_slots[ix].gen + (g_cu_slots[ix].handle != 0u);
    g_cu_slots[ix] = (BsCustomSlot){ .gen = next_gen };
}

BsCustomSlot *bs_cu_slot_locked(uint64_t handle, bool *stale) {
    if (stale) *stale = false;
    if (handle == 0u || handle > BS_CU_HANDLE_MAX) return NULL;
    const uint32_t ix = (uint32_t)((handle - 1u) % BS_CU_MAX);
    const uint64_t gen = (handle - 1u) / BS_CU_MAX;
    BsCustomSlot *s = &g_cu_slots[ix];
    if (s->pipe && s->handle == handle) {
        s->stamp = ++g_cu_tick;
        return s;
    }
    if (stale && gen < s->gen) *stale = true;
    return NULL;
}

void bs_cu_err_set(const char *msg) {
    pthread_mutex_lock(&g_cu_err_mu);
    bs_err_set(g_cu_err, sizeof(g_cu_err), msg);
    pthread_mutex_unlock(&g_cu_err_mu);
}

bool bs_cu_err_get(char *out_buf, size_t out_cap) {
    pthread_mutex_lock(&g_cu_err_mu);
    const bool has = g_cu_err[0] != '\0';
    if (has && out_buf && out_cap) bs_err_set(out_buf, out_cap, g_cu_err);
    pthread_mutex_unlock(&g_cu_err_mu);
    return has;
}

uint64_t bs_cu_err_copy(uint8_t *out_ptr, uint64_t out_len) {
    pthread_mutex_lock(&g_cu_err_mu);
    const uint64_t n = bs_err_copy(g_cu_err, sizeof(g_cu_err), out_ptr, out_len);
    pthread_mutex_unlock(&g_cu_err_mu);
    return n;
}

uint32_t bs_cu_fail(char *err_buf, size_t err_cap, const char *msg, bool locked) {
    if (err_buf && err_cap && msg != err_buf) bs_err_set(err_buf, err_cap, msg);
    bs_cu_err_set(msg);
    if (locked) pthread_mutex_unlock(&g_cu_mu);
    return 0u;
}

static bool cu_bake(BsCustomSlot *s, const BsFieldSource *field, char *err_buf, size_t err_cap) {
    s->model = field->model;
    s->timeline = field->timeline;
    // The view and the entry point do not affect this part of the cache.
    // Compile the model by itself so a view cannot redefine its kernels.
    for (uint32_t i = 0; i < BS_CU_MAX; ++i) {
        BsCustomSlot *old = &g_cu_slots[i];
        if (!old->pipe || !cu_bake_matches(old,field)) continue;
        old->stamp = ++g_cu_tick;
        s->planes = old->planes;
        return true;
    }
    id<MTLDevice> dev = bs_metal_device();
    static NSString *const kNames[BsFkCount] = {
        @"field_seed", @"field_cover", @"field_derive", @"field_gather",
        @"field_step", @"field_detail", @"field_index",
    };
    const bool need_step = field->timeline.primary.count > 0u;
    const bool need_detail = field->timeline.detail.count > 0u;
    const bool required[BsFkCount] = {true, false, false, false, need_step, need_detail, false};
    const bool optional[BsFkCount] = {false, true, true, true, false, false, true};
    const bool logInfo = getenv("BLOODSHOT_GPU_INFO") != NULL;
    const bool use_cache = !bs_cache_disabled();
    BsMetalDigest digest = {0, 0};
    NSURL *url = nil;
    BsFieldKernels kernels = {0};
    bool loaded = false;
    if (use_cache) {
        digest = bs_metal_cached_digest(dev, field->model);
        NSString *const key[3] = {@"field-model-v1", need_step ? @"step" : @"-", need_detail ? @"detail" : @"-"};
        url = bs_metal_archive_url("field-model", digest, key, 3u);
        double lib_ms = 0.0;
        id<MTLLibrary> wlib = url ? bs_metal_archive_open_library(dev, url, &lib_ms) : nil;
        if (wlib) {
            NSArray<NSString *> *fns = wlib.functionNames;
            NSMutableArray<MTLComputePipelineDescriptor *> *descs = [NSMutableArray arrayWithCapacity:BsFkCount];
            unsigned map[BsFkCount] = {0};
            bool shape_ok = !([fns containsObject:@"field_gather"] && ![fns containsObject:@"field_derive"]);
            for (unsigned i = 0; shape_ok && i < BsFkCount; ++i) {
                const bool want = required[i] || (optional[i] && [fns containsObject:kNames[i]]);
                if (!want) continue;
                id<MTLFunction> fn = [wlib newFunctionWithName:kNames[i]];
                if (!fn || fn.functionType != MTLFunctionTypeKernel) { shape_ok = false; break; }
                MTLComputePipelineDescriptor *p = [MTLComputePipelineDescriptor new];
                p.computeFunction = fn;
                map[descs.count] = i;
                [descs addObject:p];
            }
            id<MTLComputePipelineState> built[BsFkCount] = {nil};
            MTLComputePipelineReflection *refs[BsFkCount] = {nil};
            const uint64_t tPso = logInfo ? clock_gettime_nsec_np(CLOCK_MONOTONIC_RAW) : 0u;
            if (shape_ok && descs.count > 0u &&
                bs_metal_archive_try_load(dev, descs, url, MTLPipelineOptionBindingInfo, built, refs)) {
                for (NSUInteger j = 0; j < descs.count; ++j)
                    kernels.k[map[j]] = (BsFieldKernel){built[j], refs[j]};
                if (logInfo)
                    fprintf(stderr, "metal: pso kind=field-model n=%lu hit=warm lib_ms=%.1f pso_ms=%.1f\n",
                            (unsigned long)descs.count, lib_ms,
                            (double)(clock_gettime_nsec_np(CLOCK_MONOTONIC_RAW) - tPso) * 1.0e-6);
                loaded = true;
            }
        }
    }
    if (!loaded) {
        NSError *failure = nil;
        double lib_ms = 0.0;
        id<MTLLibrary> lib = bs_metal_cached_library(dev, field->model, use_cache ? &digest : NULL, &lib_ms, &failure);
        if (!lib) {
            bs_err_set_ns(err_buf,err_cap,"field: invalid model",failure);
            return false;
        }
        NSArray<NSString *> *fns = lib.functionNames;
        if ([fns containsObject:@"field_gather"] && ![fns containsObject:@"field_derive"]) {
            bs_err_set(err_buf, err_cap, "field: field_gather needs field_derive");
            return false;
        }
        NSMutableArray<MTLComputePipelineDescriptor *> *descs = [NSMutableArray arrayWithCapacity:BsFkCount];
        unsigned map[BsFkCount] = {0};
        for (unsigned i = 0; i < BsFkCount; ++i) {
            const bool want = required[i] || (optional[i] && [fns containsObject:kNames[i]]);
            if (!want) continue;
            id<MTLFunction> fn = [lib newFunctionWithName:kNames[i]];
            if (!fn || fn.functionType != MTLFunctionTypeKernel) {
                bs_err_set_ns(err_buf, err_cap, kNames[i].UTF8String, nil);
                return false;
            }
            MTLComputePipelineDescriptor *p = [MTLComputePipelineDescriptor new];
            p.computeFunction = fn;
            map[descs.count] = i;
            [descs addObject:p];
        }
        const uint32_t stripe = (uint32_t)((digest.hi ^ (digest.hi >> 32) ^ digest.lo ^ (digest.lo >> 32)) & 15u);
        char lock_name[48], log_prefix[128];
        snprintf(lock_name, sizeof(lock_name), ".compute-compile-%x.lock", stripe);
        snprintf(log_prefix, sizeof(log_prefix), "metal: pso kind=field-model n=%lu", (unsigned long)descs.count);
        BsMetalArchiveOpts opts = {
            .log_prefix = log_prefix, .lock_name = lock_name, .tmp_prefix = "compute", .lib_ms = lib_ms,
        };
        id<MTLComputePipelineState> built[BsFkCount] = {nil};
        MTLComputePipelineReflection *refs[BsFkCount] = {nil};
        if (!bs_metal_archive_build_reflected(dev, descs, url, &opts, MTLPipelineOptionBindingInfo,
                                              built, refs, &failure)) {
            bs_err_set_ns(err_buf, err_cap, "field: invalid model", failure);
            return false;
        }
        for (NSUInteger j = 0; j < descs.count; ++j)
            kernels.k[map[j]] = (BsFieldKernel){built[j], refs[j]};
    }
    id<MTLCommandBuffer> cb = [bs_metal_queue() commandBuffer];
    s->planes.data = [dev newBufferWithBytes:field->data length:field->bytes options:MTLResourceStorageModeShared];
    if (!s->planes.data || !cb) {
        bs_err_set(err_buf, err_cap, "field: could not stage the bake");
        return false;
    }
    // A far-field gather reads both complete pyramids. A quarter of each
    // axis gives a sixteenfold reduction for long-range neighbourhoods.
    const NSUInteger targets[4] = {0,7,2,6};
    for (unsigned pass = 0; pass < 4u; ++pass) {
        id<MTLComputePipelineState> pipe = kernels.k[pass].pipe;
        if (!pipe) continue;
        NSString *entry = kNames[pass];
        const NSUInteger target = targets[pass];
        uint32_t w = target == 6 ? MAX(1u,field->width/4) : field->width;
        uint32_t h = target == 6 ? MAX(1u,field->height/4) : field->height;
        NSUInteger mips = 1;
        for (uint32_t n = MAX(w,h); n > 1; n >>= 1)
            ++mips;
        if (!bs_field_inputs(kernels.k[pass].bindings,BsFieldModel,&s->planes,false,err_buf,err_cap)) return false;
        id<MTLTexture> tex = bs_metal_texture(MTLPixelFormatRGBA16Float, w, h,
            MTLTextureUsageShaderRead | MTLTextureUsageShaderWrite, mips);
        if (!tex) {
            bs_err_set(err_buf, err_cap, "field: could not allocate texture");
            return false;
        }
        id<MTLComputeCommandEncoder> ce = bs_metal_compute(cb, "field", err_buf, err_cap);
        if (!ce) return false;
        ce.label = entry;
        [ce setComputePipelineState:pipe];
        [ce setBuffer:s->planes.data offset:0 atIndex:3];
        if (pass) [ce setTexture:s->planes.map atIndex:0];
        if (s->planes.cover) [ce setTexture:s->planes.cover atIndex:7];
        if (s->planes.derived) [ce setTexture:s->planes.derived atIndex:2];
        [ce setTexture:tex atIndex:target];
        if (!bs_metal_dispatch(ce, w, h)) return false;
        if (mips > 1) {
            id<MTLBlitCommandEncoder> blit = bs_metal_blit(cb, "field mips", err_buf, err_cap);
            if (!blit) return false;
            [blit generateMipmapsForTexture:tex];
            [blit endEncoding];
        }
        if (target == 6) s->planes.gather = tex;
        else if (target == 2) s->planes.derived = tex;
        else if (target == 7) s->planes.cover = tex;
        else s->planes.map = tex;
    }
    if (!bs_metal_finish(cb, "field bake failed", err_buf, err_cap)) return false;
    return bs_field_record(&s->planes,s->timeline,&kernels,err_buf,err_cap);
}

// The cached slot of `src` + `entry` + immutable inputs, or -1. Called with `g_cu_mu` held.
static int cu_find_locked(uint64_t hash, NSString *src, NSString *entry, NSString *map_path,
                          const BsFieldSource *field) {
    for (uint32_t i = 0; i < BS_CU_MAX; i++) {
        BsCustomSlot *s = &g_cu_slots[i];
        if (s->pipe && s->hash == hash && [s->src isEqualToString:src] && [s->entry isEqualToString:entry]
            && [s->map_path isEqualToString:map_path] && cu_bake_matches(s,field)
            && (!field || cu_inputs_match(s->view_data,field->view_data,field->view_bytes))) {
            return (int)i;
        }
    }
    return -1;
}

uint32_t bs_cu_compile(NSString *map_path, const BsFieldSource *field, const char *msl_src,
                           size_t src_len, const char *entry_name, char *err_buf, size_t err_cap) {
    if (!msl_src || src_len == 0u || !entry_name || entry_name[0] == '\0')
        return bs_cu_fail(err_buf, err_cap, "custom shader: empty MSL source or entry point", false);
    if (src_len > 16u * 1024u * 1024u)
        return bs_cu_fail(err_buf, err_cap, "custom shader: MSL source larger than 16 MiB", false);
    id<MTLDevice> dev = bs_metal_device();
    if (!dev) return bs_cu_fail(err_buf, err_cap, "MTLCreateSystemDefaultDevice returned nil", false);
    NSString *src = [[NSString alloc] initWithBytes:msl_src length:src_len encoding:NSUTF8StringEncoding];
    NSString *entry = [[NSString alloc] initWithBytes:entry_name length:strlen(entry_name) encoding:NSUTF8StringEncoding];
    if (!src || !entry)
        return bs_cu_fail(err_buf, err_cap, "custom shader: MSL source or entry point is not UTF-8", false);
    const uint64_t hash = cu_hash((const uint8_t *)msl_src, src_len, (const uint8_t *)entry_name, strlen(entry_name));

    pthread_mutex_lock(&g_cu_mu);
    const int hit = cu_find_locked(hash, src, entry, map_path, field);
    if (hit >= 0) {
        g_cu_slots[hit].stamp = ++g_cu_tick;
        const uint32_t h = g_cu_slots[hit].handle;
        pthread_mutex_unlock(&g_cu_mu);
        return h;
    }
    NSError *err = nil;
    NSString *source = field ? [field->model stringByAppendingString:src] : src;
    // Reflect the actual entry. Comments, whitespace, typedefs and other kernels in the
    // same library must not decide how many bytes a GPU thread may write.
    MTLComputePipelineReflection *reflection = nil;
    id<MTLComputePipelineState> pipe = nil;
    const BsMetalCompileStatus st = bs_metal_compile_pipeline_reflected(
        source, "custom", entry,
        MTLPipelineOptionBindingInfo | MTLPipelineOptionBufferTypeInfo,
        &pipe, &reflection, &err);
    if (st != BsMetalCompileOk || !pipe) {
        char what[192];
        if (st == BsMetalCompileBadSource) snprintf(what, sizeof(what), "failed compiling a custom Metal shader");
        else if (st == BsMetalCompileNoEntry) snprintf(what, sizeof(what), "custom Metal shader has no entry point %s", entry_name);
        else snprintf(what, sizeof(what), "failed creating the custom pipeline %s", entry_name);
        bs_err_set_ns(err_buf, err_cap, what, err);
        return bs_cu_fail(err_buf, err_cap, err_buf, true);
    }
    bool wants_src = false, hdr = false, wants_plate = false, wants_primary = false, scatter = false;
    unsigned volumeInputs = 0;
    MTLDataType src_type = MTLDataTypeNone;
    for (id<MTLBinding> b in reflection.bindings) {
        if (b.type == MTLBindingTypeTexture) {
            id<MTLTextureBinding> tex = (id<MTLTextureBinding>)b;
            if (b.index == BS_CU_PRIMARY) {
                if (tex.textureType != MTLTextureType2D || tex.textureDataType != MTLDataTypeFloat ||
                    tex.isDepthTexture || tex.arrayLength > 1 || b.access != MTLBindingAccessReadOnly)
                    return bs_cu_fail(err_buf, err_cap, "custom shader: texture(10) expects read-only texture2d<float>", true);
                wants_primary = true;
            } else if (tex.textureType == MTLTextureType3D)
                volumeInputs |= b.index < 2 ? 1u << b.index : 4u;
            else if (b.index == 1) wants_plate = true;
        }
        if (b.type != MTLBindingTypeBuffer) continue;
        if (b.index == 5 && field) scatter = true;
        id<MTLBufferBinding> buffer = (id<MTLBufferBinding>)b;
        MTLDataType type = buffer.bufferPointerType ? buffer.bufferPointerType.elementType : buffer.bufferDataType;
        if (b.index == 2) { wants_src = true; src_type = type; }
        if (b.index == 0) {
            hdr = type == MTLDataTypeHalf4;
            if (!hdr && type != MTLDataTypeUChar4 && type != MTLDataTypeUInt)
                return bs_cu_fail(err_buf, err_cap, "custom shader: expected device uchar4* (BGRA8) or half4* (linear RGBA16F)", true);
        }
    }
    if (wants_primary && (!hdr || wants_plate))
        return bs_cu_fail(err_buf, err_cap, "custom shader: texture(10) requires a half4 Scene3D pass; read color at buffer(2)", true);
    if (wants_src && (hdr ? src_type != MTLDataTypeHalf4 :
                      (src_type != MTLDataTypeUChar4 && src_type != MTLDataTypeUInt)))
        return bs_cu_fail(err_buf, err_cap, "custom shader: buffer(2) must match the output pixel format", true);
    BsVolume volume = {0};
    if (volumeInputs) {
        if (!hdr || volumeInputs != 3 || map_path.length || field || wants_plate)
            return bs_cu_fail(err_buf, err_cap, "volume: expected a linear plate with two 3D textures at slots 0 and 1", true);
        if (!volume_create(&volume, dev, source, entry, err_buf, err_cap))
            return bs_cu_fail(err_buf, err_cap, err_buf, true);
    }
    id<MTLTexture> map = nil;
    if (map_path.length) {
        NSURL *map_url = [NSURL fileURLWithPath:map_path];
        // Check header dimensions before decoding so oversized strips fail without allocating VRAM,
        // and stay aligned with Linux's 16384-per-axis cap on GPUs whose native limit is larger.
        CGImageSourceRef img_src = CGImageSourceCreateWithURL((__bridge CFURLRef)map_url, NULL);
        if (img_src) {
            NSDictionary *props = CFBridgingRelease(CGImageSourceCopyPropertiesAtIndex(img_src, 0, NULL));
            CFRelease(img_src);
            NSNumber *pw = props[(NSString *)kCGImagePropertyPixelWidth];
            NSNumber *ph = props[(NSString *)kCGImagePropertyPixelHeight];
            if (pw && ph) {
                const uint64_t w = pw.unsignedLongLongValue;
                const uint64_t h = ph.unsignedLongLongValue;
                if (!w || !h || w > BS_CU_MAP_MAX_SIDE || h > BS_CU_MAP_MAX_SIDE) {
                    return bs_cu_fail(err_buf, err_cap, "custom shader: data map dimensions exceed 16384", true);
                }
            }
        }
        MTKTextureLoader *loader = [[MTKTextureLoader alloc] initWithDevice:dev];
        map = [loader newTextureWithContentsOfURL:map_url
            options:@{MTKTextureLoaderOptionSRGB: @NO, MTKTextureLoaderOptionGenerateMipmaps: @YES}
            error:&err];
        if (!map) {
            bs_err_set_ns(err_buf, err_cap, "custom shader: cannot load data map", err);
            return bs_cu_fail(err_buf, err_cap, err_buf, true);
        }
        if (!map.width || !map.height || map.width > BS_CU_MAP_MAX_SIDE || map.height > BS_CU_MAP_MAX_SIDE) {
            return bs_cu_fail(err_buf, err_cap, "custom shader: data map dimensions exceed 16384", true);
        }
    }
    BsCustomSlot slot = { .hash = hash, .pipe = pipe, .src = src, .entry = entry,
        .wants_src = wants_src, .hdr = hdr, .planes = {.map = map}, .map_path = map_path,
        .wants_plate = wants_plate, .wants_primary = wants_primary, .volume = volume };
    if (field && field->view_bytes) {
        slot.view_data = [dev newBufferWithBytes:field->view_data length:field->view_bytes
                                           options:MTLResourceStorageModeShared];
        if (!slot.view_data) return bs_cu_fail(err_buf, err_cap, "field: could not stage the view", true);
    }
    if (field && !cu_bake(&slot, field, err_buf, err_cap)) return bs_cu_fail(err_buf, err_cap, err_buf, true);
    if (!bs_field_inputs(reflection,BsFieldView,&slot.planes,slot.view_data != nil,err_buf,err_cap))
        return bs_cu_fail(err_buf, err_cap, err_buf, true);
    if (scatter) {
        MTLComputePipelineReflection *scatter_info = nil;
        const BsMetalCompileStatus sst = field ? bs_metal_compile_pipeline_reflected(
            source, "custom-scatter", @"field_scatter",
            MTLPipelineOptionBindingInfo | MTLPipelineOptionBufferTypeInfo,
            &slot.scatter, &scatter_info, &err) : BsMetalCompileNoEntry;
        if (sst == BsMetalCompileNoEntry)
            return bs_cu_fail(err_buf, err_cap, "field: buffer(5) needs field_scatter", true);
        if (sst != BsMetalCompileOk || !slot.scatter) {
            bs_err_set_ns(err_buf, err_cap, "field_scatter", err);
            return bs_cu_fail(err_buf, err_cap, err_buf, true);
        }
        if (!bs_field_inputs(scatter_info,BsFieldScatter,&slot.planes,slot.view_data != nil,err_buf,err_cap))
            return bs_cu_fail(err_buf, err_cap, err_buf, true);
        NSUInteger bytes = (NSUInteger)field->width*field->height*sizeof(uint32_t);
        slot.deposits = [dev newBufferWithLength:bytes options:MTLResourceStorageModePrivate];
        if (!slot.deposits) return bs_cu_fail(err_buf, err_cap, "field: could not allocate scatter plane", true);
    }
    const uint64_t budget = cu_vram_budget(dev);
    if (cu_planes_bytes(&slot.planes) + cu_private_bytes(&slot) > 0) {
        id shared_key = slot.planes.map ?: (id)slot.planes.data;
        while (cu_vram_locked(&slot) > budget) {
            int victim = -1;
            for (uint32_t i = 0; i < BS_CU_MAX; ++i) {
                const BsCustomSlot *s = &g_cu_slots[i];
                if (!s->pipe) continue;
                id key = s->planes.map ?: (id)s->planes.data;
                const uint64_t freeable = cu_private_bytes(s)
                    + (key && key != shared_key ? cu_planes_bytes(&s->planes) : 0);
                if (freeable && (victim < 0 || s->stamp < g_cu_slots[victim].stamp)) victim = (int)i;
            }
            if (victim < 0) break;
            cu_evict_locked((uint32_t)victim);
        }
    }
    int empty = -1, lru = 0;
    for (uint32_t i = 0; i < BS_CU_MAX; ++i) {
        if (!g_cu_slots[i].pipe) {
            if (empty < 0 || g_cu_slots[i].gen < g_cu_slots[empty].gen) empty = (int)i;
        } else if (g_cu_slots[i].stamp < g_cu_slots[lru].stamp) {
            lru = (int)i;
        }
    }
    const uint32_t at = empty >= 0 ? (uint32_t)empty : (uint32_t)lru;
    if (empty < 0) cu_evict_locked(at);
    const uint64_t next_handle = (uint64_t)g_cu_slots[at].gen * BS_CU_MAX + at + 1u;
    if (next_handle > BS_CU_HANDLE_MAX)
        return bs_cu_fail(err_buf, err_cap, "custom shader: pipeline handle generation exhausted", true);
    slot.gen = g_cu_slots[at].gen;
    slot.handle = (uint32_t)next_handle;
    slot.stamp = ++g_cu_tick;
    g_cu_slots[at] = slot;
    pthread_mutex_unlock(&g_cu_mu);
    return slot.handle;
}

#pragma GCC visibility pop
