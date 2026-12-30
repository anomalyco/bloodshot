// Record a field once, outside the presentation command buffers. Texture
// bindings for the two recurrences and their views: src/gpu/field.blood.
#import "field_history_internal.h"

#pragma GCC visibility push(hidden)

static bool valid_clock(BsHistory h) {
    uint64_t pixels = (uint64_t)h.width*h.height;
    return pixels > 0 && h.width <= 8192 && h.height <= 8192 && pixels <= (1u<<23)
        && h.count >= 2 && h.count <= 2048 && h.steps && h.steps <= 4096
        && pixels*h.count <= (1u<<28) && (h.count-1)*h.steps <= 65536;
}

bool bs_field_layout(BsFieldLayout *layout, const uint32_t *series, uint64_t size) {
    if (!series || size != 8) return false;
    const BsHistory a = {series[0],series[1],series[2],series[3]};
    const BsHistory b = {series[4],series[5],series[6],series[7]};
    if ((a.width || a.height || a.count || a.steps) && !valid_clock(a)) return false;
    if ((b.width || b.height || b.count || b.steps) && (!a.count || !valid_clock(b))) return false;
    *layout = (BsFieldLayout){a,b};
    return true;
}

// Texture and buffer numbers are separate namespaces. Reflection checks
// actual entry points, never substrings of the assembled Metal source.
static const char *binding_error(id<MTLBinding> b, BsFieldStage stage,
                                  const BsFieldPlanes *s, bool has_view) {
    const bool presentation = stage == BsFieldScatter || stage == BsFieldView;
    if (b.type == MTLBindingTypeBuffer) {
        if (b.index == 7) {
            if (!presentation || !has_view) return "field: buffer(7) requires a view with view_input";
            id<MTLBufferBinding> arg = (id<MTLBufferBinding>)b;
            MTLDataType type = arg.bufferPointerType ? arg.bufferPointerType.elementType : arg.bufferDataType;
            if (type != MTLDataTypeFloat) return "field: buffer(7) expects device const float*";
        }
        if (b.index == 6 && stage != BsFieldIndex && (!presentation || !s->index))
            return "field: buffer(6) needs field_index";
        if (b.index == 5 && !presentation) return "field: buffer(5) is an exposure deposit";
        if ((b.index == 3 || b.index == 7 || (b.index == 6 && presentation) ||
             (b.index == 5 && stage == BsFieldView)) && b.access != MTLBindingAccessReadOnly)
            return "field: input buffers must be read-only";
    }
    if (b.type != MTLBindingTypeTexture || stage == BsFieldModel) return NULL;
    if (b.access != MTLBindingAccessReadOnly) return "field: recorded textures must be read-only";
    if (b.index == 2 && !s->derived) return "field: texture(2) needs field_derive";
    if (b.index == 3 && !s->history) return "field: texture(3) needs a history";
    if (b.index == 6 && !s->gather) return "field: texture(6) needs field_gather";
    if (b.index == 7 && !s->cover) return "field: texture(7) needs field_cover";
    if (b.index == 8 && !s->tracer) return "field: texture(8) needs a tracer in field_step";
    if (b.index == 9 && !s->detail) return "field: texture(9) needs field_detail";
    return NULL;
}

bool bs_field_inputs(MTLComputePipelineReflection *reflection, BsFieldStage stage,
                     const BsFieldPlanes *s, bool has_view, char *err_buf, size_t err_cap) {
    if (!reflection) {
        bs_err_set(err_buf,err_cap,"field: missing pipeline reflection");
        return false;
    }
    for (id<MTLBinding> b in reflection.bindings) {
        const char *why = binding_error(b,stage,s,has_view);
        if (why) { bs_err_set(err_buf,err_cap,why); return false; }
    }
    return true;
}

void bs_field_bind(id<MTLComputeCommandEncoder> ce, const BsFieldPlanes *s) {
    if (s->map) [ce setTexture:s->map atIndex:0];
    if (s->cover) [ce setTexture:s->cover atIndex:7];
    if (s->derived) [ce setTexture:s->derived atIndex:2];
    if (s->history) [ce setTexture:s->history atIndex:3];
    if (s->tracer) [ce setTexture:s->tracer atIndex:8];
    if (s->detail) [ce setTexture:s->detail atIndex:9];
    if (s->gather) [ce setTexture:s->gather atIndex:6];
    if (s->data) [ce setBuffer:s->data offset:0 atIndex:3];
    if (s->index) [ce setBuffer:s->index offset:0 atIndex:6];
}

static bool record(BsFieldPlanes *s, BsHistory h, const BsFieldKernel *fk, bool detail,
                   char *err_buf, size_t err_cap) {
    id<MTLDevice> dev = bs_metal_device();
    NSString *name = detail ? @"field_detail" : @"field_step";
    id<MTLComputePipelineState> pipe = fk->pipe;
    MTLComputePipelineReflection *bindings = fk->bindings;
    if (!pipe) {
        bs_err_set_ns(err_buf,err_cap,name.UTF8String,nil);
        return false;
    }
    if (!bs_field_inputs(bindings,BsFieldModel,s,false,err_buf,err_cap)) return false;
    MTLTextureUsage usage = MTLTextureUsageShaderRead | MTLTextureUsageShaderWrite;
    MTLPixelFormat format = detail ? MTLPixelFormatRG16Float : MTLPixelFormatRGBA16Float;
    MTLTextureDescriptor *d = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:format
        width:h.width height:h.height mipmapped:NO];
    d.textureType = MTLTextureType2DArray;
    d.arrayLength = h.count;
    d.storageMode = MTLStorageModePrivate;
    d.usage = usage;
    id<MTLTexture> tape = [dev newTextureWithDescriptor:d];
    if (detail) s->detail = tape;
    else s->history = tape;
    // A tracer is an output of the primary recurrence, an optional input
    // to the second. Allocate on the model's request, never the view's.
    for (id<MTLBinding> item in bindings.bindings) {
        if (item.type != MTLBindingTypeTexture) continue;
        if (item.index == 8 && !detail) {
            d.pixelFormat = MTLPixelFormatR16Float;
            s->tracer = [dev newTextureWithDescriptor:d];
        }
        if ((item.index == 8 && !s->tracer) || (item.index == 9 && !s->detail)) {
            bs_err_set(err_buf,err_cap,"field: missing recording for this step");
            return false;
        }
    }
    id<MTLTexture> a = bs_metal_texture(MTLPixelFormatRGBA32Float,h.width,h.height,usage,1);
    id<MTLTexture> b = bs_metal_texture(MTLPixelFormatRGBA32Float,h.width,h.height,usage,1);
    if (!tape || !a || !b) {
        bs_err_set(err_buf,err_cap,"field: could not allocate the simulation or its history");
        return false;
    }
    uint32_t last = (h.count-1)*h.steps;
    // One serial compute encoder per 128-step chunk: a, b, and tape are
    // default-hazard-tracked private textures, so Metal orders each dispatch
    // after the previous write. Pipeline up to 4 chunks in flight on the same
    // queue to keep each command buffer watchdog-safe without per-chunk stalls.
    enum { MaxInflight = 4 };
    id<MTLCommandBuffer> inflight[MaxInflight] = {};
    unsigned head = 0, pending = 0;
    bool ok = true;
    const MTLSize grid = MTLSizeMake(h.width,h.height,1);
    const MTLSize group = MTLSizeMake(16,16,1);
    for (uint32_t start = 0; ok && start <= last; start += 128) @autoreleasepool {
        if (pending == MaxInflight) {
            id<MTLCommandBuffer> oldest = inflight[head];
            inflight[head] = nil;
            head = (head + 1u) % MaxInflight;
            --pending;
            if (!bs_metal_wait(oldest,"field simulation failed",err_buf,err_cap)) { ok = false; break; }
        }
        id<MTLCommandBuffer> cb = [bs_metal_queue() commandBuffer];
        id<MTLComputeCommandEncoder> ce = bs_metal_compute(cb,name.UTF8String,err_buf,err_cap);
        if (!ce) { ok = false; break; }
        [ce setComputePipelineState:pipe];
        bs_field_bind(ce,s);
        for (uint32_t k = start; k < start+128 && k <= last; ++k) {
            [ce setTexture:k&1 ? b : a atIndex:4];
            [ce setTexture:k&1 ? a : b atIndex:5];
            const uint32_t tick[] = {k,h.steps,h.count,k%h.steps ? UINT32_MAX : k/h.steps};
            [ce setBytes:tick length:sizeof(tick) atIndex:4];
            [ce dispatchThreads:grid threadsPerThreadgroup:group];
        }
        [ce endEncoding];
        [cb commit];
        inflight[(head + pending) % MaxInflight] = cb;
        ++pending;
    }
    while (pending > 0u) {
        id<MTLCommandBuffer> oldest = inflight[head];
        inflight[head] = nil;
        head = (head + 1u) % MaxInflight;
        --pending;
        if (!bs_metal_wait(oldest,"field simulation failed",ok ? err_buf : NULL,ok ? err_cap : 0u))
            ok = false;
    }
    return ok;
}

// Optional acceleration data for random-access views. A model can derive
// two words per input word from the finished planes, once per shared bake.
static bool make_index(BsFieldPlanes *s, const BsFieldKernel *fk, char *err_buf, size_t err_cap) {
    if (!fk->pipe) return true;
    id<MTLDevice> dev = bs_metal_device();
    id<MTLComputePipelineState> pipe = fk->pipe;
    MTLComputePipelineReflection *bindings = fk->bindings;
    if (!bs_field_inputs(bindings,BsFieldIndex,s,false,err_buf,err_cap)) return false;
    id<MTLBuffer> table = [dev newBufferWithLength:2*s->data.length options:MTLResourceStorageModePrivate];
    if (!table) {
        bs_err_set(err_buf,err_cap,"field: could not allocate the model index");
        return false;
    }
    id<MTLCommandBuffer> cb = [bs_metal_queue() commandBuffer];
    id<MTLComputeCommandEncoder> ce = bs_metal_compute(cb,"field_index",err_buf,err_cap);
    if (!ce) return false;
    [ce setComputePipelineState:pipe];
    bs_field_bind(ce,s);
    [ce setBuffer:table offset:0 atIndex:6];
    [ce dispatchThreads:MTLSizeMake(s->data.length/sizeof(float),1,1) threadsPerThreadgroup:MTLSizeMake(64,1,1)];
    [ce endEncoding];
    if (!bs_metal_finish(cb,"field_index failed",err_buf,err_cap)) return false;
    s->index = table;
    return true;
}

bool bs_field_record(BsFieldPlanes *s, BsFieldLayout clocks, const BsFieldKernels *kernels,
                     char *err_buf, size_t err_cap) {
    if (clocks.primary.count && !record(s,clocks.primary,&kernels->k[BsFkStep],false,err_buf,err_cap)) return false;
    if (clocks.detail.count && !record(s,clocks.detail,&kernels->k[BsFkDetail],true,err_buf,err_cap)) return false;
    return make_index(s,&kernels->k[BsFkIndex],err_buf,err_cap);
}

#pragma GCC visibility pop
