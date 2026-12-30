// Two independently clocked recordings for a field. The second recurrence
// can read all observations of the first. Neither can read a presentation.
#ifndef BLOODSHOT_FIELD_HISTORY_INTERNAL_H
#define BLOODSHOT_FIELD_HISTORY_INTERNAL_H
#import "metal_shared.h"

typedef struct { uint32_t width, height, count, steps; } BsHistory;
typedef struct { BsHistory primary, detail; } BsFieldLayout;

typedef struct {
    id<MTLTexture> map, cover, derived, gather;
    id<MTLBuffer> data, index;
    id<MTLTexture> history, tracer, detail;
} BsFieldPlanes;

enum {
    BsFkSeed = 0,
    BsFkCover,
    BsFkDerive,
    BsFkGather,
    BsFkStep,
    BsFkDetail,
    BsFkIndex,
    BsFkCount,
};

typedef struct {
    id<MTLComputePipelineState> pipe;
    MTLComputePipelineReflection *bindings;
} BsFieldKernel;

typedef struct {
    BsFieldKernel k[BsFkCount];
} BsFieldKernels;

typedef enum { BsFieldModel, BsFieldIndex, BsFieldScatter, BsFieldView } BsFieldStage;
bool bs_field_inputs(MTLComputePipelineReflection *reflection, BsFieldStage stage,
                     const BsFieldPlanes *s, bool has_view, char *err_buf, size_t err_cap);
bool bs_field_layout(BsFieldLayout *layout, const uint32_t *series, uint64_t size);
bool bs_field_record(BsFieldPlanes *planes, BsFieldLayout layout, const BsFieldKernels *kernels,
                     char *err_buf, size_t err_cap);
void bs_field_bind(id<MTLComputeCommandEncoder> encoder, const BsFieldPlanes *planes);
#endif
