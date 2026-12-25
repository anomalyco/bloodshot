// Canvas-local resources. The offscreen flush waits for its command buffer before
// another layer can reuse the buffers. Only the index count lives for one flush.
#ifndef BLOODSHOT_PUPPET_INTERNAL_H
#define BLOODSHOT_PUPPET_INTERNAL_H

#import "metal_shared.h"

typedef struct {
    id<MTLBuffer> vertices, indices;
    id<MTLTexture> output;
    uint32_t count;
} BsPuppet;

bool bs_puppet_upload(BsPuppet *pass, const float *xyuv, uint64_t vertices,
                      const uint32_t *indices, uint64_t count, char *err, size_t cap);
id<MTLTexture> bs_puppet_encode(BsPuppet *pass, id<MTLCommandBuffer> cb, id<MTLTexture> src,
                                float scale, char *err, size_t cap);

#endif
