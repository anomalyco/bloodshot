// One canvas flush's instance slices. The canvas mutex covers both upload and encoding;
// pkg/ui's offscreen flush waits for completion before the next flush reuses the buffer.
#ifndef BLOODSHOT_PARTICLE_INTERNAL_H
#define BLOODSHOT_PARTICLE_INTERNAL_H

#import "metal_shared.h"
#include <stddef.h>

// Mirrors PARTICLE_MAX_DRAWS and PARTICLE_MAX_INSTANCES in src/particles/draw.blood.
enum { BS_PARTICLE_DRAWS = 64, BS_PARTICLE_INSTANCES = 1048576, BS_PARTICLE_SPANS = 16 };

// One ParticleGpuPacket, copied by value; no Blood pointer survives the arm call.
typedef struct {
    uint64_t seed, first, elapsed, life, shorten, birth0;
    uint32_t rate, burst, count, remainder;
    float values[48];
    uint64_t spans, sample_ns, starts[BS_PARTICLE_SPANS];
    float plane[4], variation[4], fields[8 * BS_PARTICLE_SPANS];
} BsParticleEmitter;
static_assert(offsetof(BsParticleEmitter, spans) == 256, "legacy Metal Emitter ABI");
static_assert(sizeof(BsParticleEmitter) == 944, "ParticleGpuPacket ABI");

typedef struct {
    uint32_t first, count, additive, total;
    float camera[5], streak_s;
    BsParticleEmitter emitter; // count == 0: read CPU instances instead
} BsParticleDraw;

typedef struct {
    id<MTLBuffer> instances;
    id<MTLBuffer> forced; // private scratch for multi-span forced compute pre-pass
    uint32_t count;
    BsParticleDraw draws[BS_PARTICLE_DRAWS];
} BsParticles;

bool bs_particles_upload(BsParticles *pass, const void *instances, uint64_t count,
                         const float *camera, uint64_t camera_len, float streak_s,
                         uint32_t additive, uint64_t capacity, const BsParticleEmitter *emitter,
                         uint64_t emitter_count, char *err, size_t cap);
bool bs_particles_encode(BsParticles *pass, id<MTLCommandBuffer> cb, id<MTLTexture> target,
                         float scale, char *err, size_t cap);

#endif
