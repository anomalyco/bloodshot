// Shared slot-cache and solver entry points between pathtrace_plume_mac.m
// (fluid simulation, checkpoints, exposure) and pathtrace_plume_distill_mac.m
// (scene distillation, multi-plume packing, encoder binding).
#pragma once
#import "plume_internal.h"

#pragma GCC visibility push(hidden)

enum { BsPlumeTickHz = 60, BsPlumeAnchors = 8 };
static const float bs_plume_vent_drag = .216f;

typedef struct { id<MTLTexture> flow, gas, skin, restA, restB, ash; } BsPlumeState;
typedef struct {
    id<MTLTexture> shape, meshVel, volume, scatter, rest36[4];
    BsMovingObbSet moving;
    id<MTLBuffer> lights;
    NSData *identity;
    int solved;
    unsigned solverFlags, renderMode;
    float viscosity;
    BsAetherUni aetherUni;
    uint8_t lightIgnore[8];
    uint32_t lightObj[8];
    BsPlumeState state[2], anchor[BsPlumeAnchors], hold[2];
    int keyTick[BsPlumeAnchors], holdTick;
    uint64_t lastUsed;
    bool usedThisFrame;
} BsPlumeSlot;

void bs_plume_begin_frame(void);
void bs_plume_slot_forget(unsigned idx);
BsPlumeSlot *bs_plume_acquire_slot(NSData *key, unsigned sflags, unsigned *outIdx, bool *hit);
bool bs_plume_ready(char *err, size_t cap);
MTLSize bs_plume_cell_count(const BsFireBox *s);
bool bs_plume_ensure_scratch(MTLSize n, char *err, size_t cap);
bool bs_plume_storage(BsPlumeSlot *sl, const BsFireBox *s, char *err, size_t cap);
void bs_plume_capture_steam_scratch(id<MTLTexture> __strong out[6]);
void bs_plume_release_rest36(BsPlumeSlot *sl);
bool bs_plume_acquire_rest36(BsPlumeSlot *sl, MTLSize n, bool sameEndpoint,
                             id<MTLTexture> __strong out[6], char *err, size_t cap);
bool bs_plume_expose(BsTrace *frame, BsPlumeSlot *sl, bool updateLeaves,
                     id<MTLBuffer> vertices, id<MTLBuffer> indices,
                     BsFireBox box, float age, float shutter,
                     float loopPeriod, float loopBlend, char *err, size_t cap);

#pragma GCC visibility pop
