// Single-exposure Scene3D validation and camera, instance, and light packing.
// Reads the active packed mesh bank owned by pathtrace_mac.m.
#import "pathtrace_frame_internal.h"
#import <simd/simd.h>
#include <math.h>
#include <string.h>

#pragma GCC visibility push(hidden)

typedef BsObject Object;

static inline id<MTLBuffer> shared(const void *src, NSUInteger n) { return bs_trace_shared(src, n); }
static inline bool error(char *err, size_t cap, const char *msg) { return bs_trace_err(err, cap, msg); }

// A fixed placement in a moving TLAS needs one key, even when its mesh
// deforms. Two identical keys still cost an interpolation during traversal.
static uint32_t transform_keys(float mode) {
    if (mode == BS_MOTION_SRT) return BS_MOTION_SRT_KEYS;
    return mode == BS_MOTION_STATIC ? 1u : 2u;
}

static double det3_d(simd_double3 x, simd_double3 y, simd_double3 z) {
    return simd_dot(x, simd_cross(y, z));
}

// Reject any moving basis whose linear shutter interpolation det(A + t*(B - A)) flips sign
// or drops below 1e-12 anywhere in t in [0, 1], matching src/linux/trace/scene.c:invertible.
static bool motion_basis_invertible(simd_float3x3 a_f, simd_float3x3 b_f) {
    const simd_double3 ax = simd_double(a_f.columns[0]), ay = simd_double(a_f.columns[1]), az = simd_double(a_f.columns[2]);
    const simd_double3 bx = simd_double(b_f.columns[0]), by = simd_double(b_f.columns[1]), bz = simd_double(b_f.columns[2]);
    const simd_double3 dx = bx - ax, dy = by - ay, dz = bz - az;
    const double f = det3_d(ax, ay, az), end = det3_d(bx, by, bz);
    if (!(fabs(f) > 1e-12 && fabs(end) > 1e-12 && f * end > 0.0 && isfinite(f + end))) return false;
    const double r = det3_d(dx, dy, dz);
    const double p = det3_d(dx, ay, az) + det3_d(ax, dy, az) + det3_d(ax, ay, dz);
    const double q = end - f - r - p;
    double roots[2];
    int nroots = 0;
    if (fabs(r) > 1e-18) {
        const double disc = q * q - 3.0 * r * p;
        if (disc >= 0.0) {
            const double s = sqrt(disc);
            const double t1 = (-q - copysign(s, q)) / (3.0 * r);
            roots[nroots++] = t1;
            if (fabs(t1) > 1e-18) roots[nroots++] = p / (3.0 * r * t1);
            else if (fabs(q) > 1e-18) roots[nroots++] = -2.0 * q / (3.0 * r);
        }
    } else if (fabs(q) > 1e-18) {
        roots[nroots++] = -p / (2.0 * q);
    }
    for (int i = 0; i < nroots; ++i) {
        const double t = roots[i];
        if (t > 0.0 && t < 1.0) {
            const double det = f + t * (p + t * (q + t * r));
            if (!(det * f > 0.0 && fabs(det) > 1e-12)) return false;
        }
    }
    return true;
}

// Upper bound on how much a 3x3 instance basis can stretch triangle aspect
// ratio L / h (sigma_max / sigma_min). Orthogonal bases ignore zero-extent
// local axes so thin/flat panels scaled along their normal stay unpenalized;
// sheared bases use sigma_max <= ||M||_F and sigma_min >= 2|det| / ||M||_F^2.
static inline float basis_scale_ratio(simd_float3 x, simd_float3 y, simd_float3 z, simd_float3 half) {
    const float sx = simd_length(x), sy = simd_length(y), sz = simd_length(z);
    const float prod = sx * sy * sz;
    if (!(prod > 0.f) || !isfinite(prod)) return INFINITY;
    const float det = fabsf(simd_dot(x, simd_cross(y, z)));
    if (det < 0.999f * prod) {
        const float f2 = sx * sx + sy * sy + sz * sz;
        return det > 0.f ? (f2 * sqrtf(f2)) / (2.f * det) : INFINITY;
    }
    float hi = 0.f, lo = INFINITY;
    if (half.x > 0.f) { hi = fmaxf(hi, sx); lo = fminf(lo, sx); }
    if (half.y > 0.f) { hi = fmaxf(hi, sy); lo = fminf(lo, sy); }
    if (half.z > 0.f) { hi = fmaxf(hi, sz); lo = fminf(lo, sz); }
    return (hi > 0.f && isfinite(lo) && lo > 0.f) ? hi / lo : 1.f;
}

bool bs_trace_exposure(BsTrace *frame,const float *p,NSUInteger np,char *err,size_t cap) {
    frame->active = false;
    frame->lightTree = nil;
    frame->mergeCount=0;
    frame->mergePatches=nil;
    frame->mergeRest=nil;
    const BsTraceBank bank = bs_trace_bank();
    NSData *slots = bs_trace_bank_slots();
    const uint32_t *s=bank.ranges.bytes, *map=slots.bytes;
    NSUInteger meshCount=bank.ranges.length/16;
    for (NSUInteger k = 0; k < np; ++k)
        if (!isfinite(p[k])) return error(err, cap, "non-finite Scene3D parameter");
    if (p[BS_CAM_TAN_HALF_FOV] <= 0 || p[BS_CAM_FOCUS] <= 0 || p[BS_CAM_LENS_RADIUS] < 0 ||
        p[BS_CAM_SPP] < 1 || p[BS_CAM_SPP] > 1024 || p[BS_CAM_BOUNCES] < 1 || p[BS_CAM_BOUNCES] > 32 ||
        p[BS_CAM_DENOISE_PASSES] < 0 || p[BS_CAM_DENOISE_PASSES] > 6 || p[BS_CAM_EXPOSURE] < 0 || p[BS_CAM_FIREFLY_LIMIT] < 0 ||
        p[BS_CAM_IN_EDGE_SPP] < 0 || p[BS_CAM_IN_EDGE_SPP] > 1024 || floorf(p[BS_CAM_IN_EDGE_SPP]) != p[BS_CAM_IN_EDGE_SPP] ||
        p[BS_CAM_OPAQUE_SPP] < 0 || p[BS_CAM_OPAQUE_SPP] > 1024 || p[BS_CAM_OPAQUE_SPP] != floorf(p[BS_CAM_OPAQUE_SPP]) ||
        p[BS_CAM_MIN_SPP] < 1 || p[BS_CAM_MIN_SPP] > 1024 || p[BS_CAM_PHI_N] <= 0 || p[BS_CAM_PHI_Z] <= 0 ||
        p[BS_CAM_ADAPTIVE_ERROR] < 0 || p[BS_CAM_IN_FILTER_GLOSSY] < 0 || p[BS_CAM_IN_FILTER_GLOSSY] > 10 || p[BS_CAM_DOME_POWER] <= 0 ||
        p[BS_CAM_AIR_SIGMA_S] < 0 || p[BS_CAM_AIR_SIGMA_A] < 0 || fabsf(p[BS_CAM_AIR_G]) >= 1 || p[BS_CAM_AIR_DISTANCE] <= 0 ||
        p[BS_CAM_AIR_STEPS] < 1 || p[BS_CAM_AIR_STEPS] > 256 || p[BS_CAM_AIR_VARIATION] < 0 ||
            p[BS_CAM_AIR_VARIATION] > 1 || p[BS_CAM_AIR_FREQUENCY] <= 0 ||
        p[BS_CAM_HDRI_STRENGTH] < 0 || p[BS_CAM_HDRI_PROB] <= 0 || p[BS_CAM_HDRI_PROB] >= 1 ||
        p[BS_CAM_DI_CANDIDATES] < 0 || p[BS_CAM_DI_CANDIDATES] > 64 || p[BS_CAM_DI_NEIGHBOURS] < 0 || p[BS_CAM_DI_NEIGHBOURS] > 8 ||
        p[BS_CAM_PHOTONS] < 0 || p[BS_CAM_PHOTONS] > (1<<25) || p[BS_CAM_CLOSE_TAN_HALF_FOV] < 0 ||
            p[BS_CAM_CLOSE_FOCUS] <= 0 || p[BS_CAM_CLOSE_LENS_RADIUS] < 0 ||
        (p[BS_CAM_CLOSE_TAN_HALF_FOV] > 0 && p[BS_CAM_CLOSE_EYE_X] == p[BS_CAM_CLOSE_TARGET_X] &&
            p[BS_CAM_CLOSE_EYE_Y] == p[BS_CAM_CLOSE_TARGET_Y] && p[BS_CAM_CLOSE_EYE_Z] == p[BS_CAM_CLOSE_TARGET_Z]) ||
        (p[BS_CAM_EYE_X] == p[BS_CAM_TARGET_X] && p[BS_CAM_EYE_Y] == p[BS_CAM_TARGET_Y] && p[BS_CAM_EYE_Z] == p[BS_CAM_TARGET_Z]))
        return error(err, cap, "invalid Scene3D camera or trace settings");
    if (p[BS_CAM_SAMPLE_TICK]<0 || p[BS_CAM_SAMPLE_TICK]>16777215 || floorf(p[BS_CAM_SAMPLE_TICK])!=p[BS_CAM_SAMPLE_TICK] ||
        p[BS_CAM_EDGE_BUDGET]<0 || p[BS_CAM_EDGE_BUDGET]>1024 || floorf(p[BS_CAM_EDGE_BUDGET])!=p[BS_CAM_EDGE_BUDGET] ||
        p[BS_CAM_HISTORY_COUNT]<0 || p[BS_CAM_HISTORY_COUNT]>BsMaxHistory+1 || floorf(p[BS_CAM_HISTORY_COUNT])!=p[BS_CAM_HISTORY_COUNT] ||
        (p[BS_CAM_HISTORY_COUNT]>0 &&
            (p[BS_CAM_DENOISE_PASSES]<1 || p[BS_CAM_DENOISE_PASSES]>6 ||
            floorf(p[BS_CAM_DENOISE_PASSES])!=p[BS_CAM_DENOISE_PASSES] || p[BS_CAM_TEMPORAL_GAMMA]<=0 || p[BS_CAM_TEMPORAL_GAMMA]>8)) ||
        p[BS_CAM_HISTORY_EXTRA]>p[BS_CAM_SAMPLE_TICK] || (p[BS_CAM_HISTORY_EXTRA]>0 && p[BS_CAM_HISTORY_EXTRA]>=p[BS_CAM_HISTORY_COUNT]))
        return error(err,cap,"invalid Scene3D temporal settings (1-6 spatial passes, 0-12 prior ticks)");
    if (p[BS_CAM_AIR_BOX_ENABLED] && (p[BS_CAM_AIR_BOX_HX]<=0 || p[BS_CAM_AIR_BOX_HY]<=0 || p[BS_CAM_AIR_BOX_HZ]<=0 ||
        p[BS_CAM_AIR_BOX_FEATHER]<0 || p[BS_CAM_AIR_BOX_FEATHER]>1))
        return error(err,cap,"invalid Scene3D air box extents or feather");
    if (p[BS_CAM_PROBE_ITERS] < 0 || p[BS_CAM_PROBE_ITERS] > 4 || floorf(p[BS_CAM_PROBE_ITERS]) != p[BS_CAM_PROBE_ITERS] ||
        (p[BS_CAM_PROBE_ITERS] && p[BS_CAM_PROBE_SPACING] <= 0))
        return error(err,cap,"invalid Scene3D probe iterations or spacing");
    if (p[BS_CAM_PROBE_ITERS]) for (unsigned j=BS_CAM_PROBE_W;j<=BS_CAM_PROBE_D;++j)
        if (p[j] < 2 || p[j] > 64 || p[j] != floorf(p[j]))
            return error(err,cap,"invalid Scene3D probe grid extent");
    const uint32_t *dome=p[BS_CAM_HDRI_SOURCE]>0 ? bs_map_record(p[BS_CAM_HDRI_SOURCE]) : NULL;
    if (p[BS_CAM_HDRI_SOURCE] && p[BS_CAM_HDRI_SOURCE]!=-2 && p[BS_CAM_HDRI_SOURCE]!=-1 && (!dome || !dome[0] || dome[0]>16384))
        return error(err,cap,"invalid Scene3D environment index");
    NSUInteger count = (np-BsCameraFloats)/BsInstanceFloats, lights = 0;
    // Vertex poses and instance transforms vary independently.
    frame->deforming = false;
    frame->hasGroom = false;
    frame->groomStaticToken = 0;
    frame->movingGroomIndexBytes = 0;
    const BsMeshMeta *metas = bank.meshMeta.bytes;
    const NSUInteger metaCount = bank.meshMeta.length / sizeof(BsMeshMeta);
    bool pyro=false,leaf=false,hasTwoPose=false;
    NSUInteger pockets=0, solids=0;
    frame->localLight=(simd_float4){0};
    frame->extra.fog0=(simd_float4){0};
    frame->extra.fog1=(simd_float4){0};
    frame->extra.fog2=simd_make_float4(0.f,0.f,p[BS_CAM_IN_FILTER_GLOSSY],0.f);
    frame->extra.pupil=simd_make_float4(0,1,0,0);
    frame->extra.fog3=simd_make_float4(0.f,0.f,0.f,0.02f);
    frame->extra.fog4=(simd_float4){0};
    frame->extra.air0=(simd_float4){0};
    frame->extra.air1=(simd_float4){0};
    frame->extra.envCam=simd_make_float4(1.f,1.f,1.f,0.f);
    simd_float2 shift={0};
    bool hasFog=false, hasLens=false;
    for (NSUInteger k=0;k<count;++k) {
        const float *q=p+BsCameraFloats+k*BsInstanceFloats;
        if (q[BS_DRAW_KIND_SLOT]==BS_DRAW_LENS) {
            const float *ctl=q+BS_DRAW_CTL_OFFSET;
            if (hasLens || ctl[0]<0 || ctl[0]>1.5f || ctl[1]<1 || ctl[1]>4 ||
                fabsf(ctl[2])>1.4f || fabsf(ctl[3])>1.4f || !(fabsf(ctl[4]) <= 16.0f) || !(fabsf(ctl[5]) <= 16.0f))
                return error(err,cap,"invalid Scene3D lens settings");
            hasLens=true;
            frame->extra.pupil=simd_make_float4(ctl[0],1.f/ctl[1],tanf(ctl[3]),tanf(ctl[2]));
            shift=simd_make_float2(ctl[4],ctl[5]);
            continue;
        }
        if (q[BS_DRAW_KIND_SLOT]!=BS_DRAW_FOG && q[BS_DRAW_MESH_SLOT]>=0 && q[BS_DRAW_MESH_SLOT]<meshCount &&
            !bs_trace_is_field(q[BS_DRAW_KIND_SLOT], q[BS_DRAW_CTL_OFFSET+7]) && (s[4*(NSUInteger)q[BS_DRAW_MESH_SLOT]+1]&BsTwoPoses)) {
            const NSUInteger mm = (NSUInteger)q[BS_DRAW_MESH_SLOT];
            hasTwoPose = true;
            if (mm >= metaCount || !metas[mm].staticPair) frame->deforming = true;
        }
        if (q[BS_DRAW_KIND_SLOT]!=BS_DRAW_FOG && q[BS_DRAW_MESH_SLOT]>=0 && q[BS_DRAW_MESH_SLOT]<meshCount && (s[4*(NSUInteger)q[BS_DRAW_MESH_SLOT]+1]&BsGroom)) {
            if (q[BS_DRAW_KIND_SLOT]!=BS_DRAW_INSTANCE || q[BsCloseOffset+3]!=0)
                return error(err,cap,"Scene3D groom requires a non-burning surface");
            const NSUInteger gm = (NSUInteger)q[BS_DRAW_MESH_SLOT];
            frame->hasGroom = true;
            if (!bs_groom_is_static((const float *)bank.vertices.contents + (NSUInteger)s[4*gm]*8u,
                                    s[4*gm+1] & BsCountMask, s[4*gm+3]))
                frame->deforming = true;
        }
        if (q[BS_DRAW_KIND_SLOT]==BS_DRAW_MIST) ++pockets;
        if (q[BS_DRAW_KIND_SLOT]==BS_DRAW_CONTACT_SHADOWS) {
            if (frame->localLight.x!=0 || q[BS_DRAW_CTL_OFFSET]<=0 || q[BS_DRAW_CTL_OFFSET+1]<0 || q[BS_DRAW_CTL_OFFSET+1]>1)
                return error(err,cap,"Scene3D needs one positive contact range and strength in 0..1");
            frame->localLight.xy=simd_make_float2(q[BS_DRAW_CTL_OFFSET],q[BS_DRAW_CTL_OFFSET+1]);
        }
        if (q[BS_DRAW_KIND_SLOT]==BS_DRAW_FOG) {
            const float *ctl=q+BS_DRAW_CTL_OFFSET;
            float skyDist=q[BS_FOG_SKY_DISTANCE_M], skyBlend=q[BS_FOG_SKY_BLEND];
            float fogVar=q[BS_FOG_VARIATION], fogFreq=q[BS_FOG_FREQUENCY];
            float fogTime=q[BS_FOG_TIME_S], fogLoop=q[BS_FOG_LOOP_HZ], fogMax=q[BS_FOG_MAX_DISTANCE_M];
            if (hasFog || !(ctl[0]>=0) || !(ctl[1]>=0) || !isfinite(ctl[2]) || !(ctl[3]>=0) || !(ctl[4]>=0) ||
                !(ctl[7]>=0 && ctl[7]<=1) || !(fabsf(q[38])<1) || !(q[20]>=0) || !(q[21]>=0) || !(q[22]>=0) ||
                !isfinite(skyDist) || skyDist<0 || !isfinite(skyBlend) || skyBlend<0 || skyBlend>1 ||
                !isfinite(fogVar) || fogVar<0 || fogVar>1 || !isfinite(fogFreq) || fogFreq<=0 ||
                !isfinite(fogTime) || !isfinite(fogLoop) || fogLoop<0 || !isfinite(fogMax) || fogMax<0)
                return error(err,cap,"invalid Scene3D fog settings");
            float lobeG=q[BS_FOG_AIR_LOBE_G], lobeW=q[BS_FOG_AIR_LOBE_WEIGHT];
            float airFall=q[BS_FOG_AIR_HEIGHT_FALLOFF], airBase=q[BS_FOG_AIR_BASE_Y];
            float airLoop=q[BS_FOG_AIR_LOOP_HZ], airFirefly=q[BS_FOG_AIR_FIREFLY];
            if (!isfinite(lobeG) || fabsf(lobeG)>=1 || !isfinite(lobeW) || lobeW<0 || lobeW>1 ||
                !isfinite(airFall) || airFall<0 || !isfinite(airBase) ||
                !isfinite(airLoop) || airLoop<0 || !isfinite(airFirefly) || airFirefly<0)
                return error(err,cap,"invalid Scene3D air settings");
            float envR=q[BS_FOG_ENV_CAM_R], envG=q[BS_FOG_ENV_CAM_G], envB=q[BS_FOG_ENV_CAM_B];
            if (!isfinite(envR) || envR<-1.f || !isfinite(envG) || envG<-1.f || !isfinite(envB) || envB<-1.f)
                return error(err,cap,"invalid Scene3D environment settings");
            hasFog=true;
            frame->extra.fog0=simd_make_float4(ctl[0],ctl[1],ctl[2],ctl[3]);
            frame->extra.fog1=simd_make_float4(q[20],q[21],q[22],ctl[7]);
            frame->extra.fog2.x=ctl[4];
            frame->extra.fog2.y=q[38];
            frame->extra.fog3=simd_make_float4(skyDist,skyBlend,fogVar,fogFreq);
            frame->extra.fog4=simd_make_float4(fogTime,fogLoop,fogMax,0.f);
            frame->extra.air0=simd_make_float4(lobeG,lobeW,airFall,airBase);
            frame->extra.air1=simd_make_float4(airLoop,airFirefly,0.f,0.f);
            frame->extra.envCam=simd_make_float4(1.f+envR,1.f+envG,1.f+envB,(envR!=0.f || envG!=0.f || envB!=0.f) ? 1.f : 0.f);
        }
        pyro |= q[BS_DRAW_KIND_SLOT]==BS_DRAW_PLUME && q[BS_PLUME_RESOLUTION]>0;
        leaf |= q[BS_DRAW_KIND_SLOT]==BS_DRAW_INSTANCE && q[BsCloseOffset+3]==4;
    }
    if (pockets && count>16777216) return error(err,cap,"Scene3D mist record index overflow");
    NSUInteger firstMist=count-pockets, nextMist=firstMist;
    frame->localLight.zw=simd_make_float2((float)firstMist,(float)pockets);
    frame->deforming |= pyro && leaf;
    if ((frame->deforming || hasTwoPose) && (p[BS_CAM_HISTORY_COUNT] || p[BS_CAM_DI_CANDIDATES]))
        return error(err,cap,"Scene3D shutter meshes need spatial paths without guide reuse");
    if (p[BS_CAM_BLADES]<0 || p[BS_CAM_BLADES]>64 || floorf(p[BS_CAM_BLADES])!=p[BS_CAM_BLADES] ||
        (p[BS_CAM_BLADES]>0 && p[BS_CAM_BLADES]<3))
        return error(err,cap,"Scene3D pupil needs zero or 3 to 64 blades");
    // The plume shadow and canopy passes share the motion descriptor layout.
    bool moving = pyro && frame->deforming;
    NSUInteger totalKeys = 0;
    for (NSUInteger k=0;k<count;++k) {
        float mm = p[BsCameraFloats+k*BsInstanceFloats+BS_DRAW_MOTION_SLOT];
        moving |= mm > 0;
        totalKeys += transform_keys(mm);
    }
    NSUInteger stride = moving ? sizeof(MTLAccelerationStructureMotionInstanceDescriptor)
                               : sizeof(MTLAccelerationStructureInstanceDescriptor);
    NSUInteger allocCount = count ? count : 1u;
    frame->objects = shared(NULL,allocCount*sizeof(Object));
    frame->descriptors = shared(NULL,allocCount*stride);
    frame->transforms = moving ? shared(NULL,totalKeys*sizeof(MTLPackedFloat4x3)) : nil;
    NSUInteger nextKey = 0;
    if (!frame->objects || !frame->descriptors || (moving && !frame->transforms))
        return error(err,cap,"Scene3D instance allocation failed");
    if (!count) {
        memset(frame->objects.contents, 0, sizeof(Object));
        memset(frame->descriptors.contents, 0, stride);
    }
    Object *objects = frame->objects.contents;
    // A distant star can have enormous area but subtend only a tiny cone.
    // When mixing astronomical and local lights, estimate their angular
    // power from the point of interest rather than just the emitter areas.
    bool stellar = false;
    for (NSUInteger k = 0; k < count; ++k)
        stellar |= p[BsCameraFloats+BsInstanceFloats*k+BS_DRAW_KIND_SLOT] == BS_DRAW_STAR;
    float total = 0;
    for (NSUInteger k = 0; k < count; ++k) {
        const float *data = p + BsCameraFloats + BsInstanceFloats*k;
        float kind = data[BS_DRAW_KIND_SLOT];
        bool lamp = kind > 0;
        // Keep field handles contiguous behind the opaque records. Without
        // mist the light prefix and reversed geometry order are identical.
        NSUInteger slot = lamp ? lights++ : kind==BS_DRAW_MIST ? nextMist++ : firstMist-1-solids++;
        Object *o = &objects[slot];
        memcpy(o, data, BsInstanceFloats*sizeof(float));
        // The lens payload has been consumed. These same slots can name
        // textures or material properties on geometry and light records.
        if (kind == BS_DRAW_LENS) o->cone=o->lamp=(simd_float4){0};
        if (kind == BS_DRAW_FOG) o->media=o->scatter=o->fuzz=o->surface=(simd_float4){0};
        o->label=(simd_uint4){(uint32_t)k,bs_material_id(data),0,0};
        if (!bs_maps_material(o,err,cap)) { bs_maps_discard(); return false; }
        char why[256];
        if (!bs_material_validate(o, why, sizeof(why))) {
            bs_maps_discard();
            if (err && cap) snprintf(err, cap, "invalid Scene3D material, image or beam (object %zu: %s)", (size_t)k, why);
            return false;
        }
        bool field = bs_trace_is_field(kind, o->lamp.w);
        float idf = data[BS_DRAW_MESH_SLOT];
        bool meshlessField = field && meshCount == 0 && idf == 0.f;
        if (!meshlessField && (idf < 0 || idf >= meshCount || floorf(idf) != idf)) {
            bs_maps_discard();
            return error(err, cap, "invalid Scene3D mesh id");
        }
        uint32_t mesh = (uint32_t)idf;
        if (meshlessField) o->span = (simd_uint4){0};
        else memcpy(&o->span, s+mesh*4, sizeof(o->span));
        if (o->finish.w==BS_DRAW_INSTANCE && o->closeX.w==4 && (o->span.y&BsPaint)) {
            bs_maps_discard();
            return error(err,cap,"Scene3D burning foliage requires unpainted blades");
        }
        simd_float3x3 basis = { .columns = {o->x.xyz, o->y.xyz, o->z.xyz} };
        if (fabsf(simd_determinant(basis)) < 1e-12f) {
            bs_maps_discard();
            if (err && cap)
                snprintf(err, cap, "singular Scene3D transform (frame %u, object %zu, kind %d, mesh %u)",
                         (unsigned)p[BS_CAM_SAMPLE_TICK], (size_t)k, (int)kind, (unsigned)mesh);
            return false;
        }
        simd_float3x3 n = simd_transpose(simd_inverse(basis));
        float area = simd_length(simd_cross(o->x.xyz, o->y.xyz));
        if (kind == BS_DRAW_STAR) area *= (float)M_PI; // projected area of the sphere
        float power = lamp ? sqrtf(area * fmaxf(0, simd_reduce_max(o->emit.xyz))) : 0;
        if (stellar && lamp && kind != BS_DRAW_DIRECTIONAL) {
            simd_float3 target = simd_make_float3(p[BS_CAM_TARGET_X], p[BS_CAM_TARGET_Y], p[BS_CAM_TARGET_Z]);
            power /= fmaxf(sqrtf(area), simd_distance(o->origin.xyz, target));
        }
        if (lamp && kind == BS_DRAW_SPOT) {
            float omega = 2.f * (1.f - o->cone.y); // cone solid angle / pi
            if ((o->cone.z > 0.f || o->cone.w > 0.f) && o->cone.y > 0.f) {
                float r = sqrtf(fmaxf(0.f, 1.f - o->cone.y * o->cone.y)) / o->cone.y;
                float dx = o->cone.z > 0.f ? fminf(o->cone.z, r) : r;
                float dy = o->cone.w > 0.f ? fminf(o->cone.w, r) : r;
                float rect = (4.f / (float)M_PI) * atanf((dx * dy) / sqrtf(1.f + dx * dx + dy * dy));
                omega = fminf(omega, rect);
            }
            power *= sqrtf(fmaxf(.0001f, omega));
            if (o->lamp.y > 0.f) power *= sqrtf(bs_spot_gobo_mean(o->lamp.y, NULL));
        }
        if (lamp && (kind == BS_DRAW_DIFFUSER || kind == BS_DRAW_SILK))
            power *= 0.5f; // mean of cos^2(pi*u)*cos^2(pi*v) over [-0.5,0.5]^2 is 1/4
        total += power;
        o->nx = simd_make_float4(n.columns[0], area);
        o->ny = simd_make_float4(n.columns[1], power);
        o->nz = simd_make_float4(n.columns[2], 0);
        // Bit 0 is primary visibility; bit 1, direct shadow visibility.
        // A bounce card participates only in indirect transport.
        bool flagged = kind == BS_DRAW_STUDIO_LIGHT || (kind == BS_DRAW_SPOT && o->lamp.w > 0) || kind == BS_DRAW_SILK;
        // Low three bits carry eye, shadow and common bounce paths.
        // Five additional bits link scrims to their own reflection sets.
        uint32_t link = (uint32_t)o->closeY.w;
        uint32_t mask = kind == BS_DRAW_BOUNCE_CARD ? 4u<<link : field ? 0 : (flagged ? 0xfe : 0xff);
        if (kind == BS_DRAW_INSTANCE && !((uint32_t)o->origin.w & 1u)) mask &= ~1u;
        bool panelLight = kind == BS_DRAW_SOFTBOX || kind == BS_DRAW_STUDIO_LIGHT ||
                          kind == BS_DRAW_DIFFUSER || kind == BS_DRAW_SILK;
        if (panelLight && o->cone.y > 0.f) mask &= ~2u;
        if (!moving) {
            MTLAccelerationStructureInstanceDescriptor *descs = frame->descriptors.contents;
            MTLAccelerationStructureInstanceDescriptor *d = &descs[slot];
            *d = (MTLAccelerationStructureInstanceDescriptor){0};
            for (int col=0;col<4;++col)
                memcpy(&d->transformationMatrix.columns[col],data+col*4,3*sizeof(float));
            d->mask = mask;
            d->options = MTLAccelerationStructureInstanceOptionOpaque;
            d->accelerationStructureIndex = meshlessField ? 0u : map[mesh];
        } else {
            simd_float3x3 end = { .columns = {o->closeX.xyz,o->closeY.xyz,o->closeZ.xyz} };
            bool isSrt = o->closeOrigin.w == BS_MOTION_SRT;
            simd_float3 s0 = 0, s1 = 0; simd_float4 q0 = 0, q1 = 0; float g0 = 1, g1 = 1;
            if (isSrt) {
                if (!bs_srt_decompose(basis, &s0, &q0, &g0) || !bs_srt_decompose(end, &s1, &q1, &g1) || g0 != g1) {
                    bs_maps_discard();
                    return error(err,cap,"Scene3D moving_instance_trs requires orthogonal (shear-free) transforms with matching handedness");
                }
            } else if (!motion_basis_invertible(basis, end)) {
                bs_maps_discard();
                return error(err,cap,"singular Scene3D motion transform");
            }
            uint32_t nkeys = transform_keys(o->closeOrigin.w);
            uint32_t keyStart = (uint32_t)nextKey;
            nextKey += nkeys;
            MTLAccelerationStructureMotionInstanceDescriptor *descs = frame->descriptors.contents;
            descs[slot] = (MTLAccelerationStructureMotionInstanceDescriptor){
                .options = MTLAccelerationStructureInstanceOptionOpaque, .mask = mask,
                .accelerationStructureIndex = meshlessField ? 0u : map[mesh], .motionTransformsStartIndex = keyStart,
                .motionTransformsCount = nkeys, .motionStartTime = 0, .motionEndTime = 1,
            };
            MTLPackedFloat4x3 *keys = frame->transforms.contents;
            if (isSrt) {
                for (uint32_t key=0;key<nkeys;++key) {
                    float t = (float)key / (float)(nkeys - 1u);
                    simd_float3x3 km = bs_srt_eval(q0, q1, s0, s1, t);
                    simd_float3 ko = simd_mix(o->origin.xyz, o->closeOrigin.xyz, t);
                    for (int col=0;col<3;++col)
                        memcpy(&keys[keyStart+key].columns[col],&km.columns[col],3*sizeof(float));
                    memcpy(&keys[keyStart+key].columns[3],&ko,3*sizeof(float));
                }
            } else {
                for (uint32_t key=0;key<nkeys;++key)
                    for (int col=0;col<4;++col)
                        memcpy(&keys[keyStart+key].columns[col],data+key*BsCloseOffset+col*4,3*sizeof(float));
            }
        }
    }
    if (!bs_maps_flush(err, cap)) return false;
    frame->hasTies = bs_trace_has_ties(metas, metaCount, objects, count);
    if (p[BS_CAM_PHOTONS] > 0) {
        bs_photon_bounds(metas, metaCount, objects, count, moving,
                         &frame->causticCaster, &frame->sceneMin, &frame->sceneMax);
    } else {
        frame->causticCaster = (simd_float4){0};
        frame->sceneMin = frame->sceneMax = (simd_float3){0};
    }
    // Practical heuristic distance cutoff for MetalRT's sheared-z float32
    // cancellation, which can report a triangle behind the ray origin as a small
    // positive t. 2^-11 * max(maxCoord, 1) (~4.9e-4, 4096 ULPs) catches typical
    // wide-triangle self-hits while keeping distant hits off the vertex-fetch
    // plane check; it is NOT a strict worst-case bound for extreme near-grazing
    // rays along very high-aspect slivers (where rare false hits can exceed it).
    // 0 = always verify.
    {
        float maxCoord = fmaxf(fabsf(p[BS_CAM_EYE_X]), fmaxf(fabsf(p[BS_CAM_EYE_Y]), fabsf(p[BS_CAM_EYE_Z])));
        if (p[BS_CAM_CLOSE_TAN_HALF_FOV] > 0.f) {
            maxCoord = fmaxf(maxCoord, fmaxf(fabsf(p[BS_CAM_CLOSE_EYE_X]),
                       fmaxf(fabsf(p[BS_CAM_CLOSE_EYE_Y]), fabsf(p[BS_CAM_CLOSE_EYE_Z]))));
        }
        bool bounded = metas != NULL;
        bool wideTri = !bounded;
        for (NSUInteger k = 0; bounded && k < count; ++k) {
            const Object *o = &objects[k];
            if (bs_trace_is_field(o->finish.w, o->lamp.w) || (o->span.y & BsGroom)) continue;
            const uint32_t mi = (uint32_t)o->finish.z;
            if (mi >= metaCount) { bounded = false; wideTri = true; break; }
            const BsMeshMeta *mm = &metas[mi];
            if (mm->bmin.x > mm->bmax.x) continue;
            const simd_float3 span = simd_max(simd_abs(mm->bmin), simd_abs(mm->bmax));
            const simd_float3 half = 0.5f * (mm->bmax - mm->bmin);
            const simd_float3 ext = simd_abs(o->x.xyz) * span.x + simd_abs(o->y.xyz) * span.y +
                                    simd_abs(o->z.xyz) * span.z;
            const float triAsp = mm->maxTriAspect;
            const bool scanned = triAsp > 0.f && isfinite(triAsp);
            if (!scanned || simd_reduce_max(ext) > 4.f) wideTri = true;
            else if (!wideTri) {
                const float asp = triAsp * basis_scale_ratio(o->x.xyz, o->y.xyz, o->z.xyz, half);
                if (!isfinite(asp) || asp > 64.f) wideTri = true;
            }
            maxCoord = fmaxf(maxCoord, simd_reduce_max(simd_abs(o->origin.xyz) + ext));
            if (moving && o->closeOrigin.w > 0.f) {
                if (scanned && !wideTri) {
                    const float casp = triAsp * basis_scale_ratio(o->closeX.xyz, o->closeY.xyz, o->closeZ.xyz, half);
                    if (!isfinite(casp) || casp > 64.f) wideTri = true;
                }
                if (o->closeOrigin.w == BS_MOTION_SRT) {
                    const float s0 = fmaxf(simd_length(o->x.xyz), fmaxf(simd_length(o->y.xyz), simd_length(o->z.xyz)));
                    const float s1 = fmaxf(simd_length(o->closeX.xyz), fmaxf(simd_length(o->closeY.xyz), simd_length(o->closeZ.xyz)));
                    const float r = simd_length(span) * fmaxf(s0, s1);
                    if (r > 4.f) wideTri = true;
                    maxCoord = fmaxf(maxCoord, fmaxf(simd_reduce_max(simd_abs(o->origin.xyz)),
                                                     simd_reduce_max(simd_abs(o->closeOrigin.xyz))) + r);
                } else {
                    const simd_float3 cext = simd_abs(o->closeX.xyz) * span.x + simd_abs(o->closeY.xyz) * span.y +
                                             simd_abs(o->closeZ.xyz) * span.z;
                    if (simd_reduce_max(cext) > 4.f) wideTri = true;
                    maxCoord = fmaxf(maxCoord, simd_reduce_max(simd_abs(o->closeOrigin.xyz) + cext));
                }
            }
        }
        if (!isfinite(maxCoord) || maxCoord > 16.f) wideTri = true;
        frame->hasWideTri = wideTri;
        const float bound = 0x1p-11f * fmaxf(maxCoord, 1.f);
        frame->extra.air1.z = (bounded && isfinite(bound) && bound > 0.f) ? bound : 0.f;
    }
    // Conservative check for the glass mirror-NEE analytic panel pre-test:
    // Every visible non-star emitter must be a static unit-square
    // XY panel, with no screen cards or unregistered emissive meshes.
    bool planarLights = metas != NULL;
    for (NSUInteger k = 0; planarLights && k < lights; ++k) {
        const Object *o = &objects[k];
        if (o->finish.w == BS_DRAW_STAR || bs_trace_is_field(o->finish.w, o->lamp.w)) continue;
        // Motion elsewhere in the TLAS does not move this aperture. Require
        // identical endpoints, including the implicit keys of static instances.
        if ((moving || frame->deforming) && ((o->span.y & BsTwoPoses) || o->closeOrigin.w != 0 ||
            simd_any(o->origin.xyz != o->closeOrigin.xyz) || simd_any(o->x.xyz != o->closeX.xyz) ||
            simd_any(o->y.xyz != o->closeY.xyz) || simd_any(o->z.xyz != o->closeZ.xyz))) {
            planarLights = false;
            break;
        }
        uint32_t mi = (uint32_t)o->finish.z;
        if (mi >= metaCount) { planarLights = false; break; }
        const BsMeshMeta *mm = &metas[mi];
        if (mm->bmin.x < -0.5001f || mm->bmax.x > 0.5001f ||
            mm->bmin.y < -0.5001f || mm->bmax.y > 0.5001f ||
            mm->bmin.z < -1e-4f   || mm->bmax.z > 1e-4f) {
            planarLights = false;
        }
    }
    for (NSUInteger k = lights; planarLights && k < count; ++k) {
        const Object *o = &objects[k];
        if (bs_trace_is_field(o->finish.w, o->lamp.w)) continue;
        bool screen = o->finish.w == BS_DRAW_BOUNCE_CARD &&
                      o->base.x == 0.f && o->base.y == 0.f && o->base.z == 0.f;
        bool emissive = o->medium.w <= 1.f && o->pbr.y == 0.f && simd_reduce_max(o->emit.xyz) > 0.f;
        if (screen || emissive) planarLights = false;
    }
    // For larger rigs, one conservative box test replaces the per-aperture
    // loop. Only finite stationary panels qualify. The two studio-list words
    // of label are unused on positive-kind lights (only cards link lists).
    if (planarLights && lights > BsPanelLoopMax) {
        simd_float3 lo = simd_make_float3(INFINITY, INFINITY, INFINITY), hi = -lo;
        for (NSUInteger k = 0; k < lights; ++k) {
            const Object *o = objects + k;
            if (o->finish.w != BS_DRAW_STUDIO_LIGHT && o->finish.w != BS_DRAW_SOFTBOX) {
                planarLights = false;
                break;
            }
            simd_float3 extent = 0.501f * (simd_abs(o->x.xyz) + simd_abs(o->y.xyz)) + 0.001f * simd_abs(o->z.xyz);
            lo = simd_min(lo, o->origin.xyz - extent);
            hi = simd_max(hi, o->origin.xyz + extent);
        }
        if (planarLights) {
            for (int axis = 0; axis < 3; ++axis) {
                simd_float2 interval = simd_make_float2(lo[axis], hi[axis]);
                objects[axis].label.zw = __builtin_bit_cast(simd_uint2, interval);
            }
        }
    }
    if (lights > 1 && lights <= BsPanelLoopMax) {
        for (NSUInteger k = 0; k < lights; ++k) {
            Object *o = objects + k;
            const float kw = o->finish.w;
            if (kw != BS_DRAW_SOFTBOX && kw != BS_DRAW_STUDIO_LIGHT &&
                kw != BS_DRAW_DIFFUSER && kw != BS_DRAW_SILK) continue;
            const simd_float3 dp = o->x.xyz + o->y.xyz, dm = o->x.xyz - o->y.xyz;
            const float r = sqrtf(0.25f * fmaxf(simd_dot(dp, dp), simd_dot(dm, dm)));
            const float er = fmaxf(0.f, o->emit.x), eg = fmaxf(0.f, o->emit.y), eb = fmaxf(0.f, o->emit.z);
            const float energy = 0.5f * (0.2126f * er + 0.7152f * eg + 0.0722f * eb + fmaxf(er, fmaxf(eg, eb)));
            const float flux = o->nx.w * energy * ((kw == BS_DRAW_DIFFUSER || kw == BS_DRAW_SILK) ? 0.25f : 1.f);
            o->label.zw = __builtin_bit_cast(simd_uint2, simd_make_float2(r, flux));
        }
    }
    frame->planarLightsOnly = planarLights;
    // Keep a single small directional sun from being starved by intense local or large distant emitters (unbiased: MIS uses ny.w).
    if (!p[BS_CAM_PROBE_ITERS] && !stellar && lights > 1 && total > 0) {
        NSUInteger sun = lights, nDir = 0;
        bool hasDir = false;
        for (NSUInteger k = 0; k < lights; ++k) {
            if (objects[k].finish.w == BS_DRAW_DIRECTIONAL && objects[k].ny.w > 0) {
                hasDir = true;
                if (objects[k].cone.x > 0.9995f) { sun = k; ++nDir; }
            }
        }
        if (hasDir) {
            simd_float3 target = simd_make_float3(p[BS_CAM_TARGET_X], p[BS_CAM_TARGET_Y], p[BS_CAM_TARGET_Z]);
            double scaled = 0;
            for (NSUInteger k = 0; k < lights; ++k) {
                if (objects[k].finish.w != BS_DRAW_DIRECTIONAL) {
                    float dist = fmaxf(1e-6f, fmaxf(sqrtf(objects[k].nx.w), simd_distance(objects[k].origin.xyz, target)));
                    objects[k].ny.w /= dist;
                }
                scaled += objects[k].ny.w;
            }
            total = (float)scaled;
        }
        if (nDir == 1 && total > 0) {
            float rest = total - objects[sun].ny.w, floorW = rest * (0.35f / 0.65f);
            if (rest > 0 && objects[sun].ny.w < floorW) { total = rest + floorW; objects[sun].ny.w = floorW; }
        }
    }
    float cdf = 0;
    for (NSUInteger k = 0; k < lights && total > 0; ++k) {
        objects[k].ny.w /= total;
        cdf += objects[k].ny.w;
        objects[k].nz.w = k+1 == lights ? 1 : cdf;
    }
    memcpy(frame->camera, p, sizeof(frame->camera));
    frame->denoisePhi=simd_make_float2(p[BS_CAM_PHI_N],p[BS_CAM_PHI_Z]);
    frame->camera[BS_CAM_GPU_SHIFT_X]=shift.x;
    frame->camera[BS_CAM_GPU_SHIFT_Y]=shift.y;
    frame->camera[BS_CAM_GPU_LIGHT_COUNT] = total > 0 ? (float)lights : 0;
    frame->camera[BS_CAM_GPU_SUN_INDEX] = 0;
    frame->coverageFilter = p[BS_CAM_HISTORY_COUNT] ? 0 : fminf(1.f,fmaxf(0.f,p[BS_CAM_IN_COVERAGE_FILTER]));
    // In fixed-budget spatial exposures, temporal.z holds the occulter's AA envelope.
    if (!p[BS_CAM_HISTORY_COUNT]) {
        bool orbit = stellar && count == lights+1 && objects[lights].finish.w == BS_DRAW_REGOLITH &&
                     objects[lights].medium.w<=1 &&
                     total > 0 && !p[BS_CAM_OPAQUE_SPP] && !p[BS_CAM_ADAPTIVE_ERROR] && !p[BS_CAM_DENOISE_PASSES] &&
                     p[BS_CAM_BOUNCES] == 1 && !p[BS_CAM_AIR_SIGMA_S] && !p[BS_CAM_AIR_SIGMA_A] &&
                     !p[BS_CAM_PHOTONS] && !p[BS_CAM_FIREFLY_LIMIT];
        frame->camera[BS_CAM_GPU_OCCULTER_AA] = orbit ? objects[lights].cone.x : 0;
    }
    // A dim secondary disk (e.g. earthshine) needs a separate visibility
    // sample rather than a rare lottery ticket against the photosphere.
    if (p[BS_CAM_PROBE_ITERS] || stellar) for (NSUInteger j=0;j<lights;++j) {
        if (objects[j].finish.w == BS_DRAW_DIRECTIONAL && objects[j].ny.w > 0) {
            frame->camera[BS_CAM_GPU_SUN_INDEX] = (float)(j+1);
            break;
        }
    }
    frame->count = count;
    if (!bs_trace_dome(frame,dome,err,cap)) return false;
    frame->studioMIS=bs_trace_studio(frame,bank.vertices.contents,bank.indices.contents,total);
    // Only static panel scenes reuse the temporal/stellar refinement slot for edge_spp.
    if (frame->studioMIS) frame->camera[BS_CAM_EDGE_BUDGET]=p[BS_CAM_IN_EDGE_SPP];
    // CDF is conditional on choosing a finite source. MIS needs the joint PDF.
    for (NSUInteger j=0;j<lights;++j)
        objects[j].ny.w *= 1-frame->camera[BS_CAM_HDRI_PROB];
    if (!bs_trace_light_tree_prepare(frame,(uint32_t)lights,total>0,err,cap)) return false;
    frame->active = true;
    return true;
}
#pragma GCC visibility pop
