// Opt-in nested impact solve: pipelines, solid stamping, allocation and
// conservation balance. The replay probe lives in pathtrace_sparse_probe_mac.m. Encoding,
// readback and endpoint capture live in pathtrace_impact_exec_mac.m.
#import "impact_sim_internal.h"
#include <math.h>

#pragma GCC visibility push(hidden)

typedef simd_float3 V3;
typedef simd_float4 V4;
typedef simd_int3 I3;
typedef simd_uint3 U3;

static id<MTLComputePipelineState> pipe_im[BsImpactPassCount];

static bool pipelines(char *err, size_t cap) {
    static const char sampling[] = {
#embed "shaders/pathtrace_sparse_sample.metal.inc"
    };
    static const char impact[] = {
#embed "shaders/pathtrace_impact.metal.inc"
    };
    static const char impact_solve[] = {
#embed "shaders/pathtrace_impact_solve.metal.inc"
    };
    static NSString *const names[BsImpactPassCount] = {
        @"im_seed", @"im_grow", @"im_cover", @"im_move", @"im_speed", @"im_begin", @"im_tick",
        @"im_restore", @"im_register", @"im_transport", @"im_momentum", @"im_phase_change", @"im_vorticity",
        @"im_force", @"im_feedback", @"im_restrict", @"im_capture", @"im_majorant", @"im_dense"
    };
    @synchronized (bs_metal_device()) {
        if (pipe_im[BsImpactPassCount-1]) return true;
        NSString *src = [NSString stringWithFormat:@"%@\n%@\n%@%@", bs_sparse_bricks_msl(),
                         bs_embed_msl(sampling, sizeof(sampling)),
                         bs_embed_msl(impact, sizeof(impact)),
                         bs_embed_msl(impact_solve, sizeof(impact_solve))];
        id<MTLComputePipelineState> built[BsImpactPassCount] = { nil };
        if (!bs_metal_compile_pipelines(src, "impact", names, BsImpactPassCount, built, err, cap)) return false;
        for (int i = 0; i < BsImpactPassCount; ++i) {
            if (built[i].maxTotalThreadsPerThreadgroup < 256) {
                bs_err_set(err, cap, "Impact requires 256 threads per group");
                return false;
            }
        }
        for (int i = 0; i < BsImpactPassCount; ++i) pipe_im[i] = built[i];
    }
    return true;
}

id<MTLComputePipelineState> bs_impact_pipeline(BsImpactPass pass) {
    return pipe_im[pass];
}

bool bs_impact_blocked(const BsImpactGrid *g, I3 i) {
    U3 n = g->view.info.dim.xyz;
    if (i.y < 0) return true;
    if (simd_any(i < 0) || simd_any(simd_make_uint3(i.x,i.y,i.z) >= n)) return false;
    uint32_t k = i.x + n.x * (i.y + n.y*i.z);
    return (((const uint32_t *)g->solid.contents)[k>>5] >> (k&31)) & 1;
}

// Triangle/voxel separating-axis test (box axes tested by the enumerated bounds).
// Conservative coverage closes even sub-voxel sheet edges without point sampling.
static bool crosses(V3 a, V3 b, V3 c, V3 n, float half) {
    float r = half * simd_reduce_add(simd_abs(n));
    V3 p = {simd_dot(a,n),simd_dot(b,n),simd_dot(c,n)};
    return simd_reduce_min(p) <= r && simd_reduce_max(p) >= -r;
}
static bool contains(const BsImpactSolid *s, V3 p, float half) {
    if (s->shape == BsImpactBox) return true;
    V3 a = s->a - p, b = s->b - p;
    if (s->shape == BsImpactCylinder) {
        V3 axis = b-a;
        float len = simd_length(axis);
        float along = -simd_dot(a,axis)/len;
        float radius = simd_length(a + axis*(along/len));
        return along >= -half && along <= len + half &&
               radius <= s->radius + half && radius >= s->inner - half;
    }
    V3 c = s->c - p;
    if (!crosses(a,b,c,simd_cross(b-a,c-a),half)) return false;
    for (uint32_t k = 0; k < 3; ++k) {
        V3 e = {0}; e[k] = 1;
        if (!crosses(a,b,c,simd_cross(e,b-a),half) || !crosses(a,b,c,simd_cross(e,c-b),half) ||
            !crosses(a,b,c,simd_cross(e,a-c),half)) return false;
    }
    return true;
}
static void stamp(BsImpactGrid *g, const BsImpactSolid *s) {
    BsSparseInfo info = g->view.info;
    float h = info.origin_h.w;
    V3 lo = simd_min(s->a,s->b), hi = simd_max(s->a,s->b);
    if (s->shape == BsImpactTriangle) { lo=simd_min(lo,s->c); hi=simd_max(hi,s->c); }
    if (s->shape == BsImpactCylinder) { lo-=s->radius; hi+=s->radius; }
    V3 max = __builtin_convertvector(info.dim.xyz,V3);
    lo = simd_clamp(__builtin_elementwise_floor((lo-info.origin_h.xyz)/h - 1.e-5f),0,max);
    hi = simd_clamp(__builtin_elementwise_ceil((hi-info.origin_h.xyz)/h + 1.e-5f),0,max);
    I3 begin = __builtin_convertvector(lo,I3), end = __builtin_convertvector(hi,I3);
    uint32_t *bits = g->solid.contents;
    for (int z=begin.z; z<end.z; ++z) for (int y=begin.y; y<end.y; ++y) for (int x=begin.x; x<end.x; ++x) {
        V3 p = info.origin_h.xyz + ((V3){x,y,z}+0.5f)*h;
        if (!contains(s,p,0.50001f*h)) continue;
        uint32_t k = x + info.dim.x*(y + info.dim.y*z);
        bits[k>>5] |= 1u << (k&31);
        uint32_t page = (x>>3) + g->vol.bdim[0]*((y>>3) + g->vol.bdim[1]*(z>>3));
        ((uint8_t *)bits)[64u*g->vol.npages + page] = 1;
    }
}
bool bs_impact_stamp_mesh(BsImpactSim *s, const BsImpactSolid *mesh, size_t count) {
    if (!s || s->started || !s->grid[0].solid || (!mesh && count)) return false;
    for (size_t i=0; i<count; ++i) {
        const BsImpactSolid *p = &mesh[i];
        if ((unsigned)p->shape > BsImpactTriangle || !bs_impact_valid3(p->a) || !bs_impact_valid3(p->b)) return false;
        if (p->shape == BsImpactTriangle && (!bs_impact_valid3(p->c) ||
            !(simd_length_squared(simd_cross(p->b-p->a,p->c-p->a)) > 0))) return false;
        if (p->shape == BsImpactCylinder && (!(p->radius>p->inner && p->inner>=0) ||
            !isfinite(p->radius) || !(simd_distance(p->a,p->b)>0))) return false;
    }
    for (size_t i=0; i<count; ++i) for (int j=0; j<2; ++j) stamp(&s->grid[j],mesh+i);
    return true;
}
static id<MTLBuffer> allocate(BsImpactGrid *g, uint64_t len) {
    id<MTLBuffer> b = [bs_metal_device() newBufferWithLength:len options:MTLResourceStorageModeShared];
    g->bytes += b.length;
    return b;
}
static bool grid_init(BsImpactGrid *g, V3 extent, float h, uint32_t multiple, uint32_t slots,
                      char *err, size_t cap) {
    V3 cells = __builtin_elementwise_ceil(extent / (h * multiple)) * multiple;
    U3 dim = __builtin_convertvector(cells,U3);
    if (!bs_sparse_vol_init(&g->vol,dim.x,dim.y,dim.z,slots,err,cap)) return false;
    g->vol.impact = true;
    g->vol.open_mask = 0x3b;
    g->bytes = g->vol.bytes;
    g->view.info.dim = simd_make_uint4(dim,0);
    g->view.info.origin_h = (V4){-0.5f*h*dim.x,0,-0.5f*h*dim.z,h};
    uint64_t n = g->vol.cap, c = n*512, p = g->vol.npages;
    g->q = allocate(g,c*16); g->next = allocate(g,c*16);
    g->solid = allocate(g,p*65); g->walls = allocate(g,c);
    g->outer = allocate(g,192*n*4); g->old_outer = allocate(g,192*n*4);
    g->ghost = allocate(g,16*p); g->budget = allocate(g,n*16*32);
    g->view.majorant = allocate(g,4*p);
    bool ok = g->q && g->next && g->walls && g->solid && g->outer && g->old_outer &&
              g->ghost && g->budget && g->view.majorant;
    for (int k=0; k<2; ++k) {
        g->view.optics[k] = allocate(g,c*sizeof(BsSparseOptic));
        g->view.pages[k] = allocate(g,p*4); g->raw[k] = allocate(g,p*4);
        ok = ok && g->view.optics[k] && g->view.pages[k] && g->raw[k];
    }
    if (ok) {
        memset(g->solid.contents,0,g->solid.length);
        memset(g->budget.contents,0,g->budget.length);
        memset(g->ghost.contents,0,g->ghost.length);
    } else bs_err_set(err,cap,"Impact: moisture or shutter pool allocation failed");
    return ok;
}
void bs_impact_release(BsImpactSim *s) { *s = (BsImpactSim){0}; }
bool bs_impact_init(BsImpactSim *s, float pitch, uint32_t near_cap, uint32_t far_cap,
                    char *err, size_t cap) {
    return bs_impact_init_region(s,pitch,(V3){240,120,192},near_cap,far_cap,err,cap);
}
bool bs_impact_init_region(BsImpactSim *s, float pitch, V3 extent, uint32_t near_cap, uint32_t far_cap,
                           char *err, size_t cap) {
    *s = (BsImpactSim){0};
    if (!bs_impact_valid3(extent) || simd_any(extent < 32) || simd_any(extent > (V3){240,120,192})) {
        bs_err_set(err,cap,"Impact: invalid nested region"); return false;
    }
    if (pitch != .35f && pitch != .30f) { bs_err_set(err,cap,"Impact pitch must be .30 or .35 m"); return false; }
    s->ratio = pitch == .35f ? 3 : 4;
    s->iterations = 6;
    float coarse = pitch*s->ratio;
    if (!pipelines(err,cap) || !bs_sparse_prepare_impact(err,cap) ||
        !grid_init(&s->grid[0],extent,pitch,16*s->ratio,near_cap?near_cap:60000,err,cap) ||
        !grid_init(&s->grid[1],(V3){540,280+16*coarse,540},coarse,16,far_cap?far_cap:20000,err,cap)) {
        bs_impact_release(s); return false;
    }
    U3 n = s->grid[0].view.info.dim.xyz / s->ratio;
    s->clock = allocate(&s->grid[0],BsImpactClockBytes);
    s->flux = allocate(&s->grid[0],BsImpactFaceBytes*2*(n.x*n.y+n.y*n.z+n.x*n.z));
    if (!s->clock || !s->flux) {
        bs_err_set(err,cap,"Impact: interface allocation failed"); bs_impact_release(s); return false;
    }
    memset(s->clock.contents,0,BsImpactClockBytes);
    return true;
}

// The positive boundary velocity is an actual degree of freedom. Read it back
// with the same addressing as sp_positive, including the closed bottom.
static float plus(const BsSparseVol *v, const float *outer, uint32_t i, U3 c, uint32_t ax) {
    const float *f=v->f[ax].contents;
    uint32_t j=i^256u;
    if (c[ax]<7) return f[ax==0 ? j+(c.x&1u) : j+(ax==1?4u:32u)];
    const uint32_t *nbr=v->nbr.contents;
    uint32_t n=nbr[(i>>9)*6+2*ax+1];
    if (n>=0xfffffff0u) return outer[(i>>9)*192+ax*64+8*c[(ax+2)%3]+c[(ax+1)%3]];
    return f[(n<<9) | ((j & 511u) & ~(ax==0?3u:(ax==1?28u:224u)))];
}

bool bs_impact_balance(const BsImpactSim *s, const BsImpactState *p, BsImpactBalance *b) {
    if (!s || !b || !p || !s->started || s->grid[0].vol.last || !s->grid[0].vol.nbricks) return false;
    const BsImpactGrid *g=s->grid;
    const BsSparseVol *v=&g->vol;
    const V4 *q=g->q.contents, *ledger=g->budget.contents;
    const uint8_t *mask=g->walls.contents;
    const uint32_t *bc=v->bco.contents;
    const float *outer=g->outer.contents, *rhs=v->f[BsSpRhs].contents, *expansion=v->f[BsSpT1].contents;
    const float *u=v->f[0].contents, *y=v->f[1].contents, *w=v->f[2].contents;
    const float *t=v->f[BsSpS0].contents, *l=v->f[BsSpT0].contents;
    V4 origin=g->view.info.origin_h;
    V3 axis=simd_normalize(p->nozzle_axis);
    float h=origin.w;
    double dv=(double)h*h*h, rr=0, bb=0;
    *b=(BsImpactBalance){0};
    for (uint32_t j=0;j<v->cap*16;++j) {
        V4 flow=ledger[j], entry=ledger[v->cap*16+j];
        b->water_in+=flow.x; b->water_out+=flow.z; b->water_initial+=entry.y;
        b->enthalpy_in+=flow.y; b->enthalpy_out+=flow.w; b->enthalpy_initial+=entry.z;
    }
    for (uint32_t j=0;j<v->nbricks;++j) {
        V3 corner=origin.xyz+8*h*(V3){bc[j]&1023u,(bc[j]>>10)&1023u,bc[j]>>20};
        for (uint32_t k=0;k<512;++k) {
            uint32_t i=(j<<9)+k;
            if (mask[i] & 64u) continue;
            uint32_t z=(k>>5)&7, cy=(k>>2)&7, x=(k&3)*2+(((k>>8)+cy+z)&1);
            U3 c={x,cy,z};
            V3 pos=corner+h*(__builtin_convertvector(c,V3)+.5f);
            V3 m={u[i],y[i],w[i]}, a;
            for (uint32_t ax=0;ax<3;++ax) {
                a[ax]=plus(v,outer,i,c,ax);
                for (uint32_t sign=0;sign<2;++sign) if (mask[i] & (1u<<(2*ax+sign))) {
                    ++b->wall_faces;
                    b->wall_speed=fmax(b->wall_speed,fabsf(sign ? a[ax] : m[ax]));
                }
            }
            V3 vel=(a+m)*.5f;
            if (!bs_impact_valid3(vel) || !bs_impact_valid3(q[i].xyz) || !isfinite(t[i]+l[i]+q[i].w)) return false;
            double defect=simd_reduce_add(a-m)-expansion[i];
            rr+=defect*defect; bb+=(double)rhs[i]*rhs[i];
            float mass=q[i].x+q[i].y+q[i].w;
            b->water+=q[i].y; b->enthalpy+=q[i].z;
            b->momentum+=mass*simd_length(vel);
            float r=hypotf(pos.x,pos.z);
            if (r>4 && r<10 && pos.y<4) {
                float radial=(vel.x*pos.x+vel.z*pos.z)/r;
                b->wall_jet+=mass*fmaxf(0,radial);
                b->radial_max=fmax(b->radial_max,radial);
            }
            if (r>9 && pos.y>2) {
                b->mixing_sigma=fmax(b->mixing_sigma,300*l[i]);
                b->upward=fmax(b->upward,vel.y);
                if (x && cy && z) {
                    uint32_t ix=(i^256u)-(1-(x&1)), iy=(i^256u)-4, iz=(i^256u)-32;
                    V3 omega={(w[i]-w[iy])-(y[i]-y[iz]), (u[i]-u[iz])-(w[i]-w[ix]),
                              (y[i]-y[ix])-(u[i]-u[iy])};
                    b->curl_max=fmax(b->curl_max,simd_length(omega)/h);
                    // Signed d(v_y)/dr - d(v_r)/dy above the radial jet.
                    // A roll around the vertical axis has opposite z curl
                    // on opposite sides, with the same azimuthal sign.
                    float roll=(pos.x*omega.z-pos.z*omega.x)/(h*r);
                    if (pos.x < -9) b->roll_left=fmax(b->roll_left,roll);
                    if (pos.x > 9) b->roll_right=fmax(b->roll_right,roll);
                }
            }
            V3 d=pos-p->nozzle_origin;
            float below=simd_dot(d,axis);
            if (below>0 && below<2 && simd_length(d-below*axis)<5.3f) b->core_k=fmax(b->core_k,t[i]);
            if (t[i]>373.15f) { ++b->hot_cells; b->hot_liquid=fmax(b->hot_liquid,l[i]); }
            b->max_sigma=fmax(b->max_sigma,300*l[i]);
            if (300*l[i]>.3f) {
                ++b->wet_cells; b->crest=fmax(b->crest,pos.y);
                if (pos.x < -9) b->left_crest=fmax(b->left_crest,pos.y);
                if (pos.x > 9) b->right_crest=fmax(b->right_crest,pos.y);
            }
        }
    }
    b->water*=dv; b->water_initial*=dv; b->water_out*=dv; b->water_in*=dv;
    b->enthalpy*=dv; b->enthalpy_initial*=dv; b->enthalpy_out*=dv; b->enthalpy_in*=dv;
    b->momentum*=dv; b->wall_jet*=dv; b->residual=sqrt(rr/fmax(bb,1.e-30));
    return isfinite(b->residual);
}

#pragma GCC visibility pop
