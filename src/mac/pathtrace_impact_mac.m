// Opt-in nested South Bay impact solve: pipelines, solid stamping, allocation,
// conservation balance and the deterministic replay probe. Command-buffer encoding,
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
        for (int i = 0; i < BsImpactPassCount; ++i) {
            id<MTLComputePipelineState> ps = bs_metal_compile_pipeline(src, names[i], err, cap);
            if (!ps) return false;
            if (ps.maxTotalThreadsPerThreadgroup < 256) {
                bs_err_set(err, cap, "Impact requires 256 threads per group");
                return false;
            }
            pipe_im[i] = ps;
        }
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
static bool stamp_pad(BsImpactSim *s) {
    // Plate on its concrete foundation; 7.5 m water header under the open OLM.
    // The 6 splayed legs and 32 m tower offset use the study's South Bay transform.
    BsImpactSolid pad[24] = {
        {.shape=BsImpactCylinder, .a={0,-1,0}, .b={0,.22,0}, .radius=9.5},
        {.shape=BsImpactCylinder, .a={0,.22,0}, .b={0,.62,0}, .radius=8},
        {.shape=BsImpactCylinder, .a={0,12.0,0}, .b={0,12.5,0}, .radius=7.8, .inner=7.2},
        {.shape=BsImpactCylinder, .a={0,13.0,0}, .b={0,16.8,0}, .radius=12, .inner=5.6},
        {.shape=BsImpactBox, .a={-29,-1,16}, .b={-9,8,36}},
    };
    size_t n=5;
    for (int i=-1; i<=1; ++i) for (int sign=-1; sign<=1; sign+=2) {
        V3 cross = (V3){-.206f,0,-.979f}*(6.8f*i), along = (V3){.979f,0,-.206f}*sign;
        V3 foot = cross + 14.8f*along + (V3){0,1.15f,0};
        V3 tip = cross + 9.4f*along + (V3){0,13.1f,0};
        pad[n++] = (BsImpactSolid){.shape=BsImpactCylinder,.a=foot,.b=tip,.radius=1.08f};
        pad[n++] = (BsImpactSolid){.shape=BsImpactBox,.a=foot-1.6f,.b=foot+(V3){1.6f,.7f,1.6f}};
    }
    for (int k=0; k<4; ++k) {
        V3 p = {-18.81f+((k&1)?7:-7),7,25.89f+((k&2)?7:-7)};
        pad[n++] = (BsImpactSolid){.shape=BsImpactBox,.a=p-1,.b=p+(V3){1,27,1}};
    }
    return bs_impact_stamp_mesh(s,pad,n);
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
                    bool pad, char *err, size_t cap) {
    return bs_impact_init_region(s,pitch,(V3){240,120,192},near_cap,far_cap,pad,err,cap);
}
bool bs_impact_init_region(BsImpactSim *s, float pitch, V3 extent, uint32_t near_cap, uint32_t far_cap,
                           bool pad, char *err, size_t cap) {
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
    if (!s->clock || !s->flux || (pad && !stamp_pad(s))) {
        bs_err_set(err,cap,"Impact: interface or pad setup failed"); bs_impact_release(s); return false;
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

// Test-only bridge. Hash the complete live state in slot order, and sample three
// shutter times from a pair whose page maps were captured on different steps.
static uint64_t digest(uint64_t h, id<MTLBuffer> buf, size_t len) {
    const uint8_t *p=buf.contents;
    for (size_t i=0;i<len;++i) h=(h^p[i])*1099511628211ull;
    return h;
}
static uint64_t replay_hash(const BsImpactSim *s) {
    uint64_t h=14695981039346656037ull;
    for (int k=0;k<2;++k) {
        const BsImpactGrid *g=s->grid+k;
        const BsSparseVol *v=&g->vol;
        uint64_t count=v->nbricks*512ull;
        h=digest(h,v->page,v->page.length);
        for (int i=0;i<3;++i) h=digest(h,v->f[i],4*count);
        h=digest(h,v->f[BsSpPhi],4*count);
        h=digest(h,g->q,16*count);
        h=digest(h,g->view.optics[1],sizeof(BsSparseOptic)*count);
        h=digest(h,g->view.majorant,g->view.majorant.length);
    }
    return h;
}

static bool im_probe(float throttle, float spray, double *out, uint64_t *hash, char *err, size_t cap) {
    BsImpactSim s={0};
    if (!bs_impact_init(&s,.35f,6200,1700,true,err,cap)) return false;
    BsImpactState p={.nozzle_origin={0,17.8f,0},.nozzle_axis={0,-1,0},.nozzle_radius=.46f,
        .thrust_throttle=throttle,.deluge_flow=spray,.mass_flux=980,.jet_speed=180,.jet_temp_k=1200,
        .water_temp_k=293,.ambient_temp_k=299,.ambient_rh=.84f,.dt_s=1.f/60,.seed=11,
        .spray_speed=25,.confinement=2,.nozzle_back_radius=4.5f,.nozzle_back_offset=1.54f};
    BsImpactStats st;
    enum { Frames=24, N=160*96 };
    id<MTLBuffer> probe[3];
    for (int f=0;f<Frames;++f) @autoreleasepool {
        p.sim_time_s=(f+.5f)*p.dt_s;
        bool resume=false;
        do {
            id<MTLCommandBuffer> cb=[bs_metal_queue() commandBuffer];
            if (!bs_impact_encode(&s,cb,&p,resume?1:(throttle>0?5:1),resume,err,cap)) return false;
            [cb commit];
            if (!bs_impact_readback(&s,&st,err,cap) || st.steps[0]>192) return false;
            resume=true;
        } while (!st.complete);
        out[0]=fmax(out[0],st.max_cfl);
        if (f!=Frames/2 && f+1!=Frames) continue;
        id<MTLCommandBuffer> cb=[bs_metal_queue() commandBuffer];
        if (!bs_impact_capture(&s,cb,f+1==Frames,err,cap)) return false;
        if (f+1==Frames) for (int j=0;j<3;++j) {
            probe[j]=[bs_metal_device() newBufferWithLength:16*N options:MTLResourceStorageModeShared];
            if (!bs_impact_downsample_to_dense3d(&s,cb,probe[j],(U3){160,96,1},(V3){-28,0,.12f},
                                                 (V3){28,33.6f,.12f},.5f*j,err,cap)) return false;
        }
        [cb commit];
        if (!bs_impact_readback(&s,&st,err,cap)) return false;
    }
    BsImpactBalance b;
    if (!bs_impact_balance(&s,&p,&b)) return false;
    out[1]=b.momentum;
    out[2]=b.wall_speed; out[3]=b.wall_faces;
    out[4]=b.wall_jet; out[5]=b.upward; out[6]=fmin(b.roll_left,b.roll_right);
    out[7]=b.core_k; out[8]=b.hot_liquid; out[9]=b.mixing_sigma;
    out[10]=fabs(b.water-b.water_initial+b.water_out-b.water_in)/fmax(1,b.water_in);
    out[11]=fabs(b.enthalpy-b.enthalpy_initial+b.enthalpy_out-b.enthalpy_in)/fmax(1,fabs(b.enthalpy_in));
    out[12]=b.residual;
    out[13]=b.water_in;
    const V4 *a=probe[0].contents, *mid=probe[1].contents, *z=probe[2].contents;
    for (int i=0;i<N;++i) {
        if (!bs_impact_valid3(mid[i].xyz) || mid[i].x<0) return false;
        out[14]=fmax(out[14],fabs(.5*(a[i].x+z[i].x)-mid[i].x)/fmax(1,mid[i].x));
        out[15]=fmax(out[15],fabs(z[i].x-a[i].x));
    }
    *hash=replay_hash(&s);
    printf("Impact thr=%.0f spray=%.0f CFL=%.4g P=%.6g wall=%.6g/%llu radial=%.5g up=%.5g curl=%.5g roll=%.4g/%.4g "
           "core=%.5g K hotLiquid=%.4g mix=%.4g H2O=%.7g kg residuals(w,H,div)=%.4g,%.4g,%.4g "
           "shutter=%.4g delta=%.5g replay=%016llx\n",throttle,spray,out[0],b.momentum,b.wall_speed,
           b.wall_faces,b.wall_jet,b.upward,b.curl_max,b.roll_left,b.roll_right,b.core_k,b.hot_liquid,b.mixing_sigma,b.water_in,
           out[10],out[11],b.residual,out[14],out[15],*hash);
    bs_impact_release(&s);
    return true;
}
BLOODSHOT_EXPORT uint64_t bloodshot_impact_probe(double *out, uint64_t n) {
    if (!out || n<19) return 0;
    memset(out,0,19*sizeof(double));
    uint64_t previous=0;
    for (int j=0;j<4;++j) @autoreleasepool {
        double m[16]={0};
        char err[BS_ERROR_CAP]={0};
        uint64_t hash=0;
        if (!im_probe(j>0,j>=2?1800:0,m,&hash,err,sizeof err)) {
            fprintf(stderr,"Impact proof: %s\n",err);
            return 0;
        }
        if (j<2) out[16+j]=m[1];
        else if (j==2) { memcpy(out,m,sizeof m); previous=hash; }
        else out[18]=hash==previous;
    }
    return 1;
}

#pragma GCC visibility pop
