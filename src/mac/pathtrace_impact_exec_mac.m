// Command-buffer execution, source weighting, readback and shutter capture for the
// nested South Bay impact solve. Pipelines, allocation and balance live in pathtrace_impact_mac.m.
#import "impact_sim_internal.h"
#include <math.h>

#pragma GCC visibility push(hidden)

typedef simd_float3 V3;
typedef simd_float4 V4;
typedef simd_int3 I3;
typedef simd_uint3 U3;
typedef struct {
    BsSpUni u, other;
    BsSparseInfo grid, peer;
    V4 ambient, origin, axis, water, gas, time;
    simd_float2 backing;
    V4 bell[33];
} Impact;
typedef struct {
    float dt, elapsed, group, previous_far;
    uint32_t speed[2], steps[2];
    float cfl, peak;
    uint32_t failure, pending;
} ImpactClock;
_Static_assert(sizeof(Impact) == 960 && sizeof(ImpactClock) == BsImpactClockBytes, "impact MSL layout");

static BsSparseParams params(const BsImpactSim *s, const BsImpactGrid *g, const Impact *a) {
    V4 amb = a->ambient;
    return (BsSparseParams){.h=g->view.info.origin_h.w, .rho_l=amb.x+amb.y, .gravity=9.80665f,
        .buoy_s=a->grid.ambient.x, .buoy_t=a->grid.ambient.y, .sdiv_t=a->grid.ambient.z,
        .open_mask=g->vol.open_mask, .variable_rho=1, .hydro_ref=1, .pcg_iters=s->iterations};
}
static bool valid_state(const BsImpactState *p) {
    if (!p || !bs_impact_valid3(p->nozzle_origin) || !bs_impact_valid3(p->nozzle_axis) || !bs_impact_valid3(p->wind_vel)) return false;
    float ax2=simd_length_squared(p->nozzle_axis);
    // The widest supported axial stencil reaches .34 m + one 1.20 m cell upstream.
    return isfinite(ax2) && ax2>0 && p->nozzle_radius > 0 && p->nozzle_radius <= 2 &&
        p->nozzle_back_radius >= 0 && isfinite(p->nozzle_back_radius+p->nozzle_back_offset) &&
        (p->nozzle_back_radius == 0 || p->nozzle_back_offset >= 1.54f) &&
        p->jet_speed >= 0 && p->jet_temp_k >= 273 && p->water_temp_k >= 273 && p->water_temp_k <= 373.15f &&
        p->ambient_temp_k >= 200 && p->ambient_temp_k <= 340 && p->ambient_rh >= 0 && p->ambient_rh <= 1 &&
        p->thrust_throttle >= 0 && p->thrust_throttle <= 1 && p->outer_throttle >= 0 && p->outer_throttle <= 1 &&
        p->dt_s > 0 && p->dt_s <= 1 && p->mass_flux >= 0 && p->deluge_flow >= 0 && p->spray_speed >= 0 &&
        p->dust_flux >= 0 && p->confinement >= 0 && isfinite(p->jet_speed+p->jet_temp_k+p->deluge_flow+
        p->mass_flux+p->spray_speed+p->sim_time_s+p->dust_flux+p->confinement);
}
static V4 atmosphere(const BsImpactState *p) {
    float t = p->ambient_temp_k, c=t-273.15f;
    float e = p->ambient_rh * 610.94f * expf(17.625f*c/(243.04f+c));
    float v = e/(461.5f*t), d = (101325.0f-e)/(287.05f*t);
    return (V4){d,v,(1.005f*d+1.86f*v)*(t-373.15f)+2260*v,0};
}
// Integrate the bell stencil on the actual lattice. Each ring gets its share of
// mass even while a bell passes through a cell or crosses the refinement boundary.
static double area_weight(const BsImpactGrid *g, V3 centre, V3 axis, float r, V3 fine, bool far) {
    V4 base = g->view.info.origin_h;
    float h=base.w;
    V3 u = (centre-base.xyz)/h;
    if (simd_any(simd_abs(u) > 1.e6f)) return 0;
    I3 at = __builtin_convertvector(__builtin_elementwise_floor(u),I3);
    int range = (int)ceilf(r/h)+2;
    double total = 0;
    for (int z=-range;z<=range;++z)
        for (int y=-range;y<=range;++y)
            for (int x=-range;x<=range;++x) {
        I3 i = at + (I3){x,y,z};
        if (simd_any(i < 0) || simd_any(i >= __builtin_convertvector(g->view.info.dim.xyz,I3)) || bs_impact_blocked(g,i)) continue;
        V3 p = base.xyz + (__builtin_convertvector(i,V3)+.5f)*h;
        if (far && simd_all(simd_abs(p) < fine)) continue;
        V3 d = p-centre;
        float axial=simd_dot(d,axis);
        float weight = fmaxf(0,1-fabsf(axial)/h) * fminf(1,fmaxf(0,.5f+(r-simd_length(d-axial*axis))/h));
        total += weight;
    }
    return total*h*h*h;
}
static bool sources(BsImpactSim *s, const BsImpactState *p, Impact a[2]) {
    V3 axis = simd_normalize(p->nozzle_axis);
    V3 x = {.58778525f,0,-.80901699f};
    if (fabsf(simd_dot(x,axis))>.99f) x=(V3){0,1,0};
    x=simd_normalize(x-axis*simd_dot(x,axis));
    V3 z=simd_cross(axis,x);
    V4 base = a[0].grid.origin_h;
    V3 fine = {-base.x,base.w*a[0].grid.dim.y,-base.z};
    const int count[] = {3,10,20};
    const float radii[] = {.92f,2.38f,4.31f}, heights[] = {-.02f,.08f,.34f};
    int id=0;
    for (int ring=0; ring<3; ++ring)
        for (int i=0; i<count[ring]; ++i,++id) {
        float angle=2*(float)M_PI*(i+(ring==2?.5f:0.0f))/count[ring];
        V3 c=p->nozzle_origin-axis*heights[ring]+radii[ring]*(x*cosf(angle)+z*sinf(angle));
        if (p->exits) c=p->exits[id];
        if (!bs_impact_valid3(c) || simd_distance(c,p->nozzle_origin)>5.f) return false;
        float throttle = ring == 2 && p->split_ignition ? p->outer_throttle : p->thrust_throttle;
        float r=p->nozzle_radius;
        double flow=p->mass_flux*throttle/33.0;
        if (flow == 0) continue;
        double w = area_weight(&s->grid[0],c,axis,r,fine,false)+area_weight(&s->grid[1],c,axis,r,fine,true);
        if (!(w>0)) return false;
        a[0].bell[id] = a[1].bell[id] = simd_make_float4(c,(float)(flow/w));
    }
    if (p->deluge_flow == 0 && p->dust_flux == 0) return true;
    float h=base.w, cube=h*h*h;
    int n=0,header=0,soil=0, k=(int)ceilf(12.0f/h);
    I3 centre={(int)a[0].grid.dim.x/2,0,(int)a[0].grid.dim.z/2};
    for (int j=-k;j<k;++j)
        for (int i=-k;i<k;++i) {
        float r=h*hypotf(i+.5f,j+.5f);
        I3 g=centre+(I3){i,0,j};
        if (r>8 && r<12 && !bs_impact_blocked(s->grid,g)) ++soil;
        if (fabsf(r-7.5f)<=h && !bs_impact_blocked(s->grid,g+(I3){0,(int)floorf(11.3f/h),0})) ++header;
        if (r>7) continue;
        for (; (g.y+.5f)*h<2; ++g.y)
            if (!bs_impact_blocked(s->grid,g) && bs_impact_blocked(s->grid,g-(I3){0,1,0})) ++n;
    }
    if ((p->deluge_flow>0 && (!n || !header)) || (p->dust_flux>0 && !soil)) return false;
    // Nominal assessment volumes: 132k US gallons below and 3k overhead.
    a[0].water.x = n ? (44.f/45)*p->deluge_flow/(cube*n) : 0;
    a[0].water.y = header ? (1.f/45)*p->deluge_flow/(cube*header) : 0;
    a[0].gas.y = soil ? p->dust_flux/(cube*soil) : 0;
    return true;
}
static void uniforms(BsImpactSim *s, const BsImpactState *p, Impact a[2]) {
    V3 axis = simd_normalize(p->nozzle_axis);
    float speed = p->mass_flux > 0 && (p->thrust_throttle>0 || (p->split_ignition && p->outer_throttle>0))
        ? simd_reduce_add(simd_abs(axis))*p->jet_speed : 0;
    float spray = p->spray_speed > 0 ? p->spray_speed : 20.0f;
    for (int k=0;k<2;++k)
        s->grid[k].view.info.ambient = simd_make_float4(p->wind_vel,p->ambient_temp_k);
    for (int k=0;k<2;++k) {
        BsImpactGrid *g=s->grid+k, *peer=s->grid+(1-k);
        a[k].grid=g->view.info; a[k].peer=peer->view.info;
        a[k].backing=(simd_float2){p->nozzle_back_radius,p->nozzle_back_offset};
        a[k].ambient=atmosphere(p);
        BsSparseParams sp=params(s,g,a+k);
        a[k].u=bs_sparse_uniform(&g->vol,&sp);
        a[k].u.flags|=4u;
        a[k].u.mode=k;
        a[k].u.h_over_ghost=k ? 1.0f : 1.0f/s->ratio;
        float rt=p->jet_temp_k*(.55f*287.05f+.45f*461.5f);
        float area=speed>0 ? p->mass_flux*rt/(33.f*101325.f*p->jet_speed) : 0;
        // Pressure-equilibrated area at the specified mass flux and speed.
        float sound=sqrtf(rt*1389.75f/(1389.75f-365.5525f));
        a[k].u.release_s=2*sqrtf(area/M_PI)/sound;
        a[k].other=bs_sparse_uniform(&peer->vol,NULL); a[k].other.h=a[k].peer.origin_h.w;
        a[k].origin=simd_make_float4(p->nozzle_origin,p->nozzle_radius);
        a[k].axis=simd_make_float4(axis,p->jet_speed);
        a[k].water=(V4){0,0,p->water_temp_k,spray};
        a[k].gas=(V4){p->jet_temp_k,0,p->confinement,(p->seed%65536u)*(.0000958738f)};
        a[k].time=(V4){p->dt_s,fmaxf(speed,p->deluge_flow>0 ? spray : 0),s->ratio,.64f};
    }
}

typedef id<MTLComputeCommandEncoder> Encoder;
static void fixed(Encoder ce, BsImpactPass pass, NSUInteger n) {
    [ce setComputePipelineState:bs_impact_pipeline(pass)];
    [ce dispatchThreads:MTLSizeMake(n,1,1) threadsPerThreadgroup:MTLSizeMake(n<256?n:256,1,1)];
}
static void pool(Encoder ce, const BsImpactGrid *g, BsImpactPass pass, uint32_t shift) {
    [ce setComputePipelineState:bs_impact_pipeline(pass)];
    bs_sparse_dispatch(ce,g->vol.blk,shift);
}
static void bind(Encoder ce, BsImpactSim *s, const Impact *a) {
    BsImpactGrid *g=s->grid+a->u.mode;
    BsSparseVol *v=&g->vol;
    bs_sparse_bind(ce,v);
    [ce setBytes:a length:sizeof(*a) atIndex:0];
    [ce setBuffer:g->q offset:0 atIndex:10]; [ce setBuffer:g->next offset:0 atIndex:11];
    [ce setBuffer:g->solid offset:0 atIndex:20]; [ce setBuffer:g->walls offset:0 atIndex:21];
    [ce setBuffer:v->f[BsSpS0] offset:0 atIndex:22]; [ce setBuffer:v->f[BsSpT0] offset:0 atIndex:23];
    [ce setBuffer:g->budget offset:0 atIndex:24]; [ce setBuffer:g->outer offset:0 atIndex:27];
    [ce setBuffer:s->clock offset:0 atIndex:30];
}
static void peer_data(Encoder ce, BsImpactSim *s, uint32_t level) {
    BsImpactGrid *p=s->grid+(1-level);
    for (uint32_t k=0;k<3;++k)
        [ce setBuffer:p->vol.f[k] offset:0 atIndex:7+k];
    [ce setBuffer:s->grid[level].ghost offset:0 atIndex:15];
    [ce setBuffer:p->vol.page offset:0 atIndex:16]; [ce setBuffer:p->q offset:0 atIndex:17];
    [ce setBuffer:p->vol.f[BsSpPhi] offset:0 atIndex:18]; [ce setBuffer:s->flux offset:0 atIndex:19];
}
static void swap_buffers(id<MTLBuffer> __strong *a, id<MTLBuffer> __strong *b) {
    id<MTLBuffer> t=*a;
    *a=*b;
    *b=t;
}
static bool activate(BsImpactSim *s, id<MTLCommandBuffer> cb, const Impact a[2], char *err, size_t cap) {
    for (int k=0;k<2;++k) {
        BsImpactGrid *g=s->grid+k;
        Encoder ce=bs_metal_compute(cb,"Impact source and halo",err,cap);
        if (!ce) return false;
        bind(ce,s,a+k);
        if (!k) fixed(ce,BsImpactBegin,1);
        [ce setBuffer:g->ghost offset:0 atIndex:8];
        fixed(ce,BsImpactSeed,g->vol.npages);
        pool(ce,g,BsImpactGrow,8);
        if (k) {
            bind(ce,s,a);
            [ce setBuffer:g->vol.pflag offset:0 atIndex:26];
            pool(ce,s->grid,BsImpactCover,0);
        }
        [ce endEncoding];
        if (!bs_sparse_encode_activate(&g->vol,cb,NULL,0,true,err,cap)) return false;
        ce=bs_metal_compute(cb,"Impact carry water and wall masks",err,cap);
        if (!ce) return false;
        swap_buffers(&g->outer,&g->old_outer);
        bind(ce,s,a+k);
        peer_data(ce,s,k);
        [ce setBuffer:g->old_outer offset:0 atIndex:18];
        pool(ce,g,BsImpactMove,9);
        [ce endEncoding];
        swap_buffers(&g->q,&g->next);
    }
    return true;
}

static void mac_bind(Encoder ce, BsImpactSim *s, BsImpactGrid *g) {
    bs_sparse_bind(ce,&g->vol);
    [ce setBuffer:g->walls offset:0 atIndex:29];
    [ce setBuffer:g->outer offset:0 atIndex:27];
    [ce setBuffer:s->clock offset:0 atIndex:30];
}
static void substep(Encoder ce, BsImpactSim *s, const Impact *a) {
    BsImpactGrid *g=s->grid+a->u.mode;
    BsSparseVol *v=&g->vol;
    bind(ce,s,a);
    if (!a->u.mode) pool(ce,g,BsImpactSpeed,9);
    fixed(ce,BsImpactTick,1);
    if (!a->u.mode) {
        peer_data(ce,s,0);
        fixed(ce,BsImpactFeedback,v->npages);
        bind(ce,s,a);
    }
    [ce setBuffer:s->flux offset:0 atIndex:7];
    [ce setBuffer:g->ghost offset:0 atIndex:8];
    if (!a->u.mode) {
        [ce setBuffer:s->grid[1].vol.page offset:0 atIndex:9];
        [ce setBuffer:s->grid[1].q offset:0 atIndex:14];
        for (int i=0;i<3;i++)
            [ce setBuffer:s->grid[1].vol.f[i] offset:0 atIndex:i==2?20:22+i];
        fixed(ce,BsImpactRegister,s->flux.length/BsImpactFaceBytes);
    }
    pool(ce,g,BsImpactTransport,9);
    bind(ce,s,a);
    [ce setBuffer:s->flux offset:0 atIndex:25];
    pool(ce,g,BsImpactMomentum,9);
    pool(ce,g,BsImpactPhase,9);
    pool(ce,g,BsImpactCurl,9);
    pool(ce,g,BsImpactForce,9);
    if (a->u.mode) {
        bind(ce,s,a);
        peer_data(ce,s,1);
        for (uint32_t k=0;k<3;++k)
            [ce setBuffer:v->f[BsSpU1+k] offset:0 atIndex:4+k];
        [ce setBuffer:s->grid[0].vol.nbr offset:0 atIndex:15];
        [ce setBuffer:s->grid[0].walls offset:0 atIndex:18];
        [ce setBuffer:s->grid[0].outer offset:0 atIndex:20];
        pool(ce,g,BsImpactRestrict,9);
    }
    mac_bind(ce,s,g);
    BsSparseParams p=params(s,g,a);
    bs_sparse_project(ce,v,a->u,&p);
}
static bool impact_wait_prior(BsImpactSim *s, id<MTLCommandBuffer> cb, char *err, size_t cap) {
    for (int k=0;k<2;++k) {
        id<MTLCommandBuffer> prev=s->grid[k].vol.last;
        if (!prev || prev==cb) continue;
        if (prev.status < MTLCommandBufferStatusCommitted) {
            bs_err_set(err,cap,"Impact: submit the prior command buffer before encoding another");
            return false;
        }
        if (!bs_metal_wait(prev,"Impact command buffer",err,cap)) return false;
        s->grid[k].vol.last=nil;
    }
    return true;
}
bool bs_impact_encode(BsImpactSim *s, id<MTLCommandBuffer> cb, const BsImpactState *in,
                      uint32_t groups, bool resume, char *err, size_t cap) {
    if (!s || !s->clock || !cb || !valid_state(in) || !groups || groups>64 || (resume && !s->started)) {
        bs_err_set(err,cap,"Impact: invalid state, subcycle budget or command buffer"); return false;
    }
    if (!impact_wait_prior(s,cb,err,cap)) return false;
    Impact a[2]={0};
    uniforms(s,in,a);
    if (!sources(s,in,a)) { bs_err_set(err,cap,"Impact: inlet outside grids or blocked by solids"); return false; }
    if (!resume && !activate(s,cb,a,err,cap)) return false;
    Encoder ce=bs_metal_compute(cb,"Impact subcycle",err,cap);
    if (!ce) return false;
    for (uint32_t j=0;j<groups;++j) {
        bind(ce,s,a+1); pool(ce,s->grid+1,BsImpactSpeed,9);
        for (int k=0;k<3;++k)
            substep(ce,s,a);
        substep(ce,s,a+1);
    }
    for (int k=0;k<2;++k) {
        [ce setBuffer:s->grid[k].vol.blk offset:0 atIndex:28];
        fixed(ce,BsImpactRestore,1);
        s->grid[k].vol.last=cb;
    }
    [ce endEncoding];
    s->started=true;
    return true;
}

bool bs_impact_readback(BsImpactSim *s, BsImpactStats *stats, char *err, size_t cap) {
    if (!s || !s->clock || !stats) { bs_err_set(err,cap,"Impact: invalid readback"); return false; }
    *stats=(BsImpactStats){0};
    id<MTLCommandBuffer> cb=s->grid[0].vol.last;
    bool ok=true;
    for (int k=0;k<2;++k) {
        BsSparseVol *v=&s->grid[k].vol;
        if (!bs_sparse_vol_sync(v,err,cap)) ok=false;
        stats->live[k]=v->nbricks;
        stats->peak[k]=v->peak;
        stats->overflow[k]=v->overflow;
        stats->bytes[k]=s->grid[k].bytes;
    }
    if (!ok) return false;
    const ImpactClock *c=s->clock.contents;
    stats->gpu_ms=(cb.GPUEndTime-cb.GPUStartTime)*1.e3;
    stats->max_cfl=c->cfl;
    stats->max_speed_sum=c->peak;
    stats->elapsed_s=c->elapsed;
    stats->steps[0]=c->steps[0];
    stats->steps[1]=c->steps[1];
    stats->complete=!c->pending;
    if (c->failure) {
        snprintf(err,cap,"Impact: GPU status 0x%x (1 time, 2 CFL, 4 EOS, 8 half range, 16 majorant)",c->failure);
        return false;
    }
    return true;
}

bool bs_impact_capture(BsImpactSim *s, id<MTLCommandBuffer> cb, uint32_t endpoint, char *err, size_t cap) {
    if (!s || !s->started || endpoint>1 || !cb) { bs_err_set(err,cap,"Impact: invalid endpoint"); return false; }
    if (!impact_wait_prior(s,cb,err,cap)) return false;
    uint32_t mask=s->endpoints ? (1u<<endpoint) : 3u;
    id<MTLBlitCommandEncoder> be=bs_metal_blit(cb,"Impact shutter pages",err,cap);
    if (!be) return false;
    for (int j=0;j<2;++j) {
        BsImpactGrid *g=s->grid+j;
        for (int k=0;k<2;++k) if (mask & (1u<<k))
            [be copyFromBuffer:g->vol.page sourceOffset:0 toBuffer:g->view.pages[k] destinationOffset:0 size:g->vol.page.length];
    }
    [be endEncoding];
    Encoder ce=bs_metal_compute(cb,"Impact sparse shutter hull",err,cap);
    if (!ce) return false;
    for (int j=0;j<2;++j) {
        BsImpactGrid *g=s->grid+j;
        Impact a={.u=bs_sparse_uniform(&g->vol,NULL)};
        a.u.mode=j; a.u.h=g->view.info.origin_h.w;
        bind(ce,s,&a);
        for (int k=0;k<2;++k) if (mask & (1u<<k)) {
            [ce setBuffer:g->view.optics[k] offset:0 atIndex:7];
            [ce setBuffer:g->raw[k] offset:0 atIndex:8];
            pool(ce,g,BsImpactCapture,8);
        }
        for (int k=0;k<2;++k) {
            [ce setBuffer:g->view.pages[k] offset:0 atIndex:1+k];
            [ce setBuffer:g->raw[k] offset:0 atIndex:3+k];
        }
        [ce setBuffer:g->view.majorant offset:0 atIndex:5];
        fixed(ce,BsImpactMajorant,g->vol.npages);
        g->vol.last=cb;
    }
    [ce endEncoding];
    s->endpoints=3;
    return true;
}

void bs_impact_bind_view(Encoder ce, const BsSparseView *v, NSUInteger base) {
    [ce setBytes:&v->info length:sizeof(v->info) atIndex:base];
    for (int k=0;k<2;++k) {
        [ce setBuffer:v->pages[k] offset:0 atIndex:base+1+k];
        [ce setBuffer:v->optics[k] offset:0 atIndex:base+3+k];
    }
    [ce setBuffer:v->majorant offset:0 atIndex:base+5];
}
bool bs_impact_downsample_to_dense3d(BsImpactSim *s, id<MTLCommandBuffer> cb, id<MTLBuffer> out,
                                     U3 dim, V3 lo, V3 hi, float shutter_u, char *err, size_t cap) {
    if (!s || !cb || s->endpoints!=3 || !bs_impact_valid3(lo) || !bs_impact_valid3(hi) || simd_any(hi<lo) ||
        !isfinite(shutter_u) || simd_reduce_min(dim)==0 || simd_reduce_max(dim)>320 ||
        out.length < 16ull*dim.x*dim.y*dim.z) {
        bs_err_set(err,cap,"Impact: diagnostic needs both endpoints and a float4 grid of edge 1..320"); return false;
    }
    if (!impact_wait_prior(s,cb,err,cap)) return false;
    Encoder ce=bs_metal_compute(cb,"Impact diagnostic",err,cap);
    if (!ce) return false;
    V4 probe[2]={simd_make_float4(lo,shutter_u),simd_make_float4(hi,0)};
    [ce setComputePipelineState:bs_impact_pipeline(BsImpactDense)];
    [ce setBytes:probe length:sizeof(probe) atIndex:0];
    bs_impact_bind_view(ce,&s->grid[0].view,1);
    bs_impact_bind_view(ce,&s->grid[1].view,7);
    [ce setBuffer:out offset:0 atIndex:13];
    [ce setBuffer:s->clock offset:0 atIndex:30];
    [ce dispatchThreads:MTLSizeMake(dim.x,dim.y,dim.z) threadsPerThreadgroup:MTLSizeMake(8,8,4)];
    [ce endEncoding];
    s->grid[0].vol.last=s->grid[1].vol.last=cb;
    return true;
}

#pragma GCC visibility pop
