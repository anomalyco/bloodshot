// Headless D3 sparse-pool and nested-impact interface probes (see pathtrace_sparse_mac.m).
// Compiled with: -std=c23 -fobjc-arc -Wall -Wextra -Werror
#import "impact_sim_internal.h"
#include <math.h>
#include <stdlib.h>
#include <string.h>

#pragma GCC visibility push(hidden)

// Headless D3 witness for gpu_pathtrace_tests_sparse.blood. A width-4, height-1
// lock exchange; x increases in the heavy-current direction. Threshold the front
// at half concentration, linearly interpolating adjacent cell centres.
static double sp_front(const float *f, int y, bool heavy) {
    int k = 128 * (y + 32*16);
    for (int j=0; j<127; ++j) {
        int x = heavy ? 127-j : j;
        double a = heavy ? f[k+x] : 1-f[k+x];
        double b = heavy ? f[k+x-1] : 1-f[k+x+1];
        if (a<.5 && b>=.5) return (63.5-j-(.5-a)/(b-a))/32.0;
    }
    return NAN;
}

static bool sp_lock(double *o, char *err, size_t cap) {
    BsSparseVol v={0};
    if (!bs_sparse_vol_init(&v,128,32,32,256,err,cap)) return false;
    uint8_t mask[256]; memset(mask,1,sizeof mask);
    float *f=malloc(128*32*32*sizeof(*f));
    if (!f) { bs_err_set(err,cap,"D3 lock allocation"); return false; }
    for (int i=0;i<128*32*32;++i)
        f[i]=(i%128)<64;
    bool ok=bs_sparse_vol_activate(&v,mask,0,err,cap) && bs_sparse_vol_write_dense(&v,BsSpS0,f);
    BsSparseParams p={.dt=1.0f/120, .h=1.0f/32, .buoy_s=-1, .pcg_iters=24, .want_stats=1};
    BsSparseStats stats={0};
    double x0=0, x1=0;
    for (int i=0;ok && i<240;++i) @autoreleasepool {
        ok=bs_sparse_vol_step(&v,&p,&stats,err,cap);
        if (!ok) break;
        o[2]=fmax(o[2],stats.res_rel);
        o[3]=fmax(o[3],fabs(stats.mass/65536.0-1));
        // Measure the slumping speed over t sqrt(g'/H) = [1,2], after gate release.
        if (ok && i==119) {
            ok=bs_sparse_vol_read_dense(&v,BsSpS0,f,0);
            x0=sp_front(f,0,true); x1=sp_front(f,31,false);
        }
    }
    if (ok && bs_sparse_vol_read_dense(&v,BsSpS0,f,0)) {
        o[0]=sp_front(f,0,true)-x0;
        o[1]=sp_front(f,31,false)-x1;
    } else ok=false;
    free(f);
    bs_sparse_vol_release(&v);
    return ok;
}

static bool sp_torque(double *o, char *err, size_t cap) {
    enum { N=64, Count=N*N*16 };
    BsSparseVol v={0};
    if (!bs_sparse_vol_init(&v,N,N,16,128,err,cap)) return false;
    uint8_t mask[128]; memset(mask,1,sizeof mask);
    float *f=malloc(2*Count*sizeof(float));
    if (!f) { bs_err_set(err,cap,"D3 torque allocation"); return false; }
    float *g=f+Count;
    bool ok=bs_sparse_vol_activate(&v,mask,0,err,cap);
    for (int j=0; ok && j<3; ++j) @autoreleasepool {
        for (int i=0;i<Count;++i)
            f[i]=(i%N)<N/2;
        ok=bs_sparse_vol_reset(&v,err,cap) && bs_sparse_vol_write_dense(&v,BsSpS0,f);
        BsSparseParams p={.dt=1.0f/480,.h=1.0f/N,.rho_l=1,.rho_h=(float)(1<<j),.gravity=1,
                          .variable_rho=1,.hydro_ref=1,.pcg_iters=24,.want_stats=1};
        for (int k=0;ok && k<20;++k) @autoreleasepool {
            BsSparseStats st;
            ok=bs_sparse_vol_step(&v,&p,&st,err,cap);
            if (!ok) break;
            o[10]=fmax(o[10],st.res_rel);
            if (k!=0 && k!=19) continue;
            ok=bs_sparse_vol_read_dense(&v,BsSpU0,f,0) && bs_sparse_vol_read_dense(&v,BsSpV0,g,0);
            double sum=0;
            for (int i=0;i<Count;++i) if ((i%N) && (i/N)%N) {
                double rot=N*((g[i]-g[i-1])-(f[i]-f[i-N]));
                sum+=rot*rot;
            }
            o[4+2*j+(k==19)]=.5*sum/Count;
        }
    }
    free(f);
    bs_sparse_vol_release(&v);
    return ok;
}

static bool sp_check_scan(char *err, size_t cap) {
    // A later valid mask must not hide an earlier overflow in the same command buffer.
    BsSparseVol v={0};
    if (!bs_sparse_vol_init(&v,16,16,16,5,err,cap)) return false;
    uint8_t all[]={1,1,1,1,1,1,1,1}, subset[]={0,1,1,0,0,0,0,1};
    id<MTLCommandBuffer> cb=[bs_metal_queue() commandBuffer];
    BsSparseParams p={.h=1,.dt=.01f,.pcg_iters=2};
    if (!bs_sparse_encode_activate(&v,cb,all,0,false,err,cap) ||
        !bs_sparse_encode_activate(&v,cb,subset,0,false,err,cap) ||
        !bs_sparse_encode_step(&v,cb,&p,err,cap)) return false;
    [cb commit];
    if (bs_sparse_vol_sync(&v,err,cap) || v.overflow!=1 || v.nbricks) return false;
    return bs_sparse_vol_reset(&v,err,cap) && bs_sparse_vol_activate(&v,subset,0,err,cap) &&
           bs_sparse_vol_sync(&v,err,cap) && v.nbricks==3 && !v.overflow;
}

BLOODSHOT_EXPORT uint64_t bloodshot_sparse_probe(double *out, uint64_t n) {
    @autoreleasepool {
        if (!out || n<11) return 0;
        memset(out,0,11*sizeof(double));
        char err[BS_ERROR_CAP]={0};
        if (sp_lock(out,err,sizeof err) && sp_torque(out,err,sizeof err) && sp_check_scan(err,sizeof err)) {
            printf("D3 Fr %.7f %.7f residual %.7g drift %.7g enstrophy %.7g->%.7g %.7g->%.7g %.7g->%.7g "
                   "torque residual %.7g; overflow rejected and reset\n",out[0],out[1],out[2],out[3],out[4],
                   out[5],out[6],out[7],out[8],out[9],out[10]);
            return 1;
        }
        fprintf(stderr,"D3 probe failed: %s\n",err);
        return 0;
    }
}

// Small analytic fixtures in the actual GPU path. All CPU writes below are
// between a completed readback and the next submission on the D3 queue.
static bool sp_interval(BsImpactSim *s, const BsImpactState *p, char *e, size_t cap) {
    BsImpactStats st;
    id<MTLCommandBuffer> cb=[bs_metal_queue() commandBuffer];
    if (!bs_impact_encode(s,cb,p,2,false,e,cap)) return false;
    [cb commit];
    return bs_impact_readback(s,&st,e,cap) && st.complete && st.max_cfl<=.641f;
}
static bool sp_slice(BsImpactSim *s, uint32_t end, double *out, char *e, size_t cap) {
    BsImpactGrid *g=s->grid;
    BsSparseVol *v=&g->vol;
    uint32_t x=v->dim[0]/2, z=v->dim[2]/2;
    float *liquid=v->f[BsSpT0].contents;
    for (uint32_t k=0;k<2;++k) {
        uint32_t i=bs_sparse_cell_index(v,x-1+k,12,z+2);
        if (i>=v->nbricks*512u) return false;
        for (uint32_t j=0;j<512;++j)
            liquid[(i&~511u)+j]=k!=end?0.0f:(end?1.0f:1.0f/3.0f);
    }
    id<MTLCommandBuffer> cb=[bs_metal_queue() commandBuffer];
    if (!bs_impact_capture(s,cb,end,e,cap)) return false;
    id<MTLBuffer> b=[bs_metal_device() newBufferWithLength:48 options:MTLResourceStorageModeShared];
    float h=g->view.info.origin_h.w;
    simd_float3 lo={-.75f*h,12.5f*h,2.5f*h}, hi={.75f*h,12.5f*h,2.5f*h};
    if (end && !bs_impact_downsample_to_dense3d(s,cb,b,(simd_uint3){3,1,1},lo,hi,.5f,e,cap)) return false;
    [cb commit];
    BsImpactStats stats;
    if (!bs_impact_readback(s,&stats,e,cap)) return false;
    if (end) {
        const simd_float4 *p=b.contents;
        for (int i=0;i<3;++i)
            out[3+i]=p[i].x;
        uint32_t page=(x>>3)+v->bdim[0]*(1+v->bdim[1]*(z>>3));
        const float *max=g->view.majorant.contents;
        out[6]=fmin(max[page-1],max[page]);
        out[7]=((uint32_t *)g->view.pages[0].contents)[page]!=((uint32_t *)g->view.pages[1].contents)[page];
    }
    return true;
}

// A linear ramp at the far +X,+Y corner stresses fractional coordinates
// hundreds of cells from the origin. Extinction exceeds the FP16 range in m^-1.
static bool sp_corner(BsImpactSim *s, double *out, char *e, size_t cap) {
    BsImpactGrid *g=s->grid+1;
    BsSparseVol *v=&g->vol;
    uint8_t *mask=calloc(v->npages,1);
    if (!mask) return false;
    mask[v->npages-1]=1;
    bool ok=bs_sparse_vol_activate(v,mask,0,e,cap);
    free(mask);
    if (!ok || !bs_sparse_vol_sync(v,e,cap) || v->nbricks!=1) return false;
    memset(g->walls.contents,0,512);
    memset(g->outer.contents,0,192*sizeof(float));
    memset(g->q.contents,0,512*sizeof(simd_float4));
    for (int i=0;i<512;++i)
        ((float *)v->f[BsSpS0].contents)[i]=300.0f;
    simd_float4 base=g->view.info.origin_h;
    simd_float3 p={273.122f,298.0f,273.0f};
    float *liquid=v->f[BsSpT0].contents;
    id<MTLBuffer> b=[bs_metal_device() newBufferWithLength:16 options:MTLResourceStorageModeShared];
    if (!b) return false;
    // In colour-split order (i & 3) is floor(local x / 2).
    for (int k=0;k<2;++k) {
        for (int i=0;i<512;++i)
            liquid[i]=!k && (i&3)<2 ? 300.0f : 0;
        id<MTLCommandBuffer> cb=[bs_metal_queue() commandBuffer];
        if (!bs_impact_capture(s,cb,k,e,cap)) return false;
        if (k && !bs_impact_downsample_to_dense3d(s,cb,b,(simd_uint3){1,1,1},p,p,.125f,e,cap)) return false;
        [cb commit];
        BsImpactStats st;
        if (!bs_impact_readback(s,&st,e,cap)) return false;
    }
    double x=((double)p.x-base.x)/base.w-(v->dim[0]-4.5);
    double expected=90000.0*.875*(1-x);
    out[13]=fabs(*(const float *)b.contents-expected)/90000.0;
    return x>0 && x<1 && ((const float *)g->view.majorant.contents)[v->npages-1]>=90000;
}

static bool sp_interface(double *out, char *e, size_t cap) {
    BsImpactSim s={0};
    if (!bs_impact_init(&s,.35f,5000,1200,e,cap)) return false;
    BsImpactSolid obstacles[]={
        {.shape=BsImpactBox,.a={4,0,-1},.b={5,5,1}},
        {.shape=BsImpactTriangle,.a={-5,1,-1},.b={-5,1,1},.c={-5,5,0}},
        {.shape=BsImpactCylinder,.a={-4,1,6},.b={-3,4,6},.radius=.8f}
    };
    if (!bs_impact_stamp_mesh(&s,obstacles,3)) return false;
    BsImpactState p={.nozzle_origin={0,17.8f,0},.nozzle_axis={0,-1,0},.nozzle_radius=.46f,
        .nozzle_back_radius=4.5f,.nozzle_back_offset=1.54f,
        .mass_flux=980,.jet_speed=180,.jet_temp_k=1200,.water_temp_k=293,.ambient_temp_k=299,
        .ambient_rh=.84f,.dt_s=.001f};
    if (!sp_interval(&s,&p,e,cap) || bs_impact_stamp_mesh(&s,obstacles,1)) return false;
    BsSparseVol *v=&s.grid[0].vol;
    uint32_t x=v->dim[0]/2, z=v->dim[2]/2;
    const uint8_t *wall=s.grid[0].walls.contents;
    const uint32_t solid[]={bs_sparse_cell_index(v,x+12,4,z),bs_sparse_cell_index(v,x-15,6,z),bs_sparse_cell_index(v,x-10,7,z+17)};
    for (int i=0;i<3;++i)
        if (solid[i]>=512*v->nbricks || !(wall[solid[i]] & 64)) return false;
    // The two adjacent cells agree on the zero-thickness backing even
    // with the engines off. A face constraint leaves both cells fluid.
    uint32_t face=(uint32_t)roundf((p.nozzle_origin.y+p.nozzle_back_offset)/.35f);
    uint32_t above=bs_sparse_cell_index(v,x,face,z), below=bs_sparse_cell_index(v,x,face-1,z);
    if (above>=512*v->nbricks || below>=512*v->nbricks ||
        (wall[above] & 68u)!=4u || (wall[below] & 72u)!=8u) return false;
    uint32_t id=bs_sparse_cell_index(v,x,12,z+2);
    if (id>=512*v->nbricks) return false;
    // 1 kg dry carrier + .03 kg vapour at 293.15 K. Independent constant-H
    // Magnus root is 302.403243 K with .004048745 kg/m^3 condensed.
    simd_float4 *state=s.grid[0].q.contents;
    double added=(.03f-state[id].y)*pow(.35f,3);
    state[id]=(simd_float4){1,.03f,-17.064f,0};
    if (!sp_interval(&s,&p,e,cap)) return false;
    id=bs_sparse_cell_index(v,x,12,z+2);
    if (id>=512*v->nbricks) return false;
    out[0]=((const float *)v->f[BsSpS0].contents)[id];
    out[1]=((const float *)v->f[BsSpT0].contents)[id];
    out[2]=((const simd_float4 *)s.grid[0].q.contents)[id].z;
    if (!sp_slice(&s,0,out,e,cap)) return false;

    // Put the moving inlet across the roof. Both levels receive a fraction
    // of its normalized stencil. A new negative-Z island reorders the slots.
    float roof=v->dim[1]*.35f;
    p.thrust_throttle=1;
    for (int k=0;k<4;++k) {
        p.nozzle_origin=(simd_float3){.07f*k,roof-.15f+.1f*k,-32};
        p.sim_time_s+=p.dt_s;
        if (!sp_interval(&s,&p,e,cap)) return false;
    }
    for (int k=0;k<2;++k) {
        BsImpactGrid *g=s.grid+k;
        const simd_float4 *ledger=g->budget.contents;
        double h=g->view.info.origin_h.w, mass=0;
        for (uint32_t j=0;j<g->vol.cap*16;++j)
            mass+=ledger[j].x;
        out[8+k]=mass*h*h*h;
    }
    BsImpactBalance b;
    if (!bs_impact_balance(&s,&p,&b)) return false;
    out[10]=b.wall_speed;
    BsImpactInventory ext;
    if (!bs_impact_exterior_balance(&s,&ext)) return false;
    out[11]=fabs(b.water-b.water_initial-b.water_in+b.water_out-added)+
            fabs(ext.water-ext.water_initial-ext.water_in+ext.water_out);
    // The register stores dt/h times area-averaged mass flux, not samples
    // of the last fine substep. Require actual transport across the interface.
    const simd_float4 *reg=s.flux.contents;
    for (size_t j=0;j<s.flux.length/32;++j)
        out[12]+=fabsf(reg[2*j].y);
    if (!sp_slice(&s,1,out,e,cap) || !sp_corner(&s,out,e,cap)) return false;
    printf("Phase %.6g K liquid %.8g H %.7g; shutter %.6g %.6g %.6g bound %.6g remap %.0f; "
           "inlet H2O %.7g + %.7g kg wall %.4g far ramp %.6g\n",out[0],out[1],out[2],out[3],out[4],out[5],
           out[6],out[7],out[8],out[9],out[10],out[13]);
    return true;
}
BLOODSHOT_EXPORT uint64_t bloodshot_sparse_interface(double *out, uint64_t n) {
    if (!out || n<14) return 0;
    @autoreleasepool {
        char err[BS_ERROR_CAP]={0};
        memset(out,0,14*sizeof(double));
        if (sp_interface(out,err,sizeof err)) return 1;
        fprintf(stderr,"D3 interface probe: %s\n",err);
    }
    return 0;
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

static bool stamp_probe_solids(BsImpactSim *s) {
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
        simd_float3 cross = (simd_float3){-.206f,0,-.979f}*(6.8f*i), along = (simd_float3){.979f,0,-.206f}*sign;
        simd_float3 foot = cross + 14.8f*along + (simd_float3){0,1.15f,0};
        simd_float3 tip = cross + 9.4f*along + (simd_float3){0,13.1f,0};
        pad[n++] = (BsImpactSolid){.shape=BsImpactCylinder,.a=foot,.b=tip,.radius=1.08f};
        pad[n++] = (BsImpactSolid){.shape=BsImpactBox,.a=foot-1.6f,.b=foot+(simd_float3){1.6f,.7f,1.6f}};
    }
    for (int k=0; k<4; ++k) {
        simd_float3 p = {-18.81f+((k&1)?7:-7),7,25.89f+((k&2)?7:-7)};
        pad[n++] = (BsImpactSolid){.shape=BsImpactBox,.a=p-1,.b=p+(simd_float3){1,27,1}};
    }
    return bs_impact_stamp_mesh(s,pad,n);
}

static bool im_probe(float throttle, float spray, double *out, uint64_t *hash, char *err, size_t cap) {
    BsImpactSim s={0};
    if (!bs_impact_init(&s,.35f,6200,1700,err,cap) || !stamp_probe_solids(&s)) return false;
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
            if (!bs_impact_downsample_to_dense3d(&s,cb,probe[j],(simd_uint3){160,96,1},(simd_float3){-28,0,.12f},
                                                 (simd_float3){28,33.6f,.12f},.5f*j,err,cap)) return false;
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
    const simd_float4 *a=probe[0].contents, *mid=probe[1].contents, *z=probe[2].contents;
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
