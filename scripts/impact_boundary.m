// Translate the same moist parcel past a refinement boundary and repeat with
// that boundary shifted. The test window stays fixed in world coordinates.
// Build as for the impact driver, substituting this file for impact.m.
#import "impact_sim_internal.h"
#include <math.h>
#include <stdio.h>

static void parcel(BsImpactGrid *g) {
    BsSparseVol *v=&g->vol;
    const uint32_t *bc=v->bco.contents;
    float *vy=v->f[BsSpV0].contents, *outer=g->outer.contents;
    simd_float4 *q=g->q.contents, a=g->view.info.origin_h;
    for (uint32_t j=0;j<v->nbricks;j++) {
        simd_float3 base=a.xyz+8*a.w*(simd_float3){bc[j]&1023,(bc[j]>>10)&1023,bc[j]>>20};
        for (int k=0;k<512;k++) {
            unsigned z=(k>>5)&7, y=(k>>2)&7, x=(k&3)*2+(((k>>8)+y+z)&1);
            simd_float3 p=base+a.w*((simd_float3){x,y,z}+.5f);
            unsigned i=512*j+k;
            // A smooth vertical jet and its annular return current.
            float r2=simd_length_squared(p.xz)/36.f;
            float speed=32*(1-r2)*expf(-r2);
            float s=(p.y-61.f)/4;
            float liquid=.018f*expf(-r2-s*s);
            q[i].y+=liquid;
            q[i].z+=liquid*4.184f*(293.15f-373.15f);
            vy[i]=speed;
            if (y==7) outer[192*j+64+8*x+z]=speed;
        }
    }
}

static bool step(BsImpactSim *s, char *err) {
    BsImpactState p={.nozzle_axis={0,-1,0},.nozzle_radius=.6f,.ambient_rh=1,.dt_s=1.f/120,
        .jet_temp_k=293.15f,.ambient_temp_k=293.15f,.water_temp_k=293.15f};
    BsImpactStats st={0};
    bool resume=false;
    do {
        id<MTLCommandBuffer> cb=[bs_metal_queue() commandBuffer];
        if (!bs_impact_encode(s,cb,&p,1,resume,err,1024)) return false;
        [cb commit];
        if (!bs_impact_readback(s,&st,err,1024)) return false;
        resume=true;
    } while (!st.complete);
    return true;
}

static double test(float height,char *err) {
    BsImpactSim s={0};
    if (!bs_impact_init_region(&s,.35f,(simd_float3){33,height,33},6000,6000,false,err,1024)) return 0;
    for (int l=0;l<2;l++) {
        BsImpactGrid *g=s.grid+l;
        BsSparseVol *v=&g->vol;
        // Request support without stamping a solid or running an inlet.
        uint8_t *flags=(uint8_t *)g->solid.contents+64*v->npages;
        simd_float4 a=g->view.info.origin_h;
        for (uint32_t j=0;j<v->npages;j++) {
            simd_float3 b={j%v->bdim[0],j/v->bdim[0]%v->bdim[1],j/(v->bdim[0]*v->bdim[1])};
            simd_float3 p=a.xyz+(8*b+4)*a.w;
            flags[j]=fabsf(p.x)<21 && fabsf(p.z)<21 && fabsf(p.y-67.2f)<20;
        }
    }
    if (!step(&s,err)) return 0;
    for (int l=0;l<2;l++) parcel(s.grid+l);
    for (int t=0;t<32;t++) if (!step(&s,err)) return 0;
    BsSparseVol *v=&s.grid[1].vol;
    float *q=v->f[BsSpT0].contents;
    uint32_t *bc=v->bco.contents;
    double mass[2]={0};
    for (uint32_t j=0;j<v->nbricks;j++) for (int k=0;k<512;k++) {
        int z=(k>>5)&7,y=(k>>2)&7,x=(k&3)*2+(((k>>8)+y+z)&1);
        int row=8*((bc[j]>>10)&1023)+y-63;
        if ((unsigned)row>1) continue;
        float dx=8*(bc[j]&1023)+x+.5f-.5f*v->dim[0], dz=8*(bc[j]>>20)+z+.5f-.5f*v->dim[2];
        if (dx*dx+dz*dz<=16) mass[row]+=q[512*j+k]*1.05*1.05*1.05;
    }
    printf("ceiling=%.2f m, 66.675/67.725 m: %.8f/%.8f kg, ratio=%.5f, overflow=%u/%u\n",
        s.grid[0].view.info.dim.y*.35f,mass[0],mass[1],mass[0]/mass[1],s.grid[0].vol.overflow,v->overflow);
    bs_impact_release(&s);
    return mass[1]>.01 && mass[0]>.01 ? mass[0]/mass[1] : 0;
}

int main(void) { @autoreleasepool {
    char err[1024]={0};
    double a=test(67,err), b=test(100,err);
    if (a>.5 && a<2 && b>.5 && b<2) return 0;
    fprintf(stderr,"D3 boundary control failed: %s\n",err);
    return 1;
}}
