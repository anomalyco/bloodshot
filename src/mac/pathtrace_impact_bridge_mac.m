// D3 optical shutters. The matching writer is scripts/starbase/impact.m.
// Load both endpoints together; no previous draw is needed for a seek.
#import "impact_sim_internal.h"
#import "plume_internal.h"
#include <math.h>
#include <stdio.h>
#include <string.h>

#pragma GCC visibility push(hidden)

static bool read_grid(FILE *in, BsSparseView *v, float pitch) {
    if (fread(&v->info,sizeof v->info,1,in)!=1) return false;
    simd_uint3 d=v->info.dim.xyz;
    simd_float4 o=v->info.origin_h;
    if (simd_any(d==0) || simd_any(d>1024) || simd_any((d&7)!=0) ||
        o.w!=pitch || o.x!=-.5f*pitch*d.x || o.y!=0 || o.z!=-.5f*pitch*d.z) return false;
    uint32_t pages=d.x*d.y*d.z/512;
    for (int t=0;t<2;t++) {
        uint32_t count=0,live=0;
        if (fread(&count,4,1,in)!=1 || !count || count>pages || count>60000) return false;
        if (!bs_shared_buf_ensure(&v->pages[t],pages*4)) return false;
        uint32_t *map=v->pages[t].contents;
        if (fread(map,4,pages,in)!=pages) return false;
        for (uint32_t i=0;i<pages;i++)
            if (map[i]!=UINT32_MAX && map[i]!=live++) return false;
        if (live!=count || !bs_shared_buf_ensure(&v->optics[t],count*512ull*sizeof(BsSparseOptic))) return false;
        BsSparseOptic *out=v->optics[t].contents;
        for (uint32_t i=0;i<count;i++) {
            _Float16 sigma[512];
            if (fread(sigma,sizeof sigma,1,in)!=1) return false;
            for (int j=0;j<512;j++) {
                if (!(sigma[j]>=0 && sigma[j]<=65504)) return false;
                out[512*i+j]=(BsSparseOptic){.sigma_cm=sigma[j]};
            }
        }
    }
    return bs_shared_buf_ensure(&v->majorant,pages*4) && fread(v->majorant.contents,4,pages,in)==pages;
}

bool bs_impact_light_field(id<MTLCommandBuffer> cb, const BsFireBox *box, float age, float diameter,
                           id<MTLTexture> field, char *err, size_t cap) {
    const char *dir=getenv("BLOODSHOT_IMPACT_DIR"), *control=getenv("BLOODSHOT_IMPACT_CONTROL");
    bool off=control && !strcmp(control,"1");
    uint32_t frame=(uint32_t)lroundf(age*60.f);
    char path[4096];
    if (!dir || !dir[0] || snprintf(path,sizeof path,"%s/%sf%u.d3",dir,off?"off-":"",frame)>=(int)sizeof path) {
        bs_err_set(err,cap,"Set BLOODSHOT_IMPACT_DIR to the directory of D3 optical shutters");
        return false;
    }
    BsSparseView view[2]={0};
    uint32_t header[4];
    FILE *in=fopen(path,"rb");
    bool ok=in && fread(header,sizeof header,1,in)==1 && header[0]==0x31443342 && header[1]==frame &&
        header[2]==off && header[3]==120 && read_grid(in,view,.35f) && read_grid(in,view+1,.35f*3) &&
        fgetc(in)==EOF && !ferror(in);
    if (in) fclose(in);
    if (!ok) {
        snprintf(err,cap,"Missing or invalid D3 shutter: %s",path);
        return false;
    }
    static const char sampling[] = {
#embed "shaders/pathtrace_sparse_sample.metal.inc"
    };
    static const char projection[] = {
#embed "shaders/pathtrace_impact_bridge.metal.inc"
    };
    NSString *src=[@[ @"#include <metal_stdlib>\nusing namespace metal;",
        bs_embed_msl(sampling,sizeof sampling),bs_embed_msl(projection,sizeof projection)] componentsJoinedByString:@"\n"];
    id<MTLComputePipelineState> pipe=bs_metal_compile_pipeline(src,@"im_light_field",err,cap);
    if (!pipe) return false;
    id<MTLComputeCommandEncoder> ce=bs_metal_compute(cb,"D3 extinction shutter",err,cap);
    if (!ce) return false;
    [ce setComputePipelineState:pipe];
    simd_float4 domain[]={box->lo*10,box->span*10};
    // The checkpoint stores 300 m²/kg at the solver's 10 µm diameter.
    // With Qext=2 the same liquid mass has 3/(rho_water * d) m²/kg.
    // Carry the size chosen for the phase function through all light paths.
    domain[1].w=diameter>0 ? 10.f/diameter : 1.f;
    [ce setBytes:domain length:sizeof domain atIndex:0];
    bs_impact_bind_view(ce,view,1);
    bs_impact_bind_view(ce,view+1,7);
    [ce setTexture:field atIndex:0];
    [ce dispatchThreads:MTLSizeMake(field.width,field.height,field.depth/2)
          threadsPerThreadgroup:MTLSizeMake(8,4,4)];
    [ce endEncoding];
    if (getenv("BLOODSHOT_GPU_INFO"))
        fprintf(stderr,"D3 f%u %lux%lux%lu x2, Metal %llu bytes\n",frame,(unsigned long)field.width,
                (unsigned long)field.height,(unsigned long)field.depth/2,
                (unsigned long long)bs_metal_device().currentAllocatedSize);
    return true;
}

#pragma GCC visibility pop
