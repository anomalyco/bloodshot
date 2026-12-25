// Linux custom stamp ABI. All slots except the selected output are immutable
// during a view. In a bake each clock tick is a separate dispatch.
struct BmCustomUni {
    uint w,h,x0,y0,rw,rh,stride;
    float scale,time_s,alpha,rx,ry,rw_pt,rh_pt,params[16],zoom,change[5];
};
struct AbiWork {
    BmCustomUni stamp;
    uint4 tick,extent,plane[10];  // width, height, word offset, (slices<<8) | levels
};
[[vk::binding(1)]] StructuredBuffer<AbiWork> abiArgs;
#if HDR
[[vk::binding(0)]] RWStructuredBuffer<float4> abiPixels;
[[vk::binding(2)]] StructuredBuffer<float4> abiSource;
float4 abiPack(float4 v){return f16tof32(f32tof16(clamp(v,-65504.f,65504.f)));}
float4 abiRGBA(float4 v){return v;}
#else
[[vk::binding(0)]] RWStructuredBuffer<uint> abiPixels;
[[vk::binding(2)]] StructuredBuffer<uint> abiSource;
uint abiPack(uint4 v){v&=255u;return v.x|(v.y<<8u)|(v.z<<16u)|(v.w<<24u);}
uint4 abiRGBA(uint v){return (v>>uint4(0,8,16,24))&255u;}
#endif
[[vk::binding(3)]] StructuredBuffer<float> abiData;
[[vk::binding(4)]] StructuredBuffer<float> abiLook;
float abiAt(uint a) {
#if LOOK
    if(a>=0x80000000u) return abiLook[a&0x7fffffffu];
#endif
    return abiData[a];
}
#if SCATTER
[[vk::binding(5)]] RWStructuredBuffer<uint> abiSum;
void abiAdd(uint j,uint k){InterlockedAdd(abiSum[j],k);}
void abiStore(uint j,uint k){uint old;InterlockedExchange(abiSum[j],k,old);}
#else
[[vk::binding(5)]] StructuredBuffer<uint> abiSum;
#endif
#if INDEX
[[vk::binding(6)]] RWStructuredBuffer<uint2> abiIndex;
#else
[[vk::binding(6)]] StructuredBuffer<uint2> abiIndex;
#endif
#if BAKE
[[vk::binding(7)]] RWStructuredBuffer<uint> abiAtlas;
#else
[[vk::binding(7)]] StructuredBuffer<uint> abiAtlas;
#endif
[[vk::binding(8)]] StructuredBuffer<float4> abiPlate;
uint4 abiInfo(uint id){return abiArgs[0].plane[id];}
uint abiLevels(uint id){return abiInfo(id).w&255u;}
uint abiLayers(uint id){return abiInfo(id).w>>8u;}
uint2 abiSize(uint id,uint lod=0u){return max(1u,abiInfo(id).xy>>min(lod,15u));}
uint abiWords(uint id){return (id==4 || id==5) ? 4 : ((id>=8 || MAPPED) ? 1 : 2);}
uint abiAddress(uint id,uint2 p,uint layer,uint lod) {
    uint4 info=abiInfo(id);
    uint layers=info.w>>8u,offset=0u;
    uint2 dims=info.xy;
    for(uint j=0u;j<lod;j++){
        offset+=layers*dims.x*dims.y;
        dims=max(1u,dims>>1u);
    }
    return info.z+(offset+layer*dims.x*dims.y+p.y*dims.x+p.x)*abiWords(id);
}
float2 abiPair(uint x){return f16tof32(uint2(x,x>>16)&65535u);}
float4 abiFetch(uint id,uint2 p,uint layer,uint lod){
    if(lod>=abiLevels(id) || layer>=abiLayers(id) || any(p>=abiSize(id,lod))) return 0;
#if PLATE
    if(id==1) return abiPlate[p.y*abiInfo(id).x+p.x];
#endif
    uint i=abiAddress(id,p,layer,lod);
    uint x=abiAtlas[i];
    if(MAPPED) return float4((x>>uint4(0,8,16,24))&255u)/255.f;
    if(id==8) return float4(abiPair(x).x,0,0,1);
    if(id==9) return float4(abiPair(x),0,1);
    if(id==4 || id==5) return asfloat(uint4(x,abiAtlas[i+1],abiAtlas[i+2],abiAtlas[i+3]));
    return float4(abiPair(x),abiPair(abiAtlas[i+1]));
}
float4 abiRead(uint id,uint2 p,uint k=0u,uint lod=0u){
    bool arrayTex=id==3||id>=8;
    return abiFetch(id,p,arrayTex?k:0,arrayTex?lod:k);
}
#if BAKE
uint abiHalf(float2 p){uint2 v=f32tof16(p);return v.x|(v.y<<16);}
void abiWrite(uint id,float4 v,uint2 p,uint layer=0u){
    if(layer>=abiLayers(id)||any(p>=abiSize(id))) return;
    uint i=abiAddress(id,p,layer,0);
    if(id==4u || id==5u) {
        abiAtlas[i]=asuint(v.x);abiAtlas[i+1]=asuint(v.y);
        abiAtlas[i+2]=asuint(v.z);abiAtlas[i+3]=asuint(v.w);
    } else {
        abiAtlas[i]=abiHalf(v.xy);
        if(id<8) abiAtlas[i+1]=abiHalf(v.zw);
    }
}
#endif
#if !BAKE
void abiWrite(uint id,float4 v,uint2 p,uint layer=0u);
#endif
int2 abiTexel(int2 p,int2 dim,uint s){
    if(s&32u) return p;
    int2 q=clamp(p,0,dim-1);
    if(s&1u) q.x=((p.x%dim.x)+dim.x)%dim.x;
    if(s&2u) q.y=((p.y%dim.y)+dim.y)%dim.y;
    return q;
}
float4 abiFilter(uint id,uint s,float2 uv,uint layer,uint lod){
    int2 dim=int2(abiSize(id,lod));
    float2 a=(s&4u)?uv:uv*dim;
    if(s&8u) return abiFetch(id,abiTexel(int2(floor(a)),dim,s),layer,lod);
    a-=.5;
    int2 p=int2(floor(a));
    float2 f=frac(a);
    float4 x=abiFetch(id,abiTexel(p,dim,s),layer,lod);
    float4 y=abiFetch(id,abiTexel(p+int2(1,0),dim,s),layer,lod);
    float4 z=abiFetch(id,abiTexel(p+int2(0,1),dim,s),layer,lod);
    float4 w=abiFetch(id,abiTexel(p+1,dim,s),layer,lod);
    return lerp(lerp(x,y,f.x),lerp(z,w,f.x),f.y);
}
float4 abiSample(uint id,uint s,float2 uv,float z=0,float level=0){
    bool arrayTex=id==3||id>=8;
    uint layer=arrayTex?uint(z):0u;
    float m=clamp(arrayTex?level:z,0.f,float(abiLevels(id)-1u));
    if(!(s&16u)) return abiFilter(id,s,uv,layer,uint(round(m)));
    uint j=uint(m);
    float4 a=abiFilter(id,s,uv,layer,j);
    if(m<=j) return a;
    return lerp(a,abiFilter(id,s,uv,layer,j+1),m-j);
}
#define abiChoose(x,y,b) ((b)?(y):(x))
float copysign(float x,float y){return asfloat((asuint(x)&0x7fffffffu)|(asuint(y)&0x80000000u));}
// Avoid vector OpLogicalAnd emitted by glslc's isfinite lowering on Naga.
#define isfinite(x) ((asuint(x)&0x7fffffffu)<0x7f800000u)

#if VOLUME
// Slots 0 and 1 are filtered 3-D fields, never a 2-D plate or baked field.
// The prepass writes one packed half4 per voxel, then the encoder copies it
// to the base level and builds the mip chain before the next dispatch.
[[vk::binding(9)]] Texture3D<float4> abiField;
[[vk::binding(10)]] Texture3D<float4> abiIllumination;
[[vk::binding(11)]] SamplerState abiLinear;
uint abiDepth(uint id,uint lod=0u){return max(1u,abiLayers(id)>>min(15u,lod));}
uint3 abiVolumeSize(uint id,uint lod){return uint3(abiSize(id,lod),abiDepth(id,lod));}
#if BAKE
void abiWrite(uint id,float4 value,uint3 p){
    uint3 n=abiVolumeSize(id,0);
    if(any(p>=n)) return;
    uint i=2*((p.z*n.y+p.y)*n.x+p.x);
    abiAtlas[i]=abiHalf(value.xy);
    abiAtlas[i+1]=id==0u?abiHalf(float2(0,1)):abiHalf(value.zw);
}
#else
void abiWrite(uint id,float4 value,uint3 p);
#endif
float4 abiRead(uint id,uint3 p,uint lod=0u) {
    if(lod>=abiLevels(id)||any(p>=abiVolumeSize(id,lod))) return 0;
    if(id==0u) return abiField.Load(int4(p,lod));
    return abiIllumination.Load(int4(p,lod));
}
float4 abiLevel(uint id,uint flags,float3 uv,uint lod) {
    float3 size=float3(abiVolumeSize(id,lod));
    if(flags&8u) {
        int3 p=int3(floor(uv*size));
        if(!(flags&32u)) p=clamp(p,0,int3(size)-1);
        return abiRead(id,uint3(p),lod);
    }
    // wgpu's edge sampler extends the boundary texel. At the edge of
    // each level multiply by the tent's in-bounds weight on each axis.
    float3 w=(flags&32u)?saturate(min(uv,1.-uv)*size+.5):float3(1,1,1);
    float4 v;
    if(id==0u) v=abiField.SampleLevel(abiLinear,uv,lod);
    else v=abiIllumination.SampleLevel(abiLinear,uv,lod);
    return v*(w.x*w.y*w.z);
}
float4 abiSample(uint id,uint flags,float3 uv,float level=0) {
    float lod=clamp(level,0.f,float(abiLevels(id)-1u));
    if(!(flags&16u)) return abiLevel(id,flags,uv,uint(round(lod)));
    uint a=uint(lod);
    float4 v=abiLevel(id,flags,uv,a);
    if(lod<=a) return v;
    return lerp(v,abiLevel(id,flags,uv,a+1u),lod-a);
}
#endif
