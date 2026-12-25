// Measurement-only Metal entry point. No chart, reference image, or history
// comes from disk. One row per ray; the caller computes statistics in Blood.
kernel void measure_transport(constant Camera &cam [[buffer(0)]],
                              device float4 *out [[buffer(1)]],
                              texture2d_array<half> bars [[texture(0)]],
                              uint i [[thread_position_in_grid]]) {
    uint key=hash32(i+0x50885431u);
    float3 p=float3(7*uniform01(4*i+1),5*uniform01(4*i+2),3*uniform01(4*i+3));
    float3 dir=normalize(float3(.6f,-.4f,-1.f));
    float L=cam.air.w;
    float tau=L*(cam.air.x+cam.air.y);
    float reference=0, mc=0;
    [[unroll(1)]] for (uint j=0;j<1024;++j)
        reference+=density(cam,p+dir*(L*((j+.5f)/1024)));
    // Equal budget: 2 endpoints + 8*1.31945 comb samples on average.
    for (uint j=0;j<13;++j)
        mc+=density(cam,p+dir*(L*uniform01(key+j+821)));
    out[2*i]=float4(exp(-tau*(reference/1024)),air_segment(cam,p,dir,L,uint2(key),8),
                    exp(-tau*(mc/13)),exp(-tau*density(cam,p+dir*(.5f*L))));
    // A known band-limited target at 1/4 Nyquist on each axis, translated
    // through independent subpixel phases. Sample actual history textures.
    constexpr sampler linear(coord::pixel,address::clamp_to_edge,filter::linear);
    float2 uv=3+float2(i%24,(i/24)%24)+float2(uniform01(2*i),uniform01(2*i+1));
    float b=float(bars.sample(linear,uv+.5f,0,level(0)).x);
    float c=catmull_rom(bars,0,uv,float4(0)).x;
    float exact=.5f+.47f*cos((pi/4)*uv.x)*cos((pi/4)*uv.y);
    out[2*i+1]=float4(exact,b,c,0);
}
