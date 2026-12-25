using Dome = texture2d<half,access::sample>;
// Check exponent bits directly so MTLMathModeFast cannot fold away the guard.
bool trace_finite(float x) { return (as_type<uint>(x)&0x7f800000u)!=0x7f800000u; }
uint cdf_stride(uint n) { return n+2+min(n,1024u); }
uint cdf_cell(device const float *cdf, uint n, thread float &u) {
    // Keep u strictly below 1 so binary search never lands on a trailing
    // zero-mass cell where float32 CDF entries rounded to 1.0 after a bright sun.
    u=trace_finite(u) ? clamp(u,0.f,1.f-0x1p-24f) : 0.f;
    uint bins=min(n,1024u), k=min(uint(u*bins),bins-1);
    device const float *index=cdf+n+1;
    uint lo=uint(index[k]), hi=uint(index[k+1])+1;
    while (lo+1<hi) {
        uint mid=(lo+hi)/2;
        if (cdf[mid]>u) hi=mid; else lo=mid;
    }
    u=min(saturate((u-cdf[lo])/max(1e-30f,cdf[hi]-cdf[lo])),1.f-0x1p-24f);
    return lo;
}
float2 env_uv(float3 d, constant Camera &cam) {
    float phi=(d.x==0 && d.z==0) ? 0.f : atan2(d.x,d.z);
    // fract() yields 1.0 for tiny negative inputs; wrap to 0 to match s_address::repeat
    // and avoid pairing texel 0's radiance with texel w-1's PDF in env_miss.
    float u=fract(.5f+(phi-cam.env.z)/(2*pi));
    if (u>=1.f) u=0.f;
    return float2(u,acos(clamp(d.y,-1.f,1.f))/pi);
}
float3 env_L(Dome image, constant Camera &cam, float2 uv) {
    constexpr sampler soft(coord::normalized,s_address::repeat,t_address::clamp_to_edge,filter::linear);
    constexpr sampler cell(coord::normalized,s_address::repeat,t_address::clamp_to_edge,filter::nearest);
    return cam.env.y*float3(cam.env.x<0 ? image.sample(soft,uv).rgb : image.sample(cell,uv).rgb);
}
float env_pdf(Dome image, device const float *cdf, uint2 cell, constant Camera &cam) {
    uint w=image.get_width(),h=image.get_height(),y=cell.y,x=cell.x;
    device const float *row=cdf+cdf_stride(h)+y*cdf_stride(w);
    // Difference of cosines in product form retains small polar caps.
    float area=max(1e-30f,4*pi*sin(pi*(float(y)+.5f)/h)*sin(.5f*pi/h)/w);
    return cam.env.w*(cdf[y+1]-cdf[y])*(row[x+1]-row[x])/area;
}
float3 env_miss(Dome image, device const float *cdf, constant Camera &cam, float3 d, float pdf) {
    if (!has_dome || cam.env.w==0) return 0;
    float2 uv=env_uv(d,cam);
    uint2 size=uint2(image.get_width(),image.get_height());
    uint2 xy=min(size-1,uint2(uv*float2(size)));
    return env_L(image,cam,uv)*(pdf>0 ? mis(pdf,env_pdf(image,cdf,xy,cam)) : 1.f);
}
float3 env_sample(Dome image, device const float *cdf, constant Camera &cam, float2 u,
                  thread float3 &dir, thread float &pdf) {
    uint w=image.get_width(), h=image.get_height();
    float a=u.x,b=u.y;
    uint y=cdf_cell(cdf,h,b);
    uint x=cdf_cell(cdf+cdf_stride(h)+y*cdf_stride(w),w,a);
    float phi=2*pi*((x+a)/w-.5f)+cam.env.z;
    // Measure from the nearer pole in half-angle complement form so high-res
    // polar caps retain direction precision instead of cancelling near cos = ±1.
    bool north=2*y<h;
    float edge=float(north ? y : h-1-y);
    float dmu=2*sin(pi*(float(y)+.5f)/h)*sin(.5f*pi/h);
    float cap=2*sq(sin(.5f*pi*edge/h))+(north ? b : 1.f-b)*dmu;
    float mu=north ? 1.f-cap : cap-1.f;
    float s=sqrt(saturate(cap*(2.f-cap)));
    dir=float3(s*sin(phi),mu,s*cos(phi));
    pdf=env_pdf(image,cdf,uint2(x,y),cam);
    float v=(north ? atan2(s,mu) : pi-atan2(s,-mu))/pi;
    float2 uv=cam.env.x<0 ? float2((x+a)/w,v) : (float2(x,y)+.5f)/float2(w,h);
    return env_L(image,cam,uv);
}
