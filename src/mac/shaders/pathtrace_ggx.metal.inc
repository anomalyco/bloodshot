// GGX with separable Smith masking. Use the same VNDF warp to sample the
// transport integral and to tabulate its single-scatter directional albedo.
// Lift a shading normal minimally toward the geometric normal when its
// mirror reflection dips below the triangle plane (grazing chamfer/cap).
float3 valid_reflection(float3 ng,float3 v,float3 n) {
    float3 r=2*dot(v,n)*n-v;
    float rng=dot(r,ng), vng=max(0.f,dot(v,ng));
    float thresh=min(.08f,vng);
    if (rng>=thresh) return n;
    float3 proj=r-ng*rng;
    float plen=length(proj);
    float3 rn=plen>1e-6f ? proj*(sqrt(max(0.f,1-thresh*thresh))/plen)+ng*thresh : ng;
    float3 h=v+rn;
    return dot(h,h)>1e-8f ? normalize(h) : ng;
}
float smith(float3 v, float2 a) {
    float2 t=v.xy*a;
    return 2*v.z/max(1e-7f,v.z+sqrt(dot(t,t)+sq(v.z)));
}
float3 visible_normal(float3 view,float2 a,float2 xy) {
    float3 v=normalize(view*float3(a,1));
    float3 t=v.z<.99999f ? normalize(float3(-v.y,v.x,0)) : float3(1,0,0);
    xy.y=mix(sqrt(saturate(1-sq(xy.x))),xy.y,.5f*(1+v.z));
    float3 h=xy.x*t+xy.y*cross(v,t)+sqrt(saturate(1-dot(xy,xy)))*v;
    return normalize(float3(h.xy*a,max(0.f,h.z)));
}

// X = sqrt(NoV), Y = perceptual roughness. A stack of aspect ratios and
// azimuths handles brushed surfaces, including negative anisotropy (swap XY).
// With a VNDF proposal D*G1(V)/(4 NoV), only G1(L) remains for F=1.
constant uint elevations=48, stretches=16, headings=5;
kernel void integrate_ggx(texture2d_array<half,access::write> lut [[texture(0)]],
                          uint3 p [[thread_position_in_grid]]) {
    float nv=max(.0001f,sq(float(p.x)/(elevations-1)));
    float aspect=mix(1.f,sqrt(.08f),float(p.z/headings)/(stretches-1));
    float angle=float(p.z%headings)/(headings-1);
    float2 a=max(float2(.0004f),sq(float(p.y)/(elevations-1))*float2(1/aspect,aspect));
    float3 v=float3(sqrt((1-sq(nv))*float2(angle,1-angle)),nv);
    float2 sum=0;
    const uint count=1024;
    for (uint i=0;i<count;++i) {
        float2 disk=polar((i+.5f)/count)*sqrt((float(reverse_bits(i)>>22)+.5f)/count);
        float3 h=visible_normal(v,a,disk), l=reflect(-v,h);
        if (l.z>0) sum+=smith(l,a)*float2(1,pow5(1-saturate(dot(v,h))));
    }
    lut.write(half4(half2(sum/count),0,0),p.xy,p.z);
}

float2 directional_albedo(device const MapBank &bank,float3 v,float rough,float aniso) {
    constexpr sampler tap(coord::normalized, address::clamp_to_edge, filter::linear);
    float2 uv=(.5f+(elevations-1)*float2(sqrt(saturate(v.z)),rough))/elevations;
    if (!has_aniso || !aniso) return float2(bank.energy.sample(tap,uv,0,level(0)).rg);
    float aspect=sqrt(1-.92f*abs(aniso));
    float u=saturate((1-aspect)/(1-sqrt(.08f)))*(stretches-1);
    float t=saturate(sq(aniso<0 ? v.y : v.x)/max(1e-7f,dot(v.xy,v.xy)))*(headings-1);
    uint a=min(uint(u),stretches-2), b=min(uint(t),headings-2), k=a*headings+b;
    float2 x=mix(float2(bank.energy.sample(tap,uv,k,level(0)).rg),
                 float2(bank.energy.sample(tap,uv,k+1,level(0)).rg),t-b);
    float2 y=mix(float2(bank.energy.sample(tap,uv,k+headings,level(0)).rg),
                 float2(bank.energy.sample(tap,uv,k+headings+1,level(0)).rg),t-b);
    return mix(x,y,u-a);
}

// Path-space roughness regularization (Cycles-style filter_glossy):
// accumulate a minimum GGX alpha (= rough^2) after non-delta diffuse/glossy
// bounces so subsequent sharp specular or dielectric interfaces soften
// high-variance caustic paths. filter_glossy == 0 disables regularization.
inline float filter_glossy_alpha(float prevAlpha, float lobeAlpha, float filterGlossy) {
    if (filterGlossy <= 0.f) return prevAlpha;
    // A diffuse bounce (lobeAlpha = 1) at filter_glossy = 1.0 yields
    // alpha_min = 0.5 (perceptual roughness ~0.71); sharp glossy bounces
    // (e.g. rough = 0.08, alpha = 0.0064) stay nearly crisp (~0.0032).
    float k = filterGlossy / (filterGlossy + 1.f);
    return max(prevAlpha, clamp(lobeAlpha * k, 0.f, 1.f));
}
