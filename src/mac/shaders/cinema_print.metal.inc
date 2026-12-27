// Optional print optics. All reads precede AgX and title compositing. Keep
// the negative and the small wing weights in float until the final resolve.
#include <metal_stdlib>
using namespace metal;

inline float4 print_finite(float4 c) {
    return select(c,float4(0),(as_type<uint4>(c)&0x7fffffffu)>=0x7f800000u);
}

// Eight spectral bands with overlapping positive sensor responses. Integrate
// channel deltas so a neutral field and the optical axis stay exactly neutral.
// The relative deviation of a Cauchy glass varies linearly in 1/lambda^2.
kernel void print_prism(texture2d<float> src [[texture(0)]],
                        texture2d<float,access::write> dst [[texture(1)]],
                        constant float &reach [[buffer(0)]], uint2 p [[thread_position_in_grid]]) {
    float2 size=float2(src.get_width(),src.get_height()), q=float2(p)+.5f;
    float2 field=(2*q-size)/length(size);
    float2 delta=field*dot(field,field)*reach;
    float4 center=print_finite(src.read(p));
    // Fade all wavelengths together. Reserve one extra texel for the
    // bilinear footprint so a bright border cannot trail into the image.
    float2 room=min(q-1.5f,size-q-1.5f)/max(abs(delta)*1.25f,float2(1e-6f));
    delta*=smoothstep(0.f,1.f,min(room.x,room.y));
    if (any(delta!=0)) {
        constexpr sampler s(coord::pixel,filter::linear,address::clamp_to_zero);
        float3 rgb=0, mass=0;
        #pragma unroll
        for (int i=0;i<8;++i) {
            float nm=430.f+i*(240.f/7.f);
            float3 x=(nm-float3(615,540,455))/float3(38,32,28);
            float3 response=exp(-.5f*x*x);
            float t=(1.f/(nm*nm)-1.f/(670.f*670.f))/(1.f/(430.f*430.f)-1.f/(670.f*670.f));
            float3 tap=print_finite(src.sample(s,q+(2*t-1)*delta)).rgb;
            rgb+=response*(tap-center.rgb);
            mass+=response;
        }
        center.rgb+=rgb/mass;
    }
    dst.write(center,p);
}

// Extract excess at native resolution before any averaging. The film base
// sees predominantly long wavelengths; the diaphragm preserves source hue.
kernel void print_highlights(texture2d<float,access::read> src [[texture(0)]],
                             texture2d<float,access::write> dst [[texture(1)]],
                             constant float2 &key [[buffer(0)]], uint2 p [[thread_position_in_grid]]) {
    float3 c=clamp(print_finite(src.read(p)).rgb,0.f,262016.f);
    float peak=max(c.r,max(c.g,c.b));
    c*=max(peak-key.x,0.f)/max(peak,1e-6f);
    dst.write(key.y>0 ? float4(dot(c,float3(.55f,.35f,.10f))) : float4(c,0),p);
}

// Unit-integral separable Gaussians. Adjacent taps share a bilinear read.
struct Emulsion { float4 axis; float2 pair[12]; };
kernel void print_blur(texture2d<float> src [[texture(0)]],
                       texture2d<float,access::write> dst [[texture(1)]],
                       constant Emulsion &b [[buffer(0)]], uint2 p [[thread_position_in_grid]]) {
    constexpr sampler s(coord::normalized,filter::linear,address::mirrored_repeat);
    float2 size=float2(src.get_width(),src.get_height());
    float2 q=(float2(p)+.5f)/size;
    float v=src.read(p).x*b.axis.z;
    for (int i=0;i<int(b.axis.w);++i) {
        float2 d=b.axis.xy*b.pair[i].x/size;
        v+=(src.sample(s,q+d).x+src.sample(s,q-d).x)*b.pair[i].y;
    }
    dst.write(float4(v),p);
}

kernel void print_emulsion(texture2d<float> layer [[texture(0)]],
                           texture2d<float,access::write> dst [[texture(1)]],
                           texture2d<float,access::read> base [[texture(2)]],
                           constant float4 &tint [[buffer(0)]], uint2 p [[thread_position_in_grid]]) {
    constexpr sampler s(coord::normalized,filter::linear,address::mirrored_repeat);
    float2 uv=(float2(p)+.5f)/float2(dst.get_width(),dst.get_height());
    float4 v=print_finite(base.read(p));
    v.rgb+=tint.rgb*layer.sample(s,uv).x;
    dst.write(v,p);
}

// A two-sided exponential is the autocorrelation of a one-sided geometric
// sequence. Factor that sequence into base-three digits: convolution at
// strides 1,3,9,... gives a continuous line, without holes at long radii.
// Red diffracts farther than blue. Each colour and axis has unit mass.
kernel void print_rays(texture2d<float> src [[texture(0)]],
                       texture2d<float,access::write> dst [[texture(1)]],
                       texture2d<float,access::read> base [[texture(2)]],
                       constant float4 &k [[buffer(0)]], uint2 p [[thread_position_in_grid]]) {
    constexpr sampler s(coord::pixel,filter::linear,address::clamp_to_zero);
    float2 q=float2(p)+.5f, d=k.xy;
    float3 r=exp(-k.z*550.f/float3(620,550,460));
    float3 b=r*r, a=r*(1+b), center=1+b+b*b;
    float3 v=center*src.read(p).rgb;
    v+=a*(src.sample(s,q+d).rgb+src.sample(s,q-d).rgb);
    v+=b*(src.sample(s,q+2*d).rgb+src.sample(s,q-2*d).rgb);
    v/=center+2*(a+b);
    float4 out=float4(v,0);
    if (k.w>0) {
        out=print_finite(base.read(p));
        out.rgb+=k.w*v;
    }
    dst.write(out,p);
}
