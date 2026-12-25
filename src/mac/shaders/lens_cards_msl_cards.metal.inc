#include <metal_stdlib>
using namespace metal;

// Normal coverage and the higher-energy shoulder of a photographed display.
// Metal decodes the *straight* texels from sRGB; associated colour starts here.
inline float3 screen_light(float3 x) {
    return 0.0046f + x*(0.85f + 2.25f*x*x);
}

inline float4 over(float4 dst, float4 src, float energy) {
    // These transparent effects were authored over black in display space.
    // Keep their wispy low-alpha foot instead of turning it into opaque fog.
    float a = src.a;
    float3 x = src.rgb;
    float3 light = 0.0046f + x*(0.85f*mix(0.052f,1.f,a) + 2.25f*x*x*a*a*a);
    return dst*(1-a) + float4(light*energy,1)*a;
}

inline float edge_distance(float2 p, float2 extent, float radius) {
    float2 d = abs(p) - extent + radius;
    return length(max(d,0.f)) + min(0.f,max(d.x,d.y)) - radius;
}

struct Stock {
    float4 pin;
    float4 matte;
    float4 light;
    float4 image;
    float feather;
};
kernel void develop(texture2d<float,access::read> base [[texture(0)]],
                    texture2d<float,access::read> a [[texture(1)]],
                    texture2d<float,access::read> b [[texture(2)]],
                    texture2d<float,access::read> c [[texture(3)]],
                    texture2d<float,access::read> d [[texture(4)]],
                    texture2d<half,access::write> sharp [[texture(5)]],
                    constant Stock& k [[buffer(0)]], uint2 pixel [[thread_position_in_grid]]) {
    uint2 p = pixel-uint2(k.image.zw);
    float4 x = 0;
    if (all(p < uint2(k.image.xy))) {
        float4 v = base.read(p);
        float m = v.a * k.matte.w;
        float3 rgb = screen_light(v.rgb);
        if (k.pin.z > 0 && k.pin.w > 0) {
            float2 loc = float2(p)+.5f-k.pin.xy;
            float2 e = .5f*k.pin.zw;
            float sd = edge_distance(loc,e,k.matte.x);
            m *= saturate(.5f-sd);
            // Silhouette comes from the captured plate. Roll a narrow strip
            // of light along that cut edge; no drawn chrome or controls.
            float key = saturate(.5f-dot(loc/e,float2(.21f,.32f)));
            float rim = exp2(-abs(sd+.57f)*1.72f)*k.matte.y;
            rgb += rim*(.15f+.85f*key)*mix(float3(.85f,.83f,1),float3(.8f,1,.96f),key);
            float dst = max(0.f,edge_distance(loc-float2(1,27),e,k.matte.x));
            x.a = k.matte.z*exp(-dst*(.018f+.000094f*dst));
        }
        x = float4(rgb,1.f)*m + x*(1-m);
        float4 dry = x;
        if (k.light.x>0) x = over(x,a.read(p),k.light.x);
        if (k.light.y>0) x = over(x,b.read(p),k.light.y);
        if (k.light.z>0) x = over(x,c.read(p),k.light.z);
        if (k.light.w>0) x = over(x,d.read(p),k.light.w);
        if (k.feather > 0) {
            float2 edge = min(float2(p)+.5f,k.image.xy-float2(p)-.5f);
            x = mix(dry,x,smoothstep(0.f,k.feather,min(edge.x,edge.y)));
        }
    }
    sharp.write(half4(x),pixel);
}

// Unit-mass circular low-pass for the sharp minification chain. At each
// bokeh scale independently integrate the pupil from a sufficiently sharp
// level, never from the previous defocused image (discs would go Gaussian).
constexpr sampler linear_zero(coord::normalized,address::clamp_to_zero,filter::linear);
kernel void reduce_card(texture2d<half> src [[texture(0)]],
                        texture2d<half,access::write> dst [[texture(1)]],
                        uint2 p [[thread_position_in_grid]]) {
    float2 step = 1.f/float2(src.get_width(),src.get_height());
    float2 uv = (2.f*float2(p)+1.f)*step;
    float2 dx = float2(1.35f,0)*step, dy = float2(0,1.35f)*step;
    float4 centre = float4(src.sample(linear_zero,uv));
    float4 ring = float4(src.sample(linear_zero,uv+dx)) + float4(src.sample(linear_zero,uv-dx))
                + float4(src.sample(linear_zero,uv+dy)) + float4(src.sample(linear_zero,uv-dy));
    dst.write(half4(centre*.76f + ring*.06f),p);
}

kernel void aperture_card(texture2d<half> src [[texture(0)]],
                           texture2d<half,access::write> dst [[texture(1)]],
                           constant float4* taps [[buffer(0)]],
                           constant uint& n [[buffer(1)]],
                           uint2 p [[thread_position_in_grid]]) {
    float2 uv = (float2(p)+.5f)/float2(dst.get_width(),dst.get_height());
    float2 step = 1.f/float2(src.get_width(),src.get_height());
    float4 sum = 0;
    for (uint i=0; i<n; ++i) {
        sum += float4(src.sample(linear_zero,uv+taps[i].xy*step))*taps[i].z;
    }
    dst.write(half4(sum),p);
}

struct Gate {
    float4 dx, dy, origin;   // columns of the inverse planar homography
    float4 image;            // padded pin, reciprocal dimensions
    float4 lens;             // inverse focus, entrance pupil, axial colour, swing
    float4 grade;            // inverse depth at pin, opacity, exposure, output scale
};
constexpr sampler disc(coord::normalized,address::clamp_to_zero,filter::linear,mip_filter::linear);
kernel void photograph(texture2d<half> sharp [[texture(0)]],
                       texture2d<half> pupil [[texture(1)]],
                       texture2d<half,access::read_write> film [[texture(2)]],
                       sampler aniso [[sampler(0)]], constant Gate& g [[buffer(0)]],
                       uint2 pixel [[thread_position_in_grid]]) {
    float3 h = g.origin.xyz + float(pixel.x)*g.dx.xyz + float(pixel.y)*g.dy.xyz;
    if (h.z <= 0) return;
    float2 q = h.xy/h.z;
    float2 uv = (q + g.image.xy)*g.image.zw;
    if (any(uv <= 0.f) || any(uv >= 1.f)) return;
    // Differentiate the quotient, not neighbouring triangles. One continuous
    // footprint across the plane, including its extreme perspective corners.
    float2 dx = (g.dx.xy-q*g.dx.z)/h.z;
    float2 dy = (g.dy.xy-q*g.dy.z)/h.z;
    float inverseZ = mix(h.z,g.grade.x,g.lens.w);
    float coc = abs(inverseZ-g.lens.x)*g.lens.y;
    float radius = min(128.f,coc*g.grade.w*sqrt(abs(dx.x*dy.y-dx.y*dy.x)));
    float4 x = 0;
    if (radius < 4.f) {
        float2 footprint = max(1.f,1.12f*radius/max(.001f,length(dx)))*g.image.zw;
        x = float4(sharp.sample(aniso,uv,gradient2d(dx*footprint,dy*footprint)));
    }
    if (radius > 1.f) {
        float lod = log2(.25f*max(4.f,radius));
        float4 blur = float4(pupil.sample(disc,uv,level(lod)));
        if (g.lens.z > 0) {
            blur.r = pupil.sample(disc,uv,level(lod+log2(1.f+g.lens.z))).r;
            blur.b = pupil.sample(disc,uv,level(lod+log2(1.f-g.lens.z))).b;
        }
        x = mix(x,blur,saturate((radius-1.f)/3.f));
    }
    x *= g.grade.y;
    if (x.a <= 0) return;
    float3 under = float3(film.read(pixel).rgb);
    film.write(half4(half3(under*(1-x.a) + x.rgb*g.grade.z),1.h),pixel);
}
// A digital crop is a separable reconstruction in display-linear light.
// Both axes sample the same source rectangle. Keep negative lobes until
// the last write, premultiply before filtering an alpha-bearing image.
struct Crop {
    float2 origin;
    float step;
    float opacity;
    float matte;
};
inline float sinc(float p) {
    float t = 3.14159265359f*p;
    return abs(t) < .0001f ? 1.f : sin(t)/t;
}
inline float4 scanline(texture2d<float,access::read> src, float at, int fixedAxis,
                       float step, bool horizontal, bool mask) {
    float4 result=0;
    float sum=0;
    int lo=int(ceil(at-3.f*step)), hi=int(floor(at+3.f*step));
    uint extent=horizontal ? src.get_width():src.get_height();
    for (int i=lo; i<=hi; ++i) {
        float dx=(i-at)/step;
        float w=sinc(dx)*sinc(dx/3);
        sum+=w;
        if (mask && uint(i)>=extent) continue;
        uint j=uint(clamp(i,0,int(extent)-1));
        float4 x=src.read(horizontal ? uint2(j,fixedAxis):uint2(fixedAxis,j));
        if (horizontal) x.rgb*=x.a;
        result+=w*x;
    }
    return result/sum;
}
inline float4 monitor(float4 x, constant Crop& k) {
    float3 rgb=saturate(x.rgb*k.opacity+max(0.f,k.matte)*(1-x.a*k.opacity));
    float3 encoded=select(12.92f*rgb,1.055f*pow(rgb,float3(1.f/2.4f))-.055f,rgb>.0031308f);
    return float4(encoded,1);
}
kernel void cut_native(texture2d<float,access::read> src [[texture(0)]],
                       texture2d<float,access::write> dst [[texture(1)]],
                       constant Crop& k [[buffer(0)]], uint2 p [[thread_position_in_grid]]) {
    float4 s=src.read(p+uint2(k.origin));
    dst.write(monitor(float4(s.rgb*s.a,s.a),k),p);
}
kernel void cut_horizontal(texture2d<float,access::read> src [[texture(0)]],
                           texture2d<float,access::write> dst [[texture(1)]],
                           constant Crop& k [[buffer(0)]], uint2 p [[thread_position_in_grid]]) {
    float x=k.origin.x+(p.x+.5f)*k.step-.5f;
    dst.write(scanline(src,x,int(p.y),k.step,true,k.matte>=0),p);
}
kernel void cut_vertical(texture2d<float,access::read> src [[texture(0)]],
                         texture2d<float,access::write> dst [[texture(1)]],
                         constant Crop& k [[buffer(0)]], uint2 p [[thread_position_in_grid]]) {
    float y=k.origin.y+(p.y+.5f)*k.step-.5f;
    dst.write(monitor(scanline(src,y,int(p.x),k.step,false,k.matte>=0),k),p);
}
