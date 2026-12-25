// Radiometric PSF. Float32 throughout: a unit impulse can put less than
// one half-float subnormal in a single pixel several hundred pixels away.
#include <metal_stdlib>
using namespace metal;

constant float psf_binomial[9] = { 1, 8, 28, 56, 70, 56, 28, 8, 1 };

// Reflect about pixel faces. Self-adjoint, unlike extending the border
// texel indefinitely. Tiny mips can span several reflection periods.
inline uint psf_reflect(int i, int n) {
    int a = i < 0 ? -1-i : i;
    if (a >= 2*n) a %= 2*n;
    return uint(a < n ? a : 2*n-1-a);
}

inline float3 psf_read(texture2d<float, access::read> src, uint2 p, uint axis, int i, int n) {
    p[axis] = psf_reflect(i,n);
    float3 c = src.read(p).rgb;
    return select(c, float3(0.f), (as_type<uint3>(c) & 0x7fffffffu) >= 0x7f800000u);
}

// Convolve with B8, then average the exact area of a coarse cell. At odd
// widths 2m-1, cell j covers j/m, 1, (m-1-j)/m pixels around fine cell 2j.
kernel void psf_reduce(texture2d<float, access::read> src [[texture(0)]],
                       texture2d<float, access::write> dst [[texture(1)]],
                       constant float4 &k [[buffer(0)]], uint2 p [[thread_position_in_grid]]) {
    uint axis = uint(k.x);
    int n = int(axis ? src.get_height() : src.get_width());
    int m = (n+1)/2, j = int(p[axis]);
    float3 v = 0;
    if ((n & 1) == 0) {
        // B8 convolved with a two-pixel box is B9.
        constexpr float b[5] = { 1, 9, 36, 84, 126 };
        for (int i=0; i<5; ++i) {
            v += b[i]*(psf_read(src,p,axis,2*j-4+i,n)+psf_read(src,p,axis,2*j+5-i,n));
        }
        v *= 1.f/512;
    } else {
        float3 left = psf_read(src,p,axis,2*j-5,n), mid = psf_read(src,p,axis,2*j-4,n);
        for (int i=0; i<9; ++i) {
            float3 right = psf_read(src,p,axis,2*j-3+i,n);
            v += psf_binomial[i]*(float(j)*left + float(m)*mid + float(m-1-j)*right);
            left = mid;
            mid = right;
        }
        v *= 1.f/(256*n);
    }
    dst.write(float4(v,1),p);
}

// Scaled transpose of reduction: distribute by the same overlaps, then
// convolve with B8. Both a flat field and total flux survive a round trip.
kernel void psf_expand(texture2d<float, access::read> src [[texture(0)]],
                       texture2d<float, access::write> dst [[texture(1)]],
                       texture2d<float, access::read> detail [[texture(2)]],
                       constant float4 &k [[buffer(0)]], uint2 p [[thread_position_in_grid]]) {
    uint axis = uint(k.x);
    int n = int(axis ? dst.get_height() : dst.get_width());
    int m = (n+1)/2, j = int(p[axis]);
    float3 v = 0;
    if ((n & 1) == 0) {
        constexpr float b[5] = { 9, 84, 126, 36, 1 };
        for (int i=-2; i<=2; ++i) {
            v += b[2+i]*psf_read(src,p,axis,j/2+((j&1) ? -i : i),m);
        }
    } else {
        for (int i=0; i<9; ++i) {
            uint q = psf_reflect(j-4+i,n);
            p[axis] = q/2;
            float3 t = src.read(p).rgb;
            if (q & 1) {
                ++p[axis];
                t = mix(t,src.read(p).rgb,float(p[axis])/float(m));
            }
            v += psf_binomial[i]*t;
        }
        p[axis] = uint(j);
    }
    v *= 1.f/256;
    if (k.y < 1.f) v = mix(detail.read(p).rgb,v,k.y);
    // The last horizontal pass redistributes photons once in scene light.
    if (k.z > 0.f) v = mix(psf_read(detail,p,axis,j,n),v,k.z);
    dst.write(float4(v,1),p);
}
