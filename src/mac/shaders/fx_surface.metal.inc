#include <metal_stdlib>
using namespace metal;
struct Surface {
    float2 canvas;
    uint cols, rows;
    float4 crop;
};
struct V {
    float4 p [[position]];
    float3 h [[center_no_perspective]];
};
vertex V surface_vertex(uint k [[vertex_id]], constant packed_float3 *points [[buffer(0)]],
                        constant Surface &u [[buffer(1)]]) {
    float3 v = points[k];
    float2 uv = float2(k % u.cols, k / u.cols) / float2(u.cols - 1, u.rows - 1);
    float2 xy = v.xy / u.canvas * float2(2,-2) + float2(-1,1);
    return {float4(xy,0,1), float3(uv * v.z, v.z)};
}
vertex V folded_vertex(uint k [[vertex_id]], constant packed_float3 *points [[buffer(0)]],
                       constant Surface &u [[buffer(1)]]) {
    float3 v = points[k];
    float2 uv = float2(k % u.cols, k / u.cols) / float2(u.cols - 1, u.rows - 1);
    float2 xy = v.xy / u.canvas * float2(2,-2) + float2(-1,1);
    return {float4(xy,v.z,1),float3(uv,1)};
}
inline float4 tap(texture2d<float> src, float2 p, float2 lo, float2 hi) {
    constexpr sampler bilinear(coord::pixel, address::clamp_to_edge, filter::linear);
    return src.sample(bilinear, clamp(p, lo, hi), level(0.0f));
}
inline float4 sample_art(V v, constant Surface &u, texture2d<float> src, float2 offset) {
    // Active fragments satisfy v.h.z >= 1/1024 (fx_surface_pose.h); helper lanes on foreshortened
    // edges can extrapolate across v.h.z <= 0 and poison dfdx/dfdy with Inf/NaN.
    float hz = max(v.h.z, 1.0f / 4096.0f);
    float2 uv = v.h.xy / hz, p = u.crop.xy + (uv + offset) * u.crop.zw;
    float2 lo = u.crop.xy + min(float2(0.5f), 0.5f * u.crop.zw);
    float2 hi = max(lo, u.crop.xy + u.crop.zw - 0.5f);
    float3 ax = dfdx(v.h), ay = dfdy(v.h);
    float2 dx = (ax.xy - uv * ax.z) * u.crop.zw / hz;
    float2 dy = (ay.xy - uv * ay.z) * u.crop.zw / hz;
    dx += dfdx(offset) * u.crop.zw;
    dy += dfdy(offset) * u.crop.zw;
    float span2 = max(dot(dx,dx), dot(dy,dy));
    if (span2 <= 4.0f) return tap(src, p, lo, hi);
    float2 a = 0.25f * (dx + dy), b = 0.25f * (dx - dy);
    float4 box = 0.25f * (tap(src,p+a,lo,hi) + tap(src,p-a,lo,hi)
                        + tap(src,p+b,lo,hi) + tap(src,p-b,lo,hi));
    if (span2 >= 5.0625f) return box;
    return mix(tap(src,p,lo,hi), box, smoothstep(4.0f, 5.0625f, span2));
}
fragment float4 surface_fragment(V v [[stage_in]], constant Surface &u [[buffer(0)]],
                                 texture2d<float> src [[texture(0)]], bool front [[front_facing]]) {
    float4 ink = sample_art(v, u, src, float2(0));
    ink.rgb = clamp(ink.rgb, -65504.0f, 65504.0f);
    return front ? ink : float4(0);
}
struct Cloth {
    uint first, second, axis;
    float phase;
    float4 controls;
    float4 material;
    float size, relief;
    uint heightAxis, pad;
};
struct Detail {
    float4 values;
    float coverage, height;
};
inline Detail detail(device const float *bank, uint start, constant Cloth &c, float2 uv) {
    uint n = c.axis;
    float2 p = saturate(uv) * float(n - 1);
    uint2 cell = min(uint2(p), uint2(n - 2));
    float2 t = p - float2(cell);
    constexpr uint stride = 6;
    uint k = start + (cell.y * n + cell.x) * stride;
    uint row = stride * n;
    float4 weights = float4(1-t.x, t.x, 1-t.x, t.x) * float4(1-t.y, 1-t.y, t.y, t.y);
    float4 sum = 0;
    float cover = 0, height = 0;
    for (uint i = 0; i < 4; i++) {
        device const float *tap = bank + k + (i & 1) * stride + (i >> 1) * row;
        sum += weights[i] * float4(tap[0], tap[1], tap[2], tap[3]);
        cover += weights[i] * tap[4];
        height += weights[i] * tap[5];
    }
    return {sum, cover / 4096.0f, height / 32768.0f};
}
// A one-cell difference gives the material normal's slope. Interpolate
// height before differentiating, using the same shutter tap as the grid.
// Resolved artwork alpha supplies the bevel; it never changes coverage.
inline float2 fabric_field(device const float *bank, constant Cloth &c, float2 uv) {
    Detail a = detail(bank, c.first, c, uv), b = detail(bank, c.second, c, uv);
    float gain = mix(a.values.z, b.values.z, c.phase) / 4096.0f;
    float z = mix(a.height, b.height, c.phase) * float(c.axis - 1) * 0.5f;
    return float2(c.relief > 0 ? mix(gain, z, c.relief) : gain, z);
}
inline float dense_sample(device const float *bank, constant Cloth &c, float2 uv, bool light) {
    uint n = c.heightAxis;
    float2 p = saturate(uv) * float(n-1);
    uint2 ij = min(uint2(p), uint2(n-2));
    float2 t = p - float2(ij);
    uint k = 6*c.axis*c.axis + ij.y*n + ij.x;
    float2 value;
    for (uint i = 0; i < 2; ++i) {
        device const float *z = bank + (i ? c.second : c.first) + k;
        uint4 pair = uint4(float4(z[0],z[1],z[n],z[n+1]));
        float4 taps;
        if (light) {
            float4 amp = float4(pair >> 16) / 192.0f;
            taps = amp * amp;
        } else {
            taps = float4(pair & 65535u) - 16384.0f;
        }
        value[i] = mix(mix(taps.x,taps.y,t.x), mix(taps.z,taps.w,t.x), t.y);
    }
    return mix(value.x, value.y, c.phase) / (light ? 1.0f : 32768.0f);
}
inline float wave(float cycles) {
    // Retire detail before Nyquist as a tracked triangle foreshortens.
    float width = max(abs(dfdx(cycles)), abs(dfdy(cycles)));
    return cos(6.2831853f * cycles) * (1 - smoothstep(0.26f, 0.5f, width));
}
inline float3 print_material(float4 ink, texture2d<float> src, constant Surface &u,
                             constant Cloth &c, device const float *bank, float2 uv,
                             float4 field) {
    float2 st = uv + field.xy * c.controls.x;
    float2 aspect = u.crop.zw / max(u.crop.z, u.crop.w);
    float2 paper = (st - 0.5f) * aspect;
    float2 key = c.material.zw;
    float scale = c.size;
    float2 p = u.crop.xy + st * u.crop.zw;
    float2 lo = u.crop.xy + min(float2(0.5f), 0.5f * u.crop.zw);
    float2 hi = max(lo, u.crop.xy + u.crop.zw - 0.5f);
    float radius = max(0.85f, max(u.crop.z, u.crop.w) * scale * 0.0037f);
    float2 stepX = float2(radius, 0), stepY = stepX.yx;
    float2 rim = float2(tap(src,p-stepX,lo,hi).a - tap(src,p+stepX,lo,hi).a,
                        tap(src,p-stepY,lo,hi).a - tap(src,p+stepY,lo,hi).a);
    float lip = clamp(dot(key,rim), -1.0f, 1.0f);
    float gain = mix(1.0f, field.z, c.controls.y);
    float light = saturate(gain);
    float3 base = ink.rgb;
    float3 color = base * gain;
    float a = ink.a * light;
    float kind = c.material.x;
    if (kind == 1) {
        float warp = wave(paper.x * 263 / scale);
        float weft = wave((paper.y + paper.x * 0.08f) * 251 / scale);
        color = base * gain * (0.96f + 0.072f * (warp+weft) + 0.05f * lip);
        color += a * (0.004f + 0.018f * field.w);
    } else if (kind == 2) {
        // Offset satin rows with a slowly varying tangent and twisted filament.
        float2 q = paper * (119.0f / scale);
        float angle = 0.63f + 0.28f * sin(st.y*10.0f) + 0.12f * sin(st.x*18.0f);
        float2 tangent = float2(cos(angle),sin(angle));
        float t = dot(q, float2(0.81f,0.586f));
        float s = dot(q, float2(-0.586f,0.81f)) + 2.1f*sin(st.x*15) + 1.7f*sin(st.y*13);
        float ridge = wave(s);
        float join = wave(t/6.0f + 0.22f*cos(3.14159265f*s));
        float twist = wave(2.0f*s + 0.43f*t);
        float glint = pow(saturate(1 - abs(dot(tangent,key))), 2.0f);
        float fibers = 0.92f + 0.35f*ridge + 0.085f*twist - 0.16f*pow(max(join,0.0f),6.0f);
        float3 threadTint = mix(float3(1), sqrt(saturate(base/max(ink.a,0.001f))), 0.55f);
        color = base * gain * fibers * (1 + 0.68f*lip);
        color += threadTint * a * ((0.082f + 0.14f*glint) * (0.48f + 0.46f*ridge)
                                 + 0.32f*max(lip,0.0f) + 0.10f*field.w);
    } else {
        float2 du = float2(1.0f / float(c.axis - 1), 0);
        float2 dx = fabric_field(bank,c,uv-du) - fabric_field(bank,c,uv+du);
        float2 dy = fabric_field(bank,c,uv-du.yx) - fabric_field(bank,c,uv+du.yx);
        float2 slope = float2(dx.x, dy.x);
        if (c.relief > 0) {
            float span = float(c.heightAxis - 1);
            float2 d = float2(1.0f/span, 0);
            float2 fine = 0.5f*span*float2(dense_sample(bank,c,uv-d,false)-dense_sample(bank,c,uv+d,false),
                                          dense_sample(bank,c,uv-d.yx,false)-dense_sample(bank,c,uv+d.yx,false));
            // Fade to the original field when the fine samples are subpixel.
            float footprint = max(length(dfdx(uv)), length(dfdy(uv))) * span;
            slope += c.relief * (1-smoothstep(0.65f,1.5f,footprint)) * (fine - float2(dx.y,dy.y));
        }
        float across = dot(key,paper);
        float along = dot(float2(-key.y,key.x),paper);
        // The light field includes moving cast shadows, not just surface curvature.
        // Bound their leverage on the reflection rather than sliding the stripe.
        float bend = 0.105f * tanh(1.25f * dot(slope,key)) + 0.04f * field.w;
        float x = across + bend + 0.09f * sin(along*7.0f) + 0.035f*lip;
        if (kind == 3) {
            // Broad softbox over pigmented vinyl, with a tight edge reflection.
            float gloss = exp(-84.0f*(x-0.11f)*(x-0.11f));
            color = base * gain * (1.01f + 0.26f*lip);
            color += a * (0.012f + 0.125f*gloss + 0.135f*field.w + 0.30f*max(lip,0.0f));
        } else {
            // A tinted conductor reflecting an analytic strip-light studio.
            float bar = 0.5f + 0.5f * wave(x * 2.35f + 0.18f);
            float strip = 0.5f + 0.5f * wave(x * 4.1f - 0.16f);
            float brush = wave((across + along*0.07f)*218.0f/scale);
            float reflection = 0.19f + 0.98f*bar + 0.61f*strip*strip + 0.036f*brush;
            float3 tint = sqrt(saturate(base/max(ink.a, 0.001f)));
            color = tint * a * reflection * (0.86f + 0.38f*lip);
            color += a * (0.025f + 0.21f*pow(max(strip,0.0f),5.0f) + 0.32f*max(lip,0.0f) + 0.22f*field.w);
        }
    }
    // Roll the brightest channel into the shoulder without clipping the
    // other channels independently or un-premultiplying soft edges.
    color += ink.a * c.controls.z * field.w;
    float peak = max(max(color.r,color.g),color.b);
    float start = 0.64f * ink.a;
    float excess = max(peak - start, 0.0f);
    float room = 0.35f * ink.a;
    return color * (1.0f - excess * excess / max(peak * (room + excess), 1e-12f));
}
fragment float4 cloth_fragment(V v [[stage_in]], constant Surface &u [[buffer(0)]],
                               constant Cloth &c [[buffer(1)]], device const float *bank [[buffer(2)]],
                               texture2d<float> src [[texture(0)]], bool front [[front_facing]]) {
    float2 uv = v.h.xy / max(v.h.z, 1.0f / 4096.0f);
    Detail a = detail(bank, c.first, c, uv);
    Detail b = detail(bank, c.second, c, uv);
    float4 field = mix(a.values, b.values, c.phase) / float4(32768,32768,4096,4096);
    float footprint = max(length(dfdx(uv)), length(dfdy(uv))) * float(c.heightAxis-1);
    float gain = mix(dense_sample(bank,c,uv,true),field.z,smoothstep(0.65f,1.5f,footprint));
    field.w *= min(1.0f, gain / max(field.z, 0.001f));
    field.z = gain;
    float4 ink = sample_art(v, u, src, field.xy * c.controls.x);
    float3 pigment = ink.rgb;
    ink.rgb *= mix(1.0f, field.z, c.controls.y);
    ink.rgb += ink.a * c.controls.z * field.w;
    if (c.material.x > 0 && c.material.y > 0) {
        float3 shaded = print_material(float4(pigment,ink.a),src,u,c,bank,uv,field);
        ink.rgb = mix(ink.rgb, shaded, c.material.y);
    }
    float coverage = mix(a.coverage, b.coverage, c.phase);
    float4 out = front ? ink * mix(1.0f, coverage, saturate(c.controls.w)) : float4(0);
    out.rgb = clamp(out.rgb, -65504.0f, 65504.0f);
    return out;
}
