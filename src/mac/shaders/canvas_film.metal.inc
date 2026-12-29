// Every float texture here is linear and premultiplied.

// An 8-bit sRGB raster, exactly. The sampler decodes sRGB to about 12 linear bits, which puts dark
// codes up to 0.4 of a step from where they belong, so `src` is a view of the stored codes.
struct FilmLoad {
    uint2 origin;
    uint2 pad;
    float light[256];
};
kernel void film_load(texture2d<float, access::read> src [[texture(0)]],
                      texture2d<float, access::write> film [[texture(1)]],
                      constant FilmLoad &u [[buffer(0)]], uint2 gid [[thread_position_in_grid]]) {
    uint2 p = gid + u.origin;
    float4 c = src.read(p);
    uint3 code = uint3(c.rgb * 255.0f + 0.5f);
    film.write(float4(u.light[code.r], u.light[code.g], u.light[code.b], c.a), p);
}

struct FilmSum {
    float weight;
    uint first;
};
kernel void film_sum(texture2d<float, access::read> src [[texture(0)]],
                     texture2d<float, access::read_write> sum [[texture(1)]],
                     constant FilmSum &u [[buffer(0)]], uint2 p [[thread_position_in_grid]]) {
    float4 c = src.read(p) * u.weight;
    sum.write(u.first ? c : sum.read(p) + c, p);
}

// Screen-static and uniform in [0, 1). White rather than the interleaved gradient noise pkg/ui
// already added to an 8-bit raster: the same pattern twice would line up and band.
inline float film_noise(uint2 p, uint channel) {
    return float(bs_pcg(bs_pcg(bs_pcg(p.x) + p.y) + channel) >> 8) * (1.0f / 16777216.0f);
}

// A channel that sits on a code keeps it, so flat colours and untouched pictures stay clean.
inline float film_code(float v, float noise) {
    float near = round(v);
    return abs(v - near) < 0.0625f ? near : floor(v + noise);
}

kernel void film_bgra(texture2d<float, access::read> src [[texture(0)]],
                      texture2d<float, access::write> dst [[texture(1)]],
                      constant uint &premultiplied [[buffer(0)]], uint2 p [[thread_position_in_grid]]) {
    float4 c = src.read(p);
    float4 v = float4(sf_to_srgb(c.rgb), saturate(c.a)) * 255.0f;
    float n = premultiplied || v.a >= 254.5f ? film_noise(p, 0u) : 0.5f;
    dst.write(float4(film_code(v.r, n), film_code(v.g, n), film_code(v.b, n), film_code(v.a, n)) * (1.0f / 255.0f), p);
}

inline float3 film_ycc(float3 rgb) {
    float y = dot(rgb, float3(0.2126f, 0.7152f, 0.0722f));
    return float3(y, (rgb.b - y) * (1.0f / 1.8556f), (rgb.r - y) * (1.0f / 1.5748f));
}

// One thread per 2 x 2 block. Chroma sits on the left column between the two rows, where H.264 and
// HEVC players expect it when a file does not say.
kernel void film_420(texture2d<float, access::read> src [[texture(0)]],
                     texture2d<float, access::write> luma [[texture(1)]],
                     texture2d<float, access::write> chroma [[texture(2)]],
                     constant uint &depth [[buffer(0)]], uint2 block [[thread_position_in_grid]]) {
    uint2 o = block * 2u;
    float scale = float(1u << (depth - 8u));
    float store = depth == 8u ? 1.0f / 255.0f : float(1u << (16u - depth)) / 65535.0f;
    float2 cc = 0.0f;
    for (uint j = 0u; j < 2u; ++j) {
        cc += 0.125f * film_ycc(sf_to_srgb(src.read(uint2(max(o.x, 1u) - 1u, o.y + j)).rgb)).yz;
        for (uint i = 0u; i < 2u; ++i) {
            uint2 p = o + uint2(i, j);
            float3 v = film_ycc(sf_to_srgb(src.read(p).rgb));
            cc += (i == 0u ? 0.25f : 0.125f) * v.yz;
            float y = floor((16.0f + 219.0f * v.x) * scale + film_noise(p, 0u));
            luma.write(float4(min(y, 235.0f * scale) * store), p);
        }
    }
    float2 noise = float2(film_noise(o, 1u), film_noise(o, 2u));
    float2 code = clamp(floor((128.0f + 224.0f * cc) * scale + noise), 16.0f * scale, 240.0f * scale);
    chroma.write(float4(code * store, 0.0f, 0.0f), block);
}

kernel void film_444(texture2d<float, access::read> src [[texture(0)]],
                     texture2d<float, access::write> dst [[texture(1)]],
                     constant uint &straight [[buffer(0)]], uint2 p [[thread_position_in_grid]]) {
    float4 c = src.read(p);
    c.a = saturate(c.a);
    if (straight) c.rgb = c.a * 65535.0f >= 0.5f ? c.rgb / c.a : 0.0f;  // no colour under alpha 0
    float3 v = film_ycc(sf_to_srgb(c.rgb));
    float3 code = float3(16.0f + 219.0f * v.x, 128.0f + 224.0f * v.yz) * (256.0f / 65535.0f);
    dst.write(float4(c.a, code), p);
}

// Exact inverse of film_to_709 (matching linear_camera.metal.inc).
inline float3 film_from_709(float3 v) {
    return select(powr((v + 0.099296827f) / 1.099296827f, float3(1.0f / 0.45f)),
                  v / 4.5f, v < 0.081242858f);
}

// Converts a decoded 16-bit RGBA16Unorm video frame (64RGBALE) into linear,
// premultiplied RGBA16Float. Bit 0 of `flags`: already premultiplied;
// bit 1: source RGB is already linear (skip EOTF);
// bit 2: source carries an alpha channel (otherwise force alpha = 1);
// bit 3: source RGB uses the Rec.709 OETF (otherwise IEC 61966-2-1 sRGB).
kernel void film_linearize(texture2d<float, access::read> src [[texture(0)]],
                           texture2d<float, access::write> dst [[texture(1)]],
                           constant uint &flags [[buffer(0)]], uint2 p [[thread_position_in_grid]]) {
    float4 c = src.read(p);
    float a = (flags & 4u) != 0u ? saturate(c.a) : 1.0f;
    float3 rgb = (flags & 2u) != 0u ? c.rgb
               : (flags & 8u) != 0u ? film_from_709(saturate(c.rgb))
                                    : sf_to_lin(saturate(c.rgb));
    if ((flags & 1u) == 0u) rgb *= a;
    dst.write(float4(rgb, a), p);
}

// Samples a linear, premultiplied RGBA16Float external plate into a canvas-sized
// float target, matching pkg/ui's image_fs (rect and clip in logical points,
// linear clamp-to-edge sampling, premultiplied tint, zero outside rect or clip).
struct FilmPlate {
    float4 rect;
    float4 clip;
    float4 uv;
    float4 tint;
    float inv_scale;
    float pad[3];
};
kernel void film_plate(texture2d<float, access::sample> src [[texture(0)]],
                       texture2d<float, access::write> dst [[texture(1)]],
                       constant FilmPlate &u [[buffer(0)]], uint2 p [[thread_position_in_grid]]) {
    float2 pt = (float2(p) + 0.5f) * u.inv_scale;
    bool outside = !(u.rect.z > 0.0f) || !(u.rect.w > 0.0f) ||
                   pt.x < u.rect.x || pt.x >= u.rect.x + u.rect.z ||
                   pt.y < u.rect.y || pt.y >= u.rect.y + u.rect.w;
    if (!outside && any(u.clip != 0.0f)) {
        outside = !(u.clip.z > 0.0f) || !(u.clip.w > 0.0f) ||
                  pt.x < u.clip.x || pt.x >= u.clip.x + u.clip.z ||
                  pt.y < u.clip.y || pt.y >= u.clip.y + u.clip.w;
    }
    if (outside) {
        dst.write(float4(0.0f), p);
        return;
    }
    float2 t = (pt - u.rect.xy) / u.rect.zw;
    float2 uv = mix(u.uv.xy, u.uv.zw, t);
    constexpr sampler s(mag_filter::linear, min_filter::linear, address::clamp_to_edge);
    float4 col = src.sample(s, uv) * u.tint;
    dst.write(col.a <= 0.0005f ? float4(0.0f) : col, p);
}

// Full-range Rec.709 OETF matching cinema.metal.inc's cn_to_709 and avwriter_capture_mac.m's
// rgb_bytes, written as three interleaved R16Unorm samples per pixel (wrapped across three rows
// when width exceeds 16384 / 3).
inline float3 film_to_709(float3 c) {
    c = saturate(select(c, float3(0.0f), (as_type<uint3>(c) & 0x7fffffffu) >= 0x7f800000u));
    return select(1.099296827f * powr(c, float3(0.45f)) - 0.099296827f,
                  4.5f * c, c < 0.0180539685f);
}

kernel void film_rgb48(texture2d<float, access::read> src [[texture(0)]],
                       texture2d<float, access::write> dst [[texture(1)]],
                       uint2 p [[thread_position_in_grid]]) {
    uint w = src.get_width();
    float3 e = film_to_709(src.read(p).rgb);
    for (uint i = 0u; i < 3u; ++i) {
        uint j = 3u * p.x + i;
        uint2 p16 = dst.get_width() == w ? uint2(j % w, 3u * p.y + j / w) : uint2(j, p.y);
        dst.write(float4(e[i]), p16);
    }
}
