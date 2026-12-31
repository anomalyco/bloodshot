// AetherVol lighting: conservative shutter-span density mipmap, halo majorant,
// and source-separated hot/cold Spectral Mip-SH-Diffusion cascade.

// Four tetrahedral taps match the second moments of a fine voxel. Filter
// once when refining, so the eye, scattering events and light connections
// all see the same advected relief and are bounded by the same majorant.
inline float ae_relief(float3 p,float3 footprint) {
    float3 h=footprint*rsqrt(12.f);
    return .25f*(ae_grain3(p+h)+ae_grain3(p+float3(h.x,-h.y,-h.z))
                +ae_grain3(p+float3(-h.x,h.y,-h.z))+ae_grain3(p+float3(-h.x,-h.y,h.z)));
}

// Coupled optics use only two independent coefficients. In the packed
// shutter field R is extinction of the scattering material (before omega),
// A is total extinction. Add media by coefficient, never by averaging albedo.
kernel void ae_coupled_refine(constant FireBox &s [[buffer(0)]],constant AetherUni &au [[buffer(1)]],
                              device const Object *obj [[buffer(2)]],
                              Grid q0 [[texture(0)]],Grid q1 [[texture(1)]],Output image [[texture(2)]],
                              Grid a0 [[texture(3)]],Grid b0 [[texture(4)]],Grid a1 [[texture(5)]],Grid b1 [[texture(6)]],
                              uint3 i [[thread_position_in_grid]]) {
    uint3 n=2u*uint3(s.grid.xyz);
    if (any(i>=n)) return;
    float3 uv=(float3(i)+.5f)/float3(n);
    float3 p=s.lo.xyz+uv*s.span.xyz;
    float medium=0, absorber=0;
    if (au.micro.y>0) {
        for (uint j=0;j<min(uint(au.micro.y),8u);++j) {
            uint slot=uint(j<4 ? au.pt0Flux[j] : au.pt1Pos[j-4]);
            device const Object &box=obj[slot];
            // Cell-average each box analytically. A moving subcell sheet
            // keeps its column density even when it misses every center.
            // Measure overlap in fine cells. A shared face evaluated in
            // different world units can straddle a voxel by a few ulps.
            // Resolve the endpoint roundoff before a black wall acquires
            // spurious scattering. Scale the tolerance down for thin sheets.
            float3 cells=float3(n)/s.span.xyz;
            float3 radius=box.base.xyz*cells;
            float3 dist=abs((float3(i)+.5f)-(box.origin.xyz-s.lo.xyz)*cells);
            float3 width=min(1.f,2*radius);
            float3 w=clamp(radius+(.5f-dist),float3(0),width);
            float3 eps=4.f*0x1p-23f*float3(n)*width;
            w=select(w,round(w),abs(w-round(w))<eps);
            float volume=w.x*w.y*w.z;
            medium+=box.cone.x*volume;
            absorber+=box.cone.y*volume;
        }
    } else {
        float rho=max(0.f,mix(field(q0,uv).y,field(q1,uv).y,s.clock.y));
        if (rho>0 && au.optics.y>0) {
            float3 h=1/s.grid.xyz;
            float3 d=0;
            for (int k=0;k<3;++k) {
                float3 o=0; o[k]=h[k];
                d[k]=mix(field(q0,uv+o).y-field(q0,uv-o).y,field(q1,uv+o).y-field(q1,uv-o).y,s.clock.y);
            }
            // Advected rest maps crossfade at reset. Resolve at least four
            // fine voxels per wavelength and fade relief inside thick rolls.
            float pitch=max(h.x*s.span.x,max(h.y*s.span.y,h.z*s.span.z));
            float scale=max(.35f*s.tip.w,2*pitch);
            float edge=saturate(length(d)/(2*rho+.01f))*exp(-rho*s.chemistry.y*pitch);
            uint period=(uint(au.mode.y)&4u) ? ((au.ext.meta.z>=8.f) ? (uint(au.ext.meta.z)&~1u) : 144u) : 24u;
            float ticks=s.clock.x/s.grid.w;
            uint step=uint(max(0.f,round(ticks-s.clock.y+1)))%period;
            float w=.5f-.5f*cos(2*pi*ticks/float(period));
            float3 A=mix(field(a0,uv).xyz,field(a1,uv).xyz,step==0 ? 0.f : s.clock.y);
            float3 B=mix(field(b0,uv).xyz,field(b1,uv).xyz,step==period/2 ? 0.f : s.clock.y);
            float3 x=(p-s.tip.xyz)/scale+float(uint(s.chemistry.w)%257u);
            float3 fp=s.span.xyz/(float3(n)*scale);
            float detail=mix(ae_relief(x+B/scale,fp),ae_relief(x+A/scale,fp),w);
            rho*=1.f+.12f*edge*saturate(au.optics.y)*detail;
        }
        medium=rho*s.chemistry.y;
    }
    if (au.gndRad.w>0.f) {
        float keep=ae_exclude_mask(au.excl,uint(au.gndRad.w),p);
        medium*=keep;
        absorber*=keep;
    }
    float total=min(medium+absorber,65000.f);
    image.write(half4(min(medium,total),0,0,total),i+uint3(0,0,uint(s.clock.z)*n.z));
}

// 5. Conservative Shutter-Span Density Mipmap + Halo Majorant Builder
kernel void ae_build_density_mip(Grid volume [[texture(0)]], Output dMip [[texture(1)]],
                                 Skin shape [[texture(2)]],
                                 constant uint &halfZ [[buffer(0)]], uint3 i [[thread_position_in_grid]]) {
    uint3 d = uint3(dMip.get_width(), dMip.get_height(), dMip.get_depth());
    if (any(i >= d)) return;
    bool coupled=(halfZ&2u)!=0;
    float open=0, close=0, medium=0, mn=65504.f;
    float sum = 0.0f, mx = 0.0f;
    for (uint z = 0; z < 2; z++)
    for (uint y = 0; y < 2; y++)
    for (uint x = 0; x < 2; x++) {
        uint3 p0 = uint3(i.x * 2u + x, i.y * 2u + y, i.z * 2u + z);
        float2 lo=ae_sample_density(volume,p0,0);
        float2 hi=ae_sample_density(volume,p0,1);
        float a0=lo.y, a1=hi.y;
        if (coupled) {
            open+=a0; close+=a1;
            mn=min(mn,min(a0,a1));
            medium+=.5f*(lo.x+hi.x);
        }
        sum += 0.5f * (a0 + a1);
        mx = max(mx, max(a0, a1));
    }
    // Dynamic fields store both endpoints to avoid subtractive loss at
    // disocclusions. Static fields use z as a residual-tracking control.
    if (coupled && (halfZ&4u)) sum=close;
    float z=coupled && !(halfZ&4u) ? mn : open*.125f;
    // Non-coupled plumes pack solid-obstacle occupancy in .w so ae_cone_tau blocks walls/eaves.
    float wOut = coupled ? (medium * 0.125f)
                         : ((!is_null_texture(shape) && shape.read(i).x > 0.99f) ? 1.0f : 0.0f);
    dMip.write(half4(half(sum * 0.125f), half(mx), half(z), half(wOut)), i);
}

kernel void ae_build_majorant(Grid dMip [[texture(0)]], texture3d<half, access::write> maj [[texture(1)]],
                              constant uint &flags [[buffer(0)]], device atomic_uint *bounds [[buffer(2)]],
                              uint3 i [[thread_position_in_grid]]) {
    uint3 md = uint3(maj.get_width(), maj.get_height(), maj.get_depth());
    if (any(i >= md)) return;
    int3 fd = int3(dMip.get_width(), dMip.get_height(), dMip.get_depth());
    int3 base = int3(i) * 4;
    // Scan [-1..4] inclusive (1-cell interpolation halo); max/min are idempotent on clamped borders.
    int3 lo = max(base - 1, int3(0)), hi = min(base + 4, fd - 1);
    half mx = 0.0h, mn = (flags & 6u) == 2u ? 65504.0h : 0.0h;
    for (int z = lo.z; z <= hi.z; z++)
    for (int y = lo.y; y <= hi.y; y++)
    for (int x = lo.x; x <= hi.x; x++) {
        half4 v = dMip.read(uint3(x, y, z));
        mx = max(mx, v.y);
        mn = min(mn, v.z);
    }
    half outMx = half(min(float(mx) * 1.002f, 65504.0f));
    maj.write(half4(outMx, mn, 0.0h, 0.0h), i);
    if (float(outMx) > 1e-5f) {
        atomic_fetch_min_explicit(&bounds[0], i.x, memory_order_relaxed);
        atomic_fetch_min_explicit(&bounds[1], i.y, memory_order_relaxed);
        atomic_fetch_min_explicit(&bounds[2], i.z, memory_order_relaxed);
        atomic_fetch_max_explicit(&bounds[3], i.x, memory_order_relaxed);
        atomic_fetch_max_explicit(&bounds[4], i.y, memory_order_relaxed);
        atomic_fetch_max_explicit(&bounds[5], i.z, memory_order_relaxed);
    }
}

// 6. Source-Separated Hot/Cold Spectral Mip-SH-Diffusion (R2) & R1/R4 Prepass
inline float ae_cone_tau(Grid dMip, constant FireBox &s, float3 p, float3 dir, float maxDist,
                         float tauCap = 56.0f, bool blockSolid = false, bool applyShadowDens = true) {
    float cell = s.span.y / s.grid.y;
    float invCell = s.grid.y / s.span.y;
    float3 invSpan = 1.0f / s.span.xyz;
    float3 uv0 = (p - s.lo.xyz) * invSpan;
    float3 duv = dir * invSpan;
    float off = 0.0f, ds = cell * 0.75f, tau = 0.0f;
    float shadowDens = applyShadowDens ? s.ext.look1.w : 1.0f;
    // ds / cell = 0.75 * 1.24^j, so log2(ds / cell) advances linearly except on a clipped final step.
    float lodRun = -0.415037513f; // log2(0.75)
    for (int j = 0; j < 30 && off < maxDist && tau < tauCap; j++) {
        float step = min(ds, maxDist - off);
        float3 uv = uv0 + duv * (off + 0.5f * step);
        if (any(uv < 0.0f) || any(uv > 1.0f)) break;
        float lod = (step < ds) ? clamp(log2(max(step * invCell, 1.0f)), 0.0f, 6.0f) : clamp(lodRun, 0.0f, 6.0f);
        half4 dm = dMip.sample(ae_zero, uv, level(lod));
        if (blockSolid && float(dm.w) > 0.01f) {
            // Confirm against mip 0 along the ray so grazing a floor keeps open air lit
            // while thin solid walls and eaves block direct and forward-scattered light.
            float sOcc = (lod <= 0.25f) ? float(dm.w) : float(dMip.sample(ae_zero, uv, level(0.0f)).w);
            if (sOcc > 0.5f || float(dm.w) > 0.85f) return 128.0f;
            if (step > cell * 1.5f) {
                float3 uA = uv0 + duv * (off + 0.25f * step);
                float3 uB = uv0 + duv * (off + 0.75f * step);
                if (float(dMip.sample(ae_zero, uA, level(0.0f)).w) > 0.5f ||
                    float(dMip.sample(ae_zero, uB, level(0.0f)).w) > 0.5f) return 128.0f;
            }
        }
        tau += (float(dm.x) * shadowDens) * step;
        off += step;
        ds *= 1.24f;
        lodRun += 0.310340106f; // log2(1.24)
    }
    return tau;
}

// Wrenninge, Kulla & Lundqvist (2013) higher-order scattering octaves (k = 1..3,
// a = 0.5, b = 0.5) reusing the already-marched shadow optical depth tau.
// Weighted by (b * w0)^k so high-albedo steam glows deep inside while low-albedo
// soot stays dark; tau >= 120 excludes ae_cone_tau's 128.0 solid-obstacle sentinel.
inline float3 ae_wrenninge_octaves(float tau, float3 w0, float ms) {
    if (!(ms > 0.0f) || !(tau < 120.0f)) return float3(0.0f);
    float t = max(tau, 0.0f);
    float3 bw = 0.5f * w0;
    float3 bw2 = bw * bw;
    return (bw * exp(-t * 0.5f) + bw2 * exp(-t * 0.25f) + (bw2 * bw) * exp(-t * 0.125f)) * ms;
}

#include <metal_raytracing>

// Fast scene-wide opaque shadow query for baked uncoupled plume lighting
// (ae_direct_l01 and ae_r5_init). meta.x = active, meta.yz = packed per-light
// ignore shadow_group bytes (0..255), meta.w bits: shadow groups, one-sided casters.
inline bool ae_shadow_occluded(metal::raytracing::instance_acceleration_structure tree,
                               device const Object *obj, uint4 meta,
                               device const Vertex *vertices, device const uint *indices,
                               float3 p, float3 d, float dist, uint ignore) {
    if (meta.x == 0u) return false;
    uint bits = as_type<uint>(dist);
    if (bits <= 16u || bits > 0x7f800000u) return false;
    float end = (bits == 0x7f800000u) ? as_type<float>(0x7f7ffff0u)
                                      : max(0.0f, dist - max(1e-4f, dist * 1e-4f));
    if (end <= 0.0f) return false;
    if (meta.w & 2u) {
        using namespace metal::raytracing;
        intersection_params params;
        params.assume_geometry_type(geometry_type::triangle);
        params.force_opacity(forced_opacity::non_opaque);
        intersection_query<triangle_data,instancing> iq(ray(p,d,0.f,end),tree,2u,params);
        while (iq.next()) {
            device const Object &o=obj[iq.get_candidate_instance_id()];
            if (ignore && o.finish.w==0.f && ((uint(o.origin.w)>>1u)&255u)==ignore) continue;
            if (!culls_backfaces(o) || front_face(vertices,indices,o,iq.get_candidate_primitive_id(),
                                                   iq.get_candidate_ray_direction(),.5f)) return true;
        }
        return false;
    }
    metal::raytracing::intersector<metal::raytracing::triangle_data, metal::raytracing::instancing> q;
    q.assume_geometry_type(metal::raytracing::geometry_type::triangle);
    if (ignore == 0u || meta.w == 0u) {
        q.accept_any_intersection(true);
        auto h = q.intersect(metal::raytracing::ray(p, d, 0.0f, end), tree, 2u);
        return h.type != metal::raytracing::intersection_type::none;
    }
    q.accept_any_intersection(false);
    float start = 0.0f;
    for (uint k = 0u; k < 16u; ++k) {
        auto h = q.intersect(metal::raytracing::ray(p, d, start, end), tree, 2u);
        if (h.type == metal::raytracing::intersection_type::none) return false;
        device const Object &o = obj[h.instance_id];
        if (o.finish.w == 0.0f && ((uint(o.origin.w) >> 1u) & 255u) == ignore) {
            start = h.distance + max(0x1p-19f, h.distance * 0x1p-18f);
            if (start >= end) return false;
            continue;
        }
        return true;
    }
    return true;
}

kernel void ae_direct_l01(constant FireBox &s [[buffer(0)]], constant AetherUni &au [[buffer(1)]],
                          device const CoalLight *lights [[buffer(2)]],
                          device const Object *obj [[buffer(3)]],
                          metal::raytracing::instance_acceleration_structure shadowTree [[buffer(4)]],
                          constant uint4 &shadowMeta [[buffer(5)]],
                          device const MapBank &bank [[buffer(6)]],
                          constant uint *lightObj [[buffer(7)]],
                          device const Vertex *vertices [[buffer(8)]],
                          device const uint *indices [[buffer(9)]],
                          Grid dMip [[texture(0)]], Output shL0 [[texture(1)]], Output shDir [[texture(2)]],
                          Output flux36 [[texture(3)]],
                          uint3 i [[thread_position_in_grid]]) {
    uint3 d = uint3(shL0.get_width(), shL0.get_height(), shL0.get_depth());
    if (any(i >= d)) return;
    float3 uv = (float3(i) + 0.5f) / float3(d);
    float sig = float(dMip.read(i).x);
    if (sig < 1e-4f) {
        shL0.write(half4(0.0h), i);
        shDir.write(half4(0.0h), i);
        if (!is_null_texture(flux36)) flux36.write(half4(0.0h), i);
        return;
    }
    float cell = s.span.y / s.grid.y;
    float3 cov = float3(0.0f);
    for (int j = 0; j < 5; j++) {
        float r = cell * 1.35f * float(1 << j), lv = float(j);
        cov.x += r * float(dMip.sample(ae_zero, uv + float3(0, r / s.span.y, 0), level(lv)).x);
        cov.y += r * float(dMip.sample(ae_zero, uv - float3(0, r / s.span.y, 0), level(lv)).x);
        float sd = float(dMip.sample(ae_zero, uv + float3(0, 0, r / s.span.z), level(lv)).x)
                 + float(dMip.sample(ae_zero, uv - float3(0, 0, r / s.span.z), level(lv)).x)
                 + float(dMip.sample(ae_zero, uv + float3(r / s.span.x, 0, 0), level(lv)).x)
                 + float(dMip.sample(ae_zero, uv - float3(r / s.span.x, 0, 0), level(lv)).x);
        cov.z += r * (sd * 0.25f);
    }
    cov *= au.ext.look1.w;
    float openSky = clamp(exp(-0.34f * cov.x) * 0.62f + exp(-0.30f * cov.z) * 0.38f, 0.0f, 1.0f);
    float openDn = exp(-0.42f * cov.y);

    float3 w0 = clamp(au.albedo.rgb, float3(0.0f), float3(0.999f));
    if (au.ext.meta.x <= 0.5f && (uint(au.mode.y) & 32u) != 0u && dot(w0, float3(1.0f)) < 1e-4f) w0 = float3(0.92f, 0.93f, 0.95f);
    const float3 luma = float3(0.2126f, 0.7152f, 0.0722f);
    bool steamOnly = (uint(au.mode.y) & 32u) != 0u;
    int mode = int(au.mode.x + 0.5f);

    float3 p = s.lo.xyz + uv * s.span.xyz;
    float3 hotL = float3(0.0f), fwdL = float3(0.0f), L1 = float3(0.0f);
    float sumE = 0.0f, sumT = 0.0f, maxD = length(s.span.xyz);
    float3 w4 = (w0 * w0) * (w0 * w0);

    bool blockSolid = (uint(au.mode.y) & 64u) == 0u;
    float ms = (au.ext.look2.z > 0.0f) ? min(au.ext.look2.z, 2.0f) : 0.0f;
    // MipSH cascades shL0 across 6 octaves in ae_multi_cascade, so temper its
    // injected Wrenninge gain slightly to stay luminous without washing flat.
    float msGain = (mode == 2) ? (ms * 0.65f) : ms;
    float extCap = (ms > 0.0f) ? 56.0f : ((mode == 2) ? 24.0f : 18.0f);
    float coalCap = (mode == 2) ? 36.0f : 18.0f;

    if (au.sunDir.w > 0.5f) {
        float3 sd = normalize(au.sunDir.xyz);
        float3 e = au.sunRad.rgb * w0;
        float ey = dot(e, luma);
        float tauS = (ey > 0.0f && ae_shadow_occluded(shadowTree, obj, shadowMeta, vertices, indices, p, sd, INFINITY, 0u))
            ? 128.0f : ae_cone_tau(dMip, s, p, sd, maxD, extCap, blockSolid);
        float tr = (tauS < 18.0f) ? exp(-tauS) : 0.0f;
        hotL += e * tr; L1 += sd * (ey * tr);
        if (mode == 2 && tauS < 64.0f) {
            // Reduced-extinction similarity-theory forward-scatter lobe matching local lights.
            float trFwd = max(exp(-tauS * 0.30f) - tr, 0.0f) * 0.16f;
            fwdL += au.sunRad.rgb * (w4 * trFwd);
        }
        if (msGain > 0.0f && tauS < 120.0f) fwdL += e * ae_wrenninge_octaves(tauS, w0, msGain);
        sumE += ey; sumT += ey * tr;
    }
    for (uint j = 0; j < 8u; j++) {
        FireLight q = s.lights[j];
        if (q.center.w == 0.0f) break;
        float3 dl = q.center.xyz - p;
        float d2 = dot(dl, dl), dist = sqrt(max(d2, 1e-6f));
        float3 ld = dl / dist;
        float area = q.center.w;
        float beam = plume_lamp_beam(q, obj[lightObj[j]], -ld, bank);
        if (beam <= 0.0f) continue;
        float soft = max(abs(area), cell * cell * 4.0f);
        float gain = (area < 0.0f) ? (beam / (d2 + soft)) : (area * beam / (d2 + soft));
        uint ign = ((j < 4u ? shadowMeta.y : shadowMeta.z) >> ((j & 3u) * 8u)) & 255u;
        float tauL = ae_shadow_occluded(shadowTree, obj, shadowMeta, vertices, indices, p, ld, dist, ign)
            ? 128.0f : ae_cone_tau(dMip, s, p, ld, dist, extCap, blockSolid);
        float trL = (tauL < 18.0f) ? exp(-tauL) : 0.0f;
        float3 e = q.flux.xyz * (gain * w0);
        float ey = dot(e, luma);
        hotL += e * trL; L1 += ld * (ey * trL);
        if (mode == 2 && tauL < 64.0f) {
            // Reduced-extinction similarity-theory forward-scatter lobe (g_eff ~ 0.74) for rich multi-meter subsurface glow
            float trFwd = max(exp(-tauL * 0.30f) - trL, 0.0f) * 0.16f;
            fwdL += q.flux.xyz * (gain * w4 * trFwd);
        }
        if (msGain > 0.0f && tauL < 120.0f) fwdL += e * ae_wrenninge_octaves(tauL, w0, msGain);
        sumE += ey; sumT += ey * trL;
    }
    float fsScale = au.ext.look3.w;
    if (!steamOnly && fsScale > 0.0f && (s.power.x + s.power.y + s.power.z) > 1e-4f) {
        uint3 sz = uint3(s.grid.xyz) / 4u;
        uint3 tiles = (sz + 5u) / 6u;
        uint begin = sz.x * sz.y * sz.z;
        bool comb = (uint(au.mode.y) & 2048u) != 0u;
        float soft2 = comb ? max(cell * cell * 6.0f, 0.0012f * maxD * maxD)
                           : max(cell * cell * 18.0f, 0.004f * maxD * maxD);
        float fsTight = au.ext.look4.x;
        float coalCapEff = (fsTight == 1.0f) ? coalCap : min(coalCap / fsTight, 120.0f);
        // CoalLight.power is radiant intensity (integral of emission dV, W/sr);
        // the single 1/(4*pi) isotropic phase factor is applied to hotS/fwdL below.
        uint nTiles = tiles.x * tiles.y * tiles.z;
        for (uint j = 0; j < nTiles; j++) {
            CoalLight src = lights[begin + j];
            if (src.power.w < 1e-5f) continue;
            float3 dl = src.center.xyz - p;
            float d2 = dot(dl, dl);
            float invD2 = 1.0f / (d2 + src.center.w + soft2);
            float3 e = src.power.xyz * (w0 * invD2);
            if (fsScale != 1.0f) e *= fsScale;
            float ey = dot(e, luma);
            // Prune negligible tiles before cone-marching (ey bounds both direct and fwdL since wSub <= w0).
            if (ey <= max(1e-6f, 2e-4f * (sumT + dot(fwdL, luma)))) continue;
            float dist = sqrt(max(d2, 1e-6f));
            float3 ld = dl / dist;
            // Internal firelight uses fire_scatter_tightness alone, decoupled from external shadow_density.
            float tauC = ae_cone_tau(dMip, s, p, ld, dist, coalCapEff, blockSolid, false);
            // Preserve ae_cone_tau's exact 128.0 solid-obstacle sentinel when fsTight < 1.
            if (fsTight != 1.0f && tauC != 128.0f) tauC *= fsTight;
            float trC = (tauC < 18.0f) ? exp(-tauC) : 0.0f;
            hotL += e * trC; L1 += ld * (ey * trC);
            if (mode == 2 && tauC < 64.0f) {
                // Multi-octave warm-shifted internal firelight scattering through dense soot.
                // Keep combusting soot attenuation and albedo scaling tight so thick dark
                // plumes retain self-shadowed contrast instead of washing into a flat glow.
                float3 k0 = comb ? float3(0.32f, 0.42f, 0.55f) : float3(0.28f, 0.36f, 0.48f);
                float3 k1 = comb ? float3(0.16f, 0.23f, 0.35f) : float3(0.11f, 0.16f, 0.26f);
                float3 trSub = max(exp(-tauC * k0) - trC, float3(0.0f)) * (comb ? 0.50f : 0.22f)
                             + max(exp(-tauC * k1) - trC, float3(0.0f)) * (comb ? 0.12f : 0.06f);
                float3 wSub = comb ? (w0 * (0.32f + 0.68f * w0)) : (w0 * w0);
                float subGain = (fsScale == 1.0f) ? invD2 : (invD2 * fsScale);
                fwdL += src.power.xyz * (wSub * trSub * subGain);
            }
            sumE += ey; sumT += ey * trC;
        }
    }
    // Normalize the first moment before invEm scaling so HDR fire keeps |j1| <= 1.
    float3 j1 = L1 / max(sumT, 1e-5f);
    float invEm = (!steamOnly && s.sky.w > 1.0f) ? (1.0f / s.sky.w) : 1.0f;
    float3 cool = 0.5f * w0 * (au.skyRad.rgb * openSky + au.gndRad.rgb * openDn) * invEm;
    float3 hotS = hotL * (invEm / 12.5663706f);
    fwdL *= invEm;
    L1 *= invEm;
    float W = 1.0f - exp(-sig * cell);
    if (mode == 2) {
        // A first moment of attenuated light cancels out for opposed sources.
        if (!is_null_texture(flux36)) {
            flux36.write(half4(half3(j1 * W), half(W)), i);
        }
        float tHot = (sumE > 1e-6f) ? clamp(sumT / sumE, 0.0f, 1.0f) : 0.0f;
        float3 coolSub = cool + fwdL * (1.0f / 12.5663706f);
        shL0.write(half4(half3(min(coolSub, float3(16000.0f)) * W), half(W)), i);
        shDir.write(half4(half3(min(hotS, float3(16000.0f)) * W), half(tHot)), i);
    } else {
        L1 += float3(0, 0.5f, 0) * (dot(au.skyRad.rgb * w0 * openSky * 6.2831853f, luma) * invEm)
            - float3(0, 0.5f, 0) * (dot(au.gndRad.rgb * w0 * openDn * 6.2831853f, luma) * invEm);
        float3 l0Out = (ms > 0.0f) ? (cool + hotS + fwdL * (1.0f / 12.5663706f)) : (cool + hotS);
        shL0.write(half4(half3(min(l0Out, float3(16000.0f)) * W), half(W)), i);
        shDir.write(half4(half3(clamp(L1 * (W / 12.5663706f), float3(-16000.0f), float3(16000.0f))), half(openSky)), i);
    }
}

constant float ae_casc_lods[6]     = { 0.9f, 1.6f, 2.4f, 3.3f, 4.2f, 5.1f };
constant float ae_casc_fps[6]      = { 1.86606598f, 3.03143311f, 5.27803183f, 9.84915543f, 18.3791733f, 34.2967491f };
constant float ae_casc_barScale[6] = { 0.410534531f, 0.666915298f, 1.0f, 1.0f, 1.0f, 1.0f };
constant float ae_casc_dirWts[6]   = { 0.380800009f, 0.221952006f, 0.125772804f, 0.0641441271f, 0.0319865383f, 0.0148301227f };

kernel void ae_multi_cascade(constant FireBox &s [[buffer(0)]], constant AetherUni &au [[buffer(1)]],
                             Grid dMip [[texture(0)]], Grid shL0 [[texture(1)]], Grid shDir [[texture(2)]],
                             Grid body0 [[texture(3)]], Grid body1 [[texture(4)]],
                             Output outSoot [[texture(5)]], Output outDir [[texture(6)]],
                             uint3 i [[thread_position_in_grid]]) {
    uint3 d = uint3(outSoot.get_width(), outSoot.get_height(), outSoot.get_depth());
    if (any(i >= d)) return;
    float burnt = mix(voxel(body0, i).y, voxel(body1, i).y, s.clock.y);
    float sig = float(dMip.read(i).x)*ae_density_unit(au);
    if (sig < 1e-4f) {
        outSoot.write(half4(0.0h, 0.0h, 0.0h, half(burnt)), i);
        outDir.write(half4(0.0h), i);
        return;
    }
    float3 uv = (float3(i) + 0.5f) / float3(d);
    float cell = ae_density_unit(au)*s.span.y / s.grid.y;
    float3 w0 = clamp(au.albedo.rgb, float3(0.0f), float3(0.999f));
    if (au.ext.meta.x <= 0.5f && (uint(au.mode.y) & 32u) != 0u && dot(w0, float3(1.0f)) < 1e-4f) w0 = float3(0.92f, 0.93f, 0.95f);
    int mode = int(au.mode.x + 0.5f);
    float4 m0 = float4(shL0.read(i));
    float4 d0 = float4(shDir.read(i));
    float W = max(m0.a, 1e-5f);

    if (mode == 1) {
        float3 direct = m0.rgb / W, dirVec = d0.xyz / W;
        float4 n4 = float4(shL0.sample(ae_zero, uv, level(2.4f)));
        float4 f4 = float4(shL0.sample(ae_zero, uv, level(4.0f)));
        float3 multi = (n4.rgb / max(n4.a, 1e-4f)) *
            (w0 * 0.45f * (1.0f - exp(-float(dMip.sample(ae_zero, uv, level(2.4f)).x) * cell * 5.2f)))
                     + (f4.rgb / max(f4.a, 1e-4f)) *
                         (w0 * w0 * 0.25f * (1.0f - exp(-float(dMip.sample(ae_zero, uv, level(4.0f)).x) * cell * 16.0f)));
        outSoot.write(half4(half3(min((direct + multi) * m0.a, float3(32000.0f))), half(burnt)), i);
        outDir.write(half4(half3(clamp(dirVec * m0.a, float3(-32000.0f), float3(32000.0f))), half(m0.a)), i);
        return;
    }


    // Precompute wts[k] * wc^orders[k] for orders = {1, 2.2, 4.5, 9, 18, 36} via repeated squaring.
    float3 wc = max(w0, float3(1e-6f));
    float3 w2 = wc * wc, w45 = (w2 * w2) * sqrt(wc), w9 = w45 * w45, w18 = w9 * w9;
    float3 wPow[6] = {
        wc * 0.56f, powr(wc, float3(2.2f)) * 0.48f, w45 * 0.40f,
        w9 * 0.30f, w18 * 0.22f, (w18 * w18) * 0.15f
    };

    if (mode == 2) {
        float invW0 = 1.0f / W;
        float3 C = m0.rgb * invW0, H = d0.rgb * invW0;
        float tauHot = -log(max(d0.a, 1e-5f));
        float3 M = float3(0.0f);
        bool steamOnly = (uint(au.mode.y) & 32u) != 0u;
        float barK = steamOnly ? 0.34f : 0.44f;
        float barrier = (au.micro.z > 0.f ? 0.44f : barK) * max(tauHot - 1.0f, 0.0f);
        float cell14 = cell * 1.4f;
        for (int k = 0; k < 6; k++) {
            float4 cM = float4(shL0.sample(ae_zero, uv, level(ae_casc_lods[k])));
            if (cM.a < 1e-4f) continue;
            float invW = 1.0f / cM.a;
            float3 hM = float3(shDir.sample(ae_zero, uv, level(ae_casc_lods[k])).rgb) * invW;
            float scW = 1.0f - exp(-float(dMip.sample(ae_zero, uv, level(ae_casc_lods[k])).x) * cell14 * ae_casc_fps[k]);
            float3 Ck = cM.rgb * invW;
            float Bk = exp(-barrier * ae_casc_barScale[k]);
            // Forward-scattered fire and sun light also travel in C. Block its warm
            // component behind dense smoke while letting cool ambient sky reach the core.
            float warm = smoothstep(0.10f, 0.55f, (Ck.r - Ck.b) / max(Ck.r + Ck.b, 1e-5f));
            Ck *= mix(1.0f, Bk, warm);
            M += (Ck + Bk * hM) * (wPow[k] * scW);
        }
        // Store occupancy-premultiplied (C+M) in outSoot and direct hot H in outDir (denom W in outDir.a)
        outSoot.write(half4(half3(min((C + M) * m0.a, float3(32000.0f))), half(burnt)), i);
        outDir.write(half4(half3(min(H * m0.a, float3(32000.0f))), half(m0.a)), i);
        return;
    }

    float invW0 = 1.0f / W;
    float3 direct = m0.rgb * invW0, dirVec = d0.xyz * invW0;
    float3 multi = float3(0.0f), mDir = float3(0.0f);
    for (int k = 0; k < 6; k++) {
        float4 s4 = float4(shL0.sample(ae_zero, uv, level(ae_casc_lods[k])));
        if (s4.a < 1e-4f) continue;
        float invW = 1.0f / s4.a;
        float scW = 1.0f - exp(-float(dMip.sample(ae_zero, uv, level(ae_casc_lods[k])).x) * cell * ae_casc_fps[k]);
        multi += (s4.rgb * invW) * (wPow[k] * scW);
        mDir += (float3(shDir.sample(ae_zero, uv, level(ae_casc_lods[k])).xyz) * invW) * (ae_casc_dirWts[k] * scW);
    }
    float3 total = (mode == 4) ? multi : (direct + multi);
    float3 outD = (mode == 4) ? mDir : (dirVec + mDir);
    outSoot.write(half4(half3(min(total * m0.a, float3(32000.0f))), half(burnt)), i);
    outDir.write(half4(half3(clamp(outD * m0.a, float3(-32000.0f), float3(32000.0f))), half(m0.a)), i);
}

// Surface NEE uses the fixed-size thermal CDF. Reserve axial strata for
// the columns, pairing neighboring steam tiles to reclaim those slots.
// This preserves all steam power and works for sources outside the box.
inline CoalLight ae_column_cluster(device const Object *obj,constant AetherUni &au,uint id,uint strata) {
    device const Object &o=obj[uint(au.pt0Pos[id/strata])];
    float3 energy=0, moment=0;
    float second=0, weight=0;
    uint poses=uint(au.pt1Flux.y);
    for (uint t=0;t<poses;++t) {
        float time=poses==1 ? 0.f : t==0 ? .211324865f : .788675135f;
        AeExhaust e=ae_pose(o,time);
        constexpr uint taps=12;
        for (uint k=0;k<taps;++k) {
            float3 u=float3((float(id%strata)+(float(k)+.5f)/taps)/float(strata),
                            (float((5*k)%taps)+.5f)/taps,fract(.61803399f*float(k)));
            float invPdf;
            float3 x, j=ae_column_sample(e,u,x,invPdf)/float(strata*taps*poses);
            // fire_incident applies the steam and cryo shadow to the
            // receiver. Average only the column's own escape here.
            float y=1-2*(float(k)+.5f)/taps, a=2.39996323f*float(k);
            float3 d=float3(sqrt(1-y*y)*cos(a),y,sqrt(1-y*y)*sin(a));
            j*=exp(-ae_ex_tau(obj,au,x,d,INFINITY,time));
            float w=dot(j,float3(1));
            moment+=w*x;
            second+=w*dot(x,x);
            energy+=j;
            weight+=w;
        }
    }
    float3 center=moment/max(weight,1.e-20f);
    float radius2=max(0.f,second/max(weight,1.e-20f)-dot(center,center));
    return CoalLight{float4(center,radius2),float4(energy,weight)};
}
inline CoalLight ae_steam_cluster(constant FireBox &s,constant AetherUni &au,Grid density,Grid soot,Grid dir,
                                  uint id,uint reserve,uint3 n) {
    uint first=id<2*reserve ? 2*(id-reserve) : id;
    uint count=id<2*reserve ? 2u : 1u;
    float3 power=0, moment=0;
    float3 dx=s.span.xyz/s.grid.xyz;
    for (uint j=first;j<first+count;++j) {
        uint3 origin=4u*uint3(j%n.x,(j/n.x)%n.y,j/(n.x*n.y));
        for (uint k=0;k<64;++k) {
            uint3 q=origin+uint3(k%4,k/4%4,k/16);
            float medium=float(density.read(q).w)*ae_density_unit(au);
            if (medium<=0) continue;
            float4 E=float4(dir.read(q));
            if (E.a<=0) continue;
            float3 L=int(au.mode.x)==2 ? (E.rgb+float3(soot.read(q).rgb))/E.a :
                      (E.rgb+au.albedo.rgb*float3(soot.read(q).rgb))/(4*pi*E.a);
            float3 jv=medium*L;
            power+=jv;
            moment+=(float3(q)+.5f)*dot(jv,float3(1));
        }
    }
    float3 p=s.lo.xyz+dx*moment/max(1.e-20f,dot(power,float3(1)));
    power*=dx.x*dx.y*dx.z;
    return CoalLight{float4(p,2.4f*dot(dx,dx)),float4(power,dot(power,float3(1)))};
}

// 7. Scattered-Steam CoalLight Receiver GI (populates lights[0..n-1] for existing prefix/gather/fire_incident)
kernel void ae_cluster_steam(constant FireBox &s [[buffer(0)]], constant AetherUni &au [[buffer(1)]],
                             device CoalLight *lights [[buffer(2)]],
                             device const Object *objects [[buffer(3)]],
                             Grid dMip [[texture(0)]], Grid outSoot [[texture(1)]], Grid outDir [[texture(2)]],
                             uint3 group [[thread_position_in_grid]]) {
    uint3 n = uint3(s.grid.xyz) / 4u;
    if (any(group >= n)) return;
    if (uint(au.mode.y)&64u) {
        uint id=(group.z*n.y+group.y)*n.x+group.x;
        uint columns=min(uint(au.micro.x),4u);
        uint strata=columns ? min(16u,(n.x*n.y*n.z)/(2u*columns)) : 0;
        uint reserve=strata*columns;
        lights[id]=id<reserve ? ae_column_cluster(objects,au,id,strata) :
                                ae_steam_cluster(s,au,dMip,outSoot,outDir,id,reserve,n);
        return;
    }
    int mode = int(au.mode.x + 0.5f);
    float3 w0 = clamp(au.albedo.rgb, float3(0.0f), float3(0.999f));
    float3 dx = s.span.xyz / s.grid.xyz;
    float invCell = 1.0f / max(min(dx.x, min(dx.y, dx.z)), 1e-3f);
    float3 energy = float3(0.0f), pos = float3(0.0f);
    float weight = 0.0f;
    uint3 base = group * 4u;
    for (uint z = 0u; z < 4u; ++z)
    for (uint y = 0u; y < 4u; ++y)
    for (uint x = 0u; x < 4u; ++x) {
        uint3 i = base + uint3(x, y, z);
        float sig = float(dMip.read(i).x);
        if (sig < 0.05f) continue;
        float4 d4 = float4(outDir.read(i));
        float occ = d4.a;
        if (occ < 1e-4f) continue;
        float3 sRGB = float3(outSoot.read(i).rgb);
        float invW = smoothstep(0.0f, 0.06f, occ) / occ;
        float3 l0 = (mode == 5) ? ((w0 * sRGB + d4.rgb) * (invW / 12.5663706f)) : ((sRGB + d4.rgb) * invW);
        // Cap effective sig at 1/cell so optically thick cells contribute first-surface exitance only (no core over-count)
        float3 q = max(l0, float3(0.0f)) * (min(sig, invCell) * 0.28f);
        float lum = q.x + q.y + q.z;
        if (lum < 1e-4f) continue;
        weight += lum;
        energy += q;
        pos += lum * (float3(i) + 0.5f);
    }
    uint id = (group.z * n.y + group.y) * n.x + group.x;
    float3 xyz = s.lo.xyz + dx * (pos / max(weight, 1e-12f));
    float3 power = min(energy * (dx.x * dx.y * dx.z), float3(80000.0f));
    lights[id] = CoalLight{ float4(xyz, 2.4f * dot(dx, dx)), float4(power, power.x + power.y + power.z) };
}

// Eight taps at ±1/6 texel give [1,10,1]/12 along each axis. Together with trilinear
// reconstruction this matches the cubic spline's variance. Filter both numerators
// and their shared occupancy, preserving the independent surface burn channel.
kernel void ae36_prefilter(Grid a [[texture(0)]], Grid b [[texture(1)]], Grid maj [[texture(2)]],
        Output ma [[texture(3)]], Output mb [[texture(4)]], uint3 i [[thread_position_in_grid]]) {
    uint3 n = uint3(a.get_width(),a.get_height(),a.get_depth());
    if (any(i>=n)) return;
    float3 dx=1.f/float3(n), u=(float3(i)+.5f)*dx;
    float3 M=0.f;
    float4 H=0.f;
    if (maj.read(i/4u).x>half(1e-5f)) {
        for (uint j=0;j<8u;++j) {
            float3 o = select(float3(-1.f),float3(1.f),(uint3(j)&uint3(1,2,4))!=0u);
            float3 v = u+o*(dx/6.f);
            M += field(a,v).rgb;
            H += field(b,v);
        }
    }
    ma.write(half4(half3(.125f*M),a.read(i).a),i);
    mb.write(half4(.125f*H),i);
}
