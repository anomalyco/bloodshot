// Edge-aware dual-lobe à trous in linear radiance, matching
// src/linux/trace/filter.c (split = true). Only the primary diffuse lobe is
// demodulated by pigment; glossy light is filtered undemodulated. Mixed and
// defocused pixels on the final pass are reconstructed in exposed light using
// a 14x14 workgroup tile for the 7x7 ring patch comparison.
struct DenoiseParams {
    width: u32,
    height: u32,
    pass_idx: u32,
    flags: u32, // bit 0: last, bit 1: no_hist, bit 2: wide
    budget: f32,
    coverage_in: f32,
    phi_n2: f32,
    phi_z_step: f32,
    slope: f32,
    pupil: f32,
    inv_focus: f32,
    pad0: f32,
}

@group(0) @binding(0) var<uniform> dp: DenoiseParams;
@group(0) @binding(1) var<storage, read> diff_in: array<vec4f>;
@group(0) @binding(2) var<storage, read> gloss_in: array<vec4f>;
@group(0) @binding(3) var<storage, read_write> diff_out: array<vec4f>;
@group(0) @binding(4) var<storage, read_write> gloss_out: array<vec4f>;
@group(0) @binding(5) var<storage, read> normal_z: array<vec4f>;
@group(0) @binding(6) var<storage, read> tint_rough: array<vec4f>;
@group(0) @binding(7) var<storage, read> id_sec: array<vec2u>;

var<workgroup> tile_exp: array<vec4f, 196>;
var<workgroup> tile_l2: array<f32, 196>;

const id_none: u32 = 0xffffffffu;
const id_mixed: u32 = 0xfffffffeu;

fn sq(x: f32) -> f32 { return x * x; }
fn lum(v: vec3f) -> f32 { return dot(v, vec3f(0.2126, 0.7152, 0.0722)); }
fn finite1(x: f32) -> bool { return (bitcast<u32>(x) & 0x7fffffffu) < 0x7f800000u; }
fn finite3(v: vec3f) -> bool {
    return all((bitcast<vec3u>(v) & vec3u(0x7fffffffu)) < vec3u(0x7f800000u));
}
fn exposed_at(idx: u32) -> vec4f { return diff_in[idx] + gloss_in[idx]; }

fn patch_tile(lx: i32, ly: i32, ox: i32, oy: i32) -> f32 {
    var delta = 0.0;
    var light = 0.0;
    let cx = lx + 3;
    let cy = ly + 3;
    for (var y = -1; y <= 1; y++) {
        for (var x = -1; x <= 1; x++) {
            if (x == 0 && y == 0) { continue; }
            let ai = u32((cy + y) * 14 + (cx + x));
            let bi = u32((cy + y + oy) * 14 + (cx + x + ox));
            let p = tile_exp[ai];
            let q = tile_exp[bi];
            let d = p.xyz - q.xyz;
            delta += max(0.0, dot(d, d) - 3.0 * (p.w + q.w));
            light += tile_l2[ai] + tile_l2[bi];
        }
    }
    return 1.0 / (1.0 + sq(delta / (24.0 * sq(0.14) + 0.14 * light)));
}

fn protect(center: vec4f, edge: bool, rough: f32, budget: f32) -> f32 {
    let power = dot(center.xyz, center.xyz) / 3.0;
    let cv2 = (center.w + sq(0.28)) / (power + 1.e-5);
    let signal = clamp(1.0 - 2.0 * cv2, 0.0, 1.0);
    var keep = 0.375 * sq(signal);
    if (edge) {
        keep = sq(clamp(1.0 - 6.0 * cv2, 0.0, 1.0));
    } else if (rough < 0.0) {
        keep = max(0.56 * clamp(4.0 * power, 0.0, 1.0), 0.8 * signal);
    }
    return keep * clamp((budget - 1.0) / 3.0, 0.0, 1.0);
}

fn finish_lobe(center: vec4f, sum: vec3f, tint: vec3f, mass: f32, variance_in: f32,
               self_w: f32, no_hist: bool, edge: bool, coverage: f32,
               rough: f32, budget: f32) -> vec4f {
    if (!(mass > 0.0) || !finite3(sum) || !finite1(variance_in)) { return center; }
    var result = sum * tint / mass;
    var variance = variance_in / sq(mass);
    if (no_hist) {
        let trust = protect(center, edge, rough, budget);
        let filt = select(1.0, coverage, edge) * (1.0 - trust);
        if (filt < 1.0) {
            result = center.xyz + (result - center.xyz) * filt;
            let raw = 1.0 - filt;
            variance = sq(filt) * variance + raw * (raw + 2.0 * filt * self_w / mass) * center.w;
        }
    }
    if (!finite3(result) || !finite1(variance)) { return center; }
    return vec4f(result, variance);
}

@compute @workgroup_size(8, 8)
fn atrous(@builtin(workgroup_id) wg: vec3u,
          @builtin(local_invocation_id) lid: vec3u,
          @builtin(local_invocation_index) lane: u32) {
    let last = (dp.flags & 1u) != 0u;
    let no_hist = (dp.flags & 2u) != 0u;
    let wide = (dp.flags & 4u) != 0u;
    let last_cov = no_hist && last && dp.coverage_in > 0.0;
    let width = i32(dp.width);
    let height = i32(dp.height);

    if (last_cov) {
        let base_x = i32(wg.x * 8u) - 3;
        let base_y = i32(wg.y * 8u) - 3;
        for (var idx = lane; idx < 196u; idx += 64u) {
            let ty = i32(idx / 14u);
            let tx = i32(idx % 14u);
            let gx = u32(clamp(base_x + tx, 0, width - 1));
            let gy = u32(clamp(base_y + ty, 0, height - 1));
            let v = exposed_at(gy * dp.width + gx);
            tile_exp[idx] = v;
            tile_l2[idx] = dot(v.xyz, v.xyz);
        }
        workgroupBarrier();
    }

    let gid = wg.xy * 8u + lid.xy;
    if (gid.x >= dp.width || gid.y >= dp.height) { return; }
    let x = i32(gid.x);
    let y = i32(gid.y);
    let lx = i32(lid.x);
    let ly = i32(lid.y);
    let p = gid.y * dp.width + gid.x;

    let gnz = normal_z[p];
    let gtr = tint_rough[p];
    let gm = id_sec[p];
    let g_normal = gnz.xyz;
    let g_z = gnz.w;
    let g_tint = gtr.xyz;
    let g_rough = gtr.w;
    let g_id = gm.x;
    let g_sec = bitcast<f32>(gm.y);

    var edge = false;
    var cov_scale = 1.0;
    if (g_id == id_mixed) {
        edge = true;
    } else if (dp.pupil > 0.0 && g_id != id_none) {
        let coc = dp.pupil * abs(1.0 / max(0.0001, g_z) - dp.inv_focus);
        let t = clamp((coc - 0.45) / (2.4 - 0.45), 0.0, 1.0);
        let blur = t * t * (3.0 - 2.0 * t);
        if (blur > 0.0) {
            edge = true;
            cov_scale = blur;
        }
    }

    let coverage = select(0.0, dp.coverage_in * cov_scale, no_hist && last);
    if ((edge && coverage == 0.0) || (g_rough < 0.0 && dp.pass_idx >= 2u && coverage == 0.0)) {
        if (last) {
            diff_out[p] = diff_in[p] + gloss_in[p];
        } else {
            diff_out[p] = diff_in[p];
            gloss_out[p] = gloss_in[p];
        }
        return;
    }

    let step = i32(1u << dp.pass_idx);
    let dual = !edge;
    let center = select(diff_in[p], exposed_at(p), edge);
    let gcenter = select(vec4f(0.0), gloss_in[p], dual);
    let stride = select(step, 1, edge);
    let ring = edge && x >= 3 && x + 3 < width && y >= 3 && y + 3 < height;

    var sum = vec3f(0.0);
    var gsum = vec3f(0.0);
    var mass = 0.0;
    var variance = 0.0;
    var self_w = 0.0;
    var gmass = 0.0;
    var gvar = 0.0;
    var gself = 0.0;

    let gt = select(max(g_tint, vec3f(1.e-4)), vec3f(1.0), edge);
    let ref_c = select(center.xyz / gt, center.xyz, edge);
    let clum = lum(center.xyz);
    let cw = max(0.0, center.w);
    let gclum = select(0.0, lum(gcenter.xyz), dual);
    let gcw = select(0.0, max(0.0, gcenter.w), dual);
    let cscale = select(max(0.01, lum(g_tint)), 1.0, edge);
    let gloss_cap = no_hist && g_rough < 0.0;
    let gcap_reach = select(0.0, 0.08 + 2.0 * gclum + sqrt(gcw), dual && gloss_cap);
    let ring_v0 = select(0.0, sq(0.16 + 0.18 * clum), ring);
    let lobe_ok = !edge && !wide && g_rough >= 0.0 && g_rough < 0.5;
    let d2_unit = select(0.0, sq(f32(step) * 2.0 * dp.slope * g_z / f32(height)), lobe_ok);
    let r4 = select(0.0, sq(sq(g_rough)), lobe_ok);

    var kw = array<f32, 5>(1.0, 4.0, 6.0, 4.0, 1.0);
    let inner = x >= 2 * stride && x + 2 * stride < width &&
                y >= 2 * stride && y + 2 * stride < height;

    for (var j = -2; j <= 2; j++) {
        let b = y + j * stride;
        if (!inner && (b < 0 || b >= height)) { continue; }
        let kj = kw[u32(j + 2)];
        let row_off = u32(b) * dp.width;
        for (var i = -2; i <= 2; i++) {
            let a = x + i * stride;
            if (!inner && (a < 0 || a >= width)) { continue; }
            let q = row_off + u32(a);
            var hm = vec2u(0u, 0u);
            if (!edge) {
                hm = id_sec[q];
                if (g_id != hm.x) { continue; }
            }
            var tap: vec4f;
            if (ring) {
                tap = tile_exp[u32((ly + 3 + j) * 14 + (lx + 3 + i))];
            } else if (edge) {
                tap = exposed_at(q);
            } else {
                tap = diff_in[q];
            }
            var k = kw[u32(i + 2)] * kj;
            var value = tap.xyz;
            var lobe_w = 1.0;
            if (!edge) {
                if (lobe_ok) {
                    let h_sec = bitcast<f32>(hm.y);
                    let sec = select(h_sec, select(g_sec, min(g_sec, h_sec), h_sec > 0.0), g_sec > 0.0);
                    if (sec > 0.0) {
                        let d2 = f32(i * i + j * j) * d2_unit;
                        let c2 = sq(sec) * r4;
                        if (d2 > 19.0 * c2) {
                            lobe_w = 0.0;
                        } else {
                            let lobe = 1.0 + d2 / max(1.e-12, c2);
                            lobe_w = 1.0 / sq(lobe);
                        }
                    }
                }
                let hnz = normal_z[q];
                let htr = tint_rough[q];
                let dn = g_normal - hnz.xyz;
                let da = g_tint - htr.xyz;
                let dz = abs(g_z - hnz.w) / max(0.0001, dp.phi_z_step * min(g_z, hnz.w));
                k *= exp2(-dot(dn, dn) / dp.phi_n2 - dz - 5.0 * dot(da, da) - 3.0 * abs(g_rough - htr.w));
                value /= max(htr.xyz, vec3f(1.e-4));
            }
            if (finite3(tap.xyz) && finite1(tap.w)) {
                var kd = k;
                if (ring) {
                    if (p != q) {
                        let d = tap.xyz - center.xyz;
                        let v = ring_v0 + 9.0 * max(0.0, center.w + tap.w);
                        let excess = max(0.0, dot(d, d) / (3.0 * v) - 1.0);
                        kd *= patch_tile(lx, ly, i, j) / (1.0 + sq(excess));
                    }
                } else {
                    let noise = sqrt(max(0.0, tap.w) + cw);
                    let dv = value - ref_c;
                    let contrast = sqrt(dot(dv, dv) * (1.0 / 3.0)) * cscale;
                    let guide = max(0.0, 0.5 * (clum + lum(tap.xyz)));
                    var reach = 0.012 + 0.08 * guide + 2.35 * noise;
                    if (edge) { reach += 0.18; }
                    kd *= 1.0 / (1.0 + sq(contrast / reach));
                }
                if (kd > 0.0) {
                    if (p == q) { self_w = kd; }
                    sum += value * kd;
                    mass += kd;
                    variance += tap.w * kd * kd;
                }
            }
            if (dual && lobe_w > 0.0) {
                let gtap = gloss_in[q];
                if (finite3(gtap.xyz) && finite1(gtap.w)) {
                    let gnoise = sqrt(max(0.0, gtap.w) + gcw);
                    let gdv = gtap.xyz - gcenter.xyz;
                    let gcontrast = sqrt(dot(gdv, gdv) * (1.0 / 3.0));
                    let gguide = max(0.0, 0.5 * (gclum + lum(gtap.xyz)));
                    var greach = 0.012 + 0.08 * gguide + 2.35 * gnoise;
                    if (gloss_cap) { greach = min(greach, gcap_reach); }
                    let kg = (k * lobe_w) / (1.0 + sq(gcontrast / greach));
                    if (kg > 0.0) {
                        if (p == q) { gself = kg; }
                        gsum += gtap.xyz * kg;
                        gmass += kg;
                        gvar += gtap.w * kg * kg;
                    }
                }
            }
        }
    }

    let dout = finish_lobe(center, sum, gt, mass, variance, self_w,
                           no_hist, edge, coverage, g_rough, dp.budget);
    if (dual) {
        let gout = finish_lobe(gcenter, gsum, vec3f(1.0), gmass, gvar, gself,
                               no_hist, false, 0.0, g_rough, dp.budget);
        if (last) {
            diff_out[p] = dout + gout;
        } else {
            diff_out[p] = dout;
            gloss_out[p] = gout;
        }
    } else {
        diff_out[p] = dout;
    }
}
