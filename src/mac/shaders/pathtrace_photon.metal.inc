// Launch parameters for one chunk of forward caustic photons from a single
// Spot3D (finish.w == 5) or directional sun (finish.w == 6).
struct PhotonLaunch {
    uint source;
    uint offset;
    uint count;
    float cell;
    float4 caster;   // xyz = dielectric caster bounding-sphere center, w = radius
    float sunDist;   // start distance along -d outside the shadow-casting scene AABB
    uint dispersive;
    float pad1, pad2;
};
static_assert(sizeof(PhotonLaunch) == 48, "PhotonLaunch ABI");

// Add positive Q16.16 radiance. Saturating integer addition is associative,
// unlike floating-point atomics, so results stay bit-identical across thread
// schedules. A deterministic per-photon jitter in [0, 1) performs unbiased
// stochastic rounding so dim photons at high counts (up to 2^25) do not
// underflow to zero. Clear each exposure, including reused allocations.
void deposit(device atomic_uint *dst, float value, float jitter) {
    if (!(value > 0.f)) return;
    uint step = uint(min(value, 65000.f) * 65536.f + jitter);
    if (!step) return;
    uint old = atomic_load_explicit(dst, memory_order_relaxed);
    while (!atomic_compare_exchange_weak_explicit(dst, &old, old + min(~old, step),
                                                  memory_order_relaxed, memory_order_relaxed)) {}
}

// Deposit incident caustic irradiance / pi (unexposed scene-linear radiance)
// into the world-space spatial hash for submerged, refracted, reflected, and
// secondary diffuse receivers. Open addressing with a non-zero 32-bit tag keeps
// disjoint cells separate; Q16.16 accumulation stays associative.
void deposit_world_face(device atomic_uint *table, int3 c, uint nb, float3 irr, float jitter) {
    uint slot = caustic_cell_hash(c, nb) & kCausticHashMask;
    uint tag = caustic_cell_tag(c, nb);
    for (uint k = 0; k < kCausticHashProbes; ++k) {
        device atomic_uint *entry = table + 4u * ((slot + k) & kCausticHashMask);
        uint cur = atomic_load_explicit(entry, memory_order_relaxed);
        while (cur == 0u) {
            if (atomic_compare_exchange_weak_explicit(entry, &cur, tag,
                                                      memory_order_relaxed, memory_order_relaxed)) {
                cur = tag;
                break;
            }
        }
        if (cur == tag) {
            deposit(entry + 1u, irr.x, jitter);
            deposit(entry + 2u, irr.y, jitter);
            deposit(entry + 3u, irr.z, jitter);
            return;
        }
    }
}

void deposit_world(device atomic_uint *table, float3 pos, float3 ng, float3 flux, float cell, float jitter) {
    float len2 = dot(ng, ng);
    if (!(cell > 0.f) || !(len2 > 0.f)) return;
    float3 n = ng * rsqrt(len2);
    float3 a = abs(n);
    float amax = max(a.x, max(a.y, a.z));
    if (!(amax > 0.f)) return;
    // Projected area on face ax is cell^2 / |n[ax]|, so flux / (pi * area)
    // equals flux * |n[ax]| / (pi * cell^2) without dividing by a small cosine.
    float invArea = 1.f / (pi * cell * cell);
    float thresh = kCausticDepositRatio * amax;
    int3 c = int3(floor(pos / cell));
    for (uint ax = 0u; ax < 3u; ++ax) {
        if (a[ax] < thresh) continue;
        float3 irr = flux * (a[ax] * invArea);
        if (!(peak(irr) > 0.f)) continue;
        uint nb = (ax << 1u) | (n[ax] < 0.f ? 1u : 0u);
        deposit_world_face(table, c, nb, irr, jitter);
    }
}

// One mid-shutter pinhole primary ray per pixel storing (geometric_normal, z).
// Unbumped geometric normals keep both screen-space photon acceptance and the
// separable gather from collapsing on strongly normal-mapped plaster or stone,
// while leaving the main shading-normal guide untouched for OIDN and AOVs.
// Passes through Pane3D (-4) to match pass_panes() staying at depth == 0.
kernel void photon_guide(Tree tree [[buffer(0)]], device const Vertex *vertices [[buffer(1)]],
                         device const uint *indices [[buffer(2)]], device const Object *objects [[buffer(3)]],
                         constant Camera &cam [[buffer(4)]], device const MapBank &bank [[buffer(6)]],
                         texture2d<half, access::write> geo [[texture(1)]],
                         uint2 p [[thread_position_in_grid]]) {
    uint2 size = uint2(geo.get_width(), geo.get_height());
    if (any(p >= size)) return;
    const float time = 0.5f;
    Lens lens = lens_at(cam, time);
    float3 d = normalize(film_axis(lens, float2(p) + 0.5f, float2(size)));
    float3 origin = lens.eye;
    float tmin = 0.f;
    uint seed = 0x51a7e1du ^ hash32(p.y * size.x + p.x);
    Query test;
    test.assume_geometry_type(geometry_type::triangle);
    [[unroll(1)]] for (uint step = 0; step < 8u; ++step) {
        World scene = {tree, objects, {vertices, indices, &bank, seed + step * 0x1323u}};
        auto hit = visible_hit(test, ray(origin, d, tmin, INFINITY), scene, 1u, time);
        if (hit.type == intersection_type::none) {
            geo.write(half4(0.h, 0.h, 0.h, 65000.h), p);
            return;
        }
        device const Object &o = objects[hit.instance_id];
        if (o.finish.w == -4.f) {
            tmin = past_pane(hit.distance);
            continue;
        }
        Facet f = surface_facet(o, vertices + o.span.x, indices + o.span.z + 3u * hit.primitive_id,
                                hit.triangle_barycentric_coord, time);
        float3 ng = dot(f.geometric, -d) < 0.f ? -f.geometric : f.geometric;
        float z = clamp(hit.distance * dot(d, lens.fwd), 0.f, 65000.f);
        geo.write(half4(float4(ng, z)), p);
        return;
    }
    geo.write(half4(0.h, 0.h, 0.h, 65000.h), p);
}

// A shared offset in four 80 nm strata. Keep the emitter position, shutter,
// visibility and Fresnel draws common: coincident rays should add back to the
// input colour even in a pixel reached by just one packet.
struct PhotonSpectrum {
    float4 lambda;
    float4 red, green, blue;
};

// Wyman, Sloan & Shirley (2013), analytic CIE 1931 2-degree observer.
float4 photon_lobe(float4 nm, float center, float left, float right) {
    float4 t = (nm - center) * select(float4(left), float4(right), nm >= center);
    return exp(-.5f * t * t);
}

// A smooth positive part for out-of-gamut primaries, relative to the local
// response so the dim ends of the spectrum stay dim. Each primary is a
// nonnegative partition of unity over this packet (the common PDF cancels).
float4 photon_primary(float4 channel, float4 scale) {
    float4 w = max(channel + sqrt(channel * channel + .0025f * scale * scale), 0.f);
    return w / max(dot(w, float4(1.f)), 1e-8f);
}

PhotonSpectrum photon_spectrum(uint id, uint source, uint key) {
    // Stratify the offset too, independently of the aperture's Weyl sequence.
    uint stratum = (id ^ hash32((id >> 6u) + source * 0x9e3779b9u)) & 63u;
    float u = (float(stratum) + uniform01(key + 19u)) * (1.f / 64.f);
    float4 nm = 380.f + 80.f * (float4(0, 1, 2, 3) + u);
    float4 x = .362f * photon_lobe(nm, 442.f, .0624f, .0374f)
             + 1.056f * photon_lobe(nm, 599.8f, .0264f, .0323f)
             - .065f * photon_lobe(nm, 501.1f, .0490f, .0382f);
    float4 y = .821f * photon_lobe(nm, 568.8f, .0213f, .0247f)
             + .286f * photon_lobe(nm, 530.9f, .0613f, .0322f);
    float4 z = 1.217f * photon_lobe(nm, 437.f, .0845f, .0278f)
             + .681f * photon_lobe(nm, 459.f, .0385f, .0725f);
    float4 scale = max(max(x, y), z);
    // Express the precise F/d/C lines in the shared obj_ior convention:
    // B is packed with the rounded F-C interval and cauchy anchors at .5876.
    // This changes the argument for *both* sides of a nested boundary.
    float4 um = nm * .001f;
    float interval = 1.f / sq(.48613f) - 1.f / sq(.65627f);
    float4 offset = (1.f / (um * um) - 1.f / sq(.58756f)) * (1.9103885f / interval);
    return PhotonSpectrum{
        rsqrt(1.f / sq(.5876f) + offset),
        photon_primary(3.2404542f * x - 1.5371385f * y - .4985314f * z, scale),
        photon_primary(-.9692660f * x + 1.8760108f * y + .0415560f * z, scale),
        photon_primary(.0556434f * x - .2040259f * y + 1.0572252f * z, scale)
    };
}

struct PhotonEmission {
    uint id;
    float3 pos, d, flux;
    float baseDiam, spreadAngle;
};

PhotonEmission emit_photon(device const Object &lamp, device const MapBank &bank,
                           constant PhotonLaunch &launch, uint id, uint key) {
    uint source = launch.source, count = launch.count;
    // The integer Weyl sequence retains angular precision beyond 2^18
    // photons. Floating-point fract(id*phi) made radial spokes there.
    float2 u = float2(min((float(id) + .5f) / float(count), 0.99999994f),
                      (float((id * 0x9e3779b9u + source * 0x21ac7315u) >> 9) + .5f) * 0x1p-23f);
    float3 pos, d, flux;
    float spreadAngle = 0.f, baseDiam = 0.f;
    if (lamp.finish.w == 6.f) {
        // Directional sun: sample direction across the solar disk, then aim a
        // uniform disc of radius R perpendicular to d through the dielectric
        // caster bounding sphere and step back outside the full scene AABB.
        float R = launch.caster.w;
        if (!(R > 0.f)) return {};
        float c = clamp(lamp.cone.x, 1e-4f, 1.f);
        float height = max(0.f, 1.f - c);
        float2 ud = float2(uniform01(key), uniform01(key + 1u));
        float3 sunDir = normalize(lamp.z.xyz);
        d = height > 0.f ? cone_direction(sunDir, height, ud) : sunDir;
        float3 tx = basis_x(d);
        float3 ty = cross(d, tx);
        float2 disk = polar(u.y) * (sqrt(u.x) * R);
        float3 target = launch.caster.xyz + tx * disk.x + ty * disk.y;
        pos = target - d * launch.sunDist;
        float discArea = pi * R * R;
        // Uniform solar-disk radiance L = E / (pi * (1 - c^2)); with
        // pdf_d = 1 / (2*pi*(1 - c)) and pdf_x = 1 / (pi * R^2),
        // flux = E * (pi * R^2 / N) * (2 / (1 + c)), reducing to E * A / N at c = 1.
        flux = lamp.emit.rgb * ((discArea / float(count)) * (2.f / (1.f + c)));
        baseDiam = 2.f * R / sqrt(float(count));
    } else {
        float2 aperture = float2(uniform01(key), uniform01(key + 1u)) - .5f;
        pos = ray_origin(lamp.origin.xyz + aperture.x * lamp.x.xyz + aperture.y * lamp.y.xyz, lamp.z.xyz);
        float height = 1.f - lamp.cone.y, solid = 2.f * pi * height;
        d = cone_direction(lamp.z.xyz, height, u);
        float radius = sqrt(max(0.f, 1.f - sq(lamp.cone.y))) / lamp.cone.y;
        float2 extent = select(float2(radius), min(float2(radius), lamp.cone.zw), lamp.cone.zw > 0.f);
        if (4.f * extent.x * extent.y < solid) {
            // Sample the barn-door rectangle rather than throwing away the
            // sides of a wide cone. dOmega = cos(theta)^3 dx dy.
            float2 xy = (2.f * u - 1.f) * extent;
            d = normalize(lamp.z.xyz + normalize(lamp.x.xyz) * xy.x + normalize(lamp.y.xyz) * xy.y);
            float cosine = dot(d, lamp.z.xyz);
            solid = 4.f * extent.x * extent.y * cosine * sq(cosine);
        }
        spreadAngle = sqrt(solid / float(count));
        flux = emitted(lamp, pos, d, bank, spreadAngle) * (lamp.nx.w * dot(lamp.z.xyz, d) * solid / float(count));
    }
    return PhotonEmission{id, pos, d, flux, baseDiam, spreadAngle};
}

void trace_photon(World scene, constant Camera &cam, constant TraceExtra &extra, constant PhotonLaunch &launch,
                  device atomic_uint *energy, device atomic_uint *worldHash,
                  texture2d<half, access::read> geo, PhotonEmission emission,
                  uint lane, thread PhotonSpectrum &spectrum) {
    device const Object *objects = scene.objects;
    device const Vertex *vertices = scene.coverage.vertices;
    device const uint *indices = scene.coverage.indices;
    device const MapBank &bank = *scene.coverage.bank;
    uint key = scene.coverage.key, source = launch.source, id = emission.id;
    float3 pos = emission.pos, d = emission.d, flux = emission.flux;
    float lambda = 0.f;
    float time = uniform01(key + 3u);
    float jitter = uniform01(key + 41u);
    MediumStack media = medium_empty();
    int inside = -1;
    bool through = false;
    Query test;
    test.assume_geometry_type(geometry_type::triangle);
    [[unroll(1)]] for (uint depth = 0; depth < 12u; ++depth) {
        scene.coverage.key = key + depth * 0x1323u;
        // Use shadow visibility (bit 1) so cast_shadow=false panel lights and
        // bounce cards/scrims (including reflection_set 0) do not block photons.
        auto hit = forward_visible_hit(test, ray(pos, d, 0.f, INFINITY), scene, 2u, time);
        if (hit.type == intersection_type::none) return;
        device const Object &o = objects[hit.instance_id];
        if (o.finish.w > 0.f) return;
        if (inside >= 0) {
            device const Object &medium = objects[inside];
            float3 ss = (medium.scatter.x == medium.scatter.y && medium.scatter.y == medium.scatter.z)
                ? float3(scatter_rate(medium)) : medium.scatter.rgb;
            flux *= exp(-(medium.medium.rgb + ss) * hit.distance);
        } else {
            flux *= transmittance(cam, pos, d, hit.distance,
                                  uint2(key, hash32((id >> 5) + source * 0xac31u)) + depth * 541u);
        }
        device const Vertex *mesh = vertices + o.span.x;
        device const uint *tri = indices + o.span.z + 3u * hit.primitive_id;
        pos = triangle_hit_pos(o, mesh, tri, hit.triangle_barycentric_coord, time);
        float diameter = emission.baseDiam + hit.distance * emission.spreadAngle;
        Surface s = filtered_surface(o, mesh, tri, bank, hit.triangle_barycentric_coord,
                                     -d, time, diameter, cone_footprint(d, diameter), false);
        float3 n = s.frame.n;
        uchar hitPrio = obj_dielectric_priority(bank, o);
        if (obj_is_dielectric(o, hitPrio) && o.lamp.w > 0.f) {
            float choice = uniform01(key + depth * 0x27d4eb2du + 31u);
            if (o.finish.w == 0.f && o.media.w > 0.f) {
                float ci = saturate(dot(n, -d));
                DielectricBoundary boundary = dielectric_boundary(ci, 1.f / o.medium.w);
                float R = boundary.reflectance * saturate(o.surface.z), ct = max(boundary.cos_t, .1f);
                float3 T = exp(-o.medium.rgb * (o.media.w / ct));
                float3 denom = max(float3(1.f) - (R * R) * (T * T), float3(1e-6f));
                float omR = 1.f - R;
                float3 rSlab = R + (omR * omR * R) * (T * T) / denom;
                float3 tSlab = (omR * omR) * T / denom;
                if (inside < 0) flux *= o.lamp.w;
                float rr = peak(rSlab), tt = peak(tSlab), sum = rr + tt;
                if (sum <= 1e-12f) return;
                if (rr > 0.f && (tt <= 0.f || choice * sum < rr)) {
                    flux *= (rSlab / rr) * sum;
                    d = reflect(d, valid_reflection(s.geometric, -d, n));
                    pos = ray_origin_err(pos, s.geometric, s.err);
                    through = true;
                } else {
                    flux *= (tSlab / tt) * sum;
                    pos = ray_origin_err(pos, -s.geometric, s.err);
                    if (!has_transparent_shadows(o)) through = true;
                }
                continue;
            }
            int hitId = int(hit.instance_id);
            if (!s.entering && o.finish.w == -4.f) {
                // Pane3D emits each face as a separate instance; pop the entered pane face.
                for (int k = media.n - 1; k >= 0; --k)
                    if (objects[media.id[k]].finish.w == -4.f) { hitId = media.id[k]; break; }
            }
            if (medium_false_boundary(media, hitId, hitPrio, s.entering)) {
                if (s.entering) medium_push(media, hitId, hitPrio);
                else medium_remove(media, hitId);
                inside = medium_top(media);
                pos = ray_origin_err(pos, -s.geometric, s.err);
                continue;
            }
            if (lambda == 0.f && o.optic.z > 0.f) {
                if (lane == 0u) spectrum = photon_spectrum(id, source, key);
                lambda = spectrum.lambda[lane];
                // Split the emitted RGB power in the normalized Rec.709 basis.
                // Beer attenuation commutes with this diagonal split: for fixed
                // length L, sum_i(w_i * E * exp(-sigma L)) = E * exp(-sigma L).
                flux *= float3(spectrum.red[lane], spectrum.green[lane], spectrum.blue[lane]);
            }
            float ior = obj_ior(o, true, lambda);
            float eta = medium_eta(objects, media, inside, hitId, hitPrio, ior, s.entering, true, lambda);
            float ci = saturate(dot(n, -d));
            DielectricBoundary boundary = dielectric_boundary(ci, eta);
            bool isCover = o.finish.w == -4.f || o.finish.w == -6.f;
            float3 rho = boundary.cos_t > 0.f
                ? shell_reflectance(o, s.entering ? ci : boundary.cos_t, boundary.reflectance)
                : float3(1.f);
            float fr = boundary.cos_t == 0.f ? 1.f : saturate((rho.x + rho.y + rho.z) * (1.f / 3.f));
            if (boundary.cos_t == 0.f || (fr > 0.f && choice < fr)) {
                // Stochastic Fresnel reflection (and TIR): keep MediumStack unchanged.
                if (boundary.cos_t > 0.f) flux *= rho / max(fr, 1e-6f);
                if (s.entering && !isCover) flux *= o.lamp.w;
                d = reflect(d, valid_reflection(s.geometric, -d, n));
                pos = ray_origin_err(pos, s.geometric, s.err);
                if (!isCover) through = true;
            } else {
                flux *= (1.f - rho) / max(1.f - fr, 1e-6f);
                if (s.entering) flux *= o.lamp.w;
                d = normalize(eta * d + (eta * ci - boundary.cos_t) * n);
                pos = ray_origin_err(pos, -s.geometric, s.err);
                if (s.entering) medium_push(media, hitId, hitPrio);
                else medium_remove(media, hitId);
                inside = medium_top(media);
                // visibility() already transmits panes (-4), optical shells (-6),
                // and transparent_shadows dielectrics along straight shadow rays.
                if (!isCover && !has_transparent_shadows(o)) through = true;
            }
            continue;
        }
        if (!through) return;
        // World-space cache serves submerged (inside >= 0), post-refraction,
        // reflected, and secondary diffuse hits (never queried on unrefracted
        // primary hits, so it never double-counts the screen-space splat below).
        if (launch.cell > 0.f && dot(s.geometric, -d) > 0.f)
            deposit_world(worldHash, pos, s.geometric, flux, launch.cell, jitter);
        if (inside >= 0) return;
        Lens lens = lens_at(cam, time);
        float3 delta = pos - lens.eye;
        float z = dot(delta, lens.fwd);
        if (z <= 0.f) return;
        uint2 size = uint2(geo.get_width(), geo.get_height());
        float pitch = 2.f * lens.slope * z / size.y;
        if (!(pitch > 0.f)) return;
        float2 q = (.5f - lens.shift) * float2(size) + float2(dot(delta, lens.right), -dot(delta, lens.up)) / pitch;
        if (!all(q >= 0.f && q < float2(size))) return;
        uint2 p = uint2(q);
        float4 guide = float4(geo.read(p));
        float3 view = -normalize(delta);
        float nvg = dot(s.geometric, view), nv = dot(n, view), nl = dot(n, -d);
        if (nvg <= 0.f || nv <= 0.f || nl <= 0.f || dot(guide.xyz, s.geometric) < .7f ||
            abs(guide.w - z) > max(.002f * z, 3.f * pitch / max(.05f, nvg))) return;
        // f includes the incident cosine. Photon flux already includes that
        // projection. True pixel area on a tilted receiver uses geometric nvg.
        Response f = evaluate(finish(s, o, view, bank), view, -d);
        float area = sq(pitch) * dot(-view, lens.fwd) / nvg;
        if (!(area > 0.f)) return;
        float3 result = (f.diffuse + f.gloss) * flux * (cam.quality.w / (max(.002f, nl) * area));
        // Only the screen splat bypasses camera transport. World-space
        // deposits above receive eye extinction when the path gathers them.
        result *= air_transmittance_bounded(cam, extra, lens.eye, -view, length(delta), uint2(key, id));
        uint pixel = p.y * size.x + p.x;
        device atomic_uint *out = energy + 3u * pixel;
        deposit(out, result.x, jitter);
        deposit(out + 1u, result.y, jitter);
        deposit(out + 2u, result.z, jitter);
        if (launch.dispersive && lambda > 0.f)
            atomic_fetch_add_explicit(energy + 3u * size.x * size.y + pixel, 1u, memory_order_relaxed);
        return;
    }
}

kernel void photons(Tree tree [[buffer(0)]], device const Vertex *vertices [[buffer(1)]],
                    device const uint *indices [[buffer(2)]], device const Object *objects [[buffer(3)]],
                    constant Camera &cam [[buffer(4)]], device const MapBank &bank [[buffer(6)]],
                    constant PhotonLaunch &launch [[buffer(8)]], device atomic_uint *energy [[buffer(10)]],
                    device atomic_uint *worldHash [[buffer(11)]],
                    constant TraceExtra &extra [[buffer(13)]],
                    texture2d<half, access::read> geo [[texture(1)]], uint tid [[thread_position_in_grid]]) {
    uint id = launch.offset + tid;
    uint count = launch.count;
    if (id >= count) return;
    uint source = launch.source;
    device const Object &lamp = objects[source];
    uint key = hash32(id + source * 0x9e3779b9u);
    World scene = {tree, objects, {vertices, indices, &bank, key}};
    PhotonEmission emission = emit_photon(lamp, bank, launch, id, key);
    if (peak(emission.flux) <= 0.f) return;
    // Replay the same emission only if it reached a dispersive interface.
    // A miss, absorption or reflection on the first lane must not drop its siblings.
    PhotonSpectrum spectrum = {};
    [[unroll(1)]] for (uint lane = 0u; lane < 4u; ++lane) {
        trace_photon(scene, cam, extra, launch, energy, worldHash, geo, emission, lane, spectrum);
        if (spectrum.lambda.x == 0.f) break;
    }
}

// Exchange chroma between sparse spectral estimates only. Each pair contributes
// opposite RGB deltas and zero change in Rec.709 luminance at either pixel.
// The sum of outgoing weights is bounded by one, so no channel goes negative.
float4 photon_chroma(texture2d<half, access::read> focus, texture2d<half, access::read> geo,
                     int2 size, uint2 p, bool vertical) {
    float4 a = float4(focus.read(p));
    // Fade out at two arrivals per pixel (about 40 across the density
    // footprint). Dense prismatic fringes keep their full colour resolution.
    if (!(a.w > 0.f && a.w < 2.f)) return a;
    float4 center = float4(geo.read(p));
    float ya = lum(a.rgb);
    float3 delta = 0.f;
    // The dilated Gaussian reaches 12 px; eight taps sum to < 0.921.
    for (int i = -4; i <= 4; ++i) {
        if (i == 0) continue;
        int2 coord = int2(p) + (vertical ? int2(0, 3 * i) : int2(3 * i, 0));
        if (any(coord < 0) || any(coord >= size)) continue;
        uint2 q = uint2(coord);
        float4 b = float4(focus.read(q));
        if (!(b.w > 0.f && b.w < 2.f)) continue;
        float4 g = float4(geo.read(q));
        float edge = abs(g.w - center.w) / max(.0001f, .009f * min(g.w, center.w))
                   + 8.f * sq(length(g.xyz - center.xyz));
        float w = .18f * exp2(-.10f * i * i - edge) * (1.f - smoothstep(.1f, 2.f, max(a.w, b.w)));
        float yb = lum(b.rgb);
        delta += w * (ya * b.rgb - yb * a.rgb) / max(1e-8f, max(ya, yb));
    }
    return float4(a.rgb + delta, a.w);
}

// Narrow normalized screen-space kernel guided by geometric normal and depth.
// Keep a local spectral sample density in alpha through the intermediate passes.
float4 photon_density(device const uint *energy, texture2d<half, access::read> geo,
                      texture2d<half, access::read> focus, int2 size, uint2 p, bool vertical, bool spectral) {
    float4 center = float4(geo.read(p));
    float cw = min(center.w, 65000.f);
    float3 sum = 0.f;
    float norm = 0.f, density = 0.f;
    for (int i = -5; i <= 5; ++i) {
        int2 coord = int2(p) + (vertical ? int2(0, i) : int2(i, 0));
        if (any(coord < 0) || any(coord >= size)) continue;
        uint2 q = uint2(coord);
        float4 g = float4(geo.read(q));
        float gw = min(g.w, 65000.f);
        float w = exp2(-.209f * i * i - min(30.f, abs(gw - cw) / max(.0001f, .009f * cw)
                                            + 8.f * sq(length(g.xyz - center.xyz))));
        if (!vertical) {
            uint pixel = q.y * uint(size.x) + q.x;
            uint j = 3u * pixel;
            sum += w * float3(energy[j], energy[j + 1u], energy[j + 2u]) * (1.f / 65536.f);
            if (spectral) density += w * float(energy[3u * uint(size.x) * uint(size.y) + pixel]);
        } else {
            float4 h = float4(focus.read(q));
            sum += w * h.rgb;
            density += w * h.w;
        }
        norm += w;
    }
    return float4(sum, density) / max(norm, 1e-8f);
}

kernel void gather_photons(device const uint *energy [[buffer(10)]],
                           texture2d<half, access::read> geo [[texture(1)]],
                           texture2d<half, access::read> src [[texture(0)]],
                           texture2d<half, access::read> focus [[texture(2)]],
                           texture2d<half, access::write> dst [[texture(3)]],
                           constant uint2 &gather [[buffer(8)]], uint2 p [[thread_position_in_grid]]) {
    int2 size = int2(geo.get_width(), geo.get_height());
    if (any(int2(p) >= size)) return;
    uint pass = gather.x, passes = gather.y;
    bool vertical = (pass & 1u) != 0u;
    float4 c = pass < 2u ? photon_density(energy, geo, focus, size, p, vertical, passes > 2u)
                         : photon_chroma(focus, geo, size, p, vertical);
    if (pass + 1u == passes) c = float4(src.read(p)) + float4(c.rgb, 0.f);
    dst.write(half4(min(c, 65000.f)), p);
}
