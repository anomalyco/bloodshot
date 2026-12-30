// Display-linear illustration on a real surface. Recover the radiance at
// the base look, then let the lens sample it at the same depth as the
// lit image. The imprint affects camera rays only; it never lights the set.
float3 print_radiance(float3 rgb) {
    float3 code=pow(saturate(rgb),float3(1/2.2f));
    float3 aim=code.r*float3(.84247906f,.04232824f,.04237565f)
              +code.g*float3(.07843360f,.87846864f,.07843360f)
              +code.b*float3(.07922375f,.07916613f,.87914297f);
    float3 lo=0,hi=1;
    for (int i=0;i<12;i++) {
        float3 x=(lo+hi)*.5f;
        float3 v=x*x,w=v*v;
        float3 y=15.5f*w*v-40.14f*w*x+31.96f*w-6.868f*v*x+.4298f*v+.1191f*x-.00232f;
        lo=select(lo,x,y<aim);
        hi=select(x,hi,y<aim);
    }
    float3 c=exp2(min(float3(3.86f),8.25f*(lo+hi)-12.47393f));
    return max(0.f,c.r*float3(1.196879f,-.05289685f,-.05297164f)
                 +c.g*float3(-.09802088f,1.151903f,-.09804345f)
                 +c.b*float3(-.09902974f,-.09896118f,1.151074f));
}
struct Surface {
    Frame frame, coatFrame;
    float3 base;
    float rough, coatRough;
    bool entering;
    float water, ao;
    float3 level;
    float metallic;
    float3 emission;
    float footprint;
    float3 geometric;
    float2 tissue, strand;
    MaskCoord mask;
    float coat;
    float weft;      // signed weft anisotropy (pure weft when weftShare == 0, else mixture partner)
    float coatWiden; // share of the coat's alpha^2 that comes from relief it has in common with the base
    float3 swatch;   // the cloth's even colour over the colour of the yarn that was hit
    float weftShare; // 1 - warp coverage in (0, 1) for deterministic two-lobe weave, else 0
    float weftRough; // weft yarn roughness when weftShare > 0
    float err;       // world-space normal rounding bound for wide triangles (0 for spheres/fibers)
};
// Keep a spawned ray origin past a wide triangle's float32 rounding bound (|v| >> |p|).
inline float3 ray_origin_err(float3 p, float3 n, float err) {
    float3 q = ray_origin(p, n);
    return (!has_wide_tri || dot(q - p, n) >= err) ? q : ray_origin(p + n * err, n);
}
// World-space normal error bound for barycentric reconstruction and plane-t on
// large triangles whose vertices sit far from the hit point (32 * 2^-24 = 2^-19).
// Matches tri_pos_err in src/linux/trace/surface.c; axis-aligned faces keep 0.
inline float tri_pos_err(float3x3 basis, float3 p0, float3 p1, float3 p2, float3 g) {
    float3 span = max(abs(p0), max(abs(p1), abs(p2)));
    float3 werr = abs(basis[0]) * span.x + abs(basis[1]) * span.y + abs(basis[2]) * span.z;
    return 0x1p-19f * dot(abs(g), werr);
}
// GGX slopes have variance alpha^2/2 per axis, so averaging away a slope
// variance s2 leaves alpha^2 + 2*s2 (Olano and Baker, LEAN mapping).
inline float widen_rough(float rough,float widen) { return sqrt(sqrt(min(1.f,sq(rough*rough)+widen))); }
inline float normal_variance(float nlen,float strength,float aa) {
    // The last term is the length lost to 16-bit rounding of a unit normal.
    return 2.f*aa*sq(strength)*max(0.f,(1.f-nlen)/max(nlen,.05f)-3e-5f);
}
inline float surface_coat(Surface s, device const Object &o) { return has_mat_ext ? s.coat : o.finish.x; }
// Keep the projection probe on exactly the same shutter geometry as the path.
struct Facet {
    Vertex a,b,c;
    float3 n, geometric;
    float consumed, radialLength;
};
Facet surface_facet(device const Object &o, device const Vertex *mesh, device const uint *ix,
                    float2 bc, float time) {
    Vertex a=mesh[ix[0]], b=mesh[ix[1]], c=mesh[ix[2]];
    float consumed=0;
#if DEFORMING
    // The BLAS and the material must see the same surface. The end pose
    // follows the first; UVs are material coordinates, shared by both.
    if (o.span.y & kBsTwoPoses) {
        device const Vertex *end=mesh+(o.span.y & kBsCountMask);
        Vertex d=end[ix[0]], e=end[ix[1]], g=end[ix[2]];
        if (has_thermal && o.closeX.w==4) {
            consumed=mix(a.uv.y,d.uv.y,time);
            a.uv.y=b.uv.y=c.uv.y=.5f;
        }
        a.p=mix(float3(a.p),float3(d.p),time); a.n=mix(float3(a.n),float3(d.n),time);
        b.p=mix(float3(b.p),float3(e.p),time); b.n=mix(float3(b.n),float3(e.n),time);
        c.p=mix(float3(c.p),float3(g.p),time); c.n=mix(float3(c.n),float3(g.n),time);
    }
#endif
    float3 l = float3(a.n)+(float3(b.n)-float3(a.n))*bc.x+(float3(c.n)-float3(a.n))*bc.y;
    float3 n = normalize(o.nx.xyz*l.x+o.ny.xyz*l.y+o.nz.xyz*l.z);
    float3x3 basis=object_basis(o,time);
#if MOVING
    if (has_instance_motion && o.closeOrigin.w>0) {
        float3x3 cof=float3x3(cross(basis[1],basis[2]),cross(basis[2],basis[0]),cross(basis[0],basis[1]));
        n=normalize(cof*l)*copysign(1.f,dot(basis[0],cof[0]));
    }
#endif
    float3 faceNormal=cross(basis*(float3(b.p)-float3(a.p)),basis*(float3(c.p)-float3(a.p)));
    float3 geometric=dot(faceNormal,faceNormal)>0 ? normalize(faceNormal) : n;
    return Facet{a,b,c,n,geometric,consumed,length(l)};
}
// Reconstruct a triangle hit from its barycentrics in the exact intersected
// shutter pose. At telephoto distances (cam_dist >> |pos|), r.origin + t*r.dir
// rounds to ulp(cam_dist) and overwhelms ray_origin()'s 256-ulp offset.
inline float3 triangle_hit_pos(device const Object &o, device const Vertex *mesh,
                               device const uint *ix, float2 bc, float time) {
    float3 p0=float3(mesh[ix[0]].p), p1=float3(mesh[ix[1]].p), p2=float3(mesh[ix[2]].p);
#if DEFORMING
    if (o.span.y & kBsTwoPoses) {
        device const Vertex *end=mesh+(o.span.y & kBsCountMask);
        p0=mix(p0,float3(end[ix[0]].p),time);
        p1=mix(p1,float3(end[ix[1]].p),time);
        p2=mix(p2,float3(end[ix[2]].p),time);
    }
#endif
    float3 lp=(1.f-bc.x-bc.y)*p0+bc.x*p1+bc.y*p2;
    float3 org=o.origin.xyz;
#if MOVING
    if (has_instance_motion && o.closeOrigin.w>0) org=mix(org,o.closeOrigin.xyz,time);
#endif
    return object_basis(o,time)*lp+org;
}
// MetalRT's fixed-function intersector can report a small positive distance for
// a triangle at or behind the ray origin when the ray's dominant axis runs
// along a wide, high-aspect-ratio triangle (sheared-z cancellation, e.g. a
// 200 x 0.12 cyclorama strip). Verify the hit against the plane of the two
// shortest edges anchored at their shared vertex (mirrors tri_plane_t in
// src/linux/trace/packet4.h) without inflating the ray-origin offset.
inline bool tri_hit_behind(device const Object &o, device const Vertex *vertices,
                           device const uint *indices, uint prim,
                           float3 origin, float3 dir, float time) {
    if (!vertices || !indices) return false;
    device const Vertex *mesh = vertices + o.span.x;
    device const uint *ix = indices + o.span.z + 3u * prim;
    float3 p0 = float3(mesh[ix[0]].p), p1 = float3(mesh[ix[1]].p), p2 = float3(mesh[ix[2]].p);
#if DEFORMING
    if (o.span.y & kBsTwoPoses) {
        device const Vertex *end = mesh + (o.span.y & kBsCountMask);
        p0 = mix(p0, float3(end[ix[0]].p), time);
        p1 = mix(p1, float3(end[ix[1]].p), time);
        p2 = mix(p2, float3(end[ix[2]].p), time);
    }
#endif
    float3x3 basis = object_basis(o, time);
    float3 e0 = basis * (p1 - p0), e1 = basis * (p2 - p1), e2 = basis * (p0 - p2);
    float l0 = dot(e0, e0), l1 = dot(e1, e1), l2 = dot(e2, e2);
    float3 ng, ap;
    if (l0 >= l1 && l0 >= l2) { ng = cross(e1, e2); ap = p2; }
    else if (l1 >= l2) { ng = cross(e2, e0); ap = p0; }
    else { ng = cross(e0, e1); ap = p1; }
    float3 org = o.origin.xyz;
#if MOVING
    if (has_instance_motion && o.closeOrigin.w > 0) org = mix(org, o.closeOrigin.xyz, time);
#endif
    float3 rel = basis * ap + (org - origin);
    float dn = dot(dir, ng), num = dot(rel, ng);
    if (!(abs(dn) >= 1e-30f && abs(dn) < 1e30f && abs(num) < 1e30f)) return false;
    return num == 0.f || (num < 0.f) != (dn < 0.f);
}
inline float next_ray_t(float t) {
    return t < 0x1p-126f ? 0x1p-126f : as_type<float>(as_type<uint>(t) + 1u);
}
inline bool may_be_behind(Coverage cov, float dist) {
    return has_wide_tri && (!(cov.behindBound > 0.f) || dist <= cov.behindBound);
}
template <typename T, typename Q, typename H>
inline H skip_behind_visible_hit(Q q, ray r, RayScene<T> s, uint mask, float time, H h) {
    [[unroll(1)]] for (uint k = 0u; k < 8u && h.type == intersection_type::triangle; ++k) {
        if (!may_be_behind(s.coverage, h.distance)) break;
        if (!tri_hit_behind(s.objects[h.instance_id], s.coverage.vertices,
                            s.coverage.indices, h.primitive_id,
                            r.origin, r.direction, time)) break;
        if (!(h.distance < r.max_distance)) { h.type = intersection_type::none; break; }
        r.min_distance = next_ray_t(h.distance);
        if (r.min_distance > r.max_distance) { h.type = intersection_type::none; break; }
        h = visible_hit(q, r, s, mask, time);
    }
    return h;
}
template <typename T, typename Q>
inline auto forward_visible_hit(Q q, ray r, RayScene<T> s, uint mask, float time) {
    auto h = visible_hit(q, r, s, mask, time);
    if (h.type == intersection_type::triangle && may_be_behind(s.coverage, h.distance))
        return skip_behind_visible_hit(q, r, s, mask, time, h);
    return h;
}
// When an any-hit query returns a triangle behind the ray origin, re-query
// closest-hit from the original min_distance so a real occluder closer than
// the spurious hardware distance is never skipped.
template <typename T, typename Q, typename H>
inline bool confirm_any_hit_slow(Q q, ray r, RayScene<T> s, uint mask, float time, H h) {
    if (!tri_hit_behind(s.objects[h.instance_id], s.coverage.vertices,
                        s.coverage.indices, h.primitive_id,
                        r.origin, r.direction, time)) return true;
    q.accept_any_intersection(false);
    return forward_visible_hit(q, r, s, mask, time).type != intersection_type::none;
}
template <typename T, typename Q, typename H>
inline bool confirm_any_hit(Q q, ray r, RayScene<T> s, uint mask, float time, H h) {
    if (h.type == intersection_type::none) return false;
    if (h.type != intersection_type::triangle || !may_be_behind(s.coverage, h.distance)) return true;
    return confirm_any_hit_slow(q, r, s, mask, time, h);
}
inline PathHit skip_behind_first_hit(World world, device const Object *objects, TieTable order,
                                                        ray r, uint mask, float time, PathHit h) {
    [[unroll(1)]] for (uint k = 0u; k < 8u && h.instance_id != ~0u; ++k) {
        if (!may_be_behind(world.coverage, h.distance)) break;
#if SPECIALIZE
        if (has_spheres && sphere_is_hit(world.spheres, h.instance_id)) break;
#endif
        if (!tri_hit_behind(objects[h.instance_id], world.coverage.vertices,
                            world.coverage.indices, h.primitive_id,
                            r.origin, r.direction, time)) break;
        if (!(h.distance < r.max_distance)) return PathHit{~0u, 0, 0, float2(0)};
        r.min_distance = next_ray_t(h.distance);
        if (r.min_distance > r.max_distance) return PathHit{~0u, 0, 0, float2(0)};
        h = first_hit(world, objects, order, r, mask, time);
    }
    return h;
}
inline PathHit forward_first_hit(World world, device const Object *objects, TieTable order,
                                 ray r, uint mask, float time) {
    PathHit h = first_hit(world, objects, order, r, mask, time);
    if (h.instance_id != ~0u && may_be_behind(world.coverage, h.distance))
        return skip_behind_first_hit(world, objects, order, r, mask, time, h);
    return h;
}
#if DEFORMING
// A comb ring has three transported radial normals and a seam duplicate.
// Recover the knot tangent from two spokes, independent of which face
// was hit. Interpolate those tangents rather than the triangle's UV slope.
float3 comb_axis(device const Vertex *mesh,uint index,uint count,float time) {
    uint k=index&~3u;
    if (k+1>=count) return 0;
    float3 a=mix(float3(mesh[k].n),float3(mesh[k+count].n),time);
    float3 b=mix(float3(mesh[k+1].n),float3(mesh[k+count+1].n),time);
    return cross(a,b);
}
#endif
// `yarn` is retained for caller compatibility; woven hits at intermediate filtered coverage
// evaluate both crossing yarn lobes deterministically instead of flipping a coin per ray.
Surface filtered_surface(device const Object &o, device const Vertex *mesh, device const uint *ix,
                         device const MapBank &bank, float2 bc, float3 view, float time, float pitch, Footprint foot,
                         bool allowPom, float yarn=-1.f) {
    (void)yarn;
    Facet hit=surface_facet(o,mesh,ix,bc,time);
    Vertex a=hit.a, b=hit.b, c=hit.c;
    float consumed=hit.consumed;
    float3 n=hit.n, geometric=hit.geometric;
    float3x3 basis=object_basis(o,time);
    if (dot(geometric,view)<0) geometric=-geometric;
    bool front = dot(n,view)>=0;
    if (!front) n = -n;
    // A smooth vertex normal can turn away from a real sliver of the
    // skyline. Fade to the intersected facet and attenuate residual tilt.
    float smoothNormal=1;
    bool survey=has_regolith && o.finish.w==-2 && o.cone.y>0;
    if (survey) {
        smoothNormal=smoothstep(.027f,.14f,dot(geometric,view));
        n=normalize(mix(geometric,n,smoothNormal));
    }
    float2 uv = a.uv+(b.uv-a.uv)*bc.x+(c.uv-a.uv)*bc.y;
    float3 base = o.base.rgb;
    // The immutable source follows both vertex poses, indexed by the
    // same local corners. p carries linear RGB, n is a texture point,
    // never a normal or a position for visibility or reprojection.
    bool inst=o.finish.w==0;
    device const MatExt *ext = (has_mat_ext && inst) ? mat_ext_lookup(bank, o.label.x) : nullptr;
    uint extBits = (has_mat_ext && ext) ? ext->present_bits : 0u;
    bool painted=has_maps && (o.span.y&kBsPaint)!=0;
    float3 source=0;
    float2 paintDelta=0;
    float grainPitch=pitch;
    if (painted) {
        uint offset=(o.span.y&kBsCountMask)*((o.span.y&kBsTwoPoses)!=0u ? 2u : 1u);
        device const Vertex *paint=mesh+offset;
        Vertex u=paint[ix[0]], v=paint[ix[1]], w=paint[ix[2]];
        base*=float3(u.p)+(float3(v.p)-float3(u.p))*bc.x+(float3(w.p)-float3(u.p))*bc.y;
        float2 du0=float2(u.uv.x,paint_metallic_delta(u.uv.y));
        float2 dv0=float2(v.uv.x,paint_metallic_delta(v.uv.y));
        float2 dw0=float2(w.uv.x,paint_metallic_delta(w.uv.y));
        paintDelta=du0+(dv0-du0)*bc.x+(dw0-du0)*bc.y;
        if (has_procedural && (o.finish.y>0 || o.detail.w>0 || (has_mat_ext && (extBits & kExtWear)))) {
            float3 du=float3(v.n)-float3(u.n), dv=float3(w.n)-float3(u.n);
            source=float3(u.n)+du*bc.x+dv*bc.y;
            float3 ab=basis*(float3(b.p)-float3(a.p)), ac=basis*(float3(c.p)-float3(a.p));
            float3 x=cross(ac,view), y=cross(view,ab);
            float determinant=dot(ab,x);
            if (abs(determinant)>1e-24f) {
                float3 dx=du*dot(x,foot.dx)+dv*dot(y,foot.dx);
                float3 dy=du*dot(x,foot.dy)+dv*dot(y,foot.dy);
                grainPitch=sqrt(max(dot(dx,dx),dot(dy,dy)))/abs(determinant);
            }
        }
    }
    float rough = o.base.w;
    float coatRough = o.optic.y;
    float2 tissue=float2(1,0);
    if (o.finish.w == -1 && !o.maps.x) base *= uv.x;
    float metallic=o.emit.w;
    float3 emission=o.emit.rgb;
    float ao=1.f;
    float effCoat=o.finish.x;
    float effNormStr=o.detail.y;
    float effCoatNormStr=inst ? o.surface.w : 1.f;
    float effWear=o.detail.w;
    float effWeather=o.z.w;
    MapUV tex={}, coatTex={};
    MaskCoord mc={};
    bool inset=survey && o.lamp.y>0;
    bool hasAux=inst && (o.aux_maps.x>0 || o.aux_maps.y>0);
    bool hasExt=has_mat_ext && ext && (extBits!=0u || ext->weave_warp!=0u);
    float aa=has_mat_ext && ext ? ext->specular_aa : 0.f, weft=0.f, weftShare=0.f, weftRough=rough;
    float coatWiden=0.f;
    float3 swatch=1.f;
    bool useTri=has_mat_ext && ext && (ext->weather_flags & kWeatherTriplanar)!=0u;
    float triScale=useTri ? ext->triplanar_scale : 0.f;
    float3 triP=0.f;
    if (has_maps && (any(o.maps.xyz>0) || o.y.w>0 || any(o.pbr.xyz>0) || o.scatter.w>0 || inset || hasAux || hasExt)) {
        if (useTri) {
            float3 lp=float3(a.p)+(float3(b.p)-float3(a.p))*bc.x+(float3(c.p)-float3(a.p))*bc.y;
            float3 org=o.origin.xyz;
#if MOVING
            if (has_instance_motion && o.closeOrigin.w>0) org=mix(org,o.closeOrigin.xyz,time);
#endif
            triP=org+basis*lp;
        }
        tex=map_uv(a,b,c,basis,uv,o.maps.w,-view,foot);
        coatTex=tex;
        if (hasExt) {
            float3 lp=float3(a.p)+(float3(b.p)-float3(a.p))*bc.x+(float3(c.p)-float3(a.p))*bc.y;
            float3 ln=float3(a.n)+(float3(b.n)-float3(a.n))*bc.x+(float3(c.n)-float3(a.n))*bc.y;
            float ln2=dot(ln,ln);
            ln=ln2>1e-20f ? ln*rsqrt(ln2) : float3(0.f,0.f,1.f);
            float invScale=1.f/max(max(length(basis[0]),length(basis[1])),max(length(basis[2]),1e-6f));
            mc=MaskCoord{tex,lp,ln,pitch*invScale,o.maps.w};
            if (extBits & kExtClearcoat) effCoat=saturate(mask_apply1(bank,ext->clearcoat,effCoat,mc));
        }
        float effHeight=o.aux_maps.w;
        if (hasExt && (extBits & kExtHeightScale)) effHeight=max(0.f,mask_apply1(bank,ext->height_scale,effHeight,mc));
        if (has_pom && allowPom && !useTri && inst && o.aux_maps.z>0 && effHeight>0 && !(has_fiber && o.cone.w==6)) {
            Frame pf=tangent_frame(basis,n,a,b,c);
            tex=pom_uv(bank,o.aux_maps.z,effHeight,tex,basis*(float3(b.p)-float3(a.p)),
                       basis*(float3(c.p)-float3(a.p)),b.uv-a.uv,c.uv-a.uv,o.maps.w,pf.t,pf.b,pf.n,view);
            // Thin glaze (clearcoat <= 0.3) follows substrate POM; thick lacquer stays flush.
            if (effCoat<=.3f) coatTex=tex;
            if (hasExt) mc.tex=tex;
        }
        if (has_mat_ext && ext && ext->weave_warp!=0u) {
            // Blend both crossing yarn lobes deterministically at intermediate filtered coverage
            // (sampled with exact MIS in scatter/evaluate) to remove subpixel per-ray speckle while
            // keeping pure warp/weft hits single-lobe. Runs first so maps and relief hit both.
            float4 finish=unpack_unorm4x8_to_float(ext->weft_finish);
            float cover=saturate(mask_sample1(bank,ext->weave_warp,mc));
            if (cover<=1e-5f) {
                base*=finish.rgb; rough=finish.a; weft=-max(ext->weft_anisotropy,1e-6f);
            } else if (cover<1.f-1e-5f) {
                base*=mix(finish.rgb,float3(1.f),cover);
                weft=-max(ext->weft_anisotropy,1e-6f);
                weftShare=1.f-cover;
                weftRough=finish.a;
            }
            swatch=1.f;
        }
        if (o.maps.x>0) base*=useTri ? triplanar_map(bank,o.maps.x,triP,n,triScale,pitch,true)
                                     : image_map(bank,o.maps.x,tex,true);
        if (o.maps.z>0) {
            float3 finishMap=useTri ? triplanar_map(bank,o.maps.z,triP,n,triScale,pitch,false)
                                    : image_map(bank,o.maps.z,tex,false);
            rough*=finishMap.r;
            if (has_mat_ext && weftShare>0.f) weftRough*=finishMap.r;
            tissue=finishMap.gb;
        }
        if (hasExt && (extBits & kExtSubsurface)) {
            // Explicit subsurface mask overrides the legacy roughness_map.g/.b piggyback.
            tissue=float2(saturate(mask_sample1(bank,ext->subsurface,mc)),0.f);
        }
        float ormAo=0.f;
        if (o.pbr.x>0) {
            float3 orm=useTri ? triplanar_map(bank,o.pbr.x,triP,n,triScale,pitch,false)
                              : image_map(bank,o.pbr.x,tex,false);
            ormAo=orm.r;
            rough*=orm.g;
            if (has_mat_ext && weftShare>0.f) weftRough*=orm.g;
            metallic*=orm.b;
        }
        if (o.pbr.y>0) emission*=useTri ? triplanar_map(bank,o.pbr.y,triP,n,triScale,pitch,true)
                                        : image_map(bank,o.pbr.y,tex,true);
        if (o.pbr.z>0) metallic*=(useTri ? triplanar_map(bank,o.pbr.z,triP,n,triScale,pitch,false)
                                         : image_map(bank,o.pbr.z,tex,false)).r;
        if (inst && o.aux_maps.x>0) coatRough*=(useTri ? triplanar_map(bank,o.aux_maps.x,triP,n,triScale,pitch,false)
                                                       : image_map(bank,o.aux_maps.x,coatTex,false)).r;
        if (inst && o.aux_maps.y>0) {
            float aoStr=saturate(o.spec_tint.w);
            if (hasExt && (extBits & kExtAoStrength)) aoStr=saturate(mask_apply1(bank,ext->ao_strength,aoStr,mc));
            float aoTex=o.aux_maps.y==o.pbr.x ? ormAo
                        : (useTri ? triplanar_map(bank,o.aux_maps.y,triP,n,triScale,pitch,false)
                                  : image_map(bank,o.aux_maps.y,tex,false)).r;
            ao=mix(1.f,saturate(aoTex),aoStr);
        }
        if (hasExt) {
            if (extBits & kExtNormStr) effNormStr=max(0.f,mask_apply1(bank,ext->normal_strength,effNormStr,mc));
            if (extBits & kExtCoatNormStr) {
                MaskCoord cmc=mc; cmc.tex=coatTex;
                effCoatNormStr=max(0.f,mask_apply1(bank,ext->coat_normal_strength,effCoatNormStr,cmc));
            }
            if (extBits & kExtWear) effWear=saturate(mask_apply1(bank,ext->wear,effWear,mc));
            if (extBits & kExtWeathering) effWeather=saturate(mask_apply1(bank,ext->weathering,effWeather,mc));
        }
    }
    if (painted && (paintDelta.x!=0.f || paintDelta.y!=0.f)) {
        rough=saturate(rough+paintDelta.x);
        if (has_mat_ext && weftShare>0.f) weftRough=saturate(weftRough+paintDelta.x);
        metallic=saturate(metallic+paintDelta.y);
    }
    if (has_thermal && o.closeX.w==4 && (o.span.y&kBsTwoPoses)) {
        float dry=smoothstep(.014f,.326f,consumed);
        float charred=smoothstep(.221f,.57f,consumed);
        base*=mix(float3(1),float3(1.49f,.532f,.169f),dry);
        base=mix(base,float3(.012f,.007f,.004f),charred);
        rough=mix(rough,.945f,dry);
        if (has_mat_ext && weftShare>0.f) weftRough=mix(weftRough,.945f,dry);
        // Just the thin bright edge of a crumbling leaf.
        emission+=float3(1.79f,.217f,.012f)*smoothstep(.47f,.62f,consumed)
                     *(1-smoothstep(.63f,.967f,consumed));
    }
    Frame f = tangent_frame(basis,n,a,b,c);
    if (has_fiber && o.finish.w==0 && o.cone.w==6) {
        if (o.lamp.x==0 && (o.cone.z==3 || o.cone.z==4)) {
#if DEFORMING
            if (o.span.y&kBsTwoPoses) {
                uint count=o.span.y&kBsCountMask;
                float3 first=comb_axis(mesh,ix[0],count,time);
                float3 other=comb_axis(mesh,a.uv.y==b.uv.y ? ix[2] : ix[1],count,time);
                float3 axis=basis*mix(first,other,a.uv.y==b.uv.y ? bc.y : bc.x);
                float3 around=cross(axis,n);
                if (dot(around,around)>1.e-20f) {
                    f.t=normalize(around);
                    f.b=cross(n,f.t);
                }
            }
#endif
            float density=1.f+.12f*(1-saturate(uv.y));
            if (any(o.cone.xy>0)) {
                // Hash the swatch, never an interpolated float or a world
                // position. The two effects use independent variates.
                uint key=uint(a.uv.x*4096.f);
                density*=exp((2*uniform01(key)-1)*o.cone.x);
                rough*=1+o.cone.y*(2*uniform01(key^0x9e3779b9u)-1);
            }
            // sigma_a is proportional to log(reflectance)^2.
            base=powr(max(saturate(base),1.e-10f),float3(sqrt(density)));
        }
        bool entry=dot(hit.geometric,view)>=0;
        Vertex x=a,y=b;
        if (b.uv.y==c.uv.y) x=c;
        else if (a.uv.y==c.uv.y) y=c;
        float turn=length(float3(x.n)-float3(y.n));
        float3 edge=basis*(float3(x.p)-float3(y.p));
        float radius=length(edge)/max(.125f,turn),h=0;
        if (a.uv.y==b.uv.y && b.uv.y==c.uv.y) {
            // Degenerate UVs on sweep end caps. Use the outward tip axis.
            f.b=geometric*((entry==(a.uv.y>.5f)) ? 1.f : -1.f);
        } else if (turn>0 && x.uv.y==y.uv.y &&
                   (a.uv.x==b.uv.x || b.uv.x==c.uv.x || a.uv.x==c.uv.x)) {
            // Sweep and comb have a longitudinal edge at fixed U and a
            // radial arc at fixed V. U itself can be a narrow dye swatch.
            // Use the interpolated radius, not the unit shading normal.
            float3 radial=hit.n*(entry ? hit.radialLength : -hit.radialLength);
            h=fiber_impact(f.b,view,radial,edge,turn);
        } else {
            // A flat or sheared ribbon chart has no radial coordinate.
            // Follow +V at fixed U. The orthogonal to the transverse
            // chord does not give this direction on a skew chart.
            radius=ribbon_radius;
            float3 v=basis*((float3(c.p)-float3(a.p))*(b.uv.x-a.uv.x)
                          -(float3(b.p)-float3(a.p))*(c.uv.x-a.uv.x));
            v-=n*dot(v,n);
            if (dot(v,v)>1e-24f) {
                f.b=normalize(v)*copysign(1.f,dot(v,f.b));
                float3 t=cross(f.b,n);
                f.t=t*copysign(1.f,dot(t,f.t));
            }
        }
        return Surface{f,f,saturate(base),saturate(rough),saturate(coatRough),entry,0,1.f,n,0,emission,pitch,geometric,float2(0),
                       float2(clamp(h,-1.f,1.f),entry ? radius : -radius),{},0.f};
    }
    float3 delta = 0;
    float baseCoatRough = coatRough;
    if (has_maps && o.maps.y > 0) {
        float flipY = copysign(1.f,o.pbr.w);
        float nlen = 1.f;
        if (useTri) {
            delta = triplanar_normal_delta(bank,o.maps.y,triP,n,triScale,pitch,flipY,smoothNormal*effNormStr,nlen);
        } else {
            float3 normal = image_map(bank,o.maps.y,tex,false)*2-1;
            nlen = length(normal);
            normal.y*=flipY;
            delta = (f.t*normal.x+f.b*normal.y)*(smoothNormal*effNormStr)/max(.1f,normal.z);
        }
        // Toksvig variance-to-roughness from mipmapped (non-renormalized) tangent normals.
        // RG16 slope maps swizzle Z=1 (length >= 1), so they stay untouched.
        if (aa > 0.f) {
            if (useTri) nlen /= triplanar_kept(n);
            float widen = normal_variance(nlen,effNormStr,aa);
            rough = widen_rough(rough,widen);
            if (has_mat_ext && weftShare>0.f) weftRough = widen_rough(weftRough,widen);
            if (!(o.scatter.w > 0)) {
                coatRough = widen_rough(coatRough,widen);
                coatWiden = sq(sq(coatRough))-sq(sq(baseCoatRough));
            }
        } else if (nlen > .05f && nlen < .999f) {
            float s2 = (1.f - nlen) / nlen;
            float k = min(effNormStr, 1.5f);
            float var = s2*k*k;
            rough = sqrt(saturate(rough*rough + var));
            if (has_mat_ext && weftShare>0.f) weftRough = sqrt(saturate(weftRough*weftRough + var));
            if (!(o.scatter.w > 0)) coatRough = sqrt(saturate(coatRough*coatRough + var));
        }
    }
    Frame coatFrame = f;
    if (has_maps && o.scatter.w > 0) {
        float coatStr = effCoatNormStr;
        float flipY = copysign(1.f,o.pbr.w);
        float cnlen = 1.f;
        float3 cd;
        if (useTri) {
            cd = triplanar_normal_delta(bank,o.scatter.w,triP,n,triScale,pitch,flipY,smoothNormal*coatStr,cnlen);
        } else {
            float3 cn = image_map(bank,o.scatter.w,coatTex,false)*2-1;
            cnlen = length(cn);
            cn.y*=flipY;
            cd = (f.t*cn.x+f.b*cn.y)*(smoothNormal*coatStr)/max(.1f,cn.z);
        }
        if (aa > 0.f) coatRough = widen_rough(coatRough,normal_variance(useTri ? cnlen/triplanar_kept(n) : cnlen,coatStr,aa));
        else if (cnlen > .05f && cnlen < .999f) {
            float cs2 = (1.f - cnlen) / cnlen;
            float ck = min(coatStr, 1.5f);
            coatRough = sqrt(saturate(coatRough*coatRough + cs2*ck*ck));
        }
        float cs = dot(cd,view);
        if (cs < 0) cd *= min(1.f,.8f*dot(n,view)/(-cs));
        coatFrame = reframe(f, normalize(n+cd));
    }
    if (has_maps && inset) {
        // Both the texel and its two ray differentials change scale.
        // Crossfade through the apron: this is a residual against the
        // finer mesh, not a second layer of the parent normal.
        float2 size=o.lamp.xw;
        float2 uv=(tex.uv-o.cone.zw)/size;
        float2 border=min(uv,1-uv);
        float blend=smoothstep(0.f,.03f,min(border.x,border.y));
        if (blend>0) {
            MapUV fine={uv,tex.dx/size,tex.dy/size};
            float2 slope=2*image_map(bank,o.lamp.y,fine,false).xy-1;
            delta=mix(delta,smoothNormal*(f.t*slope.x+f.b*slope.y),blend);
        }
    }
    float weaveRoughPre=rough;
