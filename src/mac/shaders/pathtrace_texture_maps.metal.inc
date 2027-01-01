#ifdef AE_PREPASS
constant float pi = 3.14159265358979323846f;
struct Object {
    float4 x, y, z, origin, base, emit, medium, finish;
    float4 optic, detail, maps, pbr, coat, film, closeX, closeY, closeZ, closeOrigin, cone, lamp, media, scatter;
    float4 fuzz, surface, aux_maps, spec_tint;
    float4 nx, ny, nz;
    uint4 span, label;
};
static_assert(sizeof(Object) == 496, "Object ABI");
#endif

// Tier-2 argument buffer. Colour and data views are distinct mip chains:
// one PNG may be referenced by both a colour and a scalar material input.
struct MapBank {
    array<sampler,9> linear [[id(0)]];
    texture2d_array<half> energy [[id(9)]];
    array<texture2d<float>,4096> images [[id(10)]];
    device const uint *matExt [[id(4106)]];
    device const uint *mediums [[id(4107)]];
    array<texture3d<half>,64> volumes [[id(4108)]];
    device const uint *plumes [[id(4172)]];
    device const uint *plumeEmbers [[id(4173)]];
    array<texture3d<half>,128> plumeTex [[id(4174)]];
    array<texture1d<float>,16> plumeLut [[id(4302)]];
    device const uint *lightTree [[id(4318)]];
    array<device const half4 *,64> volumeBounds [[id(4319)]];
};

// Shared by the ray and volume lighting passes. Match IesProfile.to_map:
// theta from nadir (+z) in [0,pi] -> v, phi = atan2(y,x) -> u.
inline float point_ies_gain(device const Object &light,float3 outgoing,device const MapBank &bank) {
    float v=acos(clamp(dot(outgoing,light.z.xyz),-1.f,1.f))*(1.f/pi);
    float lx=dot(outgoing,light.x.xyz), ly=dot(outgoing,light.y.xyz);
    float u=0.f;
    if (lx*lx+ly*ly>1.e-12f) {
        float phi=atan2(ly,lx);
        u=phi*(.5f/pi)+(phi<0.f ? 1.f : 0.f);
    }
    uint reference=uint(light.lamp.y), slot=2*((reference&4095u)-1);
    return max(0.f,bank.images[slot].sample(bank.linear[reference>>12],float2(u,v),level(0.f)).r);
}

// Shared by the ray and volume lighting passes: Spot3D cone, barn doors, and
// optional pinhole gobo mask on the unit focal plane.
inline float spot_beam_gain(device const Object &lamp,float3 outgoing,
                            device const MapBank &bank,float angular=0.f) {
    float z=dot(lamp.z.xyz,outgoing);
    if (z<=lamp.cone.y) return 0.f;
    float beam=smoothstep(lamp.cone.y,lamp.cone.x,z);
    if (lamp.cone.z<=0.f && lamp.cone.w<=0.f && lamp.lamp.y<=0.f) return beam;
    float3 lx=normalize(lamp.x.xyz), ly=normalize(lamp.y.xyz);
    float invZ=1.f/z;
    float2 uv=float2(dot(lx,outgoing),dot(ly,outgoing))*invZ;
    if (lamp.cone.z>0.f) {
        float ex=min(.012f,lamp.cone.z*.1f);
        beam*=1.f-smoothstep(lamp.cone.z-ex,lamp.cone.z,abs(uv.x));
    }
    if (lamp.cone.w>0.f) {
        float ey=min(.012f,lamp.cone.w*.1f);
        beam*=1.f-smoothstep(lamp.cone.w-ey,lamp.cone.w,abs(uv.y));
    }
    if (beam<=0.f || lamp.lamp.y<=0.f) return beam;
    float radius=sqrt(1.f-lamp.cone.y*lamp.cone.y)/lamp.cone.y;
    float2 scale=float2(.5f,-.5f)/radius;
    float2 st=.5f+scale*uv;
    uint reference=uint(lamp.lamp.y), slot=2u*((reference&4095u)-1u);
#ifndef AE_PREPASS
    // Differentiate the pinhole projection, including its 1/z.
    // A photon supplies the solid angle of its launch stratum;
    // eye-side transport supplies the receiver's angular width.
    float3 dx=basis_x(outgoing), dy=cross(outgoing,dx);
    float3 u=lx-uv.x*lamp.z.xyz;
    float3 v=ly-uv.y*lamp.z.xyz;
    float2 rate=scale*(angular*invZ);
    float2 gx=rate*float2(dot(u,dx),dot(v,dx));
    float2 gy=rate*float2(dot(u,dy),dot(v,dy));
    return beam*bank.images[slot].sample(bank.linear[reference>>12],st,gradient2d(gx,gy)).r;
#else
    (void)angular;
    return beam*bank.images[slot].sample(bank.linear[reference>>12],st,level(0.f)).r;
#endif
}

#ifndef AE_PREPASS
struct Footprint { float3 dx,dy; };
struct MapUV { float2 uv,dx,dy; };

// Linear masks use this same address at the candidate intersection,
// before transport has a footprint for filtered shading.
float2 image_uv(float2 uv,float scale) {
    return clamp(uv*float2(scale,-scale)+float2(0,1),-1e30f,1e30f);
}

// Unnormalised camera rays are affine in raster XY. Holding aperture and
// shutter fixed, the two neighbouring rays differ by these world offsets
// at the hit plane. Components parallel to the ray cancel in the solve.
Footprint camera_footprint(Lens lens,float3 d,float pitch) {
    float width=pitch*dot(d,lens.fwd);
    return Footprint{width*lens.right,-width*lens.up};
}
Footprint cone_footprint(float3 d,float width) {
    float3 right=basis_x(d);
    return Footprint{right*width,cross(d,right)*width};
}
// Solve [AB AC D] * (db,dc,dt) = dP on the actual world-space
// triangle, not on its bump normal. The long axis grows at grazing
// incidence. UV repetition happens *after* taking the derivatives.
MapUV map_uv(Vertex a,Vertex b,Vertex c,float3x3 basis,float2 uv,
             float scale,float3 d,Footprint footprint) {
    float3 ab=basis*(float3(b.p)-float3(a.p)), ac=basis*(float3(c.p)-float3(a.p));
    float3 x=cross(ac,d), y=cross(d,ab);
    float determinant=dot(ab,x);
    float2 flipped=float2(1,-1)*scale;
    MapUV q={image_uv(uv,scale),float2(0),float2(0)};
    if (scale!=0.f && abs(determinant)>1e-24f && abs(determinant)<1e36f) {
        float2x2 texel=float2x2(b.uv-a.uv,c.uv-a.uv);
        float2 gx=(texel*float2(dot(x,footprint.dx),dot(y,footprint.dx)))/determinant;
        float2 gy=(texel*float2(dot(x,footprint.dy),dot(y,footprint.dy)))/determinant;
        q.dx=clamp(flipped*gx,-1e16f,1e16f);
        q.dy=clamp(flipped*gy,-1e16f,1e16f);
    }
    return q;
}
float3 image_map(device const MapBank &bank,float id,MapUV q,bool srgb) {
    uint reference=uint(id), slot=2*((reference&4095u)-1)+uint(srgb);
    return bank.images[slot].sample(bank.linear[reference>>12],q.uv,gradient2d(q.dx,q.dy)).rgb;
}

// Per-parameter texture-mask side-table (mirrors src/gpu/pathtrace_mat_ext_abi.h).
// Compiled away completely when function constant has_mat_ext is false.
struct MatExt {
    uint present_bits;
    uint clearcoat, coat_ior, coat_normal_strength, coat_color;
    uint specular_weight, specular_tint, base_ior, normal_strength, diffuse_roughness;
    uint fuzz_weight, fuzz_roughness, fuzz_color;
    uint anisotropy, film_thickness_nm;
    uint subsurface, diffuse_transmission, transmission, transmission_roughness, ior;
    uint wear, weathering, ao_strength, height_scale;
    uint medium_id;
    uint matte_group;
    float triplanar_scale;
    uint weather_flags;
    float4 ao;             // rgb = ao_color, w = ao_strength
    float4 mottle;         // x = mottle, y = roughness_breakup, z = micro_bump, w = scale
    float4 top;            // rgb = top_color, w = top_amount
    float4 grime;          // rgb = grime_color, w = grime_amount
    float4 weather_params; // x = ao_radius, y = top_roughness, z = grime_height, w = streak_amount
    float grime_base_y, top_threshold, streak_scale;
    uint dielectric_priority;
    uint weave_warp;       // MaskRef of the warp-on-top coverage (0 = not woven)
    uint weft_finish;      // unorm8x4: rgb = weft tint, a = weft roughness
    float weft_anisotropy, specular_aa;
    uint sheer;            // unorm8x4: cover_warp, cover_weft, forward_g, forward_weight
    uint fiber_tt;         // unorm8x4: tt_weight, tt_roughness, r_weight, reserved=0
    uint fiber_tint;       // unorm8x4: rgb = linear TT dye tint, a = reserved=0
    uint cloth_pad;        // reserved (0)
    uint toon_lit, toon_shade;
    float toon_softness;
    uint toon;
};
constant uint kMatExtWords = 64u;
static_assert(sizeof(MatExt) == 256, "MatExt ABI");

constant uint kWeatherAo          = 1u << 0;
constant uint kWeatherMottle      = 1u << 1;
constant uint kWeatherTop         = 1u << 2;
constant uint kWeatherGrime       = 1u << 3;
constant uint kWeatherTriplanar     = 1u << 4;
constant uint kWeatherWetnessMeshUv = 1u << 5;
constant uint kWeatherLayerMask     = kWeatherMottle | kWeatherTop | kWeatherGrime;

// Heterogeneous 3D solid medium record (mirrors BsMedium3D in src/gpu/pathtrace_mat_ext_abi.h).
struct HeteroMedium {
    float4 center_majorant;     // xyz = center, w = majorant
    float4 half_sigma_s;        // xyz = half_extent, w = sigma_s_scale
    float4 sigma_a_base_g;      // xyz = sigma_a_base, w = phase_g
    float4 sigma_a_scale_frost; // xyz = sigma_a_scale, w = skin_frost
    float4 emit_color_scale;    // xyz = emit_color, w = emit_scale
    uint4 meta;                 // x = vol_slot (0..63), y = max_steps, z = max_scatters, w = flags
};
static_assert(sizeof(HeteroMedium) == 96, "HeteroMedium ABI");
constant uint kMediumLit = 1u << 0; // bits 8..15 = back-lobe weight, 16..23 = its |g| (unorm8)

constant uint kExtClearcoat      = 1u << 0;
constant uint kExtCoatIor        = 1u << 1;
constant uint kExtCoatNormStr    = 1u << 2;
constant uint kExtCoatColor      = 1u << 3;
constant uint kExtSpecWeight     = 1u << 4;
constant uint kExtSpecTint       = 1u << 5;
constant uint kExtBaseIor        = 1u << 6;
constant uint kExtNormStr        = 1u << 7;
constant uint kExtDiffRough      = 1u << 8;
constant uint kExtFuzzWeight     = 1u << 9;
constant uint kExtFuzzRough      = 1u << 10;
constant uint kExtFuzzColor      = 1u << 11;
constant uint kExtAnisotropy     = 1u << 12;
constant uint kExtFilmNm         = 1u << 13;
constant uint kExtSubsurface     = 1u << 14;
constant uint kExtDiffTrans      = 1u << 15;
constant uint kExtTransmission   = 1u << 16;
constant uint kExtTransRough     = 1u << 17;
constant uint kExtIor            = 1u << 18;
constant uint kExtWear           = 1u << 19;
constant uint kExtWeathering     = 1u << 20;
constant uint kExtAoStrength     = 1u << 21;
constant uint kExtHeightScale    = 1u << 22;

struct MaskCoord {
    MapUV tex;
    float3 p, n;
    float pitch, scale;
};

inline device const MatExt *mat_ext_lookup(device const MapBank &bank, uint drawId) {
    if (!has_mat_ext) return nullptr;
    device const uint *tbl = bank.matExt;
    if (!tbl) return nullptr;
    if (drawId >= tbl[0]) return nullptr;
    uint extId = tbl[4u + drawId];
    if (extId == 0u || extId > tbl[1]) return nullptr;
    return (device const MatExt *)(tbl + tbl[2] + (extId - 1u) * kMatExtWords);
}

inline uchar obj_dielectric_priority(device const MapBank &bank, device const Object &o) {
    if (!has_mat_ext || o.finish.w != 0.f) return 0;
    device const MatExt *ext = mat_ext_lookup(bank, o.label.x);
    return ext ? uchar(ext->dielectric_priority & 0xffu) : 0;
}

// Closed-solid dielectric (ior > 1), or a priority-tagged air cavity/bubble (ior == 1, prio > 0).
inline bool obj_is_dielectric(device const Object &o, uchar prio) {
    return o.medium.w > 1.f || (prio > 0 && o.finish.w == 0.f && o.medium.w == 1.f && o.media.w == 0.f);
}

inline device const HeteroMedium *medium_by_id(device const MapBank &bank, uint medId) {
    if (!has_hetero_medium || medId == 0u) return nullptr;
    device const uint *tbl = bank.mediums;
    if (!tbl || medId > tbl[0]) return nullptr;
    return (device const HeteroMedium *)(tbl + 4u + (medId - 1u) * 24u);
}

inline device const HeteroMedium *medium_lookup(device const MapBank &bank, uint drawId) {
    if (!has_hetero_medium) return nullptr;
    device const MatExt *ext = mat_ext_lookup(bank, drawId);
    return (ext && ext->medium_id > 0u) ? medium_by_id(bank, ext->medium_id) : nullptr;
}

// Boundaryless, index-matched open-air heterogeneous volume (ior == 1.0).
inline bool is_null_medium(device const MapBank &bank, device const Object &o) {
    if (!has_hetero_medium || o.finish.w != 0.f || o.medium.w != 1.f) return false;
    device const MatExt *ext = mat_ext_lookup(bank, o.label.x);
    return ext != nullptr && ext->medium_id > 0u;
}

inline uint null_medium_count(device const MapBank &bank) {
    if (!has_hetero_medium || !bank.mediums) return 0u;
    return bank.mediums[1];
}

inline bool analytic_null_media(device const MapBank &bank) {
    if (!has_hetero_medium || !bank.mediums) return false;
    return bank.mediums[3] != 0u;
}

inline float4 mask_sample4(device const MapBank &bank, uint ref, MaskCoord mc) {
    uint slot = 2u * ((ref & 4095u) - 1u) + ((ref >> 20u) & 1u);
    sampler smp = bank.linear[(ref >> 12u) & 15u];
    texture2d<float> img = bank.images[slot];
    if (ref & (1u << 21u)) {
        float3 w = abs(mc.n);
        w = w * w;
        w = w * w;
        float ws = w.x + w.y + w.z;
        w = ws > 1e-12f ? (w / ws) : float3(0.f, 0.f, 1.f);
        float maxDim = float(max(img.get_width(), img.get_height()));
        float lod = max(0.f, log2(max(mc.pitch * abs(mc.scale) * maxDim, 1e-6f)));
        float4 acc = float4(0.f);
        if (w.x > 1e-4f) acc += w.x * img.sample(smp, image_uv(mc.p.zy, mc.scale), level(lod));
        if (w.y > 1e-4f) acc += w.y * img.sample(smp, image_uv(mc.p.xz, mc.scale), level(lod));
        if (w.z > 1e-4f) acc += w.z * img.sample(smp, image_uv(mc.p.xy, mc.scale), level(lod));
        return acc;
    }
    MapUV q = mc.tex;
    if ((ref & (1u << 22u)) && mc.scale != 1.f && abs(mc.scale) > 1e-12f) {
        // Undo image_uv's uv_scale around (0, 1) to sample raw 1.0 mesh UVs.
        float inv = 1.f / mc.scale;
        q.uv = (q.uv - float2(0.f, 1.f)) * inv + float2(0.f, 1.f);
        q.dx *= inv;
        q.dy *= inv;
    }
    return img.sample(smp, q.uv, gradient2d(q.dx, q.dy));
}

inline float mask_sample1(device const MapBank &bank, uint ref, MaskCoord mc) {
    float4 c = mask_sample4(bank, ref, mc);
    uint ch = (ref >> 16u) & 3u;
    float v = ch == 0u ? c.r : (ch == 1u ? c.g : (ch == 2u ? c.b : c.a));
    return (ref & (1u << 18u)) ? (1.f - v) : v;
}

inline float mask_apply1(device const MapBank &bank, uint ref, float base, MaskCoord mc) {
    float v = mask_sample1(bank, ref, mc);
    return (ref & (1u << 19u)) ? v : (base * v);
}

inline float3 mask_apply3(device const MapBank &bank, uint ref, float3 base, MaskCoord mc) {
    float3 v = mask_sample4(bank, ref, mc).rgb;
    if (ref & (1u << 18u)) v = 1.f - v;
    return (ref & (1u << 19u)) ? v : (base * v);
}
// World-space triplanar PBR sampling with right-handed per-axis projections
// and tangent-projected UDN/Whiteout normal reorientation (zero UV stretching).
inline float3 triplanar_weights(float3 n) {
    float3 w = abs(n);
    w = w * w;
    w = w * w;
    float ws = w.x + w.y + w.z;
    return ws > 1e-12f ? (w / ws) : float3(0.f, 0.f, 1.f);
}

// The lookups below skip an axis that hardly counts. This is the weight they kept.
inline float triplanar_kept(float3 n) {
    float3 w = triplanar_weights(n);
    return dot(w, select(float3(0.f), float3(1.f), w > 1e-4f));
}

inline float3 triplanar_map(device const MapBank &bank, float id, float3 wp, float3 n,
                            float scale, float pitch, bool srgb) {
    uint reference = uint(id), slot = 2u * ((reference & 4095u) - 1u) + uint(srgb);
    sampler smp = bank.linear[reference >> 12];
    texture2d<float> img = bank.images[slot];
    float3 w = triplanar_weights(n);
    float3 sg = float3(n.x < 0.f ? -1.f : 1.f, n.y < 0.f ? -1.f : 1.f, n.z < 0.f ? -1.f : 1.f);
    float maxDim = float(max(img.get_width(), img.get_height()));
    float lod = max(0.f, log2(max(pitch * scale * maxDim, 1e-6f)));
    float3 acc = float3(0.f);
    if (w.x > 1e-4f) acc += w.x * img.sample(smp, image_uv(float2(-sg.x * wp.z, wp.y), scale), level(lod)).rgb;
    if (w.y > 1e-4f) acc += w.y * img.sample(smp, image_uv(float2(wp.x, -sg.y * wp.z), scale), level(lod)).rgb;
    if (w.z > 1e-4f) acc += w.z * img.sample(smp, image_uv(float2(sg.z * wp.x, wp.y), scale), level(lod)).rgb;
    return acc;
}

inline float3 triplanar_normal_delta(device const MapBank &bank, float id, float3 wp, float3 n,
                                     float scale, float pitch, float flipY, float strength,
                                     thread float &outNlen) {
    uint reference = uint(id), slot = 2u * ((reference & 4095u) - 1u);
    sampler smp = bank.linear[reference >> 12];
    texture2d<float> img = bank.images[slot];
    float3 w = triplanar_weights(n);
    float3 sg = float3(n.x < 0.f ? -1.f : 1.f, n.y < 0.f ? -1.f : 1.f, n.z < 0.f ? -1.f : 1.f);
    float maxDim = float(max(img.get_width(), img.get_height()));
    float lod = max(0.f, log2(max(pitch * scale * maxDim, 1e-6f)));
    float3 d = float3(0.f);
    float lenAcc = 0.f;
    if (w.x > 1e-4f) {
        float3 tn = img.sample(smp, image_uv(float2(-sg.x * wp.z, wp.y), scale), level(lod)).rgb * 2.f - 1.f;
        lenAcc += w.x * length(tn);
        float2 sl = float2(tn.x, tn.y * flipY) * (strength / max(.1f, tn.z));
        d += w.x * float3(0.f, sl.y, -sg.x * sl.x);
    }
    if (w.y > 1e-4f) {
        float3 tn = img.sample(smp, image_uv(float2(wp.x, -sg.y * wp.z), scale), level(lod)).rgb * 2.f - 1.f;
        lenAcc += w.y * length(tn);
        float2 sl = float2(tn.x, tn.y * flipY) * (strength / max(.1f, tn.z));
        d += w.y * float3(sl.x, 0.f, -sg.y * sl.y);
    }
    if (w.z > 1e-4f) {
        float3 tn = img.sample(smp, image_uv(float2(sg.z * wp.x, wp.y), scale), level(lod)).rgb * 2.f - 1.f;
        lenAcc += w.z * length(tn);
        float2 sl = float2(tn.x, tn.y * flipY) * (strength / max(.1f, tn.z));
        d += w.z * float3(sg.z * sl.x, sl.y, 0.f);
    }
    outNlen = lenAcc;
    return d - n * dot(n, d);
}

// Adaptive Parallax Occlusion Mapping in texture space (linear height_map.r,
// 1 = outer plane, 0 = deepest pit at depth height_scale in scene units).
// Retains original tex.dx/dy for downstream filtered map lookups.
MapUV pom_uv(device const MapBank &bank,float id,float heightScale,MapUV tex,
             float3 ab,float3 ac,float2 du,float2 dv,float scale,
             float3 T,float3 B,float3 N,float3 view) {
    float det=du.x*dv.y-du.y*dv.x;
    if (!(abs(det)>1.e-12f) || !(abs(scale)>1.e-6f)) return tex;
    float3 vt=float3(dot(view,T),dot(view,B),dot(view,N));
    float graze=smoothstep(.15f,.45f,vt.z);
    if (graze<=0.f) return tex;
    uint reference=uint(id), slot=2*((reference&4095u)-1);
    float2 dims=float2(bank.images[slot].get_width(),bank.images[slot].get_height());
    float2 adx=clamp(tex.dx*dims,-1.e6f,1.e6f), ady=clamp(tex.dy*dims,-1.e6f,1.e6f);
    float footPx=max(length(adx),length(ady));
    if (!(footPx<4.f)) return tex;
    float lodFade=1.f-smoothstep(2.f,4.f,footPx);
    float eff=heightScale*graze*lodFade;
    if (eff<=1.e-7f) return tex;
    float invDet=1.f/det;
    float worldU=max(length((ab*dv.y-ac*du.y)*invDet),1.e-6f);
    float worldV=max(length((ac*du.x-ab*dv.x)*invDet),1.e-6f);
    float denomZ=max(vt.z,.25f);
    // image_uv maps +u -> +s and +v -> -t, so flip the V shift relative to B.
    float2 p=clamp(float2(-vt.x*(scale/worldU),vt.y*(scale/worldV))*(eff/denomZ),-16.f,16.f);
    int steps=int(mix(20.f,6.f,saturate(vt.z)));
    float layerD=1.f/float(steps);
    float2 deltaUv=p*layerD;
    float lod=max(0.f,log2(max(footPx,1.e-6f)));
    sampler smp=bank.linear[reference>>12];
    float2 curUv=tex.uv, prevUv=curUv;
    float curLayer=0.f, prevLayer=0.f;
    float curDepth=1.f-saturate(bank.images[slot].sample(smp,curUv,level(lod)).r);
    for (int i=0;i<steps && curLayer<curDepth;++i) {
        prevUv=curUv; prevLayer=curLayer;
        curUv+=deltaUv; curLayer+=layerD;
        curDepth=1.f-saturate(bank.images[slot].sample(smp,curUv,level(lod)).r);
    }
    if (curLayer>prevLayer && curLayer>=curDepth) {
        float loL=prevLayer, hiL=curLayer;
        float2 loUv=prevUv, hiUv=curUv;
        for (int b=0;b<4;++b) {
            float midL=.5f*(loL+hiL);
            float2 midUv=.5f*(loUv+hiUv);
            float midD=1.f-saturate(bank.images[slot].sample(smp,midUv,level(lod)).r);
            if (midL<midD) {
                loL=midL;
                loUv=midUv;
            } else {
                hiL=midL;
                hiUv=midUv;
            }
        }
        curUv=.5f*(loUv+hiUv);
    }
    tex.uv=curUv;
    return tex;
}
#endif
