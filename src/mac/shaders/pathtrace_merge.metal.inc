// Symmetric pre-denoise reconstruction. All arrays hold independent linear
// exposures. No output is ever read back into the window.
struct MergeWindow { uint count, center, objects, slot[5]; };

// Store a single radiance plane in the same units as oidn_pack. Validate
// the deterministic pinhole anchor against the sampled coverage label.
// points.w: negative protects a lamp/glass and its footprint, zero rejects
// mixed coverage or a miss, positive carries a stable receiver.
kernel void pack_merge(device const Object *objects [[buffer(0)]],
                       constant uint4 &info [[buffer(1)]],
                       texture2d<half,access::read> diff [[texture(0)]],
                       texture2d<half,access::read> spec [[texture(1)]],
                       texture2d<half,access::read> front [[texture(2)]],
                       texture2d<half,access::read> albedo [[texture(3)]],
                       texture2d<float,access::read> anchor [[texture(4)]],
                       texture2d<uint,access::read> labels [[texture(5)]],
                       texture2d_array<half,access::write> colors [[texture(6)]],
                       texture2d_array<float,access::write> points [[texture(7)]],
                       uint2 p [[thread_position_in_grid]]) {
    float4 c=float4(diff.read(p));
    if (info.z) {
        c=c*float4(float3(albedo.read(p).rgb),1)+float4(spec.read(p));
        if (info.w) c.rgb+=float3(front.read(p).rgb);
    }
    colors.write(half4(clamp(c,0.f,65000.f)),p,info.x);
    float4 a=anchor.read(p);
    uint instance=uint(a.w)-1u;
    a.w=0;
    if (instance<info.y) {
        device const Object &o=objects[instance];
        if (all(o.label.xy==labels.read(p).xy)) a.w=1;
        if (any(o.emit.rgb>0) || (o.medium.w>1 && o.lamp.w>.5f)) a.w=-1;
    }
    points.write(a,p,info.x);
}

struct MergeStats { float3 mean, sigma; float peak; uint count; };
MergeStats merge_stats(texture2d_array<half,access::read> colors,
                       texture2d_array<float,access::read> points,
                       texture2d_array<uint,access::read> labels,
                       uint2 p,uint slot,uint2 id,int2 size) {
    MergeStats s={};
    float3 square=0;
    for (int y=-1;y<=1;++y) for (int x=-1;x<=1;++x) {
        int2 at=int2(p)+int2(x,y);
        if (any(at<0) || any(at>=size)) continue;
        uint2 q=uint2(at);
        float valid=points.read(q,slot).w;
        if (valid<0) return MergeStats{};
        float3 c=float3(colors.read(q,slot).rgb);
        s.peak=max(s.peak,lum(c));
        if (valid==0 || any(labels.read(q,slot).xy!=id)) continue;
        s.mean+=c;
        square+=c*c;
        ++s.count;
    }
    float inv=1.f/max(1u,s.count);
    s.mean*=inv;
    s.sigma=sqrt(max(float3(0),square*inv-s.mean*s.mean));
    // Reject isolated hot samples on either side. A legitimate bright
    // highlight also stays on its own frame instead of seeding a trail.
    if (s.peak>max(2.f,6.f*lum(s.mean)) || s.peak>16.f) s.count=0;
    return s;
}

// A secondary endpoint is in its own object's local coordinates. Compare
// its projected virtual image against the *primary* surface reprojection.
// Never drag the whole RGB estimate with a moving reflection.
float merge_gloss(texture2d_array<float,access::read> endpoints,
                  texture2d_array<uint,access::read> signatures,
                  device const Pose *poses,uint2 info,uint slot,uint2 p,uint2 q,
                  uint id,float3 point,float3 world,float3 n,float rough,
                  float3 incoming,Lens lens,float2 size,float2 uv) {
    uint2 sig=signatures.read(p,info.x).xy;
    uint2 other=signatures.read(q,slot).xy;
    if (!sig.x && !other.x) return rough<.24f ? 0.f : 1.f;
    if (!sig.x || !same_path(sig.x,other.x) || sig.y!=other.y) return 0;
    float4 hit=endpoints.read(p,info.x), old=endpoints.read(q,slot);
    if (!(hit.w>0) || abs(hit.w-old.w)>.02f*hit.w+.0002f) return 0;
    float3 image=virtual_pixel(poses,info,slot,id,sig.y,hit.xyz,point,world,n,incoming,hit.w,lens,size);
    if (!in_frame(image,size)) return 0;
    float slip=length(image.xy-uv);
    if (hit.w>=59500.f) {
        if (dot(hit.xyz,old.xyz)<.99999f) return 0;
    } else {
        uint target=sig.y&0x7fffffffu;
        if (target>=info.y) return 0;
        device const Pose &b=poses[slot*info.y+target];
        float3 predicted=primary_point(b,hit.xyz);
        float3 actual=primary_point(b,old.xyz);
        float footprint=2*lens.slope*image.z/size.y;
        if (distance(predicted,actual)>1.2f*footprint+.0001f) return 0;
    }
    float limit=mix(.35f,1.25f,saturate(rough*2.f));
    return saturate(1.f-slip/limit);
}

kernel void resolve_merge(constant Camera *cameras [[buffer(0)]],
                          device const Pose *poses [[buffer(1)]],
                          constant MergeWindow &win [[buffer(2)]],
                          texture2d_array<half,access::read> colors [[texture(0)]],
                          texture2d_array<half,access::read> albedos [[texture(1)]],
                          texture2d_array<half,access::read> surfaces [[texture(2)]],
                          texture2d_array<uint,access::read> labels [[texture(3)]],
                          texture2d_array<float,access::read> points [[texture(4)]],
                          texture2d_array<float,access::read> endpoints [[texture(5)]],
                          texture2d_array<uint,access::read> signatures [[texture(6)]],
                          texture2d<half,access::write> dst [[texture(7)]],
                          texture2d<half,access::write> albedo [[texture(8)]],
                          texture2d<half,access::write> guide [[texture(9)]],
                          uint2 p [[thread_position_in_grid]]) {
    uint here=win.slot[win.center];
    half4 current=colors.read(p,here);
    float4 a=float4(albedos.read(p,here)), surface=float4(surfaces.read(p,here));
    // Preserve centre alpha/variance and unwarped guides. The optional
    // auxiliary prefilter still runs once, downstream of this kernel.
    albedo.write(half4(a),p);
    guide.write(half4(surface),p);
    uint2 id=labels.read(p,here).xy;
    float4 point=points.read(p,here);
    float2 size=float2(dst.get_width(),dst.get_height());
    if (id.x>=win.objects || point.w<=0 || a.w<0 || dot(surface.xyz,surface.xyz)<.9f) {
        dst.write(current,p);
        return;
    }
    MergeStats stats=merge_stats(colors,points,labels,p,here,id,int2(size));
    if (stats.count<3) { dst.write(current,p); return; }
    float3 n=normalize(surface.xyz);
    float3 incoming=normalize(film_axis(lens_at(cameras[here],.5f),float2(p)+.5f,size));
    float3 span=1.5f*stats.sigma+.015f*stats.mean+.0005f;
    float3 sum=0;
    float weight=0;
    // Fold the centre in its proper place too. Cache eviction, modulo
    // wrap and seek direction cannot change floating-point addition order.
    [[unroll(1)]] for (uint i=0;i<win.count;++i) {
        if (i==win.center) { sum+=float3(current.rgb); weight+=1; continue; }
        uint slot=win.slot[i];
        Lens lens=lens_at(cameras[slot],.5f);
        float3 world=primary_point(poses[slot*win.objects+id.x],point.xyz);
        float3 coord=project_point(lens,world,size);
        if (!in_frame(coord,size)) continue;
        uint2 q=uint2(floor(coord.xy+.5f));
        if (any(labels.read(q,slot).xy!=id) || points.read(q,slot).w<=0) continue;
        float4 g=float4(surfaces.read(q,slot)), b=float4(albedos.read(q,slot));
        if (dot(n,g.xyz)<.96f || abs(a.w-b.w)>.06f || any(abs(a.rgb-b.rgb)>.06f)) continue;
        float3 ray=film_axis(lens,float2(q)+.5f,size);
        if (abs(g.w-coord.z)>.02f*coord.z+.0002f ||
            abs(dot(ray*g.w-(world-lens.eye),n))>.004f*coord.z+.0002f) continue;
        float confidence=merge_gloss(endpoints,signatures,poses,uint2(here,win.objects),slot,p,q,
                                     id.x,point.xyz,world,n,a.w,incoming,lens,size,coord.xy);
        if (confidence<=0) continue;
        MergeStats tap=merge_stats(colors,points,labels,q,slot,id,int2(size));
        if (tap.count<3) continue;
        float y=lum(stats.mean), old=lum(tap.mean);
        float change=abs(old-y)/(.01f+old+y);
        if (change>.35f) continue;
        float3 c=float3(colors.read(q,slot).rgb);
        c=clamp(c,stats.mean-span,stats.mean+span);
        float dt=float(i)-float(win.center);
        float w=confidence*(1-change)/(1.f+.10f*dt*dt);
        sum+=c*w;
        weight+=w;
    }
    dst.write(half4(half3(sum/weight),current.w),p);
}

// Deforming-scene symmetric merge. Rigid scenes keep pack_merge/resolve_merge
// above untouched for bit-identical output.
// mode: 0 = rigid (local point, points.w = 1), 1 = deformable (prim/bc, points.w = 2),
// 2 = reject per-pixel (moving groom, burning foliage, or non-bank span, points.w = 0),
// 3 = static Groom3D (local point, instance-ID + depth-band match, points.w = 3).
struct MergeDeform {
    uint vOffset, vCount, iOffset, triCount;
    uint mode, compat, pad0, pad1;
};

kernel void pack_merge_deform(device const Object *objects [[buffer(0)]],
                              constant uint4 &info [[buffer(1)]],
                              device const MergeDeform *deform [[buffer(2)]],
                              device const Vertex *vertices [[buffer(3)]],
                              device const uint *indices [[buffer(4)]],
                              texture2d<half,access::read> diff [[texture(0)]],
                              texture2d<half,access::read> spec [[texture(1)]],
                              texture2d<half,access::read> front [[texture(2)]],
                              texture2d<half,access::read> albedo [[texture(3)]],
                              texture2d<float,access::read> anchor [[texture(4)]],
                              texture2d<uint,access::read> labels [[texture(5)]],
                              texture2d_array<half,access::write> colors [[texture(6)]],
                              texture2d_array<float,access::write> points [[texture(7)]],
                              uint2 p [[thread_position_in_grid]]) {
    float4 c=float4(diff.read(p));
    if (info.z) {
        c=c*float4(float3(albedo.read(p).rgb),1)+float4(spec.read(p));
        if (info.w) c.rgb+=float3(front.read(p).rgb);
    }
    colors.write(half4(clamp(c,0.f,65000.f)),p,info.x);
    float4 a=anchor.read(p);
    uint instance=uint(a.w)-1u;
    float4 out=float4(0);
    if (instance<info.y) {
        device const Object &o=objects[instance];
        bool lampOrGlass=any(o.emit.rgb>0) || (o.medium.w>1 && o.lamp.w>.5f);
        if (lampOrGlass) {
            out.w=-1.f;
        } else if (a.x>=0.f && all(o.label.xy==labels.read(p).xy) && o.label.x<info.y) {
            uint mode=deform[o.label.x].mode;
            uint prim=uint(a.x);
            float2 bc=a.yz;
            if (mode==1u) {
                if (prim<deform[o.label.x].triCount) out=float4(a.x,bc.x,bc.y,2.f);
            } else if ((mode==0u || mode==3u) && prim*3u+2u<o.span.w) {
                device const Vertex *mesh=vertices+o.span.x;
                device const uint *tri=indices+o.span.z+3u*prim;
                float3 v0=float3(mesh[tri[0]].p), v1=float3(mesh[tri[1]].p), v2=float3(mesh[tri[2]].p);
                if (o.span.y & kBsTwoPoses) {
                    device const Vertex *end=mesh+(o.span.y & kBsCountMask);
                    v0=mix(v0,float3(end[tri[0]].p),.5f);
                    v1=mix(v1,float3(end[tri[1]].p),.5f);
                    v2=mix(v2,float3(end[tri[2]].p),.5f);
                }
                out=float4(v0+(v1-v0)*bc.x+(v2-v0)*bc.y,mode==3u ? 3.f : 1.f);
            }
        }
    }
    points.write(out,p,info.x);
}

inline device const float *merge_slot_verts(uint slot,
                                            device const float *v0, device const float *v1,
                                            device const float *v2, device const float *v3,
                                            device const float *v4) {
    switch (slot) {
        case 0u: return v0;
        case 1u: return v1;
        case 2u: return v2;
        case 3u: return v3;
        default: return v4;
    }
}

inline float3 merge_load_pos(device const float *buf, uint idx) {
    uint at=idx*3u;
    return float3(buf[at],buf[at+1u],buf[at+2u]);
}

inline float3 merge_eval_tri(device const float *buf, uint vOffset, uint3 tri, float2 bc) {
    float3 a=merge_load_pos(buf,vOffset+tri.x);
    float3 b=merge_load_pos(buf,vOffset+tri.y);
    float3 c=merge_load_pos(buf,vOffset+tri.z);
    return a+(b-a)*bc.x+(c-a)*bc.y;
}

kernel void resolve_merge_deform(constant Camera *cameras [[buffer(0)]],
                                 device const Pose *poses [[buffer(1)]],
                                 constant MergeWindow &win [[buffer(2)]],
                                 device const MergeDeform *deform [[buffer(3)]],
                                 device const uint *indices [[buffer(4)]],
                                 device const float *sv0 [[buffer(5)]],
                                 device const float *sv1 [[buffer(6)]],
                                 device const float *sv2 [[buffer(7)]],
                                 device const float *sv3 [[buffer(8)]],
                                 device const float *sv4 [[buffer(9)]],
                                 texture2d_array<half,access::read> colors [[texture(0)]],
                                 texture2d_array<half,access::read> albedos [[texture(1)]],
                                 texture2d_array<half,access::read> surfaces [[texture(2)]],
                                 texture2d_array<uint,access::read> labels [[texture(3)]],
                                 texture2d_array<float,access::read> points [[texture(4)]],
                                 texture2d_array<float,access::read> endpoints [[texture(5)]],
                                 texture2d_array<uint,access::read> signatures [[texture(6)]],
                                 texture2d<half,access::write> dst [[texture(7)]],
                                 texture2d<half,access::write> albedo [[texture(8)]],
                                 texture2d<half,access::write> guide [[texture(9)]],
                                 uint2 p [[thread_position_in_grid]]) {
    uint here=win.slot[win.center];
    half4 current=colors.read(p,here);
    float4 a=float4(albedos.read(p,here)), surface=float4(surfaces.read(p,here));
    albedo.write(half4(a),p);
    guide.write(half4(surface),p);
    uint2 id=labels.read(p,here).xy;
    float4 point=points.read(p,here);
    float2 size=float2(dst.get_width(),dst.get_height());
    bool isGroom=point.w>2.5f;
    bool isDeform=!isGroom && point.w>1.5f;
    if (id.x>=win.objects || point.w<=0 || a.w<0 || (!isGroom && dot(surface.xyz,surface.xyz)<.9f)) {
        dst.write(current,p);
        return;
    }
    uint3 tri=uint3(0);
    float2 bc=point.yz;
    float3 localHere=point.xyz;
    if (isDeform) {
        MergeDeform dh=deform[here*win.objects+id.x];
        uint prim=uint(point.x);
        if (dh.mode!=1u || prim>=dh.triCount) { dst.write(current,p); return; }
        uint base=dh.iOffset+3u*prim;
        tri=uint3(indices[base],indices[base+1u],indices[base+2u]);
        if (any(tri>=dh.vCount)) { dst.write(current,p); return; }
        localHere=merge_eval_tri(merge_slot_verts(here,sv0,sv1,sv2,sv3,sv4),dh.vOffset,tri,bc);
    }
    MergeStats stats=merge_stats(colors,points,labels,p,here,id,int2(size));
    if (stats.count<3) { dst.write(current,p); return; }
    float nLen2=dot(surface.xyz,surface.xyz);
    float3 n=nLen2>1e-6f ? surface.xyz*rsqrt(nLen2) : float3(0,0,1);
    float3 incoming=normalize(film_axis(lens_at(cameras[here],.5f),float2(p)+.5f,size));
    float3 span=1.5f*stats.sigma+.015f*stats.mean+.0005f;
    uint2 hereSig=signatures.read(p,here).xy;
    bool reflDeform=false;
    if (hereSig.x!=0u && !isGroom) {
        uint target=hereSig.y&0x7fffffffu;
        if (target<win.objects && deform[here*win.objects+target].mode!=0u) reflDeform=true;
    }
    float3 sum=0;
    float weight=0;
    [[unroll(1)]] for (uint i=0;i<win.count;++i) {
        if (i==win.center) { sum+=float3(current.rgb); weight+=1; continue; }
        if (reflDeform) continue;
        uint slot=win.slot[i];
        float3 localK=localHere;
        if (isDeform) {
            MergeDeform dk=deform[slot*win.objects+id.x];
            if (dk.compat==0u) continue;
            localK=merge_eval_tri(merge_slot_verts(slot,sv0,sv1,sv2,sv3,sv4),dk.vOffset,tri,bc);
        }
        Lens lens=lens_at(cameras[slot],.5f);
        float3 world=primary_point(poses[slot*win.objects+id.x],localK);
        float3 coord=project_point(lens,world,size);
        if (!in_frame(coord,size)) continue;
        uint2 q=uint2(floor(coord.xy+.5f));
        uint2 qid=labels.read(q,slot).xy;
        // Swapped per-frame MeshIds change label.y (bs_material_id hashes the
        // mesh slot); merge_compatible already proved all material words match.
        bool sameId=isDeform ? (qid.x==id.x) : all(qid==id);
        float qw=points.read(q,slot).w;
        if (!sameId || qw<=0 || (isGroom && qw<=2.5f)) continue;
        float4 g=float4(surfaces.read(q,slot)), b=float4(albedos.read(q,slot));
        float confidence=1.f;
        if (isGroom) {
            // Sub-pixel hair strands vary in normal and triangle per sample; match the
            // same static groom instance within a depth band and relaxed pigment tolerance.
            if (abs(a.w-b.w)>.12f || any(abs(a.rgb-b.rgb)>.15f)) continue;
            if (abs(g.w-coord.z)>.04f*coord.z+.002f) continue;
        } else {
            float3 planeN=n;
            if (isDeform) {
                if (dot(g.xyz,g.xyz)<.9f) continue;
                float3 nk=normalize(g.xyz);
                float minDot=a.w<.35f ? .96f : .90f;
                if (dot(n,nk)<minDot) continue;
                planeN=nk;
            } else if (dot(n,g.xyz)<.96f) {
                continue;
            }
            if (abs(a.w-b.w)>.06f || any(abs(a.rgb-b.rgb)>.06f)) continue;
            float3 ray=film_axis(lens,float2(q)+.5f,size);
            if (abs(g.w-coord.z)>.02f*coord.z+.0002f ||
                abs(dot(ray*g.w-(world-lens.eye),planeN))>.004f*coord.z+.0002f) continue;
            confidence=merge_gloss(endpoints,signatures,poses,uint2(here,win.objects),slot,p,q,
                                   id.x,localHere,world,n,a.w,incoming,lens,size,coord.xy);
            if (confidence<=0) continue;
        }
        MergeStats tap=merge_stats(colors,points,labels,q,slot,qid,int2(size));
        if (tap.count<3) continue;
        float y=lum(stats.mean), old=lum(tap.mean);
        float change=abs(old-y)/(.01f+old+y);
        if (change>.35f) continue;
        float3 c=float3(colors.read(q,slot).rgb);
        c=clamp(c,stats.mean-span,stats.mean+span);
        float dt=float(i)-float(win.center);
        float w=confidence*(1-change)/(1.f+.10f*dt*dt);
        sum+=c*w;
        weight+=w;
    }
    dst.write(half4(half3(sum/weight),current.w),p);
}
