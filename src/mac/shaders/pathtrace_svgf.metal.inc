// A finite impulse response, not an EMA. Every tap sees one *raw* exposure.
// Re-project the local hit independently to each pose, never advect a
// reprojected image. Each older sample uses its own measured footprint.
struct Pose { float4 x,y,z,o; };
constant uint slots=13;
float3 primary_point(device const Pose &pose,float3 p) {
    return pose.o.xyz+pose.x.xyz*p.x+pose.y.xyz*p.y+pose.z.xyz*p.z;
}
float3 project_point(Lens lens,float3 world,float2 size) {
    float3 delta=world-lens.eye;
    float z=dot(delta,lens.fwd);
    float2 xy=float2(dot(delta,lens.right),-dot(delta,lens.up));
    return float3(.5f*(size-1)-lens.shift*size+xy*(.5f*size.y/(lens.slope*max(1e-8f,z))),z);
}

// A glossy pixel may straddle a finite reflector image and infinity. Its
// penumbra moves with the silhouette, even when the centre ray sees sky.
// Borrow only the nearest finite *distance* across that edge. Identity,
// visibility, colour and the variance moments still come from the sky tap.
float image_distance(texture2d_array<float,access::read> endpoints,
                     texture2d_array<uint,access::read> labels,
                     uint2 p,uint here,uint2 id,float2 size) {
    float t=float(endpoints.read(p,here).w);
    if (t<59500.f) return t;
    for (int radius=1;radius<=2;++radius) {
        float nearest=t;
        for (int k=0;k<4;++k) {
            int step=k<2 ? -radius : radius;
            int2 at=int2(p)+((k&1) ? int2(step,0) : int2(0,step));
            if (any(at<0) || any(at>=int2(size))) continue;
            uint2 q=uint2(at);
            if (any(labels.read(q,here).xy!=id)) continue;
            float z=float(endpoints.read(q,here).w);
            if (z>1e-8f) nearest=min(nearest,z);
        }
        if (nearest<t) return nearest;
    }
    return t;
}

// The tag carries the authored ordinal (not the lamp-sorted TLAS index)
// and a transmission bit. Re-pose the actual second vertex for EACH raw
// tick. Projecting just this vertex would put a mirror image behind the
// camera: unfold reflection in the re-posed tangent plane first.
float3 virtual_pixel(device const Pose *poses,uint2 info,uint slot,uint id,uint object,
                     float3 local,float3 front,float3 world,float3 n,float3 incoming,float travel,Lens lens,float2 size) {
    uint target=object&0x7fffffffu;
    if (target>=info.y) return project_point(lens,world+incoming*travel,size);
    float3 old=primary_point(poses[slot*info.y+target],local);
    device const Pose &a=poses[info.x*info.y+id], &b=poses[slot*info.y+id];
    float3 now=primary_point(poses[info.x*info.y+target],local);
    float3 offset=primary_point(a,front)+incoming*travel-now;
    if (object&0x80000000u) {
        // Carry the signed Snell displacement through a refracting stack.
        // The displacement is a direction in the front object's frame.
        // Translating the whole assembly must not translate it twice.
        float3 u=cross(a.y.xyz,a.z.xyz), v=cross(a.z.xyz,a.x.xyz), w=cross(a.x.xyz,a.y.xyz);
        float3 relative=float3(dot(offset,u),dot(offset,v),dot(offset,w))/dot(a.x.xyz,u);
        float3 image=old+b.x.xyz*relative.x+b.y.xyz*relative.y+b.z.xyz*relative.z;
        return project_point(lens,image,size);
    }
    // The segment between a point and its mirror image is normal to
    // the reflecting plane. Recover it from the traced path, since on
    // wet stone the G-buffer normal belongs to the pores *under* water.
    if (dot(offset,offset)>1e-16f) n=normalize(offset);
    float3 localN=float3(dot(a.x.xyz,n),dot(a.y.xyz,n),dot(a.z.xyz,n));
    float3 m=normalize(localN.x*cross(b.y.xyz,b.z.xyz)+localN.y*cross(b.z.xyz,b.x.xyz)
                       +localN.z*cross(b.x.xyz,b.y.xyz));
    return project_point(lens,old-2*dot(old-world,m)*m,size);
}
// A diffuse sample moves with the local point. A mirror image stays behind
// it, along the incident ray. Keep these velocities distinct even for the
// first tick. A zero confidence is a cut, miss, or mixed-coverage edge.
kernel void motion_vectors(constant Camera *cameras [[buffer(0)]],
                           device const Pose *poses [[buffer(1)]], constant uint2 &info [[buffer(2)]],
                           texture2d<float,access::read> points [[texture(0)]],
                           texture2d<float,access::write> motion [[texture(1)]],
                           texture2d_array<uint,access::read> labels [[texture(2)]],
                           texture2d_array<half,access::read> surfaces [[texture(3)]],
                           texture2d_array<float,access::read> endpoints [[texture(8)]],
                           texture2d_array<uint,access::read> signatures [[texture(9)]],
                           texture2d<float,access::write> glossyMotion [[texture(10)]],
                           uint2 p [[thread_position_in_grid]]) {
    uint id=labels.read(p,info.x).x;
    float4 v=0, s=0;
    if (id<info.y && cameras[info.x].temporal.w>0) {
        uint slot=(info.x+slots-1)%slots;
        float2 size=float2(points.get_width(),points.get_height());
        Lens old=lens_at(cameras[slot],.5f);
        float3 world=primary_point(poses[slot*info.y+id],points.read(p).xyz);
        float3 q=project_point(old,world,size);
        if (q.z>1e-8f) v=float4(q.xy-float2(p),q.z,1);
        uint tag=signatures.read(p,info.x).x;
        if (tag) {
            float3 d=normalize(film_axis(lens_at(cameras[info.x],.5f),float2(p)+.5f,size));
            float distance=image_distance(endpoints,labels,p,info.x,labels.read(p,info.x).xy,size);
            uint object=signatures.read(p,info.x).y;
            float3 image=virtual_pixel(poses,info,slot,id,object,endpoints.read(p,info.x).xyz,points.read(p).xyz,world,
                                       float3(surfaces.read(p,info.x).xyz),d,distance,old,size);
            if (image.z>1e-8f) s=float4(image.xy-float2(p),distance,float(tag>>24)/255.f);
        }
    }
    motion.write(v,p);
    glossyMotion.write(s,p);
}
// Linearise the virtual image locally, in coordinates of the reflected
// object. This handles a curved shell and motion of the secondary object,
// neither of which is represented by the planar virtual distance alone.
struct ImageJacobian { float3 u,v; };
ImageJacobian inverse_image(float3 x,float3 y) {
    float a=dot(x,x), b=dot(x,y), c=dot(y,y), det=a*c-b*b;
    if (!trace_finite(det) || !(det>max(1e-22f,.005f*a*c))) return ImageJacobian{};
    return ImageJacobian{(c*x-b*y)/det,(a*y-b*x)/det};
}
bool in_frame(float3 q,float2 size) {
    return q.z>1e-8f && all(q.xy>=-.5f) && all(q.xy<size-.5f);
}
bool same_path(uint a,uint b) { return b!=0 && ((a^b)&0xffffffu)==0; }

// Catmull-Rom has two adjacent positive weights. Collapse those taps
// with the hardware interpolator in each dimension: 4x4 becomes 3x3.
// Texture coordinates use pixel centres. Variance keeps its nonnegative
// coverage weights, and we never accept negative radiance from ringing.
struct CubicAxis { float3 at,w; };
CubicAxis cubic_axis(float u) {
    float p=floor(u), t=u-p;
    float a=-.5f*t*sq(1-t), b=1+sq(t)*(1.5f*t-2.5f);
    float c=t*(.5f+t*(2-1.5f*t)), d=-.5f*sq(t)*(1-t);
    return CubicAxis{p+.5f+float3(-1,c/(b+c),2),float3(a,b+c,d)};
}
float4 catmull_rom(texture2d_array<half> tex,uint slot,float2 uv,float4 fallback) {
    constexpr sampler tap(coord::pixel,address::clamp_to_edge,filter::linear);
    CubicAxis x=cubic_axis(uv.x), y=cubic_axis(uv.y);
    float3 sum=0;
    for (uint j=0;j<3;++j)
    for (uint i=0;i<3;++i)
        sum+=x.w[i]*y.w[j]*float3(tex.sample(tap,float2(x.at[i],y.at[j]),slot,level(0)).rgb);
    return float4(clamp(sum,0.f,65000.f),fallback.w);
}
// Validate all texels touched by the signed lobes, not just the nearest
// depth. At a screen edge or motion boundary keep the already normalized
// four-tap estimate instead of dropping negative weights individually.
bool cubic_support(texture2d_array<uint,access::read> labels,texture2d_array<half,access::read> surfaces,
                   texture2d_array<uint,access::read> signatures,uint slot,uint2 id,uint2 sig,
                   float4 surface,float2 uv,float2 size) {
    int2 top=int2(floor(uv))-1;
    if (any(top<0) || any(top+3>=int2(size))) return false;
    [[unroll(1)]] for (int j=0;j<16;++j) {
        uint2 q=uint2(top+int2(j&3,j>>2));
        if (any(labels.read(q,slot).xy!=id)) return false;
        if (sig.x) {
            uint2 other=signatures.read(q,slot).xy;
            if (!same_path(sig.x,other.x) || sig.y!=other.y) return false;
        }
        float4 z=float4(surfaces.read(q,slot));
        if (abs(z.w-surface.w)>.005f*surface.w+.0002f || dot(z.xyz,surface.xyz)<.95f) return false;
    }
    return true;
}
// No bilinear tap may cross either the reflector or the virtual silhouette.
// Check depth on the *receiver plane* at the virtual UV. Comparing its Z
// directly to the virtual image's Z would reject even a perfect flat mirror.
bool reflected_tap(texture2d_array<uint,access::read> labels,
                   texture2d_array<half,access::read> surfaces,
                   texture2d_array<float,access::read> endpoints,
                   texture2d_array<uint,access::read> signatures,
                   texture2d_array<half> glossy,uint slot,
                   uint2 id,uint2 signature,float4 surface,float4 target,ImageJacobian jac,
                   Lens lens,float3 world,float2 size,float3 prediction,thread float4 &value) {
    if (!in_frame(prediction,size)) return false;
    uint tag=signature.x;
    float2 uv=prediction.xy;
    uint2 near=uint2(floor(uv+.5f));
    if (same_path(tag,signatures.read(near,slot).x) && signatures.read(near,slot).y==signature.y &&
        all(labels.read(near,slot).xy==id) && any(jac.u!=0)) {
        float3 residual=target.xyz-float3(endpoints.read(near,slot).xyz);
        float2 shift=float2(dot(jac.u,residual),dot(jac.v,residual));
        float2 corrected=float2(near)+shift;
        float d2=dot(corrected-uv,corrected-uv);
        if (!trace_finite(d2) || !(d2<=20.25f)) return false;
        uv=corrected;
    }
    int2 base=int2(floor(uv));
    float2 t=fract(uv);
    float sum=0;
    value=0;
    for (uint k=0;k<4;++k) {
        uint2 bit=uint2(k&1u,k>>1);
        int2 at=base+int2(bit);
        if (any(at<0) || any(at>=int2(size))) continue;
        uint2 q=uint2(at);
        uint2 old=signatures.read(q,slot).xy;
        if (any(labels.read(q,slot).xy!=id) || !same_path(tag,old.x) || old.y!=signature.y) continue;
        float4 h=float4(surfaces.read(q,slot));
        if (dot(h.xyz,surface.xyz)<.94f) continue;
        float3 onRay=film_axis(lens,float2(q)+.5f,size)*h.w;
        if (abs(dot(onRay-(world-lens.eye),surface.xyz))>.006f*h.w+.0002f) continue;
        float4 path=float4(endpoints.read(q,slot));
        if (abs(path.w-target.w)>.08f*(surface.w+target.w)) continue;
        float3 delta=path.xyz-target.xyz;
        float2 drift=float2(dot(jac.u,delta),dot(jac.v,delta))-(float2(q)-uv);
        if (any(jac.u!=0) && dot(drift,drift)>2.25f) continue;
        float2 w=select(1-t,t,bit!=0u);
        value+=w.x*w.y*float4(glossy.read(q,slot));
        sum+=w.x*w.y;
    }
    if (sum<.32f) return false;
    value/=sum;
    uint2 centerTap=uint2(clamp(int2(floor(uv+.5f)),int2(0),int2(size)-1));
    if (sum>.999f && cubic_support(labels,surfaces,signatures,slot,id,signature,
                                  float4(surface.xyz,float(surfaces.read(centerTap,slot).w)),uv,size))
        value=catmull_rom(glossy,slot,uv,value);
    return true;
}

struct Moments {
    float3 sum, square;
    float noise;
};
void include_sample(thread Moments &m,float4 a) {
    m.sum+=a.rgb;
    m.square+=a.rgb*a.rgb;
    m.noise+=a.w;
}
float3 sigma(Moments m,float n) {
    float3 mean=m.sum/n;
    return sqrt(max(float3(0),m.square/n-mean*mean));
}

// Store variance of the mean, not the population variance. Estimate it
// independently from path moments and the spread of the reprojected means.
// The local confidence interval constrains the history rather than the new
// sample: a newly revealed reflection is not clamped to its predecessor.
float4 combine(float4 now,Moments region,float samples,Moments history,float n,float gamma,float confidence) {
    if (n==0) return now;
    float3 mean=region.sum/samples;
    float3 radius=gamma*max(sigma(region,samples),.45f*sqrt(max(0.f,region.noise/samples)))+.0001f;
    float3 old=history.sum/n;
    float3 safe=clamp(old,mean-radius,mean+radius);
    float3 distance=abs(old-safe);
    float trust=confidence/(1+sq(lum(distance)/max(.0001f,lum(radius))));
    float mass=n*trust, inv=1/(1+mass);
    float3 color=(now.xyz+safe*mass)*inv;
    float histNoise=history.noise;
    include_sample(history,now);
    float3 deviation=sigma(history,n+1);
    float between=dot(deviation,deviation)/(3*n);
    float within=(now.w+histNoise*trust*trust)*inv*inv;
    return float4(clamp(color,0.f,65000.f),clamp(max(within,between*trust),0.f,65000.f));
}

// Estimate the disocclusion bound from the 9x9 ring WITHOUT the inner
// 3x3. A newborn firefly must not inflate its own sigma. Change luma, not
// hue, and scale the variance by the square of the same factor.
float4 history_fix(texture2d_array<half> light,texture2d_array<uint,access::read> labels,
                   uint slot,uint2 p,uint2 id,float4 now,float spp) {
    float y=lum(now.xyz);
    if (y<=0 || (id.x&0x80000000u) || (spp>1 && now.w<.16f*sq(y))) return now;
    int2 size=int2(light.get_width(),light.get_height());
    float n=0,mean=0,m2=0;
    [[unroll(1)]] for (int j=-4;j<=4;++j)
    for (int i=-4;i<=4;++i) {
        if (max(abs(j),abs(i))<=1) continue;
        int2 t=int2(p)+int2(i,j);
        if (any(t<0) || any(t>=size) || any(labels.read(uint2(t),slot).xy!=id)) continue;
        float v=lum(float3(light.read(uint2(t),slot).xyz));
        mean+=v;
        m2+=v*v;
        ++n;
    }
    if (n<12) return now;
    mean/=n;
    float sigma=sqrt(max(0.f,m2/n-sq(mean)));
    float scale=min(1.f,(mean+4*sigma+.003f)/y);
    return now*float4(float3(scale),scale*scale);
}

// Paired 9x9 ring scan sharing the single labels read when both channels need history_fix.
void history_fix_pair(texture2d_array<half> diffuse,texture2d_array<half> glossy,
                      texture2d_array<uint,access::read> labels,uint slot,uint2 p,uint2 id,
                      thread float4 &a,thread float4 &b,float spp) {
    if (id.x&0x80000000u) return;
    float ya=lum(a.xyz), yb=lum(b.xyz);
    bool doA=ya>0 && !(spp>1 && a.w<.16f*sq(ya));
    bool doB=yb>0 && !(spp>1 && b.w<.16f*sq(yb));
    if (!doA && !doB) return;
    if (!doB) { a=history_fix(diffuse,labels,slot,p,id,a,spp); return; }
    if (!doA) { b=history_fix(glossy,labels,slot,p,id,b,spp); return; }
    int2 size=int2(diffuse.get_width(),diffuse.get_height());
    float n=0,meanA=0,m2A=0,meanB=0,m2B=0;
    [[unroll(1)]] for (int j=-4;j<=4;++j)
    for (int i=-4;i<=4;++i) {
        if (max(abs(j),abs(i))<=1) continue;
        int2 t=int2(p)+int2(i,j);
        if (any(t<0) || any(t>=size) || any(labels.read(uint2(t),slot).xy!=id)) continue;
        float va=lum(float3(diffuse.read(uint2(t),slot).xyz));
        float vb=lum(float3(glossy.read(uint2(t),slot).xyz));
        meanA+=va; m2A+=va*va;
        meanB+=vb; m2B+=vb*vb;
        ++n;
    }
    if (n<12) return;
    meanA/=n; meanB/=n;
    float sa=min(1.f,(meanA+4*sqrt(max(0.f,m2A/n-sq(meanA)))+.003f)/ya);
    float sb=min(1.f,(meanB+4*sqrt(max(0.f,m2B/n-sq(meanB)))+.003f)/yb);
    a*=float4(float3(sa),sa*sa);
    b*=float4(float3(sb),sb*sb);
}

// Read sparse pinhole irradiance at the reprojected material point.
// Both packets use the same jittered lattice for this pair, so a static
// surface returns exactly the same value. Never interpolate across IDs.
float gradient_sample(texture2d_array<float,access::read> probes,
                      texture2d_array<uint,access::read> labels,
                      uint slot,uint tick,float2 xy,uint2 id) {
    uint2 size=uint2(labels.get_width(),labels.get_height());
    uint2 grid=uint2(probes.get_width(),probes.get_height());
    float2 q=(xy-float2(gradient_offset(tick)))/3.f;
    int2 at=int2(floor(q));
    float2 f=fract(q);
    float value=0, mass=0;
    for (uint k=0;k<4u;++k) {
        uint2 bit=uint2(k&1u,k>>1u);
        int2 cell=at+int2(bit);
        if (any(cell<0) || any(cell>=int2(grid))) continue;
        float2 u=select(1-f,f,bit!=0u);
        float w=u.x*u.y;
        if (w<=0) continue;
        uint2 sampleAt=gradient_pixel(uint2(cell),tick,size);
        if (any(labels.read(sampleAt,slot).xy!=id)) continue;
        value+=w*probes.read(uint2(cell),slot).x;
        mass+=w;
    }
    return mass>=.25f ? value/mass : -1.f;
}

// Compare the same light proposal on adjacent raw exposures. More distant
// samples may never jump over an intervening shadow.
float antilag(texture2d_array<float,access::read> reference,texture2d_array<float,access::read> replay,
              texture2d_array<uint,access::read> labels,uint newer,uint older,uint tick,
              float2 atNew,float2 atOld,uint2 id) {
    float old=gradient_sample(reference,labels,older,tick,atOld,id);
    float now=gradient_sample(replay,labels,newer,tick,atNew,id);
    if (min(old,now)<0) return 0;
    float gradient=abs(now-old)/max(.002f,max(old,now));
    return smoothstep(.30f,.85f,gradient);
}
kernel void svgf(constant Camera *cameras [[buffer(0)]],
                 device const Pose *poses [[buffer(1)]], constant uint2 &info [[buffer(2)]],
                 texture2d<float,access::read> points [[texture(0)]],
                 texture2d<float,access::read> motion [[texture(1)]],
                 texture2d_array<uint,access::read> labels [[texture(2)]],
                 texture2d_array<half,access::read> surfaces [[texture(3)]],
                 texture2d_array<half> diffuse [[texture(4)]],
                 texture2d_array<half> glossy [[texture(5)]],
                 texture2d<half,access::write> color [[texture(6)]],
                 texture2d<half,access::write> shine [[texture(7)]],
                 texture2d_array<float,access::read> endpoints [[texture(8)]],
                 texture2d_array<uint,access::read> signatures [[texture(9)]],
                 texture2d<float,access::read> glossyMotion [[texture(10)]],
                 texture2d_array<float,access::read> reference [[texture(11)]],
                 texture2d_array<float,access::read> replay [[texture(12)]],
                 uint2 p [[thread_position_in_grid]]) {
    uint here=info.x;
    float4 a=float4(diffuse.read(p,here)), b=float4(glossy.read(p,here));
    float4 v=motion.read(p), spec=glossyMotion.read(p);
    float spp=cameras[here].quality.x;
    uint2 id=labels.read(p,here).xy;
    if (!v.w) {
        history_fix_pair(diffuse,glossy,labels,here,p,id,a,b,spp);
        color.write(half4(a),p);
        shine.write(half4(b),p);
        return;
    }
    float2 size=float2(points.get_width(),points.get_height());
    float4 surface=float4(surfaces.read(p,here));
    uint2 signature=signatures.read(p,here).xy;
    uint tag=signature.x;
    bool primary=true, secondary=spec.w>0;
    float4 target=secondary ? float4(endpoints.read(p,here)) : float4(0);
    bool needJac=secondary && tag && spec.z==target.w;
    float3 dx=0, dy=0;
    Moments nearD={}, nearG={}, histD={}, histG={};
    float samplesD=0, samplesG=0, nd=0, ng=0;
    for (int j=-1;j<=1;++j)
    for (int i=-1;i<=1;++i) {
        if (!i && !j) {
            include_sample(nearD,a);
            samplesD++;
            include_sample(nearG,b);
            samplesG++;
            continue;
        }
        int2 at=int2(p)+int2(i,j);
        if (any(at<0) || any(at>=int2(size))) continue;
        uint2 q=uint2(at);
        if (any(labels.read(q,here).xy!=id)) continue;
        float4 h=float4(surfaces.read(q,here));
        if (dot(h.xyz,surface.xyz)<.86f || abs(surface.w-h.w)>.018f*surface.w) continue;
        include_sample(nearD,float4(diffuse.read(q,here)));
        samplesD++;
        // The current window bounds both sides of a reflected edge. Sample
        // identity is enforced on historical taps, not on this clamp extent.
        include_sample(nearG,float4(glossy.read(q,here)));
        samplesG++;
        if (needJac && abs(i)+abs(j)==1 && same_path(tag,signatures.read(q,here).x)) {
            float3 delta=float3(endpoints.read(q,here).xyz)-target.xyz;
            if (i) dx=delta*i; else dy=delta*j;
        }
    }
    float4 clock=cameras[here].temporal;
    ImageJacobian jac=needJac ? inverse_image(dx,dy) : ImageJacobian{};
    float3 d=(secondary && uint(clock.w)>1) ? normalize(film_axis(lens_at(cameras[here],.5f),float2(p)+.5f,size)) : float3(0);
    bool needPoint=secondary || uint(clock.w)>1;
    float3 point=needPoint ? points.read(p).xyz : float3(0);
    float trust=1;
    float2 atNew=float2(p);
    [[unroll(1)]] for (uint age=1;age<=uint(clock.w) && (primary || secondary);++age) {
        uint slot=(here+slots-age)%slots;
        Lens lens={};
        float3 world=float3(0);
        if (age>1 || secondary) {
            lens=lens_at(cameras[slot],.5f);
            world=primary_point(poses[slot*info.y+id.x],point);
        }
        float3 coord=age==1 ? float3(float2(p)+v.xy,v.z) : project_point(lens,world,size);
        float change=0;
        if (primary && in_frame(coord,size))
            change=antilag(reference,replay,labels,(slot+1u)%slots,slot,
                           uint(cameras[slot].temporal.x),atNew,coord.xy,id);
        if (change>=1.f) break;
        if (age==1) trust=1-change;
        else if (change>.5f) break;
        if (secondary) {
            float3 prediction=age==1 ? float3(float2(p)+spec.xy,spec.z) :
                virtual_pixel(poses,info,slot,id.x,signature.y,target.xyz,point,world,surface.xyz,d,spec.z,lens,size);
            float4 tap;
            secondary=reflected_tap(labels,surfaces,endpoints,signatures,glossy,slot,
                                    id,signature,surface,target,jac,lens,world,size,prediction,tap);
            if (secondary) { include_sample(histG,tap); ++ng; }
        }
        if (!primary) continue;
        primary=in_frame(coord,size) && (age<=8 || distance(coord.xy,float2(p))<=4.5f);
        if (!primary) continue;
        int2 base=int2(floor(coord.xy));
        float2 t=fract(coord.xy);
        float sum=0;
        float4 irradiance=0, g=0;
        // Validate every bilinear tap independently before interpolation.
        for (uint k=0;k<4;++k) {
            uint2 bit=uint2(k&1u,k>>1);
            int2 at=base+int2(bit);
            if (any(at<0) || any(at>=int2(size))) continue;
            uint2 q=uint2(at);
            if (any(labels.read(q,slot).xy!=id)) continue;
            float4 h=float4(surfaces.read(q,slot));
            if (abs(h.w-coord.z)>.0045f*coord.z+.0002f || dot(h.xyz,surface.xyz)<.91f) continue;
            float2 weight=select(1-t,t,bit!=0u);
            float w=weight.x*weight.y;
            irradiance+=w*float4(diffuse.read(q,slot));
            if (!tag) g+=w*float4(glossy.read(q,slot));
            sum+=w;
        }
        primary=sum>=.32f;
        if (!primary) continue;
        atNew=coord.xy;
        irradiance/=sum; g/=sum;
        if (sum>.999f && cubic_support(labels,surfaces,signatures,slot,id,uint2(0),
                                       float4(surface.xyz,coord.z),coord.xy,size)) {
            irradiance=catmull_rom(diffuse,slot,coord.xy,irradiance);
            if (!tag) g=catmull_rom(glossy,slot,coord.xy,g);
        }
        include_sample(histD,irradiance);
        ++nd;
        if (!tag) { include_sample(histG,g); ++ng; }
    }
    if (nd==0 && ng==0) history_fix_pair(diffuse,glossy,labels,here,p,id,a,b,spp);
    else if (nd==0) a=history_fix(diffuse,labels,here,p,id,a,spp);
    else if (ng==0) b=history_fix(glossy,labels,here,p,id,b,spp);
    color.write(half4(combine(a,nearD,max(1.f,samplesD),histD,nd,clock.z,trust)),p);
    shine.write(half4(combine(b,nearG,max(1.f,samplesG),histG,ng,clock.z,trust*(tag ? spec.w : 1.f))),p);
}
