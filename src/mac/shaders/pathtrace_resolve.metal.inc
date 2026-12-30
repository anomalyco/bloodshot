#include <metal_stdlib>
using namespace metal;

float lum(float3 c) { return dot(c,float3(.2126f,.7152f,.0722f)); }
float sq(float x) { return x*x; }
float radiance_stop(float4 a, float4 b, float scale) {
    float noise=sqrt(max(0.f,a.w)+max(0.f,b.w));
    float3 delta=a.xyz-b.xyz;
    float edge=sqrt(dot(delta,delta)/3);
    float guide=max(0.f,.5f*(lum(a.xyz)+lum(b.xyz)));
    return exp2(-edge/(.0012f+.055f*guide+scale*noise));
}

// A reflected lobe at distance h subtends a world-space footprint h*tan.
// Alpha is the squared perceptual roughness. Clamp before the variance
// term: a strong contact edge is not permission to borrow a distant image.
float cone_weight(uint2 p,uint2 q,float z,float depth,int2 end,float pitch,float h,float rough) {
    if (pitch<=0 || all(p==q) || h<=0 || rough<0) return 1;
    constexpr float fraction=.95f;
    float alpha=sq(rough);
    float tangent=alpha*sqrt(fraction/(1-fraction));
    float2 center=.5f*float2(end);
    float2 dp=((float2(p)-center)*z-(float2(q)-center)*depth)*pitch;
    float distance2=dot(dp,dp)+sq(z-depth);
    // The spatial kernel already weights the taps. Only feather its
    // intersection with the outer quarter of the physical lobe. An extra
    // screen-space Gaussian here loses distant detail to sampling noise.
    float radius2=sq(h*tangent);
    if (distance2>=radius2) return 0;
    return 1-smoothstep(.5625f,1.f,distance2/radius2);
}
// One pupil can see several materials through one pixel. There is no
// unique first-hit surface here: an ID test leaves raw sample noise and
// filtering the demodulated light across the split creates coloured rims.
// Compare *exposed* radiance, scaled by the error of the two means. Allow
// a small spatial footprint, even when two samples chose different IDs.
float4 exposed(float4 d,float4 k,float3 tint) {
    float3 diffuse=d.rgb*tint;
    float scale=lum(diffuse)/max(.00001f,lum(d.rgb));
    return float4(diffuse+k.rgb,d.w*scale*scale+k.w);
}
// Albedo is an average over the same subpixel, lens and shutter samples.
// Even a very noisy reflection does not change that coverage estimate.
// For a pigment channel in [0,1], E[x²] <= E[x]; use that bound on the
// error of its mean rather than picking a colour or depth threshold.
// The strongest channel is sufficient; RGB estimates are correlated.
float coverage_error(float3 p,float3 q,float n) {
    float3 a=saturate(p), b=saturate(q), d=a-b;
    float3 e=(n-1)*d*d/max(a*(1-a)+b*(1-b),1e-6f);
    return max(e.x,max(e.y,e.z));
}
// Reconstruct in exposed light where a pixel sees two surfaces. Albedo
// demodulation stays on the surfaces. A tight optical footprint integrates
// a moving edge; a wider, variance-weighted lobe works inside that edge.
// A hard rejection would lock in a noisy centre ray. Keep the central
// pixel's area finite, including when the variance estimate is zero.
float3 aperture_filter(texture2d<half,access::read> diffuse,
                       texture2d<half,access::read> glossy,
                       texture2d<half,access::read> pigment,
                       uint2 p,int2 lo,int2 end,float4 center,float blur,float2 line,float3 tint,float samples) {
    float3 sum=center.rgb, detail=center.rgb;
    float mass=1, support=1;
    float floor=sq(.003f+.038f*lum(center.rgb));
    int radius=dot(line,line)>.04f ? 4 : 2;
    for (int j=-radius;j<=radius;++j)
    for (int i=-radius;i<=radius;++i) {
        if (i==0 && j==0) continue;
        uint2 q=uint2(clamp(int2(p)+int2(i,j),lo,end));
        float3 a=float3(pigment.read(q).xyz);
        float4 sample=exposed(float4(diffuse.read(q)),float4(glossy.read(q)),a);
        float3 delta=sample.rgb-center.rgb;
        float var=sample.w+center.w;
        float signal=max(0.f,dot(delta,delta)/3-1.3f*var);
        float range=exp2(-signal/(floor+3.2f*var));
        float r2=float(i*i+j*j);
        float sensor=exp2(-mix(3.65f,1.51f,blur)*r2);
        float lobe;
        if (radius>2) {
            // Project onto the local line without recovering its angle.
            // Long, narrow support only where the shutter saw coherent
            // strands. The same variance test protects silhouettes.
            float along=.5f*(r2+dot(line,float2(i*i-j*j,2*i*j)));
            lobe=exp2(-.12f*along-1.85f*max(0.f,r2-along));
        } else {
            lobe=exp2(-mix(.80f,.52f,blur)*r2);
        }
        float trust=clamp(sqrt((center.w+floor)/(sample.w+floor)),.67f,1.45f);
        float weight=mix(sensor,lobe*trust,range);
        sum+=sample.rgb*weight;
        mass+=weight;
        if (samples>1) {
            float z2=max(signal/(floor+var),coverage_error(tint,a,samples));
            float reliable=weight*exp(-.5f*z2);
            detail+=sample.rgb*reliable;
            support+=reliable;
        }
    }
    if (samples<=1) return sum/mass;
    // The original optical estimate has wider support. Give it a vote
    // only for the noise fraction of the centre's measured error. When
    // a narrow feature loses all its neighbours a noisy centre can no
    // longer outvote the whole footprint; a stable glint stands alone.
    float3 optical=sum/mass;
    float noisy=center.w/(center.w+floor);
    return (detail/support+noisy*optical)/(1+noisy);
}
// Estimate a glossy tap in the centre material's units. Keep radiance
// premultiplied between passes so mixed coverage and the cone test retain
// their physical units. A floor bounds division near a black conductor.
float4 retint(float4 light,float3 centre,float3 tap) {
    float3 rgb=light.rgb*(max(.012f,centre)/max(.012f,tap));
    return float4(rgb,light.w*sq(lum(rgb)/max(1e-8f,lum(light.rgb))));
}
// Weighted local linear regression in the two tangent slopes and GGX
// roughness. Estimate the incident light at the centre material, preserving
// mapped changes in the highlight that albedo demodulation cannot explain.
struct GlossFit {
    float3 centre,low,high;
    float3x3 xx,yx;
    float mass2;
};
float3x3 outer3(float3 x,float3 y) {
    return float3x3(x*y.x,x*y.y,x*y.z);
}
void observe(thread GlossFit &f,float3 x,float3 rgb,float w) {
    f.centre+=w*x;
    f.xx+=outer3(w*x,x);
    f.yx+=outer3(w*rgb,x);
    f.mass2+=w*w;
    f.low=min(f.low,rgb);
    f.high=max(f.high,rgb);
}
float3 predict(GlossFit f,float4 l,float mass) {
    float3 mu=f.centre/mass;
    // Signal prior: order-one change over a lobe width. The ridge grows
    // with the relative variance of the local estimate. At a constant
    // material the correction is identically zero.
    float ridge=.00003f+.12f*l.w/sq(.002f+lum(l.rgb));
    float3x3 C=f.xx*(1.f/mass)-outer3(mu,mu)+float3x3(ridge);
    float3 a=cross(C[1],C[2]);
    float det=dot(a,C[0]);
    if (det<1e-13f || sq(mass)<2*f.mass2) return l.rgb;
    float3 z=float3(dot(a,mu),dot(cross(C[2],C[0]),mu),dot(cross(C[0],C[1]),mu))/det;
    return clamp(l.rgb-(f.yx*(1.f/mass)-outer3(l.rgb,mu))*z,f.low,f.high);
}
// Bit-level finiteness stays intact under MTLMathModeFast (unlike isfinite()).
// Zero all three channels on any NaN lane, saturate +Inf to 65000, and scale
// finite RGB uniformly when peak > 65000 so HDR hue stays intact (<= 65000 exact).
inline bool air_fin1(float v) { return (as_type<uint>(v)&0x7fffffffu)<0x7f800000u; }
inline float3 air_pos3(float3 v) {
    uint3 b=as_type<uint3>(v);
    if (any((b&0x7fffffffu)>0x7f800000u)) return float3(0.f);
    bool3 posInf=(b==0x7f800000u);
    float3 c=select(max(v,0.f),float3(0.f),b>=0x80000000u);
    if (any(posInf)) return select(min(c,65000.f),float3(65000.f),posInf);
    float hi=max(c.x,max(c.y,c.z));
    return hi>65000.f ? min(c*(65000.f/hi),65000.f) : c;
}
inline float4 resolve_clamp(float4 v) {
    uint bw=as_type<uint>(v.w);
    float w=((bw&0x7fffffffu)>0x7f800000u || bw>=0x80000000u) ? 0.f : (bw==0x7f800000u ? 65000.f : min(v.w,65000.f));
    return float4(air_pos3(v.rgb),w);
}
// Each channel carries its variance of the mean in alpha. The diffuse
// lobe is demodulated by pigment once and restored at the final write.
kernel void atrous(texture2d<half,access::read> src [[texture(0)]],
                   texture2d<half,access::read> geo [[texture(1)]],
                   texture2d<half,access::read> albedo [[texture(2)]],
                   texture2d<half,access::write> dst [[texture(3)]],
                   texture2d<half,access::read> spec [[texture(4)]],
                   texture2d<half,access::write> specOut [[texture(5)]],
                   texture2d<half,access::read> front [[texture(6)]],
                   texture2d<uint,access::read> labels [[texture(7)]],
                   texture2d<float,access::read> hitDistance [[texture(8)]],
                   texture2d<half,access::read> fresnel [[texture(9)]],
                   constant float *settings [[buffer(0)]], uint2 p [[thread_position_in_grid]]) {
    float4 tuning=float4(settings[0],settings[1],settings[2],settings[3]);
    bool temporal=settings[4]>0;
    // One path has no variance estimate. A radiance stop would classify
    // every noisy shadow sample as a real edge. Guide the first octaves
    // with instance, normal, depth and pigment instead.
    bool draft=settings[12]>0;
    int2 lo=int2(settings[13],settings[14]);
    int2 hi=int2(settings[15],settings[16]);
    uint2 origin=uint2(settings[17],settings[18]);
    int2 end=int2(settings[19],settings[20]);
    p+=uint2(lo);
    if (int(p.x)>hi.x || int(p.y)>hi.y) return;
    uint2 id=labels.read(p).xy;
    uint pass=uint(tuning.x);
    int step=1<<pass;
    float4 g=float4(geo.read(p)), a=float4(albedo.read(p));
    float4 c=float4(src.read(p)), k=float4(spec.read(p));
    float hit=hitDistance.read(p).x;
    bool hasFront=settings[11]>0 && !is_null_texture(front);
    bool glass=a.w<0;
    bool split=glass && hasFront;
    bool keep=pass>=(split ? 4u : glass ? 2u : 5u) || a.w<-.99f;
    bool edge=(id.x&0x80000000u)!=0;
    bool last=pass+1==uint(tuning.y);
    float radiusPx=settings[7]*abs(1/max(.0001f,g.w)-settings[8]);
    float blur=smoothstep(.45f,2.4f,radiusPx);
    bool fiber=!temporal && g.z< -1.25f;
    bool pureMiss=!temporal && settings[10]==0 && all(id==uint2(~0u));
    if (last && settings[6]>0 && !pureMiss && (fiber || edge || (glass && !split) || blur>0)) {
        float4 light=exposed(c,k,a.rgb);
        float3 clean=aperture_filter(src,spec,albedo,p,lo,hi,light,blur,fiber ? g.xy : float2(0),
                                     a.rgb,fiber ? 0.f : settings[9]);
        float3 direct=hasFront ? float3(front.read(p).rgb) : float3(0);
        dst.write(half4(resolve_clamp(float4(mix(light.rgb,clean,settings[6]*(fiber || edge || glass ? 1.f : blur))+direct,light.w))),p);
        return;
    }
    bool studio=settings[10]>0;
    float3 f0=studio ? float3(fresnel.read(p).rgb) : float3(1);
    bool pair=(temporal || studio) && edge && id.y!=~0u && id.x!=~0u;
    bool quiet=temporal && (c.w+k.w)<sq(.012f*lum(c.xyz+k.xyz)+.0001f);
    // The two placements and subpixel coverage select taps along a seam.
    // Never carry these mixed pixels between frames or into either face.
    bool glossy=temporal && (pair || a.w<.27f);
    int radius=pair ? 4 : temporal && !glossy ? 1 : 2;
    if (quiet || (edge && !pair)) radius=0;
    float3 sum=0, shine=0;
    bool fit=!draft && studio && !edge && !glass && !keep;
    // The subpixel normal variance broadens the directional footprint.
    float slope=fit ? float(fresnel.read(p).w) : 0;
    float alpha=sqrt(sq(max(.008f,a.w*a.w))+.4f*sq(slope));
    // Fit the slopes on contiguous samples before decimation. A short
    // window can miss the tangent on a curved mirror; on a textured
    // conductor the extra observations constrain the material response.
    bool dense=fit && pass==0;
    if (dense) radius=4;
    float3 t=0, v=0;
    GlossFit model={};
    if (fit) {
        float3 n=normalize(g.xyz);
        t=normalize(cross(abs(n.y)<.99f ? float3(0,1,0) : float3(1,0,0),n));
        v=cross(n,t);
        model.low=k.rgb;
        model.high=k.rgb;
    }
    float2 norm=0, var=0;
    for (int j=-radius;j<=radius;++j)
    for (int i=-radius;i<=radius;++i) {
        uint2 q=uint2(clamp(int2(p)+int2(i,j)*step,lo,hi));
        uint2 qid=labels.read(q).xy;
        float e=0;
        if (pair) {
            if (qid.x!=id.x || (qid.y>>8)!=(id.y>>8)) continue;
            float delta=float(qid.y&255u)-float(id.y&255u);
            e=sq(delta*(1.f/24.f));
        } else if (any(qid!=id)) continue;
        float4 h=float4(geo.read(q)), b=float4(albedo.read(q));
        float3 dn=h.xyz-g.xyz, da=a.xyz-b.xyz;
        float dz=abs(h.w-g.w)/max(.0001f,tuning.w*step*min(g.w,h.w));
        float dr=abs(a.w-b.w);
        e+=dot(dn,dn)/sq(tuning.z)+dz+5*dot(da,da)+3*dr;
        float r2=float(i*i+j*j);
        if (pair) e+=.053f*r2;
        else if (dense) e+=.125f*r2;
        else if (temporal && glass) e+=.22f*r2;
        else if (glossy) e+=.25f*r2+dot(dn,dn)/sq(.055f);
        else e-=(i==0 ? 2.5849625f : abs(i)==1 ? 2.f : 0.f)+(j==0 ? 2.5849625f : abs(j)==1 ? 2.f : 0.f);
        if (e>13.2877124f) continue;
        float w=exp2(-e);
        float4 d=float4(src.read(q)), s=float4(spec.read(q));
        if (studio && !edge && !glass) s=retint(s,f0,float3(fresnel.read(q).rgb));
        // Weight solely by the geometric/spatial kernel and symmetric
        // pair-variance stop. Dividing taps by unfiltered 1 / (1 + k*sqrt(v))
        // correlates with the sample mean on skewed Monte Carlo estimates and
        // compounds darkening across octaves; firefly_limit Winsorizes spikes
        // before filtering.
        float wd=draft ? w : w*radiance_stop(c,d,2.35f);
        // Once the dense pass has estimated the local lobe, reject
        // changes in illumination more strongly at the wider octaves.
        float stop=studio ? (pair ? 4.f : pass ? 1.75f : 3.25f) :
                   temporal ? (glossy ? 3.7f : 2.3f) : split ? 5.2f : glass ? 1.95f : 2.15f;
        float ws=keep ? 0.f : draft ? w : w*radiance_stop(k,s,stop);
        if (!draft && !edge && !glass && !keep)
            ws*=cone_weight(p+origin,q+origin,g.w,h.w,end,settings[5],hit,a.w);
        if (fit) {
            float3 x=float3(dot(t,dn)/alpha,dot(v,dn)/alpha,2*(b.w-a.w)/max(a.w,.06f));
            ws*=exp2(-dot(x,x));
            observe(model,x,s.rgb,ws);
        }
        sum+=wd*d.rgb;
        shine+=ws*s.rgb;
        norm+=float2(wd,ws);
        var+=float2(wd*wd*d.w,ws*ws*s.w);
    }
    float4 diff=float4(sum/norm.x,var.x/sq(norm.x));
    float4 gloss=keep ? k : float4(shine/norm.y,var.y/sq(norm.y));
    if (fit) gloss.rgb=predict(model,gloss,norm.y);
    // A refracted image has edges absent from the first-hit G-buffer.
    // Limit the second octave there; favour the short footprint.
    if (glass && pass==1) gloss=mix(k,gloss,.48f+.5f*saturate(sqrt(k.w)/max(.001f,lum(k.xyz))));
    if (split && pass==2) {
        float noise=sqrt(k.w)/max(.003f,lum(k.xyz));
        gloss=mix(k,gloss,.81f*smoothstep(.09f,.58f,noise));
    }
    if (last) {
        float3 highlight=hasFront ? float3(front.read(p).rgb) : float3(0);
        // Resolve the sampled penumbra within one pixel. Never mix it with
        // the wide diffuse kernel, the sky behind a bar or the glass front.
        if (!studio && !edge && hasFront && a.w>=0 && pass>0) {
            float mass=4;
            float3 sum=highlight*mass;
            for (int y=-1;y<=1;++y)
            for (int x=-1;x<=1;++x) {
                if (!x && !y) continue;
                uint2 q=uint2(clamp(int2(p)+int2(x,y),lo,hi));
                if (any(labels.read(q).xy!=id)) continue;
                float4 h=float4(geo.read(q));
                float3 dn=h.xyz-g.xyz;
                float w=exp2(-20*dot(dn,dn)-abs(h.w-g.w)/max(.001f,g.w*.009f));
                w*=x*y==0 ? 2.f : 1.f;
                sum+=float3(front.read(q).rgb)*w;
                mass+=w;
            }
            highlight=sum/mass;
        }
        dst.write(half4(resolve_clamp(float4(a.rgb*diff.rgb+gloss.rgb+highlight,diff.w+gloss.w))),p);
    } else {
        dst.write(half4(resolve_clamp(diff)),p);
        specOut.write(half4(resolve_clamp(gloss)),p);
    }
}

// Cross-bilateral upsample. Air belongs in front of (and only up to)
// the first interface. Never interpolate a long shaft through a foreground edge.
kernel void composite_air(texture2d<half,access::read> src [[texture(0)]],
                          texture2d<half,access::read> geo [[texture(1)]],
                          texture2d<half,access::read> fog [[texture(2)]],
                          texture2d<half,access::write> dst [[texture(3)]],
                          texture2d<half,access::read_write> volume [[texture(4)]],
                          texture2d<half,access::read_write> sky [[texture(5)]],
                          texture2d<half,access::read_write> transmission [[texture(6)]],
                          uint2 p [[thread_position_in_grid]]) {
    if (p.x>=dst.get_width() || p.y>=dst.get_height()) return;
    int2 end=int2(fog.get_width()-1,fog.get_height()-1);
    float z=float(geo.read(p).w);
    if (!air_fin1(z) || z<0.f) z=0.f;
    float invZ=1.f/max(.001f,.033f*z);
    float4 sum=0;
    float norm=0;
    for (int y=-2;y<=2;++y)
    for (int x=-2;x<=2;++x) {
        uint2 q=uint2(clamp(int2(p/2u)+int2(x,y),int2(0),end));
        float depth=float(geo.read(2*q).w);
        float4 s=float4(fog.read(q));
        if (!air_fin1(depth) || !all((as_type<uint4>(s)&0x7fffffffu)<0x7f800000u)) continue;
        float2 d=float2(q)-.5f*float2(p);
        float w=exp2(-.34f*dot(d,d)-min(20.f,abs(z-depth)*invZ));
        sum+=w*s;
        norm+=w;
    }
    float4 air=norm>0.f ? sum/norm : float4(0.f,0.f,0.f,1.f);
    air=float4(air_pos3(air.rgb),air_fin1(air.w) ? clamp(air.w,0.f,1.f) : 1.f);
    if (!is_null_texture(volume)) volume.write(half4(half3(air_pos3(air.rgb+air.w*air_pos3(float3(volume.read(p).rgb)))),1),p);
    if (!is_null_texture(sky)) sky.write(half4(half3(air_pos3(air.w*air_pos3(float3(sky.read(p).rgb)))),1),p);
    if (!is_null_texture(transmission)) transmission.write(half4(half3(air_pos3(air.w*air_pos3(float3(transmission.read(p).rgb)))),1),p);
    float4 plate=float4(src.read(p));
    float3 lit=air_pos3(air.rgb+air.w*air_pos3(plate.rgb));
    float alpha=air_fin1(plate.w) ? clamp(plate.w,0.f,65000.f) : 0.f;
    dst.write(half4(half3(lit),half(alpha)),p);
}

// Separable joint bilateral. Depth prevents a bright distant shaft leaking
// through a column. Use transmittance rather than noisy colour as the range
// guide so the brightest isolated light samples do not protect themselves.
kernel void soften_air(texture2d<half,access::read> src [[texture(0)]],
                       texture2d<half,access::read> geo [[texture(1)]],
                       texture2d<half,access::write> dst [[texture(2)]],
                       constant int2 &axis [[buffer(0)]],uint2 p [[thread_position_in_grid]]) {
    if (p.x>=dst.get_width() || p.y>=dst.get_height()) return;
    int2 end=int2(src.get_width()-1,src.get_height()-1);
    float z=float(geo.read(2*p).w), tr=float(src.read(p).w);
    if (!air_fin1(z) || z<0.f) z=0.f;
    if (!air_fin1(tr)) tr=1.f;
    float4 sum=0;
    float norm=0;
    for (int i=-6;i<=6;++i) {
        uint2 q=uint2(clamp(int2(p)+i*axis,int2(0),end));
        float depth=float(geo.read(2*q).w);
        float4 s=float4(src.read(q));
        if (!air_fin1(depth) || !all((as_type<uint4>(s)&0x7fffffffu)<0x7f800000u)) continue;
        float w=exp2(-.076f*i*i-min(32.f,abs(depth-z)/max(.0001f,.042f*z)+25*sq(s.w-tr)));
        sum+=w*s;
        norm+=w;
    }
    float4 out=norm>0.f ? sum/norm : float4(0.f,0.f,0.f,1.f);
    dst.write(half4(half3(air_pos3(out.rgb)),half(air_fin1(out.w) ? clamp(out.w,0.f,1.f) : 1.f)),p);
}
