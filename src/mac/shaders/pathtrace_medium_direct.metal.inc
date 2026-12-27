// Next-event estimation for heterogeneous media. Without it a scattering
// event finds the sun or a lamp only when its phase sample happens to hit it.
#if !BS_SURFACE_ONLY
// Clear glass that lets shadow rays through bends the bounce that follows, so only the lights no bounce
// can find are sampled from inside it: a point, or a sun without a disk.
PhaseLobe phase_lobe(device const HeteroMedium &m,device const Object &box,float3 d) {
    uint flags=m.meta.w;
    return PhaseLobe{d,clamp(m.sigma_a_base_g.w,-.99f,.99f),min(float((flags>>16u)&255u)/255.f,.99f),
                     float((flags>>8u)&255u)/255.f,0.f,box.medium.w!=1.f && has_transparent_shadows(box)};
}
float3 phase_sample(PhaseLobe m,float3 u) {
    return phase_direction(m.d,u.z<m.share ? -m.back : m.g,u.xy);
}
// One straight stretch through a volume. Delta tracking decides where the path scatters, if it does.
// A stretch the eye looks along also gathers: it walks on to the far side and keeps one collision,
// picked in proportion to the light it scatters on, to stand for all of them. Every path then reports
// how much haze it crossed, instead of a few reporting all of it.
struct Stretch {
    float stop;             // metres to the scattering event, or -1 when the path gets through
    float3 tr, part;        // the gather's own transmittance, and the colour of the kept collision
    float sum, at;          // how much light all of them scatter on, and where the kept one lies
    float3 lost, glow;      // swallowed and given off on the way, kept apart when haze lies in front
    float mid, heft;        // where on average, times how much
};
constant float kGatherCollisions=16.f;
Stretch walk_medium(device const MapBank &bank,device const HeteroMedium &m,float3 lo,float3 ld,float reach,uint key,
                    bool gather,bool terminal,bool apart,float3 share,thread float3 &weight,
                    thread float3 &diffuse,thread float3 &glossy) {
    Stretch w={-1.f,weight,float3(0),0.f,0.f,float3(0),float3(0),0.f,0.f};
    uint steps=m.meta.y;
    MediumDDA d=medium_dda(bank,m,lo,ld,reach,steps);
    float faint=1e-3f*peak(weight);
    // Thin haze collides too rarely to gather from. Oversample only occupied bricks.
    float floorRate=gather ? min(kGatherCollisions/max(reach,1e-4f),d.budget) : 0.f;
    for (uint i=0u;i<steps;++i) {
        if (!medium_collision(d,bank,m,reach,floorRate,m.emit_color_scale.w>0.f,key)) break;
        float t=d.t, maj=d.rate;
        HeteroSample h=hetero_sample(bank,m,lo+t*ld);
        if (gather) {
            float3 part=w.tr*(h.s/maj);
            float amount=peak(part);
            if (amount>0.f) {
                key=hash32(key+0x2545f491u);
                w.sum+=amount;
                if ((float(key>>9)+0.5f)*0x1p-23f*w.sum<amount) { w.part=part/amount; w.at=t; }
            }
            w.tr*=max(1.f-(h.s+h.a)/maj,0.f);
            if (w.stop>=0.f) {
                // Past the event only the gather goes on. Roulette ends it without losing light.
                if (peak(w.tr)<=faint) {
                    key=hash32(key+0x6a09e667u);
                    if ((key>>31)!=0u) break;
                    w.tr*=2.f;
                }
                continue;
            }
        }
        float3 glow=weight*(h.e/maj);
        if (apart) { w.glow+=glow; w.mid+=t*peak(glow); w.heft+=peak(glow); }
        else { diffuse+=glow*share; glossy+=glow*(1-share); }
        if (!terminal) {
            key=hash32(key+0x85ebca6bu);
            if ((float(key>>9)+0.5f)*0x1p-23f<saturate(h.s/maj)) {
                w.stop=t;
                if (gather) continue;
                break;
            }
        }
        // A null event implies h.s < maj. An absolute epsilon in this
        // denominator would under-absorb in a very thin brick.
        float3 keep=max(1.f-(terminal ? (h.s+h.a)/maj : h.a/(maj-h.s)),0.f);
        if (apart) {
            float3 gone=weight*(1.f-keep);
            w.lost+=gone; w.mid+=t*peak(gone); w.heft+=peak(gone);
        }
        weight*=keep;
        if (peak(weight)<=0.f) break;
    }
    return w;
}
// The key light is integrated on its own, like solar() on a surface. One more
// emitter or the dome is weighted against the phase sample that follows.
float3 medium_direct(World scene,device const Object *objects,device const MapBank &bank,constant Camera &cam,
                     Dome env,device const float *cdf,float3 p,PhaseLobe m,float3 u,float time,uint2 airKey,
                     ThermalGrid hot,constant CryoSet &cold) {
    float3 sum=0;
    if (key_light(cam) && (!m.sealed || objects[uint(cam.tuning.w)-1].cone.x>=1.f)) {
        device const Object &sun=objects[uint(cam.tuning.w)-1];
        float3 l=cone_direction(-sun.z.xyz,1-sun.cone.x,u.xy);
        float3 tau=visibility(scene,objects,bank,p,l,1e5f,time)*transmittance(cam,p,l,cam.air.w,airKey+2);
        if (has_thermal && !is_null_texture(hot)) tau*=thermal_shadow_all(bank,hot,cam,p,l,1e5f,time,uniform01(airKey.x));
        if (has_cryo && cold.lo.w>0) tau*=exp(-cryo_tau(cold,p,l,1e5f));
        sum=tau*sun.emit.rgb*(phase_value(m,l)*2/(1+sun.cone.x));
    }
    if (!(runtime_features ? cam.limits.y>0 || cam.env.w>0 : has_lights || has_dome)) return sum;
    Direct pick=proposal(objects,bank,cam,env,cdf,p,float3(0),m,u,false);
    if (pick.f.pdf<=0 || (m.sealed && !pick.alone)) return sum;
    float3 tau=visibility(scene,objects,bank,p,pick.dir,pick.distance,time,0,pick.ignore,clear_shadows(cam));
    if (peak(tau)<=0) return sum;
    if (pick.star>=0) tau*=photosphere_T(objects[pick.star],cam,p,pick.dir,pick.distance,airKey+4);
    tau*=transmittance(cam,p,pick.dir,pick.distance,airKey+3);
    if (has_thermal && !is_null_texture(hot))
        tau*=thermal_shadow_all(bank,hot,cam,p,pick.dir,pick.distance,time,uniform01(airKey.x^0x13af7u));
    if (has_cryo && cold.lo.w>0) tau*=exp(-cryo_tau(cold,p,pick.dir,pick.distance));
    return sum+tau*pick.f.diffuse;
}
#endif
