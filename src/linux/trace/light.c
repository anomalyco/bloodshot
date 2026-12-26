#include "air.h"
#include "aperture.h"
#include "stellar.h"
#include "fire.h"
#include "reservoir.h"

V pt_escaped_direct(const World *w,V d,float pdf) {
  V sky=rgb(0);
  if (w->dome) {
    float p;
    V e=pt_env(w,d,&p);
    sky+=e*(pdf>0 ? mis(pdf,p) : 1);
  }
  for (unsigned j=0;j<w->light_count;j++) {
    const Object *o=&w->objects[w->lights[j]];
    const Material *m=&o->m;
    float k=m->cone.x;
    if (m->finish.w!=6 || k>=1 || -dot(d,m->z.xyz)<k) continue;
    float p=(1-w->env_p)*o->pmf/(TAU*(1-k));
    sky+=m->emit.xyz*((pdf>0 ? mis(pdf,p) : 1)/(PI*(1-k)*(1+k)));
  }
  return sky;
}
V pt_escaped(const World *w,V d,float pdf,const float *bg) {
  const float *c=w->c;
  V sky=bg ? load3(bg) : load3(c+BS_CAM_SKY_R);
  if (!bg && (c[BS_CAM_ZENITH_R] || c[BS_CAM_ZENITH_G] || c[BS_CAM_ZENITH_B]))
    sky+=load3(c+BS_CAM_ZENITH_R)*powf(sat(d.y),c[BS_CAM_DOME_POWER]);
  if (!bg && w->dome) {
    float p;
    V e=pt_env(w,d,&p);
    sky+=e*(pdf>0 ? mis(pdf,p) : 1);
  }
  for (unsigned j=0;j<w->light_count;j++) {
    const Object *o=&w->objects[w->lights[j]];
    const Material *m=&o->m;
    float k=m->cone.x;
    if (m->finish.w!=6 || k>=1 || -dot(d,m->z.xyz)<k) continue;
    float p=(1-w->env_p)*o->pmf/(TAU*(1-k));
    sky+=m->emit.xyz*((pdf>0 ? mis(pdf,p) : 1)/(PI*(1-k)*(1+k)));
  }
  return sky;
}
V pt_emitted(const World *w,const Object *o,V p,V outgoing) {
  const Material *m=&o->m;
  if (m->finish.w==5) {
    float z=dot(m->z.xyz,outgoing);
    if (z<=m->cone.y) return rgb(0);
    float beam=smooth(m->cone.y,m->cone.x,z);
    float x=dot(unit(m->x.xyz),outgoing)/z,y=dot(unit(m->y.xyz),outgoing)/z;
    if (m->cone.z>0) beam*=1-smooth(m->cone.z-.012f,m->cone.z,fabsf(x));
    if (m->cone.w>0) beam*=1-smooth(m->cone.w-.012f,m->cone.w,fabsf(y));
    if (m->lamp.y) {
      float radius=sqrtf(1-sq(m->cone.y))/m->cone.y;
      V2 uv=.5f+(V2){x,-y}*(.5f/radius),none={0};
      beam*=pt_tex(w->maps,m->lamp.y,false,uv,none,none).x;
    }
    return m->emit.xyz*beam;
  }
  if (m->finish.w==3 || m->finish.w==7) {
    V q=project(o->dual,p-m->origin.xyz);
    return m->emit.xyz*sq(cosf(PI*q.x)*cosf(PI*q.y));
  }
  if (m->finish.w==4) return pt_continuum(m,unit(p-m->origin.xyz),outgoing);
  return m->emit.xyz;
}
static float uniform_pdf(const World *w,const Object *o,V d,float dist) {
  return (1-w->env_p)*o->pmf*sq(dist)/hi(1.e-15f,fabsf(dot(d,o->m.z.xyz))*o->area);
}
static float mesh_face(const World *w,const Object *o,uint32_t tri,float time,V *a,V *b,V *c,V *n) {
  const Mesh *ms=&w->bank->meshes[o->mesh];
  Span span=ms->span;
  const float *v=ms->posed ? ms->posed : w->bank->vertices+8*span.start;
  const uint32_t *ix=w->bank->indices+span.index+3*tri;
  Pose pose=at_time(o,time);
  *a=point(pose,vertex(v+8*ix[0],span.count,time));
  *b=point(pose,vertex(v+8*ix[1],span.count,time));
  *c=point(pose,vertex(v+8*ix[2],span.count,time));
  V cr=cross(*b-*a,*c-*a);
  float area=.5f*norm(cr);
  *n=area>1.e-20f ? cr/(2.f*area) : rgb(0);
  return area;
}
float pt_light_pdf(const World *w,const Object *o,Ray r,float dist,uint32_t tri,float time) {
  if (o->m.finish.w==BS_DRAW_INSTANCE) {
    if (o->pmf<=0 || !o->tri_cdf || tri>=o->tri_count) return 0;
    float weight=o->tri_cdf[tri]-(tri ? o->tri_cdf[tri-1] : 0.f);
    V a,b,c,n;
    float area=mesh_face(w,o,tri,time,&a,&b,&c,&n);
    float cosine=fabsf(dot(r.d,n));
    if (weight<=0 || area<=1.e-20f || cosine<=1.e-6f) return 0;
    return (1-w->env_p)*o->pmf*(weight/area)*sq(dist)/cosine;
  }
  return uniform_pdf(w,o,r.d,dist)*portal_density(o,r.o,r.d*dist);
}
static const Object *emitter(const World *w,float select) {
  unsigned left=0,right=w->light_count-1;
  while (left<right) {
    unsigned mid=(left+right)/2;
    if (w->objects[w->lights[mid]].cdf>select) right=mid; else left=mid+1;
  }
  return w->objects+w->lights[left];
}
static Source panel(const World *w,const Object *o,V p,float a,float b,V *at) {
  Source light={.specular_scale=1};
  float density=1;
  *at=portal_draw(o,p,a,b,&density);
  V d=*at-p;
  light.length=norm(d);
  if (light.length<1.e-8f) return light;
  light.direction=d/light.length;
  light.pdf=uniform_pdf(w,o,light.direction,light.length)*density;
  light.radiance=o->m.emit.xyz;
  return light;
}
static Source mesh(const World *w,const Object *o,V p,float a,float b,float time) {
  Source light={.length=FLT_MAX,.specular_scale=1};
  uint32_t lo_tri=0,hi_tri=o->tri_count-1;
  while (lo_tri<hi_tri) {
    uint32_t mid=(lo_tri+hi_tri)>>1;
    if (o->tri_cdf[mid]<=a) lo_tri=mid+1; else hi_tri=mid;
  }
  uint32_t tri=lo_tri;
  float c0=tri ? o->tri_cdf[tri-1] : 0.f,c1=o->tri_cdf[tri],weight=c1-c0;
  if (weight<=0) return light;
  float r=bound((a-c0)/weight,0.f,0.99999994f),sr=sqrtf(r);
  V wa,wb,wc,n;
  float area=mesh_face(w,o,tri,time,&wa,&wb,&wc,&n);
  if (area<=1.e-20f) return light;
  V at=(1-sr)*wa+sr*(1-b)*wb+sr*b*wc;
  V to=at-p;
  light.length=norm(to);
  if (light.length<1.e-7f) return light;
  light.direction=to/light.length;
  float cosine=fabsf(dot(n,light.direction));
  if (cosine<=1.e-6f) return (Source){.length=FLT_MAX,.specular_scale=1};
  light.radiance=pt_emitted(w,o,at,-light.direction);
  light.pdf=(1-w->env_p)*o->pmf*(weight/area)*sq(light.length)/cosine;
  return light;
}
static Source propose(const World *w,V p,float a,float b,float select,bool last,bool seed,float time) {
  Source light={.length=FLT_MAX,.specular_scale=1};
  if (select<w->env_p || w->env_p==1) {
    light.radiance=pt_env_sample(w,a,b,&light.direction,&light.pdf);
    return light;
  }
  if (!w->light_count) return light;
  const Object *o=emitter(w,(select-w->env_p)/(1-w->env_p));
  const Material *m=&o->m;
  float pick=o->pmf*(1-w->env_p);
  if (m->finish.w==BS_DRAW_INSTANCE) {
    light=mesh(w,o,p,a,b,time);
  } else if (m->finish.w==8) {
    V d=m->origin.xyz-p;
    float d2=dot(d,d);
    if (d2<=0) return light;
    light.length=sqrtf(d2);
    light.direction=d/light.length;
    light.radiance=pt_point_flux(w->maps,m,-light.direction,d2);
    light.specular_scale=m->lamp.w;
    light.pdf=pick;
    light.delta=true;
    light.ignore=(unsigned)m->cone.w;
  } else if (m->finish.w==6) {
    float cosine=m->cone.x;
    light.direction=-m->z.xyz;
    light.delta=cosine>=1;
    if (!light.delta) light.direction=sphere_cap(light.direction,cosine,a,b);
    light.radiance=m->emit.xyz*(2/(1+cosine));
    light.pdf=light.delta ? pick : pick/(TAU*(1-cosine));
    if (!light.delta) light.radiance/=TAU*(1-cosine);
  } else if (m->finish.w==4) {
    V d=m->origin.xyz-p;
    float height=cap_height(m,d);
    if (last) height=lo(m->lamp.w,height);
    light.star=o;
    float k=a*height;
    V2 ring=disk(b,k*(2-k));
    light.direction=mul(basis(unit(d)),v3(ring.x,ring.y,1-k));
    float along=dot(d,light.direction);
    V lateral=d-along*light.direction;
    light.length=along-sqrtf(hi(0,sq(m->x.x)-dot(lateral,lateral)));
    light.radiance=pt_emitted(w,o,p+light.direction*light.length,-light.direction);
    light.pdf=pick/hi(1.e-20f,TAU*height);
  } else {
    V at;
    light=panel(w,o,p,a,b,&at);
    if (light.length<1.e-8f) return light;
    light.radiance=pt_emitted(w,o,at,-light.direction);
    light.delta=m->finish.w==5 && m->lamp.w==2;
    // Partly open the beam when seeding. No change to actual radiance.
    if (seed && m->finish.w==5) light.radiance=mix(light.radiance,m->emit.xyz,.5f);
  }
  return light;
}
Source pt_propose(const World *w,V p,float a,float b,float select,bool last,float time) {
  return propose(w,p,a,b,select,last,false,time);
}
static float endpoint(float t) { return t*(1-0x1p-18f); }
// Closed-slab power, including internal returns. Camera and reflected
// paths still trace the actual faces and cut edge of a flying chip.
static V plate(const Material *m,float ci) {
  float ct;
  V r=rgb(fresnel(ci,1/m->medium.w,&ct));
  if (m->film.x) r=pt_film(m,ci);
  V beer=exp3(-m->medium.xyz*(m->cone.x/hi(1.e-6f,ct)));
  return beer*(1-r)*(1-r)/vmax(rgb(1.e-8f),1-r*r*beer*beer);
}
V pt_visibility(const World *w,V p,V d,float length,float time) {
  return pt_visibility_from(w,p,d,length,time,0,0);
}
V pt_visibility_from(const World *w,V p,V d,float length,float time,float start,unsigned ignore) {
  float end=endpoint(length);
  bool clear_shadow=w->glass && !w->dispersion && w->c[BS_CAM_DENOISE_PASSES]>0 && w->c[BS_CAM_HISTORY_COUNT]==0 &&
      w->c[BS_CAM_FIREFLY_LIMIT]>0 && w->c[BS_CAM_PHOTONS]==0 && w->c[BS_CAM_BOUNCES]>=4;
  V tau=rgb(1);
  for (unsigned k=0;k<32;k++) {
    Hit h=pt_hit(w,(Ray){p,d},time,(ignore || clear_shadow) ? NearestShadow : Shadow,start,end);
    if (!found(h)) return tau;
    const Object *o=w->objects+h.id;
    const Material *m=&o->m;
    if (ignore && !m->finish.w && (unsigned)m->origin.w/2==ignore) {
      // A source inside its own housing still sees every other caster.
    } else if (m->finish.w==-6) {
      // Both broad faces share one instance. Pay half the optical
      // depth at each crossing, using the normal at this shutter time.
      Axes b=at_time(o,time).b;
      float ci=sat(fabsf(dot(d,unit(cross(b.x,b.y)))));
      tau*=sqrt3(plate(m,ci));
    } else if (m->finish.w==-4) {
      float ci=-dot(d,m->z.xyz);
      if (ci>0) {
        tau*=plate(m,ci);
        if (m->lamp.x) tau*=pt_clean(w,o,p+h.t*d,ci,0);
      }
    } else if (clear_shadow && m->medium.w>1 && m->optic.z==0) {
      float f0=sq((m->medium.w-1)/(m->medium.w+1));
      if (m->finish.w==BS_DRAW_INSTANCE && m->media.w>0) {
        if (m->lamp.w<=0) return rgb(0);
        // Normal-incidence two-interface Fabry-Perot slab, matching Metal visibility()
        // and Linux integrate.c's bare-dielectric thin-wall model (Linux CPU lacks thin-film AR).
        V T=exp3(-m->medium.xyz*m->media.w);
        float omR=1-f0;
        tau*=(rgb(omR*omR)*T/vmax(rgb(1)-rgb(f0*f0)*(T*T),rgb(1.e-6f)))*m->lamp.w;
      } else {
        tau*=1-f0;
        bool front=pt_surface(w,h,(Ray){p,d},time,0,(Axes){0},false,false).front;
        if (!front) {
          if (peak(m->medium.xyz)>0) tau*=exp3(-m->medium.xyz*hi(0,h.t-start));
          else tau*=m->base.xyz;
        }
      }
    } else return rgb(0);
    start=h.t+hi(0x1p-19f,h.t*0x1p-18f);
    if (start>=end) return tau;
  }
  return rgb(0);
}
static inline Source source(bool panels,const World *w,V p,V u,bool last,bool seed,float time) {
  if (panels) {
    V at;
    return panel(w,emitter(w,u.z),p,u.x,u.y,&at);
  }
  return propose(w,p,u.x,u.y,u.z,last,seed,time);
}
static inline __attribute__((always_inline)) Candidate select_light(
    bool panels,const World *w,const Surface *s,const Lobes *l,V u,bool last,bool seed,float time) {
  V p=l->fiber ? s->p : offset(s->p,s->geometric);
  Source light=source(panels,w,p,u,last,seed,time);
  if (l->through && dot(l->frame.z,light.direction)<0) {
    p=offset(s->p,-s->geometric);
    light=source(panels,w,p,u,last,seed,time);
  }
  if (!(light.pdf>0) || peak(light.radiance)<=0) return (Candidate){0};
  if (l->fiber) p=pt_fiber_origin(s,light.direction);
  Response f=pt_eval(l,light.direction);
  f.spec*=light.specular_scale;
  // The grid replaces diffuse continuation and owns diffuse environment
  // light; only the glossy component competes with a BSDF path.
  if (w->c[BS_CAM_PROBE_ITERS] && u.z<w->env_p) f.diffuse=rgb(0);
  float balance=last || light.delta ? 1 : mis(light.pdf,f.pdf);
  V fcos=(balance/light.pdf)*(f.diffuse+f.spec);
  if (w->c[BS_CAM_PROBE_ITERS] && !last && !light.delta)
    fcos=(f.diffuse+balance*f.spec)/light.pdf;
  V flux=light.radiance*fcos;
  return (Candidate){p,light.direction,flux,light.length,light.star,light.ignore};
}
static Candidate candidate(const World *w,const Surface *s,const Lobes *l,V u,bool last,bool seed,float time) {
  return select_light(false,w,s,l,u,last,seed,time);
}
Candidate pt_proposal(const World *w,const Surface *s,const Lobes *l,V u,bool last,float time) {
  return candidate(w,s,l,u,last,false,time);
}
float pt_seed_target(const World *w,const Surface *s,const Lobes *l,V u,bool last,float time) {
  return importance(candidate(w,s,l,u,last,true,time).flux);
}
V pt_connect(const World *w,Candidate pick,float scale,float time,unsigned seed,
             const Surface *s,const Lobes *l) {
  if (peak(pick.flux)<=0) return rgb(0);
  V v;
  Ray r={pick.origin,pick.dir};
  float start=l->fiber ? pt_fiber_exit(w,s,l->m,r,time,pick.distance,Shadow) : 0;
  if (pick.star) {
    Hit hit=pt_hit(w,r,time,NearestShadow,start,FLT_MAX);
    if (!found(hit) || w->objects+hit.id!=pick.star) return rgb(0);
    v=rgb(pt_coronal_T(&pick.star->m,r,hit.t,seed+4));
  } else v=pt_visibility_from(w,pick.origin,pick.dir,pick.distance,time,start,pick.ignore);
  if (haze(w->c) && peak(v)>0) v*=pt_air(w->c,pick.origin,pick.dir,pick.distance,seed);
  if (w->fire && peak(v)>0) v*=pt_soot(w,pick.origin,pick.dir,pick.distance,time,uniform(seed+47));
  return v*pick.flux*scale;
}
V pt_direct(const World *w,const Surface *s,const Lobes *l,float time,Net n,unsigned depth,bool last) {
  if (!w->light_count && !w->dome) return rgb(0);
  unsigned dim=5+depth*BounceDims;
  V u=v3(draw(n,dim),draw(n,dim+1),draw(n,dim+2));
  // Uniform-emission softboxes in clear air. All panel warps, PDFs,
  // MIS and shadow boundaries stay the same; no transmittance queries.
  bool panels=w->softboxes;
  for (unsigned j=0;panels && j<w->light_count;j++) {
    const Object *o=w->objects+w->lights[j];
    if (!o->m.finish.w && o->pmf>0) panels=false;
  }
  if (panels && !l->fiber) {
    Candidate pick=select_light(true,w,s,l,u,last,false,time);
    if (peak(pick.flux)<=0) return rgb(0);
    Hit h=pt_hit(w,(Ray){pick.origin,pick.dir},time,Shadow,0,endpoint(pick.distance));
    return rgb(found(h) ? 0 : 1)*pick.flux;
  }
  return pt_connect(w,pt_proposal(w,s,l,u,last,time),1,time,hash32(n.seed+n.sample*53+dim),s,l);
}
