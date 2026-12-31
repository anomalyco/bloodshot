// A pane does not consume a scattering bounce. Walk finite cut edges and
// internally reflected tails. Split off only confirmed terminal reflections.
#include "air.h"
#include "fire.h"

static bool on_face(const Object *o,V p) {
  V q=project(o->dual,p-o->open.o);
  return fabsf(q.x)<.5f && fabsf(q.y)<.5f;
}
float pt_clean(const World *w,const Object *o,V p,float ci,float width) {
  float tau=o->m.lamp.x;
  if (o->m.maps.z) {
    V q=project(o->dual,p-o->open.o);
    V2 uv=.5f+(V2){o->m.cone.w*q.x,-q.y};
    float size=width/hi(.054f,ci);
    tau*=pt_tex(w->maps,o->m.maps.z,false,uv,(V2){size*norm(o->dual.x),0},(V2){0,size*norm(o->dual.y)}).x;
  }
  return expf(-tau/hi(1.e-5f,ci));
}
static V dust(const World *w,V p,V n,float thick,float time,float a,float b) {
  V sum=rgb(0);
  for (unsigned j=0;j<w->light_count;j++) {
    const Object *o=w->objects+w->lights[j];
    const Material *m=&o->m;
    if (m->lamp.x<=0 || m->finish.w==4 || m->finish.w==6) continue;
    bool point=m->finish.w==8;
    V at=point ? m->origin.xyz : m->origin.xyz+(a-.5f)*m->x.xyz+(b-.5f)*m->y.xyz;
    V start=dot(at-p,n)>0 ? offset(p,n) : offset(p-thick*n,-n);
    V delta=at-start;
    float d2=dot(delta,delta);
    if (d2<=1.e-12f) continue;
    float length=sqrtf(d2);
    V d=delta/length;
    V flux=point ? pt_point_flux(w->maps,m,-d,d2)
                 : pt_emitted(w,o,at,-d)*lo(TAU,fabsf(dot(m->z.xyz,d))*o->area/d2);
    if (peak(flux)>0) sum+=pt_visibility_from(w,start,d,length,time,0,pt_lamp_ignore(m))*flux*m->lamp.x;
  }
  return sum*(.25f/PI);
}
static bool terminal(const World *w,Ray r,Hit h,float time,bool sky,float width,V *value,
                     PtLightGroups *lg,V lg_scale) {
  if (!found(h)) {
    if (!sky) return false;
    *value=pt_escaped(w,r.d,0,NULL,lg,lg_scale,false);
    return true;
  }
  const Object *o=w->objects+h.id;
  const Material *m=&o->m;
  // A scrim's transmission is a texture on the actual, possibly curved
  // mesh. Other mapped materials can scatter; leave them on the full path.
  if (m->finish.w==-3 && m->pbr.y) {
    *value=pt_studio_backface(m,-r.d) ? rgb(0) :
           pt_surface(w,h,r,time,width,basis(r.d),false,false).emission*pt_lamp_specular_scale(m);
    pt_lg_add(lg,pt_light_group(m),lg_scale*(*value));
    return true;
  }
  if (m->finish.w==4 || !(m->finish.w>0 || (m->medium.w<=1 && !m->pbr.y && peak(m->emit.xyz)>0))) return false;
  *value=pt_emitted(w,o,r.o+r.d*h.t,-r.d)*pt_lamp_specular_scale(m);
  pt_lg_add(lg,pt_light_group(m),lg_scale*(*value));
  return true;
}
static bool pane_light(const World *w,V p,V d,float time,float pitch,float walked,V *value) {
  if (w->fire || w->mists || w->med_analytic || w->med_tlas_nulls) return false;
  Ray r={p,d};
  Hit h=pt_hit(w,r,time,Indirect,0,FLT_MAX);
  if (found(h) && w->fog0.x>0.f) return false;
  if (!terminal(w,r,h,time,true,pitch*(walked+h.t),value,NULL,rgb(0))) return false;
  if (haze(w->c)) *value*=pt_air_world(w,p,d,h.t,hash32(time*16777216));
  return true;
}
static V ripple(const Material *m,V incident,V normal,float a,float b) {
  V2 slope=disk(b,-2*logf(a))*m->cone.z;
  float k=sqrtf(1-.94f*fabsf(m->optic.x));
  slope*=m->optic.x<0 ? (V2){k,1/k} : (V2){1/k,k};
  V x=unit(m->x.xyz),delta=slope.x*x+slope.y*cross(normal,x);
  delta*=lo(1,-.45f*dot(incident,normal)/hi(1.e-8f,norm(delta)));
  return reflect(incident,unit(normal+delta));
}
Hit pt_panes(const World *w,Hit h,Ray *r,float time,Net n,unsigned depth,float pitch,
             uint32_t *mask,V *weight,V *sum,float *pdf,V share,bool exterior,
             float fog_dist,float fog_op,V *eye_vol,unsigned *shadow_steps) {
  float walked=0;
  for (unsigned i=0;i<32;i++) {
    if (w->mists && exterior && (!depth || (depth==1 && !*pdf))) {
      V before=*sum;
      pt_mist(w,*r,h.t,time,n,i,fog_dist+walked,fog_op,weight,sum);
      if (eye_vol && *mask==Primary) *eye_vol+=*sum-before;
    }
    if (!found(h)) break;
    const Object *o=w->objects+h.id;
    const Material *m=&o->m;
    if (m->finish.w!=-4) break;
    if (shadow_steps) ++*shadow_steps;
    unsigned k=PaneDimensions+(depth*32+i)*6;
    V d=r->d,p=r->o+h.t*d;
    bool entry=dot(d,m->z.xyz)<0;
    V normal=entry ? m->z.xyz : -m->z.xyz;
    float ci=sat(-dot(normal,d)),inv=1/m->medium.w,eta=entry ? inv : m->medium.w,ct;
    V rho=rgb(fresnel(ci,eta,&ct));
    if (m->film.x && ct>0) rho=pt_film(m,entry ? ci : ct);
    V mirror=reflect(d,normal),through=eta*d+(eta*ci-ct)*normal;
    walked+=h.t*(entry ? 1 : inv);
    if (entry && m->lamp.x>0) {
      float clean=pt_clean(w,o,p,ci,walked*pitch);
      if (!depth && clean<1) {
        V light=dust(w,p,normal,m->cone.x,time,draw(n,k+1),draw(n,k+2));
        *sum+=*weight*(1-clean)*clip(m->base.xyz)*light;
      }
      *weight*=clean;
    }
    if (!entry) *weight*=exp3(-m->medium.xyz*h.t);
    float choose=draw(n,k),leg=m->cone.x/hi(1.e-6f,ct);
    V rear=p+leg*through,back=rear+leg*reflect(through,normal);
    bool outside=false;
    if (entry && m->cone.y>0 && on_face(o,rear) && on_face(o,back)) {
      if (m->cone.z>0) mirror=ripple(m,d,normal,draw(n,k+3),draw(n,k+4));
      V beer=exp3(-m->medium.xyz*leg);
      V front=rho,pass=(1-rho)*(1-rho)*beer,ghost=pass*rho*beer,tail=(1-rho)*rho*rho*beer*beer;
      V light;
      if (!depth && pane_light(w,offset(p,normal),mirror,time,pitch,walked,&light)) {
        *sum+=*weight*front*light; front=rgb(0);
      }
      if (!depth && pane_light(w,offset(back,normal),mirror,time,pitch,walked+2*leg*inv,&light)) {
        *sum+=*weight*ghost*light; ghost=rgb(0);
      }
      float a=peak(front),b=peak(ghost),c=peak(pass),t=peak(tail),total=a+b+c+t;
      float pick=choose*total;
      if (pick<a+b) {
        bool second=pick>=a;
        *weight*=(second ? ghost : front)*(total/hi(1.e-20f,second ? b : a));
        *r=(Ray){offset(second ? back : p,normal),mirror};
        if (second) walked+=2*leg*inv;
        *mask=Indirect; *pdf=0;
        outside=true;
      } else if (pick<a+b+c || !t) {
        if (shadow_steps) ++*shadow_steps; // The shortcut skips the rear face.
        *weight*=pass*(total/hi(c,1.e-20f));
        r->o=offset(rear,-normal);
        walked+=leg*inv;
        outside=true;
      } else {
        *weight*=tail*(total/t);
        *r=(Ray){offset(back,-normal),through};
        walked+=2*leg*inv;
      }
    } else {
      float chance=sat(lum(rho));
      bool turn=ct<=0 || choose<chance;
      *weight*=turn ? rho/hi(chance,1.e-8f) : (1-rho)/hi(1-chance,1.e-8f);
      *r=(Ray){offset(p,turn ? normal : -normal),unit(turn ? mirror : through)};
      if (turn) *mask=Indirect;
      *pdf=0;
      outside=turn==entry;
    }
    h=pt_hit(w,*r,time,*mask,0,FLT_MAX);
    if (w->fire) {
      V before=*sum;
      pt_flame(w,*r,h.t,time,draw(n,k+5),*pdf ? share : rgb(1),weight,sum);
      if (eye_vol && *mask==Primary) *eye_vol+=*sum-before;
    }
    if (haze(w->c) && exterior && outside)
      *weight*=pt_air_world(w,r->o,r->d,h.t,hash32(n.seed+k+n.sample*53));
  }
  if (found(h)) {
    if (w->objects[h.id].m.finish.w==-4) { *weight=rgb(0); return miss(FLT_MAX); }
    r->o-=walked*r->d;
    h.t+=walked;
  }
  return h;
}

// Probe precisely the continuation the first glass reflection would take.
// A cover may transmit that ray, preserving its private set, or turn it
// into a common reflection. Charge each air and glass segment once.
bool pt_glint(const World *w,Ray r,float time,Net n,unsigned depth,uint32_t mask,
              float width,float pitch,V *value,PtLightGroups *lg,V lg_scale) {
  if (w->fire || w->mists || w->med_analytic || w->med_tlas_nulls) return false;
  Hit h=pt_hit(w,r,time,mask,0,FLT_MAX);
  Ray start=r;
  float reach=h.t;
  bool sky=w->c[BS_CAM_SPLIT_GLASS]>0;
  V cover=rgb(1);
  if (!depth && sky && w->panes && found(h) && w->objects[h.id].m.finish.w==-4) {
    V unused=rgb(0);
    float pdf=0;
    h=pt_panes(w,h,&r,time,n,1,pitch,&mask,&cover,&unused,&pdf,rgb(1),true,0.f,0.f,NULL,NULL);
  }
  if (found(h) && w->fog0.x>0.f) return false;
  PtLightGroups gl;
  if (lg) memset(&gl,0,sizeof gl);
  if (!terminal(w,r,h,time,sky,width+pitch*h.t,value,lg ? &gl : NULL,rgb(1))) return false;
  if (haze(w->c)) cover*=pt_air_world(w,start.o,start.d,reach,hash32(n.seed+n.sample*53+(depth+1)*BounceDims));
  *value*=cover;
  if (lg) {
    V sc=lg_scale*cover;
    for (unsigned k=0;k<PtLightGroupCount;k++) lg->g[k]+=sc*gl.g[k];
  }
  return true;
}
