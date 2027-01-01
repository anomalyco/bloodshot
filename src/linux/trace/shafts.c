// Single scattering. Sample a light's solid angle along the VIEW ray, then
// query the same moving occluders and pane throughput as a surface path.
// This is a separate, half-resolution pass. Extinction on both the surface
// estimator and the air-light connector is still evaluated at full fidelity.
#include "air.h"
typedef struct {
  Exposure *e;
  Lens lens;
  V4 *fog;
  unsigned w,h,vx0,vy0,vx1,vy1;
  float eye_d;
  bool has_eye_d;
} Fog;
static inline float fract(float x) { return x-floorf(x); }
static float phase(float mu,float g) {
  float a=hi(1.e-10f,1+g*g-2*g*bound(mu,-1,1));
  return (1-g*g)/(4*PI*a*sqrtf(a));
}
static bool clip_lamp_cone(const Material *m,V eye,V dir,float *t0,float *t1) {
  bool is_spot=m->finish.w==5;
  bool is_coned_point=m->finish.w==8 && m->cone.y>=0.f;
  if (!is_spot && !is_coned_point) return true;
  float cos_o=m->cone.y;
  if (cos_o>0.99999f) return true;
  float r_ap=is_spot ? .5f*(norm(m->x.xyz)+norm(m->y.xyz))*1.001f : 0.f;
  float r_pt=is_coned_point && m->lamp.z>0.f ? m->lamp.z*1.001f : 0.f;
  float c=hi(0.f,cos_o-1.e-4f);
  V axis=unit(m->z.xyz);
  float h0=dot(eye-m->origin.xyz,axis)+r_pt,hd=dot(dir,axis);
  if (fabsf(hd)<1.e-9f) {
    if (h0<0.f) return false;
  } else {
    float tc=-h0/hd;
    if (hd>0.f) *t0=hi(*t0,tc);
    else *t1=lo(*t1,tc);
  }
  if (*t1<=*t0) return false;
  if (c>0.f) {
    float s_o=sqrtf(hi(1.e-8f,1.f-c*c));
    V apex=m->origin.xyz-axis*((is_spot ? r_ap*c : r_pt)/s_o);
    float s_lo=0.f,s_hi=*t1-*t0;
    V co=(eye+*t0*dir)-apex;
    float dv=hd,cv=dot(co,axis),c2=c*c;
    float A=dv*dv-c2,B=cv*dv-c2*dot(co,dir),C=cv*cv-c2*dot(co,co);
    if (fabsf(A)<1.e-7f) {
      if (fabsf(B)<1.e-9f) {
        if (C<0.f) return false;
      } else {
        float sr=-C/(2.f*B);
        if (B>0.f) s_lo=hi(s_lo,sr);
        else s_hi=lo(s_hi,sr);
      }
    } else {
      float disc=B*B-A*C;
      if (A<0.f) {
        if (disc<=0.f) return false;
        float r=sqrtf(disc);
        s_lo=hi(s_lo,(-B+r)/A);
        s_hi=lo(s_hi,(-B-r)/A);
      } else if (disc>0.f) {
        float r=sqrtf(disc);
        if (dv>0.f) s_lo=hi(s_lo,(-B+r)/A);
        else s_hi=lo(s_hi,(-B-r)/A);
      }
    }
    *t1=*t0+s_hi;
    *t0=*t0+s_lo;
    if (*t1<=*t0) return false;
  }
  return true;
}
static V scatter(const World *w,Ray ray,Chord chord,unsigned seed,const float *eye_d_in) {
  const float *c=w->c;
  unsigned n=(unsigned)c[BS_CAM_AIR_STEPS];
  V sum=rgb(0);
  float shift=uniform(seed);
  const bool equi=c[BS_CAM_AIR_EQUIANGULAR]>0;
  const bool plain_air=w->air0.z==0.f && w->air1.x==0.f && w->air1.y==0.f;
  const float *eye_dp=(plain_air && chord.start==0.f) ? eye_d_in : NULL;
  for (unsigned j=0;j<w->light_count;j++) {
    const Object *o=&w->objects[w->lights[j]];
    const Material *m=&o->m;
    if (!m->lamp.x || m->finish.w==4) continue;
    bool sun=m->finish.w==6,point=m->finish.w==8;
    float t0=chord.start,t1=chord.end;
    if (equi) {
      if (!clip_lamp_cone(m,ray.o,ray.d,&t0,&t1)) continue;
    } else {
      float ct0=t0,ct1=t1;
      if (!clip_lamp_cone(m,ray.o,ray.d,&ct0,&ct1)) continue;
    }
    float mid=0.f,d=0.f,start=0.f,span=0.f;
    if (equi && !sun) {
      V to=m->origin.xyz-ray.o;
      mid=dot(ray.d,to);
      float radius=point ? hi(sqrtf(m->cone.z),m->lamp.z) : .35f*sqrtf(o->area);
      d=hi(norm(to-ray.d*mid),hi(.001f,radius));
      start=atanf((t0-mid)/d);
      span=atanf((t1-mid)/d)-start;
    }
    unsigned key=hash32(seed+j*13);
    V2 base={(key&65535u)+.5f,(key>>16)+.5f};
    base/=65536;
    for (unsigned k=0;k<n;k++) {
      float u=(k+fract(shift+.618033989f*k+.381966f*j))/n;
      float jac=t1-t0,t=t0+jac*u;
      if (equi && !sun && span>1.e-6f) {
        float a=tanf(start+u*span);
        t=bound(mid+d*a,t0,t1);
        jac=span*d*(1+a*a);
      }
      V p=ray.o+ray.d*t,flux,direction;
      float distance;
      float x=fract(base.x+.754877666f*k),y=fract(base.y+.569840296f*k);
      if (sun) {
        flux=m->emit.xyz*(2/(1+m->cone.x));
        if (peak(flux)<=0) continue;
        direction=sphere_cap(-m->z.xyz,m->cone.x,x,y);
        distance=FLT_MAX;
      } else if (point && m->lamp.z>0.f) {
        float d2=0.f,gain=1.f;
        if (!pt_sample_point_sphere(m,p,x,y,&direction,&distance,&d2,&gain)) continue;
        flux=pt_point_flux(w->maps,m,-direction,d2)*gain;
        if (peak(flux)<=0) continue;
      } else {
        V at=m->origin.xyz;
        if (!point) at+=(x-.5f)*m->x.xyz+(y-.5f)*m->y.xyz;
        V delta=at-p;
        distance=norm(delta);
        if (distance<1.e-8f) continue;
        direction=delta/distance;
        if (point) flux=pt_point_flux(w->maps,m,-direction,dot(delta,delta));
        else {
          flux=pt_emitted(w,o,at,-direction);
          flux*=lo(TAU,fabsf(dot(m->z.xyz,direction))*o->area/sq(distance));
        }
        if (peak(flux)<=0) continue;
      }
      unsigned ignore=pt_lamp_ignore(m,w->lights[j]);
      flux*=pt_visibility_from(w,p,direction,distance,uniform(key+k),0,ignore);
      if (peak(flux)<=0) continue;
      unsigned path=hash32(key+k+0x321a);
      if (w->mists) {
        flux*=pt_mist_trans(w,ray,t,.5f,uniform(path^0x51a7u));
        if (peak(flux)<=0) continue;
      }
      float dp=pt_density_world(w,p);
      if (dp==0.f) continue;
      float eye,through;
      if (plain_air) {
        eye=pt_air_ends(c,ray.o,ray.d,t,path,eye_dp,&dp);
        through=pt_air_ends(c,p,direction,distance,path^0x36184du,&dp,NULL);
      } else {
        eye=pt_air_world(w,ray.o,ray.d,t,path);
        through=pt_air_world(w,p,direction,distance,path^0x36184du);
      }
      float mass=c[BS_CAM_AIR_SIGMA_S]*dp*eye*jac/n;
      float mu=dot(direction,ray.d);
      float ph=phase(mu,c[BS_CAM_AIR_G]);
      if (w->air0.y>0.f) ph=lerp(ph,phase(mu,w->air0.x),w->air0.y);
      V contrib=flux*(m->lamp.x*ph*mass*through);
      if (w->air1.y>0.f) {
        float pk=peak(contrib)*(float)n;
        if (pk>w->air1.y) contrib*=w->air1.y/pk;
      }
      sum+=contrib;
    }
  }
  return sum;
}
static void shoot(void *ptr,unsigned row_idx) {
  Fog *f=ptr;
  unsigned y=f->vy0+row_idx;
  const World *w=f->e->world;
  for (unsigned x=f->vx0;x<f->vx1;x++) {
    unsigned i=y*f->w+x;
    Ray r={f->lens.eye,unit(axis_ray(f->lens,x*2+.5f,y*2+.5f,f->e->width,f->e->height))};
    Hit h=pt_hit(w,r,.5f,Primary,0,w->c[BS_CAM_AIR_DISTANCE]);
    Chord chord=pt_chord(w->c,r,h.t);
    V v=rgb(0);
    if (chord.start<chord.end)
      v=scatter(w,r,chord,hash32(i+(uint32_t)w->c[BS_CAM_SAMPLE_TICK]*0x9e3779b9u),
                f->has_eye_d ? &f->eye_d : NULL);
    f->fog[i]=(V4){v.x,v.y,v.z,h.t};
  }
}
static void composite(void *ptr,unsigned row_idx) {
  Fog *f=ptr;
  Exposure *e=f->e;
  unsigned y=e->roi_y+row_idx;
  const float *c=e->world->c;
  for (unsigned x=e->roi_x;x<e->roi_x+e->roi_w;x++) {
    V sum=rgb(0);
    float mass=0;
    if (!c[BS_CAM_AIR_BILATERAL]) sum=f->fog[f->w*(y/2)+x/2].xyz;
    else {
      bool even=((x|y)&1u)==0u;
      Ray ray={0};
      float ht;
      if (even) {
        // shoot() already traced the exact ray at (x/2)*2 + 0.5, (y/2)*2 + 0.5.
        ht=f->fog[f->w*(y/2)+x/2].w;
      } else {
        ray=(Ray){f->lens.eye,unit(axis_ray(f->lens,x+.5f,y+.5f,e->width,e->height))};
        ht=pt_hit(e->world,ray,.5f,Primary,0,c[BS_CAM_AIR_DISTANCE]).t;
      }
      float range=hi(.001f,.035f*ht);
      for (int j=-2;j<=2;j++) {
        int b=(int)y/2+j;
        if (b<0 || b>=(int)f->h) continue;
        float dy2=sq(b-.5f*y);
        const V4 *frow=f->fog+b*f->w;
        for (int i=-2;i<=2;i++) {
          int a=(int)x/2+i;
          if (a<0 || a>=(int)f->w) continue;
          V4 value=frow[a];
          float arg=-.44f*(sq(a-.5f*x)+dy2)-sq((ht-value.w)/range);
          if (!(arg>-150.f)) continue;
          float k=arg==0.f ? 1.f : exp2f(arg);
          sum+=k*value.xyz;
          mass+=k;
        }
      }
      if (mass>1.e-7f) sum/=mass;
      else {
        if (even) ray=(Ray){f->lens.eye,unit(axis_ray(f->lens,x+.5f,y+.5f,e->width,e->height))};
        Chord chord=pt_chord(c,ray,ht);
        if (chord.start<chord.end)
          sum=scatter(e->world,ray,chord,hash32(y*e->width+x),f->has_eye_d ? &f->eye_d : NULL);
      }
    }
    V add=sum*c[BS_CAM_EXPOSURE];
    e->output[y*e->width+x].xyz+=add;
    if (e->media) e->media[y*e->width+x].volume+=add;
  }
}
const char *pt_shafts(Exposure *e) {
  if (e->shafts_done) return NULL;
  if (e->shafts_out) {
    size_t n=(size_t)e->width*e->height;
    for (size_t i=0;i<n;i++) {
      V add=e->shafts_out[i].xyz;
      e->output[i].xyz+=add;
      if (e->media) e->media[i].volume+=add;
    }
    return NULL;
  }
  const World *w=e->world;
  if (!w->c[BS_CAM_AIR_SIGMA_S]) return NULL;
  bool active=false;
  for (unsigned j=0;j<w->light_count;j++)
    active|=w->objects[w->lights[j]].m.lamp.x>0;
  if (!active) return NULL;
  Fog fog={.e=e,.lens=pt_lens(w->c,.5f),.w=(e->width+1)/2,.h=(e->height+1)/2};
  if (w->air0.z==0.f && w->air1.x==0.f && w->air1.y==0.f && w->c[BS_CAM_AIR_VARIATION]!=0.f) {
    fog.eye_d=pt_density(w->c,fog.lens.eye);
    fog.has_eye_d=true;
  }
  fog.vx0=e->roi_x/2; fog.vy0=e->roi_y/2;
  fog.vx1=(e->roi_x+e->roi_w+1)/2; if (fog.vx1>fog.w) fog.vx1=fog.w;
  fog.vy1=(e->roi_y+e->roi_h+1)/2; if (fog.vy1>fog.h) fog.vy1=fog.h;
  fog.fog=e->cropped ? calloc((size_t)fog.w*fog.h,sizeof(V4)) : malloc(sizeof(V4)*fog.w*fog.h);
  if (!fog.fog) return "cannot allocate air scattering pass";
  bs_rows(fog.vy1-fog.vy0,shoot,&fog);
  bs_rows(e->roi_h,composite,&fog);
  free(fog.fog);
  return NULL;
}
