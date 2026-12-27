// Private UV footprint, parallax relief, knit, weave and grain helpers for surface.c.
#pragma once

typedef struct { V2 xy,dx,dy; } UV;
static UV footprint(V2 st,V2 u,V2 v,V a,V b,V d,float scale,float width,Axes frame) {
  V x=cross(b,d),y=cross(d,a);
  float det=dot(a,x);
  V2 flip={scale,-scale};
  UV uv={.xy=st*flip+(V2){0,1}};
  if (fabsf(det)>1.e-24f) {
    V2 k=flip*(width/det);
    uv.dx=k*(u*dot(x,frame.x)+v*dot(y,frame.x));
    uv.dy=k*(u*dot(x,frame.y)+v*dot(y,frame.y));
  }
  return uv;
}
static Axes tangent(V n,V t,V b) {
  t-=n*dot(n,t);
  t=dot(t,t)>1.e-16f ? unit(t) : basis(n).x;
  V y=cross(n,t);
  return (Axes){t,dot(y,b)<0 ? -y : y,n};
}
static V read_map(const World *w,float ref,bool color,UV t) {
  return pt_tex(w->maps,ref,color,t.xy,t.dx,t.dy);
}
static float len2(V2 a) { return sqrtf(a.x*a.x+a.y*a.y); }
static UV pom_uv(const World *w,float ref,float height_scale,UV uv,
                 V ab,V ac,V2 du,V2 dv,float scale,Axes f,V view) {
  float det=du.x*dv.y-du.y*dv.x;
  if (!(fabsf(det)>1.e-12f) || !(fabsf(scale)>1.e-6f)) return uv;
  V vt=project(f,view);
  float graze=smooth(.15f,.45f,vt.z);
  if (graze<=0.f) return uv;
  V2 dims=pt_tex_size(w->maps,ref,false);
  float foot_px=hi(len2(uv.dx*dims),len2(uv.dy*dims));
  if (!(foot_px<4.f)) return uv;
  float lod_fade=1.f-smooth(2.f,4.f,foot_px);
  float eff=height_scale*graze*lod_fade;
  if (eff<=1.e-7f) return uv;
  float inv_det=1.f/det;
  float world_u=hi(norm((ab*dv.y-ac*du.y)*inv_det),1.e-6f);
  float world_v=hi(norm((ac*du.x-ab*dv.x)*inv_det),1.e-6f);
  float denom_z=hi(vt.z,.25f);
  V2 p={bound(-vt.x*(scale/world_u)*(eff/denom_z),-16.f,16.f),
        bound(vt.y*(scale/world_v)*(eff/denom_z),-16.f,16.f)};
  int steps=(int)lerp(20.f,6.f,sat(vt.z));
  float layer_d=1.f/(float)steps;
  V2 delta_uv=p*layer_d;
  float lod=hi(0.f,log2f(hi(foot_px,1.e-6f)));
  V2 cur_uv=uv.xy, prev_uv=cur_uv;
  float cur_layer=0.f, prev_layer=0.f;
  float cur_depth=1.f-sat(pt_tex_level(w->maps,ref,cur_uv,lod));
  for (int i=0;i<steps && cur_layer<cur_depth;i++) {
    prev_uv=cur_uv; prev_layer=cur_layer;
    cur_uv+=delta_uv; cur_layer+=layer_d;
    cur_depth=1.f-sat(pt_tex_level(w->maps,ref,cur_uv,lod));
  }
  if (cur_layer>prev_layer && cur_layer>=cur_depth) {
    float lo_l=prev_layer, hi_l=cur_layer;
    V2 lo_uv=prev_uv, hi_uv=cur_uv;
    for (int b=0;b<4;b++) {
      float mid_l=.5f*(lo_l+hi_l);
      V2 mid_uv=.5f*(lo_uv+hi_uv);
      float mid_d=1.f-sat(pt_tex_level(w->maps,ref,mid_uv,lod));
      if (mid_l<mid_d) {
        lo_l=mid_l;
        lo_uv=mid_uv;
      } else {
        hi_l=mid_l;
        hi_uv=mid_uv;
      }
    }
    cur_uv=.5f*(lo_uv+hi_uv);
  }
  uv.xy=cur_uv;
  return uv;
}
// Project a source-space field through the actual intersection. The
// barycentric gradients live on the world facet; a constant domain has
// zero footprint and zero relief slope, not a UV-dependent perturbation.
typedef struct { V p,ab,ac,gu,gv; } Domain;
static float domain_width(Domain *d,V a,V b,V ray,float width,Axes frame) {
  V g=cross(a,b);
  float den=dot(g,g);
  if (den<1.e-32f) return width;
  d->gu=cross(b,g)/den; d->gv=cross(g,a)/den;
  float det=dot(g,ray);
  if (fabsf(det)<1.e-24f) return width;
  V x=cross(b,ray),y=cross(ray,a);
  V dx=d->ab*dot(x,frame.x)+d->ac*dot(y,frame.x);
  V dy=d->ab*dot(x,frame.y)+d->ac*dot(y,frame.y);
  return width*sqrtf(hi(dot(dx,dx),dot(dy,dy)))/fabsf(det);
}
// Apply inverse rolling motion to the inclusions, never to the shell.
// Linear interpolation of antipodal transforms squashes a sphere flat.
static V roll_grain(const Material *m,V p,Axes b,float time) {
  V d=m->close_origin.xyz-m->origin.xyz;
  float travel=sqrtf(sq(d.x)+sq(d.z)),radius=norm(b.x);
  if (travel<=1.e-7f || radius<=1.e-7f) return p;
  V axis=project(b,v3(d.z,0,-d.x))/(radius*travel);
  float angle=-time*travel/radius,c=cosf(angle);
  return c*p+sinf(angle)*cross(axis,p)+(1-c)*dot(axis,p)*axis;
}
static void agate(Surface *s,V p,float width,float strength) {
  float fold=relief_val(1.63f*p+.51f*(relief_val(p.zxy*2.31f)+.5f))+.5f;
  float u=dot(p,v3(.39f,.71f,-.331f))+.37f*fold+.067f*(relief_val(p*4.19f)+.5f);
  float vein=sinf(7.83f*u+2.7f*fold);
  float silk=width<.041f ? (1-smooth(.008f,.041f,width))*powf(sat(.5f+.5f*cosf(29.7f*u+vein)),12) : 0;
  s->base*=hi(.12f,1+strength*(.269f*vein+.67f*(fold-.5f)+.49f*silk));
  s->rough=sat(s->rough+.036f*strength*(fold-.5f));
}
// Dual-axis (du, dv) knit filter: preserves resolved axis at grazing angles
// and folds unresolved yarn-slope variance into roughness.
static V knit(Surface *s,V p,V2 wale,UV uv,float strength) {
  if (strength<=0.f) return rgb(0);
  float du=sqrtf(sq(uv.dx.x)+sq(uv.dy.x)),dv=sqrtf(sq(uv.dx.y)+sq(uv.dy.y));
  V2 w={bound(wale.x,-1.e9f,1.e9f),bound(wale.y,-1.e9f,1.e9f)};
  float fu=1.f-smooth(.17f,.63f,du),fv=1.f-smooth(.17f,.63f,dv);
  float su=1.f-smooth(1.2f,7.f,du),sv=1.f-smooth(1.2f,7.f,dv);
  float suv=su*sv,wsu=su*(1.f-sv),wsv=sv*(1.f-su),sline=hi(su,sv),ff=.5f*(su+sv);
  float wmix=0.f;
  if (suv>0.f) wmix+=suv*relief_val(v3(.23f*w.x,.054f*w.y,.2f));
  if (wsu>0.f) wmix+=wsu*relief_val(v3(.23f*w.x,.008f*w.y,1.7f));
  if (wsv>0.f) wmix+=wsv*relief_val(v3(.008f*w.x,.054f*w.y,3.1f));
  float fleck=ff>0.f ? relief_val(p*.37f) : 0.f;
  float mu=0.f,mv=0.f,om_sline=1.f-sline;
  if (om_sline>0.f) {
    float fmu=1.f-smooth(140.f,700.f,du),fmv=1.f-smooth(140.f,700.f,dv);
    if (fmu>0.f) mu=relief_val(v3(.0035f*w.x,.0007f*w.y,5.3f))*fmu;
    if (fmv>0.f) mv=relief_val(v3(.0007f*w.x,.0035f*w.y,7.9f))*fmv;
  }
  float st=sat(strength);
  float ao=1.f-st*.08f*(1.f-.5f*(fu+fv));
  float mod=strength*(.42f*wmix+.25f*ff*fleck+om_sline*.18f*(mu+mv));
  s->base*=hi(.2f,(1.f+mod)*ao);
  float r0=sat(s->rough+strength*(.093f*wmix+.055f*ff*fleck+om_sline*.04f*(mu+mv)));
  V bump=rgb(0);
  if (fu>0.f || fv>0.f) {
    V2 phase=TAU*w;
    float cpx=fu>0.f ? cosf(phase.x) : 0.f,loop=phase.y+.98f*fu*cpx,sl=fv>0.f ? sinf(loop) : 0.f;
    s->base*=hi(.25f,1.f+strength*(.13f*fu*cpx+(fv>0.f ? .12f*fv*cosf(loop) : 0.f)));
    bump=strength*((fu>0.f ? .17f*fu*s->frame.x*sinf(phase.x)*(1.f-.63f*fv*sl) : rgb(0))+.114f*fv*s->frame.y*sl);
  }
  float ks=lo(strength,2.f); ks*=ks;
  s->rough=sqrtf(sat(r0*r0+ks*(.09f*(1.f-fu*fu)+.05f*(1.f-fv*fv))));
  return bump;
}
static inline float weave_hash(int ix,int iy,int mode) {
  return (float)(hash32((unsigned)ix+379u*(unsigned)iy+104729u*(unsigned)mode)>>8)*0x1p-24f-.5f;
}
static V weave(Surface *s,int mode,V2 st0,float scale,UV uv,float strength) {
  if (strength<=0.f || scale<=0.f) return rgb(0);
  V2 freq=mode==12 ? (V2){1.f,3.5f} : (V2){1.f,1.f};
  float amp_u=mode==9 ? .28f : mode==10 ? .30f : mode==11 ? .12f : .24f;
  float amp_v=mode==9 ? .28f : mode==10 ? .26f : mode==11 ? .18f : .36f;
  float twist=mode==9 ? .08f : mode==10 ? .10f : mode==11 ? .03f : .14f;
  float crevice=mode==9 ? .18f : mode==10 ? .16f : mode==11 ? .08f : .24f;
  float heather=mode==9 ? .07f : mode==10 ? .09f : mode==11 ? .025f : .12f;
  float slub=mode==9 ? .04f : mode==10 ? .05f : mode==11 ? .015f : .16f;
  float warp_frac=mode==11 ? .8f : mode==12 ? .15f : .5f;
  V2 bvar=mode==9 ? (V2){.10f,.10f} : mode==10 ? (V2){.11f,.09f} : mode==11 ? (V2){.035f,.045f} : (V2){.14f,.18f};
  V warp_t=mode==10 ? v3(1.f,.99f,.98f) : mode==12 ? v3(.82f,.80f,.77f) : rgb(1.f);
  V weft_t=mode==9 ? rgb(.94f) : mode==10 ? v3(.86f,.87f,.89f) : mode==11 ? v3(.93f,.93f,.94f) : v3(1.f,.99f,.97f);
  float du=sqrtf(sq(uv.dx.x)+sq(uv.dy.x))*freq.x,dv=sqrtf(sq(uv.dx.y)+sq(uv.dy.y))*freq.y;
  V2 w={bound(st0.x*scale*freq.x,-1.e9f,1.e9f),bound(st0.y*scale*freq.y,-1.e9f,1.e9f)};
  if (mode==12) {
    float fslub=1.f-smooth(2.f,12.f,du);
    if (fslub>0.f) w.y+=slub*fslub*relief_val(v3(.19f*w.x,.07f*floorf(w.y),2.3f));
  }
  float flx=floorf(w.x),fly=floorf(w.y);
  int ix=(int)flx,iy=(int)fly;
  float fx=(w.x-flx)-.5f,fy=(w.y-fly)-.5f;
  bool warp_up=false; float flen=1.f;
  if (mode==9) warp_up=((ix+iy)&1)==0;
  else if (mode==10) { warp_up=((ix+iy)&3)<2; flen=2.f; }
  else if (mode==11) {
    int p5=(ix+2*iy)%5;
    if (p5<0) p5+=5;
    warp_up=p5<4;
    flen=warp_up ? 4.f : 1.f;
  }
  float fu=1.f-smooth(.18f,.65f,du),fv=1.f-smooth(.18f,.65f,dv),fcell=fu*fv;
  float su=fu>0.f ? sinf(PI*fx) : 0.f,sv=fv>0.f ? sinf(PI*fy) : 0.f;
  float csx=0.f,csy=0.f,crown=0.f;
  if (fcell>0.f) {
    float fply=(1.f-smooth(.06f,.22f,du))*(1.f-smooth(.06f,.22f,dv));
    float au=cosf(PI*fx),av=cosf(PI*fy);
    if (mode==12) {
      float bundle=1.f+slub*.6f*relief_val(v3(.31f*(float)ix,.04f*w.y,4.1f));
      float rib=((ix+iy)&1)==0 ? 1.f : -1.f;
      float ply=fply>0.f ? sinf(TAU*(2.5f*fx-1.5f*fy))*twist*fply : 0.f;
      csx=amp_u*1.1f*rib*su*bundle+ply*1.4f;
      csy=amp_v*1.15f*sv*bundle-ply*.85f;
      crown=av*(.35f+.65f*(.5f+.5f*rib*au));
    } else if (warp_up) {
      float ply=fply>0.f ? sinf(TAU*(2.5f*fy+1.5f*fx))*twist*fply : 0.f;
      csx=amp_u*1.1f*su+ply*.85f;
      csy=amp_v*(.48f/flen)*sv+ply*1.4f;
      crown=au*(.55f+.45f*av);
    } else {
      float ply=fply>0.f ? sinf(TAU*(2.5f*fx-1.5f*fy))*twist*fply : 0.f;
      csx=amp_u*(.48f/flen)*su+ply*1.4f;
      csy=amp_v*1.1f*sv-ply*.85f;
      crown=av*(.55f+.45f*au);
    }
  }
  float rib_u=su*amp_u*.55f*(mode==12 ? .35f : 1.f),rib_v=sv*amp_v*.55f*(mode==12 ? 1.15f : 1.f);
  V bump=strength*(s->frame.x*(lerp(rib_u,csx,fcell)*fu)+s->frame.y*(lerp(rib_v,csy,fcell)*fv));
  float occ=lerp(1.f-crevice*.45f,1.f-crevice*(1.f-crown),fcell);
  float fhu=1.f-smooth(.6f,3.f,du),fhv=1.f-smooth(.6f,3.f,dv);
  float hu=fhu>0.f ? weave_hash(ix,17,mode)*fhu : 0.f,hv=fhv>0.f ? weave_hash(29,iy,mode)*fhv : 0.f;
  float hval=(warp_up ? hu : hv)*fcell+(1.f-fcell)*.5f*(hu+hv);
  float mu=0.f,mv=0.f;
  if (fcell<1.f) {
    float fmu=1.f-smooth(25.f,120.f,du),fmv=1.f-smooth(25.f,120.f,dv);
    float fsu=1.f-smooth(140.f,700.f,du),fsv=1.f-smooth(140.f,700.f,dv);
    if (fmu>0.f) mu+=relief_val(v3(.012f*w.x,.002f*w.y,6.1f))*fmu;
    if (fsu>0.f && fmu<1.f) mu+=relief_val(v3(.0025f*w.x,.0005f*w.y,11.3f))*fsu*(1.f-fmu);
    if (fmv>0.f) mv+=relief_val(v3(.002f*w.x,.012f*w.y,8.7f))*fmv;
    if (fsv>0.f && fmv<1.f) mv+=relief_val(v3(.0005f*w.x,.0025f*w.y,13.7f))*fsv*(1.f-fmv);
  }
  float sm=(mu+mv)*heather+mv*slub*1.4f;
  V avg_t=mix(weft_t,warp_t,warp_frac);
  V cell_t=mode==12 ? avg_t : (warp_up ? warp_t : weft_t);
  V tint=mix(avg_t,cell_t,fcell);
  float lmod=bound(1.f-.5f*heather+heather*hval+(1.f-fcell)*.65f*sm,.25f,1.f);
  float st=sat(strength);
  s->base*=mix(rgb(1.f),tint*(occ*lmod),st);
  float rv=sat(s->rough+st*(.04f*hval+.03f*(1.f-occ)+(1.f-fcell)*.06f*sm));
  float ks=lo(strength,2.f); ks*=ks;
  s->rough=sqrtf(sat(rv*rv+ks*(bvar.x*(1.f-fu*fu)+bvar.y*(1.f-fv*fv))));
  return bump;
}
static V grain(Surface *s,const Material *m,V p,float width,const Domain *d,float wear) {
  float strength=m->finish.y;
  V stretch=rgb(1);
  float freq=18,amplitude=.17f;
  switch ((int)m->cone.w) {
    case 1:
      stretch=v3(1,3,1);
      freq=76;
      amplitude=.081f;
      break;
    case 2:
      freq=58;
      amplitude=.036f;
      break;
    case 3:
      freq=28;
      amplitude=.24f;
      break;
    case 4:
      stretch=v3(3,.35f,3);
      freq=9;
      amplitude=.58f;
      break;
    case 5:
      freq=6;
      amplitude=.44f;
      break;
    default: if (m->emit.w>.5f) stretch=v3(.4f,6,1); break;
  }
  float roll=width*fabsf(m->detail.x)*freq;
  V4 r=roll<1.5f ? relief(stretch*p*freq)*(1-smooth(.4f,1.5f,roll)) : (V4){0};
  if (roll<.35f) r+=.47f*relief(stretch*p*(freq*3.81f))*(1-smooth(.1f,.35f,roll));
  float t=r.w*strength;
  s->base*=hi(.1f,1+amplitude*t);
  s->rough=sat(s->rough+.19f*t+wear*sat(.2f+r.w));
  V slope=s->frame.x*r.x+s->frame.y*r.y;
  if (d) {
    V gradient=r.xyz*stretch;
    slope=d->gu*dot(d->ab,gradient)+d->gv*dot(d->ac,gradient);
    slope-=s->frame.z*dot(s->frame.z,slope);
    // Keep the nominal slope bounded under nonuniform texture scaling.
    slope/=sqrtf(hi(1,dot(slope,slope)));
  }
  return slope*(amplitude*strength*.5f);
}
