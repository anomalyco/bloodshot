#include "fire.h"
#include "air.h"
#include "probes.h"
#include "mat_ext.h"
#include "cloth_microcyl.h"

// Smooth object-space value noise. Derivative is analytic: bump, wetness and
// pigment can share the same field without six shifted evaluations per hit.
static inline float relief_val(V p) { return pt_relief_val(p); }
static V4 relief(V p) {
  V a=__builtin_elementwise_floor(p),u=p-a;
  V du=6*u*(1-u);
  u=u*u*(3-2*u);
  int x=(int)bound(a.x,-2.e9f,2.e9f), y=(int)bound(a.y,-2.e9f,2.e9f), z=(int)bound(a.z,-2.e9f,2.e9f);
  unsigned k=x+379u*y+104729u*z;
  V4 l={uniform(k),uniform(k+1),uniform(k+379),uniform(k+380)};
  k+=104729u;
  V4 h={uniform(k),uniform(k+1),uniform(k+379),uniform(k+380)};
  V4 d=h-l,q=l+u.z*d;
  V2 rows=q.xz+u.x*(q.yw-q.xz);
  return (V4){du.x*lerp(q.y-q.x,q.w-q.z,u.y),du.y*(rows.y-rows.x),
              du.z*lerp(lerp(d.x,d.y,u.x),lerp(d.z,d.w,u.x),u.y),lerp(rows.x,rows.y,u.y)-.5f};
}

#include "surface_detail.h"
// Cache flat, rigid facet frames in world space. Keep both tangent
// orientations (including the handedness test) and the exact same vertex
// arithmetic on the generic path. Never pre-bake a UV/procedural material.
typedef struct {
  V a,ab,ac,edge,other,g,tx,ty;
  V2 st,u,v;
} Triangle;
struct Facet {
  V a,ab,ac,g;
  Axes front,back;
};
static Triangle triangle(const float *a,const float *b,const float *c,unsigned count,float time,Axes axes) {
  Triangle t;
  t.a=vertex(a,count,time);
  t.ab=vertex(b,count,time)-t.a; t.ac=vertex(c,count,time)-t.a;
  t.edge=mul(axes,t.ab); t.other=mul(axes,t.ac);
  t.g=unit(cross(t.edge,t.other));
  t.st=(V2){a[6],a[7]};
  t.u=(V2){b[6]-a[6],b[7]-a[7]}; t.v=(V2){c[6]-a[6],c[7]-a[7]};
  float det=t.u.x*t.v.y-t.u.y*t.v.x;
  t.tx=(t.edge*t.v.y-t.other*t.u.y)*copysignf(1,det);
  t.ty=(t.other*t.u.x-t.edge*t.v.x)*det;
  return t;
}
static bool constant(V a,V b,V c) {
  return a.x==b.x && a.y==b.y && a.z==b.z && a.x==c.x && a.y==c.y && a.z==c.z;
}
static V shading(Axes inv,V n,V g) {
  V q=unit(mul(inv,n));
  return dot(q,q)<.5f ? g : q;
}
static bool eligible(const World *w,const Object *o) {
  const Material *m=&o->m;
  return !o->moves && !o->canopy && !(w->fire && m->close_x.w>=2) && w->bank->meshes[o->mesh].flat &&
      !(w->bank->meshes[o->mesh].span.count&PaintBit) && m->finish.w==0 && m->cone.w!=6 &&
      !m->maps.x && !m->maps.y && !m->maps.z && !m->pbr.x && !m->pbr.y && !m->pbr.z && !m->scatter.w &&
      !m->aux_maps.x && !m->aux_maps.y && !m->aux_maps.z &&
      !m->finish.y && !m->detail.w && !m->z.w && !m->x.w &&
      !(o->ext && ((o->ext->weather_flags&(BS_WEATHER_MOTTLE|BS_WEATHER_TOP|BS_WEATHER_GRIME)) ||
                   o->ext->weave_warp || o->ext->present_bits));
}
void pt_specialize(World *w) {
  pt_packs(w);
  bool clear_shadow=pt_clear_shadow(w);
  w->softboxes=w->light_count && !w->panes && !clear_shadow && !w->mediums && !w->dome && !w->fire && !haze(w->c);
  for (unsigned i=0;i<w->light_count;i++) {
    const Material *m=&w->objects[w->lights[i]].m;
    if (m->finish.w>2 || pt_lamp_has_ignore(m)) w->softboxes=false;
  }
  const Bank *bank=w->bank;
  size_t budget=(32<<20)/sizeof(Facet),n=0;
  for (unsigned i=0;i<w->count && n<budget;i++) {
    Object *o=w->objects+i;
    if (eligible(w,o)) n+=bank->meshes[o->mesh].span.length/3;
  }
  if (n>budget) n=budget;
  if (!n || !(w->cache=malloc(n*sizeof(Facet)))) return;
  Facet *next=w->cache;
  for (unsigned i=0;i<w->count && n;i++) {
    Object *o=w->objects+i;
    if (!eligible(w,o)) continue;
    Span s=bank->meshes[o->mesh].span;
    if (s.length/3>n) continue;
    const float *v=bank->vertices+8*s.start;
    unsigned j=0;
    for (;j<s.length;j+=3) {
      const uint32_t *ix=bank->indices+s.index+j;
      const float *a=v+8*ix[0],*b=v+8*ix[1],*c=v+8*ix[2];
      V normal=load3(a+3);
      Triangle t=triangle(a,b,c,s.count,0,o->open.b);
      V z=shading(o->dual,normal,t.g);
      next[j/3]=(Facet){t.a,t.ab,t.ac,t.g,tangent(z,t.tx,t.ty),tangent(-z,t.tx,t.ty)};
    }
    o->facets=next;
    next+=j/3;
    n-=j/3;
  }
}
typedef struct {
  Triangle t;
  V normal,raw_normal;
  Pose pose;
  Span span;
  const float *a,*b,*c;
} Face;
static Face face(const World *w,Hit h,float time) {
  const Object *o=w->objects+h.id;
  const Mesh *mesh=o->canopy ? o->canopy : w->bank->meshes+o->mesh;
  const Span span=mesh->span;
  const uint32_t *index=w->bank->indices+span.index+3*h.tri;
  const float *v=mesh->posed ? mesh->posed : w->bank->vertices+8*span.start;
  const float *a=v+8*index[0],*b=v+8*index[1],*c=v+8*index[2];
  Pose pose=at_time(o,time);
  Triangle t=triangle(a,b,c,span.count,time,pose.b);
  V na=vertex(a+3,span.count,time),nb=vertex(b+3,span.count,time),nc=vertex(c+3,span.count,time);
  // Exactly preserve a constant normal instead of interpolating roundoff.
  V normal=constant(na,nb,nc) ? na : (1-h.u-h.v)*na+h.u*nb+h.v*nc;
  V n=shading(o->moves ? dual(pose.b) : o->dual,normal,t.g);
  return (Face){t,n,normal,pose,span,a,b,c};
}
// A tube resolves the chord intercepted by the ray. A ribbon represents
// a bed of parallel fibres. Both have the same root-to-tip (+V) axis.
static void strand(Surface *s,Face f,V view,float time) {
  const float *a=f.a,*b=f.b,*c=f.c,*x=a,*y=b;
  if (b[7]==c[7]) x=c;
  else if (a[7]==c[7]) y=c;
  unsigned count=f.span.count;
  V edge=mul(f.pose.b,vertex(x,count,time)-vertex(y,count,time));
  float turn=norm(vertex(x+3,count,time)-vertex(y+3,count,time));
  float radius=norm(edge)/hi(.125f,turn),h=0;
  bool entry=dot(f.t.g,view)>=0;
  V axis=s->frame.y;
  if (a[7]==b[7] && b[7]==c[7]) {
    axis=s->geometric*(entry==(a[7]>.5f) ? 1 : -1);
  } else if (turn>0 && x[7]==y[7] && (a[6]==b[6] || b[6]==c[6] || a[6]==c[6])) {
    float rlen=norm(f.raw_normal);
    V radial=f.normal*(entry ? rlen : -rlen);
    h=pt_fiber_impact(axis,view,radial,edge,turn);
  } else {
    radius=RibbonRadius;
    V v=f.t.other*f.t.u.x-f.t.edge*f.t.v.x;
    v-=s->frame.z*dot(v,s->frame.z);
    if (dot(v,v)>1.e-24f) {
      axis=unit(v)*copysignf(1,dot(axis,v));
      V t=cross(axis,s->frame.z);
      s->frame.x=t*copysignf(1,dot(t,s->frame.x));
    }
  }
  s->front=entry; s->frame.y=axis;
  s->strand=(V2){bound(h,-1,1),entry ? radius : -radius};
  s->base=clip(s->base);
  s->rough=sat(s->rough);
  s->metal=0;
}
// The BSDF has already paid for both walls. Never skip another fibre's
// entry, even in the same mesh. The bias must be small next to a whisker.
float pt_fiber_exit(const World *w,const Surface *s,const Material *m,Ray r,float time,
                    float end,unsigned mask) {
  float radius=s->strand.y;
  if (!radius || fabsf(radius)==RibbonRadius || dot(r.d,s->geometric)>=0) return 0;
  float reach=3*fabsf(radius)/hi(.01f,norm(cross(r.d,s->frame.y)));
  Hit h=pt_hit(w,r,time,mask==Shadow ? NearestShadow : mask,0,lo(reach,end));
  if (!found(h) || &w->objects[h.id].m!=m) return 0;
  if ((dot(face(w,h,time).t.g,r.d)<0)==(radius>0)) return 0;
  return lo(end,h.t+hi(0x1p-19f,h.t*0x1p-18f));
}
// GGX slopes have variance alpha^2/2 per axis, so averaging away a slope
// variance s2 leaves alpha^2 + 2*s2 (Olano and Baker, LEAN mapping).
static inline float widen_rough(float rough,float widen) { return sqrtf(sqrtf(lo(1.f,sq(rough*rough)+widen))); }
static inline float normal_variance(float nlen,float strength,float aa) {
  // The last term is the length lost to 16-bit rounding of a unit normal.
  return 2.f*aa*sq(strength)*hi(0.f,(1.f-nlen)/hi(nlen,.05f)-3.e-5f);
}
// World-space normal error bound for barycentric reconstruction and plane-t on
// large triangles whose vertices sit far from the hit point (32 * 2^-24 = 2^-19).
static inline float tri_pos_err(Axes b,V a,V ab,V ac,V g) {
  V span=vmax(vabs(a),vmax(vabs(a+ab),vabs(a+ac)));
  V werr=vabs(b.x)*span.x+vabs(b.y)*span.y+vabs(b.z)*span.z;
  return 0x1p-19f*dot(vabs(g),werr);
}
Surface pt_surface_yarn(const World *w,Hit h,Ray r,float time,float width,Axes frame,bool raster,bool allow_pom,float yarn) {
  (void)yarn;
  if (pt_is_sphere_hit(w,h.id)) return pt_sphere_surface(w,h,r,time,width,frame,raster);
  const Object *o=w->objects+h.id;
  const Material *m=&o->m;
  if (o->facets) {
    const Facet *t=o->facets+h.tri;
    bool front=dot(t->front.z,r.d)<=0;
    V g=dot(t->g,r.d)>0 ? -t->g : t->g;
    Axes ff=front ? t->front : t->back;
    const BsMatExt *fext=(o->ext && (o->ext->sheer || o->ext->fiber_tt || o->ext->diffuse_trans_color)) ? o->ext : NULL;
    V local=t->a+h.u*t->ab+h.v*t->ac;
    return (Surface){ff,ff,point(o->open,local),local,
      g,clip(m->base.xyz),m->emit.xyz,m->base.w,m->optic.y,0.f,m->emit.w,0,1.f,width,front,
      front ? t->front.z : t->back.z,{1,0},{0,0},0.f,0.f,0.f,rgb(1.f),m->finish.x,NULL,fext,{0},
      tri_pos_err(o->open.b,t->a,t->ab,t->ac,g)};
  }
  Face hit=face(w,h,time);
  const float *a=hit.a,*b=hit.b,*c=hit.c;
  Span span=hit.span;
  Pose pose=hit.pose;
  Triangle t=hit.t;
  V g=t.g,n=hit.normal;
  bool front=dot(n,r.d)<=0;
  if (!front) n=-n;
  if (dot(g,r.d)>0) g=-g;
  if (o->canopy) t.st.y=.5f;
  V2 st=t.st+h.u*t.u+h.v*t.v;
  Axes f=tangent(n,t.tx,t.ty);
  V local=t.a+h.u*t.ab+h.v*t.ac;
  Surface s={f,f,point(pose,local),local,g,m->base.xyz,m->emit.xyz,m->base.w,m->optic.y,0.f,m->emit.w,0,1.f,width,front,n,
      {1,0},{0,0},0.f,0.f,m->base.w,rgb(1.f),m->finish.x,NULL,NULL,{0},
      tri_pos_err(pose.b,t.a,t.ab,t.ac,g)};
  bool inst=m->finish.w==0;
  bool has_maps=m->maps.x || m->maps.y || m->maps.z || m->pbr.x || m->pbr.y || m->pbr.z ||
                m->scatter.w || (inst && (m->aux_maps.x || m->aux_maps.y || m->aux_maps.z));
  // Fast exit for plain untextured smooth instances (no UV footprint, maps,
  // paint, extensions, procedural relief, weathering, wetness, or fire char).
  if (inst && !has_maps && !o->ext && !(span.count&PaintBit) && m->cone.w!=6 &&
      !(m->finish.y>0) && !(m->detail.w>0) && !(m->z.w>0) && !(m->x.w>0) &&
      !(w->fire && m->close_x.w>=2)) {
    s.base=clip(s.base);
    return s;
  }
  Domain d={};
  float paint_dr=0.f,paint_dm=0.f;
  if (span.count&PaintBit) {
    size_t offset=8*pose_vertices(span.count);
    V tint=load3(a+offset);
    s.base*=tint+h.u*(load3(b+offset)-tint)+h.v*(load3(c+offset)-tint);
    d.p=load3(a+offset+3);
    d.ab=load3(b+offset+3)-d.p; d.ac=load3(c+offset+3)-d.p;
    d.p+=h.u*d.ab+h.v*d.ac;
    paint_dr=a[offset+6]+h.u*(b[offset+6]-a[offset+6])+h.v*(c[offset+6]-a[offset+6]);
    float m0=bs_paint_metallic_delta(a[offset+7]);
    float m1=bs_paint_metallic_delta(b[offset+7]);
    float m2=bs_paint_metallic_delta(c[offset+7]);
    paint_dm=m0+h.u*(m1-m0)+h.v*(m2-m0);
  }
  if (m->finish.w==-1 && !m->maps.x) s.base*=st.x;
  // The projected stratum belongs only to the measured image: leave
  // guide lookups, procedural grain and secondary ray cones alone.
  const BsMatExt *ext=inst ? o->ext : NULL;
  uint32_t ext_bits=ext ? ext->present_bits : 0u;
  bool has_ext=ext && (ext_bits || ext->weave_warp);
  bool need_uv=has_maps || has_ext || m->y.w || (m->finish.w==-2 && m->lamp.y);
  float map_width=width;
  UV uv={0};
  if (need_uv) {
    if (raster && w->map_pitch) map_width*=lo(1,w->map_pitch*hi(0,dot(r.d,frame.z)));
    uv=footprint(st,t.u,t.v,t.edge,t.other,r.d,m->maps.w,map_width,frame);
  }
  UV coat_uv=uv;
  float eff_coat=m->finish.x,eff_norm_str=m->detail.y,eff_coat_norm_str=inst ? m->surface.w : 1.f;
  float eff_wear=m->detail.w,eff_weather=m->z.w,eff_height=m->aux_maps.w;
  PtMaskCoord mc={0};
  if (has_ext) {
    V ln=(1-h.u-h.v)*vertex(a+3,span.count,time)+h.u*vertex(b+3,span.count,time)+h.v*vertex(c+3,span.count,time);
    float ln2=dot(ln,ln);
    ln=ln2>1.e-20f ? ln/sqrtf(ln2) : v3(0,0,1);
    float inv_s=1.f/hi(hi(norm(pose.b.x),norm(pose.b.y)),hi(norm(pose.b.z),1.e-6f));
    mc=(PtMaskCoord){uv.xy,uv.dx,uv.dy,s.local,ln,width*inv_s,m->maps.w};
    if (ext_bits&(1u<<BS_MAT_EXT_CLEARCOAT))
      eff_coat=sat(pt_mask_apply1(w->maps,ext->slots[BS_MAT_EXT_CLEARCOAT],eff_coat,mc));
    if (ext_bits&(1u<<BS_MAT_EXT_HEIGHT_SCALE))
      eff_height=hi(0.f,pt_mask_apply1(w->maps,ext->slots[BS_MAT_EXT_HEIGHT_SCALE],eff_height,mc));
  }
  bool use_tri=ext && (ext->weather_flags&BS_WEATHER_TRIPLANAR);
  float tri_scale=use_tri ? ext->triplanar_scale : 0.f;
  V tri_p=use_tri ? point(pose,s.local) : rgb(0);
  if (allow_pom && !use_tri && inst && m->aux_maps.z>0 && eff_height>0 && m->cone.w!=6 &&
      (m->maps.x || m->maps.y || m->maps.z || m->pbr.x || m->pbr.y || m->pbr.z || m->y.w ||
       m->scatter.w || m->aux_maps.x || m->aux_maps.y || has_ext)) {
    uv=pom_uv(w,m->aux_maps.z,eff_height,uv,t.edge,t.other,t.u,t.v,m->maps.w,f,-r.d);
    // Thin glaze (clearcoat <= 0.3) follows substrate POM; thick lacquer stays flush.
    if (eff_coat<=.3f) coat_uv=uv;
    if (has_ext) { mc.uv=uv.xy; mc.dx=uv.dx; mc.dy=uv.dy; }
  }
  if (ext && ext->weave_warp) {
    // Blend both crossing yarn lobes deterministically at intermediate filtered
    // coverage (exact MIS in pt_eval/pt_scatter) to avoid subpixel speckle.
    V4 wf=pt_unpack_unorm4x8(ext->weft_finish);
    float cover=sat(pt_mask_sample1(w->maps,ext->weave_warp,mc));
    if (cover<=1.e-5f) {
      s.base*=wf.xyz; s.rough=wf.w; s.weft=-hi(ext->weft_anisotropy,1.e-6f);
    } else if (cover<1.f-1.e-5f) {
      s.base*=mix(wf.xyz,rgb(1.f),cover);
      s.weft=-hi(ext->weft_anisotropy,1.e-6f);
      s.weft_share=1.f-cover;
      s.weft_rough=wf.w;
    }
    s.swatch=rgb(1.f);
  }
  if (m->maps.x) s.base*=use_tri ? pt_tri_map(w->maps,m->maps.x,tri_p,n,tri_scale,width,true) : read_map(w,m->maps.x,true,uv);
  if (m->maps.z) {
    V finish=use_tri ? pt_tri_map(w->maps,m->maps.z,tri_p,n,tri_scale,width,false) : read_map(w,m->maps.z,false,uv);
    s.rough*=finish.x;
    if (s.weft_share>0.f) s.weft_rough*=finish.x;
    s.tissue=finish.yz;
  }
  if (ext_bits&(1u<<BS_MAT_EXT_SUBSURFACE)) {
    // Explicit subsurface mask overrides the legacy roughness_map.g/.b piggyback.
    s.tissue=(V2){sat(pt_mask_sample1(w->maps,ext->slots[BS_MAT_EXT_SUBSURFACE],mc)),0.f};
  }
  float orm_ao=0.f;
  if (m->pbr.x) {
    V mr=use_tri ? pt_tri_map(w->maps,m->pbr.x,tri_p,n,tri_scale,width,false) : read_map(w,m->pbr.x,false,uv);
    orm_ao=mr.x;
    s.rough*=mr.y; s.metal*=mr.z;
    if (s.weft_share>0.f) s.weft_rough*=mr.y;
  }
  if (m->pbr.y) s.emission*=use_tri ? pt_tri_map(w->maps,m->pbr.y,tri_p,n,tri_scale,width,true) : read_map(w,m->pbr.y,true,uv);
  if (m->pbr.z) s.metal*=(use_tri ? pt_tri_map(w->maps,m->pbr.z,tri_p,n,tri_scale,width,false) : read_map(w,m->pbr.z,false,uv)).x;
  if (inst && m->aux_maps.x) {
    float cr=(use_tri ? pt_tri_map(w->maps,m->aux_maps.x,tri_p,n,tri_scale,width,false) : read_map(w,m->aux_maps.x,false,coat_uv)).x;
    s.coat_rough=sat(s.coat_rough*cr);
  }
  if (inst && m->aux_maps.y) {
    float ao_str=sat(m->spec_tint.w);
    if (ext_bits&(1u<<BS_MAT_EXT_AO_STRENGTH))
      ao_str=sat(pt_mask_apply1(w->maps,ext->slots[BS_MAT_EXT_AO_STRENGTH],ao_str,mc));
    float ao_tex=m->aux_maps.y==m->pbr.x ? orm_ao
        : (use_tri ? pt_tri_map(w->maps,m->aux_maps.y,tri_p,n,tri_scale,width,false) : read_map(w,m->aux_maps.y,false,uv)).x;
    s.ao=lerp(1.f,sat(ao_tex),ao_str);
  }
  if (ext_bits) {
    if (ext_bits&(1u<<BS_MAT_EXT_NORMAL_STRENGTH))
      eff_norm_str=hi(0.f,pt_mask_apply1(w->maps,ext->slots[BS_MAT_EXT_NORMAL_STRENGTH],eff_norm_str,mc));
    if (ext_bits&(1u<<BS_MAT_EXT_COAT_NORMAL_STRENGTH)) {
      PtMaskCoord cmc=mc; cmc.uv=coat_uv.xy; cmc.dx=coat_uv.dx; cmc.dy=coat_uv.dy;
      eff_coat_norm_str=hi(0.f,pt_mask_apply1(w->maps,ext->slots[BS_MAT_EXT_COAT_NORMAL_STRENGTH],eff_coat_norm_str,cmc));
    }
    if (ext_bits&(1u<<BS_MAT_EXT_WEAR))
      eff_wear=sat(pt_mask_apply1(w->maps,ext->slots[BS_MAT_EXT_WEAR],eff_wear,mc));
    if (ext_bits&(1u<<BS_MAT_EXT_WEATHERING))
      eff_weather=sat(pt_mask_apply1(w->maps,ext->slots[BS_MAT_EXT_WEATHERING],eff_weather,mc));
  }
  if (paint_dr!=0.f || paint_dm!=0.f) {
    s.rough=sat(s.rough+paint_dr);
    if (s.weft_share>0.f) s.weft_rough=sat(s.weft_rough+paint_dr);
    s.metal=sat(s.metal+paint_dm);
  }
  if (m->finish.w==0 && m->cone.w==6) {
    strand(&s,hit,-r.d,time);
    return s;
  }
  s.coat=eff_coat;
  if (ext_bits || s.weft_share>0.f || (ext && (ext->sheer || ext->fiber_tt || ext->diffuse_trans_color))) { s.maps=w->maps; s.ext=ext; s.mask=mc; }
  V bump=rgb(0);
  float base_coat_rough=s.coat_rough;
  float aa=ext ? ext->specular_aa : 0.f;
  if (m->maps.y) {
    float flip_y=copysignf(1.f,m->pbr.w),nlen=1.f;
    if (use_tri) {
      bump=pt_tri_normal_delta(w->maps,m->maps.y,tri_p,n,tri_scale,width,flip_y,eff_norm_str,&nlen);
    } else {
      V q=2*read_map(w,m->maps.y,false,uv)-1;
      nlen=norm(q);
      bump=(f.x*q.x+f.y*(q.y*flip_y))*(eff_norm_str/hi(.1f,q.z));
    }
    // Toksvig variance-to-roughness from mipmapped (non-renormalized) tangent normals.
    // RG16 slope maps store Z=1 (length >= 1), so they stay untouched.
    if (aa>0.f) {
      if (use_tri) nlen/=pt_tri_kept(n);
      float widen=normal_variance(nlen,eff_norm_str,aa);
      s.rough=widen_rough(s.rough,widen);
      if (s.weft_share>0.f) s.weft_rough=widen_rough(s.weft_rough,widen);
      if (!(m->scatter.w>0)) {
        s.coat_rough=widen_rough(s.coat_rough,widen);
        s.coat_widen=sq(sq(s.coat_rough))-sq(sq(base_coat_rough));
      }
    } else if (nlen>.05f && nlen<.999f) {
      float s2=(1.f-nlen)/nlen;
      float k=lo(eff_norm_str,1.5f);
      float var=s2*k*k;
      s.rough=sqrtf(sat(s.rough*s.rough+var));
      if (s.weft_share>0.f) s.weft_rough=sqrtf(sat(s.weft_rough*s.weft_rough+var));
      if (!(m->scatter.w>0)) s.coat_rough=sqrtf(sat(s.coat_rough*s.coat_rough+var));
    }
  }
  V coat_bump=rgb(0);
  if (m->scatter.w) {
    float coat_str=eff_coat_norm_str,flip_y=copysignf(1.f,m->pbr.w),cnlen=1.f;
    if (use_tri) {
      coat_bump=pt_tri_normal_delta(w->maps,m->scatter.w,tri_p,n,tri_scale,width,flip_y,coat_str,&cnlen);
    } else {
      V q=2*read_map(w,m->scatter.w,false,coat_uv)-1;
      cnlen=norm(q);
      coat_bump=(f.x*q.x+f.y*(q.y*flip_y))*(coat_str/hi(.1f,q.z));
    }
    if (aa>0.f) {
      s.coat_rough=widen_rough(s.coat_rough,normal_variance(use_tri ? cnlen/pt_tri_kept(n) : cnlen,coat_str,aa));
    } else if (cnlen>.05f && cnlen<.999f) {
      float cs2=(1.f-cnlen)/cnlen;
      float ck=lo(coat_str,1.5f);
      s.coat_rough=sqrtf(sat(s.coat_rough*s.coat_rough+cs2*ck*ck));
    }
  }
  if (m->finish.w==-2 && m->lamp.y) {
    V2 size=m->lamp.xw;
    UV q={(uv.xy-m->cone.zw)/size,uv.dx/size,uv.dy/size};
    float blend=smooth(0,.03f,lo(lo(q.xy.x,1-q.xy.x),lo(q.xy.y,1-q.xy.y)));
    if (blend>0) {
      V slope=2*read_map(w,m->lamp.y,false,q)-1;
      bump=mix(bump,f.x*slope.x+f.y*slope.y,blend);
    }
  }
  float weave_rough_pre=s.rough;
  if (w->fire && m->close_x.w>=2) {
    float spent=o->canopy ? lerp(a[7],a[7+8*(span.count&CountMask)],time) : 0;
    pt_char(w,o,&s,spent);
  }
  if (m->finish.y>0 || eff_wear>0) {
    bool source=span.count&PaintBit;
    float pitch=source ? domain_width(&d,t.edge,t.other,r.d,width,frame) : width;
    V p=(source ? d.p : s.local)*m->detail.x;
    if (m->close_origin.w==2 && (m->cone.w==3 || m->cone.w==7)) p=roll_grain(m,p,pose.b,time);
    if (!m->finish.w && m->cone.w==7) agate(&s,p,pitch*m->detail.x,m->finish.y);
    else if (!m->finish.w && m->cone.w==8) {
      if (m->detail.x>0) {
        UV loops=footprint(st,t.u,t.v,t.edge,t.other,r.d,m->detail.x,width,frame);
        bump+=knit(&s,p,st*m->detail.x,loops,m->finish.y);
      }
    } else if (!m->finish.w && m->cone.w>=9 && m->cone.w<=12) {
      if (m->detail.x>0) {
        UV wm=footprint(st,t.u,t.v,t.edge,t.other,r.d,m->detail.x,width,frame);
        bump+=weave(&s,(int)(m->cone.w+.5f),st,m->detail.x,wm,m->finish.y);
      }
    } else bump+=grain(&s,m,p,pitch,source ? &d : NULL,eff_wear);
  }
  bool has_weather=ext && (ext->weather_flags&(BS_WEATHER_MOTTLE|BS_WEATHER_TOP|BS_WEATHER_GRIME));
  if (eff_weather>0 || m->x.w>0) {
    V4 q=relief(s.p*2.6f)+.31f*relief(s.p*11.7f);
    float stain=sat(.45f+q.w)*eff_weather;
    s.base*=mix(rgb(1),v3(.79f,.66f,.41f),stain);
    s.rough=lerp(s.rough,.87f,stain);
    bump+=stain*(q.x*f.x+q.y*f.y)*.24f;
    if (has_weather) pt_apply_weather(ext,point(pose,s.local),n,width,&s,&bump);
    float wet_src;
    if (m->y.w) {
      bool wet_mesh_uv=ext && (ext->weather_flags&BS_WEATHER_WETNESS_MESH_UV);
      if (use_tri && !wet_mesh_uv) wet_src=pt_tri_map(w->maps,m->y.w,tri_p,n,tri_scale,width,false).x;
      else if (wet_mesh_uv && m->maps.w!=1.f)
        wet_src=read_map(w,m->y.w,false,footprint(st,t.u,t.v,t.edge,t.other,r.d,1.f,map_width,frame)).x;
      else wet_src=read_map(w,m->y.w,false,uv).x;
    } else wet_src=1-smooth(-.15f,.28f,q.w);
    s.water=m->x.w*wet_src;
    float film=sat(s.water);
    if (film>0.f) {
      s.base*=1-.60f*film;
      s.rough=lerp(s.rough,.39f,film);
    }
    if (s.water>.45f) {
      float pool=smooth(.45f,.95f,s.water);
      bump*=1.f-pool;
      if (!(m->scatter.w>0)) s.coat_rough=lerp(s.coat_rough,base_coat_rough,pool);
      if (s.coat_widen>0.f) s.coat_widen=lo(s.coat_widen,hi(0.f,sq(sq(s.coat_rough))-sq(sq(base_coat_rough))));
    }
  } else if (has_weather) {
    pt_apply_weather(ext,point(pose,s.local),n,width,&s,&bump);
  }
  if (dot(bump,bump)>0) {
    V tilted=unit(n+bump);
    if (dot(tilted,r.d)<-1.e-5f) s.frame=tangent(tilted,f.x,f.y);
  }
  if (m->scatter.w) {
    V view=-r.d;
    float cs=dot(coat_bump,view);
    if (cs<0) coat_bump*=lo(1.f,-.8f*dot(n,view)/cs);
    s.coat_frame=tangent(unit(n+coat_bump),f.x,f.y);
  } else s.coat_frame=s.frame;
  if (s.weft_share>0.f) s.weft_rough=sat(s.weft_rough+(s.rough-weave_rough_pre));
  s.base=clip(s.base);
  return s;
}
Surface pt_surface(const World *w,Hit h,Ray r,float time,float width,Axes frame,bool raster,bool allow_pom) {
  return pt_surface_yarn(w,h,r,time,width,frame,raster,allow_pom,-1.f);
}
float pt_sheer_hit_tau(const World *w,Hit h,uint32_t sheer,V dir,float time,V *geom_out,V *pos_out) {
  const Object *o=w->objects+h.id;
  Axes f;
  V g,p;
  if (o->facets) {
    const Facet *t=o->facets+h.tri;
    f=dot(t->front.z,dir)<=0 ? t->front : t->back;
    g=t->g;
    p=point(o->open,t->a+h.u*t->ab+h.v*t->ac);
  } else {
    Face hit=face(w,h,time);
    V n=dot(hit.normal,dir)<0.f ? hit.normal : -hit.normal;
    f=tangent(n,hit.t.tx,hit.t.ty);
    g=hit.t.g;
    p=point(hit.pose,hit.t.a+h.u*hit.t.ab+h.v*hit.t.ac);
  }
  if (geom_out) *geom_out=g;
  if (pos_out) *pos_out=p;
  return pt_cloth_sheer_tau(sheer,f,dir);
}

// World-space Burley diffusion. Project the radial proposal onto the first
// visible patch; searching for the first *matching* patch would go through
// blockers. The two surface points share pigment, but not light or relief.
typedef struct { V p,n,g; } SkinPoint;
static bool receiver(const World *w,unsigned id,V start,V axis,float reach,float time,
                     float width,float side,float metal_u,SkinPoint *out) {
  Ray ray={start,-axis};
  Hit h=pt_hit(w,ray,time,NearestShadow,0,reach);
  if (h.id!=id) return false;
  const Object *o=w->objects+id;
  const Material *m=&o->m;
  bool has_metal_map=m->emit.w>0.f && (m->pbr.x || m->pbr.z);
  if (pt_is_sphere_hit(w,id)) {
    V hp=start-axis*h.t;
    V n=pt_sphere_hit_frame(w->spheres,h.tri,time,axis,&hp);
    if (dot(n,axis)*side<.66f) return false;
    bool has_sss_mask=m->finish.w==0 && o->ext && (o->ext->present_bits&(1u<<BS_MAT_EXT_SUBSURFACE));
    if (has_metal_map || has_sss_mask) {
      Surface ss=pt_sphere_surface(w,h,ray,time,width,basis(-axis),false);
      if (has_sss_mask && ss.tissue.x<.5f) return false;
      if (has_metal_map && (ss.metal>=1.f || (ss.metal>0.f && metal_u<ss.metal))) return false;
    }
    *out=(SkinPoint){hp,n,n};
    return true;
  }
  Face f=face(w,h,time);
  Triangle t=f.t;
  V n=f.normal;
  if (dot(n,axis)*side<.66f || fabsf(dot(t.g,axis))<.66f) return false;
  V g=dot(n,t.g)>0 ? t.g : -t.g;
  const BsMatExt *ext=m->finish.w==0 ? o->ext : NULL;
  bool has_sss_mask=ext && (ext->present_bits&(1u<<BS_MAT_EXT_SUBSURFACE));
  if (m->maps.y || m->maps.z || has_sss_mask || has_metal_map) {
    V2 st=t.st+h.u*t.u+h.v*t.v;
    UV uv=footprint(st,t.u,t.v,t.edge,t.other,-axis,m->maps.w,width,basis(-axis));
    if (has_sss_mask) {
      V lp=t.a+h.u*t.ab+h.v*t.ac;
      V ln=(1-h.u-h.v)*vertex(f.a+3,f.span.count,time)+h.u*vertex(f.b+3,f.span.count,time)+h.v*vertex(f.c+3,f.span.count,time);
      float ln2=dot(ln,ln);
      ln=ln2>1.e-20f ? ln/sqrtf(ln2) : v3(0,0,1);
      float inv_s=1.f/hi(hi(norm(f.pose.b.x),norm(f.pose.b.y)),hi(norm(f.pose.b.z),1.e-6f));
      PtMaskCoord mc={uv.xy,uv.dx,uv.dy,lp,ln,width*inv_s,m->maps.w};
      if (pt_mask_sample1(w->maps,ext->slots[BS_MAT_EXT_SUBSURFACE],mc)<.5f) return false;
    } else if (m->maps.z && read_map(w,m->maps.z,false,uv).y<.5f) return false;
    // Gate remote exits by the OpenPBR dielectric fraction (1 - metallic);
    // rejected probes fall back to local reflection at the entry point.
    if (has_metal_map) {
      float metal=m->emit.w;
      if (m->pbr.x) metal*=read_map(w,m->pbr.x,false,uv).z;
      if (m->pbr.z) metal*=read_map(w,m->pbr.z,false,uv).x;
      if (metal>=1.f || (metal>0.f && metal_u<metal)) return false;
    }
    if (m->maps.y) {
      Axes b=tangent(n,t.tx,t.ty);
      V q=2*read_map(w,m->maps.y,false,uv)-1;
      V slope=(b.x*q.x+b.y*(q.y*copysignf(1.f,m->pbr.w)))*(m->detail.y/hi(.1f,q.z));
      float z=dot(slope,g);
      if (z<0) slope*=lo(1,-.8f*dot(n,g)/z);
      n=unit(n+slope);
    }
  }
  *out=(SkinPoint){start-axis*h.t,n,g};
  return true;
}
#include "subsurface_walk.h"
V pt_diffuse(const World *w,unsigned id,float time,float width,Net n,unsigned key,
             Surface *s,Lobes *l) {
  unsigned salt=n.seed+key+0x9e3779b9u*n.sample;
  if (s->metal>=1.f || uniform(salt^0xdd9d2471u)>=s->tissue.x) return rgb(1);
  float spec=l->pf>0.f ? bound(l->ps+l->pc+l->pf,.25f,.9f)
                       : ((peak(l->f0)>0 || l->ps>0 || l->coat>0) ? bound(l->ps+l->pc,.25f,.6f) : 0);
  if (uniform(salt^0x77ee963fu)<spec) {
    l->kd=rgb(0);
    l->through=0.f;
    if (l->pf>0.f) {
      float gsum=l->ps+l->pc+l->pf;
      l->ps/=gsum;
      l->pc/=gsum;
      l->pf=hi(0.f,1.f-l->ps-l->pc);
    } else {
      float gsum=l->ps+l->pc;
      if (gsum>0) {
        l->ps/=gsum;
        l->pc/=gsum;
      } else {
        l->ps=1;
        l->pc=0;
      }
    }
    return rgb(1/spec);
  }
  // Partition the diffuse base between local diffuse transmission (through)
  // and Christensen-Burley subsurface reflection (1 - through) with an
  // independent draw so scatter()'s z stays uncorrelated with the SSS radius.
  if (l->through>0.f) {
    if (uniform(salt^0x6b3e19c5u)<l->through) {
      float dt_gain=1.f;
      if (l->fuzz_weight>0.f) {
        dt_gain*=1.f-l->fuzz_weight*l->fuzz_ltc.z;
        l->fuzz_weight=0.f;
        l->pf=0.f;
      }
      l->through=1.f;
      l->ps=0.f;
      l->pc=0.f;
      return rgb(dt_gain/(1.f-spec));
    }
    l->through=0.f;
  }
  // Parameterize the three mean free paths by the same stratified
  // radius. The second projection below measures the tissue thickness.
  float mm=l->m->close_z.w;
  V d=peak(l->m->media.xyz)>0 ? vmax((mm>0 ? mm : 1.f)*l->m->media.xyz,rgb(1.e-5f))
                              : vmax(mm*v3(2.353f,.879f,.666f)/(3.5f+100*pow3(vabs(s->base-.33f),4)),rgb(1.e-20f));
  if (l->m->lamp.z<=-1.f) {
    float g=bound(-l->m->lamp.z-2.f,-0.9f,0.9f);
    V u3=v3(draw(n,key+10),uniform(salt^0xa14159e3u),uniform(salt^0x4da7bdbbu));
    V gain=rgb(0);
    SkinPoint at=tissue_random_walk(w,id,s,d,g,time,width,u3,&gain);
    if (peak(gain)<=0.f) return rgb(0);
    // Random-walk SSS already includes mapped pigment via single-scattering albedo.
    l->kd=rgb(s->ao*(1.f-s->metal));
    l->diffuse_rough=0.f;
    if (l->fuzz_weight>0.f) {
      gain*=1.f-l->fuzz_weight*l->fuzz_ltc.z;
      l->fuzz_weight=0.f;
      l->pf=0.f;
    }
    s->p=at.p; s->geometric=at.g;
    l->coat_frame=s->coat_frame=l->frame=s->frame=basis(at.n);
    if (l->coat>0) { l->kd=pt_probe_albedo(l); l->substrate=rgb(1); }
    l->coat_view=l->view=v3(0,0,1);
    l->ps=0;
    l->pc=0;
    l->coat=0;
    return gain/(1-spec);
  }
  float u=draw(n,key+10),a=3*peak(d),k=.82f;
  float tail=(1-u)*(1+k*u),r=-a*logf(tail);
  float dr=a*(1-k+2*k*u)/tail;
  V2 xy=r*disk(uniform(salt^0xa14159e3u),1);
  V p=s->p,axis=s->geometric;
  SkinPoint at={p,l->m->maps.y ? s->frame.z : s->level,axis};
  float reach=.44f*r,dist=r,jac=1;
  V start=p+mul(basis(axis),v3(xy.x,xy.y,reach));
  bool has_metal_map=l->m->emit.w>0.f && (l->m->pbr.x || l->m->pbr.z);
  float metal_u=has_metal_map ? uniform(salt^0x517cc1b7u) : 1.f;
  if (reach>norm(offset(p,axis)-p) && receiver(w,id,start,axis,2*reach,time,width,1,metal_u,&at)) {
    dist=hi(r,norm(at.p-p));
    jac=r/(dist*fabsf(dot(axis,at.g)));
  }
  V e=exp3(-dist/(3*d));
  V gain=.25f*(e+e*e*e)/d*(jac*dr);
  if (s->tissue.y>.15f) {
    SkinPoint back;
    V inside=offset(at.p,-at.g);
    float back_u=has_metal_map ? uniform(salt^0x27d4eb2fu) : 1.f;
    if (receiver(w,id,inside,at.g,12*hi(mm,peak(d)),time,width,-1,back_u,&back)) {
      V share=.5f*s->tissue.y*exp3(-norm(at.p-back.p)/(3*d));
      float chance=peak(share);
      if (uniform(salt^0x4da7bdbbu)<chance) {
        gain*=share/chance;
        at=back;
      } else gain*=(1-share)/(1-chance);
    }
  }
  if (l->fuzz_weight>0.f) {
    gain*=1.f-l->fuzz_weight*l->fuzz_ltc.z;
    l->fuzz_weight=0.f;
    l->pf=0.f;
  }
  s->p=at.p; s->geometric=at.g;
  l->coat_frame=s->coat_frame=l->frame=s->frame=basis(at.n);
  if (l->coat>0) { l->kd=pt_probe_albedo(l); l->substrate=rgb(1); }
  l->coat_view=l->view=v3(0,0,1);
  l->ps=0;
  l->pc=0;
  l->coat=0;
  return gain/(1-spec);
}
