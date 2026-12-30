// A traversal specialization for the CPU. Keep the same padded SAH,
// collapse two levels of binary decisions into one four-wide node, and
// execute four triangles at a time, in the original leaf order. No change
// to world transforms, ties, interpolated geometry or generic traversal.
#pragma once
#include "world.h"

// Same scalar root entry and degeneracy guards for both walks.
typedef struct {
  V o,inv;
  float start;
} Slabs;
static inline Slabs slabs(Ray r,float start) {
  V inv=1.f/((vabs(r.d)>1.e-30f) ? r.d : rgb(1.e-30f));
  return (Slabs){r.o,inv,start};
}
// Conservative slab exit factor (1 + 2*gamma(3), Ize 2013) so rounding at
// large ray distances never drops a box containing a hit triangle.
static const float SlabGuard=1.0000004f;
static inline float entry(Slabs r,const Node *n,float end) {
  V a=(load3(n->x)-r.o)*r.inv, b=(load3(n->y)-r.o)*r.inv;
  float near=hi(r.start,peak(vmin(a,b)));
  float far=lo(end,-peak(-vmax(a,b)));
  return near<=far*SlabGuard ? near : INFINITY;
}

// Woop, Benthin & Wald (2013) watertight ray-triangle shear frame. Canonical
// endpoint ordering keeps shared edges strictly antisymmetric even under FMA,
// with a double-precision fallback on exact float32 cancellation.
typedef struct {
  V o,d;
  unsigned kx,ky,kz;
  float sx,sy,sz;
} Shear;
static inline Shear shear_ray(Ray r) {
  V ad=vabs(r.d);
  unsigned kz=(ad.x>=ad.y && ad.x>=ad.z) ? 0u : (ad.y>=ad.z ? 1u : 2u);
  unsigned kx=kz==2u ? 0u : kz+1u,ky=kx==2u ? 0u : kx+1u;
  float dz=r.d[kz];
  if (dz<0.f) { unsigned tmp=kx; kx=ky; ky=tmp; }
  float sz=dz!=0.f ? 1.f/dz : 0.f;
  return (Shear){r.o,r.d,kx,ky,kz,r.d[kx]*sz,r.d[ky]*sz,sz};
}
// Plane-equation hit distance from the two shortest edges (anchored at their
// shared vertex). Avoids catastrophic cancellation in Woop's sheared-z sum on
// wide or high-aspect-ratio triangles while keeping Woop's watertight edges.
static inline float tri_plane_t(V d,V v0,V v1,V v2,V a,V b,V c,float fallback) {
  V e0=v1-v0,e1=v2-v1,e2=v0-v2;
  float l0=dot(e0,e0),l1=dot(e1,e1),l2=dot(e2,e2);
  V ng,p;
  if (l0>=l1 && l0>=l2) { ng=cross(e1,e2); p=c; }
  else if (l1>=l2) { ng=cross(e2,e0); p=a; }
  else { ng=cross(e0,e1); p=b; }
  float dn=dot(d,ng),num=dot(p,ng);
  if (fabsf(dn)>=1.e-30f && fabsf(dn)<1.e30f && fabsf(num)<1.e30f) return num/dn;
  return fallback;
}
static inline float wt_edge(float px,float py,float qx,float qy) {
  // Guard identical endpoints: FMA contraction of x*y - y*x can be nonzero.
  if (px==qx && py==qy) return 0.f;
  bool flip=(px>qx) || (px==qx && py>qy);
  float ax=flip ? qx : px,ay=flip ? qy : py,bx=flip ? px : qx,by=flip ? py : qy;
  float e=ax*by-ay*bx;
  if (e==0.f)
    e=(float)((double)ax*(double)by-(double)ay*(double)bx);
  return flip ? -e : e;
}
static inline bool tri_hit_wt(Shear sh,V v0,V v1,V v2,float start,float tmax,
                              float *t_out,float *u_out,float *v_out) {
  if (!(sh.sz!=0.f && isfinite(sh.sz))) return false;
  V a=v0-sh.o,b=v1-sh.o,c=v2-sh.o;
  float ax=a[sh.kx]-sh.sx*a[sh.kz],ay=a[sh.ky]-sh.sy*a[sh.kz];
  float bx=b[sh.kx]-sh.sx*b[sh.kz],by=b[sh.ky]-sh.sy*b[sh.kz];
  float cx=c[sh.kx]-sh.sx*c[sh.kz],cy=c[sh.ky]-sh.sy*c[sh.kz];
  float u0=wt_edge(cx,cy,bx,by);
  float u1=wt_edge(ax,ay,cx,cy);
  float u2=wt_edge(bx,by,ax,ay);
  if ((u0<0.f || u1<0.f || u2<0.f) && (u0>0.f || u1>0.f || u2>0.f)) return false;
  float det=u0+u1+u2;
  if (det==0.f) return false;
  float tw=(u0*(sh.sz*a[sh.kz])+u1*(sh.sz*b[sh.kz])+u2*(sh.sz*c[sh.kz]))/det;
  float t=tri_plane_t(sh.d,v0,v1,v2,a,b,c,tw);
  if (!(t>start && t<=tmax)) return false;
  *t_out=t; *u_out=u1/det; *v_out=u2/det;
  return true;
}

typedef struct { V4 x,y,z; } Vx4;
typedef int I4 __attribute__((ext_vector_type(4)));
typedef bool Bits4 __attribute__((ext_vector_type(4)));
typedef struct {
  Vx4 a,b,c;
  uint32_t tri[4];
} Set;
typedef struct { unsigned first,count; } Child;
typedef struct {
  Vx4 min,max;
  Child lane[4];
  unsigned pair,mask;
} Quad;
struct Packed {
  Child root;
  unsigned groups,sets;
  Set *leaf;
  Quad nodes[];
};
static_assert(sizeof(Packed)%_Alignof(Set)==0 && sizeof(Quad)%_Alignof(Set)==0);
static inline void put(Vx4 *v,unsigned lane,V p) {
  v->x[lane]=p.x;
  v->y[lane]=p.y;
  v->z[lane]=p.z;
}

// A leaf references either a run of instances in the original order array
// (no bank) or consecutive sets of triangles. Count before allocating (no
// leaf pointer), then emit the same groups and boundaries. Inactive lanes
// are zero-area triangles (calloc) or masked out.
static Child pack(Packed *p,const Tree *tree,const Bank *bank,Span span,unsigned node) {
  const Node *root=tree->nodes,*n=root+node;
  if (n->count) {
    if (!bank) return (Child){n->start,n->count};
    unsigned count=(n->count+3)/4,first=p->sets;
    p->sets+=count;
    if (p->leaf) {
      const float *v=bank->vertices+8*span.start;
      for (unsigned j=0;j<n->count;j++) {
        unsigned id=tree->order[n->start+j],lane=j%4;
        const uint32_t *ix=bank->indices+span.index+3*id;
        Set *s=p->leaf+first+j/4;
        put(&s->a,lane,load3(v+8*ix[0]));
        put(&s->b,lane,load3(v+8*ix[1]));
        put(&s->c,lane,load3(v+8*ix[2]));
        s->tri[lane]=id;
      }
    }
    return (Child){first,count};
  }
  unsigned id=p->groups++;
  for (unsigned j=0;j<2;j++) {
    const Node *kid=root+n->start+j;
    unsigned first=kid->count ? n->start+j : kid->start;
    for (unsigned k=0;k<(kid->count ? 1 : 2);k++) {
      unsigned slot=2*j+k;
      Child link=pack(p,tree,bank,span,first+k);
      if (p->leaf) {
        Quad *q=p->nodes+id;
        put(&q->min,slot,load3(root[first+k].x));
        put(&q->max,slot,load3(root[first+k].y));
        q->lane[slot]=link;
        q->pair=n->start;
        q->mask|=1u<<slot;
      }
    }
  }
  return (Child){id,0};
}

#ifndef _WIN32
static _Thread_local uint64_t pack_built, pack_bytes;
static inline void pack_stat_add(size_t bytes) { pack_built++; pack_bytes += (uint64_t)bytes; }
uint64_t bloodshot_trace_pack_stats(uint64_t *out, uint64_t len) {
  if (!out || len < 2) return 0;
  out[0] = pack_built;
  out[1] = pack_bytes;
  return 1;
}
#else
static inline void pack_stat_add(size_t bytes) { (void)bytes; }
#endif

static void prepare(Tree *tree,const Bank *bank,Span span,size_t *available) {
  if (tree->packed || tree->cost>*available || span.length/3>*available/(sizeof(Set)/4)) return;
  Packed total={0};
  pack(&total,tree,bank,span,0);
  size_t offset=sizeof(Packed)+sizeof(Quad)*total.groups;
  tree->cost=offset+sizeof(Set)*total.sets;
  if (tree->cost>*available) return;
  Packed *p=calloc(1,tree->cost);
  if (!p) return;
  *available-=tree->cost;
  p->leaf=(void *)((char *)p+offset);
  p->root=pack(p,tree,bank,span,0);
  tree->packed=p;
  if (bank) pack_stat_add(tree->cost);
}

// Only after dispatch has chosen CPU. Static here means object-space
// vertices; animating instances share a packet. Unsupported or oversized
// meshes fall through to the same scalar traversal as the generic PSO.
void pt_packs(World *w) {
  const Bank *bank=w->bank;
  size_t budget=96<<20;
  for (unsigned j=0;j<bank->ns/4;j++) {
    const Tree *t=&bank->meshes[j].tree;
    if (t->packed) budget-=t->cost;
  }
  if (w->tree.used>1) prepare(&w->tree,NULL,(Span){0},&budget);
  for (unsigned i=0;i<w->count;i++) {
    Object *o=w->objects+i;
    Mesh *m=bank->meshes+o->mesh;
    if ((m->span.count&MotionBit) || o->canopy || !o->mask) continue;
    // Alpha-mapped instances always take scalar traversal in bvh.c; skip them
    // so alpha-only meshes do not consume the packed BLAS budget.
    if (w->alpha && pt_alpha_binding(&o->m)!=0.f) continue;
    prepare(&m->tree,bank,m->span,&budget);
    o->packed=m->tree.packed;
  }
}

// Preserve cross contraction and the scalar dot's separate products. Test
// all four lanes before narrowing the t interval; then resolve equal t by
// object and original triangle number, never packet or lane number.
static inline unsigned mask4(I4 valid) {
  return __builtin_bit_cast(unsigned char,__builtin_convertvector(valid,Bits4))&15;
}
static inline V4 axis4(Vx4 v,unsigned k) { return k==0u ? v.x : (k==1u ? v.y : v.z); }
static inline V4 wt_edge4(V4 px,V4 py,V4 qx,V4 qy) {
  // Guard identical endpoints (including inactive zeroed lanes): FMA
  // contraction of x*y - y*x yields a nonzero rounding residual.
  I4 diff=(px!=qx)|(py!=qy);
  I4 flip=(px>qx)|((px==qx)&(py>qy));
  V4 ax=flip ? qx : px,ay=flip ? qy : py,bx=flip ? px : qx,by=flip ? py : qy;
  V4 e=ax*by-ay*bx;
  unsigned z=mask4((e==0.f)&diff);
  while (z) {
    unsigned i=__builtin_ctz(z);
    z&=z-1;
    e[i]=(float)((double)ax[i]*(double)by[i]-(double)ay[i]*(double)bx[i]);
  }
  return diff ? (flip ? -e : e) : (V4)0.f;
}
static inline bool four(const Set *s,unsigned n,Shear sh,float start,
                        unsigned id,Hit *h,bool any) {
  if (!(sh.sz!=0.f && isfinite(sh.sz))) return false;
  float ox=sh.o[sh.kx],oy=sh.o[sh.ky],oz=sh.o[sh.kz];
  for (unsigned j=0;j<n;j++,s++) {
    V4 az=axis4(s->a,sh.kz)-oz,bz=axis4(s->b,sh.kz)-oz,cz=axis4(s->c,sh.kz)-oz;
    V4 ax=(axis4(s->a,sh.kx)-ox)-sh.sx*az,ay=(axis4(s->a,sh.ky)-oy)-sh.sy*az;
    V4 bx=(axis4(s->b,sh.kx)-ox)-sh.sx*bz,by=(axis4(s->b,sh.ky)-oy)-sh.sy*bz;
    V4 cx=(axis4(s->c,sh.kx)-ox)-sh.sx*cz,cy=(axis4(s->c,sh.ky)-oy)-sh.sy*cz;
    V4 u0=wt_edge4(cx,cy,bx,by);
    V4 u1=wt_edge4(ax,ay,cx,cy);
    V4 u2=wt_edge4(bx,by,ax,ay);
    V4 det=u0+u1+u2;
    I4 valid=(((u0>=0.f)&(u1>=0.f)&(u2>=0.f))|((u0<=0.f)&(u1<=0.f)&(u2<=0.f)))&(det!=0.f);
    unsigned lanes=mask4(valid);
    while (lanes) {
      unsigned i=__builtin_ctz(lanes),tri=s->tri[i];
      lanes&=lanes-1;
      V v0=v3(s->a.x[i],s->a.y[i],s->a.z[i]);
      V v1=v3(s->b.x[i],s->b.y[i],s->b.z[i]);
      V v2=v3(s->c.x[i],s->c.y[i],s->c.z[i]);
      float tw=(u0[i]*(sh.sz*az[i])+u1[i]*(sh.sz*bz[i])+u2[i]*(sh.sz*cz[i]))/det[i];
      float ti=tri_plane_t(sh.d,v0,v1,v2,v0-sh.o,v1-sh.o,v2-sh.o,tw);
      if (!(ti>start && ti<=h->t)) continue;
      if (ti==h->t && (id>h->id || (id==h->id && tri>=h->tri))) continue;
      *h=(Hit){ti,u1[i]/det[i],u2[i]/det[i],id,tri};
      if (any) return true;
    }
  }
  return false;
}
static inline V4 near4(Vx4 a,Vx4 b,float start) {
  V4 x=a.x<b.x ? a.x : b.x;
  V4 y=a.y<b.y ? a.y : b.y;
  V4 z=a.z<b.z ? a.z : b.z;
  V4 k=x>start ? x : start,l=y>z ? y : z;
  return k>l ? k : l;
}
static inline Vx4 slabs4(Vx4 edge,Slabs r) {
  return (Vx4){(edge.x-r.o.x)*r.inv.x,(edge.y-r.o.y)*r.inv.y,(edge.z-r.o.z)*r.inv.z};
}
// Jobs kept in exactly the scalar traversal order. Even the order of very
// near-coincident surfaces can matter: roundoff in a slab entry vs actual
// intersection affects pruning. On ties, the right child is visited first.
// Retire one job, at most three outstanding siblings for two binary levels.
enum { QuadDepth=1+3*((TreeDepth+1)/2) };
typedef struct {
  Child link;
  float entry;
} Job;
static inline unsigned push4(const Tree *tree,const Quad *q,Job *jobs,unsigned n,Slabs s,float limit) {
  Vx4 a=slabs4(q->min,s),b=slabs4(q->max,s);
  V4 t=near4(a,b,s.start);
  V4 end=-near4((Vx4){-a.x,-a.y,-a.z},(Vx4){-b.x,-b.y,-b.z},-limit);
  unsigned lanes=mask4(t<=end*SlabGuard)&q->mask;
  if (!(lanes&(lanes-1))) {
    if (lanes) {
      unsigned i=__builtin_ctz(lanes);
      jobs[n++]=(Job){q->lane[i],t[i]};
    }
    return n;
  }
  // Child bounds lie within their parent's expanded bounds. Only evaluate
  // the binary parent entries if *both* families survived their slab test.
  unsigned order=0;
  if ((lanes&3) && (lanes&12)) {
    const Node *root=tree->nodes+q->pair;
    if (entry(s,root,limit)<entry(s,root+1,limit)) order=2;
  }
  // Swap lanes in pairs to put the farther hit on the stack first.
  unsigned swaps=mask4(t<t.yxwz)&5;
  for (unsigned j=0;j<4;j++) {
    unsigned i=j^order;
    i^=(swaps>>(i&2))&1;
    jobs[n]=(Job){q->lane[i],t[i]};
    n+=(lanes>>i)&1;
  }
  return n;
}
static inline void walk4(const Tree *tree,const Packed *p,Ray r,Slabs s,
                         unsigned id,Hit *h,bool any) {
  Shear sh=shear_ray(r);
  Job jobs[QuadDepth];
  unsigned n=1;
  jobs[0]=(Job){p->root,s.start};
  while (n) {
    Job job=jobs[--n];
    if (job.entry>h->t) continue;
    Child l=job.link;
    if (l.count) {
      if (four(p->leaf+l.first,l.count,sh,s.start,id,h,any)) return;
      continue;
    }
    n=push4(tree,p->nodes+l.first,jobs,n,s,h->t);
  }
}
