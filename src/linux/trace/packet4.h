// A traversal specialization for the CPU. Keep the same padded SAH,
// collapse two levels of binary decisions into one four-wide 128-byte node,
// and execute four triangles at a time, in the original leaf order. No change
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
// Node stores a uint32_t immediately after each float[3], so a 16-byte copy
// stays within the 32-byte Node and avoids a multi-instruction scalar gather.
static inline V node_vec(const float *p) {
  V4 v;
  memcpy(&v,p,sizeof v);
  return v.xyz;
}
static inline float min3(V a) { return lo(a.x,lo(a.y,a.z)); }
// Conservative slab exit factor (1 + 2*gamma(3), Ize 2013) so rounding at
// large ray distances never drops a box containing a hit triangle.
static const float SlabGuard=1.0000004f;
static inline float entry(const Slabs *r,const Node *n,float end) {
  V a=(node_vec(n->x)-r->o)*r->inv, b=(node_vec(n->y)-r->o)*r->inv;
  float tnear=hi(r->start,peak(vmin(a,b)));
  float tfar=lo(end,min3(vmax(a,b)));
  return tnear<=tfar*SlabGuard ? tnear : INFINITY;
}

// Woop, Benthin & Wald (2013) watertight ray-triangle shear frame. Canonical
// endpoint ordering keeps shared edges strictly antisymmetric even under FMA,
// with a double-precision fallback on exact float32 cancellation.
typedef struct {
  V o,d;
  unsigned kx,ky,kz;
  float sx,sy,sz;
  bool cull;
} Shear;
static inline Shear shear_ray(Ray r,bool cull) {
  V ad=vabs(r.d);
  unsigned kz=(ad.x>=ad.y && ad.x>=ad.z) ? 0u : (ad.y>=ad.z ? 1u : 2u);
  unsigned kx=kz==2u ? 0u : kz+1u,ky=kx==2u ? 0u : kx+1u;
  float dz=r.d[kz];
  if (dz<0.f) { unsigned tmp=kx; kx=ky; ky=tmp; }
  float sz=dz!=0.f ? 1.f/dz : 0.f;
  return (Shear){r.o,r.d,kx,ky,kz,r.d[kx]*sz,r.d[ky]*sz,sz,cull};
}
// The dz swap and reversed edge order give det = -dot(cross(b-a,c-a),d)/abs(dz).
// Reuse the watertight edges: subtracting a distant vertex can erase thin faces.
static inline bool accepts_face(const Shear *sh,float det) {
  return sh->cull ? det>0.f : det!=0.f;
}
// Plane-equation hit distance from the two shortest edges (anchored at their
// shared vertex). Avoids catastrophic cancellation in Woop's sheared-z sum on
// wide or high-aspect-ratio triangles while keeping Woop's watertight edges.
static inline bool tri_plane_t(V d,V v0,V v1,V v2,V a,V b,V c,float *out) {
  V e0=v1-v0,e1=v2-v1,e2=v0-v2;
  float l0=dot(e0,e0),l1=dot(e1,e1),l2=dot(e2,e2);
  V ng,p;
  if (l0>=l1 && l0>=l2) { ng=cross(e1,e2); p=c; }
  else if (l1>=l2) { ng=cross(e2,e0); p=a; }
  else { ng=cross(e0,e1); p=b; }
  float dn=dot(d,ng),num=dot(p,ng);
  if (fabsf(dn)>=1.e-30f && fabsf(dn)<1.e30f && fabsf(num)<1.e30f) {
    *out=num/dn;
    return true;
  }
  return false;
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
  if (!accepts_face(&sh,det)) return false;
  float t;
  if (!tri_plane_t(sh.d,v0,v1,v2,a,b,c,&t))
    t=(u0*(sh.sz*a[sh.kz])+u1*(sh.sz*b[sh.kz])+u2*(sh.sz*c[sh.kz]))/det;
  if (!(t>start && t<=tmax)) return false;
  *t_out=t; *u_out=u1/det; *v_out=u2/det;
  return true;
}

typedef union {
  struct { V4 x,y,z; };
  V4 c[3];
} Vx4;
typedef int I4 __attribute__((ext_vector_type(4)));
typedef bool Bits4 __attribute__((ext_vector_type(4)));
typedef struct {
  Vx4 a,b,c;
  uint32_t tri[4];
} Set;
typedef struct { unsigned first,count; } Child;
// Inactive lanes hold NaN bounds so near4/far4 propagate NaN and fail the
// slab comparison, keeping Quad an exact two-cache-line (128-byte) record.
typedef struct {
  Vx4 min,max;
  Child lane[4];
} Quad;
static_assert(sizeof(Quad)==128);
struct Packed {
  Child root;
  unsigned groups,sets;
  Quad *nodes;
  Set *leaf;
  Set *close; // non-NULL for deforming two-pose (MotionBit) meshes
};
static inline void put(Vx4 *v,unsigned lane,V p) {
  v->x[lane]=p.x;
  v->y[lane]=p.y;
  v->z[lane]=p.z;
}

// A leaf references either a run of instances in the original order array
// (no bank) or consecutive sets of triangles. Count before allocating (no
// leaf pointer), then emit the same groups and boundaries. Inactive triangle
// lanes are zero-area (calloc); inactive Quad lanes carry NaN bounds.
static Child pack(Packed *p,const Tree *tree,const Bank *bank,const Object *objs,Span span,unsigned node) {
  const Node *root=tree->nodes,*n=root+node;
  if (n->count) {
    if (!bank) {
      // Expand 2..4-instance TLAS leaves into a 4-wide Quad so step4() tests
      // each instance's padded world-space AABB in SIMD before transforming
      // the ray or dividing in object space.
      if (!objs || n->count<2u || n->count>4u) return (Child){n->start,n->count};
      unsigned id=p->groups++;
      if (p->leaf) {
        Quad *q=p->nodes+id;
        V4 nan4=(V4)NAN;
        q->min=(Vx4){{nan4,nan4,nan4}};
        q->max=q->min;
        for (unsigned j=0;j<n->count;j++) {
          Box b=objs[tree->order[n->start+j]].box;
          V pad=vmax(rgb(1.e-7f),vmax(vabs(b.min),vabs(b.max))*0x1p-20f);
          put(&q->min,j,b.min-pad);
          put(&q->max,j,b.max+pad);
          q->lane[j]=(Child){n->start+j,1u};
        }
      }
      return (Child){id,0};
    }
    unsigned count=(n->count+3)/4,first=p->sets;
    p->sets+=count;
    if (p->leaf) {
      const float *v=bank->vertices+8*span.start;
      const float *vc=p->close ? v+8ull*(span.count&CountMask) : NULL;
      for (unsigned j=0;j<n->count;j++) {
        unsigned id=tree->order[n->start+j],lane=j%4;
        const uint32_t *ix=bank->indices+span.index+3*id;
        Set *s=p->leaf+first+j/4;
        put(&s->a,lane,load3(v+8*ix[0]));
        put(&s->b,lane,load3(v+8*ix[1]));
        put(&s->c,lane,load3(v+8*ix[2]));
        s->tri[lane]=id;
        if (vc) {
          Set *sc=p->close+first+j/4;
          put(&sc->a,lane,load3(vc+8*ix[0]));
          put(&sc->b,lane,load3(vc+8*ix[1]));
          put(&sc->c,lane,load3(vc+8*ix[2]));
        }
      }
    }
    return (Child){first,count};
  }
  unsigned id=p->groups++;
  if (p->leaf) {
    Quad *q=p->nodes+id;
    V4 nan4=(V4)NAN;
    q->min=(Vx4){{nan4,nan4,nan4}};
    q->max=q->min;
  }
  for (unsigned j=0;j<2;j++) {
    const Node *kid=root+n->start+j;
    unsigned first=kid->count ? n->start+j : kid->start;
    for (unsigned k=0;k<(kid->count ? 1 : 2);k++) {
      unsigned slot=2*j+k;
      Child link=pack(p,tree,bank,objs,span,first+k);
      if (p->leaf) {
        Quad *q=p->nodes+id;
        put(&q->min,slot,node_vec(root[first+k].x));
        put(&q->max,slot,node_vec(root[first+k].y));
        q->lane[slot]=link;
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

// True when every vertex's open and close positions match bit-for-bit, are
// finite, and are not -0.0f, so mix(a, b, t) == a + (b - a) * t == a exactly.
static bool still_motion(const Bank *bank,Span span) {
  const uint32_t n=span.count&CountMask;
  const float *v0=bank->vertices+8ull*span.start;
  const float *v1=v0+8ull*n;
  for (uint32_t i=0;i<n;i++,v0+=8,v1+=8) {
    for (unsigned k=0;k<3;k++) {
      uint32_t a,b;
      memcpy(&a,v0+k,sizeof a);
      memcpy(&b,v1+k,sizeof b);
      if (a!=b || (a&0x7f800000u)==0x7f800000u || a==0x80000000u) return false;
    }
  }
  return true;
}

static void prepare(Tree *tree,const Bank *bank,const Object *objs,Span span,size_t *available) {
  if (tree->packed || tree->cost>*available || span.length/3>*available/(sizeof(Set)/4)) return;
  const bool moving=bank && (span.count&MotionBit) && !still_motion(bank,span);
  const size_t poses=moving ? 2u : 1u;
  if (moving && span.length/3>*available/(sizeof(Set)/2)) return;
  Packed total={0};
  pack(&total,tree,bank,objs,span,0);
  // Reserve 63 bytes of slack so p->nodes is 64-byte aligned (every 128-byte
  // Quad spans exactly two cache lines) while staying portable with free().
  size_t nodes_bytes=sizeof(Quad)*total.groups;
  size_t leaf_bytes=sizeof(Set)*total.sets*poses;
  tree->cost=sizeof(Packed)+63u+nodes_bytes+leaf_bytes;
  if (tree->cost>*available) return;
  Packed *p=calloc(1,tree->cost);
  if (!p) return;
  *available-=tree->cost;
  uintptr_t base=((uintptr_t)(p+1)+63u)&~(uintptr_t)63u;
  p->nodes=(Quad *)base;
  p->leaf=(Set *)(base+nodes_bytes);
  p->close=moving ? p->leaf+total.sets : NULL;
  p->root=pack(p,tree,bank,objs,span,0);
  tree->packed=p;
  if (bank) pack_stat_add(tree->cost);
}

// Only after dispatch has chosen CPU. Rigid meshes (and still two-pose meshes
// such as stationary grooms) pack one Set per 4 triangles; deforming two-pose
// meshes pack paired open/close Sets. Canopy, alpha-only, or oversized meshes
// fall through to the scalar traversal.
void pt_packs(World *w) {
  const Bank *bank=w->bank;
  size_t budget=96<<20;
  for (unsigned j=0;j<bank->ns/4;j++) {
    const Tree *t=&bank->meshes[j].tree;
    if (t->packed) budget-=t->cost;
  }
  if (w->tree.used>1 || (w->tree.used==1 && w->tree.nodes && w->tree.nodes[0].count>=2u && w->tree.nodes[0].count<=4u))
    prepare(&w->tree,NULL,w->objects,(Span){0},&budget);
  for (unsigned i=0;i<w->count;i++) {
    Object *o=w->objects+i;
    Mesh *m=bank->meshes+o->mesh;
    if (o->canopy || !o->mask) continue;
    // Alpha-mapped instances always take scalar traversal in bvh.c; skip them
    // so alpha-only meshes do not consume the packed BLAS budget.
    if (w->alpha && pt_alpha_binding(&o->m)!=0.f) continue;
    prepare(&m->tree,bank,NULL,m->span,&budget);
    o->packed=m->tree.packed;
  }
}

// Test all four lanes before narrowing the t interval; then resolve equal t by
// object and original triangle number, never packet or lane number.
static inline unsigned mask4(I4 valid) {
  return __builtin_bit_cast(unsigned char,__builtin_convertvector(valid,Bits4))&15;
}
static inline V4 wt_edge4_f32(V4 px,V4 py,V4 qx,V4 qy,I4 *diff_out) {
  // Guard identical endpoints (including inactive zeroed lanes): FMA
  // contraction of x*y - y*x yields a nonzero rounding residual.
  I4 diff=(px!=qx)|(py!=qy);
  I4 flip=(px>qx)|((px==qx)&(py>qy));
  V4 ax=flip ? qx : px,ay=flip ? qy : py,bx=flip ? px : qx,by=flip ? py : qy;
  V4 e=ax*by-ay*bx;
  *diff_out=diff;
  return flip ? -e : e;
}
static inline V4 mix4(V4 a,V4 b,float t) { return a+(b-a)*t; }
static __attribute__((always_inline)) inline bool four_core(
    const Set *s,const Set *sc,unsigned n,const Shear *sh,
    float ox,float oy,float oz,float start,float time,
    unsigned id,Hit *h,bool any,bool moving) {
  const unsigned kx=sh->kx,ky=sh->ky,kz=sh->kz;
  const float sx=sh->sx,sy=sh->sy;
  for (unsigned j=0;j<n;j++,s++) {
    const Set *c2=moving ? sc+j : NULL;
    V4 az=(moving ? mix4(s->a.c[kz],c2->a.c[kz],time) : s->a.c[kz])-oz;
    V4 bz=(moving ? mix4(s->b.c[kz],c2->b.c[kz],time) : s->b.c[kz])-oz;
    V4 cz=(moving ? mix4(s->c.c[kz],c2->c.c[kz],time) : s->c.c[kz])-oz;
    V4 ax=((moving ? mix4(s->a.c[kx],c2->a.c[kx],time) : s->a.c[kx])-ox)-sx*az;
    V4 ay=((moving ? mix4(s->a.c[ky],c2->a.c[ky],time) : s->a.c[ky])-oy)-sy*az;
    V4 bx=((moving ? mix4(s->b.c[kx],c2->b.c[kx],time) : s->b.c[kx])-ox)-sx*bz;
    V4 by=((moving ? mix4(s->b.c[ky],c2->b.c[ky],time) : s->b.c[ky])-oy)-sy*bz;
    V4 cx=((moving ? mix4(s->c.c[kx],c2->c.c[kx],time) : s->c.c[kx])-ox)-sx*cz;
    V4 cy=((moving ? mix4(s->c.c[ky],c2->c.c[ky],time) : s->c.c[ky])-oy)-sy*cz;
    I4 d0,d1,d2;
    V4 u0=wt_edge4_f32(cx,cy,bx,by,&d0);
    V4 u1=wt_edge4_f32(ax,ay,cx,cy,&d1);
    V4 u2=wt_edge4_f32(bx,by,ax,ay,&d2);
    // Exact float32 zero satisfies both >= 0 and <= 0, so defer the double
    // cancellation fallback to surviving candidate lanes. Any lane with a
    // collapsed 2D edge (including inactive zeroed lanes) has zero area.
    I4 same=((u0>=0.f)&(u1>=0.f)&(u2>=0.f))|((u0<=0.f)&(u1<=0.f)&(u2<=0.f));
    unsigned lanes=mask4(same&d0&d1&d2);
    while (lanes) {
      unsigned i=__builtin_ctz(lanes),tri=s->tri[i];
      lanes&=lanes-1u;
      float e0=u0[i],e1=u1[i],e2=u2[i];
      if (__builtin_expect(e0==0.f || e1==0.f || e2==0.f,0)) {
        if (e0==0.f) e0=wt_edge(cx[i],cy[i],bx[i],by[i]);
        if (e1==0.f) e1=wt_edge(ax[i],ay[i],cx[i],cy[i]);
        if (e2==0.f) e2=wt_edge(bx[i],by[i],ax[i],ay[i]);
        if ((e0<0.f || e1<0.f || e2<0.f) && (e0>0.f || e1>0.f || e2>0.f)) continue;
      }
      float det=e0+e1+e2;
      if (!accepts_face(sh,det)) continue;
      V v0=v3(s->a.x[i],s->a.y[i],s->a.z[i]);
      V v1=v3(s->b.x[i],s->b.y[i],s->b.z[i]);
      V v2=v3(s->c.x[i],s->c.y[i],s->c.z[i]);
      if (moving) {
        v0=mix(v0,v3(c2->a.x[i],c2->a.y[i],c2->a.z[i]),time);
        v1=mix(v1,v3(c2->b.x[i],c2->b.y[i],c2->b.z[i]),time);
        v2=mix(v2,v3(c2->c.x[i],c2->c.y[i],c2->c.z[i]),time);
      }
      float ti;
      if (!tri_plane_t(sh->d,v0,v1,v2,v0-sh->o,v1-sh->o,v2-sh->o,&ti))
        ti=(e0*(sh->sz*az[i])+e1*(sh->sz*bz[i])+e2*(sh->sz*cz[i]))/det;
      if (!(ti>start && ti<=h->t)) continue;
      if (ti==h->t && (id>h->id || (id==h->id && tri>=h->tri))) continue;
      *h=(Hit){ti,e1/det,e2/det,id,tri};
      if (any) return true;
    }
  }
  return false;
}
// Keep the scalar bound on the left of the comparison so NaN in an inactive
// Quad lane propagates through to the final slab test (IEEE 754, no fast-math).
static inline V4 near4(Vx4 a,Vx4 b,float start) {
  V4 x=a.x<b.x ? a.x : b.x;
  V4 y=a.y<b.y ? a.y : b.y;
  V4 z=a.z<b.z ? a.z : b.z;
  V4 k=(V4)start>x ? (V4)start : x,l=y>z ? y : z;
  return k>l ? k : l;
}
static inline V4 far4(Vx4 a,Vx4 b,float limit) {
  V4 x=a.x>b.x ? a.x : b.x;
  V4 y=a.y>b.y ? a.y : b.y;
  V4 z=a.z>b.z ? a.z : b.z;
  V4 k=(V4)limit<x ? (V4)limit : x,l=y<z ? y : z;
  return k<l ? k : l;
}
static inline Vx4 slabs4(Vx4 edge,const Slabs *r) {
  return (Vx4){{(edge.x-r->o.x)*r->inv.x,(edge.y-r->o.y)*r->inv.y,(edge.z-r->o.z)*r->inv.z}};
}
// Retire one job, at most three outstanding siblings for two binary levels;
// +1 slot lets the 3/4-hit path append all surviving lanes before popping next.
enum { QuadDepth=2+3*((TreeDepth+1)/2+1) };
typedef struct {
  Child link;
  float entry;
} Job;
// Intersect a 4-wide node, push farther surviving children onto jobs, and
// return the nearest surviving child in *next for direct descent without a
// stack round-trip. On ties, the right (higher-index) child is visited first.
static __attribute__((always_inline)) inline bool step4(
    const Quad *q,Job *jobs,unsigned *top,const Slabs *s,float limit,Child *next) {
  Vx4 a=slabs4(q->min,s),b=slabs4(q->max,s);
  V4 t=near4(a,b,s->start);
  V4 end=far4(a,b,limit);
  unsigned lanes=mask4(t<=end*SlabGuard);
  if (!lanes) return false;
  unsigned first=__builtin_ctz(lanes);
  unsigned rest=lanes&(lanes-1u);
  if (!rest) {
    *next=q->lane[first];
    return true;
  }
  float tv[4];
  memcpy(tv,&t,sizeof tv);
  if (!(rest&(rest-1u))) {
    unsigned second=__builtin_ctz(rest);
    float t0=tv[first],t1=tv[second];
    if (t0<t1) {
      jobs[(*top)++]=(Job){q->lane[second],t1};
      *next=q->lane[first];
    } else {
      jobs[(*top)++]=(Job){q->lane[first],t0};
      *next=q->lane[second];
    }
    return true;
  }
  // 3 or 4 hits: both binary families survived; order them by their nearest
  // surviving child entry so traversal never reads back into tree->nodes.
  float lmin=(lanes&1u) ? ((lanes&2u) ? lo(tv[0],tv[1]) : tv[0]) : tv[1];
  float rmin=(lanes&4u) ? ((lanes&8u) ? lo(tv[2],tv[3]) : tv[2]) : tv[3];
  unsigned order=lmin<rmin ? 2u : 0u;
  unsigned swaps=mask4(t<t.yxwz)&5u;
  unsigned n=*top;
  for (unsigned j=0;j<4;j++) {
    unsigned i=j^order;
    i^=(swaps>>(i&2u))&1u;
    if ((lanes>>i)&1u) jobs[n++]=(Job){q->lane[i],tv[i]};
  }
  *next=jobs[--n].link;
  *top=n;
  return true;
}
static __attribute__((always_inline)) inline void walk4_core(
    const Packed *p,Ray r,const Slabs *s,float time,
    unsigned id,Hit *h,bool any,bool cull,bool moving) {
  Shear sh=shear_ray(r,cull);
  if (!(sh.sz!=0.f && isfinite(sh.sz))) return;
  const float ox=sh.o[sh.kx],oy=sh.o[sh.ky],oz=sh.o[sh.kz];
  const Quad *nodes=p->nodes;
  const Set *leaves=p->leaf;
  const Set *closes=moving ? p->close : NULL;
  Job jobs[QuadDepth];
  unsigned n=0;
  Child cur=p->root;
  for (;;) {
    if (!cur.count) {
      if (step4(nodes+cur.first,jobs,&n,s,h->t,&cur)) continue;
    } else if (four_core(leaves+cur.first,moving ? closes+cur.first : NULL,
                         cur.count,&sh,ox,oy,oz,s->start,time,id,h,any,moving)) {
      return;
    }
    do {
      if (!n) return;
      --n;
    } while (jobs[n].entry>h->t);
    cur=jobs[n].link;
  }
}
static inline void walk4(const Packed *p,Ray r,const Slabs *s,
                         unsigned id,Hit *h,bool any,bool cull) {
  walk4_core(p,r,s,0.f,id,h,any,cull,false);
}
// Out of line so the hot rigid-packed loop in instances() stays compact.
static __attribute__((noinline)) void walk4_motion(
    const Packed *p,Ray r,const Slabs *s,float time,unsigned id,Hit *h,bool any,bool cull) {
  walk4_core(p,r,s,time,id,h,any,cull,true);
}