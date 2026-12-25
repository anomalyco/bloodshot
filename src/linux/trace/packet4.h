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
static inline float entry(Slabs r,const Node *n,float end) {
  V a=(load3(n->x)-r.o)*r.inv, b=(load3(n->y)-r.o)*r.inv;
  float near=hi(r.start,peak(vmin(a,b)));
  float far=lo(end,-peak(-vmax(a,b)));
  return near<=far ? near : INFINITY;
}

typedef struct { V4 x,y,z; } Vx4;
typedef int I4 __attribute__((ext_vector_type(4)));
typedef bool Bits4 __attribute__((ext_vector_type(4)));
typedef struct {
  Vx4 a,ab,ac;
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
        V a=load3(v+8*ix[0]);
        put(&s->a,lane,a);
        put(&s->ab,lane,load3(v+8*ix[1])-a);
        put(&s->ac,lane,load3(v+8*ix[2])-a);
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
static inline Vx4 replicate(V v) { return (Vx4){(V4)v.x,(V4)v.y,(V4)v.z}; }
static inline Vx4 cross4(Vx4 a,Vx4 b) {
  return (Vx4){a.y*b.z-a.z*b.y,a.z*b.x-a.x*b.z,a.x*b.y-a.y*b.x};
}
static inline V4 dot4(Vx4 a,Vx4 b) {
  V4 x=a.x*b.x,y=a.y*b.y,z=a.z*b.z;
  return x+y+z;
}
static inline bool four(const Set *s,unsigned n,Ray r,float start,
                        unsigned id,Hit *h,bool any) {
  Vx4 d=replicate(r.d);
  for (unsigned j=0;j<n;j++,s++) {
    Vx4 z=cross4(d,s->ac),q={r.o.x-s->a.x,r.o.y-s->a.y,r.o.z-s->a.z};
    V4 det=dot4(s->ab,z);
    I4 valid=__builtin_elementwise_abs(det)>=1.e-28f;
    V4 inv=1/(valid ? det : (V4)1),u=dot4(q,z)*inv;
    Vx4 k=cross4(q,s->ab);
    V4 b=dot4(d,k)*inv,t=dot4(s->ac,k)*inv;
    valid&=(u>=0)&(b>=0)&(u+b<=1)&(t>start)&(t<=h->t);
    unsigned lanes=mask4(valid);
    while (lanes) {
      unsigned i=__builtin_ctz(lanes),tri=s->tri[i];
      lanes&=lanes-1;
      if (t[i]>h->t || (t[i]==h->t && (id>h->id || (id==h->id && tri>=h->tri)))) continue;
      *h=(Hit){t[i],u[i],b[i],id,tri};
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
  unsigned lanes=mask4(t<=end)&q->mask;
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
  Job jobs[QuadDepth];
  unsigned n=1;
  jobs[0]=(Job){p->root,s.start};
  while (n) {
    Job job=jobs[--n];
    if (job.entry>h->t) continue;
    Child l=job.link;
    if (l.count) {
      if (four(p->leaf+l.first,l.count,r,s.start,id,h,any)) return;
      continue;
    }
    n=push4(tree,p->nodes+l.first,jobs,n,s,h->t);
  }
}
