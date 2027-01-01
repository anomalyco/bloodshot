// Binned SAH with adjacent siblings. Nodes are storage-buffer ready (two
// vec3/u32 pairs); both implementations use the same bounds and tie order.
#include "packet4.h"
#include "sampling.h"

static _Thread_local uint32_t cov_key;
void pt_set_coverage_key(uint32_t key) { cov_key=key; }
static inline uint32_t cov_bits(float x) { uint32_t u; memcpy(&u,&x,sizeof u); return u; }
// Draw stochastic coverage once per world-space ray and sample so a glass
// probe and its continuation ray agree on the same mask outcome.
static inline uint32_t ray_cov_key(Ray r) {
  uint32_t vx=cov_bits(r.o.x)*0x9e3779b9u^cov_bits(r.d.x)*0x27d4eb2du;
  uint32_t vy=cov_bits(r.o.y)*0x85ebca6bu^cov_bits(r.d.y)*0x94d049bbu;
  uint32_t vz=cov_bits(r.o.z)*0xc2b2ae35u^cov_bits(r.d.z)*0x369dea0fu;
  return cov_key^hash32(vx^vy^vz);
}
static inline bool alpha_covered(const World *w,const Object *o,const float *v,uint32_t tag,
                                 const uint32_t *ix,uint32_t id,uint32_t tri,float u,float b,
                                 float binding,uint32_t rkey) {
  const float *v0=v+8ull*ix[0],*v1=v+8ull*ix[1],*v2=v+8ull*ix[2];
  V2 a={v0[6],v0[7]};
  V2 uv=a+((V2){v1[6],v1[7]}-a)*u+((V2){v2[6],v2[7]}-a)*b;
  float sc=o->m.maps.w;
  V2 st={bound(uv.x*sc,-1.e30f,1.e30f),bound(-uv.y*sc+1.f,-1.e30f,1.e30f)};
  float alpha=sat(pt_tex_level(w->maps,binding,st,0.f));
  if (tag&PaintBit) {
    size_t off=8ull*pose_vertices(tag);
    float a0=bs_paint_vertex_alpha(v0[off+7]);
    float a1=bs_paint_vertex_alpha(v1[off+7]);
    float a2=bs_paint_vertex_alpha(v2[off+7]);
    alpha*=sat(a0+u*(a1-a0)+b*(a2-a0));
  }
  if (o->m.optic.w>0.f) return alpha>=o->m.optic.w;
  return alpha>uniform(rkey^hash32(id+0x1cc3u)^hash32(tri+0x2351u));
}

enum { Bins=12, ParMin=16384, ParSlices=32, MaxTasks=64 };
typedef struct {
  Box bounds;
  unsigned n;
} Bin;
static inline Box merge(Box a,Box b) {
  return (Box){vmin(a.min,b.min),vmax(a.max,b.max)};
}
static inline float area(Box box) {
  V d=vmax(box.max-box.min,rgb(0));
  return dot(d,d.yzx);
}
static inline unsigned bin_val(float sum,float scale,float base) {
  float x=(sum-base)*scale;
  if (__builtin_expect(!isfinite(x),0)) return x>0 ? Bins-1 : 0;
  return (unsigned)bound(x,0,Bins-1);
}
static inline void bounds_of(const Box *pb,unsigned n,Box *box_out,Box *c_out) {
  Box box=empty_box(),c=empty_box();
  for (unsigned j=0;j<n;j++) {
    Box b=pb[j];
    box=merge(box,b);
    c=include(c,b.max+b.min);
  }
  *box_out=box;
  *c_out=c;
}
static inline void bin_range(const Box *pb,unsigned n,const bool active[3],const float sc[3],
                             unsigned nactive,V cmin,Bin bins[3][Bins]) {
  for (unsigned k=0;k<3;k++)
    if (active[k])
      for (unsigned j=0;j<Bins;j++) bins[k][j]=(Bin){empty_box(),0};
  if (nactive==3) {
    float bx=cmin.x,by=cmin.y,bz=cmin.z;
    float sx=sc[0],sy=sc[1],sz=sc[2];
    for (unsigned j=0;j<n;j++) {
      Box bb=pb[j];
      V ctr=bb.max+bb.min;
      Bin *qx=bins[0]+bin_val(ctr.x,sx,bx);
      Bin *qy=bins[1]+bin_val(ctr.y,sy,by);
      Bin *qz=bins[2]+bin_val(ctr.z,sz,bz);
      qx->n++; qx->bounds=merge(qx->bounds,bb);
      qy->n++; qy->bounds=merge(qy->bounds,bb);
      qz->n++; qz->bounds=merge(qz->bounds,bb);
    }
  } else if (nactive) {
    for (unsigned j=0;j<n;j++) {
      Box bb=pb[j];
      V ctr=bb.max+bb.min;
      for (unsigned k=0;k<3;k++) if (active[k]) {
        Bin *q=bins[k]+bin_val(ctr[k],sc[k],cmin[k]);
        q->n++;
        q->bounds=merge(q->bounds,bb);
      }
    }
  }
}
typedef struct {
  const Box *pb;
  unsigned n,nactive;
  bool active[3];
  float sc[3];
  V cmin;
  Bin (*part)[3][Bins];
} BinCtx;
static void bin_slice(void *ptr,unsigned s) {
  const BinCtx *bc=ptr;
  unsigned a=(unsigned)((uint64_t)s*bc->n/ParSlices);
  unsigned b=(unsigned)((uint64_t)(s+1)*bc->n/ParSlices);
  bin_range(bc->pb+a,b-a,bc->active,bc->sc,bc->nactive,bc->cmin,bc->part[s]);
}
// Keep the ~54 KiB per-slice histogram out of recursive split()'s stack frame.
static __attribute__((noinline)) void bin_parallel(
    const Box *pb,unsigned n,const bool active[3],const float sc[3],
    unsigned nactive,V cmin,Bin bins[3][Bins]) {
  Bin part[ParSlices][3][Bins];
  BinCtx bc={.pb=pb,.n=n,.nactive=nactive,.cmin=cmin,.part=part};
  for (unsigned k=0;k<3;k++) { bc.active[k]=active[k]; bc.sc[k]=sc[k]; }
  bs_rows(ParSlices,bin_slice,&bc);
  // Reduce in slice order so even signed-zero ties match sequential binning.
  for (unsigned k=0;k<3;k++) if (active[k]) {
    for (unsigned j=0;j<Bins;j++) bins[k][j]=part[0][k][j];
    for (unsigned s=1;s<ParSlices;s++)
      for (unsigned j=0;j<Bins;j++) {
        bins[k][j].n+=part[s][k][j].n;
        bins[k][j].bounds=merge(bins[k][j].bounds,part[s][k][j].bounds);
      }
  }
}
// Partition `boxes` in place alongside `order` so every node does two
// sequential streaming passes (fused 3-axis binning, then partition with
// child-bounds accumulation) instead of five indirect gathers.
static bool split_once(Box *boxes,uint32_t *order,unsigned first,unsigned n,unsigned depth,
                       Box box,Box c,bool par_bin,Node *out,unsigned *mid_out,
                       Box *lb_out,Box *lc_out,Box *rb_out,Box *rc_out) {
  // Expand conservatively even for a zero-width panel.
  V pad=vmax(rgb(1.e-7f),vmax(vabs(box.min),vabs(box.max))*0x1p-20f);
  V a=box.min-pad,b=box.max+pad;
  *out=(Node){{a.x,a.y,a.z},first,{b.x,b.y,b.z},n};
  if (n<=4 || depth==TreeDepth) return false;
  Box *pb=boxes+first;
  uint32_t *ids=order+first;
  bool active[3];
  float sc[3]={0,0,0};
  unsigned nactive=0;
  for (unsigned k=0;k<3;k++) {
    float width=c.max[k]-c.min[k];
    active[k]=(width>=1.e-25f) && isfinite(width);
    if (active[k]) { sc[k]=Bins/width; nactive++; }
  }
  Bin bins[3][Bins];
  if (par_bin && n>=65536u && nactive) bin_parallel(pb,n,active,sc,nactive,c.min,bins);
  else bin_range(pb,n,active,sc,nactive,c.min,bins);
  unsigned axis=0,cut=0;
  float best=FLT_MAX,scale=0;
  for (unsigned k=0;k<3;k++) {
    if (!active[k]) continue;
    float costs[Bins];
    Box l=empty_box(),r=empty_box();
    unsigned ln=0,rn=0;
    for (unsigned j=0;j<Bins-1;j++) {
      l=merge(l,bins[k][j].bounds);
      costs[j]=area(l)*(ln+=bins[k][j].n);
    }
    for (unsigned j=Bins-1;j>0;j--) {
      r=merge(r,bins[k][j].bounds);
      rn+=bins[k][j].n;
      float cost=costs[j-1]+area(r)*rn;
      if (rn && rn<n && cost<best) {
        axis=k;
        cut=j;
        best=cost;
        scale=sc[k];
      }
    }
  }
  if (n<=12 && best>=area(box)*(n-1)) return false;
  unsigned mid=0;
  Box lb=empty_box(),lc=empty_box(),rb=empty_box(),rc=empty_box();
  if (cut) {
    float base=c.min[axis];
    for (unsigned j=0;j<n;j++) {
      Box bb=pb[j];
      V ctr=bb.max+bb.min;
      if (bin_val(ctr[axis],scale,base)<cut) {
        lb=merge(lb,bb);
        lc=include(lc,ctr);
        uint32_t tmp=ids[j]; ids[j]=ids[mid]; ids[mid]=tmp;
        pb[j]=pb[mid]; pb[mid]=bb;
        mid++;
      } else {
        rb=merge(rb,bb);
        rc=include(rc,ctr);
      }
    }
  }
  if (!mid || mid==n) {
    mid=n/2;
    bounds_of(pb,mid,&lb,&lc);
    bounds_of(pb+mid,n-mid,&rb,&rc);
  }
  *mid_out=mid; *lb_out=lb; *lc_out=lc; *rb_out=rb; *rc_out=rc;
  return true;
}
static void split(Tree *t,Box *boxes,unsigned node,unsigned first,unsigned n,
                  unsigned depth,Box box,Box c) {
  unsigned mid=0;
  Box lb,lc,rb,rc;
  Node *out=t->nodes+node;
  if (!split_once(boxes,t->order,first,n,depth,box,c,false,out,&mid,&lb,&lc,&rb,&rc)) return;
  out->count=0;
  out->start=t->used;
  t->used+=2;
  split(t,boxes,out->start,first,mid,depth+1,lb,lc);
  split(t,boxes,out->start+1,first+mid,n-mid,depth+1,rb,rc);
}

typedef struct {
  Node node;
  Box box,c,lb,lc,rb,rc;
  unsigned first,n,depth,mid,left,right,dst_base,sub_used;
  uint8_t kind; // 0=internal, 1=leaf, 2=task
} Skel;
typedef struct {
  Box *boxes;
  uint32_t *order;
  Skel *skel;
  const unsigned *list;
  Node *scratch,*dst;
} ParCtx;
static void skel_split_lane(void *ptr,unsigned i) {
  const ParCtx *pc=ptr;
  Skel *s=pc->skel+pc->list[i];
  if (!split_once(pc->boxes,pc->order,s->first,s->n,s->depth,s->box,s->c,false,
                  &s->node,&s->mid,&s->lb,&s->lc,&s->rb,&s->rc))
    s->kind=1;
}
static void subtree_lane(void *ptr,unsigned i) {
  const ParCtx *pc=ptr;
  Skel *s=pc->skel+pc->list[i];
  Tree sub={.nodes=pc->scratch+2ull*s->first,.order=pc->order,.used=1};
  split(&sub,pc->boxes,0,s->first,s->n,s->depth,s->box,s->c);
  s->sub_used=sub.used;
}
static void relocate_lane(void *ptr,unsigned i) {
  const ParCtx *pc=ptr;
  const Skel *s=pc->skel+pc->list[i];
  if (s->sub_used<=1) return;
  const Node *src=pc->scratch+2ull*s->first+1;
  Node *dst=pc->dst+s->dst_base;
  uint32_t shift=s->dst_base-1,cnt=s->sub_used-1;
  for (uint32_t j=0;j<cnt;j++) {
    Node nd=src[j];
    if (!nd.count) nd.start+=shift;
    dst[j]=nd;
  }
}
static void assign_skel(Tree *t,Skel *skel,const Node *scratch,unsigned si,unsigned dst) {
  Skel *s=skel+si;
  if (s->kind==2) {
    Node root=scratch[2ull*s->first];
    s->dst_base=t->used;
    if (!root.count) root.start+=t->used-1;
    t->nodes[dst]=root;
    t->used+=s->sub_used-1;
  } else if (s->kind==1) {
    t->nodes[dst]=s->node;
  } else {
    unsigned pair=t->used;
    t->used+=2;
    s->node.count=0;
    s->node.start=pair;
    t->nodes[dst]=s->node;
    assign_skel(t,skel,scratch,s->left,pair);
    assign_skel(t,skel,scratch,s->right,pair+1);
  }
}
// Expand the top of the tree breadth-first, build disjoint subtrees in parallel
// into scratch (each [first, first+n) owns [2*first, 2*(first+n)-1)), then
// splice them back in exact sequential DFS order for a byte-identical layout.
static void build_parallel(Tree *t,Box *boxes,uint32_t n,Box box,Box c) {
  Node *scratch=malloc((2ull*n-1)*sizeof(Node));
  if (!scratch) { split(t,boxes,0,0,n,0,box,c); return; }
  Skel skel[2*MaxTasks];
  unsigned front[MaxTasks],next[MaxTasks],tasks[MaxTasks];
  unsigned nskel=1,nf=1,ntasks=0;
  unsigned target=n/32u;
  if (target<4096u) target=4096u;
  skel[0]=(Skel){.box=box,.c=c,.first=0,.n=n,.depth=0};
  front[0]=0;
  while (nf) {
    unsigned run[MaxTasks],nr=0;
    for (unsigned i=0;i<nf;i++) {
      unsigned si=front[i];
      Skel *s=skel+si;
      if (s->n>target && s->depth<10u && ntasks+(nf-i)+2*nr<MaxTasks && nskel+2*(nr+1)<=2*MaxTasks)
        run[nr++]=si;
      else { s->kind=2; tasks[ntasks++]=si; }
    }
    if (!nr) break;
    if (nr<=2) {
      for (unsigned i=0;i<nr;i++) {
        Skel *s=skel+run[i];
        if (!split_once(boxes,t->order,s->first,s->n,s->depth,s->box,s->c,true,
                        &s->node,&s->mid,&s->lb,&s->lc,&s->rb,&s->rc))
          s->kind=1;
      }
    } else {
      ParCtx pc={.boxes=boxes,.order=t->order,.skel=skel,.list=run};
      bs_rows(nr,skel_split_lane,&pc);
    }
    unsigned nn=0;
    for (unsigned i=0;i<nr;i++) {
      Skel *s=skel+run[i];
      if (s->kind==1) continue;
      s->left=nskel++; s->right=nskel++;
      skel[s->left]=(Skel){.box=s->lb,.c=s->lc,.first=s->first,.n=s->mid,.depth=s->depth+1};
      skel[s->right]=(Skel){.box=s->rb,.c=s->rc,.first=s->first+s->mid,.n=s->n-s->mid,.depth=s->depth+1};
      next[nn++]=s->left;
      next[nn++]=s->right;
    }
    memcpy(front,next,nn*sizeof(unsigned));
    nf=nn;
  }
  // Largest-first order keeps the tail balanced across workers.
  for (unsigned i=1;i<ntasks;i++) {
    unsigned key=tasks[i],kn=skel[key].n,j=i;
    while (j && skel[tasks[j-1]].n<kn) { tasks[j]=tasks[j-1]; j--; }
    tasks[j]=key;
  }
  ParCtx pc={.boxes=boxes,.order=t->order,.skel=skel,.list=tasks,.scratch=scratch,.dst=t->nodes};
  bs_rows(ntasks,subtree_lane,&pc);
  assign_skel(t,skel,scratch,0,0);
  bs_rows(ntasks,relocate_lane,&pc);
  free(scratch);
}

typedef struct {
  const Box *boxes;
  uint32_t *order;
  uint32_t n;
  Box box[ParSlices],c[ParSlices];
} InitCtx;
static void init_slice(void *ptr,unsigned s) {
  InitCtx *ic=ptr;
  unsigned a=(unsigned)((uint64_t)s*ic->n/ParSlices);
  unsigned b=(unsigned)((uint64_t)(s+1)*ic->n/ParSlices);
  for (unsigned j=a;j<b;j++) ic->order[j]=j;
  bounds_of(ic->boxes+a,b-a,&ic->box[s],&ic->c[s]);
}

void pt_free_tree(Tree *t) {
  free(t->packed);
  free(t->nodes);
  free(t->order);
  *t=(Tree){0};
}
static bool build_inplace(Tree *t,Box *boxes,uint32_t n) {
  if (!n) { *t=(Tree){0}; return false; }
  *t=(Tree){.nodes=malloc((2ull*n-1)*sizeof(Node)),
            .order=malloc((size_t)n*4),.used=1};
  if (!t->nodes || !t->order) { pt_free_tree(t); return false; }
  Box box,c;
  if (n>=ParMin && bs_rows_cpus()>1u) {
    InitCtx ic={.boxes=boxes,.order=t->order,.n=n};
    bs_rows(ParSlices,init_slice,&ic);
    box=ic.box[0]; c=ic.c[0];
    for (unsigned s=1;s<ParSlices;s++) {
      box=merge(box,ic.box[s]);
      c=merge(c,ic.c[s]);
    }
    bool active=false;
    for (unsigned k=0;k<3;k++) {
      float width=c.max[k]-c.min[k];
      active|=(width>=1.e-25f) && isfinite(width);
    }
    // Skip scratch allocation and worker wakeups when all centroids coincide.
    if (active) build_parallel(t,boxes,n,box,c);
    else split(t,boxes,0,0,n,0,box,c);
  } else {
    for (unsigned j=0;j<n;j++)
      t->order[j]=j;
    bounds_of(boxes,n,&box,&c);
    split(t,boxes,0,0,n,0,box,c);
  }
  return true;
}
bool pt_build(Tree *t,const Box *boxes,uint32_t n) {
  if (!n) { *t=(Tree){0}; return false; }
  Box local[64];
  Box *work=n<=64u ? local : malloc((size_t)n*sizeof(Box));
  if (!work) { *t=(Tree){0}; return false; }
  memcpy(work,boxes,(size_t)n*sizeof(Box));
  bool ok=build_inplace(t,work,n);
  if (work!=local) free(work);
  return ok;
}

typedef struct {
  Span span;
  const float *v;
  const uint32_t *indices;
  Box *boxes;
  unsigned n;
  bool flat[ParSlices];
} MeshBoxCtx;
static void mesh_box_range(Span s,const float *v,const uint32_t *indices,Box *boxes,
                           unsigned a,unsigned b,bool *flat_io) {
  bool flat=*flat_io;
  for (unsigned i=a;i<b;i++) {
    Box bx=empty_box();
    for (unsigned j=0;j<3;j++) {
      const float *p=v+8*indices[s.index+3*i+j];
      bx=include(bx,load3(p));
      if (flat && j) {
        const float *q=v+8*indices[s.index+3*i];
        flat=p[3]==q[3] && p[4]==q[4] && p[5]==q[5];
      }
      if (s.count & MotionBit) bx=include(bx,load3(p+8*(s.count & CountMask)));
    }
    boxes[i]=bx;
  }
  *flat_io=flat;
}
static void mesh_box_slice(void *ptr,unsigned s) {
  MeshBoxCtx *mc=ptr;
  unsigned a=(unsigned)((uint64_t)s*mc->n/ParSlices);
  unsigned b=(unsigned)((uint64_t)(s+1)*mc->n/ParSlices);
  mc->flat[s]=!(mc->span.count&MotionBit);
  mesh_box_range(mc->span,mc->v,mc->indices,mc->boxes,a,b,&mc->flat[s]);
}
bool pt_mesh(Mesh *mesh,const float *v,const uint32_t *indices) {
  const Span s=mesh->span;
  unsigned n=s.length/3;
  Box *boxes=malloc(n*sizeof(Box));
  if (!boxes) return false;
  mesh->flat=!(s.count&MotionBit);
  if (n>=ParMin && bs_rows_cpus()>1u) {
    MeshBoxCtx mc={.span=s,.v=v,.indices=indices,.boxes=boxes,.n=n};
    bs_rows(ParSlices,mesh_box_slice,&mc);
    for (unsigned k=0;k<ParSlices;k++) mesh->flat&=mc.flat[k];
  } else {
    mesh_box_range(s,v,indices,boxes,0,n,&mesh->flat);
  }
  bool ok=build_inplace(&mesh->tree,boxes,n);
  free(boxes);
  return ok;
}

// Transform a ray (not its endpoints) into each object's frame. Do not
// normalize it there: t still measures world distance under scale/shear.
typedef struct {
  unsigned node;
  float t;
} Visit;
static inline void descend(const Tree *tree,const Slabs *r,unsigned i,float t,Visit *stack,unsigned *top) {
  float a=entry(r,tree->nodes+i,t),b=entry(r,tree->nodes+i+1,t);
  if (a<b) {
    float tmp=a;
    a=b;
    b=tmp;
    i++;
  }
  if (a<=t) stack[(*top)++]=(Visit){i,a};
  if (b<=t) stack[(*top)++]=(Visit){i+(i&1 ? 1 : -1),b};
}
// Keep the scalar/alpha BLAS walk and moving-instance SRT interpolation out of
// line so the hot rigid-packed loop stays compact without hoisted SRT math or
// extra register spills.
static __attribute__((noinline)) void triangles_scalar(
    const World *w,const Object *o,const Mesh *m,uint32_t id,
    Ray r,const Slabs *s,float root,float time,Hit *h,bool any,
    float abind,uint32_t rkey) {
  const Bank *bank=w->bank;
  const Span span=m->span;
  const Tree *tree=&m->tree;
  Visit stack[TreeDepth+1];
  unsigned top=1;
  stack[0]=(Visit){0,root};
  Shear sh=shear_ray(r);
  const float *v=m->posed ? m->posed : bank->vertices+8*span.start;
  while (top) {
    Visit job=stack[--top];
    if (job.t>h->t) continue;
    const Node *n=tree->nodes+job.node;
    if (!n->count) { descend(tree,s,n->start,h->t,stack,&top); continue; }
    for (unsigned j=0;j<n->count;j++) {
      unsigned tri=tree->order[n->start+j];
      const uint32_t *ix=bank->indices+span.index+3*tri;
      V v0=vertex(v+8*ix[0],span.count,time);
      V v1=vertex(v+8*ix[1],span.count,time);
      V v2=vertex(v+8*ix[2],span.count,time);
      float t,u,b;
      if (!tri_hit_wt(sh,v0,v1,v2,s->start,h->t,&t,&u,&b)) continue;
      if (t==h->t && (id>h->id || (id==h->id && tri>=h->tri))) continue;
      if (abind!=0.f && !alpha_covered(w,o,v,span.count,ix,id,tri,u,b,abind,rkey)) continue;
      *h=(Hit){t,u,b,id,tri};
      if (any) return;
    }
  }
}
static __attribute__((noinline)) Ray moving_ray(const Object *o,Ray r,float time) {
  Pose pose=at_time(o,time);
  Axes inv=dual(pose.b);
  return (Ray){project(inv,r.o-pose.o),project(inv,r.d)};
}

// Conservative: false for every object visibility_skipped can transmit through
// when neither star nor ignore is set. Any covered hit on a true object yields
// exact zero transmittance on (start, end], so Shadow rays may exit early
// while still finding the closest transmissive hit in the same traversal.
static inline bool shadow_opaque(const Object *o,bool clear) {
  if (o->null_med) return false;
  const Material *m=&o->m;
  float kind=m->finish.w;
  if (kind==BS_DRAW_PANE || kind==BS_DRAW_OPTICAL_SHELL) return false;
  if (kind==BS_DRAW_INSTANCE && ((uint32_t)m->origin.w&BS_DRAW_TRANSPARENT_SHADOWS_BIT)) return false;
  if (clear && m->medium.w>1.f && m->optic.z==0.f) return false;
  if (kind==BS_DRAW_INSTANCE && m->medium.w<=1.f &&
      o->ext && (o->ext->sheer&BS_MAT_EXT_SHEER_COVER_MASK)!=0u) return false;
  return true;
}
static inline void hit_instance(const World *w,const Object *o,unsigned id,Ray r,float time,
                                float start,Hit *h,bool any,uint32_t rkey) {
  Ray local=__builtin_expect(o->moves,0)
      ? moving_ray(o,r,time)
      : (Ray){project(o->dual,r.o-o->open.o),project(o->dual,r.d)};
  const Mesh *m=o->canopy ? o->canopy : w->bank->meshes+o->mesh;
  Slabs s=slabs(local,start);
  float root=entry(&s,m->tree.nodes,h->t);
  if (!(root<=h->t)) return;
  float abind=w->alpha ? pt_alpha_binding(&o->m) : 0.f;
  const Packed *pk=abind!=0.f ? NULL : o->packed;
  if (__builtin_expect(pk!=NULL,1)) {
    if (__builtin_expect(!pk->close,1)) walk4(pk,local,&s,id,h,any);
    else walk4_motion(pk,local,&s,time,id,h,any);
  }
  else triangles_scalar(w,o,m,id,local,&s,root,time,h,any,abind,rkey);
}
Hit pt_instance_hit(const World *w,unsigned id,Ray r,float time,float start,float end) {
  Hit h=miss(end);
  hit_instance(w,w->objects+id,id,r,time,start,&h,false,w->alpha ? ray_cov_key(r) : 0u);
  return h;
}
static inline bool instances(const World *w,Ray r,float time,float start,uint32_t mask,
                             Hit *h,bool shadow,bool any_all,bool clear,uint32_t rkey,
                             unsigned first,unsigned count) {
  const uint32_t *order=w->tree.order+first;
  const Object *objs=w->objects;
  for (unsigned j=0;j<count;j++) {
    unsigned id=order[j];
    const Object *o=objs+id;
    if (!(o->mask & mask) || ((mask & SkipNullMedium) && o->null_med)) continue;
    bool any=any_all || (shadow && shadow_opaque(o,clear));
    hit_instance(w,o,id,r,time,start,h,any,rkey);
    // Check h->id==id, not found(*h): *h may already hold a farther pane hit.
    if (any && h->id==id) return true;
  }
  return false;
}
Hit pt_hit(const World *w,Ray r,float time,uint32_t mask,float start,float end) {
  Hit h=miss(end);
  bool shadow=mask==Shadow;
  bool clear=shadow && pt_clear_shadow(w);
  bool any_all=shadow && !w->panes && !clear;
  uint32_t rkey=w->alpha ? ray_cov_key(r) : 0u;
  const Tree *tree=&w->tree;
  if (tree->used && tree->nodes) {
    Slabs s=slabs(r,start);
    float root=entry(&s,tree->nodes,end);
    if (root<=end) {
      const Packed *p=tree->packed;
      if (p) {
        const Quad *nodes=p->nodes;
        Job jobs[QuadDepth];
        unsigned n=0;
        Child cur=p->root;
        for (;;) {
          if (!cur.count) {
            if (step4(nodes+cur.first,jobs,&n,&s,h.t,&cur)) continue;
          } else if (instances(w,r,time,start,mask,&h,shadow,any_all,clear,rkey,cur.first,cur.count)) {
            return h;
          }
          do {
            if (!n) goto done_tree;
            --n;
          } while (jobs[n].entry>h.t);
          cur=jobs[n].link;
        }
      } else {
        Visit stack[TreeDepth+1];
        unsigned top=1;
        stack[0]=(Visit){0,root};
        while (top) {
          Visit job=stack[--top];
          if (job.t>h.t) continue;
          const Node *n=tree->nodes+job.node;
          if (!n->count) { descend(tree,&s,n->start,h.t,stack,&top); continue; }
          if (instances(w,r,time,start,mask,&h,shadow,any_all,clear,rkey,n->start,n->count)) return h;
        }
      }
    }
  }
done_tree:
  if (w->spheres) pt_spheres_hit(w->spheres,w->count,r,time,mask,start,&h,any_all);
  return h;
}
