// Expand only the guide tapes referenced by this exposure. The CPU and
// Vulkan traversals consume the same paired triangles and local indices.
// The authored prefix remains byte-comparable with the next Blood packet.
#include "sampling.h"

static size_t stride(unsigned n) { return 8+20*n+4*(n&1); }
bool pt_groom_valid(const float *box,unsigned records,unsigned count) {
  if (records<2 || !count || !(box[14]>=0 && box[14]<=1) || (box[15]!=0 && box[15]!=1) ||
      !isfinite(box[3])) return false;
  if (box[3] && !(isfinite(box[8]) && box[8]>0 && isfinite(box[9]) && box[9]>0 &&
                  isfinite(box[10]) && box[10]>0 && isfinite(box[11]) && box[11]>=0 &&
                  !(box[11]>0 && !(box[7]<=box[5])))) return false;
  const float *p=box+16,*end=box+8ull*records;
  for (unsigned i=0;i<count;i++) {
    if (end-p<8 || !(p[0]>=2 && p[0]<=4096) || p[0]!=truncf(p[0]) ||
        !(p[1]>=1 && p[1]<=1048576) || p[1]!=truncf(p[1]) || !(p[2]>0 && isfinite(p[2]))) return false;
    if (box[3]) for (int j=0;j<3;j++) {
      float ceiling=j==1 && box[11]>0 ? box[7] : box[j+4];
      if (!isfinite(box[j]) || !isfinite(ceiling) ||
          !(ceiling-box[j]>=2*(box[j+8]+1.36f*p[2]))) return false;
    }
    unsigned n=p[0];
    if ((size_t)(end-p)<stride(n)) return false;
    for (unsigned j=3;j<8;j++)
      if (!(p[j]>=0 && p[j]<=(j==7 ? .5f : 1.f))) return false;
    for (int e=0;e<2;e++) {
      const float *v=p+8+10*e+3;
      float span=v[20*(n-1)]-v[0];
      if (!isfinite(v[0]) || !(span>0 && isfinite(span))) return false;
      for (unsigned j=1;j<n;j++)
        if (!isfinite(v[20*j]) || !(v[20*j]>=v[20*(j-1)])) return false;
    }
    p+=stride(n);
  }
  return p==end;
}

typedef struct {
  V2 root,lock;
  float phase,spin,frizz,fly,trim,radius,bundle,tint;
} Child;
typedef struct {
  V p;
  float radius;
} Point;
static float rnd(unsigned k) { return (hash32(k)>>8)*0x1p-24f; }
static V2 ring(unsigned k) { return disk(rnd(k),rnd(k+1)); }
static V2 blend(V2 a,V2 b,float u) { return a+u*(b-a); }
static Child child(const float *g,const float *box,unsigned seed,unsigned id) {
  unsigned k=seed^(id*0x9e3779b9u),group=(seed+43281u)^((id/11)*0x85ebca6bu);
  V2 lock=ring(group),root=blend(ring(k),lock,.59f);
  float fly=rnd(k+7)<g[5] ? .32f+.45f*rnd(k+8) : 0;
  root=blend(root,ring(k),.61f*box[14]);
  float radius=g[2]*(.88f+.48f*rnd(k+10))*(1-box[14]*(.28f*rnd(k+18)+.32f*fly));
  return (Child){root,lock,TAU*rnd(k+3),(2.3f+2.5f*rnd(k+4))*(rnd(k+5)>.5f ? -1 : 1),
                 g[4]*(.55f+.86f*rnd(k+6)),fly,g[7]*rnd(k+9),radius,TAU*rnd(group+37),
                 .63f*rnd(k+13)+.24f*rnd(group+3)+.13f*rnd(seed+62)};
}
static float stop(float x,float edge,float c) {
  return x<=edge-c ? x : edge-c*(c/(x-edge+2*c));
}
static float gate(float x,float min,float max,float c) {
  return stop(-stop(-x,-min,c),max,c);
}
static V press(V p,const float *b,float r) {
  if (!b[3]) return p;
  V low=load3(b)+r,high=load3(b+4)-r;
  p.x=gate(p.x,low.x,high.x,b[8]);
  p.z=gate(p.z,low.z,high.z,b[10]);
  if (b[11]>0) {
    float d=hi(fabsf(p.x)-b[12],fabsf(p.z)-b[13])-r;
    high.y=lerp(b[7]-r,high.y,smooth(0,b[11],d));
  }
  p.y=gate(p.y,low.y,high.y,b[9]);
  return p;
}
static Point follicle(const float *g,const float *box,const float *keys,const Child *h,unsigned j) {
  unsigned last=(unsigned)g[0]-1;
  float first=keys[3],span=keys[20*last+3]-first,t=(keys[20*j+3]-first)/span;
  // Stagger only the tips. Clumps and waves are anchored to rest length.
  float v=keys[20*j+3]-span*h->trim*smooth(1-hi(.32f,1.6f*h->trim),1,t);
  unsigned k=j;
  if (k && keys[20*(k-1)+3]>=v) {
    unsigned left=0,right=k-1;
    while (left<right) {
      unsigned mid=left+(right-left)/2;
      if (keys[20*mid+3]<v) left=mid+1; else right=mid;
    }
    k=left;
  }
  const float *b=keys+20*k,*a=k ? b-20 : b;
  float w=b[3]==a[3] ? 1 : sat((v-a[3])/(b[3]-a[3]));
  V p=mix(load3(a),load3(b),w);
  V n=mix(load3(a+4),load3(b+4),w),u=mix(load3(a+7),load3(b+7),w);
  float s=v-first,d=smooth(0,.31f,s),curl=h->phase+s*h->spin;
  V2 xy=blend(h->root,h->lock,d*g[3]*(.88f+.12f*sinf(curl)));
  V2 wave={sinf(curl),cosf(.81f*curl+h->phase)},kink={cosf(2.14f*curl),sinf(2.51f*curl)};
  xy+=d*(h->frizz*(wave+.33f*kink)+h->fly*(.7f*wave+.77f*h->root));
  if (box[14]>0) {
    float wavelet=h->phase+1.3f*h->spin*s;
    float loose=h->fly*(.57f+.43f*cosf(wavelet*.63f));
    V2 drift={sinf(h->bundle+3.17f*s),cosf(1.23f*h->bundle-2.71f*s)};
    V2 small={cosf(wavelet),sinf(wavelet*.87f)};
    xy+=box[14]*d*(.137f*drift+.067f*sinf(2.3f*s+h->bundle)*h->lock+
                   (.035f+.51f*loose)*small-.30f*loose*h->lock);
  }
  p+=n*xy.x+u*xy.y;
  float r=h->radius*(1-.12f*t);
  if (g[6]>0) r*=1-.88f*smooth(1-g[6],1,t);
  return (Point){press(p,box,r),r};
}
static V unit_or(V v,V other) {
  float d=dot(v,v);
  return (d>1.e-16f && d<1.e36f) ? v/sqrtf(d) : other;
}
static void shaft(const float *g,const float *box,Child h,unsigned e,
                  float *out,uint32_t *ix,unsigned base) {
  const float *tape=g+8,*keys=tape+10*e;
  unsigned n=g[0];
  Point here=follicle(g,box,keys,&h,0);
  V prev=here.p,axis=v3(0,-1,0),side=v3(1,0,0);
  for (unsigned j=0;j<n;j++,base+=4) {
    Point next=j+1<n ? follicle(g,box,keys,&h,j+1) : here;
    V f=unit_or(next.p-prev,axis);
    if (!j) {
      V fallback=fabsf(f.x)<.8f ? v3(1,0,0) : v3(0,1,0);
      V initial=unit_or(cross(f,load3(keys+7)),unit(cross(f,fallback)));
      side=cosf(h.phase)*initial+sinf(h.phase)*cross(f,initial);
    } else {
      V rot=cross(axis,f);
      V swung=side+cross(rot,side)+cross(rot,cross(rot,side))/hi(.00001f,1+dot(f,axis));
      side=unit_or(swung-f*dot(f,swung),side);
    }
    V radial=cross(f,side);
    float v=hi(tape[20*j+3],tape[20*j+13]);
    for (unsigned k=0;k<4;k++) {
      V normal=!k || k==3 ? side : -.5f*side+(k==1 ? .8660254f : -.8660254f)*radial;
      V p=here.p+here.radius*normal;
      float u=k/3.f;
      if (box[15]>0) u=.001f+.998f*h.tint+.0017f*(u-.5f);
      unsigned a=base+k;
      float data[8]={p.x,p.y,p.z,normal.x,normal.y,normal.z,u,v};
      memcpy(out+8*a,data,sizeof data);
      if (!e && j+1<n && k<3) {
        uint32_t tri[6]={a,a+1,a+4,a+4,a+1,a+5};
        memcpy(ix,tri,sizeof tri); ix+=6;
      }
    }
    axis=f;
    prev=here.p;
    here=next;
  }
}
static bool expand(const Bank *bank,const uint32_t *s,Mesh *m,float *v,uint32_t *indices) {
  const float *box=bank->vertices+8*s[0],*p=box+16;
  unsigned base=0,total=m->span.count&CountMask;
  uint32_t *ix=indices+m->span.index;
  float *out=v+8*m->span.start;
  for (unsigned i=0;i<s[3];i++) {
    unsigned n=p[0],count=p[1],seed=bank->indices[s[2]+i];
    for (unsigned j=0;j<count;j++) {
      Child h=child(p,box,seed,j);
      shaft(p,box,h,0,out,ix,base);
      shaft(p,box,h,1,out+8*total,ix,base);
      base+=4*n; ix+=18*(n-1);
    }
    p+=stride(n);
  }
  for (size_t j=0;j<16ull*total;j++)
    if (!isfinite(out[j])) return false;
  return pt_mesh(m,out,indices);
}

// Active poses share one expansion per mesh, not one per draw. Build the
// replacement first so a failed allocation keeps the last valid exposure.
const char *pt_grow_guides(Bank *b,const float *packet,unsigned words) {
  unsigned count=b->ns/4;
  Mesh *next=calloc(count,sizeof(Mesh));
  if (!next) return "Scene3D groom allocation failed";
  for (unsigned j=CameraWords;j<words;j+=DrawWords) {
    unsigned id=packet[j+30];
    if (b->spans[4*id+1]&GroomBit) next[id].span.count=MotionBit;
  }
  size_t nv=b->nv,ni=b->ni;
  bool changed=false;
  for (unsigned i=0;i<count;i++) {
    const uint32_t *s=b->spans+4*i;
    if (!(s[1]&GroomBit)) continue;
    bool active=next[i].span.count!=0;
    changed|=active!=(b->meshes[i].tree.used>0);
    if (!active) continue;
    const float *p=b->vertices+8*s[0]+16;
    size_t n=0,m=0;
    for (unsigned j=0;j<s[3];j++) {
      size_t knots=p[0],hairs=p[1];
      n+=4*knots*hairs; m+=18*(knots-1)*hairs;
      if (n>=GroomBit || nv+16*n>UINT32_MAX || ni+m>UINT32_MAX) {
        free(next); return "Scene3D active groom exceeds index range";
      }
      p+=stride(knots);
    }
    next[i].span=(Span){nv/8,MotionBit|n,ni,m};
    nv+=16*n; ni+=m;
  }
  if (!changed) { free(next); return NULL; }
  float *vertices=malloc(nv*sizeof(float));
  uint32_t *indices=malloc(ni*sizeof(uint32_t));
  if (!vertices || !indices) goto fail;
  memcpy(vertices,b->vertices,4ull*b->nv);
  memcpy(indices,b->indices,4ull*b->ni);
  for (unsigned i=0;i<count;i++) if (next[i].span.count &&
      !expand(b,b->spans+4*i,next+i,vertices,indices)) goto fail;
  for (unsigned i=0;i<count;i++) if (b->spans[4*i+1]&GroomBit) {
    pt_free_tree(&b->meshes[i].tree);
    b->meshes[i]=next[i];
  }
  free(b->vertices);
  free(b->indices);
  free(next);
  b->vertices=vertices;
  b->indices=indices;
  b->packed_nv=nv;
  b->prefix=++b->version;
  return NULL;
fail:
  for (unsigned i=0;i<count;i++)
    pt_free_tree(&next[i].tree);
  free(vertices);
  free(indices);
  free(next);
  return "Scene3D groom expansion failed";
}
