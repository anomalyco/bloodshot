// FieldSpec model recording. Packed half planes share a single descriptor;
// the two float state buffers belong to the current clock, never to a view.
#include "host.h"
#include <stdio.h>

static const char mip_shader[]={
#embed "mips.wgsl.inc"
,0};
static _Thread_local WGPUComputePipeline mip;
#ifndef _WIN32
static void record_release_tls(void) {
  if (mip) { wgpuComputePipelineRelease(mip); mip=NULL; }
}
#endif
static unsigned half_dim(unsigned n) { return n>1 ? n/2 : 1; }
static Plane plane(unsigned w,unsigned h,size_t *offset,unsigned layers,unsigned words,bool mips) {
  Plane p={w,h,*offset,layers<<8};
  for (;;) {
    *offset+=(size_t)w*h*layers*words;
    p.shape++;
    if (!mips || (w==1 && h==1)) break;
    w=half_dim(w); h=half_dim(h);
  }
  return p;
}
static bool complete(Compute *g,WGPUCommandEncoder enc,bool ok) {
  if (enc) {
    WGPUCommandBuffer cb=wgpuCommandEncoderFinish(enc,NULL);
    if (!cb) ok=false;
    if (cb && ok) wgpuQueueSubmit(g->queue,1,&cb);
    if (cb) wgpuCommandBufferRelease(cb);
    wgpuCommandEncoderRelease(enc);
  }
  if (!bs_pop(g) || !ok) return stamp_error(g->error);
  wgpuDevicePoll(g->device,true,NULL);
  return true;
}
static bool pyramid(Compute *g,Storage *args,const Recording *r,Plane src) {
  struct {
    Plane a,b;
    uint32_t pad[56];
  } tasks[16]={0};
  unsigned count=src.shape&255;
  if (count==1) return true;
  if (!count || count-1>sizeof tasks/sizeof *tasks) return stamp_error("field: invalid mip pyramid depth");
  unsigned levels=count-1;
  if (!mip) {
    mip=bs_wgsl(g,mip_shader,"mip");
    if (!mip) return stamp_error(g->error);
#ifndef _WIN32
    bs_compute_on_release(record_release_tls);
#endif
  }
  for (unsigned i=0;i<levels;i++) {
    Plane dst={half_dim(src.w),half_dim(src.h),src.offset+2*src.w*src.h,0};
    tasks[i].a=src; tasks[i].b=dst;
    src=dst;
  }
  if (!bs_upload(g,args,tasks,levels*sizeof(*tasks))) return stamp_error(g->error);
  bs_push(g);
  WGPUCommandEncoder enc=wgpuDeviceCreateCommandEncoder(g->device,NULL);
  bool ok=enc!=NULL;
  for (unsigned i=0;i<levels && ok;i++) {
    Binding b[]={{*args,i*sizeof(*tasks)},{r->atlas,0}};
    Plane p=tasks[i].b;
    ok=bs_dispatch(g,enc,mip,b,2,(p.w+7)/8,(p.h+7)/8,1);
  }
  return complete(g,enc,ok);
}
static bool run(Compute *g,Storage *args,const Program *p,enum Stage stage,Clock c) {
  const Kernel *k=p->kernels+stage;
  const Recording *r=p->tape;
  Work batch[64]={0};
  unsigned ticks=(c.count-1)*c.steps+1;
  unsigned width=c.w,height=c.h;
  if (stage==Index) {
    width=width>262144 ? 262144 : width;
    height=(c.w+width-1)/width;
  }
  for (unsigned start=0;start<ticks;start+=64) {
    unsigned n=ticks-start>64 ? 64 : ticks-start;
    for (unsigned i=0;i<n;i++) {
      unsigned j=start+i;
      Work *w=batch+i;
      memcpy(w->plane,r->plane,sizeof w->plane);
      if (j&1) {
        w->plane[4]=r->plane[5]; w->plane[5]=r->plane[4];
      }
      w->tick[0]=j;
      w->tick[1]=c.steps;
      w->tick[2]=c.count;
      w->tick[3]=j%c.steps ? UINT32_MAX : j/c.steps;
      w->extent[0]=c.w;
      w->extent[1]=c.h;
      w->extent[2]=width;
    }
    if (!bs_upload(g,args,batch,n*sizeof(Work))) return stamp_error(g->error);
    bs_push(g);
    WGPUCommandEncoder enc=wgpuDeviceCreateCommandEncoder(g->device,NULL);
    bool ok=enc!=NULL;
    for (unsigned i=0;i<n && ok;i++) {
      Binding b[9]={[1]={*args,i*sizeof(Work)},[3]={r->data,0},[6]={r->index,0},[7]={r->atlas,0}};
      ok=bs_dispatch_mask(g,enc,k->pipe,b,k->mask,(width+7)/8,(height+7)/8,1);
    }
    if (!complete(g,enc,ok)) return false;
  }
  return true;
}
static bool plan(Recording *r,const Program *p,Clock clock[Index+1],size_t *words) {
  const Spec *s=&p->spec;
  // Static outputs and then observations. Only (8) is optional within an
  // authored recurrence. An input cannot read an unrecorded future stage.
  unsigned slots[]={0,7,2,6,3,9};
  for (unsigned j=Seed;j<=Index;j++) {
    const Kernel *k=p->kernels+j;
    if (!k->pipe) continue;
    if (j==Index) {
      if (!(k->buffers&64) || k->planes&~r->live) return stamp_error("field_index: missing recording or buffer(6)");
      clock[j]=(Clock){s->n,1,1,1};
      break;
    }
    unsigned slot=slots[j],produces=1u<<slot;
    Clock c={s->w,s->h,1,1};
    if (j==Gather) { c.w=half_dim(half_dim(c.w)); c.h=half_dim(half_dim(c.h)); }
    if (j==Step || j==Detail) {
      c=j==Step ? s->history : s->detail;
      produces|=k->planes&32;
      if (j==Step && k->planes&256) {
        produces|=256;
        r->plane[8]=plane(c.w,c.h,words,c.count,1,false);
      }
    }
    unsigned scratch=(j==Step || j==Detail) ? 16 : 0;
    if (k->writes!=produces || k->planes&~(r->live|produces|scratch))
      return stamp_error("field: unavailable texture input or incompatible bake output");
    r->plane[slot]=plane(c.w,c.h,words,c.count,j==Detail ? 1 : 2,j<Step);
    r->live|=produces&~32u;
    clock[j]=c;
  }
  return true;
}
static bool bake(Compute *g,Program *p,Storage *args) {
  Recording *r=p->tape;
  Clock clock[Index+1]={0};
  size_t words=0;
  if (!p->kernels[Seed].pipe) return stamp_error("field: missing seed stage");
  if (!plan(r,p,clock,&words)) return false;
  size_t scratch=0;
  for (int i=Step;i<=Detail;i++) {
    size_t size=8ull*clock[i].w*clock[i].h;
    if (size>scratch) scratch=size;
  }
  size_t bytes=(words+scratch)*4;
  if (bytes>BS_STORAGE_LIMIT) return stamp_error("field exceeds Linux 128 MiB plane arena; reduce resolution or samples");
  if (!bs_reserve(g,&r->atlas,bytes,WGPUBufferUsage_Storage) ||
      !bs_upload(g,&r->data,p->spec.input,p->spec.n*4) ||
      (clock[Index].w && !bs_reserve(g,&r->index,8*p->spec.n,WGPUBufferUsage_Storage)))
    return stamp_error(g->error);
  for (unsigned j=Seed;j<=Index;j++) if (clock[j].w) {
    Clock c=clock[j];
    if (j==Step || j==Detail) {
      size_t offset=words;
      r->plane[4]=plane(c.w,c.h,&offset,1,4,false);
      r->plane[5]=plane(c.w,c.h,&offset,1,4,false);
    }
    if (!run(g,args,p,j,c)) return false;
    if (j<Step && !pyramid(g,args,r,r->plane[__builtin_ctz(p->kernels[j].writes)])) return false;
  }
  r->plane[4]=r->plane[5]=(Plane){0};
  if (getenv("BLOODSHOT_GPU_INFO")) fprintf(stderr,"field: %ux%u, planes=%x, %u+%u observations, %zu B\n",
      p->spec.w,p->spec.h,r->live,clock[Step].count,clock[Detail].count,bytes);
  return true;
}

extern uint64_t bloodshot_image_open_slice(const uint8_t *,uint64_t,uint64_t *,uint64_t);
extern uint64_t bloodshot_image_copy_slice(uint64_t,uint8_t *,uint64_t);
extern void bloodshot_image_close(uint64_t);
// Maps carry data codes, not surface colours. No transfer function here.
static bool mapped(Compute *g,Recording *r,const Spec *s) {
  uint64_t size[3];
  uint64_t handle=bloodshot_image_open_slice(s->path,s->np,size,3);
  if (!handle) return stamp_error("custom shader: cannot decode PNG data map");
  if (!size[0] || !size[1] || size[0]>16384 || size[1]>16384) {
    bloodshot_image_close(handle);
    return stamp_error("missing or oversized data map pyramid");
  }
  size_t words=0;
  unsigned w=(unsigned)size[0],h=(unsigned)size[1];
  if (size[2]!=(uint64_t)w*h*4) {
    bloodshot_image_close(handle);
    return stamp_error("missing or oversized data map pyramid");
  }
  r->plane[0]=plane(w,h,&words,1,1,true);
  r->live=1;
  uint8_t *data=(words<=BS_STORAGE_LIMIT/4) ? malloc(words*4) : NULL;
  bool ok=data && bloodshot_image_copy_slice(handle,data,size[2])==size[2];
  bloodshot_image_close(handle);
  if (!ok) { free(data); return stamp_error("missing or oversized data map pyramid"); }
  uint8_t *src=data;
  while (w>1 || h>1) {
    uint8_t *dst=src+(size_t)4*w*h;
    unsigned a=half_dim(w),b=half_dim(h);
    for (unsigned y=0;y<b;y++) {
      size_t y0=(size_t)((uint64_t)y*h/b),y1=(size_t)((uint64_t)(y+1)*h/b);
      for (unsigned x=0;x<a;x++) {
        size_t x0=(size_t)((uint64_t)x*w/a),x1=(size_t)((uint64_t)(x+1)*w/a);
        unsigned sum[4]={0},n=0;
        for (size_t j=y0;j<y1;j++)
          for (size_t i=x0;i<x1;i++,n++)
          for (unsigned k=0;k<4;k++)
            sum[k]+=src[(j*w+i)*4+k];
        for (unsigned k=0;k<4;k++)
          dst[((size_t)y*a+x)*4+k]=(uint8_t)((sum[k]+n/2)/n);
      }
    }
    src=dst;
    w=a;
    h=b;
  }
  ok=bs_upload(g,&r->atlas,data,words*4);
  free(data);
  return ok || stamp_error(g->error);
}
bool stamp_record(Compute *g,Program *p) {
  if (p->kernels[Density].pipe || p->kernels[Lighting].pipe) {
    if (!p->kernels[Density].pipe || !p->kernels[Lighting].pipe || !p->kernels[View].linear ||
        p->kernels[View].planes!=3 || p->kernels[Density].writes!=1 || p->kernels[Lighting].writes!=2 ||
        p->spec.np || p->spec.nm || p->tape) return stamp_error("invalid volume stamp");
    return true;
  }
  if (!p->tape && (p->spec.np || p->spec.nm)) {
    p->tape=calloc(1,sizeof(Recording));
    if (!p->tape) return stamp_error("cannot allocate field");
    bool ok;
    if (p->spec.np) {
      ok=mapped(g,p->tape,&p->spec);
    } else {
      Storage args={0};
      ok=bake(g,p,&args);
      bs_release(&args);
    }
    if (!ok) return false;
  }
  for (int j=Scatter;j<=View;j++) {
    Kernel k=p->kernels[j];
    unsigned available=2|(p->tape ? p->tape->live : 0);
    if (k.planes&~available) return stamp_error("field: view requires an absent recording");
    if ((k.buffers&64) && (!p->tape || !p->tape->index.handle)) return stamp_error("field: buffer(6) needs field_index");
  }
  return true;
}
void stamp_forget(Recording *r) {
  if (!r) return;
  bs_release(&r->atlas);
  bs_release(&r->data);
  bs_release(&r->index);
  free(r);
}
