// Immutable registration and exposure of portable Blood stamps. No source
// passed as shell code; no borrowing a view or simulation from a prior frame.
#define _GNU_SOURCE
#include "custom.h"
#include "stamp/host.h"
#include <math.h>
#include <stdio.h>
#ifdef _WIN32
#include "../win/media_shared.h"
typedef BsMediaFileId Revision;
#else
#include <sys/stat.h>
typedef struct {
  dev_t dev;
  ino_t ino;
  off_t size;
  struct timespec modified,changed;
} Revision;
#endif

enum { MaxPrograms=64 };
typedef struct { Storage pixels,read,args,source,plate,sum; } Batch;
static _Thread_local struct {
  Program program;
  Revision map;
} slots[MaxPrograms];
static _Thread_local size_t retained;
static _Thread_local Batch batch;
#ifndef _WIN32
static void custom_release_tls(void) {
  bs_release(&batch.pixels); bs_release(&batch.read); bs_release(&batch.args);
  bs_release(&batch.source); bs_release(&batch.plate); bs_release(&batch.sum);
  for (unsigned i=0;i<MaxPrograms;i++) {
    Program *p=&slots[i].program;
    if (!p->spec.name) continue;
    for (int j=0;j<Stages;j++)
      if (p->kernels[j].pipe) wgpuComputePipelineRelease(p->kernels[j].pipe);
    Recording *tape=p->tape;
    if (tape) {
      for (unsigned k=i;k<MaxPrograms;k++)
        if (slots[k].program.tape==tape) slots[k].program.tape=NULL;
      stamp_forget(tape);
    }
    bs_release(&p->look);
    free((void *)p->spec.name);
    free((void *)p->spec.src);
    free((void *)p->spec.model);
    free((void *)p->spec.path);
    free((void *)p->spec.input);
    free((void *)p->spec.look);
    memset(&slots[i],0,sizeof slots[i]);
  }
  retained=0;
}
#endif
static bool valid(const uint8_t *s,size_t n,size_t limit) { return n && n<=limit && s && !memchr(s,0,n); }
static bool valid_clock(Clock c) {
  uint64_t n=(uint64_t)c.w*c.h;
  if (!c.w && !c.h && !c.count && !c.steps) return true;
  return n && n<=8388608 && c.w<=8192 && c.h<=8192 && c.count>=2 && c.count<=2048 &&
         c.steps && c.steps<=4096 && n*c.count<=268435456 && (c.count-1)*c.steps<=65536;
}
static bool match(const void *a,size_t n,const void *b,size_t m) { return n==m && (!n || !memcmp(a,b,n)); }
static bool same(const Spec *a,const Spec *b) {
  return a->w==b->w && a->h==b->h && !memcmp(&a->history,&b->history,sizeof(Clock)) &&
         !memcmp(&a->detail,&b->detail,sizeof(Clock)) && match(a->path,a->np,b->path,b->np) &&
         match(a->model,a->nm,b->model,b->nm) && match(a->input,4*a->n,b->input,4*b->n);
}
static void *clone(const void *a,size_t n) {
  if (!n) return NULL;
  uint8_t *copy=malloc(n+1);
  if (copy) { memcpy(copy,a,n); copy[n]=0; }
  return copy;
}
static bool retain(Spec *p,Spec s) {
  *p=s;
  p->name=clone(s.name,s.nn);
  p->src=clone(s.src,s.ns);
  p->model=clone(s.model,s.nm);
  p->path=clone(s.path,s.np);
  p->input=clone(s.input,s.n*4);
  p->look=clone(s.look,s.k*4);
  if (!p->name || !p->src || (s.nm && !p->model) || (s.np && !p->path) ||
      (s.n && !p->input) || (s.k && !p->look)) return stamp_error("cannot retain stamp program");
  return true;
}
static uint64_t register_view(Spec s) {
  if (!valid(s.src,s.ns,512*1024) || !valid(s.name,s.nn,128))
    return stamp_error("custom shader: invalid entry or source (512 KiB limit)");
  Revision rev={0};
  if (s.np) {
    char path[4096];
    memcpy(path,s.path,s.np); path[s.np]=0;
#ifdef _WIN32
    if (!bs_media_identity(path,&rev)) return stamp_error("custom shader: cannot open regular data map");
#else
    struct stat st;
    if (stat(path,&st) || !S_ISREG(st.st_mode)) return stamp_error("custom shader: cannot open regular data map");
    rev=(Revision){st.st_dev,st.st_ino,st.st_size,st.st_mtim,st.st_ctim};
#endif
  }
  Recording *tape=NULL;
  unsigned i=0;
  while (i<MaxPrograms && slots[i].program.spec.name) {
    const Program *p=&slots[i].program;
    const Spec *q=&p->spec;
    if (same(q,&s) && !memcmp(&rev,&slots[i].map,sizeof rev)) {
      if (match(q->name,q->nn,s.name,s.nn) && match(q->src,q->ns,s.src,s.ns) &&
          match(q->look,q->k*4,s.look,s.k*4)) return i+1;
      tape=p->tape;
    }
    i++;
  }
  if (i==MaxPrograms) return stamp_error("custom shader limit (64 per thread)");
  Program p={.tape=tape};
  Compute *g=bs_compute();
  if (!g->device) return stamp_error(g->error);
  size_t bytes=s.ns+s.nn+s.nm+s.np+4*s.n+8*s.k;
  const size_t limit=512ull<<20;
  if (retained+bytes>limit) return stamp_error("stamp registration exceeds 512 MiB cache");
  bool ok=retain(&p.spec,s) && stamp_compile(g,&p) && stamp_record(g,&p);
  if (ok && p.tape && !tape) bytes+=p.tape->atlas.size+p.tape->data.size+p.tape->index.size;
  if (ok && retained+bytes>limit) ok=stamp_error("recording exceeds 512 MiB stamp cache");
  if (ok && s.k && !bs_upload(g,&p.look,s.look,s.k*4)) ok=stamp_error(g->error);
  for (int j=0;j<(ok ? Scatter : Stages);j++) {
    if (p.kernels[j].pipe) wgpuComputePipelineRelease(p.kernels[j].pipe);
    p.kernels[j]=(Kernel){0};
  }
  if (!ok) {
    if (!tape) stamp_forget(p.tape);
    bs_release(&p.look);
    free((void *)p.spec.name);
    free((void *)p.spec.src);
    free((void *)p.spec.model);
    free((void *)p.spec.path);
    free((void *)p.spec.input);
    free((void *)p.spec.look);
    return 0;
  }
  retained+=bytes;
  slots[i].program=p;
  slots[i].map=rev;
#ifndef _WIN32
  bs_compute_on_release(custom_release_tls);
#endif
  if (getenv("BLOODSHOT_GPU_INFO")) fprintf(stderr,"stamp: %s, %s%s%s\n",p.spec.name,
      p.kernels[View].linear ? "linear" : "BGRA8",s.np ? ", data map" : "",tape ? ", shared recording" : "");
  return i+1;
}
uint64_t bloodshot_shader_compile_msl_slice(const uint8_t *src,uint64_t n,const uint8_t *entry,uint64_t len) {
  return register_view((Spec){.src=src,.ns=n,.name=entry,.nn=len});
}
uint64_t bloodshot_shader_compile_mapped(const uint8_t *src,uint64_t n,const uint8_t *entry,uint64_t len,
                                            const uint8_t *path,uint64_t np) {
  if (!valid(path,np,4095)) return stamp_error("custom shader: invalid data map");
  return register_view((Spec){.src=src,.ns=n,.name=entry,.nn=len,.path=path,.np=np});
}
uint64_t bloodshot_shader_compile_field_v2(const uint8_t *model,uint64_t nm,const uint8_t *src,uint64_t ns,
                                              const uint8_t *name,uint64_t nn,const float *in,uint64_t n,
                                              const float *view,uint64_t k,uint32_t w,uint32_t h,
                                              const uint32_t *dims,uint64_t nd) {
  if (!valid(model,nm,512*1024) || !in || !n || n>16777216 || k>16777216-n || (k && !view) ||
      !dims || nd!=8 || !w || !h || w>16384 || h>16384 || (uint64_t)w*h>33554432)
    return stamp_error("field: invalid model, input or dimensions");
  Clock a,b;
  memcpy(&a,dims,sizeof a); memcpy(&b,dims+4,sizeof b);
  if (!valid_clock(a) || !valid_clock(b) || (b.w && !a.w)) return stamp_error("field: invalid clock");
  for (uint64_t i=0;i<n;i++)
    if (!isfinite(in[i])) return stamp_error("field: non-finite input");
  for (uint64_t i=0;i<k;i++)
    if (!isfinite(view[i])) return stamp_error("field: non-finite look");
  return register_view((Spec){.model=model,.nm=nm,.src=src,.ns=ns,.name=name,.nn=nn,
               .input=in,.n=n,.look=view,.k=k,.w=w,.h=h,.history=a,.detail=b});
}
uint64_t bloodshot_shader_is_linear(uint64_t handle) {
  return handle && handle<=MaxPrograms && slots[handle-1].program.kernels[View].linear;
}

static bool expose(Compute *g,Batch *b,Program *p,void *data,const float *plate,Uniform u) {
  Recording empty={0};
  const Recording *r=p->tape ? p->tape : &empty;
  Work calls[2]={{.u=u,.extent={u.rw,u.rh}}};
  memcpy(calls[0].plane,r->plane,sizeof r->plane);
  Kernel view=p->kernels[View],scatter=p->kernels[Scatter];
  size_t bpp=view.linear ? 16 : 4;
  size_t n=(size_t)u.w*u.h;
  size_t row_bytes=(size_t)u.w*bpp, bytes=n*bpp;
  // View kernels only write (u.x0,u.y0)+gid and read spatial neighbors from abiSource.
  // Restrict destination upload and readback to the active sub-rectangle (or row band
  // when nearly full-width to keep queue writes contiguous).
  bool tight_x=u.rw*4u<=u.w*3u;
  size_t x_off=tight_x ? (size_t)u.x*bpp : 0;
  size_t copy_bytes=tight_x ? (size_t)u.rw*bpp : row_bytes;
  size_t sub_bytes=(size_t)u.rh*copy_bytes;
  bool volume=p->kernels[Density].pipe!=NULL;
  if (volume) {
    if (!stamp_volume_prepare(g,calls)) return false;
  } else if (view.planes&2) {
    if (!plate) return stamp_error("texture(1) requires a linear scene plate");
    if (!bs_upload(g,&b->plate,plate,n*16)) return stamp_error(g->error);
    calls[0].plane[1]=(Plane){u.w,u.h,0,257};
  }
  bool has_source=(view.buffers&4)!=0;
  if (has_source) {
    if (!bs_reserve(g,&b->source,bytes,
                    WGPUBufferUsage_Storage|WGPUBufferUsage_CopySrc|WGPUBufferUsage_CopyDst))
      return stamp_error(g->error);
    wgpuQueueWriteBuffer(g->queue,b->source.handle,0,data,bytes);
  }
  unsigned sw=0,sh=0;
  if (scatter.pipe) {
    if (!bs_reserve(g,&b->sum,4ull*p->spec.w*p->spec.h,WGPUBufferUsage_Storage|WGPUBufferUsage_CopyDst))
      return stamp_error(g->error);
    Plane grid=r->plane[p->spec.detail.w ? 9 : p->spec.history.w ? 3 : 0];
    calls[1]=calls[0];
    calls[1].extent[0]=sw=grid.w; calls[1].extent[1]=sh=grid.h;
  }
  if (!bs_upload(g,&b->args,calls,sizeof calls) ||
      !bs_reserve(g,&b->pixels,bytes,WGPUBufferUsage_Storage|WGPUBufferUsage_CopySrc|WGPUBufferUsage_CopyDst) ||
      !bs_reserve(g,&b->read,sub_bytes,WGPUBufferUsage_CopyDst|WGPUBufferUsage_MapRead)) return stamp_error(g->error);
  bs_push(g);
  if (!has_source) {
    const uint8_t *src=data;
    if (copy_bytes==row_bytes) {
      wgpuQueueWriteBuffer(g->queue,b->pixels.handle,(size_t)u.y*row_bytes,
                           src+(size_t)u.y*row_bytes,sub_bytes);
    } else {
      for (unsigned row=0;row<u.rh;row++) {
        size_t off=((size_t)u.y+row)*row_bytes+x_off;
        wgpuQueueWriteBuffer(g->queue,b->pixels.handle,off,src+off,copy_bytes);
      }
    }
  }
  WGPUCommandEncoder enc=wgpuDeviceCreateCommandEncoder(g->device,NULL);
  Binding args[]={{b->pixels,0},{b->args,0},{b->source,0},{r->data,0},{p->look,0},
                  {b->sum,0},{r->index,0},{r->atlas,0},{b->plate,0}};
  bool ok=enc!=NULL;
  if (ok && has_source) {
    if (copy_bytes==row_bytes) {
      wgpuCommandEncoderCopyBufferToBuffer(enc,b->source.handle,(size_t)u.y*row_bytes,
                                           b->pixels.handle,(size_t)u.y*row_bytes,sub_bytes);
    } else {
      for (unsigned row=0;row<u.rh;row++) {
        size_t off=((size_t)u.y+row)*row_bytes+x_off;
        wgpuCommandEncoderCopyBufferToBuffer(enc,b->source.handle,off,
                                             b->pixels.handle,off,copy_bytes);
      }
    }
  }
  if (ok && scatter.pipe) {
    wgpuCommandEncoderClearBuffer(enc,b->sum.handle,0,b->sum.size);
    args[1].offset=sizeof(Work);
    ok=bs_dispatch_mask(g,enc,scatter.pipe,args,scatter.mask,(sw+7)/8,(sh+7)/8,1);
    args[1].offset=0;
  }
  if (ok) ok=volume ? stamp_volume(g,enc,p,args,u.rw,u.rh) :
                     bs_dispatch_mask(g,enc,view.pipe,args,view.mask,(u.rw+7)/8,(u.rh+7)/8,1);
  if (ok) ok=bs_read_rect(g,enc,b->pixels,b->read,data,row_bytes,x_off,u.y,copy_bytes,u.rh);
  if (enc) wgpuCommandEncoderRelease(enc);
  return (bs_pop(g) && ok) || stamp_error(g->error);
}
static bool dispatch(void *data,bool linear,const float *plate,Uniform u,uint64_t handle) {
  if (!handle || handle>MaxPrograms || !slots[handle-1].program.kernels[View].pipe || !data ||
      !u.w || !u.h || u.w>8192 || u.h>8192 || u.w*u.h>33554432 || !(u.scale>0) || !isfinite(u.scale))
    return stamp_error("invalid stamp handle, scale or dimensions");
  Program *p=&slots[handle-1].program;
  if (p->kernels[View].linear!=linear) return stamp_error("half4 requires a linear stamp on the base canvas");
  if (!(u.alpha>=.004f) || !(u.width>0 && u.height>0)) return true;
  u.alpha=fminf(u.alpha,1);
  u.x=fminf(u.w,fmaxf(0,floorf(u.rx*u.scale)));
  u.y=fminf(u.h,fmaxf(0,floorf(u.ry*u.scale)));
  unsigned right=fminf(u.w,fmaxf(0,ceilf((u.rx+u.width)*u.scale)));
  unsigned bottom=fminf(u.h,fmaxf(0,ceilf((u.ry+u.height)*u.scale)));
  if (right<=u.x || bottom<=u.y) return true;
  u.rw=right-u.x;
  u.rh=bottom-u.y;
  u.stride=u.w;
  return expose(bs_compute(),&batch,p,data,plate,u);
}
uint64_t bloodshot_shader_dispatch_custom(uint8_t *data,uint64_t n,uint32_t w,uint32_t h,
                                             float scale,uint64_t handle,float x,float y,float rw,float rh,
                                             float time,float alpha,const float *params,uint64_t np) {
  if (n<4ull*w*h || np>21 || (np && !params)) return stamp_error("invalid BGRA slice or stamp parameters");
  Uniform u={.w=w,.h=h,.scale=scale,.time=time,.alpha=alpha,.rx=x,.ry=y,.width=rw,.height=rh,.zoom=1};
  for (unsigned i=0;i<np;i++) {
    if (i<16) u.params[i]=params[i]; else u.change[i-16]=params[i];
  }
  return dispatch(data,false,NULL,u,handle);
}
const char *bs_custom(void *data,bool linear,const float *plate,unsigned w,unsigned h,float scale,const float *p) {
  if (!(p[7]>=1 && p[7]<=MaxPrograms) || floorf(p[7])!=p[7] || p[16]!=8) return "invalid custom stamp pair";
  Uniform u={.w=w,.h=h,.scale=scale,.time=p[5],.alpha=p[6],.rx=p[1],.ry=p[2],.width=p[3],.height=p[4],
             .zoom=p[8]>0 ? p[8] : 1};
  memcpy(u.params,p+10,6*sizeof(float));
  memcpy(u.params+6,p+17,10*sizeof(float));
  memcpy(u.change,p+27,5*sizeof(float));
  return dispatch(data,linear,plate,u,p[7]) ? NULL : stamp_diagnostic();
}
const char *bs_backplate(float *rects,uint32_t *count,unsigned w,unsigned h,float scale,float **out) {
  size_t keep=0;
  for (unsigned j=0;j<*count;j++) {
    float *p=rects+16*j;
    if (j+1<*count && p[0]==7 && p[16]==8 && p[7]>=1 && p[7]<=MaxPrograms &&
        bloodshot_shader_is_linear(p[7])) {
      if (!*out) *out=calloc((size_t)w*h,16);
      if (!*out) return "cannot allocate custom plate";
      const char *err=bs_custom(*out,true,NULL,w,h,scale,p);
      if (err) return err;
      j++;
    } else {
      if (keep<j) memcpy(rects+16*keep,p,16*sizeof(float));
      keep++;
    }
  }
  *count=keep;
  return NULL;
}
