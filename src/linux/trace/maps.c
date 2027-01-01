// Raw RGBA, RG16 slopes, RGBA16 normals, RGBA16F HDR, and encoded glTF views
// share a one-based namespace. Colour and data roles must not share mip chains.
// Decode sRGB *before* any filtering, and preserve slope, normal, and HDR
// precision through the whole pyramid.
#include "maps.h"
#include "../../gpu/pathtrace_map_abi.h"
#include "../rows.h"
#include <stdatomic.h>
#ifdef _WIN32
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#include <wincodec.h>
#include "../../win/png_check.h"
#include "../../win/jpeg_check.h"
#else
#include <libavcodec/avcodec.h>
#include <libswscale/swscale.h>
#include <png.h>
#include <setjmp.h>
#endif
#include "maps_decode.h"
static void drop(Mips *p) {
  for (unsigned j=0;j<p->levels;j++) {
    free(p->pixels[j]);
    free(p->alpha[j]);
  }
  *p=(Mips){0};
}
static void dispose(Maps *m) {
  if (!m) return;
  for (unsigned i=0;i<m->used;i++)
    for (int k=0;k<2;k++) {
    drop(&m->images[i].role[k]);
  }
  free(m->pending_ids);
  free(m->images);
  free(m->bytes);
  for (uint32_t i=0;i<m->vol_count;i++) free(m->vols[i].bounds);
  free(m->vols);
  free(m->dome.pixels);
  free(m->dome.cdf);
  free(m);
}
const char *pt_maps(Maps **slot,const uint32_t *p,uint32_t n) {
  Maps *old=*slot;
  if (old && n==old->n && (!n || !memcmp(p,old->bytes,4ull*n))) {
    for (unsigned i=0;i<old->used;i++)
      old->images[i].wanted=old->images[i].prior=old->images[i].pending=0;
    old->pending_count=0;
    return NULL;
  }
  unsigned count=0;
  for (uint64_t i=0;i<n;) {
    if (++count>BS_MAP_MAX_COUNT || i+2>n || !p[i+1]) return "invalid Scene3D map record";
    uint32_t raw=p[i];
    uint32_t flags=raw&BS_MAP_FLAGS_MASK;
    if (flags&(flags-1u)) return "conflicting Scene3D 16-bit map flags";
    bool wide=(raw&BS_MAP_WIDE_FLAGS)!=0, r16=(raw&BS_MAP_R16_BIT)!=0, vol3d=(raw&BS_MAP_VOL3D_BIT)!=0;
    uint64_t w=raw&~(uint32_t)BS_MAP_FLAGS_MASK,h=p[i+1];
    uint64_t vol_words=0;
    if (!w) {
      if (raw || h>INT32_MAX) return "oversized or truncated Scene3D map";
    } else if (vol3d) {
      uint64_t ny=h&BS_VOL3D_HEIGHT_MASK, nz=(h>>BS_VOL3D_DEPTH_SHIFT)&BS_VOL3D_DEPTH_MASK;
      bool vf16=(h&BS_VOL3D_F16_BIT)!=0;
      if (w>BS_VOL3D_MAX_DIM || !ny || ny>BS_VOL3D_MAX_DIM || !nz || nz>BS_VOL3D_MAX_DIM)
        return "oversized or truncated Scene3D 3D volume";
      uint64_t vx=w*ny*nz;
      if (vx>(vf16 ? (uint64_t)BS_MAP_MAX_WIDE_TEXELS : (uint64_t)BS_MAP_MAX_TEXELS))
        return "oversized or truncated Scene3D 3D volume";
      vol_words=vf16 ? 2*vx : vx;
    } else {
      if (w>BS_MAP_MAX_DIM || h>BS_MAP_MAX_DIM)
        return "oversized or truncated Scene3D map";
      uint64_t px=(uint64_t)w*(uint64_t)h;
      if (px>(wide ? (uint64_t)BS_MAP_MAX_WIDE_TEXELS : (uint64_t)BS_MAP_MAX_TEXELS))
        return "oversized or truncated Scene3D map";
    }
    uint64_t words=w ? (vol3d ? vol_words : wide ? 2*w*h : r16 ? (w*h+1)/2 : w*h) : (h+3)/4;
    if (words>n-i-2)
      return "oversized or truncated Scene3D map";
    i+=2+words;
  }
  Maps *m=calloc(1,sizeof *m);
  if (!m) return "Scene3D map allocation failed";
  if (n) {
    m->bytes=malloc(4ull*n);
    m->images=calloc(count,sizeof(Image));
    m->pending_ids=calloc(count,sizeof(uint32_t));
    if (!m->bytes || !m->images || !m->pending_ids) { dispose(m); return "Scene3D image bank allocation failed"; }
    memcpy(m->bytes,p,4ull*n);
    for (uint64_t i=0;i<n;) {
      unsigned idx=m->used++;
      m->images[idx].record=m->bytes+i;
      uint32_t raw=p[i];
      bool wide=(raw&BS_MAP_WIDE_FLAGS)!=0, r16=(raw&BS_MAP_R16_BIT)!=0, vol3d=(raw&BS_MAP_VOL3D_BIT)!=0;
      uint64_t w=raw&~(uint32_t)BS_MAP_FLAGS_MASK,h=p[i+1];
      uint64_t step;
      if (!w) step=(h+3)/4;
      else if (vol3d) {
        uint64_t vx=w*(h&BS_VOL3D_HEIGHT_MASK)*((h>>BS_VOL3D_DEPTH_SHIFT)&BS_VOL3D_DEPTH_MASK);
        step=(h&BS_VOL3D_F16_BIT) ? 2*vx : vx;
      } else step=wide ? 2*w*h : r16 ? (w*h+1)/2 : w*h;
      // Preserve decoded mip chains (and their stamps) for byte-identical
      // records at the same slot across Geometry3D rewind/replace.
      if (old && idx<old->used) {
        const uint32_t *orec=old->images[idx].record;
        const uint32_t *oend=idx+1<old->used ? old->images[idx+1].record : old->bytes+old->n;
        if ((uint64_t)(oend-orec)==2+step && !memcmp(orec,p+i,4ull*(2+step))) {
          m->images[idx].role[0]=old->images[idx].role[0];
          m->images[idx].role[1]=old->images[idx].role[1];
          old->images[idx].role[0]=old->images[idx].role[1]=(Mips){0};
          if (old->dome.source==(int)(idx+1)) { m->dome=old->dome; old->dome=(Dome){0}; }
        }
      }
      i+=2+step;
    }
  }
  if (old && old->dome.source<0) { m->dome=old->dome; old->dome=(Dome){0}; }
  m->n=n;
  m->version=old ? old->version+1 : 1;
  m->next_stamp=old ? old->next_stamp : 0;
  dispose(old);
  *slot=m;
  return NULL;
}
enum { MapBatch = 16, MapParTexels = 65536 };
static const uint64_t MapBatchBytes = 256ull << 20;
// Match the *normalised* extent at every level, including the last cell.
// For n=2m-1 and i in [0,m), the footprint starts at 2i-i/m, so the
// three overlaps centred on 2i are i, m, m-i-1 in units of 1/m. There
// is no edge extension or wrap in the restriction operator. A constant
// (in particular a neutral 16-bit slope) passes through unchanged.
static inline V restrict_x(const V *row,unsigned x,unsigned w) {
  const V *p=row+2*x;
  V result=*p;
  if ((w&1) && x) result+=(p[-1]-*p)*((float)x/w);
  if (2*x+1<w) result+=(p[1]-*p)*((w&1) ? (float)(w/2-x)/w : .5f);
  return result;
}
typedef struct { const V *src; V *dst; unsigned w,h; } ReduceCtx;
static void reduce_row(void *ptr,unsigned y) {
  const ReduceCtx *c=ptr;
  unsigned w=c->w,h=c->h,nw=(w+1)/2;
  if (!(w&1) && !(h&1)) {
    const V *r0=c->src+(size_t)2*y*w;
    V *out=c->dst+(size_t)y*nw;
    for (unsigned x=0;x<nw;x++) {
      const V *p=r0+2*x;
      out[x]=.25f*((p[0]+p[1])+(p[w]+p[w+1]));
    }
    return;
  }
  const V *row=c->src+(size_t)2*y*w;
  V *out=c->dst+(size_t)y*nw;
  float before=(h&1) ? (float)y/h : 0,after=(h&1) ? (float)(h/2-y)/h : .5f;
  for (unsigned x=0;x<nw;x++) {
    V a=restrict_x(row,x,w),q=a;
    if (before) q+=before*(restrict_x(row-w,x,w)-a);
    if (after) q+=after*(restrict_x(row+w,x,w)-a);
    out[x]=q;
  }
}
static void reduce(const V *src,V *dst,unsigned w,unsigned h,bool par) {
  unsigned nw=(w+1)/2,nh=(h+1)/2;
  ReduceCtx c={src,dst,w,h};
  if (par && (size_t)nw*nh>=MapParTexels) bs_rows(nh,reduce_row,&c);
  else for (unsigned y=0;y<nh;y++) reduce_row(&c,y);
}
static inline float restrict_x1(const float *row,unsigned x,unsigned w) {
  const float *p=row+2*x;
  float result=*p;
  if ((w&1) && x) result+=(p[-1]-*p)*((float)x/w);
  if (2*x+1<w) result+=(p[1]-*p)*((w&1) ? (float)(w/2-x)/w : .5f);
  return result;
}
typedef struct { const float *src; float *dst; unsigned w,h; } Reduce1Ctx;
static void reduce1_row(void *ptr,unsigned y) {
  const Reduce1Ctx *c=ptr;
  unsigned w=c->w,h=c->h,nw=(w+1)/2;
  if (!(w&1) && !(h&1)) {
    const float *r0=c->src+(size_t)2*y*w;
    float *out=c->dst+(size_t)y*nw;
    for (unsigned x=0;x<nw;x++) {
      const float *p=r0+2*x;
      out[x]=.25f*((p[0]+p[1])+(p[w]+p[w+1]));
    }
    return;
  }
  const float *row=c->src+(size_t)2*y*w;
  float *out=c->dst+(size_t)y*nw;
  float before=(h&1) ? (float)y/h : 0,after=(h&1) ? (float)(h/2-y)/h : .5f;
  for (unsigned x=0;x<nw;x++) {
    float a=restrict_x1(row,x,w),q=a;
    if (before) q+=before*(restrict_x1(row-w,x,w)-a);
    if (after) q+=after*(restrict_x1(row+w,x,w)-a);
    out[x]=q;
  }
}
static void reduce1(const float *src,float *dst,unsigned w,unsigned h,bool par) {
  unsigned nw=(w+1)/2,nh=(h+1)/2;
  Reduce1Ctx c={src,dst,w,h};
  if (par && (size_t)nw*nh>=MapParTexels) bs_rows(nh,reduce1_row,&c);
  else for (unsigned y=0;y<nh;y++) reduce1_row(&c,y);
}
static inline bool f16_invalid(uint16_t h) {
  return (h&0x7c00u)==0x7c00u || ((h&0x8000u) && (h&0x7fffu));
}
static float f16_to_f32(uint16_t h) {
  uint32_t sign=((uint32_t)h&0x8000u)<<16;
  uint32_t exp=(h>>10)&0x1fu, frac=h&0x03ffu, bits;
  if (!exp) {
    if (!frac) bits=sign;
    else {
      int32_t e=113;
      while (!(frac&0x0400u)) { frac<<=1; e--; }
      bits=sign|((uint32_t)e<<23)|((frac&0x03ffu)<<13);
    }
  } else if (exp==0x1fu) {
    bits=sign|0x7f800000u|(frac<<13);
  } else {
    bits=sign|((exp+(127u-15u))<<23)|(frac<<13);
  }
  float out;
  memcpy(&out,&bits,sizeof out);
  return out;
}
typedef struct {
  const uint32_t *src;
  V *dst;
  float *alpha;
  const float *table;
  unsigned w;
  uint32_t raw;
  atomic_bool has_alpha,bad;
} UnpackCtx;
static void unpack_row(void *ptr,unsigned y) {
  UnpackCtx *c=ptr;
  size_t off=(size_t)y*c->w,end=off+c->w;
  const uint32_t *src=c->src;
  V *dst=c->dst;
  uint32_t raw=c->raw;
  bool row_alpha=false;
  if (raw&BS_MAP_NORM16_BIT) {
    for (size_t j=off;j<end;j++) {
      uint32_t a=src[2*j], b=src[2*j+1];
      dst[j]=v3((a&65535u)/65535.f,(a>>16)/65535.f,(b&65535u)/65535.f);
      row_alpha|=(b>>16)!=65535u;
    }
  } else if (raw&BS_MAP_HDR16_BIT) {
    for (size_t j=off;j<end;j++) {
      uint32_t a=src[2*j], b=src[2*j+1];
      uint16_t c0=a&65535u, c1=a>>16, c2=b&65535u, c3=b>>16;
      if (f16_invalid(c0) || f16_invalid(c1) || f16_invalid(c2) || f16_invalid(c3)) {
        atomic_store_explicit(&c->bad,true,memory_order_relaxed);
        return;
      }
      dst[j]=v3(f16_to_f32(c0),f16_to_f32(c1),f16_to_f32(c2));
      row_alpha|=c3!=0x3c00u;
    }
  } else if (raw&BS_MAP_R16_BIT) {
    for (size_t j=off;j<end;j++) {
      uint32_t q=(src[j>>1]>>((j&1u)*16u))&65535u;
      float v=q/65535.f;
      dst[j]=v3(v,v,v);
    }
  } else if (raw&BS_MAP_SLOPE_BIT) {
    for (size_t j=off;j<end;j++) {
      uint32_t a=src[j];
      dst[j]=v3((a&65535u)/65535.f,(a>>16)/65535.f,1);
    }
  } else {
    const float *table=c->table;
    uint32_t alpha_and=0xff000000u;
    for (size_t j=off;j<end;j++) {
      uint32_t a=src[j];
      dst[j]=v3(table[a&255u],table[(a>>8)&255u],table[(a>>16)&255u]);
      alpha_and&=a;
    }
    row_alpha=(alpha_and>>24)!=255u;
  }
  if (row_alpha) atomic_store_explicit(&c->has_alpha,true,memory_order_relaxed);
}
static void unpack_alpha_row(void *ptr,unsigned y) {
  UnpackCtx *c=ptr;
  size_t off=(size_t)y*c->w,end=off+c->w;
  const uint32_t *src=c->src;
  float *alpha=c->alpha;
  if (c->raw&BS_MAP_NORM16_BIT) {
    for (size_t j=off;j<end;j++) alpha[j]=(src[2*j+1]>>16)/65535.f;
  } else if (c->raw&BS_MAP_HDR16_BIT) {
    for (size_t j=off;j<end;j++) alpha[j]=f16_to_f32(src[2*j+1]>>16);
  } else {
    // Alpha stays linear even on sRGB colour views (matches RGBA8Unorm_sRGB).
    for (size_t j=off;j<end;j++) alpha[j]=((src[j]>>24)&255u)/255.f;
  }
}
static const char *build_mips(const uint32_t *src,uint32_t raw,unsigned w,unsigned h,
                              bool color,bool par,Mips *out) {
  Mips p={.width=w,.height=h,.levels=1};
  size_t count=(size_t)w*h;
  p.pixels[0]=malloc(sizeof(V)*count);
  if (!p.pixels[0]) return "Scene3D image allocation failed";
  float table[256];
  if (!(raw&(BS_MAP_NORM16_BIT|BS_MAP_HDR16_BIT|BS_MAP_R16_BIT|BS_MAP_SLOPE_BIT))) {
    for (unsigned i=0;i<256;i++)
      table[i]=color ? srgb_decode(i/255.f) : i/255.f;
  }
  UnpackCtx uc={.src=src,.dst=p.pixels[0],.table=table,.w=w,.raw=raw};
  bool par_rows=par && count>=MapParTexels;
  if (par_rows) bs_rows(h,unpack_row,&uc);
  else for (unsigned y=0;y<h;y++) unpack_row(&uc,y);
  if (atomic_load_explicit(&uc.bad,memory_order_relaxed)) {
    free(p.pixels[0]);
    return "invalid Scene3D RGBA16F texel";
  }
  if (atomic_load_explicit(&uc.has_alpha,memory_order_relaxed)) {
    p.alpha[0]=malloc(sizeof(float)*count);
    if (!p.alpha[0]) { drop(&p); return "Scene3D image allocation failed"; }
    uc.alpha=p.alpha[0];
    if (par_rows) bs_rows(h,unpack_alpha_row,&uc);
    else for (unsigned y=0;y<h;y++) unpack_alpha_row(&uc,y);
  }
  while (w>1 || h>1) {
    unsigned nw=(w+1)/2,nh=(h+1)/2;
    V *from=p.pixels[p.levels-1],*to=malloc(sizeof(V)*nw*nh);
    if (!to) { drop(&p); return "Scene3D mip allocation failed"; }
    if (p.alpha[0]) {
      float *ato=malloc(sizeof(float)*nw*nh);
      if (!ato) { free(to); drop(&p); return "Scene3D mip allocation failed"; }
      reduce1(p.alpha[p.levels-1],ato,w,h,par);
      p.alpha[p.levels]=ato;
    }
    p.pixels[p.levels++]=to;
    reduce(from,to,w,h,par);
    w=nw; h=nh;
  }
  *out=p;
  return NULL;
}
typedef struct {
  uint32_t idx,raw;
  unsigned mask,w,h;
  const uint32_t *src;
  uint32_t *decoded;
  const char *err;
} MapJob;
typedef struct { MapJob *jobs; const unsigned *list; } DecodeCtx;
static void decode_lane(void *ptr,unsigned lane) {
  DecodeCtx *c=ptr;
  MapJob *j=&c->jobs[c->list[lane]];
  unsigned w=0,h=0;
  uint32_t *px=decode_view((const uint8_t *)j->src,(int)j->h,&w,&h);
  if (!px) { j->err="cannot decode Scene3D embedded PNG/JPEG"; return; }
  j->decoded=px; j->src=px; j->w=w; j->h=h;
}
typedef struct {
  const MapJob *job;
  bool color;
  Mips out;
  const char *err;
} RoleJob;
static void role_lane(void *ptr,unsigned lane) {
  RoleJob *r=(RoleJob *)ptr+lane;
  const MapJob *j=r->job;
  r->err=build_mips(j->src,j->raw,j->w,j->h,r->color,false,&r->out);
}
void pt_maps_discard(Maps *m) {
  if (!m) return;
  for (uint32_t i=0;i<m->pending_count;i++)
    m->images[m->pending_ids[i]].pending=0;
  m->pending_count=0;
}
// Decode deferred embedded PNG/JPEG records once per unique image (shared when
// bound to both linear and sRGB roles) and build mip pyramids in bounded
// batches via bs_rows. Stamps and errors follow first-seen bind order.
const char *pt_maps_flush(Maps *m) {
  if (!m || !m->pending_count) return NULL;
  const unsigned cpus=bs_rows_cpus();
  // On a single CPU, decode and unpack one image at a time to keep its RGBA8
  // buffer hot in cache while still deduplicating dual linear/sRGB roles.
  const unsigned cap=cpus>1u ? MapBatch : 1u;
  const char *first_err=NULL;
  for (uint32_t base=0;base<m->pending_count && !first_err;) {
    const unsigned max_bn=m->pending_count-base<cap ? m->pending_count-base : cap;
    MapJob jobs[MapBatch];
    unsigned enc_list[MapBatch],enc_n=0,bn=0;
    uint64_t dec_bytes=0;
    while (bn<max_bn) {
      uint32_t idx=m->pending_ids[base+bn];
      const Image *img=&m->images[idx];
      const uint32_t *r=img->record;
      uint32_t raw=r[0];
      unsigned w=raw&~(uint32_t)BS_MAP_FLAGS_MASK;
      if (!w && max_bn>1u) {
        uint64_t est=peek_encoded_bytes((const uint8_t *)(r+2),(size_t)r[1]);
        if (enc_n>0u && est>MapBatchBytes-dec_bytes) break;
        uint64_t room=MapBatchBytes-dec_bytes;
        dec_bytes+=est<room ? est : room;
      }
      jobs[bn]=(MapJob){.idx=idx,.raw=raw,.mask=img->pending,.w=w,.h=r[1],.src=r+2};
      if (!w) enc_list[enc_n++]=bn;
      bn++;
    }
    if (enc_n) {
      DecodeCtx dc={jobs,enc_list};
      bs_rows(enc_n,decode_lane,&dc);
    }
    RoleJob rjobs[2*MapBatch];
    unsigned rn=0,big=0;
    for (unsigned i=0;i<bn;i++) {
      if (jobs[i].err) { first_err=jobs[i].err; break; }
      for (unsigned k=0;k<2;k++) {
        if (!(jobs[i].mask&(1u<<k))) continue;
        rjobs[rn++]=(RoleJob){.job=&jobs[i],.color=k!=0};
        if ((size_t)jobs[i].w*jobs[i].h>=MapParTexels) big++;
      }
    }
    // Avoid nesting bs_rows: fan out across roles when enough large roles fill
    // the pool, otherwise fan out across rows of each large image in turn.
    if (cpus>1u && big>=cpus) {
      bs_rows(rn,role_lane,rjobs);
    } else {
      for (unsigned r=0;r<rn;r++) {
        const MapJob *j=rjobs[r].job;
        rjobs[r].err=build_mips(j->src,j->raw,j->w,j->h,rjobs[r].color,cpus>1u,&rjobs[r].out);
        if (rjobs[r].err) { rn=r+1; break; }
      }
    }
    for (unsigned i=0;i<bn;i++) free(jobs[i].decoded);
    const char *role_err=NULL;
    for (unsigned r=0;r<rn;r++) {
      if (role_err) { drop(&rjobs[r].out); continue; }
      if (rjobs[r].err) { role_err=rjobs[r].err; continue; }
      rjobs[r].out.stamp=++m->next_stamp;
      m->images[rjobs[r].job->idx].role[rjobs[r].color]=rjobs[r].out;
    }
    if (role_err) first_err=role_err;
    base+=bn;
  }
  pt_maps_discard(m);
  return first_err;
}
static const char *bind(Maps *m,float ref,bool color,bool current) {
  if (!ref) return NULL;
  if (!(ref>=1 && ref<BS_MAP_BIND_MAX && floorf(ref)==ref)) return "invalid Scene3D map binding";
  unsigned id=(unsigned)ref & BS_MAP_BIND_MASK;
  if (!id || id>m->used) return "unknown Scene3D map";
  Image *image=m->images+id-1;
  if (current) image->wanted|=1u<<color;
  else image->prior|=1u<<color;
  if (image->role[color].levels) return NULL;
  uint32_t raw=image->record[0];
  if ((raw&BS_MAP_VOL3D_BIT)!=0) return "3D volume used as 2D Scene3D map";
  if ((raw&BS_MAP_SLOPE_BIT) && color) return "slope image used as Scene3D colour";
  if ((raw&BS_MAP_NORM16_BIT) && color) return "normal16 image used as Scene3D colour";
  if ((raw&BS_MAP_R16_BIT) && color) return "r16 scalar image used as Scene3D colour";
  if (!image->pending) m->pending_ids[m->pending_count++]=id-1u;
  image->pending|=1u<<color;
  return NULL;
}
const char *pt_bind(Maps *maps,const Material *m,bool current) {
  if (m->finish.w==BS_DRAW_PLUME) return NULL;
  static const unsigned slots[]={
    40,45,41,42,44,46,7,77,87,
    BS_DRAW_AUX_MAPS_OFFSET,BS_DRAW_AUX_MAPS_OFFSET+1,BS_DRAW_AUX_MAPS_OFFSET+2
  };
  for (unsigned i=0;i<12;i++) {
    if (slots[i]==77 && m->finish.w==BS_DRAW_INSTANCE) continue;
    if (slots[i]>=BS_DRAW_AUX_MAPS_OFFSET && m->finish.w!=BS_DRAW_INSTANCE) continue;
    const char *e=bind(maps,m->values[slots[i]],i<2,current);
    if (e) return e;
  }
  float ab=pt_alpha_binding(m);
  return ab!=0.f ? bind(maps,ab,false,current) : NULL;
}
const char *pt_bind_ref(Maps *maps,uint32_t mask_ref) {
  if (!mask_ref) return NULL;
  return bind(maps,(float)(mask_ref&BS_MASK_BIND_MASK),(mask_ref&BS_MASK_SRGB_BIT)!=0u,true);
}
// Publish only the validated current bindings. History is validated too,
// but a different map is a cut (history.c) and will never be traced here.
// Keep decoded CPU mips for the packet plus a bounded set for undo.
void pt_retain(Maps *m) {
  size_t budget=128u<<20;
  for (unsigned i=0;i<m->used;i++) {
    Image *image=&m->images[i];
    if (image->active!=image->wanted) {
      image->active=image->wanted;
      m->version++;
    }
    for (unsigned j=0;j<2;j++) {
      if ((image->active|image->prior)&(1u<<j)) continue;
      Mips *p=image->role+j;
      unsigned w=p->width,h=p->height;
      size_t bytes=0;
      for (unsigned k=0;k<p->levels;k++) {
        bytes+=(sizeof(V)+(p->alpha[k] ? sizeof(float) : 0))*w*h;
        w=(w+1)/2; h=(h+1)/2;
      }
      if (bytes>budget) drop(p);
      else budget-=bytes;
    }
  }
}
static inline unsigned wrap(int i,int n,unsigned mode) {
  if ((unsigned)i<(unsigned)n) return (unsigned)i;
  if (mode==1) return i<0 ? 0u : (unsigned)(n-1);
  unsigned period=mode==2 ? 2u*(unsigned)n : (unsigned)n;
  unsigned r;
  if ((period&(period-1u))==0u) {
    r=(unsigned)i&(period-1u);
  } else {
    int m=i%(int)period;
    r=(unsigned)(m<0 ? m+(int)period : m);
  }
  return r>=(unsigned)n ? period-1u-r : r;
}
static inline V sample(const Mips *p,unsigned mode,unsigned level,V2 uv) {
  int w=(p->width+(1u<<level)-1)>>level,h=(p->height+(1u<<level)-1)>>level;
  V2 xy=uv*(V2){w,h}-.5f;
  int x=(int)floorf(xy.x),y=(int)floorf(xy.y);
  const V *t=p->pixels[level];
  if ((unsigned)x<(unsigned)(w-1) && (unsigned)y<(unsigned)(h-1)) {
    t+=y*w+x;
    return mix(mix(t[0],t[1],xy.x-x),mix(t[w],t[w+1],xy.x-x),xy.y-y);
  }
  int u=wrap(x,w,mode%3),a=wrap(x+1,w,mode%3);
  int v=wrap(y,h,mode/3)*w,b=wrap(y+1,h,mode/3)*w;
  return mix(mix(t[v+u],t[v+a],xy.x-x),mix(t[b+u],t[b+a],xy.x-x),xy.y-y);
}
// Reduce once during light setup. The last mip overweights odd edge rows/columns.
V pt_color_mean(Maps *m,float ref) {
  Mips *p=&m->images[((unsigned)ref&BS_MAP_BIND_MASK)-1].role[1];
  if (!p->has_mean) {
    size_t n=(size_t)p->width*p->height;
    double r=0,g=0,b=0;
    for (size_t i=0;i<n;i++) {
      V c=p->pixels[0][i];
      r+=c.x; g+=c.y; b+=c.z;
    }
    p->mean=v3(r/n,g/n,b/n);
    p->has_mean=true;
  }
  return p->mean;
}
V2 pt_tex_size(const Maps *m,float ref,bool color) {
  unsigned id=(unsigned)ref;
  const Mips *p=&m->images[(id&BS_MAP_BIND_MASK)-1].role[color];
  return (V2){(float)p->width,(float)p->height};
}
float pt_tex_level(const Maps *m,float ref,V2 uv,float lod) {
  unsigned id=(unsigned)ref, mode=id>>BS_MAP_BIND_SHIFT;
  const Mips *p=&m->images[(id&BS_MAP_BIND_MASK)-1].role[0];
  if (p->levels<=1 || !isfinite(uv.x) || !isfinite(uv.y)) return p->pixels[p->levels-1][0].x;
  if (fabsf(uv.x)>16000) uv.x=mode%3==1 ? sat(uv.x) : fmodf(uv.x,2);
  if (fabsf(uv.y)>16000) uv.y=mode/3==1 ? sat(uv.y) : fmodf(uv.y,2);
  float clamped=bound(lod,0.f,(float)(p->levels-1));
  unsigned l=(unsigned)clamped;
  float a=sample(p,mode,l,uv).x;
  if (l+1>=p->levels || clamped==(float)l) return a;
  return lerp(a,sample(p,mode,l+1,uv).x,clamped-(float)l);
}
V pt_tex_level3(const Maps *m,float ref,bool color,V2 uv,float lod) {
  unsigned id=(unsigned)ref, mode=id>>BS_MAP_BIND_SHIFT;
  const Mips *p=&m->images[(id&BS_MAP_BIND_MASK)-1].role[color];
  if (p->levels<=1 || !isfinite(uv.x) || !isfinite(uv.y)) return p->pixels[p->levels-1][0];
  if (fabsf(uv.x)>16000) uv.x=mode%3==1 ? sat(uv.x) : fmodf(uv.x,2);
  if (fabsf(uv.y)>16000) uv.y=mode/3==1 ? sat(uv.y) : fmodf(uv.y,2);
  float clamped=bound(lod,0.f,(float)(p->levels-1));
  unsigned l=(unsigned)clamped;
  V a=sample(p,mode,l,uv);
  if (l+1>=p->levels || clamped==(float)l) return a;
  return mix(a,sample(p,mode,l+1,uv),clamped-(float)l);
}
V pt_tex(const Maps *m,float ref,bool color,V2 uv,V2 dx,V2 dy) {
  unsigned id=(unsigned)ref, mode=id>>BS_MAP_BIND_SHIFT;
  const Mips *p=&m->images[(id&BS_MAP_BIND_MASK)-1].role[color];
  if (p->levels==1) return p->pixels[0][0];
  V2 size={p->width,p->height},a=dx*size,b=dy*size;
  // Eigenvectors of J J^T are the two axes of the projected pixel in
  // texel space. Integrate the long one; only prefilter to the short one.
  float xx=a.x*a.x+b.x*b.x,xy=a.x*a.y+b.x*b.y,yy=a.y*a.y+b.y*b.y;
  float d=sqrtf(sq(xx-yy)+4*xy*xy),large=.5f*(xx+yy+d);
  float major=sqrtf(large),minor=hi(hi(1,major/16),sqrtf(hi(0,.5f*(xx+yy-d))));
  if (!isfinite(major) || !isfinite(uv.x) || !isfinite(uv.y)) return p->pixels[p->levels-1][0];
  if (fabsf(uv.x)>16000) uv.x=mode%3==1 ? sat(uv.x) : fmodf(uv.x,2);
  if (fabsf(uv.y)>16000) uv.y=mode/3==1 ? sat(uv.y) : fmodf(uv.y,2);
  if (major<=1) return sample(p,mode,0,uv);
  float lod=log2f(minor);
  if (lod>=p->levels-1) return p->pixels[p->levels-1][0];
  unsigned l=(unsigned)lod,n=(unsigned)bound(ceilf(major/minor-.05f),1,16);
  if (n==1u) {
    V a0=sample(p,mode,l,uv);
    return lod==l ? a0 : mix(a0,sample(p,mode,l+1,uv),lod-l);
  }
  V2 axis=xx>yy ? (V2){large-yy,xy} : (V2){xy,large-xx};
  axis*=major/(hi(1.e-15f,sqrtf(axis.x*axis.x+axis.y*axis.y))*size);
  V sum=rgb(0);
  for (unsigned i=0;i<n;i++) {
    V2 q=uv+axis*((i+.5f)/n-.5f);
    V a0=sample(p,mode,l,q);
    sum+=lod==l ? a0 : mix(a0,sample(p,mode,l+1,q),lod-l);
  }
  return sum/n;
}
static inline float sample_alpha(const Mips *p,unsigned mode,unsigned level,V2 uv) {
  int w=(p->width+(1u<<level)-1)>>level,h=(p->height+(1u<<level)-1)>>level;
  V2 xy=uv*(V2){w,h}-.5f;
  int x=(int)floorf(xy.x),y=(int)floorf(xy.y);
  const float *t=p->alpha[level];
  if ((unsigned)x<(unsigned)(w-1) && (unsigned)y<(unsigned)(h-1)) {
    t+=y*w+x;
    return lerp(lerp(t[0],t[1],xy.x-x),lerp(t[w],t[w+1],xy.x-x),xy.y-y);
  }
  int u=wrap(x,w,mode%3),a=wrap(x+1,w,mode%3);
  int v=wrap(y,h,mode/3)*w,b=wrap(y+1,h,mode/3)*w;
  return lerp(lerp(t[v+u],t[v+a],xy.x-x),lerp(t[b+u],t[b+a],xy.x-x),xy.y-y);
}
float pt_tex_level_a(const Maps *m,float ref,bool color,V2 uv,float lod) {
  unsigned id=(unsigned)ref, mode=id>>BS_MAP_BIND_SHIFT;
  const Mips *p=&m->images[(id&BS_MAP_BIND_MASK)-1].role[color];
  if (!p->alpha[0]) return 1.f;
  if (p->levels<=1 || !isfinite(uv.x) || !isfinite(uv.y)) return p->alpha[p->levels-1][0];
  if (fabsf(uv.x)>16000) uv.x=mode%3==1 ? sat(uv.x) : fmodf(uv.x,2);
  if (fabsf(uv.y)>16000) uv.y=mode/3==1 ? sat(uv.y) : fmodf(uv.y,2);
  float clamped=bound(lod,0.f,(float)(p->levels-1));
  unsigned l=(unsigned)clamped;
  float a=sample_alpha(p,mode,l,uv);
  if (l+1>=p->levels || clamped==(float)l) return a;
  return lerp(a,sample_alpha(p,mode,l+1,uv),clamped-(float)l);
}
float pt_tex_a(const Maps *m,float ref,bool color,V2 uv,V2 dx,V2 dy) {
  unsigned id=(unsigned)ref, mode=id>>BS_MAP_BIND_SHIFT;
  const Mips *p=&m->images[(id&BS_MAP_BIND_MASK)-1].role[color];
  if (!p->alpha[0]) return 1.f;
  if (p->levels==1) return p->alpha[0][0];
  V2 size={p->width,p->height},a=dx*size,b=dy*size;
  float xx=a.x*a.x+b.x*b.x,xy=a.x*a.y+b.x*b.y,yy=a.y*a.y+b.y*b.y;
  float d=sqrtf(sq(xx-yy)+4*xy*xy),large=.5f*(xx+yy+d);
  float major=sqrtf(large),minor=hi(hi(1,major/16),sqrtf(hi(0,.5f*(xx+yy-d))));
  if (!isfinite(major) || !isfinite(uv.x) || !isfinite(uv.y)) return p->alpha[p->levels-1][0];
  if (fabsf(uv.x)>16000) uv.x=mode%3==1 ? sat(uv.x) : fmodf(uv.x,2);
  if (fabsf(uv.y)>16000) uv.y=mode/3==1 ? sat(uv.y) : fmodf(uv.y,2);
  if (major<=1) return sample_alpha(p,mode,0,uv);
  float lod=log2f(minor);
  if (lod>=p->levels-1) return p->alpha[p->levels-1][0];
  unsigned l=(unsigned)lod,n=(unsigned)bound(ceilf(major/minor-.05f),1,16);
  if (n==1u) {
    float a0=sample_alpha(p,mode,l,uv);
    return lod==l ? a0 : lerp(a0,sample_alpha(p,mode,l+1,uv),lod-l);
  }
  V2 axis=xx>yy ? (V2){large-yy,xy} : (V2){xy,large-xx};
  axis*=major/(hi(1.e-15f,sqrtf(axis.x*axis.x+axis.y*axis.y))*size);
  float sum=0.f;
  for (unsigned i=0;i<n;i++) {
    V2 q=uv+axis*((i+.5f)/n-.5f);
    float a0=sample_alpha(p,mode,l,q);
    sum+=lod==l ? a0 : lerp(a0,sample_alpha(p,mode,l+1,q),lod-l);
  }
  return sum/n;
}
