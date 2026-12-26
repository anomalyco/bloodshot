// Dynamically loaded OIDN 2.x CUDA/CPU denoising with packed host staging.
#define _POSIX_C_SOURCE 200809L
#include "oidn.h"
#include "../rows.h"
#if defined(__aarch64__)
#include <arm_neon.h>
#endif
#include <dlfcn.h>
#include <pthread.h>
#include <stdarg.h>
#include <stdio.h>
#include <stdlib.h>
#include <time.h>

typedef struct OIDNDeviceImpl *OidnDevice;
typedef struct OIDNBufferImpl *OidnBuffer;
typedef struct OIDNFilterImpl *OidnFilter;
typedef OidnDevice (*FnNewDevice)(int);
typedef void (*FnReleaseDevice)(OidnDevice);
typedef void (*FnCommitDevice)(OidnDevice);
typedef int (*FnGetDeviceError)(OidnDevice, const char **);
typedef int (*FnGetDeviceInt)(OidnDevice, const char *);
typedef void (*FnSetDeviceInt)(OidnDevice, const char *, int);
typedef void (*FnSetDeviceBool)(OidnDevice, const char *, bool);
typedef OidnBuffer (*FnNewBuffer)(OidnDevice, size_t);
typedef void (*FnReleaseBuffer)(OidnBuffer);
typedef void (*FnWriteBuffer)(OidnBuffer, size_t, size_t, const void *);
typedef void (*FnReadBuffer)(OidnBuffer, size_t, size_t, void *);
typedef void *(*FnGetBufferData)(OidnBuffer);
typedef int (*FnGetBufferStorage)(OidnBuffer);
typedef OidnFilter (*FnNewFilter)(OidnDevice, const char *);
typedef void (*FnReleaseFilter)(OidnFilter);
typedef void (*FnSetFilterImage)(OidnFilter, const char *, OidnBuffer, int,
                                 size_t, size_t, size_t, size_t, size_t);
typedef void (*FnSetFilterBool)(OidnFilter, const char *, bool);
typedef void (*FnSetFilterInt)(OidnFilter, const char *, int);
typedef void (*FnCommitFilter)(OidnFilter);
typedef void (*FnExecuteFilter)(OidnFilter);

typedef struct {
  FnNewDevice newDevice;
  FnReleaseDevice releaseDevice;
  FnCommitDevice commitDevice;
  FnGetDeviceError getDeviceError;
  FnGetDeviceInt getDeviceInt;
  FnSetDeviceInt setDeviceInt;
  FnSetDeviceBool setDeviceBool;
  FnNewBuffer newBuffer;
  FnReleaseBuffer releaseBuffer;
  FnWriteBuffer writeBuffer;
  FnReadBuffer readBuffer;
  FnGetBufferData getBufferData;
  FnGetBufferStorage getBufferStorage;
  FnNewFilter newFilter;
  FnReleaseFilter releaseFilter;
  FnSetFilterImage setFilterImage;
  FnSetFilterBool setFilterBool;
  FnSetFilterInt setFilterInt;
  FnCommitFilter commitFilter;
  FnExecuteFilter executeFilter;
} OidnApi;

typedef enum { AuxPrefilter, AuxClean, AuxNoisy } AuxMode;
typedef struct {
  OidnApi api;
  void *lib;
  OidnDevice dev;
  OidnFilter filter,albedoFilter,normalFilter;
  OidnBuffer color,albedo,normal;
  void *hostColor,*hostAlbedo,*hostNormal;
  size_t bufferCap,hostCap;
  char *libKey,*deviceKey;
  unsigned w,h;
  int version,quality,device;
  AuxMode aux;
  bool ready,bound,f32;
} OidnState;

enum {
  DeviceCpu=1,DeviceCuda=3,ErrorNone=0,ErrorInvalidArgument=2,
  FormatFloat3=3,FormatHalf3=259,QualityFast=4,QualityBalanced=5,QualityHigh=6,
  StorageHost=1,StorageManaged=3
};
static OidnState g_oidn;
static pthread_mutex_t g_oidnMutex=PTHREAD_MUTEX_INITIALIZER;
static _Thread_local char g_oidnError[1024];

static const char *oidn_error(const char *fmt,...) {
  va_list ap;
  va_start(ap,fmt);
  vsnprintf(g_oidnError,sizeof g_oidnError,fmt,ap);
  va_end(ap);
  return g_oidnError;
}
static bool oidn_check(const char *what) {
  const char *msg=NULL;
  int code=g_oidn.api.getDeviceError(g_oidn.dev,&msg);
  if (code==ErrorNone) return true;
  oidn_error("BLOODSHOT_DENOISE=oidn %s failed (code %d): %s",what,code,msg ? msg : "unknown error");
  return false;
}
static double oidn_ms(void) {
  struct timespec ts;
  clock_gettime(CLOCK_MONOTONIC,&ts);
  return (double)ts.tv_sec*1000.+(double)ts.tv_nsec*1.e-6;
}
static bool oidn_same(const char *a,const char *b) { return a && b && strcmp(a,b)==0; }
#if !defined(__aarch64__)
static inline float oidn_clean(float x,float lo,float hi) { return isfinite(x) ? bound(x,lo,hi) : 0; }
#endif

// IEEE-754 binary16, round-to-nearest-even: baseline AArch64 NEON (FCVTN/FCVTL),
// native _Float16 where supported, or portable bit-exact fallback.
#if defined(__aarch64__)
static inline float32x4_t oidn_clean4(float32x4_t v,float lo,float hi) {
  const uint32x4_t exp_mask=vdupq_n_u32(0x7f800000u);
  uint32x4_t fin=vcltq_u32(vandq_u32(vreinterpretq_u32_f32(v),exp_mask),exp_mask);
  float32x4_t cl=vminq_f32(vmaxq_f32(v,vdupq_n_f32(lo)),vdupq_n_f32(hi));
  return vbslq_f32(fin,cl,vdupq_n_f32(0.f));
}
static inline void oidn_store_f16x3(uint16_t *dst,float32x4_t v) {
  uint16x4_t h=vreinterpret_u16_f16(vcvt_f16_f32(v));
  uint32_t lo2=vget_lane_u32(vreinterpret_u32_u16(h),0);
  uint16_t hi1=vget_lane_u16(h,2);
  memcpy(dst,&lo2,4);
  memcpy(dst+2,&hi1,2);
}
static inline float32x4_t oidn_load_f16x3(const uint16_t *src) {
  uint32_t lo2;
  uint16_t hi1;
  memcpy(&lo2,src,4);
  memcpy(&hi1,src+2,2);
  uint16x4_t h=vset_lane_u16(hi1,vreinterpret_u16_u32(vdup_n_u32(lo2)),2);
  return vcvt_f32_f16(vreinterpret_f16_u16(h));
}
#else
static inline uint16_t oidn_f16(float f) {
#if defined(__FLT16_MANT_DIG__) && defined(__F16C__)
  _Float16 h=(_Float16)f;
  uint16_t out;
  memcpy(&out,&h,sizeof out);
  return out;
#else
  uint32_t u;
  memcpy(&u,&f,sizeof u);
  uint32_t sign=(u>>16)&0x8000u,mant=u&0x7fffffu;
  int exp=(int)((u>>23)&0xffu);
  if (exp==255) return (uint16_t)(sign|0x7c00u|(mant ? 0x200u|(mant>>13) : 0));
  exp=exp-127+15;
  if (exp<=0) {
    if (exp < -10) return (uint16_t)sign;
    mant|=0x800000u;
    unsigned shift=(unsigned)(14-exp);
    uint32_t out=mant>>shift,rem=mant&((1u<<shift)-1u),half=1u<<(shift-1);
    if (rem>half || (rem==half && (out&1u))) out++;
    return (uint16_t)(sign|out);
  }
  if (exp>=31) return (uint16_t)(sign|0x7c00u);
  uint32_t out=sign|((uint32_t)exp<<10)|(mant>>13),rem=mant&0x1fffu;
  if (rem>0x1000u || (rem==0x1000u && (out&1u))) out++;
  return (uint16_t)out;
#endif
}
static inline float oidn_float(uint16_t h) {
#if defined(__FLT16_MANT_DIG__) && defined(__F16C__)
  _Float16 v;
  memcpy(&v,&h,sizeof v);
  return (float)v;
#else
  uint32_t sign=(uint32_t)(h&0x8000u)<<16,mant=h&0x3ffu;
  unsigned exp=(h>>10)&31u;
  uint32_t u;
  if (!exp) {
    if (!mant) u=sign;
    else {
      int e=-14;
      while (!(mant&0x400u)) { mant<<=1; e--; }
      mant&=0x3ffu;
      u=sign|((uint32_t)(e+127)<<23)|(mant<<13);
    }
  } else if (exp==31) u=sign|0x7f800000u|(mant<<13);
  else u=sign|((exp+112u)<<23)|(mant<<13);
  float f;
  memcpy(&f,&u,sizeof f);
  return f;
#endif
}
#endif
static AuxMode oidn_aux(void) {
  const char *v=getenv("BLOODSHOT_DENOISE_AUX");
  if (v && strcmp(v,"prefilter")==0) return AuxPrefilter;
  if (v && strcmp(v,"noisy")==0) return AuxNoisy;
  return AuxClean;
}
static const char *oidn_aux_name(AuxMode aux) {
  return aux==AuxPrefilter ? "prefilter" : aux==AuxNoisy ? "noisy" : "clean";
}
static int oidn_quality(void) {
  const char *v=getenv("BLOODSHOT_DENOISE_QUALITY");
  if (v && strcmp(v,"fast")==0) return QualityFast;
  if (v && strcmp(v,"balanced")==0) return QualityBalanced;
  return QualityHigh;
}
static const char *oidn_quality_name(int q) {
  return q==QualityFast ? "fast" : q==QualityBalanced ? "balanced" : "high";
}
static int oidn_threads(void) {
  const char *v=getenv("BLOODSHOT_OIDN_THREADS");
  if (!v || !*v) return 0;
  char *end=NULL;
  long n=strtol(v,&end,10);
  return end && !*end && n>=1 && n<=1024 ? (int)n : 0;
}

static void oidn_release_filters(void) {
  if (g_oidn.api.releaseFilter) {
    if (g_oidn.filter) g_oidn.api.releaseFilter(g_oidn.filter);
    if (g_oidn.albedoFilter) g_oidn.api.releaseFilter(g_oidn.albedoFilter);
    if (g_oidn.normalFilter) g_oidn.api.releaseFilter(g_oidn.normalFilter);
  }
  g_oidn.filter=g_oidn.albedoFilter=g_oidn.normalFilter=NULL;
  g_oidn.bound=false;
}
static void oidn_release_buffers(void) {
  if (g_oidn.api.releaseBuffer) {
    if (g_oidn.color) g_oidn.api.releaseBuffer(g_oidn.color);
    if (g_oidn.albedo) g_oidn.api.releaseBuffer(g_oidn.albedo);
    if (g_oidn.normal) g_oidn.api.releaseBuffer(g_oidn.normal);
  }
  g_oidn.color=g_oidn.albedo=g_oidn.normal=NULL;
  g_oidn.bufferCap=0;
}
static void oidn_release_state(void) {
  oidn_release_filters();
  oidn_release_buffers();
  if (g_oidn.dev && g_oidn.api.releaseDevice) g_oidn.api.releaseDevice(g_oidn.dev);
  free(g_oidn.hostColor); free(g_oidn.hostAlbedo); free(g_oidn.hostNormal);
  free(g_oidn.libKey); free(g_oidn.deviceKey);
  // The library stays loaded: CUDA and TBB may still have atexit teardown hooks.
  memset(&g_oidn,0,sizeof g_oidn);
}

static bool oidn_load_lib(void) {
  static const char *const paths[]={
    "libOpenImageDenoise.so.2","libOpenImageDenoise.so",
    "/usr/local/lib/libOpenImageDenoise.so.2",
    "/usr/lib/aarch64-linux-gnu/libOpenImageDenoise.so.2",
    "/usr/lib/x86_64-linux-gnu/libOpenImageDenoise.so.2"
  };
  const char *env=getenv("BLOODSHOT_OIDN_LIB");
  void *lib=NULL;
  if (env && *env) {
    lib=dlopen(env,RTLD_NOW|RTLD_LOCAL);
    if (!lib) {
      const char *msg=dlerror();
      oidn_error("BLOODSHOT_DENOISE=oidn failed to load BLOODSHOT_OIDN_LIB='%s': %s",
                 env,msg ? msg : "dlopen failed");
      return false;
    }
  } else {
    for (unsigned i=0;i<sizeof paths/sizeof paths[0];i++) {
      lib=dlopen(paths[i],RTLD_NOW|RTLD_LOCAL);
      if (lib) break;
    }
    if (!lib) {
      oidn_error("BLOODSHOT_DENOISE=oidn could not find libOpenImageDenoise.so.2; set BLOODSHOT_OIDN_LIB to its path");
      return false;
    }
  }
  OidnApi a={0};
#define OIDN_REQ(field,name) do { \
  void *sym=dlsym(lib,name); \
  if (!sym) { oidn_error("BLOODSHOT_DENOISE=oidn: missing required symbol '%s'",name); return false; } \
  memcpy(&a.field,&sym,sizeof a.field); \
} while (0)
#define OIDN_OPT(field,name) do { \
  void *sym=dlsym(lib,name); \
  if (sym) memcpy(&a.field,&sym,sizeof a.field); \
} while (0)
  OIDN_REQ(newDevice,"oidnNewDevice");
  OIDN_REQ(releaseDevice,"oidnReleaseDevice");
  OIDN_REQ(commitDevice,"oidnCommitDevice");
  OIDN_REQ(getDeviceError,"oidnGetDeviceError");
  OIDN_REQ(newBuffer,"oidnNewBuffer");
  OIDN_REQ(releaseBuffer,"oidnReleaseBuffer");
  OIDN_REQ(writeBuffer,"oidnWriteBuffer");
  OIDN_REQ(readBuffer,"oidnReadBuffer");
  OIDN_REQ(newFilter,"oidnNewFilter");
  OIDN_REQ(releaseFilter,"oidnReleaseFilter");
  OIDN_REQ(setFilterImage,"oidnSetFilterImage");
  OIDN_REQ(setFilterBool,"oidnSetFilterBool");
  OIDN_REQ(commitFilter,"oidnCommitFilter");
  OIDN_REQ(executeFilter,"oidnExecuteFilter");
  OIDN_OPT(getDeviceInt,"oidnGetDeviceInt");
  OIDN_OPT(setDeviceInt,"oidnSetDeviceInt");
  OIDN_OPT(setDeviceBool,"oidnSetDeviceBool");
  OIDN_OPT(setFilterInt,"oidnSetFilterInt");
  OIDN_OPT(getBufferData,"oidnGetBufferData");
  OIDN_OPT(getBufferStorage,"oidnGetBufferStorage");
#undef OIDN_REQ
#undef OIDN_OPT
  g_oidn.api=a;
  g_oidn.lib=lib;
  return true;
}
static OidnDevice oidn_create(int type) {
  OidnDevice dev=g_oidn.api.newDevice(type);
  if (!dev) {
    const char *msg=NULL;
    int code=g_oidn.api.getDeviceError(NULL,&msg);
    oidn_error("BLOODSHOT_DENOISE=oidn failed to create %s device (code %d): %s",
               type==DeviceCuda ? "CUDA" : "CPU",code,msg ? msg : "unknown error");
    return NULL;
  }
  g_oidn.dev=dev;
  if (type==DeviceCpu) {
    if (g_oidn.api.setDeviceBool) g_oidn.api.setDeviceBool(dev,"setAffinity",false);
    int threads=oidn_threads();
    if (threads && g_oidn.api.setDeviceInt) g_oidn.api.setDeviceInt(dev,"numThreads",threads);
  }
  g_oidn.api.commitDevice(dev);
  if (!oidn_check("oidnCommitDevice")) {
    g_oidn.api.releaseDevice(dev);
    g_oidn.dev=NULL;
    (void)g_oidn.api.getDeviceError(NULL,NULL);
    return NULL;
  }
  return dev;
}
static bool oidn_ready(void) {
  const char *lib=getenv("BLOODSHOT_OIDN_LIB");
  const char *selection=getenv("BLOODSHOT_OIDN_DEVICE");
  lib=lib ? lib : "";
  selection=selection ? selection : "";
  if (g_oidn.ready && oidn_same(lib,g_oidn.libKey) && oidn_same(selection,g_oidn.deviceKey)) return true;
  oidn_release_state();
  if (*selection && strcmp(selection,"auto") && strcmp(selection,"cuda") && strcmp(selection,"cpu")) {
    oidn_error("BLOODSHOT_DENOISE=oidn: invalid BLOODSHOT_OIDN_DEVICE='%s' (expected auto, cuda, or cpu)",selection);
    return false;
  }
  if (!oidn_load_lib()) return false;
  g_oidn.libKey=strdup(lib);
  g_oidn.deviceKey=strdup(selection);
  if (!g_oidn.libKey || !g_oidn.deviceKey) {
    oidn_error("BLOODSHOT_DENOISE=oidn: device configuration allocation failed");
    return false;
  }
  bool forceCuda=!strcmp(selection,"cuda"),forceCpu=!strcmp(selection,"cpu");
  const char *visible=getenv("CUDA_VISIBLE_DEVICES");
  bool skipCuda=!forceCuda && visible && (!*visible || !strcmp(visible,"-1"));
  if (!forceCpu && !skipCuda) {
    g_oidn.dev=oidn_create(DeviceCuda);
    if (g_oidn.dev) g_oidn.device=DeviceCuda;
    else if (forceCuda) return false;
    else {
      (void)g_oidn.api.getDeviceError(NULL,NULL);
      oidn_error("%s","");
    }
  }
  if (!g_oidn.dev) {
    g_oidn.dev=oidn_create(DeviceCpu);
    if (!g_oidn.dev) return false;
    g_oidn.device=DeviceCpu;
  }
  if (g_oidn.api.getDeviceInt) {
    g_oidn.version=g_oidn.api.getDeviceInt(g_oidn.dev,"version");
    if (!oidn_check("oidnGetDeviceInt(version)")) return false;
  }
  g_oidn.ready=true;
  return true;
}
static bool oidn_quality_set(OidnFilter f,int quality) {
  if (!g_oidn.api.setFilterInt || g_oidn.version<20100) return true;
  g_oidn.api.setFilterInt(f,"quality",quality);
  const char *msg=NULL;
  int code=g_oidn.api.getDeviceError(g_oidn.dev,&msg);
  if (code==ErrorNone || code==ErrorInvalidArgument) return true;
  oidn_error("BLOODSHOT_DENOISE=oidn oidnSetFilterInt(quality) failed (code %d): %s",
             code,msg ? msg : "unknown error");
  return false;
}
static OidnFilter oidn_filter(const char *name) {
  OidnFilter f=g_oidn.api.newFilter(g_oidn.dev,"RT");
  if (!f || !oidn_check(name)) {
    if (f) g_oidn.api.releaseFilter(f);
    if (!f) oidn_error("BLOODSHOT_DENOISE=oidn: %s returned NULL",name);
    return NULL;
  }
  return f;
}
static bool oidn_host(size_t bytes) {
  if (bytes<=g_oidn.hostCap) return true;
  void *c=malloc(bytes),*a=malloc(bytes),*n=malloc(bytes);
  if (!c || !a || !n) {
    free(c); free(a); free(n);
    oidn_error("BLOODSHOT_DENOISE=oidn: host staging allocation failed (%zu bytes per image)",bytes);
    return false;
  }
  free(g_oidn.hostColor); free(g_oidn.hostAlbedo); free(g_oidn.hostNormal);
  g_oidn.hostColor=c; g_oidn.hostAlbedo=a; g_oidn.hostNormal=n; g_oidn.hostCap=bytes;
  return true;
}
static bool oidn_buffers(size_t bytes,bool f32) {
  if (g_oidn.color && bytes<=g_oidn.bufferCap && g_oidn.f32==f32) return true;
  OidnBuffer c=g_oidn.api.newBuffer(g_oidn.dev,bytes);
  OidnBuffer a=g_oidn.api.newBuffer(g_oidn.dev,bytes);
  OidnBuffer n=g_oidn.api.newBuffer(g_oidn.dev,bytes);
  if (!c || !a || !n || !oidn_check("oidnNewBuffer")) {
    if (c) g_oidn.api.releaseBuffer(c);
    if (a) g_oidn.api.releaseBuffer(a);
    if (n) g_oidn.api.releaseBuffer(n);
    if (!c || !a || !n) oidn_error("BLOODSHOT_DENOISE=oidn: oidnNewBuffer returned NULL");
    return false;
  }
  oidn_release_buffers();
  g_oidn.color=c; g_oidn.albedo=a; g_oidn.normal=n;
  g_oidn.bufferCap=bytes; g_oidn.f32=f32;
  return true;
}
static bool oidn_bind(unsigned w,unsigned h,bool f32,AuxMode aux,int quality) {
  oidn_release_filters();
  g_oidn.filter=oidn_filter("oidnNewFilter(RT)");
  if (!g_oidn.filter) return false;
  g_oidn.api.setFilterBool(g_oidn.filter,"hdr",true);
  g_oidn.api.setFilterBool(g_oidn.filter,"cleanAux",aux!=AuxNoisy);
  if (!oidn_check("oidnSetFilterBool") || !oidn_quality_set(g_oidn.filter,quality)) return false;
  int fmt=f32 ? FormatFloat3 : FormatHalf3;
  size_t pixel=f32 ? 3*sizeof(float) : 3*sizeof(uint16_t),row=(size_t)w*pixel;
  OidnFilter f=g_oidn.filter;
  g_oidn.api.setFilterImage(f,"color",g_oidn.color,fmt,w,h,0,pixel,row);
  g_oidn.api.setFilterImage(f,"albedo",g_oidn.albedo,fmt,w,h,0,pixel,row);
  g_oidn.api.setFilterImage(f,"normal",g_oidn.normal,fmt,w,h,0,pixel,row);
  g_oidn.api.setFilterImage(f,"output",g_oidn.color,fmt,w,h,0,pixel,row);
  g_oidn.api.commitFilter(f);
  if (!oidn_check("oidnCommitFilter")) return false;
  if (aux==AuxPrefilter) {
    int aq=quality>QualityFast ? quality-1 : QualityFast;
    g_oidn.albedoFilter=oidn_filter("oidnNewFilter(RT/albedo)");
    g_oidn.normalFilter=oidn_filter("oidnNewFilter(RT/normal)");
    if (!g_oidn.albedoFilter || !g_oidn.normalFilter) return false;
    OidnFilter *fs[]={&g_oidn.albedoFilter,&g_oidn.normalFilter};
    const char *names[]={"albedo","normal"};
    OidnBuffer bs[]={g_oidn.albedo,g_oidn.normal};
    for (unsigned i=0;i<2;i++) {
      f=*fs[i];
      g_oidn.api.setFilterBool(f,"hdr",false);
      if (!oidn_check("oidnSetFilterBool(aux)") || !oidn_quality_set(f,aq)) return false;
      g_oidn.api.setFilterImage(f,names[i],bs[i],fmt,w,h,0,pixel,row);
      g_oidn.api.setFilterImage(f,"output",bs[i],fmt,w,h,0,pixel,row);
      g_oidn.api.commitFilter(f);
      if (!oidn_check(i ? "oidnCommitFilter(normal)" : "oidnCommitFilter(albedo)")) return false;
    }
  }
  g_oidn.w=w; g_oidn.h=h; g_oidn.aux=aux; g_oidn.quality=quality; g_oidn.bound=true;
  return true;
}
typedef struct {
  const V4 *in;
  const Guide *guide;
  V4 *out;
  void *color,*albedo,*normal;
  unsigned w;
} OidnRowJob;

static void oidn_pack_f16_row(void *ctx,unsigned y) {
  const OidnRowJob *j=ctx;
  size_t base=(size_t)y*j->w;
  const V4 *in=j->in+base;
  const Guide *gp=j->guide+base;
  uint16_t *dc=(uint16_t *)j->color+3*base;
  uint16_t *da=(uint16_t *)j->albedo+3*base;
  uint16_t *dn=(uint16_t *)j->normal+3*base;
  for (unsigned x=0;x<j->w;x++,dc+=3,da+=3,dn+=3) {
    V4 c=in[x];
    const Guide *g=gp+x;
    bool bg=g->id==Gap || g->z>=59999.f;
#if defined(__aarch64__)
    float32x4_t cv={c.x,c.y,c.z,0.f};
    oidn_store_f16x3(dc,oidn_clean4(cv,0.f,65000.f));
    if (bg) {
      memset(da,0,6);
      memset(dn,0,6);
      continue;
    }
    float32x4_t av={g->tint.x,g->tint.y,g->tint.z,0.f};
    oidn_store_f16x3(da,oidn_clean4(av,0.f,1.f));
    V gn=g->normal;
    float d2=dot(gn,gn);
    if (finite3(gn) && isfinite(d2) && d2>=1.e-8f) {
      float inv=1.f/sqrtf(d2);
      float32x4_t nv={gn.x*inv,gn.y*inv,gn.z*inv,0.f};
      oidn_store_f16x3(dn,oidn_clean4(nv,-1.f,1.f));
    } else {
      memset(dn,0,6);
    }
#else
    dc[0]=oidn_f16(oidn_clean(c.x,0,65000));
    dc[1]=oidn_f16(oidn_clean(c.y,0,65000));
    dc[2]=oidn_f16(oidn_clean(c.z,0,65000));
    if (bg) { memset(da,0,6); memset(dn,0,6); continue; }
    da[0]=oidn_f16(oidn_clean(g->tint.x,0,1));
    da[1]=oidn_f16(oidn_clean(g->tint.y,0,1));
    da[2]=oidn_f16(oidn_clean(g->tint.z,0,1));
    V gn=g->normal;
    float d2=dot(gn,gn);
    if (finite3(gn) && isfinite(d2) && d2>=1.e-8f) {
      float inv=1.f/sqrtf(d2);
      dn[0]=oidn_f16(oidn_clean(gn.x*inv,-1,1));
      dn[1]=oidn_f16(oidn_clean(gn.y*inv,-1,1));
      dn[2]=oidn_f16(oidn_clean(gn.z*inv,-1,1));
    } else {
      memset(dn,0,6);
    }
#endif
  }
}
static void oidn_pack_f32_row(void *ctx,unsigned y) {
  const OidnRowJob *j=ctx;
  size_t base=(size_t)y*j->w;
  const V4 *in=j->in+base;
  const Guide *gp=j->guide+base;
  float *dc=(float *)j->color+3*base;
  float *da=(float *)j->albedo+3*base;
  float *dn=(float *)j->normal+3*base;
  for (unsigned x=0;x<j->w;x++,dc+=3,da+=3,dn+=3) {
    V4 c=in[x];
    const Guide *g=gp+x;
    bool bg=g->id==Gap || g->z>=59999.f;
#if defined(__aarch64__)
    float32x4_t cv=oidn_clean4((float32x4_t){c.x,c.y,c.z,0.f},0.f,65000.f);
    dc[0]=vgetq_lane_f32(cv,0); dc[1]=vgetq_lane_f32(cv,1); dc[2]=vgetq_lane_f32(cv,2);
    if (bg) { memset(da,0,12); memset(dn,0,12); continue; }
    float32x4_t av=oidn_clean4((float32x4_t){g->tint.x,g->tint.y,g->tint.z,0.f},0.f,1.f);
    da[0]=vgetq_lane_f32(av,0); da[1]=vgetq_lane_f32(av,1); da[2]=vgetq_lane_f32(av,2);
    V gn=g->normal;
    float d2=dot(gn,gn);
    if (finite3(gn) && isfinite(d2) && d2>=1.e-8f) {
      float inv=1.f/sqrtf(d2);
      float32x4_t nv=oidn_clean4((float32x4_t){gn.x*inv,gn.y*inv,gn.z*inv,0.f},-1.f,1.f);
      dn[0]=vgetq_lane_f32(nv,0); dn[1]=vgetq_lane_f32(nv,1); dn[2]=vgetq_lane_f32(nv,2);
    } else {
      memset(dn,0,12);
    }
#else
    dc[0]=oidn_clean(c.x,0,65000); dc[1]=oidn_clean(c.y,0,65000); dc[2]=oidn_clean(c.z,0,65000);
    if (bg) { memset(da,0,12); memset(dn,0,12); continue; }
    da[0]=oidn_clean(g->tint.x,0,1); da[1]=oidn_clean(g->tint.y,0,1); da[2]=oidn_clean(g->tint.z,0,1);
    V gn=g->normal;
    float d2=dot(gn,gn);
    if (finite3(gn) && isfinite(d2) && d2>=1.e-8f) {
      float inv=1.f/sqrtf(d2);
      dn[0]=oidn_clean(gn.x*inv,-1,1); dn[1]=oidn_clean(gn.y*inv,-1,1); dn[2]=oidn_clean(gn.z*inv,-1,1);
    } else {
      memset(dn,0,12);
    }
#endif
  }
}
static void oidn_unpack_f16_row(void *ctx,unsigned y) {
  const OidnRowJob *j=ctx;
  size_t base=(size_t)y*j->w;
  const uint16_t *sc=(const uint16_t *)j->color+3*base;
  V4 *out=j->out+base;
  for (unsigned x=0;x<j->w;x++,sc+=3) {
    float alpha=out[x].w;
#if defined(__aarch64__)
    float32x4_t cv=oidn_clean4(oidn_load_f16x3(sc),0.f,65000.f);
    out[x]=(V4){vgetq_lane_f32(cv,0),vgetq_lane_f32(cv,1),vgetq_lane_f32(cv,2),alpha};
#else
    out[x]=(V4){oidn_clean(oidn_float(sc[0]),0,65000),
                oidn_clean(oidn_float(sc[1]),0,65000),
                oidn_clean(oidn_float(sc[2]),0,65000),alpha};
#endif
  }
}
static void oidn_unpack_f32_row(void *ctx,unsigned y) {
  const OidnRowJob *j=ctx;
  size_t base=(size_t)y*j->w;
  const float *sc=(const float *)j->color+3*base;
  V4 *out=j->out+base;
  for (unsigned x=0;x<j->w;x++,sc+=3) {
    float alpha=out[x].w;
#if defined(__aarch64__)
    float32x4_t cv=oidn_clean4((float32x4_t){sc[0],sc[1],sc[2],0.f},0.f,65000.f);
    out[x]=(V4){vgetq_lane_f32(cv,0),vgetq_lane_f32(cv,1),vgetq_lane_f32(cv,2),alpha};
#else
    out[x]=(V4){oidn_clean(sc[0],0,65000),oidn_clean(sc[1],0,65000),oidn_clean(sc[2],0,65000),alpha};
#endif
  }
}
static void oidn_run_rows(unsigned w,unsigned h,RowFn fn,OidnRowJob *job) {
  if ((size_t)w*h>=65536u && h>1u) bs_rows(h,fn,job);
  else for (unsigned y=0;y<h;y++) fn(job,y);
}
static bool oidn_direct_ptrs(void **c,void **a,void **n) {
  const char *stg=getenv("BLOODSHOT_OIDN_STAGING");
  if (stg && !strcmp(stg,"1")) return false;
  // CUDA defaults to staged: direct MANAGED access can nearly double execution time
  // (14.88 ms vs 7.63 ms staged at 1080p f16 high). STAGING=0 opts back into direct.
  if (g_oidn.device!=DeviceCpu && !(stg && !strcmp(stg,"0"))) return false;
  if (!g_oidn.api.getBufferData || !g_oidn.api.getBufferStorage) return false;
  OidnBuffer bs[3]={g_oidn.color,g_oidn.albedo,g_oidn.normal};
  void *ps[3]={NULL,NULL,NULL};
  for (unsigned i=0;i<3;i++) {
    int st=g_oidn.api.getBufferStorage(bs[i]);
    if (st!=StorageHost && st!=StorageManaged) return false;
    ps[i]=g_oidn.api.getBufferData(bs[i]);
    if (!ps[i]) return false;
  }
  *c=ps[0]; *a=ps[1]; *n=ps[2];
  return true;
}

bool pt_oidn_enabled(void) {
  const char *v=getenv("BLOODSHOT_DENOISE");
  return v && strcmp(v,"oidn")==0;
}
const char *pt_oidn_device_name(void) {
  pthread_mutex_lock(&g_oidnMutex);
  const char *name=g_oidn.ready ? (g_oidn.device==DeviceCuda ? "cuda" : "cpu") : "none";
  pthread_mutex_unlock(&g_oidnMutex);
  return name;
}
void pt_oidn_shutdown(void) {
  pthread_mutex_lock(&g_oidnMutex);
  oidn_release_state();
  pthread_mutex_unlock(&g_oidnMutex);
}
const char *pt_oidn_denoise(Exposure *e) {
  if (!e || !e->output || !e->guide || !e->width || !e->height ||
      (uint64_t)e->width*e->height>33554432)
    return "BLOODSHOT_DENOISE=oidn: invalid exposure or dimensions";
  pthread_mutex_lock(&g_oidnMutex);
  const char *failure=NULL;
  double begin=oidn_ms();
  if (!oidn_ready()) { failure=g_oidnError; goto done; }
  const char *f32env=getenv("BLOODSHOT_DENOISE_F32");
  bool f32=f32env && !strcmp(f32env,"1");
  AuxMode aux=oidn_aux();
  int quality=oidn_quality();
  size_t count=(size_t)e->width*e->height,bytes=count*(f32 ? 3*sizeof(float) : 3*sizeof(uint16_t));
  if (g_oidn.bound && (g_oidn.w!=e->width || g_oidn.h!=e->height ||
      g_oidn.f32!=f32 || g_oidn.aux!=aux || g_oidn.quality!=quality)) oidn_release_filters();
  if (!oidn_buffers(bytes,f32) ||
      (!g_oidn.bound && !oidn_bind(e->width,e->height,f32,aux,quality))) {
    failure=g_oidnError; goto done;
  }
  void *pc=NULL,*pa=NULL,*pn=NULL;
  bool direct=oidn_direct_ptrs(&pc,&pa,&pn);
  if (!direct) {
    if (!oidn_host(bytes)) { failure=g_oidnError; goto done; }
    pc=g_oidn.hostColor; pa=g_oidn.hostAlbedo; pn=g_oidn.hostNormal;
  }
  OidnRowJob job={.in=e->output,.guide=e->guide,.out=e->output,.color=pc,.albedo=pa,.normal=pn,.w=e->width};
  double t_pack0=oidn_ms();
  oidn_run_rows(e->width,e->height,f32 ? oidn_pack_f32_row : oidn_pack_f16_row,&job);
  double t_pack1=oidn_ms();
  if (!direct) {
    g_oidn.api.writeBuffer(g_oidn.color,0,bytes,pc);
    g_oidn.api.writeBuffer(g_oidn.albedo,0,bytes,pa);
    g_oidn.api.writeBuffer(g_oidn.normal,0,bytes,pn);
    if (!oidn_check("oidnWriteBuffer")) { failure=g_oidnError; goto done; }
  }
  double t_h2d=oidn_ms();
  if (aux==AuxPrefilter) {
    g_oidn.api.executeFilter(g_oidn.albedoFilter);
    if (!oidn_check("oidnExecuteFilter(albedo)")) { failure=g_oidnError; goto done; }
    g_oidn.api.executeFilter(g_oidn.normalFilter);
    if (!oidn_check("oidnExecuteFilter(normal)")) { failure=g_oidnError; goto done; }
  }
  g_oidn.api.executeFilter(g_oidn.filter);
  if (!oidn_check("oidnExecuteFilter")) { failure=g_oidnError; goto done; }
  double t_exec=oidn_ms();
  if (!direct) {
    g_oidn.api.readBuffer(g_oidn.color,0,bytes,pc);
    if (!oidn_check("oidnReadBuffer")) { failure=g_oidnError; goto done; }
  }
  double t_d2h=oidn_ms();
  oidn_run_rows(e->width,e->height,f32 ? oidn_unpack_f32_row : oidn_unpack_f16_row,&job);
  double t_end=oidn_ms();
  const char *info=getenv("BLOODSHOT_GPU_INFO");
  if (info && strcmp(info,"0"))
    fprintf(stderr,"oidn: device=%s version=%d %ux%u fmt=%s aux=%s quality=%s io=%s pack=%.2fms xfer=%.2fms exec=%.2fms unpack=%.2fms total=%.2fms\n",
            g_oidn.device==DeviceCuda ? "cuda" : "cpu",g_oidn.version,e->width,e->height,
            f32 ? "f32" : "f16",oidn_aux_name(aux),oidn_quality_name(quality),
            direct ? "direct" : "staged",
            t_pack1-t_pack0,(t_h2d-t_pack1)+(t_d2h-t_exec),t_exec-t_h2d,t_end-t_d2h,t_end-begin);
done:
  pthread_mutex_unlock(&g_oidnMutex);
  return failure;
}