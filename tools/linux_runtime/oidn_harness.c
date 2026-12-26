// Standalone OIDN correctness matrix and allocation-stable benchmark.
#define _POSIX_C_SOURCE 200809L
#include "src/linux/trace/oidn.h"
#include <stdio.h>
#include <stdlib.h>
#include <time.h>

typedef struct {
  Exposure exposure;
  V4 *raw,*clean,*saved;
  Guide *guide;
  unsigned w,h;
} TestImage;

static double now_ms(void) {
  struct timespec ts;
  clock_gettime(CLOCK_MONOTONIC,&ts);
  return (double)ts.tv_sec*1000.+(double)ts.tv_nsec*1.e-6;
}
static float hash_noise(unsigned p,unsigned channel) {
  uint32_t x=p*0x9e3779b1u+channel*0x85ebca6bu+0x27d4eb2fu;
  x^=x>>16; x*=0x7feb352du; x^=x>>15; x*=0x846ca68bu; x^=x>>16;
  return (float)(x&0xffffffu)/(float)0x7fffffu-1.f;
}
static bool scene_init(TestImage *s,unsigned w,unsigned h,bool reference) {
  memset(s,0,sizeof *s);
  size_t n=(size_t)w*h;
  s->raw=malloc(n*sizeof *s->raw);
  s->guide=malloc(n*sizeof *s->guide);
  s->saved=malloc(n*sizeof *s->saved);
  if (reference) s->clean=malloc(n*sizeof *s->clean);
  if (!s->raw || !s->guide || !s->saved || (reference && !s->clean)) return false;
  s->w=w; s->h=h;
  s->exposure.width=w; s->exposure.height=h;
  s->exposure.output=s->raw; s->exposure.guide=s->guide;
  for (size_t p=0;p<n;p++) {
    unsigned x=(unsigned)(p%w),y=(unsigned)(p/w);
    float fx=(float)x/(float)w,fy=(float)y/(float)h;
    float step=x>=w/2 ? 1.f : 0.f;
    V clean={.12f+1.1f*fx+.35f*fy+.55f*step,
             .10f+.55f*fx+.85f*fy+.25f*step,
             .08f+.35f*fx+1.25f*fy+.75f*step};
    V noisy=clean;
    for (unsigned k=0;k<3;k++) noisy[k]=hi(.001f,clean[k]+hash_noise((unsigned)p,k)*(.18f+.28f*clean[k]));
    Guide g={0};
    g.id=7; g.z=4.f; g.rough=.65f;
    g.tint=(V){.35f+.4f*step,.48f+.15f*fx,.62f-.2f*step};
    float nx=.35f*(fx-.5f),ny=.35f*(fy-.5f);
    g.normal=(V){nx,ny,sqrtf(hi(.01f,1.f-nx*nx-ny*ny))};
    if (x>=w-5) {
      g.id=Gap; g.z=60000.f; g.tint=(V){1,1,1}; g.normal=(V){NAN,NAN,NAN};
      clean=(V){.025f,.03f,.04f}; noisy=clean;
    }
    if (p==7 && n>16) noisy=(V){NAN,INFINITY,-4.f};
    if (p==19 && n>32) noisy=(V){1.e9f,1.e9f,1.e9f};
    float alpha=1.f+(float)p*.0001f;
    s->raw[p]=(V4){noisy.x,noisy.y,noisy.z,alpha};
    s->guide[p]=g;
    if (reference) s->clean[p]=(V4){clean.x,clean.y,clean.z,alpha};
  }
  return true;
}
static void scene_drop(TestImage *s) {
  free(s->raw); free(s->clean); free(s->saved); free(s->guide);
  memset(s,0,sizeof *s);
}
static void scene_reset(TestImage *s) {
  memcpy(s->raw,s->saved,(size_t)s->w*s->h*sizeof *s->raw);
}
static void scene_seed(TestImage *s) {
  memcpy(s->saved,s->raw,(size_t)s->w*s->h*sizeof *s->raw);
}
static double rmse(const TestImage *s) {
  size_t n=(size_t)s->w*s->h,count=0;
  double sum=0;
  for (size_t p=0;p<n;p++) {
    if (p==7 || p==19 || s->guide[p].id==Gap) continue;
    for (unsigned k=0;k<3;k++) {
      double d=(double)s->raw[p][k]-s->clean[p][k];
      sum+=d*d; count++;
    }
  }
  return sqrt(sum/(double)count);
}
static bool validate(const TestImage *s,const char *label) {
  size_t n=(size_t)s->w*s->h;
  for (size_t p=0;p<n;p++) {
    for (unsigned k=0;k<3;k++) {
      float v=s->raw[p][k];
      if (!isfinite(v) || v<0 || v>65000) {
        fprintf(stderr,"OIDN_HARNESS_FAIL: %s pixel %zu channel %u = %g\n",label,p,k,v);
        return false;
      }
    }
    uint32_t a,b;
    float actual=s->raw[p].w,expected=s->saved[p].w;
    memcpy(&a,&actual,4); memcpy(&b,&expected,4);
    if (a!=b) {
      fprintf(stderr,"OIDN_HARNESS_FAIL: %s changed alpha at pixel %zu (%08x != %08x)\n",label,p,a,b);
      return false;
    }
  }
  return true;
}
static bool denoise(TestImage *s,const char *label) {
  scene_reset(s);
  const char *error=pt_oidn_denoise(&s->exposure);
  if (error) {
    fprintf(stderr,"OIDN_HARNESS_FAIL: %s: %s\n",label,error);
    return false;
  }
  return validate(s,label);
}
static bool run_case(TestImage *s,const char *aux,const char *quality,bool f32,bool measure) {
  char label[160];
  snprintf(label,sizeof label,"%ux%u aux=%s quality=%s fmt=%s",s->w,s->h,aux,quality,f32 ? "f32" : "f16");
  setenv("BLOODSHOT_DENOISE_AUX",aux,1);
  setenv("BLOODSHOT_DENOISE_QUALITY",quality,1);
  setenv("BLOODSHOT_DENOISE_F32",f32 ? "1" : "0",1);
  scene_seed(s);
  double raw=measure ? rmse(s) : 0;
  if (!denoise(s,label)) return false;
  if (measure) {
    double filtered=rmse(s);
    printf("oidn_case: %s raw_rmse=%.6f denoised_rmse=%.6f ratio=%.4f\n",label,raw,filtered,filtered/raw);
    if (!(filtered<.65*raw)) {
      fprintf(stderr,"OIDN_HARNESS_FAIL: denoised RMSE did not drop below 0.65 * raw\n");
      return false;
    }
  }
  return true;
}
static int unit_tests(void) {
  const char *configured=getenv("BLOODSHOT_OIDN_LIB");
  char *library=configured && *configured ? strdup(configured) : NULL;
  unsetenv("BLOODSHOT_DENOISE");
  if (pt_oidn_enabled()) return 1;
  setenv("BLOODSHOT_DENOISE","atrous",1);
  if (pt_oidn_enabled()) return 1;
  setenv("BLOODSHOT_DENOISE","bogus",1);
  if (pt_oidn_enabled()) return 1;
  setenv("BLOODSHOT_DENOISE","oidn",1);
  setenv("BLOODSHOT_OIDN_LIB","/nonexistent/liboidn.so",1);
  TestImage missing;
  if (!scene_init(&missing,16,16,false)) return 1;
  scene_seed(&missing);
  const char *error=pt_oidn_denoise(&missing.exposure);
  bool ok=error && strstr(error,"BLOODSHOT_OIDN_LIB") && strstr(error,"/nonexistent");
  scene_drop(&missing);
  if (!ok) {
    fprintf(stderr,"OIDN_HARNESS_FAIL: missing-library error was '%s'\n",error ? error : "NULL");
    return 1;
  }
  if (!library) {
    fprintf(stderr,"OIDN_HARNESS_FAIL: set BLOODSHOT_OIDN_LIB to an OIDN 2.x shared library\n");
    return 2;
  }
  setenv("BLOODSHOT_OIDN_LIB",library,1);
  free(library);

  TestImage small;
  if (!scene_init(&small,64,48,false)) return 1;
  ok=run_case(&small,"clean","high",false,false);
  scene_drop(&small);
  if (!ok) return 1;

  TestImage s;
  if (!scene_init(&s,128,96,true)) return 1;
  if (!run_case(&s,"clean","high",false,true)) { scene_drop(&s); return 1; }
  V4 *first=malloc((size_t)s.w*s.h*sizeof *first);
  if (!first) { scene_drop(&s); return 1; }
  memcpy(first,s.raw,(size_t)s.w*s.h*sizeof *first);
  if (!denoise(&s,"cached reuse")) { free(first); scene_drop(&s); return 1; }
  double drift=0;
  for (size_t p=0;p<(size_t)s.w*s.h;p++)
    for (unsigned k=0;k<3;k++) drift=hi(drift,fabsf(s.raw[p][k]-first[p][k]));
  free(first);
  scene_drop(&s);
  if (drift>1.e-3) {
    fprintf(stderr,"OIDN_HARNESS_FAIL: cached reuse max_diff=%g\n",drift);
    return 1;
  }

  TestImage shrink;
  if (!scene_init(&shrink,80,60,false)) return 1;
  ok=run_case(&shrink,"clean","high",false,false);
  scene_drop(&shrink);
  if (!ok) return 1;

  const char *aux[]={"clean","prefilter","noisy"};
  const char *quality[]={"fast","balanced","high"};
  for (unsigned f=0;f<2;f++) {
    for (unsigned a=0;a<3;a++) {
      for (unsigned q=0;q<3;q++) {
        TestImage test;
        if (!scene_init(&test,128,96,false)) return 1;
        ok=run_case(&test,aux[a],quality[q],f!=0,false);
        scene_drop(&test);
        if (!ok) return 1;
      }
    }
  }
  pt_oidn_shutdown();
  puts("OIDN_HARNESS_PASS");
  return 0;
}
static int compare_double(const void *a,const void *b) {
  double x=*(const double *)a,y=*(const double *)b;
  return (x>y)-(x<y);
}
static bool parse_size(const char *s,unsigned *w,unsigned *h) {
  char tail;
  return sscanf(s,"%ux%u%c",w,h,&tail)==2 && *w && *h && (uint64_t)*w**h<=33554432;
}
static unsigned parse_count(const char *s,bool warmup) {
  char *end=NULL;
  unsigned long n=strtoul(s,&end,10);
  if (!end || *end || n>(warmup ? 1000u : 10000u) || (!warmup && !n)) return 0;
  return (unsigned)n;
}
static int bench(int argc,char **argv) {
  unsigned w=1920,h=1080,iters=10,warmup=2;
  bool json=false;
  for (int i=2;i<argc;i++) {
    if (!strcmp(argv[i],"--json")) json=true;
    else if (!strcmp(argv[i],"--size") && i+1<argc) {
      if (!parse_size(argv[++i],&w,&h)) return 2;
    } else if (!strcmp(argv[i],"--iters") && i+1<argc) {
      iters=parse_count(argv[++i],false); if (!iters) return 2;
    } else if (!strcmp(argv[i],"--warmup") && i+1<argc) {
      if (i+1>=argc) return 2;
      warmup=parse_count(argv[++i],true);
      if (!warmup && strcmp(argv[i],"0")) return 2;
    } else return 2;
  }
  setenv("BLOODSHOT_DENOISE","oidn",1);
  TestImage s;
  if (!scene_init(&s,w,h,false)) return 1;
  scene_seed(&s);
  for (unsigned i=0;i<warmup;i++) if (!denoise(&s,"benchmark warmup")) { scene_drop(&s); return 1; }
  double *samples=malloc(iters*sizeof *samples);
  if (!samples) { scene_drop(&s); return 1; }
  for (unsigned i=0;i<iters;i++) {
    scene_reset(&s);
    double begin=now_ms();
    const char *error=pt_oidn_denoise(&s.exposure);
    samples[i]=now_ms()-begin;
    if (error) {
      fprintf(stderr,"OIDN_HARNESS_FAIL: benchmark: %s\n",error);
      free(samples); scene_drop(&s); return 1;
    }
  }
  qsort(samples,iters,sizeof *samples,compare_double);
  double p50=samples[(size_t)(iters-1)*50/100],p90=samples[(size_t)(iters-1)*90/100];
  bool f32=getenv("BLOODSHOT_DENOISE_F32") && !strcmp(getenv("BLOODSHOT_DENOISE_F32"),"1");
  const char *aux=getenv("BLOODSHOT_DENOISE_AUX");
  const char *quality=getenv("BLOODSHOT_DENOISE_QUALITY");
  aux=aux && *aux ? aux : "clean"; quality=quality && *quality ? quality : "high";
  size_t host=(size_t)w*h*3*(f32 ? sizeof(float) : sizeof(uint16_t))*3;
  if (json)
    printf("{\"device\":\"%s\",\"fmt\":\"%s\",\"aux\":\"%s\",\"quality\":\"%s\",\"w\":%u,\"h\":%u,\"host_bytes_3buf\":%zu,\"p50_ms\":%.6f,\"p90_ms\":%.6f,\"min_ms\":%.6f,\"max_ms\":%.6f,\"fps\":%.6f}\n",
           pt_oidn_device_name(),f32 ? "f32" : "f16",aux,quality,w,h,host,p50,p90,samples[0],samples[iters-1],1000./p50);
  else {
    printf("device=%s fmt=%s aux=%s quality=%s w=%u h=%u host_bytes_3buf=%zu\n",
           pt_oidn_device_name(),f32 ? "f32" : "f16",aux,quality,w,h,host);
    printf("p50_ms=%.6f p90_ms=%.6f min_ms=%.6f max_ms=%.6f fps=%.6f\n",
           p50,p90,samples[0],samples[iters-1],1000./p50);
  }
  free(samples); scene_drop(&s); pt_oidn_shutdown();
  return 0;
}
int main(int argc,char **argv) {
  return argc>1 && !strcmp(argv[1],"--bench") ? bench(argc,argv) : unit_tests();
}