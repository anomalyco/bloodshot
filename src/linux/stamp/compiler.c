#define _GNU_SOURCE
#include "host.h"
#include "plan.h"
#include "../../mac/err_shared.h"
#ifdef _WIN32
#include "../../win/stamp.h"
#else
#include <errno.h>
#include <signal.h>
#include <spawn.h>
#include <stdio.h>
#include <sys/wait.h>
#include <time.h>
#include <unistd.h>
extern char **environ;
#endif

static const char abi[]={
#embed "abi.hlsl.inc"
,0};
static _Thread_local char diagnostic[2048];
uint64_t bloodshot_shader_custom_last_error(uint8_t *out,uint64_t n) {
  return bs_err_copy(diagnostic,sizeof diagnostic,out,n);
}
const char *stamp_diagnostic(void) { return diagnostic; }
bool stamp_error(const char *msg) {
  bs_err_set(diagnostic,sizeof diagnostic,msg && *msg ? msg : "custom shader: compute failed");
  if (getenv("BLOODSHOT_GPU_INFO")) fprintf(stderr,"stamp: %s\n",diagnostic);
  return false;
}
static bool stamp_compile_err(const char *name,const char *detail) {
  char msg[sizeof diagnostic];
  if (name && *name)
    snprintf(msg,sizeof msg,"shader compile error: %s: %s",name,detail);
  else
    snprintf(msg,sizeof msg,"shader compile error: %s",detail);
  return stamp_error(msg);
}
static FILE *scratch_file(void) {
#ifdef _WIN32
  return bs_win_scratch();
#else
  return tmpfile();
#endif
}
#ifndef _WIN32
static bool run_glslc(const char *name,FILE *in,FILE *out,FILE *err) {
  // Keep -O0: glslc still runs HLSL legalization and dead-binding stripping,
  // while -O/-Os lets spirv-opt reuse OpAccessChain pointers defined inside
  // inlined single-case OpSwitch blocks across their merge block, which Naga
  // tries to spill into an illegal pointer-typed local variable.
  char *args[]={"glslc","-x","hlsl","-fshader-stage=compute","-fentry-point=main",
                "-O0","-o","-","-",NULL};
  posix_spawn_file_actions_t actions;
  if (posix_spawn_file_actions_init(&actions)) return stamp_error("stamp: compiler pipes");
  posix_spawnattr_t attr;
  if (posix_spawnattr_init(&attr)) {
    posix_spawn_file_actions_destroy(&actions);
    return stamp_error("stamp: compiler attributes");
  }
  pid_t child;
  int status=posix_spawnattr_setflags(&attr,POSIX_SPAWN_SETPGROUP) ||
             posix_spawnattr_setpgroup(&attr,0) ||
             posix_spawn_file_actions_adddup2(&actions,fileno(in),0) ||
             posix_spawn_file_actions_adddup2(&actions,fileno(out),1) ||
             posix_spawn_file_actions_adddup2(&actions,fileno(err),2) ||
             posix_spawnp(&child,"glslc",&actions,&attr,args,environ);
  posix_spawnattr_destroy(&attr);
  posix_spawn_file_actions_destroy(&actions);
  if (status) return stamp_error("stamp: compiler needs glslc");
  struct timespec deadline, now;
  clock_gettime(CLOCK_MONOTONIC,&deadline);
  deadline.tv_sec+=15;
  pid_t got;
  for (;;) {
    got=waitpid(child,&status,WNOHANG);
    if (got!=0) { if (got<0 && errno==EINTR) continue; break; }
    clock_gettime(CLOCK_MONOTONIC,&now);
    if (now.tv_sec>deadline.tv_sec || (now.tv_sec==deadline.tv_sec && now.tv_nsec>=deadline.tv_nsec)) {
      if (child>0 && kill(-child,SIGKILL) && errno!=ESRCH) kill(child,SIGKILL);
      do { got=waitpid(child,&status,0); } while (got<0 && errno==EINTR);
      return stamp_error("stamp: shader compiler timed out after 15s");
    }
    struct timespec pause={0,5000000};
    nanosleep(&pause,NULL);
  }
  if (got<0 || !WIFEXITED(status) || WEXITSTATUS(status)) {
    rewind(err);
    char detail[1601];
    size_t n=fread(detail,1,sizeof detail-1,err);
    detail[n]=0;
    return stamp_compile_err(name,detail);
  }
  rewind(out);
  return true;
}
#endif
static bool compile_variant(Compute *g,const BsStampVariant *v,Kernel *stages) {
  const uint32_t *h=v->header;
  uint32_t j=h[0];
  if (j>=Stages || stages[j].pipe || h[1]>1 || h[2]>255 || h[3]>1023 || (h[4]&~h[3]))
    return stamp_error("stamp: invalid compiler output");
  FILE *in=scratch_file(),*out=scratch_file(),*err=scratch_file();
  uint32_t *code=NULL;
  bool ok=in && out && err;
  if (!ok) {
    stamp_error("stamp: cannot allocate compiler scratch");
    goto done;
  }
  if (fwrite(v->hlsl,1,v->hlsl_len,in)!=v->hlsl_len || fflush(in) || fseek(in,0,SEEK_SET)) {
    ok=stamp_error("stamp: compiler input");
    goto done;
  }
#ifdef _WIN32
  ok=bs_win_glslc(v->name,in,out,err);
#else
  ok=run_glslc(v->name,in,out,err);
#endif
  if (!ok) goto done;
  if (fseek(out,0,SEEK_END)) { ok=stamp_error("stamp: incomplete SPIR-V"); goto done; }
  long sz=ftell(out);
  if (sz<=20 || sz>(4L<<20) || (sz%4)!=0 || fseek(out,0,SEEK_SET)) {
    ok=stamp_compile_err(NULL,"invalid SPIR-V size");
    goto done;
  }
  size_t n=(size_t)sz;
  code=malloc(n);
  if (!code || fread(code,1,n,out)!=n || code[0]!=0x07230203u) {
    ok=stamp_error("stamp: incomplete SPIR-V");
    goto done;
  }
  uint32_t mask=0;
  BsErr berr={0};
  if (!bs_stamp_bindings((const uint8_t *)code,n,&mask,&berr)) {
    ok=stamp_compile_err(NULL,berr.msg);
    goto done;
  }
  if (mask>=4096) { ok=stamp_error("stamp: invalid compiler output"); goto done; }
  WGPUShaderSourceSPIRV spv=WGPU_SHADER_SOURCE_SPIRV_INIT;
  spv.code=code;
  spv.codeSize=n/4;
  WGPUShaderModuleDescriptor md=WGPU_SHADER_MODULE_DESCRIPTOR_INIT;
  md.nextInChain=&spv.chain;
  stages[j]=(Kernel){bs_pipeline(g,&md,"main"),h[1],h[2],h[3],h[4],mask};
  if (!stages[j].pipe) ok=stamp_error(g->error);
done:
  free(code);
  if (in) fclose(in);
  if (out) fclose(out);
  if (err) fclose(err);
  return ok;
}
bool stamp_compile(Compute *g,Program *p) {
  Spec s=p->spec;
  BsBuf joined={0};
  const char *src=(const char *)s.src;
  size_t slen=s.ns;
  if (s.nm) {
    if (!bs_buf_add(&joined,(const char *)s.model,s.nm) ||
        !bs_buf_push(&joined,'\0') ||
        !bs_buf_add(&joined,(const char *)s.src,s.ns)) {
      bs_buf_free(&joined);
      return stamp_error("stamp: compiler input");
    }
    src=bs_buf_cstr(&joined);
    slen=joined.len;
  }
  BsStampPlan plan={0};
  BsErr err={0};
  const BsStampPlanSpec plan_spec={
      .source=src, .source_len=slen, .entry=(const char *)s.name,
      .prefix=abi, .prefix_len=sizeof abi-1,
      .mapped=s.np!=0, .look=s.k!=0, .history=s.history.count!=0,
      .detail=s.detail.count!=0, .cached=p->tape!=NULL,
  };
  bool ok=bs_stamp_plan_spec(&plan_spec,&plan,&err);
  bs_buf_free(&joined);
  if (!ok) return stamp_compile_err(NULL,err.msg);
  for (size_t i=0;i<plan.len && ok;i++)
    ok=compile_variant(g,&plan.items[i],p->kernels);
  bs_stamp_plan_free(&plan);
  if (!ok) return false;
  bool volume=p->kernels[Density].pipe && p->kernels[Lighting].pipe;
  for (int i=0;i<Stages;i++)
    if (p->kernels[i].mask>=512 && (!volume || i<View))
      return stamp_error("stamp: unexpected volume binding");
  return p->kernels[View].pipe || stamp_error("stamp: missing view");
}
