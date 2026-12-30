// Stage owned, validated packets before Blood releases its slices. Reuse is
// always by bytes, including the sampled suffix (never by address or tick).
#include "fire.h"
#include "maps.h"
#include <stdarg.h>
#include <stdio.h>

static bool integer(float x,float a,float b) {
  return x>=a && x<=b && x==floorf(x);
}
static bool hdri_source_valid(float x) {
  return integer(x,-2,2048) || (x>=1.5f && x<=2048.5f && x-floorf(x)==.5f);
}
static bool all_finite(const float *p,size_t n) {
  for (size_t j=0;j<n;j++)
    if (!isfinite(p[j])) return false;
  return true;
}
static bool paint_valid(const float *paint,uint32_t n) {
  for (uint32_t j=0;j<n;j++) {
    const float *p=paint+8ull*j;
    if (!(p[0]>=0.f && p[0]<=1.f && p[1]>=0.f && p[1]<=1.f && p[2]>=0.f && p[2]<=1.f)) return false;
    if (!(p[6]>=-1.f && p[6]<=1.f && bs_paint_word7_valid(p[7]))) return false;
  }
  return true;
}
#ifndef _WIN32
static _Thread_local uint64_t bvh_built, bvh_reused;
static inline void bvh_stat_add(uint64_t b, uint64_t r) { bvh_built += b; bvh_reused += r; }
uint64_t bloodshot_trace_bvh_stats(uint64_t *out, uint64_t len) {
  if (!out || len < 2) return 0;
  out[0] = bvh_built;
  out[1] = bvh_reused;
  return 1;
}
#else
static inline void bvh_stat_add(uint64_t b, uint64_t r) { (void)b; (void)r; }
#endif
static void clear(Bank *b) {
  if (b->meshes)
    for (size_t j=0;j<b->ns/4;j++)
      pt_free_tree(&b->meshes[j].tree);
  free(b->vertices);
  free(b->spans);
  free(b->indices);
  free(b->meshes);
}
static inline uint64_t mix64(uint64_t x) {
  x ^= x >> 30;
  x *= 0xbf58476d1ce4e5b9ull;
  x ^= x >> 27;
  x *= 0x94d049bb133111ebull;
  return x ^ (x >> 31);
}
static inline uint32_t load_u32(const void *p) {
  uint32_t u;
  memcpy(&u, p, sizeof u);
  return u;
}
// Cheap O(1) bucket key for reordered meshes. Every candidate is still
// verified byte-for-byte in mesh_bytes_equal before its BVH is reused.
static uint64_t mesh_sig(uint32_t count, uint32_t length, const float *v, const uint32_t *ix) {
  uint64_t vw = 8ull * bank_vertices(count);
  uint64_t h = mix64(((uint64_t)count << 32) | length);
  if (vw) {
    uint64_t p[4] = {0, vw / 3, (2 * vw) / 3, vw - 1};
    for (unsigned k = 0; k < 4; k++) h = mix64(h ^ load_u32(v + p[k]));
  }
  if (length) {
    uint32_t q[3] = {0, length / 2, length - 1};
    for (unsigned k = 0; k < 3; k++) h = mix64(h ^ ix[q[k]]);
  }
  return h;
}
static bool mesh_bytes_equal(const Bank *old, uint32_t o, const float *nv_buf,
                             const uint32_t *ni_buf, Span sp) {
  const uint32_t *os = old->spans + 4ull * o;
  if ((os[1] & GroomBit) || os[1] != sp.count || os[3] != sp.length) return false;
  if (!old->meshes[o].tree.used || !old->meshes[o].tree.nodes) return false;
  uint64_t vbytes = 32ull * bank_vertices(sp.count);
  uint64_t ibytes = 4ull * sp.length;
  return !memcmp(old->indices + os[2], ni_buf + sp.index, (size_t)ibytes) &&
         !memcmp(old->vertices + 8ull * os[0], nv_buf + 8ull * sp.start, (size_t)vbytes);
}
// Match each range-checked non-groom mesh in `next` to at most one byte-identical
// non-groom mesh in `old`, storing its index in `donor[m]` (or UINT32_MAX).
// Mesh.tree (including Packed) and Mesh.flat are strictly mesh-local, so shifted
// bank offsets reuse them verbatim; `old` stays untouched until commit.
static bool match_reusable_meshes(const Bank *old, const Bank *next, uint32_t *donor) {
  uint32_t old_n = old->ns / 4, new_n = next->ns / 4;
  for (uint32_t m = 0; m < new_n; m++) donor[m] = UINT32_MAX;
  uint8_t *claimed = calloc(old_n, 1);
  if (!claimed) return false;
  uint32_t unclaimed = 0;
  for (uint32_t o = 0; o < old_n; o++) {
    if (!(old->spans[4ull * o + 1] & GroomBit) &&
        old->meshes[o].tree.used && old->meshes[o].tree.nodes)
      unclaimed++;
    else
      claimed[o] = 1;
  }
  uint32_t misses = 0;
  // Pass 1: same-slot fast path for topology changes anywhere in the bank.
  for (uint32_t m = 0; m < new_n; m++) {
    const uint32_t *ms = next->spans + 4ull * m;
    if (ms[1] & GroomBit) continue;
    Span sp = {ms[0], ms[1], ms[2], ms[3]};
    if (m < old_n && !claimed[m] &&
        mesh_bytes_equal(old, m, next->vertices, next->indices, sp)) {
      donor[m] = m;
      claimed[m] = 1;
      unclaimed--;
    } else {
      misses++;
    }
  }
  // Pass 2: sample-hashed lookup for inserted, removed, or reordered meshes.
  if (misses && unclaimed) {
    size_t cap = 16;
    while (cap < (size_t)unclaimed * 2 && cap < (1u << 24)) cap <<= 1;
    uint32_t *head = malloc(cap * sizeof(uint32_t));
    uint32_t *link = malloc((size_t)old_n * sizeof(uint32_t));
    if (!head || !link) { free(head); free(link); free(claimed); return false; }
    memset(head, 0xff, cap * sizeof(uint32_t));
    size_t mask = cap - 1;
    for (uint32_t o = 0; o < old_n; o++) {
      if (claimed[o]) continue;
      const uint32_t *os = old->spans + 4ull * o;
      size_t slot = (size_t)mesh_sig(os[1], os[3], old->vertices + 8ull * os[0],
                                     old->indices + os[2]) & mask;
      link[o] = head[slot];
      head[slot] = o;
    }
    enum { MaxProbes = 32 };
    for (uint32_t m = 0; m < new_n && unclaimed; m++) {
      if (donor[m] != UINT32_MAX) continue;
      const uint32_t *ms = next->spans + 4ull * m;
      if (ms[1] & GroomBit) continue;
      Span sp = {ms[0], ms[1], ms[2], ms[3]};
      size_t slot = (size_t)mesh_sig(sp.count, sp.length, next->vertices + 8ull * sp.start,
                                     next->indices + sp.index) & mask;
      uint32_t *prev = &head[slot];
      unsigned probes = 0;
      while (*prev != UINT32_MAX && probes < MaxProbes) {
        uint32_t o = *prev;
        if (mesh_bytes_equal(old, o, next->vertices, next->indices, sp)) {
          donor[m] = o;
          *prev = link[o];
          unclaimed--;
          break;
        }
        prev = &link[o];
        probes++;
      }
    }
    free(head);
    free(link);
  }
  free(claimed);
  return true;
}
#include "dyn_patch.h"
static const char *geometry(Bank *b,Input in,const Patch *pose) {
  if (!in.v || !in.i || !in.s || !in.nv || !in.ni || !in.ns || in.nv%8 || in.ns%4 ||
      in.nv>UINT32_MAX || in.ni>UINT32_MAX || in.ns>UINT32_MAX)
    return "Scene3D needs interleaved vertices, local indices and mesh ranges";
  uint32_t nv=in.nv, ni=in.ni, ns=in.ns, last=ns/4-1;
  const uint32_t *s=in.s;
  uint64_t cut=8ull*s[ns-4];
  if (cut>=nv) return "invalid Scene3D final mesh";
  bool multi=pose && pose->mesh==PatchMultiTag;
  PatchRec recs[BS_DYN_MESH_MAX_PER_FRAME];
  uint32_t nrec=0;
  const float *tail=NULL;
  if (multi) {
    if (8ull*bank_vertices(s[ns-3])>nv-cut) return "invalid Scene3D final mesh";
    const char *perr=parse_multi_patch(pose,s,ns,nv,recs,&nrec);
    if (perr) return perr;
    bool contiguous=false;
    if ((perr=multi_patch_layout(s,ns,nv,recs,nrec,&contiguous))) return perr;
    bool same_layout=b->meshes && b->nv==nv && b->ni==ni && b->ns==ns &&
                     !memcmp(b->spans,s,4ull*ns) && !memcmp(b->indices,in.i,4ull*ni);
    if (same_layout && contiguous) {
      bool handled=false;
      perr=update_multi_in_place(b,in,recs,nrec,&handled);
      if (perr || handled) return perr;
    }
  } else {
    tail=pose ? pose->data : in.v+cut;
    bool disjoint=8ull*bank_vertices(s[ns-3])==nv-cut;
    if (pose) {
      if ((s[ns-3]&(MotionBit|PaintBit|GroomBit)) || !tail || last!=pose->mesh ||
          pose->n!=nv-cut || !disjoint)
        return "sampled pose must replace the entire final mesh";
      if (pose->n>8ull*BS_DYN_MESH_MAX_VERTS || s[ns-1]>BS_DYN_MESH_MAX_INDICES)
        return "sampled pose exceeds vertex or triangle limit";
    }
    bool same=b->nv==nv && b->ni==ni && b->ns==ns && !memcmp(b->spans,s,4ull*ns) &&
              !memcmp(b->indices,in.i,4ull*ni) && !memcmp(b->vertices,in.v,4*cut);
    if (disjoint) for (size_t k=0;k<ns-4;k+=4) {
      uint64_t count=bank_vertices(s[k+1]);
      if (s[k]+count>cut/8) disjoint=false;
    }
    if (pose && !disjoint) return "overlapping Scene3D sampled mesh";
    if (same && !memcmp(b->vertices+cut,tail,4*(nv-cut))) return NULL;
    if ((!same && !all_finite(in.v,cut)) || !all_finite(tail,nv-cut)) return "non-finite Scene3D vertex";
    if (same && disjoint && !(s[ns-3]&GroomBit)) {
      if ((s[ns-3]&PaintBit) && !paint_valid(tail+8*pose_vertices(s[ns-3]),s[ns-3]&CountMask))
        return "Scene3D paint outside [0,1]";
      Mesh m={.span=b->meshes[last].span};
      if (!pt_mesh(&m,tail,in.i)) return "cannot rebuild Scene3D pose";
      pt_free_tree(&b->meshes[last].tree);
      b->meshes[last]=m;
      memcpy(b->vertices+cut,tail,4*(nv-cut));
      b->version++;
      bvh_stat_add(1, 0);
      return NULL;
    }
  }
  Bank next={.nv=nv,.packed_nv=nv,.ni=ni,.ns=ns,.version=b->version+1,.prefix=b->version+1};
  next.vertices=malloc(nv*4ull);
  next.indices=malloc(ni*4ull);
  next.spans=malloc(ns*4ull);
  next.meshes=calloc(ns/4,sizeof(Mesh));
  if (!next.vertices || !next.indices || !next.spans || !next.meshes) goto oom;
  if (multi) {
    memcpy(next.vertices,in.v,nv*4ull);
    for (uint32_t r=0;r<nrec;r++)
      memcpy(next.vertices+8ull*s[4ull*recs[r].mesh],recs[r].data,4ull*recs[r].words);
    if (!all_finite(next.vertices,nv)) { clear(&next); return "non-finite Scene3D vertex"; }
  } else {
    memcpy(next.vertices,in.v,4*cut);
    memcpy(next.vertices+cut,tail,4*(nv-cut));
  }
  memcpy(next.indices,in.i,ni*4ull);
  memcpy(next.spans,in.s,ns*4ull);
  for (size_t k=0;k<ns;k+=4) {
    uint32_t n=s[k+1]&CountMask;
    bool pair=(s[k+1]&MotionBit)!=0;
    next.deform|=pair;
    if (s[k+1]&GroomBit) {
      if (pair || (s[k+1]&PaintBit) || s[k]+(uint64_t)n>nv/8 || s[k+2]+(uint64_t)s[k+3]>ni ||
          !pt_groom_valid(next.vertices+8ull*s[k],n,s[k+3])) {
        clear(&next); return "invalid Scene3D hair guide tape";
      }
      next.grooms=true;
      continue;
    }
    if (!n || s[k]+bank_vertices(s[k+1])>nv/8 || !s[k+3] || s[k+3]%3 ||
        s[k+2]+(uint64_t)s[k+3]>ni) {
      clear(&next); return "invalid Scene3D triangle range";
    }
    next.meshes[k/4].span=(Span){s[k],s[k+1],s[k+2],s[k+3]};
  }
  uint32_t new_n=ns/4;
  uint32_t *donor=NULL;
  if (b->meshes && b->ns) {
    donor=malloc((size_t)new_n*sizeof(uint32_t));
    if (!donor || !match_reusable_meshes(b,&next,donor)) { free(donor); goto oom; }
  }
  uint64_t built_now=0,reused_now=0;
  for (uint32_t m=0;m<new_n;m++) {
    const uint32_t *ms=s+4ull*m;
    if (ms[1]&GroomBit) continue;
    if (donor && donor[m]!=UINT32_MAX) { reused_now++; continue; }
    uint32_t n=ms[1]&CountMask;
    for (size_t j=ms[2];j<ms[2]+(size_t)ms[3];j++) if (in.i[j]>=n) {
      free(donor); clear(&next); return "Scene3D index outside mesh";
    }
    if ((ms[1]&PaintBit) && !paint_valid(next.vertices+8ull*(ms[0]+pose_vertices(ms[1])),n)) {
      free(donor); clear(&next); return "Scene3D paint outside [0,1]";
    }
    if (!pt_mesh(next.meshes+m,next.vertices+8ull*ms[0],in.i)) {
      free(donor); goto oom;
    }
    built_now++;
  }
  if (donor) {
    for (uint32_t m=0;m<new_n;m++) {
      uint32_t o=donor[m];
      if (o==UINT32_MAX) continue;
      next.meshes[m].tree=b->meshes[o].tree;
      next.meshes[m].flat=b->meshes[o].flat;
      b->meshes[o].tree=(Tree){0};
    }
    free(donor);
  }
  bvh_stat_add(built_now, reused_now);
  clear(b);
  *b=next;
  return NULL;
oom:
  clear(&next); return "Scene3D mesh allocation failed";
}

static bool lens_valid(const float *c) {
  V a=load3(c+BS_CAM_TARGET_X)-load3(c), b=load3(c+BS_CAM_CLOSE_TARGET_X)-load3(c+BS_CAM_CLOSE_EYE_X);
  V d=b-a;
  float t=c[BS_CAM_CLOSE_TAN_HALF_FOV]>0 ? sat(-dot(a,d)/hi(dot(d,d),1.e-32f)) : 0;
  V axis=a+t*d;
  return dot(axis,axis)>1.e-20f && c[BS_CAM_TAN_HALF_FOV]>0 && c[BS_CAM_FOCUS]>0 && c[BS_CAM_LENS_RADIUS]>=0 &&
         c[BS_CAM_CLOSE_TAN_HALF_FOV]>=0 && c[BS_CAM_CLOSE_FOCUS]>0 && c[BS_CAM_CLOSE_LENS_RADIUS]>=0 &&
         (c[BS_CAM_BLADES]==0 || integer(c[BS_CAM_BLADES],3,64));
}
const char *pt_camera(const float *p) {
  if (!lens_valid(p) || !integer(p[BS_CAM_SPP],1,1024) || !integer(p[BS_CAM_BOUNCES],1,32) || !integer(p[BS_CAM_DENOISE_PASSES],0,6) ||
      p[BS_CAM_EXPOSURE]<0 || p[BS_CAM_FIREFLY_LIMIT]<0 || !integer(p[BS_CAM_IN_EDGE_SPP],0,1024) ||
      !integer(p[BS_CAM_OPAQUE_SPP],0,1024) || !integer(p[BS_CAM_MIN_SPP],1,1024) ||
      p[BS_CAM_PHI_N]<=0 || p[BS_CAM_PHI_Z]<=0 || p[BS_CAM_ADAPTIVE_ERROR]<0 ||
      p[BS_CAM_IN_FILTER_GLOSSY]<0 || p[BS_CAM_IN_FILTER_GLOSSY]>10 || p[BS_CAM_DOME_POWER]<=0 ||
      p[BS_CAM_AIR_SIGMA_S]<0 || p[BS_CAM_AIR_SIGMA_A]<0 || fabsf(p[BS_CAM_AIR_G])>=1 ||
      p[BS_CAM_AIR_DISTANCE]<=0 || !integer(p[BS_CAM_AIR_STEPS],1,256) ||
      p[BS_CAM_AIR_VARIATION]<0 || p[BS_CAM_AIR_VARIATION]>1 || p[BS_CAM_AIR_FREQUENCY]<=0 ||
      !hdri_source_valid(p[BS_CAM_HDRI_SOURCE]) || p[BS_CAM_HDRI_STRENGTH]<0 || p[BS_CAM_HDRI_PROB]<=0 || p[BS_CAM_HDRI_PROB]>=1 ||
      !integer(p[BS_CAM_DI_CANDIDATES],0,64) || !integer(p[BS_CAM_DI_NEIGHBOURS],0,8) || !integer(p[BS_CAM_PHOTONS],0,1<<23))
    return "invalid Scene3D camera or trace settings";
  if (!integer(p[BS_CAM_SAMPLE_TICK],0,16777215) || !integer(p[BS_CAM_EDGE_BUDGET],0,1024) ||
      !integer(p[BS_CAM_HISTORY_COUNT],0,PriorLimit+1) ||
      (p[BS_CAM_HISTORY_COUNT] && (!integer(p[BS_CAM_DENOISE_PASSES],1,6) || p[BS_CAM_TEMPORAL_GAMMA]<=0 || p[BS_CAM_TEMPORAL_GAMMA]>8)) ||
      p[BS_CAM_HISTORY_EXTRA]>p[BS_CAM_SAMPLE_TICK] ||
      (p[BS_CAM_HISTORY_EXTRA] && p[BS_CAM_HISTORY_EXTRA]>=p[BS_CAM_HISTORY_COUNT]))
    return "invalid Scene3D temporal settings";
  if (!integer(p[BS_CAM_AIR_BOX_ENABLED],0,1)) return "invalid Scene3D air selection";
  if (p[BS_CAM_AIR_BOX_ENABLED] && (p[BS_CAM_AIR_BOX_HX]<=0 || p[BS_CAM_AIR_BOX_HY]<=0 || p[BS_CAM_AIR_BOX_HZ]<=0 ||
      p[BS_CAM_AIR_BOX_FEATHER]<0 || p[BS_CAM_AIR_BOX_FEATHER]>1))
    return "invalid Scene3D air box";
  if (!integer(p[BS_CAM_PROBE_ITERS],0,4) || (p[BS_CAM_PROBE_ITERS] && (p[BS_CAM_PROBE_SPACING]<=0 ||
      !integer(p[BS_CAM_PROBE_W],2,64) || !integer(p[BS_CAM_PROBE_H],2,64) ||
      !integer(p[BS_CAM_PROBE_D],2,64)))) return "invalid Scene3D probe lattice";
  return NULL;
}
#include "scene_validate.h"

const char *pt_prepare(Scene *s,Input in,const Patch *pose,unsigned control) {
  pt_mat_ext_reset(s);
  pt_spheres_reset(s);
  pt_mediums_reset(s);
  pt_reveal_reset(s);
  const float *p=in.p;
  if (!p || in.np<CameraWords+DrawWords || in.np>UINT32_MAX || !integer(p[BS_CAM_HISTORY_EXTRA],0,PriorLimit) ||
      !all_finite(p,in.np)) return "invalid or non-finite Scene3D exposure packet";
  if (control && ((control&~(White|Wide|Generic)) || p[BS_CAM_HISTORY_COUNT])) return "controls need a spatial Scene3D packet";
  unsigned records=1+(unsigned)p[BS_CAM_HISTORY_EXTRA];
  unsigned stride=in.np/records;
  if (in.np%records || stride<CameraWords+DrawWords || (stride-CameraWords)%DrawWords)
    return "inconsistent Scene3D exposure sizes";
  bool multi_pose=pose && pose->mesh==PatchMultiTag;
  if (pose && (pose->mesh==PatchWindowTag || p[BS_CAM_HISTORY_COUNT] || p[BS_CAM_HISTORY_EXTRA] ||
               (!multi_pose && p[BS_CAM_CLOSE_TAN_HALF_FOV])))
    return "sampled mesh needs a single spatial pose";
  const char *err=geometry(&s->bank,in,pose);
  if (err) return err;
  if (in.nm>UINT32_MAX || (in.nm && !in.maps)) return "invalid Scene3D image bank";
  if ((err=pt_maps(&s->maps,in.maps,in.nm))) return err;
  for (unsigned age=0;age<records;age++) {
    const float *c=p+age*stride;
    if ((err=pt_camera(c))) return err;
    if (age && (c[BS_CAM_SAMPLE_TICK]!=p[BS_CAM_SAMPLE_TICK]-age || c[BS_CAM_HISTORY_COUNT]<=0 || c[BS_CAM_HISTORY_EXTRA]))
      return "expected consecutive raw Scene3D history";
    if (s->bank.deform && (c[BS_CAM_HISTORY_COUNT] || c[BS_CAM_DI_CANDIDATES]))
      return "shutter meshes require spatial paths without guide reuse";
    bool plume=false,contact=false,fog=false,burst=false;
    unsigned jets=0;
    for (unsigned k=CameraWords;k<stride;k+=DrawWords) {
      const float *q=c+k;
      if (!integer(q[BS_DRAW_MESH_SLOT],0,s->bank.ns/4-1)) return "invalid Scene3D mesh id";
      if (q[BS_DRAW_KIND_SLOT]!=BS_DRAW_FOG && (s->bank.spans[4*(unsigned)q[BS_DRAW_MESH_SLOT]+1]&GroomBit)) {
        if (q[BS_DRAW_KIND_SLOT]!=BS_DRAW_INSTANCE || q[BS_DRAW_FIRE_SLOT]) return "Scene3D groom requires a non-burning surface";
        if (c[BS_CAM_HISTORY_COUNT] || c[BS_CAM_DI_CANDIDATES] || p[BS_CAM_HISTORY_EXTRA])
          return "grooms require spatial paths without guide reuse";
      }
      if (pose && !multi_pose && q[BS_DRAW_MOTION_SLOT]) return "cannot combine sampled and moving poses";
      Material m;
      memcpy(&m,q,sizeof m);
      Material mv=m;
      if (m.finish.w==BS_DRAW_FOG) mv.media=mv.scatter=mv.fuzz=mv.surface=(V4){0};
      char why[256];
      if (!pt_material_validate(&mv, why, sizeof why)) {
        static _Thread_local char msg[384];
        unsigned obj = (k - CameraWords) / DrawWords;
        snprintf(msg, sizeof msg, "invalid Scene3D material, image or beam (object %u: %s)", obj, why);
        return msg;
      }
      if ((err=pt_bind(s->maps,&mv,age==0))) return err;
      if (!m.finish.w && !integer(m.close_x.w,0,4)) return "invalid Scene3D fire material";
      if (!m.finish.w && m.close_x.w==4 && (s->bank.meshes[(unsigned)q[BS_DRAW_MESH_SLOT]].span.count&PaintBit))
        return "Scene3D burning foliage requires unpainted blades";
      if (m.finish.w==BS_DRAW_CONTACT_SHADOWS) {
        if (contact || m.cone.x<=0 || m.cone.y!=sat(m.cone.y)) return "invalid Scene3D contact shadow";
        contact=true;
      }
      if (m.finish.w==BS_DRAW_FOG) {
        float sky_dist=q[BS_FOG_SKY_DISTANCE_M],sky_blend=q[BS_FOG_SKY_BLEND];
        float fog_var=q[BS_FOG_VARIATION],fog_freq=q[BS_FOG_FREQUENCY];
        float fog_time=q[BS_FOG_TIME_S],fog_loop=q[BS_FOG_LOOP_HZ];
        if (fog || !(m.cone.x>=0) || !(m.cone.y>=0) || !isfinite(m.cone.z) || !(m.cone.w>=0) || !(m.lamp.x>=0) ||
            m.lamp.w!=sat(m.lamp.w) || !(fabsf(m.detail.z)<1) || !nonnegative(m.emit.xyz) ||
            !isfinite(sky_dist) || sky_dist<0 || !isfinite(sky_blend) || sky_blend<0 || sky_blend>1 ||
            !isfinite(fog_var) || fog_var<0 || fog_var>1 || !isfinite(fog_freq) || fog_freq<=0 ||
            !isfinite(fog_time) || !isfinite(fog_loop) || fog_loop<0)
          return "invalid Scene3D fog settings";
        float lobe_g=q[BS_FOG_AIR_LOBE_G],lobe_w=q[BS_FOG_AIR_LOBE_WEIGHT];
        float air_fall=q[BS_FOG_AIR_HEIGHT_FALLOFF],air_base=q[BS_FOG_AIR_BASE_Y];
        float air_loop=q[BS_FOG_AIR_LOOP_HZ],air_firefly=q[BS_FOG_AIR_FIREFLY];
        if (!isfinite(lobe_g) || fabsf(lobe_g)>=1 || !isfinite(lobe_w) || lobe_w<0 || lobe_w>1 ||
            !isfinite(air_fall) || air_fall<0 || !isfinite(air_base) ||
            !isfinite(air_loop) || air_loop<0 || !isfinite(air_firefly) || air_firefly<0)
          return "invalid Scene3D air settings";
        fog=true;
      }
      if (m.finish.w==BS_DRAW_BURST_JET) {
        if (++jets>BS_BURST_STREAMS || m.cone.x<=0 || m.cone.y<0 || m.cone.z<=m.cone.y ||
            m.cone.w<=0 || m.cone.w>8 || dot(m.base.xyz,m.base.xyz)<1.e-8f)
          return "invalid Scene3D burst stream, gain, reach or time";
      }
      if (m.finish.w==BS_DRAW_PLUME) {
        burst=m.optic.w>0;
        if (plume) return "Scene3D expects one plume per bounded domain";
        if (m.detail.y!=sat(m.detail.y)) return "invalid Scene3D burst breakup";
        if (m.finish.y!=sat(m.finish.y) || (m.finish.y && sq(m.base.x)+sq(m.base.z)<1.e-8f))
          return "invalid Scene3D vent drop or horizontal launch velocity";
        if (m.detail.w<0 || (m.detail.w && (!m.medium.y || !m.medium.z)))
          return "invalid Scene3D smoke trail duration, radius or extinction";
        if ((!c[BS_CAM_AIR_BOX_ENABLED] && !m.finish.y) || m.x.x<=0 || m.cone.x<=0 || m.cone.z<0 || m.optic.w>9 || m.base.y<=0 ||
            m.detail.x<24 || m.detail.x>176 || m.cone.y+m.optic.y>240 || !integer(m.cone.w,0,65535))
          return "invalid Scene3D plume: need bounded air, positive height, radius and rise, 24-176 cells";
        plume=true;
      }
      Axes oa={m.x.xyz,m.y.xyz,m.z.xyz}, ob={m.close_x.xyz,m.close_y.xyz,m.close_z.xyz};
      if (m.close_origin.w==BS_MOTION_SRT) {
        if (!srt_valid(oa,ob))
          return "Scene3D moving_instance_trs requires orthogonal (shear-free) transforms with matching handedness";
      } else if (!invertible(oa,ob)) {
        return "singular Scene3D transform";
      }
    }
    if (jets && !burst) return "Scene3D streams require a burst plume";
    if (plume) for (unsigned k=CameraWords;k<stride;k+=DrawWords) {
      const float *q=c+k;
      if (q[BS_DRAW_KIND_SLOT]!=BS_DRAW_INSTANCE || !q[BS_DRAW_FIRE_SLOT]) continue;
      Span span=s->bank.meshes[(unsigned)q[BS_DRAW_MESH_SLOT]].span;
      if (q[BS_DRAW_MOTION_SLOT] || (span.count&MotionBit)) return "Scene3D fuel and obstacles require fixed geometry";
      if (q[BS_DRAW_FIRE_SLOT]==4 && (span.count%5 || span.length!=12ull*(span.count/5)))
        return "Scene3D foliage needs consecutive Mesh3D.leaf blades";
    }
  }
  if ((err=pt_mat_ext_bind_pending(s->maps))) return err;
  if ((err=pt_spheres_bind_pending(s->maps))) return err;
  if ((err=pt_mediums_bind_pending(s->maps))) return err;
  if (s->bank.grooms && (err=pt_grow_guides(&s->bank,p,stride))) return err;
  float *packet=realloc(s->packet,in.np*4);
  if (!packet) return "cannot stage Scene3D packet";
  pt_retain(s->maps);
  memcpy(packet,p,in.np*4);
  for (unsigned i=0;i<records;i++)
    pt_vent_bounds(packet+i*stride,stride);
  s->packet=packet;
  s->stride=stride;
  s->control=control;
  pt_mat_ext_commit(s);
  pt_spheres_commit(s);
  pt_mediums_commit(s);
  pt_reveal_commit(s);
  return NULL;
}

static Box box_transform(Box b,Pose p) {
  V h=.5f*(b.max-b.min),c=point(p,.5f*(b.max+b.min));
  V r=h.x*vabs(p.b.x)+h.y*vabs(p.b.y)+h.z*vabs(p.b.z);
  return (Box){c-r,c+r};
}
const char *pt_world(World *w,Scene *s,const float *c) {
  uint32_t count=(s->stride-CameraWords)/DrawWords;
  *w=(World){.bank=&s->bank,.maps=s->maps,.c=c,.count=count,.fog3=(V4){0.f,0.f,0.f,0.02f},.reveal=s->reveal.mode!=0u};
  // Jitter already integrates a film pixel. Prefilter the remaining
  // stratum (two samples per axis), not another whole film pixel per ray.
  // The angular pitch multiplies forward depth, not slant distance. Keep
  // the old cone as a cap at low spp. Use a conservative fixed bound for
  // opaque/adaptive, independent of the jittered sample and stopping time.
  if (s->maps->used) {
    float floor=c[BS_CAM_SPP];
    if (c[BS_CAM_OPAQUE_SPP]) floor=lo(floor,c[BS_CAM_OPAQUE_SPP]);
    if (c[BS_CAM_ADAPTIVE_ERROR]) floor=lo(floor,c[BS_CAM_MIN_SPP]);
    w->map_pitch=2/sqrtf(floor);
  }
  uint32_t sp_clouds=c==s->packet ? pt_spheres_cloud_count(s->spheres) : 0u;
  w->objects=calloc((size_t)count+sp_clouds,sizeof(Object));
  w->lights=malloc(4ull*count);
  Box *boxes=malloc(count*sizeof(Box));
  if (!w->objects || !w->lights || !boxes) goto oom;
  bool sweep=c[BS_CAM_CLOSE_TAN_HALF_FOV] || s->bank.deform;
  double total=0;
  for (uint32_t j=0;j<count;j++)
    w->stellar|=c[CameraWords+j*DrawWords+BS_DRAW_KIND_SLOT]==BS_DRAW_STAR;
  for (uint32_t j=0;j<count;j++) {
    Object *o=w->objects+j;
    Material *m=&o->m;
    memcpy(m,c+CameraWords+j*DrawWords,sizeof *m);
    int kind=m->finish.w;
    if (s->mat_ext && kind==BS_DRAW_INSTANCE) o->ext=pt_mat_ext_lookup(s->mat_ext,j);
    o->open=(Pose){{m->x.xyz,m->y.xyz,m->z.xyz},m->origin.xyz};
    o->close=(Pose){{m->close_x.xyz,m->close_y.xyz,m->close_z.xyz},m->close_origin.xyz};
    o->moves=m->close_origin.w>0;
    sweep|=o->moves;
    o->dual=dual(o->open.b);
    o->mesh=(uint32_t)m->finish.z;
    bool hidden=kind==BS_DRAW_STUDIO_LIGHT || kind==BS_DRAW_SILK || (kind==BS_DRAW_SPOT && m->lamp.w>0);
    bool field=kind==BS_DRAW_FOG || kind==BS_DRAW_POINT_LIGHT || kind==BS_DRAW_DIRECTIONAL || kind==BS_DRAW_PLUME ||
               kind==BS_DRAW_BURST_JET || kind==BS_DRAW_MIST || kind==BS_DRAW_CONTACT_SHADOWS ||
               (kind==BS_DRAW_SPOT && m->lamp.w==2) ||
               ((kind==BS_DRAW_STUDIO_LIGHT || kind==BS_DRAW_SILK) && m->lamp.w==0);
    if (kind==BS_DRAW_MIST) w->lights[count-1-w->mists++]=j;
    if (kind==BS_DRAW_CONTACT_SHADOWS) { w->contact_range=m->cone.x; w->contact_loss=m->cone.y; }
    if (kind==BS_DRAW_FOG) {
      w->fog0=m->cone;
      w->fog1=(V4){m->emit.x,m->emit.y,m->emit.z,m->lamp.w};
      w->fog_sun_inscatter=m->lamp.x;
      w->fog_anisotropy=m->detail.z;
      w->fog3=m->media;
      w->fog4=(V4){m->scatter.x,m->scatter.y,0.f,0.f};
      w->air0=m->fuzz;
      w->air1=(V4){m->surface.x,m->surface.y,0.f,0.f};
    }
    if (kind==BS_DRAW_INSTANCE && !((uint32_t)m->origin.w&1u)) hidden=true;
    o->mask=field ? 0 : kind==BS_DRAW_BOUNCE_CARD ? scrim_bit(m) : hidden ? Shadow|Indirect : Primary|Shadow|Indirect;
    bool panel_light=kind==BS_DRAW_SOFTBOX || kind==BS_DRAW_STUDIO_LIGHT ||
                     kind==BS_DRAW_DIFFUSER || kind==BS_DRAW_SILK;
    if (panel_light && m->cone.y>0.f) o->mask&=~(uint32_t)Shadow;
    if (o->mask) {
      Box local=node_box(w->bank->meshes[o->mesh].tree.nodes[0]);
      boxes[j]=box_transform(local,o->open);
      if (o->moves) {
        if (m->close_origin.w==BS_MOTION_SRT) {
          for (int k=1;k<BS_MOTION_SRT_KEYS;k++) {
            Box kb=box_transform(local,srt_pose_key(o->open,o->close,(float)k/(float)(BS_MOTION_SRT_KEYS-1)));
            boxes[j]=include(include(boxes[j],kb.min),kb.max);
          }
        } else {
          Box end=box_transform(local,o->close);
          boxes[j]=include(include(boxes[j],end.min),end.max);
        }
      }
    }
    if (kind==BS_DRAW_REGOLITH && m->medium.w<=1) w->orbit=o;
    if (kind==BS_DRAW_PLUME) w->pilot=m;
    w->alpha|=pt_alpha_binding(m)!=0.f;
    w->holdout|=pt_is_holdout(m);
    w->glass|=m->medium.w>1;
    if (o->ext && o->ext->dielectric_priority>0u) {
      w->nested_prio=true;
      if (m->medium.w==1.f && m->media.w==0.f) w->glass=true;
    }
    w->panes|=kind==BS_DRAW_PANE || kind==BS_DRAW_OPTICAL_SHELL ||
              (kind==BS_DRAW_INSTANCE && ((uint32_t)m->origin.w&BS_DRAW_TRANSPARENT_SHADOWS_BIT)) ||
              (o->ext && (o->ext->sheer&BS_MAT_EXT_SHEER_COVER_MASK)!=0u);
    w->dispersion|=m->medium.w>1.f && m->optic.z>0.f;
    if (kind>0 && peak(m->emit.xyz)>0) {
      o->area=norm(cross(m->x.xyz,m->y.xyz))*(kind==BS_DRAW_STAR ? PI : 1);
      float pmf=(float)sqrt((double)o->area*peak(m->emit.xyz));
      if (kind==BS_DRAW_SPOT) {
        float omega=2.f*(1.f-m->cone.y);
        if ((m->cone.z>0.f || m->cone.w>0.f) && m->cone.y>0.f) {
          float r=sqrtf(hi(0.f,1.f-m->cone.y*m->cone.y))/m->cone.y;
          float dx=m->cone.z>0.f ? lo(m->cone.z,r) : r;
          float dy=m->cone.w>0.f ? lo(m->cone.w,r) : r;
          float rect=(4.f/PI)*atanf((dx*dy)/sqrtf(1.f+dx*dx+dy*dy));
          omega=lo(omega,rect);
        }
        pmf*=sqrtf(hi(.0001f,omega));
      }
      if (kind==BS_DRAW_DIFFUSER || kind==BS_DRAW_SILK) pmf*=0.5f;
      if (pmf>0 && w->stellar && kind!=BS_DRAW_DIRECTIONAL)
        pmf/=hi(sqrtf(o->area),norm(m->origin.xyz-load3(c+BS_CAM_TARGET_X)));
      if (pmf>0 && isfinite(pmf)) {
        o->pmf=pmf;
        total+=pmf;
        w->lights[w->light_count++]=j;
      }
    }
  }
  if (sp_clouds) pt_spheres_attach(w,s,&sweep);
  if (!w->nested_prio && w->glass) {
    uint32_t solid_diel=0;
    for (uint32_t j=0;j<count+sp_clouds;j++) {
      const Object *o=w->objects+j;
      if (o->mask && o->m.finish.w!=BS_DRAW_PANE && o->m.medium.w>1.f && o->m.media.w==0.f && ++solid_diel>=2u) {
        w->nested_prio=true;
        break;
      }
    }
  }
  if (s->mat_ext || s->mediums) {
    const char *merr=pt_mediums_attach(w,s);
    if (merr) { free(boxes); return merr; }
  }
  if (w->glass && c[BS_CAM_OPAQUE_SPP] && c[BS_CAM_OPAQUE_SPP]<c[BS_CAM_SPP] && !c[BS_CAM_HISTORY_COUNT])
    w->pilots=sweep ? 2 : 1;
  if (!w->stellar || sp_clouds || w->mediums || w->alpha || w->holdout || count!=w->light_count+1 || c[BS_CAM_HISTORY_COUNT] || c[BS_CAM_OPAQUE_SPP] ||
      c[BS_CAM_ADAPTIVE_ERROR] || c[BS_CAM_DENOISE_PASSES] || c[BS_CAM_BOUNCES]!=1 ||
      c[BS_CAM_AIR_SIGMA_S] || c[BS_CAM_AIR_SIGMA_A] || c[BS_CAM_PHOTONS] || c[BS_CAM_FIREFLY_LIMIT])
    w->orbit=NULL;
  if (w->pilot) {
    const char *err=pt_ignite(s,w);
    if (err) { free(boxes); return err; }
    for (unsigned j=0;j<count;j++) if (w->objects[j].canopy) {
      const Object *o=w->objects+j;
      boxes[j]=box_transform(node_box(o->canopy->tree.nodes[0]),o->open);
    }
  }
  // Omit mask==0 handles (field lights, fog, mist, plumes, inactive or analytic
  // null-medium boxes) so non-intersectable draws never enter the instance TLAS.
  uint32_t active=0;
  for (uint32_t j=0;j<count;j++) if (w->objects[j].mask) active++;
  if (active==count) {
    if (!pt_build(&w->tree,boxes,count)) goto oom;
  } else if (active) {
    uint32_t *ids=malloc((size_t)active*sizeof *ids);
    if (!ids) goto oom;
    for (uint32_t j=0,k=0;j<count;j++) if (w->objects[j].mask) {
      boxes[k]=boxes[j];
      ids[k++]=j;
    }
    bool ok=pt_build(&w->tree,boxes,active);
    if (ok) for (uint32_t k=0;k<active;k++) w->tree.order[k]=ids[w->tree.order[k]];
    free(ids);
    if (!ok) goto oom;
  }
  free(boxes);
  if (total>0 && !w->stellar && w->light_count>1) {
    unsigned sun=w->light_count,n_sun=0;
    bool has_dir=false;
    for (unsigned j=0;j<w->light_count;j++) {
      const Object *o=w->objects+w->lights[j];
      if (o->m.finish.w==BS_DRAW_DIRECTIONAL && o->pmf>0) {
        has_dir=true;
        if (o->m.cone.x>0.9995f) { sun=j; n_sun++; }
      }
    }
    // Put finite emitters in the same sqrt(irradiance) units as a directional
    // light so a large, dim, distant panel does not starve the sun (unbiased).
    if (has_dir) {
      V target=load3(c+BS_CAM_TARGET_X);
      double scaled=0;
      for (unsigned j=0;j<w->light_count;j++) {
        Object *o=w->objects+w->lights[j];
        if (o->m.finish.w!=BS_DRAW_DIRECTIONAL) {
          float dist=hi(1.e-6f,hi(sqrtf(o->area),norm(o->m.origin.xyz-target)));
          o->pmf/=dist;
        }
        scaled+=o->pmf;
      }
      total=scaled;
    }
    // Keep a single small directional sun from being starved by intense local
    // lights (matches MetalRT; unbiased because sampling and MIS read o->pmf).
    if (n_sun==1 && total>0) {
      Object *so=w->objects+w->lights[sun];
      double rest=total-so->pmf,floor_w=rest*(0.35/0.65);
      if (rest>0 && so->pmf<floor_w) {
        so->pmf=(float)floor_w;
        total=rest+so->pmf;
      }
    }
  }
  if (total>0) {
    float sum=0;
    for (unsigned j=0;j<w->light_count;j++) {
      Object *o=w->objects+w->lights[j];
      o->pmf=(float)(o->pmf/total);
      sum+=o->pmf;
      o->cdf=j+1==w->light_count ? 1 : sum;
    }
  } else {
    w->light_count=0;
  }
  const char *err=pt_dome(w);
  return err ? err : pt_light_tree(w);
oom:
  free(boxes); return "cannot build Scene3D instance hierarchy";
}
void pt_release(World *w) {
  if (w->pilot && w->objects) for (unsigned j=0;j<w->count;j++) {
    Mesh *m=w->objects[j].canopy;
    if (m) {
      pt_free_tree(&m->tree);
      free(m->posed);
      free(m);
    }
  }
  pt_free_tree(&w->tree);
  free(w->null_vols);
  free(w->light_tree);
  free(w->cache);
  free(w->lights);
  free(w->objects);
}
