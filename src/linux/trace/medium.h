// Heterogeneous 3D volume (Vol3D) and Medium3D side-table interface for the
// Linux/Windows CPU path tracer. Mirrors src/mac/pathtrace_medium_mac.m and
// src/mac/shaders/pathtrace_{medium_tracking,medium_direct,msl_transport_volume}.metal.inc.
#pragma once
#include "mat_ext.h"

typedef struct PtMediums {
  BsMedium3D *recs;
  uint32_t count;
  bool active, lit, bound;
  uint64_t version;
} PtMediums;

static inline const BsMedium3D *pt_mediums_recs(const PtMediums *m, uint32_t *count) {
  if (count) *count = m ? m->count : 0u;
  return m ? m->recs : NULL;
}

typedef struct PtNullVol {
  V bmin, bmax;
  uint32_t inst, prio;
} PtNullVol;

// Mutable path-loop state shared between integrate.c and heterogeneous-medium
// segment evaluation (avoids widening the inner loop with 20+ pointer args).
typedef struct {
  Ray *r;
  unsigned *mask;
  V *weight, *sum;
  float *width, *spread, *min_alpha;
  V *last_gloss;
  float *pdf, *last_dist;
  V *fire_share, *last_lt_pos, *last_lt_n;
  bool *receiver, *caustic, *fog_path, *guide_chain;
  unsigned *scatters, *limit;
  float *fog_op;
  PtMedia *eye;
  PtLightGroups *lg;
  float gone;
  bool hazy;
} PtMedPath;

#pragma GCC visibility push(hidden)
const BsMedium3D *pt_medium_of_obj(const World *w, const Object *o);
float pt_medium_skin_frost(const World *w, const Object *o, V pos, V geo, float time);
PtMediumStack pt_init_null_media(const World *w, V origin, uint32_t mask, float time, unsigned ignore);
void pt_resolve_null_medium_hit(const World *w, Ray r, uint32_t mask, float time, Hit *h);
void pt_null_medium_shadow_solid(const World *w, V p, V d, float start, float end,
                                 float time, unsigned ignore, Hit *h);
bool pt_null_medium_front(const World *w, Hit h, V dir, float time);
Ray pt_cross_null_medium(const World *w, Hit h, Ray r, uint32_t mask, float time,
                         PtMediumStack *media, const Material **inside);
void pt_cross_null_medium_shadow(const World *w, uint32_t hit_id, bool enter,
                                 V p, V d, float t_prev, float t_next,
                                 float time, unsigned ignore, PtMediumStack *media);
V pt_analytic_null_tau(const World *w, V p, V d, float t0, float t1,
                       float time, uint32_t step, uint32_t seed);
V pt_shadow_segment_tau(const World *w, const Object *o, V p, V d, float t0, float t1,
                        float time, uint32_t step, uint32_t seed);
V pt_medium_last_stretch(const World *w, const PtMediumStack *media, V p, V d,
                         float t0, float t1, float time, uint32_t step, uint32_t seed);
// Returns 0 = transmitted, 1 = scattered (continue), 2 = terminated (break).
int pt_eval_hetero_segment(const World *w, uint32_t med_inst, const BsMedium3D *hm,
                           float t0, float seg_len, float time, Net n, unsigned key,
                           uint32_t walk_key, uint32_t rkey, float fg,
                           bool first_surf, bool terminal, bool primary_seg,
                           PtMedPath *mp);
int pt_walk_analytic_media(const World *w, float seg_end, float time, Net n, unsigned key,
                           float fg, bool first_surf, bool terminal, PtMedPath *mp);
V pt_visibility_med(const World *w, V p, V d, float length, float time, float start,
                    unsigned ignore, uint32_t within, uint32_t seed, bool *skipped, bool lamp);
#pragma GCC visibility pop
