// HarfBuzz assigns glyphs to grapheme indices. Tessellate in cluster-local
// coordinates so moving a letter doesn't require reshaping the rest of a line.
#include <GL/glu.h>
#include <fribidi/fribidi.h>
#include <ft2build.h>
#include FT_OUTLINE_H
#include <hb-ft.h>
#include <hb-ot.h>
#include <math.h>
#include <stddef.h>
#include <stdlib.h>
#include <string.h>
#include <unicode/utf8.h>

// The release CLI links GLU's tessellator statically, so its notice ships in the binary.
__attribute__((used, retain)) static const char bs_glu_notice[] =
    "GLU tessellator (Mesa libGLU): Copyright (C) 1991-2000 Silicon Graphics, "
    "Inc. All Rights Reserved. SGI Free Software License B, Version 2.0: "
    "http://oss.sgi.com/projects/FreeB/";

#pragma clang fp contract(off)
extern FT_Face bs_run_face(FT_Face, uint32_t, uint32_t, float);
extern FT_Face bs_linux_face(uint32_t, float);
extern float bs_text_bucket(float);
extern hb_font_t *bs_font(FT_Face);
extern void bs_shape(hb_font_t *, hb_buffer_t *, uint32_t);
extern bool bs_keep_primary(FT_Face, uint32_t, uint32_t);
extern bool bs_cluster_extend(hb_unicode_funcs_t *, uint32_t);
extern bool bs_same_subrun(FT_Face, FT_Face, bool, uint32_t, uint32_t);

typedef struct {
  float xy[6];
  uint32_t cluster, flags;
} Tri;
typedef struct {
  double x, y, z;
} Point;
typedef struct {
  GLUtesselator *tess;
  Tri *out;
  uint64_t used, cap;
  uint32_t cluster, flags, vertex;
  bool contour, boundary, failed;
  double x, y;
  size_t count;
  Point points[8192];
} Mesh;

static void edge(GLboolean boundary, void *ctx) {
  ((Mesh *)ctx)->boundary = boundary;
}
static void error(GLenum e, void *ctx) {
  (void)e;
  ((Mesh *)ctx)->failed = true;
}
static void vertex(void *ptr, void *ctx) {
  Point *p = ptr;
  Mesh *m = ctx;
  if (!p || m->failed || m->used >= m->cap) {
    m->failed = true;
    return;
  }
  Tri *t = m->out + m->used;
  unsigned i = m->vertex;
  t->xy[i * 2] = p->x;
  t->xy[i * 2 + 1] = p->y;
  if (!m->boundary)
    m->flags |= 8u << i;
  if (++m->vertex == 3) {
    t->flags = m->flags;
    t->cluster = m->cluster;
    m->vertex = m->flags = 0;
    m->used++;
  }
}
static void combine(GLdouble v[3], void *data[4], GLfloat weights[4],
                    void **out, void *ctx) {
  Mesh *m = ctx;
  (void)data;
  (void)weights;
  if (m->count >= 8192) {
    m->failed = true;
    *out = NULL;
    return;
  }
  Point *p = m->points + m->count++;
  *p = (Point){v[0], v[1], 0};
  *out = p;
}
static Point convert(Mesh *m, const FT_Vector *p) {
  return (Point){m->x + p->x / 64., m->y - p->y / 64., 0};
}
static int emit(Mesh *m, Point p) {
  if (m->count >= 8192)
    return 1;
  Point *v = m->points + m->count++;
  *v = p;
  gluTessVertex(m->tess, &v->x, v);
  return 0;
}
static int line(const FT_Vector *to, void *ctx) {
  return emit(ctx, convert(ctx, to));
}
static int move(const FT_Vector *to, void *ctx) {
  Mesh *m = ctx;
  if (m->contour)
    gluTessEndContour(m->tess);
  gluTessBeginContour(m->tess);
  m->contour = true;
  return line(to, m);
}
static Point mid(Point a, Point b) {
  return (Point){(a.x + b.x) / 2, (a.y + b.y) / 2, 0};
}
static double curvature(Point a, Point b, Point c) {
  return hypot(a.x - 2 * b.x + c.x, a.y - 2 * b.y + c.y);
}
static int bezier(Mesh *m, Point a, Point b, Point c, Point d, int depth) {
  if (depth >= 10 || fmax(curvature(a, b, c), curvature(b, c, d)) < .24)
    return emit(m, d);
  Point l = mid(a, b), r = mid(c, d), q = mid(b, c), u = mid(l, q),
        v = mid(q, r), p = mid(u, v);
  return bezier(m, a, l, u, p, depth + 1) || bezier(m, p, v, r, d, depth + 1);
}
static int cubic(const FT_Vector *b, const FT_Vector *c, const FT_Vector *d,
                 void *ctx) {
  Mesh *m = ctx;
  if (!m->count)
    return 1;
  return bezier(m, m->points[m->count - 1], convert(m, b), convert(m, c),
                convert(m, d), 0);
}
static int conic(const FT_Vector *b, const FT_Vector *to, void *ctx) {
  Mesh *m = ctx;
  if (!m->count)
    return 1;
  Point a = m->points[m->count - 1], q = convert(m, b), d = convert(m, to);
  Point u = {(a.x + 2 * q.x) / 3, (a.y + 2 * q.y) / 3, 0},
        v = {(d.x + 2 * q.x) / 3, (d.y + 2 * q.y) / 3, 0};
  return bezier(m, a, u, v, d, 0);
}
static void glyph(Mesh *m, FT_Face f) {
  if (!f->glyph->outline.n_points)
    return;
  FT_Outline_Funcs hooks = {move, line, conic, cubic, 0, 0};
  m->count = 0;
  m->contour = false;
  gluTessBeginPolygon(m->tess, m);
  if (FT_Outline_Decompose(&f->glyph->outline, &hooks, m))
    m->failed = true;
  if (m->contour)
    gluTessEndContour(m->tess);
  gluTessEndPolygon(m->tess);
}

uint64_t bloodshot_text_anim_line(const uint8_t *s, uint64_t len, float pt,
                                     uint32_t face, const uint32_t *bounds,
                                     uint64_t count, float *edges,
                                     uint64_t edge_cap, Tri *out,
                                     uint64_t cap) {
  if (!s || !len || len > 1048576 || !bounds || count < 2 || count > len + 1 ||
      bounds[0] || !edges || edge_cap < 2 * (count - 1) || (!out && cap))
    return 0;
  for (uint64_t i = 1; i < count; i++)
    if (bounds[i] <= bounds[i - 1])
      return 0;
  FT_Face f = bs_linux_face(face, pt);
  if (!f)
    return 0;
  double bucket_pt = (double)bs_text_bucket(pt);
  uint64_t result = 0;
  Mesh *m = malloc(sizeof(Mesh));
  if (m) memset(m, 0, offsetof(Mesh, points));
  FriBidiChar *chars = calloc(len, sizeof(*chars));
  FriBidiLevel *levels = calloc(len, sizeof(*levels));
  FriBidiStrIndex *visual = calloc(len, sizeof(*visual));
  unsigned *clusters = calloc(len, sizeof(*clusters));
  if (!m || !chars || !levels || !visual || !clusters ||
      !(m->tess = gluNewTess()))
    goto done;
  m->cap = cap;
  m->out = out;
  gluTessCallback(m->tess, GLU_TESS_VERTEX_DATA, (_GLUfuncptr)vertex);
  gluTessCallback(m->tess, GLU_TESS_EDGE_FLAG_DATA, (_GLUfuncptr)edge);
  gluTessCallback(m->tess, GLU_TESS_COMBINE_DATA, (_GLUfuncptr)combine);
  gluTessCallback(m->tess, GLU_TESS_ERROR_DATA, (_GLUfuncptr)error);
  gluTessNormal(m->tess, 0, 0, 1);
  gluTessProperty(m->tess, GLU_TESS_WINDING_RULE, GLU_TESS_WINDING_NONZERO);
  int n = 0;
  unsigned units = 0, cl = 0;
  for (int pos = 0; pos < (int)len;) {
    UChar32 cp;
    U8_NEXT(s, pos, (int)len, cp);
    if (cp < 0)
      goto done;
    if (units == bounds[cl + 1]) {
      if (++cl >= count - 1)
        goto done;
    }
    if (units > bounds[cl + 1])
      goto done;
    clusters[n] = cl;
    chars[n++] = cp;
    units += cp > 65535 ? 2 : 1;
  }
  if (cl + 2 != count || bounds[cl + 1] != units)
    goto done;
  FriBidiParType base = FRIBIDI_PAR_ON;
  if (!fribidi_log2vis(chars, n, &base, NULL, NULL, visual, levels))
    goto done;
  memset(edges, 0, 2 * (count - 1) * sizeof(float));
  hb_unicode_funcs_t *uf = hb_unicode_funcs_get_default();
  FT_Face primary = f;
  double pen = 0;
  bool missing = false;
  for (int at = 0; at < n;) {
    int start = visual[at], end = start;
    bool rtl = levels[start] & 1;
    while (++at < n && visual[at] == end + (rtl ? -1 : 1) &&
           levels[visual[at]] == levels[start])
      end = visual[at];
    int lo = rtl ? end : start, hi = rtl ? start : end;
    int cursor = rtl ? hi : lo;
    // Emit same-face sub-runs in visual order, shaping and loading each before
    // calling bs_run_face again (which owns one thread-local fallback face).
    while (rtl ? cursor >= lo : cursor <= hi) {
      int sub_lo, sub_hi;
      if (rtl) {
        sub_hi = cursor;
        int base = cursor;
        while (base > lo && (clusters[base] == clusters[base - 1] ||
                             bs_cluster_extend(uf, chars[base])))
          base--;
        sub_lo = base;
      } else {
        sub_lo = cursor;
        int next = cursor + 1;
        while (next <= hi && (clusters[next] == clusters[next - 1] ||
                              bs_cluster_extend(uf, chars[next])))
          next++;
        sub_hi = next - 1;
      }
      bool primary_run = bs_keep_primary(primary, face, chars[sub_lo]);
      f = primary_run ? primary : bs_run_face(primary, face, chars[sub_lo], pt);
      if (rtl) {
        while (sub_lo > lo) {
          int base = sub_lo - 1;
          while (base > lo && (clusters[base] == clusters[base - 1] ||
                               bs_cluster_extend(uf, chars[base])))
            base--;
          if (!bs_same_subrun(primary, f, primary_run, face, chars[base]))
            break;
          sub_lo = base;
        }
        cursor = sub_lo - 1;
      } else {
        while (sub_hi < hi) {
          int next_lo = sub_hi + 1;
          if (!bs_same_subrun(primary, f, primary_run, face, chars[next_lo]))
            break;
          int next_hi = next_lo + 1;
          while (next_hi <= hi && (clusters[next_hi] == clusters[next_hi - 1] ||
                                   bs_cluster_extend(uf, chars[next_hi])))
            next_hi++;
          sub_hi = next_hi - 1;
        }
        cursor = sub_hi + 1;
      }
      if (!f || !f->units_per_EM) {
        missing = true;
        continue;
      }
      hb_font_t *font = bs_font(f);
      double scale = bucket_pt / f->units_per_EM;
      hb_buffer_t *buf = hb_buffer_create();
      if (!buf || !hb_buffer_allocation_successful(buf)) {
        if (buf)
          hb_buffer_destroy(buf);
        hb_font_destroy(font);
        goto done;
      }
      hb_buffer_set_content_type(buf, HB_BUFFER_CONTENT_TYPE_UNICODE);
      hb_buffer_set_direction(buf, rtl ? HB_DIRECTION_RTL : HB_DIRECTION_LTR);
      for (int j = sub_lo; j <= sub_hi; j++)
        hb_buffer_add(buf, chars[j], clusters[j]);
      if (!hb_buffer_allocation_successful(buf)) {
        hb_buffer_destroy(buf);
        hb_font_destroy(font);
        goto done;
      }
      bs_shape(font, buf, face);
      if (!hb_buffer_allocation_successful(buf)) {
        hb_buffer_destroy(buf);
        hb_font_destroy(font);
        goto done;
      }
      unsigned num;
      hb_glyph_info_t *info = hb_buffer_get_glyph_infos(buf, &num);
      hb_glyph_position_t *pos = hb_buffer_get_glyph_positions(buf, NULL);
      double cl_start = 0;
      for (unsigned j = 0; j < num; j++) {
        unsigned k = info[j].cluster;
        if (!j || k != info[j - 1].cluster) {
          cl_start = pen;
          edges[2 * k + rtl] = pen;
        }
        m->x = pen - cl_start + pos[j].x_offset * scale;
        m->y = -pos[j].y_offset * scale;
        m->cluster = k;
        pen += pos[j].x_advance * scale;
        edges[2 * k + !rtl] = pen;
        if (!info[j].codepoint ||
            FT_Load_Glyph(f, info[j].codepoint,
                          FT_LOAD_NO_HINTING | FT_LOAD_NO_BITMAP))
          missing = true;
        else if (!missing && !m->failed)
          glyph(m, f);
      }
      hb_buffer_destroy(buf);
      hb_font_destroy(font);
    }
  }
  result = missing ? UINT64_MAX : m->failed ? cap + 2 : m->used + 1;
done:
  if (m && m->tess)
    gluDeleteTess(m->tess);
  free(m);
  free(chars);
  free(levels);
  free(visual);
  free(clusters);
  return result;
}