// DirectWrite line layout shared by metrics and outline tessellation.
#pragma once

typedef struct BsShapeGlyph {
  uint32_t cluster; // UTF-16 index of the glyph's source cluster
  uint16_t gid;
  uint32_t run;
  float adv, dx, dy; // advance and visual (+right, +up) glyph offset, in points
  float x;           // glyph origin from the line's left edge, in points
} BsShapeGlyph;
typedef struct BsShapeRun {
  IDWriteFontFace *face;
  uint32_t first, count;
  float pen, em;
  bool rtl;
  bool color; // COLR/CBDT/sbix: colour ink, no drawable monochrome outline
} BsShapeRun;
typedef struct BsShape {
  uint32_t u16_len, glyph_count, run_count;
  BsShapeGlyph *glyphs;
  BsShapeRun *runs;
  float width;
  bool rtl;
} BsShape;

bool bs_win_shape_line(const uint8_t *utf8, uint64_t len, float pt,
                       uint32_t slot, BsShape *out);
void bs_win_shape_free(BsShape *sh);
