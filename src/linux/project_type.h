// Project-only face binding. The shell opens once, so a slot cannot be
// redirected during live reload. Its metrics and outlines must come from
// the very same face the Linux UI will open, including a collection index.
#include "../mac/err_shared.h"
#include "linear_seq.h"
#include <sys/stat.h>
#include <strings.h>

typedef struct {
  struct stat identity;
  char path[1024], member[64], digest[65];
} Typeface;
static _Thread_local Typeface bound_faces[256];
static _Thread_local bool type_sealed;
void bloodshot_project_fonts_seal(void) { type_sealed=true; }

static bool unchanged(const struct stat *a,const struct stat *b) {
  return a->st_ino==b->st_ino && a->st_dev==b->st_dev && a->st_size==b->st_size &&
         a->st_ctim.tv_sec==b->st_ctim.tv_sec && a->st_ctim.tv_nsec==b->st_ctim.tv_nsec &&
         a->st_mtim.tv_sec==b->st_mtim.tv_sec && a->st_mtim.tv_nsec==b->st_mtim.tv_nsec;
}
static bool file_digest(Typeface *type) {
  FILE *stream=fopen(type->path,"rb");
  if (!stream) return false;
  size_t size=type->identity.st_size;
  struct stat opened;
  uint8_t *data=malloc(size);
  bool ok=data && !fstat(fileno(stream),&opened) && unchanged(&opened,&type->identity) &&
          fread(data,1,size,stream)==size && !ferror(stream);
  fclose(stream);
  if (ok) bs_linux_sha256_hex(data,size,type->digest);
  free(data);
  return ok;
}

// A collection is opened by name. Check both steps of the UI resolver
// (family first, then PostScript), disallow ambiguous family shadowing.
static int match_index(const Typeface *type,const char *field) {
  int result=-1;
  FcPattern *p=FcPatternCreate();
  if (!p) return -2;
  FcPatternAddString(p,field,(const FcChar8 *)type->member);
  FcPatternAddInteger(p,FC_WEIGHT,FC_WEIGHT_REGULAR);
  FcConfigSubstitute(NULL,p,FcMatchPattern);
  FcDefaultSubstitute(p);
  FcResult r;
  FcPattern *match=FcFontMatch(NULL,p,&r);
  FcPatternDestroy(p);
  if (!match) return result;
  FcChar8 *name;
  for (int i=0;FcPatternGetString(match,field,i,&name)==FcResultMatch;++i) {
    if (strcasecmp((const char *)name,type->member)) continue;
    FcChar8 *path;
    int index=0;
    FcPatternGetInteger(match,FC_INDEX,0,&index);
    result=FcPatternGetString(match,FC_FILE,0,&path)==FcResultMatch &&
           !strcmp(type->path,(const char *)path) ? index : -2;
    break;
  }
  FcPatternDestroy(match);
  return result;
}
static const char *bind_type(Typeface *type,unsigned slot,const uint8_t *digest) {
  struct stat *id=&type->identity;
  if (stat(type->path,id) || !S_ISREG(id->st_mode) || id->st_size<=0 || id->st_size>(128<<20))
    return "expected a regular font file up to 128 MiB";
  if (faces[slot]) {
    const Typeface *bound=&bound_faces[slot];
    if (!project_bound[slot] || strcmp(type->path,bound->path) || strcmp(type->member,bound->member) ||
        !unchanged(id,&bound->identity) || (digest && memcmp(bound->digest,digest,64)))
      return "slot already bound to a different face; restart preview after changing fonts";
    return NULL;
  }
  if (type_sealed) return "restart preview after adding a font";
  if (!file_digest(type)) return "cannot read font file";
  if (digest && memcmp(digest,type->digest,64)) return "font SHA-256 mismatch";
  bool collection=type->member[0]!=0;
  int index=0;
  if (collection) {
    index=match_index(type,FC_FAMILY);
    if (index==-1) index=match_index(type,FC_POSTSCRIPT_NAME);
    if (index<0) return "Fontconfig substituted a different collection";
  }
  FT_Face face=NULL;
  if (!init() || FT_New_Face(lib,type->path,index,&face)) return "cannot open font in FreeType";
  const char *ps=FT_Get_Postscript_Name(face),*error=NULL;
  struct stat check;
  if (!FT_IS_SFNT(face) || !FT_IS_SCALABLE(face) || FT_HAS_MULTIPLE_MASTERS(face) || !face->units_per_EM ||
      !face->charmap || (!collection && face->num_faces!=1)) error="expected a static outline font";
  else if (!ps || !*ps || (collection && strcmp(ps,type->member))) error="incorrect or missing PostScript name";
  else if (stat(type->path,&check) || !unchanged(id,&check)) error="font changed while opening it";
  if (error) { FT_Done_Face(face); return error; }
  faces[slot]=face;
  bound_faces[slot]=*type;
  project_bound[slot]=true;
  return NULL;
}

// Static labels use HarfBuzz's normal UI shaping. Animated outlines and
// measurement use the renderer's ligature-disabled shaping. Neither is
// allowed to silently substitute a fallback for missing glyphs.
static const char *check_label(FT_Face face,const uint8_t *text,int len,float width) {
  for (int i=0;i<len;) {
    UChar32 cp;
    U8_NEXT(text,i,len,cp);
    if (cp<0) return "invalid UTF-8 in text label";
  }
  hb_font_t *font=hb_ft_font_create_referenced(face);
  hb_buffer_t *b=hb_buffer_create();
  const char *err=NULL;
  for (int i=0;i<len && !err;) {
    int j=i;
    while (i<len && text[i]!='\n') ++i;
    if (i>j) {
      hb_buffer_clear_contents(b);
      hb_buffer_add_utf8(b,(const char *)text+j,i-j,0,i-j);
      if (width>0) {
        hb_buffer_guess_segment_properties(b);
        hb_shape(font,b,NULL,0);
      } else bs_shape(font,b,16);
      unsigned count;
      const hb_glyph_info_t *g=hb_buffer_get_glyph_infos(b,&count);
      const hb_glyph_position_t *pos=hb_buffer_get_glyph_positions(b,NULL);
      if (!hb_buffer_allocation_successful(b) || !count || count>4096) err="cannot shape this label";
      double advance=0;
      for (unsigned k=0;!err && k<count;++k) {
        if (!g[k].codepoint) err="missing glyph in requested face";
        else if (width>0) {
          if (FT_Load_Glyph(face,g[k].codepoint,FT_LOAD_DEFAULT|FT_LOAD_TARGET_LIGHT) ||
              FT_Render_Glyph(face->glyph,FT_RENDER_MODE_NORMAL)) err="cannot rasterize glyph";
          else if (face->glyph->bitmap.width>1023 || face->glyph->bitmap.rows>1024)
            err="glyph exceeds the Linux text atlas cell; use a vector text animator";
        }
        advance+=pos[k].x_advance/64.;
      }
      if (!err && width>20 && advance>width+1 && !FT_Get_Char_Index(face,0x2026))
        err="missing glyph for truncation ellipsis";
    }
    ++i;
  }
  hb_buffer_destroy(b);
  hb_font_destroy(font);
  return err;
}
uint64_t bloodshot_project_font(const uint8_t *path,uint64_t path_len,
                                   const uint8_t *ps,uint64_t ps_len,
                                   const uint8_t *hash,uint64_t hash_len,
                                   uint32_t slot,const uint8_t *text,uint64_t len,
                                   float pt,float width,uint8_t *out,uint64_t cap) {
  Typeface type={0};
  const char *error="invalid file, slot, text or size";
  if (!path || !path_len || path_len>=sizeof type.path || path[0]!='/' || memchr(path,0,path_len) ||
      slot<16 || slot>=256 || !text || !len || len>2048 || !(pt>=6 && pt<=1024 && width>=0 && isfinite(width)) ||
      (hash_len && (!hash || hash_len!=64))) goto failed;
  memcpy(type.path,path,path_len);
  const char *ext=strrchr(type.path,'.');
  if (ext && (!strcasecmp(ext,".ttc") || !strcasecmp(ext,".otc"))) {
    error="collection requires an exact installed name and SHA-256";
    if (!ps || !ps_len || ps_len>63 || !hash_len || memchr(ps,0,ps_len) || memchr(ps,'/',ps_len)) goto failed;
    memcpy(type.member,ps,ps_len);
  } else if (!ext || ps_len || (strcasecmp(ext,".ttf") && strcasecmp(ext,".otf"))) {
    error="expected a standalone .otf or .ttf";
    goto failed;
  }
  error=bind_type(&type,slot,hash_len ? hash : NULL);
  if (error) goto failed;
  FT_Face face=faces[slot];
  if (FT_Set_Char_Size(face,0,lroundf(pt*4)*16,72,72)) {
    error="cannot open font at requested size";
    goto failed;
  }
  error=check_label(face,text,len,width);
  if (!error) return 0;
failed:
  return out && cap ? bs_err_copy(error,512,out,cap) : 1;
}
