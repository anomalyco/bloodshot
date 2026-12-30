// Raw RGBA, RG16 slopes, RGBA16 normals, RGBA16F HDR, and encoded glTF views
// share a one-based namespace. Colour and data roles must not share mip chains.
// Decode sRGB *before* any filtering, and preserve slope, normal, and HDR
// precision through the whole pyramid.
#include "maps.h"
#include "../../gpu/pathtrace_map_abi.h"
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
      old->images[i].wanted=old->images[i].prior=0;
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
    if (!m->bytes || !m->images) { dispose(m); return "Scene3D image bank allocation failed"; }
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
static bool png_complete(const uint8_t *d,size_t n) {
  if (n<20) return false;
  for (size_t pos=8;pos+12<=n;) {
    uint32_t clen=((uint32_t)d[pos]<<24)|((uint32_t)d[pos+1]<<16)|
                  ((uint32_t)d[pos+2]<<8)|d[pos+3];
    if (clen>n-pos-12u) return false;
    if (!memcmp(d+pos+4,"IEND",4)) return clen==0;
    pos+=12u+clen;
  }
  return false;
}
#ifdef _WIN32
static void com_release(void *p) {
  if (p) ((IUnknown *)p)->lpVtbl->Release((IUnknown *)p);
}
// Decode embedded PNG (8-bit or 16-bit) and JPEG views via WIC into straight-alpha
// RGBA8, matching libpng's PNG_FORMAT_RGBA without pulling in libpng or FFmpeg DLLs.
static uint32_t *decode_view(const uint8_t *data,int len,unsigned *w,unsigned *h) {
  static const uint8_t png_sig[8]={137,80,78,71,13,10,26,10};
  bool is_png=len>=8 && !memcmp(data,png_sig,8);
  bool is_jpeg=!is_png && len>=3 && data[0]==255 && data[1]==216 && data[2]==255;
  if (!is_png && !is_jpeg) return NULL;
  if (is_png && (!png_complete(data,(size_t)len) ||
                 !bs_png_valid(data,(size_t)len,BS_MAP_MAX_DIM,BS_MAP_MAX_TEXELS)))
    return NULL;
  if (is_jpeg && !bs_jpeg_valid(data,(size_t)len,BS_MAP_MAX_DIM,BS_MAP_MAX_TEXELS))
    return NULL;
  HRESULT co=CoInitializeEx(NULL,COINIT_MULTITHREADED);
  bool uninit=SUCCEEDED(co);
  if (FAILED(co) && co!=RPC_E_CHANGED_MODE) return NULL;
  IWICImagingFactory *factory=NULL;
  IWICStream *stream=NULL;
  IWICBitmapDecoder *decoder=NULL;
  IWICBitmapFrameDecode *frame=NULL;
  IWICFormatConverter *conv=NULL;
  uint32_t *pixels=NULL;
  const GUID *fmt=is_png ? &GUID_ContainerFormatPng : &GUID_ContainerFormatJpeg;
  if (FAILED(CoCreateInstance(&CLSID_WICImagingFactory,NULL,CLSCTX_INPROC_SERVER,
                              &IID_IWICImagingFactory,(void **)&factory)) || !factory)
    goto done;
  if (FAILED(factory->lpVtbl->CreateStream(factory,&stream)) || !stream) goto done;
  if (FAILED(stream->lpVtbl->InitializeFromMemory(stream,(BYTE *)(uintptr_t)data,(DWORD)len)))
    goto done;
  if (FAILED(factory->lpVtbl->CreateDecoder(factory,fmt,NULL,&decoder)) || !decoder) goto done;
  if (FAILED(decoder->lpVtbl->Initialize(decoder,(IStream *)stream,WICDecodeMetadataCacheOnDemand)))
    goto done;
  if (FAILED(decoder->lpVtbl->GetFrame(decoder,0,&frame)) || !frame) goto done;
  UINT iw=0,ih=0;
  if (FAILED(frame->lpVtbl->GetSize(frame,&iw,&ih)) || !iw || !ih ||
      iw>BS_MAP_MAX_DIM || ih>BS_MAP_MAX_DIM || (uint64_t)iw*ih>BS_MAP_MAX_TEXELS)
    goto done;
  if (FAILED(factory->lpVtbl->CreateFormatConverter(factory,&conv)) || !conv) goto done;
  if (FAILED(conv->lpVtbl->Initialize(conv,(IWICBitmapSource *)frame,&GUID_WICPixelFormat32bppRGBA,
                                      WICBitmapDitherTypeNone,NULL,0.0,WICBitmapPaletteTypeCustom)))
    goto done;
  pixels=malloc(4ull*iw*ih);
  if (!pixels) goto done;
  if (FAILED(conv->lpVtbl->CopyPixels(conv,NULL,4u*iw,4u*iw*ih,(BYTE *)pixels))) {
    free(pixels); pixels=NULL; goto done;
  }
  *w=iw; *h=ih;
done:
  com_release(conv);
  com_release(frame);
  com_release(decoder);
  com_release(stream);
  com_release(factory);
  if (uninit) CoUninitialize();
  return pixels;
}
#else
typedef struct { const uint8_t *data; size_t len,pos; } PngMem;
static void png_quiet_error(png_structp png,png_const_charp msg) {
  (void)msg;
  png_longjmp(png,1);
}
static void png_quiet_warn(png_structp png,png_const_charp msg) {
  (void)png; (void)msg;
}
static void png_mem_read(png_structp png,png_bytep out,size_t n) {
  PngMem *m=(PngMem *)png_get_io_ptr(png);
  if (!m || n>m->len-m->pos) png_error(png,"truncated PNG");
  memcpy(out,m->data+m->pos,n);
  m->pos+=n;
}
// Decode an embedded PNG into raw straight-alpha RGBA8 without applying
// gAMA/sRGB/cHRM/iCCP transforms or premultiplying alpha, matching macOS
// material decoding (bind() applies sRGB transfer only for colour roles).
static uint32_t *decode_png(const uint8_t *data,size_t len,unsigned *w,unsigned *h) {
  if (!png_complete(data,len)) return NULL;
  png_structp png=png_create_read_struct(PNG_LIBPNG_VER_STRING,NULL,png_quiet_error,png_quiet_warn);
  if (!png) return NULL;
  png_infop info=png_create_info_struct(png);
  if (!info) { png_destroy_read_struct(&png,NULL,NULL); return NULL; }
  uint32_t *volatile pixels=NULL;
  png_bytep *volatile rows=NULL;
  if (setjmp(png_jmpbuf(png))) {
    free(rows);
    free(pixels);
    png_destroy_read_struct(&png,&info,NULL);
    return NULL;
  }
  PngMem mem={data,len,0};
  png_set_read_fn(png,&mem,png_mem_read);
  png_set_user_limits(png,BS_MAP_MAX_DIM,BS_MAP_MAX_DIM);
  png_read_info(png,info);
  png_uint_32 iw=0,ih=0;
  int bit_depth=0,color_type=0;
  if (!png_get_IHDR(png,info,&iw,&ih,&bit_depth,&color_type,NULL,NULL,NULL) ||
      !iw || !ih || iw>BS_MAP_MAX_DIM || ih>BS_MAP_MAX_DIM ||
      (uint64_t)iw*(uint64_t)ih>BS_MAP_MAX_TEXELS) {
    png_destroy_read_struct(&png,&info,NULL);
    return NULL;
  }
  if (bit_depth==16) png_set_scale_16(png);
  if (color_type==PNG_COLOR_TYPE_PALETTE) png_set_palette_to_rgb(png);
  if (color_type==PNG_COLOR_TYPE_GRAY && bit_depth<8) png_set_expand_gray_1_2_4_to_8(png);
  bool has_trns=png_get_valid(png,info,PNG_INFO_tRNS)!=0;
  if (has_trns) png_set_tRNS_to_alpha(png);
  if (color_type==PNG_COLOR_TYPE_GRAY || color_type==PNG_COLOR_TYPE_GRAY_ALPHA)
    png_set_gray_to_rgb(png);
  if (!(color_type&PNG_COLOR_MASK_ALPHA) && !has_trns)
    png_set_filler(png,0xffu,PNG_FILLER_AFTER);
  (void)png_set_interlace_handling(png);
  png_read_update_info(png,info);
  size_t rowbytes=png_get_rowbytes(png,info);
  if (png_get_channels(png,info)!=4 || png_get_bit_depth(png,info)!=8 ||
      rowbytes!=(size_t)iw*4u || (size_t)ih>SIZE_MAX/rowbytes ||
      (size_t)ih>SIZE_MAX/sizeof(png_bytep)) {
    png_destroy_read_struct(&png,&info,NULL);
    return NULL;
  }
  uint32_t *buf=malloc(rowbytes*(size_t)ih);
  png_bytep *row_ptrs=buf ? malloc(sizeof(png_bytep)*(size_t)ih) : NULL;
  pixels=buf;
  rows=row_ptrs;
  if (!buf || !row_ptrs) {
    free(row_ptrs);
    free(buf);
    png_destroy_read_struct(&png,&info,NULL);
    return NULL;
  }
  for (png_uint_32 y=0;y<ih;y++) row_ptrs[y]=(png_bytep)buf+(size_t)y*rowbytes;
  png_read_image(png,row_ptrs);
  png_read_end(png,NULL);
  free(row_ptrs);
  png_destroy_read_struct(&png,&info,NULL);
  *w=iw; *h=ih;
  return buf;
}
static uint32_t *decode_view(const uint8_t *data,int len,unsigned *w,unsigned *h) {
  if (len>=8 && !png_sig_cmp(data,0,8)) return decode_png(data,(size_t)len,w,h);
  if (len<3 || data[0]!=255 || data[1]!=216 || data[2]!=255) return NULL;
  // libavcodec expects padding at the end of the bitstream. Never borrow the
  // following record as padding, even for an aligned JPEG buffer view.
  const AVCodec *codec=avcodec_find_decoder(AV_CODEC_ID_MJPEG);
  AVCodecContext *ctx=avcodec_alloc_context3(codec);
  AVFrame *f=av_frame_alloc();
  AVPacket *p=av_packet_alloc();
  struct SwsContext *sws=NULL;
  uint8_t *dst[4]={0};
  if (!codec || !ctx || !p || !f) goto done;
  ctx->max_pixels=BS_MAP_MAX_TEXELS;
  if (avcodec_open2(ctx,codec,NULL)<0 || av_new_packet(p,len)<0) goto done;
  memcpy(p->data,data,len);
  if (avcodec_send_packet(ctx,p)<0 || avcodec_receive_frame(ctx,f)<0 || f->width<=0 || f->height<=0 ||
  (uint32_t)f->width>BS_MAP_MAX_DIM || (uint32_t)f->height>BS_MAP_MAX_DIM || (uint64_t)f->width*f->height>BS_MAP_MAX_TEXELS)
    goto done;
  *w=f->width; *h=f->height;
  sws=sws_getContext(*w,*h,f->format,*w,*h,AV_PIX_FMT_RGBA,SWS_BILINEAR,NULL,NULL,NULL);
  if (!sws) goto done;
  int stride[4]={(int)*w*4};
  dst[0]=malloc(4ull*(*w)*(*h)+64);
  if (dst[0] && sws_scale(sws,(const uint8_t *const *)f->data,f->linesize,0,*h,dst,stride)!=f->height) {
    free(dst[0]); dst[0]=NULL;
  }
done:
  sws_freeContext(sws);
  av_frame_free(&f);
  av_packet_free(&p);
  avcodec_free_context(&ctx);
  return (uint32_t *)dst[0];
}
#endif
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
static void reduce(const V *src,V *dst,unsigned w,unsigned h) {
  unsigned nw=(w+1)/2,nh=(h+1)/2;
  if (!(w&1) && !(h&1)) {
    for (unsigned y=0;y<nh;y++)
      for (unsigned x=0;x<nw;x++) {
      const V *p=src+2*y*w+2*x;
      dst[y*nw+x]=.25f*((p[0]+p[1])+(p[w]+p[w+1]));
    }
    return;
  }
  for (unsigned y=0;y<nh;y++) {
    const V *row=src+2*y*w;
    float before=(h&1) ? (float)y/h : 0,after=(h&1) ? (float)(h/2-y)/h : .5f;
    for (unsigned x=0;x<nw;x++) {
      V a=restrict_x(row,x,w),q=a;
      if (before) q+=before*(restrict_x(row-w,x,w)-a);
      if (after) q+=after*(restrict_x(row+w,x,w)-a);
      dst[y*nw+x]=q;
    }
  }
}
static inline float restrict_x1(const float *row,unsigned x,unsigned w) {
  const float *p=row+2*x;
  float result=*p;
  if ((w&1) && x) result+=(p[-1]-*p)*((float)x/w);
  if (2*x+1<w) result+=(p[1]-*p)*((w&1) ? (float)(w/2-x)/w : .5f);
  return result;
}
static void reduce1(const float *src,float *dst,unsigned w,unsigned h) {
  unsigned nw=(w+1)/2,nh=(h+1)/2;
  if (!(w&1) && !(h&1)) {
    for (unsigned y=0;y<nh;y++)
      for (unsigned x=0;x<nw;x++) {
        const float *p=src+2*y*w+2*x;
        dst[y*nw+x]=.25f*((p[0]+p[1])+(p[w]+p[w+1]));
      }
    return;
  }
  for (unsigned y=0;y<nh;y++) {
    const float *row=src+2*y*w;
    float before=(h&1) ? (float)y/h : 0,after=(h&1) ? (float)(h/2-y)/h : .5f;
    for (unsigned x=0;x<nw;x++) {
      float a=restrict_x1(row,x,w),q=a;
      if (before) q+=before*(restrict_x1(row-w,x,w)-a);
      if (after) q+=after*(restrict_x1(row+w,x,w)-a);
      dst[y*nw+x]=q;
    }
  }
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
static const char *bind(Maps *m,float ref,bool color,bool current) {
  if (!ref) return NULL;
  if (!(ref>=1 && ref<BS_MAP_BIND_MAX && floorf(ref)==ref)) return "invalid Scene3D map binding";
  unsigned id=(unsigned)ref & BS_MAP_BIND_MASK;
  if (!id || id>m->used) return "unknown Scene3D map";
  Image *image=m->images+id-1;
  if (current) image->wanted|=1u<<color;
  else image->prior|=1u<<color;
  Mips *dst=image->role+color;
  if (dst->levels) return NULL;
  const uint32_t *r=image->record,*src=r+2;
  uint32_t raw=r[0];
  bool slope=(raw&BS_MAP_SLOPE_BIT)!=0, norm16=(raw&BS_MAP_NORM16_BIT)!=0, hdr16=(raw&BS_MAP_HDR16_BIT)!=0, r16=(raw&BS_MAP_R16_BIT)!=0;
  if ((raw&BS_MAP_VOL3D_BIT)!=0) return "3D volume used as 2D Scene3D map";
  if (slope && color) return "slope image used as Scene3D colour";
  if (norm16 && color) return "normal16 image used as Scene3D colour";
  if (r16 && color) return "r16 scalar image used as Scene3D colour";
  unsigned w=raw&~(uint32_t)BS_MAP_FLAGS_MASK,h=r[1];
  uint32_t *decoded=NULL;
  if (!w) {
    src=decoded=decode_view((const uint8_t *)src,h,&w,&h);
    if (!src) return "cannot decode Scene3D embedded PNG/JPEG";
  }
  Mips p={.width=w,.height=h,.levels=1};
  size_t count=(size_t)w*h;
  p.pixels[0]=malloc(sizeof(V)*count);
  if (!p.pixels[0]) { free(decoded); return "Scene3D image allocation failed"; }
  bool has_alpha=false;
  if (norm16) {
    for (size_t j=0;j<count;j++) {
      uint32_t a=src[2*j], b=src[2*j+1];
      p.pixels[0][j]=v3((a&65535u)/65535.f,(a>>16)/65535.f,(b&65535u)/65535.f);
      has_alpha|=(b>>16)!=65535u;
    }
    if (has_alpha) {
      p.alpha[0]=malloc(sizeof(float)*count);
      if (!p.alpha[0]) { drop(&p); return "Scene3D image allocation failed"; }
      for (size_t j=0;j<count;j++) p.alpha[0][j]=(src[2*j+1]>>16)/65535.f;
    }
  } else if (hdr16) {
    for (size_t j=0;j<count;j++) {
      uint32_t a=src[2*j], b=src[2*j+1];
      uint16_t c0=a&65535u, c1=a>>16, c2=b&65535u, c3=b>>16;
      if (f16_invalid(c0) || f16_invalid(c1) || f16_invalid(c2) || f16_invalid(c3)) {
        free(p.pixels[0]);
        return "invalid Scene3D RGBA16F texel";
      }
      p.pixels[0][j]=v3(f16_to_f32(c0),f16_to_f32(c1),f16_to_f32(c2));
      has_alpha|=c3!=0x3c00u;
    }
    if (has_alpha) {
      p.alpha[0]=malloc(sizeof(float)*count);
      if (!p.alpha[0]) { drop(&p); return "Scene3D image allocation failed"; }
      for (size_t j=0;j<count;j++) p.alpha[0][j]=f16_to_f32(src[2*j+1]>>16);
    }
  } else if (r16) {
    for (size_t j=0;j<count;j++) {
      uint32_t q=(src[j>>1]>>((j&1u)*16u))&65535u;
      float v=q/65535.f;
      p.pixels[0][j]=v3(v,v,v);
    }
  } else if (slope) {
    for (size_t j=0;j<count;j++) {
      uint32_t a=src[j];
      p.pixels[0][j]=v3((a&65535u)/65535.f,(a>>16)/65535.f,1);
    }
  } else {
    float table[256];
    for (unsigned i=0;i<256;i++)
      table[i]=color ? srgb_decode(i/255.f) : i/255.f;
    for (size_t j=0;j<count;j++) {
      uint32_t a=src[j];
      p.pixels[0][j]=v3(table[a&255u],table[(a>>8)&255u],table[(a>>16)&255u]);
      has_alpha|=(a>>24)!=255u;
    }
    if (has_alpha) {
      // Alpha stays linear even on sRGB colour views (matches RGBA8Unorm_sRGB).
      p.alpha[0]=malloc(sizeof(float)*count);
      if (!p.alpha[0]) { free(decoded); drop(&p); return "Scene3D image allocation failed"; }
      for (size_t j=0;j<count;j++) p.alpha[0][j]=((src[j]>>24)&255u)/255.f;
    }
  }
  free(decoded);
  while (w>1 || h>1) {
    unsigned nw=(w+1)/2,nh=(h+1)/2;
    V *from=p.pixels[p.levels-1],*to=malloc(sizeof(V)*nw*nh);
    if (!to) { drop(&p); return "Scene3D mip allocation failed"; }
    if (p.alpha[0]) {
      float *ato=malloc(sizeof(float)*nw*nh);
      if (!ato) { free(to); drop(&p); return "Scene3D mip allocation failed"; }
      reduce1(p.alpha[p.levels-1],ato,w,h);
      p.alpha[p.levels]=ato;
    }
    p.pixels[p.levels++]=to;
    reduce(from,to,w,h);
    w=nw; h=nh;
  }
  p.stamp=++m->next_stamp;
  *dst=p;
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
