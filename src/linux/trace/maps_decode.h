// Embedded PNG/JPEG decoding (WIC on Windows, libpng + libavcodec on Linux)
// into straight-alpha RGBA8. Included solely by maps.c so no new translation
// unit is needed in src/package.blood. Every call uses local decoder state and
// is safe to run concurrently from bs_rows workers.
#pragma once

// Conservative decoded RGBA8 byte estimate for batching concurrent embedded
// PNG/JPEG decodes without inflating pixels. Unrecognized, truncated, or
// out-of-range headers return the single-map maximum so decode_view still
// produces the exact same error.
static uint64_t peek_encoded_bytes(const uint8_t *d,size_t n) {
  const uint64_t worst=(uint64_t)BS_MAP_MAX_TEXELS*4ull;
  if (!d) return worst;
  static const uint8_t png_sig[8]={137,80,78,71,13,10,26,10};
  uint32_t w=0,h=0;
  if (n>=24u && !memcmp(d,png_sig,8)) {
    uint32_t clen=((uint32_t)d[8]<<24)|((uint32_t)d[9]<<16)|
                  ((uint32_t)d[10]<<8)|d[11];
    if (clen!=13u || memcmp(d+12,"IHDR",4)!=0) return worst;
    w=((uint32_t)d[16]<<24)|((uint32_t)d[17]<<16)|((uint32_t)d[18]<<8)|d[19];
    h=((uint32_t)d[20]<<24)|((uint32_t)d[21]<<16)|((uint32_t)d[22]<<8)|d[23];
  } else if (n>=4u && d[0]==0xffu && d[1]==0xd8u) {
    size_t pos=2u;
    while (pos<n) {
      if (d[pos]!=0xffu) return worst;
      while (pos<n && d[pos]==0xffu) pos++;
      if (pos>=n) return worst;
      uint8_t mk=d[pos++];
      if (mk==0x00u || mk==0xd9u || mk==0xdau) return worst;
      if (mk==0x01u || (mk>=0xd0u && mk<=0xd8u)) continue;
      if (n-pos<2u) return worst;
      uint32_t slen=((uint32_t)d[pos]<<8)|d[pos+1];
      if (slen<2u || slen>n-pos) return worst;
      if (mk==0xc0u || mk==0xc1u || mk==0xc2u) {
        if (slen<8u) return worst;
        h=((uint32_t)d[pos+3]<<8)|d[pos+4];
        w=((uint32_t)d[pos+5]<<8)|d[pos+6];
        break;
      }
      pos+=slen;
    }
  } else {
    return worst;
  }
  if (!w || !h || w>BS_MAP_MAX_DIM || h>BS_MAP_MAX_DIM ||
      (uint64_t)w*(uint64_t)h>BS_MAP_MAX_TEXELS)
    return worst;
  return (uint64_t)w*(uint64_t)h*4ull;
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
  size_t size=(size_t)len;
  if (is_jpeg && !bs_jpeg_primary(data,&size,BS_MAP_MAX_DIM,BS_MAP_MAX_TEXELS))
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
  if (FAILED(stream->lpVtbl->InitializeFromMemory(stream,(BYTE *)(uintptr_t)data,(DWORD)size)))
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
  if (len<3) return NULL;
  size_t size=(size_t)len;
  if (!bs_jpeg_primary(data,&size,BS_MAP_MAX_DIM,BS_MAP_MAX_TEXELS)) return NULL;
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
  ctx->thread_count=1;
  if (avcodec_open2(ctx,codec,NULL)<0 || av_new_packet(p,(int)size)<0) goto done;
  memcpy(p->data,data,size);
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
