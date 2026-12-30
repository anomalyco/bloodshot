// Windows WIC BGRA8 (alpha ignored) -> JPEG encoder for src/win/project_os.c.
// Uses local static const GUIDs instead of INITGUID to avoid duplicate symbols
// with src/win/image.c. Include only from src/win/project_os.c.
#pragma once

#if !defined(_WIN32)
#error "src/win/project_jpeg.h is Windows-only"
#endif

// WIC BGRA8 (alpha ignored) -> JPEG encoder.
static const GUID bs_clsid_wic_factory = {
    0xcacaf262, 0x9370, 0x4615, {0xa1, 0x3b, 0x9f, 0x55, 0x39, 0xda, 0x4c, 0x0a}};
static const GUID bs_iid_wic_factory = {
    0xec5ec8a9, 0xc395, 0x4314, {0x9c, 0x77, 0x54, 0xd7, 0xa9, 0x35, 0xff, 0x70}};
static const GUID bs_guid_container_jpeg = {
    0x19e4a5aa, 0x5662, 0x4fc5, {0xa0, 0xc0, 0x17, 0x58, 0x02, 0x8e, 0x10, 0x57}};
static const GUID bs_guid_24bpp_bgr = {
    0x6fddc324, 0x4e03, 0x4bfe, {0xb1, 0x85, 0x3d, 0x77, 0x76, 0x8d, 0xc9, 0x0c}};

static void bs_proj_com_release(void *p) {
  if (p) ((IUnknown *)p)->lpVtbl->Release((IUnknown *)p);
}

static int64_t bs_proj_bgra_jpeg(const uint8_t *bgra, uint64_t bgra_n, uint32_t width,
                                    uint32_t height, double quality, uint8_t *out, uint64_t cap) {
  if (!bgra || !width || !height || width > 7680u || height > 7680u || !isfinite(quality))
    return -1;
  if (bgra_n != (uint64_t)width * (uint64_t)height * 4u) return -1;
  float qf = quality < 0.0 ? 0.0f : (quality > 1.0 ? 1.0f : (float)quality);
  HRESULT co_hr = CoInitializeEx(NULL, COINIT_APARTMENTTHREADED);
  bool did_co = (co_hr == S_OK || co_hr == S_FALSE);
  if (FAILED(co_hr) && co_hr != RPC_E_CHANGED_MODE) return -1;

  IWICImagingFactory *factory = NULL;
  IStream *stream = NULL;
  IWICBitmapEncoder *encoder = NULL;
  IWICBitmapFrameEncode *frame = NULL;
  IPropertyBag2 *props = NULL;
  uint8_t *strip = NULL;
  int64_t res = -1;

  if (FAILED(CoCreateInstance(&bs_clsid_wic_factory, NULL, CLSCTX_INPROC_SERVER,
                              &bs_iid_wic_factory, (void **)&factory)) || !factory) goto done;
  if (FAILED(CreateStreamOnHGlobal(NULL, TRUE, &stream)) || !stream) goto done;
  if (FAILED(factory->lpVtbl->CreateEncoder(factory, &bs_guid_container_jpeg, NULL, &encoder)) ||
      !encoder) goto done;
  if (FAILED(encoder->lpVtbl->Initialize(encoder, stream, WICBitmapEncoderNoCache))) goto done;
  if (FAILED(encoder->lpVtbl->CreateNewFrame(encoder, &frame, &props)) || !frame) goto done;
  if (props) {
    wchar_t key[] = L"ImageQuality";
    PROPBAG2 opt = {0};
    opt.pstrName = key;
    VARIANT val;
    VariantInit(&val);
    val.vt = VT_R4;
    val.fltVal = qf;
    if (FAILED(props->lpVtbl->Write(props, 1u, &opt, &val))) goto done;
  }
  WICPixelFormatGUID fmt = bs_guid_24bpp_bgr;
  if (FAILED(frame->lpVtbl->Initialize(frame, props)) ||
      FAILED(frame->lpVtbl->SetSize(frame, width, height)) ||
      FAILED(frame->lpVtbl->SetPixelFormat(frame, &fmt)) ||
      memcmp(&fmt, &bs_guid_24bpp_bgr, sizeof fmt) != 0) goto done;

  // Convert BGRA8 -> BGR24 in 64-row strips to avoid a full-frame copy.
  const uint32_t max_rows = 64u, stride = width * 3u;
  if (!(strip = (uint8_t *)malloc((size_t)stride * max_rows))) goto done;
  for (uint32_t y = 0; y < height; y += max_rows) {
    uint32_t rows = height - y < max_rows ? height - y : max_rows;
    for (uint32_t r = 0; r < rows; r++) {
      const uint8_t *src = bgra + (size_t)(y + r) * width * 4u;
      uint8_t *dst = strip + (size_t)r * stride;
      for (uint32_t x = 0; x < width; x++) {
        dst[x * 3u] = src[x * 4u];
        dst[x * 3u + 1u] = src[x * 4u + 1u];
        dst[x * 3u + 2u] = src[x * 4u + 2u];
      }
    }
    if (FAILED(frame->lpVtbl->WritePixels(frame, rows, stride, rows * stride, strip))) goto done;
  }
  STATSTG st = {0};
  if (FAILED(frame->lpVtbl->Commit(frame)) || FAILED(encoder->lpVtbl->Commit(encoder)) ||
      FAILED(stream->lpVtbl->Stat(stream, &st, STATFLAG_NONAME))) goto done;
  uint64_t len = (uint64_t)st.cbSize.QuadPart;
  if (len == 0 || len > (uint64_t)INT64_MAX) goto done;
  if (out && len <= cap) {
    HGLOBAL hg = NULL;
    if (FAILED(GetHGlobalFromStream(stream, &hg)) || !hg) goto done;
    const void *ptr = GlobalLock(hg);
    if (!ptr) goto done;
    memcpy(out, ptr, (size_t)len);
    GlobalUnlock(hg);
  }
  res = (int64_t)len;
done:
  free(strip);
  bs_proj_com_release(props);
  bs_proj_com_release(frame);
  bs_proj_com_release(encoder);
  bs_proj_com_release(stream);
  bs_proj_com_release(factory);
  if (did_co) CoUninitialize();
  return res;
}
