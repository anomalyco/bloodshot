// Windows image and SF Symbol decode for bloodshot (src/win/image.c).
//
// Native WIC replaces the Linux host's libpng/libexif path and ImageIO's system symbols:
//   - image_open_slice reads a file once (FILE_SHARE_DELETE, extended-length paths via
//     bs_media_path_wide) and decodes any WIC codec still (PNG, JPEG, BMP, GIF, TIFF, HEIF/WebP
//     when the OS codec is installed) from an in-memory IWICStream into straight-alpha sRGB RGBA8,
//     applying PNG eXIf and JPEG/TIFF EXIF orientation (1..8) via IWICBitmapFlipRotator, capped at
//     128 MiB / 32 Mpx exactly as the Linux host does.
//   - sfsymbol_open_slice rasterises common SF Symbol names from Segoe Fluent Icons / Segoe MDL2
//     Assets, falling back to Segoe UI Symbol / Segoe UI, into the same straight-alpha,
//     flat-tinted square bitmap (side = pt * px_per_pt), widening the ink for weights above
//     Regular while preserving cutouts in filled glyphs at Regular and lighter weights.
//   - media_last_error carries the module's last error text back to Blood.
//   - encoder_sha256 is the frame-hash digest, shared with the linear sequence cache.
//
// Required system libraries: windowscodecs, ole32, gdi32, user32, advapi32 (media_shared.h).
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#include <wincodec.h>
#include <math.h>
#include <stdbool.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>
#include <wchar.h>

#include "media_shared.h"
#include "png_check.h"
#include "png_exif.h"
#include "jpeg_check.h"
#include "gif_check.h"
#include "tiff_check.h"
#include "../linux/linear_seq.h"
#include "../mac/err_shared.h"
#include "../mac/linear_exr.h"
#include "../gpu/color_transfer_abi.h"

_Thread_local BsMediaErrorSlot bs_media_error_slot;

#define BS_IMAGE_SLOTS 64u
#define BS_IMAGE_MAX_BYTES (128ull * 1024ull * 1024ull)
#define BS_IMAGE_MAX_PIXELS 33554432ull

// Local GUID constants avoid INITGUID emitting hundreds of external GUID symbols.
static const GUID bs_clsid_wic_factory = {
    0x317D06E8u, 0x5F24u, 0x433Du,
    {0xBD, 0xF7, 0x79, 0xCE, 0x68, 0xD8, 0xAB, 0xC2}};
static const GUID bs_iid_wic_factory = {
    0xEC5EC8A9u, 0xC395u, 0x4314u,
    {0x9C, 0x77, 0x54, 0xD7, 0xA9, 0x35, 0xFF, 0x70}};
static const GUID bs_wic_fmt_rgba = {
    0xF5C7AD2Du, 0x6A8Du, 0x43DDu,
    {0xA7, 0xA8, 0xA2, 0x99, 0x35, 0x26, 0x1A, 0xE9}};
static const GUID bs_wic_fmt_rgba64 = {
    0x6FDDC324u, 0x4E03u, 0x4BFEu,
    {0xB1, 0x85, 0x3D, 0x77, 0x76, 0x8D, 0xC9, 0x16}};

static _Thread_local struct {
  uint8_t *data;
  uint64_t len, id;
} images[BS_IMAGE_SLOTS];
static _Thread_local uint64_t next = BS_IMAGE_SLOTS;

uint64_t bloodshot_media_last_error(uint8_t *p, uint64_t n) {
  return bs_media_last_error(p, n);
}

static uint64_t store(uint8_t *pixels, uint32_t w, uint32_t h, uint64_t *meta) {
  for (unsigned i = 0; i < BS_IMAGE_SLOTS; i++) {
    if (images[i].data) continue;
    images[i].data = pixels;
    images[i].len = 4ull * w * h;
    images[i].id = next + i;
    next += BS_IMAGE_SLOTS;
    meta[0] = w;
    meta[1] = h;
    meta[2] = images[i].len;
    return images[i].id;
  }
  free(pixels);
  return bs_media_error("image slot limit");
}

// ── WIC ───────────────────────────────────────────────────────────────────────────────────
static _Thread_local IWICImagingFactory *bs_wic_factory;

static IWICImagingFactory *bs_wic(void) {
  if (bs_wic_factory) return bs_wic_factory;
  HRESULT hr = CoInitializeEx(NULL, COINIT_APARTMENTTHREADED);
  if (FAILED(hr) && hr != (HRESULT)0x80010106L /* RPC_E_CHANGED_MODE */)
    return NULL;
  hr = CoCreateInstance(&bs_clsid_wic_factory, NULL, CLSCTX_INPROC_SERVER,
                        &bs_iid_wic_factory, (void **)&bs_wic_factory);
  if (FAILED(hr) || !bs_wic_factory) {
    bs_wic_factory = NULL;
    return NULL;
  }
  return bs_wic_factory;
}

static void bs_com_release(void *p) {
  if (p) ((IUnknown *)p)->lpVtbl->Release((IUnknown *)p);
}

static bool bs_read_file(const WCHAR *path, uint8_t **data, size_t *size) {
  *data = NULL;
  *size = 0;
  HANDLE h = CreateFileW(
      path, GENERIC_READ, FILE_SHARE_READ | FILE_SHARE_WRITE | FILE_SHARE_DELETE,
      NULL, OPEN_EXISTING, FILE_ATTRIBUTE_NORMAL | FILE_FLAG_SEQUENTIAL_SCAN,
      NULL);
  if (h == INVALID_HANDLE_VALUE) return false;
  LARGE_INTEGER sz;
  bool ok = GetFileType(h) == FILE_TYPE_DISK && GetFileSizeEx(h, &sz) &&
            sz.QuadPart > 0 && (uint64_t)sz.QuadPart <= BS_IMAGE_MAX_BYTES;
  uint8_t *buf = ok ? malloc((size_t)sz.QuadPart) : NULL;
  if (!buf) {
    CloseHandle(h);
    return false;
  }
  size_t got = 0;
  while (got < (size_t)sz.QuadPart) {
    DWORD chunk = 0;
    DWORD want = (DWORD)((size_t)sz.QuadPart - got);
    if (!ReadFile(h, buf + got, want, &chunk, NULL) || chunk == 0) {
      ok = false;
      break;
    }
    got += chunk;
  }
  CloseHandle(h);
  if (!ok) {
    free(buf);
    return false;
  }
  *data = buf;
  *size = got;
  return true;
}

static unsigned bs_wic_orientation(IWICBitmapFrameDecode *frame) {
  static const WCHAR *const queries[] = {
      L"/app1/ifd/{ushort=274}",
      L"/ifd/{ushort=274}",
      L"System.Photo.Orientation",
  };
  IWICMetadataQueryReader *reader = NULL;
  if (FAILED(frame->lpVtbl->GetMetadataQueryReader(frame, &reader)) || !reader)
    return 1;
  unsigned turn = 1;
  for (size_t i = 0; i < sizeof queries / sizeof queries[0]; i++) {
    PROPVARIANT v;
    PropVariantInit(&v);
    HRESULT hr = reader->lpVtbl->GetMetadataByName(reader, queries[i], &v);
    if (SUCCEEDED(hr) && v.vt == VT_UI2 && v.uiVal >= 1u && v.uiVal <= 8u) {
      turn = v.uiVal;
      PropVariantClear(&v);
      break;
    }
    PropVariantClear(&v);
  }
  bs_com_release(reader);
  return turn;
}

// IWICBitmapFlipRotator applies the flip before the clockwise rotation.
static WICBitmapTransformOptions bs_exif_transform(unsigned turn) {
  switch (turn) {
  case 2: return WICBitmapTransformFlipHorizontal;
  case 3: return WICBitmapTransformRotate180;
  case 4: return WICBitmapTransformFlipVertical;
  case 5: return (WICBitmapTransformOptions)(WICBitmapTransformRotate270 |
                                             WICBitmapTransformFlipHorizontal);
  case 6: return WICBitmapTransformRotate90;
  case 7: return (WICBitmapTransformOptions)(WICBitmapTransformRotate90 |
                                             WICBitmapTransformFlipHorizontal);
  case 8: return WICBitmapTransformRotate270;
  default: return WICBitmapTransformRotate0;
  }
}

static uint8_t *bs_wic_pixels(IWICImagingFactory *f, uint8_t *data, size_t size,
                              unsigned png_turn, const GUID *fmt, uint32_t bpp,
                              uint32_t *out_w, uint32_t *out_h) {
  IWICStream *stream = NULL;
  IWICBitmapDecoder *decoder = NULL;
  IWICBitmapFrameDecode *frame = NULL;
  IWICFormatConverter *conv = NULL;
  IWICBitmapFlipRotator *rot = NULL;
  uint8_t *pixels = NULL;
  if (size > (size_t)MAXDWORD) goto done;
  if (FAILED(f->lpVtbl->CreateStream(f, &stream)) || !stream) goto done;
  if (FAILED(stream->lpVtbl->InitializeFromMemory(stream, data, (DWORD)size)))
    goto done;
  if (FAILED(f->lpVtbl->CreateDecoderFromStream(
          f, (IStream *)stream, NULL, WICDecodeMetadataCacheOnDemand,
          &decoder)) ||
      !decoder)
    goto done;
  if (FAILED(decoder->lpVtbl->GetFrame(decoder, 0, &frame)) || !frame)
    goto done;
  UINT w = 0, h = 0;
  if (FAILED(frame->lpVtbl->GetSize(frame, &w, &h)) || !w || !h ||
      (uint64_t)w * h > BS_IMAGE_MAX_PIXELS)
    goto done;
  unsigned turn = png_turn ? png_turn : bs_wic_orientation(frame);
  if (FAILED(f->lpVtbl->CreateFormatConverter(f, &conv)) || !conv)
    goto done;
  if (FAILED(conv->lpVtbl->Initialize(conv, (IWICBitmapSource *)frame,
                                      fmt,
                                      WICBitmapDitherTypeNone, NULL, 0.0,
                                      WICBitmapPaletteTypeCustom)))
    goto done;
  IWICBitmapSource *src = (IWICBitmapSource *)conv;
  if (turn != 1u) {
    if (FAILED(f->lpVtbl->CreateBitmapFlipRotator(f, &rot)) || !rot) goto done;
    if (FAILED(rot->lpVtbl->Initialize(rot, src, bs_exif_transform(turn))))
      goto done;
    src = (IWICBitmapSource *)rot;
    if (FAILED(src->lpVtbl->GetSize(src, &w, &h)) || !w || !h ||
        (uint64_t)w * h > BS_IMAGE_MAX_PIXELS)
      goto done;
  }
  pixels = malloc((uint64_t)bpp * w * h);
  if (!pixels) goto done;
  if (FAILED(src->lpVtbl->CopyPixels(src, NULL, bpp * w, bpp * w * h, pixels))) {
    free(pixels);
    pixels = NULL;
    goto done;
  }
  *out_w = w;
  *out_h = h;
done:
  // Release all WIC objects before the caller frees the backing memory buffer.
  bs_com_release(rot);
  bs_com_release(conv);
  bs_com_release(frame);
  bs_com_release(decoder);
  bs_com_release(stream);
  return pixels;
}

uint64_t bloodshot_image_open_slice(const uint8_t *path, uint64_t len,
                                       uint64_t *meta, uint64_t cap) {
  if (!path || !len || len >= BS_MEDIA_PATH_MAX ||
      memchr(path, 0, (size_t)len) || !meta || cap < 3)
    return bs_media_error("invalid image path or metadata slice");
  char utf8[BS_MEDIA_PATH_MAX];
  memcpy(utf8, path, (size_t)len);
  utf8[len] = '\0';
  wchar_t wpath[BS_MEDIA_WIDE_MAX];
  if (!bs_media_path_wide(utf8, wpath))
    return bs_media_error("invalid UTF-8 image path");
  uint8_t *file = NULL;
  size_t size = 0;
  if (!bs_read_file(wpath, &file, &size))
    return bs_media_error("expected a regular image up to 128 MiB");
  unsigned png_turn = 0;
  if (bs_is_png(file, size)) {
    png_turn = bs_png_orientation(file, size);
    if (!png_turn || png_turn > 8 ||
        !bs_png_valid(file, size, 0x7FFFFFFFu, BS_IMAGE_MAX_PIXELS)) {
      free(file);
      return bs_media_error("invalid, truncated or oversized PNG");
    }
  } else if (bs_is_jpeg(file, size) &&
             !bs_jpeg_valid(file, size, 0x7FFFFFFFu, BS_IMAGE_MAX_PIXELS)) {
    free(file);
    return bs_media_error("invalid, truncated or oversized JPEG");
  } else if (bs_is_gif(file, size) &&
             !bs_gif_valid(file, size, 0x7FFFFFFFu, BS_IMAGE_MAX_PIXELS)) {
    free(file);
    return bs_media_error("invalid, truncated or oversized GIF");
  } else if (bs_is_tiff(file, size) &&
             !bs_tiff_valid(file, size, 0x7FFFFFFFu, BS_IMAGE_MAX_PIXELS)) {
    free(file);
    return bs_media_error("invalid, truncated or oversized TIFF");
  }
  IWICImagingFactory *f = bs_wic();
  if (!f) {
    free(file);
    return bs_media_error("cannot start the Windows Imaging Component");
  }
  uint32_t w = 0, h = 0;
  uint8_t *pixels = bs_wic_pixels(f, file, size, png_turn, &bs_wic_fmt_rgba, 4u, &w, &h);
  free(file);
  if (!pixels) return bs_media_error("invalid, truncated or oversized image");
  return store(pixels, w, h, meta);
}

// WIC's IWICFormatConverter does not run IWICColorTransform, so samples are already raw.
uint64_t bloodshot_image_open_raw_slice(const uint8_t *path, uint64_t len,
                                        uint64_t *meta, uint64_t cap) {
  return bloodshot_image_open_slice(path, len, meta, cap);
}

// Decode a PNG (8- or 16-bit, preserving alpha) or JPEG into associated
// linear-sRGB RGBA16F with EXIF orientation applied. Caller frees *out_px.
bool bs_image_decode_linear_rgba16f(const char *path, BsHalf **out_px,
                                    uint32_t *out_w, uint32_t *out_h,
                                    char *err, size_t cap) {
  if (!path || !out_px || !out_w || !out_h) {
    bs_err_set(err, cap, "invalid image decode arguments");
    return false;
  }
  wchar_t wpath[BS_MEDIA_WIDE_MAX];
  if (!bs_media_path_wide(path, wpath)) {
    bs_err_set(err, cap, "invalid UTF-8 image path");
    return false;
  }
  uint8_t *file = NULL;
  size_t size = 0;
  if (!bs_read_file(wpath, &file, &size)) {
    bs_err_set(err, cap, "expected a regular image up to 128 MiB");
    return false;
  }
  float exponent = 0.0f;
  unsigned png_turn = 0;
  if (bs_is_png(file, size)) {
    png_turn = bs_png_orientation(file, size);
    if (!png_turn || png_turn > 8 ||
        !bs_png_valid(file, size, 16384u, BS_IMAGE_MAX_PIXELS)) {
      free(file);
      bs_err_set(err, cap, "invalid, truncated or oversized PNG");
      return false;
    }
    exponent = bs_png_inverse_gamma(file, size);
  } else if (!bs_is_jpeg(file, size) ||
             !bs_jpeg_valid(file, size, 16384u, BS_IMAGE_MAX_PIXELS)) {
    free(file);
    bs_err_set(err, cap, "invalid, truncated or unsupported PNG or JPEG frame");
    return false;
  }
  IWICImagingFactory *f = bs_wic();
  uint32_t w = 0, h = 0;
  uint8_t *raw = f ? bs_wic_pixels(f, file, size, png_turn, &bs_wic_fmt_rgba64, 8u, &w, &h) : NULL;
  free(file);
  if (!raw) {
    bs_err_set(err, cap, f ? "invalid, truncated or oversized PNG or JPEG"
                           : "cannot start the Windows Imaging Component");
    return false;
  }
  const size_t n = (size_t)w * h;
  BsHalf *out = malloc(n * 4u * sizeof(BsHalf));
  if (!out) { free(raw); bs_err_set(err, cap, "out of memory"); return false; }
  const uint16_t *src = (const uint16_t *)raw;
  for (size_t i = 0; i < n; i++) {
    const float a = (float)src[i * 4u + 3u] * (1.0f / 65535.0f);
    for (unsigned c = 0; c < 3; c++) {
      const float v = (float)src[i * 4u + c] / 65535.0f;
      out[i * 4u + c] = bs_half_from_float((exponent ? powf(v, exponent) : bs_srgb_to_lin(v)) * a);
    }
    out[i * 4u + 3u] = bs_half_from_float(a);
  }
  free(raw);
  *out_px = out;
  *out_w = w;
  *out_h = h;
  return true;
}

// ── SF Symbol stand-ins from the native icon fonts ────────────────────────────────────────
typedef struct BsIconGlyph {
  const WCHAR *family;
  WCHAR ch;
} BsIconGlyph;

typedef struct BsSymbolEntry {
  const char *name;
  WCHAR pua;      // Segoe Fluent Icons / Segoe MDL2 Assets codepoint
  WCHAR fallback; // Optional Unicode fallback in Segoe UI Symbol / Segoe UI
} BsSymbolEntry;

// Every PUA codepoint is present in Segoe Fluent Icons (SegoeIcons.ttf).
static const BsSymbolEntry bs_symbols[] = {
    {"checkmark", 0xE73Eu, 0x2713u},
    {"checkmark.circle", 0xE930u, 0x2713u},
    {"checkmark.circle.fill", 0xEC61u, 0x2713u},
    {"bolt", 0xE945u, 0x26A1u},
    {"bolt.fill", 0xE945u, 0x26A1u},
    {"star", 0xE734u, 0x2606u},
    {"star.fill", 0xE735u, 0x2605u},
    {"drop", 0xEB42u, 0},
    {"drop.fill", 0xEB42u, 0},
    {"heart", 0xEB51u, 0x2661u},
    {"heart.fill", 0xEB52u, 0x2665u},
    {"play", 0xE768u, 0x25B7u},
    {"play.fill", 0xF5B0u, 0x25B6u},
    {"pause", 0xE769u, 0},
    {"pause.fill", 0xF8AEu, 0},
    {"stop", 0xE71Au, 0x25A1u},
    {"stop.fill", 0xE73Bu, 0x25A0u},
    {"backward.fill", 0xE627u, 0x23EAu},
    {"forward.fill", 0xE628u, 0x23E9u},
    {"repeat", 0xE8EEu, 0},
    {"shuffle", 0xE8B1u, 0},
    {"xmark", 0xE711u, 0x00D7u},
    {"xmark.circle", 0xEA39u, 0x00D7u},
    {"xmark.circle.fill", 0xEB90u, 0x00D7u},
    {"plus", 0xE710u, L'+'},
    {"plus.circle", 0xECC8u, L'+'},
    {"minus", 0xE738u, 0x2212u},
    {"minus.circle", 0xECC9u, 0x2212u},
    {"circle", 0xEA3Au, 0x25CBu},
    {"circle.fill", 0xEA3Bu, 0x25CFu},
    {"arrow.up", 0xE74Au, 0x2191u},
    {"arrow.down", 0xE74Bu, 0x2193u},
    {"arrow.left", 0xE72Bu, 0x2190u},
    {"arrow.right", 0xE72Au, 0x2192u},
    {"arrow.clockwise", 0xE72Cu, 0x21BBu},
    {"arrow.counterclockwise", 0xE777u, 0x21BAu},
    {"arrow.down.circle", 0xE896u, 0x2193u},
    {"square.and.arrow.up", 0xE72Du, 0x2191u},
    {"square.and.arrow.down", 0xE896u, 0x2193u},
    {"chevron.up", 0xE70Eu, 0x25B4u},
    {"chevron.down", 0xE70Du, 0x25BEu},
    {"chevron.left", 0xE76Bu, 0x25C2u},
    {"chevron.right", 0xE76Cu, 0x25B8u},
    {"curlybraces", 0xE943u, 0},
    {"terminal", 0xE756u, 0},
    {"terminal.fill", 0xE756u, 0},
    {"scope", 0xF272u, 0x2316u},
    {"magnifyingglass", 0xE721u, 0},
    {"gear", 0xE713u, 0x2699u},
    {"gearshape", 0xE713u, 0x2699u},
    {"gearshape.fill", 0xF8B0u, 0x2699u},
    {"slider.horizontal.3", 0xE9E9u, 0},
    {"trash", 0xE74Du, 0},
    {"trash.fill", 0xE74Du, 0},
    {"pencil", 0xE70Fu, 0x270Eu},
    {"square.and.pencil", 0xE70Fu, 0x270Eu},
    {"folder", 0xE8B7u, 0},
    {"folder.fill", 0xE8D5u, 0},
    {"doc", 0xE8A5u, 0},
    {"doc.fill", 0xE8A5u, 0},
    {"doc.text", 0xE8A5u, 0},
    {"doc.on.doc", 0xE8C8u, 0},
    {"paperplane", 0xE724u, 0},
    {"paperplane.fill", 0xE725u, 0},
    {"envelope", 0xE715u, 0x2709u},
    {"envelope.fill", 0xE715u, 0x2709u},
    {"message", 0xE8BDu, 0},
    {"message.fill", 0xE8BDu, 0},
    {"bell", 0xEA8Fu, 0},
    {"bell.fill", 0xEA8Fu, 0},
    {"pin", 0xE718u, 0},
    {"pin.fill", 0xE841u, 0},
    {"info.circle", 0xE946u, 0x2139u},
    {"info.circle.fill", 0xF167u, 0x2139u},
    {"questionmark", 0xE897u, L'?'},
    {"questionmark.circle", 0xE9CEu, L'?'},
    {"exclamationmark.triangle", 0xE7BAu, 0x26A0u},
    {"exclamationmark.triangle.fill", 0xE814u, 0x26A0u},
    {"ellipsis", 0xE712u, 0x2026u},
    {"line.3.horizontal", 0xE700u, 0x2261u},
    {"lock", 0xE72Eu, 0},
    {"lock.fill", 0xE72Eu, 0},
    {"lock.open", 0xE785u, 0},
    {"shield", 0xEA18u, 0},
    {"eye", 0xE7B3u, 0},
    {"eye.slash", 0xED1Au, 0},
    {"link", 0xE71Bu, 0},
    {"paperclip", 0xE723u, 0},
    {"globe", 0xE774u, 0},
    {"clock", 0xE823u, 0},
    {"calendar", 0xE787u, 0},
    {"person", 0xE77Bu, 0},
    {"person.fill", 0xEA8Cu, 0},
    {"house", 0xE80Fu, 0},
    {"house.fill", 0xEA8Au, 0},
    {"tray", 0xEC59u, 0},
    {"mic", 0xE720u, 0},
    {"mic.fill", 0xE720u, 0},
    {"speaker.wave.2", 0xE767u, 0},
    {"speaker.slash", 0xE74Fu, 0},
    {"camera", 0xE722u, 0},
    {"video", 0xE714u, 0},
    {"video.fill", 0xEA0Cu, 0},
    {"photo", 0xEB9Fu, 0},
    {"film", 0xE8B2u, 0},
    {"music.note", 0xE8D6u, 0x266Au},
    {"sun.max", 0xE706u, 0x2600u},
    {"moon", 0xE708u, 0x263Eu},
    {"cloud", 0xE753u, 0x2601u},
    {"wifi", 0xE701u, 0},
    {"cpu", 0xE950u, 0},
    {"keyboard", 0xE765u, 0x2328u},
    {"flag", 0xE7C1u, 0x2691u},
    {"tag", 0xE8ECu, 0},
    {"square.stack.3d.up", 0xE81Eu, 0},
};

static void bs_dilate_alpha(uint8_t *a, int side, int r) {
  if (r <= 0) return;
  uint8_t *tmp = malloc((size_t)side * side);
  if (!tmp) return;
  for (int y = 0; y < side; y++) {
    uint8_t *row = a + (size_t)y * side;
    uint8_t *dst = tmp + (size_t)y * side;
    for (int x = 0; x < side; x++) {
      uint8_t m = 0;
      int lo = x - r < 0 ? 0 : x - r;
      int hi = x + r >= side ? side - 1 : x + r;
      for (int k = lo; k <= hi; k++)
        if (row[k] > m) m = row[k];
      dst[x] = m;
    }
  }
  for (int x = 0; x < side; x++)
    for (int y = 0; y < side; y++) {
      uint8_t m = 0;
      int lo = y - r < 0 ? 0 : y - r;
      int hi = y + r >= side ? side - 1 : y + r;
      for (int k = lo; k <= hi; k++) {
        uint8_t v = tmp[(size_t)k * side + x];
        if (v > m) m = v;
      }
      a[(size_t)y * side + x] = m;
    }
  free(tmp);
}

static uint8_t *bs_icon_alpha(const BsIconGlyph *list, size_t list_len, int side,
                              int weight) {
  BITMAPINFO bmi;
  memset(&bmi, 0, sizeof(bmi));
  bmi.bmiHeader.biSize = sizeof(BITMAPINFOHEADER);
  bmi.bmiHeader.biWidth = side;
  bmi.bmiHeader.biHeight = -side;
  bmi.bmiHeader.biPlanes = 1;
  bmi.bmiHeader.biBitCount = 32;
  bmi.bmiHeader.biCompression = BI_RGB;
  void *bits = NULL;
  HBITMAP bmp = CreateDIBSection(NULL, &bmi, DIB_RGB_COLORS, &bits, NULL, 0);
  if (!bmp || !bits) {
    if (bmp) DeleteObject(bmp);
    return NULL;
  }
  memset(bits, 0, (size_t)side * side * 4u);
  HDC dc = CreateCompatibleDC(NULL);
  if (!dc) {
    DeleteObject(bmp);
    return NULL;
  }
  HGDIOBJ old = SelectObject(dc, bmp);
  int lf_weight = 100 + weight * 100;
  if (lf_weight > 900) lf_weight = 900;
  int height = (int)lroundf((float)side * 0.96f);
  if (height < 1) height = 1;
  HFONT font = NULL;
  HGDIOBJ prev_font = NULL;
  WCHAR ch = 0;
  for (size_t i = 0; i < list_len; i++) {
    HFONT f = CreateFontW(-height, 0, 0, 0, lf_weight, FALSE, FALSE, FALSE,
                          DEFAULT_CHARSET, OUT_TT_PRECIS, CLIP_DEFAULT_PRECIS,
                          ANTIALIASED_QUALITY, DEFAULT_PITCH, list[i].family);
    if (!f) continue;
    HGDIOBJ prev = SelectObject(dc, f);
    WORD gid = 0;
    bool has = GetGlyphIndicesW(dc, &list[i].ch, 1, &gid,
                                GGI_MARK_NONEXISTING_GLYPHS) != GDI_ERROR &&
               gid != 0xFFFFu && gid != 0u;
    if (has) {
      font = f;
      prev_font = prev;
      ch = list[i].ch;
      break;
    }
    SelectObject(dc, prev);
    DeleteObject(f);
  }
  if (font) {
    SetBkMode(dc, TRANSPARENT);
    SetTextColor(dc, RGB(255, 255, 255));
    SIZE ext;
    memset(&ext, 0, sizeof(ext));
    GetTextExtentPoint32W(dc, &ch, 1, &ext);
    int x = (side - (int)ext.cx) / 2;
    int y = (side - (int)ext.cy) / 2;
    TextOutW(dc, x < 0 ? 0 : x, y < 0 ? 0 : y, &ch, 1);
    GdiFlush();
    SelectObject(dc, prev_font);
    DeleteObject(font);
  }
  SelectObject(dc, old);
  uint8_t *alpha = malloc((size_t)side * side);
  if (alpha) {
    const uint8_t *px = bits;
    for (int i = 0; i < side * side; i++) {
      uint8_t b = px[(size_t)i * 4 + 0], g = px[(size_t)i * 4 + 1],
              r = px[(size_t)i * 4 + 2];
      uint8_t m = r > g ? r : g;
      alpha[i] = m > b ? m : b;
    }
    // Segoe Fluent Icons is drawn at Regular (weight 3); dilate only heavier
    // weights so negative-space cutouts in filled badges stay crisp at Regular.
    int extra = weight > 3 ? weight - 3 : 0;
    bs_dilate_alpha(alpha, side, (int)lroundf((float)side * 0.011f * extra));
  }
  DeleteDC(dc);
  DeleteObject(bmp);
  return alpha;
}

uint64_t bloodshot_sfsymbol_open_slice(const uint8_t *name, uint64_t len,
                                          const float *p, uint64_t n,
                                          uint64_t *meta, uint64_t cap) {
  if (!name || !len || !p || n < 7 || !meta || cap < 3)
    return bs_media_error("invalid SF Symbol name, parameter or metadata slice");
  const BsSymbolEntry *entry = NULL;
  for (size_t i = 0; i < sizeof bs_symbols / sizeof bs_symbols[0]; i++) {
    size_t slen = strlen(bs_symbols[i].name);
    if (slen == len && !memcmp(name, bs_symbols[i].name, slen)) {
      entry = &bs_symbols[i];
      break;
    }
  }
  if (!entry) return bs_media_error("symbol has no Windows equivalent");
  for (int i = 0; i < 7; i++)
    if (!isfinite(p[i])) return bs_media_error("non-finite SF Symbol parameter");
  BsIconGlyph list[4];
  size_t list_len = 0;
  list[list_len++] = (BsIconGlyph){L"Segoe Fluent Icons", entry->pua};
  list[list_len++] = (BsIconGlyph){L"Segoe MDL2 Assets", entry->pua};
  if (entry->fallback) {
    list[list_len++] = (BsIconGlyph){L"Segoe UI Symbol", entry->fallback};
    list[list_len++] = (BsIconGlyph){L"Segoe UI", entry->fallback};
  }
  int side = (int)lroundf(fminf(512.0f, fmaxf(4.0f, p[0])) *
                          fminf(8.0f, fmaxf(1.0f, p[2])));
  if (side < 1) side = 1;
  int weight = (int)lroundf(fminf(8.0f, fmaxf(0.0f, p[1])));
  uint8_t *alpha = bs_icon_alpha(list, list_len, side, weight);
  if (!alpha) return bs_media_error("cannot rasterise symbol");
  uint64_t ink = 0;
  for (int i = 0; i < side * side; i++)
    ink += alpha[i];
  if (!ink) {
    free(alpha);
    return bs_media_error("symbol has no Windows equivalent");
  }
  uint8_t *pixels = malloc((size_t)side * side * 4u);
  if (!pixels) {
    free(alpha);
    return bs_media_error("out of memory rasterising symbol");
  }
  uint8_t tint[4];
  for (int i = 0; i < 4; i++)
    tint[i] = (uint8_t)lroundf(255.0f * fminf(1.0f, fmaxf(0.0f, p[i + 3])));
  for (int i = 0; i < side * side; i++) {
    uint8_t *q = pixels + (size_t)i * 4;
    q[0] = tint[0];
    q[1] = tint[1];
    q[2] = tint[2];
    q[3] = (uint8_t)((alpha[i] * tint[3] + 127u) / 255u);
  }
  free(alpha);
  return store(pixels, (uint32_t)side, (uint32_t)side, meta);
}

uint64_t bloodshot_image_copy_slice(uint64_t id, uint8_t *out, uint64_t cap) {
  unsigned i = (unsigned)(id % BS_IMAGE_SLOTS);
  if (!id || !out || images[i].id != id) return 0;
  size_t n = cap < images[i].len ? (size_t)cap : (size_t)images[i].len;
  memcpy(out, images[i].data, n);
  return n;
}

void bloodshot_image_close(uint64_t id) {
  unsigned i = (unsigned)(id % BS_IMAGE_SLOTS);
  if (images[i].id == id) {
    free(images[i].data);
    images[i].data = NULL;
    images[i].id = 0;
  }
}

#include "png_write.h"

// Writes premultiplied BGRA8 (is_bgra == 1, unpremultiplied in linear light) or
// straight-alpha RGBA8 (is_bgra == 0) directly as a straight-alpha sRGB PNG,
// bypassing pkg/ui's D3D12 screenshot writer (which omits unpremultiplication).
// Returns 1 on success, 0 on invalid input or write failure.
uint64_t bloodshot_image_write_png_slice(
    const uint8_t *path_ptr, uint64_t path_len,
    const uint8_t *px_ptr, uint64_t px_len,
    uint64_t width, uint64_t height,
    uint32_t is_bgra) {
  if (!path_ptr || !path_len || path_len >= BS_MEDIA_PATH_MAX ||
      memchr(path_ptr, 0, (size_t)path_len))
    return 0;
  if (!px_ptr || !width || !height || width > 0x7FFFFFFFu ||
      height > 0x7FFFFFFFu || is_bgra > 1u)
    return 0;
  if (width > (uint64_t)(SIZE_MAX / 4u) ||
      height > (uint64_t)(SIZE_MAX / (size_t)(width * 4u)) ||
      px_len < width * height * 4u)
    return 0;
  char utf8[BS_MEDIA_PATH_MAX];
  memcpy(utf8, path_ptr, (size_t)path_len);
  utf8[path_len] = '\0';
  return win_png_pixels(utf8, px_ptr, (uint32_t)width, (uint32_t)height,
                        is_bgra != 0u)
             ? 1u
             : 0u;
}

uint64_t bloodshot_encoder_sha256(uint64_t handle, const uint8_t *bgra,
                                     uint64_t length, uint8_t *hex,
                                     uint64_t capacity) {
  if (handle || !bgra || !length || !hex || capacity < 64) return 0;
  char digest[65];
  bs_linux_sha256_hex(bgra, (size_t)length, digest);
  memcpy(hex, digest, 64);
  return 1;
}
