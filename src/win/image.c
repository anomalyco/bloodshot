// Windows image and SF Symbol decode for bloodshot (src/win/image.c).
//
// Native WIC replaces the Linux host's libpng/libexif path and ImageIO's system symbols:
//   - image_open_slice decodes any WIC codec still (PNG, JPEG, BMP, GIF, TIFF, HEIF/WebP when the
//     OS codec is installed) into straight-alpha sRGB RGBA8, applies the PNG eXIf orientation, and
//     caps the file at 128 MiB / 32 Mpx exactly as the Linux host does.
//   - sfsymbol_open_slice rasterises the two names the films use ("checkmark", "bolt.fill") from
//     Segoe Fluent Icons / Segoe MDL2 Assets, falling back to Segoe UI Symbol, into the same
//     straight-alpha, flat-tinted square bitmap (side = pt * px_per_pt), with the weight index
//     widening the ink by the Linux host's stroke rule.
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
#define INITGUID
#include <windows.h>
#include <wincodec.h>
#include <math.h>
#include <stdbool.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>
#include <wchar.h>

#include "media_shared.h"
#include "../linux/linear_seq.h"

_Thread_local BsMediaErrorSlot bs_media_error_slot;

#define BS_IMAGE_SLOTS 64u
#define BS_IMAGE_MAX_BYTES (128ull * 1024ull * 1024ull)
#define BS_IMAGE_MAX_PIXELS 33554432ull
#define BS_PATH_CAP 4096u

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

// ── PNG eXIf orientation (1..8), as libexif reports it to the Linux host ──────────────────
static uint32_t bs_be32(const uint8_t *p) {
  return ((uint32_t)p[0] << 24) | ((uint32_t)p[1] << 16) | ((uint32_t)p[2] << 8) |
         p[3];
}
static uint16_t bs_tiff16(const uint8_t *p, bool le) {
  return le ? (uint16_t)(p[0] | (p[1] << 8)) : (uint16_t)((p[0] << 8) | p[1]);
}
static uint32_t bs_tiff32(const uint8_t *p, bool le) {
  return le ? ((uint32_t)p[0] | ((uint32_t)p[1] << 8) | ((uint32_t)p[2] << 16) |
               ((uint32_t)p[3] << 24))
            : bs_be32(p);
}
static unsigned bs_tiff_orientation(const uint8_t *t, size_t n) {
  if (n < 8) return 0;
  bool le;
  if (t[0] == 'I' && t[1] == 'I')
    le = true;
  else if (t[0] == 'M' && t[1] == 'M')
    le = false;
  else
    return 0;
  if (bs_tiff16(t + 2, le) != 42u) return 0;
  uint32_t ifd = bs_tiff32(t + 4, le);
  if ((size_t)ifd + 2u > n) return 0;
  uint16_t count = bs_tiff16(t + ifd, le);
  size_t at = (size_t)ifd + 2u;
  for (uint16_t i = 0; i < count && at + 12u <= n; i++, at += 12u) {
    uint16_t tag = bs_tiff16(t + at, le);
    if (tag != 0x0112u) continue;
    uint16_t type = bs_tiff16(t + at + 2u, le);
    uint32_t num = bs_tiff32(t + at + 4u, le);
    if (type != 3u || num != 1u) return 0;
    uint16_t v = bs_tiff16(t + at + 8u, le);
    return (v >= 1u && v <= 8u) ? v : 0u;
  }
  return 0;
}
static unsigned bs_png_orientation(const uint8_t *d, size_t n) {
  static const uint8_t sig[8] = {137, 80, 78, 71, 13, 10, 26, 10};
  if (n < 8 || memcmp(d, sig, 8)) return 1; // not PNG: let WIC identify it
  if (n < 20) return 0;                     // truncated header, as libpng rejects
  unsigned result = 1;
  for (size_t pos = 8; pos + 12 <= n;) {
    uint32_t len = bs_be32(d + pos);
    if (len > n - pos - 12u) return 0;
    const uint8_t *tag = d + pos + 4;
    if (!memcmp(tag, "eXIf", 4) && len <= 65535u) {
      unsigned o = bs_tiff_orientation(tag + 4, len);
      result = o ? o : 1;
    } else if (!memcmp(tag, "IEND", 4)) {
      return len ? 0 : result;
    }
    pos += 12u + len;
  }
  return 0; // no IEND: a truncated PNG, never a silent upright decode
}

// ── WIC ───────────────────────────────────────────────────────────────────────────────────
static _Thread_local IWICImagingFactory *bs_wic_factory;

static IWICImagingFactory *bs_wic(void) {
  if (bs_wic_factory) return bs_wic_factory;
  HRESULT hr = CoInitializeEx(NULL, COINIT_APARTMENTTHREADED);
  if (FAILED(hr) && hr != (HRESULT)0x80010106L /* RPC_E_CHANGED_MODE */)
    return NULL;
  hr = CoCreateInstance(&CLSID_WICImagingFactory, NULL, CLSCTX_INPROC_SERVER,
                        &IID_IWICImagingFactory, (void **)&bs_wic_factory);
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
  DWORD attrs = GetFileAttributesW(path);
  if (attrs == INVALID_FILE_ATTRIBUTES || (attrs & FILE_ATTRIBUTE_DIRECTORY))
    return false;
  HANDLE h = CreateFileW(path, GENERIC_READ, FILE_SHARE_READ | FILE_SHARE_WRITE,
                         NULL, OPEN_EXISTING, FILE_ATTRIBUTE_NORMAL, NULL);
  if (h == INVALID_HANDLE_VALUE) return false;
  LARGE_INTEGER sz;
  bool ok = GetFileSizeEx(h, &sz) && sz.QuadPart > 0 &&
            (uint64_t)sz.QuadPart <= BS_IMAGE_MAX_BYTES;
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

static uint8_t *bs_wic_pixels(IWICImagingFactory *f, const WCHAR *path,
                              uint32_t *out_w, uint32_t *out_h) {
  IWICBitmapDecoder *decoder = NULL;
  IWICBitmapFrameDecode *frame = NULL;
  IWICFormatConverter *conv = NULL;
  uint8_t *pixels = NULL;
  if (FAILED(f->lpVtbl->CreateDecoderFromFilename(
          f, path, NULL, GENERIC_READ, WICDecodeMetadataCacheOnDemand, &decoder)) ||
      !decoder)
    goto done;
  if (FAILED(decoder->lpVtbl->GetFrame(decoder, 0, &frame)) || !frame)
    goto done;
  UINT w = 0, h = 0;
  if (FAILED(frame->lpVtbl->GetSize(frame, &w, &h)) || !w || !h ||
      (uint64_t)w * h > BS_IMAGE_MAX_PIXELS)
    goto done;
  if (FAILED(f->lpVtbl->CreateFormatConverter(f, &conv)) || !conv)
    goto done;
  if (FAILED(conv->lpVtbl->Initialize(conv, (IWICBitmapSource *)frame,
                                      &GUID_WICPixelFormat32bppRGBA,
                                      WICBitmapDitherTypeNone, NULL, 0.0,
                                      WICBitmapPaletteTypeCustom)))
    goto done;
  pixels = malloc(4ull * w * h);
  if (!pixels) goto done;
  if (FAILED(conv->lpVtbl->CopyPixels(conv, NULL, 4u * w, 4u * w * h, pixels))) {
    free(pixels);
    pixels = NULL;
    goto done;
  }
  *out_w = w;
  *out_h = h;
done:
  bs_com_release(conv);
  bs_com_release(frame);
  bs_com_release(decoder);
  return pixels;
}

uint64_t bloodshot_image_open_slice(const uint8_t *path, uint64_t len,
                                       uint64_t *meta, uint64_t cap) {
  if (!path || !len || len >= BS_PATH_CAP || memchr(path, 0, (size_t)len) ||
      !meta || cap < 3)
    return 0;
  WCHAR wpath[BS_PATH_CAP];
  int n = MultiByteToWideChar(CP_UTF8, MB_ERR_INVALID_CHARS, (const char *)path,
                              (int)len, wpath, BS_PATH_CAP - 1);
  if (n <= 0) return 0;
  wpath[n] = 0;
  uint8_t *file = NULL;
  size_t size = 0;
  if (!bs_read_file(wpath, &file, &size))
    return bs_media_error("expected a regular image up to 128 MiB");
  unsigned turn = bs_png_orientation(file, size);
  free(file);
  if (!turn || turn > 8) return bs_media_error("invalid, truncated or oversized PNG");
  IWICImagingFactory *f = bs_wic();
  if (!f) return bs_media_error("cannot start the Windows Imaging Component");
  uint32_t w = 0, h = 0;
  uint8_t *pixels = bs_wic_pixels(f, wpath, &w, &h);
  if (!pixels) return bs_media_error("invalid, truncated or oversized image");
  uint8_t *rot = NULL;
  if (turn != 1) {
    rot = malloc(4ull * w * h);
    if (!rot) {
      free(pixels);
      return bs_media_error("out of memory rotating image");
    }
    for (uint32_t y = 0; y < h; y++)
      for (uint32_t x = 0; x < w; x++) {
        uint32_t a =
            turn == 2 || turn == 3 || turn == 7 || turn == 8 ? w - 1 - x : x;
        uint32_t b =
            turn == 3 || turn == 4 || turn == 6 || turn == 7 ? h - 1 - y : y;
        size_t i = turn < 5 ? (size_t)b * w + a : (size_t)a * h + b;
        memcpy(rot + 4 * i, pixels + 4 * ((size_t)y * w + x), 4);
      }
    free(pixels);
    pixels = rot;
  }
  return store(pixels, turn < 5 ? w : h, turn < 5 ? h : w, meta);
}

uint64_t bloodshot_image_open16_slice(const uint8_t *path, uint64_t len,
                                       uint32_t want_channels, uint64_t *meta,
                                       uint64_t cap) {
  (void)path;
  (void)len;
  (void)want_channels;
  (void)meta;
  (void)cap;
  return bs_media_error("16-bit PNG decode is not yet implemented on Windows");
}

// ── SF Symbol stand-ins from the native icon fonts ────────────────────────────────────────
typedef struct BsIconGlyph {
  const WCHAR *family;
  WCHAR ch;
} BsIconGlyph;

static const BsIconGlyph bs_checkmark[] = {
    {L"Segoe Fluent Icons", 0xE73Eu},
    {L"Segoe MDL2 Assets", 0xE73Eu},
    {L"Segoe UI Symbol", 0x2713u},
    {L"Segoe UI", 0x2713u},
};
static const BsIconGlyph bs_bolt[] = {
    {L"Segoe Fluent Icons", 0xE945u},
    {L"Segoe MDL2 Assets", 0xE945u},
    {L"Segoe UI Symbol", 0x26A1u},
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
               gid != 0xFFFFu;
    if (has) {
      font = f;
      ch = list[i].ch;
      (void)prev;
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
    SelectObject(dc, old);
    DeleteObject(font);
  }
  uint8_t *alpha = malloc((size_t)side * side);
  if (alpha) {
    const uint8_t *px = bits;
    for (int i = 0; i < side * side; i++) {
      uint8_t b = px[(size_t)i * 4 + 0], g = px[(size_t)i * 4 + 1],
              r = px[(size_t)i * 4 + 2];
      uint8_t m = r > g ? r : g;
      alpha[i] = m > b ? m : b;
    }
    bs_dilate_alpha(alpha, side, (int)lroundf((float)side * 0.007f * weight));
  }
  DeleteDC(dc);
  DeleteObject(bmp);
  return alpha;
}

uint64_t bloodshot_sfsymbol_open_slice(const uint8_t *name, uint64_t len,
                                          const float *p, uint64_t n,
                                          uint64_t *meta, uint64_t cap) {
  if (!name || !p || n < 7 || !meta || cap < 3) return 0;
  const BsIconGlyph *list = NULL;
  size_t list_len = 0;
  if (len == 9 && !memcmp(name, "checkmark", 9)) {
    list = bs_checkmark;
    list_len = sizeof bs_checkmark / sizeof bs_checkmark[0];
  } else if (len == 9 && !memcmp(name, "bolt.fill", 9)) {
    list = bs_bolt;
    list_len = sizeof bs_bolt / sizeof bs_bolt[0];
  } else {
    return bs_media_error("symbol has no Windows equivalent");
  }
  for (int i = 0; i < 7; i++)
    if (!isfinite(p[i])) return 0;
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

uint64_t bloodshot_encoder_sha256(uint64_t handle, const uint8_t *bgra,
                                     uint64_t length, uint8_t *hex,
                                     uint64_t capacity) {
  if (handle || !bgra || !length || !hex || capacity < 64) return 0;
  char digest[65];
  bs_linux_sha256_hex(bgra, (size_t)length, digest);
  memcpy(hex, digest, 64);
  return 1;
}
