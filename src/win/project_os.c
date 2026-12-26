// Windows bridge for the `bloodshot project` CLI: pinned-directory filesystem
// ops (project_fs.h), overlapped named-pipe and AF_UNIX IPC, subprocess and
// pipeline execution (project_proc.h), WIC BGRA-to-JPEG encoding, and -1 stubs
// for the remaining macOS-only CoreText/ICU/CoreGraphics calls.
//
// Exports only bloodshot_* symbols. Do not define INITGUID here: src/win/image.c
// owns WIC GUID definitions, so local static const GUIDs prevent duplicates.
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <winsock2.h>
#include <ws2tcpip.h>
#include <afunix.h>
#include <windows.h>
#include <objbase.h>
#include <wincodec.h>
#include <math.h>
#include <stdint.h>

#include "project_fs.h"
#include "project_proc.h"

// macOS-only CoreText / ICU / CoreGraphics stubs (-1).
int64_t bloodshot_project_fonts_list(uint8_t *out, uint64_t cap) {
  (void)out; (void)cap; return -1;
}
int64_t bloodshot_project_font_lookup(const uint8_t *ps, uint64_t ps_n, uint8_t *out,
                                      uint64_t cap) {
  (void)ps; (void)ps_n; (void)out; (void)cap; return -1;
}
int64_t bloodshot_project_font_data_ps(const uint8_t *d, uint64_t dn, uint8_t *out, uint64_t cap) {
  (void)d; (void)dn; (void)out; (void)cap; return -1;
}
int32_t bloodshot_project_font_check_fallback(uint32_t mono, double size, const uint8_t *t,
                                              uint64_t tn) {
  (void)mono; (void)size; (void)t; (void)tn; return -1;
}
int64_t bloodshot_project_ubrk(uint32_t kind, const uint8_t *t, uint64_t tn, uint32_t *out,
                               uint64_t cap) {
  (void)kind; (void)t; (void)tn; (void)out; (void)cap; return -1;
}
int32_t bloodshot_project_unicode_prop(uint32_t cp) { (void)cp; return -1; }
int64_t bloodshot_project_icc_709(uint8_t *out, uint64_t cap) { (void)out; (void)cap; return -1; }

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

int64_t bloodshot_project_bgra_jpeg(const uint8_t *bgra, uint64_t bgra_n, uint32_t width,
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

// Winsock2 one-time init and AF_UNIX non-blocking connect.
static int32_t bs_proj_wsaerr(int e) {
  switch (e) {
    case ERROR_FILE_NOT_FOUND: case ERROR_PATH_NOT_FOUND: return BS_PERR_NOENT;
    case WSAEADDRINUSE: return BS_PERR_EXIST;
    case WSAELOOP: return BS_PERR_LOOP;
    case WSAEACCES: return BS_PERR_ACCES;
    case WSAEAFNOSUPPORT: case WSAEPROTONOSUPPORT:
    case WSAESOCKTNOSUPPORT: case WSAEOPNOTSUPP: return BS_PERR_NOSYS;
    case WSAEINVAL: case WSAENAMETOOLONG: case WSAENOTSOCK:
    case WSAEBADF: case WSAEFAULT: return BS_PERR_INVAL;
    case WSAECONNREFUSED: return BS_PERR_CONNREFUSED;
    case WSAECONNRESET: case WSAECONNABORTED: case WSAESHUTDOWN:
    case WSAENOTCONN: case WSAENETRESET: return BS_PERR_PIPE;
    case WSAEWOULDBLOCK: case WSAEINPROGRESS: case WSAEALREADY: return BS_PERR_AGAIN;
    default: return (e > 0 && e <= 0x3FFFFFFF) ? (int32_t)(-2000 - e) : -2000;
  }
}

static INIT_ONCE bs_proj_wsa_once = INIT_ONCE_STATIC_INIT;

static BOOL CALLBACK bs_proj_wsa_init(PINIT_ONCE once, PVOID param, PVOID *ctx) {
  (void)once; (void)param; (void)ctx;
  WSADATA wsa;
  return WSAStartup(MAKEWORD(2, 2), &wsa) == 0 ? TRUE : FALSE;
}

static int32_t bs_proj_sock_wait(SOCKET s, SHORT events, int32_t timeout_ms, uint64_t deadline) {
  for (;;) {
    int wms = timeout_ms < 0 ? -1 : (int)bs_proj_wait_left(timeout_ms, deadline);
    WSAPOLLFD pfd = {.fd = s, .events = events, .revents = 0};
    int rc = WSAPoll(&pfd, 1u, wms);
    if (rc > 0) return (pfd.revents & POLLNVAL) ? BS_PERR_INVAL : 0;
    if (rc == 0) return -1;
    int e = WSAGetLastError();
    if (e != WSAEINTR) return bs_proj_wsaerr(e);
    if (timeout_ms >= 0 && bs_proj_now_ms() >= deadline) return -1;
  }
}

static int64_t bs_proj_unix_connect(const uint8_t *path, uint64_t n, int32_t timeout_ms) {
  if (!path || n == 0 || n > 1024u || memchr(path, 0, (size_t)n) != NULL) return BS_PERR_INVAL;
  if (!InitOnceExecuteOnce(&bs_proj_wsa_once, bs_proj_wsa_init, NULL, NULL)) return BS_PERR_NOSYS;

  SOCKADDR_UN addr = {0};
  addr.sun_family = AF_UNIX;
  const uint8_t *src = path;
  size_t sn = (size_t)n, out_n = 0;
  if (sn >= 8u && memcmp(src, "\\\\?\\UNC\\", 8u) == 0) {
    src += 8u; sn -= 8u;
    addr.sun_path[0] = '\\'; addr.sun_path[1] = '\\'; out_n = 2u;
  } else if (sn >= 4u && memcmp(src, "\\\\?\\", 4u) == 0) {
    src += 4u; sn -= 4u;
  }
  if (sn == 0 || out_n + sn >= sizeof addr.sun_path) return BS_PERR_INVAL;
  for (size_t i = 0; i < sn; i++) addr.sun_path[out_n + i] = src[i] == '/' ? '\\' : (char)src[i];
  out_n += sn;
  addr.sun_path[out_n] = '\0';
  if (MultiByteToWideChar(CP_UTF8, MB_ERR_INVALID_CHARS, addr.sun_path, (int)out_n, NULL, 0) <= 0)
    return BS_PERR_INVAL;

  SOCKET s = WSASocketW(AF_UNIX, SOCK_STREAM, 0, NULL, 0,
                        WSA_FLAG_OVERLAPPED | WSA_FLAG_NO_HANDLE_INHERIT);
  if (s == INVALID_SOCKET && WSAGetLastError() == WSAEINVAL) {
    s = socket(AF_UNIX, SOCK_STREAM, 0);
    if (s != INVALID_SOCKET) (void)SetHandleInformation((HANDLE)s, HANDLE_FLAG_INHERIT, 0);
  }
  if (s == INVALID_SOCKET) return bs_proj_wsaerr(WSAGetLastError());

  WSAEVENT ev = WSACreateEvent();
  int64_t err = BS_PERR_INVAL;
  if (ev == WSA_INVALID_EVENT) { err = bs_proj_wsaerr(WSAGetLastError()); goto fail; }
  if (WSAEventSelect(s, ev, FD_CONNECT) == SOCKET_ERROR) {
    err = bs_proj_wsaerr(WSAGetLastError()); goto fail;
  }
  if (connect(s, (const struct sockaddr *)&addr, (int)sizeof addr) == SOCKET_ERROR) {
    int e = WSAGetLastError();
    if (e != WSAEWOULDBLOCK && e != WSAEINPROGRESS) { err = bs_proj_wsaerr(e); goto fail; }
    uint64_t deadline = bs_proj_deadline(timeout_ms > 0 ? (uint64_t)timeout_ms : 0u);
    int so_err = 0;
    for (;;) {
      DWORD wms = bs_proj_wait_left(timeout_ms > 0 ? timeout_ms : 0, deadline);
      DWORD wr = WSAWaitForMultipleEvents(1u, &ev, FALSE, wms, FALSE);
      if (wr == WSA_WAIT_TIMEOUT) { err = -1; goto fail; }
      if (wr != WSA_WAIT_EVENT_0) { err = bs_proj_wsaerr(WSAGetLastError()); goto fail; }
      WSANETWORKEVENTS ne = {0};
      if (WSAEnumNetworkEvents(s, ev, &ne) == SOCKET_ERROR) {
        err = bs_proj_wsaerr(WSAGetLastError()); goto fail;
      }
      if (ne.lNetworkEvents & FD_CONNECT) { so_err = ne.iErrorCode[FD_CONNECT_BIT]; break; }
      if (wms == 0u) { err = -1; goto fail; }
    }
    if (so_err == 0) {
      int slen = (int)sizeof so_err;
      if (getsockopt(s, SOL_SOCKET, SO_ERROR, (char *)&so_err, &slen) == SOCKET_ERROR)
        so_err = WSAGetLastError();
    }
    if (so_err != 0) { err = so_err == WSAETIMEDOUT ? -1 : bs_proj_wsaerr(so_err); goto fail; }
  }
  (void)WSAEventSelect(s, NULL, 0);
  WSACloseEvent(ev);
  u_long nb = 1u;
  (void)ioctlsocket(s, FIONBIO, &nb);
  BsProjObj *o = bs_proj_obj_new(BS_OBJ_SOCK);
  if (!o) { closesocket(s); return bs_proj_winerr(ERROR_NOT_ENOUGH_MEMORY); }
  o->sock = s;
  int32_t id = bs_proj_insert(o);
  if (id < 0) bs_proj_release(o);
  return id;
fail:
  if (ev != WSA_INVALID_EVENT) { (void)WSAEventSelect(s, NULL, 0); WSACloseEvent(ev); }
  closesocket(s);
  return err;
}

// Timed overlapped pipe, socket, and file I/O (zero Sleep polling).
static bool bs_proj_pipe_eof(DWORD e) {
  return e == ERROR_BROKEN_PIPE || e == ERROR_PIPE_NOT_CONNECTED || e == ERROR_HANDLE_EOF ||
         e == ERROR_NO_DATA;
}

static int64_t bs_proj_pipe_read_once(HANDLE h, uint8_t *out, DWORD want, int32_t timeout_ms,
                                      uint64_t deadline) {
  if (timeout_ms == 0) {
    DWORD avail = 0;
    if (!PeekNamedPipe(h, NULL, 0, NULL, &avail, NULL)) {
      DWORD e = GetLastError();
      return bs_proj_pipe_eof(e) ? 0 : bs_proj_winerr(e);
    }
    if (avail == 0) return -1;
  } else if (timeout_ms > 0 && bs_proj_now_ms() >= deadline) {
    return -1;
  }
  HANDLE ev = CreateEventW(NULL, TRUE, FALSE, NULL);
  if (!ev) return bs_proj_winerr(GetLastError());
  OVERLAPPED ov = {.hEvent = ev};
  DWORD got = 0;
  int64_t res = 0;
  if (ReadFile(h, out, want, &got, &ov)) {
    res = (int64_t)got;
  } else {
    DWORD e = GetLastError();
    if (e != ERROR_IO_PENDING) {
      res = bs_proj_pipe_eof(e) ? 0 : bs_proj_winerr(e);
    } else {
      DWORD wr = WaitForSingleObject(ev, bs_proj_wait_left(timeout_ms, deadline));
      DWORD we = GetLastError();
      if (wr != WAIT_OBJECT_0) (void)CancelIoEx(h, &ov);
      if (GetOverlappedResult(h, &ov, &got, wr != WAIT_OBJECT_0)) {
        res = (int64_t)got;
      } else {
        DWORD ce = GetLastError();
        if (bs_proj_pipe_eof(ce)) res = 0;
        else if (wr == WAIT_TIMEOUT && ce == ERROR_OPERATION_ABORTED) res = -1;
        else res = bs_proj_winerr(wr == WAIT_FAILED ? we : ce);
      }
    }
  }
  CloseHandle(ev);
  return res;
}

static int64_t bs_proj_pipe_write_all(HANDLE h, const uint8_t *data, uint64_t len,
                                      int32_t timeout_ms, uint64_t deadline) {
  HANDLE ev = CreateEventW(NULL, TRUE, FALSE, NULL);
  if (!ev) return bs_proj_winerr(GetLastError());
  uint64_t off = 0;
  int64_t res = 0;
  while (off < len) {
    DWORD wms = bs_proj_wait_left(timeout_ms, deadline);
    if (timeout_ms > 0 && wms == 0u) { res = -1; break; }
    DWORD want = (len - off) > (1u << 20) ? (1u << 20) : (DWORD)(len - off);
    OVERLAPPED ov = {.hEvent = ev};
    (void)ResetEvent(ev);
    DWORD sent = 0;
    if (!WriteFile(h, data + off, want, &sent, &ov)) {
      DWORD e = GetLastError();
      if (e != ERROR_IO_PENDING) { res = bs_proj_winerr(e); break; }
      DWORD wr = WaitForSingleObject(ev, wms);
      DWORD we = GetLastError();
      if (wr != WAIT_OBJECT_0) (void)CancelIoEx(h, &ov);
      if (!GetOverlappedResult(h, &ov, &sent, wr != WAIT_OBJECT_0)) {
        DWORD ce = GetLastError();
        res = (wr == WAIT_TIMEOUT && ce == ERROR_OPERATION_ABORTED)
                  ? -1 : bs_proj_winerr(wr == WAIT_FAILED ? we : ce);
        break;
      }
    }
    if (sent == 0) { res = BS_PERR_PIPE; break; }
    off += (uint64_t)sent;
  }
  CloseHandle(ev);
  return res < 0 ? res : (int64_t)off;
}

static int64_t bs_proj_fd_read(int32_t fd, int32_t timeout_ms, uint8_t *out, uint64_t cap) {
  if (fd < 0) return BS_PERR_INVAL;
  if (cap == 0) return 0;
  if (!out) return BS_PERR_INVAL;
  BsProjObj *o = bs_proj_acquire(fd);
  if (!o) return BS_PERR_INVAL;
  DWORD want = cap > (1u << 24) ? (1u << 24) : (DWORD)cap;
  uint64_t deadline = timeout_ms >= 0 ? bs_proj_deadline((uint64_t)timeout_ms) : 0;
  int64_t res = BS_PERR_INVAL;
  if (o->kind == BS_OBJ_DIR) {
    res = BS_PERR_ISDIR;
  } else if (o->kind == BS_OBJ_FILE) {
    DWORD got = 0;
    if (!o->rh) res = BS_PERR_ACCES;
    else if (ReadFile(o->rh, out, want, &got, NULL)) res = (int64_t)got;
    else { DWORD e = GetLastError(); res = e == ERROR_HANDLE_EOF ? 0 : bs_proj_winerr(e); }
  } else if (o->kind == BS_OBJ_PIPE) {
    res = o->rh ? bs_proj_pipe_read_once(o->rh, out, want, timeout_ms, deadline) : BS_PERR_ACCES;
  } else if (o->kind == BS_OBJ_SOCK) {
    for (;;) {
      int32_t w = bs_proj_sock_wait(o->sock, POLLRDNORM, timeout_ms, deadline);
      if (w != 0) { res = w; break; }
      int r = recv(o->sock, (char *)out, (int)want, 0);
      if (r >= 0) { res = (int64_t)r; break; }
      int e = WSAGetLastError();
      if (e != WSAEINTR && e != WSAEWOULDBLOCK) { res = bs_proj_wsaerr(e); break; }
      if (timeout_ms >= 0 && bs_proj_now_ms() >= deadline) { res = -1; break; }
    }
  }
  bs_proj_release(o);
  return res;
}

static int64_t bs_proj_fd_write(int32_t fd, int32_t timeout_ms, const uint8_t *data, uint64_t len) {
  if (fd < 0) return BS_PERR_INVAL;
  if (len == 0) return 0;
  if (!data) return BS_PERR_INVAL;
  BsProjObj *o = bs_proj_acquire(fd);
  if (!o) return BS_PERR_INVAL;
  uint64_t deadline = timeout_ms >= 0 ? bs_proj_deadline((uint64_t)timeout_ms) : 0;
  int64_t res = BS_PERR_INVAL;
  if (o->kind == BS_OBJ_DIR) {
    res = BS_PERR_ISDIR;
  } else if (o->kind == BS_OBJ_FILE) {
    if (!o->wh) { res = BS_PERR_ACCES; }
    else {
      uint64_t off = 0;
      res = 0;
      while (off < len) {
        DWORD want = (len - off) > (1u << 24) ? (1u << 24) : (DWORD)(len - off), sent = 0;
        if (!WriteFile(o->wh, data + off, want, &sent, NULL) || sent == 0) {
          DWORD e = GetLastError();
          res = bs_proj_winerr(e ? e : ERROR_WRITE_FAULT);
          break;
        }
        off += (uint64_t)sent;
      }
      if (res == 0) res = (int64_t)off;
    }
  } else if (o->kind == BS_OBJ_PIPE) {
    res = o->wh ? bs_proj_pipe_write_all(o->wh, data, len, timeout_ms, deadline) : BS_PERR_ACCES;
  } else if (o->kind == BS_OBJ_SOCK) {
    uint64_t off = 0;
    res = 0;
    while (off < len) {
      int32_t w = bs_proj_sock_wait(o->sock, POLLWRNORM, timeout_ms, deadline);
      if (w != 0) { res = w; break; }
      int want = (len - off) > (1u << 20) ? (int)(1u << 20) : (int)(len - off);
      int s = send(o->sock, (const char *)(data + off), want, 0);
      if (s > 0) { off += (uint64_t)s; continue; }
      int e = WSAGetLastError();
      if (s == SOCKET_ERROR && (e == WSAEINTR || e == WSAEWOULDBLOCK)) {
        if (timeout_ms >= 0 && bs_proj_now_ms() >= deadline) { res = -1; break; }
        continue;
      }
      res = bs_proj_wsaerr(e ? e : WSAECONNRESET);
      break;
    }
    if (res == 0) res = (int64_t)off;
  }
  bs_proj_release(o);
  return res;
}

// Shared peek-and-consume readline for overlapped pipes and non-blocking sockets.
static int64_t bs_proj_stream_readline(const BsProjObj *o, int32_t timeout_ms, uint64_t deadline,
                                       uint8_t *out, uint64_t cap) {
  bool is_pipe = o->kind == BS_OBJ_PIPE;
  uint8_t peek[4096];
  uint64_t pos = 0;
  for (;;) {
    DWORD peeked = 0;
    if (is_pipe) {
      DWORD avail = 0;
      if (!PeekNamedPipe(o->rh, peek, (DWORD)sizeof peek, &peeked, &avail, NULL)) {
        DWORD e = GetLastError();
        return bs_proj_pipe_eof(e) ? (int64_t)pos : bs_proj_winerr(e);
      }
      if (peeked == 0) {
        // Zero-byte overlapped read blocks in NPFS until data arrives or peer closes.
        uint8_t dummy = 0;
        int64_t w = bs_proj_pipe_read_once(o->rh, &dummy, 0u, timeout_ms, deadline);
        if (w < 0) return w;
        continue;
      }
    } else {
      int32_t w = bs_proj_sock_wait(o->sock, POLLRDNORM, timeout_ms, deadline);
      if (w != 0) return w;
      int pk = recv(o->sock, (char *)peek, (int)sizeof peek, MSG_PEEK);
      if (pk == 0) return (int64_t)pos;
      if (pk < 0) {
        int e = WSAGetLastError();
        if (e != WSAEINTR && e != WSAEWOULDBLOCK) return bs_proj_wsaerr(e);
        if (timeout_ms >= 0 && bs_proj_now_ms() >= deadline) return -1;
        continue;
      }
      peeked = (DWORD)pk;
    }
    const uint8_t *nl = (const uint8_t *)memchr(peek, '\n', peeked);
    DWORD take = nl ? (DWORD)(nl - peek + 1) : peeked;
    uint64_t room = cap - pos;
    if (room == 0) {
      uint8_t drop = 0;
      if (is_pipe) (void)bs_proj_pipe_read_once(o->rh, &drop, 1u, timeout_ms, deadline);
      else (void)recv(o->sock, (char *)&drop, 1, 0);
      return -2;
    }
    bool overflow = (uint64_t)take > room;
    DWORD read_n = overflow ? (DWORD)room : take;
    int64_t r;
    if (is_pipe) {
      r = bs_proj_pipe_read_once(o->rh, out + pos, read_n, timeout_ms, deadline);
      if (r < 0) return r;
    } else {
      int sr = recv(o->sock, (char *)(out + pos), (int)read_n, 0);
      if (sr < 0) {
        int e = WSAGetLastError();
        if (e == WSAEINTR || e == WSAEWOULDBLOCK) continue;
        return bs_proj_wsaerr(e);
      }
      r = sr;
    }
    if (r == 0) return (int64_t)pos;
    pos += (uint64_t)r;
    if (out[pos - 1u] == '\n') return (int64_t)pos;
    if (overflow && (uint64_t)r == room) {
      uint8_t drop = 0;
      if (is_pipe) (void)bs_proj_pipe_read_once(o->rh, &drop, 1u, timeout_ms, deadline);
      else (void)recv(o->sock, (char *)&drop, 1, 0);
      return -2;
    }
  }
}

static int64_t bs_proj_fd_readline(int32_t fd, int32_t timeout_ms, uint8_t *out, uint64_t cap) {
  if (fd < 0 || !out || cap == 0) return BS_PERR_INVAL;
  BsProjObj *o = bs_proj_acquire(fd);
  if (!o) return BS_PERR_INVAL;
  uint64_t deadline = timeout_ms >= 0 ? bs_proj_deadline((uint64_t)timeout_ms) : 0;
  int64_t res = BS_PERR_INVAL;
  if (o->kind == BS_OBJ_PIPE) {
    res = o->rh ? bs_proj_stream_readline(o, timeout_ms, deadline, out, cap) : BS_PERR_ACCES;
  } else if (o->kind == BS_OBJ_SOCK) {
    res = bs_proj_stream_readline(o, timeout_ms, deadline, out, cap);
  } else if (o->kind == BS_OBJ_DIR) {
    res = BS_PERR_ISDIR;
  } else if (o->kind == BS_OBJ_FILE) {
    if (!o->rh) res = BS_PERR_ACCES;
    else {
      uint64_t pos = 0;
      for (;;) {
        uint8_t ch = 0;
        DWORD got = 0;
        if (!ReadFile(o->rh, &ch, 1u, &got, NULL)) {
          DWORD e = GetLastError();
          res = e == ERROR_HANDLE_EOF ? (int64_t)pos : bs_proj_winerr(e);
          break;
        }
        if (got == 0) { res = (int64_t)pos; break; }
        if (pos >= cap) { res = -2; break; }
        out[pos++] = ch;
        if (ch == '\n') { res = (int64_t)pos; break; }
      }
    }
  }
  bs_proj_release(o);
  return res;
}

static int32_t bs_proj_probe_one(BsProjObj *o) {
  if (!o || o->kind == BS_OBJ_PROC || o->kind == BS_OBJ_DIR) return 4;
  if (InterlockedCompareExchange(&o->closed, 0, 0) != 0) return 4;
  if (o->kind == BS_OBJ_FILE) return o->rh ? 1 : 0;
  if (o->kind == BS_OBJ_PIPE) {
    if (!o->rh) return 0;
    DWORD avail = 0;
    if (PeekNamedPipe(o->rh, NULL, 0, NULL, &avail, NULL)) return avail > 0 ? 1 : 0;
    return bs_proj_pipe_eof(GetLastError()) ? 2 : 4;
  }
  WSAPOLLFD pfd = {.fd = o->sock, .events = POLLRDNORM, .revents = 0};
  int r = WSAPoll(&pfd, 1u, 0);
  if (r <= 0) return r < 0 ? 4 : 0;
  return ((pfd.revents & (POLLRDNORM | POLLIN)) ? 1 : 0) |
         ((pfd.revents & POLLHUP) ? 2 : 0) |
         ((pfd.revents & (POLLERR | POLLNVAL)) ? 4 : 0);
}

static int32_t bs_proj_fd_poll(const int32_t *fds, uint64_t n, int32_t timeout_ms,
                               int32_t *revents, uint64_t rn) {
  if (n > 16u || rn < n || (n > 0 && !revents)) return BS_PERR_INVAL;
  BsProjObj *objs[16] = {0};
  int dup_of[16];
  for (uint64_t i = 0; i < n; i++) {
    revents[i] = 0;
    dup_of[i] = -1;
    int32_t fd = fds ? fds[i] : -1;
    if (fd < 0) continue;
    for (uint64_t j = 0; j < i; j++) if (fds[j] == fd) { dup_of[i] = (int)j; break; }
    if (dup_of[i] < 0) objs[i] = bs_proj_acquire(fd);
  }
  uint64_t deadline = timeout_ms >= 0 ? bs_proj_deadline((uint64_t)timeout_ms) : 0;
  int32_t result = 0;
  for (;;) {
    int32_t ready = 0;
    for (uint64_t i = 0; i < n; i++) {
      int32_t fd = fds ? fds[i] : -1;
      revents[i] = fd < 0 ? 0 : (dup_of[i] >= 0 ? revents[dup_of[i]] : bs_proj_probe_one(objs[i]));
      if (revents[i] != 0) ready++;
    }
    if (ready > 0) { result = ready; break; }
    DWORD wms = bs_proj_wait_left(timeout_ms, deadline);
    if (timeout_ms >= 0 && wms == 0u) break;

    HANDLE evs[16] = {0};
    OVERLAPPED ovs[16] = {0};
    uint64_t slot_of[16] = {0};
    bool pending[16] = {0}, sock_armed[16] = {0}, immediate = false;
    uint8_t dummy[16] = {0};
    DWORD nev = 0;
    int32_t arm_err = 0;
    for (uint64_t i = 0; i < n && !immediate && !arm_err; i++) {
      BsProjObj *o = objs[i];
      if (!o || dup_of[i] >= 0) continue;
      if (o->kind == BS_OBJ_PIPE && o->rh) {
        HANDLE ev = CreateEventW(NULL, TRUE, FALSE, NULL);
        if (!ev) { arm_err = bs_proj_winerr(GetLastError()); break; }
        ovs[nev].hEvent = evs[nev] = ev;
        slot_of[nev] = i;
        DWORD got = 0;
        if (!ReadFile(o->rh, &dummy[nev], 0u, &got, &ovs[nev]) &&
            GetLastError() == ERROR_IO_PENDING) pending[nev] = true;
        else immediate = true;
        nev++;
      } else if (o->kind == BS_OBJ_SOCK) {
        HANDLE ev = WSACreateEvent();
        if (ev == WSA_INVALID_EVENT) { arm_err = bs_proj_wsaerr(WSAGetLastError()); break; }
        evs[nev] = ev;
        slot_of[nev] = i;
        if (WSAEventSelect(o->sock, ev, FD_READ | FD_CLOSE) == SOCKET_ERROR)
          arm_err = bs_proj_wsaerr(WSAGetLastError());
        else sock_armed[nev] = true;
        nev++;
      }
    }
    DWORD wr = WAIT_OBJECT_0, we = ERROR_SUCCESS;
    if (!arm_err && !immediate) {
      if (nev == 0) {
        if (timeout_ms > 0) Sleep(wms);
        wr = WAIT_TIMEOUT;
      } else if ((wr = WaitForMultipleObjects(nev, evs, FALSE, wms)) == WAIT_FAILED) {
        we = GetLastError();
      }
    }
    for (DWORD k = 0; k < nev; k++) {
      BsProjObj *o = objs[slot_of[k]];
      if (pending[k]) {
        DWORD got = 0;
        (void)CancelIoEx(o->rh, &ovs[k]);
        (void)GetOverlappedResult(o->rh, &ovs[k], &got, TRUE);
      } else if (sock_armed[k]) {
        (void)WSAEventSelect(o->sock, NULL, 0);
      }
      if (o->kind == BS_OBJ_SOCK) WSACloseEvent(evs[k]); else CloseHandle(evs[k]);
    }
    if (arm_err) { result = arm_err; break; }
    if (wr == WAIT_FAILED) { result = bs_proj_winerr(we); break; }
    if (wr == WAIT_TIMEOUT && !immediate) break;
  }
  for (uint64_t i = 0; i < n; i++) bs_proj_release(objs[i]);
  return result;
}

static int64_t bs_proj_fd_send_file(int32_t dst_fd, const uint8_t *path, uint64_t n,
                                    int32_t timeout_ms) {
  int32_t err = BS_PERR_INVAL;
  wchar_t *w = bs_proj_abs_wide(path, n, &err);
  if (!w) return err;
  HANDLE src = CreateFileW(w, GENERIC_READ, FILE_SHARE_READ | FILE_SHARE_WRITE | FILE_SHARE_DELETE,
                           NULL, OPEN_EXISTING, FILE_ATTRIBUTE_NORMAL | FILE_FLAG_SEQUENTIAL_SCAN,
                           NULL);
  if (src == INVALID_HANDLE_VALUE) {
    DWORD e = GetLastError();
    DWORD a = e == ERROR_ACCESS_DENIED ? GetFileAttributesW(w) : INVALID_FILE_ATTRIBUTES;
    free(w);
    return (a != INVALID_FILE_ATTRIBUTES && (a & FILE_ATTRIBUTE_DIRECTORY))
               ? BS_PERR_ISDIR : bs_proj_winerr(e);
  }
  free(w);
  const DWORD chunk = 65536u;
  uint8_t *buf = (uint8_t *)malloc(chunk);
  if (!buf) { CloseHandle(src); return bs_proj_winerr(ERROR_NOT_ENOUGH_MEMORY); }
  int64_t total = 0;
  for (;;) {
    DWORD got = 0;
    if (!ReadFile(src, buf, chunk, &got, NULL)) {
      DWORD re = GetLastError();
      if (re != ERROR_HANDLE_EOF) total = bs_proj_winerr(re);
      break;
    }
    if (got == 0) break;
    int64_t wr = bs_proj_fd_write(dst_fd, timeout_ms, buf, (uint64_t)got);
    if (wr < 0) { total = wr; break; }
    total += wr;
  }
  free(buf);
  CloseHandle(src);
  return total;
}

// Exported C ABI entry points (18 OS / FS / IPC / process symbols).
int64_t bloodshot_project_nlink(const uint8_t *p, uint64_t n) { return bs_proj_nlink(p, n); }
int64_t bloodshot_project_dir_open(int32_t pfd, const uint8_t *p, uint64_t n) {
  return bs_proj_dir_open(pfd, p, n);
}
int32_t bloodshot_project_fd_close(int32_t fd) { return bs_proj_fd_close(fd); }
int32_t bloodshot_project_dir_stat(int32_t dfd, const uint8_t *nm, uint64_t n, int64_t *out,
    uint64_t on) { return bs_proj_dir_stat(dfd, nm, n, out, on); }
int32_t bloodshot_project_dir_mkdir(int32_t dfd, const uint8_t *nm, uint64_t n, uint32_t mode) {
  return bs_proj_dir_mkdir(dfd, nm, n, mode);
}
int32_t bloodshot_project_dir_unlink(int32_t dfd, const uint8_t *nm, uint64_t n, uint32_t is_dir) {
  return bs_proj_dir_unlink(dfd, nm, n, is_dir);
}
int32_t bloodshot_project_dir_rename_excl(int32_t sfd, const uint8_t *s, uint64_t sn, int32_t dfd,
    const uint8_t *d, uint64_t dn) { return bs_proj_dir_rename_excl(sfd, s, sn, dfd, d, dn); }
int64_t bloodshot_project_dir_list(int32_t dfd, uint8_t *out, uint64_t cap) {
  return bs_proj_dir_list(dfd, out, cap);
}
int64_t bloodshot_project_dir_open_file(int32_t dfd, const uint8_t *nm, uint64_t n, uint32_t ce) {
  return bs_proj_dir_open_file(dfd, nm, n, ce);
}
int64_t bloodshot_project_fd_read(int32_t fd, int32_t tms, uint8_t *out, uint64_t cap) {
  return bs_proj_fd_read(fd, tms, out, cap);
}
int64_t bloodshot_project_fd_write(int32_t fd, int32_t tms, const uint8_t *d, uint64_t n) {
  return bs_proj_fd_write(fd, tms, d, n);
}
int64_t bloodshot_project_fd_readline(int32_t fd, int32_t tms, uint8_t *out, uint64_t cap) {
  return bs_proj_fd_readline(fd, tms, out, cap);
}
int32_t bloodshot_project_fd_poll(const int32_t *fds, uint64_t n, int32_t tms, int32_t *rev,
    uint64_t rn) { return bs_proj_fd_poll(fds, n, tms, rev, rn); }
int64_t bloodshot_project_fd_send_file(int32_t dfd, const uint8_t *p, uint64_t n, int32_t tms) {
  return bs_proj_fd_send_file(dfd, p, n, tms);
}
int64_t bloodshot_project_unix_connect(const uint8_t *p, uint64_t n, int32_t tms) {
  return bs_proj_unix_connect(p, n, tms);
}
int64_t bloodshot_project_proc_spawn(const uint8_t *a, uint64_t an, const uint8_t *c, uint64_t cn,
    const uint8_t *e, uint64_t en, const uint8_t *ep, uint64_t epn, uint32_t sf, int32_t *of,
    uint64_t on) { return bs_proj_proc_spawn(a, an, c, cn, e, en, ep, epn, sf, of, on); }
int32_t bloodshot_project_proc_wait(int64_t pid, int32_t tms, uint32_t km) {
  return bs_proj_proc_wait(pid, tms, km);
}
int32_t bloodshot_project_pipe_run(const uint8_t *a1, uint64_t a1n, const uint8_t *a2, uint64_t a2n,
    const uint8_t *c2, uint64_t c2n, const uint8_t *e1, uint64_t e1n, const uint8_t *e2,
    uint64_t e2n, int32_t t1, int32_t t2, int32_t *oc, uint64_t on) {
  return bs_proj_pipe_run(a1, a1n, a2, a2n, c2, c2n, e1, e1n, e2, e2n, t1, t2, oc, on);
}
