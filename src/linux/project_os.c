// Linux bridge for the `bloodshot project` CLI: POSIX anchored-directory / IPC / subprocess
// helpers from src/project_posix.h, Fontconfig font catalog (project_fonts.h), Unicode break
// iteration and properties via lazy libicuuc with a FriBidi/HarfBuzz fallback (project_icu.h),
// and unsupported (-1) stubs for remaining macOS-only CoreText, CoreGraphics and ImageIO calls.
#define _GNU_SOURCE
#include <fontconfig/fontconfig.h>
#include <fribidi/fribidi.h>
#include <hb.h>
#include "../project_posix.h"
#include "project_icu.h"
#include "project_fonts.h"

int64_t bloodshot_project_fonts_list(uint8_t *out, uint64_t cap) {
  return bs_proj_fonts_list(out, cap);
}
int64_t bloodshot_project_font_lookup(const uint8_t *ps, uint64_t ps_n, uint8_t *out, uint64_t cap) {
  (void)ps;
  (void)ps_n;
  (void)out;
  (void)cap;
  return -1;
}
int64_t bloodshot_project_font_data_ps(const uint8_t *d, uint64_t dn, uint8_t *out, uint64_t cap) {
  (void)d;
  (void)dn;
  (void)out;
  (void)cap;
  return -1;
}
int32_t bloodshot_project_font_check_fallback(uint32_t mono, double size, const uint8_t *t, uint64_t tn) {
  (void)mono;
  (void)size;
  (void)t;
  (void)tn;
  return -1;
}
int64_t bloodshot_project_ubrk(uint32_t kind, const uint8_t *t, uint64_t tn, uint32_t *out, uint64_t cap) {
  return bs_proj_ubrk(kind, t, tn, out, cap);
}
int32_t bloodshot_project_unicode_prop(uint32_t cp) {
  return bs_proj_unicode_prop(cp);
}
int64_t bloodshot_project_icc_709(uint8_t *out, uint64_t cap) {
  (void)out;
  (void)cap;
  return -1;
}
int64_t bloodshot_project_bgra_jpeg(const uint8_t *b, uint64_t bn, uint32_t w, uint32_t h, double q, uint8_t *out, uint64_t cap) {
  (void)b;
  (void)bn;
  (void)w;
  (void)h;
  (void)q;
  (void)out;
  (void)cap;
  return -1;
}

int64_t bloodshot_project_nlink(const uint8_t *p, uint64_t n) { return bs_proj_nlink(p, n); }
int64_t bloodshot_project_dir_open(int32_t pfd, const uint8_t *p, uint64_t n) { return bs_proj_dir_open(pfd, p, n); }
int32_t bloodshot_project_fd_close(int32_t fd) { return bs_proj_fd_close(fd); }
int32_t bloodshot_project_dir_stat(int32_t dfd, const uint8_t *nm, uint64_t n, int64_t *out,
    uint64_t on) { return bs_proj_dir_stat(dfd, nm, n, out, on); }
int32_t bloodshot_project_dir_mkdir(int32_t dfd, const uint8_t *nm, uint64_t n,
    uint32_t mode) { return bs_proj_dir_mkdir(dfd, nm, n, mode); }
int32_t bloodshot_project_dir_unlink(int32_t dfd, const uint8_t *nm, uint64_t n,
    uint32_t is_dir) { return bs_proj_dir_unlink(dfd, nm, n, is_dir); }
int32_t bloodshot_project_dir_rename_excl(int32_t sfd, const uint8_t *s, uint64_t sn, int32_t dfd, const uint8_t *d,
    uint64_t dn) { return bs_proj_dir_rename_excl(sfd, s, sn, dfd, d, dn); }
int64_t bloodshot_project_dir_list(int32_t dfd, uint8_t *out, uint64_t cap) { return bs_proj_dir_list(dfd, out, cap); }
int64_t bloodshot_project_dir_open_file(int32_t dfd, const uint8_t *nm, uint64_t n,
    uint32_t ce) { return bs_proj_dir_open_file(dfd, nm, n, ce); }
int64_t bloodshot_project_fd_read(int32_t fd, int32_t tms, uint8_t *out, uint64_t cap) { return bs_proj_fd_read(fd, tms, out, cap); }
int64_t bloodshot_project_fd_write(int32_t fd, int32_t tms, const uint8_t *d, uint64_t n) { return bs_proj_fd_write(fd, tms, d, n); }
int64_t bloodshot_project_fd_readline(int32_t fd, int32_t tms, uint8_t *out,
    uint64_t cap) { return bs_proj_fd_readline(fd, tms, out, cap); }
int32_t bloodshot_project_fd_poll(const int32_t *fds, uint64_t n, int32_t tms, int32_t *rev,
    uint64_t rn) { return bs_proj_fd_poll(fds, n, tms, rev, rn); }
int64_t bloodshot_project_fd_send_file(int32_t dfd, const uint8_t *p, uint64_t n,
    int32_t tms) { return bs_proj_fd_send_file(dfd, p, n, tms); }
int64_t bloodshot_project_unix_connect(const uint8_t *p, uint64_t n, int32_t tms) { return bs_proj_unix_connect(p, n, tms); }
int64_t bloodshot_project_proc_spawn(const uint8_t *a, uint64_t an, const uint8_t *c, uint64_t cn, const uint8_t *e,
    uint64_t en, const uint8_t *ep, uint64_t epn, uint32_t sf, int32_t *of,
    uint64_t on) { return bs_proj_proc_spawn(a, an, c, cn, e, en, ep, epn, sf, of, on); }
int32_t bloodshot_project_proc_wait(int64_t pid, int32_t tms, uint32_t km) { return bs_proj_proc_wait(pid, tms, km); }
int32_t bloodshot_project_pipe_run(const uint8_t *a1, uint64_t a1n, const uint8_t *a2, uint64_t a2n, const uint8_t *c2,
    uint64_t c2n, const uint8_t *e1, uint64_t e1n, const uint8_t *e2, uint64_t e2n, int32_t t1, int32_t t2, int32_t *oc,
    uint64_t on) { return bs_proj_pipe_run(a1, a1n, a2, a2n, c2, c2n, e1, e1n, e2, e2n, t1, t2, oc, on); }
