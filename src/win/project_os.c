// Windows stubs for the macOS/POSIX `bloodshot project` CLI bridge (-1008 = ENOSYS).
// Standalone C23 with no SDK dependencies beyond <stdint.h>.
#include <stdint.h>

enum { BS_PERR_NOSYS = -1008 };

int64_t bloodshot_project_fonts_list(uint8_t *out, uint64_t cap) {
  (void)out;
  (void)cap;
  return -1;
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
  (void)kind;
  (void)t;
  (void)tn;
  (void)out;
  (void)cap;
  return -1;
}
int32_t bloodshot_project_unicode_prop(uint32_t cp) {
  (void)cp;
  return -1;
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

int64_t bloodshot_project_nlink(const uint8_t *p, uint64_t n) {
  (void)p;
  (void)n;
  return BS_PERR_NOSYS;
}
int64_t bloodshot_project_dir_open(int32_t pfd, const uint8_t *p, uint64_t n) {
  (void)pfd;
  (void)p;
  (void)n;
  return BS_PERR_NOSYS;
}
int32_t bloodshot_project_fd_close(int32_t fd) {
  (void)fd;
  return 0;
}
int32_t bloodshot_project_dir_stat(int32_t dfd, const uint8_t *nm, uint64_t n, int64_t *out, uint64_t on) {
  (void)dfd;
  (void)nm;
  (void)n;
  (void)out;
  (void)on;
  return BS_PERR_NOSYS;
}
int32_t bloodshot_project_dir_mkdir(int32_t dfd, const uint8_t *nm, uint64_t n, uint32_t mode) {
  (void)dfd;
  (void)nm;
  (void)n;
  (void)mode;
  return BS_PERR_NOSYS;
}
int32_t bloodshot_project_dir_unlink(int32_t dfd, const uint8_t *nm, uint64_t n, uint32_t is_dir) {
  (void)dfd;
  (void)nm;
  (void)n;
  (void)is_dir;
  return BS_PERR_NOSYS;
}
int32_t bloodshot_project_dir_rename_excl(int32_t sfd, const uint8_t *s, uint64_t sn, int32_t dfd, const uint8_t *d, uint64_t dn) {
  (void)sfd;
  (void)s;
  (void)sn;
  (void)dfd;
  (void)d;
  (void)dn;
  return BS_PERR_NOSYS;
}
int64_t bloodshot_project_dir_list(int32_t dfd, uint8_t *out, uint64_t cap) {
  (void)dfd;
  (void)out;
  (void)cap;
  return BS_PERR_NOSYS;
}
int64_t bloodshot_project_dir_open_file(int32_t dfd, const uint8_t *nm, uint64_t n, uint32_t ce) {
  (void)dfd;
  (void)nm;
  (void)n;
  (void)ce;
  return BS_PERR_NOSYS;
}
int64_t bloodshot_project_fd_read(int32_t fd, int32_t tms, uint8_t *out, uint64_t cap) {
  (void)fd;
  (void)tms;
  (void)out;
  (void)cap;
  return BS_PERR_NOSYS;
}
int64_t bloodshot_project_fd_write(int32_t fd, int32_t tms, const uint8_t *d, uint64_t n) {
  (void)fd;
  (void)tms;
  (void)d;
  (void)n;
  return BS_PERR_NOSYS;
}
int64_t bloodshot_project_fd_readline(int32_t fd, int32_t tms, uint8_t *out, uint64_t cap) {
  (void)fd;
  (void)tms;
  (void)out;
  (void)cap;
  return BS_PERR_NOSYS;
}
int32_t bloodshot_project_fd_poll(const int32_t *fds, uint64_t n, int32_t tms, int32_t *rev, uint64_t rn) {
  (void)fds;
  (void)n;
  (void)tms;
  (void)rev;
  (void)rn;
  return BS_PERR_NOSYS;
}
int64_t bloodshot_project_fd_send_file(int32_t dfd, const uint8_t *p, uint64_t n, int32_t tms) {
  (void)dfd;
  (void)p;
  (void)n;
  (void)tms;
  return BS_PERR_NOSYS;
}
int64_t bloodshot_project_unix_connect(const uint8_t *p, uint64_t n, int32_t tms) {
  (void)p;
  (void)n;
  (void)tms;
  return BS_PERR_NOSYS;
}
int64_t bloodshot_project_proc_spawn(const uint8_t *a, uint64_t an, const uint8_t *c, uint64_t cn, const uint8_t *e,
    uint64_t en, const uint8_t *ep, uint64_t epn, uint32_t sf, int32_t *of, uint64_t on) {
  (void)a;
  (void)an;
  (void)c;
  (void)cn;
  (void)e;
  (void)en;
  (void)ep;
  (void)epn;
  (void)sf;
  (void)of;
  (void)on;
  return BS_PERR_NOSYS;
}
int32_t bloodshot_project_proc_wait(int64_t pid, int32_t tms, uint32_t km) {
  (void)pid;
  (void)tms;
  (void)km;
  return BS_PERR_NOSYS;
}
int32_t bloodshot_project_pipe_run(const uint8_t *a1, uint64_t a1n, const uint8_t *a2, uint64_t a2n, const uint8_t *c2,
    uint64_t c2n, const uint8_t *e1, uint64_t e1n, const uint8_t *e2, uint64_t e2n, int32_t t1, int32_t t2, int32_t *oc, uint64_t on) {
  (void)a1;
  (void)a1n;
  (void)a2;
  (void)a2n;
  (void)c2;
  (void)c2n;
  (void)e1;
  (void)e1n;
  (void)e2;
  (void)e2n;
  (void)t1;
  (void)t2;
  (void)oc;
  (void)on;
  return BS_PERR_NOSYS;
}
