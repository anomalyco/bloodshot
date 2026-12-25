// Tiny C shim for tools/transport:
//   - dlopen/dlsym (RTLD_LOCAL) so two sensor.so builds coexist in one process for A/B
//   - monotonic timing around sensor()
//   - setenv() for switching BLOODSHOT_TRACE (cpu/wgpu) in-process
//   - libpng RGB crop decoding matching Pillow's crop().convert("RGB")
#include <dlfcn.h>
#include <png.h>
#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

typedef const char *(*sensor_fn)(
    const float *, unsigned, const unsigned *, unsigned,
    const unsigned *, unsigned, const unsigned *, unsigned,
    const float *, unsigned, unsigned, unsigned, unsigned, float *);
typedef const char *(*chart_fn)(const float *, unsigned, float *, unsigned);
typedef const char *(*labels_fn)(unsigned, unsigned, uint32_t *);

typedef struct {
    void *handle;
    sensor_fn sensor;
    chart_fn chart;
    labels_fn visibility;
    labels_fn transmission;
} SensorLib;

static _Thread_local char problem[512];

static uint64_t set_err(const char *msg) {
    snprintf(problem, sizeof(problem), "%s", msg ? msg : "unknown native error");
    return 0;
}

static char *dup_cstr(const uint8_t *bytes, size_t len) {
    if (len > 0 && !bytes) {
        set_err("null string pointer");
        return NULL;
    }
    if (len > 0 && memchr(bytes, '\0', len) != NULL) {
        set_err("embedded NUL byte in string");
        return NULL;
    }
    char *s = malloc(len + 1);
    if (!s) {
        set_err("out of memory");
        return NULL;
    }
    if (len > 0) memcpy(s, bytes, len);
    s[len] = '\0';
    return s;
}

uint64_t bloodshot_transport_error(uint8_t *out, size_t cap) {
    if (!out || cap == 0) return 0;
    size_t n = strlen(problem);
    if (n > cap) n = cap;
    memcpy(out, problem, n);
    return (uint64_t)n;
}

uint64_t bloodshot_transport_open(const uint8_t *path, size_t path_len) {
    char *cpath = dup_cstr(path, path_len);
    if (!cpath) return 0;
    dlerror();
    void *h = dlopen(cpath, RTLD_NOW | RTLD_LOCAL);
    free(cpath);
    if (!h) return set_err(dlerror());

    SensorLib *lib = calloc(1, sizeof(*lib));
    if (!lib) {
        dlclose(h);
        return set_err("out of memory");
    }
    lib->handle = h;
    *(void **)(&lib->sensor) = dlsym(h, "sensor");
    *(void **)(&lib->chart) = dlsym(h, "chart");
    *(void **)(&lib->visibility) = dlsym(h, "visibility");
    *(void **)(&lib->transmission) = dlsym(h, "transmission");
    if (!lib->sensor || !lib->chart || !lib->visibility || !lib->transmission) {
        const char *why = dlerror();
        set_err(why ? why : "sensor.so missing required symbol");
        dlclose(h);
        free(lib);
        return 0;
    }
    return (uint64_t)(uintptr_t)lib;
}

void bloodshot_transport_close(uint64_t id) {
    SensorLib *lib = (SensorLib *)(uintptr_t)id;
    if (!lib) return;
    if (lib->handle) dlclose(lib->handle);
    free(lib);
}

static uint64_t now_ns(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (uint64_t)ts.tv_sec * 1000000000ULL + (uint64_t)ts.tv_nsec;
}

uint64_t bloodshot_transport_sensor(
    uint64_t id,
    const float *v, size_t nv,
    const uint32_t *i, size_t ni,
    const uint32_t *r, size_t nr,
    const uint32_t *m, size_t nm,
    const float *p, size_t np,
    uint64_t w, uint64_t h, uint64_t control,
    float *out, size_t nout,
    double *ms_out, size_t nms
) {
    SensorLib *lib = (SensorLib *)(uintptr_t)id;
    if (!lib || !lib->sensor) return set_err("invalid sensor handle");
    if (nv > UINT32_MAX || ni > UINT32_MAX || nr > UINT32_MAX ||
        nm > UINT32_MAX || np > UINT32_MAX || w > UINT32_MAX ||
        h > UINT32_MAX || control > UINT32_MAX) {
        return set_err("sensor argument exceeds u32");
    }
    if (w > 0 && h > SIZE_MAX / (w * 4)) return set_err("sensor output overflow");
    if (nout < (size_t)(w * h * 4) || !out || nms < 1 || !ms_out) {
        return set_err("sensor output buffer too small");
    }
    uint64_t t0 = now_ns();
    const char *err = lib->sensor(
        nv ? v : NULL, (unsigned)nv,
        ni ? i : NULL, (unsigned)ni,
        nr ? r : NULL, (unsigned)nr,
        nm ? m : NULL, (unsigned)nm,
        np ? p : NULL, (unsigned)np,
        (unsigned)w, (unsigned)h, (unsigned)control, out);
    uint64_t t1 = now_ns();
    ms_out[0] = (double)(t1 - t0) * 1.0e-6;
    if (err) return set_err(err);
    return 1;
}

uint64_t bloodshot_transport_chart(
    uint64_t id,
    const float *cam, size_t ncam,
    float *out, size_t nout
) {
    SensorLib *lib = (SensorLib *)(uintptr_t)id;
    if (!lib || !lib->chart) return set_err("invalid sensor handle");
    if (ncam > UINT32_MAX || nout > UINT32_MAX) return set_err("chart size exceeds u32");
    const char *err = lib->chart(ncam ? cam : NULL, (unsigned)ncam, out, (unsigned)nout);
    if (err) return set_err(err);
    return 1;
}

uint64_t bloodshot_transport_labels(
    uint64_t id, uint64_t w, uint64_t h, uint64_t glazing,
    uint32_t *out, size_t nout
) {
    SensorLib *lib = (SensorLib *)(uintptr_t)id;
    if (!lib) return set_err("invalid sensor handle");
    if (w > UINT32_MAX || h > UINT32_MAX) return set_err("label size exceeds u32");
    if (w > 0 && h > SIZE_MAX / w) return set_err("label output overflow");
    if (nout < (size_t)(w * h) || !out) return set_err("label buffer too small");
    labels_fn fn = glazing ? lib->transmission : lib->visibility;
    const char *err = fn((unsigned)w, (unsigned)h, out);
    if (err) return set_err(err);
    return 1;
}

uint64_t bloodshot_transport_setenv(
    const uint8_t *name, size_t name_len,
    const uint8_t *val, size_t val_len
) {
    char *k = dup_cstr(name, name_len);
    if (!k) return 0;
    char *v = dup_cstr(val, val_len);
    if (!v) {
        free(k);
        return 0;
    }
    int rc = setenv(k, v, 1);
    free(k);
    free(v);
    if (rc != 0) return set_err("setenv failed");
    return 1;
}

uint64_t bloodshot_transport_png_crop_rgb(
    const uint8_t *path, size_t path_len,
    uint64_t x, uint64_t y, uint64_t size,
    uint8_t *out, size_t nout
) {
    if (size == 0 || size > SIZE_MAX / (size * 3) || nout < (size_t)(size * size * 3) || !out) {
        return set_err("invalid PNG crop buffer");
    }
    char *cpath = dup_cstr(path, path_len);
    if (!cpath) return 0;
    FILE *fp = fopen(cpath, "rb");
    free(cpath);
    if (!fp) return set_err("cannot open PNG file");

    png_structp png = png_create_read_struct(PNG_LIBPNG_VER_STRING, NULL, NULL, NULL);
    if (!png) {
        fclose(fp);
        return set_err("png_create_read_struct failed");
    }
    png_infop info = png_create_info_struct(png);
    if (!info) {
        png_destroy_read_struct(&png, NULL, NULL);
        fclose(fp);
        return set_err("png_create_info_struct failed");
    }

    uint8_t *row_buf = NULL;
    png_bytep *rows = NULL;
    if (setjmp(png_jmpbuf(png))) {
        free(rows);
        free(row_buf);
        png_destroy_read_struct(&png, &info, NULL);
        fclose(fp);
        return set_err("libpng read error");
    }

    png_init_io(png, fp);
    png_read_info(png, info);

    png_uint_32 width = png_get_image_width(png, info);
    png_uint_32 height = png_get_image_height(png, info);
    png_byte color_type = png_get_color_type(png, info);
    png_byte bit_depth = png_get_bit_depth(png, info);
    int passes = png_set_interlace_handling(png);

    if (x > width || y > height || size > width - x || size > height - y) {
        png_destroy_read_struct(&png, &info, NULL);
        fclose(fp);
        return set_err("PNG crop outside image bounds");
    }

    if (bit_depth == 16) png_set_strip_16(png);
    if (color_type == PNG_COLOR_TYPE_PALETTE) png_set_palette_to_rgb(png);
    if (color_type == PNG_COLOR_TYPE_GRAY && bit_depth < 8) png_set_expand_gray_1_2_4_to_8(png);
    if (color_type & PNG_COLOR_MASK_ALPHA) png_set_strip_alpha(png);
    if (color_type == PNG_COLOR_TYPE_GRAY || color_type == PNG_COLOR_TYPE_GRAY_ALPHA) {
        png_set_gray_to_rgb(png);
    }
    png_read_update_info(png, info);

    size_t rowbytes = png_get_rowbytes(png, info);
    if (rowbytes != (size_t)width * 3) {
        png_destroy_read_struct(&png, &info, NULL);
        fclose(fp);
        return set_err("unexpected PNG RGB stride");
    }

    if (passes == 1) {
        row_buf = malloc(rowbytes);
        if (!row_buf) {
            png_destroy_read_struct(&png, &info, NULL);
            fclose(fp);
            return set_err("out of memory");
        }
        uint64_t end_y = y + size;
        for (uint64_t r = 0; r < end_y; r++) {
            png_read_row(png, row_buf, NULL);
            if (r >= y) {
                memcpy(out + (size_t)(r - y) * (size_t)size * 3,
                       row_buf + (size_t)x * 3, (size_t)size * 3);
            }
        }
    } else {
        row_buf = malloc(rowbytes * (size_t)height);
        rows = malloc(sizeof(png_bytep) * (size_t)height);
        if (!row_buf || !rows) {
            free(rows);
            free(row_buf);
            png_destroy_read_struct(&png, &info, NULL);
            fclose(fp);
            return set_err("out of memory");
        }
        for (png_uint_32 r = 0; r < height; r++) rows[r] = row_buf + (size_t)r * rowbytes;
        png_read_image(png, rows);
        for (uint64_t r = 0; r < size; r++) {
            memcpy(out + (size_t)r * (size_t)size * 3,
                   rows[y + r] + (size_t)x * 3, (size_t)size * 3);
        }
    }

    free(rows);
    free(row_buf);
    png_destroy_read_struct(&png, &info, NULL);
    fclose(fp);
    return 1;
}
