// Synchronous private project renderer and the one owner of the linear plate
// cache. A draw retains its plate until the whole stack completes, so overlapping
// cuts may hold two pictures from the same decoder at once. Legacy still slots 2..5
// are sequence-cache slots 0..3: dirty reloads, eviction and statistics are shared,
// and any failed draw or emit unwinds the frame before returning.
#import "linear_camera.h"
#import "linear_exr.h"
#import "linear_optical.h"
#import "linear_plate.h"
#import "linear_seq_cache.h"
#import "linear_stack.h"
#import "linear_writer.h"
#import "media_shared.h"
#import "metal_shared.h"

#include "../plate_ipc.h"

#include <dirent.h>
#include <errno.h>
#include <fcntl.h>
#include <limits.h>
#include <sys/stat.h>
#include <unistd.h>

#pragma GCC visibility push(hidden)

enum { CAMERAS = 2, PLATES = 4 };
enum { MOVIE, EXR_STILL, EXR_SEQUENCE };
enum { SEQ_STILL, SEQ_PATTERN, SEQ_LIST, SEQ_STREAM, META_PLATE = 4, META_LAYER = 6, META_CACHE = 6 };
enum { LAYER_CAP = 129, SHA_HEX = 64 };

static uint64_t fail(const char *why) {
    bs_media_set_error(why && *why ? why : "linear renderer failed");
    return 0;
}

static const char *filename(const uint8_t *path, uint64_t n, char name[PATH_MAX]) {
    if (!path || !n || n >= PATH_MAX || path[0] != '/' || memchr(path, 0, n)) return NULL;
    memcpy(name, path, n);
    name[n] = 0;
    return name;
}

// An optional layer name: no bytes selects the default top-level channels.
static const char *layer_name(const uint8_t *layer, uint64_t n, char name[LAYER_CAP]) {
    if (!n) {
        name[0] = 0;
        return name;
    }
    if (!layer || n >= LAYER_CAP || memchr(layer, 0, n)) return NULL;
    memcpy(name, layer, n);
    name[n] = 0;
    return name;
}

// A stream-plate sequence is named by the index the project gave it: decimal 0..15.
static bool stream_index(const uint8_t *spec, uint64_t n, uint32_t *index) {
    if (!spec || !n || n > 2) return false;
    uint32_t value = 0;
    for (uint64_t i = 0; i < n; i++) {
        if (spec[i] < '0' || spec[i] > '9') return false;
        value = value * 10u + (uint32_t)(spec[i] - '0');
    }
    if (value > (uint32_t)BS_PLATE_MAX_INDEX) return false;
    *index = value;
    return true;
}

static void probe_meta(const BsLinearExrInfo *info, uint64_t *meta, uint64_t len) {
    meta[0] = info->width;
    meta[1] = info->height;
    meta[2] = info->compression;
    meta[3] = info->has_chromaticities || info->color_interop_id[0];
    if (len < META_LAYER) return;
    meta[4] = info->pixel_type;
    meta[5] = info->has_alpha;
}

BLOODSHOT_EXPORT uint64_t bloodshot_linear_probe(const uint8_t *path, uint64_t n, uint64_t *meta, uint64_t len) {
    char name[PATH_MAX], err[BS_ERR_CAP] = {};
    if (!meta || len != META_PLATE || !filename(path, n, name)) return fail("invalid EXR path or metadata slice");
    BsLinearExrInfo info = {};
    if (!bs_linear_exr_probe(name, &info, err, sizeof(err)) ||
        !bs_linear_plate_check(&info, err, sizeof(err))) return fail(err);
    probe_meta(&info, meta, len);
    return 1;
}

BLOODSHOT_EXPORT uint64_t bloodshot_linear_probe_layer(const uint8_t *path, uint64_t n, const uint8_t *layer,
                                                   uint64_t layer_n, uint64_t *meta, uint64_t len) {
    char name[PATH_MAX], part[LAYER_CAP], err[BS_ERR_CAP] = {};
    if (!meta || len != META_LAYER || !filename(path, n, name) || !layer_name(layer, layer_n, part))
        return fail("invalid layered EXR path, layer or metadata slice");
    BsLinearExrInfo info = {};
    if (!bs_linear_exr_probe_layer(name, part, &info, err, sizeof(err)) ||
        !bs_linear_plate_check(&info, err, sizeof(err))) return fail(err);
    probe_meta(&info, meta, len);
    return 1;
}

typedef struct {
    id<MTLTexture> texture;
    uint32_t camera;
    uint64_t picture;
    bool in_use;
} Picture;

@interface BsLinearRender : NSObject {
@public
    uint32_t width, height, num, den, count;
    bool transparent, finished, preview;
    BsLinearCamera *cameras[CAMERAS];
    BsLinearSeqCache *seq_cache;
    Picture cache[BS_SIM_MAX];
    BsSimLayer layers[BS_SIM_MAX];
    BsLinearWriter *writer;
    char exr[PATH_MAX];
    DIR *sequence;
    uint64_t next, end;
    id<MTLTexture> output, held[BS_SIM_MAX];
    BsOpticalGlow glow;
    BsOpticalField field;
    id<MTLBuffer> invalid;
}
@end

@implementation BsLinearRender
- (void)dealloc {
    if (sequence) closedir(sequence);
    if (writer) bs_linear_writer_abort(writer);
    for (size_t i = 0; i < CAMERAS; i++)
        if (cameras[i]) bs_linear_camera_close(cameras[i]);
    if (seq_cache) bs_linear_seq_cache_destroy(seq_cache);
}
@end

// One render per process: a stale handle cannot act on a later project.
static BsLinearRender *current;
static uint64_t generation;

static BsLinearRender *lookup(uint64_t handle) {
    return handle && handle == generation ? current : nil;
}

// Created on the first bind: camera-only projects never reserve its budget.
static BsLinearSeqCache *sequence(BsLinearRender *r) {
    if (!r) return NULL;
    if (!r->seq_cache)
        r->seq_cache = bs_linear_seq_cache_create(r->width, r->height, 512ULL * 1024 * 1024);
    return r->seq_cache;
}

// Drops a frame's borrowed textures; every draw and emit exit runs this.
static void release(BsLinearRender *r) {
    if (!r) return;
    r->count = 0;
    for (size_t i = 0; i < BS_SIM_MAX; i++) {
        r->cache[i].in_use = false;
        r->held[i] = nil;
    }
    if (r->seq_cache) bs_linear_seq_end_frame(r->seq_cache);
}

static uint64_t deny(BsLinearRender *r, const char *why) {
    release(r);
    return fail(why);
}

BLOODSHOT_EXPORT uint64_t bloodshot_linear_open(uint32_t w, uint32_t h, uint32_t num, uint32_t den, uint32_t alpha) {
    @synchronized (BsLinearRender.class) {
        if (current) return fail("a linear project is already open");
        if (!w || !h || w > 4096 || h > 4096 || w * h > 4096 * 2160 || !num || !den || alpha > 1)
            return fail("invalid linear project dimensions, clock or background");
        BsLinearRender *r = [BsLinearRender new];
        if (!r || !bs_metal_device()) return fail("linear project requires Metal");
        r->width = w, r->height = h;
        r->num = num, r->den = den;
        r->transparent = alpha;
        current = r;
        generation = bs_handle_next_gen(generation);
        return generation;
    }
}

// Configure before output, or live for a preview through reset_glow.
static uint64_t set_glow(uint64_t handle, float strength, float radius, float threshold, float knee,
                         const float *tint, uint64_t n, bool live) {
    BsLinearRender *r = lookup(handle);
    if (!r) return fail("no linear project");
    if (r->finished) return fail("linear project is finished");
    if (live && strength == 0) {
        r->glow.strength = 0;
        return 1;
    }
    if (!live && r->output) return fail("configure the glow before opening linear output");
    if (!tint || n != 3) return fail("tint requires exactly three RGB fractions");
    BsOpticalGlow glow = {strength, radius, threshold, knee, {tint[0], tint[1], tint[2]}};
    if (!bs_optical_valid(glow))
        return fail("expected strength and RGB tint in 0..1, radius in 0..256 px, "
                    "threshold in 0..65504 and knee in 0..threshold");
    r->glow = glow;
    return 1;
}

BLOODSHOT_EXPORT uint64_t bloodshot_linear_optical_glow(uint64_t handle, float strength, float radius,
                                                   float threshold, float knee, const float *tint, uint64_t n) {
    @synchronized (BsLinearRender.class) {
        return set_glow(handle, strength, radius, threshold, knee, tint, n, false);
    }
}

BLOODSHOT_EXPORT uint64_t bloodshot_linear_reset_glow(uint64_t handle, float strength, float radius,
                                                  float threshold, float knee, const float *tint, uint64_t n) {
    @synchronized (BsLinearRender.class) {
        return set_glow(handle, strength, radius, threshold, knee, tint, n, true);
    }
}

BLOODSHOT_EXPORT void bloodshot_linear_close(uint64_t handle) {
    @autoreleasepool {
        @synchronized (BsLinearRender.class) {
            if (lookup(handle)) current = nil;
        }
    }
}

BLOODSHOT_EXPORT uint64_t bloodshot_linear_bind(uint64_t handle, uint32_t slot, const uint8_t *path, uint64_t n) {
    @autoreleasepool {
        @synchronized (BsLinearRender.class) {
            BsLinearRender *r = lookup(handle);
            char name[PATH_MAX], err[BS_ERR_CAP] = {};
            if (!r || r->output || r->finished || slot >= CAMERAS + PLATES || !filename(path, n, name))
                return fail("invalid linear source slot or path");
            if (slot < CAMERAS) {
                if (r->cameras[slot]) return fail("duplicate camera slot");
                BsLinearCameraInfo info = {};
                BsLinearCamera *c = bs_linear_camera_open(name, &info, err, sizeof(err));
                if (!c) return fail(err);
                if (info.width != r->width || info.height != r->height) {
                    bs_linear_camera_close(c);
                    return fail("camera size differs from canvas");
                }
                if (!bs_linear_camera_matches_rate(c, r->num, r->den, err, sizeof(err))) {
                    bs_linear_camera_close(c);
                    return fail(err);
                }
                if (!info.frame_count) {
                    bs_linear_camera_close(c);
                    return fail("no visible camera pictures");
                }
                r->cameras[slot] = c;
                return info.frame_count;
            }
            // Legacy still slot 2..5 is cache slot 0..3: one dirty-aware budget.
            slot -= CAMERAS;
            bool had_cache = r->seq_cache != NULL;
            if (had_cache && bs_linear_seq_count(r->seq_cache, slot)) return fail("duplicate EXR slot");
            BsLinearSeqCache *cache = sequence(r);
            if (!cache) return fail("cannot allocate the EXR plate cache");
            if (!bs_linear_seq_bind_still(cache, slot, name, "", err, sizeof(err))) {
                if (!had_cache) {
                    bs_linear_seq_cache_destroy(r->seq_cache);
                    r->seq_cache = NULL;
                }
                return fail(err);
            }
            return 1;
        }
    }
}

// Bind a still, pattern or path list before or during a preview (draw's 2..17).
BLOODSHOT_EXPORT uint64_t bloodshot_linear_bind_seq(uint64_t handle, uint32_t slot, uint32_t kind,
                                                int64_t frame_origin, uint64_t count, const uint8_t *spec,
                                                uint64_t spec_n, const uint8_t *layer, uint64_t layer_n) {
    @autoreleasepool {
        @synchronized (BsLinearRender.class) {
            BsLinearRender *r = lookup(handle);
            char name[PATH_MAX], part[LAYER_CAP], err[BS_ERR_CAP] = {};
            if (!r || r->finished || r->count || (r->output && !r->preview) || slot >= BS_LINEAR_SEQ_SLOTS ||
                kind > SEQ_STREAM ||
                !layer_name(layer, layer_n, part) || !spec || !spec_n || spec_n > 4ULL * 1024 * 1024 ||
                memchr(spec, 0, spec_n))
                return fail("invalid linear sequence binding");
            uint32_t index = 0;
            if (kind == SEQ_STREAM) {
                if (!stream_index(spec, spec_n, &index)) return fail("expected a decimal stream sequence index 0..15");
            } else if (kind != SEQ_LIST) {
                if (!filename(spec, spec_n, name)) return fail("expected an absolute frame pattern or path");
            }
            bool had_cache = r->seq_cache != NULL;
            BsLinearSeqCache *cache = sequence(r);
            if (!cache) return fail("cannot allocate the linear sequence cache");
            bool ok;
            if (kind == SEQ_STREAM) {
                ok = bs_linear_seq_bind_stream(cache, slot, index, frame_origin, count, part, err, sizeof(err));
            } else if (kind == SEQ_LIST) {
                ok = bs_linear_seq_bind_list(cache, slot, (const char *)spec, (size_t)spec_n, part, err, sizeof(err));
            } else {
                ok = kind == SEQ_STILL
                         ? bs_linear_seq_bind_still(cache, slot, name, part, err, sizeof(err))
                         : bs_linear_seq_bind_pattern(cache, slot, name, frame_origin, count, part, err, sizeof(err));
            }
            uint64_t frames = ok ? bs_linear_seq_count(cache, slot) : 0;
            if (!ok || !frames) {
                if (!had_cache) {
                    bs_linear_seq_cache_destroy(r->seq_cache);
                    r->seq_cache = NULL;
                }
                return fail(ok ? "linear sequence bound no frames" : (*err ? err : "cannot bind the linear sequence"));
            }
            return frames;
        }
    }
}

static id<MTLTexture> surface(BsLinearRender *r) {
    MTLTextureDescriptor *d = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:MTLPixelFormatRGBA16Float
                                                                                width:r->width height:r->height mipmapped:NO];
    d.storageMode = MTLStorageModePrivate;
    d.usage = MTLTextureUsageShaderRead | MTLTextureUsageShaderWrite;
    return [bs_metal_device() newTextureWithDescriptor:d];
}

static bool same_stage_dir(DIR *seq, const char *stage, struct stat *dir) {
    struct stat path;
    return !fstat(dirfd(seq), dir) && !lstat(stage, &path) && S_ISDIR(path.st_mode) &&
           path.st_dev == dir->st_dev && path.st_ino == dir->st_ino &&
           dir->st_uid == geteuid() && (dir->st_mode & 0777) == 0700;
}

static bool same_stage(BsLinearRender *r, struct stat *dir) {
    return same_stage_dir(r->sequence, r->exr, dir);
}

static bool open_sequence(const uint8_t *path, uint64_t n, char stage[PATH_MAX],
                          uint64_t *out_next, uint64_t *out_end, DIR **out_seq) {
    // Mode 2 carries the absolute project range as two LE u64s before the directory.
    char name[PATH_MAX];
    if (!path || n <= 16 || !filename(path + 16, n - 16, name)) return false;
    uint64_t next = 0, end = 0;
    memcpy(&next, path, 8);
    memcpy(&end, path + 8, 8);
    if (next >= end || end - next > 10000) return false;
    size_t len = n - 16;
    while (len > 1 && name[len - 1] == '/') name[--len] = 0;
    // O_NOFOLLOW only protects the last component; don't accept a disguised link/.
    const char *leaf = strrchr(name, '/') + 1;
    if (!*leaf || !strcmp(leaf, ".") || !strcmp(leaf, "..") || strstr(name, "/../")) return false;
    int suffix = snprintf(NULL, 0, "/frame-%010llu.exr", (unsigned long long)(end - 1));
    if (suffix < 0 || len + (size_t)suffix >= PATH_MAX) return false;
    int fd = open(name, O_RDONLY | O_DIRECTORY | O_NOFOLLOW | O_CLOEXEC);
    if (fd < 0) return false;
    DIR *seq = fdopendir(fd);
    if (!seq) {
        close(fd);
        return false;
    }
    struct stat dir;
    bool ok = same_stage_dir(seq, name, &dir);
    if (ok) {
        errno = 0;
        for (struct dirent *e; (e = readdir(seq)); ) {
            if (strcmp(e->d_name, ".") && strcmp(e->d_name, "..")) {
                ok = false;
                break;
            }
        }
        if (ok && errno != 0) ok = false;
    }
    if (!ok) {
        closedir(seq);
        return false;
    }
    memcpy(stage, name, len + 1);
    *out_next = next;
    *out_end = end;
    *out_seq = seq;
    return true;
}

BLOODSHOT_EXPORT uint64_t bloodshot_linear_output(uint64_t handle, uint32_t mode, const uint8_t *path, uint64_t n) {
    @autoreleasepool {
        @synchronized (BsLinearRender.class) {
            BsLinearRender *r = lookup(handle);
            char name[PATH_MAX], err[BS_ERR_CAP] = {};
            if (!r || r->output || r->finished || r->preview || r->exr[0] || r->writer || r->sequence ||
                mode > EXR_SEQUENCE)
                return fail("invalid linear output");
            uint64_t next = 0, end = 0;
            DIR *seq = NULL;
            if (mode == EXR_SEQUENCE) {
                if (!open_sequence(path, n, name, &next, &end, &seq))
                    return fail("expected 1..10000 EXR frames in an empty, private (0700) absolute staging directory");
            } else if (!filename(path, n, name)) return fail("invalid linear output");
            id<MTLTexture> output = surface(r);
            id<MTLBuffer> invalid =
                [bs_metal_device() newBufferWithLength:sizeof(uint32_t) options:MTLResourceStorageModeShared];
            if (!output || !invalid) {
                if (seq) closedir(seq);
                return fail("cannot allocate linear output");
            }
            BsLinearWriter *writer = NULL;
            if (mode == MOVIE) {
                writer = bs_linear_writer_open(name, r->width, r->height, r->num, r->den, err, sizeof(err));
                if (!writer) return fail(err);
            }
            r->output = output;
            r->invalid = invalid;
            if (mode == EXR_SEQUENCE) {
                memcpy(r->exr, name, strlen(name) + 1);
                r->next = next;
                r->end = end;
                r->sequence = seq;
            } else if (mode == EXR_STILL) {
                memcpy(r->exr, name, n + 1);
            } else {
                r->writer = writer;
            }
            return 1;
        }
    }
}

// Allocate the interactive pair without a file destination.
BLOODSHOT_EXPORT uint64_t bloodshot_linear_preview_open(uint64_t handle) {
    @synchronized (BsLinearRender.class) {
        BsLinearRender *r = lookup(handle);
        if (!r) return fail("no linear project");
        if (r->preview) return 1;
        if (r->output || r->finished || r->exr[0] || r->writer) return fail("linear output is not open for preview");
        r->output = surface(r);
        r->invalid = [bs_metal_device() newBufferWithLength:sizeof(uint32_t) options:MTLResourceStorageModeShared];
        if (!r->output || !r->invalid) {
            r->output = nil;
            r->invalid = nil;
            return fail("cannot allocate linear preview");
        }
        r->preview = true;
        return 1;
    }
}

static id<MTLTexture> picture(BsLinearRender *r, uint32_t slot, uint64_t frame, char *err, size_t cap) {
    if (slot >= CAMERAS) {
        BsLinearSeqCache *cache = sequence(r);
        if (!cache) {
            bs_err_set(err, cap, "cannot allocate the linear sequence cache");
            return nil;
        }
        return bs_linear_seq_fetch(cache, slot - CAMERAS, frame, err, cap);
    }
    if (!r->cameras[slot]) return nil;
    Picture *free_slot = NULL;
    for (size_t i = 0; i < BS_SIM_MAX; i++) {
        Picture *p = &r->cache[i];
        if (p->texture && p->camera == slot && p->picture == frame) {
            p->in_use = true;
            return p->texture;
        }
        if (!free_slot && !p->in_use) free_slot = p;
    }
    if (!free_slot) return nil;
    if (!free_slot->texture) free_slot->texture = surface(r);
    if (!free_slot->texture || !bs_linear_camera_read(r->cameras[slot], frame, 1, free_slot->texture, err, cap)) {
        free_slot->texture = nil;
        return nil;
    }
    free_slot->camera = slot;
    free_slot->picture = frame;
    free_slot->in_use = true;
    return free_slot->texture;
}

BLOODSHOT_EXPORT uint64_t bloodshot_linear_draw_mode(uint64_t handle, uint32_t slot, uint64_t frame,
                                                 float opacity, float stops, uint32_t mode) {
    @autoreleasepool {
        @synchronized (BsLinearRender.class) {
            BsLinearRender *r = lookup(handle);
            if (!r || !r->output || r->finished || r->count >= BS_SIM_MAX ||
                slot >= CAMERAS + BS_LINEAR_SEQ_SLOTS || !(opacity >= 0 && opacity <= 1) ||
                !(stops >= -16 && stops <= 16) || mode > BS_SIM_MATTE)
                return deny(r, "invalid linear layer");
            char err[BS_ERR_CAP] = {};
            id<MTLTexture> image = picture(r, slot, frame, err, sizeof(err));
            if (!image) return deny(r, *err ? err : "missing linear source or camera texture");
            r->layers[r->count] = (BsSimLayer){image, stops, opacity, (BsSimMode)mode};
            r->held[r->count++] = image;
            return 1;
        }
    }
}

// Encode stack and glow into r->output, releasing the frame on every path.
static bool encode(BsLinearRender *r, bool transparent, char *err, size_t cap) {
    id<MTLCommandBuffer> cb = [bs_metal_queue() commandBuffer];
    uint32_t *invalid = r->invalid.contents;
    bool ok = false;
    if (!invalid || r->invalid.length < sizeof(uint32_t)) bs_err_set(err, cap, "missing linear stack status word");
    else if (!cb) bs_err_set(err, cap, "cannot start linear composite");
    else {
        *invalid = 0;
        ok = bs_sim_encode(cb, transparent, r->layers, r->count, r->output, r->invalid, err, cap) &&
             (r->glow.strength <= 0 || bs_optical_encode(cb, r->output, r->glow, &r->field, err, cap)) &&
             bs_metal_finish(cb, "linear composite failed", err, cap);
        if (ok && *invalid) {
            bs_err_set(err, cap, "linear plate contains nonfinite pixels or invalid alpha");
            ok = false;
        }
    }
    release(r);
    return ok;
}

// Write r->output to its destination; EXR staging is addressed by file ID.
static bool store(BsLinearRender *r, char *err, size_t cap) {
    if (r->sequence) {
        struct stat dir;
        if (!same_stage(r, &dir)) {
            bs_err_set(err, cap, "EXR staging directory changed");
            return false;
        }
        char frame[PATH_MAX];
        int len = snprintf(frame, sizeof(frame), "/.vol/%u/%llu/frame-%010llu.exr",
                           (unsigned)dir.st_dev, dir.st_ino, r->next);
        if (len < 0 || len >= PATH_MAX) {
            bs_err_set(err, cap, "invalid EXR frame path");
            return false;
        }
        if (!bs_linear_plate_write(frame, r->output, err, cap)) return false;
        r->next++;
        r->finished = r->next == r->end;
    } else if (r->exr[0]) {
        if (!bs_linear_plate_write(r->exr, r->output, err, cap)) return false;
        r->finished = true;
    } else if (!r->writer) {
        bs_err_set(err, cap, "no linear writer");
        return false;
    } else if (!bs_linear_writer_append(r->writer, r->output, err, cap)) {
        return false;
    }
    return true;
}

BLOODSHOT_EXPORT uint64_t bloodshot_linear_emit(uint64_t handle) {
    @autoreleasepool {
        @synchronized (BsLinearRender.class) {
            BsLinearRender *r = lookup(handle);
            char err[BS_ERR_CAP] = {};
            if (!r || !r->output || r->finished || r->preview) return deny(r, "linear output is not open");
            if (!encode(r, r->transparent, err, sizeof(err)) || !store(r, err, sizeof(err))) return deny(r, err);
            return 1;
        }
    }
}

BLOODSHOT_EXPORT uint64_t bloodshot_linear_emit_hash(uint64_t handle, uint8_t *sha_hex, uint64_t sha_len) {
    @autoreleasepool {
        @synchronized (BsLinearRender.class) {
            BsLinearRender *r = lookup(handle);
            char err[BS_ERR_CAP] = {}, hex[SHA_HEX + 1] = {};
            if (!r || !r->output || r->finished || r->preview || !sha_hex || sha_len != SHA_HEX)
                return deny(r, "invalid linear emit or SHA-256 slice");
            if (!encode(r, r->transparent, err, sizeof(err))) return deny(r, err);
            if (!bs_linear_plate_sha256(r->output, hex, err, sizeof(err))) return deny(r, err);
            if (!store(r, err, sizeof(err))) return deny(r, err);
            memcpy(sha_hex, hex, SHA_HEX);
            return 1;
        }
    }
}

// One preview frame: validate crop/buffer up front, encode, then optionally hash, convert, write EXR.
BLOODSHOT_EXPORT uint64_t bloodshot_linear_preview_emit(uint64_t handle, uint32_t transparent, uint32_t crop_x,
                                                    uint32_t crop_y, uint32_t crop_w, uint32_t crop_h,
                                                    uint32_t dst_w, uint32_t dst_h, uint8_t *bgra,
                                                    uint64_t bgra_len, const uint8_t *exr_path, uint64_t exr_n,
                                                    uint8_t *sha_hex, uint64_t sha_len) {
    @autoreleasepool {
        @synchronized (BsLinearRender.class) {
            BsLinearRender *r = lookup(handle);
            char name[PATH_MAX], err[BS_ERR_CAP] = {}, hex[SHA_HEX + 1] = {};
            bool want_sha = sha_len > 0;
            bool want_bgra = bgra_len > 0;
            bool want_exr = exr_n > 0;
            if (!r || !r->output || !r->preview || r->finished || transparent > 1 ||
                (want_sha && (!sha_hex || sha_len != SHA_HEX)) ||
                (want_bgra && !bgra) ||
                (want_exr && !filename(exr_path, exr_n, name)))
                return deny(r, "invalid linear preview frame");
            if (want_bgra) {
                if (!crop_w || !crop_h || (uint64_t)crop_x + crop_w > r->width ||
                    (uint64_t)crop_y + crop_h > r->height)
                    return deny(r, "expected a non-empty crop inside the source texture");
                const uint64_t pixels = (uint64_t)dst_w * dst_h;
                if (!dst_w || !dst_h || pixels > (uint64_t)SIZE_MAX / 4u)
                    return deny(r, "expected a nonzero BGRA8 destination size and buffer");
                if (pixels * 4u > bgra_len)
                    return deny(r, "BGRA8 destination is smaller than dst_w * dst_h * 4 bytes");
            }
            if (!encode(r, transparent != 0, err, sizeof(err))) return deny(r, err);
            if (want_sha && !bs_linear_plate_sha256(r->output, hex, err, sizeof(err))) return deny(r, err);
            if (want_bgra && !bs_linear_to_bgra8(r->output, transparent != 0, crop_x, crop_y, crop_w, crop_h, dst_w,
                                                 dst_h, bgra, (size_t)bgra_len, err, sizeof(err)))
                return deny(r, err);
            if (want_exr && !bs_linear_plate_write(name, r->output, err, sizeof(err))) return deny(r, err);
            if (want_sha) memcpy(sha_hex, hex, SHA_HEX);
            return 1;
        }
    }
}

BLOODSHOT_EXPORT uint64_t bloodshot_linear_cache_stats(uint64_t handle, uint64_t *stats, uint64_t len) {
    @synchronized (BsLinearRender.class) {
        BsLinearRender *r = lookup(handle);
        if (!r || !stats || len != META_CACHE) return fail("invalid linear cache statistics slice");
        BsLinearCacheStats s = {};
        if (r->seq_cache) s = bs_linear_seq_stats(r->seq_cache);
        uint64_t const v[META_CACHE] = {s.hits, s.misses, s.dirty_reloads, s.evictions,
                                        s.resident_frames, s.resident_bytes};
        for (size_t i = 0; i < META_CACHE; i++) {
            stats[i] = v[i];
        }
        return 1;
    }
}

BLOODSHOT_EXPORT uint64_t bloodshot_linear_finish(uint64_t handle) {
    @autoreleasepool {
        @synchronized (BsLinearRender.class) {
            BsLinearRender *r = lookup(handle);
            if (!r || r->count) return fail("unfinished linear frame");
            if (r->exr[0]) {
                if (!r->finished) return fail("incomplete linear EXR output");
                struct stat dir;
                if (r->sequence && !same_stage(r, &dir)) return fail("EXR staging directory changed");
                return 1;
            }
            if (!r->writer) return fail("no linear writer");
            char err[BS_ERR_CAP] = {};
            BsLinearWriter *writer = r->writer;
            r->writer = NULL;
            r->finished = true;
            return bs_linear_writer_finish(writer, err, sizeof(err)) ? 1 : fail(err);
        }
    }
}

#pragma GCC visibility pop