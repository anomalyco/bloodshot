// Single-part, increasing-Y scanline EXR. Keep the file format separate from the
// ImageIO straight-alpha sRGB8 loader: a plate must never pass through a color conversion.
// This half owns the attributes, the chunk index, the public entrypoints and the writer.
// The channel table, pass selection, pixel transforms and parallel decode live in
// linear_exr_decode.m.
#include "linear_exr.h"
#include "linear_exr_internal.h"

#include <limits.h>
#include <math.h>
#include <stdlib.h>
#include <string.h>

#if !defined(_WIN32)
#include <fcntl.h>
#endif
#if defined(__APPLE__) || defined(__linux__)
#include <sys/uio.h>
#endif

#if !defined(_WIN32)
#pragma GCC visibility push(hidden)
#endif

#if defined(__BYTE_ORDER__) && __BYTE_ORDER__ != __ORDER_LITTLE_ENDIAN__
#error "OpenEXR words are little-endian"
#endif

static bool valid_info(const BsLinearExrInfo *info, Error e) {
    if (!info) return fail(e, "EXR: missing plate info");
    if (!info->width || !info->height || info->width > EXR_MAX_SIDE || info->height > EXR_MAX_SIDE ||
        (size_t)info->width * info->height > EXR_MAX_PIXELS)
        return fail(e, "EXR: dimensions exceed the 8192-side / 8192x4320 pixel budget or are empty");
    if (info->compression != BS_LINEAR_EXR_NONE && info->compression != BS_LINEAR_EXR_RLE &&
        info->compression != BS_LINEAR_EXR_ZIPS && info->compression != BS_LINEAR_EXR_ZIP)
        return fail(e, "EXR: only NONE, RLE, ZIPS and ZIP compression are supported");
    if (info->pixel_type != 0 && info->pixel_type != BS_LINEAR_EXR_HALF && info->pixel_type != BS_LINEAR_EXR_FLOAT)
        return fail(e, "EXR: pixel type must be HALF or FLOAT");
    if (info->channel_count > EXR_MAX_CHANNELS) return fail(e, "EXR: more than 64 channels");
    if (printable(info->color_interop_id, sizeof(info->color_interop_id)) == SIZE_MAX)
        return fail(e, "EXR: invalid colorInteropID");
    if (printable(info->layer, sizeof(info->layer)) == SIZE_MAX) return fail(e, "EXR: invalid layer name");
    if (info->has_chromaticities) {
        for (size_t i = 0; i < 8; i++)
            if (!isfinite(info->chromaticities[i])) return fail(e, "EXR: nonfinite chromaticities");
    }
    return true;
}

static bool valid_buffer(const BsLinearExrInfo *info, const void *rgba, size_t stride, size_t capacity, Error e) {
    if (!valid_info(info, e)) return false;
    size_t row = info->width * 8u;
    if (!rgba || ((uintptr_t)rgba & 1u) || (stride & 1u) || stride < row)
        return fail(e, "EXR: expected HALF-aligned RGBA and at least %zu bytes per row", row);
    if (capacity > PTRDIFF_MAX || capacity < row || info->height - 1u > (capacity - row) / stride)
        return fail(e, "EXR: invalid RGBA byte capacity for the frame and stride");
    return true;
}

// The header is read once into a bounded allocation that outlives parsing: channel names
// borrow it. Unknown attributes are never interpreted.
typedef struct {
    const char *name, *type;
    const uint8_t *data;
    uint32_t size;
} Attribute;

typedef struct {
    Attribute attrs[EXR_MAX_ATTRIBUTES];
    size_t count;
} Header;

static const char *take_name(const uint8_t **p, const uint8_t *end, size_t limit) {
    size_t left = (size_t)(end - *p);
    const uint8_t *nul = memchr(*p, 0, left > limit ? limit + 1 : left);
    if (!nul) return NULL;
    const char *name = (const char *)*p;
    *p = nul + 1;
    return name;
}

static const Attribute *find_attr(const Header *h, const char *name) {
    for (size_t i = 0; i < h->count; i++)
        if (!strcmp(h->attrs[i].name, name)) return &h->attrs[i];
    return NULL;
}

static bool matches(const Attribute *a, const char *type, uint32_t size) {
    return a && a->size == size && !strcmp(a->type, type);
}

static bool read_attrs(const uint8_t **cursor, const uint8_t *end, size_t limit, Header *h, Error e) {
    const uint8_t *p = *cursor;
    *h = (Header){0};
    for (;;) {
        const char *name = take_name(&p, end, limit);
        if (!name) return fail(e, "EXR: truncated header or oversized attribute name");
        if (!*name) break;
        if (h->count == EXR_MAX_ATTRIBUTES || find_attr(h, name))
            return fail(e, "EXR: duplicate attribute or more than 128 attributes");
        const char *type = take_name(&p, end, limit);
        if (!type || !*type || end - p < 4) return fail(e, "EXR: malformed attribute type or length");
        uint32_t size = word(p);
        p += 4;
        if (size > EXR_MAX_HEADER / 2 || size > (size_t)(end - p))
            return fail(e, "EXR: truncated attribute or metadata exceeds 32 KiB per field / 64 KiB total");
        h->attrs[h->count++] = (Attribute){name, type, p, size};
        p += size;
    }
    *cursor = p;
    return true;
}

static bool attr_eq(const Attribute *a, const char *s) {
    size_t n = strlen(s);
    return a && !strcmp(a->type, "string") && a->size == n && !memcmp(a->data, s, n);
}

static bool parse_header(uint8_t *bytes, size_t len, BsExrFile *f, const char *layer, size_t *used, Error e) {
    BsLinearExrInfo *info = &f->info;
    if (len < 8 || word(bytes) != EXR_MAGIC) return fail(e, "EXR: missing file signature");
    uint32_t version = word(bytes + 4);
    uint32_t allowed = EXR_TILED | EXR_LONG_NAMES | EXR_MULTIPART;
    if ((version & 0xffu) != 2 || (version & ~(0xffu | allowed)) ||
        ((version & EXR_MULTIPART) && (version & EXR_TILED)))
        return fail(e, "EXR: expected a non-deep v2 scanline, ONE_LEVEL tiled, or multi-part file");
    size_t limit = (version & EXR_LONG_NAMES) ? 255 : 31;
    f->multipart = (version & EXR_MULTIPART) != 0;
    const uint8_t *p = bytes + 8, *end = bytes + len;
    const char *req_layer = layer ? layer : "";
    const char *sub_layer = req_layer;
    Header h = {0};
    uint64_t skip_chunks = 0, total_chunks = 0;
    if (f->multipart) {
        if (printable(req_layer, EXR_LAYER_MAX + 1) == SIZE_MAX)
            return fail(e, "EXR: layer name must be at most 128 printable ASCII bytes");
        bool found = false, have_first = false;
        Header first = {0};
        uint32_t idx = 0;
        while (p < end && *p) {
            Header cur;
            if (!read_attrs(&p, end, limit, &cur, e)) return false;
            const Attribute *cc = find_attr(&cur, "chunkCount");
            const Attribute *nm = find_attr(&cur, "name");
            if (!matches(cc, "int", 4) || !word(cc->data) || (int32_t)word(cc->data) < 0)
                return fail(e, "EXR: multi-part header %u missing valid chunkCount", idx);
            if (!nm || strcmp(nm->type, "string") || !nm->size || memchr(nm->data, 0, nm->size))
                return fail(e, "EXR: multi-part header %u missing valid name", idx);
            uint32_t c = word(cc->data);
            if (!have_first) { first = cur; have_first = true; }
            if (!found && *req_layer) {
                size_t rlen = strlen(req_layer);
                if (nm->size == rlen && !memcmp(nm->data, req_layer, rlen)) {
                    h = cur;
                    f->part_index = idx;
                    f->named_part = true;
                    sub_layer = "";
                    skip_chunks = total_chunks;
                    found = true;
                } else if (rlen > nm->size && req_layer[nm->size] == '.' &&
                           !memcmp(nm->data, req_layer, nm->size)) {
                    h = cur;
                    f->part_index = idx;
                    f->named_part = true;
                    sub_layer = req_layer + nm->size + 1;
                    skip_chunks = total_chunks;
                    found = true;
                }
            }
            if ((uint64_t)c > (EXR_MAX_FILE / 8) - total_chunks)
                return fail(e, "EXR: multi-part chunk count exceeds budget");
            total_chunks += c;
            idx++;
        }
        if (p >= end || *p != 0 || !have_first)
            return fail(e, "EXR: truncated or empty multi-part header list");
        p++; // terminating NUL after the last part header
        if (!found) {
            h = first;
            f->part_index = 0;
            skip_chunks = 0;
        }
    } else {
        if (!read_attrs(&p, end, limit, &h, e)) return false;
    }
    *used = (size_t)(p - bytes);
    const Attribute *kind = find_attr(&h, "type");
    const Attribute *tiles = find_attr(&h, "tiles");
    if (find_attr(&h, "deepImageState") || find_attr(&h, "multiView") || find_attr(&h, "view"))
        return fail(e, "EXR: expected a single-view non-deep image");
    if (f->multipart) {
        if (attr_eq(kind, "tiledimage")) f->tiled = true;
        else if (attr_eq(kind, "scanlineimage")) f->tiled = false;
        else return fail(e, "EXR: multi-part type must be scanlineimage or tiledimage");
    } else if (version & EXR_TILED) {
        if (kind && !attr_eq(kind, "tiledimage")) return fail(e, "EXR: expected tiledimage type");
        f->tiled = true;
    } else {
        if ((kind && !attr_eq(kind, "scanlineimage")) || tiles)
            return fail(e, "EXR: expected a single-view scanline image");
        f->tiled = false;
    }
    if (f->tiled) {
        if (!matches(tiles, "tiledesc", 9)) return fail(e, "EXR: missing or malformed tiles attribute");
        f->tile_w = word(tiles->data);
        f->tile_h = word(tiles->data + 4);
        uint8_t mode = tiles->data[8];
        if (!f->tile_w || !f->tile_h || f->tile_w > EXR_MAX_SIDE || f->tile_h > EXR_MAX_SIDE ||
            (mode & 0x0fu) != 0)
            return fail(e, "EXR: only ONE_LEVEL tiles up to 8192 are supported");
    } else if (tiles) {
        return fail(e, "EXR: unexpected tiles attribute on scanline part");
    }
    const Attribute *unassoc = find_attr(&h, "unassociatedAlpha");
    const Attribute *oiio_unassoc = find_attr(&h, "oiio:UnassociatedAlpha");
    if ((unassoc && (!matches(unassoc, "int", 4) || word(unassoc->data) != 0)) ||
        (oiio_unassoc && (!matches(oiio_unassoc, "int", 4) || word(oiio_unassoc->data) != 0)))
        return fail(e, "EXR: unassociated alpha is unsupported");

    const Attribute *channels = find_attr(&h, "channels");
    const Attribute *compression = find_attr(&h, "compression"), *order = find_attr(&h, "lineOrder");
    if (!channels || strcmp(channels->type, "chlist")) return fail(e, "EXR: missing channel list");
    uint8_t max_order = (f->tiled || f->multipart) ? 2 : 0;
    if (!matches(compression, "compression", 1) || !matches(order, "lineOrder", 1) ||
        order->data[0] > max_order)
        return fail(e, "EXR: missing compression or unsupported lineOrder");
    info->compression = (BsLinearExrCompression)compression->data[0];

    const Attribute *data = find_attr(&h, "dataWindow"), *display = find_attr(&h, "displayWindow");
    if (!matches(data, "box2i", 16) || !matches(display, "box2i", 16) ||
        memcmp(data->data, display->data, 16) || word(data->data) || word(data->data + 4))
        return fail(e, "EXR: data and display windows must match and begin at (0,0)");
    uint32_t xmax = word(data->data + 8), ymax = word(data->data + 12);
    if (xmax >= EXR_MAX_SIDE || ymax >= EXR_MAX_SIDE) return fail(e, "EXR: invalid or oversized window");
    info->width = xmax + 1;
    info->height = ymax + 1;
    if (!bs_exr_channels(channels->data, channels->size, limit, f, e)) return false;
    info->channel_count = (uint32_t)f->channel_count;
    if ((uint64_t)info->height * (uint64_t)f->line_bytes > (uint64_t)EXR_MAX_FILE)
        return fail(e, "EXR: decompressed frame exceeds 512 MiB budget");

    const Attribute *aspect = find_attr(&h, "pixelAspectRatio"), *center = find_attr(&h, "screenWindowCenter");
    const Attribute *width = find_attr(&h, "screenWindowWidth");
    if (!matches(aspect, "float", 4) || word(aspect->data) != 0x3f800000 || !matches(center, "v2f", 8) ||
        !matches(width, "float", 4))
        return fail(e, "EXR: expected square pixels and screen window metadata");
    float xy[2], screen_width;
    memcpy(xy, center->data, 8);
    memcpy(&screen_width, width->data, 4);
    if (!isfinite(xy[0]) || !isfinite(xy[1]) || !isfinite(screen_width) || screen_width <= 0)
        return fail(e, "EXR: invalid screen window");

    const Attribute *id = find_attr(&h, "colorInteropID"), *chroma = find_attr(&h, "chromaticities");
    if (id) {
        if (strcmp(id->type, "string") || !id->size || id->size >= sizeof(info->color_interop_id) ||
            memchr(id->data, 0, id->size)) return fail(e, "EXR: malformed colorInteropID");
        memcpy(info->color_interop_id, id->data, id->size);
        info->color_interop_id[id->size] = '\0';
    }
    if (chroma) {
        if (!matches(chroma, "chromaticities", 32)) return fail(e, "EXR: malformed chromaticities");
        memcpy(info->chromaticities, chroma->data, 32);
        info->has_chromaticities = true;
    }
    if (!valid_info(info, e)) return false;
    if (f->tiled) {
        f->tiles_x = (info->width - 1) / f->tile_w + 1;
        f->tiles_y = (info->height - 1) / f->tile_h + 1;
        f->count = (size_t)f->tiles_x * (size_t)f->tiles_y;
    } else {
        f->count = (info->height - 1) / lines_per_chunk(f) + 1;
    }
    const Attribute *chunks = find_attr(&h, "chunkCount");
    if (chunks && (!matches(chunks, "int", 4) || (size_t)word(chunks->data) != f->count))
        return fail(e, "EXR: chunk count disagrees with the window");
    f->table_offset = (uint64_t)*used + skip_chunks * sizeof(uint64_t);
    f->data_start = (uint64_t)*used + (f->multipart ? total_chunks : (uint64_t)f->count) * sizeof(uint64_t);
    if (!bs_exr_select(f, sub_layer, e)) return false;
    if (f->named_part && *req_layer) memcpy(info->layer, req_layer, strlen(req_layer) + 1);
    return true;
}

static bool read_index(BsExrFile *f, const char *layer, Error e) {
    if (!bs_exr_fstat(f->fd, &f->before) || !f->before.regular || f->before.size < 9 ||
        f->before.size > EXR_MAX_FILE)
        return fail(e, "EXR: expected a regular file of at most 512 MiB with a header");
    size_t size = (size_t)f->before.size;
    size_t n = size < EXR_MAX_HEADER ? size : EXR_MAX_HEADER;
    f->header = malloc(n);
    if (!f->header) return fail(e, "EXR: cannot allocate header");
    size_t used = 0;
    if (!read_at(f->fd, f->header, n, 0, e) || !parse_header(f->header, n, f, layer, &used, e)) return false;
    if (f->data_start > size || f->count > (size - (size_t)f->table_offset) / sizeof(uint64_t))
        return fail(e, "EXR: truncated chunk index");
    size_t table = f->count * sizeof(uint64_t);
    f->offsets = malloc(table + sizeof(uint64_t));
    if (!f->offsets) return fail(e, "EXR: cannot allocate chunk index");
    if (!read_at(f->fd, f->offsets, table, f->table_offset, e)) return false;
    f->offsets[f->count] = size;
    if (f->tiled || f->multipart) {
        size_t hdr = chunk_header_bytes(f);
        for (size_t i = 0; i < f->count; i++) {
            uint64_t start = f->offsets[i];
            if (start < f->data_start || start > size || size - start <= hdr)
                return fail(e, "EXR: invalid offset for chunk %zu", i);
        }
        return true;
    }
    // Single-part scanline: authorize only packed, increasing records.
    if (f->offsets[0] != used + table) return fail(e, "EXR: invalid first chunk offset");
    for (size_t i = 0; i < f->count; i++) {
        uint64_t start = f->offsets[i], end = f->offsets[i + 1];
        size_t raw = chunk_bytes(f, i);
        if (end > size || end <= start + 8 || end - start - 8 > raw ||
            (f->info.compression == BS_LINEAR_EXR_NONE && end - start - 8 != raw))
            return fail(e, "EXR: invalid offset or length for chunk %zu", i);
    }
    return true;
}

static bool same_info(const BsLinearExrInfo *a, const BsLinearExrInfo *b) {
    return a->width == b->width && a->height == b->height && a->compression == b->compression &&
           a->pixel_type == b->pixel_type && a->channel_count == b->channel_count &&
           a->has_alpha == b->has_alpha && !strcmp(a->layer, b->layer) &&
           !strcmp(a->color_interop_id, b->color_interop_id) &&
           a->has_chromaticities == b->has_chromaticities &&
           (!a->has_chromaticities || !memcmp(a->chromaticities, b->chromaticities, sizeof(a->chromaticities)));
}

static bool stable(const BsExrFile *f) {
    BsExrStat now;
    return bs_exr_fstat(f->fd, &now) && bs_exr_same_stat(&f->before, &now);
}

static bool load(const char *path, BsLinearExrInfo *probe, const BsLinearExrInfo *expected,
                 const char *layer, void *rgba, size_t stride, Error e) {
    if (!path || !*path) return fail(e, "EXR: missing input path");
#if defined(_WIN32)
    BsExrFile f = {.fd = bs_media_open_read_nofollow(path)};
#else
    BsExrFile f = {.fd = open(path, O_RDONLY | O_CLOEXEC | O_NOFOLLOW | O_NONBLOCK)};
#endif
    if (f.fd < 0) {
        char why[256];
        return fail(e, "EXR: open failed: %s", bs_exr_io_error(why, sizeof why));
    }
    uint16_t *pixels = NULL;
    bool ok = read_index(&f, layer, e);
    if (ok && probe) {
        // Without read-ahead, checking eight bytes in each ZIPS/NONE record can
        // cost one cold disk request per scanline. Validation never relies on it.
        if (f.info.compression != BS_LINEAR_EXR_ZIP) {
#if defined(__APPLE__)
            struct radvisory hint = {.ra_offset = 0, .ra_count = (int)f.before.size};
            (void)fcntl(f.fd, F_RDADVISE, &hint);
#elif !defined(_WIN32)
            (void)posix_fadvise(f.fd, 0, 0, POSIX_FADV_WILLNEED);
#endif
            // Windows opens the plate with FILE_FLAG_SEQUENTIAL_SCAN instead.
        }
        size_t hdr_n = chunk_header_bytes(&f);
        for (size_t i = 0; ok && i < f.count; i++) {
            uint8_t record[24];
            ok = read_at(f.fd, record, hdr_n, f.offsets[i], e) && valid_record(&f, i, record, e);
        }
    } else if (ok) {
        if (!same_info(expected, &f.info)) {
            ok = fail(e, "EXR: layer, size, compression, channel types or color tags changed since probe");
        } else {
            pixels = malloc((size_t)f.info.width * f.info.height * 8);
            ok = pixels ? bs_exr_decode(&f, pixels, e) : fail(e, "EXR: cannot allocate decoded frame");
        }
    }
    if (ok && !stable(&f)) ok = fail(e, "EXR: input changed while reading");
    free(f.offsets);
    free(f.header);
    {
        char why[256];
        bool closed;
#if defined(_WIN32)
        closed = bs_media_close(f.fd);
#else
        closed = close(f.fd) == 0;
#endif
        if (!closed && ok) ok = fail(e, "EXR: closing input failed: %s", bs_exr_io_error(why, sizeof why));
    }

    // A bad last block must not publish any portion of this frame to the caller.
    if (ok && probe) {
        *probe = f.info;
    } else if (ok) {
        size_t bytes = f.info.width * 8u;
        for (size_t y = 0; y < f.info.height; y++)
            memcpy((uint8_t *)rgba + y * stride, (uint8_t *)pixels + y * bytes, bytes);
    }
    free(pixels);
    return ok;
}

bool bs_linear_exr_probe(const char *path, BsLinearExrInfo *out, char *err, size_t err_cap) {
    return bs_linear_exr_probe_layer(path, NULL, out, err, err_cap);
}

bool bs_linear_exr_probe_layer(const char *path, const char *layer, BsLinearExrInfo *out, char *err,
                               size_t err_cap) {
    Error e = error_buffer(err, err_cap);
    if (!out) return fail(e, "EXR: missing info destination");
    return load(path, out, NULL, layer, NULL, 0, e);
}

bool bs_linear_exr_read_into(const char *path, const BsLinearExrInfo *expected, void *rgba,
                             size_t row_bytes, size_t capacity, char *err, size_t err_cap) {
    Error e = error_buffer(err, err_cap);
    if (!valid_buffer(expected, rgba, row_bytes, capacity, e)) return false;
    return load(path, NULL, expected, expected->layer, rgba, row_bytes, e);
}

bool bs_linear_exr_read_layer_into(const char *path, const char *layer, const BsLinearExrInfo *expected,
                                   void *rgba, size_t row_bytes, size_t capacity, char *err, size_t err_cap) {
    Error e = error_buffer(err, err_cap);
    if (!valid_buffer(expected, rgba, row_bytes, capacity, e)) return false;
    return load(path, NULL, expected, layer ? layer : expected->layer, rgba, row_bytes, e);
}

// Write only the structural attributes and the supplied color tags. In particular,
// an untagged frame stays untagged rather than acquiring assumed display primaries.
typedef struct {
    uint8_t bytes[1024];
    size_t used;
} OutputHeader;

static bool attribute(OutputHeader *h, const char *name, const char *type, const void *data, uint32_t size) {
    size_t n = strlen(name) + 1, t = strlen(type) + 1;
    if (n + t + 4 + size >= sizeof(h->bytes) - h->used) return false; // reserve the terminator
    uint8_t *p = h->bytes + h->used;
    memcpy(p, name, n);
    memcpy(p + n, type, t);
    put_word(p + n + t, size);
    memcpy(p + n + t + 4, data, size);
    h->used += n + t + 4 + size;
    return true;
}

static bool make_header(OutputHeader *h, const BsLinearExrInfo *info, Error e) {
    uint32_t sample = info->pixel_type == BS_LINEAR_EXR_FLOAT ? BS_LINEAR_EXR_FLOAT : BS_LINEAR_EXR_HALF;
    put_word(h->bytes, EXR_MAGIC);
    put_word(h->bytes + 4, 2);
    h->used = 8;
    uint8_t channels[73] = {0};
    for (size_t i = 0; i < 4; i++) {
        uint8_t *ch = channels + i * 18;
        ch[0] = "ABGR"[i];
        put_word(ch + 2, sample);
        put_word(ch + 10, 1);
        put_word(ch + 14, 1);
    }
    uint8_t codec = (uint8_t)info->compression, order = 0;
    uint32_t box[] = {0, 0, info->width - 1, info->height - 1};
    float one = 1, center[] = {0, 0};
    uint32_t id_len = (uint32_t)strlen(info->color_interop_id);
    if (!attribute(h, "channels", "chlist", channels, sizeof(channels)) ||
        !attribute(h, "compression", "compression", &codec, 1) ||
        !attribute(h, "dataWindow", "box2i", box, 16) ||
        !attribute(h, "displayWindow", "box2i", box, 16) ||
        !attribute(h, "lineOrder", "lineOrder", &order, 1) ||
        !attribute(h, "pixelAspectRatio", "float", &one, 4) ||
        !attribute(h, "screenWindowCenter", "v2f", center, 8) ||
        !attribute(h, "screenWindowWidth", "float", &one, 4) ||
        (info->has_chromaticities && !attribute(h, "chromaticities", "chromaticities", info->chromaticities, 32)) ||
        (id_len && !attribute(h, "colorInteropID", "string", info->color_interop_id, id_len)))
        return fail(e, "EXR: output metadata exceeds the header budget");
    h->bytes[h->used++] = 0;
    return true;
}

static bool write_at(int fd, const uint8_t *p, size_t n, uint64_t offset, Error e) {
#if defined(_WIN32)
    if (!bs_media_pwrite(fd, p, n, offset)) {
        char why[256];
        return fail(e, "EXR: write failed at byte %llu: %s", (unsigned long long)offset,
                    bs_media_win32_error(why, sizeof why));
    }
    return true;
#else
    while (n) {
        ssize_t sent = pwrite(fd, p, n, (off_t)offset);
        if (sent < 0 && errno == EINTR) continue;
        if (sent <= 0) return fail(e, "EXR: write failed: %s", sent ? strerror(errno) : "no progress");
        p += sent;
        offset += (uint64_t)sent;
        n -= (size_t)sent;
    }
    return true;
#endif
}

typedef struct {
    const BsExrFile *file;
    const BsExrPlan *plan;
    const uint8_t *src;
    uint8_t *scratch, *records;
    size_t stride, raw, slot, first, n, workers;
} ExrWriteCtx;

static void write_batch_lane(void *ptr, unsigned lane) {
    const ExrWriteCtx *c = ptr;
    uint8_t *planes = c->scratch + (size_t)lane * 2 * c->raw;
    for (size_t j = lane; j < c->n; j += c->workers)
        bs_exr_pack_chunk(c->file, c->plan, c->src, c->stride, c->first + j,
                          planes, planes + c->raw, c->records + j * c->slot);
}

static bool write_frame(int fd, const BsLinearExrInfo *info, const void *pixels, size_t stride, Error e) {
    OutputHeader header;
    if (!make_header(&header, info, e) || !write_at(fd, header.bytes, header.used, 0, e)) return false;
    BsExrFile f = {.info = *info, .fd = fd};
    size_t sample = f.info.pixel_type == BS_LINEAR_EXR_FLOAT ? 4 : 2;
    f.line_bytes = (size_t)f.info.width * 4 * sample;
    f.count = (f.info.height - 1) / lines_per_chunk(&f) + 1;
    BsExrPlan plan = {0};
    for (size_t c = 0; c < 4; c++) {
        plan.offset[c] = (3 - c) * f.info.width * sample;
        plan.kind[c] = sample == 4 ? EXR_SAMPLE_FLOAT : EXR_SAMPLE_HALF;
    }
    size_t count = f.count, workers = bs_exr_workers(count);
    size_t raw = lines_per_chunk(&f) * f.line_bytes, slot = raw + 8;
    // Bound the number of pending records (<= 64 MiB above one record per lane),
    // even for an 8K FLOAT image. The workers only compress; a single writer
    // assigns all offsets in row order.
    size_t batch = workers * (lines_per_chunk(&f) == 1 ? 32 : 4);
    const size_t max_batch_bytes = 64u * 1024u * 1024u;
    if (batch > workers && batch > max_batch_bytes / slot) {
        size_t fit = max_batch_bytes / slot;
        batch = fit > workers ? fit : workers;
    }
    if (batch > count) batch = count;
    size_t table = count * sizeof(uint64_t);
    uint64_t *offsets = malloc(table + workers * 2 * raw + batch * slot);
    if (!offsets) return fail(e, "EXR: cannot allocate output buffers");
    uint8_t *scratch = (uint8_t *)offsets + table;
    uint8_t *records = scratch + workers * 2 * raw;
    uint64_t pos = header.used + table;
    bool ok = true;
    for (size_t first = 0; ok && first < count; first += batch) {
        size_t n = count - first < batch ? count - first : batch;
        size_t lanes = n < workers ? n : workers;
        ExrWriteCtx ctx = {&f, &plan, pixels, scratch, records, stride, raw, slot, first, n, lanes};
        bs_exr_parallel(lanes, write_batch_lane, &ctx);
#if defined(__APPLE__) || defined(__linux__)
        enum { EXR_IOV_MAX = 256 };
        struct iovec iov[EXR_IOV_MAX];
        for (size_t j = 0; ok && j < n;) {
            size_t cnt = 0;
            uint64_t start_pos = pos;
            while (j < n && cnt < EXR_IOV_MAX) {
                uint8_t *record = records + j * slot;
                uint32_t stored = word(record + 4);
                if (!stored) { ok = fail(e, "EXR: deflate failed at chunk %zu", first + j); break; }
                offsets[first + j] = pos;
                iov[cnt].iov_base = record;
                iov[cnt].iov_len = (size_t)stored + 8u;
                pos += (uint64_t)stored + 8u;
                cnt++;
                j++;
            }
            size_t idx = 0;
            while (ok && idx < cnt) {
                ssize_t sent = pwritev(fd, iov + idx, (int)(cnt - idx), (off_t)start_pos);
                if (sent < 0 && errno == EINTR) continue;
                if (sent <= 0) { ok = fail(e, "EXR: write failed: %s", sent ? strerror(errno) : "no progress"); break; }
                start_pos += (uint64_t)sent;
                size_t rem = (size_t)sent;
                while (idx < cnt && rem >= iov[idx].iov_len) { rem -= iov[idx].iov_len; idx++; }
                if (idx < cnt && rem > 0) {
                    iov[idx].iov_base = (uint8_t *)iov[idx].iov_base + rem;
                    iov[idx].iov_len -= rem;
                }
            }
        }
#else
        for (size_t j = 0; ok && j < n; j++) {
            const uint8_t *record = records + j * slot;
            uint32_t stored = word(record + 4);
            offsets[first + j] = pos;
            ok = stored ? write_at(fd, record, stored + 8, pos, e)
                        : fail(e, "EXR: deflate failed at chunk %zu", first + j);
            pos += stored + 8;
        }
#endif
    }
    if (ok) ok = write_at(fd, (const uint8_t *)offsets, table, header.used, e);
    free(offsets);
    return ok;
}

bool bs_linear_exr_write(const char *path, const BsLinearExrInfo *info, const void *rgba,
                         size_t row_bytes, size_t capacity, char *err, size_t err_cap) {
    Error e = error_buffer(err, err_cap);
    if (!valid_buffer(info, rgba, row_bytes, capacity, e)) return false;
    if (info->compression == BS_LINEAR_EXR_RLE)
        return fail(e, "EXR: writing supports only NONE, ZIPS and ZIP compression");
    if (info->layer[0]) return fail(e, "EXR: a written frame is top-level A, B, G, R; clear the layer");
    char parent[BS_EXR_PATH_MAX], name[BS_EXR_PATH_MAX];
    if (!path || !*path)
        return fail(e, "EXR: missing or oversized output path");
#if defined(_WIN32)
    if (!bs_media_split(path, parent, sizeof parent, name, sizeof name))
        return fail(e, "EXR: expected an output filename");
#else
    if (strlen(path) >= sizeof(parent)) return fail(e, "EXR: missing or oversized output path");
    memcpy(parent, path, strlen(path) + 1);
    char *slash = strrchr(parent, '/');
    const char *leaf = slash ? slash + 1 : parent;
    if (!leaf || !*leaf || !strcmp(leaf, ".") || !strcmp(leaf, ".."))
        return fail(e, "EXR: expected an output filename");
    if (strlen(leaf) >= sizeof(name)) return fail(e, "EXR: missing or oversized output path");
    memcpy(name, leaf, strlen(leaf) + 1);
    if (!slash) memcpy(parent, ".", 2);
    else if (slash == parent) memcpy(parent, "/", 2);
    else *slash = '\0';
#endif

    // Pin one directory for creation, exclusive publication, and error cleanup.
    // No destination name is visible until every record and the index are closed.
#if defined(_WIN32)
    BsMediaDir dir;
    if (!bs_media_dir_open(parent, &dir)) {
        char why[256];
        return fail(e, "EXR: cannot open output directory: %s", bs_media_win32_error(why, sizeof why));
    }
    char temp[48];
    bs_media_temp_name(temp, sizeof temp);
    int fd = bs_media_dir_create_exclusive(&dir, temp);
    if (fd < 0) {
        char why[256];
        fail(e, "EXR: cannot create temporary file: %s", bs_media_win32_error(why, sizeof why));
        bs_media_dir_close(&dir);
        return false;
    }
    bool ok = write_frame(fd, info, rgba, row_bytes, e);
    if (ok && !bs_media_fsync(fd)) {
        char why[256];
        ok = fail(e, "EXR: flushing output failed: %s", bs_media_win32_error(why, sizeof why));
    }
    {
        char why[256];
        if (!bs_media_close(fd) && ok)
            ok = fail(e, "EXR: closing output failed: %s", bs_media_win32_error(why, sizeof why));
    }
    if (ok && !bs_media_dir_publish_exclusive(&dir, temp, name)) {
        char why[256];
        ok = fail(e, "EXR: cannot publish new output: %s", bs_media_win32_error(why, sizeof why));
    }
    if (!ok) bs_media_dir_unlink(&dir, temp);
    bs_media_dir_close(&dir);
    return ok;
#else
    int dir = open(parent, O_RDONLY | O_DIRECTORY | O_CLOEXEC);
    if (dir < 0) return fail(e, "EXR: cannot open output directory: %s", strerror(errno));
    char temp[48];
    snprintf(temp, sizeof(temp), ".bm-exr-%08x%08x.tmp", arc4random(), arc4random());
    int fd = openat(dir, temp, O_WRONLY | O_CREAT | O_EXCL | O_CLOEXEC, 0600);
    if (fd < 0) {
        fail(e, "EXR: cannot create temporary file: %s", strerror(errno));
        close(dir);
        return false;
    }
    bool ok = write_frame(fd, info, rgba, row_bytes, e);
    if (ok && fsync(fd)) ok = fail(e, "EXR: flushing output failed: %s", strerror(errno));
    if (close(fd) && ok) ok = fail(e, "EXR: closing output failed: %s", strerror(errno));
#ifdef __APPLE__
    if (ok && renameatx_np(dir, temp, dir, name, RENAME_EXCL))
#else
    if (ok && renameat2(dir, temp, dir, name, RENAME_NOREPLACE))
#endif
        ok = fail(e, "EXR: cannot publish new output: %s", strerror(errno));
    if (!ok) unlinkat(dir, temp, 0);
    close(dir);
    return ok;
#endif
}

#if !defined(_WIN32)
#pragma GCC visibility pop
#endif
