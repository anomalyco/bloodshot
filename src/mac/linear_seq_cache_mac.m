// The resident half of a linear sequence: bound slots, frame-number arithmetic and an LRU of
// decoded plates. linear_plate_mac.m decodes and linear_exr.m reads the file; this file
// decides which frame is on the GPU and when it stops being there. See linear_seq_cache.h.

#import "linear_seq_cache.h"

#import "linear_plate.h"
#import "metal_shared.h"

#include "../plate_ipc.h"

#include <errno.h>
#include <limits.h>
#include <stdarg.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>

#pragma GCC visibility push(hidden)

enum {
    BS_SEQ_LAYER_CAP = 129, BS_SEQ_MAX_HASH = 12, // layer[129] as BsLinearExrInfo carries it; widest '#' run
    BS_SEQ_MAX_ENTRIES = 4096,                   // more resident frames than the slots can cycle through
};

struct BsLinearSeqCache {
    void *object; // the BsSeqCacheImpl, owned through __bridge_retained
};

typedef NS_ENUM(uint8_t, BsSeqKind) {
    BsSeqKindUnbound = 0, BsSeqKindStill, BsSeqKindPattern, BsSeqKindList, BsSeqKindStream
};

// A still keeps its path in head. A pattern keeps the whole printf format in head when
// hash_width is 0, and otherwise the text before the '#' run there and the text after it in
// tail. A list keeps one NUL-terminated path per picture in paths. A stream-plate source keeps only
// its source index; the picture's path is whatever the plate bridge hands back for that request.
__attribute__((visibility("hidden")))
@interface BsSeqSlot : NSObject {
@public
    BsSeqKind kind;
    char layer[BS_SEQ_LAYER_CAP];
    char head[PATH_MAX]; // still path, printf format, or hash prefix
    char tail[PATH_MAX]; // hash suffix
    int64_t origin;
    uint64_t count;
    uint32_t streamIndex; // BsSeqKindStream: the project's source index, not the slot
    uint32_t hash_width; // 0 for a printf pattern
    bool unsigned_conv;  // printf form: %u/%o/%x/%X rather than %d/%i
    NSArray *paths;
}
@end
@implementation BsSeqSlot
@end

typedef struct { // exactly the stat fields a hit has to agree on
    int64_t dev, ino, size, mtimeSec, mtimeNsec, ctimeSec, ctimeNsec;
} BsSeqIdentity;

// One resident frame; texture is the strong ARC reference that keeps its plate alive.
__attribute__((visibility("hidden")))
@interface BsSeqEntry : NSObject {
@public
    uint32_t slot;
    uint64_t picture, lastTick, bytes, generation; // generation: the stream plate on disk
    BOOL inUse;
    BsSeqIdentity identity;
}
@property (nonatomic, strong) id<MTLTexture> texture;
@end
@implementation BsSeqEntry
@end

// The whole cache lives in this object, so ARC owns every texture a resident frame holds and
// the C wrapper stays one retained pointer. tableData is open addressing over entry indices.
__attribute__((visibility("hidden")))
@interface BsSeqCacheImpl : NSObject {
@public
    uint32_t width, height;
    uint64_t frameBytes, budget, tick;
    BsLinearCacheStats stats;
    BsSeqSlot *slots[BS_LINEAR_SEQ_SLOTS];
    NSMutableArray *entries;  // BsSeqEntry, or NSNull at a hole
    NSMutableData *tableData; // int32_t: an entry index, -1 empty, -2 removed
    uint32_t capacity, tableMask, tombstones;
}
- (int32_t *)table;
@end
@implementation BsSeqCacheImpl
- (int32_t *)table { return (int32_t *)self->tableData.mutableBytes; }
@end

static void seq_errorv(char *err, size_t cap, const char *fmt, va_list args) {
    if (err && cap) vsnprintf(err, cap, fmt, args);
}
static bool seq_failf(char *err, size_t cap, const char *fmt, ...) __attribute__((format(printf, 3, 4)));
static bool seq_failf(char *err, size_t cap, const char *fmt, ...) {
    va_list args;
    va_start(args, fmt);
    seq_errorv(err, cap, fmt, args);
    va_end(args);
    return false;
}
// The same failure from a fetch, which has a texture to hand back instead of a bool.
static id<MTLTexture> seq_nilf(char *err, size_t cap, const char *fmt, ...) __attribute__((format(printf, 3, 4)));
static id<MTLTexture> seq_nilf(char *err, size_t cap, const char *fmt, ...) {
    va_list args;
    va_start(args, fmt);
    seq_errorv(err, cap, fmt, args);
    va_end(args);
    return nil;
}
static void seq_ok(char *err, size_t cap) {
    if (err && cap) err[0] = '\0';
}
static uint32_t seq_hash(uint32_t slot, uint64_t picture) {
    uint64_t hash = (picture ^ ((uint64_t)slot << 56)) * 0x9E3779B97F4A7C15ull;
    hash ^= hash >> 29;
    hash *= 0xBF58476D1CE4E5B9ull;
    return (uint32_t)(hash ^ (hash >> 32));
}
static BsSeqEntry *seq_entry_at(BsSeqCacheImpl *c, NSUInteger index) {
    if (index >= c->entries.count) return nil;
    id object = c->entries[index];
    return [object isKindOfClass:[BsSeqEntry class]] ? (BsSeqEntry *)object : nil;
}
// The cell holding (slot, picture), or the first removed/empty cell where an insert belongs.
static int32_t *seq_cell(BsSeqCacheImpl *c, uint32_t slot, uint64_t picture) {
    int32_t *table = [c table];
    int32_t *hole = NULL;
    for (uint32_t i = seq_hash(slot, picture) & c->tableMask, step = 0; step <= c->tableMask;
         step++, i = (i + 1) & c->tableMask) {
        int32_t v = table[i];
        if (v == -1) return hole ? hole : &table[i];
        if (v == -2) {
            if (!hole) hole = &table[i];
            continue;
        }
        BsSeqEntry *entry = seq_entry_at(c, (NSUInteger)v);
        if (!entry) {
            table[i] = -2;
            c->tombstones += 1;
            if (!hole) hole = &table[i];
            continue;
        }
        if (entry->slot == slot && entry->picture == picture) return &table[i];
    }
    return hole;
}
// Rebuild the open-addressing table without tombstones (and grow if needed).
static void seq_rehash(BsSeqCacheImpl *c) {
    uint32_t size = c->tableMask + 1;
    uint32_t need = (uint32_t)(c->stats.resident_frames * 2 + 16);
    while (size < need) size <<= 1;
    NSMutableData *fresh = [NSMutableData dataWithLength:(NSUInteger)size * sizeof(int32_t)];
    memset(fresh.mutableBytes, 0xFF, (NSUInteger)size * sizeof(int32_t));
    int32_t *table = (int32_t *)fresh.mutableBytes;
    uint32_t mask = size - 1;
    for (NSUInteger idx = 0; idx < c->entries.count; idx++) {
        BsSeqEntry *entry = seq_entry_at(c, idx);
        if (!entry) continue;
        for (uint32_t i = seq_hash(entry->slot, entry->picture) & mask, step = 0; step <= mask;
             step++, i = (i + 1) & mask) {
            if (table[i] == -1) {
                table[i] = (int32_t)idx;
                break;
            }
        }
    }
    c->tableData = fresh;
    c->tableMask = mask;
    c->tombstones = 0;
}
static int32_t seq_take_index(BsSeqCacheImpl *c) {
    for (NSUInteger i = 0; i < c->entries.count; i++)
        if (!seq_entry_at(c, i)) return (int32_t)i;
    if (c->entries.count >= (NSUInteger)c->capacity) return -1;
    [c->entries addObject:(id)[NSNull null]];
    return (int32_t)(c->entries.count - 1);
}
static void seq_release_index(BsSeqCacheImpl *c, int32_t index) {
    if (index >= 0) c->entries[(NSUInteger)index] = (id)[NSNull null];
}
// Drops the least recently used frame this frame did not ask for. False when every resident
// frame is in use, which only a budget below the frame's own use count reaches.
static bool seq_evict_one(BsSeqCacheImpl *c) {
    BsSeqEntry *victim = nil;
    NSUInteger victimIndex = 0;
    for (NSUInteger i = 0; i < c->entries.count; i++) {
        BsSeqEntry *entry = seq_entry_at(c, i);
        if (entry && !entry->inUse && (!victim || entry->lastTick < victim->lastTick)) {
            victim = entry;
            victimIndex = i;
        }
    }
    if (!victim) return false;
    int32_t *cell = seq_cell(c, victim->slot, victim->picture);
    if (cell && *cell >= 0) {
        *cell = -2;
        c->tombstones += 1;
    }
    c->stats.resident_bytes -= victim->bytes;
    c->stats.resident_frames -= 1;
    c->stats.evictions += 1;
    victim.texture = nil; // hand the plate back before the index can be reused
    seq_release_index(c, (int32_t)victimIndex);
    return true;
}
// Rebinding a slot recycles exactly that slot's frames and leaves every other slot resident.
// Fails closed without evicting anything if any resident frame for the slot is still in use.
static bool seq_evict_slot(BsSeqCacheImpl *c, uint32_t slot) {
    for (NSUInteger i = 0; i < c->entries.count; i++) {
        BsSeqEntry *entry = seq_entry_at(c, i);
        if (entry && entry->slot == slot && entry->inUse) return false;
    }
    for (NSUInteger i = 0; i < c->entries.count; i++) {
        BsSeqEntry *entry = seq_entry_at(c, i);
        if (!entry || entry->slot != slot) continue;
        int32_t *cell = seq_cell(c, entry->slot, entry->picture);
        if (cell && *cell >= 0) {
            *cell = -2;
            c->tombstones += 1;
        }
        c->stats.resident_bytes -= entry->bytes;
        c->stats.resident_frames -= 1;
        entry.texture = nil;
        seq_release_index(c, (int32_t)i);
    }
    return true;
}
static BsSeqCacheImpl *seq_target(BsLinearSeqCache *cache, uint32_t slot, const char *layer, char *err, size_t cap) {
    BsSeqCacheImpl *c = cache ? (__bridge BsSeqCacheImpl *)cache->object : nil;
    if (!c) { seq_failf(err, cap, "missing linear sequence cache"); return nil; }
    if (slot >= BS_LINEAR_SEQ_SLOTS) {
        seq_failf(err, cap, "sequence slot %u is outside 0..%d", slot, BS_LINEAR_SEQ_SLOTS - 1);
        return nil;
    }
    if (layer && strlen(layer) >= BS_SEQ_LAYER_CAP) {
        seq_failf(err, cap, "sequence layer name is longer than 128 bytes");
        return nil;
    }
    return c;
}
static BsSeqSlot *seq_new_slot(BsSeqKind kind, const char *layer) {
    BsSeqSlot *bound = [BsSeqSlot new];
    bound->kind = kind;
    memcpy(bound->layer, layer ? layer : "", strlen(layer ? layer : "") + 1);
    return bound;
}
static bool seq_install(BsSeqCacheImpl *c, uint32_t slot, BsSeqSlot *bound, char *err, size_t cap) {
    if (!seq_evict_slot(c, slot))
        return seq_failf(err, cap, "sequence slot %u has active frames in use", slot);
    c->slots[slot] = bound;
    return true;
}
static bool seq_range_ok(int64_t origin, uint64_t count) {
    if (!count) return false;
    uint64_t span = count - 1;
    return span <= (uint64_t)INT64_MAX && (origin <= 0 || (int64_t)span <= INT64_MAX - origin);
}
static bool seq_resolve(BsSeqSlot *slot, uint32_t index, uint64_t picture, char *path, char *err, size_t cap) {
    int length = -1;
    switch (slot->kind) {
    case BsSeqKindStill: length = snprintf(path, PATH_MAX, "%s", slot->head); break;
    case BsSeqKindPattern: {
        int64_t value = slot->origin + (int64_t)picture;
        if (slot->hash_width) { // '-' then the magnitude zero-padded to the '#' width: -50 -> -0050
            uint64_t magnitude = value < 0 ? (uint64_t)(-(value + 1)) + 1u : (uint64_t)value;
            length = snprintf(path, PATH_MAX, "%s%s%0*llu%s", slot->head, value < 0 ? "-" : "",
                              (int)slot->hash_width, (unsigned long long)magnitude, slot->tail);
        } else if (slot->unsigned_conv) {
            length = snprintf(path, PATH_MAX, slot->head, (unsigned long long)value);
        } else {
            length = snprintf(path, PATH_MAX, slot->head, (long long)value);
        }
        break;
    }
    case BsSeqKindList: {
        if (picture >= (uint64_t)slot->paths.count)
            return seq_failf(err, cap, "sequence slot %u has no picture %llu", index, (unsigned long long)picture);
        NSData *data = (NSData *)slot->paths[(NSUInteger)picture];
        if (data.length < 2 || data.length >= PATH_MAX)
            return seq_failf(err, cap, "sequence slot %u has no usable path for picture %llu", index, (unsigned long long)picture);
        memcpy(path, data.bytes, data.length);
        length = (int)data.length - 1;
        break;
    }
    default: return seq_failf(err, cap, "sequence slot %u is not bound", index);
    }
    if (length < 0 || (size_t)length >= PATH_MAX) return seq_failf(err, cap, "sequence frame path is longer than PATH_MAX");
    if (path[0] != '/') return seq_failf(err, cap, "sequence frame path is not absolute: %s", path);
    return true;
}
// Exactly one integer conversion: the spec is rebuilt as %<flags><width>[.<prec>]ll<c>, so
// only an int64 reaches snprintf and %n, %s and %p can never be expressed. %% stays literal.
static bool seq_parse_printf(BsSeqSlot *slot, const char *pattern, char *err, size_t cap) {
    size_t n = strlen(pattern), at = SIZE_MAX;
    for (size_t i = 0; i < n; i++) {
        if (pattern[i] != '%') continue;
        if (i + 1 < n && pattern[i + 1] == '%') { i++; continue; }
        if (at != SIZE_MAX) return seq_failf(err, cap, "sequence pattern has more than one %% conversion");
        at = i;
    }
    if (at == SIZE_MAX) return seq_failf(err, cap, "sequence pattern has no frame number");
    size_t i = at + 1, digits = 0;
    while (i < n && strchr("-+ 0#", pattern[i])) i++;
    while (i < n && pattern[i] >= '0' && pattern[i] <= '9') {
        if (++digits > 4) return seq_failf(err, cap, "sequence pattern frame width is too wide");
        i++;
    }
    if (i < n && pattern[i] == '.') {
        i++;
        digits = 0;
        while (i < n && pattern[i] >= '0' && pattern[i] <= '9') {
            if (++digits > 4) return seq_failf(err, cap, "sequence pattern frame precision is too wide");
            i++;
        }
    }
    size_t spec = i; // where the length modifier, ours to set, would be
    if (i < n && strchr("hljztL", pattern[i])) {
        char length = pattern[i++];
        if (i < n && pattern[i] == length && (length == 'h' || length == 'l')) i++;
    }
    if (i >= n) return seq_failf(err, cap, "sequence pattern ends inside its format specifier");
    char conversion = pattern[i];
    if (!strchr("diuoxX", conversion))
        return seq_failf(err, cap, "sequence pattern conversion %%%c is not an integer frame number", conversion);
    if (memchr(pattern + at, '#', spec - at) && !strchr("oxX", conversion))
        return seq_failf(err, cap, "sequence pattern cannot pad %%#%c", conversion);
    slot->unsigned_conv = !strchr("di", conversion);
    // For signed decimal %d/%0Nd (no +/space/-/precision/# flags), use the hash path so negative
    // frame numbers keep '-' outside zero-padding (e.g. %04d at -50 -> -0050), matching '#' patterns.
    if (!slot->unsigned_conv && !memchr(pattern + at + 1, '.', spec - at - 1) &&
        !memchr(pattern + at + 1, '-', spec - at - 1) && !memchr(pattern + at + 1, '+', spec - at - 1) &&
        !memchr(pattern + at + 1, ' ', spec - at - 1)) {
        size_t wpos = at + 1;
        bool zpad = (wpos < spec && pattern[wpos] == '0');
        if (zpad) wpos++;
        unsigned long width = 0;
        bool all_digits = true;
        for (size_t k = wpos; k < spec; k++) {
            if (pattern[k] < '0' || pattern[k] > '9') { all_digits = false; break; }
            width = width * 10 + (unsigned long)(pattern[k] - '0');
        }
        if (all_digits && (zpad || width == 0) && width <= 64) {
            size_t hlen = 0, tlen = 0;
            for (size_t k = 0; k < at; k++) {
                if (hlen + 1 >= PATH_MAX) return seq_failf(err, cap, "sequence pattern is longer than PATH_MAX");
                slot->head[hlen++] = pattern[k];
                if (pattern[k] == '%' && k + 1 < at && pattern[k + 1] == '%') k++;
            }
            slot->head[hlen] = '\0';
            for (size_t k = i + 1; k < n; k++) {
                if (tlen + 1 >= PATH_MAX) return seq_failf(err, cap, "sequence pattern is longer than PATH_MAX");
                slot->tail[tlen++] = pattern[k];
                if (pattern[k] == '%' && k + 1 < n && pattern[k + 1] == '%') k++;
            }
            slot->tail[tlen] = '\0';
            slot->hash_width = width ? (uint32_t)width : 1u;
            return true;
        }
    }
    if (spec + 3 + (n - i) > PATH_MAX) return seq_failf(err, cap, "sequence pattern is longer than PATH_MAX");
    memcpy(slot->head, pattern, spec);
    slot->head[spec] = 'l';
    slot->head[spec + 1] = 'l';
    slot->head[spec + 2] = conversion;
    memcpy(slot->head + spec + 3, pattern + i + 1, n - i);
    return true;
}
// One run of '#' one to twelve wide is the frame number: 1 pads to one digit, 4 to four.
static bool seq_parse_hash(BsSeqSlot *slot, const char *pattern, char *err, size_t cap) {
    size_t n = strlen(pattern), at = SIZE_MAX, run = 0;
    for (size_t i = 0; i < n; i++) {
        if (pattern[i] != '#') continue;
        size_t end = i;
        while (end < n && pattern[end] == '#') end++;
        if (run) return seq_failf(err, cap, "sequence pattern has more than one # run");
        at = i;
        run = end - i;
        i = end - 1;
    }
    if (!run) return seq_failf(err, cap, "sequence pattern has no frame number");
    if (run > (size_t)BS_SEQ_MAX_HASH)
        return seq_failf(err, cap, "sequence pattern pads a frame with %zu # digits, at most %d", run, BS_SEQ_MAX_HASH);
    memcpy(slot->head, pattern, at);
    slot->head[at] = '\0';
    snprintf(slot->tail, PATH_MAX, "%s", pattern + at + run);
    slot->hash_width = (uint32_t)run;
    return true;
}
// First and last picture: a pattern that can never address a file fails at bind time.
static bool seq_check_samples(BsSeqSlot *slot, uint32_t index, char *err, size_t cap) {
    uint64_t pictures[2] = {0, slot->count - 1};
    char path[PATH_MAX];
    for (size_t i = 0; i < 2; i++)
        if (!seq_resolve(slot, index, pictures[i], path, err, cap)) return false;
    return true;
}
BsLinearSeqCache *bs_linear_seq_cache_create(uint32_t width, uint32_t height, size_t budget_bytes) {
    if (!width || !height || width > 8192 || height > 8192 || (uint64_t)width * height > 8192ull * 4320ull)
        return NULL;
    BsLinearSeqCache *cache = calloc(1, sizeof *cache);
    if (!cache) return NULL;
    BsSeqCacheImpl *c = [BsSeqCacheImpl new];
    c->width = width; c->height = height;
    c->frameBytes = (uint64_t)width * height * 8u;
    uint64_t budget = budget_bytes ? (uint64_t)budget_bytes : 512ull * 1024 * 1024;
    c->budget = budget > c->frameBytes ? budget : c->frameBytes;
    uint64_t frames = c->budget / c->frameBytes;
    c->capacity = (uint32_t)(frames > BS_SEQ_MAX_ENTRIES ? BS_SEQ_MAX_ENTRIES : frames);
    uint32_t tableSize = 64;
    while (tableSize < c->capacity * 2) tableSize <<= 1;
    c->tableData = [NSMutableData dataWithLength:(NSUInteger)tableSize * sizeof(int32_t)];
    memset(c->tableData.mutableBytes, 0xFF, (NSUInteger)tableSize * sizeof(int32_t));
    c->tableMask = tableSize - 1;
    c->entries = [NSMutableArray array]; // grown on demand, a hole per evicted frame
    cache->object = (__bridge_retained void *)c;
    return cache;
}
void bs_linear_seq_cache_destroy(BsLinearSeqCache *cache) {
    if (!cache) return;
    id held = (__bridge_transfer id)cache->object; // releases every slot and resident plate
    (void)held;
    free(cache);
}
bool bs_linear_seq_bind_pattern(BsLinearSeqCache *cache, uint32_t slot, const char *pattern,
                                int64_t frame_origin, uint64_t count, const char *layer, char *err, size_t cap) {
    BsSeqCacheImpl *c = seq_target(cache, slot, layer, err, cap);
    if (!c) return false;
    if (!pattern || !*pattern) return seq_failf(err, cap, "missing sequence pattern");
    if (!seq_range_ok(frame_origin, count)) return seq_failf(err, cap, "sequence frame range does not fit int64");
    size_t length = strlen(pattern);
    if (length >= PATH_MAX) return seq_failf(err, cap, "sequence pattern is longer than PATH_MAX");
    if (pattern[0] != '/') return seq_failf(err, cap, "sequence pattern must be an absolute path");

    BsSeqSlot *bound = seq_new_slot(BsSeqKindPattern, layer);
    bound->origin = frame_origin;
    bound->count = count;
    bool printfForm = false; // a live % makes it printf form; a pattern that only escapes %% is not
    for (size_t i = 0; i < length && !printfForm; i++) {
        if (pattern[i] != '%') continue;
        if (pattern[i + 1] == '%') i++;
        else printfForm = true;
    }
    if (printfForm) {
        if (!seq_parse_printf(bound, pattern, err, cap)) return false;
        if (bound->unsigned_conv && frame_origin < 0)
            return seq_failf(err, cap, "an unsigned frame format cannot address a negative origin");
    } else if (!seq_parse_hash(bound, pattern, err, cap)) {
        return false;
    }
    if (!seq_check_samples(bound, slot, err, cap)) return false;
    if (!seq_install(c, slot, bound, err, cap)) return false;
    seq_ok(err, cap);
    return true;
}
bool bs_linear_seq_bind_list(BsLinearSeqCache *cache, uint32_t slot, const char *paths_nl, size_t len,
                             const char *layer, char *err, size_t cap) {
    BsSeqCacheImpl *c = seq_target(cache, slot, layer, err, cap);
    if (!c) return false;
    if (!paths_nl || !len) return seq_failf(err, cap, "missing frame path list");
    NSMutableArray *paths = [NSMutableArray array];
    for (size_t i = 0; i < len;) {
        size_t end = i;
        while (end < len && paths_nl[end] != '\n') end++;
        if (end > i && paths_nl[end - 1] == '\r') end--;
        if (end > i) {
            size_t width = end - i;
            unsigned long number = (unsigned long)paths.count + 1;
            if (paths_nl[i] != '/') return seq_failf(err, cap, "frame path %lu in the list is not absolute", number);
            if (width >= PATH_MAX) return seq_failf(err, cap, "frame path %lu is longer than PATH_MAX", number);
            if (memchr(paths_nl + i, '\0', width)) return seq_failf(err, cap, "frame path %lu holds a NUL byte", number);
            NSMutableData *data = [NSMutableData dataWithLength:width + 1];
            memcpy(data.mutableBytes, paths_nl + i, width);
            [paths addObject:data];
        }
        i = end + 1;
    }
    if (!paths.count) return seq_failf(err, cap, "frame path list holds no paths");
    BsSeqSlot *bound = seq_new_slot(BsSeqKindList, layer);
    bound->paths = paths;
    bound->count = (uint64_t)paths.count;
    if (!seq_check_samples(bound, slot, err, cap)) return false;
    if (!seq_install(c, slot, bound, err, cap)) return false;
    seq_ok(err, cap);
    return true;
}
bool bs_linear_seq_bind_still(BsLinearSeqCache *cache, uint32_t slot, const char *path,
                              const char *layer, char *err, size_t cap) {
    BsSeqCacheImpl *c = seq_target(cache, slot, layer, err, cap);
    if (!c) return false;
    if (!path || !*path) return seq_failf(err, cap, "missing still frame path");
    if (path[0] != '/') return seq_failf(err, cap, "still frame path is not absolute: %s", path);
    size_t length = strlen(path);
    if (length >= PATH_MAX) return seq_failf(err, cap, "still frame path is longer than PATH_MAX");
    BsSeqSlot *bound = seq_new_slot(BsSeqKindStill, layer);
    bound->count = 1;
    memcpy(bound->head, path, length + 1);
    if (!seq_install(c, slot, bound, err, cap)) return false;
    seq_ok(err, cap);
    return true;
}
// A stream-plate source has no local paths: the plate bridge owns the files and names each in its reply.
bool bs_linear_seq_bind_stream(BsLinearSeqCache *cache, uint32_t slot, uint32_t index,
                             int64_t frame_origin, uint64_t count, const char *layer,
                             char *err, size_t cap) {
    BsSeqCacheImpl *c = seq_target(cache, slot, layer, err, cap);
    if (!c) return false;
    if (index > (uint32_t)BS_PLATE_MAX_INDEX)
        return seq_failf(err, cap, "stream sequence index %u is outside 0..%d", index, BS_PLATE_MAX_INDEX);
    if (!seq_range_ok(frame_origin, count))
        return seq_failf(err, cap, "sequence frame range does not fit int64");
    BsSeqSlot *bound = seq_new_slot(BsSeqKindStream, layer);
    bound->origin = frame_origin;
    bound->count = count;
    bound->streamIndex = index;
    if (!seq_install(c, slot, bound, err, cap)) return false;
    seq_ok(err, cap);
    return true;
}
id<MTLTexture> bs_linear_seq_fetch(BsLinearSeqCache *cache, uint32_t slot, uint64_t picture, char *err, size_t cap) {
    BsSeqCacheImpl *c = seq_target(cache, slot, NULL, err, cap);
    if (!c) return nil;
    BsSeqSlot *bound = c->slots[slot];
    if (!bound || bound->kind == BsSeqKindUnbound) return seq_nilf(err, cap, "sequence slot %u is not bound", slot);
    if (picture >= bound->count)
        return seq_nilf(err, cap, "sequence slot %u holds %llu frames, picture %llu is past the end", slot,
                        (unsigned long long)bound->count, (unsigned long long)picture);
    int32_t *cell = seq_cell(c, slot, picture);
    BsSeqEntry *entry = cell && *cell >= 0 ? seq_entry_at(c, (NSUInteger)*cell) : nil;
    char path[PATH_MAX] = {0};
    BsSeqIdentity identity = {0};
    uint64_t generation = 0;
    bool hit;
    if (bound->kind == BsSeqKindStream) {
        BsPlateAnswer answer = {0};
        if (!bs_plate_fetch(bound->streamIndex, picture, entry ? entry->generation : 0, &answer, err, cap))
            return nil;
        hit = answer.kind == BS_PLATE_HIT;
        generation = answer.generation;
        if (!hit) memcpy(path, answer.path, strlen(answer.path) + 1);
    } else {
        if (!seq_resolve(bound, slot, picture, path, err, cap)) return nil;

        // lstat, not stat: a symlinked frame is not a frame, matching the plate reader's O_NOFOLLOW.
        struct stat st;
        if (lstat(path, &st) != 0) {
            int code = errno;
            return seq_nilf(err, cap, "sequence frame %s: %s", path, strerror(code));
        }
        if (!S_ISREG(st.st_mode)) return seq_nilf(err, cap, "sequence frame %s is not a regular file", path);
        identity = (BsSeqIdentity){(int64_t)st.st_dev, (int64_t)st.st_ino, (int64_t)st.st_size,
                                  (int64_t)st.st_mtimespec.tv_sec, (int64_t)st.st_mtimespec.tv_nsec,
                                  (int64_t)st.st_ctimespec.tv_sec, (int64_t)st.st_ctimespec.tv_nsec};
        hit = entry && memcmp(&entry->identity, &identity, sizeof identity) == 0;
    }
    if (hit && entry && entry.texture) {
        c->stats.hits += 1;
        entry->lastTick = ++c->tick;
        entry->inUse = YES;
        seq_ok(err, cap);
        return entry.texture;
    }
    if (!path[0]) // a hit without a resident plate leaves no path to decode
        return seq_nilf(err, cap, "sequence slot %u has no resident picture %llu", slot, (unsigned long long)picture);
    id<MTLTexture> plate = bs_linear_plate_read_layer(path, bound->layer, c->width, c->height, err, cap);
    if (!plate) return nil; // a failed reload leaves every resident frame exactly as it was
    if (entry) {            // same path, new bytes: swap the plate and the identity in place
        entry.texture = plate;
        entry->identity = identity;
        entry->generation = generation;
        c->stats.dirty_reloads += 1;
        entry->lastTick = ++c->tick;
        entry->inUse = YES;
        seq_ok(err, cap);
        return entry.texture;
    }
    while (c->stats.resident_bytes + c->frameBytes > c->budget && seq_evict_one(c)) continue;
    c->stats.misses += 1;
    // Every other resident frame is in use this frame: hand the plate back uncached rather
    // than let the cache grow past the budget the caller asked for.
    int32_t fresh = c->stats.resident_bytes + c->frameBytes > c->budget ? -1 : seq_take_index(c);
    if (fresh >= 0) {
        if ((uint64_t)c->tombstones + c->stats.resident_frames + 1 >= ((uint64_t)c->tableMask + 1) / 2)
            seq_rehash(c);
        cell = seq_cell(c, slot, picture);
        if (!cell) {
            seq_rehash(c);
            cell = seq_cell(c, slot, picture);
        }
        BsSeqEntry *added = [BsSeqEntry new];
        added->slot = slot;
        added->picture = picture;
        added->inUse = YES;
        added->lastTick = ++c->tick;
        added->bytes = c->frameBytes;
        added->identity = identity;
        added->generation = generation;
        added.texture = plate;
        c->entries[(NSUInteger)fresh] = added;
        if (cell) {
            if (*cell == -2 && c->tombstones > 0) c->tombstones -= 1;
            *cell = fresh;
        }
        c->stats.resident_frames += 1;
        c->stats.resident_bytes += c->frameBytes;
    }
    seq_ok(err, cap);
    return plate;
}
void bs_linear_seq_end_frame(BsLinearSeqCache *cache) {
    BsSeqCacheImpl *c = cache ? (__bridge BsSeqCacheImpl *)cache->object : nil;
    if (!c) return;
    for (NSUInteger i = 0; i < c->entries.count; i++) {
        BsSeqEntry *entry = seq_entry_at(c, i);
        if (entry) entry->inUse = NO;
    }
}
BsLinearCacheStats bs_linear_seq_stats(const BsLinearSeqCache *cache) {
    BsLinearCacheStats none = {0, 0, 0, 0, 0, 0};
    BsSeqCacheImpl *c = cache ? (__bridge BsSeqCacheImpl *)cache->object : nil;
    return c ? c->stats : none;
}
uint64_t bs_linear_seq_count(const BsLinearSeqCache *cache, uint32_t slot) {
    BsSeqCacheImpl *c = cache ? (__bridge BsSeqCacheImpl *)cache->object : nil;
    return !c || slot >= BS_LINEAR_SEQ_SLOTS || !c->slots[slot] ? 0 : c->slots[slot]->count;
}
#pragma GCC visibility pop