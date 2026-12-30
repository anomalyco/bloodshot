// Shared optional MTLBinaryArchive disk cache for macOS Metal compute pipelines.
// Keyed by SHA-256 of tag, compile options, device identity (and architecture for
// general compute libraries), macOS build (kern.osversion), and full MSL source.
// Uses cross-process flock stripes, 0600 atomic temp+rename, and fails open on
// BLOODSHOT_NO_CACHE, unwritable cache directories, or corrupt/stale archives.
// Compiled with: -std=c23 -fobjc-arc -Wall -Wextra -Werror

#import "metal_shared.h"
#import "pathtrace_cache.h"
#import <CommonCrypto/CommonDigest.h>

#include <errno.h>
#include <fcntl.h>
#include <limits.h>
#include <stdatomic.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/file.h>
#include <sys/stat.h>
#include <sys/sysctl.h>
#include <time.h>
#include <unistd.h>

#pragma GCC visibility push(hidden)

static _Atomic uint64_t g_archive_seq = 0u;

static inline double archive_ms_since(uint64_t t0) {
    return (double)(clock_gettime_nsec_np(CLOCK_MONOTONIC_RAW) - t0) * 1.0e-6;
}

static void sha256_update_bytes(CC_SHA256_CTX *ctx, const void *data, size_t len) {
    const uint8_t *p = (const uint8_t *)data;
    while (len > 0) {
        size_t chunk = len > (size_t)UINT32_MAX ? (size_t)UINT32_MAX : len;
        CC_SHA256_Update(ctx, p, (CC_LONG)chunk);
        p += chunk;
        len -= chunk;
    }
}

static void sha256_update_cstr(CC_SHA256_CTX *ctx, const char *s) {
    const char *v = s ? s : "";
    sha256_update_bytes(ctx, v, strlen(v) + 1u);
}

static BsMetalDigest sha256_finish_128(CC_SHA256_CTX *ctx) {
    uint8_t out[CC_SHA256_DIGEST_LENGTH];
    CC_SHA256_Final(out, ctx);
    BsMetalDigest d = {0, 0};
    memcpy(&d.hi, out, sizeof(d.hi));
    memcpy(&d.lo, out + sizeof(d.hi), sizeof(d.lo));
    return d;
}

BsMetalDigest bs_metal_source_digest(id<MTLDevice> device,
                                     const char *tag, size_t tag_len,
                                     const void *meta, size_t meta_len,
                                     bool include_arch,
                                     NSString *source) {
    CC_SHA256_CTX ctx;
    CC_SHA256_Init(&ctx);
    if (tag && tag_len > 0) sha256_update_bytes(&ctx, tag, tag_len);
    if (meta && meta_len > 0) sha256_update_bytes(&ctx, meta, meta_len);
    sha256_update_cstr(&ctx, device ? device.name.UTF8String : NULL);
    if (include_arch) {
        const char *arch = NULL;
        if (@available(macOS 14.0, *)) {
            arch = device ? device.architecture.name.UTF8String : NULL;
        }
        sha256_update_cstr(&ctx, arch);
    }
    char osver[64] = {0};
    size_t oslen = sizeof(osver) - 1u;
    if (sysctlbyname("kern.osversion", osver, &oslen, NULL, 0) == 0 && oslen > 0)
        CC_SHA256_Update(&ctx, osver, (CC_LONG)oslen);
    const uint8_t sep = 0xffu;
    CC_SHA256_Update(&ctx, &sep, 1);
    const char *utf8 = source ? source.UTF8String : NULL;
    if (utf8) {
        size_t len = strlen(utf8);
        uint64_t len64 = (uint64_t)len;
        CC_SHA256_Update(&ctx, &len64, (CC_LONG)sizeof(len64));
        sha256_update_bytes(&ctx, utf8, len);
    }
    return sha256_finish_128(&ctx);
}

BsMetalDigest bs_metal_library_digest(id<MTLDevice> device,
                                      MTLCompileOptions *options,
                                      NSString *source) {
    static const char tag[] = "bs-compute-archive-v1";
    uint64_t meta[12] = {0};
    meta[0] = 1u;
    meta[1] = device ? device.registryID : 0u;
    meta[2] = options ? 1u : 0u;
    if (options) {
        meta[3] = (uint64_t)options.languageVersion;
        meta[4] = options.preserveInvariance ? 1u : 0u;
        meta[5] = (uint64_t)options.libraryType;
        if (@available(macOS 13.3, *)) {
            meta[6] = (uint64_t)options.compileSymbolVisibility;
            meta[7] = options.allowReferencingUndefinedSymbols ? 1u : 0u;
            meta[11] = (uint64_t)options.maxTotalThreadsPerThreadgroup;
        }
        if (@available(macOS 15.0, *)) {
            meta[8] = (uint64_t)options.mathMode;
            meta[9] = (uint64_t)options.mathFloatingPointFunctions;
        } else {
#pragma clang diagnostic push
#pragma clang diagnostic ignored "-Wdeprecated-declarations"
            meta[8] = options.fastMathEnabled ? 1u : 0u;
#pragma clang diagnostic pop
        }
        if (@available(macOS 13.0, *)) {
            meta[10] = (uint64_t)options.optimizationLevel;
        }
    }
    uint8_t packed[sizeof(meta) + CC_SHA256_DIGEST_LENGTH];
    memcpy(packed, meta, sizeof(meta));
    size_t packed_len = sizeof(meta);
    NSDictionary<NSString *, NSObject *> *macros = options ? options.preprocessorMacros : nil;
    if (macros.count > 0) {
        CC_SHA256_CTX mctx;
        CC_SHA256_Init(&mctx);
        NSArray<NSString *> *keys = [macros.allKeys sortedArrayUsingSelector:@selector(compare:)];
        for (NSString *k in keys) {
            sha256_update_cstr(&mctx, k.UTF8String);
            NSObject *v = macros[k];
            sha256_update_cstr(&mctx, v ? v.description.UTF8String : NULL);
        }
        CC_SHA256_Final(packed + sizeof(meta), &mctx);
        packed_len = sizeof(packed);
    }
    return bs_metal_source_digest(device, tag, sizeof(tag), packed, packed_len, true, source);
}

NSURL *bs_metal_archive_url(const char *kind, BsMetalDigest digest,
                            NSString *const *names, size_t count) {
    if (!kind || !kind[0] || !names || count == 0 || (digest.hi == 0 && digest.lo == 0)) return nil;
    char dir[PATH_MAX], path[PATH_MAX];
    if (!bs_cache_dir(dir, sizeof(dir))) return nil;
    CC_SHA256_CTX ctx;
    CC_SHA256_Init(&ctx);
    const uint64_t hdr[3] = { digest.hi, digest.lo, (uint64_t)count };
    CC_SHA256_Update(&ctx, hdr, (CC_LONG)sizeof(hdr));
    for (size_t i = 0; i < count; ++i) {
        sha256_update_cstr(&ctx, names[i] ? names[i].UTF8String : NULL);
    }
    BsMetalDigest key = sha256_finish_128(&ctx);
    int n = snprintf(path, sizeof(path), "%s/compute-%s-%016llx%016llx.metallib",
                     dir, kind, (unsigned long long)key.hi, (unsigned long long)key.lo);
    if (n <= 0 || (size_t)n >= sizeof(path)) return nil;
    return [NSURL fileURLWithFileSystemRepresentation:path isDirectory:NO relativeToURL:nil];
}

static bool archive_try_load(id<MTLDevice> device,
                             NSArray<MTLComputePipelineDescriptor *> *descs,
                             NSURL *url, const char *dst,
                             id<MTLComputePipelineState> __strong *out) {
    struct stat st;
    if (stat(dst, &st) != 0 || !S_ISREG(st.st_mode) || st.st_size <= 0) return false;
    MTLBinaryArchiveDescriptor *ad = [MTLBinaryArchiveDescriptor new];
    ad.url = url;
    NSError *ignored = nil;
    id<MTLBinaryArchive> archive = [device newBinaryArchiveWithDescriptor:ad error:&ignored];
    if (!archive) return false;
    const NSUInteger count = descs.count;
    NSArray<id<MTLBinaryArchive>> *list = @[archive];
    for (NSUInteger i = 0; i < count; ++i) {
        MTLComputePipelineDescriptor *p = descs[i];
        p.binaryArchives = list;
        ignored = nil;
        id<MTLComputePipelineState> hit = [device newComputePipelineStateWithDescriptor:p
            options:MTLPipelineOptionFailOnBinaryArchiveMiss reflection:nil error:&ignored];
        if (!hit) {
            for (NSUInteger j = 0; j <= i; ++j) {
                descs[j].binaryArchives = @[];
                out[j] = nil;
            }
            return false;
        }
        out[i] = hit;
    }
    return true;
}

static bool archive_compile_direct(id<MTLDevice> device,
                                   NSArray<MTLComputePipelineDescriptor *> *descs,
                                   id<MTLComputePipelineState> __strong *out,
                                   NSError **err) {
    const NSUInteger count = descs.count;
    for (NSUInteger i = 0; i < count; ++i) {
        id<MTLComputePipelineState> pso = [device newComputePipelineStateWithDescriptor:descs[i]
            options:MTLPipelineOptionNone reflection:nil error:err];
        if (!pso) {
            for (NSUInteger j = 0; j < count; ++j) out[j] = nil;
            return false;
        }
        out[i] = pso;
    }
    return true;
}

// Serialize concurrent cold compiles of the same stripe so parallel test/film
// processes do not stampede MTLCompilerService. Fixed lock files are never
// unlinked to avoid POSIX flock unlink races; a read-only or sandboxed cache
// directory falls back cleanly to unlocked (-1).
static int archive_lock_acquire(const char *dir, const char *lock_name) {
    if (!dir || !lock_name || !lock_name[0]) return -1;
    char lockPath[PATH_MAX];
    int n = snprintf(lockPath, sizeof(lockPath), "%s/%s", dir, lock_name);
    if (n <= 0 || (size_t)n >= sizeof(lockPath)) return -1;
    int fd = open(lockPath, O_CREAT | O_RDWR | O_CLOEXEC, 0600);
    if (fd < 0) return -1;
    while (flock(fd, LOCK_EX) != 0) {
        if (errno == EINTR) continue;
        close(fd);
        return -1;
    }
    return fd;
}

static void archive_lock_release(int fd) {
    if (fd < 0) return;
    (void)flock(fd, LOCK_UN);
    close(fd);
}

bool bs_metal_archive_build(id<MTLDevice> device,
                            NSArray<MTLComputePipelineDescriptor *> *descs,
                            NSURL *url,
                            const BsMetalArchiveOpts *opts,
                            id<MTLComputePipelineState> __strong *out,
                            NSError **err) {
    const NSUInteger count = descs ? descs.count : 0u;
    if (out) {
        for (NSUInteger i = 0; i < count; ++i) out[i] = nil;
    }
    if (!device || count == 0u || !out) return false;
    const char *logPrefix = (opts && opts->log_prefix) ? opts->log_prefix : "metal: pso";
    const char *lockName = opts ? opts->lock_name : NULL;
    const char *tmpPrefix = (opts && opts->tmp_prefix) ? opts->tmp_prefix : "compute";
    const double libMs = opts ? opts->lib_ms : 0.0;
    const bool logInfo = getenv("BLOODSHOT_GPU_INFO") != NULL;
    const uint64_t tStart = logInfo ? clock_gettime_nsec_np(CLOCK_MONOTONIC_RAW) : 0;

    const char *dst = url ? url.fileSystemRepresentation : NULL;
    if (!dst) {
        bool ok = archive_compile_direct(device, descs, out, err);
        if (logInfo)
            fprintf(stderr, "%s hit=nocache lib_ms=%.1f pso_ms=%.1f\n",
                    logPrefix, libMs, archive_ms_since(tStart));
        return ok;
    }
    if (archive_try_load(device, descs, url, dst, out)) {
        if (logInfo)
            fprintf(stderr, "%s hit=warm lib_ms=%.1f pso_ms=%.1f\n",
                    logPrefix, libMs, archive_ms_since(tStart));
        return true;
    }
    NSURL *parent = url.URLByDeletingLastPathComponent;
    const char *dir = parent.fileSystemRepresentation;
    const bool writable = dir && access(dir, W_OK | X_OK) == 0;
    if (!writable) {
        bool ok = archive_compile_direct(device, descs, out, err);
        if (logInfo)
            fprintf(stderr, "%s hit=readonly lib_ms=%.1f pso_ms=%.1f\n",
                    logPrefix, libMs, archive_ms_since(tStart));
        return ok;
    }
    const uint64_t tLock = logInfo ? clock_gettime_nsec_np(CLOCK_MONOTONIC_RAW) : 0;
    int lockFd = archive_lock_acquire(dir, lockName);
    const double lockMs = logInfo ? archive_ms_since(tLock) : 0.0;
    if (lockFd >= 0 && archive_try_load(device, descs, url, dst, out)) {
        archive_lock_release(lockFd);
        if (logInfo)
            fprintf(stderr, "%s hit=waited lib_ms=%.1f lock_ms=%.1f pso_ms=%.1f\n",
                    logPrefix, libMs, lockMs, archive_ms_since(tStart) - lockMs);
        return true;
    }
    // Rebuild into a fresh empty archive on miss or corrupt/stale file so we
    // never keep broken entries when atomically replacing the cached path.
    // Pass a non-NULL NSError** because Metal's serializeToURL:error: can
    // dereference error on write failure.
    const uint64_t tAdd = logInfo ? clock_gettime_nsec_np(CLOCK_MONOTONIC_RAW) : 0;
    MTLBinaryArchiveDescriptor *ad = [MTLBinaryArchiveDescriptor new];
    NSError *archErr = nil;
    id<MTLBinaryArchive> archive = [device newBinaryArchiveWithDescriptor:ad error:&archErr];
    bool added = archive != nil;
    for (NSUInteger i = 0; added && i < count; ++i) {
        archErr = nil;
        if (![archive addComputePipelineFunctionsWithDescriptor:descs[i] error:&archErr])
            added = false;
    }
    const double addMs = logInfo ? archive_ms_since(tAdd) : 0.0;
    if (added) {
        char tmpPath[PATH_MAX];
        uint64_t seq = atomic_fetch_add_explicit(&g_archive_seq, 1u, memory_order_relaxed) + 1u;
        int tn = snprintf(tmpPath, sizeof(tmpPath), "%s/.%s-%ld-%llu-%u.tmp",
                          dir, tmpPrefix, (long)getpid(), (unsigned long long)seq, (unsigned)arc4random());
        if (tn > 0 && (size_t)tn < sizeof(tmpPath)) {
            NSURL *tmp = [NSURL fileURLWithFileSystemRepresentation:tmpPath isDirectory:NO relativeToURL:nil];
            // Concurrent film processes may populate the same key; always unlink on failure.
            archErr = nil;
            bool saved = [archive serializeToURL:tmp error:&archErr];
            if (saved) (void)chmod(tmpPath, 0600);
            if (!saved || rename(tmpPath, dst) != 0) unlink(tmpPath);
        }
        NSArray<id<MTLBinaryArchive>> *list = @[archive];
        for (NSUInteger i = 0; i < count; ++i) descs[i].binaryArchives = list;
    }
    archive_lock_release(lockFd);
    const uint64_t tPso = logInfo ? clock_gettime_nsec_np(CLOCK_MONOTONIC_RAW) : 0;
    bool ok = archive_compile_direct(device, descs, out, err);
    if (logInfo)
        fprintf(stderr, "%s hit=miss add=%d lib_ms=%.1f lock_ms=%.1f add_ms=%.1f pso_ms=%.1f\n",
                logPrefix, added ? 1 : 0, libMs, lockMs, addMs, archive_ms_since(tPso));
    return ok;
}

id<MTLLibrary> bs_metal_archive_open_library(id<MTLDevice> device, NSURL *url, double *out_lib_ms) {
    if (out_lib_ms) *out_lib_ms = 0.0;
    const char *dst = (device && url) ? url.fileSystemRepresentation : NULL;
    if (!dst) return nil;
    struct stat st;
    if (stat(dst, &st) != 0 || !S_ISREG(st.st_mode) || st.st_size <= 0) return nil;
    const bool measure = out_lib_ms && getenv("BLOODSHOT_GPU_INFO") != NULL;
    const uint64_t t0 = measure ? clock_gettime_nsec_np(CLOCK_MONOTONIC_RAW) : 0u;
    NSError *ignored = nil;
    id<MTLLibrary> lib = [device newLibraryWithURL:url error:&ignored];
    if (measure && lib) *out_lib_ms = archive_ms_since(t0);
    return lib;
}

bool bs_metal_archive_try_load_pipelines(id<MTLDevice> device,
                                         BsMetalDigest digest,
                                         const char *kind,
                                         NSString *const *names,
                                         size_t count,
                                         id<MTLComputePipelineState> __strong *out) {
    if (!device || !kind || !kind[0] || !names || !out || count == 0u) return false;
    for (size_t i = 0; i < count; ++i) out[i] = nil;
    NSURL *url = bs_metal_archive_url(kind, digest, names, count);
    if (!url) return false;
    double lib_ms = 0.0;
    id<MTLLibrary> lib = bs_metal_archive_open_library(device, url, &lib_ms);
    if (!lib) return false;
    NSMutableArray<MTLComputePipelineDescriptor *> *descs = [NSMutableArray arrayWithCapacity:count];
    for (size_t i = 0; i < count; ++i) {
        id<MTLFunction> fn = names[i] ? [lib newFunctionWithName:names[i]] : nil;
        if (!fn || fn.functionType != MTLFunctionTypeKernel) return false;
        MTLComputePipelineDescriptor *p = [MTLComputePipelineDescriptor new];
        p.computeFunction = fn;
        [descs addObject:p];
    }
    const bool logInfo = getenv("BLOODSHOT_GPU_INFO") != NULL;
    const uint64_t tPso = logInfo ? clock_gettime_nsec_np(CLOCK_MONOTONIC_RAW) : 0u;
    if (!archive_try_load(device, descs, url, url.fileSystemRepresentation, out)) return false;
    if (logInfo)
        fprintf(stderr, "metal: pso kind=%s n=%zu hit=warm lib_ms=%.1f pso_ms=%.1f\n",
                kind, count, lib_ms, archive_ms_since(tPso));
    return true;
}

bool bs_metal_archive_library_pipelines(id<MTLLibrary> lib,
                                        BsMetalDigest digest,
                                        const char *kind,
                                        NSString *const *names,
                                        size_t count,
                                        double lib_ms,
                                        id<MTLComputePipelineState> __strong *out,
                                        char *err_buf, size_t err_cap) {
    if (!lib || !lib.device || !kind || !kind[0] || !names || !out || count == 0u) {
        bs_err_set(err_buf, err_cap, "invalid Metal pipeline batch arguments");
        return false;
    }
    NSMutableArray<MTLComputePipelineDescriptor *> *descs = [NSMutableArray arrayWithCapacity:count];
    char what[160];
    for (size_t i = 0; i < count; ++i) {
        id<MTLFunction> fn = names[i] ? [lib newFunctionWithName:names[i]] : nil;
        if (!fn) {
            snprintf(what, sizeof(what), "missing Metal entry point %s",
                     names[i] ? names[i].UTF8String : "(nil)");
            bs_err_set(err_buf, err_cap, what);
            return false;
        }
        MTLComputePipelineDescriptor *p = [MTLComputePipelineDescriptor new];
        p.computeFunction = fn;
        [descs addObject:p];
    }
    NSURL *url = bs_metal_archive_url(kind, digest, names, count);
    uint32_t stripe = (uint32_t)((digest.hi ^ (digest.hi >> 32) ^ digest.lo ^ (digest.lo >> 32)) & 15u);
    char lock_name[48];
    char log_prefix[128];
    snprintf(lock_name, sizeof(lock_name), ".compute-compile-%x.lock", stripe);
    snprintf(log_prefix, sizeof(log_prefix), "metal: pso kind=%s n=%zu", kind, count);
    BsMetalArchiveOpts opts = {
        .log_prefix = log_prefix,
        .lock_name = lock_name,
        .tmp_prefix = "compute",
        .lib_ms = lib_ms,
    };
    NSError *err = nil;
    if (!bs_metal_archive_build(lib.device, descs, url, &opts, out, &err)) {
        if (count == 1u && names[0] && strcmp(kind, "single") == 0)
            snprintf(what, sizeof(what), "failed creating the Metal pipeline %s", names[0].UTF8String);
        else
            snprintf(what, sizeof(what), "failed creating the %s Metal pipelines", kind);
        bs_err_set_ns(err_buf, err_cap, what, err);
        return false;
    }
    return true;
}

#pragma GCC visibility pop
