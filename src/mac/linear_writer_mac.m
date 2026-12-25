// Opt-in camera master path. Only the Y416 buffers cross into AVFoundation.
#import <AVFoundation/AVFoundation.h>
#import <IOSurface/IOSurface.h>
#import <VideoToolbox/VideoToolbox.h>

#import "linear_writer.h"
#import "metal_shared.h"

#include <errno.h>
#include <sys/stat.h>
#include <time.h>
#include <unistd.h>

#pragma GCC visibility push(hidden)

enum {
    MaxPixels = 4096 * 2160,
    MaxBuffers = 6,                 // bounded Y416 pool, including the buffer being packed
    MaxSurface = 72 * 1024 * 1024,
    ReadySeconds = 10,
    DrainSeconds = 30
};

__attribute__((visibility("hidden")))
@interface BsProResWriter : NSObject {
@public
    NSString *stage, *partial, *failure;
    uint32_t width, height, frames;
    CMTime duration;
    id<MTLComputePipelineState> pipeline;
    id<MTLBuffer> invalid;
    CVPixelBufferPoolRef pool;

    dispatch_queue_t queue;
    AVAssetWriter *movie;
    AVAssetWriterInput *input;
    bool timed_out;
}
@end

@implementation BsProResWriter
- (void)dealloc {
    if (pool) CVPixelBufferPoolRelease(pool);
}
@end

static NSString *av_error(NSString *what, NSError *error) {
    return error ? [NSString stringWithFormat:@"%@: %@", what, error.localizedDescription] : what;
}

// A stalled codec service must not hold the caller indefinitely. After a timeout
// only queued cleanup may touch the AV objects. Blocks retain their own inputs;
// neither a borrowed texture nor a caller's diagnostic buffer crosses this queue.
static NSString *run(BsProResWriter *w, NSString *what, NSString *(^work)(void)) {
    dispatch_semaphore_t done = dispatch_semaphore_create(0);
    __block NSString *error = nil;
    dispatch_async(w->queue, ^{
        @autoreleasepool {
            @try {
                error = work();
            } @catch (NSException *exception) {
                error = exception.reason ?: exception.name;
            }
            dispatch_semaphore_signal(done);
        }
    });
    // Cleanup still queues behind an abandoned call, without a second wait.
    if (w->timed_out || dispatch_semaphore_wait(done, dispatch_time(DISPATCH_TIME_NOW, (ReadySeconds + 1) * NSEC_PER_SEC))) {
        w->timed_out = true;
        return [what stringByAppendingString:@" timed out"];
    }
    return error;
}

static void discard(BsProResWriter *w) {
    if (!w || !w->partial) return;
    // The requested stage is never a cleanup target, even if it appeared mid-write.
    run(w, @"ProRes cancellation", ^NSString *{
        @try {
            if (w->movie.status == AVAssetWriterStatusWriting) [w->movie cancelWriting];
        } @finally {
            unlink(w->partial.fileSystemRepresentation);
        }
        return nil;
    });
    if (w->timed_out) unlink(w->partial.fileSystemRepresentation);
}

// Clip straight RGB for display before the Rec.709 transfer and matrix. Clipping
// Y' and chroma independently instead shifts the hue of bright highlights.
// Check the original half bits so fast math cannot optimize away NaN/Inf checks.
static NSString *bs_msl_linear_writer_pack(void) {
    static const char k_msl[] = {
#embed "shaders/linear_writer_pack.metal.inc"
    };
    static NSString *s;
    if (!s) s = bs_embed_msl(k_msl, sizeof(k_msl));
    return s;
}

static NSString *start(BsProResWriter *w) {
    NSError *error = nil;
    w->movie = [[AVAssetWriter alloc] initWithURL:[NSURL fileURLWithPath:w->partial]
                                         fileType:AVFileTypeQuickTimeMovie error:&error];
    if (!w->movie) return av_error(@"cannot create ProRes movie", error);
    w->movie.directoryForTemporaryFiles = w->movie.outputURL.URLByDeletingLastPathComponent;
    NSDictionary *settings = @{
        AVVideoCodecKey: AVVideoCodecTypeAppleProRes4444,
        AVVideoWidthKey: @(w->width), AVVideoHeightKey: @(w->height),
        AVVideoColorPropertiesKey: @{
            AVVideoColorPrimariesKey: AVVideoColorPrimaries_ITU_R_709_2,
            AVVideoTransferFunctionKey: AVVideoTransferFunction_ITU_R_709_2,
            AVVideoYCbCrMatrixKey: AVVideoYCbCrMatrix_ITU_R_709_2
        },
        AVVideoCompressionPropertiesKey: @{
            (id)kVTCompressionPropertyKey_AlphaChannelMode: (id)kVTAlphaChannelMode_StraightAlpha
        }
    };
    w->input = [AVAssetWriterInput assetWriterInputWithMediaType:AVMediaTypeVideo outputSettings:settings];
    if (!w->input || ![w->movie canAddInput:w->input])
        return av_error(@"cannot add ProRes 4444 input", w->movie.error);
    w->movie.movieTimeScale = w->duration.timescale;
    w->input.mediaTimeScale = w->duration.timescale;
    [w->movie addInput:w->input];
    if (![w->movie startWriting]) return av_error(@"cannot start ProRes writer", w->movie.error);
    [w->movie startSessionAtSourceTime:kCMTimeZero];
    return w->movie.status == AVAssetWriterStatusWriting ? nil : av_error(@"cannot start ProRes session", w->movie.error);
}

static NSString *prepare(BsProResWriter *w, const char *path, uint32_t num, uint32_t den) {
    if (!w->width || !w->height || w->width > 4096 || w->height > 4096 || w->width * w->height > MaxPixels)
        return @"expected dimensions up to 4096 per axis and 4096x2160 total pixels";
    if (!num || !den) return @"expected positive rational frame rate";
    uint32_t a = num, b = den;
    while (b) {
        uint32_t rem = a % b;
        a = b;
        b = rem;
    }
    num /= a;
    den /= a;
    if (num > INT32_MAX || den > INT32_MAX) return @"frame rate exceeds the movie timebase";
    w->duration = CMTimeMake(den, (int32_t)num);

    w->stage = path && path[0] == '/' ? [NSString stringWithUTF8String:path] : nil;
    if (![w->stage.pathExtension.lowercaseString isEqual:@"mov"])
        return @"expected absolute UTF-8 .mov stage path";
    NSString *dir = w->stage.stringByDeletingLastPathComponent;
    struct stat st;
    if (lstat(dir.fileSystemRepresentation, &st) || !S_ISDIR(st.st_mode) || st.st_uid != geteuid() ||
        (st.st_mode & 0777) != 0700)
        return @"expected a private caller-owned staging directory (0700)";
    if (!lstat(w->stage.fileSystemRepresentation, &st) || errno != ENOENT)
        return @"ProRes stage already exists or is inaccessible";

    char msg[BS_ERR_CAP] = {0};
    w->pipeline = bs_metal_compile_pipeline(bs_msl_linear_writer_pack(), @"linear_to_y416", msg, sizeof(msg));
    if (!w->pipeline) return [NSString stringWithUTF8String:msg];
    w->invalid = [bs_metal_device() newBufferWithLength:sizeof(uint32_t) options:MTLResourceStorageModeShared];
    if (!w->invalid) return @"could not allocate ProRes validation flag";
    NSDictionary *attrs = @{
        (id)kCVPixelBufferPixelFormatTypeKey: @(kCVPixelFormatType_4444AYpCbCr16),
        (id)kCVPixelBufferWidthKey: @(w->width), (id)kCVPixelBufferHeightKey: @(w->height),
        (id)kCVPixelBufferIOSurfacePropertiesKey: @{},
        (id)kCVPixelBufferMetalCompatibilityKey: @YES
    };
    if (CVPixelBufferPoolCreate(NULL, NULL, (__bridge CFDictionaryRef)attrs, &w->pool) != kCVReturnSuccess)
        return @"could not create ProRes Y416 pool";
    w->queue = dispatch_queue_create("bloodshot.linear_writer", DISPATCH_QUEUE_SERIAL);
    NSString *leaf = [NSString stringWithFormat:@".%@.mov", NSUUID.UUID.UUIDString];
    w->partial = [dir stringByAppendingPathComponent:leaf];
    return run(w, @"ProRes start", ^{ return start(w); });
}

static NSString *pack(BsProResWriter *w, id<MTLTexture> src, CVPixelBufferRef pb) {
    IOSurfaceRef surface = CVPixelBufferGetIOSurface(pb);
    if (!surface || IOSurfaceGetAllocSize(surface) > MaxSurface ||
        CVPixelBufferGetPixelFormatType(pb) != kCVPixelFormatType_4444AYpCbCr16)
        return @"invalid or oversized ProRes Y416 surface";
    CVBufferSetAttachment(pb, kCVImageBufferColorPrimariesKey, kCVImageBufferColorPrimaries_ITU_R_709_2, kCVAttachmentMode_ShouldPropagate);
    CVBufferSetAttachment(pb, kCVImageBufferTransferFunctionKey,
                          kCVImageBufferTransferFunction_ITU_R_709_2, kCVAttachmentMode_ShouldPropagate);
    CVBufferSetAttachment(pb, kCVImageBufferYCbCrMatrixKey, kCVImageBufferYCbCrMatrix_ITU_R_709_2, kCVAttachmentMode_ShouldPropagate);
    CVBufferSetAttachment(pb, kCVImageBufferAlphaChannelModeKey,
                          kCVImageBufferAlphaChannelMode_StraightAlpha, kCVAttachmentMode_ShouldPropagate);

    MTLTextureDescriptor *desc = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:MTLPixelFormatRGBA16Unorm
        width:w->width height:w->height mipmapped:NO];
    desc.storageMode = MTLStorageModeShared;
    desc.usage = MTLTextureUsageShaderWrite;
    id<MTLTexture> dst = [bs_metal_device() newTextureWithDescriptor:desc iosurface:surface plane:0];
    if (!dst) return @"could not bind ProRes Y416 surface";
    char msg[BS_ERR_CAP] = {0};
    id<MTLCommandBuffer> cb = [bs_metal_queue() commandBuffer];
    id<MTLComputeCommandEncoder> enc = bs_metal_compute(cb, "ProRes Y416", msg, sizeof(msg));
    if (!enc) return [NSString stringWithUTF8String:msg];
    uint32_t *invalid = w->invalid.contents;
    *invalid = 0;
    [enc setComputePipelineState:w->pipeline];
    [enc setTexture:src atIndex:0];
    [enc setTexture:dst atIndex:1];
    [enc setBuffer:w->invalid offset:0 atIndex:0];
    bs_metal_dispatch(enc, w->width, w->height);
    if (!bs_metal_finish(cb, "ProRes Y416 conversion failed", msg, sizeof(msg)))
        return [NSString stringWithUTF8String:msg];
    if (*invalid) return @"expected finite linear RGBA with alpha in 0..1";
    return nil;
}

static NSString *append(BsProResWriter *w, id<MTLTexture> src) {
    if (!src || src.device != bs_metal_device() || src.textureType != MTLTextureType2D ||
        src.pixelFormat != MTLPixelFormatRGBA16Float || src.width != w->width || src.height != w->height ||
        src.framebufferOnly || (src.usage != MTLTextureUsageUnknown && !(src.usage & MTLTextureUsageShaderRead)))
        return @"expected a matching shader-readable RGBA16Float texture";
    if (w->frames == UINT32_MAX) return @"ProRes sample table exhausted";

    NSDictionary *limits = @{(id)kCVPixelBufferPoolAllocationThresholdKey: @(MaxBuffers)};
    CVPixelBufferRef pb = NULL;
    uint64_t deadline = clock_gettime_nsec_np(CLOCK_UPTIME_RAW) + ReadySeconds * NSEC_PER_SEC;
    for (;;) {
        CVReturn result = CVPixelBufferPoolCreatePixelBufferWithAuxAttributes(
            NULL, w->pool, (__bridge CFDictionaryRef)limits, &pb);
        if (result == kCVReturnSuccess) break;
        if (result != kCVReturnWouldExceedAllocationThreshold) return @"could not allocate ProRes Y416 buffer";
        if (clock_gettime_nsec_np(CLOCK_UPTIME_RAW) >= deadline) return @"ProRes Y416 pool timed out";
        usleep(500);
    }
    CMSampleBufferRef sample = NULL;
    CMVideoFormatDescriptionRef format = NULL;
    @try {
        NSString *error = pack(w, src, pb);
        if (error) return error;
        // Give every packet a duration, even if the first is also the last.
        CMTime pts = CMTimeMake(w->frames * w->duration.value, w->duration.timescale);
        CMSampleTimingInfo timing = {w->duration, pts, kCMTimeInvalid};
        if (CMVideoFormatDescriptionCreateForImageBuffer(NULL, pb, &format) != noErr ||
            CMSampleBufferCreateReadyWithImageBuffer(NULL, pb, format, &timing, &sample) != noErr)
            return @"could not create timed ProRes sample";
    } @finally {
        if (format) CFRelease(format);
        CVPixelBufferRelease(pb);
    }
    id timed_sample = CFBridgingRelease(sample);
    NSString *error = run(w, @"ProRes append", ^NSString *{
        uint64_t until = clock_gettime_nsec_np(CLOCK_UPTIME_RAW) + ReadySeconds * NSEC_PER_SEC;
        while (!w->input.readyForMoreMediaData) {
            if (w->movie.status != AVAssetWriterStatusWriting) return av_error(@"ProRes writer failed", w->movie.error);
            if (clock_gettime_nsec_np(CLOCK_UPTIME_RAW) >= until) return @"ProRes input readiness timed out";
            usleep(500);
        }
        if (![w->input appendSampleBuffer:(__bridge CMSampleBufferRef)timed_sample])
            return av_error(@"cannot append ProRes frame", w->movie.error);
        return nil;
    });
    if (!error) w->frames++;
    return error;
}

static NSString *finish(BsProResWriter *w) {
    if (w->failure) return w->failure;
    if (!w->frames) return @"cannot finish an empty ProRes movie";
    CMTime end = CMTimeMake(w->frames * w->duration.value, w->duration.timescale);
    dispatch_semaphore_t done = dispatch_semaphore_create(0);
    __block NSString *failure = nil;
    NSString *error = run(w, @"ProRes end session", ^NSString *{
        if (w->movie.status != AVAssetWriterStatusWriting) return av_error(@"ProRes writer failed", w->movie.error);
        [w->input markAsFinished];
        [w->movie endSessionAtSourceTime:end];
        [w->movie finishWritingWithCompletionHandler:^{
            if (w->movie.status != AVAssetWriterStatusCompleted)
                failure = av_error(@"ProRes finish failed", w->movie.error);
            dispatch_semaphore_signal(done);
        }];
        return nil;
    });
    if (error) return error;
    if (dispatch_semaphore_wait(done, dispatch_time(DISPATCH_TIME_NOW, DrainSeconds * NSEC_PER_SEC))) {
        w->timed_out = true;
        return @"ProRes drain timed out";
    }
    if (failure) return failure;
    if (renamex_np(w->partial.fileSystemRepresentation, w->stage.fileSystemRepresentation, RENAME_EXCL))
        return [NSString stringWithFormat:@"cannot install ProRes stage: %s", strerror(errno)];
    return nil;
}

BsLinearWriter *bs_linear_writer_open(const char *stage_path, uint32_t width, uint32_t height,
                                      uint32_t fps_num, uint32_t fps_den, char *err, size_t cap) {
    @autoreleasepool {
        BsProResWriter *w = [BsProResWriter new];
        w->width = width;
        w->height = height;
        @try {
            w->failure = prepare(w, stage_path, fps_num, fps_den);
        } @catch (NSException *exception) {
            w->failure = exception.reason ?: exception.name;
        }
        bs_err_set(err, err ? cap : 0, w->failure.UTF8String);
        if (w->failure) {
            discard(w);
            return NULL;
        }
        return (__bridge_retained BsLinearWriter *)w;
    }
}

bool bs_linear_writer_append(BsLinearWriter *writer, BsLinearWriterTexture src, char *err, size_t cap) {
    @autoreleasepool {
        BsProResWriter *w = (__bridge BsProResWriter *)writer;
        if (w && !w->failure) {
            @try {
                w->failure = append(w, src);
            } @catch (NSException *exception) {
                w->failure = exception.reason ?: exception.name;
            }
        }
        bs_err_set(err, err ? cap : 0, w ? w->failure.UTF8String : "missing ProRes writer");
        return w && !w->failure;
    }
}

bool bs_linear_writer_finish(BsLinearWriter *writer, char *err, size_t cap) {
    @autoreleasepool {
        BsProResWriter *w = (__bridge_transfer BsProResWriter *)writer;
        NSString *error;
        @try {
            error = w ? finish(w) : @"missing ProRes writer";
        } @catch (NSException *exception) {
            error = exception.reason ?: exception.name;
        }
        if (error) discard(w);
        bs_err_set(err, err ? cap : 0, error.UTF8String);
        return !error;
    }
}

void bs_linear_writer_abort(BsLinearWriter *writer) {
    @autoreleasepool {
        BsProResWriter *w = (__bridge_transfer BsProResWriter *)writer;
        discard(w);
    }
}

#pragma GCC visibility pop
