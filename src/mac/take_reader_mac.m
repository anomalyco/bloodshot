#import "video_reader_internal.h"
#include "../take_ipc.h"

#pragma GCC visibility push(hidden)

@implementation BsTakeReader {
    uint32_t _slot, _width, _height;
    uint32_t _pool_width, _pool_height;
    CVPixelBufferPoolRef _pool;
    CVPixelBufferRef _last;
}

- (instancetype)initWithName:(NSString *)name meta:(uint64_t *)meta frames:(BsVideoFrame **)frames {
    if (!(self = [super init])) return nil;
    // Preflight reads only the source clock. No film process is needed.
    if (!bs_take_info(name.UTF8String,&_slot,meta)) return nil;
    _width=(uint32_t)meta[0];
    _height=(uint32_t)meta[1];
    BsVideoFrame *list=calloc(meta[5],sizeof(*list));
    if (!list) return nil;
    for (uint32_t i=0; i<meta[5]; ++i) {
        list[i].pts=i;
        list[i].start_ns=i*UINT64_C(1000000000)/meta[2];
    }
    *frames=list;
    return self;
}

// No picture cache here: a seek to the same frame can carry a different pose.
// Each successful request acquires a pooled surface; a pending GPU submission
// retains its previous buffer independently so the pool cannot recycle it early.
// Callers serialize per-reader access via @synchronized(r) in video_reader_mac.m.
- (CVPixelBufferRef)picture:(uint32_t)index {
    if (!_width || !_height || (size_t)_width > SIZE_MAX / 4u) return NULL;
    const size_t row_bytes = (size_t)4u * (size_t)_width;
    if (!_pool || _pool_width != _width || _pool_height != _height) {
        if (_pool) {
            CVPixelBufferPoolFlush(_pool, kCVPixelBufferPoolFlushExcessBuffers);
            CVPixelBufferPoolRelease(_pool);
            _pool = NULL;
        }
        NSDictionary *attrs = @{
            (NSString *)kCVPixelBufferPixelFormatTypeKey: @(kCVPixelFormatType_32BGRA),
            (NSString *)kCVPixelBufferWidthKey: @(_width),
            (NSString *)kCVPixelBufferHeightKey: @(_height),
            (NSString *)kCVPixelBufferIOSurfacePropertiesKey: @{},
            (NSString *)kCVPixelBufferMetalCompatibilityKey: @YES,
        };
        CVReturn st = CVPixelBufferPoolCreate(NULL, NULL, (__bridge CFDictionaryRef)attrs, &_pool);
        if (st != kCVReturnSuccess || !_pool) {
            _pool = NULL;
            _pool_width = _pool_height = 0;
            return NULL;
        }
        _pool_width = _width;
        _pool_height = _height;
    }
    CVPixelBufferRef pixels = NULL;
    if (CVPixelBufferPoolCreatePixelBuffer(NULL, _pool, &pixels) != kCVReturnSuccess || !pixels)
        return NULL;
    bool ok = false;
    if (CVPixelBufferLockBaseAddress(pixels, 0) == kCVReturnSuccess) {
        uint8_t *row = CVPixelBufferGetBaseAddress(pixels);
        const size_t stride = CVPixelBufferGetBytesPerRow(pixels);
        if (row && stride >= row_bytes)
            ok = bs_take_picture(_slot, index, row, stride, row_bytes, _height);
        CVPixelBufferUnlockBaseAddress(pixels, 0);
    }
    if (!ok) {
        CVPixelBufferRelease(pixels);
        return NULL;
    }
    CVPixelBufferRelease(_last);
    _last = pixels;
    return pixels;
}

- (void)dealloc {
    CVPixelBufferRelease(_last);
    if (_pool) {
        CVPixelBufferPoolFlush(_pool, kCVPixelBufferPoolFlushExcessBuffers);
        CVPixelBufferPoolRelease(_pool);
    }
}
@end

#pragma GCC visibility pop
