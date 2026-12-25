#import "video_reader_internal.h"
#include "../take_ipc.h"

#pragma GCC visibility push(hidden)

@implementation BsTakeReader {
    uint32_t _slot, _width, _height;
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
// Each successful request gets a new surface. A pending GPU submission retains
// its previous one independently, just as it does with a VideoToolbox frame.
- (CVPixelBufferRef)picture:(uint32_t)index {
    CVPixelBufferRef pixels = NULL;
    NSDictionary *attrs = @{ (id)kCVPixelBufferIOSurfacePropertiesKey: @{},
                             (id)kCVPixelBufferMetalCompatibilityKey: @YES };
    if (CVPixelBufferCreate(NULL, _width, _height, kCVPixelFormatType_32BGRA,
                            (__bridge CFDictionaryRef)attrs, &pixels)) return NULL;
    bool ok = false;
    if (!CVPixelBufferLockBaseAddress(pixels, 0)) {
        uint8_t *row = CVPixelBufferGetBaseAddress(pixels);
        const size_t stride = CVPixelBufferGetBytesPerRow(pixels);
        const size_t size = 4u * _width;
        ok = bs_take_picture(_slot, index, row, stride, size, _height);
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
}
@end

#pragma GCC visibility pop
