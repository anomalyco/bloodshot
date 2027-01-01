// Shared ImageIO limits and decoding helpers for image_mac.m and image_decode_mac.m
// (internal to src/mac; exports no `bloodshot_*` symbols).

#ifndef BLOODSHOT_IMAGE_INTERNAL_H
#define BLOODSHOT_IMAGE_INTERNAL_H

#import <CoreGraphics/CoreGraphics.h>
#import <Foundation/Foundation.h>
#import <ImageIO/ImageIO.h>

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

// Per-source limits shared with scripts/project/images.py. Check before ImageIO
// allocates a bitmap, including when a source changed since the project probe.
#define BS_IMAGE_FILE_BYTES (128u * 1024u * 1024u)
#define BS_IMAGE_PIXELS (64u * 1024u * 1024u)
#define BS_IMAGE_SIDE 16384u

#pragma GCC visibility push(hidden)

// Moves a trailing PNG eXIf chunk (between IDAT and IEND) ahead of IDAT in memory for ImageIO,
// and sets `*is_rgba8` when the IHDR is 8-bit truecolor + alpha. Returns nil on truncated chunks.
NSData *bs_image_png_metadata_first(NSData *data, bool *is_rgba8);

// Maps an EXIF orientation (1..8, top-left origin) into a bottom-left CGBitmapContext transform.
CGAffineTransform bs_image_transform(uint32_t orientation, CGFloat w, CGFloat h);

// Validates a single complete still image and decodes index 0 at full resolution.
// When `straight` is non-NULL and the PNG is eligible for direct provider copy, stores its bytes.
CGImageRef bs_image_decode(CGImageSourceRef src, NSData *data, uint32_t *orientation,
                           NSData **straight, bool material, size_t maxPixels);

// Converts `img` (consuming it) into a newly allocated straight-alpha RGBA8 buffer.
// When `material` is true, preserves raw encoded monochrome/RGB code values without color
// conversion or premultiplication.
uint8_t *bs_image_pixels(CGImageRef img, uint32_t orientation, NSData *straight, bool material,
                         size_t *width, size_t *height);

#pragma GCC visibility pop

#endif
