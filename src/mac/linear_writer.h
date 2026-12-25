#ifndef BLOODSHOT_LINEAR_WRITER_H
#define BLOODSHOT_LINEAR_WRITER_H

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

#ifdef __OBJC__
@protocol MTLTexture;
typedef id<MTLTexture> BsLinearWriterTexture;
#else
typedef void *BsLinearWriterTexture;
#endif

typedef struct BsLinearWriter BsLinearWriter;

#ifdef __cplusplus
extern "C" {
#endif

// Silent ProRes 4444 MOV. stage_path is an absolute UTF-8 path to a NEW .mov in a
// private directory owned by the caller (0700). Keep the directory stable through
// finish/abort. Only a successful finish installs the stage, without replacement.
// Up to 4096 per axis, 4096x2160 pixels total and UINT32_MAX samples.
// Positive rational fps; both reduced terms must fit int32. Frame i starts at
// i * fps_den / fps_num, including an explicit duration for the last sample.
BsLinearWriter *bs_linear_writer_open(const char *stage_path, uint32_t width, uint32_t height,
                                      uint32_t fps_num, uint32_t fps_den, char *err, size_t cap);

// Borrow a ready, shader-readable RGBA16Float 2D texture on bs_metal_device()
// until return. Finite, associated linear Rec.709 RGB; alpha in [0,1]. Unassociate,
// then clip RGB to [0,1] before the Rec.709 transfer and Y'CbCr matrix. Zero
// stored alpha packs as transparent black. Y416 stores straight full-range alpha
// and video-range color (Y = 4096 + 56064 Y', C = 32768 + 57344 Cb/Cr).
// Y416 is the encoder input. ProRes 4444 picture data is lossy (up to 12 bits);
// it can shift codes and clip extremes. Opaque frames need no alpha plane.
// Serialize calls. A failed append poisons the writer; finish reports that failure.
bool bs_linear_writer_append(BsLinearWriter *writer, BsLinearWriterTexture src, char *err, size_t cap);

// Call exactly one, including on failure. Both consume the handle. Finish waits
// for the encoder to drain and rejects empty movies. err is optional throughout.
bool bs_linear_writer_finish(BsLinearWriter *writer, char *err, size_t cap);
void bs_linear_writer_abort(BsLinearWriter *writer);

#ifdef __cplusplus
}
#endif

#endif
