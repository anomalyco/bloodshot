#pragma once
#include <stdint.h>
#pragma GCC visibility push(hidden)
const char *bs_backplate(float *rects,uint32_t *count,unsigned w,unsigned h,float scale,float **out);
const char *bs_custom(void *data,bool linear,const float *plate,unsigned w,unsigned h,float scale,const float *p);
uint64_t bs_stamps(uint8_t *data,uint64_t n,uint32_t w,uint32_t h,float scale,const float *rect,
                   uint64_t nr,uint32_t count,const float *plate);
#pragma GCC visibility pop
