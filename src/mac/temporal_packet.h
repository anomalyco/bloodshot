// A primary id alone cannot validate old light: changing a dome, a lamp,
// or even the colour of a different object can change this pixel. Compare
// two raw Scene3D packets in authored order, before either host sorts lights.
#pragma once
#include <stddef.h>
#include <stdbool.h>
#include <string.h>
#include "../gpu/pathtrace_camera_abi.h"
#include "../gpu/pathtrace_draw_abi.h"

enum { BsHistoryCameraWords = BS_CAM_WORDS, BsHistoryDrawWords = BS_DRAW_WORDS };

static inline bool bs_history_compatible(const float *now, const float *old,
                                         size_t count, bool fire) {
    // Preserve camera motion, sampling phases and quality budgets. End at a
    // change to sky, bounce depth/exposure, atmosphere, dome or probe grid.
    if (memcmp(now+BS_CAM_SKY_R,old+BS_CAM_SKY_R,3*sizeof(float)) ||
        memcmp(now+BS_CAM_BOUNCES,old+BS_CAM_BOUNCES,4*sizeof(float)) ||
        memcmp(now+BS_CAM_ZENITH_R,old+BS_CAM_ZENITH_R,20*sizeof(float)) ||
        memcmp(now+BS_CAM_PROBE_X,old+BS_CAM_PROBE_X,8*sizeof(float)) ||
        memcmp(now+BS_CAM_AIR_BOX_X,old+BS_CAM_AIR_BOX_X,8*sizeof(float)) ||
        now[BS_CAM_SPLIT_GLASS]!=old[BS_CAM_SPLIT_GLASS] ||
        now[BS_CAM_IN_FILTER_GLOSSY]!=old[BS_CAM_IN_FILTER_GLOSSY]) return false;
    for (size_t j=0; j<count; ++j) {
        const float *a=now+BsHistoryCameraWords+j*BsHistoryDrawWords;
        const float *b=old+BsHistoryCameraWords+j*BsHistoryDrawWords;
        float kind=a[BS_DRAW_KIND_SLOT];
        if (kind>0 || kind==BS_DRAW_LENS || kind==BS_DRAW_FOG || kind==BS_DRAW_CRYO || kind==BS_DRAW_PLUME || kind==BS_DRAW_MIST || kind==BS_DRAW_CONTACT_SHADOWS ||
            (fire && a[BS_DRAW_FIRE_SLOT])) {
            if (memcmp(a,b,BsHistoryDrawWords*sizeof(float))) return false;
            continue;
        }
        // Reprojection handles the open and close transforms. The w
        // components of those columns are material, visibility or link data.
        for (unsigned i=3; i<16; i+=4)
            if (a[i]!=b[i] || a[BS_DRAW_CLOSE_OFFSET+i]!=b[BS_DRAW_CLOSE_OFFSET+i]) return false;
        if (memcmp(a+16,b+16,40*sizeof(float)) ||
        memcmp(a+BS_DRAW_CTL_OFFSET,b+BS_DRAW_CTL_OFFSET,(BsHistoryDrawWords-BS_DRAW_CTL_OFFSET)*sizeof(float)))
            return false;
    }
    return true;
}
