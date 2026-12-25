// Scene/display boundary shared by the 3D print material and HDR resolve.
#pragma once
#include "../../gpu/color_transfer_abi.h"
#include "math3.h"
static inline V inset(V x) {
  return x.x*v3((float)BS_AGX_INSET_C0_R,(float)BS_AGX_INSET_C0_G,(float)BS_AGX_INSET_C0_B)+
         x.y*v3((float)BS_AGX_INSET_C1_R,(float)BS_AGX_INSET_C1_G,(float)BS_AGX_INSET_C1_B)+
         x.z*v3((float)BS_AGX_INSET_C2_R,(float)BS_AGX_INSET_C2_G,(float)BS_AGX_INSET_C2_B);
}
static inline V outset(V x) {
  return x.x*v3((float)BS_AGX_OUTSET_C0_R,(float)BS_AGX_OUTSET_C0_G,(float)BS_AGX_OUTSET_C0_B)+
         x.y*v3((float)BS_AGX_OUTSET_C1_R,(float)BS_AGX_OUTSET_C1_G,(float)BS_AGX_OUTSET_C1_B)+
         x.z*v3((float)BS_AGX_OUTSET_C2_R,(float)BS_AGX_OUTSET_C2_G,(float)BS_AGX_OUTSET_C2_B);
}
static inline V sigmoid(V x) {
  V a=x*x,b=a*a;
  return (float)BS_AGX_POLY_C6*b*a+(float)BS_AGX_POLY_C5*b*x+(float)BS_AGX_POLY_C4*b+
         (float)BS_AGX_POLY_C3*a*x+(float)BS_AGX_POLY_C2*a+(float)BS_AGX_POLY_C1*x+
         (float)BS_AGX_POLY_C0;
}
static inline V negative(V ink) {
  V aim=inset(pow3(clip(ink),1.f/(float)BS_AGX_GAMMA)),a=rgb(0),b=rgb(1);
  for (int i=0;i<12;i++) {
    V x=(a+b)*.5f,y=sigmoid(x);
    a=(y<aim) ? x : a;
    b=(y<aim) ? b : x;
  }
  V k=vmin(rgb(3.86f),(.5f*(float)BS_AGX_LOG2_RANGE)*(a+b)-(float)BS_AGX_LOG2_OFFSET);
  return vmax(rgb(0),outset(v3(exp2f(k.x),exp2f(k.y),exp2f(k.z))));
}
static inline V agx(V scene,float contrast) {
  V v=vmax(inset(scene),rgb((float)BS_AGX_LOG2_FLOOR));
  const float range=(float)BS_AGX_LOG2_RANGE;
  V x=clip((v3(log2f(v.x),log2f(v.y),log2f(v.z))+(float)BS_AGX_LOG2_OFFSET)/range);
  if (contrast!=1.f) {
    const float pivot=(float)BS_AGX_LOG2_PIVOT_NUM/range;
    x=clip((x-pivot)*contrast+pivot);
  }
  return pow3(clip(outset(sigmoid(x))),(float)BS_AGX_GAMMA);
}
