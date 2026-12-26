#include "sampling.h"
#ifdef _WIN32
#include "../../win/compat.h"
#else
#include <pthread.h>
#endif

uint16_t pt_sobol[1024][NetAxes];
static pthread_once_t once=PTHREAD_ONCE_INIT;
// The first eight axes keep the reversed Sobol digits of the native camera and key.
// The odd multiplier and
// even xor-products scramble a suffix without changing dyadic coverage.
static void init(void) {
  static const unsigned poly[8]={0,3,7,11,13,19,25,37};
  static const unsigned init[8][5]={
    {1},{1},{1,3},{1,3,1},{1,1,1},{1,1,3,3},{1,3,5,13},{1,1,5,5,17}};
  // Precomputed projection-weighted digital net (120 generators),
  // strict upper triangles packed by columns (45 bits + implicit ones).
  static const uint64_t extra[NetAxes-8]={
    0x0298efa95279ull,0x095758304eacull,0x1449758d29ccull,0x1f2c4ce5ce73ull,
    0x0861e108191aull,0x04dce6c87d62ull,0x0138359e1440ull,0x1818e71ddbdbull,
    0x1d0137db651eull,0x16bed855f883ull,0x0302aee8e132ull,0x04c476cd3499ull,
    0x18a638e3dfe2ull,0x1546e42b4c01ull,0x056ccf97f7c1ull,0x06cf5fb18690ull,
    0x17c37c90710eull,0x1914978cdbe8ull,0x1f59eb95d35dull,0x1e2249e8b897ull,
    0x1d36c11ef00aull,0x05ecb8e7888full,0x0b1004d0f353ull,0x17f8fda43a8cull,
    0x16210b114ed0ull,0x0e6462475793ull,0x0ae98dbfc37bull,0x1ea95d2f7bceull,
    0x1a64237e14c8ull,0x128c97efeb82ull,0x07acad7852f8ull,0x17082fccc024ull,
    0x04286b10bf53ull,0x0f9445242abbull,0x1a9fefcce1d3ull,0x0f8f8e05ce68ull,
    0x0888c64fd066ull,0x12ab1d169d69ull,0x16d6328278f3ull,0x1144aaff469full,
    0x1dbf7b8a7850ull,0x17bdc76fe102ull,0x0586214d711cull,0x0faf5f7ec854ull,
    0x1b729b48a1d9ull,0x13dbb6ea5791ull,0x079a958c76bcull,0x1dddfb1981c4ull,
    0x01d3647fed6cull,0x1c7eb14aceeaull,0x11a37ffc5c14ull,0x10286487bc32ull,
    0x1fcdf81b5019ull,0x1515b20425c2ull,0x05d5e6ce89a4ull,0x0ca693fa1829ull,
    0x149f80e4e4cfull,0x0e59b9c29088ull,0x1dabd659f287ull,0x0107bfb40e7bull,
    0x0d22d1aa5303ull,0x0225ece290deull,0x1c71d80989beull,0x1fd0efb2b7a7ull,
    0x16e05b25fa4cull,0x06dcd7fc1ce9ull,0x037e77ca2435ull,0x04039b689fc7ull,
    0x19c6be291211ull,0x07868dd41019ull,0x1cdea03c537full,0x042a9be9b177ull,
    0x0be2028b3352ull,0x09b7c5d97e47ull,0x1ad70d1607faull,0x0aa108eadf62ull,
    0x0419ba06016eull,0x0f30ec233514ull,0x023c807fe2afull,0x09853c9c52b6ull,
    0x1bb607d5e9ccull,0x0821ca7b0234ull,0x02c250dba912ull,0x0629c249c6ebull,
    0x1ed413a542aaull,0x136bdbfefa88ull,0x0c9ed606b535ull,0x1511c5e70716ull,
    0x1cbf7c4a9371ull,0x076c82909500ull,0x14df1a1d121eull,0x0f2515a681a3ull,
    0x1be0fc7b7f1dull,0x00010f83fafdull,0x15fbd4dbbebcull,0x119362f625b3ull,
    0x0201d6007cc8ull,0x0d427bf6aefaull,0x002e69ab8506ull,0x16b8f74f9863ull,
    0x00ece0bf11d4ull,0x196b214ca830ull,0x1a23b2b39085ull,0x00dd93a38f75ull,
    0x0df2d8659d9bull,0x0e93158eff6bull,0x17d9febf4ad8ull,0x101351d27f2aull,
    0x0008e00b4965ull,0x07aec293325bull,0x0eb0af102dc5ull,0x15a21c6895fcull,
    0x17bc537158a0ull,0x1a5633329e35ull,0x06042d96821dull,0x15e772706644ull,
    0x0abc7167d2a8ull,0x045ae2270393ull,0x16a11bb1649bull,0x028c45bd3c79ull,
  };
  for (unsigned d=0;d<NetAxes;d++) {
    unsigned degree=d && d<8 ? 31u-__builtin_clz(poly[d]) : 0;
    uint32_t dirs[10];
    for (unsigned j=0;j<10;j++) {
      if (d>=8) {
        unsigned bit=1u<<j;
        unsigned column=extra[d-8]>>(j*(j-1)/2);
        dirs[j]=__builtin_bitreverse32(bit|(column&(bit-1)));
        // Convert ordinary index columns to Gray-step deltas.
        if (j) dirs[j]^=dirs[j-1];
      } else if (!d) dirs[j]=1u<<(31-j);
      else if (j<degree) dirs[j]=init[d][j]<<(31-j);
      else {
        dirs[j]=dirs[j-degree]^(dirs[j-degree]>>degree);
        for (unsigned k=1;k<degree;k++)
          if (poly[d]&(1u<<(degree-k))) dirs[j]^=dirs[j-k];
      }
    }
    for (unsigned j=1;j<1024;j++)
      pt_sobol[j][d]=pt_sobol[j-1][d]^__builtin_bitreverse32(dirs[__builtin_ctz(j)]);
  }
}
void pt_init_samples(void) { pthread_once(&once,init); }

static V right(V f,float roll) {
  V r=v3(-f.z,0,f.x);
  r=dot(r,r)>1.e-12f ? unit(r) : v3(1,0,0);
  return roll ? cosf(roll*RAD)*r-sinf(roll*RAD)*cross(r,f) : r;
}
Lens pt_lens(const float *c,float t) {
  if (!c[BS_CAM_CLOSE_TAN_HALF_FOV]) t=0;
  V e=mix(load3(c+BS_CAM_EYE_X),load3(c+BS_CAM_CLOSE_EYE_X),t);
  V f=unit(mix(load3(c+BS_CAM_TARGET_X),load3(c+BS_CAM_CLOSE_TARGET_X),t)-e);
  float spin=c[BS_CAM_CLOSE_ROLL_DEG]-c[BS_CAM_OPEN_ROLL_DEG];
  V r=right(f,c[BS_CAM_OPEN_ROLL_DEG]+t*(spin-360*roundf(spin/360)));
  if (t>0) {
    V a=unit(load3(c+BS_CAM_TARGET_X)-load3(c+BS_CAM_EYE_X));
    if (hi(fabsf(a.y),fabsf(f.y))>.997f) {
      V b=unit(load3(c+BS_CAM_CLOSE_TARGET_X)-load3(c+BS_CAM_CLOSE_EYE_X));
      V q=mix(right(a,c[BS_CAM_OPEN_ROLL_DEG]),right(b,c[BS_CAM_CLOSE_ROLL_DEG]),t);
      if (dot(q,q)>1.e-9f) r=unit(q-f*dot(q,f));
    }
  }
  return (Lens){e,f,r,cross(r,f),lerp(c[BS_CAM_TAN_HALF_FOV],c[BS_CAM_CLOSE_TAN_HALF_FOV],t),
      lerp(c[BS_CAM_FOCUS],c[BS_CAM_CLOSE_FOCUS],t),lerp(c[BS_CAM_LENS_RADIUS],c[BS_CAM_CLOSE_LENS_RADIUS],t)};
}
Ray pt_pupil(Lens l,const float *c,V d,Net n) {
  float a=draw(n,2),b=draw(n,3),blades=c[BS_CAM_BLADES];
  V2 p;
  if (blades<3) p=disk(a,b);
  else {
    float k=a*blades,r=floorf(k)/blades+c[BS_CAM_BLADE_ANGLE_DEG]/360;
    V2 q=disk(r,1);
    p=(q+(disk(r+1/blades,1)-q)*(k-floorf(k)))*sqrtf(b);
  }
  V offset=(l.right*p.x+l.up*p.y)*l.radius;
  return (Ray){l.eye+offset,unit(d*l.focus-offset)};
}
