// Instrument the actual extinction estimator and cubic interpolation weights.
// Only the dense and iid controls and the test pattern are chart-specific.
#include "air.h"
#include "../../mac/linear_exr.h"
#include "pick.h"
typedef struct {
  const float *c;
  float *output;
  BsHalf bars[32][32];
} Instrument;
static void measure(void *ptr,unsigned i) {
  Instrument *chart=ptr;
  const float *c=chart->c;
  float *out=chart->output+8*i;
  unsigned key=hash32(i+0x50885431u);
  V p=v3(7*uniform(4*i+1),5*uniform(4*i+2),3*uniform(4*i+3));
  V delta=unit(v3(.6f,-.4f,-1))*c[BS_CAM_AIR_DISTANCE];
  float tau=c[BS_CAM_AIR_DISTANCE]*(c[BS_CAM_AIR_SIGMA_S]+c[BS_CAM_AIR_SIGMA_A]),dense=0,iid=0;
  for (unsigned j=0;j<1024;j++)
    dense+=pt_density(c,p+delta*((j+.5f)/1024));
  for (unsigned j=0;j<13;j++)
    iid+=pt_density(c,p+delta*uniform(key+j+821));
  out[0]=expf(-tau*(dense/1024));
  out[1]=pt_comb(c,p,delta,tau,key,8);
  out[2]=expf(-tau*(iid/13));
  out[3]=expf(-tau*pt_density(c,p+.5f*delta));
  int x=3+i%24,y=3+(i/24)%24;
  float a=uniform(2*i),b=uniform(2*i+1);
  V4 u=catmull(a),v=catmull(b);
  out[4]=.5f+.47f*cosf(PI*.25f*(x+a))*cosf(PI*.25f*(y+b));
  out[5]=lerp(lerp(bs_float_from_half(chart->bars[y][x]),bs_float_from_half(chart->bars[y][x+1]),a),
              lerp(bs_float_from_half(chart->bars[y+1][x]),bs_float_from_half(chart->bars[y+1][x+1]),a),b);
  float sum=0;
  for (int j=0;j<4;j++)
    for (int k=0;k<4;k++)
      sum+=u[k]*v[j]*bs_float_from_half(chart->bars[y+j-1][x+k-1]);
  out[6]=sum; out[7]=0;
}
const char *pt_chart(const float *c,uint64_t nc,float *out,uint64_t n) {
  if (!c || nc!=CameraWords || !out || !n || n%8 || n>8*65536u) return "invalid Scene3D chart size";
  for (unsigned i=0;i<CameraWords;i++)
    if (!isfinite(c[i])) return "non-finite Scene3D chart camera";
  const char *err=pt_camera(c);
  if (err) return err;
  Instrument chart={.c=c,.output=out};
  for (int j=0;j<32;j++)
    for (int i=0;i<32;i++)
      chart.bars[j][i]=bs_half_from_double(.5+.47*cos(.78539816339744831*i)*cos(.78539816339744831*j));
  bs_rows(n/8,measure,&chart);
  return NULL;
}
