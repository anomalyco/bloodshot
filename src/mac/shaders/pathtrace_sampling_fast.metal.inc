#include <metal_stdlib>
using namespace metal;
uint hash_mask(uint a) {
    a^=a>>16;
    a*=0x7feb352du;
    a^=a>>15;
    a*=0x846ca68bu;
    return a^(a>>16);
}
// FAST: minimize filtered threshold error in the 5x5 spatial and 13-pose
// temporal passbands. Their autocorrelations are a binomial and triangle.
// The center term is invariant to a pair swap. Use integer energies and
// immutable input slices, including for the neighbours of frame 0 and 63.
int4 energy(device const uchar4 *field,uint i,uint bit) {
    const int weights[5]={70,56,28,8,1};
    int4 sum=0;
    int x=i&127u, y=(i>>7)&127u, t=i>>14;
    [[unroll(1)]] for (int j=-4;j<=4;++j) {
        uint row=(t<<14)|(((y+j)&127)<<7);
        for (int k=-4;k<=4;++k) if (k||j) {
            int4 sign=int4((uint4(field[row+((x+k)&127)])>>bit)&1u);
            sum+=sign*(weights[abs(j)]*weights[abs(k)]);
        }
    }
    [[unroll(1)]] for (int dt=1;dt<=12;++dt) {
        uint delta=uint(dt)<<14;
        int4 a=int4((uint4(field[(i+delta)&0xfffffu])>>bit)&1u);
        int4 b=int4((uint4(field[(i-delta)&0xfffffu])>>bit)&1u);
        sum+=(a+b)*(388*(13-dt));
    }
    return sum;
}
kernel void relax(device const uchar4 *a [[buffer(0)]],device uchar4 *b [[buffer(1)]],
                  constant uint &round [[buffer(2)]],uint i [[thread_position_in_grid]]) {
    if (!round) {
        b[i]=as_type<uchar4>(hash_mask(i^0x51ed270bu));
        return;
    }
    // An involution: both lanes agree on a pair. A nonzero temporal AND
    // spatial delta means neither endpoint contributes to the other's cost.
    uint other=i^((hash_mask(round)&0xfffffu)|0x4021u);
    if (i>other) return;
    uchar4 x=a[i],y=a[other];
    if ((hash_mask(i+0x9e3779b9u*round)&3u)==0) {
        uint bit=7u-((round-1u)&3u);
        int4 delta=energy(a,i,bit)-energy(a,other,bit);
        int4 sign=int4((uint4(x)>>bit)&1u)-int4((uint4(y)>>bit)&1u);
        uchar4 flip=uchar4(select(uint4(0),uint4(1u<<bit),delta*sign>0));
        x^=flip; y^=flip;
    }
    b[i]=x; b[other]=y;
}
