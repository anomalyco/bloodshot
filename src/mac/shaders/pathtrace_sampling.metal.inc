using Keys=texture2d<uint,access::read>;
using Fast=texture3d<float,access::read>;

// The table is already bit reversed. Odd multiplication and the three
// even xor-products only propagate towards LESS significant Sobol digits.
// Do not hash the blue keys: doing so whitens their screen-space error.
uint4 owen_lk(uint4 x,uint4 seed) {
    x^=x*0x3d20adeau;
    x+=seed;
    x*=(seed>>16)|1u;
    x^=x*0x05526c56u;
    x^=x*0x53a22864u;
    return reverse_bits(x);
}
uint4 owen_seed(uint seed) {
    uint4 k=seed+uint4(0,1,2,3);
    k^=k>>16;
    k*=0x7feb352du;
    k^=k>>15;
    k*=0x846ca68bu;
    return k^(k>>16);
}
float4 unit_net(uint4 x) { return (float4(x>>9)+.5f)*0x1p-23f; }
float4 nested(uint4 net,uint seed,uint s) {
    if (white_reference) return unit_net(owen_seed(seed+s*0x9e3779b9u));
    return unit_net(owen_lk(net,owen_seed(seed)));
}
float4 screen_net(uint4 net,uint seed,uint4 key,uint s) {
    if (white_reference) return unit_net(owen_seed(seed+s*0x9e3779b9u));
    // Keep the top eight output digits common before Heitz scrambling;
    // independently nest all remaining digits, even in repeated tiles.
    return unit_net(owen_lk(net,owen_seed(seed)&0xff00ff00u)^(key<<24));
}
uint4 screen_key(Keys keys,uint2 p,uint tick) {
    uint2 at=(p+uint2(47,73)*tick)&127u;
    return uint4(as_type<uchar4>(keys.read(at).x));
}
uint4 fast_key(Fast mask,uint2 p,uint tick) {
    return uint4(round(mask.read(uint3(p&127u,tick&63u))*255.f));
}
