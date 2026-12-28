// Zeltner, Burley & Chiang (2022) 32x32x3 LTC sheen LUT (aInv, bInv, R = E_fuzz),
// Apache-2.0; see src/linux/trace/fuzz.h. packet.c uploads k_fuzz_ltc into
// data[0..3072) so dynamic lookups avoid a per-invocation 12 KiB const array.
fn fuzzTexel(r:u32,c:u32)->vec3f {
    let i=3u*(r*32u+c);
    return vec3f(bitcast<f32>(indexAt(i)),bitcast<f32>(indexAt(i+1u)),bitcast<f32>(indexAt(i+2u)));
}
fn fuzzLtcLookup(nv:f32,rough:f32)->vec3f {
    let r=clamp(rough,.01,1.)*31.;
    let c=saturate(nv)*31.;
    let ri=min(30u,u32(floor(r)));
    let ci=min(30u,u32(floor(c)));
    let rf=saturate(r-f32(ri));
    let cf=saturate(c-f32(ci));
    let a=mix(fuzzTexel(ri,ci),fuzzTexel(ri,ci+1u),cf);
    let b=mix(fuzzTexel(ri+1u,ci),fuzzTexel(ri+1u,ci+1u),cf);
    return mix(a,b,rf);
}
fn fuzzEvalLtc(v:vec3f,l:vec3f,aInv:f32,bInv:f32)->f32 {
    if(l.z<=0. || aInv<1.e-5) {return 0.;}
    let xy2=v.x*v.x+v.y*v.y;
    var lx=l.x; var ly=l.y;
    if(xy2>1.e-10) {
        let inv=inverseSqrt(xy2);
        let tx=v.x*inv; let ty=v.y*inv;
        lx=tx*l.x+ty*l.y;
        ly=-ty*l.x+tx*l.y;
    }
    let wx=aInv*lx+bInv*l.z;
    let wy=aInv*ly;
    let len2=wx*wx+wy*wy+l.z*l.z;
    if(!(len2>1.e-20)) {return 0.;}
    let q=aInv/len2;
    return (l.z/pi)*(q*q);
}
fn fuzzSampleLtc(v:vec3f,xy:vec2f,uz:f32,aInv:f32,bInv:f32)->vec3f {
    var sx=xy.x-uz*bInv;
    var sy=xy.y;
    var sz=uz*aInv;
    let len2=sx*sx+sy*sy+sz*sz;
    if(!(len2>1.e-20)) {return vec3f(0,0,1);}
    let invL=inverseSqrt(len2);
    sx*=invL;
    sy*=invL;
    sz*=invL;
    let xy2=v.x*v.x+v.y*v.y;
    if(xy2>1.e-10) {
        let inv=inverseSqrt(xy2);
        let tx=v.x*inv; let ty=v.y*inv;
        return vec3f(tx*sx-ty*sy,ty*sx+tx*sy,sz);
    }
    return vec3f(sx,sy,sz);
}
