// Rope traversal of the same swept SAH as the reference. Depth-first
// successors allow divergent rays to descend without private stacks.
// Bits 2..7 are scrim sets. Keep the nearest-hit flag out of their way.
const nearestShadow=2u|256u;
const holdoutBit=65536u;
var<private> covKey:u32=0u;
fn reflectionMask(link:f32)->u32 {return 4u|(4u<<u32(link));}
fn isHoldout(m:Object)->bool {return abs(m.pbr.w)>f32(holdoutBit);}
fn alphaBinding(m:Object)->u32 {return (u32(abs(m.pbr.w))-1u)&(holdoutBit-1u);}
fn scatterRate(m:Object)->f32 {
    if(hasAlpha && alphaBinding(m)!=0u) {return peak(m.scatter.xyz);}
    return m.optic.w;
}
fn rayCoverageKey(key:u32,r:Ray)->u32 {
    let p=bitcast<vec3u>(r.o);let d=bitcast<vec3u>(r.d);
    let v=(p*vec3u(0x9e3779b9u,0x85ebca6bu,0xc2b2ae35u))^(d*vec3u(0x27d4eb2du,0x94d049bbu,0x369dea0fu));
    return key^hash32(v.x^v.y^v.z);
}
fn alphaCovered(id:u32,ix:u32,bc:vec2f,binding:u32,rkey:u32)->bool {
    let m=objects[id];
    let a=vertexAt(indexAt(ix)).b.zw;
    let uv=a+(vertexAt(indexAt(ix+1u)).b.zw-a)*bc.x+(vertexAt(indexAt(ix+2u)).b.zw-a)*bc.y;
    let st=clamp(uv*vec2f(m.maps.w,-m.maps.w)+vec2f(0.,1.),vec2f(-1.e30),vec2f(1.e30));
    let alpha=saturate(textureLevelR(f32(binding),st,0.));
    if(m.optic.w>0.) {return alpha>=m.optic.w;}
    let tri=indexAt(ix+3u);
    return alpha>number(hash32(rkey^hash32(id+0x1cc3u)^hash32(tri+0x2351u)));
}
struct Hit { t:f32, uv:vec2f, id:u32, index:u32, }
struct Pose { axis:mat3x3f, dual:mat3x3f, origin:vec3f, }
fn pose(id:u32,t:f32)->Pose {
    let m=objects[id];
    if(m.closeOffset.w==0.) {
        return Pose(mat3x3f(m.x.xyz,m.y.xyz,m.z.xyz),mat3x3f(m.nx.xyz,m.ny.xyz,m.nz.xyz),m.offset.xyz);
    }
    let a=m.x.xyz+t*(m.closeX.xyz-m.x.xyz);
    let b=m.y.xyz+t*(m.closeY.xyz-m.y.xyz);
    let c=m.z.xyz+t*(m.closeZ.xyz-m.z.xyz);
    let k=cross(b,c);
    let dual=mat3x3f(k,cross(c,a),cross(a,b))*(1./dot(a,k));
    return Pose(mat3x3f(a,b,c),dual,m.offset.xyz+t*(m.closeOffset.xyz-m.offset.xyz));
}
fn inverseDirection(d:vec3f)->vec3f {
    return 1./select(vec3f(1.e-30),d,abs(d)>vec3f(1.e-30));
}
fn overlaps(b:Node,o:vec3f,inv:vec3f,end:f32)->bool {
    let p=(b.low-o)*inv;let q=(b.high-o)*inv;
    return max(0.,peak(min(p,q)))<=min(end,-peak(-max(p,q)));
}
fn closeOffset(span:u32)->u32 {
    return select(0u,span&BS_SPAN_COUNT_MASK,(span&BS_SPAN_MOVING)!=0u);
}
fn position(id:u32,delta:u32,t:f32)->vec3f {
    let a=vertexAt(id).a.xyz;
    if(delta==0u) {return a;}
    return a+(vertexAt(id+delta).a.xyz-a)*t;
}
fn normal(id:u32,delta:u32,t:f32)->vec3f {
    let a=vec3f(vertexAt(id).a.w,vertexAt(id).b.xy);
    if(delta==0u) {return a;}
    return a+(vec3f(vertexAt(id+delta).a.w,vertexAt(id+delta).b.xy)-a)*t;
}
fn traverse(r:Ray,t:f32,mask:u32,start:f32,end:f32)->Hit {
    var h=Hit(end,vec2f(0),none,none);
    let inv=inverseDirection(r.d);
    var rkey=0u;
    if(hasAlpha) {rkey=rayCoverageKey(covKey,r);}
    var i=cam.top;
    while (i!=none) {
        let a=nodeAt(i);
        if(!overlaps(a,r.o,inv,h.t)) {i=a.escape; continue;}
        if(a.list==none) {i++;continue;}
        i=a.escape;
        let n=indexAt(a.list);
        for(var j=1u;j<=n;j++) {
            let id=indexAt(a.list+j);
            if((objects[id].mask&mask)==0u) {continue;}
            var abind=0u;
            if(hasAlpha) {abind=alphaBinding(objects[id]);}
            let delta=closeOffset(objects[id].span);
            let m=pose(id,t);
            let o=(r.o-m.origin)*m.dual;
            let d=r.d*m.dual;
            let invD=inverseDirection(d);
            var k=objects[id].mesh;
            while(k!=none) {
                let b=nodeAt(k);
                if(!overlaps(b,o,invD,h.t)) {k=b.escape;continue;}
                if(b.list==none) {k++;continue;}
                k=b.escape;
                let count=indexAt(b.list);
                for(var u=0u;u<count;u++) {
                    let ix=b.list+4u*u+1u;
                    let p=position(indexAt(ix),delta,t);
                    let ab=position(indexAt(ix+1u),delta,t)-p;
                    let ac=position(indexAt(ix+2u),delta,t)-p;
                    let z=cross(d,ac);
                    let det=dot(ab,z);
                    if(abs(det)<1.e-28) {continue;}
                    let s=o-p;
                    let invDet=1./det;
                    let x=dot(s,z)*invDet;
                    if(x<0. || x>1.) {continue;}
                    let q=cross(s,ab);
                    let y=dot(d,q)*invDet;
                    if(y<0. || x+y>1.) {continue;}
                    let dist=dot(ac,q)*invDet;
                    if(!(dist>start && dist<=h.t)) {continue;}
                    if(dist==h.t && (id>h.id || (id==h.id && indexAt(ix+3u)>=indexAt(h.index+3u)))) {continue;}
                    if(hasAlpha && abind!=0u && !alphaCovered(id,ix,vec2f(x,y),abind,rkey)) {continue;}
                    h=Hit(dist,vec2f(x,y),id,ix);
                    if(mask==2u) {return h;}
                }
            }
        }
    }
    return h;
}
fn intersect(r:Ray,t:f32,mask:u32,end:f32)->Hit {
    return traverse(r,t,mask,0.,end);
}
