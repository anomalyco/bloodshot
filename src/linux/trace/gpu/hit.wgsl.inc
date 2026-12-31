// Rope traversal of the same swept SAH as the reference. Depth-first
// successors allow divergent rays to descend without private stacks.
// Bits 2..7 are scrim sets. Keep the nearest-hit flag out of their way.
const nearestShadow=2u|256u;
fn reflectionMask(link:f32)->u32 {return 4u|(4u<<u32(link));}
struct Hit { t:f32, uv:vec2f, id:u32, index:u32, }
struct Pose { axis:mat3x3f, dual:mat3x3f, origin:vec3f, }
fn srtQuat(x:vec3f,y:vec3f,z:vec3f,sc:ptr<function,vec3f>)->vec4f {
    var sx=length(x); let sy=length(y); let sz=length(z);
    var c0=x/max(sx,1.e-8); let c1=y/max(sy,1.e-8); let c2=z/max(sz,1.e-8);
    if(dot(c0,cross(c1,c2))<0.) {c0=-c0; sx=-sx;}
    *sc=vec3f(sx,sy,sz);
    let tr=c0.x+c1.y+c2.z;
    var q:vec4f;
    if(tr>0.) {
        let s=sqrt(tr+1.)*2.;
        q=vec4f((c1.z-c2.y)/s,(c2.x-c0.z)/s,(c0.y-c1.x)/s,.25*s);
    } else if(c0.x>c1.y && c0.x>c2.z) {
        let s=sqrt(max(0.,1.+c0.x-c1.y-c2.z))*2.;
        q=vec4f(.25*s,(c1.x+c0.y)/s,(c2.x+c0.z)/s,(c1.z-c2.y)/s);
    } else if(c1.y>c2.z) {
        let s=sqrt(max(0.,1.+c1.y-c0.x-c2.z))*2.;
        q=vec4f((c1.x+c0.y)/s,.25*s,(c2.y+c1.z)/s,(c2.x-c0.z)/s);
    } else {
        let s=sqrt(max(0.,1.+c2.z-c0.x-c1.y))*2.;
        q=vec4f((c2.x+c0.z)/s,(c2.y+c1.z)/s,.25*s,(c0.y-c1.x)/s);
    }
    return normalize(q);
}
fn srtEval(q0:vec4f,q1:vec4f,s0:vec3f,s1:vec3f,t:f32)->mat3x3f {
    let d=dot(q0,q1);
    var q:vec4f;
    if(d>.9995) {q=normalize(mix(q0,q1,t));}
    else {
        let th=acos(clamp(d,-1.,1.));
        let inv=1./sin(th);
        q=q0*(sin((1.-t)*th)*inv)+q1*(sin(t*th)*inv);
    }
    let sc=mix(s0,s1,t);
    let xx=q.x*q.x; let yy=q.y*q.y; let zz=q.z*q.z;
    let xy=q.x*q.y; let xz=q.x*q.z; let yz=q.y*q.z;
    let wx=q.w*q.x; let wy=q.w*q.y; let wz=q.w*q.z;
    return mat3x3f(
        vec3f(1.-2.*(yy+zz),2.*(xy+wz),2.*(xz-wy))*sc.x,
        vec3f(2.*(xy-wz),1.-2.*(xx+zz),2.*(yz+wx))*sc.y,
        vec3f(2.*(xz+wy),2.*(yz-wx),1.-2.*(xx+yy))*sc.z);
}
fn pose(id:u32,t:f32)->Pose {
    let m=objects[id];
    if(m.closeOffset.w==0.) {
        return Pose(mat3x3f(m.x.xyz,m.y.xyz,m.z.xyz),mat3x3f(m.nx.xyz,m.ny.xyz,m.nz.xyz),m.offset.xyz);
    }
    var a:vec3f; var b:vec3f; var c:vec3f;
    if(m.closeOffset.w==3.) {
        var s0:vec3f; var s1:vec3f;
        let q0=srtQuat(m.x.xyz,m.y.xyz,m.z.xyz,&s0);
        var q1=srtQuat(m.closeX.xyz,m.closeY.xyz,m.closeZ.xyz,&s1);
        if(dot(q0,q1)<0.) {q1=-q1;}
        let u=clamp(t,0.,1.)*8.;
        let seg=min(u32(u),7u);
        let f=u-f32(seg);
        let m0=srtEval(q0,q1,s0,s1,f32(seg)*.125);
        let m1=srtEval(q0,q1,s0,s1,f32(seg+1u)*.125);
        a=mix(m0[0],m1[0],f); b=mix(m0[1],m1[1],f); c=mix(m0[2],m1[2],f);
    } else {
        a=m.x.xyz+t*(m.closeX.xyz-m.x.xyz);
        b=m.y.xyz+t*(m.closeY.xyz-m.y.xyz);
        c=m.z.xyz+t*(m.closeZ.xyz-m.z.xyz);
    }
    let k=cross(b,c);
    let dual=mat3x3f(k,cross(c,a),cross(a,b))*(1./dot(a,k));
    return Pose(mat3x3f(a,b,c),dual,m.offset.xyz+t*(m.closeOffset.xyz-m.offset.xyz));
}
fn inverseDirection(d:vec3f)->vec3f {
    return 1./select(vec3f(1.e-30),d,abs(d)>vec3f(1.e-30));
}
fn overlaps(b:Node,o:vec3f,inv:vec3f,end:f32)->bool {
    let p=(b.low-o)*inv;let q=(b.high-o)*inv;
    return max(0.,peak(min(p,q)))<=min(end,-peak(-max(p,q)))*1.0000004;
}
// Canonical endpoint order keeps shared edges strictly antisymmetric under FMA.
fn wtEdge(p:vec2f,q:vec2f)->f32 {
    if(all(p==q)) {return 0.;}
    let flip=(p.x>q.x) || (p.x==q.x && p.y>q.y);
    let a=select(p,q,flip);let b=select(q,p,flip);
    let e=a.x*b.y-a.y*b.x;
    return select(e,-e,flip);
}
// Plane-equation hit distance from the two shortest edges avoids cancellation
// in Woop's sheared-z sum on wide or high-aspect-ratio triangles.
fn triPlaneT(d:vec3f,v0:vec3f,v1:vec3f,v2:vec3f,a:vec3f,b:vec3f,c:vec3f,fallback:f32)->f32 {
    let e0=v1-v0;let e1=v2-v1;let e2=v0-v2;
    let l0=dot(e0,e0);let l1=dot(e1,e1);let l2=dot(e2,e2);
    var ng=cross(e0,e1);var p=b;
    if(l0>=l1 && l0>=l2) {ng=cross(e1,e2);p=c;}
    else if(l1>=l2) {ng=cross(e2,e0);p=a;}
    let dn=dot(d,ng);let num=dot(p,ng);
    if(abs(dn)>=1.e-30 && abs(dn)<1.e30 && abs(num)<1.e30) {return num/dn;}
    return fallback;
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
var<private> covKey: u32 = 0u;
// Mirrors pt_is_holdout() and pt_alpha_binding() in world.h (BS_DRAW_HOLDOUT_BIT = 65536).
fn isHoldout(m:Object)->bool {return abs(m.pbr.w)>65536.;}
fn alphaBinding(m:Object)->f32 {
    let tag=abs(m.pbr.w)-1.;
    return select(tag,tag-65536.,tag>=65536.);
}
fn rayCovKey(r:Ray)->u32 {
    let vx=bitcast<u32>(r.o.x)*0x9e3779b9u^bitcast<u32>(r.d.x)*0x27d4eb2du;
    let vy=bitcast<u32>(r.o.y)*0x85ebca6bu^bitcast<u32>(r.d.y)*0x94d049bbu;
    let vz=bitcast<u32>(r.o.z)*0xc2b2ae35u^bitcast<u32>(r.d.z)*0x369dea0fu;
    return covKey^hash32(vx^vy^vz);
}
fn alphaCovered(id:u32,delta:u32,i0:u32,i1:u32,i2:u32,tri:u32,u:f32,b:f32,binding:f32,rkey:u32)->bool {
    let m=objects[id];
    let a=vertexAt(i0).b.zw;
    let uv=a+(vertexAt(i1).b.zw-a)*u+(vertexAt(i2).b.zw-a)*b;
    let st=imageUv(uv,m.maps.w);
    var alpha=saturate(textureLevel(binding,false,st,0.).x);
    if(hasPaint && (m.span&BS_SPAN_PAINT)!=0u) {
        let shift=(m.span&BS_SPAN_COUNT_MASK)+delta;
        let w0=vertexAt(i0+shift).b.w;
        let w1=vertexAt(i1+shift).b.w;
        let w2=vertexAt(i2+shift).b.w;
        let a0=select(1.,w0-2.,w0>=2.);
        let a1=select(1.,w1-2.,w1>=2.);
        let a2=select(1.,w2-2.,w2>=2.);
        alpha*=saturate(a0+u*(a1-a0)+b*(a2-a0));
    }
    if(m.optic.w>0.) {return alpha>=m.optic.w;}
    return alpha>number(hash32(rkey^hash32(id+0x1cc3u)^hash32(tri+0x2351u)));
}
const BS_DRAW_CULL_BACKFACES: u32 = 262144u;
fn traverse(r:Ray,t:f32,mask:u32,start:f32,end:f32)->Hit {
    var h=Hit(end,vec2f(0),none,none);
    let inv=inverseDirection(r.d);
    var rkey=0u;
    if(hasAlpha) {rkey=rayCovKey(r);}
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
            if(hasMedTlas && (mask&512u)!=0u && medIsNull(id)) {continue;}
            let delta=closeOffset(objects[id].span);
            let cull=objects[id].finish.w==0. && (u32(objects[id].offset.w)&BS_DRAW_CULL_BACKFACES)!=0u;
            var abind=0.;
            if(hasAlpha) {abind=alphaBinding(objects[id]);}
            let m=pose(id,t);
            let o=(r.o-m.origin)*m.dual;
            let d=r.d*m.dual;
            let invD=inverseDirection(d);
            let ad=abs(d);
            let kz=select(select(2u,1u,ad.y>=ad.z),0u,ad.x>=ad.y && ad.x>=ad.z);
            var kx=select(kz+1u,0u,kz==2u);
            var ky=select(kx+1u,0u,kx==2u);
            let dz=d[kz];
            if(dz==0.) {continue;}
            if(dz<0.) {let tmp=kx;kx=ky;ky=tmp;}
            let sz=1./dz;let sx=d[kx]*sz;let sy=d[ky]*sz;
            var k=objects[id].mesh;
            while(k!=none) {
                let b=nodeAt(k);
                if(!overlaps(b,o,invD,h.t)) {k=b.escape;continue;}
                if(b.list==none) {k++;continue;}
                k=b.escape;
                let count=indexAt(b.list);
                for(var u=0u;u<count;u++) {
                    let ix=b.list+4u*u+1u;
                    let i0=indexAt(ix);let i1=indexAt(ix+1u);let i2=indexAt(ix+2u);
                    let v0=position(i0,delta,t);
                    let v1=position(i1,delta,t);
                    let v2=position(i2,delta,t);
                    let va=v0-o;let vb=v1-o;let vc=v2-o;
                    let pa=vec2f(va[kx]-sx*va[kz],va[ky]-sy*va[kz]);
                    let pb=vec2f(vb[kx]-sx*vb[kz],vb[ky]-sy*vb[kz]);
                    let pc=vec2f(vc[kx]-sx*vc[kz],vc[ky]-sy*vc[kz]);
                    let u0=wtEdge(pc,pb);
                    let u1=wtEdge(pa,pc);
                    let u2=wtEdge(pb,pa);
                    if((u0<0. || u1<0. || u2<0.) && (u0>0. || u1>0. || u2>0.)) {continue;}
                    let det=u0+u1+u2;
                    // The dz swap and reversed edge order make front faces positive.
                    if(det==0. || (cull && !(det>0.))) {continue;}
                    let tw=(u0*(sz*va[kz])+u1*(sz*vb[kz])+u2*(sz*vc[kz]))/det;
                    let dist=triPlaneT(d,v0,v1,v2,va,vb,vc,tw);
                    if(!(dist>start && dist<=h.t)) {continue;}
                    if(dist==h.t && (id>h.id || (id==h.id && indexAt(ix+3u)>=indexAt(h.index+3u)))) {continue;}
                    let bu=u1/det;let bv=u2/det;
                    if(hasAlpha && abind!=0. && !alphaCovered(id,delta,i0,i1,i2,indexAt(ix+3u),bu,bv,abind,rkey)) {continue;}
                    h=Hit(dist,vec2f(bu,bv),id,ix);
                    if(mask==2u) {return h;}
                }
            }
        }
    }
    if(hasSpheres) {h=spheresHit(r,inv,t,mask,start,h);}
    return h;
}
fn intersect(r:Ray,t:f32,mask:u32,end:f32)->Hit {
    return traverse(r,t,mask,0.,end);
}
