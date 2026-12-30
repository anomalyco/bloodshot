// ReSTIR-style direct importance resampling. Keep coordinates and mass,
// not irradiance evaluated at another surface. Shadow only the survivor.
fn fieldIndex(p:vec2u,lane:u32)->u32 {
    return cam.diBase+2u*((lane*cam.diRows+(p.y-cam.diOrigin))*cam.size.x+p.x);
}
// Material support, independent of the candidate. See reservoir.c.
const supportMask=1023u;
fn support(s:Surface,l:Closure)->u32 {
    let a=s.base;
    let cut=.02*peak(a);
    return u32(a.x>cut) | (u32(a.y>cut)<<1u) | (u32(a.z>cut)<<2u) |
           (u32(l.through>.01)<<3u) | (u32(l.through>.99)<<4u) |
           (u32(a.x>0.)<<5u) | (u32(a.y>0.)<<6u) | (u32(a.z>0.)<<7u) |
           (u32(l.through>0.)<<8u) | (u32(l.through==1.)<<9u);
}
@compute @workgroup_size(8,8)
fn seed(@builtin(global_invocation_id) id:vec3u) {
    if(id.x>=cam.size.x || id.y>=cam.diRows) {return;}
    let p=vec2u(id.x,id.y+cam.diOrigin);
    let pixel=p.y*cam.size.x+p.x;
    if(hasAlpha) {covKey=hash32(pixel+u32(cam.history.x)*0x9e3779b9u);}
    let l=lens(.5);
    let r=pinhole(l,p);
    let hit=intersect(r,.5,1u,far);
    // Empty slots must not retain a previous frame's candidate.
    for(var i=0u;i<cam.diFields;i++) {aux[fieldIndex(p,i)]=vec4f(0);}
    if(hit.id==none) {return;}
    let m=objects[hit.id];
    if(m.medium.w>1. || m.finish.w>0. || (hasHoldout && isHoldout(m)) || (m.pbr.y==0. && peak(m.emit.xyz)>0.)) {return;}
    let s=surface(hit,r,.5,2.*hit.t*l.slope/f32(cam.size.y),l.axes,false,true);
    var bx=finish(hit.id,s,-r.d);
    if(hasGrid && cam.cells>0u && bx.ps>0.) {bx.ps=mix(bx.ps,1.-bx.pc,probeWeight(s.point,s.axes[2]));}
    let z=bitcast<f32>((bitcast<u32>(hit.t)&~supportMask)|support(s,bx));
    for(var i=0u;i<cam.diFields;i++) {
        let key=hash32(pixel+0x87e15badu+i*0xb84615cbu+u32(cam.history.x)*0x9e3779b9u);
        var sum=0.;
        var selected=1.;
        var point=vec3f(0);
        for(var j=0u;j<u32(cam.reuse.x);j++) {
            let k=key+4u*j;
            let u=vec3f(random01(k),random01(k+1u),(f32(j)+random01(k+2u))/cam.reuse.x);
            let t=max(1.e-14,importance(evaluateCandidate(s,bx,u,cam.quality.y==1.,true).flux));
            sum+=t;
            if(j==0u || random01(k+3u)*sum<t) {point=u;selected=t;}
        }
        let slot=fieldIndex(p,i);
        aux[slot]=vec4f(point,sum/(cam.reuse.x*selected));
        aux[slot+1u]=vec4f(s.axes[2],z);
    }
}
fn direct(s:Surface,l:Closure,n:Net,key:u32,time:f32,last:bool,p:vec2u,dist:f32)->Split {
    let fresh=vec3f(draw(n,key+5u),draw(n,key+6u),draw(n,key+7u));
    var selected=1.;
    var sum=0.;
    var count=0.;
    var pick:Candidate;
    let reuse=hasDI && cam.diFields>0u && key==0u && (cam.history.y==0. || s.metal<.75);
    let code=support(s,l);
    var independent:Candidate;var extra=0.;
    // Finite total mass for the frozen fields, even with adaptive SPP.
    let roundId=max(0.,f32(n.sample/max(1u,cam.diFields))-1.)*.5;
    let mass=cam.reuse.x/(1.+roundId*roundId);
    let k=hash32(n.seed+n.sample*2039u+0x3701f5cdu);
    for(var j=0u;j<=select(0u,u32(cam.reuse.y)+1u,reuse);j++) {
        var u=fresh;
        var factor=1.;
        var normal=s.axes[2];
        if(hasDI && j>0u) {
            var q=vec2i(p);
            if(j>1u) {
                let h=hash32(k+17u*j);
                q+=vec2i(i32(h%13u)-6,i32((h>>16u)%13u)-6);
                if(any(q<vec2i(0)) || any(q>=vec2i(cam.size))) {continue;}
            }
            let ix=fieldIndex(vec2u(q),n.sample%cam.diFields);
            let coord=aux[ix];let geo=aux[ix+1u];
            if(coord.w<=0. || (bitcast<u32>(geo.w)&supportMask)!=code ||
               abs(geo.w-dist)>.075*dist || dot(geo.xyz,s.axes[2])<.91) {continue;}
            u=coord.xyz;factor=coord.w*mass;
            // Same partition evaluated at the fresh point and the donor's.
            normal=geo.xyz;
            if(!l.fiber && l.through==0. && dot(normal,independent.d)<=0.) {extra+=mass;}
        }
        let item=candidate(s,l,u,last);
        if(!reuse) {pick=item;break;}
        if(j==0u) {independent=item;}
        else if(!l.fiber && l.through==0. && dot(normal,item.d)<=0.) {factor=0.;}
        let t=importance(item.flux);
        let w=factor*t;
        sum+=w;
        if(j==0u || random01(k+31u*j)*sum<w) {pick=item;selected=t;}
        count+=select(1.,mass,j>0u);
    }
    var scale=1.;
    if(reuse) {
        if(extra>0.) {
            let t=importance(independent.flux);let w=extra*t;
            sum+=w;
            if(random01(k+2u)*sum<w) {pick=independent;selected=t;}
        }
        if(!(sum>0. && selected>0.)) {return Split();}
        scale=sum/(count*selected);
    }
    let sampleKey=select(hash32(n.seed+n.sample*53u+key+5u),k+1u,reuse);
    return connect(pick,scale,time,sampleKey,s,l);
}
