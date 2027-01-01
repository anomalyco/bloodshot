// Six cosine faces, plus two vec4s of distance second moments. Jacobi
// iterations swap banks only between compute passes. No global atomics.
fn gridIndex(index:u32,iteration:u32)->u32 {
    return (index+(iteration&1u)*cam.cells)*8u;
}
fn probeWeight(p:vec3f,normal0:vec3f)->f32 {
    if(cam.cells==0u) {return 0.;}
    let coord=(p-cam.lattice.xyz)/cam.lattice.w+.16*normal0;
    let upper=max(vec3f(0),cam.probes.xyz-1.);
    let clamped=clamp(coord,vec3f(0),upper);
    return 1.-smoothstep(.5,1.5,length(coord-clamped));
}
fn diffuseAlbedo(l:Closure)->vec3f {
    var kd=l.kd*l.remaining;
    if(hasCoat && l.coat>0.) {kd*=mix(vec3f(1),l.coatReturn*coatPath(l.id,2./3.),l.coat);}
    if(hasFuzz && l.fuzzWeight>0.) {let fr=l.fuzzWeight*l.fuzzLtc.z;kd*=1.-fr;if(hasMatExt) {kd+=l.fuzzColor*fr;}}
    return kd;
}
fn transAlbedo(l:Closure)->vec3f {
    var kt=meKt()*l.remaining;
    if(hasCoat && l.coat>0.) {kt*=mix(vec3f(1),l.coatReturn*coatPath(l.id,2./3.),l.coat);}
    if(hasFuzz && l.fuzzWeight>0.) {kt*=1.-l.fuzzWeight*l.fuzzLtc.z;}
    return kt;
}
fn gather(p:vec3f,normal0:vec3f,iteration:u32)->vec3f {
    let coord=(p-cam.lattice.xyz)/cam.lattice.w+.16*normal0;
    let pos=clamp(coord,vec3f(0),cam.probes.xyz-1.0001);
    let cell0=floor(pos);let f=fract(pos);
    var total=0.;var sum=vec3f(0);
    for(var k=0u;k<8u;k++) {
        let bit=vec3f(f32(k&1u),f32((k>>1u)&1u),f32(k>>2u));
        let q=cell0+bit;let weights=select(1.-f,f,bit>vec3f(0));
        let index=u32(q.x+cam.probes.x*(q.y+cam.probes.y*q.z));
        let i=gridIndex(index,iteration);
        let delta=(coord-q)*cam.lattice.w;
        let distance0=max(.00001,length(delta));
        let direction=delta/distance0;
        var light=vec3f(0);
        var mean=0.;
        var second=0.;
        for(var j=0u;j<3u;j++) {
            let a=2u*j+u32(normal0[j]<0.);let b=2u*j+u32(direction[j]<0.);
            light+=sq(normal0[j])*aux[i+a].xyz;
            mean+=sq(direction[j])*aux[i+b].w;
            second+=sq(direction[j])*aux[i+6u+b/4u][b%4u];
        }
        let variance=max(sq(.035*cam.lattice.w),second-sq(mean));
        let tail=variance/(variance+sq(max(0.,distance0-mean)));
        let facing=saturate(.5-.5*dot(normal0,direction));
        let weight=weights.x*weights.y*weights.z*(.016+sq(facing))*tail*tail*tail;
        sum+=weight*light;
        total+=weight;
    }
    return sum/max(.001,total);
}
fn indirect(s:Surface,l:Closure,kd:vec3f,kt:vec3f,iteration:u32)->vec3f {
    let tinted=hasMatExt && l.through>0. && meHasKt();
    var light=vec3f(0);
    let count=select(1u,2u,l.through>0.);
    for(var i=0u;i<count;i++) {
        let norm=select(s.axes[2],-s.axes[2],i>0u);
        let g=select(1.-l.through,l.through,i>0u)*gather(s.point,norm,iteration);
        light+=select(g,select(kd,kt,i>0u)*g,tinted);
    }
    return select(kd*light,light,tinted);
}
fn receive(r:Ray,hit:Hit,time:f32,key:u32)->vec3f {
    if(hit.id==none) {
        var sky=cam.sky.xyz+cam.dome.xyz*pow(saturate(r.d.y),cam.dome.w);
        if(cam.envP>0.) {
            var u=fract(.5+(cam.env.z-atan2(r.d.x,r.d.z))/tau);
            let v=acos(clamp(r.d.y,-1.,1.))/pi;
            if(domeLinear()) {
                if(u>=1.) {u=0.;}
                sky+=domeBilinear(u,v)*cam.env.y;
            } else {
                let q=min(cam.skySize-1u,vec2u(vec2f(u,v)*vec2f(cam.skySize)));
                sky+=cell(q.y*cam.skySize.x+q.x).xyz*cam.env.y;
            }
        }
        return sky;
    }
    let m=objects[hit.id];
    if(m.finish.w>0. || m.medium.w>1.) {return vec3f(0);}
    if(m.pbr.y==0. && peak(m.emit.xyz)>0.) {return m.emit.xyz;}
    let s=surface(hit,r,time,.125*hit.t,basis(r.d),false,false);
    var l=finish(hit.id,s,-r.d);
    let kd=diffuseAlbedo(l);
    let kt=select(kd,transAlbedo(l),hasMatExt && meHasKt());
    var value=s.emission;
    if(cam.lights>0u) {
        if(hasMatExt && meHasKt()) {
            var ktc=meKt()*l.remaining;
            if(hasCoat && l.coat>0.) {ktc*=mix(vec3f(1),l.coatReturn*coatPath(l.id,2./3.),l.coat);}
            meSetKt(ktc);
        }
        l.kd=kd;
        l.remaining=vec3f(1);
        l.ps=0.;
        l.pc=0.;
        l.coat=0.;
        let u=vec3f(random01(key+1u),random01(key+2u),cam.envP+(1.-cam.envP)*random01(key+3u));
        value+=connect(candidate(s,l,u,true),1.-cam.envP,time,key+331u,s,l).total;
    }
    if(cam.iteration>0u) {value+=indirect(s,l,kd,kt,cam.iteration-1u);}
    return value;
}
@compute @workgroup_size(4,4,4)
fn bake(@builtin(global_invocation_id) id:vec3u) {
    let size=vec3u(cam.probes.xyz);
    if(any(id>=size)) {return;}
    let index=id.x+size.x*(id.y+size.y*id.z);
    let origin=cam.lattice.xyz+cam.lattice.w*vec3f(id);
    var face:array<vec4f,6>;
    var mass:array<f32,6>;
    var second:array<f32,8>;
    for(var i=0u;i<64u;i++) {
        let y=(f32(i)+.5)/32.-1.;
        let radial=disk(.618033989*f32(i)+random01(index),1.-y*y);
        let r=Ray(origin,vec3f(radial.x,y,radial.y));
        let key=hash32(64u*index+i);
        let time=random01(key);
        let hit=intersect(r,time,4u,far);
        let dist=min(hit.t,2.5*cam.lattice.w);
        var v=receive(r,hit,time,key);
        if(hasAir && peak(v)>0.) {v*=attenuation(r.o,r.d,hit.t,key+61u);}
        for(var j=0u;j<3u;j++) {
            let side=2u*j+u32(r.d[j]<0.);
            let w=abs(r.d[j]);
            face[side]+=w*vec4f(v,dist);
            second[side]+=w*sq(dist);
            mass[side]+=w;
        }
    }
    let offset0=gridIndex(index,cam.iteration);
    for(var i=0u;i<6u;i++) {
        aux[offset0+i]=face[i]/mass[i];
        second[i]/=mass[i];
    }
    aux[offset0+6u]=vec4f(second[0],second[1],second[2],second[3]);
    aux[offset0+7u]=vec4f(second[4],second[5],0,0);
}
