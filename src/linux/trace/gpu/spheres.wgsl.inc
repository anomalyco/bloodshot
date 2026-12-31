// Analytic SphereCloud3D rope-BVH traversal and equirectangular PBR surface
// evaluation. Mirrors src/linux/trace/spheres_shade.h (included only when
// SpheresOn is set; zero overhead when absent).
const hasSpheres=true;
fn spHdr()->u32 {return objects[cam.draws].mesh;}
fn spF(i:u32)->f32 {return bitcast<f32>(indexAt(i));}
fn spV3(i:u32)->vec3f {return vec3f(spF(i),spF(i+1u),spF(i+2u));}
fn spV4(i:u32)->vec4f {return vec4f(spF(i),spF(i+1u),spF(i+2u),spF(i+3u));}
fn isSphereHit(id:u32)->bool {return id!=none && id>=cam.draws;}
fn sphereCloudCount()->u32 {return indexAt(spHdr()+1u);}

fn spFindCloud(cloudsOff:u32,n:u32,prim:u32)->u32 {
    if(n<=1u) {return 0u;}
    var l=0u;var r=n-1u;
    while(l<r) {
        let mid=(l+r+1u)>>1u;
        if(indexAt(cloudsOff+mid*2u)<=prim) {l=mid;}
        else {r=mid-1u;}
    }
    return l;
}

// Precision-safe Hearn-Baker / RT Gems I Ch. 7 ray-sphere intersection.
fn spIntersectRoots(origin:vec3f,dir:vec3f,center:vec3f,radius:f32,
                    minT:f32,maxT:f32,outT:ptr<function,f32>)->bool {
    let f=origin-center;
    let a=dot(dir,dir);
    if(a<=0.) {return false;}
    let invA=1./a;
    let b=-dot(f,dir);
    let qc=f+(b*invA)*dir;
    let r2=radius*radius;
    let disc=r2-dot(qc,qc);
    if(disc<0.) {return false;}
    let c=dot(f,f)-r2;
    let rt=sqrt(a*disc);
    let q=b+select(rt,-rt,(bitcast<u32>(b)&0x80000000u)!=0u);
    var t0:f32;var t1:f32;
    if(q==0.) {
        let r0=sqrt(max(0.,disc*invA));
        t0=-r0;t1=r0;
    } else {
        t0=c/q;t1=q*invA;
    }
    if(t0>t1) {let tmp=t0;t0=t1;t1=tmp;}
    if(t0>minT && t0<=maxT) {*outT=t0;return true;}
    if(t1>minT && t1<=maxT) {*outT=t1;return true;}
    return false;
}

fn spIntersectExt(origin:vec3f,dir:vec3f,pr:vec4f,e0:vec4f,axis:vec3f,time:f32,
                  minT:f32,maxT:f32,outT:ptr<function,f32>)->bool {
    let center=pr.xyz+e0.xyz*(time-.5);
    let k=e0.w;
    if(k==1.) {return spIntersectRoots(origin,dir,center,pr.w,minT,maxT,outT);}
    let s=(1./k)-1.;
    let f=origin-center;
    let fs=f+(s*dot(f,axis))*axis;
    let ds=dir+(s*dot(dir,axis))*axis;
    return spIntersectRoots(fs,ds,vec3f(0.),pr.w,minT,maxT,outT);
}

fn spOverlaps(b:Node,o:vec3f,inv:vec3f,start:f32,end:f32)->bool {
    let p=(b.low-o)*inv;let q=(b.high-o)*inv;
    return max(start,peak(min(p,q)))<=min(end,-peak(-max(p,q)))*1.0000004;
}

fn spheresHit(r:Ray,inv:vec3f,time:f32,mask:u32,start:f32,hIn:Hit)->Hit {
    var h=hIn;
    let hdr=spHdr();
    var i=indexAt(hdr);
    let unionMask=indexAt(hdr+2u);
    if(i==none || (unionMask&mask)==0u || h.t<=start) {return h;}
    let cloudCount=indexAt(hdr+1u);
    let flags=indexAt(hdr+3u);
    let mixed=(flags&1u)!=0u;
    let hasExt=(flags&2u)!=0u;
    let cloudsOff=indexAt(hdr+4u);
    let posOff=indexAt(hdr+5u);
    let extOff=indexAt(hdr+6u);
    while(i!=none) {
        let node=nodeAt(i);
        if(!spOverlaps(node,r.o,inv,start,h.t)) {i=node.escape;continue;}
        if(node.list==none) {i++;continue;}
        i=node.escape;
        let count=indexAt(node.list);
        for(var j=1u;j<=count;j++) {
            let prim=indexAt(node.list+j);
            var ci=0u;
            if(mixed) {
                ci=spFindCloud(cloudsOff,cloudCount,prim);
                if((indexAt(cloudsOff+ci*2u+1u)&mask)==0u) {continue;}
            }
            let pr=spV4(posOff+prim*4u);
            if(!(pr.w>0.)) {continue;}
            var dist=0.;
            var ok=false;
            if(hasExt) {
                let eo=extOff+prim*8u;
                ok=spIntersectExt(r.o,r.d,pr,spV4(eo),spV3(eo+4u),time,start,h.t,&dist);
            } else {
                ok=spIntersectRoots(r.o,r.d,pr.xyz,pr.w,start,h.t,&dist);
            }
            if(!ok) {continue;}
            if(!mixed) {ci=spFindCloud(cloudsOff,cloudCount,prim);}
            let id=cam.draws+ci;
            if(dist==h.t && (id>h.id || (id==h.id && prim>=h.index))) {continue;}
            h=Hit(dist,vec2f(0.),id,prim);
            if(mask==2u) {return h;}
        }
    }
    return h;
}

fn spOutwardNormal(center:vec3f,pos:vec3f,fallback:vec3f)->vec3f {
    let dp=pos-center;
    let l2=dot(dp,dp);
    return select(fallback,dp/sqrt(max(l2,1.e-38)),l2>0.);
}

fn spHitFrame(prim:u32,time:f32,fallback:vec3f,pos:ptr<function,vec3f>,unitP:ptr<function,vec3f>)->vec3f {
    let hdr=spHdr();
    let pr=spV4(indexAt(hdr+5u)+prim*4u);
    let hasExt=(indexAt(hdr+3u)&2u)!=0u;
    if(!hasExt) {
        let n=spOutwardNormal(pr.xyz,*pos,fallback);
        *pos=pr.xyz+n*pr.w;
        *unitP=n;
        return n;
    }
    let eo=indexAt(hdr+6u)+prim*8u;
    let e0=spV4(eo);
    let center=pr.xyz+e0.xyz*(time-.5);
    let k=e0.w;
    if(k==1.) {
        let n=spOutwardNormal(center,*pos,fallback);
        *pos=center+n*pr.w;
        *unitP=n;
        return n;
    }
    let u=spV3(eo+4u);
    let invK=1./k;
    let dp=*pos-center;
    let dpU=dot(dp,u);
    let q=(dp-dpU*u)+(dpU*invK)*u;
    let ql2=dot(q,q);
    let qn=select(fallback,q/sqrt(max(ql2,1.e-38)),ql2>0.);
    let qnU=dot(qn,u);
    let qnPerp=qn-qnU*u;
    *pos=center+pr.w*(qnPerp+(qnU*k)*u);
    *unitP=qn;
    let ng=qnPerp+(qnU*invK)*u;
    let nl2=dot(ng,ng);
    return select(fallback,ng/sqrt(max(nl2,1.e-38)),nl2>0.);
}

fn sphereOutNormal(prim:u32,time:f32,fallback:vec3f,pos:ptr<function,vec3f>)->vec3f {
    var up=vec3f(0.);
    return spHitFrame(prim,time,fallback,pos,&up);
}

fn sphereTint(prim:u32)->vec3f {
    let hdr=spHdr();
    if((indexAt(hdr+3u)&2u)==0u) {return vec3f(1.);}
    let bits=indexAt(indexAt(hdr+6u)+prim*8u+7u);
    if(bits==0xffffffffu) {return vec3f(1.);}
    return vec3f(f32(bits&0xffu),f32((bits>>8u)&0xffu),f32((bits>>16u)&0xffu))*(1./255.);
}

fn spQuatRot(q:vec4f,v:vec3f)->vec3f {
    let t=2.*cross(q.xyz,v);
    return v+q.w*t+cross(q.xyz,t);
}

fn spReframe(f:mat3x3f,n:vec3f)->mat3x3f {
    let v=f[0]-n*dot(f[0],n);
    let t=select(basis(n)[0],unit(v),dot(v,v)>1.e-16);
    let b=cross(n,t);
    return mat3x3f(t,select(b,-b,(bitcast<u32>(dot(b,f[1]))&0x80000000u)!=0u),n);
}

fn sphereSurface(h:Hit,r:Ray,time:f32,width:f32,frame:mat3x3f,raster:bool)->Surface {
    let hdr=spHdr();
    let flags=indexAt(hdr+3u);
    let hasExt=(flags&2u)!=0u;
    let hasRot=(flags&4u)!=0u;
    let m=objects[h.id];
    let view=-r.d;
    var pos=r.o+r.d*h.t;
    var unitP=vec3f(0.);
    let outN=spHitFrame(h.index,time,view,&pos,&unitP);
    let front=dot(outN,view)>=0.;
    let n=select(-outN,outN,front);
    let tint=sphereTint(h.index);
    if(hasMatExt) {meSurfReset(h.id,m);}
    let hasExtUv=hasMatExt && meHasUv();
    let hasWeather=hasMatExt && meHasWeather();
    let anyMap=hasMaps && (m.maps.x>0. || m.maps.y>0. || m.maps.z>0. ||
                           m.pbr.x>0. || m.pbr.y>0. || m.pbr.z>0. ||
                           m.scatter.w>0. || m.aux_maps.x>0. || m.aux_maps.y>0.);
    if(!hasRot && !anyMap && !hasExtUv && !hasWeather) {
        let f=basis(n);
        return Surface(pos,f,f,n,saturate(m.base.xyz*tint),m.emit.xyz*tint,
                       saturate(m.base.w),saturate(m.optic.y),0.,m.emit.w,front,
                       saturate(m.x.w),1.,width,n,vec2f(1.,0.),vec2f(0.),0.);
    }
    var stretchK=1.;
    var axis=vec3f(0.,1.,0.);
    if(hasExt) {
        let eo=indexAt(hdr+6u)+h.index*8u;
        stretchK=spF(eo+3u);
        axis=spV3(eo+4u);
    }
    let stretched=hasExt && stretchK!=1.;
    let invScale=1./sqrt(max(dot(m.x.xyz,m.x.xyz),1.e-12));
    let ux=m.x.xyz*invScale;let uy=m.y.xyz*invScale;let uz=m.z.xyz*invScale;
    let pCloud=vec3f(dot(ux,unitP),dot(uy,unitP),dot(uz,unitP));
    var q=vec4f(0.,0.,0.,1.);
    var pl=pCloud;
    if(hasRot) {
        q=spV4(indexAt(hdr+7u)+h.index*4u);
        pl=spQuatRot(vec4f(-q.xyz,q.w),pCloud);
    }
    let r2=pl.x*pl.x+pl.z*pl.z;
    let sinTheta=sqrt(r2);
    let tLocal=select(vec3f(1.,0.,0.),vec3f(pl.z,0.,-pl.x)*(1./max(sinTheta,1.e-12)),r2>1.e-12);
    let bLocal=cross(pl,tLocal);
    var tCloud=tLocal;var bCloud=bLocal;
    if(hasRot) {tCloud=spQuatRot(q,tLocal);bCloud=spQuatRot(q,bLocal);}
    let tu=ux*tCloud.x+uy*tCloud.y+uz*tCloud.z;
    let bu=ux*bCloud.x+uy*bCloud.y+uz*bCloud.z;
    var tw=tu;var bw=bu;
    if(stretched) {
        let ta=dot(tw,axis);let ba=dot(bw,axis);
        tw=(tw-ta*axis)+(ta*stretchK)*axis;
        bw=(bw-ba*axis)+(ba*stretchK)*axis;
    }
    tw-=n*dot(tw,n);
    let tl2=dot(tw,tw);
    tw=select(basis(n)[0],tw/sqrt(max(tl2,1.e-32)),tl2>1.e-16);
    var b=cross(n,tw);
    if(dot(b,bw)<0.) {b=-b;}
    var f=mat3x3f(tw,b,n);
    var coatFrame=f;

    var s=Surface(pos,f,coatFrame,n,m.base.xyz*tint,m.emit.xyz*tint,
                  m.base.w,m.optic.y,0.,m.emit.w,front,
                  saturate(m.x.w),1.,width,n,vec2f(1.,0.),vec2f(0.),0.);
    var eff=vec4f(m.detail.y,m.surface.w,0.,0.);
    var effAo=saturate(m.spec_tint.w);
    var delta=vec3f(0.);
    if(hasMaps && (anyMap || hasExtUv)) {
        var u=0.;
        if(r2>1.e-12) {
            let phi=atan2(-pl.z,pl.x);
            u=phi*(.5/pi)+select(0.,1.,phi<0.);
        }
        let v=1.-acos(clamp(pl.y,-1.,1.))*(1./pi);
        var mapWidth=width;
        if(raster && cam.mapPitch!=0.) {mapWidth*=min(1.,cam.mapPitch*max(0.,dot(r.d,frame[2])));}
        let fdx=frame[0]*mapWidth;let fdy=frame[1]*mapWidth;
        let invNdv=1./max(dot(n,view),.1);
        var dpx=fdx-view*(dot(fdx,n)*invNdv);
        var dpy=fdy-view*(dot(fdy,n)*invNdv);
        var dt=tw;var db=b;
        if(stretched) {
            let invK=1./stretchK;
            let xa=dot(dpx,axis);let ya=dot(dpy,axis);
            dpx=(dpx-xa*axis)+(xa*invK)*axis;
            dpy=(dpy-ya*axis)+(ya*invK)*axis;
            dt=tu;db=bu;
        }
        let invR=1./max(spF(indexAt(hdr+5u)+h.index*4u+3u),1.e-6);
        let duScale=invR/(tau*max(sinTheta,.02));
        let dvScale=invR*(1./pi);
        let sc=m.maps.w;
        let uv=UV(
            vec2f(clamp(u*sc,-1.e30,1.e30),clamp(1.-v*sc,-1.e30,1.e30)),
            vec2f(clamp(sc*dot(dpx,dt)*duScale,-1.e4,1.e4),clamp(-sc*dot(dpx,db)*dvScale,-1.e4,1.e4)),
            vec2f(clamp(sc*dot(dpy,dt)*duScale,-1.e4,1.e4),clamp(-sc*dot(dpy,db)*dvScale,-1.e4,1.e4)),
        );
        if(hasExtUv) {
            var nl=pl;
            if(stretched) {
                let nCloud=vec3f(dot(ux,outN),dot(uy,outN),dot(uz,outN));
                nl=select(nCloud,spQuatRot(vec4f(-q.xyz,q.w),nCloud),hasRot);
            }
            let dp=pos-m.offset.xyz;
            let local=vec3f(dot(m.nx.xyz,dp),dot(m.ny.xyz,dp),dot(m.nz.xyz,dp));
            meSphereSurf(&s,uv,local,nl,width*invScale,sc,&eff,&effAo);
        }
        if(anyMap) {
        if(m.maps.x>0.) {s.base*=textureMap(m.maps.x,true,uv);}
        if(m.maps.z>0.) {
            let fm=textureMap(m.maps.z,false,uv);
            s.rough*=fm.x;s.tissue=fm.yz;if(hasMatExt) {meWeftMul(fm.x);}
        }
        var ormAo=0.;
        if(m.pbr.x>0.) {
            let orm=textureMap(m.pbr.x,false,uv);
            ormAo=orm.x;s.rough*=orm.y;s.metal*=orm.z;if(hasMatExt) {meWeftMul(orm.y);}
        }
        if(m.pbr.y>0.) {s.emission*=textureMap(m.pbr.y,true,uv);}
        if(m.pbr.z>0.) {s.metal*=textureMap(m.pbr.z,false,uv).x;}
        if(m.aux_maps.x>0.) {s.coatRough*=textureMap(m.aux_maps.x,false,uv).x;}
        if(m.aux_maps.y>0.) {
            var aoTex=ormAo;
            if(m.aux_maps.y!=m.pbr.x) {aoTex=textureMap(m.aux_maps.y,false,uv).x;}
            s.ao=mix(1.,saturate(aoTex),effAo);
        }
        let flipY=select(1.,-1.,(bitcast<u32>(m.pbr.w)&0x80000000u)!=0u);
        if(m.maps.y>0.) {
            var nm=textureMap(m.maps.y,false,uv)*2.-1.;
            let nlen=length(nm);
            nm.y*=flipY;
            delta=(f[0]*nm.x+f[1]*nm.y)*(eff.x/max(.1,nm.z));
            if(nlen>.05 && nlen<.999) {
                let k=min(eff.x,1.5);
                let vr=((1.-nlen)/nlen)*k*k;
                s.rough=sqrt(saturate(s.rough*s.rough+vr));
                if(hasMatExt) {meWeftWiden(vr,false);}
                if(!(m.scatter.w>0.)) {s.coatRough=sqrt(saturate(s.coatRough*s.coatRough+vr));}
            }
        }
        if(m.scatter.w>0.) {
            var cn=textureMap(m.scatter.w,false,uv)*2.-1.;
            let cnlen=length(cn);
            cn.y*=flipY;
            var cd=(f[0]*cn.x+f[1]*cn.y)*(eff.y/max(.1,cn.z));
            if(cnlen>.05 && cnlen<.999) {
                let ck=min(eff.y,1.5);
                s.coatRough=sqrt(saturate(s.coatRough*s.coatRough+((1.-cnlen)/cnlen)*ck*ck));
            }
            let cs=dot(cd,view);
            if(cs<0.) {cd*=min(1.,.8*dot(n,view)/(-cs));}
            coatFrame=spReframe(f,unit(n+cd));
        }
        }
        if(hasExtUv) {meSurfSss(&s);}
    }
    if(hasWeather) {
        let weavePre=s.rough;
        meApplyWeather(pos,n,width,&s,&delta);
        meWeftAdd(s.rough-weavePre);
    }
    if(anyMap || hasWeather) {
        let slope=dot(delta,view);
        if(slope<0.) {delta*=min(1.,.8*dot(n,view)/(-slope));}
        if(dot(delta,delta)>0.) {f=spReframe(f,unit(n+delta));}
        if(!(m.scatter.w>0.)) {coatFrame=f;}
        s.axes=f;s.coatAxes=coatFrame;
    }
    s.base=saturate(s.base);s.rough=saturate(s.rough);
    s.coatRough=saturate(s.coatRough);s.metal=saturate(s.metal);
    return s;
}

fn sphereSkinHit(h:Hit,start:vec3f,axis:vec3f,time:f32,width:f32,side:f32,metalU:f32)->SkinPoint {
    var hp=start-axis*h.t;
    let n=sphereOutNormal(h.index,time,axis,&hp);
    if(dot(n,axis)*side<.66) {return SkinPoint();}
    let m=objects[h.id];
    let hasMetal=hasMaps && m.emit.w>0. && (m.pbr.x!=0. || m.pbr.z!=0.);
    let hasSss=hasMatExt && m.finish.w==0. && meHasSssMask(h.id);
    if(hasMetal || hasSss) {
        let ss=sphereSurface(h,Ray(start,-axis),time,width,basis(-axis),false);
        if(hasSss && ss.tissue.x<.5) {return SkinPoint();}
        if(hasMetal && (ss.metal>=1. || (ss.metal>0. && metalU<ss.metal))) {return SkinPoint();}
    }
    return SkinPoint(hp,n,n,true);
}

fn sphereRwExit(h:Hit,pExitIn:vec3f,dir:vec3f,time:f32)->SkinPoint {
    var pExit=pExitIn;
    let sn=sphereOutNormal(h.index,time,dir,&pExit);
    let facet=select(-sn,sn,dot(sn,dir)>=0.);
    return SkinPoint(pExit,facet,facet,true);
}
