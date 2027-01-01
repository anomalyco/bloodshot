// Heterogeneous Vol3D / Medium3D transport (8^3 brick DDA, delta and ratio
// tracking, dual-lobe Henyey-Greenstein phase, NEE, analytic OBB and TLAS-hull
// ior == 1 null-medium boundaries). Mirrors src/linux/trace/{medium.c,medium_walk.h}.
// Appended only when MediumOn is set; non-medium scenes compile medium_stub.wgsl.inc.
const hasMedium=true;
const medInf=1.e35;
const medSkipNull=512u;
const medSimScatters=6u;
const medShadowRateMult=2.;
const medShadowRoulette=0.05;
const medGatherCollisions=16.;

struct MedState {
    r:Ray, mask:u32, weight:vec3f, sum:vec3f,
    width:f32, spread:f32, minAlpha:f32, lastGloss:vec3f,
    pdf:f32, lastDist:f32, fireShare:vec3f, lastLtPos:vec3f, lastLtN:vec3f,
    receiver:bool, caustic:bool, fogPath:bool,
    scatters:u32, limit:u32, fogOp:f32,
    eyeVol:vec3f, eyeTrans:vec3f, gone:f32, hazy:bool,
}
struct MedRec {
    center:vec3f, majorant:f32, halfExt:vec3f, sigmaSScale:f32,
    sigmaABase:vec3f, phaseG:f32, sigmaAScale:vec3f, skinFrost:f32,
    emitColor:vec3f, emitScale:f32, volSlot:u32, maxSteps:u32, maxScatters:u32, flags:u32,
}
struct MedVol { nx:u32, ny:u32, nz:u32, f16:u32, bx:u32, by:u32, dataOff:u32, boundsOff:u32, }
struct MedNull { bmin:vec3f, inst:u32, bmax:vec3f, }
struct MedSample { s:f32, a:vec3f, e:vec3f, }
struct MedLobe { d:vec3f, g:f32, back:f32, share:f32, sealed:bool, }
struct MedDDA {
    cell:vec3i, stride:vec3i, last:vec3i, dimX:u32, dimY:u32,
    next:vec3f, delta:vec3f, t:f32, end:f32, rate:f32, budget:f32,
}
struct MedStretch { stop:f32, tr:vec3f, part:vec3f, sum:f32, at:f32, lost:vec3f, glow:vec3f, mid:f32, heft:f32, }
struct MedSpan { ok:bool, t0:f32, t1:f32, }
struct MedSeg { ok:bool, inst:u32, t0:f32, t1:f32, }
struct MedFrame { pos:vec3f, n:vec3f, }

fn medF(i:u32)->f32 {return bitcast<f32>(indexAt(i));}
fn medV3(i:u32)->vec3f {return vec3f(medF(i),medF(i+1u),medF(i+2u));}
fn medBase()->u32 {return cam.extBase+2u*cam.draws;}
fn medAnalytic()->bool {return hasMedAnalytic;}
fn medTlasNulls()->bool {return hasMedTlas;}
fn medHasNulls()->bool {return hasMedAnalytic || hasMedTlas;}
fn medNullCount()->u32 {return indexAt(medBase()+2u);}
fn medObjWord(id:u32)->u32 {if(hasSpheres && id>=cam.draws) {return 0u;} return indexAt(indexAt(medBase()+4u)+id);}
fn medOfObj(id:u32)->u32 {return medObjWord(id)&0x7fffffffu;}
fn medIsNull(id:u32)->bool {return (medObjWord(id)&0x80000000u)!=0u;}

fn medLoadRec(mid:u32)->MedRec {
    let o=indexAt(medBase()+5u)+(mid-1u)*24u;
    return MedRec(medV3(o),medF(o+3u),medV3(o+4u),medF(o+7u),medV3(o+8u),medF(o+11u),
                  medV3(o+12u),medF(o+15u),medV3(o+16u),medF(o+19u),
                  indexAt(o+20u),indexAt(o+21u),indexAt(o+22u),indexAt(o+23u));
}
fn medLoadNull(k:u32)->MedNull {
    let o=indexAt(medBase()+6u)+k*8u;
    return MedNull(medV3(o),indexAt(o+3u),medV3(o+4u));
}
fn medLoadVol(slot:u32)->MedVol {
    let o=indexAt(medBase()+7u)+slot*8u;
    return MedVol(indexAt(o),indexAt(o+1u),indexAt(o+2u),indexAt(o+3u),
                  indexAt(o+4u),indexAt(o+5u),indexAt(o+6u),indexAt(o+7u));
}
fn medLocalRay(id:u32,time:f32,origin:vec3f,dir:vec3f)->Ray {
    let ps=pose(id,time);
    return Ray((origin-ps.origin)*ps.dual,dir*ps.dual);
}
fn medInsideBox(p:vec3f,bmin:vec3f,bmax:vec3f)->bool {return all(p>bmin) && all(p<bmax);}
fn medInitNull(origin:vec3f,mask:u32,time:f32)->MediumStack {
    var st=MediumStack();
    if(!medTlasNulls()) {return st;}
    let n=medNullCount();
    for(var k=0u;k<n;k++) {
        let nv=medLoadNull(k);
        if(mask==1u && (u32(objects[nv.inst].offset.w)&1u)==0u) {continue;}
        if(mask!=1u && (u32(objects[nv.inst].offset.w)&262144u)!=0u) {continue;}
        let lr=medLocalRay(nv.inst,time,origin,vec3f(0,0,1));
        if(medInsideBox(lr.o,nv.bmin,nv.bmax)) {mediumPush(&st,nv.inst);}
    }
    return st;
}
fn medTriFrame(h:Hit,time:f32)->MedFrame {
    let m=objects[h.id];
    let delta=closeOffset(m.span);
    let i0=indexAt(h.index);let i1=indexAt(h.index+1u);let i2=indexAt(h.index+2u);
    let a=position(i0,delta,time);let b=position(i1,delta,time);let c=position(i2,delta,time);
    let bw=1.-h.uv.x-h.uv.y;
    let ps=pose(h.id,time);
    let wa=ps.origin+ps.axis*a;let wb=ps.origin+ps.axis*b;let wc=ps.origin+ps.axis*c;
    var g=unit(cross(wb-wa,wc-wa));
    let sn=ps.dual*(bw*normal(i0,delta,time)+h.uv.x*normal(i1,delta,time)+h.uv.y*normal(i2,delta,time));
    if(dot(g,sn)<0.) {g=-g;}
    return MedFrame(bw*wa+h.uv.x*wb+h.uv.y*wc,g);
}
fn medNullFront(h:Hit,dir:vec3f,time:f32)->bool {return dot(medTriFrame(h,time).n,-dir)>=0.;}
fn medResolveNullHit(r:Ray,mask:u32,time:f32,h:Hit)->Hit {
    if(h.id==none || !medIsNull(h.id)) {return h;}
    let tf=medTriFrame(h,time);
    let vGeo=select(tf.n,-tf.n,dot(tf.n,-r.d)<0.);
    let vNext=offset(tf.pos,-vGeo);
    let shift=length(vNext-tf.pos);
    let cosG=max(abs(dot(r.d,vGeo)),0.02);
    let back=max(1./65536.,h.t/131072.);
    let fwd=max(back,(shift/cosG)*2.+1./65536.);
    let sh=traverse(r,time,mask|medSkipNull,max(0.,h.t-back),h.t+fwd);
    if(sh.id!=none) {return sh;}
    return h;
}
fn medNullShadowSolid(p:vec3f,d:vec3f,start:f32,end:f32,time:f32,ignore:u32,h:Hit)->Hit {
    let eps=max(1./524288.,h.t/262144.);
    let sh=traverse(Ray(p,d),time,nearestShadow|medSkipNull,max(start,h.t-eps),min(end,h.t+eps));
    if(sh.id==none) {return h;}
    let sm=objects[sh.id];
    if(ignore!=0u && sm.finish.w==0. && shadowGroupIgnored(ignore,(u32(sm.offset.w)>>1u)&255u)) {return h;}
    return sh;
}
fn medCrossNull(h:Hit,r:Ray,mask:u32,time:f32,media:ptr<function,MediumStack>,inside:ptr<function,u32>)->Ray {
    let tf=medTriFrame(h,time);
    let enter=dot(tf.n,-r.d)>=0.;
    let vGeo=select(-tf.n,tf.n,enter);
    let vNext=offset(tf.pos,-vGeo);
    if(enter) {mediumPush(media,h.id);} else {mediumRemove(media,h.id);}
    let n=medNullCount();
    if(n>1u) {
        let vPrev=offset(tf.pos,vGeo);
        for(var k=0u;k<n;k++) {
            let nv=medLoadNull(k);
            if(nv.inst==h.id) {continue;}
            if(mask==1u && (u32(objects[nv.inst].offset.w)&1u)==0u) {continue;}
            if(mask!=1u && (u32(objects[nv.inst].offset.w)&262144u)!=0u) {continue;}
            let lp=medLocalRay(nv.inst,time,vPrev,vec3f(0,0,1)).o;
            let ln=medLocalRay(nv.inst,time,vNext,vec3f(0,0,1)).o;
            let wasIn=medInsideBox(lp,nv.bmin,nv.bmax);
            let nowIn=medInsideBox(ln,nv.bmin,nv.bmax);
            if(wasIn!=nowIn) {if(nowIn) {mediumPush(media,nv.inst);} else {mediumRemove(media,nv.inst);}}
        }
    }
    *inside=mediumTop(media);
    return Ray(vNext,r.d);
}
fn medBoxSpan(id:u32,bmin:vec3f,bmax:vec3f,origin:vec3f,dir:vec3f,time:f32,tMin:f32,tMax:f32)->MedSpan {
    let lr=medLocalRay(id,time,origin,dir);
    var enter=tMin;var exitT=tMax;
    for(var a=0u;a<3u;a++) {
        if(abs(lr.d[a])<1.e-12) {
            if(lr.o[a]<=bmin[a] || lr.o[a]>=bmax[a]) {return MedSpan();}
            continue;
        }
        let inv=1./lr.d[a];
        let ta=(bmin[a]-lr.o[a])*inv;let tb=(bmax[a]-lr.o[a])*inv;
        enter=max(enter,min(ta,tb));
        exitT=min(exitT,max(ta,tb));
    }
    if(!(exitT>enter)) {return MedSpan();}
    return MedSpan(true,enter,exitT);
}
fn medCrossNullShadow(hitId:u32,enter:bool,p:vec3f,d:vec3f,tPrev:f32,tNext:f32,time:f32,ignore:u32,media:ptr<function,MediumStack>) {
    let n=medNullCount();
    if(n<=1u) {
        if(enter) {mediumPush(media,hitId);} else {mediumRemove(media,hitId);}
        return;
    }
    // Remove exiting boxes before pushing entering ones in outermost-first order
    // so coplanar ties are independent of draw/BVH order.
    for(var pIdx=0u;pIdx<2u;pIdx++) {
        for(var k=0u;k<n;k++) {
            let nv=medLoadNull(k);
            var nowIn=false;
            if(nv.inst==hitId) {
                nowIn=enter;
            } else {
                let co=objects[nv.inst];
                if((co.mask&2u)==0u) {continue;}
                if(ignore!=0u && shadowGroupIgnored(ignore,(u32(co.offset.w)>>1u)&255u)) {continue;}
                let sp=medBoxSpan(nv.inst,nv.bmin,nv.bmax,p,d,time,-medInf,medInf);
                if(!sp.ok) {continue;}
                let wasIn=sp.t0<=tPrev && tPrev<sp.t1;
                nowIn=sp.t0<=tNext && tNext<sp.t1;
                if(wasIn==nowIn) {continue;}
            }
            if(pIdx==0u && !nowIn) {mediumRemove(media,nv.inst);}
            else if(pIdx==1u && nowIn) {mediumPush(media,nv.inst);}
        }
    }
}
fn medNextNullSeg(origin:vec3f,dir:vec3f,mask:u32,time:f32,curIn:f32,tEnd:f32)->MedSeg {
    var curT=curIn;
    if(!(tEnd>curT)) {return MedSeg();}
    let n=medNullCount();
    if(n==1u) {
        let nv=medLoadNull(0u);
        if(mask==1u && (u32(objects[nv.inst].offset.w)&1u)==0u) {return MedSeg();}
        if(mask!=1u && (u32(objects[nv.inst].offset.w)&262144u)!=0u) {return MedSeg();}
        let sp=medBoxSpan(nv.inst,nv.bmin,nv.bmax,origin,dir,time,curT,tEnd);
        if(!sp.ok) {return MedSeg();}
        return MedSeg(true,nv.inst,sp.t0,sp.t1);
    }
    for(var pIdx=0u;pIdx<2u;pIdx++) {
        var have=false;var bestInst=0u;
        var bestEnter=-1.;var bestExit=tEnd;var nextEnter=tEnd;
        for(var k=0u;k<n;k++) {
            let nv=medLoadNull(k);
            if(mask==1u && (u32(objects[nv.inst].offset.w)&1u)==0u) {continue;}
            if(mask!=1u && (u32(objects[nv.inst].offset.w)&262144u)!=0u) {continue;}
            let sp=medBoxSpan(nv.inst,nv.bmin,nv.bmax,origin,dir,time,0.,tEnd);
            if(!sp.ok || sp.t1<=curT) {continue;}
            if(sp.t0<=curT) {
                if(!have || sp.t0>=bestEnter) {
                    have=true;bestInst=nv.inst;bestEnter=sp.t0;bestExit=sp.t1;
                }
            } else if(sp.t0<nextEnter) {
                nextEnter=sp.t0;
            }
        }
        if(have) {
            let t1=min(bestExit,nextEnter);
            return MedSeg(t1>curT,bestInst,curT,t1);
        }
        if(!(nextEnter<tEnd)) {return MedSeg();}
        curT=nextEnter;
    }
    return MedSeg();
}
fn medShadowKey(p:vec3f,step:u32,seed:u32)->u32 {
    return hash32(bitcast<u32>(p.x)^(bitcast<u32>(p.y)*0x9e3779b9u)^
                  (bitcast<u32>(p.z)*0x85ebca6bu)^(step*0x27d4eb2fu)^seed);
}
fn vol3dFetch(v:MedVol,x:u32,y:u32,z:u32)->vec4f {
    let idx=(z*v.ny+y)*v.nx+x;
    if(v.f16!=0u) {return vec4f(unpack2x16float(indexAt(v.dataOff+2u*idx)),unpack2x16float(indexAt(v.dataOff+2u*idx+1u)));}
    return unpack4x8unorm(indexAt(v.dataOff+idx));
}
fn vol3dSample(v:MedVol,uvw:vec3f)->vec4f {
    let fx=clamp(saturate(uvw.x)*f32(v.nx)-.5,0.,f32(v.nx-1u));
    let fy=clamp(saturate(uvw.y)*f32(v.ny)-.5,0.,f32(v.ny-1u));
    let fz=clamp(saturate(uvw.z)*f32(v.nz)-.5,0.,f32(v.nz-1u));
    let x0=u32(fx);let y0=u32(fy);let z0=u32(fz);
    let x1=min(x0+1u,v.nx-1u);let y1=min(y0+1u,v.ny-1u);let z1=min(z0+1u,v.nz-1u);
    let tx=fx-f32(x0);let ty=fy-f32(y0);let tz=fz-f32(z0);
    let c00=mix(vol3dFetch(v,x0,y0,z0),vol3dFetch(v,x1,y0,z0),tx);
    let c10=mix(vol3dFetch(v,x0,y1,z0),vol3dFetch(v,x1,y1,z0),tx);
    let c01=mix(vol3dFetch(v,x0,y0,z1),vol3dFetch(v,x1,y0,z1),tx);
    let c11=mix(vol3dFetch(v,x0,y1,z1),vol3dFetch(v,x1,y1,z1),tx);
    return mix(mix(c00,c10,ty),mix(c01,c11,ty),tz);
}
fn medSample(vol:MedVol,m:MedRec,localPos:vec3f)->MedSample {
    let halfExt=max(m.halfExt,vec3f(1.e-6));
    let uvw=(localPos-m.center)/(2.*halfExt)+.5;
    let v=vol3dSample(vol,uvw);
    let mask=saturate(v.w);
    return MedSample(max(v.x,0.)*mask*m.sigmaSScale,m.sigmaABase+max(v.y,0.)*mask*m.sigmaAScale,
                     max(v.z,0.)*mask*m.emitScale*m.emitColor);
}
fn medPhaseHg(mu:f32,g:f32)->f32 {
    let d=max(1.e-6,1.+g*g-2.*g*clamp(mu,-1.,1.));
    return ((1.-g*g)*(.25/pi))/(d*sqrt(d));
}
fn medPhaseDir(d:vec3f,g:f32,ux:f32,uy:f32)->vec3f {
    var mu=2.*ux-1.;
    if(abs(g)>=.001) {mu=(1.+g*g-sq((1.-g*g)/(1.-g+2.*g*ux)))/(2.*g);}
    let xy=disk(uy,saturate(1.-mu*mu));
    return unit(basis(d)*vec3f(xy.x,xy.y,mu));
}
fn medPhaseLobe(m:MedRec,boxId:u32,d:vec3f)->MedLobe {
    let bm=objects[boxId];
    let transSh=bm.finish.w==0. && (u32(bm.offset.w)&512u)!=0u;
    return MedLobe(d,clamp(m.phaseG,-.99,.99),min(f32((m.flags>>16u)&255u)/255.,.99),
                   f32((m.flags>>8u)&255u)/255.,bm.medium.w!=1. && transSh);
}
fn medPhaseVal(m:MedLobe,l:vec3f)->f32 {
    let mu=dot(m.d,l);let f=medPhaseHg(mu,m.g);
    if(m.share>0.) {return mix(f,medPhaseHg(mu,-m.back),m.share);}
    return f;
}
fn medPhaseSample(m:MedLobe,u:vec3f)->vec3f {return medPhaseDir(m.d,select(m.g,-m.back,u.z<m.share),u.x,u.y);}
fn medSimScale(m:MedLobe,scatters:u32)->f32 {
    if(scatters<medSimScatters) {return 1.;}
    let gEff=(1.-m.share)*m.g-m.share*m.back;
    return select(1.,max(1.-gEff,.05),gEff>.05);
}
fn medDdaInit(vol:MedVol,m:MedRec,loP:vec3f,ld:vec3f,reach:f32,steps:u32)->MedDDA {
    let sz=vec3i(i32(vol.nx),i32(vol.ny),i32(vol.nz));
    let high=(sz-vec3i(1))/8;
    var d=MedDDA();
    d.budget=.25*f32(steps)/max(reach,1.e-4);
    d.dimX=u32(high.x)+1u;
    d.dimY=u32(high.y)+1u;
    for(var a=0u;a<3u;a++) {
        let inv=.5/max(m.halfExt[a],1.e-6);
        let scale=f32(sz[a])*.125;
        let org=((loP[a]-m.center[a])*inv+.5)*scale;
        let slope=ld[a]*inv*scale;
        let fwd=slope>0.;
        d.cell[a]=i32(clamp(org,0.,f32(high[a])));
        d.last[a]=select(0,high[a],fwd);
        d.stride[a]=select(-1,1,fwd);
        let face=f32(d.cell[a])+select(0.,1.,fwd);
        var invSlope=1.;if(slope!=0.) {invSlope=1./slope;}
        d.delta[a]=abs(invSlope);
        d.next[a]=select(max((face-org)*invSlope,0.),medInf,d.cell[a]==d.last[a] || slope==0.);
    }
    return d;
}
fn medDdaStep(d:ptr<function,MedDDA>,vol:MedVol,m:MedRec,reach:f32,floorRate:f32,emission:bool,scatterScale:f32,rateMult:f32,key:ptr<function,u32>)->bool {
    *key=hash32(*key+0x9e3779b9u);
    var tau=-log(1.-number(*key));
    while(tau>=((*d).end-(*d).t)*(*d).rate) {
        if((*d).end>=reach) {return false;}
        tau=max(0.,tau-((*d).end-(*d).t)*(*d).rate);
        (*d).t=(*d).end;
        let bi=(u32((*d).cell.z)*(*d).dimY+u32((*d).cell.y))*(*d).dimX+u32((*d).cell.x);
        let bo=vol.boundsOff+4u*bi;
        let upper=vec4f(medF(bo),medF(bo+1u),medF(bo+2u),medF(bo+3u));
        let mask=saturate(upper.w);
        let scatter=upper.x*mask*m.sigmaSScale*scatterScale;
        let absorption=m.sigmaABase+upper.y*mask*m.sigmaAScale;
        let majCap=max(m.majorant,1.e-6);let bnd=scatter+peak(absorption);
        var rate=max(1.002*bnd,min(rateMult*bnd,(*d).budget));
        if(emission && upper.z*mask>0.) {rate=max(rate,(*d).budget);}
        (*d).rate=select(0.,max(min(rate,majCap),select(0.,floorRate,scatter>0.)),rate>0.);
        let edge=min((*d).next.x,min((*d).next.y,(*d).next.z));
        (*d).end=min(edge,reach);
        for(var a=0u;a<3u;a++) {
            if((*d).next[a]<=(*d).end) {
                (*d).cell[a]+=(*d).stride[a];
                (*d).next[a]=select((*d).next[a]+(*d).delta[a],medInf,(*d).cell[a]==(*d).last[a]);
            }
        }
    }
    if(!((*d).rate>0.)) {return false;}
    (*d).t=min((*d).end,(*d).t+tau/(*d).rate);
    return (*d).t<reach;
}
fn medTransScaled(m:MedRec,id:u32,time:f32,origin:vec3f,dir:vec3f,dist:f32,keyIn:u32,scatterScale:f32,rateMult:f32,roulette:f32)->vec3f {
    if(!(dist>0.)) {return vec3f(1.);}
    let vol=medLoadVol(m.volSlot);
    let lr=medLocalRay(id,time,origin,dir);
    var tr=vec3f(1.);
    var key=keyIn;
    let steps=select(min(m.maxSteps,256u),m.maxSteps,(m.flags&1u)!=0u);
    var d=medDdaInit(vol,m,lr.o,lr.d,dist,steps);
    for(var i=0u;i<steps;i++) {
        if(!medDdaStep(&d,vol,m,dist,0.,false,scatterScale,rateMult,&key)) {break;}
        let h=medSample(vol,m,lr.o+d.t*lr.d);
        tr*=max(vec3f(1.)-(vec3f(h.s*scatterScale)+h.a)/d.rate,vec3f(0.));
        let best=peak(tr);
        if(best<=0.) {return vec3f(0.);}
        if(best<roulette) {
            key=hash32(key+0x6a09e667u);
            if((key&3u)!=0u) {return vec3f(0.);}
            tr*=4.;
        }
    }
    return tr;
}
fn medAnalyticNullTauScaled(p:vec3f,d:vec3f,t0:f32,t1:f32,time:f32,step:u32,seed:u32,scaledBox:u32,scatterScale:f32,rateMult:f32)->vec3f {
    var tau=vec3f(1.);
    var curT=t0;
    let cap=select(16u,1u,medNullCount()==1u);
    for(var seg=0u;seg<cap;seg++) {
        let ns=medNextNullSeg(p,d,2u,time,curT,t1);
        if(!ns.ok) {break;}
        let mid=medOfObj(ns.inst);
        if(mid!=0u) {
            let isSc=ns.inst==scaledBox;
            let ss=select(1.,scatterScale,isSc);
            let rm=select(8.,rateMult,isSc);
            let rr=select(.025,medShadowRoulette,isSc);
            tau*=medTransScaled(medLoadRec(mid),ns.inst,time,p+ns.t0*d,d,ns.t1-ns.t0,medShadowKey(p,step+seg,seed),ss,rm,rr);
            if(peak(tau)<=0.) {return vec3f(0.);}
        }
        curT=ns.t1;
    }
    return tau;
}
fn medAnalyticNullTau(p:vec3f,d:vec3f,t0:f32,t1:f32,time:f32,step:u32,seed:u32)->vec3f {return medAnalyticNullTauScaled(p,d,t0,t1,time,step,seed,none,1.,8.);}
fn medShadowSegTau(id:u32,p:vec3f,d:vec3f,t0:f32,t1:f32,time:f32,step:u32,seed:u32)->vec3f {
    let seg=max(0.,t1-t0);
    if(seg<=0.) {return vec3f(1.);}
    let mid=medOfObj(id);
    if(mid!=0u) {
        return medTransScaled(medLoadRec(mid),id,time,p+t0*d,d,seg,medShadowKey(p,step,seed),1.,8.,.025);
    }
    let sa=objects[id].medium.xyz;
    if(peak(sa)>0.) {return exp(-sa*seg);}
    return vec3f(1.);
}
fn medLastStretch(media:ptr<function,MediumStack>,p:vec3f,d:vec3f,t0:f32,t1:f32,time:f32,step:u32,seed:u32)->vec3f {
    let top=select(none,mediumTop(media),hasMedTlas || hasGlass);
    if((hasMedTlas || hasGlass) && top!=none) {
        if(t1<0.9e5) {return medShadowSegTau(top,p,d,t0,t1,time,step,seed);}
    } else if(hasMedAnalytic) {
        return medAnalyticNullTau(p,d,t0,t1,time,step,seed);
    }
    return vec3f(1.);
}
// Single visibilityMed/medTransScaled tail call keeps full-inlining shader
// compilers (NIR/llvmpipe, DXC) from multiplying the traversal IR.
fn medVisibility(boxId:u32,p:vec3f,d:vec3f,dist:f32,time:f32,ignore:u32,scatterScale:f32,rateMult:f32,seed:u32)->VisHit {
    let bm=objects[boxId];
    let end=dist*(1.-1./262144.);
    let clearShadow=autoClearShadow();
    var prefix=vec3f(1.);var tailStart=0.;var tailWithin=boxId+1u;
    var fastLen=-1.;var fastNext=end;var fastMid=0u;
    if(hasMedAnalytic && bm.finish.w==0. && bm.medium.w==1.) {
        if(cam.panes==0u && ignore==0u && !clearShadow) {
            if(traverse(Ray(p,d),time,2u,0.,end).id!=none) {return VisHit();}
            return VisHit(medAnalyticNullTauScaled(p,d,0.,end,time,0u,seed,boxId,scatterScale,rateMult),false,end);
        }
        tailWithin=0u;
        let mid=medOfObj(boxId);
        if(mid!=0u) {
            let ns=medNextNullSeg(p,d,2u,time,0.,end);
            if(ns.ok && ns.inst==boxId && ns.t0==0. && traverse(Ray(p,d),time,nearestShadow,0.,ns.t1).id==none) {
                fastMid=mid;fastLen=ns.t1;fastNext=ns.t1;
            }
        }
    } else if(hasMedTlas && bm.finish.w==0. && bm.medium.w==1.) {
        let mid=medOfObj(boxId);
        if(mid!=0u) {
            var h=traverse(Ray(p,d),time,nearestShadow,0.,end);
            if(h.id==none) {
                if(!(end<0.9e5)) {return VisHit(vec3f(1.),false,end);}
                fastMid=mid;fastLen=end;fastNext=end;
            } else {
                if(medIsNull(h.id)) {h=medNullShadowSolid(p,d,0.,end,time,ignore,h);}
                if(h.id==boxId && !medNullFront(h,d,time)) {
                    fastMid=mid;fastLen=h.t;fastNext=h.t+max(1./524288.,h.t/262144.);
                } else {
                    let ho=objects[h.id];
                    let hd=isDielectric(ho,objPrio(h.id));
                    let passable=(ignore!=0u && ho.finish.w==0. && shadowGroupIgnored(ignore,(u32(ho.offset.w)>>1u)&255u)) ||
                                 ho.finish.w==-6. || ho.finish.w==-4. || medIsNull(h.id) ||
                                 (ho.finish.w==0. && (u32(ho.offset.w)&512u)!=0u && hd && ho.lamp.w>0.) ||
                                 (clearShadow && hd && ho.optic.z==0.) ||
                                 (hasMatExt && ho.finish.w==0. && ho.medium.w<=1. && meSheer(h.id)!=0u);
                    if(!passable) {return VisHit();}
                }
            }
        }
    }
    if(fastMid!=0u) {
        prefix=medTransScaled(medLoadRec(fastMid),boxId,time,p,d,fastLen,medShadowKey(p,0u,seed),scatterScale,rateMult,medShadowRoulette);
        if(peak(prefix)<=0. || fastNext>=end) {return VisHit(prefix,false,end);}
        tailStart=fastNext;tailWithin=0u;
    }
    let rest=visibilityMed(Ray(p,d),dist,time,tailStart,ignore,none,tailWithin,seed);
    return VisHit(prefix*rest.tau,rest.skipped,rest.t);
}
fn medWalk(vol:MedVol,m:MedRec,loP:vec3f,ld:vec3f,reach:f32,keyIn:u32,gather:bool,terminal:bool,apart:bool,weight:ptr<function,vec3f>,sum:ptr<function,vec3f>,scatterScale:f32)->MedStretch {
    var st=MedStretch(-1.,*weight,vec3f(0),0.,0.,vec3f(0),vec3f(0),0.,0.);
    var key=keyIn;
    let steps=m.maxSteps;
    var d=medDdaInit(vol,m,loP,ld,reach,steps);
    let emit=m.emitScale>0.;
    let rateMult=select(1.,8.,gather || terminal || emit);
    if(!gather && !terminal && !emit) {d.budget=0.;}
    let faint=1.e-3*peak(*weight);
    let floorRate=select(0.,min(medGatherCollisions/max(reach,1.e-4),d.budget),gather);
    for(var i=0u;i<steps;i++) {
        if(!medDdaStep(&d,vol,m,reach,floorRate,emit,scatterScale,rateMult,&key)) {break;}
        let t=d.t;let maj=d.rate;
        var h=medSample(vol,m,loP+t*ld);
        h.s*=scatterScale;
        if(gather) {
            let part=st.tr*(h.s/maj);
            let amount=peak(part);
            if(amount>0.) {
                key=hash32(key+0x2545f491u);
                st.sum+=amount;
                if(number(key)*st.sum<amount) {st.part=part/amount;st.at=t;}
            }
            st.tr*=max(vec3f(1.)-(vec3f(h.s)+h.a)/maj,vec3f(0.));
            if(st.stop>=0.) {
                if(peak(st.tr)<=faint) {
                    key=hash32(key+0x6a09e667u);
                    if((key>>31u)!=0u) {break;}
                    st.tr*=2.;
                }
                continue;
            }
        }
        if(emit) {
            let glow=*weight*(h.e/maj);
            if(apart) {st.glow+=glow;st.mid+=t*peak(glow);st.heft+=peak(glow);}
            else {*sum+=glow;}
        }
        if(!terminal) {
            key=hash32(key+0x85ebca6bu);
            if(number(key)<saturate(h.s/maj)) {
                st.stop=t;
                if(gather) {continue;}
                break;
            }
        }
        var loss=(vec3f(h.s)+h.a)/maj;
        if(!terminal) {loss=select(vec3f(1.),h.a/max(maj-h.s,1.e-30),maj>h.s);}
        let keep=max(vec3f(1.)-loss,vec3f(0.));
        if(apart) {
            let gone=*weight*(vec3f(1.)-keep);
            st.lost+=gone;st.mid+=t*peak(gone);st.heft+=peak(gone);
        }
        *weight*=keep;
        if(peak(*weight)<=0.) {break;}
    }
    return st;
}
fn medDirect(boxId:u32,p:vec3f,lobe:MedLobe,u:vec3f,time:f32,seed:u32,scatterScale:f32,rateMult:f32,groupOut:ptr<function,u32>)->vec3f {
    if(cam.lights==0u && cam.envP<=0.) {return vec3f(0);}
    let light=propose(p,p,vec3f(0),u.x,u.y,u.z,false,false);
    if(!(light.pdf>0.) || peak(light.power)<=0.) {return vec3f(0);}
    if(lobe.sealed && !light.delta) {return vec3f(0);}
    let pv=medPhaseVal(lobe,light.d);
    if(!(pv>0.)) {return vec3f(0);}
    var bw=select(balance(light.pdf,pv),1.,light.delta);
    let vh=medVisibility(boxId,p,light.d,light.length,time,light.skip,scatterScale,rateMult,seed);
    var tau=vh.tau;
    if(peak(tau)<=0.) {return vec3f(0);}
    if(vh.skipped && bw>1.e-12 && bw<1.) {bw=1.;}
    if(hasStar && light.star!=none) {tau*=coronaT(objects[light.star],Ray(p,light.d),light.length,seed+4u);}
    if(hasAir) {tau*=attenuation(p,light.d,light.length,seed+3u);}
    if(hasFire) {tau*=soot(Ray(p,light.d),light.length,time,random01(seed^0x13af7u));}
    if(hasGroups) {*groupOut=light.group;}
    return tau*light.power*(pv*bw/light.pdf);
}
fn medFogVeil(mp:ptr<function,MedState>,ahead:f32) {
    if(!hasLocal) {return;}
    let gone=(*mp).gone;
    let org=select((*mp).r.o,(*mp).r.o-gone*(*mp).r.d,gone>0.);
    let fog=analyticFog(org,(*mp).r.d,gone+ahead,0.,(*mp).fogOp);
    if(fog.w<=0.) {return;}
    let add=(*mp).weight*(fog.w*fog.xyz);
    (*mp).sum+=add;lgAdd(0u,add);
    (*mp).weight*=1.-fog.w;
    (*mp).fogOp=min(cam.fog1.w,(*mp).fogOp+(1.-(*mp).fogOp)*fog.w);
    if(hasMedia && (*mp).mask==1u) {(*mp).eyeVol+=add;(*mp).eyeTrans*=1.-fog.w;}
}
fn medEvalHetero(inst:u32,mid:u32,t0:f32,segLen:f32,time:f32,n:Net,key:u32,walkKey:u32,rkey:u32,fg:f32,firstSurf:bool,terminal:bool,primarySeg:bool,mp:ptr<function,MedState>)->u32 {
    if(!(segLen>0.)) {return 0u;}
    let hm=medLoadRec(mid);
    let vol=medLoadVol(hm.volSlot);
    let baseLobe=medPhaseLobe(hm,inst,(*mp).r.d);
    var lobe=baseLobe;
    let lit=hasMedLit && (hm.flags&1u)!=0u && cam.probes.w==0.;
    let gather=lit && !terminal && firstSurf && (*mp).mask==1u;
    let canSim=!gather && objects[inst].medium.w==1. && hm.emitScale<=0.;
    let simScale=select(1.,medSimScale(baseLobe,(*mp).scatters),canSim);
    if(simScale<1.) {lobe.g=0.;lobe.back=0.;lobe.share=0.;}
    let segOrg=(*mp).r.o+t0*(*mp).r.d;
    let lr=medLocalRay(inst,time,segOrg,(*mp).r.d);
    let hazy=hasLocal && (*mp).hazy;
    let gone=(*mp).gone;
    let medGroup=lightGroup(objects[inst]);
    var w=(*mp).weight;var medEmit=vec3f(0);
    let st=medWalk(vol,hm,lr.o,lr.d,segLen,walkKey,gather,terminal,hazy,&w,&medEmit,simScale);
    (*mp).weight=w;(*mp).sum+=medEmit;lgAdd(medGroup,medEmit);
    let eyeOrg=select((*mp).r.o,(*mp).r.o-gone*(*mp).r.d,gone>0.);
    if(hazy && st.heft>0.) {
        let fog=analyticFog(eyeOrg,(*mp).r.d,gone+t0+st.mid/st.heft,0.,0.);
        let add=st.lost*(fog.w*fog.xyz);
        let glow=st.glow*(1.-fog.w);
        (*mp).sum+=add+glow;lgAdd(0u,add);lgAdd(medGroup,glow);
        if(hasMedia && (*mp).mask==1u) {(*mp).eyeVol+=add;}
    }
    let mdGather=st.sum>0.;
    let mdScatter=st.stop>=0. && lit && !gather;
    if(st.stop>=0. && !gather && hazy) {medFogVeil(mp,t0+st.stop);}
    let nextScatters=select((*mp).scatters,(*mp).scatters+1u,(*mp).scatters<hm.maxScatters);
    if(hasMedLit && (mdGather || mdScatter)) {
        var u=vec3f(random01(walkKey^0x1b873593u),random01(walkKey^0x85ebca6bu),random01(walkKey^0xc2b2ae35u));
        if(primarySeg) {u=vec3f(draw(n,key+5u),draw(n,key+6u),draw(n,key+7u));}
        var mdScale=(*mp).weight;
        if(mdGather) {
            var front=0.;
            if(hazy) {front=analyticFog(eyeOrg,(*mp).r.d,gone+t0+st.at,0.,0.).w;}
            mdScale=(1.-front)*st.sum*st.part;
        }
        let mdPos=segOrg+select(st.stop,st.at,mdGather)*(*mp).r.d;
        let mdSim=select(select(1.,medSimScale(baseLobe,nextScatters),canSim),1.,mdGather);
        let mdRate=select(medShadowRateMult,8.,mdGather);
        let sseed=hash32(walkKey^0x7f4a7c15u);
        var mdGroup=0u;
        let md=mdScale*medDirect(inst,mdPos,lobe,u,time,sseed,mdSim,mdRate,&mdGroup);
        (*mp).sum+=md;lgAdd(mdGroup,md);
    }
    if(st.stop<0.) {return 0u;}
    let tStop=t0+st.stop;
    if(gather && hazy) {medFogVeil(mp,tStop);}
    (*mp).width+=tStop*(*mp).spread;
    (*mp).spread=max((*mp).spread,.35);
    if(fg>0.) {(*mp).minAlpha=filterGlossyAlpha((*mp).minAlpha,.35,fg);}
    (*mp).mask=4u;
    let bs=vec3f(draw(n,key+8u),draw(n,key+9u),draw(n,key+10u));
    let p=segOrg+st.stop*(*mp).r.d;
    let d=medPhaseSample(lobe,bs);
    (*mp).r=Ray(p,d);(*mp).lastGloss=vec3f(0);
    (*mp).pdf=select(0.,medPhaseVal(lobe,d),lit && !lobe.sealed);(*mp).lastDist=0.;
    if((*mp).pdf>0.) {(*mp).fireShare=vec3f(1);}
    (*mp).lastLtPos=p;(*mp).lastLtN=vec3f(0);
    (*mp).fogPath=false;(*mp).receiver=false;(*mp).caustic=false;
    if((*mp).scatters<hm.maxScatters) {(*mp).scatters+=1u;(*mp).limit+=1u;}
    if(lit) {
        let deep=(*mp).scatters>=8u;
        let keep=min(1.,select(4.,1.,deep)*peak((*mp).weight));
        let uRr=select(draw(n,key+11u),random01(rkey^0xbe5466cfu),deep);
        if(uRr>=keep) {return 2u;}
        (*mp).weight/=keep;
    }
    return 1u;
}
fn medWalkAnalytic(segEnd:f32,time:f32,n:Net,key:u32,fg:f32,firstSurf:bool,terminal:bool,mp:ptr<function,MedState>)->u32 {
    var curT=0.;
    let cap=select(16u,1u,medNullCount()==1u);
    let rkey=hash32(n.seed+key+0x9e3779b9u*n.sample);
    for(var seg=0u;seg<cap;seg++) {
        let ns=medNextNullSeg((*mp).r.o,(*mp).r.d,(*mp).mask,time,curT,segEnd);
        if(!ns.ok) {break;}
        let mid=medOfObj(ns.inst);
        if(mid!=0u) {
            let wk=select(hash32(rkey^(seg*0x9e3779b9u)^0x51a7c3e5u),rkey^0x51a7c3e5u,seg==0u);
            let act=medEvalHetero(ns.inst,mid,ns.t0,ns.t1-ns.t0,time,n,key,wk,rkey,fg,firstSurf,terminal,seg==0u,mp);
            if(act!=0u) {return act;}
        }
        curT=ns.t1;
    }
    return 0u;
}
fn medSkinFrost(id:u32,pos:vec3f,geo:vec3f,time:f32)->f32 {
    let mid=medOfObj(id);
    if(mid==0u) {return 1.;}
    let hm=medLoadRec(mid);
    if(hm.skinFrost<=0.) {return 1.;}
    let lr=medLocalRay(id,time,pos,geo);
    var lp=lr.o;
    let minHalf=min(hm.halfExt.x,min(hm.halfExt.y,hm.halfExt.z));
    let lnLen=length(lr.d);
    if(lnLen>1.e-8) {lp-=(lr.d/lnLen)*(.012*minHalf);}
    let hs=medSample(medLoadVol(hm.volSlot),hm,lp);
    let maj=max(hm.majorant,1.e-6);
    return 1.-saturate(hm.skinFrost*smoothstep(.15*maj,.9*maj,hs.s));
}
