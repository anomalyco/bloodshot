// SAOH many-light BVH traversal mirroring src/gpu/light_tree_sample.h and
// lt_sample/lt_pmf in src/linux/trace/light.c. Reads the host-built
// BsLightTreeHeader / BsLightTreeNode[] / order[] / BsLightTreeDistant[]
// buffer packed into data[] at word offset cam.lightTree (0 = inactive) via
// indexAt(), so both flat storage buffers and paged textures work unchanged.
const ltFlagTwoSided: u32 = 1u;
const ltFlagOmni: u32 = 2u;
const ltHeaderWords: u32 = 16u;
const ltNodeWords: u32 = 16u;

fn ltF32(word:u32)->f32 {return bitcast<f32>(indexAt(word));}
fn ltSinSub(sa:f32,ca:f32,sb:f32,cb:f32)->f32 {
    return select(clamp(sa*cb-ca*sb,0.,1.),0.,ca>=cb);
}
fn ltImportance(nodeOff:u32,p:vec3f,n:vec3f)->f32 {
    let flux=ltF32(nodeOff+3u);
    if(!(flux>0.)) {return 0.;}
    let bmin=vec3f(ltF32(nodeOff),ltF32(nodeOff+1u),ltF32(nodeOff+2u));
    let bmax=vec3f(ltF32(nodeOff+4u),ltF32(nodeOff+5u),ltF32(nodeOff+6u));
    let pc=.5*(bmin+bmax);
    let h=.5*(bmax-bmin);
    let r2=dot(h,h);
    let toC=pc-p;
    let d2c=dot(toC,toC);
    let db=p-clamp(p,bmin,bmax);
    let d2Box=dot(db,db);
    let hasN=dot(n,n)>.25;
    let flags=indexAt(nodeOff+15u);
    let omni=(flags&ltFlagOmni)!=0u;
    let two=(flags&ltFlagTwoSided)!=0u;
    let scaleEps=1.e-5*max(1.,sqrt(d2c)+sqrt(r2));

    var maxNd=0.;
    if(hasN) {
        maxNd=dot(n,toC)+dot(abs(n),h);
        if(maxNd<=-scaleEps) {return 0.;}
    }
    let cosO=ltF32(nodeOff+7u);
    let axis=vec3f(ltF32(nodeOff+8u),ltF32(nodeOff+9u),ltF32(nodeOff+10u));
    let cosE=ltF32(nodeOff+11u);
    let sinO=sqrt(max(0.,1.-cosO*cosO));
    if(!omni && !two && cosO>0. && cosE>=0.) {
        let sinE=sqrt(max(0.,1.-cosE*cosE));
        let cosOe=cosO*cosE-sinO*sinE;
        if(cosOe>=0.) {
            let maxAd=-dot(axis,toC)+dot(abs(axis),h);
            let req=max(0.,cosOe-2.e-4)*sqrt(d2Box);
            if(maxAd<=req-scaleEps) {return 0.;}
        }
    }
    var emitF=1.;var recvF=1.;
    if(d2c>r2*1.0002 && d2c>1.e-20) {
        let invDc=1./sqrt(d2c);
        let wi=toC*invDc;
        let sinU=min(1.,sqrt(r2)*invDc);
        let cosU=sqrt(max(0.,1.-sinU*sinU));
        if(!omni) {
            var cosT=-dot(axis,wi);
            if(two) {cosT=abs(cosT);}
            cosT=clamp(cosT,-1.,1.);
            let sinT=sqrt(max(0.,1.-cosT*cosT));
            let cosT1=ltCosSub(sinT,cosT,sinO,cosO);
            let sinT1=ltSinSub(sinT,cosT,sinO,cosO);
            let cosTp=ltCosSub(sinT1,cosT1,sinU,cosU);
            if(cosTp<=cosE-2.e-4) {return 0.;}
            emitF=select(max(cosTp,.25),max(cosTp,1.e-4),cosE>=0.);
        }
        if(hasN) {
            let cosI=clamp(dot(n,wi),-1.,1.);
            let sinI=sqrt(max(0.,1.-cosI*cosI));
            let cosIp=ltCosSub(sinI,cosI,sinU,cosU);
            if(cosIp<=-2.e-4) {return 0.;}
            recvF=max(cosIp,1.e-4);
        }
    } else {
        if(hasN && d2Box>1.e-12) {
            recvF=clamp(maxNd/sqrt(max(d2Box,maxNd*maxNd)),1.e-4,1.);
        }
        if(!omni && !two && cosO>.9999 && cosE>=0. && d2Box>1.e-12) {
            let ad=-dot(axis,toC)+dot(abs(axis),h);
            emitF=clamp(ad/sqrt(max(d2Box,ad*ad)),1.e-4,1.);
        }
    }
    let d2Eff=max(d2c,max(.25*r2,1.e-4));
    let imp=(flux*emitF*recvF)/d2Eff;
    let bits=bitcast<u32>(imp);
    if(bits>=0x80000000u || bits==0u || bits>0x7f800000u) {return 0.;}
    return select(min(imp,1.e30),1.e30,bits==0x7f800000u);
}
fn ltBranchProb(leftOff:u32,rightOff:u32,p:vec3f,n:vec3f)->f32 {
    var wl=ltImportance(leftOff,p,n);
    var wr=ltImportance(rightOff,p,n);
    if(wl<=0. && wr<=0.) {
        wl=ltF32(leftOff+3u);
        wr=ltF32(rightOff+3u);
        if(wl<=0. && wr<=0.) {return .5;}
    }
    if(wr<=0.) {return 1.;}
    if(wl<=0.) {return 0.;}
    var pl=0.;
    if(wl>=wr) {pl=1./(1.+wr/wl);} else {let r=wl/wr;pl=r/(1.+r);}
    return clamp(pl,1.e-6,1.-1.e-6);
}
fn ltSample(p:vec3f,n:vec3f,uIn:f32)->LightPick {
    let base=cam.lightTree;
    let oneMinusUlp=bitcast<f32>(0x3f7fffffu);
    var u=clamp(uIn,0.,oneMinusUlp);
    let distCount=indexAt(base+3u);
    let pDistCond=ltF32(base+8u);
    if(distCount>0u && u<pDistCond) {
        let ud=min(u/pDistCond,oneMinusUlp);
        let distOff=base+indexAt(base+6u);
        var left=0u;var right=distCount-1u;
        while(left<right) {
            let mid=(left+right)>>1u;
            if(ud>=ltF32(distOff+2u*mid+1u)) {left=mid+1u;} else {right=mid;}
        }
        let id=indexAt(distOff+2u*left);
        let pmf=objects[id].ny.w*(1.-cam.envP);
        if(!(pmf>0.)) {return LightPick(none,0.);}
        return LightPick(id,pmf);
    }
    if(pDistCond>0.) {
        let pf=1.-pDistCond;
        if(pf<=0.) {return LightPick(none,0.);}
        u=min((u-pDistCond)/pf,oneMinusUlp);
    }
    let finiteCount=indexAt(base+2u);
    if(finiteCount==0u) {return LightPick(none,0.);}
    let nodesBase=base+ltHeaderWords;
    let guard=indexAt(base+7u)+2u;
    var idx=0u;var pmf=1.;
    for(var step=0u;step<guard;step++) {
        let off=nodesBase+idx*ltNodeWords;
        let childOrLight=indexAt(off+12u);
        if(indexAt(off+14u)<=1u) {
            let out=pmf*ltF32(base+9u);
            if(!(out>0.)) {return LightPick(none,0.);}
            return LightPick(childOrLight,out);
        }
        let li=idx+1u;let ri=childOrLight;
        let pl=ltBranchProb(nodesBase+li*ltNodeWords,nodesBase+ri*ltNodeWords,p,n);
        if(pl>=1.) {idx=li;}
        else if(pl<=0.) {idx=ri;}
        else if(u<pl) {u=min(u/pl,oneMinusUlp);pmf*=pl;idx=li;}
        else {let pr=1.-pl;u=min((u-pl)/pr,oneMinusUlp);pmf*=pr;idx=ri;}
    }
    return LightPick(none,0.);
}
fn ltPmf(lightIdx:u32,p:vec3f,n:vec3f)->f32 {
    let base=cam.lightTree;
    if(lightIdx>=indexAt(base+4u)) {return 0.;}
    let rank=indexAt(base+indexAt(base+5u)+lightIdx);
    if(rank>=indexAt(base+2u)) {return 0.;}
    let nodesBase=base+ltHeaderWords;
    let guard=indexAt(base+7u)+2u;
    var idx=0u;var pmf=1.;
    for(var step=0u;step<guard;step++) {
        let off=nodesBase+idx*ltNodeWords;
        if(indexAt(off+14u)<=1u) {return ltF32(base+9u)*pmf;}
        let li=idx+1u;let ri=indexAt(off+12u);
        let lOff=nodesBase+li*ltNodeWords;
        let pl=ltBranchProb(lOff,nodesBase+ri*ltNodeWords,p,n);
        if(rank<indexAt(lOff+13u)+indexAt(lOff+14u)) {pmf*=pl;idx=li;}
        else {pmf*=1.-pl;idx=ri;}
        if(pmf<=0.) {return 0.;}
    }
    return 0.;
}
