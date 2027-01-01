// Full BsMatExt evaluation for wgpu (23/23 MaterialMasks3D slots with linear
// alpha, all 6 weather_flags including ray-traced crevice AO, dual-lobe woven
// cloth, forward-scattering HG BTDF, and Sadeghi-style microcylinder R + TT).
// Mirrors src/linux/trace/{mat_ext.h,mat_ext.c,cloth_microcyl.h,surface.c,bsdf.c}.
// Appended only when MatExtOn (1ull << 34) is set; keeps Surface and Closure
// unchanged via per-invocation var<private> state (surface/finish never nest
// while a prior Surface/Closure's MatExt state is still read).
const hasMatExt=true;

const ME_MASK_BIND:u32=0x0000ffffu; const ME_MASK_INVERT:u32=1u<<18u; const ME_MASK_REPLACE:u32=1u<<19u;
const ME_MASK_SRGB:u32=1u<<20u; const ME_MASK_TRI:u32=1u<<21u; const ME_MASK_MESH_UV:u32=1u<<22u;
const ME_W_AO:u32=1u; const ME_W_MOTTLE:u32=2u; const ME_W_TOP:u32=4u; const ME_W_GRIME:u32=8u; const ME_W_WET_UV:u32=32u;

struct MeCoord { uv:vec2f, dx:vec2f, dy:vec2f, p:vec3f, n:vec3f, pitch:f32, scale:f32, }
struct MeSurf {
    rec:u32, bits:u32, wf:u32, coat:f32,
    weft:f32, weftShare:f32, weftRough:f32, mc:MeCoord,
}
struct MeClo {
    coatParam:vec4f, filmNm:f32,
    tail:vec3f, tailDiel:vec3f,
    weftF0:vec3f, weftBoost:vec3f,
    weftAlpha:vec2f, weftTtScale:vec2f, fwd:vec2f,
    weftShare:f32, clothMode:u32,
    kt:vec3f, hasKt:bool,
}
struct MeFin { sw:f32, st:vec3f, baseIor:f32, aniso:f32, coatW:f32, coatIor:f32, fiberCloth:bool, }
struct MeGloss { gloss:vec3f, diffScale:vec3f, pdf:f32, }

var<private> meCur:MeSurf;
var<private> meClo:MeClo;
// Single-gather-site cache for the 23 MaskRef slots + weave_warp so shader
// compilers (NIR/llvmpipe, DXC, SPIR-V) do not inline the anisotropic/triplanar
// sampler 24 separate times per variant.
var<private> meVal:array<f32,23>;
var<private> meCol:array<vec3f,3>;
var<private> meWarp:f32;

fn meRecOf(id:u32)->u32 {if(cam.extBase==0u) {return 0u;} return indexAt(indexAt(cam.extBase-select(1u,17u,hasFogAirExt))+id);}
fn meU(rec:u32,off:u32)->u32 {return indexAt(rec+off);}
fn meF(rec:u32,off:u32)->f32 {return bitcast<f32>(indexAt(rec+off));}
fn meV4(rec:u32,off:u32)->vec4f {return vec4f(meF(rec,off),meF(rec,off+1u),meF(rec,off+2u),meF(rec,off+3u));}
fn meSlot(rec:u32,k:u32)->u32 {return indexAt(rec+1u+k);}
fn meUnpack4(u:u32)->vec4f {return vec4f(f32(u&255u),f32((u>>8u)&255u),f32((u>>16u)&255u),f32((u>>24u)&255u))*(1./255.);}

// Unified RGBA atlas sampling (linear alpha in .w; mirrors maps.c:pt_tex / pt_tex_a).
fn meBilinear4(base:u32,size:vec2u,uv:vec2f,mode:u32)->vec4f {
    let p=uv*vec2f(size)-.5;
    let i=vec2i(floor(p));let k=fract(p);
    let x=u32(wrap(i.x,i32(size.x),mode%3u));
    let a=u32(wrap(i.x+1,i32(size.x),mode%3u));
    let y=base+size.x*u32(wrap(i.y,i32(size.y),mode/3u));
    let b=base+size.x*u32(wrap(i.y+1,i32(size.y),mode/3u));
    return mix(
        mix(bitcast<vec4f>(texelAt(y+x)),bitcast<vec4f>(texelAt(y+a)),k.x),
        mix(bitcast<vec4f>(texelAt(b+x)),bitcast<vec4f>(texelAt(b+a)),k.x),
        k.y);
}
fn meTexLevel4(id:u32,color:bool,coord:vec2f,lodIn:f32)->vec4f {
    let info=texelAt(2u*((id&4095u)-1u)+u32(color));
    let mode=id>>12u;
    var size=info.xy;var base=info.z;
    if(info.w<=1u) {return bitcast<vec4f>(texelAt(base));}
    let ok=all(coord==coord) && all(abs(coord)<vec2f(3.4e38));
    let lod=select(f32(info.w-1u),clamp(lodIn,0.,f32(info.w-1u)),ok);
    let lvl=u32(lod);
    for(var i=0u;i<lvl;i++) {base+=size.x*size.y;size=(size+1u)/2u;}
    if(!ok) {return bitcast<vec4f>(texelAt(base));}
    let clamped=vec2<bool>(mode%3u==1u,mode/3u==1u);
    let st=select(coord,select(2.*fract(.5*coord),saturate(coord),clamped),abs(coord)>vec2f(16000.));
    var val=meBilinear4(base,size,st,mode);
    let frac=fract(lod);
    if(frac>0. && lvl+1u<info.w) {val=mix(val,meBilinear4(base+size.x*size.y,(size+1u)/2u,st,mode),frac);}
    return val;
}
fn meTex4(id:u32,color:bool,uv:UV)->vec4f {
    let info=texelAt(2u*((id&4095u)-1u)+u32(color));
    let mode=id>>12u;
    var size=info.xy;var base=info.z;
    if(info.w==1u) {return bitcast<vec4f>(texelAt(base));}
    let clamped=vec2<bool>(mode%3u==1u,mode/3u==1u);
    let st=select(uv.st,select(2.*fract(.5*uv.st),saturate(uv.st),clamped),abs(uv.st)>vec2f(16000.));
    let a=uv.dx*vec2f(size);let b=uv.dy*vec2f(size);
    let ok=all(uv.st==uv.st) && all(abs(uv.st)<vec2f(3.4e38)) &&
           all(a==a) && all(b==b) && all(abs(a)<vec2f(2.e9)) && all(abs(b)<vec2f(2.e9));
    let diag=select(vec2f(0),a*a+b*b,ok);
    let xy=select(0.,a.x*a.y+b.x*b.y,ok);
    let halfD=.5*sqrt(sq(diag.x-diag.y)+4.*xy*xy);
    let mean=.5*(diag.x+diag.y);
    let major=sqrt(mean+halfD);
    if(ok && major<=1.) {return meBilinear4(base,size,st,mode);}
    var minor=1.;var lod=f32(info.w-1u);
    if(ok && major==major && major<1.e30) {
        minor=max(max(1.,major/16.),sqrt(max(0.,mean-halfD)));
        lod=min(log2(minor),lod);
    }
    for(var i=0u;i<u32(lod);i++) {base+=size.x*size.y;size=(size+1u)/2u;}
    if(!ok || all(size==vec2u(1))) {return bitcast<vec4f>(texelAt(base));}
    let dir=select(vec2f(xy,mean+halfD-diag.x),vec2f(mean+halfD-diag.y,xy),diag.x>diag.y);
    let axis=dir*(major/(max(1.e-15,length(dir))*vec2f(info.xy)));
    let steps=u32(clamp(ceil(major/minor-.05),1.,16.));
    var sum=vec4f(0.);
    for(var j=0u;j<steps;j++) {
        let centre=st+axis*((f32(j)+.5)/f32(steps)-.5);
        var v=meBilinear4(base,size,centre,mode);
        if(fract(lod)>0.) {v=mix(v,meBilinear4(base+size.x*size.y,(size+1u)/2u,centre,mode),fract(lod));}
        sum+=v;
    }
    return sum/f32(steps);
}
fn meMaskSample4(mref:u32,mc:MeCoord)->vec4f {
    if(!hasMaps) {return vec4f(1.);}
    let id=mref&ME_MASK_BIND;
    let srgb=(mref&ME_MASK_SRGB)!=0u;
    if((mref&ME_MASK_TRI)!=0u) {
        let w=triWeights(mc.n);
        let lod=triLod(f32(id),srgb,abs(mc.scale),mc.pitch);
        let coords=array<vec2f,3>(vec2f(mc.p.z,mc.p.y),vec2f(mc.p.x,mc.p.z),vec2f(mc.p.x,mc.p.y));
        var acc=vec4f(0.);
        for(var ax=0u;ax<3u;ax++) {
            let wa=w[ax];
            if(wa>1.e-4) {acc+=wa*meTexLevel4(id,srgb,imageUv(coords[ax],mc.scale),lod);}
        }
        return acc;
    }
    var uv=mc.uv;var dx=mc.dx;var dy=mc.dy;
    if((mref&ME_MASK_MESH_UV)!=0u && mc.scale!=1. && abs(mc.scale)>1.e-12) {
        let inv=1./mc.scale;
        uv=(uv-vec2f(0.,1.))*inv+vec2f(0.,1.);
        dx*=inv;dy*=inv;
    }
    return meTex4(id,srgb,UV(uv,dx,dy));
}
fn meGather(coatUv:UV,includePre:bool,includeWarp:bool) {
    if(!hasMaps) {return;}
    let rec=meCur.rec;
    if(rec==0u) {return;}
    let eb=meCur.bits;
    let warp=select(0u,meU(rec,52u),includeWarp);
    if(eb==0u && warp==0u) {return;}
    for(var k=0u;k<24u;k++) {
        var mref=0u;
        if(k<23u) {
            if(!includePre && (k==0u || k==22u)) {continue;}
            if((eb&(1u<<k))==0u) {continue;}
            mref=meSlot(rec,k);
        } else {
            if(warp==0u) {continue;}
            mref=warp;
        }
        var mc=meCur.mc;
        if(k==2u) {mc.uv=coatUv.st;mc.dx=coatUv.dx;mc.dy=coatUv.dy;}
        let s4=meMaskSample4(mref,mc);
        let inv=(mref&ME_MASK_INVERT)!=0u;
        if(k==3u || k==5u || k==11u) {
            let ci=select(select(2u,1u,k==5u),0u,k==3u);
            meCol[ci]=select(s4.xyz,vec3f(1.)-s4.xyz,inv);
        } else {
            let raw=s4[(mref>>16u)&3u];
            let v=select(raw,1.-raw,inv);
            if(k==23u) {meWarp=v;} else {meVal[k]=v;}
        }
    }
}
fn meApply1(k:u32,base:f32)->f32 {let v=meVal[k];return select(base*v,v,(meSlot(meCur.rec,k)&ME_MASK_REPLACE)!=0u);}
fn meApply3(k:u32,ci:u32,base:vec3f)->vec3f {let v=meCol[ci];return select(base*v,v,(meSlot(meCur.rec,k)&ME_MASK_REPLACE)!=0u);}

// Per-hit surface hooks (mirrors src/linux/trace/surface.c).
fn meSurfReset(id:u32,m:Object) {
    var rec=0u;
    if(m.finish.w==0.) {rec=meRecOf(id);}
    var bits=0u;var wf=0u;
    if(rec!=0u) {bits=meU(rec,0u);wf=meU(rec,27u);}
    meCur=MeSurf(rec,bits,wf,m.finish.x,0.,0.,m.base.w,MeCoord());
}
fn meHasWeather()->bool {return (meCur.wf&(ME_W_MOTTLE|ME_W_TOP|ME_W_GRIME))!=0u;}
fn meHasBit(bit:u32)->bool {return hasMaps && (meCur.bits&(1u<<bit))!=0u;}
fn meHasUv()->bool {return hasMaps && meCur.rec!=0u && (meCur.bits!=0u || meU(meCur.rec,52u)!=0u);}
fn meWetMeshUv()->bool {return (meCur.wf&ME_W_WET_UV)!=0u;}
fn meHasMottleBump()->bool {return (meCur.wf&ME_W_MOTTLE)!=0u && meF(meCur.rec,34u)>0.;}
fn meFaceCoord(surf:Face,q:vec2f,lp:vec3f,uv:UV,width:f32,scale:f32,time:f32)->MeCoord {
    var ln=(1.-q.x-q.y)*normal(surf.a,surf.delta,time)+q.x*normal(surf.b,surf.delta,time)+q.y*normal(surf.c,surf.delta,time);
    let ln2=dot(ln,ln);
    ln=select(vec3f(0.,0.,1.),ln*inverseSqrt(max(ln2,1.e-32)),ln2>1.e-20);
    let ax=surf.pose0.axis;
    let invS=1./max(max(length(ax[0]),length(ax[1])),max(length(ax[2]),1.e-6));
    return MeCoord(uv.st,uv.dx,uv.dy,lp,ln,width*invS,scale);
}
fn meSurfPre(surf:Face,q:vec2f,lp:vec3f,uv:UV,width:f32,scale:f32,coatIn:f32,hIn:f32,time:f32)->vec2f {
    if(!hasMaps || !meHasUv()) {return vec2f(coatIn,hIn);}
    let mc=meFaceCoord(surf,q,lp,uv,width,scale,time);
    meCur.mc=mc;
    if(!hasPom) {return vec2f(coatIn,hIn);}
    let rec=meCur.rec;let eb=meCur.bits;
    var coat=coatIn;var h=hIn;
    for(var i=0u;i<2u;i++) {
        let k=select(22u,0u,i==0u);
        if((eb&(1u<<k))==0u) {continue;}
        let mref=meSlot(rec,k);
        let raw=meMaskSample4(mref,mc)[(mref>>16u)&3u];
        meVal[k]=select(raw,1.-raw,(mref&ME_MASK_INVERT)!=0u);
    }
    if((eb&(1u<<0u))!=0u) {coat=saturate(meApply1(0u,coat));}
    if((eb&(1u<<22u))!=0u) {h=max(0.,meApply1(22u,h));}
    meCur.coat=coat;
    return vec2f(coat,h);
}
fn meSurfApply(s:ptr<function,Surface>,uv:UV,coatUv:UV,eff:ptr<function,vec4f>,effAo:ptr<function,f32>,doPre:bool) {
    if(!hasMaps) {return;}
    let rec=meCur.rec;
    if(rec==0u) {return;}
    let eb=meCur.bits;
    let warp=meU(rec,52u);
    if(eb==0u && warp==0u) {return;}
    meCur.mc.uv=uv.st;meCur.mc.dx=uv.dx;meCur.mc.dy=uv.dy;
    meGather(coatUv,doPre,true);
    if(doPre && (eb&1u)!=0u) {meCur.coat=saturate(meApply1(0u,meCur.coat));}
    if(warp!=0u) {
        let wf=meUnpack4(meU(rec,53u));
        let wa=-max(meF(rec,54u),1.e-6);
        let cover=saturate(meWarp);
        if(cover<=1.e-5) {
            (*s).base*=wf.xyz;(*s).rough=wf.w;meCur.weft=wa;
        } else if(cover<1.-1.e-5) {
            (*s).base*=mix(wf.xyz,vec3f(1.),cover);
            meCur.weft=wa;meCur.weftShare=1.-cover;meCur.weftRough=wf.w;
        }
    }
    if(eb!=0u) {
        if((eb&(1u<<21u))!=0u) {*effAo=saturate(meApply1(21u,*effAo));}
        var e=*eff;
        if((eb&(1u<<7u))!=0u) {e.x=max(0.,meApply1(7u,e.x));}
        if((eb&(1u<<2u))!=0u) {e.y=max(0.,meApply1(2u,e.y));}
        if((eb&(1u<<19u))!=0u) {e.z=saturate(meApply1(19u,e.z));}
        if((eb&(1u<<20u))!=0u) {e.w=saturate(meApply1(20u,e.w));}
        *eff=e;
    }
}
fn meSurfPostPom(s:ptr<function,Surface>,uv:UV,coatUv:UV,eff:ptr<function,vec4f>,effAo:ptr<function,f32>) {meSurfApply(s,uv,coatUv,eff,effAo,!hasPom);}
fn meSphereSurf(s:ptr<function,Surface>,uv:UV,lp:vec3f,ln:vec3f,pitch:f32,scale:f32,eff:ptr<function,vec4f>,effAo:ptr<function,f32>) {
    meCur.mc=MeCoord(uv.st,uv.dx,uv.dy,lp,ln,pitch,scale);
    meSurfApply(s,uv,uv,eff,effAo,true);
}
fn meSurfSss(s:ptr<function,Surface>) {if(hasMaps && (meCur.bits&(1u<<14u))!=0u) {(*s).tissue=vec2f(saturate(meVal[14u]),0.);}}
fn meWeftMul(k:f32) {if(meCur.weftShare>0.) {meCur.weftRough*=k;}}
fn meWeftAdd(d:f32) {if(meCur.weftShare>0.) {meCur.weftRough=saturate(meCur.weftRough+d);}}
fn meWeftWiden(v:f32,isAa:bool) {if(meCur.weftShare>0.) {meCur.weftRough=select(sqrt(saturate(meCur.weftRough*meCur.weftRough+v)),widenRough(meCur.weftRough,v),isAa);}}
fn meHasSssMask(id:u32)->bool {if(!hasMaps || !hasSkin) {return false;} let rec=meRecOf(id);return rec!=0u && (meU(rec,0u)&(1u<<14u))!=0u;}
fn meSkinSssOk(id:u32,f:Face,q:vec2f,uv:UV,width:f32,scale:f32,time:f32)->bool {
    if(!hasMaps || !hasSkin) {return true;}
    let rec=meRecOf(id);
    let mref=meSlot(rec,14u);
    let pb=position(f.b,f.delta,time);let pc=position(f.c,f.delta,time);
    let lp=f.p+q.x*(pb-f.p)+q.y*(pc-f.p);
    let raw=meMaskSample4(mref,meFaceCoord(f,q,lp,uv,width,scale,time))[(mref>>16u)&3u];
    return select(raw,1.-raw,(mref&ME_MASK_INVERT)!=0u)>=.5;
}

// Procedural 3D weathering and ray-traced crevice AO (mirrors mat_ext.h / mat_ext.c).
fn mePlasmaHash(kIn:u32)->f32 {
    var k=kIn;
    k^=k>>16u;k*=0x7feb352du;
    k^=k>>15u;k*=0x846ca68bu;
    return f32(k>>8u)*(1./16777216.);
}
fn meRockNoise(qIn:vec3f)->vec4f {
    let q=clamp(qIn,vec3f(-2.e9),vec3f(2.e9));
    let a=floor(q);let f=q-a;
    let u=f*f*(3.-2.*f);let du=6.*f*(1.-f);
    let ai=bitcast<vec3u>(vec3i(a));
    var k=ai.x+379u*ai.y+104729u*ai.z;
    let z0=vec4f(mePlasmaHash(k),mePlasmaHash(k+1u),mePlasmaHash(k+379u),mePlasmaHash(k+380u));
    k+=104729u;
    let z1=vec4f(mePlasmaHash(k),mePlasmaHash(k+1u),mePlasmaHash(k+379u),mePlasmaHash(k+380u));
    let z=z1-z0;let v=z0+u.z*z;
    let row=v.xz+u.x*(v.yw-v.xz);
    let dz=z.xz+u.x*(z.yw-z.xz);
    return vec4f(du.x*mix(v.y-v.x,v.w-v.z,u.y),du.y*(row.y-row.x),
                 du.z*mix(dz.x,dz.y,u.y),mix(row.x,row.y,u.y)-.5);
}
fn mePlasmaNoise(pIn:vec3f)->f32 {
    let p=clamp(pIn,vec3f(-2.e9),vec3f(2.e9));
    let a=floor(p);var f=p-a;
    f=f*f*(3.-2.*f);
    let ai=bitcast<vec3u>(vec3i(a));
    var k=ai.x+379u*ai.y+104729u*ai.z;
    let z0=vec4f(mePlasmaHash(k),mePlasmaHash(k+1u),mePlasmaHash(k+379u),mePlasmaHash(k+380u));
    k+=104729u;
    let z1=vec4f(mePlasmaHash(k),mePlasmaHash(k+1u),mePlasmaHash(k+379u),mePlasmaHash(k+380u));
    let v=z0+f.z*(z1-z0);
    let u=v.xz+f.x*(v.yw-v.xz);
    return mix(u.x,u.y,f.y);
}
fn meApplyWeather(wp:vec3f,n:vec3f,pitch:f32,s:ptr<function,Surface>,bump:ptr<function,vec3f>) {
    let wf=meCur.wf;
    if((wf&(ME_W_MOTTLE|ME_W_TOP|ME_W_GRIME))==0u) {return;}
    let rec=meCur.rec;
    let mottle=meV4(rec,32u);
    let sc=max(mottle.w,1.e-4);
    if((wf&ME_W_MOTTLE)!=0u) {
        let q=wp*sc;let fp=pitch*sc;
        let f0=1.-smoothstep(.25,.9,fp);
        let f1=1.-smoothstep(.25,.9,fp*3.17);
        let f2=1.-smoothstep(.25,.9,fp*11.3);
        var n0=vec4f(0.);if(f0>0.) {n0=meRockNoise(q);}
        var n1=vec4f(0.);if(f1>0.) {n1=meRockNoise(q.yzx*3.17+.65*n0.w).zxyw;}
        var n2=vec4f(0.);if(f2>0.) {n2=meRockNoise(q.zxy*11.3+.45*n1.w).yzxw;}
        let val=f0*.55*n0.w+f1*.30*n1.w+f2*.15*n2.w;
        if(mottle.x>0.) {
            let shift=vec3f(1.)+mottle.x*(vec3f(1.15*val)+vec3f(.08,.01,-.09)*(f0*n0.w));
            (*s).base=saturate((*s).base*max(vec3f(.12),shift));
        }
        if(mottle.y>0.) {(*s).rough=saturate((*s).rough+mottle.y*(.65*val+.25*f1*n1.w));}
        if(mottle.z>0.) {
            let grad=f0*.35*n0.xyz+f1*.45*n1.xyz+f2*.55*n2.xyz;
            *bump-=mottle.z*(grad-n*dot(n,grad));
            let mb=min(mottle.z,1.5);
            let unres=(1.-f2*f2)*.04*mb*mb;
            (*s).rough=sqrt(saturate((*s).rough*(*s).rough+unres));
        }
    }
    let wpar=meV4(rec,44u);
    if((wf&ME_W_GRIME)!=0u) {
        let grime=meV4(rec,40u);
        var baseMask=0.;
        if(grime.w>0. && wpar.z>0.) {
            let h=(wp.y-meF(rec,48u))/max(wpar.z,1.e-4);
            let gn=.65*meRockNoise(wp*vec3f(1.8,.9,1.8)*sc).w+.35*meRockNoise(wp*vec3f(6.1,2.7,6.1)*sc).w;
            baseMask=grime.w*(1.-smoothstep(0.,1.,h+.55*gn));
        }
        var streakMask=0.;
        if(wpar.w>0.) {
            let wall=smoothstep(.15,.65,1.-abs(n.y));
            if(wall>0.) {
                let sqP=wp*vec3f(6.5,.38,6.5)*max(meF(rec,50u),1.e-4);
                let s0=mePlasmaNoise(sqP);
                let s1=mePlasmaNoise(sqP*vec3f(2.7,1.6,2.7)+vec3f(0.,1.3*s0,0.));
                streakMask=wpar.w*wall*smoothstep(.46,.78,.62*s0+.38*s1);
            }
        }
        let gm=saturate(baseMask+streakMask*(1.-baseMask));
        if(gm>0.) {
            (*s).base=mix((*s).base,grime.xyz,gm);
            (*s).rough=mix((*s).rough,max((*s).rough,.86),gm*.75);
            (*s).metal*=1.-.85*gm;
        }
    }
    if((wf&ME_W_TOP)!=0u) {
        let top=meV4(rec,36u);
        let upRaw=n+*bump;let upLen2=dot(upRaw,upRaw);
        let upN=select(n,upRaw*inverseSqrt(max(upLen2,1.e-32)),upLen2>1.e-12);
        let tn=.6*meRockNoise(wp*(2.3*sc)+vec3f(13.7,0.,7.1)).w+.4*meRockNoise(wp*(8.9*sc)).w;
        let thr=meF(rec,49u);
        let tm=top.w*smoothstep(thr-.18,thr+.18,upN.y+.42*tn);
        if(tm>0.) {
            (*s).base=mix((*s).base,top.xyz,tm);
            (*s).rough=mix((*s).rough,wpar.y,tm);
            (*s).metal*=1.-tm;
            *bump*=1.-.35*tm;
        }
    }
}
fn meWeatherAo(id:u32,s:ptr<function,Surface>,time:f32,n:Net,key:u32,depth:u32) {
    let rec=meCur.rec;
    if(rec==0u || (meCur.wf&ME_W_AO)==0u) {return;}
    let ao=meV4(rec,28u);let aoRad=meF(rec,44u);
    let rays=select(1u,2u,depth==0u);
    let org=surfOffset(*s,(*s).geometric);
    let b=basis((*s).geometric);
    let rkey=n.seed+key+0x9e3779b9u*n.sample;
    var hits=0.;
    for(var k=0u;k<rays;k++) {
        let rk=hash32(rkey^(0x3c6ef372u+k*0x9e3779b9u));
        let u1=random01(rk);let u2=random01(rk+0x85ebca6bu);
        let d=disk(u2,u1);
        let ad=b*vec3f(d.x,d.y,sqrt(max(0.,1.-u1)));
        let vis=visibility(Ray(org,ad),aoRad,time);
        if(any(vis<vec3f(1.))) {hits+=1.-saturate(luma(vis));}
    }
    let occ=(hits/f32(rays))*ao.w;
    if(occ>0.) {
        (*s).base=mix((*s).base,(*s).base*ao.xyz,occ);
        (*s).rough=mix((*s).rough,max((*s).rough,.92),occ*.75);
        (*s).metal*=1.-.65*occ;
    }
}

// Glass, fuzz, and coat accessors (read from meGather cache).
fn meGlassParams(clearIn:f32,iorIn:f32)->vec2f {
    if(!hasMaps) {return vec2f(clearIn,iorIn);}
    let eb=meCur.bits;var c=clearIn;var ior=iorIn;
    if((eb&(1u<<16u))!=0u) {c=saturate(meApply1(16u,c));}
    if((eb&(1u<<18u))!=0u) {ior=max(1.0001,meApply1(18u,ior));}
    return vec2f(c,ior);
}
fn meTrRough(tr:f32)->f32 {if(hasMaps && (meCur.bits&(1u<<17u))!=0u) {return saturate(meApply1(17u,tr));} return tr;}
fn meSpecWeight(sw:f32)->f32 {if(hasMaps && (meCur.bits&(1u<<4u))!=0u) {return meApply1(4u,sw);} return sw;}
fn meFuzzParams(m:Object)->vec4f {
    var fw=m.fuzz.w;var fc=saturate(m.fuzz.xyz);
    if(hasMaps) {
        let eb=meCur.bits;
        if((eb&(1u<<9u))!=0u) {fw=saturate(meApply1(9u,fw));}
        if(fw>0. && (eb&(1u<<11u))!=0u) {fc=saturate(meApply3(11u,2u,fc));}
    }
    return vec4f(fc,fw);
}
fn meFuzzRough(m:Object)->f32 {if(hasMaps && (meCur.bits&(1u<<10u))!=0u) {return saturate(meApply1(10u,m.surface.x));} return m.surface.x;}
fn meGuideBase(m:Object,s:Surface)->vec3f {
    var ga=s.base;
    let rec=meCur.rec;
    if(rec!=0u && m.finish.w==0. && m.lamp.z>=0. && !(hasFiber && s.strand.y!=0.)) {
        let dtc=meU(rec,59u);
        if((dtc>>24u)==1u) {
            var through=m.lamp.z;
            if(hasMaps && (meCur.bits&(1u<<15u))!=0u) {through=saturate(meApply1(15u,through));}
            let w=through*(1.-s.metal);
            if(w>0.) {ga=mix(ga,meUnpack4(dtc).xyz,w);}
        }
    }
    return ga;
}
fn meCoatParam(id:u32)->vec4f {return meClo.coatParam;}
fn meFilmNm(id:u32)->f32 {return meClo.filmNm;}

// Cloth microcylinder R + TT and folded HG forward BTDF (mirrors cloth_microcyl.h).
fn meLogPdf(x:f32,s:f32)->f32 {let e=exp(-abs(x)/s);let d=1.+e;return e/(s*d*d);}
fn meLogCdf(x:f32,s:f32)->f32 {if(x>=0.) {return 1./(1.+exp(-x/s));} let e=exp(x/s);return e/(1.+e);}
fn meTrimPdf(x:f32,mu:f32,s:f32)->f32 {return meLogPdf(x-mu,s)/max(meLogCdf(1.-mu,s)-meLogCdf(-1.-mu,s),1.e-6);}
fn meTrimSample(u:f32,mu:f32,s:f32)->f32 {
    let p=clamp(mix(meLogCdf(-1.-mu,s),meLogCdf(1.-mu,s),u),1.e-7,1.-1.e-7);
    return clamp(mu+s*log(p/(1.-p)),-.999999,.999999);
}
fn meMicroScales(rRough:f32,ttRough:f32,aniso:f32)->vec4f {
    let k=saturate(abs(aniso));
    let rl=clamp(.5*max(.015,sq(rRough)),.012,2.);
    let tl=clamp(.5*max(.025,sq(ttRough)),.02,2.);
    return vec4f(rl,clamp(mix(rl,1.5,k),.012,4.),tl,clamp(mix(tl,2.5,k),.02,4.));
}
fn meMicroPr(wr:f32,wtt:f32)->f32 {
    if(wr<=1.e-6) {return 0.;}
    if(wtt<=1.e-6) {return 1.;}
    return clamp(wr/(wr+wtt),.1,.9);
}
fn meMicroEval(v:vec3f,l:vec3f,alongU:bool,sc:vec4f,eR:vec3f,eTt:vec3f,pR:f32)->vec4f {
    let sv=clamp(select(v.y,v.x,alongU),-.999999,.999999);
    let wv=select(v.x,v.y,alongU);
    let tv=clamp(wv/sqrt(max(1.e-12,1.-sv*sv)),-1.,1.);
    let sl=clamp(select(l.y,l.x,alongU),-.999999,.999999);
    let wl=select(l.x,l.y,alongU);
    let ctl=sqrt(max(1.e-12,1.-sl*sl));
    let tl=clamp(wl/ctl,-1.,1.);
    let cpl=clamp(l.z/ctl,0.,1.);
    var dR=0.;if(pR>0.) {dR=meTrimPdf(sl,-sv,sc.x)*meTrimPdf(tl,-tv,sc.y)*cpl;}
    var dTt=0.;if(pR<1.) {dTt=meTrimPdf(sl,-sv,sc.z)*meTrimPdf(tl,-tv,sc.w)*cpl;}
    return vec4f(eR*dR+eTt*dTt,pR*dR+(1.-pR)*dTt);
}
fn meMicroSample(v:vec3f,alongU:bool,sc:vec2f,u:vec2f)->vec3f {
    let sv=clamp(select(v.y,v.x,alongU),-.999999,.999999);
    let wv=select(v.x,v.y,alongU);
    let tv=clamp(wv/sqrt(max(1.e-12,1.-sv*sv)),-1.,1.);
    let sl=meTrimSample(u.x,-sv,sc.x);
    let tl=meTrimSample(u.y,-tv,sc.y);
    let ctl=sqrt(max(0.,1.-sl*sl));
    let cpl=sqrt(max(0.,1.-tl*tl));
    let wl=ctl*tl;let nl=max(1.e-6,ctl*cpl);
    return unit(select(vec3f(wl,sl,nl),vec3f(sl,wl,nl),alongU));
}
fn meHgPhase(mu:f32,g:f32)->f32 {
    let d=max(1.e-6,1.+g*g-2.*g*clamp(mu,-1.,1.));
    return ((1.-g*g)*(.25/pi))/(d*sqrt(d));
}
fn meHgHemiPdf(v:vec3f,l:vec3f,g:f32)->f32 {
    let fwd=-unit(v);
    return meHgPhase(dot(l,fwd),g)+meHgPhase(dot(vec3f(l.x,l.y,-l.z),fwd),g);
}
fn meHgHemiSample(v:vec3f,g:f32,u:vec2f)->vec3f {
    let fwd=-unit(v);
    var mu=2.*u.x-1.;
    if(abs(g)>=.001) {mu=(1.+g*g-sq((1.-g*g)/(1.-g+2.*g*u.x)))/(2.*g);}
    mu=clamp(mu,-1.,1.);
    let r=sqrt(saturate(1.-mu*mu));
    let phi=tau*u.y;
    let b=basis(fwd);
    var l=mu*fwd+(cos(phi)*r)*b[0]+(sin(phi)*r)*b[1];
    l.z=-max(1.e-6,abs(l.z));
    return unit(l);
}

// Closure hooks (mirrors src/linux/trace/bsdf.c).
fn meCloReset(m:Object) {
    meClo=MeClo(m.coat,m.film.x,vec3f(0.),vec3f(0.),vec3f(0.),vec3f(1.),
                vec2f(0.),vec2f(0.),vec2f(0.),0.,0u,vec3f(0.),false);
}
fn meFinishInit(m:Object,l:ptr<function,Closure>)->MeFin {
    var sw=max(0.,m.surface.z);var st=saturate(m.spec_tint.xyz);
    var baseIor=m.film.w;var filmNm=m.film.x;var aniso=m.optic.x;
    var cp=m.coat;let coatW=meCur.coat;
    let rec=meCur.rec;let eb=meCur.bits;
    if(hasMaps && eb!=0u) {
        if((eb&(1u<<8u))!=0u) {(*l).diffuseRough=saturate(meApply1(8u,(*l).diffuseRough));}
        if((eb&(1u<<4u))!=0u) {sw=max(0.,meApply1(4u,sw));}
        if((eb&(1u<<5u))!=0u) {st=saturate(meApply3(5u,1u,st));}
        if((eb&(1u<<6u))!=0u) {baseIor=clamp(meApply1(6u,baseIor),1.,3.);}
        if((eb&(1u<<3u))!=0u) {cp=vec4f(saturate(meApply3(3u,0u,cp.xyz)),cp.w);}
        if((eb&(1u<<1u))!=0u) {cp.w=clamp(meApply1(1u,cp.w),1.,3.);}
        if((eb&(1u<<13u))!=0u) {filmNm=clamp(meApply1(13u,filmNm),0.,1.e6);}
        if((eb&(1u<<12u))!=0u) {aniso=clamp(meApply1(12u,aniso),-1.,1.);}
        if((eb&(1u<<15u))!=0u && m.lamp.z>=0.) {(*l).through=saturate(meApply1(15u,(*l).through));}
    }
    let dual=meCur.weftShare>0.;
    if(meCur.weft!=0. && !dual) {aniso=meCur.weft;}
    var fiberCloth=false;
    if(rec!=0u) {
        fiberCloth=(meU(rec,57u)&0x00ff00ffu)!=0u;
        let sh=meU(rec,56u);
        if((sh&0xff000000u)!=0u) {let u=meUnpack4(sh);meClo.fwd=vec2f(min(u.z,.9),u.w);}
        let dtc=meU(rec,59u);
        if((dtc>>24u)==1u) {meClo.kt=meUnpack4(dtc).xyz;meClo.hasKt=true;}
    }
    meClo.coatParam=cp;meClo.filmNm=filmNm;
    return MeFin(sw,st,baseIor,aniso,coatW,cp.w,fiberCloth);
}
fn meSlopes(alpha:f32,aniso:f32)->vec2f {
    if(aniso==0.) {return vec2f(max(.0004,alpha));}
    let a=sqrt(1.-.92*abs(aniso));
    let ax=max(vec2f(.0004),alpha*vec2f(1./a,a));
    return select(ax,ax.yx,aniso<0.);
}
fn meFinishSpec(l:ptr<function,Closure>,s:Surface,mf:MeFin,f0Raw:f32,alpha:f32,rough:f32,coatAdd:f32)->vec4f {
    let rec=meCur.rec;
    let dual=meCur.weftShare>0.;
    let pureWeft=meCur.weft!=0. && !dual;
    let diel=min(1.,f0Raw*mf.sw);
    let wetScale=1.-.94*s.water;
    let dielF0=min(vec3f(1.),diel*mf.st);
    let tailS=min(1.,mf.sw*saturate(25.*f0Raw));
    let d0=diel*wetScale;
    (*l).f0Diel=dielF0*wetScale;
    meClo.tailDiel=select((tailS*(1.-d0))*mf.st/max(vec3f(1.)-(*l).f0Diel,vec3f(1.e-6)),
                          vec3f(tailS),all(mf.st==vec3f(1.)));
    meClo.tail=mix(meClo.tailDiel,vec3f(1.),s.metal);
    (*l).tailDiel=peak(meClo.tailDiel);(*l).tail=peak(meClo.tail);
    (*l).f0=mix(dielF0,s.base,s.metal)*wetScale;
    if(dual) {
        meClo.weftShare=meCur.weftShare;
        meClo.weftF0=(*l).f0;
        if(s.metal>0. && rec!=0u) {
            let wt=meUnpack4(meU(rec,53u)).xyz;
            let even=mix(wt,vec3f(1.),1.-meCur.weftShare);
            let baseW=saturate(s.base/max(even,vec3f(1.e-4)));
            (*l).f0=mix(dielF0,baseW,s.metal)*wetScale;
            meClo.weftF0=mix(dielF0,baseW*wt,s.metal)*wetScale;
        }
    }
    if(!(peak((*l).f0)>0. || (*l).coat>0. || peak(meClo.tail)>0. || mf.fiberCloth)) {return vec4f(0.);}
    (*l).alpha=meSlopes(alpha,mf.aniso);
    var weftA=alpha;
    if(dual) {
        weftA=sq(meCur.weftRough);
        if((*l).coat>0.) {weftA=sqrt(min(1.,sq(weftA)+coatAdd));}
        meClo.weftAlpha=meSlopes(weftA,meCur.weft);
    }
    var albedo=vec3f(0.);
    if(mf.fiberCloth) {
        let ft=meUnpack4(meU(rec,57u));
        let ttW=ft.x;let ttRough=max(.04,ft.y);let rW=ft.z;
        let omv=1.-saturate((*l).view.z);let p5v=sq(sq(omv))*omv;
        let eRd=saturate(rW*((*l).f0Diel+(vec3f(1.)-(*l).f0Diel)*(meClo.tailDiel*p5v)));
        let eR=saturate(rW*((*l).f0+(vec3f(1.)-(*l).f0)*(meClo.tail*p5v)));
        var tint=meUnpack4(meU(rec,58u)).xyz;
        var weftTint=vec3f(1.);
        if(meU(rec,52u)!=0u) {weftTint=meUnpack4(meU(rec,53u)).xyz;}
        if(pureWeft) {tint*=weftTint;}
        let ttBase=(vec3f(1.)-eRd)*((1.-s.metal)*ttW*s.ao);
        let sc=meMicroScales(rough,max(ttRough,rough),mf.aniso);
        let eTt=ttBase*tint;
        meClo.clothMode=select(1u,2u,mf.aniso<0.);
        (*l).f0Diel=eR;(*l).boost=eTt;
        meClo.weftAlpha=sc.xy;
        meClo.tailDiel=vec3f(sc.z,sc.w,meMicroPr(peak(eR),peak(eTt)));
        albedo=eR+eTt;
        if(dual) {
            let wr=sqrt(weftA);
            let wsc=meMicroScales(wr,max(ttRough,wr),meCur.weft);
            let weTt=ttBase*(tint*weftTint);
            meClo.weftBoost=weTt;
            meClo.weftF0=vec3f(wsc.x,wsc.y,meMicroPr(peak(eR),peak(weTt)));
            meClo.weftTtScale=wsc.zw;
            albedo=mix(albedo,eR+weTt,meClo.weftShare);
        }
        (*l).remaining=saturate((vec3f(1.)-eRd)*(1.-ttW));
    } else {
        let e=energy((*l).view,rough,mf.aniso);
        (*l).boost=1.+(*l).f0*((1.-e.x)/max(.0001,e.x));
        albedo=(*l).boost*((*l).f0*e.x+(vec3f(1.)-(*l).f0)*(meClo.tail*e.y));
        let db=1.+(*l).f0Diel*((1.-e.x)/max(.0001,e.x));
        var da=db*((*l).f0Diel*e.x+(vec3f(1.)-(*l).f0Diel)*(meClo.tailDiel*e.y));
        if(dual) {
            let ef=energy((*l).view,sqrt(weftA),meCur.weft);
            meClo.weftBoost=1.+meClo.weftF0*((1.-ef.x)/max(.0001,ef.x));
            let af=meClo.weftBoost*(meClo.weftF0*ef.x+(vec3f(1.)-meClo.weftF0)*(meClo.tail*ef.y));
            let dbf=1.+(*l).f0Diel*((1.-ef.x)/max(.0001,ef.x));
            let daf=dbf*((*l).f0Diel*ef.x+(vec3f(1.)-(*l).f0Diel)*(meClo.tailDiel*ef.y));
            albedo=mix(albedo,af,meClo.weftShare);
            da=mix(da,daf,meClo.weftShare);
        }
        (*l).remaining=saturate(1.-da);
        if(s.metal>0. && s.metal<1.) {
            (*l).remaining=min((*l).remaining,saturate((1.-albedo)/(1.-s.metal)));
        }
    }
    return vec4f(albedo,1.);
}
fn meTransScale(scale:f32) {if(meClo.hasKt) {meClo.kt*=scale;}}
fn meTransScale3(scale:vec3f) {if(meClo.hasKt) {meClo.kt*=scale;}}
fn meHasKt()->bool {return meClo.hasKt;}
fn meKt()->vec3f {return meClo.kt;}
fn meSetKt(kt:vec3f) {meClo.kt=kt;}
fn meDiffWeight(kd:vec3f,through:f32)->vec3f {if(meClo.hasKt && through>0.) {return mix(kd,meClo.kt,through);} return kd;}
fn meTransKd(kd:vec3f,rem:vec3f)->vec3f {if(meClo.hasKt) {return meClo.kt*rem;} return (kd*rem)*pow(saturate(kd/max(peak(kd),1.e-4)),vec3f(.42));}
fn meTransPdf(v:vec3f,d:vec3f,through:f32)->f32 {
    if(meClo.fwd.y>0.) {return through*mix(-d.z/pi,meHgHemiPdf(v,d,meClo.fwd.x),meClo.fwd.y);}
    return through*(-d.z/pi);
}
fn meEvalGloss(l:Closure,d:vec3f,h:vec3f)->MeGloss {
    let v=l.view;
    if(meClo.clothMode!=0u) {
        let g0=meMicroEval(v,d,meClo.clothMode==2u,vec4f(meClo.weftAlpha,meClo.tailDiel.xy),
                           l.f0Diel,l.boost,meClo.tailDiel.z);
        var gloss=g0.xyz;var pdf=g0.w;
        if(meClo.weftShare>0.) {
            let gw=meMicroEval(v,d,true,vec4f(meClo.weftF0.xy,meClo.weftTtScale),
                               l.f0Diel,meClo.weftBoost,meClo.weftF0.z);
            gloss=mix(gloss,gw.xyz,meClo.weftShare);
            pdf=mix(pdf,gw.w,meClo.weftShare);
        }
        return MeGloss(gloss,l.remaining,pdf);
    }
    let cosI=1.-saturate(dot(v,h));let p5=sq(sq(cosI))*cosI;
    let f=l.f0+(vec3f(1.)-l.f0)*(meClo.tail*p5);
    let fd=l.f0Diel+(vec3f(1.)-l.f0Diel)*(meClo.tailDiel*p5);
    var pdf=density(v,h,l.alpha);
    var gloss=pdf*f*smith(d,l.alpha)*l.boost;
    if(meClo.weftShare>0.) {
        let dw=density(v,h,meClo.weftAlpha);
        let fw=meClo.weftF0+(vec3f(1.)-meClo.weftF0)*(meClo.tail*p5);
        gloss=mix(gloss,dw*fw*smith(d,meClo.weftAlpha)*meClo.weftBoost,meClo.weftShare);
        pdf=mix(pdf,dw,meClo.weftShare);
    }
    return MeGloss(gloss,min(1.-fd,l.remaining),pdf);
}
fn meScatterGloss(l:Closure,a:f32,b:f32,z:f32,xy:vec2f,axes:mat3x3f)->vec3f {
    if(meClo.clothMode!=0u) {
        var u=clamp((z-l.pc)/max(l.ps,1.e-7),0.,.9999999);
        var useWeft=false;
        if(meClo.weftShare>0.) {
            let ws=1.-meClo.weftShare;
            if(u>=ws) {useWeft=true;u=(u-ws)/max(meClo.weftShare,1.e-7);}
            else {u/=max(ws,1.e-7);}
        }
        let rSc=select(meClo.weftAlpha,meClo.weftF0.xy,useWeft);
        let tSc=select(meClo.tailDiel.xy,meClo.weftTtScale,useWeft);
        let pr=select(meClo.tailDiel.z,meClo.weftF0.z,useWeft);
        return axes*meMicroSample(l.view,useWeft || meClo.clothMode==2u,select(tSc,rSc,u<pr),vec2f(a,b));
    }
    let ax=select(l.alpha,meClo.weftAlpha,meClo.weftShare>0. && z>=l.pc+l.ps*(1.-meClo.weftShare));
    return axes*reflect(-l.view,normalSample(l.view,ax,xy));
}
fn meScatterTrans(l:Closure,a:f32,b:f32,z:f32,pf:f32,xy:vec2f,axes:mat3x3f)->vec3f {
    if(meClo.fwd.y>0.) {
        let span=l.through*max(0.,1.-pf-l.ps-l.pc);
        if(z-((1.-pf)-span)<meClo.fwd.y*span) {
            return axes*meHgHemiSample(l.view,meClo.fwd.x,vec2f(a,b));
        }
    }
    return axes*vec3f(xy,-sqrt(1.-b));
}
// Angle-dependent sheer-weave porosity T_delta (mirrors cloth_microcyl.h / pt_sheer_hit_tau).
fn meSheer(id:u32)->u32 {
    if(hasSpheres && isSphereHit(id)) {return 0u;}
    let rec=meRecOf(id);
    if(rec==0u) {return 0u;}
    return meU(rec,56u)&0xffffu;
}
fn meSheerHit(h:Hit,sheer:u32,dir:vec3f,time:f32)->vec4f {
    let fh=face(h,time);
    let f=faceAxes(fh,select(-fh.normal,fh.normal,dot(fh.normal,dir)<0.));
    let cw=f32(sheer&255u)*(1./255.);let cf=f32((sheer>>8u)&255u)*(1./255.);
    let dt=dot(dir,f[0]);let db=dot(dir,f[1]);let dn=dot(dir,f[2]);
    let tw=select(1.,max(0.,1.-cw/sqrt(max(1.e-12,dn*dn+db*db))),cw>0.);
    let tf=select(1.,max(0.,1.-cf/sqrt(max(1.e-12,dn*dn+dt*dt))),cf>0.);
    let lp=fh.p+h.uv.x*(position(fh.b,fh.delta,time)-fh.p)+h.uv.y*(position(fh.c,fh.delta,time)-fh.p);
    let sg=select(-fh.g,fh.g,dot(fh.g,dir)<0.);
    return vec4f(offset(fh.pose0.origin+fh.pose0.axis*lp,-sg),tw*tf);
}
fn meSheerSkip(h:Hit,dir:vec3f,time:f32,seed:u32)->vec4f {
    let sh=meSheer(h.id);if(sh==0u) {return vec4f(0.);}
    let st=meSheerHit(h,sh,dir,time);
    return select(vec4f(0.),vec4f(st.xyz,1.),st.w>0. && random01(seed)<st.w);
}
