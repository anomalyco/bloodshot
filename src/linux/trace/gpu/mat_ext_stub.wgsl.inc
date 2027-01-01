// Zero-overhead stub compiled when MatExtOn (1ull << 34) is clear.
const hasMatExt=false;
struct MeFin { sw:f32, st:vec3f, baseIor:f32, aniso:f32, coatW:f32, coatIor:f32, fiberCloth:bool, }
struct MeGloss { gloss:vec3f, diffScale:vec3f, pdf:f32, }
fn meSurfReset(id:u32,m:Object) {}
fn meHasWeather()->bool {return false;}
fn meHasBit(bit:u32)->bool {return false;}
fn meHasUv()->bool {return false;}
fn meWetMeshUv()->bool {return false;}
fn meHasMottleBump()->bool {return false;}
fn meSphereSurf(s:ptr<function,Surface>,uv:UV,lp:vec3f,ln:vec3f,pitch:f32,scale:f32,eff:ptr<function,vec4f>,effAo:ptr<function,f32>) {}
fn meSurfPre(surf:Face,q:vec2f,lp:vec3f,uv:UV,width:f32,scale:f32,coat:f32,h:f32,time:f32)->vec2f {return vec2f(coat,h);}
fn meSurfPostPom(s:ptr<function,Surface>,uv:UV,coatUv:UV,eff:ptr<function,vec4f>,effAo:ptr<function,f32>) {}
fn meSurfSss(s:ptr<function,Surface>) {}
fn meWeftMul(k:f32) {}
fn meWeftAdd(d:f32) {}
fn meWeftWiden(v:f32,isAa:bool) {}
fn meApplyWeather(wp:vec3f,n:vec3f,pitch:f32,s:ptr<function,Surface>,bump:ptr<function,vec3f>) {}
fn meWeatherAo(id:u32,s:ptr<function,Surface>,time:f32,n:Net,key:u32,depth:u32) {}
fn meHasSssMask(id:u32)->bool {return false;}
fn meSkinSssOk(id:u32,f:Face,q:vec2f,uv:UV,width:f32,scale:f32,time:f32)->bool {return true;}
fn meGlassParams(clear:f32,ior:f32)->vec2f {return vec2f(clear,ior);}
fn meTrRough(tr:f32)->f32 {return tr;}
fn meSpecWeight(sw:f32)->f32 {return sw;}
fn meFuzzParams(m:Object)->vec4f {return vec4f(saturate(m.fuzz.xyz),m.fuzz.w);}
fn meFuzzRough(m:Object)->f32 {return m.surface.x;}
fn meGuideBase(m:Object,s:Surface)->vec3f {return s.base;}
fn meCoatParam(id:u32)->vec4f {return objects[id].coat;}
fn meFilmNm(id:u32)->f32 {return objects[id].film.x;}
fn meCloReset(m:Object) {}
fn meFinishInit(m:Object,l:ptr<function,Closure>)->MeFin {return MeFin(max(0.,m.surface.z),saturate(m.spec_tint.xyz),m.film.w,m.optic.x,m.finish.x,m.coat.w,false);}
fn meFinishSpec(l:ptr<function,Closure>,s:Surface,mf:MeFin,f0:f32,alpha:f32,rough:f32,coatAdd:f32)->vec4f {return vec4f(0.);}
fn meTransScale(scale:f32) {}
fn meTransScale3(scale:vec3f) {}
fn meHasKt()->bool {return false;}
fn meKt()->vec3f {return vec3f(0.);}
fn meSetKt(kt:vec3f) {}
fn meDiffWeight(kd:vec3f,through:f32)->vec3f {return kd;}
fn meTransKd(kd:vec3f,rem:vec3f)->vec3f {return kd*rem;}
fn meTransPdf(v:vec3f,d:vec3f,through:f32)->f32 {return through*(-d.z/pi);}
fn meEvalGloss(l:Closure,d:vec3f,h:vec3f)->MeGloss {return MeGloss();}
fn meScatterGloss(l:Closure,a:f32,b:f32,z:f32,xy:vec2f,axes:mat3x3f)->vec3f {return vec3f(0.);}
fn meScatterTrans(l:Closure,a:f32,b:f32,z:f32,pf:f32,xy:vec2f,axes:mat3x3f)->vec3f {return axes*vec3f(xy,-sqrt(1.-b));}
fn meSheer(id:u32)->u32 {return 0u;}
fn meSheerHit(h:Hit,sheer:u32,dir:vec3f,time:f32)->vec4f {return vec4f(0.);}
fn meSheerSkip(h:Hit,dir:vec3f,time:f32,seed:u32)->vec4f {return vec4f(0.);}
