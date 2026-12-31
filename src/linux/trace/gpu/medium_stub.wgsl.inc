const hasMedium=false;const hasMedAnalytic=false;const hasMedTlas=false;const hasMedLit=false;
struct MedState {
    r:Ray, mask:u32, weight:vec3f, sum:vec3f,
    width:f32, spread:f32, minAlpha:f32, lastGloss:vec3f,
    pdf:f32, lastDist:f32, fireShare:vec3f, lastLtPos:vec3f, lastLtN:vec3f,
    receiver:bool, caustic:bool, fogPath:bool,
    scatters:u32, limit:u32, fogOp:f32,
    eyeVol:vec3f, eyeTrans:vec3f, gone:f32, hazy:bool,
}
fn medAnalytic()->bool {return false;}
fn medTlasNulls()->bool {return false;}
fn medHasNulls()->bool {return false;}
fn medOfObj(id:u32)->u32 {return 0u;}
fn medIsNull(id:u32)->bool {return false;}
fn medInitNull(origin:vec3f,mask:u32,time:f32,ignore:u32)->MediumStack {return MediumStack();}
fn medResolveNullHit(r:Ray,mask:u32,time:f32,h:Hit)->Hit {return h;}
fn medNullShadowSolid(p:vec3f,d:vec3f,start:f32,end:f32,time:f32,ignore:u32,h:Hit)->Hit {return h;}
fn medNullFront(h:Hit,dir:vec3f,time:f32)->bool {return true;}
fn medCrossNull(h:Hit,r:Ray,mask:u32,time:f32,media:ptr<function,MediumStack>,inside:ptr<function,u32>)->Ray {return r;}
fn medCrossNullShadow(hitId:u32,enter:bool,p:vec3f,d:vec3f,tPrev:f32,tNext:f32,time:f32,ignore:u32,media:ptr<function,MediumStack>) {}
fn medAnalyticNullTau(p:vec3f,d:vec3f,t0:f32,t1:f32,time:f32,step:u32,seed:u32)->vec3f {return vec3f(1.);}
fn medShadowSegTau(id:u32,p:vec3f,d:vec3f,t0:f32,t1:f32,time:f32,step:u32,seed:u32)->vec3f {return vec3f(1.);}
fn medLastStretch(media:ptr<function,MediumStack>,p:vec3f,d:vec3f,t0:f32,t1:f32,time:f32,step:u32,seed:u32)->vec3f {return vec3f(1.);}
fn medEvalHetero(inst:u32,mid:u32,t0:f32,segLen:f32,time:f32,n:Net,key:u32,walkKey:u32,rkey:u32,fg:f32,firstSurf:bool,terminal:bool,primarySeg:bool,mp:ptr<function,MedState>)->u32 {return 0u;}
fn medWalkAnalytic(segEnd:f32,time:f32,n:Net,key:u32,fg:f32,firstSurf:bool,terminal:bool,mp:ptr<function,MedState>)->u32 {return 0u;}
fn medSkinFrost(id:u32,pos:vec3f,geo:vec3f,time:f32)->f32 {return 1.;}
