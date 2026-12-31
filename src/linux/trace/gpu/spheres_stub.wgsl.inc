const hasSpheres=false;
fn isSphereHit(id:u32)->bool {return false;}
fn sphereCloudCount()->u32 {return 0u;}
fn spheresHit(r:Ray,inv:vec3f,time:f32,mask:u32,start:f32,h:Hit)->Hit {return h;}
fn sphereOutNormal(prim:u32,time:f32,fallback:vec3f,pos:ptr<function,vec3f>)->vec3f {return fallback;}
fn sphereTint(prim:u32)->vec3f {return vec3f(1.);}
fn sphereSurface(h:Hit,r:Ray,time:f32,width:f32,frame:mat3x3f,raster:bool)->Surface {return Surface();}
fn sphereSkinHit(h:Hit,start:vec3f,axis:vec3f,time:f32,width:f32,side:f32,metalU:f32)->SkinPoint {return SkinPoint();}
fn sphereRwExit(h:Hit,pExit:vec3f,dir:vec3f,time:f32)->SkinPoint {return SkinPoint();}
