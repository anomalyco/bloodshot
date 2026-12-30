// Immutable packet and static resources. A batch owns a strip of pixels
// through a contiguous prefix of samples, not a random set of ray indices.
struct Batch {
    eye:vec4f, aim:vec4f, sky:vec4f, quality:vec4f, limits:vec4f,
    tuning:vec4f, dome:vec4f, air:vec4f, dust:vec4f, env:vec4f,
    reuse:vec4f, closeEye:vec4f, closeAim:vec4f, shutter:vec4f,
    lattice:vec4f, probes:vec4f, history:vec4f, bank:vec4f, box:vec4f, extent:vec4f,
    size:vec2u, top:u32, lights:u32,
    origin:u32, rows:u32, first:u32, end:u32,
    skyOffset:u32, lightTree:u32, skySize:vec2u,
    mode:u32, envP:f32, backdrop:u32, diBase:u32,
    diOrigin:u32, diRows:u32, diFields:u32, cells:u32, iteration:u32, panes:u32,
    stellar:u32, draws:u32, orbit:u32, count:u32,
    coal:u32, clusters:u32, domain:vec4f, mapPitch:f32, pilots:u32,
    mists:u32, contactRange:f32, contactLoss:f32,
    fogSunInscatter:f32, fogAnisotropy:f32, extBase:u32,
    fog0:vec4f, fog1:vec4f,
}
struct Object {
    x:vec4f, y:vec4f, z:vec4f, offset:vec4f, base:vec4f,
    emit:vec4f, medium:vec4f, finish:vec4f, optic:vec4f, detail:vec4f,
    maps:vec4f, pbr:vec4f, coat:vec4f, film:vec4f,
    closeX:vec4f, closeY:vec4f, closeZ:vec4f, closeOffset:vec4f,
    cone:vec4f, lamp:vec4f, media:vec4f, scatter:vec4f,
    fuzz:vec4f, surface:vec4f, aux_maps:vec4f, spec_tint:vec4f,
    nx:vec4f, ny:vec4f, nz:vec4f,
    mesh:u32, mask:u32, span:u32, light:u32,
}
struct Node { low:vec3f, list:u32, high:vec3f, escape:u32, }
struct Vertex { a:vec4f, b:vec4f, }
struct Tables { net:array<u32,65536>, energy:array<vec2f>, }
struct Pixel {
    total:vec4f, normalZ:vec4f, tintRough:vec4f,
    id:u32, samples:u32, second:f32, third:f32,
    worst:vec4f, next:vec4f,
}
@group(0) @binding(0) var<uniform> cam:Batch;
@group(0) @binding(1) var<storage,read> objects:array<Object>;
@group(0) @binding(6) var<storage,read> tables:Tables;
@group(0) @binding(7) var<storage,read_write> pixels:array<Pixel>;
@group(0) @binding(8) var<storage,read_write> aux:array<vec4f>;

const none=0xffffffffu;
const pi=3.141592653589793;
const tau=6.283185307179586;
const far=1.e30;
// Mirrors BS_SPAN_* in src/gpu/pathtrace_draw_abi.h (checked by tools/layouts/constants.blood).
const BS_SPAN_GROOM: u32 = 0x20000000u;
const BS_SPAN_PAINT: u32 = 0x40000000u;
const BS_SPAN_MOVING: u32 = 0x80000000u;
const BS_SPAN_COUNT_MASK: u32 = 0x1fffffffu;
struct Net { seed:u32, sample:u32, }
struct Ray { o:vec3f, d:vec3f, }
struct Lens { eye:vec3f, axes:mat3x3f, slope:f32, focus:f32, aperture:f32, }
fn sq(x:f32)->f32 {return x*x;}
fn peak(x:vec3f)->f32 {return max(x.x,max(x.y,x.z));}
fn unit(v:vec3f)->vec3f {return v*inverseSqrt(max(1.e-32,dot(v,v)));}
fn luma(v:vec3f)->f32 {return dot(v,vec3f(.2126,.7152,.0722));}
var<private> lgAcc:array<vec3f,8>;
fn lightGroup(m:Object)->u32 {
    if(!hasGroups) {return 0u;}
    return select(0u,(u32(m.offset.w)>>10u)&7u,m.finish.w>=0. || m.finish.w==-3.);
}
fn lgAdd(g:u32,v:vec3f) {if(hasGroups) {lgAcc[g&7u]+=v;}}
fn hash32(v:u32)->u32 {
    var x=(v^(v>>16u))*0x7feb352du;
    x=(x^(x>>15u))*0x846ca68bu;
    return x^(x>>16u);
}
fn number(v:u32)->f32 {return (f32(v>>9u)+.5)/8388608.;}
fn draw(n:Net,dim:u32)->f32 {
    // Match sampling.h, including the primary pane block at dimension 512.
    var axis=dim;
    if (dim>=96u) {axis=select(128u,dim-416u,dim>=512u);}
    if ((cam.mode&4u)!=0u || axis>=128u) {return number(hash32(n.seed+dim+0x9e3779b9u*n.sample));}
    let k=hash32(n.seed+dim);
    var v=(tables.net[64u*n.sample+axis/2u]>>(16u*(axis&1u)))&65535u;
    v^=v*0x3d20adeau;
    v=(v+k)*((k>>16u)|1u);
    v^=v*0x05526c56u;
    v^=v*0x53a22864u;
    return number(reverseBits(v));
}
fn disk(a:f32,b:f32)->vec2f {return vec2f(cos(tau*a),sin(tau*a))*sqrt(b);}
fn basis(z:vec3f)->mat3x3f {
    let x=unit(select(vec3f(0,z.z,-z.y),vec3f(z.z,0,-z.x),abs(z.y)<.99));
    return mat3x3f(x,cross(z,x),z);
}
fn offset(p:vec3f,n:vec3f)->vec3f {
    let delta=vec3i(256.*n);
    let bumped=bitcast<vec3f>(bitcast<vec3i>(p)+select(delta,-delta,p<vec3f(0)));
    return select(bumped,p+n/65536.,abs(p)<vec3f(.03125));
}
fn offsetErr(p:vec3f,n:vec3f,err:f32)->vec3f {
    let q=offset(p,n);
    if(dot(q-p,n)>=err) {return q;}
    return offset(p+n*err,n);
}
fn right(f:vec3f,roll:f32)->vec3f {
    let axis=vec3f(-f.z,0,f.x);
    let r=select(vec3f(1,0,0),unit(axis),dot(axis,axis)>1.e-12);
    return cos(radians(roll))*r-sin(radians(roll))*cross(r,f);
}
fn lens(time:f32)->Lens {
    let t=select(0.,time,cam.closeEye.w!=0.);
    let p=cam.eye+(cam.closeEye-cam.eye)*t;
    let q=cam.aim+(cam.closeAim-cam.aim)*t;
    let f=unit(q.xyz-p.xyz);
    let spin=cam.bank.y-cam.bank.x;
    // Break exact +/-0.5-turn ties away from zero like C roundf() without the
    // 0.49999997 + 0.5 == 1.0 float32 rounding jump at +/-179.999985 deg.
    let a=abs(spin);
    let n=floor(a/360.);
    let wrap=sign(spin)*(n+step(180.,a-360.*n));
    var r=right(f,cam.bank.x+t*(spin-360.*wrap));
    if(t>0.) {
        let a=unit(cam.aim.xyz-cam.eye.xyz);
        if(max(abs(a.y),abs(f.y))>.997) {
            let b=unit(cam.closeAim.xyz-cam.closeEye.xyz);
            let h=mix(right(a,cam.bank.x),right(b,cam.bank.y),t);
            if(dot(h,h)>1.e-9) {r=unit(h-f*dot(h,f));}
        }
    }
    return Lens(p.xyz,mat3x3f(r,cross(r,f),f),p.w,q.w,mix(cam.sky.w,cam.shutter.x,t));
}
fn pinhole(l:Lens,p:vec2u)->Ray {
    let uv=((vec2f(p)+.5)*2.-vec2f(cam.size))*vec2f(1,-1)*l.slope/f32(cam.size.y);
    return Ray(l.eye,unit(l.axes*vec3f(uv,1)));
}
fn primary(l:Lens,pixel:vec2u,n:Net)->Ray {
    var jitter=vec2f(draw(n,0u),draw(n,1u));
    if(hasStar && cam.orbit!=none) {jitter=pixelFilter(jitter);}
    let pos=vec2f(pixel)+jitter;
    let uv=(pos*2.-vec2f(cam.size))*vec2f(1,-1)*l.slope/f32(cam.size.y);
    let d=l.axes*vec3f(uv,1);
    if(l.aperture<=0.) {return Ray(l.eye,unit(d));}
    let a=draw(n,2u);let b=draw(n,3u);
    let blades=cam.bank.z;
    var q=disk(a,b);
    if(blades>=3.) {
        let k=a*blades;
        let r=floor(k)/blades+cam.bank.w/360.;
        q=mix(disk(r,1.),disk(r+1./blades,1.),fract(k))*sqrt(b);
    }
    let delta=(l.axes[0]*q.x+l.axes[1]*q.y)*l.aperture;
    return Ray(l.eye+delta,unit(d*l.focus-delta));
}
