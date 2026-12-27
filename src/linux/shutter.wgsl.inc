// Sampling the sRGB UI target decodes to linear, so the weighted sum stays linear.
struct Params {
  weight:f32, flags:u32, stride:u32, seed:u32,
  a:vec4f, b:vec4f, c:vec4f, d:vec4f,
  translate:vec4f, pose:vec4f, effect:vec4f, basis:vec4f,
  rotation:vec4f, focus:vec4f, optics:vec4f, glass:vec4f,
  stock:vec4f, paper:vec4f, roi:vec4u, clear:vec4f,
}
@group(0) @binding(0) var src:texture_2d<f32>;
@group(0) @binding(1) var<storage,read_write> sum:array<vec4f>;
@group(0) @binding(2) var<storage,read_write> dst:array<u32>;
@group(0) @binding(3) var<uniform> p:Params;

@group(0) @binding(4) var<storage,read_write> canvas:array<vec4f>;

@group(0) @binding(5) var<storage,read> plate:array<vec4f>;

@group(0) @binding(6) var<storage,read_write> matte:array<u32>;
@group(0) @binding(7) var<storage,read_write> isolated:array<vec4f>;

@group(0) @binding(8) var<storage,read> filtered:array<vec4f>;

fn pixel(q:vec2i)->vec4f {
    let size=textureDimensions(src);
    if(any(q<vec2i(0)) || any(q>=vec2i(size))) { return vec4f(0); }
    if((p.flags&1024u)!=0u) { return isolated[u32(q.y)*size.x+u32(q.x)]; }
    if((p.flags&2048u)!=0u) { return filtered[u32(q.y)*size.x+u32(q.x)]; }
    return textureLoad(src,q,0);
}

fn save_mask(xy:vec2u, ink:vec4f) {
    let at=xy-p.roi.xy;
    if(all(at<p.roi.zw)){
        let s=saturate(ink)*p.pose.w;
        let y=min(s.a,dot(s.rgb,vec3f(.2126,.7152,.0722)));
        matte[at.y*p.roi.z+at.x]=pack2x16float(vec2f(s.a,y));
    }
}
fn coverage(xy:vec2u)->f32 {
    if(p.basis.w==0.){return 1.;}
    let mode=u32(p.basis.w);
    let at=xy-p.roi.xy;
    var k=0.;
    if(all(at<p.roi.zw)) {k=unpack2x16float(matte[at.y*p.roi.z+at.x])[mode&1u];}
    return select(k,1.-k,(mode&2u)!=0u);
}
// Read only after the preceding dispatch has finished writing the composition.
fn at(q:vec2i,size:vec2u)->vec3f {
    if(any(q<vec2i(0)) || any(q>=vec2i(size))) {return vec3f(.003);}
    return canvas[u32(q.y)*size.x+u32(q.x)].rgb;
}
fn sample_canvas(pos:vec2f,size:vec2u)->vec3f {
    let q=vec2i(floor(pos));
    let f=fract(pos);
    let top=mix(at(q,size),at(q+vec2i(1,0),size),f.x);
    let bottom=mix(at(q+vec2i(0,1),size),at(q+vec2i(1,1),size),f.x);
    return mix(top,bottom,f.y);
}
fn lens(pos:vec2f,size:vec2u)->vec4f {
    let angles=radians(p.rotation.xyz);
    let c=cos(angles);
    let s=sin(angles);
    let u=vec3f(c.z*c.y,s.z*c.y,-s.y);
    let v=vec3f(c.z*s.y*s.x-s.z*c.x,s.z*s.y*s.x+c.z*c.x,c.y*s.x);
    let n=cross(u,v);
    let dim=vec2f(size);
    let focal=max(.2,p.optics.x);
    let d=vec3f((pos-p.focus.zw*dim)/dim.y,focal);
    let hit=d*(focal*n.z/max(dot(d,n),.00001))-vec3f(0,0,focal);
    let uv=vec2f(dot(hit,u),dot(hit,v));
    let center=p.focus.xy*dim+uv*dim.y/max(.05,p.rotation.w)-.5;
    let radius=clamp((abs(hit.z)-p.optics.z)*p.optics.w,0.,1.)*min(96.,p.optics.y);
    var rgb=sample_canvas(center,size);
    if(radius>.5) {
        var delta=vec2f(1.,0.);
        rgb=vec3f(0);
        for(var j=0;j<32;j++){
            let r=radius*sqrt((f32(j)+.5)/32.);
            rgb+=sample_canvas(center+delta*r,size);
            delta=vec2f(-.7373689*delta.x-.6754903*delta.y,.6754903*delta.x-.7373689*delta.y);
        }
        rgb/=32.;
    }
    let streak=(dot(uv,vec2f(.62,.78))+.18)/.34;
    let off=pos/dim-.5;
    return vec4f((rgb+p.glass.y*exp(-streak*streak))*(1.-2.*p.glass.x*dot(off,off)),1.);
}
// Scene-referred effects have already run. Preserve the two independent
// shutter integrals, composite display-linear ink, then transfer exactly once.
fn lattice(uv:vec2f,k:u32)->f32 {
    let i=vec2u(floor(uv)+8192.);
    let d=smoothstep(vec2f(0),vec2f(1),fract(uv));
    return mix(mix(rnd(i,k),rnd(i+vec2u(1,0),k),d.x),mix(rnd(i+vec2u(0,1),k),rnd(i+1u,k),d.x),d.y);
}
fn tooth(uv:vec2f,key:u32)->f32 {
    var n=vec3f(0);
    for (var i=0u;i<3u;i++) {
        let k=scramble(key*3u+i+1u);
        n[i]=(lattice(uv,k)+.5*lattice(2.*uv+7.31,k^0x68e31da4u))/1.5;
    }
    return .5+.7*(dot(n,vec3f(.2126,.7152,.0722))-.5);
}
fn qnoise_g(uv:vec2f,k:u32)->f32 {
    let fl=floor(uv);
    let f=uv-fl;
    let d=f*f*f*(f*(f*6.-15.)+10.);
    let i=vec2u(vec2i(fl)+1048576);
    let hy0=scramble(i.y+k);
    let hy1=scramble(i.y+1u+k);
    let a=mix(f32(scramble(i.x+hy0)>>8u),f32(scramble(i.x+1u+hy0)>>8u),d.x);
    let b=mix(f32(scramble(i.x+hy1)>>8u),f32(scramble(i.x+1u+hy1)>>8u),d.x);
    let v=1.-2.*d*(1.-d);
    return (mix(a,b,d.y)*(1./16777216.)-.5)*inverseSqrt(v.x*v.y);
}
fn cloud_g(uv:vec2f,k:u32)->f32 {
    let sh=vec2f(rnd(vec2u(17u,53u),k),rnd(vec2u(97u,131u),k))*256.;
    let q1=vec2f(.9238795*uv.x+.3826834*uv.y,-.3826834*uv.x+.9238795*uv.y)+sh;
    let q2=vec2f(.7986355*uv.x-.601815*uv.y,.601815*uv.x+.7986355*uv.y)*.52+sh.yx+vec2f(31.7,19.3);
    return (qnoise_g(q1,k)+.55*qnoise_g(q2,k^0x9e3779b9u))*1.3077;
}
fn grain_rgb_g(q:vec2u,w:f32,sz:f32,ch:f32)->vec3f {
    let gs=max(max(sz,1.)*(w/1920.),.75);
    let s=scramble(p.seed^0x243f6a88u);
    let uv=(vec2f(q)+.5)/gs;
    let luma=cloud_g(uv,s);
    if(ch<=0.){return vec3f(luma);}
    let rgb=vec3f(cloud_g(uv+vec2f(17.3,5.1),s^0x85ebca6bu),
                  cloud_g(uv+vec2f(3.7,29.9),s^0xc2b2ae35u),
                  cloud_g(uv+vec2f(41.1,13.7),s^0x27d4eb2fu));
    let nrm=inverseSqrt(max(1.-2.*ch*(1.-ch),.25));
    let wt=mix(vec3f(1.),vec3f(1.06,.92,1.12),ch);
    return mix(vec3f(luma),rgb,ch)*(nrm*wt);
}
fn finish_plate(q:vec2u,ink:vec4f,negative:vec3f,i:u32)->u32 {
    var c=srgb(saturate(ink.rgb+negative*(1.-ink.a)));
    if(p.d.z>.001){
        let uv=(vec2f(q)+.5)*459./f32(textureDimensions(src).y);
        c*=1.-.24*p.d.z*(1.-saturate(4.*tooth(uv,4u)-1.1));
        c+=.025*p.d.z*saturate(2.6-4.*tooth(uv,9u))*(1.-c);
    }
    if(p.b.z>0.){
        let l=dot(c,vec3f(.2126,.7152,.0722));
        if(p.stock.y>0. || p.stock.z>0.){
            let sin_w=smoothstep(0.,.14,l);
            let hi_w=1.-smoothstep(.45,1.,l);
            let l2=l*l;
            let dw=sin_w*(.2+.8*hi_w)*(1.-l2*l2)*(1.-ink.a);
            c+=grain_rgb_g(q,f32(textureDimensions(src).x),clamp(p.stock.y,0.,12.),clamp(p.stock.z,0.,1.))*(p.b.z*dw);
        }else{
            let w=(1.-l*l)*(.4+.6*smoothstep(0.,.2,l));
            let dye=sqrt(saturate(4.*l*(1.-l)))*smoothstep(.015,.19,l);
            c+=p.b.z*grain(q)*mix(w,dye,p.stock.x)*(1.-ink.a*p.stock.x);
        }
    }
    if((p.flags&16384u)!=0u){sum[i]=vec4f(c,1.);}
    let delta=rnd(q,0x51ed270bu)-rnd(q,0xb5297a4du);
    c+=delta*saturate(min(c,1.-c)*255.)/255.;
    return pack4x8unorm(vec4f(c.bgr,1));
}
fn resolve(id:vec3u, warp:bool){
    let size=textureDimensions(src);
    if(any(id.xy>=size)){return;}
    let i=id.y*size.x+id.x;
    var color=textureLoad(src,id.xy,0);
    if(warp){
        let scene=lens(vec2f(id.xy)+.5,size);
        if(p.glass.z>0.){color=color+scene*(1.-color.a);}else{color=scene;}
    }else{
        if ((p.flags&4096u)!=0u){
            let k=p.pose.w*coverage(id.xy);
            color=canvas[i];
            if(k>0.){
                color=mix(color,filtered[i],k);
                if(p.clear.a>0.){color=vec4f(color.rgb+p.clear.rgb*(1.-color.a),1);}
            }
        }else if ((p.flags&8u)!=0u){
            let ink=layer_sample(vec2f(id.xy)+.5);
            color=canvas[i];
            if(p.basis.w<0.){
                save_mask(id.xy,ink);
            }else{
                let fg=layer_ink(ink,p.pose.w*coverage(id.xy));
                if((p.flags&256u)!=0u){
                    var bg=vec4f(0);
                    if((p.flags&512u)==0u){bg=isolated[i];}
                    isolated[i]=over(bg,fg);
                    return;
                }
                color=over(color,fg);
            }
        }else{color+=p.paper*(1.-color.a);}
        if ((p.flags&16u)==0u || (p.flags&32u)!=0u){canvas[i]=color;return;}
    }
    color*=p.weight;
    if((p.flags&1u)==0u){color+=sum[i];}
    if((p.flags&2u)==0u){sum[i]=color;return;}
    if((p.flags&128u)!=0u){
        dst[id.y*p.stride+id.x]=finish_plate(id.xy,color,plate[i].rgb,i);
        return;
    }
    if((p.flags&16384u)!=0u){sum[i]=color;}
    dst[id.y*p.stride+id.x]=finish_display(id.xy,size,color);
}

@compute @workgroup_size(8,8)
fn shutter(@builtin(global_invocation_id) id:vec3u){resolve(id,false);}
@compute @workgroup_size(8,8)
fn warp_scene(@builtin(global_invocation_id) id:vec3u){resolve(id,true);}
