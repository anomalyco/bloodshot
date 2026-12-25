// Sampling the sRGB UI target decodes to linear, so the weighted sum stays linear.
struct Params {
  weight:f32, flags:u32, stride:u32, seed:u32,
  a:vec4f, b:vec4f, c:vec4f, d:vec4f,
  translate:vec4f, pose:vec4f, effect:vec4f, basis:vec4f,
  rotation:vec4f, focus:vec4f, optics:vec4f, glass:vec4f,
}
@group(0) @binding(0) var src:texture_2d<f32>;
@group(0) @binding(1) var<storage,read_write> sum:array<vec4f>;
@group(0) @binding(2) var<storage,read_write> dst:array<u32>;
@group(0) @binding(3) var<uniform> p:Params;

@group(0) @binding(4) var<storage,read_write> canvas:array<vec4f>;
@group(0) @binding(5) var<storage,read> filtered:array<vec4f>;

fn pixel(q:vec2i)->vec4f {
    if(any(q<vec2i(0)) || any(q>=vec2i(textureDimensions(src)))) { return vec4f(0); }
    if ((p.flags&2048u)!=0u) { return filtered[u32(q.y)*textureDimensions(src).x+u32(q.x)]; }
    return textureLoad(src,q,0);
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
fn resolve(id:vec3u, warp:bool){
    let size=textureDimensions(src);
    if(any(id.xy>=size)){return;}
    let i=id.y*size.x+id.x;
    var color=textureLoad(src,id.xy,0);
    if(warp){
        let scene=lens(vec2f(id.xy)+.5,size);
        if(p.glass.z>0.){color=color+scene*(1.-color.a);}else{color=scene;}
    }else{
        if ((p.flags&8u)!=0u){color=over(canvas[i],layer_ink(layer_sample(vec2f(id.xy)+.5),p.pose.w));}
        if ((p.flags&16u)==0u || (p.flags&32u)!=0u){canvas[i]=color;return;}
    }
    color*=p.weight;
    if((p.flags&1u)==0u){color+=sum[i];}
    if((p.flags&2u)==0u){sum[i]=color;return;}
    dst[id.y*p.stride+id.x]=finish_display(id.xy,size,color);
}

@compute @workgroup_size(8,8)
fn shutter(@builtin(global_invocation_id) id:vec3u){resolve(id,false);}
@compute @workgroup_size(8,8)
fn warp_scene(@builtin(global_invocation_id) id:vec3u){resolve(id,true);}
