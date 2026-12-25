struct Geometry {
    camera:vec4f,
    view:vec4f,
}
@group(0) @binding(0) var<uniform> g:Geometry;
@group(0) @binding(1) var<storage,read> points:array<vec4f>;
@group(0) @binding(2) var plate:texture_2d<f32>;

@group(0) @binding(3) var<storage,read> filtered:array<vec4f>;

struct Warp {
    @builtin(position) position:vec4f,
    @location(0) uv:vec2f,
}
@vertex fn warp(@builtin(vertex_index) i:u32)->Warp {
    let v=points[i]*g.view.x;
    return Warp(vec4f(v.xy*g.view.zw+vec2f(-1,1),0,1),v.zw);
}
fn texel(q:vec2i)->vec4f {
    if(any(q<vec2i(0))||any(q>=vec2i(textureDimensions(plate)))){return vec4f(0);}
    if(g.camera.x!=0.){return filtered[u32(q.y)*textureDimensions(plate).x+u32(q.x)];}
    return textureLoad(plate,q,0);
}
@fragment fn warp_color(in:Warp)->@location(0) vec4f {
    let uv=in.uv-.5;
    let q=vec2i(floor(uv));
    let f=fract(uv);
    return mix(mix(texel(q),texel(q+vec2i(1,0)),f.x),
               mix(texel(q+vec2i(0,1)),texel(q+vec2i(1,1)),f.x),f.y);
}
struct Sprite {
    @builtin(position) position:vec4f,
    @location(0) local:vec2f,
    @location(1) @interpolate(flat) shape:vec2f,
    @location(2) @interpolate(flat) ink:vec4f,
}
@vertex fn sprite(@builtin(vertex_index) i:u32,@builtin(instance_index) k:u32)->Sprite{
    let particle=points[k*4u];
    let r=clamp(particle.w*.5*g.view.x,0.,1e7);
    let head=(particle.xy-g.camera.xy)*g.view.x+g.camera.zw;
    let d=clamp(points[k*4u+1u].xy*g.view.x*g.view.y,vec2f(-1e7),vec2f(1e7));
    let tail=length(d);
    let axis=select(vec2f(1,0),d/max(tail,1e-12),tail>0.);
    let pad=r+.5;
    let local=vec2f(select(-tail-pad,pad,(i&1u)!=0u),select(-pad,pad,(i&2u)!=0u));
    let p=head+axis*local.x+vec2f(-axis.y,axis.x)*local.y;
    return Sprite(vec4f(p*g.view.zw+vec2f(-1,1),0,1),local,vec2f(r,tail),points[k*4u+2u]);
}
@fragment fn sprite_color(in:Sprite)->@location(0) vec4f {
    var d=in.local;
    d.x-=clamp(d.x,-in.shape.y,0.);
    let coverage=saturate(in.shape.x+.5-length(d))*saturate(2.*in.shape.x);
    return in.ink*coverage;
}
// The large ring has the same 64-byte TriInst records and fill convention
// as the ordinary UI. Fetch packed half4s as bits, never as float colors.
struct Corner {
    @builtin(position) pos:vec4f,
    @location(0) ink:vec4f,
}
@group(0) @binding(4) var<storage,read> packed:array<vec2u>;
@vertex fn triangle(@builtin(vertex_index) v:u32,@builtin(instance_index) i:u32)->Corner {
    let pt=bitcast<vec2f>(packed[8u*i+v]);
    let c=packed[8u*i+3u+v];
    let xy=pt/g.view.xy*vec2f(2,-2)+vec2f(-1,1);
    return Corner(vec4f(xy,0,1),vec4f(unpack2x16float(c.x),unpack2x16float(c.y)));
}
@fragment fn triangle_color(in:Corner)->@location(0) vec4f {return in.ink;}

struct Image { rect:vec4f, clip:vec4f, uv:vec4f, tint:vec2u, id:vec2u }
@group(0) @binding(5) var<storage,read> image:Image;
@vertex fn child(@builtin(vertex_index) i:u32)->Warp {
    let corner=vec2f(f32(i&1u),f32(i>>1u));
    let pt=image.rect.xy+image.rect.zw*corner;
    let xy=pt/g.view.xy*vec2f(2,-2)+vec2f(-1,1);
    return Warp(vec4f(xy,0,1),mix(image.uv.xy,image.uv.zw,corner));
}
@fragment fn child_color(in:Warp)->@location(0) vec4f {
    let c=image.clip;
    let p=in.position.xy;
    if(any(c!=vec4f(0))&&(any(p<c.xy)||any(p>c.xy+c.zw)||any(c.zw<=vec2f(0)))){discard;}
    let size=vec2i(textureDimensions(plate));
    let uv=clamp(in.uv*vec2f(size)-.5,vec2f(0),vec2f(size-1));
    let q=vec2i(uv);
    let r=min(size-1,q+1);
    let f=fract(uv);
    let value=mix(mix(textureLoad(plate,q,0),textureLoad(plate,vec2i(r.x,q.y),0),f.x),
                  mix(textureLoad(plate,vec2i(q.x,r.y),0),textureLoad(plate,r,0),f.x),f.y);
    return value*vec4f(unpack2x16float(image.tint.x),unpack2x16float(image.tint.y));
}
