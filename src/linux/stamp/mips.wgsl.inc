// Box footprint in the preceding level, in unnormalized texel space.
// NPOT levels include every source column and row.
struct Plane { w:u32,h:u32,offset:u32,pad:u32, }
struct Work { src:Plane,dst:Plane, }
@group(0) @binding(0) var<storage,read> task:Work;
@group(0) @binding(1) var<storage,read_write> bank:array<vec2u>;
@compute @workgroup_size(8,8)
fn mip(@builtin(global_invocation_id) id:vec3u) {
    let a=task.src;
    let b=task.dst;
    if(id.x>=b.w || id.y>=b.h) {return;}
    let scale=vec2f(vec2u(a.w,a.h))/vec2f(vec2u(b.w,b.h));
    let low=vec2f(id.xy)*scale;
    let high=vec2f(id.xy+1u)*scale;
    var c=vec4f(0);
    for(var y=u32(low.y);y<min(a.h,u32(ceil(high.y)));y++) {
        for(var x=u32(low.x);x<min(a.w,u32(ceil(high.x)));x++) {
            let p=vec2f(vec2u(x,y));
            let k=min(p+1.,high)-max(p,low);
            let q=bank[a.offset/2u+y*a.w+x];
            c+=vec4f(unpack2x16float(q.x),unpack2x16float(q.y))*k.x*k.y;
        }
    }
    c/=scale.x*scale.y;
    bank[b.offset/2u+id.y*b.w+id.x]=vec2u(pack2x16float(c.xy),pack2x16float(c.zw));
}
