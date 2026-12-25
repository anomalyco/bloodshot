// The 160 x 96 x 128 lattice has odd extents near the top. Integrate a
// voxel box in source coordinates so each edge contributes its true area.
@group(0) @binding(0) var src:texture_3d<f32>;
@group(0) @binding(1) var dst:texture_storage_3d<rgba16float,write>;
@compute @workgroup_size(8,4,4)
fn mip(@builtin(global_invocation_id) id:vec3u) {
    let size=textureDimensions(dst);
    if(any(id>=size)) {return;}
    let prev=textureDimensions(src);
    let scale=vec3f(prev)/vec3f(size);
    let low=vec3f(id)*scale;let high=vec3f(id+1u)*scale;
    let limit=min(prev,vec3u(ceil(high)));
    var sum=vec4f(0);
    for(var z=u32(low.z);z<limit.z;z++) {
        for(var y=u32(low.y);y<limit.y;y++) {
            for(var x=u32(low.x);x<limit.x;x++) {
                let cell=vec3u(x,y,z);
                let p=vec3f(cell);
                let span=min(p+1.,high)-max(p,low);
                sum+=textureLoad(src,vec3i(cell),0)*(span.x*span.y*span.z);
            }
        }
    }
    textureStore(dst,vec3i(id),sum/(scale.x*scale.y*scale.z));
}
