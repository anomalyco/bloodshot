// One integer texel is a 16-byte page cell. No format conversion, loss
// of a low bit in a triangle index, filtering, or LOD derivatives here.
@group(0) @binding(2) var nodes:texture_2d<u32>;
@group(0) @binding(3) var data:texture_2d<u32>;
@group(0) @binding(4) var vertices:texture_2d<u32>;
@group(0) @binding(5) var texels:texture_2d<u32>;
fn address(i:u32)->vec2i {return vec2i(i32(i&8191u),i32(i>>13u));}
fn nodeAt(i:u32)->Node {
    let a=textureLoad(nodes,address(2u*i),0);
    let b=textureLoad(nodes,address(2u*i+1u),0);
    return Node(bitcast<vec3f>(a.xyz),a.w,bitcast<vec3f>(b.xyz),b.w);
}
fn indexAt(i:u32)->u32 {return textureLoad(data,address(i>>2u),0)[i&3u];}
fn vertexAt(i:u32)->Vertex {
    return Vertex(bitcast<vec4f>(textureLoad(vertices,address(2u*i),0)),
                  bitcast<vec4f>(textureLoad(vertices,address(2u*i+1u),0)));
}
fn texelAt(i:u32)->vec4u {return textureLoad(texels,address(i),0);}
