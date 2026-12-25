@group(0) @binding(2) var<storage,read> nodes:array<Node>;
@group(0) @binding(3) var<storage,read> data:array<u32>;
@group(0) @binding(4) var<storage,read> vertices:array<Vertex>;
@group(0) @binding(5) var<storage,read> texels:array<vec4u>;
fn nodeAt(i:u32)->Node {return nodes[i];}
fn indexAt(i:u32)->u32 {return data[i];}
fn vertexAt(i:u32)->Vertex {return vertices[i];}
fn texelAt(i:u32)->vec4u {return texels[i];}
