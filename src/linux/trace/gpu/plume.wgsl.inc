const hasFire=true;
@group(0) @binding(9) var volume:texture_3d<f32>;
@group(0) @binding(10) var linearTap:sampler;
fn sampleVolume(p:vec3f)->vec4f {return textureSampleLevel(volume,linearTap,p,0.);}
