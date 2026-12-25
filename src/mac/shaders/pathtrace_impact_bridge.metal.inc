// Integrate extinction over each destination cell before any exponentiation.
// Both shutter times use the same quadrature and independent page tables.
kernel void im_light_field(constant float4 *domain [[buffer(0)]],
                     constant BsSparseInfo &n [[buffer(1)]], device const uint *n0 [[buffer(2)]],
                     device const uint *n1 [[buffer(3)]], device const BsSparseOptic *na [[buffer(4)]],
                     device const BsSparseOptic *nb [[buffer(5)]], device const float *nm [[buffer(6)]],
                     constant BsSparseInfo &f [[buffer(7)]], device const uint *f0 [[buffer(8)]],
                     device const uint *f1 [[buffer(9)]], device const BsSparseOptic *fa [[buffer(10)]],
                     device const BsSparseOptic *fb [[buffer(11)]], device const float *fm [[buffer(12)]],
                     texture3d<half,access::write> field [[texture(0)]],
                     uint3 i [[thread_position_in_grid]],uint3 dim [[threads_per_grid]]) {
    BsSparseView fine={n,n0,n1,na,nb,nm}, coarse={f,f0,f1,fa,fb,fm};
    float3 dx=domain[1].xyz/float3(dim);
    float3 p=domain[0].xyz+(float3(i)+.5f)*dx;
    float2 total=0;
    for (uint k=0;k<8;k++) {
        float3 side=select(float3(-1),float3(1),(k&uint3(1,2,4))!=0u);
        float3 tap=p+dx*(side*.2886751346f);
        if (bs_sparse_majorant(fine,coarse,tap)==0) continue;
        total.x+=bs_sparse_sample_sigma_t(fine,coarse,tap,0);
        total.y+=bs_sparse_sample_sigma_t(fine,coarse,tap,1);
    }
    // Keep inverse centimetres through filtering and the light solve.
    // Negative A tags this storage convention for the surface shadow
    // interface, which has no Aether uniforms. R remains nonnegative.
    for (uint t=0;t<2;t++) {
        float cm=total[t]*(domain[1].w*.01f/8);
        field.write(half4(cm,0,0,-cm),i+uint3(0,0,t*dim.z));
    }
}
