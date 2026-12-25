struct BladePoint {
    packed_float3 p, n;
    float2 uv;
};
struct StemFrame { float4 x, y, z, origin; };
float3 leaf_spin(float3 p,float3 axis,float a) {
    float c=cos(a);
    return c*p+sin(a)*cross(axis,p)+(1-c)*dot(axis,p)*axis;
}
float3 blade_unit(float3 v,float3 fallback) {
    float d=dot(v,v);
    return (d>1e-20f && d<1e36f) ? v*rsqrt(d) : fallback;
}

// Mesh3D.leaf: stem, port, vein, starboard, tip. Keep the stem seated
// while the midrib tightens. Only the weakest blades travel with the gas.
// Both endpoints are evaluated from the rest mesh and the solver snapshots.
kernel void fire_blades(constant FireBox &s [[buffer(0)]],constant StemFrame &pose [[buffer(1)]],
                        device const BladePoint *rest [[buffer(2)]],device BladePoint *out [[buffer(3)]],
                        Grid before [[texture(0)]],Grid after [[texture(1)]],
                        Grid oldAsh [[texture(2)]],Grid newAsh [[texture(3)]],
                        uint blade [[thread_position_in_grid]]) {
    uint base=5*blade;
    float3x3 basis=float3x3(pose.x.xyz,pose.y.xyz,pose.z.xyz);
    float3 root=rest[base].p;
    float3 axis=float3(rest[base+4].p)-root;
    float3 lateral=float3(rest[base+3].p)-float3(rest[base+1].p);
    float3 f=blade_unit(axis,float3(0,1,0));
    float3 right=blade_unit(lateral,float3(1,0,0));
    float3 n=blade_unit(cross(right,f),float3(0,0,1));
    float len=length(axis);
    float spent=0;
    float4 travel=0;
    float t=s.clock.y;
    for (uint k=0;k<5;++k) {
        float3 uv=(pose.origin.xyz+basis*float3(rest[base+k].p)-s.lo.xyz)/s.span.xyz;
        if (!all(uv>=0.f && uv<1.f)) continue;
        uint3 i=min(uint3(uv*s.grid.xyz),uint3(s.grid.xyz)-1u);
        float fuel=mix(voxel(before,i).y,voxel(after,i).y,t);
        spent=max(spent,fuel);
        if (k==2) travel=mix(voxel(oldAsh,i),voxel(newAsh,i),t);
    }
    uint key=blade*317u+uint(s.chemistry.w);
    float r=fire_rand(key), handed=2*fire_rand(key+11u)-1;
    float curl=smoothstep(.044f,.549f+.148f*r,spent);
    float erode=smoothstep(.312f+.281f*r,.692f+.269f*r,spent);
    bool flake=fire_rand(key+1u)<.119f;
    float lift=flake ? travel.w : 0;
    float radius=1-erode;
    if (flake && lift>0)
        radius=max(radius,.516f*(1-smoothstep(.082f,.48f+.694f*r,lift)));
    float3 flying=0;
    if (lift>0) {
        float3 world=travel.xyz;
        float3 q=cross(pose.y.xyz,pose.z.xyz);
        flying=float3(dot(q,world),dot(cross(pose.z.xyz,pose.x.xyz),world),
                      dot(cross(pose.x.xyz,pose.y.xyz),world))/dot(pose.x.xyz,q);
    }
    for (uint j=0;j<5;++j) {
        BladePoint p=rest[base+j];
        if (curl>0) {
            float3 off=float3(p.p)-root;
            float part=j==4 ? 1.f : j==0 ? 0.f : .47f;
            float side=j==1 ? -1.f : j==3 ? 1.f : 0.f;
            float fold=1.064f*curl;
            float bend=(.986f+.341f*handed)*curl*part+lift*(6.475f+3.27f*r);
            float3 profile=off-.62f*curl*right*dot(off,right);
            profile+=n*(.137f*abs(side)*fold*len);
            profile=leaf_spin(profile,right,bend);
            p.p=root+flying+profile*radius;
            p.n=leaf_spin(leaf_spin(float3(p.n),f,-side*fold),right,bend);
        }
        // V is constant on this one-dimensional pigment ramp. Carry the
        // char amount with the leaf, even when it has left the hot cell.
        p.uv.y=spent;
        out[base+j]=p;
    }
}
