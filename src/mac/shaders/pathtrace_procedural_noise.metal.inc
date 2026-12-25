// Tricubic value noise with its exact gradient. Bent strata and broken
// rock faces use the same field for mineral colour and surface orientation.
float4 rock_noise(float3 q) {
    q=clamp(q,-0x1.fffffep30f,0x1.fffffep30f);
    int3 i=int3(floor(q));
    float3 f=fract(q), u=f*f*(3-2*f), du=6*f*(1-f);
    uint4 k=uint4(0,1,379,380)+uint(i.x)+379u*uint(i.y)+104729u*uint(i.z);
    float4 near=plasma_hash(k), far=plasma_hash(k+104729u);
    float4 v=mix(near,far,u.z);
    float2 row=mix(v.xz,v.yw,u.x);
    float4 z=far-near;
    float2 dz=mix(z.xz,z.yw,u.x);
    return float4(du*float3(mix(v.y-v.x,v.w-v.z,u.y),row.y-row.x,mix(dz.x,dz.y,u.y)),
                  mix(row.x,row.y,u.y)-.5f);
}

// A stationary gradient field for the short fibres of paper. Each cell has
// zero mean over the ensemble, no value-noise islands. Return the exact
// slope with height, so a change of view cannot slide a second bump texture.
float4 pulp(float3 p) {
    p=clamp(p,-0x1.fffffep30f,0x1.fffffep30f);
    int3 a=int3(floor(p));
    float3 d=fract(p);
    float3 u=d*d*d*(d*(d*6-15)+10);
    float3 du=30*d*d*(1-d)*(1-d);
    float4 x=float4(0,1,0,1), y=float4(0,0,1,1);
    float4 wx=mix(float4(1-u.x),float4(u.x),x), wy=mix(float4(1-u.y),float4(u.y),y);
    uint4 row=uint4(0,1,379,380)+uint(a.x)+379u*uint(a.y)+104729u*uint(a.z);
    float4 r=0;
    for (uint i=0;i<2;++i) {
        uint4 bits=uint4(plasma_hash(row+104729u*i)*16777216.f);
        float4 gx=float4(bits&1u)*2-1, gy=float4((bits>>1)&1u)*2-1, gz=float4((bits>>2)&1u)*2-1;
        float4 height=gx*(d.x-x)+gy*(d.y-y)+gz*(d.z-i);
        float wz=i ? u.z : 1-u.z;
        float4 w=wx*wy*wz;
        r+=float4(dot(gx,w)+du.x*wz*dot(height,(2*x-1)*wy),
                  dot(gy,w)+du.y*wz*dot(height,(2*y-1)*wx),
                  dot(gz,w)+(i ? du.z : -du.z)*dot(height,wx*wy),dot(height,w));
    }
    return r*.57735027f;
}
// Voronoi impacts on the local tangent plane. Bounded jitter puts every
// possible rim inside the nearest eight lattice sites. Slice the 3D cells
// by the actual rock, feathering sites buried too deep to excavate it.
// xyz = negative height gradient, w = log reflectance perturbation.
float4 impact_field(float3 q, float3 up, float grit) {
    q=clamp(q,-0x1.fffffep30f,0x1.fffffep30f);
    int3 i=int3(floor(q));
    float3 f=fract(q), v=0;
    float best=1, radius=1;
    uint key=uint(i.x)*0x7feb352du+uint(i.y)*0x846ca68bu+uint(i.z)*0x9e3779b9u;
    [[unroll(1)]] for (uint j=0;j<8;++j) {
        uint3 a=(uint3(j,j>>1,j>>2)&1u);
        uint id=key+a.x*0x7feb352du+a.y*0x846ca68bu+a.z*0x9e3779b9u;
        uint h=hash32(id);
        float4 dice=unpack_unorm4x8_to_float(h);
        float3 d=f-float3(a)-.58f*(dice.xyz-.5f);
        float dd=dot(d,d);
        if (dd<best) {
            best=dd;
            v=d;
            radius=.082f+.212f*dice.w*dice.w;
        }
    }
    if (best>=1.f) return 0;
    float depth=dot(v,up);
    float3 across=v-up*depth;
    float dist=length(across);
    float r=dist/radius;
    if (abs(depth)>.31f || r>1.50f) return 0;
    float live=(1-smoothstep(.12f,.31f,abs(depth)))*(1-smoothstep(1.2f,1.5f,r));
    r*=1+.14f*grit;
    // Shallow floor, slumped benches, raised rim, then a thin ejecta apron.
    float floor=saturate((r-.26f)/.66f);
    float rim=(r-.97f)/.115f;
    float crest=exp(-rim*rim);
    float steps=.85f+.29f*cos(r*43+grit*4);
    float slope=2.06f*floor*(1-floor)*steps-1.06f*rim*crest;
    float ejecta=.31f*crest-.19f*(1-floor)+.09f*smoothstep(.91f,1.16f,r);
    return live*float4(-slope*across/max(.0001f,dist),ejecta);
}

// Positions come from barycentrics in the BLAS, never a screen derivative
// or the interpolated atlas UV. Octaves retire as a ray cone grows. Beyond
// the data's Nyquist limit there is no repeated last texel.
float4 regolith_relief(float3 p, float pitch) {
    float p2=dot(p,p);
    float3 up=(p2>1e-24f && p2<1e36f) ? p*rsqrt(p2) : float3(0,1,0);
    float4 scree=rock_noise(p*43.3f);
    float4 cut=rock_noise(p.yzx*118.f+.72f*scree.w).zxyw;
    float4 detail=0;
    float rate=6.73f;
    [[unroll(1)]] for (uint i=0;i<5;++i) {
        float band=1-smoothstep(.052f,.32f,pitch*rate);
        if (band<=0) break;
        detail+=band*impact_field(p*rate,up,cut.w+.31f*scree.w);
        rate*=3.137f;
    }
    float dist=(p2>1e-24f && p2<1e36f) ? sqrt(p2) : 0.f;
    float beds=.5f+.5f*sin(dist*1230.f+9*scree.w+cut.w);
    float bank=1-smoothstep(.1f,.94f,pitch*43);
    detail+=bank*float4(scree.xyz*(.056f+.103f*beds),.28f*scree.w+.08f*(beds-.5f));
    float grit=1-smoothstep(.16f,.94f,pitch*118);
    detail+=grit*float4(cut.xyz*(-.17f*sign(cut.w)),.31f*cut.w);
    if (pitch<.004f) {
        float4 blocks=rock_noise(341.f*p.zxy+.74f*cut.w).yzxw;
        float chips=smoothstep(.125f,.42f,blocks.w);
        float4 sand=rock_noise(p*937.f);
        float band=1-smoothstep(.0005f,.004f,pitch);
        detail+=band*float4(-blocks.xyz*(.13f+.37f*chips)+sand.xyz*.115f,
                             .30f*blocks.w+.19f*chips+.38f*sand.w);
    }
    return detail;
}

