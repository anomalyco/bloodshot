#include <metal_stdlib>
using namespace metal;

struct Vertex {
    packed_float3 p,n;
    float2 uv;
};
struct Knot {
    packed_float3 p;
    float v;
    packed_float3 a,b;
};
struct Bounds { float4 lo,hi,pad,lip; };
struct Guide { float knots,count,radius,clump,frizz,fly,taper,trim; };
struct Run { uint record,seed,child,first,base; };

float rnd(uint k) {
    k ^= k>>16;
    k *= 0x7feb352du;
    k ^= k>>15;
    k *= 0x846ca68bu;
    k ^= k>>16;
    return float(k>>8)*(1.f/16777216.f);
}
float2 disk(uint k) {
    float a=6.2831853f*rnd(k);
    return sqrt(rnd(k+1))*float2(cos(a),sin(a));
}
float stop_at(float x,float edge,float c) {
    return x<=edge-c ? x : edge-c*(c/(x-edge+2*c));
}
float gate(float x,float lo,float hi,float c) {
    return stop_at(-stop_at(-x,-lo,c),hi,c);
}
float3 press(float3 p,device const Bounds &b,float r) {
    if (b.lo.w==0) return p;
    float3 lo=b.lo.xyz+r,hi=b.hi.xyz-r;
    p.x=gate(p.x,lo.x,hi.x,b.pad.x);
    p.z=gate(p.z,lo.z,hi.z,b.pad.z);
    if (b.pad.w>0) {
        float2 d=abs(p.xz)-b.lip.xy-r;
        hi.y=mix(b.hi.w-r,hi.y,smoothstep(0.f,b.pad.w,max(d.x,d.y)));
    }
    p.y=gate(p.y,lo.y,hi.y,b.pad.y);
    return p;
}

struct Child {
    float2 root,lock;
    float phase,spin,frizz,trim,radius,fly,bundle;
};
struct Point {
    float3 p;
    float r;
};
Point follicle(device const Guide &g,device const Bounds &box,device const Knot *keys,
               thread const Child &h,uint j) {
    uint end=uint(g.knots)-1;
    float first=keys[0].v,span=keys[2*end].v-first;
    float t=(keys[2*j].v-first)/span;
    // Stagger cuts only near the free end. Look up the shortened parameter
    // on the same tape, so a newly grown knot cannot shift the old lengths.
    float start=1-max(.32f,1.6f*h.trim); // positive derivative even at 50% trim
    float v=keys[2*j].v-span*h.trim*smoothstep(start,1.f,t);
    uint k=j;
    while (k>0 && keys[2*(k-1)].v>=v) --k;
    Knot b=keys[2*k],a=keys[2*(k ? k-1 : 0)];
    float w=b.v==a.v ? 1.f : saturate((v-a.v)/(b.v-a.v));
    float3 p=mix(float3(a.p),float3(b.p),w);
    float3 n=mix(float3(a.a),float3(b.a),w),u=mix(float3(a.b),float3(b.b),w);
    float s=v-first;
    float d=smoothstep(0.f,.31f,s);
    float curl=h.phase+s*h.spin;
    float2 strand=mix(h.root,h.lock,d*g.clump*(.88f+.12f*sin(curl)));
    float2 wave=float2(sin(curl),cos(.81f*curl+h.phase));
    float2 kink=float2(cos(2.14f*curl),sin(2.51f*curl));
    strand+=d*(h.frizz*(wave+.33f*kink)+h.fly*(.7f*wave+.77f*h.root));
    // A lock does not separate into uncorrelated white noise. Neighbours
    // share a rolling sub-clump. A few strays shed that constraint further
    // down the shaft. Evaluate in rest length, not normalized tip length.
    if (box.lip.z>0) {
        float huddle=box.lip.z*d;
        float wavelet=h.phase+1.3f*h.spin*s;
        float loosen=h.fly*(.57f+.43f*cos(wavelet*.63f));
        float2 drift=float2(sin(h.bundle+3.17f*s),cos(1.23f*h.bundle-2.71f*s));
        float2 small=float2(cos(wavelet),sin(wavelet*.87f));
        strand+=huddle*(.137f*drift+.067f*sin(2.3f*s+h.bundle)*h.lock+
                       (.035f+.51f*loosen)*small-.30f*loosen*h.lock);
    }
    p+=n*strand.x+u*strand.y;
    float r=h.radius*(1-.12f*t);
    if (g.taper>0) {
        float edge=1.f-g.taper;
        r*=1.f-.88f*(edge<1.f ? smoothstep(edge,1.f,t) : float(t>=1.f));
    }
    return Point{press(p,box,r),r};
}

float3 unit_or(float3 v,float3 other) {
    float d=dot(v,v);
    return (d>1.e-16f && d<1.e36f) ? v*rsqrt(d) : other;
}

// One thread owns an entire shaft. Transport its radial normal by the
// shortest rotation from tangent to tangent. Duplicate the seam exactly:
// UV increases around the circumference, then along the axis (frame.b).
kernel void comb(device const Guide *records [[buffer(0)]],device const Run *runs [[buffer(1)]],
                 constant uint2 &layout [[buffer(2)]],device Vertex *out [[buffer(3)]],
                 device uint *ix [[buffer(4)]],uint2 groupId [[threadgroup_position_in_grid]],
                 uint lane [[thread_index_in_threadgroup]]) {
    Run run=runs[groupId.x];
    device const Guide &g=records[run.record];
    uint id=run.child+lane;
    if (id>=uint(g.count)) return;
    device const Bounds &box=*reinterpret_cast<device const Bounds *>(records);
    device const Knot *tape=reinterpret_cast<device const Knot *>(&g+1);
    device const Knot *keys=tape+groupId.y;
    uint swatch=layout.y;
    uint seed=run.seed^(id*0x9e3779b9u);
    uint group=(run.seed+43281u)^((id/11u)*0x85ebca6bu);
    float2 tuft=disk(group);
    Child h;
    h.root=mix(disk(seed),tuft,.59f);
    h.lock=tuft;
    h.phase=6.2831853f*rnd(seed+3);
    h.spin=(2.3f+2.5f*rnd(seed+4))*(rnd(seed+5)>.5f ? -1.f : 1.f);
    h.frizz=g.frizz*(.55f+.86f*rnd(seed+6));
    h.fly=rnd(seed+7)<g.fly ? .32f+.45f*rnd(seed+8) : 0;
    h.trim=g.trim*rnd(seed+9);
    h.radius=g.radius*(.88f+.48f*rnd(seed+10));
    h.bundle=6.2831853f*rnd(group+37u);
    float tint=.63f*rnd(seed+13)+.24f*rnd(group+3u)+.13f*rnd(run.seed+62u);
    if (box.lip.z>0) {
        // Keep the circumscribed radius within the host's 1.36x bound.
        h.root=mix(h.root,disk(seed),.61f*box.lip.z);
        h.radius*=1.f-box.lip.z*(.28f*rnd(seed+18)+.32f*h.fly);
    }
    uint count=uint(g.knots);
    uint base=run.first+id*count*4;
    uint at=run.base+id*(count-1)*18;
    Point here=follicle(g,box,keys,h,0);
    float3 prev=here.p,axis=float3(0,-1,0),side=float3(1,0,0);
    for (uint j=0;j<count;++j) {
        Point next=j+1<count ? follicle(g,box,keys,h,j+1) : here;
        float3 f=unit_or(next.p-prev,axis);
        if (j==0) {
            float3 fallback=abs(f.x)<.8f ? float3(1,0,0) : float3(0,1,0);
            float3 initial=unit_or(cross(f,float3(keys[0].b)),normalize(cross(f,fallback)));
            side=cos(h.phase)*initial+sin(h.phase)*cross(f,initial);
        } else {
            float3 rot=cross(axis,f);
            float3 swung=side+cross(rot,side)+cross(rot,cross(rot,side))/max(.00001f,1+dot(f,axis));
            side=unit_or(swung-f*dot(f,swung),side);
        }
        float3 radial=cross(f,side);
        float v=max(tape[2*j].v,tape[2*j+1].v);
        for (uint k=0;k<4;++k) {
            float3 n=(k==0 || k==3) ? side : -.5f*side+(k==1 ? .8660254f : -.8660254f)*radial;
            Vertex x;
            x.p=here.p+here.r*n;
            x.n=n;
            float u=float(k)/3.f;
            // Keep the four distinct U values required by the tangent
            // frame, all strictly inside one exactly representable bin.
            // Both shutter keys use the same (guide seed, child ordinal).
            if (swatch) u=(floor(4096.f*tint)+.125f+.75f*u)/4096.f;
            else if (box.lip.w>0) u=.001f+.998f*tint+.0017f*(u-.5f);
            x.uv=float2(u,v);
            out[base+k+groupId.y*layout.x]=x;
            if (groupId.y==0 && j+1<count && k<3) {
                uint a=base+k;
                ix[at++]=a;
                ix[at++]=a+1;
                ix[at++]=a+4;
                ix[at++]=a+4;
                ix[at++]=a+1;
                ix[at++]=a+5;
            }
        }
        axis=f;
        prev=here.p;
        here=next;
        base+=4;
    }
}
