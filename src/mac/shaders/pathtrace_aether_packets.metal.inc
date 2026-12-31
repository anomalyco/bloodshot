#include <metal_raytracing>
using namespace metal::raytracing;

// Sample the flat core followed by a triangular axial tail. The integral
// of that proposal is core + (1-core)/2. Mix a disk stratum into the
// central radial proposal so displaced filaments at the rim retain support.
inline float3 ae_launch(AeExhaust e,float3 u,thread float3 &p) {
    float norm=.5f*(1+e.core);
    float x=u.x*norm;
    float axial=1;
    if (x>e.core) {
        axial=sqrt((1-u.x)*(1+e.core)/(1-e.core));
        x=1-axial*(1-e.core);
    }
    constexpr float flat=.18f;
    float rim=u.y<flat ? 1-u.y/flat : pow((1-u.y)/(1-flat),1.f/3.f);
    float radial=flat+3*(1-flat)*rim*rim;
    return ae_ex_sample(e,float3(x,1-rim,u.z),p)*(norm/(axial*radial));
}

// Given a packet reaching one marching interval, the conditional
// probability of a collision in it is 1-exp(-tau). Score that probability
// even on intervals the sampled packet crosses without a hit. In tenuous
// spray this reduces the all-or-nothing variance of a collision counter.
// Combine adjacent intervals in one lighting voxel at their mean distance.
// Saturating Q16.16 unsigned deposit (matching pathtrace_photon.metal.inc).
// Non-negative saturating integer addition is associative and commutative, so
// accumulation stays bit-identical across GPU thread schedules; deterministic
// per-packet jitter in [0, 1) provides unbiased stochastic rounding for dim hits.
inline void ae_deposit_q16(device atomic_uint *dst, float value, float jitter) {
    if (!(value > 0.f)) return;
    uint step = uint(min(value, 65000.f) * 65536.f + jitter);
    if (!step) return;
    uint old = atomic_load_explicit(dst, memory_order_relaxed);
    while (!atomic_compare_exchange_weak_explicit(dst, &old, old + min(~old, step),
                                                  memory_order_relaxed, memory_order_relaxed)) {}
}

inline float ae_score_jitter(uint key) {
    key = (key ^ (key >> 16)) * 0x7feb352du;
    key = (key ^ (key >> 15)) * 0x846ca68bu;
    key ^= key >> 16;
    return float(key >> 8) * 0x1p-24f;
}

inline void ae_score(device atomic_uint *sum,device const Object *obj,constant AetherUni &au,
                     float3 W,float3 p,float3 d,float3 eye,float3 lobes,float time,
                     uint base,float probability,float moment,uint tag) {
    if (probability==0) return;
    float t=moment/probability;
    W*=probability*exp(-ae_ex_tau(obj,au,p,d,t,time));
    float3 M=-d*ae_y(W);
    float mu=dot(d,normalize(eye-(p+t*d)));
    // Score the smooth remainder. The final ray integrates any number
    // of unresolved forward events. Earlier flights sample the full HG.
    float f=ae_spike(lobes);
    float g=f>0 ? lobes.x/(1+lobes.x) : lobes.x;
    float phase=mix((1-f)*ae_hg(mu,g),ae_hg(mu,lobes.y),lobes.z);
    // Split signed luminance moment M into M+ (3..5) and M- (6..8) so every
    // lane uses strictly associative non-negative saturating Q16.16 addition.
    for (uint j=0;j<3;j++) {
        uint h = tag ^ (base * 0x9e3779b1u) ^ (j * 0x85ebca77u);
        ae_deposit_q16(sum+base+j, W[j], ae_score_jitter(h));
        if (M[j] >= 0.f) ae_deposit_q16(sum+base+3+j, M[j], ae_score_jitter(h ^ 0x27d4eb2fu));
        else             ae_deposit_q16(sum+base+6+j, -M[j], ae_score_jitter(h ^ 0x27d4eb2fu));
        ae_deposit_q16(sum+base+9+j, W[j]*phase, ae_score_jitter(h ^ 0x165667b1u));
    }
}

// Flattened mid-shutter walls carry the transformed authored normal in the
// vertex padding. Only mixed/one-sided scenes need candidate traversal.
inline bool ae_wall_hit(primitive_acceleration_structure walls,device const float4 *faces,
                        uint hasFaces,ray r,thread float &distance) {
    if (!hasFaces) {
        intersector<triangle_data> test;
        test.assume_geometry_type(geometry_type::triangle);
        auto h=test.intersect(r,walls);
        if (h.type==intersection_type::none) return false;
        distance=h.distance;
        return true;
    }
    intersection_params params;
    params.assume_geometry_type(geometry_type::triangle);
    params.force_opacity(forced_opacity::non_opaque);
    intersection_query<triangle_data> q(r,walls,params);
    while (q.next()) {
        device const float4 *v=faces+3u*q.get_candidate_primitive_id();
        float3 n=float3(v[0].w,v[1].w,v[2].w);
        if (all(n==0.f) || dot(n,r.direction)<0.f) q.commit_triangle_intersection();
    }
    if (q.get_committed_intersection_type()==intersection_type::none) return false;
    distance=q.get_committed_distance();
    return true;
}

// A radiance packet carries 4*pi*j*dV/N. Score the incoming fluence on
// collisions 2+ (before albedo), dividing by
// volume and extinction on readback. This is the Neumann remainder
// after direct scattering. Unlike a local diffusion step,
// these flights cross dry gaps and keep the two droplet lobes separate.
kernel void ae_exhaust_walk(constant FireBox &s [[buffer(0)]],constant AetherUni &au [[buffer(1)]],
                            device const Object *obj [[buffer(2)]],device atomic_uint *sum [[buffer(3)]],
                            primitive_acceleration_structure walls [[buffer(4)]],
                            device const float4 *faces [[buffer(5)]],constant uint &hasFaces [[buffer(6)]],
                            Grid volume [[texture(0)]],Grid maj [[texture(1)]],
                            uint3 i [[thread_position_in_grid]],uint3 size [[threads_per_grid]]) {
    uint id=i.x+size.x*(i.y+size.y*i.z);
    uint n=size.x*size.y*size.z;
    // Independent stratified sequences for the two shutter endpoints.
    // Reuse each sequence across frames to keep the residual noise stable.
    uint rng=1u+id+uint(s.solver.z)*n;
    rng=(rng^(rng>>16))*0x7feb352du;
    rng=(rng^(rng>>15))*0x846ca68bu;
    rng=(rng^(rng>>16))|1u;
    float time=s.solver.z;
    uint columns=min(uint(au.micro.x),4u);
    if (columns==0u) return;
    AeExhaust e=ae_pose(obj[uint(au.pt0Pos[id%columns])],time);
    float3 p;
    uint count=(n+columns-1-id%columns)/columns;
    // Stratify within disjoint batches. Keep the stratum index small
    // enough to retain the jitter in a 24-bit mantissa.
    uint rank=id/columns;
    uint batches=(count+1048575u)/1048576u;
    uint strata=(count+batches-1-rank%batches)/batches;
    float z=min((float(rank/batches)+ae_u01(rng))/float(strata),1.f-0x1p-24f);
    float3 u=float3(z,ae_u01(rng),ae_u01(rng));
    float3 W=ae_launch(e,u,p)*(4*pi/(float(count)*au.pt1Flux.x));
    if (!any(W>0)) return;
    float3 d=ae_scatter_dir(e.axis,2*ae_u01(rng)-1,2*pi*ae_u01(rng));
    float3 lobes=ae_lobes(au);
    uint3 dims=uint3(s.grid.xyz);
    uint3 cells=dims/2;
    float3 step=s.span.xyz/s.grid.xyz;
    float ds=.5f*min(step.x,min(step.y,step.z));
    float3 origin=p-s.lo.xyz;
    bool3 parallel=abs(d)<1.e-16f;
    if (any(parallel & ((origin<0) | (origin>s.span.xyz)))) return;
    float3 a=select(-origin/d,float3(-INFINITY),parallel);
    float3 b=select((s.span.xyz-origin)/d,float3(INFINITY),parallel);
    float3 l=min(a,b), upper=max(a,b);
    float enter=max(0.f,max(l.x,max(l.y,l.z)));
    if (enter>=min(upper.x,min(upper.y,upper.z))) return;
    p+=d*enter;
    if (enter>0) {
        float3 x=p-enter*d;
        float distance;
        if (ae_wall_hit(walls,faces,hasFaces,ray(x,d,0.f,enter),distance)) return;
        W*=exp(-ae_ex_tau(obj,au,x,d,enter,time));
    }
    float3 eye=mix(au.pt0Flux.xyz,au.pt1Pos.xyz,time);
    for (int order=1;order<=int(au.mode.z);++order) {
        float3 uv=clamp((p-s.lo.xyz)/s.span.xyz,0.f,1.f);
        float3 du=d/s.span.xyz;
        float end=ae_box_exit(uv,du);
        if (end<=0) return;
        ae_wall_hit(walls,faces,hasFaces,ray(p,d,0.f,end),end);
        uint voxel=0;
        float probability=0, moment=0;
        float flight=-log((float(ae_rng(rng)>>9)+.5f)*0x1p-23f);
        float t=0;
        while (t<end) {
            float3 q=clamp(uv+t*du,0.f,1.f);
            uint3 j=min(uint3(q*s.grid.xyz),dims-1);
            float h=min(end-t,ds);
            if (maj.read(j/4).x==0) {
                float3 edge=(float3(j/4)+select(float3(0),float3(1),d>0))*4.f/s.grid.xyz;
                float3 dist=select((edge-q)/du,float3(INFINITY),abs(d)<1.e-16f);
                h=max(h,min(end-t,min(dist.x,min(dist.y,dist.z))));
            }
            float3 mid=uv+(t+.5f*h)*du;
            float inset=.25f/s.grid.z;
            float3 tex=float3(mid.xy,.5f*(clamp(mid.z,inset,1-inset)+time));
            float tau=ae_density_unit(au)*h*float(volume.sample(ae_lin,tex,level(0.f)).x);
            if (order>=2 && tau>0) {
                uint3 k=min(uint3(mid*float3(cells)),cells-1);
                uint base=12*(k.x+cells.x*(k.y+cells.y*k.z));
                if (base!=voxel) {
                    ae_score(sum,obj,au,W,p,d,eye,lobes,time,voxel,probability,moment,
                             id ^ (uint(order) * 0xc2b2ae35u) ^ (uint(s.solver.z) * 0x27d4eb2du));
                    voxel=base;
                    probability=0; moment=0;
                }
                float tr=exp(-tau);
                float w=tau<.001f ? tau*(1-.5f*tau) : 1-tr;
                float mean=tau<.05f ? .5f-tau/12 : 1/tau-tr/w;
                // A lighting voxel spans about four march steps. The
                // analog collision is lower variance in an opaque voxel.
                // Both estimators have the same conditional expectation.
                float blend=1/(1+4*tau);
                float point=flight<tau ? 1-blend : 0;
                probability+=blend*w+point;
                moment+=blend*w*(t+h*mean);
                if (point>0) moment+=point*(t+h*(flight/tau));
            }
            if (flight<tau) { t+=h*flight/tau; break; }
            t+=h;
            flight-=tau;
        }
        ae_score(sum,obj,au,W,p,d,eye,lobes,time,voxel,probability,moment,
                 id ^ (uint(order) * 0xc2b2ae35u) ^ (uint(s.solver.z) * 0x27d4eb2du));
        if (t>=end) return;
        W*=exp(-ae_ex_tau(obj,au,p,d,t,time));
        p+=d*t;
        W*=au.albedo.rgb;
        if (!any(W>0)) return;
        d=ae_sample_phase(d,lobes,rng);
    }
}
