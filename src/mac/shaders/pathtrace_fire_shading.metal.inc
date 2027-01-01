// One importance table in both the solver and the path tracer. Power is
// the integral of emission over the cell, not a surface radiance.
struct CoalLight { float4 center, power; };
// Temperature sets the chromaticity of incandescent soot. The momentary
// heat release, including a fuel-rich hollow core, sets its optical weight.
float3 carbon(float t) {
    float inv=1.f/mix(1190.f,2310.f,t);
    float red=exp(23587.f*(1.f/2310.f-inv));
    return red*float3(1,2.024f*exp(-3757.f*inv),4.12f*exp(-9320.f*inv));
}

// Two rest fields, not animated noise in camera space. Each field is
// continuous along one trajectory for 24 ticks; it has zero weight on
// its reset frame, when its partner has the best conditioned gradients.
float4 flame_detail(float3 p) {
    float3 d=float3(local_noise(.179f*p),local_noise(.203f*p.yzx+27.31f),
                    local_noise(.173f*p.zxy+1.113f))-.5f;
    float fine=local_noise(.478f*p+2.3f*d)-.5f;
    return float4(d,fine);
}
float3 rest_mix(Grid before,Grid after,float3 uv,float blend,bool reset) {
    // Use the old rest map up to the reset; blending a fully distorted
    // coordinate towards zero can sweep it many voxels in a single tick.
    if (reset && blend<1) return field(before,uv).xyz;
    return mix(field(before,uv).xyz,field(after,uv).xyz,blend);
}
float rate_at(Grid a,Grid b,float3 p,float blend) {
    return mix(field(a,p).z,field(b,p).z,blend);
}
// Follow a jet which sheds its launch velocity to entrained air. The
// remaining vertical speed is buoyant rise. Find the nearest section of
// that curved flight, not a height slice: there are two visits below the
// lip. Material coordinates stay attached to the escaping parcel.
float vent_trail(constant FireBox &s,float3 uv,float elapsed) {
    float3 p=s.lo.xyz+uv*s.span.xyz-s.tip.xyz;
    float speed=length(s.jet.xz),rise=s.jet.y,tau=s.clock.w;
    if (rise<=0.f || speed<=1e-6f) return 0;
    float2 axis=s.jet.xz/speed;
    float2 q=float2(dot(p.xz,axis),p.y);
    float lateral=dot(p.xz,float2(-axis.y,axis.x));
    float2 kick=float2(speed,-(rise+speed*s.streams.w));
    float life=(s.chemistry.x-tau*kick.y)/rise;
    if (q.x<0 || q.y>s.chemistry.x || elapsed>life+s.trail.y) return 0;
    // This linear combination cancels the exponential on the centreline.
    // Two tangent projections straighten the cross section away from it.
    float age=clamp((q.y-q.x*kick.y/speed)/rise,0.f,life);
    float2 v,delta;
    for (uint j=0;j<3;++j) {
        float e=exp(-age/tau);
        v=kick*e+float2(0,rise);
        delta=q-(kick*(tau*(1-e))+float2(0,rise*age));
        if (j<2) age=clamp(age+dot(delta,v)/dot(v,v),0.f,life);
    }
    float born=elapsed-age;
    if (age<=0 || age>=life || born<-.27f || born>s.trail.y) return 0;
    float z=age/life;
    float lifted=1-exp(-age/tau);
    float r=s.trail.z;
    float opening=saturate(born/s.trail.y);
    float blow=exp(-8.9f*opening);
    float echo=exp(-136.f*(opening-.364f)*(opening-.364f));
    float pressure=(.39f+.67f*blow+.428f*echo)*(1-smoothstep(.64f,1.f,opening));
    float w=r*(.82f+1.56f*lifted+4.54f*z)*(.892f+.27f*pressure);
    float2 x=float2(dot(delta,normalize(float2(-v.y,v.x))),lateral)/w;
    if (dot(x,x)>19.f) return 0;
    float seed=fract(s.chemistry.w*.618034f);
    float sweep=6.2831853f*seed+5.71f*age-1.897f*elapsed;
    float swirl=lifted*s.jet.w;
    float nose=born*length(v)/w;
    float head=exp(-.49f*(nose-.87f)*(nose-.87f));
    x-=swirl*float2(.73f*sin(sweep+.77f*sin(age*7.2f))-.69f*head,
                      .51f*cos(.73f*sweep+4.6f*born)+.34f*sin(2.31f*sweep));
    // A toroidal roll at the first expansion, then a frayed spiral at
    // the shear layer. Advect the pattern by birth time, not frame ID.
    float a=swirl*(.94f*sweep+3.57f*exp(-.71f*dot(x,x)));
    float2 b=float2(cos(a),sin(a));
    float2 y=float2(dot(x,b),dot(x,float2(-b.y,b.x)));
    float3 m=float3(.81f*y,3.71f*born+.39f*age)+seed*37.83f;
    float3 warp=float3(local_noise(m),local_noise(m.zxy+47.3f),local_noise(m.yzx+13.7f))-.5f;
    m+=1.12f*swirl*warp;
    float roll=local_noise(m*1.41f)-.5f;
    float lace=local_noise(m.zxy*3.27f+1.54f*roll)-.5f;
    float grain=local_noise(m.yzx*6.95f+1.43f*lace)-.5f;
    y+=swirl*(1.42f*warp.xy+.39f*float2(lace,roll));
    float radius=length(y);
    float core=exp(-1.18f*dot(y,y));
    float rim=exp(-8.4f*(radius-.94f)*(radius-.94f));
    float knots=1.14f*roll+.72f*lace+.36f*grain;
    float fog=core*(1.f+.67f*knots)+rim*(.78f*head+.21f*swirl);
    float fray=smoothstep(-.366f,.165f,knots+.31f-.38f*radius);
    float mist=fog*mix(1.f,.126f+1.17f*fray,swirl);
    float dose=smoothstep(-.62f,.66f,nose+.59f*warp.z)*smoothstep(0.f,.026f,elapsed);
    float3 edge=min(uv,1-uv);
    float fade=smoothstep(0.f,.89f*r,q.x)*(1-smoothstep(.57f,1.f,z));
    fade*=smoothstep(0.f,.111f,min(edge.x,min(edge.y,edge.z)));
    return s.trail.w*pressure*dose*fade*mist*pow(r/w,.72f);
}
// A cool sheet folded by the updraft. Track it back to the instant it
// left the nozzle. At filament widths near a cell, repeatedly resampling
// concentration would turn it into a broad cloud before it reached the
// light. Evaluate both shutter endpoints directly in material coordinates.
float ash_trail(constant FireBox &s,float3 uv) {
    float4 trail=s.trail;
    float elapsed=s.clock.x-trail.x;
    if (trail.w<=0 || elapsed<=0) return 0;
    if (s.streams.w>0) return vent_trail(s,uv,elapsed);
    float3 p=s.lo.xyz+uv*s.span.xyz-s.tip.xyz;
    float h=s.chemistry.x;
    float z=p.y/h;
    if (z<=0 || z>=1 || s.jet.y<=0.f) return 0;
    float travel=z*(1+.33f*z)*h/s.jet.y;
    float born=(elapsed-travel)/trail.y;
    if (born<=0 || born>=1) return 0;
    float2 x=p.xz-travel*s.jet.xz;
    float envelope=smoothstep(0.f,.22f,z);
    float bend=h*(.037f+.134f*z)*envelope;
    float breadth=trail.z*(1.07f+2.91f*z+4.19f*z*z);
    if (length(x)>bend+3.5f*breadth) return 0;
    // Shear the sheet by a pair of eddies moving up the column. Clock
    // the finer eddy by particle age; the large roll trails behind it.
    float up=elapsed*s.jet.y/h;
    float seed=fract(.618034f*s.chemistry.w);
    float3 path=float3(4.2f*seed,3.76f*z-.92f*up,1.17f*z);
    float drift=local_noise(path)-.5f;
    float tangle=local_noise(path.zxy*3.12f+drift)-.5f;
    float phase=8.63f*z*(1+.253f*z)-2.019f*up+2.77f+6.2831853f*seed;
    phase+=1.29f*drift+.417f*tangle;
    x-=bend*float2(sin(phase+.29f*sin(1.86f*phase+.52f)),.48f*cos(.91f*phase));
    float r2=dot(x,x)/(breadth*breadth);
    if (r2>10) return 0;
    // Invert the cross-section's roll. Concentration stays high where
    // two folds overlap, but the space between them is clear.
    float roll=smoothstep(.08f,.85f,z)*(4.71f+1.21f*sin(phase*.71f));
    float angle=.784f*phase+roll*exp(-.69f*r2);
    float2 axis=float2(cos(angle),sin(angle));
    float3 material=float3(x/trail.z,(elapsed-travel)*s.jet.y/trail.z);
    float billow=local_noise(.203f*material)-.5f;
    float fine=local_noise(.511f*material+1.64f*billow)-.5f;
    float along=dot(axis,x)/breadth;
    float across=dot(float2(-axis.y,axis.x),x)/trail.z;
    float curve=.47f*sin(phase+2.64f*along)+(.48f+1.83f*z)*billow+.62f*z*fine;
    float fold=(across-curve)/(.534f+.301f*z);
    float split=smoothstep(.17f,.62f,z);
    float wisp=(across+curve-2.37f*split)/.73f;
    float sheet=exp(-along*along)*(exp(-fold*fold)+.47f*split*exp(-wisp*wisp));
    float gauze=.063f*exp(-.52f*r2);
    float dose=smoothstep(0.f,.18f,born)*(1-smoothstep(.48f,1.f,born));
    float fade=smoothstep(0.f,.024f,z)*(1-smoothstep(.59f,1.f,z));
    return trail.w*dose*fade*(sheet+gauze)*saturate(.82f+.65f*billow+.58f*fine);
}
kernel void refine_fire(constant FireBox &s [[buffer(0)]],Grid u0 [[texture(0)]],Grid u1 [[texture(1)]],
                        Grid q0 [[texture(2)]],Grid q1 [[texture(3)]],Output image [[texture(4)]],
                        Grid a0 [[texture(5)]],Grid b0 [[texture(6)]],Grid a1 [[texture(7)]],Grid b1 [[texture(8)]],
                        uint3 i [[thread_position_in_grid]]) {
    float3 uv=(float3(i)+.5f)/(2*s.grid.xyz);
    float4 gas=mix(field(q0,uv),field(q1,uv),s.clock.y);
    uint3 dst=i+uint3(0,0,uint(2*s.grid.z*s.clock.z));
    float ash=ash_trail(s,uv);
    if (gas.y+gas.z<.00012f) { image.write(half4(0,0,0,half(min(ash,65000.f))),dst); return; }
    // Break up the reconstructed sheet below grid scale in the advected
    // frame. The perturbation is bounded in cells, including on a regrid.
    float phase=s.clock.x/s.grid.w;
    uint step=uint(ceil(phase))%24;
    float w=.5f-.5f*cos(phase*(6.28318530718f/24));
    float3 a=rest_mix(a0,a1,uv,s.clock.y,step==0);
    float3 b=rest_mix(b0,b1,uv,s.clock.y,step==12);
    float scale=s.grid.y/s.span.y;
    float3 p=(uv*s.span.xyz+s.lo.xyz)*scale+.267f*float(uint(s.chemistry.w)%257u);
    float4 detail=mix(flame_detail(p+b*scale+29.375f),flame_detail(p+a*scale),w);
    float3 jitter=detail.xyz;
    float eddy=detail.w;
    float3 warped=clamp(uv+s.jet.w*(2.414f*jitter+.929f*eddy)/s.grid.xyz,0.f,1.f);
    float4 curl=mix(field(q0,warped),field(q1,warped),s.clock.y);
    // The sub-cell warp wrinkles the luminous skin. Keep the hot soot
    // continuum on the transported field: a fold cannot switch off a
    // small burner when the two rest maps trade places.
    float heat0=mix(field(u0,uv).w,field(u1,uv).w,s.clock.y);
    float fuel=gas.z*gas.z;
    float4 transport=gas;
    gas=mix(gas,curl,.896f);
    float heat=(s.span.w!=1.f || s.streams.x<=0) ? mix(field(u0,warped).w,field(u1,warped).w,s.clock.y) : 0.f;
    float3 emission=float3(0.f);
    float absorption=0.f;
    if (s.span.w!=1.f) {
        float3 glow=carbon(saturate(.306f+.396f*heat0+.226f*transport.z))*(2.47f*fuel);
        // Mixture at the reaction front. Hot, fuel-rich cores and the cold
        // air outside are both transparent. The luminous sheet sits between.
        float phi=saturate(.894f*gas.x+.428f*gas.w+.421f*gas.z+.248f*s.jet.w*eddy);
        float r=2*phi-1;
        float band=1-r*r;
        float reaction=gas.z*band*band;
        float flame=smoothstep(.051f,.427f,reaction)*(.194f+1.16f*reaction);
        float theta=saturate(.223f+.412f*heat+.302f*gas.z+.271f*s.jet.w*eddy);
        emission=s.power.xyz*(carbon(theta)*(14.9f*flame)+glow);
        absorption=gas.y*s.chemistry.y+.748f*flame;
    }
    // Model luminous soot as a thin mixing sheet on the hot side of
    // ambient oxygen. Use the advected rest fields for subcell erosion,
    // never ray space noise. Starved folds cast their own shadows.
    if (s.span.w>0) {
        float3 ra=p+a*scale,rb=p+b*scale+29.375f;
        float3 lift=jitter*1.84f+.77f*eddy;
        float ridge=mix(local_noise(rb*.089f+lift),local_noise(ra*.089f+lift),w)-.5f;
        float filigree=mix(local_noise(rb*.411f+1.811f*lift),local_noise(ra*.411f+1.811f*lift),w)-.5f;
        float n=mix(local_noise(rb*.262f+2.433f*lift),local_noise(ra*.262f+2.433f*lift),w)-.5f;
        float fold=ridge*1.09f+eddy*.923f+filigree*.718f+.511f*n;
        float3 burn;
        float charSmoke, surface;
        if (s.streams.x>0) {
            // A fold can wrinkle the sheet, but it cannot move the source
            // of the reaction. Gradients are centred on the unwarped,
            // time-interpolated field, measured across one simulation cell.
            float3 h=.5f/s.grid.xyz;
            float3 dx=float3(h.x,0,0),dy=float3(0,h.y,0),dz=float3(0,0,h.z);
            float3 edge=float3(
                rate_at(q0,q1,uv+dx,s.clock.y)-rate_at(q0,q1,uv-dx,s.clock.y),
                rate_at(q0,q1,uv+dy,s.clock.y)-rate_at(q0,q1,uv-dy,s.clock.y),
                rate_at(q0,q1,uv+dz,s.clock.y)-rate_at(q0,q1,uv-dz,s.clock.y));
            float release=transport.z;
            float oxygen=1-saturate(transport.w);
            float grade=smoothstep(.045f,.273f,length(edge));
            float exposed=smoothstep(-.259f,.241f,fold);
            float contact=1-smoothstep(.043f,.155f,s.clock.x);
            float rich=saturate(1.38f*transport.x+.46f*transport.w);
            float crest=release+.265f*transport.x-.52f*transport.w;
            float seam=crest-.51f+.197f*fold+.092f*n;
            float sheet=exp(-116.f*seam*seam)*(.241f+.921f*grade);
            float fresh=smoothstep(.113f,.491f,release)*smoothstep(.069f,.355f,heat0);
            float quench=1-smoothstep(.311f,.782f,transport.y*(1.081f-.604f*exposed));
            float coat=grade*release*oxygen*(1.f-.65f*rich);
            float tracer=(.12f+3.38f*exposed)*sheet+coat*(.167f+.541f*exposed);
            float mist=(.029f+.119f*exposed)*release*(1-.893f*rich);
            float colour=saturate(.589f+.19f*heat0+.143f*release+.266f*fold+.108f*ridge+.129f*contact);
            // Colour temperature and luminous area fall separately. Cool
            // soot scatters skylight, it never becomes a red illuminant.
            float inv=1.f/mix(1170.f,2945.f,colour);
            float3 hue=exp(23587.f*(1.f/2945.f-inv))*
                       float3(1.f,2.024f*exp(-3757.f*inv),4.12f*exp(-9320.f*inv));
            float power=(tracer+mist)*fresh*(.278f+.722f*release)*quench;
            burn=hue*power*(.974f+4.097f*contact)+carbon(.83f)*fresh*release*.017f*exposed;
            charSmoke=mix(transport.y,gas.y,.414f)*s.chemistry.y*mix(1.621f,.647f,exposed)+
                      (1.64f-.861f*contact)*release*rich;
            surface=sheet*fresh;
        } else {
            float mixture=gas.z+.312f*gas.x-.579f*gas.w+fold*.32f+.129f*n;
            float t=(mixture-.321f)*13.37f;
            surface=exp(-t*t)*smoothstep(.033f,.169f,gas.z);
            float exposed=smoothstep(-.28f,.261f,fold);
            // Fine luminous filaments in an orange veil. Soot-rich volumes
            // are chiefly absorbers, brightest around their entraining skin.
            float intensity=saturate(.122f+.361f*heat+.385f*gas.z+.361f*fold);
            float veil=pow(saturate(gas.z*2.186f),2.f);
            float layer=(.027f+.189f*exposed)*fuel+surface*(.082f+6.485f*exposed);
            // Outside a reaction front, light the ash as ash. Keep the
            // blackbody hue on hot sheets and let their *area* die down
            // before the last cool, optically thin fuel turns solid red.
            float hotMask=smoothstep(.075f,.371f,gas.z+.131f*heat);
            float3 flameHue=carbon(.344f+.656f*intensity);
            burn=flameHue*layer*hotMask+.0131f*veil*float3(1,.265f,.021f)*exposed*hotMask;
            charSmoke=gas.y*s.chemistry.y*mix(1.618f,.592f,exposed);
        }
        emission=(s.span.w==1.f) ? s.power.xyz*burn : mix(emission,s.power.xyz*burn,s.span.w);
        absorption=(s.span.w==1.f) ? charSmoke+.721f*surface : mix(absorption,charSmoke+.721f*surface,s.span.w);
    }
    float invEm=s.sky.w>1.f ? 1.f/s.sky.w : 1.f;
    image.write(half4(min(float4(emission*invEm,absorption+ash),65000.f)),dst);
}

// Compress 8³ luminous subcells into one power-weighted representative.
// Threadgroup reductions use the same binary tree on every device.
kernel void cluster_fire(constant FireBox &s [[buffer(0)]],device CoalLight *lights [[buffer(1)]],
                         Grid image [[texture(0)]],uint3 group [[threadgroup_position_in_grid]],
                         uint3 local [[thread_position_in_threadgroup]],uint lane [[thread_index_in_threadgroup]]) {
    threadgroup float4 sum[64], moment[64];
    float3 energy=0, pos=0;
    float weight=0;
    uint3 first=group*8+local*2;
    for (uint j=0;j<8;++j) {
        uint3 i=first+uint3(j&1,(j>>1)&1,j>>2);
        float3 q=(voxel(image,i).xyz+voxel(image,i+uint3(0,0,uint(s.grid.z*2))).xyz)*.5f;
        float intensity=dot(q,float3(1));
        weight+=intensity;
        energy+=q;
        pos+=intensity*(float3(i)+.5f);
    }
    sum[lane]=float4(energy,0);
    moment[lane]=float4(pos,weight);
    for (uint step=32;step>0;step>>=1) {
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (lane<step) { sum[lane]+=sum[lane+step]; moment[lane]+=moment[lane+step]; }
    }
    if (lane) return;
    uint3 n=uint3(s.grid.xyz)/4;
    uint id=(group.z*n.y+group.y)*n.x+group.x;
    float3 dx=s.span.xyz/(2*s.grid.xyz);
    float3 xyz=s.lo.xyz+dx*moment[0].xyz/max(1e-14f,moment[0].w);
    float emScale=s.sky.w>1.f ? s.sky.w : 1.f;
    float3 power=sum[0].xyz*(dx.x*dx.y*dx.z*emScale);
    lights[id]=CoalLight{float4(xyz,5.6f*dot(dx,dx)),float4(power,dot(power,float3(1)))};
}
// Deterministic single-threadgroup chunked inclusive prefix scan (0 extra buffers).
// Each thread reduces and writes a disjoint contiguous block; scanning the <= 256
// block totals in order keeps sums[k+1] == sums[k] + localSum_k and avoids
// cross-chunk 1-ULP inversions while improving accuracy over a serial scan.
kernel void prefix_fire(constant FireBox &s [[buffer(0)]],device CoalLight *lights [[buffer(1)]],
                        uint tid [[thread_index_in_threadgroup]],uint tg [[threads_per_threadgroup]]) {
    uint3 n=uint3(s.grid.xyz)/4;
    uint total=n.x*n.y*n.z;
    if (total==0u) return;
    constexpr uint kMax=256u;
    threadgroup float sums[kMax+1u];
    uint tcount=min(tg,kMax);
    uint chunk=(total+tcount-1u)/tcount;
    uint lo=min(tid*chunk,total), hi=min(lo+chunk,total);
    float localSum=0.f;
    for (uint j=lo;j<hi;++j) {
        float w=lights[j].power.w;
        localSum+=(w>0.f) ? w : 0.f;
    }
    if (tid<tcount) sums[tid]=localSum;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid==0u) {
        float acc=0.f;
        for (uint k=0u;k<tcount;++k) { float v=sums[k]; sums[k]=acc; acc+=v; }
        sums[tcount]=acc;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (lo>=hi) return;
    float base=sums[tid], nextBase=sums[tid+1u], run=0.f, prev=base;
    for (uint j=lo;j<hi;++j) {
        float w=lights[j].power.w;
        run+=(w>0.f) ? w : 0.f;
        float v=clamp(base+run,prev,nextBase);
        lights[j].power.w=v;
        prev=v;
    }
}
// Collapse by position, not rank in the CDF. With only a few quantiles
// the entire smoke column used to blink whenever an importance sample
// changed branches. The coarse lights conserve power and first moment.
uint3 smoke_tiles(uint3 size) { return (size+5u)/6u; }
kernel void gather_fire(constant FireBox &s [[buffer(0)]],device CoalLight *lights [[buffer(1)]],
                        uint3 i [[thread_position_in_grid]]) {
    uint3 size=uint3(s.grid.xyz)/4;
    uint3 coarse=smoke_tiles(size);
    uint3 lo=i*6,hi=min(size,lo+6u);
    float3 rgb=0,moment=0;
    float radius2=0;
    for (uint k=lo.z;k<hi.z;++k)
        for (uint j=lo.y;j<hi.y;++j)
            for (uint h=lo.x;h<hi.x;++h) {
                CoalLight q=lights[(k*size.y+j)*size.x+h];
                float w=dot(q.power.xyz,float3(1));
                rgb+=q.power.xyz;
                moment+=q.center.xyz*w;
                radius2+=w*(q.center.w+dot(q.center.xyz,q.center.xyz));
            }
    float total=dot(rgb,float3(1));
    float3 center=moment/max(1e-12f,total);
    radius2=max(0.f,radius2/max(1e-12f,total)-dot(center,center));
    uint addr=size.x*size.y*size.z+(i.z*coarse.y+i.y)*coarse.x+i.x;
    lights[addr]=CoalLight{float4(center,radius2),float4(rgb,total)};
}
float smoke_t(Grid gas,constant FireBox &s,float3 uv,float3 delta) {
    float value=0;
    for (uint j=0;j<7;++j) {
        float3 p=uv+delta/s.span.xyz*((float(j)+.5f)/7);
        if (all(p>0) && all(p<1)) value+=field(gas,p).y;
    }
    return exp(-value*(s.chemistry.y/7)*length(delta));
}
// Direct light sees the plume's own optical depth. Take short steps near
// the receiving point, where a pencil jet can be only two cells across.
// The other half of this texture is the opening instant of the shutter.
float vent_t(Grid image,constant FireBox &s,float3 uv,float3 d) {
    float dist=length(d);
    float stop=min(dist,19.f*s.trail.z);
    float3 axis=d*(stop/max(.0001f,dist))/s.span.xyz;
    float depth=0;
    for (uint i=0;i<8;++i) {
        float k=(i+.5f)*.125f;
        float3 p=uv+axis*(k*k);
        if (all(p>0) && all(p<1))
            depth+=field(image,float3(p.xy,.5f+.5f*p.z)).w*(k*.25f);
    }
    return exp(-depth*stop);
}
// Directional shaping factor shared by illuminate_fire (SingleScatter),
// ae_direct_l01 (MipCone/MipSH/Hybrid residual), and ae_r5_init (NeumannP1).
// `outgoing` is unit-length from the lamp toward the receiving smoke voxel.
inline float plume_lamp_beam(FireLight q,device const Object &o,float3 outgoing,
                             device const MapBank &bank) {
    float area=q.center.w;
    float mu=dot(q.axis.xyz,outgoing);
    if (area<0.f) {
        float beam=q.axis.w<0.f ? 1.f : smoothstep(q.axis.w,q.flux.w,mu);
        if (beam>0.f && o.lamp.y>0.f) beam*=point_ies_gain(o,outgoing,bank);
        return beam;
    }
    if (o.finish.w==5.f) return spot_beam_gain(o,outgoing,bank)*max(mu,0.f);
    if (o.finish.w==4.f) return 1.f; // spherical star emitter
    return q.axis.w<-1.5f ? max(mu,0.f) : abs(mu);
}

// A changing blue discharge can cross a steady white practical in one
// exposure. Both illuminate the smoke, as do the finite lobes of the fire.
kernel void illuminate_fire(constant FireBox &s [[buffer(0)]],device const CoalLight *lights [[buffer(1)]],
                            device const Object *obj [[buffer(3)]],device const MapBank &bank [[buffer(6)]],
                            constant uint *lightObj [[buffer(7)]],
                            Grid gas0 [[texture(0)]],Grid gas1 [[texture(1)]],Grid body0 [[texture(2)]],
                            Grid body1 [[texture(3)]],Output glow [[texture(4)]],Grid image [[texture(5)]],
                            uint3 i [[thread_position_in_grid]]) {
    float soot=mix(voxel(gas0,i).y,voxel(gas1,i).y,s.clock.y)*s.chemistry.y;
    float burnt=mix(voxel(body0,i).y,voxel(body1,i).y,s.clock.y);
    float3 light=0;
    float3 uv=(float3(i)+.5f)/s.grid.xyz;
    float ash=ash_trail(s,uv);
    if (soot+ash>.00035f) {
        float3 p=s.lo.xyz+uv*s.span.xyz;
        float sky=smoke_t(gas1,s,uv,float3(0,s.span.y*(1-uv.y),0));
        light=s.sky.xyz*mix(.22f+.27f*sky,.189f+.741f*sky,s.span.w);
        for (uint j=0;j<8;++j) {
            FireLight q=s.lights[j];
            if (!q.center.w) break;
            float3 d=q.center.xyz-p;
            float area=q.center.w;
            float3 outgoing=-d*rsqrt(max(dot(d,d),1e-9f));
            float beam=plume_lamp_beam(q,obj[lightObj[j]],outgoing,bank);
            if (beam>0) {
                float vis=s.streams.w>0 ? vent_t(image,s,uv,d) : smoke_t(gas1,s,uv,d);
                float kScat=mix(.0194f,.0337f,s.span.w);
                if (s.ext.look2.z>0.f && vis>0.f) {
                    float bw=.5f*clamp(12.566371f*kScat,0.f,.99f);
                    float v1=sqrt(vis),v2=sqrt(v1),v3=sqrt(v2);
                    vis+=min(s.ext.look2.z,2.f)*(bw*v1+(bw*bw)*v2+(bw*bw*bw)*v3);
                }
                float gain=area<0 ? beam/(dot(d,d)-area) : area*beam/(dot(d,d)+area);
                light+=q.flux.xyz*gain*vis*kScat;
            }
        }
        float fsScale=s.ext.look3.w;
        if (fsScale>0.f) {
            uint3 size=uint3(s.grid.xyz)/4,tiles=smoke_tiles(size);
            uint begin=size.x*size.y*size.z;
            float fsTight=s.ext.look4.x;
            float3 fill=0;
            for (uint j=0;j<tiles.x*tiles.y*tiles.z;++j) {
                CoalLight src=lights[begin+j];
                if (src.power.w<1e-7f) continue;
                float3 d=src.center.xyz-p;
                float vis=smoke_t(gas1,s,uv,d);
                if (fsTight!=1.f) vis=powr(max(vis,0.f),fsTight);
                fill+=src.power.xyz*(vis/(dot(d,d)+src.center.w+.0051f));
            }
            if (fsScale!=1.f) fill*=fsScale;
            light+=fill*(mix(.109f,.035f,s.span.w)/12.566371f);
        }
        // Pale ash scatters a larger fraction of incident light than
        // black soot. Keep it out of the emissive importance table.
        float3 tint=s.streams.w>0 ? float3(.96f,.97f,.98f) : float3(.77f,.85f,.93f);
        float3 pale=tint/(12.566371f*mix(.0194f,.0337f,s.span.w));
        light*=soot+ash*pale;
    }
    float invEm=s.sky.w>1.f ? 1.f/s.sky.w : 1.f;
    glow.write(half4(min(float4(light*invEm,burnt),65000.f)),i);
}
// Energy-preserving linear blend of two periodic Plume3D loop branches
// (weights (1 - w, w) from bs_plume_loop_sample's raised-cosine window).
kernel void blend_fire(constant float &w [[buffer(0)]],constant uint &zOff [[buffer(1)]],
                       Grid a [[texture(0)]],Grid b [[texture(1)]],Output out [[texture(2)]],
                       uint3 i [[thread_position_in_grid]]) {
    if (i.x>=a.get_width() || i.y>=a.get_height() || i.z>=a.get_depth()) return;
    out.write(half4(mix(float4(a.read(i)),float4(b.read(i)),w)),uint3(i.x,i.y,i.z+zOff));
}
