// Coordinates in the co-rotating stellar frame. The field, continuum
// granulation and prominence footpoints use the same sidereal time.
float3 solar_frame(float3 p, float t) {
    float a=.0047f*t;
    return float3(p.x*cos(a)-p.z*sin(a),p.y,p.x*sin(a)+p.z*cos(a));
}

// A second, fainter stellar population and its dust screen. Both live on
// inertial unit directions. Plate scale changes the stellar PSF, not the sky.
float3 galaxy(float3 d,float pitch) {
    float3 e=normalize(float3(.382f,.924f,.0089f));
    float3 q=d*88;
    float cloud=plasma_noise(q);
    float wisp=plasma_noise(3.3f*q+1.5f*cloud);
    float knot=plasma_noise(11*q+.9f*wisp);
    float dust=plasma_noise(38*q+.65f*knot);
    float depth=.42f*cloud+.31f*wisp+.18f*knot+.09f*dust;
    float latitude=dot(e,d)+.009f*(cloud-.5f)+.002f*(wisp-.5f);
    float lane=exp(-sq(latitude/.0098f));
    float absorber=smoothstep(.31f,.66f,depth)*exp(-sq((latitude+.0014f)/.0043f));
    float3 mist=mix(float3(.41f,.54f,.88f),float3(1,.77f,.565f),wisp);
    mist*=.018f*lane*(.36f+1.85f*sq(depth))*(1-.93f*absorber);
    float2 uv=935*d.xy;
    int2 tile=int2(floor(uv));
    uint k=hash32(uint(tile.x)*1733u+uint(tile.y)*0xa511e9b3u);
    float2 offset=.16f+.68f*float2(uniform01(k+3),uniform01(k+13));
    float2 delta=(fract(uv)-offset)/max(1e-6f,935*pitch);
    float v=dot(delta,delta);
    float3 tint=mix(float3(.45f,.6f,1),float3(1,.61f,.34f),uniform01(k+119));
    float brightness=pow(uniform01(k+1),32.f)*(.038f+.18f*lane)*(1-.86f*absorber);
    return mist+tint*brightness*exp(-1.47f*v);
}

// Unresolved sources on an inertial celestial sphere. Gaussian PSFs use an
// angular pixel pitch; neither the occulting object nor screen UVs enter here.
float3 stellar_sky(float3 d,float pitch,float activity) {
    float3 a=abs(d);
    float3 f=a.x>max(a.y,a.z) ? d.yzx : a.y>a.z ? d.zxy : d;
    float2 uv=255*f.xy/abs(f.z);
    int2 tile=int2(floor(uv));
    uint key=hash32(uint(tile.x)+1733u*uint(tile.y)+(f.z>0 ? 811u:0u));
    float2 offset=.12f+.76f*float2(uniform01(key),uniform01(key+23));
    float2 q=(fract(uv)-offset)/max(1e-7f,255*pitch);
    float magnitude=uniform01(key+61);
    float3 colour=mix(float3(.58f,.72f,1),float3(1,.82f,.62f),uniform01(key+357));
    float r=dot(q,q);
    float3 sky=colour*exp(-r*1.43f)*pow(magnitude,12.f);
    if (activity>0) {
        float3 hot=mix(float3(.42f,.59f,1),float3(1,.623f,.34f),uniform01(key+357));
        float psf=exp(-r*1.02f)+.042f*exp(-r*.14f);
        sky=mix(sky,galaxy(d,pitch)+hot*psf*pow(magnitude,16.f),activity);
    }
    return sky;
}

// A toroidal flux tube rooted in the photosphere. The loop plane is tilted
// about its local radius; two strands shear apart near the apex.
float filament(float3 p,float3 foot,float height,float lean,float width) {
    float3 centre=normalize(foot);
    float h=dot(p,centre)-1;
    if (h<0 || h>height+4*width) return 0;
    float3 x=normalize(cross(float3(0,0,1),centre));
    float3 b=cross(centre,x);
    float u=dot(p,x), v=dot(p,b);
    float across=u*lean+v;
    float bend=u-(.35f+lean)*h+.009f*(plasma_noise(63*p)-.5f);
    float dr=length(float2(bend*(1.49f+.52f*lean),h))-height+.016f*(plasma_noise(47*p)-.5f);
    float core=exp(-sq(dr/width)-sq(across/(3*width)));
    float veil=exp(-sq((dr+2.9f*width)/(1.3f*width))-sq((across-width)/(5*width)));
    return (core+.46f*veil)*(.02f+2.3f*sq(plasma_noise(p*157)));
}

float hydrogen_line(float3 p,float h) {
    float strands=plasma_noise(183*p)+.33f*plasma_noise(478*p);
    float chromosphere=exp(-h/(.0028f+.0016f*strands))*(1+3*sq(strands));
    float loops=filament(p,float3(.906f,.422f,.048f),.046f,.39f,.0028f)
               +filament(p,float3(.349f,.937f,-.04f),.095f,-.27f,.0032f)
               +filament(p,float3(.420f,.907f,-.025f),.050f,.16f,.0021f)
               +filament(p,float3(-.967f,.253f,.025f),.101f,-.47f,.0030f)
               +filament(p,float3(-.246f,-.969f,.054f),.082f,.32f,.0025f)
               +filament(p,float3(.783f,-.622f,-.025f),.067f,.18f,.0021f);
    return 16*chromosphere+119*loops;
}

// Local emissivity, per stellar radius. Open field lines spread out above
// the polar caps; near the magnetic equator a folded sheet pinches to a
// streamer stalk. Texture rides the 3D magnetic footpoint, not a polar angle.
float3 emissivity(float3 p,float3 rd,float3 coefficients) {
    float inv=rsqrt(max(1.f,dot(p,p)));
    float r=1/inv,h=r-1;
    float3 n=p*inv;
    float3 pole=normalize(float3(-.251f,.959f,.13f));
    float mu=dot(pole,n);
    float sheet=mu+.17f*n.x*n.z+.068f*(2*sq(n.z)-1);
    float breadth=.043f+.42f*exp(-h*3.7f);
    float helmet=exp(-sq(sheet/breadth));
    float3 perp=n-mu*pole;
    float3 field=normalize(n+.33f*(1-inv)*mu*perp+.053f*(1-inv)*cross(pole,n));
    float3 foot=field+.029f*(plasma_noise(6*field)-.5f)*pole;
    foot.z*=.40f+.18f*mu*mu;
    float plume=plasma_noise(8.1f*foot);
    float wisps=plasma_noise(29*foot+.62f*plume);
    float silk=plasma_noise(104*foot+.8f*wisps);
    float structure=.09f+3.76f*pow(.44f*plume+.31f*wisps+.25f*silk,3.f);
    float wind=(.16f+1.35f*helmet+.29f*sq(1-mu*mu))*structure;
    float ct=dot(rd,n);
    float thomson=.75f*(1+ct*ct);
    float dilution=inv*inv;
    float electrons=pow(inv,3.5f)*wind;
    float closed=9.f*pow(inv,28.f)*(.32f+.86f*structure);
    float k=coefficients.x*thomson*dilution*(electrons+closed);
    // The broad dust sheet has a much larger scale height and a forward
    // scattering lobe. Its warmer light outlives the inner pearl-white K layer.
    float dust=coefficients.y*pow(inv,3.1f)*(.08f+wind)*(.46f+1.6f*sq(.5f-.5f*ct));
    float line=h<.12f ? coefficients.z*hydrogen_line(p,h) : 0.f;
    return (float3(.94f,1,1.083f)*k + float3(1,.012f,.036f)*dust
            +float3(1,.002f,.014f)*line)*(1-smoothstep(3.4f,5.5f,r));
}

// Follow two sheared families of flux tubes through the magnetic equator.
// Flux crowds towards a folded current sheet at large radii. The small
// axial derivative keeps strands coherent along a sheet, without losing
// the crossings in the foreground and background columns.
float3 magnetic_emissivity(float3 p,float3 rd,float3 c) {
    float inv=rsqrt(max(1.f,dot(p,p)));
    float r=1/inv, h=r-1, free=1-inv;
    float3 n=p*inv;
    float ct=dot(rd,n);
    float3 b=float3(.967f*p.x+.255f*p.y,.967f*p.y-.255f*p.x,p.z);
    float2 u=b.xy*rsqrt(max(1e-5f,dot(b.xy,b.xy)));
    float warp=.068f*b.z*inv+.037f*u.x;
    float mu=u.y+warp;
    float sheet=mu-.145f*u.x*n.z+.057f*sq(n.z);
    float cusp=exp(-sq(sheet/(.052f+.46f*exp(-2.5f*h))));
    float fan=exp(-sq((mu+.33f*u.x-.13f*n.z)/(.036f+.25f*inv)));
    float pole=abs(u.y);
    // Project magnetic longitude into the two tangent sheets. Central
    // plumes bow away from a polar hole; high ones pull into long needles.
    float stretch=1+.94f*free*(1-pole);
    float sweep=free*u.x*(.18f-.39f*u.y*u.y);
    float2 tangent=float2(-u.y,u.x);
    float2 v=float2(u.x,u.y*stretch);
    float2 base=v*rsqrt(max(1e-32f,dot(v,v)))+tangent*sweep;
    float3 root=float3(base,.074f*b.z*inv);
    float weather=plasma_noise(root*6.7f);
    float tide=plasma_noise(root*17.f+weather);
    float3 foot=root+float3(tangent,0)*(.069f*(weather-.5f)+.019f*(tide-.5f));
    float tilt=sin(8.f*h+15.f*weather+1.3f*b.z);
    float3 strand=foot+float3(tangent,0)*(.012f*tilt+.013f*n.z);
    float ropes=plasma_noise(57*strand+.22f*tide);
    float threads=plasma_noise(217*strand+.54f*ropes);
    float3 other=root-float3(tangent,0)*(.069f*free+.017f*tilt);
    float curl=plasma_noise(96*other+.8f*weather);
    float silk=plasma_noise(343*other+.45f*curl);
    float broad=.13f+3.28f*sq(.59f*weather+.41f*tide);
    float braid=.09f+2.78f*sq(.53f*ropes+.47f*threads)+1.54f*sq(.7f*curl+.3f*silk);
    float flux=broad*braid;
    float polar=.17f+.33f*pole+.26f*sq(1-pole);
    // A thin wind sheet from the active belt. The surface label of a
    // streamline is constant along its flaring arc. Two shears transport
    // filaments from neighbouring footpoints across one another.
    float height=max(0.f,length(b.xy)-1.f);
    float pinch=1-exp(-1.56f*height);
    float spine=u.y+u.x*(.034f-.095f*pinch)+.0023f*b.z;
    float label=spine*(1+.98f*pinch)+.029f*pinch*sin(24*spine+3.8f*height+b.z*.6f);
    float loop=spine-.12f*u.x*pinch;
    float seat=exp(-sq(1.13f*label))*(.68f+.52f*sq(sin(4.36f*label+u.x*1.46f)));
    float3 uvw=float3(label,1.68f*u.x+.31f*height,.21f*b.z);
    float clump=plasma_noise(uvw*float3(15,1,1));
    float veil=plasma_noise(uvw*float3(79,2,2)+.47f*clump);
    float fibre=plasma_noise(uvw*float3(281,3,3)+.43f*veil);
    float helix=plasma_noise(float3(loop*172,1.7f*u.x+height,b.z*.37f)+.31f*clump);
    float fibres=sq(.2f+clump)*(.24f+2.4f*sq(veil)+4.9f*sq(sq(fibre))+1.5f*sq(helix));
    float streamer=seat*fibres*exp(-sq(.86f*b.z));
    float wind=(.99f*polar+1.27f*cusp+.68f*fan)*flux+1.42f*streamer;
    float closed=8.1f*pow(inv,28.f)*(.29f+.43f*braid);
    float thomson=.75f*(1+ct*ct);
    float k=c.x*thomson*(closed+pow(inv,4.72f)*wind);
    float f=c.y*pow(inv,3.02f)*(.16f+.87f*wind)*(.49f+1.45f*sq(.5f-.5f*ct));
    float line=0;
    if (h<.15f) {
        float loops=filament(p,float3(-.958f,.288f,.044f),.138f,-.38f,.0022f)
                   +filament(p,float3(.398f,.919f,-.02f),.083f,-.21f,.0026f)
                   +filament(p,float3(-.285f,-.959f,.038f),.069f,.51f,.0021f)
                   +filament(p,float3(.829f,-.559f,-.051f),.091f,-.26f,.0021f);
        line=c.z*(hydrogen_line(p,h)+126*loops);
    }
    float3 pearl=mix(float3(.76f,.948f,1.27f),float3(.98f,1.028f,1.037f),tide);
    float3 red=float3(1,.007f,.034f)*(f*(.18f+1.32f*free*free+1.15f*sq(helix))+line);
    return (pearl*k+red)*(1-smoothstep(3.4f,5.5f,r));
}

// Attenuate a connection to the photosphere in the same rotating,
// truncated cloud as the emitted column. An observer in the cloud
// starts at the eye, never at the outer sphere behind the camera.
float photosphere_T(device const Object &star,constant Camera &cam,float3 origin,float3 dir,
                    float dist,uint2 seed) {
    if (!has_medium || star.optic.w==0) return 1;
    float3 o=(origin-star.origin.xyz)/star.x.x;
    float mid=-dot(o,dir);
    float3 impact=o+mid*dir;
    float extent=sqrt(max(0.f,5.5f*5.5f-dot(impact,impact)));
    float lo=max(-mid,-extent), hi=min(dist/star.x.x-mid,extent);
    if (lo>=hi) return 1;
    float3 p=solar_frame(impact,star.base.z), d=solar_frame(dir,star.base.z);
    return comb_transmission<true>(cam,p+lo*d,(hi-lo)*d,(hi-lo)*star.optic.w,8,seed);
}

// Integrate only the actual primary segment, clipped by the nearest BVH hit
// (also when it lies *inside* the plasma). Split the quadrature across the
// subpixel rays. asinh puts the finest steps near closest approach. The
// Jacobian converts each step back to path length in stellar radii.
// Keep the camera moments outside the plasma march's live state. Inlining this
// loop into trace_paths can drop individual color channels on a whole SIMD
// group on Apple M5 (matching path() in pathtrace_msl_transport.metal.inc).
__attribute__((noinline)) float3 coronal_radiance(device const Object &star,constant Camera &cam,ray eye,float limit,uint s,uint strata,uint seed,uint shard,
    uint stride,AirSegment air) {
    float R=star.x.x;
    float3 o=(eye.origin-star.origin.xyz)/R;
    float mid=-dot(o,eye.direction);
    float3 impact=o+mid*eye.direction;
    float b2=dot(impact,impact);
    float extent=sqrt(max(0.f,5.5f*5.5f-b2));
    float lo=max(-mid,-extent), hi=min(limit/R-mid,extent);
    if (lo>=hi) return 0;
    float3 p=solar_frame(impact,star.base.z), d=solar_frame(eye.direction,star.base.z);
    float width=.045f+min(1.9f,1.5f*abs(b2-1));
    float start=asinh(lo/width), end=asinh(hi/width);
    uint budget=b2<1.27f ? 144u : (b2<3.f ? 80u : 48u);
    float activity=star.finish.y;
    if (activity>0) budget=b2<1.39f ? 192u : (b2<3.f ? 48u : 28u);
    uint steps=(budget+strata-1)/strata;
    float dx=(end-start)/steps;
    float3 scatter=0;
    [[unroll(1)]] for (uint j=shard;j<steps;j+=stride) {
        float x=start+dx*(j+(s+.5f)/strata);
        float z=width*sinh(x);
        float3 q=p+z*d;
        float3 colour=activity>=1.f ? magnetic_emissivity(q,d,star.cone.xyz) : emissivity(q,d,star.cone.xyz);
        if (activity>0 && activity<1) colour=mix(colour,magnetic_emissivity(q,d,star.cone.xyz),activity);
        if (has_medium && star.optic.w>0)
            colour*=comb_transmission<true>(cam,p+lo*d,(z-lo)*d,(z-lo)*star.optic.w,8,uint2(hash32(seed+j)));
        // z is measured from closest approach in stellar radii.
        scatter+=colour*sqrt(width*width+z*z)*air_to(air,eye,max(0.f,(mid+z)*R));
    }
    return scatter*(dx*lum(star.emit.rgb)*star.base.x);
}
