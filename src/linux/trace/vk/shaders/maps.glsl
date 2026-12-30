// Each role owns a header and up to 15 mip rectangles. An interior
// bilinear tap takes one filtered fetch. Only repeat seams wrap manually.
vec4 texelAt(uint i) { return metadata[i]; }
uint mapHeader(float ref,bool color) { return 16u*(2u*((uint(ref)&4095u)-1u)+uint(color)); }
float wrapAxis(float x,uint mode) {
    if (mode==1u) return saturate(x);
    if (mode==2u) return 1.-abs(2.*fract(.5*x)-1.);
    return fract(x);
}
vec3 filtered(uint plane,vec2 uv,uvec2 mode) {
    vec4 rect=metadata[plane];
    vec2 n=rect.zw;
    vec2 pos=uv*n-.5;
    vec2 clamped=clamp(pos,vec2(0),n-1.);
    if ((pos.x==clamped.x || mode.x!=0u) && (pos.y==clamped.y || mode.y!=0u))
        return textureLod(atlas,rect.xy+clamped+.5,0.).xyz;
    ivec2 lo=ivec2(floor(pos)),hi=lo+1,size=ivec2(n);
    bvec2 repeatAxis=equal(mode,uvec2(0));
    ivec2 a=ivec2(rect.xy)+mix(clamp(lo,ivec2(0),size-1),(lo+size)%size,repeatAxis);
    ivec2 b=ivec2(rect.xy)+mix(clamp(hi,ivec2(0),size-1),hi%size,repeatAxis);
    vec2 f=fract(pos);
    return mix(mix(texelFetch(atlas,a,0),texelFetch(atlas,ivec2(b.x,a.y),0),f.x),
               mix(texelFetch(atlas,ivec2(a.x,b.y),0),texelFetch(atlas,b,0),f.x),f.y).xyz;
}
vec3 textureMap(float ref,bool color,vec2 uv,float lod) {
    uint header=mapHeader(ref,color);
    if (any(isnan(uv)) || any(isinf(uv))) return filtered(header+uint(metadata[header].z),vec2(0),uvec2(1));
    uint flags=uint(ref)>>12;
    uvec2 mode=uvec2(flags%3u,flags/3u);
    vec2 st=vec2(wrapAxis(uv.x,mode.x),wrapAxis(uv.y,mode.y));
    lod=clamp(lod,0.,metadata[header].z-1.);
    uint plane=header+1u+uint(lod);
    vec3 a=filtered(plane,st,mode);
    if (fract(lod)>0.) a=mix(a,filtered(plane+1u,st,mode),fract(lod));
    return a;
}

// Ray differentials, including the same anisotropy limit as pt_tex.
vec3 footprintMap(float ref,bool color,vec2 uv,vec2 dx,vec2 dy) {
    vec3 info=metadata[mapHeader(ref,color)].xyz;
    vec2 a=dx*info.xy,b=dy*info.xy;
    vec2 diag=a*a+b*b;
    float xy=a.x*a.y+b.x*b.y;
    float delta=.5*sqrt(sq(diag.x-diag.y)+4.*xy*xy);
    float mean=.5*(diag.x+diag.y);
    float major=sqrt(mean+delta);
    if (!(major<1.e30) || any(isnan(uv)) || any(isinf(uv)))
        return textureMap(ref,color,vec2(0),info.z-1.);
    float minor=max(max(1.,major/16.),sqrt(max(0.,mean-delta)));
    float lod=min(log2(minor),info.z-1.);
    vec2 dims=info.xy;
    vec2 dir=diag.x>diag.y ? vec2(mean+delta-diag.y,xy) : vec2(xy,mean+delta-diag.x);
    vec2 axis=dir*(major/(max(1.e-15,length(dir))*dims));
    int taps=int(clamp(ceil(major/minor-.05),1.,16.));
    if (lod==info.z-1.) taps=1;
    vec3 sum=vec3(0);
    for (int i=0;i<taps;i++)
        sum+=textureMap(ref,color,uv+axis*((float(i)+.5)/float(taps)-.5),lod);
    return sum/float(taps);
}

// World-space triplanar PBR sampling (mirrors src/linux/trace/mat_ext.h).
vec2 imageUv(vec2 uv,float scale) {
    return clamp(vec2(uv.x*scale,-uv.y*scale+1.),vec2(-1.e30),vec2(1.e30));
}
vec3 triWeights(vec3 n) {
    vec3 w=abs(n); w*=w; w*=w;
    float ws=w.x+w.y+w.z;
    return ws>1.e-12 ? w/ws : vec3(0,0,1);
}
float triKept(vec3 n) {
    vec3 w=triWeights(n);
    return (w.x>1.e-4 ? w.x : 0.)+(w.y>1.e-4 ? w.y : 0.)+(w.z>1.e-4 ? w.z : 0.);
}
float triLod(float ref,bool color,float scale,float pitch) {
    vec2 dims=metadata[mapHeader(ref,color)].xy;
    return max(0.,log2(max(pitch*scale*max(dims.x,dims.y),1.e-6)));
}
vec3 triMap(float ref,vec3 wp,vec3 n,float scale,float pitch,bool color) {
    vec3 w=triWeights(n);
    vec3 sg=vec3(n.x<0. ? -1. : 1.,n.y<0. ? -1. : 1.,n.z<0. ? -1. : 1.);
    float lod=triLod(ref,color,scale,pitch);
    vec3 acc=vec3(0);
    if (w.x>1.e-4) acc+=w.x*textureMap(ref,color,imageUv(vec2(-sg.x*wp.z,wp.y),scale),lod);
    if (w.y>1.e-4) acc+=w.y*textureMap(ref,color,imageUv(vec2(wp.x,-sg.y*wp.z),scale),lod);
    if (w.z>1.e-4) acc+=w.z*textureMap(ref,color,imageUv(vec2(sg.z*wp.x,wp.y),scale),lod);
    return acc;
}
vec4 triNormalDelta(float ref,vec3 wp,vec3 n,float scale,float pitch,float flipY,float strength) {
    vec3 w=triWeights(n);
    vec3 sg=vec3(n.x<0. ? -1. : 1.,n.y<0. ? -1. : 1.,n.z<0. ? -1. : 1.);
    float lod=triLod(ref,false,scale,pitch);
    vec3 d=vec3(0); float lenAcc=0.;
    if (w.x>1.e-4) {
        vec3 tn=textureMap(ref,false,imageUv(vec2(-sg.x*wp.z,wp.y),scale),lod)*2.-1.;
        vec2 sl=vec2(tn.x,tn.y*flipY)*(strength/max(.1,tn.z));
        lenAcc+=w.x*length(tn); d+=w.x*vec3(0.,sl.y,-sg.x*sl.x);
    }
    if (w.y>1.e-4) {
        vec3 tn=textureMap(ref,false,imageUv(vec2(wp.x,-sg.y*wp.z),scale),lod)*2.-1.;
        vec2 sl=vec2(tn.x,tn.y*flipY)*(strength/max(.1,tn.z));
        lenAcc+=w.y*length(tn); d+=w.y*vec3(sl.x,0.,-sg.y*sl.y);
    }
    if (w.z>1.e-4) {
        vec3 tn=textureMap(ref,false,imageUv(vec2(sg.z*wp.x,wp.y),scale),lod)*2.-1.;
        vec2 sl=vec2(tn.x,tn.y*flipY)*(strength/max(.1,tn.z));
        lenAcc+=w.z*length(tn); d+=w.z*vec3(sg.z*sl.x,sl.y,0.);
    }
    return vec4(d-n*dot(n,d),lenAcc);
}

// Parallax occlusion mapping (mirrors src/linux/trace/surface_detail.h:pom_uv).
vec2 pomUv(float ref,float heightScale,vec2 uv,vec2 dx,vec2 dy,
           vec3 ab,vec3 ac,vec2 du,vec2 dv,float scale,mat3 f,vec3 view) {
    float det=du.x*dv.y-du.y*dv.x;
    if (!(abs(det)>1.e-12) || !(abs(scale)>1.e-6)) return uv;
    vec3 vt=view*f;
    float graze=smoothstep(.15,.45,vt.z);
    if (graze<=0.) return uv;
    vec2 dims=metadata[mapHeader(ref,false)].xy;
    float footPx=max(length(dx*dims),length(dy*dims));
    if (!(footPx<4.)) return uv;
    float lodFade=1.-smoothstep(2.,4.,footPx);
    float eff=heightScale*graze*lodFade;
    if (eff<=1.e-7) return uv;
    float invDet=1./det;
    float worldU=max(length((ab*dv.y-ac*du.y)*invDet),1.e-6);
    float worldV=max(length((ac*du.x-ab*dv.x)*invDet),1.e-6);
    float denomZ=max(vt.z,.25);
    vec2 p=clamp(vec2(-vt.x*(scale/worldU),vt.y*(scale/worldV))*(eff/denomZ),vec2(-16.),vec2(16.));
    int steps=int(mix(20.,6.,saturate(vt.z)));
    float layerD=1./float(steps);
    vec2 deltaUv=p*layerD;
    float lod=max(0.,log2(max(footPx,1.e-6)));
    vec2 curUv=uv,prevUv=uv;
    float curLayer=0.,prevLayer=0.;
    float curDepth=1.-saturate(textureMap(ref,false,curUv,lod).x);
    for (int i=0;i<steps && curLayer<curDepth;i++) {
        prevUv=curUv; prevLayer=curLayer;
        curUv+=deltaUv; curLayer+=layerD;
        curDepth=1.-saturate(textureMap(ref,false,curUv,lod).x);
    }
    if (curLayer>prevLayer && curLayer>=curDepth) {
        float loL=prevLayer,hiL=curLayer;
        vec2 loUv=prevUv,hiUv=curUv;
        for (int b=0;b<4;b++) {
            float midL=.5*(loL+hiL);
            vec2 midUv=.5*(loUv+hiUv);
            float midD=1.-saturate(textureMap(ref,false,midUv,lod).x);
            if (midL<midD) { loL=midL; loUv=midUv; }
            else { hiL=midL; hiUv=midUv; }
        }
        curUv=.5*(loUv+hiUv);
    }
    return curUv;
}
