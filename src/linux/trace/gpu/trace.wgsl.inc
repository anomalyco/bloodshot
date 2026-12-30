// Pixel film accumulation, adaptive pilot budget, and compute entry point.
fn moment(v:vec3f)->vec4f {return vec4f(v,dot(v,v)/3.);}
fn limit(v:vec3f,knee:f32)->vec4f {
    if(peak(v)>knee) {
        let f=knee/peak(v);
        return moment(v*(f*(2.-f)))-moment(v);
    }
    return vec4f(0);
}
// Same independent coverage test as budget() in integrate.c. Keep the
// decision on the device, before the first jittered ray of the first batch.
fn budget(p:vec2u)->u32 {
    let count=u32(cam.quality.x);
    let cap=u32(cam.limits.z);
    if(cap==0u || cap>=count) {return count;}
    if(hasGlass || hasPane) {
        if(hasAlpha) {covKey=hash32(p.y*cam.size.x+p.x+u32(cam.history.x)*0x9e3779b9u);}
        for(var i=0u;i<cam.pilots;i++) {
            let t=select(.125+.75*f32(i),.5,cam.pilots==1u);
            let h=intersect(pinhole(lens(t),p),t,1u,far);
            if(h.id!=none && objects[h.id].medium.w>1.) {return count;}
        }
    }
    return cap;
}
@compute @workgroup_size(8,8)
fn trace(@builtin(workgroup_id) block:vec3u,@builtin(local_invocation_index) lane:u32) {
    // Keep groups of eight lanes within 4 x 2 regions, even along
    // silhouettes, without changing tile addresses or sample streams.
    let x=(lane&3u)|((lane>>1u)&4u);
    let y=((lane>>2u)&1u)|((lane>>3u)&6u);
    let id=block.xy*8u+vec2u(x,y);
    if(id.x>=cam.size.x || id.y>=cam.rows) {return;}
    let p=vec2u(id.x,id.y+cam.origin);
    let i=id.y*cam.size.x+id.x;
    let seed=hash32(p.y*cam.size.x+p.x+u32(cam.history.x)*0x9e3779b9u);
    let split=cam.quality.z>0.;
    let strip=cam.size.x*cam.rows;
    let moff=select(strip,2u*strip,split);
    let goff=moff+select(0u,strip,hasMedia || hasMatte);
    var pixel:Pixel;
    var gpix:Pixel;
    var mpix:Pixel;
    var lg0:Pixel;
    var lg1:Pixel;
    // Pack secondN (bits 11..20) and guideN (bits 21..30) above samples (bits 0..10)
    // on intermediate batches; pt_camera caps budgets at 1024, so while
    // cam.end < cam.count both counts are <= 1023.
    var guideN=0u;
    var secondN=0u;
    if(cam.first!=0u || cam.history.y>0.) {
        pixel=pixels[i];
        if(cam.first!=0u) {
            secondN=(pixel.samples>>11u)&1023u;
            guideN=(pixel.samples>>21u)&1023u;
            pixel.samples&=2047u;
        }
    } else {
        pixel.samples=budget(p);
        if(hasStar && cam.stellar!=0u) {pixel.samples=limb(p,pixel.samples);}
    }
    if(split && cam.first!=0u) {gpix=pixels[i+strip];}
    if((hasMedia || hasMatte) && cam.first!=0u) {mpix=pixels[i+moff];}
    if(hasGroups && cam.first!=0u) {lg0=pixels[i+goff];lg1=pixels[i+goff+strip];}
    let meter=hasStar && cam.stellar!=0u && cam.quality.z==0.;
    for(var j=cam.first;j<min(cam.end,pixel.samples);j++) {
        let n=Net(seed,j);
        let t=draw(n,select(2u,4u,cam.sky.w>0. || cam.shutter.x>0.));
        if(hasGroups) {for(var k=0u;k<8u;k++) {lgAcc[k]=vec3f(0);}}
        let s=path(lens(t),p,n,t,pixel.samples);
        if(hasGroups) {
            lg0.total+=vec4f(finiteVec(lgAcc[0]),0.);lg0.normalZ+=vec4f(finiteVec(lgAcc[1]),0.);
            lg0.tintRough+=vec4f(finiteVec(lgAcc[2]),0.);lg0.worst+=vec4f(finiteVec(lgAcc[3]),0.);
            lg1.total+=vec4f(finiteVec(lgAcc[4]),0.);lg1.normalZ+=vec4f(finiteVec(lgAcc[5]),0.);
            lg1.tintRough+=vec4f(finiteVec(lgAcc[6]),0.);lg1.worst+=vec4f(finiteVec(lgAcc[7]),0.);
        }
        if(j==0u || pixel.id==paneImage) {
            pixel.normalZ=s.normalZ;
            pixel.tintRough=s.tintRough;
            pixel.id=s.id;
            pixel.second=s.second;
            if(s.id!=paneImage) {guideN=1u;secondN=select(0u,1u,s.second>0.);}
        } else if(s.id!=paneImage) {
            if(s.id!=pixel.id) {pixel.id=none-1u;}
            if((cam.mode&0x10000u)!=0u) {
                // Online mean over transmitted samples of the footprint, persistent
                // across batches; reflected pane/glass rays hold the current mean.
                guideN+=1u;
                let inv=1./f32(guideN);
                pixel.normalZ+=(s.normalZ-pixel.normalZ)*inv;
                pixel.tintRough+=(s.tintRough-pixel.tintRough)*inv;
                if(s.second>0.) {
                    secondN+=1u;
                    pixel.second=select(pixel.second+(s.second-pixel.second)*(1./f32(secondN)),s.second,secondN==1u);
                }
            }
            if(pixel.id==none-1u) {pixel.tintRough=vec4f(1,1,1,pixel.tintRough.w);}
        }
        if(cam.limits.x>0. && peak(s.light)>pixel.third) {
            var v=s.light;
            var vd=s.diff;
            if(peak(v)>peak(pixel.worst.xyz)) {
                let tmp=pixel.worst.xyz;
                pixel.worst=vec4f(v,pixel.worst.w);
                v=tmp;
                if(split) {let td=gpix.worst.xyz;gpix.worst=vec4f(vd,0.);vd=td;}
            }
            if(peak(v)>peak(pixel.next.xyz)) {
                let tmp=pixel.next.xyz;
                pixel.next=vec4f(v,pixel.next.w);
                v=tmp;
                if(split) {let td=gpix.next.xyz;gpix.next=vec4f(vd,0.);vd=td;}
            }
            pixel.third=peak(v);
        }
        if(hasMedia) {
            mpix.total+=vec4f(finiteVec(s.vol),0.);
            mpix.normalZ+=vec4f(finiteVec(s.sky),0.);
            mpix.tintRough+=vec4f(finiteVec(s.trans),0.);
        }
        if(hasMatte && s.id<cam.draws+sphereCloudCount()) {
            let mg=(objects[s.id].mask>>16u)&3u;
            if(mg!=0u) {
                mpix.worst+=vec4f(select(0.,1.,mg==1u),select(0.,1.,mg==2u),select(0.,1.,mg==3u),0.);
            }
        }
        if(meter) {pixel.total+=vec4f(s.light,s.meter);}
        else if(split) {pixel.total+=moment(s.diff);gpix.total+=moment(s.light-s.diff);}
        else {pixel.total+=moment(s.light);}
        if(cam.tuning.z>0. && pixel.tintRough.w>=0. &&
           (cam.history.y==0. || cam.shutter.w==0. || f32(pixel.samples)<cam.shutter.w)) {
            let count=f32(j+1u);
            let d=luma(s.light)-pixel.worst.w;
            pixel.worst.w+=d/count;
            pixel.next.w+=d*(luma(s.light)-pixel.worst.w);
            let tol=cam.tuning.z*max(.004,pixel.worst.w);
            if(count>=cam.limits.w && j%4u==3u && pixel.next.w<=f32(j)*count*tol*tol) {
                pixel.samples=j+1u;
            }
        }
    }
    if(cam.end==cam.count) {
        if(cam.limits.x>0. && pixel.samples>=4u) {
            let knee=max(cam.limits.x,4.*pixel.third);
            if(split) {
                for(var k=0u;k<2u;k++) {
                    let v=select(pixel.worst.xyz,pixel.next.xyz,k==1u);
                    if(peak(v)>knee) {
                        let f=knee/peak(v);
                        let sc=f*(2.-f);
                        let vd=select(gpix.worst.xyz,gpix.next.xyz,k==1u);
                        let vg=v-vd;
                        pixel.total+=moment(vd*sc)-moment(vd);
                        gpix.total+=moment(vg*sc)-moment(vg);
                    }
                }
            } else {
                let adjustment=limit(pixel.worst.xyz,knee)+limit(pixel.next.xyz,knee);
                pixel.total+=select(adjustment,vec4f(adjustment.xyz,0.),meter);
            }
        }
        let count=f32(pixel.samples);
        let denom=max(1.,count-1.);
        // Vulkan OpFDiv allows 2.5 ULP (e.g. x * rcp(count) -> 0.99999994 for 24/24).
        let v=select(pixel.total/count,vec4f(1.),pixel.total==vec4f(count));
        let variance=max(0.,v.w-dot(v.xyz,v.xyz)/3.)/denom;
        pixel.total=cam.quality.w*vec4f(v.xyz,select(cam.quality.w*variance,v.w,meter));
        if(split) {
            let gv=select(gpix.total/count,vec4f(1.),gpix.total==vec4f(count));
            let gvar=max(0.,gv.w-dot(gv.xyz,gv.xyz)/3.)/denom;
            gpix.total=cam.quality.w*vec4f(gv.xyz,cam.quality.w*gvar);
        }
        if(hasMedia) {
            let scale=cam.quality.w/count;
            mpix.total=vec4f(mpix.total.xyz*scale,0.);
            mpix.normalZ=vec4f(mpix.normalZ.xyz*scale,0.);
            mpix.tintRough=vec4f(saturate(mpix.tintRough.xyz/count),0.);
        }
        if(hasMatte) {
            let mv=select(mpix.worst.xyz/max(count,1.),vec3f(1.),mpix.worst.xyz==vec3f(count));
            mpix.worst=vec4f(saturate(mv),0.);
        }
        if(hasGroups) {
            let scale=cam.quality.w/count;
            lg0.total=vec4f(lg0.total.xyz*scale,0.);lg0.normalZ=vec4f(lg0.normalZ.xyz*scale,0.);
            lg0.tintRough=vec4f(lg0.tintRough.xyz*scale,0.);lg0.worst=vec4f(lg0.worst.xyz*scale,0.);
            lg1.total=vec4f(lg1.total.xyz*scale,0.);lg1.normalZ=vec4f(lg1.normalZ.xyz*scale,0.);
            lg1.tintRough=vec4f(lg1.tintRough.xyz*scale,0.);lg1.worst=vec4f(lg1.worst.xyz*scale,0.);
        }
    }
    if(cam.end!=cam.count) {pixel.samples|=(secondN<<11u)|(guideN<<21u);}
    pixels[i]=pixel;
    if(split) {pixels[i+strip]=gpix;}
    if(hasMedia || hasMatte) {pixels[i+moff]=mpix;}
    if(hasGroups) {pixels[i+goff]=lg0;pixels[i+goff+strip]=lg1;}
}
