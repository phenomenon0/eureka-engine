// Countably separate annuli. Project the two horizontal films of each
// smoked-glass platter and composite from bottom to top. The final page
// switches from the clones to a faceted common-prefix crystal.
fn memoryRing(back: vec3f, p: vec2f, radius: f32, tilt: f32, t: f32, idx: f32,
              hue: vec3f, strength: f32, width: f32) -> vec3f {
    if (abs(p.y)>radius*tilt+19.0 || abs(p.x)>radius+25.0) { return back; }
    let v = vec2f(p.x,p.y/tilt);
    let len = length(v);
    let factor = max(1.0,len)/max(1.0,length(v*vec2f(1.0,1.0/tilt)));
    let z = (len-radius)*factor;
    let under = (len-radius+width)*factor;
    let rim = stripe(z,0.91);
    let backface = smoothstep(-48.0,35.0,p.y);
    let angle = atan2(v.y,v.x+0.001);
    let focus = 0.5+0.5*cos(angle*3.0-1.77*t+0.146*idx);
    let key = pow(focus,7.0);
    let side = 0.38+0.33*backface+0.22*key;
    let area = cover(max(z,-under));
    let groove = stripe(tooth(angle*radius,TAU*radius/96.0),1.17);
    let body = INK+STEEL*0.084+hue*0.14;
    var c = mix(back,body,area*strength*(0.62+0.17*backface));
    c += hue*(0.105*exp(-abs(z)/5.1)+0.16*stripe(under,0.97)+0.151*groove*area)*strength;
    c += (hue*side+ICE*(0.15*key+0.1*backface))*strength*rim;
    c += hue*bell(z/3.2)*pow(focus,88.0)*0.46*strength;
    return c;
}
fn gem(ray: Beam) -> Interval {
    var h = Interval(-1e6,1e6,vec3f(0,0,-1),vec3f(0,0,1));
    for (var i=0; i<6; i++) {
        let a = f32(i)*TAU/6.0;
        let n = vec3f(cos(a),0,sin(a));
        h = clipPlane(ray,h,n+vec3f(0,0.69,0),1.0);
        h = clipPlane(ray,h,n-vec3f(0,0.88,0),1.0);
        h = clipPlane(ray,h,n,0.91);
    }
    h = clipPlane(ray,h,vec3f(0,-1,0),0.78);
    h = clipPlane(ray,h,vec3f(0,1,0),1.09);
    return h;
}

fn gemLight(d:vec3f,t:f32) -> f32 {
    let v = d.x*0.65+d.z*0.12-0.33*d.y+0.19*sin(t*0.63);
    return 0.22+0.54*bell((v+0.31)/0.17)+0.22*bell((v-0.33)/0.06);
}

fn jewel(back:vec3f,p:vec2f,t:f32,size:f32,hue:vec3f) -> vec3f {
    let a = 0.44+t*0.25;
    let b = 0.25+0.08*cos(0.83*t);
    let x = vec3f(cos(a),0,-sin(a));
    let y = vec3f(sin(a)*sin(b),cos(b),cos(a)*sin(b));
    let rot3 = transpose(mat3x3f(x,y,cross(x,y)));
    let eye = vec3f(0,0,-10.0);
    let ray = Beam(rot3*eye,rot3*normalize(vec3f(p/size,10.0)));
    let h = gem(ray);
    let dist = (h.hi-h.lo)*size;
    let light = hue*exp(-abs(dist)/28.0)*0.33;
    if (h.lo>=h.hi) { return back+light; }
    let pt = ray.o+h.lo*ray.d;
    let through = Beam(pt,refract(ray.d,h.n,1.0/1.51));
    let hh = gem(through);
    let far = through.o+through.d*hh.hi;
    let r = reflect(through.d,hh.outN);
    let side = gemLight(reflect(ray.d,h.n),t);
    let caustic = gemLight(r,t);
    let axis = atan2(pt.z,pt.x+0.000001);
    let cut = tooth(axis-TAU/12.0,TAU/6.0)*length(pt.xz);
    let edge = min(min(abs(pt.y+0.10227),abs(pt.y-0.13043)),cut);
    let ridge = stripe(size*edge,1.28);
    let band = 0.5+0.5*sin(7.0*far.x+3.2*far.y-1.2*t);
    let polar = smoothstep(-0.89,0.82,pt.y);
    var col = INK + hue*(0.13+0.25*polar+0.68*caustic+0.09*band);
    col += hue*0.48*exp(-abs(pt.y)/0.16);
    col += ICE*(0.49*side+0.18*caustic+0.53*ridge);
    col += (ICE+hue)*0.56*bell(dist/7.8);
    col += back*0.27+light;
    return mix(back,col,smoothstep(-2.4,2.4,dist));
}

// Light pulses travel along the curved reference paths behind the page.
fn references(p:vec2f,t:f32,collapse:f32) -> vec3f {
    let x = abs(p.x);
    let y = p.y;
    let factor = 0.22+0.78*smoothstep(0.0,378.0,x);
    let index = round((y+48.0)/max(1.0,48.0*factor));
    let dy = (y+48.0)-index*48.0*factor;
    let energy = bell((x-504.0*fract(t*0.42+0.103*index))/60.0);
    let fade = smoothstep(57.0,188.0,x)*(1.0-smoothstep(319.0,495.0,x));
    let fadeY = 1.0-smoothstep(4.0,5.4,abs(index));
    let travel = 0.57+0.38*energy+0.12*collapse;
    return filament(dy,BLUE,0.91)*travel*fade*fadeY;
}

fn memoryImage(p:vec2f,t:f32,k:vec4f) -> vec3f {
    let origin = vec2f(1337.0,815.0);
    let q = p-origin;
    let tilt = 0.333+0.033*sin(t*0.38);
    let yaw = 0.76+0.17*cos(t*0.27);
    let clones = sat((k.y-0.4)/0.6);
    let collapse = sat((k.z-0.18)/0.82);
    let rayPower = sat(k.z*5.6);
    let pulse = sat(k.w);
    let tint = mix(mix(BLUE,RED,clones),MINT,collapse);
    let power = 1.0+0.3*cos(1.62*t);
    let bg = atmosphere(p,t,origin-vec2f(0,242),tint);
    var col = bg+floorLight(p,t,origin,tint)*0.81;
    let base = section(q.x,vec2f(274.0),24.0,yaw,tilt);
    let socket = section(q.x,vec2f(295.0),28.0,yaw,tilt);
    let board = plane(q,base);
    col += bus(board,t,285.0,tint,1.27);
    col *= 1.0-0.75*bell(max(0.0,faceEdge(q-vec2f(0,23),socket))/32.0);
    col += tint*0.24*exp(-abs(faceEdge(q,socket))/17.0);
    col = plate(col,q,socket,20.0,t,tint,0.39,false,0.0);
    // The small convolution state stays separate from the live KV pool.
    let state = sat(k.y*2.5);
    let lip = q+vec2f(0,44);
    col = plate(col,lip,base,25.0,t,mix(tint,STEEL,0.35*state),0.81,true,0.0);
    let seam = lip.y-base.span.y-6.0;
    let light = 0.21+0.54*bell((lip.x-309.0*sin(t*1.18))/55.0);
    col += ICE*state*light*stripe(seam,1.42)*stripe(lip.x,base.halfX-7.0);

    let originY = 83.0+24.0*collapse;
    let z = q+vec2f(0,originY);
    let count = max(0.0,k.x);
    let live = 1.0-smoothstep(0.70,1.0,collapse);
    let height = count*8.65*(1.0-collapse);
    let activeHue = mix(tint,BLUE,0.26*collapse);
    col += activeHue*pool(z+vec2f(0,height*0.54),vec2f(290.0,154.0+height*0.62))*0.168;
    let page = z+vec2f(0,91.0);
    col += references(page,t,collapse)*rayPower;
    let dormant = 1.0-smoothstep(0.0,29.0,count);
    let intro = dormant*(1.0-collapse);

    let center = z+vec2f(0.0,226.0+10.0*sin(1.31*t));
    if (intro>0.0) {
        for (var i=0;i<5;i++) {
            let j = f32(i);
            let ring = z+vec2f(0,27.0+j*(29.0+19.0*sat(1.0+k.x)));
            col = memoryRing(col,ring,239.0-j*18.0,tilt,t,j,BLUE,intro,17.0);
        }
        let v = center+vec2f(0,66.0);
        col += BLUE*pool(v,vec2f(206.0,224.0))*0.18*intro;
        if (abs(v.x)<226.0 && abs(v.y)<274.0) {
            col = mix(col,jewel(col,v,t,132.0,BLUE),intro);
        }
    }
    if (live>0.0 && count>0.0) {
        for (var i=0;i<64;i++) {
            let fi = f32(i);
            let alpha = sat(count-fi)*live;
            if (alpha<=0.0) { break; }
            let rise = fi*8.65*(1.0-collapse);
            let baseRad = 247.0+4.8*sin(t+fi*0.22);
            let outer = z+vec2f(0.0,rise);
            let hue = select(BLUE,GOLD,i>=40);
            let ink = mix(hue,RED,clones);
            let radius = mix(baseRad,151.0,collapse);
            col = memoryRing(col,outer,radius,tilt,t,fi,ink,alpha,32.0);
        }
    }
    let show = smoothstep(0.49,1.0,collapse);
    let glowSpot = z+vec2f(0,height);
    col += tint*pool(glowSpot,vec2f(202,64))*0.21;
    if (show>0.0) {
        let radius = 207.0+3.0*power;
        col = memoryRing(col,z,radius,tilt,t,1.0,MINT,show,78.0);
        col += MINT*pool(center,vec2f(211,222))*0.29*show;
        let hull = section(q.x,vec2f(119),21.0,yaw,tilt);
        col = mix(col,plate(col,z+vec2f(0,49),hull,24.0,t,MINT,power*0.99,true,0.0),show);
        if (abs(center.x)<250.0 && abs(center.y)<250.0) {
            col = mix(col,jewel(col,center,t,147.0+4.0*pulse,MINT),show);
        }
        let phase = sat(k.w-1.0);
        let r = 233.0+113.0*pulse-66.0*phase;
        let trail = rot(-0.18)*(z+vec2f(0,137));
        let u = trail*vec2f(1.0,3.3);
        let d = (length(u)-r)*max(1.0,length(u))/max(1.0,length(u*vec2f(1,3.3)));
        let angle = atan2(u.y,u.x+0.00001);
        let highlight = pow(0.5+0.5*cos(2.0*(angle+t*2.14)),27.0);
        col += filament(d,mix(BLUE,MINT,phase),1.67)*pulse*(0.50+0.79*highlight);
        col += ICE*highlight*bell(d/3.1)*pulse;
    }
    return mix(bg,col,smoothstep(697.0,953.0,p.x));
}
