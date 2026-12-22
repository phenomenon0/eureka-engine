// Slab intersection for a bevelled triangular prism, in the local frame.
// Track both interface normals for a second ray *inside* the crystal.
fn crystal(ray: Beam) -> Interval {
    let r = 111.0;
    let z = 95.0;
    var h = Interval(-1e6,1e6,vec3f(0,0,-1),vec3f(0,0,1));
    let cap = vec3f(0,0,1);
    h = clipPlane(ray,h,cap,z);
    h = clipPlane(ray,h,-cap,z);
    for (var i=0; i<3; i++) {
        let n = array<vec3f,3>(vec3f(0,1,0),vec3f(-0.8660254,-0.5,0),vec3f(0.8660254,-0.5,0))[i];
        h = clipPlane(ray,h,n,r);
        h = clipPlane(ray,h,-n,2.0*r-11.0);
        h = clipPlane(ray,h,n+cap,r+z-10.0);
        h = clipPlane(ray,h,n-cap,r+z-10.0);
    }
    return h;
}
fn softbox(d: vec3f,t: f32) -> vec3f {
    let slope = d.x+d.y*0.53+0.20*sin(t*0.63);
    let cloud = bell((slope-0.4)/0.14)+0.61*bell((slope-0.17)/0.038);
    let window = bell((d.y+0.57)/0.29);
    return ICE*(0.12+cloud*0.63+window*0.26)+BLUE*0.43*bell((d.x+0.44)/0.31);
}
fn bevel(p: vec3f) -> f32 {
    let a = vec3f(p.y,0.8660254*p.x-0.5*p.y,-0.8660254*p.x-0.5*p.y);
    let gap = 111.0-max(max(a.x,a.y),a.z);
    let z = 95.0-abs(p.z);
    return min(abs(gap-10.0)+z,min(abs(z-10.0)+gap,abs(gap+z-10.0)+min(gap,z)));
}
fn prism(back: vec3f,p: vec2f,t:f32,lit:f32,lock:f32) -> vec3f {
    let color = mix(BLUE,MINT,lock);
    let camera = vec3f(0,0,-1540.0);
    let dir = normalize(vec3f(p,1540.0));
    let a = 0.44+0.18*sin(t*0.39);
    let b = 0.21+0.08*sin(t*0.61);
    let x = vec3f(cos(a),0,-sin(a));
    let y = vec3f(sin(a)*sin(b),cos(b),cos(a)*sin(b));
    let local = transpose(mat3x3f(x,y,cross(x,y)));
    let ray = Beam(local*camera,local*dir);
    let h = crystal(ray);
    let thickness = h.hi-h.lo;
    let rim = exp(-abs(thickness)*0.036);
    var col = back+color*rim*0.68;
    if (thickness<=0.0) { return col; }
    let front = ray.o+h.lo*ray.d;
    let bounce = reflect(ray.d,h.n);
    let inside = Beam(front,normalize(refract(ray.d,h.n,1.0/1.49)));
    let hh = crystal(inside);
    let far = inside.o+inside.d*hh.hi;
    let next = reflect(inside.d,hh.outN);
    let outRay = refract(inside.d,-hh.outN,1.49);
    let transmission = smoothstep(0.02,0.96,dot(outRay,outRay));
    let reflected = softbox(bounce,t);
    let caustic = softbox(next,t);
    let fresnel = 0.05+0.95*pow(sat(1.0+dot(h.n,ray.d)),4.0);
    let apex = min(bevel(front),bevel(far));
    let key = (p.x+0.54*p.y+67.0-105.0*sin(t*0.58));
    let dispersion = mix(BLUE,CYAN,sat(far.x/288.0+0.5));
    let path = 1.0-exp(-max(hh.hi,0.0)*0.0071);
    let attenuation = mix(dispersion,color,0.61+0.39*lock);
    let hue = mix(attenuation,ICE,0.21);
    let inset = abs(dot(h.n,hh.outN));
    let facet = (0.68-0.53*inset)+0.32*(1.0-transmission);
    var paint = back*0.40+reflected*(0.144+fresnel*0.451)+hue*(0.062+0.127*path);
    paint += caustic*(0.08+0.31*facet) + hue*0.38*facet;
    paint += ICE*(0.18*bell(key/21.0)+0.06*bell((key+45.0)/7.0));
    paint += hue*0.36*bell(apex/8.1)+(hue+ICE)*0.56*stripe(apex,1.52);
    paint += color*lit*0.26*bell((far.y+0.10*far.x)/53.0);
    paint += ICE*(0.9*rim+0.12*bell(far.y/12.0));
    return mix(col,paint,0.61+0.39*lit);
}

// Two deflected paths share a single centreline once verification switches.
fn opticsBench(back: vec3f,p: vec2f,t:f32,k:vec4f) -> vec3f {
    let live = k.z;
    let lock = k.w;
    let q = p+vec2f(0,7.0*cos(t*0.96));
    let pad = section(p.x,vec2f(179),21.0,0.68,0.289);
    let u = p-vec2f(0,163);
    let col = mix(BLUE,MINT,lock);
    let hot = mix(STEEL,col,live);
    var c = back+hot*pool(p,vec2f(276,180))*0.106;
    c += bus(plane(u,pad),t,179.0,col,0.86)*0.45;
    c *= 1.0-0.75*bell(max(0.0,faceEdge(u-vec2f(0,19),pad))/16.0);
    c = plate(c,u,pad,17.0,t,hot,0.45*live,true,0.0);
    c += hot*pool(u,vec2f(157.0,21.0))*(0.17+0.23*live);
    if (abs(q.x)<285.0 && abs(q.y)<275.0) { c=prism(c,q,t,live,lock); }
    let mask = 1.0-smoothstep(351.0,432.0,abs(p.x));
    let pre = (1.0-smoothstep(-137.0,36.0,p.x));
    let split = pre*(35.0+11.0*cos(p.x*0.044-t*4.2)) +
        (1.0-pre)*(1.0-lock)*(19.0+11.0*sin(p.x*0.041-t*4.2));
    let light = 0.68+0.32*pow(0.5+0.5*cos(t*6.1-p.x*0.035),6.0);
    let glow = mix(GOLD,MINT,lock);
    let a = filament(p.y-split,glow,1.68);
    let b = filament(p.y+split,mix(BLUE,MINT,lock),1.68);
    c += mask*live*light*(a+b)*(1.0-0.38*lock*(1.0-pre));
    c += live*glint(p-vec2f(109,0),col,1.94)*(0.38+0.53*lock);
    return c;
}

fn bypass(back: vec3f,p: vec2f,t:f32,live:f32,skip:f32) -> vec3f {
    let tilt = 0.365;
    let turn = 0.66+0.18*sin(t*0.37);
    let pad = section(p.x,vec2f(192.0),19.0,turn,tilt);
    let v = p-vec2f(0,147);
    var c = back+bus(plane(v,pad),t,201.0,RED,0.74)*0.56;
    let hue = mix(STEEL,RED,live);
    c *= 1.0-0.79*bell(max(0.0,faceEdge(v-vec2f(0,22),pad))/21.0);
    c = plate(c,v,pad,20.0,t,hue,live*0.46,false,0.0);
    let outer = section(p.x,vec2f(153),15.0,turn,tilt);
    let inner = section(p.x,vec2f(105),15.0,turn,tilt);
    for (var i=0; i<4; i++) {
        let q = v+vec2f(0.0,40.0+f32(i)*(44.0+6.0*live));
        let path = faceEdge(q,inner);
        let hole = faceEdge(q-vec2f(0,18.0),inner);
        let layer = plate(c,q,outer,18.0,t+f32(i),hue,0.14+0.28*live,false,0.0);
        let inside = mix(INK+hue*0.16,c,cover(hole));
        let block = mix(layer,inside,cover(path));
        let lit = mix(0.73,0.51,skip);
        c = mix(c,block,lit) + hue*0.39*stripe(path,1.29);
    }
    let arc = p-vec2f(0,61.0);
    let q = arc*vec2f(1.0,1.16);
    let r = length(q);
    let angle = atan2(q.y,-q.x+0.0001);
    let progress = sat(-angle/3.14159265);
    let dot = bell((progress-fract(t*0.49))/0.072);
    let edge = r-334.0;
    let gate = cover(arc.y)*live;
    let intensity = 0.47+0.48*skip;
    c += gate*intensity*(filament(edge,RED,2.3)*(0.51+dot*0.98)
        + RED*(0.14*bell(edge/20.0)+0.29*stripe(edge+9.0,0.93)));
    c += glint(vec2f(abs(arc.x)-334.0,arc.y),RED,1.5)*live;
    c += filament(arc.y,RED,1.51)*stripe(abs(arc.x)-371.0,37.0)*(1.0-smoothstep(348.0,410.0,abs(arc.x)))*live;
    c += RED*skip*pool(p,vec2f(211,147))*0.12;
    return c;
}
fn shot(p: vec2f, t:f32,k:vec4f) -> vec3f {
    let left = p.x<960.0;
    let x = select(1420.0,500.0,left);
    let hue = mix(RED,mix(BLUE,MINT,k.w),smoothstep(550.0,1370.0,p.x));
    let center = p-vec2f(x,546);
    let back = atmosphere(p,t,vec2f(960,568),STEEL);
    let activeLight = select(k.z,k.x,left);
    let strength = 0.53+0.47*activeLight;
    var col = back + hue*pool(center,vec2f(341,264))*strength*0.11;
    col += floorLight(p,t,vec2f(x,714),hue)*0.71;
    if (left) { col = bypass(col,center,t,k.x,k.y); }
    else { col = opticsBench(col,center,t,k); }
    let gate = (1.0-smoothstep(402.0,460.0,abs(center.x)))*
         smoothstep(218.0,307.0,p.y)*(1.0-smoothstep(784.0,854.0,p.y));
    return mix(back,col,gate*strength);
}
