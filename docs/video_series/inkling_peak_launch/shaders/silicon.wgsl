// Orthographic solids. At a screen x, intersect the four pairs of
// supporting planes of a milled octagon with a line parallel to the view.
// The resulting near and far endpoints can be reused at any elevation.
struct Profile {
    rotCS: vec2f,
    span: vec2f,
    halfX: f32,
    tilt: f32,
    radius: vec2f,
    cut: f32,
};
fn front(x: f32, r: vec2f, cut: f32, cs: vec2f) -> f32 {
    let c = cs.x;
    let s = cs.y;
    let reach = r.x+r.y-cut;
    let box = min((r.x-c*x)/s,(r.y+s*x)/c);
    let face = (reach-(c-s)*x)/(c+s);
    let corner = (reach-sign(s-c)*(c+s)*x)/max(abs(c-s),0.0001);
    return min(min(box,face),corner);
}
fn section(x: f32, radius: vec2f, cut: f32, turn: f32, tilt: f32) -> Profile {
    let cs = vec2f(cos(turn),sin(turn));
    let halfX = dot(cs,radius)-min(cs.x,cs.y)*cut;
    let u = clamp(x,-halfX,halfX);
    let span = vec2f(-front(-u,radius,cut,cs),front(u,radius,cut,cs))*tilt;
    return Profile(cs,span,halfX,tilt,radius,cut);
}
fn plane(q: vec2f, pr: Profile) -> vec2f {
    let a = pr.rotCS;
    return vec2f(a.x*q.x+a.y*q.y/pr.tilt, -a.y*q.x+a.x*q.y/pr.tilt);
}
fn faceEdge(p: vec2f, pr: Profile) -> f32 {
    return max(abs(p.x)-pr.halfX,max(pr.span.x-p.y,p.y-pr.span.y));
}
fn mask3(p: vec2f, pr: Profile, h: f32) -> f32 {
    return max(abs(p.x)-pr.halfX,max(pr.span.x-p.y,p.y-pr.span.y-h));
}
fn field(p: vec2f, pr: Profile, h: f32) -> vec2f {
    let q = plane(vec2f(p.x,pr.span.y),pr);
    let d = pr.radius-q;
    let u = select(q.x,q.y,d.x<d.y);
    return vec2f(u,(p.y-pr.span.y)/h);
}

// The photolithographic die surface. Each quadrant has a different memory
// bank arrangement, but the pins all terminate on the same etched bus.
fn siliconLid(uv: vec2f, pr: Profile, t: f32, hue: vec3f, key: f32, sig: f32) -> vec3f {
    let r = min(pr.radius.x,pr.radius.y);
    let s = abs(uv)-pr.radius;
    let f = max(s.x,s.y);
    let edge = octagon(uv,pr.radius,pr.cut);
    let d = max(abs(uv.x),abs(uv.y));
    let inset = max(8.0,r*0.135);
    let grid = uv / max(6.0, r/12.0);
    let cell = floor(grid);
    let small = hash(cell);
    let large = hash(floor(grid*0.25));
    let g = min(tooth(grid.x,1.0),tooth(grid.y,1.0));
    let main = min(tooth(grid.x,4.0),tooth(grid.y,4.0));
    let grain = hash(floor(uv*0.77));
    let pin = tooth(select(uv.x,uv.y,s.x>s.y),6.7);
    let rail = stripe(pin,1.42)*stripe(edge+inset*0.68,inset*0.23);
    let sweep = bell((uv.x-uv.y*0.57-r*sin(0.64*t))/max(12.0,r*0.18));
    var col = INK + STEEL*(0.086 + grain*0.021 + 0.295*key + 0.132*sweep);
    col += (GOLD*0.35+ICE*0.26)*rail*(0.29+0.70*key);
    col += hue*(0.24*stripe(edge+inset*0.23,1.42)+0.39*stripe(edge+inset,1.33));
    let inner = octagon(uv,pr.radius-inset-5.0,pr.cut*0.68);
    if (inner < 0.8) {
        let pixel = 0.15+small*0.21+large*0.2;
        let cluster = smoothstep(0.021,0.091,g)*smoothstep(0.053,0.173,main);
        let lane = stripe(tooth(uv.y,4.7),0.86)*select(0.0,1.0,large>0.54);
        var mat = INK + STEEL*((0.09+pixel*0.285)*cluster + 0.22*key + 0.068*lane);
        mat += hue*(0.072*pixel+0.11*stripe(main*12.0,0.85)+0.026*sweep);
        mat += ICE*(0.36*stripe(inner+1.9,1.1)+0.12*stripe(inner+7.4,0.84));
        if (sig > 0.0) {
            // Three parallel facets, repeated as the small editorial mark.
            let a = uv / r;
            let w = a.x+0.35*a.y;
            let i = clamp(round(w/0.285),-1.0,1.0);
            let slab = max(abs(w-i*0.285)-0.097,abs(a.y)-0.371)*r;
            let shadow = max(abs(w-i*0.285)-0.102, abs(a.y-0.046)-0.371)*r;
            let mark = mix(GOLD,MINT,0.5+i*0.5);
            let gloss = bell((a.x+a.y*0.4-0.72*sin(t*0.85))/0.16);
            mat *= 1.0-0.56*cover(shadow-3.2);
            mat += mark*(0.51*exp(-abs(slab)/16.0)+0.093*bell(slab/53.0))*sig;
            let polished = mark*(0.86+0.22*key+0.26*a.y) +
                ICE*(0.52*gloss+0.61*stripe(slab+1.6,1.2)+0.034*grain);
            mat = mix(mat,polished,cover(slab)*sig);
        }
        col = mix(col,mat,cover(inner));
    }
    return col + ICE*(0.29*stripe(edge+3.8,1.17)+0.31*stripe(edge+1.0,0.82));
}

// Project a complete plate with a brushed side wall, ceramic insulation,
// gold contacts, machined bevels, a light guide and an optional etched cap.
fn plate(back: vec3f, p: vec2f, pr: Profile, thick: f32, t: f32,
         hue: vec3f, power: f32, cap: bool, signature: f32) -> vec3f {
    let body = mask3(p,pr,thick);
    if (body > 56.0) { return back; }
    let top = faceEdge(p,pr);
    let base = p.y-pr.span.y-thick;
    let ht = p.y-pr.span.y;
    let rad = pr.halfX;
    let scan = p.x+0.45*p.y - rad*(0.19+0.94*sin(t*0.53));
    let key = bell(scan/(rad*0.235)) + 0.44*bell((scan+0.42*rad)/(rad*0.069));
    let rim = hue*(0.45+0.73*power+0.15*key);
    let reflect = rim*(exp(-abs(base)/10.0)*0.226 + exp(-abs(base)/27.0)*0.074);
    let emission = reflect*bell(max(0.0,abs(p.x)-rad)/18.0);
    var col = back+emission;
    if (body > 0.8) { return col; }
    let corner = pr.rotCS.x*(pr.radius.x-0.5*pr.cut) - pr.rotCS.y*(pr.radius.y-0.5*pr.cut);
    let dx = p.x-corner;
    let bevel = stripe(dx,pr.cut*(pr.rotCS.x+pr.rotCS.y)*0.5);
    let local = field(p,pr,thick);
    let angle = smoothstep(-4.0,4.0,dx);
    let grad = (1.0-sat(local.y));
    let light = 0.087+0.105*angle+0.30*key+0.14*grad+0.44*bevel;
    let reflection = bell((p.x+rad*0.74-0.16*rad*sin(0.72*t))/max(4.0,rad*0.069));
    let rib = stripe(tooth(local.x,6.0),1.35);
    var wall = INK + STEEL*(light+0.22*reflection) + hue*(0.061+0.15*power)*grad;
    wall += (hue*0.61+GOLD*0.23+ICE*0.18)*rib*stripe(ht-0.41*thick,0.21*thick)*0.39;
    wall *= 1.0-0.49*stripe(ht-0.55*thick,0.9);
    wall += rim*(stripe(base+2.2,1.66)+0.19*bell(base/5.7)) + ICE*0.56*stripe(base+2.4,0.77);
    wall += ICE*(0.48*stripe(ht-0.9,0.76)+0.43*stripe(abs(p.x)-rad+2.0,1.1));
    var surface = INK + STEEL*(0.115+0.28*key) + hue*(0.036+power*0.035);
    if (cap && top<1.1) { surface = siliconLid(plane(p,pr),pr,t,hue,key,signature); }
    surface += rim*(stripe(top+0.58,1.31)+0.235*bell(top/6.6));
    surface += ICE*0.31*stripe(top+3.1,0.69);
    let solid = mix(wall,surface,cover(top));
    col = mix(col,solid,cover(body));
    return col;
}

// Unified opening/closing object. A keyed reveal separates the four levels
// above a contact socket. Reflections scan the die in object coordinates.
fn hero(back: vec3f, uv: vec2f, t: f32, turn: f32, tilt: f32, lift: f32, charge: f32) -> vec3f {
    let board = rot(turn)*vec2f(uv.x,uv.y/tilt);
    let edge = octagon(board,vec2f(278.0),31.0);
    let hue = mix(GOLD,MINT,smoothstep(-327.0,279.0,uv.x));
    let hot = mix(BLUE,hue,0.76);
    let gleam = bell((uv.y-5.0)/22.0)*bell((abs(uv.x)-363.0)/212.0);
    var col = back + bus(board,t,266.0,hot,1.07+0.48*charge);
    col *= 1.0-0.76*bell(max(edge,0.0)/39.0);
    col += hot*(0.24*exp(-abs(edge)/27.0)+0.36*stripe(edge-16.0,1.2)+0.13*gleam);
    let halo = pool(uv+vec2f(0,96),vec2f(394,163));
    col += hue*halo*(0.11+0.08*charge);
    for (var i=0; i<5; i++) {
        let f = f32(i);
        let r = select(244.0,272.0,i==0);
        let pr = section(uv.x,vec2f(r),22.0,turn,tilt);
        let thick = select(19.0,28.0,i==0);
        let offset = 26.0+f*(31.0+19.0*lift)+0.45*f*sin(t*1.33);
        let p = uv+vec2f(0,offset);
        let light = mix(hue,MINT,0.083*f);
        col = plate(col,p,pr,thick,t+0.084*f,light,0.44+0.105*f+charge*0.3,i==4,1.0);
        let spot = (0.79*sin(t*0.88-0.21*f))*pr.halfX;
        col += glint(vec2f(uv.x-spot,p.y-pr.span.y-thick+2.5),light,0.84)*0.63;
    }
    return col;
}
