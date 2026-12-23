// End plate. Orthographic projection of a stack of chamfered silicon dies.
// Project each plane independently so the layers can settle into the socket.
struct Controls { resTime: vec4f };
@group(0) @binding(0) var<uniform> vc: Controls;

fn spark(x: f32) -> f32 { return exp(-x*x); }
fn line(x: f32, r: f32) -> f32 { return 1.0 - smoothstep(r-0.65,r+0.65,abs(x)); }
fn hash(p: vec2f) -> f32 {
    var v = fract(p.xyx * 0.1031);
    v += dot(v, v.yzx + 33.33);
    return fract((v.x + v.y) * v.z);
}
fn die(p: vec2f, radius: f32, bevel: f32) -> f32 {
    let v = abs(p)-radius;
    return max(max(v.x,v.y), (v.x+v.y+bevel)*0.707107);
}
fn comb(x: f32, interval: f32) -> f32 {
    return abs(fract(x/interval+0.5)-0.5)*interval;
}

// Fine-pitch plated tracks, with staggered vias and an outgoing glint.
fn paths(p: vec2f, t: f32) -> f32 {
    let e = max(abs(p.x), abs(p.y));
    let f = min(abs(p.x), abs(p.y));
    let level = (e - 160.0);
    let y = f - 0.42 * clamp(level-50.0,0.0,132.0);
    let rail = floor(y/14.0);
    let v = y - rail*14.0 - 7.0;
    let tooth = hash(vec2f(rail,floor(sign(p.x)*3.0+sign(p.y))));
    let z = 64.0 + 385.0*tooth;
    let via = length(vec2f(level-z,v));
    let pad = line(via-3.1,1.2);
    let branch = line(v,1.02)*(1.0-smoothstep(z-3.0,z,level));
    let wave = spark((level - 540.0*fract(t*0.40+tooth*0.83))/26.0);
    return (branch+pad) * (0.08+0.11*tooth+0.32*wave)
        * (1.0-smoothstep(132.0,159.0,abs(y))) * smoothstep(0.0,8.0,level);
}

// The lid is a single black wafer window. Four metallized bars cast fine
// shadows onto its etched tile pattern under the scanning key light.
fn lid(p: vec2f, t: f32, tint: vec3f, sheen: f32) -> vec3f {
    let r = die(p,114.0,9.0);
    let grid = min(comb(p.x,14.0),comb(p.y,14.0));
    let sector = min(comb(p.x,56.0),comb(p.y,56.0));
    let silicon = hash(floor(p/14.0));
    var c = DARK + STEEL*(0.044 + sheen*0.18);
    c += tint*(0.14*line(r-10.0,1.1)+0.36*line(r-4.0,1.0));
    let bus = min(abs(p.x),abs(p.y));
    c += tint * (0.10+0.14*sheen) * line(comb(bus,5.0),1.2) * smoothstep(9.0,14.0,r);
    c += WHITE * 0.52 * line(r,1.1);
    if (r < -1.0) {
        let glow = 0.38 + 0.42*sheen;
        c = BG + WHITE * (0.073 + silicon*0.043) + STEEL * (0.09*sheen);
        c += tint * (0.043*line(grid,0.85)+0.105*line(sector,0.85));
        c += tint*0.25*line(r+6.0,1.1);
        let aperture = smoothstep(-93.0,-58.0,p.x)* (1.0-smoothstep(58.0,93.0,p.x));
        let s = p.x + 0.15*p.y;
        let bar = floor((s+76.0)/38.0);
        let d = s + 57.0 - bar*38.0;
        let top = -25.0 - 14.0*bar;
        let body = max(abs(d)-12.0,max(p.y-59.0, top-p.y));
        if (bar>=0.0 && bar<=3.0) {
            let metal = mix(WARM,PEAK,smoothstep(0.5,3.0,bar));
            let charge = smoothstep(-0.18,0.17,t - 0.095*bar - 0.2);
            c += metal * aperture * glow * charge * exp(-abs(body)/11.0);
            c = mix(c,metal*(0.22+0.83*charge+0.38*sheen) + WHITE*(0.26*line(body+1.0,1.3)),
                    1.0-smoothstep(-0.8,0.8,body));
        }
        c += WHITE * (0.07*sheen + 0.045*line(p.x - 0.33*p.y + 62.0, 6.0));
    }
    return c;
}

@fragment
fn fs_main(@builtin(position) pos: vec4f) -> @location(0) vec4f {
    let t = vc.resTime.w;
    let x = pos.x - SIZE*0.5;
    let y = pos.y;
    let pt = vec2f(x,y-211.0);
    let vignette = spark(length(pt * vec2f(1.0,1.65)) / 476.0);
    let key = mix(WARM,PEAK,smoothstep(-240.0,220.0,x));
    let edge = mix(WARM,COLD,smoothstep(-480.0,420.0,x));
    let center = BG + WHITE * 0.054;
    var c = center + (STEEL * 0.082 + key * 0.014)*vignette;
    let turn = 0.7854 + 0.096*sin(0.87*t-0.96);
    let tilt = 0.44 + 0.034*cos(t*0.91);
    let rot = mat2x2f(vec2f(cos(turn),-sin(turn)),vec2f(sin(turn),cos(turn)));
    let board = rot * vec2f(x,(y-253.0)/tilt);
    let fade = 1.0 - smoothstep(292.0,426.0,y);
    c += edge * paths(board,t)*vignette*fade;
    let shadow = die(board,163.0,15.0);
    c *= 1.0 - 0.67*spark(max(shadow,0.0)/36.0);
    c += edge * exp(-abs(shadow)/12.0) * 0.16;
    let lock = 1.0 - smoothstep(0.04,0.85,t);
    let gleam = 86.0 + 181.0*sin(1.46*t - 2.2);
    let sheen = spark((x + 0.44*(y-180.0) - gleam)/56.0);
    // Draw from back to front. The lower edge and the upper face are
    // different projections of the same block separated by its thickness.
    for (var i=0; i<4; i++) {
        let f = f32(i);
        let base = i==0;
        let cover = i==3;
        let shift = 31.0 + 7.0*lock + 1.1*sin(2.2*t);
        let dy = y - (252.0 - f*shift);
        let thick = select(14.0,19.0,base);
        let radius = select(149.0,163.0,base);
        let q = rot*vec2f(x,dy/tilt);
        let v = rot*vec2f(x,(dy-thick)/tilt);
        let top = die(q,radius,13.0);
        let under = die(v,radius,13.0);
        // In silhouette a bevel swept along the extrusion is a continuous
        // vertical edge, even when the projected lid and base barely meet.
        let cornerY = sign(x) * (sin(turn)-cos(turn)) * (radius-6.5) * tilt;
        let bridge = rot*vec2f(x,(dy-clamp(dy-cornerY,0.0,thick))/tilt);
        let sdf = min(min(top,under),die(bridge,radius,13.0));
        let light = mix(key,PEAK,0.14*f);
        let rim = light * (0.76 + 0.5*sheen);
        let hot = 0.35 + 0.10*f;
        let band = exp(-abs(under-1.2)/7.4);
        c += light * band * hot * 0.51;
        if (sdf < 1.1) {
            let dir = smoothstep(-12.0,12.0,q.x-q.y);
            let streak = spark((x+88.0 - 33.0*sin(t*1.35))/27.0);
            let cut = (1.0-smoothstep(0.0,11.0,abs(q.x-q.y)));
            var side = DARK + STEEL * (0.074 + 0.17*dir + 0.33*sheen + 0.32*cut + 0.21*streak);
            let pins = line(comb(min(v.x,v.y),8.0),1.60);
            side += light * pins * (0.22+0.20*sheen) * line(under+13.0,5.3);
            side += rim*line(under+3.0,2.8)*1.42 + rim*band*0.41;
            side += WHITE*(line(under+1.9,0.9)*0.65 + 0.46*line(top-1.0,1.3));
            var paint = DARK + light*0.06 + rim*spark((top+7.0)/10.0)*0.48;
            paint += light * (0.1+0.1*sheen)*line(comb(min(q.x,q.y),7.0),1.5);
            if (cover) { paint = lid(q,t,light,sheen); }
            paint += STEEL*line(top+5.5,1.4)*0.68 + rim*line(top+1.0,1.24);
            let block = mix(paint,side,smoothstep(-1.0,0.9,top));
            c = mix(c,block,1.0-smoothstep(-1.1,0.9,sdf));
        }
    }
    let backlight = spark((y-244.0)/19.0)*spark((abs(x)-207.0)/112.0);
    c += edge*backlight*0.12;
    c += STEEL*0.034*spark((y-721.0)/185.0)*spark(x/525.0);
    return vec4f(c,1.0);
}
