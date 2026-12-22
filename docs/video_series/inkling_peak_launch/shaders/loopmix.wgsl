// Project 64 samples in a slowly turning 8 x 8 field. This is an
// illustration of redistribution, not a plot of measured activations.
fn sampleNode(id: vec2f, t: f32, spread: f32, m: mat2x2f) -> vec3f {
    let v = (id-3.5)*61.0;
    let q = m*v;
    let seed = hash(id+vec2f(1.0,9.0));
    let phase = 0.63*id.x+0.76*id.y-t*1.42;
    let bulge = exp(-dot(v,v)/56000.0);
    let spike = select(0.0,170.0+78.0*seed,
       (id.x==2.0 && id.y==3.0) || (id.x==6.0 && id.y==1.0) || (id.x==5.0 && id.y==5.0));
    let before = 43.0+seed*32.0+spike+9.0*cos(phase);
    let after = 78.0+bulge*101.0+sin(phase)*16.0+cos(q.x*0.027+t)*12.0;
    let h = mix(before,after,spread);
    return vec3f(q.x,q.y*0.463-h,h);
}

fn lattice(back: vec3f, p: vec2f, t: f32, power: f32, spread: f32) -> vec3f {
    if (abs(p.x)>490.0 || p.y>277.0 || p.y< -559.0) { return back; }
    let yaw = 0.54+0.32*sin(0.238*t-0.5)+0.27*spread;
    let tint = mix(BLUE,MINT,spread);
    let base = section(p.x,vec2f(264.0),21.0,yaw,0.463);
    let m = rot(-yaw);
    let coords = plane(p,base);
    var col = back+bus(coords,t,265.0,tint,0.68)*0.61;
    col *= 1.0-0.83*bell(max(0.0,faceEdge(p-vec2f(0,27),base))/21.0);
    col = plate(col,p,base,22.0,t,tint,0.29,true,0.0);
    let inside = octagon(coords,vec2f(237.0),14.0);
    col = mix(col,INK+STEEL*0.057+tint*(0.04+0.046*stripe(tooth(coords.x,7.2),1.1)),cover(inside));
    var light = vec3f(0.0);
    var beads = vec3f(0.0);
    let focus = 0.62+0.38*power;
    for (var j=0; j<8; j++) {
        for (var i=0; i<8; i++) {
            let index = vec2f(f32(i),f32(j));
            let v = sampleNode(index,t,spread,m);
            let h = v.z;
            let q = p-v.xy;
            if (abs(q.x)>105.0) { continue; }
            let z = (v.y+h)/150.0;
            let hot = smoothstep(190.0,260.0,h)*(1.0-spread);
            let hue = mix(mix(tint,CYAN,0.22+0.16*z),mix(GOLD,RED,0.51),hot);
            let d = length(q);
            let r = 6.7+1.66*z+2.1*hot;
            if (q.y> -98.0 && q.y<h+20.0) {
                let b = q-vec2f(0,h);
                let path = max(-q.y,b.y);
                let voltage = 0.5+0.5*sin(t*3.9+0.028*q.y+2.7*f32(j)+f32(i));
                let wave = 0.34*pow(voltage,6.0);
                let fiber = (0.29+wave)*stripe(q.x,1.06)+0.077*bell(q.x/7.0);
                light += hue*fiber*cover(path)*focus;
                let contact = length(b*vec2f(1.0,2.2));
                light += hue*(0.58*stripe(contact-7.0,1.7)+0.22*bell(contact/16.0));
            }
            if (i<7) {
                let next = sampleNode(index+vec2f(1,0),t,spread,m);
                let side = segment(p,v.xy,next.xy);
                light += hue*(0.46*stripe(side,0.91)+0.095*bell(side/5.3))*focus;
            }
            if (j<7) {
                let next = sampleNode(index+vec2f(0,1),t,spread,m);
                let side = segment(p,v.xy,next.xy);
                light += hue*(0.41*stripe(side,0.91)+0.095*bell(side/5.3))*focus;
            }
            let halo = exp(-d/(2.2*r));
            let sphere = cover(d-r);
            let spot = pool((q/r)+vec2f(0.28,0.39),vec2f(0.49));
            beads += hue*halo*0.49*focus + (hue*(0.69+0.34*z)+ICE*(0.12+spot))*sphere;
            beads += ICE*0.41*stripe(d-r+0.62,0.87);
        }
    }
    col += beads + light*0.89;
    let shade = smoothstep(400.0,490.0,abs(p.x)) + smoothstep(203.0,277.0,p.y)
        + smoothstep(443.0,558.0,-p.y);
    return mix(col,back,sat(shade));
}

fn grades(back: vec3f, p: vec2f, t: f32, k: vec4f) -> vec3f {
    let turn = 0.69+sin(t*0.33)*0.19;
    let tilt = 0.412;
    let s = section(p.x,vec2f(169.0),16.0,turn,tilt);
    let board = plane(p,s);
    let pad = section(p.x,vec2f(183.0),18.0,turn,tilt);
    var col = back+bus(board,t,188.0,BLUE,0.47)*0.49;
    col *= 1.0-0.82*bell(max(0.0,faceEdge(p-vec2f(0,8),pad))/18.0);
    col = plate(col,p,pad,17.0,t,STEEL,0.35,false,0.0);
    for (var i=0; i<3; i++) {
        let f = f32(i);
        let power = vec3f(sat(k.z-2.0),sat(k.z-1.0),sat(k.z))[i];
        let tint = array<vec3f,3>(STEEL*0.47,BLUE,MINT)[i];
        let base = p+vec2f(0,34.0+f*(88.0+56.0*sat(k.z)));
        let mat = mix(STEEL*0.63,tint,power);
        let warm = mix(mat,GOLD,power*select(0.0,0.86,i==2));
        let field = pool(base,vec2f(232.0,90.0));
        col += mat*field*0.14*power;
        col = plate(col,base,s,21.0,t+f,warm,power*0.49,false,0.0);
        col = plate(col,base+vec2f(0,31),s,19.0,t+f,mat,0.66*power,false,0.0);
        col = plate(col,base+vec2f(0,63),s,24.0,t+f,mat,0.87*power,true,0.0);
    }
    let beam = p.y+550.0-k.w*697.0;
    let gate = smoothstep(0.0,0.1,k.w)*(1.0-smoothstep(0.89,1.0,k.w));
    let thru = abs(p.x);
    let rim = (1.0-smoothstep(209.0,310.0,thru))*gate;
    let light = beam+0.09*p.x;
    col += rim*(filament(light,BLUE,2.6)+BLUE*0.41*bell(light/34.0));
    col += rim*glint(vec2f(p.x+166.0,light),BLUE,2.5);
    return col;
}

fn shot(p: vec2f, t: f32, k: vec4f) -> vec3f {
    let tint = mix(BLUE,MINT,k.y);
    var col = atmosphere(p,t,vec2f(770,533),tint);
    col += 0.52*floorLight(p,t,vec2f(838,709),BLUE);
    let focus = sat(k.z);
    let zoom = 1.02-0.095*focus;
    let left = (p-vec2f(496.0-23.0*focus,641.0))/zoom;
    col = lattice(col,left,t,k.x,k.y);
    let right = p-vec2f(1197,750);
    let mask = smoothstep(876.0,990.0,p.x)*(1.0-smoothstep(1416.0,1540.0,p.x));
    if (mask>0.0) {
        let strength = (0.64+0.36*focus)*mask;
        col = mix(col,grades(col,right,t,k),strength);
    }
    return mix(col,NIGHT,0.92*smoothstep(852.0,924.0,p.y));
}
