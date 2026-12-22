// Inverse pinhole projection onto a tilted, rotating 16 x 8 substrate.
// Select up to four adjacent solids for each pixel, in depth order.
// Every die has a unique rank. Positions are illustrative and stable,
// the lit count is the rounded uniform-routing estimate from the claims.
fn rank(id: vec2i) -> f32 {
    let n = ((id.x+16*id.y)*53) & 127;
    let v = ((n ^ (n>>3u))*17+19) & 127;
    return f32(v);
}
fn expert(back: vec3f, q: vec2f, id: vec2i, t: f32, count: f32, turn: f32,
          tilt: f32, ink: vec3f) -> vec3f {
    if (id.x<0 || id.x>=16 || id.y<0 || id.y>=8) { return back; }
    let pos = (vec2f(id)-vec2f(7.5,3.5))*49.0;
    let coord = rot(-turn)*pos;
    let p = q-vec2f(coord.x,coord.y*tilt);
    if (abs(p.x)>53.0 || abs(p.y+5.0)>53.0) { return back; }
    let n = rank(id);
    let illum = smoothstep(n,n+1.0,count);
    let r = hash(vec2f(id));
    let h = 6.8+6.1*illum;
    let pr = section(p.x,vec2f(20.7),4.3,turn,tilt);
    let v = p+vec2f(0,h);
    let edge = mask3(v,pr,h);
    let top = faceEdge(v,pr);
    let occlusion = bell(max(0.0,faceEdge(p-vec2f(0.8,3.1),pr))/4.3);
    var c = back*(1.0-occlusion*0.81) + ink*0.28*illum*bell(max(0.0,edge)/10.0);
    if (edge>1.0) { return c; }
    let glimmer = 0.5+0.5*cos(t*2.8+1.2*f32(id.x)+2.4*f32(id.y));
    let gain = 0.70+0.15*r+0.21*glimmer;
    let uv = plane(v,pr);
    let spec = bell((q.x*0.91+0.21*q.y-414.0*sin(0.72*t))/105.0);
    let cut = octagon(uv,vec2f(14.9),1.9);
    let tile = min(tooth(uv.x,7.0),tooth(uv.y,7.0));
    let metal = INK+STEEL*(0.27+0.12*r+0.19*spec);
    let spot = bell((uv.x+0.61*uv.y+7.0)/9.0);
    var cap = metal + STEEL*(0.085*spot - 0.087*stripe(tile,0.69));
    cap += STEEL*0.33*stripe(top+1.4,0.7);
    cap *= 1.0-0.35*stripe(cut,1.1);
    let glow = ink*(0.26+0.81*gain)+ICE*(0.14*spot+0.11*spec);
    let center = ink*0.71+ICE*(0.14*stripe(tile,0.65)+0.22*stripe(cut,1.12));
    cap = mix(cap,glow+center*0.36*cover(cut)+ICE*0.53*stripe(top+1.5,1.1),illum);
    let side = select(0.059,0.16,p.x>12.0);
    var wall = INK+STEEL*(side+0.17*spec)+ink*0.44*illum;
    wall += (STEEL*0.19+ink*illum*0.46)*stripe(p.y-pr.span.y+1.4,1.0);
    wall += STEEL*stripe(tooth(p.x,4.0),0.81)*0.117;
    return mix(c,mix(wall,cap,cover(top)),cover(edge));
}

fn matrix(back: vec3f, v: vec2f, t: f32, count: f32, hue: vec3f, pulse: f32) -> vec3f {
    let yaw = 0.342 + 0.077*sin(0.324*t);
    let tilt = 0.682 + 0.043*cos(0.37*t);
    let k = 1.0/max(0.41,1.0+v.y/1690.0);
    let q = v*k;
    let board = rot(yaw)*vec2f(q.x,q.y/tilt);
    let dims = vec2f(392.0,196.0);
    let shell = section(q.x,dims+30.0,17.0,yaw,tilt);
    let edge = faceEdge(q,shell);
    let ground = faceEdge(q-vec2f(0,39.0),shell);
    let rim = section(q.x,dims+39.0,23.0,yaw,tilt);
    let trace = board - (dims.y-14.0)*vec2f(sign(board.x),0.0);
    var col = back+bus(trace,t,dims.y+2.0,hue,1.3+pulse)*0.81;
    col *= 1.0-0.75*bell(max(0.0,ground)/36.0);
    col += hue*0.19*exp(-abs(ground)/17.0);
    col = plate(col,q-vec2f(0,31),rim,15.0,t,STEEL,0.25,false,0.0);
    col = plate(col,q,shell,24.0,t,hue,0.43+0.5*pulse,false,0.0);
    let lip = octagon(board,dims+3.0,8.0);
    if (edge<0.5) {
        let near = abs(board)-dims;
        let w = max(near.x,near.y);
        let axis = select(board.x,board.y,near.x>near.y);
        let contact = stripe(tooth(axis,6.8),1.84)*stripe(w-16.0,5.8);
        col += hue*0.57*stripe(lip-3.8,1.23);
        col += (GOLD*0.51+ICE*0.10)*contact;
    }
    if (lip<33.0) {
        let tile = board/49.0+vec2f(8,4);
        let lane = min(tooth(board.x,49.0),tooth(board.y,49.0));
        let seq = fract((board.x+board.y)*0.001+0.45*t);
        let route = bell((seq-0.50)/0.067);
        let via = length(vec2f(tooth(board.x,49.0),tooth(board.y,49.0)));
        let wires = stripe(lane,0.78)*(0.14+0.46*route)+stripe(via-2.2,0.8)*0.61;
        let layer = INK*0.58+hue*wires;
        col = mix(col,layer,cover(lip));
        let id = vec2i(floor(tile));
        for (var y=0; y<2; y++) {
            for (var x=0; x<2; x++) {
                col = expert(col,q,id+vec2i(x,y),t,count,yaw,tilt,hue);
            }
        }
    }
    return col;
}
fn shot(p: vec2f, t: f32, k: vec4f) -> vec3f {
    let hue = mix(mix(BLUE,GOLD,smoothstep(8.0,35.0,k.x)),MINT,smoothstep(35.0,52.0,k.x));
    let hot = mix(hue,RED,smoothstep(52.0,82.0,k.x));
    var col = atmosphere(p,t,vec2f(718,529),hot);
    let tile = (p-vec2f(516,485))/0.914;
    col += floorLight(p,t,vec2f(1298,693),STEEL)*0.65;
    let gate = (1.0-smoothstep(492.0,598.0,abs(tile.x)))
        * smoothstep(180.0,289.0,p.y)*(1.0-smoothstep(784.0,862.0,p.y));
    if (gate>0.0) { col = mix(col,matrix(col,tile,t,k.x,hot,k.w),gate); }
    for (var i=0; i<4; i++) {
        let x = 1105.0+203.0*f32(i);
        let v = p-vec2f(x,680.0);
        let tint = array<vec3f,4>(BLUE,GOLD,MINT,RED)[i];
        let value = vec4f(M1,T5,T8,T16)[i];
        let live = sat(k.y-f32(i));
        let focus = bell(k.z-f32(i));
        col = monolith(col,v,t+f32(i)*0.39,vec2f(54.0,43.0),0.45+0.066*sin(0.35*t),0.40,
                       value*1.39*live,0.0,tint*(0.72+focus*0.28),live);
        col += tint*focus*pool(v+vec2f(0.0,value*1.39*live),vec2f(81.0,55.0))*0.15;
    }
    let footer = mix(794.0,713.0,smoothstep(929.0,1032.0,p.x));
    return mix(col,NIGHT,0.93*smoothstep(footer,footer+66.0,p.y));
}
