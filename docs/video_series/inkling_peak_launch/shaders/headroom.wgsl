// VRAM is not a subtraction of file size from the 24 GB product name.
// Render the cartridge and the reported free memory independently against
// the usable capacity. The intervening smoked band stays unallocated here.
fn vessel(back: vec3f, p: vec2f, t: f32, state: f32) -> vec3f {
    let h = 485.0;
    let tilt = 0.356;
    let turn = 0.53+0.093*sin(t*0.32);
    let size = vec2f(151,108);
    let glass = section(p.x,size,20.0,turn,tilt);
    let inner = section(p.x,size-11.0,15.0,turn,tilt);
    let base = section(p.x,size+20.0,24.0,turn,tilt);
    let cap = section(p.x,size+5.0,22.0,turn,tilt);
    let bal = sat(state);
    let turbo = sat(state-1.0);
    let release = sat(state-2.0);
    let file = mix(mix(FILE_SQ,FILE_B,bal),FILE_T,turbo);
    let free = mix(mix(FREE_SQ,FREE_B,bal),FREE_T,release);
    let weights = (h-12.0)*(file/VRAM);
    let space = (h-12.0)*(free/VRAM);
    let tint = mix(mix(RED,GOLD,bal),BLUE,turbo);
    let above = mix(RED,MINT,bal);
    let bottom = p+vec2f(0.0,6.0);
    let reservoir = p+vec2f(0.0,h-6.0);
    let q = p+vec2f(0,h);
    let board = plane(p,base);
    var col = back + bus(board,t,194.0,tint,0.73)*0.67;
    let dist = mask3(q,glass,h);
    let b = faceEdge(p-vec2f(0,14.0),base);
    let strand = abs(p.x)-glass.halfX;
    let lift = pool(p+vec2f(0,h-space*0.6),vec2f(221.0,51.0+space));
    col += above*(0.198+0.148*release)*lift;
    col += tint*(pool(p,vec2f(257,136))*0.235);
    col *= 1.0-0.79*bell(max(0.0,b)/22.0);
    col = plate(col,p,base,22.0,t,tint,0.59,true,0.0);
    let m = p+vec2f(0.0,weights+6.0);
    let wh = mask3(m,inner,weights);
    let sp = mask3(reservoir,inner,space);
    let foot = faceEdge(reservoir-vec2f(0,space),inner);
    let face = faceEdge(q,glass);
    let weightTop = faceEdge(m,inner);
    let corner = glass.rotCS.x*(size.x-10.0)-glass.rotCS.y*(size.y-10.0);
    let side = smoothstep(-14.0,14.0,p.x-corner);
    let bend = p.x-corner;
    let shine = bell((p.x+83.0-0.17*p.y-139.0*sin(t*0.57))/43.0);
    // Back wall and interior reflections.
    col += (tint*0.091+STEEL*0.084)*exp(-abs(dist)/12.0);
    if (dist<1.0) {
        let c = p.x / glass.halfX;
        col = mix(col,INK+STEEL*0.15+ICE*shine*0.084,0.72*cover(dist));
        let z = bottom.y-inner.span.y;
        let steps = tooth(z,13.5);
        let fibre = tooth(field(p,inner,h).x,6.1);
        let lower = saturate(-z/weights);
        var wafers = INK+tint*(0.28+0.27*lower-0.13*side+0.135*shine);
        wafers += (tint*0.43+ICE*0.062)*stripe(steps,1.29);
        wafers += STEEL*(0.068*stripe(fibre,1.34)+0.10*shine);
        wafers *= 1.0-0.56*stripe(steps-2.8,1.2);
        let key = 0.31+0.21*shine;
        let lid = tint*(0.47+0.24*key)+STEEL*(0.12+0.18*key);
        wafers = mix(wafers,lid,cover(weightTop));
        wafers += (tint+ICE*0.39)*stripe(weightTop,1.7);
        wafers += tint*(0.34*bell(weightTop/9.0)+0.17*bell(wh/18.0));
        col = mix(col,wafers,cover(wh));

        // The upper fill is a luminous volume with a visible rear meniscus.
        let u = reservoir.y-inner.span.y;
        let density = sat(u/space);
        let wave = 0.5+0.5*cos(t*1.33+0.011*p.y+0.027*p.x);
        let fibre2 = hash(vec2f(floor(p.x/2.0),9.0));
        let glide = bell((fract(t*0.43+fibre2)-density)/0.056);
        let energy = 0.28+0.29*pow(density,2.0)+0.071*wave+0.081*shine;
        let fill = above*(energy+0.086*fibre2-0.17*side+glide*fibre2*0.217*release);
        col += cover(sp)*(fill+ICE*0.06);
        col += (ICE*0.62+above*0.89)*stripe(foot,1.74);
        col += above*0.36*exp(-abs(foot)/17.0);
        // Clear fused-silica outer shell with a narrow specular bevel.
        let ridge = abs(bend)-13.0;
        let edge = min(abs(strand+2.0),abs(ridge));
        let glassLight = 0.19*bell(strand/8.0)+0.16*bell(ridge/9.0);
        let strip = 0.073*stripe(bend,12.7)+0.067*stripe(strand+7.0,4.1);
        let curtain = (0.049+0.032*wave)*bell((c+0.59)/0.21);
        let tick = stripe(tooth(q.y-glass.span.y+8.0,(h-16.0)/24.0),0.88);
        col += ICE*(0.41*stripe(edge,1.0)+glassLight+strip+curtain+0.07*shine);
        col += ICE*0.62*tick*stripe(strand+26.0,8.1)*stripe(p.y-glass.span.y+h*0.5,h*0.5-5.0);
        col += STEEL*stripe(strand+10.0,1.26);
        let lidGlass = STEEL*0.118+above*0.063+ICE*0.14*shine;
        col += cover(face)*lidGlass;
    }
    let rim = faceEdge(q,cap);
    col += ICE*(0.67*stripe(rim,1.7)+0.39*stripe(rim+4.0,1.1));
    col += above*(0.23*exp(-abs(rim)/14.0)+0.31*stripe(rim+9.0,1.2));
    col += glint(vec2f(p.x-110.0*sin(t*0.87),q.y-cap.span.y),above,1.26);
    return col;
}

fn shot(p: vec2f, t: f32, k: vec4f) -> vec3f {
    let base = 748.0;
    let unit = 2.99;
    let q = p-vec2f(593,base-PLAIN_MAX*unit);
    let hue = mix(BLUE,MINT,smoothstep(420.0,1413.0,p.x));
    var col = atmosphere(p,t,vec2f(1030,571),hue);
    col += floorLight(p,t,vec2f(955,base),hue);
    let flash = 0.89*bell((k.y-0.88)*8.0)+0.86*bell((k.z-0.86)*8.0);
    col += ceiling(q,585.0,GOLD,t,flash);
    for (var i=0; i<4; i++) {
        let x = 200.0+262.0*f32(i);
        let v = p-vec2f(x,base);
        let hueBar = array<vec3f,4>(BLUE,STEEL,GOLD,MINT)[i];
        let h = vec4f(LLAMA_HIGH,PLAIN_MAX,BALANCED,TURBO)[i];
        let amount = vec4f(sat(k.x*1.23),sat((k.x-0.18)*1.22),k.y,k.z)[i];
        let rate = select(amount,1.0,amount>0.999);
        col = monolith(col,v,t+f32(i),vec2f(74,55),0.39+0.07*sin(t*0.3),0.343,
          h*unit*rate,vec4f(LLAMA_LOW,VLLM_LOW,0,0)[i]*unit,hueBar,rate);
        if (i>=2) {
            let cut = (amount*h-PLAIN_MAX)*unit;
            col += glint(vec2f(v.x+62.0,q.y),hueBar,2.16)*bell(cut/20.0);
            col += filament(q.y,GOLD,0.84)*0.42*stripe(v.x,87.0)*smoothstep(-6.0,4.0,cut);
        }
    }
    let glass = p-vec2f(1518,base+4.0);
    let gate = 1.0-smoothstep(260.0,410.0,abs(glass.x));
    if (gate>0.0) { col = mix(col,vessel(col,glass,t,k.w),gate); }
    let footer = mix(789.0,825.0,smoothstep(1110.0,1330.0,p.x));
    return mix(col,NIGHT,0.91*smoothstep(footer,footer+76.0,p.y));
}
