// Smoked optical glass cast over a machined socket. The upper, brighter
// section of a range starts at its measured lower endpoint.
fn monolith(back: vec3f, p: vec2f, t: f32, radius: vec2f, turn: f32, tilt: f32,
            height: f32, low: f32, tint: vec3f, light: f32) -> vec3f {
    if (abs(p.x)>6.0*radius.x) { return back; }
    let cut = radius.x*0.146;
    let pr = section(p.x,radius,cut,turn,tilt);
    let wide = section(p.x,radius+radius.x*0.157,cut+4.0,turn,tilt);
    let h = max(0.0,height);
    let air = pool(p+vec2f(0.0,h*0.55),vec2f(1.39*wide.halfX,max(64.0,h*0.74)));
    let radial = pool(p,vec2f(1.62*wide.halfX,79.0));
    var col = back+tint*light*(0.081*air+0.10*radial);
    let xt = p.x/pr.halfX;
    let reflection = (0.064+0.14*light)*bell((p.y-18.0)/98.0)*smoothstep(0.0,24.0,p.y);
    let fall = 1.0-smoothstep(0.86,1.28,abs(xt));
    col += tint*reflection*(fall+0.75*bell((abs(xt)-0.9)/0.17));
    col *= 1.0-0.73*bell(max(0.0,faceEdge(p-vec2f(0,13),wide))/13.0);
    col = plate(col,p,wide,16.0,t,mix(STEEL,tint,0.34+light*0.66),0.06+0.83*light,false,0.0);
    let q = p+vec2f(0,h);
    let dist = mask3(q,pr,h);
    let top = faceEdge(q,pr);
    let frontY = pr.span.y;
    let on = smoothstep(0.0,10.0,h);
    col += tint*on*(0.085*exp(-abs(dist)/24.0)+0.16*exp(-abs(top)/20.0));
    if (dist > 1.0 || h < 0.1) { return col; }

    let z = sat((frontY-p.y)/max(h,1.0));
    let edge = abs(p.x)-pr.halfX;
    let corner = (radius.x-0.5*cut)*pr.rotCS.x-(radius.y-0.5*cut)*pr.rotCS.y;
    let dx = p.x-corner;
    let w = 0.5*cut*(pr.rotCS.x+pr.rotCS.y);
    let right = smoothstep(-w,w,dx);
    let mid = stripe(dx,w);
    let band = p.y-frontY+low;
    let inRange = select(1.0,1.0-smoothstep(-1.25,1.25,band),low>0.01);
    let wall = 0.78-0.41*right+0.20*bell((xt+0.63)/0.34);
    let diag = xt+0.0022*p.y+sin(t*0.61+turn*4.5);
    let shine = bell(diag/0.225)+0.44*bell((diag-0.41)/0.046);
    let window = smoothstep(-0.015,0.015,diag-0.22)*bell((diag-0.22)/0.43);
    let rim = bell((edge+2.8)/4.5)+0.67*bell((abs(dx)-w)/4.0);
    let fresnel = exp(edge/24.0)+0.59*exp(-abs(dx)/17.0);
    let glitter = tooth(p.x+0.43*p.y,11.0);
    let floorFade = smoothstep(0.0,0.18,z);
    let density = (0.34+0.66*inRange)*(0.33+0.55*z+0.11*floorFade);
    let core = tint*tint*0.79+tint*0.33;
    var side = back*0.32 + INK + core*(wall*density+0.165*fresnel);
    // Vertical polished facets, silver foil and an internal reflected
    // second caustic. The moving window is continuous across the top.
    side += STEEL*(0.091*shine+0.082*window+0.059*right);
    side += (tint+ICE*0.22)*(0.40*rim+0.16*mid+0.041*stripe(glitter,0.74)*(1.0-inRange));
    side += ICE*(0.47*stripe(abs(dx)-w,0.86)+0.33*stripe(edge+2.9,1.1));
    side += tint*(0.32*stripe(edge+10.0,1.0)+0.37*stripe(dx-w-6.0,0.94));
    let backEdge = p.y-pr.span.x;
    side += tint*0.27*exp(-abs(backEdge)/9.0)*floorFade;
    let caustic = q.y-frontY;
    side += tint*(0.32*exp(-abs(caustic)/17.0)+0.16*stripe(caustic-9.0,1.35));
    side += (ICE*0.41+tint*0.64)*stripe(p.y-frontY+3.0,1.5);
    if (low > 0.01) {
        side += (tint+ICE*0.55)*(0.66*stripe(band,1.37)+0.16*bell(band/8.0));
    }
    let uv = plane(q,pr);
    let e = octagon(uv,radius,cut);
    let facet = bell((uv.x+uv.y*0.73-radius.x*sin(t*0.79))/max(6.0,radius.x*0.27));
    var cap = tint*(0.78+0.23*facet) + ICE*(0.17+0.33*facet+0.16*shine);
    cap += tint*stripe(e+10.0,1.47)+ICE*0.54*stripe(e+7.8,1.24);
    cap += ICE*(0.48*stripe(top+0.88,1.48)+0.067*stripe(tooth(uv.y,6.0),0.8));
    let solid = mix(side,cap,cover(top));
    let dotX = 0.72*pr.halfX*sin(t*0.73+2.4*turn);
    col = mix(col,solid,cover(dist)*on);
    return col+glint(vec2f(p.x-dotX,caustic),tint,0.96)*on;
}

// Ceiling sheet with a vertical curtain of scattered light beneath it.
// Can pass behind a tower, or cast a thin optical intersection on it.
fn ceiling(p: vec2f, width: f32, tint: vec3f, t: f32, focus: f32) -> vec3f {
    let x = p.x/width;
    let depth = 1.0-x*x;
    let mask = 1.0-smoothstep(0.84,1.03,abs(x));
    let front = abs(p.y-0.2);
    let back = p.y+18.0+9.0*depth;
    let line = (0.43*stripe(front,0.99)+0.21*stripe(back,0.69));
    let plane = cover(max(p.y,-back));
    let caustic = bell((x-0.81*sin(t*0.59))/0.148);
    let light = (0.14+0.22*focus)*bell(p.y/16.0)+0.09*plane;
    let column = smoothstep(-8.0,0.0,p.y)*exp(-max(0.0,p.y)/92.0);
    let scatter = (0.07+0.071*caustic)*column;
    return mask*((tint+ICE*0.39)*line*(0.92+0.45*caustic)+tint*(light+scatter))
        + glint(vec2f(p.x-width*0.81*sin(t*0.59),p.y),tint,1.3)*(0.34+0.2*focus);
}
