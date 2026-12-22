// Same die as the opening. Three successive energy pulses run along
// the stack and the exploded layers settle at the build verification.
fn signature(p:vec2f,t:f32,k:vec4f) -> vec3f {
    let angle = 0.745+0.38*sin(0.246*t-0.85);
    let tilt = 0.47+0.055*cos(t*0.28+0.43);
    let origin = vec2f(1364.0,574.0-39.0*k.w);
    let charge = k.x+0.77*k.y+0.68*k.z;
    let key = mix(BLUE,MINT,0.55+0.26*k.w);
    let bg = atmosphere(p,t,origin-vec2f(0,119),key);
    let zoom = 1.06+0.064*smoothstep(0.0,15.0,t)+0.018*charge;
    let q = (p-origin)/zoom;
    let lift = 0.85-0.51*k.w+0.16*charge;
    var col = hero(bg,q,t,angle,tilt,lift,0.16+charge*0.88);
    let light = k.x*MINT+k.y*GOLD+k.z*BLUE;
    col += light*0.129*pool(q+vec2f(0,94),vec2f(366.0,142.0));
    let under = smoothstep(759.0,866.0,p.y);
    let field = smoothstep(789.0,979.0,p.x)*smoothstep(77.0,138.0,p.y);
    return mix(bg,col,field*(1.0-0.95*under));
}

// Both sides of the luma dissolve use the same local clock, view and
// endpoints. Highlights linger on the crystal while the socket resolves.
// This keeps geometry continuous even at the first and last luma sample.
fn shot(p:vec2f,t:f32,k:vec4f) -> vec3f {
    let f = vc.frame.z-RELAY_OFFSET;
    if (f<0.0) { return memoryImage(p,t,k); }
    if (f>=RELAY_SPAN) { return signature(p,t,k); }
    let a = memoryImage(p,(f+RELAY_START)/30.0,vec4f(64,1,1,2));
    let b = signature(p,f/30.0,vec4f(0.0));
    let u = f/(RELAY_SPAN-1.0);
    let luma = sat(dot(a,vec3f(0.2126,0.7152,0.0722)));
    let lead = select(-0.042,0.042,RELAY_OFFSET>0.0);
    let fade = smoothstep(0.0,1.0,u+(lead-0.15*luma)*sin(3.1415926*u));
    return mix(a,b,fade);
}
