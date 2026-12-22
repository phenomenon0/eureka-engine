// Cold open and plain decode comparison. x cues camera, y and z are
// literal tok/s. w stages the two local measurements in order.
fn shot(p: vec2f, t: f32, k: vec4f) -> vec3f {
    let show = sat(k.x);
    var intro = NIGHT;
    if (show<1.0) {
        let center = vec2f(1365,687);
        let q = (p-center)/(1.155+0.051*cos(t*0.4)+0.21*show);
        let turn = 0.51+0.49*smoothstep(-2.0,10.2,t);
        let tilt = 0.437+0.064*sin(0.36*t);
        let bg = atmosphere(p,t,center-vec2f(0,142),MINT);
        let structure = hero(bg,q,t,turn,tilt,0.61-0.53*min(0.0,k.x),0.31+0.24*sin(1.2*t));
        intro = mix(bg,structure,smoothstep(880.0,939.0,p.x));
    }
    if (show<=0.0) { return intro; }
    let base = 730.0;
    let unit = 3.10;
    let level = base-PLAIN_MAX*unit;
    let look = mix(BLUE,GOLD,smoothstep(143.0,790.0,p.x));
    let hue = mix(look,RED,smoothstep(1027.0,1733.0,p.x));
    var col = atmosphere(p,t,vec2f(960,603),STEEL);
    col += floorLight(p,t,vec2f(960,base+12.0),hue);
    let laser = smoothstep(VLLM_LOW,PLAIN_MAX,k.z);
    col += ceiling(p-vec2f(960,level),912.0,GOLD,t,laser)*(0.10+0.83*laser);
    let speeds = vec4f(k.y,k.z,STRATA*sat(k.w),SQ*sat(k.w-1.0));
    for (var j=0; j<4; j++) {
        let tint = array<vec3f,4>(BLUE,GOLD,STEEL,RED)[j];
        let progress = sat(speeds[j]/vec4f(LLAMA_HIGH,PLAIN_MAX,STRATA,SQ)[j]);
        let v = p-vec2f(330.0+420.0*f32(j),base+(1.0-show)*52.0);
        let cam = 0.385+0.057*sin(t*0.32)+0.025*f32(j);
        col = monolith(col,v,t+f32(j)*0.64,vec2f(110,76),cam,0.327,
           unit*speeds[j],unit*vec4f(LLAMA_LOW,VLLM_LOW,0,0)[j],tint,progress);
    }
    let shade = smoothstep(786.0,852.0,p.y);
    col = mix(col,NIGHT,0.89*shade);
    return mix(intro,col,show);
}
