// Three die banks. The screen-space ring is the projected path of a
// circular orbit. Split it at the two depth crossings to occlude the back.
fn orbit(p: vec2f, t: f32, fore: bool, light: f32, radius: f32) -> vec3f {
    let q = rot(-0.23)*p;
    if ((q.y>=0.0)!=fore || light<0.001) { return vec3f(0); }
    let u = q*vec2f(1.0,2.80);
    let r = length(u);
    let unit = max(1.0, length(u*vec2f(1.0,2.8))/max(0.1,r));
    let d = (r-radius)/unit;
    let a = atan2(u.y,u.x+0.0001);
    let pulse = 0.5+0.5*cos(3.0*(a+t*1.75));
    let ray = pow(pulse,11.0);
    let hue = mix(AMBER,GOLD,0.42+0.56*ray);
    var c = filament(d,hue,1.6)*(0.34+0.68*ray);
    c += hue*(0.23*stripe(d-8.2,0.78)+0.081*exp(-abs(d)/20.0));
    c += ICE*bell(d/3.2)*pow(pulse,130.0);
    let beads = tooth((a+t*1.75)*radius,radius*TAU/3.0);
    c += glint(vec2f(beads,d),GOLD,0.95);
    return light*c;
}

// Analytic integral over a cylindrical emissive volume. The projected
// chord gives the absorption distance. Slow, axial convection disturbs it.
fn plume(p: vec2f, h: f32, r: f32, t: f32, hue: vec3f, strength: f32) -> vec3f {
    let x = p.x/r;
    let a = sat(-p.y/max(h,0.1));
    let chord = sqrt(max(0.0,1.0-x*x));
    let b = chord*r*0.36;
    let atTop = p.y+h;
    let end = max(p.y-b,-atTop-b);
    let f = 0.50+0.50*sin(p.x*0.19+1.5*sin(t*1.3+p.x*0.047+0.012*p.y));
    let shaft = 0.16+0.35*f*f+0.19*hash(vec2f(floor(p.x*0.5),3.0));
    let clear = 0.5+0.5*cos(TAU*(3.0*a-1.1*t+x*0.014));
    let edge = 1.0-smoothstep(0.98,1.04,abs(x));
    let rim = length(vec2f(p.x,atTop/0.36))-r;
    let base = length(p*vec2f(1.0,2.77))-r;
    var c = (hue*0.92+ICE*0.092)*chord*(0.21+shaft+0.35*a+0.13*clear)*cover(end);
    c += hue*(0.18+0.32*abs(x))*edge*cover(end);
    c += hue*exp(-abs(abs(p.x)-r)/11.0)*cover(end)*0.42;
    c += hue*pool(p+vec2f(0,0.54*h),vec2f(r*2.12,0.7*h+24.0))*0.38;
    c += (ICE*0.51+hue)*stripe(rim,2.3)+hue*0.57*exp(-abs(rim)/18.0);
    c += hue*stripe(base,2.3)+hue*0.68*exp(-abs(base)/12.0);
    let spark = bell((fract(0.52*t+hash(vec2f(floor(p.x/4.0),6.0)))-a)*22.0);
    c += ICE*stripe(tooth(p.x,4.0),0.65)*0.23*edge*spark*cover(end);
    return strength*c;
}
fn bank(back: vec3f, p: vec2f, t: f32, k: vec4f, index: i32) -> vec3f {
    let center = index==1;
    let first = index==0;
    let open = sat(k.x);
    let loopPower = k.y;
    let heat = k.z;
    let ratio = k.w;
    let hue = select(mix(BLUE,MINT,select(0.30,heat,first)),mix(GOLD,RED,heat),center);
    let radius = select(141.0,165.0,center);
    let yaw = 0.757+0.168*sin(t*0.34+f32(index)*0.66);
    let angle = 0.392+0.027*cos(t*0.43);
    let n = select(6,12,center);
    let pitch = select(14.2+10.5*open,13.5+7.5*open+8.5*loopPower-14.0*heat,center);
    let thick = min(12.8,pitch-1.9);
    let space = (f32(n)-1.0)*pitch;
    let top = p+vec2f(0.0,space+32.0);
    let board = rot(yaw)*vec2f(p.x,p.y/angle);
    let pad = octagon(board,vec2f(radius+25.0),13.0);
    var col = back + bus(board, t, radius+18.0,hue,0.84)*0.71;
    col *= 1.0-0.68*bell(max(0.0,pad)/34.0);
    col += hue*0.18*exp(-abs(pad)/19.0);
    col += hue*pool(p+vec2f(0,space*0.6),vec2f(radius*1.42,space+36.0))*0.118;
    let ring = p+vec2f(0,space*0.49+31.0);
    let amp = loopPower*(1.0-heat*0.64);
    if (center) { col += orbit(ring,t,false,amp,306.0); }
    let support = section(p.x,vec2f(radius+18.0),14.0,yaw,angle);
    col = plate(col,p+vec2f(0,14),support,21.0,t,hue,0.16,false,0.0);
    let pr = section(p.x,vec2f(radius),13.0,yaw,angle);
    if (abs(p.x)<pr.halfX+60.0) {
        for (var i=0; i<n; i++) {
            let u = f32(i)/f32(n);
            let q = p+vec2f(0.0,32.0+f32(i)*pitch);
            // Circular phase keeps the travelling light continuous at the wrap.
            let phase = abs(fract(t*0.51-f32(index)*0.21)-u);
            let visit = bell(min(phase,1.0-phase)*5.3);
            let hot = 0.095+0.24*open+0.47*visit+select(0.0,loopPower*0.075,center);
            let ink = mix(STEEL,hue,0.44+0.56*sat(open+visit));
            col = plate(col,q,pr,thick,t+u,ink,hot,i==n-1,0.0);
        }
    }
    if (center) {
        let oq = rot(-0.23)*ring;
        let v = oq*vec2f(1.0,2.8);
        let dist = (length(v)-306.0) * length(v) / max(0.1,length(v*vec2f(1.0,2.8)));
        col *= 1.0 - 0.81*amp*bell(dist/13.5)*smoothstep(0.0,33.0,oq.y);
        col += orbit(ring,t,true,amp,306.0)*1.32;
        col += plume(top,322.0*ratio,70.0,t,RED,ratio*0.82);
    } else if (first) {
        col += plume(top,322.0*heat/KL_RATIO,46.0,t,MINT,heat*0.82);
    }
    return col;
}

fn shot(p: vec2f, t: f32, k: vec4f) -> vec3f {
    var col = atmosphere(p,t,vec2f(960,584),mix(BLUE,GOLD,k.y));
    let y = 759.0;
    col += floorLight(p,t,vec2f(960,y),STEEL)*0.78;
    for (var i=0; i<3; i++) {
        let d = p-vec2f(375.0+585.0*f32(i),y);
        let edge = smoothstep(276.0,473.0,abs(d.x));
        if (edge<1.0) { col = mix(bank(col,d,t,k,i),col,edge); }
    }
    return mix(col,NIGHT,0.89*smoothstep(846.0,915.0,p.y));
}
