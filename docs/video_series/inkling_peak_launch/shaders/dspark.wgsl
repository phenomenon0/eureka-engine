// The travelling wave runs along the physical lane including the bends.
// A close-up of the centre contact pulls back into three instrument plinths.
fn photons(uv: vec2f, t: f32, light: f32) -> vec3f {
    let x = uv.x;
    let y = uv.y - clamp(x+793.0,0.0,120.0)+clamp(x+315.0,0.0,120.0)
                -clamp(x-249.0,0.0,128.0)+clamp(x-750.0,0.0,128.0);
    let track = floor((y+230.0)/17.0);
    let h = hash(vec2f(track,7.0));
    let d = y+221.5-track*17.0;
    let visible = 1.0-smoothstep(150.0,249.0,abs(y));
    let u = x+0.4142*(clamp(x+793.0,0.0,120.0)+clamp(x+315.0,0.0,120.0)
            +clamp(x-249.0,0.0,128.0)+clamp(x-750.0,0.0,128.0));
    let shift = (u+1220.0-552.0*h)/2370.0;
    let wave = fract(t*0.57-shift+0.29)-0.25;
    let fire = (exp(-max(0.0,wave)*9.6)*smoothstep(-0.036,-0.002,wave))*light;
    let streak = bell(wave/0.019);
    let hole = length(vec2f(tooth(x+670.0*h,421.0),d));
    let metal = (0.18*GOLD+0.12*STEEL)*stripe(d,1.64);
    let spot = stripe(hole-4.8,1.23)*GOLD*0.53;
    let runner = mix(AMBER,GOLD,h);
    var c = metal+spot+STEEL*stripe(d-4.0,0.87)*0.097;
    c += runner*stripe(d,1.85)*fire+(runner+ICE*0.69)*streak*bell(d/3.8);
    c += runner*(0.29*fire+0.23*streak)*bell(d/8.0);
    return c*visible;
}

fn oval(p: vec2f, radius: f32, tilt: f32) -> f32 {
    let v = p*vec2f(1.0,1.0/tilt);
    let mag = length(v);
    return (mag-radius)*max(1.0,mag)/max(1.0,length(v*vec2f(1.0,1.0/tilt)));
}

// Turned metal stock with lathe marks, radial slots and a frosted lens.
fn collar(back: vec3f,p: vec2f, radius: f32, height: f32, tilt: f32, t: f32,
          hue: vec3f, charge: f32, lens: bool) -> vec3f {
    let top = oval(p,radius,tilt);
    let low = oval(p-vec2f(0,height),radius,tilt);
    let edge = select(top,select(abs(p.x)-radius,low,p.y>height),p.y>0.0);
    let v = p*vec2f(1,1.0/tilt);
    let r = length(v);
    let x = p.x/radius;
    let c = sqrt(max(0.0,1.0-x*x));
    let bend = p.y-tilt*c*radius;
    let hotspot = -0.39+0.32*sin(t*0.77);
    let beam = bell((x-hotspot)/0.13)+0.61*bell((x-hotspot-0.26)/0.035);
    let window = bell((x-0.84)/0.11)+0.39*bell((x+0.88)/0.072);
    let power = (0.23+charge*0.81);
    let shaft = bell(max(0.0,abs(p.x)-radius)/18.0)*exp(-abs(bend-height)/17.0);
    var col = back+hue*0.26*power*shaft;
    if (edge>1.0) { return col; }
    let arc = asin(clamp(x,-0.998,0.998))*radius;
    let grooves = stripe(tooth(arc,7.45),1.66)*stripe(bend-height*0.46,height*0.25);
    let spec = 0.10+0.40*beam+0.31*window+0.13*bell(x/0.32);
    var wall = INK+STEEL*spec+ICE*(0.025*stripe(tooth(bend,3.4),0.66));
    wall += hue*(0.12+power*0.086)*bell((x-hotspot)/0.37);
    wall *= (1.0-0.64*grooves)*(0.87+0.13*bell((bend-2.0)/7.0));
    wall += (hue*power+ICE*0.25)*(stripe(bend-height+3.2,2.33)+0.26*stripe(bend-1.0,0.83));
    wall += ICE*(0.55*stripe(bend-height+2.0,0.74)+0.45*stripe(bend-0.7,0.93));
    let theta = atan2(v.y,v.x+0.0001);
    let knurl = tooth(theta*radius,TAU*radius/84.0);
    let fan = 0.5+0.5*cos(2.0*theta+0.78*sin(t*0.81)+0.8);
    let coating = 0.31*pow(fan,5.0)+0.16*pow(1.0-fan,3.0);
    var face = INK+STEEL*(0.16+coating+0.052*stripe(tooth(r,5.7),1.02));
    face += hue*(0.23*stripe(r-radius+16.0,1.57)+power*0.71*stripe(top+1.25,1.21));
    face += ICE*0.63*stripe(top+3.3,0.74);
    if (lens) {
        let core = r-radius*0.73;
        let l = 0.59*(1.0-smoothstep(0.0,radius*0.83,r))+0.24*beam;
        let tint = (hue+0.17*ICE)*(l+0.17)*power;
        face = mix(face,INK+tint+STEEL*(0.12*coating+0.093*window),cover(core));
        face += hue*power*(0.48*exp(-abs(core)/7.0)+0.75*stripe(core,2.3));
        face += hue*(0.46+charge*0.32)*stripe(knurl,1.1)*stripe(r-radius*0.884,5.57);
        face += ICE*charge*0.24*bell(core/4.0);
    }
    return mix(col,mix(wall,face,cover(top)),cover(edge));
}

// A gold iris opens on the circuit board. Three nested collars rise from
// the flush socket. The PCB stays occluded by the metal at every height.
fn podium(back: vec3f, p: vec2f, t: f32, hue: vec3f, tilt: f32, lit: f32, phase: f32) -> vec3f {
    if (phase<=0.0) { return back; }
    let stage = smoothstep(vec3f(0.35,0.43,0.54),vec3f(0.69,0.83,1.00),vec3f(phase));
    let d = oval(p-vec2f(0,14),242.0,tilt);
    var col = back*(1.0-0.84*bell(max(0.0,d)/23.0));
    col += hue*bell(d/15.0)*(0.08+0.22*lit);
    let low = p-vec2f(0,14.0*(1.0-stage.x));
    let mid = low+vec2f(0,40.0*stage.y);
    let q = mid+vec2f(0,(33.0+19.0*lit)*stage.z);
    col = collar(col,low,231.0,1.0+18.0*stage.x,tilt,t,STEEL,0.34,false);
    col = collar(col,mid,218.0,1.0+30.0*stage.y,tilt,t,hue,lit,false);
    col = collar(col,q,194.0,1.0+23.0*stage.z,tilt,t,hue,lit,true);
    let hot = 0.54*sin(t*1.26);
    col += glint(q-vec2f(hot*194.0,sqrt(1.0-hot*hot)*194.0*tilt),hue,1.14)*0.81;
    let z = max(0.0,-q.y/238.0);
    let spot = pool(q,vec2f(147.0,43.0));
    let beam = bell(q.x/(129.0+70.0*z))*smoothstep(-23.0,25.0,-q.y)*bell(z*1.24);
    let rays = 0.5+0.5*sin(q.x*0.085/(1.0+z)+t);
    col += hue*lit*(spot*0.41+beam*(0.23+0.052*rays));
    if (phase<0.62) {
        let open = smoothstep(0.0,0.47,phase);
        let edge = oval(p-vec2f(0,14.0),245.0*open,tilt);
        let rim = 1.0-smoothstep(0.44,0.62,phase);
        col = mix(col,back,rim*(1.0-cover(edge)));
        col += filament(edge,GOLD,1.83)*rim*smoothstep(0.0,0.17,phase);
    }
    return col;
}

fn shot(p: vec2f,t: f32,k: vec4f) -> vec3f {
    let wide = smoothstep(0.0,0.77,k.x);
    let focus = mix(vec2f(1362,659),vec2f(960,727),wide);
    let tilt = 0.392+0.038*cos(0.32*t)+0.063*(1.0-wide);
    let zoom = 1.0+(1.0-wide)*0.74;
    let q = (p-focus)/zoom;
    let board = floorUV(q,vec2f(0,0),tilt);
    var col = atmosphere(p,t,focus-vec2f(0,135),GOLD);
    col += floorLight(p,t,focus,GOLD)*0.81;
    let angle = mix(0.44,0.041,wide)+0.032*sin(t*0.40);
    col += photons(rot(angle)*board.xy,t,1.36-0.58*wide)*smoothstep(0.24,0.73,board.z);
    let refs = 1.0-sat(k.y-2.0);
    for (var i=0;i<3;i++) {
        let j = f32(i);
        let c = q-vec2f((j-1.0)*565.0,0.0);
        let gate = 1.0-smoothstep(249.0,309.0,abs(c.x));
        let phase = vec3f((k.x-0.25)/0.67,1.0,(k.x-0.49)/0.51)[i];
        if (gate<0.001 || phase<=0.0) { continue; }
        let hue = array<vec3f,3>(GOLD,MINT,mix(RED,MINT,sat(k.w-2.0)))[i];
        let source = array<vec3f,3>(BLUE,GOLD,STEEL)[i];
        let draft = sat(1.0+k.x)*(1.0-wide)*(0.82+0.49*sat(-k.z));
        let referencePower = vec3f(sat(k.y),max(draft,sat(k.y-1.0)),wide*0.94)[i]*refs;
        let loss = 1.0-0.39*sat(1.0-abs(k.w-2.0));
        let hit = vec3f(sat(k.z),sat(k.z-1.0),sat(k.w)*loss)[i];
        let ink = mix(mix(STEEL,source,referencePower),hue,hit);
        col = mix(col,podium(col,c,t+j*0.61,ink,tilt,max(hit,referencePower),phase),gate);
    }
    let protect = mix(smoothstep(604.0,947.0,p.x),1.0,wide);
    let rail = smoothstep(842.0,924.0,p.y)*wide;
    let spill = smoothstep(0.77,1.0,wide)*(1.0-smoothstep(476.0,554.0,p.y))*smoothstep(196.0,348.0,p.y);
    return mix(NIGHT,col,protect*(1.0-0.89*rail)*(1.0-0.59*spill));
}
