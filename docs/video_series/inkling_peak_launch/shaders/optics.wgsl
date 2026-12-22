// Video Cortex shader layer, binding zero. All units in 1080p film pixels.
// Colours are display values. The Cortex compositor linearizes before AgX.
struct Controls { resTime: vec4f, frame: vec4f, levels: vec4f };
@group(0) @binding(0) var<uniform> vc: Controls;

const TAU = 6.28318530718;
const NIGHT = vec3f(0.088, 0.102, 0.125);
const INK = vec3f(0.042, 0.058, 0.081);
const ICE = vec3f(0.92, 0.976, 1.00);
const STEEL = vec3f(0.54, 0.685, 0.84);
const BLUE = vec3f(0.385, 0.503, 1.0);
const CYAN = vec3f(0.175, 0.705, 1.0);
const MINT = vec3f(0.092, 1.0, 0.665);
const GOLD = vec3f(1.0, 0.720, 0.235);
const AMBER = vec3f(1.0, 0.425, 0.087);
const RED = vec3f(1.0, 0.223, 0.244);

fn hash(q: vec2f) -> f32 {
    var a = fract(q.xyx * vec3f(0.1031,0.103,0.0973));
    a += dot(a,a.yzx+33.33);
    return fract((a.x+a.y)*a.z);
}
fn sat(x: f32) -> f32 { return clamp(x,0.0,1.0); }
fn bell(x: f32) -> f32 { return exp(-x*x); }
fn pool(p: vec2f, r: vec2f) -> f32 {
    let q = p / r;
    return exp(-dot(q,q));
}
fn cover(x: f32) -> f32 { return 1.0-smoothstep(-0.72,0.72,x); }
fn stripe(x: f32, w: f32) -> f32 { return cover(abs(x)-w); }
fn tooth(x: f32, pitch: f32) -> f32 {
    return abs(fract(x/pitch+0.5)-0.5)*pitch;
}
fn rot(a: f32) -> mat2x2f {
    let c = cos(a);
    let s = sin(a);
    return mat2x2f(vec2f(c,-s),vec2f(s,c));
}
fn octagon(p: vec2f, r: vec2f, cut: f32) -> f32 {
    let a = abs(p)-r;
    return max(max(a.x,a.y),(a.x+a.y+cut)*0.70710678);
}
fn segment(p: vec2f, a: vec2f, b: vec2f) -> f32 {
    let d = b-a;
    return length(p-a-d*sat(dot(p-a,d)/max(1e-6,dot(d,d))));
}
fn glint(p: vec2f, hue: vec3f, size: f32) -> vec3f {
    let q = abs(p) / size;
    let k = pool(q,vec2f(5.3,2.6)) + 0.205*pool(q,vec2f(42.0,0.93));
    return (hue+ICE*0.76)*k + hue*(0.21*exp(-length(q)*0.049)+0.063*pool(q,vec2f(128.0,2.9)));
}
fn filament(d: f32, c: vec3f, w: f32) -> vec3f {
    let a = abs(d)/w;
    return c*(0.51*bell(a*0.44) + 0.18*exp(-a/9.5)) + (c+ICE*0.39)*stripe(d,w*0.7);
}

// Soft grazing light, with a small amount of suspended, defocused dust.
fn atmosphere(p: vec2f, t: f32, origin: vec2f, hue: vec3f) -> vec3f {
    let q = p-origin;
    let w = pool(q,vec2f(765.0,496.0));
    let b = pool(q,vec2f(560.0,185.0));
    let d = vec2f(p.x+t*1.7, p.y+t*3.4);
    let cell = floor(d/94.0);
    let h = hash(cell);
    let point = (fract(d/94.0)-0.12-0.76*vec2f(h,hash(cell.yx+10.1)))*94.0;
    let mote = bell(length(point)/(0.9+2.5*h*h))*h*(0.5+0.5*sin(t+h*35.0));
    let shafts = 0.5+0.5*sin(q.x*0.016+q.y*0.006-t*0.31);
    return NIGHT+STEEL*(0.051*w+0.032*b)+hue*(w*(0.033+0.007*shafts)+b*0.031)
        + ICE*(mote*0.123*w);
}

// A plated fan of transmission lines. Track coordinates undergo two
// opposing 45 degree doglegs and terminate in annular vias.
fn bus(p: vec2f, t: f32, radius: f32, hue: vec3f, energy: f32) -> vec3f {
    let a = abs(p);
    let x = max(a.x,a.y) - radius;
    let y = min(a.x,a.y);
    if (x < -8.0 || y > radius+235.0) { return vec3f(0.0); }
    let turn = clamp(x-47.0,0.0,145.0);
    let f = y-turn+clamp(x-380.0,0.0,72.0);
    let pitch = clamp(radius/18.0,9.0,15.0);
    let channel = floor(f/pitch);
    let v = f - (channel+0.5)*pitch;
    let h = hash(vec2f(channel,sign(p.x)*2.0+sign(p.y)+select(4.0,0.0,a.x>a.y)));
    let end = 68.0+790.0*h;
    let r = length(vec2f(x-end,v));
    let path = stripe(v,0.96)*(1.0-smoothstep(end-4.2,end,x));
    let mt = x+35.0*h - (end+186.0)*fract(t*(0.12+0.17*h)+0.137*channel)+71.0;
    let alive = bell(mt/43.0)*energy;
    let trace = path + 0.8*stripe(r-3.7,1.12);
    let fade = smoothstep(-7.0,6.0,x)*(1.0-smoothstep(150.0,845.0,x))
         *smoothstep(0.0,5.0,f)*(1.0-smoothstep(0.80*radius,0.97*radius,f));
    let hot = bell(mt/8.0)*bell(v/2.1)*(1.0-smoothstep(end-3.0,end,x));
    return fade*((STEEL*0.095+hue*(0.038+0.143*h+0.68*alive))*trace
        + hue*(0.116*alive*bell(v/5.0)+bell(r/2.3)*h*0.42)+ICE*hot*energy*0.73);
}

// Infinite plane viewed through a low, long lens. Return uv in board space
// and the perspective scale, so that distant copper gets optically thinner.
fn floorUV(p: vec2f, origin: vec2f, slope: f32) -> vec3f {
    let q = p-origin;
    let scale = max(0.085,1.0+q.y/670.0);
    return vec3f(q.x / scale, q.y / (slope * scale), scale);
}
fn floorLight(p: vec2f, t: f32, origin: vec2f, hue: vec3f) -> vec3f {
    let q = floorUV(p,origin,0.40);
    let base = pool(q.xy,vec2f(1090.0,675.0));
    let gate = smoothstep(0.34,0.85,q.z)*base;
    let s = q.x+220.0*sign(q.x)*smoothstep(35.0,390.0,abs(q.y));
    let track = floor(s/23.0);
    let z = s-(track+0.5)*23.0;
    let h = hash(vec2f(track,sign(q.y)));
    let dash = abs(q.y)-920.0*h;
    let line = (stripe(z,1.05)*cover(dash)+stripe(length(vec2f(z,dash))-4.0,1.15));
    let wave = bell((abs(q.y)-1120.0*fract(h+t*0.205))/74.0);
    let surface = hue*(0.018 + 0.023*bell(q.y/222.0))+STEEL*0.031;
    return gate*(surface+line*(STEEL*0.064+hue*h*(0.08+0.47*wave)));
}

// Convex volume intersection with both interface normals.
struct Beam { o: vec3f, d: vec3f };
struct Interval { lo:f32, hi:f32, n:vec3f, outN:vec3f };
fn clipPlane(ray: Beam, slab: Interval, axis: vec3f, bound: f32) -> Interval {
    let f = dot(ray.d,axis);
    let u = (bound-dot(ray.o,axis))/select(max(f,0.000001),min(f,-0.000001),f<0.0);
    if (f<0.0 && u>slab.lo) { return Interval(u,slab.hi,normalize(axis),slab.outN); }
    if (f>=0.0 && u<slab.hi) { return Interval(slab.lo,u,slab.n,normalize(axis)); }
    return slab;
}
