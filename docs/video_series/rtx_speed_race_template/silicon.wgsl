// Monolith optics. The preceding constants are injected from the race file.
// The first three vectors of Video Cortex's ShaderBuiltinsUniforms.
struct Controls { resTime: vec4f, frame: vec4f, levels: vec4f };
@group(0) @binding(0) var<uniform> vc: Controls;

fn noise(p: vec2f) -> f32 {
    var v = fract(p.xyx * 0.1031);
    v += dot(v, v.yzx + 33.33);
    return fract((v.x + v.y) * v.z);
}
fn bell(x: f32) -> f32 { return exp(-x*x); }
fn wire(d: f32, r: f32) -> f32 { return 1.0 - smoothstep(r - 0.6, r + 0.6, abs(d)); }
fn chamfer(q: vec2f, s: vec2f, cut: f32) -> f32 {
    let d = abs(q) - s;
    return max(max(d.x, d.y), (d.x + d.y + cut) * 0.707107);
}

// Bus contacts lead off the face at 45 degrees. Only the reflections travel.
fn traces(q: vec2f, tint: vec3f, t: f32, hit: f32) -> vec3f {
    let x = -q.x - W*0.5;
    let y = abs(q.y);
    let bank = floor((y + 12.0) / 92.0);
    let turn = 36.0 + 6.0 * bank;
    let z = y - bank*92.0 - 10.0 - clamp(x - turn, 0.0, 33.0);
    let band = floor(z / 9.0);
    let u = z - (band + 0.5)*9.0;
    let span = 22.0 + 8.0 * floor(10.0 * noise(vec2f(band, bank + sign(q.y))));
    let live = select(0.0, 1.0, z >= 0.0 && z < 54.0 && y < H/2.0-6.0);
    let via = length(vec2f(x - span, u));
    let glint = bell((x - 14.0 - 90.0 * fract(0.47*t + bank*0.42 + band*0.07)) / 10.0);
    let copper = wire(u, 0.62) * (1.0 - smoothstep(span - 2.0, span, x));
    let etched = copper + wire(via - 2.2, 0.65);
    return live * (STEEL*0.047 + tint*(0.044 + 0.07*glint + 0.16*hit)) * etched;
}

// A thin glass well with a dark floor. Every bright sample is gated by the
// same integral arrival count as the corresponding Vello row band.
fn glass(p: vec2f, q: vec2f, n: f32, tone: vec3f, cap: vec3f, t: f32, hit: f32) -> vec3f {
    let pitch = vec2f(W / COLS, H / ROWS);
    let uv = (p - vec2f(-W/2.0, -H/2.0)) / pitch;
    let row = ROWS - 1.0 - floor(uv.y);
    let column = floor(uv.x);
    let idx = row*COLS + column;
    let tile = fract(uv);
    let edge = min(tile, 1.0 - tile) * pitch;
    let wall = min(edge.x, edge.y);
    let lip = wire(wall - 1.95, 0.52);
    let key = noise(vec2f(column, row));
    let d = abs(p) - vec2f(W, H)*0.5;
    let recess = exp(min(0.0, max(d.x, d.y))/9.0);
    let slope = q.x*0.95 + p.y*0.53;
    let sweep = -280.0 + 640.0 * smoothstep(-0.5, 2.8, t) + 44.0 * sin(1.35*t);
    let sun = bell((slope - sweep) / 59.0) + bell((slope + 112.0)/92.0)*0.38;
    let softbox = smoothstep(-2.0, 2.0, slope + 55.0) * bell((slope+55.0)/56.0);
    let panel = (0.36 + 0.64*key) * (1.0 - recess*0.64);
    let base = 0.076 + 0.024 * (1.0 - tile.y) + 0.016 * panel;
    var unlit = BG + WHITE*base + STEEL * (0.031*sun + 0.027*softbox);
    unlit += tone * (0.018*panel + 0.048*recess + 0.025*sun);
    unlit += lip * (0.45 - tile.y)*STEEL*0.106;
    unlit -= WHITE*(0.031 * (1.0 - smoothstep(1.0, 2.6, wall)));
    let last = floor((max(1.0, n)-1.0)/COLS);
    let front = (last-row) * pitch.y;
    let running = n > 0.0 && n < COLS*ROWS;
    if (idx >= n) {
        let spill = select(0.0, exp(-abs(front)/10.0), running);
        return unlit + tone * spill * 0.062;
    }
    let frac = (row+0.5) / ROWS;
    let tint = mix(tone, cap, smoothstep(0.845,0.98,frac));
    let inside = smoothstep(0.8, 4.6, wall);
    let grade = 0.34 + 0.33*frac + key*0.43 + 0.16*inside;
    let refraction = 0.87 + 0.13*bell((q.x+61.0+p.y*0.36)/97.0);
    var lit = tint * tint * grade * refraction + tint * 0.13;
    let reflection = bell((slope - 145.0*sin(t*0.43-1.27))/54.0);
    lit += WHITE * (0.084*sun + 0.091*reflection + 0.046*softbox + lip*(1.0-tile.y)*0.36);
    lit *= 1.0 - 0.37*pow(tile.y, 2.0) - 0.13*recess;
    let leading = select(0.0, 1.0, running) * exp(-max(0.0, front)/19.0);
    lit += (tint*0.9 + WHITE*0.44) * leading;
    lit += WHITE * (hit * (0.12 + 0.4 * frac) + select(0.0,1.1,running && n==idx+1.0));
    return lit;
}

@fragment
fn fs_main(@builtin(position) pos: vec4f) -> @location(0) vec4f {
    let t = vc.resTime.w;
    let left = pos.x < SIZE*0.5;
    let cx = select(RIGHT, LEFT, left);
    let n = select(vc.levels.y, vc.levels.x, left);
    let hit = select(vc.levels.w, vc.levels.z, left);
    let main = select(COLD, WARM, left);
    let cap = select(COOL_CAP, PEAK, left);
    let complete = n >= COLS*ROWS;
    let color = select(main, cap, complete);
    let p = pos.xy - vec2f(cx, TOP+H*0.5);
    let q = p * vec2f(select(-1.0, 1.0, left), 1.0);
    let size = vec2f(W,H)*0.5;
    let face = chamfer(q, size + 14.0, 9.0);
    let d = abs(q) - size;
    let outer = max(d.x,d.y);
    let progress = n / (ROWS*COLS);
    let edgeY = H*(0.5-progress);
    let hot = select(0.0, bell((p.y-edgeY)/26.0), n>0.0 && !complete);
    let above = bell((p.y+size.y)/53.0);
    let near = exp(-max(face,0.0)/21.0);
    let island = bell((pos.y-(TOP+H*0.5))/(H*0.78));
    let shift = 0.22 + 0.16*sin(t*1.67 + q.x*0.012);
    let ignition = smoothstep(-0.3,0.6,t);

    let background = BG + WHITE * 0.054 + STEEL * (island * 0.017);
    var light = background;
    light += color * (near*(0.044 + 0.055*progress + 0.13*hot + 0.15*hit) + 0.013*island);
    light += color * above * bell(q.x/210.0) * (0.034 + 0.17*hit);
    if (q.x < -size.x - 9.0) { light += traces(q, main, t, hit); }
    // Grounding: a slim reflected pressure line in the black substrate.
    let baseY = p.y - size.y - 17.0;
    let pool = bell(q.x/(0.58*W));
    light += pool * color * (0.13+0.12*progress+0.26*hit) *
             (0.4*bell(baseY/11.0)+wire(baseY,0.6));
    let front = (1.0 - smoothstep(0.0,1.0,face));
    // Extruded backplane. Parallel ribs, honed corners and a silver inner seam.
    let depth = 10.0;
    let bevel = chamfer(q - vec2f(depth, -depth*0.65), size + 14.0, 9.0);
    let cover = max(bevel, -face);
    if (cover < 1.0) {
        let upper = q.y < -size.y - 14.0;
        let ribs = wire(fract(0.19*(q.y+q.x*0.67))*5.26-2.63,0.65);
        var side = BG + STEEL*(0.082 + 0.074*ribs + 0.057*shift);
        side += color*(0.045 + 0.11*hot + 0.12*hit);
        if (upper) { side = DARK + STEEL*(0.22+0.09*sin(q.x*0.019)) + main*0.042; }
        side += STEEL * wire(bevel+0.6,0.66) * (0.36 + 0.17*shift);
        light = mix(light,side,1.0-smoothstep(-0.55,0.55,cover));
    }
    // Reflectors run around the perimeter. The cap changes only on completion.
    if (face < 1.0) {
        let rim = -face;
        let shine = bell((q.x + 0.46*q.y + 135.0 - 130.0*sin(t*0.89)) / 59.0);
        let edge = wire(rim-1.05,0.86);
        let groove = wire(rim-5.6,1.0);
        let bar = wire(rim-6.4,0.85);
        let cut = wire(outer-1.95,0.82);
        let rail = select(0.0,1.0,d.x > d.y && p.y > edgeY && n>0.0);
        let highlight = abs(q.x) > size.x-15.0 && abs(q.y) > size.y-18.0;
        let pin = select(0.0,1.0,highlight);
        var metal = DARK*(0.68 + 0.56*wire(rim-2.8,1.6)) + STEEL * (0.031 + 0.23*shine);
        metal += STEEL*edge*(0.22 + 0.19*shine + 0.18*pin);
        metal += color*edge*(0.23 + 0.42*above + 0.19*rail);
        metal -= DARK * (0.48*groove);
        metal += color*bar*(0.22 + 0.12*shine + 0.65*rail + 0.82*pin + hit);
        metal += color*cut*(0.24 + 0.20*ignition + 0.19*above + 0.20*shine);
        metal += color*(bar*0.9 + 0.08)*(1.2*hot + hit);
        metal += color*above*(0.13 + hit)*select(0.0,1.0,complete);
        light = mix(light, metal, front);
    }
    if (outer <= 0.0) { light = glass(p, q, n, main, cap, t, hit); }

    // Mobile, narrow specular glints glancing off the upper glass perimeter.
    let glintX = q.x - 160.0*sin(1.14*t - 1.0);
    let glintY = p.y + size.y + 8.0;
    let streak = bell(glintY/1.2)*bell(glintX/57.0) + bell(glintY/7.0)*bell(glintX/16.0)*0.34;
    light += (color + WHITE*0.35)*streak*(0.49 + 0.34*hit);
    // Taper both pools of light towards a common black point in the aisle.
    let aisle = min(SIZE*0.5-LEFT, RIGHT-SIZE*0.5) - size.x - depth - 14.0;
    light = mix(background,light,smoothstep(0.0,max(1.0,aisle),abs(pos.x-SIZE*0.5)));
    return vec4f(light,1.0);
}
