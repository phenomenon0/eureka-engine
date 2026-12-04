import{r as e}from"./rolldown-runtime-hePW80VL.js";import{i as t,n,t as r}from"./react-vendor-CR5VJ85Q.js";import{a as i,i as a,n as o,r as s,t as c}from"./voiceshade-C0cMkhAS.js";import{n as l,t as u}from"./levels-CZ_QUFZ3.js";var d=e(t(),1),f=n(),p=s({name:`VoiceLumen`,props:{bodyColor:{default:`#05070b`,transform:i},lightColor:{default:`#63e5ff`,transform:i},whiteColor:{default:`#f4fdff`,transform:i},bruiseColor:{default:`#c9913f`,transform:i},cx:{default:0},cy:{default:-.05},radius:{default:.2},a1:{default:.02},p1:{default:0},a2:{default:.03},p2:{default:0},a3:{default:.02},p3:{default:0},quiver:{default:0},quiverPhase:{default:0},squash:{default:0},ripple:{default:0},ripplePos:{default:0},lx:{default:0},ly:{default:0},nucleus:{default:.5},inner:{default:.3},white:{default:.5},glow:{default:.1},fresnel:{default:.5},rim:{default:.5},spec:{default:.5},pool:{default:.15},shadow:{default:0},bloom:{default:.1},flat:{default:.78},bruise:{default:0}},paint:a`
    let px = 1.0 / max(viewport.y, 1.0);
    var p = (uv - vec2f(0.5)) * vec2f(aspect, 1.0) - vec2f(cx, cy);
    // The barge-in's contraction: one squash that springs back (scene.ts pressure()).
    p = p / vec2f(1.0 + squash, 1.0 - squash * 0.8);
    let d = length(p);
    let th = atan2(p.y, p.x);
    // The silhouette: a circle bent by three slow harmonics, plus a fine tremor when the surface is tense.
    let bend = 1.0 + a1 * cos(th - p1) + a2 * cos(2.0 * th - p2) + a3 * cos(3.0 * th - p3)
             + quiver * (0.6 * sin(9.0 * th + quiverPhase) + 0.4 * sin(14.0 * th - 1.3 * quiverPhase));
    let r = radius * bend;
    let sd = d - r;                      // signed distance to the silhouette (canvas-height units)
    let aa = 1.1 * px;
    let inside = 1.0 - smoothstep(-aa, aa, sd);

    // The dome: the silhouette seen as a flattened sphere, so the glass has a curve, a shoulder and an edge.
    let u = clamp(d / max(r, 1e-4), 0.0, 1.0);
    let h = sqrt(max(1.0 - u * u, 0.0));
    let q = p / max(r, 1e-4);
    let n = normalize(vec3f(q * flat, h));
    let L = normalize(vec3f(-0.52, -0.66, 0.54));
    let V = vec3f(0.0, 0.0, 1.0);
    let H = normalize(L + V);
    let ndl = max(dot(n, L), 0.0);
    let qn = normalize(q + vec2f(1e-5, 0.0));
    // The edge: brighter where the glass turns away, and most of all at the foot, where the pool's light comes back up
    // into it, and on the upper-left shoulder, where the key light catches the rim.
    let fres0 = pow(1.0 - n.z, 3.2);
    let foot = pow(max(qn.y, 0.0), 2.0);
    let shoulder = pow(max(dot(qn, vec2f(-0.6, -0.8)), 0.0), 3.0);
    let fres = fres0 * (0.4 + 0.6 * foot + 0.5 * shoulder);
    // The key light: a soft sheen along the upper-left shoulder, not a dot.
    let key = pow(max(dot(n, H), 0.0), 120.0) * (0.35 + 0.65 * shoulder);
    let sheen = pow(max(dot(n, H), 0.0), 7.0);
    // Glass is thick in the middle and thin at the edge: the nucleus shows through the middle; the edge is the Fresnel's.
    let thick = pow(h, 1.15);

    let light = lightColor.rgb;
    let wht = whiteColor.rgb;
    let body = bodyColor.rgb * (0.55 + 0.45 * ndl + 0.25 * n.z);

    // The nucleus inside: a core and a wider scatter, white at the heart of it.
    let lp = p - vec2f(lx, ly);
    let s = max(nucleus * radius, 1e-3);
    let dn2 = dot(lp, lp);
    let core = exp(-dn2 / (s * s));
    let scatter = exp(-dn2 / (s * s * 2.6));
    let nucleusAmt = inner * (core + 0.11 * scatter) * (0.3 + 0.7 * thick);
    let nucleusCol = mix(light, wht, white * pow(core, 1.4) * inner);
    // The fill: light everywhere inside, denser in the thick middle.
    let fillAmt = glow * (0.15 + 0.85 * thick * thick);
    // The barge-in's pressure wave: one band of light running out through the glass.
    let band = exp(-pow((d - ripplePos) / 0.045, 2.0));
    let rippleAmt = ripple * band * thick * 6.0;

    // The light inside and on the glass, with a toe: the faintest light is crushed, so the glass between the heart
    // and the rim stays obsidian instead of going milky (sRGB lifts the darkest values a long way).
    var lit = nucleusCol * nucleusAmt;
    lit += light * fillAmt;
    lit += light * fresnel * fres * 1.1;
    // The edge catches the light inside: a lit drop is bright at the heart, darker between, bright again at the rim.
    lit += mix(light, wht, 0.3) * pow(fres0, 1.6) * inner * (0.22 + 0.5 * foot) * 0.8;
    lit += mix(light, wht, 0.6) * rim * pow(fres0, 4.0) * (0.5 + 0.9 * foot + 0.7 * shoulder) * 1.5;
    lit += wht * (spec * key * 0.22 + spec * sheen * 0.025);
    lit += light * rippleAmt;
    let litLum = dot(lit, vec3f(0.2126, 0.7152, 0.0722));
    var col = body + lit * (0.3 + 0.7 * smoothstep(0.0, 0.03, litLum));
    // The bruise: a small dim amber spot inside the glass, off the centre.
    let bp = p - vec2f(0.33, 0.22) * radius;
    col = mix(col, bruiseColor.rgb * (0.3 + 0.5 * thick), bruise * exp(-dot(bp, bp) / (0.11 * radius * radius)) * 0.9);

    // Outside the glass: the bloom just past the edge, and on the page below, the caustic pool and the contact shadow.
    let outside = max(sd, 0.0);
    let bloomAmt = (1.0 - inside) * bloom * exp(-outside / (0.14 * radius)) * (0.5 + 0.5 * h);
    let fp = (p - vec2f(0.0, radius * 1.42)) / vec2f(radius * 1.15, radius * 0.26);
    let poolAmt = (1.0 - inside) * pool * exp(-dot(fp, fp)) * 0.9;
    let sp = (p - vec2f(0.02 * radius, radius * 1.08)) / vec2f(radius * 1.05, radius * 0.3);
    let shadowAmt = (1.0 - inside) * shadow * exp(-dot(sp, sp));

    let pre = col * inside + light * (bloomAmt + poolAmt);
    let a = clamp(inside + bloomAmt + poolAmt * 0.9 + shadowAmt, 0.0, 1.0);
    // Dither: a hair of noise against banding on the dark gradients.
    let hsh = fract(sin(dot(uv * viewport, vec2f(12.9898, 78.233))) * 43758.5453);
    let grain = (hsh - 0.5) * (1.0 / 255.0);
    let straight = (pre + vec3f(grain) * a) / max(a, 1e-4);
    return vec4f(max(straight, vec3f(0.0)), a);
  `}),m=`#63e5ff`,h=`#2f93aa`,g=`#f1fdff`,_=`#ffe2bf`,v=`#fff6ea`,y=`#c9913f`;function b(e){switch(e){case`listening`:case`hearing`:case`barged`:return`warm`;case`error`:return`dim`;default:return`ice`}}function x(e,t){let n=t===`night`,r={body:n?`#04060a`:`#0b0f17`,light:m,white:g,bruise:y,shadow:n?.12:.5};switch(b(e)){case`warm`:return{...r,light:_,white:v};case`dim`:return{...r,light:h,white:h};default:return e===`thinking`||e===`away`?{...r,light:n?`#4fd0ee`:m,white:g}:r}}function S(e){let t={size:.215,egg:.05,lobes:.045,pace:.3,breath:.024,breathHz:.18,quiver:0,roll:0,orbit:0,nucleus:.3,inner:.6,white:.3,glow:.015,fresnel:.38,rim:.55,spec:.5,pool:.14,bloom:.06,micGain:0,outGain:0,tauMs:600};switch(e){case`idle`:return t;case`listening`:return{...t,size:.21,lobes:.034,pace:.4,breath:.016,breathHz:.22,quiver:.006,nucleus:.2,inner:1.1,white:.65,glow:0,fresnel:.4,rim:.85,pool:.18,bloom:.08,micGain:.6,tauMs:320};case`hearing`:return{...t,size:.215,lobes:.045,pace:.5,breath:.012,breathHz:.22,quiver:.002,nucleus:.32,inner:1.2,white:.75,glow:.03,fresnel:.5,rim:.9,pool:.34,bloom:.12,micGain:1,tauMs:220};case`thinking`:return{...t,size:.21,lobes:.05,pace:.22,breath:.014,breathHz:.12,roll:.35,orbit:1.05,nucleus:.2,inner:1.1,white:.5,glow:.015,fresnel:.28,rim:.3,spec:.4,pool:.08,bloom:.04,tauMs:450};case`speaking`:return{...t,size:.22,lobes:.04,pace:.45,breath:.012,breathHz:.2,nucleus:.34,inner:1.05,white:.9,glow:.03,fresnel:.52,rim:1,pool:.44,bloom:.16,outGain:1,tauMs:280};case`barged`:return{...t,size:.21,lobes:.034,pace:.45,breath:.012,breathHz:.22,quiver:.004,nucleus:.26,inner:.95,white:.6,glow:.01,fresnel:.46,rim:.85,pool:.22,bloom:.1,micGain:1,tauMs:0};case`error`:return{...t,size:.205,lobes:.03,pace:.16,breath:.012,breathHz:.1,nucleus:.4,inner:.08,white:0,glow:.01,fresnel:.26,rim:.28,spec:.35,pool:0,bloom:.01,tauMs:400};case`away`:return{...t,size:.205,lobes:.036,pace:.06,breath:.01,breathHz:.07,nucleus:.45,inner:.08,white:0,glow:.01,fresnel:.2,rim:.16,spec:.22,pool:.03,bloom:.01,tauMs:900}}}function C(e){if(e<0||e>=520)return{squash:0,ripple:0,ripplePos:0};let t=e/1e3;return{squash:.2*Math.exp(-t/.11)*Math.cos(2*Math.PI*t/.3),ripple:.08*(1-e/520)**2,ripplePos:.02+e/520*.26}}function w(e){return e<0?0:Math.min(1,e/180)*(.25+.75*Math.exp(-e/1800))}function T(e){let t=e*2*Math.PI;return(Math.sin(t)+.28*Math.sin(2*t-.9))/1.12}function E(e,t,n,r){let i=t*e.micGain,a=n*e.outGain,o=e.breath*T(e.breathHz*r.sec)+.045*i+.02*a,s=e.size*(1+o),c=r.drift,l=e.egg*(.7+.3*Math.sin(c*.23+1.1)),u=Math.PI/2+r.roll*.5+.35*Math.sin(c*.17),d=e.lobes*(.75+.25*Math.sin(c*.31+.4))+.012*i,f=r.roll+.7*Math.sin(c*.27+2),p=e.lobes*.7*(.7+.3*Math.sin(c*.41+2.6))+.02*a+.008*i,m=r.roll*1.3+.8*Math.sin(c*.19+.7)+r.speech*2.4,h=e.orbit>0?.42:.22,g=r.orbit+.5*Math.sin(c*.37),_=s*(h*Math.cos(g)*(e.orbit>0?1:.8*Math.sin(c*.29+.3))),v=s*(e.orbit>0?h*Math.sin(g)*.85:.1+.12*Math.sin(c*.23+1.4)),y=i+a;return{radius:s,a1:l,p1:u,a2:d,p2:f,a3:p,p3:m,lx:_,ly:v,nucleus:e.nucleus*(1+.45*y),inner:e.inner*(1+.6*y),white:e.white*(1+.3*y),glow:e.glow+.28*i+.26*a,pool:e.pool*(1+.6*y),bloom:e.bloom*(1+.7*y),swell:o}}function D(e){let t=e.replace(`#`,``),n=e=>parseInt(t.slice(e,e+2),16);return[n(0),n(2),n(4),t.length>=8?n(6):255]}var O=e=>Math.round(Math.max(0,Math.min(255,e))).toString(16).padStart(2,`0`);function k(e,t,n){if(e===t||n>=1)return t;if(n<=0)return e;let r=D(e),i=D(t),a=r.map((e,t)=>e+(i[t]-e)*n),o=e.length>7||t.length>7;return`#${O(a[0])}${O(a[1])}${O(a[2])}${o?O(a[3]):``}`}var A=r(),j=[`size`,`egg`,`lobes`,`pace`,`breath`,`breathHz`,`quiver`,`roll`,`orbit`,`nucleus`,`inner`,`white`,`glow`,`fresnel`,`rim`,`spec`,`pool`,`bloom`],M=-.06;function N(e,t,n,r,i,a,o,s){return{t:e,colors:t,f:E(e,n,r,i),quiverPhase:a,quiver:e.quiver*(1+1.5*n*e.micGain),...C(o),bruise:w(s)}}function P({state:e,theme:t,levels:n,onReady:r,onUnavailable:i}){let[a,s]=(0,d.useState)(()=>N(S(e),x(e,t),0,0,{drift:3,roll:0,orbit:0,speech:0,sec:0},0,-1,-1)),f=(0,d.useRef)({state:e,theme:t});f.current={state:e,theme:t},(0,d.useEffect)(()=>{let e=0,t=performance.now(),r=a.t,i=a.colors,o={drift:3,roll:0,orbit:0,speech:0,sec:0},c=0,d=-1,p=-1,m=null,h=new u(35,260),g=new u(25,170),_=a=>{let u=Math.min(64,a-t);t=a;let{state:v,theme:y}=f.current,b=S(v);v!==m&&(v===`barged`&&(d=a,g.cut()),v===`error`&&(p=a),m=v);let C=h.step(n.current.mic,u),w=g.step(v===`speaking`?n.current.out:0,u),T={...b};for(let e of j)T[e]=l(r[e],b[e],u,b.tauMs);r=T,i=F(i,x(v,y),b.tauMs===0?1:1-Math.exp(-u/b.tauMs));let E=u/1e3;o.sec+=E,o.drift+=E*r.pace,o.roll+=E*r.roll,o.orbit+=E*r.orbit,o.speech+=E*(.6+1.4*w),c+=E*7;let D=N(r,i,C,w,o,c,d<0?-1:a-d,v===`error`&&p>=0?a-p:-1);s(D),e=requestAnimationFrame(_)};return e=requestAnimationFrame(_),()=>cancelAnimationFrame(e)},[]);let m=a.f,h=a.t;return(0,A.jsx)(o,{disableTelemetry:!0,onReady:r,onUnavailable:i,style:{width:`100%`,height:`100%`},children:(0,A.jsx)(c,{src:p,bodyColor:a.colors.body,lightColor:a.colors.light,whiteColor:a.colors.white,bruiseColor:a.colors.bruise,cx:0,cy:M,radius:m.radius,a1:m.a1,p1:m.p1,a2:m.a2,p2:m.p2,a3:m.a3,p3:m.p3,quiver:a.quiver,quiverPhase:a.quiverPhase,squash:a.squash,ripple:a.ripple,ripplePos:a.ripplePos,lx:m.lx,ly:m.ly,nucleus:m.nucleus,inner:m.inner,white:m.white,glow:m.glow,fresnel:h.fresnel,rim:h.rim,spec:h.spec,pool:m.pool,shadow:a.colors.shadow,bloom:m.bloom,bruise:a.bruise})})}function F(e,t,n){if(n>=1)return t;let r=(e,t)=>k(e,t,n);return{body:r(e.body,t.body),light:r(e.light,t.light),white:r(e.white,t.white),bruise:t.bruise,shadow:e.shadow+(t.shadow-e.shadow)*n}}function I(e){let t=(0,f.createRoot)(e);return{render:e=>t.render((0,A.jsx)(P,{...e})),unmount:()=>t.unmount()}}export{I as mount};