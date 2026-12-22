/**
 * Breaking the 24 GB ceiling  /  Inkling-2-Mini
 * Video Cortex, 1080p30. WGSL provides the whole optical image.
 * Only the type, three machined slash marks and hairlines are Vello.
 */
import { execFileSync } from "node:child_process";
import assert from "node:assert/strict";
import {
  h, Fragment, Film, SceneSlide, FlexBox, Rect, Text, Easing, Look, Transition,
  keyframes, cinemaGrade, shaderLayer,
} from "file:///home/omen/video-cortex/crates/vello-motion/bridge/dsl.mjs";
import { width, height, fps, shots, D, soundtrack, wgsl } from "./direction.mjs";

const fonts = {
  bold: "/usr/share/fonts/rsms-inter-fonts/InterDisplay-Bold.ttf",
  semi: "/usr/share/fonts/rsms-inter-fonts/InterDisplay-SemiBold.ttf",
  book: "/usr/share/fonts/rsms-inter-fonts/Inter-Medium.ttf",
  mono: "/usr/share/fonts/iosevka-term-fonts/IosevkaTerm-Medium.ttf",
};
const paper = "#F4F8FC", mist = "#C0CDDD", silver = "#A7B9CD", grey = "#7290AE";
const mint = "#63ECB8", gold = "#FFD078", blue = "#A3B4FF", coral = "#FF8580";
const area = (left, top, width, height) => ({ position: "absolute", left, top, width, height });
const all = area(0, 0, width, height);
const range = n => Array.from({ length: n }, (_, i) => i);
const track = (...pairs) => {
  pairs.forEach(([f, v], i) => assert(Number.isFinite(v) && Number.isFinite(f)
    && (!i || f > pairs[i - 1][0]), JSON.stringify(pairs)));
  return keyframes(pairs.map(([frame, value, easing = Easing.easeInOutCubic]) => ({ frame, value, easing })));
};
const rise = (f, len = 23, a = 0, b = 1) => track([f, a], [f + len, b]);
const pop = (f, span = 22) => track([f, 0], [f+10, 1], [f+span, 0]);
function appear(from, until, len = 12, dy = 9) {
  if (from == null && until == null) return {};
  const pairs = from == null ? [] : [[from, 0, Easing.easeOutQuad], [from+len, 1]];
  if (until != null) pairs.push([until-Math.min(10, len), 1], [until, 0]);
  return {
    opacity: track(...pairs),
    transform: (dy && from != null) ? { translateY: track([from, dy, Easing.easeOutCubic], [from+len+4, 0]) } : undefined,
  };
}

// Skrifa uses unkerned advances. The build rejects accidental wraps, a
// missing character or a font smaller than the display minimum.
const metrics = JSON.parse(execFileSync("python3", ["-B", "-c", `
import json, sys
from PIL import ImageFont
fonts = json.load(sys.stdin)
out = {}
for key, file in fonts.items():
    f = ImageFont.truetype(file, 2048, layout_engine=ImageFont.Layout.BASIC)
    chars = "".join(map(chr,range(32,127)))+"·×–—→−≈≤αµ"
    out[key] = {c:f.getlength(c)/2048 for c in chars}
print(json.dumps(out))
`], { input: JSON.stringify(fonts) }));
function type(x, y, size, copy, opts = {}) {
  const text = String(copy);
  const { face = "bold", color = paper, align = "left", space = face === "mono" ? 0.35 :
          face === "book" ? 0 : -0.021*size, from, until, len, dy, max = 1740 } = opts;
  const measured = [...text].reduce((v, c) => v + metrics[face][c] * size + space, -space);
  const w = Math.ceil(measured + 9);
  const left = x - (align === "center" ? w*0.5 : align === "right" ? w : 0);
  assert(size >= 22 && measured <= max && left >= 42 && left+w <= 1878 && y-size/2 >= 34 &&
    y+size/2 <= 1046, "Check type geometry " + JSON.stringify({ text, size, x, y, w, max }));
  return <Text style={area(left, y-size*0.604, w, 1.34*size)} text={text} fontFamily={face}
    fontSize={size} lineHeight={1.2} letterSpacing={space} align={align} color={color}
    {...appear(from, until, len, dy)} />;
}
const mid = (x, y, size, text, opts = {}) => type(x,y,size,text,{...opts,align:"center"});
const mono = (x, y, text, opts = {}) => type(x,y,opts.size ?? 26,text,{face:"mono",color:mist,...opts});
const label = (x, y, text, opts = {}) => type(x,y,opts.size ?? 28,text,{face:"book",color:mist,...opts});
function group(children, from, until, len = 12, dy = 9) {
  return <FlexBox style={all} {...appear(from,until,len,dy)}>{children}</FlexBox>;
}
function mark(x, y, color) {
  return range(3).map(i => <Rect style={area(x+13*i, y-11, 7, 22)} fill={[gold,paper,color][i]}
      transform={{ rotationDeg: 19 }} />);
}
function rule(x, y, w, color = grey) {
  return <Rect style={area(x,y,w,1.6)} gradient={{start:[0,0],end:[1,0],
    stops:[{offset:0,color:color+"45"},{offset:0.5,color:color+"CE"},{offset:1,color:color+"45"}]}} />;
}
function heading(s, topic, title, right, from = s.q.open, color = mint) {
  return group([
    mark(103,80,color),
    mono(161,80,"0"+(s.index+1)+"   /   "+topic,{space:1.65,size:24,color}),
    right && mono(1818,80,right,{align:"right",color:mist,space:0.96,size:25}),
    title && type(97,166,76,title,{max:1410}),
  ],from,undefined,13,5);
}

// Only the optical plate is exposed during a cut. Keep outgoing and
// incoming type on opposite sides of the overlap, even on optical zooms.
const declarations = Object.entries({
  LLAMA_LOW:D.ll, LLAMA_HIGH:D.lh, VLLM_LOW:D.vl, PLAIN_MAX:D.vh, STRATA:D.strata,
  SQ:D.speeds[0], BALANCED:D.speeds[1], TURBO:D.speeds[2],
  VRAM:D.capacity, FILE_SQ:D.disk[0], FILE_B:D.disk[1], FILE_T:D.disk[2],
  FREE_SQ:D.vram[0], FREE_B:D.vram[1], FREE_T:D.vram[2],
  M1:D.fan[0], T5:D.fan[1], T8:D.fan[2], T16:D.fan[3], KL_RATIO:D.factor,
}).map(([name,n]) => "const "+name+" = "+Number(n).toFixed(6)+";").join("\n");
const fragment = `
@fragment fn fs_main(@builtin(position) pos: vec4f) -> @location(0) vec4f {
    let p = pos.xy * vec2f(1920.0,1080.0)/vc.resTime.xy;
    let rgb = shot(p,vc.resTime.w,vc.levels);
    let border = min(p,vec2f(1920.0,1080.0)-p);
    let aperture = smoothstep(0.0,15.0,min(border.x,border.y));
    return vec4f(mix(NIGHT,max(vec3f(0.0),rgb),aperture),1.0);
}`;
function take(s, name, mouse, body, picks, notes, receipts, transition = Transition.crossfade, optics = []) {
  const { duration, overlap, fadeOut } = s;
  const plates = s.index < 7 ? [wgsl(name)] : [
    "const RELAY_OFFSET = "+(s.index===7?s.fadeOut:0)+".0;",
    "const RELAY_START = "+shots[7].fadeOut+".0;",
    "const RELAY_SPAN = "+shots[8].overlap+".0;",
    wgsl("memory"),wgsl("resolve"),
  ];
  const inline = [declarations, wgsl("optics"), wgsl("silicon"), ...optics.map(wgsl), ...plates, fragment].join("\n");
  const meta = { title:s.title, beat:receipts, speaker:"Enceladus", narration:s.narration,
    cameraNotes:notes, previewFrames:picks };
  assert(picks.length === 3 && picks[0]>=overlap && picks[2] < (fadeOut ?? duration));
  assert.equal(mouse.length,4);
  return <SceneSlide id={s.id} durationFrames={duration} overlapPrevFrames={overlap}
    transition={transition} bgColor="#070A0F" meta={meta} shader={shaderLayer({ inline, mouse })}>
    {group(body, null, fadeOut, 10, 0)}
  </SceneSlide>;
}

function baselines(s) {
  const { q } = s;
  const mouse = [
    track([q.open,-1],[q.model,0],[q.compare,0],[q.compare+25,1]),
    track([q.low,0],[q.low+21,D.ll],[q.high,D.ll],[q.high+28,D.lh]),
    track([q.from100,0],[q.from100+18,D.vl],[q.ceiling,D.vl],[q.ceiling+20,D.vh]),
    track([q.rate,0],[q.rate+20,1],[q.base,1],[q.base+23,2]),
  ];
  const intro = group([
    mark(115,317,mint),
    mono(173,317,"EUREKA ENGINE",{size:28,space:2.9,color:mist}),
    type(102,443,112,"Breaking the",{face:"semi"}),
    type(100,567,132,"24 GB ceiling",{color:mint}),
    type(109,713,49,"Inkling-2-Mini",{face:"semi",from:q.model}),
    mono(110,783,"1× RTX 3090",{size:33,space:1.9,from:q.gpu,color:gold}),
  ],q.open,q.compare+10,19,13);
  const names = ["llama.cpp","vLLM","MIT Strata","Eureka SQ-20"];
  const sub = ["~10 GiB GGUF","1× 3090 overlay","18.0 GiB SQ-20",D.vram[0]+" GiB free"];
  const titles = [q.llama,q.vllm,q.strata,q.eureka];
  const rates = [q.high,q.ceiling,q.rate,q.base];
  const body = [
    intro, heading(s,"PLAIN DECODE","One RTX 3090","Inkling-2-Mini   /   tok/s",q.size+9,blue),
    mono(102,241,"10–12 GiB target",{from:q.size+10,size:30}),
    mono(1818,243,D.vh+" tok/s   /   reported high",{align:"right",from:q.ceiling,size:28,color:gold}),
    ...range(4).map(i => {
      const x = 330+420*i;
      return [
        mid(x,844,40,names[i],{from:titles[i],face:"semi"}),
        i<2 && mid(x,918,76,[D.ll,D.vl][i],
          {from:[q.low,q.from100][i],until:rates[i],len:6,dy:5,color:[blue,gold][i]}),
        mid(x,918,76,D.ranges[i],{from:rates[i],color:[blue,gold,mist,coral][i],max:401}),
        mono(x,991,(i<2?"Sourced":"Measured")+"  ·  "+sub[i],
          {size:24,align:"center",from:i===3?q.free:rates[i],color:mist,max:395}),
      ];
    }),
  ];
  return take(s,"baselines",mouse,body,[q.gpu+21,q.high+41,q.finish+5],
    "Macro silicon pullback into four rising glass ranges. Bright glass marks the sourced interval.",
    "C1, C2, C17  /  Local SQ-20 and community context",Transition.cut,["glass"]);
}

function recurrence(s) {
  const {q} = s;
  const mouse = [
    track([q.traffic,0],[q.traffic+55,0.36],[q.layers,0.36],[q.layers+32,1]),
    track([q.visits,0],[q.visits+26,0.36],[q.loop,0.36],[q.loop+31,1]),
    rise(q.bits,32),rise(q.jumps,22),
  ];
  const body = [
    heading(s,"RECURRENCE",null,"Inkling-2-Mini   /   per token",q.open,gold),
    type(98,172,77,"Weight traffic",{from:q.open,until:q.layers}),
    type(98,172,77,"24 layers",{from:q.layers,until:q.bits}),
    type(476,172,77,"→ 48 visits",{color:gold,from:q.visits,until:q.bits}),
    type(98,172,77,"2.75 bits per weight",{from:q.bits}),
    type(1819,173,58,"75% of reads",{align:"right",color:gold,from:q.reads,until:q.bits}),
    ...[375,960,1545].map((x,i) => [
      mid(x,912,43,["Entry","Looped core","Exit"][i],{face:"semi",from:q.traffic}),
      mono(x,973,["6 layers   ·   1×","12 layers   ·   3×","6 layers   ·   1×"][i],
        {align:"center",color:i===1?gold:mist,size:30,from:i===1?q.triple:q.layers}),
    ]),
    mid(960,250,39,"36 / 48 visits",{color:gold,from:q.triple,until:q.bits}),
    mid(375,422,53,D.klOuter+" KL",{color:mint,from:q.bits}),
    mono(375,484,"Outer layer   /   1.0×",{align:"center",from:q.bits}),
    type(1203,362,128,D.factor+"×",{color:coral,from:q.ratio}),
    label(1209,471,"Looped core   ·   "+D.klCore+" KL",{from:q.ratio,size:32}),
  ];
  return take(s,"recurrence",mouse,body,[q.accuracy,q.reads+42,q.outer+2],
    "Lift three wafer banks, orbit the repeated core, then compare equal-bit KL pillars.",
    "C5  /  Four-stage recurrence sweep",Transition.opticalCrossZoom);
}

function loopmix(s) {
  const {q} = s;
  const mouse = [
    rise(q.fwht,21),rise(q.rotate,q.micros-q.rotate),
    track([q.protect,0],[q.bits+13,1],[q.outer,1],[q.lower,2],[q.early,2],[q.early+23,3]),
    rise(q.crc,q.load-q.crc),
  ];
  const body = [
    heading(s,"QUANTIZATION","EUQ-LoopMix","Inkling-2-Mini   /   1× RTX 3090",q.open,blue),
    mid(474,905,54,"FWHT-64",{from:q.fwht,color:blue}),
    mono(474,973,D.step+" µs",{from:q.micros,until:q.zero,size:31,align:"center"}),
    mono(474,973,D.step+" µs   ·   "+D.extra+" ms overhead",{from:q.zero,size:30,align:"center"}),
    ...["4.25b","3.25b","2.75b"].map((bits,i) => {
      const y = 343+i*144;
      return group([
        type(1513,y,66,bits,{color:[mint,blue,mist][i]}),
        label(1515,y+59,["Core + exit","Outer experts","1× early down"][i]),
      ],[q.bits,q.lower,q.early][i]);
    }),
    mid(1197,912,53,D.bw+" GB/s",{from:q.bw,color:mint}),
    mono(1197,973,"EUQ-H4 kernel",{from:q.bw,align:"center",size:28}),
    type(1820,176,40,"Hardware CRC32C",{from:q.crc,align:"right",color:blue}),
    mono(1818,226,D.load+" s load",{from:q.scan,align:"right",size:28}),
  ];
  return take(s,"loopmix",mouse,body,[q.fwht+27,q.bits+34,q.load+6],
    "Spread the activation spikes, separate the bit tiers and pass a CRC light sheet over the cartridge.",
    "C5, C6, C16  /  Rotation, single-kernel bandwidth and BALANCED load");
}

function headroom(s) {
  const {q} = s;
  const mouse = [
    rise(q.break,50),rise(q.midRate,24),rise(q.fastRate,27),
    track([q.midSize,0],[q.midSize+41,1],[q.fastSize,1],[q.fastSize+45,2],[q.free,2],[q.free+32,3]),
  ];
  const body = [
    heading(s,"PLAIN DECODE   /   tok/s","No speculation","1× RTX 3090   /   24 GB GDDR6X"),
    mono(102,271,D.vh+" tok/s   /   reported high",{from:q.break,color:gold,size:28}),
    ...["llama.cpp","vLLM","BALANCED","TURBO"].map((name,i) => {
      const x = 200+i*262;
      const color = [blue,mist,gold,mint][i];
      const nameCue = [q.plain,q.plain,q.balanced,q.turbo][i];
      const speedCue = [q.break,q.break,q.midRate,q.fastRate][i];
      const proofCue = [q.break,q.break,q.match,q.fastRate][i];
      return [
        mid(x,856,33,name,{face:"semi",from:nameCue,max:242}),
        mid(x,924,69,["≤"+D.lh,"≤"+D.vh,D.speeds[1],D.speeds[2]][i],{from:speedCue,color,max:242}),
        mono(x,989,i<2?"Sourced":D.agreement[i-2]+"% Top-1",
            {from:proofCue,size:25,align:"center",color:mist,max:244}),
      ];
    }),
    ...["SQ-20","BALANCED","TURBO"].map((tier,i) =>
      group([mid(1518,902,61,D.disk[i]+" GiB",{color:[coral,gold,paper][i]}),
             mono(1518,976,tier+"   /   weights",{size:27,align:"center"})],
            [q.open,q.midSize,q.fastSize][i],[q.midSize,q.fastSize,null][i])),
    ...D.vram.map((value,i) => mid(1518,156,62,value+" GiB free",{
      color:[coral,mint,mint][i],from:[q.open,q.balanced,q.headroom][i],until:[q.midSize,q.fastSize,null][i]})),
    mono(1518,154,"TURBO   /   VRAM",{from:q.turbo,until:q.free,align:"center",size:29,color:blue}),
  ];
  return take(s,"headroom",mouse,body,[q.baseline+30,q.match+33,q.vram+8],
    "Track real free VRAM above the weights. Numbers at left are M=1 graph and community upper endpoints.",
    "C1, C3, C4, C17  /  Headroom and Top-1 versus SQ-20",Transition.crossfade,["glass"]);
}

function fanout(s) {
  const {q} = s;
  const starts = [q.experts,q.verify,q.weights,q.fanout];
  const series = [0,1,2,3,2,3,2,3];
  const cues = [...starts,q.wide,q.t16,q.best,q.down];
  const follow = (values,initial) => track(...cues.flatMap((f,i) =>
    [[f,i?values[series[i-1]]:initial],[f+(i<4?23:17),values[series[i]]]]));
  const mouse = [
    follow(D.experts,0),track(...starts.flatMap((f,i) => [[f,i],[f+23,i+1]])),
    follow([0,1,2,3],0),pop(q.fanout,34),
  ];
  const body = [
    heading(s,"SPARSE MoE","The cost of width","BALANCED   /   math   ·   tok/s",q.open,gold),
    mid(1410,196,47,"Verification width",{from:q.spec,until:q.wide,face:"semi"}),
    ...["M=1","Tree-5","Tree-8","Tree-16"].map((name,i) => {
      const x = 1105+i*203;
      const from = starts[i];
      const color = [blue,gold,mint,coral][i];
      return [
        mid(x,680-1.39*D.fan[i]-69,57,D.fan[i],{from:[q.wide,q.math,q.t8,q.t16][i],max:192,color}),
        mid(x,763,33,name,{from,face:"semi",max:192}),
        mono(x,818,D.timing[i]+" ms",{align:"center",size:27,from:from+18}),
      ];
    }),
    ...series.map((mode,i) =>
      mid(508,871,75,D.experts[mode]+" / 128",{
        from:cues[i]+(i<4?21:15),until:cues[i+1],len:7,dy:4,color:[blue,gold,mint,coral][mode]})),
    mono(508,956,"Estimated active experts",{align:"center",from:q.experts,size:28}),
    mono(1410,920,"Isolated verify time",{align:"center",from:q.verify,until:q.accepts,size:28}),
    group([
      mid(1239,924,47,D.alpha.join(" → "),{color:mint}),
      mono(1239,985,"+"+D.gain+"% accepted",{align:"center",size:27}),
    ],q.accepts),
    group([
      mid(1654,924,60,"−"+D.loss+"%",{color:coral}),
      mono(1654,985,"Net throughput",{align:"center",size:27}),
    ],q.loss),
  ];
  return take(s,"fanout",mouse,body,[q.verify-9,q.latency+9,q.end+16],
    "Inverse project 128 dies. The lit count models uniform routing. Timings are isolated. Rate is live math.",
    "C10  /  BALANCED math_128 and isolated verify sweep",Transition.opticalCrossZoom,["glass"]);
}

function dspark(s) {
  const {q} = s;
  const mouse = [
    track([q.narrow,-1],[q.draft,0],[q.card,0,Easing.linear],[q.llama,1]),
    track([q.llama,0],[q.llama+20,1],[q.vllm,1],[q.vllm+20,2],[q.suite,2],[q.suite+22,3]),
    track([q.cost,0],[q.cost+9,-1],[q.card,0],[q.math,0],[q.math+19,1],[q.code,1],[q.code+19,2]),
    track([q.tree,0],[q.prose,1],[q.was,1],[q.was+18,2],[q.win,2],[q.win+22,3]),
  ];
  const x = [395,960,1525];
  const body = [
    heading(s,"SPECULATIVE DECODE",null,"1× RTX 3090   /   tok/s",q.open,gold),
    type(97,169,76,"Narrow trees",{from:q.open,until:q.draft}),
    type(97,169,76,"DSpark-EUQ",{from:q.draft,until:q.card}),
    type(97,169,76,"Single-card ranges",{from:q.card,until:q.suite}),
    group([
      label(106,390,"Zero-sync GPU graphs",{size:36,from:q.sync}),
      type(95,526,148,D.draft+" ms",{color:gold,from:q.cost}),
      label(107,660,"~"+D.faster+"× faster than Strata",{size:37,from:q.cost}),
    ],null,q.card),
    mono(1818,161,D.draft+" ms   /   Eureka draft",{size:30,color:gold,align:"right",from:q.card,until:q.suite}),
    ...["llama.cpp","vLLM","MIT Strata"].map((name,i) => group([
      mid(x[i],296,40,name,{face:"semi",from:[q.llama,q.vllm,q.llama][i]}),
      mid(x[i],402,101,D.refs[i],{color:[blue,gold,mist][i],from:[q.first,q.second,q.llama][i],max:533}),
      mono(x[i],502,["Sourced   /   draft","Sourced   /   DSpark","Measured   /   SQ-20"][i],
        {from:[q.first,q.second,q.llama][i],align:"center"}),
    ],null,q.suite)),
    type(97,169,76,"Five-prompt peaks",{from:q.suite}),
    mono(1818,161,"Eureka   /   measured",{size:29,color:mist,align:"right",from:q.suite}),
    ...["Math","Code","Prose"].map((name,i) => {
      const f = [q.math,q.code,q.win][i];
      return [
        mid(x[i],282,47,name,{from:i===2?q.tree:f,face:"semi"}),
        mid(x[i],391,136,D.peaks[i],{from:f,color:[gold,mint,mint][i],max:520}),
        mono(x[i],507,["BALANCED T8  ·  128/128 exact","TURBO Q8 T5  ·  "+D.search+" binsearch",
          "TURBO T5  ·  was "+D.was+"  ·  exact"][i],{align:"center",size:27,color:paper,from:f,max:530}),
      ];
    }),
    group([mid(x[2],391,136,D.was,{color:coral}),mono(x[2],507,"SQ-20 T5   /   loss",{align:"center"})],
      q.was,q.win),
    group([rule(100,900,1720),mono(104,964,"3090 context",{size:28,space:1.1}),
      mono(412,964,"llama.cpp draft "+D.refs[0],{size:28,color:blue}),
      mono(964,964,"vLLM DSpark "+D.refs[1],{size:28,color:gold}),
      mono(1816,964,"MIT Strata "+D.refs[2],{size:28,align:"right",color:mist})],q.suite),
  ];
  return take(s,"dspark",mouse,body,[q.cost+31,q.second+23,q.exact+14],
    "Follow the gold signal from a macro contact to three hero plinths. Recede the comparisons into the rail.",
    "C2, C7, C8, C9, C14, C17  /  Source ranges, live draft, prompt-specific results");
}

function limits(s) {
  const {q} = s;
  const mouse = [rise(q.self,33),rise(q.skip,26),rise(q.imma,46),rise(q.change,q.dot-q.change)];
  const body = [
    heading(s,"VERIFICATION","Two honest limits","Inkling-2-Mini   /   1× RTX 3090",q.open,coral),
    mid(500,251,42,"Untrained 4L self-draft",{from:q.self,face:"semi",color:coral}),
    mid(500,874,91,D.slow+" tok/s",{from:q.slow,color:coral}),
    mono(500,970,"Zero extra weights",{from:q.zero,until:q.trained,align:"center",size:29}),
    mono(500,970,"α ≈ 1.1   ·   Needs a trained head",{from:q.trained,align:"center",size:29}),
    mid(1420,251,42,"IMMA  /  DP4A",{from:q.imma,until:q.flag,face:"semi",color:blue}),
    mono(1420,251,"--verify-exact",{from:q.flag,size:42,align:"center",color:mint}),
    mid(1420,874,75,"1-ULP near-ties",{from:q.round,until:q.change,color:blue}),
    mid(1420,874,69,"Per-token DP4A",{from:q.change,until:q.parity,color:mist}),
    mid(1420,874,94,D.parity,{from:q.parity,color:mint}),
    mono(1420,970,"BALANCED prose   ·   Bit-exact parity",{from:q.parity,align:"center",size:28}),
  ];
  return take(s,"limits",mouse,body,[q.slow+40,q.tie+14,q.exact+19],
    "Bypass four hollow wafers. Refract two staggered wavefronts and lock one beam through the prism.",
    "C12, C18  /  Untrained drafter and BALANCED prose_128 DP4A parity");
}

function memory(s) {
  const {q} = s;
  const mouse = [
    track([q.open,-1],[q.serving,0],[q.swa,0],[q.swa+52,40],
      [q.global,40],[q.global+23,48],[q.clone,48],[q.clone+31,64]),
    track([q.conv,0],[q.conv+21,0.4],[q.clone,0.4],[q.clone+33,1]),
    track([q.minsky,0],[q.cow,0.18],[q.collapse,0.18],[q.mib,1]),
    track([q.roll,0],[q.time,1],[q.exact,1],[q.exact+28,2]),
  ];
  const body = [
    heading(s,"MULTI-SESSION SERVING",null,"BALANCED   /   1× RTX 3090",q.open,blue),
    type(98,168,76,"Hybrid memory",{from:q.open,until:q.minsky}),
    type(98,168,76,"Minsky copy-on-write",{from:q.minsky}),
    group([
      type(94,395,128,D.vram[1]+" GiB",{from:q.free,color:mint}),
      label(105,505,"Free VRAM",{size:39,from:q.free}),
      type(103,707,49,"llama.cpp",{from:q.llama,face:"semi"}),
      type(350,707,49,"/  vLLM",{from:q.vllm,face:"semi"}),
      label(105,782,"No native CoW for this hybrid",{from:q.vllm,size:32}),
    ],null,q.mix),
    ...["Sliding-window caches","Global caches","ShortConv4 state"].map((name,i) =>
      group([type(99,322+228*i,101,["40","8",D.state+" MiB"][i],{color:[blue,gold,mist][i]}),
        label(104,409+228*i,name,{size:34})],[q.swa,q.global,q.state][i],q.clone)),
    type(103,277,44,D.slots+" live sessions",{from:q.slots,face:"semi"}),
    group([type(92,449,127,D.virtual+" MiB",{color:coral}),
      label(104,563,"Cloned KV cache",{size:36})],q.virtual,q.shared),
    label(104,448,"Sharing prefixes",{from:q.shared,until:q.mib,size:46,color:blue}),
    group([type(93,438,140,D.kv+" MiB",{color:mint}),
      label(105,552,"−"+D.saving+"% KV   ·   shared prefixes",{size:36})],q.mib),
    group([type(96,716,105,D.roll+" µs",{color:blue}),
      label(104,812,"Rollback   ·   "+D.matches+" exact",{size:35})],q.time),
    mono(105,948,D.error+" logit error   ·   "+D.free+" GiB free",{from:q.exact,size:30}),
  ];
  return take(s,"memory",mouse,body,[q.vllm+61,q.virtual+32,q.exact+35],
    "Raise 40 window and 8 global rings. Collapse 64 clones onto the shared prefix and pulse the rollback.",
    "C4, C13  /  Shared-prefix live KV only. ShortConv4 is separate.",Transition.opticalCrossZoom);
}

function resolve(s) {
  const {q} = s;
  const mouse = [pop(q.plain,39),pop(q.spec,39),pop(q.time,41),rise(q.build,q.spills-q.build)];
  const body = [
    heading(s,"EUREKA ENGINE","Inkling-2-Mini","1× RTX 3090   /   24 GB",q.open),
    ...[D.speeds[2],D.peaks[0],D.roll].map((number,i) => {
      const y = [321,510,699][i];
      const color = [mint,gold,blue][i];
      return group([
        type(96,y,139,number,{color,max:416}),
        i===2 && type(405,y+28,55,"µs",{color,face:"semi"}),
        type(539,y-24,43,["Plain","Speculative","64-slot CoW"][i],{face:"semi"}),
        mono(541,y+35,["TURBO   /   tok/s","Math   /   tok/s","Rollback   /   "+D.kv+" MiB"][i],{size:29}),
      ],[q.plain,q.spec,q.time][i],null,16,13);
    }),
    group([rule(100,843,1720),
      type(102,909,33,D.builds+" / "+D.builds+" CUDA builds",{face:"semi",until:q.spills}),
      type(102,909,33,D.builds+" / "+D.builds+" zero-spill CUDA builds",{face:"semi",from:q.spills}),
      mono(693,910,"sm_75..sm_120",{size:27,color:mist,from:q.arch})],q.build),
    type(1818,909,32,"0 compute-sanitizer errors   ·   sm_86",{from:q.errors,align:"right",face:"semi"}),
    mono(102,990,"feat/inkling-euq-minsky-peak",{from:q.code,size:30,color:mint}),
  ];
  return take(s,"resolve",mouse,body,[q.spec+33,q.build-22,s.duration-2],
    "Match the prefix socket to the opening die. Pulse the hero figures, seat all layers and hold the receipt.",
    "C3, C7, C13, C15  /  TURBO, BALANCED math and shared-prefix rollback",Transition.lumaFade);
}

export default function buildFilm() {
  const scenes = [baselines, recurrence, loopmix, headroom, fanout, dspark, limits, memory, resolve];
  return <Film width={width} height={height} fps={fps} fonts={fonts}
    grade={cinemaGrade({look:Look.agxClean,halation:0.34,grain:0.10})} audioMap={soundtrack()}>
    {scenes.map((fn,i) => fn(shots[i]))}
  </Film>;
}
