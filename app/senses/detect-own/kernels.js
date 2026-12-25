// D-FINE-n operators expressed as WGSL, dispatched by runner.js on browser WebGPU or Dawn/Metal.
// All graph values are f32. Indices and shape constants in the ONNX export fit exactly in f32.
const prod = a => a.reduce((x, y) => x * y, 1);
const stride = (s, i) => prod(s.slice(i + 1));
const lit = n => `${Number(n)}u`;
const shapeIndex = (j, out, src, coords = null) => {
  if (!src.length) return '0u';
  const pad = out.length - src.length;
  return src.map((dim, k) => {
    if (dim === 1) return null;
    const o = k + pad;
    const c = coords?.[o] ?? `((${j} / ${lit(stride(out, o))}) % ${lit(out[o])})`;
    return stride(src, k) === 1 ? `(${c})` : `(${c}) * ${lit(stride(src, k))}`;
  }).filter(Boolean).join(' + ') || '0u';
};
const decl = (inputs, outputs = 1) => [
  ...Array.from({length:inputs},(_,j)=>`@group(0) @binding(${j}) var<storage, read> i${j}: array<f32>;`),
  ...Array.from({length:outputs},(_,j)=>`@group(0) @binding(${inputs+j}) var<storage, read_write> o${j}: array<f32>;`),
].join('\n');
const entry = (body, n, bindings, rows = false) => ({
  code: `${bindings}\n@compute @workgroup_size(64) fn main(@builtin(global_invocation_id) gid: vec3<u32>) { let j = gid.x; if (j >= ${lit(n)}) { return; } ${body} }`,
  count: n,
});
const cval = (n, values, input) => values[n.i[input]];
const attr = (n, key, fallback) => n.a[key] ?? fallback;
const axis = (x, rank) => x < 0 ? x + rank : x;

/** Build one shader for one ONNX node. Shape-only nodes are aliases handled by runner.js. */
export function makeKernel(n, shapes, values, output = 0) {
  const ins = n.i.filter(x => x >= 0), s = ins.map(x => shapes[x]);
  const y = shapes[n.o[output]], N = prod(y), b = decl(ins.length);
  const ix = (k, coords) => `i${k}[${shapeIndex('j', y, s[k], coords)}]`;
  const simple = expr => entry(`o0[j] = ${expr};`, N, b);
  if (['Add','Sub','Mul','Div'].includes(n.op)) {
    const op = {Add:'+',Sub:'-',Mul:'*',Div:'/'}[n.op];
    return simple(`${ix(0)} ${op} ${ix(1)}`);
  }
  if (['Relu','Sigmoid','Log','Erf'].includes(n.op)) {
    const x = 'i0[j]';
    const expr = {Relu:`max(${x}, 0.0)`,Sigmoid:`1.0 / (1.0 + exp(-${x}))`,Log:`log(${x})`,
      // Abramowitz-Stegun 7.1.26. Absolute error <= 1.5e-7.
      Erf:`erf_approx(${x})`}[n.op];
    const k = simple(expr);
    if (n.op === 'Erf') k.code = k.code.replace('@compute', `fn erf_approx(x: f32) -> f32 { let t = 1.0 / (1.0 + 0.3275911 * abs(x)); let p = (((((1.061405429*t - 1.453152027)*t) + 1.421413741)*t - 0.284496736)*t + 0.254829592)*t; return sign(x) * (1.0 - p*exp(-x*x)); }\n@compute`);
    return k;
  }
  if (n.op === 'Clip') {
    const lo = cval(n, values, 1)?.[0] ?? -3.4e38, hi = cval(n, values, 2)?.[0] ?? 3.4e38;
    return simple(`clamp(i0[j], ${lo}, ${hi})`);
  }
  if (n.op === 'Conv') {
    const [batch,ci,hi,wi] = s[0], [co,cig,kh,kw] = s[1], [, ,ho,wo] = y;
    const group = attr(n,'group',1), cog=co/group, st=attr(n,'strides',[1,1]), dil=attr(n,'dilations',[1,1]), pad=attr(n,'pads',[0,0,0,0]);
    const body = `let ox = j % ${lit(wo)}; let oy = (j / ${lit(wo)}) % ${lit(ho)};
      let oc = (j / ${lit(wo*ho)}) % ${lit(co)}; let bn = j / ${lit(wo*ho*co)};
      var sum: f32 = ${ins.length>2?'i2[oc]':'0.0'};
      for (var ic:u32=0u; ic<${lit(cig)}; ic=ic+1u) {
        for (var ky:u32=0u; ky<${lit(kh)}; ky=ky+1u) {
          let yy=i32(oy*${lit(st[0])}+ky*${lit(dil[0])})-${pad[0]};
          if (yy<0 || yy>=${hi}) {continue;}
          for (var kx:u32=0u; kx<${lit(kw)}; kx=kx+1u) {
            let xx=i32(ox*${lit(st[1])}+kx*${lit(dil[1])})-${pad[1]};
            if (xx<0 || xx>=${wi}) {continue;}
            let src=(((bn*${lit(ci)}+(oc/${lit(cog)})*${lit(cig)}+ic)*${lit(hi)}+u32(yy))*${lit(wi)}+u32(xx));
            let wt=(((oc*${lit(cig)}+ic)*${lit(kh)}+ky)*${lit(kw)}+kx);
            sum = sum + i0[src]*i1[wt];
          }
        }
      } o0[j]=sum;`;
    return entry(body,N,b);
  }
  if (n.op === 'Gemm' || n.op === 'MatMul') {
    const [m,k] = s[0].slice(-2), width=y.at(-1), batchSize=prod(y.slice(0,-2));
    const matA=m*k, matB=k*width, matO=m*width;
    const bBatch=prod(s[1].slice(0,-2));
    const body=`let col=j%${lit(width)}; let row=(j/${lit(width)})%${lit(m)}; let batch=j/${lit(matO)};
      var sum:f32=${n.op==='Gemm'&&ins.length>2?'i2[col]':'0.0'};
      for(var kk:u32=0u;kk<${lit(k)};kk=kk+1u) {
        sum=sum+i0[batch*${lit(matA)}+row*${lit(k)}+kk]*i1[${bBatch===1?'0u':'batch*'+lit(matB)}+kk*${lit(width)}+col];
      } o0[j]=sum;`;
    return entry(body,N,b);
  }
  if (n.op === 'LayerNormalization') {
    const width=y.at(-1), rows=N/width, eps=attr(n,'epsilon',1e-5);
    const body=`let base=j*${lit(width)}; var mean=0.0;
      for(var k:u32=0u;k<${lit(width)};k=k+1u){mean=mean+i0[base+k];} mean=mean/${width}.0;
      var variance=0.0; for(var k:u32=0u;k<${lit(width)};k=k+1u){let d=i0[base+k]-mean;variance=variance+d*d;}
      let inv=inverseSqrt(variance/${width}.0+${eps});
      for(var k:u32=0u;k<${lit(width)};k=k+1u){o0[base+k]=(i0[base+k]-mean)*inv*i1[k]+i2[k];}`;
    return entry(body,rows,b);
  }
  if (n.op === 'Softmax') {
    const width=y.at(-1), rows=N/width;
    const body=`let base=j*${lit(width)};var mx=-3.4e38;
      for(var k:u32=0u;k<${lit(width)};k=k+1u){mx=max(mx,i0[base+k]);}
      var sum=0.0;for(var k:u32=0u;k<${lit(width)};k=k+1u){sum=sum+exp(i0[base+k]-mx);}
      for(var k:u32=0u;k<${lit(width)};k=k+1u){o0[base+k]=exp(i0[base+k]-mx)/sum;}`;
    return entry(body,rows,b);
  }
  if (n.op === 'Transpose') {
    const perm=attr(n,'perm',s[0].map((_,i)=>s[0].length-1-i));
    const coords=s[0].map((_,k)=>{const p=perm.indexOf(k);return `((${`j`} / ${lit(stride(y,p))}) % ${lit(y[p])})`;});
    const src=s[0].map((_,k)=>stride(s[0],k)===1?coords[k]:`${coords[k]} * ${lit(stride(s[0],k))}`).join(' + ');
    return simple(`i0[${src}]`);
  }
  if (n.op === 'Concat') {
    const ax=axis(attr(n,'axis',0),y.length), inner=stride(y,ax), outerDim=y[ax];
    let offset=0;
    const clauses=s.map((sh,k)=>{const start=offset;offset+=sh[ax];
      return `${k===0?'if':'else if'} (part < ${lit(offset)}) { o0[j]=i${k}[(outer*${lit(sh[ax])}+part-${lit(start)})*${lit(inner)}+within]; }`;
    }).join(' ');
    return entry(`let within=j%${lit(inner)};let part=(j/${lit(inner)})%${lit(outerDim)};let outer=j/${lit(inner*outerDim)};${clauses}`,N,b);
  }
  if (n.op === 'Split') {
    const ax=axis(attr(n,'axis',0),y.length), inner=stride(y,ax);
    const offset=n.o.slice(0,output).reduce((a,id)=>a+shapes[id][ax],0);
    return entry(`let within=j%${lit(inner)};let part=(j/${lit(inner)})%${lit(y[ax])};let outer=j/${lit(inner*y[ax])};o0[j]=i0[(outer*${lit(s[0][ax])}+part+${lit(offset)})*${lit(inner)}+within];`,N,b);
  }
  if (n.op === 'Slice') {
    const begins=Array.from(cval(n,values,1)),axes=cval(n,values,3)??begins.map((_,i)=>i),steps=cval(n,values,4)??begins.map(()=>1);
    const starts=s[0].map(()=>0), rates=s[0].map(()=>1);
    for(let i=0;i<begins.length;i++) { const a=axis(axes[i],s[0].length),d=s[0][a];
      starts[a]=begins[i]<0?Math.max(0,begins[i]+d):Math.min(begins[i],d);rates[a]=steps[i]; }
    const parts=s[0].map((_,k)=>{
      const coord=`((j/${lit(stride(y,k))})%${lit(y[k])})`;
      const t=`(${lit(starts[k])}+${coord}*${lit(rates[k])})`;
      return stride(s[0],k)===1?t:`${t}*${lit(stride(s[0],k))}`;
    });
    return simple(`i0[${parts.join(' + ')}]`);
  }
  if (n.op === 'Pad') {
    const pads=Array.from(cval(n,values,1)),rank=s[0].length;
    const c=s[0].map((_,k)=>`i32((j/${lit(stride(y,k))})%${lit(y[k])})-${pads[k]}`);
    const valid=c.map((v,k)=>`${v}>=0 && ${v}<${s[0][k]}`).join(' && ');
    const idx=c.map((v,k)=>stride(s[0],k)===1?`u32(${v})`:`u32(${v})*${lit(stride(s[0],k))}`).join(' + ');
    return entry(`if(${valid}){o0[j]=i0[${idx}];}else{o0[j]=0.0;}`,N,b);
  }
  if (n.op === 'Tile') {
    const idx=s[0].map((d,k)=>{const v=`((j/${lit(stride(y,k))})%${lit(y[k])})%${lit(d)}`;return stride(s[0],k)===1?v:`${v}*${lit(stride(s[0],k))}`;}).join(' + ');
    return simple(`i0[${idx}]`);
  }
  if (n.op === 'Gather') {
    const ax=axis(attr(n,'axis',0),s[0].length), raw=Math.trunc(cval(n,values,1)[0]);
    const ind=raw<0?raw+s[0][ax]:raw;
    const parts=s[0].map((d,k)=>{const v=k===ax?lit(ind):`((j/${lit(stride(y,k<ax?k:k-1))})%${lit(y[k<ax?k:k-1])})`;
      return stride(s[0],k)===1?v:`${v}*${lit(stride(s[0],k))}`;}).join(' + ');
    return simple(`i0[${parts}]`);
  }
  if (n.op === 'GatherElements') {
    const ax=axis(attr(n,'axis',0),s[0].length), coords=s[0].map((d,k)=>k===ax?'u32(i1[j])':`((j/${lit(stride(y,k))})%${lit(y[k])})`);
    const idx=coords.map((v,k)=>stride(s[0],k)===1?v:`${v}*${lit(stride(s[0],k))}`).join(' + ');
    return simple(`i0[${idx}]`);
  }
  if (n.op === 'TopK') {
    const width=s[0].at(-1),keep=y.at(-1),rows=prod(y.slice(0,-1));
    const body=`let base=j*${lit(width)};var prev=3.4e38;var prevIdx=0u;
      for(var p:u32=0u;p<${lit(keep)};p=p+1u){
        var best=-3.4e38;var bestIdx=0u;
        for(var k:u32=0u;k<${lit(width)};k=k+1u){let v=i0[base+k];
          if((v<prev || (v==prev && k>prevIdx)) && (v>best || (v==best && k<bestIdx))){best=v;bestIdx=k;}}
        o0[j*${lit(keep)}+p]=${output===0?'best':'f32(bestIdx)'};prev=best;prevIdx=bestIdx;
      }`;
    return entry(body,rows,b);
  }
  if (['ReduceSum','ReduceMean','ReduceMax'].includes(n.op)) {
    const width=s[0].at(-1), rows=prod(s[0].slice(0,-1));
    const init=n.op==='ReduceMax'?'-3.4e38':'0.0',combine=n.op==='ReduceMax'?'max(value,i0[base+k])':'value+i0[base+k]';
    const result=n.op==='ReduceMean'?`value/${width}.0`:'value';
    return entry(`let base=j*${lit(width)};var value=${init};for(var k:u32=0u;k<${lit(width)};k=k+1u){value=${combine};}o0[j]=${result};`,rows,b);
  }
  if (n.op === 'MaxPool') {
    const [,ch,hi,wi]=s[0], [,,ho,wo]=y, kernel=attr(n,'kernel_shape',[2,2]),st=attr(n,'strides',[1,1]);
    const body=`let ox=j%${lit(wo)};let oy=(j/${lit(wo)})%${lit(ho)};let plane=j/${lit(wo*ho)};var best=-3.4e38;
      for(var ky:u32=0u;ky<${lit(kernel[0])};ky=ky+1u){for(var kx:u32=0u;kx<${lit(kernel[1])};kx=kx+1u){
        let yy=oy*${lit(st[0])}+ky;let xx=ox*${lit(st[1])}+kx;
        if(yy<${lit(hi)} && xx<${lit(wi)}){best=max(best,i0[(plane*${lit(hi)}+yy)*${lit(wi)}+xx]);}
      }}o0[j]=best;`;
    return entry(body,N,b);
  }
  if (n.op === 'Resize') {
    const [,ch,hi,wi]=s[0], [,,ho,wo]=y;
    const body=`let ox=j%${lit(wo)};let oy=(j/${lit(wo)})%${lit(ho)};let plane=j/${lit(wo*ho)};
      let sy=min(${lit(hi-1)},oy*${lit(hi)}/${lit(ho)});let sx=min(${lit(wi-1)},ox*${lit(wi)}/${lit(wo)});
      o0[j]=i0[(plane*${lit(hi)}+sy)*${lit(wi)}+sx];`;
    return entry(body,N,b);
  }
  if (n.op === 'GridSample') {
    const [,channels,hi,wi]=s[0], [batch,,ho,wo]=y;
    const sample=`fn sample(n:u32,c:u32,yy:i32,xx:i32)->f32 {if(xx<0 || yy<0 || xx>=${wi} || yy>=${hi}){return 0.0;}return i0[((n*${lit(channels)}+c)*${lit(hi)}+u32(yy))*${lit(wi)}+u32(xx)];}`;
    const body=`let ox=j%${lit(wo)};let oy=(j/${lit(wo)})%${lit(ho)};let c=(j/${lit(wo*ho)})%${lit(channels)};let n=j/${lit(wo*ho*channels)};
      let gi=((n*${lit(ho)}+oy)*${lit(wo)}+ox)*2u;
      let fx=((i1[gi]+1.0)*${wi}.0-1.0)*0.5;let fy=((i1[gi+1u]+1.0)*${hi}.0-1.0)*0.5;
      let x0=i32(floor(fx));let y0=i32(floor(fy));let dx=fx-f32(x0);let dy=fy-f32(y0);
      o0[j]=(1.0-dy)*((1.0-dx)*sample(n,c,y0,x0)+dx*sample(n,c,y0,x0+1))+
        dy*((1.0-dx)*sample(n,c,y0+1,x0)+dx*sample(n,c,y0+1,x0+1));`;
    const k=entry(body,N,b);k.code=k.code.replace('@compute',`${sample}\n@compute`);return k;
  }
  throw new Error(`unsupported D-FINE-n node ${n.op}`);
}
