import {openBrowserDetector} from './runner.js';

const SZ=640;
let model=null, pending=null, cx=null, names=null, loadMs=0;
export const label='D-FINE-n native WGSL (WebGPU)';

export async function prepare() {
  pending ??= (async()=>{
    const t0=performance.now();
    const [m,ref]=await Promise.all([
      openBrowserDetector(),
      fetch(new URL('../assets/dfine_n_ref.json',import.meta.url)).then(r=>r.json()),
    ]);
    model=m;names=ref.names;loadMs=Math.round(performance.now()-t0);
    return {ep:'webgpu',load_ms:loadMs};
  })().catch(e=>{pending=null;throw e;});
  return pending;
}
export async function release() {
  await pending?.catch(()=>{});
  pending=null;
  model?.close();model?.device.destroy();model=null;names=null;
}
/** Source-space boxes and scores follow the existing detect-core contract. */
export async function detect(el,thr=0.5) {
  await prepare();
  const t0=performance.now(), W=el.videoWidth||el.naturalWidth||el.width, H=el.videoHeight||el.naturalHeight||el.height;
  cx ??= new OffscreenCanvas(SZ,SZ).getContext('2d',{willReadFrequently:true});
  cx.drawImage(el,0,0,SZ,SZ);
  const d=cx.getImageData(0,0,SZ,SZ).data, P=SZ*SZ, x=new Float32Array(3*P);
  for(let i=0;i<P;i++){x[i]=d[4*i]/255;x[P+i]=d[4*i+1]/255;x[2*P+i]=d[4*i+2]/255;}
  const {logits:L,boxes:B}=await model.run(x),nc=80,hit=[];
  for(let i=0;i<L.length;i++){const score=1/(1+Math.exp(-L[i]));if(score>=thr)hit.push([i,score]);}
  hit.sort((a,b)=>b[1]-a[1]);
  const dets=hit.slice(0,100).map(([i,score])=>{const q=(i/nc)|0,c=i%nc,b=B.subarray(4*q,4*q+4);
    return {cls:names[c],c,score:+score.toFixed(4),xyxy:[(b[0]-b[2]/2)*W,(b[1]-b[3]/2)*H,(b[0]+b[2]/2)*W,(b[1]+b[3]/2)*H].map(v=>+v.toFixed(1))};});
  return {dets,ep:'webgpu',ms:Math.round(performance.now()-t0),load_ms:loadMs,model:label};
}
