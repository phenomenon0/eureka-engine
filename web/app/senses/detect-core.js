// Detector selector shared by the app camera and demos. ?detect=own opts into the
// native WGSL graph while its 23-image gate is being completed. ORT is labelled.
const query=typeof location==='undefined'?new URLSearchParams():new URLSearchParams(location.search);
const requestOwn=query.get('detect')==='own';
const ownDefault=false; // flip only after MEGA-M3N/MEASURE.json records all gates PASS
let pending=null, backend=null, fallback=null, selected='ort', loadInfo=null;
export const label='D-FINE-n (COCO-80), in this tab';

async function open() {
  if(requestOwn||ownDefault) {
    try {
      const own=await import('./detect-own/core.js');
      loadInfo=await own.prepare();backend=own;selected='own';fallback=null;
      return own;
    } catch(e) { fallback=`native WGSL unavailable: ${e instanceof Error?e.message:String(e)}`; }
  }
  const ort=await import('./detect-ort.js');
  loadInfo=await ort.prepare();backend=ort;selected='ort';return ort;
}
export async function prepare(){pending ??= open().catch(e=>{pending=null;throw e;});await pending;return {...loadInfo,fallback};}
export async function release(){const m=await pending?.catch(()=>null);pending=null;backend=null;loadInfo=null;await m?.release?.();}
export async function detect(el,thr=0.5){pending ??= open().catch(e=>{pending=null;throw e;});const m=await pending;
  try {const r=await m.detect(el,thr);return {...r,model:selected==='own'?r.model:`${r.model} · ORT-web fallback`,fallback};}
  catch(e){if(selected!=='own')throw e;
    fallback=`native WGSL failed: ${e instanceof Error?e.message:String(e)}`;
    await m.release();backend=await import('./detect-ort.js');loadInfo=await backend.prepare();selected='ort';pending=Promise.resolve(backend);
    const r=await backend.detect(el,thr);return {...r,model:`${r.model} · ORT-web fallback`,fallback};
  }
}
globalThis.__bendDetectCore={detect,prepare,release,label};
