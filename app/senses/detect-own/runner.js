import { makeKernel } from './kernels.js';

const size = shape => shape.reduce((a,b)=>a*b,1);
const U = globalThis.GPUBufferUsage ?? {MAP_READ:1,COPY_SRC:4,COPY_DST:8,STORAGE:128};
const M = globalThis.GPUMapMode ?? {READ:1};
const STORAGE = U.STORAGE | U.COPY_SRC | U.COPY_DST;

/** The same graph and kernels run in browser WebGPU and Node Dawn/Metal. */
export class DFineNative {
  constructor(device, graph, bytes) {
    this.device=device; this.graph=graph; this.bytes=bytes;
    this.values=[]; this.weights=new Map(); this.pipelines=new Map(); this.dispatches=0;
    const floats=new Float32Array(bytes);
    for(const [key,[offset,count]] of Object.entries(graph.weights)) {
      const id=Number(key), v=floats.subarray(offset/4,offset/4+count);
      this.values[id]=v;
      const buf=device.createBuffer({size:Math.max(4,v.byteLength),usage:STORAGE,mappedAtCreation:true});
      new Float32Array(buf.getMappedRange()).set(v);buf.unmap();this.weights.set(id,buf);
    }
    this.lastUse=Array(graph.names.length).fill(-1);
    graph.nodes.forEach((n,j)=>n.i.forEach(id=>{if(id>=0)this.lastUse[id]=j;}));
  }
  static async fromURL(device, base=new URL('./',import.meta.url)) {
    const [model,weights]=await Promise.all([
      fetch(new URL('model.json',base)).then(r=>{if(!r.ok)throw Error(`model plan ${r.status}`);return r.json();}),
      fetch(new URL('weights.bin',base)).then(r=>{if(!r.ok)throw Error(`detector weights ${r.status}`);return r.arrayBuffer();}),
    ]);
    return new DFineNative(device,model,weights);
  }
  async pipeline(code,label) {
    let pending=this.pipelines.get(code);
    if(!pending) {
      pending=(async()=>{
        const module=this.device.createShaderModule({label,code});
        const info=await module.getCompilationInfo();
        const errors=info.messages.filter(m=>m.type==='error');
        if(errors.length)throw Error(`${label}: ${errors.map(e=>`${e.lineNum}:${e.linePos} ${e.message}`).join('; ')}`);
        return this.device.createComputePipelineAsync({label,layout:'auto',compute:{module,entryPoint:'main'}});
      })();this.pipelines.set(code,pending);
    }
    return pending;
  }
  /** x is CHW f32 in [0,1] after 640x640 stretch. capture accepts graph tensor names or IDs. */
  async run(x,{capture=[],chunk=48}={}) {
    if(x.length!==3*640*640)throw Error(`D-FINE-n expects 3x640x640 f32; got ${x.length}`);
    const {device,graph}=this, tensors=new Map(this.weights), temps=new Set(), copied=new Map();
    const input=device.createBuffer({size:x.byteLength,usage:STORAGE,mappedAtCreation:true});
    new Float32Array(input.getMappedRange()).set(x);input.unmap();tensors.set(graph.input,input);temps.add(input);
    const captures=new Set(capture.map(q=>typeof q==='number'?q:graph.names.indexOf(q)));
    let encoder=device.createCommandEncoder();let since=0;
    const stage=(id)=>{
      const bytes=Math.max(4,size(graph.shapes[id])*4), staging=device.createBuffer({size:bytes,usage:U.COPY_DST|U.MAP_READ});
      encoder.copyBufferToBuffer(tensors.get(id),0,staging,0,bytes);copied.set(id,staging);
    };
    const flush=async(j)=>{
      device.queue.submit([encoder.finish()]);await device.queue.onSubmittedWorkDone();
      const keep=new Set(graph.outputs);
      for(const [id,buf] of tensors)if(!this.weights.has(id)&&this.lastUse[id]<=j&&!keep.has(id))tensors.delete(id);
      const alive=new Set(tensors.values());
      for(const buf of temps)if(!alive.has(buf)){buf.destroy();temps.delete(buf);}
      encoder=device.createCommandEncoder();since=0;
    };
    try {
      for(let j=0;j<graph.nodes.length;j++) {
        const n=graph.nodes[j];
        if(['Reshape','Unsqueeze','Squeeze'].includes(n.op)) {
          tensors.set(n.o[0],tensors.get(n.i[0]));
          if(captures.has(n.o[0]))stage(n.o[0]);
          continue;
        }
        for(let out=0;out<n.o.length;out++) {
          const id=n.o[out], outSize=Math.max(4,size(graph.shapes[id])*4);
          const dst=device.createBuffer({size:outSize,usage:STORAGE});tensors.set(id,dst);temps.add(dst);
          const {code,count}=makeKernel(n,graph.shapes,this.values,out);
          const pipe=await this.pipeline(code,`${j}:${n.op}:${out}`);
          const buffers=[...n.i.filter(i=>i>=0).map(i=>tensors.get(i)),dst];
          if(buffers.some(v=>!v))throw Error(`missing input at ${j}:${n.op}`);
          // WebGPU's auto layout removes declarations unused by a specialized shader.
          const used=new Set([...code.matchAll(/\bi(\d+)\[/g)].map(m=>Number(m[1])));
          used.add(buffers.length-1);
          const bind=device.createBindGroup({layout:pipe.getBindGroupLayout(0),entries:buffers.flatMap((buffer,binding)=>used.has(binding)?[{binding,resource:{buffer}}]:[])});
          const pass=encoder.beginComputePass({label:`${j}:${n.op}`});
          pass.setPipeline(pipe);pass.setBindGroup(0,bind);pass.dispatchWorkgroups(Math.ceil(count/64));pass.end();this.dispatches++;
          if(captures.has(id))stage(id);
        }
        since++;
        if(since>=chunk)await flush(j);
      }
      for(const id of graph.outputs)stage(id);
      device.queue.submit([encoder.finish()]);await device.queue.onSubmittedWorkDone();
      const result={};
      for(const [id,buf] of copied){await buf.mapAsync(M.READ);result[graph.names[id]]=new Float32Array(buf.getMappedRange().slice(0));buf.unmap();buf.destroy();}
      return {logits:result.logits,boxes:result.boxes,layers:result,dispatches:this.dispatches};
    } finally {
      for(const buf of temps)buf.destroy();
      for(const buf of copied.values())try{buf.destroy();}catch{}
    }
  }
  close(){for(const b of this.weights.values())b.destroy();this.weights.clear();this.pipelines.clear();}
}

export async function openBrowserDetector() {
  const adapter=await navigator.gpu?.requestAdapter({powerPreference:'high-performance'});
  if(!adapter)throw Error('WebGPU adapter unavailable');
  const device=await adapter.requestDevice();
  return DFineNative.fromURL(device);
}
