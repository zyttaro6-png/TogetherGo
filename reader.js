/* Standalone PP-OCRv4 Chinese text recognition. See credits.txt for licenses. */
importScripts('./ort.wasm.min.js')
ort.env.wasm.numThreads=1
ort.env.wasm.simd=true
ort.env.wasm.wasmPaths=new URL('./',location.href).href
ort.env.logLevel='error'
let ready
async function init(){
 const fetchFile=async name=>{const r=await fetch('./'+name);if(!r.ok)throw Error('resources');return r}
 const [bytes,dictionary]=await Promise.all([fetchFile('ch.onnx').then(r=>r.arrayBuffer()),fetchFile('keys.txt').then(r=>r.text())])
 const model=await ort.InferenceSession.create(new Uint8Array(bytes),{executionProviders:['wasm'],graphOptimizationLevel:'all'})
 return [model,['',...dictionary.trimEnd().split(/\r?\n/),' ']]
}
self.onmessage=async e=>{
 try{
  const [model,chars]=await (ready??=init())
  const result=[]
  for(const [i,line] of e.data.entries()){
   postMessage({n:i,total:e.data.length})
   const {w,pixels}=line,N=w*48,f=new Float32Array(N*3)
   for(let j=0;j<N;j++)for(let c=0;c<3;c++)f[j+N*c]=pixels[4*j+2-c]/127.5-1
   const value=await model.run({[model.inputNames[0]]:new ort.Tensor('float32',f,[1,3,48,w])})
   const res=value[model.outputNames[0]],n=res.dims.at(-1),a=res.data
   let last=0,s='',score=0,count=0
   for(let offset=0;offset<a.length;offset+=n){
    let id=0
    for(let j=1;j<n;j++)if(a[offset+j]>a[offset+id])id=j
    if(id&&id!==last){s+=chars[id]||'';score+=a[offset+id];count++}
    last=id
   }
   if(count&&score/count>.63)result.push(s.trim())
  }
  postMessage({result})
 }catch(err){postMessage({error:String(err).slice(0,240)})}
}
