/* Standalone PP-OCRv4 Chinese text recognition. See credits.txt for licenses. */
let ready
async function asset(name,size){
 const url=new URL(name,location.href).href
 let cache
 try{cache=await caches.open('tg-ocr-42');const hit=await cache.match(url);if(hit){const bytes=await hit.arrayBuffer();if(bytes.byteLength===size)return bytes}}catch{}
 for(let i=0;i<2;i++){
  const abort=new AbortController(),timer=setTimeout(()=>abort.abort(),44000)
  try{
   const res=await fetch(url,{signal:abort.signal,cache:i?'reload':'default'})
   if(!res.ok)throw Error()
   const bytes=await res.arrayBuffer()
   if(bytes.byteLength!==size)throw Error()
   if(cache)cache.put(url,new Response(bytes)).catch(()=>{})
   return bytes
  }catch{if(i)throw Error('resources');postMessage({progress:'网络较慢，正在重试下载识别组件…'})}
  finally{clearTimeout(timer)}
 }
}
async function init(){
 try{importScripts('./ort.wasm.min.js')}catch{importScripts('./ort.wasm.min.js?v=42')}
 ort.env.wasm.numThreads=1
 ort.env.wasm.simd=true
 ort.env.logLevel='error'
 const [bytes,wasm,keys]=await Promise.all([asset('ch.onnx',10822323),asset('ort-wasm-simd.wasm',10551547),asset('keys.txt',26249)])
 const dictionary=new TextDecoder().decode(keys)
 ort.env.wasm.wasmBinary=new Uint8Array(wasm)
 postMessage({progress:'识别组件已就绪，正在读取文字…'})
 try{
 const model=await ort.InferenceSession.create(new Uint8Array(bytes),{executionProviders:['wasm'],graphOptimizationLevel:'all'})
 return [model,['',...dictionary.trimEnd().split(/\r?\n/),' ']]
 }catch{throw Error("runtime")}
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
