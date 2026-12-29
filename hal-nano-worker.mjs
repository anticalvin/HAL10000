import {PROFILES,LIMITS,modelURL,requestFor,harnessRequest,fitTokens,nanoProfile,modelReceipt} from './hal-nano-config.mjs';
let engine=null,profile=null,busy=false;
let harness=false;
const post=(id,type,data={})=>{
 if(!harness){self.postMessage({id,type,...data});return;}
 if(type==='progress'){self.postMessage({progress:Math.round((Number(data.fraction)||0)*100),file:'Nano model'});}
 else if(type==='ready'){self.postMessage({ready:true,checkpoint:'hal-nano-'+profile});}
 else if(type==='answer'){self.postMessage({inferenceMs:Math.round(data.seconds*1000),tokenBudget:data.tokenBudget});self.postMessage({answer:data.text,...(data.warmId===undefined?{}:{warmId:data.warmId})});}
 else if(type==='error')self.postMessage({error:data.message});
};
self.onmessage=async({data:m})=>{
 if(m.load===true)harness=true;
 const id=m.id,action=harness?(m.load?'load':'ask'):m.action;
 if(busy){post(id,'error',{message:'Another operation is running.'});return;}
 busy=true;
 try{
  if(action==='load'){
   if(engine)throw Error('Unload first before changing models.');
   const selected=harness?nanoProfile(m.model):m.profile;
   const p=PROFILES[selected]; if(!p)throw Error('Unknown profile.');
   const start=performance.now();
   if(selected==='gpu'){
    if(!self.navigator.gpu||!await self.navigator.gpu.requestAdapter())throw Error('No WebGPU adapter in this browser. Try CPU compatibility explicitly.');
    const {MLCEngine}=await import('./vendor/webllm/index.js');
    engine=new MLCEngine({appConfig:{model_list:[{model:modelURL(p),model_id:p.model,model_lib:p.library,low_resource_required:true,overrides:{context_window_size:LIMITS.context}}]},initProgressCallback:x=>post(id,'progress',{text:String(x.text||'Loading WebGPU model…'),fraction:x.progress})});
    await engine.reload(p.model,{context_window_size:LIMITS.context});
   }else{
    const {Wllama}=await import('./vendor/wllama/index.js');
    engine=new Wllama({default:new URL('./vendor/wllama/wasm/wllama.wasm',import.meta.url).href},{parallelDownloads:1});
    await engine.loadModelFromUrl(modelURL(p)+p.model,{n_threads:1,n_ctx:LIMITS.context,n_parallel:1,ctx_shift:false,n_batch:128,n_ubatch:128,n_gpu_layers:0,progressCallback:({loaded,total})=>post(id,'progress',{text:'Downloading weights '+Math.round(loaded/1048576)+' / '+Math.round(total/1048576)+' MiB',fraction:total?loaded/total:0})});
   }
   profile=selected;
   post(id,'ready',{receipt:modelReceipt(profile),seconds:(performance.now()-start)/1000});
  }else if(action==='ask'){
   if(!engine||!profile)throw Error('Load a local model first.');
   const start=performance.now();
   const raw=harness?harnessRequest(m):requestFor(m.prompt);
   const req=await fitTokens(raw,text=>engine.tokenize(text));
   const stream=profile==='gpu'?await engine.chat.completions.create({...req,stream:true}):await engine.createChatCompletion({...req,stream:true});
   let output='',first=null,usage=null;
   for await(const chunk of stream){
    const fragment=chunk.choices?.[0]?.delta?.content||'';
    if(fragment){if(first===null)first=(performance.now()-start)/1000;output+=fragment;post(id,'token',{text:fragment});}
    if(chunk.usage)usage=chunk.usage;
   }
   if(!output.trim())throw Error('Model returned no text.');
   post(id,'answer',{text:output,seconds:(performance.now()-start)/1000,first,usage,tokenBudget:req.max_tokens,warmId:m.warmId});
  }else throw Error('Unknown operation.');
 }catch(error){post(id,'error',{message:String(error?.message||error)});}
 finally{busy=false;}
};
