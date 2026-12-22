/** Experimental local SDXS DreamShaper. The pinned graphs are not NanoDiffuser. */
const REPO = 'skillsafeai/sdxs-512-dreamshaper-onnx-webgpu';
const REVISION = 'b23bf8f4f809a0beb6d095bf52b5854e0b66caef';
const SOURCE = '76f720262bb051da75666b22c902a78c8e16c763';
const ASSETS = Object.freeze({
  'tokenizer/vocab.json': 1059962, 'tokenizer/merges.txt': 524619,
  'text_encoder.onnx': 246275486, 'unet.onnx': 631766742, 'vae_decoder.onnx': 2467568
});
const TOTAL_BYTES = Object.values(ASSETS).reduce((a,b)=>a+b,0);
export const SDXS = Object.freeze({
  label:'SDXS DreamShaper', repo:REPO, revision:REVISION,
  sourceRevision:SOURCE, bytes:TOTAL_BYTES, size:'882 MB',
  card:'https://huggingface.co/'+REPO+'/blob/'+REVISION+'/README.md',
  baseCard:'https://huggingface.co/IDKiro/sdxs-512-dreamshaper/blob/'+SOURCE+'/README.md',
  adapterCard:'https://huggingface.co/IDKiro/SDXS-512-DreamShaper-Anime/blob/2faf8a65496cf66f3927ec48ae0f2ba7dd943e39/README.md',
  license:'https://github.com/Stability-AI/generative-models/blob/main/model_licenses/LICENSE-SDXL1.0',
  cache:'hal-sdxs-'+REVISION, resolution:512
});
export const SDXS_ASSETS = ASSETS;
const BASE = 'https://huggingface.co/'+REPO+'/resolve/'+REVISION+'/';
const ORT = 'https://cdn.jsdelivr.net/npm/onnxruntime-web@1.29.0/dist/';
const CLIP = 'https://cdn.jsdelivr.net/npm/@huggingface/transformers@3.5.2';
const SIGMA = 14.614646911621094; // author's EulerDiscreteScheduler, trailing t=999
const LATENT = [1,4,64,64], CONTEXT = [1,77,768], RGB = [1,3,512,512];
const LATENT_COUNT = 16384, RGB_COUNT = 512*512;
const EOS = 49407, BOS = 49406;
const mb = n=>(n/1e6).toFixed(1)+' MB';

export function sdxsDeviceIssue({mobile=false, memory, gpu}={}) {
  if(mobile) return 'SDXS is limited to desktop for now. Use NanoDiffuser or make a local abstract study.';
  if(Number.isFinite(memory)&&memory<8) return 'SDXS needs a desktop with at least 8 GB of device memory. This browser reports '+memory+' GB.';
  if(!gpu?.requestAdapter) return 'This browser does not expose WebGPU.';
  return '';
}

/** Same deterministic noise stream as current HAL NanoDiffuser; scheduler is different. */
export function sdxsNoise(seed) {
  if(!Number.isInteger(seed)||seed<0||seed>0xffffffff)throw Error('Invalid SDXS seed.');
  let state=seed;
  const random=()=>{state=(Math.imul(state,1664525)+1013904223)>>>0;return (state+0.5)/4294967296;};
  return Float32Array.from({length:LATENT_COUNT},()=>Math.sqrt(-2*Math.log(random()))*Math.cos(2*Math.PI*random()));
}
export function sdxsEuler(noise, eps=null) {
  if(noise.length!==LATENT_COUNT || (eps&&eps.length!==LATENT_COUNT))throw Error('Invalid SDXS latent length.');
  return eps
    ? Float32Array.from(noise,(v,i)=>SIGMA*v-SIGMA*eps[i])
    : Float32Array.from(noise,v=>SIGMA*v/Math.sqrt(SIGMA**2+1));
}
export function sdxsPixels(chw) {
  if(!(chw instanceof Float32Array)||chw.length!==3*RGB_COUNT)throw Error('Invalid SDXS decoder output.');
  const rgba=new Uint8ClampedArray(4*RGB_COUNT);
  for(let i=0;i<RGB_COUNT;i++){
    for(let channel=0;channel<3;channel++){
      const x=chw[channel*RGB_COUNT+i];
      if(!Number.isFinite(x))throw Error('SDXS decoder returned non-finite pixels.');
      rgba[i*4+channel]=Math.round(Math.max(0,Math.min(1,x/2+0.5))*255);
    }
    rgba[i*4+3]=255;
  }
  return rgba;
}

/** CLIP byte-level BPE built from the export's exact vocabulary and merges. */
export function sdxsTokenizerSpec(vocab, mergeText) {
  if(vocab?.['<|startoftext|>']!==BOS || vocab?.['<|endoftext|>']!==EOS || Object.keys(vocab).length!==49408)throw Error('Unexpected SDXS tokenizer vocabulary.');
  const merges=mergeText.trimEnd().split(/\r?\n/).slice(1);
  if(merges.length!==48894)throw Error('Unexpected SDXS tokenizer merges.');
  const bos='<|startoftext|>',eos='<|endoftext|>';
  const special=(id,content,normalized)=>({id,content,single_word:false,lstrip:false,rstrip:false,normalized,special:true});
  return [
    {version:'1.0',truncation:null,padding:null,added_tokens:[special(BOS,bos,true),special(EOS,eos,false)],
      normalizer:{type:'Sequence',normalizers:[{type:'NFC'},{type:'Replace',pattern:{Regex:'\\s+'},content:' '},{type:'Lowercase'}]},
      pre_tokenizer:{type:'Sequence',pretokenizers:[
        {type:'Split',pattern:{Regex:"<\\|startoftext\\|>|<\\|endoftext\\|>|'s|'t|'re|'ve|'m|'ll|'d|[\\p{L}]+|[\\p{N}]|[^\\s\\p{L}\\p{N}]+"},behavior:'Removed',invert:true},
        {type:'ByteLevel',add_prefix_space:false,trim_offsets:true,use_regex:true}
      ]},
      post_processor:{type:'RobertaProcessing',sep:[eos,EOS],cls:[bos,BOS],trim_offsets:false,add_prefix_space:false},
      decoder:{type:'ByteLevel',add_prefix_space:true,trim_offsets:true,use_regex:true},
      model:{type:'BPE',dropout:null,unk_token:eos,continuing_subword_prefix:'',end_of_word_suffix:'</w>',fuse_unk:false,byte_fallback:false,vocab,merges}},
    {add_prefix_space:false,bos_token:bos,eos_token:eos,pad_token:eos,unk_token:eos,model_max_length:77,tokenizer_class:'CLIPTokenizer'}
  ];
}

/** Exact, bounded transfers. If possible stream once to the browser's cache first. */
export function createSdxsAssets({cache=null,fetcher=fetch,progress=()=>{}}={}) {
  let downloaded=0;
  async function checkedStream(response,expected,signal,onBytes=()=>{}) {
    if(!response.body)throw Error('Image-model response had no readable body.');
    const reader=response.body.getReader();
    let total=0;
    return new ReadableStream({
      async pull(controller) {
        try {
          signal?.throwIfAborted();
          const {done,value}=await reader.read();
          if(done){
            if(total!==expected)throw Error('Incomplete model asset: '+total+' of '+expected+' bytes.');
            controller.close();
          }else{
            total+=value.byteLength;
            if(total>expected)throw Error('Model asset exceeded its pinned size.');
            onBytes(total); controller.enqueue(value);
          }
        }catch(error){try{await reader.cancel()}catch{}controller.error(error);}
      },
      async cancel(reason){try{await reader.cancel(reason)}catch{}}
    });
  }
  async function read(stream,size) {
    const data=new Uint8Array(size);let at=0;
    for await(const chunk of stream){data.set(chunk,at);at+=chunk.byteLength;}
    return data;
  }
  return async function get(name,signal) {
    if(!Object.hasOwn(ASSETS,name))throw Error('Unknown SDXS asset.');
    signal?.throwIfAborted();
    const size=ASSETS[name],url=BASE+name;
    let existing=await cache?.match(url);
    if(existing?.headers.get('X-HAL-Exact-Bytes')!==String(size) && existing){
      await cache.delete(url);existing=null;
    }
    if(existing){
      progress('Reading cached '+name);
      try{return await read(await checkedStream(existing,size,signal),size);}
      catch(error){if(!signal?.aborted)await cache.delete(url);throw error;}
    }
    progress('Downloading '+name+' · '+mb(downloaded)+' downloaded');
    const res=await fetcher(url,{credentials:'omit',referrerPolicy:'no-referrer',signal});
    if(!res.ok)throw Error(name+' could not download (HTTP '+res.status+').');
    let last=0;
    const stream=await checkedStream(res,size,signal,count=>{
      if(count===size||count-last>=2_000_000){last=count;progress('Downloading '+name+' · '+mb(downloaded+count)+' downloaded');}
    });
    if(!cache){const data=await read(stream,size);downloaded+=size;return data;}
    try{await cache.put(url,new Response(stream,{headers:{'Content-Type':'application/octet-stream','X-HAL-Exact-Bytes':String(size)}}));}
    catch(error){
      if(signal?.aborted)throw signal.reason;
      throw Error('Could not cache '+name+': '+error.message);
    }
    downloaded+=size;
    const saved=await cache.match(url);
    if(!saved)throw Error('Cached '+name+' could not be reopened.');
    return await read(await checkedStream(saved,size,signal),size);
  };
}

/** Preserve EOS even when Transformers.js would truncate it after postprocessing. */
export function sdxsTokens(all) {
  if(all?.length<2||Number(all?.[0])!==BOS||Number(all?.[all.length-1])!==EOS)throw Error('Invalid SDXS tokenizer boundaries.');
  const ids=new BigInt64Array(77).fill(BigInt(EOS));
  for(let i=0;i<Math.min(all.length-1,76);i++){
    const id=Number(all[i]);
    if(!Number.isInteger(id)||id<0||id>EOS)throw Error('Invalid SDXS token id.');
    ids[i]=BigInt(id);
  }
  return ids;
}

function sameShape(a,b){return a?.length===b.length&&b.every((x,i)=>Number(a[i])===x);}
function assertNames(got,want){
  if(got?.length!==want.length||!want.every(x=>got.includes(x)))throw Error('Published SDXS graph names do not match the pinned recipe.');
}

/** One session resident at a time, no CFG, image enhancement or silent fallback. */
export async function runSdxs(prompt,seed,{ort,CLIPTokenizer,asset,signal,progress=()=>{}}) {
  if(typeof prompt!=='string'||!prompt.trim()||prompt.length>1500)throw Error('Describe an image using at most 1500 characters.');
  const noise=sdxsNoise(seed);
  const decoder=new TextDecoder('utf-8',{fatal:true});
  const vocab=JSON.parse(decoder.decode(await asset('tokenizer/vocab.json',signal)));
  const merges=decoder.decode(await asset('tokenizer/merges.txt',signal));
  const tok=new CLIPTokenizer(...sdxsTokenizerSpec(vocab,merges));
  const all=(await tok(prompt,{padding:false,truncation:false})).input_ids.data;
  const ids=sdxsTokens(all);
  const tensor=(data,dims)=>new ort.Tensor('float32',data,dims);
  async function graph(file,names,inputs,output,shape) {
    let bytes=await asset(file,signal),session,feed,out;
    try{
      signal?.throwIfAborted();
      progress('Preparing '+file);
      session=await ort.InferenceSession.create(bytes,{executionProviders:['webgpu'],graphOptimizationLevel:'all'});
      bytes=null;
      signal?.throwIfAborted();
      assertNames(session.inputNames,names);assertNames(session.outputNames,[output]);
      progress('Running '+file);
      feed=inputs();
      out=await session.run(feed,[output]);
      signal?.throwIfAborted();
      const t=out[output];
      if(t?.type!=='float32'||!sameShape(t.dims,shape))throw Error('Unexpected SDXS output type or shape from '+file+'.');
      const data=await t.getData();
      if(!(data instanceof Float32Array)||data.length!==shape.reduce((a,b)=>a*b,1)||!data.every(Number.isFinite))throw Error('Invalid SDXS data from '+file+'.');
      return data.slice();
    }finally{
      for(const t of [...Object.values(out||{}),...Object.values(feed||{})])try{t.dispose();}catch{}
      if(session)await session.release();
    }
  }
  const text=await graph('text_encoder.onnx',['input_ids'],()=>({input_ids:new ort.Tensor('int64',ids,[1,77])}),'last_hidden_state',CONTEXT);
  const pred=await graph('unet.onnx',['sample','timestep','encoder_hidden_states'],()=>({
    sample:tensor(sdxsEuler(noise),LATENT),timestep:tensor(Float32Array.of(999),[1]),encoder_hidden_states:tensor(text,CONTEXT)
  }),'out_sample',LATENT);
  const rgb=await graph('vae_decoder.onnx',['latent'],()=>({latent:tensor(sdxsEuler(noise,pred),LATENT)}),'image',RGB);
  return {pixels:sdxsPixels(rgb),size:512,seed,truncated:all.length>77};
}

const workerScope=typeof DedicatedWorkerGlobalScope!=='undefined'&&globalThis instanceof DedicatedWorkerGlobalScope;
if(workerScope){
  let adapter, controller, active=false;
  self.onmessage=async({data})=>{
    try{
      if(data?.type==='probe'){
        const issue=sdxsDeviceIssue({mobile:data.mobile,memory:navigator.deviceMemory,gpu:navigator.gpu});
        if(issue)throw Error(issue);
        adapter=await navigator.gpu.requestAdapter({powerPreference:'high-performance'});
        if(!adapter?.features.has('shader-f16'))throw Error('SDXS needs WebGPU with shader-f16; it is unavailable on this device.');
        self.postMessage({type:'ready'});return;
      }
      if(data?.type==='abort'){controller?.abort();return;}
      if(data?.type!=='generate'||!adapter||active)return;
      active=true;
      controller=new AbortController();
      const signal=controller.signal;
      const progress=text=>self.postMessage({type:'progress',text});
      progress('Loading browser inference runtime…');
      const [ort,{CLIPTokenizer}]=await Promise.all([import(ORT+'ort.webgpu.min.mjs'),import(CLIP)]);
      ort.env.wasm.numThreads=1;ort.env.wasm.wasmPaths=ORT;ort.env.wasm.proxy=false;
      ort.env.webgpu.adapter=adapter;
      const cache=await caches.open(SDXS.cache).catch(()=>null);
      signal.throwIfAborted();
      const result=await runSdxs(data.prompt,data.seed,{ort,CLIPTokenizer,asset:createSdxsAssets({cache,progress}),signal,progress});
      self.postMessage({type:'image',...result},[result.pixels.buffer]);
    }catch(error){self.postMessage({type:'error',message:String(error.message||error).slice(0,450)});}
  };
}
