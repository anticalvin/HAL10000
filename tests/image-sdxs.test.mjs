import test from 'node:test';
import assert from 'node:assert/strict';
import {SDXS,SDXS_ASSETS,sdxsDeviceIssue,sdxsNoise,sdxsEuler,sdxsPixels,sdxsTokens,sdxsTokenizerSpec,createSdxsAssets,runSdxs} from '../image-sdxs.mjs';

const vocab=Object.fromEntries([...Array(49406)].map((_,i)=>['token'+i,i]));
vocab['<|startoftext|>']=49406;vocab['<|endoftext|>']=49407;
const merges='#version: 0.2\n'+'a b\n'.repeat(48894);
const encoder=new TextEncoder();
const prompt='Antique camera far left, blue bottle right, no lettering';
const shape=[[1,77,768],[1,4,64,64],[1,3,512,512]];
const files=['text_encoder.onnx','unet.onnx','vae_decoder.onnx'];
const inputs=[['input_ids'],['sample','timestep','encoder_hidden_states'],['latent']];
const outputs=['last_hidden_state','out_sample','image'];
const seed=42;

test('exact known trainable lineage; no automatic device fallback',()=>{
  assert.equal(SDXS.bytes,882094377);
  assert.equal(Object.values(SDXS_ASSETS).reduce((a,b)=>a+b,0),SDXS.bytes);
  assert.match(SDXS.card,/b23bf8f4f809a0beb6d095bf52b5854e0b66caef/);
  assert.match(SDXS.baseCard,/76f720262bb051da75666b22c902a78c8e16c763/);
  assert.match(SDXS.adapterCard,/2faf8a65496cf66f3927ec48ae0f2ba7dd943e39/);
  assert.match(sdxsDeviceIssue({mobile:true,gpu:{requestAdapter(){}}}),/limited to desktop/);
  assert.match(sdxsDeviceIssue({memory:4,gpu:{requestAdapter(){}}}),/reports 4 GB/);
  assert.match(sdxsDeviceIssue({}),/WebGPU/);
  assert.equal(sdxsDeviceIssue({memory:8,gpu:{requestAdapter(){}}}),'');
});

test('uses the Nano seed stream only, not Nano scheduling or decoder range',()=>{
  const noise=sdxsNoise(seed);
  assert.deepEqual(sdxsNoise(seed),noise);
  assert.notEqual(sdxsNoise(43)[0],noise[0]);
  assert.throws(()=>sdxsNoise(-1),/seed/);
  const eps=Float32Array.from(noise,()=>0.25);
  const scale=14.614646911621094;
  assert.ok(Math.abs(sdxsEuler(noise)[0]-scale*noise[0]/Math.sqrt(scale**2+1))<1e-7);
  assert.ok(Math.abs(sdxsEuler(noise,eps)[0]-scale*(noise[0]-0.25))<1e-6);
  const rgb=new Float32Array(3*512*512);
  rgb[0]=-1;rgb[512*512]=0;rgb[2*512*512]=1;
  assert.deepEqual([...sdxsPixels(rgb).slice(0,4)],[0,128,255,255]);
  rgb[0]=NaN;assert.throws(()=>sdxsPixels(rgb),/non-finite/);
});

test('keeps boundary and EOS padding on both short and overlength CLIP prompts',()=>{
  const short=sdxsTokens(BigInt64Array.of(49406n,12n,49407n));
  assert.deepEqual(short.slice(0,4),BigInt64Array.of(49406n,12n,49407n,49407n));
  const raw=[49406,...Array.from({length:90},(_,i)=>100+i),49407];
  const long=sdxsTokens(raw);
  assert.equal(long.length,77);
  assert.equal(long[0],49406n);
  assert.equal(long[75],174n);
  assert.equal(long[76],49407n);
  assert.throws(()=>sdxsTokens([49406,5]),/boundaries/);
});

test('exact pinned URL, asset byte limits, local cache and cancellation',async()=>{
  const name='tokenizer/merges.txt', size=SDXS_ASSETS[name], calls=[], messages=[];
  const map=new Map();
  const cache={async match(url){return map.get(url)?.clone();},async delete(url){return map.delete(url);},
    async put(url,response){map.set(url,new Response(await response.arrayBuffer(),{headers:response.headers}));}};
  const get=createSdxsAssets({cache,progress:x=>messages.push(x),fetcher:async(url,opts)=>{
    calls.push(url);assert.equal(opts.credentials,'omit');assert.equal(opts.referrerPolicy,'no-referrer');
    return new Response(new Uint8Array(size));
  }});
  assert.equal((await get(name)).byteLength,size);assert.equal((await get(name)).byteLength,size);
  assert.deepEqual(calls,['https://huggingface.co/'+SDXS.repo+'/resolve/'+SDXS.revision+'/'+name]);
  assert.ok(messages.some(x=>x.includes('Reading cached')));
  await assert.rejects(get('../different'),/Unknown/);
  for(const delta of [-1,1]){
    const invalid=createSdxsAssets({fetcher:async()=>new Response(new Uint8Array(size+delta))});
    await assert.rejects(invalid(name),/Incomplete|exceeded/);
  }
  const controller=new AbortController();controller.abort();
  await assert.rejects(get(name,controller.signal),{name:'AbortError'});
});

test('CLIP and one live ORT session per stage; same input/name/shape, no shared backend',async()=>{
  const order=[],statuses=[];let resident=0;
  const specs=sdxsTokenizerSpec(vocab,merges);
  assert.equal(specs[0].model.merges.length,48894);
  assert.equal(specs[1].pad_token,'<|endoftext|>');
  class CLIPTokenizer {
    constructor(json,config){assert.equal(json.model.end_of_word_suffix,'</w>');assert.equal(config.model_max_length,77);}
    async result(text){assert.equal(text,prompt);return {input_ids:{data:BigInt64Array.from([49406,387,49407,...Array(74).fill(49407)],BigInt)}};}
    _call(text,opts){return this.result(text,opts);}
  }
  // Mock Transformers.js Callable constructor, not a production fallback.
  const tokenizer=function(json,config){const t=new CLIPTokenizer(json,config);return t._call.bind(t);};
  class Tensor {
    constructor(type,data,dims){Object.assign(this,{type,data,dims});}
    async getData(){return this.data;}
    dispose(){}
  }
  let at=0,wrong=false;
  const ort={Tensor,InferenceSession:{async create(bytes,opts){
    assert.deepEqual(opts.executionProviders,['webgpu']);
    assert.equal(++resident,1,'only one resident graph');
    const n=(++at-1)%3;assert.equal(bytes[0],n);
    order.push('run '+files[n]);
    return {inputNames:inputs[n],outputNames:[outputs[n]],async run(feeds,names){
      assert.deepEqual(Object.keys(feeds),inputs[n]);assert.deepEqual(names,[outputs[n]]);
      assert.equal(feeds[inputs[n][0]].type,n===0?'int64':'float32');
      if(n===0)assert.deepEqual(feeds.input_ids.data.slice(0,3),BigInt64Array.of(49406n,387n,49407n));
      if(n===1)assert.equal(feeds.timestep.data[0],999);
      const data=new Float32Array(shape[n].reduce((a,b)=>a*b));
      if(n===2)for(let i=512*512*2;i<data.length;i++)data[i]=1;
      return {[outputs[n]]:new Tensor('float32',data,wrong&&n===0?[1,10,768]:shape[n])};
    },async release(){order.push('release '+files[n]);resident--;}}
  }}};
  const asset=async name=>name==='tokenizer/vocab.json'?encoder.encode(JSON.stringify(vocab)):name==='tokenizer/merges.txt'?encoder.encode(merges):Uint8Array.of(files.indexOf(name));
  const res=await runSdxs(prompt,seed,{ort,CLIPTokenizer:tokenizer,asset,progress:s=>statuses.push(s)});
  assert.equal(res.seed,42);assert.equal(res.size,512);assert.equal(res.truncated,false);
  assert.deepEqual([...res.pixels.slice(0,4)],[128,128,255,255]);
  assert.deepEqual(order,files.flatMap(f=>['run '+f,'release '+f]));
  assert.equal(statuses.length,6);assert.equal(resident,0);
  wrong=true;
  await assert.rejects(runSdxs(prompt,seed,{ort,CLIPTokenizer:tokenizer,asset}),/Unexpected SDXS output type or shape/);
  assert.equal(resident,0);
});
