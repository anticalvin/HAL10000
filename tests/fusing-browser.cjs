/* PLAYWRIGHT_MODULE=... CHROME=... node tests/fusing-browser.cjs
   Drives HAL’s real composer and Blob worker. Only the Transformers.js
   pipeline is mocked; no downloads, accounts or model-quality claims. */
'use strict';
const assert=require('node:assert/strict'),fs=require('node:fs'),path=require('node:path'),http=require('node:http');
const {chromium,devices}=require(process.env.PLAYWRIGHT_MODULE||'playwright');
const root=path.resolve(__dirname,'..'),html=process.env.HAL_TEST_HTML||path.join(root,'index.html');
const real=process.env.HAL_REAL==='1';
const mock=`export const env={backends:{onnx:{wasm:{}}}};
export const pipeline=async(modelType,id)=>async(messages)=>{
  const q=String(messages.at(-1)?.content||''),s=String(messages[0]?.content||''),repair=s.includes('Format or evidence check:');
  if(q.includes('JSON')&&q.includes('sample label'))return [{generated_text:repair?'{"label":"Oak"}':'{"label":'}];
  if(q.includes('JSON')&&q.includes('never succeeds'))return [{generated_text:'{"bad":'}];
  if(q.includes('18 * 19'))return [{generated_text:repair?'342':'341'}];
  if(s.startsWith('Give a short candidate'))return [{generated_text:'Clear one working surface.'}];
  if(id.includes('360M'))return [{generated_text:'Clear one working surface and put its tools away.'}];
  return [{generated_text:'Group related notes by project and save a copy.'}];
};`;
const server=http.createServer((q,r)=>{
  r.setHeader('Cache-Control','no-store');
  if(q.url==='/'){r.setHeader('Content-Type','text/html; charset=utf-8');return fs.createReadStream(html).pipe(r);}
  if(q.url==='/__mock-transformers.js'){r.setHeader('Content-Type','text/javascript');return r.end(mock);}
  r.writeHead(404);r.end();
});
(async()=>{
  await new Promise(ok=>server.listen(0,'127.0.0.1',ok));
  const url='http://127.0.0.1:'+server.address().port;
  const proxy=real&&process.env.HTTPS_PROXY;
  const browser=await chromium.launch({executablePath:process.env.CHROME||undefined,args:['--no-sandbox','--disable-dev-shm-usage',...(proxy?['--proxy-server='+proxy,'--proxy-bypass-list=localhost;127.0.0.1']:[])]});
  const boot=async (mobile,choice='hal-fusing')=>{
    const c=await browser.newContext(mobile?devices['iPhone 13']:{viewport:{width:1200,height:850}});
    await c.addInitScript(({mockPath,choice,real})=>{
      if(window!==window.top)return;
      localStorage.setItem('hal-llm-choice',choice);
      const result=window.warmMetrics={boots:0,terminations:0,passes:0,loads:[],maxTokens:[],inferenceMs:[]},Native=Worker,nativeObjectURL=URL.createObjectURL;
      const blobText=new WeakMap(),NativeBlob=Blob;
      class InstrumentedBlob extends NativeBlob {
        constructor(parts=[],opts){super(parts,opts);if(opts?.type==='text/javascript'&&typeof parts[0]==='string'&&parts[0].includes('HuggingFaceTB/SmolLM2'))blobText.set(this,parts[0]);}
      }
      window.Blob=InstrumentedBlob;
      URL.createObjectURL=function(blob){
        const source=blobText.get(blob);
        if(source&&!real){const changed=source.replace(/https:\/\/cdn\.jsdelivr\.net\/npm\/@huggingface\/transformers@[^'"]+/,mockPath);return nativeObjectURL.call(URL,new NativeBlob([changed],{type:'text/javascript'}));}
        return nativeObjectURL.call(URL,blob);
      };
      window.Worker=class extends Native {
        constructor(file,opts){super(file,opts);result.boots++;this.addEventListener('message',({data})=>{if(data?.inferenceMs!==undefined){result.passes++;result.maxTokens.push(data.tokenBudget);result.inferenceMs.push(data.inferenceMs);}});}
        postMessage(d,...args){if(d?.load)result.loads.push(d.model);return super.postMessage(d,...args);}
        terminate(){result.terminations++;return super.terminate();}
      };
    },{mockPath:url+'/__mock-transformers.js',choice,real});
    await c.route('**/*',route=>{const u=new URL(route.request().url());const allowPublic=real&&u.protocol==='https:'&&/^(?:cdn\.jsdelivr\.net|(?:[\w-]+\.)*huggingface\.co|(?:[\w-]+\.)*hf\.co|(?:[\w-]+\.)*xethub\.hf\.co)$/.test(u.hostname);return allowPublic||u.origin===url||u.protocol==='blob:'||u.protocol==='data:'?route.continue():route.abort();});
    const p=await c.newPage();p.setDefaultTimeout(15000);
    p.on('pageerror',e=>console.warn('Browser script:',e.message));
    await p.goto(url,{waitUntil:'domcontentloaded'});
    return {c,p};
  };
  const read=p=>p.evaluate(()=>JSON.parse(JSON.stringify(warmMetrics)));
  const send=async (p,q)=>{
    const before=await p.locator('#chat .assistant').count();
    await p.locator('#q').fill(q);await p.locator('#send').click();
    await p.waitForFunction(n=>document.querySelectorAll('#chat .assistant').length>n&&!document.querySelector('#send').disabled,before,{timeout:real?74000:15000});
    return p.locator('#chat .assistant').last().textContent();
  };
  try {
    if(real){
      const {c,p}=await boot(false);
      try{
        for(const q of ['Give one tip for organizing sketch notes.','Give one tip for keeping a backup.']){
          const then=Date.now(),answer=await send(p,q);
          console.log('actual public 135M local inference: '+JSON.stringify({turnMs:Date.now()-then,status:await p.locator('#status').textContent(),answer,metrics:await read(p)}));
        }
        const r=await read(p);assert.equal(r.boots,1);assert.equal(r.terminations,0);assert.equal(r.passes,2);
      }finally{await c.close();}
      return;
    }
    for(const [profile,mobile,choice] of [['desktop',false,'hal-fusing'],['mobile',true,'hal-fusing'],['core-default',false,'HuggingFaceTB/SmolLM2-135M-Instruct']]){
      if(process.env.HAL_BASELINE&&profile!=='desktop')continue;
      const {c,p}=await boot(mobile,choice);
      try{
        for(const q of ['Give me one practical tip for organizing sketch references.','Give a one-sentence reminder about saving work.']){
          assert.match(await send(p,q),/Group related notes/);
        }
        const warm=await read(p);console.log(profile+' two ordinary turns: '+JSON.stringify(warm));
        if(process.env.HAL_BASELINE){assert.equal(warm.boots,2);assert.equal(warm.terminations,2);continue;}
        assert.equal(warm.boots,1);assert.equal(warm.terminations,0);assert.equal(warm.passes,2);
        assert.equal((await send(p,'Return only a JSON object with a sample label.')).trim(),'{"label":"Oak"}');
        assert.equal((await read(p)).passes,4,'malformed JSON triggered exactly one local repair');
        assert.match(await send(p,'Return only a JSON object for the case that never succeeds.'),/did not produce the requested JSON/);
        assert.equal((await read(p)).passes,6,'failed repair stopped');
        assert.equal((await send(p,'Reply with one number: 18 * 19')).trim(),'342');
        const complete=await read(p);assert.equal(complete.passes,8);assert.equal(complete.boots,1);
        assert.deepEqual(complete.maxTokens.slice(-6),[256,mobile?96:128,256,mobile?96:128,256,mobile?96:128]);
        console.log(profile+' bounded format/numeric checks: '+JSON.stringify(complete));
        if(profile==='desktop'){
          await p.locator('#effortToggle').click();await p.locator('#effort').focus();await p.keyboard.press('ArrowRight');
          assert.equal((await p.locator('#effort').inputValue()),'1');
          assert.match(await send(p,'Give one practical step for clearing a cluttered workbench.'),/Clear one working surface and put its tools away/);
          const deep=await read(p);assert.equal(deep.boots,2);assert.equal(deep.passes,10);
          assert.match(deep.loads[1],/360M/);assert.equal(deep.terminations,2);
          console.log('manual desktop Medium kept the explicit 135M → 360M path: '+JSON.stringify(deep));
        }
      }finally{await c.close();}
    }
  }finally{await browser.close();server.close();}
})().catch(e=>{console.error(e);server.close();process.exitCode=1;});
