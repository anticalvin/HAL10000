'use strict';
// This proves the real HAL interactions using a fake model/runtime, never weights.
// CHROME=/... PLAYWRIGHT_MODULE=/... IMAGE_PROOF_DIR=/... node tests/image-sdxs.browser.cjs
const assert=require('node:assert/strict');
const fs=require('node:fs/promises');
const path=require('node:path');
const http=require('node:http');
const {chromium}=require(process.env.PLAYWRIGHT_MODULE||'playwright');
const root=path.join(__dirname,'..');
const proof=process.env.IMAGE_PROOF_DIR||path.resolve('image-sdxs-proof');
const mime={'.html':'text/html; charset=utf-8','.json':'application/json','.js':'text/javascript','.mjs':'text/javascript','.css':'text/css'};
const expectedPrompt='Antique camera far left, blue bottle right, no lettering';
const prompt='Generate an image of '+expectedPrompt+' seed 42';
const nums={};
const vocab=Object.fromEntries([...Array(49406)].map((_,i)=>['token'+i,i]));
vocab['<|startoftext|>']=49406;vocab['<|endoftext|>']=49407;
const fixtures={
  'tokenizer/vocab.json':Buffer.from(JSON.stringify(vocab)),
  'tokenizer/merges.txt':Buffer.from('#version: 0.2\n'+'a b\n'.repeat(48894)),
  'text_encoder.onnx':Buffer.from([0]),'unet.onnx':Buffer.from([1]),'vae_decoder.onnx':Buffer.from([2])
};
const ort=`
  export const env={wasm:{},webgpu:{}};
  export class Tensor {
    constructor(type,data,dims){Object.assign(this,{type,data,dims});}
    async getData(){return this.data;} dispose(){}
  }
  let resident=0;
  export const InferenceSession={async create(bytes,opts){
    if(++resident!==1||opts.executionProviders.join()!=='webgpu'||!env.webgpu.adapter.features.has('shader-f16'))throw Error('fixture provider or residency mismatch');
    const index=bytes[0],inputNames=[['input_ids'],['sample','timestep','encoder_hidden_states'],['latent']][index];
    const outputNames=[['last_hidden_state'],['out_sample'],['image']][index];
    const dims=[[1,77,768],[1,4,64,64],[1,3,512,512]][index];
    return {inputNames,outputNames,async run(feeds){
      if(Object.keys(feeds).join()!==inputNames.join() || (index===0&&feeds.input_ids.type!=='int64') || (index===1&&feeds.timestep.data[0]!==999))throw Error('fixture feed mismatch');
      const out=new Float32Array(dims.reduce((a,b)=>a*b,1));
      if(index===2) {
        const halfway=feeds.latent.data[0] > 0 ? 262144 : 0;
        for(let i=0;i<262144;i++){out[i]=i<halfway ? .6 : -.6;out[i+262144]=-.38;out[i+524288]=.7;}
      }
      return {[outputNames[0]]:new Tensor('float32',out,dims)};
    },async release(){resident--}};
  }};
`;
const clip=`
  export const CLIPTokenizer=function(){
    return async (prompt)=>{
      if(prompt!==${JSON.stringify(expectedPrompt)})throw Error('Prompt changed before the fixture tokenizer.');
      return {input_ids:{data:BigInt64Array.of(49406n,284n,49407n,...Array(74).fill(49407n))}};
    };
  };
`;

(async()=>{
  await fs.mkdir(proof,{recursive:true});
  const appModule=await fs.readFile(path.join(root,'image-sdxs.mjs'),'utf8');
  let current={shader:false,hold:false}, base;
  const requestLog=[],outside=[];
  const server=http.createServer(async(req,res)=>{
    try{
      const u=new URL(req.url,'http://local');
      res.setHeader('Cache-Control','no-store');
      if(u.pathname.includes('/__sdxs-asset__/')){
        const name=u.pathname.split('/__sdxs-asset__/')[1];
        if(!(name in fixtures))throw Error('fixture asset missing');
        requestLog.push(name);
        res.setHeader('content-type','application/octet-stream');
        if(current.hold&&name==='tokenizer/vocab.json'){
          // Only the first model asset is stalled; the user cancels while it is pending.
          const timer=setTimeout(()=>{if(!res.destroyed)res.end(fixtures[name]);},10000);
          req.on('close',()=>clearTimeout(timer));return;
        }
        res.end(fixtures[name]);return;
      }
      res.setHeader('content-type',mime[path.extname(u.pathname)]||'text/html; charset=utf-8');
      if(u.pathname==='/__fixture-ort/ort.webgpu.min.mjs'){res.end(ort);return;}
      if(u.pathname==='/__fixture-clip.mjs'){res.end(clip);return;}
      if(u.pathname==='/image-sdxs.mjs'){
        let mod=appModule.replace("const BASE = 'https://huggingface.co/'+REPO+'/resolve/'+REVISION+'/';","const BASE = "+JSON.stringify(base+'/__sdxs-asset__/')+";")
          .replace("https://cdn.jsdelivr.net/npm/onnxruntime-web@1.29.0/dist/",base+'/__fixture-ort/')
          .replace("https://cdn.jsdelivr.net/npm/@huggingface/transformers@3.5.2",base+'/__fixture-clip.mjs');
        for(const [part,bytes] of Object.entries(fixtures)){
          mod=mod.replace(new RegExp("'"+part+"'\\s*:\\s*\\d+"),"'"+part+"': "+bytes.length);
        }
        // Production engine and protocol, test-only fake adapter in dedicated worker.
        if(req.headers['sec-fetch-dest']==='worker'){
          mod='Object.defineProperty(navigator,"gpu",{configurable:true,value:{requestAdapter:async()=>{await new Promise(r=>setTimeout(r,'+(current.delay||0)+'));return {features:new Set('+JSON.stringify(current.shader?['shader-f16']:[])+')};}}});\n'+mod;
        }
        res.end(mod);return;
      }
      const filename=path.resolve(root,'.'+(u.pathname==='/'?'/index.html':u.pathname));
      if(!filename.startsWith(root+path.sep))throw Error('outside local test web root');
      res.end(await fs.readFile(filename));
    }catch{res.statusCode=404;res.end('missing');}
  });
  await new Promise(ok=>server.listen(0,'127.0.0.1',ok));
  base='http://127.0.0.1:'+server.address().port;
  const browser=await chromium.launch({executablePath:process.env.CHROME,args:['--no-sandbox']});
  async function context(options={}){
    const ctx=await browser.newContext({viewport:{width:1130,height:800},acceptDownloads:true,serviceWorkers:'block',...options});
    await ctx.route(/^https?:\/\//,route=>{
      const url=route.request().url();
      if(url.startsWith(base+'/'))return route.continue();
      outside.push(url);return route.abort();
    });
    await ctx.addInitScript(()=>{
      Object.defineProperty(navigator,'deviceMemory',{configurable:true,value:8});
      Object.defineProperty(navigator,'gpu',{configurable:true,value:{requestAdapter:async()=>({features:new Set()})}});
      const NativeWorker=Worker;
      window.Worker=function(url,options){
        if(String(url).startsWith('blob:'))return {
          postMessage(data){if(data.load)queueMicrotask(()=>this.onmessage?.({data:{ready:true,checkpoint:data.model==='hal-fusing'?'HuggingFaceTB/SmolLM2-135M-Instruct':data.model}}));},
          terminate(){}
        };
        return new NativeWorker(url,options);
      };
    });
    const page=await ctx.newPage();
    await page.goto(base,{waitUntil:'domcontentloaded'});
    return {ctx,page};
  }
  const status=page=>page.locator('#chat .sdxs-status').last();
  async function picker(page) {
    await page.locator('#menu').click();
    await page.locator('#imagesFolder').click();
    await page.getByRole('button',{name:'Image models',exact:true}).click();
    await page.locator('#imageModel').waitFor();
  }
  async function choose(page) {
    await picker(page);
    await page.locator('#imageModel').selectOption('sdxs');
    await page.keyboard.press('Escape');
  }
  async function send(page) {
    await page.locator('#q').fill(prompt);
    await page.locator('#send').click();
  }
  try{
    const {ctx,page}=await context();
    await picker(page);
    assert.equal(await page.locator('#imageModel').inputValue(),'nano');
    await page.keyboard.press('Escape');
    await send(page);
    await page.locator('#chat').getByText('The required GPU feature is unavailable.',{exact:false}).last().waitFor();
    assert.deepEqual(requestLog,[]);
    assert.equal(await page.locator('.sdxs-offer').count(),0);
    await choose(page);
    await send(page);
    await page.getByRole('button',{name:/Run SDXS · 882 MB model pack/}).last().waitFor();
    assert.deepEqual(requestLog,[],'an SDXS prompt and consent card do not start a model download');
    await page.getByRole('button',{name:/Run SDXS · 882 MB model pack/}).last().click();
    await status(page).getByText(/shader-f16.*unavailable/).waitFor();
    assert.deepEqual(requestLog,[],'unsupported worker stops before any asset request');
    assert.equal(await page.locator('#chat img.generated').count(),0);
    await ctx.close();
    nums.defaultUnchanged=true;nums.unsupportedNoDownloads=true;

    current={shader:true,hold:true,delay:2000};
    const capable=await context();
    const p=capable.page;
    await picker(p);
    await p.locator('#load').click();
    await p.locator('#status').getByText(/online/).waitFor();
    await p.locator('#imageModel').selectOption('sdxs');
    await p.keyboard.press('Escape');
    async function identity(expected){
      await p.locator('#q').fill('What model are you?');
      await p.locator('#send').click();
      const message=p.locator('#chat .message.assistant').last();
      await message.getByText(expected,{exact:false}).waitFor();
      assert.match(await message.textContent(),/HAL10000 is the app, not the model weights/);
    }
    await identity('Loaded checkpoint: HuggingFaceTB/SmolLM2-135M-Instruct');
    await send(p);
    const run=p.getByRole('button',{name:/Run SDXS · 882 MB model pack/}).last();
    await run.waitFor();await run.click();
    await status(p).getByText('Checking WebGPU…').waitFor();
    await p.locator('#menu').click();
    await p.locator('#newchat').click();
    assert.deepEqual(requestLog,[],'the previous language worker is still resident during this probe');
    assert.ok(await p.getByRole('button',{name:'Cancel SDXS',exact:true}).last().isVisible(),'opening a new chat cannot detach the active job or its cancellation');
    nums.ownedDuringProbe=true;
    await status(p).getByText(/Downloading tokenizer\/vocab/).waitFor();
    await p.getByRole('button',{name:'Cancel SDXS',exact:true}).last().click();
    await status(p).getByText(/Cancelled. Your prompt and seed are kept/).waitFor();
    assert.equal(await p.locator('#q').inputValue(),prompt);
    assert.ok(await p.locator('#send').isEnabled());
    assert.deepEqual(requestLog,['tokenizer/vocab.json']);
    assert.equal(await p.locator('#chat img.generated').count(),0);
    nums.cancelledBeforeOtherAssets=true;
    current.hold=false;
    await run.click();
    const save=p.getByRole('link',{name:'Save SDXS PNG',exact:true}).last();
    await save.waitFor({timeout:15000}).catch(async error=>{console.error('Fixture status:',await status(p).textContent(),'assets:',requestLog,'external:',outside);await p.screenshot({path:path.join(proof,'00-fixture-error.png')});throw error;});
    const [download]=await Promise.all([p.waitForEvent('download'),save.click()]);
    assert.equal(download.suggestedFilename(),'HAL-SDXS-42.png');
    const png=await fs.readFile(await download.path());
    assert.deepEqual([png.readUInt32BE(16),png.readUInt32BE(20)],[512,512]);
    assert.equal(await p.locator('#chat .image-provenance').last().textContent(),'SDXS DreamShaper · experimental · native 512 × 512 · seed 42');
    await p.screenshot({path:path.join(proof,'01-SDXS-fixture-browser.png')});
    await fs.writeFile(path.join(proof,'02-SDXS-contract-fixture-not-generated-art.png'),png);
    assert.deepEqual(requestLog,['tokenizer/vocab.json',...Object.keys(fixtures)]);
    await identity('No language model is loaded.');
    nums.identityDidNotReportSdxsAsLanguageWeights=true;
    await p.reload({waitUntil:'domcontentloaded'});
    await p.getByRole('link',{name:'Save SDXS PNG',exact:true}).last().waitFor();
    assert.equal(await p.locator('#chat .image-provenance').last().textContent(),'SDXS DreamShaper · experimental · native 512 × 512 · seed 42');
    await picker(p);
    await p.getByRole('button',{name:'Remove cached SDXS model',exact:true}).click();
    await p.locator('#sdxsCacheStatus').getByText('SDXS model cache removed. Saved images were kept.').waitFor();
    nums.cacheRemovalPreservedImage=await p.getByRole('link',{name:'Save SDXS PNG',exact:true}).last().count()===1;
    assert.equal(nums.cacheRemovalPreservedImage,true);
    await capable.ctx.close();
    nums.fixturePng={width:512,height:512,bytes:png.length,notNeuralArt:true};

    const mobile=await context({viewport:{width:390,height:844},isMobile:true,hasTouch:true,userAgent:'Mozilla/5.0 (iPhone; CPU iPhone OS 18_0 like Mac OS X) AppleWebKit/605.1.15'});
    await choose(mobile.page);
    await send(mobile.page);
    await status(mobile.page).getByText(/limited to desktop/).waitFor();
    assert.ok(await mobile.page.getByRole('button',{name:/Run SDXS · 882 MB model pack/}).last().isDisabled());
    const fallback=mobile.page.getByRole('button',{name:'Make a local abstract study',exact:true}).last();
    assert.ok(await fallback.isVisible());
    await mobile.page.screenshot({path:path.join(proof,'03-SDXS-phone-desktop-limit.png')});
    await mobile.ctx.close();
    assert.ok(!outside.some(url=>url.includes('sdxs')||url.includes('nanoid')||url.includes('huggingface.co')&&url.includes('/resolve/')));
    nums.mobileGate=true;nums.fixtureRequests=requestLog;
    await fs.writeFile(path.join(proof,'browser-status.json'),JSON.stringify(nums,null,2)+'\n');
    console.log(JSON.stringify(nums,null,2));
  }finally{
    await browser.close();
    await new Promise(ok=>{server.close(ok);server.closeAllConnections();});
  }
})().catch(err=>{console.error(err);process.exitCode=1});
