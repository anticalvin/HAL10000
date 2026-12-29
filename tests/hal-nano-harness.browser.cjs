'use strict';
// Browser fixture only; real model checks are documented separately.
const assert=require('node:assert/strict'),http=require('node:http'),fs=require('node:fs/promises'),path=require('node:path');
const {chromium}=require(process.env.PLAYWRIGHT_MODULE||'playwright');
const root=path.resolve(__dirname,'..');
(async()=>{
 const srv=http.createServer(async(req,res)=>{try{const u=new URL(req.url,'http://fixture');const p=path.resolve(root,'.'+(u.pathname==='/'?'/index.html':u.pathname));if(!p.startsWith(root+path.sep))throw Error();res.writeHead(200,{'content-type':p.endsWith('.html')?'text/html':p.endsWith('.js')||p.endsWith('.mjs')?'text/javascript':'application/json'});res.end(await fs.readFile(p));}catch{res.writeHead(404);res.end();}});
 await new Promise(ok=>srv.listen(0,'127.0.0.1',ok));const base='http://127.0.0.1:'+srv.address().port;
 const browser=await chromium.launch({executablePath:process.env.CHROME,args:['--no-sandbox','--disable-dev-shm-usage']});
 try{
  for(const mobile of [true,false]){
   const ctx=await browser.newContext({viewport:mobile?{width:390,height:844}:{width:1150,height:850},isMobile:mobile,hasTouch:mobile,userAgent:mobile?'Mozilla/5.0 (iPhone; CPU iPhone OS 18_0 like Mac OS X) AppleWebKit/605.1.15 Mobile/15E148 Safari/604.1':undefined});
   await ctx.route('**/*',r=>r.request().url().startsWith(base+'/')?r.continue():r.abort());
   await ctx.addInitScript(()=>{
    window.nanoJobs=[];
    // Only the language worker is a fixture. The actual HAL chat/tool/identity harness runs.
    window.Worker=class {
     constructor(url){this.url=String(url);}
     terminate(){this.closed=true;}
     postMessage(d){
      window.nanoJobs.push({url:this.url,model:d.model,load:!!d.load,messages:d.messages});
      const reply=d.load?{ready:true,checkpoint:d.model}:{answer:'A tiny local reply.',...(d.warmId===undefined?{}:{warmId:d.warmId})};
      setTimeout(()=>{if(!this.closed)this.onmessage?.({data:reply});},10);
     }
    };
   });
   const p=await ctx.newPage();p.setDefaultTimeout(12000);
   await p.goto(base+'/');
   await p.locator('#coreLabel').click();await p.getByRole('button',{name:/HAL Nano \/ CPU/}).click();
   assert.match(await p.locator('#coreLabel').innerText(),/HAL Nano \/ CPU/);
   await p.locator('#q').fill('calculate (7+5)*3');await p.locator('#send').click();
   await p.locator('#chat .assistant').last().getByText(/36/).waitFor();
   assert.deepEqual(await p.evaluate(()=>nanoJobs),[],'calculator must not start model');
   await p.locator('#menu').click();await p.locator('#drawerPrefs').click();await p.getByText('Engine settings',{exact:true}).click();await p.locator('#load').click();
   await p.waitForFunction(()=>/HAL Nano.*online|HAL Nano.*ready locally/.test(document.getElementById('status').textContent));
   await p.locator('#closechats').click();
   await p.locator('#q').fill('Tell me a short story about a cat.');await p.locator('#send').click();
   await p.locator('#chat .assistant').last().getByText('A tiny local reply.').waitFor();
   const jobs=await p.evaluate(()=>nanoJobs);
   assert.equal(jobs[0].model,'hal-nano-cpu');assert.match(jobs[0].url,/hal-nano-worker\.mjs$/);
   assert.ok(jobs.some(x=>x.messages?.some(m=>m.role==='system')&&x.messages?.at(-1)?.role==='user'));
   await p.waitForFunction(()=>/Ready · local model kept warm/.test(document.getElementById('status').textContent));
   await p.locator('#send').waitFor({state:'visible'});
   await p.locator('#q').fill('Which model are you running?');await p.locator('#send').click();
   await p.waitForFunction(()=>{const a=[...document.querySelectorAll('#chat .assistant')].at(-1);return a?.textContent.includes('Loaded checkpoint: Qwen/Qwen2.5-Coder-0.5B-Instruct-GGUF');});
   assert.equal(await p.evaluate(()=>nanoJobs.length),jobs.length);
   await ctx.close();
   console.log('PASS:',mobile?'phone-sized iPhone UA':'desktop','real HAL UI: Nano picker, deterministic calculator, warm model route, and provenance (fixture).');
  }
 }finally{await browser.close();srv.close();}
})().catch(e=>{console.error(e);process.exitCode=1;});
