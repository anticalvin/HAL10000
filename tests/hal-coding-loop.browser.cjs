'use strict';
// Real browser UI; uses only a deterministic, trusted local worker fixture for the model.
// CHROME=/path/to/chrome PLAYWRIGHT_MODULE=/path/to/playwright node tests/hal-coding-loop.browser.cjs
const assert=require('node:assert/strict');
const http=require('node:http');
const fs=require('node:fs/promises');
const path=require('node:path');
const {chromium}=require(process.env.PLAYWRIGHT_MODULE||'playwright');
const root=path.resolve(__dirname,'..');
const mime={'.html':'text/html','.js':'text/javascript','.mjs':'text/javascript','.json':'application/json','.svg':'image/svg+xml','.css':'text/css'};
const prompt='Make a small web app counter with Increment and Reset buttons.';
const controls='<button id="inc">Increment</button><button id="reset">Reset</button>';
const script='<script>let n=0; const output=document.getElementById("value"); const unused=document.createElement("span"); document.getElementById("inc").onclick=()=>output.textContent=String(++n); document.getElementById("reset").onclick=()=>{n=0;output.textContent="0"};</script>';
const artifact=id=>'<!doctype html><html lang="en"><head><title>Counter</title></head><body><h1 id="'+id+'">0</h1>'+controls+script+'</body></html>';
const broken=artifact('readout'),fixed=artifact('value');
const fenced=s=>String.fromCharCode(96).repeat(3)+'html\n'+s+'\n'+String.fromCharCode(96).repeat(3);
const report=process.env.HAL_PROOF_DIR;
const baselinePath=process.env.HAL_BASELINE_FILE;
(async()=>{
  if(report)await fs.mkdir(report,{recursive:true});
  const srv=http.createServer(async(q,r)=>{
    try{
      const u=new URL(q.url,'http://localhost'),rel=decodeURIComponent(u.pathname);
      const f=path.resolve(root,'.'+(rel==='/'?'/index.html':rel));
      if(!f.startsWith(root+path.sep))throw Error('bad local test path');
      const body=baselinePath&&rel==='/baseline.html'?await fs.readFile(baselinePath):await fs.readFile(f);
      r.writeHead(200,{'content-type':mime[path.extname(f)]||'application/octet-stream','cache-control':'no-store'});r.end(body);
    }catch{r.writeHead(404);r.end();}
  });
  await new Promise(ok=>srv.listen(0,'127.0.0.1',ok));
  const base='http://127.0.0.1:'+srv.address().port,browser=await chromium.launch({executablePath:process.env.CHROME});
  const errors=[];
  async function open(packageAnswers,pathname='/',viewport={width:1150,height:850}){
    const c=await browser.newContext({viewport,acceptDownloads:true});
    // The app and fixture have no credentials; external connections, including model downloads, cannot occur.
    await c.route('**/*',r=>r.request().url().startsWith(base+'/')?r.continue():r.abort());
    await c.addInitScript(({answers})=>{
      window.fixtureWorkerJobs=[];
      // Only language-worker responses are substituted. Validation, activity, repair and preview are production code.
      window.Worker=class {
        terminate(){this.closed=true;}
        postMessage(x){
          const record=x.load?{load:true}:x.code?{code:true,repair:!!x.attempt,request:x.messages?.at(-1)?.content||''}:{unexpected:true};
          window.fixtureWorkerJobs.push(record);
          const answer=x.load?{ready:true}:x.code?{answer:answers.shift()||''}:{answer:'{"tool":"answer"}'};
          setTimeout(()=>{if(!this.closed)this.onmessage?.({data:answer});},10);
        }
      };
    },{answers:packageAnswers});
    const p=await c.newPage();p.setDefaultTimeout(12000);
    p.on('pageerror',e=>errors.push(e.stack||e.message));
    await p.goto(base+pathname,{waitUntil:'domcontentloaded'});
    return {p,c};
  }
  async function send(p,q){
    await p.locator('#q').fill(q);
    await p.locator('#send').click();
  }
  try{
    if(baselinePath){
      const {p,c}=await open([fenced(broken),fenced(fixed)],'/baseline.html');
      await send(p,prompt);
      await p.locator('.codecard').waitFor();
      const jobs=await p.evaluate(()=>fixtureWorkerJobs.filter(j=>j.code));
      assert.equal(jobs.length,1,'Before: missing referenced ID is not repaired');
      const code=await p.locator('.codecard pre').innerText();
      assert.match(code,/id="readout"/);
      assert.doesNotMatch(code,/id="value"/);
      // The faulty baseline code was inspected, never run.
      if(report)await p.screenshot({path:path.join(report,'hal-before-accepted-broken.png')});
      await c.close();
      console.log('BASELINE: HAL accepted the broken counter as a runnable artifact without a repair; no fixture code was executed.');
    }
    const {p,c}=await open([fenced(broken),fenced(fixed)]);
    await send(p,prompt);
    const card=p.locator('.codecard').last();
    await card.waitFor();
    const jobs=await p.evaluate(()=>fixtureWorkerJobs.filter(j=>j.code));
    assert.equal(jobs.length,2);
    assert.equal(jobs[1].repair,true);
    assert.match(jobs[1].request,/Validation check: elements/);
    assert.match(jobs[1].request,/script expects element #value/);
    assert.equal((await card.locator('pre').innerText()).trim(),fixed);
    const validation=await p.locator('#chat .assistant[data-validation]').last().getAttribute('data-validation');
    assert.match(validation,/Behavior was not executed/);
    assert.match(await p.locator('#chat .assistant[data-validation]').last().innerText(),/Verification:.*Behavior was not executed/);
    if(report)await p.screenshot({path:path.join(report,'hal-repaired-static-check.png')});
    const frame=card.locator('iframe[title="Isolated preview"]');
    assert.equal(await frame.isHidden(),true);
    await card.getByRole('button',{name:'Preview',exact:true}).click();
    const inside=frame.contentFrame(), inc=inside.getByRole('button',{name:'Increment'});
    // Wait for the isolated document's classic script to attach its handler. Elements can be
    // visible while srcdoc is still parsing on a throttled/headless device.
    await inc.evaluate(b=>new Promise((ok,no)=>{
      const start=Date.now(),i=setInterval(()=>{
        if(typeof b.onclick==='function'){clearInterval(i);ok();}
        else if(Date.now()-start>3000){clearInterval(i);no(Error('Preview script did not attach to the button.'));}
      },20);
    }));
    await inc.focus();
    await inc.press('Enter');
    await inside.locator('#value').filter({hasText:/^1$/}).waitFor();
    await inc.press('Enter');
    await inside.locator('#value').filter({hasText:/^2$/}).waitFor();
    await inside.getByRole('button',{name:'Reset'}).press('Enter');
    await inside.locator('#value').filter({hasText:/^0$/}).waitFor();
    assert.equal(await frame.getAttribute('sandbox'),'allow-scripts');
    const [file]=await Promise.all([p.waitForEvent('download'),card.getByRole('button',{name:'Download',exact:true}).click()]);
    assert.equal(file.suggestedFilename(),'hal-artifact.html');
    const bytes=await fs.readFile(await file.path());
    assert.equal(bytes.toString('utf8'),fixed);
    if(report)await p.screenshot({path:path.join(report,'hal-counter-preview.png')});
    await c.close();
    // Only the byte-verified trusted fixture is opened; no generated or remote program is executed.
    const offline=await browser.newContext({offline:true});
    const reopened=await offline.newPage();
    await reopened.goto('data:text/html;base64,'+bytes.toString('base64'),{waitUntil:'load'});
    assert.equal(await reopened.locator('#value').innerText(),'0');
    await reopened.getByRole('button',{name:'Increment'}).click();
    await reopened.locator('#value').filter({hasText:/^1$/}).waitFor();
    if(report)await reopened.screenshot({path:path.join(report,'hal-counter-reopened-offline.png')});
    await offline.close();
    console.log('PASS: exact downloaded fixture reopened and ran in a fresh offline browser context.');

    const rejected=await open([fenced(broken),fenced(broken)]);
    await send(rejected.p,prompt);
    await rejected.p.getByText(/Code rejected after validation/).waitFor();
    assert.equal(await rejected.p.locator('.codecard').count(),0);
    assert.equal(await rejected.p.evaluate(()=>fixtureWorkerJobs.filter(j=>j.code).length),2);
    assert.equal(await rejected.p.locator('#send').isEnabled(),true);
    await rejected.c.close();
    assert.deepEqual(errors,[]);
    console.log('PASS: trusted model fixture → exact missing-ID repair once → sandboxed working Preview → identical HTML download; exhausted repair rejected.');
  }finally{await browser.close();srv.close();}
})().catch(e=>{console.error(e);process.exitCode=1;});
