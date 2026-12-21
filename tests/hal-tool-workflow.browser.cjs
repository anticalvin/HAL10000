'use strict';
// CHROME=/path/to/chrome PLAYWRIGHT_MODULE=/path/to/playwright node tests/hal-tool-workflow.browser.cjs
const assert=require('node:assert/strict');
const http=require('node:http');
const fs=require('node:fs/promises');
const path=require('node:path');
const {chromium}=require(process.env.PLAYWRIGHT_MODULE||'playwright');
const root=path.resolve(__dirname,'..');
const mime={'.html':'text/html','.mjs':'text/javascript','.js':'text/javascript','.json':'application/json','.svg':'image/svg+xml'};
(async()=>{
  const s=http.createServer(async(q,r)=>{try{
    const u=new URL(q.url,'http://localhost'),f=path.resolve(root,'.'+(u.pathname==='/'?'/index.html':decodeURIComponent(u.pathname)));
    if(!f.startsWith(root+path.sep))throw Error('Unsupported local file');
    const body=await fs.readFile(f);
    r.writeHead(200,{'content-type':mime[path.extname(f)]||'application/octet-stream'});r.end(body);
  }catch{r.writeHead(404);r.end();}});
  await new Promise(ok=>s.listen(0,'127.0.0.1',ok));
  const base='http://127.0.0.1:'+s.address().port;
  const browser=await chromium.launch({executablePath:process.env.CHROME});
  try{
    const c=await browser.newContext({viewport:{width:390,height:844},isMobile:true,hasTouch:true});
    await c.route('**/*',r=>r.request().url().startsWith(base+'/')?r.continue():r.abort());
    const p=await c.newPage(),errors=[],workers=[];p.on('pageerror',e=>errors.push(e.stack||e.message));p.on('worker',w=>workers.push(w.url()));
    await p.goto(base+'/',{waitUntil:'domcontentloaded'});
    const cases=[
      ['calculate (7+5)*3',/36/,'Tool result · calculator'],
      ['calculate sqrt(81)',/= 9/,'Tool result · kernel'],
      ['calculate 1/0',/I will not guess/,'Tool failed · calculator'],
      ['calculate 8+4',/= 12/,'Tool result · calculator']
    ];
    for(const [input,result,receipt] of cases){
      await p.locator('#q').fill(input);await p.locator('#send').tap();
      await p.locator('#chat .assistant').last().getByText(result).waitFor({timeout:10000});
      assert.ok((await p.locator('#activityState').innerText()).startsWith(receipt));
    }
    assert.deepEqual(workers,[],'No language worker started');
    assert.deepEqual(errors,[]);
    console.log('PASS: actual mobile local calculator, sqrt kernel, invalid input receipt and next request, with model/network blocked.');
    await c.close();
  }finally{await browser.close();s.close();}
})().catch(e=>{console.error(e);process.exitCode=1;});
