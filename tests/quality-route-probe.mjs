/* Observe the actual browser execution plan, with no model execution or external tool calls.
   HAL_PLAYWRIGHT_MODULE is optional; point it at the locally installed playwright/index.mjs.
   CHROME is optional if the Playwright browser is already installed. */
import assert from 'node:assert/strict';
import {createHash} from 'node:crypto';
import {createServer} from 'node:http';
import {readFile,writeFile} from 'node:fs/promises';
import {fileURLToPath,pathToFileURL} from 'node:url';
import {resolve, extname} from 'node:path';
const [fixture,output] = process.argv.slice(2);
assert.ok(fixture && output,'Usage: node tests/quality-route-probe.mjs CASES REPORT');
const source=fileURLToPath(new URL('..',import.meta.url));
const bytes=await readFile(fixture);
const cases=bytes.toString('utf8').trim().split('\n').map(JSON.parse).filter(x=>x.family==='route');
const hash=createHash('sha256').update(bytes).digest('hex');
const mod=process.env.HAL_PLAYWRIGHT_MODULE;
const {chromium}=await import(mod?pathToFileURL(resolve(mod)).href:'playwright');
const server=createServer(async (req,res)=>{
  try{
    const url=new URL(req.url,'http://local.invalid');
    const path=resolve(source,'.'+(url.pathname==='/'?'/index.html':url.pathname));
    if(!path.startsWith(source.replace(/\/$/,'')+'/'))throw new Error('outside fixture');
    const type={'.html':'text/html; charset=utf-8','.js':'text/javascript','.json':'application/json','.css':'text/css','.wasm':'application/wasm'}[extname(path)]||'application/octet-stream';
    res.setHeader('Content-Type',type);
    if(url.pathname==='/'){
      const html=await readFile(path,'utf8');
      const marker='\nfunction selfTests(){';
      assert.equal(html.split(marker).length,2,'Update probe insertion if the browser router moved');
      res.end(html.replace(marker,`\n// Inspection hook for deterministic route testing only.
      globalThis.halQualityPlan=(q,opts)=>{
        const code=codingIntent(q), image=!code&&!!imageIntent(q,opts.previous_image);
        return executionPlan(q,{image,code,sources:!!opts.sources,medium:!!opts.medium,review:!!opts.review});
      };`+marker));
    }else res.end(await readFile(path));
  }catch(err){res.statusCode=404;res.end(String(err.message).slice(0,180));}
});
await new Promise(ok=>server.listen(0,'127.0.0.1',ok));
const root='http://127.0.0.1:'+server.address().port;
let browser;
try{
  browser=await chromium.launch({executablePath:process.env.CHROME,args:['--no-sandbox']});
  const page=await browser.newPage();
  await page.route('**/*',route=>route.request().url().startsWith(root+'/')?route.continue():route.abort());
  await page.goto(root+'/');
  await page.waitForFunction(()=>typeof globalThis.halQualityPlan==='function');
  const results=await page.evaluate(cases=>cases.map(row=>({id:row.id,...globalThis.halQualityPlan(row.turns.at(-1).content,row.options||{})})),cases);
  await writeFile(output,JSON.stringify({schema:'hal-quality-run/1',kind:'browser-route',fixture_sha256:hash,results},null,2)+'\n',{flag:'wx'});
}finally{
  await browser?.close();
  server.close();
}
