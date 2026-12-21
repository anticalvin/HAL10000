'use strict';
// CHROME=/path/to/chromium PLAYWRIGHT_MODULE=/path/to/playwright
// IMAGE_PROOF_DIR=/path/to/proof BASELINE_HTML=/path/to/original-index.html node tests/image-direction-browser.cjs
const assert=require('node:assert/strict');
const fs=require('node:fs/promises');
const path=require('node:path');
const http=require('node:http');
const {chromium}=require(process.env.PLAYWRIGHT_MODULE||'playwright');
const root=path.join(__dirname,'..');
const proof=process.env.IMAGE_PROOF_DIR||path.resolve('image-proof');
const baselineFile=process.env.BASELINE_HTML;
const prompt='Blue concentric rings with ivory lines, no text seed 42';
const mime={'.html':'text/html; charset=utf-8','.json':'application/json','.js':'text/javascript','.mjs':'text/javascript','.css':'text/css'};

(async()=>{
  await fs.mkdir(proof,{recursive:true});
  let baseline=baselineFile?await fs.readFile(baselineFile,'utf8'):null;
  // The old renderer was unreachable from the real composer. Expose only its existing
  // art function on the baseline fixture, not on the candidate or shipped pages.
  if(baseline){const end=baseline.lastIndexOf('</script>');baseline=baseline.slice(0,end)+'\nwindow.__proofOldArtwork=artwork;\n'+baseline.slice(end);}
  const server=http.createServer(async(q,r)=>{
    try{
      const u=new URL(q.url,'http://localhost');
      if(u.pathname==='/__before__.html'&&baseline){r.setHeader('content-type',mime['.html']);r.end(baseline);return;}
      const f=path.resolve(root,'.'+decodeURIComponent(u.pathname==='/'?'/index.html':u.pathname));
      if(!f.startsWith(root+path.sep))throw Error('outside static test root');
      r.setHeader('content-type',mime[path.extname(f)]||'application/octet-stream');
      r.end(await fs.readFile(f));
    }catch{r.statusCode=404;r.end('missing');}
  });
  await new Promise(ok=>server.listen(0,'127.0.0.1',ok));
  const url='http://127.0.0.1:'+server.address().port;
  const browser=await chromium.launch({executablePath:process.env.CHROME,args:['--use-angle=swiftshader','--enable-unsafe-swiftshader']});
  const outbound=[],pageErrors=[];
  const pngSize=b=>[b.readUInt32BE(16),b.readUInt32BE(20)];
  async function context(){
    const ctx=await browser.newContext({viewport:{width:390,height:844},deviceScaleFactor:1,isMobile:true,hasTouch:true,acceptDownloads:true,serviceWorkers:'block'});
    await ctx.route(/^https:\/\//,r=>{outbound.push(r.request().url());return r.abort();});
    // Exercise the known missing-shader-f16 production branch, without downloading a model.
    await ctx.addInitScript(()=>Object.defineProperty(navigator,'gpu',{configurable:true,value:{requestAdapter:async()=>({features:new Set()})}}));
    const page=await ctx.newPage();
    page.on('pageerror',err=>{if(!/Service worker is disabled because the context is sandboxed/.test(err.message))pageErrors.push(err.message);});
    return {ctx,page};
  }
  async function send(page,text){
    await page.locator('#q').fill('Generate an image of '+text);
    await page.locator('#send').tap();
    await page.locator('#chat').getByText('The required GPU feature is unavailable.',{exact:false}).last().waitFor({timeout:10000});
    await page.waitForFunction(()=>!document.querySelector('#send').disabled);
  }
  const stats={};
  try{
    if(baseline){
      const {ctx,page}=await context();
      await page.goto(url+'/__before__.html',{waitUntil:'commit'});
      await send(page,prompt);
      assert.equal(await page.locator('#chat img.generated,#chat canvas.art').count(),0);
      await page.screenshot({path:path.join(proof,'01-before-composer.png')});
      const png=Buffer.from(await page.evaluate(input=>{
        window.__proofOldArtwork(input);
        return document.querySelector('#chat canvas.art').toDataURL().split(',')[1];
      },prompt),'base64');
      assert.deepEqual(pngSize(png),[768,768]);
      await fs.writeFile(path.join(proof,'02-before-procedural-function-only.png'),png);
      stats.before={composerImageCount:0,unreachableStudyDimensions:pngSize(png),bytes:png.length};
      await ctx.close();
    }
    const {ctx,page}=await context();
    await page.goto(url,{waitUntil:'commit'});
    await send(page,prompt);
    assert.equal(await page.locator('#chat img.generated').count(),0,'no invented image when there is no neural backend');
    await page.locator('#chat').getByText(/will not depict the requested subjects or placements/).last().waitFor();
    await page.screenshot({path:path.join(proof,'03-offered-not-automatic.png')});
    async function make(name) {
      const start=Date.now();
      const previous=await page.locator('#chat img.generated').count();
      await page.getByRole('button',{name:'Make a local abstract study',exact:true}).last().tap();
      await page.waitForFunction(n=>document.querySelectorAll('#chat img.generated').length===n+1,previous);
      const link=page.getByRole('link',{name:'Save abstract PNG',exact:true}).last();
      await link.waitFor({timeout:10000});
      const img=page.locator('#chat img.generated').last();
      await img.evaluate(e=>e.decode());
      const ms=Date.now()-start;
      const src=await img.getAttribute('src');
      assert.equal(await link.getAttribute('href'),src);
      let png;
      if(name.startsWith('04-')){
        await link.scrollIntoViewIfNeeded();
        const r=await link.boundingBox();assert.ok(r&&r.height>=44);
        await link.evaluate(e=>e.scrollIntoView({block:'center'}));
        const hit=await link.evaluate(e=>{const r=e.getBoundingClientRect();return e.contains(document.elementFromPoint(r.x+r.width/2,r.y+r.height/2));});
        assert.equal(hit,true);
        const [download]=await Promise.all([page.waitForEvent('download',{timeout:8000}),link.tap()]);
        assert.equal(download.suggestedFilename(),'HAL-abstract.png');
        png=await fs.readFile(await download.path());
      }else{
        png=Buffer.from(await img.evaluate(async e=>Array.from(new Uint8Array(await (await fetch(e.src)).arrayBuffer()))));
      }
      assert.deepEqual(pngSize(png),[1024,1024]);
      assert.ok(png.length>4000);
      await fs.writeFile(path.join(proof,name),png);
      return {png,ms};
    }
    const own=await make('04-after-real-local-study.png');
    await page.locator('#chat .message[data-image-id]').last().waitFor();
    await page.reload({waitUntil:'commit'});
    await page.locator('#chat').getByText('Local abstract study · procedural 1024 × 1024 · seed 42 · no neural model',{exact:true}).waitFor();
    await page.locator('#chat img.generated').last().evaluate(e=>e.decode());
    await send(page,prompt);
    const again=await make('05-repeated-seed-42.png');
    assert.deepEqual(again.png,own.png,'same prompt and explicit seed must yield exactly the same PNG');
    await send(page,prompt.replace('42','137'));
    const changed=await make('06-new-seed-137.png');
    assert.notDeepEqual(changed.png,own.png,'a deliberate seed change changes actual artwork');
    stats.procedural={size:pngSize(own.png),ms:own.ms,bytes:own.png.length,sameSeedIdentical:true,changedSeedDifferent:true,reloaded:true};
    const processed=await page.evaluate(async ()=>{
      const {localImageExport}=await import('./image-direction.mjs');
      const source=document.querySelector('#chat img.generated');
      const small=document.createElement('canvas');small.width=small.height=512;
      const sc=small.getContext('2d');sc.imageSmoothingQuality='high';sc.drawImage(source,0,0,512,512);
      const toText=c=>c.toDataURL('image/png').split(',')[1];
      const resized=document.createElement('canvas');resized.width=resized.height=1024;
      const g=resized.getContext('2d',{willReadFrequently:true});g.imageSmoothingQuality='high';g.drawImage(small,0,0,1024,1024);
      const before=toText(resized),a=g.getImageData(0,0,1024,1024).data;
      const started=performance.now(),result=await localImageExport(small),ms=performance.now()-started;
      const bitmap=await createImageBitmap(result.blob);g.clearRect(0,0,1024,1024);g.drawImage(bitmap,0,0);bitmap.close();
      const b=g.getImageData(0,0,1024,1024).data;
      let changed=0,sum=0,max=0,clipped=0,edgeA=0,edgeB=0;
      for(let i=0;i<a.length;i+=4){
        const delta=Math.max(...[0,1,2].map(c=>Math.abs(a[i+c]-b[i+c])));
        changed+=+(delta>0);sum+=delta;max=Math.max(max,delta);
        clipped+=+(b[i]===255&&a[i]!==255||b[i]===0&&a[i]!==0);
        if((i/4)%1024!==1023){edgeA+=Math.abs(a[i+4]-a[i]);edgeB+=Math.abs(b[i+4]-b[i]);}
      }
      return {small:toText(small),before,after:toText(resized),width:resized.width,height:resized.height,altered:result.altered,changed,max,meanChange:sum/(1024*1024),newClippedRedSamples:clipped,horizontalRedEdgeBefore:edgeA,horizontalRedEdgeAfter:edgeB,ms};
    });
    assert.deepEqual([processed.width,processed.height],[1024,1024]);
    assert.ok(processed.altered>100&&processed.changed>100,'actual decoded pixels changed, not just CSS scale');
    assert.ok(processed.max<=5,'local edge finishing cannot invent high-contrast details');
    assert.ok(processed.horizontalRedEdgeAfter>=processed.horizontalRedEdgeBefore);
    for(const [field,file] of [['small','07-resize-source-512.png'],['before','08-plain-resize-1024.png'],['after','09-finished-resize-1024.png']]){
      await fs.writeFile(path.join(proof,file),Buffer.from(processed[field],'base64'));
      delete processed[field];
    }
    assert.deepEqual(pageErrors,[]);
    assert.ok(!outbound.some(u=>/huggingface|wikimedia|wikipedia|onnxruntime/.test(u)), 'Fallback and local output do not request weights or visual references');
    stats.localEnlargement=processed;stats.externalWeightOrReferenceRequests=0;
    await fs.writeFile(path.join(proof,'result.json'),JSON.stringify(stats,null,2)+'\n');
    console.log(JSON.stringify(stats,null,2));
    await ctx.close();
  }finally{await browser.close();server.close();}
})().catch(e=>{console.error(e);process.exitCode=1;});
