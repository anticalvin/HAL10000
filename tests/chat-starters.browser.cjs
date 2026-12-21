'use strict';
// CHROME=... PLAYWRIGHT_MODULE=... node tests/chat-starters.browser.cjs
// HAL_TEST_ROOT can point at a staged Pages artifact; only test data stays local.
const assert=require('node:assert/strict');
const http=require('node:http');
const fs=require('node:fs/promises');
const path=require('node:path');
const {chromium}=require(process.env.PLAYWRIGHT_MODULE||'playwright');
const root=path.resolve(process.env.HAL_TEST_ROOT||path.join(__dirname,'..'));
const proof=process.env.HAL_STARTERS_PROOF;
const baseline=process.env.HAL_STARTERS_BASELINE_HTML;
const type={'.html':'text/html; charset=utf-8','.mjs':'text/javascript','.js':'text/javascript','.json':'application/json','.wasm':'application/wasm'};
const example='What are the three capitals of South Africa? Cite your sources.';
const sourceLink='https://en.wikipedia.org/wiki/South_Africa';
const article={title:'South Africa',extract:'South Africa has three capital cities: Pretoria (administrative), Cape Town (legislative), and Bloemfontein (judicial).',fullurl:sourceLink,index:1};

(async()=>{
  if(proof)await fs.mkdir(proof,{recursive:true});
  const server=http.createServer(async(req,res)=>{
    try{
      const rel=decodeURIComponent(new URL(req.url,'http://localhost').pathname);
      const file=path.resolve(root,'.'+(rel==='/'?'/index.html':rel));
      if(!file.startsWith(root+path.sep))throw Error('Outside local test root');
      const bytes=await fs.readFile(baseline&&rel==='/baseline.html'?baseline:file);
      res.writeHead(200,{'content-type':type[path.extname(file)]||'application/octet-stream','cache-control':'no-store'});
      res.end(bytes);
    }catch{res.writeHead(404);res.end();}
  });
  await new Promise(ok=>server.listen(0,'127.0.0.1',ok));
  const url='http://127.0.0.1:'+server.address().port;
  const browser=await chromium.launch({executablePath:process.env.CHROME||undefined,args:['--no-sandbox','--disable-dev-shm-usage']});
  try{
    for(const [name,settings] of [
      ['desktop',{viewport:{width:1280,height:844}}],
      ['phone',{viewport:{width:390,height:844},isMobile:true,hasTouch:true,deviceScaleFactor:1}],
      ['landscape',{viewport:{width:844,height:390},isMobile:true,hasTouch:true,deviceScaleFactor:1}],
    ]){
      const context=await browser.newContext(settings);
      const lookups=[],unexpected=[],workers=[],downloads=[],errors=[];
      await context.route('**/*',route=>{
        const u=new URL(route.request().url());
        if(u.origin===url)return route.continue();
        if(u.origin==='https://en.wikipedia.org'&&u.pathname==='/w/api.php'){
          lookups.push(u.searchParams.get('gsrsearch'));
          return route.fulfill({json:{query:{pages:{1:article}}}});
        }
        unexpected.push(u.origin);
        return route.abort();
      });
      const page=await context.newPage();page.setDefaultTimeout(10000);
      page.on('worker',w=>workers.push(w.url()));
      page.on('download',d=>downloads.push(d.suggestedFilename()));
      page.on('pageerror',e=>errors.push(e.message));
      const press=locator=>settings.hasTouch?locator.tap():locator.click();
      const save=file=>proof?page.screenshot({path:path.join(proof,name+'-'+file+'.png')}):null;
      const chat=page.locator('#chat'),field=page.getByRole('textbox',{name:'Message'});
      const tray=page.getByRole('region',{name:'Try an example'});
      const sources=page.getByRole('button',{name:/Try a sourced answer/});
      const local=page.getByRole('button',{name:/Try local math/});
      try{
        if(baseline){
          await page.goto(url+'/baseline.html');
          assert.equal(await tray.count(),0,'main has no prompt shortcuts before the change');
          await save('before');
        }
        await page.goto(url+'/');
        await tray.waitFor();
        assert.equal(await sources.innerText(),'Try a sourced answer\nWeb lookup when sent');
        assert.equal(await local.innerText(),'Try local math\nNo model download');
        assert.deepEqual(lookups,[]);
        const geometry=await page.evaluate(()=>{
          const box=id=>document.getElementById(id).getBoundingClientRect();
          const buttons=['trySourcedAnswer','tryLocalCalculation'].map(id=>{
            const b=box(id);
            const hit=document.elementFromPoint(b.x+b.width/2,b.y+b.height/2);
            return {x:b.x,y:b.y,width:b.width,height:b.height,bottom:b.bottom,hit:document.getElementById(id).contains(hit)};
          });
          return {vw:innerWidth,wide:document.documentElement.scrollWidth,composerTop:box('form').top,buttons};
        });
        assert.ok(geometry.wide<=geometry.vw);
        for(const b of geometry.buttons){
          assert.ok(b.height>=44&&b.width>=44&&b.y>=0&&b.bottom<=geometry.composerTop&&b.hit,'each shortcut is touch-size, visible and not covered by the composer');
        }
        assert.ok(geometry.buttons[0].x+geometry.buttons[0].width<=geometry.buttons[1].x);
        await save('after');

        // Typing and then closing the keyboard does not offer an overwrite shortcut.
        await field.fill('Keep my draft.');
        await field.evaluate(n=>n.blur());
        await tray.waitFor({state:'hidden'});
        assert.equal(await field.inputValue(),'Keep my draft.');
        await field.fill('');
        await field.evaluate(n=>n.blur());
        await tray.waitFor();
        if(settings.hasTouch)await sources.tap();
        else{
          for(let t=0;t<16&&await page.evaluate(()=>document.activeElement.id)!=='trySourcedAnswer';t++)await page.keyboard.press('Tab');
          assert.equal(await page.evaluate(()=>document.activeElement.id),'trySourcedAnswer');
          await page.keyboard.press('Enter');
        }
        assert.equal(await field.inputValue(),example);
        assert.equal(await page.evaluate(()=>document.activeElement.id),'q');
        assert.equal(await page.locator('#sourcesMode').isChecked(),false,'prefill does not change the existing setting');
        assert.equal(await chat.locator('.message').count(),0);
        assert.deepEqual(lookups,[]);
        assert.deepEqual(workers,[]);
        assert.deepEqual(downloads,[]);

        await press(page.getByRole('button',{name:'Send message'}));
        const reply=chat.locator('.assistant').last();
        await reply.locator('a[href="'+sourceLink+'"]').waitFor();
        assert.match(await reply.innerText(),/Pretoria.*Cape Town.*Bloemfontein/s);
        assert.deepEqual(lookups,['South Africa']);
        assert.deepEqual(workers,[]);
        await tray.waitFor({state:'hidden'});
        await press(page.getByRole('button',{name:'Open menu'}));
        await press(page.locator('#newchat'));
        await tray.waitFor();
        if(settings.hasTouch)await local.tap();
        else{
          await sources.focus();
          await page.keyboard.press('Tab');
          assert.equal(await page.evaluate(()=>document.activeElement.id),'tryLocalCalculation');
          await page.keyboard.press('Space');
        }
        assert.equal(await field.inputValue(),'Calculate (7+5)*3');
        assert.equal(await chat.locator('.message').count(),0);
        assert.deepEqual(lookups,['South Africa']);
        await press(page.getByRole('button',{name:'Send message'}));
        await chat.getByText(/= 36/).waitFor();
        assert.match(await page.locator('#activityState').innerText(),/^Tool result · calculator/);
        assert.deepEqual(lookups,['South Africa'],'local math makes no additional source request');
        assert.deepEqual(workers,[]);
        assert.deepEqual(downloads,[]);

        await press(page.getByRole('button',{name:'Open menu'}));
        await press(page.locator('#temporaryChat'));
        assert.equal(await page.locator('#chatStarters').getAttribute('hidden'),'');
        await press(page.getByRole('button',{name:'Open menu'}));
        await press(page.getByRole('button',{name:'Settings'}));
        await press(page.locator('#newcode'));
        assert.equal(await page.locator('#chatStarters').getAttribute('hidden'),'');
        assert.deepEqual(errors,[]);
        assert.deepEqual(unexpected,[]);
        console.log(JSON.stringify({profile:name,width:geometry.vw,tapHeights:geometry.buttons.map(b=>b.height),
          noDraftOverwrite:true,oneExplicitLookup:lookups.length,modelWorkers:workers.length,downloads:downloads.length,templatesHidden:true}));
      }finally{await context.close();}
    }
  }finally{await browser.close();server.close();}
})().catch(error=>{console.error(error);process.exitCode=1;});
