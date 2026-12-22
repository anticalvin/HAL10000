const {test,expect}=require('@playwright/test');
const path=require('path');
const root=process.env.HAL_TEST_URL||'http://127.0.0.1:8765';
const sa={title:'South Africa',extract:'South Africa has three capital cities: Pretoria (administrative), Cape Town (legislative), and Bloemfontein (judicial).',fullurl:'https://en.wikipedia.org/wiki/South_Africa'};
async function sourcesFixture(page,pages,{unavailable=false,warmFusing=false,workerAnswer='Design A uses stronger contrast. Design B gives its labels more space.'}={}){
 const calls=[],unexpected=[];
 await page.addInitScript(({allowWarm,workerAnswer})=>{
  window.testWorkerStarts=0;window.testWorkerMessages=[];
  window.Worker=class{
   constructor(){window.testWorkerStarts++;if(!allowWarm)throw Error('No model startup expected for sources');}
   postMessage(payload){
    window.testWorkerMessages.push({load:!!payload.load,fuse:payload.fuse,model:payload.model});
    queueMicrotask(()=>this.onmessage?.({data:payload.load?{ready:true,checkpoint:payload.model==='hal-fusing'?'HuggingFaceTB/SmolLM2-135M-Instruct':payload.model}:{answer:workerAnswer}}));
   }
   terminate(){}
  };
 },{allowWarm:warmFusing,workerAnswer});
 await page.route('**/*',r=>{
  const url=new URL(r.request().url());if(url.origin===root)return r.continue();
  if(url.origin!=='https://en.wikipedia.org'||url.pathname!=='/w/api.php'){unexpected.push(url.origin);return r.abort();}
  calls.push(url.searchParams.get('gsrsearch'));
  return unavailable?r.fulfill({status:503,body:'Offline test'}):r.fulfill({json:{query:{pages:Object.fromEntries(pages.map((row,i)=>[i,{...row,index:i+1}]))}}});
 });
 await page.goto(root);
 async function ask(q){
  const replies=page.locator('#chat .assistant'),before=await replies.count();
  await page.locator('#q').fill(q);await page.locator('#send').click();
  await expect(replies).toHaveCount(before+1);
  return replies.last();
 }
 return {calls,unexpected,ask,workers:()=>page.evaluate(()=>window.testWorkerStarts)};
}
test('source retrieval without neural setup for the three South Africa capitals',async({page})=>{
 const f=await sourcesFixture(page,[sa]);
 for(const question of ['South Africa capitals with citations','What are the three capitals of South Africa? Cite your sources.','Look up on Wikipedia the capitals of South Africa with citations','What are the capitals of South Africa?']){
  const answer=await f.ask(question);
  for(const city of ['Pretoria','Cape Town','Bloemfontein'])await expect(answer).toContainText(city);
  await expect(answer.locator('a[href="https://en.wikipedia.org/wiki/South_Africa"]')).toBeVisible();
  await expect(answer.locator('a')).toHaveCount(1);
 }
 expect(f.calls).toEqual(['South Africa','South Africa','South Africa','South Africa']);
 expect(f.unexpected).toEqual([]);
 expect(await f.workers()).toBe(0);
});
test('a sourced answer displays the exact supporting sentences, not the article introduction',async({page})=>{
 const info='South Africa is the southernmost country in Africa. '+('The article describes geography and culture in more detail. '.repeat(10));
 const evidence='Pretoria is the administrative capital, while Cape Town, as the seat of Parliament, is the legislative capital. Bloemfontein is the judicial capital.';
 const f=await sourcesFixture(page,[{...sa,extract:info+evidence}]);
 const answer=await f.ask('South Africa capitals with citations');
 const receipt=answer.locator('.sourceDisclosure');
 await expect(receipt.locator('p')).toHaveText('en.wikipedia.org · '+evidence);
 await expect(receipt.locator('a')).toHaveAttribute('href',sa.fullurl);
 await expect(receipt.locator('a')).toHaveAttribute('rel','noopener noreferrer');
 await page.reload();
 await expect(page.locator('#chat .assistant .sourceDisclosure p').last()).toHaveText('en.wikipedia.org · '+evidence);
 expect(f.calls).toEqual(['South Africa']);
 expect(await f.workers()).toBe(0);
});
test('use already retrieved facts for specific roles and clarify ambiguous follow-ups',async({page})=>{
 const f=await sourcesFixture(page,[sa]);
 await f.ask('South Africa capitals with citations');
 const answer=await f.ask('Which one is legislative?');
 await expect(answer).toContainText('Legislative capital: Cape Town.');
 await expect(answer.locator('a[href="https://en.wikipedia.org/wiki/South_Africa"]')).toBeVisible();
 const receipts=await f.ask('Cite your sources.');
 await expect(receipts).toContainText('evidence used for the previous reply');
 const vague=await f.ask('And the others?');
 await expect(vague).toContainText('another country, or a specific role');
 await expect(vague.locator('a')).toHaveCount(0);
 const noContext=await f.ask('Which one is legislative?');
 await expect(noContext).toContainText('Which country or territory');
 expect(f.calls).toEqual(['South Africa']);
 expect(await f.workers()).toBe(0);
});
test('a narrow capital answer can reuse the retrieved article without reusing the wrong receipt',async({page})=>{
 const legislative='Cape Town, as the seat of Parliament, is the legislative capital.';
 const judicial='Bloemfontein is the judicial capital.';
 const f=await sourcesFixture(page,[{...sa,extract:'The country has a long coastline. '+legislative+' '+judicial}]);
 const answer=await f.ask('Legislative capital of South Africa with citations');
 await expect(answer).toContainText('Legislative capital: Cape Town.');
 await expect(answer.locator('.sourceDisclosure p')).toHaveText('en.wikipedia.org · '+legislative);
 const next=await f.ask('Which one is judicial?');
 await expect(next).toContainText('Judicial capital: Bloemfontein.');
 await expect(next.locator('.sourceDisclosure p')).toHaveText('en.wikipedia.org · '+judicial);
 const receipt=await f.ask('Cite your sources.');
 await expect(receipt.locator('.sourceDisclosure p')).toHaveText('en.wikipedia.org · '+judicial);
 expect(f.calls).toEqual(['South Africa']);
 expect(await f.workers()).toBe(0);
});
test('contradictory source statements do not produce a claim receipt or start a model',async({page})=>{
 const f=await sourcesFixture(page,[{...sa,extract:'Cape Town is the legislative capital. Durban is the legislative capital.'}]);
 const answer=await f.ask('Legislative capital of South Africa with citations');
 await expect(answer).toContainText('retrieved excerpts disagree');
 await expect(answer.locator('.sourceDisclosure')).toHaveCount(0);
 await expect(answer.locator('a')).toHaveCount(0);
 expect(f.calls).toEqual(['South Africa']);
 expect(await f.workers()).toBe(0);
});
test('an extracted officeholder statement shows its own supporting sentence',async({page})=>{
 const evidence='Emilia Wren is the current prime minister of Arcade Republic.';
 const f=await sourcesFixture(page,[{title:'Emilia Wren',extract:'The article begins with a career biography. '+evidence,fullurl:'https://en.wikipedia.org/wiki/Emilia_Wren'}]);
 const answer=await f.ask('Who is the current prime minister of Arcade Republic? Cite your sources.');
 await expect(answer).toContainText('current status has not been independently verified');
 await expect(answer.locator('.sourceDisclosure p')).toHaveText('en.wikipedia.org · '+evidence);
 expect(f.calls).toHaveLength(1);
 expect(await f.workers()).toBe(0);
});
test('insufficient rows do not earn a citation or a neural fallback',async({page})=>{
 const f=await sourcesFixture(page,[{...sa,extract:'Pretoria is the administrative capital.'},{title:'Brazil',extract:'Brazil has a capital named Brasília.',fullurl:'https://en.wikipedia.org/wiki/Brazil'}]);
 const answer=await f.ask('What are the three capitals of South Africa? Cite your sources.');
 await expect(answer).toContainText('no evidence that verifies all 3 capitals');
 await expect(answer.locator('a')).toHaveCount(0);
 expect(f.calls).toEqual(['South Africa']);
 expect(await f.workers()).toBe(0);
});
test('same-name places require clarification and do not silently borrow a link',async({page})=>{
 const f=await sourcesFixture(page,[
  {title:'Georgia (country)',extract:'Tbilisi is the capital of Georgia.',fullurl:'https://en.wikipedia.org/wiki/Georgia_(country)'},
  {title:'Georgia (U.S. state)',extract:'Atlanta is the capital of Georgia.',fullurl:'https://en.wikipedia.org/wiki/Georgia_(U.S._state)'}
 ]);
 const answer=await f.ask('Capital of Georgia with citations');
 await expect(answer).toContainText('Which “Georgia” do you mean?');
 await expect(answer.locator('a')).toHaveCount(0);
 expect(await f.workers()).toBe(0);
});
test('provider errors and private-looking queries are truthful without model startup',async({page})=>{
 const f=await sourcesFixture(page,[],{unavailable:true});
 const answer=await f.ask('Please wiki photosynthesis with citations');
 await expect(answer).toContainText('couldn’t find usable evidence');
 await expect(answer.locator('a')).toHaveCount(0);
 const privateRequest=await f.ask('Look up my access token with citations');
 await expect(privateRequest).toContainText('won’t send this request');
 await expect(privateRequest.locator('a')).toHaveCount(0);
 expect(f.calls).toEqual(['photosynthesis']);
 expect(f.unexpected).toEqual([]);
 expect(await f.workers()).toBe(0);
});
test('an implicit lookup needs Sources consent and explicit Wiki stays on Wikipedia',async({page})=>{
 const f=await sourcesFixture(page,[sa]);
 const local=await f.ask('South Africa capitals');
 await expect(local).toContainText('No external search was made');
 expect(f.calls).toEqual([]);
 await page.locator('#sourceStarter').evaluate(button=>button.click());
 const cited=await f.ask('South Africa capitals');
 await expect(cited.locator('a[href="https://en.wikipedia.org/wiki/South_Africa"]')).toBeVisible();
 expect(f.calls).toEqual(['South Africa']);
 expect(f.unexpected).toEqual([]);
 expect(await f.workers()).toBe(0);
});
test('citations phrasing does not hijack explicit code or image intents',async({page})=>{
 const f=await sourcesFixture(page,[sa]);
 await f.ask('Write HTML for a sample card about South Africa with citations');
 await expect(page.locator('#activityLog')).toContainText('Execution route · code');
 await page.locator('#q').fill('Draw a picture of a mountain with citations');
 await page.locator('#send').click();
 await expect(page.locator('#activityLog')).toContainText('Execution route · image');
 expect(f.calls).toEqual([]);
});
test('an explicit no-web request wins even when Sources is on and the model is cold',async({page})=>{
 const f=await sourcesFixture(page,[sa]);
 await page.locator('#sourceStarter').evaluate(button=>button.click());
 const reply=await f.ask('Compare the two designs I described without searching the web');
 await expect(reply).toContainText('won’t look anything up or start a model download');
 await expect(reply.locator('a')).toHaveCount(0);
 await expect(page.locator('#activityLog')).toContainText('Execution route · language');
 expect(f.calls).toEqual([]);
 expect(f.unexpected).toEqual([]);
 expect(await f.workers()).toBe(0);
});
test('a warm FUSING local-only turn can answer with its resident worker, without a specialist',async({page})=>{
 const f=await sourcesFixture(page,[sa],{warmFusing:true});
 // This mocks the ready boundary and generation only; no actual weights are loaded.
 await page.evaluate(()=>{
  document.querySelector('#llmchoice').value='hal-fusing';
  document.querySelector('#effort').value='1';
  document.querySelector('#load').click();
 });
 await expect(page.locator('#status')).toContainText('· online');
 const answer=await f.ask('Compare the two designs I described without searching the web');
 await expect(answer).toContainText('Design A uses stronger contrast');
 await expect(answer.locator('a')).toHaveCount(0);
 const image=await f.ask('Draw a picture of a mountain without searching the web');
 await expect(image).toContainText('won’t start an image pipeline that may download assets');
 expect(await page.evaluate(()=>window.testWorkerMessages)).toEqual([
  {load:true,fuse:undefined,model:'hal-fusing'},
  {load:false,fuse:false,model:undefined}
 ]);
 expect(await f.workers()).toBe(1);
 const ordinary=await f.ask('Summarize our design critique');
 await expect(ordinary).toContainText('Design A uses stronger contrast');
 expect(await page.evaluate(()=>window.testWorkerMessages.at(-1).fuse)).toBe(true);
 expect(f.calls).toEqual([]);
 expect(f.unexpected).toEqual([]);
});
test('HAL reports its language model instead of trusting a model’s brand claim',async({page})=>{
 const f=await sourcesFixture(page,[],{warmFusing:true,workerAnswer:'I am HAL, and HAL trained my model.'});
 await page.locator('#coreLabel').click();
 await page.getByRole('button',{name:/HAL Vector/}).click();
 await page.locator('#load').evaluate(button=>button.click());
 await expect(page.locator('#status')).toContainText('· online');
 const answer=await f.ask('What model are you?');
 await expect(answer).toContainText('HAL10000 is the app');
 await expect(answer).toContainText('Loaded checkpoint: onnx-community/Qwen2.5-Coder-0.5B-Instruct');
 await expect(answer).toContainText('upstream weights, not a HAL-trained checkpoint');
 await expect(answer).not.toContainText('HAL trained my model');
 expect(await page.evaluate(()=>window.testWorkerMessages)).toEqual([{load:true,fuse:undefined,model:'onnx-community/Qwen2.5-Coder-0.5B-Instruct'}]);
 expect(f.calls).toEqual([]);
 expect(f.unexpected).toEqual([]);
 await page.locator('#coreLabel').click();
 await page.getByRole('button',{name:/HAL Core/}).click();
 const switched=await f.ask('Who trained you?');
 await expect(switched).toContainText('Selected: HAL Core · HuggingFaceTB/SmolLM2-135M-Instruct');
 await expect(switched).toContainText('No language model is loaded.');
 await expect(switched).not.toContainText('Qwen2.5');
 expect(await f.workers()).toBe(1);
});
test('FUSING is an app profile, not a checkpoint; a cold identity turn stays local',async({page})=>{
 const f=await sourcesFixture(page,[],{warmFusing:true});
 await page.locator('#coreLabel').click();
 await page.getByRole('button',{name:/HAL FUSING/}).click();
 await page.locator('#sourceStarter').evaluate(button=>button.click());
 const cold=await f.ask('Which base model is running this chat?');
 await expect(cold).toContainText('Selected profile: HAL FUSING');
 await expect(cold).toContainText('Default checkpoint: HuggingFaceTB/SmolLM2-135M-Instruct');
 await expect(cold).toContainText('No language model is loaded.');
 expect(await f.workers()).toBe(0);
 await page.locator('#load').evaluate(button=>button.click());
 await expect(page.locator('#status')).toContainText('· online');
 const warm=await f.ask('Were you trained by HAL?');
 await expect(warm).toContainText('Loaded checkpoint: HuggingFaceTB/SmolLM2-135M-Instruct');
 await expect(warm).toContainText('upstream weights, not a HAL-trained checkpoint');
 const older=await f.ask('What model wrote your previous reply?');
 await expect(older).toContainText('this build does not record it per message');
 expect(await page.evaluate(()=>window.testWorkerMessages)).toHaveLength(1);
 expect(f.calls).toEqual([]);
 expect(f.unexpected).toEqual([]);
});
test('artifact proposal accept undo and reload',async({page})=>{
 const openArtifact=async()=>{
  await page.locator('#menu').click();
  await page.locator('#drawerPrefs').click();
  await page.locator('#artifactStarter').click();
 };
 await page.goto(root);await openArtifact();
 const original=await page.locator('#sourcecode').inputValue();
 const candidate=original.replace('ORBITAL','REVISED');
 page.once('dialog',d=>d.accept(candidate));await page.locator('#proposeRevision').click();
 await expect(page.locator('#sourcecode')).toHaveValue(original);
 await page.locator('#previewRevision').click();await page.locator('#acceptRevision').click();
 await expect(page.locator('#sourcecode')).toHaveValue(candidate);
 await page.locator('#undoRevision').click();await expect(page.locator('#sourcecode')).toHaveValue(original);
 const download=page.waitForEvent('download');await page.locator('#savestudio').click();expect((await download).suggestedFilename()).toBe('hal-project.html');
 await page.reload();await openArtifact();await expect(page.locator('#sourcecode')).toHaveValue(original);
});
test('contradictory observations invalidate prediction',async({page})=>{
 await page.goto(root+'/laboratory.html');await page.locator('#cogform button').click();
 await expect(page.locator('#cogstats')).toContainText('complete',{timeout:30000});
 await page.locator('#predictCog button').click();await expect(page.locator('#cogprediction')).toContainText('36');
 await page.locator('#observations').fill('0:1 0:2');await expect(page.locator('#cogprediction')).toBeEmpty();
 await page.locator('#cogform button').click();await expect(page.locator('#cogresult')).toContainText('Conflicting observations');
});
