import test from 'node:test';
import assert from 'node:assert/strict';
import {BASE,PROFILES,LIMITS,modelURL,requestFor,harnessRequest,fitTokens,nanoProfile,modelReceipt,PROBES} from '../hal-nano-config.mjs';
import {NanoSession} from '../hal-nano-session.mjs';
class FakeWorker {
 messages=[]; terminated=false;
 postMessage(m){this.messages.push(m);}
 terminate(){this.terminated=true;}
 reply(type,extra={}){this.onmessage({data:{id:this.messages.at(-1).id,type,...extra}});}
}
test('both packages are immutable upstream coding weights; memory limits and provenance are explicit',()=>{
 assert.equal(BASE.license,'Apache-2.0');
 for(const [key,p] of Object.entries(PROFILES)){
  assert.match(p.revision,/^[a-f0-9]{40}$/);assert.ok(modelURL(p).includes('/resolve/'+p.revision+'/'));
  assert.equal(modelReceipt(key).training,'Upstream weights; no HAL fine-tuning');
  assert.ok(p.weightsBytes<500e6);
 }
 assert.equal(LIMITS.context,1024);assert.match(PROFILES.gpu.library,/031aa891fe09882276f106a580f29161fc1968e2/);
 assert.throws(()=>requestFor(''),/Enter/);assert.throws(()=>requestFor('🙂'.repeat(500)),/shorter/);
 assert.equal(requestFor('test').max_tokens,192);assert.equal(PROBES.length,4);
});
test('warm worker is reused, only one operation at a time and stale replies are ignored',async()=>{
 const w=new FakeWorker(),events=[];const s=new NanoSession(()=>w,m=>events.push(m));
 const l=s.load('cpu');assert.equal(s.state,'loading');
 await assert.rejects(s.ask('hello'),/not ready/);w.reply('ready');await l;
 const first=s.ask('first');await assert.rejects(s.ask('second'),/not ready/);w.reply('token',{text:'A'});w.reply('answer',{text:'A'});assert.equal((await first).text,'A');
 const second=s.ask('second');w.onmessage({data:{id:2,type:'answer',text:'wrong'}});assert.equal(s.state,'generating');
 w.reply('answer',{text:'B'});assert.equal((await second).text,'B');assert.equal(w.messages.length,3);assert.equal(s.state,'ready');
 assert.equal(events.filter(e=>e.type==='token').length,1);
});
test('cancel, error, retry and stale worker cannot publish',async()=>{
 const workers=[];const session=new NanoSession(()=>{let w=new FakeWorker();workers.push(w);return w;});
 const load=session.load('gpu');session.unload();await assert.rejects(load,/Cancelled/);assert.ok(workers[0].terminated);
 const retry=session.load('cpu');workers[0].reply('ready');assert.equal(session.state,'loading');workers[1].reply('error',{message:'out of memory'});await assert.rejects(retry,/out of memory/);assert.ok(workers[1].terminated);assert.equal(session.state,'failed');
 const third=session.load('cpu');workers[2].reply('ready');await third;const ask=session.ask('A');session.unload();await assert.rejects(ask,/Cancelled/);assert.equal(session.state,'idle');
});

test('harness keeps current request and evidence; only old dialogue can be removed',async()=>{
 const system={role:'system',content:'Safe instruction and numbered source [1].'},user={role:'user',content:'Answer from [1].'};
 const input={messages:[system,{role:'user',content:'old'},{role:'assistant',content:'older reply'},user],voice:true};
 const r=harnessRequest(input);assert.deepEqual(r.messages,input.messages);assert.equal(r.max_tokens,96);
 assert.equal(nanoProfile('hal-nano-cpu'),'cpu');assert.equal(nanoProfile('unknown'),null);
 const tooLong={messages:[{role:'system',content:'x'.repeat(3900)},user]};
 assert.throws(()=>harnessRequest(tooLong),/evidence was not silently truncated/);
 const longHistory={...r,messages:[system,{role:'user',content:'x'.repeat(700)},{role:'assistant',content:'y'.repeat(300)},user]};
 const f=await fitTokens(longHistory,async t=>Array(t.length));assert.deepEqual(f.messages,[system,user]);assert.equal(f.max_tokens,96);
 await assert.rejects(fitTokens({messages:[{role:'system',content:'x'.repeat(990)},user],max_tokens:192},async t=>Array(t.length)),/token limit/);
});
