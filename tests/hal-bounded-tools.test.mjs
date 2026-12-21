import test from 'node:test';
import assert from 'node:assert/strict';
import {createToolRunner,parseExecutiveAction} from '../hal-tools.mjs';

const allowed=()=>({allow:true});
const sample={prepare:s=>s,run:s=>({text:s+' result'})};
function rig(opts={}){
  const receipts=[];
  const runner=createToolRunner({adapters:{calculator:sample,clock:sample,kernel:sample,memory:sample,research:{prepare:s=>s,run:()=>({rows:[]})}},
    authorize:allowed,active:()=>true,record:r=>receipts.push(r),...opts});
  return {runner,receipts,turn:runner.open('demo','test chat')};
}

test('executive accepts exactly the existing delegated schemas and a bounded public query',()=>{
  assert.deepEqual(parseExecutiveAction('{"tool":"calculator","query":" 2+2 "}'),{tool:'calculator',query:'2+2'});
  assert.deepEqual(parseExecutiveAction('{"tool":"answer"}'),{tool:'answer'});
  for(const raw of ['{"tool":"answer","query":"extra"}','{"tool":"calculator","query":"2+2","extra":1}',
    '{"tool":"image","query":"a house"}','{"tool":"memory","query":"something"}','{"tool":"toString","query":"x"}',
    '{"tool":"research","query":""}','{"tool":"calculator","query":12}',JSON.stringify({tool:'research',query:'x'.repeat(181)})])
    assert.equal(parseExecutiveAction(raw),null,raw.slice(0,100));
});
test('bounded validation and explicit external refusal do not dispatch or expose inputs',async()=>{
  let dispatched=0;
  const {runner,receipts,turn}=rig({adapters:{calculator:{...sample,run:()=>{dispatched++;return {text:'ok'};}},research:sample},
    authorize:(_t,schema)=>schema.external?{allow:false,reason:'Public research not requested'}:allowed()});
  await assert.rejects(runner.invoke(turn,'calculator','x'.repeat(301)),{code:'invalid_arguments'});
  await assert.rejects(runner.invoke(turn,'constructor','demo'),{code:'unknown_tool'});
  await assert.rejects(runner.invoke(turn,'research','example topic'),{code:'denied'});
  assert.equal(dispatched,0);
  assert.equal(turn.calls,0);
  assert.ok(!JSON.stringify(receipts).includes('example topic'));
});
test('a turn cannot repeat a request or exceed six calls; time cap also blocks dispatch',async()=>{
  let tick=0;
  const {runner,turn,receipts}=rig({now:()=>tick});
  for(let i=0;i<6;i++)assert.equal((await runner.invoke(turn,'calculator',String(i))).text,i+' result');
  await assert.rejects(runner.invoke(turn,'calculator','new'),{code:'budget'});
  assert.equal(receipts.filter(r=>r.stage==='result').length,6);
  const next=runner.open('demo','same chat');
  await runner.invoke(next,'calculator','same');
  await assert.rejects(runner.invoke(next,'calculator',' SAME '),{code:'duplicate'});
  tick=90000;
  await assert.rejects(runner.invoke(next,'clock','new'),{code:'budget'});
});
test('adapter deadline aborts a stalled call and a second valid call works',async()=>{
  let signal;
  const {runner,turn,receipts}=rig({adapters:{calculator:{prepare:s=>s,run:(s,ctrl)=>{signal=ctrl;return s==='stall'?new Promise(()=>{}):{text:'12'};}}}});
  await assert.rejects(runner.invoke(turn,'calculator','stall'),{code:'timeout'});
  assert.equal(signal.aborted,true);
  assert.equal((await runner.invoke(turn,'calculator','ready')).text,'12');
  assert.deepEqual(receipts.map(r=>r.stage),['call','error','call','result']);
});
test('a new turn in the same chat cannot receive late output from the prior turn',async()=>{
  let late,view,entered;
  const began=new Promise(ok=>{entered=ok;});
  const {runner,turn,receipts}=rig({adapters:{calculator:{prepare:s=>s,run:(_s,signal)=>{
    view=signal;entered();return new Promise(resolve=>{late=resolve;});}}}});
  const old=runner.invoke(turn,'calculator','first');
  const failure=assert.rejects(old,{code:'cancelled'});
  await began;
  const next=runner.open('second','test chat');
  await failure;
  assert.equal(view.aborted,true);
  late({text:'old output'});
  await Promise.resolve();
  assert.equal(next.calls,0);
  assert.ok(!receipts.some(r=>r.stage==='result'));
});
test('a malformed adapter response cannot look like successful source evidence',async()=>{
  const {runner,turn,receipts}=rig({adapters:{research:{prepare:s=>s,run:()=>({rows:[{title:'Local path',text:'demo',url:'file:///demo'}]})}}});
  await assert.rejects(runner.invoke(turn,'research','demo'),{code:'invalid_result'});
  assert.equal(receipts.at(-1).code,'invalid_result');
});
