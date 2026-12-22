import assert from 'node:assert/strict';
import test from 'node:test';
import {main,preflight} from '../research/profile-preflight.mjs';

const id='qwen3-optimized-browser-trial';
test('inventory and incomplete checks do not start downloads or claim runtime proof',()=>{
  const inventory=JSON.parse(main([]));
  assert.equal(inventory.length,5);
  for(const p of inventory){
    assert.equal(p.downloadStarted,false);
    assert.equal(p.runtimeVerifiedByThisCommand,false);
    assert.equal(p.metadataPreflightPassed,false);
    assert.match(p.revision,/^[a-f0-9]{40}$/);
  }
});
test('counts both Qwen ONNX files and checks the declared capability and budget',()=>{
  const p=preflight(id,{backend:'browser-webgpu',graphBudget:355513264,optIn:true});
  assert.equal(p.graphBytes,355513265);
  assert.equal(p.files.length,2);
  assert(p.files.every(x=>x.url.includes('/resolve/'+p.revision+'/')));
  assert.deepEqual(p.preconditions,[
    'Required declared feature: shader-f16',
    'Provide a graph byte budget of at least 355513265; actual download/memory may be higher',
  ]);
  const ready=preflight(id,{backend:'browser-webgpu',features:['shader-f16'],graphBudget:355513265,optIn:true});
  assert.equal(ready.metadataPreflightPassed,true);
  assert.equal(ready.runtimeVerifiedByThisCommand,false);
  assert.equal(ready.downloadStarted,false);
});
test('native GGUF is not marked compatible with the existing browser ONNX worker',()=>{
  const p=preflight('qwen35-gguf-native-research',{backend:'browser-webgpu',graphBudget:600000000,optIn:true});
  assert.equal(p.metadataPreflightPassed,false);
  assert.deepEqual(p.preconditions,['Expected backend: native-llama']);
});
test('rejects unknown profiles and malformed budget input',()=>{
  assert.throws(()=>main(['--profile','unknown']),/Unknown profile/);
  assert.throws(()=>main(['--profile',id,'--graph-budget=-1']),/byte count/);
});
