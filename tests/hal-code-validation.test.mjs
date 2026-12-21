import test from 'node:test';
import assert from 'node:assert/strict';
import {inspectCodeArtifact} from '../hal-code.mjs';

test('structural code checks distinguish missing, dynamic and duplicate IDs, without executing scripts',()=>{
  function inspect(text,ids){return inspectCodeArtifact('<!doctype html>','html','Build a website',
    {parseHTML:()=>({ids,scripts:[{type:'',text,src:false}]}),parseJS:()=>{}});}
  const broken=inspect("const x=document.createElement('b'); const y=document.getElementById('value');",['other']);
  assert.equal(broken.state,'failed');assert.equal(broken.check,'elements');assert.match(broken.detail,/#value/);
  assert.equal(inspect("const x=document.createElement('b'); x.id='value'; document.getElementById('value');",[]).state,'syntax');
  assert.equal(inspect('',['value','value']).state,'failed');
  assert.equal(inspectCodeArtifact('function f(){}','js','Write a function in Rust').check,'language');
  assert.equal(inspectCodeArtifact('function {','js').check,'syntax');
});
