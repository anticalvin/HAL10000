// node --test tests/fusing-policy.test.mjs
import assert from 'node:assert/strict';
import {readFile} from 'node:fs/promises';
import test from 'node:test';

const html=await readFile(new URL('../index.html',import.meta.url),'utf8');
const policy=html.split('// BEGIN HAL warm candidate policy\n')[1]?.split('// END HAL warm candidate policy')[0];
assert.ok(policy,'test the same policy embedded by the Pages and native clients');
const {warmRequirements,warmFailure,warmDecision,warmRepair}=await import('data:text/javascript;base64,'+Buffer.from(policy+'\nexport {warmRequirements,warmFailure,warmDecision,warmRepair};').toString('base64'));
const mk=(q,rows=0,calc)=>({checks:warmRequirements(q,rows,calc),passes:1,started:0});
test('clean ordinary answers and honest uncertainty stay one-pass',()=>{
  const t=mk('Suggest a way to organize sketches.');
  assert.deepEqual(warmDecision(t,'Use folders named by project.',1),{issue:'',retry:false,passes:1});
  assert.equal(warmFailure('I don’t know.',t.checks),'');
  // This is an intentional literal response, not an objectively incomplete frame.
  assert.equal(warmFailure('Examples:',t.checks),'');
  assert.equal(warmRequirements('How does valid JSON differ from YAML?').json,'');
  assert.equal(warmRequirements('How does HAL work with sources when offline?',2).cited,false);
});
test('empty, placeholder and shape-invalid output only get one retry within the original time window',()=>{
  for(const a of ['', 'No output.', '[empty]', 'undefined']){
    const t=mk('Describe a color.');
    assert.equal(warmDecision(t,a,100).retry,true);
    assert.equal(warmDecision(t,a,70000).retry,false);
    assert.equal(warmDecision({...t,passes:2},a,100).retry,false);
  }
  const t=mk('Return only a JSON object with a label.');
  assert.deepEqual(warmDecision(t,'{"label":',100),{issue:'json',retry:true,passes:1});
  assert.equal(warmDecision({...t,passes:2},'{"label":"oak"}',100).issue,'');
  assert.equal(warmFailure('[{"label":"oak"}]',t.checks),'json');
  assert.equal(warmFailure('Here is JSON: {"label":"oak"}',t.checks),'json');
  assert.equal(warmFailure('null',mk('Return raw JSON.').checks),'');
  assert.equal(warmFailure('[39,85]',mk('Return only JSON array.').checks),'');
});
test('number mismatch is checkable only with an independent result',()=>{
  const t=mk('Reply with one number: 18 * 19',0,q=>{assert.equal(q,'18 * 19');return {result:'342'};});
  assert.equal(warmFailure('341',t.checks),'number');
  assert.equal(warmFailure('The result is 342',t.checks),'number');
  assert.equal(warmFailure('3.42e2',t.checks),'');
  assert.match(warmRepair('number',t.checks),/calculator verified 342/);
  assert.equal(warmFailure('I cannot tell.',mk('Reply with one number: how many people were there?').checks),'');
});
test('source ordinals and requested citation presence are checkable, not factual truth',()=>{
  const t=mk('Explain this with citations.',2);
  assert.equal(warmFailure('According to the source, workshops started in 2022 [3].',t.checks),'citation-range');
  assert.equal(warmFailure('Workshops started in 2022.',t.checks),'citation-missing');
  assert.equal(warmFailure('I could not verify when they started.',t.checks),'');
  assert.equal(warmFailure('Snippet says workshops in 2022 [2].',t.checks),'');
  assert.equal(warmFailure('No usable outside evidence was found.',mk('Explain with citations.',0).checks),'');
  assert.equal(warmFailure('This purported source [1] was not supplied.',mk('Explain with citations.',0).checks),'citation-without-evidence');
  assert.equal(warmFailure('[8, 99]',mk('Return raw JSON.',2).checks),'');
});
