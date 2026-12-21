import assert from 'node:assert/strict';
import {test} from 'node:test';
import {sourceRequest,sourceRows,sourceReceipt,SOURCE_EXCERPT_LIMIT,groundedCapital,blocksOnlineSearch} from '../source-grounding.mjs';

const sa={title:'South Africa',text:'South Africa has three capital cities: Pretoria (administrative), Cape Town (legislative), and Bloemfontein (judicial).',url:'https://en.wikipedia.org/wiki/South_Africa'};

test('quoting actual evidence is not a fixture-country lookup',()=>{
 const req=sourceRequest("What's France's capital? Cite your sources.");
 const result=groundedCapital(req,[{title:'France',text:'The capital and largest city is Paris.',url:'https://en.wikipedia.org/wiki/France'}]);
 assert.equal(result.status,'verified');
 assert.match(result.text,/Paris/);
 assert.equal(result.rows[0].title,'France');
});

test('capital counts require a complete supporting statement',()=>{
 const req=sourceRequest('What are the three capital cities of South Africa? Cite your sources.');
 assert.equal(req.count,3);
 const result=groundedCapital(req,[sa]);
 assert.equal(result.status,'verified');
 assert.match(result.text,/Pretoria .*Cape Town .*Bloemfontein/);
 for(const text of ['Pretoria is the administrative capital.','It has three capitals: Pretoria and Cape Town.','The capital markets of South Africa use local exchanges.']){
  const fail=groundedCapital(req,[{...sa,text}]);
  assert.equal(fail.status,'insufficient');
  assert.deepEqual(fail.rows,[]);
 }
});

test('same conversation can reuse a specific source role without filling missing roles',()=>{
 const ctx={subject:'South Africa',query:'South Africa',rows:[sa],wikipediaOnly:true};
 const req=sourceRequest('Which is the legislative capital?',ctx);
 assert.equal(req.reuse,true);
 assert.equal(groundedCapital(req,req.rows).text,'Legislative capital: Cape Town. [1]');
 const partial=groundedCapital(req,[{...sa,text:'Pretoria is the administrative capital.'}]);
 assert.equal(partial.status,'insufficient');
 assert.equal(sourceRequest('Which one is legislative?').kind,'clarify');
});

test('only supported canonical-source records can back capitals',()=>{
 const req=sourceRequest('South Africa capitals with citations');
 for(const url of ['ftp://en.wikipedia.org/wiki/South_Africa','https://en.wikipedia.org.example.com/wiki/South_Africa','https://someone@en.wikipedia.org/wiki/South_Africa']){
  assert.deepEqual(groundedCapital(req,[{...sa,url}]).rows,[]);
 }
 assert.equal(sourceRows([sa,{...sa,url:sa.url+'#capitals'}]).length,1);
 assert.deepEqual(groundedCapital(req,[{...sa,title:'Brazil'}]).rows,[]);
});

test('unanswered phrasing and ambiguous places do not invent evidence',()=>{
 const req=sourceRequest('Capital of Georgia with citations');
 const ans=groundedCapital(req,[
  {title:'Georgia (country)',text:'Tbilisi is the capital of Georgia.',url:'https://en.wikipedia.org/wiki/Georgia_(country)'},
  {title:'Georgia (U.S. state)',text:'Atlanta is the capital of Georgia.',url:'https://en.wikipedia.org/wiki/Georgia_(U.S._state)'}]);
 assert.equal(ans.status,'ambiguous');
 assert.deepEqual(ans.rows,[]);
});

test('a receipt contains only selected source text and the vetted source link',()=>{
 const claim=sa.text;
 const url=sa.url+'#Government';
 const row={title:'South\u202e Africa',text:'\u0000An unrelated introduction. '+claim,url,
  href:'https://example.test/extra',excerpt:'Not present in the source.',dataset:{src:'metadata'}};
 assert.deepEqual(sourceReceipt(row,[claim]),{title:'South Africa',text:claim,url});
 assert.equal(sourceReceipt(row,['Not present in the source.']),null);
 assert.equal(sourceReceipt(row,[]),null);
 const oversized='x'.repeat(SOURCE_EXCERPT_LIMIT+1);
 assert.equal(sourceReceipt({...sa,text:oversized},[oversized]),null);
 assert.equal(sourceRows([{...sa,url:'https://en.wikipedia.org:444/wiki/South_Africa'}],{wikipediaOnly:true}).length,0);
});

test('capital answers retain full context locally but expose only the exact receipt',()=>{
 const legislative='Cape Town, as the seat of Parliament, is the legislative capital.';
 const judicial='Bloemfontein is the judicial capital.';
 const context='An unrelated introduction. '+legislative+' '+judicial;
 const result=groundedCapital(sourceRequest('Legislative capital of South Africa with citations'),[{...sa,text:context}]);
 assert.equal(result.text,'Legislative capital: Cape Town. [1]');
 assert.equal(result.rows[0].text,legislative);
 assert.equal(result.contextRows[0].text,context);
});

test('unspecified names, unbounded passages and conflicting claims produce no citations',()=>{
 const role=sourceRequest('Legislative capital of South Africa with citations');
 for(const text of ['The legislative capital has many buildings.','The legislative capital is not named here.']){
  const result=groundedCapital(role,[{...sa,text}]);
  assert.equal(result.status,'insufficient');
  assert.deepEqual(result.rows,[]);
 }
 const contradiction=groundedCapital(role,[{...sa,text:'Cape Town is the legislative capital. Durban is the legislative capital.'}]);
 assert.equal(contradiction.status,'conflicting');
 assert.deepEqual(contradiction.rows,[]);
 const singular=groundedCapital(sourceRequest("What's France's capital? Cite your sources."),[
  {title:'France',url:'https://en.wikipedia.org/wiki/France',text:'Paris is the capital of France. Lyon is the capital of France.'}]);
 assert.equal(singular.status,'conflicting');
 assert.deepEqual(singular.rows,[]);
});

test('explicit local-only requests win without matching ordinary talk about the web',()=>{
 assert.equal(blocksOnlineSearch('Compare the two designs I described without searching the web'),true);
 assert.equal(blocksOnlineSearch("Don't use online sources for this answer."),true);
 assert.equal(blocksOnlineSearch('Keep this offline.'),true);
 assert.equal(blocksOnlineSearch('What is a web search?'),false);
 assert.equal(blocksOnlineSearch('Look up the two designs on Wikipedia.'),false);
});
