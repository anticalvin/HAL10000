import assert from 'node:assert/strict';
import {test} from 'node:test';
import {sourceRequest,sourceRows,groundedCapital,blocksOnlineSearch} from '../source-grounding.mjs';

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

test('explicit local-only requests win without matching ordinary talk about the web',()=>{
 assert.equal(blocksOnlineSearch('Compare the two designs I described without searching the web'),true);
 assert.equal(blocksOnlineSearch("Don't use online sources for this answer."),true);
 assert.equal(blocksOnlineSearch('Keep this offline.'),true);
 assert.equal(blocksOnlineSearch('What is a web search?'),false);
 assert.equal(blocksOnlineSearch('Look up the two designs on Wikipedia.'),false);
});
