import test from 'node:test';
import assert from 'node:assert/strict';
import {readFileSync} from 'node:fs';
import {PROFILES} from '../hal-nano-config.mjs';

// Deliberately offline. These are source declarations, not remote files or inference.
const read = relative => readFileSync(new URL('../'+relative,import.meta.url),'utf8');
const catalog=JSON.parse(read('research/model-lineage.json'));
const pages=['index.html','laboratory.html','gemma-test.html','stream.html','creative.html','nano.html'];
const sourceFiles=[...pages,'hal-nano-config.mjs'];
const actual=Object.fromEntries(sourceFiles.map(file=>[file,read(file)]));
const sha=/^[a-f0-9]{40}$/;

function modelReferences(source){
  const found=new Map();
  function add(id,revision=null){
    if(found.has(id))assert.equal(found.get(id),revision??found.get(id),'Conflicting pins for '+id);
    if(revision||!found.has(id))found.set(id,revision);
  }
  // Match the known explicit browser loader shapes rather than every URL in the app.
  const repo='[A-Za-z0-9._-]+/[A-Za-z0-9._-]+';
  const select=source.match(/<select id="llmchoice">([\s\S]*?)<\/select>/)?.[1]||'';
  for(const m of select.matchAll(new RegExp('<option value="('+repo+')"','g')))add(m[1]);
  for(const m of source.matchAll(new RegExp("pipeline\\('(?:text-generation|image-to-image)','("+repo+")',\\{([^}]+)",'g'))){
    add(m[1],m[2].match(/revision:'([^']+)'/)?.[1]||null);
  }
  for(const m of source.matchAll(new RegExp("const id='("+repo+")',revision='([^']+)'",'g')))add(m[1],m[2]);
  for(const m of source.matchAll(new RegExp("loadModelFromHF\\(\\{repo:'("+repo+")',([^}]+)",'g')))add(m[1],m[2].match(/revision:'([^']+)'/)?.[1]||null);
  for(const m of source.matchAll(new RegExp('https://huggingface\\.co/('+repo+')/resolve/([^/]+)/','g')))add(m[1],m[2]==='main'?null:m[2]);
  for(const m of source.matchAll(/https:\/\/storage\.googleapis\.com\/mediapipe-models\/[^'\s"]+/g)){
    add(m[0],m[0].match(/\/(float16\/\d+)\//)[1]);
  }
  for(const m of source.matchAll(new RegExp("repo:'("+repo+")',revision:'([^']+)'" ,'g')))add(m[1],m[2]);
  return found;
}

function checkReferences(ledger,sources){
  const discovered=Object.fromEntries(sourceFiles.map(p=>[p,modelReferences(sources[p])]));
  const declared=Object.fromEntries(sourceFiles.map(p=>[p,new Map()]));
  for(const {artifact,sourceFiles} of ledger.models){
    for(const file of sourceFiles){
      assert.ok(Object.hasOwn(declared,file),'Unrecognized site source: '+file);
      assert.ok(!declared[file].has(artifact.id),'Duplicate declaration for '+artifact.id+' in '+file);
      declared[file].set(artifact.id,artifact.requestedRevision);
    }
  }
  for(const file of sourceFiles){
    for(const [id,pin] of discovered[file]){
      assert.ok(declared[file].has(id),'Undocumented model in '+file+': '+id);
      assert.equal(declared[file].get(id),pin,'Revision mismatch for '+id+' in '+file);
    }
    for(const id of declared[file].keys())assert.ok(discovered[file].has(id),'Declared model missing in '+file+': '+id);
  }
}

function checkNano(source,contract){
  const sizes=source.match(/const sizes=\{([^}]+)\};async function asset\(/)?.[1];
  assert.ok(sizes,'Missing NanoDiffuser downloader size table');
  const listed=Object.fromEntries([...sizes.matchAll(/'([^']+)':(\d+)/g)].map(([,k,v])=>[k,Number(v)]));
  const expected=Object.fromEntries(contract.assets.map(a=>[a.path,a.bytes]));
  assert.deepEqual(listed,expected);
  assert.equal(contract.assets.reduce((acc,a)=>acc+a.bytes,0),400_453_031);
  for(const a of contract.assets)assert.ok(a.upstreamLfsSha256===null||/^[a-f0-9]{64}$/.test(a.upstreamLfsSha256));
  const image=catalog.models.find(m=>m.id==='nanodiffuser');
  assert.equal(image.artifact.requestedRevision,contract.revision);
  assert.ok(source.includes('huggingface.co/utkucoban/NanoDiffuser/resolve/'+contract.revision+'/'));
  assert.ok(source.includes('Float32Array.of('+contract.timestep+')'));
  assert.ok(source.includes('canvas.width=canvas.height='+contract.nativeSize[0]));
  assert.ok(source.includes('new ort.Tensor(\'int32\',ids,[1,77])'));
  assert.ok(source.includes('fp16(latent,['+contract.latentShape.join(',')+'])'));
  assert.ok(source.includes(contract.sampleCoefficient+'*x'+contract.outputCoefficient+'*'));
}

test('each current hosted model entry names its upstream artifact and any actual pin',()=>{
  assert.equal(catalog.schema,'hal-model-lineage/1');
  assert.ok(sha.test(catalog.inspectedHalCommit));
  assert.deepEqual(catalog.siteEntrypoints,pages);
  assert.deepEqual(catalog.halTrainedArtifactsSelected,[]);
  assert.equal(new Set(catalog.models.map(m=>m.id)).size,catalog.models.length);
  for(const model of catalog.models){
    assert.equal(model.halTraining,'none-selected');
    assert.ok(model.upstreamBase&&model.runtime&&model.license.reported);
    assert.equal(new URL(model.license.reference).protocol,'https:');
    const {id,requestedRevision,observedHubRevision}=model.artifact;
    if(!id.startsWith('https://')){
      assert.ok(sha.test(observedHubRevision),'Missing observed Hub metadata for '+id);
      if(requestedRevision!==null)assert.equal(requestedRevision,observedHubRevision);
    }
  }
  checkReferences(catalog,actual);
  assert.match(actual['index.html'],/const fusionEngine='hal-fusing'/);
  assert.equal(catalog.wrapper.kind,'untrained-orchestration');
  const smol=id=>catalog.models.find(m=>m.id===id).artifact.id;
  assert.ok(actual['index.html'].includes("const core='"+smol(catalog.wrapper.models[0])+"', specialist='"+smol(catalog.wrapper.models[1])+"'"));
});
test('changing a model or its pinned revision requires updating lineage',()=>{
  const switched={...actual,'stream.html':actual['stream.html'].replace('ggml-org/gemma-3-270m-it-GGUF','other/not-in-lineage')};
  assert.throws(()=>checkReferences(catalog,switched),/Undocumented model/);
  const differentPin={...actual,'index.html':actual['index.html'].replace('2235ffd4576102ebe9c86fa0eb3e17281ab05c9a','0'.repeat(40))};
  assert.throws(()=>checkReferences(catalog,differentPin),/Revision mismatch/);
});
test('published NanoDiffuser size and inference contract is captured without downloading anything',()=>{
  checkNano(actual['index.html'],catalog.nanoDiffuserContract);
});

test('Nano runtime artifacts match lineage and both are selectable upstream models',()=>{
 for(const key of ['gpu','cpu']){
  const p=PROFILES[key],m=catalog.models.find(x=>x.id==='nano-'+key);
  assert.equal(m.artifact.id,p.repo);assert.equal(m.artifact.requestedRevision,p.revision);
  assert.equal(m.halTraining,'none-selected');
  assert.ok(actual['index.html'].includes('value="hal-nano-'+key+'"'));
 }
});
