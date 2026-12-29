import test from 'node:test';
import assert from 'node:assert/strict';
import {createServer} from 'node:http';
import {mkdtemp,mkdir,readFile,rm,writeFile} from 'node:fs/promises';
import {dirname,join} from 'node:path';
import {tmpdir} from 'node:os';
import {stageRelease,verifyPublished} from './hal-pages-release.mjs';

const rev='1'.repeat(40), old='2'.repeat(40), wasm=Buffer.from([0,97,115,109,1,0,0,0]);
const html='<span>HAL / 184</span><script type="module">import "./source-grounding.mjs"; import "./hal-engine-identity.mjs"; import "./image-sdxs.mjs";</script>';
const sourceFiles={
  'index.html':html,'stream.html':'<h1>STREAM</h1>','gemma-test.html':'<h1>Gemma</h1>',
  'laboratory.html':'<h1>Lab</h1>','creative.html':'<h1>Creative</h1>','nano.html':'<script type="module" src="./hal-nano-ui.mjs"></script>',
  'n0ise-vector.js':'export const draw = true;','knowledge/hal.json':'{}',
  'source-grounding.mjs':'import "./hal-tools.mjs";','hal-tools.mjs':'export const tool = true;',
  'image-direction.mjs':'export const image = true;','image-sdxs.mjs':'export const sdxs = true;','hal-code.mjs':'export const code = true;',
  'hal-engine-identity.mjs':'export const provenance = true;',
  'hal-nano-config.mjs':'export const data = {};','hal-nano-worker.mjs':'export const worker = true;',
  'hal-nano-session.mjs':'export const session = true;','hal-nano-ui.mjs':'import "./hal-nano-config.mjs"; import "./hal-nano-worker.mjs"; import "./hal-nano-session.mjs";'
};
const runtime={'vendor/wllama/index.js':'export const Wllama = true;','vendor/wllama/wasm/wllama.wasm':wasm,'hal-compute.wasm':wasm,'vendor/webllm/index.js':'export const MLCEngine = true;','vendor/webllm/LICENSE.txt':'Apache 2.0','vendor/wllama/LICENSE.txt':'MIT'};
async function put(root,path,bytes){await mkdir(dirname(join(root,path)),{recursive:true});await writeFile(join(root,path),bytes);}
async function fixture(t){
  const root=await mkdtemp(join(tmpdir(),'hal-pages-proof-'));
  t.after(()=>rm(root,{recursive:true,force:true}));
  const source=join(root,'source'),site=join(root,'site');
  for(const [path,bytes] of Object.entries(sourceFiles))await put(source,path,bytes);
  for(const [path,bytes] of Object.entries(runtime))await put(site,path,bytes);
  return {source,site};
}
const mime=path=>path.endsWith('.wasm')?'application/wasm':/\.m?js$/.test(path)?'text/javascript':path.endsWith('.json')?'application/json':path.endsWith('.txt')?'text/plain':'text/html';
async function publicSite(t,site,respond=()=>null){
  const files={};
  for(const path of ['index.html',...Object.keys(sourceFiles).slice(1),...Object.keys(runtime),'hal-release.json'])files[path]=await readFile(join(site,path));
  const seen=[];
  const server=createServer((request,response)=>{
    const path=new URL(request.url,'http://fixture').pathname.replace(/^\/HAL10000\//,'')||'index.html';
    seen.push(request.url);
    const override=respond(path);
    if(override){response.writeHead(override.status,{'content-type':override.type||mime(path)});response.end(override.body||'');return;}
    if(!Object.hasOwn(files,path)){response.writeHead(404);response.end();return;}
    response.writeHead(200,{'content-type':mime(path)});response.end(files[path]);
  });
  await new Promise(ok=>server.listen(0,'127.0.0.1',ok));
  t.after(()=>new Promise(ok=>{server.close(ok);server.closeAllConnections();}));
  return {base:`http://127.0.0.1:${server.address().port}/HAL10000/`,seen};
}
const once={attempts:1,delayMs:0,log:()=>{}};

test('staging keeps source untouched, stamps Pages, includes the exact vendor paths and newly public modules',async t=>{
  const {source,site}=await fixture(t);
  const m=await stageRelease(source,site,rev);
  assert.equal(m.revision,rev);
  assert.equal(await readFile(join(source,'index.html'),'utf8'),html);
  assert.match(await readFile(join(site,'index.html'),'utf8'),/title="Build 1111111">HAL \/ 184/);
  assert.equal(await readFile(join(site,'.nojekyll'),'utf8'),'');
  assert.deepEqual(Object.keys(m.files),[...Object.keys(sourceFiles),...Object.keys(runtime)].sort());
  assert.deepEqual(await readFile(join(site,'vendor/wllama/wasm/wllama.wasm')),wasm);
});

test('before adding features, no unreferenced module is required; a referenced missing module fails',async t=>{
  const {source,site}=await fixture(t);
  await rm(join(source,'hal-code.mjs'));
  const m=await stageRelease(source,site,rev);assert.ok(!Object.hasOwn(m.files,'hal-code.mjs'));
  await put(source,'hal-tools.mjs','import "./hal-code.mjs";');
  await assert.rejects(stageRelease(source,site,rev),/Missing release file: hal-code\.mjs/);
});

test('staging refuses a missing Wllama runtime or invalid generated WASM',async t=>{
  const {source,site}=await fixture(t);
  await rm(join(site,'vendor/wllama/wasm/wllama.wasm'));
  await assert.rejects(stageRelease(source,site,rev),/Missing release file: vendor\/wllama\/wasm\/wllama\.wasm/);
  await put(site,'vendor/wllama/wasm/wllama.wasm',wasm);await put(site,'hal-compute.wasm','not wasm');
  await assert.rejects(stageRelease(source,site,rev),/Invalid WebAssembly in release file: hal-compute\.wasm/);
});

test('published check retries an old marker and verifies the normal root plus generated files',async t=>{
  const {source,site}=await fixture(t);
  const manifest=await stageRelease(source,site,rev);
  let first=true;
  const {base,seen}=await publicSite(t,site,path=>{
    if(path==='hal-release.json'&&first){first=false;return {status:200,body:JSON.stringify({...manifest,revision:old})};}
  });
  const proof=await verifyPublished(site,base,{...once,attempts:2});
  assert.deepEqual(proof,{base,revision:rev,checked:Object.keys(manifest.files).length+2});
  for(const path of ['','index.html','hal-compute.wasm','vendor/wllama/index.js','vendor/wllama/wasm/wllama.wasm','source-grounding.mjs','hal-tools.mjs','image-direction.mjs','image-sdxs.mjs','hal-code.mjs','hal-engine-identity.mjs'])assert.ok(seen.includes('/HAL10000/'+path),path);
  assert.ok(seen.every(path=>!path.includes('?')));
});

test('source-only Pages content is rejected even if the public index is HTTP 200',async t=>{
  const {source,site}=await fixture(t);await stageRelease(source,site,rev);
  const {base}=await publicSite(t,site,path=>path==='hal-release.json'?{status:404}:path==='index.html'?{status:200,body:html}:null);
  await assert.rejects(verifyPublished(site,base,once),/hal-release\.json: HTTP 404.*byte-identical to the unstamped source/);
});

test('a matching commit marker does not hide a 404, wrong MIME, or stale public runtime bytes',async t=>{
  const {source,site}=await fixture(t);await stageRelease(source,site,rev);
  const {base}=await publicSite(t,site,path=>({
    'vendor/wllama/index.js':{status:404},
    'vendor/wllama/wasm/wllama.wasm':{status:200,type:'text/html',body:'<html>Fallback</html>'},
    'hal-compute.wasm':{status:200,body:Buffer.from([...wasm,0])}
  })[path]);
  await assert.rejects(verifyPublished(site,base,once),e=>/vendor\/wllama\/index\.js: HTTP 404/.test(e.message)&&/vendor\/wllama\/wasm\/wllama\.wasm: unexpected MIME type/.test(e.message)&&/hal-compute\.wasm bytes differ/.test(e.message));
});
