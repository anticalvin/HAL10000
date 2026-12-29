import {createHash} from 'node:crypto';
import {copyFile,mkdir,readFile,lstat,writeFile} from 'node:fs/promises';
import {dirname,join,resolve} from 'node:path';
import {pathToFileURL} from 'node:url';

const SOURCE = ['index.html','stream.html','gemma-test.html','laboratory.html','creative.html','nano.html','n0ise-vector.js','knowledge/hal.json'];
// Only deliberately public entry points. Do not copy research, credentials, or all root scripts.
const MODULES = ['source-grounding.mjs','hal-tools.mjs','image-direction.mjs','image-sdxs.mjs','hal-code.mjs','hal-engine-identity.mjs','hal-nano-config.mjs','hal-nano-worker.mjs','hal-nano-session.mjs','hal-nano-ui.mjs'];
const WASM = ['hal-compute.wasm','vendor/wllama/wasm/wllama.wasm'];
const GENERATED = ['vendor/wllama/index.js','vendor/wllama/LICENSE.txt','vendor/webllm/index.js','vendor/webllm/LICENSE.txt',...WASM];
const MARKER = 'hal-release.json';
const sha = bytes => createHash('sha256').update(bytes).digest('hex');
const checkRevision = revision => {
  if (!/^[0-9a-f]{40}$/.test(revision || '')) throw Error('Expected the checked-out 40-character Git commit.');
};
async function hasFile(root,path){
  try { return (await lstat(join(root,path))).isFile(); }
  catch(error){if(error.code === 'ENOENT')return false; throw error;}
}
async function nonEmpty(root,path){
  if(!await hasFile(root,path))throw Error(`Missing release file: ${path}`);
  const bytes = await readFile(join(root,path));
  if(!bytes.length)throw Error(`Empty release file: ${path}`);
  return bytes;
}

export async function stageRelease(source,site,revision){
  checkRevision(revision);
  await mkdir(site,{recursive:true});
  const original = await nonEmpty(source,'index.html');
  let stamps = 0;
  const stamped = original.toString('utf8').replace(/<span>HAL \/ (\d+)<\/span>/g,(_,version)=>{
    stamps++;return `<span title="Build ${revision.slice(0,7)}">HAL / ${version}</span>`;
  });
  if(stamps!==1)throw Error('Expected one HAL build label in index.html.');
  const entries = [...SOURCE];
  // Staging can run against older checkouts. A newly shipped module, or an entry
  // point referencing one, is no longer optional and must be present in the artifact.
  const sourceEntries = await Promise.all(SOURCE.filter(p=>/\.(?:html|js)$/.test(p)).map(p=>nonEmpty(source,p)));
  const shipped = new Map();
  for(const path of MODULES)if(await hasFile(source,path))shipped.set(path,await nonEmpty(source,path));
  const entryText = [...sourceEntries,...shipped.values()].join('\n');
  for(const path of MODULES)if(shipped.has(path)||entryText.includes(path))entries.push(path);
  for(const path of entries){
    await nonEmpty(source,path);await mkdir(dirname(join(site,path)),{recursive:true});
    if(path==='index.html')await writeFile(join(site,path),stamped);
    else await copyFile(join(source,path),join(site,path));
  }
  await writeFile(join(site,'.nojekyll'),'');
  const files = {};
  for(const path of [...entries,...GENERATED].sort()){
    const bytes = await nonEmpty(site,path);
    if(WASM.includes(path)&&!WebAssembly.validate(bytes))throw Error(`Invalid WebAssembly in release file: ${path}`);
    files[path] = {bytes:bytes.length,sha256:sha(bytes)};
  }
  const manifest = {revision,sourceIndexSha256:sha(original),files};
  await writeFile(join(site,MARKER),JSON.stringify(manifest,null,2)+'\n');
  return manifest;
}

function checkPublicURL(url){
  const base = new URL(url);
  if(base.username||base.password||base.search||base.hash)throw Error('Use a public Pages base URL without credentials, query, or fragment.');
  if(base.protocol!=='https:'&&!(base.protocol==='http:'&&['127.0.0.1','localhost','[::1]'].includes(base.hostname)))throw Error('Public Pages verification requires HTTPS.');
  if(!base.pathname.endsWith('/'))base.pathname+='/';
  return base;
}
const contentType = path => path.endsWith('.wasm') ? /^application\/wasm\b/i
  : path.endsWith('.js')||path.endsWith('.mjs') ? /^(?:text|application)\/(?:x-)?(?:javascript|ecmascript)\b/i
    : path.endsWith('.json') ? /^application\/json\b/i : path.endsWith('.txt') ? /^text\/plain\b/i : /^text\/html\b/i;
async function get(base,path){
  // Fetch the ordinary browser URL, not a query-string variant which might be
  // fresh while the app's normal URL is still stale. No network credentials.
  const result = await fetch(new URL(path,base),{cache:'no-store',redirect:'error',signal:AbortSignal.timeout(12000)});
  if(!result.ok)throw Error(`${path||'/'}: HTTP ${result.status}`);
  const mime = result.headers.get('content-type') || '';
  if(!contentType(path).test(mime))throw Error(`${path||'/'}: unexpected MIME type (${mime||'none'})`);
  return Buffer.from(await result.arrayBuffer());
}
function matchBytes(path,actual,expected){
  if(actual.length!==expected.bytes||sha(actual)!==expected.sha256)throw Error(`${path||'/'} bytes differ from the staged Pages artifact`);
}

export async function verifyPublished(site,url,{attempts=20,delayMs=12000,log=console.log}={}){
  if(!Number.isInteger(attempts)||attempts<1||attempts>60)throw Error('Attempts must be between 1 and 60.');
  const base = checkPublicURL(url);
  const local = await nonEmpty(site,MARKER);
  const expected = JSON.parse(local.toString('utf8'));
  checkRevision(expected.revision);
  // Targets come only from the local artifact, never from whichever file the network returns.
  const targets=['',...SOURCE,...MODULES.filter(p=>Object.hasOwn(expected.files,p)),...GENERATED];
  let last;
  for(let i=1;i<=attempts;i++){
    try{
      const marker = await get(base,MARKER);
      const deployed = JSON.parse(marker.toString('utf8'));
      if(deployed.revision!==expected.revision)throw Error(`public marker is ${deployed.revision||'unknown'}, expected ${expected.revision}`);
      matchBytes(MARKER,marker,{bytes:local.length,sha256:sha(local)});
      const outcomes=await Promise.allSettled(targets.map(async path=>{
        const descriptor=expected.files[path||'index.html'];
        if(!descriptor)throw Error(`Missing staged descriptor for ${path||'/'}`);
        matchBytes(path,await get(base,path),descriptor);
      }));
      const failures=outcomes.filter(r=>r.status==='rejected').map(r=>r.reason.message);
      if(failures.length)throw Error(failures.join('; '));
      return {base:base.href,revision:expected.revision,checked:targets.length+1};
    }catch(error){
      last=error;log(`Pages check ${i}/${attempts}: ${error.message}`);
      if(i<attempts)await new Promise(resolve=>setTimeout(resolve,delayMs));
    }
  }
  let diagnosis='';
  try{
    if(sha(await get(base,'index.html'))===expected.sourceIndexSha256)diagnosis=' The public index is byte-identical to the unstamped source, not the staged release.';
  }catch{}
  throw Error(`Public Pages release ${expected.revision.slice(0,7)} is not verified at ${base.href}: ${last.message}.${diagnosis} Check the repository’s Pages deployment source (GitHub Actions), deployment URL, and propagation; this check did not change settings.`);
}

async function main(mode,...args){
  if(mode==='stage'&&args.length===3){
    const {revision,files}=await stageRelease(...args);
    console.log(`Staged ${Object.keys(files).length} verified HAL runtime files for ${revision}.`);
  }else if(mode==='live'&&args.length===2){
    const proof=await verifyPublished(...args,{attempts:Number(process.env.HAL_PAGES_CHECK_ATTEMPTS ?? 20)});
    console.log(`Verified ${proof.checked} public resources for ${proof.revision} at ${proof.base}.`);
  }else throw Error('Usage: node tools/hal-pages-release.mjs stage <repo> <site> <commit> | live <site> <public-URL>');
}
if(process.argv[1]&&pathToFileURL(resolve(process.argv[1])).href===import.meta.url){
  main(...process.argv.slice(2)).catch(error=>{console.error(error.message);process.exitCode=1;});
}
