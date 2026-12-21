/* Offline CPU probe for two exports of the same HAL Core checkpoint.
   Supply already downloaded model files and a local @huggingface/transformers 3.5.2 installation.
   This does not run the browser, execute model-generated code, or contact a model service. */
import assert from 'node:assert/strict';
import {createHash} from 'node:crypto';
import {readFile, writeFile, stat} from 'node:fs/promises';
import {createReadStream} from 'node:fs';
import {resolve, sep} from 'node:path';
import {pathToFileURL} from 'node:url';
import {performance} from 'node:perf_hooks';

const [fixture, root, id, revision, dtype, output] = process.argv.slice(2);
assert.ok(fixture && root && id && revision && dtype && output, 'Usage: node research/run_core_local.mjs CASES MODELS_DIR MODEL_ID REVISION q4|q8 REPORT');
assert.match(id,/^[a-zA-Z\d._-]+\/[a-zA-Z\d._-]+$/);
assert.ok(id.split('/').every(x=>x!=='.'&&x!=='..'));
assert.match(revision,/^[0-9a-f]{40}$/,'Use the full public source revision');
const name={q4:'model_q4.onnx',q8:'model_quantized.onnx'}[dtype];
assert.ok(name,'Test an approved existing ONNX export (q4 or q8)');
const modelDir=resolve(root,id), graph=resolve(modelDir,'onnx',name);
const file=await stat(graph);
const sha256=async path=>{const h=createHash('sha256');for await(const c of createReadStream(path))h.update(c);return h.digest('hex')};
const fixtureBytes=await readFile(fixture);
const cases=fixtureBytes.toString('utf8').trim().split('\n').map(JSON.parse).filter(x=>x.family!=='route');
const hash=createHash('sha256').update(fixtureBytes).digest('hex');
const mod=process.env.HAL_TRANSFORMERS_MODULE;
const {env,AutoTokenizer,AutoModelForCausalLM}=await import(mod?pathToFileURL(resolve(mod)).href:'@huggingface/transformers');
env.allowRemoteModels=false;
env.allowLocalModels=true;
env.useBrowserCache=false;
env.useFSCache=false;
env.localModelPath=resolve(root)+sep;
const maxNew=32;
const init=performance.now();
const tokenizer=await AutoTokenizer.from_pretrained(id);
const model=await AutoModelForCausalLM.from_pretrained(id,{
  device:'cpu', dtype, session_options:{intraOpNumThreads:2,interOpNumThreads:1},
});
const load_ms=Math.round(performance.now()-init);
async function generate(messages,max_new_tokens=maxNew){
  const input=tokenizer.apply_chat_template(messages,{add_generation_prompt:true,tokenize:true,return_dict:true});
  const n=input.input_ids.dims[1];
  const start=performance.now();
  const out=await model.generate({...input,do_sample:false,max_new_tokens,use_cache:true});
  const ids=out.tolist()[0].slice(n);
  return {answer:tokenizer.decode(ids,{skip_special_tokens:true}).trim(),
    elapsed_ms:Number((performance.now()-start).toFixed(2)),input_tokens:n,output_tokens:ids.length};
}
try{
  await generate([{role:'user',content:'Reply with a short greeting.'}],3);
  const rows=[];
  for(const item of cases){
    rows.push({id:item.id,...await generate(item.turns)});
    process.stderr.write(dtype+' '+item.id+'\n');
  }
  const result={schema:'hal-quality-run/1',kind:'inference',fixture_sha256:hash,
    checkpoint:{id,revision,dtype,graph_sha256:await sha256(graph),bytes:file.size},
    runtime:{engine:'transformers.js',device:'CPU',node:process.version,intra_op_threads:2,max_new_tokens:maxNew,greedy:true},
    load_ms,results:rows,
  };
  await writeFile(output,JSON.stringify(result,null,2)+'\n',{flag:'wx'});
}finally{
  await model.dispose();
}
