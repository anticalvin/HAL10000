import {PROFILES,PROBES,modelReceipt} from './hal-nano-config.mjs';
import {NanoSession} from './hal-nano-session.mjs';
const el=id=>document.getElementById(id),profile=el('profile'),answer=el('answer'),status=el('status');
let supported=Boolean(navigator.gpu),epoch=0,probing=false;
const session=new NanoSession(()=>new Worker(new URL('./hal-nano-worker.mjs',import.meta.url),{type:'module'}),m=>{
 if(m.type==='state'){sync();return;}
 if(m.type==='progress'){status.textContent=m.text;el('progress').hidden=false;el('progress').value=Math.max(0,Math.min(1,Number(m.fraction)||0));}
 if(m.type==='token')answer.textContent+=m.text;
});
function sync(){
 const state=session.state,ready=state==='ready'&&!probing;
 el('load').disabled=!['idle','failed'].includes(state)||(profile.value==='gpu'&&!supported);
 profile.disabled=!['idle','failed'].includes(state);
 el('unload').disabled=['idle','failed'].includes(state);
 el('send').disabled=!ready;el('probe').disabled=!ready;
 el('clear').disabled=probing||state==='generating';
}
function describe(){
 const p=PROFILES[profile.value];
 el('requirements').textContent='Model weights: '+Math.ceil(p.weightsBytes/1e6)+' MB (plus tokenizer and runtime). '+(profile.value==='gpu'?'Upstream WebLLM estimate ~1.06 GB VRAM at its standard profile; actual Nano allocation is not yet measured.':'Single-thread CPU, reduced context. Full memory use is device-dependent.');
 el('receipt').textContent=JSON.stringify(modelReceipt(profile.value),null,2);sync();
}
if(!supported)profile.value='cpu';
el('support').textContent=supported?'WebGPU API detected. Adapter availability is checked before download.':'No WebGPU API detected. CPU compatibility is available to try.';
profile.onchange=describe;describe();
el('load').onclick=async()=>{
 const token=++epoch;status.textContent='Preparing local runtime…';el('progress').hidden=true;el('metrics').textContent='';
 try{const result=await session.load(profile.value);if(token!==epoch)return;status.textContent='Loaded locally in '+result.seconds.toFixed(1)+' seconds.';el('receipt').textContent=JSON.stringify(result.receipt,null,2);}
 catch(e){if(token===epoch)status.textContent='Load failed: '+e.message;}
 finally{if(token===epoch){el('progress').hidden=true;sync();}}
};
el('unload').onclick=()=>{epoch++;probing=false;session.unload();status.textContent='Unloaded. No active inference worker.';el('progress').hidden=true;sync();};
async function ask(prompt,token){
 answer.textContent='';el('copy').disabled=true;
 const res=await session.ask(prompt);
 if(token!==epoch)return null;
 answer.textContent=res.text;el('copy').disabled=false;
 el('metrics').textContent='Generation '+res.seconds.toFixed(1)+' s'+(res.first===null?'':' · first text '+res.first.toFixed(1)+' s')+(res.usage?.completion_tokens?' · '+res.usage.completion_tokens+' tokens':'');
 return res;
}
el('chat').onsubmit=async e=>{
 e.preventDefault();if(session.state!=='ready'||probing)return;
 const token=++epoch;status.textContent='Generating locally…';
 try{await ask(el('prompt').value,token);if(token===epoch)status.textContent='Finished. Verify the answer yourself.';}
 catch(err){if(token===epoch)status.textContent='Request failed: '+err.message;}
 finally{if(token===epoch)sync();}
};
el('clear').onclick=()=>{el('prompt').value='';answer.textContent='Your response will appear here.';el('copy').disabled=true;el('metrics').textContent='';};
el('copy').onclick=async()=>{try{await navigator.clipboard.writeText(answer.textContent);status.textContent='Response copied.';}catch{status.textContent='Clipboard unavailable. Select and copy the text manually.';}};
el('probe').onclick=async()=>{
 if(session.state!=='ready'||probing)return;
 probing=true; const token=++epoch;el('results').replaceChildren();sync();
 try{for(const item of PROBES){
  status.textContent='Running '+item.id+' check…';
  const result=await ask(item.prompt,token);if(!result||token!==epoch)return;
  const li=document.createElement('li'),pre=document.createElement('pre'),p=document.createElement('p');
  li.textContent=item.id;pre.textContent=result.text;p.textContent='Manual scoring: '+item.check;li.append(pre,p);el('results').append(li);
 }if(token===epoch)status.textContent='Four responses collected. Review against the stated checks; this is not a safety or quality certification.';}
 catch(err){if(token===epoch)status.textContent='Probe failed: '+err.message;}
 finally{if(token===epoch){probing=false;sync();}}
};
