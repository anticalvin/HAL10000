// Browser HAL's existing read-only capabilities. No generic URLs, scripts or code execution.
const spec=(maxChars,ms,kind='text',external=false)=>Object.freeze({maxChars,ms,kind,external});
export const HAL_TOOL_SCHEMA=Object.freeze({
  calculator:spec(300,750),clock:spec(180,750),kernel:spec(240,750),
  memory:spec(1000,2500),research:spec(650,14000,'sources',true)
});
const executiveNames=Object.freeze(['calculator','clock','research']);
const limits=Object.freeze({calls:6,ms:90000,maxText:4500});
const asText=q=>typeof q==='string'&&!/[\u0000-\u0008\u000b\u000c\u000e-\u001f\u007f]/.test(q)?q.trim():'';
const failure=(code,message)=>Object.assign(new Error(message),{code});

export function parseExecutiveAction(raw){
  if(typeof raw!=='string'||raw.length>640)return null;
  const s=raw.trim(),fence=/^```(?:json)?\s*([\s\S]*?)\s*```$/i.exec(s);
  try {
    const a=JSON.parse(fence?fence[1]:s);
    if(!a||typeof a!=='object'||Array.isArray(a)||!Object.hasOwn(a,'tool'))return null;
    const keys=Object.keys(a);
    if(a.tool==='answer')return keys.length===1?{tool:'answer'}:null;
    if(keys.length!==2||!Object.hasOwn(a,'query')||!executiveNames.includes(a.tool)||typeof a.query!=='string'||a.query.length>180)return null;
    const query=asText(a.query);
    return query?{tool:a.tool,query}:null;
  } catch {return null;}
}

function checkedResult(raw,schema){
  if(schema.kind==='text'){
    if(typeof raw?.text!=='string')throw failure('invalid_result','The tool did not return text.');
    return {text:raw.text.slice(0,limits.maxText)};
  }
  if(!Array.isArray(raw?.rows))throw failure('invalid_result','The tool did not return source rows.');
  const rows=[];
  for(const row of raw.rows.slice(0,12)){
    if(typeof row?.title!=='string'||typeof row.text!=='string'||typeof row.url!=='string'||row.url.length>2048||!row.text.trim())continue;
    try{
      const u=new URL(row.url);
      if(!['http:','https:'].includes(u.protocol)||u.username||u.password)continue;
      rows.push({title:row.title.slice(0,240),text:row.text.slice(0,2000),url:u.href});
    }catch{}
  }
  if(raw.rows.length&&!rows.length)throw failure('invalid_result','No usable source rows were returned.');
  return {rows};
}

function awaitAbortable(run,signal){
  return new Promise((resolve,reject)=>{
    const abort=()=>reject(signal.reason);
    signal.addEventListener('abort',abort,{once:true});
    Promise.resolve().then(()=>{
      if(signal.aborted)throw signal.reason;
      return run(signal);
    }).then(resolve,reject).finally(()=>signal.removeEventListener('abort',abort));
  });
}

/** Adapters are supplied by the application, never by the model. */
export function createToolRunner({adapters,authorize,active,record=()=>{},now=()=>performance.now()}){
  let current=null;
  const owned=t=>!!t&&t===current&&!t.signal.aborted&&active(t);
  function end(t=current){
    if(!t)return;
    if(current===t)current=null;
    t.controller.abort(failure('cancelled','This tool turn is no longer active.'));
  }
  function open(objective,chat){
    end();
    const controller=new AbortController();
    return current={objective,chat,controller,signal:controller.signal,seen:new Set(),calls:0,started:now(),sources:[]};
  }
  // One receipt per attempt, not a verbatim argument, response or provider exception.
  async function invoke(t,name,arg){
    const label=typeof name==='string'&&Object.hasOwn(HAL_TOOL_SCHEMA,name)?name:'unknown';
    const start=now();
    let dispatched=false;
    try{
      if(!t||!owned(t))throw failure('cancelled','This tool turn is no longer active.');
      if(label==='unknown'||!Object.hasOwn(adapters,name))throw failure('unknown_tool','That tool is not available.');
      const schema=HAL_TOOL_SCHEMA[name],adapter=adapters[name];
      const query=typeof arg==='string'&&arg.length<=schema.maxChars?asText(arg):'';
      if(!query)throw failure('invalid_arguments','Invalid '+label+' arguments. Use '+schema.maxChars+' characters or fewer.');
      const remaining=limits.ms-(now()-t.started);
      if(t.calls>=limits.calls||remaining<=0)throw failure('budget','The tool budget for this turn is exhausted.');
      const decision=authorize(t,schema,query);
      if(!decision?.allow)throw failure('denied','AXIOM: '+(decision?.reason||'Permission was not granted.'));
      const key=label+':'+query.toLowerCase();
      if(t.seen.has(key))throw failure('duplicate','That tool request has already run in this turn.');
      const input=adapter.prepare(query);
      if(input==null)throw failure('invalid_arguments',adapter.help||'The tool could not read those arguments.');
      t.seen.add(key);t.calls++;dispatched=true;
      const controller=new AbortController();
      const parentAbort=()=>controller.abort(t.signal.reason);
      const cap=Math.min(remaining,schema.ms);
      t.signal.addEventListener('abort',parentAbort,{once:true});
      const timer=setTimeout(()=>controller.abort(failure('timeout','The '+label+' tool timed out. Try again or use a narrower request.')),cap);
      record({stage:'call',tool:label});
      try{
        const result=await awaitAbortable(signal=>adapter.run(input,signal),controller.signal);
        if(!owned(t))throw failure('cancelled','This tool turn is no longer active.');
        if(now()-start>=cap)throw failure('timeout','The '+label+' tool timed out. Try again or use a narrower request.');
        const checked=checkedResult(result,schema);
        record({stage:'result',tool:label,ms:Math.max(0,Math.round(now()-start)),count:checked.rows?.length});
        return checked;
      } finally{
        clearTimeout(timer);t.signal.removeEventListener('abort',parentAbort);
      }
    }catch(e){
      const codes=['cancelled','timeout','invalid_arguments','invalid_result','unknown_tool','budget','denied','duplicate'];
      const err=codes.includes(e?.code)?e:failure('failed','The '+label+' tool could not finish. Try again.');
      if(err.code!=='cancelled')record({stage:'error',tool:label,code:err.code,dispatched});
      throw err;
    }
  }
  return {open,end,invoke,owns:owned};
}
