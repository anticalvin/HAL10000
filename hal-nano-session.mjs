import {LIMITS,PROFILES,requestFor} from './hal-nano-config.mjs';
// One worker, one operation. Termination cancels downloads/generation and discards runtime memory.
export class NanoSession{
 #worker=null; #pending=null; #seq=0; #factory; #notify;
 state='idle'; profile=null;
 constructor(factory,notify=()=>{}){this.#factory=factory;this.#notify=notify;}
 #set(state){this.state=state;this.#notify({type:'state',state});}
 #abort(message,state='idle'){
  const pending=this.#pending;this.#pending=null;
  if(pending){clearTimeout(pending.timer);pending.reject(Error(message));}
  this.#worker?.terminate();this.#worker=null;this.profile=null;this.#set(state);
 }
 unload(){this.#abort('Cancelled.');}
 async #run(action,fields,timeout){
  if(this.#pending)throw Error('Another operation is running.');
  const id=++this.#seq;
  return new Promise((resolve,reject)=>{
   const timer=setTimeout(()=>this.#abort(action==='load'?'Model loading timed out.':'Generation timed out.','failed'),timeout);
   this.#pending={id,resolve,reject,timer,action};
   try{this.#worker.postMessage({id,action,...fields});}catch(err){this.#abort(err.message,'failed');}
  });
 }
 async load(profile){
  if(!PROFILES[profile])throw Error('Unknown profile.');
  if(this.state!=='idle'&&this.state!=='failed')throw Error('Unload before loading another profile.');
  this.#worker=this.#factory(); const worker=this.#worker;
  worker.onmessage=({data:m})=>{
   const p=this.#pending;
   if(this.#worker!==worker||!p||m.id!==p.id)return;
   if(m.type==='progress'||m.type==='token'){this.#notify(m);return;}
   if(m.type==='error'){this.#abort(m.message,'failed');return;}
   if(m.type!== (p.action==='load'?'ready':'answer'))return;
   clearTimeout(p.timer);this.#pending=null;this.#set('ready');p.resolve(m);
  };
  worker.onerror=(event)=>{if(this.#worker===worker){event.preventDefault?.();this.#abort(event.message||'Local model worker failed.','failed');}};
  this.profile=profile;this.#set('loading');
  return this.#run('load',{profile},LIMITS.loadMs);
 }
 async ask(prompt){
  if(this.state!=='ready')throw Error('Model is not ready.');
  requestFor(prompt);this.#set('generating');
  return this.#run('ask',{prompt},LIMITS.generateMs);
 }
}
