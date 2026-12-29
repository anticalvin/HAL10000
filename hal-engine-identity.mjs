import {PROFILES} from './hal-nano-config.mjs';
// HAL is the app. Only these shipped language checkpoints have known provenance.
const CORE='HuggingFaceTB/SmolLM2-135M-Instruct';
const CORTEX='HuggingFaceTB/SmolLM2-360M-Instruct';
const FUSING='hal-fusing';
const checkpoints=new Map([
 [CORE,{profile:'HAL Core',publisher:'Hugging Face'}],
 ['hal-nano-gpu',{profile:'HAL Nano / WebGPU',publisher:'Qwen, converted by MLC',artifact:PROFILES.gpu.repo+' @ '+PROFILES.gpu.revision}],
 ['hal-nano-cpu',{profile:'HAL Nano / CPU',publisher:'Qwen',artifact:PROFILES.cpu.repo+' @ '+PROFILES.cpu.revision}],
 [CORTEX,{profile:'HAL Cortex',publisher:'Hugging Face'}],
 ['HuggingFaceTB/SmolLM2-1.7B-Instruct',{profile:'SmolLM2 1.7B',publisher:'Hugging Face'}],
 ['onnx-community/Qwen2.5-Coder-0.5B-Instruct',{profile:'HAL Vector',publisher:'Qwen, converted by ONNX Community'}],
 ['onnx-community/gemma-3-270m-it-ONNX',{profile:'Gemma 3 270M',publisher:'Google Gemma, converted by ONNX Community'}]
]);

const modelTerms='(?:(?:actual|base|current|exact|language|local|text|underlying) )*(?:model|checkpoint|weights)(?: id)?';
const directModel=new RegExp('^(?:what|which) '+modelTerms+' (?:are you(?: (?:actually|currently|really))?(?: (?:running|using))?|you (?:are|use|run)(?: (?:actually|currently|really|running|using))?|do you (?:run|use)|(?:am i talking to|(?:powers|runs|is running|is powering) (?:this chat|you|hal(?:10000)?)))$','i');
const priorModel=new RegExp('^(?:what|which) '+modelTerms+' (?:wrote |generated |did you use (?:for |to write ))(?:your |the |that )?(?:(?:last|previous) )?(?:answer|reply|message)$','i');
const possessiveModel=new RegExp('^(?:(?:what is|which is) your|(?:name|show|identify) your) '+modelTerms+'$','i');

export function engineIdentityIntent(question){
 const q=String(question??'').normalize('NFKC').toLowerCase().replace(/[’‘]/g,"'")
  .trim().replace(/\s+/g,' ')
  .replace(/^(?:hi|hey|hello)(?: hal(?:10000)?)?[,!]\s*/,'')
  .replace(/^(?:please |(?:can|could|would) you (?:please )?tell me )/,'')
  .replace(/^what's\b/,'what is').replace(/\byou're\b/,'you are')
  .replace(/[?.!]+$/,'').trim();
 if(!q||q.length>180)return null;
 if(priorModel.test(q))return 'previous';
 if(directModel.test(q)||possessiveModel.test(q)||
   /^(?:who|what) (?:exactly |really )?are you(?: (?:exactly|really|underneath|under the hood))?$/.test(q)||
   /^(?:who trained you|(?:are|were) you (?:really |actually )?(?:hal(?:10000| core| fusing| vector| cortex)?|qwen|smollm2?|gemma|(?:trained|fine[- ]tuned) by hal(?:10000)?|an? (?:custom model|hal[- ]trained model|hal derivative))|is this an? hal[- ]trained model)$/.test(q))return 'current';
 return null;
}

const checkpointLabel=id=>{
 const entry=checkpoints.get(id);
 return entry?(entry.artifact||id)+' ('+entry.publisher+')':null;
};

export function engineIdentityReceipt({selected,confirmed=null,state='idle',mobile=false,previous=false}={}){
 const configured=selected===FUSING?CORE:selected;
 const selection=checkpointLabel(configured);
 const resident=state==='ready'?checkpointLabel(confirmed):null;
 const lines=['HAL10000 is the app, not the model weights.'];
 if(previous)lines.push('I can’t verify the checkpoint for an earlier reply: this build does not record it per message.');
 if(selected===FUSING){
  lines.push('Selected profile: HAL FUSING. Default checkpoint: '+selection+'.');
  if(!mobile)lines.push('Desktop deliberate turns may also use '+checkpointLabel(CORTEX)+'.');
 }else if(selection)lines.push('Selected: '+checkpoints.get(configured).profile+' · '+selection+'.');
 else lines.push('The selected language checkpoint is not recognized.');
 if(resident)lines.push('Loaded checkpoint: '+resident+'.');
 else if(state==='ready')lines.push('The language engine reports ready, but its loaded checkpoint is unconfirmed.');
 else if(state==='loading')lines.push('The language model is loading. No loaded checkpoint is confirmed yet.');
 else lines.push('No language model is loaded.');
 if(selection||resident)lines.push((resident?'The loaded checkpoint uses':'The selected checkpoint uses')+' upstream weights, not a HAL-trained checkpoint.');
 else lines.push('Its training origin is unconfirmed.');
 lines.push('This receipt came from local app settings and runtime status, not a model reply.');
 return lines.join('\n');
}
