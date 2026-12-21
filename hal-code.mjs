// Static artifact validation only. Build the inspection tree in an inert template.
// This never runs submitted scripts or inserts the candidate document into the live DOM.
const maxCode=100000;
const result=(state,detail,check)=>({state,detail,check});
const requestedKind=q=>{
  if(/\b(?:(?:in|using|as)\s+python|python (?:code|script|program|function))\b/i.test(q))return 'python';
  if(/\b(?:(?:in|using|as)\s+rust|rust (?:code|script|program|function))\b/i.test(q))return 'rust';
  if(/\b(?:website|web app|html)\b/i.test(q))return 'html';
  if(/\b(?:(?:in|using|as)\s+javascript|javascript (?:code|script|program|function))\b/i.test(q))return 'js';
  return null;
};
const fail=(detail,check)=>result('failed',detail,check);
const kindName=k=>({html:'HTML',js:'JavaScript',python:'Python',rust:'Rust'})[k]||'an unrecognized language';

function parseInertHTML(code){
  const t=document.createElement('template');
  t.innerHTML=code;
  return {
    ids:[...t.content.querySelectorAll('[id]')].map(x=>x.id).filter(Boolean),
    scripts:[...t.content.querySelectorAll('script')].map(s=>({type:s.getAttribute('type')||'',src:s.hasAttribute('src'),text:s.textContent}))
  };
}

export function inspectCodeArtifact(code,kind,request='',{
  parseHTML=parseInertHTML,parseJS=s=>{new Function(s);}
}={}){
  if(typeof code!=='string'||!code.trim()||code.length>maxCode)return fail('Return one complete artifact of at most 100,000 characters.','size');
  kind=({python3:'python',py:'python',rs:'rust',javascript:'js',html5:'html'})[kind]||kind;
  const expected=requestedKind(request);
  if(expected&&kind!==expected)return fail('The request calls for '+kindName(expected)+', but the candidate contains '+kindName(kind)+'.','language');
  if(kind!=='js'&&kind!=='html')return result('untested','No local syntax checker for '+kindName(kind)+'. Code was not executed.','runtime');
  const tree=kind==='html'?parseHTML(code):{ids:[],scripts:[{text:code,type:'',src:false}]};
  const ids=new Set();
  for(const id of tree.ids){
    if(ids.has(id))return fail('The HTML duplicates id #'+id.slice(0,100)+'. Use one unique element per ID.','elements');
    ids.add(id);
  }
  const local=tree.scripts.filter(s=>!s.src&&/^(?:\s*|module|(?:text|application)\/(?:java|ecma)script)$/i.test(s.type.trim()));
  for(const {text,type} of local){
    if(type.trim().toLowerCase()==='module')continue; // New Function parses only a classic script.
    try{parseJS(text);}catch(e){return fail('JavaScript syntax: '+String(e?.message||e).slice(0,200),'syntax');}
  }
  if(kind==='html'){
    // A literal ID assigned by script can come into existence later. An unrelated
    // createElement() is not evidence that every target requested from the DOM exists.
    const script=local.map(s=>s.text).join('\n');
    for(const m of script.matchAll(/\.id\s*=\s*(['"])([^'"\r\n]{1,120})\1|\.setAttribute\(\s*(['"])id\3\s*,\s*(['"])([^'"\r\n]{1,120})\4/g))ids.add(m[2]||m[5]);
    for(const m of script.matchAll(/\bdocument\s*\.\s*(?:getElementById\(\s*(['"])([^'"\r\n]{1,120})\1|querySelector\(\s*(['"])#([\w-]{1,120})\3)\s*\)/g)){
      const id=m[2]||m[4];
      if(!ids.has(id))return fail('The script expects element #'+id+'; no matching HTML id or literal dynamic id was found.','elements');
    }
    if(/\b(?:simulation|animation)\b/i.test(request)&&!/(?:requestAnimationFrame|setInterval|setTimeout|@keyframes|\.animate\s*\()/i.test(code))
      return fail('The requested animation has no update loop or animation rule.','behavior-shape');
    if(/\b3d\b/i.test(request)&&!/(?:webgl|three\b|perspective|rotate[XYZ]|projection|project\s*\(|\bz\s*[:=])/i.test(code))
      return fail('The requested 3D artifact has no recognizable 3D representation or projection.','behavior-shape');
  }
  const skipped=tree.scripts.filter(s=>s.src||s.type.trim().toLowerCase()==='module').length;
  return result('syntax',(kind==='html'?'HTML elements and inline classic JS checked.':'JavaScript syntax checked.')+
    (skipped?' External and module scripts were not loaded or checked.':'')+' Behavior was not executed. Choose Preview to run HTML.','static');
}
