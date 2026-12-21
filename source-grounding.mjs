// One cheap evidence path for questions we can answer from retrieved text.
// No generated links, model calls, or external actions: the page owns retrieval.
const counts={one:1,two:2,three:3,four:4,five:5,six:6,seven:7,eight:8,nine:9,ten:10};
const countWord='(?:one|two|three|four|five|six|seven|eight|nine|ten|[1-9]|10)';
const roleWord='(?:administrative|executive|legislative|judicial|constitutional)';
const capWord='capital(?:\\s+cit(?:y|ies)|s)?';
const intentCite=/\b(?:with (?:citations?|sources?|references?)|cite(?: your| the)? sources?|include (?:citations?|sources?)|show (?:your|the) sources|please cite)\b/i;
const intentWiki=/^(?:(?:look up|search|find)(?: on| in)?\s+)?wiki(?:pedia)?\b|\b(?:on|in|from) Wikipedia\b/i;
const key=x=>String(x||'').normalize('NFKC').toLowerCase().replace(/[^\p{L}\p{N}]+/gu,' ').trim();

function normalized(q){
  let clean=String(q).normalize('NFKC').replace(/[’‘]/g,"'").trim();
  clean=clean.replace(/^(?:(?:sorry|actually|ok(?:ay)?|please)[,\s]+)+/i,'');
  // Remove transport/format instructions, not facts or country names.
  clean=clean.replace(/^(?:(?:look up|search|find)(?: on| in)?\s+)?wiki(?:pedia)?(?:\s+for)?\s+/i,'')
    .replace(/^(?:search (?:the )?web(?: for)?|look up|web|research)\s+/i,'')
    .replace(new RegExp('[,;?.!\\s]*(?:and\\s+)?'+intentCite.source,'gi'),' ')
    .replace(/\b(?:on|in|from) Wikipedia\b/gi,' ')
    .replace(/\s+/g,' ').replace(/[\s,.?!;:]+$/,'').trim();
  return clean;
}
const roleAlias=r=>['administrative','executive'].includes(r?.toLowerCase())?'administrative':r?.toLowerCase()||'';
const parseCount=s=>counts[s?.toLowerCase()]||Number(s)||0;

export function sourceRequest(q,last=null){
  const clean=normalized(q),wikipediaOnly=intentWiki.test(String(q).trim().replace(/^(?:(?:sorry|actually|ok(?:ay)?|please)[,\s]+)+/i,'')),explicit=intentCite.test(q)||wikipediaOnly;
  const tail=new RegExp('^(?:and\\s+)?(?:(?:which|what(?: is|\'s)?)\\s+(?:one|city)\\s+(?:is\\s+)?(?:the\\s+)?|(?:what(?:\\s+about| is|\'s)|and)\\s+(?:the\\s+)?|(?:the\\s+))('+roleWord+')(?:\\s+(?:one|'+capWord+'))?$','i').exec(clean);
  if(tail)return last?.subject?{...last,kind:'capital',role:roleAlias(tail[1]),count:0,reuse:true}
    :{kind:'clarify',message:'Which country or territory do you mean? I need that before I can cite its capital.'};
  if(last?.subject&&/^(?:and|what about|how about)\s+(?:the\s+)?(?:other one|other ones|others|that one|then)\b/i.test(clean))
    return {kind:'clarify',message:'Do you mean another country, or a specific role such as the legislative capital?'};
  const question=clean.replace(/^(?:what(?:\s+(?:is|are)|'s)|which(?:\s+(?:is|are))?|tell me|can you tell me|could you tell me|(?:list|name|find|give me))\s+/i,'')
    .replace(/^the\s+/i,'');
  const roleOnly=new RegExp('^('+roleWord+')\\s+'+capWord+'$','i').exec(question);
  if(roleOnly)return last?.subject?{...last,kind:'capital',role:roleAlias(roleOnly[1]),count:0,reuse:true}
    :{kind:'clarify',message:'Which country or territory are you asking about?'};
  const leading=new RegExp('^(?:('+countWord+')\\s+)?(?:('+roleWord+')\\s+)?'+capWord+'\\s+(?:of|for|in)\\s+(.+)$','i').exec(question);
  const ending=new RegExp("^(.+?)(?:'s)?\\s+(?:("+countWord+")\\s+)?(?:("+roleWord+")\\s+)?"+capWord+'$','i').exec(question);
  const subject=(leading?.[3]||ending?.[1]||'').trim();
  if(subject&&subject.length<=140&&!/\b(?:my|your|our|theirs|this|that|those|it)\b/i.test(subject)&&!/[?!;]/.test(subject)){
    return {kind:'capital',subject:subject.replace(/'s$/i,''),query:subject.replace(/'s$/i,''),count:parseCount(leading?.[1]||ending?.[2]),
      role:roleAlias(leading?.[2]||ending?.[3]),wikipediaOnly:true};
  }
  if(new RegExp('^(?:(?:'+roleWord+'|'+countWord+')\\s+)?'+capWord+'(?:\\s+(?:for|of|in)\\s+(?:it|this|that|them))?$','i').test(question))
    return last?.subject?{...last,kind:'capital',role:'',count:0,reuse:true}
      :{kind:'clarify',message:'Which country or territory are you asking about?'};
  if(last?.subject&&/^(?:what|how) about [^?]+$/i.test(clean))
    return {kind:'clarify',message:'Do you mean another country’s capital, or something else about that place?'};
  if(explicit&&!clean&&last?.rows?.length)return {...last,kind:'receipt',reuse:true};
  return explicit?{kind:'sources',query:clean,wikipediaOnly}:null;
}

export const SOURCE_EXCERPT_LIMIT=500;
const sourceText=(text,limit)=>text.replace(/[\u0000-\u0008\u000b\u000c\u000e-\u001f\u007f\u061c\u200e\u200f\u202a-\u202e\u2066-\u2069]/g,'').trim().slice(0,limit);

export function sourceRows(rows,{wikipediaOnly=false}={}){
  const seen=new Set(),clean=[];
  for(const row of Array.isArray(rows)?rows:[]){
    if(typeof row?.title!=='string'||typeof row.text!=='string'||typeof row.url!=='string'||row.url.length>2048)continue;
    const title=sourceText(row.title,180),text=sourceText(row.text,5000);
    if(!title||!text)continue;
    try{
      const url=new URL(row.url);
      if(!['https:','http:'].includes(url.protocol)||url.username||url.password)continue;
      if(wikipediaOnly&&(url.protocol!=='https:'||url.hostname!=='en.wikipedia.org'||url.port||!url.pathname.startsWith('/wiki/')||url.pathname==='/wiki/'))continue;
      // Retain only source fields and the parsed link, including a legitimate fragment.
      const href=url.href;
      url.hash='';
      if(seen.has(url.href))continue;seen.add(url.href);
      clean.push({title,text,url:href});
    }catch{}
  }
  return clean.slice(0,12);
}

// The evidence card must contain the complete, verbatim passage used by the answer.
export function sourceReceipt(row,statements){
  const [clean]=sourceRows([row]);
  if(!clean||!Array.isArray(statements)||!statements.length||
    !statements.every(s=>typeof s==='string'&&s&&clean.text.includes(s)))return null;
  const text=statements.join(' ');
  return text.length<=SOURCE_EXCERPT_LIMIT?{...clean,text}:null;
}

const accepted=/(?:\bcapital\s+(?:of|city|cities|is|are|and (?:largest|most populous) city)|\bcapitals\s*(?:are|:)|\b(?:the|its|one|three|two|four|five)\s+capitals?\b|\b(?:administrative|executive|legislative|judicial|constitutional)\s+capital\b)/i;
const notSeat=/\b(?:capital\s+(?:markets|letters|punishment|investment|gains)|(?:economic|financial|cultural|commercial|former|historical|old)\s+capital)\b/i;
function statedCount(s){
  const m=new RegExp('\\b('+countWord+')\\s+'+capWord+'(?:\\s+are)?\\s*:?\\s+([^.?!]+)','i').exec(s);
  if(!m)return 0;
  const named=m[2].replace(/\([^)]*\)/g,'').split(/,\s*(?:and\s+)?|\s+and\s+/i).map(x=>x.trim()).filter(Boolean);
  const declared=parseCount(m[1]);
  return named.length===declared&&named.every(x=>/^[\p{L}][\p{L}'’ .-]*$/u.test(x))?declared:0;
}
const cityName="([\\p{Lu}][\\p{L}'’.-]*(?:\\s+[\\p{Lu}][\\p{L}'’.-]*){0,5})";
const distinct=names=>new Set(names.map(key)).size;
function namedRoles(sentences,role){
  const pattern=role==='administrative'?'(?:administrative|executive)':role;
  const declared=new RegExp('^'+cityName+'\\s*\\(\\s*(?:the\\s+)?'+pattern+'(?:\\s+capital)?\\s*\\)$','u');
  const named=new RegExp('^'+cityName+"\\s+(?:is|serves as)\\s+(?:(?:the|its)\\s+|[\\p{L} -]+['’]s\\s+)?"+pattern+'\\s+capital(?: city)?$','u');
  const reversed=new RegExp('^(?:(?:[Tt]he|[Ii]ts)\\s+)?'+pattern+'\\s+capital(?: city)?\\s+is\\s+'+cityName+'$','u');
  const matches=[];
  for(const sentence of sentences){
    const clauses=sentence.replace(/,\s+as the seat of [\p{L} -]{1,60},(?=\s+(?:is|serves as)\b)/gu,'');
    for(const part of clauses.split(/:\s*|[,;]\s*(?:and\s+|while\s+)?|\s+(?:and|while)\s+/i)){
      const line=part.trim().replace(/[.!?]+$/,'');
      const result=declared.exec(line)||named.exec(line)||reversed.exec(line);
      if(result)matches.push({name:result[1],sentence});
    }
  }
  return matches;
}

function namedSeats(sentences,topic){
  const named=new RegExp('^'+cityName+'\\s+(?:is|serves as)\\s+(?:the\\s+)?capital(?: city)?(?:\\s+of\\s+(.+))?$','u');
  const reversed=new RegExp('^(?:[Tt]he|[Ii]ts)\\s+capital(?: city| and (?:largest|most populous) city)?(?:\\s+of\\s+(.+?))?\\s+is\\s+'+cityName+'$','u');
  return sentences.flatMap(s=>{
    const line=s.replace(/[.!?]+$/,'');
    const a=named.exec(line),b=reversed.exec(line);
    if(a&&(!a[2]||key(a[2])===topic))return [a[1]];
    if(b&&(!b[1]||key(b[1])===topic))return [b[2]];
    return [];
  });
}

const capitalRoles=['administrative','legislative','judicial','constitutional'];
export function groundedCapital(request,rows){
  const safe=sourceRows(rows,{wikipediaOnly:true}),subject=key(request.subject);
  const exact=safe.filter(r=>key(r.title)===subject&&!/\bmay refer to\b|\bdisambiguation\b/i.test(r.text.slice(0,250)));
  if(!exact.length&&safe.some(r=>key(r.title.replace(/\s+\([^()]+\)$/,''))===subject))
    return {status:'ambiguous',text:'Which “'+request.subject+'” do you mean? The retrieved pages describe different possible places.',rows:[]};
  const candidates=exact.map(row=>({row,support:row.text.split(/(?<=[.!?])\s+|\n+/).map(s=>s.trim())
    .filter(s=>s.length>=10&&s.length<=350&&accepted.test(s)&&!notSeat.test(s)&&!/\b(?:not (?:a|the) capital|isn['’]t (?:a|the) capital|unclear|alleged|instruction|ignore)\b/i.test(s))}));
  const all=candidates.flatMap(x=>x.support);
  const roles=request.role?[request.role]:capitalRoles;
  const explicitCounts=new Set(all.map(statedCount).filter(Boolean));
  if(roles.some(r=>distinct(namedRoles(all,r).map(m=>m.name))>1)||
    !request.role&&(explicitCounts.size>1||distinct(namedSeats(all,subject))>1))
    return {status:'conflicting',text:'The retrieved excerpts disagree about the capital question for '+request.subject+'. I can’t verify an answer or attach a supporting citation.',rows:[]};

  for(const candidate of candidates){
    let {row,support}=candidate;
    let roleName='';
    if(request.role){
      const matched=namedRoles(support,request.role);
      if(!matched.length)continue;
      roleName=matched[0].name;
      support=[matched[0].sentence];
    }
    if(request.count>1){
      const one=support.find(s=>statedCount(s)===request.count);
      if(one)support=[one];
      else if(distinct(capitalRoles.flatMap(r=>namedRoles(support,r).map(m=>m.name)))!==request.count)continue;
    }
    if(support.length>3)continue;
    const receipt=sourceReceipt(row,support);
    if(!receipt)continue;
    return {status:'verified',text:roleName?
      request.role.charAt(0).toUpperCase()+request.role.slice(1)+' capital: '+roleName+'. [1]':
      receipt.text+' [1]',rows:[receipt],contextRows:[row]};
  }
  return {status:'insufficient',text:'I found no evidence that verifies '+(request.role?'the '+request.role+' capital':request.count>1?'all '+request.count+' capitals':'the capital question')+' for '+request.subject+'. I won’t guess or attach an unrelated citation.',rows:[]};
}

// An explicit per-turn local-only request wins over an enabled Sources toggle.
export function blocksOnlineSearch(q){
  const text=String(q||'').normalize('NFKC').replace(/[’‘]/g,"'");
  return /\b(?:no (?:external|online|web) (?:search(?:es)?|lookups?|sources?|requests?)|without (?:any )?(?:network|internet) access|stay offline|keep (?:this|it|the task) offline|use only (?:this|the|our|local) (?:chat|conversation|context))\b/i.test(text)||
    /\b(?:without|do not|don't|never|avoid)\s+(?:search(?:ing)?|brows(?:e|ing)|look(?:ing)? up|us(?:e|ing))\s+(?:(?:on|in)\s+)?(?:the\s+)?(?:web|internet|web search|external sources?|online sources?)\b/i.test(text)||
    /\b(?:without looking (?:anything|it) up|(?:do not|don't|never) (?:go online|browse|search online))\b/i.test(text);
}
