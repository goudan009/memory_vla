/* Research organization overlay. The real node map and parent relationships are read-only. */
(() => {
'use strict';
const colors=[
 {name:'冷蓝',bg:'#e9f0fa',line:'#86a6d3',fg:'#476d9c'},
 {name:'浅紫',bg:'#f0e9f6',line:'#b79acb',fg:'#806395'},
 {name:'浅橙',bg:'#f8f0e4',line:'#cead7a',fg:'#957445'},
 {name:'浅青',bg:'#e8f0f3',line:'#9cb7c1',fg:'#577e8d'},
 {name:'浅红',bg:'#f7e9e9',line:'#d7abab',fg:'#a26161'},
 {name:'中性灰',bg:'#eff1f4',line:'#c3cad4',fg:'#697383'}
];
const esc=v=>String(v??'').replace(/[&<>"']/g,x=>({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;',"'":'&#39;'}[x]));
const short=(s,n=17)=>Array.from(String(s||'')).length>n?Array.from(String(s)).slice(0,n-1).join('')+'…':String(s||'');
const statuses=['待整理','待验证','验证中','已有结果','暂时结束'];
const depthFor={research:0,engineering:0,family:1,version:2,topic:3,scheme:4,lineage:4,train:5,engineering_run:5,checkpoint:6,task:7,eval:8,group:5,document:5};
const levelNames=['实验类别','版本系列','代码版本','研究主题','实验方案','训练 / 工程记录','Checkpoint','任务','评估'];
const widths=[122,104,112,154,142,194,106,120,110];
const trainingKind=n=>['train','engineering_run'].includes(n?.kind);
const empty=()=>({revision:0,items:[],links:[],styles:[]});
const PAPER_TOPIC='rg-paper1-whole-body-motion';
const PAPER_STORAGE_PARENT='["engineering","b1k2026"]';
const PAPER_DISPLAY_PARENT='["research","b1k2026"]';
function create(host, callbacks) {
 let data=empty(), ready=false, busy=false, message='读取研究图谱…', failed=false;
 let ctx=null, scope='all', selected=null, focus=null, mode=0, open=new Set(), closed=new Set(), zoom=1, tx=25,ty=45, bounds={w:1,h:1}, lastReal=null, lastVersion=null;
 let graph=new Map(), roots=[], positions=new Map(), parents=new Map(), pendingExpand=null, initialized=false, serial=0, loadedAt=0, reading=false;
 const noteDrafts=new Map(), noteEditors=new Set();
 const shell=host.closest('.shell'), center=host.closest('.center');
 center.classList.add('rg-center');
 host.innerHTML='<section class="rg"><div class="rg-toolbar"><div class="rg-seg" role="group" aria-label="展开粒度"><button data-depth="0">研究总览</button><button data-depth="1">实验方案</button><button data-depth="2">完整谱系</button></div><button data-cmd="add">＋ 新建</button><button data-cmd="focus">聚焦分支</button><div class="rg-spacer"></div><button class="rg-quiet" data-cmd="right" title="切换节点详情">详情</button><button class="rg-quiet" data-cmd="refresh" title="同步研究图谱">↻</button></div><div class="rg-canvas"><svg aria-label="研究图谱"><g class="rg-world"></g></svg><p class="rg-no-data" role="status" hidden></p><div class="rg-zoom"><button data-cmd="minus">−</button><span>100%</span><button data-cmd="plus">＋</button><button data-cmd="fit">适应</button></div><div class="rg-legend">● 完整任务评估　◌ 非完整评估（阶段或未完成）</div></div><div class="rg-menu" hidden></div><div class="rg-save" role="status" style="padding:5px 10px"></div></section>';
 const q=s=>host.querySelector(s), svg=q('svg'), world=q('.rg-world'), menu=q('.rg-menu');
 q('.rg-legend').textContent='● 完整任务评估　◌ 阶段评估　蓝色描边：运行中';
 const rootVersion=n=>{for(let x=n;x;x=ctx.nodes.get(x.parent))if(x.kind==='version'||x.kind==='engineering')return x.id;return null};
 const scopedItems=()=>data.items.filter(x=>x.scope===scope);
 const styleFor=id=>data.styles.find(x=>x.scope===scope&&x.record===id);
 function add(n,parent){if(graph.has(n.id))return;graph.set(n.id,n);parents.set(n.id,parent||null);if(parent)graph.get(parent).kids.push(n.id);else roots.push(n.id);}
 function build(){
  graph=new Map();parents=new Map();roots=[];
  const visible=id=>ctx.nodes.has(id)&&ctx.scope(id);
  const actual=ctx.nodes.get(ctx.selected), vid=rootVersion(actual);
  const v=vid?ctx.nodes.get(vid):null;
  const family=actual?.kind==='family'?actual:null;
  const dual=scope==='b1k2026';
   const vers=dual?[...ctx.nodes.values()].filter(n=>['version','engineering'].includes(n.kind)&&visible(n.id)):v?[v]:family?family.children.filter(visible).map(id=>ctx.nodes.get(id)):[...ctx.nodes.values()].filter(n=>['version','engineering'].includes(n.kind)&&visible(n.id));
  const items=scopedItems(), links=data.links.filter(x=>x.scope===scope);
   const showPaper=dual&&['all','research'].includes(ctx.experimentKind||'all');
   const paper=showPaper?items.find(n=>n.id===PAPER_TOPIC&&n.kind==='topic'&&n.parent===PAPER_STORAGE_PARENT):null;
   const research=dual?ctx.nodes.get(PAPER_DISPLAY_PARENT):null;
   const root=research||(paper?{id:PAPER_DISPLAY_PARENT,kind:'research',title:'科研实验'}:null);
   if(root&&(paper||visible(root.id)))add({id:root.id,kind:'research',title:root.title,raw:research,kids:[],color:0},null);
   if(paper&&graph.has(root.id)){
     add({...paper,kids:[]},root.id);
     items.filter(n=>n.kind==='scheme'&&n.parent===paper.id).forEach(n=>add({...n,kids:[]},paper.id));
   }
  if(family&&!dual)add({id:family.id,kind:'family',title:family.title,raw:family,kids:[],style:styleFor(family.id)},null);
  const schemeFor=id=>{
   let node=ctx.nodes.get(id);
   while(node&&node.kind!=='train')node=ctx.nodes.get(node.parent);
   if(!node)return null;
   return links.find(l=>l.record===node.id)?.scheme||links.find(l=>l.record===ctx.nodes.get(node.sourceTrainId)?.id)?.scheme;
  };
  function real(n,parent){add({id:n.id,kind:n.kind,title:n.title,raw:n,kids:[],style:styleFor(n.id)},parent);for(const id of n.children.filter(visible))real(ctx.nodes.get(id),n.id);}
  for(const version of vers){
   const actualFamily=dual&&version.kind==='version'?ctx.nodes.get(version.parent):null;
   if(actualFamily?.kind==='family'&&!graph.has(actualFamily.id))add({id:actualFamily.id,kind:'family',title:actualFamily.title,raw:actualFamily,kids:[],style:styleFor(actualFamily.id)},research?.id||null);
   add({id:version.id,kind:version.kind,title:version.title,raw:version,kids:[],color:version.kind==='engineering'?2:0,style:styleFor(version.id)},dual?(version.kind==='engineering'?null:actualFamily?.kind==='family'?actualFamily.id:research?.id||null):family?.id||null);
   const topics=items.filter(i=>i.kind==='topic'&&i.parent===version.id&&i.id!==PAPER_TOPIC);
   const runIds=version.children.filter(visible);
   const placed=new Set();
   for(const t of topics){
    add({...t,kids:[]},version.id);
    for(const s of items.filter(i=>i.kind==='scheme'&&i.parent===t.id)){
     add({...s,kids:[]},t.id);
     for(const id of runIds.filter(id=>schemeFor(id)===s.id)){
      if(!placed.has(id)){real(ctx.nodes.get(id),s.id);placed.add(id);}
     }
    }
   }
   const buckets=new Map();
   for(const id of runIds){
    if(placed.has(id))continue;
    const r=ctx.nodes.get(id);
    const key=r.historical||r.identityConflict?'needs-check':r.official?'official':
      version.kind==='engineering'||r.engineering||r.kind==='engineering_run'?'engineering':
      r.kind==='train'||r.kind==='checkpoint'?'training':'related';
    if(!buckets.has(key))buckets.set(key,[]);
    buckets.get(key).push(r);
   }
   const labels={
    training:['按训练谱系','记录已归到对应训练；无需先创建研究方案。'],
    official:['官方权重','评估使用官方权重，不归入自训版本。'],
    engineering:['工程记录','独立保留工程验证，不计入科研成绩。'],
    'needs-check':['归属待核验','缺少权重证据或存在冲突，未强行挂到训练。'],
    related:['其他记录','保留原记录及详情入口。']
   };
   for(const [key,[title,hint]] of Object.entries(labels)){
    const members=buckets.get(key);
    if(!members?.length)continue;
    const id='lineage:'+key+':'+version.id;
    add({id,kind:'lineage',title,hint,kids:[],color:key==='needs-check'?5:key==='engineering'?2:0},version.id);
    members.forEach(n=>real(n,id));
   }

  }
  if(!dual&&!v&&!family&&actual&&visible(actual.id)&&!graph.has(actual.id))real(actual,null);
  if(focus&&!graph.has(focus))focus=null;
 }
 function chain(id){const a=[];for(let x=id;x&&graph.has(x);x=parents.get(x))a.unshift(x);return a;}
 function topic(id){return chain(id).find(x=>graph.get(x).kind==='topic')||chain(id).find(x=>graph.get(x).kind==='lineage')||null;}
 function color(n){for(let x=n;x;x=graph.get(parents.get(x.id))){const c=x.style?.color??x.color;if(Number.isInteger(c)&&colors[c])return colors[c];}return colors[0];}
 const expandable=n=>n.kids.length>0||n.kind==='train';
 const purpose=n=>n.kind==='checkpoint'?(window.checkpointNotes?.note(n.raw?.device,n.raw?.path)||n.style?.note||''):(n.style?.note_set===true||n.style?.note?n.style.note:(n.note??n.raw?.engEntry?.purpose??n.raw?.raw?.experiment_note??n.raw?.raw?.notes??''));
 const hasPurpose=n=>trainingKind(n)&&!!purpose(n);
 const stateText=s=>({complete:'已完成',completed:'已完成',running:'运行中',training:'训练中',queued:'排队',failed:'异常',stopped:'已停止',paused:'已暂停',interrupted:'中断',submitted:'已提交',partial:'部分完成',recorded:'已有记录',in_progress:'进行中',testing:'测试中',fixing:'修复中',blocked:'受阻',waiting:'等待中'})[s]||'状态待核验';
 const engineeringRecord=n=>n.kind==='engineering_run'||n.raw?.engineering?(n.raw?.engEntry||n.raw?.raw):null;
 const engineeringActivity=n=>{const a=engineeringRecord(n)?.agent_activity;if(!a)return null;const age=Date.now()-Date.parse(a.updated_at);return {...a,fresh:a.fresh===true&&Number.isFinite(age)&&age>=0&&age<=30*60*1000};};
 function runMeta(n){const r=n.raw?.raw||{},st=r.status||r.state||n.raw?.engEntry?.status;const step=r.step??r.last?.step??n.raw?.engEntry?.step,total=r.max_steps,a=engineeringActivity(n);return [stateText(st),a?(a.fresh?'Agent处理中':'Agent待核对'):null,Number.isFinite(step)?step.toLocaleString()+(Number.isFinite(total)?'/'+total.toLocaleString():'')+' 步':null].filter(Boolean).join(' · ');}
 function owner(id){return chain(id).reverse().find(k=>trainingKind(graph.get(k)))||null;}
 function isOpen(n){if(closed.has(n.id))return false;if(open.has(n.id))return true;if(['version','family','research','engineering'].includes(n.kind))return true;if(n.kind==='topic'||n.kind==='lineage')return mode>=1;if(n.kind==='scheme')return mode>=1;return mode>=2;}
 function reveal(id){if(!graph.has(id))return;const path=chain(id);if(focus&&!path.includes(focus))focus=null;path.slice(0,-1).forEach(p=>{open.add(p);closed.delete(p);});selected=id;}
 function layout(){
  positions=new Map();let cursor=30,maxX=0;
  const visibleRoots=focus?[focus]:roots, minRank=Math.min(...visibleRoots.map(id=>depthFor[graph.get(id)?.kind]??0));
  // Keep all actual node types in aligned columns; when focusing, omit unused columns.
  const visibleRanks=new Set();
  function scan(id,rank){const n=graph.get(id);const next=Math.max(rank,depthFor[n.kind]??rank);visibleRanks.add(next);if(isOpen(n))n.kids.forEach(k=>scan(k,next+1));}
  visibleRoots.forEach(id=>scan(id,Number.isFinite(minRank)?minRank:0));
  const columns=new Map();let columnX=0;
  for(const rank of [...visibleRanks].sort((a,b)=>a-b)){const w=widths[rank]||112;columns.set(rank,{x:columnX,w});columnX+=w+38;}
  function place(id,rank){
   const n=graph.get(id), actualRank=Math.max(rank,depthFor[n.kind]??rank), kids=isOpen(n)?n.kids:[], col=columns.get(actualRank);
   const h=trainingKind(n)?54:n.kind==='topic'?32:n.kind==='version'?32:n.kind==='scheme'||n.kind==='lineage'?30:n.kind==='eval'?24:25;
   const w=col.w, x=col.x;let y;
   if(trainingKind(n))cursor+=10;
   if(kids.length){const top=cursor;const ys=kids.map(k=>place(k,actualRank+1));y=(ys[0]+ys[ys.length-1])/2;if(cursor-top<h+16){cursor=top+h+16;y=top+h/2;}}
   else {y=cursor+h/2;cursor+=h+16;}
   if(trainingKind(n))cursor+=10;
   positions.set(id,{x,y:y-h/2,w,h,mid:y,rank:actualRank});maxX=Math.max(maxX,x+w+(n.kind==='topic'&&!isOpen(n)&&n.conclusion?185:0));return y;
  }
  visibleRoots.forEach(id=>{place(id,Number.isFinite(minRank)?minRank:0);cursor+=26;});
  bounds={w:Math.max(1,maxX+24),h:Math.max(1,cursor),columns};
 }
 function draw(){
  layout();
  let edges='', nodes='', guides='', bands='';
  const activeTrain=owner(selected);
  // Headers are small and move with the graph rather than taking up a separate panel.
  for(const [rank,col] of bounds.columns){guides+='<text class="rg-level" x="'+(col.x+4)+'" y="12">'+esc(levelNames[rank]||'记录')+'</text><path d="M'+col.x+' 20 H'+(col.x+col.w)+'" stroke="#e1e7ef" stroke-width="1"/>';}
  for(const [id,p] of positions){
   const n=graph.get(id), c=color(n), parent=positions.get(parents.get(id)), pn=graph.get(parents.get(id));
   const train=trainingKind(n), current=activeTrain&&owner(id)===activeTrain;
   if(train&&isOpen(n)&&n.kids.some(k=>positions.has(k))){
    const descendants=[...positions].filter(([k])=>owner(k)===id).map(([,v])=>v), top=Math.min(...descendants.map(v=>v.y))-8, bottom=Math.max(...descendants.map(v=>v.y+v.h))+8, right=Math.max(...descendants.map(v=>v.x+v.w))+12;
    bands+='<rect class="rg-train-band'+(current?' rg-train-band-current':'')+'" x="'+(p.x-8)+'" y="'+top+'" width="'+(right-p.x+8)+'" height="'+(bottom-top)+'" rx="8"/>';
   }
   if(parent){const a=parent.x+parent.w,b=p.x,m=(a+b)/2,real=!!n.raw&&!!pn?.raw&&n.raw.parent===pn.raw.id, within=current&&owner(parents.get(id))===activeTrain;
    edges+='<path class="rg-wire" d="M'+a+' '+parent.mid+' C'+m+' '+parent.mid+' '+m+' '+p.mid+' '+b+' '+p.mid+'" fill="none" stroke="'+(within?'#7395c1':real?'#91a0b4':c.line)+'" stroke-width="'+(within?'1.8':'1.4')+'" '+(real?'marker-end="url(#rg-arrow)"':'')+'/>';
   }
   const record=n.raw?.raw, state=record?.status||record?.state;
   const running=(['train','eval'].includes(n.kind)&&['running','training'].includes(state))||engineeringActivity(n)?.fresh===true;
   const evaluation=n.raw?.evaluationPresentation, active=id===selected, synthetic=!n.raw||['version','family','research','engineering'].includes(n.kind), fill=synthetic||active||train?c.bg:'#fff', stroke=running?'var(--wb-accent)':active||train&&current?'var(--wb-selected-border)':synthetic||train?c.line:'#dce3ec';
   const hollowEvaluation=Boolean(evaluation&&evaluation.stage);
   const titleY=train?p.y+15:p.mid+4;
   const titleText=train?short(n.title,23):short(n.title,n.kind==='topic'?17:14);
   const detailText=hasPurpose(n)?'<text x="'+(p.x+12)+'" y="'+(p.y+30)+'" font-size="10.5" fill="#5f728b">'+esc(short(purpose(n),17))+'</text>':'';
   const meta=train?'<text x="'+(p.x+12)+'" y="'+(p.y+p.h-7)+'" font-size="10" fill="#78899d">'+esc(short(runMeta(n),30))+'</text>':'';
   nodes+='<g class="rg-node'+(running?' rg-running':'')+(train?' rg-train':'')+(train&&current?' rg-train-current':'')+(hollowEvaluation?' rg-hollow-eval':'')+'" role="button" tabindex="0" aria-label="'+esc([n.title,evaluation?.title,evaluation?.progress,engineeringActivity(n)?runMeta(n):running?'运行中':null].filter(Boolean).join(' · '))+'" aria-pressed="'+active+'" data-rg-node="'+esc(id)+'" data-rg-kind="'+esc(n.kind)+'" data-rg-parent="'+esc(parents.get(id)||'')+'" data-rg-level="'+p.rank+'"><title>'+esc([n.title,evaluation?.title,evaluation?.progress,purpose(n)||n.raw?.description,train?runMeta(n):'',engineeringActivity(n)?.session,engineeringActivity(n)?.updated_at].filter(Boolean).join(' · '))+'</title><rect class="rg-box" x="'+p.x+'" y="'+p.y+'" width="'+p.w+'" height="'+p.h+'" rx="5" fill="'+fill+'" stroke="'+stroke+'" stroke-width="'+(active?1.75:train?1.15:1)+'"/><circle cx="'+(p.x+10)+'" cy="'+(train?p.y+11:p.mid)+'" r="3" '+(hollowEvaluation?'fill="none" stroke="'+c.line+'" stroke-width="1.2" stroke-dasharray="2 1.1"':'fill="'+c.line+'"')+'/><text x="'+(p.x+19)+'" y="'+titleY+'" font-size="'+(train?13:12)+'" font-weight="'+(train?'650':'400')+'" fill="'+(synthetic||train?c.fg:'#52647b')+'">'+esc(titleText)+'</text>'+detailText+meta+'</g>';
   if(expandable(n)){const x=p.x+p.w+11;nodes+='<g class="rg-toggle" role="button" tabindex="0" data-rg-toggle="'+esc(id)+'" aria-label="'+(isOpen(n)?'收起':'展开')+esc(n.title)+'" aria-expanded="'+isOpen(n)+'"><circle cx="'+x+'" cy="'+p.mid+'" r="8" fill="white" stroke="'+c.line+'"/><text x="'+x+'" y="'+(p.mid+4)+'" text-anchor="middle" font-size="12" fill="'+c.fg+'">'+(isOpen(n)?'−':'+')+'</text></g>';}
   if(n.kind==='topic'&&!isOpen(n)&&n.conclusion){const x=p.x+p.w+26;nodes+='<path d="M'+(x-7)+' '+p.mid+' H'+x+'" stroke="'+c.line+'" fill="none"/><rect x="'+x+'" y="'+(p.mid-16)+'" width="150" height="32" rx="5" fill="#fff" stroke="#dce3ec"/><text x="'+(x+8)+'" y="'+(p.mid-1)+'" font-size="11" fill="#596a80">'+esc(short(n.conclusion,16))+'</text><text x="'+(x+8)+'" y="'+(p.mid+11)+'" font-size="9" fill="#8796a9">'+esc(n.status)+'</text>';}
  }
  for(const [id,p] of positions){
   const raw=graph.get(id)?.raw, source=raw?.sourceTrainId, path=raw?.continuation?.parent_checkpoint;
   if(!source||!path)continue;
   const from=positions.get(JSON.stringify(['checkpoint',source,path]));
   if(!from)continue;
   const x=from.x+from.w/2,y=from.y+from.h,tx=p.x+p.w/2,ty=p.y,mid=(y+ty)/2;
   edges+='<path class="rg-wire rg-initialization" d="M'+x+' '+y+' C'+x+' '+mid+' '+tx+' '+mid+' '+tx+' '+ty+'" fill="none" stroke="#7395c1" stroke-width="1.2" stroke-dasharray="5 3" marker-end="url(#rg-arrow)"><title>继承训练权重</title></path>';
  }
  const noData=q('.rg-no-data');noData.hidden=positions.size>0;
  if(!positions.size)noData.textContent=ctx?.catalogSettled?'当前范围暂无可显示的关系。可在实验导航切换记录范围。':'正在读取实验关系…';
  world.innerHTML='<defs><marker id="rg-arrow" markerWidth="5" markerHeight="5" refX="4" refY="2.5" orient="auto"><path d="M0 0 L5 2.5 L0 5" fill="#91a0b4"/></marker></defs>'+guides+bands+edges+nodes;
  q('.rg-toolbar [data-cmd="focus"]').textContent=focus?'退出聚焦':activeTrain?'聚焦训练':'聚焦分支';
  host.querySelectorAll('[data-depth]').forEach(b=>b.setAttribute('aria-pressed',String(Number(b.dataset.depth)===mode)));
  q('.rg-save').textContent=message;q('.rg-save').classList.toggle('error',failed);
  transform();
 }
 function transform(){world.setAttribute('transform','translate('+tx+' '+ty+') scale('+zoom+')');q('.rg-zoom span').textContent=Math.round(zoom*100)+'%';}
 function fit(readable=mode>0){const w=svg.clientWidth,h=svg.clientHeight;if(!w||!h)return;zoom=Math.max(readable ? .65 : .12,Math.min(1.12,(w-50)/bounds.w,(h-85)/bounds.h));tx=Math.max(25,(w-bounds.w*zoom)/2);ty=Math.max(40,(h-bounds.h*zoom)/2);transform();}
 function ensure(id){const p=positions.get(id);if(!p)return;const w=svg.clientWidth,h=svg.clientHeight;if(tx+p.x*zoom<15||tx+(p.x+p.w)*zoom>w-15)tx=w/2-(p.x+p.w/2)*zoom;if(ty+p.y*zoom<25||ty+(p.y+p.h)*zoom>h-45)ty=h/2-p.mid*zoom;transform();}
 function zoomTo(z,x=svg.clientWidth/2,y=svg.clientHeight/2){z=Math.max(.12,Math.min(3,z));tx=x-(x-tx)*z/zoom;ty=y-(y-ty)*z/zoom;zoom=z;transform();}
 function choose(id){const n=graph.get(id);if(!n||busy||callbacks.blocked())return;selected=id; shell.classList.remove('rg-hide-right');if(n.raw){lastReal=id;callbacks.choose(id);}else{callbacks.virtual();draw();detail();}ensure(id);}
 function toggle(id){const n=graph.get(id);if(!n||callbacks.blocked())return;const was=isOpen(n);if(was){open.delete(id);closed.add(id);if(chain(selected).includes(id)&&selected!==id)choose(id);}else{open.add(id);closed.delete(id);if(n.kind==='train'){pendingExpand=id;callbacks.load(n.raw);}}draw();if(!was){const child=n.kids[0];if(child)ensure(child);}detail();}
 function report(msg,error=false){message=msg;failed=error;q('.rg-save').textContent=msg;q('.rg-save').classList.toggle('error',error);}
 async function read(force=false){if(reading||busy||(!force&&Date.now()-loadedAt<40000))return;reading=true;try{const r=await fetch('/api/research-graph',{cache:'no-store'});const value=await r.json();if(!r.ok||value.error)throw Error(value.error||'HTTP '+r.status);if(!value||!Array.isArray(value.items)||!Array.isArray(value.links)||!Array.isArray(value.styles))throw Error('图谱响应格式不正确');const changed=!ready||data.revision!==value.revision;data=value;ready=true;loadedAt=Date.now();report('研究图谱已同步');if(changed&&ctx){build();if(!graph.has(selected))selected=ctx.selected;reveal(selected);if(graph.get(selected)?.raw&&selected!==ctx.selected){lastReal=selected;callbacks.choose(selected);}else{draw();detail(true);}}}catch(e){ready=false;report('研究图谱不可写：'+e.message,true);}finally{reading=false;if(ctx&&graph.has(selected)&&!boxEditing())detail(true);}}
 async function change(fn){if(!ready||busy||reading||callbacks.blocked()){report('图谱正在同步、保存或有其他操作，请重试',true);return;}busy=true;const priorSelected=selected;const draft=JSON.parse(JSON.stringify(data));try{fn(draft);const r=await fetch('/api/research-graph',{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify(draft)});const value=await r.json();if(!r.ok||value.error)throw Error(value.error||'HTTP '+r.status);data=value;loadedAt=Date.now();report('已保存研究图谱');busy=false;build();if(!graph.has(selected))selected=ctx.selected;reveal(selected);if(graph.get(selected)?.raw&&selected!==ctx.selected){lastReal=selected;callbacks.choose(selected);}else{draw();detail();ensure(selected);}}catch(e){selected=priorSelected;report('未保存：'+e.message+'；请点 ↻ 核对',true);ready=false;busy=false;draw();detail();}finally{busy=false;}}
 function addNode(){const n=graph.get(selected);if(!n)return;const version=chain(n.id).find(id=>['version','engineering'].includes(graph.get(id).kind));const parent=n.kind==='topic'?n.id:['version','engineering'].includes(n.kind)?n.id:topic(n.id);const t=graph.get(parent);const isTopic=!t||t.kind!=='topic';if(!version&&t?.id!==PAPER_TOPIC)return;const id='rg-'+(globalThis.crypto?.randomUUID?.()||Date.now().toString(36)+'-'+(++serial)+'-'+Math.random().toString(36).slice(2));void change(d=>{d.items.push({id,kind:isTopic?'topic':'scheme',parent:isTopic?version:parent,scope,title:isTopic?'新研究主题':'新实验方案',note:'',conclusion:'',status:'待验证',color:isTopic?d.items.filter(i=>i.parent===version).length%5:null});selected=id;open.add(parent||version);closed.delete(parent||version);});}
 function patch(n,field,value){return change(d=>{if(!n.raw){const item=d.items.find(i=>i.id===n.id);if(item)item[field]=value;}else{let s=d.styles.find(i=>i.scope===scope&&i.record===n.id);if(!s){s={scope,record:n.id,color:null,note:''};d.styles.push(s);}s[field]=value;if(field==='note')s.note_set=true;}});}
 function boxEditing(){return !!document.activeElement?.closest('.rg-editor,.rg-membership');}
 function detail(preserve=false){
  const n=graph.get(selected);if(!n)return;const box=callbacks.inspector(), editing=document.activeElement?.closest('.rg-editor,.rg-membership');if(preserve&&box.contains(editing)&&(editing?.dataset.id===n.id||editing?.dataset.line===n.id)&&ready)return;
  if(n.raw){if(ctx.selected!==n.id)return;box.querySelectorAll('.rg-editor,.rg-membership').forEach(e=>e.remove());}else{box.innerHTML='<div class="identity"><h3>'+esc(n.title)+'</h3><div class="rg-conclusion">'+(n.kind==='topic'?'研究主题':n.kind==='scheme'?'实验方案':'按记录来源分组')+'</div></div>';if(['topic','scheme'].includes(n.kind))window.ResearchLineMemory?.add(box.querySelector('.identity'),n);}
  const el=document.createElement('section');el.className='rg-editor';el.dataset.id=n.id;
  const editable=!n.raw&&n.kind!=='lineage', p=parents.get(n.id), style=n.style||{}, col=color(n);
  const field=(label,key,value,multi=false)=>'<label>'+label+(multi?'<textarea data-field="'+key+'" maxlength="4000">'+esc(value)+'</textarea>':'<input data-field="'+key+'" maxlength="'+(key==='title'?120:4000)+'" value="'+esc(value)+'">')+'</label>';
  el.innerHTML=(editable?field('节点名称','title',n.title):'')+(n.kind==='topic'?field('研究结论','conclusion',n.conclusion)+'<label>研究状态<select data-field="status">'+statuses.map(s=>'<option '+(n.status===s?'selected':'')+'>'+s+'</option>').join('')+'</select></label>':'')+'<label>图谱颜色</label><div class="rg-colors">'+colors.map((c,i)=>'<button data-color="'+i+'" title="'+c.name+'" aria-label="'+c.name+'" aria-pressed="'+(c===col)+'" style="background:'+c.bg+';border-color:'+c.line+';color:'+c.fg+'">'+(c===col?'✓':'')+'</button>').join('')+'</div>'+(editable||n.raw&&n.id!=='documents'?field('用途（一句话）','note',n.raw?(purpose(n)):n.note,true):'')+(expandable(n)?'<button data-edit="toggle">'+(isOpen(n)?'− 收起下级':'＋ 展开下级')+'</button>':'')+(['version','engineering','topic'].includes(n.kind)?'<button data-edit="add">＋ 新建子节点</button>':'')+'<button data-edit="focus">'+(focus?'退出聚焦':'聚焦所属分支')+'</button>';
  if(['version','engineering'].includes(n.kind)&&!n.kids.some(id=>graph.get(id).kind==='topic'))el.innerHTML+='<button data-edit="starter">'+(scope==='b1k2026'?'整理现有实验':'建立初始研究主题')+'</button>';
  if(n.kind==='scheme'){
   if(!chain(n.id).some(id=>graph.get(id).kind==='engineering'))el.innerHTML+='<button data-edit="newtrain">新建训练 ↗</button>';
   const ver=chain(n.id).find(id=>graph.get(id).kind==='version');const options=scopedItems().filter(x=>x.kind==='topic'&&x.parent===ver&&x.id!==p);if(options.length)el.innerHTML+='<label>调整研究分组<select data-move-topic><option value="">选择主题</option>'+options.map(x=>'<option value="'+esc(x.id)+'">'+esc(x.title)+'</option>').join('')+'</select></label>';
   const version=ctx.nodes.get(ver), avail=(version?.children||[]).map(id=>ctx.nodes.get(id)).filter(x=>x&&ctx.scope(x.id)&&['train','checkpoint','group','engineering_run'].includes(x.kind)&&parents.get(x.id)!==n.id);
   if(avail.length)el.innerHTML+='<label>关联已有实验<select data-attach><option value="">选择真实记录</option>'+avail.map(x=>'<option value="'+esc(x.id)+'">'+esc(x.title+' · '+(x.description||x.raw?.notes||''))+'</option>').join('')+'</select></label>';
  }
  if(n.raw&&['train','checkpoint','group','engineering_run'].includes(n.kind)&&['version','engineering'].includes(ctx.nodes.get(n.raw.parent)?.kind)){
   const ver=rootVersion(n.raw), items=scopedItems(), topics=items.filter(x=>x.kind==='topic'&&x.parent===ver);
   const membership=document.createElement('section');membership.className='rg-membership';membership.dataset.id=n.id;
   membership.innerHTML='<label>研究归属<select data-move-run><option value="">按原始谱系（不指定方案）</option>'+topics.map(t=>'<optgroup label="'+esc(t.title)+'">'+items.filter(x=>x.kind==='scheme'&&x.parent===t.id).map(x=>'<option value="'+esc(x.id)+'" '+(p===x.id?'selected':'')+'>'+esc(t.title+' / '+x.title)+'</option>').join('')+'<option value="new:'+esc(t.id)+'">＋ 新建方案并归入此主题</option></optgroup>').join('')+'</select></label>';
   const identity=box.querySelector('.identity');if(identity)identity.after(membership);else box.prepend(membership);
  }
  if(editable)el.innerHTML+='<button data-edit="remove">移除研究节点（保留真实记录）</button>';
  if(n.kind==='lineage')el.innerHTML='<p>'+esc(n.hint)+'</p>'+el.innerHTML;
  const noteField=el.querySelector('[data-field="note"]');
  if(n.kind==='checkpoint')noteField?.closest('label').remove();
  if(noteField&&n.kind!=='checkpoint'){
   const key=JSON.stringify([scope,n.id]),original=noteField.value,training=trainingKind(n);
   noteField.value=noteDrafts.get(key)??original;
   const label=noteField.closest('label');label.firstChild.textContent=training?'实验备注':'用途（一句话）';
   noteField.placeholder='用一句话说明本次实验目的';
   const actions=document.createElement('div');actions.className='rg-note-actions';
   const save=document.createElement('button');save.type='button';save.textContent=training?'保存':'保存用途';
   const status=document.createElement('small');status.setAttribute('role','status');
   const paint=()=>{save.disabled=!ready||busy||reading||noteField.value===original;status.textContent=noteField.value!==original?'未保存':'';};
   actions.append(save,status);label.after(actions);paint();
   noteField.oninput=()=>{noteDrafts.set(key,noteField.value);paint();};
   save.onclick=async()=>{
    const current=graph.get(n.id);if(!current||purpose(current)!==original){status.textContent='备注已被其他会话修改，请重新核对';return;}
    const value=noteField.value;save.disabled=true;noteField.readOnly=true;status.textContent='保存中…';
    await patch(n,'note',value);
    const saved=data.styles.find(x=>x.scope===JSON.parse(key)[0]&&x.record===n.id)?.note??data.items.find(x=>x.id===n.id)?.note;
    if(saved===value&&ready){if(noteDrafts.get(key)===value){noteDrafts.delete(key);noteEditors.delete(key);}if(selected===n.id)detail();}
    else if(selected===n.id){const field=box.querySelector('.rg-editor [data-field="note"]');if(field)field.readOnly=false;const message=box.querySelector('.rg-note-actions [role=status]');if(message)message.textContent='未保存，草稿已保留；请刷新重试';}
   };
   if(training){
    const annotation=document.createElement('div');annotation.className='rg-training-annotation';
    const head=document.createElement('div');head.className='rg-note-head';
    const heading=document.createElement('span');heading.textContent='实验备注';
    const toggleEdit=document.createElement('button');toggleEdit.type='button';toggleEdit.className='rg-note-edit';toggleEdit.textContent='编辑';toggleEdit.setAttribute('aria-label','编辑实验备注');
    const preview=document.createElement('p');preview.className='rg-note-preview';preview.textContent=original||'暂无备注';
    const editor=document.createElement('div');editor.className='rg-note-form';editor.hidden=!noteEditors.has(key);preview.hidden=!editor.hidden;toggleEdit.hidden=!editor.hidden;
    label.firstChild.textContent='';noteField.setAttribute('aria-label','实验备注');noteField.rows=2;
    const cancel=document.createElement('button');cancel.type='button';cancel.textContent='取消';cancel.className='rg-note-cancel';actions.prepend(cancel);
    toggleEdit.onclick=()=>{noteEditors.add(key);editor.hidden=false;preview.hidden=true;toggleEdit.hidden=true;noteField.focus();};
    cancel.onclick=()=>{if(busy)return;noteDrafts.delete(key);noteEditors.delete(key);detail();};
    head.append(heading,toggleEdit);editor.append(label,actions);annotation.append(head,preview,editor);
    const appearance=document.createElement('details');appearance.className='rg-appearance';appearance.innerHTML='<summary>图谱设置</summary>';appearance.append(...el.childNodes);el.append(annotation,appearance);
   }
  }
  const engineering=engineeringRecord(n), activity=engineeringActivity(n);
  if(typeof engineering?.agent_session==='string'&&engineering.agent_session.trim()){
   el.insertAdjacentHTML('beforeend','<dl class="kv rg-agent-activity"><dt>Agent Session</dt><dd>'+esc(engineering.agent_session)+'</dd><dt>最近进展</dt><dd>'+esc(engineering.agent_updated_at||'未记录')+'</dd><dt>会话活动</dt><dd>'+(activity?(activity.fresh?'Agent处理中':'Agent待核对'):'未标记活动')+'</dd></dl>');
  }
  const anchor=box.querySelector('.rg-membership')||box.querySelector('.identity');if(trainingKind(n)&&anchor)anchor.after(el);else box.append(el);
  el.querySelectorAll('[data-field]').forEach(e=>{e.disabled=!ready;e.onchange=()=>{if(e.dataset.field==='note')return;if(e.dataset.field==='title'&&!e.value.trim()){e.value=n.title;return;}void patch(n,e.dataset.field,e.value.trim());};});
  el.querySelectorAll('[data-color]').forEach(e=>{e.disabled=!ready||n.kind==='lineage'||n.raw&&n.id==='documents';e.onclick=()=>patch(n,'color',Number(e.dataset.color));});
  function relink(record,scheme){void change(d=>{d.links=d.links.filter(l=>!(l.scope===scope&&l.record===record));if(scheme)d.links.push({scope,record,scheme});});}
  const mv=box.querySelector('[data-move-run]');if(mv){mv.disabled=!ready;mv.onchange=()=>{
   if(!mv.value.startsWith('new:')){relink(n.id,mv.value);return;}
   const parent=mv.value.slice(4), title=prompt('新实验方案名称（将归入所选主题）')?.trim();mv.value=p;
   if(!title)return;if(title.length>120){report('方案名称最多120字',true);return;}
   const id='rg-'+(globalThis.crypto?.randomUUID?.()||Date.now().toString(36)+'-'+(++serial)+'-'+Math.random().toString(36).slice(2));
   void change(d=>{d.items.push({id,kind:'scheme',parent,scope,title,note:'',conclusion:'',status:'待验证',color:null});d.links=d.links.filter(l=>!(l.scope===scope&&l.record===n.id));d.links.push({scope,record:n.id,scheme:id});});
  };}
  const at=el.querySelector('[data-attach]');if(at){at.disabled=!ready;at.onchange=()=>{if(at.value)relink(at.value,n.id);};}
  const mt=el.querySelector('[data-move-topic]');if(mt){mt.disabled=!ready;mt.onchange=()=>{if(mt.value)patch(n,'parent',mt.value);};}
  el.querySelectorAll('[data-edit]').forEach(b=>{b.disabled=['add','remove','starter'].includes(b.dataset.edit)&&!ready;b.onclick=()=>{const a=b.dataset.edit;if(a==='toggle')toggle(n.id);if(a==='focus')doFocus();if(a==='add')addNode();if(a==='newtrain')callbacks.newTraining(n.id);if(a==='starter'&&scope==='b1k2026'){void change(d=>{const seed={"revision":0,"items":[{"id":"rg-v00-lr","kind":"topic","parent":"[\"version\",\"V0.0\"]","scope":"b1k2026","title":"基线与学习率","note":"比较不同学习率和调度方式","color":0,"status":"已有结果","conclusion":"1e-4验证损失更低，完整任务仍未成功"},{"id":"rg-v00-lr-values","kind":"scheme","parent":"rg-v00-lr","scope":"b1k2026","title":"学习率对照","note":"检查学习率是否影响训练效果","color":null,"status":"待验证","conclusion":""},{"id":"rg-v00-lr-scheduler","kind":"scheme","parent":"rg-v00-lr","scope":"b1k2026","title":"调度器对照","note":"比较恒定与余弦学习率","color":null,"status":"待验证","conclusion":""},{"id":"rg-v00-data","kind":"topic","parent":"[\"version\",\"V0.0\"]","scope":"b1k2026","title":"采样与训练预算","note":"检查数据采样与训练时间的影响","color":3,"status":"已有结果","conclusion":"Stride8验证损失略低，续训待验证"},{"id":"rg-v00-stride","kind":"scheme","parent":"rg-v00-data","scope":"b1k2026","title":"Stride8采样对照","note":"检查减少观察采样间隔的影响","color":null,"status":"待验证","conclusion":""},{"id":"rg-v00-stage","kind":"topic","parent":"[\"version\",\"V0.0\"]","scope":"b1k2026","title":"阶段任务拆解","note":"检查机器人能否独立完成基本操作","color":1,"status":"验证中","conclusion":"单阶段专项能力待验证"},{"id":"rg-v00-stage-single","kind":"scheme","parent":"rg-v00-stage","scope":"b1k2026","title":"单阶段专项训练","note":"分别训练开门、抓袋和开机能力","color":null,"status":"待验证","conclusion":""},{"id":"rg-eng-speed","kind":"topic","parent":"[\"engineering\",\"b1k2026\"]","scope":"b1k2026","title":"训练性能优化","note":"减少训练等待时间，提高计算效率","color":2,"status":"已有结果","conclusion":"已记录单卡、双卡与流水线测试"},{"id":"rg-eng-batch","kind":"scheme","parent":"rg-eng-speed","scope":"b1k2026","title":"批次与计算效率","note":"比较不同批次和计算方式的速度","color":null,"status":"待验证","conclusion":""},{"id":"rg-eng-pipeline","kind":"scheme","parent":"rg-eng-speed","scope":"b1k2026","title":"数据流水线","note":"减少读取数据时的等待","color":null,"status":"待验证","conclusion":""},{"id":"rg-eng-eval","kind":"topic","parent":"[\"engineering\",\"b1k2026\"]","scope":"b1k2026","title":"评估链路验收","note":"检查阶段评估是否真实可靠","color":3,"status":"验证中","conclusion":"已完成四阶段认证，继续核验其他阶段"},{"id":"rg-eng-stage","kind":"scheme","parent":"rg-eng-eval","scope":"b1k2026","title":"阶段快照与认证","note":"检查阶段起点是否可以恢复","color":null,"status":"待验证","conclusion":""},{"id":"rg-eng-lifecycle","kind":"scheme","parent":"rg-eng-eval","scope":"b1k2026","title":"闭环与暂停恢复","note":"检查评估过程能否记录和续跑","color":null,"status":"待验证","conclusion":""}],"links":[{"scope":"b1k2026","record":"[\"train\",\"a100\",\"b1k2026__v0__v00__train001\",\"baseline\"]","scheme":"rg-v00-lr-values"},{"scope":"b1k2026","record":"[\"train\",\"a100\",\"b1k2026__v0__v00__train002\",\"baseline\"]","scheme":"rg-v00-lr-values"},{"scope":"b1k2026","record":"[\"train\",\"a100\",\"b1k2026__v0__v00__train003\",\"baseline\"]","scheme":"rg-v00-lr-values"},{"scope":"b1k2026","record":"[\"train\",\"a100\",\"b1k2026__v0__v00__train004\",\"baseline\"]","scheme":"rg-v00-lr-scheduler"},{"scope":"b1k2026","record":"[\"train\",\"a100\",\"b1k2026__v0__v00__train005\",\"baseline\"]","scheme":"rg-v00-stride"},{"scope":"b1k2026","record":"[\"train\",\"a100\",\"b1k2026__v0__v00__train007\",\"baseline\"]","scheme":"rg-v00-stage-single"},{"scope":"b1k2026","record":"[\"engineering_run\",\"b1k2026\",\"eng001\"]","scheme":"rg-eng-batch"},{"scope":"b1k2026","record":"[\"engineering_run\",\"b1k2026\",\"eng002\"]","scheme":"rg-eng-batch"},{"scope":"b1k2026","record":"[\"engineering_run\",\"b1k2026\",\"eng003\"]","scheme":"rg-eng-batch"},{"scope":"b1k2026","record":"[\"engineering_run\",\"b1k2026\",\"eng004\"]","scheme":"rg-eng-batch"},{"scope":"b1k2026","record":"[\"engineering_run\",\"b1k2026\",\"eng005\"]","scheme":"rg-eng-batch"},{"scope":"b1k2026","record":"[\"engineering_run\",\"b1k2026\",\"eng006\"]","scheme":"rg-eng-batch"},{"scope":"b1k2026","record":"[\"engineering_run\",\"b1k2026\",\"eng007\"]","scheme":"rg-eng-pipeline"},{"scope":"b1k2026","record":"[\"engineering_run\",\"b1k2026\",\"eng008\"]","scheme":"rg-eng-stage"},{"scope":"b1k2026","record":"[\"engineering_run\",\"b1k2026\",\"eng009\"]","scheme":"rg-eng-lifecycle"}],"styles":[{"scope":"b1k2026","record":"[\"train\",\"a100\",\"b1k2026__v0__v00__train001\",\"baseline\"]","color":null,"note":"原始基线，学习率1e-4"},{"scope":"b1k2026","record":"[\"train\",\"a100\",\"b1k2026__v0__v00__train002\",\"baseline\"]","color":null,"note":"比较降低学习率是否有效"},{"scope":"b1k2026","record":"[\"train\",\"a100\",\"b1k2026__v0__v00__train003\",\"baseline\"]","color":null,"note":"比较中间学习率，训练异常终止"},{"scope":"b1k2026","record":"[\"train\",\"a100\",\"b1k2026__v0__v00__train004\",\"baseline\"]","color":null,"note":"比较恒定学习率是否有效"},{"scope":"b1k2026","record":"[\"train\",\"a100\",\"b1k2026__v0__v00__train005\",\"baseline\"]","color":null,"note":"检查每8帧取样能否改善训练"},{"scope":"b1k2026","record":"[\"train\",\"a100\",\"b1k2026__v0__v00__train007\",\"baseline\"]","color":null,"note":"检查机器人能否独立启动微波炉"}]};const items=seed.items.filter(x=>x.kind==='topic'&&x.parent===n.id);const ids=new Set(items.map(x=>x.id));const children=seed.items.filter(x=>x.kind==='scheme'&&ids.has(x.parent));const schemes=new Set(children.map(x=>x.id));for(const item of [...items,...children])if(!d.items.some(x=>x.id===item.id))d.items.push(item);for(const link of seed.links.filter(x=>schemes.has(x.scheme)&&ctx.nodes.has(x.record)))if(!d.links.some(x=>x.scope===link.scope&&x.record===link.record))d.links.push(link);for(const style of seed.styles.filter(x=>ctx.nodes.has(x.record)))if(!d.styles.some(x=>x.scope===style.scope&&x.record===style.record))d.styles.push(style);});}else if(a==='starter'){void change(d=>{for(const [i,title] of (n.kind==='engineering'?['训练性能优化','训练链路验收','评估链路验收']:['基线与学习率','采样与训练预算','阶段任务拆解']).entries()){const id='rg-'+(globalThis.crypto?.randomUUID?.()||Date.now().toString(36)+'-'+(++serial)+'-'+Math.random().toString(36).slice(2));d.items.push({id,kind:'topic',parent:n.id,scope,title,note:'',conclusion:'',status:'待整理',color:i%5});}});}if(a==='remove'&&confirm('移除研究节点？真实训练、权重与评估不会删除。')){void change(d=>{const ids=new Set([n.id,...d.items.filter(x=>x.parent===n.id).map(x=>x.id)]);d.items=d.items.filter(x=>!ids.has(x.id));d.links=d.links.filter(x=>!ids.has(x.scheme));selected=parents.get(n.id);});}};});
 }
 function doFocus(){if(focus){focus=null;draw();fit();detail();return;}focus=owner(selected)||topic(selected)||selected;if(!focus)return;open.add(focus);closed.delete(focus);if(graph.get(focus)?.kind==='train'){pendingExpand=focus;callbacks.load(graph.get(focus).raw);}draw();fit();detail();}
 function setMode(v){if(callbacks.blocked())return;mode=v;open.clear();closed.clear();focus=null;if(selected&&!graph.get(selected)?.raw&&v===0)selected=chain(selected).find(id=>graph.get(id).kind==='topic')||roots[0];if(v===0)selected=roots[0]||selected;draw();if(!positions.has(selected))selected=chain(selected).reverse().find(id=>positions.has(id))||roots[0];const n=graph.get(selected);if(n?.raw){lastReal=n.id;callbacks.choose(n.id);}else{callbacks.virtual();detail();}if(v===2)report('完整谱系显示已读取记录；点击训练节点可核对全部权重。');fit(v>0);if(v===2)ensure(selected);}
 host.onclick=e=>{const depth=e.target.closest('[data-depth]'), cmd=e.target.closest('[data-cmd]'), toggleEl=e.target.closest('[data-rg-toggle]'), nodeEl=e.target.closest('[data-rg-node]');if(depth){setMode(Number(depth.dataset.depth));return;}if(toggleEl){toggle(toggleEl.dataset.rgToggle);return;}if(nodeEl){choose(nodeEl.dataset.rgNode);return;}if(!cmd)return;switch(cmd.dataset.cmd){case'add':addNode();break;case'focus':doFocus();break;case'fit':fit();break;case'plus':zoomTo(zoom*1.2);break;case'minus':zoomTo(zoom/1.2);break;case'right':shell.classList.toggle('rg-hide-right');requestAnimationFrame(()=>fit());break;case'refresh':void read(true);break;}};
 svg.addEventListener('keydown',e=>{const n=e.target.closest('[data-rg-node],[data-rg-toggle]');if(n&&['Enter',' '].includes(e.key)){e.preventDefault();n.dataset.rgToggle?toggle(n.dataset.rgToggle):choose(n.dataset.rgNode);}if(e.key==='Escape'&&focus){focus=null;draw();fit();}});
 svg.addEventListener('contextmenu',e=>{const n=e.target.closest('[data-rg-node]');if(!n)return;e.preventDefault();choose(n.dataset.rgNode);menu.innerHTML='<button data-menu="toggle">展开 / 折叠</button><button data-menu="color">设置颜色</button><button data-menu="add">新建子节点</button><button data-menu="focus">聚焦分支</button>';menu.hidden=false;menu.style.left=Math.min(e.clientX,innerWidth-180)+'px';menu.style.top=Math.min(e.clientY,innerHeight-160)+'px';});
 menu.onclick=e=>{const a=e.target.dataset.menu;menu.hidden=true;if(a==='toggle')toggle(selected);if(a==='focus')doFocus();if(a==='add')addNode();if(a==='color')callbacks.inspector().querySelector('.rg-colors')?.scrollIntoView({block:'nearest'});};
 document.addEventListener('click',e=>{if(!menu.contains(e.target))menu.hidden=true;});
 let lastSize='';new ResizeObserver(()=>{const size=svg.clientWidth+'/'+svg.clientHeight;if(lastSize!==size){if(!lastSize||!initialized)fit();lastSize=size;}}).observe(svg);
 let drag=null;svg.addEventListener('pointerdown',e=>{if(e.button!==0||e.target.closest('.rg-node,.rg-toggle'))return;drag={x:e.clientX,y:e.clientY,tx,ty};svg.setPointerCapture(e.pointerId);svg.style.cursor='grabbing';});
 svg.addEventListener('pointermove',e=>{if(drag){tx=drag.tx+e.clientX-drag.x;ty=drag.ty+e.clientY-drag.y;transform();}});for(const evt of ['pointerup','pointercancel'])svg.addEventListener(evt,()=>{drag=null;svg.style.cursor='';});
 svg.addEventListener('wheel',e=>{e.preventDefault();const r=svg.getBoundingClientRect();zoomTo(zoom*Math.exp(-e.deltaY*.0015),e.clientX-r.left,e.clientY-r.top);},{passive:false});
 return {update(next,{revealReal=false}={}){
   ctx=next;const version=next.benchmark==='b1k2026'?'b1k2026-'+(next.experimentKind||'all'):rootVersion(ctx.nodes.get(ctx.selected));const changedScope=scope!==ctx.benchmark,changedVersion=version!==lastVersion;scope=ctx.benchmark;lastVersion=version;
   if(changedScope||changedVersion){focus=null;mode=0;open.clear();closed.clear();selected=null;lastReal=null;}
   build();
   if(revealReal||ctx.selected!==lastReal&&initialized){lastReal=ctx.selected;reveal(ctx.selected);}
   if(!selected||!graph.has(selected)){selected=ctx.selected&&graph.has(ctx.selected)?ctx.selected:roots[0];lastReal=ctx.selected;reveal(selected);}
   draw();
   if(!graph.get(selected)?.raw){callbacks.virtual();detail(true);}else if(selected===ctx.selected)detail(true);
   if(!initialized||changedScope||changedVersion){requestAnimationFrame(()=>fit(mode>0));initialized=roots.length>0;}else if(revealReal)ensure(selected);
   if(pendingExpand){const n=graph.get(pendingExpand);if(n?.kids.length){ensure(n.kids[0]);pendingExpand=null;}}
   void read();
 }, redrawDetail:detail, isVirtual:()=>!!graph.get(selected)&&!graph.get(selected).raw};
}
window.ResearchGraph={create};
})();
