// The daily log is independent of scientific approval. No scheduler calls.
const api = '/api/paper-plan-review/roadmap';
const labels = {planned:'计划中', in_progress:'进行中', done:'已完成', blocked:'受阻'};

export function localDay(now = new Date()) {
  return [String(now.getFullYear()).padStart(4, '0'), String(now.getMonth()+1).padStart(2, '0'),
    String(now.getDate()).padStart(2, '0')].join('-');
}
export function entryFields(values) {
  const split = text => [...new Set(text.split(/[\s,，]+/u).filter(Boolean))];
  return {date:values.date, title:values.title.trim(), status:values.status,
    prs:[...new Set(split(values.prs).map(pr => pr.replace(/^#/, '')))],
    experiments:split(values.experiments), conclusion:values.conclusion.trim()};
}
export function ordered(groups, ascending) {
  return [...groups].sort((a,b) => (ascending ? 1 : -1) * a.date.localeCompare(b.date));
}
const el = (tag, text) => {
  const node = document.createElement(tag);
  if (text !== undefined) node.textContent = text;
  return node;
};
function button(text, action) {
  const node=el('button',text); node.type='button'; node.onclick=action; return node;
}
const option = (value, text) => {
  const node=el('option',text); node.value=value; return node;
};

export function prLink(value) {
  const digits=String(value).match(/^#?([1-9][0-9]{0,9})$/)?.[1];
  return digits ? 'https://github.com/goudan009/memory_vla/pull/'+digits : null;
}

export function timeline(groups, state='all', term='', ascending=false) {
  const counts={all:0,in_progress:0,planned:0,done:0,blocked:0};
  const needle=term.trim().toLowerCase();
  const visible=ordered(groups,ascending).map(({date,entries})=>({date,entries:entries.filter(row=>{
    counts.all++; counts[row.status]++;
    return (state==='all'||state===row.status) && [row.title,row.conclusion,
      ...row.prs.map(n=>'PR #'+n),...row.experiments].some(s=>s.toLowerCase().includes(needle));
  })})).filter(g=>g.entries.length);
  return {counts,visible};
}

export function deleteRequest(scope,row,confirmed) {
  return confirmed===true ? {scope,id:row.id,expected_version:row.version,action:'delete'} : null;
}
const fieldsOf=({date,title,status,prs,experiments,conclusion})=>({date,title,status,prs,experiments,conclusion});
const named=(tag,cls,text)=>{const n=el(tag,text);n.className=cls;return n;};
const randomId=()=>Array.from(crypto.getRandomValues(new Uint8Array(16)),b=>b.toString(16).padStart(2,'0')).join('');

export function mount(container,scope,json) {
  const filters=named('div','road-filters'), bar=named('div','road-bar'), editor=el('div'),
    list=named('div','road-timeline'), note=named('p','ppr-live');
  note.setAttribute('role','status');
  const order=el('select'), search=el('input'), collapsed=new Set(), chips=new Map();
  search.type='search'; search.placeholder='搜索标题、结论、PR 或实验'; search.setAttribute('aria-label','搜索路线');
  order.setAttribute('aria-label','日期排序');
  order.append(option('desc','最新在前'),option('asc','最早在前'));
  let groups=[], filter='all', busy=false, editing=false, loaded=false;
  const add=button('+ 新增路线',()=>edit()), refresh=button('刷新',()=>load()); add.className='ppr-primary';
  for(const key of ['all','in_progress','planned','done','blocked']) {
    const chip=button('',()=>{filter=key;draw();});filters.append(chip);chips.set(key,chip);
  }
  filters.setAttribute('role','group');filters.setAttribute('aria-label','按状态筛选');
  bar.append(search,order,add,refresh);
  function draw() {
    const {counts,visible}=timeline(groups,filter,search.value,order.value==='asc');
    for(const [k,b] of chips) {
      b.textContent=(labels[k]||'全部')+' '+counts[k]; b.setAttribute('aria-pressed',String(k===filter));
    }
    refresh.disabled=busy||editing; add.disabled=busy||editing||!loaded;
    list.replaceChildren();
    if(!visible.length && loaded)list.append(el('p',groups.length?'没有匹配的路线。':'暂无每日路线。'));
    for(const {date,entries} of visible) {
      const header=el('h4'), section=named('section','road-day');
      const day=button(date+(date===localDay()?'（今天）':'')+' · '+entries.length+' 条',()=>{
        if(collapsed.has(date))collapsed.delete(date);else collapsed.add(date);
        draw(); [...list.querySelectorAll('h4 button')].find(n=>n.dataset.date===date)?.focus();
      });
      day.dataset.date=date; day.setAttribute('aria-expanded',String(!collapsed.has(date)));
      header.append(day); section.append(header); list.append(section);
      if(collapsed.has(date))continue;
      for(const row of entries) {
        const card=named('article','road-card'), top=named('div','road-top'), status=el('select');
        status.className='road-status';status.dataset.state=row.status;
        status.setAttribute('aria-label','快捷状态：'+row.title);
        for(const [s,label] of Object.entries(labels))status.append(option(s,label));
        status.value=row.status;
        status.onchange=()=>{const next=status.value;status.value=row.status;
          void persist({scope,id:row.id,expected_version:row.version,entry:{...fieldsOf(row),status:next}},'状态已更新。');};
        const editBtn=button('编辑路线',()=>edit(row)), del=button('删除',()=>{
          const payload=deleteRequest(scope,row,window.confirm('确定删除「'+row.title+'」？此操作不可撤销。'));
          if(payload)void persist(payload,'路线已删除。');
        });
        for(const n of [editBtn,del,status])n.disabled=busy||editing||!loaded;
        top.append(status,editBtn,del); card.append(top,el('strong',row.title));
        if(row.conclusion)card.append(named('p','road-conclusion',row.conclusion));
        const refs=named('div','road-refs');
        for(const pr of row.prs){const href=prLink(pr);if(!href)continue;
          const a=el('a','PR #'+pr);a.href=href;a.target='_blank';a.rel='noopener noreferrer';refs.append(a);}
        for(const id of row.experiments)refs.append(el('span',id));
        if(refs.childNodes.length)card.append(refs);section.append(card);
      }
    }
  }
  async function read() {
    const out=await json(api+'?'+new URLSearchParams(scope));
    if(!Array.isArray(out.groups)||Object.keys(scope).some(k=>out[k]!==scope[k]))throw Error('稿件身份不一致。');
    groups=out.groups;loaded=true;
  }
  async function load() {
    if(busy||editing)return;
    busy=true; draw();note.textContent='正在读取每日路线…';
    try{await read();note.textContent='';}
    catch(e){loaded=false;note.textContent=e.message+' 请刷新重试。';}
    finally{busy=false;draw();}
  }
  async function persist(payload,ok,formError=null) {
    if(busy)return;
    busy=true;draw();
    let saved=false;
    try{
      const out=await json(api,{method:'POST',headers:{'Content-Type':'application/json','X-MemoryVLA-Paper-Intent':'edit-roadmap'},body:JSON.stringify(payload)});
      if(Object.keys(scope).some(k=>out[k]!==scope[k]) || (payload.action==='delete'
        ? out.deleted!==payload.id||out.version!==payload.expected_version+1
        : out.entry?.id!==payload.id||out.entry.version!==payload.expected_version+1))throw Error('无法核验写入结果。');
      saved=true;editing=false;editor.replaceChildren();
      await read();note.textContent=ok;
    }catch(e){
      if(saved)loaded=false;
      (saved?note:(formError||note)).textContent=(saved?ok+' ': '')+e.message+' 请刷新核对最新版本。';
    }finally{busy=false;draw();}
  }
  function edit(row) {
    if(busy||editing||!loaded)return;
    editing=true;draw();
    const form=named('form','road-editor'), fields={}, error=named('p','ppr-live road-wide');
    error.setAttribute('role','alert');
    form.append(named('h4','road-wide',row?'编辑路线':'新增路线'));
    function field(k,label,node,value,wide=false,placeholder=''){
      const l=named('label',wide?'road-wide':'',label);
      node.name=k; node.value=value;node.setAttribute('aria-label',label);
      if(placeholder)node.placeholder=placeholder;
      fields[k]=node;l.append(node);form.append(l);
    }
    const date=el('input'), status=el('select'), title=el('input'), conclusion=el('textarea');
    date.type='date';date.required=title.required=true;title.maxLength=160;conclusion.maxLength=1000;conclusion.rows=3;
    for(const [s,label] of Object.entries(labels))status.append(option(s,label));
    field('date','日期',date,row?.date??localDay());field('status','状态',status,row?.status??'planned');
    field('title','标题',title,row?.title??'',true);
    field('prs','关联 PR',el('input'),row?.prs.join(', ')??'',false,'如 #119, #123');
    field('experiments','实验 ID',el('input'),row?.experiments.join(', ')??'',false,'如 eval088, T005');
    field('conclusion','简要结论',conclusion,row?.conclusion??'',true,'记录观察结果或下一步');
    const close=()=>{if(busy)return;editing=false;editor.replaceChildren();draw();add.focus();};
    const actions=named('div','road-wide road-buttons'), cancel=button('取消编辑',close), save=el('button','保存路线');
    save.type='submit';save.className='ppr-primary';actions.append(save,cancel);form.append(error,actions);
    const id=row?.id??randomId();
    form.onkeydown=e=>{
      if(e.key==='Escape'){e.preventDefault();e.stopPropagation();close();}
      if(e.key==='Enter'&&(e.ctrlKey||e.metaKey)){e.preventDefault();if(!busy)form.requestSubmit();}
    };
    form.onsubmit=async e=>{
      e.preventDefault();if(busy)return;
      const entry=entryFields(Object.fromEntries(Object.entries(fields).map(([k,n])=>[k,n.value])));
      const controls=[...Object.values(fields),save,cancel];
      controls.forEach(n=>n.disabled=true);
      await persist({scope,id,expected_version:row?.version??0,entry},'路线已保存。',error);
      controls.forEach(n=>n.disabled=false);
      if(!editing && container.isConnected)add.focus();
    };
    editor.replaceChildren(form); title.focus();
  }
  search.oninput=order.onchange=draw;
  container.replaceChildren(filters,bar,note,editor,list);return load();
}
