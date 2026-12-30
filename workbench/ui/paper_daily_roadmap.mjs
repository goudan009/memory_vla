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

export function mount(container, scope, json) {
  const tools=el('div'), list=el('div'), editor=el('div'), note=el('p');
  note.setAttribute('role','status');
  tools.className='ppr-actions';
  const order=el('select');
  order.setAttribute('aria-label','日期排序');
  order.append(option('desc','最新日期在前'),option('asc','最早日期在前'));
  let groups=[], loading=false, dirty=false;
  const add=button('新增路线',()=>edit()), refresh=button('刷新路线',load);
  function controls() {
    refresh.disabled=add.disabled=loading||dirty;
  }
  function edit(row) {
    if (dirty || loading) return;
    dirty=true; controls(); draw();
    const key=row?.id || Array.from(crypto.getRandomValues(new Uint8Array(16)), b=>b.toString(16).padStart(2,'0')).join('');
    const form=el('form'), inputs={};
    function field(key,title,node,value) {
      const label=el('label',title); node.name=key; node.setAttribute('aria-label',title); node.value=value; label.append(node); form.append(label); inputs[key]=node;
    }
    const date=el('input'); date.type='date'; date.required=true; field('date','日期',date,row?.date??localDay());
    const title=el('input'); title.required=true; title.maxLength=160; field('title','标题',title,row?.title??'');
    const status=el('select');
    for(const [key,label] of Object.entries(labels))status.append(option(key,label));
    field('status','状态',status,row?.status??'planned');
    field('prs','关联 PR（多个用逗号分隔）',el('input'),row?.prs.join(', ')??'');
    field('experiments','实验 ID（多个用逗号分隔）',el('input'),row?.experiments.join(', ')??'');
    const summary=el('textarea'); summary.maxLength=1000; field('conclusion','简要结论',summary,row?.conclusion??'');
    const save=el('button','保存路线'); save.type='submit';
    const close=()=>{dirty=false; editor.replaceChildren(); controls(); draw(); add.focus();};
    const cancel=button('取消编辑',close);
    form.append(save,cancel); editor.replaceChildren(form); title.focus();
    form.onsubmit=async event=>{
      event.preventDefault();
      if(save.disabled)return;
      save.disabled=cancel.disabled=true;
      const entry=entryFields(Object.fromEntries(Object.entries(inputs).map(([k,v])=>[k,v.value])));
      for(const input of Object.values(inputs))input.disabled=true;
      try {
        const response=await json(api,{method:'POST', headers:{'Content-Type':'application/json','X-MemoryVLA-Paper-Intent':'edit-roadmap'},
          body:JSON.stringify({scope,id:key,expected_version:row?.version??0,entry})});
        if(!container.isConnected)return;
        if(response.entry?.id!==key || response.entry.version!==(row?.version??0)+1)throw Error('无法核验保存结果，请刷新。');
        close();
        await load('路线已保存。');
      } catch(e) {
        note.textContent=e.message+' 可取消编辑并刷新，核对最新记录。';
        for(const input of Object.values(inputs))input.disabled=false;
        save.disabled=cancel.disabled=false;
      }
    };
  }
  function draw() {
    list.replaceChildren();
    if(!groups.length) {list.append(el('p','暂无每日路线。')); return;}
    for(const group of ordered(groups,order.value==='asc')) {
      list.append(el('h4',group.date));
      for(const row of group.entries) {
        const card=el('article');card.className='ppr-card';
        card.append(el('strong',row.title),el('span',' · '+labels[row.status]));
        const refs=[...row.prs.map(n=>'PR #'+n),...row.experiments];
        card.append(el('p',refs.length?'关联：'+refs.join('、'):'无关联 PR / 实验'),
          el('p',row.conclusion||'暂无结论'));
        const change=button('编辑路线',()=>edit(row)); change.disabled=dirty||loading; card.append(change); list.append(card);
      }
    }
  }
  async function load(message='') {
    if(loading||dirty)return;
    loading=true; controls();
    note.textContent='正在读取每日路线…';
    try {
      const out=await json(api+'?'+new URLSearchParams(scope));
      if(!container.isConnected)return;
      if(!Array.isArray(out.groups) || Object.keys(scope).some(k=>out[k]!==scope[k]))throw Error('稿件不一致，请重新打开。');
      groups=out.groups; note.textContent=typeof message==='string'?message:'';
    } catch(e) {note.textContent=e.message+' 请点击刷新路线重试。';}
    finally { loading=false; controls(); draw(); }
  }
  tools.append(order,add,refresh); order.onchange=draw;
  container.replaceChildren(tools,note,editor,list); return load();
}
