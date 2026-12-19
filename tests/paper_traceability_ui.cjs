// Isolated DOM smoke for the actual agent board script. No live service calls.
const assert = require('node:assert/strict');
const fs = require('node:fs');
const path = require('node:path');
const vm = require('node:vm');
const root = path.resolve(__dirname, '..');
class Element {
  constructor(tag = 'div') { this.tagName = tag; this.children = []; this.hidden = true;
    this.dataset = {}; this.attrs = {}; this.listeners = {}; this._value = ''; this._text = ''; }
  setAttribute(k,v) { this.attrs[k] = v; }
  getAttribute(k) { return this.attrs[k]; }
  addEventListener(k, fn) { this.listeners[k] = fn; }
  focus() { this.focused = true; }
  append(...arr) { for (const el of arr) { this.children.push(el); if (el instanceof Element) el.parentElement = this; } }
  replaceChildren(...arr) { this.children = []; this.append(...arr); }
  replaceWith(el) { this.parentElement.children[this.parentElement.children.indexOf(this)] = el; el.parentElement = this.parentElement; }
  get lastChild() { return this.children.at(-1); }
  set textContent(s) { this._text = String(s); this.children = []; }
  get textContent() { return this._text + this.children.map(x => typeof x === 'string' ? x : x.textContent).join(''); }
  set value(s) { this._value = s; }
  get value() { return this._value || this.children[this.selectedIndex]?.value || ''; }
  get selectedIndex() { return this._index || 0; }
  set selectedIndex(n) { this._index = n; }
}
const ids = new Map();
for (const id of ['task','progress','results','paper'].flatMap(n => ['agent-tab-'+n, 'agent-'+n]))
  ids.set(id, new Element());
const known = {method_version:'V0.4 Train003', eval_id:'abc123', run_id:'run', checkpoint_sha256:'f'.repeat(64),
  measurement:{successes:1, effective_n:10}, verification:'observed'};
const doc = {url:'https://github.com/goudan009/memory_vla/blob/'+'a'.repeat(40)+'/paper/drafts/paper_3.md'};
const catalog = {papers:[{paper_id:'paper3', title:'论文3', manuscript:doc, experiments:[
  {paper_experiment_id:'E0', question:'操作精度', scientific_status:'已有阶段观察', review_status:'待科研复核', limits:'固定场景',
    next:'完整配对', evidence:[{type:'evaluation', ...known}, {type:'paired_comparison', label:'配对',
      a:known,b:{method_version:'baseline',verification:'identity_unknown'},verification:'matched_subset',paired_n:1}]},
  {paper_experiment_id:'E1', question:'梯度冲突', scientific_status:'待验证', review_status:'待科研复核', limits:'未认证',
    next:'核对', evidence:[]}
]}]};
const requests = [];
let fail = false;
const sandbox = { document:{getElementById:id=>ids.get(id), createElement:t=>new Element(t)},
  location:{search:''}, window:{}, URLSearchParams, URL, fetch:async (url, options)=>{
    requests.push([url,options]);
    if(fail) return {ok:false,json:async()=>({error:'不可用'})};
    return {ok:true,json:async()=>url.includes('?draft=') ? {manuscript:{...doc,state:'verified_snapshot',text:'# 原稿 <script>无注入</script>'}} : catalog};
  }};
vm.runInNewContext(fs.readFileSync(path.join(root,'workbench/ui/agent_experiments.js'),'utf8'), sandbox);
const find=(el,predicate)=>{ if (!(el instanceof Element)) return null;
  if (predicate(el)) return el;
  for(const ch of el.children){const found=find(ch,predicate);if(found)return found;}return null; };
const settle=()=>new Promise(resolve=>setImmediate(resolve));
(async()=>{
  const html=fs.readFileSync(path.join(root,'workbench/ui/result_viewer.html'),'utf8');
  for (const name of ['task','progress','results','paper']) {
    assert.match(html,new RegExp('id="agent-tab-'+name+'"[^>]+role="tab"[^>]+aria-controls="agent-'+name+'"'));
    assert.match(html,new RegExp('id="agent-'+name+'"[^>]+role="tabpanel"[^>]+aria-labelledby="agent-tab-'+name+'"'));
  }
  assert.equal(requests.length,0,'paper data is lazy');
  ids.get('agent-tab-progress').onclick();
  assert.equal(ids.get('agent-progress').hidden,false);
  ids.get('agent-tab-results').onkeydown({key:'ArrowRight',preventDefault(){}});
  await settle();
  const pane=ids.get('agent-paper');
  assert.equal(ids.get('agent-tab-paper').getAttribute('aria-selected'),'true');
  assert.ok(ids.get('agent-tab-paper').focused);
  assert.equal(pane.hidden,false);
  for(const value of ['操作精度','梯度冲突','1/10','配对有效 1','并非配对子集','尚未登记可引用证据'])
    assert.ok(pane.textContent.includes(value),value);
  const link=find(pane,x=>x.tagName==='a' && x.textContent==='查看评估');
  assert.equal(JSON.parse(new URL(link.href,'http://test').searchParams.get('lineage_target')).run,'abc123');
  const draft=find(pane,x=>x.tagName==='details'&&x.textContent.includes('在工作台预览稿件'));
  draft.open=true;
  await draft.listeners.toggle();
  assert.equal(draft.lastChild.tagName,'pre');
  assert.ok(draft.lastChild.textContent.includes('<script>无注入</script>'));
  const choice=find(pane,x=>x.getAttribute('aria-label')==='查看研究实验');
  choice.selectedIndex=2;
  choice.listeners.change();
  assert.ok(!pane.textContent.includes('操作精度'));
  fail=true;
  find(pane,x=>x.tagName==='button'&&x.textContent==='刷新证据').onclick();
  await settle();
  assert.ok(pane.textContent.includes('暂不能读取论文证据'));
  assert.ok(find(pane,x=>x.textContent==='重试'));
  ids.get('agent-tab-results').onclick();
  assert.equal(ids.get('agent-results').hidden,false);
  assert.equal(pane.hidden,true);
  assert.equal(requests.length,3);
  assert.ok(requests.every(([url,o])=>url.startsWith('/api/paper-traceability')&&!o.method));
  console.log('paper tab DOM smoke passed');
})().catch(e=>{console.error(e);process.exitCode=1;});

