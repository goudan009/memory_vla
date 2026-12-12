const fs=require('fs');
const vm=require('vm');
const assert=require('assert').strict;
const {randomFillSync}=require('crypto');
const {TextDecoder}=require('util');
const webcrypto={getRandomValues:array=>randomFillSync(array)};
const atob=value=>Buffer.from(value,'base64').toString('binary');
const html=fs.readFileSync('workbench/ui/file_management.html','utf8');
const script=fs.readFileSync('workbench/ui/file_management.js','utf8');
class Node{
  constructor(){this.value='';this.textContent='';this.children=[];this.events={};this.disabled=false;}
  addEventListener(name,fn){this.events[name]=fn}
  replaceChildren(...nodes){this.children=nodes;if(nodes.length&&nodes[0].value)this.value=nodes[0].value;else this.value=''}
}
const nodes=Object.fromEntries([...html.matchAll(/id="([^"]+)"/g)].map(m=>[m[1],new Node()]));
nodes.host.value='4090';nodes.op.value='read';
const calls=[];
let handler=async (url,body)=>{
  if(url.includes('/transfers?'))return {recipes:[]};
  const req=body.file_request;
  if(req.op==='roots')return {roots:[{path:'/managed',exists:true}]};
  if(req.op==='list')return {entries:[],total:0};
  throw Error('unexpected request '+req.op);
};
const fetch=async(url,init)=>{
  const body=init&&init.body?JSON.parse(init.body):null;calls.push({url,body});
  const data=await handler(url,body);
  return {ok:true,json:async()=>data};
};
const context={document:{getElementById:id=>nodes[id],createElement:()=>new Node()},fetch,crypto:webcrypto,
    URLSearchParams,TextDecoder,Uint8Array,atob,confirm:()=>true,console};
vm.runInNewContext(script,context);
const tick=()=>new Promise(resolve=>setImmediate(resolve));
const click=id=>nodes[id].events.click();
const selectOp=op=>{nodes.op.value=op;nodes.op.onchange()};
const path=p=>{nodes.path.value=p;nodes.path.events.input()};
(async()=>{
  await tick();await tick();
  // Deferred response after path change must not authorize an edit or populate old content.
  let resolve;
  handler=async()=>new Promise(r=>{resolve=r});
  path('/managed/old.txt');
  const pending=click('prepare');await tick();
  path('/managed/new.txt');
  resolve({size:3,sha256:'old',text:'old',base64:'b2xk',next_offset:null});
  await pending;
  assert.equal(nodes.hash.value,'');
  assert.equal(nodes.content.value,'');
  // Truncated file is read-only.
  handler=async()=>({size:40000,sha256:'partial',text:'abc',base64:'YWJj',next_offset:32768});
  await click('prepare');assert.equal(nodes.hash.value,'');
  selectOp('edit');const n=calls.length;await click('prepare');assert.equal(calls.length,n);
  // Complete UTF-8 permits a preview, invalidated by editing input.
  selectOp('read');handler=async()=>({size:3,sha256:'valid',text:'abc',base64:'YWJj',next_offset:null});
  await click('prepare');assert.equal(nodes.hash.value,'valid');
  selectOp('edit');nodes.content.value='new';
  handler=async()=>({state:'preview',token:'a'.repeat(64)});
  await click('prepare');assert.equal(nodes.commit.disabled,false);
  nodes.content.events.input();assert.equal(nodes.commit.disabled,true);
  // A lost mutation response preserves exact original identity for readback.
  await click('prepare');
  handler=async()=>{throw Error('connection lost')};
  await click('commit');
  assert.ok(/a{64}/.test(nodes['last-transaction'].textContent));
  assert.ok(/连接|connection lost/.test(nodes.result.textContent));
  assert.equal(nodes.commit.disabled,true);
  console.log('file UI interaction checks passed');
})().catch(error=>{console.error(error);process.exitCode=1});
