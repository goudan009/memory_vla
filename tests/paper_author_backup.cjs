const {test} = require('node:test');
const assert = require('node:assert/strict');
const {createHash, webcrypto} = require('node:crypto');
const {create,read,MAX_TEXT_BYTES,MAX_FILE_BYTES} = require('../workbench/ui/paper_author_backup');
if (!globalThis.crypto) Object.defineProperty(globalThis,'crypto',{value:webcrypto});
const sha = s => createHash('sha256').update(s,'utf8').digest('hex');
const original = '\ufeff# 原稿\r\n\r\n公式：$x^2$\r\n';
const scope = {paperId:'paper-3',revisionId:'p3-v04',revisionSha:'a'.repeat(40),
  manuscriptSha256:sha(original), manuscript:original,
  notes:[{text:'do not include me'}], comparison:{id:'also exclude'}, handoff:'excluded'};
const markdown = '## 结果 🦾\n\n| 指标 | 数值 |\n|---|---|\n| 成功 | 3/10 |\n';
const alter = async mutate => {
  const object = JSON.parse(await create(scope,markdown));
  mutate(object); return JSON.stringify(object);
};
test('portable backup round-trips exact Unicode and excludes incidental manuscript data',async () => {
  const value = await create(scope,markdown), raw = JSON.parse(value);
  assert.equal(raw.draft.text, markdown);
  assert.equal(raw.draft.bytes, Buffer.byteLength(markdown));
  assert.equal(raw.draft.sha256, sha(markdown));
  assert.deepEqual(Object.keys(raw),['schema','created_at','base','draft']);
  assert.deepEqual(Object.keys(raw.base),['paper_id','revision_id','commit','sha256']);
  assert.ok(!value.includes('do not include me') && !value.includes(original) && !value.includes('excluded'));
  assert.deepEqual(await read(scope,value), {text:markdown,createdAt:raw.created_at});
});
test('exact base rejects different paper ID, revision ID, commit, or digest', async () => {
  const value = await create(scope,markdown);
  for (const bad of [{paperId:'paper-4'},{revisionId:'p3-v03'},{revisionSha:'b'.repeat(40)},
      {manuscriptSha256:sha('a different byte stream'),manuscript:'a different byte stream'}]) {
    await assert.rejects(read({...scope,...bad},value), /不属于当前冻结稿/);
  }
});
test('a reader returning unexpected bytes for a registered base cannot export or import', async () => {
  const wrong = {...scope, manuscript:original.replaceAll('\r\n','\n')};
  await assert.rejects(create(wrong,markdown),/登记摘要不一致/);
  await assert.rejects(read(wrong,await create(scope,markdown)),/登记摘要不一致/);
});
test('tampering with one identical-width character is detected by content checksum',async () => {
  await assert.rejects(read(scope, await alter(p => p.draft.text=p.draft.text.replace('3/10','4/10'))), /正文校验失败/);
});
test('structural or byte count corruption fails before anything can be imported', async () => {
  await assert.rejects(read(scope,'{'), /备份 JSON/);
  await assert.rejects(read(scope,await alter(p=>p.notes=[])), /备份结构/);
  await assert.rejects(read(scope,await alter(p=>p.draft.bytes++)), /长度不匹配/);
  await assert.rejects(read(scope,await alter(p=>p.schema='other.v2')), /备份结构/);
  await assert.rejects(read(scope,await alter(p=>p.created_at='2026-02-29T00:00:00.000Z')), /备份结构/);
});
test('byte bounds are UTF-8, and max-sized escaped text is still valid', async () => {
  await assert.rejects(create(scope,'界'.repeat(MAX_TEXT_BYTES/3+1)),/超过 512 KiB/);
  await assert.rejects(read(scope,' '.repeat(MAX_FILE_BYTES+1)),/文件过大/);
  const maximal = '\u0001'.repeat(MAX_TEXT_BYTES);
  const portable = await create(scope,maximal);
  assert.equal((await read(scope,portable)).text,maximal);
});
test('empty drafts remain portable; malformed Unicode never silently converts', async () => {
  const value = await create(scope,'');
  assert.equal((await read(scope,value)).text,'');
  await assert.rejects(create(scope,'\ud800'),/Unicode/);
  await assert.rejects(read(scope,await alter(p=>p.draft.text='\udc00')),/Unicode/);
});
