/* Portable local manuscript backups. No network, Git write, or shared review data. */
(function (root) {
  'use strict';
  const SCHEMA = 'memoryvla.paper-author-backup.v1';
  const MAX_TEXT_BYTES = 512 * 1024;
  // JSON can use six bytes for one escaped control character.
  const MAX_FILE_BYTES = MAX_TEXT_BYTES * 6 + 4096;
  const id = /^[A-Za-z0-9_-]{1,128}$/;
  const commit = /^[a-f0-9]{40}$/;
  const digestPattern = /^[a-f0-9]{64}$/;
  const encoder = new TextEncoder();
  const scopeShape = (scope) => scope &&
    typeof scope.paperId === 'string' && id.test(scope.paperId) &&
    typeof scope.revisionId === 'string' && id.test(scope.revisionId) &&
    typeof scope.revisionSha === 'string' && commit.test(scope.revisionSha) &&
    typeof scope.manuscriptSha256 === 'string' && digestPattern.test(scope.manuscriptSha256);
  const sameScope = (a, b) => scopeShape(a) && scopeShape(b) &&
    a.paperId === b.paperId && a.revisionId === b.revisionId &&
    a.revisionSha === b.revisionSha && a.manuscriptSha256 === b.manuscriptSha256;
  function exactKeys(value, keys) {
    return value !== null && typeof value === 'object' && !Array.isArray(value) &&
      Object.keys(value).length === keys.length &&
      keys.every(key => Object.prototype.hasOwnProperty.call(value, key));
  }
  function bytes(value, label) {
    if (typeof value !== 'string' || /[\uD800-\uDFFF]/u.test(value)) {
      throw new Error(label+'不是完整的 Unicode 文本。');
    }
    if (value.length > MAX_TEXT_BYTES) throw new Error(label+'超过 512 KiB。');
    const data = encoder.encode(value);
    if (data.byteLength > MAX_TEXT_BYTES) throw new Error(label+'超过 512 KiB。');
    return data;
  }
  async function digest(data) {
    if (!root.crypto?.subtle) throw new Error('当前连接无法校验备份，请使用 HTTPS 工作台，或先另存 Markdown。');
    return [...new Uint8Array(await root.crypto.subtle.digest('SHA-256', data))]
      .map(value => value.toString(16).padStart(2, '0')).join('');
  }
  function base(scope) {
    if (!scopeShape(scope)) throw new Error('请先打开已核验的冻结稿。');
    return Object.freeze({
      paperId:scope.paperId, revisionId:scope.revisionId, revisionSha:scope.revisionSha,
      manuscriptSha256:scope.manuscriptSha256, manuscript:scope.manuscript
    });
  }
  async function verifyBase(scope) {
    if (await digest(bytes(scope.manuscript, '冻结原稿')) !== scope.manuscriptSha256) {
      throw new Error('冻结稿的正文与登记摘要不一致，未处理备份。');
    }
  }
  async function create(scope, text) {
    const frozen = base(scope), data = bytes(text, '写作草稿');
    await verifyBase(frozen);
    return JSON.stringify({
      schema:SCHEMA, created_at:new Date().toISOString(),
      base:{paper_id:frozen.paperId, revision_id:frozen.revisionId,
        commit:frozen.revisionSha, sha256:frozen.manuscriptSha256},
      draft:{encoding:'utf-8', bytes:data.byteLength, sha256:await digest(data), text}
    });
  }
  async function read(scope, serialized) {
    const frozen = base(scope);
    if (typeof serialized !== 'string' || serialized.length > MAX_FILE_BYTES ||
        encoder.encode(serialized).byteLength > MAX_FILE_BYTES) {
      throw new Error('备份格式无效或文件过大。');
    }
    let payload;
    try { payload = JSON.parse(serialized); }
    catch (_) { throw new Error('不是可读取的稿件备份 JSON。'); }
    if (!exactKeys(payload,['schema','created_at','base','draft']) || payload.schema !== SCHEMA ||
        !exactKeys(payload.base,['paper_id','revision_id','commit','sha256']) ||
        !exactKeys(payload.draft,['encoding','bytes','sha256','text']) || payload.draft.encoding !== 'utf-8' ||
        !Number.isSafeInteger(payload.draft.bytes) || payload.draft.bytes < 0 ||
        payload.draft.bytes > MAX_TEXT_BYTES ||
        typeof payload.draft.sha256 !== 'string' || !digestPattern.test(payload.draft.sha256) ||
        typeof payload.created_at !== 'string' || !/^\d{4}-\d\d-\d\dT\d\d:\d\d:\d\d\.\d{3}Z$/.test(payload.created_at) ||
        !Number.isFinite(Date.parse(payload.created_at)) ||
        new Date(payload.created_at).toISOString() !== payload.created_at) {
      throw new Error('备份结构或版本无效。请使用本工具导出的备份。');
    }
    const recorded = payload.base;
    if (!sameScope(frozen,{
      paperId:recorded.paper_id, revisionId:recorded.revision_id,
      revisionSha:recorded.commit, manuscriptSha256:recorded.sha256
    })) throw new Error('备份不属于当前冻结稿，请切换到它对应的论文和版本后再试。');
    const data = bytes(payload.draft.text, '写作草稿');
    if (data.byteLength !== payload.draft.bytes) throw new Error('备份的正文长度不匹配。');
    await verifyBase(frozen);
    if (await digest(data) !== payload.draft.sha256) throw new Error('备份的正文校验失败，未载入。');
    return Object.freeze({text:payload.draft.text, createdAt:payload.created_at});
  }
  function mount(host, {getScope, getText, onRestore}) {
    const doc = host.ownerDocument;
    const win = doc.defaultView;
    const wrap = doc.createElement('div');
    wrap.className = 'paper-author-backup';
    wrap.setAttribute('role','group'); wrap.setAttribute('aria-label','写作草稿备份');
    const status = doc.createElement('p');
    status.setAttribute('role','status');
    const controls = doc.createElement('div');
    controls.className = 'paper-author-backup-controls';
    const button = label => {
      const element = doc.createElement('button');
      element.type = 'button'; element.textContent = label;
      controls.append(element);
      return element;
    };
    const exportButton = button('导出备份');
    const importButton = button('读取备份');
    const apply = button('确认载入');
    const cancel = button('取消载入');
    const input = doc.createElement('input');
    input.type = 'file'; input.accept = '.json,application/json'; input.hidden = true;
    wrap.append(controls,input,status); host.append(wrap);
    let pending = null, epoch = 0, busy = false;
    function renderPending() {
      apply.hidden = cancel.hidden = !pending;
      apply.disabled = busy || !pending;
      exportButton.disabled = importButton.disabled = busy;
    }
    function report(message, failed=false) {
      status.textContent = message;
      status.dataset.state = failed ? 'error' : 'info';
    }
    function reset() { ++epoch; pending = null; renderPending(); }
    const isCurrent = (scope, text) => sameScope(scope,getScope()) && text === getText();
    renderPending();
    const hint='备份只包含当前草稿和底稿身份，不含批注、回执或交接码。';
    report(hint);
    exportButton.addEventListener('click',async () => {
      const current = getScope(), text = getText();
      try {
        const frozen = base(current), payload = await create(frozen,text);
        if (!wrap.isConnected || !sameScope(frozen,getScope())) return;
        const url = win.URL.createObjectURL(new Blob([payload],{type:'application/json;charset=utf-8'}));
        const link = doc.createElement('a');
        link.download = frozen.paperId+'-'+frozen.revisionId+'-草稿备份.json';
        link.href = url; doc.body.append(link); link.click(); link.remove();
        win.setTimeout(() => win.URL.revokeObjectURL(url), 1000);
        report('已触发备份下载。备份含稿件正文，请自行妥善保管。');
      } catch (error) { report(error.message || '无法导出备份。', true); }
    });
    importButton.addEventListener('click',() => { reset(); input.value = ''; input.click(); });
    input.addEventListener('change',async () => {
      const file = input.files?.[0];
      if (!file) return;
      reset();
      const ticket = epoch, text = getText();
      try {
        const frozen = base(getScope());
        if (file.size > MAX_FILE_BYTES) throw new Error('备份文件过大。');
        const value = new TextDecoder('utf-8',{fatal:true,ignoreBOM:true}).decode(await file.arrayBuffer());
        const backup = await read(frozen,value);
        if (!wrap.isConnected || ticket !== epoch) return;
        if (!isCurrent(frozen,text)) throw new Error('读取期间稿件或草稿已切换，请重新选择备份。');
        pending = {frozen,text,backup};
        renderPending();
        report('已核验备份，时间 '+backup.createdAt.slice(0,16).replace('T',' ')+' UTC。确认后才载入编辑器。');
      } catch (error) {
        if (ticket === epoch && wrap.isConnected) report(error.message || '无法读取备份。',true);
      }
    });
    cancel.addEventListener('click',() => { reset(); report('已取消，当前草稿未改变。'); });
    apply.addEventListener('click',async () => {
      const current = pending;
      if (!current || busy) return;
      if (!isCurrent(current.frozen,current.text)) {
        reset(); report('草稿已变化，未载入旧备份。请重新选择备份。',true); return;
      }
      busy = true; renderPending();
      try {
        // The editor owns persistence and protecting the current buffer as a separate recovery copy.
        if (await onRestore(current.backup.text,current.backup) === false) {
          throw new Error('草稿未载入，当前编辑缓冲区未更换。');
        }
        reset(); report('备份已载入编辑器。保存状态见编辑器；原稿和 Git 未改变。');
      } catch (error) {
        report(error.message || '草稿未载入。',true);
      } finally {
        busy = false; renderPending();
      }
    });
    return {
      reset(){reset(); input.value=''; report(hint);},
      invalidate(){if (pending){reset();report('草稿已更改，先前备份的载入确认已取消。');}},
      destroy(){reset();wrap.remove();}
    };
  }
  const api = Object.freeze({create,read,mount,MAX_FILE_BYTES,MAX_TEXT_BYTES});
  if (typeof module === 'object' && module.exports) module.exports = api;
  else root.paperAuthorBackup = api;
})(globalThis);
