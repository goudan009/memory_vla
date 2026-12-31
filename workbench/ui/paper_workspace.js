/* Mount only static, app-owned reader structure in the existing Workbench document. */
(() => {
  'use strict';

  const layouts = new WeakMap();
  const assets = new Map();
  const styles = ['/paper_reader.css?ui=19','/paper_review_notes.css?ui=3','/paper_review_candidate.css?ui=2','/paper_authoring.css?ui=3','/paper_manuscript.css?ui=3'];
  const scripts = ['/paper_review_handoff.js?ui=2','/paper_review_notes.js?ui=10','/paper_katex_v0191.js',
    '/paper_math.js?ui=1','/paper_review_candidate.js?ui=3','/paper_author_backup.js?ui=2',
    '/paper_authoring.js?ui=4','/paper_manuscript.js?ui=6','/paper_reader.js?ui=23'];

  function load(path, style=false) {
    if (assets.has(path)) return assets.get(path);
    const promise = new Promise((resolve,reject)=>{
      const node=document.createElement(style?'link':'script');
      if (style) { node.rel='stylesheet'; node.href=path; }
      else { node.src=path; node.async=false; }
      node.addEventListener('load',()=>resolve(),{once:true});
      node.addEventListener('error',()=>{
        node.remove(); assets.delete(path);
        reject(new Error('Cannot load paper workspace asset'));
      },{once:true});
      document.head.append(node);
    });
    assets.set(path,promise);
    return promise;
  }

  window.mountPaperWorkspace = function mountPaperWorkspace(host) {
    if (!host || host.ownerDocument!==document) return Promise.reject(new Error('Missing workspace panel'));
    let mount=layouts.get(host);
    if (!mount) {
      mount={root:null,promise:null};
      layouts.set(host,mount);
    }
    if (!mount.promise) mount.promise=(async()=>{
      if (!mount.root) {
        const response=await fetch('/paper?fragment=1',{credentials:'same-origin',mode:'same-origin',redirect:'error'});
        if (!response.ok || !response.headers.get('content-type')?.includes('text/html')) {
          throw new Error('Paper workspace fragment unavailable');
        }
        const template=document.createElement('template');
        // This is the static app shell, not manuscript/API content. The loader
        // ignores the response head; only pinned same-origin assets execute.
        template.innerHTML=await response.text();
        const root=template.content.querySelector('[data-paper-reader]');
        if (!root || root.querySelector('script,style,iframe,link,object,embed,base') || !root.querySelector('#paper-layout')) {
          throw new Error('Invalid paper workspace fragment');
        }
        host.replaceChildren(root);
        root.dataset.paperEmbedded='true';
        mount.root=root;
      }
      if (mount.root.parentNode!==host) host.replaceChildren(mount.root);
      await Promise.all(styles.map(path=>load(path,true)));
      for (const script of scripts) await load(script);
      if (typeof window.paperWorkspaceReadLocation!=='function') throw new Error('Paper workspace not initialized');
      host.setAttribute('data-paper-ready','');
    })().catch(error=>{
      mount.promise=null;
      throw error;
    });
    return mount.promise;
  };
})();
