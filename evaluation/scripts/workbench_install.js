/* One installation flow for every workbench page. Live jobs always use the server. */
(() => {
  'use strict';
  if (window.top !== window.self || new URLSearchParams(location.search).get('embedded') === '1') return;
  const button = document.getElementById('install-workbench');
  if (!button) return;
  const standalone = matchMedia('(display-mode: standalone)');
  let promptEvent = null, installed = false;
  const update = () => {
    button.hidden = installed || standalone.matches || navigator.standalone === true;
    button.setAttribute('aria-label', '安装 4090 工作台');
    button.title = '将 4090 工作台安装为独立应用';
  };
  const style = document.createElement('style');
  style.textContent = `
    #install-workbench{white-space:nowrap;flex-shrink:0}
    #workbench-install-dialog{box-sizing:border-box;position:fixed;inset:0;margin:auto;width:min(460px,calc(100vw - 32px));max-height:calc(100dvh - 32px);padding:22px;border:1px solid var(--wb-border,#e3e0d9);border-radius:14px;background:var(--wb-surface,#fff);color:var(--wb-ink,#0d0b08);box-shadow:var(--wb-dialog-shadow,0 20px 65px #211d1826);font:14px/1.7 system-ui,sans-serif;overflow:auto}
    #workbench-install-dialog:not([open]){display:none!important}
    #workbench-install-dialog::backdrop{background:var(--wb-backdrop,#211d1859)}
    #workbench-install-dialog h2{font-size:18px;margin:0 0 14px}
    #workbench-install-dialog p{margin:10px 0;overflow-wrap:anywhere}
    #workbench-install-dialog form{display:flex;justify-content:flex-end;margin-top:18px}
    #workbench-install-dialog button{padding:7px 16px;border:1px solid var(--wb-border,#e3e0d9);border-radius:var(--wb-radius-control,8px);background:var(--wb-surface,#fff);color:var(--wb-ink,#0d0b08);font:inherit;cursor:pointer}
    #workbench-install-dialog button:focus-visible{outline:2px solid var(--wb-accent,#2563eb);outline-offset:2px}
    @media(max-width:540px){#install-workbench{font-size:12px;padding:6px 8px}}
  `;
  document.head.append(style);
  function showHelp(message) {
    let dialog = document.getElementById('workbench-install-dialog');
    if (!dialog) {
      dialog = document.createElement('dialog');
      dialog.id = 'workbench-install-dialog';
      dialog.setAttribute('aria-labelledby', 'workbench-install-title');
      dialog.innerHTML = '<h2 id="workbench-install-title">安装 4090 工作台</h2><p id="workbench-install-message"></p><p>安装后可从桌面或开始菜单打开独立窗口。训练、评估和资源管理仍连接当前工作台，需要保持网络连接。</p><form method="dialog"><button autofocus>知道了</button></form>';
      document.body.append(dialog);
    }
    document.getElementById('workbench-install-message').textContent = message || (window.isSecureContext
      ? 'Chrome / Edge：从地址栏的安装图标，或浏览器菜单中的“安装此网站为应用”安装。Safari：使用“添加到程序坞”或“添加到主屏幕”。入口名称取决于浏览器和系统。'
      : '当前是 HTTP 远程地址，浏览器可能不提供应用安装。请使用工作台的 HTTPS 地址，或先将远端 8765 端口转发到本机，再打开 http://localhost:8765 安装。');
    if (!dialog.open) dialog.showModal();
  }
  window.addEventListener('beforeinstallprompt', event => {
    event.preventDefault();
    promptEvent = event;
    update();
  });
  button.addEventListener('click', async () => {
    if (!promptEvent) { showHelp(); return; }
    const event = promptEvent;
    promptEvent = null;
    button.disabled = true;
    try {
      await event.prompt();
      const choice = await event.userChoice;
      installed = choice.outcome === 'accepted';
    } catch {
      showHelp('安装未完成，可从浏览器菜单重试“安装此网站为应用”。');
    } finally {
      button.disabled = false;
      update();
    }
  });
  window.addEventListener('appinstalled', () => { installed = true; promptEvent = null; update(); });
  standalone.addEventListener('change', update);
  update();
})();
