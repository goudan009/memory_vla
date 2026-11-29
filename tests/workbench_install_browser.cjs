// Exercise browser installation states without installing an app or submitting jobs.
const {chromium}=require('playwright');
const assert=require('node:assert/strict'),fs=require('node:fs'),path=require('node:path');
const directory=path.join(__dirname,'../evaluation/scripts');
const script=fs.readFileSync(path.join(directory,'workbench_install.js'),'utf8');
(async()=>{
 const browser=await chromium.launch({args:['--no-sandbox']});
 try{
  for(const origin of ['http://workbench.test','https://workbench.test']){
   const page=await browser.newPage({viewport:{width:320,height:750}});
   const errors=[];page.on('pageerror',e=>errors.push(e.message));
   await page.route('**/*',route=>route.fulfill({contentType:'text/html',body:'<!doctype html><meta name="viewport" content="width=device-width"><button id="install-workbench" hidden>安装应用</button>'}));
   await page.goto(origin);
   await page.addScriptTag({content:script});
   const button=page.locator('#install-workbench');
   assert.ok(await button.isVisible());
   await button.click();
   const dialog=page.locator('#workbench-install-dialog');
   assert.ok(await dialog.isVisible());
   assert.match(await dialog.innerText(),origin.startsWith('https')?/Chrome \/ Edge/:/HTTPS.*localhost/s);
   assert.ok(await page.evaluate(()=>document.documentElement.scrollWidth<=innerWidth+2));
   await page.keyboard.press('Escape');assert.ok(await dialog.isHidden());
   for(const outcome of ['dismissed','accepted']){
    await page.evaluate(outcome=>{
     window.promptCalls=0;
     const event=new Event('beforeinstallprompt',{cancelable:true});
     event.prompt=async()=>{window.promptCalls++;};
     event.userChoice=Promise.resolve({outcome});
     window.dispatchEvent(event);
     if(!event.defaultPrevented)throw Error('default install prompt was not deferred');
    },outcome);
    await button.click();
    await page.waitForFunction(()=>!document.getElementById('install-workbench').disabled);
    assert.equal(await page.evaluate(()=>window.promptCalls),1);
    if(outcome==='dismissed'){
     assert.ok(await button.isVisible());await button.click();
     assert.ok(await dialog.isVisible());assert.equal(await page.evaluate(()=>window.promptCalls),1,'consumed prompts cannot be reused');
     await page.getByRole('button',{name:'知道了'}).click();
    }else assert.ok(await button.isHidden());
   }
   await page.evaluate(()=>window.dispatchEvent(new Event('appinstalled')));
   assert.ok(await button.isHidden());assert.deepEqual(errors,[]);
   await page.close();
  }
  for(const mode of ['standalone','embedded']){
   const page=await browser.newPage();
   if(mode==='standalone')await page.addInitScript(()=>{const original=window.matchMedia;window.matchMedia=query=>query==='(display-mode: standalone)'?{matches:true,addEventListener(){}}:original.call(window,query);});
   await page.route('**/*',route=>route.fulfill({contentType:'text/html',body:'<!doctype html><button id="install-workbench" hidden>安装应用</button>'}));
   await page.goto('https://workbench.test/'+(mode==='embedded'?'?embedded=1':''));
   await page.addScriptTag({content:script});
   assert.ok(await page.locator('#install-workbench').isHidden(),mode+' does not offer duplicate installation');
   await page.close();
  }
  console.log('Install help, secure context, deferred prompt, dismissal, standalone and embedded checks passed');
 }finally{await browser.close();}
})().catch(error=>{console.error(error);process.exitCode=1;});
