// Compatibility command for the shared experiment-management browser checks.
// Uses system Firefox; every API write goes to an isolated fixture server.
const {spawnSync}=require('node:child_process');
const path=require('node:path');
const result=spawnSync('python3',[path.join(__dirname,'experiment_management_browser.py')],{stdio:'inherit'});
if(result.error)throw result.error;
process.exitCode=result.status??1;
