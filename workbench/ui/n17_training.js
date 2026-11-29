/* Compatibility entry point: all benchmarks use train/dashboard.js. */
(() => {
  window.n17Training={
    refresh:()=>window.trainingDashboard?.open(),
    selectRun:target=>window.trainingDashboard.selectRun(target)
  };
})();
