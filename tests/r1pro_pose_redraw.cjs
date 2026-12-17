'use strict';
// Regression for redraws and revisiting exact sampled control ticks.
const assert = require('node:assert/strict');
const fs = require('node:fs');
const path = require('node:path');
const root = path.resolve(__dirname, '..', 'workbench', 'ui');
const html = fs.readFileSync(path.join(root, 'result_viewer.html'), 'utf8');
const start = html.indexOf('function diagCommonPoseReset()');
const end = html.indexOf('  function diagHasVisual(data)', start);
assert(start >= 0 && end > start);

function render(source) {
  let orange = [], segment = [], dashes = [];
  const ctx = {
    clearRect() { orange = []; }, setLineDash(d) { dashes = d; },
    beginPath() { segment = []; }, moveTo(...p) { segment.push(p); },
    lineTo(...p) { segment.push(p); }, arc() {}, fill() {}, fillText() {},
    stroke() { if (this.strokeStyle === '#bf9159bb' && dashes.length) orange.push(segment); },
  };
  function node() {
    return {
      children: [], dataset: {}, style: {},
      classList: {toggle() {}, remove() {}},
      append(...nodes) {
        for (const n of nodes) {
          if (n && typeof n === 'object') n.parentElement = this;
          this.children.push(n);
        }
      },
      replaceChildren() { this.children = []; },
      setAttribute() {}, addEventListener() {}, getContext() { return ctx; },
    };
  }

  const data = {
    available: true,
    r1pro_control: {
      state_available: true,
      pose_model: {root: 'base', frame: 'robot_base_local', joints: [
        {name: 'joint', parent: 'base', child: 'tip', xyz: [.2, .1, .4],
          rpy: [0, 0, 0], axis: [0, 0, 1], index: 0},
      ]},
      controls: [{kind: 'angle', index: 0, state_indices: [0], lower: -180, upper: 180},
        ...Array.from({length: 22}, () => ({kind: 'base_velocity'}))],
    },
    curves: {joint_positions: [Array(28).fill(0), Array(28).fill(0)],
      control_tick: [6, 12], action_control_tick: [6],
      applied_physical_action: [Array(23).fill(.1)]},
    recorded_spatial: {initial_base_world_m: [0, 0, 0],
      initial_base_quaternion_xyzw: [0, 0, 0, 1], ticks: [6, 12],
      base_world_m: [[.10, .02, 0], [.12, .02, 0]],
      base_quaternion_xyzw: [[0, 0, 0, 1], [0, 0, 0, 1]]},
  };
  const host = node();
  const selection = {tick: 6, r1Frame: 'fixed', r1ShowTarget: true, r1ShowTrail: false, r1ShowGraspRegion: false};
  return new Function('$', 'diagnosticNode', 'document', 'diagFinite',
    'diagLimitButtons', 'diagLimitAt', 'nearestDiagnosticTick',
    'diagnosticSelection', 'requestAnimationFrame', 'orangeStrokes', 'data',
    source + `
    diagCommonPose(data,diagnosticSelection);
    const first=orangeStrokes();
    diagnosticSelection.updateCommonPose(); const redraw=orangeStrokes();
    diagnosticSelection.tick=12; diagnosticSelection.updateCommonPose(); const missing=orangeStrokes();
    diagnosticSelection.r1Frame='local'; diagnosticSelection.tick=6;
    diagnosticSelection.updateCommonPose(); const local=orangeStrokes();
    diagnosticSelection.r1Frame='fixed'; diagnosticSelection.updateCommonPose();
    return {first,redraw,missing,local,back:orangeStrokes()};
    `)(() => host, node, {createTextNode: x => x}, Number.isFinite,
      () => {}, () => ({indices: new Set(), groups: new Set(), command: [], measured: []}),
      (_, tick) => tick, selection, f => f(), () => JSON.parse(JSON.stringify(orange)), data);
}

for (const source of [html.slice(start, end), fs.readFileSync(path.join(root, 'r1pro_shared_pose.js'), 'utf8')]) {
  const {first, redraw, missing, local, back} = render(source);
  assert(first.length > 0, 'the control target must be drawn');
  assert.deepEqual(redraw, first, 'redrawing a paused tick must not transform the cached target again');
  assert.deepEqual(missing, [], 'missing command must not borrow a point from another tick');
  assert.notDeepEqual(local, first, 'the nonzero base transform must affect fixed mode only');
  assert.deepEqual(back, first, 'scrubbing and toggling coordinate modes must not move a cached target');
}
console.log('Both R1Pro renderers preserve paused, missing and revisited control target poses.');
