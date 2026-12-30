import assert from 'node:assert/strict';
import { readFileSync } from 'node:fs';

// Exercise the viewer lifecycle without a WebGL context or CDN access.
const source = readFileSync(new URL('../studio3d/web/viewer.js', import.meta.url), 'utf8')
  .replace(/^import .*;$/gm, '');
const { StudioViewer } = await import('data:text/javascript,' + encodeURIComponent(source));
const viewer = Object.create(StudioViewer.prototype);
let released = 0;
const disposable = () => ({ dispose() { released++; } });
const texture = { ...disposable(), isTexture: true };
const material = { ...disposable(), map: texture };
const mesh = { geometry: disposable(), material: [material, material], skeleton: disposable() };
const root = { traverse(fn) { fn(mesh); fn(mesh); } };
let resolve;
Object.assign(viewer, {
  loadToken: 0, restPose: new Map(), currentRoot: root,
  scene: { remove() {} },
  loader: { loadAsync: () => new Promise(done => { resolve = done; }) },
});
let stopped = false;
viewer.mixer = { stopAllAction() { stopped = true; }, uncacheRoot(r) { assert.equal(r, root); } };
viewer.setAnimation('walk');
assert.ok(stopped);
assert.equal(viewer.mixer, null);
assert.equal(viewer.activeAnim, 'walk');
const pending = viewer.loadGLB('old.glb');
assert.equal(released, 4);
viewer.clear();
resolve({ scene: root });
assert.equal(await pending, null);
assert.equal(viewer.currentRoot, null);
assert.equal(released, 8);
