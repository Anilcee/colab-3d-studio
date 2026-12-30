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
globalThis.THREE = { LoopOnce: 1, LoopRepeat: 2 };
const actions = new Map();
viewer.clips = [{ name: 'Walk' }, { name: 'Jump' }];
viewer.mixer = {
  stopAllAction() { stopped = true; },
  uncacheRoot(r) { assert.equal(r, root); },
  clipAction(clip) {
    const action = {
      reset() { return this; }, setEffectiveWeight() { return this; },
      setEffectiveTimeScale() { return this; }, play() { this.playing = true; },
      setLoop(mode) { this.mode = mode; },
      crossFadeTo(next, seconds) { this.fade = [next, seconds]; },
    };
    actions.set(clip.name, action);
    return action;
  },
};
viewer.setAnimation(0);
viewer.setAnimation(1);
assert.equal(actions.get('Walk').mode, THREE.LoopRepeat);
assert.equal(actions.get('Jump').mode, THREE.LoopOnce);
assert.deepEqual(actions.get('Walk').fade, [actions.get('Jump'), 0.25]);
assert.equal(stopped, false);
viewer.setAnimation(-1);
assert.ok(stopped);
assert.equal(viewer.currentAction, null);
const pending = viewer.loadGLB('old.glb');
assert.equal(released, 4);
viewer.clear();
resolve({ scene: root });
assert.equal(await pending, null);
assert.equal(viewer.currentRoot, null);
assert.equal(released, 8);

// Exercise gallery version, optimization and deletion with a small DOM adapter.
const controls = new Map();
function element(id) {
  if (!controls.has(id)) controls.set(id, {
    classList: { add() {}, remove() {}, toggle() {} },
    addEventListener() {}, closest() { return this; }, querySelector() { return this; },
    appendChild() {}, replaceChildren() {},
  });
  return controls.get(id);
}
globalThis.document = {
  getElementById: element, querySelectorAll: () => [], createElement: () => element(Symbol()),
};
globalThis.window = { addEventListener() {} };
globalThis.location = { href: 'http://localhost/' };
const loaded = [];
globalThis.StudioViewer = class {
  async loadGLB(url) { loaded.push(url); return { triangles: 12, boneCount: 0 }; }
  clear() { loaded.push(null); }
};
const original = { asset_id: 'a', name: 'Test', urls: { glb: 'base.glb', rigged_glb: 'rig.glb' } };
const optimized = { asset_id: 'b', name: 'Copy', settings: { removed_islands: 1 }, urls: { glb: 'copy.glb' } };
let deleted = false;
globalThis.fetch = async (path, options = {}) => {
  if (path === '/api/optimize') {
    assert.equal(options.body.get('asset_id'), 'a');
    assert.equal(options.body.get('rigged'), 'false');
    return { ok: true, json: async () => optimized };
  }
  if (options.method === 'DELETE') {
    assert.equal(path, '/api/assets/b');
    deleted = true;
    return { ok: true };
  }
  return { ok: true, json: async () => ({ assets: deleted ? [original] : [original, optimized] }) };
};
const controller = readFileSync(new URL('../studio3d/web/app.js', import.meta.url), 'utf8')
  .replace(/^import .*;$/gm, '').replace(/fetchStatus\(\);\s*refreshGallery\(\);\s*$/, 'export { selectAsset };');
const ui = await import('data:text/javascript,' + encodeURIComponent(controller));
await ui.selectAsset(original);
assert.equal(element('btn-download-glb').href, 'rig.glb');
const picker = element('glb-version');
picker.value = 'glb';
await picker.onchange({ target: picker });
assert.equal(element('btn-download-glb').href, 'base.glb');
await element('btn-optimize').onclick();
assert.deepEqual(loaded, ['rig.glb', 'base.glb', 'copy.glb']);
globalThis.confirm = () => false;
await element('btn-delete').onclick();
assert.equal(deleted, false);
globalThis.confirm = () => true;
await element('btn-delete').onclick();
assert.equal(deleted, true);
assert.equal(loaded.at(-1), null);
await ui.selectAsset({ ...original, urls: { ...original.urls, animated_glb: 'animated.glb' } });
assert.equal(element('btn-download-glb').href, 'animated.glb');
assert.equal(loaded.at(-1), 'animated.glb');
