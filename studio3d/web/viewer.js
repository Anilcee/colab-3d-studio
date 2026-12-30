// Three.js interactive 3D studio viewport with PBR, Wireframe, SkeletonHelper & embedded glTF clips.
import * as THREE from 'three';
import { OrbitControls } from 'three/addons/controls/OrbitControls.js';
import { GLTFLoader } from 'three/addons/loaders/GLTFLoader.js';
import { RoomEnvironment } from 'three/addons/environments/RoomEnvironment.js';

export class StudioViewer {
  constructor(container) {
    this.container = container;
    this.scene = new THREE.Scene();
    this.camera = new THREE.PerspectiveCamera(42, 1, 0.05, 100);
    this.camera.position.set(0, 1.35, 3.2);

    this.renderer = new THREE.WebGLRenderer({ antialias: true, alpha: true });
    this.renderer.setPixelRatio(Math.min(window.devicePixelRatio, 2));
    this.renderer.toneMapping = THREE.ACESFilmicToneMapping;
    this.renderer.toneMappingExposure = 1.05;
    container.appendChild(this.renderer.domElement);

    const pmrem = new THREE.PMREMGenerator(this.renderer);
    this.scene.environment = pmrem.fromScene(new RoomEnvironment(), 0.04).texture;

    const keyLight = new THREE.DirectionalLight(0xffffff, 1.5);
    keyLight.position.set(2.5, 4.0, 3.0);
    this.scene.add(keyLight);

    const rimLight = new THREE.DirectionalLight(0x7dd3fc, 0.8);
    rimLight.position.set(-3.0, 2.5, -2.5);
    this.scene.add(rimLight);

    this.grid = new THREE.GridHelper(6, 12, 0x334155, 0x1e293b);
    this.scene.add(this.grid);

    this.controls = new OrbitControls(this.camera, this.renderer.domElement);
    this.controls.enableDamping = true;
    this.controls.target.set(0, 0.9, 0);

    this.loadToken = 0;
    this.loader = new GLTFLoader();
    this.currentRoot = null;
    this.skeletonHelper = null;
    this.clips = [];
    this.mixer = null;
    this.activeAnim = 'rest';
    this.wireframe = false;
    this.showSkeleton = false;
    this.clock = new THREE.Clock();

    this._onResize();
    window.addEventListener('resize', () => this._onResize());
    this._animate();
  }

  _onResize() {
    const w = this.container.clientWidth || 640;
    const h = this.container.clientHeight || 480;
    this.camera.aspect = w / h;
    this.camera.updateProjectionMatrix();
    this.renderer.setSize(w, h);
  }

  _dispose(root) {
    const resources = new Set();
    root.traverse((obj) => {
      if (obj.geometry) resources.add(obj.geometry);
      if (obj.skeleton) resources.add(obj.skeleton);
      for (const material of [obj.material].flat()) {
        if (!material) continue;
        resources.add(material);
        for (const value of Object.values(material)) {
          if (value?.isTexture) resources.add(value);
        }
      }
    });
    for (const resource of resources) resource.dispose();
  }

  _stopClip() {
    if (!this.mixer) return;
    this.mixer.stopAllAction();
    this.mixer.uncacheRoot(this.currentRoot);
    this.mixer = null;
  }

  clear() {
    this.loadToken++;
    this._stopClip();
    if (this.currentRoot) {
      this.scene.remove(this.currentRoot);
      this._dispose(this.currentRoot);
      this.currentRoot = null;
    }
    if (this.skeletonHelper) {
      this.scene.remove(this.skeletonHelper);
      this._dispose(this.skeletonHelper);
      this.skeletonHelper = null;
    }
    this.clips = [];
    this.currentAction = null;
    this.mixer = null;
    this.activeAnim = 'rest';
  }

  async loadGLB(url) {
    this.clear();
    const token = this.loadToken;
    let gltf;
    try {
      gltf = await this.loader.loadAsync(url);
    } catch (error) {
      if (token !== this.loadToken) return null;
      throw error;
    }
    if (token !== this.loadToken) {
      this._dispose(gltf.scene);
      return null;
    }
    const root = gltf.scene;
    this.currentRoot = root;
    this.scene.add(root);

    let triangles = 0, boneCount = 0;
    let skinnedMesh = null;

    root.traverse((obj) => {
      if (obj.isMesh) {
        const geo = obj.geometry;
        if (geo.index) triangles += geo.index.count / 3;
        else if (geo.attributes.position) triangles += geo.attributes.position.count / 3;
        if (obj.material) {
          obj.material.wireframe = this.wireframe;
        }
        if (obj.isSkinnedMesh && !skinnedMesh) {
          skinnedMesh = obj;
        }
      }
      if (obj.isBone) boneCount++;
    });

    // Auto-frame camera around model bounding box
    const box = new THREE.Box3().setFromObject(root);
    const size = box.getSize(new THREE.Vector3());
    const center = box.getCenter(new THREE.Vector3());
    const maxDim = Math.max(size.x, size.y, size.z, 0.5);
    this.controls.target.copy(center);
    this.camera.position.set(center.x, center.y + maxDim * 0.12, center.z + maxDim * 2.1);
    this.controls.update();

    if (skinnedMesh || boneCount > 0) {
      this.skeletonHelper = new THREE.SkeletonHelper(root);
      this.skeletonHelper.visible = this.showSkeleton;
      this.scene.add(this.skeletonHelper);
    }

    this.clips = gltf.animations || [];
    if (this.clips.length) this.mixer = new THREE.AnimationMixer(root);
    const clips = this.clips.map((clip, i) => clip.name || `Klip ${i + 1}`);
    return { triangles: Math.round(triangles), boneCount, clips };
  }

  setWireframe(enabled) {
    this.wireframe = enabled;
    if (!this.currentRoot) return;
    this.currentRoot.traverse((obj) => {
      if (obj.isMesh && obj.material) {
        obj.material.wireframe = enabled;
      }
    });
  }

  setSkeletonVisible(visible) {
    this.showSkeleton = visible;
    if (this.skeletonHelper) {
      this.skeletonHelper.visible = visible;
    }
  }

  setGridVisible(visible) {
    this.grid.visible = visible;
  }

  setAnimation(index) {
    if (!this.mixer) return;
    const clip = this.clips[index];
    if (!clip) {
      this.mixer.stopAllAction();
      this.currentAction = null;
      this.activeAnim = 'rest';
      return;
    }
    const next = this.mixer.clipAction(clip);
    const once = /jump|attack|death|punch|kick|slash|hit|agree|headshake/i.test(clip.name);
    next.reset().setEffectiveWeight(1).setEffectiveTimeScale(1);
    next.setLoop(once ? THREE.LoopOnce : THREE.LoopRepeat, once ? 1 : Infinity);
    next.clampWhenFinished = once;
    next.play();
    if (this.currentAction && this.currentAction !== next) {
      this.currentAction.crossFadeTo(next, 0.25, false);
    }
    this.currentAction = next;
    this.activeAnim = index;
  }

  _animate() {
    requestAnimationFrame(() => this._animate());
    const dt = this.clock.getDelta();
    this.mixer?.update(dt);
    this.controls.update();
    this.renderer.render(this.scene, this.camera);
  }
}
