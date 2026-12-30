// Three.js interactive 3D studio viewport with PBR, Wireframe, SkeletonHelper & procedural animation testing.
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
    this.bones = {};
    this.restPose = new Map();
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
    this.bones = {};
    this.restPose.clear();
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

    let triangles = 0;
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
      if (obj.isBone) {
        this.bones[obj.name.toLowerCase()] = obj;
        this.restPose.set(obj, {
          pos: obj.position.clone(),
          quat: obj.quaternion.clone(),
        });
      }
    });

    // Auto-frame camera around model bounding box
    const box = new THREE.Box3().setFromObject(root);
    const size = box.getSize(new THREE.Vector3());
    const center = box.getCenter(new THREE.Vector3());
    const maxDim = Math.max(size.x, size.y, size.z, 0.5);
    this.controls.target.copy(center);
    this.camera.position.set(center.x, center.y + maxDim * 0.12, center.z + maxDim * 2.1);
    this.controls.update();

    let boneCount = Object.keys(this.bones).length;
    if (skinnedMesh || boneCount > 0) {
      this.skeletonHelper = new THREE.SkeletonHelper(root);
      this.skeletonHelper.visible = this.showSkeleton;
      this.scene.add(this.skeletonHelper);
    }

    if (gltf.animations && gltf.animations.length > 0) {
      this.mixer = new THREE.AnimationMixer(root);
      this.mixer.clipAction(gltf.animations[0]).play();
    }

    return { triangles: Math.round(triangles), boneCount };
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

  setAnimation(name) {
    this._stopClip();
    this.activeAnim = name;
    this._resetRestPose();
  }

  _resetRestPose() {
    for (const [bone, pose] of this.restPose.entries()) {
      bone.position.copy(pose.pos);
      bone.quaternion.copy(pose.quat);
    }
  }

  _findBone(...patterns) {
    for (const pat of patterns) {
      for (const [key, bone] of Object.entries(this.bones)) {
        if (key.includes(pat)) return bone;
      }
    }
    return null;
  }

  _applyProceduralAnimation(t) {
    if (!this.restPose.size || this.activeAnim === 'rest') return;
    this._resetRestPose();

    const hips = this._findBone('hips', 'pelvis', 'root');
    const spine = this._findBone('spine', 'chest', 'torso');
    const head = this._findBone('head');
    const lArm = this._findBone('leftarm', 'l_arm', 'left_upperarm', 'upperarm_l');
    const rArm = this._findBone('rightarm', 'r_arm', 'right_upperarm', 'upperarm_r');
    const lFore = this._findBone('leftforearm', 'l_forearm', 'lowerarm_l');
    const rFore = this._findBone('rightforearm', 'r_forearm', 'lowerarm_r');
    const lUpLeg = this._findBone('leftupleg', 'l_thigh', 'thigh_l');
    const rUpLeg = this._findBone('rightupleg', 'r_thigh', 'thigh_r');
    const lLeg = this._findBone('leftleg', 'l_calf', 'calf_l');
    const rLeg = this._findBone('rightleg', 'r_calf', 'calf_r');

    const rot = (bone, x, y, z) => {
      if (!bone) return;
      bone.rotation.x += x;
      bone.rotation.y += y;
      bone.rotation.z += z;
    };

    if (this.activeAnim === 'idle') {
      if (hips) hips.position.y += Math.sin(t * 2.2) * 0.015;
      rot(spine, Math.sin(t * 2.2) * 0.03, 0, 0);
      rot(head, 0, Math.sin(t * 1.1) * 0.12, 0);
      rot(lArm, 0, 0, Math.sin(t * 2.2) * 0.05);
      rot(rArm, 0, 0, -Math.sin(t * 2.2) * 0.05);
    } else if (this.activeAnim === 'walk') {
      const s = Math.sin(t * 5.0);
      const c = Math.cos(t * 5.0);
      if (hips) hips.position.y += Math.abs(c) * 0.035;
      rot(spine, 0.06, s * 0.08, 0);
      rot(lUpLeg, s * 0.45, 0, 0);
      rot(rUpLeg, -s * 0.45, 0, 0);
      rot(lLeg, Math.max(0, -c) * 0.55, 0, 0);
      rot(rLeg, Math.max(0, c) * 0.55, 0, 0);
      rot(lArm, -s * 0.35, 0, 0);
      rot(rArm, s * 0.35, 0, 0);
    } else if (this.activeAnim === 'run') {
      const s = Math.sin(t * 9.0);
      const c = Math.cos(t * 9.0);
      if (hips) hips.position.y += Math.abs(c) * 0.07;
      rot(spine, 0.2, s * 0.12, 0);
      rot(lUpLeg, s * 0.75, 0, 0);
      rot(rUpLeg, -s * 0.75, 0, 0);
      rot(lLeg, Math.max(0, -c) * 0.95, 0, 0);
      rot(rLeg, Math.max(0, c) * 0.95, 0, 0);
      rot(lArm, -s * 0.7, 0, 0);
      rot(rArm, s * 0.7, 0, 0);
      rot(lFore, -0.65, 0, 0);
      rot(rFore, -0.65, 0, 0);
    } else if (this.activeAnim === 'jump') {
      const p = (t * 2.2) % (Math.PI * 2);
      const arc = Math.max(0, Math.sin(p));
      if (hips) hips.position.y += arc * 0.42;
      rot(lArm, 0, 0, -arc * 0.9);
      rot(rArm, 0, 0, arc * 0.9);
      rot(lUpLeg, -arc * 0.45, 0, 0);
      rot(rUpLeg, -arc * 0.45, 0, 0);
      rot(lLeg, arc * 0.7, 0, 0);
      rot(rLeg, arc * 0.7, 0, 0);
    } else if (this.activeAnim === 'wave') {
      rot(rArm, 0, 0, 1.85);
      rot(rFore, 0, 0, Math.sin(t * 7.0) * 0.45);
      rot(head, 0, 0, Math.sin(t * 3.5) * 0.08);
    }
  }

  _animate() {
    requestAnimationFrame(() => this._animate());
    const dt = this.clock.getDelta();
    const elapsed = this.clock.elapsedTime;
    if (this.mixer) {
      this.mixer.update(dt);
    } else {
      this._applyProceduralAnimation(elapsed);
    }
    this.controls.update();
    this.renderer.render(this.scene, this.camera);
  }
}
