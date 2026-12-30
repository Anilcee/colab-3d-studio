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

    if (typeof root.updateMatrixWorld === 'function') root.updateMatrixWorld(true);
    for (const [bone, pose] of this.restPose.entries()) {
      const wq = new THREE.Quaternion();
      if (typeof bone.getWorldQuaternion === 'function') bone.getWorldQuaternion(wq);
      pose.worldQuat = wq;
      const pwq = new THREE.Quaternion();
      if (bone.parent && typeof bone.parent.getWorldQuaternion === 'function') {
        bone.parent.getWorldQuaternion(pwq);
      }
      pose.parentWorldQuatInv = pwq.clone().invert();
      const ws = new THREE.Vector3(1, 1, 1);
      if (bone.parent && typeof bone.parent.getWorldScale === 'function') {
        bone.parent.getWorldScale(ws);
      }
      pose.parentScaleY = Math.max(Math.abs(ws.y), 1e-4);
    }

    let boneCount = Object.keys(this.bones).length;
    this.rigMap = boneCount > 0 ? this._buildRigMap(root) : {};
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

  _buildRigMap(root) {
    const map = {
      hips: this._findBone('hips', 'pelvis', 'root'),
      spine: this._findBone('spine', 'chest', 'torso'),
      head: this._findBone('head'),
      lArm: this._findBone('leftarm', 'l_arm', 'left_upperarm', 'upperarm_l'),
      rArm: this._findBone('rightarm', 'r_arm', 'right_upperarm', 'upperarm_r'),
      lFore: this._findBone('leftforearm', 'l_forearm', 'lowerarm_l'),
      rFore: this._findBone('rightforearm', 'r_forearm', 'lowerarm_r'),
      lUpLeg: this._findBone('leftupleg', 'l_thigh', 'thigh_l'),
      rUpLeg: this._findBone('rightupleg', 'r_thigh', 'thigh_r'),
      lLeg: this._findBone('leftleg', 'l_calf', 'calf_l'),
      rLeg: this._findBone('rightleg', 'r_calf', 'calf_r'),
    };
    if (map.lArm && map.rArm && map.lUpLeg && map.rUpLeg) return map;

    // Spatial/geometric fallback for generic template-free rigs (e.g. SkinTokens bone_0..bone_N)
    const allBones = Object.values(this.bones);
    if (!allBones.length) return map;
    if (typeof root.updateMatrixWorld === 'function') root.updateMatrixWorld(true);

    const items = allBones.map((bone) => {
      const pos = new THREE.Vector3();
      if (typeof bone.getWorldPosition === 'function') bone.getWorldPosition(pos);
      else if (bone.position) pos.copy(bone.position);
      const boneChildren = (bone.children || []).filter((c) => c.isBone);
      return { bone, pos, boneChildren };
    });

    let minX = Infinity, maxX = -Infinity, minY = Infinity, maxY = -Infinity;
    for (const it of items) {
      if (it.pos.x < minX) minX = it.pos.x;
      if (it.pos.x > maxX) maxX = it.pos.x;
      if (it.pos.y < minY) minY = it.pos.y;
      if (it.pos.y > maxY) maxY = it.pos.y;
    }
    const cx = (minX + maxX) * 0.5;
    const width = Math.max(maxX - minX, 1e-4);
    const height = Math.max(maxY - minY, 1e-4);
    for (const it of items) {
      it.nx = (it.pos.x - cx) / width;
      it.ny = (it.pos.y - minY) / height;
    }

    const byBone = new Map(items.map((it) => [it.bone, it]));

    if (!map.hips) {
      const rootBone = items.find((it) => !it.bone.parent || !it.bone.parent.isBone);
      map.hips = rootBone ? rootBone.bone : items.sort((a, b) => Math.abs(a.ny - 0.48) - Math.abs(b.ny - 0.48))[0].bone;
    }
    const hipsNy = (byBone.get(map.hips) || { ny: 0.45 }).ny;

    if (!map.spine) {
      const spines = items
        .filter((it) => it.bone !== map.hips && Math.abs(it.nx) < 0.14 && it.ny > hipsNy + 0.04 && it.ny < 0.80)
        .sort((a, b) => a.ny - b.ny);
      if (spines.length) map.spine = spines[0].bone;
    }
    if (!map.head) {
      const heads = items
        .filter((it) => Math.abs(it.nx) < 0.14 && it.ny > 0.70)
        .sort((a, b) => b.ny - a.ny);
      if (heads.length) map.head = heads[0].bone;
    }

    const pickArm = (sideSign) => {
      const cands = items
        .filter((it) => it.nx * sideSign > 0.14 && it.ny > 0.48 && it.boneChildren.length > 0)
        .sort((a, b) => Math.abs(a.nx) - Math.abs(b.nx));
      if (!cands.length) return [null, null];
      // Skip clavicle if parent is torso and child is upper arm, or pick shoulder joint directly
      const upper = cands[0];
      const foreCand = upper.boneChildren
        .map((c) => byBone.get(c))
        .filter(Boolean)
        .sort((a, b) => b.nx * sideSign - a.nx * sideSign)[0];
      return [upper.bone, foreCand ? foreCand.bone : null];
    };

    const pickLeg = (sideSign) => {
      const cands = items
        .filter((it) => it.nx * sideSign > 0.04 && it.ny <= hipsNy + 0.08 && it.ny > 0.22 && it.boneChildren.length > 0)
        .sort((a, b) => b.ny - a.ny);
      if (!cands.length) return [null, null];
      const thigh = cands[0];
      const kneeCand = thigh.boneChildren
        .map((c) => byBone.get(c))
        .filter(Boolean)
        .sort((a, b) => a.ny - b.ny)[0];
      return [thigh.bone, kneeCand ? kneeCand.bone : null];
    };

    const [la, lf] = pickArm(-1);
    const [ra, rf] = pickArm(1);
    const [lul, ll] = pickLeg(-1);
    const [rul, rl] = pickLeg(1);

    map.lArm = map.lArm || la;
    map.lFore = map.lFore || lf;
    map.rArm = map.rArm || ra;
    map.rFore = map.rFore || rf;
    map.lUpLeg = map.lUpLeg || lul;
    map.lLeg = map.lLeg || ll;
    map.rUpLeg = map.rUpLeg || rul;
    map.rLeg = map.rLeg || rl;
    return map;
  }

  _applyProceduralAnimation(t) {
    if (!this.restPose.size || this.activeAnim === 'rest') return;
    this._resetRestPose();

    const { hips, spine, head, lArm, rArm, lFore, rFore, lUpLeg, rUpLeg, lLeg, rLeg } = this.rigMap || {};

    // Rotate any bone around canonical WORLD axes (X=pitch, Y=yaw, Z=roll) regardless of local bone roll
    const rotWorld = (bone, rx, ry, rz) => {
      if (!bone) return;
      const pose = this.restPose.get(bone);
      if (!pose || !pose.worldQuat) return;
      const delta = new THREE.Quaternion().setFromEuler(new THREE.Euler(rx, ry, rz, 'XYZ'));
      const wInv = pose.worldQuat.clone().invert();
      const localDelta = wInv.multiply(delta).multiply(pose.worldQuat);
      bone.quaternion.copy(pose.quat).multiply(localDelta);
    };

    // Translate bone vertically along WORLD +Y regardless of root orientation/scale
    const bobWorldY = (bone, dy) => {
      if (!bone) return;
      const pose = this.restPose.get(bone);
      if (!pose || !pose.parentWorldQuatInv) return;
      const delta = new THREE.Vector3(0, dy / pose.parentScaleY, 0).applyQuaternion(pose.parentWorldQuatInv);
      bone.position.copy(pose.pos).add(delta);
    };

    // World-space conventions (character facing +Z, +Y up, +X viewer-right, -X viewer-left):
    // - Hanging limb along -Y: rx < 0 swings FORWARD (+Z), rx > 0 swings BACKWARD (-Z)
    // - Knee bend backward: rx > 0 | Elbow bend forward: rx < 0
    // - Raise +X arm UP: rz > 0 | Raise -X arm UP: rz < 0
    if (this.activeAnim === 'idle') {
      bobWorldY(hips, Math.sin(t * 2.2) * 0.015);
      rotWorld(spine, Math.sin(t * 2.2) * 0.03, 0, 0);
      rotWorld(head, 0, Math.sin(t * 1.1) * 0.14, 0);
      rotWorld(lArm, 0, 0, -Math.sin(t * 2.2) * 0.05);
      rotWorld(rArm, 0, 0, Math.sin(t * 2.2) * 0.05);
    } else if (this.activeAnim === 'walk') {
      const s = Math.sin(t * 5.0);
      const c = Math.cos(t * 5.0);
      bobWorldY(hips, Math.abs(c) * 0.03);
      rotWorld(spine, 0.05, s * 0.08, 0);
      rotWorld(lUpLeg, -s * 0.42, 0, 0);
      rotWorld(rUpLeg, s * 0.42, 0, 0);
      rotWorld(lLeg, Math.max(0, c) * 0.55, 0, 0);
      rotWorld(rLeg, Math.max(0, -c) * 0.55, 0, 0);
      rotWorld(lArm, s * 0.35, 0, 0);
      rotWorld(rArm, -s * 0.35, 0, 0);
      rotWorld(lFore, -0.2, 0, 0);
      rotWorld(rFore, -0.2, 0, 0);
    } else if (this.activeAnim === 'run') {
      const s = Math.sin(t * 8.5);
      const c = Math.cos(t * 8.5);
      bobWorldY(hips, Math.abs(c) * 0.06);
      rotWorld(spine, 0.16, s * 0.12, 0);
      rotWorld(lUpLeg, -s * 0.72, 0, 0);
      rotWorld(rUpLeg, s * 0.72, 0, 0);
      rotWorld(lLeg, Math.max(0, c) * 0.95, 0, 0);
      rotWorld(rLeg, Math.max(0, -c) * 0.95, 0, 0);
      rotWorld(lArm, s * 0.65, 0, 0);
      rotWorld(rArm, -s * 0.65, 0, 0);
      rotWorld(lFore, -0.65, 0, 0);
      rotWorld(rFore, -0.65, 0, 0);
    } else if (this.activeAnim === 'jump') {
      const p = (t * 2.2) % (Math.PI * 2);
      const arc = Math.max(0, Math.sin(p));
      bobWorldY(hips, arc * 0.35);
      rotWorld(lArm, -arc * 0.3, 0, -arc * 1.1);
      rotWorld(rArm, -arc * 0.3, 0, arc * 1.1);
      rotWorld(lUpLeg, -arc * 0.45, 0, 0);
      rotWorld(rUpLeg, -arc * 0.45, 0, 0);
      rotWorld(lLeg, arc * 0.75, 0, 0);
      rotWorld(rLeg, arc * 0.75, 0, 0);
    } else if (this.activeAnim === 'wave') {
      rotWorld(rArm, 0, 0, 1.85);
      rotWorld(rFore, 0, 0, Math.sin(t * 7.0) * 0.42);
      rotWorld(head, 0, 0, Math.sin(t * 3.5) * 0.08);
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
