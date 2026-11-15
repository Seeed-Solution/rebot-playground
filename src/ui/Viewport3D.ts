/**
 * Three.js viewport: renders MuJoCo geoms (Z-up) inside a rotated root group,
 * plus TCP triad, ghost trajectory, keep-out boxes and the Level 5 policy_cam capture.
 */

import * as THREE from 'three';
import { OrbitControls } from 'three/examples/jsm/controls/OrbitControls.js';
import type { GeomMeta, SimSnapshot } from '../adapters/types.ts';

export interface KeepoutBox {
  name: string;
  min: [number, number, number];
  max: [number, number, number];
}

const PCAM_SIZE = 64;
const SLOW_FRAME_MS = 40;

export class Viewport3D {
  private readonly container: HTMLElement;
  private readonly renderer: THREE.WebGLRenderer;
  private readonly scene = new THREE.Scene();
  private readonly camera: THREE.PerspectiveCamera;
  private readonly controls: OrbitControls;
  private readonly rootGroup = new THREE.Group();
  private readonly geomGroup = new THREE.Group();
  private readonly keepoutGroup = new THREE.Group();
  private readonly grid: THREE.GridHelper;
  private readonly triad: THREE.AxesHelper;
  private ghostLine: THREE.Line | null = null;

  private readonly mainLights: Array<{ light: THREE.Light; intensity: number }> = [];
  private readonly sunLight: THREE.DirectionalLight;
  private readonly pcamAmbient = new THREE.AmbientLight(0xffffff, 0);
  private readonly pcamSun = new THREE.DirectionalLight(0xffffff, 0);

  private readonly policyCamera: THREE.PerspectiveCamera;
  private readonly policyRenderTarget: THREE.WebGLRenderTarget;
  private readonly rawPixels = new Uint8Array(PCAM_SIZE * PCAM_SIZE * 4);
  private policyFrameListener: ((frame: Uint8Array) => void) | null = null;

  private meshes = new Map<number, THREE.Mesh>();
  private indicators: Array<{ name: string; mat: THREE.MeshStandardMaterial }> = [];

  private rafId = 0;
  private lastRender = 0;
  private frameTimes: number[] = [];
  private shadowsDropped = false;
  private readonly resizeObserver: ResizeObserver;

  constructor(container: HTMLElement) {
    this.container = container;
    this.renderer = new THREE.WebGLRenderer({
      antialias: true,
      powerPreference: 'high-performance',
      preserveDrawingBuffer: false,
      alpha: false,
    });
    this.renderer.outputColorSpace = THREE.SRGBColorSpace;
    this.renderer.toneMapping = THREE.ACESFilmicToneMapping;
    this.renderer.toneMappingExposure = 1.05;
    this.renderer.shadowMap.enabled = true;
    this.renderer.shadowMap.type = THREE.PCFSoftShadowMap;
    this.renderer.domElement.className = 'viewport-canvas';
    container.appendChild(this.renderer.domElement);

    this.scene.background = new THREE.Color(0x0b0f14);
    this.scene.fog = new THREE.Fog(0x0b0f14, 2.5, 6);

    this.camera = new THREE.PerspectiveCamera(42, 1, 0.01, 20);
    this.controls = new OrbitControls(this.camera, this.renderer.domElement);
    this.controls.enableDamping = true;
    this.controls.dampingFactor = 0.12;
    this.controls.minDistance = 0.25;
    this.controls.maxDistance = 3;
    this.controls.maxPolarAngle = Math.PI * 0.495;
    this.controls.update();

    // Lighting
    const hemi = new THREE.HemisphereLight(0xdbe7f5, 0x1a1f26, 0.9);
    const ambient = new THREE.AmbientLight(0xffffff, 0.25);
    this.sunLight = new THREE.DirectionalLight(0xffffff, 2.2);
    this.sunLight.position.set(1.2, 2.0, 0.8);
    this.sunLight.castShadow = true;
    this.sunLight.shadow.mapSize.set(1024, 1024);
    const sc = this.sunLight.shadow.camera;
    sc.left = -0.8;
    sc.right = 0.8;
    sc.top = 0.8;
    sc.bottom = -0.8;
    sc.near = 0.5;
    sc.far = 4;
    this.sunLight.shadow.bias = -0.0005;
    const rim = new THREE.DirectionalLight(0x9cc8ff, 0.6);
    rim.position.set(-1.2, 0.8, -1.0);
    for (const l of [hemi, ambient, this.sunLight, rim]) {
      this.scene.add(l);
      this.mainLights.push({ light: l, intensity: l.intensity });
    }
    // Neutral lights used only during policy_cam capture (intensity 0 otherwise -> no shader recompiles)
    this.pcamSun.position.set(0.23, 2.0, 0.14);
    this.pcamSun.target.position.set(0.23, 0, 0.14);
    this.scene.add(this.pcamAmbient, this.pcamSun, this.pcamSun.target);

    this.grid = new THREE.GridHelper(2, 40, 0x334155, 0x1e293b);
    (this.grid.material as THREE.Material).transparent = true;
    (this.grid.material as THREE.Material).opacity = 0.6;
    this.grid.position.y = -0.0005;
    this.scene.add(this.grid);

    this.rootGroup.rotation.x = -Math.PI / 2;
    this.scene.add(this.rootGroup);
    this.rootGroup.add(this.geomGroup, this.keepoutGroup);

    this.triad = new THREE.AxesHelper(0.05);
    (this.triad.material as THREE.Material).depthTest = false;
    this.triad.renderOrder = 10;
    this.triad.visible = false;
    this.rootGroup.add(this.triad);

    // policy_cam: MuJoCo pos (0.23,-0.14,0.34), looking down at (0.23,-0.14,0.011), +Y up in image
    this.policyCamera = new THREE.PerspectiveCamera(45, 1.0, 0.05, 2.0);
    this.policyCamera.position.set(0.23, 0.34, 0.14);
    this.policyCamera.up.set(0, 0, -1);
    this.policyCamera.lookAt(0.23, 0.011, 0.14);
    this.policyCamera.updateMatrixWorld();
    this.scene.add(this.policyCamera);
    this.policyRenderTarget = new THREE.WebGLRenderTarget(PCAM_SIZE, PCAM_SIZE, {
      format: THREE.RGBAFormat,
      type: THREE.UnsignedByteType,
    });
    // sRGB-encode the offscreen output so the policy sees display-referred RGB
    this.policyRenderTarget.texture.colorSpace = THREE.SRGBColorSpace;

    this.resizeObserver = new ResizeObserver(() => this.resize());
    this.resizeObserver.observe(container);
    this.resize();
    this.resetView();
    this.rafId = requestAnimationFrame(this.tick);
  }

  private isMobile(): boolean {
    return window.innerWidth < 768;
  }

  private resize(): void {
    const w = Math.max(1, this.container.clientWidth);
    const h = Math.max(1, this.container.clientHeight);
    this.renderer.setPixelRatio(Math.min(window.devicePixelRatio || 1, this.isMobile() ? 1.5 : 2));
    this.renderer.setSize(w, h, false);
    this.camera.aspect = w / h;
    this.camera.updateProjectionMatrix();
  }

  private tick = (now: number): void => {
    this.rafId = requestAnimationFrame(this.tick);
    const minInterval = this.isMobile() ? 1000 / 30 : 1000 / 60;
    const elapsed = now - this.lastRender;
    if (elapsed < minInterval - 1) return;
    if (this.lastRender > 0) this.trackFrameTime(elapsed);
    this.lastRender = now;
    this.controls.update();
    this.renderer.render(this.scene, this.camera);
  };

  private trackFrameTime(ms: number): void {
    if (this.shadowsDropped || document.hidden) return;
    this.frameTimes.push(ms);
    if (this.frameTimes.length > 60) this.frameTimes.shift();
    if (this.frameTimes.length < 60) return;
    const avg = this.frameTimes.reduce((a, b) => a + b, 0) / this.frameTimes.length;
    if (avg > SLOW_FRAME_MS) {
      this.shadowsDropped = true;
      this.renderer.shadowMap.enabled = false;
      this.sunLight.castShadow = false;
      this.meshes.forEach((m) => {
        (m.material as THREE.Material).needsUpdate = true;
      });
    }
  }

  // ---------------------------------------------------------------- scene build

  public rebuildScene(metas: GeomMeta[]): void {
    this.clearGeoms();
    for (const meta of metas) {
      if (meta.hidden) continue;
      const geom = this.buildGeometry(meta);
      if (!geom) continue;
      const rgba = meta.rgba ?? [0.6, 0.6, 0.6, 1];
      const color = new THREE.Color();
      color.setRGB(rgba[0], rgba[1], rgba[2], THREE.SRGBColorSpace);
      const material = new THREE.MeshStandardMaterial({
        color,
        transparent: rgba[3] < 1.0,
        opacity: rgba[3],
        roughness: 0.45,
        metalness: 0.25,
      });
      if (meta.type === 0) {
        material.metalness = 0;
        material.roughness = 0.9;
      }
      const mesh = new THREE.Mesh(geom, material);
      mesh.name = meta.name;
      mesh.matrixAutoUpdate = false;
      mesh.castShadow = meta.type !== 0 && rgba[3] >= 0.5;
      mesh.receiveShadow = true;
      this.geomGroup.add(mesh);
      this.meshes.set(meta.id, mesh);
      if (meta.type === 2 && /led|indicator/.test(meta.name)) {
        this.indicators.push({ name: meta.name, mat: material });
      }
    }
    // Hide the helper grid when the scene ships its own floor plane
    this.grid.visible = !metas.some((m) => m.type === 0 && !m.hidden);
  }

  private buildGeometry(meta: GeomMeta): THREE.BufferGeometry | null {
    const s = meta.size;
    switch (meta.type) {
      case 0: {
        const w = s[0] > 0 ? s[0] * 2 : 3;
        const h = s[1] > 0 ? s[1] * 2 : 3;
        return new THREE.PlaneGeometry(w, h);
      }
      case 2:
        return new THREE.SphereGeometry(s[0], 24, 24);
      case 3: {
        const g = new THREE.CapsuleGeometry(s[0], s[1] * 2, 8, 16);
        g.rotateX(Math.PI / 2);
        return g;
      }
      case 4: {
        const g = new THREE.SphereGeometry(1, 24, 16);
        g.scale(s[0], s[1], s[2]);
        return g;
      }
      case 5: {
        const g = new THREE.CylinderGeometry(s[0], s[0], s[1] * 2, 24);
        g.rotateX(Math.PI / 2);
        return g;
      }
      case 6:
        return new THREE.BoxGeometry(s[0] * 2, s[1] * 2, s[2] * 2);
      case 7: {
        if (!meta.meshVert || !meta.meshFace) return null;
        const g = new THREE.BufferGeometry();
        g.setAttribute('position', new THREE.BufferAttribute(meta.meshVert, 3));
        // drawElements rejects signed INT indices; MuJoCo faces are non-negative Int32
        g.setIndex(new THREE.BufferAttribute(new Uint32Array(meta.meshFace), 1));
        g.computeVertexNormals();
        return g;
      }
      default:
        return null;
    }
  }

  private clearGeoms(): void {
    disposeTree(this.geomGroup);
    this.geomGroup.clear();
    this.meshes.clear();
    this.indicators = [];
  }

  // ---------------------------------------------------------------- per-frame state

  public updateSnapshot(snap: SimSnapshot | null): void {
    if (!snap) return;
    const gp = snap.geomPos;
    const gm = snap.geomMat;
    if (gp && gm) {
      this.meshes.forEach((mesh, i) => {
        if (i * 3 + 2 >= gp.length || i * 9 + 8 >= gm.length) return;
        const o = i * 9;
        mesh.matrix.set(
          gm[o], gm[o + 1], gm[o + 2], gp[i * 3],
          gm[o + 3], gm[o + 4], gm[o + 5], gp[i * 3 + 1],
          gm[o + 6], gm[o + 7], gm[o + 8], gp[i * 3 + 2],
          0, 0, 0, 1
        );
        mesh.matrixWorldNeedsUpdate = true;
      });
    }
    if (snap.tcp && snap.tcp.length === 3) {
      this.triad.position.set(snap.tcp[0], snap.tcp[1], snap.tcp[2]);
      this.triad.visible = true;
    }
    this.updateIndicators(snap.io || {});
  }

  private updateIndicators(io: Record<string, boolean | number>): void {
    for (const { name, mat } of this.indicators) {
      let emissive: number | null = null;
      if (name.includes('test_pass') || name.includes('fixture')) {
        const v = io['fixture_test_pass'];
        if (v === true || v === 1) emissive = 0x10b981;
        else if (v === false || v === 0) emissive = 0xef4444;
      } else if (name.includes('brew')) {
        if (io['brew_led']) emissive = 0xf59e0b;
      }
      if (emissive === null) {
        mat.emissive.setHex(0x000000);
        mat.emissiveIntensity = 0;
      } else {
        mat.emissive.setHex(emissive);
        mat.emissiveIntensity = 1.6;
      }
    }
  }

  public updateGhostTrajectory(points: Array<[number, number, number]>): void {
    if (this.ghostLine) {
      this.rootGroup.remove(this.ghostLine);
      disposeTree(this.ghostLine);
      this.ghostLine = null;
    }
    if (!points || points.length < 2) return;
    const geom = new THREE.BufferGeometry().setFromPoints(
      points.map((p) => new THREE.Vector3(p[0], p[1], p[2]))
    );
    const mat = new THREE.LineDashedMaterial({
      color: 0x06b6d4,
      dashSize: 0.012,
      gapSize: 0.007,
      transparent: true,
      opacity: 0.85,
      depthWrite: false,
    });
    const line = new THREE.Line(geom, mat);
    line.computeLineDistances();
    line.renderOrder = 5;
    this.ghostLine = line;
    this.rootGroup.add(line);
  }

  public setKeepoutBoxes(boxes: KeepoutBox[], active: boolean): void {
    disposeTree(this.keepoutGroup);
    this.keepoutGroup.clear();
    if (!active) return;
    for (const b of boxes) {
      const min = new THREE.Vector3(...b.min);
      const max = new THREE.Vector3(...b.max);
      const box = new THREE.Box3(min, max);
      const helper = new THREE.Box3Helper(box, new THREE.Color(0xef4444));
      this.keepoutGroup.add(helper);
      const size = new THREE.Vector3().subVectors(max, min);
      const center = new THREE.Vector3().addVectors(min, max).multiplyScalar(0.5);
      const fill = new THREE.Mesh(
        new THREE.BoxGeometry(size.x, size.y, size.z),
        new THREE.MeshBasicMaterial({ color: 0xef4444, transparent: true, opacity: 0.08, depthWrite: false })
      );
      fill.position.copy(center);
      this.keepoutGroup.add(fill);
    }
  }

  // ---------------------------------------------------------------- policy camera

  public onPolicyFrame(cb: ((frame: Uint8Array) => void) | null): void {
    this.policyFrameListener = cb;
  }

  /** Renders policy_cam synchronously and returns a top-row-first 64×64 RGBA frame. */
  public capturePolicyCamFrame(): Uint8Array {
    const r = this.renderer;
    const prevToneMapping = r.toneMapping;
    const prevBackground = this.scene.background;
    const prevFog = this.scene.fog;
    const overlays: THREE.Object3D[] = [this.keepoutGroup, this.triad, this.grid];
    if (this.ghostLine) overlays.push(this.ghostLine);
    const prevVisible = overlays.map((o) => o.visible);

    r.toneMapping = THREE.NoToneMapping;
    this.scene.background = null;
    this.scene.fog = null;
    overlays.forEach((o) => (o.visible = false));
    this.mainLights.forEach(({ light }) => (light.intensity = 0));
    this.pcamAmbient.intensity = 1.2;
    this.pcamSun.intensity = 1.4;

    const prevClear = r.getClearColor(new THREE.Color());
    const prevAlpha = r.getClearAlpha();
    r.setClearColor(0x000000, 1);
    r.setRenderTarget(this.policyRenderTarget);
    r.clear();
    r.render(this.scene, this.policyCamera);
    r.setRenderTarget(null);
    r.setClearColor(prevClear, prevAlpha);

    r.readRenderTargetPixels(this.policyRenderTarget, 0, 0, PCAM_SIZE, PCAM_SIZE, this.rawPixels);

    r.toneMapping = prevToneMapping;
    this.scene.background = prevBackground;
    this.scene.fog = prevFog;
    overlays.forEach((o, i) => (o.visible = prevVisible[i]));
    this.mainLights.forEach(({ light, intensity }) => (light.intensity = intensity));
    this.pcamAmbient.intensity = 0;
    this.pcamSun.intensity = 0;

    // readRenderTargetPixels is bottom-row-first; ONNX expects row 0 = top (image_y_up=false)
    const rowBytes = PCAM_SIZE * 4;
    const flipped = new Uint8Array(PCAM_SIZE * PCAM_SIZE * 4);
    for (let row = 0; row < PCAM_SIZE; row++) {
      flipped.set(
        this.rawPixels.subarray(row * rowBytes, (row + 1) * rowBytes),
        (PCAM_SIZE - 1 - row) * rowBytes
      );
    }
    // Notify before returning: the adapter transfers (detaches) the buffer afterwards
    this.policyFrameListener?.(flipped);
    return flipped;
  }

  /** Default 3/4 view of the cell; pulls back on portrait viewports so the arm stays in frame. */
  public resetView(): void {
    const target = new THREE.Vector3(0.2, 0.12, 0);
    // MuJoCo view direction (0.68, -0.52, 0.5) -> Three world (x, z, -y)
    const dir = new THREE.Vector3(0.68, 0.5, 0.52).normalize();
    const dist = 1.35 * Math.max(1, Math.pow(1 / Math.max(this.camera.aspect, 0.1), 0.75));
    this.camera.position.copy(target).addScaledVector(dir, dist);
    this.controls.target.copy(target);
    this.controls.update();
  }

  public dispose(): void {
    cancelAnimationFrame(this.rafId);
    this.resizeObserver.disconnect();
    this.controls.dispose();
    disposeTree(this.scene);
    this.policyRenderTarget.dispose();
    this.renderer.dispose();
    this.renderer.domElement.remove();
  }
}

function disposeTree(root: THREE.Object3D): void {
  root.traverse((obj) => {
    const o = obj as THREE.Mesh;
    if (o.geometry) o.geometry.dispose();
    const mat = o.material as THREE.Material | THREE.Material[] | undefined;
    if (!mat) return;
    for (const m of Array.isArray(mat) ? mat : [mat]) {
      for (const v of Object.values(m)) {
        if (v instanceof THREE.Texture) v.dispose();
      }
      m.dispose();
    }
  });
}
