/**
 * Three.js viewport: renders MuJoCo geoms (Z-up) inside a rotated root group, the authentic
 * B601-DM URDF visual, a studio workstation and per-scene props tracked 1:1 to MuJoCo
 * transforms, plus TCP triad, ghost trajectory, keep-out boxes and the Level 5 policy_cam capture.
 *
 * policy_cam invariant: capturePolicyCamFrame() renders exactly the raw MuJoCo geoms with their
 * original flat materials under neutral lights (all decorative visuals and the environment map
 * are switched off), so the 64x64 ONNX input is independent of the decorative renderer.
 */

import * as THREE from 'three';
import { OrbitControls } from 'three/examples/jsm/controls/OrbitControls.js';
import { RoomEnvironment } from 'three/examples/jsm/environments/RoomEnvironment.js';
import type { GeomMeta, RobotId, SimSnapshot, ToolId } from '../adapters/types.ts';
import { B601RobotVisual, B601_READY_POSE, loadB601Assets, releaseCachedRobotGpu } from './RobotVisual.ts';
import { SceneVisuals } from './SceneVisuals.ts';

export interface ViewportContext {
  robot: RobotId;
  sceneId: string;
  toolId: ToolId;
}

export interface KeepoutBox {
  name: string;
  min: [number, number, number];
  max: [number, number, number];
}

const PCAM_SIZE = 64;
const SLOW_FRAME_MS = 40;

/** Raw MuJoCo geoms of the B601-DM arm and its tools (replaced by the URDF visual). */
const ARM_BODIES = new Set([
  'base_link',
  'link1',
  'link2',
  'link3',
  'link4',
  'link5',
  'link6',
  'end_link',
  'finger_left',
  'finger_right',
  'cup_jaw_left',
  'cup_jaw_right',
  'driver_spindle',
  'suction_valve_body',
]);
const ARM_GEOM_RE = /^(base_link|link\d|end_link|finger_(left|right)|palm|motor_housing|left_\w+|right_\w+|cup_(palm|motor_housing|carriage_\w+|pad_\w+)|suction_\w+|driver_\w+|wrist\w*)$/;

function isArmGeom(m: GeomMeta): boolean {
  return ARM_BODIES.has(m.bodyName || '') || ARM_GEOM_RE.test(m.name || '');
}

interface RawGeom {
  meta: GeomMeta;
  mesh: THREE.Mesh;
  pcamMat: THREE.Material;
  displayMat: THREE.Material;
  sceneHidden: boolean;
  arm: boolean;
}

const SKY_VERT = `
varying vec3 vDir;
void main() {
  vDir = position;
  gl_Position = projectionMatrix * modelViewMatrix * vec4(position, 1.0);
}`;
const SKY_FRAG = `
uniform vec3 horizon;
uniform vec3 zenith;
uniform vec3 ground;
varying vec3 vDir;
void main() {
  float h = normalize(vDir).y;
  vec3 c = h >= 0.0 ? mix(horizon, zenith, pow(clamp(h, 0.0, 1.0), 0.6)) : mix(horizon, ground, clamp(-h * 3.0, 0.0, 1.0));
  gl_FragColor = vec4(c, 1.0);
  #include <colorspace_fragment>
}`;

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

  private readonly pmrem: THREE.PMREMGenerator;
  private readonly envRT: THREE.WebGLRenderTarget;
  private readonly sky: THREE.Mesh;
  private readonly sceneVisuals = new SceneVisuals();

  private readonly policyCamera: THREE.PerspectiveCamera;
  private readonly policyRenderTarget: THREE.WebGLRenderTarget;
  private readonly rawPixels = new Uint8Array(PCAM_SIZE * PCAM_SIZE * 4);
  private policyFrameListener: ((frame: Uint8Array) => void) | null = null;

  private meshes = new Map<number, THREE.Mesh>();
  private raw: RawGeom[] = [];
  private indicators: Array<{ name: string; mat: THREE.MeshStandardMaterial }> = [];

  private baseUrl = '';
  private ctx: ViewportContext = { robot: 'b601dm', sceneId: '', toolId: 'default' };
  private sceneRobot: RobotId = 'b601dm';
  private robotVisual: B601RobotVisual | null = null;
  private robotLoading = false;
  private robotLoadFailed = false;
  private lastSnap: SimSnapshot | null = null;
  private disposed = false;

  private rafId = 0;
  private lastRender = 0;
  private frameTimes: number[] = [];
  /** Adaptive quality: 0 full, 1 no shadows, 2 render scale 0.75, 3 render scale 0.5. */
  private qualityLevel = 0;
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
    // Software GL (SwiftShader / llvmpipe): start at the lowest quality tier so the main thread
    // stays responsive to the worker's synchronous policy_cam requests.
    // `?gfx=high` keeps full quality (screenshots / review on software GL).
    const forceHigh = new URLSearchParams(window.location.search).get('gfx') === 'high';
    if (!forceHigh && isSoftwareRenderer(this.renderer)) {
      this.qualityLevel = 3;
      this.renderer.shadowMap.enabled = false;
    }
    container.appendChild(this.renderer.domElement);

    // Studio image-based lighting
    this.pmrem = new THREE.PMREMGenerator(this.renderer);
    const room = new RoomEnvironment();
    this.envRT = this.pmrem.fromScene(room, 0.04);
    room.traverse((o) => {
      const m = o as THREE.Mesh;
      if (m.geometry) m.geometry.dispose();
      const mat = m.material as THREE.Material | THREE.Material[] | undefined;
      if (mat) (Array.isArray(mat) ? mat : [mat]).forEach((x) => x.dispose());
    });
    this.scene.environment = this.envRT.texture;
    this.scene.environmentIntensity = 0.65;

    this.scene.background = new THREE.Color(0x080b11);
    this.scene.fog = new THREE.Fog(0x0c111a, 3.2, 10);
    this.sky = new THREE.Mesh(
      new THREE.SphereGeometry(12, 32, 16),
      new THREE.ShaderMaterial({
        vertexShader: SKY_VERT,
        fragmentShader: SKY_FRAG,
        side: THREE.BackSide,
        depthWrite: false,
        fog: false,
        uniforms: {
          horizon: { value: new THREE.Color(0x121926) },
          zenith: { value: new THREE.Color(0x080b11) },
          ground: { value: new THREE.Color(0x0a0e15) },
        },
      })
    );
    this.sky.renderOrder = -10;
    this.sky.frustumCulled = false;
    this.scene.add(this.sky);

    this.camera = new THREE.PerspectiveCamera(40, 1, 0.01, 30);
    this.controls = new OrbitControls(this.camera, this.renderer.domElement);
    this.controls.enableDamping = true;
    this.controls.dampingFactor = 0.12;
    this.controls.minDistance = 0.25;
    this.controls.maxDistance = 3.5;
    this.controls.maxPolarAngle = Math.PI * 0.495;
    this.controls.update();

    // Lighting (the environment map supplies most of the fill)
    const hemi = new THREE.HemisphereLight(0xdbe7f5, 0x1a1f26, 0.45);
    const ambient = new THREE.AmbientLight(0xffffff, 0.08);
    this.sunLight = new THREE.DirectionalLight(0xfff4e6, 2.1);
    this.sunLight.position.set(1.0, 2.0, 0.9);
    this.sunLight.target.position.set(0.25, 0, -0.05);
    this.sunLight.castShadow = this.qualityLevel === 0;
    this.sunLight.shadow.mapSize.set(2048, 2048);
    const sc = this.sunLight.shadow.camera;
    sc.left = -0.75;
    sc.right = 0.75;
    sc.top = 0.75;
    sc.bottom = -0.75;
    sc.near = 0.5;
    sc.far = 4.5;
    this.sunLight.shadow.bias = -0.0004;
    this.sunLight.shadow.normalBias = 0.01;
    const rim = new THREE.DirectionalLight(0x9cc8ff, 0.9);
    rim.position.set(-1.2, 0.9, -1.0);
    for (const l of [hemi, ambient, this.sunLight, rim]) {
      this.scene.add(l);
      this.mainLights.push({ light: l, intensity: l.intensity });
    }
    this.scene.add(this.sunLight.target);
    // Neutral lights used only during policy_cam capture (intensity 0 otherwise -> no shader recompiles)
    this.pcamSun.position.set(0.23, 2.0, 0.14);
    this.pcamSun.target.position.set(0.23, 0, 0.14);
    this.scene.add(this.pcamAmbient, this.pcamSun, this.pcamSun.target);

    this.grid = new THREE.GridHelper(2, 40, 0x334155, 0x1e293b);
    (this.grid.material as THREE.Material).transparent = true;
    (this.grid.material as THREE.Material).opacity = 0.6;
    this.grid.position.y = -0.0005;
    this.grid.visible = false;
    this.scene.add(this.grid);

    this.rootGroup.rotation.x = -Math.PI / 2;
    this.scene.add(this.rootGroup);
    this.rootGroup.add(this.geomGroup, this.keepoutGroup, this.sceneVisuals.root);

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
    const scale = this.qualityLevel >= 3 ? 0.5 : this.qualityLevel >= 2 ? 0.75 : 1;
    this.renderer.setPixelRatio(Math.min(window.devicePixelRatio || 1, this.isMobile() ? 1.5 : 2) * scale);
    this.renderer.setSize(w, h, false);
    this.camera.aspect = w / h;
    // Shift the optical centre up so the cell sits in the band between the top HUD and bottom dock
    this.camera.setViewOffset(w, h, 0, Math.round(h * 0.04), w, h);
    this.camera.updateProjectionMatrix();
  }

  private tick = (now: number): void => {
    this.rafId = requestAnimationFrame(this.tick);
    // Mobile and degraded tiers cap at 30 fps; the lowest tier at 20 fps to leave idle main-thread time
    const fps = this.qualityLevel >= 3 ? 20 : this.isMobile() || this.qualityLevel >= 2 ? 30 : 60;
    const minInterval = 1000 / fps;
    const elapsed = now - this.lastRender;
    if (elapsed < minInterval - 1) return;
    if (this.lastRender > 0) this.trackFrameTime(elapsed);
    const dt = this.lastRender > 0 ? Math.min(0.1, elapsed / 1000) : 0;
    this.lastRender = now;
    this.robotVisual?.animate(dt);
    this.sceneVisuals.animate(dt);
    this.controls.update();
    this.renderer.render(this.scene, this.camera);
  };

  /**
   * Steps quality down while the average frame time over a 20-frame window exceeds SLOW_FRAME_MS.
   * Long frames also delay the worker's policy_cam requests (500 ms budget), so this matters for L5.
   */
  private trackFrameTime(ms: number): void {
    if (this.qualityLevel >= 3 || document.hidden) return;
    this.frameTimes.push(ms);
    if (this.frameTimes.length < 20) return;
    const avg = this.frameTimes.reduce((a, b) => a + b, 0) / this.frameTimes.length;
    this.frameTimes = [];
    if (avg <= SLOW_FRAME_MS) return;
    this.qualityLevel++;
    if (this.qualityLevel === 1) {
      this.renderer.shadowMap.enabled = false;
      this.sunLight.castShadow = false;
      this.scene.traverse((o) => {
        const mat = (o as THREE.Mesh).material as THREE.Material | THREE.Material[] | undefined;
        if (mat) (Array.isArray(mat) ? mat : [mat]).forEach((m) => (m.needsUpdate = true));
      });
    } else {
      this.resize();
    }
  }

  // ---------------------------------------------------------------- context

  /** Base URL (ends with '/') used to resolve public/ assets such as models/. */
  public setBaseUrl(baseUrl: string): void {
    if (baseUrl === this.baseUrl) return;
    this.baseUrl = baseUrl;
    this.robotLoadFailed = false;
    this.ensureRobotVisual();
  }

  /** Robot / scene / tool context; called before every rebuildScene() and on tool change. */
  public setContext(ctx: ViewportContext): void {
    this.ctx = { ...ctx };
    this.sceneRobot = ctx.robot;
    this.robotVisual?.setTool(ctx.toolId);
    this.ensureRobotVisual();
    this.applyVisibility();
  }

  private ensureRobotVisual(): void {
    if (this.robotVisual || this.robotLoading || this.robotLoadFailed || !this.baseUrl) return;
    if (this.sceneRobot !== 'b601dm') return;
    this.robotLoading = true;
    loadB601Assets(this.baseUrl)
      .then((assets) => {
        this.robotLoading = false;
        if (this.disposed) return;
        const v = new B601RobotVisual(assets);
        this.robotVisual = v;
        this.rootGroup.add(v.object);
        v.setTool(this.ctx.toolId);
        if (this.lastSnap) v.applySnapshot(this.lastSnap);
        else v.setPositions(B601_READY_POSE);
        this.applyVisibility();
      })
      .catch(() => {
        // Keep the raw MuJoCo collision proxies as the fallback rendering
        this.robotLoading = false;
        this.robotLoadFailed = true;
      });
  }

  private robotVisualActive(): boolean {
    return this.robotVisual !== null && this.sceneRobot === 'b601dm';
  }

  private applyVisibility(): void {
    const armHidden = this.robotVisualActive();
    if (this.robotVisual) this.robotVisual.object.visible = armHidden;
    for (const r of this.raw) {
      r.mesh.visible = !r.sceneHidden && !(armHidden && r.arm);
    }
  }

  // ---------------------------------------------------------------- scene build

  public rebuildScene(metas: GeomMeta[]): void {
    this.clearGeoms();
    // Robot from the geoms when conclusive, else from the context
    if (metas.some((m) => m.bodyName === 'link6' || m.bodyName === 'end_link')) this.sceneRobot = 'b601dm';
    else if (metas.some((m) => /shoulder|so101|gripper/.test(m.bodyName || '') && m.type === 7)) this.sceneRobot = 'so-arm101';
    else this.sceneRobot = this.ctx.robot;

    const hiddenByScene = this.sceneVisuals.rebuild(this.ctx.sceneId, metas);
    for (const meta of metas) {
      if (meta.hidden) continue;
      const geom = this.buildGeometry(meta);
      if (!geom) continue;
      const rgba = meta.rgba ?? [0.6, 0.6, 0.6, 1];
      const color = new THREE.Color();
      color.setRGB(rgba[0], rgba[1], rgba[2], THREE.SRGBColorSpace);
      // policy_cam material: identical to the pre-overhaul renderer (keeps the 64x64 frame stable)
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
      let displayMat: THREE.Material = material;
      if (meta.type === 7) {
        const lum = 0.2126 * color.r + 0.7152 * color.g + 0.0722 * color.b;
        displayMat = new THREE.MeshStandardMaterial({
          color,
          transparent: rgba[3] < 1.0,
          opacity: rgba[3],
          metalness: lum < 0.12 ? 0.55 : 0.08,
          roughness: lum < 0.12 ? 0.32 : 0.42,
        });
      }
      const mesh = new THREE.Mesh(geom, displayMat);
      mesh.name = meta.name;
      mesh.matrixAutoUpdate = false;
      mesh.castShadow = meta.type !== 0 && rgba[3] >= 0.5;
      mesh.receiveShadow = true;
      this.geomGroup.add(mesh);
      this.meshes.set(meta.id, mesh);
      this.raw.push({
        meta,
        mesh,
        pcamMat: material,
        displayMat,
        sceneHidden: hiddenByScene.has(meta.id),
        arm: this.sceneRobot === 'b601dm' && isArmGeom(meta),
      });
      if (meta.type === 2 && /led|indicator/.test(meta.name)) {
        this.indicators.push({ name: meta.name, mat: material });
      }
    }
    this.grid.visible = false;
    // Pre-compile the capture shaders so the first policy frame is answered quickly
    if (this.sceneVisuals.sceneKind === 'pcb') this.renderPolicyFrame();
    this.ensureRobotVisual();
    this.applyVisibility();
    // The snapshot may have arrived before the metas (tool hot-swap): re-apply it when it matches
    const snap = this.lastSnap;
    if (snap && snap.geomPos && snap.geomPos.length === metas.length * 3) this.updateSnapshot(snap);
    else if (snap && this.robotVisual && this.robotVisualActive()) this.robotVisual.applySnapshot(snap);
    else if (this.robotVisual && this.robotVisualActive()) this.robotVisual.setPositions(B601_READY_POSE);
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
    for (const r of this.raw) if (r.displayMat !== r.pcamMat) r.displayMat.dispose();
    for (const r of this.raw) r.mesh.material = r.pcamMat;
    disposeTree(this.geomGroup);
    this.geomGroup.clear();
    this.meshes.clear();
    this.raw = [];
    this.indicators = [];
  }

  // ---------------------------------------------------------------- per-frame state

  public updateSnapshot(snap: SimSnapshot | null): void {
    if (!snap) return;
    this.lastSnap = snap;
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
    if (this.robotVisual && this.robotVisualActive()) this.robotVisual.applySnapshot(snap);
    this.sceneVisuals.update(snap);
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
    const flipped = this.renderPolicyFrame();
    // Notify before returning: the adapter transfers (detaches) the buffer afterwards
    this.policyFrameListener?.(flipped);
    return flipped;
  }

  private renderPolicyFrame(): Uint8Array {
    const r = this.renderer;
    const prevShadows = r.shadowMap.enabled;
    const prevToneMapping = r.toneMapping;
    const prevBackground = this.scene.background;
    const prevFog = this.scene.fog;
    const prevEnv = this.scene.environment;
    const overlays: THREE.Object3D[] = [this.keepoutGroup, this.triad, this.grid, this.sky, this.sceneVisuals.root];
    if (this.ghostLine) overlays.push(this.ghostLine);
    if (this.robotVisual) overlays.push(this.robotVisual.object);
    const prevVisible = overlays.map((o) => o.visible);
    const rawVisible = this.raw.map((g) => g.mesh.visible);

    r.toneMapping = THREE.NoToneMapping;
    // Only the neutral (non-shadow-casting) capture lights are lit, so skipping the shadow pass
    // leaves the pixels unchanged and keeps the synchronous capture fast.
    r.shadowMap.enabled = false;
    this.scene.background = null;
    this.scene.fog = null;
    this.scene.environment = null;
    overlays.forEach((o) => (o.visible = false));
    // Raw MuJoCo geoms with their original flat materials = exactly what MuJoCo's policy_cam sees
    for (const g of this.raw) {
      g.mesh.visible = true;
      g.mesh.material = g.pcamMat;
    }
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
    r.shadowMap.enabled = prevShadows;
    this.scene.background = prevBackground;
    this.scene.fog = prevFog;
    this.scene.environment = prevEnv;
    overlays.forEach((o, i) => (o.visible = prevVisible[i]));
    this.raw.forEach((g, i) => {
      g.mesh.visible = rawVisible[i];
      g.mesh.material = g.displayMat;
    });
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
    return flipped;
  }

  /**
   * Frames worktop + arm + espresso machine. The view offset in resize() moves the optical centre
   * up by 4% so the cell sits clear of the bottom dock; the fit uses 70% of the canvas height.
   */
  public resetView(): void {
    // Cell bounds in MuJoCo coords: x [-0.12, 0.5], y [-0.25, 0.25], z [0, 0.5] (arm at ready pose)
    const centerMj = new THREE.Vector3(0.18, 0.0, 0.17);
    const radius = 0.46;
    const target = new THREE.Vector3(centerMj.x, centerMj.z, -centerMj.y);
    // MuJoCo view direction (0.6, -0.66, 0.62) -> Three world (x, z, -y)
    const dir = new THREE.Vector3(0.6, 0.62, 0.66).normalize();
    const vHalf = THREE.MathUtils.degToRad(this.camera.fov / 2);
    const tanV = Math.tan(vHalf) * 0.7;
    const tanH = Math.tan(vHalf) * this.camera.aspect * 0.9;
    const dist = THREE.MathUtils.clamp(radius / Math.min(tanV, tanH), 0.6, 3.2);
    this.camera.position.copy(target).addScaledVector(dir, dist);
    this.controls.target.copy(target);
    this.controls.update();
  }

  public dispose(): void {
    this.disposed = true;
    cancelAnimationFrame(this.rafId);
    this.resizeObserver.disconnect();
    this.controls.dispose();
    for (const r of this.raw) if (r.displayMat !== r.pcamMat) r.displayMat.dispose();
    this.robotVisual?.dispose();
    this.robotVisual = null;
    this.sceneVisuals.dispose();
    disposeTree(this.scene);
    releaseCachedRobotGpu();
    this.scene.environment = null;
    this.envRT.dispose();
    this.pmrem.dispose();
    this.policyRenderTarget.dispose();
    this.renderer.dispose();
    this.renderer.domElement.remove();
  }
}

function isSoftwareRenderer(r: THREE.WebGLRenderer): boolean {
  try {
    const gl = r.getContext();
    const ext = gl.getExtension('WEBGL_debug_renderer_info');
    const name = String(gl.getParameter(ext ? ext.UNMASKED_RENDERER_WEBGL : gl.RENDERER) || '');
    return /swiftshader|llvmpipe|softpipe|software/i.test(name);
  } catch (_) {
    return false;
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
