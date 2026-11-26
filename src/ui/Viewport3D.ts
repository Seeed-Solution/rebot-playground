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
import type { DualCameraFramePayload, FailureVisualSpec, GeomMeta, RobotId, SimSnapshot, ToolId } from '../adapters/types.ts';
import { computeDynamicClearance, computeEffectiveLinearSpeedMps } from '../engine/levels.ts';
import { pick } from '../i18n/index.ts';
import { B601RobotVisual, B601_READY_POSE, loadB601Assets, loadToolAssets, releaseCachedRobotGpu } from './RobotVisual.ts';
import { SceneVisuals, type ParamPreviewState, type WristCameraPose } from './SceneVisuals.ts';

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

export const MAX_ACTUAL_TRAIL_POINTS = 2048;
export const ACTUAL_TRAIL_MIN_STEP_M = 0.002;

/** Shows pre-run ghost trajectory only while tuning Motion or Safety before running. */
export function shouldShowGhostTrajectory(
  preview: Pick<ParamPreviewState, 'openSlot' | 'running'> | null | undefined
): boolean {
  if (!preview || preview.running) return false;
  return preview.openSlot === 'motion' || preview.openSlot === 'safety';
}

/** Appends a live TCP sample to the actual trail when finite and at least `minStepM` away. */
export function shouldAppendActualTrailPoint(
  last: readonly [number, number, number] | null,
  next: readonly [number, number, number],
  minStepM = ACTUAL_TRAIL_MIN_STEP_M
): boolean {
  const [x, y, z] = next;
  if (!Number.isFinite(x) || !Number.isFinite(y) || !Number.isFinite(z)) return false;
  if (!last) return true;
  const dx = x - last[0];
  const dy = y - last[1];
  const dz = z - last[2];
  return dx * dx + dy * dy + dz * dz >= minStepM * minStepM;
}

const PCAM_SIZE = 64;
const SLOW_FRAME_MS = 40;
/** Failure focus: camera distance (m), tween duration (ms), preferred Three-world view direction. */
const FOCUS_DIST = 0.44;
const FOCUS_TWEEN_MS = 650;
const FOCUS_DIR = new THREE.Vector3(0.58, 0.52, 0.63).normalize();
const FOCUS_MIN_CAM_Y = 0.14;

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
  'finray_jaw_left',
  'finray_jaw_right',
  'driver_spindle',
  'suction_valve_body',
]);
const ARM_GEOM_RE = /^(base_link|link\d|end_link|finger_(left|right)|palm|motor_housing|left_\w+|right_\w+|cup_(palm|motor_housing|carriage_\w+|pad_\w+|nose_(left|right)|chord_\w+)|finray_\w+|suction_\w+|driver_\w+|wrist\w*)$/;

function isArmGeom(m: GeomMeta): boolean {
  return ARM_BODIES.has(m.bodyName || '') || ARM_GEOM_RE.test(m.name || '');
}

function isDualArmGeom(m: GeomMeta): boolean {
  const body = m.bodyName || '';
  const name = m.name || '';
  return (
    body.startsWith('L_') ||
    body.startsWith('R_') ||
    name.startsWith('L_') ||
    name.startsWith('R_')
  );
}

const DUAL_ARM_READY_POSE = [
  -0.434031, -1.868495, -2.272927, 1.972468, -0.000801, -0.435204, -2.6,
  0.389782, -1.893919, -2.308503, 1.981748, 0.000265, 0.387505, -2.6,
];
const DUAL_ARM_BASE_Y_M = 0.250;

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
  private idealRefLine: THREE.Line | null = null;
  private ghostDot: THREE.Mesh | null = null;
  private ghostPoints: THREE.Vector3[] = [];
  private ghostCumDist: number[] = [];
  private ghostPathLen = 0;
  private ghostPulseT = 0;
  private readonly actualTrailPositions = new Float32Array(MAX_ACTUAL_TRAIL_POINTS * 3);
  private readonly actualTrailAttr = new THREE.BufferAttribute(this.actualTrailPositions, 3);
  private readonly actualTrailLine: THREE.Line;
  private actualTrailCount = 0;
  private actualTrailLast: [number, number, number] | null = null;
  private paramPreview: ParamPreviewState | null = null;
  private lastKeepoutBoxes: KeepoutBox[] = [];

  private readonly mainLights: Array<{ light: THREE.Light; intensity: number }> = [];
  private readonly sunLight: THREE.DirectionalLight;
  private readonly pcamAmbient = new THREE.AmbientLight(0xffffff, 0);
  private readonly pcamSun = new THREE.DirectionalLight(0xffffff, 0);
  private readonly pcamHeadlight = new THREE.DirectionalLight(0xffffff, 0);

  private readonly pmrem: THREE.PMREMGenerator;
  private readonly envRT: THREE.WebGLRenderTarget;
  private readonly sky: THREE.Mesh;
  private readonly sceneVisuals = new SceneVisuals();

  private readonly policyCamera: THREE.PerspectiveCamera;
  private readonly policyRenderTarget: THREE.WebGLRenderTarget;
  private readonly rawPixels = new Uint8Array(PCAM_SIZE * PCAM_SIZE * 4);
  private readonly wristCamera = new THREE.PerspectiveCamera(24.6505, 1.0, 0.02, 2.0);
  private wristRenderTarget: THREE.WebGLRenderTarget | null = null;
  private wristPixels: Uint8Array | null = null;
  private policyFrameListener: ((frame: Uint8Array) => void) | null = null;
  private dualPolicyFrameListener: ((left: Uint8Array, right: Uint8Array, size: number) => void) | null = null;

  private meshes = new Map<number, THREE.Mesh>();
  private raw: RawGeom[] = [];
  private indicators: Array<{ name: string; mat: THREE.MeshStandardMaterial | THREE.MeshLambertMaterial | THREE.MeshPhongMaterial }> = [];

  private baseUrl = '';
  private ctx: ViewportContext = { robot: 'b601dm', sceneId: '', toolId: 'default' };
  private sceneRobot: RobotId | 'unknown' = 'b601dm';
  private isDualArm = false;
  private robotVisual: B601RobotVisual | null = null;
  private dualRobotVisuals: [B601RobotVisual, B601RobotVisual] | null = null;
  private b601Assets: Awaited<ReturnType<typeof loadB601Assets>> | null = null;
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

  /** Failure focus: floating callout + camera tween (cancelled the moment the user grabs the controls). */
  private readonly callout: HTMLDivElement;
  private failureSpec: FailureVisualSpec | null = null;
  private readonly focusAnchor = new THREE.Vector3();
  private focusTween: {
    t0: number;
    fromTarget: THREE.Vector3;
    toTarget: THREE.Vector3;
    fromPos: THREE.Vector3;
    toPos: THREE.Vector3;
  } | null = null;
  private readonly projTmp = new THREE.Vector3();
  private hudLeftRight = 0;
  private hudTopBottom = 0;
  private dockTop = 0;
  private pipRect: { left: number; top: number; bottom: number } | null = null;
  private hudLeftCheckedAt = -1;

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
    // any user orbit / zoom / pan (mouse, wheel, touch) cancels an active focus tween immediately
    this.controls.addEventListener('start', () => {
      this.focusTween = null;
    });

    if (getComputedStyle(container).position === 'static') container.style.position = 'relative';
    this.callout = document.createElement('div');
    this.callout.className = 'failure-callout';
    this.callout.dataset.testid = 'failure-callout';
    this.callout.setAttribute('role', 'status');
    this.callout.hidden = true;
    container.appendChild(this.callout);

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
    this.scene.add(this.pcamAmbient, this.pcamSun, this.pcamSun.target, this.pcamHeadlight, this.pcamHeadlight.target);

    this.grid = new THREE.GridHelper(2, 40, 0x334155, 0x1e293b);
    (this.grid.material as THREE.Material).transparent = true;
    (this.grid.material as THREE.Material).opacity = 0.6;
    this.grid.position.y = -0.0005;
    this.grid.visible = false;
    this.scene.add(this.grid);

    this.rootGroup.rotation.x = -Math.PI / 2;
    this.scene.add(this.rootGroup);
    this.rootGroup.add(this.geomGroup, this.keepoutGroup, this.sceneVisuals.root);
    this.sceneVisuals.setWristCameraPoseGetter(() => this.getWristCameraPose());

    this.triad = new THREE.AxesHelper(0.05);
    (this.triad.material as THREE.Material).depthTest = false;
    this.triad.renderOrder = 10;
    this.triad.visible = false;
    this.rootGroup.add(this.triad);

    const trailGeom = new THREE.BufferGeometry();
    this.actualTrailAttr.setUsage(THREE.DynamicDrawUsage);
    trailGeom.setAttribute('position', this.actualTrailAttr);
    trailGeom.setDrawRange(0, 0);
    this.actualTrailLine = new THREE.Line(
      trailGeom,
      new THREE.LineBasicMaterial({
        color: 0x22d3ee,
        transparent: true,
        opacity: 0.9,
        depthWrite: false,
        toneMapped: false,
      })
    );
    this.actualTrailLine.renderOrder = 5;
    this.actualTrailLine.frustumCulled = false;
    this.actualTrailLine.visible = false;
    this.rootGroup.add(this.actualTrailLine);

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
    if (this.isDualArm) {
      if (this.dualRobotVisuals) {
        this.dualRobotVisuals[0].animate(dt);
        this.dualRobotVisuals[1].animate(dt);
      }
    } else {
      this.robotVisual?.animate(dt);
    }
    this.sceneVisuals.animate(dt);
    this.stepGhostPulse(dt);
    this.stepFocusTween(now);
    this.controls.update();
    this.renderer.render(this.scene, this.camera);
    this.positionCallout(now);
  };

  // ---------------------------------------------------------------- failure focus

  /** Focuses the camera + floating callout on a failure (null clears the callout, tween and 3D failure FX). */
  public showFailureFocus(spec: FailureVisualSpec | null): void {
    this.focusTween = null;
    this.failureSpec = spec;
    if (!spec) {
      this.callout.hidden = true;
      this.callout.replaceChildren();
      this.sceneVisuals.clearFailureFx();
      return;
    }
    const [x, y, z] = spec.focusMj;
    const focus = new THREE.Vector3(x, z, -y);
    this.focusAnchor.set(focus.x, focus.y + 0.065, focus.z);
    // front-3/4 view: blend the current view direction toward the preferred one
    const cur = this.camera.position.clone().sub(this.controls.target);
    const dir = cur.lengthSq() > 1e-8 ? cur.normalize().lerp(FOCUS_DIR, 0.65) : FOCUS_DIR.clone();
    if (dir.lengthSq() < 1e-8) dir.copy(FOCUS_DIR);
    dir.normalize();
    const camPos = focus.clone().addScaledVector(dir, FOCUS_DIST);
    if (camPos.y < FOCUS_MIN_CAM_Y) camPos.y = FOCUS_MIN_CAM_Y;
    this.focusTween = {
      t0: performance.now(),
      fromTarget: this.controls.target.clone(),
      toTarget: focus,
      fromPos: this.camera.position.clone(),
      toPos: camPos,
    };
    this.sceneVisuals.triggerStaticFailureFx(spec);
    this.renderCallout();
    this.callout.hidden = false;
    this.hudLeftCheckedAt = -1;
  }

  /** Re-renders the callout text in the current UI language. */
  public refreshFailureCalloutLang(): void {
    if (this.failureSpec) {
      this.renderCallout();
      this.hudLeftCheckedAt = -1;
    }
  }

  private renderCallout(): void {
    const spec = this.failureSpec;
    if (!spec) return;
    const badge = document.createElement('div');
    badge.className = 'fc-badge';
    const dot = document.createElement('span');
    dot.className = 'fc-dot';
    const label = document.createElement('span');
    label.textContent = pick(spec.badgeZh, spec.badgeEn);
    badge.append(dot, label);
    const detail = document.createElement('p');
    detail.className = 'fc-detail';
    detail.textContent = pick(spec.detailZh, spec.detailEn);
    this.callout.replaceChildren(badge, detail);
  }

  private stepFocusTween(now: number): void {
    const tw = this.focusTween;
    if (!tw) return;
    const k = Math.min(1, Math.max(0, (now - tw.t0) / FOCUS_TWEEN_MS));
    const e = 1 - Math.pow(1 - k, 3);
    this.controls.target.lerpVectors(tw.fromTarget, tw.toTarget, e);
    this.camera.position.lerpVectors(tw.fromPos, tw.toPos, e);
    if (k >= 1) this.focusTween = null;
  }

  /** HUD obstacles in container pixels: left column right edge (desktop), top stack bottom, dock top, and visible PiP rect. */
  private measureHudBounds(desktop: boolean): void {
    const c = this.container.getBoundingClientRect();
    const hud = document.querySelector<HTMLElement>('.hud-left');
    const r = hud?.getBoundingClientRect();
    this.hudLeftRight = r && r.width > 0 && r.height > 0 ? r.right - c.left : 0;
    this.hudTopBottom = 0;
    this.dockTop = 0;
    const tops: Element[] = [...document.querySelectorAll('.hud-top')];
    if (!desktop) {
      tops.push(...document.querySelectorAll('.hud-layer > :first-child'));
      if (hud) tops.push(...hud.children);
    }
    for (const el of tops) {
      const b = el.getBoundingClientRect();
      if (b.width > 0 && b.height > 0) this.hudTopBottom = Math.max(this.hudTopBottom, b.bottom - c.top);
    }
    const dock = document.querySelector<HTMLElement>('.bottom-cluster')?.getBoundingClientRect();
    if (dock && dock.height > 0) this.dockTop = dock.top - c.top;
    const pb = document.querySelector<HTMLElement>('.pip:not([hidden])')?.getBoundingClientRect();
    this.pipRect =
      pb && pb.width > 0 && pb.height > 0
        ? { left: pb.left - c.left, top: pb.top - c.top, bottom: pb.bottom - c.top }
        : null;
  }

  /** Projects the focus anchor to pixels and clamps the callout inside the free viewport band. */
  private positionCallout(now: number): void {
    if (!this.failureSpec || this.callout.hidden) return;
    const w = this.container.clientWidth;
    const h = this.container.clientHeight;
    const p = this.projTmp.copy(this.focusAnchor).project(this.camera);
    if (p.z > 1 || p.z < -1) {
      this.callout.style.visibility = 'hidden';
      return;
    }
    const desktop = window.innerWidth >= 768;
    if (this.hudLeftCheckedAt < 0 || now - this.hudLeftCheckedAt > 300) {
      this.hudLeftCheckedAt = now;
      this.measureHudBounds(desktop);
    }
    const cw = this.callout.offsetWidth;
    const ch = this.callout.offsetHeight;
    const minLeft = desktop ? Math.max(295, this.hudLeftRight + 12) : 12;
    let maxRight = desktop ? w - 16 : w - 12;
    // free band between the top HUD (e.g. 2-row Sandbox template pills / mobile stack) and the dock
    const minTop = Math.max(desktop ? 84 : 96, this.hudTopBottom + 10);
    const maxBottom = Math.min(desktop ? h - 96 : h - 150, this.dockTop > 0 ? this.dockTop - 10 : h);
    // callout sits 10 px above the anchor (tail gap, see .failure-callout transform)
    const loY = minTop + ch + 10;
    if (maxBottom < loY) {
      // no free band (e.g. phone with the diagnosis card open): the banner already carries the text
      this.callout.style.visibility = 'hidden';
      return;
    }
    this.callout.style.visibility = '';
    let x = ((p.x + 1) / 2) * w;
    let y = ((1 - p.y) / 2) * h;
    y = Math.min(maxBottom, Math.max(loY, y));
    if (desktop && this.pipRect && y >= this.pipRect.top - 8 && y - ch - 10 <= this.pipRect.bottom + 8) {
      maxRight = Math.min(maxRight, this.pipRect.left - 12);
    }
    const loX = minLeft + cw / 2;
    const hiX = maxRight - cw / 2;
    x = hiX >= loX ? Math.min(hiX, Math.max(loX, x)) : (minLeft + maxRight) / 2;
    this.callout.style.left = `${Math.round(x)}px`;
    this.callout.style.top = `${Math.round(y)}px`;
  }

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
    // tools.bin feeds the SO-101 wrist camera too; loadB601Assets() reuses the same cached promise
    loadToolAssets(baseUrl)
      .then((tools) => {
        if (!this.disposed && baseUrl === this.baseUrl) this.sceneVisuals.setToolAssets(tools);
      })
      .catch(() => undefined);
    this.ensureRobotVisual();
  }

  /** Robot / scene / tool context; called before every rebuildScene() and on tool change. */
  public setContext(ctx: ViewportContext): void {
    this.ctx = { ...ctx };
    this.sceneRobot = ctx.robot;
    this.robotVisual?.setTool(ctx.toolId);
    if (this.dualRobotVisuals) {
      this.dualRobotVisuals[0].setTool(ctx.toolId);
      this.dualRobotVisuals[1].setTool(ctx.toolId);
    }
    this.ensureRobotVisual();
    this.applyVisibility();
  }

  private applyDualArmPositions(positions: number[]): void {
    if (!this.dualRobotVisuals || positions.length < 14) return;
    // Dual-arm MuJoCo joint6 has zero motor offset, whereas B601RobotVisual.setPositions subtracts pi/2.
    this.dualRobotVisuals[0].setPositions([
      positions[0],
      positions[1],
      positions[2],
      positions[3],
      positions[4],
      positions[5] + Math.PI / 2,
      positions[6],
    ]);
    this.dualRobotVisuals[1].setPositions([
      positions[7],
      positions[8],
      positions[9],
      positions[10],
      positions[11],
      positions[12] + Math.PI / 2,
      positions[13],
    ]);
  }

  private createVisualsFromAssets(assets: Awaited<ReturnType<typeof loadB601Assets>>): void {
    if (this.isDualArm) {
      if (!this.dualRobotVisuals) {
        const left = new B601RobotVisual(assets);
        const right = new B601RobotVisual(assets);
        // rootGroup is rotated -pi/2 around X, so local (x, y, z) maps to MuJoCo (x, y, z) -> world (x, z, -y).
        left.object.position.set(0, DUAL_ARM_BASE_Y_M, 0);
        right.object.position.set(0, -DUAL_ARM_BASE_Y_M, 0);
        this.rootGroup.add(left.object, right.object);
        this.dualRobotVisuals = [left, right];
        left.setTool(this.ctx.toolId);
        right.setTool(this.ctx.toolId);
        if (this.lastSnap && this.lastSnap.positions && this.lastSnap.positions.length >= 14) {
          this.applyDualArmPositions(this.lastSnap.positions);
        } else {
          this.applyDualArmPositions(DUAL_ARM_READY_POSE);
        }
      }
      return;
    }

    if (!this.robotVisual) {
      const v = new B601RobotVisual(assets);
      this.robotVisual = v;
      this.rootGroup.add(v.object);
      v.setTool(this.ctx.toolId);
      if (this.lastSnap) v.applySnapshot(this.lastSnap);
      else v.setPositions(B601_READY_POSE);
    }
  }

  private ensureRobotVisual(): void {
    if (!this.baseUrl || this.robotLoadFailed) return;
    if (!this.isDualArm && this.sceneRobot !== 'b601dm') return;
    if (this.isDualArm ? this.dualRobotVisuals !== null : this.robotVisual !== null) return;
    if (this.b601Assets) {
      this.createVisualsFromAssets(this.b601Assets);
      this.applyVisibility();
      this.sceneVisuals.refreshParamFx();
      return;
    }
    if (this.robotLoading) return;
    this.robotLoading = true;
    loadB601Assets(this.baseUrl)
      .then((assets) => {
        this.robotLoading = false;
        if (this.disposed) return;
        this.b601Assets = assets;
        this.createVisualsFromAssets(assets);
        this.applyVisibility();
        this.sceneVisuals.refreshParamFx();
      })
      .catch(() => {
        // Keep the raw MuJoCo collision proxies as the fallback rendering
        this.robotLoading = false;
        this.robotLoadFailed = true;
      });
  }

  private robotVisualActive(): boolean {
    return !this.isDualArm && this.robotVisual !== null && this.sceneRobot === 'b601dm';
  }

  private applyVisibility(): void {
    if (this.isDualArm) {
      const dualVisible = this.dualRobotVisuals !== null;
      if (this.robotVisual) this.robotVisual.object.visible = false;
      if (this.dualRobotVisuals) {
        this.dualRobotVisuals[0].object.visible = dualVisible;
        this.dualRobotVisuals[1].object.visible = dualVisible;
      }
      for (const r of this.raw) {
        r.mesh.visible = !r.sceneHidden && !(dualVisible && r.arm);
      }
      return;
    }

    const singleVisible = this.robotVisualActive();
    if (this.robotVisual) this.robotVisual.object.visible = singleVisible;
    if (this.dualRobotVisuals) {
      this.dualRobotVisuals[0].object.visible = false;
      this.dualRobotVisuals[1].object.visible = false;
    }
    for (const r of this.raw) {
      r.mesh.visible = !r.sceneHidden && !(singleVisible && r.arm);
    }
  }

  // ---------------------------------------------------------------- scene build

  public rebuildScene(metas: GeomMeta[]): void {
    this.clearGeoms();
    this.clearActualTrail();
    this.isDualArm =
      metas.some((m) => m.bodyName === 'L_end_link') &&
      metas.some((m) => m.bodyName === 'R_end_link');
    // Robot from the geoms when conclusive, else from the context
    if (this.isDualArm) {
      this.sceneRobot = 'b601dm';
    } else if (metas.some((m) => m.bodyName === 'link6' || m.bodyName === 'end_link')) {
      this.sceneRobot = 'b601dm';
    } else if (metas.some((m) => /shoulder|so101|gripper/.test(m.bodyName || '') && m.type === 7)) {
      this.sceneRobot = 'so-arm101';
    } else {
      this.sceneRobot = this.ctx.robot;
    }

    const hiddenByScene = this.sceneVisuals.rebuild(this.ctx.sceneId, metas);
    for (const meta of metas) {
      if (meta.hidden) continue;
      const geom = this.buildGeometry(meta);
      if (!geom) continue;
      const rgba = meta.rgba ?? [0.6, 0.6, 0.6, 1];
      const color = new THREE.Color();
      color.setRGB(rgba[0], rgba[1], rgba[2], THREE.SRGBColorSpace);
      const useMujocoPhong = this.isDualArm || this.ctx.sceneId.includes('assembly');
      // policy_cam material: for MuJoCo-trained wrist ACT policies (L8/L9), match MuJoCo's classic
      // OpenGL Blinn-Phong pipeline (linear sRGB albedo, NoColorSpace RT, headlight + overhead sun).
      const pcamColor = useMujocoPhong
        ? new THREE.Color(
            this.isDualArm && meta.type === 0 && meta.name === 'table' ? 0.85 : rgba[0],
            this.isDualArm && meta.type === 0 && meta.name === 'table' ? 0.87 : rgba[1],
            this.isDualArm && meta.type === 0 && meta.name === 'table' ? 0.90 : rgba[2]
          )
        : color;
      const material = useMujocoPhong
        ? new THREE.MeshPhongMaterial({
            color: pcamColor,
            specular: this.isDualArm ? new THREE.Color(0.03, 0.03, 0.03) : new THREE.Color(0.0, 0.0, 0.0),
            shininess: this.isDualArm ? 30 : 0,
            transparent: rgba[3] < 1.0,
            opacity: rgba[3],
          })
        : new THREE.MeshStandardMaterial({
            color: pcamColor,
            transparent: rgba[3] < 1.0,
            opacity: rgba[3],
            roughness: 0.45,
            metalness: 0.25,
          });
      if (meta.type === 0 && material instanceof THREE.MeshStandardMaterial) {
        material.metalness = 0;
        material.roughness = 0.9;
      }
      let displayMat: THREE.Material = useMujocoPhong
        ? new THREE.MeshStandardMaterial({
            color,
            transparent: rgba[3] < 1.0,
            opacity: rgba[3],
            roughness: meta.type === 0 ? 0.9 : 0.45,
            metalness: meta.type === 0 ? 0 : 0.25,
          })
        : material;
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
        arm: this.isDualArm ? isDualArmGeom(meta) : this.sceneRobot === 'b601dm' && isArmGeom(meta),
      });
      if (meta.type === 2 && /led|indicator/.test(meta.name)) {
        this.indicators.push({ name: meta.name, mat: material });
        if (displayMat !== material && (displayMat instanceof THREE.MeshStandardMaterial || displayMat instanceof THREE.MeshLambertMaterial)) {
          this.indicators.push({ name: meta.name, mat: displayMat });
        }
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
    else if (this.isDualArm && this.dualRobotVisuals) {
      if (snap && snap.positions && snap.positions.length >= 14) this.applyDualArmPositions(snap.positions);
      else this.applyDualArmPositions(DUAL_ARM_READY_POSE);
    } else if (snap && this.robotVisual && this.robotVisualActive()) this.robotVisual.applySnapshot(snap);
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
      if (this.paramPreview?.running) {
        this.appendActualTrailPoint(snap.tcp);
      }
    }
    if (this.isDualArm && this.dualRobotVisuals && snap.positions && snap.positions.length >= 14) {
      this.applyDualArmPositions(snap.positions);
    } else if (this.robotVisual && this.robotVisualActive()) {
      this.robotVisual.applySnapshot(snap);
    }
    this.sceneVisuals.update(snap);
    const io = snap.io || {};
    this.updateIndicators(io);
    this.updateClipLeds(io);
  }

  private updateClipLeds(io: Record<string, boolean | number>): void {
    for (const { meta, pcamMat, displayMat } of this.raw) {
      if (meta.name !== 'clip1_led' && meta.name !== 'clip2_led') continue;
      const v = io[meta.name];
      const lit = v === true || v === 1;
      const hex = lit ? 0x26e659 : 0xd93333;
      const mats = displayMat === pcamMat ? [pcamMat] : [pcamMat, displayMat];
      for (const mat of mats) {
        if (mat instanceof THREE.MeshStandardMaterial) {
          mat.color.setHex(hex);
          mat.emissive.setHex(hex);
          mat.emissiveIntensity = lit ? 1.6 : 0.4;
        } else if (mat instanceof THREE.MeshPhongMaterial || mat instanceof THREE.MeshLambertMaterial) {
          mat.color.setRGB(lit ? 0.15 : 0.85, lit ? 0.90 : 0.20, lit ? 0.35 : 0.20);
        }
      }
    }
  }

  private updateIndicators(io: Record<string, boolean | number>): void {
    for (const { name, mat } of this.indicators) {
      if (name === 'clip1_led' || name === 'clip2_led') continue;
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

  private getWristCameraPose(): WristCameraPose | null {
    if (!this.robotVisual || !this.robotVisualActive()) return null;
    const endLink = this.robotVisual.getLink('end_link');
    const cam = endLink?.getObjectByName('recamera_2002w');
    if (!cam) return null;
    const chain: THREE.Object3D[] = [];
    let cur: THREE.Object3D | null = cam;
    while (cur && cur !== this.robotVisual.object) {
      chain.push(cur);
      cur = cur.parent;
    }
    if (cur !== this.robotVisual.object) return null;
    const mat = new THREE.Matrix4();
    for (let i = chain.length - 1; i >= 0; i--) {
      chain[i].updateMatrix();
      mat.multiply(chain[i].matrix);
    }
    const pos = new THREE.Vector3(0.0245, 0, 0).applyMatrix4(mat);
    const quat = new THREE.Quaternion().setFromRotationMatrix(mat);
    const dir = new THREE.Vector3(1, 0, 0).applyQuaternion(quat).normalize();
    const up = new THREE.Vector3(0, 0, 1).applyQuaternion(quat).normalize();
    return {
      pos: [pos.x, pos.y, pos.z],
      dir: [dir.x, dir.y, dir.z],
      up: [up.x, up.y, up.z],
    };
  }

  public setParamPreview(state: ParamPreviewState | null): void {
    const normalized: ParamPreviewState | null = state
      ? {
          ...state,
          visionPreset: state.visionPreset ?? state.config.visionPreset,
          visionPipeline: state.visionPipeline ?? state.config.visionPipeline,
          sandboxWorkflow: state.sandboxWorkflow ?? state.config.sandboxWorkflow,
        }
      : null;
    this.paramPreview = normalized;
    this.sceneVisuals.setParamPreview(normalized);
    this.refreshGhostStyleAndPulse();
  }

  private getGhostColorHex(): number {
    const cfg = this.paramPreview?.config;
    const sceneId = this.paramPreview?.sceneId ?? '';
    const explicitDividerMm = cfg?.sandboxScene?.dividerHeightMm;
    const customDividerBox = (cfg?.customKeepoutBoxes ?? []).find((b) => b.name === 'divider_wall');
    const dividerKeepout =
      customDividerBox ?? this.lastKeepoutBoxes.find((b) => b.name === 'divider_wall');
    const hasExplicitDivider = explicitDividerMm !== undefined;
    let wallTopM = hasExplicitDivider ? explicitDividerMm / 1000 : undefined;
    if (customDividerBox) {
      const cMax = customDividerBox.max_m ?? customDividerBox.max;
      wallTopM = cMax[2];
    } else if (dividerKeepout && !hasExplicitDivider) {
      wallTopM = Math.max(0, dividerKeepout.max[2] - 0.005);
    }
    const isBypass =
      cfg?.pathMode === 'bypass' ||
      Boolean(cfg?.sandboxBlocks?.some((b) => b.kind === 'via' && b.clearance === 'bypass'));
    const hasDivider = customDividerBox
      ? true
      : hasExplicitDivider
        ? explicitDividerMm > 0
        : this.sceneVisuals.hasDividerWall() ||
          Boolean(sceneId && /level3|level4|level5|template_pcb|pcb_/.test(sceneId)) ||
          this.lastKeepoutBoxes.some((b) => b.name.includes('divider'));
    const dyn = computeDynamicClearance(
      cfg?.viaPointZ ?? 0.11,
      cfg?.speedScale ?? 0.3,
      cfg?.linearSpeedMps ?? 0.05,
      wallTopM
    );
    if (hasDivider && !isBypass && !dyn.dynamicSafe) return 0xef4444;
    if (sceneId.includes('level3') && !cfg?.keepoutActive) return 0xef4444;
    if (cfg?.sandboxScene?.aoiColumnEnabled && !isBypass) return 0xef4444;
    if ((cfg?.speedScale ?? 0.3) > 0.5 || (!isBypass && dyn.cornerSagMm >= 4)) return 0xf59e0b;
    if (explicitDividerMm === 0 || isBypass) return 0xa6e3a1;
    return 0x22d3ee;
  }

  /** Clears the executed TCP trail recorded during a simulation run. */
  public clearActualTrail(): void {
    this.actualTrailCount = 0;
    this.actualTrailLast = null;
    this.actualTrailLine.geometry.setDrawRange(0, 0);
    this.syncTrajectoryVisibility();
  }

  private appendActualTrailPoint(tcp: readonly [number, number, number]): void {
    if (!shouldAppendActualTrailPoint(this.actualTrailLast, tcp)) return;
    if (this.actualTrailCount >= MAX_ACTUAL_TRAIL_POINTS) {
      let write = 0;
      for (let read = 0; read < this.actualTrailCount; read += 2) {
        this.actualTrailPositions[write * 3] = this.actualTrailPositions[read * 3];
        this.actualTrailPositions[write * 3 + 1] = this.actualTrailPositions[read * 3 + 1];
        this.actualTrailPositions[write * 3 + 2] = this.actualTrailPositions[read * 3 + 2];
        write++;
      }
      this.actualTrailCount = write;
    }
    const base = this.actualTrailCount * 3;
    this.actualTrailPositions[base] = tcp[0];
    this.actualTrailPositions[base + 1] = tcp[1];
    this.actualTrailPositions[base + 2] = tcp[2];
    this.actualTrailCount++;
    this.actualTrailLast = [tcp[0], tcp[1], tcp[2]];
    this.actualTrailAttr.needsUpdate = true;
    this.actualTrailLine.geometry.setDrawRange(0, this.actualTrailCount);
    this.syncTrajectoryVisibility();
  }

  private syncTrajectoryVisibility(): void {
    const showGhost = shouldShowGhostTrajectory(this.paramPreview);
    if (this.ghostLine) this.ghostLine.visible = showGhost;
    if (this.idealRefLine) this.idealRefLine.visible = showGhost;
    if (this.ghostDot) this.ghostDot.visible = showGhost && this.ghostPoints.length >= 2;
    this.actualTrailLine.visible = !showGhost && this.actualTrailCount >= 2;
  }

  private refreshGhostStyleAndPulse(): void {
    const colorHex = this.getGhostColorHex();
    if (this.ghostLine) {
      const mat = this.ghostLine.material as THREE.LineBasicMaterial | THREE.LineDashedMaterial;
      mat.color.setHex(colorHex);
    }
    if (this.ghostDot) {
      const mat = this.ghostDot.material as THREE.MeshBasicMaterial;
      mat.color.setHex(colorHex);
    }
    this.syncTrajectoryVisibility();
  }

  private stepGhostPulse(dt: number): void {
    if (!this.ghostDot || this.ghostPoints.length < 2 || !shouldShowGhostTrajectory(this.paramPreview)) {
      if (this.ghostDot) this.ghostDot.visible = false;
      return;
    }
    this.ghostDot.visible = true;
    if (this.ghostPathLen <= 1e-6) {
      this.ghostDot.position.copy(this.ghostPoints[0]);
      return;
    }
    const speedScale = this.paramPreview?.config.speedScale ?? 0.3;
    const linearSpeedMps = this.paramPreview?.config.linearSpeedMps ?? 0.05;
    const effMps = computeEffectiveLinearSpeedMps(linearSpeedMps, speedScale);
    const pathLen = Math.max(0.12, this.ghostPathLen);
    const speedMps = Math.max(0.04, effMps * 6);
    this.ghostPulseT = (this.ghostPulseT + (dt * speedMps) / pathLen) % 1;

    const targetDist = this.ghostPulseT * this.ghostPathLen;
    let idx = 0;
    while (idx < this.ghostCumDist.length - 2 && this.ghostCumDist[idx + 1] < targetDist) {
      idx++;
    }
    const d0 = this.ghostCumDist[idx];
    const d1 = this.ghostCumDist[idx + 1];
    const segLen = d1 - d0;
    const alpha = segLen > 1e-6 ? Math.min(1, Math.max(0, (targetDist - d0) / segLen)) : 0;
    this.ghostDot.position.lerpVectors(this.ghostPoints[idx], this.ghostPoints[idx + 1], alpha);
  }

  public updateGhostTrajectory(
    idealPoints: Array<[number, number, number]>,
    dynamicPoints?: Array<[number, number, number]>
  ): void {
    if (this.ghostLine) {
      this.rootGroup.remove(this.ghostLine);
      disposeTree(this.ghostLine);
      this.ghostLine = null;
    }
    if (this.idealRefLine) {
      this.rootGroup.remove(this.idealRefLine);
      disposeTree(this.idealRefLine);
      this.idealRefLine = null;
    }
    if (this.ghostDot) {
      this.rootGroup.remove(this.ghostDot);
      disposeTree(this.ghostDot);
      this.ghostDot = null;
    }
    this.ghostPoints = [];
    this.ghostCumDist = [];
    this.ghostPathLen = 0;
    this.ghostPulseT = 0;

    let hasDualDiff = false;
    if (dynamicPoints && dynamicPoints.length >= 2 && idealPoints && idealPoints.length >= 2) {
      let maxDz = 0;
      if (dynamicPoints.length === idealPoints.length) {
        for (let i = 0; i < idealPoints.length; i++) {
          const dz = Math.abs(idealPoints[i][2] - dynamicPoints[i][2]);
          if (dz > maxDz) maxDz = dz;
        }
      } else {
        const len = Math.min(idealPoints.length, dynamicPoints.length);
        for (let i = 0; i < len; i++) {
          const ia = Math.round((i / Math.max(1, len - 1)) * (idealPoints.length - 1));
          const ib = Math.round((i / Math.max(1, len - 1)) * (dynamicPoints.length - 1));
          const dz = Math.abs(idealPoints[ia][2] - dynamicPoints[ib][2]);
          if (dz > maxDz) maxDz = dz;
        }
      }
      hasDualDiff = maxDz > 0.002;
    }

    const activePoints =
      dynamicPoints && dynamicPoints.length >= 2 ? dynamicPoints : idealPoints;
    if (!activePoints || activePoints.length < 2) return;

    this.ghostPoints = activePoints.map((p) => new THREE.Vector3(p[0], p[1], p[2]));
    this.ghostCumDist = [0];
    let total = 0;
    for (let i = 1; i < this.ghostPoints.length; i++) {
      total += this.ghostPoints[i - 1].distanceTo(this.ghostPoints[i]);
      this.ghostCumDist.push(total);
    }
    this.ghostPathLen = total;

    if (hasDualDiff && idealPoints && idealPoints.length >= 2) {
      const refVecs = idealPoints.map((p) => new THREE.Vector3(p[0], p[1], p[2]));
      const refGeom = new THREE.BufferGeometry().setFromPoints(refVecs);
      const refMat = new THREE.LineDashedMaterial({
        color: 0xe0f2fe,
        dashSize: 0.011,
        gapSize: 0.007,
        transparent: true,
        opacity: 0.72,
        depthWrite: false,
      });
      const refLine = new THREE.Line(refGeom, refMat);
      refLine.computeLineDistances();
      refLine.renderOrder = 4;
      this.idealRefLine = refLine;
      this.rootGroup.add(refLine);
    }

    const colorHex = this.getGhostColorHex();
    const geom = new THREE.BufferGeometry().setFromPoints(this.ghostPoints);
    if (hasDualDiff) {
      const mat = new THREE.LineBasicMaterial({
        color: colorHex,
        transparent: true,
        opacity: 0.92,
        depthWrite: false,
      });
      const line = new THREE.Line(geom, mat);
      line.renderOrder = 5;
      this.ghostLine = line;
      this.rootGroup.add(line);
    } else {
      const mat = new THREE.LineDashedMaterial({
        color: colorHex,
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

    const dot = new THREE.Mesh(
      new THREE.SphereGeometry(0.0055, 12, 12),
      new THREE.MeshBasicMaterial({
        color: colorHex,
        transparent: true,
        opacity: 0.95,
        depthWrite: false,
        toneMapped: false,
      })
    );
    dot.position.copy(this.ghostPoints[0]);
    dot.renderOrder = 6;
    this.ghostDot = dot;
    this.rootGroup.add(dot);
    this.syncTrajectoryVisibility();
  }

  public setKeepoutBoxes(boxes: KeepoutBox[], active: boolean, showInactiveGhost = false): void {
    this.lastKeepoutBoxes = boxes;
    disposeTree(this.keepoutGroup);
    this.keepoutGroup.clear();
    if (active || showInactiveGhost) {
      for (const b of boxes) {
        const min = new THREE.Vector3(...b.min);
        const max = new THREE.Vector3(...b.max);
        const box = new THREE.Box3(min, max);
        if (active) {
          const helper = new THREE.Box3Helper(box, new THREE.Color(0xef4444));
          this.keepoutGroup.add(helper);
          const size = new THREE.Vector3().subVectors(max, min);
          const center = new THREE.Vector3().addVectors(min, max).multiplyScalar(0.5);
          const fill = new THREE.Mesh(
            new THREE.BoxGeometry(size.x, size.y, size.z),
            new THREE.MeshBasicMaterial({ color: 0xef4444, transparent: true, opacity: 0.1, depthWrite: false })
          );
          fill.position.copy(center);
          this.keepoutGroup.add(fill);
        } else if (showInactiveGhost) {
          const helper = new THREE.Box3Helper(box, new THREE.Color(0xf59e0b));
          const mat = helper.material as THREE.LineBasicMaterial;
          mat.transparent = true;
          mat.opacity = 0.32;
          mat.depthWrite = false;
          this.keepoutGroup.add(helper);
        }
      }
    }
    this.refreshGhostStyleAndPulse();
  }

  // ---------------------------------------------------------------- policy camera

  public onPolicyFrame(cb: ((frame: Uint8Array) => void) | null): void {
    this.policyFrameListener = cb;
  }

  public onDualPolicyFrame(cb: ((left: Uint8Array, right: Uint8Array, size: number) => void) | null): void {
    this.dualPolicyFrameListener = cb;
  }

  /** Renders policy_cam synchronously and returns a top-row-first 64×64 RGBA frame. */
  public capturePolicyCamFrame(): Uint8Array {
    const flipped = this.renderPolicyFrame();
    // Notify before returning: the adapter transfers (detaches) the buffer afterwards
    this.policyFrameListener?.(flipped);
    return flipped;
  }

  private ensureWristRenderTarget(size: number): {
    target: THREE.WebGLRenderTarget;
    pixels: Uint8Array;
  } {
    if (!this.wristRenderTarget || this.wristRenderTarget.width !== size) {
      this.wristRenderTarget?.dispose();
      this.wristRenderTarget = new THREE.WebGLRenderTarget(size, size, {
        format: THREE.RGBAFormat,
        type: THREE.UnsignedByteType,
      });
      this.wristRenderTarget.texture.colorSpace = THREE.NoColorSpace;
      this.wristPixels = new Uint8Array(size * size * 4);
    }
    return { target: this.wristRenderTarget, pixels: this.wristPixels! };
  }

  private computeWristCameraMatrix(
    obj: THREE.Object3D | null,
    bodyLocalOffsetX = 0
  ): THREE.Matrix4 | null {
    if (!obj) return null;
    // Authentic B601-DM v8 reCamera mount extrinsics relative to end_link (38° nose-down, matching tools_manifest.json b601_cam_in_end_link):
    // lens centre pos=[-0.0731, 0.0005, 0.066], MuJoCo quat(w,x,y,z)=[-0.6355435, -0.3099755, 0.3099755, 0.6355435]
    const localMat = new THREE.Matrix4().compose(
      new THREE.Vector3(-0.0731 + bodyLocalOffsetX, 0.0005, 0.066),
      new THREE.Quaternion(-0.3099755, 0.3099755, 0.6355435, -0.6355435),
      new THREE.Vector3(1, 1, 1)
    );
    obj.updateWorldMatrix(true, false);
    const camWorld = new THREE.Matrix4().multiplyMatrices(obj.matrixWorld, localMat);
    if (!camWorld.elements.every((n) => Number.isFinite(n))) {
      return null;
    }
    return camWorld;
  }

  private computeSo101WristCameraMatrix(obj: THREE.Object3D | null): THREE.Matrix4 | null {
    if (!obj) return null;
    // Authentic SO-101 hand_cam extrinsics on `gripper` body from template_so101_pick/bundle.json:
    // pos=[0, 0.042894, -0.050564], xyaxes=[1, 0, 0, 0, 0.819698, -0.572796]
    const localMat = new THREE.Matrix4().compose(
      new THREE.Vector3(0, 0.042894, -0.050564),
      new THREE.Quaternion(-0.30025159, 0, 0, 0.95386005),
      new THREE.Vector3(1, 1, 1)
    );
    obj.updateWorldMatrix(true, false);
    const camWorld = new THREE.Matrix4().multiplyMatrices(obj.matrixWorld, localMat);
    if (!camWorld.elements.every((n) => Number.isFinite(n))) {
      return null;
    }
    return camWorld;
  }

  private positionWristCameraFromObject(
    obj: THREE.Object3D | null,
    bodyLocalOffsetX = 0
  ): boolean {
    const camWorld = this.computeWristCameraMatrix(obj, bodyLocalOffsetX);
    if (!camWorld) return false;
    camWorld.decompose(this.wristCamera.position, this.wristCamera.quaternion, this.wristCamera.scale);
    this.wristCamera.updateMatrixWorld(true);
    return true;
  }

  private withRawPcamState(fn: () => void): void {
    const r = this.renderer;
    const prevShadows = r.shadowMap.enabled;
    const prevToneMapping = r.toneMapping;
    const prevBackground = this.scene.background;
    const prevFog = this.scene.fog;
    const prevEnv = this.scene.environment;
    const overlays: THREE.Object3D[] = [
      this.keepoutGroup,
      this.triad,
      this.grid,
      this.sky,
      this.sceneVisuals.root,
      this.actualTrailLine,
    ];
    if (this.ghostLine) overlays.push(this.ghostLine);
    if (this.idealRefLine) overlays.push(this.idealRefLine);
    if (this.ghostDot) overlays.push(this.ghostDot);
    if (this.robotVisual) overlays.push(this.robotVisual.object);
    if (this.dualRobotVisuals) {
      overlays.push(this.dualRobotVisuals[0].object, this.dualRobotVisuals[1].object);
    }
    const prevVisible = overlays.map((o) => o.visible);
    const rawVisible = this.raw.map((g) => g.mesh.visible);
    const prevClear = r.getClearColor(new THREE.Color());
    const prevAlpha = r.getClearAlpha();

    try {
      r.toneMapping = THREE.NoToneMapping;
      r.shadowMap.enabled = false;
      this.scene.background = null;
      this.scene.fog = null;
      this.scene.environment = null;
      overlays.forEach((o) => (o.visible = false));
      for (const g of this.raw) {
        g.mesh.visible = true;
        g.mesh.material = g.pcamMat;
      }
      this.mainLights.forEach(({ light }) => (light.intensity = 0));
      const useMujocoPhong = this.isDualArm || this.ctx.sceneId.includes('assembly');
      const phongGain = 0.78;
      this.pcamAmbient.intensity = useMujocoPhong ? 0.32 * Math.PI * phongGain : 1.2;
      this.pcamSun.intensity = useMujocoPhong ? 0.70 * Math.PI * phongGain : 1.4;
      this.pcamHeadlight.intensity = useMujocoPhong ? 0.65 * Math.PI * phongGain : 0;
      r.setClearColor(0x000000, 1);
      fn();
    } finally {
      r.setRenderTarget(null);
      r.setClearColor(prevClear, prevAlpha);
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
      this.pcamHeadlight.intensity = 0;
    }
  }

  /**
   * Renders the B601-DM wrist reCamera (`fovy=24.65°`, attached to `end_link`) synchronously at `size×size`
   * (default 224×224) using MuJoCo flat-shaded geoms, returning a top-row-first RGBA buffer for ONNX ACT inference.
   */
  public captureWristCamFrame(size = 224): Uint8Array {
    const { target, pixels } = this.ensureWristRenderTarget(size);
    const direct = this.raw.find((g) => g.meta.name.includes('end_link'));
    const palm = this.raw.find((g) => g.meta.bodyName === 'end_link' && g.meta.name.includes('palm'));
    const housing = this.raw.find((g) => g.meta.bodyName === 'end_link' && g.meta.name.includes('motor_housing'));
    const mount = direct
      ? { obj: direct.mesh, offsetX: 0 }
      : palm
        ? { obj: palm.mesh, offsetX: 0.08995 }
        : housing
          ? { obj: housing.mesh, offsetX: 0.13 }
          : { obj: this.robotVisual?.getLink('end_link') ?? null, offsetX: 0 };
    this.positionWristCameraFromObject(mount.obj, mount.offsetX);

    this.withRawPcamState(() => {
      const r = this.renderer;
      const fwd = new THREE.Vector3(0, 0, -1).applyQuaternion(this.wristCamera.quaternion);
      this.pcamHeadlight.position.copy(this.wristCamera.position);
      this.pcamHeadlight.target.position.copy(this.wristCamera.position).add(fwd);
      this.pcamHeadlight.target.updateMatrixWorld(true);
      r.setRenderTarget(target);
      r.clear();
      r.render(this.scene, this.wristCamera);
      r.readRenderTargetPixels(target, 0, 0, size, size, pixels);
    });

    const rowBytes = size * 4;
    const flipped = new Uint8Array(size * size * 4);
    for (let row = 0; row < size; row++) {
      flipped.set(
        pixels.subarray(row * rowBytes, (row + 1) * rowBytes),
        (size - 1 - row) * rowBytes
      );
    }
    this.policyFrameListener?.(flipped);
    return flipped;
  }

  /**
   * Renders a visually-styled wrist reCamera preview (160×160, fovy=44°) and projects matching scene
   * target geoms into normalized [0..1] detection bounding boxes for the PiP overlay.
   */
  public captureWristVisionPreview(
    size = 160,
    targets: ReadonlyArray<{ geomHints: string[]; label: string; score?: number; color?: string }> = []
  ): {
    frame: Uint8Array;
    boxes: Array<{ x: number; y: number; w: number; h: number; label: string; score?: number; color?: string }>;
  } | null {
    const isSo101 = this.ctx.sceneId.includes('so101');
    if (isSo101) {
      const so101Obj =
        this.robotVisual?.getLink('gripper') ??
        this.raw.find((g) => g.meta.bodyName === 'gripper')?.mesh ??
        null;
      const camWorld = this.computeSo101WristCameraMatrix(so101Obj);
      if (!camWorld) return null;
      camWorld.decompose(this.wristCamera.position, this.wristCamera.quaternion, this.wristCamera.scale);
      this.wristCamera.updateMatrixWorld(true);
    } else {
      const direct = this.raw.find((g) => g.meta.name.includes('end_link') || g.meta.name.includes('wrist_cam'));
      const palm = this.raw.find((g) => g.meta.bodyName === 'end_link' && g.meta.name.includes('palm'));
      const housing = this.raw.find((g) => g.meta.bodyName === 'end_link' && g.meta.name.includes('motor_housing'));
      const mount = direct
        ? { obj: direct.mesh, offsetX: 0 }
        : palm
          ? { obj: palm.mesh, offsetX: 0.08995 }
          : housing
            ? { obj: housing.mesh, offsetX: 0.13 }
            : { obj: this.robotVisual?.getLink('end_link') ?? null, offsetX: 0 };
      if (!this.positionWristCameraFromObject(mount.obj, mount.offsetX)) {
        return null;
      }
    }

    const { target, pixels } = this.ensureWristRenderTarget(size);
    const prevFov = this.wristCamera.fov;
    const hideList: THREE.Object3D[] = [this.keepoutGroup, this.triad, this.actualTrailLine];
    if (this.ghostLine) hideList.push(this.ghostLine);
    if (this.idealRefLine) hideList.push(this.idealRefLine);
    const prevVis = hideList.map((o) => o.visible);

    try {
      this.wristCamera.fov = 44;
      this.wristCamera.aspect = 1;
      this.wristCamera.updateProjectionMatrix();
      this.wristCamera.updateMatrixWorld(true);
      hideList.forEach((o) => (o.visible = false));

      const r = this.renderer;
      r.setRenderTarget(target);
      r.clear();
      r.render(this.scene, this.wristCamera);
      r.readRenderTargetPixels(target, 0, 0, size, size, pixels);
      r.setRenderTarget(null);
    } finally {
      hideList.forEach((o, i) => (o.visible = prevVis[i]));
      this.wristCamera.fov = prevFov;
      this.wristCamera.updateProjectionMatrix();
    }

    const rowBytes = size * 4;
    const flipped = new Uint8Array(size * size * 4);
    for (let row = 0; row < size; row++) {
      flipped.set(pixels.subarray(row * rowBytes, (row + 1) * rowBytes), (size - 1 - row) * rowBytes);
    }

    // Project target geoms' 3D bounding boxes through wristCamera into normalized [0..1] image coords
    const boxes: Array<{ x: number; y: number; w: number; h: number; label: string; score?: number; color?: string }> = [];
    this.wristCamera.fov = 44;
    this.wristCamera.updateProjectionMatrix();
    this.wristCamera.updateMatrixWorld(true);
    const v = new THREE.Vector3();
    for (const spec of targets) {
      const g = this.raw.find((item) => {
        const nm = (item.meta.name || '').toLowerCase();
        const bn = (item.meta.bodyName || '').toLowerCase();
        return spec.geomHints.some((h) => nm.includes(h) || bn.includes(h));
      });
      if (!g) continue;
      g.mesh.updateWorldMatrix(true, false);
      const sx = Math.max(0.014, g.meta.size?.[0] ?? 0.025);
      const sy = Math.max(0.014, g.meta.size?.[1] ?? sx);
      const sz = Math.max(0.014, g.meta.size?.[2] ?? sx);
      let minX = Infinity, maxX = -Infinity, minY = Infinity, maxY = -Infinity;
      let inFront = 0;
      for (const dx of [-sx, sx]) {
        for (const dy of [-sy, sy]) {
          for (const dz of [-sz, sz]) {
            v.set(dx, dy, dz).applyMatrix4(g.mesh.matrixWorld);
            const camLocal = v.clone().applyMatrix4(this.wristCamera.matrixWorldInverse);
            if (camLocal.z < -0.02) inFront++;
            v.project(this.wristCamera);
            const nx = (v.x + 1) * 0.5;
            const ny = (1 - v.y) * 0.5;
            if (nx < minX) minX = nx;
            if (nx > maxX) maxX = nx;
            if (ny < minY) minY = ny;
            if (ny > maxY) maxY = ny;
          }
        }
      }
      if (inFront >= 4 && maxX > 0.02 && minX < 0.98 && maxY > 0.02 && minY < 0.98) {
        const pad = 0.025;
        const x0 = Math.max(0.01, minX - pad);
        const y0 = Math.max(0.01, minY - pad);
        const x1 = Math.min(0.99, maxX + pad);
        const y1 = Math.min(0.99, maxY + pad);
        if (x1 - x0 >= 0.06 && y1 - y0 >= 0.06) {
          boxes.push({
            x: x0,
            y: y0,
            w: x1 - x0,
            h: y1 - y0,
            label: spec.label,
            score: spec.score,
            color: spec.color,
          });
        }
      }
    }
    this.wristCamera.fov = prevFov;
    this.wristCamera.updateProjectionMatrix();

    return { frame: flipped, boxes };
  }

  /**
   * Renders both `L_wrist` (`L_end_link`) and `R_wrist` (`R_end_link`) at `fovy=48.0°` using `this.raw`
   * flat-shaded geoms, returning a typed `DualCameraFramePayload` with separate `left` and `right`
   * top-row-first RGBA frames, or `null` if either wrist mount is missing or degenerate.
   */
  public captureDualWristCamFrames(size = 224): DualCameraFramePayload | null {
    const findMount = (side: 'L' | 'R'): { obj: THREE.Object3D | null; offsetX: number } => {
      const camName = `${side}_wrist`;
      const namedCamGeom = this.raw.find((g) => g.meta.name === camName);
      if (namedCamGeom) return { obj: namedCamGeom.mesh, offsetX: 0 };
      const bodyName = `${side}_end_link`;
      const direct = this.raw.find((g) => g.meta.name.includes(bodyName));
      if (direct) return { obj: direct.mesh, offsetX: 0 };
      const palm = this.raw.find((g) => g.meta.bodyName === bodyName && g.meta.name.includes('palm'));
      if (palm) return { obj: palm.mesh, offsetX: 0.08995 };
      const housing = this.raw.find(
        (g) => g.meta.bodyName === bodyName && g.meta.name.includes('motor_housing')
      );
      if (housing) return { obj: housing.mesh, offsetX: 0.13 };
      const fallback = this.raw.find((g) => g.meta.bodyName === bodyName);
      return { obj: fallback?.mesh ?? null, offsetX: 0 };
    };

    const leftMount = findMount('L');
    const rightMount = findMount('R');
    if (!leftMount.obj || !rightMount.obj) {
      return null;
    }

    const leftCamWorld = this.computeWristCameraMatrix(leftMount.obj, leftMount.offsetX);
    const rightCamWorld = this.computeWristCameraMatrix(rightMount.obj, rightMount.offsetX);
    if (!leftCamWorld || !rightCamWorld) {
      return null;
    }

    const leftPos = new THREE.Vector3();
    const leftQuat = new THREE.Quaternion();
    const leftScale = new THREE.Vector3();
    leftCamWorld.decompose(leftPos, leftQuat, leftScale);

    const rightPos = new THREE.Vector3();
    const rightQuat = new THREE.Quaternion();
    const rightScale = new THREE.Vector3();
    rightCamWorld.decompose(rightPos, rightQuat, rightScale);

    if (
      leftPos.distanceToSquared(rightPos) < 1e-10 &&
      Math.abs(leftQuat.dot(rightQuat)) > 1 - 1e-7
    ) {
      return null;
    }

    const { target, pixels } = this.ensureWristRenderTarget(size);
    const frameBytes = size * size * 4;
    const rowBytes = size * 4;
    const left = new Uint8Array(frameBytes);
    const right = new Uint8Array(frameBytes);
    const prevFov = this.wristCamera.fov;

    try {
      this.wristCamera.fov = 48.0;
      this.wristCamera.updateProjectionMatrix();

      this.withRawPcamState(() => {
        const r = this.renderer;
        r.setRenderTarget(target);

        const renderSide = (camWorld: THREE.Matrix4, outBuf: Uint8Array) => {
          camWorld.decompose(this.wristCamera.position, this.wristCamera.quaternion, this.wristCamera.scale);
          this.wristCamera.updateMatrixWorld(true);
          const fwd = new THREE.Vector3(0, 0, -1).applyQuaternion(this.wristCamera.quaternion);
          this.pcamHeadlight.position.copy(this.wristCamera.position);
          this.pcamHeadlight.target.position.copy(this.wristCamera.position).add(fwd);
          this.pcamHeadlight.target.updateMatrixWorld(true);
          r.clear();
          r.render(this.scene, this.wristCamera);
          r.readRenderTargetPixels(target, 0, 0, size, size, pixels);
          for (let row = 0; row < size; row++) {
            outBuf.set(
              pixels.subarray(row * rowBytes, (row + 1) * rowBytes),
              (size - 1 - row) * rowBytes
            );
          }
        };

        renderSide(leftCamWorld, left);
        renderSide(rightCamWorld, right);
      });
    } finally {
      this.wristCamera.fov = prevFov;
      this.wristCamera.updateProjectionMatrix();
    }

    this.dualPolicyFrameListener?.(left, right, size);
    return { kind: 'dual', width: size, height: size, left, right };
  }

  private renderPolicyFrame(): Uint8Array {
    const r = this.renderer;
    const prevShadows = r.shadowMap.enabled;
    const prevToneMapping = r.toneMapping;
    const prevBackground = this.scene.background;
    const prevFog = this.scene.fog;
    const prevEnv = this.scene.environment;
    const overlays: THREE.Object3D[] = [
      this.keepoutGroup,
      this.triad,
      this.grid,
      this.sky,
      this.sceneVisuals.root,
      this.actualTrailLine,
    ];
    if (this.ghostLine) overlays.push(this.ghostLine);
    if (this.idealRefLine) overlays.push(this.idealRefLine);
    if (this.ghostDot) overlays.push(this.ghostDot);
    if (this.robotVisual) overlays.push(this.robotVisual.object);
    if (this.dualRobotVisuals) {
      overlays.push(this.dualRobotVisuals[0].object, this.dualRobotVisuals[1].object);
    }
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
    this.focusTween = null;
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
    this.callout.remove();
    for (const r of this.raw) if (r.displayMat !== r.pcamMat) r.displayMat.dispose();
    this.robotVisual?.dispose();
    this.robotVisual = null;
    if (this.dualRobotVisuals) {
      this.dualRobotVisuals[0].dispose();
      this.dualRobotVisuals[1].dispose();
      this.dualRobotVisuals = null;
    }
    this.b601Assets = null;
    this.sceneVisuals.setWristCameraPoseGetter(null);
    this.sceneVisuals.dispose();
    disposeTree(this.scene);
    releaseCachedRobotGpu();
    this.scene.environment = null;
    this.envRT.dispose();
    this.pmrem.dispose();
    this.policyRenderTarget.dispose();
    this.wristRenderTarget?.dispose();
    this.wristRenderTarget = null;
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
