/**
 * Decorative studio, workstation and per-scene props. Props replace raw MuJoCo geoms and are
 * driven 1:1 from geomPos / geomMat each snapshot (anchor geom frame * fixed offset).
 * All content is authored in MuJoCo coordinates (Z up, metres) under the Z-up root group.
 */

import * as THREE from 'three';
import type {
  FailureVisualSpec,
  GeomMeta,
  JobRunConfig,
  LevelControls,
  LoadoutSlotId,
  SandboxWorkflowSpec,
  SimSnapshot,
  VisionPipelineSpec,
  VisionPresetId,
} from '../adapters/types.ts';
import { DIVIDER_WALL_TOP_M, computeDynamicClearance, resolveVisionPipeline } from '../engine/levels.ts';
import { getLang, pick } from '../i18n/index.ts';
import { buildAuthenticReCameraUnit, buildReCameraUnit, type ToolAssets } from './RobotVisual.ts';
import {
  ResourceBag,
  box,
  canvasTexture,
  cylX,
  cylZ,
  latheZ,
  mesh,
  rbox,
  setGlow,
  std,
  torusZ,
} from './three/resources.ts';
import { toCreasedNormals } from 'three/examples/jsm/utils/BufferGeometryUtils.js';

/** Scan cone latch after the last io.recamera_scan, and the fade-out tail inside it (seconds, wall clock). */
const SCAN_HOLD_S = 1.5;
const SCAN_FADE_S = 0.4;

export type SceneKind = 'coffee' | 'pcb' | 'screw' | 'so101' | 'assembly' | 'dual_cable' | 'none';

const SCENE_ID_KIND: Record<string, SceneKind> = {
  coffee_kiosk: 'coffee',
  pcb_suction: 'pcb',
  pcb_inspection: 'pcb',
  screw_fastening: 'screw',
  lab_desktop: 'so101',
  module_assembly: 'assembly',
  level8_assembly: 'assembly',
  template_module_assembly: 'assembly',
  dual_cable_routing: 'dual_cable',
  level9_dual_cable: 'dual_cable',
  template_dual_cable: 'dual_cable',
};

export function detectSceneKind(sceneId: string, metas: GeomMeta[]): SceneKind {
  const names = new Set(metas.map((m) => m.name));
  if (names.has('espresso_column') || names.has('cup')) return 'coffee';
  if (names.has('pcb')) return 'pcb';
  if (names.has('carrier_base') || names.has('screw1_head')) return 'screw';
  if (names.has('feeder_tray') || names.has('target_bin')) return 'so101';
  if (names.has('seat_deck') || names.has('jb_dome') || names.has('ls_hull') || names.has('cradle_base')) return 'assembly';
  if (names.has('cable_plug_tip') || names.has('chassis_plate') || names.has('clip1_base') || names.has('socket_housing') || names.has('bulkhead_left_post')) return 'dual_cable';
  return SCENE_ID_KIND[sceneId] || 'none';
}

interface Anchor {
  obj: THREE.Object3D;
  geomId: number;
  offset: THREE.Matrix4 | null;
}

interface Table {
  cx: number;
  cy: number;
  hx: number;
  hy: number;
}

const DEFAULT_TABLE: Table = { cx: 0.25, cy: 0, hx: 0.45, hy: 0.5 };
/** Dual-arm base offset along Y (mirrors the B601 dual-arm frames in the dual_cable MJCF); fallback when no base geoms exist. */
const DUAL_BASE_Y = 0.250;
const FLOOR_Z = -0.75;
const TOP_Z = 0;
const SLAB_BOTTOM = -0.036;

function ioOn(io: Record<string, boolean | number>, k: string): boolean | null {
  const v = io[k];
  if (v === true || v === 1) return true;
  if (v === false || v === 0) return false;
  return null;
}

function translation(x: number, y: number, z: number): THREE.Matrix4 {
  return new THREE.Matrix4().makeTranslation(x, y, z);
}

/** Failure IO flag: 1 / true / any positive number. */
function ioFlag(io: Record<string, boolean | number>, k: string): boolean {
  const v = io[k];
  return v === true || (typeof v === 'number' && v > 0);
}

function ioNum(io: Record<string, boolean | number>, k: string): number | null {
  const v = io[k];
  return typeof v === 'number' && Number.isFinite(v) ? v : null;
}

const easeOutCubic = (k: number): number => 1 - Math.pow(1 - Math.min(1, Math.max(0, k)), 3);

/** Paper cup geometry (cup geom frame = cylinder centre). */
const CUP_HZ = 0.035;
const CUP_RB = 0.019;
const CUP_RT = 0.025;
const CUP_TIP_RAD = THREE.MathUtils.degToRad(72);

/** Crush weight over the normalized cup height u (0 bottom .. 1 rim): flat base, peak in the upper band, 0.85 at the rim. */
function crushWeight(u: number): number {
  const k = Math.min(1, Math.max(0, (u - 0.08) / 0.55));
  const s = k * k * (3 - 2 * k);
  return s * (1 - 0.15 * Math.min(1, Math.max(0, (u - 0.75) / 0.25)));
}

/** Scratch vectors for the cable tube frame transport (no per-frame allocation). */
const _cv = { t: new THREE.Vector3(), n: new THREE.Vector3(), b: new THREE.Vector3(), up: new THREE.Vector3(0, 1, 0) };

interface CableTube {
  /** Geom ids in chain order (strain root first); their live centres are the spline control points. */
  ids: number[];
  /** Plug housing geom (the tube ends on its back face) or -1. */
  plugId: number;
  plugHalfY: number;
  pts: THREE.Vector3[];
  curve: THREE.CatmullRomCurve3;
  geo: THREE.BufferGeometry;
  samples: THREE.Vector3[];
  radius: number;
  radial: number;
  /** Rigid rings (crimp ferrules, ID sleeves) riding the tube at curve parameter t, re-posed every fill. */
  rings: Array<{ obj: THREE.Object3D; t: number }>;
}

interface Droplet {
  mesh: THREE.Mesh;
  vel: THREE.Vector3;
  p0: THREE.Vector3;
  settled: boolean;
}

interface Spark {
  mesh: THREE.Mesh;
  vel: THREE.Vector3;
  p0: THREE.Vector3;
}

export interface ParamPreviewState {
  openSlot: LoadoutSlotId | null;
  sceneId: string;
  config: JobRunConfig;
  controls: LevelControls;
  running: boolean;
  isSandbox?: boolean;
  visionPreset?: VisionPresetId;
  visionPipeline?: VisionPipelineSpec;
  sandboxWorkflow?: SandboxWorkflowSpec;
}

export interface WristCameraPose {
  pos: [number, number, number];
  dir: [number, number, number];
  up: [number, number, number];
}

export class SceneVisuals {
  /** Decorative environment (studio + workstation): hidden during policy_cam capture. */
  readonly root = new THREE.Group();
  private readonly studio = new THREE.Group();
  private readonly workstation = new THREE.Group();
  private readonly props = new THREE.Group();
  private readonly shared = new ResourceBag();
  private wsBag = new ResourceBag();
  private propBag = new ResourceBag();
  private textures: Record<string, THREE.Texture> = {};
  private anchors: Anchor[] = [];
  private kind: SceneKind = 'none';
  private tableKey = '';
  private time = 0;

  // dynamic effect handles (per build)
  private brewBar: THREE.MeshStandardMaterial | null = null;
  private stream: THREE.Mesh | null = null;
  private steam: THREE.Sprite[] = [];
  private brewOn = false;
  private cupGeomId = -1;
  private machineOrigin = new THREE.Vector3(0.41, 0.1, 0);
  private buttonHalo: THREE.MeshBasicMaterial | null = null;
  private targetRing: THREE.MeshBasicMaterial | null = null;
  private fixtureLed: THREE.MeshStandardMaterial | null = null;
  private fixtureHalo: THREE.MeshBasicMaterial | null = null;
  private screws: Array<{
    headId: number;
    xy: [number, number];
    z0: number | null;
    done: boolean;
    led: THREE.MeshStandardMaterial;
    halo: THREE.MeshBasicMaterial;
    active: boolean;
  }> = [];
  private lastSimT = -1;
  /** IO-driven status LEDs (L8 latch_led, L9 clip1_led / clip2_led): lens + additive halo per LED. */
  private ioLeds: Array<{ key: string; lens: THREE.MeshStandardMaterial; halo: THREE.MeshBasicMaterial }> = [];
  /** L9 flexible cables: preallocated tubes rewritten in place from the live cable geoms each snapshot. */
  private cables: CableTube[] = [];
  /** L9 mid-air harness coaxial chamfer guide (socket & plug anchors + smooth seating blend). */
  private socketAnchorObj: THREE.Object3D | null = null;
  private plugAnchorObj: THREE.Object3D | null = null;
  private plugGeomId = -1;
  private harnessMateBlend = 0;
  /** reCamera scan cone + detection reticle (under root, so hidden from policy_cam captures). */
  private readonly scanFx = new THREE.Group();
  private readonly scanCone = new THREE.Group();
  private readonly reticle = new THREE.Group();
  private readonly reticleSpin = new THREE.Group();
  private scanBeamMat: THREE.MeshBasicMaterial | null = null;
  private scanRibMat: THREE.LineBasicMaterial | null = null;
  /** Wall-clock seconds the scan cone stays up after the last io.recamera_scan (render-only; no sim effect). */
  private scanHoldTimer = 0;
  private reticleMats: THREE.MeshBasicMaterial[] = [];
  private reticleLockRing: THREE.Mesh | null = null;
  private reticleLockMat: THREE.MeshBasicMaterial | null = null;
  private servoTrackingActive = false;
  private readonly reticleTarget = new THREE.Vector3();
  private reticleFresh = true;
  /** Decoded tools.bin (null until loaded); the SO-101 wrist camera upgrades from the procedural fallback when it lands. */
  private toolAssets: ToolAssets | null = null;
  private so101Wrist: THREE.Group | null = null;
  private lastTcp: THREE.Vector3 | null = null;
  private wristCamPoseGetter: (() => WristCameraPose | null) | null = null;

  // ---- failure visualization (all under root -> hidden from policy_cam captures)
  private readonly failFx = new THREE.Group();
  private metasByName = new Map<string, GeomMeta>();
  private lastGeomPos: Float32Array | null = null;
  private activeTargetGeom: string | undefined;
  private activeObstacleGeom: string | undefined;
  /** Per-scene deformable cup handles (rebuilt with the props). */
  private cupTiltPivot: THREE.Group | null = null;
  private cupDeform: Array<{ geo: THREE.BufferGeometry; base: Float32Array; baseN: Float32Array }> = [];
  private cupRim: THREE.Mesh | null = null;
  private cupLiquid: Array<{ obj: THREE.Object3D; z: number }> = [];
  private cupCrush = 0;
  private cupCrushTarget = 0;
  private cupTilt = 0;
  private cupTiltTarget = 0;
  private readonly cupWorld = new THREE.Vector3(0.27, -0.1, 0.035);
  /** Height of the cup bottom above the worktop: a tipped cup is lowered by this so it rests on the mat. */
  private cupRestDrop = 0;
  private obstacleMats: Array<{
    name: string;
    geomId: number;
    fallbackPos: [number, number, number];
    mat: THREE.MeshStandardMaterial | THREE.MeshPhysicalMaterial;
    baseColor: number;
    baseEmissive: number;
    baseIntensity: number;
  }> = [];
  private binLiners = new Map<string, { mat: THREE.MeshStandardMaterial; baseHex: number }>();
  private alarmBinGeom = 'outfeed_mat';
  /** Pickup mat footprint (cx, cy, hx, hy, topZ) so the puddle sits above it instead of z-fighting. */
  private pickupRect: [number, number, number, number, number] | null = null;
  // splash + puddle
  private readonly splash = new THREE.Group();
  private droplets: Droplet[] = [];
  private spillT = -1;
  private readonly puddle = new THREE.Group();
  private puddleT = -1;
  private puddleMat: THREE.MeshPhysicalMaterial | null = null;
  private foamMat: THREE.MeshPhysicalMaterial | null = null;
  private dropFluidMat: THREE.MeshPhysicalMaterial | null = null;
  private dropFoamMat: THREE.MeshPhysicalMaterial | null = null;
  // vacuum leak vortex
  private readonly vortex = new THREE.Group();
  private readonly vortexSpin = new THREE.Group();
  private vortexRings: THREE.Mesh[] = [];
  private vortexStreaks: THREE.Mesh[] = [];
  private vortexMats: THREE.MeshBasicMaterial[] = [];
  // collision burst
  private readonly crash = new THREE.Group();
  private sparks: Spark[] = [];
  private sparkMat: THREE.MeshBasicMaterial | null = null;
  private shockRings: THREE.Mesh[] = [];
  private crashKey = '';
  private crashPos: [number, number, number] | null = null;
  private crashT = -1;
  // blind miss ghost + aruco bracket
  private readonly ghost = new THREE.Group();
  private ghostCup: THREE.Mesh | null = null;
  private ghostBox: THREE.Mesh | null = null;
  private ghostLine: THREE.Line | null = null;
  private ghostEnd: THREE.Mesh | null = null;
  private ghostMats: THREE.Material[] = [];
  private readonly aruco = new THREE.Group();
  private arucoMat: THREE.MeshBasicMaterial | null = null;
  // tool mismatch / ION / static pulses
  private readonly toolMismatch = new THREE.Group();
  private toolMismatchMat: THREE.MeshBasicMaterial | null = null;
  private toolMismatchBaseScale = 1;
  private passAlarm = false;
  private readonly ionHalo = new THREE.Group();
  private ionSprites: THREE.Sprite[] = [];
  private ionRingMat: THREE.MeshBasicMaterial | null = null;
  private readonly staticPulse = new THREE.Group();
  private staticRings: THREE.Mesh[] = [];
  private staticGlow: THREE.Sprite | null = null;
  private staticT = 0;
  // mid-run COLLISION_HOLD torque-shield pulse
  private readonly holdShield = new THREE.Group();
  private holdRings: THREE.Mesh[] = [];
  private holdBadge: THREE.Sprite | null = null;
  private holdBadgeTex: THREE.CanvasTexture | null = null;
  private holdBadgeLang = '';
  private holdT = 0;

  // ---- live spatial parameter previews (under root -> hidden from policy_cam captures)
  private readonly paramFx = new THREE.Group();
  private paramBag = new ResourceBag();
  private paramPreview: ParamPreviewState | null = null;
  private paramPreviewKey = '';
  private paramPreviewLang = '';

  constructor() {
    this.root.name = 'scene_visuals';
    this.paramFx.name = 'param_fx';
    this.paramFx.visible = false;
    this.root.add(this.studio, this.workstation, this.props, this.scanFx, this.failFx, this.paramFx);
    this.buildStudio();
    this.buildScanFx();
    this.buildFailureFx();
  }

  get sceneKind(): SceneKind {
    return this.kind;
  }

  // ---------------------------------------------------------------- textures (created once)

  private tex(name: string, make: () => THREE.Texture): THREE.Texture {
    let t = this.textures[name];
    if (!t) {
      t = this.shared.tex(make());
      this.textures[name] = t;
    }
    return t;
  }

  private matTexture(t: Table): THREE.Texture {
    return this.tex('esd_mat', () =>
      canvasTexture(1024, 1024, (c, w, h) => {
        const W = t.hx * 2;
        const H = t.hy * 2;
        const px = (x: number): number => ((x - (t.cx - t.hx)) / W) * w;
        const py = (y: number): number => (((t.cy + t.hy) - y) / H) * h;
        const g = c.createLinearGradient(0, 0, w, h);
        g.addColorStop(0, '#1d2733');
        g.addColorStop(1, '#17202b');
        c.fillStyle = g;
        c.fillRect(0, 0, w, h);
        // fine texture speckle
        for (let i = 0; i < 9000; i++) {
          c.fillStyle = `rgba(255,255,255,${Math.random() * 0.025})`;
          c.fillRect(Math.random() * w, Math.random() * h, 1.5, 1.5);
        }
        const line = (x0: number, y0: number, x1: number, y1: number): void => {
          c.beginPath();
          c.moveTo(px(x0), py(y0));
          c.lineTo(px(x1), py(y1));
          c.stroke();
        };
        const x0 = t.cx - t.hx;
        const x1 = t.cx + t.hx;
        const y0 = t.cy - t.hy;
        const y1 = t.cy + t.hy;
        c.lineWidth = 1;
        c.strokeStyle = 'rgba(148,180,210,0.07)';
        for (let x = Math.ceil(x0 / 0.025) * 0.025; x < x1; x += 0.025) line(x, y0, x, y1);
        for (let y = Math.ceil(y0 / 0.025) * 0.025; y < y1; y += 0.025) line(x0, y, x1, y);
        c.lineWidth = 1.6;
        c.strokeStyle = 'rgba(148,180,210,0.14)';
        for (let x = Math.ceil(x0 / 0.1) * 0.1; x < x1; x += 0.1) line(x, y0, x, y1);
        for (let y = Math.ceil(y0 / 0.1) * 0.1; y < y1; y += 0.1) line(x0, y, x1, y);
        // reach arc around the robot base
        const rpx = (0.45 / W) * w;
        c.setLineDash([14, 10]);
        c.lineWidth = 3;
        c.strokeStyle = 'rgba(140,192,32,0.38)';
        c.beginPath();
        c.arc(px(0), py(0), rpx, -Math.PI / 2, Math.PI / 2);
        c.stroke();
        c.setLineDash([]);
        // robot base crosshair + bolt circle
        c.strokeStyle = 'rgba(163,230,53,0.55)';
        c.lineWidth = 2.5;
        c.beginPath();
        c.arc(px(0), py(0), (0.105 / W) * w, 0, Math.PI * 2);
        c.stroke();
        line(-0.13, 0, -0.11, 0);
        line(0.11, 0, 0.13, 0);
        line(0, 0.11, 0, 0.13);
        line(0, -0.13, 0, -0.11);
        // hazard border band
        const band = 18;
        c.save();
        c.beginPath();
        c.rect(0, 0, w, h);
        c.rect(band, band, w - 2 * band, h - 2 * band);
        c.clip('evenodd');
        for (let k = -h; k < w + h; k += 36) {
          c.fillStyle = 'rgba(234,179,8,0.55)';
          c.beginPath();
          c.moveTo(k, 0);
          c.lineTo(k + 18, 0);
          c.lineTo(k + 18 - h, h);
          c.lineTo(k - h, h);
          c.closePath();
          c.fill();
        }
        c.restore();
        // corner registration marks
        c.strokeStyle = 'rgba(226,232,240,0.35)';
        c.lineWidth = 3;
        for (const [cx, cy, sx, sy] of [
          [band + 14, band + 14, 1, 1],
          [w - band - 14, band + 14, -1, 1],
          [band + 14, h - band - 14, 1, -1],
          [w - band - 14, h - band - 14, -1, -1],
        ]) {
          c.beginPath();
          c.moveTo(cx, cy + sy * 40);
          c.lineTo(cx, cy);
          c.lineTo(cx + sx * 40, cy);
          c.stroke();
        }
        c.fillStyle = 'rgba(203,213,225,0.32)';
        c.font = '600 22px ui-monospace, Menlo, monospace';
        c.fillText('reBot CYCLOPS  ·  ESD PROTECTED WORK AREA', band + 30, h - band - 26);
      })
    );
  }

  private brushedTexture(): THREE.Texture {
    return this.tex('brushed', () =>
      canvasTexture(
        256,
        256,
        (c, w, h) => {
          c.fillStyle = '#b9c0c8';
          c.fillRect(0, 0, w, h);
          for (let i = 0; i < 1400; i++) {
            const v = 150 + Math.random() * 90;
            c.fillStyle = `rgba(${v},${v + 4},${v + 8},0.35)`;
            c.fillRect(0, Math.random() * h, w, Math.random() * 1.2 + 0.3);
          }
        },
        { repeat: [4, 1] }
      )
    );
  }

  private stripeTexture(): THREE.Texture {
    return this.tex('stripe', () =>
      canvasTexture(
        256,
        32,
        (c, w, h) => {
          c.fillStyle = '#111317';
          c.fillRect(0, 0, w, h);
          c.fillStyle = '#facc15';
          for (let k = -h; k < w + h; k += 32) {
            c.beginPath();
            c.moveTo(k, 0);
            c.lineTo(k + 16, 0);
            c.lineTo(k + 16 - h, h);
            c.lineTo(k - h, h);
            c.closePath();
            c.fill();
          }
        },
        { repeat: [2, 1] }
      )
    );
  }

  private ribTexture(): THREE.Texture {
    return this.tex('ribs', () =>
      canvasTexture(
        128,
        128,
        (c, w, h) => {
          c.fillStyle = '#ffffff';
          c.fillRect(0, 0, w, h);
          for (let y = 0; y < h; y += 16) {
            const g = c.createLinearGradient(0, y, 0, y + 16);
            g.addColorStop(0, '#9aa0a8');
            g.addColorStop(0.5, '#ffffff');
            g.addColorStop(1, '#9aa0a8');
            c.fillStyle = g;
            c.fillRect(0, y, w, 16);
          }
        },
        { repeat: [1, 6] }
      )
    );
  }

  private sleeveTexture(): THREE.Texture {
    return this.tex('sleeve', () =>
      canvasTexture(512, 128, (c, w, h) => {
        c.fillStyle = '#b07a46';
        c.fillRect(0, 0, w, h);
        for (let x = 0; x < w; x += 6) {
          c.fillStyle = 'rgba(70,40,15,0.22)';
          c.fillRect(x, 0, 2, h);
        }
        for (const cx of [w * 0.25, w * 0.75]) {
          c.fillStyle = '#f5efe6';
          c.beginPath();
          c.arc(cx, h / 2, 40, 0, Math.PI * 2);
          c.fill();
          c.strokeStyle = '#3f2a17';
          c.lineWidth = 5;
          c.beginPath();
          c.arc(cx, h / 2, 33, 0, Math.PI * 2);
          c.stroke();
          c.fillStyle = '#3f2a17';
          c.font = '700 18px Georgia, serif';
          c.textAlign = 'center';
          c.fillText('ReBot', cx, h / 2 - 2);
          c.font = 'italic 600 15px Georgia, serif';
          c.fillText('Café', cx, h / 2 + 17);
        }
      })
    );
  }

  private pcbTexture(): THREE.Texture {
    return this.tex('pcb', () =>
      canvasTexture(512, 384, (c, w, h) => {
        c.fillStyle = '#148232';
        c.fillRect(0, 0, w, h);
        // faint traces (low contrast so the green-excess centroid is unaffected visually)
        c.strokeStyle = 'rgba(40,170,80,0.55)';
        c.lineWidth = 4;
        for (let i = 0; i < 14; i++) {
          const y = 30 + i * 24;
          c.beginPath();
          c.moveTo(40, y);
          c.lineTo(180 + (i % 3) * 30, y);
          c.lineTo(220 + (i % 3) * 30, y + 20);
          c.lineTo(440, y + 20);
          c.stroke();
        }
        c.strokeStyle = 'rgba(210,235,215,0.22)';
        c.lineWidth = 2;
        c.strokeRect(150, 120, 120, 120);
        c.fillStyle = 'rgba(210,235,215,0.24)';
        c.font = '600 20px ui-monospace, monospace';
        c.fillText('RB-CYC v1.2', 40, h - 24);
        c.fillText('U1', 152, 112);
        // copper corner pads
        c.fillStyle = '#d6a347';
        for (const [x, y] of [[22, 22], [w - 70, 22], [22, h - 22], [w - 70, h - 22]]) {
          c.beginPath();
          c.arc(x, y, 12, 0, Math.PI * 2);
          c.fill();
        }
        // ENIG edge fingers (+x edge)
        c.fillStyle = '#e8c35a';
        for (let y = 50; y < h - 50; y += 18) c.fillRect(w - 34, y, 34, 11);
      })
    );
  }

  private glowTexture(): THREE.Texture {
    return this.tex('glow', () =>
      canvasTexture(128, 128, (c, w, h) => {
        const g = c.createRadialGradient(w / 2, h / 2, 0, w / 2, h / 2, w / 2);
        g.addColorStop(0, 'rgba(255,255,255,0.9)');
        g.addColorStop(0.4, 'rgba(255,255,255,0.35)');
        g.addColorStop(1, 'rgba(255,255,255,0)');
        c.fillStyle = g;
        c.fillRect(0, 0, w, h);
      })
    );
  }

  private dialTexture(): THREE.Texture {
    return this.tex('dial', () =>
      canvasTexture(128, 128, (c, w, h) => {
        c.fillStyle = '#f4f1ea';
        c.beginPath();
        c.arc(w / 2, h / 2, 62, 0, Math.PI * 2);
        c.fill();
        c.strokeStyle = '#1f2937';
        c.lineWidth = 3;
        for (let i = 0; i <= 10; i++) {
          const a = Math.PI * 0.75 + (i / 10) * Math.PI * 1.5;
          c.beginPath();
          c.moveTo(w / 2 + Math.cos(a) * 46, h / 2 + Math.sin(a) * 46);
          c.lineTo(w / 2 + Math.cos(a) * 56, h / 2 + Math.sin(a) * 56);
          c.stroke();
        }
        c.strokeStyle = '#16a34a';
        c.lineWidth = 6;
        c.beginPath();
        c.arc(w / 2, h / 2, 51, Math.PI * 1.55, Math.PI * 1.95);
        c.stroke();
        c.strokeStyle = '#b91c1c';
        c.lineWidth = 3;
        c.beginPath();
        c.moveTo(w / 2, h / 2);
        c.lineTo(w / 2 + Math.cos(Math.PI * 1.75) * 44, h / 2 + Math.sin(Math.PI * 1.75) * 44);
        c.stroke();
        c.fillStyle = '#111';
        c.font = '600 13px sans-serif';
        c.textAlign = 'center';
        c.fillText('BAR', w / 2, h / 2 + 30);
      })
    );
  }

  private timerTexture(): THREE.Texture {
    return this.tex('timer', () =>
      canvasTexture(128, 64, (c, w, h) => {
        c.fillStyle = '#05070a';
        c.fillRect(0, 0, w, h);
        c.fillStyle = '#7dd3fc';
        c.font = '700 34px ui-monospace, monospace';
        c.textAlign = 'center';
        c.textBaseline = 'middle';
        c.fillText('25.0s', w / 2, h / 2 + 2);
      })
    );
  }

  // ---------------------------------------------------------------- studio

  private buildStudio(): void {
    const b = this.shared;
    // floor in MuJoCo z = FLOOR_Z: dark polished epoxy with a soft spotlight pool
    const floorTex = b.tex(
      canvasTexture(512, 512, (c, w, h) => {
        const g = c.createRadialGradient(w / 2, h / 2, 10, w / 2, h / 2, w / 2);
        g.addColorStop(0, '#1a222d');
        g.addColorStop(0.5, '#0f151d');
        g.addColorStop(1, '#0a0e14');
        c.fillStyle = g;
        c.fillRect(0, 0, w, h);
        c.strokeStyle = 'rgba(255,255,255,0.03)';
        for (let i = 0; i <= 16; i++) {
          c.beginPath();
          c.moveTo((i / 16) * w, 0);
          c.lineTo((i / 16) * w, h);
          c.moveTo(0, (i / 16) * h);
          c.lineTo(w, (i / 16) * h);
          c.stroke();
        }
      })
    );
    const floor = mesh(
      b.geo(new THREE.CircleGeometry(6, 64)),
      b.mat(std(0xffffff, 0.0, 0.78, { map: floorTex, envMapIntensity: 0.25 })),
      0.25,
      0,
      FLOOR_Z,
      false
    );
    floor.receiveShadow = true;
    this.studio.add(floor);
  }

  // ---------------------------------------------------------------- reCamera scan FX

  /**
   * Unit cone with its apex at the origin opening along local -Y (base circle radius 1 at y = -1),
   * scaled/oriented per snapshot; plus a table reticle (rings + ticks) in the XY plane.
   */
  private buildScanFx(): void {
    const b = this.shared;
    this.scanFx.name = 'recamera_scan_fx';
    const fx = (opacity: number, color: number) =>
      b.mat(new THREE.MeshBasicMaterial({ color, transparent: true, opacity, depthWrite: false, blending: THREE.AdditiveBlending, side: THREE.DoubleSide, toneMapped: false }));

    const coneGeo = b.geo(new THREE.ConeGeometry(1, 1, 40, 1, true));
    coneGeo.translate(0, -0.5, 0); // ConeGeometry apex is at +h/2: move it to the origin, base to y = -1
    this.scanBeamMat = fx(0.12, 0x22d3ee);
    const beam = new THREE.Mesh(coneGeo, this.scanBeamMat);
    beam.renderOrder = 20;
    // ribs: 8 rays apex -> rim + rim circle
    const pts: number[] = [];
    const n = 8;
    for (let i = 0; i < n; i++) {
      const a = (i / n) * Math.PI * 2;
      pts.push(0, 0, 0, Math.cos(a), -1, Math.sin(a));
    }
    const seg = 48;
    for (let i = 0; i < seg; i++) {
      const a0 = (i / seg) * Math.PI * 2;
      const a1 = ((i + 1) / seg) * Math.PI * 2;
      pts.push(Math.cos(a0), -1, Math.sin(a0), Math.cos(a1), -1, Math.sin(a1));
    }
    const ribGeo = b.geo(new THREE.BufferGeometry());
    ribGeo.setAttribute('position', new THREE.Float32BufferAttribute(pts, 3));
    this.scanRibMat = b.mat(new THREE.LineBasicMaterial({ color: 0x67e8f9, transparent: true, opacity: 0.6, depthWrite: false, toneMapped: false }));
    const ribs = new THREE.LineSegments(ribGeo, this.scanRibMat);
    ribs.renderOrder = 21;
    this.scanCone.add(beam, ribs);
    this.scanCone.visible = false;

    const cyan = fx(0.85, 0x38bdf8);
    const emerald = fx(0.9, 0x38bdf8);
    const soft = fx(0.18, 0x38bdf8);
    this.reticleMats = [cyan, emerald, soft];
    const ring = (r0: number, r1: number, mat: THREE.Material, segs = 56) => {
      const m = new THREE.Mesh(b.geo(new THREE.RingGeometry(r0, r1, segs)), mat);
      m.renderOrder = 22;
      return m;
    };
    this.reticle.add(ring(0, 0.036, soft, 48), ring(0.033, 0.036, cyan), ring(0.012, 0.0145, emerald, 40));
    this.reticleLockMat = fx(0.92, 0x34d399);
    this.reticleLockRing = new THREE.Mesh(b.geo(new THREE.RingGeometry(0.020, 0.0235, 48)), this.reticleLockMat);
    this.reticleLockRing.renderOrder = 23;
    this.reticleLockRing.visible = false;
    this.reticle.add(this.reticleLockRing);
    // broken outer arc + tick crosshairs spin slowly
    for (let i = 0; i < 4; i++) {
      const arc = new THREE.Mesh(b.geo(new THREE.RingGeometry(0.042, 0.0445, 16, 1, i * (Math.PI / 2) + 0.25, Math.PI / 2 - 0.5)), cyan);
      arc.renderOrder = 22;
      this.reticleSpin.add(arc);
      const tick = new THREE.Mesh(b.geo(new THREE.PlaneGeometry(0.014, 0.0018)), emerald);
      const a = i * (Math.PI / 2);
      tick.position.set(Math.cos(a) * 0.024, Math.sin(a) * 0.024, 0);
      tick.rotation.z = a;
      tick.renderOrder = 22;
      this.reticleSpin.add(tick);
    }
    this.reticle.add(this.reticleSpin);
    this.reticle.visible = false;
    this.scanFx.add(this.scanCone, this.reticle);
  }

  private updateScanFx(snap: SimSnapshot, io: Record<string, boolean | number>): void {
    const tracking = io['servo_tracking'] === true || io['servo_tracking'] === 1;
    this.servoTrackingActive = tracking;
    if (this.scanBeamMat) {
      this.scanBeamMat.color.setHex(tracking ? 0x10b981 : 0x38bdf8);
    }
    if (this.scanRibMat) {
      this.scanRibMat.color.setHex(tracking ? 0x34d399 : 0x38bdf8);
    }
    const [outerMat, innerMat, softMat] = this.reticleMats;
    if (outerMat) outerMat.color.setHex(tracking ? 0x10b981 : 0x38bdf8);
    if (innerMat) innerMat.color.setHex(tracking ? 0x34d399 : 0x38bdf8);
    if (softMat) softMat.color.setHex(tracking ? 0x10b981 : 0x38bdf8);
    if (this.reticleLockRing) this.reticleLockRing.visible = tracking;

    const dx = io['detected_x'];
    const dy = io['detected_y'];
    const detected = typeof dx === 'number' && typeof dy === 'number';
    if (detected) {
      this.reticleTarget.set(dx, dy, 0.004);
      if (!this.reticle.visible || this.reticleFresh) this.reticle.position.copy(this.reticleTarget);
      this.reticleFresh = false;
      this.reticle.visible = true;
    } else {
      this.reticle.visible = false;
      this.reticleFresh = true;
    }
    if (io['recamera_scan'] === true && snap.tcp) {
      const [x, y, z] = snap.tcp;
      const apex = new THREE.Vector3(x - 0.03, y, Math.max(0.14, z + 0.05));
      const target = new THREE.Vector3(Number(io['detected_x'] ?? 0.28), Number(io['detected_y'] ?? -0.05), 0.01);
      const dir = target.clone().sub(apex);
      const len = Math.max(0.02, dir.length());
      dir.normalize();
      this.scanCone.position.copy(apex);
      this.scanCone.quaternion.setFromUnitVectors(new THREE.Vector3(0, -1, 0), dir);
      const r = len * Math.tan(THREE.MathUtils.degToRad(24));
      this.scanCone.scale.set(r, len, r);
      this.scanCone.visible = true;
      this.scanHoldTimer = SCAN_HOLD_S;
    } else if (snap.simTimeS <= 1e-6) {
      // reset / idle: drop any latched cone immediately
      this.scanHoldTimer = 0;
      this.scanCone.visible = false;
      this.servoTrackingActive = false;
      if (this.reticleLockRing) this.reticleLockRing.visible = false;
    }
    // otherwise keep the last pose; animate() counts the latch down and fades it out
  }

  // ---------------------------------------------------------------- workstation

  private buildWorkstation(t: Table, mounts: Array<[number, number]> = [[0, 0]]): void {
    const key = `${t.cx},${t.cy},${t.hx},${t.hy}|${mounts.map((m) => m.join(',')).join(';')}`;
    if (key === this.tableKey) return;
    this.tableKey = key;
    this.workstation.clear();
    this.wsBag.dispose();
    this.wsBag = new ResourceBag();
    const b = this.wsBag;
    const brushed = this.brushedTexture();
    const alu = b.mat(std(0xc5ccd4, 0.86, 0.26, { map: brushed, roughnessMap: brushed }));
    const aluDark = b.mat(std(0x2b3139, 0.7, 0.35));
    const blackAnod = b.mat(std(0x16191e, 0.65, 0.3));
    const slab = b.mat(std(0x252b33, 0.4, 0.5));
    const W = t.hx * 2;
    const H = t.hy * 2;
    const rail = 0.03;
    const ws = this.workstation;
    // slab core
    ws.add(mesh(b.geo(box(W - 0.01, H - 0.01, 0.028)), slab, t.cx, t.cy, -0.02));
    // chamfered ESD mat + printed top
    const mat = mesh(
      b.geo(rbox(W - 2 * rail + 0.004, H - 2 * rail + 0.004, 0.008, 0.003, 2)),
      b.mat(std(0x1b232d, 0.05, 0.85)),
      t.cx,
      t.cy,
      -0.0045
    );
    ws.add(mat);
    const top = mesh(
      b.geo(new THREE.PlaneGeometry(W - 2 * rail, H - 2 * rail)),
      b.mat(std(0xffffff, 0.04, 0.82, { map: this.matTexture(t) })),
      t.cx,
      t.cy,
      TOP_Z - 0.0002,
      false
    );
    top.receiveShadow = true;
    ws.add(top);
    // T-slot perimeter rails (top slightly below the worktop so the mat sits proud)
    const railH = 0.036;
    const rz = SLAB_BOTTOM + railH / 2 - 0.0015;
    const grooveMat = b.mat(std(0x0e1116, 0.4, 0.6));
    for (const s of [-1, 1]) {
      ws.add(mesh(b.geo(rbox(W, rail, railH, 0.002)), alu, t.cx, t.cy + s * (t.hy - rail / 2), rz));
      ws.add(mesh(b.geo(box(W - 0.004, 0.002, 0.008)), grooveMat, t.cx, t.cy + s * (t.hy + 0.0002), rz, false));
      ws.add(mesh(b.geo(rbox(rail, H - 2 * rail, railH, 0.002)), alu, t.cx + s * (t.hx - rail / 2), t.cy, rz));
      ws.add(mesh(b.geo(box(0.002, H - 2 * rail, 0.008)), grooveMat, t.cx + s * (t.hx + 0.0002), t.cy, rz, false));
    }
    // legs, stretchers and corner gussets
    const legH = SLAB_BOTTOM - FLOOR_Z;
    const legGeo = b.geo(rbox(0.045, 0.045, legH, 0.003));
    const gus = new THREE.Shape();
    gus.moveTo(0, 0);
    gus.lineTo(0.09, 0);
    gus.lineTo(0, -0.09);
    gus.closePath();
    const gusGeo = b.geo(new THREE.ExtrudeGeometry(gus, { depth: 0.006, bevelEnabled: false }));
    const stretchZ = FLOOR_Z + 0.12;
    for (const sx of [-1, 1]) {
      for (const sy of [-1, 1]) {
        const lx = t.cx + sx * (t.hx - 0.04);
        const ly = t.cy + sy * (t.hy - 0.04);
        ws.add(mesh(legGeo, alu, lx, ly, SLAB_BOTTOM - legH / 2));
        ws.add(mesh(b.geo(rbox(0.07, 0.07, 0.01, 0.003)), blackAnod, lx, ly, FLOOR_Z + 0.005));
        // gussets in the two vertical planes of the corner
        const g1 = mesh(gusGeo, aluDark, lx - sx * 0.0225, ly, SLAB_BOTTOM);
        g1.rotation.set(Math.PI / 2, sx > 0 ? Math.PI : 0, 0);
        g1.position.x = lx - sx * 0.02;
        ws.add(g1);
        const g2 = mesh(gusGeo, aluDark, lx, ly - sy * 0.02, SLAB_BOTTOM);
        g2.rotation.set(Math.PI / 2, sy > 0 ? -Math.PI / 2 : Math.PI / 2, 0);
        ws.add(g2);
      }
      ws.add(mesh(b.geo(box(W - 0.08, 0.03, 0.03)), alu, t.cx, t.cy + sx * (t.hy - 0.04), stretchZ));
      ws.add(mesh(b.geo(box(0.03, H - 0.08, 0.03)), alu, t.cx + sx * (t.hx - 0.04), t.cy, stretchZ));
    }
    // robot mounting flange under each base_link + pedestal column below the slab
    const flangeGeo = b.geo(cylZ(0.092, 0.095, 0.005, 64));
    const boltGeo = b.geo(cylZ(0.0045, 0.0045, 0.003, 6));
    const boltMat = b.mat(std(0x9aa3ad, 0.9, 0.25));
    const colH = SLAB_BOTTOM - FLOOR_Z;
    const colGeo = b.geo(cylZ(0.055, 0.055, colH, 40));
    const footGeo = b.geo(cylZ(0.1, 0.1, 0.02, 48));
    const capGeo = b.geo(cylZ(0.075, 0.075, 0.012, 48));
    for (const [mx, my] of mounts) {
      ws.add(mesh(flangeGeo, blackAnod, mx, my, -0.0015));
      for (let i = 0; i < 8; i++) {
        const a = (i / 8) * Math.PI * 2 + Math.PI / 8;
        ws.add(mesh(boltGeo, boltMat, mx + Math.cos(a) * 0.082, my + Math.sin(a) * 0.082, 0.002, false));
      }
      ws.add(mesh(colGeo, blackAnod, mx, my, SLAB_BOTTOM - colH / 2));
      ws.add(mesh(footGeo, blackAnod, mx, my, FLOOR_Z + 0.01));
      ws.add(mesh(capGeo, alu, mx, my, SLAB_BOTTOM - 0.006));
    }
  }

  // ---------------------------------------------------------------- rebuild

  /** Rebuilds props for the scene; returns the geom ids whose raw MuJoCo mesh must be hidden. */
  rebuild(sceneId: string, metas: GeomMeta[]): Set<number> {
    this.clearFailureFx();
    this.clearProps();
    this.kind = detectSceneKind(sceneId, metas);
    const byName = new Map<string, GeomMeta>();
    for (const m of metas) if (m.name && !byName.has(m.name)) byName.set(m.name, m);
    this.metasByName = byName;
    const hidden = new Set<number>();
    const hide = (...names: string[]): void => {
      for (const n of names) {
        const m = byName.get(n);
        if (m) hidden.add(m.id);
      }
    };
    const table = byName.get('table');
    let t: Table = table
      ? {
          cx: table.pos?.[0] ?? DEFAULT_TABLE.cx,
          cy: table.pos?.[1] ?? DEFAULT_TABLE.cy,
          hx: table.size[0] || DEFAULT_TABLE.hx,
          hy: table.size[1] || DEFAULT_TABLE.hy,
        }
      : DEFAULT_TABLE;
    let mounts: Array<[number, number]> = [[0, 0]];
    if (this.kind === 'dual_cable') {
      // dual_cable's table is a 1.5 m ground plane: keep the standard bench and seat both arm bases on it
      if (!table || table.type === 0) t = DEFAULT_TABLE;
      mounts = this.dualArmMounts(metas);
    }
    this.buildWorkstation(t, mounts);
    hide('table');
    for (const m of metas) if (m.type === 0 || m.name === 'floor') hidden.add(m.id);

    const ctx = { byName, hide };
    if (this.kind === 'coffee') this.buildCoffee(ctx);
    else if (this.kind === 'pcb') this.buildPcb(ctx);
    else if (this.kind === 'screw') this.buildScrew(ctx);
    else if (this.kind === 'so101') this.buildSo101(ctx);
    else if (this.kind === 'assembly') this.buildAssembly(ctx);
    else if (this.kind === 'dual_cable') this.buildDualCable(ctx);
    if (this.paramPreview) {
      this.rebuildParamFx();
      this.updateParamFxVisibility();
    }
    return hidden;
  }

  hasDividerWall(): boolean {
    return this.metasByName.has('divider_wall');
  }

  private anchor(obj: THREE.Object3D, meta: GeomMeta | undefined, offset: THREE.Matrix4 | null = null): void {
    if (!meta) return;
    obj.matrixAutoUpdate = false;
    const p = meta.pos ?? [0, 0, 0];
    obj.matrix.makeTranslation(p[0], p[1], p[2]);
    if (offset) obj.matrix.multiply(offset);
    obj.matrixWorldNeedsUpdate = true;
    this.props.add(obj);
    this.anchors.push({ obj, geomId: meta.id, offset });
  }

  private clearProps(): void {
    this.props.clear();
    this.propBag.dispose();
    this.propBag = new ResourceBag();
    this.anchors = [];
    this.so101Wrist = null;
    this.brewBar = null;
    this.stream = null;
    this.steam = [];
    this.cupGeomId = -1;
    this.buttonHalo = null;
    this.targetRing = null;
    this.fixtureLed = null;
    this.fixtureHalo = null;
    this.screws = [];
    this.ioLeds = [];
    this.cables = [];
    this.socketAnchorObj = null;
    this.plugAnchorObj = null;
    this.plugGeomId = -1;
    this.harnessMateBlend = 0;
    this.brewOn = false;
    this.lastSimT = -1;
    this.cupTiltPivot = null;
    this.cupDeform = [];
    this.cupRim = null;
    this.cupLiquid = [];
    this.cupCrush = 0;
    this.cupCrushTarget = 0;
    this.cupTilt = 0;
    this.cupTiltTarget = 0;
    this.metasByName.clear();
    this.lastGeomPos = null;
    this.obstacleMats = [];
    this.binLiners.clear();
    this.pickupRect = null;
    this.clearParamFx();
  }

  private clearParamFx(): void {
    this.paramFx.clear();
    this.paramBag.dispose();
    this.paramBag = new ResourceBag();
    this.paramPreviewKey = '';
  }

  // ---------------------------------------------------------------- coffee kiosk

  private buildCoffee(ctx: { byName: Map<string, GeomMeta>; hide: (...n: string[]) => void }): void {
    const { byName, hide } = ctx;
    const b = this.propBag;
    const steel = b.mat(std(0xd3d8de, 0.88, 0.24, { map: this.brushedTexture() }));
    const obsidian = b.mat(std(0x15181d, 0.35, 0.5));
    const copper = b.mat(std(0xc77d4a, 0.92, 0.28));
    const chrome = b.mat(std(0xf1f4f7, 0.98, 0.06));
    const black = b.mat(std(0x0c0e11, 0.4, 0.45));
    const ceramic = b.mat(new THREE.MeshPhysicalMaterial({ color: 0xf8f6f1, roughness: 0.25, clearcoat: 0.8 }));

    // ---- espresso machine (body frame origin = espresso_machine (0.41, 0.10, 0))
    const column = byName.get('espresso_column');
    if (column) {
      hide('espresso_column', 'espresso_head', 'espresso_spout', 'drip_tray', 'brew_led');
      const p = column.pos ?? [0.41, 0.1, 0.12];
      this.machineOrigin.set(p[0], p[1], p[2] - 0.12);
      const m = new THREE.Group();
      // housing (column envelope x +-0.04, y +-0.065, z 0..0.24) gets its own material so collision flash won't tint btn_post/handle
      const colMat = b.mat(std(0x15181d, 0.35, 0.5, { emissive: new THREE.Color(0x000000), emissiveIntensity: 0 }));
      this.obstacleMats.push({
        name: 'espresso_column',
        geomId: column.id,
        fallbackPos: [p[0], p[1], p[2]],
        mat: colMat,
        baseColor: 0x15181d,
        baseEmissive: 0x000000,
        baseIntensity: 0,
      });
      m.add(mesh(b.geo(rbox(0.08, 0.124, 0.24, 0.008, 3)), colMat, 0, 0, 0.12));
      // beveled stainless side panels with vent louvers
      const panelGeo = b.geo(rbox(0.07, 0.004, 0.2, 0.0018, 2));
      const louverGeo = b.geo(rbox(0.04, 0.0016, 0.0035, 0.0007, 1));
      for (const s of [-1, 1]) {
        m.add(mesh(panelGeo, steel, 0.002, s * 0.0635, 0.115));
        for (let i = 0; i < 6; i++) m.add(mesh(louverGeo, black, 0.006, s * 0.0657, 0.04 + i * 0.011, false));
      }
      // copper trim strip
      m.add(mesh(b.geo(box(0.082, 0.126, 0.004)), copper, 0, 0, 0.212));
      // top cup-warming rail + mini ceramic cups
      m.add(mesh(b.geo(rbox(0.078, 0.12, 0.004, 0.0015)), steel, 0, 0, 0.242));
      const railGeo = b.geo(cylX(0.0016, 0.0016, 0.076, 10));
      for (const s of [-1, 1]) m.add(mesh(railGeo, chrome, 0, s * 0.058, 0.252, false));
      const postGeo = b.geo(cylZ(0.0016, 0.0016, 0.01, 8));
      for (const sx of [-1, 1]) for (const sy of [-1, 1]) m.add(mesh(postGeo, chrome, sx * 0.036, sy * 0.058, 0.247, false));
      const miniCup = b.geo(latheZ([[0.0001, 0], [0.008, 0], [0.0105, 0.004], [0.011, 0.014], [0.0098, 0.014], [0.0094, 0.004], [0.0001, 0.003]], 24));
      for (const [x, y] of [[-0.012, -0.03], [0.014, -0.004], [-0.01, 0.026]]) m.add(mesh(miniCup, ceramic, x, y, 0.244));
      // brewing hood (head envelope x -0.10..-0.01, y +-0.05, z 0.13..0.18)
      m.add(mesh(b.geo(rbox(0.09, 0.1, 0.05, 0.007, 3)), steel, -0.055, 0, 0.155));
      m.add(mesh(b.geo(box(0.002, 0.1, 0.004)), copper, -0.1, 0, 0.178, false));
      // analog boiler gauge + digital shot timer on the fascia facing the robot (x = -0.10)
      const gauge = new THREE.Group();
      gauge.add(mesh(b.geo(cylX(0.0125, 0.0125, 0.004, 32)), chrome, 0, 0, 0, false));
      const face = mesh(b.geo(new THREE.CircleGeometry(0.0105, 32)), b.mat(new THREE.MeshBasicMaterial({ map: this.dialTexture() })), -0.0021, 0, 0, false);
      face.rotation.set(0, -Math.PI / 2, -Math.PI / 2);
      gauge.add(face);
      gauge.position.set(-0.1, -0.026, 0.16);
      m.add(gauge);
      const timer = mesh(b.geo(rbox(0.004, 0.026, 0.013, 0.0012)), black, -0.1, 0.024, 0.16, false);
      m.add(timer);
      const timerFace = mesh(
        b.geo(new THREE.PlaneGeometry(0.022, 0.011)),
        b.mat(new THREE.MeshBasicMaterial({ map: this.timerTexture(), toneMapped: false })),
        -0.1022,
        0.024,
        0.16,
        false
      );
      timerFace.rotation.set(Math.PI / 2, -Math.PI / 2, 0);
      m.add(timerFace);
      // emissive brew light bar (io.brew_led)
      this.brewBar = b.mat(std(0x1a0b0b, 0.1, 0.3, { emissive: new THREE.Color(0xef4444), emissiveIntensity: 0.6 }));
      m.add(mesh(b.geo(rbox(0.003, 0.07, 0.004, 0.0012)), this.brewBar, -0.1005, 0, 0.137, false));
      // chrome E61 group head at (-0.055, 0, 0.155) dropping below the hood
      m.add(mesh(b.geo(cylZ(0.02, 0.023, 0.014, 40)), chrome, -0.06, 0, 0.124));
      m.add(mesh(b.geo(torusZ(0.022, 0.002, 40)), chrome, -0.06, 0, 0.131, false));
      // portafilter: basket + handle angled toward +Y (away from the -Y approach)
      m.add(mesh(b.geo(cylZ(0.022, 0.019, 0.01, 40)), chrome, -0.07, 0, 0.112));
      const handle = new THREE.Group();
      const arm = mesh(b.geo(new THREE.CylinderGeometry(0.0045, 0.006, 0.065, 16)), black, 0, 0.032, 0);
      handle.add(arm);
      handle.add(mesh(b.geo(new THREE.SphereGeometry(0.0062, 16, 12)), black, 0, 0.065, 0, false));
      handle.position.set(-0.07, 0.018, 0.112);
      handle.rotation.set(-0.18, 0, 0.28);
      m.add(handle);
      // twin spouts around (-0.080, 0, 0.122)
      const spoutGeo = b.geo(cylZ(0.0032, 0.0022, 0.008, 12));
      for (const y of [-0.0065, 0.0065]) m.add(mesh(spoutGeo, chrome, -0.08, y, 0.103, false));
      // extraction stream (scaled each frame)
      const streamMat = b.mat(
        new THREE.MeshStandardMaterial({ color: 0x8a4b14, emissive: new THREE.Color(0x5a2a06), emissiveIntensity: 0.6, transparent: true, opacity: 0.85, roughness: 0.2 })
      );
      this.stream = mesh(b.geo(cylZ(0.0016, 0.0012, 1, 10, true).translate(0, 0, -0.5)), streamMat, -0.08, 0, 0.099, false);
      this.stream.visible = false;
      m.add(this.stream);
      // slotted drip tray grate over the sump at (-0.10, 0, 0.004)
      m.add(mesh(b.geo(rbox(0.11, 0.12, 0.006, 0.002)), black, -0.1, 0, 0.003));
      const barGeo = b.geo(box(0.1, 0.004, 0.002));
      for (let i = 0; i < 11; i++) m.add(mesh(barGeo, steel, -0.1, -0.05 + i * 0.01, 0.007, false));
      m.add(mesh(b.geo(box(0.004, 0.116, 0.003)), steel, -0.153, 0, 0.0065, false));
      // steam sprites (rise from the cup under the group head while brewing)
      const steamMat = new THREE.SpriteMaterial({ map: this.glowTexture(), color: 0xe2e8f0, transparent: true, opacity: 0, depthWrite: false });
      for (let i = 0; i < 6; i++) {
        const sm = b.mat(steamMat.clone());
        const s = new THREE.Sprite(sm);
        s.scale.set(0.03, 0.03, 0.03);
        s.visible = false;
        m.add(s);
        this.steam.push(s);
      }
      steamMat.dispose();
      this.anchor(m, column, translation(0, 0, -0.12));
    }

    // ---- brew button console + dynamic cap
    const post = byName.get('btn_post');
    if (post) {
      hide('btn_post', 'btn_housing');
      const g = new THREE.Group();
      const alu = b.mat(std(0xb8c0c9, 0.86, 0.22, { map: this.brushedTexture() }));
      g.add(mesh(b.geo(rbox(0.06, 0.06, 0.08, 0.006, 3)), alu, 0, 0, 0.04));
      g.add(mesh(b.geo(rbox(0.05, 0.05, 0.016, 0.004, 2)), obsidian, 0, 0, 0.088));
      this.buttonHalo = b.mat(new THREE.MeshBasicMaterial({ color: 0x22d3ee, transparent: true, opacity: 0.9, toneMapped: false }));
      g.add(mesh(b.geo(new THREE.RingGeometry(0.021, 0.0235, 40)), this.buttonHalo, 0, 0, 0.0962, false));
      this.anchor(g, post, translation(0, 0, -0.04));
    }
    const cap = byName.get('brew_btn_cap');
    if (cap) {
      hide('brew_btn_cap');
      const g = new THREE.Group();
      const red = b.mat(new THREE.MeshPhysicalMaterial({ color: 0xd9381e, roughness: 0.18, clearcoat: 1, clearcoatRoughness: 0.05 }));
      g.add(mesh(b.geo(cylZ(0.019, 0.02, 0.01, 40)), red, 0, 0, -0.002));
      const dome = new THREE.SphereGeometry(0.0195, 32, 12, 0, Math.PI * 2, 0, Math.PI / 2);
      dome.rotateX(Math.PI / 2);
      dome.scale(1, 1, 0.3);
      g.add(mesh(b.geo(dome), red, 0, 0, 0.003));
      this.anchor(g, cap);
    }

    // ---- tapered paper cup (cup geom frame = cylinder centre, height 0.07)
    const cup = byName.get('cup');
    if (cup) {
      hide('cup', 'coffee_top');
      this.cupGeomId = cup.id;
      const g = new THREE.Group();
      // deformable cup lives in a tilt pivot under the anchor (crush deforms vertices, tip rotates the pivot)
      const pivot = new THREE.Group();
      pivot.name = 'cup_tilt_pivot';
      g.add(pivot);
      this.cupTiltPivot = pivot;
      const paper = b.mat(std(0xf7f5f0, 0, 0.62, { side: THREE.DoubleSide }));
      const hz = CUP_HZ;
      const rb = CUP_RB;
      const rt = CUP_RT;
      const r = (z: number): number => rb + ((z + hz) / (2 * hz)) * (rt - rb);
      const RINGS = 12;
      const RADIAL = 48;
      const outer: Array<[number, number]> = [[0.0001, -hz]];
      for (let i = 0; i < RINGS; i++) {
        const z = -hz + (i / (RINGS - 1)) * 2 * hz;
        outer.push([r(z), z]);
      }
      const inner: Array<[number, number]> = [];
      for (let i = RINGS - 1; i >= 0; i--) {
        const z = -hz + 0.002 + (i / (RINGS - 1)) * (2 * hz - 0.0025);
        inner.push([r(z) - 0.0012, z]);
      }
      inner.push([0.0001, -hz + 0.002]);
      const sleeve = b.mat(std(0xffffff, 0, 0.8, { map: this.sleeveTexture(), bumpMap: this.ribTexture(), bumpScale: 0.6 }));
      const z0 = -0.016;
      const z1 = 0.018;
      const sleeveGeo = new THREE.CylinderGeometry(r(z1) + 0.0012, r(z0) + 0.0012, z1 - z0, RADIAL, 10, true);
      sleeveGeo.rotateX(Math.PI / 2);
      sleeveGeo.translate(0, 0, (z0 + z1) / 2);
      const parts: Array<[THREE.BufferGeometry, THREE.Material, boolean]> = [
        [b.geo(latheZ(outer, RADIAL)), paper, true],
        [b.geo(latheZ(inner, RADIAL)), paper, false],
        [b.geo(sleeveGeo), sleeve, false],
      ];
      for (const [geo, m, shadow] of parts) {
        pivot.add(mesh(geo, m, 0, 0, 0, shadow));
        const pos = geo.getAttribute('position') as THREE.BufferAttribute;
        if (!geo.getAttribute('normal')) geo.computeVertexNormals();
        const nrm = geo.getAttribute('normal') as THREE.BufferAttribute;
        pos.setUsage(THREE.DynamicDrawUsage);
        nrm.setUsage(THREE.DynamicDrawUsage);
        this.cupDeform.push({ geo, base: Float32Array.from(pos.array as Float32Array), baseN: Float32Array.from(nrm.array as Float32Array) });
      }
      this.cupRim = mesh(b.geo(torusZ(rt, 0.0014, RADIAL)), paper, 0, 0, hz, false);
      pivot.add(this.cupRim);
      const coffee = b.mat(std(0x2b1408, 0, 0.25));
      const disc = mesh(b.geo(new THREE.CircleGeometry(rt - 0.0016, 40)), coffee, 0, 0, hz - 0.004, false);
      const crema = b.mat(std(0xc08a4e, 0, 0.4));
      const cremaRing = mesh(b.geo(new THREE.RingGeometry(0.008, 0.0215, 40)), crema, 0, 0, hz - 0.0038, false);
      pivot.add(disc, cremaRing);
      this.cupLiquid = [
        { obj: disc, z: hz - 0.004 },
        { obj: cremaRing, z: hz - 0.0038 },
      ];
      this.anchor(g, cup);
    }

    // ---- pickup mat with glowing target ring
    const pmat = byName.get('pickup_mat');
    if (pmat) {
      hide('pickup_mat');
      const sx = (pmat.size[0] || 0.065) * 2;
      const sy = (pmat.size[1] || 0.065) * 2;
      const pp = pmat.pos ?? [0.25, -0.16, 0.001];
      this.pickupRect = [pp[0], pp[1], sx / 2, sy / 2, pp[2] + 0.0005 + 0.0015];
      const g = new THREE.Group();
      const sil = b.mat(std(0x1e2733, 0, 0.75, { bumpMap: this.ribTexture(), bumpScale: 0.5 }));
      g.add(mesh(b.geo(rbox(sx, sy, 0.003, 0.0012)), sil, 0, 0, 0.0005));
      this.targetRing = b.mat(new THREE.MeshBasicMaterial({ color: 0x22d3ee, transparent: true, opacity: 0.85, toneMapped: false, side: THREE.DoubleSide }));
      // target rings centred where the served upright cup lands (world ~(0.274, -0.145)); outer edge stays
      // inside the ±0.065 mat with ~3 mm margin (0.024 + 0.038 = 0.062 <= 0.065)
      g.add(mesh(b.geo(new THREE.RingGeometry(0.028, 0.0315, 48)), this.targetRing, 0.024, 0.015, 0.0022, false));
      g.add(mesh(b.geo(new THREE.RingGeometry(0.0365, 0.038, 48)), this.targetRing, 0.024, 0.015, 0.0022, false));
      this.anchor(g, pmat);
    }

    // ---- fluted metallic coffee pod
    const pod = byName.get('pod');
    if (pod) {
      hide('pod');
      const R = pod.size[0] || 0.016;
      const hh = pod.size[1] || 0.015;
      const lathe = latheZ([[0.0001, -hh], [R * 0.78, -hh], [R * 0.95, hh * 0.7], [R * 1.02, hh * 0.78], [R * 1.02, hh], [0.0001, hh]], 48);
      const pos = lathe.getAttribute('position');
      for (let i = 0; i < pos.count; i++) {
        const x = pos.getX(i);
        const y = pos.getY(i);
        const z = pos.getZ(i);
        if (z > hh * 0.75) continue;
        const k = 1 + 0.045 * Math.cos(16 * Math.atan2(y, x));
        pos.setXYZ(i, x * k, y * k, z);
      }
      lathe.computeVertexNormals();
      const g = new THREE.Group();
      g.add(mesh(b.geo(lathe), b.mat(std(0xa0522d, 0.9, 0.3))));
      g.add(mesh(b.geo(new THREE.CircleGeometry(R * 0.98, 40)), b.mat(std(0xd8dde3, 0.95, 0.2)), 0, 0, hh + 0.0002, false));
      this.anchor(g, pod);
    }

    this.buildSharedCellObstacles(ctx);
  }

  /** Builds shared CAD obstacle props (`divider_wall`, `aoi_column`, `shuttle_housing`, `shuttle_arm`) for any cell. */
  private buildSharedCellObstacles(ctx: { byName: Map<string, GeomMeta>; hide: (...n: string[]) => void }): void {
    const { byName, hide } = ctx;
    const wall = byName.get('divider_wall');
    const aoiCol = byName.get('aoi_column');
    const aoiHead = byName.get('aoi_scanner_head');
    const shuttleHousing = byName.get('shuttle_housing');
    const shuttleArm = byName.get('shuttle_arm');
    if (!wall && !aoiCol && !shuttleHousing && !shuttleArm) return;

    const b = this.propBag;
    const alu = b.mat(std(0xbfc6ce, 0.86, 0.24, { map: this.brushedTexture() }));
    const anodDark = b.mat(std(0x2c333d, 0.72, 0.3));

    if (wall) {
      hide('divider_wall');
      const [hx, hy, hz] = [wall.size[0] || 0.075, wall.size[1] || 0.005, wall.size[2] || 0.025];
      const g = new THREE.Group();
      const railH = 0.008;
      const stanH = Math.max(0.004, hz * 2 - railH);
      const paneH = Math.max(0.002, hz * 2 - railH - 0.005);
      g.add(mesh(b.geo(rbox(hx * 2, hy * 2, railH, 0.0015)), alu, 0, 0, -hz + railH / 2));
      const stanGeo = b.geo(rbox(0.008, hy * 2, stanH, 0.0012));
      for (const x of [-hx + 0.004, 0, hx - 0.004]) g.add(mesh(stanGeo, anodDark, x, 0, railH / 2));
      const pc = b.mat(new THREE.MeshPhysicalMaterial({ color: 0x9fd4ff, roughness: 0.08, transparent: true, opacity: 0.32, clearcoat: 1, depthWrite: false, emissive: new THREE.Color(0x000000), emissiveIntensity: 0 }));
      const wp = wall.pos ?? [0, 0, 0];
      this.obstacleMats.push({
        name: 'divider_wall',
        geomId: wall.id,
        fallbackPos: [wp[0], wp[1], wp[2]],
        mat: pc,
        baseColor: 0x9fd4ff,
        baseEmissive: 0x000000,
        baseIntensity: 0,
      });
      g.add(mesh(b.geo(box(Math.max(0.004, hx * 2 - 0.016), hy * 1.2, paneH)), pc, 0, 0, railH / 2 - 0.0025, false));
      const stripe = b.mat(std(0xffffff, 0.1, 0.5, { map: this.stripeTexture() }));
      g.add(mesh(b.geo(box(hx * 2, hy * 2 + 0.0004, 0.005)), stripe, 0, 0, hz - 0.0025, false));
      this.anchor(g, wall);
    }

    if (aoiCol) {
      hide('aoi_column', 'aoi_scanner_head');
      const [hx, hy, hz] = [aoiCol.size[0] || 0.022, aoiCol.size[1] || 0.015, aoiCol.size[2] || 0.075];
      const cp = aoiCol.pos ?? [0.266, -0.065, 0.075];
      const g = new THREE.Group();
      // Brushed metal base plate + hazard collar
      g.add(mesh(b.geo(rbox(hx * 2.35, hy * 2.4, 0.006, 0.0015)), alu, 0, 0, -hz + 0.003));
      const hazard = b.mat(std(0xffffff, 0.12, 0.48, { map: this.stripeTexture() }));
      g.add(mesh(b.geo(box(hx * 2.08, hy * 2.08, 0.012)), hazard, 0, 0, -hz + 0.006, false));
      const mastMat = b.mat(
        std(0x28303c, 0.72, 0.3, { emissive: new THREE.Color(0x000000), emissiveIntensity: 0 })
      );
      this.obstacleMats.push({
        name: 'aoi_column',
        geomId: aoiCol.id,
        fallbackPos: [cp[0], cp[1], cp[2]],
        mat: mastMat,
        baseColor: 0x28303c,
        baseEmissive: 0x000000,
        baseIntensity: 0,
      });
      g.add(mesh(b.geo(rbox(hx * 1.85, hy * 1.85, hz * 2 - 0.014, 0.002)), mastMat, 0, 0, 0.005));
      g.add(mesh(b.geo(box(0.003, hy * 1.95, hz * 1.85)), alu, hx * 0.92, 0, 0.004, false));
      g.add(mesh(b.geo(box(0.003, hy * 1.95, hz * 1.85)), alu, -hx * 0.92, 0, 0.004, false));

      const hp = aoiHead?.pos ?? [cp[0] - 0.008, cp[1], cp[2] + hz - 0.004];
      const [hhx, hhy, hhz] = [
        aoiHead?.size[0] || 0.026,
        aoiHead?.size[1] || 0.018,
        aoiHead?.size[2] || 0.009,
      ];
      const headGroup = new THREE.Group();
      headGroup.position.set(hp[0] - cp[0], hp[1] - cp[1], hp[2] - cp[2]);
      headGroup.rotation.y = -0.22;
      headGroup.add(mesh(b.geo(rbox(hhx * 2, hhy * 2, hhz * 2, 0.0025)), alu, 0, 0, 0));
      headGroup.add(mesh(b.geo(rbox(hhx * 1.6, hhy * 1.75, 0.004, 0.001)), anodDark, 0, 0, hhz + 0.001, false));
      const lensMat = b.mat(
        new THREE.MeshPhysicalMaterial({
          color: 0x0ea5e9,
          roughness: 0.08,
          metalness: 0.1,
          clearcoat: 1,
          emissive: new THREE.Color(0x0284c7),
          emissiveIntensity: 0.45,
        })
      );
      headGroup.add(mesh(b.geo(rbox(0.014, hhy * 1.15, 0.003, 0.0008)), lensMat, -hhx * 0.45, 0, -hhz - 0.0005, false));
      const fanGeo = b.geo(new THREE.BufferGeometry());
      fanGeo.setAttribute(
        'position',
        new THREE.Float32BufferAttribute(
          [
            -hhx * 0.45, 0, -hhz - 0.001,
            -0.055, -0.042, -0.105,
            -0.055, 0.042, -0.105,
          ],
          3
        )
      );
      const fan = new THREE.Mesh(
        fanGeo,
        b.mat(
          new THREE.MeshBasicMaterial({
            color: 0xef4444,
            transparent: true,
            opacity: 0.24,
            side: THREE.DoubleSide,
            depthWrite: false,
            toneMapped: false,
          })
        )
      );
      fan.renderOrder = 16;
      headGroup.add(fan);
      g.add(headGroup);
      this.anchor(g, aoiCol);
    }

    if (shuttleHousing) {
      hide('shuttle_housing');
      const [hx, hy, hz] = [
        shuttleHousing.size[0] || 0.022,
        shuttleHousing.size[1] || 0.02,
        shuttleHousing.size[2] || 0.052,
      ];
      const g = new THREE.Group();
      g.add(mesh(b.geo(rbox(hx * 2, hy * 2, hz * 2 - 0.006, 0.0025)), anodDark, 0, 0, -0.002));
      g.add(mesh(b.geo(rbox(hx * 2.1, hy * 2.1, 0.007, 0.0015)), alu, 0, 0, hz - 0.0035));
      g.add(mesh(b.geo(rbox(hx * 2.3, hy * 2.3, 0.005, 0.0012)), alu, 0, 0, -hz + 0.0025));
      const fittingBlue = b.mat(std(0x0284c7, 0.25, 0.35));
      const brass = b.mat(std(0xd4a548, 0.9, 0.24));
      for (const yOff of [-0.008, 0.008]) {
        g.add(mesh(b.geo(cylX(0.0035, 0.0035, 0.006, 14)), brass, -hx - 0.003, yOff, hz * 0.45, false));
        g.add(mesh(b.geo(cylX(0.004, 0.004, 0.005, 14)), fittingBlue, -hx - 0.0075, yOff, hz * 0.45, false));
      }
      const statusLed = b.mat(
        std(0x10b981, 0.2, 0.3, { emissive: new THREE.Color(0x10b981), emissiveIntensity: 1.4 })
      );
      g.add(mesh(b.geo(new THREE.SphereGeometry(0.0028, 12, 10)), statusLed, -hx * 0.45, 0, hz + 0.001, false));
      this.anchor(g, shuttleHousing);
    }

    if (shuttleArm) {
      hide('shuttle_arm');
      const [hx, hy, hz] = [
        shuttleArm.size[0] || 0.018,
        shuttleArm.size[1] || 0.014,
        shuttleArm.size[2] || 0.012,
      ];
      const sp = shuttleArm.pos ?? [0.14, -0.025, 0.102];
      const g = new THREE.Group();
      g.add(mesh(b.geo(rbox(hx * 1.85, hy * 1.9, hz * 1.85, 0.002)), alu, -0.0015, 0, 0));
      const chrome = b.mat(std(0xe2e8f0, 0.95, 0.14));
      const rodGeo = b.geo(cylX(0.0025, 0.0025, 0.048, 12));
      for (const yOff of [-hy * 0.65, hy * 0.65]) {
        g.add(mesh(rodGeo, chrome, -0.022, yOff, 0, false));
      }
      const bumperMat = b.mat(
        std(0xf59e0b, 0.18, 0.45, {
          map: this.stripeTexture(),
          emissive: new THREE.Color(0x000000),
          emissiveIntensity: 0,
        })
      );
      this.obstacleMats.push({
        name: 'shuttle_arm',
        geomId: shuttleArm.id,
        fallbackPos: [sp[0], sp[1], sp[2]],
        mat: bumperMat,
        baseColor: 0xf59e0b,
        baseEmissive: 0x000000,
        baseIntensity: 0,
      });
      g.add(mesh(b.geo(rbox(0.006, hy * 2.02, hz * 2.02, 0.0012)), bumperMat, hx - 0.0025, 0, 0));
      this.anchor(g, shuttleArm);
    }
  }

  // ---------------------------------------------------------------- PCB cells

  private buildPcb(ctx: { byName: Map<string, GeomMeta>; hide: (...n: string[]) => void }): void {
    const { byName, hide } = ctx;
    const b = this.propBag;
    const esdBlack = b.mat(std(0x1c2129, 0.05, 0.7, { bumpMap: this.ribTexture(), bumpScale: 0.4 }));
    const alu = b.mat(std(0xbfc6ce, 0.86, 0.24, { map: this.brushedTexture() }));
    const anodDark = b.mat(std(0x2c333d, 0.72, 0.3));

    const pcb = byName.get('pcb');
    if (pcb) {
      hide('pcb', 'pcb_connector');
      const [hx, hy, hz] = [pcb.size[0] || 0.03, pcb.size[1] || 0.022, pcb.size[2] || 0.003];
      const g = new THREE.Group();
      const edge = b.mat(std(0x0f5f25, 0.1, 0.45));
      const top = b.mat(std(0xffffff, 0.15, 0.38, { map: this.pcbTexture() }));
      const mats = [edge, edge, edge, edge, top, edge];
      g.add(new THREE.Mesh(b.geo(box(hx * 2, hy * 2, hz * 2)), mats));
      const ic = b.mat(std(0x15171a, 0.2, 0.5));
      g.add(mesh(b.geo(rbox(0.013, 0.013, 0.0016, 0.0005)), ic, -0.002, 0.0, hz + 0.0008, false));
      g.add(mesh(b.geo(rbox(0.008, 0.005, 0.0012, 0.0004)), ic, -0.018, 0.01, hz + 0.0006, false));
      const gold = b.mat(std(0xe8c35a, 1, 0.22));
      for (let i = 0; i < 6; i++) g.add(mesh(b.geo(box(0.004, 0.0035, 0.0003)), gold, hx - 0.002, -0.0125 + i * 0.005, hz + 0.0002, false));
      this.anchor(g, pcb);
    }

    const fbase = byName.get('fixture_base');
    if (fbase) {
      const led = byName.get('test_pass_led') || byName.get('fixture_led');
      const pad = byName.get('fixture_pad');
      hide('fixture_base', 'fixture_pad', 'test_pass_led', 'fixture_led');
      const [hx, hy, hz] = [fbase.size[0], fbase.size[1], fbase.size[2]];
      const bp = fbase.pos ?? [0, 0, 0];
      const g = new THREE.Group();
      const fbaseMat = b.mat(std(0x2c333d, 0.72, 0.3, { emissive: new THREE.Color(0x000000), emissiveIntensity: 0 }));
      this.obstacleMats.push({
        name: 'fixture_base',
        geomId: fbase.id,
        fallbackPos: [bp[0], bp[1], bp[2]],
        mat: fbaseMat,
        baseColor: 0x2c333d,
        baseEmissive: 0x000000,
        baseIntensity: 0,
      });
      g.add(mesh(b.geo(rbox(hx * 2, hy * 2, hz * 2, 0.003, 3)), fbaseMat, 0, 0, 0));
      g.add(mesh(b.geo(box(hx * 2 - 0.012, hy * 2 - 0.012, 0.0008)), alu, 0, 0, hz + 0.0003, false));
      if (pad) {
        const pp = pad.pos ?? bp;
        const nest = b.mat(std(0x38bdf8, 0.05, 0.6));
        g.add(mesh(b.geo(rbox(pad.size[0] * 2, pad.size[1] * 2, 0.0016, 0.0006)), nest, pp[0] - bp[0], pp[1] - bp[1], pp[2] - bp[2] + 0.0003, false));
        const brass = b.mat(std(0xd4a548, 0.92, 0.22));
        const pin = b.geo(latheZ([[0.0018, 0], [0.0018, 0.004], [0.0008, 0.0055], [0.0001, 0.0056]], 16));
        for (const sx of [-1, 1]) for (const sy of [-1, 1]) {
          g.add(mesh(pin, brass, pp[0] - bp[0] + sx * (pad.size[0] + 0.004), pp[1] - bp[1] + sy * (pad.size[1] + 0.004), hz, false));
        }
      }
      if (led) {
        const lp = led.pos ?? bp;
        const lx = lp[0] - bp[0];
        const ly = lp[1] - bp[1];
        this.fixtureLed = b.mat(std(0x220909, 0.1, 0.3, { emissive: new THREE.Color(0xef4444), emissiveIntensity: 0.05 }));
        g.add(mesh(b.geo(cylZ(0.0055, 0.0065, 0.004, 24)), anodDark, lx, ly, hz + 0.002, false));
        g.add(mesh(b.geo(new THREE.SphereGeometry(0.0055, 20, 12, 0, Math.PI * 2, 0, Math.PI / 2).rotateX(Math.PI / 2)), this.fixtureLed, lx, ly, hz + 0.004, false));
        this.fixtureHalo = b.mat(new THREE.MeshBasicMaterial({ color: 0xef4444, transparent: true, opacity: 0, toneMapped: false, depthWrite: false, blending: THREE.AdditiveBlending }));
        g.add(mesh(b.geo(new THREE.RingGeometry(0.006, 0.012, 32)), this.fixtureHalo, lx, ly, hz + 0.0045, false));
      }
      this.anchor(g, fbase);
    }

    const tray = byName.get('infeed_tray');
    if (tray) {
      hide('infeed_tray');
      this.anchor(this.ribbedTray(tray, esdBlack, alu), tray);
    }

    this.buildSharedCellObstacles(ctx);
    this.styleGenericBins(ctx, esdBlack);
  }

  private ribbedTray(meta: GeomMeta, base: THREE.Material, rimMat: THREE.Material): THREE.Group {
    const b = this.propBag;
    const [hx, hy, hz] = [meta.size[0], meta.size[1], meta.size[2]];
    const g = new THREE.Group();
    g.add(mesh(b.geo(rbox(hx * 2, hy * 2, hz * 2, Math.min(0.003, hz * 0.9))), base, 0, 0, 0));
    const rimH = 0.003;
    for (const s of [-1, 1]) {
      g.add(mesh(b.geo(box(hx * 2, 0.003, rimH)), rimMat, 0, s * (hy - 0.0015), hz + rimH / 2 - 0.0005, false));
      g.add(mesh(b.geo(box(0.003, hy * 2, rimH)), rimMat, s * (hx - 0.0015), 0, hz + rimH / 2 - 0.0005, false));
    }
    return g;
  }

  /** Bins / walls / liners: same physical dims, upgraded materials. */
  private styleGenericBins(ctx: { byName: Map<string, GeomMeta>; hide: (...n: string[]) => void }, esd: THREE.Material): void {
    const b = this.propBag;
    const wallMat = b.mat(std(0x2d3540, 0.3, 0.45));
    const redLiner = b.mat(std(0xb91c1c, 0.05, 0.62, { bumpMap: this.ribTexture(), bumpScale: 0.6 }));
    const alu = b.mat(std(0xbfc6ce, 0.86, 0.24, { map: this.brushedTexture() }));
    for (const [name, meta] of ctx.byName) {
      let mat: THREE.Material | null = null;
      if (/^(outfeed|ng|bin)_(bottom|floor)$/.test(name)) mat = esd;
      else if (/_wall_[nsew]$/.test(name)) mat = wallMat;
      else if ((name === 'outfeed_mat' || name === 'bin_mat') && meta.type === 6) {
        // Each PASS/target bin liner gets its own material so contamination alarms can flash it alone
        const linerMat = b.mat(std(0x15803d, 0.05, 0.62, { bumpMap: this.ribTexture(), bumpScale: 0.6, emissive: new THREE.Color(0x000000), emissiveIntensity: 0 }));
        this.binLiners.set(name, { mat: linerMat, baseHex: 0x15803d });
        mat = linerMat;
      } else if (name === 'ng_mat') mat = redLiner;
      else if (name === 'bin_divider') mat = alu;
      if (!mat || meta.type !== 6) continue;
      ctx.hide(name);
      const [hx, hy, hz] = [meta.size[0], meta.size[1], meta.size[2]];
      const g = new THREE.Group();
      g.add(mesh(b.geo(rbox(hx * 2, hy * 2, hz * 2, Math.min(0.0025, hz * 0.9))), mat, 0, 0, 0, hz > 0.002));
      this.anchor(g, meta);
    }
  }

  // ---------------------------------------------------------------- screw cell

  private buildScrew(ctx: { byName: Map<string, GeomMeta>; hide: (...n: string[]) => void }): void {
    const { byName, hide } = ctx;
    const b = this.propBag;
    const alu = b.mat(std(0xc9d0d8, 0.86, 0.22, { map: this.brushedTexture() }));
    const pocket = b.mat(std(0x5d6672, 0.75, 0.32));
    const brass = b.mat(std(0xd4a548, 0.92, 0.22));
    const base = byName.get('carrier_base');
    if (base) {
      hide('carrier_base', 'carrier_recess', 'receptacle1', 'receptacle2');
      const [hx, hy, hz] = [base.size[0], base.size[1], base.size[2]];
      const bp = base.pos ?? [0, 0, 0];
      const g = new THREE.Group();
      g.add(mesh(b.geo(rbox(hx * 2, hy * 2, hz * 2, 0.003, 3)), alu, 0, 0, 0));
      const rec = byName.get('carrier_recess');
      if (rec) {
        const rp = rec.pos ?? bp;
        g.add(mesh(b.geo(rbox(rec.size[0] * 2, rec.size[1] * 2, 0.0012, 0.0012)), pocket, rp[0] - bp[0], rp[1] - bp[1], hz - 0.0004, false));
      }
      for (const n of ['receptacle1', 'receptacle2']) {
        const r = byName.get(n);
        if (!r) continue;
        const rp = r.pos ?? bp;
        g.add(mesh(b.geo(cylZ(r.size[0], r.size[0], 0.0012, 24)), brass, rp[0] - bp[0], rp[1] - bp[1], hz + 0.0004, false));
      }
      // fixture dowels at the carrier corners
      const dowel = b.geo(cylZ(0.0025, 0.0025, 0.005, 16));
      for (const sx of [-1, 1]) for (const sy of [-1, 1]) g.add(mesh(dowel, brass, sx * (hx - 0.006), sy * (hy - 0.006), hz + 0.0025, false));
      this.anchor(g, base);
    }
    const blackOxide = b.mat(std(0x1b1d21, 0.8, 0.3));
    const recessMat = b.mat(std(0x050506, 0.3, 0.7));
    for (const i of [1, 2]) {
      const head = byName.get(`screw${i}_head`);
      const led = byName.get(`screw${i}_led`);
      if (head) {
        hide(`screw${i}_head`);
        const R = head.size[0] || 0.0035;
        const H = head.size[1] || 0.003;
        const g = new THREE.Group();
        g.add(mesh(b.geo(latheZ([[0.0001, -H], [R, -H], [R, H * 0.6], [R * 0.85, H], [0.0001, H]], 32)), blackOxide));
        g.add(mesh(b.geo(cylZ(0.0013, 0.0013, 0.0016, 6)), recessMat, 0, 0, H - 0.0006, false));
        g.add(mesh(b.geo(cylZ(0.0015, 0.0015, 0.008, 12)), blackOxide, 0, 0, -H - 0.004, false));
        this.anchor(g, head);
      }
      if (led) {
        hide(`screw${i}_led`);
        const g = new THREE.Group();
        const ledMat = b.mat(std(0x220909, 0.1, 0.3, { emissive: new THREE.Color(0xef4444), emissiveIntensity: 0.05 }));
        const halo = b.mat(new THREE.MeshBasicMaterial({ color: 0xef4444, transparent: true, opacity: 0, toneMapped: false, depthWrite: false, blending: THREE.AdditiveBlending }));
        const r = led.size[0] || 0.004;
        g.add(mesh(b.geo(new THREE.SphereGeometry(r, 20, 12, 0, Math.PI * 2, 0, Math.PI / 2).rotateX(Math.PI / 2)), ledMat, 0, 0, -r * 0.5, false));
        g.add(mesh(b.geo(new THREE.RingGeometry(r * 1.2, r * 2.6, 32)), halo, 0, 0, -r * 0.45, false));
        this.anchor(g, led);
        const hp = head?.pos ?? led.pos ?? [0, 0, 0];
        this.screws.push({ headId: head ? head.id : -1, xy: [hp[0], hp[1]], z0: null, done: false, led: ledMat, halo, active: false });
      }
    }
    const guard = byName.get('screw_guard');
    if (guard) {
      hide('screw_guard');
      const [hx, hy, hz] = [guard.size[0], guard.size[1], guard.size[2]];
      const g = new THREE.Group();
      const frame = b.mat(std(0x2a3038, 0.75, 0.3));
      const f = 0.006;
      for (const s of [-1, 1]) {
        g.add(mesh(b.geo(rbox(hx * 2 + 0.002, f, hz * 2, 0.0015)), frame, 0, s * (hy - f / 2), 0));
        g.add(mesh(b.geo(rbox(hx * 2 + 0.002, hy * 2, f, 0.0015)), frame, 0, 0, s * (hz - f / 2)));
      }
      const pane = b.mat(new THREE.MeshPhysicalMaterial({ color: 0xf97316, roughness: 0.12, transparent: true, opacity: 0.45, clearcoat: 1, depthWrite: false, emissive: new THREE.Color(0x000000), emissiveIntensity: 0 }));
      const gp = guard.pos ?? [0, 0, 0];
      this.obstacleMats.push({
        name: 'screw_guard',
        geomId: guard.id,
        fallbackPos: [gp[0], gp[1], gp[2]],
        mat: pane,
        baseColor: 0xf97316,
        baseEmissive: 0x000000,
        baseIntensity: 0,
      });
      g.add(mesh(b.geo(box(hx * 0.8, hy * 2 - 2 * f, hz * 2 - 2 * f)), pane, 0, 0, 0, false));
      this.anchor(g, guard);
    }
    this.buildSharedCellObstacles(ctx);
  }

  // ---------------------------------------------------------------- SO-ARM101 sorting

  private buildSo101(ctx: { byName: Map<string, GeomMeta>; hide: (...n: string[]) => void }): void {
    const { byName, hide } = ctx;
    const b = this.propBag;
    const esd = b.mat(std(0x1f2630, 0.05, 0.7, { bumpMap: this.ribTexture(), bumpScale: 0.4 }));
    const alu = b.mat(std(0xbfc6ce, 0.86, 0.24, { map: this.brushedTexture() }));
    const tray = byName.get('feeder_tray');
    if (tray) {
      hide('feeder_tray');
      this.anchor(this.ribbedTray(tray, esd, alu), tray);
    }
    const cube = byName.get('cube');
    if (cube) {
      hide('cube');
      const s = (cube.size[0] || 0.015) * 2;
      const g = new THREE.Group();
      g.add(mesh(b.geo(rbox(s, s, s, 0.0018, 3)), b.mat(std(0xe0482a, 0.62, 0.32))));
      this.anchor(g, cube);
    }
    // wrist reCamera on the SO-ARM101 wrist roll follower (geom frame: +X arm left, +Y dorsal, +Z up)
    const wrist = byName.get('wrist_roll_follower_so101_v1');
    if (wrist) {
      const g = new THREE.Group();
      g.name = 'so101_wrist_recamera';
      this.so101Wrist = g;
      this.fillSo101Wrist();
      this.anchor(g, wrist);
    }
    this.buildSharedCellObstacles(ctx);
    this.styleGenericBins(ctx, esd);
  }

  /** Tool CAD (tools.bin) loaded: swaps the SO-101 wrist camera from the procedural fallback to the CAD build. */
  setToolAssets(tools: ToolAssets | null): void {
    if (tools === this.toolAssets) return;
    this.toolAssets = tools;
    if (this.kind === 'so101' && this.so101Wrist) this.fillSo101Wrist();
    this.refreshParamFx();
  }

  /** Supplies the live wrist reCamera 2002w pose in MuJoCo root space (e.g. from B601RobotVisual). */
  setWristCameraPoseGetter(getter: (() => WristCameraPose | null) | null): void {
    this.wristCamPoseGetter = getter;
  }

  /** Rebuilds spatial parameter previews if the robot visual or camera pose changed. */
  refreshParamFx(): void {
    if (!this.paramPreview) return;
    this.rebuildParamFx();
    this.updateParamFxVisibility();
  }

  /** (Re)fills the anchored SO-101 wrist group (wrist_roll_follower_so101_v1 geom frame). */
  private fillSo101Wrist(): void {
    const g = this.so101Wrist;
    if (!g) return;
    g.clear();
    const b = this.propBag;
    const tools = this.toolAssets;
    const seatGeo = tools?.parts.get('so101_recamera_mount_seat');
    if (tools && seatGeo) {
      // CAD 34.9°-tilted one-piece seat (authored in the geom frame) + 1:1 CAD reCamera at its pose
      const seat = new THREE.Mesh(seatGeo, b.mat(std(0x1d222a, 0.16, 0.58)));
      seat.name = 'so101_recamera_mount_seat';
      seat.castShadow = true;
      seat.receiveShadow = true;
      g.add(seat);
      const cam = buildAuthenticReCameraUnit(tools, b);
      const pose = tools.poses.so101_cam_in_wrist_geom;
      cam.position.set(...pose.position);
      cam.quaternion.set(...pose.quaternion).normalize();
      g.add(cam);
      return;
    }
    // procedural fallback until tools.bin is decoded
    const bracket = b.mat(std(0x15181d, 0.35, 0.6));
    g.add(mesh(b.geo(rbox(0.012, 0.018, 0.012, 0.0015)), bracket, 0.014, -0.017, 0.052));
    g.add(mesh(b.geo(rbox(0.012, 0.003, 0.022, 0.001)), bracket, 0.014, -0.0255, 0.05));
    const cam = buildReCameraUnit(b, { scale: 0.78 });
    const d = new THREE.Vector3(0, 0.35, -0.94).normalize();
    const up = new THREE.Vector3(0, -0.94, -0.35).normalize();
    cam.quaternion.setFromRotationMatrix(new THREE.Matrix4().makeBasis(d, new THREE.Vector3().crossVectors(up, d), up));
    cam.position.set(0.014, -0.038, 0.056);
    g.add(cam);
  }

  // ---------------------------------------------------------------- L8 / L9 shared helpers

  /** Dual-arm base XY from the arm base geoms when present, else the MJCF frame offsets (+-DUAL_BASE_Y). */
  private dualArmMounts(metas: GeomMeta[]): Array<[number, number]> {
    const find = (side: 'L' | 'R'): [number, number] => {
      const m = metas.find((g) => (g.bodyName === `${side}_base_link` || g.bodyName === `${side}_link1`) && g.pos);
      if (m && m.pos && Math.abs(m.pos[0]) < 0.05 && Math.abs(m.pos[1]) > 0.05) return [m.pos[0], m.pos[1]];
      return [0, side === 'L' ? DUAL_BASE_Y : -DUAL_BASE_Y];
    };
    return [find('L'), find('R')];
  }

  /** World-XY offset of `m` from `ref` (static, axis-aligned fixtures only: used for silkscreen layout). */
  private static relXY(ref: GeomMeta, m: GeomMeta | undefined): [number, number] | null {
    if (!m || !m.pos || !ref.pos) return null;
    return [m.pos[0] - ref.pos[0], m.pos[1] - ref.pos[1]];
  }

  /**
   * Canvas print for a rectangle of half extents (hx, hy) in geom-local metres. `P` maps local XY to canvas px
   * (+X -> canvas right, +Y -> canvas up), `s` is px per metre. Owned by the per-scene prop bag.
   */
  private silkTexture(
    hx: number,
    hy: number,
    draw: (c: CanvasRenderingContext2D, P: (x: number, y: number) => [number, number], s: number, w: number, h: number) => void,
    res = 1024
  ): THREE.Texture {
    const s = res / (2 * Math.max(hx, hy));
    const w = Math.max(64, Math.round(2 * hx * s));
    const h = Math.max(64, Math.round(2 * hy * s));
    return this.propBag.tex(
      canvasTexture(w, h, (c) => {
        const P = (x: number, y: number): [number, number] => [w / 2 + x * s, h / 2 - y * s];
        draw(c, P, s, w, h);
      })
    );
  }

  /** Text whose baseline runs along local +Y (reads left-to-right for an operator standing on the +X side). */
  private static silkLabel(
    c: CanvasRenderingContext2D,
    P: (x: number, y: number) => [number, number],
    x: number,
    y: number,
    text: string,
    px: number,
    color: string,
    weight = 700
  ): void {
    const [u, v] = P(x, y);
    c.save();
    c.translate(u, v);
    c.rotate(-Math.PI / 2);
    c.fillStyle = color;
    c.font = `${weight} ${Math.max(6, Math.round(px))}px ui-monospace, Menlo, monospace`;
    c.textAlign = 'center';
    c.textBaseline = 'middle';
    c.fillText(text, 0, 0);
    c.restore();
  }

  /** Corner-bracket outline around a local rectangle (silkscreen placement mark). */
  private static silkBrackets(
    c: CanvasRenderingContext2D,
    P: (x: number, y: number) => [number, number],
    x: number,
    y: number,
    hx: number,
    hy: number,
    arm: number
  ): void {
    for (const sx of [-1, 1]) {
      for (const sy of [-1, 1]) {
        const [u0, v0] = P(x + sx * hx, y + sy * hy - sy * arm);
        const [u1, v1] = P(x + sx * hx, y + sy * hy);
        const [u2, v2] = P(x + sx * hx - sx * arm, y + sy * hy);
        c.beginPath();
        c.moveTo(u0, v0);
        c.lineTo(u1, v1);
        c.lineTo(u2, v2);
        c.stroke();
      }
    }
  }

  /** ESD mat base print: dissipative speckle, 10 mm grid, optional hazard band around the edge, corner fiducials. */
  private static drawEsdBase(c: CanvasRenderingContext2D, w: number, h: number, s: number, hazardBand: boolean): void {
    const g = c.createLinearGradient(0, 0, w, h);
    g.addColorStop(0, '#1e2a36');
    g.addColorStop(1, '#18222d');
    c.fillStyle = g;
    c.fillRect(0, 0, w, h);
    for (let i = 0; i < (w * h) / 90; i++) {
      c.fillStyle = `rgba(255,255,255,${Math.random() * 0.03})`;
      c.fillRect(Math.random() * w, Math.random() * h, 1.4, 1.4);
    }
    const step = 0.01 * s;
    for (let k = 0, x = 0; x <= w; k++, x += step) {
      c.strokeStyle = k % 5 === 0 ? 'rgba(148,190,225,0.16)' : 'rgba(148,190,225,0.07)';
      c.lineWidth = k % 5 === 0 ? 1.6 : 1;
      c.beginPath();
      c.moveTo(x, 0);
      c.lineTo(x, h);
      c.stroke();
    }
    for (let k = 0, y = h; y >= 0; k++, y -= step) {
      c.strokeStyle = k % 5 === 0 ? 'rgba(148,190,225,0.16)' : 'rgba(148,190,225,0.07)';
      c.lineWidth = k % 5 === 0 ? 1.6 : 1;
      c.beginPath();
      c.moveTo(0, y);
      c.lineTo(w, y);
      c.stroke();
    }
    if (hazardBand) {
      const band = Math.round(0.008 * s);
      c.save();
      c.beginPath();
      c.rect(0, 0, w, h);
      c.rect(band, band, w - 2 * band, h - 2 * band);
      c.clip('evenodd');
      c.fillStyle = '#11151a';
      c.fillRect(0, 0, w, h);
      for (let k = -h; k < w + h; k += band * 2) {
        c.fillStyle = 'rgba(250,204,21,0.82)';
        c.beginPath();
        c.moveTo(k, 0);
        c.lineTo(k + band, 0);
        c.lineTo(k + band - h, h);
        c.lineTo(k - h, h);
        c.closePath();
        c.fill();
      }
      c.restore();
    }
    const inset = 0.016 * s;
    c.strokeStyle = 'rgba(226,232,240,0.55)';
    c.lineWidth = 2;
    for (const [u, v] of [
      [inset, inset],
      [w - inset, inset],
      [inset, h - inset],
      [w - inset, h - inset],
    ]) {
      c.beginPath();
      c.arc(u, v, 0.0035 * s, 0, Math.PI * 2);
      c.stroke();
      c.beginPath();
      c.moveTo(u - 0.006 * s, v);
      c.lineTo(u + 0.006 * s, v);
      c.moveTo(u, v - 0.006 * s);
      c.lineTo(u, v + 0.006 * s);
      c.stroke();
    }
  }

  /**
   * Smooth primitive for a MuJoCo geom in its own frame (sphere / capsule / ellipsoid / cylinder / box), wrapped in a
   * group: anchor() overwrites the anchored object's matrix, so per-mesh scale (ellipsoid radii) must live one level down.
   */
  private primMesh(meta: GeomMeta, mat: THREE.Material, shadow = true, seg = 40): THREE.Group | null {
    const b = this.propBag;
    const [a, c, d] = [meta.size[0] || 0.001, meta.size[1] || 0.001, meta.size[2] || 0.001];
    let m: THREE.Mesh;
    switch (meta.type) {
      case 2:
        m = mesh(b.geo(new THREE.SphereGeometry(a, seg, Math.round(seg / 2))), mat, 0, 0, 0, shadow);
        break;
      case 3:
        m = mesh(b.geo(new THREE.CapsuleGeometry(a, 2 * c, 10, seg).rotateX(Math.PI / 2)), mat, 0, 0, 0, shadow);
        break;
      case 4:
        m = mesh(b.geo(new THREE.SphereGeometry(1, seg, Math.round(seg * 0.6))), mat, 0, 0, 0, shadow);
        m.scale.set(a, c, d);
        break;
      case 5:
        m = mesh(b.geo(cylZ(a, a, 2 * c, seg)), mat, 0, 0, 0, shadow);
        break;
      case 6:
        m = mesh(b.geo(rbox(2 * a, 2 * c, 2 * d, Math.min(a, c, d) * 0.35, 3)), mat, 0, 0, 0, shadow);
        break;
      default:
        return null;
    }
    const g = new THREE.Group();
    g.add(m);
    return g;
  }

  /** Anodized splined servo horn: toothed spline crown + 4-arm disc with holes + hub screw (axis +Z, base at z = 0). */
  private servoHorn(r: number, t: number, alu: THREE.Material, dark: THREE.Material, steel: THREE.Material): THREE.Group {
    const b = this.propBag;
    const g = new THREE.Group();
    // cross horn outline: 4 rounded arms around a disc
    const shape = new THREE.Shape();
    const arms = 4;
    const armW = r * 0.36;
    const hub = r * 0.55;
    for (let i = 0; i < arms; i++) {
      const a = (i / arms) * Math.PI * 2;
      const ca = Math.cos(a);
      const sa = Math.sin(a);
      const px = -sa;
      const py = ca;
      const p0: [number, number] = [ca * hub + px * armW, sa * hub + py * armW];
      const tip: [number, number] = [ca * (r - armW), sa * (r - armW)];
      if (i === 0) shape.moveTo(p0[0], p0[1]);
      else shape.lineTo(p0[0], p0[1]);
      shape.lineTo(tip[0] + px * armW, tip[1] + py * armW);
      shape.absarc(tip[0], tip[1], armW, a + Math.PI / 2, a - Math.PI / 2, true);
      const next = ((i + 1) / arms) * Math.PI * 2;
      const nx = Math.cos(next);
      const ny = Math.sin(next);
      shape.lineTo(ca * hub - px * armW, sa * hub - py * armW);
      shape.quadraticCurveTo(Math.cos(a + Math.PI / 4) * hub * 0.9, Math.sin(a + Math.PI / 4) * hub * 0.9, nx * hub - ny * armW, ny * hub + nx * armW);
    }
    shape.closePath();
    for (let i = 0; i < arms; i++) {
      for (const k of [0.55, 0.8]) {
        const a = (i / arms) * Math.PI * 2;
        const hole = new THREE.Path();
        hole.absarc(Math.cos(a) * r * k, Math.sin(a) * r * k, r * 0.075, 0, Math.PI * 2, false);
        shape.holes.push(hole);
      }
    }
    const disc = b.geo(new THREE.ExtrudeGeometry(shape, { depth: t * 0.7, bevelEnabled: true, bevelThickness: t * 0.15, bevelSize: r * 0.03, bevelSegments: 2, curveSegments: 10 }));
    g.add(mesh(disc, alu, 0, 0, t * 0.15));
    // splined hub crown (24 teeth)
    const spline = new THREE.Shape();
    const teeth = 24;
    const r0 = r * 0.3;
    const r1 = r * 0.36;
    for (let i = 0; i <= teeth * 2; i++) {
      const a = (i / (teeth * 2)) * Math.PI * 2;
      const rr = i % 2 === 0 ? r1 : r0;
      if (i === 0) spline.moveTo(Math.cos(a) * rr, Math.sin(a) * rr);
      else spline.lineTo(Math.cos(a) * rr, Math.sin(a) * rr);
    }
    const crown = b.geo(new THREE.ExtrudeGeometry(spline, { depth: t * 0.7, bevelEnabled: false }));
    g.add(mesh(crown, alu, 0, 0, t, false));
    g.add(mesh(b.geo(cylZ(r * 0.2, r * 0.2, t * 0.4, 20)), steel, 0, 0, t * 1.9, false));
    g.add(mesh(b.geo(box(r * 0.26, r * 0.05, t * 0.1)), dark, 0, 0, t * 2.12, false));
    g.add(mesh(b.geo(box(r * 0.05, r * 0.26, t * 0.1)), dark, 0, 0, t * 2.12, false));
    return g;
  }

  /** Recessed status LED: anodized bezel collar from `floorZ` (local, mount surface) up + lens dome + halo; IO-driven. */
  private statusLed(meta: GeomMeta, key: string, floorZ: number, bezelMat: THREE.Material, chrome: THREE.Material): THREE.Group {
    const b = this.propBag;
    const g = new THREE.Group();
    const r = meta.size[0] || 0.004;
    const top = Math.min(-r * 0.25, floorZ + r * 0.8);
    const collarH = Math.max(0.0008, top - floorZ);
    g.add(mesh(b.geo(cylZ(r * 1.38, r * 1.5, collarH, 32)), bezelMat, 0, 0, floorZ + collarH / 2, false));
    g.add(mesh(b.geo(new THREE.TorusGeometry(r * 1.12, r * 0.13, 10, 40)), chrome, 0, 0, top, false));
    const lens = b.mat(std(0x2a0a0a, 0.05, 0.18, { emissive: new THREE.Color(0xef4444), emissiveIntensity: 0.9 }));
    const dome = mesh(b.geo(new THREE.SphereGeometry(r * 0.95, 28, 14, 0, Math.PI * 2, 0, Math.PI / 2).rotateX(Math.PI / 2)), lens, 0, 0, top - r * 0.15, false);
    g.add(dome);
    const halo = b.mat(new THREE.MeshBasicMaterial({ color: 0xef4444, transparent: true, opacity: 0.22, toneMapped: false, depthWrite: false, blending: THREE.AdditiveBlending }));
    g.add(mesh(b.geo(new THREE.RingGeometry(r * 1.3, r * 2.8, 40)), halo, 0, 0, top + 0.0002, false));
    this.ioLeds.push({ key, lens, halo });
    return g;
  }

  // ---------------------------------------------------------------- Level 8: split reCamera sensor-pod assembly

  private buildAssembly(ctx: { byName: Map<string, GeomMeta>; hide: (...n: string[]) => void }): void {
    const { byName, hide } = ctx;
    const b = this.propBag;
    const brushed = this.brushedTexture();
    const alu = b.mat(std(0xc9d0d8, 0.88, 0.22, { map: brushed, roughnessMap: brushed }));
    const blackOx = b.mat(std(0x15171b, 0.75, 0.32));
    const chrome = b.mat(std(0xe9edf2, 0.98, 0.08));
    const add = (name: string, build: (m: GeomMeta) => THREE.Object3D | null): void => {
      const m = byName.get(name);
      if (!m) return;
      const o = build(m);
      if (!o) return;
      hide(name);
      this.anchor(o, m);
    };

    // ---- ESD mat with silkscreen placement marks for the tray and the cradle
    add('esd_mat', (m) => {
      const [hx, hy, hz] = [m.size[0], m.size[1], m.size[2]];
      const tray = byName.get('tray_floor');
      const cradle = byName.get('cradle_base');
      const tex = this.silkTexture(hx, hy, (c, P, s, w, h) => {
        SceneVisuals.drawEsdBase(c, w, h, s, false);
        c.lineWidth = 2.4;
        c.strokeStyle = 'rgba(226,232,240,0.7)';
        const mark = (g: GeomMeta | undefined, label: string, color: string): void => {
          const o = SceneVisuals.relXY(m, g);
          if (!g || !o) return;
          const [gx, gy] = [g.size[0] + 0.006, g.size[1] + 0.006];
          c.strokeStyle = color;
          SceneVisuals.silkBrackets(c, P, o[0], o[1], gx, gy, 0.012);
          SceneVisuals.silkLabel(c, P, o[0] + gx + 0.007, o[1], label, 0.0065 * s, color);
        };
        mark(tray, 'PARTS TRAY · POD A+B', 'rgba(125,211,252,0.85)');
        mark(cradle, 'V-BLOCK FIXTURE', 'rgba(163,230,53,0.85)');
        // crown-press arrow above the cradle
        const oc = SceneVisuals.relXY(m, cradle);
        if (oc && cradle) {
          c.fillStyle = 'rgba(163,230,53,0.65)';
          const [u, v] = P(oc[0] - cradle.size[0] - 0.012, oc[1]);
          c.beginPath();
          c.moveTo(u - 0.004 * s, v - 0.005 * s);
          c.lineTo(u + 0.004 * s, v);
          c.lineTo(u - 0.004 * s, v + 0.005 * s);
          c.closePath();
          c.fill();
        }
        SceneVisuals.silkLabel(c, P, hx - 0.011, 0, 'ESD PROTECTED AREA  ·  ⏚ 1MΩ  ·  SENSOR-POD ASSEMBLY STATION', 0.0058 * s, 'rgba(203,213,225,0.5)', 600);
      });
      const g = new THREE.Group();
      g.add(mesh(b.geo(rbox(hx * 2, hy * 2, hz * 2, hz * 0.9, 1)), b.mat(std(0x1b2530, 0.04, 0.86)), 0, 0, 0, false));
      g.add(mesh(b.geo(new THREE.PlaneGeometry(hx * 2 - 0.0006, hy * 2 - 0.0006)), b.mat(std(0xffffff, 0.04, 0.8, { map: tex })), 0, 0, hz + 0.00006, false));
      // ground snap (corner) for the wrist strap
      g.add(mesh(b.geo(cylZ(0.0035, 0.004, 0.0016, 24)), chrome, hx - 0.012, -hy + 0.012, hz + 0.0008, false));
      return g;
    });
    // anodized edge trims replacing the cyan border strips
    for (const n of ['esd_border_n', 'esd_border_s']) {
      add(n, (m) => {
        const g = new THREE.Group();
        g.add(mesh(b.geo(rbox(m.size[0] * 2, m.size[1] * 2, m.size[2] * 2, m.size[2] * 0.9, 1)), b.mat(std(0x2b7bb0, 0.62, 0.3)), 0, 0, 0, false));
        g.add(mesh(b.geo(box(m.size[0] * 0.5, m.size[1] * 2 - 0.004, 0.0002)), b.mat(new THREE.MeshBasicMaterial({ color: 0x7dd3fc, toneMapped: false })), 0, 0, m.size[2] + 0.0001, false));
        return g;
      });
    }

    // ---- CNC-anodized blue parts tray
    const trayBlue = b.mat(std(0x1d6fa5, 0.58, 0.32));
    const trayBlueDark = b.mat(std(0x175a86, 0.6, 0.3));
    add('tray_floor', (m) => {
      const [hx, hy, hz] = [m.size[0], m.size[1], m.size[2]];
      const div = byName.get('tray_div_x');
      const dx = div && div.pos && m.pos ? div.pos[0] - m.pos[0] : null;
      const tex = this.silkTexture(hx, hy, (c, P, s, w, h) => {
        c.fillStyle = '#1d6fa5';
        c.fillRect(0, 0, w, h);
        // fly-cut machining swirl
        c.strokeStyle = 'rgba(255,255,255,0.05)';
        c.lineWidth = 1;
        for (let k = -w; k < w * 2; k += 0.012 * s) {
          c.beginPath();
          c.arc(k, h / 2, 0.05 * s, 0, Math.PI * 2);
          c.stroke();
        }
        c.strokeStyle = 'rgba(224,242,254,0.55)';
        c.lineWidth = 2;
        c.setLineDash([6, 6]);
        const bx = dx ?? hx;
        if (dx !== null) {
          c.strokeRect(...P(-hx + 0.006, hy - 0.006), (bx - 0.004 - (-hx + 0.006)) * s, (2 * hy - 0.012) * s);
          c.strokeRect(...P(bx + 0.004, hy - 0.006), (hx - 0.006 - (bx + 0.004)) * s, (2 * hy - 0.012) * s);
        }
        c.setLineDash([]);
        if (dx !== null) SceneVisuals.silkLabel(c, P, (dx + hx) / 2, hy * 0.62, 'POD HALVES · A + B', 0.0055 * s, 'rgba(224,242,254,0.8)');
        SceneVisuals.silkLabel(c, P, -hx + 0.008, -hy * 0.2, 'SPARE SERVOS', 0.0048 * s, 'rgba(224,242,254,0.6)', 600);
      });
      const g = new THREE.Group();
      g.add(mesh(b.geo(rbox(hx * 2, hy * 2, hz * 2, Math.min(0.0012, hz * 0.9), 2)), trayBlueDark, 0, 0, 0));
      g.add(mesh(b.geo(new THREE.PlaneGeometry(hx * 2 - 0.001, hy * 2 - 0.001)), b.mat(std(0xffffff, 0.5, 0.36, { map: tex })), 0, 0, hz + 0.00006, false));
      return g;
    });
    for (const n of ['tray_rim_n', 'tray_rim_s', 'tray_rim_e', 'tray_rim_w', 'tray_div_x']) {
      add(n, (m) => {
        const [hx, hy, hz] = [m.size[0], m.size[1], m.size[2]];
        const g = new THREE.Group();
        g.add(mesh(b.geo(rbox(hx * 2, hy * 2, hz * 2, Math.min(hx, hy, hz) * 0.7, 3)), n === 'tray_div_x' ? trayBlueDark : trayBlue, 0, 0, 0));
        // diamond-cut chamfer highlight along the top edge
        const thin = Math.min(hx, hy);
        const along = hx > hy ? [hx * 2 - 0.002, thin * 0.5] : [thin * 0.5, hy * 2 - 0.002];
        g.add(mesh(b.geo(box(along[0], along[1], 0.0003)), alu, 0, 0, hz + 0.00005, false));
        return g;
      });
    }

    // ---- spare micro servos with splined aluminium horns
    const servoBody = b.mat(std(0x1a1c20, 0.15, 0.55, { bumpMap: this.ribTexture(), bumpScale: 0.35 }));
    for (const i of [1, 2]) {
      add(`dec_servo_${i}`, (m) => {
        const [hx, hy, hz] = [m.size[0], m.size[1], m.size[2]];
        const g = new THREE.Group();
        g.add(mesh(b.geo(rbox(hx * 2, hy * 2, hz * 1.6, 0.0012, 2)), servoBody, 0, 0, -hz * 0.2));
        g.add(mesh(b.geo(rbox(hx * 2 - 0.0008, hy * 2 - 0.0008, hz * 0.42, 0.001, 2)), blackOx, 0, 0, hz * 0.79));
        // ribbed side panels
        for (const sy of [-1, 1]) for (let k = 0; k < 4; k++) g.add(mesh(b.geo(box(hx * 1.7, 0.0005, 0.0009)), blackOx, 0, sy * (hy + 0.0002), -hz * 0.75 + k * hz * 0.38, false));
        // mounting ears with screws
        const earGeo = b.geo(rbox(0.0048, hy * 1.5, 0.0014, 0.0005, 1));
        const screwGeo = b.geo(cylZ(0.0011, 0.0011, 0.0008, 12));
        for (const sx of [-1, 1]) {
          g.add(mesh(earGeo, servoBody, sx * (hx + 0.0022), 0, hz * 0.45, false));
          for (const sy of [-1, 1]) g.add(mesh(screwGeo, chrome, sx * (hx + 0.0024), sy * hy * 0.45, hz * 0.45 + 0.001, false));
        }
        // label + lead exit
        g.add(mesh(b.geo(box(hx * 1.2, 0.0003, hz * 0.6)), b.mat(std(0x2563eb, 0.1, 0.5)), 0, hy + 0.0003, -hz * 0.25, false));
        const lead = b.geo(cylX(0.0007, 0.0007, 0.006, 8));
        [0x7a3e12, 0xb91c1c, 0xf59e0b].forEach((hex, k) => g.add(mesh(lead, b.mat(std(hex, 0.1, 0.6)), -hx - 0.003, (k - 1) * 0.0015, -hz * 0.6, false)));
        return g;
      });
      add(`dec_horn_${i}`, (m) => {
        const r = m.size[0] || 0.0055;
        const t = (m.size[1] || 0.001) * 2;
        const g = this.servoHorn(r, t * 0.8, alu, blackOx, chrome);
        g.position.z = -t / 2;
        const wrap = new THREE.Group();
        wrap.add(g);
        return wrap;
      });
    }

    // ---- 6061-T6 brushed aluminium self-centering cradle: base plate, 20-deg V-funnel datum walls at +/-X (the +/-Y sides
    // stay open for the gripper fingers, as in the MJCF), brass posts, press-seat deck, recessed emerald QC LED
    const cradle = byName.get('cradle_base');
    const led = byName.get('latch_led');
    const brass = b.mat(std(0xd6a73a, 0.95, 0.26));
    const alu6061 = b.mat(new THREE.MeshPhysicalMaterial({ color: 0xc6ccd3, metalness: 1, roughness: 0.34, roughnessMap: brushed, anisotropy: 0.7, anisotropyRotation: 0 }));
    const aluDark = b.mat(std(0x3a4048, 0.9, 0.4));
    const socketHole = b.mat(new THREE.MeshBasicMaterial({ color: 0x030405 }));
    // counterbored socket-head cap screw flush with a +Z face at z (local)
    const cbScrew = (g: THREE.Group, x: number, y: number, z: number, r: number): void => {
      g.add(mesh(b.geo(cylZ(r * 1.16, r * 1.16, 0.0002, 28)), aluDark, x, y, z - 0.00008, false));
      g.add(mesh(b.geo(cylZ(r, r, 0.0003, 28)), chrome, x, y, z - 0.0001, false));
      g.add(mesh(b.geo(cylZ(r * 0.42, r * 0.42, 0.0002, 6)), socketHole, x, y, z + 0.00003, false));
    };
    add('cradle_base', (m) => {
      const [hx, hy, hz] = [m.size[0], m.size[1], m.size[2]];
      const g = new THREE.Group();
      g.add(mesh(b.geo(rbox(hx * 2, hy * 2, hz * 2, 0.001, 3)), alu6061, 0, 0, 0));
      const lo = SceneVisuals.relXY(m, led);
      // M4 counterbored corner screws (skip the LED corner)
      for (const sx of [-1, 1]) {
        for (const sy of [-1, 1]) {
          const bx = sx * (hx - 0.0045);
          const by = sy * (hy - 0.0045);
          if (lo && Math.hypot(bx - lo[0], by - lo[1]) < 0.012) continue;
          cbScrew(g, bx, by, hz, 0.0026);
        }
      }
      // engraved datum silkscreen on the +Y top strip outside the pad, stopping short of the LED
      const pad = byName.get('cradle_pad');
      const stripY0 = pad ? pad.size[1] : hy * 0.7;
      const tx0 = -hx + 0.003;
      const tx1 = lo ? Math.min(hx - 0.003, lo[0] - 0.008) : hx - 0.003;
      const tw = tx1 - tx0;
      const th = (hy - stripY0) * 0.86;
      const txt = b.tex(
        canvasTexture(1400, Math.round((1400 * th) / tw), (c, w, h) => {
          c.clearRect(0, 0, w, h);
          c.fillStyle = '#fff';
          c.strokeStyle = '#fff';
          const s = h / 260;
          c.lineWidth = 9 * s;
          c.strokeRect(18 * s, 22 * s, 108 * s, 108 * s);
          c.beginPath();
          c.moveTo(36 * s, 112 * s);
          c.lineTo(108 * s, 112 * s);
          c.lineTo(72 * s, 40 * s);
          c.closePath();
          c.fill();
          c.font = `700 ${Math.round(92 * s)}px "Noto Sans", "DejaVu Sans", sans-serif`;
          c.fillText('DATUM A', 150 * s, 105 * s);
          c.font = `600 ${Math.round(62 * s)}px "Noto Sans", "DejaVu Sans", sans-serif`;
          c.fillText('SELF-CENTERING CRADLE  ·  6061-T6', 18 * s, 215 * s);
        }, { colorSpace: THREE.NoColorSpace })
      );
      const engr = b.mat(new THREE.MeshStandardMaterial({ color: 0x2c3138, metalness: 0.6, roughness: 0.55, alphaMap: txt, transparent: true, depthWrite: false }));
      g.add(mesh(b.geo(new THREE.PlaneGeometry(tw, th)), engr, (tx0 + tx1) / 2, (stripY0 + hy) / 2, hz + 0.00005, false));
      return g;
    });
    add('cradle_pad', (m) => {
      const [hx, hy, hz] = [m.size[0], m.size[1], m.size[2]];
      const g = new THREE.Group();
      g.add(mesh(b.geo(rbox(hx * 2, hy * 2, hz * 2, Math.min(0.001, hz * 0.9), 2)), alu, 0, 0, 0));
      g.add(mesh(b.geo(rbox(hx * 2 - 0.004, hy * 2 - 0.004, 0.0003, 0.0001, 1)), b.mat(std(0x8d96a1, 0.85, 0.3)), 0, 0, hz + 0.00005, false));
      return g;
    });
    if (led && cradle && led.pos && cradle.pos) {
      const floorZ = cradle.pos[2] + cradle.size[2] - led.pos[2];
      add('latch_led', (m) => {
        // IO-driven lens + halo (red -> green on latch_led) sunk into an anodized counterbore in the base plate
        const g = this.statusLed(m, 'latch_led', floorZ, aluDark, chrome);
        const r = m.size[0] || 0.004;
        g.add(mesh(b.geo(new THREE.TorusGeometry(r * 1.62, r * 0.16, 12, 48)), aluDark, 0, 0, floorZ + 0.00005, false));
        g.add(mesh(b.geo(new THREE.RingGeometry(r * 1.5, r * 1.78, 48)), socketHole, 0, 0, floorZ + 0.00004, false));
        return g;
      });
    }
    // 20-deg self-centering V-funnel datum walls (+X = DATUM A at the lens end, -X = DATUM B): vertical datum face on the
    // collider's inner plane, 20-deg lead-in flank above it, small top chamfer, counterbored M4 screws on the top land
    const FUNNEL = THREE.MathUtils.degToRad(20);
    for (const [n, datum] of [['lower_rim_f', 'A'], ['lower_rim_b', 'B']] as const) {
      add(n, (m) => {
        const [hx, hy, hz] = [m.size[0], m.size[1], m.size[2]];
        const inner = n === 'lower_rim_f' ? -1 : 1;
        const ch = 0.0006;
        const flankH = Math.min(hz * 1.1, (hx * 2 - 0.0025 - ch) / Math.tan(FUNNEL));
        const flankW = flankH * Math.tan(FUNNEL);
        // profile in (u = inner-to-outer, v = z); u = 0 is the collider inner face
        const prof: Array<[number, number]> = [
          [0, -hz],
          [hx * 2, -hz],
          [hx * 2, hz],
          [flankW + ch, hz],
          [flankW, hz - ch],
          [0, hz - ch - flankH],
        ];
        const s = new THREE.Shape(prof.map(([u, v]) => new THREE.Vector2(-inner * (u - hx), v)));
        const geo = new THREE.ExtrudeGeometry(s, { depth: hy * 2, bevelEnabled: false });
        geo.rotateX(Math.PI / 2);
        geo.translate(0, hy, 0);
        const g = new THREE.Group();
        g.add(mesh(b.geo(geo), alu6061, 0, 0, 0));
        const landU = (flankW + ch + hx * 2) / 2;
        for (const sy of [-1, 1]) cbScrew(g, -inner * (landU - hx), sy * (hy - 0.0035), hz, Math.min(0.0011, (hx * 2 - flankW - ch) * 0.36));
        const tex = this.silkTexture(hy, hz, (c, P, sc, w, h) => {
          c.clearRect(0, 0, w, h);
          SceneVisuals.silkLabel(c, P, 0, 0, `DATUM ${datum}`, 0.0026 * sc, 'rgba(15,23,42,0.85)');
        });
        // outer face label, readable from outside the fixture
        const face = mesh(b.geo(new THREE.PlaneGeometry(hy * 2 - 0.002, hz * 2 - 0.002)), b.mat(new THREE.MeshBasicMaterial({ map: tex, transparent: true, depthWrite: false })), -inner * (hx + 0.00008), 0, 0, false);
        face.rotation.set(Math.PI / 2, -inner * Math.PI / 2, 0);
        g.add(face);
        return g;
      });
    }
    for (const n of ['lower_lip_l', 'lower_lip_r']) add(n, (m) => this.primMesh(m, alu, false, 24));
    for (const n of ['align_pin_f', 'align_pin_b']) {
      add(n, (m) => {
        const r = m.size[0];
        const hh = m.size[1];
        const g = new THREE.Group();
        g.add(mesh(b.geo(latheZ([[0.00005, -hh], [r, -hh], [r, hh - r * 0.6], [r * 0.55, hh], [0.00005, hh]], 28)), brass, 0, 0, 0, false));
        g.add(mesh(b.geo(new THREE.TorusGeometry(r * 1.05, r * 0.16, 8, 28)), blackOx, 0, 0, -hh + r * 0.15, false));
        return g;
      });
    }
    add('slot_keyway', (m) => {
      const [hx, hy, hz] = [m.size[0], m.size[1], m.size[2]];
      const g = new THREE.Group();
      g.add(mesh(b.geo(rbox(hx * 2 + 0.0008, hy * 2 + 0.0008, hz * 2, 0.0003, 1)), blackOx, 0, 0, -0.0001, false));
      g.add(mesh(b.geo(rbox(hx * 2, hy * 2, hz * 2 + 0.0002, 0.0004, 2)), b.mat(std(0x0f766e, 0.1, 0.3, { emissive: new THREE.Color(0x22d3ee), emissiveIntensity: 1.3 })), 0, 0, 0, false));
      return g;
    });
    // sliding tactile press-seat deck (moves with press_seat_joint): engraved crosshair, Part A footprint, DATUM A/B
    add('seat_deck', (m) => {
      const [hx, hy, hz] = [m.size[0], m.size[1], m.size[2]];
      const tex = this.silkTexture(hx, hy, (c, P, s, w, h) => {
        c.fillStyle = '#dfe4ea';
        c.fillRect(0, 0, w, h);
        c.strokeStyle = 'rgba(100,116,139,0.10)';
        c.lineWidth = 1;
        for (let v = 0; v < h; v += 0.0007 * s) {
          c.beginPath();
          c.moveTo(0, v);
          c.lineTo(w, v);
          c.stroke();
        }
        c.lineWidth = Math.max(2, 0.0003 * s);
        c.strokeStyle = 'rgba(15,23,42,0.7)';
        SceneVisuals.silkBrackets(c, P, 0, 0, Math.min(hx - 0.0012, 0.0245), Math.min(hy - 0.0012, 0.0125), 0.005);
        c.strokeStyle = 'rgba(8,145,178,0.95)';
        const [cu, cv] = P(0, 0);
        c.beginPath();
        c.arc(cu, cv, 0.0032 * s, 0, Math.PI * 2);
        c.moveTo(...P(-0.0075, 0));
        c.lineTo(...P(0.0075, 0));
        c.moveTo(...P(0, -0.0075));
        c.lineTo(...P(0, 0.0075));
        c.stroke();
        // lens-forward arrow toward DATUM A (+X)
        c.fillStyle = 'rgba(8,145,178,0.9)';
        c.beginPath();
        c.moveTo(...P(0.0135, 0.0022));
        c.lineTo(...P(0.0160, 0));
        c.lineTo(...P(0.0135, -0.0022));
        c.closePath();
        c.fill();
        SceneVisuals.silkLabel(c, P, hx - 0.0035, 0, 'DATUM A', 0.0022 * s, 'rgba(15,23,42,0.8)');
        SceneVisuals.silkLabel(c, P, -hx + 0.0035, 0, 'DATUM B', 0.0022 * s, 'rgba(15,23,42,0.8)');
      });
      const g = new THREE.Group();
      g.add(mesh(b.geo(rbox(hx * 2, hy * 2, hz * 2, Math.min(0.0008, hz * 0.9), 3)), b.mat(std(0xcfd5dc, 0.55, 0.35)), 0, 0, 0));
      g.add(mesh(b.geo(new THREE.PlaneGeometry(hx * 2 - 0.0008, hy * 2 - 0.0008)), b.mat(std(0xffffff, 0.2, 0.45, { map: tex })), 0, 0, hz + 0.00006, false));
      return g;
    });
    add('seat_ring', (m) => {
      const g = new THREE.Group();
      g.add(mesh(b.geo(rbox(m.size[0] * 2, m.size[1] * 2, Math.max(0.0004, m.size[2] * 2), 0.0002, 1)), b.mat(std(0x065f46, 0.1, 0.3, { emissive: new THREE.Color(0x22c55e), emissiveIntensity: 0.9 })), 0, 0, 0, false));
      return g;
    });

    // ---- split reCamera sensor pod: Part A (pearl-white lower half) and Part B (orange upper half), both freejoint
    this.buildPodHalf(byName, hide, false);
    this.buildPodHalf(byName, hide, true);
  }

  /**
   * One half of the split sensor pod: double-curved superellipsoid pebble shell split by a 3D sinusoidal wave seam
   * (A = 4.5 mm, 1.5 cycles along X), anchored to its collision box (lower_shell_col / joint_bracket_col, falling back to
   * ls_hull / jb_dome). Both bodies are unrotated in world.xml, so the col frame equals the body frame.
   *
   * Geometry is authored in mm with +Y up / +Z across (pod frame) inside a sub-group scaled 1e-3 and rotated +90 deg about
   * X, so pod +Y -> body +Z and pod +Z -> body -Y. Both halves share one pod frame: its centre plane sits at
   * zc = -colHz + hd in the lower_shell frame (belly = col bottom, resting on seat_deck / tray) and at zc - POD_MATE_DZ in the
   * joint_bracket frame, so with joint_bracket POD_MATE_DZ above lower_shell the two wave rims coincide (zero gap), the
   * upper crown sits at the joint_bracket col top and the upper rim's wave valleys sit at its col bottom.
   */
  private buildPodHalf(byName: Map<string, GeomMeta>, hide: (...n: string[]) => void, upper: boolean): void {
    const b = this.propBag;
    const p = upper ? 'jb' : 'ls';
    const colName = upper ? 'joint_bracket_col' : 'lower_shell_col';
    const hullName = upper ? 'jb_dome' : 'ls_hull';
    const col = byName.get(colName);
    const hull = byName.get(hullName);
    const anchorMeta = col ?? hull;
    if (!anchorMeta) return;
    for (const m of byName.values()) if (m.name === colName || m.name.startsWith(`${p}_`)) hide(m.name);
    const V3 = THREE.Vector3;
    const hullMeta = byName.get('ls_hull') ?? byName.get('jb_dome');
    const colHz = (col?.size[2] || 0.0075) * 1000;
    const POD_MATE_DZ = 13.1; // mm: joint_bracket origin above lower_shell origin when mated
    const totalH = 2 * colHz + POD_MATE_DZ;
    const WAVE_A = 4.5;
    // Centre plane above the lower belly: the preview's 14:18 split, raised until the upper half's lowest rim point
    // (zc - A - POD_MATE_DZ in its own frame) is no lower than its col bottom, so Part B lying on the tray does not sink in.
    const hdMm = Math.max((totalH * 14) / 32, POD_MATE_DZ + WAVE_A);
    // pod parameters (mm): approved 58 x 42 x 32 preview shell, sized to the MJCF hull (length / width) and col stack (height)
    const P = {
      a: (hullMeta?.size[0] || 0.0255) * 1000,
      c: (hullMeta?.size[1] || 0.0135) * 1000,
      hu: totalH - hdMm,
      hd: hdMm,
      n: 2.3,
      mF: 2.8,
      mB: 2.2,
      A: WAVE_A,
      T: 2.4,
      L: 1.0,
      LH: 2.2,
    };
    const kL = P.a / 29; // preview length scale (lens / internals)
    const kW = P.c / 21; // preview width scale
    const kH = P.hd / 14; // preview height scale
    const zcLower = -colHz + P.hd;
    const zc = upper ? zcLower - POD_MATE_DZ : zcLower;
    const hullZ = upper ? 0.0005 : -0.0005;

    // ---- parametric shell
    const sgnPow = (v: number, e: number): number => Math.sign(v) * Math.pow(Math.abs(v), e);
    const env = (xi: number): number => {
      const m = xi >= 0 ? P.mF : P.mB;
      return Math.pow(Math.max(0, 1 - Math.pow(Math.abs(xi), m)), 1 / m);
    };
    const ys = (xi: number): number => P.A * Math.sin(1.5 * Math.PI * (xi + 1));
    const ysLip = (xi: number): number => ys(xi) + P.LH;
    const XI = (k: number, N: number): number => -Math.cos((Math.PI * k) / N);
    type Pt = [number, number, number];
    const shellPt = (xi: number, phi: number, ins: number): Pt => {
      const e = env(xi);
      const s = Math.sin(phi);
      const c = Math.cos(phi);
      const hy = (s >= 0 ? P.hu : P.hd) - ins;
      return [xi * (P.a - ins), hy * e * sgnPow(s, 2 / P.n), (P.c - ins) * e * sgnPow(c, 2 / P.n)];
    };
    const phiAt = (xi: number, y: number, ins: number, side: number): number => {
      const hh = ((y >= 0 ? P.hu : P.hd) - ins) * env(xi);
      let t = hh > 1e-6 ? y / hh : 0;
      t = Math.max(-0.985, Math.min(0.985, t));
      const f = Math.asin(sgnPow(t, P.n / 2));
      return side === 0 ? f : Math.PI - f;
    };
    const gridGeom = (rows: number, cols: number, fn: (i: number, j: number) => Pt): THREE.BufferGeometry => {
      const pos: number[] = [];
      const idx: number[] = [];
      for (let i = 0; i <= rows; i++) for (let j = 0; j <= cols; j++) pos.push(...fn(i, j));
      for (let i = 0; i < rows; i++) {
        for (let j = 0; j < cols; j++) {
          const a = i * (cols + 1) + j;
          const c = a + cols + 1;
          idx.push(a, c, a + 1, a + 1, c, c + 1);
        }
      }
      const g = new THREE.BufferGeometry();
      g.setAttribute('position', new THREE.Float32BufferAttribute(pos, 3));
      g.setIndex(idx);
      g.computeVertexNormals();
      return b.geo(g);
    };
    const capGeom = (ins: number, yFn: (xi: number) => number, isUpper: boolean, N = 200, Mc = 150): THREE.BufferGeometry =>
      gridGeom(N, Mc, (i, j) => {
        const xi = XI(i, N);
        const f = phiAt(xi, yFn(xi), ins, 0);
        const back = Math.PI - f;
        const end = isUpper ? back : back - 2 * Math.PI;
        return shellPt(xi, f + ((end - f) * j) / Mc, ins);
      });
    const seamPt = (s: number, ins: number, yFn: (xi: number) => number): Pt => {
      let xi: number;
      let side: number;
      if (s <= 0.5) {
        xi = -Math.cos(Math.PI * s * 2);
        side = 0;
      } else {
        xi = Math.cos(Math.PI * (s - 0.5) * 2);
        side = 1;
      }
      return shellPt(xi, phiAt(xi, yFn(xi), ins, side), ins);
    };
    const stripGeom = (fa: (s: number) => Pt, fb: (s: number) => Pt, N = 400): THREE.BufferGeometry =>
      gridGeom(N, 1, (i, j) => (j === 0 ? fa(i / N) : fb(i / N)));
    const surfFrame = (xi: number, y: number, side: number): { p: THREE.Vector3; n: THREE.Vector3 } => {
      const f = phiAt(xi, y, 0, side);
      const d = 1e-3;
      const pt = new V3(...shellPt(xi, f, 0));
      const du = new V3(...shellPt(xi + d, f, 0)).sub(new V3(...shellPt(xi - d, f, 0)));
      const dv = new V3(...shellPt(xi, f + d, 0)).sub(new V3(...shellPt(xi, f - d, 0)));
      const n = new V3().crossVectors(du, dv).normalize();
      if (n.dot(pt) < 0) n.negate();
      return { p: pt, n };
    };
    const latheXmm = (profile: Array<[number, number]>, segs: number, phiStart: number, phiLen: number): THREE.BufferGeometry => {
      const g = new THREE.LatheGeometry(profile.map(([r, x]) => new THREE.Vector2(r * kL, x * kL)), segs, phiStart, phiLen);
      g.rotateZ(-Math.PI / 2);
      return b.geo(toCreasedNormals(g, THREE.MathUtils.degToRad(32)));
    };
    const pm = (geo: THREE.BufferGeometry, mat: THREE.Material, cast = true): THREE.Mesh => {
      const m = new THREE.Mesh(geo, mat);
      m.castShadow = cast;
      m.receiveShadow = true;
      return m;
    };
    const cylBetween = (a: THREE.Vector3, c: THREE.Vector3, r: number, mat: THREE.Material, seg = 24): THREE.Mesh => {
      const d = new V3().subVectors(c, a);
      const m = pm(b.geo(new THREE.CylinderGeometry(r, r, d.length(), seg)), mat);
      m.position.copy(a).addScaledVector(d, 0.5);
      m.quaternion.setFromUnitVectors(new V3(0, 1, 0), d.normalize());
      return m;
    };

    // ---- materials (approved preview palette)
    const ds = THREE.DoubleSide;
    const shellOuter = upper
      ? b.mat(new THREE.MeshPhysicalMaterial({ color: 0xf08a24, roughness: 0.62, metalness: 0, clearcoat: 0.08, clearcoatRoughness: 0.6, side: ds }))
      : b.mat(new THREE.MeshPhysicalMaterial({ color: 0xeef2f6, roughness: 0.36, metalness: 0, clearcoat: 0.35, clearcoatRoughness: 0.35, sheen: 0.4, sheenColor: new THREE.Color(0xffffff), sheenRoughness: 0.5, side: ds }));
    const shellInner = b.mat(new THREE.MeshPhysicalMaterial({ color: upper ? 0xb5621a : 0xd5dbe2, roughness: upper ? 0.7 : 0.55, metalness: 0, side: ds }));
    const darkAnod = b.mat(new THREE.MeshPhysicalMaterial({ color: 0x1e232a, roughness: 0.34, metalness: 0.75, side: ds }));
    const bezelMat = b.mat(new THREE.MeshPhysicalMaterial({ color: 0x262b33, roughness: 0.28, metalness: 0.85, clearcoat: 0.3, side: ds }));
    const chrome = b.mat(new THREE.MeshPhysicalMaterial({ color: 0xe6eaef, roughness: 0.1, metalness: 1 }));
    const glass = b.mat(new THREE.MeshPhysicalMaterial({ color: 0x0a1220, roughness: 0.04, metalness: 0.1, clearcoat: 1, clearcoatRoughness: 0.02, iridescence: 0.85, iridescenceIOR: 1.7, iridescenceThicknessRange: [250, 650] }));
    const brass = b.mat(new THREE.MeshPhysicalMaterial({ color: 0xd4a843, roughness: 0.22, metalness: 1 }));
    const cyan = b.mat(new THREE.MeshStandardMaterial({ color: 0x22d3ee, emissive: new THREE.Color(0x0ea5c4), emissiveIntensity: 0.7, roughness: 0.35 }));
    const pcbMat = b.mat(new THREE.MeshStandardMaterial({ color: 0x1f6b3a, roughness: 0.5, metalness: 0.1 }));
    const chipMat = b.mat(new THREE.MeshStandardMaterial({ color: 0x111316, roughness: 0.4, metalness: 0.3 }));

    const pod = new THREE.Group();
    pod.scale.setScalar(0.001);
    pod.rotation.x = Math.PI / 2;
    pod.position.z = zc / 1000;
    const bezelProf: Array<[number, number]> = [[8.2, 18], [8.8, 20], [8.8, 29.2], [8.4, 30.8], [7.4, 31.4], [6.5, 31.4], [6.0, 30.6], [5.9, 29.2], [5.0, 29.0]];
    const lensRing = (): THREE.Mesh => {
      const ring = pm(b.geo(new THREE.TorusGeometry(6.95 * kL, 0.28 * kL, 12, 72, Math.PI)), chrome);
      ring.rotation.set(0, Math.PI / 2, upper ? 0 : Math.PI);
      ring.position.x = 31.45 * kL;
      return ring;
    };
    // cyan index key on the +Y body side (pod side 1 = pod -Z), at the xi = 0.42 seam flank
    const keyFrame = surfFrame(0.42, ys(0.42) + (upper ? 2.0 : -2.0), 1);

    if (!upper) {
      pod.add(pm(capGeom(0, ys, false), shellOuter));
      pod.add(pm(capGeom(P.T, ys, false), shellInner));
      pod.add(pm(stripGeom((s) => seamPt(s, 0, ys), (s) => seamPt(s, P.L, ys)), shellOuter));
      // dark anodized rabbet lip: outer wall, top, inner wall
      pod.add(pm(stripGeom((s) => seamPt(s, P.L, ys), (s) => seamPt(s, P.L, ysLip)), darkAnod));
      pod.add(pm(stripGeom((s) => seamPt(s, P.L, ysLip), (s) => seamPt(s, P.T, ysLip)), darkAnod));
      pod.add(pm(stripGeom((s) => seamPt(s, P.T, ysLip), (s) => seamPt(s, P.T, ys)), darkAnod));
      // lower lens bezel half + whole recessed glass element + aperture ring
      pod.add(pm(latheXmm(bezelProf, 72, 0, Math.PI), bezelMat));
      pod.add(lensRing());
      const glassM = pm(b.geo(new THREE.SphereGeometry(5.9 * kL, 48, 24)), glass);
      glassM.scale.set(0.32, 1, 1);
      glassM.position.x = 29.1 * kL;
      pod.add(glassM);
      const aperture = pm(b.geo(new THREE.TorusGeometry(4.2 * kL, 0.35 * kL, 10, 48)), darkAnod);
      aperture.rotation.y = Math.PI / 2;
      aperture.position.x = 30.6 * kL;
      pod.add(aperture);
      // internal green PCB + SoC + image sensor + lens barrel
      const pcbShape = new THREE.Shape();
      pcbShape.absellipse(0, 0, 15 * kL, 9 * kW, 0, Math.PI * 2, false, 0);
      const pcb = pm(b.geo(new THREE.ExtrudeGeometry(pcbShape, { depth: 1.2, bevelEnabled: false, curveSegments: 32 })), pcbMat);
      pcb.rotation.x = -Math.PI / 2;
      pcb.position.y = -7.6 * kH;
      pod.add(pcb);
      const chip = pm(b.geo(rbox(7 * kL, 1.4, 7 * kW, 0.3, 2)), chipMat);
      chip.position.set(-3 * kL, -7.6 * kH + 1.7, 0);
      pod.add(chip);
      const sensor = pm(b.geo(rbox(5 * kL, 5 * kH, 6 * kW, 0.4, 2)), chipMat);
      sensor.position.set(13.5 * kL, -3.5 * kH, 0);
      pod.add(sensor);
      const barrel = pm(b.geo(new THREE.CylinderGeometry(3.2 * kL, 3.2 * kL, 8 * kL, 40)), darkAnod);
      barrel.rotation.z = -Math.PI / 2;
      barrel.position.set(19 * kL, -0.5 * kH, 0);
      pod.add(barrel);
      // brass dowel pins + bosses at the two wave peaks (diagonal)
      for (const [xi, side] of [[-2 / 3, 0], [2 / 3, 1]] as const) {
        const ins = (P.L + P.T) / 2;
        const top = new V3(...shellPt(xi, phiAt(xi, ysLip(xi), ins, side), ins));
        const inward = new V3(-top.x, 0, -top.z).normalize();
        const axis = new V3(0, 1, 0).addScaledVector(inward, 0.17).normalize();
        pod.add(cylBetween(top.clone().add(new V3(0, -8, 0)).addScaledVector(inward, 0.6), top.clone().addScaledVector(inward, 0.6), 1.6, shellInner));
        const tip = top.clone().addScaledVector(axis, 4.2);
        pod.add(cylBetween(top.clone().addScaledVector(axis, -1), tip, 1.0, brass, 28));
        const cone = pm(b.geo(new THREE.SphereGeometry(1.0, 24, 12, 0, Math.PI * 2, 0, Math.PI / 2)), brass);
        cone.position.copy(tip);
        cone.quaternion.setFromUnitVectors(new V3(0, 1, 0), axis);
        pod.add(cone);
      }
      // cyan index notch inlay
      const notch = pm(b.geo(rbox(2.8, 3.4, 0.7, 0.2, 2)), cyan, false);
      notch.position.copy(keyFrame.p).addScaledVector(keyFrame.n, 0.05);
      notch.lookAt(keyFrame.p.clone().add(keyFrame.n));
      pod.add(notch);
    } else {
      pod.add(pm(capGeom(0, ys, true), shellOuter));
      pod.add(pm(capGeom(P.T, ysLip, true), shellInner));
      pod.add(pm(stripGeom((s) => seamPt(s, 0, ys), (s) => seamPt(s, P.L, ys)), shellOuter));
      // internal rabbet socket receiving the lower lip
      pod.add(pm(stripGeom((s) => seamPt(s, P.L, ys), (s) => seamPt(s, P.L, ysLip)), shellInner));
      pod.add(pm(stripGeom((s) => seamPt(s, P.L, ysLip), (s) => seamPt(s, P.T, ysLip)), shellInner));
      // upper lens bezel half closes the 360-deg ring
      pod.add(pm(latheXmm(bezelProf, 72, Math.PI, Math.PI), bezelMat));
      pod.add(lensRing());
      // sculpted dorsal crown rib
      const ribPts: THREE.Vector3[] = [];
      for (let k = 0; k <= 40; k++) {
        const xi = -0.8 + (1.42 * k) / 40;
        ribPts.push(new V3(xi * P.a, P.hu * env(xi) + 0.15, 0));
      }
      const rib = pm(b.geo(new THREE.TubeGeometry(new THREE.CatmullRomCurve3(ribPts), 160, 1.5, 24)), shellOuter);
      rib.scale.set(1, 1, 0.85);
      pod.add(rib);
      for (const q of [ribPts[0], ribPts[ribPts.length - 1]]) {
        const e = pm(b.geo(new THREE.SphereGeometry(1.5, 24, 16)), shellOuter);
        e.position.copy(q);
        e.scale.z = 0.85;
        pod.add(e);
      }
      // cyan index tab
      const tab = pm(b.geo(rbox(2.8, 3.4, 1.0, 0.25, 2)), cyan, false);
      tab.position.copy(keyFrame.p).addScaledVector(keyFrame.n, 0.25);
      tab.lookAt(keyFrame.p.clone().add(keyFrame.n));
      pod.add(tab);
    }

    const g = new THREE.Group(); // anchor() overwrites the root matrix; the scaled/rotated pod frame lives one level down
    g.add(pod);
    this.anchor(g, anchorMeta, col ? null : translation(0, 0, -hullZ));
  }

  // ---------------------------------------------------------------- Level 9: dual-arm flexible cable routing

  private buildDualCable(ctx: { byName: Map<string, GeomMeta>; hide: (...n: string[]) => void }): void {
    const { byName, hide } = ctx;
    const b = this.propBag;
    const brushed = this.brushedTexture();
    const alu = b.mat(std(0xd0d6dd, 0.9, 0.2, { map: brushed, roughnessMap: brushed }));
    const blackOx = b.mat(std(0x15171b, 0.75, 0.32));
    const chrome = b.mat(std(0xe9edf2, 0.98, 0.08));
    const add = (name: string, build: (m: GeomMeta) => THREE.Object3D | null): void => {
      const m = byName.get(name);
      if (!m) return;
      const o = build(m);
      if (!o) return;
      hide(name);
      this.anchor(o, m);
    };
    const plate = byName.get('chassis_plate');
    const servoL = byName.get('servo_left');
    const servoR = byName.get('servo_right');
    const clip1 = byName.get('clip1_base');
    const clip2 = byName.get('clip2_base');
    const root = byName.get('cable_strain_root');

    // ---- ESD mat
    add('esd_mat', (m) => {
      const [hx, hy, hz] = [m.size[0], m.size[1], m.size[2]];
      const tex = this.silkTexture(hx, hy, (c, P, s, w, h) => {
        SceneVisuals.drawEsdBase(c, w, h, s, true);
        const op = SceneVisuals.relXY(m, plate);
        if (plate && op) {
          c.strokeStyle = 'rgba(125,211,252,0.7)';
          c.lineWidth = 2.4;
          SceneVisuals.silkBrackets(c, P, op[0], op[1], plate.size[0] + 0.007, plate.size[1] + 0.007, 0.014);
        }
        SceneVisuals.silkLabel(c, P, hx - 0.016, 0, 'DUAL-ARM CABLE ROUTING CELL  ·  ESD ⏚', 0.0062 * s, 'rgba(226,232,240,0.62)', 600);
        SceneVisuals.silkLabel(c, P, -hx + 0.016, hy * 0.55, '◀ ARM L', 0.006 * s, 'rgba(163,230,53,0.7)');
        SceneVisuals.silkLabel(c, P, -hx + 0.016, -hy * 0.55, 'ARM R ▶', 0.006 * s, 'rgba(163,230,53,0.7)');
      });
      const g = new THREE.Group();
      g.add(mesh(b.geo(rbox(hx * 2, hy * 2, hz * 2, hz * 0.9, 1)), b.mat(std(0x1b2530, 0.04, 0.86)), 0, 0, 0, false));
      g.add(mesh(b.geo(new THREE.PlaneGeometry(hx * 2 - 0.0006, hy * 2 - 0.0006)), b.mat(std(0xffffff, 0.04, 0.8, { map: tex })), 0, 0, hz + 0.00006, false));
      return g;
    });

    // ---- CNC dark-anodized chassis plate with silkscreen, M3 bolts and the routing channel
    add('chassis_plate', (m) => {
      const [hx, hy, hz] = [m.size[0], m.size[1], m.size[2]];
      const g = new THREE.Group();
      g.add(mesh(b.geo(rbox(hx * 2, hy * 2, hz * 2, Math.min(0.002, hz * 0.9), 4)), b.mat(std(0x262c35, 0.72, 0.34)), 0, 0, 0));
      // machined chamfer highlight around the top perimeter
      for (const s of [-1, 1]) {
        g.add(mesh(b.geo(box(hx * 2 - 0.004, 0.0006, 0.0003)), alu, 0, s * (hy - 0.0012), hz + 0.00008, false));
        g.add(mesh(b.geo(box(0.0006, hy * 2 - 0.004, 0.0003)), alu, s * (hx - 0.0012), 0, hz + 0.00008, false));
      }
      const tex = this.silkTexture(hx, hy, (c, P, s, w, h) => {
        c.clearRect(0, 0, w, h);
        // cable routing guide channel: servo-L exit -> clip1 -> clip2
        const path: Array<[number, number]> = [];
        const rr = SceneVisuals.relXY(m, root) ?? SceneVisuals.relXY(m, servoL);
        const c1 = SceneVisuals.relXY(m, clip1);
        const c2 = SceneVisuals.relXY(m, clip2);
        if (rr) path.push([rr[0], rr[1] - (root ? 0 : servoL?.size[1] ?? 0)]);
        if (c1) path.push(c1);
        if (c2) path.push(c2);
        if (path.length >= 2) {
          const stroke = (width: number, color: string, dash: number[] = []): void => {
            c.setLineDash(dash);
            c.lineWidth = width;
            c.strokeStyle = color;
            c.lineJoin = 'round';
            c.lineCap = 'round';
            c.beginPath();
            const [u0, v0] = P(path[0][0], path[0][1]);
            c.moveTo(u0, v0);
            for (let i = 1; i < path.length; i++) {
              const [ua, va] = P(path[i - 1][0], path[i - 1][1]);
              const [ub, vb] = P(path[i][0], path[i][1]);
              if (i === 1) c.bezierCurveTo(ua, (va + vb) / 2, ub, (va + vb) / 2, ub, vb);
              else c.lineTo(ub, vb);
            }
            c.stroke();
          };
          stroke(0.014 * s, 'rgba(8,10,14,0.65)');
          stroke(2, 'rgba(250,204,21,0.75)', [10, 8]);
        }
        const lab = (ref: GeomMeta | undefined, dx: number, text: string, color: string): void => {
          const o = SceneVisuals.relXY(m, ref);
          if (!ref || !o) return;
          SceneVisuals.silkLabel(c, P, Math.min(hx - 0.006, o[0] + ref.size[0] + dx), o[1], text, 0.0052 * s, color);
        };
        lab(clip1, 0.012, 'CLIP-1', 'rgba(125,211,252,0.95)');
        lab(clip2, 0.012, 'CLIP-2', 'rgba(110,231,183,0.95)');
        lab(servoL, 0.014, 'STS3215-L', 'rgba(226,232,240,0.9)');
        lab(servoR, 0.014, 'STS3215-R', 'rgba(226,232,240,0.9)');
        SceneVisuals.silkLabel(c, P, -hx + 0.006, 0, 'REBOT DUAL-ARM CHASSIS · REV C', 0.0042 * s, 'rgba(148,163,184,0.75)', 600);
      });
      g.add(mesh(b.geo(new THREE.PlaneGeometry(hx * 2 - 0.002, hy * 2 - 0.002)), b.mat(std(0xffffff, 0.2, 0.6, { map: tex, transparent: true, depthWrite: false })), 0, 0, hz + 0.0001, false));
      // M3 socket-head corner bolts
      const head = b.geo(cylZ(0.0027, 0.0027, 0.0018, 24));
      const sock = b.geo(cylZ(0.0012, 0.0012, 0.0004, 6));
      for (const sx of [-1, 1]) {
        for (const sy of [-1, 1]) {
          const bx = sx * (hx - 0.0065);
          const by = sy * (hy - 0.0065);
          g.add(mesh(head, chrome, bx, by, hz + 0.0009, false));
          g.add(mesh(sock, blackOx, bx, by, hz + 0.0017, false));
        }
      }
      return g;
    });

    // ---- STS3215 serial-bus servos
    const servoMat = b.mat(std(0x17191d, 0.12, 0.62, { bumpMap: this.ribTexture(), bumpScale: 0.25 }));
    const nylon = b.mat(std(0xece7da, 0.02, 0.58));
    const brass = b.mat(std(0xd4a548, 0.92, 0.22));
    for (const [name, sv] of [
      ['servo_left', servoL],
      ['servo_right', servoR],
    ] as const) {
      if (!sv) continue;
      const inward = plate?.pos && sv.pos ? -Math.sign(sv.pos[1] - plate.pos[1]) || -1 : -1;
      const hasCable = !!root && !!root.pos && !!sv.pos && Math.abs(root.pos[1] - sv.pos[1]) < sv.size[1] + 0.01;
      add(name, (m) => {
        const [hx, hy, hz] = [m.size[0], m.size[1], m.size[2]];
        const g = new THREE.Group();
        g.add(mesh(b.geo(rbox(hx * 2, hy * 2, hz * 2, 0.0022, 3)), servoMat, 0, 0, 0));
        // horizontal cooling ribs on the long faces
        const rib = b.geo(rbox(hx * 1.8, 0.0008, 0.0012, 0.0003, 1));
        for (const sy of [-1, 1]) for (let k = 0; k < 5; k++) g.add(mesh(rib, blackOx, 0, sy * (hy + 0.0003), -hz * 0.75 + k * hz * 0.3, false));
        // top cap seam + label
        g.add(mesh(b.geo(box(hx * 2 + 0.0002, hy * 2 + 0.0002, 0.0006)), b.mat(std(0x0b0c0e, 0.4, 0.5)), 0, 0, hz * 0.55, false));
        const label = this.silkTexture(hx * 0.275, hy * 0.7, (c, _P, _s, w, h) => {
          c.fillStyle = '#0f1114';
          c.fillRect(0, 0, w, h);
          c.save();
          c.translate(w / 2, h / 2);
          c.rotate(-Math.PI / 2);
          c.fillStyle = '#e2e8f0';
          c.textAlign = 'center';
          c.textBaseline = 'middle';
          c.font = `800 ${Math.round(w * 0.2)}px ui-monospace, Menlo, monospace`;
          c.fillText('STS3215', 0, -w * 0.12);
          c.fillStyle = '#38bdf8';
          c.font = `600 ${Math.round(w * 0.13)}px ui-monospace, Menlo, monospace`;
          c.fillText('12V · 30kg·cm', 0, w * 0.16);
          c.restore();
        }, 256);
        g.add(mesh(b.geo(new THREE.PlaneGeometry(hx * 0.55, hy * 1.4)), b.mat(std(0xffffff, 0.1, 0.5, { map: label })), hx * 0.6, 0, hz + 0.0001, false));
        // mounting flanges with M2.5 bolts at both X ends
        const ear = b.geo(rbox(0.007, hy * 1.7, 0.0025, 0.0008, 2));
        const boltHead = b.geo(cylZ(0.0019, 0.0019, 0.0014, 18));
        const boltSock = b.geo(cylZ(0.0008, 0.0008, 0.0003, 6));
        for (const sx of [-1, 1]) {
          g.add(mesh(ear, servoMat, sx * (hx + 0.0035), 0, hz * 0.3, false));
          for (const sy of [-1, 1]) {
            g.add(mesh(boltHead, chrome, sx * (hx + 0.0038), sy * hy * 0.55, hz * 0.3 + 0.0019, false));
            g.add(mesh(boltSock, blackOx, sx * (hx + 0.0038), sy * hy * 0.55, hz * 0.3 + 0.0027, false));
          }
        }
        // 3-pin serial-bus receptacle on the inner face (cable exits the left one)
        const ry = inward * (hy + 0.002);
        g.add(mesh(b.geo(rbox(0.0125, 0.004, 0.0078, 0.0006, 1)), nylon, 0, ry, hz * 0.28, false));
        if (!hasCable) {
          const slot = b.geo(box(0.0028, 0.0006, 0.0042));
          const pin = b.geo(box(0.0007, 0.001, 0.0007));
          for (let k = -1; k <= 1; k++) {
            g.add(mesh(slot, blackOx, k * 0.0036, ry + inward * 0.0018, hz * 0.28, false));
            g.add(mesh(pin, brass, k * 0.0036, ry + inward * 0.0017, hz * 0.28, false));
          }
        }
        return g;
      });
      add(`${name}_horn`, (m) => {
        const r = m.size[0] || 0.007;
        const t = (m.size[1] || 0.0015) * 2;
        const wrap = new THREE.Group();
        const horn = this.servoHorn(r, t * 0.8, alu, blackOx, chrome);
        horn.position.z = -t / 2;
        wrap.add(horn);
        return wrap;
      });
    }

    // ---- molded U-channel snap-fit clips with flared lead-in lips and recessed LED lenses
    for (const k of [1, 2]) {
      const base = byName.get(`clip${k}_base`);
      const wall = byName.get(`clip${k}_wall_n`);
      const hex = wall ? new THREE.Color().setRGB(wall.rgba[0], wall.rgba[1], wall.rgba[2], THREE.SRGBColorSpace).getHex() : k === 1 ? 0x2f86b8 : 0x2fae85;
      const molded = b.mat(new THREE.MeshPhysicalMaterial({ color: hex, roughness: 0.4, metalness: 0.05, clearcoat: 0.5, clearcoatRoughness: 0.4 }));
      const moldedDark = b.mat(new THREE.MeshPhysicalMaterial({ color: new THREE.Color(hex).multiplyScalar(0.62), roughness: 0.5, metalness: 0.05, clearcoat: 0.3 }));
      add(`clip${k}_base`, (m) => {
        const [hx, hy, hz] = [m.size[0], m.size[1], m.size[2]];
        const g = new THREE.Group();
        g.add(mesh(b.geo(rbox(hx * 2 + 0.002, hy * 2 + 0.002, hz * 2, Math.min(0.0012, hz * 0.9), 2)), moldedDark, 0, 0, 0));
        // seat groove between the walls
        g.add(mesh(b.geo(box(hx * 2 - 0.012, hy * 2 + 0.0015, 0.0004)), b.mat(std(0x0b0d10, 0.2, 0.7)), 0, 0, hz + 0.0001, false));
        return g;
      });
      for (const side of ['n', 's'] as const) {
        add(`clip${k}_wall_${side}`, (m) => {
          const [hx, hy, hz] = [m.size[0], m.size[1], m.size[2]];
          const out = base?.pos && m.pos ? Math.sign(m.pos[0] - base.pos[0]) || 1 : side === 'n' ? 1 : -1;
          const lipH = Math.min(0.004, hz * 0.45);
          const g = new THREE.Group();
          g.add(mesh(b.geo(rbox(hx * 2, hy * 2, hz * 2 - lipH * 0.6, Math.min(0.001, hx * 0.6), 3)), molded, 0, 0, -lipH * 0.3));
          // flared lead-in lip: tilted outward so it never intrudes into the cable channel
          const lip = mesh(b.geo(rbox(hx * 1.5, hy * 2, lipH, Math.min(0.0008, hx * 0.5), 2)), molded, out * hx * 0.45, 0, hz - lipH * 0.55, false);
          lip.rotation.y = out * 0.42;
          g.add(lip);
          // snap-fit flex slots on the outer face
          for (const sy of [-1, 1]) g.add(mesh(b.geo(box(0.0003, 0.0007, hz * 1.2)), b.mat(std(0x0b0d10, 0.2, 0.7)), out * (hx + 0.00005), sy * hy * 0.55, -hz * 0.1, false));
          return g;
        });
      }
      const led = byName.get(`clip${k}_led`);
      if (led && plate && led.pos && plate.pos) {
        const floorZ = plate.pos[2] + plate.size[2] - led.pos[2];
        add(`clip${k}_led`, (m) => this.statusLed(m, `clip${k}_led`, floorZ, blackOx, chrome));
      }
    }

    // ---- flexible servo cable: braided tube spline through the live chain + collar + plug
    this.buildCable(byName, hide);
    add('cable_strain_root', (m) => {
      const r = m.size[0] || 0.0045;
      const hh = m.size[1] || 0.005;
      const prof: Array<[number, number]> = [[0.0001, -hh], [r * 1.05, -hh]];
      for (let i = 0; i <= 6; i++) {
        const z = -hh + (i / 6) * hh * 2;
        const rr = r * (1.05 - 0.3 * (i / 6));
        prof.push([rr * (i % 2 ? 0.92 : 1), z]);
      }
      prof.push([0.0001, hh]);
      return mesh(b.geo(latheZ(prof, 24)), b.mat(std(0x111317, 0.05, 0.75)), 0, 0, 0, false);
    });
    add('cable_collar_mid', (m) => {
      const [hx, hy, hz] = [m.size[0], m.size[1], m.size[2]];
      const r = Math.min(hx, hz);
      const yellow = b.mat(std(0xf2b01e, 0.03, 0.55));
      const g = new THREE.Group();
      const core = hy * 2 * 0.72;
      g.add(mesh(b.geo(new THREE.CylinderGeometry(r * 0.9, r * 0.9, core, 32)), yellow));
      for (const s of [-1, 1]) g.add(mesh(b.geo(new THREE.CylinderGeometry(s > 0 ? r * 0.5 : r * 0.9, s > 0 ? r * 0.9 : r * 0.5, hy * 2 * 0.14, 32)), yellow, 0, s * (core / 2 + hy * 0.14), 0, false));
      const ribGeo = b.geo(new THREE.TorusGeometry(r * 0.92, r * 0.08, 8, 36).rotateX(Math.PI / 2));
      for (let i = 0; i < 5; i++) g.add(mesh(ribGeo, yellow, 0, -core / 2 + ((i + 0.5) / 5) * core, 0, false));
      return g;
    });
    add('cable_plug_tip', (m) => {
      const [hx, hy, hz] = [m.size[0], m.size[1], m.size[2]];
      const stripe = byName.get('cable_plug_stripe');
      if (stripe) hide('cable_plug_stripe');
      const g = new THREE.Group();
      const white = b.mat(std(0xf1eee6, 0.02, 0.5));
      g.add(mesh(b.geo(rbox(hx * 2, hy * 2, hz * 2, 0.0012, 3)), white));
      // front face (away from the cable, local -Y): 3 contact cavities with tin-plated pins
      const cav = b.geo(box(hx * 0.42, 0.0008, hz * 0.6));
      const pin = b.geo(box(0.0011, 0.0012, 0.0011));
      const tin = b.mat(std(0xdfe4ea, 1, 0.18));
      for (let k = -1; k <= 1; k++) {
        g.add(mesh(cav, b.mat(std(0x0b0c0f, 0.1, 0.8)), k * hx * 0.6, -hy - 0.0002, -hz * 0.1, false));
        g.add(mesh(pin, tin, k * hx * 0.6, -hy - 0.0001, -hz * 0.1, false));
      }
      // polarization ribs on the side walls
      for (const sx of [-1, 1]) g.add(mesh(b.geo(box(0.0005, hy * 1.5, 0.0012)), white, sx * (hx + 0.00015), 0, hz * 0.45, false));
      // cyan latch tab + ramp on top
      const cyan = b.mat(std(0x16d6c7, 0.05, 0.35, { emissive: new THREE.Color(0x0e7490), emissiveIntensity: 0.6 }));
      const tabW = stripe ? stripe.size[0] * 2 : hx * 1.6;
      g.add(mesh(b.geo(rbox(tabW, hy * 0.9, 0.0012, 0.0004, 1)), cyan, 0, -hy * 0.2, hz + 0.0005, false));
      const ramp = mesh(b.geo(rbox(tabW * 0.7, hy * 0.35, 0.0009, 0.0003, 1)), cyan, 0, -hy * 0.62, hz + 0.0012, false);
      ramp.rotation.x = 0.35;
      g.add(ramp);
      // rear boot where the cable enters (+Y)
      g.add(mesh(b.geo(new THREE.CylinderGeometry(0.0036, 0.0046, 0.004, 24)), b.mat(std(0x111317, 0.05, 0.75)), 0, hy + 0.002, 0, false));
      return g;
    });
    this.buildHarnessMating(byName, hide);
  }

  // ---------------------------------------------------------------- L9 v9: mid-air harness-to-harness mating

  /**
   * L9 mid-air flexible harness mating cell (env_dual.py): ESD bench mat + catch mat, two cable-feed bulkheads,
   * cobalt 4-pin receptacle on socket_body, silver 4-pin plug on plug_body and two live braided harness tubes.
   * Every piece is a no-op when its MJCF geom is missing, so the legacy clip/servo scene keeps rendering.
   */
  private buildHarnessMating(byName: Map<string, GeomMeta>, hide: (...n: string[]) => void): void {
    const b = this.propBag;
    const add = (name: string, build: (m: GeomMeta) => THREE.Object3D | null): void => {
      const m = byName.get(name);
      if (!m) return;
      const o = build(m);
      if (!o) return;
      hide(name);
      this.anchor(o, m);
    };
    const phys = (p: THREE.MeshPhysicalMaterialParameters): THREE.MeshPhysicalMaterial => b.mat(new THREE.MeshPhysicalMaterial(p));
    const DS = THREE.DoubleSide;
    const brushed = this.brushedTexture();
    const cobalt = phys({ color: 0x1f50c4, roughness: 0.3, metalness: 0.85, clearcoat: 0.4, clearcoatRoughness: 0.2, side: DS });
    const cobaltDeep = phys({ color: 0x173a8e, roughness: 0.32, metalness: 0.85, side: DS });
    const gunmetal = phys({ color: 0x5b626b, roughness: 0.28, metalness: 1, side: DS });
    const silver = phys({ color: 0xcfd4db, roughness: 0.2, metalness: 1, side: DS });
    const gold = phys({ color: 0xf0bf55, roughness: 0.14, metalness: 1 });
    const chrome = phys({ color: 0xe6eaef, roughness: 0.1, metalness: 1 });
    const insulator = b.mat(std(0x121417, 0, 0.6, { side: DS }));
    const rubber = b.mat(std(0x15171a, 0, 0.88, { side: DS }));
    const hole = b.mat(new THREE.MeshBasicMaterial({ color: 0x030405 }));
    const bulkMat = phys({ color: 0x2b3038, roughness: 0.4, metalness: 0.8 });
    const anodDark = phys({ color: 0x1e232a, roughness: 0.34, metalness: 0.75, roughnessMap: brushed });
    const aluDark = b.mat(std(0x3a4048, 0.9, 0.4));
    const cyanMat = b.mat(std(0x22d3ee, 0, 0.35, { emissive: new THREE.Color(0x0ea5c4), emissiveIntensity: 0.7 }));
    const orange = phys({ color: 0xfa9e1a, roughness: 0.42, metalness: 0.1, clearcoat: 0.3 });
    const yellow = b.mat(std(0xf2c300, 0.05, 0.45));

    /** Lathe around the local Y axis (the connector axis in the socket/plug housing frames). */
    const latheY = (prof: Array<[number, number]>, seg = 96): THREE.BufferGeometry =>
      b.geo(new THREE.LatheGeometry(prof.map(([r, y]) => new THREE.Vector2(r, y)), seg));
    const cylY = (r: number, h: number, seg = 48): THREE.BufferGeometry => b.geo(new THREE.CylinderGeometry(r, r, h, seg));
    const ringY = (r: number, tube: number): THREE.BufferGeometry => b.geo(new THREE.TorusGeometry(r, tube, 10, 48).rotateX(Math.PI / 2));
    /** Knurled sleeve around Y: open cylinder with alternating ridge/valley columns over a solid core. */
    const knurl = (g: THREE.Group, r: number, h: number, y: number, teeth: number, mat: THREE.Material): void => {
      const depth = Math.min(0.00035, r * 0.04);
      const n = teeth * 2;
      const kg = new THREE.CylinderGeometry(r, r, h, n, 1, true);
      const p = kg.getAttribute('position') as THREE.BufferAttribute;
      for (let k = 0; k < p.count; k++) {
        const x = p.getX(k);
        const z = p.getZ(k);
        const len = Math.hypot(x, z) || 1;
        const rr = (k % (n + 1)) % 2 ? r - depth : r;
        p.setXYZ(k, (x / len) * rr, p.getY(k), (z / len) * rr);
      }
      kg.computeVertexNormals();
      g.add(mesh(b.geo(kg), mat, 0, y, 0));
      g.add(mesh(cylY(r - depth, h, 48), mat, 0, y, 0, false));
    };
    /** Ribbed rubber strain-relief boot along Y from y0 (radius r0) to y1 (radius r1). */
    const bootY = (y0: number, y1: number, r0: number, r1: number, ribs = 6): THREE.BufferGeometry => {
      const prof: Array<[number, number]> = [[0.0001, y0]];
      for (let k = 0; k <= 48; k++) {
        const t = k / 48;
        const rib = 0.00042 * Math.max(0, Math.sin(t * ribs * Math.PI * 2)) * (1 - t * 0.6);
        prof.push([r0 + (r1 - r0) * t + rib, y0 + (y1 - y0) * t]);
      }
      return latheY(prof, 48);
    };
    const pinRing = (k: number, rad: number): [number, number] => {
      const a = Math.PI / 4 + (k * Math.PI) / 2;
      return [rad * Math.sin(a), rad * Math.cos(a)];
    };

    // ---- ESD workbench mat (hazard border) under the central catch mat and both bulkheads
    const catchMat = byName.get('catch_mat');
    if (catchMat?.pos) {
      const bl = byName.get('bulkhead_left_post');
      const br = byName.get('bulkhead_right_post');
      const reachY = Math.max(catchMat.size[1], Math.abs((bl?.pos?.[1] ?? 0) - catchMat.pos[1]) + 0.016, Math.abs((br?.pos?.[1] ?? 0) - catchMat.pos[1]) + 0.016);
      const hx = catchMat.size[0] + 0.04;
      const hy = reachY + 0.03;
      const hz = 0.0004;
      const tex = this.silkTexture(hx, hy, (c, P, s, w, h) => {
        SceneVisuals.drawEsdBase(c, w, h, s, true);
        SceneVisuals.silkLabel(c, P, hx - 0.018, 0, 'DUAL-ARM MID-AIR HARNESS MATING CELL  ·  ESD ⏚', 0.0068 * s, 'rgba(226,232,240,0.62)', 600);
        SceneVisuals.silkLabel(c, P, -hx + 0.02, hy * 0.62, '◀ J1 RECEPTACLE · ARM L', 0.0058 * s, 'rgba(96,165,250,0.8)');
        SceneVisuals.silkLabel(c, P, -hx + 0.02, -hy * 0.62, 'ARM R · J2 PLUG ▶', 0.0058 * s, 'rgba(250,204,21,0.8)');
      });
      const g = new THREE.Group();
      g.add(mesh(b.geo(rbox(hx * 2, hy * 2, hz * 2, hz * 0.9, 1)), b.mat(std(0x1b2530, 0.04, 0.86)), 0, 0, 0, false));
      g.add(mesh(b.geo(new THREE.PlaneGeometry(hx * 2 - 0.0006, hy * 2 - 0.0006)), b.mat(std(0xffffff, 0.04, 0.8, { map: tex })), 0, 0, hz + 0.00006, false));
      g.position.set(catchMat.pos[0], catchMat.pos[1], hz);
      g.traverse((o) => (o.receiveShadow = true));
      this.props.add(g);
    }

    // ---- dark soft rubber catch mat with transverse anti-roll ribs (left clear around the mate-zone ring)
    add('catch_mat', (m) => {
      const [hx, hy, hz] = [m.size[0], m.size[1], m.size[2]];
      const g = new THREE.Group();
      g.add(mesh(b.geo(rbox(hx * 2, hy * 2, hz * 2, hz * 0.95, 2)), b.mat(std(0x2a3631, 0, 0.95)), 0, 0, 0, false));
      const ribMat = b.mat(std(0x33423b, 0, 0.95));
      const ring = byName.get('mate_zone_ring');
      const clear = (ring?.size[0] ?? 0.028) + 0.006;
      const rib = b.geo(rbox(hx * 2 - 0.012, 0.0012, 0.0004, 0.0002, 1));
      for (let y = -hy + 0.02; y <= hy - 0.02 + 1e-6; y += 0.02) {
        if (Math.abs(y) < clear) continue;
        g.add(mesh(rib, ribMat, 0, y, hz + 0.0002, false));
      }
      return g;
    });
    add('mate_zone_ring', (m) => {
      const r = m.size[0] || 0.028;
      // decals sit just above the catch-mat top (the MJCF ring is half-buried in it)
      const top = catchMat?.pos && m.pos ? catchMat.pos[2] + catchMat.size[2] - m.pos[2] : -(m.size[1] || 0.0004);
      const zl = Math.max(top, -(m.size[1] || 0.0004)) + 0.00008;
      const g = new THREE.Group();
      const glow = b.mat(new THREE.MeshBasicMaterial({ color: 0x4fe8ff, transparent: true, opacity: 0.55, toneMapped: false, depthWrite: false }));
      const dim = b.mat(new THREE.MeshBasicMaterial({ color: 0x7dd3fc, transparent: true, opacity: 0.28, toneMapped: false, depthWrite: false }));
      g.add(mesh(b.geo(new THREE.RingGeometry(r - 0.0014, r, 96)), glow, 0, 0, zl, false));
      g.add(mesh(b.geo(new THREE.RingGeometry(r * 0.42, r * 0.42 + 0.0008, 64)), dim, 0, 0, zl, false));
      for (const rot of [0, Math.PI / 2]) {
        const bar = mesh(b.geo(new THREE.PlaneGeometry(r * 1.6, 0.0007)), dim, 0, 0, zl + 0.00001, false);
        bar.rotation.z = rot;
        g.add(bar);
      }
      return g;
    });

    // ---- cable-feed bulkheads: canonical frame has the inner (mate-zone) face at local -Y; the right one turns 180 deg
    for (const [side, label, accentHex] of [
      ['left', 'J1-IN', 0x2f6fe0],
      ['right', 'J2-IN', 0xe08a1e],
    ] as const) {
      const post = byName.get(`bulkhead_${side}_post`);
      const flange = byName.get(`bulkhead_${side}_flange`);
      const port = byName.get(`bulkhead_${side}_port`);
      if (!post && !flange) continue;
      const ref = flange ?? post!;
      const inward = port?.pos && ref.pos ? Math.sign(port.pos[1] - ref.pos[1]) || (side === 'left' ? -1 : 1) : side === 'left' ? -1 : 1;
      const canon = (inner: THREE.Group): THREE.Group => {
        const wrap = new THREE.Group();
        if (inward > 0) inner.rotation.z = Math.PI;
        wrap.add(inner);
        return wrap;
      };
      add(`bulkhead_${side}_post`, (m) => {
        const [hx, hy, hz] = [m.size[0], m.size[1], m.size[2]];
        const g = new THREE.Group();
        g.add(mesh(b.geo(rbox(hx * 2, hy * 2, hz * 2, 0.0025, 3)), bulkMat, 0, 0, 0));
        // bolted foot plate with 4 cap screws
        const fx = hx + 0.006;
        const fy = hy + 0.007;
        g.add(mesh(b.geo(rbox(fx * 2, fy * 2, 0.003, 0.0012, 2)), aluDark, 0, 0, -hz + 0.0015));
        const head = b.geo(cylZ(0.0022, 0.0022, 0.0014, 20));
        const sock = b.geo(cylZ(0.0009, 0.0009, 0.0003, 6));
        for (const sx of [-1, 1]) for (const sy of [-1, 1]) {
          g.add(mesh(head, chrome, sx * (fx - 0.003), sy * (fy - 0.0028), -hz + 0.0037, false));
          g.add(mesh(sock, hole, sx * (fx - 0.003), sy * (fy - 0.0028), -hz + 0.0045, false));
        }
        // yellow J-label plate on the inner face
        const pw = Math.min(hx * 1.6, 0.032);
        const ph = 0.011;
        const tex = this.silkTexture(pw / 2, ph / 2, (c, _P, _s, w, h) => {
          c.fillStyle = '#f2c300';
          c.fillRect(0, 0, w, h);
          c.strokeStyle = '#111';
          c.lineWidth = Math.max(2, h * 0.06);
          c.strokeRect(h * 0.08, h * 0.08, w - h * 0.16, h - h * 0.16);
          c.fillStyle = '#111';
          c.font = `800 ${Math.round(h * 0.56)}px ui-monospace, Menlo, monospace`;
          c.textAlign = 'center';
          c.textBaseline = 'middle';
          c.fillText(label, w / 2, h * 0.54);
        }, 512);
        const plate = mesh(b.geo(new THREE.PlaneGeometry(pw, ph)), b.mat(std(0xffffff, 0.1, 0.5, { map: tex })), 0, -hy - 0.0002, hz * 0.25, false);
        plate.rotation.x = Math.PI / 2;
        const g2 = new THREE.Group();
        g2.add(g, plate);
        return canon(g2);
      });
      add(`bulkhead_${side}_flange`, (m) => {
        const [hx, hy, hz] = [m.size[0], m.size[1], m.size[2]];
        const g = new THREE.Group();
        g.add(mesh(b.geo(rbox(hx * 2, hy * 2, hz * 2, 0.002, 3)), anodDark, 0, 0, 0));
        // machined chamfer highlights along the top edges
        for (const s of [-1, 1]) g.add(mesh(b.geo(box(hx * 2 - 0.004, 0.0006, 0.0003)), aluDark, 0, s * (hy - 0.001), hz + 0.00008, false));
        // inner face plate + 4 cap screws (axis Y)
        const fp = mesh(b.geo(rbox(hx * 2 - 0.004, 0.0016, hz * 2 - 0.003, 0.0006, 2)), aluDark, 0, -hy - 0.0008, 0);
        g.add(fp);
        const screw = b.geo(new THREE.CylinderGeometry(0.0018, 0.0018, 0.0012, 20));
        const sock = b.geo(new THREE.CylinderGeometry(0.0007, 0.0007, 0.0003, 6));
        for (const sx of [-1, 1]) for (const sz of [-1, 1]) {
          g.add(mesh(screw, chrome, sx * (hx - 0.0055), -hy - 0.0018, sz * (hz - 0.0035), false));
          g.add(mesh(sock, hole, sx * (hx - 0.0055), -hy - 0.0024, sz * (hz - 0.0035), false));
        }
        // strain-relief port: accent ring + rubber grommet + dark bore (port geom stays hidden)
        const pr = port?.pos && m.pos ? [0, -Math.abs(port.pos[1] - m.pos[1]), port.pos[2] - m.pos[2]] : [0, -hy, 0];
        const portR = port?.size[0] || 0.009;
        const portH = (port?.size[1] || 0.005) * 2;
        const faceY = Math.min(pr[1] - portH / 2, -hy - 0.0016);
        const accent = b.mat(std(accentHex, 0.6, 0.35));
        g.add(mesh(b.geo(new THREE.CylinderGeometry(portR * 0.92, portR * 0.92, portH * 0.6, 40)), accent, 0, faceY + portH * 0.3, pr[2]));
        g.add(mesh(ringY(portR * 0.78, portR * 0.26), rubber, 0, faceY - 0.0004, pr[2]));
        g.add(mesh(cylY(portR * 0.5, 0.0004, 32), hole, 0, faceY - 0.0002, pr[2], false));
        if (port) hide(port.name);
        return canon(g);
      });
    }

    // ---- harness-root strain boots (geom local +Z = world -Y; boot tapers toward the mate zone)
    for (const side of ['left', 'right'] as const) {
      add(`${side}_strain_boot`, (m) => {
        const d = m.pos && m.pos[1] < 0 ? -1 : 1;
        const g = new THREE.Group();
        const boot = mesh(bootY(-0.004 * d, 0.015 * d, 0.0074, 0.0040, 5), rubber, 0, 0, 0);
        boot.rotation.x = Math.PI / 2;
        g.add(boot);
        return g;
      });
    }

    // ---- cobalt-blue 4-pin circular aviation receptacle (socket_housing frame: cable enters +Y, mating face -Y)
    const sock = byName.get('socket_housing');
    add('socket_housing', (m) => {
      const hy = m.size[1] || 0.017;
      const front = -hy - 0.021; // Extended so the receptacle completely swallows all 4 gold pins & overlaps the insulator nose when mated
      const g = new THREE.Group();
      const boreR = 0.0068;
      const mouthR = 0.0092;
      const leadIn = (mouthR - boreR) / Math.tan(THREE.MathUtils.degToRad(24));
      const boreBottom = -hy + 0.0095;
      g.add(mesh(latheY([
        [0.0001, hy], [0.0086, hy], [0.0090, hy - 0.0004], [0.0090, front + leadIn - 0.0005],
        [0.0094, front + leadIn - 0.0015], [0.0101, front + 0.0015], [0.0102, front + 0.0005], [0.0098, front],
        [mouthR, front], [boreR, front + leadIn], [boreR, boreBottom], [0.0001, boreBottom],
      ]), cobalt));
      // contact insert with 4 pin bores and gold entry lips
      g.add(mesh(cylY(boreR, 0.0008, 64), insulator, 0, boreBottom - 0.0005, 0));
      const bore = cylY(0.0011, 0.0003, 24);
      const lip = ringY(0.00118, 0.00016);
      for (let k = 0; k < 4; k++) {
        const [x, z] = pinRing(k, 0.0034);
        g.add(mesh(bore, hole, x, boreBottom - 0.00095, z, false));
        g.add(mesh(lip, gold, x, boreBottom - 0.001, z, false));
      }
      // keyway slot in the bore wall at +Z (matches the plug key rib)
      const keyLen = boreBottom - (front + leadIn) + 0.002;
      g.add(mesh(b.geo(box(0.0022, keyLen, 0.0016)), hole, 0, (boreBottom + front + leadIn) / 2 - 0.001, boreR - 0.0001, false));
      // cyan alignment band (socket_cyan_band) and knurled bayonet locking collar behind it
      g.add(mesh(cylY(0.0101, 0.0062, 64), cyanMat, 0, -hy + 0.005, 0));
      knurl(g, 0.0108, 0.0058, -hy + 0.0115, 36, cobaltDeep);
      // bayonet studs on the funnel exterior
      const stud = b.geo(new THREE.CylinderGeometry(0.0007, 0.0007, 0.0018, 14));
      for (let k = 0; k < 3; k++) {
        const a = Math.PI / 2 + (k * 2 * Math.PI) / 3;
        const dir = new THREE.Vector3(Math.sin(a), 0, Math.cos(a));
        const s = mesh(stud, silver, 0, 0, 0, false);
        s.quaternion.setFromUnitVectors(_cv.up, dir);
        s.position.copy(dir).multiplyScalar(0.0106).setY(front + leadIn - 0.0028);
        g.add(s);
      }
      // High-contrast axial red key-index alignment stripe (+Z keyway, LEMO/GX16 style) + hex rear flange + ribbed rear boot
      const keyRed = b.mat(std(0xff2d20, 0.05, 0.35));
      const keyWhite = b.mat(std(0xf8fafc, 0.05, 0.4));
      g.add(mesh(b.geo(rbox(0.0036, 0.012, 0.0008, 0.00025, 2)), keyWhite, 0, front + 0.0068, 0.0098, false));
      g.add(mesh(b.geo(rbox(0.0020, 0.0108, 0.0010, 0.0002, 2)), keyRed, 0, front + 0.0068, 0.0102, false));
      g.add(mesh(b.geo(new THREE.CylinderGeometry(0.0106, 0.0106, 0.003, 6)), cobaltDeep, 0, hy - 0.0025, 0));
      g.add(mesh(bootY(hy, hy + 0.014, 0.0078, 0.0042, 6), rubber, 0, 0, 0));
      this.socketAnchorObj = g;
      return g;
    });
    hide('socket_barrel_vis', 'socket_cyan_band', 'socket_funnel_inner', 'socket_funnel_rim', 'socket_bore_dark', 'socket_key_white', 'socket_key_red');

    // ---- silver/gunmetal 4-pin circular aviation plug (plug_housing frame: cable enters -Y, pins point +Y)
    const plug = byName.get('plug_housing');
    this.plugGeomId = plug ? plug.id : -1;
    add('plug_housing', (m) => {
      const hy = m.size[1] || 0.017;
      const g = new THREE.Group();
      g.add(mesh(latheY([[0.0001, -hy], [0.0086, -hy], [0.0092, -hy + 0.0006], [0.0092, -hy + 0.031], [0.0001, -hy + 0.031]]), gunmetal));
      for (const y of [-hy + 0.0045, -hy + 0.0085]) g.add(mesh(cylY(0.0095, 0.0012, 48), silver, 0, y, 0));
      // knurled silver coupling/locking ring, orange alignment collar with a yellow leading stripe
      knurl(g, 0.0106, 0.005, -hy + 0.0225, 40, silver);
      g.add(mesh(cylY(0.0101, 0.0058, 64), orange, 0, hy - 0.0050, 0));
      g.add(mesh(cylY(0.0102, 0.0012, 64), yellow, 0, hy - 0.0015, 0));
      // Matching high-contrast axial red key-index alignment stripe (+Z keyway) that meets the socket stripe end-to-end
      const plugKeyRed = b.mat(std(0xff2d20, 0.05, 0.35));
      const plugKeyWhite = b.mat(std(0xf8fafc, 0.05, 0.4));
      g.add(mesh(b.geo(rbox(0.0036, 0.011, 0.0008, 0.00025, 2)), plugKeyWhite, 0, hy - 0.0058, 0.0098, false));
      g.add(mesh(b.geo(rbox(0.0020, 0.0098, 0.0010, 0.0002, 2)), plugKeyRed, 0, hy - 0.0058, 0.0102, false));
      // insulator nose with the alignment key rib at +Z
      const noseY0 = hy - 0.0015 + 0.0006;
      const noseY1 = hy + 0.011;
      g.add(mesh(latheY([[0.0001, noseY0], [0.0060, noseY0], [0.0060, noseY1 - 0.0005], [0.0056, noseY1], [0.0001, noseY1]], 64), insulator));
      g.add(mesh(b.geo(rbox(0.0018, noseY1 - noseY0 - 0.0006, 0.0012, 0.0004, 2)), silver, 0, (noseY0 + noseY1) / 2, 0.0063));
      // 4 gold-plated contact pins
      const pinLen = 0.007;
      const pin = b.geo(new THREE.CapsuleGeometry(0.0007, pinLen - 0.0014, 6, 18));
      const coll = cylY(0.0011, 0.0008, 20);
      for (let k = 0; k < 4; k++) {
        const [x, z] = pinRing(k, 0.0034);
        g.add(mesh(pin, gold, x, noseY1 - 0.001 + pinLen / 2, z));
        g.add(mesh(coll, gold, x, noseY1 + 0.0002, z, false));
      }
      g.add(mesh(bootY(-hy, -hy - 0.014, 0.0076, 0.0042, 6), rubber, 0, 0, 0));
      this.plugAnchorObj = g;
      return g;
    });
    hide('plug_barrel_vis', 'plug_orange_collar', 'plug_gold_tip', 'plug_gold_pin_tip', 'plug_key_white', 'plug_key_red');

    // ---- live braided harness tubes: root boot -> 8 segment capsules -> connector rear face
    const harness = (side: 'left' | 'right', end: GeomMeta | undefined, accent: string, accent2: string | null, sleeveHex: number): void => {
      const rootG = byName.get(`${side}_strain_boot`);
      const segs: GeomMeta[] = [];
      for (let i = 0; ; i++) {
        const s = byName.get(`${side}_cable_g_${i}`);
        if (!s) break;
        segs.push(s);
      }
      const chain = [rootG, ...segs].filter((m): m is GeomMeta => !!m && !!m.pos);
      if (chain.length < 2) return;
      for (const s of segs) hide(s.name);
      const pts = chain.map((m) => new THREE.Vector3(...m.pos!));
      if (end?.pos) {
        // Two coaxial end points: boot tip exit + buried deep inside the rubber boot core so the tube never looks cut off.
        pts.push(new THREE.Vector3(...end.pos), new THREE.Vector3(...end.pos));
      }
      let len = 0;
      for (let i = 1; i < pts.length; i++) len += pts[i].distanceTo(pts[i - 1]);
      const radius = Math.max(0.0025, segs[0]?.size[0] ?? 0.0034) * 1.03;
      const braid = this.harnessBraidTexture(accent, accent2);
      const mat = phys({ map: braid, bumpMap: braid, bumpScale: 0.8, roughness: 0.55, metalness: 0.35, sheen: 0.3, sheenColor: new THREE.Color(0xffffff) });
      const c = this.createCableTube(`${side}_harness_tube`, chain.map((m) => m.id), pts, end ? end.id : -1, end ? end.size[1] || 0.017 : 0, radius, mat, Math.max(8, Math.round(len / 0.009)), 180, 16);
      // crimp ferrules + coloured heat-shrink ID sleeve riding the tube
      const ferrule = (): THREE.Group => {
        const f = new THREE.Group();
        f.add(mesh(cylY(radius + 0.0007, 0.005, 32), silver));
        for (const o of [-0.0026, 0.0026]) f.add(mesh(cylY(radius + 0.00095, 0.0009, 32), silver, 0, o, 0, false));
        return f;
      };
      for (const t of [0.3, 0.55, 0.78]) c.rings.push({ obj: ferrule(), t });
      const sleeve = new THREE.Group();
      sleeve.add(mesh(cylY(radius + 0.00045, 0.012, 32), b.mat(std(sleeveHex, 0.05, 0.5))));
      c.rings.push({ obj: sleeve, t: 0.14 });
      for (const r of c.rings) this.props.add(r.obj);
      this.fillCableTube(c);
    };
    harness('left', sock, '#ef7d1a', '#2f6fe0', 0x2f6fe0);
    harness('right', plug, '#f2c300', null, 0xf2c300);
  }

  /** Woven harness jacket (u along the cable, v around it, 2 repeats): dark weave with helical accent tracers. */
  private harnessBraidTexture(accent: string, accent2: string | null): THREE.Texture {
    return this.tex(`harness_braid_${accent}_${accent2 ?? ''}`, () =>
      canvasTexture(
        256,
        256,
        (g, w) => {
          g.fillStyle = '#1d2024';
          g.fillRect(0, 0, w, w);
          const n = 16;
          const cw = w / n;
          for (let i = 0; i < n; i++) for (let j = 0; j < n; j++) {
            const dirA = (i + j) % 2 === 0;
            const ph = (((i - j) % 16) + 16) % 16;
            const base = dirA && ph < 3 ? accent : dirA && accent2 && ph >= 8 && ph < 10 ? accent2 : dirA ? '#4a4f57' : '#3a3e45';
            const x = i * cw;
            const y = j * cw;
            const grd = dirA ? g.createLinearGradient(x, y, x + cw, y + cw) : g.createLinearGradient(x + cw, y, x, y + cw);
            grd.addColorStop(0, '#15171a');
            grd.addColorStop(0.35, base);
            grd.addColorStop(0.65, base);
            grd.addColorStop(1, '#15171a');
            g.fillStyle = grd;
            g.fillRect(x + 0.6, y + 0.6, cw - 1.2, cw - 1.2);
            g.strokeStyle = 'rgba(255,255,255,0.10)';
            g.lineWidth = 1;
            for (let k = 1; k < 4; k++) {
              g.beginPath();
              if (dirA) {
                g.moveTo(x + (k * cw) / 4, y);
                g.lineTo(x + (k * cw) / 4, y + cw);
              } else {
                g.moveTo(x, y + (k * cw) / 4);
                g.lineTo(x + cw, y + (k * cw) / 4);
              }
              g.stroke();
            }
          }
        },
        { repeat: [1, 2] }
      )
    );
  }

  /** Braided jacket texture (u along the cable, v around it): dark weave with an orange tracer. */
  private braidTexture(): THREE.Texture {
    return this.tex('braid', () =>
      canvasTexture(
        128,
        64,
        (c, w, h) => {
          c.fillStyle = '#1d2026';
          c.fillRect(0, 0, w, h);
          c.lineWidth = 5;
          for (let k = -h; k < w + h; k += 16) {
            c.strokeStyle = 'rgba(120,128,140,0.55)';
            c.beginPath();
            c.moveTo(k, 0);
            c.lineTo(k + h, h);
            c.stroke();
            c.strokeStyle = 'rgba(70,76,86,0.7)';
            c.beginPath();
            c.moveTo(k + h, 0);
            c.lineTo(k, h);
            c.stroke();
          }
          c.fillStyle = 'rgba(234,120,30,0.9)';
          c.fillRect(0, h * 0.42, w, h * 0.12);
        },
        { repeat: [1, 1] }
      )
    );
  }

  /** Preallocates the cable tube; control points are the chain geoms ordered from the strain root (greedy nearest). */
  private buildCable(byName: Map<string, GeomMeta>, hide: (...n: string[]) => void): void {
    const root = byName.get('cable_strain_root');
    const plug = byName.get('cable_plug_tip');
    const segs: GeomMeta[] = [];
    for (const [n, m] of byName) if (/^cable_g_\d+$/.test(n) || n === 'cable_collar_mid') segs.push(m);
    if (!root || !root.pos || segs.length < 2) return;
    // chain order from the root by nearest neighbour on the initial pose
    const ordered: GeomMeta[] = [root];
    const left = segs.filter((m) => m.pos);
    while (left.length) {
      const p = ordered[ordered.length - 1].pos!;
      let bi = 0;
      let bd = Infinity;
      left.forEach((m, i) => {
        const d = Math.hypot(m.pos![0] - p[0], m.pos![1] - p[1], m.pos![2] - p[2]);
        if (d < bd) {
          bd = d;
          bi = i;
        }
      });
      ordered.push(left.splice(bi, 1)[0]);
    }
    for (const m of segs) if (m.name.startsWith('cable_g_')) hide(m.name);
    const radius = Math.max(0.0025, segs.find((m) => m.type === 3)?.size[0] ?? 0.0032) * 1.03;
    const pts = ordered.map((m) => new THREE.Vector3(...m.pos!));
    if (plug && plug.pos) pts.push(new THREE.Vector3(...plug.pos));
    const braid = this.braidTexture();
    const mat = this.propBag.mat(std(0xffffff, 0.15, 0.55, { map: braid, bumpMap: braid, bumpScale: 0.6 }));
    this.createCableTube('cable_tube', ordered.map((m) => m.id), pts, plug ? plug.id : -1, plug ? plug.size[1] || 0.011 : 0, radius, mat, 70);
  }

  /** Preallocates one dynamic tube (S x R grid) whose spline runs through `pts`, registers it and fills it once. */
  private createCableTube(
    name: string,
    ids: number[],
    pts: THREE.Vector3[],
    plugId: number,
    plugHalfY: number,
    radius: number,
    mat: THREE.Material,
    uRepeat: number,
    S = 160,
    R = 12
  ): CableTube {
    const curve = new THREE.CatmullRomCurve3(pts, false, 'centripetal', 0.5);
    const geo = this.propBag.geo(new THREE.BufferGeometry());
    const nv = (S + 1) * (R + 1);
    geo.setAttribute('position', new THREE.BufferAttribute(new Float32Array(nv * 3), 3).setUsage(THREE.DynamicDrawUsage));
    geo.setAttribute('normal', new THREE.BufferAttribute(new Float32Array(nv * 3), 3).setUsage(THREE.DynamicDrawUsage));
    const uv = new Float32Array(nv * 2);
    for (let i = 0; i <= S; i++) for (let j = 0; j <= R; j++) {
      const k = i * (R + 1) + j;
      uv[k * 2] = (i / S) * uRepeat;
      uv[k * 2 + 1] = j / R;
    }
    geo.setAttribute('uv', new THREE.BufferAttribute(uv, 2));
    const idx: number[] = [];
    for (let i = 0; i < S; i++) for (let j = 0; j < R; j++) {
      const a = i * (R + 1) + j;
      const b2 = (i + 1) * (R + 1) + j;
      idx.push(a, b2, a + 1, b2, b2 + 1, a + 1);
    }
    geo.setIndex(idx);
    const tube = new THREE.Mesh(geo, mat);
    tube.name = name;
    tube.castShadow = true;
    tube.receiveShadow = true;
    tube.frustumCulled = false;
    this.props.add(tube);
    const c: CableTube = {
      ids,
      plugId,
      plugHalfY,
      pts,
      curve,
      geo,
      samples: Array.from({ length: S + 1 }, () => new THREE.Vector3()),
      radius,
      radial: R,
      rings: [],
    };
    this.cables.push(c);
    this.fillCableTube(c);
    return c;
  }

  /** Live control points from geomPos (+ plug back face from geomMat), then rewrites the tube in place. */
  private updateCable(
    gp: ArrayLike<number>,
    gm: ArrayLike<number>,
    guidedPlugPos?: [number, number, number] | null,
    guidedPlugAxisY?: [number, number, number] | null
  ): void {
    for (const c of this.cables) this.updateCableTube(c, gp, gm, guidedPlugPos, guidedPlugAxisY);
  }

  private updateCableTube(
    c: CableTube,
    gp: ArrayLike<number>,
    gm: ArrayLike<number>,
    guidedPlugPos?: [number, number, number] | null,
    guidedPlugAxisY?: [number, number, number] | null
  ): void {
    for (let k = 0; k < c.ids.length; k++) {
      const i = c.ids[k];
      if (i * 3 + 2 >= gp.length) return;
      c.pts[k].set(gp[i * 3], gp[i * 3 + 1], gp[i * 3 + 2]);
    }
    if (c.plugId >= 0 && c.pts.length > c.ids.length) {
      const i = c.plugId;
      const o = i * 9;
      if (i * 3 + 2 >= gp.length || o + 8 >= gm.length) return;
      const prev = c.pts[c.ids.length - 1];
      const useGuided = guidedPlugPos && guidedPlugAxisY && i === this.plugGeomId;
      const px = useGuided ? guidedPlugPos[0] : gp[i * 3];
      const py = useGuided ? guidedPlugPos[1] : gp[i * 3 + 1];
      const pz = useGuided ? guidedPlugPos[2] : gp[i * 3 + 2];
      // plug local Y axis in world = matrix column 1; the cable enters on the face nearer the previous segment
      const uyx = useGuided ? guidedPlugAxisY[0] : gm[o + 1];
      const uyy = useGuided ? guidedPlugAxisY[1] : gm[o + 4];
      const uyz = useGuided ? guidedPlugAxisY[2] : gm[o + 7];
      const ax = uyx * c.plugHalfY;
      const ay = uyy * c.plugHalfY;
      const az = uyz * c.plugHalfY;
      const dPlus = (px + ax - prev.x) ** 2 + (py + ay - prev.y) ** 2 + (pz + az - prev.z) ** 2;
      const dMinus = (px - ax - prev.x) ** 2 + (py - ay - prev.y) ** 2 + (pz - az - prev.z) ** 2;
      const s = dPlus <= dMinus ? 1 : -1;
      if (c.pts.length >= c.ids.length + 2) {
        // Coaxial 2-point boot entry: pass straight through the rubber boot tip (+14 mm) and terminate buried inside (+2 mm).
        const tipDist = c.plugHalfY + 0.014;
        const coreDist = c.plugHalfY + 0.002;
        c.pts[c.pts.length - 2].set(px + s * uyx * tipDist, py + s * uyy * tipDist, pz + s * uyz * tipDist);
        c.pts[c.pts.length - 1].set(px + s * uyx * coreDist, py + s * uyy * coreDist, pz + s * uyz * coreDist);
      } else {
        c.pts[c.pts.length - 1].set(px + s * ax, py + s * ay, pz + s * az);
      }
    }
    this.fillCableTube(c);
  }

  private fillCableTube(c: CableTube): void {
    const S = c.samples.length - 1;
    const R = c.radial;
    // Prevent Catmull-Rom spline overshoot from dipping the braided jacket or ferrules below the catch mat (z=0.0026 m).
    const minCenterZ = 0.0048 + c.radius;
    for (let i = 0; i <= S; i++) {
      c.curve.getPoint(i / S, c.samples[i]);
      if (c.samples[i].z < minCenterZ) c.samples[i].z = minCenterZ;
    }
    const pos = c.geo.getAttribute('position') as THREE.BufferAttribute;
    const nor = c.geo.getAttribute('normal') as THREE.BufferAttribute;
    const P = pos.array as Float32Array;
    const N = nor.array as Float32Array;
    const t = _cv.t;
    const n = _cv.n;
    const bn = _cv.b;
    for (let i = 0; i <= S; i++) {
      const a = c.samples[Math.max(0, i - 1)];
      const z = c.samples[Math.min(S, i + 1)];
      t.subVectors(z, a);
      if (t.lengthSq() < 1e-14) t.set(0, -1, 0);
      t.normalize();
      if (i === 0) {
        // initial normal: world axis least aligned with the tangent
        const ax = Math.abs(t.x);
        const ay = Math.abs(t.y);
        const az = Math.abs(t.z);
        n.set(ax <= ay && ax <= az ? 1 : 0, ay < ax && ay <= az ? 1 : 0, az < ax && az < ay ? 1 : 0);
      }
      // parallel transport: remove the tangent component of the previous normal
      n.addScaledVector(t, -n.dot(t));
      if (n.lengthSq() < 1e-12) n.set(t.z, 0, -t.x);
      n.normalize();
      bn.crossVectors(t, n);
      const p = c.samples[i];
      for (let j = 0; j <= R; j++) {
        const th = (j / R) * Math.PI * 2;
        const cs = Math.cos(th);
        const sn = Math.sin(th);
        const nx = n.x * cs + bn.x * sn;
        const ny = n.y * cs + bn.y * sn;
        const nz = n.z * cs + bn.z * sn;
        const k = (i * (R + 1) + j) * 3;
        N[k] = nx;
        N[k + 1] = ny;
        N[k + 2] = nz;
        P[k] = p.x + nx * c.radius;
        P[k + 1] = p.y + ny * c.radius;
        P[k + 2] = p.z + nz * c.radius;
      }
    }
    pos.needsUpdate = true;
    nor.needsUpdate = true;
    for (const r of c.rings) {
      const i = Math.round(Math.min(1, Math.max(0, r.t)) * S);
      t.subVectors(c.samples[Math.min(S, i + 1)], c.samples[Math.max(0, i - 1)]);
      if (t.lengthSq() < 1e-14) continue;
      r.obj.position.copy(c.samples[i]);
      r.obj.quaternion.setFromUnitVectors(_cv.up, t.normalize());
    }
  }

  // ---------------------------------------------------------------- failure visualization

  /** Builds the reusable failure FX pools once (shared bag; all under root -> excluded from policy_cam). */
  private buildFailureFx(): void {
    const b = this.shared;
    this.failFx.name = 'failure_fx';
    const add = (color: number, opacity: number, extra: THREE.MeshBasicMaterialParameters = {}) =>
      b.mat(new THREE.MeshBasicMaterial({ color, transparent: true, opacity, depthWrite: false, toneMapped: false, side: THREE.DoubleSide, ...extra }));

    // coffee splash droplets (ballistic, settle on the mat)
    const dropGeo = b.geo(new THREE.SphereGeometry(0.0024, 10, 8));
    const espresso = b.mat(new THREE.MeshPhysicalMaterial({ color: 0x2b1306, roughness: 0.1, clearcoat: 1 }));
    const cremaDrop = b.mat(new THREE.MeshPhysicalMaterial({ color: 0xc08a4e, roughness: 0.3, clearcoat: 0.6 }));
    this.dropFluidMat = espresso;
    this.dropFoamMat = cremaDrop;
    for (let i = 0; i < 28; i++) {
      const m = new THREE.Mesh(dropGeo, i % 4 === 3 ? cremaDrop : espresso);
      m.castShadow = false;
      this.splash.add(m);
      this.droplets.push({ mesh: m, vel: new THREE.Vector3(), p0: new THREE.Vector3(), settled: false });
    }
    this.splash.visible = false;

    // glossy multi-lobed fluid puddle + foam rim + 4 splatter drops (XY plane, origin = puddle centre)
    const lobed = (R: number, seed: number): THREE.Shape => {
      const sh = new THREE.Shape();
      const n = 72;
      for (let i = 0; i <= n; i++) {
        const a = (i / n) * Math.PI * 2;
        const k = 1 + 0.17 * Math.sin(3 * a + seed) + 0.09 * Math.sin(5 * a + seed * 1.7) + 0.05 * Math.cos(7 * a);
        const x = Math.cos(a) * R * k * 1.15;
        const y = Math.sin(a) * R * k * 0.92;
        if (i === 0) sh.moveTo(x, y);
        else sh.lineTo(x, y);
      }
      return sh;
    };
    const puddleMat = b.mat(new THREE.MeshPhysicalMaterial({ color: 0x241006, roughness: 0.08, clearcoat: 1.0, clearcoatRoughness: 0.04, metalness: 0 }));
    const foamMat = b.mat(new THREE.MeshPhysicalMaterial({ color: 0xc08a4e, roughness: 0.45, clearcoat: 0.4 }));
    this.puddleMat = puddleMat;
    this.foamMat = foamMat;
    const foam = new THREE.Mesh(b.geo(new THREE.ShapeGeometry(lobed(0.044, 0.6), 1)), foamMat);
    foam.position.z = -0.0003;
    const pool = new THREE.Mesh(b.geo(new THREE.ShapeGeometry(lobed(0.041, 0.6), 1)), puddleMat);
    this.puddle.add(foam, pool);
    for (const [x, y, r] of [[0.062, 0.018, 0.0055], [-0.046, 0.04, 0.004], [0.018, -0.054, 0.0048], [-0.058, -0.024, 0.0035]]) {
      const d = new THREE.Mesh(b.geo(new THREE.CircleGeometry(r, 18)), puddleMat);
      d.position.set(x, y, 0);
      this.puddle.add(d);
    }
    this.puddle.traverse((o) => {
      const m = o as THREE.Mesh;
      if (m.isMesh) {
        m.receiveShadow = true;
        m.castShadow = false;
      }
    });
    this.puddle.visible = false;

    // vacuum air-leak vortex: 3 concentric rings + 8 inward radial streaks
    const cyan = add(0x67e8f9, 0.8, { blending: THREE.AdditiveBlending });
    const white = add(0xf0fdff, 0.7, { blending: THREE.AdditiveBlending });
    this.vortexMats = [cyan, white];
    for (let i = 0; i < 3; i++) {
      const ring = new THREE.Mesh(b.geo(new THREE.RingGeometry(0.92, 1, 48)), i === 1 ? white : cyan);
      ring.renderOrder = 22;
      this.vortex.add(ring);
      this.vortexRings.push(ring);
    }
    const streakGeo = b.geo(new THREE.PlaneGeometry(0.012, 0.0014));
    for (let i = 0; i < 8; i++) {
      const s = new THREE.Mesh(streakGeo, white);
      s.rotation.z = (i / 8) * Math.PI * 2;
      s.renderOrder = 22;
      this.vortexSpin.add(s);
      this.vortexStreaks.push(s);
    }
    this.vortex.add(this.vortexSpin);
    this.vortex.visible = false;

    // collision: 18 spark streaks + 2 crimson shockwave rings
    this.sparkMat = add(0xffb020, 1, { blending: THREE.AdditiveBlending });
    const sparkGeo = b.geo(new THREE.BoxGeometry(0.0011, 0.0011, 0.013));
    for (let i = 0; i < 18; i++) {
      const m = new THREE.Mesh(sparkGeo, i % 3 === 0 ? add(0xfff1a8, 1, { blending: THREE.AdditiveBlending }) : this.sparkMat);
      m.renderOrder = 22;
      this.crash.add(m);
      this.sparks.push({ mesh: m, vel: new THREE.Vector3(), p0: new THREE.Vector3() });
    }
    const shockGeo = b.geo(new THREE.RingGeometry(0.86, 1, 56));
    for (let i = 0; i < 2; i++) {
      const ring = new THREE.Mesh(shockGeo, add(0xdc2626, 0.8, { blending: THREE.AdditiveBlending }));
      ring.renderOrder = 22;
      if (i === 1) ring.rotation.x = Math.PI / 2; // vertical (divider plane XZ)
      this.crash.add(ring);
      this.shockRings.push(ring);
    }
    this.crash.visible = false;

    // blind-miss ghost silhouettes + amber delta vector
    const ghostMat = add(0x22d3ee, 0.5, { wireframe: true });
    const ghostCup = new THREE.CylinderGeometry(CUP_RT, CUP_RB, CUP_HZ * 2, 20, 4, true);
    ghostCup.rotateX(Math.PI / 2);
    this.ghostCup = new THREE.Mesh(b.geo(ghostCup), ghostMat);
    this.ghostBox = new THREE.Mesh(b.geo(new THREE.BoxGeometry(1, 1, 1, 4, 4, 2)), ghostMat);
    const lineGeo = b.geo(new THREE.BufferGeometry());
    lineGeo.setAttribute('position', new THREE.Float32BufferAttribute([0, 0, 0, 0.01, 0, 0], 3));
    const lineMat = b.mat(new THREE.LineDashedMaterial({ color: 0xfbbf24, dashSize: 0.006, gapSize: 0.004, transparent: true, opacity: 0.95, depthWrite: false, toneMapped: false }));
    this.ghostLine = new THREE.Line(lineGeo, lineMat);
    this.ghostLine.renderOrder = 22;
    const endMat = add(0xfbbf24, 0.9);
    this.ghostEnd = new THREE.Mesh(b.geo(new THREE.RingGeometry(0.0035, 0.0055, 24)), endMat);
    this.ghostEnd.renderOrder = 22;
    this.ghostMats = [ghostMat, lineMat, endMat];
    for (const o of [this.ghostCup, this.ghostBox, this.ghostEnd]) o.renderOrder = 21;
    this.ghost.add(this.ghostCup, this.ghostBox, this.ghostLine, this.ghostEnd);
    this.ghost.visible = false;

    // ArUco missing-tag corner bracket (4 L corners, unit half-size 1 -> scaled per scene)
    this.arucoMat = add(0xef4444, 0.9);
    const barGeo = b.geo(new THREE.PlaneGeometry(0.4, 0.07));
    for (const [sx, sy] of [[1, 1], [-1, 1], [-1, -1], [1, -1]]) {
      const h = new THREE.Mesh(barGeo, this.arucoMat);
      h.position.set(sx * 0.8, sy * 1, 0);
      const v = new THREE.Mesh(barGeo, this.arucoMat);
      v.rotation.z = Math.PI / 2;
      v.position.set(sx * 1, sy * 0.8, 0);
      h.renderOrder = v.renderOrder = 22;
      this.aruco.add(h, v);
    }
    this.aruco.visible = false;

    // PCB wrong tool: crimson ring + cross tick at the board
    this.toolMismatchMat = add(0xef4444, 0.9);
    const tmRing = new THREE.Mesh(b.geo(new THREE.RingGeometry(0.034, 0.038, 48)), this.toolMismatchMat);
    const tick = b.geo(new THREE.PlaneGeometry(0.05, 0.0026));
    const t1 = new THREE.Mesh(tick, this.toolMismatchMat);
    t1.rotation.z = Math.PI / 4;
    const t2 = new THREE.Mesh(tick, this.toolMismatchMat);
    t2.rotation.z = -Math.PI / 4;
    for (const m of [tmRing, t1, t2]) m.renderOrder = 22;
    this.toolMismatch.add(tmRing, t1, t2);
    this.toolMismatch.position.set(0.23, -0.14, 0.012);
    this.toolMismatch.visible = false;

    // ION OOM: red warning halo around the wrist reCamera
    const glow = this.glowTexture();
    for (let i = 0; i < 2; i++) {
      const sm = b.mat(new THREE.SpriteMaterial({ map: glow, color: i === 0 ? 0xef4444 : 0xfca5a5, transparent: true, opacity: 0.8, depthWrite: false, depthTest: false, blending: THREE.AdditiveBlending, toneMapped: false }));
      const sp = new THREE.Sprite(sm);
      sp.renderOrder = 23;
      this.ionHalo.add(sp);
      this.ionSprites.push(sp);
    }
    this.ionRingMat = add(0xef4444, 0.85, { blending: THREE.AdditiveBlending });
    const ionRing = new THREE.Mesh(b.geo(new THREE.TorusGeometry(0.034, 0.0016, 8, 48)), this.ionRingMat);
    ionRing.renderOrder = 23;
    this.ionHalo.add(ionRing);
    this.ionHalo.visible = false;

    // generic static pulse (pre-snapshot failures: mask_unsupported, keepout_intercepted, ...)
    const pulseGeo = b.geo(new THREE.RingGeometry(0.88, 1, 48));
    for (let i = 0; i < 3; i++) {
      const ring = new THREE.Mesh(pulseGeo, add(0xef4444, 0.8, { blending: THREE.AdditiveBlending }));
      ring.renderOrder = 22;
      this.staticPulse.add(ring);
      this.staticRings.push(ring);
    }
    this.staticGlow = new THREE.Sprite(
      b.mat(new THREE.SpriteMaterial({ map: glow, color: 0xf87171, transparent: true, opacity: 0.7, depthWrite: false, depthTest: false, blending: THREE.AdditiveBlending, toneMapped: false }))
    );
    this.staticGlow.renderOrder = 23;
    this.staticPulse.add(this.staticGlow);
    this.staticPulse.visible = false;

    // mid-run COLLISION_HOLD torque-shield pulse
    const holdRingGeo = b.geo(new THREE.RingGeometry(0.84, 1, 48));
    for (let i = 0; i < 2; i++) {
      const ring = new THREE.Mesh(
        holdRingGeo,
        add(i === 0 ? 0xf59e0b : 0xfbbf24, 0.9, { blending: THREE.AdditiveBlending })
      );
      ring.renderOrder = 23;
      this.holdShield.add(ring);
      this.holdRings.push(ring);
    }
    const holdTex = this.makeHoldBadgeTexture();
    const holdBadge = new THREE.Sprite(
      b.mat(
        new THREE.SpriteMaterial({
          map: holdTex,
          transparent: true,
          depthTest: false,
          depthWrite: false,
          toneMapped: false,
        })
      )
    );
    holdBadge.position.set(0, 0, 0.055);
    holdBadge.scale.set(0.185, 0.032, 1);
    holdBadge.renderOrder = 30;
    this.holdBadge = holdBadge;
    this.holdShield.add(holdBadge);
    this.holdShield.position.set(0.192, -0.038, 0.105);
    this.holdShield.visible = false;

    this.failFx.add(
      this.splash,
      this.puddle,
      this.vortex,
      this.crash,
      this.ghost,
      this.aruco,
      this.toolMismatch,
      this.ionHalo,
      this.staticPulse,
      this.holdShield
    );
  }

  private makeHoldBadgeTexture(): THREE.CanvasTexture {
    const lang = getLang();
    const label = pick('⏸ 力矩驻留 · 等待滑台缩回', '⏸ COLLISION_HOLD · 0.6s Wait');
    const tex = canvasTexture(480, 84, (c, w, h) => {
      c.clearRect(0, 0, w, h);
      const pad = 5;
      c.beginPath();
      c.roundRect(pad, pad, w - pad * 2, h - pad * 2, 18);
      c.fillStyle = 'rgba(28, 19, 8, 0.92)';
      c.fill();
      c.lineWidth = 3;
      c.strokeStyle = '#f59e0b';
      c.stroke();
      c.fillStyle = '#fef3c7';
      c.textAlign = 'center';
      c.textBaseline = 'middle';
      const maxW = w - pad * 2 - 28;
      let fontPx = 22;
      c.font = `700 ${fontPx}px system-ui, -apple-system, "PingFang SC", "Microsoft YaHei", sans-serif`;
      while (fontPx > 16 && c.measureText(label).width > maxW) {
        fontPx -= 1;
        c.font = `700 ${fontPx}px system-ui, -apple-system, "PingFang SC", "Microsoft YaHei", sans-serif`;
      }
      c.fillText(label, w / 2, h / 2 + 1);
    });
    this.holdBadgeTex?.dispose();
    this.holdBadgeTex = tex;
    this.holdBadgeLang = lang;
    return tex;
  }

  /** Applies io-driven failure state from one snapshot (latches bursts on rising edges). */
  private updateFailureFx(snap: SimSnapshot, io: Record<string, boolean | number>): void {
    if (snap.simTimeS <= 1e-6) {
      this.clearFailureFx();
      return;
    }
    const gp = snap.geomPos;
    const ci = this.cupGeomId;
    if (ci >= 0 && gp && ci * 3 + 2 < gp.length) {
      this.cupWorld.set(gp[ci * 3], gp[ci * 3 + 1], gp[ci * 3 + 2]);
      this.cupRestDrop = Math.max(0, this.cupWorld.z - CUP_HZ);
      if (this.cupTilt > 0) this.applyCupTilt(this.cupTilt);
    }

    // paper cup crush / tip
    this.cupCrushTarget = Math.min(1, Math.max(0, Number(io['cup_crush'] ?? 0) || 0));
    this.cupTiltTarget = ioFlag(io, 'cup_tipped') ? 1 : 0;
    if (ioFlag(io, 'cup_spilled') && this.spillT < 0) {
      const sx = ioNum(io, 'spill_x');
      const sy = ioNum(io, 'spill_y');
      const sz = ioNum(io, 'spill_z');
      const sHex = ioNum(io, 'spill_hex');
      const origin: [number, number, number] | undefined =
        sx !== null && sy !== null ? [sx, sy, sz ?? this.cupWorld.z] : undefined;
      this.startSpill(origin, sHex ?? undefined);
    }

    // vacuum leak at the nozzle (clamped down onto the leaking surface)
    if (ioFlag(io, 'suction_leak')) {
      const tcp = snap.tcp;
      let x = 0.27;
      let y = -0.1;
      let z = 0.072;
      if (tcp && tcp.length === 3) {
        [x, y, z] = tcp;
        z = this.kind === 'coffee' ? Math.min(z, this.cupWorld.z + CUP_HZ + 0.004) : Math.min(z, 0.03);
      } else {
        const ax = ioNum(io, 'actual_x');
        const ay = ioNum(io, 'actual_y');
        if (ax !== null && ay !== null) {
          x = ax;
          y = ay;
          z = this.kind === 'coffee' ? 0.072 : 0.02;
        }
      }
      this.vortex.position.set(x, y, z);
      this.vortex.visible = true;
    } else {
      this.vortex.visible = false;
    }

    // collision burst at crash_x/y/z (re-burst when the point changes)
    const cx = ioNum(io, 'crash_x');
    const cy = ioNum(io, 'crash_y');
    const cz = ioNum(io, 'crash_z');
    if (cx !== null && cy !== null && cz !== null) {
      const key = `${cx.toFixed(4)},${cy.toFixed(4)},${cz.toFixed(4)}`;
      if (key !== this.crashKey) {
        this.crashKey = key;
        this.startCrash(cx, cy, cz);
      }
    } else if (this.crashKey) {
      this.crashKey = '';
      this.crashPos = null;
      this.crashT = -1;
      this.crash.visible = false;
      this.flashObstacle(0);
    }

    // blind miss ghost + offset vector, ArUco bracket
    const nx = ioNum(io, 'nominal_x');
    const ny = ioNum(io, 'nominal_y');
    const ax = ioNum(io, 'actual_x');
    const ay = ioNum(io, 'actual_y');
    if (ioFlag(io, 'blind_miss') && nx !== null && ny !== null) {
      this.showGhost(nx, ny, ax ?? nx, ay ?? ny, this.activeTargetGeom);
    } else {
      this.ghost.visible = false;
    }
    if (ioFlag(io, 'aruco_fail') && ax !== null && ay !== null) {
      this.showAruco(ax, ay, this.activeTargetGeom);
    } else {
      this.aruco.visible = false;
    }

    if (ioFlag(io, 'pcb_tool_mismatch')) {
      const tmx = ioNum(io, 'tool_mismatch_x') ?? 0.23;
      const tmy = ioNum(io, 'tool_mismatch_y') ?? -0.14;
      const tmz = ioNum(io, 'tool_mismatch_z') ?? 0.012;
      this.showToolMismatch(tmx, tmy, tmz, this.activeTargetGeom);
    } else {
      this.toolMismatch.visible = false;
    }
    const alarm = ioFlag(io, 'ng_mixed_in_pass');
    if (!alarm && this.passAlarm) this.restoreBinLiners();
    this.passAlarm = alarm;
    if (ioFlag(io, 'ion_oom')) this.showIonHalo([0.16, 0.0, 0.34]);

    const holdActive = Boolean(snap.guardStatus?.collision_hold) || ioFlag(io, 'collision_hold_active');
    if (holdActive) {
      if (!this.holdShield.visible) this.holdT = 0;
      if (this.holdBadge && this.holdBadgeLang !== getLang()) {
        const mat = this.holdBadge.material as THREE.SpriteMaterial;
        mat.map = this.makeHoldBadgeTexture();
        mat.needsUpdate = true;
      }
      const tcp = snap.tcp;
      if (tcp && tcp.length === 3 && tcp.every(Number.isFinite)) {
        this.holdShield.position.set(tcp[0], tcp[1], Math.max(0.06, tcp[2]));
      } else {
        this.holdShield.position.set(0.192, -0.038, 0.105);
      }
      this.holdShield.visible = true;
    } else {
      this.holdShield.visible = false;
    }

    this.updateParamFxVisibility();
  }

  private startSpill(originMj?: [number, number, number], fluidHex?: number, foamHex?: number): void {
    this.spillT = 0;
    this.puddleT = 0;
    const fHex = fluidHex ?? 0x241006;
    const fmHex = foamHex ?? 0xc08a4e;
    if (this.puddleMat) this.puddleMat.color.setHex(fHex);
    if (this.dropFluidMat) this.dropFluidMat.color.setHex(fHex);
    if (this.foamMat) this.foamMat.color.setHex(fmHex);
    if (this.dropFoamMat) this.dropFoamMat.color.setHex(fmHex);

    const ox = originMj?.[0] ?? this.cupWorld.x;
    const oy = originMj?.[1] ?? this.cupWorld.y;
    const oz = originMj?.[2] !== undefined ? Math.max(originMj[2], this.cupGeomId >= 0 ? this.cupWorld.z : originMj[2]) : this.cupWorld.z;
    const rim = new THREE.Vector3(ox, oy, Math.max(0.03, oz + CUP_HZ));
    this.cupRestDrop = Math.max(0, this.cupWorld.z - CUP_HZ);
    for (let i = 0; i < this.droplets.length; i++) {
      const d = this.droplets[i];
      const a = (i / this.droplets.length) * Math.PI * 2 + Math.random() * 0.4;
      const sp = 0.08 + Math.random() * 0.2;
      // bias toward +X (the cup tips away from the robot)
      d.vel.set(Math.cos(a) * sp + 0.08, Math.sin(a) * sp * 0.8, 0.3 + Math.random() * 0.5);
      d.p0.set(rim.x + Math.cos(a) * CUP_RT * 0.7, rim.y + Math.sin(a) * CUP_RT * 0.5, rim.z);
      d.settled = false;
      d.mesh.position.copy(d.p0);
      const s = 0.7 + Math.random() * 0.7;
      d.mesh.scale.set(s, s, s);
      d.mesh.visible = true;
    }
    this.splash.visible = true;
    // puddle just above the ESD mat (or the pickup mat where it overlaps)
    let z = 0.0018;
    const pr = this.pickupRect;
    if (pr && Math.abs(rim.x - pr[0]) < pr[2] + 0.05 && Math.abs(rim.y - pr[1]) < pr[3] + 0.05) z = Math.max(z, pr[4] + 0.0012);
    this.puddle.position.set(rim.x, rim.y, z);
    this.puddle.rotation.z = 0.35;
    this.puddle.scale.setScalar(0.05);
    this.puddle.visible = true;
  }

  private startCrash(x: number, y: number, z: number): void {
    this.crashT = 0;
    this.crashPos = [x, y, z];
    this.crash.position.set(0, 0, 0);
    for (const s of this.sparks) {
      const a = Math.random() * Math.PI * 2;
      const el = 0.25 + Math.random() * 1.1;
      const sp = 0.45 + Math.random() * 0.75;
      s.vel.set(Math.cos(a) * Math.cos(el) * sp, Math.sin(a) * Math.cos(el) * sp, Math.sin(el) * sp);
      s.p0.set(x, y, z);
      s.mesh.position.copy(s.p0);
      s.mesh.visible = true;
    }
    for (const r of this.shockRings) r.position.set(x, y, z);
    this.crash.visible = true;
  }

  private showGhost(nx: number, ny: number, ax: number, ay: number, targetGeom?: string): void {
    const meta =
      (targetGeom ? this.metasByName.get(targetGeom) : undefined) ??
      this.metasByName.get('cup') ??
      this.metasByName.get('pcb') ??
      this.metasByName.get('cube') ??
      this.metasByName.get('carrier_base');
    const isCyl = meta ? meta.name === 'cup' || meta.type === 5 : this.kind === 'coffee';
    if (isCyl) {
      if (this.ghostCup) {
        this.ghostCup.visible = true;
        if (meta && meta.name !== 'cup') {
          const rScale = (meta.size[0] || CUP_RT) / CUP_RT;
          const hScale = (meta.size[1] || CUP_HZ) / CUP_HZ;
          this.ghostCup.scale.set(rScale, rScale, hScale);
        } else {
          this.ghostCup.scale.set(1, 1, 1);
        }
        this.ghostCup.position.set(nx, ny, Math.max(0.035, meta?.size[1] || CUP_HZ));
      }
      if (this.ghostBox) this.ghostBox.visible = false;
    } else {
      if (this.ghostCup) this.ghostCup.visible = false;
      if (this.ghostBox) {
        const hx = meta?.size[0] || (this.kind === 'so101' ? 0.015 : 0.03);
        const hy = meta?.size[1] || (this.kind === 'so101' ? 0.015 : 0.022);
        const hz = meta?.size[2] || (this.kind === 'so101' ? 0.015 : 0.003);
        this.ghostBox.visible = true;
        this.ghostBox.scale.set(hx * 2, hy * 2, Math.max(0.004, hz * 2));
        this.ghostBox.position.set(nx, ny, Math.max(0.012, hz + 0.003));
      }
    }
    if (this.ghostLine) {
      const pos = this.ghostLine.geometry.getAttribute('position') as THREE.BufferAttribute;
      pos.setXYZ(0, nx, ny, 0.004);
      pos.setXYZ(1, ax, ay, 0.004);
      pos.needsUpdate = true;
      this.ghostLine.geometry.computeBoundingSphere();
      this.ghostLine.computeLineDistances();
    }
    this.ghostEnd?.position.set(ax, ay, 0.0042);
    this.ghost.visible = true;
  }

  private showAruco(x: number, y: number, targetGeom?: string): void {
    const meta =
      (targetGeom ? this.metasByName.get(targetGeom) : undefined) ??
      this.metasByName.get('cup') ??
      this.metasByName.get('pcb') ??
      this.metasByName.get('cube') ??
      this.metasByName.get('carrier_base');
    const isCup = meta ? meta.name === 'cup' : this.kind === 'coffee';
    const half = isCup
      ? 0.036
      : Math.max(0.024, Math.min(0.065, Math.max(meta?.size[0] ?? 0.03, meta?.size[1] ?? 0.022) * 1.45));
    const z = isCup
      ? 0.074
      : meta?.name === 'cube'
        ? 0.035
        : meta?.name === 'carrier_base'
          ? 0.028
          : 0.012;
    this.aruco.position.set(x, y, z);
    this.aruco.userData.half = half;
    this.aruco.scale.set(half, half, 1);
    this.aruco.visible = true;
  }

  private showToolMismatch(x: number, y: number, z: number, targetGeom?: string): void {
    const tg = targetGeom ?? this.activeTargetGeom;
    const meta = tg ? this.metasByName.get(tg) : undefined;
    const base =
      tg === 'screw1_head' || tg === 'screw2_head' || (meta && (meta.size[0] || 0) > 0 && (meta.size[0] || 0) < 0.015)
        ? 0.55
        : tg === 'cube'
          ? 0.78
          : 1.0;
    this.toolMismatchBaseScale = base;
    this.toolMismatch.position.set(x, y, z);
    this.toolMismatch.scale.set(base, base, 1);
    this.toolMismatch.visible = true;
  }

  private showIonHalo(p: [number, number, number]): void {
    this.ionHalo.position.set(p[0], p[1], p[2]);
    this.ionHalo.visible = true;
  }

  private showStaticPulse(p: [number, number, number]): void {
    this.staticPulse.position.set(p[0], p[1], p[2]);
    this.staticT = 0;
    this.staticPulse.visible = true;
  }

  private flashObstacle(k: number, obstacleGeom?: string): void {
    if (this.obstacleMats.length === 0) return;
    if (k <= 0) {
      for (const o of this.obstacleMats) {
        o.mat.emissive.setHex(o.baseEmissive);
        o.mat.emissiveIntensity = o.baseIntensity;
      }
      return;
    }
    let target = obstacleGeom ? this.obstacleMats.find((o) => o.name === obstacleGeom) : undefined;
    if (!target && this.crashPos) {
      let bestDist = 0.28;
      const gp = this.lastGeomPos;
      for (const o of this.obstacleMats) {
        const p =
          gp && o.geomId >= 0 && o.geomId * 3 + 2 < gp.length
            ? [gp[o.geomId * 3], gp[o.geomId * 3 + 1], gp[o.geomId * 3 + 2]]
            : o.fallbackPos;
        const d = Math.hypot(p[0] - this.crashPos[0], p[1] - this.crashPos[1], p[2] - this.crashPos[2]);
        if (d <= bestDist) {
          bestDist = d;
          target = o;
        }
      }
    }
    if (!target) {
      target = this.obstacleMats.find((o) => o.name === 'divider_wall');
    }
    for (const o of this.obstacleMats) {
      if (o === target) {
        o.mat.emissive.setHex(0xdc2626);
        o.mat.emissiveIntensity = k;
      } else {
        o.mat.emissive.setHex(o.baseEmissive);
        o.mat.emissiveIntensity = o.baseIntensity;
      }
    }
  }

  private restoreBinLiners(): void {
    for (const entry of this.binLiners.values()) {
      entry.mat.color.setHex(entry.baseHex);
      entry.mat.emissive.setHex(0x000000);
      entry.mat.emissiveIntensity = 0;
    }
  }

  private anyFailureFxVisible(): boolean {
    return (
      this.cupCrushTarget > 0 ||
      this.cupTiltTarget > 0 ||
      this.splash.visible ||
      this.puddle.visible ||
      this.vortex.visible ||
      this.crash.visible ||
      this.ghost.visible ||
      this.aruco.visible ||
      this.toolMismatch.visible ||
      this.passAlarm ||
      this.ionHalo.visible ||
      this.holdShield.visible
    );
  }

  /**
   * Visual pulse for failures that may resolve before any snapshot carries failure io
   * (ion_oom, mask_unsupported, keepout_intercepted, ...). io-driven effects already on screen are kept.
   */
  triggerStaticFailureFx(spec: FailureVisualSpec): void {
    const f = spec.focusMj;
    const params = spec.params;
    this.activeTargetGeom = params?.targetGeom;
    this.activeObstacleGeom = params?.obstacleGeom;
    switch (spec.archetype) {
      case 'resource_overflow':
        this.showIonHalo(f);
        break;
      case 'perception_reject':
        if (spec.kind === 'aruco_no_tag') {
          this.showAruco(f[0], f[1], params?.targetGeom);
        } else {
          this.showStaticPulse(f);
        }
        break;
      case 'pose_offset_miss':
        if (params?.nominalMj && params?.actualMj) {
          this.showGhost(
            params.nominalMj[0],
            params.nominalMj[1],
            params.actualMj[0],
            params.actualMj[1],
            params.targetGeom
          );
        } else if (!params?.withVacuumLeak) {
          this.showStaticPulse(f);
        }
        if (params?.withVacuumLeak) {
          const vx = params.nominalMj?.[0] ?? f[0];
          const vy = params.nominalMj?.[1] ?? f[1];
          const vz = params.targetGeom === 'cup' ? 0.072 : 0.022;
          this.vortex.position.set(vx, vy, vz);
          this.vortex.visible = true;
        }
        break;
      case 'vacuum_leak':
        this.vortex.position.set(f[0], f[1], f[2]);
        this.vortex.visible = true;
        break;
      case 'tool_mismatch':
        if (spec.kind === 'pcb_wrong_tool' || spec.kind === 'screw_wrong_tool') {
          this.showToolMismatch(f[0], f[1], f[2], params?.targetGeom);
        } else if (params?.tipOver || params?.fluidHex !== undefined) {
          if (params.tipOver) this.cupTiltTarget = 1;
          if (this.spillT < 0) {
            this.startSpill([f[0], f[1], Math.max(0.03, f[2])], params.fluidHex, params.foamHex);
          }
        } else {
          this.showStaticPulse(f);
        }
        break;
      case 'crush_spill':
        this.cupCrushTarget = Math.max(this.cupCrushTarget, params?.crushFactor ?? 1);
        if (params?.tipOver !== false) this.cupTiltTarget = 1;
        if (this.spillT < 0) {
          this.startSpill([f[0], f[1], Math.max(0.03, f[2])], params?.fluidHex, params?.foamHex);
        }
        break;
      case 'bin_contamination':
        this.alarmBinGeom = params?.binGeom ?? 'outfeed_mat';
        this.passAlarm = true;
        break;
      case 'collision_impact':
        if (this.crashT < 0) {
          this.startCrash(f[0], f[1], f[2]);
        }
        break;
      case 'keepout_violation':
      case 'process_unmet':
      case 'servo_overload':
        this.showStaticPulse(f);
        break;
      default:
        if (!this.anyFailureFxVisible()) this.showStaticPulse(f);
    }
    this.updateParamFxVisibility();
  }

  /** Resets every failure effect and the deformed cup immediately. */
  clearFailureFx(): void {
    this.activeTargetGeom = undefined;
    this.activeObstacleGeom = undefined;
    this.alarmBinGeom = 'outfeed_mat';
    this.toolMismatchBaseScale = 1;
    this.toolMismatch.scale.set(1, 1, 1);
    this.cupCrushTarget = 0;
    this.cupTiltTarget = 0;
    this.cupRestDrop = 0;
    if (this.cupCrush !== 0) this.applyCupCrush(0);
    if (this.cupTilt !== 0) this.applyCupTilt(0);
    this.spillT = -1;
    this.puddleT = -1;
    this.splash.visible = false;
    this.puddle.visible = false;
    this.vortex.visible = false;
    this.crashKey = '';
    this.crashPos = null;
    this.crashT = -1;
    this.crash.visible = false;
    this.flashObstacle(0);
    this.ghost.visible = false;
    this.aruco.visible = false;
    this.toolMismatch.visible = false;
    this.passAlarm = false;
    this.restoreBinLiners();
    this.ionHalo.visible = false;
    this.staticPulse.visible = false;
    this.holdT = 0;
    this.holdShield.visible = false;
    this.updateParamFxVisibility();
  }

  /** Pinch along local Y, bulge along X, 4-lobe buckling creases; rim ovalizes, liquid follows the wall. */
  private applyCupCrush(c: number): void {
    this.cupCrush = c;
    for (const d of this.cupDeform) {
      const pos = d.geo.getAttribute('position') as THREE.BufferAttribute;
      const nrm = d.geo.getAttribute('normal') as THREE.BufferAttribute;
      const arr = pos.array as Float32Array;
      if (c <= 1e-4) {
        arr.set(d.base);
        (nrm.array as Float32Array).set(d.baseN);
        nrm.needsUpdate = true;
      } else {
        const base = d.base;
        for (let i = 0; i < arr.length; i += 3) {
          const x = base[i];
          const y = base[i + 1];
          const z = base[i + 2];
          const w = crushWeight((z + CUP_HZ) / (2 * CUP_HZ));
          let px = x * (1 + 0.28 * c * w);
          let py = y * (1 - 0.54 * c * w);
          const rad = Math.hypot(x, y);
          if (rad > 1e-4) {
            const dr = -0.0022 * c * Math.cos(4 * Math.atan2(y, x)) * w;
            px += (x / rad) * dr;
            py += (y / rad) * dr;
          }
          arr[i] = px;
          arr[i + 1] = py;
          arr[i + 2] = z;
        }
        d.geo.computeVertexNormals();
      }
      pos.needsUpdate = true;
      d.geo.computeBoundingSphere();
    }
    if (this.cupRim) this.cupRim.scale.set(1 + 0.26 * c, 1 - 0.46 * c, 1);
    const wl = crushWeight((CUP_HZ - 0.004 + CUP_HZ) / (2 * CUP_HZ));
    for (const l of this.cupLiquid) {
      l.obj.scale.set(1 + 0.28 * c * wl, 1 - 0.54 * c * wl, 1);
      l.obj.position.z = l.z - 0.006 * c;
    }
  }

  /** Tips the cup pivot about its bottom +X edge (k: 0 upright .. 1 on its side). */
  private applyCupTilt(k: number): void {
    this.cupTilt = k;
    const p = this.cupTiltPivot;
    if (!p) return;
    const e = easeOutCubic(k);
    const a = CUP_TIP_RAD * e;
    const px = CUP_RB;
    const pz = -CUP_HZ;
    const ca = Math.cos(a);
    const sa = Math.sin(a);
    p.rotation.set(0, a, 0);
    // the engine may still lift the cup in the jaws: lower the tipped visual onto the mat
    p.position.set(px - (px * ca + pz * sa), 0, pz - (-px * sa + pz * ca) - (0.004 + this.cupRestDrop) * e);
    // drain: the upright liquid surface empties as the cup goes over
    const fill = Math.max(0, 1 - k * 2.5);
    for (const l of this.cupLiquid) l.obj.visible = fill > 0.02;
  }

  private animateFailureFx(dtS: number, t: number): void {
    // cup crush / tip tweens
    if (Math.abs(this.cupCrushTarget - this.cupCrush) > 1e-4) {
      const step = dtS * 3.2;
      const d = this.cupCrushTarget - this.cupCrush;
      this.applyCupCrush(Math.abs(d) <= step ? this.cupCrushTarget : this.cupCrush + Math.sign(d) * step);
    }
    if (Math.abs(this.cupTiltTarget - this.cupTilt) > 1e-4) {
      const step = dtS * 1.8;
      const d = this.cupTiltTarget - this.cupTilt;
      this.applyCupTilt(Math.abs(d) <= step ? this.cupTiltTarget : this.cupTilt + Math.sign(d) * step);
    }
    if (this.cupCrush > 0 && this.cupTilt < 0.4) {
      // slosh the liquid inside the squeezed wall
      for (const l of this.cupLiquid) {
        l.obj.rotation.x = this.cupCrush * (0.07 + 0.03 * Math.sin(t * 7));
        l.obj.rotation.y = this.cupCrush * 0.04 * Math.sin(t * 5.3 + 1);
      }
    } else {
      for (const l of this.cupLiquid) l.obj.rotation.set(0, 0, 0);
    }

    // splash droplets: z = z0 + vz t - 4.9 t^2, settle at z = 0.002
    if (this.splash.visible && this.spillT >= 0) {
      this.spillT += dtS;
      const tt = this.spillT;
      let airborne = 0;
      for (const d of this.droplets) {
        if (d.settled) continue;
        const z = d.p0.z + d.vel.z * tt - 4.9 * tt * tt;
        if (z <= 0.002 && tt > 0.05) {
          d.settled = true;
          d.mesh.position.set(d.p0.x + d.vel.x * tt, d.p0.y + d.vel.y * tt, Math.max(0.002, this.puddle.position.z + 0.0004));
          d.mesh.scale.set(d.mesh.scale.x * 1.4, d.mesh.scale.y * 1.4, d.mesh.scale.z * 0.25);
          continue;
        }
        airborne++;
        d.mesh.position.set(d.p0.x + d.vel.x * tt, d.p0.y + d.vel.y * tt, z);
      }
      if (airborne === 0 && tt > 1.2) this.spillT = 1e6;
    }
    if (this.puddle.visible && this.puddleT >= 0) {
      this.puddleT += dtS;
      this.puddle.scale.setScalar(0.05 + 0.95 * easeOutCubic(this.puddleT / 0.55));
    }

    // vortex: 12 Hz inward pulse
    if (this.vortex.visible) {
      for (let i = 0; i < this.vortexRings.length; i++) {
        const ph = (t * 12 / 4 + i / this.vortexRings.length) % 1;
        const r = 0.034 * (1 - ph) + 0.006;
        this.vortexRings[i].scale.set(r, r, 1);
        (this.vortexRings[i].material as THREE.MeshBasicMaterial).opacity = 0.25 + 0.65 * ph;
      }
      const ph = (t * 12) % 1;
      for (let i = 0; i < this.vortexStreaks.length; i++) {
        const a = (i / this.vortexStreaks.length) * Math.PI * 2;
        const rr = 0.006 + 0.03 * (1 - ((ph + i * 0.125) % 1));
        this.vortexStreaks[i].position.set(Math.cos(a) * rr, Math.sin(a) * rr, 0.0005);
      }
      this.vortexSpin.rotation.z = -t * 2.4;
      const [cyan, white] = this.vortexMats;
      if (cyan && white) white.opacity = 0.45 + 0.35 * Math.abs(Math.sin(t * Math.PI * 12));
    }

    // collision: sparks (0.9 s ballistic) + looping shockwaves + divider flash
    if (this.crash.visible && this.crashT >= 0) {
      this.crashT += dtS;
      const tt = this.crashT;
      const life = 0.9;
      const tmp = new THREE.Vector3();
      for (const s of this.sparks) {
        if (tt > life) {
          s.mesh.visible = false;
          continue;
        }
        const z = Math.max(0.002, s.p0.z + s.vel.z * tt - 4.9 * tt * tt);
        s.mesh.position.set(s.p0.x + s.vel.x * tt, s.p0.y + s.vel.y * tt, z);
        tmp.set(s.vel.x, s.vel.y, s.vel.z - 9.8 * tt).normalize();
        s.mesh.quaternion.setFromUnitVectors(new THREE.Vector3(0, 0, 1), tmp);
      }
      if (this.sparkMat) this.sparkMat.opacity = Math.max(0, 1 - tt / life);
      for (let i = 0; i < this.shockRings.length; i++) {
        const ph = ((tt + i * 0.35) % 1.1) / 1.1;
        const r = 0.008 + 0.075 * easeOutCubic(ph);
        this.shockRings[i].scale.set(r, r, 1);
        (this.shockRings[i].material as THREE.MeshBasicMaterial).opacity = 0.85 * (1 - ph);
      }
      this.flashObstacle(0.5 + 0.9 * Math.pow(Math.abs(Math.sin(t * 6)), 2), this.activeObstacleGeom);
    }

    if (this.ghost.visible) {
      const k = 0.4 + 0.2 * Math.sin(t * 3);
      const [ghostMat, lineMat, endMat] = this.ghostMats as THREE.MeshBasicMaterial[];
      if (ghostMat) ghostMat.opacity = k;
      if (lineMat) lineMat.opacity = 0.75 + 0.2 * Math.sin(t * 4);
      if (endMat) endMat.opacity = 0.6 + 0.3 * Math.sin(t * 4 + 1);
    }
    if (this.aruco.visible && this.arucoMat) {
      const half = (this.aruco.userData.half as number) ?? 0.04;
      const k = half * (1 + 0.08 * Math.sin(t * 6));
      this.aruco.scale.set(k, k, 1);
      this.arucoMat.opacity = 0.55 + 0.4 * Math.abs(Math.sin(t * 4));
    }
    if (this.toolMismatch.visible && this.toolMismatchMat) {
      const base = this.toolMismatchBaseScale;
      const k = 1 + 0.1 * Math.sin(t * 6);
      this.toolMismatch.scale.set(base * k, base * k, 1);
      this.toolMismatchMat.opacity = 0.55 + 0.4 * Math.abs(Math.sin(t * 4));
    }
    if (this.passAlarm) {
      const target =
        this.binLiners.get(this.alarmBinGeom) ??
        this.binLiners.get('outfeed_mat') ??
        this.binLiners.values().next().value;
      if (target) {
        const k = Math.abs(Math.sin(t * 4));
        target.mat.color.setHex(0x7f1d1d).lerp(new THREE.Color(0xdc2626), k);
        target.mat.emissive.setHex(0xdc2626);
        target.mat.emissiveIntensity = 0.35 + 0.9 * k;
      }
    }
    if (this.ionHalo.visible) {
      const k = Math.abs(Math.sin(t * 3.2));
      this.ionSprites.forEach((s, i) => {
        const sc = (i === 0 ? 0.11 : 0.06) * (1 + 0.25 * k);
        s.scale.set(sc, sc, sc);
        (s.material as THREE.SpriteMaterial).opacity = (i === 0 ? 0.45 : 0.7) * (0.55 + 0.45 * k);
      });
      if (this.ionRingMat) this.ionRingMat.opacity = 0.5 + 0.45 * k;
      this.ionHalo.children[2]?.scale.setScalar(1 + 0.15 * k);
    }
    if (this.staticPulse.visible) {
      this.staticT += dtS;
      for (let i = 0; i < this.staticRings.length; i++) {
        const ph = ((this.staticT * 0.9 + i / this.staticRings.length) % 1);
        const r = 0.01 + 0.05 * ph;
        this.staticRings[i].scale.set(r, r, 1);
        (this.staticRings[i].material as THREE.MeshBasicMaterial).opacity = 0.85 * (1 - ph);
      }
      if (this.staticGlow) {
        const k = 0.05 + 0.015 * Math.sin(this.staticT * 6);
        this.staticGlow.scale.set(k, k, k);
      }
    }
    if (this.holdShield.visible) {
      this.holdT += dtS;
      for (let i = 0; i < this.holdRings.length; i++) {
        const ph = (this.holdT * 1.4 + i * 0.5) % 1;
        const r = 0.016 + 0.044 * ph;
        this.holdRings[i].scale.set(r, r, 1);
        (this.holdRings[i].material as THREE.MeshBasicMaterial).opacity = 0.9 * (1 - ph);
      }
    }
  }

  // ---------------------------------------------------------------- per-snapshot sync

  update(snap: SimSnapshot): void {
    const gp = snap.geomPos;
    const gm = snap.geomMat;
    this.lastGeomPos = gp ?? null;
    if (snap.tcp && snap.tcp.length === 3 && snap.tcp.every(Number.isFinite)) {
      if (!this.lastTcp) this.lastTcp = new THREE.Vector3();
      this.lastTcp.set(snap.tcp[0], snap.tcp[1], snap.tcp[2]);
    }
    if (gp && gm) {
      for (const a of this.anchors) {
        const i = a.geomId;
        if (i * 3 + 2 >= gp.length || i * 9 + 8 >= gm.length) continue;
        const o = i * 9;
        a.obj.matrix.set(
          gm[o], gm[o + 1], gm[o + 2], gp[i * 3],
          gm[o + 3], gm[o + 4], gm[o + 5], gp[i * 3 + 1],
          gm[o + 6], gm[o + 7], gm[o + 8], gp[i * 3 + 2],
          0, 0, 0, 1
        );
        if (a.offset) a.obj.matrix.multiply(a.offset);
        a.obj.matrixWorldNeedsUpdate = true;
      }
    }
    const io = snap.io || {};
    // Mechanical chamfer self-centering guide: as the plug enters the cobalt receptacle's chamfer zone,
    // smoothly eliminate radial eccentricity and tilt while preserving real physical axial insertion speed.
    const harnessMated = ioOn(io, 'clip2_led') === true;
    let guidedPlugPos: [number, number, number] | null = null;
    let guidedPlugAxisY: [number, number, number] | null = null;
    if (this.socketAnchorObj && this.plugAnchorObj) {
      const sPos = new THREE.Vector3();
      const sQuat = new THREE.Quaternion();
      const sScale = new THREE.Vector3();
      const pPos = new THREE.Vector3();
      const pQuat = new THREE.Quaternion();
      const pScale = new THREE.Vector3();
      this.socketAnchorObj.matrix.decompose(sPos, sQuat, sScale);
      this.plugAnchorObj.matrix.decompose(pPos, pQuat, pScale);
      // Socket mating direction is local -Y; plug pins point along local +Y (aligned when sAxisY · pAxisY -> 1).
      const sAxisY = new THREE.Vector3(0, 1, 0).applyQuaternion(sQuat).normalize();
      const pAxisYRaw = new THREE.Vector3(0, 1, 0).applyQuaternion(pQuat).normalize();
      const mateDir = sAxisY.clone().negate();
      const delta = pPos.clone().sub(sPos);
      const axial = delta.dot(mateDir);
      const radialDist = delta.clone().addScaledVector(mateDir, -axial).length();
      const facingCos = sAxisY.dot(pAxisYRaw);
      const lifted = Math.min(sPos.z, pPos.z) >= 0.075;
      const inChamferZone =
        (harnessMated || (lifted && facingCos >= 0.88 && radialDist <= 0.022 && axial >= 0.036 && axial <= 0.068));

      let targetBlend = 0;
      if (inChamferZone) {
        // Map tip-to-tip axial gap (axial - 0.044 m) smoothly from 20 mm -> 0 to 4 mm -> 1.
        const gapM = Math.max(0, axial - 0.044);
        const u = Math.max(0, Math.min(1, (0.020 - gapM) / 0.016));
        targetBlend = u * u * (3 - 2 * u);
        if (harnessMated) targetBlend = Math.max(targetBlend, 0.85);
      }
      // Gentle slew-rate limit (~0.08/step at 20 Hz) so transitions never pop.
      const stepDelta = targetBlend - this.harnessMateBlend;
      const maxDelta = targetBlend > this.harnessMateBlend ? 0.08 : 0.12;
      this.harnessMateBlend = Math.max(
        0,
        Math.min(1, this.harnessMateBlend + Math.max(-maxDelta, Math.min(maxDelta, stepDelta)))
      );

      if (this.harnessMateBlend > 1e-3) {
        // Keep real axial progress (only clamp >= 41 mm to prevent interpenetration); guide radial + tilt only.
        const safeAxial = Math.max(0.041, axial);
        const targetPos = sPos.clone().addScaledVector(mateDir, safeAxial);
        pPos.lerp(targetPos, this.harnessMateBlend);
        pQuat.slerp(sQuat, this.harnessMateBlend);
        this.plugAnchorObj.matrix.compose(pPos, pQuat, pScale);
        this.plugAnchorObj.matrixWorldNeedsUpdate = true;
        const pAxisY = new THREE.Vector3(0, 1, 0).applyQuaternion(pQuat).normalize();
        guidedPlugPos = [pPos.x, pPos.y, pPos.z];
        guidedPlugAxisY = [pAxisY.x, pAxisY.y, pAxisY.z];
      }
    } else {
      this.harnessMateBlend = 0;
    }
    if (gp && gm) this.updateCable(gp, gm, guidedPlugPos, guidedPlugAxisY);
    for (const led of this.ioLeds) {
      const on = ioOn(io, led.key) === true;
      setGlow(led.lens, on ? 0x22c55e : 0xef4444, on ? 3.2 : 0.9);
      led.halo.color.setHex(on ? 0x22c55e : 0xef4444);
      led.halo.opacity = on ? 0.8 : 0.22;
    }
    this.updateScanFx(snap, io);
    this.updateFailureFx(snap, io);
    if (snap.simTimeS < this.lastSimT - 1e-6) this.screws.forEach((s) => (s.done = false));
    this.lastSimT = snap.simTimeS;

    // coffee
    this.brewOn = ioOn(io, 'brew_led') === true;
    if (this.brewBar) setGlow(this.brewBar, this.brewOn ? 0x22c55e : 0xef4444, this.brewOn ? 3 : 0.6);
    if (this.buttonHalo) this.buttonHalo.color.setHex(ioOn(io, 'brew_button_pressed') ? 0xf59e0b : 0x22d3ee);
    if (this.stream) {
      let show = false;
      if (this.brewOn && this.cupGeomId >= 0 && gp) {
        const i = this.cupGeomId;
        const cx = gp[i * 3] - (this.machineOrigin.x - 0.08);
        const cy = gp[i * 3 + 1] - this.machineOrigin.y;
        const top = gp[i * 3 + 2] + 0.031 - this.machineOrigin.z;
        if (Math.hypot(cx, cy) < 0.03 && top < 0.095) {
          show = true;
          this.stream.scale.set(1, 1, Math.max(0.001, 0.099 - top));
        }
      }
      this.stream.visible = show;
    }
    // pcb fixture LED
    if (this.fixtureLed && this.fixtureHalo) {
      const pass = ioOn(io, 'fixture_test_pass');
      const hex = pass === true ? 0x22c55e : pass === false ? 0xef4444 : null;
      setGlow(this.fixtureLed, hex, 3);
      this.fixtureHalo.color.setHex(hex ?? 0xef4444);
      this.fixtureHalo.opacity = hex === null ? 0 : 0.7;
    }
    // screw LEDs: latch green once driven (spindle on with the bit over the screw, or head depressed)
    if (this.screws.length) {
      const rpm = Number(io['spindle_rpm'] ?? 0) || 0;
      const tcp = snap.tcp || [0, 0, 1];
      for (const s of this.screws) {
        let z: number | null = null;
        if (gp && s.headId >= 0 && s.headId * 3 + 2 < gp.length) z = gp[s.headId * 3 + 2];
        if (z !== null && s.z0 === null) s.z0 = z;
        const near = Math.hypot(tcp[0] - s.xy[0], tcp[1] - s.xy[1]) < 0.008 && tcp[2] < 0.035;
        const pressed = z !== null && s.z0 !== null && z < s.z0 - 0.0015;
        s.active = near && rpm > 0;
        if ((s.active || pressed) && rpm > 0) s.done = true;
        if (ioOn(io, 'torque_reached') && near) s.done = true;
        const hex = s.done ? 0x22c55e : s.active ? 0xf59e0b : null;
        setGlow(s.led, hex ?? 0xef4444, hex === null ? 0.5 : 3);
        s.halo.color.setHex(hex ?? 0xef4444);
        s.halo.opacity = hex === null ? 0.12 : 0.75;
      }
    }
    if (this.paramPreview && !this.paramPreview.running) {
      this.rebuildParamFx();
      this.updateParamFxVisibility();
    }
  }

  /** Light per-frame effects (steam, ring pulse). */
  animate(dtS: number): void {
    this.time += dtS;
    const t = this.time;
    if (this.targetRing) this.targetRing.opacity = 0.55 + 0.35 * Math.sin(t * 3);
    if (this.scanCone.visible && this.scanBeamMat && this.scanRibMat) {
      this.scanHoldTimer = Math.max(0, this.scanHoldTimer - dtS);
      const fade = Math.min(1, this.scanHoldTimer / SCAN_FADE_S);
      this.scanBeamMat.opacity = (0.22 + 0.04 * Math.sin(t * 6)) * fade;
      this.scanRibMat.opacity = (0.75 + 0.1 * Math.sin(t * 6 + 1)) * fade;
      if (this.scanHoldTimer <= 0) this.scanCone.visible = false;
    }
    if (this.reticle.visible) {
      this.reticle.position.lerp(this.reticleTarget, Math.min(1, dtS * 10));
      this.reticleSpin.rotation.z = t * 0.9;
      const k = 1 + 0.06 * Math.sin(t * 4);
      this.reticle.scale.set(k, k, 1);
      const [cyan, emerald] = this.reticleMats;
      if (cyan && emerald) {
        cyan.opacity = 0.7 + 0.2 * Math.sin(t * 4);
        emerald.opacity = 0.75 + 0.2 * Math.sin(t * 4 + 1.5);
      }
      if (this.reticleLockRing && this.reticleLockRing.visible && this.reticleLockMat) {
        const lk = this.servoTrackingActive ? 0.88 + 0.22 * (0.5 + 0.5 * Math.sin(t * 7.5)) : 1;
        this.reticleLockRing.scale.set(lk, lk, 1);
        this.reticleLockMat.opacity = 0.65 + 0.3 * Math.abs(Math.sin(t * 7.5));
      }
    }
    if (this.steam.length) {
      const show = this.brewOn;
      for (let i = 0; i < this.steam.length; i++) {
        const s = this.steam[i];
        s.visible = show;
        if (!show) continue;
        const ph = (t * 0.35 + i / this.steam.length) % 1;
        s.position.set(-0.08 + Math.sin(t * 1.3 + i) * 0.006, Math.cos(t + i * 2) * 0.006, 0.085 + ph * 0.09);
        const sc = 0.018 + ph * 0.035;
        s.scale.set(sc, sc, sc);
        (s.material as THREE.SpriteMaterial).opacity = 0.22 * Math.sin(ph * Math.PI);
      }
    }
    if (this.stream && this.stream.visible) {
      const k = 1 + 0.12 * Math.sin(t * 40);
      this.stream.scale.x = k;
      this.stream.scale.y = k;
    }
    this.animateFailureFx(dtS, t);
    if (this.paramPreview && this.paramPreviewLang !== getLang()) {
      this.rebuildParamFx();
    }
    this.updateParamFxVisibility();
  }

  // ---------------------------------------------------------------- live spatial parameter previews

  setParamPreview(state: ParamPreviewState | null): void {
    this.paramPreview = state;
    this.rebuildParamFx();
    this.updateParamFxVisibility();
  }

  private updateParamFxVisibility(): void {
    const state = this.paramPreview;
    this.paramFx.visible = Boolean(
      state &&
        !state.running &&
        !this.anyFailureFxVisible() &&
        !this.staticPulse.visible &&
        this.paramFx.children.length > 0
    );
  }

  private getWristCameraPose(targetCenter: [number, number, number]): WristCameraPose {
    const fromRobot = this.wristCamPoseGetter?.();
    if (fromRobot) return fromRobot;
    if (this.kind === 'so101' && this.so101Wrist) {
      const cam = this.so101Wrist.getObjectByName('recamera_2002w');
      if (cam) {
        cam.updateMatrix();
        const mat = this.so101Wrist.matrix.clone().multiply(cam.matrix);
        const posVec = new THREE.Vector3(0.0245, 0, 0).applyMatrix4(mat);
        const quat = new THREE.Quaternion().setFromRotationMatrix(mat);
        const dirVec = new THREE.Vector3(1, 0, 0).applyQuaternion(quat).normalize();
        const upVec = new THREE.Vector3(0, 0, 1).applyQuaternion(quat).normalize();
        return {
          pos: [posVec.x, posVec.y, posVec.z],
          dir: [dirVec.x, dirVec.y, dirVec.z],
          up: [upVec.x, upVec.y, upVec.z],
        };
      }
    }
    const tcp = this.lastTcp;
    const pos: [number, number, number] = tcp
      ? [tcp.x - 0.03, tcp.y, Math.max(0.14, tcp.z + 0.05)]
      : [0.16, 0.0, 0.24];
    const d = new THREE.Vector3(targetCenter[0] - pos[0], targetCenter[1] - pos[1], targetCenter[2] - pos[2]).normalize();
    return {
      pos,
      dir: [d.x, d.y, d.z],
      up: [0, 0, 1],
    };
  }

  private getGeomPosOrFallback(name: string, fallback: [number, number, number]): [number, number, number] {
    const meta = this.metasByName.get(name);
    if (!meta) return fallback;
    const gp = this.lastGeomPos;
    if (gp && meta.id >= 0 && meta.id * 3 + 2 < gp.length) {
      const x = gp[meta.id * 3];
      const y = gp[meta.id * 3 + 1];
      const z = gp[meta.id * 3 + 2];
      if (Number.isFinite(x) && Number.isFinite(y) && Number.isFinite(z)) {
        return [x, y, z];
      }
    }
    return meta.pos ? [meta.pos[0], meta.pos[1], meta.pos[2]] : fallback;
  }

  private getPrimaryTargetRegion(sceneId: string): {
    target: [number, number, number];
    nominal: [number, number, number];
    halfX: number;
    halfY: number;
    topZ: number;
  } {
    if (this.kind === 'coffee' || sceneId.includes('coffee') || sceneId.includes('level1') || sceneId.includes('level2')) {
      const p = this.getGeomPosOrFallback('cup', [0.27, -0.1, 0.035]);
      const nom: [number, number, number] =
        sceneId === 'level2_vision' ? [0.252, -0.118, 0.072] : [p[0], p[1], Math.max(0.072, p[2] + 0.037)];
      return {
        target: [p[0], p[1], p[2]],
        nominal: nom,
        halfX: 0.032,
        halfY: 0.032,
        topZ: Math.max(0.072, p[2] + 0.037),
      };
    }
    if (this.kind === 'pcb' || sceneId.includes('pcb') || sceneId.includes('level3') || sceneId.includes('level4') || sceneId.includes('level5') || sceneId.includes('inspection')) {
      const p = this.getGeomPosOrFallback('pcb', [0.23, -0.14, 0.012]);
      const meta = this.metasByName.get('pcb');
      const hx = meta?.size[0] || 0.03;
      const hy = meta?.size[1] || 0.022;
      const topZ = Math.max(0.018, p[2] + (meta?.size[2] || 0.003) + 0.004);
      return {
        target: [p[0], p[1], p[2]],
        nominal: [p[0], p[1], topZ],
        halfX: hx + 0.006,
        halfY: hy + 0.006,
        topZ,
      };
    }
    if (this.kind === 'screw' || sceneId.includes('screw')) {
      const p = this.getGeomPosOrFallback('carrier_base', [0.25, 0.0, 0.015]);
      const topZ = Math.max(0.03, p[2] + 0.015);
      return {
        target: [p[0], p[1], p[2]],
        nominal: [p[0], p[1], topZ],
        halfX: 0.046,
        halfY: 0.038,
        topZ,
      };
    }
    if (this.kind === 'so101' || sceneId.includes('so101')) {
      const p = this.getGeomPosOrFallback('cube', [0.22, -0.068, 0.015]);
      const topZ = Math.max(0.032, p[2] + 0.017);
      return {
        target: [p[0], p[1], p[2]],
        nominal: [p[0], p[1], topZ],
        halfX: 0.024,
        halfY: 0.024,
        topZ,
      };
    }
    return {
      target: [0.25, -0.08, 0.02],
      nominal: [0.25, -0.08, 0.03],
      halfX: 0.035,
      halfY: 0.035,
      topZ: 0.03,
    };
  }

  private getMiddleStationSpot(sceneId: string): [number, number, number] {
    if (this.kind === 'coffee' || sceneId.includes('coffee')) return [0.32, 0.088, 0.012];
    if (this.kind === 'pcb' || sceneId.includes('pcb')) return [0.27, 0.01, 0.025];
    if (this.kind === 'screw' || sceneId.includes('screw')) return [0.27, 0.025, 0.026];
    if (this.kind === 'so101' || sceneId.includes('so101')) return [0.22, 0.01, 0.012];
    return [0.27, 0.01, 0.02];
  }

  private makeParamBadgeTexture(title: string, tone: 'danger' | 'warn' | 'ok' | 'info'): THREE.CanvasTexture {
    const palette = {
      danger: { bg: 'rgba(28, 10, 14, 0.92)', border: '#ef4444', dot: '#f87171', text: '#fee2e2' },
      warn: { bg: 'rgba(28, 19, 8, 0.92)', border: '#f59e0b', dot: '#fbbf24', text: '#fef3c7' },
      ok: { bg: 'rgba(8, 28, 22, 0.92)', border: '#10b981', dot: '#34d399', text: '#d1fae5' },
      info: { bg: 'rgba(10, 22, 34, 0.92)', border: '#22d3ee', dot: '#67e8f9', text: '#e0f2fe' },
    }[tone];
    return this.paramBag.tex(
      canvasTexture(480, 84, (c, w, h) => {
        c.clearRect(0, 0, w, h);
        const pad = 5;
        const rw = w - pad * 2;
        const rh = h - pad * 2;
        const r = 18;
        c.beginPath();
        c.moveTo(pad + r, pad);
        c.arcTo(pad + rw, pad, pad + rw, pad + rh, r);
        c.arcTo(pad + rw, pad + rh, pad, pad + rh, r);
        c.arcTo(pad, pad + rh, pad, pad, r);
        c.arcTo(pad, pad, pad + rw, pad, r);
        c.closePath();
        c.fillStyle = palette.bg;
        c.fill();
        c.lineWidth = 3;
        c.strokeStyle = palette.border;
        c.stroke();

        // Status indicator dot on the left
        c.fillStyle = palette.dot;
        c.beginPath();
        c.arc(pad + 26, h / 2, 7.5, 0, Math.PI * 2);
        c.fill();

        // Label text, auto-scaled to avoid clipping
        c.fillStyle = palette.text;
        c.textAlign = 'left';
        c.textBaseline = 'middle';
        const textX = pad + 44;
        const maxW = w - textX - pad - 16;
        let fontPx = 26;
        c.font = `700 ${fontPx}px system-ui, -apple-system, "PingFang SC", "Microsoft YaHei", sans-serif`;
        while (fontPx > 16 && c.measureText(title).width > maxW) {
          fontPx -= 1;
          c.font = `700 ${fontPx}px system-ui, -apple-system, "PingFang SC", "Microsoft YaHei", sans-serif`;
        }
        c.fillText(title, textX, h / 2 + 1);
      })
    );
  }

  private addParamSprite(
    title: string,
    tone: 'danger' | 'warn' | 'ok' | 'info',
    pos: [number, number, number],
    scale: [number, number]
  ): void {
    const tex = this.makeParamBadgeTexture(title, tone);
    const mat = this.paramBag.mat(
      new THREE.SpriteMaterial({
        map: tex,
        transparent: true,
        depthTest: false,
        depthWrite: false,
        toneMapped: false,
      })
    );
    const sp = new THREE.Sprite(mat);
    sp.position.set(pos[0], pos[1], pos[2]);
    sp.scale.set(scale[0], scale[1], 1);
    sp.renderOrder = 30;
    this.paramFx.add(sp);
  }

  private rebuildParamFx(): void {
    const lang = getLang();
    const state = this.paramPreview;
    if (!state) {
      this.paramPreviewLang = lang;
      if (this.paramPreviewKey !== '') this.clearParamFx();
      return;
    }

    const { controls, config, openSlot, sceneId } = state;
    const isSandbox = Boolean(
      state.isSandbox ??
        (!/^level\d/i.test(sceneId) &&
          (sceneId.startsWith('template_') || Boolean(state.sandboxWorkflow ?? config.sandboxWorkflow)))
    );
    const vp =
      state.visionPipeline ??
      resolveVisionPipeline({
        ...config,
        visionPreset: state.visionPreset ?? config.visionPreset,
        visionPipeline: state.visionPipeline ?? config.visionPipeline,
      });
    const wf = state.sandboxWorkflow ?? config.sandboxWorkflow;

    const showMotionSafety = openSlot === 'motion' || openSlot === 'safety';
    const isVisionCampaign = sceneId === 'level2_vision' || sceneId === 'level5_policy';
    const showVisualB =
      openSlot === 'vision' ||
      (isSandbox && (vp.detector !== 'none' || vp.depth || vp.onnxServo)) ||
      (isVisionCampaign && openSlot === null);
    const showSandboxWf =
      isSandbox && (wf?.routeMode === 'isolate_all' || wf?.stationMode === 'skip_station');

    if (!showMotionSafety && !showVisualB && !showSandboxWf) {
      this.paramPreviewLang = lang;
      if (this.paramPreviewKey !== '') this.clearParamFx();
      return;
    }

    const viaZ = config.viaPointZ ?? 0.11;
    const speedScale = config.speedScale ?? 0.35;
    const linearSpeedMps = config.linearSpeedMps ?? 0.04;
    const dwell = config.dwellS ?? 1.5;
    const ngSorting = Boolean(config.ngSorting);
    const keepoutActive = Boolean(config.keepoutActive);
    const collisionGuard = config.collisionGuard !== false;

    const region = showVisualB ? this.getPrimaryTargetRegion(sceneId) : null;
    const camPose = showVisualB && region ? this.getWristCameraPose(region.target) : null;

    const wallMetaForKey = this.metasByName.get('divider_wall');
    const dividerTopMmForKey = wallMetaForKey
      ? Math.round(((wallMetaForKey.pos?.[2] ?? 0) + (wallMetaForKey.size[2] ?? 0)) * 1000)
      : isSandbox || sceneId.startsWith('template_')
        ? 0
        : Math.round(DIVIDER_WALL_TOP_M * 1000);

    const key = [
      lang,
      openSlot ?? 'none',
      sceneId,
      isSandbox ? 'sb1' : 'sb0',
      String(dividerTopMmForKey),
      showMotionSafety && controls.viaPointZ ? viaZ.toFixed(4) : '-',
      showMotionSafety && (controls.viaPointZ || controls.speedSliders)
        ? `${speedScale.toFixed(2)}:${linearSpeedMps.toFixed(3)}`
        : '-',
      showMotionSafety && controls.dwellSlider ? dwell.toFixed(2) : '-',
      showMotionSafety && controls.ngSorting ? (ngSorting ? '1' : '0') : '-',
      showMotionSafety && controls.keepoutToggle ? (keepoutActive ? '1' : '0') : '-',
      showMotionSafety && controls.collisionGuard ? (collisionGuard ? '1' : '0') : '-',
      showVisualB ? `${vp.detector}:${vp.depth ? 1 : 0}:${vp.maskFocus ? 1 : 0}:${vp.onnxServo ? 1 : 0}` : '-',
      camPose
        ? `${camPose.pos.map((v) => v.toFixed(3)).join(',')};${region!.target.map((v) => v.toFixed(3)).join(',')}`
        : '-',
      showSandboxWf ? `${wf?.stationMode ?? '-'}:${wf?.routeMode ?? '-'}` : '-',
    ].join('|');

    if (key === this.paramPreviewKey) return;
    this.clearParamFx();
    this.paramPreviewKey = key;
    this.paramPreviewLang = lang;

    const b = this.paramBag;

    // Visual B — 3D Wrist reCamera 2002w Frustum & Perception Overlay
    if (showVisualB && region && camPose) {
      const [tx, ty] = region.target;
      const [nx, ny, nz] = region.nominal;
      const overlayZ = region.topZ;
      const isBlind = vp.detector === 'none' && !vp.depth && !vp.onnxServo;
      const isAruco = vp.detector === 'aruco' && !vp.onnxServo;
      const isDepthOnly = vp.detector === 'none' && vp.depth && !vp.onnxServo;
      const isClosedLoop = vp.onnxServo;

      const modeHex = isClosedLoop
        ? 0x10b981
        : isDepthOnly
          ? 0x8b5cf6
          : isAruco
            ? 0xf59e0b
            : isBlind
              ? 0x94a3b8
              : 0x22d3ee;
      const ribHex = isBlind ? 0xef4444 : modeHex;
      const tone: 'danger' | 'warn' | 'ok' | 'info' = isClosedLoop
        ? 'ok'
        : isAruco || isDepthOnly
          ? 'warn'
          : isBlind
            ? 'danger'
            : 'info';

      const lensPos = new THREE.Vector3(camPose.pos[0], camPose.pos[1], camPose.pos[2]);
      const aimTarget = new THREE.Vector3(isBlind ? nx : tx, isBlind ? ny : ty, overlayZ);
      const rayDir = aimTarget.clone().sub(lensPos);
      if (rayDir.lengthSq() < 1e-6) rayDir.set(camPose.dir[0], camPose.dir[1], camPose.dir[2]);
      rayDir.normalize();

      // 1. Wrist reCamera 2002w lens glow ring + callout sprite
      const lensRing = new THREE.Mesh(
        b.geo(new THREE.TorusGeometry(0.013, 0.0014, 10, 32)),
        b.mat(
          new THREE.MeshBasicMaterial({
            color: modeHex,
            transparent: true,
            opacity: isBlind ? 0.65 : 0.95,
            depthWrite: false,
            toneMapped: false,
          })
        )
      );
      lensRing.position.copy(lensPos);
      lensRing.quaternion.setFromUnitVectors(new THREE.Vector3(0, 0, 1), rayDir);
      lensRing.renderOrder = 25;
      this.paramFx.add(lensRing);

      const lensCore = new THREE.Mesh(
        b.geo(new THREE.CircleGeometry(0.010, 24)),
        b.mat(
          new THREE.MeshBasicMaterial({
            color: modeHex,
            transparent: true,
            opacity: isBlind ? 0.14 : 0.28,
            side: THREE.DoubleSide,
            depthWrite: false,
            blending: THREE.AdditiveBlending,
            toneMapped: false,
          })
        )
      );
      lensCore.position.copy(lensPos);
      lensCore.quaternion.copy(lensRing.quaternion);
      lensCore.renderOrder = 24;
      this.paramFx.add(lensCore);

      this.addParamSprite(
        pick('reCamera 2002w · SG2002 单目 RGB', 'reCamera 2002w · SG2002 Mono RGB'),
        tone,
        [lensPos.x, lensPos.y, lensPos.z + 0.052],
        [0.16, 0.028]
      );

      // 2. 4-rib 3D optical FOV pyramid frustum projecting onto the primary workpiece region
      const fovHalfX = Math.max(0.052, region.halfX * 1.85);
      const fovHalfY = Math.max(0.045, region.halfY * 1.85);
      const bx = isBlind ? nx : tx;
      const by = isBlind ? ny : ty;
      const bz = Math.max(0.006, overlayZ - 0.002);
      const c0 = new THREE.Vector3(bx - fovHalfX, by - fovHalfY, bz);
      const c1 = new THREE.Vector3(bx + fovHalfX, by - fovHalfY, bz);
      const c2 = new THREE.Vector3(bx + fovHalfX, by + fovHalfY, bz);
      const c3 = new THREE.Vector3(bx - fovHalfX, by + fovHalfY, bz);

      const ribPos = new Float32Array([
        lensPos.x, lensPos.y, lensPos.z, c0.x, c0.y, c0.z,
        lensPos.x, lensPos.y, lensPos.z, c1.x, c1.y, c1.z,
        lensPos.x, lensPos.y, lensPos.z, c2.x, c2.y, c2.z,
        lensPos.x, lensPos.y, lensPos.z, c3.x, c3.y, c3.z,
        c0.x, c0.y, c0.z, c1.x, c1.y, c1.z,
        c1.x, c1.y, c1.z, c2.x, c2.y, c2.z,
        c2.x, c2.y, c2.z, c3.x, c3.y, c3.z,
        c3.x, c3.y, c3.z, c0.x, c0.y, c0.z,
      ]);
      const ribGeo = b.geo(new THREE.BufferGeometry());
      ribGeo.setAttribute('position', new THREE.BufferAttribute(ribPos, 3));
      const ribMat = b.mat(
        new THREE.LineBasicMaterial({
          color: ribHex,
          transparent: true,
          opacity: isBlind ? 0.36 : 0.72,
          depthWrite: false,
          toneMapped: false,
        })
      );
      const frustumRibs = new THREE.LineSegments(ribGeo, ribMat);
      frustumRibs.renderOrder = 20;
      this.paramFx.add(frustumRibs);

      const sideVerts = new Float32Array([
        lensPos.x, lensPos.y, lensPos.z, c0.x, c0.y, c0.z, c1.x, c1.y, c1.z,
        lensPos.x, lensPos.y, lensPos.z, c1.x, c1.y, c1.z, c2.x, c2.y, c2.z,
        lensPos.x, lensPos.y, lensPos.z, c2.x, c2.y, c2.z, c3.x, c3.y, c3.z,
        lensPos.x, lensPos.y, lensPos.z, c3.x, c3.y, c3.z, c0.x, c0.y, c0.z,
      ]);
      const sideGeo = b.geo(new THREE.BufferGeometry());
      sideGeo.setAttribute('position', new THREE.BufferAttribute(sideVerts, 3));
      const sideMat = b.mat(
        new THREE.MeshBasicMaterial({
          color: modeHex,
          transparent: true,
          opacity: isBlind ? 0.035 : 0.075,
          side: THREE.DoubleSide,
          depthWrite: false,
          toneMapped: false,
        })
      );
      const frustumSides = new THREE.Mesh(sideGeo, sideMat);
      frustumSides.renderOrder = 18;
      this.paramFx.add(frustumSides);

      // 3. 5 perception overlays driven by resolveVisionPipeline(state)
      if (isBlind) {
        // Dashed "×" reticle + dim circle at nominal pose
        const r = Math.min(region.halfX, region.halfY) * 0.85;
        const xGeo = b.geo(new THREE.BufferGeometry());
        xGeo.setAttribute(
          'position',
          new THREE.Float32BufferAttribute(
            [
              nx - r, ny - r, nz, nx + r, ny + r, nz,
              nx - r, ny + r, nz, nx + r, ny - r, nz,
            ],
            3
          )
        );
        const xMat = b.mat(
          new THREE.LineDashedMaterial({
            color: 0xef4444,
            dashSize: 0.006,
            gapSize: 0.004,
            transparent: true,
            opacity: 0.72,
            depthWrite: false,
            toneMapped: false,
          })
        );
        const xLines = new THREE.LineSegments(xGeo, xMat);
        xLines.computeLineDistances();
        xLines.renderOrder = 22;
        this.paramFx.add(xLines);

        const segs = 32;
        const ringPts: number[] = [];
        for (let i = 0; i <= segs; i++) {
          const a = (i / segs) * Math.PI * 2;
          ringPts.push(nx + Math.cos(a) * r * 1.15, ny + Math.sin(a) * r * 1.15, nz);
        }
        const cGeo = b.geo(new THREE.BufferGeometry());
        cGeo.setAttribute('position', new THREE.Float32BufferAttribute(ringPts, 3));
        const cLine = new THREE.Line(
          cGeo,
          b.mat(
            new THREE.LineDashedMaterial({
              color: 0x94a3b8,
              dashSize: 0.006,
              gapSize: 0.005,
              transparent: true,
              opacity: 0.6,
              depthWrite: false,
              toneMapped: false,
            })
          )
        );
        cLine.computeLineDistances();
        cLine.renderOrder = 21;
        this.paramFx.add(cLine);
      } else if (isAruco) {
        // 4 amber corner L-brackets searching for missing ArUco marker
        const half = Math.max(0.026, Math.max(region.halfX, region.halfY) * 1.15);
        const arm = half * 0.42;
        const pts: number[] = [];
        for (const [sx, sy] of [
          [1, 1],
          [-1, 1],
          [-1, -1],
          [1, -1],
        ]) {
          const cx = tx + sx * half;
          const cy = ty + sy * half;
          pts.push(cx, cy, overlayZ, cx - sx * arm, cy, overlayZ);
          pts.push(cx, cy, overlayZ, cx, cy - sy * arm, overlayZ);
        }
        const brGeo = b.geo(new THREE.BufferGeometry());
        brGeo.setAttribute('position', new THREE.Float32BufferAttribute(pts, 3));
        const br = new THREE.LineSegments(
          brGeo,
          b.mat(
            new THREE.LineBasicMaterial({
              color: 0xf59e0b,
              transparent: true,
              opacity: 0.95,
              depthWrite: false,
              toneMapped: false,
            })
          )
        );
        br.renderOrder = 23;
        this.paramFx.add(br);
      } else if (isDepthOnly) {
        // 6x6 wireframe Z-relief depth grid over workpiece + compact warning sprite
        const cells = 6;
        const gx = Math.max(0.042, region.halfX * 1.45);
        const gy = Math.max(0.042, region.halfY * 1.45);
        const zBase = Math.max(0.008, region.target[2]);
        const relief = (u: number, v: number): number => {
          const r2 = u * u + v * v;
          return zBase + 0.004 + 0.022 * Math.exp(-r2 * 2.4);
        };
        const pts: number[] = [];
        for (let ix = 0; ix <= cells; ix++) {
          const u = (ix / cells) * 2 - 1;
          for (let iy = 0; iy <= cells; iy++) {
            const v = (iy / cells) * 2 - 1;
            const px = tx + u * gx;
            const py = ty + v * gy;
            const pz = relief(u, v);
            if (ix < cells) {
              const u2 = ((ix + 1) / cells) * 2 - 1;
              pts.push(px, py, pz, tx + u2 * gx, py, relief(u2, v));
            }
            if (iy < cells) {
              const v2 = ((iy + 1) / cells) * 2 - 1;
              pts.push(px, py, pz, px, ty + v2 * gy, relief(u, v2));
            }
          }
        }
        const gridGeo = b.geo(new THREE.BufferGeometry());
        gridGeo.setAttribute('position', new THREE.Float32BufferAttribute(pts, 3));
        const gridLines = new THREE.LineSegments(
          gridGeo,
          b.mat(
            new THREE.LineBasicMaterial({
              color: 0xa78bfa,
              transparent: true,
              opacity: 0.92,
              depthWrite: false,
              toneMapped: false,
            })
          )
        );
        gridLines.renderOrder = 23;
        this.paramFx.add(gridLines);

        this.addParamSprite(
          pick('仅 Z 起伏 · 无语义', 'Z Relief · No Semantics'),
          'warn',
          [tx, ty, overlayZ + 0.046],
          [0.145, 0.026]
        );
      } else if (isClosedLoop) {
        // Bright emerald double concentric tracking rings around target pose
        const ringMat = b.mat(
          new THREE.MeshBasicMaterial({
            color: 0x10b981,
            transparent: true,
            opacity: 0.92,
            side: THREE.DoubleSide,
            depthWrite: false,
            toneMapped: false,
          })
        );
        const innerMat = b.mat(
          new THREE.MeshBasicMaterial({
            color: 0x34d399,
            transparent: true,
            opacity: 0.95,
            side: THREE.DoubleSide,
            depthWrite: false,
            toneMapped: false,
          })
        );
        const rInner = Math.max(0.018, Math.min(region.halfX, region.halfY) * 0.65);
        const rOuter = rInner + 0.015;
        const m1 = new THREE.Mesh(b.geo(new THREE.RingGeometry(rInner, rInner + 0.0038, 48)), innerMat);
        m1.position.set(tx, ty, overlayZ);
        m1.renderOrder = 23;
        const m2 = new THREE.Mesh(b.geo(new THREE.RingGeometry(rOuter, rOuter + 0.0042, 48)), ringMat);
        m2.position.set(tx, ty, overlayZ + 0.0004);
        m2.renderOrder = 23;
        this.paramFx.add(m1, m2);

        // 4 tracking cross ticks
        const tickPts: number[] = [];
        for (let i = 0; i < 4; i++) {
          const a = (i * Math.PI) / 2;
          tickPts.push(
            tx + Math.cos(a) * (rInner - 0.004),
            ty + Math.sin(a) * (rInner - 0.004),
            overlayZ + 0.0005,
            tx + Math.cos(a) * (rOuter + 0.007),
            ty + Math.sin(a) * (rOuter + 0.007),
            overlayZ + 0.0005
          );
        }
        const tGeo = b.geo(new THREE.BufferGeometry());
        tGeo.setAttribute('position', new THREE.Float32BufferAttribute(tickPts, 3));
        const ticks = new THREE.LineSegments(
          tGeo,
          b.mat(
            new THREE.LineBasicMaterial({
              color: 0x34d399,
              transparent: true,
              opacity: 0.95,
              depthWrite: false,
              toneMapped: false,
            })
          )
        );
        ticks.renderOrder = 23;
        this.paramFx.add(ticks);
      } else {
        // yolo_detect / yolo_obb / yolo_segment: cyan 2D bounding box (+ Z-depth ticks + mask contour)
        const hx = region.halfX * 1.12;
        const hy = region.halfY * 1.12;
        const rotZ = vp.detector === 'yolo_obb' ? THREE.MathUtils.degToRad(22) : 0;
        const cos = Math.cos(rotZ);
        const sin = Math.sin(rotZ);
        const rotPt = (lx: number, ly: number, z: number): [number, number, number] => [
          tx + lx * cos - ly * sin,
          ty + lx * sin + ly * cos,
          z,
        ];
        const p0 = rotPt(-hx, -hy, overlayZ);
        const p1 = rotPt(hx, -hy, overlayZ);
        const p2 = rotPt(hx, hy, overlayZ);
        const p3 = rotPt(-hx, hy, overlayZ);
        const boxGeo = b.geo(new THREE.BufferGeometry());
        boxGeo.setAttribute(
          'position',
          new THREE.Float32BufferAttribute([...p0, ...p1, ...p2, ...p3], 3)
        );
        const boxLoop = new THREE.LineLoop(
          boxGeo,
          b.mat(
            new THREE.LineBasicMaterial({
              color: 0x22d3ee,
              transparent: true,
              opacity: 0.96,
              depthWrite: false,
              toneMapped: false,
            })
          )
        );
        boxLoop.renderOrder = 23;
        this.paramFx.add(boxLoop);

        if (vp.depth) {
          // Cyan Z-depth tick bars at the 4 corners
          const zLo = Math.max(0.004, region.target[2] - 0.01);
          const zHi = overlayZ + 0.018;
          const depthPts: number[] = [];
          for (const [lx, ly] of [
            [-hx, -hy],
            [hx, -hy],
            [hx, hy],
            [-hx, hy],
          ]) {
            const [wx, wy] = rotPt(lx, ly, overlayZ);
            depthPts.push(wx, wy, zLo, wx, wy, zHi);
            depthPts.push(wx - 0.005, wy, zHi, wx + 0.005, wy, zHi);
          }
          const dGeo = b.geo(new THREE.BufferGeometry());
          dGeo.setAttribute('position', new THREE.Float32BufferAttribute(depthPts, 3));
          const dBars = new THREE.LineSegments(
            dGeo,
            b.mat(
              new THREE.LineBasicMaterial({
                color: 0x67e8f9,
                transparent: true,
                opacity: 0.92,
                depthWrite: false,
                toneMapped: false,
              })
            )
          );
          dBars.renderOrder = 23;
          this.paramFx.add(dBars);
        }

        if (vp.maskFocus) {
          // Inner cyan instance mask contour
          const segs = 14;
          const maskPts: number[] = [];
          for (let i = 0; i < segs; i++) {
            const a = (i / segs) * Math.PI * 2;
            const mod = 0.72 + 0.08 * Math.cos(a * 3);
            const [mx, my, mz] = rotPt(Math.cos(a) * hx * mod, Math.sin(a) * hy * mod, overlayZ + 0.001);
            maskPts.push(mx, my, mz);
          }
          const mGeo = b.geo(new THREE.BufferGeometry());
          mGeo.setAttribute('position', new THREE.Float32BufferAttribute(maskPts, 3));
          const mLoop = new THREE.LineLoop(
            mGeo,
            b.mat(
              new THREE.LineBasicMaterial({
                color: 0x67e8f9,
                transparent: true,
                opacity: 0.94,
                depthWrite: false,
                toneMapped: false,
              })
            )
          );
          mLoop.renderOrder = 24;
          this.paramFx.add(mLoop);
        }
      }
    }

    // Visual D (Sandbox Workflow Table Preview) — Quarantine zone & skipped station indicator
    if (showSandboxWf) {
      if (wf?.routeMode === 'isolate_all') {
        const qx = 0.16;
        const qy = 0.14;
        const qz = 0.005;
        const qFill = new THREE.Mesh(
          b.geo(new THREE.CircleGeometry(0.036, 40)),
          b.mat(
            new THREE.MeshBasicMaterial({
              color: 0xf59e0b,
              transparent: true,
              opacity: 0.16,
              side: THREE.DoubleSide,
              depthWrite: false,
              toneMapped: false,
            })
          )
        );
        qFill.position.set(qx, qy, qz);
        qFill.renderOrder = 18;
        this.paramFx.add(qFill);

        const qOuter = new THREE.Mesh(
          b.geo(new THREE.RingGeometry(0.033, 0.039, 48)),
          b.mat(
            new THREE.MeshBasicMaterial({
              color: 0xf97316,
              transparent: true,
              opacity: 0.92,
              side: THREE.DoubleSide,
              depthWrite: false,
              toneMapped: false,
            })
          )
        );
        qOuter.position.set(qx, qy, qz + 0.0005);
        qOuter.renderOrder = 19;
        this.paramFx.add(qOuter);

        const qInner = new THREE.Mesh(
          b.geo(new THREE.RingGeometry(0.017, 0.020, 36)),
          b.mat(
            new THREE.MeshBasicMaterial({
              color: 0xfbbf24,
              transparent: true,
              opacity: 0.88,
              side: THREE.DoubleSide,
              depthWrite: false,
              toneMapped: false,
            })
          )
        );
        qInner.position.set(qx, qy, qz + 0.0008);
        qInner.renderOrder = 19;
        this.paramFx.add(qInner);

        this.addParamSprite(pick('NG 隔离区', 'Quarantine'), 'warn', [qx, qy, 0.068], [0.115, 0.024]);
      }

      if (wf?.stationMode === 'skip_station') {
        const [sx, sy, sz] = this.getMiddleStationSpot(sceneId);
        const skipMat = b.mat(
          new THREE.MeshBasicMaterial({
            color: 0x94a3b8,
            transparent: true,
            opacity: 0.72,
            side: THREE.DoubleSide,
            depthWrite: false,
            toneMapped: false,
          })
        );
        const skipRing = new THREE.Mesh(b.geo(new THREE.RingGeometry(0.022, 0.026, 36)), skipMat);
        skipRing.position.set(sx, sy, sz);
        skipRing.renderOrder = 19;
        this.paramFx.add(skipRing);

        const slash = new THREE.Mesh(b.geo(box(0.044, 0.0036, 0.0012)), skipMat);
        slash.position.set(sx, sy, sz + 0.0005);
        slash.rotation.z = Math.PI / 4;
        slash.renderOrder = 20;
        this.paramFx.add(slash);

        this.addParamSprite(
          pick('已跳过过站', 'Station Skipped'),
          'warn',
          [sx, sy, sz + 0.044],
          [0.118, 0.023]
        );
      }
    }

    // Visual A — Divider Clearance Plane, Height Ruler & Coupled Dynamic Sag
    if (openSlot === 'motion' && controls.viaPointZ && this.metasByName.has('divider_wall')) {
      const wallMeta = this.metasByName.get('divider_wall');
      const wp = wallMeta?.pos ?? [0.25, -0.065, 0.025];
      const hx = wallMeta?.size[0] || 0.075;
      const wallTopM = wallMeta
        ? (wallMeta.pos ? wallMeta.pos[2] : 0.025) + (wallMeta.size[2] ?? 0)
        : isSandbox || sceneId.startsWith('template_')
          ? 0
          : DIVIDER_WALL_TOP_M;
      const dyn = computeDynamicClearance(viaZ, speedScale, linearSpeedMps, wallTopM);
      const effZ = dyn.effectiveZ;
      const warnThresholdMm = dyn.safeThresholdMm + 20;
      const tone: 'danger' | 'warn' | 'ok' = !dyn.dynamicSafe
        ? 'danger'
        : dyn.effectiveMm < warnThresholdMm || dyn.cornerSagMm >= 4
          ? 'warn'
          : 'ok';
      const hex = tone === 'danger' ? 0xef4444 : tone === 'warn' ? 0xf59e0b : 0x10b981;

      const planeW = hx * 2 + 0.03;
      const planeD = 0.09;
      const plane = new THREE.Mesh(
        b.geo(new THREE.PlaneGeometry(planeW, planeD)),
        b.mat(
          new THREE.MeshBasicMaterial({
            color: hex,
            transparent: true,
            opacity: 0.22,
            side: THREE.DoubleSide,
            depthWrite: false,
            toneMapped: false,
          })
        )
      );
      plane.position.set(wp[0], wp[1], effZ);
      plane.renderOrder = 18;
      this.paramFx.add(plane);

      const hw = planeW / 2;
      const hd = planeD / 2;
      const borderGeo = b.geo(new THREE.BufferGeometry());
      borderGeo.setAttribute(
        'position',
        new THREE.Float32BufferAttribute(
          [-hw, -hd, 0, hw, -hd, 0, hw, hd, 0, -hw, hd, 0],
          3
        )
      );
      const border = new THREE.LineLoop(
        borderGeo,
        b.mat(
          new THREE.LineBasicMaterial({
            color: hex,
            transparent: true,
            opacity: 0.92,
            depthWrite: false,
            toneMapped: false,
          })
        )
      );
      border.position.set(wp[0], wp[1], effZ);
      border.renderOrder = 19;
      this.paramFx.add(border);

      if (dyn.cornerSagMm >= 3) {
        const planBorderGeo = b.geo(new THREE.BufferGeometry());
        planBorderGeo.setAttribute(
          'position',
          new THREE.Float32BufferAttribute(
            [-hw, -hd, 0, hw, -hd, 0, hw, hd, 0, -hw, hd, 0, -hw, -hd, 0],
            3
          )
        );
        const planBorder = new THREE.Line(
          planBorderGeo,
          b.mat(
            new THREE.LineDashedMaterial({
              color: 0xe2e8f0,
              dashSize: 0.008,
              gapSize: 0.005,
              transparent: true,
              opacity: 0.65,
              depthWrite: false,
              toneMapped: false,
            })
          )
        );
        planBorder.computeLineDistances();
        planBorder.position.set(wp[0], wp[1], viaZ);
        planBorder.renderOrder = 18;
        this.paramFx.add(planBorder);

        const sagH = Math.max(0.002, viaZ - effZ);
        const sagColor = !dyn.dynamicSafe ? 0xef4444 : 0xf59e0b;
        const sagBar = new THREE.Mesh(
          b.geo(box(0.0045, 0.0045, sagH)),
          b.mat(
            new THREE.MeshBasicMaterial({
              color: sagColor,
              transparent: true,
              opacity: 0.92,
              depthWrite: false,
              toneMapped: false,
            })
          )
        );
        sagBar.position.set(wp[0], wp[1], (effZ + viaZ) / 2);
        sagBar.renderOrder = 20;
        this.paramFx.add(sagBar);
      }

      const rulerX = wp[0] + hx + 0.018;
      const rulerH = Math.max(0.16, viaZ + 0.02, dyn.safeThresholdMm / 1000 + 0.02);
      const ruler = new THREE.Mesh(
        b.geo(box(0.0022, 0.0022, rulerH)),
        b.mat(
          new THREE.MeshBasicMaterial({
            color: 0x94a3b8,
            transparent: true,
            opacity: 0.78,
            depthWrite: false,
            toneMapped: false,
          })
        )
      );
      ruler.position.set(rulerX, wp[1], rulerH / 2);
      ruler.renderOrder = 18;
      this.paramFx.add(ruler);

      // Dynamic safety clearance tick + wall top tick + current effective Z tick
      const safeTick = new THREE.Mesh(
        b.geo(box(0.018, 0.003, 0.0024)),
        b.mat(
          new THREE.MeshBasicMaterial({
            color: 0xf59e0b,
            transparent: true,
            opacity: 0.95,
            depthWrite: false,
            toneMapped: false,
          })
        )
      );
      safeTick.position.set(rulerX, wp[1], dyn.safeThresholdMm / 1000);
      safeTick.visible = wallTopM > 0;
      safeTick.renderOrder = 19;
      this.paramFx.add(safeTick);

      const wallTick = new THREE.Mesh(
        b.geo(box(0.01, 0.0025, 0.002)),
        b.mat(
          new THREE.MeshBasicMaterial({
            color: 0x64748b,
            transparent: true,
            opacity: 0.85,
            depthWrite: false,
            toneMapped: false,
          })
        )
      );
      wallTick.position.set(rulerX, wp[1], wallTopM);
      wallTick.visible = wallTopM > 0;
      wallTick.renderOrder = 18;
      this.paramFx.add(wallTick);

      const curTick = new THREE.Mesh(
        b.geo(box(0.014, 0.0034, 0.0028)),
        b.mat(
          new THREE.MeshBasicMaterial({
            color: hex,
            transparent: true,
            opacity: 0.95,
            depthWrite: false,
            toneMapped: false,
          })
        )
      );
      curTick.position.set(rulerX, wp[1], effZ);
      curTick.renderOrder = 20;
      this.paramFx.add(curTick);

      if (dyn.cornerSagMm >= 3) {
        this.addParamSprite(
          pick(
            `实测 ${dyn.effectiveMm}mm (=${dyn.viaMm}−${dyn.cornerSagMm}滞后)`,
            `Eff ${dyn.effectiveMm}mm (${dyn.viaMm}−${dyn.cornerSagMm})`
          ),
          !dyn.dynamicSafe ? 'danger' : 'warn',
          [wp[0] + hx + 0.075, wp[1], Math.max(0.055, effZ)],
          [0.19, 0.033]
        );
      } else {
        const mm = dyn.viaMm;
        const label =
          !dyn.dynamicSafe
            ? pick(`${mm}mm · 撞隔板!`, `${mm}mm · Hits Wall!`)
            : dyn.effectiveMm < warnThresholdMm
              ? pick(`${mm}mm · 擦边风险`, `${mm}mm · Tight Margin`)
              : pick(`${mm}mm · 安全越障`, `${mm}mm · Safe Clear`);
        this.addParamSprite(label, tone, [wp[0] + hx + 0.07, wp[1], Math.max(0.04, effZ)], [0.13, 0.026]);
      }

      if (!dyn.dynamicSafe) {
        const impactRing = new THREE.Mesh(
          b.geo(new THREE.RingGeometry(0.022, 0.031, 48)),
          b.mat(
            new THREE.MeshBasicMaterial({
              color: 0xef4444,
              transparent: true,
              opacity: 0.92,
              side: THREE.DoubleSide,
              depthWrite: false,
              toneMapped: false,
            })
          )
        );
        impactRing.position.set(wp[0], wp[1], Math.max(0.03, effZ) + 0.0005);
        impactRing.renderOrder = 20;
        this.paramFx.add(impactRing);
      }
    }

    // Visual C — 3D ICT Probe Dwell Timer Ring
    if (openSlot === 'motion' && controls.dwellSlider && this.metasByName.has('fixture_base')) {
      const pad = this.metasByName.get('fixture_pad') ?? this.metasByName.get('fixture_base')!;
      const [fx, fy] = pad.pos ?? [0.27, 0.01, 0.022];
      const ratio = Math.max(0.05, Math.min(1, dwell / 1.2));
      const valid = dwell >= 1.2;
      const tone: 'ok' | 'danger' = valid ? 'ok' : 'danger';
      const hex = valid ? 0x10b981 : 0xef4444;

      const bgRing = new THREE.Mesh(
        b.geo(new THREE.RingGeometry(0.038, 0.044, 48)),
        b.mat(
          new THREE.MeshBasicMaterial({
            color: 0x0f172a,
            transparent: true,
            opacity: 0.78,
            side: THREE.DoubleSide,
            depthWrite: false,
            toneMapped: false,
          })
        )
      );
      bgRing.position.set(fx, fy, 0.024);
      bgRing.renderOrder = 18;
      this.paramFx.add(bgRing);

      const progRing = new THREE.Mesh(
        b.geo(new THREE.RingGeometry(0.038, 0.044, 48, 1, Math.PI / 2, -ratio * Math.PI * 2)),
        b.mat(
          new THREE.MeshBasicMaterial({
            color: hex,
            transparent: true,
            opacity: 0.95,
            side: THREE.DoubleSide,
            depthWrite: false,
            toneMapped: false,
          })
        )
      );
      progRing.position.set(fx, fy, 0.0245);
      progRing.renderOrder = 19;
      this.paramFx.add(progRing);

      const label = valid
        ? pick(`${dwell.toFixed(1)}s · 测通锁存 ✓`, `${dwell.toFixed(1)}s · Test OK ✓`)
        : pick(`${dwell.toFixed(1)}s < 1.2s · 中断 ✕`, `${dwell.toFixed(1)}s < 1.2s · Abort ✕`);
      this.addParamSprite(label, tone, [fx, fy, 0.078], [0.13, 0.026]);
    }

    // Visual D — 3D PASS / NG Dual-Bin Routing Arcs
    if (
      openSlot === 'safety' &&
      controls.ngSorting &&
      this.metasByName.has('ng_mat') &&
      this.metasByName.has('outfeed_mat')
    ) {
      const fixPos = (this.metasByName.get('fixture_pad')?.pos ?? [0.27, 0.01, 0.022]) as [
        number,
        number,
        number,
      ];
      const passPos = (this.metasByName.get('outfeed_mat')?.pos ?? [0.26, 0.14, 0.012]) as [
        number,
        number,
        number,
      ];
      const ngPos = (this.metasByName.get('ng_mat')?.pos ?? [0.16, 0.14, 0.012]) as [
        number,
        number,
        number,
      ];

      const addRouteArc = (
        from: [number, number, number],
        to: [number, number, number],
        apexZ: number,
        colorHex: number
      ): void => {
        const p0 = new THREE.Vector3(from[0], from[1], from[2]);
        const p2 = new THREE.Vector3(to[0], to[1], to[2]);
        const p1 = new THREE.Vector3((from[0] + to[0]) / 2, (from[1] + to[1]) / 2, apexZ);
        const curve = new THREE.QuadraticBezierCurve3(p0, p1, p2);

        const arcMat = b.mat(
          new THREE.MeshBasicMaterial({
            color: colorHex,
            transparent: true,
            opacity: 0.88,
            depthWrite: false,
            toneMapped: false,
          })
        );
        const tube = new THREE.Mesh(b.geo(new THREE.TubeGeometry(curve, 24, 0.0022, 8, false)), arcMat);
        tube.renderOrder = 19;
        this.paramFx.add(tube);

        const cone = new THREE.Mesh(b.geo(new THREE.ConeGeometry(0.0055, 0.013, 12)), arcMat);
        const tangent = curve.getTangent(1).normalize();
        cone.quaternion.setFromUnitVectors(new THREE.Vector3(0, 1, 0), tangent);
        cone.position.copy(p2);
        cone.renderOrder = 20;
        this.paramFx.add(cone);

        const targetRing = new THREE.Mesh(
          b.geo(new THREE.RingGeometry(0.016, 0.021, 32)),
          b.mat(
            new THREE.MeshBasicMaterial({
              color: colorHex,
              transparent: true,
              opacity: 0.85,
              side: THREE.DoubleSide,
              depthWrite: false,
              toneMapped: false,
            })
          )
        );
        targetRing.position.set(to[0], to[1], to[2] + 0.0005);
        targetRing.renderOrder = 19;
        this.paramFx.add(targetRing);
      };

      if (ngSorting) {
        addRouteArc(fixPos, [passPos[0], passPos[1], 0.016], 0.095, 0x10b981);
        this.addParamSprite(
          pick('PASS → 绿仓', 'PASS Bin'),
          'ok',
          [passPos[0] + 0.02, passPos[1] + 0.015, 0.065],
          [0.115, 0.023]
        );

        addRouteArc(fixPos, [ngPos[0], ngPos[1], 0.016], 0.085, 0xf43f5e);
        this.addParamSprite(
          pick('NG → 红仓隔离', 'NG Isolate'),
          'danger',
          [ngPos[0] - 0.02, ngPos[1] + 0.015, 0.065],
          [0.12, 0.024]
        );
      } else {
        addRouteArc(fixPos, [passPos[0], passPos[1], 0.016], 0.095, 0xf59e0b);
        this.addParamSprite(
          pick('⚠ 未分流：NG 混入绿仓!', '⚠ Unsorted: NG Mixed!'),
          'warn',
          [passPos[0], passPos[1], 0.072],
          [0.145, 0.029]
        );

        const xMat = b.mat(
          new THREE.MeshBasicMaterial({
            color: 0xef4444,
            transparent: true,
            opacity: 0.65,
            depthWrite: false,
            toneMapped: false,
          })
        );
        const barGeo = b.geo(box(0.036, 0.004, 0.002));
        for (const angle of [Math.PI / 4, -Math.PI / 4]) {
          const bar = new THREE.Mesh(barGeo, xMat);
          bar.position.set(ngPos[0], ngPos[1], 0.014);
          bar.rotation.z = angle;
          bar.renderOrder = 19;
          this.paramFx.add(bar);
        }
      }
    }

    // Visual E — Level 3 AOI Pillar Keep-out & Pneumatic Shuttle Collision-Guard Preview
    if (openSlot === 'safety' && (this.metasByName.has('aoi_column') || this.metasByName.has('shuttle_arm'))) {
      if (this.metasByName.has('aoi_column')) {
        const aoiPos = this.getGeomPosOrFallback('aoi_column', [0.266, -0.065, 0.075]);
        if (!keepoutActive) {
          const pFrom = new THREE.Vector3(0.23, -0.14, 0.11);
          const pTo = new THREE.Vector3(aoiPos[0], aoiPos[1], 0.11);
          const arrowGeo = b.geo(new THREE.BufferGeometry().setFromPoints([pFrom, pTo]));
          const arrowLine = new THREE.Line(
            arrowGeo,
            b.mat(
              new THREE.LineDashedMaterial({
                color: 0xef4444,
                dashSize: 0.008,
                gapSize: 0.005,
                transparent: true,
                opacity: 0.94,
                depthWrite: false,
                toneMapped: false,
              })
            )
          );
          arrowLine.computeLineDistances();
          arrowLine.renderOrder = 21;
          this.paramFx.add(arrowLine);

          const dir = pTo.clone().sub(pFrom).normalize();
          const head = new THREE.Mesh(
            b.geo(new THREE.ConeGeometry(0.0065, 0.015, 12)),
            b.mat(
              new THREE.MeshBasicMaterial({
                color: 0xef4444,
                transparent: true,
                opacity: 0.94,
                depthWrite: false,
                toneMapped: false,
              })
            )
          );
          head.quaternion.setFromUnitVectors(new THREE.Vector3(0, 1, 0), dir);
          head.position.copy(pTo);
          head.renderOrder = 22;
          this.paramFx.add(head);

          this.addParamSprite(
            pick('直连必撞 150mm 立柱!', 'Direct Hits 150mm Pillar!'),
            'danger',
            [aoiPos[0] + 0.01, aoiPos[1], 0.198],
            [0.195, 0.034]
          );
        } else {
          const bypassRing = new THREE.Mesh(
            b.geo(new THREE.RingGeometry(0.014, 0.019, 32)),
            b.mat(
              new THREE.MeshBasicMaterial({
                color: 0x10b981,
                transparent: true,
                opacity: 0.9,
                side: THREE.DoubleSide,
                depthWrite: false,
                toneMapped: false,
              })
            )
          );
          bypassRing.position.set(0.192, -0.055, Math.max(0.09, viaZ));
          bypassRing.renderOrder = 20;
          this.paramFx.add(bypassRing);

          this.addParamSprite(
            pick('围栏生效 · X=192mm 侧向绕行 ✓', 'Fence ON · Detour X=192mm ✓'),
            'ok',
            [aoiPos[0] + 0.01, aoiPos[1], 0.198],
            [0.195, 0.034]
          );
        }
      }

      if (this.metasByName.has('shuttle_arm')) {
        const boxColor = collisionGuard ? 0xf59e0b : 0xef4444;
        const sweepBox = new THREE.Box3(
          new THREE.Vector3(0.16, -0.039, 0.09),
          new THREE.Vector3(0.21, -0.011, 0.114)
        );
        const sweepHelper = new THREE.Box3Helper(sweepBox, new THREE.Color(boxColor));
        const hMat = sweepHelper.material as THREE.LineBasicMaterial;
        hMat.transparent = true;
        hMat.opacity = 0.85;
        hMat.depthWrite = false;
        this.paramFx.add(sweepHelper);
        b.geo(sweepHelper.geometry);
        b.mat(hMat);

        this.addParamSprite(
          collisionGuard
            ? pick('滑台伸出 · 防撞急停等缩回 ✓', 'Shuttle · Pause & Auto-Resume ✓')
            : pick('无防撞 · 硬顶滑台撞飞 PCB!', 'No Guard · Crash Drops PCB!'),
          collisionGuard ? 'info' : 'danger',
          [0.095, -0.092, 0.142],
          [0.195, 0.034]
        );
      }
    }
  }

  dispose(): void {
    this.paramPreview = null;
    this.clearProps();
    this.wsBag.dispose();
    this.shared.dispose();
    this.holdBadgeTex?.dispose();
    this.holdBadgeTex = null;
    this.holdBadge = null;
    this.textures = {};
    this.root.removeFromParent();
  }
}
