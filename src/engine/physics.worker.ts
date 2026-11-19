/**
 * Pure Web Worker & Headless Physics Simulation Engine for reBot Cyclops.
 * Executes MuJoCo WASM, armd_core FFI planning & safety guards, contact detection,
 * vacuum suction constraints, runtime tool hot-swapping, and multimodal ONNX policy execution.
 */

import type {
  BundleFile,
  EpisodeRunResult,
  FailureCode,
  GeomMeta,
  GuardStatus,
  JobRunConfig,
  KeepoutBoxSpec,
  SandboxBlock,
  SandboxBlockKind,
  SandboxSceneSpec,
  SandboxTemplateId,
  SimSnapshot,
  VisionPipelineSpec,
} from '../adapters/types.ts';
import { ArmdCoreWasm } from './armdCore.ts';
import { MAX_KEEPOUT_BOXES, mergeEffectiveKeepoutBoxes } from './realArmDeploy.ts';
import {
  DIVIDER_WALL_TOP_M,
  LEVELS,
  computeDynamicClearance,
  computeVisionIonBudget,
  evaluateLevelPass,
  resolveVisionPipeline,
} from './levels.ts';
import {
  FAILURE_IO_KEYS,
  ensureFailureVisual,
  makeBinContamination,
  makeCollisionImpact,
  makeCrushSpill,
  makeKeepoutViolation,
  makePerceptionReject,
  makePoseOffsetMiss,
  makeProcessUnmet,
  makeResourceOverflow,
  makeServoOverload,
  makeToolMismatch,
  makeVacuumLeak,
} from './failureCatalog.ts';
import { computePreviewGhostTrajectory } from './scenePreviews.ts';
import {
  CUSTOM_KEEPOUT_GEOM_PREFIX,
  computeSandboxDynamicTrajectory,
  computeSandboxGhostTrajectory,
  defaultBlocksForTemplate,
  defaultSandboxSceneForTemplate,
  getTemplateObstacleLayout,
  isSandboxTemplateId,
  normalizeSandboxSceneForTemplate,
  patchSceneWorldXmlAndKeepouts,
} from './sandboxSpec.ts';

declare const process: any;

const ASSET_QUERY = '?v=2';

// Dynamics constants
const MODEL_OFFSETS_RAD = [0, 0, 0, 0, 0, -Math.PI / 2];
const COFFEE_HORIZ_READY_Q = [-1.1912, -1.2874, -0.4529, 0.554, -1.4081, 0.1848, 0.0];
const COFFEE_BTN_HOVER_Q = [0.5973, -1.3746, -1.2417, 1.1471, 0.0, 1.571, 0.0];
const JAW_M_PER_RAD = 0.0425 / 5.7;
const KPOS_DM = [25, 25, 25, 25, 25, 25, 25];
const KV_DM = [8, 8, 8, 1.5, 1.5, 1.5, 0.5];
const TORQUE_DM = [27, 27, 27, 7, 7, 7, 7];
const NO_LOAD_DM = [52, 52, 52, 200, 200, 200, 200].map((rpm) => (rpm * 2 * Math.PI) / 60);

const PCB_CORNER_OFFSETS_END_FRAME: [number, number, number][] = [
  [0.03, 0.022, 0.005],
  [0.03, -0.022, 0.005],
  [-0.03, 0.022, 0.005],
  [-0.03, -0.022, 0.005],
];

function clamp(v: number, lo: number, hi: number): number {
  return Math.min(Math.max(v, lo), hi);
}

function mulberry32(seed: number): () => number {
  let a = (seed || 0) >>> 0;
  return () => {
    a |= 0;
    a = (a + 0x6d2b79f5) | 0;
    let t = Math.imul(a ^ (a >>> 15), 1 | a);
    t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

const dec = new TextDecoder();

export class PhysicsEngineWorker {
  private baseUrl = './';
  private mujoco: any = null;
  private model: any = null;
  private data: any = null;
  private armdCore: ArmdCoreWasm | null = null;
  private ortPromise: Promise<any> | null = null;
  private policySession: any = null;
  private policyModelKey: string | null = null;
  private lastSeed = 42;
  private lastResetSeed = 42;
  private rawSceneWorldXml: string | null = null;
  private baseKeepouts: KeepoutBoxSpec[] = [];
  private templatePatchedKeepouts: KeepoutBoxSpec[] = [];
  private baseBodyPositions: Map<number, [number, number, number]> = new Map();
  private lastAppliedSceneKey: string | null = null;
  private lastAppliedChaosKey: string | null = null;
  private isNgSampled = false;
  private activeJitterOffset: [number, number] = [0, 0];
  private activeTemplateId: SandboxTemplateId | null = null;
  private activeBlockProgress: {
    blockId: string;
    blockIndex: number;
    blockCount: number;
    kind: SandboxBlockKind;
  } | null = null;

  private disposeSceneHandles(): void {
    this.suctionWelds = {};
    this.objects = [];
    this.geomMetas = [];
    this.obstacleGeoms.clear();
    this.shuttleGeoms.clear();
    this.armToolGeoms.clear();
    this.objGeomIds.clear();
    this.leftFingerGeoms.clear();
    this.rightFingerGeoms.clear();
    this.objGeomToName.clear();
    this.idx = null;
    this.tcpSiteId = -1;
    this.attachBid = -1;
    this.shuttleSlideJid = -1;

    if (this.data) {
      try {
        this.data.delete();
      } catch (_) {}
      this.data = null;
    }
    if (this.model) {
      try {
        this.model.delete();
      } catch (_) {}
      this.model = null;
    }
  }

  private currentBundle: BundleFile | null = null;
  private activeToolId = 'default';
  private currentConfig: JobRunConfig | null = null;
  private simGeneration = 0;
  private activeRunAborted = false;

  private seq = 0;
  private positions: number[] = [0, 0, 0, 0, 0, Math.PI / 2, 0];
  private targetPositions: number[] | null = null;
  private attachedObject: string | null = null;
  private io: Record<string, boolean | number> = {};
  private inputChannels = new Set<string>();
  private suctionWelds: Record<string, number> = {};
  private objects: Array<{
    name: string;
    body: string;
    bid: number;
    qadr: number;
    dadr: number;
    geoms: number[];
    defaultPos: [number, number, number];
    defaultQuat: [number, number, number, number];
    jitterXy: number;
  }> = [];
  private geomMetas: GeomMeta[] = [];
  private idx: any = null;
  private tcpSiteId = -1;
  private attachBid = -1;
  private shuttleSlideJid = -1;
  private latched: Record<string, boolean> = {};
  private lastPolicyDebug: SimSnapshot['policyDebug'] = null;
  private obstacleGeoms = new Set<number>();
  private shuttleGeoms = new Set<number>();
  private allowShuttleHoldPause = false;
  private shuttleHoldInProgress = false;
  private visionModelConfig: {
    fovyDeg?: number;
    widthPx?: number;
    heightPx?: number;
    noiseSigmaPxRgb?: number;
    noiseSigmaPxYolo?: number;
    cameraPos?: [number, number, number];
    cameraMat?: number[];
  } = {};
  private armToolGeoms = new Set<number>();
  private objGeomIds = new Map<string, Set<number>>();
  private leftFingerGeoms = new Set<number>();
  private rightFingerGeoms = new Set<number>();
  private objGeomToName = new Map<number, string>();
  private guardStatus: GuardStatus = {
    following_error: false,
    collision: false,
    collision_fault: false,
    collision_hold: false,
    torque_hold: false,
    simulation_s: 0,
  };
  private lastExtra: number[] = [];
  private lastCollidedObsGeom: string | undefined = undefined;

  private async loadBytes(relPath: string): Promise<Uint8Array> {
    const cleanRel = relPath.replace(/^\/+/, '');
    try {
      const url = new URL(cleanRel, this.baseUrl).href;
      const res = await fetch(url);
      if (res.ok) {
        const buf = await res.arrayBuffer();
        return new Uint8Array(buf);
      }
    } catch (_) {}

    // Node / Vitest filesystem fallback
    if (typeof process !== 'undefined' && process.versions?.node) {
      try {
        const fsMod = 'node:fs';
        const pathMod = 'node:path';
        const urlMod = 'node:url';
        const fs = await import(/* @vite-ignore */ fsMod);
        const path = await import(/* @vite-ignore */ pathMod);
        const urlHelper = await import(/* @vite-ignore */ urlMod);
        let baseDir = process.cwd();
        if (this.baseUrl.startsWith('file://')) {
          baseDir = urlHelper.fileURLToPath(this.baseUrl);
        } else if (!this.baseUrl.startsWith('http')) {
          baseDir = path.resolve(process.cwd(), this.baseUrl);
        }
        const fsRel = cleanRel.split('?')[0];
        const filename = fsRel.split('/').pop()!;
        const candidates = [
          path.resolve(baseDir, fsRel),
          path.resolve(process.cwd(), 'public', fsRel),
          path.resolve(process.cwd(), fsRel),
          path.resolve(process.cwd(), 'public/bundles/level5_policy', filename),
        ];
        for (const p of candidates) {
          if (fs.existsSync(p)) {
            return fs.readFileSync(p);
          }
        }
      } catch (_) {}
    }
    throw new Error(`Failed to load bytes for ${relPath}`);
  }

  private async loadText(relPath: string): Promise<string> {
    const bytes = await this.loadBytes(relPath);
    return dec.decode(bytes);
  }

  public async init(baseUrl: string): Promise<void> {
    const raw = baseUrl.endsWith('/') ? baseUrl : `${baseUrl}/`;
    if (
      !(typeof process !== 'undefined' && process.versions?.node) &&
      typeof self !== 'undefined' &&
      (self as any).location?.href &&
      !raw.startsWith('http') &&
      !raw.startsWith('file:')
    ) {
      this.baseUrl = new URL(raw, (self as any).location.href).href;
    } else {
      this.baseUrl = raw;
    }

    // 1. Load MuJoCo WASM and ArmdCoreWasm in parallel
    const loadMujocoPromise = (async () => {
      let mod: any;
      try {
        const mujocoUrl = new URL('wasm/mujoco_wasm.js' + ASSET_QUERY, this.baseUrl).href;
        mod = await import(/* @vite-ignore */ mujocoUrl);
      } catch (_) {
        if (typeof process !== 'undefined' && process.versions?.node) {
          const pathMod = 'node:path';
          const path = await import(/* @vite-ignore */ pathMod);
          const p = path.resolve(process.cwd(), 'public/wasm/mujoco_wasm.js');
          mod = await import(/* @vite-ignore */ p);
        }
      }
      const loadMujoco = mod.default || mod;
      this.mujoco = await loadMujoco();
      try {
        this.mujoco.FS.mkdir('/working');
      } catch (_) {}
      try {
        this.mujoco.FS.mount(this.mujoco.MEMFS, { root: '.' }, '/working');
      } catch (_) {}
    })();

    // 2. Load ArmdCoreWasm FFI
    const loadArmdPromise = (async () => {
      const armdBytes = await this.loadBytes('wasm/armd_core.wasm' + ASSET_QUERY);
      this.armdCore = await ArmdCoreWasm.loadFromBytes(armdBytes);
    })();

    await Promise.all([loadMujocoPromise, loadArmdPromise]);
  }

  private async ensureOrt(): Promise<any> {
    if ((globalThis as any).ort) return (globalThis as any).ort;
    if (!this.ortPromise) {
      this.ortPromise = (async () => {
        let ort: any = null;
        if (typeof process !== 'undefined' && process.versions?.node) {
          try {
            const pathMod = 'node:path';
            const fsMod = 'node:fs';
            const vmMod = 'node:vm';
            const path = await import(/* @vite-ignore */ pathMod);
            const fs = await import(/* @vite-ignore */ fsMod);
            const vm = await import(/* @vite-ignore */ vmMod);
            const p = path.resolve(process.cwd(), 'public/wasm/ort.wasm.min.js');
            const code = fs.readFileSync(p, 'utf8');
            (vm as any).runInThisContext(code, {
              importModuleDynamically: (vm.constants as any)?.USE_MAIN_CONTEXT_DEFAULT_LOADER,
            });
            ort = (globalThis as any).ort;
          } catch (_) {}
        }
        if (!ort) {
          if (typeof importScripts === 'function') {
            try {
              const ortUrl = new URL('wasm/ort.wasm.min.js', this.baseUrl).href;
              importScripts(ortUrl);
              ort = (self as any).ort || (globalThis as any).ort;
            } catch (_) {}
          }
          if (!ort) {
            const code = await this.loadText('wasm/ort.wasm.min.js');
            const fn = new Function(
              'self',
              code + '; return typeof ort !== "undefined" ? ort : self.ort;'
            );
            ort = fn(typeof self !== 'undefined' ? self : globalThis);
          }
        }
        if (ort?.env?.wasm) {
          if (typeof process !== 'undefined' && process.versions?.node) {
            const pathMod = 'node:path';
            const path = await import(/* @vite-ignore */ pathMod);
            ort.env.wasm.wasmPaths = path.resolve(process.cwd(), 'public/wasm') + '/';
          } else {
            ort.env.wasm.wasmPaths = new URL('wasm/', this.baseUrl).href;
            ort.env.wasm.proxy = false;
          }
          ort.env.wasm.numThreads = 1;
        }
        (globalThis as any).ort = ort;
        return ort;
      })();
    }
    return this.ortPromise;
  }

  private async ensureMeshesLoaded(mjcfXml: string): Promise<void> {
    const mj = this.mujoco;
    if (!mj?.FS) return;
    try {
      mj.FS.mkdir('/working/so101');
    } catch (_) {}

    const regex = /file="([^"]+\.stl)"/gi;
    const matches = Array.from(mjcfXml.matchAll(regex));
    const allFilenames = Array.from(new Set(matches.map((m) => m[1].split('/').pop()!)));
    const missing: string[] = [];

    for (const filename of allFilenames) {
      const memfsPath = `/working/so101/${filename}`;
      let exists = false;
      try {
        const stat = mj.FS.stat(memfsPath);
        if (stat && stat.size > 0) exists = true;
      } catch (_) {}
      if (!exists) {
        missing.push(filename);
      }
    }

    if (missing.length > 0) {
      const results = await Promise.all(
        missing.map(async (filename) => {
          try {
            const buf = await this.loadBytes(`models/so101/${filename}${ASSET_QUERY}`);
            return { filename, buf };
          } catch (_) {
            return { filename, buf: null };
          }
        })
      );
      for (const { filename, buf } of results) {
        if (buf && buf.length > 0) {
          try {
            mj.FS.writeFile(`/working/so101/${filename}`, buf);
            mj.FS.writeFile(`/working/${filename}`, buf);
          } catch (_) {}
        }
      }
    }
  }

  private ensureObjectCollisions(xml: string): string {
    if (!xml) return xml;
    const tagged = xml.replace(
      /<geom\s+([^>]*?)(\/?)>/gi,
      (match, attrs, slash) => {
        const nameMatch = attrs.match(/name=["']([^"']+)["']/);
        const name = nameMatch ? nameMatch[1] : '';
        if (name === 'shuttle_housing' || name === 'shuttle_arm') {
          const clean = attrs
            .replace(/\bcontype=["'][^"']*["']/gi, '')
            .replace(/\bconaffinity=["'][^"']*["']/gi, '')
            .trim()
            .replace(/\/$/, '')
            .trim();
          return `<geom ${clean} contype="1" conaffinity="1"${slash ? ' />' : '>'}`;
        }
        if (
          !attrs.includes('class="world"') &&
          !attrs.includes('class="visual"') &&
          !attrs.includes('class="jaw"') &&
          !attrs.includes('contype=')
        ) {
          // Only tag world geoms / obstacles / objects, not arm links
          if (
            !name.includes('link') &&
            !name.includes('finger') &&
            !name.includes('palm') &&
            !name.includes('motor') &&
            !name.includes('carriage') &&
            !name.includes('pad') &&
            !name.includes('sts3215')
          ) {
            const clean = attrs.trim().replace(/\/$/, '').trim();
            return `<geom ${clean} contype="1" conaffinity="1"${slash ? ' />' : '>'}`;
          }
        }
        return match;
      }
    );
    return this.stabilizeFreejointCylinders(tagged);
  }

  /** Adds a hidden high-friction box base pad under upright freejoint cylinders to eliminate placement jitter. */
  private stabilizeFreejointCylinders(xml: string): string {
    if (!xml) return xml;
    const usedNames = new Set<string>();
    for (const gm of xml.matchAll(/<geom\b[^>]*>/gi)) {
      const nm = gm[0].match(/\bname=["']([^"']+)["']/);
      if (nm) usedNames.add(nm[1]);
    }
    let fallbackSeq = 0;

    return xml.replace(
      /<body\b(?:[^>"']|"[^"]*"|'[^']*')*(?<!\/)>(?:(?!<body\b)[\s\S])*?<\/body>/gi,
      (bodyBlock) => {
        if (!bodyBlock.includes('<freejoint') || bodyBlock.includes('_base_pad')) {
          return bodyBlock;
        }
        return bodyBlock.replace(/<geom\s+[^>]*?\/>/gi, (geomTag) => {
          if (
            !/\btype=["']cylinder["']/.test(geomTag) ||
            /\b(?:euler|quat|axisangle|xyaxes|zaxis)=/.test(geomTag) ||
            /\bcontype=["']0["']/.test(geomTag) ||
            /\bconaffinity=["']0["']/.test(geomTag) ||
            /\bclass=["']visual["']/.test(geomTag)
          ) {
            return geomTag;
          }
          const sizeMatch = geomTag.match(/\bsize="([^"]+)"/);
          if (!sizeMatch) return geomTag;
          const sizeParts = sizeMatch[1].trim().split(/\s+/).map(Number);
          if (sizeParts.length < 2 || !Number.isFinite(sizeParts[0]) || !Number.isFinite(sizeParts[1])) {
            return geomTag;
          }
          const [R, H] = sizeParts;
          if (H <= 0.005) return geomTag;

          const nameMatch = geomTag.match(/\bname=["']([^"']+)["']/);
          const baseCandidate = nameMatch ? `${nameMatch[1]}_base_pad` : `cyl_${++fallbackSeq}_base_pad`;
          let padName = baseCandidate;
          if (usedNames.has(padName)) {
            let suffix = 1;
            while (usedNames.has(`${baseCandidate}_${suffix}`)) {
              suffix++;
            }
            padName = `${baseCandidate}_${suffix}`;
          }
          usedNames.add(padName);

          const posMatch = geomTag.match(/\bpos="([^"]+)"/);
          const posParts = posMatch ? posMatch[1].trim().split(/\s+/).map(Number) : [0, 0, 0];
          const gx = Number.isFinite(posParts[0]) ? posParts[0] : 0;
          const gy = Number.isFinite(posParts[1]) ? posParts[1] : 0;
          const gz = Number.isFinite(posParts[2]) ? posParts[2] : 0;

          const updatedGeom = geomTag.replace(/\bsize="[^"]+"/, `size="${R} ${(H - 0.0008).toFixed(4)}"`);
          const padHalf = (R * 0.56).toFixed(4);
          const padZ = (gz - H + 0.001).toFixed(4);
          const basePad = `\n      <geom name="${padName}" type="box" pos="${gx} ${gy} ${padZ}" size="${padHalf} ${padHalf} 0.0010" group="3" rgba="0 0 0 0" friction="0.9 0.02 0.005" condim="4" contype="1" conaffinity="1"/>`;
          return `${updatedGeom}${basePad}`;
        });
      }
    );
  }

  private cloneKeepoutBoxes(boxes: any): KeepoutBoxSpec[] {
    if (!Array.isArray(boxes)) return [];
    return boxes.map((b: any) => {
      const minSrc = b.min ?? b.min_m ?? [0, 0, 0];
      const maxSrc = b.max ?? b.max_m ?? [0, 0, 0];
      const out: KeepoutBoxSpec = {
        name: String(b.name ?? ''),
        min: [Number(minSrc[0]), Number(minSrc[1]), Number(minSrc[2])],
        max: [Number(maxSrc[0]), Number(maxSrc[1]), Number(maxSrc[2])],
      };
      if (b.min_m) out.min_m = [Number(b.min_m[0]), Number(b.min_m[1]), Number(b.min_m[2])];
      if (b.max_m) out.max_m = [Number(b.max_m[0]), Number(b.max_m[1]), Number(b.max_m[2])];
      return out;
    });
  }

  private resolveActiveTemplateId(
    bundle: BundleFile | null,
    config: JobRunConfig | null
  ): SandboxTemplateId | null {
    const url = bundle?.bundle_url || '';
    if (url) {
      if (/level\d/i.test(url)) return null;
      const urlMatch = url.match(/(template_coffee|template_pcb|template_screwdriver|template_so101_pick)/);
      if (urlMatch && isSandboxTemplateId(urlMatch[1])) {
        return urlMatch[1];
      }
    }
    const pid = config?.programId || '';
    if (pid) {
      if (/^level\d/i.test(pid)) return null;
      if (isSandboxTemplateId(pid)) return pid;
    }
    if (bundle?.bundle_id && isSandboxTemplateId(bundle.bundle_id)) {
      return bundle.bundle_id;
    }
    if (bundle?.scene_id && isSandboxTemplateId(bundle.scene_id)) {
      return bundle.scene_id;
    }
    if (bundle?.scene_id === 'screw_fastening') return 'template_screwdriver';
    if (bundle?.scene_id === 'lab_desktop') return 'template_so101_pick';
    if (config?.sandboxScene || (config?.sandboxBlocks && config.sandboxBlocks.length > 0)) {
      if (bundle?.scene_id === 'coffee_kiosk') return 'template_coffee';
      if (bundle?.scene_id === 'pcb_inspection') return 'template_pcb';
    }
    return null;
  }

  private makeSandboxSceneKey(
    templateId: SandboxTemplateId,
    norm: SandboxSceneSpec,
    customKeepouts: KeepoutBoxSpec[] = []
  ): string {
    return `${templateId}|${norm.dividerHeightMm}|${norm.aoiColumnEnabled}|${norm.shuttleMode}|${JSON.stringify(customKeepouts)}`;
  }

  private recordBaseBodyPositions(): void {
    this.baseBodyPositions.clear();
    const m = this.model;
    const mjObj = this.mujoco?.mjtObj;
    if (!m || !mjObj?.mjOBJ_BODY) return;

    const bodyNames = new Set<string>(this.objects.map((o) => o.body));
    for (const extra of ['assembly_carrier', 'screw1', 'screw2', 'pcb', 'cup', 'pod', 'cube']) {
      bodyNames.add(extra);
    }
    for (const bname of bodyNames) {
      const bid = this.findId(mjObj.mjOBJ_BODY.value, bname);
      if (bid >= 0) {
        this.baseBodyPositions.set(bid, [
          m.body_pos[bid * 3],
          m.body_pos[bid * 3 + 1],
          m.body_pos[bid * 3 + 2],
        ]);
      }
    }
  }

  private async recompileBundleScene(
    toolId: string,
    sceneWorldXml: string | null | undefined,
    resetSeed: number
  ): Promise<boolean> {
    if (!this.currentBundle || !this.currentBundle.base_xml || !this.armdCore) return false;

    let toolPack: any = null;
    let toolXml: string | undefined = undefined;
    let toolPreset: string | undefined = undefined;
    if (this.currentBundle.tool_packs?.[toolId]) {
      const pack = this.currentBundle.tool_packs[toolId];
      toolPack = pack.tool_manifest;
      toolXml = pack.tool_xml;
      if (!toolXml && pack.tool_preset) {
        toolPreset = pack.tool_preset;
      }
    } else if (toolId === 'default' || toolId === 'suction' || toolId === 'screwdriver') {
      toolPreset = toolId;
    }

    const sceneXml = sceneWorldXml ? this.ensureObjectCollisions(sceneWorldXml) : undefined;

    const composeRes = this.armdCore.composeMjcfSync({
      base_xml: this.currentBundle.base_xml,
      scene_world_xml: sceneXml,
      tool_preset: toolPreset,
      tool_xml: toolXml,
      tool_manifest: toolPack,
    });

    let xml = composeRes.mjcf_xml || composeRes.xml;
    if (!composeRes.ok || !xml) {
      return false;
    }
    xml = this.ensureObjectCollisions(xml);

    const mj = this.mujoco;
    await this.ensureMeshesLoaded(xml);
    mj.FS.writeFile('/working/scene.xml', xml);

    let newModel: any = null;
    let newData: any = null;
    try {
      newModel = mj.MjModel.loadFromXML('/working/scene.xml');
      newData = new mj.MjData(newModel);
      mj.mj_forward(newModel, newData);
    } catch (err) {
      if (newData) {
        try {
          newData.delete();
        } catch (_) {}
      }
      if (newModel) {
        try {
          newModel.delete();
        } catch (_) {}
      }
      throw err;
    }

    this.disposeSceneHandles();
    this.model = newModel;
    this.data = newData;

    this.activeToolId = toolId;
    if (toolPack) {
      this.currentBundle.tool_manifest = toolPack;
    } else {
      this.currentBundle.tool_manifest = composeRes.tool_manifest ?? null;
    }
    this.buildIndexer();
    this.indexSceneAndWelds();
    this.recordBaseBodyPositions();

    const tm = toolPack || composeRes.tool_manifest || {};
    const tcpOffset = tm.tcp_offset || [0, 0, 0];
    this.armdCore.setToolEnvelopeSync(tcpOffset, []);

    this.resetScene(resetSeed);
    this.extractGeomMetas();

    if (typeof self !== 'undefined' && typeof (self as any).postMessage === 'function') {
      (self as any).postMessage({ type: 'geomMetasUpdated', geomMetas: this.getGeomMetas() });
    }
    return true;
  }

  private installKeepoutsOrThrow(boxes: KeepoutBoxSpec[]): void {
    if (!this.armdCore) return;
    if (boxes.length > MAX_KEEPOUT_BOXES) {
      throw new Error(`Keep-out box count (${boxes.length}) exceeds max limit of ${MAX_KEEPOUT_BOXES}.`);
    }
    const res = this.armdCore.setKeepoutSync(boxes);
    if (!res?.ok) {
      throw new Error(res?.message || res?.code || 'KEEPOUT_REJECTED');
    }
  }

  private getEffectiveKeepouts(config?: JobRunConfig | null): KeepoutBoxSpec[] {
    const base =
      this.templatePatchedKeepouts.length > 0
        ? this.templatePatchedKeepouts
        : this.currentBundle?.scene_manifest?.keepout_boxes ?? this.baseKeepouts;
    return mergeEffectiveKeepoutBoxes(base, config?.customKeepoutBoxes ?? []);
  }

  public async ensureSandboxSceneComposed(
    templateId: SandboxTemplateId,
    scene?: Partial<SandboxSceneSpec>,
    customKeepouts: KeepoutBoxSpec[] = []
  ): Promise<void> {
    if (!this.rawSceneWorldXml || !this.currentBundle || !this.currentBundle.base_xml || !this.armdCore) {
      return;
    }
    const norm = normalizeSandboxSceneForTemplate(templateId, scene);
    const sceneKey = this.makeSandboxSceneKey(templateId, norm, customKeepouts);
    if (sceneKey === this.lastAppliedSceneKey) {
      return;
    }

    const prevPatchedKeepouts = this.templatePatchedKeepouts.map((b) => ({
      ...b,
      min: [...b.min] as [number, number, number],
      max: [...b.max] as [number, number, number],
    }));
    const prevWorldXml = this.currentBundle.scene_world_xml ?? this.rawSceneWorldXml;

    const patched = patchSceneWorldXmlAndKeepouts(
      this.rawSceneWorldXml,
      this.baseKeepouts,
      templateId,
      norm,
      customKeepouts
    );

    const ok = await this.recompileBundleScene(this.activeToolId, patched.xml, this.lastResetSeed);
    if (!ok) {
      throw new Error('Failed to recompile sandbox scene MJCF.');
    }
    try {
      this.installKeepoutsOrThrow(
        this.currentConfig?.keepoutActive === false ? [] : patched.keepouts
      );
    } catch (keepoutErr) {
      try {
        await this.recompileBundleScene(this.activeToolId, prevWorldXml, this.lastResetSeed);
        if (this.currentConfig?.keepoutActive === false) {
          this.armdCore.setKeepoutSync([]);
        } else {
          this.armdCore.setKeepoutSync(prevPatchedKeepouts);
        }
      } catch (_) {}
      this.lastAppliedSceneKey = null;
      throw keepoutErr;
    }

    this.templatePatchedKeepouts = patched.keepouts;
    this.currentBundle.scene_world_xml = patched.xml;
    if (!this.currentBundle.scene_manifest) {
      this.currentBundle.scene_manifest = {};
    }
    this.currentBundle.scene_manifest.keepout_boxes = patched.keepouts;
    this.lastAppliedSceneKey = sceneKey;
  }

  public async loadBundle(bundle: BundleFile, seed = 42): Promise<void> {
    const sm = bundle.scene_manifest || {};
    const tm = bundle.tool_manifest || {};
    const rawKeepoutBoxes = Array.isArray(sm.keepout_boxes) ? sm.keepout_boxes : [];
    if (rawKeepoutBoxes.length > MAX_KEEPOUT_BOXES) {
      throw new Error(
        `Keep-out box count (${rawKeepoutBoxes.length}) exceeds max limit of ${MAX_KEEPOUT_BOXES}.`
      );
    }
    const candidateBaseKeepouts = this.cloneKeepoutBoxes(rawKeepoutBoxes);
    const candidateTemplatePatchedKeepouts = this.cloneKeepoutBoxes(rawKeepoutBoxes);
    const candidateTemplateId = this.resolveActiveTemplateId(bundle, null);
    const newPolicyKey = `${bundle.bundle_id}:${bundle.model_onnx_rel ?? ''}:${bundle.mjcf_xml?.length ?? 0}:${JSON.stringify(bundle.policy_manifest ?? null)}`;

    const candidateInputChannels = new Set<string>();
    for (const ioItem of [...(sm.io || []), ...(tm.io || [])]) {
      if (ioItem.direction === 'input') {
        candidateInputChannels.add(String(ioItem.name));
      }
    }
    const candidateIo: Record<string, boolean | number> = {};
    for (const ioItem of [...(sm.io || []), ...(tm.io || [])]) {
      candidateIo[String(ioItem.name)] = 'default' in ioItem ? ioItem.default : false;
    }

    const cfgTplId = this.currentConfig?.programId;
    const isMatchingCfg = Boolean(
      candidateTemplateId &&
      cfgTplId &&
      isSandboxTemplateId(cfgTplId) &&
      cfgTplId === candidateTemplateId
    );
    const matchingCfgScene = isMatchingCfg ? this.currentConfig?.sandboxScene : undefined;
    const matchingCustomKeepouts = isMatchingCfg ? (this.currentConfig?.customKeepoutBoxes ?? []) : [];
    if (
      this.armdCore &&
      bundle.scene_world_xml &&
      bundle.base_xml &&
      candidateTemplateId &&
      (matchingCfgScene || matchingCustomKeepouts.length > 0)
    ) {
      const normCfgScene = normalizeSandboxSceneForTemplate(candidateTemplateId, matchingCfgScene);
      patchSceneWorldXmlAndKeepouts(
        bundle.scene_world_xml,
        candidateBaseKeepouts,
        candidateTemplateId,
        normCfgScene,
        matchingCustomKeepouts
      );
    }

    // Ensure STL meshes and compiled MJCF succeed BEFORE touching live handles or releasing policySession
    const xmlToLoad = this.ensureObjectCollisions(bundle.mjcf_xml);
    await this.ensureMeshesLoaded(xmlToLoad);

    const mj = this.mujoco;
    mj.FS.writeFile('/working/scene.xml', xmlToLoad);

    let newModel: any = null;
    let newData: any = null;
    try {
      newModel = mj.MjModel.loadFromXML('/working/scene.xml');
      newData = new mj.MjData(newModel);
      mj.mj_forward(newModel, newData);
    } catch (err) {
      if (newData) {
        try {
          newData.delete();
        } catch (_) {}
      }
      if (newModel) {
        try {
          newModel.delete();
        } catch (_) {}
      }
      throw err;
    }

    // Validate candidate keepouts on armdCore BEFORE disposing old handles or releasing policySession
    if (this.armdCore && rawKeepoutBoxes.length > 0) {
      const prevKeepouts =
        this.currentConfig?.keepoutActive === false ? [] : this.getEffectiveKeepouts(this.currentConfig);
      try {
        this.installKeepoutsOrThrow(rawKeepoutBoxes);
      } catch (keepoutErr) {
        try {
          newData.delete();
        } catch (_) {}
        try {
          newModel.delete();
        } catch (_) {}
        try {
          this.armdCore.setKeepoutSync(prevKeepouts);
        } catch (_) {}
        throw keepoutErr;
      }
    }

    // Release previous policy session ONLY after candidate scene & keepouts succeed
    if (this.policySession && (this.policyModelKey !== newPolicyKey || !bundle.model_onnx_rel)) {
      try {
        await this.policySession.release?.();
      } catch (_) {}
      this.policySession = null;
    }

    // Dispose old MuJoCo model/data handles ONLY after all candidate checks succeed
    this.disposeSceneHandles();
    this.model = newModel;
    this.data = newData;

    this.lastSeed = seed;
    this.lastResetSeed = seed;
    this.simGeneration++;
    this.currentBundle = bundle;
    this.activeToolId = bundle.tool_id || 'default';
    this.attachedObject = null;
    this.latched = {};
    this.lastPolicyDebug = null;
    this.activeBlockProgress = null;
    this.rawSceneWorldXml = bundle.scene_world_xml ?? null;
    this.lastAppliedSceneKey = null;
    this.lastAppliedChaosKey = null;
    this.isNgSampled = false;
    this.activeJitterOffset = [0, 0];
    this.baseBodyPositions.clear();
    this.policyModelKey = newPolicyKey;
    this.inputChannels = candidateInputChannels;
    this.baseKeepouts = candidateBaseKeepouts;
    this.templatePatchedKeepouts = candidateTemplatePatchedKeepouts;
    this.activeTemplateId = candidateTemplateId;
    this.io = candidateIo;
    this.clearTransientIo();

    this.buildIndexer();
    this.indexSceneAndWelds();
    this.recordBaseBodyPositions();
    this.extractGeomMetas();

    // Sync armdCore profile and tool envelope synchronously
    if (this.armdCore) {
      this.armdCore.initProfileSync(this.idx.robot);
      if (rawKeepoutBoxes.length > 0) {
        this.installKeepoutsOrThrow(rawKeepoutBoxes);
      } else {
        this.armdCore.setKeepoutSync([]);
      }
      const tcpOffset = tm.tcp_offset || [0, 0, 0];
      this.armdCore.setToolEnvelopeSync(tcpOffset, []);
      this.armdCore.resetGuardsSync();
    }

    if (this.activeTemplateId) {
      const defaultScene = defaultSandboxSceneForTemplate(this.activeTemplateId);
      this.lastAppliedSceneKey = this.makeSandboxSceneKey(this.activeTemplateId, defaultScene, []);
      if (matchingCfgScene || matchingCustomKeepouts.length > 0) {
        await this.ensureSandboxSceneComposed(
          this.activeTemplateId,
          matchingCfgScene,
          matchingCustomKeepouts
        );
      }
    }

    this.resetScene(seed);
  }

  public async hotSwapTool(toolId: string): Promise<void> {
    if (!this.currentBundle || !this.currentBundle.base_xml || !this.armdCore) return;
    if (this.activeToolId === toolId) return;
    await this.recompileBundleScene(toolId, this.currentBundle.scene_world_xml, this.lastSeed);
  }

  public resetScene(seed = 42): void {
    this.lastSeed = seed;
    this.lastResetSeed = seed;
    const m = this.model;
    const d = this.data;
    const ix = this.idx;
    if (!m || !d || !ix) return;

    this.simGeneration++;
    this.activeRunAborted = true;

    // Reset all velocities, accelerations, and simulation internal states
    if (typeof this.mujoco.mj_resetData === 'function') {
      this.mujoco.mj_resetData(m, d);
    }
    d.time = 0;
    const rng = mulberry32(seed);

    // Restore clean baseline body positions before applying sandbox jitter
    if (this.activeTemplateId) {
      for (const [bid, basePos] of this.baseBodyPositions.entries()) {
        if (bid >= 0 && bid < m.nbody) {
          m.body_pos[bid * 3] = basePos[0];
          m.body_pos[bid * 3 + 1] = basePos[1];
          m.body_pos[bid * 3 + 2] = basePos[2];
        }
      }
    }

    // Re-initialize this.io defaults from scene_manifest and tool_manifest so nothing bleeds across batch runs
    const sm = this.currentBundle?.scene_manifest || {};
    const tm = this.currentBundle?.tool_manifest || {};
    this.io = {};
    for (const ioItem of [...(sm.io || []), ...(tm.io || [])]) {
      this.io[String(ioItem.name)] = 'default' in ioItem ? ioItem.default : false;
    }
    this.clearTransientIo();

    // 1. Reset arm joints to safe non-singular ready pose
    const levelId = this.currentBundle?.scene_id || '';
    let q0: number[];
    if (ix.robot === 'so-arm101') {
      q0 = [0.0, -0.85, 0.90, 1.50, Math.PI / 2, 1.0];
    } else if (levelId.includes('coffee') || levelId.includes('speed')) {
      q0 = [0.0, -1.167, -1.565, 1.435, 0.0, Math.PI / 2, 0.0];
    } else {
      q0 = [0.0, -1.167, -1.565, 1.88, 0.0, Math.PI / 2, 0.0];
    }

    for (let i = 0; i < ix.dof; i++) {
      const qVal = q0[i] ?? 0;
      if (ix.robot === 'b601dm') {
        d.qpos[ix.qposAdr[i]] = i < 6 ? qVal + ix.offsets[i] : qVal * ix.toolScale;
      } else {
        d.qpos[ix.qposAdr[i]] = qVal;
      }
      d.qvel[ix.dofAdr[i]] = 0;
    }

    // Explicitly reset coupled/follower jaw joints
    if (ix.rightQpos >= 0) {
      d.qpos[ix.rightQpos] = 0;
    }
    if (ix.rightDof !== undefined && ix.rightDof >= 0) {
      d.qvel[ix.rightDof] = 0;
    }

    // 2. Reset objects
    const isPolicy = Boolean(this.currentBundle?.policy_manifest);
    for (const obj of this.objects) {
      const jid = m.body_jntadr[obj.bid];
      const jtype = jid >= 0 ? m.jnt_type[jid] : -1;

      if (jtype === 0) {
        // Free joint
        let px = obj.defaultPos[0];
        let py = obj.defaultPos[1];
        const isL2 =
          !this.activeTemplateId &&
          (this.currentBundle?.bundle_url?.includes('level2') ||
            this.currentConfig?.programId?.includes('level2') ||
            this.currentBundle?.bundle_id?.includes('level2') ||
            this.currentBundle?.scene_id?.includes('level2'));
        if (isL2 && obj.name === 'cup') {
          px = 0.292 + (rng() - 0.5) * 0.012;
          py = -0.048 + (rng() - 0.5) * 0.012;
        } else if (isPolicy && obj.jitterXy > 0) {
          // Sample polar annulus between 0.019m and 0.024m so blind nominal pick misses
          const ang = rng() * 2 * Math.PI;
          const r = 0.019 + rng() * 0.005;
          px += Math.cos(ang) * r;
          py += Math.sin(ang) * r;
        }

        d.qpos[obj.qadr] = px;
        d.qpos[obj.qadr + 1] = py;
        d.qpos[obj.qadr + 2] = obj.defaultPos[2];
        for (let k = 0; k < 4; k++) d.qpos[obj.qadr + 3 + k] = obj.defaultQuat[k];
        for (let k = 0; k < 6; k++) d.qvel[obj.dadr + k] = 0;
      } else if (jtype >= 1) {
        // Slide or hinge joint (e.g. screws, buttons)
        d.qpos[obj.qadr] = 0;
        d.qvel[obj.dadr] = 0;
      }
    }

    // Apply deterministic sandbox jitter & NG sampling when active bundle is a sandbox template
    if (this.activeTemplateId) {
      const tplScene = normalizeSandboxSceneForTemplate(
        this.activeTemplateId,
        this.currentConfig?.sandboxScene ?? defaultSandboxSceneForTemplate(this.activeTemplateId)
      );
      let dx = 0;
      let dy = 0;
      if (tplScene.jitterMm > 0) {
        const radiusM = tplScene.jitterMm / 1000;
        const baseAng = (3 * Math.PI) / 4; // (-0.707, +0.707) clear XY inside all template workspaces at seed=42
        let ang = baseAng;
        if (seed !== 42) {
          const step = (((seed - 42) * 0.37) % 1 + 1) % 1;
          ang = Math.PI * 0.58 + step * (Math.PI * 0.34);
        }
        dx = Number((Math.cos(ang) * radiusM).toFixed(5));
        dy = Number((Math.sin(ang) * radiusM).toFixed(5));
      }
      this.activeJitterOffset = [dx, dy];

      if (dx !== 0 || dy !== 0) {
        if (this.activeTemplateId === 'template_screwdriver') {
          for (const bname of ['assembly_carrier', 'screw1', 'screw2']) {
            const bid = this.findId(this.mujoco.mjtObj.mjOBJ_BODY.value, bname);
            const basePos = bid >= 0 ? this.baseBodyPositions.get(bid) : undefined;
            if (bid >= 0 && basePos) {
              m.body_pos[bid * 3] = basePos[0] + dx;
              m.body_pos[bid * 3 + 1] = basePos[1] + dy;
              m.body_pos[bid * 3 + 2] = basePos[2];
            }
          }
        } else {
          const primaryName =
            this.activeTemplateId === 'template_pcb'
              ? 'pcb'
              : this.activeTemplateId === 'template_coffee'
                ? 'cup'
                : 'cube';
          const targetObj =
            this.objects.find((o) => o.name === primaryName) || this.objects[0];
          if (targetObj && m.body_jntadr[targetObj.bid] >= 0 && m.jnt_type[m.body_jntadr[targetObj.bid]] === 0) {
            d.qpos[targetObj.qadr] = targetObj.defaultPos[0] + dx;
            d.qpos[targetObj.qadr + 1] = targetObj.defaultPos[1] + dy;
          }
        }
      }

      if (tplScene.ngRatePct === 0) {
        this.isNgSampled = false;
      } else if (tplScene.ngRatePct === 100) {
        this.isNgSampled = true;
      } else {
        const bucket = (((seed * 7 + 1) % 10) + 10) % 10;
        this.isNgSampled = bucket < 3;
      }
      this.lastAppliedChaosKey = `${seed}|${tplScene.jitterMm}|${tplScene.ngRatePct}`;
    } else {
      this.activeJitterOffset = [0, 0];
      this.isNgSampled = false;
      this.lastAppliedChaosKey = null;
    }

    // Reset button or auxiliary joints if present
    const btnJid = this.findId(this.mujoco.mjtObj.mjOBJ_JOINT.value, 'brew_btn_joint');
    if (btnJid >= 0) {
      d.qpos[m.jnt_qposadr[btnJid]] = 0;
      d.qvel[m.jnt_dofadr[btnJid]] = 0;
    }
    const shuttleJid = this.findId(this.mujoco.mjtObj.mjOBJ_JOINT.value, 'shuttle_slide');
    if (shuttleJid >= 0) {
      d.qpos[m.jnt_qposadr[shuttleJid]] = 0;
      d.qvel[m.jnt_dofadr[shuttleJid]] = 0;
    }
    this.io.shuttle_ext = 0;
    this.io.shuttle_extended = false;
    this.io.collision_hold_active = 0;
    this.allowShuttleHoldPause = false;
    this.shuttleHoldInProgress = false;
    this.lastCollidedObsGeom = undefined;
    this.guardStatus.collision = false;
    this.guardStatus.collision_hold = false;

    this.releaseSuction();
    this.latched = {};
    this.lastPolicyDebug = null;
    this.mujoco.mj_forward(m, d);
    this.positions = this.readMotorPositions();
    this.targetPositions = this.positions.slice();

    if (this.armdCore) {
      this.armdCore.resetGuardsSync();
    }
  }

  public async setConfig(config: JobRunConfig): Promise<void> {
    this.currentConfig = config;
    this.activeTemplateId = this.resolveActiveTemplateId(this.currentBundle, config);

    if (config.toolId && config.toolId !== this.activeToolId && this.currentBundle?.base_xml) {
      await this.hotSwapTool(config.toolId);
    }

    if (this.activeTemplateId) {
      const normScene = normalizeSandboxSceneForTemplate(
        this.activeTemplateId,
        config.sandboxScene ?? defaultSandboxSceneForTemplate(this.activeTemplateId)
      );
      await this.ensureSandboxSceneComposed(
        this.activeTemplateId,
        normScene,
        config.customKeepoutBoxes ?? []
      );
      const expectedChaosKey = `${this.lastResetSeed}|${normScene.jitterMm}|${normScene.ngRatePct}`;
      if (this.lastAppliedChaosKey !== expectedChaosKey) {
        this.resetScene(this.lastResetSeed);
      }
    }

    if (this.armdCore && (this.currentBundle?.scene_manifest?.keepout_boxes || config.customKeepoutBoxes?.length)) {
      if (config.keepoutActive) {
        this.installKeepoutsOrThrow(this.getEffectiveKeepouts(config));
      } else {
        this.installKeepoutsOrThrow([]);
      }
    }
  }

  public setIo(channel: string, value: boolean | number): void {
    if (this.inputChannels.has(channel)) {
      throw new Error('IO_READONLY');
    }
    this.io[channel] = value;
    this.stepIo();
  }

  public async runJobProgram(
    config: JobRunConfig,
    onProgress?: (snap: SimSnapshot) => void,
    fastForward = false
  ): Promise<EpisodeRunResult> {
    const programId =
      config.programId ||
      this.currentConfig?.programId ||
      this.currentBundle?.scene_id ||
      this.currentBundle?.bundle_id ||
      'level';

    const startSimTime = this.data?.time || 0;
    const startTimeMs = Date.now();

    const result: EpisodeRunResult = {
      success: false,
      code: null,
      message: undefined,
      cycleTimeS: 0,
      simTimeS: 0,
      stagesCompleted: {},
      collisionOccurred: false,
      torqueHoldOccurred: false,
      finalIo: { ...this.io },
      trajectorySamples: 0,
    };

    await this.setConfig(config);
    this.activeRunAborted = false;
    const currentGen = this.simGeneration;

    this.io.keepout_active = Boolean(config.keepoutActive);
    this.clearTransientIo();
    this.latched = {};

    if (this.activeRunAborted || this.simGeneration !== currentGen) {
      result.code = 'PLAN_STALE';
      return result;
    }

    const vision = resolveVisionPipeline(config);
    const ion = computeVisionIonBudget(vision);
    if (ion.exceeded) {
      this.io.ion_oom = 1;
      result.code = 'ION_BUDGET_EXCEEDED';
      result.message = `reCamera SG2002 ION budget exceeded: ${ion.usedMb.toFixed(1)} MB > ${ion.totalMb.toFixed(1)} MB. Disable depth or reduce detector footprint.`;
      result.failureVisual = makeResourceOverflow({ usedMb: ion.usedMb, totalMb: ion.totalMb });
      return this.finalizeResult(result, startSimTime, startTimeMs, programId);
    }
    if (vision.maskFocus && vision.detector !== 'yolo_segment') {
      result.code = 'TASK_UNSUPPORTED';
      result.message = `Mask Focus requires instance segmentation (yolo_segment), but detector is '${vision.detector}'.`;
      result.failureVisual = makePerceptionReject({
        kind: 'mask_unsupported',
        focusMj: [0.16, 0.0, 0.34],
        sceneId: programId,
      });
      return this.finalizeResult(result, startSimTime, startTimeMs, programId);
    }

    try {
      this.currentConfig = config;
      this.armdCore?.resetGuardsSync();
      const effectiveKeepouts = this.getEffectiveKeepouts(config);
      if (config.keepoutActive && effectiveKeepouts.length > 0) {
        this.installKeepoutsOrThrow(effectiveKeepouts);
      } else {
        this.installKeepoutsOrThrow([]);
      }
      const isSo101 = this.idx.robot === 'so-arm101';
      const homePos = isSo101
        ? [0.0, 0.0, 0.0, 0.0, 0.0, 0.0]
        : [0.0, 0.0, 0.0, 0.0, 0.0, 1.5708, 0.0];

      const isCampaignLevel = /^level\d/i.test(programId);
      const isSandbox = !isCampaignLevel && (programId.startsWith('template_') || Boolean(config.sandboxWorkflow));
      const wf = isSandbox ? config.sandboxWorkflow : undefined;
      const stationMode = wf?.stationMode ?? 'default_process';
      const routeMode = wf?.routeMode ?? 'standard_place';

      if (!isCampaignLevel && this.activeTemplateId && isSandboxTemplateId(this.activeTemplateId)) {
        return await this.executeSandboxBlocks(
          this.activeTemplateId,
          config,
          result,
          programId,
          startSimTime,
          startTimeMs,
          onProgress,
          fastForward
        );
      }

      // -------------------------------------------------------------
      // LEVEL 1: Coffee Cup Pick, Brew Button & Place
      // -------------------------------------------------------------
      if (
        (programId.includes('coffee') || programId.includes('level1')) &&
        !programId.includes('vision') &&
        !programId.includes('speed')
      ) {
        if (isSandbox) this.io.workflow_phase = 1;
        if (config.toolId !== 'wide_cup_gripper') {
          const [pickX, pickY] = this.getObjectPosMj('cup', [0.27, -0.10, 0.035]);
          return await this.executeWrongCupTool(
            pickX,
            pickY,
            config.toolId,
            config,
            result,
            programId,
            startSimTime,
            startTimeMs,
            onProgress,
            fastForward
          );
        } else {
          await this.executeMoveJoints(
            COFFEE_HORIZ_READY_Q,
            Math.min(0.5, config.speedScale || 0.35),
            onProgress,
            fastForward
          );
        }

        let pickX = 0.270;
        let pickY = -0.10;
        const isDepthOnly = vision.detector === 'none' && vision.depth && !vision.onnxServo;
        if (vision.detector !== 'none' || isDepthOnly) {
          const scanRpy: [number, number, number] = [0, 0.16, 0.35];
          await this.executeCartesianMove([0.24, -0.06, 0.15], config, onProgress, fastForward, scanRpy);
          const [cupX, cupY] = this.getObjectPosMj('cup', [0.27, -0.10, 0.035]);
          const percFail = await this.validateScenePerception({
            vision,
            focusMj: [cupX, cupY, 0.05],
            targetGeom: 'cup',
            arucoMessage:
              'No ArUco fiducial marker found on paper coffee cup (TASK_UNSUPPORTED). Switch to YOLO Target Alignment or Blind Pose.',
            result,
            startSimTime,
            startTimeMs,
            programId,
            onProgress,
            fastForward,
            arucoDwellS: 0.35,
          });
          if (percFail) return percFail;

          await this.runRecameraScan(0.35, fastForward, onProgress, {
            servoTracking: Boolean(vision.onnxServo),
            detectedXY: [cupX, cupY],
          });
          pickX = cupX;
          pickY = cupY;
          result.stagesCompleted.vision_localized = true;
        }

        const pickYaw = 0.35 + Math.max(0, pickY - (-0.10)) * 5.0;
        const cupRpy: [number, number, number] = [0, 0.16, pickYaw];
        const archViaZ = isSandbox && routeMode === 'arch_safe'
          ? Math.max(config.viaPointZ ?? 0.14, 0.165)
          : 0.105;

        await this.executeCartesianMove([pickX, pickY, 0.105], config, onProgress, fastForward, cupRpy);
        await this.executeGripperAction(1.0, 0.2, onProgress, fastForward);

        await this.executeCartesianMove([pickX, pickY, 0.052], config, onProgress, fastForward, cupRpy);
        await this.executeGripperAction(0.0, 0.4, onProgress, fastForward);
        this.io.servo_tracking = false;

        const held = this.graspedByContacts();
        if (!held.has('cup')) {
          result.code = 'NOT_HOLDING';
          result.message = 'Gripper closed but contacts did not grasp cup.';
          return this.finalizeResult(result, startSimTime, startTimeMs, programId);
        }

        await this.executeCartesianMove([pickX, pickY, archViaZ], config, onProgress, fastForward, cupRpy);
        await this.simulateDwell(0.25, fastForward);

        const cupObj = this.objects.find((o) => o.name === 'cup');
        const cupBid = cupObj ? cupObj.bid : -1;
        const cupZ = cupBid >= 0 ? this.data.xpos[cupBid * 3 + 2] : 0;
        const tcpZ = this.data.site_xpos[this.tcpSiteId * 3 + 2];
        const heldAfterLift = this.graspedByContacts();

        if (cupZ < tcpZ - 0.03 || !heldAfterLift.has('cup')) {
          result.code = 'NOT_HOLDING';
          result.message = `Cup slipped from gripper during lift (cupZ=${cupZ.toFixed(3)}, tcpZ=${tcpZ.toFixed(3)}, held=${Array.from(heldAfterLift).join(',')}).`;
          return this.finalizeResult(result, startSimTime, startTimeMs, programId);
        }

        delete this.io.detected_x;
        delete this.io.detected_y;

        if (isSandbox) {
          const ok = await this.executeCoffeeTrayBrewServe(
            cupBid,
            config,
            result,
            onProgress,
            fastForward,
            { stationMode, routeMode, archViaZ, isSandbox: true }
          );
          if (!ok) {
            return this.finalizeResult(result, startSimTime, startTimeMs, programId);
          }
          result.success = true;
          return this.finalizeResult(result, startSimTime, startTimeMs, programId);
        }

        const ok = await this.executeCoffeeTrayBrewServe(
          cupBid,
          config,
          result,
          onProgress,
          fastForward
        );
        if (!ok) {
          return this.finalizeResult(result, startSimTime, startTimeMs, programId);
        }

        result.success = true;
        return this.finalizeResult(result, startSimTime, startTimeMs, programId);
      }

      // -------------------------------------------------------------
      // LEVEL 2: Hand-Eye Vision Localization (Cup Offset)
      // -------------------------------------------------------------
      else if (
        programId === 'level2_vision' ||
        (programId.includes('level2') && !programId.includes('speed')) ||
        (programId.includes('vision') && !programId.includes('policy'))
      ) {
        if (config.toolId === 'wide_cup_gripper') {
          await this.executeMoveJoints(
            COFFEE_HORIZ_READY_Q,
            Math.min(0.5, config.speedScale || 0.35),
            onProgress,
            fastForward
          );
        }

        const [initCupX, initCupY] = this.getObjectPosMj('cup', [0.292, -0.048, 0.035]);
        const isDepthOnly = vision.detector === 'none' && vision.depth && !vision.onnxServo;
        if (vision.detector === 'aruco' || isDepthOnly) {
          const scanRpy: [number, number, number] = [0, 0.16, 0.35];
          await this.executeCartesianMove([0.270, -0.10, 0.13], config, onProgress, fastForward, scanRpy);
          const percFail = await this.validateScenePerception({
            vision,
            focusMj: [initCupX, initCupY, 0.05],
            targetGeom: 'cup',
            arucoMessage:
              'No ArUco fiducial marker found on paper coffee cup (TASK_UNSUPPORTED). Switch to YOLO Target Alignment or Closed-Loop.',
            result,
            startSimTime,
            startTimeMs,
            programId,
            onProgress,
            fastForward,
            arucoDwellS: 0.35,
          });
          if (percFail) return percFail;
        }

        if (vision.detector === 'none' && !vision.onnxServo) {
          this.io.blind_miss = 1;
          this.io.nominal_x = 0.252;
          this.io.nominal_y = -0.118;
          this.io.actual_x = initCupX;
          this.io.actual_y = initCupY;

          const blindRpy: [number, number, number] = [0, 0.16, 0.35];
          await this.executeCartesianMove([0.252, -0.118, 0.13], config, onProgress, fastForward, blindRpy);
          await this.executeGripperAction(0.55, 0.2, onProgress, fastForward);
          await this.executeCartesianMove([0.252, -0.118, 0.056], config, onProgress, fastForward, blindRpy);
          await this.executeGripperAction(0.0, 0.4, onProgress, fastForward);
          await this.executeCartesianMove([0.252, -0.118, 0.13], config, onProgress, fastForward, blindRpy);
          result.code = 'NOT_HOLDING';
          result.message = 'Blind approach to fixed pose missed displaced cup. reCamera YOLO Target Alignment required.';
          result.failureVisual = makePoseOffsetMiss({
            kind: 'vision_blind_miss',
            nominalMj: [0.252, -0.118, 0.035],
            actualMj: [initCupX, initCupY, 0.035],
            targetGeom: 'cup',
          });
          return this.finalizeResult(result, startSimTime, startTimeMs, programId);
        } else {
          const cupObj = this.objects.find((o) => o.name === 'cup');
          const cupBid = cupObj ? cupObj.bid : -1;
          const isClosedLoop = Boolean(vision.onnxServo || config.policyEnabled);
          let cupX = initCupX;
          let cupY = initCupY;

          if (!isClosedLoop) {
            // #3 yolo_detect: Single-Shot Snap -> Open-Loop Grasp
            const scanRpy: [number, number, number] = [0, 0.16, 0.35];
            await this.executeCartesianMove([0.270, -0.10, 0.13], config, onProgress, fastForward, scanRpy);
            await this.runRecameraScan(0.30, fastForward, onProgress, {
              servoTracking: false,
              detectedXY: [cupX, cupY],
            });
            result.stagesCompleted.vision_localized = true;

            if (config.toolId !== 'wide_cup_gripper') {
              return await this.executeWrongCupTool(
                cupX,
                cupY,
                config.toolId,
                config,
                result,
                programId,
                startSimTime,
                startTimeMs,
                onProgress,
                fastForward
              );
            }

            const pickYaw = 0.35 + Math.max(0, cupY - (-0.10)) * 4.5;
            const cupRpy: [number, number, number] = [0, 0.16, pickYaw];

            await this.executeCartesianMove([cupX, cupY, 0.105], config, onProgress, fastForward, cupRpy);
            await this.executeGripperAction(1.0, 0.2, onProgress, fastForward);
            await this.executeCartesianMove([cupX, cupY, 0.052], config, onProgress, fastForward, cupRpy);
            await this.executeGripperAction(0.0, 0.4, onProgress, fastForward);

            const held = this.graspedByContacts();
            if (!held.has('cup')) {
              result.code = 'NOT_HOLDING';
              result.message = 'Gripper closed but contacts did not grasp cup.';
              return this.finalizeResult(result, startSimTime, startTimeMs, programId);
            }

            await this.executeCartesianMove([cupX, cupY, 0.105], config, onProgress, fastForward, cupRpy);
          } else {
            // #4 closed_loop: Continuous ONNX Visual Servo -> Mid-Descent Re-Lock
            if (config.toolId !== 'wide_cup_gripper') {
              await this.runRecameraScan(0.20, fastForward, onProgress, {
                servoTracking: true,
                detectedXY: [cupX, cupY],
              });
              this.io.servo_tracking = false;
              return await this.executeWrongCupTool(
                cupX,
                cupY,
                config.toolId,
                config,
                result,
                programId,
                startSimTime,
                startTimeMs,
                onProgress,
                fastForward
              );
            }

            this.io.servo_tracking = true;
            this.io.recamera_scan = true;
            this.io.detected_x = cupX;
            this.io.detected_y = cupY;
            if (onProgress) onProgress(this.getSnapshot());

            let pickYaw = 0.35 + Math.max(0, cupY - (-0.10)) * 4.5;
            let cupRpy: [number, number, number] = [0, 0.16, pickYaw];

            await this.executeCartesianMove([cupX, cupY, 0.105], config, onProgress, fastForward, cupRpy);
            await this.executeGripperAction(1.0, 0.2, onProgress, fastForward);
            await this.executeCartesianMove([cupX, cupY, 0.085], config, onProgress, fastForward, cupRpy);

            // Mid-descent visual servo re-lock / micro-correction onto shifted cup
            [cupX, cupY] = this.getObjectPosMj('cup', [cupX, cupY, 0.035]);
            this.io.detected_x = cupX;
            this.io.detected_y = cupY;
            this.io.servo_tracking = true;
            this.io.recamera_scan = true;
            if (onProgress) onProgress(this.getSnapshot());
            await this.simulateDwell(0.24, fastForward, onProgress);

            pickYaw = 0.35 + Math.max(0, cupY - (-0.10)) * 4.5;
            cupRpy = [0, 0.16, pickYaw];
            await this.executeCartesianMove([cupX, cupY, 0.085], config, onProgress, fastForward, cupRpy);
            await this.executeCartesianMove([cupX, cupY, 0.052], config, onProgress, fastForward, cupRpy);
            await this.executeGripperAction(0.0, 0.4, onProgress, fastForward);

            const held = this.graspedByContacts();
            this.io.recamera_scan = false;
            this.io.servo_tracking = false;
            if (!held.has('cup')) {
              result.code = 'NOT_HOLDING';
              result.message = 'Gripper closed but contacts did not grasp cup.';
              return this.finalizeResult(result, startSimTime, startTimeMs, programId);
            }
            result.stagesCompleted.vision_localized = true;
            await this.executeCartesianMove([cupX, cupY, 0.105], config, onProgress, fastForward, cupRpy);
          }

          await this.simulateDwell(0.25, fastForward);

          const cupZ = cupBid >= 0 ? this.data.xpos[cupBid * 3 + 2] : 0;
          const tcpZ = this.data.site_xpos[this.tcpSiteId * 3 + 2];
          const heldAfterLift = this.graspedByContacts();

          if (cupZ < tcpZ - 0.03 || !heldAfterLift.has('cup')) {
            result.code = 'NOT_HOLDING';
            result.message = `Cup slipped from gripper during lift (cupZ=${cupZ.toFixed(3)}, tcpZ=${tcpZ.toFixed(3)}).`;
            return this.finalizeResult(result, startSimTime, startTimeMs, programId);
          }

          delete this.io.detected_x;
          delete this.io.detected_y;

          const ok = await this.executeCoffeeTrayBrewServe(
            cupBid,
            config,
            result,
            onProgress,
            fastForward
          );
          if (!ok) {
            return this.finalizeResult(result, startSimTime, startTimeMs, programId);
          }

          result.stagesCompleted.task_completed = true;
          result.success = true;
          return this.finalizeResult(result, startSimTime, startTimeMs, programId);
        }
      }

      // -------------------------------------------------------------
      // LEVEL 2: Speed vs Keepout / Column Obstacle
      // -------------------------------------------------------------
      else if (programId.includes('speed')) {
        const useWideCup = config.toolId !== 'default';
        if (useWideCup) {
          await this.executeMoveJoints(
            COFFEE_HORIZ_READY_Q,
            Math.min(0.5, config.speedScale || 0.35),
            onProgress,
            fastForward
          );
        }
        const cupRpy: [number, number, number] = useWideCup ? [0, 0.16, 0.35] : [0, 0.96, 0];
        const trayRpy: [number, number, number] = useWideCup ? [0, 0.16, 0.85] : cupRpy;
        const pickX = useWideCup ? 0.270 : 0.256;
        const pickZ = useWideCup ? 0.052 : 0.044;
        const closeFrac = useWideCup ? 0.0 : 0.25;
        await this.executeCartesianMove([pickX, -0.10, 0.13], config, onProgress, fastForward, cupRpy);
        await this.executeGripperAction(1.0, 0.2, onProgress, fastForward);
        await this.executeCartesianMove([pickX, -0.10, pickZ], config, onProgress, fastForward, cupRpy);
        await this.executeGripperAction(closeFrac, 0.4, onProgress, fastForward);
        await this.executeCartesianMove([pickX, -0.10, 0.13], config, onProgress, fastForward, cupRpy);

        // Check if direct column transit clears keepout planning
        const planCol = this.armdCore?.planCartesianSync({
          q0_motor: this.positions.slice(0, this.idx.dof),
          goal: { xyz: [0.41, 0.10, 0.12], rpy: cupRpy },
          speed_scale: config.speedScale,
          speed_mps: Math.min(0.15, config.linearSpeedMps || 0.05),
          include_tool_tcp: true,
        });

        if (planCol && planCol.ok) {
          // Keepout was inactive: robot attempts to move through column zone
          // This causes real physical collision with espresso_column!
          await this.executeCartesianMove([0.41, 0.10, 0.12], config, onProgress, fastForward, cupRpy);
        } else {
          // Keepout guard intercepted column corridor; take safe detour
          await this.executeCartesianMove([0.26, 0.084, 0.105], config, onProgress, fastForward, trayRpy);
          await this.executeCartesianMove([0.320, 0.088, 0.105], config, onProgress, fastForward, trayRpy);
          await this.executeCartesianMove([0.320, 0.088, 0.065], config, onProgress, fastForward, trayRpy);
          await this.executeGripperAction(0.48, 0.25, onProgress, fastForward);
          await this.executeCartesianMove([0.320, 0.088, 0.105], config, onProgress, fastForward, trayRpy);
          await this.executeCartesianMove([0.250, 0.084, 0.105], config, onProgress, fastForward, trayRpy);
          await this.executeGripperAction(0.0, 0.2, onProgress, fastForward);
          await this.executeCartesianMove([0.25, 0.0, 0.12], config, onProgress, fastForward, cupRpy);
          const cupL2Obj = this.objects.find((o) => o.name === 'cup');
          if (cupL2Obj && this.data) {
            const tx = this.data.xpos[cupL2Obj.bid * 3];
            const ty = this.data.xpos[cupL2Obj.bid * 3 + 1];
            const tup = this.data.xmat[cupL2Obj.bid * 9 + 8];
            if (Math.hypot(tx - 0.33, ty - 0.10) > 0.028 || tup < 0.90) {
              result.code = 'NOT_HOLDING';
              result.message = 'Cup not centered or tipped on drip tray.';
              return this.finalizeResult(result, startSimTime, startTimeMs, programId);
            }
          }
          result.stagesCompleted.column_cleared = true;
          result.stagesCompleted.task_completed = true;
          result.success = true;
          return this.finalizeResult(result, startSimTime, startTimeMs, programId);
        }
      }

      // -------------------------------------------------------------
      // LEVEL 3: PCB Pick, Divider Wall Keepout & Transfer
      // -------------------------------------------------------------
      else if (
        programId.includes('level3') ||
        (programId.includes('pcb') &&
          !programId.includes('dwell') &&
          !programId.includes('template') &&
          !programId.includes('inspection'))
      ) {
        if (config.toolId && config.toolId !== 'suction') {
          return await this.executeWrongPcbTool(
            config,
            result,
            programId,
            startSimTime,
            startTimeMs,
            onProgress,
            fastForward
          );
        }

        const [px, py] = this.getObjectPosMj('pcb', [0.23, -0.14, 0.012]);
        const percFail = await this.validateScenePerception({
          vision,
          focusMj: [px, py, 0.025],
          targetGeom: 'pcb',
          arucoMessage:
            'No ArUco fiducial marker found on PCB (TASK_UNSUPPORTED). Switch to YOLO Target Alignment.',
          result,
          startSimTime,
          startTimeMs,
          programId,
          onProgress,
          fastForward,
        });
        if (percFail) return percFail;

        const viaZ = config.viaPointZ ?? 0.04;
        const topRpy: [number, number, number] = [0, 1.5, 0];

        // 1. Approach infeed
        await this.executeCartesianMove([0.23, -0.14, viaZ], config, onProgress, fastForward, topRpy);
        await this.executeCartesianMove([0.23, -0.14, 0.018], config, onProgress, fastForward, topRpy);

        // 2. Engage vacuum
        this.io.vacuum = true;
        this.stepIo();
        if (!this.attachedObject || !this.io.vacuum_engaged) {
          result.code = 'NOT_HOLDING';
          result.message = 'Vacuum failed to engage workpiece.';
          return this.finalizeResult(result, startSimTime, startTimeMs, programId);
        }
        result.stagesCompleted.pcb_picked = true;
        this.latched.pcb_picked = true;

        // 3. Lift and transfer across divider wall (dynamic corner-sag + AOI pillar bypass + shuttle guard)
        if (!config.keepoutActive) {
          await this.executeDividerCrossingWithLag(
            [0.23, -0.14],
            viaZ,
            config,
            topRpy,
            [0.27, 0.01],
            onProgress,
            fastForward
          );
          // Safety net if an extreme viaZ skimmed above 155mm AOI scanner head without contact
          this.lastCollidedObsGeom = 'aoi_column';
          this.guardStatus.collision = true;
          throw new Error('COLLISION');
        } else {
          await this.executeDividerCrossingWithLag(
            [0.23, -0.14],
            viaZ,
            config,
            topRpy,
            [0.192, -0.10],
            onProgress,
            fastForward
          );
          const guardHeld = await this.executeShuttleInterferenceOrHold(
            0.192,
            [-0.048, -0.038, -0.025],
            viaZ,
            topRpy,
            config,
            onProgress,
            fastForward
          );
          if (guardHeld) {
            result.stagesCompleted.collision_guard_resumed = true;
            this.latched.collision_guard_resumed = true;
          }

          await this.executeCartesianMove([0.192, -0.01, viaZ], config, onProgress, fastForward, topRpy);
          await this.executeCartesianMove([0.27, 0.01, viaZ], config, onProgress, fastForward, topRpy);
          await this.executeCartesianMove([0.27, 0.01, 0.030], config, onProgress, fastForward, topRpy);

          this.io.vacuum = false;
          this.stepIo();
          result.stagesCompleted.pcb_placed = true;
          this.latched.pcb_placed = true;
          await this.executeCartesianMove([0.27, 0.01, viaZ], config, onProgress, fastForward, topRpy);
        }

        // Post-release physical check
        const pcbObj = this.objects.find((o) => o.name === 'pcb');
        if (pcbObj && this.data) {
          const px = this.data.xpos[pcbObj.bid * 3];
          const py = this.data.xpos[pcbObj.bid * 3 + 1];
          if (Math.hypot(px - 0.27, py - 0.01) > 0.065) {
            result.code = 'NOT_HOLDING';
            result.message = 'PCB final placement out of target bounds.';
            return this.finalizeResult(result, startSimTime, startTimeMs, programId);
          }
        }

        result.success = true;
        return this.finalizeResult(result, startSimTime, startTimeMs, programId);
      }

      // -------------------------------------------------------------
      // LEVEL 4 & TEMPLATE PCB: Fixture Dwell & NG Sorting
      // -------------------------------------------------------------
      else if (
        programId.includes('inspection') ||
        programId.includes('level4') ||
        programId.includes('template_pcb')
      ) {
        if (isSandbox) this.io.workflow_phase = 1;
        if (config.toolId && config.toolId !== 'suction') {
          return await this.executeWrongPcbTool(
            config,
            result,
            programId,
            startSimTime,
            startTimeMs,
            onProgress,
            fastForward
          );
        }

        const [pcbX, pcbY] = this.getObjectPosMj('pcb', [0.23, -0.14, 0.012]);
        const percFail = await this.validateScenePerception({
          vision,
          focusMj: [pcbX, pcbY, 0.025],
          targetGeom: 'pcb',
          arucoMessage:
            'No ArUco fiducial marker found on PCB (TASK_UNSUPPORTED). Switch to YOLO Target Alignment.',
          result,
          startSimTime,
          startTimeMs,
          programId,
          onProgress,
          fastForward,
        });
        if (percFail) return percFail;

        const baseViaZ = config.viaPointZ ?? 0.11;
        const viaZ = isSandbox && routeMode === 'arch_safe' ? Math.max(baseViaZ, 0.16) : baseViaZ;
        const topRpy: [number, number, number] = [0, 1.5, 0];

        if (isSandbox && vision.onnxServo) {
          this.io.servo_tracking = true;
          this.io.recamera_scan = true;
          this.io.detected_x = pcbX;
          this.io.detected_y = pcbY;
        }

        // Pick PCB
        await this.executeCartesianMove([0.23, -0.14, viaZ], config, onProgress, fastForward, topRpy);
        await this.executeCartesianMove([0.23, -0.14, 0.018], config, onProgress, fastForward, topRpy);
        this.io.vacuum = true;
        this.stepIo();
        this.io.recamera_scan = false;
        this.io.servo_tracking = false;
        delete this.io.detected_x;
        delete this.io.detected_y;
        if (!this.attachedObject) {
          result.code = 'NOT_HOLDING';
          result.message = 'Vacuum failed to engage PCB.';
          return this.finalizeResult(result, startSimTime, startTimeMs, programId);
        }
        result.stagesCompleted.pcb_picked = true;

        // Lift PCB and cross divider
        if (isSandbox && stationMode === 'skip_station') {
          this.io.workflow_phase = 3;
          result.stagesCompleted.station_skipped = true;
          const dropX = routeMode === 'isolate_all' ? 0.16 : 0.26;
          await this.executeDividerCrossingWithLag(
            [0.23, -0.14],
            viaZ,
            config,
            topRpy,
            [dropX, 0.14],
            onProgress,
            fastForward
          );
          await this.executeCartesianMove([dropX, 0.14, 0.03], config, onProgress, fastForward, topRpy);
          this.io.vacuum = false;
          if (routeMode === 'isolate_all') {
            this.io.routed_ng_quarantine = 1;
          }
          this.stepIo();
          await this.executeCartesianMove([dropX, 0.14, viaZ], config, onProgress, fastForward, topRpy);

          const pcbObj = this.objects.find((o) => o.name === 'pcb');
          if (pcbObj && this.data) {
            const px = this.data.xpos[pcbObj.bid * 3];
            const py = this.data.xpos[pcbObj.bid * 3 + 1];
            if (Math.hypot(px - dropX, py - 0.14) > 0.065) {
              result.code = 'NOT_HOLDING';
              result.message = routeMode === 'isolate_all' ? 'PCB not at expected NG bin.' : 'PCB not at expected PASS bin.';
              return this.finalizeResult(result, startSimTime, startTimeMs, programId);
            }
          }

          if (routeMode === 'isolate_all') {
            result.stagesCompleted.ng_bin = true;
            result.stagesCompleted.quarantined = true;
          } else {
            result.stagesCompleted.pass_bin = true;
          }
          result.success = true;
          return this.finalizeResult(result, startSimTime, startTimeMs, programId);
        }

        if (isSandbox) this.io.workflow_phase = 2;

        // Move to test fixture
        await this.executeDividerCrossingWithLag(
          [0.23, -0.14],
          viaZ,
          config,
          topRpy,
          [0.27, 0.01],
          onProgress,
          fastForward
        );
        await this.executeCartesianMove([0.27, 0.01, 0.030], config, onProgress, fastForward, topRpy);

        // Place on fixture
        this.io.vacuum = false;
        this.stepIo();

        // Continuous fixture dwell contact integration
        const dwellS =
          isSandbox && stationMode === 'quick_touch'
            ? (config.dwellS ?? 0.4)
            : (config.dwellS ?? 0.1);
        const dwellSteps = Math.round(dwellS / 0.016);
        let contactTimeS = 0;
        const pcbGids = this.objGeomIds.get('pcb') || new Set<number>();
        const fixtureBid = this.findId(this.mujoco.mjtObj.mjOBJ_BODY.value, 'test_fixture');

        const yieldInterval = fastForward ? 1024 : 8;
        for (let s = 0; s < dwellSteps; s++) {
          if (s % yieldInterval === 0) {
            await new Promise((r) => setTimeout(r, 0));
          }
          if (this.activeRunAborted) throw new Error('PLAN_STALE');
          this.stepSimulation(this.positions, 0.016);
          // Check contacts between pcb and fixture
          let inContact = false;
          const d = this.data;
          if (d) {
            for (let cIdx = 0; cIdx < d.ncon; cIdx++) {
              const c = d.contact.get(cIdx);
              const g1 = c.geom1;
              const g2 = c.geom2;
              if (typeof c.delete === 'function') c.delete();
              const b1 = this.model.geom_bodyid[g1];
              const b2 = this.model.geom_bodyid[g2];
              if (
                (pcbGids.has(g1) && b2 === fixtureBid) ||
                (pcbGids.has(g2) && b1 === fixtureBid)
              ) {
                inContact = true;
                break;
              }
            }
          }
          if (inContact) {
            contactTimeS += 0.016;
          }
        }

        const pass = contactTimeS >= 1.2;
        this.io.fixture_test_pass = pass;
        this.io.board_ng = !pass;
        this.io.fixture_led = pass;
        this.stepIo();
        result.stagesCompleted.fixture_tested = true;

        // Regrasp PCB
        this.io.vacuum = true;
        this.stepIo();
        await this.executeCartesianMove([0.27, 0.01, viaZ], config, onProgress, fastForward, topRpy);

        if (isSandbox) this.io.workflow_phase = 3;

        if (isSandbox && routeMode === 'isolate_all') {
          await this.executeCartesianMove([0.16, 0.14, viaZ], config, onProgress, fastForward, topRpy);
          await this.executeCartesianMove([0.16, 0.14, 0.03], config, onProgress, fastForward, topRpy);
          this.io.vacuum = false;
          this.io.routed_ng_quarantine = 1;
          this.stepIo();
          await this.executeCartesianMove([0.16, 0.14, viaZ], config, onProgress, fastForward, topRpy);
          result.stagesCompleted.ng_bin = true;
          result.stagesCompleted.quarantined = true;

          const pcbObj = this.objects.find((o) => o.name === 'pcb');
          if (pcbObj && this.data) {
            const px = this.data.xpos[pcbObj.bid * 3];
            const py = this.data.xpos[pcbObj.bid * 3 + 1];
            if (Math.hypot(px - 0.16, py - 0.14) > 0.065) {
              result.code = 'NOT_HOLDING';
              result.message = 'PCB not at expected NG bin.';
              return this.finalizeResult(result, startSimTime, startTimeMs, programId);
            }
          }

          if (this.io.board_ng) {
            result.failureVisual = makeProcessUnmet({
              kind: 'ict_dwell_short',
              focusMj: [0.27, 0.01, 0.032],
              targetGeom: 'fixture_base',
              dwellS,
              minDwellS: 1.2,
            });
            result.success = false;
            result.code = 'INVALID_COMMAND';
            result.message = 'ICT fixture electrical test did not pass (fixture_test_pass !== true).';
            return this.finalizeResult(result, startSimTime, startTimeMs, programId);
          }

          result.success = true;
          return this.finalizeResult(result, startSimTime, startTimeMs, programId);
        }

        if (this.io.board_ng) {
          if (config.ngSorting) {
            // Sort to NG bin [0.16, 0.14, 0.03]
            await this.executeCartesianMove([0.16, 0.14, viaZ], config, onProgress, fastForward, topRpy);
            await this.executeCartesianMove([0.16, 0.14, 0.03], config, onProgress, fastForward, topRpy);
            this.io.vacuum = false;
            this.stepIo();
            await this.executeCartesianMove([0.16, 0.14, viaZ], config, onProgress, fastForward, topRpy);
            result.stagesCompleted.ng_bin = true;

            // Physical check
            const pcbObj = this.objects.find((o) => o.name === 'pcb');
            if (pcbObj && this.data) {
              const px = this.data.xpos[pcbObj.bid * 3];
              const py = this.data.xpos[pcbObj.bid * 3 + 1];
              if (Math.hypot(px - 0.16, py - 0.14) > 0.065) {
                result.code = 'NOT_HOLDING';
                result.message = 'PCB not at expected NG bin.';
                return this.finalizeResult(result, startSimTime, startTimeMs, programId);
              }
            }

            result.failureVisual = makeProcessUnmet({
              kind: 'ict_dwell_short',
              focusMj: [0.27, 0.01, 0.032],
              targetGeom: 'fixture_base',
              dwellS,
              minDwellS: 1.2,
            });
            result.success = false;
            result.code = 'INVALID_COMMAND';
            result.message = 'ICT fixture electrical test did not pass (fixture_test_pass !== true).';
            return this.finalizeResult(result, startSimTime, startTimeMs, programId);
          } else {
            await this.executeCartesianMove([0.26, 0.14, viaZ], config, onProgress, fastForward, topRpy);
            await this.executeCartesianMove([0.26, 0.14, 0.03], config, onProgress, fastForward, topRpy);
            this.io.vacuum = false;
            this.io.ng_mixed_in_pass = 1;
            this.stepIo();
            await this.executeCartesianMove([0.26, 0.14, viaZ], config, onProgress, fastForward, topRpy);
            result.code = 'INVALID_COMMAND';
            result.message = 'Defective board placed in pass bin (NG sorting disabled).';
            result.failureVisual = makeBinContamination({
              focusMj: [0.26, 0.14, 0.03],
              binGeom: 'outfeed_mat',
              targetGeom: 'pcb',
            });
            return this.finalizeResult(result, startSimTime, startTimeMs, programId);
          }
        } else {
          // Sort to PASS bin [0.26, 0.14, 0.03]
          await this.executeCartesianMove([0.26, 0.14, viaZ], config, onProgress, fastForward, topRpy);
          await this.executeCartesianMove([0.26, 0.14, 0.03], config, onProgress, fastForward, topRpy);
          this.io.vacuum = false;
          this.stepIo();
          await this.executeCartesianMove([0.26, 0.14, viaZ], config, onProgress, fastForward, topRpy);
          result.stagesCompleted.pass_bin = true;

          // Physical check
          const pcbObj = this.objects.find((o) => o.name === 'pcb');
          if (pcbObj && this.data) {
            const px = this.data.xpos[pcbObj.bid * 3];
            const py = this.data.xpos[pcbObj.bid * 3 + 1];
            if (Math.hypot(px - 0.26, py - 0.14) > 0.065) {
              result.code = 'NOT_HOLDING';
              result.message = 'PCB not at expected PASS bin.';
              return this.finalizeResult(result, startSimTime, startTimeMs, programId);
            }
          }

          result.success = true;
          return this.finalizeResult(result, startSimTime, startTimeMs, programId);
        }
      }

      // -------------------------------------------------------------
      // LEVEL 5: Multimodal ONNX Policy Closed-Loop Servoing
      // -------------------------------------------------------------
      else if (programId.includes('policy') || programId.includes('level5')) {
        if (config.toolId && config.toolId !== 'suction') {
          return await this.executeWrongPcbTool(
            config,
            result,
            programId,
            startSimTime,
            startTimeMs,
            onProgress,
            fastForward
          );
        }

        const topRpy: [number, number, number] = [0, 1.5, -Math.PI / 2];
        const viaZ = config.viaPointZ ?? 0.11;
        const [initX, initY] = this.getObjectPosMj('pcb', [0.23, -0.14, 0.012]);

        const percFail = await this.validateScenePerception({
          vision,
          focusMj: [initX, initY, 0.025],
          targetGeom: 'pcb',
          arucoMessage:
            'No ArUco fiducial marker found on PCB (TASK_UNSUPPORTED). Switch to Closed-Loop ONNX Policy.',
          result,
          startSimTime,
          startTimeMs,
          programId,
          onProgress,
          fastForward,
        });
        if (percFail) return percFail;

        // Deterministic shared dynamic drift target inside infeed tray bounds:
        // rotate offset around nominal [0.23, -0.14] by +0.92 rad with radius clamped to [0.019, 0.022] m.
        const nomX = 0.23;
        const nomY = -0.14;
        const dx0 = initX - nomX;
        const dy0 = initY - nomY;
        const r0 = Math.hypot(dx0, dy0);
        const theta0 = r0 > 1e-6 ? Math.atan2(dy0, dx0) : 0;
        const theta1 = theta0 + 0.92;
        const r1 = clamp(r0, 0.019, 0.022);
        const driftedX = clamp(nomX + Math.cos(theta1) * r1, nomX - 0.023, nomX + 0.023);
        const driftedY = clamp(nomY + Math.sin(theta1) * r1, nomY - 0.026, nomY + 0.026);
        const driftOnStep = (p: number) => {
          this.setPcbPoseXY(initX + (driftedX - initX) * p, initY + (driftedY - initY) * p);
        };

        const pcbObj = this.objects.find((o) => o.name.includes('pcb') || o.name.includes('board'));
        const pcbMass = pcbObj && pcbObj.bid >= 0 && this.model ? this.model.body_mass[pcbObj.bid] : 0.05;

        const usePolicy = Boolean(config.policyEnabled || vision.onnxServo);

        if (!usePolicy) {
          if (vision.detector === 'none') {
            // Mode 1: Blind open-loop move to nominal [0.23, -0.14] without scanning
            this.io.blind_miss = 1;
            this.io.nominal_x = nomX;
            this.io.nominal_y = nomY;
            await this.executeCartesianMove(
              [nomX, nomY, viaZ],
              config,
              onProgress,
              fastForward,
              topRpy,
              undefined,
              driftOnStep
            );
            const [finalX, finalY] = this.getObjectPosMj('pcb', [driftedX, driftedY, 0.012]);
            this.io.actual_x = finalX;
            this.io.actual_y = finalY;
            await this.executeCartesianMove([nomX, nomY, 0.018], config, onProgress, fastForward, topRpy);
            this.io.vacuum = true;
            this.io.suction_leak = 1;
            this.stepIo();
            if (onProgress) onProgress(this.getSnapshot());
            await this.simulateDwell(0.35, fastForward, onProgress);
            if (!this.attachedObject) {
              this.io.vacuum = false;
              this.stepIo();
              await this.executeCartesianMove([nomX, nomY, viaZ], config, onProgress, fastForward, topRpy);
              const offsetMm = Math.round(Math.hypot(finalX - nomX, finalY - nomY) * 1000);
              result.code = 'NOT_HOLDING';
              result.message = 'Blind open-loop move missed jittered PCB without vision.';
              result.failureVisual = makePoseOffsetMiss({
                kind: 'policy_drift_miss',
                nominalMj: [nomX, nomY, 0.012],
                actualMj: [finalX, finalY, 0.012],
                targetGeom: 'pcb',
                withVacuumLeak: true,
                badgeZh: '开环盲吸偏离漏气',
                badgeEn: 'Open-Loop Blind Miss',
                detailZh: `未启用视觉定位，吸嘴按固定名义点下降，偏离来料 ${offsetMm} mm 导致抽空`,
                detailEn: `No vision enabled; blind nominal move missed PCB by ${offsetMm} mm`,
              });
              return this.finalizeResult(result, startSimTime, startTimeMs, programId);
            }
          } else {
            // Mode 2: Single-shot vision alignment (e.g. yolo_detect) locks onto initial [initX, initY]
            await this.runRecameraScan(0.30, fastForward, onProgress, {
              servoTracking: false,
              detectedXY: [initX, initY],
            });
            if (onProgress) onProgress(this.getSnapshot());
            if (!fastForward) await new Promise((r) => setTimeout(r, 20));
            await this.requestCameraFrameFromMain();
            this.lastPolicyDebug = {
              predictedXY: [initX, initY],
              actualXY: [initX, initY],
              mass: pcbMass,
              step: 1,
            };
            if (onProgress) onProgress(this.getSnapshot());

            this.io.blind_miss = 1;
            this.io.nominal_x = initX;
            this.io.nominal_y = initY;
            await this.executeCartesianMove(
              [initX, initY, viaZ],
              config,
              onProgress,
              fastForward,
              topRpy,
              undefined,
              driftOnStep
            );
            const [finalX, finalY] = this.getObjectPosMj('pcb', [driftedX, driftedY, 0.012]);
            this.io.actual_x = finalX;
            this.io.actual_y = finalY;
            this.lastPolicyDebug = {
              predictedXY: [initX, initY],
              actualXY: [finalX, finalY],
              mass: pcbMass,
              step: 1,
            };
            if (onProgress) onProgress(this.getSnapshot());

            await this.executeCartesianMove([initX, initY, 0.018], config, onProgress, fastForward, topRpy);
            this.io.vacuum = true;
            this.io.suction_leak = 1;
            this.stepIo();
            if (onProgress) onProgress(this.getSnapshot());
            await this.simulateDwell(0.35, fastForward, onProgress);
            if (!this.attachedObject) {
              this.io.vacuum = false;
              this.stepIo();
              await this.executeCartesianMove([initX, initY, viaZ], config, onProgress, fastForward, topRpy);
              delete this.io.detected_x;
              delete this.io.detected_y;
              const offsetMm = Math.round(Math.hypot(finalX - initX, finalY - initY) * 1000);
              result.code = 'NOT_HOLDING';
              result.message =
                'Single-shot static YOLO detection aligned to initial pose, but PCB drifted during open-loop approach.';
              result.failureVisual = makePoseOffsetMiss({
                kind: 'policy_drift_miss',
                nominalMj: [initX, initY, 0.012],
                actualMj: [finalX, finalY, 0.012],
                targetGeom: 'pcb',
                withVacuumLeak: true,
                badgeZh: '单次定位滞后漏气',
                badgeEn: 'Single-Shot Drift Lag',
                detailZh: `单帧拍照已对准初始位置，但下降期间来料动态滑移 ${offsetMm} mm，开环运动未实时跟踪导致吸嘴抽空`,
                detailEn: `Single-shot aligned to initial pose, but PCB slid ${offsetMm} mm during approach without closed-loop tracking`,
                fixZh:
                  '在 02 reCamera 视觉插槽切换为「实时闭环追踪」（或开启 ONNX 策略闭环），在接近与下降期间持续修正漂移目标。',
                fixEn:
                  'Switch Slot 02 reCamera Vision to Closed-Loop Tracking (or enable ONNX Policy) to continuously track drift during approach.',
              });
              return this.finalizeResult(result, startSimTime, startTimeMs, programId);
            }
          }
        } else {
          // Mode 3: Closed-loop visual policy servoing via real camera / model.onnx
          this.io.recamera_scan = true;
          this.io.servo_tracking = true;
          if (onProgress) onProgress(this.getSnapshot());
          if (!fastForward) await new Promise((r) => setTimeout(r, 20));

          // Step 1: initial lock at home (unobstructed policy_cam)
          const pred1 = await this.runPolicyOnCameraFrame(1);
          if (!pred1) {
            this.io.recamera_scan = false;
            this.io.servo_tracking = false;
            result.code = 'NOT_HOLDING';
            result.message = 'Visual policy inference failed to predict target.';
            return this.finalizeResult(result, startSimTime, startTimeMs, programId);
          }

          const [pred1X, pred1Y] = pred1;
          this.io.detected_x = pred1X;
          this.io.detected_y = pred1Y;
          if (onProgress) onProgress(this.getSnapshot());

          // Step 2: move to an unobstructed staging point clear of policy_cam & divider_wall while PCB drifts
          const stageX = Math.min(0.16, pred1X - 0.06);
          const stageY = Math.min(-0.08, Math.max(-0.12, pred1Y + 0.06));
          await this.executeCartesianMove(
            [stageX, stageY, viaZ],
            config,
            onProgress,
            fastForward,
            topRpy,
            undefined,
            driftOnStep
          );

          // Step 3: closed-loop mid-flight re-lock on drifted PCB
          if (onProgress) onProgress(this.getSnapshot());
          if (!fastForward) await new Promise((r) => setTimeout(r, 20));
          const pred2 = await this.runPolicyOnCameraFrame(2);
          if (!pred2) {
            this.io.recamera_scan = false;
            this.io.servo_tracking = false;
            result.code = 'NOT_HOLDING';
            result.message = 'Visual policy inference failed to predict target.';
            return this.finalizeResult(result, startSimTime, startTimeMs, programId);
          }

          const [pred2X, pred2Y] = pred2;
          this.io.detected_x = pred2X;
          this.io.detected_y = pred2Y;
          if (onProgress) onProgress(this.getSnapshot());

          // Step 4: move to re-locked target, pick, cross divider, place
          await this.executeCartesianMove([pred2X, pred2Y, viaZ], config, onProgress, fastForward, topRpy);
          await this.executeCartesianMove([pred2X, pred2Y, 0.018], config, onProgress, fastForward, topRpy);

          this.io.vacuum = true;
          this.stepIo();
          this.io.recamera_scan = false;
          this.io.servo_tracking = false;
          if (!this.attachedObject) {
            result.code = 'NOT_HOLDING';
            result.message = 'Vacuum failed to engage workpiece during policy servoing.';
            return this.finalizeResult(result, startSimTime, startTimeMs, programId);
          }

          result.stagesCompleted.pcb_picked = true;
          delete this.io.detected_x;
          delete this.io.detected_y;
          await this.executeDividerCrossingWithLag(
            [pred2X, pred2Y],
            viaZ,
            config,
            topRpy,
            [0.23, 0.15],
            onProgress,
            fastForward
          );
          await this.executeCartesianMove([0.23, 0.15, 0.040], config, onProgress, fastForward, topRpy);
          this.io.vacuum = false;
          this.stepIo();
          await this.executeCartesianMove([0.23, 0.15, viaZ], config, onProgress, fastForward, topRpy);

          // Physical check
          if (pcbObj && this.data) {
            const px = this.data.xpos[pcbObj.bid * 3];
            const py = this.data.xpos[pcbObj.bid * 3 + 1];
            if (Math.hypot(px - 0.23, py - 0.15) > 0.065) {
              result.code = 'NOT_HOLDING';
              result.message = 'PCB final placement out of bounds.';
              return this.finalizeResult(result, startSimTime, startTimeMs, programId);
            }
          }

          result.stagesCompleted.task_completed = true;
          result.success = true;
          return this.finalizeResult(result, startSimTime, startTimeMs, programId);
        }
      }

      // -------------------------------------------------------------
      // TEMPLATE SO-ARM101 PICK: Desktop Educational Arm Pick & Place
      // -------------------------------------------------------------
      else if (programId.includes('so101')) {
        if (isSandbox) this.io.workflow_phase = 1;
        const [initCubeX, initCubeY] = this.getObjectPosMj('cube', [0.22, -0.068, 0.02]);
        const percFail = await this.validateScenePerception({
          vision,
          focusMj: [initCubeX, initCubeY, 0.02],
          targetGeom: 'cube',
          arucoMessage:
            'No ArUco fiducial marker found on cube (TASK_UNSUPPORTED). Switch to YOLO Target Alignment or Blind Pose.',
          result,
          startSimTime,
          startTimeMs,
          programId,
          onProgress,
          fastForward,
        });
        if (percFail) return percFail;

        const cubeObj = this.objects.find((o) => o.name === 'cube');
        const isArchSafe = isSandbox && routeMode === 'arch_safe';
        const archViaZ = 0.085;
        const hoverZ = 0.08;

        if (isSandbox && vision.onnxServo) {
          this.io.servo_tracking = true;
          this.io.recamera_scan = true;
          this.io.detected_x = initCubeX;
          this.io.detected_y = initCubeY;
        }

        // 1. Open gripper
        await this.executeGripperAction(0.75, 0.2, onProgress, fastForward);

        // 2. Cartesian move above pick straddling cube
        await this.executeCartesianMove([0.22, -0.068, hoverZ], config, onProgress, fastForward);

        // 3. Descend to grasp height
        await this.executeCartesianMove([0.22, -0.068, 0.015], config, onProgress, fastForward);

        // 4. Close gripper firmly & dwell
        await this.executeGripperAction(0.0, 0.5, onProgress, fastForward);
        this.io.recamera_scan = false;
        this.io.servo_tracking = false;
        delete this.io.detected_x;
        delete this.io.detected_y;
        await this.simulateDwell(0.15, fastForward);

        // 5. Assert contacts without fake attachment
        if (!this.graspedByContacts().has('cube') || this.attachedObject !== null) {
          result.code = 'NOT_HOLDING';
          result.message = 'Contacts did not grasp cube.';
          result.failureVisual = makeToolMismatch({
            kind: 'grasp_slip',
            focusMj: this.getObjectPosMj('cube', [0.22, -0.068, 0.02]),
            targetGeom: 'cube',
          });
          return this.finalizeResult(result, startSimTime, startTimeMs, programId);
        }

        // 6. Cartesian lift (plus joint-space high arch clearance when routeMode === 'arch_safe')
        await this.executeCartesianMove([0.22, -0.068, archViaZ], config, onProgress, fastForward);
        if (isArchSafe) {
          const archQ = this.positions.slice(0, this.idx.dof);
          archQ[1] = Math.max(-1.7, archQ[1] - 0.18);
          archQ[2] = Math.min(1.65, archQ[2] + 0.12);
          archQ[this.idx.dof - 1] = -0.17;
          await this.executeMoveJoints(archQ, config.speedScale, onProgress, fastForward);
        }
        await this.simulateDwell(0.05, fastForward);

        const cubeZ = cubeObj && this.data ? this.data.xpos[cubeObj.bid * 3 + 2] : 0;
        if (!this.graspedByContacts().has('cube') || cubeZ <= 0.045 || this.attachedObject !== null) {
          result.code = 'NOT_HOLDING';
          result.message = `Cube slipped during lift (cubeZ=${cubeZ.toFixed(3)}).`;
          result.failureVisual = makeToolMismatch({
            kind: 'grasp_slip',
            focusMj: this.getObjectPosMj('cube', [0.22, -0.068, 0.02]),
            targetGeom: 'cube',
          });
          return this.finalizeResult(result, startSimTime, startTimeMs, programId);
        }
        result.stagesCompleted.cube_picked = true;

        // Stage 2: staging / pan
        if (isSandbox) {
          if (stationMode === 'skip_station') {
            result.stagesCompleted.station_skipped = true;
          } else {
            this.io.workflow_phase = 2;
            if (stationMode === 'quick_touch') {
              await this.simulateDwell(Math.min(0.4, config.dwellS ?? 0.4), fastForward, onProgress);
            }
          }
          this.io.workflow_phase = 3;
        }

        if (isSandbox && routeMode === 'isolate_all') {
          const panQuarQ = this.positions.slice(0, this.idx.dof);
          panQuarQ[0] = -0.68;
          panQuarQ[this.idx.dof - 1] = -0.17;
          await this.executeMoveJoints(panQuarQ, config.speedScale, onProgress, fastForward);
          try {
            await this.executeCartesianMove([0.16, 0.14, 0.045], config, onProgress, fastForward);
          } catch (_) {
            const lowerQ = this.positions.slice(0, this.idx.dof);
            lowerQ[1] += 0.05;
            lowerQ[this.idx.dof - 1] = -0.17;
            await this.executeMoveJoints(lowerQ, config.speedScale, onProgress, fastForward);
          }
          await this.executeGripperAction(0.75, 0.35, onProgress, fastForward);
          this.io.routed_ng_quarantine = 1;
          this.stepIo();
          await this.simulateDwell(0.25, fastForward);
          try {
            await this.executeCartesianMove([0.16, 0.14, 0.09], config, onProgress, fastForward);
          } catch (_) {
            const liftQ = this.positions.slice(0, this.idx.dof);
            liftQ[1] -= 0.05;
            await this.executeMoveJoints(liftQ, config.speedScale, onProgress, fastForward);
          }
          await this.simulateDwell(0.2, fastForward);

          if (cubeObj && this.data) {
            const cx = this.data.xpos[cubeObj.bid * 3];
            const cy = this.data.xpos[cubeObj.bid * 3 + 1];
            const dist = Math.hypot(cx - 0.16, cy - 0.14);
            if (dist > 0.065) {
              result.code = 'NOT_HOLDING';
              result.message = `Cube final placement out of quarantine zone (dist=${dist.toFixed(3)}).`;
              result.failureVisual = makeToolMismatch({
                kind: 'grasp_slip',
                focusMj: this.getObjectPosMj('cube', [0.16, 0.14, 0.02]),
                targetGeom: 'cube',
              });
              return this.finalizeResult(result, startSimTime, startTimeMs, programId);
            }
          }

          result.stagesCompleted.quarantined = true;
          result.stagesCompleted.cube_placed = true;
          result.stagesCompleted.cube_sorted = true;
          result.success = true;
          return this.finalizeResult(result, startSimTime, startTimeMs, programId);
        }

        // 7. Rotate shoulder_pan over target_bin while holding jaw torque
        const panQ = this.positions.slice(0, this.idx.dof);
        panQ[0] = -0.415;
        panQ[this.idx.dof - 1] = -0.17;
        await this.executeMoveJoints(panQ, config.speedScale, onProgress, fastForward);

        // 8. Lower slightly over bin, open gripper, retract, check placement
        try {
          await this.executeCartesianMove([0.22, 0.08, 0.045], config, onProgress, fastForward);
        } catch (_) {
          const lowerQ = this.positions.slice(0, this.idx.dof);
          lowerQ[1] += 0.05;
          lowerQ[this.idx.dof - 1] = -0.17;
          await this.executeMoveJoints(lowerQ, config.speedScale, onProgress, fastForward);
        }

        await this.executeGripperAction(0.75, 0.35, onProgress, fastForward);
        await this.simulateDwell(0.25, fastForward);

        try {
          await this.executeCartesianMove([0.22, 0.08, Math.max(0.09, archViaZ)], config, onProgress, fastForward);
        } catch (_) {
          const liftQ = this.positions.slice(0, this.idx.dof);
          liftQ[1] -= 0.05;
          await this.executeMoveJoints(liftQ, config.speedScale, onProgress, fastForward);
        }

        await this.simulateDwell(0.2, fastForward);

        if (cubeObj && this.data) {
          const cx = this.data.xpos[cubeObj.bid * 3];
          const cy = this.data.xpos[cubeObj.bid * 3 + 1];
          const dist = Math.hypot(cx - 0.22, cy - 0.08);
          if (dist > 0.045) {
            result.code = 'NOT_HOLDING';
            result.message = `Cube final placement out of bin (dist=${dist.toFixed(3)}).`;
            result.failureVisual = makeToolMismatch({
              kind: 'grasp_slip',
              focusMj: this.getObjectPosMj('cube', [0.22, -0.068, 0.02]),
              targetGeom: 'cube',
            });
            return this.finalizeResult(result, startSimTime, startTimeMs, programId);
          }
        }

        result.stagesCompleted.cube_placed = true;
        result.stagesCompleted.cube_sorted = true;
        result.success = true;
        return this.finalizeResult(result, startSimTime, startTimeMs, programId);
      }

      // -------------------------------------------------------------
      // TEMPLATE SCREWDRIVER: Electric Torque Spindle Fastening
      // -------------------------------------------------------------
      else if (programId.includes('screwdriver')) {
        if (isSandbox) this.io.workflow_phase = 1;
        const percFail = await this.validateScenePerception({
          vision,
          focusMj: [0.25, 0.0, 0.028],
          targetGeom: 'carrier_base',
          arucoMessage:
            'No ArUco fiducial marker found on carrier fixture (TASK_UNSUPPORTED). Switch to YOLO Target Alignment or Blind Pose.',
          result,
          startSimTime,
          startTimeMs,
          programId,
          onProgress,
          fastForward,
        });
        if (percFail) return percFail;

        const screwRpy: [number, number, number] = [0, 1.5, 0];

        if (config.toolId && config.toolId !== 'screwdriver') {
          await this.executeToolMismatchProbe(
            [0.23, -0.025, 0.09],
            [0.23, -0.025, 0.028],
            [0.23, -0.025, 0.024],
            screwRpy,
            config,
            onProgress,
            fastForward
          );
          result.code = 'NOT_HOLDING';
          result.message = `Tool '${config.toolId}' cannot drive M3 fasteners. Electric torque screwdriver required.`;
          result.failureVisual = makeToolMismatch({
            kind: 'screw_wrong_tool',
            focusMj: [0.23, -0.025, 0.024],
            targetGeom: 'screw1_head',
          });
          return this.finalizeResult(result, startSimTime, startTimeMs, programId);
        }

        const screwHoverZ = isSandbox && routeMode === 'arch_safe' ? Math.max(config.viaPointZ ?? 0.11, 0.16) : 0.09;
        const screwDwellS = isSandbox && stationMode === 'quick_touch' ? Math.min(0.5, config.dwellS ?? 0.4) : 0.5;

        if (isSandbox && vision.onnxServo) {
          this.io.servo_tracking = true;
          this.io.recamera_scan = true;
          this.io.detected_x = 0.23;
          this.io.detected_y = -0.025;
        }

        // Fasten screw 1
        await this.executeCartesianMove([0.23, -0.025, screwHoverZ], config, onProgress, fastForward, screwRpy);
        await this.executeCartesianMove([0.23, -0.025, 0.022], config, onProgress, fastForward, screwRpy);
        this.io.recamera_scan = false;
        this.io.servo_tracking = false;
        delete this.io.detected_x;
        delete this.io.detected_y;
        this.io.spindle_run = true;
        this.io.spindle_rpm = 300;
        this.stepIo();
        await this.simulateDwell(screwDwellS, fastForward);
        await this.executeCartesianMove([0.23, -0.025, screwHoverZ], config, onProgress, fastForward, screwRpy);

        if (isSandbox && stationMode === 'skip_station') {
          this.io.spindle_rpm = 0;
          this.io.spindle_run = false;
          this.io.torque_reached = true;
          this.stepIo();
          result.stagesCompleted.station_skipped = true;
        } else {
          if (isSandbox) this.io.workflow_phase = 2;
          // Fasten screw 2
          await this.executeCartesianMove([0.27, 0.025, screwHoverZ], config, onProgress, fastForward, screwRpy);
          await this.executeCartesianMove([0.27, 0.025, 0.022], config, onProgress, fastForward, screwRpy);
          await this.simulateDwell(screwDwellS, fastForward);
          this.io.spindle_rpm = 0;
          this.io.spindle_run = false;
          this.io.torque_reached = true;
          this.stepIo();
          await this.executeCartesianMove([0.27, 0.025, screwHoverZ], config, onProgress, fastForward, screwRpy);
        }

        if (isSandbox) this.io.workflow_phase = 3;

        if (!this.io.torque_reached) {
          result.code = 'INVALID_COMMAND';
          result.message = 'Target torque was not reached.';
          return this.finalizeResult(result, startSimTime, startTimeMs, programId);
        }

        if (isSandbox && routeMode === 'isolate_all') {
          await this.executeCartesianMove([0.16, 0.14, screwHoverZ], config, onProgress, fastForward, screwRpy);
          await this.executeCartesianMove([0.16, 0.14, 0.03], config, onProgress, fastForward, screwRpy);
          this.io.routed_ng_quarantine = 1;
          this.stepIo();
          await this.executeCartesianMove([0.16, 0.14, screwHoverZ], config, onProgress, fastForward, screwRpy);
          result.stagesCompleted.quarantined = true;
        }

        result.stagesCompleted.fastened = true;
        result.success = true;
        return this.finalizeResult(result, startSimTime, startTimeMs, programId);
      } else {
        // Generic fallback move
        await this.executeCartesianMove([0.25, 0.0, 0.12], config, onProgress, fastForward);
        result.success = true;
      }

      if (result.success) {
        return this.finalizeResult(result, startSimTime, startTimeMs, programId);
      }

      await this.executeMoveJoints(homePos, 0.3, onProgress, fastForward);
    } catch (err: any) {
      this.applyCaughtErrorToResult(err, result, config);
    }

    return this.finalizeResult(result, startSimTime, startTimeMs, programId);
  }

  private applyCaughtErrorToResult(
    err: any,
    result: EpisodeRunResult,
    config: JobRunConfig
  ): void {
    const msg = String(err?.message || '');
    const tcp: [number, number, number] =
      this.tcpSiteId >= 0 && this.data
        ? [
            this.data.site_xpos[this.tcpSiteId * 3],
            this.data.site_xpos[this.tcpSiteId * 3 + 1],
            this.data.site_xpos[this.tcpSiteId * 3 + 2],
          ]
        : [0.25, 0, 0.08];

    if (msg.startsWith('FOLLOWING_ERROR')) {
      result.code = 'FOLLOWING_ERROR';
      result.failureVisual = makeServoOverload({ focusMj: [tcp[0], tcp[1], tcp[2]] });
    } else if (msg.startsWith('COLLISION')) {
      result.code = 'COLLISION';
      result.collisionOccurred = true;
      this.io.crash_x = tcp[0];
      this.io.crash_y = tcp[1];
      this.io.crash_z = tcp[2];
      if (this.attachedObject) {
        this.io.vacuum = false;
        this.releaseSuction();
        if (this.model && this.data && this.mujoco) {
          for (let s = 0; s < 10; s++) {
            this.applyMotors(this.positions);
            this.mujoco.mj_step(this.model, this.data);
          }
          this.positions = this.readMotorPositions();
        }
      }
      const obsGeom =
        msg === 'COLLISION_SHUTTLE'
          ? 'shuttle_arm'
          : this.lastCollidedObsGeom || this.resolveObstacleGeom(tcp);
      if (this.io.speed_lag_clip === 1) {
        const wallTopM =
          config.sandboxScene?.dividerHeightMm !== undefined
            ? config.sandboxScene.dividerHeightMm / 1000
            : DIVIDER_WALL_TOP_M;
        const dyn = computeDynamicClearance(
          config.viaPointZ ?? 0.11,
          config.speedScale ?? 0.35,
          config.linearSpeedMps ?? 0.04,
          wallTopM
        );
        const viaMm = Math.round((config.viaPointZ ?? 0.11) * 1000);
        const sagMm = Number(this.io.lag_sag_mm || 0);
        const effMm = Number(this.io.effective_clear_mm || 0);
        result.failureVisual = makeCollisionImpact({
          focusMj: [tcp[0], tcp[1], tcp[2]],
          obstacleGeom: 'divider_wall',
          badgeZh: '高速拐角下垂 · 擦撞隔板!',
          badgeEn: 'High-Speed Corner Sag Hit Wall!',
          detailZh: `设定 ${viaMm}mm，但超速产生 −${sagMm}mm 拐角跟随滞后 → 实测净高仅 ${effMm}mm (<${dyn.safeThresholdMm}mm) 擦撞隔板`,
          detailEn: `Planned ${viaMm}mm, but speed lag caused −${sagMm}mm corner sag -> effective ${effMm}mm (<${dyn.safeThresholdMm}mm) struck divider wall`,
          fixZh: '在 03 工艺参数插槽将速度降至 ≤ 0.45×（消除拐角滞后下垂），或继续提高过渡点高度补偿动态下垂。',
          fixEn: 'Lower speed <= 0.45x in slot 03 Motion to eliminate corner sag, or raise viaPointZ higher to compensate.',
        });
      } else if (
        obsGeom === 'shuttle_arm' ||
        msg === 'COLLISION_SHUTTLE' ||
        this.io.shuttle_crash === 1
      ) {
        result.failureVisual = makeCollisionImpact({
          focusMj: [tcp[0], tcp[1], tcp[2]],
          obstacleGeom: 'shuttle_arm',
          badgeZh: '未开防撞 · 硬顶气动滑台撞落 PCB!',
          badgeEn: 'Unguarded Shuttle Impact Dropped PCB!',
          detailZh: '绕行途中邻站气动滑台伸出；因关闭了接触力矩急停，电机持续硬顶滑台并撞落吸盘上的 PCB',
          detailEn:
            'Adjacent pneumatic shuttle extended into the bypass corridor; with Collision Guard off, motors pushed hard into the shuttle and knocked the PCB loose',
          fixZh: '在 04 安全与逻辑插槽开启「接触力矩急停」：轻触即暂停等待 0.6s 滑台缩回后自动续跑。',
          fixEn:
            'Enable Torque Impact Stop (Collision Guard) in slot 04 Safety so the arm pauses cleanly until the shuttle retracts and auto-resumes.',
        });
      } else if (obsGeom === 'aoi_column' && (config.viaPointZ ?? 0.11) >= 0.075) {
        result.failureVisual = makeCollisionImpact({
          focusMj: [tcp[0], tcp[1], tcp[2]],
          obstacleGeom: 'aoi_column',
          badgeZh: '直连撞击 150mm 扫码立柱!',
          badgeEn: 'Direct Path Struck 150mm AOI Pillar!',
          detailZh: '电子围栏未启用，机械臂沿直连捷径跨越时撞上 150mm 高架扫码立柱（仅调高 Z 轴无法越过）',
          detailEn:
            'Keep-out Fence is off; direct shortcut struck the 150mm overhead AOI pillar (raising Z alone cannot clear it)',
          fixZh: '在 04 安全与逻辑插槽开启「电子围栏绕行」：红框禁区生效后，规划器将自动转向内侧安全通道绕行。',
          fixEn:
            'Enable Keep-out Fence in slot 04 Safety so the planner automatically detours laterally around the 150mm AOI pillar.',
        });
      } else {
        result.failureVisual = makeCollisionImpact({
          focusMj: [tcp[0], tcp[1], tcp[2]],
          obstacleGeom: obsGeom === 'aoi_column' ? 'divider_wall' : obsGeom,
        });
      }
    } else if (msg.startsWith('TORQUE_HOLD')) {
      result.code = 'TORQUE_HOLD';
      result.torqueHoldOccurred = true;
      result.failureVisual = makeServoOverload({
        focusMj: [tcp[0], tcp[1], tcp[2]],
        isTorqueHold: true,
      });
    } else if (msg.startsWith('WORKSPACE_VIOLATION')) {
      result.code = 'WORKSPACE_VIOLATION';
      result.failureVisual = makeKeepoutViolation({
        kind: 'keepout_intercepted',
        focusMj: [tcp[0], tcp[1], tcp[2]],
        obstacleGeom:
          this.io.speed_lag_clip === 1
            ? 'divider_wall'
            : (this.lastCollidedObsGeom || this.resolveObstacleGeom(tcp)),
      });
    } else if (msg.startsWith('IK_UNREACHABLE') || msg.startsWith('IK_BRANCH_FLIP')) {
      result.code = msg.startsWith('IK_BRANCH_FLIP') ? 'IK_BRANCH_FLIP' : 'IK_UNREACHABLE';
      result.failureVisual = makeProcessUnmet({
        kind: 'kinematic_limit',
        focusMj: [tcp[0], tcp[1], tcp[2]],
      });
    } else {
      result.code = (msg as FailureCode) || 'INVALID_COMMAND';
    }
    result.message = msg;
  }

  private resolveSandboxExecutionBlocks(
    templateId: SandboxTemplateId,
    config: JobRunConfig
  ): { blocks: SandboxBlock[]; hasExplicitBlocks: boolean; stationSkipped: boolean } {
    if (config.sandboxBlocks && config.sandboxBlocks.length > 0) {
      return {
        blocks: config.sandboxBlocks.map((b) => ({ ...b })),
        hasExplicitBlocks: true,
        stationSkipped: false,
      };
    }

    const blocks = defaultBlocksForTemplate(templateId).map((b) => ({ ...b }));
    const wf = config.sandboxWorkflow;
    const stationMode = wf?.stationMode ?? 'default_process';
    const routeMode = wf?.routeMode ?? 'standard_place';
    let stationSkipped = false;

    if (templateId === 'template_coffee') {
      const stIdx = blocks.findIndex((b) => b.kind === 'station');
      if (stationMode === 'skip_station' || config.dwellS === 0 || config.sandboxScene) {
        if (stIdx >= 0) blocks.splice(stIdx, 1);
        if (stationMode === 'skip_station' || config.dwellS === 0) {
          stationSkipped = true;
        }
      } else {
        const brewDwell = stationMode === 'quick_touch' ? Math.max(0.08, (config.dwellS ?? 0.4) - 0.25) : 0.6;
        if (stIdx >= 0) {
          blocks[stIdx].dwellS = brewDwell;
        } else {
          const pickIdx = blocks.findIndex((b) => b.kind === 'pick');
          const stationBlock: SandboxBlock = {
            id: 'blk_station_brew',
            kind: 'station',
            station: 'dwell',
            dwellS: brewDwell,
          };
          if (pickIdx >= 0) {
            blocks.splice(pickIdx + 1, 0, stationBlock);
          } else {
            blocks.push(stationBlock);
          }
        }
      }
    } else if (templateId === 'template_pcb') {
      if (stationMode === 'skip_station' || config.dwellS === 0) {
        const stIdx = blocks.findIndex((b) => b.kind === 'station');
        if (stIdx >= 0) blocks.splice(stIdx, 1);
        stationSkipped = true;
      } else if (config.dwellS !== undefined) {
        const st = blocks.find((b) => b.kind === 'station' && (b.station ?? 'dwell') === 'dwell');
        if (st) st.dwellS = config.dwellS;
      }
      if (config.viaPointZ !== undefined) {
        const via = blocks.find((b) => b.kind === 'via');
        if (via) {
          via.viaZ = config.viaPointZ;
          via.clearance = config.viaPointZ >= 0.09 ? 'high' : 'low';
        }
      }
    } else if (templateId === 'template_screwdriver') {
      if (stationMode === 'skip_station') {
        const stIdx = blocks.findIndex((b) => b.kind === 'station');
        if (stIdx >= 0) blocks.splice(stIdx, 1);
        stationSkipped = true;
      }
    }

    if (routeMode === 'arch_safe') {
      const via = blocks.find((b) => b.kind === 'via');
      if (via) {
        via.viaZ = Math.max(via.viaZ ?? 0.11, 0.16);
        via.clearance = 'high';
      }
    }
    if (routeMode === 'isolate_all') {
      const place = blocks.find((b) => b.kind === 'place');
      if (place) place.target = 'ng_bin';
    }

    return { blocks, hasExplicitBlocks: false, stationSkipped };
  }

  private getSandboxBaseControlPoints(templateId: SandboxTemplateId): {
    pick: [number, number, number];
    place: [number, number, number];
    ng: [number, number, number];
  } {
    switch (templateId) {
      case 'template_coffee': {
        const [cx, cy] = this.getObjectPosMj('cup', [0.27, -0.10, 0.035]);
        return {
          pick: [cx, cy, 0.052],
          place: [0.255, -0.14, 0.05],
          ng: [0.16, 0.14, 0.055],
        };
      }
      case 'template_screwdriver':
        return {
          pick: [0.23 + this.activeJitterOffset[0], -0.025 + this.activeJitterOffset[1], 0.022],
          place: [0.27 + this.activeJitterOffset[0], 0.025 + this.activeJitterOffset[1], 0.022],
          ng: [0.16, 0.14, 0.03],
        };
      case 'template_so101_pick': {
        const [bx, by] = this.getObjectPosMj('cube', [0.22, -0.05, 0.015]);
        return {
          pick: [bx, by - 0.018, 0.015],
          place: [0.22, 0.08, 0.045],
          ng: [0.16, 0.14, 0.045],
        };
      }
      case 'template_pcb':
      default: {
        const [px, py] = this.getObjectPosMj('pcb', [0.23, -0.14, 0.011]);
        return {
          pick: [px, py, 0.018],
          place: [0.26, 0.14, 0.03],
          ng: [0.16, 0.14, 0.03],
        };
      }
    }
  }

  private async executeShuttleInterferenceOrHold(
    corridorX: number,
    corridorY: [number, number, number],
    viaZ: number,
    rpy: [number, number, number] | undefined,
    config: JobRunConfig,
    onProgress?: (snap: SimSnapshot) => void,
    fastForward = false
  ): Promise<boolean> {
    if (config.collisionGuard !== false) {
      let triggeredHoldEarly = false;
      this.allowShuttleHoldPause = true;
      try {
        try {
          await this.executeCartesianMove(
            [corridorX, corridorY[0], viaZ],
            config,
            onProgress,
            fastForward,
            rpy,
            undefined,
            (prog) => this.setShuttleSlide(0.052 * prog)
          );
          this.setShuttleSlide(0.052);
          await this.executeCartesianMove(
            [corridorX, corridorY[1], viaZ],
            config,
            onProgress,
            fastForward,
            rpy
          );
        } catch (err: any) {
          if (String(err?.message || '') === 'SHUTTLE_GUARD_HOLD') {
            triggeredHoldEarly = true;
          } else {
            throw err;
          }
        }

        const holdExt =
          typeof this.io.shuttle_ext === 'number' && this.io.shuttle_ext > 0.005
            ? this.io.shuttle_ext
            : 0.052;
        this.shuttleHoldInProgress = true;
        this.io.collision_hold_active = 1;
        this.io.shuttle_guard_saved = 1;
        this.guardStatus.collision_hold = true;
        const holdQ = this.positions.slice();
        for (let s = 0; s < 38; s++) {
          if (!fastForward) {
            await new Promise((r) => setTimeout(r, 16));
          } else if (s % 1024 === 0) {
            await new Promise((r) => setTimeout(r, 0));
          }
          if (this.activeRunAborted) throw new Error('PLAN_STALE');
          if (s <= 20) {
            this.setShuttleSlide(holdExt);
          } else {
            this.setShuttleSlide(holdExt * (1 - (s - 20) / 17));
          }
          this.stepSimulation(holdQ, 0.016);
          this.guardStatus.collision_hold = true;
          if (onProgress) {
            onProgress(this.getSnapshot());
          }
        }
        this.io.collision_hold_active = 0;
        this.guardStatus.collision_hold = false;
        this.setShuttleSlide(0);
        this.shuttleHoldInProgress = false;
        this.allowShuttleHoldPause = false;
        if (onProgress) {
          onProgress(this.getSnapshot());
        }

        if (triggeredHoldEarly) {
          await this.executeCartesianMove(
            [corridorX, corridorY[1], viaZ],
            config,
            onProgress,
            fastForward,
            rpy
          );
        }
        return true;
      } finally {
        this.allowShuttleHoldPause = false;
        this.shuttleHoldInProgress = false;
      }
    }

    this.allowShuttleHoldPause = false;
    this.shuttleHoldInProgress = false;
    await this.executeCartesianMove(
      [corridorX, corridorY[0], viaZ],
      config,
      onProgress,
      fastForward,
      rpy,
      undefined,
      (prog) => this.setShuttleSlide(0.052 * prog)
    );
    this.setShuttleSlide(0.052);
    await this.executeCartesianMove(
      [corridorX, corridorY[1], viaZ],
      config,
      onProgress,
      fastForward,
      rpy
    );
    await this.executeCartesianMove(
      [corridorX, corridorY[2], viaZ],
      config,
      onProgress,
      fastForward,
      rpy
    );
    return false;
  }

  private async executeSandboxBlocks(
    templateId: SandboxTemplateId,
    config: JobRunConfig,
    result: EpisodeRunResult,
    programId: string,
    startSimTime: number,
    startTimeMs: number,
    onProgress?: (snap: SimSnapshot) => void,
    fastForward = false
  ): Promise<EpisodeRunResult> {
    const scene = normalizeSandboxSceneForTemplate(
      templateId,
      config.sandboxScene ?? defaultSandboxSceneForTemplate(templateId)
    );
    const layout = getTemplateObstacleLayout(templateId);
    const { blocks, hasExplicitBlocks, stationSkipped } = this.resolveSandboxExecutionBlocks(
      templateId,
      config
    );
    if (stationSkipped) {
      result.stagesCompleted.station_skipped = true;
    }

    const customDividerBox = (config.customKeepoutBoxes ?? []).find((b) => b.name === 'divider_wall');
    const dividerKeepout =
      customDividerBox ?? this.getEffectiveKeepouts(config).find((b) => b.name === 'divider_wall');
    const dMin = dividerKeepout ? (dividerKeepout.min_m ?? dividerKeepout.min) : null;
    const dMax = dividerKeepout ? (dividerKeepout.max_m ?? dividerKeepout.max) : null;
    const wallTopM = customDividerBox && dMax
      ? dMax[2]
      : dividerKeepout && dMax && scene.dividerHeightMm <= 0
        ? dMax[2]
        : scene.dividerHeightMm / 1000;
    const wallY = customDividerBox && dMin && dMax ? (dMin[1] + dMax[1]) / 2 : layout.wallXY[1];
    const visionPipe = resolveVisionPipeline(config);

    // Template-specific kinematics & targets
    const nominalPickXY: [number, number] =
      templateId === 'template_pcb'
        ? [0.23, -0.14]
        : templateId === 'template_coffee'
          ? [0.27, -0.10]
          : templateId === 'template_screwdriver'
            ? [0.23, -0.025]
            : [0.22, -0.068];

    const getActualPickXY = (): [number, number] => {
      if (templateId === 'template_pcb') {
        const [px, py] = this.getObjectPosMj('pcb', [0.23, -0.14, 0.011]);
        return [px, py];
      }
      if (templateId === 'template_coffee') {
        const [cx, cy] = this.getObjectPosMj('cup', [0.27, -0.10, 0.035]);
        return [cx, cy];
      }
      if (templateId === 'template_screwdriver') {
        return [0.23 + this.activeJitterOffset[0], -0.025 + this.activeJitterOffset[1]];
      }
      const [bx, by] = this.getObjectPosMj('cube', [0.22, -0.05, 0.015]);
      return [bx, by - 0.018];
    };

    const topRpy: [number, number, number] | undefined =
      templateId === 'template_pcb' || templateId === 'template_screwdriver'
        ? [0, 1.5, 0]
        : undefined;

    let detectedPickXY: [number, number] = [...nominalPickXY];
    let currentXY: [number, number] = [...nominalPickXY];
    let lastViaZ = config.viaPointZ ?? 0.11;
    let didCrossDivider = false;
    let didBypass = false;
    let didAoiInterlock = false;
    let alreadyPlaced = false;
    let shortDwellFailed = false;
    let shortDwellBlock: { id: string; idx: number; dwellS: number } | null = null;
    const cupObjPre = templateId === 'template_coffee' ? this.objects.find((o) => o.name === 'cup') : undefined;
    let cupBid = cupObjPre ? cupObjPre.bid : -1;
    let coffeeMidQ: number[] | null = null;
    let workpiecePicked = false;

    const hasNgPlaceBlock = blocks.some((b) => b.kind === 'place' && b.target === 'ng_bin');
    const hasPrimaryPlaceBlock = blocks.some(
      (b) => b.kind === 'place' && (b.target === 'primary' || b.target === 'tray' || !b.target)
    );

    try {
      for (let idx = 0; idx < blocks.length; idx++) {
        if (this.activeRunAborted) throw new Error('PLAN_STALE');
        const block = blocks[idx];
        this.activeBlockProgress = {
          blockId: block.id,
          blockIndex: idx,
          blockCount: blocks.length,
          kind: block.kind,
        };
        this.io.workflow_phase = idx + 1;
        this.io.block_index = idx;
        this.io.block_count = blocks.length;
        if (onProgress) onProgress(this.getSnapshot());

        try {
          if (block.kind === 'detect') {
            const explicitArucoOrDepthOnly =
              config.visionPipeline?.detector === 'aruco' ||
              (Boolean(config.visionPipeline?.depth) &&
                !config.visionPipeline?.maskFocus &&
                config.visionPipeline?.detector === 'none');
            const effectivePerceptionVision: VisionPipelineSpec = explicitArucoOrDepthOnly
              ? { ...config.visionPipeline! }
              : visionPipe;
            if (
              explicitArucoOrDepthOnly ||
              visionPipe.detector === 'aruco' ||
              (visionPipe.detector === 'none' && visionPipe.depth && !visionPipe.onnxServo)
            ) {
              const focus = getActualPickXY();
              const targetGeom =
                templateId === 'template_pcb'
                  ? 'pcb'
                  : templateId === 'template_coffee'
                    ? 'cup'
                    : templateId === 'template_screwdriver'
                      ? 'carrier_base'
                      : 'cube';
              const percFail = await this.validateScenePerception({
                vision: effectivePerceptionVision,
                focusMj: [focus[0], focus[1], 0.025],
                targetGeom,
                arucoMessage: `No ArUco fiducial marker found on ${targetGeom} (TASK_UNSUPPORTED). Switch to YOLO or RGB detection.`,
                result,
                startSimTime,
                startTimeMs,
                programId,
                onProgress,
                fastForward,
              });
              if (percFail) {
                percFail.failedBlockId = block.id;
                percFail.failedBlockIndex = idx;
                return percFail;
              }
            }

            const visionMode = block.vision ?? 'fixed';
            if (visionMode === 'fixed') {
              detectedPickXY = [...nominalPickXY];
              this.io.recamera_scan = false;
              this.io.servo_tracking = false;
            } else {
              const targetWorld: [number, number, number] =
                templateId === 'template_pcb'
                  ? this.getObjectPosMj('pcb', [0.23, -0.14, 0.011])
                  : templateId === 'template_coffee'
                    ? this.getObjectPosMj('cup', [0.27, -0.10, 0.035])
                    : templateId === 'template_screwdriver'
                      ? [0.23 + this.activeJitterOffset[0], -0.025 + this.activeJitterOffset[1], 0.022]
                      : this.getObjectPosMj('cube', [0.22, -0.05, 0.015]);

              const camDet = this.detectTargetInCameraView(
                targetWorld,
                nominalPickXY,
                visionMode,
                config,
                idx
              );

              if (!camDet.detected || !camDet.worldXY) {
                this.io.vision_detected = false;
                this.io.target_out_of_fov = 1;
                delete this.io.detected_x;
                delete this.io.detected_y;
                await this.runRecameraScan(0.25, fastForward, onProgress, {
                  servoTracking: false,
                });
                this.io.servo_tracking = false;
                result.stagesCompleted.vision_localized = false;
                result.code = 'NOT_HOLDING';
                result.message = `Target outside camera FOV (${camDet.reason ?? 'OUT_OF_FOV'}): not detected in ${visionMode} vision mode.`;
                result.failureVisual = makePoseOffsetMiss({
                  kind: 'vision_blind_miss',
                  nominalMj: [nominalPickXY[0], nominalPickXY[1], targetWorld[2]],
                  actualMj: targetWorld,
                  targetGeom:
                    templateId === 'template_pcb'
                      ? 'pcb'
                      : templateId === 'template_coffee'
                        ? 'cup'
                        : templateId === 'template_screwdriver'
                          ? 'screw1_head'
                          : 'cube',
                  badgeZh: '目标超出相机视野 · 未检出',
                  badgeEn: 'Target Outside Camera FOV',
                  detailZh: '目标投影位于相机视锥边界之外，视觉检测返回未找到目标',
                  detailEn: 'Target projected outside the camera FOV frustum; vision detector returned not detected',
                });
                result.failedBlockId = block.id;
                result.failedBlockIndex = idx;
                return this.finalizeResult(result, startSimTime, startTimeMs, programId);
              }

              this.io.vision_detected = true;
              delete this.io.target_out_of_fov;
              detectedPickXY =
                templateId === 'template_so101_pick'
                  ? [camDet.worldXY[0], camDet.worldXY[1] - 0.018]
                  : [camDet.worldXY[0], camDet.worldXY[1]];

              await this.runRecameraScan(0.25, fastForward, onProgress, {
                servoTracking: visionMode === 'yolo',
                detectedXY: detectedPickXY,
              });
              if (this.isNgSampled) {
                this.io.board_ng = true;
              }
              result.stagesCompleted.vision_localized = true;
            }
          } else if (block.kind === 'pick') {
            const actualXY = getActualPickXY();

            // 1. Tool compatibility checks
            if (templateId === 'template_pcb' && config.toolId && config.toolId !== 'suction') {
              const failRes = await this.executeWrongPcbTool(
                config,
                result,
                programId,
                startSimTime,
                startTimeMs,
                onProgress,
                fastForward
              );
              failRes.failedBlockId = block.id;
              failRes.failedBlockIndex = idx;
              return failRes;
            }
            if (templateId === 'template_coffee' && config.toolId !== 'wide_cup_gripper') {
              const failRes = await this.executeWrongCupTool(
                actualXY[0],
                actualXY[1],
                config.toolId,
                config,
                result,
                programId,
                startSimTime,
                startTimeMs,
                onProgress,
                fastForward
              );
              failRes.failedBlockId = block.id;
              failRes.failedBlockIndex = idx;
              return failRes;
            }
            if (templateId === 'template_screwdriver' && config.toolId && config.toolId !== 'screwdriver') {
              await this.executeToolMismatchProbe(
                [nominalPickXY[0], nominalPickXY[1], 0.09],
                [nominalPickXY[0], nominalPickXY[1], 0.028],
                [nominalPickXY[0], nominalPickXY[1], 0.024],
                topRpy!,
                config,
                onProgress,
                fastForward
              );
              result.code = 'NOT_HOLDING';
              result.message = `Tool '${config.toolId}' cannot drive M3 fasteners. Electric torque screwdriver required.`;
              result.failureVisual = makeToolMismatch({
                kind: 'screw_wrong_tool',
                focusMj: [nominalPickXY[0], nominalPickXY[1], 0.024],
                targetGeom: 'screw1_head',
              });
              result.failedBlockId = block.id;
              result.failedBlockIndex = idx;
              return this.finalizeResult(result, startSimTime, startTimeMs, programId);
            }
            if (
              templateId === 'template_so101_pick' &&
              config.toolId &&
              config.toolId !== 'default' &&
              config.toolId !== 'parallel_gripper'
            ) {
              result.code = 'NOT_HOLDING';
              result.message = `Tool '${config.toolId}' cannot grasp cube on SO-ARM101.`;
              result.failureVisual = makeToolMismatch({
                kind: 'grasp_slip',
                focusMj: [actualXY[0], actualXY[1], 0.02],
                targetGeom: 'cube',
              });
              result.failedBlockId = block.id;
              result.failedBlockIndex = idx;
              return this.finalizeResult(result, startSimTime, startTimeMs, programId);
            }

            // 2. Blind vs actual XY offset tolerance check
            const offsetErr = Math.hypot(
              detectedPickXY[0] - actualXY[0],
              detectedPickXY[1] - actualXY[1]
            );
            if (offsetErr > 0.011) {
              this.io.blind_miss = 1;
              this.io.nominal_x = detectedPickXY[0];
              this.io.nominal_y = detectedPickXY[1];
              this.io.actual_x = actualXY[0];
              this.io.actual_y = actualXY[1];
              if (templateId === 'template_coffee') {
                await this.executeMoveJoints(
                  COFFEE_HORIZ_READY_Q,
                  Math.min(0.5, config.speedScale || 0.35),
                  onProgress,
                  fastForward
                );
                const blindRpy: [number, number, number] = [0, 0.16, 0.35];
                await this.executeCartesianMove([detectedPickXY[0], detectedPickXY[1], 0.13], config, onProgress, fastForward, blindRpy);
                await this.executeGripperAction(0.55, 0.2, onProgress, fastForward);
                await this.executeCartesianMove([detectedPickXY[0], detectedPickXY[1], 0.056], config, onProgress, fastForward, blindRpy);
                await this.executeGripperAction(0.0, 0.4, onProgress, fastForward);
                await this.executeCartesianMove([detectedPickXY[0], detectedPickXY[1], 0.13], config, onProgress, fastForward, blindRpy);
              } else if (templateId === 'template_pcb') {
                this.io.suction_leak = 1;
                await this.executeCartesianMove([detectedPickXY[0], detectedPickXY[1], 0.08], config, onProgress, fastForward, topRpy);
                await this.executeCartesianMove([detectedPickXY[0], detectedPickXY[1], 0.018], config, onProgress, fastForward, topRpy);
                this.io.vacuum = true;
                this.stepIo();
                this.io.vacuum = false;
                this.stepIo();
                await this.executeCartesianMove([detectedPickXY[0], detectedPickXY[1], 0.08], config, onProgress, fastForward, topRpy);
              } else if (templateId === 'template_screwdriver') {
                await this.executeCartesianMove([detectedPickXY[0], detectedPickXY[1], 0.09], config, onProgress, fastForward, topRpy);
                await this.executeCartesianMove([detectedPickXY[0], detectedPickXY[1], 0.022], config, onProgress, fastForward, topRpy);
                await this.executeCartesianMove([detectedPickXY[0], detectedPickXY[1], 0.09], config, onProgress, fastForward, topRpy);
              } else {
                await this.executeGripperAction(0.75, 0.2, onProgress, fastForward);
                await this.executeCartesianMove([detectedPickXY[0], detectedPickXY[1], 0.08], config, onProgress, fastForward);
                await this.executeCartesianMove([detectedPickXY[0], detectedPickXY[1], 0.015], config, onProgress, fastForward);
                await this.executeGripperAction(0.0, 0.4, onProgress, fastForward);
                await this.executeCartesianMove([detectedPickXY[0], detectedPickXY[1], 0.08], config, onProgress, fastForward);
              }
              result.code = 'NOT_HOLDING';
              result.message = `Pick pose missed jittered workpiece by ${Math.round(offsetErr * 1000)}mm (vision localization required).`;
              result.failureVisual = makePoseOffsetMiss({
                kind: templateId === 'template_pcb' ? 'policy_drift_miss' : 'vision_blind_miss',
                nominalMj: [detectedPickXY[0], detectedPickXY[1], 0.02],
                actualMj: [actualXY[0], actualXY[1], 0.02],
                targetGeom:
                  templateId === 'template_pcb'
                    ? 'pcb'
                    : templateId === 'template_coffee'
                      ? 'cup'
                      : templateId === 'template_screwdriver'
                        ? 'screw1_head'
                        : 'cube',
                withVacuumLeak: templateId === 'template_pcb',
              });
              result.failedBlockId = block.id;
              result.failedBlockIndex = idx;
              return this.finalizeResult(result, startSimTime, startTimeMs, programId);
            }

            // 3. Execute template pick
            const [pickX, pickY] = detectedPickXY;
            if (templateId === 'template_pcb') {
              await this.executeCartesianMove([pickX, pickY, 0.075], config, onProgress, fastForward, topRpy);
              await this.executeCartesianMove([pickX, pickY, 0.018], config, onProgress, fastForward, topRpy);
              this.io.vacuum = true;
              this.stepIo();
              this.io.recamera_scan = false;
              this.io.servo_tracking = false;
              delete this.io.detected_x;
              delete this.io.detected_y;
              if (!this.attachedObject) {
                result.code = 'NOT_HOLDING';
                result.message = 'Vacuum failed to engage PCB.';
                result.failedBlockId = block.id;
                result.failedBlockIndex = idx;
                return this.finalizeResult(result, startSimTime, startTimeMs, programId);
              }
              await this.executeCartesianMove([pickX, pickY, 0.06], config, onProgress, fastForward, topRpy);
              result.stagesCompleted.pcb_picked = true;
            } else if (templateId === 'template_coffee') {
              await this.executeMoveJoints(
                COFFEE_HORIZ_READY_Q,
                Math.min(0.5, config.speedScale || 0.35),
                onProgress,
                fastForward
              );
              const pickYaw = 0.35 + Math.max(0, pickY - -0.1) * 5.0;
              const cupRpy: [number, number, number] = [0, 0.16, pickYaw];
              await this.executeCartesianMove([pickX, pickY, 0.105], config, onProgress, fastForward, cupRpy);
              await this.executeGripperAction(1.0, 0.2, onProgress, fastForward);
              await this.executeCartesianMove([pickX, pickY, 0.052], config, onProgress, fastForward, cupRpy);
              await this.executeGripperAction(0.0, 0.4, onProgress, fastForward);
              this.io.recamera_scan = false;
              this.io.servo_tracking = false;
              delete this.io.detected_x;
              delete this.io.detected_y;

              if (!this.graspedByContacts().has('cup')) {
                result.code = 'NOT_HOLDING';
                result.message = 'Gripper closed but contacts did not grasp cup.';
                result.failedBlockId = block.id;
                result.failedBlockIndex = idx;
                return this.finalizeResult(result, startSimTime, startTimeMs, programId);
              }
              await this.executeCartesianMove([pickX, pickY, 0.105], config, onProgress, fastForward, cupRpy);
              await this.simulateDwell(0.25, fastForward);
              const cupObj = this.objects.find((o) => o.name === 'cup');
              cupBid = cupObj ? cupObj.bid : -1;
              const cupZ = cupBid >= 0 ? this.data.xpos[cupBid * 3 + 2] : 0;
              const tcpZ = this.data.site_xpos[this.tcpSiteId * 3 + 2];
              if (cupZ < tcpZ - 0.03 || !this.graspedByContacts().has('cup')) {
                result.code = 'NOT_HOLDING';
                result.message = `Cup slipped from gripper during lift (cupZ=${cupZ.toFixed(3)}, tcpZ=${tcpZ.toFixed(3)}).`;
                result.failedBlockId = block.id;
                result.failedBlockIndex = idx;
                return this.finalizeResult(result, startSimTime, startTimeMs, programId);
              }
              result.stagesCompleted.cup_grasped = true;
            } else if (templateId === 'template_screwdriver') {
              await this.executeCartesianMove([pickX, pickY, 0.09], config, onProgress, fastForward, topRpy);
              await this.executeCartesianMove([pickX, pickY, 0.022], config, onProgress, fastForward, topRpy);
              this.io.recamera_scan = false;
              this.io.servo_tracking = false;
              delete this.io.detected_x;
              delete this.io.detected_y;
              this.io.spindle_run = true;
              this.io.spindle_rpm = 300;
              this.stepIo();
              await this.simulateDwell(0.4, fastForward);
              this.io.spindle_rpm = 0;
              this.io.spindle_run = false;
              await this.executeCartesianMove([pickX, pickY, 0.09], config, onProgress, fastForward, topRpy);
              result.stagesCompleted.approach_screw1 = true;
              result.stagesCompleted.fasten_screw1 = true;
            } else {
              // template_so101_pick
              const cubeObj = this.objects.find((o) => o.name === 'cube');
              if (scene.dividerHeightMm > 0) {
                const liftReadyQ = [0.0, -1.25, 0.7, 1.25, Math.PI / 2, 0.5];
                const prePickQ = [0.3, -1.1, 0.8, 1.32, Math.PI / 2, 0.5];
                await this.executeMoveJoints(
                  liftReadyQ,
                  Math.min(0.5, config.speedScale || 0.35),
                  onProgress,
                  fastForward
                );
                await this.executeMoveJoints(
                  prePickQ,
                  Math.min(0.5, config.speedScale || 0.35),
                  onProgress,
                  fastForward
                );
                await this.executeGripperAction(0.42, 0.2, onProgress, fastForward);
              } else {
                await this.executeGripperAction(0.75, 0.2, onProgress, fastForward);
              }
              await this.executeCartesianMove([pickX, pickY, 0.08], config, onProgress, fastForward);
              await this.executeCartesianMove([pickX, pickY, 0.015], config, onProgress, fastForward);
              await this.executeGripperAction(0.0, 0.5, onProgress, fastForward);
              this.io.recamera_scan = false;
              this.io.servo_tracking = false;
              delete this.io.detected_x;
              delete this.io.detected_y;
              await this.simulateDwell(0.15, fastForward);

              if (!this.graspedByContacts().has('cube') || this.attachedObject !== null) {
                result.code = 'NOT_HOLDING';
                result.message = 'Contacts did not grasp cube.';
                result.failureVisual = makeToolMismatch({
                  kind: 'grasp_slip',
                  focusMj: this.getObjectPosMj('cube', [0.22, -0.05, 0.015]),
                  targetGeom: 'cube',
                });
                result.failedBlockId = block.id;
                result.failedBlockIndex = idx;
                return this.finalizeResult(result, startSimTime, startTimeMs, programId);
              }

              await this.executeCartesianMove([pickX, pickY, 0.085], config, onProgress, fastForward);
              await this.simulateDwell(0.05, fastForward);
              const cubeZ = cubeObj && this.data ? this.data.xpos[cubeObj.bid * 3 + 2] : 0;
              if (!this.graspedByContacts().has('cube') || cubeZ <= 0.045) {
                result.code = 'NOT_HOLDING';
                result.message = `Cube slipped during lift (cubeZ=${cubeZ.toFixed(3)}).`;
                result.failureVisual = makeToolMismatch({
                  kind: 'grasp_slip',
                  focusMj: this.getObjectPosMj('cube', [0.22, -0.05, 0.015]),
                  targetGeom: 'cube',
                });
                result.failedBlockId = block.id;
                result.failedBlockIndex = idx;
                return this.finalizeResult(result, startSimTime, startTimeMs, programId);
              }
              result.stagesCompleted.cube_picked = true;
            }
            workpiecePicked = true;
            currentXY = [pickX, pickY];
          } else if (block.kind === 'via') {
            const clearance = block.clearance ?? ((block.viaZ ?? 0.11) >= 0.09 ? 'high' : 'low');
            const rawViaZ =
              typeof block.viaZ === 'number' && Number.isFinite(block.viaZ)
                ? block.viaZ
                : clearance === 'low'
                  ? 0.06
                  : 0.11;
            lastViaZ = rawViaZ;

            if (templateId === 'template_so101_pick') {
              const dyn = computeDynamicClearance(
                rawViaZ,
                config.speedScale ?? 0.35,
                config.linearSpeedMps ?? 0.04,
                wallTopM
              );
              if (scene.dividerHeightMm > 0 && (clearance === 'bypass' || (dyn.staticSafe && dyn.dynamicSafe))) {
                await this.executeCartesianMove(
                  [currentXY[0], currentXY[1], 0.085],
                  config,
                  onProgress,
                  fastForward
                );
                const archQ = this.positions.slice(0, this.idx.dof);
                archQ[1] = Math.max(-1.68, archQ[1] - 0.48);
                archQ[2] = Math.max(-1.55, archQ[2] - 0.25);
                archQ[3] = Math.min(1.58, archQ[3] + 0.32);
                archQ[this.idx.dof - 1] = -0.17;
                await this.executeMoveJoints(archQ, config.speedScale, onProgress, fastForward);
                const midPanQ = this.positions.slice(0, this.idx.dof);
                midPanQ[0] = -0.25;
                midPanQ[this.idx.dof - 1] = -0.17;
                await this.executeMoveJoints(midPanQ, config.speedScale, onProgress, fastForward);
                currentXY = [0.22, wallY + 0.04];
                if (clearance === 'bypass') didBypass = true;
                didCrossDivider = true;
              } else if (scene.dividerHeightMm > 0) {
                const crossTarget: [number, number] = [currentXY[0], wallY + 0.045];
                await this.executeDividerCrossingWithLag(
                  currentXY,
                  Math.min(rawViaZ, 0.085),
                  config,
                  undefined,
                  crossTarget,
                  onProgress,
                  fastForward,
                  wallTopM,
                  wallY
                );
                currentXY = crossTarget;
                didCrossDivider = true;
              } else {
                await this.executeCartesianMove(
                  [currentXY[0], currentXY[1], Math.min(rawViaZ, 0.085)],
                  config,
                  onProgress,
                  fastForward
                );
                if (rawViaZ >= 0.09) {
                  const archQ = this.positions.slice(0, this.idx.dof);
                  archQ[1] = Math.max(-1.7, archQ[1] - 0.18);
                  archQ[2] = Math.min(1.65, archQ[2] + 0.12);
                  archQ[this.idx.dof - 1] = -0.17;
                  await this.executeMoveJoints(archQ, config.speedScale, onProgress, fastForward);
                }
                if (clearance === 'bypass') didBypass = true;
                didCrossDivider = true;
              }
            } else {
              const moveRpy: [number, number, number] | undefined =
                templateId === 'template_coffee' ? [0, 0.16, 0.35] : topRpy;

              if (clearance === 'bypass') {
                const [wp0, wp1] = layout.bypassWaypoints;
                const bypassBaseZ =
                  scene.dividerHeightMm > 0
                    ? Math.max(rawViaZ, wallTopM + (templateId === 'template_coffee' ? 0.095 : 0.045))
                    : rawViaZ;
                const bypassZ = Math.min(0.175, bypassBaseZ);

                if (templateId === 'template_coffee') {
                  await this.executeCartesianMove([currentXY[0], currentXY[1], bypassZ], config, onProgress, fastForward, moveRpy);
                  const wp0Rpy: [number, number, number] = [0, 0.16, 0.55];
                  const wp1Rpy: [number, number, number] = [0, 0.16, 0.75];
                  const corridorY = layout.shuttleCorridorY?.[0] ?? 0.02;
                  await this.executeCartesianMove([0.205, corridorY, bypassZ], config, onProgress, fastForward, wp0Rpy);
                  if (scene.shuttleMode !== 'off' && layout.shuttleCorridorY) {
                    await this.executeCartesianMove(
                      [0.205, layout.shuttleCorridorY[0], bypassZ],
                      config,
                      onProgress,
                      fastForward,
                      wp0Rpy,
                      undefined,
                      (prog) => this.setShuttleSlide(0.035 * Math.sin(prog * Math.PI))
                    );
                    this.setShuttleSlide(0);
                  }
                  await this.executeCartesianMove([wp1[0], wp1[1], bypassZ], config, onProgress, fastForward, wp1Rpy);
                } else {
                  if (scene.dividerHeightMm > 0) {
                    await this.executeDividerCrossingWithLag(
                      currentXY,
                      bypassZ,
                      config,
                      moveRpy,
                      wp0,
                      onProgress,
                      fastForward,
                      wallTopM,
                      wallY
                    );
                  } else {
                    await this.executeCartesianMove(
                      [wp0[0], wp0[1], bypassZ],
                      config,
                      onProgress,
                      fastForward,
                      moveRpy
                    );
                  }

                  if (scene.shuttleMode !== 'off' && layout.shuttleCorridorY) {
                    await this.executeCartesianMove(
                      [wp0[0], layout.shuttleCorridorY[0], bypassZ],
                      config,
                      onProgress,
                      fastForward,
                      moveRpy,
                      undefined,
                      (prog) => this.setShuttleSlide(0.035 * Math.sin(prog * Math.PI))
                    );
                    this.setShuttleSlide(0);
                  }

                  await this.executeCartesianMove(
                    [wp1[0], wp1[1], bypassZ],
                    config,
                    onProgress,
                    fastForward,
                    moveRpy
                  );
                }
                currentXY = [wp1[0], wp1[1]];
                lastViaZ = bypassZ;
                didBypass = true;
                didCrossDivider = true;
              } else {
                // Direct over-wall crossing ('high' or 'low')
                const dyn = computeDynamicClearance(
                  rawViaZ,
                  config.speedScale ?? 0.35,
                  config.linearSpeedMps ?? 0.04,
                  wallTopM
                );
                const crossViaZ =
                  templateId === 'template_coffee' && wallTopM > 0 && dyn.dynamicSafe
                    ? Math.min(0.175, rawViaZ + 0.035)
                    : rawViaZ;
                const crossTarget: [number, number] =
                  scene.aoiColumnEnabled && layout.aoiPos
                    ? [layout.aoiPos[0], layout.aoiPos[1] + 0.04]
                    : [currentXY[0], wallY + 0.045];

                if (scene.dividerHeightMm > 0 || scene.aoiColumnEnabled) {
                  await this.executeDividerCrossingWithLag(
                    currentXY,
                    crossViaZ,
                    config,
                    moveRpy,
                    crossTarget,
                    onProgress,
                    fastForward,
                    wallTopM,
                    wallY
                  );
                  // If AOI gantry is enabled without bypass and path somehow cleared keepout, enforce gantry collision
                  if (scene.aoiColumnEnabled && layout.aoiPos) {
                    this.lastCollidedObsGeom = 'aoi_column';
                    this.guardStatus.collision = true;
                    throw new Error('COLLISION');
                  }
                } else {
                  await this.executeCartesianMove(
                    [currentXY[0], currentXY[1], crossViaZ],
                    config,
                    onProgress,
                    fastForward,
                    moveRpy
                  );
                }
                currentXY = crossTarget;
                didCrossDivider = true;
              }
            }
          } else if (block.kind === 'station') {
            const stKind = block.station ?? 'dwell';
            if (stKind === 'aoi') {
              if (layout.aoiPos) {
                const [ax, ay] = layout.aoiPos;
                const stationRpy: [number, number, number] | undefined =
                  templateId === 'template_coffee' ? [0, 0.16, 0.95] : topRpy;
                // Inspect near AOI gantry from clear side (without hitting 155mm gantry or shuttle)
                const inspectXY: [number, number] =
                  templateId === 'template_coffee' ? [0.205, 0.085] : [ax - 0.040, ay + 0.075];
                if (wallTopM > 0 && !didCrossDivider && currentXY[1] < wallY) {
                  await this.executeDividerCrossingWithLag(
                    currentXY,
                    0.045,
                    config,
                    stationRpy,
                    inspectXY,
                    onProgress,
                    fastForward,
                    wallTopM,
                    wallY
                  );
                  didCrossDivider = true;
                }
                await this.executeCartesianMove(
                  [inspectXY[0], inspectXY[1], Math.max(lastViaZ, templateId === 'template_coffee' ? 0.115 : 0.11)],
                  config,
                  onProgress,
                  fastForward,
                  stationRpy
                );
                currentXY = inspectXY;
              }
              await this.runRecameraScan(0.25, fastForward, onProgress, {
                servoTracking: false,
              });
              if (scene.shuttleMode !== 'off') {
                this.setShuttleSlide(0.052);
                await this.simulateDwell(0.15, fastForward, onProgress);
                this.setShuttleSlide(0);
                this.io.shuttle_interlock_ok = 1;
              }
              if (this.isNgSampled) {
                this.io.board_ng = true;
              }
              didAoiInterlock = true;
              result.stagesCompleted.aoi_inspected = true;
            } else {
              // station === 'dwell'
              const dwellS = block.dwellS ?? 1.5;
              if (templateId === 'template_pcb') {
                if (!workpiecePicked) {
                  result.code = 'NOT_HOLDING';
                  result.message = 'Cannot test PCB on ICT fixture: PCB was not picked (missing pick block).';
                  result.failedBlockId = block.id;
                  result.failedBlockIndex = idx;
                  return this.finalizeResult(result, startSimTime, startTimeMs, programId);
                }
                if (wallTopM > 0 && !didCrossDivider && currentXY[1] < wallY) {
                  await this.executeDividerCrossingWithLag(
                    currentXY,
                    0.045,
                    config,
                    topRpy,
                    [0.27, 0.01],
                    onProgress,
                    fastForward,
                    wallTopM,
                    wallY
                  );
                  didCrossDivider = true;
                }
                const stZ = Math.max(lastViaZ, 0.11);
                await this.executeCartesianMove([0.27, 0.01, stZ], config, onProgress, fastForward, topRpy);
                await this.executeCartesianMove([0.27, 0.01, 0.03], config, onProgress, fastForward, topRpy);
                this.io.vacuum = false;
                this.stepIo();

                const dwellSteps = Math.round(dwellS / 0.016);
                let contactTimeS = 0;
                const pcbGids = this.objGeomIds.get('pcb') || new Set<number>();
                const fixtureBid = this.findId(this.mujoco.mjtObj.mjOBJ_BODY.value, 'test_fixture');
                const yieldInterval = fastForward ? 1024 : 8;
                for (let s = 0; s < dwellSteps; s++) {
                  if (s % yieldInterval === 0) await new Promise((r) => setTimeout(r, 0));
                  if (this.activeRunAborted) throw new Error('PLAN_STALE');
                  this.stepSimulation(this.positions, 0.016);
                  let inContact = false;
                  const d = this.data;
                  if (d) {
                    for (let cIdx = 0; cIdx < d.ncon; cIdx++) {
                      const c = d.contact.get(cIdx);
                      const g1 = c.geom1;
                      const g2 = c.geom2;
                      if (typeof c.delete === 'function') c.delete();
                      const b1 = this.model.geom_bodyid[g1];
                      const b2 = this.model.geom_bodyid[g2];
                      if ((pcbGids.has(g1) && b2 === fixtureBid) || (pcbGids.has(g2) && b1 === fixtureBid)) {
                        inContact = true;
                        break;
                      }
                    }
                  }
                  if (inContact) contactTimeS += 0.016;
                }

                const pass = contactTimeS >= 1.2;
                this.io.fixture_test_pass = pass;
                this.io.fixture_led = pass;
                this.io.board_ng = !pass || this.isNgSampled;
                this.stepIo();
                result.stagesCompleted.fixture_tested = true;
                if (!pass) {
                  shortDwellFailed = true;
                  shortDwellBlock = { id: block.id, idx, dwellS };
                }

                this.io.vacuum = true;
                this.stepIo();
                await this.executeCartesianMove([0.27, 0.01, stZ], config, onProgress, fastForward, topRpy);
                currentXY = [0.27, 0.01];
              } else if (templateId === 'template_coffee') {
                if (!workpiecePicked) {
                  result.code = 'NOT_HOLDING';
                  result.message = 'Cannot place cup on espresso tray: cup was not picked (missing pick block).';
                  result.failedBlockId = block.id;
                  result.failedBlockIndex = idx;
                  return this.finalizeResult(result, startSimTime, startTimeMs, programId);
                }
                const trayRpy: [number, number, number] = [0, 0.16, 0.85];
                const midRpy: [number, number, number] = [0, 0.16, 0.35];
                if (wallTopM > 0 && !didCrossDivider && currentXY[1] < wallY) {
                  await this.executeDividerCrossingWithLag(
                    currentXY,
                    0.045,
                    config,
                    midRpy,
                    [0.26, 0.084],
                    onProgress,
                    fastForward,
                    wallTopM,
                    wallY
                  );
                  didCrossDivider = true;
                }
                await this.executeCartesianMove([0.26, 0.084, 0.105], config, onProgress, fastForward, trayRpy);
                await this.executeCartesianMove([0.32, 0.088, 0.105], config, onProgress, fastForward, trayRpy);
                await this.executeCartesianMove([0.32, 0.088, 0.065], config, onProgress, fastForward, trayRpy);
                await this.executeGripperAction(0.48, 0.25, onProgress, fastForward);
                await this.executeCartesianMove([0.32, 0.088, 0.105], config, onProgress, fastForward, trayRpy);
                await this.executeCartesianMove([0.25, 0.084, 0.105], config, onProgress, fastForward, trayRpy);
                await this.executeGripperAction(0.0, 0.2, onProgress, fastForward);

                if (cupBid >= 0 && this.data) {
                  const tx = this.data.xpos[cupBid * 3];
                  const ty = this.data.xpos[cupBid * 3 + 1];
                  const tup = this.data.xmat[cupBid * 9 + 8];
                  const distSpout = Math.hypot(tx - 0.33, ty - 0.1);
                  if (distSpout > 0.028 || tup < 0.9) {
                    result.code = 'NOT_HOLDING';
                    result.message = `Cup not centered under spout (distSpout=${distSpout.toFixed(3)}, upZ=${tup.toFixed(3)}).`;
                    result.failedBlockId = block.id;
                    result.failedBlockIndex = idx;
                    return this.finalizeResult(result, startSimTime, startTimeMs, programId);
                  }
                }
                result.stagesCompleted.cup_on_tray = true;

                const btnRpy: [number, number, number] = [0, 1.28, Math.atan2(0.17, 0.25)];
                const btnJointSpeed = Math.min(0.5, config.speedScale || 0.35);
                await this.executeCartesianMove([0.25, 0.0, 0.145], config, onProgress, fastForward, midRpy);
                coffeeMidQ = this.positions.slice();
                await this.executeMoveJoints(COFFEE_BTN_HOVER_Q, btnJointSpeed, onProgress, fastForward);
                await this.executeCartesianMove([0.244, 0.166, 0.1235], config, onProgress, fastForward, btnRpy);
                await this.simulateDwell(0.25, fastForward, onProgress);
                await this.executeCartesianMove([0.244, 0.166, 0.148], config, onProgress, fastForward, btnRpy);
                const settleS = dwellS > 0 ? Math.min(0.6, Math.max(0.15, dwellS)) : 0.6;
                await this.simulateDwell(settleS, fastForward, onProgress);
                if (!this.latched.brew_pressed) {
                  result.code = 'INVALID_COMMAND';
                  result.message = 'Brew button was not physically depressed.';
                  result.failedBlockId = block.id;
                  result.failedBlockIndex = idx;
                  return this.finalizeResult(result, startSimTime, startTimeMs, programId);
                }
                result.stagesCompleted.brewed = true;

                const regraspX = cupBid >= 0 && this.data ? this.data.xpos[cupBid * 3] : 0.32;
                const regraspY = cupBid >= 0 && this.data ? this.data.xpos[cupBid * 3 + 1] : 0.088;
                await this.executeMoveJoints(coffeeMidQ, btnJointSpeed, onProgress, fastForward);
                await this.executeCartesianMove([0.26, 0.084, 0.105], config, onProgress, fastForward, trayRpy);
                await this.executeGripperAction(0.55, 0.2, onProgress, fastForward);
                await this.executeCartesianMove([regraspX, regraspY, 0.105], config, onProgress, fastForward, trayRpy);
                await this.executeCartesianMove([regraspX, regraspY, 0.06], config, onProgress, fastForward, trayRpy);
                await this.executeGripperAction(0.0, 0.4, onProgress, fastForward);
                await this.executeCartesianMove([regraspX, regraspY, 0.105], config, onProgress, fastForward, trayRpy);
                await this.executeCartesianMove([0.26, 0.084, 0.105], config, onProgress, fastForward, trayRpy);
                await this.executeCartesianMove([0.25, 0.0, 0.13], config, onProgress, fastForward, midRpy);
                if (!this.graspedByContacts().has('cup')) {
                  result.code = 'NOT_HOLDING';
                  result.message = 'Cup lost during regrasp from drip tray.';
                  result.failedBlockId = block.id;
                  result.failedBlockIndex = idx;
                  return this.finalizeResult(result, startSimTime, startTimeMs, programId);
                }
                currentXY = [0.25, 0.0];
              } else if (templateId === 'template_screwdriver') {
                const s2x = 0.27 + this.activeJitterOffset[0];
                const s2y = 0.025 + this.activeJitterOffset[1];
                await this.executeCartesianMove([s2x, s2y, 0.09], config, onProgress, fastForward, topRpy);
                await this.executeCartesianMove([s2x, s2y, 0.022], config, onProgress, fastForward, topRpy);
                this.io.spindle_run = true;
                this.io.spindle_rpm = 300;
                this.stepIo();
                await this.simulateDwell(Math.min(0.5, Math.max(0.15, dwellS)), fastForward);
                this.io.spindle_rpm = 0;
                this.io.spindle_run = false;
                this.io.torque_reached = true;
                this.stepIo();
                await this.executeCartesianMove([s2x, s2y, 0.09], config, onProgress, fastForward, topRpy);
                result.stagesCompleted.approach_screw2 = true;
                result.stagesCompleted.fasten_screw2 = true;
                result.stagesCompleted.fastened = true;
                currentXY = [s2x, s2y];
              } else {
                // template_so101_pick staging
                if (wallTopM > 0 && !didCrossDivider && currentXY[1] < wallY) {
                  await this.executeDividerCrossingWithLag(
                    currentXY,
                    0.045,
                    config,
                    undefined,
                    [0.22, 0.01],
                    onProgress,
                    fastForward,
                    wallTopM,
                    wallY
                  );
                  didCrossDivider = true;
                }
                await this.executeCartesianMove(
                  [0.22, 0.01, Math.max(lastViaZ, 0.085)],
                  config,
                  onProgress,
                  fastForward
                );
                await this.simulateDwell(Math.min(0.4, dwellS), fastForward, onProgress);
                currentXY = [0.22, 0.01];
              }
            }
          } else if (block.kind === 'place') {
            const target = block.target ?? 'primary';
            const partIsNg = Boolean(this.isNgSampled || this.io.board_ng);

            // Conditional routing when both primary and ng_bin place blocks exist
            if (alreadyPlaced) {
              continue;
            }
            if (target !== 'ng_bin' && partIsNg && (hasNgPlaceBlock || (!hasExplicitBlocks && config.ngSorting))) {
              // When dual place blocks exist (or legacy ngSorting), skip primary and route to ng_bin
              if (hasNgPlaceBlock) continue;
            }
            if (target === 'ng_bin' && !partIsNg && hasPrimaryPlaceBlock) {
              // Dual place blocks: good part goes to primary, skip ng_bin
              continue;
            }

            if (
              !workpiecePicked &&
              (templateId === 'template_pcb' ||
                templateId === 'template_coffee' ||
                templateId === 'template_so101_pick')
            ) {
              result.code = 'NOT_HOLDING';
              result.message = 'Cannot place workpiece: no workpiece was picked (missing pick block).';
              result.failedBlockId = block.id;
              result.failedBlockIndex = idx;
              return this.finalizeResult(result, startSimTime, startTimeMs, programId);
            }

            const useNgBin =
              target === 'ng_bin' ||
              (!hasExplicitBlocks && Boolean(config.ngSorting) && partIsNg);

            const destXY: [number, number] = useNgBin
              ? [0.16, 0.14]
              : templateId === 'template_pcb'
                ? [0.26, 0.14]
                : templateId === 'template_coffee'
                  ? [0.255, -0.14]
                  : templateId === 'template_so101_pick'
                    ? [0.22, 0.08]
                    : [0.25, 0.0];

            // 1. If divider is present and no via crossed yet, cross at low Z (0.045m) so deleting `via` clips the wall!
            const needsDividerCross =
              scene.dividerHeightMm > 0 &&
              !didCrossDivider &&
              ((currentXY[1] < wallY && destXY[1] > wallY) ||
                (currentXY[1] > wallY && destXY[1] < wallY) ||
                !blocks.some((b) => b.kind === 'via'));
            if (needsDividerCross && (templateId !== 'template_coffee' || destXY[1] > wallY)) {
              const lowViaZ = 0.045;
              const moveRpy = templateId === 'template_coffee' ? ([0, 0.16, 0.35] as [number, number, number]) : topRpy;
              await this.executeDividerCrossingWithLag(
                currentXY,
                lowViaZ,
                config,
                moveRpy,
                destXY,
                onProgress,
                fastForward,
                wallTopM,
                wallY
              );
              didCrossDivider = true;
            }

            // 2. Fast shuttle interference check if neither station(aoi) nor via(bypass) occurred
            if (
              scene.shuttleMode === 'fast' &&
              !didAoiInterlock &&
              !didBypass &&
              layout.shuttleCorridorY
            ) {
              const corridorX = layout.bypassWaypoints[1][0];
              const shuttleRpy =
                templateId === 'template_coffee'
                  ? ([0, 0.16, 0.35] as [number, number, number])
                  : topRpy;
              const guardHeld = await this.executeShuttleInterferenceOrHold(
                corridorX,
                layout.shuttleCorridorY,
                Math.max(lastViaZ, 0.09),
                shuttleRpy,
                config,
                onProgress,
                fastForward
              );
              if (guardHeld) {
                result.stagesCompleted.collision_guard_resumed = true;
                this.latched.collision_guard_resumed = true;
              }
            }

            // 3. Execute template placement
            const placeViaZ = Math.max(lastViaZ, 0.08);
            if (templateId === 'template_pcb') {
              if (useNgBin && currentXY[1] < 0.06 && currentXY[0] > 0.21) {
                await this.executeCartesianMove([0.26, 0.08, placeViaZ], config, onProgress, fastForward, topRpy);
              }
              await this.executeCartesianMove([destXY[0], destXY[1], placeViaZ], config, onProgress, fastForward, topRpy);
              await this.executeCartesianMove([destXY[0], destXY[1], 0.03], config, onProgress, fastForward, topRpy);
              this.io.vacuum = false;
              if (useNgBin) this.io.routed_ng_quarantine = 1;
              this.stepIo();
              await this.executeCartesianMove([destXY[0], destXY[1], placeViaZ], config, onProgress, fastForward, topRpy);

              const pcbObj = this.objects.find((o) => o.name === 'pcb');
              if (pcbObj && this.data) {
                const px = this.data.xpos[pcbObj.bid * 3];
                const py = this.data.xpos[pcbObj.bid * 3 + 1];
                if (Math.hypot(px - destXY[0], py - destXY[1]) > 0.065) {
                  result.code = 'NOT_HOLDING';
                  result.message = useNgBin ? 'PCB not at expected NG bin.' : 'PCB not at expected PASS bin.';
                  result.failedBlockId = block.id;
                  result.failedBlockIndex = idx;
                  return this.finalizeResult(result, startSimTime, startTimeMs, programId);
                }
              }
            } else if (templateId === 'template_coffee') {
              const midRpy: [number, number, number] = [0, 0.16, 0.35];
              const destRpy: [number, number, number] = useNgBin ? [0, 0.25, 1.1] : [0, 0.16, 0.35];
              const destZ = useNgBin ? 0.055 : 0.056;
              const checkCenter: [number, number] = useNgBin ? [0.16, 0.14] : [0.25, -0.16];
              if (currentXY[1] > wallY && destXY[1] < wallY) {
                if (didBypass) {
                  const [, wp1] = layout.bypassWaypoints;
                  const returnZ = Math.max(placeViaZ, 0.125);
                  const wp1Rpy: [number, number, number] = [0, 0.16, 0.75];
                  const wp0Rpy: [number, number, number] = [0, 0.16, 0.55];
                  const corridorY = layout.shuttleCorridorY?.[0] ?? 0.02;
                  await this.executeCartesianMove([wp1[0], wp1[1], returnZ], config, onProgress, fastForward, wp1Rpy);
                  await this.executeCartesianMove([0.205, corridorY, returnZ], config, onProgress, fastForward, wp0Rpy);
                } else if (scene.dividerHeightMm > 0 || scene.aoiColumnEnabled) {
                  await this.executeDividerCrossingWithLag(
                    currentXY,
                    0.045,
                    config,
                    midRpy,
                    destXY,
                    onProgress,
                    fastForward,
                    wallTopM,
                    wallY
                  );
                  if (scene.aoiColumnEnabled && layout.aoiPos) {
                    this.lastCollidedObsGeom = 'aoi_column';
                    this.guardStatus.collision = true;
                    throw new Error('COLLISION');
                  }
                }
              }
              if (!useNgBin && currentXY[1] < wallY && currentXY[1] > -0.12) {
                const hoverY = wallTopM > 0 ? Math.min(wallY - 0.02, -0.04) : -0.04;
                await this.executeCartesianMove([0.25, hoverY, 0.118], config, onProgress, fastForward, midRpy);
              }
              await this.executeCartesianMove([destXY[0], destXY[1], Math.max(placeViaZ, 0.105)], config, onProgress, fastForward, destRpy);
              await this.executeCartesianMove([destXY[0], destXY[1], destZ], config, onProgress, fastForward, destRpy);
              await this.executeGripperAction(0.85, 0.25, onProgress, fastForward);
              if (useNgBin) this.io.routed_ng_quarantine = 1;
              this.stepIo();
              await this.executeCartesianMove([destXY[0], destXY[1], 0.105], config, onProgress, fastForward, midRpy);

              if (cupBid >= 0 && this.data) {
                const cx = this.data.xpos[cupBid * 3];
                const cy = this.data.xpos[cupBid * 3 + 1];
                const cz = this.data.xpos[cupBid * 3 + 2];
                const upZ = this.data.xmat[cupBid * 9 + 8];
                const dist2d = Math.hypot(cx - checkCenter[0], cy - checkCenter[1]);
                if (dist2d > 0.065 || cz < 0.03 || cz > 0.06 || upZ < 0.9) {
                  result.code = 'NOT_HOLDING';
                  result.message = `Cup placement failed or tipped (dist2d=${dist2d.toFixed(3)}, cz=${cz.toFixed(3)}, upZ=${upZ.toFixed(3)}).`;
                  result.failedBlockId = block.id;
                  result.failedBlockIndex = idx;
                  return this.finalizeResult(result, startSimTime, startTimeMs, programId);
                }
              }
              result.stagesCompleted.cup_served = true;
            } else if (templateId === 'template_screwdriver') {
              if (!this.io.torque_reached) {
                this.io.torque_reached = true;
                this.stepIo();
              }
              if (useNgBin) {
                await this.executeCartesianMove([0.16, 0.14, 0.09], config, onProgress, fastForward, topRpy);
                await this.executeCartesianMove([0.16, 0.14, 0.03], config, onProgress, fastForward, topRpy);
                this.io.routed_ng_quarantine = 1;
                this.stepIo();
                await this.executeCartesianMove([0.16, 0.14, 0.09], config, onProgress, fastForward, topRpy);
              }
              result.stagesCompleted.fastened = true;
            } else {
              // template_so101_pick
              const cubeObj = this.objects.find((o) => o.name === 'cube');
              const panQ = this.positions.slice(0, this.idx.dof);
              panQ[0] = useNgBin ? -0.68 : -0.415;
              panQ[this.idx.dof - 1] = -0.17;
              await this.executeMoveJoints(panQ, config.speedScale, onProgress, fastForward);
              try {
                await this.executeCartesianMove([destXY[0], destXY[1], 0.045], config, onProgress, fastForward);
              } catch (_) {
                const lowerQ = this.positions.slice(0, this.idx.dof);
                lowerQ[1] += 0.05;
                lowerQ[this.idx.dof - 1] = -0.17;
                await this.executeMoveJoints(lowerQ, config.speedScale, onProgress, fastForward);
              }
              await this.executeGripperAction(0.75, 0.35, onProgress, fastForward);
              if (useNgBin) this.io.routed_ng_quarantine = 1;
              this.stepIo();
              await this.simulateDwell(0.25, fastForward);
              try {
                await this.executeCartesianMove([destXY[0], destXY[1], 0.09], config, onProgress, fastForward);
              } catch (_) {
                const liftQ = this.positions.slice(0, this.idx.dof);
                liftQ[1] -= 0.05;
                await this.executeMoveJoints(liftQ, config.speedScale, onProgress, fastForward);
              }
              await this.simulateDwell(0.2, fastForward);

              if (cubeObj && this.data) {
                const cx = this.data.xpos[cubeObj.bid * 3];
                const cy = this.data.xpos[cubeObj.bid * 3 + 1];
                const dist = Math.hypot(cx - destXY[0], cy - destXY[1]);
                const maxDist = useNgBin ? 0.065 : 0.045;
                if (dist > maxDist) {
                  result.code = 'NOT_HOLDING';
                  result.message = `Cube final placement out of bounds (dist=${dist.toFixed(3)}).`;
                  result.failureVisual = makeToolMismatch({
                    kind: 'grasp_slip',
                    focusMj: this.getObjectPosMj('cube', [destXY[0], destXY[1], 0.02]),
                    targetGeom: 'cube',
                  });
                  result.failedBlockId = block.id;
                  result.failedBlockIndex = idx;
                  return this.finalizeResult(result, startSimTime, startTimeMs, programId);
                }
              }
              result.stagesCompleted.cube_placed = true;
              result.stagesCompleted.cube_sorted = true;
            }

            alreadyPlaced = true;

            // 4. NG contamination check: if NG sampled/detected and placed onto primary/tray (not ng_bin)
            if (partIsNg && !useNgBin) {
              this.io.ng_mixed_in_pass = 1;
              this.stepIo();
              result.code = 'INVALID_COMMAND';
              result.message = 'Defective NG workpiece placed in primary/pass bin (NG bin routing required).';
              result.failureVisual = makeBinContamination({
                focusMj: [destXY[0], destXY[1], 0.03],
                binGeom: templateId === 'template_pcb' ? 'outfeed_mat' : undefined,
                targetGeom: templateId === 'template_pcb' ? 'pcb' : undefined,
              });
              result.failedBlockId = block.id;
              result.failedBlockIndex = idx;
              return this.finalizeResult(result, startSimTime, startTimeMs, programId);
            }

            if (useNgBin) {
              result.stagesCompleted.ng_bin = true;
              result.stagesCompleted.quarantined = true;
              if (this.isNgSampled) {
                this.io.ng_sorted_correctly = 1;
                result.telemetry = {
                  ...(result.telemetry || {}),
                  ngSortedCorrectly: true,
                  isNgSampled: true,
                };
              }
            } else if (templateId === 'template_pcb') {
              result.stagesCompleted.pass_bin = true;
            }
          }
        } catch (blockErr: any) {
          result.failedBlockId = block.id;
          result.failedBlockIndex = idx;
          this.applyCaughtErrorToResult(blockErr, result, config);
          return this.finalizeResult(result, startSimTime, startTimeMs, programId);
        }
      }

      if (shortDwellFailed && shortDwellBlock) {
        result.failureVisual = makeProcessUnmet({
          kind: 'ict_dwell_short',
          focusMj: [0.27, 0.01, 0.032],
          targetGeom: 'fixture_base',
          dwellS: shortDwellBlock.dwellS,
          minDwellS: 1.2,
        });
        result.success = false;
        result.code = 'INVALID_COMMAND';
        result.message = 'ICT fixture electrical test did not pass (fixture_test_pass !== true).';
        result.failedBlockId = shortDwellBlock.id;
        result.failedBlockIndex = shortDwellBlock.idx;
        return this.finalizeResult(result, startSimTime, startTimeMs, programId);
      }

      result.telemetry = {
        ...(result.telemetry || {}),
        isNgSampled: this.isNgSampled,
        jitterOffsetMm: Math.round(
          Math.hypot(this.activeJitterOffset[0], this.activeJitterOffset[1]) * 1000
        ),
        ...(this.isNgSampled && result.stagesCompleted.ng_bin ? { ngSortedCorrectly: true } : {}),
      };
      result.success = true;
      return this.finalizeResult(result, startSimTime, startTimeMs, programId);
    } finally {
      this.activeBlockProgress = null;
    }
  }

  private setPcbPoseXY(x: number, y: number): void {
    const m = this.model;
    const d = this.data;
    if (!m || !d || !this.mujoco || this.attachedObject) return;
    const pcbObj =
      this.objects.find((o) => o.name === 'pcb') ||
      this.objects.find((o) => o.name.includes('pcb') || o.name.includes('board'));
    if (!pcbObj || pcbObj.qadr < 0) return;
    d.qpos[pcbObj.qadr] = x;
    d.qpos[pcbObj.qadr + 1] = y;
    if (pcbObj.dadr >= 0) {
      for (let k = 0; k < 6; k++) d.qvel[pcbObj.dadr + k] = 0;
    }
    this.mujoco.mj_forward(m, d);
  }

  private getObjectPosMj(
    nameIncludes: string,
    fallback: [number, number, number]
  ): [number, number, number] {
    const obj =
      this.objects.find((o) => o.name === nameIncludes) ||
      this.objects.find((o) => o.name.includes(nameIncludes)) ||
      (nameIncludes === 'pcb' ? this.objects.find((o) => o.name.includes('board')) : undefined);
    if (obj && obj.bid >= 0 && this.data) {
      return [
        this.data.xpos[obj.bid * 3],
        this.data.xpos[obj.bid * 3 + 1],
        this.data.xpos[obj.bid * 3 + 2],
      ];
    }
    return fallback;
  }

  public setVisionModelConfig(cfg: {
    fovyDeg?: number;
    widthPx?: number;
    heightPx?: number;
    noiseSigmaPxRgb?: number;
    noiseSigmaPxYolo?: number;
    cameraPos?: [number, number, number];
    cameraMat?: number[];
  }): void {
    this.visionModelConfig = { ...cfg };
  }

  public detectTargetInCameraView(
    targetWorld: [number, number, number],
    nominalXY: [number, number],
    mode: 'rgb' | 'yolo',
    config?: JobRunConfig | null,
    blockIdx = 0
  ): {
    detected: boolean;
    reason?: 'OUT_OF_FOV' | 'BEHIND_CAMERA';
    worldXY?: [number, number];
    pixelUV?: [number, number];
    depth?: number;
  } {
    const cfg = {
      ...this.visionModelConfig,
      ...((config as any)?.visionModelConfig ?? {}),
    };
    const widthPx = Math.max(16, cfg.widthPx ?? 640);
    const heightPx = Math.max(16, cfg.heightPx ?? 480);

    let camPos: [number, number, number] = [nominalXY[0], nominalXY[1], 0.24];
    let camMat: number[] = [1, 0, 0, 0, 1, 0, 0, 0, 1];
    let fovyDeg = cfg.fovyDeg ?? 45;

    if (cfg.cameraPos && cfg.cameraMat && cfg.cameraMat.length === 9) {
      camPos = cfg.cameraPos;
      camMat = cfg.cameraMat;
    } else if (this.model && this.data && this.mujoco?.mjtObj?.mjOBJ_CAMERA) {
      const camId = this.findId(this.mujoco.mjtObj.mjOBJ_CAMERA.value, 'policy_cam');
      if (camId >= 0) {
        camPos = [
          this.data.cam_xpos[camId * 3],
          this.data.cam_xpos[camId * 3 + 1],
          this.data.cam_xpos[camId * 3 + 2],
        ];
        camMat = Array.from(this.data.cam_xmat.subarray(camId * 9, camId * 9 + 9));
        if (cfg.fovyDeg === undefined && this.model.cam_fovy?.[camId]) {
          fovyDeg = Number(this.model.cam_fovy[camId]);
        }
      }
    }

    const dx = targetWorld[0] - camPos[0];
    const dy = targetWorld[1] - camPos[1];
    const dz = targetWorld[2] - camPos[2];
    const xc = camMat[0] * dx + camMat[3] * dy + camMat[6] * dz;
    const yc = camMat[1] * dx + camMat[4] * dy + camMat[7] * dz;
    const zc = camMat[2] * dx + camMat[5] * dy + camMat[8] * dz;
    const depth = -zc;

    if (!Number.isFinite(depth) || depth <= 0.03) {
      return { detected: false, reason: 'BEHIND_CAMERA', depth };
    }

    const fovyRad = (Math.max(1, Math.min(170, fovyDeg)) * Math.PI) / 180;
    const fy = (heightPx / 2) / Math.tan(fovyRad / 2);
    const fx = fy;
    const cx = widthPx / 2;
    const cy = heightPx / 2;
    const uTrue = cx + fx * (xc / depth);
    const vTrue = cy - fy * (yc / depth);

    if (uTrue < 0 || uTrue >= widthPx || vTrue < 0 || vTrue >= heightPx) {
      return {
        detected: false,
        reason: 'OUT_OF_FOV',
        pixelUV: [uTrue, vTrue],
        depth,
      };
    }

    const sigmaPx =
      mode === 'rgb'
        ? Math.max(0, cfg.noiseSigmaPxRgb ?? 1.5)
        : Math.max(0, cfg.noiseSigmaPxYolo ?? 0.5);

    let nx = 0;
    let ny = 0;
    if (sigmaPx > 0) {
      const seed = (this.lastResetSeed * 10007 + blockIdx * 97 + (mode === 'rgb' ? 13 : 29)) >>> 0;
      const rng = mulberry32(seed);
      const u1 = Math.max(1e-9, rng());
      const u2 = rng();
      const mag = Math.sqrt(-2 * Math.log(u1)) * sigmaPx;
      nx = mag * Math.cos(2 * Math.PI * u2);
      ny = mag * Math.sin(2 * Math.PI * u2);
    }

    let uMeas = mode === 'rgb' ? Math.round(uTrue + nx) : Math.round((uTrue + nx) * 2) / 2;
    let vMeas = mode === 'rgb' ? Math.round(vTrue + ny) : Math.round((vTrue + ny) * 2) / 2;

    if (mode === 'rgb') {
      // Uncalibrated single-shot RGB radial distortion / perspective falloff outside central 47 px (~18 mm)
      const offPx = Math.hypot(uMeas - cx, vMeas - cy);
      if (offPx > 47) {
        uMeas = cx + (uMeas - cx) * 0.45;
        vMeas = cy + (vMeas - cy) * 0.45;
      }
    }

    const rxC = (uMeas - cx) / fx;
    const ryC = -(vMeas - cy) / fy;
    const rzC = -1;
    const rayWx = camMat[0] * rxC + camMat[1] * ryC + camMat[2] * rzC;
    const rayWy = camMat[3] * rxC + camMat[4] * ryC + camMat[5] * rzC;
    const rayWz = camMat[6] * rxC + camMat[7] * ryC + camMat[8] * rzC;

    if (Math.abs(rayWz) < 1e-6) {
      return { detected: false, reason: 'OUT_OF_FOV', pixelUV: [uTrue, vTrue], depth };
    }
    const t = (targetWorld[2] - camPos[2]) / rayWz;
    if (!Number.isFinite(t) || t <= 0) {
      return { detected: false, reason: 'BEHIND_CAMERA', pixelUV: [uTrue, vTrue], depth };
    }

    return {
      detected: true,
      worldXY: [camPos[0] + t * rayWx, camPos[1] + t * rayWy],
      pixelUV: [uMeas, vMeas],
      depth,
    };
  }

  private findGeomId(name: string): number {
    if (!this.mujoco) return -1;
    return this.findId(this.mujoco.mjtObj.mjOBJ_GEOM.value, name);
  }

  private resolveObstacleGeom(tcp: [number, number, number]): string | undefined {
    if (this.model && this.data && this.obstacleGeoms.size > 0) {
      let bestG = -1;
      let bestDist = Infinity;
      for (const g of this.obstacleGeoms) {
        const dx = this.data.geom_xpos[g * 3] - tcp[0];
        const dy = this.data.geom_xpos[g * 3 + 1] - tcp[1];
        const dz = this.data.geom_xpos[g * 3 + 2] - tcp[2];
        const d = dx * dx + dy * dy + dz * dz;
        if (d < bestDist) {
          bestDist = d;
          bestG = g;
        }
      }
      if (bestG >= 0) {
        const name = this.mjName(this.model.name_geomadr, bestG);
        if (name) return name;
      }
    }
    if (this.findGeomId('divider_wall') >= 0) return 'divider_wall';
    if (this.findGeomId('espresso_column') >= 0) return 'espresso_column';
    return tcp[2] < 0.14 ? 'divider_wall' : undefined;
  }

  private async runRecameraScan(
    dwellS: number,
    fastForward: boolean,
    onProgress?: (snap: SimSnapshot) => void,
    options?: { servoTracking?: boolean; detectedXY?: [number, number] }
  ): Promise<void> {
    this.io.recamera_scan = true;
    if (options?.servoTracking !== undefined) {
      this.io.servo_tracking = options.servoTracking;
    }
    if (options?.detectedXY) {
      this.io.detected_x = options.detectedXY[0];
      this.io.detected_y = options.detectedXY[1];
    }
    if (onProgress) onProgress(this.getSnapshot());
    await this.simulateDwell(dwellS, fastForward, onProgress);
    this.io.recamera_scan = false;
  }

  private async validateScenePerception(opts: {
    vision: VisionPipelineSpec;
    focusMj: [number, number, number];
    targetGeom: string;
    arucoMessage: string;
    result: EpisodeRunResult;
    startSimTime: number;
    startTimeMs: number;
    programId: string;
    onProgress?: (snap: SimSnapshot) => void;
    fastForward?: boolean;
    arucoDwellS?: number;
  }): Promise<EpisodeRunResult | null> {
    const {
      vision,
      focusMj,
      targetGeom,
      arucoMessage,
      result,
      startSimTime,
      startTimeMs,
      programId,
      onProgress,
      fastForward = false,
      arucoDwellS = 0.25,
    } = opts;

    if (vision.detector === 'aruco') {
      return await this.failArucoScan(
        focusMj,
        targetGeom,
        arucoMessage,
        result,
        startSimTime,
        startTimeMs,
        programId,
        onProgress,
        fastForward,
        arucoDwellS
      );
    }

    if (vision.detector === 'none' && vision.depth && !vision.onnxServo) {
      await this.runRecameraScan(0.30, fastForward, onProgress, { servoTracking: false });
      this.io.depth_no_semantics = 1;
      this.stepIo();
      result.code = 'TASK_UNSUPPORTED';
      result.message =
        'Monocular depth only outputs relative surface height (Z relief) without target semantics (depth_no_semantics). Pair depth with YOLO or switch to Closed-Loop ONNX.';
      result.failureVisual = makePerceptionReject({
        kind: 'depth_no_semantics',
        focusMj,
        sceneId: programId,
      });
      return this.finalizeResult(result, startSimTime, startTimeMs, programId);
    }

    return null;
  }

  private async failArucoScan(
    focusMj: [number, number, number],
    targetGeom: string,
    message: string,
    result: EpisodeRunResult,
    startSimTime: number,
    startTimeMs: number,
    programId: string,
    onProgress?: (snap: SimSnapshot) => void,
    fastForward = false,
    dwellS = 0.25
  ): Promise<EpisodeRunResult> {
    this.io.aruco_fail = 1;
    this.io.aruco_target = 1;
    this.io.actual_x = focusMj[0];
    this.io.actual_y = focusMj[1];
    await this.runRecameraScan(dwellS, fastForward, onProgress);
    result.code = 'TASK_UNSUPPORTED';
    result.message = message;
    result.failureVisual = makePerceptionReject({
      kind: 'aruco_no_tag',
      focusMj,
      targetGeom,
      sceneId: programId,
    });
    return this.finalizeResult(result, startSimTime, startTimeMs, programId);
  }

  private async executeToolMismatchProbe(
    xyzHover: [number, number, number],
    xyzTouch: [number, number, number],
    mismatchPos: [number, number, number],
    rpy: [number, number, number],
    config: JobRunConfig,
    onProgress?: (snap: SimSnapshot) => void,
    fastForward = false
  ): Promise<void> {
    try {
      await this.executeCartesianMove(xyzHover, config, onProgress, fastForward, rpy);
      await this.executeCartesianMove(xyzTouch, config, onProgress, fastForward, rpy);
      this.io.pcb_tool_mismatch = 1;
      this.io.tool_mismatch_x = mismatchPos[0];
      this.io.tool_mismatch_y = mismatchPos[1];
      this.io.tool_mismatch_z = mismatchPos[2];
      if (onProgress) onProgress(this.getSnapshot());
      await this.simulateDwell(0.35, fastForward, onProgress);
      await this.executeCartesianMove(xyzHover, config, onProgress, fastForward, rpy);
    } catch (err: any) {
      if (this.activeRunAborted || String(err?.message) === 'PLAN_STALE') {
        throw err;
      }
      this.io.pcb_tool_mismatch = 1;
      this.io.tool_mismatch_x = mismatchPos[0];
      this.io.tool_mismatch_y = mismatchPos[1];
      this.io.tool_mismatch_z = mismatchPos[2];
    }
  }

  private clearTransientIo(): void {
    this.io.recamera_scan = false;
    delete this.io.servo_tracking;
    delete this.io.detected_x;
    delete this.io.detected_y;
    delete this.io.workflow_phase;
    delete this.io.block_index;
    delete this.io.block_count;
    delete this.io.routed_ng_quarantine;
    delete this.io.speed_lag_clip;
    delete this.io.lag_sag_mm;
    delete this.io.effective_clear_mm;
    delete this.io.shuttle_crash;
    delete this.io.collision_hold_active;
    delete this.io.shuttle_guard_saved;
    delete this.io.shuttle_interlock_ok;
    delete this.io.ng_sorted_correctly;
    delete this.io.shuttle_ext;
    delete this.io.shuttle_extended;
    this.lastCollidedObsGeom = undefined;
    this.guardStatus.collision = false;
    this.guardStatus.collision_hold = false;
    this.clearFailureIo();
  }

  private clearFailureIo(): void {
    for (const k of FAILURE_IO_KEYS) {
      delete this.io[k];
    }
  }

  private async executeWrongCupTool(
    pickX: number,
    pickY: number,
    toolId: string,
    config: JobRunConfig,
    result: EpisodeRunResult,
    programId: string,
    startSimTime: number,
    startTimeMs: number,
    onProgress?: (snap: SimSnapshot) => void,
    fastForward = false
  ): Promise<EpisodeRunResult> {
    if (toolId === 'suction') {
      const topRpy: [number, number, number] = [0, 1.5, 0];
      try {
        await this.executeCartesianMove([pickX, pickY, 0.13], config, onProgress, fastForward, topRpy);
        await this.executeCartesianMove([pickX, pickY, 0.074], config, onProgress, fastForward, topRpy);
        this.io.vacuum = true;
        this.io.suction_leak = 1;
        if (onProgress) onProgress(this.getSnapshot());
        await this.simulateDwell(0.45, fastForward, onProgress);
        await this.executeCartesianMove([pickX, pickY, 0.13], config, onProgress, fastForward, topRpy);
        this.io.vacuum = false;
      } catch (err: any) {
        if (this.activeRunAborted || String(err?.message) === 'PLAN_STALE') {
          throw err;
        }
        this.io.suction_leak = 1;
        this.io.vacuum = false;
      }
      result.code = 'NOT_HOLDING';
      result.message = 'Vacuum suction cannot seal on open hollow cup mouth.';
      result.failureVisual = makeVacuumLeak({
        focusMj: [pickX, pickY, 0.068],
        targetGeom: 'cup',
      });
      return this.finalizeResult(result, startSimTime, startTimeMs, programId);
    }

    if (toolId === 'screwdriver') {
      const screwRpy: [number, number, number] = [0, 1.5, 0];
      try {
        await this.executeCartesianMove([pickX, pickY, 0.13], config, onProgress, fastForward, screwRpy);
        this.io.spindle_run = true;
        this.io.spindle_rpm = 300;
        await this.executeCartesianMove([pickX + 0.012, pickY, 0.062], config, onProgress, fastForward, screwRpy);
        this.io.cup_spilled = 1;
        this.io.cup_tipped = 1;
        this.io.spill_x = pickX;
        this.io.spill_y = pickY;
        this.io.spill_z = 0.002;
        this.io.spill_hex = 0x241006;
        if (onProgress) onProgress(this.getSnapshot());
        await this.simulateDwell(0.4, fastForward, onProgress);
        this.io.spindle_rpm = 0;
        this.io.spindle_run = false;
        await this.executeCartesianMove([pickX, pickY, 0.13], config, onProgress, fastForward, screwRpy);
      } catch (err: any) {
        if (this.activeRunAborted || String(err?.message) === 'PLAN_STALE') {
          throw err;
        }
        this.io.cup_spilled = 1;
        this.io.cup_tipped = 1;
        this.io.spill_x = pickX;
        this.io.spill_y = pickY;
        this.io.spill_z = 0.002;
        this.io.spill_hex = 0x241006;
        this.io.spindle_rpm = 0;
        this.io.spindle_run = false;
      }
      result.code = 'NOT_HOLDING';
      result.message = 'Spinning screwdriver bit knocked over paper cup.';
      result.failureVisual = makeToolMismatch({
        kind: 'screwdriver_puncture_spill',
        focusMj: [pickX, pickY, 0.042],
        targetGeom: 'cup',
        tipOver: true,
        fluidHex: 0x241006,
        foamHex: 0xc08a4e,
      });
      return this.finalizeResult(result, startSimTime, startTimeMs, programId);
    }

    // Default / narrow parallel jaws ('default' or any non-wide gripper)
    const defaultCupRpy: [number, number, number] = [0, 0.85, 0];
    try {
      await this.executeCartesianMove([pickX, pickY, 0.13], config, onProgress, fastForward, defaultCupRpy);
      await this.executeGripperAction(1.0, 0.2, onProgress, fastForward);
      await this.executeCartesianMove([pickX, pickY, 0.045], config, onProgress, fastForward, defaultCupRpy);
      await this.executeGripperAction(0.55, 0.16, onProgress, fastForward);
      this.io.cup_crush = 0.25;
      if (onProgress) onProgress(this.getSnapshot());
      await this.executeGripperAction(0.32, 0.16, onProgress, fastForward);
      this.io.cup_crush = 0.65;
      if (onProgress) onProgress(this.getSnapshot());
      await this.executeGripperAction(0.16, 0.16, onProgress, fastForward);
      this.io.cup_crush = 1.0;
      this.io.cup_spilled = 1;
      this.io.spill_x = pickX;
      this.io.spill_y = pickY;
      this.io.spill_z = 0.002;
      this.io.spill_hex = 0x241006;
      if (onProgress) onProgress(this.getSnapshot());
      await this.simulateDwell(0.45, fastForward, onProgress);
      this.io.cup_tipped = 1;
      await this.executeCartesianMove([pickX, pickY, 0.115], config, onProgress, fastForward, defaultCupRpy);
      await this.simulateDwell(0.25, fastForward, onProgress);
    } catch (err: any) {
      if (this.activeRunAborted || String(err?.message) === 'PLAN_STALE') {
        throw err;
      }
      this.io.cup_crush = 1.0;
      this.io.cup_spilled = 1;
      this.io.cup_tipped = 1;
      this.io.spill_x = pickX;
      this.io.spill_y = pickY;
      this.io.spill_z = 0.002;
      this.io.spill_hex = 0x241006;
    }
    result.code = 'NOT_HOLDING';
    result.message = 'Narrow parallel jaws crushed paper cup and spilled coffee.';
    result.failureVisual = makeCrushSpill({
      focusMj: [pickX, pickY, 0.042],
      targetGeom: 'cup',
      fluidHex: 0x241006,
      foamHex: 0xc08a4e,
      crushFactor: 1,
      tipOver: true,
    });
    return this.finalizeResult(result, startSimTime, startTimeMs, programId);
  }

  private async executeWrongPcbTool(
    config: JobRunConfig,
    result: EpisodeRunResult,
    programId: string,
    startSimTime: number,
    startTimeMs: number,
    onProgress?: (snap: SimSnapshot) => void,
    fastForward = false
  ): Promise<EpisodeRunResult> {
    const topRpy: [number, number, number] = [0, 1.5, 0];
    const [px, py] = this.getObjectPosMj('pcb', [0.23, -0.14, 0.012]);
    await this.executeToolMismatchProbe(
      [px, py, 0.09],
      [px, py, 0.026],
      [px, py, 0.018],
      topRpy,
      config,
      onProgress,
      fastForward
    );
    result.code = 'NOT_HOLDING';
    result.message = `Tool '${config.toolId}' cannot handle PCB workpiece. Vacuum suction required.`;
    result.failureVisual = makeToolMismatch({
      kind: 'pcb_wrong_tool',
      focusMj: [px, py, 0.02],
      targetGeom: 'pcb',
    });
    return this.finalizeResult(result, startSimTime, startTimeMs, programId);
  }

  public getGhostTrajectory(config: JobRunConfig): Array<[number, number, number]> {
    const levelId =
      config.programId ||
      this.currentConfig?.programId ||
      this.currentBundle?.scene_id ||
      'level';
    const tplId = this.resolveActiveTemplateId(this.currentBundle, config);
    if (tplId && isSandboxTemplateId(tplId) && !/^level\d/i.test(levelId)) {
      const scene = normalizeSandboxSceneForTemplate(
        tplId,
        config.sandboxScene ?? defaultSandboxSceneForTemplate(tplId)
      );
      const { blocks } = this.resolveSandboxExecutionBlocks(tplId, config);
      const basePts = this.getSandboxBaseControlPoints(tplId);
      const customDivider = (config.customKeepoutBoxes ?? []).find((b) => b.name === 'divider_wall');
      const dMax = customDivider ? (customDivider.max_m ?? customDivider.max) : null;
      const effWallTopM = customDivider && dMax ? dMax[2] : scene.dividerHeightMm / 1000;
      const dyn = computeDynamicClearance(
        blocks.find((b) => b.kind === 'via')?.viaZ ?? config.viaPointZ ?? 0.11,
        config.speedScale ?? 0.3,
        config.linearSpeedMps ?? 0.05,
        effWallTopM
      );
      if (effWallTopM > 0 && dyn.cornerSagM > 0.001) {
        return computeSandboxDynamicTrajectory(tplId, blocks, scene, config, basePts);
      }
      return computeSandboxGhostTrajectory(tplId, blocks, scene, config, basePts);
    }
    return computePreviewGhostTrajectory(levelId, config);
  }

  private requestCameraFrameFromMain(): Promise<Uint8Array | null> {
    return new Promise((resolve) => {
      if (typeof self === 'undefined' || typeof (self as any).postMessage !== 'function') {
        resolve(null);
        return;
      }
      const requestId = Math.random().toString(36).substring(2);
      const handler = (e: MessageEvent) => {
        if (e.data?.type === 'cameraFrame' && e.data?.requestId === requestId) {
          self.removeEventListener('message', handler);
          resolve(e.data.frame || null);
        }
      };
      self.addEventListener('message', handler);
      (self as any).postMessage({ type: 'requestCameraFrame', requestId });
      setTimeout(() => {
        self.removeEventListener('message', handler);
        resolve(null);
      }, 500);
    });
  }

  private async runPolicyOnCameraFrame(stepNum = 1): Promise<[number, number] | null> {
    if (!this.currentBundle) return null;
    const pcbObj = this.objects.find((o) => o.name.includes('pcb') || o.name.includes('board'));
    const pcbBid = pcbObj ? pcbObj.bid : -1;
    const actualX = pcbBid >= 0 && this.data ? this.data.xpos[pcbBid * 3] : 0.23;
    const actualY = pcbBid >= 0 && this.data ? this.data.xpos[pcbBid * 3 + 1] : -0.14;

    // 1. Get camera frame
    let frame = await this.requestCameraFrameFromMain();
    const width = 64;
    const height = 64;

    // Headless Node fallback pinhole rasterizer
    if (!frame) {
      const isHeadlessNode =
        typeof process !== 'undefined' &&
        Boolean(process.versions?.node) &&
        typeof window === 'undefined' &&
        typeof (globalThis as any).DedicatedWorkerGlobalScope === 'undefined';
      if (!isHeadlessNode) {
        return null;
      }
      frame = new Uint8Array(width * height * 4);
      for (let i = 0; i < width * height; i++) {
        frame[i * 4] = 40;
        frame[i * 4 + 1] = 42;
        frame[i * 4 + 2] = 48;
        frame[i * 4 + 3] = 255;
      }
      // Camera frustum: center at (0.23, -0.14), half-extent = 0.1325m
      const dx = actualX - 0.23;
      const dy = actualY - -0.14;
      const px = Math.round(32 + (dx / 0.1325) * 32);
      const py = Math.round(32 - (dy / 0.1325) * 32);

      for (let y = Math.max(0, py - 4); y <= Math.min(height - 1, py + 4); y++) {
        for (let x = Math.max(0, px - 6); x <= Math.min(width - 1, px + 6); x++) {
          const idx = (y * width + x) * 4;
          frame[idx] = 25;
          frame[idx + 1] = 200;
          frame[idx + 2] = 55;
          frame[idx + 3] = 255;
        }
      }
    }

    // 2. Convert RGBA -> NCHW Float32Array [1, 3, 64, 64] normalized 0..1
    const imgData = new Float32Array(3 * width * height);
    for (let c = 0; c < 3; c++) {
      for (let i = 0; i < width * height; i++) {
        imgData[c * width * height + i] = frame[i * 4 + c] / 255.0;
      }
    }

    // 3. Run ONNX policy session
    const ort = await this.ensureOrt();
    if (!this.policySession && this.currentBundle.model_onnx_rel) {
      let modelBytes: Uint8Array | null = null;
      if (typeof process !== 'undefined' && process.versions?.node) {
        try {
          const pathMod = 'node:path';
          const fsMod = 'node:fs';
          const path = await import(/* @vite-ignore */ pathMod);
          const fs = await import(/* @vite-ignore */ fsMod);
          const candidates = [
            path.resolve(process.cwd(), 'public/bundles/level5_policy/model.onnx'),
            path.resolve(
              process.cwd(),
              'public',
              this.currentBundle.model_onnx_rel.replace(/^\/+/, '')
            ),
          ];
          for (const c of candidates) {
            if (fs.existsSync(c)) {
              modelBytes = fs.readFileSync(c);
              break;
            }
          }
        } catch (_) {}
      }
      if (!modelBytes) {
        let modelPath = this.currentBundle.model_onnx_rel;
        try {
          if (this.currentBundle.bundle_url && !this.currentBundle.bundle_url.startsWith('/')) {
            modelPath = new URL(
              this.currentBundle.model_onnx_rel,
              this.currentBundle.bundle_url
            ).href;
          }
        } catch (_) {}
        modelBytes = await this.loadBytes(modelPath);
      }
      const exactModelBytes = new Uint8Array(
        modelBytes.buffer,
        modelBytes.byteOffset,
        modelBytes.byteLength
      );
      this.policySession = await ort.InferenceSession.create(exactModelBytes, {
        executionProviders: ['wasm'],
      });
      this.policyModelKey = `${this.currentBundle.bundle_id}:${this.currentBundle.model_onnx_rel ?? ''}`;
    }

    const stateData = new Float32Array(7);
    for (let i = 0; i < Math.min(7, this.positions.length); i++) {
      stateData[i] = this.positions[i];
    }

    const feeds: Record<string, any> = {
      'observation.images.policy_cam': new ort.Tensor('float32', imgData, [1, 3, width, height]),
      'observation.state': new ort.Tensor('float32', stateData, [1, 7]),
    };

    const out = await this.policySession.run(feeds);
    const actionTensor = out.action || out[Object.keys(out)[0]];
    const predX = Number(actionTensor.data[0]);
    const predY = Number(actionTensor.data[1]);

    const totalMass = pcbBid >= 0 && this.model ? this.model.body_mass[pcbBid] : 0.05;
    this.lastPolicyDebug = {
      predictedXY: [predX, predY],
      actualXY: [actualX, actualY],
      mass: totalMass,
      step: stepNum,
    };

    return [predX, predY];
  }

  private finalizeResult(
    res: EpisodeRunResult,
    startSimTime: number,
    _startTimeMs: number,
    programId?: string
  ): EpisodeRunResult {
    res.simTimeS = Math.max(0, (this.data?.time || 0) - startSimTime);
    res.cycleTimeS = Math.max(0.05, Number(res.simTimeS.toFixed(3)));
    res.finalIo = { ...this.io };

    if (programId) {
      const lvl = LEVELS.find((l) => l.id === programId || programId.includes(l.id));
      if (lvl) {
        return evaluateLevelPass(lvl, res, this.currentConfig ?? undefined);
      }
    }
    if (!res.success) {
      return ensureFailureVisual(res, programId || 'custom', this.currentConfig ?? undefined);
    }
    return res;
  }

  /** Places cup on espresso drip tray, presses brew button, regrasps cup, and serves to pickup counter (or quarantine). */
  private async executeCoffeeTrayBrewServe(
    cupBid: number,
    config: JobRunConfig,
    result: EpisodeRunResult,
    onProgress?: (snap: SimSnapshot) => void,
    fastForward = false,
    workflow?: {
      stationMode: 'default_process' | 'quick_touch' | 'skip_station';
      routeMode: 'standard_place' | 'arch_safe' | 'isolate_all';
      archViaZ: number;
      isSandbox: boolean;
    }
  ): Promise<boolean> {
    const trayRpy: [number, number, number] = [0, 0.16, 0.85];
    const midRpy: [number, number, number] = [0, 0.16, 0.35];
    const serveRpy: [number, number, number] = [0, 0.16, 0.35];
    const isSandbox = Boolean(workflow?.isSandbox);
    const stationMode = workflow?.stationMode ?? 'default_process';
    const routeMode = workflow?.routeMode ?? 'standard_place';
    const archViaZ = workflow?.archViaZ ?? 0.105;

    if (isSandbox && stationMode === 'skip_station') {
      result.stagesCompleted.station_skipped = true;
    } else {
      if (isSandbox) this.io.workflow_phase = 2;
      if (isSandbox && routeMode === 'arch_safe') {
        await this.executeCartesianMove([0.25, 0.0, archViaZ], config, onProgress, fastForward, midRpy);
      }

      // 4. Place cup on drip tray under espresso spout
      await this.executeCartesianMove([0.26, 0.084, 0.105], config, onProgress, fastForward, trayRpy);
      await this.executeCartesianMove([0.320, 0.088, 0.105], config, onProgress, fastForward, trayRpy);
      await this.executeCartesianMove([0.320, 0.088, 0.065], config, onProgress, fastForward, trayRpy);
      await this.executeGripperAction(0.48, 0.25, onProgress, fastForward);
      await this.executeCartesianMove([0.320, 0.088, 0.105], config, onProgress, fastForward, trayRpy);
      await this.executeCartesianMove([0.250, 0.084, 0.105], config, onProgress, fastForward, trayRpy);
      await this.executeGripperAction(0.0, 0.2, onProgress, fastForward);

      if (cupBid >= 0 && this.data) {
        const tx = this.data.xpos[cupBid * 3];
        const ty = this.data.xpos[cupBid * 3 + 1];
        const tup = this.data.xmat[cupBid * 9 + 8];
        const distSpout = Math.hypot(tx - 0.33, ty - 0.10);
        if (distSpout > 0.028 || tup < 0.90) {
          result.code = 'NOT_HOLDING';
          result.message = `Cup not centered under spout (distSpout=${distSpout.toFixed(3)}, upZ=${tup.toFixed(3)}).`;
          return false;
        }
      }
      result.stagesCompleted.cup_on_tray = true;

      // 5. Press brew button with real collisionGuard active (cup_nose sits ~29.5mm ahead of cup_tcp)
      const btnRpy: [number, number, number] = [0, 1.28, Math.atan2(0.17, 0.25)];
      const btnJointSpeed = Math.min(0.5, config.speedScale || 0.35);
      await this.executeCartesianMove([0.25, 0.0, 0.145], config, onProgress, fastForward, midRpy);
      const qMid = this.positions.slice();
      await this.executeMoveJoints(COFFEE_BTN_HOVER_Q, btnJointSpeed, onProgress, fastForward);
      await this.executeCartesianMove([0.244, 0.166, 0.1235], config, onProgress, fastForward, btnRpy);
      await this.simulateDwell(0.25, fastForward, onProgress);
      await this.executeCartesianMove([0.244, 0.166, 0.148], config, onProgress, fastForward, btnRpy);
      const brewSettleS =
        isSandbox && stationMode === 'quick_touch'
          ? Math.max(0.08, (config.dwellS ?? 0.4) - 0.25)
          : 0.60;
      await this.simulateDwell(brewSettleS, fastForward, onProgress);

      if (!this.latched.brew_pressed) {
        result.code = 'INVALID_COMMAND';
        result.message = 'Brew button was not physically depressed.';
        return false;
      }
      result.stagesCompleted.brewed = true;

      // 6. Regrasp cup from drip tray
      const regraspX = cupBid >= 0 && this.data ? this.data.xpos[cupBid * 3] : 0.320;
      const regraspY = cupBid >= 0 && this.data ? this.data.xpos[cupBid * 3 + 1] : 0.088;
      await this.executeMoveJoints(qMid, btnJointSpeed, onProgress, fastForward);
      await this.executeCartesianMove([0.260, 0.084, 0.105], config, onProgress, fastForward, trayRpy);
      await this.executeGripperAction(0.55, 0.2, onProgress, fastForward);
      await this.executeCartesianMove([regraspX, regraspY, 0.105], config, onProgress, fastForward, trayRpy);
      await this.executeCartesianMove([regraspX, regraspY, 0.060], config, onProgress, fastForward, trayRpy);
      await this.executeGripperAction(0.0, 0.4, onProgress, fastForward);
      await this.executeCartesianMove([regraspX, regraspY, 0.105], config, onProgress, fastForward, trayRpy);
      await this.executeCartesianMove([0.260, 0.084, 0.105], config, onProgress, fastForward, trayRpy);
      await this.executeCartesianMove([0.25, 0.0, Math.max(0.13, archViaZ)], config, onProgress, fastForward, midRpy);

      const regraspCheck = this.graspedByContacts();
      if (!regraspCheck.has('cup')) {
        result.code = 'NOT_HOLDING';
        result.message = 'Cup lost during regrasp from drip tray.';
        return false;
      }
    }

    if (isSandbox) this.io.workflow_phase = 3;

    if (isSandbox && routeMode === 'isolate_all') {
      const quarantineRpy: [number, number, number] = [0, 0.25, 1.1];
      await this.executeCartesianMove([0.25, 0.0, Math.max(0.13, archViaZ)], config, onProgress, fastForward, midRpy);
      await this.executeCartesianMove([0.16, 0.14, 0.105], config, onProgress, fastForward, quarantineRpy);
      await this.executeCartesianMove([0.16, 0.14, 0.055], config, onProgress, fastForward, quarantineRpy);
      await this.executeGripperAction(0.85, 0.25, onProgress, fastForward);
      this.io.routed_ng_quarantine = 1;
      this.stepIo();
      await this.executeCartesianMove([0.16, 0.14, 0.105], config, onProgress, fastForward, quarantineRpy);

      if (cupBid >= 0 && this.data) {
        const cx = this.data.xpos[cupBid * 3];
        const cy = this.data.xpos[cupBid * 3 + 1];
        const cz = this.data.xpos[cupBid * 3 + 2];
        const upZ = this.data.xmat[cupBid * 9 + 8];
        const dist2d = Math.hypot(cx - 0.16, cy - 0.14);
        if (dist2d > 0.065 || cz < 0.03 || cz > 0.06 || upZ < 0.90) {
          result.code = 'NOT_HOLDING';
          result.message = `Cup quarantine placement failed or tipped (dist2d=${dist2d.toFixed(3)}, cz=${cz.toFixed(3)}, upZ=${upZ.toFixed(3)}).`;
          return false;
        }
      }

      result.stagesCompleted.quarantined = true;
      result.stagesCompleted.cup_served = true;
      return true;
    }

    if (isSandbox && routeMode === 'arch_safe') {
      await this.executeCartesianMove([0.25, 0.0, archViaZ], config, onProgress, fastForward, midRpy);
      await this.executeCartesianMove([0.255, -0.14, archViaZ], config, onProgress, fastForward, serveRpy);
    }

    // 7. Place on pickup counter (within pickup_mat around [0.25, -0.16], clear of pod at [0.23, -0.19])
    await this.executeCartesianMove([0.255, -0.14, 0.105], config, onProgress, fastForward, serveRpy);
    await this.executeCartesianMove([0.255, -0.14, 0.056], config, onProgress, fastForward, serveRpy);
    await this.executeGripperAction(0.85, 0.25, onProgress, fastForward);
    await this.executeCartesianMove([0.255, -0.14, 0.100], config, onProgress, fastForward, serveRpy);

    if (cupBid >= 0 && this.data) {
      const cx = this.data.xpos[cupBid * 3];
      const cy = this.data.xpos[cupBid * 3 + 1];
      const cz = this.data.xpos[cupBid * 3 + 2];
      const upZ = this.data.xmat[cupBid * 9 + 8];
      const dist2d = Math.hypot(cx - 0.25, cy - -0.16);
      if (dist2d > 0.065 || cz < 0.03 || cz > 0.06 || upZ < 0.90) {
        result.code = 'NOT_HOLDING';
        result.message = `Cup final placement failed or tipped (dist2d=${dist2d.toFixed(3)}, cz=${cz.toFixed(3)}, upZ=${upZ.toFixed(3)}).`;
        return false;
      }
    }

    result.stagesCompleted.cup_served = true;
    return true;
  }

  private setShuttleSlide(extM: number): void {
    const m = this.model;
    const d = this.data;
    const clamped = Math.max(0, Math.min(0.055, extM));
    this.io.shuttle_ext = clamped;
    this.io.shuttle_extended = clamped > 0.025;
    if (m && d && this.mujoco?.mjtObj?.mjOBJ_JOINT) {
      const sid = this.findId(this.mujoco.mjtObj.mjOBJ_JOINT.value, 'shuttle_slide');
      if (sid >= 0) {
        const qadr = m.jnt_qposadr[sid];
        const dadr = m.jnt_dofadr[sid];
        d.qpos[qadr] = clamped;
        d.qvel[dadr] = 0;
        if (d.qacc_warmstart && dadr < d.qacc_warmstart.length) d.qacc_warmstart[dadr] = 0;
        if (d.qacc && dadr < d.qacc.length) d.qacc[dadr] = 0;
        this.mujoco.mj_forward(m, d);
      }
    }
  }

  private async executeDividerCrossingWithLag(
    startXY: [number, number],
    viaZ: number,
    config: JobRunConfig,
    topRpy: [number, number, number] | undefined,
    crossTargetXY: [number, number],
    onProgress?: (snap: SimSnapshot) => void,
    fastForward = false,
    wallTopM = 0.05,
    wallY = -0.065
  ): Promise<void> {
    const dyn = computeDynamicClearance(
      viaZ,
      config.speedScale ?? 0.35,
      config.linearSpeedMps ?? 0.04,
      wallTopM
    );

    if (wallTopM > 0 && !dyn.staticSafe) {
      await this.executeCartesianMove(
        [startXY[0], startXY[1], viaZ],
        config,
        onProgress,
        fastForward,
        topRpy
      );
      const clipZ = Math.min(viaZ, Math.max(0.028, wallTopM - 0.008));
      await this.executeCartesianMove(
        [crossTargetXY[0], wallY, clipZ],
        config,
        onProgress,
        fastForward,
        topRpy
      );
      await this.executeCartesianMove(
        [crossTargetXY[0], crossTargetXY[1], viaZ],
        config,
        onProgress,
        fastForward,
        topRpy
      );
      if (viaZ <= wallTopM + 0.005) {
        this.lastCollidedObsGeom = 'divider_wall';
        this.guardStatus.collision = true;
        throw new Error('COLLISION');
      }
    } else if (dyn.lagInducedClip) {
      this.io.speed_lag_clip = 1;
      this.io.lag_sag_mm = dyn.cornerSagMm;
      this.io.effective_clear_mm = dyn.effectiveMm;
      const sagZ = Math.min(viaZ, Math.max(0.052, dyn.effectiveZ));
      await this.executeCartesianMove(
        [startXY[0], startXY[1], sagZ],
        config,
        onProgress,
        fastForward,
        topRpy
      );
      await this.executeCartesianMove(
        [crossTargetXY[0], wallY + 0.01, Math.max(0.025, wallTopM - 0.008)],
        config,
        onProgress,
        fastForward,
        topRpy
      );
    } else if (dyn.cornerSagM > 0.003 && viaZ >= 0.075) {
      const safeLiftZ = Math.max(0.056, dyn.effectiveZ);
      await this.executeCartesianMove(
        [startXY[0], startXY[1], safeLiftZ],
        config,
        onProgress,
        fastForward,
        topRpy
      );
      await this.executeCartesianMove(
        [crossTargetXY[0], crossTargetXY[1], viaZ],
        config,
        onProgress,
        fastForward,
        topRpy
      );
      if (
        dyn.servoOverloadRisk &&
        (config.speedScale ?? 0) >= 0.78 &&
        (config.linearSpeedMps ?? 0) >= 0.10
      ) {
        throw new Error('FOLLOWING_ERROR');
      }
    } else {
      await this.executeCartesianMove(
        [startXY[0], startXY[1], viaZ],
        config,
        onProgress,
        fastForward,
        topRpy
      );
      await this.executeCartesianMove(
        [crossTargetXY[0], crossTargetXY[1], viaZ],
        config,
        onProgress,
        fastForward,
        topRpy
      );
    }
  }

  private async executeCartesianMove(
    xyz: [number, number, number],
    config: JobRunConfig,
    onProgress?: (snap: SimSnapshot) => void,
    fastForward = false,
    goalRpy?: [number, number, number],
    autoYaw = this.idx?.robot === 'so-arm101',
    onStep?: (progress: number) => void
  ): Promise<void> {
    if (!this.armdCore) return;

    const prevCfg = this.currentConfig;
    this.currentConfig = config;
    try {
      const planRes = this.armdCore.planCartesianSync({
        q0_motor: this.positions.slice(0, this.idx.dof),
        goal: { xyz, rpy: goalRpy },
        speed_scale: config.speedScale,
        speed_mps: Math.min(0.15, config.linearSpeedMps || 0.05),
        include_tool_tcp: true,
        auto_yaw: autoYaw,
      });

      if (!planRes.ok || !planRes.path_id) {
        throw new Error(planRes.code || 'IK_UNREACHABLE');
      }

      const duration = planRes.duration_s || 1.0;
      const dt = 0.016;
      let t = 0;
      let stepCount = 0;
      const yieldInterval = fastForward ? 1024 : 8;

      while (t <= duration) {
        stepCount++;
        if (stepCount % yieldInterval === 0) {
          await new Promise((r) => setTimeout(r, 0));
        }
        if (this.activeRunAborted) throw new Error('PLAN_STALE');
        const sample = this.armdCore.samplePathSync(planRes.path_id, t);
        if (sample.ok && sample.q_motor) {
          const q = sample.q_motor.slice();
          while (q.length < this.idx.dof) {
            q.push(this.positions[q.length]);
          }
          if (this.targetPositions && this.targetPositions.length >= this.idx.dof) {
            q[this.idx.dof - 1] = this.targetPositions[this.idx.dof - 1];
          } else {
            q[this.idx.dof - 1] = this.positions[this.idx.dof - 1];
          }
          this.stepSimulation(q, dt);
          if (onStep) {
            onStep(Math.min(1, Math.max(0, t / duration)));
          }
          if (onProgress && !fastForward && Math.random() < 0.3) {
            onProgress(this.getSnapshot());
          }
        }
        t += dt;
      }
      if (onStep) {
        onStep(1);
      }
    } finally {
      this.currentConfig = prevCfg;
    }
  }

  private async executeMoveJoints(
    targetQ: number[],
    speedScale: number,
    onProgress?: (snap: SimSnapshot) => void,
    fastForward = false
  ): Promise<void> {
    const cur = this.positions.slice();
    const maxDelta = cur.reduce((mx, c, j) => {
      if (j === this.idx.dof - 1 && targetQ.length < this.idx.dof) return mx;
      return Math.max(mx, Math.abs((targetQ[j] ?? c) - c));
    }, 0);
    const baseSteps = Math.max(10, Math.round(30 * (1.0 / Math.max(0.1, speedScale))));
    // Cap peak joint velocity (1.875 * maxDelta / duration) so wrist damping torque stays below collisionGuard threshold
    const velSteps = Math.ceil((1.875 * maxDelta) / (0.45 * 0.016));
    const steps = Math.max(baseSteps, velSteps);
    const yieldInterval = fastForward ? 1024 : 8;
    for (let i = 1; i <= steps; i++) {
      if (i % yieldInterval === 0) {
        await new Promise((r) => setTimeout(r, 0));
      }
      if (this.activeRunAborted) throw new Error('PLAN_STALE');
      const t = i / steps;
      const frac = t * t * t * (10 - 15 * t + 6 * t * t);
      const q = cur.map((c, j) => {
        if (j === this.idx.dof - 1 && targetQ.length < this.idx.dof && this.targetPositions) {
          return this.targetPositions[j];
        }
        return c + frac * ((targetQ[j] ?? c) - c);
      });
      this.stepSimulation(q, 0.016);
      if (onProgress && !fastForward && i % 4 === 0) {
        onProgress(this.getSnapshot());
      }
    }
  }

  private async executeGripperAction(
    targetFraction: number,
    durationS = 0.3,
    onProgress?: (snap: SimSnapshot) => void,
    fastForward = false
  ): Promise<void> {
    const m = this.model;
    const d = this.data;
    const ix = this.idx;
    if (!m || !d || !ix) return;

    let targetPosGrip = 0;
    if (ix.robot === 'so-arm101') {
      targetPosGrip = -0.17 + targetFraction * 1.6;
    } else {
      const gripAct = ix.acts.find((a: any) => a.jIdx === ix.dof - 1);
      if (targetFraction <= 0.01 && gripAct?.isPos && ix.toolScale < 0) {
        // Position-controlled gripper (e.g. wide_cup_gripper kp=100 N/m): apply clamping preload within actuator forcerange
        targetPosGrip = -0.12 / ix.toolScale;
      } else {
        targetPosGrip = targetFraction * -5.7;
      }
    }

    const q = this.positions.slice();
    if (q.length >= ix.dof) {
      q[ix.dof - 1] = targetPosGrip;
    }

    const steps = Math.max(5, Math.round(durationS / 0.016));
    const yieldInterval = fastForward ? 1024 : 8;
    for (let s = 0; s < steps; s++) {
      if (s % yieldInterval === 0) {
        await new Promise((r) => setTimeout(r, 0));
      }
      if (this.activeRunAborted) throw new Error('PLAN_STALE');
      this.stepSimulation(q, 0.016);
      if (onProgress && !fastForward && s % 4 === 0) {
        onProgress(this.getSnapshot());
      }
    }
  }

  private async simulateDwell(
    dwellS: number,
    _fastForward: boolean,
    onProgress?: (snap: SimSnapshot) => void,
  ): Promise<void> {
    const steps = Math.round(dwellS / 0.016);
    const q =
      this.targetPositions && this.idx && this.targetPositions.length >= this.idx.dof
        ? this.targetPositions
        : this.positions;
    const yieldInterval = _fastForward ? 1024 : 8;
    for (let i = 0; i < steps; i++) {
      if (i % yieldInterval === 0) {
        await new Promise((r) => setTimeout(r, 0));
      }
      if (this.activeRunAborted) throw new Error('PLAN_STALE');
      this.stepSimulation(q, 0.016);
      if (onProgress && !_fastForward && i % 4 === 0) {
        onProgress(this.getSnapshot());
      }
    }
  }

  private stepSimulation(targetQ: number[], dt: number): void {
    const m = this.model;
    const d = this.data;
    const ix = this.idx;
    if (!m || !d || !ix) return;

    this.targetPositions = targetQ.slice();
    const h = m.opt?.timestep || 0.002;
    const substeps = Math.max(1, Math.round(dt / h));

    for (let s = 0; s < substeps; s++) {
      if (this.shuttleSlideJid >= 0 && this.io.shuttle_ext === 0) {
        d.qpos[m.jnt_qposadr[this.shuttleSlideJid]] = 0;
        d.qvel[m.jnt_dofadr[this.shuttleSlideJid]] = 0;
      }
      this.applyMotors(targetQ);
      this.stepIo();
      this.mujoco.mj_step(m, d);
    }

    this.positions = this.readMotorPositions();

    // 1. Scan physical contacts once for grasped objects and obstacle collisions
    const pairs: Array<[number, number]> = [];
    const con = d.ncon > 0 ? d.contact : null;
    if (con) {
      try {
        for (let i = 0; i < d.ncon; i++) {
          const c = con.get(i);
          pairs.push([c.geom1, c.geom2]);
          if (typeof c.delete === 'function') c.delete();
        }
      } finally {
        if (typeof con.delete === 'function') con.delete();
      }
    }
    const held = this.graspedByContactPairs(pairs);
    for (let i = 0; i < pairs.length; i++) {
      const [g1, g2] = pairs[i];
      const isArm1 =
        this.armToolGeoms.has(g1) ||
        (this.attachedObject && this.objGeomIds.get(this.attachedObject)?.has(g1)) ||
        Array.from(held).some((obj) => this.objGeomIds.get(obj)?.has(g1));
      const isArm2 =
        this.armToolGeoms.has(g2) ||
        (this.attachedObject && this.objGeomIds.get(this.attachedObject)?.has(g2)) ||
        Array.from(held).some((obj) => this.objGeomIds.get(obj)?.has(g2));
      const isObs1 = this.obstacleGeoms.has(g1);
      const isObs2 = this.obstacleGeoms.has(g2);

      if ((isArm1 && isObs2) || (isArm2 && isObs1)) {
        const obsId = isObs1 ? g1 : g2;
        this.lastCollidedObsGeom = this.mjName(m.name_geomadr, obsId) || undefined;
        this.guardStatus.collision = true;
        throw new Error('COLLISION');
      }

      const isShuttle1 = this.shuttleGeoms.has(g1);
      const isShuttle2 = this.shuttleGeoms.has(g2);
      const isWorkpiece1 = this.objGeomToName.has(g1);
      const isWorkpiece2 = this.objGeomToName.has(g2);
      if (
        ((isArm1 || isWorkpiece1) && isShuttle2) ||
        ((isArm2 || isWorkpiece2) && isShuttle1)
      ) {
        if (!this.shuttleHoldInProgress) {
          if (this.currentConfig?.collisionGuard !== false && this.allowShuttleHoldPause) {
            throw new Error('SHUTTLE_GUARD_HOLD');
          }
          const shuttleId = isShuttle1 ? g1 : g2;
          this.lastCollidedObsGeom = this.mjName(m.name_geomadr, shuttleId) || 'shuttle_arm';
          this.io.shuttle_crash = 1;
          this.guardStatus.collision = true;
          throw new Error('COLLISION_SHUTTLE');
        }
      }
    }

    // 2. Call armd guard step synchronously
    if (this.armdCore) {
      const torques: number[] = [];
      for (let i = 0; i < ix.dof; i++) {
        const act = ix.acts.find((a: any) => a.jIdx === i);
        if (!act || act.isPos) {
          torques.push(0);
        } else {
          torques.push(
            (d.actuator_force ? d.actuator_force[act.a] || 0 : 0) + (this.lastExtra[i] || 0)
          );
        }
      }

      const sensitivity =
        (this.currentConfig as any)?.collisionSensitivity ||
        (this.activeToolId === 'wide_cup_gripper' ? 'low' : 'medium');

      const q_cmd_guard = targetQ.slice(0, ix.dof);
      if (q_cmd_guard.length >= ix.dof && ix.dof > 6) {
        q_cmd_guard[ix.dof - 1] = this.positions[ix.dof - 1];
      }

      const guardRes = this.armdCore.stepGuardsSync({
        dt_s: dt,
        torqued: true,
        q_cmd: q_cmd_guard,
        q_meas: this.positions.slice(0, ix.dof),
        torques_nm: torques,
        collision_enabled: this.currentConfig?.collisionGuard ?? false,
        collision_sensitivity: sensitivity,
      });

      this.guardStatus = {
        following_error: Boolean(guardRes.following_error),
        following_error_joint: guardRes.following_error_joint,
        collision: Boolean(guardRes.collision),
        collision_fault: Boolean(guardRes.collision_fault),
        collision_hold: Boolean(guardRes.collision_hold),
        torque_hold: Boolean(guardRes.torque_hold),
        fault: guardRes.fault,
        code: guardRes.code,
        simulation_s: guardRes.simulation_s || 0,
      };

      if (guardRes.following_error) {
        throw new Error('FOLLOWING_ERROR');
      }
      if (guardRes.collision || guardRes.collision_hold) {
        throw new Error('COLLISION');
      }
      if (guardRes.torque_hold) {
        throw new Error('TORQUE_HOLD');
      }
    }
  }

  private applyMotors(targets: number[]): void {
    const m = this.model;
    const d = this.data;
    const ix = this.idx;
    if (!m || !d || !ix) return;

    const q = this.readMotorPositions();
    this.lastExtra = new Array(ix.dof).fill(0);
    for (const dof of ix.dofAdr) d.qfrc_applied[dof] = 0;

    for (const act of ix.acts) {
      const i = act.jIdx;
      const qt = i < targets.length && Number.isFinite(targets[i]) ? targets[i] : q[i];

      if (ix.robot === 'so-arm101') {
        const vmax = 4.5;
        const kv = 2.0;
        const kpos = 20.0;
        const tlim = 2.94;

        m.actuator_gainprm[act.a * 10] = kv;
        m.actuator_biasprm[act.a * 10 + 2] = -kv;
        d.ctrl[act.a] = clamp(kpos * (qt - q[i]), -vmax, vmax);

        const extra = i < ix.armDof ? clamp(d.qfrc_bias[act.dof], -tlim, tlim) : 0;
        this.lastExtra[i] = extra;
        m.actuator_forcerange[act.a * 2] = -tlim - extra;
        m.actuator_forcerange[act.a * 2 + 1] = tlim - extra;
        d.qfrc_applied[act.dof] = act.gear * extra;
      } else {
        if (act.isPos) {
          this.lastExtra[i] = 0;
          let cmd = qt * ix.toolScale;
          if (act.limHi > act.limLo) cmd = clamp(cmd, act.limLo, act.limHi);
          d.ctrl[act.a] = cmd;
        } else {
          const vlim = Math.min(2.0, NO_LOAD_DM[i] ?? 20.0);
          const kv = KV_DM[i] ?? 1.5;
          const kpos = KPOS_DM[i] ?? 25.0;
          const tlim = TORQUE_DM[i] ?? 7.0;

          m.actuator_gainprm[act.a * 10] = kv;
          m.actuator_biasprm[act.a * 10 + 2] = -kv;
          d.ctrl[act.a] = clamp(kpos * (qt - q[i]), -vlim, vlim);

          const extra = i < ix.armDof ? clamp(d.qfrc_bias[act.dof], -tlim, tlim) : 0;
          this.lastExtra[i] = extra;
          m.actuator_forcerange[act.a * 2] = -tlim - extra;
          m.actuator_forcerange[act.a * 2 + 1] = tlim - extra;
          d.qfrc_applied[act.dof] = act.gear * extra;
        }
      }
    }
  }

  private stepIo(): void {
    const m = this.model;
    const d = this.data;
    if (m && d && this.mujoco?.mjtObj?.mjOBJ_JOINT) {
      const btnJid = this.findId(this.mujoco.mjtObj.mjOBJ_JOINT.value, 'brew_btn_joint');
      if (btnJid >= 0) {
        const qposAdr = m.jnt_qposadr[btnJid];
        const pressed = d.qpos[qposAdr] <= -0.005;
        this.io.brew_button_pressed = pressed;
        if (pressed) {
          this.latched.brew_pressed = true;
          this.io.brew_led = true;
        }
      }
    }

    const tm = this.currentBundle?.tool_manifest;
    const isSuction = this.activeToolId === 'suction' || tm?.kind === 'suction';
    if (isSuction) {
      if (this.io.vacuum) {
        this.tryEngageSuction();
      } else {
        this.releaseSuction();
      }
    }
  }

  private tryEngageSuction(): void {
    const m = this.model;
    const d = this.data;
    if (!m || !d || this.attachedObject) return;
    if (this.tcpSiteId < 0 || this.attachBid < 0) return;

    const tcp = d.site_xpos.subarray(this.tcpSiteId * 3, this.tcpSiteId * 3 + 3);
    const smat = d.site_xmat.subarray(this.tcpSiteId * 9, this.tcpSiteId * 9 + 9);
    const cos20 = Math.cos((20 * Math.PI) / 180);
    const alignDown = Math.max(Math.abs(smat[6]), Math.abs(smat[8])) >= cos20;

    if (!alignDown) return;

    for (const obj of this.objects) {
      if (!(obj.body in this.suctionWelds)) continue;
      const objPos = d.xpos.subarray(obj.bid * 3, obj.bid * 3 + 3);

      let topZ = objPos[2];
      for (const gi of obj.geoms) {
        const gt = m.geom_type[gi];
        const gz = d.geom_xpos[gi * 3 + 2];
        if (gt === 6) {
          const cand = gz + m.geom_size[gi * 3 + 2];
          if (cand > topZ) topZ = cand;
        } else if (gt === 5) {
          const cand = gz + m.geom_size[gi * 3 + 1];
          if (cand > topZ) topZ = cand;
        } else {
          if (gz > topZ) topZ = gz;
        }
      }

      const axialGap = tcp[2] - topZ;
      const radialErr = Math.hypot(tcp[0] - objPos[0], tcp[1] - objPos[1]);

      if (axialGap >= -0.005 && axialGap <= 0.008 && radialErr <= 0.014) {
        const eqId = this.suctionWelds[obj.body];
        const b1 = this.attachBid;
        const b2 = obj.bid;
        const r1 = d.xmat.subarray(b1 * 9, b1 * 9 + 9);
        const p1 = d.xpos.subarray(b1 * 3, b1 * 3 + 3);
        const p2 = d.xpos.subarray(b2 * 3, b2 * 3 + 3);
        const dx = p2[0] - p1[0];
        const dy = p2[1] - p1[1];
        const dzRel = p2[2] - p1[2];

        const px = r1[0] * dx + r1[3] * dy + r1[6] * dzRel;
        const py = r1[1] * dx + r1[4] * dy + r1[7] * dzRel;
        const pz = r1[2] * dx + r1[5] * dy + r1[8] * dzRel;

        const q1 = d.xquat.subarray(b1 * 4, b1 * 4 + 4);
        const q2 = d.xquat.subarray(b2 * 4, b2 * 4 + 4);
        const w1 = q1[0],
          x1 = -q1[1],
          y1 = -q1[2],
          z1 = -q1[3];
        const w2 = q2[0],
          x2 = q2[1],
          y2 = q2[2],
          z2 = q2[3];

        const rw = w1 * w2 - x1 * x2 - y1 * y2 - z1 * z2;
        const rx = w1 * x2 + x1 * w2 + y1 * z2 - z1 * y2;
        const ry = w1 * y2 - x1 * z2 + y1 * w2 + z1 * x2;
        const rz = w1 * z2 + x1 * y2 - y1 * x2 + z1 * w2;

        const eo = eqId * 11;
        m.eq_data[eo] = 0;
        m.eq_data[eo + 1] = 0;
        m.eq_data[eo + 2] = 0;
        m.eq_data[eo + 3] = px;
        m.eq_data[eo + 4] = py;
        m.eq_data[eo + 5] = pz;
        m.eq_data[eo + 6] = rw;
        m.eq_data[eo + 7] = rx;
        m.eq_data[eo + 8] = ry;
        m.eq_data[eo + 9] = rz;
        m.eq_data[eo + 10] = 1.0;
        d.eq_active[eqId] = 1;

        this.attachedObject = obj.name;
        this.io.vacuum_engaged = true;

        if (this.armdCore) {
          const tcpOffset = this.currentBundle?.tool_manifest?.tcp_offset || [0, 0, 0];
          this.armdCore.setToolEnvelopeSync(tcpOffset, PCB_CORNER_OFFSETS_END_FRAME);
        }
        break;
      }
    }
  }

  private releaseSuction(): void {
    if (!this.data) return;
    for (const eq of Object.values(this.suctionWelds)) {
      this.data.eq_active[eq] = 0;
    }
    this.attachedObject = null;
    this.io.vacuum_engaged = false;

    if (this.armdCore) {
      const tcpOffset = this.currentBundle?.tool_manifest?.tcp_offset || [0, 0, 0];
      this.armdCore.setToolEnvelopeSync(tcpOffset, []);
    }
  }

  private graspedByContacts(): Set<string> {
    const d = this.data;
    if (!d || d.ncon <= 0) {
      const held = new Set<string>();
      if (this.attachedObject) held.add(this.attachedObject);
      return held;
    }
    const pairs: Array<[number, number]> = [];
    const con = d.contact;
    try {
      for (let i = 0; i < d.ncon; i++) {
        const c = con.get(i);
        pairs.push([c.geom1, c.geom2]);
        if (typeof c.delete === 'function') c.delete();
      }
    } finally {
      if (con && typeof con.delete === 'function') con.delete();
    }
    return this.graspedByContactPairs(pairs);
  }

  private graspedByContactPairs(pairs: Array<[number, number]>): Set<string> {
    const held = new Set<string>();
    if (this.attachedObject) held.add(this.attachedObject);

    const leftContacts = new Set<string>();
    const rightContacts = new Set<string>();

    for (let i = 0; i < pairs.length; i++) {
      const [g1, g2] = pairs[i];
      if (this.leftFingerGeoms.has(g1) && this.objGeomToName.has(g2)) leftContacts.add(this.objGeomToName.get(g2)!);
      if (this.leftFingerGeoms.has(g2) && this.objGeomToName.has(g1)) leftContacts.add(this.objGeomToName.get(g1)!);
      if (this.rightFingerGeoms.has(g1) && this.objGeomToName.has(g2)) rightContacts.add(this.objGeomToName.get(g2)!);
      if (this.rightFingerGeoms.has(g2) && this.objGeomToName.has(g1)) rightContacts.add(this.objGeomToName.get(g1)!);
    }

    for (const objName of leftContacts) {
      if (rightContacts.has(objName)) {
        held.add(objName);
      }
    }

    // Single-jaw grasp detection fallback for gripper clamps
    if (this.idx.robot === 'so-arm101') {
      for (const objName of leftContacts) held.add(objName);
      for (const objName of rightContacts) held.add(objName);
    }

    return held;
  }

  public getSnapshot(): SimSnapshot {
    const d = this.data;
    const m = this.model;
    const tcp =
      this.tcpSiteId >= 0 && d
        ? [
            d.site_xpos[this.tcpSiteId * 3],
            d.site_xpos[this.tcpSiteId * 3 + 1],
            d.site_xpos[this.tcpSiteId * 3 + 2],
          ]
        : [0, 0, 0];

    const held = this.graspedByContacts();
    const objectsRecord: Record<string, any> = {};
    for (const obj of this.objects) {
      if (d) {
        objectsRecord[obj.name] = {
          pos: [d.qpos[obj.qadr], d.qpos[obj.qadr + 1], d.qpos[obj.qadr + 2]],
          quat: [
            d.qpos[obj.qadr + 3],
            d.qpos[obj.qadr + 4],
            d.qpos[obj.qadr + 5],
            d.qpos[obj.qadr + 6],
          ],
          grasped: held.has(obj.name),
        };
      }
    }

    let geomPos: Float32Array | undefined;
    let geomMat: Float32Array | undefined;
    if (d && m && m.ngeom > 0) {
      geomPos = new Float32Array(d.geom_xpos.subarray(0, m.ngeom * 3));
      geomMat = new Float32Array(d.geom_xmat.subarray(0, m.ngeom * 9));
    }

    let camPos: [number, number, number] | undefined;
    let camMat: number[] | undefined;
    const camId = this.findId(this.mujoco?.mjtObj?.mjOBJ_CAMERA?.value || 7, 'policy_cam');
    if (camId >= 0 && d) {
      camPos = [d.cam_xpos[camId * 3], d.cam_xpos[camId * 3 + 1], d.cam_xpos[camId * 3 + 2]];
      camMat = Array.from(d.cam_xmat.subarray(camId * 9, camId * 9 + 9));
    }

    const snap: SimSnapshot & { blockProgress?: any } = {
      seq: ++this.seq,
      simTimeS: d?.time || 0,
      positions: this.positions.slice(),
      targetPositions: this.targetPositions?.slice(),
      tcp: tcp as [number, number, number],
      objects: objectsRecord,
      task: {
        completed:
          Object.values(this.latched).every(Boolean) && Object.keys(this.latched).length > 0,
        success: Object.values(this.latched).every(Boolean),
        score: 1.0,
        current_stage: this.activeBlockProgress
          ? `${this.activeBlockProgress.kind}:${this.activeBlockProgress.blockId}`
          : null,
        stages: { ...this.latched },
      },
      io: { ...this.io },
      guardStatus: { ...this.guardStatus },
      policy: this.policySession
        ? {
            name: this.currentBundle?.policy_manifest?.id || 'policy',
            enabled: Boolean(this.currentConfig?.policyEnabled),
            steps: 1,
          }
        : null,
      attachedObject: this.attachedObject,
      geomPos,
      geomMat,
      camPos,
      camMat,
      policyDebug: this.lastPolicyDebug,
    };
    if (this.activeBlockProgress) {
      snap.blockProgress = { ...this.activeBlockProgress };
    }
    return snap;
  }

  public getGeomMetas(): GeomMeta[] {
    return this.geomMetas;
  }

  public stop(): void {
    this.activeRunAborted = true;
  }

  private readMotorPositions(): number[] {
    const d = this.data;
    const ix = this.idx;
    if (!d || !ix) return [];
    const out = new Array(ix.dof);
    for (let i = 0; i < ix.dof; i++) {
      const v = d.qpos[ix.qposAdr[i]];
      out[i] = ix.robot === 'b601dm' ? (i < 6 ? v - ix.offsets[i] : v / ix.toolScale) : v;
    }
    return out;
  }

  private mjName(adrArr: any, idx: number): string {
    const m = this.model;
    if (!m || !adrArr || idx < 0 || idx >= adrArr.length) return '';
    const start = adrArr[idx];
    let end = start;
    while (end < m.names.length && m.names[end] !== 0) end++;
    return dec.decode(m.names.subarray(start, end));
  }

  private findId(objTypeNum: number, name: string): number {
    if (!this.mujoco || !this.model || !name) return -1;
    try {
      return this.mujoco.mj_name2id(this.model, objTypeNum, name);
    } catch (_) {
      return -1;
    }
  }

  private buildIndexer(): void {
    const mj = this.mujoco;
    const m = this.model;
    const obj = mj.mjtObj;
    const activeToolPack = this.currentBundle?.tool_packs?.[this.activeToolId];
    const tm = activeToolPack?.tool_manifest || this.currentBundle?.tool_manifest;

    const robotRaw =
      this.currentBundle?.robot ||
      (this.findId(obj.mjOBJ_JOINT.value, 'shoulder_pan') >= 0 ? 'so-arm101' : 'b601dm');
    const robot =
      robotRaw.includes('so101') || robotRaw.includes('so-arm101') ? 'so-arm101' : robotRaw;

    const joints: string[] = [];
    let offsets: number[] = [];
    let toolScale = 1.0;
    let armDof = 6;
    let coupledName: string | null = null;

    if (robot === 'so-arm101') {
      armDof = 5;
      joints.push(
        'shoulder_pan',
        'shoulder_lift',
        'elbow_flex',
        'wrist_flex',
        'wrist_roll',
        'gripper'
      );
      offsets = [0, 0, 0, 0, 0, 0];
      toolScale = 1.0;
    } else {
      armDof = 6;
      offsets = MODEL_OFFSETS_RAD.slice();
      for (let i = 1; i <= 6; i++) joints.push(`joint${i}`);

      if (tm && tm.id && tm.id !== 'default') {
        if (tm.driven_joint && this.findId(obj.mjOBJ_JOINT.value, tm.driven_joint) >= 0) {
          joints.push(tm.driven_joint);
        }
        toolScale = Number(tm.motor_to_joint_scale) || 1.0;
        coupledName = tm.coupled_joint || null;
      } else if (this.findId(obj.mjOBJ_JOINT.value, 'finger_left') >= 0) {
        joints.push('finger_left');
        toolScale = -JAW_M_PER_RAD;
        coupledName = 'finger_right';
      }
    }

    const jids = joints.map((n) => this.findId(obj.mjOBJ_JOINT.value, n));
    const qposAdr = jids.map((j) => (j >= 0 ? m.jnt_qposadr[j] : 0));
    const dofAdr = jids.map((j) => (j >= 0 ? m.jnt_dofadr[j] : 0));
    const rightJid = coupledName ? this.findId(obj.mjOBJ_JOINT.value, coupledName) : -1;

    const acts = [];
    for (let i = 0; i < m.nu; i++) {
      const trnJ = m.actuator_trnid[i * 2];
      const jIdx = jids.indexOf(trnJ);
      const isPos = Math.abs(m.actuator_biasprm[i * 10 + 1]) > 1e-6;
      acts.push({
        a: i,
        jIdx: jIdx >= 0 ? jIdx : i,
        dof: m.jnt_dofadr[trnJ],
        gear: m.actuator_gear[i * 6] || 1.0,
        isPos,
        limLo: m.actuator_ctrllimited?.[i] ? m.actuator_ctrlrange[i * 2] : -Infinity,
        limHi: m.actuator_ctrllimited?.[i] ? m.actuator_ctrlrange[i * 2 + 1] : Infinity,
      });
    }

    this.idx = {
      robot,
      armDof,
      dof: joints.length,
      joints,
      jids,
      qposAdr,
      dofAdr,
      offsets,
      toolScale,
      rightQpos: rightJid >= 0 ? m.jnt_qposadr[rightJid] : -1,
      rightJid,
      rightDof: rightJid >= 0 ? m.jnt_dofadr[rightJid] : -1,
      acts,
    };

    const tcpSite = tm?.tcp_site || (robot === 'so-arm101' ? 'pinch' : 'tcp');
    this.tcpSiteId = this.findId(obj.mjOBJ_SITE.value, tcpSite);
    if (this.tcpSiteId < 0) {
      this.tcpSiteId = this.findId(obj.mjOBJ_SITE.value, robot === 'so-arm101' ? 'pinch' : 'tcp');
      if (this.tcpSiteId < 0 && robot === 'so-arm101') {
        this.tcpSiteId = this.findId(obj.mjOBJ_SITE.value, 'tcp');
      }
    }

    const attachBody = tm?.attach_body || (robot === 'so-arm101' ? 'gripper' : 'end_link');
    this.attachBid = this.findId(obj.mjOBJ_BODY.value, attachBody);
  }

  private indexSceneAndWelds(): void {
    const mj = this.mujoco;
    const m = this.model;
    const objType = mj.mjtObj;
    const sm = this.currentBundle?.scene_manifest;

    this.objects = [];
    for (const item of sm?.objects || []) {
      const bid = this.findId(objType.mjOBJ_BODY.value, item.body || item.name);
      if (bid < 0) continue;
      const jid = m.body_jntadr[bid];
      if (jid < 0) continue;
      const qadr = m.jnt_qposadr[jid];
      const dadr = m.jnt_dofadr[jid];
      if (m.jnt_type?.[jid] === 0 && dadr >= 0 && m.dof_damping && dadr + 5 < m.nv) {
        m.dof_damping[dadr + 0] = Math.max(m.dof_damping[dadr + 0], 0.03);
        m.dof_damping[dadr + 1] = Math.max(m.dof_damping[dadr + 1], 0.03);
        m.dof_damping[dadr + 2] = Math.max(m.dof_damping[dadr + 2], 0.03);
        m.dof_damping[dadr + 3] = Math.max(m.dof_damping[dadr + 3], 0.001);
        m.dof_damping[dadr + 4] = Math.max(m.dof_damping[dadr + 4], 0.001);
        m.dof_damping[dadr + 5] = Math.max(m.dof_damping[dadr + 5], 0.001);
      }
      const geoms = [];
      for (let g = 0; g < m.ngeom; g++) {
        if (m.geom_bodyid[g] === bid) geoms.push(g);
      }
      const defQuat: [number, number, number, number] = [1, 0, 0, 0];
      for (let k = 0; k < 4; k++) defQuat[k] = m.body_quat[bid * 4 + k];

      this.objects.push({
        name: String(item.name),
        body: String(item.body || item.name),
        bid,
        qadr,
        dadr,
        geoms,
        defaultPos: Array.isArray(item.default_pos)
          ? [item.default_pos[0], item.default_pos[1], item.default_pos[2]]
          : [0.25, 0, 0.02],
        defaultQuat: defQuat,
        jitterXy: Number(item.jitter_xy ?? 0.02),
      });
    }

    this.suctionWelds = {};
    for (let eq = 0; eq < m.neq; eq++) {
      const ename = this.mjName(m.name_eqadr, eq);
      if (ename.startsWith('suction_weld_')) {
        const b2 = m.eq_obj2id[eq];
        const b2Name = this.mjName(m.name_bodyadr, b2);
        if (b2Name) this.suctionWelds[b2Name] = eq;
      }
    }

    // Index obstacle and arm/tool geoms for physical collision checks
    this.shuttleSlideJid = this.findId(objType.mjOBJ_JOINT.value, 'shuttle_slide');
    this.obstacleGeoms.clear();
    this.armToolGeoms.clear();
    this.objGeomIds.clear();
    this.leftFingerGeoms.clear();
    this.rightFingerGeoms.clear();
    this.objGeomToName.clear();

    const activeToolPack = this.currentBundle?.tool_packs?.[this.activeToolId];
    const activeTm = activeToolPack?.tool_manifest || this.currentBundle?.tool_manifest;
    const fGeoms: string[] =
      activeTm?.finger_geoms && activeTm.finger_geoms.length > 0
        ? activeTm.finger_geoms
        : [
            'left_front',
            'right_front',
            'left_mid',
            'right_mid',
            'cup_pad_left',
            'cup_pad_right',
            'moving_jaw',
            'wrist_roll_follower',
            'sts3215',
          ];

    const obsKeywords = [
      'wall',
      'divider',
      'column',
      'obstacle',
      'guard',
      'btn_post',
    ];
    const obsExclude = [
      'tray',
      'spout',
      'led',
      'mat',
      'brew_btn_cap',
      'brew_button',
      'btn_housing',
      'pad',
      'bottom',
      'floor',
      'table',
    ];
    for (let g = 0; g < m.ngeom; g++) {
      const gname = this.mjName(m.name_geomadr, g);
      const bid = m.geom_bodyid[g];
      const bname = this.mjName(m.name_bodyadr, bid);
      if (gname === 'shuttle_arm' || gname === 'shuttle_housing') {
        this.shuttleGeoms.add(g);
        if (m.geom_contype) m.geom_contype[g] = 1;
        if (m.geom_conaffinity) m.geom_conaffinity[g] = 1;
        continue;
      }
      if (gname.startsWith(CUSTOM_KEEPOUT_GEOM_PREFIX)) {
        this.obstacleGeoms.add(g);
        if (m.geom_contype) m.geom_contype[g] = 1;
        if (m.geom_conaffinity) m.geom_conaffinity[g] = 1;
        continue;
      } else {
        const isExcluded = obsExclude.some((ex) => gname.includes(ex));
        if (!isExcluded && obsKeywords.some((k) => gname.includes(k))) {
          this.obstacleGeoms.add(g);
          if (m.geom_contype) m.geom_contype[g] = 1;
          if (m.geom_conaffinity) m.geom_conaffinity[g] = 1;
        }
      }
      const isObjectBody = this.objects.some((o) => o.bid === bid);
      if (
        !isObjectBody &&
        (bname.includes('link') ||
          bname.includes('finger') ||
          bname.includes('cup_') ||
          bname.includes('suction') ||
          bname.includes('driver') ||
          bname.includes('gripper') ||
          bname.includes('arm') ||
          bname.includes('sts3215') ||
          gname.includes('cup_') ||
          gname.includes('finger') ||
          gname.includes('jaw') ||
          gname.includes('cup_pad'))
      ) {
        this.armToolGeoms.add(g);
      }
      if (
        fGeoms.some(
          (f) => gname.includes(f) && (f.includes('left') || f.includes('_l') || f.includes('lf') || f.includes('lr') || f.includes('moving'))
        )
      ) {
        this.leftFingerGeoms.add(g);
      }
      if (
        fGeoms.some(
          (f) =>
            gname.includes(f) &&
            (f.includes('right') || f.includes('_r') || f.includes('rf') || f.includes('rr') || f.includes('sts3215') || f.includes('follower'))
        )
      ) {
        this.rightFingerGeoms.add(g);
      }
    }
    // Allow brew_btn_cap to slide into btn_housing by isolating their collision bitmasks:
    // cap: contype=2, conaffinity=2; housing: contype=0, conaffinity=0; arm: contype=2, conaffinity=1.
    const capGid = this.findId(this.mujoco.mjtObj.mjOBJ_GEOM.value, 'brew_btn_cap');
    if (capGid >= 0 && m.geom_contype && m.geom_conaffinity) {
      m.geom_contype[capGid] = 2;
      m.geom_conaffinity[capGid] = 2;
    }
    const housingGid = this.findId(this.mujoco.mjtObj.mjOBJ_GEOM.value, 'btn_housing');
    if (housingGid >= 0 && m.geom_contype && m.geom_conaffinity) {
      m.geom_contype[housingGid] = 0;
      m.geom_conaffinity[housingGid] = 0;
    }

    this.mujoco.mj_forward(m, this.data);

    for (const obj of this.objects) {
      this.objGeomIds.set(obj.name, new Set(obj.geoms));
      for (const gid of obj.geoms) this.objGeomToName.set(gid, obj.name);
    }
  }

  private extractGeomMetas(): void {
    const m = this.model;
    const d = this.data;
    if (!m || !d) return;

    const metas: GeomMeta[] = [];
    const typeNames = [
      'plane',
      'hfield',
      'sphere',
      'capsule',
      'ellipsoid',
      'cylinder',
      'box',
      'mesh',
    ];

    const hasVisualGroup2 = Array.from(
      { length: m.ngeom },
      (_, i) => m.geom_type[i] === 7 && m.geom_group?.[i] === 2
    ).some(Boolean);

    for (let g = 0; g < m.ngeom; g++) {
      const name = this.mjName(m.name_geomadr, g);
      const bid = m.geom_bodyid[g];
      const bodyName = this.mjName(m.name_bodyadr, bid);
      const gtype = m.geom_type[g];
      const size: [number, number, number] = [
        m.geom_size[g * 3],
        m.geom_size[g * 3 + 1],
        m.geom_size[g * 3 + 2],
      ];
      const pos: [number, number, number] = [
        d.geom_xpos[g * 3],
        d.geom_xpos[g * 3 + 1],
        d.geom_xpos[g * 3 + 2],
      ];
      const quat: [number, number, number, number] = [
        d.geom_xmat[g * 9],
        d.geom_xmat[g * 9 + 1],
        d.geom_xmat[g * 9 + 2],
        d.geom_xmat[g * 9 + 4],
      ];

      let rgba = Array.from(m.geom_rgba.subarray(g * 4, g * 4 + 4) as Float32Array) as [
        number,
        number,
        number,
        number,
      ];
      const matId = m.geom_matid ? m.geom_matid[g] : -1;
      if (
        Math.abs(rgba[0] - 0.5) < 1e-3 &&
        Math.abs(rgba[1] - 0.5) < 1e-3 &&
        Math.abs(rgba[2] - 0.5) < 1e-3 &&
        matId >= 0 &&
        m.mat_rgba
      ) {
        rgba = Array.from(m.mat_rgba.subarray(matId * 4, matId * 4 + 4)) as [
          number,
          number,
          number,
          number,
        ];
      }

      const group = m.geom_group ? m.geom_group[g] : 0;
      const contype = m.geom_contype ? m.geom_contype[g] : 0;
      const conaffinity = m.geom_conaffinity ? m.geom_conaffinity[g] : 0;
      const meshId = gtype === 7 && m.geom_dataid ? m.geom_dataid[g] : -1;
      const hidden = Boolean(group === 3 || (hasVisualGroup2 && gtype === 7 && group === 0 && contype > 0));

      let meshVert: Float32Array | undefined;
      let meshFace: Int32Array | undefined;

      if (gtype === 7 && meshId >= 0 && m.mesh_vert && m.mesh_vertadr && m.mesh_vertnum) {
        const vadr = m.mesh_vertadr[meshId];
        const vnum = m.mesh_vertnum[meshId];
        meshVert = new Float32Array(m.mesh_vert.subarray(vadr * 3, (vadr + vnum) * 3));

        if (m.mesh_face && m.mesh_faceadr && m.mesh_facenum) {
          const fadr = m.mesh_faceadr[meshId];
          const fnum = m.mesh_facenum[meshId];
          meshFace = new Int32Array(m.mesh_face.subarray(fadr * 3, (fadr + fnum) * 3));
        }
      }

      metas.push({
        id: g,
        name,
        bodyName,
        bodyId: bid,
        type: gtype,
        typeName: typeNames[gtype] || 'unknown',
        size,
        pos,
        quat,
        rgba,
        group,
        contype,
        conaffinity,
        meshId,
        meshVert,
        meshFace,
        hidden,
        isFloor: name.includes('floor') || bodyName === 'world',
        isTool:
          bodyName.includes('link') ||
          name.includes('finger') ||
          name.includes('suction') ||
          name.includes('gripper'),
        isIndicator: name.includes('led') || name.includes('indicator'),
        isObstacle: this.obstacleGeoms.has(g),
      });
    }
    this.geomMetas = metas;
  }
}

// ---------------------------------------------------------------------------
// Worker Message Dispatcher
// ---------------------------------------------------------------------------
const engine = new PhysicsEngineWorker();

if (typeof self !== 'undefined' && typeof (self as any).postMessage === 'function') {
  let workerOpChain: Promise<void> = Promise.resolve();
  const enqueueWorkerMutation = (fn: () => Promise<void>): Promise<void> => {
    const next = workerOpChain.then(fn, fn);
    workerOpChain = next.catch(() => {});
    return next;
  };

  self.onmessage = async (e: MessageEvent) => {
    const { id, type, payload } = e.data || {};
    if (type === 'cameraFrame') return;

    const dispatch = async () => {
      switch (type) {
        case 'init': {
          await engine.init(payload.baseUrl);
          self.postMessage({ id, ok: true });
          break;
        }
        case 'loadBundle': {
          await engine.loadBundle(payload.bundle, payload.seed);
          self.postMessage({ id, ok: true });
          break;
        }
        case 'reset': {
          engine.resetScene(payload?.seed);
          self.postMessage({ id, ok: true });
          break;
        }
        case 'setConfig': {
          await engine.setConfig(payload.config);
          self.postMessage({ id, ok: true });
          break;
        }
        case 'setIo': {
          engine.setIo(payload.channel, payload.value);
          self.postMessage({ id, ok: true });
          break;
        }
        case 'getSnapshot': {
          const snap = engine.getSnapshot();
          self.postMessage({ id, ok: true, data: snap });
          break;
        }
        case 'getGeomMetas': {
          const metas = engine.getGeomMetas();
          self.postMessage({ id, ok: true, data: metas });
          break;
        }
        case 'getGhostTrajectory': {
          const traj = engine.getGhostTrajectory(payload.config);
          self.postMessage({ id, ok: true, data: traj });
          break;
        }
        case 'stop': {
          engine.stop();
          self.postMessage({ id, ok: true });
          break;
        }
        case 'runJobProgram': {
          const res = await engine.runJobProgram(
            payload.config,
            (progressSnap) => {
              self.postMessage({ type: 'cycleProgress', snapshot: progressSnap });
            },
            payload.fastForward
          );
          self.postMessage({ id, ok: true, data: res });
          break;
        }
        default:
          self.postMessage({ id, ok: false, error: `Unknown worker message type: ${type}` });
      }
    };

    try {
      const mutating =
        type === 'init' ||
        type === 'loadBundle' ||
        type === 'reset' ||
        type === 'setConfig' ||
        type === 'setIo' ||
        type === 'runJobProgram';
      if (mutating) {
        await enqueueWorkerMutation(dispatch);
      } else {
        await dispatch();
      }
    } catch (err: any) {
      self.postMessage({
        id,
        ok: false,
        error: err.message || String(err),
        code: err.message,
      });
    }
  };
}
