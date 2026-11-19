/**
 * Sandbox Scene, Chaos, Modular Block Specification & MJCF Recomposition.
 * Pure data/helper module shared by UI, physics worker, and bundle exporter.
 */

import type {
  DividerHeightMm,
  JitterLevelMm,
  JobRunConfig,
  KeepoutBoxSpec,
  LoadoutSlotId,
  NgRatePct,
  SandboxBlock,
  SandboxBlockKind,
  SandboxBlockTarget,
  SandboxPatch,
  SandboxSceneSpec,
  SandboxTemplateId,
  SandboxViaClearance,
  SandboxVisionMode,
  ShuttleMode,
  WorkflowPickVision,
  WorkflowRouteMode,
  WorkflowStationMode,
} from '../adapters/types.ts';
import {
  PICK_VISION_PATCH_MAP,
  computeDynamicClearance,
  getTemplate,
  resolveVisionPipeline,
} from './levels.ts';

/** Capability matrix describing which obstacles and chaos modes a template supports. */
export interface TemplateSandboxCapabilities {
  maxDividerMm: DividerHeightMm;
  supportsAoi: boolean;
  supportsShuttle: boolean;
  supportsJitter: boolean;
  supportsNg: boolean;
}

/** Per-template obstacle, bypass waypoint, and shuttle corridor geometry in MJCF coordinates (metres). */
export interface TemplateObstacleLayout {
  wallXY: [number, number];
  wallHalfXY: [number, number];
  aoiPos: [number, number, number] | null;
  shuttleBasePos: [number, number, number] | null;
  bypassWaypoints: [[number, number], [number, number]];
  shuttleCorridorY: [number, number, number] | null;
}

/** Named sandbox scene preset identifier. */
export type SandboxScenePresetId = 'baseline' | 'high_divider' | 'full_cell_chaos';

/** Named sandbox scene preset descriptor and factory. */
export interface SandboxScenePreset {
  id: SandboxScenePresetId;
  labelZh: string;
  labelEn: string;
  descriptionZh: string;
  descriptionEn: string;
  scene: SandboxSceneSpec;
  build: (templateId: SandboxTemplateId | (string & {})) => SandboxSceneSpec;
}

/** Control points supplied by the active scene for ghost trajectory generation. */
export interface SandboxBaseControlPoints {
  pick: [number, number, number];
  place: [number, number, number];
  ng?: [number, number, number];
}

/** Atomic validation result returned by `validateSandboxPatch`. */
export type SandboxPatchValidationResult =
  | { ok: true; patch: SandboxPatch }
  | { ok: false; code: 'INVALID_PATCH' | 'UNSUPPORTED_CAPABILITY'; error: string };

const VALID_TEMPLATE_IDS: readonly SandboxTemplateId[] = [
  'template_coffee',
  'template_pcb',
  'template_so101_pick',
  'template_screwdriver',
];

const VALID_DIVIDER_HEIGHTS: readonly DividerHeightMm[] = [0, 50, 80, 110];
const VALID_SHUTTLE_MODES: readonly ShuttleMode[] = ['off', 'normal', 'fast'];
const VALID_JITTER_LEVELS: readonly JitterLevelMm[] = [0, 15, 28];
const VALID_NG_RATES: readonly NgRatePct[] = [0, 30, 100];
const VALID_BLOCK_KINDS: readonly SandboxBlockKind[] = ['detect', 'pick', 'via', 'station', 'place'];
const VALID_VISION_MODES: readonly SandboxVisionMode[] = ['fixed', 'rgb', 'yolo'];
const VALID_STATION_KINDS = ['aoi', 'dwell'] as const;
const VALID_VIA_CLEARANCES: readonly SandboxViaClearance[] = ['low', 'high', 'bypass'];
const VALID_BLOCK_TARGETS: readonly SandboxBlockTarget[] = ['primary', 'ng_bin', 'tray'];

const ALLOWED_PATCH_KEYS = new Set<string>([
  'templateId',
  'scene',
  'blocks',
  'toolId',
  'speedScale',
  'linearSpeedMps',
  'viaPointZ',
  'dwellS',
  'ngSorting',
  'keepoutActive',
  'collisionGuard',
]);

const ALLOWED_SCENE_KEYS = new Set<string>([
  'dividerHeightMm',
  'aoiColumnEnabled',
  'shuttleMode',
  'jitterMm',
  'ngRatePct',
]);

const ALLOWED_BLOCK_KEYS = new Set<string>([
  'id',
  'kind',
  'vision',
  'targetLabel',
  'station',
  'dwellS',
  'viaZ',
  'clearance',
  'target',
]);

const DYNAMIC_KEEPOUT_NAMES = new Set<string>([
  'sandbox_divider',
  'divider_wall',
  'sandbox_aoi',
  'aoi_column',
]);

const MAX_SANDBOX_BLOCKS = 12;
const ARCH_SAFE_VIA_Z_M = 0.14;
const SKIP_VIA_COLLISION_Z_M = 0.045;
const SAFE_ID_RE = /^[A-Za-z0-9_-]{1,64}$/;
export const SAFE_LABEL_RE = /^[A-Za-z0-9 _.-]{1,64}$/;

const TEMPLATE_CAPABILITIES: Record<SandboxTemplateId, TemplateSandboxCapabilities> = {
  template_so101_pick: {
    maxDividerMm: 80,
    supportsAoi: false,
    supportsShuttle: false,
    supportsJitter: true,
    supportsNg: false,
  },
  template_pcb: {
    maxDividerMm: 110,
    supportsAoi: true,
    supportsShuttle: true,
    supportsJitter: true,
    supportsNg: true,
  },
  template_coffee: {
    maxDividerMm: 110,
    supportsAoi: true,
    supportsShuttle: true,
    supportsJitter: true,
    supportsNg: true,
  },
  template_screwdriver: {
    maxDividerMm: 110,
    supportsAoi: true,
    supportsShuttle: true,
    supportsJitter: true,
    supportsNg: true,
  },
};

const TEMPLATE_OBSTACLE_LAYOUTS: Record<SandboxTemplateId, TemplateObstacleLayout> = {
  template_pcb: {
    wallXY: [0.25, -0.065],
    wallHalfXY: [0.075, 0.005],
    aoiPos: [0.266, -0.065, 0],
    shuttleBasePos: [0.102, -0.025, 0],
    bypassWaypoints: [
      [0.192, -0.10],
      [0.192, 0.015],
    ],
    shuttleCorridorY: [-0.048, -0.038, -0.025],
  },
  template_coffee: {
    wallXY: [0.27, 0.032],
    wallHalfXY: [0.060, 0.004],
    aoiPos: [0.285, 0.032, 0],
    shuttleBasePos: [0.102, 0.045, 0],
    bypassWaypoints: [
      [0.188, -0.035],
      [0.188, 0.085],
    ],
    shuttleCorridorY: [0.020, 0.045, 0.065],
  },
  template_screwdriver: {
    wallXY: [0.25, -0.075],
    wallHalfXY: [0.065, 0.005],
    aoiPos: [0.266, -0.075, 0],
    shuttleBasePos: [0.102, -0.035, 0],
    bypassWaypoints: [
      [0.192, -0.10],
      [0.192, -0.02],
    ],
    shuttleCorridorY: [-0.055, -0.035, -0.02],
  },
  template_so101_pick: {
    wallXY: [0.22, 0.026],
    wallHalfXY: [0.048, 0.003],
    aoiPos: null,
    shuttleBasePos: null,
    bypassWaypoints: [
      [0.165, -0.015],
      [0.165, 0.04],
    ],
    shuttleCorridorY: null,
  },
};

const TEMPLATE_STATION_POINTS: Record<SandboxTemplateId, Array<[number, number, number]>> = {
  template_pcb: [[0.27, 0.01, 0.024]],
  template_coffee: [
    [0.26, 0.084, 0.105],
    [0.25, 0.17, 0.094],
  ],
  template_screwdriver: [[0.27, 0.025, 0.022]],
  template_so101_pick: [[0.22, 0.01, 0.11]],
};

const VISION_MODE_TO_PICK_VISION: Record<SandboxVisionMode, WorkflowPickVision> = {
  fixed: 'blind',
  rgb: 'yolo_detect',
  yolo: 'closed_loop',
};

let blockIdCounter = 0;

/** Type guard checking whether a string is one of the 4 supported sandbox template IDs. */
export function isSandboxTemplateId(id: string): id is SandboxTemplateId {
  return (VALID_TEMPLATE_IDS as readonly string[]).includes(id);
}

/** Return the default vision target label for a sandbox template. */
export function defaultTargetLabelForTemplate(templateId: SandboxTemplateId | string): string {
  switch (templateId) {
    case 'template_coffee':
      return 'cup';
    case 'template_so101_pick':
      return 'cube';
    case 'template_screwdriver':
      return 'screw';
    case 'template_pcb':
    default:
      return 'pcb';
  }
}

function resolveTemplateId(templateId: SandboxTemplateId | string): SandboxTemplateId {
  return isSandboxTemplateId(templateId) ? templateId : 'template_pcb';
}

export const MAX_KEEPOUT_BOXES = 16;
export const CUSTOM_KEEPOUT_GEOM_PREFIX = 'custom_keepout__';

function round4(n: number): number {
  return Number(n.toFixed(4));
}

function round5(n: number): number {
  return Number(n.toFixed(5));
}

function clampDividerMm(value: number, maxDividerMm: DividerHeightMm): DividerHeightMm {
  const capped = Math.min(value, maxDividerMm);
  let best: DividerHeightMm = 0;
  for (const step of VALID_DIVIDER_HEIGHTS) {
    if (step <= capped) best = step;
  }
  return best;
}

/** Return the obstacle/chaos capability matrix for a sandbox template. */
export function getTemplateSandboxCapabilities(
  templateId: SandboxTemplateId | (string & {})
): TemplateSandboxCapabilities {
  const tid = resolveTemplateId(templateId);
  return { ...TEMPLATE_CAPABILITIES[tid] };
}

/** Return the natural clean baseline scene specification for a sandbox template. */
export function defaultSandboxSceneForTemplate(
  templateId: SandboxTemplateId | (string & {})
): SandboxSceneSpec {
  const tid = resolveTemplateId(templateId);
  // template_pcb's bundle.json already ships a 50 mm divider_wall (pos z=0.025, size z=0.025).
  return {
    dividerHeightMm: tid === 'template_pcb' ? 50 : 0,
    aoiColumnEnabled: false,
    shuttleMode: 'off',
    jitterMm: 0,
    ngRatePct: 0,
  };
}

/** Clone and clamp a partial sandbox scene specification to the template's supported capabilities. */
export function normalizeSandboxSceneForTemplate(
  templateId: SandboxTemplateId | (string & {}),
  scene?: Partial<SandboxSceneSpec>
): SandboxSceneSpec {
  const tid = resolveTemplateId(templateId);
  const caps = TEMPLATE_CAPABILITIES[tid];
  const base = defaultSandboxSceneForTemplate(tid);

  const rawDivider = scene?.dividerHeightMm ?? base.dividerHeightMm;
  const dividerHeightMm = clampDividerMm(rawDivider, caps.maxDividerMm);

  const aoiColumnEnabled = caps.supportsAoi
    ? Boolean(scene?.aoiColumnEnabled ?? base.aoiColumnEnabled)
    : false;

  const rawShuttle = scene?.shuttleMode ?? base.shuttleMode;
  const shuttleMode: ShuttleMode =
    caps.supportsShuttle && VALID_SHUTTLE_MODES.includes(rawShuttle) ? rawShuttle : 'off';

  const rawJitter = scene?.jitterMm ?? base.jitterMm;
  const jitterMm: JitterLevelMm =
    caps.supportsJitter && VALID_JITTER_LEVELS.includes(rawJitter) ? rawJitter : 0;

  const rawNg = scene?.ngRatePct ?? base.ngRatePct;
  const ngRatePct: NgRatePct =
    caps.supportsNg && VALID_NG_RATES.includes(rawNg) ? rawNg : 0;

  return {
    dividerHeightMm,
    aoiColumnEnabled,
    shuttleMode,
    jitterMm,
    ngRatePct,
  };
}

/** Named scene presets covering clean baseline, tall divider clearance, and full cell chaos. */
export const SANDBOX_SCENE_PRESETS: Record<SandboxScenePresetId, SandboxScenePreset> = {
  baseline: {
    id: 'baseline',
    labelZh: '标准基准工位',
    labelEn: 'Clean Baseline',
    descriptionZh: '模板默认场景参数，无额外障碍与扰动。',
    descriptionEn: 'Template default cell without extra obstacles or chaos.',
    scene: {
      dividerHeightMm: 0,
      aoiColumnEnabled: false,
      shuttleMode: 'off',
      jitterMm: 0,
      ngRatePct: 0,
    },
    build: (templateId) => defaultSandboxSceneForTemplate(templateId),
  },
  high_divider: {
    id: 'high_divider',
    labelZh: '80mm 高隔板避障',
    labelEn: '80mm High Divider',
    descriptionZh: '80mm 中央隔板测试拐角滞后净高与安全绕行。',
    descriptionEn: '80mm central divider testing corner-lag clearance and bypass.',
    scene: {
      dividerHeightMm: 80,
      aoiColumnEnabled: false,
      shuttleMode: 'off',
      jitterMm: 0,
      ngRatePct: 0,
    },
    build: (templateId) =>
      normalizeSandboxSceneForTemplate(templateId, {
        ...defaultSandboxSceneForTemplate(templateId),
        dividerHeightMm: 80,
      }),
  },
  full_cell_chaos: {
    id: 'full_cell_chaos',
    labelZh: '全产线复合扰动',
    labelEn: 'Full Cell Chaos',
    descriptionZh: '80mm 隔板 + AOI 立柱 + 协同滑台 + 15mm 来料偏移 + 30% 不良品。',
    descriptionEn: '80mm divider + AOI column + shuttle + 15mm jitter + 30% NG rate.',
    scene: {
      dividerHeightMm: 80,
      aoiColumnEnabled: true,
      shuttleMode: 'normal',
      jitterMm: 15,
      ngRatePct: 30,
    },
    build: (templateId) =>
      normalizeSandboxSceneForTemplate(templateId, {
        dividerHeightMm: 80,
        aoiColumnEnabled: true,
        shuttleMode: 'normal',
        jitterMm: 15,
        ngRatePct: 30,
      }),
  },
};

/** Instantiate a fresh modular sandbox block with sensible template-aware defaults and a unique ID. */
export function createSandboxBlock(
  kind: SandboxBlockKind,
  templateId?: SandboxTemplateId | (string & {}),
  overrides?: Partial<Omit<SandboxBlock, 'id' | 'kind'>>
): SandboxBlock {
  blockIdCounter += 1;
  const id = `blk_${kind}_${blockIdCounter}`;
  const tid = templateId ? resolveTemplateId(templateId) : undefined;

  let base: SandboxBlock;
  switch (kind) {
    case 'detect': {
      const vision: SandboxVisionMode =
        tid === 'template_so101_pick' ? 'yolo' : tid === 'template_coffee' ? 'fixed' : 'rgb';
      base = { id, kind, vision };
      break;
    }
    case 'pick':
      base = { id, kind };
      break;
    case 'via':
      base = { id, kind, clearance: 'high', viaZ: 0.11 };
      break;
    case 'station':
      base = { id, kind, station: 'dwell', dwellS: 1.5 };
      break;
    case 'place':
      base = { id, kind, target: 'primary' };
      break;
  }

  return overrides ? { ...base, ...overrides, id, kind } : base;
}

/** Return the ordered default modular block pipeline that passes out of the box for a template. */
export function defaultBlocksForTemplate(
  templateId: SandboxTemplateId | (string & {})
): SandboxBlock[] {
  const tid = resolveTemplateId(templateId);
  switch (tid) {
    case 'template_coffee':
      return [
        createSandboxBlock('detect', tid, { vision: 'rgb' }),
        createSandboxBlock('pick', tid),
        createSandboxBlock('station', tid, { station: 'dwell', dwellS: 1.5 }),
        createSandboxBlock('place', tid, { target: 'primary' }),
      ];
    case 'template_pcb':
      return [
        createSandboxBlock('detect', tid, { vision: 'rgb' }),
        createSandboxBlock('pick', tid),
        createSandboxBlock('via', tid, { clearance: 'high', viaZ: 0.11 }),
        createSandboxBlock('station', tid, { station: 'dwell', dwellS: 1.5 }),
        createSandboxBlock('place', tid, { target: 'primary' }),
      ];
    case 'template_screwdriver':
      return [
        createSandboxBlock('detect', tid, { vision: 'rgb' }),
        createSandboxBlock('pick', tid),
        createSandboxBlock('station', tid, { station: 'dwell', dwellS: 1.5 }),
        createSandboxBlock('place', tid, { target: 'primary' }),
      ];
    case 'template_so101_pick':
      return [
        createSandboxBlock('detect', tid, { vision: 'yolo' }),
        createSandboxBlock('pick', tid),
        createSandboxBlock('via', tid, { clearance: 'high', viaZ: 0.11 }),
        createSandboxBlock('place', tid, { target: 'primary' }),
      ];
  }
}

/** Return human-readable localized label metadata for a modular sandbox block. */
export function getSandboxBlockLabel(
  block: SandboxBlock,
  lang: 'zh' | 'en' = 'en'
): string {
  const isZh = lang === 'zh';
  switch (block.kind) {
    case 'detect': {
      const mode = block.vision ?? 'fixed';
      if (mode === 'yolo') return isZh ? '视觉伺服 (YOLO)' : 'Detect (YOLO)';
      if (mode === 'rgb') return isZh ? '视觉定位 (RGB)' : 'Detect (RGB)';
      return isZh ? '固定点位 (盲抓)' : 'Detect (Fixed)';
    }
    case 'pick':
      return isZh ? '拾取工件' : 'Pick Workpiece';
    case 'via': {
      if (block.clearance === 'bypass') return isZh ? '绕行通道' : 'Via (Bypass)';
      const mm = Math.round((block.viaZ ?? (block.clearance === 'high' ? 0.11 : 0.06)) * 1000);
      return isZh ? `高抬越障 (${mm}mm)` : `Via (${mm}mm)`;
    }
    case 'station': {
      if (block.station === 'aoi') return isZh ? 'AOI 扫码工位' : 'Station (AOI)';
      const s = (block.dwellS ?? 1.5).toFixed(1);
      return isZh ? `工位驻留 (${s}s)` : `Station (${s}s)`;
    }
    case 'place': {
      if (block.target === 'ng_bin') return isZh ? '分选至 NG 料仓' : 'Place (NG Bin)';
      if (block.target === 'tray') return isZh ? '放置到料盘' : 'Place (Tray)';
      return isZh ? '放置到主出料区' : 'Place (Primary)';
    }
  }
}

function resolveViaZFromBlock(viaBlock: SandboxBlock | undefined, fallbackZ = 0.11): number {
  if (!viaBlock) return fallbackZ;
  if (typeof viaBlock.viaZ === 'number' && Number.isFinite(viaBlock.viaZ)) {
    return viaBlock.viaZ;
  }
  return viaBlock.clearance === 'low' ? 0.06 : 0.11;
}

/** Derive a consistent `JobRunConfig` patch from modular blocks and normalized scene spec. */
export function blocksToJobConfigPatch(
  templateId: SandboxTemplateId | (string & {}),
  blocks: SandboxBlock[],
  scene: SandboxSceneSpec
): Partial<JobRunConfig> {
  const tid = resolveTemplateId(templateId);
  const normalizedScene = normalizeSandboxSceneForTemplate(tid, scene);
  const clonedBlocks = blocks.map((b) => ({ ...b }));
  const tplViaZ = getTemplate(tid)?.initialConfig?.viaPointZ;

  // 1. Vision from first detect block
  const detectBlock = clonedBlocks.find((b) => b.kind === 'detect');
  const visionMode: SandboxVisionMode = detectBlock?.vision ?? 'fixed';
  const pickVision = VISION_MODE_TO_PICK_VISION[visionMode];
  const mappedVision = PICK_VISION_PATCH_MAP[pickVision];

  // 2. Via / Path
  const viaBlock = clonedBlocks.find((b) => b.kind === 'via');
  let viaPointZ: number | undefined;
  let pathMode: 'bypass' | 'direct_high';
  if (viaBlock) {
    const clearance: SandboxViaClearance = viaBlock.clearance ?? 'high';
    viaPointZ = resolveViaZFromBlock(viaBlock, clearance === 'low' ? 0.06 : 0.11);
    pathMode = clearance === 'bypass' ? 'bypass' : 'direct_high';
  } else {
    viaPointZ = normalizedScene.dividerHeightMm > 0 ? SKIP_VIA_COLLISION_Z_M : tplViaZ;
    pathMode = 'direct_high';
  }

  // 3. Station / Dwell
  const dwellBlock = clonedBlocks.find(
    (b) => b.kind === 'station' && (b.station ?? 'dwell') === 'dwell'
  );
  const aoiBlock = clonedBlocks.find((b) => b.kind === 'station' && b.station === 'aoi');
  let dwellS = 0;
  let stationMode: WorkflowStationMode = 'skip_station';
  if (dwellBlock) {
    dwellS = dwellBlock.dwellS ?? 1.5;
    stationMode =
      dwellS <= 0 ? 'skip_station' : dwellS < 0.8 ? 'quick_touch' : 'default_process';
  } else if (aoiBlock) {
    dwellS = aoiBlock.dwellS ?? 0.5;
    stationMode = 'default_process';
  }

  // 4. Place / NG sorting
  const hasNgPlace = clonedBlocks.some((b) => b.kind === 'place' && b.target === 'ng_bin');
  const ngSorting = hasNgPlace;
  const onNg: 'sort_ng' | 'drop_stop' = hasNgPlace ? 'sort_ng' : 'drop_stop';

  const routeMode: WorkflowRouteMode = ngSorting
    ? 'isolate_all'
    : (viaPointZ ?? 0) >= ARCH_SAFE_VIA_Z_M
      ? 'arch_safe'
      : 'standard_place';

  // 5. Keepout active whenever physical obstacles or shuttle are enabled
  const hasDynamicObstacles =
    normalizedScene.dividerHeightMm > 0 ||
    normalizedScene.aoiColumnEnabled ||
    normalizedScene.shuttleMode !== 'off';

  return {
    sandboxBlocks: clonedBlocks,
    sandboxScene: normalizedScene,
    sandboxWorkflow: {
      pickVision,
      stationMode,
      routeMode,
    },
    visionPreset: mappedVision.visionPreset,
    visionPipeline: { ...mappedVision.visionPipeline },
    policyEnabled: mappedVision.policyEnabled,
    viaPointZ,
    pathMode,
    dwellS,
    ngSorting,
    onNg,
    ...(hasDynamicObstacles ? { keepoutActive: true } : {}),
  };
}

function insertBlockBeforePlace(
  blocks: SandboxBlock[],
  block: SandboxBlock
): SandboxBlock[] {
  const placeIdx = blocks.findIndex((b) => b.kind === 'place');
  if (placeIdx >= 0) {
    return [...blocks.slice(0, placeIdx), block, ...blocks.slice(placeIdx)];
  }
  return [...blocks, block];
}

function insertViaBlock(blocks: SandboxBlock[], block: SandboxBlock): SandboxBlock[] {
  const pickIdx = blocks.findIndex((b) => b.kind === 'pick');
  if (pickIdx >= 0) {
    return [...blocks.slice(0, pickIdx + 1), block, ...blocks.slice(pickIdx + 1)];
  }
  return insertBlockBeforePlace(blocks, block);
}

/** Update cloned modular blocks when a user edits Slot 02/03/04 controls without deleting unrelated blocks. */
export function syncBlocksFromSlotPatch(
  templateId: SandboxTemplateId | (string & {}),
  blocks: SandboxBlock[],
  slotId: LoadoutSlotId,
  patch: Partial<JobRunConfig>
): SandboxBlock[] {
  const tid = resolveTemplateId(templateId);
  let next = blocks.map((b) => ({ ...b }));

  const hasVisionPatch =
    slotId === 'vision' ||
    patch.visionPipeline !== undefined ||
    patch.visionPreset !== undefined ||
    patch.policyEnabled !== undefined ||
    patch.sandboxWorkflow?.pickVision !== undefined;

  if (hasVisionPatch) {
    let vision: SandboxVisionMode = 'fixed';
    if (patch.sandboxWorkflow?.pickVision !== undefined) {
      const pv = patch.sandboxWorkflow.pickVision;
      vision = pv === 'closed_loop' ? 'yolo' : pv === 'blind' ? 'fixed' : 'rgb';
    } else {
      const resolved = resolveVisionPipeline({
        visionPreset: patch.visionPreset,
        visionPipeline: patch.visionPipeline,
        policyEnabled: patch.policyEnabled,
      });
      vision =
        resolved.onnxServo || patch.policyEnabled
          ? 'yolo'
          : resolved.detector !== 'none'
            ? 'rgb'
            : 'fixed';
    }

    const detectIdx = next.findIndex((b) => b.kind === 'detect');
    if (detectIdx >= 0) {
      next[detectIdx] = { ...next[detectIdx], vision };
    } else {
      next.unshift(createSandboxBlock('detect', tid, { vision }));
    }
  }

  const hasViaPatch =
    patch.viaPointZ !== undefined ||
    patch.pathMode !== undefined ||
    patch.sandboxWorkflow?.routeMode === 'arch_safe' ||
    (slotId === 'motion' && patch.sandboxWorkflow?.routeMode === 'standard_place');

  if (hasViaPatch) {
    const viaIdx = next.findIndex((b) => b.kind === 'via');
    const targetViaZ =
      patch.viaPointZ ??
      (patch.sandboxWorkflow?.routeMode === 'arch_safe' ? ARCH_SAFE_VIA_Z_M : undefined);

    if (viaIdx >= 0) {
      const existing = next[viaIdx];
      const nextZ = targetViaZ ?? existing.viaZ ?? 0.11;
      const nextClearance: SandboxViaClearance =
        patch.pathMode === 'bypass'
          ? 'bypass'
          : existing.clearance === 'bypass' && patch.pathMode !== 'direct_high'
            ? 'bypass'
            : nextZ >= 0.09
              ? 'high'
              : 'low';
      next[viaIdx] = { ...existing, viaZ: nextZ, clearance: nextClearance };
    } else if (targetViaZ !== undefined || patch.pathMode === 'bypass') {
      const viaZ = targetViaZ ?? 0.11;
      const clearance: SandboxViaClearance =
        patch.pathMode === 'bypass' ? 'bypass' : viaZ >= 0.09 ? 'high' : 'low';
      next = insertViaBlock(next, createSandboxBlock('via', tid, { clearance, viaZ }));
    }
  }

  const hasDwellPatch =
    patch.dwellS !== undefined || patch.sandboxWorkflow?.stationMode !== undefined;

  if (hasDwellPatch) {
    const targetDwell =
      patch.dwellS ??
      (patch.sandboxWorkflow?.stationMode === 'skip_station'
        ? 0
        : patch.sandboxWorkflow?.stationMode === 'quick_touch'
          ? 0.4
          : 1.5);

    const dwellIdx = next.findIndex(
      (b) => b.kind === 'station' && (b.station ?? 'dwell') === 'dwell'
    );
    const anyStationIdx = dwellIdx >= 0 ? dwellIdx : next.findIndex((b) => b.kind === 'station');

    if (anyStationIdx >= 0) {
      next[anyStationIdx] = { ...next[anyStationIdx], dwellS: targetDwell };
    } else if (targetDwell > 0) {
      next = insertBlockBeforePlace(
        next,
        createSandboxBlock('station', tid, { station: 'dwell', dwellS: targetDwell })
      );
    }
  }

  const hasNgPatch =
    patch.ngSorting !== undefined || patch.sandboxWorkflow?.routeMode === 'isolate_all';

  if (hasNgPatch) {
    const wantNg =
      patch.ngSorting ?? patch.sandboxWorkflow?.routeMode === 'isolate_all';
    const ngIndices = next
      .map((b, i) => (b.kind === 'place' && b.target === 'ng_bin' ? i : -1))
      .filter((i) => i >= 0);

    if (wantNg && ngIndices.length === 0) {
      if (getTemplateSandboxCapabilities(templateId).supportsNg) {
        next.push(createSandboxBlock('place', tid, { target: 'ng_bin' }));
      }
    } else if (!wantNg && ngIndices.length > 0) {
      const otherPlaceExists = next.some((b) => b.kind === 'place' && b.target !== 'ng_bin');
      if (otherPlaceExists) {
        next = next.filter((b) => !(b.kind === 'place' && b.target === 'ng_bin'));
      } else {
        next[ngIndices[0]] = { ...next[ngIndices[0]], target: 'primary' };
      }
    }
  }

  return next;
}

/** Return the exact obstacle coordinates, bypass waypoints, and shuttle corridor for a template. */
export function getTemplateObstacleLayout(
  templateId: SandboxTemplateId | (string & {})
): TemplateObstacleLayout {
  const tid = resolveTemplateId(templateId);
  const layout = TEMPLATE_OBSTACLE_LAYOUTS[tid];
  return {
    wallXY: [...layout.wallXY] as [number, number],
    wallHalfXY: [...layout.wallHalfXY] as [number, number],
    aoiPos: layout.aoiPos ? ([...layout.aoiPos] as [number, number, number]) : null,
    shuttleBasePos: layout.shuttleBasePos
      ? ([...layout.shuttleBasePos] as [number, number, number])
      : null,
    bypassWaypoints: [
      [...layout.bypassWaypoints[0]] as [number, number],
      [...layout.bypassWaypoints[1]] as [number, number],
    ],
    shuttleCorridorY: layout.shuttleCorridorY
      ? ([...layout.shuttleCorridorY] as [number, number, number])
      : null,
  };
}

function escapeRegExp(literal: string): string {
  return literal.replace(/[.*+?^${}()|[\]\\]/g, '\\$&');
}

/** Strip a named `<body name="...">...</body>` block safely even when it contains nested `<body>` tags. */
function stripNamedBody(xml: string, bodyName: string): string {
  const escaped = escapeRegExp(bodyName);
  const openRe = new RegExp(`<body\\b[^>]*\\bname="${escaped}"[^>]*>`, 'g');
  let result = xml;

  // Iterate until all matching named bodies are removed.
  while (true) {
    openRe.lastIndex = 0;
    const match = openRe.exec(result);
    if (!match) break;

    const startIdx = match.index;
    const openTag = match[0];
    if (openTag.endsWith('/>')) {
      result = result.slice(0, startIdx) + result.slice(startIdx + openTag.length);
      continue;
    }

    const tagTokenRe = /<\/?body\b[^>]*>/g;
    tagTokenRe.lastIndex = startIdx + openTag.length;
    let depth = 1;
    let endIdx = -1;

    while (depth > 0) {
      const tok = tagTokenRe.exec(result);
      if (!tok) break;
      const text = tok[0];
      if (text.startsWith('</body')) {
        depth -= 1;
      } else if (!text.endsWith('/>')) {
        depth += 1;
      }
      if (depth === 0) {
        endIdx = tok.index + text.length;
      }
    }

    if (endIdx < 0) {
      throw new Error(`Malformed MJCF XML: unclosed <body name="${bodyName}"> tag.`);
    }
    result = result.slice(0, startIdx) + result.slice(endIdx);
  }

  return result;
}

/** Strip a named `<geom name="..."/>` or `<geom name="...">...</geom>` element. */
function stripNamedGeom(xml: string, geomName: string): string {
  const escaped = escapeRegExp(geomName);
  const selfClosingRe = new RegExp(`<geom\\b[^>]*\\bname="${escaped}"[^>]*/>`, 'g');
  const pairedRe = new RegExp(
    `<geom\\b[^>]*\\bname="${escaped}"[^>]*>[\\s\\S]*?</geom>`,
    'g'
  );
  return xml.replace(selfClosingRe, '').replace(pairedRe, '');
}

/**
 * Recompose `scene_world_xml` and dynamic keep-out boxes for a sandbox scene configuration.
 * Throws explicitly if `rawXml` does not contain `</worldbody>`.
 */
export function patchSceneWorldXmlAndKeepouts(
  rawXml: string,
  baseKeepouts: KeepoutBoxSpec[],
  templateId: SandboxTemplateId | (string & {}),
  scene: SandboxSceneSpec,
  customKeepouts: KeepoutBoxSpec[] = []
): { xml: string; keepouts: KeepoutBoxSpec[]; normalizedScene: SandboxSceneSpec } {
  const closingTag = '</worldbody>';
  if (!rawXml.includes(closingTag)) {
    throw new Error('Invalid MJCF XML: missing </worldbody> closing tag.');
  }

  const tid = resolveTemplateId(templateId);
  const normalizedScene = normalizeSandboxSceneForTemplate(tid, scene);
  const layout = getTemplateObstacleLayout(tid);

  const customByName = new Map<string, KeepoutBoxSpec>();
  for (const box of customKeepouts) {
    if (!box || typeof box.name !== 'string' || !SAFE_ID_RE.test(box.name)) continue;
    const minSrc = box.min_m ?? box.min;
    const maxSrc = box.max_m ?? box.max;
    if (
      !Array.isArray(minSrc) ||
      !Array.isArray(maxSrc) ||
      minSrc.length !== 3 ||
      maxSrc.length !== 3 ||
      !Number.isFinite(minSrc[0]) ||
      !Number.isFinite(minSrc[1]) ||
      !Number.isFinite(minSrc[2]) ||
      !Number.isFinite(maxSrc[0]) ||
      !Number.isFinite(maxSrc[1]) ||
      !Number.isFinite(maxSrc[2])
    ) {
      continue;
    }
    const min: [number, number, number] = [minSrc[0], minSrc[1], minSrc[2]];
    const max: [number, number, number] = [maxSrc[0], maxSrc[1], maxSrc[2]];
    if (min[0] >= max[0] || min[1] >= max[1] || min[2] >= max[2]) continue;
    customByName.set(box.name, {
      name: box.name,
      min,
      max,
      min_m: [...min] as [number, number, number],
      max_m: [...max] as [number, number, number],
    });
  }

  let stripped = stripNamedBody(rawXml, 'feeder_shuttle_base');
  stripped = stripNamedBody(stripped, 'aoi_gantry');
  stripped = stripNamedGeom(stripped, 'divider_wall');
  stripped = stripped
    .replace(/<geom\b[^>]*\bname\s*=\s*["']custom_keepout__[^"']*["'][^>]*\/>/g, '')
    .replace(/<geom\b[^>]*\bname\s*=\s*["']custom_keepout__[^"']*["'][^>]*>[\s\S]*?<\/geom>/g, '');

  const snippets: string[] = [];

  const customDivider = customByName.get('divider_wall');
  if (customDivider) {
    const cx = round5((customDivider.min[0] + customDivider.max[0]) / 2);
    const cy = round5((customDivider.min[1] + customDivider.max[1]) / 2);
    const cz = round5((customDivider.min[2] + customDivider.max[2]) / 2);
    const hx = round5((customDivider.max[0] - customDivider.min[0]) / 2);
    const hy = round5((customDivider.max[1] - customDivider.min[1]) / 2);
    const hz = round5((customDivider.max[2] - customDivider.min[2]) / 2);
    snippets.push(
      `    <geom name="divider_wall" type="box" pos="${cx} ${cy} ${cz}" size="${hx} ${hy} ${hz}" rgba="0.40 0.42 0.46 1"/>`
    );
  } else if (normalizedScene.dividerHeightMm > 0) {
    const halfZM = round4(normalizedScene.dividerHeightMm / 2000);
    const [wx, wy] = layout.wallXY;
    const [hx, hy] = layout.wallHalfXY;
    snippets.push(
      `    <geom name="divider_wall" type="box" pos="${wx} ${wy} ${halfZM}" size="${hx} ${hy} ${halfZM}" rgba="0.40 0.42 0.46 1"/>`
    );
  }

  if (normalizedScene.aoiColumnEnabled && layout.aoiPos) {
    const [ax, ay, az] = layout.aoiPos;
    const customAoi = customByName.get('aoi_column');
    snippets.push(
      `    <body name="aoi_gantry" pos="${ax} ${ay} ${az}">\n` +
        (customAoi
          ? ''
          : `      <geom name="aoi_column" type="box" pos="0 0 0.075" size="0.022 0.015 0.075" rgba="0.20 0.23 0.28 1"/>\n`) +
        `      <geom name="aoi_scanner_head" type="box" pos="-0.008 0 0.146" size="0.026 0.018 0.009" rgba="0.14 0.45 0.72 1" contype="0" conaffinity="0"/>\n` +
        `    </body>`
    );
  }

  if (normalizedScene.shuttleMode !== 'off' && layout.shuttleBasePos) {
    const [sx, sy, sz] = layout.shuttleBasePos;
    snippets.push(
      `    <body name="feeder_shuttle_base" pos="${sx} ${sy} ${sz}">\n` +
        `      <geom name="shuttle_housing" type="box" pos="0 0 0.052" size="0.022 0.020 0.052" rgba="0.22 0.25 0.30 1" contype="0" conaffinity="0"/>\n` +
        `      <body name="feeder_shuttle_arm" pos="0.022 0 0.102">\n` +
        `        <joint name="shuttle_slide" type="slide" axis="1 0 0" range="0 0.055" damping="4.0"/>\n` +
        `        <inertial pos="0.016 0 0" mass="0.25" diaginertia="2e-5 2e-5 2e-5"/>\n` +
        `        <geom name="shuttle_arm" type="box" pos="0.016 0 0" size="0.018 0.014 0.012" rgba="0.92 0.62 0.10 1" contype="0" conaffinity="0"/>\n` +
        `      </body>\n` +
        `    </body>`
    );
  }

  let customGeomIdx = 0;
  for (const [boxName, box] of customByName.entries()) {
    if (boxName === 'divider_wall') continue;
    const cx = round5((box.min[0] + box.max[0]) / 2);
    const cy = round5((box.min[1] + box.max[1]) / 2);
    const cz = round5((box.min[2] + box.max[2]) / 2);
    const hx = round5((box.max[0] - box.min[0]) / 2);
    const hy = round5((box.max[1] - box.min[1]) / 2);
    const hz = round5((box.max[2] - box.min[2]) / 2);
    const privateName = `${CUSTOM_KEEPOUT_GEOM_PREFIX}${customGeomIdx++}_${boxName}`;
    snippets.push(
      `    <geom name="${privateName}" type="box" pos="${cx} ${cy} ${cz}" size="${hx} ${hy} ${hz}" rgba="0.72 0.28 0.24 0.55"/>`
    );
  }

  const closeIdx = stripped.lastIndexOf(closingTag);
  const injection = snippets.length > 0 ? `\n${snippets.join('\n')}\n  ` : '';
  const xml = stripped.slice(0, closeIdx) + injection + stripped.slice(closeIdx);

  const byName = new Map<string, KeepoutBoxSpec>();
  for (const box of baseKeepouts) {
    const id = (box as KeepoutBoxSpec & { id?: string }).id;
    if (DYNAMIC_KEEPOUT_NAMES.has(box.name) || (id && DYNAMIC_KEEPOUT_NAMES.has(id))) continue;
    const min = [...(box.min ?? box.min_m ?? [0, 0, 0])] as [number, number, number];
    const max = [...(box.max ?? box.max_m ?? [0, 0, 0])] as [number, number, number];
    const cloned: KeepoutBoxSpec = { name: box.name, min, max };
    if (box.min_m) cloned.min_m = [...box.min_m] as [number, number, number];
    if (box.max_m) cloned.max_m = [...box.max_m] as [number, number, number];
    byName.set(cloned.name, cloned);
  }

  if (normalizedScene.dividerHeightMm > 0) {
    const heightM = normalizedScene.dividerHeightMm / 1000;
    const [wx, wy] = layout.wallXY;
    const [hx, hy] = layout.wallHalfXY;
    byName.set('divider_wall', {
      name: 'divider_wall',
      min: [round4(wx - hx), round4(wy - hy), 0],
      max: [round4(wx + hx), round4(wy + hy), round4(heightM + 0.005)],
    });
  }

  if (normalizedScene.aoiColumnEnabled && layout.aoiPos) {
    const [ax, ay] = layout.aoiPos;
    byName.set('aoi_column', {
      name: 'aoi_column',
      min: [round4(ax - 0.024), round4(ay - 0.017), 0],
      max: [round4(ax + 0.026), round4(ay + 0.017), 0.155],
    });
  }

  for (const [boxName, customBox] of customByName.entries()) {
    byName.set(boxName, customBox);
  }

  const finalKeepouts = Array.from(byName.values());
  if (finalKeepouts.length > MAX_KEEPOUT_BOXES) {
    throw new Error(
      `Merged keepout box count (${finalKeepouts.length}) exceeds maximum of ${MAX_KEEPOUT_BOXES}.`
    );
  }

  return { xml, keepouts: finalKeepouts, normalizedScene };
}

function buildSandboxControlPoints(
  templateId: SandboxTemplateId | (string & {}),
  blocks: SandboxBlock[],
  scene: SandboxSceneSpec,
  config: JobRunConfig,
  baseControlPoints: SandboxBaseControlPoints
): {
  pts: Array<[number, number, number]>;
  normalizedScene: SandboxSceneSpec;
  viaZ: number;
  isBypass: boolean;
  liftControlIdx: number;
  crossEndControlIdx: number;
} {
  const tid = resolveTemplateId(templateId);
  const normalizedScene = normalizeSandboxSceneForTemplate(tid, scene);
  const layout = getTemplateObstacleLayout(tid);

  const viaBlock = blocks.find((b) => b.kind === 'via');
  const viaZ = viaBlock
    ? resolveViaZFromBlock(viaBlock, viaBlock.clearance === 'low' ? 0.06 : 0.11)
    : normalizedScene.dividerHeightMm > 0
      ? SKIP_VIA_COLLISION_Z_M
      : (config.viaPointZ ?? 0.11);
  const isBypass = viaBlock?.clearance === 'bypass';

  const hasAoi = blocks.some((b) => b.kind === 'station' && b.station === 'aoi');
  const hasDwell = blocks.some(
    (b) => b.kind === 'station' && (b.station ?? 'dwell') === 'dwell' && (b.dwellS ?? 1.5) > 0
  );

  const placeBlocks = blocks.filter((b) => b.kind === 'place');
  const hasNgBlock = placeBlocks.some((b) => b.target === 'ng_bin');
  const onlyNgPlace = placeBlocks.length > 0 && placeBlocks.every((b) => b.target === 'ng_bin');
  const targetPlace =
    baseControlPoints.ng && ((hasNgBlock && normalizedScene.ngRatePct === 100) || onlyNgPlace)
      ? baseControlPoints.ng
      : baseControlPoints.place;

  const { pick } = baseControlPoints;
  const pickHoverZ = Math.max(viaZ, pick[2] + 0.05);
  const placeHoverZ = Math.max(viaZ, targetPlace[2] + 0.05);

  const pts: Array<[number, number, number]> = [
    [0.0, 0.0, Math.max(0.15, viaZ)],
    [pick[0], pick[1], pickHoverZ],
    [pick[0], pick[1], pick[2]],
    [pick[0], pick[1], viaZ],
  ];
  const liftControlIdx = 3;

  if (isBypass) {
    const [wp0, wp1] = layout.bypassWaypoints;
    const bypassZ =
      normalizedScene.dividerHeightMm > 0
        ? Math.min(
            0.175,
            Math.max(viaZ, normalizedScene.dividerHeightMm / 1000 + (tid === 'template_coffee' ? 0.085 : 0.045))
          )
        : viaZ;
    pts.push([wp0[0], wp0[1], bypassZ], [wp1[0], wp1[1], bypassZ]);
  }

  if (hasDwell) {
    const stationPts = TEMPLATE_STATION_POINTS[tid];
    for (const sp of stationPts) {
      pts.push([sp[0], sp[1], Math.max(viaZ, sp[2] + 0.05)], [sp[0], sp[1], sp[2]], [sp[0], sp[1], viaZ]);
    }
  } else if (hasAoi && layout.aoiPos) {
    pts.push([layout.aoiPos[0], layout.aoiPos[1], Math.max(viaZ, 0.16)]);
  }

  const crossEndControlIdx = pts.length;
  pts.push([targetPlace[0], targetPlace[1], placeHoverZ], [targetPlace[0], targetPlace[1], targetPlace[2]]);

  return { pts, normalizedScene, viaZ, isBypass, liftControlIdx, crossEndControlIdx };
}

function interpolateControlPoints(
  pts: Array<[number, number, number]>,
  stepsPerSegment = 10
): Array<[number, number, number]> {
  const waypoints: Array<[number, number, number]> = [];
  for (let i = 0; i < pts.length - 1; i++) {
    const p1 = pts[i];
    const p2 = pts[i + 1];
    for (let s = 0; s < stepsPerSegment; s++) {
      const frac = s / stepsPerSegment;
      waypoints.push([
        p1[0] + frac * (p2[0] - p1[0]),
        p1[1] + frac * (p2[1] - p1[1]),
        p1[2] + frac * (p2[2] - p1[2]),
      ]);
    }
  }
  waypoints.push([...pts[pts.length - 1]] as [number, number, number]);
  return waypoints;
}

/**
 * Compute the nominal ghost trajectory (`Array<[x, y, z]>`) for a modular sandbox program,
 * matching the waypoint density and return shape of `src/engine/scenePreviews.ts`.
 */
export function computeSandboxGhostTrajectory(
  templateId: SandboxTemplateId | (string & {}),
  blocks: SandboxBlock[],
  scene: SandboxSceneSpec,
  config: JobRunConfig,
  baseControlPoints: SandboxBaseControlPoints
): Array<[number, number, number]> {
  const { pts } = buildSandboxControlPoints(templateId, blocks, scene, config, baseControlPoints);
  return interpolateControlPoints(pts);
}

/**
 * Compute the dynamic ghost trajectory (`Array<[x, y, z]>`) including speed-induced corner sag
 * over any active divider wall, matching `computePreviewDynamicTrajectory` in `scenePreviews.ts`.
 */
export function computeSandboxDynamicTrajectory(
  templateId: SandboxTemplateId | (string & {}),
  blocks: SandboxBlock[],
  scene: SandboxSceneSpec,
  config: JobRunConfig,
  baseControlPoints: SandboxBaseControlPoints
): Array<[number, number, number]> {
  const { pts, normalizedScene, viaZ, isBypass, liftControlIdx, crossEndControlIdx } =
    buildSandboxControlPoints(templateId, blocks, scene, config, baseControlPoints);
  const waypoints = interpolateControlPoints(pts);

  if (normalizedScene.dividerHeightMm <= 0 || isBypass) {
    return waypoints;
  }

  const dyn = computeDynamicClearance(
    viaZ,
    config.speedScale ?? 0.3,
    config.linearSpeedMps ?? 0.05,
    normalizedScene.dividerHeightMm / 1000
  );
  if (dyn.cornerSagM <= 0.001) {
    return waypoints;
  }

  const steps = 10;
  const idxLift = liftControlIdx * steps;
  const idxCrossEnd = Math.min(waypoints.length - 1, crossEndControlIdx * steps);
  const cornerAlpha = Math.min(1, dyn.cornerSagM / 0.04);

  const smoothCorner = (center: number, radius: number) => {
    const lo = Math.max(21, center - radius);
    const hi = Math.min(waypoints.length - 2, center + radius);
    for (let pass = 0; pass < 4; pass++) {
      const prev = waypoints.map((p) => [p[0], p[1], p[2]] as [number, number, number]);
      for (let i = lo; i <= hi; i++) {
        for (let k = 0; k < 3; k++) {
          const avg = 0.25 * prev[i - 1][k] + 0.5 * prev[i][k] + 0.25 * prev[i + 1][k];
          waypoints[i][k] = prev[i][k] + cornerAlpha * (avg - prev[i][k]);
        }
      }
    }
  };

  smoothCorner(idxLift, 4);
  smoothCorner(idxCrossEnd, 4);

  const yStart = pts[liftControlIdx][1];
  const yEnd = pts[Math.min(pts.length - 1, crossEndControlIdx)][1];
  const ySpan = yEnd - yStart || 0.15;
  for (let i = idxLift; i <= idxCrossEnd && i < waypoints.length; i++) {
    const yNorm = Math.max(0, Math.min(1, (waypoints[i][1] - yStart) / ySpan));
    const sagFactor = 4 * yNorm * (1 - yNorm);
    const sagTargetZ = Math.max(0.018, viaZ - dyn.cornerSagM * sagFactor);
    waypoints[i][2] = Math.min(waypoints[i][2], sagTargetZ);
  }

  return waypoints;
}

function isPlainObject(value: unknown): value is Record<string, unknown> {
  if (typeof value !== 'object' || value === null || Array.isArray(value)) return false;
  const proto = Object.getPrototypeOf(value);
  return proto === Object.prototype || proto === null;
}

function isFiniteInRange(value: unknown, min: number, max: number): value is number {
  return typeof value === 'number' && Number.isFinite(value) && value >= min && value <= max;
}

function failInvalid(error: string): SandboxPatchValidationResult {
  return { ok: false, code: 'INVALID_PATCH', error };
}

function failUnsupported(error: string): SandboxPatchValidationResult {
  return { ok: false, code: 'UNSUPPORTED_CAPABILITY', error };
}

/**
 * Deeply validate and clone an untrusted sandbox patch atomically without mutating caller inputs.
 * Rejects unknown keys, invalid enums, out-of-range numbers, empty/oversized block lists,
 * and obstacles unsupported by the target template.
 */
export function validateSandboxPatch(
  rawPatch: unknown,
  currentTemplateId: SandboxTemplateId | (string & {})
): SandboxPatchValidationResult {
  if (!isPlainObject(rawPatch)) {
    return failInvalid('Patch payload must be a plain object.');
  }

  for (const key of Object.keys(rawPatch)) {
    if (!ALLOWED_PATCH_KEYS.has(key)) {
      return failInvalid(`Unknown top-level patch key: '${key}'.`);
    }
  }

  let targetTemplateId: SandboxTemplateId;
  if (rawPatch.templateId !== undefined) {
    if (typeof rawPatch.templateId !== 'string' || !isSandboxTemplateId(rawPatch.templateId)) {
      return failInvalid(`Invalid templateId: '${String(rawPatch.templateId)}'.`);
    }
    targetTemplateId = rawPatch.templateId;
  } else {
    if (!isSandboxTemplateId(currentTemplateId)) {
      return failInvalid(`Unknown current templateId: '${String(currentTemplateId)}'.`);
    }
    targetTemplateId = currentTemplateId;
  }

  const out: SandboxPatch = {};
  if (rawPatch.templateId !== undefined) out.templateId = targetTemplateId;

  if (rawPatch.toolId !== undefined) {
    if (typeof rawPatch.toolId !== 'string' || !SAFE_ID_RE.test(rawPatch.toolId)) {
      return failInvalid('toolId must match /^[A-Za-z0-9_-]{1,64}$/.');
    }
    out.toolId = rawPatch.toolId;
  }

  if (rawPatch.speedScale !== undefined) {
    if (!isFiniteInRange(rawPatch.speedScale, 0.05, 1.0)) {
      return failInvalid('speedScale must be a finite number between 0.05 and 1.0.');
    }
    out.speedScale = rawPatch.speedScale;
  }

  if (rawPatch.linearSpeedMps !== undefined) {
    if (!isFiniteInRange(rawPatch.linearSpeedMps, 0.01, 0.25)) {
      return failInvalid('linearSpeedMps must be a finite number between 0.01 and 0.25.');
    }
    out.linearSpeedMps = rawPatch.linearSpeedMps;
  }

  if (rawPatch.viaPointZ !== undefined) {
    if (!isFiniteInRange(rawPatch.viaPointZ, 0.02, 0.22)) {
      return failInvalid('viaPointZ must be a finite number between 0.02 and 0.22.');
    }
    out.viaPointZ = rawPatch.viaPointZ;
  }

  if (rawPatch.dwellS !== undefined) {
    if (!isFiniteInRange(rawPatch.dwellS, 0, 5.0)) {
      return failInvalid('dwellS must be a finite number between 0 and 5.0.');
    }
    out.dwellS = rawPatch.dwellS;
  }

  if (rawPatch.ngSorting !== undefined) {
    if (typeof rawPatch.ngSorting !== 'boolean') return failInvalid('ngSorting must be a boolean.');
    out.ngSorting = rawPatch.ngSorting;
  }

  if (rawPatch.keepoutActive !== undefined) {
    if (typeof rawPatch.keepoutActive !== 'boolean') return failInvalid('keepoutActive must be a boolean.');
    out.keepoutActive = rawPatch.keepoutActive;
  }

  if (rawPatch.collisionGuard !== undefined) {
    if (typeof rawPatch.collisionGuard !== 'boolean') return failInvalid('collisionGuard must be a boolean.');
    out.collisionGuard = rawPatch.collisionGuard;
  }

  const caps = TEMPLATE_CAPABILITIES[targetTemplateId];

  if (out.ngSorting === true && !caps.supportsNg) {
    return failUnsupported(`Template '${targetTemplateId}' does not support NG sorting.`);
  }

  if (rawPatch.scene !== undefined) {
    if (!isPlainObject(rawPatch.scene)) {
      return failInvalid('scene must be a plain object.');
    }
    for (const key of Object.keys(rawPatch.scene)) {
      if (!ALLOWED_SCENE_KEYS.has(key)) {
        return failInvalid(`Unknown scene key: '${key}'.`);
      }
    }

    const clonedScene: Partial<SandboxSceneSpec> = {};

    if (rawPatch.scene.dividerHeightMm !== undefined) {
      if (
        typeof rawPatch.scene.dividerHeightMm !== 'number' ||
        !(VALID_DIVIDER_HEIGHTS as readonly number[]).includes(rawPatch.scene.dividerHeightMm)
      ) {
        return failInvalid(
          `Invalid dividerHeightMm: '${String(rawPatch.scene.dividerHeightMm)}'.`
        );
      }
      if (rawPatch.scene.dividerHeightMm > caps.maxDividerMm) {
        return failUnsupported(
          `Template '${targetTemplateId}' supports dividerHeightMm <= ${caps.maxDividerMm}mm (requested ${rawPatch.scene.dividerHeightMm}mm).`
        );
      }
      clonedScene.dividerHeightMm = rawPatch.scene.dividerHeightMm as DividerHeightMm;
    }

    if (rawPatch.scene.aoiColumnEnabled !== undefined) {
      if (typeof rawPatch.scene.aoiColumnEnabled !== 'boolean') {
        return failInvalid('aoiColumnEnabled must be a boolean.');
      }
      if (rawPatch.scene.aoiColumnEnabled && !caps.supportsAoi) {
        return failUnsupported(`Template '${targetTemplateId}' does not support AOI column.`);
      }
      clonedScene.aoiColumnEnabled = rawPatch.scene.aoiColumnEnabled;
    }

    if (rawPatch.scene.shuttleMode !== undefined) {
      if (
        typeof rawPatch.scene.shuttleMode !== 'string' ||
        !(VALID_SHUTTLE_MODES as readonly string[]).includes(rawPatch.scene.shuttleMode)
      ) {
        return failInvalid(`Invalid shuttleMode: '${String(rawPatch.scene.shuttleMode)}'.`);
      }
      if (rawPatch.scene.shuttleMode !== 'off' && !caps.supportsShuttle) {
        return failUnsupported(`Template '${targetTemplateId}' does not support feeder shuttle.`);
      }
      clonedScene.shuttleMode = rawPatch.scene.shuttleMode as ShuttleMode;
    }

    if (rawPatch.scene.jitterMm !== undefined) {
      if (
        typeof rawPatch.scene.jitterMm !== 'number' ||
        !(VALID_JITTER_LEVELS as readonly number[]).includes(rawPatch.scene.jitterMm)
      ) {
        return failInvalid(`Invalid jitterMm: '${String(rawPatch.scene.jitterMm)}'.`);
      }
      if (rawPatch.scene.jitterMm > 0 && !caps.supportsJitter) {
        return failUnsupported(`Template '${targetTemplateId}' does not support workpiece jitter.`);
      }
      clonedScene.jitterMm = rawPatch.scene.jitterMm as JitterLevelMm;
    }

    if (rawPatch.scene.ngRatePct !== undefined) {
      if (
        typeof rawPatch.scene.ngRatePct !== 'number' ||
        !(VALID_NG_RATES as readonly number[]).includes(rawPatch.scene.ngRatePct)
      ) {
        return failInvalid(`Invalid ngRatePct: '${String(rawPatch.scene.ngRatePct)}'.`);
      }
      if (rawPatch.scene.ngRatePct > 0 && !caps.supportsNg) {
        return failUnsupported(`Template '${targetTemplateId}' does not support NG sorting.`);
      }
      clonedScene.ngRatePct = rawPatch.scene.ngRatePct as NgRatePct;
    }

    out.scene = clonedScene;
  }

  if (rawPatch.blocks !== undefined) {
    if (!Array.isArray(rawPatch.blocks)) {
      return failInvalid('blocks must be an array.');
    }
    if (rawPatch.blocks.length === 0 || rawPatch.blocks.length > MAX_SANDBOX_BLOCKS) {
      return failInvalid(`blocks must contain between 1 and ${MAX_SANDBOX_BLOCKS} items.`);
    }

    const clonedBlocks: SandboxBlock[] = [];
    const seenIds = new Set<string>();

    for (let i = 0; i < rawPatch.blocks.length; i++) {
      const rawBlock = rawPatch.blocks[i];
      if (!isPlainObject(rawBlock)) {
        return failInvalid(`blocks[${i}] must be a plain object.`);
      }
      for (const key of Object.keys(rawBlock)) {
        if (!ALLOWED_BLOCK_KEYS.has(key)) {
          return failInvalid(`Unknown key '${key}' in blocks[${i}].`);
        }
      }

      if (typeof rawBlock.id !== 'string' || !SAFE_ID_RE.test(rawBlock.id)) {
        return failInvalid(`blocks[${i}].id must match /^[A-Za-z0-9_-]{1,64}$/.`);
      }
      if (seenIds.has(rawBlock.id)) {
        return failInvalid(`Duplicate block id '${rawBlock.id}' in blocks[${i}].`);
      }
      seenIds.add(rawBlock.id);

      if (
        typeof rawBlock.kind !== 'string' ||
        !(VALID_BLOCK_KINDS as readonly string[]).includes(rawBlock.kind)
      ) {
        return failInvalid(`Invalid block kind '${String(rawBlock.kind)}' in blocks[${i}].`);
      }

      const clonedBlock: SandboxBlock = {
        id: rawBlock.id,
        kind: rawBlock.kind as SandboxBlockKind,
      };

      if (rawBlock.vision !== undefined) {
        if (
          typeof rawBlock.vision !== 'string' ||
          !(VALID_VISION_MODES as readonly string[]).includes(rawBlock.vision)
        ) {
          return failInvalid(`Invalid vision '${String(rawBlock.vision)}' in blocks[${i}].`);
        }
        clonedBlock.vision = rawBlock.vision as SandboxVisionMode;
      }

      if (rawBlock.targetLabel !== undefined) {
        if (typeof rawBlock.targetLabel !== 'string') {
          return failInvalid(`blocks[${i}].targetLabel must be a string.`);
        }
        const trimmedLabel = rawBlock.targetLabel.trim();
        if (trimmedLabel.length > 0) {
          if (!SAFE_LABEL_RE.test(trimmedLabel)) {
            return failInvalid(
              `blocks[${i}].targetLabel must match /^[A-Za-z0-9 _.-]{1,64}$/.`
            );
          }
          clonedBlock.targetLabel = trimmedLabel;
        }
      }

      if (rawBlock.station !== undefined) {
        if (
          typeof rawBlock.station !== 'string' ||
          !(VALID_STATION_KINDS as readonly string[]).includes(rawBlock.station)
        ) {
          return failInvalid(`Invalid station '${String(rawBlock.station)}' in blocks[${i}].`);
        }
        if (rawBlock.station === 'aoi' && !caps.supportsAoi) {
          return failUnsupported(`Template '${targetTemplateId}' does not support AOI station.`);
        }
        clonedBlock.station = rawBlock.station as 'aoi' | 'dwell';
      }

      if (rawBlock.dwellS !== undefined) {
        if (!isFiniteInRange(rawBlock.dwellS, 0, 5.0)) {
          return failInvalid(`blocks[${i}].dwellS must be between 0 and 5.0.`);
        }
        clonedBlock.dwellS = rawBlock.dwellS;
      }

      if (rawBlock.viaZ !== undefined) {
        if (!isFiniteInRange(rawBlock.viaZ, 0.02, 0.22)) {
          return failInvalid(`blocks[${i}].viaZ must be between 0.02 and 0.22.`);
        }
        clonedBlock.viaZ = rawBlock.viaZ;
      }

      if (rawBlock.clearance !== undefined) {
        if (
          typeof rawBlock.clearance !== 'string' ||
          !(VALID_VIA_CLEARANCES as readonly string[]).includes(rawBlock.clearance)
        ) {
          return failInvalid(`Invalid clearance '${String(rawBlock.clearance)}' in blocks[${i}].`);
        }
        clonedBlock.clearance = rawBlock.clearance as SandboxViaClearance;
      }

      if (rawBlock.target !== undefined) {
        if (
          typeof rawBlock.target !== 'string' ||
          !(VALID_BLOCK_TARGETS as readonly string[]).includes(rawBlock.target)
        ) {
          return failInvalid(`Invalid target '${String(rawBlock.target)}' in blocks[${i}].`);
        }
        if (rawBlock.target === 'ng_bin' && !caps.supportsNg) {
          return failUnsupported(`Template '${targetTemplateId}' does not support NG bin routing.`);
        }
        clonedBlock.target = rawBlock.target as SandboxBlockTarget;
      }

      clonedBlocks.push(clonedBlock);
    }

    out.blocks = clonedBlocks;
  }

  return { ok: true, patch: out };
}
