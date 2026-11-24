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
  SandboxBlock as BaseSandboxBlock,
  SandboxBlockKind as BaseSandboxBlockKind,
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

export type SandboxNgCondition = 'ng' | 'not_holding' | 'detect_fail';

export interface SandboxMovePoseBlock {
  id: string;
  kind: 'move_pose';
  pose: string;
  speed_scale?: number;
}

export interface SandboxBranchNgBlock {
  id: string;
  kind: 'branch_ng';
  condition?: SandboxNgCondition;
  ng_pose?: string;
  ok_pose?: string;
  speed_scale?: number;
}

export type SandboxBlock = BaseSandboxBlock | SandboxMovePoseBlock | SandboxBranchNgBlock;
export type SandboxBlockKind = SandboxBlock['kind'];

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
  'template_module_assembly',
  'template_dual_cable',
];

const VALID_DIVIDER_HEIGHTS: readonly DividerHeightMm[] = [0, 50, 80, 110];
const VALID_SHUTTLE_MODES: readonly ShuttleMode[] = ['off', 'normal', 'fast'];
const VALID_JITTER_LEVELS: readonly JitterLevelMm[] = [0, 15, 28];
const VALID_NG_RATES: readonly NgRatePct[] = [0, 30, 100];
const VALID_BLOCK_KINDS: readonly SandboxBlockKind[] = [
  'detect',
  'pick',
  'via',
  'station',
  'place',
  'move_pose',
  'branch_ng',
];
const VALID_VISION_MODES: readonly SandboxVisionMode[] = ['fixed', 'rgb', 'yolo'];
const VALID_STATION_KINDS = ['aoi', 'dwell'] as const;
const VALID_VIA_CLEARANCES: readonly SandboxViaClearance[] = ['low', 'high', 'bypass'];
const VALID_BLOCK_TARGETS: readonly SandboxBlockTarget[] = ['primary', 'ng_bin', 'tray'];
const VALID_NG_CONDITIONS: readonly SandboxNgCondition[] = ['ng', 'not_holding', 'detect_fail'];

const CANONICAL_POSE_ALIASES: Record<string, string> = {
  home: 'home',
  scan: 'scan',
  pick: 'pick_target',
  pick_target: 'pick_target',
  place: 'primary',
  primary: 'primary',
  ng_bin: 'bin_ng',
  bin_ng: 'bin_ng',
  tray: 'tray',
};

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
  'pose',
  'speed_scale',
  'condition',
  'ng_pose',
  'ok_pose',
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
  template_module_assembly: {
    maxDividerMm: 80,
    supportsAoi: false,
    supportsShuttle: false,
    supportsJitter: true,
    supportsNg: false,
  },
  template_dual_cable: {
    maxDividerMm: 80,
    supportsAoi: false,
    supportsShuttle: false,
    supportsJitter: true,
    supportsNg: false,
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
  template_module_assembly: {
    wallXY: [0.26, -0.01],
    wallHalfXY: [0.065, 0.004],
    aoiPos: null,
    shuttleBasePos: null,
    bypassWaypoints: [
      [0.19, -0.06],
      [0.19, 0.05],
    ],
    shuttleCorridorY: null,
  },
  template_dual_cable: {
    wallXY: [0.26, -0.01],
    wallHalfXY: [0.065, 0.004],
    aoiPos: null,
    shuttleBasePos: null,
    bypassWaypoints: [
      [0.19, -0.06],
      [0.19, 0.05],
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
  template_module_assembly: [
    [0.26, 0.07, 0.028],
    [0.265, 0.07, 0.054],
  ],
  template_dual_cable: [
    [0.27, 0.01, 0.022],
    [0.27, -0.05, 0.022],
  ],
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
    case 'template_module_assembly':
      return 'joint_bracket';
    case 'template_dual_cable':
      return 'cable_plug_tip';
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

/** Clamp first-run speed scale for move_pose / branch_ng blocks to safe range [0.1, 0.5]. */
export function clampFirstRunMoveSpeed(value: unknown, fallback = 0.3): number {
  const num = typeof value === 'number' && Number.isFinite(value) ? value : fallback;
  return Math.min(0.5, Math.max(0.1, Number(num.toFixed(4))));
}

/** Resolve canonical pose role alias or preserve a valid custom saved pose name. */
export function resolveSandboxPoseName(poseOrRole: unknown, fallback = 'primary'): string {
  const raw = typeof poseOrRole === 'string' ? poseOrRole.trim() : '';
  if (!raw) return fallback;
  if (Object.prototype.hasOwnProperty.call(CANONICAL_POSE_ALIASES, raw)) {
    return CANONICAL_POSE_ALIASES[raw];
  }
  return SAFE_ID_RE.test(raw) ? raw : fallback;
}

/** Instantiate a fresh modular sandbox block with sensible template-aware defaults and a unique ID. */
export function createSandboxBlock(
  kind: BaseSandboxBlockKind,
  templateId?: SandboxTemplateId | (string & {}),
  overrides?: Partial<Omit<BaseSandboxBlock, 'id' | 'kind'>>
): BaseSandboxBlock;
export function createSandboxBlock(
  kind: 'move_pose',
  templateId?: SandboxTemplateId | (string & {}),
  overrides?: Partial<Omit<SandboxMovePoseBlock, 'id' | 'kind'>>
): SandboxMovePoseBlock;
export function createSandboxBlock(
  kind: 'branch_ng',
  templateId?: SandboxTemplateId | (string & {}),
  overrides?: Partial<Omit<SandboxBranchNgBlock, 'id' | 'kind'>>
): SandboxBranchNgBlock;
export function createSandboxBlock(
  kind: SandboxBlockKind,
  templateId?: SandboxTemplateId | (string & {}),
  overrides?: Record<string, unknown>
): SandboxBlock;
export function createSandboxBlock(
  kind: SandboxBlockKind,
  templateId?: SandboxTemplateId | (string & {}),
  overrides?: Record<string, unknown>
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
    case 'move_pose':
      base = { id, kind, pose: 'scan', speed_scale: 0.3 };
      break;
    case 'branch_ng':
      base = {
        id,
        kind,
        condition: 'ng',
        ng_pose: 'bin_ng',
        ok_pose: 'primary',
        speed_scale: 0.3,
      };
      break;
  }

  return (overrides ? { ...base, ...overrides, id, kind } : base) as SandboxBlock;
}

/** Return the ordered default modular block pipeline that passes out of the box for a template. */
export function defaultBlocksForTemplate(
  templateId: SandboxTemplateId | (string & {})
): BaseSandboxBlock[] {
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
    case 'template_module_assembly':
    case 'template_dual_cable':
      return [
        createSandboxBlock('detect', tid, { vision: 'yolo' }),
        createSandboxBlock('pick', tid),
        createSandboxBlock('station', tid, { station: 'dwell', dwellS: 1.0 }),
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
    case 'move_pose': {
      const pose = block.pose?.trim() || 'scan';
      return isZh ? `移动至点位 (${pose})` : `Move Pose (${pose})`;
    }
    case 'branch_ng': {
      const cond = block.condition ?? 'ng';
      const ngPose = block.ng_pose?.trim() || 'bin_ng';
      return isZh ? `NG 条件分支 (${cond} → ${ngPose})` : `Branch NG (${cond} → ${ngPose})`;
    }
  }
}

function resolveViaZFromBlock(viaBlock: SandboxBlock | undefined, fallbackZ = 0.11): number {
  if (!viaBlock || viaBlock.kind !== 'via') return fallbackZ;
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
  const detectBlock = clonedBlocks.find(
    (b): b is BaseSandboxBlock => b.kind === 'detect'
  );
  const visionMode: SandboxVisionMode = detectBlock?.vision ?? 'fixed';
  const pickVision = VISION_MODE_TO_PICK_VISION[visionMode];
  const mappedVision = PICK_VISION_PATCH_MAP[pickVision];

  // 2. Via / Path
  const viaBlock = clonedBlocks.find(
    (b): b is BaseSandboxBlock => b.kind === 'via'
  );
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
    (b): b is BaseSandboxBlock =>
      b.kind === 'station' && (b.station ?? 'dwell') === 'dwell'
  );
  const aoiBlock = clonedBlocks.find(
    (b): b is BaseSandboxBlock =>
      b.kind === 'station' && b.station === 'aoi'
  );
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
  const hasNgPlace = clonedBlocks.some(
    (b) => (b.kind === 'place' && b.target === 'ng_bin') || b.kind === 'branch_ng'
  );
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
    sandboxBlocks: clonedBlocks as unknown as BaseSandboxBlock[],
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
      const existing = next[detectIdx] as BaseSandboxBlock;
      next[detectIdx] = { ...existing, vision };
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
      const existing = next[viaIdx] as BaseSandboxBlock;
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
      const existing = next[anyStationIdx] as BaseSandboxBlock;
      next[anyStationIdx] = { ...existing, dwellS: targetDwell };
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
        const existing = next[ngIndices[0]] as BaseSandboxBlock;
        next[ngIndices[0]] = { ...existing, target: 'primary' };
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
        `      <geom name="shuttle_housing" type="box" pos="0 0 0.052" size="0.022 0.020 0.052" rgba="0.22 0.25 0.30 1" contype="1" conaffinity="1"/>\n` +
        `      <body name="feeder_shuttle_arm" pos="0.022 0 0.102">\n` +
        `        <joint name="shuttle_slide" type="slide" axis="1 0 0" range="0 0.055" damping="4.0"/>\n` +
        `        <inertial pos="0.016 0 0" mass="0.25" diaginertia="2e-5 2e-5 2e-5"/>\n` +
        `        <geom name="shuttle_arm" type="box" pos="0.016 0 0" size="0.018 0.014 0.012" rgba="0.92 0.62 0.10 1" contype="1" conaffinity="1"/>\n` +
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

  const viaBlock = blocks.find((b): b is BaseSandboxBlock => b.kind === 'via');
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

  const placeBlocks = blocks.filter(
    (b): b is BaseSandboxBlock => b.kind === 'place'
  );
  const hasBranchNg = blocks.some((b) => b.kind === 'branch_ng');
  const hasNgBlock = placeBlocks.some((b) => b.target === 'ng_bin') || hasBranchNg;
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

function failInvalid(error: string): { ok: false; code: 'INVALID_PATCH'; error: string } {
  return { ok: false, code: 'INVALID_PATCH', error };
}

function failUnsupported(error: string): { ok: false; code: 'UNSUPPORTED_CAPABILITY'; error: string } {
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
    if (!isFiniteInRange(rawPatch.speedScale, 0.1, 1.0)) {
      return failInvalid('speedScale must be a finite number between 0.1 and 1.0.');
    }
    out.speedScale = rawPatch.speedScale;
  }

  if (rawPatch.linearSpeedMps !== undefined) {
    if (!isFiniteInRange(rawPatch.linearSpeedMps, 0.005, 0.15)) {
      return failInvalid('linearSpeedMps must be a finite number between 0.005 and 0.15.');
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
    const blocksRes = validateSandboxBlocks(rawPatch.blocks, targetTemplateId);
    if (!blocksRes.ok) {
      return blocksRes;
    }
    out.blocks = blocksRes.blocks as unknown as BaseSandboxBlock[];
  }

  return { ok: true, patch: out };
}

function validateOptionalBlockSpeedScale(
  rawSpeed: unknown,
  idx: number
): { ok: true; value: number | undefined } | { ok: false; code: 'INVALID_PATCH'; error: string } {
  if (rawSpeed === undefined) return { ok: true, value: undefined };
  if (typeof rawSpeed !== 'number' || !Number.isFinite(rawSpeed) || rawSpeed <= 0 || rawSpeed > 1.0) {
    return failInvalid(`blocks[${idx}].speed_scale must be a finite number in (0, 1.0].`);
  }
  return { ok: true, value: clampFirstRunMoveSpeed(rawSpeed) };
}

function validatePoseField(
  rawPose: unknown,
  idx: number,
  field: string
): { ok: true; value: string } | { ok: false; code: 'INVALID_PATCH'; error: string } {
  if (typeof rawPose !== 'string' || !SAFE_ID_RE.test(rawPose.trim())) {
    return failInvalid(`blocks[${idx}].${field} must match /^[A-Za-z0-9_-]{1,64}$/.`);
  }
  return { ok: true, value: rawPose.trim() };
}

/** Validate and normalize an untrusted array of modular sandbox blocks without mutating inputs. */
export function validateSandboxBlocks(
  rawBlocks: unknown,
  currentTemplateId: SandboxTemplateId | (string & {})
): { ok: true; blocks: SandboxBlock[] } | { ok: false; code: 'INVALID_PATCH' | 'UNSUPPORTED_CAPABILITY'; error: string } {
  const targetTemplateId: SandboxTemplateId = isSandboxTemplateId(currentTemplateId)
    ? currentTemplateId
    : 'template_pcb';
  const caps = TEMPLATE_CAPABILITIES[targetTemplateId];

  if (!Array.isArray(rawBlocks)) {
    return failInvalid('blocks must be an array.');
  }
  if (rawBlocks.length === 0 || rawBlocks.length > MAX_SANDBOX_BLOCKS) {
    return failInvalid(`blocks must contain between 1 and ${MAX_SANDBOX_BLOCKS} items.`);
  }

  const clonedBlocks: SandboxBlock[] = [];
  const seenIds = new Set<string>();

  for (let i = 0; i < rawBlocks.length; i++) {
    const rawBlock = rawBlocks[i];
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

    if (rawBlock.kind === 'move_pose') {
      const poseRes = validatePoseField(rawBlock.pose, i, 'pose');
      if (!poseRes.ok) return poseRes;
      const speedRes = validateOptionalBlockSpeedScale(rawBlock.speed_scale, i);
      if (!speedRes.ok) return speedRes;
      const moveBlock: SandboxMovePoseBlock = {
        id: rawBlock.id,
        kind: 'move_pose',
        pose: poseRes.value,
        ...(speedRes.value !== undefined ? { speed_scale: speedRes.value } : {}),
      };
      clonedBlocks.push(moveBlock);
      continue;
    }

    if (rawBlock.kind === 'branch_ng') {
      const branchBlock: SandboxBranchNgBlock = {
        id: rawBlock.id,
        kind: 'branch_ng',
      };
      if (rawBlock.condition !== undefined) {
        if (
          typeof rawBlock.condition !== 'string' ||
          !(VALID_NG_CONDITIONS as readonly string[]).includes(rawBlock.condition)
        ) {
          return failInvalid(`Invalid condition '${String(rawBlock.condition)}' in blocks[${i}].`);
        }
        branchBlock.condition = rawBlock.condition as SandboxNgCondition;
      }
      if (rawBlock.ng_pose !== undefined) {
        const ngRes = validatePoseField(rawBlock.ng_pose, i, 'ng_pose');
        if (!ngRes.ok) return ngRes;
        branchBlock.ng_pose = ngRes.value;
      }
      if (rawBlock.ok_pose !== undefined) {
        const okRes = validatePoseField(rawBlock.ok_pose, i, 'ok_pose');
        if (!okRes.ok) return okRes;
        branchBlock.ok_pose = okRes.value;
      }
      const speedRes = validateOptionalBlockSpeedScale(rawBlock.speed_scale, i);
      if (!speedRes.ok) return speedRes;
      if (speedRes.value !== undefined) {
        branchBlock.speed_scale = speedRes.value;
      }
      clonedBlocks.push(branchBlock);
      continue;
    }

    const clonedBlock: BaseSandboxBlock = {
      id: rawBlock.id,
      kind: rawBlock.kind as BaseSandboxBlockKind,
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

  return { ok: true, blocks: clonedBlocks };
}

// ---------------------------------------------------------------------------
// P1-2 (Contract B.3): WASM Sandbox Security, Geometry & Path Validator
// ---------------------------------------------------------------------------

export const SANDBOX_PACK_ID_RE = /^[A-Za-z0-9][A-Za-z0-9_-]{0,63}$/;
export const FULL_SHA256_HEX_RE = /^[0-9a-fA-F]{64}$/;
export const MAX_SANDBOX_XML_BYTES = 512 * 1024; // 524_288
export const MAX_SANDBOX_XML_DEPTH = 32;
export const MAX_TOTAL_PACK_BYTES = 10 * 1024 * 1024; // 10 MiB
export const MAX_SINGLE_MESH_BYTES = 4 * 1024 * 1024; // 4 MiB
export const MAX_PACK_MESH_COUNT = 16;
export const MAX_PACK_TOTAL_VERTICES = 150_000;

export type PackValidationErrorCode =
  | 'INVALID_PACK_ID'
  | 'UNSUPPORTED_FORMAT'
  | 'XML_BUDGET_EXCEEDED'
  | 'INVALID_XML'
  | 'FORBIDDEN_XML'
  | 'PATH_TRAVERSAL'
  | 'PACK_BUDGET_EXCEEDED'
  | 'MESH_BUDGET_EXCEEDED'
  | 'VERTEX_BUDGET_EXCEEDED'
  | 'INVALID_MESH'
  | 'DANGLING_ASSET_REF'
  | 'ASSET_SHA256_MISMATCH'
  | 'PACK_DIGEST_CONFLICT'
  | 'INVALID_DIGEST'
  | 'WASM_NOT_INITIALIZED';

export class PackValidationError extends Error {
  public readonly code: PackValidationErrorCode;

  constructor(code: PackValidationErrorCode, message: string) {
    super(`${code}: ${message}`);
    this.name = 'PackValidationError';
    this.code = code;
  }
}

const textEncoder = new TextEncoder();

// FIPS 180-4 SHA-256 constants for pure-JS fallback when crypto.subtle is unavailable (e.g. HTTP LAN).
const SHA256_K = new Uint32Array([
  0x428a2f98, 0x71374491, 0xb5c0fbcf, 0xe9b5dba5, 0x3956c25b, 0x59f111f1, 0x923f82a4, 0xab1c5ed5,
  0xd807aa98, 0x12835b01, 0x243185be, 0x550c7dc3, 0x72be5d74, 0x80deb1fe, 0x9bdc06a7, 0xc19bf174,
  0xe49b69c1, 0xefbe4786, 0x0fc19dc6, 0x240ca1cc, 0x2de92c6f, 0x4a7484aa, 0x5cb0a9dc, 0x76f988da,
  0x983e5152, 0xa831c66d, 0xb00327c8, 0xbf597fc7, 0xc6e00bf3, 0xd5a79147, 0x06ca6351, 0x14292967,
  0x27b70a85, 0x2e1b2138, 0x4d2c6dfc, 0x53380d13, 0x650a7354, 0x766a0abb, 0x81c2c92e, 0x92722c85,
  0xa2bfe8a1, 0xa81a664b, 0xc24b8b70, 0xc76c51a3, 0xd192e819, 0xd6990624, 0xf40e3585, 0x106aa070,
  0x19a4c116, 0x1e376c08, 0x2748774c, 0x34b0bcb5, 0x391c0cb3, 0x4ed8aa4a, 0x5b9cca4f, 0x682e6ff3,
  0x748f82ee, 0x78a5636f, 0x84c87814, 0x8cc70208, 0x90befffa, 0xa4506ceb, 0xbef9a3f7, 0xc67178f2,
]);

/** Pure-JS FIPS 180-4 SHA-256 digest returning 64-char lowercase hex. */
export function sha256HexPureJs(bytes: Uint8Array): string {
  const bitLenHi = Math.floor((bytes.length * 8) / 0x100000000);
  const bitLenLo = (bytes.length * 8) >>> 0;
  const paddedLen = Math.ceil((bytes.length + 9) / 64) * 64;
  const padded = new Uint8Array(paddedLen);
  padded.set(bytes);
  padded[bytes.length] = 0x80;
  const view = new DataView(padded.buffer);
  view.setUint32(paddedLen - 8, bitLenHi, false);
  view.setUint32(paddedLen - 4, bitLenLo, false);

  let h0 = 0x6a09e667;
  let h1 = 0xbb67ae85;
  let h2 = 0x3c6ef372;
  let h3 = 0xa54ff53a;
  let h4 = 0x510e527f;
  let h5 = 0x9b05688c;
  let h6 = 0x1f83d9ab;
  let h7 = 0x5be0cd19;

  const w = new Uint32Array(64);
  for (let offset = 0; offset < paddedLen; offset += 64) {
    for (let i = 0; i < 16; i++) {
      w[i] = view.getUint32(offset + i * 4, false);
    }
    for (let i = 16; i < 64; i++) {
      const s0 =
        ((w[i - 15] >>> 7) | (w[i - 15] << 25)) ^
        ((w[i - 15] >>> 18) | (w[i - 15] << 14)) ^
        (w[i - 15] >>> 3);
      const s1 =
        ((w[i - 2] >>> 17) | (w[i - 2] << 15)) ^
        ((w[i - 2] >>> 19) | (w[i - 2] << 13)) ^
        (w[i - 2] >>> 10);
      w[i] = (w[i - 16] + s0 + w[i - 7] + s1) >>> 0;
    }

    let a = h0;
    let b = h1;
    let c = h2;
    let d = h3;
    let e = h4;
    let f = h5;
    let g = h6;
    let h = h7;

    for (let i = 0; i < 64; i++) {
      const S1 = ((e >>> 6) | (e << 26)) ^ ((e >>> 11) | (e << 21)) ^ ((e >>> 25) | (e << 7));
      const ch = (e & f) ^ (~e & g);
      const temp1 = (h + S1 + ch + SHA256_K[i] + w[i]) >>> 0;
      const S0 = ((a >>> 2) | (a << 30)) ^ ((a >>> 13) | (a << 19)) ^ ((a >>> 22) | (a << 10));
      const maj = (a & b) ^ (a & c) ^ (b & c);
      const temp2 = (S0 + maj) >>> 0;

      h = g;
      g = f;
      f = e;
      e = (d + temp1) >>> 0;
      d = c;
      c = b;
      b = a;
      a = (temp1 + temp2) >>> 0;
    }

    h0 = (h0 + a) >>> 0;
    h1 = (h1 + b) >>> 0;
    h2 = (h2 + c) >>> 0;
    h3 = (h3 + d) >>> 0;
    h4 = (h4 + e) >>> 0;
    h5 = (h5 + f) >>> 0;
    h6 = (h6 + g) >>> 0;
    h7 = (h7 + h) >>> 0;
  }

  const out = [h0, h1, h2, h3, h4, h5, h6, h7];
  return out.map((v) => v.toString(16).padStart(8, '0')).join('');
}

/** Compute full 64-char lowercase hex SHA-256 using WebCrypto when available, else pure-JS fallback. */
export async function computeSha256HexWithFallback(bytes: Uint8Array): Promise<string> {
  if (typeof globalThis.crypto?.subtle?.digest === 'function') {
    const exact = new Uint8Array(bytes);
    const digest = await globalThis.crypto.subtle.digest('SHA-256', exact);
    return Array.from(new Uint8Array(digest))
      .map((b) => b.toString(16).padStart(2, '0'))
      .join('');
  }
  return sha256HexPureJs(bytes);
}

/** Validate a sandbox pack ID strictly against `/^[A-Za-z0-9][A-Za-z0-9_-]{0,63}$/`. */
export function validatePackId(id: unknown, label = 'packId'): string {
  if (typeof id !== 'string' || !SANDBOX_PACK_ID_RE.test(id)) {
    throw new PackValidationError(
      'INVALID_PACK_ID',
      `${label} must match /^[A-Za-z0-9][A-Za-z0-9_-]{0,63}$/ (got ${JSON.stringify(id)}).`
    );
  }
  return id;
}

/** Validate and normalize a full 64-char hex SHA-256 digest (never truncated). */
export function validateFullSha256Hex(digest: unknown, label = 'digest'): string {
  if (typeof digest !== 'string' || !FULL_SHA256_HEX_RE.test(digest)) {
    throw new PackValidationError(
      'INVALID_DIGEST',
      `${label} must be a full 64-character hex SHA-256 string (got ${JSON.stringify(digest)}).`
    );
  }
  return digest.toLowerCase();
}

/** Compute canonical SHA-256 digest for a sorted map of `{ path -> sha256 }` pack entries. */
export async function computeCanonicalPackDigest(
  fileDigests: ReadonlyMap<string, string> | Record<string, string>
): Promise<string> {
  const entries =
    fileDigests instanceof Map ? Array.from(fileDigests.entries()) : Object.entries(fileDigests);
  entries.sort(([a], [b]) => (a < b ? -1 : a > b ? 1 : 0));
  const canonical = entries
    .map(([p, sha]) => `${p}\0${validateFullSha256Hex(sha, `file[${p}].sha256`)}\n`)
    .join('');
  return computeSha256HexWithFallback(textEncoder.encode(canonical));
}

/**
 * Compute length-prefixed SHA-256 pack digest matching armd & rebot-sim:
 * sorted by `rel`: `utf8(rel) + 0x00 + uint64_le(bytes.length) + bytes`.
 */
export async function computeFramedPackDigest(
  files:
    | ReadonlyMap<string, Uint8Array>
    | Record<string, Uint8Array>
    | ReadonlyArray<{ path: string; bytes: Uint8Array }>
): Promise<string> {
  const entries: Array<[string, Uint8Array]> = Array.isArray(files)
    ? files.map((f) => [f.path, f.bytes])
    : files instanceof Map
      ? Array.from(files.entries())
      : Object.entries(files);
  entries.sort(([a], [b]) => (a < b ? -1 : a > b ? 1 : 0));

  const chunks: Array<{ relBytes: Uint8Array; bytes: Uint8Array }> = [];
  let totalLen = 0;
  for (const [rel, bytes] of entries) {
    const cleanRel = validateSafePackRelativePath(rel, { fieldName: 'digest.path' });
    const relBytes = textEncoder.encode(cleanRel);
    chunks.push({ relBytes, bytes });
    totalLen += relBytes.byteLength + 1 + 8 + bytes.byteLength;
  }

  const framed = new Uint8Array(totalLen);
  const dv = new DataView(framed.buffer);
  let offset = 0;
  for (const { relBytes, bytes } of chunks) {
    framed.set(relBytes, offset);
    offset += relBytes.byteLength;
    framed[offset++] = 0x00;
    const len = bytes.byteLength;
    dv.setUint32(offset, len >>> 0, true);
    dv.setUint32(offset + 4, Math.floor(len / 0x100000000), true);
    offset += 8;
    framed.set(bytes, offset);
    offset += len;
  }
  return computeSha256HexWithFallback(framed);
}

const MAX_PACK_PATH_SEGMENTS = 8;
const SAFE_PACK_SEGMENT_RE = /^[A-Za-z0-9][A-Za-z0-9._-]*$/;

/**
 * Validate a relative path inside a sandbox pack, rejecting absolute paths, backslashes,
 * URI schemes, `..` traversal, `.` segments, empty segments, hidden `.` segments,
 * > 8 segments, disallowed characters (like spaces), and `.urdf`.
 */
export function validateSafePackRelativePath(
  rawPath: unknown,
  opts: { allowTrailingSlash?: boolean; allowEmpty?: boolean; fieldName?: string } = {}
): string {
  const field = opts.fieldName ?? 'path';
  if (typeof rawPath !== 'string') {
    throw new PackValidationError('PATH_TRAVERSAL', `${field} must be a string.`);
  }
  if (rawPath !== rawPath.trim()) {
    throw new PackValidationError('PATH_TRAVERSAL', `${field} must not have leading or trailing whitespace.`);
  }
  if (rawPath.length === 0) {
    if (opts.allowEmpty) return '';
    throw new PackValidationError('PATH_TRAVERSAL', `${field} must not be empty.`);
  }
  if (/[\x00-\x1f\x7f]/.test(rawPath)) {
    throw new PackValidationError('PATH_TRAVERSAL', `${field} contains forbidden control characters.`);
  }
  if (rawPath.includes('\\')) {
    throw new PackValidationError('PATH_TRAVERSAL', `${field} must not contain backslashes ('\\').`);
  }
  if (rawPath.startsWith('/') || rawPath.startsWith('~')) {
    throw new PackValidationError('PATH_TRAVERSAL', `${field} must be a relative path (got '${rawPath}').`);
  }
  if (/^[A-Za-z]:/.test(rawPath) || /^[A-Za-z][A-Za-z0-9+.-]*:/.test(rawPath)) {
    throw new PackValidationError('PATH_TRAVERSAL', `${field} must not contain a drive or URI scheme ('${rawPath}').`);
  }

  let normalized = rawPath;
  if (opts.allowTrailingSlash && normalized.endsWith('/')) {
    normalized = normalized.slice(0, -1);
    if (normalized.length === 0) {
      throw new PackValidationError('PATH_TRAVERSAL', `${field} cannot be '/'.`);
    }
  }

  const segments = normalized.split('/');
  if (segments.length > MAX_PACK_PATH_SEGMENTS) {
    throw new PackValidationError(
      'PATH_TRAVERSAL',
      `${field} depth ${segments.length} exceeds maximum of ${MAX_PACK_PATH_SEGMENTS} segments ('${rawPath}').`
    );
  }
  for (const seg of segments) {
    if (seg.length === 0) {
      throw new PackValidationError('PATH_TRAVERSAL', `${field} contains empty path segment ('${rawPath}').`);
    }
    if (seg === '.' || seg === '..' || seg.startsWith('.')) {
      throw new PackValidationError(
        'PATH_TRAVERSAL',
        `${field} contains forbidden traversal or hidden segment '${seg}' in '${rawPath}'.`
      );
    }
    if (!SAFE_PACK_SEGMENT_RE.test(seg)) {
      throw new PackValidationError(
        'PATH_TRAVERSAL',
        `${field} segment '${seg}' contains disallowed characters in '${rawPath}' (allowed: [A-Za-z0-9._-]).`
      );
    }
  }

  if (normalized.toLowerCase().endsWith('.urdf')) {
    throw new PackValidationError(
      'UNSUPPORTED_FORMAT',
      `URDF files are not supported in browser WASM sandbox (${rawPath}).`
    );
  }

  return normalized;
}

function joinValidatedRelativePath(dir: string, file: string, fieldName: string): string {
  const cleanFile = validateSafePackRelativePath(file, { fieldName });
  if (!dir) return cleanFile;
  const cleanDir = validateSafePackRelativePath(dir, { allowTrailingSlash: true, allowEmpty: true, fieldName: 'dir' });
  return cleanDir ? `${cleanDir}/${cleanFile}` : cleanFile;
}

const CUBEMAP_FACE_ATTRS = ['fileup', 'filedown', 'fileleft', 'fileright', 'filefront', 'fileback'] as const;
const PATH_ATTR_SET = new Set<string>([
  'file',
  'meshdir',
  'texturedir',
  'assetdir',
  ...CUBEMAP_FACE_ATTRS,
]);
const FORBIDDEN_XML_ELEMENTS = new Set<string>(['include', 'plugin', 'custom', 'extension']);

const F32_MAX = 3.4028234663852886e38;

export interface MjcfAssetReference {
  tag: 'mesh' | 'texture' | 'hfield' | 'skin' | 'model' | 'flexcomp';
  attr: string;
  nameAttr?: string;
  rawPath: string;
  resolvedPath: string;
}

export interface ValidatedMjcfXmlInfo {
  byteLength: number;
  maxDepth: number;
  meshCount: number;
  inlineMeshCount: number;
  inlineVertexCount: number;
  meshdir: string;
  texturedir: string;
  assetdir: string;
  assetRefs: MjcfAssetReference[];
}

function parseStrictFiniteFloat(token: string, context: string): number {
  if (!/^[+-]?(?:\d+\.?\d*|\.\d+)(?:[eE][+-]?\d+)?$/.test(token)) {
    throw new PackValidationError('INVALID_MESH', `${context}: invalid numeric token '${token}'.`);
  }
  const n = Number(token);
  if (!Number.isFinite(n)) {
    throw new PackValidationError('INVALID_MESH', `${context}: non-finite number '${token}'.`);
  }
  if (Math.abs(n) > F32_MAX) {
    throw new PackValidationError('INVALID_MESH', `${context}: value '${token}' overflows float32.`);
  }
  return n;
}

function parseStrictIntToken(token: string, context: string): number {
  if (!/^[+-]?\d+$/.test(token)) {
    throw new PackValidationError('INVALID_MESH', `${context}: invalid integer token '${token}'.`);
  }
  const n = Number(token);
  if (!Number.isSafeInteger(n)) {
    throw new PackValidationError('INVALID_MESH', `${context}: integer out of safe range '${token}'.`);
  }
  return n;
}

function stripXmlCommentsStrict(xml: string): string {
  let out = '';
  let i = 0;
  while (i < xml.length) {
    const start = xml.indexOf('<!--', i);
    if (start < 0) {
      out += xml.slice(i);
      break;
    }
    out += xml.slice(i, start);
    const end = xml.indexOf('-->', start + 4);
    if (end < 0) {
      throw new PackValidationError('INVALID_XML', 'Unclosed XML comment.');
    }
    i = end + 3;
  }
  return out;
}

interface ParsedXmlTag {
  tagName: string;
  isClosing: boolean;
  isSelfClosing: boolean;
  attrs: Array<{ name: string; value: string; nameStart: number; valueStart: number; valueEnd: number; quote: string }>;
  start: number;
  end: number;
}

function parseXmlTagsStrict(xmlNoComments: string): ParsedXmlTag[] {
  const tags: ParsedXmlTag[] = [];
  const len = xmlNoComments.length;
  let i = 0;

  while (i < len) {
    const lt = xmlNoComments.indexOf('<', i);
    if (lt < 0) break;

    if (xmlNoComments.startsWith('<?', lt)) {
      const closePi = xmlNoComments.indexOf('?>', lt + 2);
      if (closePi < 0) {
        throw new PackValidationError('INVALID_XML', 'Unclosed XML processing instruction.');
      }
      const piHead = xmlNoComments.slice(lt + 2, closePi).trim().split(/\s+/)[0]?.toLowerCase() ?? '';
      if (piHead !== 'xml') {
        throw new PackValidationError('FORBIDDEN_XML', `Forbidden XML processing instruction '<?${piHead}'.`);
      }
      i = closePi + 2;
      continue;
    }

    if (xmlNoComments.startsWith('<!', lt)) {
      throw new PackValidationError('FORBIDDEN_XML', 'Forbidden XML declaration or <! construct.');
    }

    let pos = lt + 1;
    let isClosing = false;
    if (pos < len && xmlNoComments[pos] === '/') {
      isClosing = true;
      pos += 1;
    }

    const nameMatch = xmlNoComments.slice(pos).match(/^([A-Za-z_][A-Za-z0-9_.:-]*)/);
    if (!nameMatch) {
      throw new PackValidationError('INVALID_XML', `Malformed XML tag near offset ${lt}.`);
    }
    const tagName = nameMatch[1];
    pos += tagName.length;

    const attrs: ParsedXmlTag['attrs'] = [];
    let isSelfClosing = false;
    let closed = false;

    while (pos < len) {
      while (pos < len && /\s/.test(xmlNoComments[pos])) pos++;
      if (pos >= len) break;

      if (xmlNoComments[pos] === '>') {
        pos += 1;
        closed = true;
        break;
      }
      if (xmlNoComments[pos] === '/' && xmlNoComments[pos + 1] === '>') {
        if (isClosing) {
          throw new PackValidationError('INVALID_XML', `Closing tag </${tagName}> cannot be self-closing.`);
        }
        isSelfClosing = true;
        pos += 2;
        closed = true;
        break;
      }
      if (isClosing) {
        throw new PackValidationError('INVALID_XML', `Unexpected tokens inside closing tag </${tagName}>.`);
      }

      const attrNameStart = pos;
      const attrMatch = xmlNoComments.slice(pos).match(/^([A-Za-z_][A-Za-z0-9_.:-]*)/);
      if (!attrMatch) {
        throw new PackValidationError('INVALID_XML', `Malformed attribute in <${tagName}> near offset ${pos}.`);
      }
      const attrName = attrMatch[1];
      pos += attrName.length;
      while (pos < len && /\s/.test(xmlNoComments[pos])) pos++;
      if (xmlNoComments[pos] !== '=') {
        throw new PackValidationError('INVALID_XML', `Attribute '${attrName}' in <${tagName}> missing '='.`);
      }
      pos += 1;
      while (pos < len && /\s/.test(xmlNoComments[pos])) pos++;
      const quote = xmlNoComments[pos];
      if (quote !== '"' && quote !== "'") {
        throw new PackValidationError('INVALID_XML', `Attribute '${attrName}' in <${tagName}> must be quoted.`);
      }
      pos += 1;
      const valueStart = pos;
      const closeQuote = xmlNoComments.indexOf(quote, pos);
      if (closeQuote < 0) {
        throw new PackValidationError('INVALID_XML', `Unclosed attribute value for '${attrName}' in <${tagName}>.`);
      }
      const value = xmlNoComments.slice(valueStart, closeQuote);
      attrs.push({
        name: attrName,
        value,
        nameStart: attrNameStart,
        valueStart,
        valueEnd: closeQuote,
        quote,
      });
      pos = closeQuote + 1;
    }

    if (!closed) {
      throw new PackValidationError('INVALID_XML', `Unclosed XML tag <${tagName}>.`);
    }

    tags.push({
      tagName,
      isClosing,
      isSelfClosing,
      attrs,
      start: lt,
      end: pos,
    });
    i = pos;
  }

  return tags;
}

/**
 * Strictly validate an MJCF XML string against browser WASM security, format, depth,
 * path-traversal, and mesh/inline-vertex budgets before touching VFS or MuJoCo.
 */
export function validateMjcfXml(xml: string): ValidatedMjcfXmlInfo {
  if (typeof xml !== 'string' || xml.trim().length === 0) {
    throw new PackValidationError('INVALID_XML', 'MJCF XML must be a non-empty string.');
  }
  if (xml.includes('\0')) {
    throw new PackValidationError('INVALID_XML', 'MJCF XML contains NUL byte.');
  }

  const byteLength = textEncoder.encode(xml).length;
  if (byteLength > MAX_SANDBOX_XML_BYTES) {
    throw new PackValidationError(
      'XML_BUDGET_EXCEEDED',
      `XML size ${byteLength} bytes exceeds maximum of ${MAX_SANDBOX_XML_BYTES} bytes (512 KiB).`
    );
  }

  if (/<!\s*(?:DOCTYPE|ENTITY)(?=\s|\[|>|$)/i.test(xml)) {
    throw new PackValidationError(
      'FORBIDDEN_XML',
      'XML contains forbidden <!DOCTYPE or <!ENTITY declaration.'
    );
  }

  const stripped = stripXmlCommentsStrict(xml);
  const tags = parseXmlTagsStrict(stripped);
  if (tags.length === 0) {
    throw new PackValidationError('INVALID_XML', 'XML contains no root element.');
  }

  const stack: string[] = [];
  let maxDepth = 0;
  let rootTag: string | null = null;
  let rootClosed = false;
  let meshdir = '';
  let texturedir = '';
  let assetdir = '';
  let meshCount = 0;
  let inlineMeshCount = 0;
  let inlineVertexCount = 0;

  interface RawAssetRef {
    tag: 'mesh' | 'texture' | 'hfield' | 'skin' | 'model' | 'flexcomp';
    attr: string;
    nameAttr?: string;
    rawPath: string;
  }
  const rawRefs: RawAssetRef[] = [];

  for (const tag of tags) {
    const tagLower = tag.tagName.toLowerCase();

    if (tagLower === 'robot' || tagLower === 'urdf') {
      throw new PackValidationError(
        'UNSUPPORTED_FORMAT',
        `URDF <${tag.tagName}> XML is not supported in browser WASM sandbox; provide MJCF <mujoco>.`
      );
    }
    if (FORBIDDEN_XML_ELEMENTS.has(tagLower)) {
      throw new PackValidationError('FORBIDDEN_XML', `Forbidden MJCF element <${tag.tagName}>.`);
    }

    if (tag.isClosing) {
      if (stack.length === 0 || stack[stack.length - 1] !== tag.tagName) {
        throw new PackValidationError(
          'INVALID_XML',
          `Mismatched closing tag </${tag.tagName}> (expected </${stack[stack.length - 1] ?? 'none'}>).`
        );
      }
      stack.pop();
      if (stack.length === 0) rootClosed = true;
      continue;
    }

    if (rootClosed) {
      throw new PackValidationError('INVALID_XML', `Unexpected extra root-level tag <${tag.tagName}>.`);
    }
    if (!rootTag) rootTag = tagLower;

    const effectiveDepth = stack.length + 1;
    if (effectiveDepth > maxDepth) maxDepth = effectiveDepth;
    if (effectiveDepth > MAX_SANDBOX_XML_DEPTH) {
      throw new PackValidationError(
        'XML_BUDGET_EXCEEDED',
        `XML nesting depth ${effectiveDepth} exceeds maximum of ${MAX_SANDBOX_XML_DEPTH}.`
      );
    }

    const attrMap = new Map<string, string>();
    for (const a of tag.attrs) {
      const attrLower = a.name.toLowerCase();
      if (attrMap.has(attrLower)) {
        throw new PackValidationError('INVALID_XML', `Duplicate attribute '${a.name}' in <${tag.tagName}>.`);
      }
      attrMap.set(attrLower, a.value);
      if (PATH_ATTR_SET.has(attrLower)) {
        const isDir = attrLower === 'meshdir' || attrLower === 'texturedir' || attrLower === 'assetdir';
        validateSafePackRelativePath(a.value, {
          allowTrailingSlash: isDir,
          allowEmpty: isDir,
          fieldName: `<${tag.tagName}>/@${a.name}`,
        });
      }
    }
    const elemNameAttr = attrMap.get('name');

    if (tagLower === 'compiler') {
      if (attrMap.has('assetdir')) {
        assetdir = validateSafePackRelativePath(attrMap.get('assetdir')!, {
          allowTrailingSlash: true,
          allowEmpty: true,
          fieldName: '<compiler>/@assetdir',
        });
      }
      if (attrMap.has('meshdir')) {
        meshdir = validateSafePackRelativePath(attrMap.get('meshdir')!, {
          allowTrailingSlash: true,
          allowEmpty: true,
          fieldName: '<compiler>/@meshdir',
        });
      }
      if (attrMap.has('texturedir')) {
        texturedir = validateSafePackRelativePath(attrMap.get('texturedir')!, {
          allowTrailingSlash: true,
          allowEmpty: true,
          fieldName: '<compiler>/@texturedir',
        });
      }
    } else if (tagLower === 'mesh') {
      meshCount += 1;
      if (meshCount > MAX_PACK_MESH_COUNT) {
        throw new PackValidationError(
          'MESH_BUDGET_EXCEEDED',
          `Mesh count (${meshCount}) exceeds maximum of ${MAX_PACK_MESH_COUNT}.`
        );
      }
      const rawVertex = attrMap.get('vertex');
      let thisInlineVerts = 0;
      if (rawVertex !== undefined) {
        inlineMeshCount += 1;
        const tokens = rawVertex.trim().split(/\s+/).filter(Boolean);
        if (tokens.length < 9 || tokens.length % 3 !== 0) {
          throw new PackValidationError(
            'INVALID_MESH',
            `Inline <mesh vertex="..."> must contain a non-empty multiple of 3 floats (>= 3 vertices).`
          );
        }
        for (let idx = 0; idx < tokens.length; idx++) {
          parseStrictFiniteFloat(tokens[idx], 'inline <mesh vertex>');
        }
        thisInlineVerts = tokens.length / 3;
        inlineVertexCount += thisInlineVerts;
        if (inlineVertexCount > MAX_PACK_TOTAL_VERTICES) {
          throw new PackValidationError(
            'VERTEX_BUDGET_EXCEEDED',
            `Inline mesh vertices (${inlineVertexCount}) exceed maximum of ${MAX_PACK_TOTAL_VERTICES}.`
          );
        }
      }
      const rawFace = attrMap.get('face');
      if (rawFace !== undefined && rawFace.trim().length > 0) {
        const fTokens = rawFace.trim().split(/\s+/).filter(Boolean);
        if (fTokens.length % 3 !== 0) {
          throw new PackValidationError('INVALID_MESH', 'Inline <mesh face="..."> must have a multiple of 3 indices.');
        }
        for (const ft of fTokens) {
          const idx = parseStrictIntToken(ft, 'inline <mesh face>');
          if (idx < 0 || (thisInlineVerts > 0 && idx >= thisInlineVerts)) {
            throw new PackValidationError(
              'INVALID_MESH',
              `Inline <mesh face="..."> index ${idx} out of bounds [0, ${thisInlineVerts}).`
            );
          }
        }
      }
      if (attrMap.has('file')) {
        const meshFile = attrMap.get('file')!;
        const meshLower = meshFile.trim().toLowerCase();
        if (!meshLower.endsWith('.stl') && !meshLower.endsWith('.obj')) {
          throw new PackValidationError(
            'UNSUPPORTED_FORMAT',
            `Unsupported <mesh file="${meshFile}"> format; only .stl and .obj meshes are supported.`
          );
        }
        rawRefs.push({
          tag: 'mesh',
          attr: 'file',
          ...(elemNameAttr !== undefined ? { nameAttr: elemNameAttr } : {}),
          rawPath: meshFile,
        });
      }
    } else if (tagLower === 'texture') {
      if (attrMap.has('file')) {
        rawRefs.push({
          tag: 'texture',
          attr: 'file',
          ...(elemNameAttr !== undefined ? { nameAttr: elemNameAttr } : {}),
          rawPath: attrMap.get('file')!,
        });
      }
      for (const faceAttr of CUBEMAP_FACE_ATTRS) {
        if (attrMap.has(faceAttr)) {
          rawRefs.push({
            tag: 'texture',
            attr: faceAttr,
            ...(elemNameAttr !== undefined ? { nameAttr: elemNameAttr } : {}),
            rawPath: attrMap.get(faceAttr)!,
          });
        }
      }
    } else if (
      tagLower === 'hfield' ||
      tagLower === 'skin' ||
      tagLower === 'model' ||
      tagLower === 'flexcomp'
    ) {
      if (attrMap.has('file')) {
        rawRefs.push({
          tag: tagLower,
          attr: 'file',
          ...(elemNameAttr !== undefined ? { nameAttr: elemNameAttr } : {}),
          rawPath: attrMap.get('file')!,
        });
      }
    }

    if (!tag.isSelfClosing) {
      stack.push(tag.tagName);
    } else if (stack.length === 0) {
      rootClosed = true;
    }
  }

  if (stack.length > 0) {
    throw new PackValidationError('INVALID_XML', `Unclosed XML element <${stack[stack.length - 1]}>.`);
  }
  if (rootTag !== 'mujoco') {
    throw new PackValidationError(
      'INVALID_XML',
      `Expected root element <mujoco>, got <${rootTag ?? 'none'}>.`
    );
  }

  const assetRefs: MjcfAssetReference[] = rawRefs.map((ref) => {
    const baseDir =
      ref.tag === 'mesh'
        ? meshdir || assetdir
        : ref.tag === 'texture'
          ? texturedir || assetdir
          : assetdir;
    return {
      tag: ref.tag,
      attr: ref.attr,
      ...(ref.nameAttr !== undefined ? { nameAttr: ref.nameAttr } : {}),
      rawPath: ref.rawPath,
      resolvedPath: joinValidatedRelativePath(baseDir, ref.rawPath, `<${ref.tag}>/@${ref.attr}`),
    };
  });

  return {
    byteLength,
    maxDepth,
    meshCount,
    inlineMeshCount,
    inlineVertexCount,
    meshdir,
    texturedir,
    assetdir,
    assetRefs,
  };
}

export interface ValidatedMeshInfo {
  format: 'stl_binary' | 'stl_ascii' | 'obj';
  byteLength: number;
  vertexCount: number;
  triangleCount: number;
}

/** Validate a binary STL buffer (`len >= 84 && len === 84 + 50 * triCount`, finite float32s). */
export function validateBinaryStl(bytes: Uint8Array, pathLabel = 'mesh.stl'): ValidatedMeshInfo {
  if (bytes.byteLength > MAX_SINGLE_MESH_BYTES) {
    throw new PackValidationError(
      'MESH_BUDGET_EXCEEDED',
      `${pathLabel} size (${bytes.byteLength} bytes) exceeds 4 MiB limit (${MAX_SINGLE_MESH_BYTES}).`
    );
  }
  if (bytes.byteLength < 84) {
    throw new PackValidationError(
      'INVALID_MESH',
      `${pathLabel}: binary STL too short (${bytes.byteLength} < 84 bytes).`
    );
  }
  const dv = new DataView(bytes.buffer, bytes.byteOffset, bytes.byteLength);
  const triCount = dv.getUint32(80, true);
  const expectedLen = 84 + 50 * triCount;
  if (bytes.byteLength !== expectedLen) {
    throw new PackValidationError(
      'INVALID_MESH',
      `${pathLabel}: binary STL length ${bytes.byteLength} !== 84 + 50 * ${triCount} (${expectedLen}).`
    );
  }
  const vertexCount = triCount * 3;
  if (vertexCount > MAX_PACK_TOTAL_VERTICES) {
    throw new PackValidationError(
      'VERTEX_BUDGET_EXCEEDED',
      `${pathLabel}: binary STL vertex count (${vertexCount}) exceeds ${MAX_PACK_TOTAL_VERTICES}.`
    );
  }
  for (let i = 0; i < triCount; i++) {
    const base = 84 + i * 50;
    for (let f = 0; f < 12; f++) {
      const val = dv.getFloat32(base + f * 4, true);
      if (!Number.isFinite(val)) {
        throw new PackValidationError(
          'INVALID_MESH',
          `${pathLabel}: binary STL triangle ${i} float[${f}] is non-finite.`
        );
      }
    }
  }
  return {
    format: 'stl_binary',
    byteLength: bytes.byteLength,
    vertexCount,
    triangleCount: triCount,
  };
}

function decodeUtf8MeshText(bytes: Uint8Array, pathLabel: string, formatLabel: string): string {
  if (bytes.byteLength > MAX_SINGLE_MESH_BYTES) {
    throw new PackValidationError(
      'MESH_BUDGET_EXCEEDED',
      `${pathLabel} size (${bytes.byteLength} bytes) exceeds 4 MiB limit (${MAX_SINGLE_MESH_BYTES}).`
    );
  }
  if (bytes.includes(0)) {
    throw new PackValidationError('INVALID_MESH', `${pathLabel}: ${formatLabel} contains NUL byte.`);
  }
  try {
    return new TextDecoder('utf-8', { fatal: true }).decode(bytes);
  } catch {
    throw new PackValidationError('INVALID_MESH', `${pathLabel}: ${formatLabel} is not valid UTF-8.`);
  }
}

/** Validate an ASCII STL buffer (`solid -> facet normal -> outer loop -> 3x vertex -> endloop -> endfacet -> endsolid`). */
export function validateAsciiStl(bytes: Uint8Array, pathLabel = 'mesh.stl'): ValidatedMeshInfo {
  const text = decodeUtf8MeshText(bytes, pathLabel, 'ASCII STL');

  const lines = text.split(/\r?\n/);
  type State = 'EXPECT_SOLID' | 'IN_SOLID' | 'IN_FACET' | 'IN_LOOP' | 'AFTER_LOOP' | 'ENDED';
  let state: State = 'EXPECT_SOLID';
  let loopVerts = 0;
  let triangleCount = 0;

  for (let lineIdx = 0; lineIdx < lines.length; lineIdx++) {
    const line = lines[lineIdx].trim();
    if (!line) continue;

    switch (state) {
      case 'EXPECT_SOLID': {
        if (!/^solid(?:\s+.*)?$/i.test(line)) {
          throw new PackValidationError(
            'INVALID_MESH',
            `${pathLabel}:${lineIdx + 1}: ASCII STL must begin with 'solid'.`
          );
        }
        state = 'IN_SOLID';
        break;
      }
      case 'IN_SOLID': {
        if (/^endsolid(?:\s+.*)?$/i.test(line)) {
          state = 'ENDED';
          break;
        }
        const m = line.match(/^facet\s+normal\s+(\S+)\s+(\S+)\s+(\S+)$/i);
        if (!m) {
          throw new PackValidationError(
            'INVALID_MESH',
            `${pathLabel}:${lineIdx + 1}: expected 'facet normal nx ny nz' or 'endsolid', got '${line}'.`
          );
        }
        parseStrictFiniteFloat(m[1], `${pathLabel}:${lineIdx + 1} facet normal`);
        parseStrictFiniteFloat(m[2], `${pathLabel}:${lineIdx + 1} facet normal`);
        parseStrictFiniteFloat(m[3], `${pathLabel}:${lineIdx + 1} facet normal`);
        state = 'IN_FACET';
        break;
      }
      case 'IN_FACET': {
        if (!/^outer\s+loop$/i.test(line)) {
          throw new PackValidationError(
            'INVALID_MESH',
            `${pathLabel}:${lineIdx + 1}: expected 'outer loop', got '${line}'.`
          );
        }
        loopVerts = 0;
        state = 'IN_LOOP';
        break;
      }
      case 'IN_LOOP': {
        if (loopVerts < 3) {
          const m = line.match(/^vertex\s+(\S+)\s+(\S+)\s+(\S+)$/i);
          if (!m) {
            throw new PackValidationError(
              'INVALID_MESH',
              `${pathLabel}:${lineIdx + 1}: expected 'vertex x y z' (${loopVerts + 1}/3), got '${line}'.`
            );
          }
          parseStrictFiniteFloat(m[1], `${pathLabel}:${lineIdx + 1} vertex`);
          parseStrictFiniteFloat(m[2], `${pathLabel}:${lineIdx + 1} vertex`);
          parseStrictFiniteFloat(m[3], `${pathLabel}:${lineIdx + 1} vertex`);
          loopVerts += 1;
        } else {
          if (!/^endloop$/i.test(line)) {
            throw new PackValidationError(
              'INVALID_MESH',
              `${pathLabel}:${lineIdx + 1}: expected 'endloop' after 3 vertices, got '${line}'.`
            );
          }
          state = 'AFTER_LOOP';
        }
        break;
      }
      case 'AFTER_LOOP': {
        if (!/^endfacet$/i.test(line)) {
          throw new PackValidationError(
            'INVALID_MESH',
            `${pathLabel}:${lineIdx + 1}: expected 'endfacet', got '${line}'.`
          );
        }
        triangleCount += 1;
        if (triangleCount * 3 > MAX_PACK_TOTAL_VERTICES) {
          throw new PackValidationError(
            'VERTEX_BUDGET_EXCEEDED',
            `${pathLabel}: ASCII STL vertex count (${triangleCount * 3}) exceeds ${MAX_PACK_TOTAL_VERTICES}.`
          );
        }
        state = 'IN_SOLID';
        break;
      }
      case 'ENDED': {
        throw new PackValidationError(
          'INVALID_MESH',
          `${pathLabel}:${lineIdx + 1}: unexpected trailing content after 'endsolid': '${line}'.`
        );
      }
    }
  }

  if (state !== 'ENDED') {
    throw new PackValidationError(
      'INVALID_MESH',
      `${pathLabel}: incomplete ASCII STL (stopped in state ${state} without 'endsolid').`
    );
  }

  return {
    format: 'stl_ascii',
    byteLength: bytes.byteLength,
    vertexCount: triangleCount * 3,
    triangleCount,
  };
}

const ALLOWED_OBJ_DIRECTIVES = new Set(['v', 'vt', 'vn', 'f', 'o', 'g', 's', 'usemtl']);

/** Validate a Wavefront OBJ buffer (allowed directives, reject `mtllib`, finite coords, in-bounds non-zero indices). */
export function validateObj(bytes: Uint8Array, pathLabel = 'mesh.obj'): ValidatedMeshInfo {
  const text = decodeUtf8MeshText(bytes, pathLabel, 'OBJ');

  const lines = text.split(/\r?\n/);
  let vCount = 0;
  let vtCount = 0;
  let vnCount = 0;
  let triangleCount = 0;

  const checkObjIndex = (rawIdx: string, count: number, kind: string, lineNo: number) => {
    const idx = parseStrictIntToken(rawIdx, `${pathLabel}:${lineNo} ${kind}`);
    if (idx === 0) {
      throw new PackValidationError('INVALID_MESH', `${pathLabel}:${lineNo}: OBJ ${kind} index cannot be 0.`);
    }
    if (idx > 0 && idx > count) {
      throw new PackValidationError(
        'INVALID_MESH',
        `${pathLabel}:${lineNo}: OBJ ${kind} index ${idx} exceeds defined count ${count}.`
      );
    }
    if (idx < 0 && -idx > count) {
      throw new PackValidationError(
        'INVALID_MESH',
        `${pathLabel}:${lineNo}: negative OBJ ${kind} index ${idx} out of bounds (count=${count}).`
      );
    }
  };

  for (let lineIdx = 0; lineIdx < lines.length; lineIdx++) {
    const rawLine = lines[lineIdx].trim();
    if (!rawLine || rawLine.startsWith('#')) continue;
    const commentCut = rawLine.indexOf('#');
    const clean = (commentCut >= 0 ? rawLine.slice(0, commentCut) : rawLine).trim();
    if (!clean) continue;

    const parts = clean.split(/\s+/);
    const cmd = parts[0];

    if (cmd === 'mtllib') {
      throw new PackValidationError(
        'INVALID_MESH',
        `${pathLabel}:${lineIdx + 1}: OBJ 'mtllib' directive is forbidden in WASM sandbox.`
      );
    }
    if (!ALLOWED_OBJ_DIRECTIVES.has(cmd)) {
      throw new PackValidationError(
        'INVALID_MESH',
        `${pathLabel}:${lineIdx + 1}: unsupported OBJ directive '${cmd}'.`
      );
    }

    if (cmd === 'v') {
      if (parts.length !== 4 && parts.length !== 5) {
        throw new PackValidationError(
          'INVALID_MESH',
          `${pathLabel}:${lineIdx + 1}: OBJ 'v' requires 3 or 4 coordinates.`
        );
      }
      for (let i = 1; i < parts.length; i++) {
        parseStrictFiniteFloat(parts[i], `${pathLabel}:${lineIdx + 1} v`);
      }
      vCount += 1;
      if (vCount > MAX_PACK_TOTAL_VERTICES) {
        throw new PackValidationError(
          'VERTEX_BUDGET_EXCEEDED',
          `${pathLabel}: OBJ vertex count (${vCount}) exceeds ${MAX_PACK_TOTAL_VERTICES}.`
        );
      }
    } else if (cmd === 'vt') {
      if (parts.length < 2 || parts.length > 4) {
        throw new PackValidationError(
          'INVALID_MESH',
          `${pathLabel}:${lineIdx + 1}: OBJ 'vt' requires 1..3 coordinates.`
        );
      }
      for (let i = 1; i < parts.length; i++) {
        parseStrictFiniteFloat(parts[i], `${pathLabel}:${lineIdx + 1} vt`);
      }
      vtCount += 1;
    } else if (cmd === 'vn') {
      if (parts.length !== 4) {
        throw new PackValidationError(
          'INVALID_MESH',
          `${pathLabel}:${lineIdx + 1}: OBJ 'vn' requires 3 coordinates.`
        );
      }
      for (let i = 1; i < 4; i++) {
        parseStrictFiniteFloat(parts[i], `${pathLabel}:${lineIdx + 1} vn`);
      }
      vnCount += 1;
    } else if (cmd === 'f') {
      if (parts.length < 4) {
        throw new PackValidationError(
          'INVALID_MESH',
          `${pathLabel}:${lineIdx + 1}: OBJ 'f' requires at least 3 vertices.`
        );
      }
      for (let i = 1; i < parts.length; i++) {
        const segs = parts[i].split('/');
        if (
          segs.length > 3 ||
          !segs[0] ||
          (segs.length === 2 && segs[1] === '') ||
          (segs.length === 3 && segs[2] === '')
        ) {
          throw new PackValidationError(
            'INVALID_MESH',
            `${pathLabel}:${lineIdx + 1}: malformed OBJ face vertex '${parts[i]}'.`
          );
        }
        checkObjIndex(segs[0], vCount, 'v', lineIdx + 1);
        if (segs.length >= 2 && segs[1] !== '') {
          checkObjIndex(segs[1], vtCount, 'vt', lineIdx + 1);
        }
        if (segs.length === 3 && segs[2] !== '') {
          checkObjIndex(segs[2], vnCount, 'vn', lineIdx + 1);
        }
      }
      triangleCount += parts.length - 3;
    }
  }

  if (vCount === 0) {
    throw new PackValidationError('INVALID_MESH', `${pathLabel}: OBJ contains no vertices.`);
  }

  return {
    format: 'obj',
    byteLength: bytes.byteLength,
    vertexCount: vCount,
    triangleCount,
  };
}

/** Validate a mesh file buffer (`.stl` binary/ASCII or `.obj`). */
export function validateMeshBytes(bytes: Uint8Array, pathLabel: string): ValidatedMeshInfo {
  const lower = pathLabel.toLowerCase();
  if (lower.endsWith('.urdf')) {
    throw new PackValidationError('UNSUPPORTED_FORMAT', `URDF file '${pathLabel}' is not supported.`);
  }
  if (lower.endsWith('.obj')) {
    return validateObj(bytes, pathLabel);
  }
  if (lower.endsWith('.stl')) {
    const head = new TextDecoder('ascii').decode(bytes.subarray(0, Math.min(80, bytes.byteLength)));
    const startsWithSolid = /^\s*solid(?:\s|$)/i.test(head);
    if (startsWithSolid) {
      const hasNul = bytes.includes(0);
      let looksBinary = false;
      if (hasNul && bytes.byteLength >= 84) {
        const dv = new DataView(bytes.buffer, bytes.byteOffset, bytes.byteLength);
        const triCount = dv.getUint32(80, true);
        if (bytes.byteLength === 84 + 50 * triCount) looksBinary = true;
      }
      if (!looksBinary) {
        return validateAsciiStl(bytes, pathLabel);
      }
    }
    return validateBinaryStl(bytes, pathLabel);
  }
  throw new PackValidationError(
    'UNSUPPORTED_FORMAT',
    `Unsupported mesh format '${pathLabel}' (allowed: .stl, .obj).`
  );
}

export interface SandboxPackFileInput {
  path: string;
  bytes: Uint8Array;
  sha256?: string;
}

export interface ValidatedSandboxPackResult {
  packId?: string;
  totalBytes: number;
  meshFileCount: number;
  inlineMeshCount: number;
  inlineVertexCount: number;
  totalMeshCount: number;
  totalVertices: number;
  fileDigests: Map<string, string>;
  xmlInfo: ValidatedMjcfXmlInfo | null;
}

/**
 * Run full Contract B.3 security, budget, geometry, SHA-256, and reference-closure validation
 * on a sandbox pack (and/or XML) BEFORE any VFS write or `MjModel.loadFromXML`.
 */
export async function validateSandboxPack(params: {
  packId?: string;
  xml?: string | null;
  files?: ReadonlyArray<SandboxPackFileInput>;
  allowedExternalRefs?: ReadonlySet<string>;
  requireRefClosure?: boolean;
  requireAssetSha256?: boolean;
}): Promise<ValidatedSandboxPackResult> {
  let validatedPackId: string | undefined;
  if (params.packId !== undefined) {
    validatedPackId = validatePackId(params.packId, 'packId');
  }

  const fileMap = new Map<string, Uint8Array>();
  const fileDigests = new Map<string, string>();
  const subXmlTexts = new Set<string>();
  const subXmlRefs: Array<{ xmlPath: string; ref: MjcfAssetReference }> = [];
  let totalBytes = 0;
  let meshFileCount = 0;
  let meshFileVertices = 0;
  let subXmlMeshCount = 0;
  let subXmlInlineMeshCount = 0;
  let subXmlInlineVertexCount = 0;

  for (const entry of params.files ?? []) {
    const cleanPath = validateSafePackRelativePath(entry.path, { fieldName: 'pack.file' });
    if (!(entry.bytes instanceof Uint8Array)) {
      throw new PackValidationError('INVALID_MESH', `Pack file '${cleanPath}' must be Uint8Array.`);
    }
    totalBytes += entry.bytes.byteLength;
    if (totalBytes > MAX_TOTAL_PACK_BYTES) {
      throw new PackValidationError(
        'PACK_BUDGET_EXCEEDED',
        `Total decoded pack size (${totalBytes} bytes) exceeds 10 MiB (${MAX_TOTAL_PACK_BYTES} bytes).`
      );
    }

    if (entry.sha256 !== undefined || params.requireAssetSha256) {
      if (typeof entry.sha256 !== 'string' || !FULL_SHA256_HEX_RE.test(entry.sha256)) {
        throw new PackValidationError(
          'ASSET_SHA256_MISMATCH',
          `Asset '${cleanPath}' is missing a valid 64-hex SHA-256 digest.`
        );
      }
      const expectedSha = entry.sha256.toLowerCase();
      const actualSha = await computeSha256HexWithFallback(entry.bytes);
      if (actualSha !== expectedSha) {
        throw new PackValidationError(
          'ASSET_SHA256_MISMATCH',
          `Asset '${cleanPath}' SHA-256 mismatch (expected ${expectedSha}, got ${actualSha}).`
        );
      }
      fileDigests.set(cleanPath, actualSha);
    } else {
      fileDigests.set(cleanPath, await computeSha256HexWithFallback(entry.bytes));
    }

    const lower = cleanPath.toLowerCase();
    if (lower.endsWith('.stl') || lower.endsWith('.obj')) {
      meshFileCount += 1;
      const meshInfo = validateMeshBytes(entry.bytes, cleanPath);
      meshFileVertices += meshInfo.vertexCount;
      if (meshFileVertices + subXmlInlineVertexCount > MAX_PACK_TOTAL_VERTICES) {
        throw new PackValidationError(
          'VERTEX_BUDGET_EXCEEDED',
          `Total pack vertices (${meshFileVertices + subXmlInlineVertexCount}) exceed maximum of ${MAX_PACK_TOTAL_VERTICES}.`
        );
      }
    } else if (lower.endsWith('.xml')) {
      let subXml: string;
      try {
        subXml = new TextDecoder('utf-8', { fatal: true }).decode(entry.bytes);
      } catch {
        throw new PackValidationError('INVALID_XML', `XML pack member '${cleanPath}' is not valid UTF-8.`);
      }
      const subInfo = validateMjcfXml(subXml);
      subXmlTexts.add(subXml);
      subXmlMeshCount += subInfo.meshCount;
      subXmlInlineMeshCount += subInfo.inlineMeshCount;
      subXmlInlineVertexCount += subInfo.inlineVertexCount;
      if (subXmlMeshCount > MAX_PACK_MESH_COUNT) {
        throw new PackValidationError(
          'MESH_BUDGET_EXCEEDED',
          `Total XML mesh count (${subXmlMeshCount}) exceeds maximum of ${MAX_PACK_MESH_COUNT}.`
        );
      }
      if (meshFileVertices + subXmlInlineVertexCount > MAX_PACK_TOTAL_VERTICES) {
        throw new PackValidationError(
          'VERTEX_BUDGET_EXCEEDED',
          `Total pack vertices (${meshFileVertices + subXmlInlineVertexCount}) exceed maximum of ${MAX_PACK_TOTAL_VERTICES}.`
        );
      }
      for (const ref of subInfo.assetRefs) {
        subXmlRefs.push({ xmlPath: cleanPath, ref });
      }
    }

    fileMap.set(cleanPath, entry.bytes);
  }

  let xmlInfo: ValidatedMjcfXmlInfo | null = null;
  let primaryAlreadyInFiles = false;
  if (typeof params.xml === 'string') {
    xmlInfo = validateMjcfXml(params.xml);
    primaryAlreadyInFiles = subXmlTexts.has(params.xml);
    if (!primaryAlreadyInFiles) {
      totalBytes += xmlInfo.byteLength;
      if (totalBytes > MAX_TOTAL_PACK_BYTES) {
        throw new PackValidationError(
          'PACK_BUDGET_EXCEEDED',
          `Total decoded pack size including XML (${totalBytes} bytes) exceeds 10 MiB (${MAX_TOTAL_PACK_BYTES} bytes).`
        );
      }
    }
  }

  const inlineMeshCount = subXmlInlineMeshCount + (xmlInfo && !primaryAlreadyInFiles ? xmlInfo.inlineMeshCount : 0);
  const inlineVertexCount =
    subXmlInlineVertexCount + (xmlInfo && !primaryAlreadyInFiles ? xmlInfo.inlineVertexCount : 0);
  const xmlDeclaredMeshCount =
    subXmlMeshCount + (xmlInfo && !primaryAlreadyInFiles ? xmlInfo.meshCount : 0);
  const totalMeshCount = Math.max(xmlDeclaredMeshCount, meshFileCount + inlineMeshCount);
  if (totalMeshCount > MAX_PACK_MESH_COUNT) {
    throw new PackValidationError(
      'MESH_BUDGET_EXCEEDED',
      `Total mesh count (${totalMeshCount}) exceeds maximum of ${MAX_PACK_MESH_COUNT}.`
    );
  }
  const totalVertices = meshFileVertices + inlineVertexCount;
  if (totalVertices > MAX_PACK_TOTAL_VERTICES) {
    throw new PackValidationError(
      'VERTEX_BUDGET_EXCEEDED',
      `Total vertices (${totalVertices}) exceed maximum of ${MAX_PACK_TOTAL_VERTICES}.`
    );
  }

  const checkClosure = params.requireRefClosure !== false;
  if (checkClosure) {
    const assertRefClosed = (ref: MjcfAssetReference, originLabel: string) => {
      if (!fileMap.has(ref.resolvedPath) && !params.allowedExternalRefs?.has(ref.resolvedPath)) {
        throw new PackValidationError(
          'DANGLING_ASSET_REF',
          `${originLabel} <${ref.tag} ${ref.attr}="${ref.rawPath}"> resolves to '${ref.resolvedPath}', which is missing from the validated pack.`
        );
      }
    };
    for (const { xmlPath, ref } of subXmlRefs) {
      assertRefClosed(ref, `XML '${xmlPath}'`);
    }
    if (xmlInfo) {
      for (const ref of xmlInfo.assetRefs) {
        assertRefClosed(ref, 'MJCF');
      }
    }
  }

  return {
    ...(validatedPackId !== undefined ? { packId: validatedPackId } : {}),
    totalBytes,
    meshFileCount,
    inlineMeshCount,
    inlineVertexCount,
    totalMeshCount,
    totalVertices,
    fileDigests,
    xmlInfo,
  };
}

/**
 * Rewrite relative `<compiler>` directories and `<mesh>`/`<texture>`/`<hfield>`/`<skin>`/`<model>`/`<flexcomp>`
 * file references in a validated MJCF XML string to immutable VFS mount paths when staging.
 */
export function rewriteMjcfXmlAssetPaths(
  xml: string,
  resolveAssetVfsPath: (
    resolvedRelPath: string,
    tag: string,
    attr: string,
    nameAttr?: string
  ) => string,
  opts: { stripCompilerAssetDirs?: boolean } = {}
): string {
  const info = validateMjcfXml(xml);
  const stripDirs = opts.stripCompilerAssetDirs !== false;
  const assetTags = new Set(['mesh', 'texture', 'hfield', 'skin', 'model', 'flexcomp']);
  const fileAttrs = new Set(['file', ...CUBEMAP_FACE_ATTRS]);
  const dirAttrs = new Set(['meshdir', 'texturedir', 'assetdir']);

  let out = '';
  let i = 0;

  while (i < xml.length) {
    const lt = xml.indexOf('<', i);
    if (lt < 0) {
      out += xml.slice(i);
      break;
    }
    out += xml.slice(i, lt);
    if (xml.startsWith('<!--', lt)) {
      const end = xml.indexOf('-->', lt + 4);
      const stop = end >= 0 ? end + 3 : xml.length;
      out += xml.slice(lt, stop);
      i = stop;
      continue;
    }
    if (xml.startsWith('<?', lt)) {
      const closePi = xml.indexOf('?>', lt + 2);
      const stop = closePi >= 0 ? closePi + 2 : xml.length;
      out += xml.slice(lt, stop);
      i = stop;
      continue;
    }

    // Parse full tag cleanly accounting for '>' inside quoted attributes
    let pos = lt + 1;
    let inQuote: string | null = null;
    while (pos < xml.length) {
      const ch = xml[pos];
      if (inQuote) {
        if (ch === inQuote) inQuote = null;
      } else {
        if (ch === '"' || ch === "'") inQuote = ch;
        else if (ch === '>') {
          pos += 1;
          break;
        }
      }
      pos += 1;
    }

    const rawTagText = xml.slice(lt, pos);
    const fullParsed = parseXmlTagsStrict(rawTagText)[0];
    if (!fullParsed || fullParsed.isClosing) {
      out += rawTagText;
      i = pos;
      continue;
    }

    const tagLower = fullParsed.tagName.toLowerCase();
    if (tagLower === 'compiler' && stripDirs) {
      let rewritten = '';
      let cursor = 0;
      for (const a of fullParsed.attrs) {
        if (dirAttrs.has(a.name.toLowerCase())) {
          rewritten += rawTagText.slice(cursor, a.nameStart);
          cursor = a.valueEnd + 1;
        }
      }
      rewritten += rawTagText.slice(cursor);
      out += rewritten.replace(/\s+(\/?>)$/, '$1');
      i = pos;
      continue;
    }

    if (assetTags.has(tagLower)) {
      const baseDir =
        tagLower === 'mesh'
          ? info.meshdir || info.assetdir
          : tagLower === 'texture'
            ? info.texturedir || info.assetdir
            : info.assetdir;
      const nameAttr = fullParsed.attrs.find((a) => a.name.toLowerCase() === 'name')?.value;
      let rewritten = '';
      let cursor = 0;
      for (const a of fullParsed.attrs) {
        const attrLower = a.name.toLowerCase();
        if (fileAttrs.has(attrLower)) {
          const resolvedRel = joinValidatedRelativePath(baseDir, a.value, `<${tagLower}>/@${a.name}`);
          const vfsPath = resolveAssetVfsPath(resolvedRel, tagLower, attrLower, nameAttr);
          rewritten += rawTagText.slice(cursor, a.valueStart) + vfsPath;
          cursor = a.valueEnd;
        }
      }
      rewritten += rawTagText.slice(cursor);
      out += rewritten;
      i = pos;
      continue;
    }

    out += rawTagText;
    i = pos;
  }

  return out;
}
