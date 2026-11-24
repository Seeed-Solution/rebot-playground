/**
 * Real-Arm Deployment Requirements, Custom Asset Validation & Preflight Foolproofing.
 * Pure data/validation logic shared by SandboxWorkbench, RealArmWizardModal, zipExporter, and tests.
 */

import type {
  ArmdDetectionResult,
  ArmdProbeResult,
  ArmdSandboxBundleResult,
  ArmdSandboxCatalogResult,
  ArmdSandboxSceneResult,
  BundleFile,
  CustomSandboxAssetV1,
  JobRunConfig,
  KeepoutBoxSpec,
  PreflightCheckItem,
  PreflightEvaluation,
  RealArmRequirements,
  RequiredPoseSpec,
  RobotId,
  SandboxBlock,
  SandboxSceneSpec,
  SandboxTemplateId,
  SandboxVisionMode,
  ToolManifest,
} from '../adapters/types.ts';
import {
  TOOL_CONFIG_DIGEST_RE,
  computeToolConfigDigestSync,
} from '../adapters/toolDigest.ts';
import type {
  ArmdSandboxBundleDetailedResult,
  ArmdSandboxPackAssetEntry,
  ArmdSandboxSceneDetailedResult,
} from '../adapters/ArmdLiveAdapter.ts';
import { getTemplate } from './levels.ts';
import {
  MAX_KEEPOUT_BOXES,
  SAFE_LABEL_RE,
  defaultBlocksForTemplate,
  defaultTargetLabelForTemplate,
  getTemplateSandboxCapabilities,
  isSandboxTemplateId,
  normalizeSandboxSceneForTemplate,
  patchSceneWorldXmlAndKeepouts,
  resolveSandboxPoseName,
  validateSandboxPatch,
} from './sandboxSpec.ts';

export { MAX_KEEPOUT_BOXES };

const SAFE_ID_RE = /^[A-Za-z0-9_-]{1,64}$/;
const SAFE_ARMD_PACK_ID_RE = /^[A-Za-z0-9][A-Za-z0-9_-]{0,63}$/;
const SAFE_HOST_RE = /^(?:[A-Za-z0-9](?:[A-Za-z0-9.-]{0,251}[A-Za-z0-9])?|\[[0-9a-fA-F:]+\])$/;
const MIN_KEEPOUT_SPAN_M = 0.0002;
const BASE_COLLISION_RADIUS_M = 0.09;
const BASE_COLLISION_HEIGHT_M = 0.20;

export const SAMPLE_WORKSHOP_ASSET: CustomSandboxAssetV1 = {
  format: 'rebot-sandbox-asset/v1',
  id: 'workshop_cup_sorter',
  name: '工作坊标准纸杯分拣工位 / Workshop Cup Sorter',
  baseTemplateId: 'template_coffee',
  robot: 'b601dm',
  toolId: 'default',
  targetLabel: 'cup',
  tableZ: 0.0,
  objectSizeMm: [72, 72, 95],
  scene: {
    dividerHeightMm: 50,
    aoiColumnEnabled: false,
    shuttleMode: 'off',
    jitterMm: 15,
    ngRatePct: 0,
  },
  blocks: [
    { id: 'ws_detect', kind: 'detect', vision: 'yolo', targetLabel: 'cup' },
    { id: 'ws_pick', kind: 'pick' },
    { id: 'ws_via', kind: 'via', clearance: 'high', viaZ: 0.11 },
    { id: 'ws_place', kind: 'place', target: 'primary' },
  ],
  keepoutBoxes: [
    {
      name: 'workshop_divider',
      min: [0.19, -0.02, 0.0],
      max: [0.35, 0.02, 0.055],
    },
  ],
};

export const SAMPLE_WORKSHOP_ASSET_JSON = JSON.stringify(SAMPLE_WORKSHOP_ASSET, null, 2);

function isPlainRecord(value: unknown): value is Record<string, unknown> {
  if (typeof value !== 'object' || value === null || Array.isArray(value)) return false;
  const proto = Object.getPrototypeOf(value);
  return proto === Object.prototype || proto === null;
}

function isFiniteTriple(value: unknown): value is [number, number, number] {
  return (
    Array.isArray(value) &&
    value.length === 3 &&
    0 in value &&
    1 in value &&
    2 in value &&
    typeof value[0] === 'number' &&
    Number.isFinite(value[0]) &&
    typeof value[1] === 'number' &&
    Number.isFinite(value[1]) &&
    typeof value[2] === 'number' &&
    Number.isFinite(value[2])
  );
}

/** Validate and strip credentials/query/fragment from an armd HTTP(S) base URL. */
export function normalizeArmdHttpUrl(
  rawUrl: string
): { ok: true; url: string; hostname: string } | { ok: false; error: string } {
  const trimmed = String(rawUrl ?? '').trim();
  if (!trimmed) {
    return { ok: false, error: 'armd URL cannot be empty.' };
  }
  let parsed: URL;
  try {
    parsed = new URL(trimmed);
  } catch {
    return { ok: false, error: `Invalid armd URL: ${trimmed}` };
  }
  if (parsed.protocol !== 'http:' && parsed.protocol !== 'https:') {
    return { ok: false, error: `armd URL must use http:// or https:// (got ${parsed.protocol})` };
  }
  if (parsed.username || parsed.password) {
    return { ok: false, error: 'armd URL must not embed credentials.' };
  }
  if (!SAFE_HOST_RE.test(parsed.hostname)) {
    return { ok: false, error: `Invalid armd hostname '${parsed.hostname}'.` };
  }
  const cleanPath = parsed.pathname.endsWith('/') ? parsed.pathname : `${parsed.pathname}/`;
  return {
    ok: true,
    url: `${parsed.protocol}//${parsed.host}${cleanPath}`,
    hostname: parsed.hostname,
  };
}

function cloneKeepoutBoxSpec(box: {
  name: string;
  min?: unknown;
  max?: unknown;
  min_m?: unknown;
  max_m?: unknown;
}): KeepoutBoxSpec | null {
  const minSrc = box.min_m ?? box.min;
  const maxSrc = box.max_m ?? box.max;
  if (!isFiniteTriple(minSrc) || !isFiniteTriple(maxSrc)) return null;
  const min: [number, number, number] = [minSrc[0], minSrc[1], minSrc[2]];
  const max: [number, number, number] = [maxSrc[0], maxSrc[1], maxSrc[2]];
  return {
    name: box.name,
    min,
    max,
    min_m: [...min] as [number, number, number],
    max_m: [...max] as [number, number, number],
  };
}

/** Merge template and custom keepout boxes so custom/device boxes override matching template names. */
export function mergeEffectiveKeepoutBoxes(
  templateBoxes: ReadonlyArray<{
    name: string;
    min?: unknown;
    max?: unknown;
    min_m?: unknown;
    max_m?: unknown;
  }> = [],
  customBoxes: ReadonlyArray<{
    name: string;
    min?: unknown;
    max?: unknown;
    min_m?: unknown;
    max_m?: unknown;
  }> = []
): KeepoutBoxSpec[] {
  const byName = new Map<string, KeepoutBoxSpec>();
  for (const box of templateBoxes) {
    const cloned = cloneKeepoutBoxSpec(box);
    if (cloned) byName.set(cloned.name, cloned);
  }
  for (const box of customBoxes) {
    const cloned = cloneKeepoutBoxSpec(box);
    if (cloned) byName.set(cloned.name, cloned);
  }
  return Array.from(byName.values());
}

/**
 * Single source of truth for effective keepout boxes across sim preview, live preflight/deploy,
 * armd keepout sync, and deploy_profile.json export.
 */
export function computeEffectiveKeepoutBoxes(params: {
  templateId?: string | null;
  baseKeepouts?: ReadonlyArray<{
    name: string;
    min?: unknown;
    max?: unknown;
    min_m?: unknown;
    max_m?: unknown;
  }>;
  sandboxScene?: Partial<SandboxSceneSpec> | null;
  customKeepouts?: ReadonlyArray<{
    name: string;
    min?: unknown;
    max?: unknown;
    min_m?: unknown;
    max_m?: unknown;
  }>;
  keepoutActive?: boolean;
}): KeepoutBoxSpec[] {
  if (params.keepoutActive === false) {
    return [];
  }
  const normalizedBase: KeepoutBoxSpec[] = [];
  for (const box of params.baseKeepouts ?? []) {
    const cloned = cloneKeepoutBoxSpec(box);
    if (cloned) normalizedBase.push(cloned);
  }
  const normalizedCustom: KeepoutBoxSpec[] = [];
  for (const box of params.customKeepouts ?? []) {
    const cloned = cloneKeepoutBoxSpec(box);
    if (cloned) normalizedCustom.push(cloned);
  }

  if (params.templateId && isSandboxTemplateId(params.templateId) && params.sandboxScene) {
    const normalizedScene = normalizeSandboxSceneForTemplate(params.templateId, params.sandboxScene);
    return patchSceneWorldXmlAndKeepouts(
      '<mujoco><worldbody></worldbody></mujoco>',
      normalizedBase,
      params.templateId,
      normalizedScene,
      normalizedCustom
    ).keepouts;
  }

  const merged = mergeEffectiveKeepoutBoxes(normalizedBase, normalizedCustom);
  if (merged.length > MAX_KEEPOUT_BOXES) {
    throw new Error(
      `Merged keepout box count (${merged.length}) exceeds maximum of ${MAX_KEEPOUT_BOXES}.`
    );
  }
  return merged;
}

/**
 * Derive required external hardware IO channels (e.g. 'vacuum', 'spindle_rpm') from tool identity,
 * manifest IO declarations, and preserved asset requirements. Standard jaw grippers require no external IO.
 */
export function inferRequiredHardwareIo(params: {
  toolId?: string;
  io?: unknown;
  customAsset?: CustomSandboxAssetV1 | null;
  configRequiredIo?: string[];
}): string[] {
  const effectiveTool = String(params.toolId ?? params.customAsset?.toolId ?? 'default').trim();
  const lowerTool = effectiveTool.toLowerCase();
  if (lowerTool === 'default' || lowerTool === 'wide_cup_gripper') {
    return [];
  }
  const required = new Set<string>();
  if (lowerTool.includes('suction')) {
    required.add('vacuum');
  }
  if (lowerTool.includes('screwdriver')) {
    required.add('spindle_rpm');
  }
  if (Array.isArray(params.io)) {
    for (const item of params.io) {
      const ch = isPlainRecord(item) ? String(item.name ?? '') : String(item ?? '');
      const lc = ch.trim().toLowerCase();
      if (!lc) continue;
      if (lc.includes('vacuum')) required.add('vacuum');
      if (lc.includes('spindle')) required.add('spindle_rpm');
    }
  }
  const sameAssetTool =
    !params.customAsset ||
    !params.toolId ||
    params.toolId.trim().toLowerCase() === params.customAsset.toolId.trim().toLowerCase();
  if (sameAssetTool && Array.isArray(params.customAsset?.requiredHardwareIo)) {
    for (const ch of params.customAsset.requiredHardwareIo) {
      if (typeof ch === 'string' && ch.trim()) required.add(ch.trim());
    }
  }
  if (Array.isArray(params.configRequiredIo)) {
    for (const ch of params.configRequiredIo) {
      if (typeof ch === 'string' && ch.trim()) required.add(ch.trim());
    }
  }
  return Array.from(required);
}

export interface ArmdBundleTransferPayload {
  mode?: 'none' | 'wasm' | 'sim';
  activeScene?: string;
  activeTool?: string;
  activePolicy?: string | null;
  composedXml?: string;
  sceneDigest?: string;
  toolDigest?: string;
  policyDigest?: string;
  assets?: ArmdSandboxPackAssetEntry[];
  sceneAssets?: ArmdSandboxPackAssetEntry[];
  toolAssets?: ArmdSandboxPackAssetEntry[];
  assetDigests?: Record<string, string>;
  sceneManifest?: Record<string, unknown> | null;
  toolManifest?: Record<string, unknown> | null;
  policyManifest?: Record<string, unknown> | null;
}

const ARMD_BUNDLE_PAYLOAD_MAP = new WeakMap<CustomSandboxAssetV1, ArmdBundleTransferPayload>();

function clonePackAssetEntries(
  entries?: ReadonlyArray<ArmdSandboxPackAssetEntry>
): ArmdSandboxPackAssetEntry[] | undefined {
  if (!entries || entries.length === 0) return undefined;
  return entries.map((e) => ({
    ...e,
    ...(e.bytes instanceof Uint8Array ? { bytes: new Uint8Array(e.bytes) } : {}),
  }));
}

function cloneArmdBundlePayload(payload: ArmdBundleTransferPayload): ArmdBundleTransferPayload {
  return {
    ...payload,
    ...(payload.assets ? { assets: clonePackAssetEntries(payload.assets) } : {}),
    ...(payload.sceneAssets ? { sceneAssets: clonePackAssetEntries(payload.sceneAssets) } : {}),
    ...(payload.toolAssets ? { toolAssets: clonePackAssetEntries(payload.toolAssets) } : {}),
    ...(payload.assetDigests ? { assetDigests: { ...payload.assetDigests } } : {}),
  };
}

/** Attach armd bundle digest/asset metadata to a CustomSandboxAssetV1 without polluting enumerable JSON keys. */
export function setArmdBundlePayload(
  asset: CustomSandboxAssetV1,
  payload: ArmdBundleTransferPayload | null | undefined
): void {
  if (!payload) return;
  ARMD_BUNDLE_PAYLOAD_MAP.set(asset, cloneArmdBundlePayload(payload));
}

/** Read attached armd bundle digest/asset metadata from a CustomSandboxAssetV1. */
export function getArmdBundlePayload(
  asset: CustomSandboxAssetV1 | null | undefined
): ArmdBundleTransferPayload | null {
  if (!asset) return null;
  const found = ARMD_BUNDLE_PAYLOAD_MAP.get(asset);
  return found ? cloneArmdBundlePayload(found) : null;
}

/** Return an isolated deep copy of a CustomSandboxAssetV1 so callers cannot mutate internal state. */
export function cloneCustomSandboxAsset(asset: CustomSandboxAssetV1 | null | undefined): CustomSandboxAssetV1 | null {
  if (!asset) return null;
  const cloned: CustomSandboxAssetV1 = {
    ...asset,
    ...(asset.objectSizeMm ? { objectSizeMm: [...asset.objectSizeMm] as [number, number, number] } : {}),
    ...(asset.scene ? { scene: { ...asset.scene } } : {}),
    ...(asset.blocks ? { blocks: asset.blocks.map((b) => ({ ...b })) } : {}),
    ...(asset.keepoutBoxes
      ? {
          keepoutBoxes: asset.keepoutBoxes.map((b) => ({
            name: b.name,
            min: [...b.min] as [number, number, number],
            max: [...b.max] as [number, number, number],
            ...(b.min_m ? { min_m: [...b.min_m] as [number, number, number] } : {}),
            ...(b.max_m ? { max_m: [...b.max_m] as [number, number, number] } : {}),
          })),
        }
      : {}),
    ...(asset.suggestedPoses ? { suggestedPoses: [...asset.suggestedPoses] } : {}),
    ...(asset.requiredHardwareIo ? { requiredHardwareIo: [...asset.requiredHardwareIo] } : {}),
  };
  const attached = ARMD_BUNDLE_PAYLOAD_MAP.get(asset);
  if (attached) {
    ARMD_BUNDLE_PAYLOAD_MAP.set(cloned, cloneArmdBundlePayload(attached));
  }
  return cloned;
}

function closestDistanceFromOriginXY(minX: number, maxX: number, minY: number, maxY: number): number {
  const cx = Math.max(minX, Math.min(0, maxX));
  const cy = Math.max(minY, Math.min(0, maxY));
  return Math.hypot(cx, cy);
}

function normalizeBoxInput(
  rawBox: unknown,
  idx: number
): { ok: true; box: KeepoutBoxSpec } | { ok: false; error: string } {
  if (!isPlainRecord(rawBox)) {
    return { ok: false, error: `keepoutBoxes[${idx}] must be an object.` };
  }
  const rawName = typeof rawBox.name === 'string' ? rawBox.name.trim() : '';
  if (!rawName || !SAFE_ID_RE.test(rawName)) {
    return {
      ok: false,
      error: `keepoutBoxes[${idx}].name must match /^[A-Za-z0-9_-]{1,64}$/.`,
    };
  }
  const rawMin = rawBox.min ?? rawBox.min_m;
  const rawMax = rawBox.max ?? rawBox.max_m;
  if (!isFiniteTriple(rawMin) || !isFiniteTriple(rawMax)) {
    return {
      ok: false,
      error: `keepoutBoxes[${idx}] must provide finite 3D min/max vectors.`,
    };
  }
  const min: [number, number, number] = [rawMin[0], rawMin[1], rawMin[2]];
  const max: [number, number, number] = [rawMax[0], rawMax[1], rawMax[2]];
  for (let axis = 0; axis < 3; axis++) {
    if (min[axis] >= max[axis]) {
      return {
        ok: false,
        error: `keepoutBoxes[${idx}] has inverted bounds on axis ${axis} (min >= max).`,
      };
    }
    if (max[axis] - min[axis] < MIN_KEEPOUT_SPAN_M) {
      return {
        ok: false,
        error: `keepoutBoxes[${idx}] ('${rawName}') span on axis ${axis} must be >= ${MIN_KEEPOUT_SPAN_M} m.`,
      };
    }
  }
  if (
    min[0] < -0.6 ||
    max[0] > 0.8 ||
    min[1] < -0.6 ||
    max[1] > 0.6 ||
    min[2] < -0.1 ||
    max[2] > 0.8
  ) {
    return {
      ok: false,
      error: `keepoutBoxes[${idx}] ('${rawName}') exceeds workspace bounds (x:[-0.6,0.8], y:[-0.6,0.6], z:[-0.1,0.8]).`,
    };
  }
  const baseDist = closestDistanceFromOriginXY(min[0], max[0], min[1], max[1]);
  if (min[2] < BASE_COLLISION_HEIGHT_M && baseDist < BASE_COLLISION_RADIUS_M) {
    return {
      ok: false,
      error: `keepoutBoxes[${idx}] ('${rawName}') invades the robot base safety cylinder (r < ${BASE_COLLISION_RADIUS_M}m at z < ${BASE_COLLISION_HEIGHT_M}m).`,
    };
  }
  return {
    ok: true,
    box: {
      name: rawName,
      min,
      max,
    },
  };
}

function rejectAmbiguousPairs(
  rec: Record<string, unknown>,
  pairs: ReadonlyArray<readonly [string, string]>
): string | null {
  for (const [k1, k2] of pairs) {
    if (rec[k1] !== undefined && rec[k2] !== undefined) {
      return `Ambiguous payload: provide either '${k1}' or '${k2}', not both.`;
    }
  }
  return null;
}

const ASSET_ALIAS_PAIRS: ReadonlyArray<readonly [string, string]> = [
  ['baseTemplateId', 'base_template_id'],
  ['toolId', 'tool_id'],
  ['toolId', 'default_tool'],
  ['tool_id', 'default_tool'],
  ['targetLabel', 'target_label'],
  ['tableZ', 'table_z'],
  ['tableZ', 'table_z_m'],
  ['table_z', 'table_z_m'],
  ['objectSizeMm', 'object_size_mm'],
  ['keepoutBoxes', 'keepout_boxes'],
];

function normalizeKeepoutBoxArray(
  rawBoxes: unknown,
  fieldLabel = 'keepoutBoxes'
): { ok: true; boxes: KeepoutBoxSpec[] } | { ok: false; error: string } {
  if (!Array.isArray(rawBoxes)) {
    return { ok: false, error: `${fieldLabel} must be an array.` };
  }
  if (rawBoxes.length > MAX_KEEPOUT_BOXES) {
    return { ok: false, error: `${fieldLabel} cannot exceed ${MAX_KEEPOUT_BOXES} items.` };
  }
  const boxes: KeepoutBoxSpec[] = [];
  const seenNames = new Set<string>();
  for (let i = 0; i < rawBoxes.length; i++) {
    const boxRes = normalizeBoxInput(rawBoxes[i], i);
    if (!boxRes.ok) return boxRes;
    if (seenNames.has(boxRes.box.name)) {
      return { ok: false, error: `Duplicate keepout box name '${boxRes.box.name}' in manifest.` };
    }
    seenNames.add(boxRes.box.name);
    boxes.push(boxRes.box);
  }
  return { ok: true, boxes };
}

/**
 * Clone and strictly validate a user-imported custom sandbox asset (`rebot-sandbox-asset/v1` or `scene.json`/`bundle.json`).
 * Never mutates the caller's input object.
 */
export function validateCustomSandboxAsset(
  raw: unknown
): { ok: true; asset: CustomSandboxAssetV1 } | { ok: false; error: string } {
  if (!isPlainRecord(raw)) {
    return { ok: false, error: 'Custom asset payload must be a JSON object.' };
  }
  const outerConflict = rejectAmbiguousPairs(raw, ASSET_ALIAS_PAIRS);
  if (outerConflict) {
    return { ok: false, error: outerConflict };
  }

  const rawFormat = raw.format;
  if (rawFormat === 'rebot-playground-bundle/v1' && isPlainRecord(raw.scene_manifest)) {
    const manifestClone: Record<string, unknown> = { ...raw.scene_manifest };
    if (raw.robot !== undefined) manifestClone.robot = raw.robot;
    if (raw.blocks !== undefined) manifestClone.blocks = raw.blocks;
    if (raw.scene !== undefined) manifestClone.scene = raw.scene;
    if (raw.baseTemplateId !== undefined || raw.base_template_id !== undefined) {
      delete manifestClone.baseTemplateId;
      delete manifestClone.base_template_id;
      manifestClone.baseTemplateId = raw.baseTemplateId ?? raw.base_template_id;
    }
    if (raw.targetLabel !== undefined || raw.target_label !== undefined) {
      delete manifestClone.targetLabel;
      delete manifestClone.target_label;
      manifestClone.targetLabel = raw.targetLabel ?? raw.target_label;
    }
    if (raw.tableZ !== undefined || raw.table_z !== undefined || raw.table_z_m !== undefined) {
      delete manifestClone.tableZ;
      delete manifestClone.table_z;
      delete manifestClone.table_z_m;
      manifestClone.tableZ = raw.tableZ ?? raw.table_z ?? raw.table_z_m;
    }
    if (raw.objectSizeMm !== undefined || raw.object_size_mm !== undefined) {
      delete manifestClone.objectSizeMm;
      delete manifestClone.object_size_mm;
      manifestClone.objectSizeMm = raw.objectSizeMm ?? raw.object_size_mm;
    }
    if (raw.keepoutBoxes !== undefined || raw.keepout_boxes !== undefined) {
      delete manifestClone.keepoutBoxes;
      delete manifestClone.keepout_boxes;
      manifestClone.keepoutBoxes = raw.keepoutBoxes ?? raw.keepout_boxes;
    }
    const outerTool = raw.toolId ?? raw.tool_id ?? raw.default_tool;
    if (outerTool !== undefined) {
      if (typeof outerTool !== 'string' || !SAFE_ID_RE.test(outerTool.trim())) {
        return { ok: false, error: 'toolId must match /^[A-Za-z0-9_-]{1,64}$/.' };
      }
    }
    const toolManifestIo = isPlainRecord(raw.tool_manifest) ? raw.tool_manifest.io : undefined;
    return armdSceneManifestToCustomAsset(manifestClone, {
      source: 'local',
      ...(typeof outerTool === 'string' ? { activeTool: outerTool.trim() } : {}),
      extraIo: toolManifestIo,
    });
  }

  if (
    rawFormat === undefined &&
    (raw.world_xml !== undefined ||
      raw.robots !== undefined ||
      raw.objects !== undefined ||
      raw.io !== undefined ||
      raw.default_tool !== undefined)
  ) {
    return armdSceneManifestToCustomAsset(raw, { source: 'local' });
  }

  if (
    rawFormat !== undefined &&
    rawFormat !== 'rebot-sandbox-asset/v1' &&
    rawFormat !== 'rebot-playground-bundle/v1'
  ) {
    return {
      ok: false,
      error: `Unsupported asset format '${String(rawFormat)}'. Expected 'rebot-sandbox-asset/v1'.`,
    };
  }

  const manifest = isPlainRecord(raw.scene_manifest) ? raw.scene_manifest : null;

  const rawId = raw.id ?? raw.scene_id ?? manifest?.id;
  if (typeof rawId !== 'string' || !SAFE_ID_RE.test(rawId.trim())) {
    return { ok: false, error: 'Asset id must match /^[A-Za-z0-9_-]{1,64}$/.' };
  }
  const id = rawId.trim();

  const rawName = raw.name ?? raw.title ?? manifest?.name ?? id;
  if (typeof rawName !== 'string' || rawName.trim().length === 0 || rawName.trim().length > 80) {
    return { ok: false, error: 'Asset name must be a non-empty string (<= 80 chars).' };
  }
  const name = rawName.trim();

  const rawBaseTemplate = raw.baseTemplateId ?? raw.base_template_id;
  let explicitBaseTemplate: SandboxTemplateId | undefined;
  if (rawBaseTemplate !== undefined) {
    if (typeof rawBaseTemplate !== 'string' || !isSandboxTemplateId(rawBaseTemplate)) {
      return {
        ok: false,
        error: `Invalid baseTemplateId '${String(rawBaseTemplate)}'.`,
      };
    }
    explicitBaseTemplate = rawBaseTemplate;
  }

  const rawRobot = raw.robot !== undefined ? raw.robot : manifest?.robot;
  let robot: RobotId;
  if (rawRobot !== undefined) {
    if (rawRobot !== 'b601dm' && rawRobot !== 'so-arm101') {
      return { ok: false, error: `Unsupported robot '${String(rawRobot)}'. Expected 'b601dm' or 'so-arm101'.` };
    }
    robot = rawRobot;
  } else if (explicitBaseTemplate) {
    robot = getTemplate(explicitBaseTemplate)?.robot ?? 'b601dm';
  } else {
    robot = 'b601dm';
  }

  const baseTemplateId: SandboxTemplateId =
    explicitBaseTemplate ?? (robot === 'so-arm101' ? 'template_so101_pick' : 'template_coffee');

  const tplRobot = getTemplate(baseTemplateId)?.robot;
  if (tplRobot && tplRobot !== robot) {
    return {
      ok: false,
      error: `Robot '${robot}' is incompatible with baseTemplateId '${baseTemplateId}' (expects '${tplRobot}').`,
    };
  }

  const rawToolId = raw.toolId ?? raw.tool_id ?? raw.default_tool ?? manifest?.default_tool ?? 'default';
  if (typeof rawToolId !== 'string' || !SAFE_ID_RE.test(rawToolId.trim())) {
    return { ok: false, error: 'toolId must match /^[A-Za-z0-9_-]{1,64}$/.' };
  }
  const toolId = rawToolId.trim();

  const rawTargetLabel = raw.targetLabel ?? raw.target_label ?? manifest?.target_label;
  let targetLabel: string | undefined;
  if (rawTargetLabel !== undefined) {
    if (typeof rawTargetLabel !== 'string') {
      return { ok: false, error: 'targetLabel must be a string.' };
    }
    const trimmed = rawTargetLabel.trim();
    if (trimmed.length > 0) {
      if (!SAFE_LABEL_RE.test(trimmed)) {
        return { ok: false, error: 'targetLabel must match /^[A-Za-z0-9 _.-]{1,64}$/.' };
      }
      targetLabel = trimmed;
    }
  }

  const rawTableZ = raw.tableZ ?? raw.table_z ?? raw.table_z_m ?? manifest?.table_z_m;
  let tableZ: number | undefined;
  if (rawTableZ !== undefined) {
    if (typeof rawTableZ !== 'number' || !Number.isFinite(rawTableZ) || rawTableZ < -0.05 || rawTableZ > 0.15) {
      return { ok: false, error: 'tableZ must be a finite number between -0.05 and 0.15 metres.' };
    }
    tableZ = rawTableZ;
  }

  const rawSizeMm = raw.objectSizeMm ?? raw.object_size_mm;
  let objectSizeMm: [number, number, number] | undefined;
  if (rawSizeMm !== undefined) {
    if (!isFiniteTriple(rawSizeMm) || rawSizeMm.some((v) => v < 10 || v > 200)) {
      return { ok: false, error: 'objectSizeMm must be 3 finite numbers between 10 and 200 mm.' };
    }
    objectSizeMm = [rawSizeMm[0], rawSizeMm[1], rawSizeMm[2]];
  }

  const rawKeepouts = raw.keepoutBoxes ?? raw.keepout_boxes ?? manifest?.keepout_boxes;
  let keepoutBoxes: KeepoutBoxSpec[] | undefined;
  if (rawKeepouts !== undefined) {
    const kRes = normalizeKeepoutBoxArray(rawKeepouts, 'keepoutBoxes');
    if (!kRes.ok) return kRes;
    keepoutBoxes = kRes.boxes;
  }

  let validatedScene: Partial<SandboxSceneSpec> | undefined;
  let validatedBlocks: SandboxBlock[] | undefined;
  if (raw.scene !== undefined || raw.blocks !== undefined) {
    const patchPayload: Record<string, unknown> = { templateId: baseTemplateId };
    if (raw.scene !== undefined) patchPayload.scene = raw.scene;
    if (raw.blocks !== undefined) patchPayload.blocks = raw.blocks;
    const patchRes = validateSandboxPatch(patchPayload, baseTemplateId);
    if (!patchRes.ok) {
      return { ok: false, error: patchRes.error };
    }
    validatedScene = patchRes.patch.scene;
    validatedBlocks = patchRes.patch.blocks;
  }

  let source: 'local' | 'armd' | undefined;
  if (raw.source !== undefined) {
    if (raw.source !== 'local' && raw.source !== 'armd') {
      return { ok: false, error: `Unsupported asset source '${String(raw.source)}'.` };
    }
    source = raw.source;
  }

  let armdSceneId: string | undefined;
  const rawArmdSceneId = raw.armdSceneId ?? raw.armd_scene_id;
  if (rawArmdSceneId !== undefined) {
    if (typeof rawArmdSceneId !== 'string' || !SAFE_ARMD_PACK_ID_RE.test(rawArmdSceneId.trim())) {
      return { ok: false, error: 'armdSceneId must be a valid pack id (<= 64 chars).' };
    }
    armdSceneId = rawArmdSceneId.trim();
  }

  let armdBaseUrl: string | undefined;
  const rawBaseUrl = raw.armdBaseUrl ?? raw.armd_base_url;
  if (rawBaseUrl !== undefined) {
    if (typeof rawBaseUrl !== 'string') {
      return { ok: false, error: 'armdBaseUrl must be a URL string.' };
    }
    const normUrl = normalizeArmdHttpUrl(rawBaseUrl);
    if (!normUrl.ok) {
      return { ok: false, error: `armdBaseUrl invalid: ${normUrl.error}` };
    }
    armdBaseUrl = normUrl.url;
  }

  let armdPolicyId: string | null | undefined;
  const rawPolicyId =
    'armdPolicyId' in raw ? raw.armdPolicyId : 'armd_policy_id' in raw ? raw.armd_policy_id : undefined;
  if (rawPolicyId !== undefined) {
    if (rawPolicyId === null || rawPolicyId === '') {
      armdPolicyId = null;
    } else if (typeof rawPolicyId === 'string' && SAFE_ARMD_PACK_ID_RE.test(rawPolicyId.trim())) {
      armdPolicyId = rawPolicyId.trim();
    } else {
      return { ok: false, error: 'armdPolicyId must be a valid policy id or null.' };
    }
  }

  let armdMode: 'none' | 'wasm' | 'sim' | undefined;
  const rawArmdMode = raw.armdMode ?? raw.armd_mode;
  if (rawArmdMode !== undefined) {
    if (rawArmdMode !== 'none' && rawArmdMode !== 'wasm' && rawArmdMode !== 'sim') {
      return { ok: false, error: `Invalid armdMode '${String(rawArmdMode)}'.` };
    }
    armdMode = rawArmdMode;
  }

  let suggestedPoses: string[] | undefined;
  const rawSuggestedPoses = raw.suggestedPoses ?? raw.suggested_poses;
  if (rawSuggestedPoses !== undefined) {
    if (!Array.isArray(rawSuggestedPoses) || rawSuggestedPoses.length > 32) {
      return { ok: false, error: 'suggestedPoses must be an array (<= 32 entries).' };
    }
    suggestedPoses = [];
    for (const p of rawSuggestedPoses) {
      if (typeof p !== 'string' || !SAFE_ID_RE.test(p.trim())) {
        return { ok: false, error: 'Each suggestedPoses entry must match /^[A-Za-z0-9_-]{1,64}$/.' };
      }
      suggestedPoses.push(p.trim());
    }
  }

  let hasComposedXml: boolean | undefined;
  const rawHasXml = raw.hasComposedXml ?? raw.has_composed_xml;
  if (rawHasXml !== undefined) {
    if (typeof rawHasXml !== 'boolean') {
      return { ok: false, error: 'hasComposedXml must be a boolean.' };
    }
    hasComposedXml = rawHasXml;
  }

  let requiredHardwareIo: string[] | undefined;
  const rawReqIo = raw.requiredHardwareIo ?? raw.required_hardware_io;
  if (rawReqIo !== undefined) {
    if (!Array.isArray(rawReqIo) || rawReqIo.some((v) => typeof v !== 'string' || !v.trim())) {
      return { ok: false, error: 'requiredHardwareIo must be an array of non-empty strings.' };
    }
    requiredHardwareIo = Array.from(new Set(rawReqIo.map((v) => v.trim())));
  }

  const asset: CustomSandboxAssetV1 = {
    format: 'rebot-sandbox-asset/v1',
    id,
    name,
    baseTemplateId,
    robot,
    toolId,
    ...(targetLabel !== undefined ? { targetLabel } : {}),
    ...(tableZ !== undefined ? { tableZ } : {}),
    ...(objectSizeMm !== undefined ? { objectSizeMm } : {}),
    ...(validatedScene !== undefined ? { scene: validatedScene } : {}),
    ...(validatedBlocks !== undefined ? { blocks: validatedBlocks } : {}),
    ...(keepoutBoxes !== undefined ? { keepoutBoxes } : {}),
    ...(source !== undefined ? { source } : {}),
    ...(armdSceneId !== undefined ? { armdSceneId } : {}),
    ...(armdBaseUrl !== undefined ? { armdBaseUrl } : {}),
    ...(armdPolicyId !== undefined ? { armdPolicyId } : {}),
    ...(armdMode !== undefined ? { armdMode } : {}),
    ...(suggestedPoses !== undefined ? { suggestedPoses } : {}),
    ...(hasComposedXml !== undefined ? { hasComposedXml } : {}),
    ...(requiredHardwareIo !== undefined ? { requiredHardwareIo } : {}),
  };

  return { ok: true, asset };
}

/**
 * Convert an armd `/api/v1/sandbox/scenes/{id}` or `/bundle` SceneManifest into a validated `CustomSandboxAssetV1`.
 */
export function armdSceneManifestToCustomAsset(
  rawManifest: unknown,
  opts: {
    activeTool?: string;
    activePolicy?: string | null;
    armdBaseUrl?: string;
    armdMode?: 'none' | 'wasm' | 'sim';
    hasComposedXml?: boolean;
    source?: 'local' | 'armd';
    extraIo?: unknown;
  } = {}
): { ok: true; asset: CustomSandboxAssetV1 } | { ok: false; error: string } {
  if (!isPlainRecord(rawManifest)) {
    return { ok: false, error: 'armd scene manifest must be a JSON object.' };
  }
  const conflict = rejectAmbiguousPairs(rawManifest, ASSET_ALIAS_PAIRS);
  if (conflict) {
    return { ok: false, error: conflict };
  }
  const effectiveSource: 'local' | 'armd' = opts.source ?? 'armd';
  const rawId = typeof rawManifest.id === 'string' ? rawManifest.id.trim() : '';
  if (!rawId || !SAFE_ARMD_PACK_ID_RE.test(rawId)) {
    return { ok: false, error: 'armd scene manifest must provide a valid id.' };
  }
  const safeId = rawId.slice(0, 64);

  let manifestName = rawId;
  if (rawManifest.name !== undefined) {
    if (typeof rawManifest.name !== 'string' || !rawManifest.name.trim() || rawManifest.name.trim().length > 80) {
      return { ok: false, error: 'Manifest name must be a non-empty string (<= 80 chars).' };
    }
    manifestName = rawManifest.name.trim();
  }

  let declaredRobot: RobotId | undefined;
  if (rawManifest.robot !== undefined) {
    if (rawManifest.robot !== 'b601dm' && rawManifest.robot !== 'so-arm101') {
      return {
        ok: false,
        error: `Unsupported manifest robot '${String(rawManifest.robot)}'. Expected 'b601dm' or 'so-arm101'.`,
      };
    }
    declaredRobot = rawManifest.robot;
  }

  let supportedRobots: RobotId[] = [];
  if (rawManifest.robots !== undefined) {
    if (!Array.isArray(rawManifest.robots)) {
      return { ok: false, error: 'robots must be an array of robot IDs.' };
    }
    const normalized: string[] = [];
    for (const r of rawManifest.robots) {
      if (typeof r !== 'string' || !r.trim()) {
        return { ok: false, error: 'Each robots entry must be a non-empty string.' };
      }
      normalized.push(r.trim().toLowerCase());
    }
    supportedRobots = normalized.filter(
      (r): r is RobotId => r === 'b601dm' || r === 'so-arm101'
    );
    if (normalized.length > 0 && supportedRobots.length === 0) {
      return {
        ok: false,
        error: 'robots list contains no supported robot model (expected b601dm or so-arm101).',
      };
    }
    if (declaredRobot && supportedRobots.length > 0 && !supportedRobots.includes(declaredRobot)) {
      return {
        ok: false,
        error: `Manifest robot '${declaredRobot}' is not listed in robots [${supportedRobots.join(', ')}].`,
      };
    }
  }

  if (rawManifest.objects !== undefined && !Array.isArray(rawManifest.objects)) {
    return { ok: false, error: 'objects must be an array.' };
  }
  if (rawManifest.io !== undefined && !Array.isArray(rawManifest.io)) {
    return { ok: false, error: 'io must be an array.' };
  }
  if (rawManifest.poses !== undefined && !isPlainRecord(rawManifest.poses)) {
    return { ok: false, error: 'poses must be an object map.' };
  }
  if (rawManifest.scene !== undefined && !isPlainRecord(rawManifest.scene)) {
    return { ok: false, error: 'scene must be a JSON object.' };
  }
  if (rawManifest.blocks !== undefined && !Array.isArray(rawManifest.blocks)) {
    return { ok: false, error: 'blocks must be an array.' };
  }

  const declaredToolRaw = rawManifest.toolId ?? rawManifest.tool_id ?? rawManifest.default_tool;
  let defaultTool = 'default';
  if (declaredToolRaw !== undefined) {
    if (typeof declaredToolRaw !== 'string' || !SAFE_ID_RE.test(declaredToolRaw.trim())) {
      return { ok: false, error: 'default_tool must match /^[A-Za-z0-9_-]{1,64}$/.' };
    }
    defaultTool = declaredToolRaw.trim();
  }
  const activeTool = opts.activeTool && SAFE_ID_RE.test(opts.activeTool.trim()) ? opts.activeTool.trim() : '';
  const toolId = activeTool || defaultTool;

  const combinedIo = [
    ...(Array.isArray(rawManifest.io) ? rawManifest.io : []),
    ...(Array.isArray(opts.extraIo) ? opts.extraIo : []),
  ];
  const ioText = JSON.stringify(combinedIo).toLowerCase();
  const inferredIo = inferRequiredHardwareIo({ toolId, io: combinedIo });

  const explicitTplRaw = rawManifest.base_template_id ?? rawManifest.baseTemplateId;
  let explicitTpl: SandboxTemplateId | undefined;
  if (explicitTplRaw !== undefined) {
    if (typeof explicitTplRaw !== 'string' || !isSandboxTemplateId(explicitTplRaw)) {
      return { ok: false, error: `Invalid base_template_id '${String(explicitTplRaw)}'.` };
    }
    explicitTpl = explicitTplRaw;
  }

  let robot: RobotId;
  let baseTemplateId: SandboxTemplateId;
  if (explicitTpl) {
    const tplRobot = getTemplate(explicitTpl)?.robot ?? 'b601dm';
    if (declaredRobot && declaredRobot !== tplRobot) {
      return {
        ok: false,
        error: `Template '${explicitTpl}' requires robot '${tplRobot}', incompatible with '${declaredRobot}'.`,
      };
    }
    if (supportedRobots.length > 0 && !supportedRobots.includes(tplRobot)) {
      return {
        ok: false,
        error: `Template '${explicitTpl}' requires robot '${tplRobot}', incompatible with robots [${supportedRobots.join(', ')}].`,
      };
    }
    robot = tplRobot;
    baseTemplateId = explicitTpl;
  } else {
    if (declaredRobot) {
      robot = declaredRobot;
    } else if (supportedRobots.includes('so-arm101') && !supportedRobots.includes('b601dm')) {
      robot = 'so-arm101';
    } else {
      robot = 'b601dm';
    }
    if (robot === 'so-arm101') {
      baseTemplateId = 'template_so101_pick';
    } else if (rawId.includes('dual_cable') || rawId.includes('cable_routing')) {
      baseTemplateId = 'template_dual_cable';
    } else if (toolId.includes('thin_compliant') || rawId.includes('assembly')) {
      baseTemplateId = 'template_module_assembly';
    } else if (toolId.includes('screwdriver') || rawId.includes('screw')) {
      baseTemplateId = 'template_screwdriver';
    } else if (toolId.includes('suction') || rawId.includes('pcb') || ioText.includes('vacuum') || ioText.includes('fixture')) {
      baseTemplateId = 'template_pcb';
    } else {
      baseTemplateId = 'template_coffee';
    }
  }

  const rawTargetLabel = rawManifest.targetLabel ?? rawManifest.target_label;
  let targetLabel = '';
  if (rawTargetLabel !== undefined) {
    if (typeof rawTargetLabel !== 'string') {
      return { ok: false, error: 'targetLabel must be a string.' };
    }
    targetLabel = rawTargetLabel.trim();
  } else if (Array.isArray(rawManifest.objects)) {
    for (const obj of rawManifest.objects) {
      if (!isPlainRecord(obj)) continue;
      const cand = String(obj.class_name ?? obj.name ?? '').trim();
      if (cand && SAFE_LABEL_RE.test(cand)) {
        targetLabel = cand;
        break;
      }
    }
  }

  const rawTableZ = rawManifest.tableZ ?? rawManifest.table_z ?? rawManifest.table_z_m;
  const rawObjectSizeMm = rawManifest.objectSizeMm ?? rawManifest.object_size_mm;

  const rawKeepoutsInput = rawManifest.keepoutBoxes ?? rawManifest.keepout_boxes;
  if (rawKeepoutsInput !== undefined && !Array.isArray(rawKeepoutsInput)) {
    return { ok: false, error: 'keepout_boxes must be an array.' };
  }
  const rawKeepouts = Array.isArray(rawKeepoutsInput) ? rawKeepoutsInput : [];
  let inferredDividerMm: 0 | 50 | 80 | 110 | undefined;
  for (const box of rawKeepouts) {
    if (!isPlainRecord(box)) continue;
    const bName = String(box.name ?? '').toLowerCase();
    const min = (box.min ?? box.min_m) as unknown;
    const max = (box.max ?? box.max_m) as unknown;
    if (bName.includes('divider') && isFiniteTriple(min) && isFiniteTriple(max)) {
      const hMm = (max[2] - min[2]) * 1000;
      const maxCap = getTemplateSandboxCapabilities(baseTemplateId).maxDividerMm;
      const choices = ([0, 50, 80, 110] as const).filter((v) => v <= maxCap);
      let best = choices[0] ?? 0;
      for (const c of choices) {
        if (Math.abs(c - hMm) < Math.abs(best - hMm)) best = c;
      }
      inferredDividerMm = best;
      break;
    }
  }

  const suggestedPoses: string[] = [];
  if (isPlainRecord(rawManifest.poses)) {
    for (const k of Object.keys(rawManifest.poses).slice(0, 32)) {
      const pName = k.trim();
      if (SAFE_ID_RE.test(pName)) suggestedPoses.push(pName);
    }
  }

  const hasExplicitBlocks = Array.isArray(rawManifest.blocks);
  let blocks: SandboxBlock[] | undefined = hasExplicitBlocks
    ? (rawManifest.blocks as SandboxBlock[])
    : defaultBlocksForTemplate(baseTemplateId);
  if (!hasExplicitBlocks && targetLabel && blocks) {
    blocks = blocks.map((b) => (b.kind === 'detect' ? { ...b, vision: 'yolo', targetLabel } : b));
  }
  if (!hasExplicitBlocks && inferredDividerMm !== undefined && blocks) {
    const clearance = inferredDividerMm >= 80 ? 'bypass' : inferredDividerMm >= 50 ? 'high' : 'low';
    const viaZ = clearance === 'low' ? 0.06 : 0.11;
    blocks = blocks.map((b) => (b.kind === 'via' ? { ...b, clearance, viaZ } : b));
  }

  return validateCustomSandboxAsset({
    format: 'rebot-sandbox-asset/v1',
    id: safeId,
    name: manifestName,
    baseTemplateId,
    robot,
    toolId,
    ...(targetLabel ? { targetLabel } : {}),
    ...(rawTableZ !== undefined ? { tableZ: rawTableZ } : {}),
    ...(rawObjectSizeMm !== undefined ? { objectSizeMm: rawObjectSizeMm } : {}),
    scene: {
      ...(isPlainRecord(rawManifest.scene) ? rawManifest.scene : {}),
      ...(inferredDividerMm !== undefined ? { dividerHeightMm: inferredDividerMm } : {}),
    },
    blocks,
    ...(rawKeepouts.length > 0 ? { keepoutBoxes: rawKeepouts } : {}),
    ...(inferredIo.length > 0 ? { requiredHardwareIo: inferredIo } : {}),
    source: effectiveSource,
    ...(effectiveSource === 'armd' ? { armdSceneId: rawId } : {}),
    ...(opts.armdBaseUrl ? { armdBaseUrl: opts.armdBaseUrl } : {}),
    ...(opts.activePolicy !== undefined ? { armdPolicyId: opts.activePolicy } : {}),
    ...(opts.armdMode ? { armdMode: opts.armdMode } : {}),
    ...(suggestedPoses.length ? { suggestedPoses } : {}),
    ...(opts.hasComposedXml !== undefined ? { hasComposedXml: opts.hasComposedXml } : {}),
  });
}

export interface ArmdSandboxSceneReader {
  getApiBaseUrl: () => string;
  fetchSandboxCatalog: () => Promise<ArmdSandboxCatalogResult>;
  fetchSandboxScene: (sceneId: string) => Promise<ArmdSandboxSceneDetailedResult | ArmdSandboxSceneResult>;
  fetchSandboxBundle: () => Promise<ArmdSandboxBundleDetailedResult | ArmdSandboxBundleResult>;
}

/** Construct a BundleFile carrying scene_digest, tool_digest, and per-asset sha256 for PhysicsEngineWorker. */
export function buildArmdWasmBundle(params: {
  asset: CustomSandboxAssetV1;
  bundleData: ArmdBundleTransferPayload;
  fetchedAssets?: ReadonlyArray<ArmdSandboxPackAssetEntry>;
}): BundleFile & {
  scene_digest?: string;
  tool_digest?: string;
  policy_digest?: string;
  sandbox_base_url?: string;
  assets?: ArmdSandboxPackAssetEntry[];
  scene_assets?: ArmdSandboxPackAssetEntry[];
  tool_assets?: ArmdSandboxPackAssetEntry[];
  asset_digests?: Record<string, string>;
} {
  const { asset, bundleData, fetchedAssets } = params;
  const resolvedAssets = fetchedAssets ? clonePackAssetEntries(fetchedAssets) : clonePackAssetEntries(bundleData.assets);
  const resolvedSceneAssets = clonePackAssetEntries(bundleData.sceneAssets);
  const resolvedToolAssets = clonePackAssetEntries(bundleData.toolAssets);

  if (fetchedAssets && fetchedAssets.length > 0) {
    const byKey = new Map<string, ArmdSandboxPackAssetEntry>();
    for (const f of fetchedAssets) {
      byKey.set(`${f.kind ?? 'scene'}:${f.path}`, f);
      if (!byKey.has(f.path)) byKey.set(f.path, f);
    }
    const hydrate = (list?: ArmdSandboxPackAssetEntry[]) => {
      if (!list) return;
      for (let i = 0; i < list.length; i++) {
        const hit = byKey.get(`${list[i].kind ?? 'scene'}:${list[i].path}`) ?? byKey.get(list[i].path);
        if (hit) {
          list[i] = {
            ...list[i],
            ...(hit.bytes ? { bytes: new Uint8Array(hit.bytes) } : {}),
            ...(hit.sha256 ? { sha256: hit.sha256 } : {}),
          };
        }
      }
    };
    hydrate(resolvedSceneAssets);
    hydrate(resolvedToolAssets);
  }
  const hasSplitAssets = Boolean(
    (resolvedSceneAssets && resolvedSceneAssets.length > 0) ||
      (resolvedToolAssets && resolvedToolAssets.length > 0)
  );

  const sceneId = asset.armdSceneId || bundleData.activeScene || asset.id;
  const toolId = bundleData.activeTool || asset.toolId || 'default';
  return {
    format: 'rebot-playground-bundle/v1',
    bundle_id: `armd_${sceneId}_${toolId}`,
    robot: asset.robot,
    scene_id: sceneId,
    tool_id: toolId,
    mjcf_xml: bundleData.composedXml || '<mujoco/>',
    scene_manifest: bundleData.sceneManifest ?? {},
    tool_manifest: bundleData.toolManifest ?? {},
    ...(bundleData.policyManifest ? { policy_manifest: bundleData.policyManifest } : {}),
    ...(asset.armdBaseUrl ? { sandbox_base_url: asset.armdBaseUrl } : {}),
    ...(bundleData.sceneDigest ? { scene_digest: bundleData.sceneDigest } : {}),
    ...(bundleData.toolDigest ? { tool_digest: bundleData.toolDigest } : {}),
    ...(bundleData.policyDigest ? { policy_digest: bundleData.policyDigest } : {}),
    ...(!hasSplitAssets && resolvedAssets ? { assets: resolvedAssets } : {}),
    ...(resolvedSceneAssets ? { scene_assets: resolvedSceneAssets } : {}),
    ...(resolvedToolAssets ? { tool_assets: resolvedToolAssets } : {}),
    ...(bundleData.assetDigests ? { asset_digests: { ...bundleData.assetDigests } } : {}),
  };
}

/** Fetch an armd scene manifest (by id or active bundle) and convert it into a validated CustomSandboxAssetV1. */
export async function fetchAndConvertArmdSceneAsset(
  client: ArmdSandboxSceneReader,
  sceneId?: string
): Promise<
  | { ok: true; asset: CustomSandboxAssetV1; catalog: ArmdSandboxCatalogResult; bundleData?: ArmdBundleTransferPayload }
  | { ok: false; code: 'MIXED_CONTENT' | 'UNSUPPORTED' | 'ARMD_UNREACHABLE' | 'SCENE_NOT_FOUND' | 'ARMD_ERROR' | 'INVALID_ASSET'; error: string; catalog?: ArmdSandboxCatalogResult }
> {
  const cat = await client.fetchSandboxCatalog();
  if (!cat.reachable || cat.unsupported || cat.error) {
    const isHttpOrProtoError =
      (typeof cat.status === 'number' && cat.status >= 400) ||
      cat.error === 'INVALID_RESPONSE' ||
      Boolean(cat.error?.startsWith('HTTP '));
    return {
      ok: false,
      code: cat.mixedContentBlocked
        ? 'MIXED_CONTENT'
        : cat.unsupported
          ? 'UNSUPPORTED'
          : isHttpOrProtoError
            ? 'ARMD_ERROR'
            : 'ARMD_UNREACHABLE',
      error: cat.error || 'Cannot reach armd sandbox endpoint.',
      catalog: cat,
    };
  }

  let manifest: Record<string, unknown> | null | undefined;
  let activeTool: string | undefined;
  let activePolicy: string | null = null;
  let effectiveMode: 'none' | 'wasm' | 'sim' = cat.mode;
  let hasComposedXml = false;
  let extraIo: unknown = undefined;
  let bundleData: ArmdBundleTransferPayload | undefined;

  if (sceneId) {
    const sc = (await client.fetchSandboxScene(sceneId)) as ArmdSandboxSceneDetailedResult;
    if (!sc.ok || !sc.manifest) {
      const isTransportDown = sc.status === 0 || (!sc.status && sc.error === 'CONNECTION');
      return {
        ok: false,
        code: sc.mixedContentBlocked
          ? 'MIXED_CONTENT'
          : sc.notFound
            ? 'SCENE_NOT_FOUND'
            : sc.unsupported
              ? 'UNSUPPORTED'
              : isTransportDown
                ? 'ARMD_UNREACHABLE'
                : 'ARMD_ERROR',
        error: sc.error || 'Scene not found.',
        catalog: cat,
      };
    }
    const returnedId = String(sc.manifest.id ?? sc.id ?? '').trim();
    if (returnedId !== sceneId) {
      return {
        ok: false,
        code: 'INVALID_ASSET',
        error: `Returned scene manifest id '${returnedId}' does not match requested '${sceneId}'.`,
        catalog: cat,
      };
    }
    manifest = sc.manifest;
    if (sceneId === cat.activeScene && cat.mode !== 'none' && cat.activeTool) {
      activeTool = cat.activeTool;
    }
    if (sceneId === cat.activeScene) activePolicy = cat.activePolicy;
    if (sc.digest || (sc.assets && sc.assets.length > 0) || sc.assetDigests) {
      bundleData = {
        mode: effectiveMode,
        activeScene: returnedId,
        activeTool,
        activePolicy,
        sceneManifest: manifest,
        ...(sc.digest ? { sceneDigest: sc.digest } : {}),
        ...(sc.assets ? { assets: sc.assets, sceneAssets: sc.assets } : {}),
        ...(sc.assetDigests ? { assetDigests: sc.assetDigests } : {}),
      };
    }
  } else {
    const bundle = (await client.fetchSandboxBundle()) as ArmdSandboxBundleDetailedResult;
    if (!bundle.ok || !bundle.sceneManifest) {
      const isTransportDown = bundle.status === 0 || (!bundle.status && bundle.error === 'CONNECTION');
      return {
        ok: false,
        code: bundle.mixedContentBlocked
          ? 'MIXED_CONTENT'
          : bundle.notFound
            ? 'SCENE_NOT_FOUND'
            : bundle.unsupported
              ? 'UNSUPPORTED'
              : isTransportDown
                ? 'ARMD_UNREACHABLE'
                : 'ARMD_ERROR',
        error: bundle.error || 'Failed to load active sandbox bundle.',
        catalog: cat,
      };
    }
    manifest = bundle.sceneManifest;
    const manifestId = typeof manifest.id === 'string' ? manifest.id.trim() : '';
    const bundleScene = typeof bundle.activeScene === 'string' ? bundle.activeScene.trim() : '';
    if (bundleScene && manifestId && bundleScene !== manifestId) {
      return {
        ok: false,
        code: 'INVALID_ASSET',
        error: `Active bundle scene '${bundleScene}' disagrees with scene_manifest.id '${manifestId}'.`,
        catalog: cat,
      };
    }
    effectiveMode = bundle.mode ?? 'none';
    if (effectiveMode !== 'none' && bundle.activeTool) {
      activeTool = bundle.activeTool;
    }
    activePolicy = bundle.activePolicy !== undefined ? bundle.activePolicy : null;
    hasComposedXml = Boolean(bundle.composedXml);
    extraIo = isPlainRecord(bundle.toolManifest) ? bundle.toolManifest.io : undefined;

    const sceneDigest = bundle.sceneDigest ?? bundle.scene_digest;
    const toolDigest = bundle.toolDigest ?? bundle.tool_digest;
    const policyDigest = bundle.policyDigest ?? bundle.policy_digest;
    if (
      bundle.composedXml ||
      sceneDigest ||
      toolDigest ||
      policyDigest ||
      bundle.assets?.length ||
      bundle.sceneAssets?.length ||
      bundle.toolAssets?.length ||
      bundle.assetDigests
    ) {
      bundleData = {
        mode: effectiveMode,
        activeScene: bundle.activeScene ?? manifestId,
        activeTool: bundle.activeTool ?? activeTool,
        activePolicy,
        composedXml: bundle.composedXml,
        sceneManifest: bundle.sceneManifest,
        toolManifest: bundle.toolManifest,
        policyManifest: bundle.policyManifest,
        ...(sceneDigest ? { sceneDigest } : {}),
        ...(toolDigest ? { toolDigest } : {}),
        ...(policyDigest ? { policyDigest } : {}),
        ...(bundle.assets ? { assets: bundle.assets } : {}),
        ...(bundle.sceneAssets ? { sceneAssets: bundle.sceneAssets } : {}),
        ...(bundle.toolAssets ? { toolAssets: bundle.toolAssets } : {}),
        ...(bundle.assetDigests ? { assetDigests: bundle.assetDigests } : {}),
      };
    }
  }

  const conv = armdSceneManifestToCustomAsset(manifest, {
    activeTool,
    activePolicy,
    armdBaseUrl: client.getApiBaseUrl(),
    armdMode: effectiveMode,
    hasComposedXml,
    source: 'armd',
    extraIo,
  });
  if (!conv.ok) {
    return { ok: false, code: 'INVALID_ASSET', error: conv.error, catalog: cat };
  }
  if (bundleData) {
    setArmdBundlePayload(conv.asset, bundleData);
  }
  return {
    ok: true,
    asset: conv.asset,
    catalog: cat,
    ...(bundleData ? { bundleData } : {}),
  };
}

function pushUniquePose(list: RequiredPoseSpec[], spec: RequiredPoseSpec): void {
  if (!list.some((item) => item.name === spec.name)) {
    list.push(spec);
  }
}

/**
 * Derive real-arm hardware, capability, pose, I/O, and safety requirements purely from the
 * active sandbox scene, block pipeline, and optional custom asset.
 */
export function deriveRealArmRequirements(params: {
  templateId: string;
  config: JobRunConfig;
  blocks: SandboxBlock[];
  scene?: SandboxSceneSpec;
  customAsset?: CustomSandboxAssetV1 | null;
  baseKeepoutBoxes?: KeepoutBoxSpec[];
}): RealArmRequirements {
  const { templateId, config, blocks, scene, customAsset, baseKeepoutBoxes = [] } = params;
  const tpl = getTemplate(templateId);
  const robot: RobotId = customAsset?.robot ?? config.robot ?? tpl?.robot ?? 'b601dm';
  const toolId = config.toolId || customAsset?.toolId || 'default';

  const requiredHardwareIo = inferRequiredHardwareIo({
    toolId,
    customAsset,
    configRequiredIo: config.requiredHardwareIo,
  });

  const usesPolicy = Boolean(config.policyEnabled);
  const detectBlock = blocks.find((b) => b.kind === 'detect');
  const visionMode: SandboxVisionMode = detectBlock?.vision ?? 'fixed';
  const usesVision = visionMode !== 'fixed';

  const targetLabel = usesVision
    ? detectBlock?.targetLabel?.trim() ||
      customAsset?.targetLabel?.trim() ||
      defaultTargetLabelForTemplate(templateId)
    : null;

  const requiredPoses: RequiredPoseSpec[] = [];
  if (usesVision) {
    pushUniquePose(requiredPoses, {
      name: 'scan',
      role: 'scan',
      labelZh: '拍照位 (scan)',
      labelEn: 'Scan Pose (scan)',
    });
  } else if (blocks.some((b) => b.kind === 'pick')) {
    pushUniquePose(requiredPoses, {
      name: 'pick_target',
      role: 'pick',
      labelZh: '固定取料位 (pick_target)',
      labelEn: 'Fixed Pick Pose (pick_target)',
    });
  }

  for (const blk of blocks) {
    const extBlk = blk as SandboxBlock & {
      pose?: string;
      ng_pose?: string;
      ok_pose?: string;
    };
    if (extBlk.kind === 'place') {
      const tgt = extBlk.target ?? 'primary';
      if (tgt === 'ng_bin') {
        pushUniquePose(requiredPoses, {
          name: 'bin_ng',
          role: 'ng_bin',
          labelZh: '不良品框 (bin_ng)',
          labelEn: 'NG Bin Pose (bin_ng)',
        });
      } else if (tgt === 'tray') {
        pushUniquePose(requiredPoses, {
          name: 'tray',
          role: 'tray',
          labelZh: '托盘位 (tray)',
          labelEn: 'Tray Pose (tray)',
        });
      } else {
        pushUniquePose(requiredPoses, {
          name: 'primary',
          role: 'place',
          labelZh: '出料框位 (primary)',
          labelEn: 'Outfeed Bin Pose (primary)',
        });
      }
    } else if ((extBlk.kind as string) === 'move_pose') {
      const poseName = resolveSandboxPoseName(extBlk.pose, 'scan');
      const poseRoleMap: Record<string, 'ng_bin' | 'tray' | 'scan'> = {
        bin_ng: 'ng_bin',
        tray: 'tray',
        scan: 'scan',
      };
      pushUniquePose(requiredPoses, {
        name: poseName,
        role: poseRoleMap[poseName] ?? 'place',
        labelZh: `指定点位 (${poseName})`,
        labelEn: `Target Pose (${poseName})`,
      });
    } else if ((extBlk.kind as string) === 'branch_ng') {
      const ngPose = resolveSandboxPoseName(extBlk.ng_pose ?? 'bin_ng', 'bin_ng');
      const okPose = resolveSandboxPoseName(extBlk.ok_pose ?? 'primary', 'primary');
      pushUniquePose(requiredPoses, {
        name: ngPose,
        role: ngPose === 'bin_ng' ? 'ng_bin' : 'place',
        labelZh: `NG 分支点位 (${ngPose})`,
        labelEn: `NG Branch Pose (${ngPose})`,
      });
      pushUniquePose(requiredPoses, {
        name: okPose,
        role: okPose === 'tray' ? 'tray' : 'place',
        labelZh: `OK 分支点位 (${okPose})`,
        labelEn: `OK Branch Pose (${okPose})`,
      });
    }
  }

  const requiredCapabilities: string[] = ['poses', 'place'];
  if (usesVision) requiredCapabilities.push('grasp');
  if (config.keepoutActive) requiredCapabilities.push('keepout');

  const keepoutBoxes: Array<{
    name: string;
    min_m: [number, number, number];
    max_m: [number, number, number];
  }> = [];

  if (config.keepoutActive) {
    const merged = computeEffectiveKeepoutBoxes({
      templateId,
      baseKeepouts: baseKeepoutBoxes,
      sandboxScene: scene ?? config.sandboxScene,
      customKeepouts: customAsset?.keepoutBoxes ?? config.customKeepoutBoxes ?? [],
      keepoutActive: true,
    });
    for (const box of merged) {
      const min = (box.min_m ?? box.min) as [number, number, number];
      const max = (box.max_m ?? box.max) as [number, number, number];
      keepoutBoxes.push({
        name: box.name,
        min_m: [min[0], min[1], min[2]],
        max_m: [max[0], max[1], max[2]],
      });
    }
  }

  const rawSpeed = typeof config.speedScale === 'number' && Number.isFinite(config.speedScale) ? config.speedScale : 0.3;
  const rawLinear = typeof config.linearSpeedMps === 'number' && Number.isFinite(config.linearSpeedMps) ? config.linearSpeedMps : 0.04;

  return {
    templateId,
    ...(customAsset ? { customAssetId: customAsset.id, customAssetName: customAsset.name } : {}),
    robot,
    toolId,
    usesVision,
    visionMode,
    targetLabel,
    requiredCapabilities,
    requiredPoses,
    requiredHardwareIo,
    usesPolicy,
    hardwareReady: requiredHardwareIo.length === 0 && !usesPolicy,
    keepoutBoxes,
    firstRunSpeedScale: Math.min(0.3, Math.max(0.1, rawSpeed)),
    firstRunLinearMps: Math.min(0.04, Math.max(0.005, rawLinear)),
  };
}

function inferProbeRobotMismatch(probe: ArmdProbeResult, expected: RobotId): boolean {
  if (probe.robot && probe.robot !== expected) return true;
  if (typeof probe.dof === 'number') {
    if (expected === 'so-arm101' && probe.dof !== 6) return true;
    if (expected === 'b601dm' && probe.dof !== 7) return true;
  }
  return false;
}

/** Evaluate all preflight safety and readiness gates before allowing profile sync, pose teaching, or real-arm motion. */
export function evaluatePreflightChecks(params: {
  requirements: RealArmRequirements;
  probe: ArmdProbeResult | null;
  sandboxPassed: boolean;
  safetyAck: boolean;
  profileSynced?: boolean;
  visionTestResult?: ArmdDetectionResult | null;
  expectedToolDigest?: string | null;
  expectedToolManifest?: ToolManifest | Record<string, any> | null;
  expectedToolXml?: string | null;
}): PreflightEvaluation {
  const { requirements, probe, sandboxPassed, safetyAck, visionTestResult } = params;
  const profileSynced = params.profileSynced === true;
  const items: PreflightCheckItem[] = [];

  // 1. Sandbox passed
  items.push(
    sandboxPassed
      ? {
          id: 'sandbox_pass',
          status: 'pass',
          titleZh: 'WASM 沙盒仿真已通过',
          titleEn: 'WASM Sandbox Passed',
          detailZh: '当前配置与积木流程已在本地仿真中验证通过。',
          detailEn: 'Active config and block pipeline passed in local WASM simulation.',
        }
      : {
          id: 'sandbox_pass',
          status: 'block',
          titleZh: '尚未在沙盒中跑通',
          titleEn: 'Sandbox Simulation Not Passed',
          detailZh: '请先在沙盒模式运行一次“运行测试”并确认通过，再部署到实体机械臂。',
          detailEn: 'Run and pass at least one simulation cycle in Sandbox before deploying to the real arm.',
          fixZh: '关闭向导后点击底部“运行测试”，直到显示 PASS。',
          fixEn: 'Close the wizard and click Run Cycle until PASS appears.',
        }
  );

  // 2. External hardware I/O compatibility
  const hasIoGap = requirements.requiredHardwareIo.length > 0;
  items.push(
    !hasIoGap
      ? {
          id: 'hardware_io',
          status: 'pass',
          titleZh: '末端执行器真机就绪',
          titleEn: 'End-Effector Hardware Ready',
          detailZh: `使用标准夹爪（${requirements.toolId}），无需额外气动/电批 I/O 驱动。`,
          detailEn: `Uses standard gripper (${requirements.toolId}); no extra pneumatic/spindle driver required.`,
        }
      : {
          id: 'hardware_io',
          status: 'block',
          titleZh: '需要外部工具硬件驱动',
          titleEn: 'External Tool I/O Required',
          detailZh: `当前流程依赖 ${requirements.requiredHardwareIo.join(', ')}；armd 在非仿真模式下不会自动驱动实体吸盘/电批。`,
          detailEn: `Workflow uses ${requirements.requiredHardwareIo.join(', ')}; armd does not actuate physical suction/screwdriver hardware outside sim mode.`,
          fixZh: '工作坊真机演示请将末端切换为标准二指爪（default）或环口托杯夹爪。',
          fixEn: 'Switch End-Effector to Parallel Jaw (default) or Cup Ring Holder for live arm runs.',
        }
  );

  // 3. Policy daemon gate
  items.push(
    !requirements.usesPolicy
      ? {
          id: 'policy_daemon',
          status: 'pass',
          titleZh: '控制链路匹配（标准动作流）',
          titleEn: 'Control Mode Compatible',
          detailZh: '当前使用 detect / grasp / place 标准动作接口，可通过浏览器安全直连 armd。',
          detailEn: 'Uses standard detect / grasp / place actions supported directly over armd.',
        }
      : {
          id: 'policy_daemon',
          status: 'block',
          titleZh: 'ONNX 策略闭环需走 rebot-policy',
          titleEn: 'ONNX Policy Requires rebot-policy Daemon',
          detailZh: '神经网络伺服需要 >=10 Hz 连续帧与本地安全裁剪，禁止浏览器直接驱动真机。',
          detailEn: 'Closed-loop neural servoing requires >=10 Hz streaming via rebot-policy.',
          fixZh: '关闭 ONNX 策略开关改用 YOLO 检测抓放，或导出后运行 rebot-policy --policy onnx:<dir> --i-am-at-the-arm。',
          fixEn: 'Switch Detect block to YOLO or run rebot-policy --policy onnx:<dir> --i-am-at-the-arm.',
        }
  );

  // 4. Connection / Mixed Content
  const reachable = Boolean(probe?.reachable);
  if (!probe || !reachable) {
    const mixed = Boolean(probe?.mixedContentBlocked);
    items.push({
      id: 'connection',
      status: 'block',
      titleZh: mixed ? 'HTTPS 跨域/混合内容拦截' : '未连接 armd 真机服务',
      titleEn: mixed ? 'HTTPS Mixed Content Blocked' : 'armd Not Connected',
      detailZh: mixed
        ? `浏览器禁止在 HTTPS 页面中直连局域网 HTTP 地址（${probe?.apiBaseUrl}）。`
        : `请填写设备地址（如 http://192.168.42.1:8765）并点击“连接并预检”。${probe?.error ? ` (${probe.error})` : ''}`,
      detailEn: mixed
        ? `Browser blocks HTTP requests to ${probe?.apiBaseUrl} from an HTTPS page.`
        : `Enter device URL (e.g. http://192.168.42.1:8765) and click Connect & Probe.${probe?.error ? ` (${probe.error})` : ''}`,
      fixZh: mixed
        ? '请改用局域网 HTTP 同源地址打开本页面，或使用下方“离线 CLI 部署”导出 ZIP 执行。'
        : '确认机械臂已上电、armd 已启动且与电脑在同一网段。',
      fixEn: mixed
        ? 'Open this page over LAN HTTP or export the ZIP bundle and deploy via CLI.'
        : 'Verify armd is running and reachable on your network.',
    });
  } else {
    items.push({
      id: 'connection',
      status: 'pass',
      titleZh: 'armd 设备在线',
      titleEn: 'armd Online',
      detailZh: `已连接 ${probe.apiBaseUrl}`,
      detailEn: `Connected to ${probe.apiBaseUrl}`,
    });
  }

  // 5. Robot / DOF match
  const robotMismatch = reachable && probe ? inferProbeRobotMismatch(probe, requirements.robot) : false;
  if (reachable && probe) {
    items.push(
      !robotMismatch
        ? {
            id: 'robot_match',
            status: 'pass',
            titleZh: '机型匹配',
            titleEn: 'Robot Model Matched',
            detailZh: `目标机型 ${requirements.robot}（DOF ${probe.dof ?? (requirements.robot === 'so-arm101' ? 6 : 7)}）。`,
            detailEn: `Matched ${requirements.robot} (DOF ${probe.dof ?? (requirements.robot === 'so-arm101' ? 6 : 7)}).`,
          }
        : {
            id: 'robot_match',
            status: 'block',
            titleZh: '机型与沙盒模板不匹配',
            titleEn: 'Robot Model Mismatch',
            detailZh: `沙盒配置为 ${requirements.robot}，但连接的设备为 ${probe.robot ?? 'unknown'}（DOF=${probe.dof ?? '?'}）。`,
            detailEn: `Sandbox expects ${requirements.robot}, connected device reports ${probe.robot ?? 'unknown'} (DOF=${probe.dof ?? '?'}).`,
            fixZh: '请在沙盒切换匹配当前硬件的模板，或更换对应的机械臂连接。',
            fixEn: 'Switch to the matching robot template in Sandbox or connect the matching arm.',
          }
    );
  }

  // 6. Capabilities
  const missingCaps: string[] = [];
  if (reachable && probe && probe.capabilities && Object.keys(probe.capabilities).length > 0) {
    for (const cap of requirements.requiredCapabilities) {
      if (probe.capabilities[cap] === false || probe.capabilities[cap] === undefined) {
        missingCaps.push(cap);
      }
    }
  }
  const posesCapMissing = missingCaps.includes('poses');
  if (reachable && probe) {
    items.push(
      missingCaps.length === 0
        ? {
            id: 'capabilities',
            status: 'pass',
            titleZh: 'armd 接口能力齐备',
            titleEn: 'armd Capabilities Ready',
            detailZh: `支持所需能力：${requirements.requiredCapabilities.join(', ')}。`,
            detailEn: `Supports required capabilities: ${requirements.requiredCapabilities.join(', ')}.`,
          }
        : {
            id: 'capabilities',
            status: 'block',
            titleZh: '设备缺少必需能力',
            titleEn: 'Missing armd Capabilities',
            detailZh: `当前 armd 缺少以下能力：${missingCaps.join(', ')}。`,
            detailEn: `Connected armd lacks capabilities: ${missingCaps.join(', ')}.`,
            fixZh: '请升级设备端 rebot-armd 或检查相机检测服务是否启动。',
            fixEn: 'Update rebot-armd on the device or check that vision/grasp setup is enabled.',
          }
    );
  }

  // 7. Fault / E-stop state
  const safetyState = String(probe?.observation?.safety_state ?? '');
  const hasFault =
    reachable &&
    Boolean(probe?.observation?.fault || /fault|estop|error|trip/i.test(safetyState));
  if (reachable && probe) {
    items.push(
      !hasFault
        ? {
            id: 'arm_fault',
            status: 'pass',
            titleZh: '设备安全状态正常',
            titleEn: 'Arm Safety State Clear',
            detailZh: safetyState ? `当前状态：${safetyState}` : '未检测到未清除故障或急停锁定。',
            detailEn: safetyState ? `Current state: ${safetyState}` : 'No active fault or E-stop latch.',
          }
        : {
            id: 'arm_fault',
            status: 'block',
            titleZh: '机械臂处于故障/急停状态',
            titleEn: 'Arm Fault / E-stop Active',
            detailZh: `当前安全状态为 ${safetyState || 'FAULT'}，向导不会自动清除故障。`,
            detailEn: `Arm reports ${safetyState || 'FAULT'}; this wizard never auto-clears faults.`,
            fixZh: '请先检查机械臂与桌面安全，并在 armd 驾驶舱手动清除故障后重新探测。',
            fixEn: 'Inspect the physical workspace and clear the fault manually in the armd cockpit.',
          }
    );
  }

  // 7.5. Active tool identity & commissioning acceptance gate
  let toolIdentityBlocked = false;
  if (reachable && probe?.activeTool) {
    if (probe.activeTool.id !== requirements.toolId) {
      toolIdentityBlocked = true;
      items.push({
        id: 'tool_match',
        status: 'block',
        titleZh: '真机末端工具与沙盒配置不匹配',
        titleEn: 'Active Tool Mismatch',
        detailZh: `沙盒配置工具为 '${requirements.toolId}'，但 armd 报告当前工具为 '${probe.activeTool.id}'。`,
        detailEn: `Sandbox expects tool '${requirements.toolId}', but armd reports '${probe.activeTool.id}'.`,
        fixZh: '请在设备端切换到匹配的 tool pack 后重新连接探测。',
        fixEn: 'Activate the matching tool pack on armd and re-probe.',
      });
    } else if (probe.activeTool.commissioning_required) {
      toolIdentityBlocked = true;
      items.push({
        id: 'tool_commissioning',
        status: 'block',
        titleZh: '末端工具尚未完成调试期验收',
        titleEn: 'Tool Commissioning Acceptance Required',
        detailZh: `工具 '${probe.activeTool.id}' (${probe.activeTool.config_digest.slice(0, 14)}...) 处于待调试验收状态 (commissioning_required=true)，禁止直接运行普通轨迹或示教预览。`,
        detailEn: `Tool '${probe.activeTool.id}' (${probe.activeTool.config_digest.slice(0, 14)}...) reports commissioning_required=true; complete low-speed commissioning checks and confirm via POST /api/v1/tool/commissioning/confirm before normal motion.`,
        fixZh: '请先检查 GET /api/v1/tool/commissioning 与低速点动，再调用 POST /api/v1/tool/commissioning/confirm（需 operator 权限与 confirm=true）确认后重新探测。',
        fixEn: 'Inspect GET /api/v1/tool/commissioning, verify low-speed jog checks, then call POST /api/v1/tool/commissioning/confirm (confirm=true, tool_id, tool_config_digest) with operator auth and re-probe.',
      });
    } else {
      let expectedDigest: string | null = null;
      let computedManifestDigest: string | null = null;
      let digestComputeError: string | null = null;
      const explicitDigest =
        typeof params.expectedToolDigest === 'string' && params.expectedToolDigest.trim().length > 0
          ? params.expectedToolDigest.trim()
          : null;
      const digestRobot = probe.robot ?? requirements.robot;

      if (params.expectedToolManifest || requirements.toolId === 'default') {
        const rawManifest = params.expectedToolManifest;
        const effectiveManifest: Record<string, any> =
          rawManifest && Object.keys(rawManifest).length > 0
            ? { ...rawManifest, ...(rawManifest.id ? {} : { id: requirements.toolId }) }
            : { id: 'default', kind: 'gripper' };
        try {
          computedManifestDigest = computeToolConfigDigestSync(effectiveManifest, digestRobot, null, {
            toolXml: params.expectedToolXml ?? null,
          });
        } catch (err: any) {
          digestComputeError = String(err?.message ?? err);
        }
        if (
          !digestComputeError &&
          rawManifest &&
          (rawManifest as any).config_digest !== undefined &&
          (rawManifest as any).config_digest !== null
        ) {
          const advertisedRaw = (rawManifest as any).config_digest;
          const advertised = typeof advertisedRaw === 'string' ? advertisedRaw.trim() : '';
          if (
            !TOOL_CONFIG_DIGEST_RE.test(advertised) ||
            (computedManifestDigest && advertised !== computedManifestDigest)
          ) {
            digestComputeError = `Local manifest config_digest '${String(advertisedRaw)}' does not match recomputed canonical digest '${computedManifestDigest}' for '${requirements.toolId}'.`;
          }
        }
      }

      if (!digestComputeError && explicitDigest) {
        if (!TOOL_CONFIG_DIGEST_RE.test(explicitDigest)) {
          digestComputeError = `Invalid expectedToolDigest '${explicitDigest}'.`;
        } else if (computedManifestDigest && explicitDigest !== computedManifestDigest) {
          digestComputeError = `Explicit expectedToolDigest '${explicitDigest}' conflicts with recomputed manifest digest '${computedManifestDigest}' for '${requirements.toolId}'.`;
        } else {
          expectedDigest = explicitDigest;
        }
      } else if (!digestComputeError) {
        expectedDigest = computedManifestDigest;
      }

      if (digestComputeError) {
        toolIdentityBlocked = true;
        items.push({
          id: 'tool_match',
          status: 'block',
          titleZh: '末端工具配置摘要校验失败',
          titleEn: 'Active Tool Digest Verification Failed',
          detailZh: `无法计算工具 '${requirements.toolId}' 的预期配置摘要：${digestComputeError}`,
          detailEn: `Unable to compute expected config_digest for '${requirements.toolId}': ${digestComputeError}`,
          fixZh: '请检查本地工具清单（tool_manifest / tool_xml）配置后重新探测。',
          fixEn: 'Check local tool_manifest / tool_xml configuration and re-probe.',
        });
      } else if (
        expectedDigest &&
        probe.activeTool.config_digest.toLowerCase() !== expectedDigest.toLowerCase()
      ) {
        toolIdentityBlocked = true;
        items.push({
          id: 'tool_match',
          status: 'block',
          titleZh: '末端工具配置摘要不匹配',
          titleEn: 'Active Tool Digest Mismatch',
          detailZh: `沙盒工具 '${requirements.toolId}' 的预期摘要为 ${expectedDigest.slice(0, 14)}...，但 armd 报告 ${probe.activeTool.config_digest.slice(0, 14)}...。`,
          detailEn: `Expected config_digest ${expectedDigest.slice(0, 14)}... for '${requirements.toolId}', but armd reports ${probe.activeTool.config_digest.slice(0, 14)}....`,
          fixZh: '请在设备端激活配置完全一致的 tool pack 并确认调试摘要后重新探测。',
          fixEn: 'Activate the matching tool pack configuration on armd and re-probe.',
        });
      } else if (expectedDigest) {
        items.push({
          id: 'tool_match',
          status: 'pass',
          titleZh: '末端工具身份与摘要已验证',
          titleEn: 'Active Tool Verified',
          detailZh: `工具 '${probe.activeTool.id}' (${probe.activeTool.config_digest.slice(0, 14)}...) 与本地摘要一致且已完成调试验收。`,
          detailEn: `Tool '${probe.activeTool.id}' (${probe.activeTool.config_digest.slice(0, 14)}...) matches bundle digest and is commissioned.`,
        });
      } else {
        items.push({
          id: 'tool_match',
          status: 'warn',
          titleZh: '末端工具 ID 已匹配（本地摘要未比对）',
          titleEn: 'Active Tool ID Matched (Bundle Digest Unverified)',
          detailZh: `设备报告工具 '${probe.activeTool.id}' (${probe.activeTool.config_digest.slice(0, 14)}...) 且 commissioning_required=false，但当前向导缺少本地 tool_manifest，尚未完成完整 digest 比对。`,
          detailEn: `armd reports '${probe.activeTool.id}' (${probe.activeTool.config_digest.slice(0, 14)}...) with commissioning_required=false, but no local bundle manifest/digest was available to verify configuration parity.`,
        });
      }
    }
  } else if (reachable && probe) {
    items.push({
      id: 'tool_match',
      status: 'warn',
      titleZh: '末端工具身份未解析',
      titleEn: 'Active Tool Identity Unresolved',
      detailZh: 'armd /api/v1/observation/schema 未返回有效 active_tool 身份，当前无法确认工具 ID、config_digest 与调试验收状态（实际派发仍会拦截）。',
      detailEn: 'armd /api/v1/observation/schema did not return a valid active_tool identity; tool ID, config_digest, and commissioning state remain unresolved (live dispatch will still enforce verification).',
    });
  }

  // 8. Required poses
  const existingPoseNames = new Set((probe?.poses ?? []).map((p) => p.name));
  const missingPoses = requirements.requiredPoses
    .map((p) => p.name)
    .filter((name) => !existingPoseNames.has(name));
  if (reachable && probe) {
    items.push(
      missingPoses.length === 0
        ? {
            id: 'poses_ready',
            status: 'pass',
            titleZh: '必需点位已全部保存',
            titleEn: 'All Required Poses Saved',
            detailZh: `已就绪点位：${requirements.requiredPoses.map((p) => p.name).join(', ') || '无'}。`,
            detailEn: `Saved poses: ${requirements.requiredPoses.map((p) => p.name).join(', ') || 'none'}.`,
          }
        : {
            id: 'poses_ready',
            status: 'block',
            titleZh: '仍有未保存的固定点位',
            titleEn: 'Required Poses Missing',
            detailZh: `缺少点位：${missingPoses.join(', ')}。请在“第 3 步：点位与视觉自检”中示教保存。`,
            detailEn: `Missing poses: ${missingPoses.join(', ')}. Teach and save them in Step 3.`,
          }
    );
  }

  // 9. Live camera vision test (mandatory block when custom asset uses vision, or when tested and failed)
  let visionBlocked = false;
  if (requirements.usesVision && reachable) {
    const labelStr = requirements.targetLabel ?? '';
    if (!visionTestResult) {
      const requireStrictVisionTest = Boolean(requirements.customAssetId);
      visionBlocked = requireStrictVisionTest;
      items.push({
        id: 'vision_test',
        status: requireStrictVisionTest ? 'block' : 'warn',
        titleZh: '待完成真机视觉实拍自检',
        titleEn: 'Live Vision Self-Check Pending',
        detailZh: `目标标签 "${labelStr}" 尚未在真机相机上实拍验证（自定义素材必须先通过实拍识别）。`,
        detailEn: `Target label "${labelStr}" has not been verified on the live camera yet (mandatory for custom assets).`,
        fixZh: '请在“第 3 步”移动至 scan 点并点击“测试识别”。',
        fixEn: 'Move to scan in Step 3 and click Test Detection.',
      });
    } else if (visionTestResult.ok && visionTestResult.detections.length > 0) {
      const top = visionTestResult.detections[0];
      items.push({
        id: 'vision_test',
        status: 'pass',
        titleZh: '真机视觉识别通过',
        titleEn: 'Live Vision Check Passed',
        detailZh: `已检测到 ${visionTestResult.detections.length} 个 "${top.label}"（最高置信度 ${(top.score * 100).toFixed(0)}%）。`,
        detailEn: `Detected ${visionTestResult.detections.length} "${top.label}" hit(s) (top ${(top.score * 100).toFixed(0)}%).`,
      });
    } else {
      visionBlocked = true;
      const seen = visionTestResult.allLabels.length > 0 ? visionTestResult.allLabels.join(', ') : 'none';
      items.push({
        id: 'vision_test',
        status: 'block',
        titleZh: '真机视觉未识别到目标',
        titleEn: 'Target Not Detected by Live Camera',
        detailZh: visionTestResult.error
          ? `检测调用失败：${visionTestResult.error}`
          : `未识别到 "${labelStr}"（画面当前看到：${seen}）。`,
        detailEn: visionTestResult.error
          ? `Detection failed: ${visionTestResult.error}`
          : `No "${labelStr}" detected (camera saw: ${seen}).`,
        fixZh: '调整目标位置/光照，或将目标标签改为画面实际识别出的类别后再测。',
        fixEn: 'Adjust lighting/placement or update the target label to match visible classes.',
      });
    }
  }

  // 10. Effective guard / keepout profile sync on current endpoint & workspace revision
  if (reachable) {
    items.push(
      profileSynced
        ? {
            id: 'profile_sync',
            status: 'pass',
            titleZh: '安全区域与限速配置已同步到机械臂',
            titleEn: 'Guard & Keep-Out Profile Synced',
            detailZh: `已向 ${probe?.apiBaseUrl || 'armd'} 下发 ${requirements.keepoutBoxes.length} 个电子围栏与碰撞保护配置。`,
            detailEn: `Synced ${requirements.keepoutBoxes.length} keep-out box(es) and collision guard settings to device.`,
          }
        : {
            id: 'profile_sync',
            status: 'block',
            titleZh: '待同步安全区域（Keep-out）到真机',
            titleEn: 'Keep-Out Profile Sync Required',
            detailZh: '在向导第 2 步完成当前地址的电子围栏与碰撞保护同步前，禁止启动真机运动。',
            detailEn: 'Sync keep-out boxes and collision guard in Step 2 for the current endpoint before enabling motion.',
            fixZh: '前往“第 2 步：安全参数同步”点击“同步电子围栏与限速配置”。',
            fixEn: 'Go to Step 2 and click Sync Profile & Keep-out.',
          }
    );
  }

  // 11. Safety acknowledgment + physical estop notice
  const noPhysEstop = reachable && probe?.safety?.physical_estop === false;
  items.push(
    safetyAck
      ? {
          id: 'safety_ack',
          status: noPhysEstop ? 'warn' : 'pass',
          titleZh: noPhysEstop ? '已确认安全（无物理急停）' : '已确认现场安全',
          titleEn: noPhysEstop ? 'Safety Confirmed (No Physical E-stop)' : 'Safety Confirmed',
          detailZh: noPhysEstop
            ? '当前机型无物理急停按钮，仅依赖软件停止，请保持断电开关触手可及。'
            : `首跑限速已锁定 speed_scale <= ${requirements.firstRunSpeedScale.toFixed(2)}。`,
          detailEn: noPhysEstop
            ? 'Hardware reports no physical E-stop; keep main power cut-off within reach.'
            : `First-run speed clamped to speed_scale <= ${requirements.firstRunSpeedScale.toFixed(2)}.`,
        }
      : {
          id: 'safety_ack',
          status: 'block',
          titleZh: '待勾选现场安全确认',
          titleEn: 'Safety Confirmation Required',
          detailZh: noPhysEstop
            ? '该机型无物理急停：启动前必须在第 4 步勾选“人员在断电开关旁且工作区已清空”。'
            : '启动真机前必须在第 4 步勾选现场安全确认。',
          detailEn: noPhysEstop
            ? 'No physical E-stop detected: confirm workspace clear and power cut-off within reach in Step 4.'
            : 'Confirm workspace safety in Step 4 before starting real-arm motion.',
        }
  );

  const blockers = items.filter((item) => item.status === 'block');
  const canSyncProfile =
    sandboxPassed && reachable && !hasIoGap && !requirements.usesPolicy && !robotMismatch && !hasFault;
  const canTeachPoses = canSyncProfile && !posesCapMissing && !toolIdentityBlocked;
  const canRunFirstCycle =
    canTeachPoses &&
    profileSynced &&
    missingPoses.length === 0 &&
    missingCaps.length === 0 &&
    safetyAck &&
    !visionBlocked;

  return {
    items,
    blockers,
    canSyncProfile,
    canTeachPoses,
    canRunFirstCycle,
  };
}

/** Generate ready-to-copy CLI commands for offline/manual deployment via rebot-companion. */
export function buildCliDeployCommands(
  sceneId: string,
  host = '192.168.42.1'
): {
  applyProfile: string;
  runPc: string;
  installDevice: string;
  startService: string;
} {
  const safeScene = SAFE_ID_RE.test(sceneId) ? sceneId : 'workshop_cell';
  const trimmedHost = host.trim();
  const cleanHost = SAFE_HOST_RE.test(trimmedHost) ? trimmedHost : '192.168.42.1';
  const quotedHost = cleanHost.startsWith('[') ? `'${cleanHost}'` : cleanHost;
  return {
    applyProfile: `REBOT_HOST=${quotedHost} rebot-scene apply-profile deploy_profile.json --yes`,
    runPc: `REBOT_HOST=${quotedHost} python3 main.py`,
    installDevice: `mkdir -p /userdata/rebot-apps/${safeScene} && cp main.py /userdata/rebot-apps/${safeScene}/main.py`,
    startService: `/etc/init.d/K92rebot-teleop app-start ${safeScene}`,
  };
}
