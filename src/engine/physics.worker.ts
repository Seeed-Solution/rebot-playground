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
  SandboxBlock as BaseSandboxBlock,
  SandboxSceneSpec,
  SandboxTemplateId,
  SimSnapshot,
  VisionPipelineSpec,
} from '../adapters/types.ts';
import { ArmdCoreWasm } from './armdCore.ts';
import {
  MAX_CHECK_POINT_NORM_M,
  MAX_EXTRA_CHECK_POINTS,
  checkVec3,
  dedupePointsF32Tol,
  resolveEffectiveToolTcpOffset,
  validateArmdOverlay,
  validateManifestCollectionTypes,
  validateReservedDefaultTool,
  validateToolAttachBody,
  validateToolKind,
  validateToolRobots,
} from '../adapters/toolDigest.ts';
import { MAX_KEEPOUT_BOXES, mergeEffectiveKeepoutBoxes } from './realArmDeploy.ts';
import {
  ALL_LEVELS,
  DIVIDER_WALL_TOP_M,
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
  MAX_PACK_MESH_COUNT,
  MAX_PACK_TOTAL_VERTICES,
  MAX_TOTAL_PACK_BYTES,
  PackValidationError,
  clampFirstRunMoveSpeed,
  computeFramedPackDigest,
  computeSha256HexWithFallback,
  computeSandboxDynamicTrajectory,
  computeSandboxGhostTrajectory,
  defaultBlocksForTemplate,
  defaultSandboxSceneForTemplate,
  getTemplateObstacleLayout,
  isSandboxTemplateId,
  normalizeSandboxSceneForTemplate,
  patchSceneWorldXmlAndKeepouts,
  resolveSandboxPoseName,
  rewriteMjcfXmlAssetPaths,
  validateFullSha256Hex,
  validateMjcfXml,
  validatePackId,
  validateSafePackRelativePath,
  validateSandboxPack,
  type MjcfAssetReference,
  type SandboxBlock,
  type SandboxBlockKind,
  type SandboxPackFileInput,
  type ValidatedMjcfXmlInfo,
  type ValidatedSandboxPackResult,
} from './sandboxSpec.ts';

declare const process: any;

const ASSET_QUERY = '?v=2';

// Dynamics constants
const MODEL_OFFSETS_RAD = [0, 0, 0, 0, 0, -Math.PI / 2];
const COFFEE_HORIZ_READY_Q = [-1.1912, -1.2874, -0.4529, 0.554, -1.4081, 0.1848, 0.0];
const COFFEE_BTN_HOVER_Q = [0.5973, -1.3746, -1.2417, 1.1471, 0.0, 1.571, 0.0];
const JAW_M_PER_RAD = 0.0425 / 5.7;
const DUAL_ARM_JAW_SCALE = -0.007456140350877194;
const DUAL_ARM_READY_Q = [
  -0.464288, -1.871162, -2.327114, 2.023231, -0.001060, -0.465751, -2.600000,
  0.463670, -1.873667, -2.330689, 2.025887, 0.000214, 0.462490, -2.600000,
];
const DUAL_HARNESS_READY_Q = [
  0.553161, -1.927699, -1.533124, 2.090620, 0.910810, 2.595040, -2.600000,
  -0.553163, -1.927699, -1.533126, 2.090621, -0.910812, -2.594856, -2.600000,
];

export interface DualCameraFramePayload {
  kind: 'dual';
  width: number;
  height: number;
  left: Uint8Array;
  right: Uint8Array;
}

export interface MotorActuatorIndex {
  a: number;
  name: string;
  trnJ: number;
  jIdx: number;
  dof: number;
  gear: number;
  isPos: boolean;
  limLo: number;
  limHi: number;
}

export interface MotorIndexer {
  robot: string;
  isDualArm?: boolean;
  armDof: number;
  dof: number;
  joints: string[];
  jids: number[];
  qposAdr: number[];
  dofAdr: number[];
  offsets: number[];
  toolScale: number;
  rightQpos: number;
  rightJid: number;
  rightDof?: number;
  acts: MotorActuatorIndex[];
}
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

export const MAX_POLICY_INPUT_WIDTH = 1024;
export const MAX_EMBEDDING_STALENESS_MS = 500;
export const MAX_EMBEDDING_WINDOW_SPAN_MS = 2000;
export const MAX_FUTURE_FRAME_LEAD_MS = 25;
export const DEFAULT_POLICY_STATE_DIM = 7;

export class PolicyContractError extends Error {
  public readonly code: string;

  constructor(code: string, message: string) {
    super(`${code}: ${message}`);
    this.name = 'PolicyContractError';
    this.code = code;
  }
}

export interface VectorNormSpec {
  mean: number[];
  std: number[];
}

export type PreprocessResizeMode = 'bilinear' | 'nearest';
export type PreprocessLayout = 'NCHW' | 'NHWC' | 'NTCHW' | 'NCTHW' | 'NTHWC';

export interface VideoEmbeddingPreprocessConfig {
  width: number;
  height: number;
  mean: [number, number, number];
  std: [number, number, number];
  scale: number;
  layout: PreprocessLayout;
  colorOrder: 'RGB' | 'BGR';
  resizeMode: PreprocessResizeMode;
  temporalFrames: number;
}

export interface ValidatedVideoEmbeddingManifest {
  format: 'rebot-onnx-policy/v1';
  name: string;
  stateDim: number;
  embeddingDim: number;
  historyLen: number;
  totalInputWidth: number;
  maxStalenessMs: number;
  fpsStalenessBudgetMs: number | null;
  effectiveStalenessMs: number;
  maxWindowSpanMs: number;
  maxFutureLeadMs: number;
  encoderArtifactSha256: string;
  preprocessConfigSha256: string;
  stateNorm: VectorNormSpec | null;
  actionNorm: VectorNormSpec | null;
  embeddingNorm: VectorNormSpec | null;
  encoderOnnxRel: string | null;
  encoderInputName: string | null;
  encoderOutputName: string | null;
  preprocessConfigRel: string | null;
  preprocessConfig: VideoEmbeddingPreprocessConfig | null;
  policyInputName: string | null;
  policyStateInputName: string | null;
  policyEmbeddingInputName: string | null;
  policyOutputName: string | null;
  actionDim: number;
  actionSpace: 'joint_positions';
  raw: Record<string, any>;
}

export interface EmbeddingFrameInput {
  frameId: number;
  capturedAtMs: number;
  embedding: Float32Array | readonly number[];
  nowMs?: number;
}

export interface EmbeddingFrameEntry {
  frameId: number;
  capturedAtMs: number;
  embedding: Float32Array;
}

export interface EmbeddingBufferSnapshot {
  size: number;
  capacity: number;
  lastFrameId: number | null;
  lastCapturedAtMs: number | null;
  entries: Array<{
    frameId: number;
    capturedAtMs: number;
    embedding: number[];
  }>;
}

const HEX_SHA256_RE = /^[0-9a-fA-F]{64}$/;

const BUILTIN_SO101_REL_PATHS = new Set<string>([
  'so101/waveshare_mounting_plate_so101_v2.stl',
  'so101/sts3215_03a_v1.stl',
  'so101/motor_holder_so101_base_v1.stl',
  'so101/wrist_roll_follower_so101_v1.stl',
  'so101/moving_jaw_so101_v1.stl',
  'so101/base_motor_holder_so101_v1.stl',
  'so101/upper_arm_so101_v1.stl',
  'so101/wrist_roll_pitch_so101_v2.stl',
  'so101/under_arm_so101_v1.stl',
  'so101/rotation_pitch_so101_v1.stl',
  'so101/motor_holder_so101_wrist_v1.stl',
  'so101/sts3215_03a_no_horn_v1.stl',
  'so101/base_so101_v2.stl',
]);

export interface SandboxPackAssetInput {
  path: string;
  kind?: 'scene' | 'tool';
  sha256?: string;
  bytes?: Uint8Array;
  base64?: string;
  text?: string;
  url?: string;
}

export interface MountedPackRecord {
  kind: 'scene' | 'tool';
  id: string;
  digest: string;
  contentSha256: string;
  mountDir: string;
  files: string[];
  fileDigests: Record<string, string>;
  totalBytes: number;
  meshCount: number;
  vertexCount: number;
}

const MAX_MOUNTED_PACKS = 8;

interface PreparedSandboxPack {
  kind: 'scene' | 'tool';
  id: string;
  fullSha256: string;
  contentSha256: string;
  mountKey: string;
  mountDir: string;
  bytesByPath: Map<string, Uint8Array>;
  validated: ValidatedSandboxPackResult;
  reusedExisting: MountedPackRecord | null;
  diskAlreadyVerified: boolean;
}

interface XmlAssetIndex {
  byTagAndName: Set<string>;
  resolvedPaths: Set<string>;
}

function isPlainRecord(value: unknown): value is Record<string, any> {
  if (typeof value !== 'object' || value === null || Array.isArray(value)) return false;
  const proto = Object.getPrototypeOf(value);
  return proto === Object.prototype || proto === null;
}

function isRmlpArtifactPath(value: unknown): boolean {
  if (typeof value !== 'string') return false;
  const clean = value.trim().split(/[?#]/)[0].toLowerCase();
  return clean.endsWith('.rmlp') || clean === 'rmlp';
}

export function assertWasmOnnxPolicySupported(bundleOrManifest: unknown): void {
  if (!bundleOrManifest) return;
  if (typeof bundleOrManifest === 'string') {
    if (isRmlpArtifactPath(bundleOrManifest)) {
      throw new PolicyContractError(
        'WASM_RMLP_UNSUPPORTED',
        `Browser WASM runs .onnx policies only and NEVER executes .rmlp or drives real-arm servos (${bundleOrManifest}).`
      );
    }
    return;
  }
  if (!isPlainRecord(bundleOrManifest)) return;

  const manifest = isPlainRecord(bundleOrManifest.policy_manifest)
    ? bundleOrManifest.policy_manifest
    : bundleOrManifest;

  const pathCandidates = [
    bundleOrManifest.model_onnx_rel,
    bundleOrManifest.model_file,
    bundleOrManifest.policy_path,
    bundleOrManifest.artifact,
    manifest.model_onnx_rel,
    manifest.model_file,
    manifest.policy_path,
    manifest.artifact,
    manifest.vision?.encoder_onnx_rel,
    manifest.vision?.encoder_file,
  ];
  for (const candidate of pathCandidates) {
    if (isRmlpArtifactPath(candidate)) {
      throw new PolicyContractError(
        'WASM_RMLP_UNSUPPORTED',
        `Browser WASM runs .onnx policies only and NEVER executes .rmlp or drives real-arm servos (${String(candidate)}).`
      );
    }
  }

  const formatFields = [
    manifest.format,
    manifest.model_format,
    manifest.policy_type,
    manifest.runtime,
    manifest.vision?.source,
  ];
  for (const fmt of formatFields) {
    if (typeof fmt === 'string') {
      const lc = fmt.trim().toLowerCase();
      if (lc === 'rmlp' || lc.startsWith('rebot-rmlp') || lc.endsWith('.rmlp')) {
        throw new PolicyContractError(
          'WASM_RMLP_UNSUPPORTED',
          `Browser WASM runs .onnx policies only and NEVER executes .rmlp (${fmt}) or drives real-arm servos.`
        );
      }
    }
  }
}

function readExclusiveVisionField<T>(
  visionVal: T | undefined,
  topVal: T | undefined,
  fieldName: string
): T | undefined {
  if (visionVal !== undefined && topVal !== undefined && visionVal !== topVal) {
    throw new PolicyContractError(
      'INVALID_MANIFEST',
      `Conflicting '${fieldName}' values between vision.${fieldName} and manifest.${fieldName}.`
    );
  }
  return visionVal !== undefined ? visionVal : topVal;
}

function validateNormSpec(
  raw: unknown,
  expectedDim: number,
  fieldName: string
): VectorNormSpec {
  if (!isPlainRecord(raw)) {
    throw new PolicyContractError('INVALID_MANIFEST', `${fieldName} must be an object with mean and std arrays.`);
  }
  if (!Array.isArray(raw.mean) || raw.mean.length !== expectedDim) {
    throw new PolicyContractError(
      'INVALID_MANIFEST',
      `${fieldName}.mean must be an array of length ${expectedDim}.`
    );
  }
  if (!Array.isArray(raw.std) || raw.std.length !== expectedDim) {
    throw new PolicyContractError(
      'INVALID_MANIFEST',
      `${fieldName}.std must be an array of length ${expectedDim}.`
    );
  }
  const mean: number[] = [];
  const std: number[] = [];
  for (let i = 0; i < expectedDim; i++) {
    const m = Number(raw.mean[i]);
    const s = Number(raw.std[i]);
    if (typeof raw.mean[i] !== 'number' || !Number.isFinite(m)) {
      throw new PolicyContractError('INVALID_MANIFEST', `${fieldName}.mean[${i}] must be a finite number.`);
    }
    if (typeof raw.std[i] !== 'number' || !Number.isFinite(s) || s <= 0) {
      throw new PolicyContractError('INVALID_MANIFEST', `${fieldName}.std[${i}] must be a finite number > 0.`);
    }
    mean.push(m);
    std.push(s);
  }
  return { mean, std };
}

export function parsePreprocessConfig(raw: unknown): VideoEmbeddingPreprocessConfig {
  if (!isPlainRecord(raw)) {
    throw new PolicyContractError('INVALID_PREPROCESS_CONFIG', 'preprocess.json must be a JSON object.');
  }
  let width = raw.width ?? raw.target_width ?? raw.resize_width;
  let height = raw.height ?? raw.target_height ?? raw.resize_height;
  const sizeArr = raw.size ?? raw.input_size ?? raw.resize;
  if ((width === undefined || height === undefined) && Array.isArray(sizeArr) && sizeArr.length >= 2) {
    if (sizeArr.length === 2) {
      height = height ?? sizeArr[0];
      width = width ?? sizeArr[1];
    } else if (sizeArr.length >= 3) {
      height = height ?? sizeArr[sizeArr.length - 2];
      width = width ?? sizeArr[sizeArr.length - 1];
    }
  }
  if (!Number.isInteger(width) || Number(width) < 1 || !Number.isInteger(height) || Number(height) < 1) {
    throw new PolicyContractError(
      'INVALID_PREPROCESS_CONFIG',
      `Invalid preprocess image dimensions (${String(width)}x${String(height)}).`
    );
  }

  const rawMean = raw.mean ?? [0, 0, 0];
  const rawStd = raw.std ?? [1, 1, 1];
  if (!Array.isArray(rawMean) || rawMean.length !== 3 || !Array.isArray(rawStd) || rawStd.length !== 3) {
    throw new PolicyContractError('INVALID_PREPROCESS_CONFIG', 'preprocess mean and std must have length 3.');
  }
  const mean: [number, number, number] = [Number(rawMean[0]), Number(rawMean[1]), Number(rawMean[2])];
  const std: [number, number, number] = [Number(rawStd[0]), Number(rawStd[1]), Number(rawStd[2])];
  for (let i = 0; i < 3; i++) {
    if (!Number.isFinite(mean[i]) || !Number.isFinite(std[i]) || std[i] <= 0) {
      throw new PolicyContractError(
        'INVALID_PREPROCESS_CONFIG',
        `preprocess mean/std[${i}] invalid (std must be finite and > 0).`
      );
    }
  }

  const scaleRaw = raw.scale ?? raw.rescale_factor ?? 1 / 255;
  const scale = Number(scaleRaw);
  if (typeof scaleRaw !== 'number' || !Number.isFinite(scale) || scale <= 0) {
    throw new PolicyContractError('INVALID_PREPROCESS_CONFIG', `Invalid preprocess scale: ${String(scaleRaw)}.`);
  }

  if (raw.temporal_frames !== undefined && raw.clip_len !== undefined && raw.temporal_frames !== raw.clip_len) {
    throw new PolicyContractError(
      'INVALID_PREPROCESS_CONFIG',
      `Conflicting temporal_frames (${String(raw.temporal_frames)}) and clip_len (${String(raw.clip_len)}).`
    );
  }
  const temporalRaw = raw.temporal_frames ?? raw.clip_len ?? 1;
  if (typeof temporalRaw !== 'number' || !Number.isInteger(temporalRaw) || temporalRaw < 1) {
    throw new PolicyContractError(
      'INVALID_PREPROCESS_CONFIG',
      `Invalid preprocess temporal_frames/clip_len: ${String(temporalRaw)}.`
    );
  }
  const temporalFrames = temporalRaw;

  const layoutRaw = String(raw.temporal_layout ?? raw.layout ?? (temporalFrames > 1 ? 'NTCHW' : 'NCHW'))
    .trim()
    .toUpperCase();
  const validLayouts = new Set(['NCHW', 'NHWC', 'NTCHW', 'NCTHW', 'NTHWC']);
  if (!validLayouts.has(layoutRaw)) {
    throw new PolicyContractError('INVALID_PREPROCESS_CONFIG', `Unsupported preprocess layout: ${layoutRaw}.`);
  }

  const colorRaw = String(raw.color_order ?? raw.channel_order ?? 'RGB').trim().toUpperCase();
  if (colorRaw !== 'RGB' && colorRaw !== 'BGR') {
    throw new PolicyContractError('INVALID_PREPROCESS_CONFIG', `Unsupported preprocess color_order: ${colorRaw}.`);
  }

  const resizeCandidates = [raw.resize_mode, raw.resize_method, raw.interpolation]
    .filter((v) => v !== undefined && v !== null)
    .map((v) => String(v).trim().toLowerCase());
  if (resizeCandidates.some((v) => v !== resizeCandidates[0])) {
    throw new PolicyContractError(
      'INVALID_PREPROCESS_CONFIG',
      `Conflicting resize_mode/resize_method/interpolation values: ${resizeCandidates.join(', ')}.`
    );
  }
  const resizeRaw = resizeCandidates[0] ?? 'bilinear';
  if (resizeRaw !== 'bilinear' && resizeRaw !== 'nearest') {
    throw new PolicyContractError('INVALID_PREPROCESS_CONFIG', `Unsupported preprocess resize_mode: ${resizeRaw}.`);
  }

  return {
    width: Number(width),
    height: Number(height),
    mean,
    std,
    scale,
    layout: layoutRaw as PreprocessLayout,
    colorOrder: colorRaw,
    resizeMode: resizeRaw,
    temporalFrames,
  };
}

export function preprocessFrameForEncoder(
  frame: Uint8Array | Uint8ClampedArray,
  srcWidth: number,
  srcHeight: number,
  config: VideoEmbeddingPreprocessConfig
): Float32Array {
  if (!Number.isInteger(srcWidth) || srcWidth < 1 || !Number.isInteger(srcHeight) || srcHeight < 1) {
    throw new PolicyContractError('INVALID_CAMERA_FRAME', `Invalid source dimensions ${srcWidth}x${srcHeight}.`);
  }
  const pixelCount = srcWidth * srcHeight;
  let channels = 0;
  if (frame.length === pixelCount * 4) channels = 4;
  else if (frame.length === pixelCount * 3) channels = 3;
  else {
    throw new PolicyContractError(
      'INVALID_CAMERA_FRAME',
      `Expected RGB (${pixelCount * 3}) or RGBA (${pixelCount * 4}) frame bytes, got ${frame.length}.`
    );
  }

  const dstW = config.width;
  const dstH = config.height;
  const out = new Float32Array(3 * dstW * dstH);
  const channelIndices: [number, number, number] = config.colorOrder === 'BGR' ? [2, 1, 0] : [0, 1, 2];
  const isChannelLast = config.layout === 'NHWC' || config.layout === 'NTHWC';

  if (config.resizeMode === 'nearest') {
    for (let y = 0; y < dstH; y++) {
      const sy = dstH === srcHeight ? y : Math.min(srcHeight - 1, Math.floor(((y + 0.5) * srcHeight) / dstH));
      for (let x = 0; x < dstW; x++) {
        const sx = dstW === srcWidth ? x : Math.min(srcWidth - 1, Math.floor(((x + 0.5) * srcWidth) / dstW));
        const srcIdx = (sy * srcWidth + sx) * channels;
        for (let c = 0; c < 3; c++) {
          const pix = frame[srcIdx + channelIndices[c]];
          const norm = (pix * config.scale - config.mean[c]) / config.std[c];
          if (!isChannelLast) {
            out[c * dstH * dstW + y * dstW + x] = norm;
          } else {
            out[(y * dstW + x) * 3 + c] = norm;
          }
        }
      }
    }
    return out;
  }

  for (let y = 0; y < dstH; y++) {
    const sy = dstH === srcHeight ? y : ((y + 0.5) * srcHeight) / dstH - 0.5;
    const y0 = Math.max(0, Math.min(srcHeight - 1, Math.floor(sy)));
    const y1 = Math.max(0, Math.min(srcHeight - 1, y0 + 1));
    const fy = Math.max(0, Math.min(1, sy - y0));

    for (let x = 0; x < dstW; x++) {
      const sx = dstW === srcWidth ? x : ((x + 0.5) * srcWidth) / dstW - 0.5;
      const x0 = Math.max(0, Math.min(srcWidth - 1, Math.floor(sx)));
      const x1 = Math.max(0, Math.min(srcWidth - 1, x0 + 1));
      const fx = Math.max(0, Math.min(1, sx - x0));

      const i00 = (y0 * srcWidth + x0) * channels;
      const i10 = (y0 * srcWidth + x1) * channels;
      const i01 = (y1 * srcWidth + x0) * channels;
      const i11 = (y1 * srcWidth + x1) * channels;

      for (let c = 0; c < 3; c++) {
        const srcC = channelIndices[c];
        const v00 = frame[i00 + srcC];
        const v10 = frame[i10 + srcC];
        const v01 = frame[i01 + srcC];
        const v11 = frame[i11 + srcC];
        const top = v00 + (v10 - v00) * fx;
        const bot = v01 + (v11 - v01) * fx;
        const pix = top + (bot - top) * fy;
        const norm = (pix * config.scale - config.mean[c]) / config.std[c];
        if (!isChannelLast) {
          out[c * dstH * dstW + y * dstW + x] = norm;
        } else {
          out[(y * dstW + x) * 3 + c] = norm;
        }
      }
    }
  }
  return out;
}

export function assembleTemporalClipTensor(
  frames: ReadonlyArray<Float32Array>,
  config: VideoEmbeddingPreprocessConfig
): { data: Float32Array; shape: [number, number, number, number, number] } {
  const tClip = config.temporalFrames;
  const h = config.height;
  const w = config.width;
  const frameSize = 3 * h * w;
  if (frames.length !== tClip) {
    throw new PolicyContractError(
      'INCOMPLETE_TEMPORAL_CLIP',
      `Expected ${tClip} temporal frames, got ${frames.length}.`
    );
  }
  const data = new Float32Array(tClip * frameSize);
  if (config.layout === 'NCTHW') {
    const planeSize = h * w;
    for (let t = 0; t < tClip; t++) {
      const f = frames[t];
      if (f.length !== frameSize) {
        throw new PolicyContractError('INVALID_CAMERA_FRAME', `Frame ${t} size ${f.length} !== ${frameSize}.`);
      }
      for (let c = 0; c < 3; c++) {
        const srcOffset = c * planeSize;
        const dstOffset = (c * tClip + t) * planeSize;
        data.set(f.subarray(srcOffset, srcOffset + planeSize), dstOffset);
      }
    }
    return { data, shape: [1, 3, tClip, h, w] };
  }

  for (let t = 0; t < tClip; t++) {
    const f = frames[t];
    if (f.length !== frameSize) {
      throw new PolicyContractError('INVALID_CAMERA_FRAME', `Frame ${t} size ${f.length} !== ${frameSize}.`);
    }
    data.set(f, t * frameSize);
  }
  if (config.layout === 'NHWC' || config.layout === 'NTHWC') {
    return { data, shape: [1, tClip, h, w, 3] };
  }
  return { data, shape: [1, tClip, 3, h, w] };
}

export function validateVideoEmbeddingManifest(manifest: unknown): ValidatedVideoEmbeddingManifest {
  if (!isPlainRecord(manifest)) {
    throw new PolicyContractError('INVALID_MANIFEST', 'Policy manifest must be a JSON object.');
  }
  assertWasmOnnxPolicySupported(manifest);

  if (manifest.format !== 'rebot-onnx-policy/v1') {
    throw new PolicyContractError(
      'INVALID_MANIFEST',
      `Expected policy manifest format 'rebot-onnx-policy/v1', got '${String(manifest.format)}'.`
    );
  }
  if (manifest.action_space !== 'joint_positions') {
    throw new PolicyContractError(
      'UNSUPPORTED_ACTION_SPACE',
      `video_embedding policy requires action_space === 'joint_positions', got '${String(manifest.action_space)}'.`
    );
  }
  if (!isPlainRecord(manifest.vision)) {
    throw new PolicyContractError('INVALID_MANIFEST', 'video_embedding manifest requires a vision object.');
  }
  const vision = manifest.vision;
  if (vision.source !== 'video_embedding') {
    throw new PolicyContractError(
      'INVALID_MANIFEST',
      `Expected vision.source === 'video_embedding', got '${String(vision.source)}'.`
    );
  }
  if (vision.layout !== 'embedding_v1') {
    throw new PolicyContractError(
      'INVALID_MANIFEST',
      `Expected vision.layout === 'embedding_v1', got '${String(vision.layout)}'.`
    );
  }

  const rawEmbeddingDim = readExclusiveVisionField(vision.embedding_dim, manifest.embedding_dim, 'embedding_dim');
  if (typeof rawEmbeddingDim !== 'number' || !Number.isInteger(rawEmbeddingDim) || rawEmbeddingDim < 1) {
    throw new PolicyContractError(
      'INVALID_MANIFEST',
      `embedding_dim must be an integer >= 1 (got ${String(rawEmbeddingDim)}).`
    );
  }
  const embeddingDim = rawEmbeddingDim;

  const rawHistoryLen = readExclusiveVisionField(vision.history_len, manifest.history_len, 'history_len');
  if (typeof rawHistoryLen !== 'number' || !Number.isInteger(rawHistoryLen) || rawHistoryLen < 1) {
    throw new PolicyContractError(
      'INVALID_MANIFEST',
      `history_len must be an integer >= 1 (got ${String(rawHistoryLen)}).`
    );
  }
  const historyLen = rawHistoryLen;

  const rawMaxStaleness = readExclusiveVisionField(
    vision.max_staleness_ms,
    manifest.max_staleness_ms,
    'max_staleness_ms'
  );
  if (
    typeof rawMaxStaleness !== 'number' ||
    !Number.isInteger(rawMaxStaleness) ||
    rawMaxStaleness < 1 ||
    rawMaxStaleness > MAX_EMBEDDING_STALENESS_MS
  ) {
    throw new PolicyContractError(
      'INVALID_MANIFEST',
      `max_staleness_ms must be an integer in 1..=${MAX_EMBEDDING_STALENESS_MS} (got ${String(rawMaxStaleness)}).`
    );
  }
  const maxStalenessMs = rawMaxStaleness;

  const rawFpsStaleness = readExclusiveVisionField(
    vision.fps_staleness_budget_ms,
    manifest.fps_staleness_budget_ms,
    'fps_staleness_budget_ms'
  );
  let fpsStalenessBudgetMs: number | null = null;
  if (rawFpsStaleness !== undefined && rawFpsStaleness !== null) {
    if (typeof rawFpsStaleness !== 'number' || !Number.isInteger(rawFpsStaleness) || rawFpsStaleness < 1) {
      throw new PolicyContractError(
        'INVALID_MANIFEST',
        `fps_staleness_budget_ms must be an integer >= 1 (got ${String(rawFpsStaleness)}).`
      );
    }
    fpsStalenessBudgetMs = rawFpsStaleness;
  }
  const effectiveStalenessMs = Math.min(maxStalenessMs, fpsStalenessBudgetMs ?? maxStalenessMs);

  const rawMaxWindowSpan = readExclusiveVisionField(
    vision.max_window_span_ms,
    manifest.max_window_span_ms,
    'max_window_span_ms'
  );
  if (
    typeof rawMaxWindowSpan !== 'number' ||
    !Number.isInteger(rawMaxWindowSpan) ||
    rawMaxWindowSpan < 1 ||
    rawMaxWindowSpan > MAX_EMBEDDING_WINDOW_SPAN_MS
  ) {
    throw new PolicyContractError(
      'INVALID_MANIFEST',
      `max_window_span_ms must be an integer in 1..=${MAX_EMBEDDING_WINDOW_SPAN_MS} (got ${String(rawMaxWindowSpan)}).`
    );
  }
  const maxWindowSpanMs = rawMaxWindowSpan;
  if (historyLen > 1 && maxWindowSpanMs < maxStalenessMs) {
    throw new PolicyContractError(
      'INVALID_MANIFEST',
      `history_len (${historyLen}) > 1 requires max_window_span_ms (${maxWindowSpanMs}) >= max_staleness_ms (${maxStalenessMs}).`
    );
  }

  const encoderShaRaw = readExclusiveVisionField(
    vision.encoder_artifact_sha256,
    manifest.encoder_artifact_sha256,
    'encoder_artifact_sha256'
  );
  if (typeof encoderShaRaw !== 'string' || !HEX_SHA256_RE.test(encoderShaRaw)) {
    throw new PolicyContractError(
      'INVALID_MANIFEST',
      'encoder_artifact_sha256 must be a 64-character hex SHA-256 digest.'
    );
  }
  const encoderArtifactSha256 = encoderShaRaw.toLowerCase();

  const preprocessShaRaw = readExclusiveVisionField(
    vision.preprocess_config_sha256,
    manifest.preprocess_config_sha256,
    'preprocess_config_sha256'
  );
  if (typeof preprocessShaRaw !== 'string' || !HEX_SHA256_RE.test(preprocessShaRaw)) {
    throw new PolicyContractError(
      'INVALID_MANIFEST',
      'preprocess_config_sha256 must be a 64-character hex SHA-256 digest.'
    );
  }
  const preprocessConfigSha256 = preprocessShaRaw.toLowerCase();

  let shapeStateDim: number | undefined;
  const stateShape = manifest.inputs?.state?.shape;
  if (stateShape !== undefined) {
    if (!Array.isArray(stateShape) || stateShape.length === 0) {
      throw new PolicyContractError('INVALID_MANIFEST', 'inputs.state.shape must be a non-empty array.');
    }
    const lastDim = stateShape[stateShape.length - 1];
    if (typeof lastDim !== 'number' || !Number.isInteger(lastDim) || lastDim < 1) {
      throw new PolicyContractError('INVALID_MANIFEST', `Invalid inputs.state.shape last dim: ${String(lastDim)}.`);
    }
    shapeStateDim = lastDim;
  }

  let explicitStateDim: number | undefined;
  if (manifest.state_dim !== undefined) {
    if (typeof manifest.state_dim !== 'number' || !Number.isInteger(manifest.state_dim) || manifest.state_dim < 1) {
      throw new PolicyContractError('INVALID_MANIFEST', `state_dim must be an integer >= 1 (got ${String(manifest.state_dim)}).`);
    }
    explicitStateDim = manifest.state_dim;
  }

  if (shapeStateDim !== undefined && explicitStateDim !== undefined && shapeStateDim !== explicitStateDim) {
    throw new PolicyContractError(
      'INVALID_MANIFEST',
      `Conflicting state_dim (${explicitStateDim}) and inputs.state.shape (${shapeStateDim}).`
    );
  }
  const stateDim = explicitStateDim ?? shapeStateDim ?? DEFAULT_POLICY_STATE_DIM;

  let shapeActionDim: number | undefined;
  const actionOutSpec = manifest.outputs?.joint_positions ?? manifest.outputs?.action;
  if (isPlainRecord(actionOutSpec) && actionOutSpec.shape !== undefined) {
    if (!Array.isArray(actionOutSpec.shape) || actionOutSpec.shape.length === 0) {
      throw new PolicyContractError('INVALID_MANIFEST', 'outputs.joint_positions.shape must be a non-empty array.');
    }
    const lastDim = actionOutSpec.shape[actionOutSpec.shape.length - 1];
    if (typeof lastDim !== 'number' || !Number.isInteger(lastDim) || lastDim < 1) {
      throw new PolicyContractError('INVALID_MANIFEST', `Invalid output shape last dim: ${String(lastDim)}.`);
    }
    shapeActionDim = lastDim;
  }
  let explicitActionDim: number | undefined;
  if (manifest.action_dim !== undefined) {
    if (typeof manifest.action_dim !== 'number' || !Number.isInteger(manifest.action_dim) || manifest.action_dim < 1) {
      throw new PolicyContractError('INVALID_MANIFEST', `action_dim must be an integer >= 1 (got ${String(manifest.action_dim)}).`);
    }
    explicitActionDim = manifest.action_dim;
  }
  if (shapeActionDim !== undefined && explicitActionDim !== undefined && shapeActionDim !== explicitActionDim) {
    throw new PolicyContractError(
      'INVALID_MANIFEST',
      `Conflicting action_dim (${explicitActionDim}) and output shape (${shapeActionDim}).`
    );
  }
  const actionDim = explicitActionDim ?? shapeActionDim ?? stateDim;

  const totalInputWidth = stateDim + embeddingDim * historyLen;
  if (totalInputWidth > MAX_POLICY_INPUT_WIDTH) {
    throw new PolicyContractError(
      'WIDTH_BUDGET_EXCEEDED',
      `Policy input width ${totalInputWidth} (state_dim=${stateDim} + embedding_dim=${embeddingDim} * history_len=${historyLen}) exceeds WASM budget ${MAX_POLICY_INPUT_WIDTH}.`
    );
  }

  const rawEmbeddingNorm = vision.embedding_norm !== undefined ? vision.embedding_norm : manifest.embedding_norm;
  const embeddingNorm =
    rawEmbeddingNorm !== undefined && rawEmbeddingNorm !== null
      ? validateNormSpec(rawEmbeddingNorm, embeddingDim, 'embedding_norm')
      : null;

  const normObj = isPlainRecord(manifest.normalization) ? manifest.normalization : null;
  let stateNorm: VectorNormSpec | null = null;
  if (normObj && (normObj.state_mean !== undefined || normObj.state_std !== undefined)) {
    stateNorm = validateNormSpec(
      { mean: normObj.state_mean, std: normObj.state_std },
      stateDim,
      'normalization.state_mean/state_std'
    );
  } else if (normObj?.state !== undefined) {
    stateNorm = validateNormSpec(normObj.state, stateDim, 'normalization.state');
  } else if (manifest.inputs?.state?.mean !== undefined && manifest.inputs?.state?.std !== undefined) {
    stateNorm = validateNormSpec(
      { mean: manifest.inputs.state.mean, std: manifest.inputs.state.std },
      stateDim,
      'inputs.state'
    );
  }

  let actionNorm: VectorNormSpec | null = null;
  if (normObj && (normObj.action_mean !== undefined || normObj.action_std !== undefined)) {
    actionNorm = validateNormSpec(
      { mean: normObj.action_mean, std: normObj.action_std },
      actionDim,
      'normalization.action_mean/action_std'
    );
  } else if (normObj?.action !== undefined) {
    actionNorm = validateNormSpec(normObj.action, actionDim, 'normalization.action');
  }

  const concatInputSpec = manifest.inputs?.observation ?? manifest.inputs?.features ?? manifest.inputs?.policy_input;
  if (isPlainRecord(concatInputSpec) && Array.isArray(concatInputSpec.shape) && concatInputSpec.shape.length > 0) {
    const declaredWidth = concatInputSpec.shape[concatInputSpec.shape.length - 1];
    if (declaredWidth !== totalInputWidth) {
      throw new PolicyContractError(
        'INVALID_MANIFEST',
        `Declared policy input width ${String(declaredWidth)} does not match state_dim + D * T (${totalInputWidth}).`
      );
    }
  }

  const encoderOnnxRel =
    typeof vision.encoder_onnx_rel === 'string'
      ? vision.encoder_onnx_rel
      : typeof vision.encoder_file === 'string'
        ? vision.encoder_file
        : typeof manifest.encoder_onnx_rel === 'string'
          ? manifest.encoder_onnx_rel
          : null;

  const preprocessConfigRel =
    typeof vision.preprocess_config_rel === 'string'
      ? vision.preprocess_config_rel
      : typeof manifest.preprocess_config_rel === 'string'
        ? manifest.preprocess_config_rel
        : null;

  return {
    format: 'rebot-onnx-policy/v1',
    name: typeof manifest.name === 'string' && manifest.name.trim() ? manifest.name.trim() : 'video_embedding_policy',
    stateDim,
    embeddingDim,
    historyLen,
    totalInputWidth,
    maxStalenessMs,
    fpsStalenessBudgetMs,
    effectiveStalenessMs,
    maxWindowSpanMs,
    maxFutureLeadMs: MAX_FUTURE_FRAME_LEAD_MS,
    encoderArtifactSha256,
    preprocessConfigSha256,
    stateNorm,
    actionNorm,
    embeddingNorm,
    encoderOnnxRel,
    encoderInputName: typeof vision.encoder_input_name === 'string' ? vision.encoder_input_name : null,
    encoderOutputName: typeof vision.encoder_output_name === 'string' ? vision.encoder_output_name : null,
    preprocessConfigRel,
    preprocessConfig: null,
    policyInputName:
      typeof concatInputSpec?.name === 'string' ? concatInputSpec.name : null,
    policyStateInputName:
      typeof manifest.inputs?.state?.name === 'string' ? manifest.inputs.state.name : null,
    policyEmbeddingInputName:
      typeof manifest.inputs?.embedding?.name === 'string' ? manifest.inputs.embedding.name : null,
    policyOutputName:
      typeof manifest.outputs?.joint_positions?.name === 'string'
        ? manifest.outputs.joint_positions.name
        : typeof manifest.outputs?.action?.name === 'string'
          ? manifest.outputs.action.name
          : null,
    actionDim,
    actionSpace: 'joint_positions',
    raw: manifest,
  };
}

export class EmbeddingWindowBuffer {
  public readonly embeddingDim: number;
  public readonly historyLen: number;
  public readonly maxStalenessMs: number;
  public readonly fpsStalenessBudgetMs: number | null;
  public readonly effectiveStalenessMs: number;
  public readonly maxWindowSpanMs: number;
  public readonly maxFutureLeadMs: number;
  private entries: EmbeddingFrameEntry[] = [];
  private lastFrameId: number | null = null;
  private lastCapturedAtMs: number | null = null;

  constructor(config: {
    embeddingDim: number;
    historyLen: number;
    maxStalenessMs: number;
    fpsStalenessBudgetMs?: number | null;
    maxWindowSpanMs: number;
    maxFutureLeadMs?: number;
  }) {
    if (!Number.isInteger(config.embeddingDim) || config.embeddingDim < 1) {
      throw new PolicyContractError('INVALID_MANIFEST', `embeddingDim must be >= 1 (got ${config.embeddingDim}).`);
    }
    if (!Number.isInteger(config.historyLen) || config.historyLen < 1) {
      throw new PolicyContractError('INVALID_MANIFEST', `historyLen must be >= 1 (got ${config.historyLen}).`);
    }
    if (
      !Number.isInteger(config.maxStalenessMs) ||
      config.maxStalenessMs < 1 ||
      config.maxStalenessMs > MAX_EMBEDDING_STALENESS_MS
    ) {
      throw new PolicyContractError(
        'INVALID_MANIFEST',
        `maxStalenessMs must be in 1..=${MAX_EMBEDDING_STALENESS_MS} (got ${config.maxStalenessMs}).`
      );
    }
    if (
      !Number.isInteger(config.maxWindowSpanMs) ||
      config.maxWindowSpanMs < 1 ||
      config.maxWindowSpanMs > MAX_EMBEDDING_WINDOW_SPAN_MS
    ) {
      throw new PolicyContractError(
        'INVALID_MANIFEST',
        `maxWindowSpanMs must be in 1..=${MAX_EMBEDDING_WINDOW_SPAN_MS} (got ${config.maxWindowSpanMs}).`
      );
    }
    if (config.historyLen > 1 && config.maxWindowSpanMs < config.maxStalenessMs) {
      throw new PolicyContractError(
        'INVALID_MANIFEST',
        `historyLen (${config.historyLen}) > 1 requires maxWindowSpanMs (${config.maxWindowSpanMs}) >= maxStalenessMs (${config.maxStalenessMs}).`
      );
    }
    this.embeddingDim = config.embeddingDim;
    this.historyLen = config.historyLen;
    this.maxStalenessMs = config.maxStalenessMs;
    this.fpsStalenessBudgetMs =
      typeof config.fpsStalenessBudgetMs === 'number' && Number.isInteger(config.fpsStalenessBudgetMs)
        ? config.fpsStalenessBudgetMs
        : null;
    this.effectiveStalenessMs = Math.min(
      this.maxStalenessMs,
      this.fpsStalenessBudgetMs ?? this.maxStalenessMs
    );
    this.maxWindowSpanMs = config.maxWindowSpanMs;
    this.maxFutureLeadMs = config.maxFutureLeadMs ?? MAX_FUTURE_FRAME_LEAD_MS;
  }

  public clear(): void {
    this.entries = [];
    this.lastFrameId = null;
    this.lastCapturedAtMs = null;
  }

  public size(): number {
    return this.entries.length;
  }

  public isReady(): boolean {
    return this.entries.length === this.historyLen;
  }

  public push(input: EmbeddingFrameInput, overrideNowMs?: number): EmbeddingFrameEntry {
    const nowMs = overrideNowMs ?? input.nowMs ?? performance.now();
    if (typeof nowMs !== 'number' || !Number.isFinite(nowMs)) {
      throw new PolicyContractError('INVALID_TIMESTAMP', `nowMs must be finite (got ${String(nowMs)}).`);
    }
    if (typeof input.frameId !== 'number' || !Number.isInteger(input.frameId) || input.frameId < 0) {
      throw new PolicyContractError(
        'INVALID_FRAME_ID',
        `frameId must be a non-negative integer (got ${String(input.frameId)}).`
      );
    }
    if (typeof input.capturedAtMs !== 'number' || !Number.isFinite(input.capturedAtMs)) {
      throw new PolicyContractError(
        'INVALID_TIMESTAMP',
        `capturedAtMs must be finite (got ${String(input.capturedAtMs)}).`
      );
    }
    if (this.lastFrameId !== null && input.frameId <= this.lastFrameId) {
      throw new PolicyContractError(
        'NON_MONOTONIC_FRAME_ID',
        `frameId ${input.frameId} must be strictly greater than last frameId ${this.lastFrameId}.`
      );
    }
    if (this.lastCapturedAtMs !== null && input.capturedAtMs < this.lastCapturedAtMs) {
      throw new PolicyContractError(
        'NON_MONOTONIC_TIMESTAMP',
        `capturedAtMs ${input.capturedAtMs} preceded previous capturedAtMs ${this.lastCapturedAtMs}.`
      );
    }
    if (input.capturedAtMs > nowMs + this.maxFutureLeadMs) {
      throw new PolicyContractError(
        'FUTURE_FRAME_REJECTED',
        `capturedAtMs ${input.capturedAtMs} exceeds now + ${this.maxFutureLeadMs}ms (${nowMs + this.maxFutureLeadMs}).`
      );
    }
    if (nowMs - input.capturedAtMs > this.effectiveStalenessMs) {
      throw new PolicyContractError(
        'STALE_EMBEDDING',
        `Frame age ${nowMs - input.capturedAtMs}ms exceeds staleness budget (${this.effectiveStalenessMs}ms).`
      );
    }

    const rawEmb = input.embedding;
    if (!rawEmb || typeof rawEmb.length !== 'number' || rawEmb.length !== this.embeddingDim) {
      throw new PolicyContractError(
        'INVALID_EMBEDDING_DIM',
        `Expected embedding length ${this.embeddingDim}, got ${rawEmb?.length ?? 'null'}.`
      );
    }
    const copy = new Float32Array(this.embeddingDim);
    for (let i = 0; i < this.embeddingDim; i++) {
      const val = Number(rawEmb[i]);
      if (!Number.isFinite(val)) {
        throw new PolicyContractError(
          'NON_FINITE_EMBEDDING',
          `Embedding element [${i}] is non-finite (${String(rawEmb[i])}).`
        );
      }
      copy[i] = val;
      if (!Number.isFinite(copy[i])) {
        throw new PolicyContractError(
          'NON_FINITE_EMBEDDING',
          `Embedding element [${i}] overflowed float32 (${String(rawEmb[i])}).`
        );
      }
    }

    // P13: Evict expired retained frames older than (nowMs - maxWindowSpanMs) before checking span
    const cutoffMs = nowMs - this.maxWindowSpanMs;
    let firstValidIdx = 0;
    while (firstValidIdx < this.entries.length && this.entries[firstValidIdx].capturedAtMs < cutoffMs) {
      firstValidIdx++;
    }
    const retainedCount = this.entries.length - firstValidIdx;
    const evictForCapacity = Math.max(0, retainedCount - this.historyLen + 1);
    const totalSkip = firstValidIdx + evictForCapacity;

    const oldestRemainingCapturedAt =
      totalSkip < this.entries.length ? this.entries[totalSkip].capturedAtMs : input.capturedAtMs;
    const candidateSpanMs = input.capturedAtMs - oldestRemainingCapturedAt;
    if (candidateSpanMs > this.maxWindowSpanMs) {
      throw new PolicyContractError(
        'WINDOW_SPAN_EXCEEDED',
        `Candidate window span ${candidateSpanMs}ms exceeds max_window_span_ms (${this.maxWindowSpanMs}ms).`
      );
    }

    // Commit atomically only after all validations succeed
    if (totalSkip > 0) {
      this.entries.splice(0, totalSkip);
    }
    const entry: EmbeddingFrameEntry = {
      frameId: input.frameId,
      capturedAtMs: input.capturedAtMs,
      embedding: copy,
    };
    this.entries.push(entry);
    this.lastFrameId = input.frameId;
    this.lastCapturedAtMs = input.capturedAtMs;

    return {
      frameId: entry.frameId,
      capturedAtMs: entry.capturedAtMs,
      embedding: new Float32Array(entry.embedding),
    };
  }

  public getWindow(nowMs?: number): EmbeddingFrameEntry[] {
    if (this.entries.length === 0) {
      throw new PolicyContractError('BUFFER_EMPTY', 'Embedding window buffer is empty.');
    }
    if (this.entries.length < this.historyLen) {
      throw new PolicyContractError(
        'INCOMPLETE_WINDOW',
        `Embedding window has ${this.entries.length}/${this.historyLen} frames.`
      );
    }
    const oldest = this.entries[0];
    const newest = this.entries[this.entries.length - 1];
    const spanMs = newest.capturedAtMs - oldest.capturedAtMs;
    if (spanMs > this.maxWindowSpanMs) {
      throw new PolicyContractError(
        'WINDOW_SPAN_EXCEEDED',
        `Window span ${spanMs}ms exceeds max_window_span_ms (${this.maxWindowSpanMs}ms).`
      );
    }
    if (nowMs !== undefined) {
      if (typeof nowMs !== 'number' || !Number.isFinite(nowMs)) {
        throw new PolicyContractError('INVALID_TIMESTAMP', `nowMs must be finite (got ${String(nowMs)}).`);
      }
      if (newest.capturedAtMs > nowMs + this.maxFutureLeadMs) {
        throw new PolicyContractError(
          'FUTURE_FRAME_REJECTED',
          `Newest frame ${newest.capturedAtMs} exceeds now + ${this.maxFutureLeadMs}ms.`
        );
      }
      if (nowMs - newest.capturedAtMs > this.effectiveStalenessMs) {
        throw new PolicyContractError(
          'STALE_EMBEDDING',
          `Newest frame age ${nowMs - newest.capturedAtMs}ms exceeds staleness budget (${this.effectiveStalenessMs}ms).`
        );
      }
      if (nowMs - oldest.capturedAtMs > this.maxWindowSpanMs) {
        throw new PolicyContractError(
          'WINDOW_SPAN_EXCEEDED',
          `Oldest frame age ${nowMs - oldest.capturedAtMs}ms exceeds max_window_span_ms (${this.maxWindowSpanMs}ms).`
        );
      }
    }
    return this.entries.map((e) => ({
      frameId: e.frameId,
      capturedAtMs: e.capturedAtMs,
      embedding: new Float32Array(e.embedding),
    }));
  }

  public snapshot(): EmbeddingBufferSnapshot {
    return {
      size: this.entries.length,
      capacity: this.historyLen,
      lastFrameId: this.lastFrameId,
      lastCapturedAtMs: this.lastCapturedAtMs,
      entries: this.entries.map((e) => ({
        frameId: e.frameId,
        capturedAtMs: e.capturedAtMs,
        embedding: Array.from(e.embedding),
      })),
    };
  }
}

export function denormalizePolicyAction(
  rawAction: Float32Array | readonly number[],
  manifest: ValidatedVideoEmbeddingManifest
): Float32Array {
  if (!rawAction || rawAction.length !== manifest.actionDim) {
    throw new PolicyContractError(
      'INVALID_ACTION_DIM',
      `Expected policy action length ${manifest.actionDim}, got ${rawAction?.length ?? 'null'}.`
    );
  }
  const out = new Float32Array(manifest.actionDim);
  const { actionNorm } = manifest;
  for (let i = 0; i < manifest.actionDim; i++) {
    const raw = Number(rawAction[i]);
    if (!Number.isFinite(raw)) {
      throw new PolicyContractError(
        'NON_FINITE_POLICY_OUTPUT',
        `policy.onnx output[${i}] is non-finite (${String(rawAction[i])}).`
      );
    }
    const val = actionNorm ? raw * actionNorm.std[i] + actionNorm.mean[i] : raw;
    out[i] = val;
    if (!Number.isFinite(out[i])) {
      throw new PolicyContractError(
        'NON_FINITE_POLICY_OUTPUT',
        `Denormalized policy.onnx output[${i}] is non-finite.`
      );
    }
  }
  return out;
}

export function assemblePolicyInputWithEmbedding(params: {
  state: Float32Array | readonly number[];
  window: EmbeddingWindowBuffer | ReadonlyArray<Float32Array | readonly number[]>;
  manifest: ValidatedVideoEmbeddingManifest;
  nowMs?: number;
}): Float32Array {
  const { state, window, manifest, nowMs } = params;
  const { stateDim, embeddingDim, historyLen, totalInputWidth, stateNorm, embeddingNorm } = manifest;

  if (!state || state.length !== stateDim) {
    throw new PolicyContractError(
      'INVALID_STATE_DIM',
      `Expected state length ${stateDim}, got ${state?.length ?? 'null'}.`
    );
  }
  if (totalInputWidth > MAX_POLICY_INPUT_WIDTH) {
    throw new PolicyContractError(
      'WIDTH_BUDGET_EXCEEDED',
      `Policy input width ${totalInputWidth} exceeds ${MAX_POLICY_INPUT_WIDTH}.`
    );
  }

  let frames: Array<Float32Array | readonly number[]>;
  if (window instanceof EmbeddingWindowBuffer) {
    frames = window.getWindow(nowMs).map((e) => e.embedding);
  } else {
    if (!Array.isArray(window) || window.length !== historyLen) {
      throw new PolicyContractError(
        'INCOMPLETE_WINDOW',
        `Expected ${historyLen} embedding frames, got ${Array.isArray(window) ? window.length : 'invalid'}.`
      );
    }
    frames = window as Array<Float32Array | readonly number[]>;
  }

  const out = new Float32Array(totalInputWidth);
  for (let i = 0; i < stateDim; i++) {
    const raw = Number(state[i]);
    if (!Number.isFinite(raw)) {
      throw new PolicyContractError('NON_FINITE_STATE', `State element [${i}] is non-finite (${String(state[i])}).`);
    }
    const val = stateNorm ? (raw - stateNorm.mean[i]) / stateNorm.std[i] : raw;
    out[i] = val;
    if (!Number.isFinite(out[i])) {
      throw new PolicyContractError('NON_FINITE_STATE', `Normalized state element [${i}] is non-finite.`);
    }
  }

  for (let t = 0; t < historyLen; t++) {
    const emb = frames[t];
    if (!emb || emb.length !== embeddingDim) {
      throw new PolicyContractError(
        'INVALID_EMBEDDING_DIM',
        `Frame ${t} embedding length ${emb?.length ?? 'null'} !== ${embeddingDim}.`
      );
    }
    const base = stateDim + t * embeddingDim;
    for (let d = 0; d < embeddingDim; d++) {
      const raw = Number(emb[d]);
      if (!Number.isFinite(raw)) {
        throw new PolicyContractError(
          'NON_FINITE_EMBEDDING',
          `Frame ${t} embedding[${d}] is non-finite (${String(emb[d])}).`
        );
      }
      const val = embeddingNorm ? (raw - embeddingNorm.mean[d]) / embeddingNorm.std[d] : raw;
      out[base + d] = val;
      if (!Number.isFinite(out[base + d])) {
        throw new PolicyContractError(
          'NON_FINITE_EMBEDDING',
          `Normalized frame ${t} embedding[${d}] is non-finite.`
        );
      }
    }
  }

  return out;
}

export class PhysicsEngineWorker {
  private baseUrl = './';
  private mujoco: any = null;
  private model: any = null;
  private data: any = null;
  private armdCore: ArmdCoreWasm | null = null;
  private ortPromise: Promise<any> | null = null;
  private policySession: any = null;
  private policySessionPromise: Promise<any> | null = null;
  private policySessionPromiseKey: string | null = null;
  private encoderSession: any = null;
  private policyModelKey: string | null = null;
  private dualCameraFrameProvider:
    | (() => DualCameraFramePayload | null | Promise<DualCameraFramePayload | null>)
    | null = null;
  private validatedVideoEmbeddingManifest: ValidatedVideoEmbeddingManifest | null = null;
  private embeddingBuffer: EmbeddingWindowBuffer | null = null;
  private preprocessConfig: VideoEmbeddingPreprocessConfig | null = null;
  private pendingPreprocessRaw: Uint8Array | string | null = null;
  private verifiedPreprocessSha256: string | null = null;
  private temporalClipBuffer: Float32Array[] = [];
  private nextCameraFrameId = 1;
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
  private mountedPacks = new Map<string, MountedPackRecord>();
  private activeSceneMount: MountedPackRecord | null = null;
  private activeToolMount: MountedPackRecord | null = null;
  private stagingTxSeq = 0;
  private lastStagedTxId: string | null = null;
  private lastStagedXmlPath: string | null = null;
  private lastStagedXmlContent: string | null = null;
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
  private runGeneration = 0;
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
  private idx: MotorIndexer | null = null;
  private tcpSiteId = -1;

  private isDualArmBundle(bundle?: BundleFile | null): boolean {
    const b: any = bundle ?? this.currentBundle;
    return Boolean(
      b &&
        (b.dual_arm === true ||
          b.scene_id === 'dual_cable_routing' ||
          b.scene_manifest?.dual_arm === true)
    );
  }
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
    return tagged;
  }

  private cloneKeepoutBoxes(boxes: any): KeepoutBoxSpec[] {
    if (!Array.isArray(boxes)) {
      throw new Error('Keep-out boxes must be an array.');
    }
    this.validateKeepoutBoxesPure(boxes);
    return boxes.map((b: any) => {
      const minSrc = b.min ?? b.min_m;
      const maxSrc = b.max ?? b.max_m;
      const out: KeepoutBoxSpec = {
        name: String(b.name),
        min: [minSrc[0], minSrc[1], minSrc[2]],
        max: [maxSrc[0], maxSrc[1], maxSrc[2]],
      };
      if (b.min_m !== undefined) out.min_m = [b.min_m[0], b.min_m[1], b.min_m[2]];
      if (b.max_m !== undefined) out.max_m = [b.max_m[0], b.max_m[1], b.max_m[2]];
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
      const urlMatch = url.match(/(template_coffee|template_pcb|template_screwdriver|template_so101_pick|template_module_assembly|template_dual_cable)/);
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
    if (bundle?.scene_id === 'module_assembly') return 'template_module_assembly';
    if (bundle?.scene_id === 'dual_cable_routing') return 'template_dual_cable' as SandboxTemplateId;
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
    for (const extra of ['assembly_carrier', 'screw1', 'screw2', 'pcb', 'cup', 'pod', 'cube', 'lower_shell', 'joint_bracket', 'distractor_shell', 'lower_shell_seat', 'latch_lid']) {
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

  private resolveAndCheckToolEnvelope(
    toolManifest?: any,
    transientPayloadPoints: ReadonlyArray<[number, number, number]> = [],
    toolXml?: string | null,
    toolId?: string | null
  ): {
    tcpOffset: [number, number, number];
    permanentPoints: [number, number, number][];
    payloadPoints: [number, number, number][];
  } {
    const effectiveToolId = String(toolId ?? this.activeToolId ?? 'default').trim() || 'default';
    const tmObj =
      toolManifest && typeof toolManifest === 'object' && !Array.isArray(toolManifest)
        ? toolManifest
        : {};
    const xmlStr =
      typeof toolXml === 'string'
        ? toolXml
        : typeof this.currentBundle?.tool_packs?.[effectiveToolId]?.tool_xml === 'string'
          ? this.currentBundle.tool_packs[effectiveToolId].tool_xml
          : null;
    const tcpOffset = resolveEffectiveToolTcpOffset(tmObj, xmlStr, effectiveToolId);
    const permanentPoints = this.getPermanentToolEnvelopePoints(
      tmObj,
      effectiveToolId === 'default'
    );
    const payloadPoints = this.validateEnvelopePoints(
      transientPayloadPoints,
      'transient_payload_check_points_end_m'
    );
    const combinedPoints = dedupePointsF32Tol([...permanentPoints, ...payloadPoints]);
    if (combinedPoints.length > MAX_EXTRA_CHECK_POINTS) {
      throw new Error(
        `Combined tool envelope check points (${combinedPoints.length}) exceed max ${MAX_EXTRA_CHECK_POINTS}`
      );
    }
    return { tcpOffset, permanentPoints, payloadPoints };
  }

  private validateCandidateToolEnvelope(
    toolManifest?: any,
    transientPayloadPoints: ReadonlyArray<[number, number, number]> = [],
    toolXml?: string | null,
    toolId?: string | null,
    targetRobot?: string | null
  ): void {
    const { tcpOffset, permanentPoints, payloadPoints } = this.resolveAndCheckToolEnvelope(
      toolManifest,
      transientPayloadPoints,
      toolXml,
      toolId
    );
    if (!this.armdCore) return;
    const checkRes = this.armdCore.validateToolEnvelopeSync(
      tcpOffset,
      permanentPoints,
      payloadPoints,
      targetRobot
    );
    if (!checkRes?.ok) {
      throw new Error(checkRes?.message || checkRes?.code || 'TOOL_ENVELOPE_REJECTED');
    }
  }

  private validateToolManifestForRobot(
    tm: Record<string, any>,
    cleanToolId: string,
    targetRobot: string,
    toolXml?: string | null
  ): [number, number, number] {
    validateManifestCollectionTypes(tm);
    validateToolRobots(tm.robots, targetRobot, cleanToolId);
    const kind = validateToolKind(tm.kind);
    validateToolAttachBody(tm.attach_body);
    const tcpOffset = resolveEffectiveToolTcpOffset(tm, toolXml, cleanToolId);
    if (tm.armd !== undefined && tm.armd !== null) {
      validateArmdOverlay(tm.armd, { tcpOffset, kind, robotId: targetRobot });
    }
    return tcpOffset;
  }

  private resolveToolPresetForCompose(
    cleanToolId: string,
    toolXml?: string | null,
    packPreset?: string | null,
    hasPackEntry = false
  ): string | undefined {
    if (toolXml) return undefined;
    if (packPreset) return packPreset;
    if (hasPackEntry) return undefined;
    if (cleanToolId === 'default' || cleanToolId === 'suction' || cleanToolId === 'screwdriver') {
      return cleanToolId;
    }
    return undefined;
  }

  private composeToolSceneMjcf(params: {
    baseXml: string;
    sceneWorldXml?: string | null;
    toolManifest?: Record<string, any> | null;
    cleanToolId: string;
    toolXml?: string | null;
    toolPreset?: string;
    resolvedTcpOffset?: [number, number, number];
  }): { ok: boolean; xml?: string; composeRes: any; composeToolManifest: any } {
    const tm = params.toolManifest;
    const hasTm = Boolean(tm && typeof tm === 'object' && !Array.isArray(tm) && Object.keys(tm).length > 0);
    const tcpOffset =
      params.resolvedTcpOffset ??
      (hasTm ? resolveEffectiveToolTcpOffset(tm!, params.toolXml, params.cleanToolId) : [0, 0, 0]);
    const composeToolManifest = hasTm
      ? {
          ...tm!,
          ...(tm!.id ? {} : { id: params.cleanToolId }),
          tcp_offset: tcpOffset,
        }
      : undefined;

    const composeRes = this.armdCore!.composeMjcfSync({
      base_xml: params.baseXml,
      scene_world_xml: params.sceneWorldXml ? this.ensureObjectCollisions(params.sceneWorldXml) : undefined,
      tool_preset: params.toolPreset,
      tool_xml: params.toolXml ?? undefined,
      tool_manifest: composeToolManifest,
    });
    let xml = composeRes?.mjcf_xml || composeRes?.xml;
    if (!composeRes?.ok || !xml) {
      return { ok: false, composeRes, composeToolManifest };
    }
    if (tm && tm.tcp_offset !== undefined && tm.tcp_offset !== null) {
      xml = this.enforceExplicitTcpSitePos(xml, tcpOffset);
    }
    return { ok: true, xml, composeRes, composeToolManifest };
  }

  private disposeCandidateScene(
    mj: any,
    staged: { stagingDir: string } | null,
    newData: any,
    newModel: any
  ): void {
    if (staged) {
      this.removeVfsDirRecursive(mj, staged.stagingDir);
    }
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
  }

  private async prepareToolPackForMount(params: {
    toolId: string;
    digest?: string;
    assets: SandboxPackAssetInput[];
    fallbackToolXml?: string | null;
    bundleUrl?: string;
    sandboxBaseUrl?: string;
    requireAssetSha256: boolean;
  }): Promise<PreparedSandboxPack> {
    const files: SandboxPackAssetInput[] = [...params.assets];
    if (files.length === 0 && typeof params.fallbackToolXml === 'string' && params.fallbackToolXml.trim().length > 0) {
      const toolBytes = new TextEncoder().encode(params.fallbackToolXml);
      files.push({
        path: 'tool.xml',
        bytes: toolBytes,
        sha256: await computeSha256HexWithFallback(toolBytes),
      });
    }
    return this.prepareSandboxPack({
      kind: 'tool',
      id: params.toolId || 'default',
      digest: params.digest,
      files,
      bundleUrl: params.bundleUrl,
      sandboxBaseUrl: params.sandboxBaseUrl,
      requireRefClosure: false,
      requireAssetSha256: params.requireAssetSha256,
    });
  }

  private async recompileBundleScene(
    toolId: string,
    sceneWorldXml: string | null | undefined,
    resetSeed: number,
    preserveRunGen?: number
  ): Promise<boolean> {
    if (!this.currentBundle || !this.currentBundle.base_xml || !this.armdCore || this.isDualArmBundle(this.currentBundle)) return false;

    const cleanToolId = validatePackId(toolId || 'default', 'tool_id');
    const resolvedPackManifest = this.resolveActiveToolManifest(this.currentBundle, cleanToolId);
    const toolPack: any = resolvedPackManifest ? structuredClone(resolvedPackManifest) : null;
    const activePack = this.currentBundle.tool_packs?.[cleanToolId];
    const toolXml: string | undefined = activePack ? activePack.tool_xml : undefined;
    const toolPreset = this.resolveToolPresetForCompose(
      cleanToolId,
      toolXml,
      activePack?.tool_preset,
      Boolean(activePack)
    );

    if (cleanToolId === 'default') {
      validateReservedDefaultTool({
        manifest: toolPack,
        toolXml: toolXml ?? null,
        toolPreset: toolPreset ?? null,
      });
    }

    if (typeof sceneWorldXml === 'string') {
      validateMjcfXml(sceneWorldXml);
    }
    if (typeof toolXml === 'string') {
      validateMjcfXml(toolXml);
    }

    let resolvedToolTcpOffset: [number, number, number] = [0, 0, 0];
    if (toolPack && typeof toolPack === 'object' && !Array.isArray(toolPack)) {
      const targetRobot = this.idx?.robot ?? this.currentBundle.robot ?? 'b601dm';
      resolvedToolTcpOffset = this.validateToolManifestForRobot(
        toolPack,
        cleanToolId,
        targetRobot,
        toolXml
      );
      this.getPermanentToolEnvelopePoints(toolPack, cleanToolId === 'default');
    }

    const composed = this.composeToolSceneMjcf({
      baseXml: this.currentBundle.base_xml,
      sceneWorldXml,
      toolManifest: toolPack,
      cleanToolId,
      toolXml,
      toolPreset,
      resolvedTcpOffset: resolvedToolTcpOffset,
    });
    if (!composed.ok || !composed.xml) return false;
    const { composeRes, composeToolManifest } = composed;
    const mjcfInfo = validateMjcfXml(composed.xml);
    const xml = this.ensureObjectCollisions(composed.xml);

    const bAny = this.currentBundle as any;
    const rawToolPack = this.currentBundle.tool_packs?.[cleanToolId] as any;
    let preparedTool: PreparedSandboxPack | null = null;
    let candidateToolMount: MountedPackRecord | null =
      this.activeToolMount && this.activeToolMount.id === cleanToolId ? this.activeToolMount : null;
    if (rawToolPack && (rawToolPack.tool_digest || rawToolPack.assets || rawToolPack.tool_assets)) {
      const sourceAssets = Array.isArray(rawToolPack.assets)
        ? rawToolPack.assets
        : Array.isArray(rawToolPack.tool_assets)
          ? rawToolPack.tool_assets
          : [];
      const hasToolDigest = rawToolPack.tool_digest !== undefined || rawToolPack.digest !== undefined;
      preparedTool = await this.prepareToolPackForMount({
        toolId: cleanToolId,
        digest: rawToolPack.tool_digest ?? rawToolPack.digest,
        assets: sourceAssets,
        fallbackToolXml: toolXml,
        bundleUrl: this.currentBundle.bundle_url,
        sandboxBaseUrl: bAny?.sandbox_base_url,
        requireAssetSha256: Boolean(hasToolDigest || bAny?.sandbox_base_url || String(this.currentBundle.bundle_id || '').startsWith('armd_')),
      });
      candidateToolMount = preparedTool.reusedExisting ?? this.buildMountedPackRecord(preparedTool);
    }

    const allowBuiltinSo101 =
      !this.activeSceneMount &&
      !candidateToolMount &&
      Boolean(this.currentBundle.bundle_url) &&
      this.currentBundle.robot === 'so-arm101' &&
      !bAny?.scene_digest &&
      !bAny?.assets;

    const disambig = {
      sceneMount: this.activeSceneMount,
      toolMount: candidateToolMount,
      sceneXmlText: sceneWorldXml ?? this.rawSceneWorldXml,
      toolXmlText: toolXml,
      allowBuiltinSo101,
    };

    if (this.activeSceneMount || candidateToolMount) {
      this.assertCombinedPackBudgetsAndClosure({
        mjcfXml: xml,
        mjcfInfo,
        scenePack: this.activeSceneMount,
        toolPack: preparedTool ?? candidateToolMount,
        disambig,
      });
    } else {
      await validateSandboxPack({
        xml,
        files: [],
        allowedExternalRefs: allowBuiltinSo101 ? BUILTIN_SO101_REL_PATHS : undefined,
        requireRefClosure: true,
      });
    }

    const mj = this.mujoco;
    const toolWasNew = Boolean(preparedTool && !preparedTool.reusedExisting);
    let staged: { txId: string; stagingDir: string; stagedXmlPath: string; stagedXml: string } | null = null;
    let newModel: any = null;
    let newData: any = null;
    const effectiveTm =
      composeToolManifest && typeof composeToolManifest === 'object'
        ? composeToolManifest
        : composeRes.tool_manifest || {};
    try {
      if (allowBuiltinSo101) {
        await this.ensureMeshesLoaded(xml);
      }
      if (preparedTool) {
        candidateToolMount = this.commitPreparedPack(preparedTool);
      }
      staged = this.stageXmlToIsolatedTx(xml, {
        ...disambig,
        toolMount: candidateToolMount,
      });
      newModel = mj.MjModel.loadFromXML(staged.stagedXmlPath);
      newData = new mj.MjData(newModel);
      mj.mj_forward(newModel, newData);
      // Stage and validate the WASM tool envelope BEFORE disposing prior model/data or mutating worker state
      this.syncToolEnvelope(effectiveTm, [], toolXml, cleanToolId);
    } catch (err) {
      this.disposeCandidateScene(mj, staged, newData, newModel);
      if (toolWasNew && candidateToolMount) {
        this.rollbackCommittedPack(
          candidateToolMount.kind,
          candidateToolMount.id,
          candidateToolMount.digest,
          candidateToolMount.mountDir
        );
      }
      throw err;
    }

    const prevTxId = this.lastStagedTxId;
    this.lastStagedTxId = staged.txId;
    this.lastStagedXmlPath = staged.stagedXmlPath;
    this.lastStagedXmlContent = staged.stagedXml;
    this.activeToolMount = candidateToolMount;
    if (prevTxId && prevTxId !== staged.txId) {
      this.removeVfsDirRecursive(mj, `/working/staging/${prevTxId}`);
    }

    const smIo = Array.isArray(this.currentBundle.scene_manifest?.io)
      ? this.currentBundle.scene_manifest!.io
      : [];
    const tmIo = Array.isArray(effectiveTm?.io) ? effectiveTm.io : [];
    const candidateInputChannels = new Set<string>();
    for (const ioItem of [...smIo, ...tmIo]) {
      if (ioItem?.direction === 'input') {
        candidateInputChannels.add(String(ioItem.name));
      }
    }

    this.disposeSceneHandles();
    this.model = newModel;
    this.data = newData;

    this.activeToolId = cleanToolId;
    this.inputChannels = candidateInputChannels;
    if (toolPack) {
      this.currentBundle.tool_manifest = activePack?.tool_manifest ? toolPack : composeToolManifest;
    } else {
      this.currentBundle.tool_manifest = composeRes.tool_manifest ?? null;
    }
    this.buildIndexer();
    this.indexSceneAndWelds();
    this.recordBaseBodyPositions();

    this.resetScene(resetSeed, preserveRunGen);
    this.extractGeomMetas();

    if (typeof self !== 'undefined' && typeof (self as any).postMessage === 'function') {
      (self as any).postMessage({ type: 'geomMetasUpdated', geomMetas: this.getGeomMetas() });
    }
    return true;
  }

  private validateKeepoutBoxesPure(boxes: unknown): void {
    if (!Array.isArray(boxes)) {
      throw new Error('Keep-out boxes must be an array.');
    }
    if (boxes.length > MAX_KEEPOUT_BOXES) {
      throw new Error(`Keep-out box count (${boxes.length}) exceeds max limit of ${MAX_KEEPOUT_BOXES}.`);
    }
    const assertVec3 = (vec: unknown, boxLabel: string, field: string): [number, number, number] => {
      if (!Array.isArray(vec) || vec.length !== 3) {
        throw new Error(`Keep-out box '${boxLabel}' ${field} must be an exact 3-element array.`);
      }
      for (let ax = 0; ax < 3; ax++) {
        const v = vec[ax];
        if (typeof v !== 'number' || !Number.isFinite(v)) {
          throw new Error(
            `Keep-out box '${boxLabel}' ${field}[${ax}] must be a finite number (got ${String(v)}).`
          );
        }
      }
      return vec as [number, number, number];
    };
    for (let idx = 0; idx < boxes.length; idx++) {
      const b = boxes[idx] as any;
      if (!b || typeof b !== 'object' || Array.isArray(b)) {
        throw new Error(`Keep-out box [${idx}] must be an object.`);
      }
      const name = typeof b.name === 'string' ? b.name : '';
      const nameUtf8Len = new TextEncoder().encode(name).length;
      if (!name || nameUtf8Len < 1 || nameUtf8Len > 64) {
        throw new Error(
          `Keep-out box [${idx}] name must be 1..64 UTF-8 bytes (got ${nameUtf8Len}).`
        );
      }
      for (const boundKey of ['min', 'max'] as const) {
        const raw = b[boundKey];
        const rawM = b[`${boundKey}_m`];
        if (raw !== undefined) assertVec3(raw, name, boundKey);
        if (rawM !== undefined) assertVec3(rawM, name, `${boundKey}_m`);
      }
      const min = b.min_m ?? b.min;
      const max = b.max_m ?? b.max;
      if (min === undefined || max === undefined) {
        throw new Error(`Keep-out box '${name}' must specify 3-element min and max bounds.`);
      }
      for (const boundKey of ['min', 'max'] as const) {
        const raw = b[boundKey];
        const rawM = b[`${boundKey}_m`];
        if (raw !== undefined && rawM !== undefined) {
          for (let ax = 0; ax < 3; ax++) {
            if (raw[ax] !== rawM[ax]) {
              throw new Error(`Keep-out box '${name}' has conflicting ${boundKey} and ${boundKey}_m on axis ${ax}.`);
            }
          }
        }
      }
      for (let ax = 0; ax < 3; ax++) {
        const lo = min[ax];
        const hi = max[ax];
        const flo = Math.fround(lo);
        const fhi = Math.fround(hi);
        if (!Number.isFinite(flo) || !Number.isFinite(fhi) || lo >= hi || flo >= fhi) {
          throw new Error(
            `Keep-out box '${name}' has invalid bounds on axis ${ax}: require finite f32 min < max (got ${String(lo)} >= ${String(hi)}).`
          );
        }
      }
    }
  }

  private installKeepoutsOrThrow(boxes: KeepoutBoxSpec[]): void {
    this.validateKeepoutBoxesPure(boxes);
    if (!this.armdCore) return;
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
    customKeepouts: KeepoutBoxSpec[] = [],
    preserveRunGen?: number
  ): Promise<void> {
    if (!this.rawSceneWorldXml || !this.currentBundle || !this.currentBundle.base_xml || !this.armdCore || this.isDualArmBundle(this.currentBundle)) {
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

    const ok = await this.recompileBundleScene(
      this.activeToolId,
      patched.xml,
      this.lastResetSeed,
      preserveRunGen
    );
    if (!ok) {
      throw new Error('Failed to recompile sandbox scene MJCF.');
    }
    try {
      this.installKeepoutsOrThrow(
        this.currentConfig?.keepoutActive === false ? [] : patched.keepouts
      );
    } catch (keepoutErr) {
      try {
        await this.recompileBundleScene(
          this.activeToolId,
          prevWorldXml,
          this.lastResetSeed,
          preserveRunGen
        );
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

  private async parseCandidatePreprocessConfig(
    bundle: BundleFile,
    candidateVideoEmbedding: ValidatedVideoEmbeddingManifest | null
  ): Promise<{
    raw: Uint8Array | string | null;
    config: VideoEmbeddingPreprocessConfig | null;
    sha: string | null;
  }> {
    const bundleAny = bundle as any;
    const raw: Uint8Array | string | null =
      bundleAny.preprocess_config_bytes instanceof Uint8Array
        ? bundleAny.preprocess_config_bytes
        : typeof bundleAny.preprocess_config_json === 'string'
          ? bundleAny.preprocess_config_json
          : null;
    if (
      candidateVideoEmbedding &&
      (bundleAny.preprocess_config !== undefined ||
        bundle.policy_manifest?.vision?.preprocess_config !== undefined ||
        bundle.policy_manifest?.preprocess_config !== undefined) &&
      !raw
    ) {
      throw new PolicyContractError(
        'PREPROCESS_CONFIG_UNVERIFIED',
        'Unhashed inline preprocess_config override is rejected; provide preprocess_config_rel or verified preprocess_config_bytes/json matching preprocess_config_sha256.'
      );
    }
    if (!candidateVideoEmbedding || raw === null) {
      return { raw, config: null, sha: null };
    }
    const rawBytes = typeof raw === 'string' ? new TextEncoder().encode(raw) : raw;
    const actualSha = await computeSha256HexWithFallback(rawBytes);
    if (actualSha !== candidateVideoEmbedding.preprocessConfigSha256) {
      throw new PolicyContractError(
        'ARTIFACT_SHA256_MISMATCH',
        `preprocess.json SHA-256 mismatch (expected ${candidateVideoEmbedding.preprocessConfigSha256}, got ${actualSha}).`
      );
    }
    return {
      raw,
      config: parsePreprocessConfig(JSON.parse(dec.decode(rawBytes))),
      sha: actualSha,
    };
  }

  private prepareCandidateSceneXmlAndKeepouts(params: {
    bundle: BundleFile;
    cleanBundleToolId: string;
    tm: Record<string, any>;
    candidateToolXml: string | null;
    candidateBaseKeepouts: KeepoutBoxSpec[];
    candidateTemplateId: SandboxTemplateId | null;
  }): {
    candidateEffectiveMjcfXml: string;
    candidateWorldXml: string | null;
    candidateTemplatePatchedKeepouts: KeepoutBoxSpec[];
    candidateAppliedSceneKey: string | null;
    matchingCfgScene?: Partial<SandboxSceneSpec>;
    matchingCustomKeepouts: KeepoutBoxSpec[];
  } {
    const {
      bundle,
      cleanBundleToolId,
      tm,
      candidateToolXml,
      candidateBaseKeepouts,
      candidateTemplateId,
    } = params;
    const bundleAny = bundle as any;
    let candidateEffectiveMjcfXml = bundle.mjcf_xml;
    let candidateWorldXml: string | null = bundle.scene_world_xml ?? null;
    let candidateTemplatePatchedKeepouts = this.cloneKeepoutBoxes(candidateBaseKeepouts);
    let candidateAppliedSceneKey: string | null = null;

    const cfgTplId = this.currentConfig?.programId;
    const isMatchingCfg = Boolean(
      candidateTemplateId &&
        cfgTplId &&
        isSandboxTemplateId(cfgTplId) &&
        cfgTplId === candidateTemplateId
    );
    const matchingCfgScene = isMatchingCfg ? this.currentConfig?.sandboxScene : undefined;
    const matchingCustomKeepouts = isMatchingCfg ? (this.currentConfig?.customKeepoutBoxes ?? []) : [];

    // Dual-arm bundles provide a complete dual-robot MJCF directly; do not compose single-arm tool XML onto base_xml.
    if (this.isDualArmBundle(bundle)) {
      const dualXml = (bundle.mjcf_xml || bundle.base_xml || '').replace(/\s+input=(["'])vel\1/g, '');
      return {
        candidateEffectiveMjcfXml: dualXml,
        candidateWorldXml: bundle.scene_world_xml ?? null,
        candidateTemplatePatchedKeepouts: this.cloneKeepoutBoxes(candidateBaseKeepouts),
        candidateAppliedSceneKey: null,
        matchingCfgScene,
        matchingCustomKeepouts,
      };
    }

    const activePackEntry = bundle.tool_packs?.[cleanBundleToolId];
    const activePreset = this.resolveToolPresetForCompose(
      cleanBundleToolId,
      candidateToolXml,
      activePackEntry?.tool_preset
    );

    if (
      this.armdCore &&
      bundle.scene_world_xml &&
      bundle.base_xml &&
      candidateTemplateId &&
      (matchingCfgScene || matchingCustomKeepouts.length > 0)
    ) {
      const normCfgScene = normalizeSandboxSceneForTemplate(candidateTemplateId, matchingCfgScene);
      const patched = patchSceneWorldXmlAndKeepouts(
        bundle.scene_world_xml,
        candidateBaseKeepouts,
        candidateTemplateId,
        normCfgScene,
        matchingCustomKeepouts
      );
      this.validateKeepoutBoxesPure(patched.keepouts);
      validateMjcfXml(patched.xml);
      const composed = this.composeToolSceneMjcf({
        baseXml: bundle.base_xml,
        sceneWorldXml: patched.xml,
        toolManifest: tm,
        cleanToolId: cleanBundleToolId,
        toolXml: candidateToolXml,
        toolPreset: activePreset,
      });
      if (!composed.ok || !composed.xml) {
        throw new Error(composed.composeRes?.message || 'Failed to recompile candidate sandbox scene MJCF.');
      }
      candidateEffectiveMjcfXml = composed.xml;
      candidateWorldXml = patched.xml;
      candidateTemplatePatchedKeepouts = patched.keepouts;
      candidateAppliedSceneKey = this.makeSandboxSceneKey(
        candidateTemplateId,
        normCfgScene,
        matchingCustomKeepouts
      );
      return {
        candidateEffectiveMjcfXml,
        candidateWorldXml,
        candidateTemplatePatchedKeepouts,
        candidateAppliedSceneKey,
        matchingCfgScene,
        matchingCustomKeepouts,
      };
    }

    const hasExplicitPackAssets = Boolean(
      bundleAny?.scene_digest ||
        bundleAny?.tool_digest ||
        (Array.isArray(bundleAny?.assets) && bundleAny.assets.length > 0) ||
        (Array.isArray(bundleAny?.scene_assets) && bundleAny.scene_assets.length > 0) ||
        (Array.isArray(bundleAny?.tool_assets) && bundleAny.tool_assets.length > 0)
    );
    if (
      this.armdCore &&
      !hasExplicitPackAssets &&
      bundle.base_xml &&
      bundle.scene_world_xml &&
      cleanBundleToolId !== 'default' &&
      (candidateToolXml || activePreset)
    ) {
      validateMjcfXml(bundle.mjcf_xml);
      const composed = this.composeToolSceneMjcf({
        baseXml: bundle.base_xml,
        sceneWorldXml: bundle.scene_world_xml,
        toolManifest: tm,
        cleanToolId: cleanBundleToolId,
        toolXml: candidateToolXml,
        toolPreset: activePreset,
      });
      if (!composed.ok || !composed.xml) {
        throw new Error(composed.composeRes?.message || 'Failed to compose startup MJCF with active tool.');
      }
      candidateEffectiveMjcfXml = composed.xml;
    }
    if (candidateTemplateId) {
      const defaultScene = defaultSandboxSceneForTemplate(candidateTemplateId);
      candidateAppliedSceneKey = this.makeSandboxSceneKey(candidateTemplateId, defaultScene, []);
    }
    return {
      candidateEffectiveMjcfXml,
      candidateWorldXml,
      candidateTemplatePatchedKeepouts,
      candidateAppliedSceneKey,
      matchingCfgScene,
      matchingCustomKeepouts,
    };
  }

  private async prepareCandidatePacksAndDisambig(params: {
    bundle: BundleFile;
    candidateEffectiveMjcfXml: string;
    candidateWorldXml: string | null;
    mjcfInfo: ReturnType<typeof validateMjcfXml>;
    packPayloads: ReturnType<PhysicsEngineWorker['extractBundlePackPayloads']>;
    allowBuiltinSo101: boolean;
  }): Promise<{
    preparedScene: PreparedSandboxPack | null;
    preparedTool: PreparedSandboxPack | null;
    sceneWasNew: boolean;
    toolWasNew: boolean;
    disambigOpts: {
      sceneMount?: MountedPackRecord | null;
      toolMount?: MountedPackRecord | null;
      sceneXmlText?: string | null;
      toolXmlText?: string | null;
      allowBuiltinSo101?: boolean;
    };
  }> {
    const {
      bundle,
      candidateEffectiveMjcfXml,
      candidateWorldXml,
      mjcfInfo,
      packPayloads,
      allowBuiltinSo101,
    } = params;
    const bundleAny = bundle as any;
    let disambigOpts: {
      sceneMount?: MountedPackRecord | null;
      toolMount?: MountedPackRecord | null;
      sceneXmlText?: string | null;
      toolXmlText?: string | null;
      allowBuiltinSo101?: boolean;
    } = { allowBuiltinSo101 };

    if (!packPayloads.hasPackPayload) {
      await validateSandboxPack({
        packId: bundle.scene_id,
        xml: candidateEffectiveMjcfXml,
        files: [],
        allowedExternalRefs: allowBuiltinSo101 ? BUILTIN_SO101_REL_PATHS : undefined,
        requireRefClosure: true,
      });
      return {
        preparedScene: null,
        preparedTool: null,
        sceneWasNew: false,
        toolWasNew: false,
        disambigOpts,
      };
    }

    const isArmdOrigin = Boolean(
      bundleAny?.sandbox_base_url || String(bundle.bundle_id || '').startsWith('armd_')
    );
    const sceneFiles = [...packPayloads.sceneAssets];
    const toolFiles = [...packPayloads.toolAssets];
    const hasToolMountTarget = Boolean(packPayloads.toolDigest !== undefined || toolFiles.length > 0);
    const hasSceneMountTarget = Boolean(packPayloads.sceneDigest !== undefined || sceneFiles.length > 0);

    let preparedScene: PreparedSandboxPack | null = null;
    let preparedTool: PreparedSandboxPack | null = null;

    if (hasSceneMountTarget) {
      if (sceneFiles.length === 0) {
        const fallbackSceneXml =
          typeof candidateWorldXml === 'string' && candidateWorldXml.trim().length > 0
            ? candidateWorldXml
            : !hasToolMountTarget
              ? candidateEffectiveMjcfXml
              : null;
        if (fallbackSceneXml) {
          const fallbackBytes = new TextEncoder().encode(fallbackSceneXml);
          sceneFiles.push({
            path: 'scene.xml',
            bytes: fallbackBytes,
            sha256: await computeSha256HexWithFallback(fallbackBytes),
          });
        }
      }
      preparedScene = await this.prepareSandboxPack({
        kind: 'scene',
        id: bundle.scene_id,
        digest: packPayloads.sceneDigest,
        files: sceneFiles,
        bundleUrl: bundle.bundle_url,
        sandboxBaseUrl: bundleAny?.sandbox_base_url,
        requireRefClosure: false,
        requireAssetSha256: Boolean(packPayloads.sceneDigest !== undefined || isArmdOrigin),
      });
    }

    if (hasToolMountTarget) {
      preparedTool = await this.prepareToolPackForMount({
        toolId: bundle.tool_id || 'default',
        digest: packPayloads.toolDigest,
        assets: toolFiles,
        fallbackToolXml: bundle.tool_packs?.[bundle.tool_id]?.tool_xml,
        bundleUrl: bundle.bundle_url,
        sandboxBaseUrl: bundleAny?.sandbox_base_url,
        requireAssetSha256: Boolean(packPayloads.toolDigest !== undefined || isArmdOrigin),
      });
    }

    const previewSceneMount = preparedScene
      ? preparedScene.reusedExisting ?? this.buildMountedPackRecord(preparedScene)
      : null;
    const previewToolMount = preparedTool
      ? preparedTool.reusedExisting ?? this.buildMountedPackRecord(preparedTool)
      : null;
    const sceneXmlBytes =
      preparedScene?.bytesByPath.get('world.xml') ?? preparedScene?.bytesByPath.get('scene.xml');
    const toolXmlBytes = preparedTool?.bytesByPath.get('tool.xml');
    disambigOpts = {
      sceneMount: previewSceneMount,
      toolMount: previewToolMount,
      sceneXmlText:
        (typeof candidateWorldXml === 'string' && candidateWorldXml) ||
        (sceneXmlBytes ? dec.decode(sceneXmlBytes) : null),
      toolXmlText:
        bundle.tool_packs?.[bundle.tool_id]?.tool_xml ||
        (toolXmlBytes ? dec.decode(toolXmlBytes) : null),
      allowBuiltinSo101,
    };

    // Validate combined budgets (including primary XML) & full composed XML reference closure IN MEMORY
    // before any VFS writes or mountedPacks cache mutations
    this.assertCombinedPackBudgetsAndClosure({
      mjcfXml: candidateEffectiveMjcfXml,
      mjcfInfo,
      scenePack: preparedScene,
      toolPack: preparedTool,
      disambig: disambigOpts,
    });

    return {
      preparedScene,
      preparedTool,
      sceneWasNew: Boolean(preparedScene && !preparedScene.reusedExisting),
      toolWasNew: Boolean(preparedTool && !preparedTool.reusedExisting),
      disambigOpts,
    };
  }

  private applyArmdCoreForCandidateBundle(params: {
    mj: any;
    newModel: any;
    bundle: BundleFile;
    tm: Record<string, any>;
    candidateToolXml: string | null;
    cleanBundleToolId: string;
    keepoutsToInstall: KeepoutBoxSpec[];
  }): void {
    if (!this.armdCore) return;
    const { mj, newModel, bundle, tm, candidateToolXml, cleanBundleToolId, keepoutsToInstall } = params;
    const hadPrevBundle = Boolean(this.currentBundle && this.idx);
    const prevRobot = this.idx?.robot ?? this.currentBundle?.robot ?? 'b601dm';
    const prevKeepouts =
      this.currentConfig?.keepoutActive === false ? [] : this.getEffectiveKeepouts(this.currentConfig);
    const prevEnv = this.armdCore.getToolEnvelopeState();

    let hasShoulderPan = false;
    try {
      hasShoulderPan = mj.mj_name2id(newModel, mj.mjtObj.mjOBJ_JOINT.value, 'shoulder_pan') >= 0;
    } catch (_) {}
    const candidateRobotRaw = bundle.robot || (hasShoulderPan ? 'so-arm101' : 'b601dm');
    const candidateRobot =
      candidateRobotRaw.includes('so101') || candidateRobotRaw.includes('so-arm101')
        ? 'so-arm101'
        : candidateRobotRaw;

    let profileSwitched = false;
    try {
      const initRes = this.armdCore.initProfileSync(candidateRobot);
      if (!initRes?.ok) {
        throw new Error(
          initRes?.message ||
            initRes?.code ||
            `Failed to initialize armdCore profile '${candidateRobot}'`
        );
      }
      profileSwitched = true;
      this.installKeepoutsOrThrow(keepoutsToInstall);
      this.syncToolEnvelope(tm, [], candidateToolXml, cleanBundleToolId);
      const guardRes = this.armdCore.resetGuardsSync();
      if (!guardRes?.ok) {
        throw new Error(guardRes?.message || guardRes?.code || 'GUARD_RESET_FAILED');
      }
    } catch (armdErr) {
      if (hadPrevBundle && profileSwitched) {
        try {
          this.armdCore.initProfileSync(prevRobot);
          this.armdCore.setKeepoutSync(prevKeepouts);
          if (prevEnv) {
            this.armdCore.setToolEnvelopeSync(
              prevEnv.tcpOffset,
              prevEnv.permanentPointsEndM,
              prevEnv.transientPayloadPointsEndM
            );
          }
          this.armdCore.resetGuardsSync();
        } catch (_) {}
      }
      throw armdErr;
    }
  }

  public async loadBundle(bundle: BundleFile, seed = 42): Promise<void> {
    assertWasmOnnxPolicySupported(bundle);

    const policyManifest = bundle.policy_manifest;
    const isVideoEmbeddingPolicy = Boolean(
      isPlainRecord(policyManifest) &&
        isPlainRecord(policyManifest.vision) &&
        (policyManifest.vision.source === 'video_embedding' || policyManifest.vision.layout === 'embedding_v1')
    );
    const candidateVideoEmbedding = isVideoEmbeddingPolicy
      ? validateVideoEmbeddingManifest(policyManifest)
      : null;
    const {
      raw: candidatePreprocessRaw,
      config: candidatePreprocessConfig,
      sha: candidatePreprocessSha,
    } = await this.parseCandidatePreprocessConfig(bundle, candidateVideoEmbedding);

    // Contract B.3: Validate pack IDs, XML & pack assets strictly BEFORE VFS mount or MjModel.loadFromXML
    validatePackId(bundle.scene_id, 'scene_id');
    const cleanBundleToolId = validatePackId(bundle.tool_id || 'default', 'tool_id');
    const candidateActiveTm = this.validateAndResolveBundleToolManifest(bundle, cleanBundleToolId);
    const candidateToolXml =
      typeof bundle.tool_packs?.[cleanBundleToolId]?.tool_xml === 'string'
        ? bundle.tool_packs[cleanBundleToolId].tool_xml
        : null;

    const sm = bundle.scene_manifest || {};
    const tm = candidateActiveTm || {};
    if (sm.keepout_boxes !== undefined) {
      this.validateKeepoutBoxesPure(sm.keepout_boxes);
    }
    const rawKeepoutBoxes = Array.isArray(sm.keepout_boxes) ? sm.keepout_boxes : [];
    const candidateBaseKeepouts = this.cloneKeepoutBoxes(rawKeepoutBoxes);
    const candidateTemplateId = this.resolveActiveTemplateId(bundle, null);
    const newPolicyKey = this.computePolicyModelKey(bundle, candidateVideoEmbedding?.encoderOnnxRel);

    const candidateInputChannels = new Set<string>();
    const candidateIo: Record<string, boolean | number> = {};
    for (const ioItem of [...(sm.io || []), ...(tm.io || [])]) {
      const name = String(ioItem.name);
      if (ioItem.direction === 'input') candidateInputChannels.add(name);
      candidateIo[name] = 'default' in ioItem ? ioItem.default : false;
    }

    const rawRobotHint =
      bundle.robot ||
      (typeof bundle.mjcf_xml === 'string' && bundle.mjcf_xml.includes('shoulder_pan')
        ? 'so-arm101'
        : 'b601dm');
    const candidateRobotHint =
      rawRobotHint.includes('so101') || rawRobotHint.includes('so-arm101')
        ? 'so-arm101'
        : rawRobotHint;

    const {
      candidateEffectiveMjcfXml,
      candidateWorldXml,
      candidateTemplatePatchedKeepouts,
      candidateAppliedSceneKey,
      matchingCfgScene,
      matchingCustomKeepouts,
    } = this.prepareCandidateSceneXmlAndKeepouts({
      bundle,
      cleanBundleToolId,
      tm,
      candidateToolXml,
      candidateBaseKeepouts,
      candidateTemplateId,
    });

    const mjcfInfo = validateMjcfXml(candidateEffectiveMjcfXml);
    if (typeof bundle.base_xml === 'string' && bundle.base_xml.trim().length > 0) {
      validateMjcfXml(bundle.base_xml);
    }
    if (typeof bundle.scene_world_xml === 'string' && bundle.scene_world_xml.trim().length > 0) {
      validateMjcfXml(bundle.scene_world_xml);
    }
    if (bundle.tool_packs && typeof bundle.tool_packs === 'object') {
      for (const tp of Object.values(bundle.tool_packs)) {
        if (tp && typeof tp.tool_xml === 'string' && tp.tool_xml.trim().length > 0) {
          validateMjcfXml(tp.tool_xml);
        }
      }
    }

    const packPayloads = this.extractBundlePackPayloads(bundle);
    const allowBuiltinSo101 =
      !packPayloads.hasPackPayload &&
      Boolean(bundle.bundle_url) &&
      bundle.robot === 'so-arm101';

    const {
      preparedScene,
      preparedTool,
      sceneWasNew,
      toolWasNew,
      disambigOpts,
    } = await this.prepareCandidatePacksAndDisambig({
      bundle,
      candidateEffectiveMjcfXml,
      candidateWorldXml,
      mjcfInfo,
      packPayloads,
      allowBuiltinSo101,
    });

    // Pure candidate tool & envelope validation (including overflow AABB limits) AFTER pack/STL checks
    // and BEFORE any VFS commit, armdCore.initProfileSync, or MuJoCo model/data load/dispose.
    if (tm && Object.keys(tm).length > 0) {
      this.validateToolManifestForRobot(tm, cleanBundleToolId, candidateRobotHint, candidateToolXml);
    }
    this.validateCandidateToolEnvelope(tm, [], candidateToolXml, cleanBundleToolId, candidateRobotHint);
    this.validateKeepoutBoxesPure(candidateTemplatePatchedKeepouts);

    // Ensure STL meshes, VFS mounts, XML staging, and compiled MJCF succeed atomically BEFORE touching live handles
    const xmlToLoad = this.ensureObjectCollisions(candidateEffectiveMjcfXml);
    const mj = this.mujoco;
    let staged: { txId: string; stagingDir: string; stagedXmlPath: string; stagedXml: string } | null = null;
    let newModel: any = null;
    let newData: any = null;
    let candidateSceneMount: MountedPackRecord | null = null;
    let candidateToolMount: MountedPackRecord | null = null;
    const rollbackNewMounts = () => {
      if (toolWasNew && candidateToolMount) {
        this.rollbackCommittedPack(
          candidateToolMount.kind,
          candidateToolMount.id,
          candidateToolMount.digest,
          candidateToolMount.mountDir
        );
      }
      if (sceneWasNew && candidateSceneMount) {
        this.rollbackCommittedPack(
          candidateSceneMount.kind,
          candidateSceneMount.id,
          candidateSceneMount.digest,
          candidateSceneMount.mountDir
        );
      }
    };

    try {
      if (allowBuiltinSo101) {
        await this.ensureMeshesLoaded(xmlToLoad);
      }
      if (preparedScene) {
        candidateSceneMount = this.commitPreparedPack(preparedScene);
      }
      if (preparedTool) {
        candidateToolMount = this.commitPreparedPack(preparedTool);
      }
      if (packPayloads.hasPackPayload) {
        disambigOpts.sceneMount = candidateSceneMount;
        disambigOpts.toolMount = candidateToolMount;
      }
      staged = this.stageXmlToIsolatedTx(xmlToLoad, disambigOpts);
      newModel = mj.MjModel.loadFromXML(staged.stagedXmlPath);
      newData = new mj.MjData(newModel);
      mj.mj_forward(newModel, newData);

      const keepoutsToInstall =
        candidateTemplatePatchedKeepouts.length > 0 &&
        (matchingCfgScene || matchingCustomKeepouts.length > 0 || rawKeepoutBoxes.length > 0)
          ? this.currentConfig?.keepoutActive === false
            ? []
            : candidateTemplatePatchedKeepouts
          : rawKeepoutBoxes;
      this.applyArmdCoreForCandidateBundle({
        mj,
        newModel,
        bundle,
        tm,
        candidateToolXml,
        cleanBundleToolId,
        keepoutsToInstall,
      });
    } catch (err) {
      this.disposeCandidateScene(mj, staged, newData, newModel);
      rollbackNewMounts();
      throw err;
    }

    const prevTxId = this.lastStagedTxId;
    this.lastStagedTxId = staged.txId;
    this.lastStagedXmlPath = staged.stagedXmlPath;
    this.lastStagedXmlContent = staged.stagedXml;
    this.activeSceneMount = candidateSceneMount;
    this.activeToolMount = candidateToolMount;
    if (prevTxId && prevTxId !== staged.txId) {
      this.removeVfsDirRecursive(mj, `/working/staging/${prevTxId}`);
    }

    // Release previous policy & encoder sessions ONLY after candidate scene, keepouts & envelope succeed
    if (this.policySession && (this.policyModelKey !== newPolicyKey || !bundle.model_onnx_rel)) {
      try {
        await this.policySession.release?.();
      } catch (_) {}
      this.policySession = null;
    }
    if (this.policySessionPromiseKey !== newPolicyKey || !bundle.model_onnx_rel) {
      this.policySessionPromise = null;
      this.policySessionPromiseKey = null;
    }
    if (
      this.encoderSession &&
      (this.policyModelKey !== newPolicyKey || !candidateVideoEmbedding?.encoderOnnxRel)
    ) {
      try {
        await this.encoderSession.release?.();
      } catch (_) {}
      this.encoderSession = null;
    }

    // Dispose old MuJoCo model/data handles ONLY after all candidate checks succeed
    this.disposeSceneHandles();
    this.model = newModel;
    this.data = newData;

    this.lastSeed = seed;
    this.lastResetSeed = seed;
    this.simGeneration++;
    this.currentBundle = bundle;
    if (candidateWorldXml !== null && candidateWorldXml !== bundle.scene_world_xml) {
      this.currentBundle.scene_world_xml = candidateWorldXml;
      if (!this.currentBundle.scene_manifest) {
        this.currentBundle.scene_manifest = {};
      }
      this.currentBundle.scene_manifest.keepout_boxes = candidateTemplatePatchedKeepouts;
    }
    this.activeToolId = cleanBundleToolId;
    this.attachedObject = null;
    this.latched = {};
    this.lastPolicyDebug = null;
    this.activeBlockProgress = null;
    this.rawSceneWorldXml = bundle.scene_world_xml ?? null;
    this.lastAppliedSceneKey = candidateAppliedSceneKey;
    this.lastAppliedChaosKey = null;
    this.isNgSampled = false;
    this.activeJitterOffset = [0, 0];
    this.baseBodyPositions.clear();
    this.policyModelKey = newPolicyKey;
    this.validatedVideoEmbeddingManifest = candidateVideoEmbedding;
    this.embeddingBuffer = candidateVideoEmbedding ? new EmbeddingWindowBuffer(candidateVideoEmbedding) : null;
    this.preprocessConfig = candidatePreprocessConfig;
    this.pendingPreprocessRaw = candidatePreprocessRaw;
    this.verifiedPreprocessSha256 = candidatePreprocessSha;
    this.temporalClipBuffer = [];
    this.nextCameraFrameId = 1;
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

    this.resetScene(seed);

    // Pre-warm ACT ONNX runtime & model in the background (browser worker only)
    // so clicking "Run" does not stall 3-8 s loading ORT WASM + model.onnx.
    if (
      typeof self !== 'undefined' &&
      typeof (globalThis as any).process === 'undefined' &&
      bundle.model_onnx_rel &&
      (bundle.bundle_id === 'template_module_assembly' ||
        bundle.bundle_id === 'level8_assembly' ||
        bundle.bundle_id === 'template_dual_cable' ||
        bundle.bundle_id === 'level9_dual_cable')
    ) {
      const fallbackDir =
        bundle.bundle_id === 'template_dual_cable' || bundle.bundle_id === 'level9_dual_cable'
          ? 'template_dual_cable'
          : 'template_module_assembly';
      void this.ensureOrt()
        .then((ort) => this.ensureActPolicySession(ort, fallbackDir))
        .catch(() => {});
    }
  }

  public async hotSwapTool(toolId: string, preserveRunGen?: number): Promise<void> {
    if (!this.currentBundle || !this.currentBundle.base_xml || !this.armdCore || this.isDualArmBundle(this.currentBundle)) return;
    const cleanToolId = validatePackId(toolId || 'default', 'tool_id');
    if (this.activeToolId === cleanToolId) return;
    const ok = await this.recompileBundleScene(
      cleanToolId,
      this.currentBundle.scene_world_xml,
      this.lastSeed,
      preserveRunGen
    );
    if (!ok) {
      throw new Error(`Failed to hot-swap tool to '${cleanToolId}'`);
    }
  }

  public resetScene(seed = 42, preserveRunGen?: number): void {
    this.lastSeed = seed;
    this.lastResetSeed = seed;
    const m = this.model;
    const d = this.data;
    const ix = this.idx;
    if (!m || !d || !ix) return;

    this.simGeneration++;
    if (
      preserveRunGen === undefined ||
      preserveRunGen !== this.runGeneration ||
      this.activeRunAborted
    ) {
      this.runGeneration++;
      this.activeRunAborted = true;
    }
    this.embeddingBuffer?.clear();
    this.temporalClipBuffer = [];
    this.nextCameraFrameId = 1;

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

    // Re-initialize this.io defaults from scene_manifest and active tool manifest so nothing bleeds across batch runs
    const sm = this.currentBundle?.scene_manifest || {};
    const tm = this.resolveActiveToolManifest(this.currentBundle, this.activeToolId) || {};
    this.io = {};
    for (const ioItem of [...(sm.io || []), ...(tm.io || [])]) {
      this.io[String(ioItem.name)] = 'default' in ioItem ? ioItem.default : false;
    }
    this.clearTransientIo();

    // 1. Reset arm joints to safe non-singular ready pose
    const levelId = this.currentBundle?.scene_id || '';
    let q0: number[];
    if (ix.isDualArm) {
      const hasHarness = this.findId(this.mujoco.mjtObj.mjOBJ_BODY.value, 'socket_body') >= 0;
      q0 = (hasHarness ? DUAL_HARNESS_READY_Q : DUAL_ARM_READY_Q).slice();
      for (let i = 0; i < ix.dof; i++) {
        const qVal = q0[i] ?? 0;
        const isGrip = i === 6 || i === 13;
        d.qpos[ix.qposAdr[i]] = isGrip ? qVal * ix.toolScale : qVal;
        d.qvel[ix.dofAdr[i]] = 0;
      }
      for (const rName of ['L_thin_jaw_right', 'R_thin_jaw_right']) {
        const rJid = this.findId(this.mujoco.mjtObj.mjOBJ_JOINT.value, rName);
        if (rJid >= 0) {
          const lVal = rName.startsWith('L_') ? d.qpos[ix.qposAdr[6]] : d.qpos[ix.qposAdr[13]];
          d.qpos[m.jnt_qposadr[rJid]] = lVal;
          d.qvel[m.jnt_dofadr[rJid]] = 0;
        }
      }
      let cSeed = (Math.abs(Math.floor(seed || 0)) * 104729 + 37) >>> 0;
      const nextRand = (): number => {
        cSeed = (Math.imul(cSeed, 1664525) + 1013904223) >>> 0;
        return cSeed / 4294967296;
      };
      const uniform = (lo: number, hi: number): number => lo + nextRand() * (hi - lo);
      if (hasHarness) {
        // Exact match to env_dual.py _init_harness_pose() zero-mean S-curve curl randomization
        const baseSagL = [0.55, 0.25, -0.38, -0.42, 0.0, 0.0, 0.0, 0.0];
        const baseSagR = [-0.55, -0.25, 0.38, 0.42, 0.0, 0.0, 0.0, 0.0];
        const sPat = [0.88, 0.0, -1.08, -1.08, 0.0, 0.0, 1.08, 1.08];
        const sEnd = -0.88;
        const setJnt = (name: string, val: number) => {
          const jid = this.findId(this.mujoco.mjtObj.mjOBJ_JOINT.value, name);
          if (jid >= 0) {
            d.qpos[m.jnt_qposadr[jid]] = val;
            d.qvel[m.jnt_dofadr[jid]] = 0;
          }
        };
        const curlL = uniform(0.92, 1.08);
        const xBiasL = uniform(-0.075, 0.075);
        const yawJitL = uniform(-0.22, 0.22);
        for (let seg = 0; seg < 8; seg++) {
          setJnt(`left_cable_jx_${seg}`, baseSagL[seg] + uniform(-0.03, 0.03));
          setJnt(`left_cable_jz_${seg}`, curlL * sPat[seg] + (seg === 0 ? xBiasL : 0.0) + uniform(-0.015, 0.015));
        }
        setJnt('socket_jz', curlL * sEnd + yawJitL);
        setJnt('socket_jx', 0.0);

        const curlR = uniform(0.92, 1.08);
        const xBiasR = uniform(-0.075, 0.075);
        const yawJitR = uniform(-0.22, 0.22);
        for (let seg = 0; seg < 8; seg++) {
          setJnt(`right_cable_jx_${seg}`, baseSagR[seg] + uniform(-0.03, 0.03));
          setJnt(`right_cable_jz_${seg}`, curlR * sPat[seg] + (seg === 0 ? xBiasR : 0.0) + uniform(-0.015, 0.015));
        }
        setJnt('plug_jz', curlR * sEnd + yawJitR);
        setJnt('plug_jx', 0.0);
      } else {
        const baseBend = uniform(-0.030, 0.030);
        for (let seg = 0; seg < 12; seg++) {
          const jid = this.findId(this.mujoco.mjtObj.mjOBJ_JOINT.value, `cable_jz_${seg}`);
          if (jid >= 0) {
            d.qpos[m.jnt_qposadr[jid]] = baseBend + uniform(-0.020, 0.020);
            d.qvel[m.jnt_dofadr[jid]] = 0;
          }
        }
      }
      // Settle flexible harness onto catch mat / chassis while holding scan pose
      this.mujoco.mj_forward(m, d);
      const holdQ = this.readMotorPositions();
      const settleCycles = hasHarness ? 18 : 10;
      for (let settle = 0; settle < settleCycles * 25; settle++) {
        this.applyMotors(holdQ);
        this.mujoco.mj_step(m, d);
      }
      this.io.clip1_led = false;
      this.io.clip2_led = false;
      for (const ledName of ['clip1_led', 'clip2_led']) {
        const ledGid = this.findId(this.mujoco.mjtObj.mjOBJ_GEOM.value, ledName);
        if (ledGid >= 0 && m.geom_rgba) {
          m.geom_rgba[ledGid * 4] = 0.85;
          m.geom_rgba[ledGid * 4 + 1] = 0.2;
          m.geom_rgba[ledGid * 4 + 2] = 0.2;
          m.geom_rgba[ledGid * 4 + 3] = 1.0;
        }
      }
    } else {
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
        } else if (levelId === 'module_assembly' && (obj.name === 'lower_shell' || obj.name === 'joint_bracket')) {
          // Match collect_demos.py randomize_contoured_shells: both sensor-pod halves randomized XY (+/-8mm) + yaw (+/-12deg)
          const isLower = obj.name === 'lower_shell';
          px = (isLower ? 0.235 : 0.285) + (rng() * 2 - 1) * 0.008;
          py = (isLower ? -0.066 : -0.132) + (rng() * 2 - 1) * 0.008;
          const yaw = (rng() * 2 - 1) * ((12 * Math.PI) / 180);
          d.qpos[obj.qadr] = px;
          d.qpos[obj.qadr + 1] = py;
          d.qpos[obj.qadr + 2] = obj.defaultPos[2];
          d.qpos[obj.qadr + 3] = Math.cos(0.5 * yaw);
          d.qpos[obj.qadr + 4] = 0;
          d.qpos[obj.qadr + 5] = 0;
          d.qpos[obj.qadr + 6] = Math.sin(0.5 * yaw);
          for (let k = 0; k < 6; k++) d.qvel[obj.dadr + k] = 0;
          continue;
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
    if (this.activeTemplateId && !ix.isDualArm) {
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
      const guardRes = this.armdCore.resetGuardsSync();
      if (!guardRes?.ok) {
        throw new Error(guardRes?.message || guardRes?.code || 'GUARD_RESET_FAILED');
      }
    }
  }

  public async setConfig(config: JobRunConfig, preserveRunGen?: number): Promise<void> {
    const nextTemplateId = this.resolveActiveTemplateId(this.currentBundle, config);
    if (config.toolId && config.toolId !== this.activeToolId && this.currentBundle?.base_xml) {
      validatePackId(config.toolId, 'tool_id');
    }
    if (config.customKeepoutBoxes !== undefined) {
      this.validateKeepoutBoxesPure(config.customKeepoutBoxes);
    }
    const customKeepouts = config.customKeepoutBoxes ?? [];
    const normScene = nextTemplateId
      ? normalizeSandboxSceneForTemplate(
          nextTemplateId,
          config.sandboxScene ?? defaultSandboxSceneForTemplate(nextTemplateId)
        )
      : null;
    if (nextTemplateId && normScene && this.rawSceneWorldXml) {
      const patchedPreview = patchSceneWorldXmlAndKeepouts(
        this.rawSceneWorldXml,
        this.baseKeepouts,
        nextTemplateId,
        normScene,
        customKeepouts
      );
      this.validateKeepoutBoxesPure(patchedPreview.keepouts);
    } else if (this.currentBundle?.scene_manifest?.keepout_boxes || customKeepouts.length) {
      this.validateKeepoutBoxesPure(this.getEffectiveKeepouts(config));
    }

    const prevConfig = this.currentConfig;
    const prevTemplateId = this.activeTemplateId;
    const prevToolId = this.activeToolId;
    this.currentConfig = config;
    this.activeTemplateId = nextTemplateId;

    try {
      const isDual = this.isDualArmBundle(this.currentBundle);
      if (!isDual && config.toolId && config.toolId !== this.activeToolId && this.currentBundle?.base_xml) {
        await this.hotSwapTool(config.toolId, preserveRunGen);
      }
      if (!isDual && this.activeTemplateId && normScene) {
        await this.ensureSandboxSceneComposed(
          this.activeTemplateId,
          normScene,
          customKeepouts,
          preserveRunGen
        );
        const expectedChaosKey = `${this.lastResetSeed}|${normScene.jitterMm}|${normScene.ngRatePct}`;
        if (this.lastAppliedChaosKey !== expectedChaosKey) {
          this.resetScene(this.lastResetSeed, preserveRunGen);
        }
      }
      if (this.armdCore && (this.currentBundle?.scene_manifest?.keepout_boxes || customKeepouts.length)) {
        this.installKeepoutsOrThrow(config.keepoutActive ? this.getEffectiveKeepouts(config) : []);
      }
    } catch (err) {
      this.currentConfig = prevConfig;
      this.activeTemplateId = prevTemplateId;
      if (this.activeToolId !== prevToolId && this.currentBundle?.base_xml && this.armdCore) {
        await this.recompileBundleScene(
          prevToolId,
          this.currentBundle.scene_world_xml,
          this.lastSeed
        ).catch(() => {});
      }
      throw err;
    }
  }

  public setIo(channel: string, value: boolean | number): void {
    if (this.inputChannels.has(channel)) {
      throw new Error('IO_READONLY');
    }
    this.io[channel] = value;
    this.stepIo();
  }

  public getTcpPosition(): [number, number, number] {
    if (this.tcpSiteId >= 0 && this.data) {
      return [
        Number(this.data.site_xpos[this.tcpSiteId * 3]),
        Number(this.data.site_xpos[this.tcpSiteId * 3 + 1]),
        Number(this.data.site_xpos[this.tcpSiteId * 3 + 2]),
      ];
    }
    return [0, 0, 0];
  }

  public async agentMoveTo(
    params: {
      xyz: [number, number, number];
      rpy?: [number, number, number];
      speedScale?: number;
      linearSpeedMps?: number;
    },
    onProgress?: (snap: SimSnapshot) => void
  ): Promise<{ ok: true; tcp: [number, number, number]; positions: number[]; io: Record<string, boolean | number> }> {
    const cfg: JobRunConfig = {
      ...(this.currentConfig ?? { toolId: this.activeToolId, speedScale: 0.35, linearSpeedMps: 0.05, keepoutActive: true }),
      ...(typeof params.speedScale === 'number' ? { speedScale: params.speedScale } : {}),
      ...(typeof params.linearSpeedMps === 'number' ? { linearSpeedMps: params.linearSpeedMps } : {}),
    };
    this.activeRunAborted = false;
    await this.executeCartesianMove(params.xyz, cfg, onProgress, false, params.rpy);
    onProgress?.(this.getSnapshot());
    return {
      ok: true,
      tcp: this.getTcpPosition(),
      positions: this.readMotorPositions(),
      io: { ...this.io },
    };
  }

  public async agentMoveJoints(
    params: { positions: number[]; speedScale?: number },
    onProgress?: (snap: SimSnapshot) => void
  ): Promise<{ ok: true; tcp: [number, number, number]; positions: number[]; io: Record<string, boolean | number> }> {
    this.activeRunAborted = false;
    const speed = typeof params.speedScale === 'number' ? Math.max(0.1, Math.min(1.0, params.speedScale)) : 0.35;
    await this.executeMoveJoints(params.positions, speed, onProgress, false);
    onProgress?.(this.getSnapshot());
    return {
      ok: true,
      tcp: this.getTcpPosition(),
      positions: this.readMotorPositions(),
      io: { ...this.io },
    };
  }

  public async agentGripper(
    params: { fraction: number },
    onProgress?: (snap: SimSnapshot) => void
  ): Promise<{ ok: true; fraction: number; positions: number[]; holding: string[] }> {
    this.activeRunAborted = false;
    const frac = Math.max(0, Math.min(1, Number(params.fraction)));
    await this.executeGripperAction(frac, 0.35, onProgress, false);
    onProgress?.(this.getSnapshot());
    return {
      ok: true,
      fraction: frac,
      positions: this.readMotorPositions(),
      holding: Array.from(this.graspedByContacts()),
    };
  }

  public agentDetect(params?: { label?: string }): {
    ok: true;
    objects: Array<{ name: string; label: string; pos: [number, number, number]; quat: [number, number, number, number] }>;
    tcp: [number, number, number];
    positions: number[];
    io: Record<string, boolean | number>;
  } {
    const filter = typeof params?.label === 'string' && params.label.trim() ? params.label.trim().toLowerCase() : null;
    const objects = this.objects
      .map((o) => {
        const p = this.data
          ? ([
              Number(this.data.xpos[o.bid * 3]),
              Number(this.data.xpos[o.bid * 3 + 1]),
              Number(this.data.xpos[o.bid * 3 + 2]),
            ] as [number, number, number])
          : ([0, 0, 0] as [number, number, number]);
        const q = this.data
          ? ([
              Number(this.data.xquat[o.bid * 4]),
              Number(this.data.xquat[o.bid * 4 + 1]),
              Number(this.data.xquat[o.bid * 4 + 2]),
              Number(this.data.xquat[o.bid * 4 + 3]),
            ] as [number, number, number, number])
          : ([1, 0, 0, 0] as [number, number, number, number]);
        return { name: o.name, label: o.name, pos: p, quat: q };
      })
      .filter((o) => !filter || o.label.toLowerCase().includes(filter) || o.name.toLowerCase().includes(filter));
    return {
      ok: true,
      objects,
      tcp: this.getTcpPosition(),
      positions: this.readMotorPositions(),
      io: { ...this.io },
    };
  }

  public async agentExecuteSteps(
    params: { steps: Array<Record<string, any>> },
    onProgress?: (snap: SimSnapshot) => void
  ): Promise<{
    ok: boolean;
    completed: number;
    results: Array<Record<string, unknown>>;
    tcp: [number, number, number];
    positions: number[];
    io: Record<string, boolean | number>;
    error?: { stepIndex: number; message: string };
  }> {
    const steps = Array.isArray(params?.steps) ? params.steps : [];
    const results: Array<Record<string, unknown>> = [];
    for (let i = 0; i < steps.length; i++) {
      const s = steps[i] || {};
      const op = String(s.op || '');
      try {
        if (op === 'moveTo') {
          results.push(await this.agentMoveTo(s as any, onProgress));
        } else if (op === 'moveJoints') {
          results.push(await this.agentMoveJoints(s as any, onProgress));
        } else if (op === 'gripper') {
          results.push(await this.agentGripper(s as any, onProgress));
        } else if (op === 'setIo') {
          this.setIo(String(s.channel), s.value);
          results.push({ ok: true, channel: s.channel, value: s.value, io: { ...this.io } });
        } else if (op === 'wait') {
          const sec = Math.max(0.02, Math.min(10, Number(s.seconds ?? 0.25)));
          await this.simulateDwell(sec, false, onProgress);
          results.push({ ok: true, waited_s: sec });
        } else {
          throw new Error(`Unsupported step op '${op}'`);
        }
      } catch (err: any) {
        return {
          ok: false,
          completed: i,
          results,
          tcp: this.getTcpPosition(),
          positions: this.readMotorPositions(),
          io: { ...this.io },
          error: { stepIndex: i, message: err?.message || String(err) },
        };
      }
    }
    return {
      ok: true,
      completed: steps.length,
      results,
      tcp: this.getTcpPosition(),
      positions: this.readMotorPositions(),
      io: { ...this.io },
    };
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

    const myRunGen = ++this.runGeneration;
    this.activeRunAborted = false;

    await this.setConfig(config, myRunGen);
    if (this.activeRunAborted || this.runGeneration !== myRunGen) {
      result.code = 'PLAN_STALE';
      return result;
    }
    const currentGen = this.simGeneration;

    this.io.keepout_active = Boolean(config.keepoutActive);
    this.clearTransientIo();
    this.latched = {};

    if (this.activeRunAborted || this.simGeneration !== currentGen || this.runGeneration !== myRunGen) {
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
      const isSo101 = this.idx?.robot === 'so-arm101';
      const homePos = isSo101
        ? [0.0, 0.0, 0.0, 0.0, 0.0, 0.0]
        : [0.0, 0.0, 0.0, 0.0, 0.0, 1.5708, 0.0];

      const isCampaignLevel = /^level\d/i.test(programId);
      const isSandbox = !isCampaignLevel && (programId.startsWith('template_') || Boolean(config.sandboxWorkflow));
      const wf = isSandbox ? config.sandboxWorkflow : undefined;
      const stationMode = wf?.stationMode ?? 'default_process';
      const routeMode = wf?.routeMode ?? 'standard_place';

      if (!isCampaignLevel && (this.activeTemplateId as string) === 'template_dual_cable') {
        return await this.executeDualCableRouting(
          config,
          vision,
          result,
          programId,
          startSimTime,
          startTimeMs,
          onProgress,
          fastForward,
          true
        );
      }

      if (!isCampaignLevel && this.activeTemplateId === 'template_module_assembly') {
        return await this.executeModuleAssembly(
          config,
          vision,
          result,
          programId,
          startSimTime,
          startTimeMs,
          onProgress,
          fastForward,
          true
        );
      }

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
          q0_motor: this.positions.slice(0, this.idx!.dof),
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
        } else if (this.validatedVideoEmbeddingManifest && this.embeddingBuffer) {
          // Mode 3b: video_embedding closed-loop joint-space policy execution
          this.io.recamera_scan = true;
          this.io.servo_tracking = true;
          if (onProgress) onProgress(this.getSnapshot());

          const manifest = this.validatedVideoEmbeddingManifest;
          const hasLocalEncoder = Boolean(this.encoderSession || manifest.encoderOnnxRel);
          const temporalFrames = this.preprocessConfig?.temporalFrames ?? 1;
          // P-R2-5: Warmup budget >= max(historyLen, temporalFrames) + 2
          const maxSteps = Math.max(
            Math.max(manifest.historyLen, temporalFrames) + 2,
            manifest.historyLen + temporalFrames + 2
          );

          let executedJointStep = false;
          for (let stepIdx = 0; stepIdx < maxSteps; stepIdx++) {
            let framePayload: { frame: Uint8Array; width: number; height: number } | undefined;
            if (!hasLocalEncoder && this.embeddingBuffer.isReady()) {
              // P-R2-4: Skip requestCameraFrameWithMeta when injected embedding window is ready and no local encoder exists
              framePayload = undefined;
            } else if (hasLocalEncoder) {
              // P-R2-7 & P-R2-8: Always capture fresh frame when local encoder exists; fail with CAMERA_FRAME_TIMEOUT on timeout/null
              const camRes = await this.requestCameraFrameWithMeta();
              if (!camRes) {
                this.io.recamera_scan = false;
                this.io.servo_tracking = false;
                result.code = 'TIMEOUT';
                result.message = 'CAMERA_FRAME_TIMEOUT: Timed out waiting for camera frame for video_embedding encoder.';
                return this.finalizeResult(result, startSimTime, startTimeMs, programId);
              }
              framePayload = camRes;
            }

            const stepRes = await this.runVideoEmbeddingPolicyStep({
              ...(framePayload ?? {}),
              applyJointAction: true,
            });
            if (stepRes.status === 'warming_up') {
              if (onProgress) onProgress(this.getSnapshot());
              if (!fastForward) await new Promise((r) => setTimeout(r, 10));
              continue;
            }
            executedJointStep = true;
            if (onProgress) onProgress(this.getSnapshot());
            if (!fastForward) await new Promise((r) => setTimeout(r, 10));
          }
          this.io.recamera_scan = false;
          this.io.servo_tracking = false;
          if (!executedJointStep) {
            result.code = 'NOT_HOLDING';
            result.message = 'video_embedding policy remained in warming_up without completing a joint step.';
            return this.finalizeResult(result, startSimTime, startTimeMs, programId);
          }

          result.stagesCompleted.policy_joint_step = true;
          // P-R2-9: Evaluate actual task/goal completion rather than marking task_completed solely on joint execution
          let goalReached = Boolean(this.io.task_completed);
          if (pcbObj && this.data) {
            const px = this.data.xpos[pcbObj.bid * 3];
            const py = this.data.xpos[pcbObj.bid * 3 + 1];
            goalReached = Math.hypot(px - 0.23, py - 0.15) <= 0.065;
          }
          result.stagesCompleted.task_completed = goalReached;
          result.success = goalReached;
          if (!goalReached) {
            result.code = 'NOT_HOLDING';
            result.message = 'video_embedding joint-space policy steps executed, but task goal was not completed.';
          }
          return this.finalizeResult(result, startSimTime, startTimeMs, programId);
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
          const archQ = this.positions.slice(0, this.idx!.dof);
          archQ[1] = Math.max(-1.7, archQ[1] - 0.18);
          archQ[2] = Math.min(1.65, archQ[2] + 0.12);
          archQ[this.idx!.dof - 1] = -0.17;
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
          const panQuarQ = this.positions.slice(0, this.idx!.dof);
          panQuarQ[0] = -0.68;
          panQuarQ[this.idx!.dof - 1] = -0.17;
          await this.executeMoveJoints(panQuarQ, config.speedScale, onProgress, fastForward);
          try {
            await this.executeCartesianMove([0.16, 0.14, 0.045], config, onProgress, fastForward);
          } catch (_) {
            const lowerQ = this.positions.slice(0, this.idx!.dof);
            lowerQ[1] += 0.05;
            lowerQ[this.idx!.dof - 1] = -0.17;
            await this.executeMoveJoints(lowerQ, config.speedScale, onProgress, fastForward);
          }
          await this.executeGripperAction(0.75, 0.35, onProgress, fastForward);
          this.io.routed_ng_quarantine = 1;
          this.stepIo();
          await this.simulateDwell(0.25, fastForward);
          try {
            await this.executeCartesianMove([0.16, 0.14, 0.09], config, onProgress, fastForward);
          } catch (_) {
            const liftQ = this.positions.slice(0, this.idx!.dof);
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
        const panQ = this.positions.slice(0, this.idx!.dof);
        panQ[0] = -0.415;
        panQ[this.idx!.dof - 1] = -0.17;
        await this.executeMoveJoints(panQ, config.speedScale, onProgress, fastForward);

        // 8. Lower slightly over bin, open gripper, retract, check placement
        try {
          await this.executeCartesianMove([0.22, 0.08, 0.045], config, onProgress, fastForward);
        } catch (_) {
          const lowerQ = this.positions.slice(0, this.idx!.dof);
          lowerQ[1] += 0.05;
          lowerQ[this.idx!.dof - 1] = -0.17;
          await this.executeMoveJoints(lowerQ, config.speedScale, onProgress, fastForward);
        }

        await this.executeGripperAction(0.75, 0.35, onProgress, fastForward);
        await this.simulateDwell(0.25, fastForward);

        try {
          await this.executeCartesianMove([0.22, 0.08, Math.max(0.09, archViaZ)], config, onProgress, fastForward);
        } catch (_) {
          const liftQ = this.positions.slice(0, this.idx!.dof);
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
      } else if (
        programId === 'level9_dual_cable' ||
        programId === 'template_dual_cable' ||
        programId.includes('dual_cable')
      ) {
        return await this.executeDualCableRouting(
          config,
          vision,
          result,
          programId,
          startSimTime,
          startTimeMs,
          onProgress,
          fastForward,
          !isCampaignLevel
        );
      } else if (programId === 'level8_assembly' || programId.includes('assembly')) {
        return await this.executeModuleAssembly(
          config,
          vision,
          result,
          programId,
          startSimTime,
          startTimeMs,
          onProgress,
          fastForward,
          false
        );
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
          ? (this.lastCollidedObsGeom || 'shuttle_arm')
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
        obsGeom === 'shuttle_housing' ||
        msg === 'COLLISION_SHUTTLE' ||
        this.io.shuttle_crash === 1
      ) {
        result.failureVisual = makeCollisionImpact({
          focusMj: [tcp[0], tcp[1], tcp[2]],
          obstacleGeom: obsGeom || 'shuttle_arm',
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
      let triggeredHold = false;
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
          await this.executeCartesianMove(
            [corridorX, corridorY[2], viaZ],
            config,
            onProgress,
            fastForward,
            rpy
          );
        } catch (err: any) {
          if (String(err?.message || '') === 'SHUTTLE_GUARD_HOLD') {
            triggeredHold = true;
          } else {
            throw err;
          }
        }

        if (!triggeredHold) {
          this.setShuttleSlide(0);
          return false;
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

        await this.executeCartesianMove(
          [corridorX, corridorY[2], viaZ],
          config,
          onProgress,
          fastForward,
          rpy
        );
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
    let lastDetectFailed = false;

    const hasNgPlaceBlock = blocks.some(
      (b) => (b.kind === 'place' && b.target === 'ng_bin') || b.kind === 'branch_ng'
    );
    const hasPrimaryPlaceBlock = blocks.some(
      (b) => (b.kind === 'place' && (b.target === 'primary' || b.target === 'tray' || !b.target)) || b.kind === 'branch_ng'
    );

    const performMoveToNamedPose = async (
      rawPose: string,
      speedScaleVal?: number
    ): Promise<string> => {
      const poseName = resolveSandboxPoseName(rawPose, 'scan');
      const clampedSpeed = clampFirstRunMoveSpeed(speedScaleVal, config.speedScale ?? 0.3);
      const moveCfg: JobRunConfig = { ...config, speedScale: clampedSpeed };
      const taught = config.taughtPoses?.[poseName] ?? config.taughtPoses?.[rawPose];
      const dof = this.idx?.dof ?? 6;
      if (
        Array.isArray(taught) &&
        taught.length >= dof - 1 &&
        taught.every((v) => typeof v === 'number' && Number.isFinite(v))
      ) {
        await this.executeMoveJoints(taught, clampedSpeed, onProgress, fastForward);
      } else if (poseName === 'home') {
        const homeQ =
          this.idx?.robot === 'so-arm101'
            ? [0, 0, 0, 0, 0, 0]
            : [0, 0, 0, 0, 0, 1.5708, 0];
        await this.executeMoveJoints(homeQ, clampedSpeed, onProgress, fastForward);
        currentXY = [0.22, 0.0];
      } else if (poseName === 'scan') {
        if (templateId === 'template_so101_pick') {
          await this.executeMoveJoints(
            [0.25, -1.05, 0.75, 1.62, Math.PI / 2, 0.5],
            clampedSpeed,
            onProgress,
            fastForward
          );
        } else {
          const moveRpy =
            templateId === 'template_coffee'
              ? ([0, 0.16, 0.35] as [number, number, number])
              : topRpy;
          await this.executeCartesianMove(
            [nominalPickXY[0], nominalPickXY[1], Math.max(lastViaZ, 0.14)],
            moveCfg,
            onProgress,
            fastForward,
            moveRpy
          );
        }
        currentXY = [...nominalPickXY];
      } else if (poseName === 'pick_target') {
        const moveRpy =
          templateId === 'template_coffee'
            ? ([0, 0.16, 0.35] as [number, number, number])
            : topRpy;
        await this.executeCartesianMove(
          [nominalPickXY[0], nominalPickXY[1], Math.max(lastViaZ, 0.09)],
          moveCfg,
          onProgress,
          fastForward,
          moveRpy
        );
        currentXY = [...nominalPickXY];
      } else if (poseName === 'bin_ng') {
        const ngDest: [number, number] = [0.16, 0.14];
        const moveRpy =
          templateId === 'template_coffee'
            ? ([0, 0.25, 1.1] as [number, number, number])
            : topRpy;
        if (templateId === 'template_so101_pick' && this.idx) {
          const panQ = this.positions.slice(0, this.idx.dof);
          panQ[0] = -0.68;
          panQ[this.idx.dof - 1] = -0.17;
          await this.executeMoveJoints(panQ, clampedSpeed, onProgress, fastForward);
        } else {
          await this.executeCartesianMove(
            [ngDest[0], ngDest[1], Math.max(lastViaZ, 0.09)],
            moveCfg,
            onProgress,
            fastForward,
            moveRpy
          );
        }
        currentXY = ngDest;
      } else if (poseName === 'primary' || poseName === 'tray') {
        const okDest: [number, number] =
          templateId === 'template_pcb'
            ? [0.26, 0.14]
            : templateId === 'template_coffee'
              ? [0.255, -0.14]
              : templateId === 'template_so101_pick'
                ? [0.22, 0.08]
                : [0.25, 0.0];
        const moveRpy =
          templateId === 'template_coffee'
            ? ([0, 0.16, 0.35] as [number, number, number])
            : topRpy;
        if (templateId === 'template_so101_pick' && this.idx) {
          const panQ = this.positions.slice(0, this.idx.dof);
          panQ[0] = -0.415;
          panQ[this.idx.dof - 1] = -0.17;
          await this.executeMoveJoints(panQ, clampedSpeed, onProgress, fastForward);
        } else {
          await this.executeCartesianMove(
            [okDest[0], okDest[1], Math.max(lastViaZ, 0.09)],
            moveCfg,
            onProgress,
            fastForward,
            moveRpy
          );
        }
        currentXY = okDest;
      } else {
        const hoverDest: [number, number] = [0.22, 0.0];
        const moveRpy =
          templateId === 'template_coffee'
            ? ([0, 0.16, 0.35] as [number, number, number])
            : topRpy;
        await this.executeCartesianMove(
          [hoverDest[0], hoverDest[1], Math.max(lastViaZ, 0.11)],
          moveCfg,
          onProgress,
          fastForward,
          moveRpy
        );
        currentXY = hoverDest;
      }
      result.stagesCompleted[`move_pose_${poseName}`] = true;
      this.io[`pose_${poseName}`] = 1;
      this.stepIo();
      return poseName;
    };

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

        const isDetectFailRecoveryBlock =
          block.kind === 'branch_ng' && (block.condition ?? 'ng') === 'detect_fail';
        if (lastDetectFailed && block.kind !== 'detect' && !isDetectFailRecoveryBlock) {
          if (block.kind === 'pick') {
            workpiecePicked = false;
            result.stagesCompleted.pick_skipped_detect_fail = true;
          } else {
            result.stagesCompleted[`${block.kind}_skipped_detect_fail`] = true;
          }
          continue;
        }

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
            const hasDownstreamDetectFailBranch = blocks
              .slice(idx + 1)
              .some((b) => b.kind === 'branch_ng' && b.condition === 'detect_fail');
            if (visionMode === 'fixed') {
              detectedPickXY = [...nominalPickXY];
              lastDetectFailed = false;
              this.io.recamera_scan = false;
              this.io.servo_tracking = false;
            } else {
              if (templateId === 'template_so101_pick') {
                // Aim wrist-mounted hand_cam over the pick workspace without clipping any divider wall
                if (scene.dividerHeightMm > 0) {
                  await this.executeMoveJoints(
                    [0.0, -1.25, 0.7, 1.25, Math.PI / 2, 0.5],
                    Math.min(0.5, config.speedScale || 0.35),
                    onProgress,
                    fastForward
                  );
                  await this.executeMoveJoints(
                    [0.25, -1.25, 0.7, 1.25, Math.PI / 2, 0.5],
                    Math.min(0.5, config.speedScale || 0.35),
                    onProgress,
                    fastForward
                  );
                }
                await this.executeMoveJoints(
                  [0.25, -1.05, 0.75, 1.62, Math.PI / 2, 0.5],
                  Math.min(0.5, config.speedScale || 0.35),
                  onProgress,
                  fastForward
                );
              }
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
                if (hasDownstreamDetectFailBranch) {
                  lastDetectFailed = true;
                  continue;
                }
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

              lastDetectFailed = false;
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
            const hasDownstreamNotHoldingBranch = blocks
              .slice(idx + 1)
              .some((b) => b.kind === 'branch_ng' && b.condition === 'not_holding');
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
              if (hasDownstreamNotHoldingBranch) {
                workpiecePicked = false;
                currentXY = [detectedPickXY[0], detectedPickXY[1]];
                continue;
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
                if (hasDownstreamNotHoldingBranch) {
                  workpiecePicked = false;
                  currentXY = [pickX, pickY];
                  continue;
                }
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
                if (hasDownstreamNotHoldingBranch) {
                  workpiecePicked = false;
                  currentXY = [pickX, pickY];
                  continue;
                }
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
                if (hasDownstreamNotHoldingBranch) {
                  workpiecePicked = false;
                  currentXY = [pickX, pickY];
                  continue;
                }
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
                if (hasDownstreamNotHoldingBranch) {
                  workpiecePicked = false;
                  currentXY = [pickX, pickY];
                  continue;
                }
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
                if (hasDownstreamNotHoldingBranch) {
                  workpiecePicked = false;
                  currentXY = [pickX, pickY];
                  continue;
                }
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
                const archQ = this.positions.slice(0, this.idx!.dof);
                archQ[1] = Math.max(-1.68, archQ[1] - 0.48);
                archQ[2] = Math.max(-1.55, archQ[2] - 0.25);
                archQ[3] = Math.min(1.58, archQ[3] + 0.32);
                archQ[this.idx!.dof - 1] = -0.17;
                await this.executeMoveJoints(archQ, config.speedScale, onProgress, fastForward);
                const midPanQ = this.positions.slice(0, this.idx!.dof);
                midPanQ[0] = -0.25;
                midPanQ[this.idx!.dof - 1] = -0.17;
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
                  const archQ = this.positions.slice(0, this.idx!.dof);
                  archQ[1] = Math.max(-1.7, archQ[1] - 0.18);
                  archQ[2] = Math.min(1.65, archQ[2] + 0.12);
                  archQ[this.idx!.dof - 1] = -0.17;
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
          } else if (block.kind === 'place' || block.kind === 'branch_ng') {
            const partIsNg = Boolean(this.isNgSampled || this.io.board_ng);
            const currentlyHolding =
              templateId === 'template_pcb'
                ? Boolean(this.attachedObject)
                : templateId === 'template_coffee'
                  ? this.graspedByContacts().has('cup')
                  : templateId === 'template_so101_pick'
                    ? this.graspedByContacts().has('cube')
                    : Boolean(workpiecePicked);

            let useNgBin = false;
            let activeMoveCfg = config;
            let branchPoseChosen: string | null = null;
            let branchIsNg = false;

            if (block.kind === 'place') {
              const target = block.target ?? 'primary';
              if (alreadyPlaced) {
                continue;
              }
              if (target !== 'ng_bin' && partIsNg && (hasNgPlaceBlock || (!hasExplicitBlocks && config.ngSorting))) {
                if (hasNgPlaceBlock) continue;
              }
              if (target === 'ng_bin' && !partIsNg && hasPrimaryPlaceBlock) {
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
              useNgBin =
                target === 'ng_bin' ||
                (!hasExplicitBlocks && Boolean(config.ngSorting) && partIsNg);
            } else if (block.kind === 'branch_ng') {
              const condition = block.condition ?? 'ng';
              const ngPose = resolveSandboxPoseName(block.ng_pose ?? 'bin_ng', 'bin_ng');
              const okPose = resolveSandboxPoseName(block.ok_pose ?? 'primary', 'primary');
              const blkSpeed = clampFirstRunMoveSpeed(block.speed_scale, config.speedScale ?? 0.3);
              activeMoveCfg = { ...config, speedScale: blkSpeed };
              branchIsNg =
                condition === 'not_holding'
                  ? !currentlyHolding
                  : condition === 'detect_fail'
                    ? lastDetectFailed
                    : partIsNg;
              branchPoseChosen = branchIsNg ? ngPose : okPose;
              if (condition === 'detect_fail') {
                lastDetectFailed = false;
              }
              result.stagesCompleted[branchIsNg ? 'branch_ng_taken' : 'branch_ok_taken'] = true;
              result.stagesCompleted[`branch_${branchIsNg ? 'ng' : 'ok'}_${branchPoseChosen}`] = true;
              this.io.branch_ng_taken = branchIsNg ? 1 : 0;
              this.stepIo();

              if (!currentlyHolding || alreadyPlaced) {
                await performMoveToNamedPose(branchPoseChosen, blkSpeed);
                continue;
              }
              useNgBin = branchIsNg || branchPoseChosen === 'bin_ng';
            }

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
                activeMoveCfg,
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
                activeMoveCfg,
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
                await this.executeCartesianMove([0.26, 0.08, placeViaZ], activeMoveCfg, onProgress, fastForward, topRpy);
              }
              await this.executeCartesianMove([destXY[0], destXY[1], placeViaZ], activeMoveCfg, onProgress, fastForward, topRpy);
              await this.executeCartesianMove([destXY[0], destXY[1], 0.03], activeMoveCfg, onProgress, fastForward, topRpy);
              this.io.vacuum = false;
              if (useNgBin) this.io.routed_ng_quarantine = 1;
              this.stepIo();
              await this.executeCartesianMove([destXY[0], destXY[1], placeViaZ], activeMoveCfg, onProgress, fastForward, topRpy);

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
                  await this.executeCartesianMove([wp1[0], wp1[1], returnZ], activeMoveCfg, onProgress, fastForward, wp1Rpy);
                  await this.executeCartesianMove([0.205, corridorY, returnZ], activeMoveCfg, onProgress, fastForward, wp0Rpy);
                } else if (scene.dividerHeightMm > 0 || scene.aoiColumnEnabled) {
                  await this.executeDividerCrossingWithLag(
                    currentXY,
                    0.045,
                    activeMoveCfg,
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
                await this.executeCartesianMove([0.25, hoverY, 0.118], activeMoveCfg, onProgress, fastForward, midRpy);
              }
              await this.executeCartesianMove([destXY[0], destXY[1], Math.max(placeViaZ, 0.105)], activeMoveCfg, onProgress, fastForward, destRpy);
              await this.executeCartesianMove([destXY[0], destXY[1], destZ], activeMoveCfg, onProgress, fastForward, destRpy);
              await this.executeGripperAction(0.85, 0.25, onProgress, fastForward);
              if (useNgBin) this.io.routed_ng_quarantine = 1;
              this.stepIo();
              await this.executeCartesianMove([destXY[0], destXY[1], 0.105], activeMoveCfg, onProgress, fastForward, midRpy);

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
                await this.executeCartesianMove([0.16, 0.14, 0.09], activeMoveCfg, onProgress, fastForward, topRpy);
                await this.executeCartesianMove([0.16, 0.14, 0.03], activeMoveCfg, onProgress, fastForward, topRpy);
                this.io.routed_ng_quarantine = 1;
                this.stepIo();
                await this.executeCartesianMove([0.16, 0.14, 0.09], activeMoveCfg, onProgress, fastForward, topRpy);
              }
              result.stagesCompleted.fastened = true;
            } else {
              // template_so101_pick
              const cubeObj = this.objects.find((o) => o.name === 'cube');
              const panQ = this.positions.slice(0, this.idx!.dof);
              panQ[0] = useNgBin ? -0.68 : -0.415;
              panQ[this.idx!.dof - 1] = -0.17;
              await this.executeMoveJoints(panQ, activeMoveCfg.speedScale, onProgress, fastForward);
              try {
                await this.executeCartesianMove([destXY[0], destXY[1], 0.045], activeMoveCfg, onProgress, fastForward);
              } catch (_) {
                const lowerQ = this.positions.slice(0, this.idx!.dof);
                lowerQ[1] += 0.05;
                lowerQ[this.idx!.dof - 1] = -0.17;
                await this.executeMoveJoints(lowerQ, activeMoveCfg.speedScale, onProgress, fastForward);
              }
              await this.executeGripperAction(0.75, 0.35, onProgress, fastForward);
              if (useNgBin) this.io.routed_ng_quarantine = 1;
              this.stepIo();
              await this.simulateDwell(0.25, fastForward);
              try {
                await this.executeCartesianMove([destXY[0], destXY[1], 0.09], activeMoveCfg, onProgress, fastForward);
              } catch (_) {
                const liftQ = this.positions.slice(0, this.idx!.dof);
                liftQ[1] -= 0.05;
                await this.executeMoveJoints(liftQ, activeMoveCfg.speedScale, onProgress, fastForward);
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
          } else if (block.kind === 'move_pose') {
            await performMoveToNamedPose(block.pose, block.speed_scale);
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
      const camCandidates = ['policy_cam', 'hand_cam', 'wrist'];
      let camId = -1;
      for (const camName of camCandidates) {
        const id = this.findId(this.mujoco.mjtObj.mjOBJ_CAMERA.value, camName);
        if (id >= 0) {
          camId = id;
          break;
        }
      }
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

    if (uTrue < 0 || uTrue > widthPx - 1 || vTrue < 0 || vTrue > heightPx - 1) {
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

    uMeas = clamp(uMeas, 0, widthPx - 1);
    vMeas = clamp(vMeas, 0, heightPx - 1);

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
    delete this.io.act_real_inference;
    delete this.io.act_headless_scripted;
    delete this.io.act_infer_calls;
    delete this.io.act_last_infer_ms;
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
        blocks.find((b): b is BaseSandboxBlock => b.kind === 'via')?.viaZ ??
          config.viaPointZ ??
          0.11,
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

  private inferRgbaDimensions(frame: Uint8Array, explicitW?: number, explicitH?: number): { width: number; height: number } {
    if (
      typeof explicitW === 'number' &&
      Number.isInteger(explicitW) &&
      explicitW >= 1 &&
      typeof explicitH === 'number' &&
      Number.isInteger(explicitH) &&
      explicitH >= 1
    ) {
      return { width: explicitW, height: explicitH };
    }
    if (frame.length >= 4 && frame.length % 4 === 0) {
      const side = Math.round(Math.sqrt(frame.length / 4));
      if (side >= 1 && side * side * 4 === frame.length) {
        return { width: side, height: side };
      }
    }
    throw new PolicyContractError(
      'INVALID_CAMERA_FRAME',
      `Camera frame byte length ${frame.length} requires explicit source width and height.`
    );
  }

  public setDualCameraFrameProvider(
    fn: (() => DualCameraFramePayload | null | Promise<DualCameraFramePayload | null>) | null
  ): void {
    this.dualCameraFrameProvider = fn;
  }

  private isValidDualPayload(
    payload: unknown
  ): payload is DualCameraFramePayload {
    if (!payload || typeof payload !== 'object') return false;
    const df = payload as Partial<DualCameraFramePayload>;
    if (df.kind !== 'dual') return false;
    if (
      typeof df.width !== 'number' ||
      !Number.isInteger(df.width) ||
      df.width <= 0 ||
      typeof df.height !== 'number' ||
      !Number.isInteger(df.height) ||
      df.height <= 0
    ) {
      return false;
    }
    const expectedLen = df.width * df.height * 4;
    return (
      df.left instanceof Uint8Array &&
      df.right instanceof Uint8Array &&
      df.left.length === expectedLen &&
      df.right.length === expectedLen
    );
  }

  private requestCameraFrameWithMeta(): Promise<{
    frame: Uint8Array;
    width: number;
    height: number;
    dualFrame?: DualCameraFramePayload;
  } | null> {
    return new Promise((resolve) => {
      if (typeof self === 'undefined' || typeof (self as any).postMessage !== 'function') {
        resolve(null);
        return;
      }
      const requestId = Math.random().toString(36).substring(2);
      const handler = (e: MessageEvent) => {
        if (e.data?.type === 'cameraFrame' && e.data?.requestId === requestId) {
          self.removeEventListener('message', handler);
          const rawDual =
            e.data.dualFrame?.kind === 'dual'
              ? e.data.dualFrame
              : e.data.frame?.kind === 'dual'
                ? e.data.frame
                : null;
          if (rawDual) {
            if (!this.isValidDualPayload(rawDual)) {
              resolve(null);
              return;
            }
            const concat = new Uint8Array(rawDual.left.length + rawDual.right.length);
            concat.set(rawDual.left, 0);
            concat.set(rawDual.right, rawDual.left.length);
            resolve({
              frame: concat,
              width: rawDual.width,
              height: rawDual.height,
              dualFrame: {
                kind: 'dual',
                width: rawDual.width,
                height: rawDual.height,
                left: rawDual.left,
                right: rawDual.right,
              },
            });
            return;
          }

          if (this.idx?.isDualArm) {
            resolve(null);
            return;
          }
          const frame = e.data.frame || null;
          if (!(frame instanceof Uint8Array)) {
            resolve(null);
            return;
          }
          try {
            const dims = this.inferRgbaDimensions(frame, e.data.width, e.data.height);
            resolve({ frame, width: dims.width, height: dims.height });
          } catch (_) {
            resolve(null);
          }
        }
      };
      self.addEventListener('message', handler);
      (self as any).postMessage({ type: 'requestCameraFrame', requestId });
      setTimeout(() => {
        self.removeEventListener('message', handler);
        resolve(null);
      }, 10000);
    });
  }

  private async requestDualCameraFrames(): Promise<{
    width: number;
    height: number;
    left: Uint8Array;
    right: Uint8Array;
  } | null> {
    if (this.dualCameraFrameProvider) {
      try {
        const provided = await Promise.resolve(this.dualCameraFrameProvider());
        if (!this.isValidDualPayload(provided)) {
          return null;
        }
        return {
          width: provided.width,
          height: provided.height,
          left: provided.left,
          right: provided.right,
        };
      } catch (_) {
        return null;
      }
    }

    const res = await this.requestCameraFrameWithMeta();
    if (!res?.dualFrame || !this.isValidDualPayload(res.dualFrame)) {
      return null;
    }
    return {
      width: res.dualFrame.width,
      height: res.dualFrame.height,
      left: res.dualFrame.left,
      right: res.dualFrame.right,
    };
  }

  private async requestCameraFrameFromMain(): Promise<Uint8Array | null> {
    const res = await this.requestCameraFrameWithMeta();
    return res ? res.frame : null;
  }

  public configureVideoEmbeddingPolicy(
    manifest: unknown,
    preprocessRaw?: unknown
  ): ValidatedVideoEmbeddingManifest {
    const validated = validateVideoEmbeddingManifest(manifest);
    const manifestAny = manifest as Record<string, any>;
    const hasUnhashedInline =
      manifestAny?.vision?.preprocess_config !== undefined ||
      manifestAny?.preprocess_config !== undefined;

    let pendingPreprocessRaw: Uint8Array | string | null = null;
    let parsedPreprocess: VideoEmbeddingPreprocessConfig | null = null;
    if (preprocessRaw !== undefined && preprocessRaw !== null) {
      if (preprocessRaw instanceof Uint8Array || typeof preprocessRaw === 'string') {
        pendingPreprocessRaw = preprocessRaw;
        const jsonStr = typeof preprocessRaw === 'string' ? preprocessRaw : dec.decode(preprocessRaw);
        parsedPreprocess = parsePreprocessConfig(JSON.parse(jsonStr));
      } else {
        throw new PolicyContractError(
          'PREPROCESS_CONFIG_UNVERIFIED',
          'Unhashed inline preprocess_config object is forbidden; pass raw JSON string or Uint8Array matching preprocess_config_sha256.'
        );
      }
    } else if (hasUnhashedInline) {
      throw new PolicyContractError(
        'PREPROCESS_CONFIG_UNVERIFIED',
        'Unhashed inline preprocess_config in manifest is forbidden; pass verified bytes matching preprocess_config_sha256.'
      );
    }

    this.validatedVideoEmbeddingManifest = validated;
    this.embeddingBuffer = new EmbeddingWindowBuffer(validated);
    this.preprocessConfig = parsedPreprocess;
    this.pendingPreprocessRaw = pendingPreprocessRaw;
    this.verifiedPreprocessSha256 = null;
    this.temporalClipBuffer = [];
    this.nextCameraFrameId = 1;
    return validated;
  }

  public getEmbeddingBuffer(): EmbeddingWindowBuffer | null {
    return this.embeddingBuffer;
  }

  public getValidatedVideoEmbeddingManifest(): ValidatedVideoEmbeddingManifest | null {
    return this.validatedVideoEmbeddingManifest;
  }

  public getNextCameraFrameId(): number {
    return this.nextCameraFrameId;
  }

  public injectEmbedding(input: EmbeddingFrameInput): EmbeddingBufferSnapshot {
    if (!this.embeddingBuffer || !this.validatedVideoEmbeddingManifest) {
      throw new PolicyContractError(
        'POLICY_NOT_CONFIGURED',
        'Cannot inject embedding before a video_embedding policy manifest is configured.'
      );
    }
    this.embeddingBuffer.push(input);
    this.nextCameraFrameId = Math.max(this.nextCameraFrameId, input.frameId + 1);
    return this.embeddingBuffer.snapshot();
  }

  public getMountedPacks(): MountedPackRecord[] {
    return Array.from(this.mountedPacks.values()).map((m) => ({
      ...m,
      files: [...m.files],
      fileDigests: { ...m.fileDigests },
    }));
  }

  public getLastStagedXmlPath(): string | null {
    return this.lastStagedXmlPath;
  }

  public getLastStagedXmlContent(): string | null {
    return this.lastStagedXmlContent;
  }

  private decodeBase64Bytes(rawB64: string, pathLabel: string): Uint8Array {
    const clean = rawB64.trim();
    if (!/^[A-Za-z0-9+/]*={0,2}$/.test(clean) || clean.length % 4 !== 0) {
      throw new PackValidationError('INVALID_MESH', `Asset '${pathLabel}' contains invalid base64.`);
    }
    if (typeof atob === 'function') {
      const bin = atob(clean);
      const out = new Uint8Array(bin.length);
      for (let i = 0; i < bin.length; i++) out[i] = bin.charCodeAt(i);
      return out;
    }
    const NodeBuffer = (globalThis as any).Buffer;
    if (typeof NodeBuffer !== 'undefined') {
      return new Uint8Array(NodeBuffer.from(clean, 'base64'));
    }
    throw new PackValidationError('INVALID_MESH', `Base64 decoder unavailable for '${pathLabel}'.`);
  }

  private ensureVfsDirRecursive(mj: any, dirPath: string): void {
    const parts = dirPath.split('/').filter(Boolean);
    let cur = '';
    for (const part of parts) {
      cur += `/${part}`;
      try {
        mj.FS.mkdir(cur);
      } catch (_) {}
    }
  }

  private removeVfsDirRecursive(mj: any, dirPath: string): void {
    const isStagingDir = dirPath.startsWith('/working/staging/') && dirPath.split('/').filter(Boolean).length >= 3;
    const isPackMountDir = dirPath.startsWith('/working/packs/') && dirPath.split('/').filter(Boolean).length >= 5;
    if (!mj?.FS || (!isStagingDir && !isPackMountDir)) return;
    try {
      const entries: string[] = mj.FS.readdir(dirPath);
      for (const entry of entries) {
        if (entry === '.' || entry === '..') continue;
        const full = `${dirPath}/${entry}`;
        try {
          const st = mj.FS.stat(full);
          if (mj.FS.isDir?.(st.mode)) {
            this.removeVfsDirRecursive(mj, full);
          } else {
            mj.FS.unlink(full);
          }
        } catch (_) {}
      }
      mj.FS.rmdir(dirPath);
    } catch (_) {}
  }

  private listVfsFilesRecursive(mj: any, rootDir: string, prefix = ''): string[] {
    const out: string[] = [];
    let entries: string[] = [];
    try {
      entries = mj.FS.readdir(rootDir);
    } catch (_) {
      return out;
    }
    for (const entry of entries) {
      if (entry === '.' || entry === '..') continue;
      const full = `${rootDir}/${entry}`;
      const rel = prefix ? `${prefix}/${entry}` : entry;
      try {
        const st = mj.FS.stat(full);
        if (mj.FS.isDir?.(st.mode)) {
          out.push(...this.listVfsFilesRecursive(mj, full, rel));
        } else {
          out.push(rel);
        }
      } catch (_) {}
    }
    out.sort();
    return out;
  }

  private resolveSafePackAssetFetchUrl(
    rawUrl: string,
    opts: { bundleUrl?: string; sandboxBaseUrl?: string }
  ): string {
    const trimmed = rawUrl.trim();
    if (!trimmed || trimmed.includes('\\') || /[\x00-\x1f\x7f]/.test(trimmed)) {
      throw new PackValidationError('PATH_TRAVERSAL', `Invalid asset URL '${rawUrl}'.`);
    }

    const candidateBase =
      opts.sandboxBaseUrl ||
      (opts.bundleUrl && /^https?:\/\//i.test(opts.bundleUrl) ? opts.bundleUrl : undefined) ||
      (this.baseUrl && /^https?:\/\//i.test(this.baseUrl) ? this.baseUrl : undefined);

    let allowedOriginUrl: URL | null = null;
    if (candidateBase) {
      try {
        allowedOriginUrl = new URL(candidateBase);
      } catch {
        allowedOriginUrl = null;
      }
    }

    const sandboxAssetPathRe = /^\/api\/v1\/sandbox\/(?:scenes|tools)\/[A-Za-z0-9][A-Za-z0-9_-]{0,63}\/files\/.+$/;

    const isAbsoluteOrScheme = /^[A-Za-z][A-Za-z0-9+.-]*:/.test(trimmed) || trimmed.startsWith('//');
    if (isAbsoluteOrScheme) {
      let parsed: URL;
      try {
        parsed = new URL(trimmed, allowedOriginUrl ?? undefined);
      } catch {
        throw new PackValidationError('PATH_TRAVERSAL', `Malformed asset URL '${rawUrl}'.`);
      }
      if (parsed.protocol !== 'http:' && parsed.protocol !== 'https:') {
        throw new PackValidationError('PATH_TRAVERSAL', `Forbidden asset URL protocol '${parsed.protocol}'.`);
      }
      if (parsed.username || parsed.password) {
        throw new PackValidationError('PATH_TRAVERSAL', `Asset URL must not embed credentials.`);
      }
      if (!allowedOriginUrl || parsed.origin !== allowedOriginUrl.origin) {
        throw new PackValidationError(
          'PATH_TRAVERSAL',
          `Asset URL '${rawUrl}' escapes configured armd origin '${allowedOriginUrl?.origin ?? 'none'}'.`
        );
      }
      let decodedPath = parsed.pathname;
      try {
        decodedPath = decodeURIComponent(parsed.pathname);
      } catch {
        throw new PackValidationError('PATH_TRAVERSAL', `Malformed percent-encoding in asset URL '${rawUrl}'.`);
      }
      if (decodedPath.includes('\\') || decodedPath.split('/').some((seg) => seg === '..' || seg === '.')) {
        throw new PackValidationError('PATH_TRAVERSAL', `Asset URL '${rawUrl}' contains path traversal.`);
      }
      const inBundleDir =
        opts.bundleUrl &&
        /^https?:\/\//i.test(opts.bundleUrl) &&
        decodedPath.startsWith(new URL('./', opts.bundleUrl).pathname);
      if (!sandboxAssetPathRe.test(decodedPath) && !inBundleDir) {
        throw new PackValidationError(
          'PATH_TRAVERSAL',
          `Asset URL path '${parsed.pathname}' is outside allowed sandbox asset routes.`
        );
      }
      return parsed.href;
    }

    const normalizedRel = trimmed.startsWith('/') ? trimmed : `/${trimmed}`;
    if (normalizedRel.includes('..') || normalizedRel.split('/').some((seg) => seg === '.' || seg === '..')) {
      throw new PackValidationError('PATH_TRAVERSAL', `Relative asset URL '${rawUrl}' contains traversal.`);
    }
    if (trimmed.startsWith('/')) {
      if (!sandboxAssetPathRe.test(trimmed)) {
        throw new PackValidationError(
          'PATH_TRAVERSAL',
          `Absolute asset path '${trimmed}' is outside allowed sandbox asset routes.`
        );
      }
      return allowedOriginUrl ? new URL(trimmed, allowedOriginUrl).href : trimmed;
    }
    if (sandboxAssetPathRe.test(`/${trimmed}`)) {
      return allowedOriginUrl ? new URL(`/${trimmed}`, allowedOriginUrl).href : trimmed;
    }
    validateSafePackRelativePath(trimmed, { fieldName: 'asset.url' });
    if (opts.bundleUrl) {
      return new URL(trimmed, opts.bundleUrl).href;
    }
    return trimmed;
  }

  private async resolvePackAssetBytes(
    asset: SandboxPackAssetInput,
    bundleUrl?: string,
    sandboxBaseUrl?: string
  ): Promise<Uint8Array> {
    const cleanPath = validateSafePackRelativePath(asset.path, { fieldName: 'asset.path' });
    if (asset.bytes instanceof Uint8Array) {
      return asset.bytes;
    }
    if (ArrayBuffer.isView(asset.bytes as any)) {
      const v = asset.bytes as unknown as ArrayBufferView;
      return new Uint8Array(v.buffer, v.byteOffset, v.byteLength);
    }
    if (typeof asset.base64 === 'string') {
      return this.decodeBase64Bytes(asset.base64, cleanPath);
    }
    if (typeof asset.text === 'string') {
      return new TextEncoder().encode(asset.text);
    }
    if (typeof asset.url === 'string' && asset.url.trim()) {
      const safeUrl = this.resolveSafePackAssetFetchUrl(asset.url, { bundleUrl, sandboxBaseUrl });
      return await this.loadBytes(safeUrl);
    }
    if (bundleUrl) {
      return await this.loadBytes(new URL(cleanPath, bundleUrl).href);
    }
    throw new PackValidationError(
      'DANGLING_ASSET_REF',
      `Asset '${cleanPath}' missing bytes/base64/text/url payload.`
    );
  }

  private buildMountedPackRecord(prepared: PreparedSandboxPack): MountedPackRecord {
    const fileDigestsObj: Record<string, string> = {};
    for (const [k, v] of prepared.validated.fileDigests.entries()) {
      fileDigestsObj[k] = v;
    }
    return {
      kind: prepared.kind,
      id: prepared.id,
      digest: prepared.fullSha256,
      contentSha256: prepared.contentSha256,
      mountDir: prepared.mountDir,
      files: Array.from(prepared.validated.fileDigests.keys()).sort(),
      fileDigests: fileDigestsObj,
      totalBytes: prepared.validated.totalBytes,
      meshCount: prepared.validated.totalMeshCount,
      vertexCount: prepared.validated.totalVertices,
    };
  }

  private cloneMountedPackRecord(record: MountedPackRecord): MountedPackRecord {
    return {
      ...record,
      files: [...record.files],
      fileDigests: { ...record.fileDigests },
    };
  }

  private evictUnusedMountedPacks(protectKeys: ReadonlySet<string>): void {
    const mj = this.mujoco;
    while (this.mountedPacks.size >= MAX_MOUNTED_PACKS) {
      let evictedKey: string | null = null;
      let evictedDir: string | null = null;
      for (const [key, rec] of this.mountedPacks.entries()) {
        if (protectKeys.has(key)) continue;
        if (this.activeSceneMount?.mountDir === rec.mountDir) continue;
        if (this.activeToolMount?.mountDir === rec.mountDir) continue;
        evictedKey = key;
        evictedDir = rec.mountDir;
        break;
      }
      if (!evictedKey) break;
      this.mountedPacks.delete(evictedKey);
      if (mj?.FS && evictedDir) {
        this.removeVfsDirRecursive(mj, evictedDir);
      }
    }
  }

  private rollbackCommittedPack(kind: 'scene' | 'tool', id: string, digest: string, mountDir: string): void {
    const key = `${kind}/${id}/${digest}`;
    this.mountedPacks.delete(key);
    this.removeVfsDirRecursive(this.mujoco, mountDir);
  }

  private commitPreparedPack(prepared: PreparedSandboxPack): MountedPackRecord {
    if (prepared.reusedExisting) {
      // Refresh LRU ordering
      this.mountedPacks.delete(prepared.mountKey);
      this.mountedPacks.set(prepared.mountKey, prepared.reusedExisting);
      return this.cloneMountedPackRecord(prepared.reusedExisting);
    }

    const protect = new Set<string>([prepared.mountKey]);
    this.evictUnusedMountedPacks(protect);

    const mj = this.mujoco;
    if (mj?.FS && !prepared.diskAlreadyVerified) {
      let mountDirPreExisted = false;
      try {
        mj.FS.stat(prepared.mountDir);
        mountDirPreExisted = true;
      } catch (_) {}

      const writtenFiles: string[] = [];
      try {
        this.ensureVfsDirRecursive(mj, prepared.mountDir);
        for (const [relPath, bytes] of prepared.bytesByPath.entries()) {
          const slashIdx = relPath.lastIndexOf('/');
          if (slashIdx > 0) {
            this.ensureVfsDirRecursive(mj, `${prepared.mountDir}/${relPath.slice(0, slashIdx)}`);
          }
          const fullPath = `${prepared.mountDir}/${relPath}`;
          mj.FS.writeFile(fullPath, bytes);
          writtenFiles.push(fullPath);
        }
      } catch (err) {
        for (const f of writtenFiles) {
          try {
            mj.FS.unlink(f);
          } catch (_) {}
        }
        if (!mountDirPreExisted) {
          this.removeVfsDirRecursive(mj, prepared.mountDir);
        }
        throw err;
      }
    }

    const record = this.buildMountedPackRecord(prepared);
    this.mountedPacks.set(prepared.mountKey, record);
    return this.cloneMountedPackRecord(record);
  }

  private async prepareSandboxPack(params: {
    kind: 'scene' | 'tool';
    id: string;
    digest?: string;
    xml?: string | null;
    files?: ReadonlyArray<SandboxPackAssetInput>;
    bundleUrl?: string;
    sandboxBaseUrl?: string;
    requireRefClosure?: boolean;
    allowedExternalRefs?: ReadonlySet<string>;
    requireAssetSha256?: boolean;
  }): Promise<PreparedSandboxPack> {
    const kind = params.kind;
    if (kind !== 'scene' && kind !== 'tool') {
      throw new PackValidationError('INVALID_PACK_ID', `Invalid pack kind '${String(kind)}'.`);
    }
    const id = validatePackId(params.id, `${kind}_id`);

    const decodedFiles: SandboxPackFileInput[] = [];
    const bytesByPath = new Map<string, Uint8Array>();

    for (const rawAsset of params.files ?? []) {
      const cleanPath = validateSafePackRelativePath(rawAsset.path, { fieldName: 'pack.asset.path' });
      const bytes = await this.resolvePackAssetBytes(rawAsset, params.bundleUrl, params.sandboxBaseUrl);
      if (bytesByPath.has(cleanPath)) {
        throw new PackValidationError('INVALID_MESH', `Duplicate pack asset path '${cleanPath}'.`);
      }
      bytesByPath.set(cleanPath, bytes);
      decodedFiles.push({
        path: cleanPath,
        bytes,
        ...(rawAsset.sha256 !== undefined ? { sha256: rawAsset.sha256 } : {}),
      });
    }

    const validated = await validateSandboxPack({
      packId: id,
      xml: params.xml,
      files: decodedFiles,
      requireRefClosure: params.requireRefClosure,
      allowedExternalRefs: params.allowedExternalRefs,
      requireAssetSha256: params.requireAssetSha256,
    });

    const contentSha256 = await computeFramedPackDigest(bytesByPath);
    const fullSha256 =
      params.digest !== undefined
        ? validateFullSha256Hex(params.digest, `${kind}_digest`)
        : contentSha256;

    const mountKey = `${kind}/${id}/${fullSha256}`;
    const mountDir = `/working/packs/${kind}/${id}/${fullSha256}`;
    const mj = this.mujoco;

    // Before reusing an existing mount directory, verify full 64-char SHA-256 digest matches (in memory)
    const existingRecord = this.mountedPacks.get(mountKey);
    if (existingRecord) {
      if (existingRecord.contentSha256 !== contentSha256) {
        throw new PackValidationError(
          'PACK_DIGEST_CONFLICT',
          `Mount '${mountDir}' already exists with digest ${existingRecord.contentSha256}, conflicting with incoming ${contentSha256}.`
        );
      }
      if (mj?.FS) {
        const diskFiles = this.listVfsFilesRecursive(mj, mountDir);
        const expectedFiles = Array.from(validated.fileDigests.keys()).sort();
        if (
          diskFiles.length !== expectedFiles.length ||
          diskFiles.some((f, idx) => f !== expectedFiles[idx])
        ) {
          throw new PackValidationError(
            'PACK_DIGEST_CONFLICT',
            `Mounted VFS directory '${mountDir}' file set conflicts with incoming pack.`
          );
        }
        for (const rel of expectedFiles) {
          const diskBytes = mj.FS.readFile(`${mountDir}/${rel}`) as Uint8Array;
          const diskSha = await computeSha256HexWithFallback(diskBytes);
          if (diskSha !== validated.fileDigests.get(rel)) {
            throw new PackValidationError(
              'PACK_DIGEST_CONFLICT',
              `Mounted VFS file '${mountDir}/${rel}' digest ${diskSha} conflicts with incoming ${validated.fileDigests.get(rel)}.`
            );
          }
        }
      }
      return {
        kind,
        id,
        fullSha256,
        contentSha256,
        mountKey,
        mountDir,
        bytesByPath,
        validated,
        reusedExisting: existingRecord,
        diskAlreadyVerified: true,
      };
    }

    let diskAlreadyVerified = false;
    if (mj?.FS) {
      let dirExists = false;
      try {
        mj.FS.stat(mountDir);
        dirExists = true;
      } catch (_) {}
      if (dirExists) {
        const diskFiles = this.listVfsFilesRecursive(mj, mountDir);
        if (diskFiles.length > 0) {
          const diskMap = new Map<string, Uint8Array>();
          for (const rel of diskFiles) {
            diskMap.set(rel, mj.FS.readFile(`${mountDir}/${rel}`) as Uint8Array);
          }
          const diskContentSha = await computeFramedPackDigest(diskMap);
          if (diskContentSha !== contentSha256) {
            throw new PackValidationError(
              'PACK_DIGEST_CONFLICT',
              `Pre-existing VFS directory '${mountDir}' has digest ${diskContentSha}, conflicting with incoming ${contentSha256}.`
            );
          }
          diskAlreadyVerified = true;
        }
      }
    }

    return {
      kind,
      id,
      fullSha256,
      contentSha256,
      mountKey,
      mountDir,
      bytesByPath,
      validated,
      reusedExisting: null,
      diskAlreadyVerified,
    };
  }

  public async mountSandboxPack(params: {
    kind: 'scene' | 'tool';
    id: string;
    digest?: string;
    xml?: string | null;
    files?: ReadonlyArray<SandboxPackAssetInput>;
    bundleUrl?: string;
    sandboxBaseUrl?: string;
    requireRefClosure?: boolean;
  }): Promise<MountedPackRecord> {
    if (!this.mujoco?.FS) {
      throw new PackValidationError(
        'WASM_NOT_INITIALIZED',
        'MuJoCo VFS is not initialized; call init() before mounting packs.'
      );
    }
    const prepared = await this.prepareSandboxPack({
      kind: params.kind,
      id: params.id,
      digest: params.digest,
      xml: params.xml,
      files: params.files,
      bundleUrl: params.bundleUrl,
      sandboxBaseUrl: params.sandboxBaseUrl,
      requireRefClosure: params.requireRefClosure,
    });
    return this.commitPreparedPack(prepared);
  }

  private buildXmlAssetIndex(xml?: string | null): XmlAssetIndex | null {
    if (!xml || !xml.trim()) return null;
    try {
      const info = validateMjcfXml(xml);
      const byTagAndName = new Set<string>();
      const resolvedPaths = new Set<string>();
      for (const ref of info.assetRefs) {
        resolvedPaths.add(ref.resolvedPath);
        if (ref.nameAttr) {
          byTagAndName.add(`${ref.tag}\0${ref.nameAttr}`);
        }
      }
      return { byTagAndName, resolvedPaths };
    } catch {
      return null;
    }
  }

  private resolveNamespacedAssetVfsPath(
    ref: Pick<MjcfAssetReference, 'tag' | 'attr' | 'rawPath' | 'resolvedPath' | 'nameAttr'>,
    opts: {
      sceneMount?: MountedPackRecord | null;
      toolMount?: MountedPackRecord | null;
      sceneIndex?: XmlAssetIndex | null;
      toolIndex?: XmlAssetIndex | null;
      allowBuiltinSo101?: boolean;
    }
  ): string {
    const has = (rec: MountedPackRecord | null | undefined, p: string) =>
      Boolean(rec && Object.prototype.hasOwnProperty.call(rec.fileDigests, p));

    // 1. Explicit scene/ or tool/ namespace prefixes always route directly to their mount
    if (ref.resolvedPath.startsWith('scene/')) {
      const stripped = ref.resolvedPath.slice('scene/'.length);
      if (has(opts.sceneMount, stripped)) {
        return `${opts.sceneMount!.mountDir}/${stripped}`;
      }
    }
    if (ref.resolvedPath.startsWith('tool/')) {
      const stripped = ref.resolvedPath.slice('tool/'.length);
      if (has(opts.toolMount, stripped)) {
        return `${opts.toolMount!.mountDir}/${stripped}`;
      }
    }

    // 2. Disambiguate identical relative paths via scene vs tool XML element identity
    const inSceneMount = has(opts.sceneMount, ref.resolvedPath);
    const inToolMount = has(opts.toolMount, ref.resolvedPath);
    if (inSceneMount && inToolMount) {
      const key = ref.nameAttr ? `${ref.tag}\0${ref.nameAttr}` : '';
      const claimedByTool =
        (key && opts.toolIndex?.byTagAndName.has(key) && !opts.sceneIndex?.byTagAndName.has(key)) ||
        (opts.toolIndex?.resolvedPaths.has(ref.resolvedPath) && !opts.sceneIndex?.resolvedPaths.has(ref.resolvedPath));
      const claimedByScene =
        (key && opts.sceneIndex?.byTagAndName.has(key) && !opts.toolIndex?.byTagAndName.has(key)) ||
        (opts.sceneIndex?.resolvedPaths.has(ref.resolvedPath) && !opts.toolIndex?.resolvedPaths.has(ref.resolvedPath));
      if (claimedByTool && !claimedByScene) {
        return `${opts.toolMount!.mountDir}/${ref.resolvedPath}`;
      }
      if (claimedByScene && !claimedByTool) {
        return `${opts.sceneMount!.mountDir}/${ref.resolvedPath}`;
      }
      throw new PackValidationError(
        'DANGLING_ASSET_REF',
        `MJCF <${ref.tag} ${ref.attr}="${ref.rawPath}"> matches both scene and tool mounts without namespace disambiguation.`
      );
    }

    if (inSceneMount) {
      return `${opts.sceneMount!.mountDir}/${ref.resolvedPath}`;
    }
    if (inToolMount) {
      return `${opts.toolMount!.mountDir}/${ref.resolvedPath}`;
    }
    if (opts.allowBuiltinSo101 && BUILTIN_SO101_REL_PATHS.has(ref.resolvedPath)) {
      return `/working/${ref.resolvedPath}`;
    }
    throw new PackValidationError(
      'DANGLING_ASSET_REF',
      `MJCF <${ref.tag} ${ref.attr}="${ref.rawPath}"> resolves to '${ref.resolvedPath}', which is missing from mounted scene/tool packs.`
    );
  }

  private assertCombinedPackBudgetsAndClosure(params: {
    mjcfXml: string;
    mjcfInfo: ValidatedMjcfXmlInfo;
    scenePack?: PreparedSandboxPack | MountedPackRecord | null;
    toolPack?: PreparedSandboxPack | MountedPackRecord | null;
    disambig: {
      sceneMount?: MountedPackRecord | null;
      toolMount?: MountedPackRecord | null;
      sceneXmlText?: string | null;
      toolXmlText?: string | null;
      allowBuiltinSo101?: boolean;
    };
  }): void {
    const readStats = (p?: PreparedSandboxPack | MountedPackRecord | null) => {
      if (!p) {
        return { bytes: 0, meshFiles: 0, inlineMeshes: 0, inlineVerts: 0, totalVerts: 0, matchesXml: false };
      }
      if ('validated' in p) {
        const xmlBytes = new TextEncoder().encode(params.mjcfXml);
        let matchesXml = false;
        for (const [k, b] of p.bytesByPath.entries()) {
          if (k.toLowerCase().endsWith('.xml') && b.byteLength === xmlBytes.byteLength && dec.decode(b) === params.mjcfXml) {
            matchesXml = true;
            break;
          }
        }
        return {
          bytes: p.validated.totalBytes,
          meshFiles: p.validated.meshFileCount,
          inlineMeshes: p.validated.inlineMeshCount,
          inlineVerts: p.validated.inlineVertexCount,
          totalVerts: p.validated.totalVertices,
          matchesXml,
        };
      }
      return {
        bytes: p.totalBytes,
        meshFiles: p.files.filter((f) => f.toLowerCase().endsWith('.stl') || f.toLowerCase().endsWith('.obj')).length,
        inlineMeshes: 0,
        inlineVerts: 0,
        totalVerts: p.vertexCount,
        matchesXml: false,
      };
    };

    const s = readStats(params.scenePack);
    const t = readStats(params.toolPack);
    const primaryXmlExtra = s.matchesXml || t.matchesXml ? 0 : params.mjcfInfo.byteLength;
    const combinedBytes = s.bytes + t.bytes + primaryXmlExtra;
    if (combinedBytes > MAX_TOTAL_PACK_BYTES) {
      throw new PackValidationError(
        'PACK_BUDGET_EXCEEDED',
        `Combined pack size (${combinedBytes} bytes) exceeds 10 MiB (${MAX_TOTAL_PACK_BYTES} bytes).`
      );
    }

    const combinedMeshFiles = s.meshFiles + t.meshFiles;
    const combinedInlineMeshes = Math.max(params.mjcfInfo.inlineMeshCount, s.inlineMeshes + t.inlineMeshes);
    const combinedMeshes = Math.max(params.mjcfInfo.meshCount, combinedMeshFiles + combinedInlineMeshes);
    if (combinedMeshes > MAX_PACK_MESH_COUNT) {
      throw new PackValidationError(
        'MESH_BUDGET_EXCEEDED',
        `Combined mesh count (${combinedMeshes}) exceeds maximum of ${MAX_PACK_MESH_COUNT}.`
      );
    }

    const meshOnlyVerts = (s.totalVerts - s.inlineVerts) + (t.totalVerts - t.inlineVerts);
    const inlineVerts = Math.max(params.mjcfInfo.inlineVertexCount, s.inlineVerts + t.inlineVerts);
    const combinedVerts = meshOnlyVerts + inlineVerts;
    if (combinedVerts > MAX_PACK_TOTAL_VERTICES) {
      throw new PackValidationError(
        'VERTEX_BUDGET_EXCEEDED',
        `Combined vertex count (${combinedVerts}) exceeds maximum of ${MAX_PACK_TOTAL_VERTICES}.`
      );
    }

    const sceneIndex = this.buildXmlAssetIndex(params.disambig.sceneXmlText);
    const toolIndex = this.buildXmlAssetIndex(params.disambig.toolXmlText);
    for (const ref of params.mjcfInfo.assetRefs) {
      this.resolveNamespacedAssetVfsPath(ref, {
        sceneMount: params.disambig.sceneMount,
        toolMount: params.disambig.toolMount,
        sceneIndex,
        toolIndex,
        allowBuiltinSo101: params.disambig.allowBuiltinSo101,
      });
    }
  }

  private stageXmlToIsolatedTx(
    xml: string,
    opts: {
      sceneMount?: MountedPackRecord | null;
      toolMount?: MountedPackRecord | null;
      sceneXmlText?: string | null;
      toolXmlText?: string | null;
      allowBuiltinSo101?: boolean;
    } = {}
  ): { txId: string; stagingDir: string; stagedXmlPath: string; stagedXml: string } {
    validateMjcfXml(xml);
    const sceneIndex = this.buildXmlAssetIndex(opts.sceneXmlText);
    const toolIndex = this.buildXmlAssetIndex(opts.toolXmlText);
    const rewrittenXml = rewriteMjcfXmlAssetPaths(xml, (resolvedRelPath, tag, attr, nameAttr) => {
      return this.resolveNamespacedAssetVfsPath(
        {
          tag: tag as MjcfAssetReference['tag'],
          attr,
          rawPath: resolvedRelPath,
          resolvedPath: resolvedRelPath,
          nameAttr,
        },
        {
          sceneMount: opts.sceneMount,
          toolMount: opts.toolMount,
          sceneIndex,
          toolIndex,
          allowBuiltinSo101: opts.allowBuiltinSo101,
        }
      );
    });

    const txId = `tx_${++this.stagingTxSeq}`;
    const stagingDir = `/working/staging/${txId}`;
    const stagedXmlPath = `${stagingDir}/scene.xml`;
    const mj = this.mujoco;
    if (mj?.FS) {
      try {
        this.ensureVfsDirRecursive(mj, stagingDir);
        mj.FS.writeFile(stagedXmlPath, rewrittenXml);
      } catch (err) {
        this.removeVfsDirRecursive(mj, stagingDir);
        throw err;
      }
    }
    return { txId, stagingDir, stagedXmlPath, stagedXml: rewrittenXml };
  }

  private extractBundlePackPayloads(bundle: BundleFile): {
    hasPackPayload: boolean;
    sceneDigest?: string;
    toolDigest?: string;
    sceneAssets: SandboxPackAssetInput[];
    toolAssets: SandboxPackAssetInput[];
  } {
    const b = bundle as any;
    const rawSceneDigest = b.scene_digest ?? b.sceneDigest ?? b.scene_manifest?.digest;
    const rawToolDigest =
      b.tool_digest ??
      b.toolDigest ??
      b.tool_packs?.[bundle.tool_id]?.tool_digest ??
      b.tool_manifest?.digest;

    const sceneAssets: SandboxPackAssetInput[] = [];
    const toolAssets: SandboxPackAssetInput[] = [];
    const seenScenePaths = new Map<string, SandboxPackAssetInput>();
    const seenToolPaths = new Map<string, SandboxPackAssetInput>();

    const addEntry = (entry: SandboxPackAssetInput) => {
      const targetList = entry.kind === 'tool' ? toolAssets : sceneAssets;
      const seenMap = entry.kind === 'tool' ? seenToolPaths : seenScenePaths;
      const prev = seenMap.get(entry.path);
      if (prev) {
        if (!prev.bytes && entry.bytes) prev.bytes = entry.bytes;
        if (!prev.base64 && entry.base64) prev.base64 = entry.base64;
        if (!prev.text && entry.text) prev.text = entry.text;
        if (!prev.url && entry.url) prev.url = entry.url;
        if (!prev.sha256 && entry.sha256) prev.sha256 = entry.sha256;
        return;
      }
      seenMap.set(entry.path, entry);
      targetList.push(entry);
    };

    const addRecordEntry = (path: string, defaultKind: 'scene' | 'tool', rec: Record<string, any>) => {
      const k: 'scene' | 'tool' = rec.kind === 'tool' ? 'tool' : rec.kind === 'scene' ? 'scene' : defaultKind;
      const b64 =
        typeof rec.base64 === 'string'
          ? rec.base64
          : typeof rec.content_base64 === 'string'
            ? rec.content_base64
            : undefined;
      addEntry({
        path,
        kind: k,
        ...(typeof rec.sha256 === 'string' ? { sha256: rec.sha256 } : {}),
        ...(rec.bytes instanceof Uint8Array ? { bytes: rec.bytes } : {}),
        ...(b64 !== undefined ? { base64: b64 } : {}),
        ...(typeof rec.text === 'string' ? { text: rec.text } : {}),
        ...(typeof rec.url === 'string' ? { url: rec.url } : {}),
      });
    };

    const pushNormalized = (rawList: unknown, defaultKind: 'scene' | 'tool') => {
      if (!rawList) return;
      if (Array.isArray(rawList)) {
        for (const item of rawList) {
          if (!item || typeof item !== 'object') continue;
          const p = item.path ?? item.rel_path ?? item.name;
          if (typeof p === 'string' && p) {
            addRecordEntry(p, defaultKind, item as Record<string, any>);
          }
        }
      } else if (isPlainRecord(rawList)) {
        for (const [p, val] of Object.entries(rawList)) {
          if (typeof val === 'string') {
            addEntry({ path: p, kind: defaultKind, sha256: val });
          } else if (val instanceof Uint8Array) {
            addEntry({ path: p, kind: defaultKind, bytes: val });
          } else if (isPlainRecord(val)) {
            addRecordEntry(p, defaultKind, val);
          }
        }
      }
    };

    pushNormalized(b.scene_assets ?? b.sceneAssets, 'scene');
    pushNormalized(b.tool_assets ?? b.toolAssets, 'tool');
    pushNormalized(b.tool_packs?.[bundle.tool_id]?.assets, 'tool');
    pushNormalized(b.assets, 'scene');
    pushNormalized(b.files, 'scene');
    pushNormalized(b.pack_files, 'scene');

    if (isPlainRecord(b.asset_digests ?? b.assetDigests)) {
      const digestMap = (b.asset_digests ?? b.assetDigests) as Record<string, unknown>;
      for (const list of [sceneAssets, toolAssets]) {
        for (const item of list) {
          if (!item.sha256 && typeof digestMap[item.path] === 'string') {
            item.sha256 = digestMap[item.path] as string;
          }
        }
      }
    }

    const hasPackPayload = Boolean(
      rawSceneDigest !== undefined ||
        rawToolDigest !== undefined ||
        sceneAssets.length > 0 ||
        toolAssets.length > 0 ||
        b.scene_pack ||
        b.tool_pack
    );

    return {
      hasPackPayload,
      ...(rawSceneDigest !== undefined ? { sceneDigest: String(rawSceneDigest) } : {}),
      ...(rawToolDigest !== undefined ? { toolDigest: String(rawToolDigest) } : {}),
      sceneAssets,
      toolAssets,
    };
  }

  private async loadArtifactBytes(relPath: string, fallbackCandidates: string[] = []): Promise<Uint8Array> {
    assertWasmOnnxPolicySupported(relPath);
    if (typeof process !== 'undefined' && process.versions?.node) {
      try {
        const pathMod = 'node:path';
        const fsMod = 'node:fs';
        const path = await import(/* @vite-ignore */ pathMod);
        const fs = await import(/* @vite-ignore */ fsMod);
        const candidates = [
          ...fallbackCandidates,
          path.resolve(process.cwd(), 'public', relPath.replace(/^\/+/, '')),
          path.resolve(process.cwd(), relPath.replace(/^\/+/, '')),
        ];
        for (const c of candidates) {
          if (fs.existsSync(c)) {
            return fs.readFileSync(c);
          }
        }
      } catch (_) {}
    }

    let resolvedPath = relPath;
    try {
      if (this.currentBundle?.bundle_url && !this.currentBundle.bundle_url.startsWith('/')) {
        resolvedPath = new URL(relPath, this.currentBundle.bundle_url).href;
      }
    } catch (_) {}
    return this.loadBytes(resolvedPath);
  }

  private async loadOnnxSessionFromRelPath(
    relPath: string,
    expectedSha256?: string,
    fallbackCandidates: string[] = []
  ): Promise<any> {
    assertWasmOnnxPolicySupported(relPath);
    const ort = await this.ensureOrt();
    const bytes = await this.loadArtifactBytes(relPath, fallbackCandidates);
    const exactBytes = new Uint8Array(bytes.buffer, bytes.byteOffset, bytes.byteLength);
    if (expectedSha256) {
      const actualSha = await computeSha256HexWithFallback(exactBytes);
      if (actualSha !== expectedSha256.toLowerCase()) {
        throw new PolicyContractError(
          'ARTIFACT_SHA256_MISMATCH',
          `Artifact '${relPath}' SHA-256 mismatch (expected ${expectedSha256}, got ${actualSha}).`
        );
      }
    }
    return ort.InferenceSession.create(exactBytes, {
      executionProviders: ['wasm'],
    });
  }

  private async ensureVerifiedPreprocessConfig(
    manifest: ValidatedVideoEmbeddingManifest
  ): Promise<VideoEmbeddingPreprocessConfig> {
    if (
      this.preprocessConfig &&
      this.verifiedPreprocessSha256 === manifest.preprocessConfigSha256
    ) {
      return this.preprocessConfig;
    }

    let rawBytes: Uint8Array | null = null;
    if (this.pendingPreprocessRaw !== null) {
      rawBytes =
        typeof this.pendingPreprocessRaw === 'string'
          ? new TextEncoder().encode(this.pendingPreprocessRaw)
          : this.pendingPreprocessRaw;
    } else if (manifest.preprocessConfigRel) {
      rawBytes = await this.loadArtifactBytes(manifest.preprocessConfigRel);
    }

    if (!rawBytes) {
      throw new PolicyContractError(
        'PREPROCESS_CONFIG_UNVERIFIED',
        'Missing verified preprocess.json bytes matching preprocess_config_sha256; synthesized defaults are forbidden.'
      );
    }

    const actualSha = await computeSha256HexWithFallback(rawBytes);
    if (actualSha !== manifest.preprocessConfigSha256) {
      throw new PolicyContractError(
        'ARTIFACT_SHA256_MISMATCH',
        `preprocess.json SHA-256 mismatch (expected ${manifest.preprocessConfigSha256}, got ${actualSha}).`
      );
    }

    const parsed = parsePreprocessConfig(JSON.parse(dec.decode(rawBytes)));
    this.preprocessConfig = parsed;
    this.verifiedPreprocessSha256 = actualSha;
    return parsed;
  }

  public applyPolicyJointPositions(jointPositions: Float32Array | readonly number[]): void {
    const manifest = this.validatedVideoEmbeddingManifest;
    if (manifest && jointPositions.length !== manifest.actionDim) {
      throw new PolicyContractError(
        'INVALID_ACTION_DIM',
        `Expected ${manifest.actionDim} joint positions, got ${jointPositions.length}.`
      );
    }
    if (this.model && this.data && this.idx) {
      this.stepSimulation(Array.from(jointPositions), 0.016);
    }
  }

  public async runVideoEmbeddingPolicyStep(options?: {
    frame?: Uint8Array;
    width?: number;
    height?: number;
    frameId?: number;
    capturedAtMs?: number;
    nowMs?: number;
    state?: Float32Array | readonly number[];
    applyJointAction?: boolean;
  }): Promise<
    | {
        status: 'warming_up';
        frames: number;
        required: number;
        jointPositions: null;
        assembledInput: null;
      }
    | {
        status: 'ok';
        frames: number;
        required: number;
        jointPositions: Float32Array;
        assembledInput: Float32Array;
      }
  > {
    const manifest = this.validatedVideoEmbeddingManifest;
    const buffer = this.embeddingBuffer;
    if (!manifest || !buffer) {
      throw new PolicyContractError(
        'POLICY_NOT_CONFIGURED',
        'No active video_embedding policy manifest configured.'
      );
    }
    assertWasmOnnxPolicySupported(this.currentBundle ?? manifest.raw);

    const ort = await this.ensureOrt();
    if (!this.policySession) {
      const rel = this.currentBundle?.model_onnx_rel ?? manifest.raw?.model_onnx_rel ?? manifest.raw?.model_file;
      if (!rel || typeof rel !== 'string') {
        throw new PolicyContractError('POLICY_MODEL_MISSING', 'Missing policy.onnx path for video_embedding policy.');
      }
      this.policySession = await this.loadOnnxSessionFromRelPath(rel);
    }

    const hasLocalEncoder = Boolean(this.encoderSession || manifest.encoderOnnxRel);
    // P-R2-7: When a local encoder is configured, always capture and encode a fresh frame on every step
    const shouldEncodeFrame = Boolean(options?.frame || hasLocalEncoder);

    let postEncodeNowMs: number | undefined;
    if (shouldEncodeFrame) {
      if (!this.encoderSession) {
        if (!manifest.encoderOnnxRel) {
          throw new PolicyContractError(
            'ENCODER_MODEL_MISSING',
            'Cannot encode camera frame: no encoderSession or encoder_onnx_rel configured.'
          );
        }
        this.encoderSession = await this.loadOnnxSessionFromRelPath(
          manifest.encoderOnnxRel,
          manifest.encoderArtifactSha256
        );
      }

      const ppCfg = await this.ensureVerifiedPreprocessConfig(manifest);

      let rawFrame: Uint8Array;
      let srcW: number;
      let srcH: number;
      if (options?.frame) {
        rawFrame = options.frame;
        const dims = this.inferRgbaDimensions(rawFrame, options.width, options.height);
        srcW = dims.width;
        srcH = dims.height;
      } else {
        const cam = await this.requestCameraFrameWithMeta();
        if (!cam) {
          // P-R2-8: Fail cleanly with CAMERA_FRAME_TIMEOUT instead of synthesizing a uniform gray image
          throw new PolicyContractError(
            'CAMERA_FRAME_TIMEOUT',
            'Timed out waiting for camera frame for video_embedding encoder.onnx.'
          );
        }
        rawFrame = cam.frame;
        srcW = cam.width;
        srcH = cam.height;
      }

      // Stamp capture time before running encoder.onnx (P9)
      const capturedAtMs = options?.capturedAtMs ?? performance.now();
      const spatialFrame = preprocessFrameForEncoder(rawFrame, srcW, srcH, ppCfg);

      const encoderInputName =
        manifest.encoderInputName ??
        this.encoderSession.inputNames?.[0] ??
        'image';
      let encoderTensorData: Float32Array;
      let encoderInputShape: number[];

      if (ppCfg.temporalFrames > 1) {
        this.temporalClipBuffer.push(spatialFrame);
        if (this.temporalClipBuffer.length > ppCfg.temporalFrames) {
          this.temporalClipBuffer.splice(0, this.temporalClipBuffer.length - ppCfg.temporalFrames);
        }
        if (this.temporalClipBuffer.length < ppCfg.temporalFrames) {
          return {
            status: 'warming_up',
            frames: this.temporalClipBuffer.length,
            required: ppCfg.temporalFrames,
            jointPositions: null,
            assembledInput: null,
          };
        }
        const clip = assembleTemporalClipTensor(this.temporalClipBuffer, ppCfg);
        encoderTensorData = clip.data;
        encoderInputShape = clip.shape;
      } else {
        encoderTensorData = spatialFrame;
        encoderInputShape =
          ppCfg.layout === 'NHWC' || ppCfg.layout === 'NTHWC'
            ? [1, ppCfg.height, ppCfg.width, 3]
            : [1, 3, ppCfg.height, ppCfg.width];
      }

      const encOut = await this.encoderSession.run({
        [encoderInputName]: new ort.Tensor('float32', encoderTensorData, encoderInputShape),
      });

      // P9: Re-sample clock AFTER encoderSession.run resolves
      postEncodeNowMs = options?.nowMs ?? performance.now();

      const encOutputName =
        manifest.encoderOutputName ??
        this.encoderSession.outputNames?.[0] ??
        Object.keys(encOut)[0];
      const embTensor = encOut[encOutputName];
      if (!embTensor?.data) {
        throw new PolicyContractError('ENCODER_OUTPUT_MISSING', 'encoder.onnx produced no embedding tensor.');
      }
      const embVec = new Float32Array(manifest.embeddingDim);
      if (embTensor.data.length !== manifest.embeddingDim) {
        throw new PolicyContractError(
          'INVALID_EMBEDDING_DIM',
          `encoder.onnx output length ${embTensor.data.length} !== embedding_dim ${manifest.embeddingDim}.`
        );
      }
      for (let i = 0; i < manifest.embeddingDim; i++) {
        embVec[i] = Number(embTensor.data[i]);
      }

      // P-R2-16: Only advance nextCameraFrameId AFTER embeddingBuffer.push succeeds
      const frameId = options?.frameId ?? this.nextCameraFrameId;
      buffer.push({ frameId, capturedAtMs, embedding: embVec }, postEncodeNowMs);
      this.nextCameraFrameId = Math.max(this.nextCameraFrameId, frameId + 1);
    }

    // P2: Warm-up gracefully during T > 1 startup instead of aborting with INCOMPLETE_WINDOW
    if (!buffer.isReady()) {
      return {
        status: 'warming_up',
        frames: buffer.size(),
        required: manifest.historyLen,
        jointPositions: null,
        assembledInput: null,
      };
    }

    const inferenceNowMs = postEncodeNowMs ?? options?.nowMs ?? performance.now();

    const stateVec = new Float32Array(manifest.stateDim);
    if (options?.state) {
      if (options.state.length !== manifest.stateDim) {
        throw new PolicyContractError(
          'INVALID_STATE_DIM',
          `Expected state length ${manifest.stateDim}, got ${options.state.length}.`
        );
      }
      for (let i = 0; i < manifest.stateDim; i++) {
        stateVec[i] = Number(options.state[i]);
      }
    } else {
      for (let i = 0; i < Math.min(manifest.stateDim, this.positions.length); i++) {
        stateVec[i] = this.positions[i];
      }
    }

    const assembledInput = assemblePolicyInputWithEmbedding({
      state: stateVec,
      window: buffer,
      manifest,
      nowMs: inferenceNowMs,
    });

    const inputNames: string[] = Array.isArray(this.policySession.inputNames)
      ? this.policySession.inputNames
      : [];
    const feeds: Record<string, any> = {};
    if (
      inputNames.length >= 2 &&
      manifest.policyStateInputName &&
      manifest.policyEmbeddingInputName
    ) {
      const stateSlice = assembledInput.subarray(0, manifest.stateDim);
      const embSlice = assembledInput.subarray(manifest.stateDim);
      feeds[manifest.policyStateInputName] = new ort.Tensor('float32', stateSlice, [1, manifest.stateDim]);
      feeds[manifest.policyEmbeddingInputName] = new ort.Tensor(
        'float32',
        embSlice,
        [1, manifest.embeddingDim * manifest.historyLen]
      );
    } else {
      const policyInName = manifest.policyInputName ?? inputNames[0] ?? 'observation';
      feeds[policyInName] = new ort.Tensor('float32', assembledInput, [1, manifest.totalInputWidth]);
    }

    const out = await this.policySession.run(feeds);

    // P-R2-14: Re-check window freshness after await policySession.run(...) before applying joints
    const postPolicyNowMs = options?.nowMs ?? performance.now();
    buffer.getWindow(postPolicyNowMs);

    // P-R2-3: Require explicit joint_positions / action output tensor (never fall back to arbitrary first output)
    const outName =
      manifest.policyOutputName ??
      (out.joint_positions !== undefined
        ? 'joint_positions'
        : out.action !== undefined
          ? 'action'
          : undefined);
    const outTensor = outName ? out[outName] : undefined;
    if (!outTensor?.data) {
      throw new PolicyContractError(
        'POLICY_OUTPUT_MISSING',
        "policy.onnx must declare or emit 'joint_positions' or 'action' output tensor."
      );
    }

    // P1 & P3: Validate action_dim and denormalize model output (a * action_std + action_mean)
    const jointPositions = denormalizePolicyAction(outTensor.data, manifest);

    if (options?.applyJointAction) {
      this.applyPolicyJointPositions(jointPositions);
    }

    return {
      status: 'ok',
      frames: manifest.historyLen,
      required: manifest.historyLen,
      jointPositions,
      assembledInput,
    };
  }

  private async runPolicyOnCameraFrame(stepNum = 1): Promise<[number, number] | null> {
    if (!this.currentBundle) return null;
    assertWasmOnnxPolicySupported(this.currentBundle);

    const pcbObj = this.objects.find((o) => o.name.includes('pcb') || o.name.includes('board'));
    const pcbBid = pcbObj ? pcbObj.bid : -1;
    const actualX = pcbBid >= 0 && this.data ? this.data.xpos[pcbBid * 3] : 0.23;
    const actualY = pcbBid >= 0 && this.data ? this.data.xpos[pcbBid * 3 + 1] : -0.14;

    if (this.validatedVideoEmbeddingManifest) {
      throw new PolicyContractError(
        'UNSUPPORTED_ACTION_SPACE',
        'video_embedding joint_positions policies cannot be routed through the legacy Cartesian XY camera-frame helper.'
      );
    }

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
      const lvl = ALL_LEVELS.find((l) => l.id === programId || programId.includes(l.id));
      if (lvl) {
        return evaluateLevelPass(lvl, res, this.currentConfig ?? undefined);
      }
    }
    if (!res.success) {
      return ensureFailureVisual(res, programId || 'custom', this.currentConfig ?? undefined);
    }
    return res;
  }

  /**
   * 3-stage ACT assembly execution for Level 8 (`level8_assembly`) and Sandbox (`template_module_assembly`):
   *   1) Visually discriminate & grasp the orange upper half-shell (`joint_bracket`) from the partitioned tray;
   *   2) Rotate and mate it flush onto the white lower half-shell cradle (`base_mating_slot`);
   *   3) Crown press-seat the mated clamshell enclosure (`press_seat_joint` <= -0.0018 m, `joint_bracket` xy_err <= 15 mm, z <= 55 mm) -> `latch_led` green.
   */
  private async executeModuleAssembly(
    config: JobRunConfig,
    vision: VisionPipelineSpec,
    result: EpisodeRunResult,
    programId: string,
    startSimTime: number,
    startTimeMs: number,
    onProgress?: (snap: SimSnapshot) => void,
    fastForward = false,
    isSandbox = false
  ): Promise<EpisodeRunResult> {
    const topRpy: [number, number, number] = [0, Math.PI / 2, 0];
    const [bx, by, bz] = this.getObjectPosMj('joint_bracket', [0.242, -0.082, 0.0145]);
    const nominalPick: [number, number] = [0.242, -0.082];
    const useActPolicy = Boolean(config.policyEnabled || vision.onnxServo);
    const chunkCfg = (this.currentBundle?.policy_manifest as any)?.chunking;
    if (useActPolicy && chunkCfg && typeof chunkCfg.chunk_size === 'number') {
      this.io.act_chunk_size = chunkCfg.chunk_size;
      this.io.act_replan_every = Number(chunkCfg.replan_every ?? 1);
    }

    // 1. Tool compatibility check: 3 mm thin compliant (or soft FinRay) tips are required for rim clearance & grip.
    if (config.toolId !== 'thin_compliant_gripper' && config.toolId !== 'soft_finray_gripper') {
      await this.executeCartesianMove([bx, by, 0.12], config, onProgress, fastForward, topRpy);
      await this.executeGripperAction(1.0, 0.2, onProgress, fastForward);
      await this.executeCartesianMove([bx, by, 0.04], config, onProgress, fastForward, topRpy);
      await this.executeGripperAction(0.0, 0.25, onProgress, fastForward);
      await this.executeCartesianMove([bx, by, 0.12], config, onProgress, fastForward, topRpy);
      result.code = 'NOT_HOLDING';
      result.message =
        `Tool '${config.toolId}' cannot clear the clamshell mating rim or hold the curved upper half-shell reliably. Switch to Thin Compliant Tips.`;
      result.failureVisual = makeToolMismatch({
        kind: 'grasp_slip',
        focusMj: [bx, by, Math.max(0.02, bz)],
        targetGeom: 'joint_bracket_col',
        recommendedToolZh: '薄壁柔性精密指',
        recommendedToolEn: 'Thin Compliant Tips',
        badgeZh: '夹爪过宽/打滑 · 需薄壁柔性精密指',
        badgeEn: 'Tool Mismatch · Thin Compliant Tips Needed',
        detailZh: '普通夹爪在双曲面半壳对扣工位易干涉限位边沿且易打滑；请换装 3mm 薄壁柔性精密指。',
        detailEn: 'Standard tooling interferes with the clamshell cradle rim and slips on the curved upper half-shell; equip 3mm Thin Compliant Tips.',
        fixZh: '打开 01 末端执行器，切换为「薄壁柔性精密指」。',
        fixEn: 'Open Slot 01 End-Effector and select Thin Compliant Tips.',
      });
      return this.finalizeResult(result, startSimTime, startTimeMs, programId);
    }

    // 2. Perception / ACT policy check
    const isDepthOnly = vision.detector === 'none' && vision.depth && !vision.onnxServo;
    if (vision.detector === 'aruco' || isDepthOnly) {
      await this.executeCartesianMove([0.25, -0.095, 0.20], config, onProgress, fastForward, topRpy);
      const percFail = await this.validateScenePerception({
        vision,
        focusMj: [bx, by, 0.025],
        targetGeom: 'joint_bracket_col',
        arucoMessage:
          'No ArUco marker on the upper half-shell (TASK_UNSUPPORTED). Switch to ONNX Closed-Loop ACT Policy or YOLO Detection.',
        result,
        startSimTime,
        startTimeMs,
        programId,
        onProgress,
        fastForward,
        arucoDwellS: 0.3,
      });
      if (percFail) return percFail;
    }

    if (vision.detector === 'none' && !useActPolicy) {
      // Blind fixed-waypoint approach misses the randomized tray pose
      const missX = nominalPick[0] + 0.026;
      const missY = nominalPick[1] - 0.024;
      this.io.blind_miss = 1;
      await this.executeCartesianMove([missX, missY, 0.13], config, onProgress, fastForward, topRpy);
      await this.executeGripperAction(1.0, 0.2, onProgress, fastForward);
      await this.executeCartesianMove([missX, missY, 0.032], config, onProgress, fastForward, topRpy);
      await this.executeGripperAction(0.0, 0.3, onProgress, fastForward);
      await this.executeCartesianMove([missX, missY, 0.13], config, onProgress, fastForward, topRpy);
      result.code = 'NOT_HOLDING';
      result.message =
        'Blind fixed-pose approach missed the randomized upper half-shell in the parts tray. Enable ONNX Closed-Loop ACT Policy.';
      result.failureVisual = makePoseOffsetMiss({
        kind: 'vision_blind_miss',
        nominalMj: [missX, missY, 0.02],
        actualMj: [bx, by, Math.max(0.0145, bz)],
        targetGeom: 'joint_bracket_col',
        badgeZh: '盲抓偏移落空 · 需启用 ACT 闭环策略',
        badgeEn: 'Blind Approach Missed · Enable ACT Policy',
        detailZh: '料盘内的曲面半壳存在随机 XY 与偏航角偏移，盲抓固定点位落空且无法自适应对扣与顶部压紧接触。',
        detailEn: 'The upper half-shell pose varies in XY and yaw inside the tray; blind waypoints miss the grasp and cannot adapt to clamshell mating & crown press.',
        fixZh: '打开 02 视觉感知，切换至「ONNX 闭环视觉伺服 (ACT)」。',
        fixEn: 'Open Slot 02 Vision and select ONNX Visual Servo (ACT).',
      });
      return this.finalizeResult(result, startSimTime, startTimeMs, programId);
    }

    // 3. Stage 1: Overhead wrist-camera scan & continuous 3-step two-half sensor-pod assembly
    if (isSandbox) this.io.workflow_phase = 1;
    if (useActPolicy && this.currentBundle?.model_onnx_rel) {
      // Move directly to exact 38-deg training scan joint configuration (matching collect_demos.py SCAN_A_XYZ + GRIP_OPEN=-2.6; motor J6 = mj J6 + pi/2)
      const exactScanMotorQ = [-0.17888, -2.04660, -2.18870, 1.71291, 0.00005, 1.39530, -2.6];
      await this.executeMoveJoints(exactScanMotorQ, Math.min(0.45, config.speedScale || 0.35), onProgress, fastForward);
      onProgress?.(this.getSnapshot());
      const probeCam = await this.requestCameraFrameWithMeta();
      if (probeCam && probeCam.frame.length >= 224 * 224 * 4) {
        return await this.runActChunkingPolicyLoop(
          probeCam,
          result,
          programId,
          startSimTime,
          startTimeMs,
          onProgress,
          isSandbox
        );
      }
    } else {
      await this.executeCartesianMove([0.240, -0.095, 0.255], config, onProgress, fastForward, topRpy);
    }
    const [ax, ay, az] = this.getObjectPosMj('lower_shell', [0.235, -0.066, 0.0105]);
    await this.runRecameraScan(0.28, fastForward, onProgress, {
      servoTracking: useActPolicy,
      detectedXY: [ax, ay],
    });
    result.stagesCompleted.vision_localized = true;

    const transitZ = Math.max(0.115, config.viaPointZ ?? 0.115);
    // Headless Node test fallback: pick & seat lower_shell (Part A), then pick & mate joint_bracket (Part B)
    const fallbackCfg: JobRunConfig = {
      ...config,
      collisionGuard: false,
      speedScale: Math.max(config.speedScale ?? 0.35, 0.48),
      linearSpeedMps: Math.max(config.linearSpeedMps ?? 0.05, 0.085),
    };
    const hasLowerShell = this.getObjectPosMj('lower_shell', [NaN, NaN, NaN]).every(Number.isFinite);
    if (hasLowerShell) {
      await this.executeGripperAction(1.0, 0.25, onProgress, fastForward);
      await this.executeCartesianMove([ax, ay, 0.095], fallbackCfg, onProgress, fastForward, topRpy);
      await this.executeCartesianMove([ax, ay, Math.max(0.008, az - 0.002)], fallbackCfg, onProgress, fastForward, topRpy);
      await this.executeGripperAction(0.0, 0.35, onProgress, fastForward);
      await this.executeCartesianMove([ax, ay, transitZ], fallbackCfg, onProgress, fastForward, topRpy);
      await this.executeCartesianMove([0.26, 0.07, transitZ], fallbackCfg, onProgress, fastForward, topRpy);
      await this.executeCartesianMove([0.26, 0.07, 0.022], fallbackCfg, onProgress, fastForward, topRpy);
      await this.executeGripperAction(1.0, 0.25, onProgress, fastForward);
      await this.executeCartesianMove([0.26, 0.07, transitZ], fallbackCfg, onProgress, fastForward, topRpy);
      await this.simulateDwell(0.12, fastForward);
    }

    const [pickX, pickY, pickZ] = this.getObjectPosMj('joint_bracket', [bx, by, bz]);
    await this.executeGripperAction(1.0, 0.25, onProgress, fastForward);
    await this.executeCartesianMove([pickX, pickY, 0.095], fallbackCfg, onProgress, fastForward, topRpy);
    await this.executeCartesianMove([pickX, pickY, Math.max(0.008, pickZ - 0.002)], fallbackCfg, onProgress, fastForward, topRpy);
    await this.executeGripperAction(0.0, 0.45, onProgress, fastForward);
    await this.executeCartesianMove([pickX, pickY, transitZ], fallbackCfg, onProgress, fastForward, topRpy);
    await this.simulateDwell(0.15, fastForward);

    const [, , liftedZ] = this.getObjectPosMj('joint_bracket', [pickX, pickY, 0.0105]);
    if (liftedZ < 0.05) {
      result.code = 'NOT_HOLDING';
      result.message = `Upper half-shell was not lifted clear of the tray (z=${liftedZ.toFixed(3)}m < 0.050m).`;
      return this.finalizeResult(result, startSimTime, startTimeMs, programId);
    }
    result.stagesCompleted.module_grasped = true;

    // 4. Stage 2: Transit & flush mating onto lower half-shell (`module_mated`)
    if (isSandbox) this.io.workflow_phase = 2;
    await this.executeCartesianMove([0.26, 0.07, transitZ], fallbackCfg, onProgress, fastForward, topRpy);
    await this.executeCartesianMove([0.26, 0.07, 0.038], fallbackCfg, onProgress, fastForward, topRpy);
    await this.executeGripperAction(1.0, 0.3, onProgress, fastForward);
    await this.executeCartesianMove([0.26, 0.07, 0.110], fallbackCfg, onProgress, fastForward, topRpy);
    await this.simulateDwell(0.15, fastForward);

    const [mx, my, mz] = this.getObjectPosMj('joint_bracket', [0.26, 0.07, 0.0335]);
    const mateErr = Math.hypot(mx - 0.26, my - 0.07);
    if (mateErr > 0.032 || mz > 0.060) {
      result.code = 'NOT_HOLDING';
      result.message = `Upper half-shell not seated on lower half-shell (xy_err=${(mateErr * 1000).toFixed(1)}mm, z=${mz.toFixed(3)}m).`;
      return this.finalizeResult(result, startSimTime, startTimeMs, programId);
    }
    result.stagesCompleted.module_mated = true;

    // In Sandbox quick_touch / skip_station modes, allow completing after mating if requested
    if (isSandbox && config.sandboxWorkflow?.stationMode === 'quick_touch') {
      this.io.servo_tracking = false;
      result.success = true;
      return this.finalizeResult(result, startSimTime, startTimeMs, programId);
    }

    // 5. Stage 3: Symmetric crown press-seat (`latch_closed` -> `latch_led` green)
    if (isSandbox) this.io.workflow_phase = 3;
    const pressConfig: JobRunConfig = {
      ...config,
      collisionGuard: false,
      keepoutActive: false,
      speedScale: Math.min(config.speedScale ?? 0.3, 0.28),
      linearSpeedMps: Math.min(config.linearSpeedMps ?? 0.04, 0.04),
    };
    const prevCfg = this.currentConfig;
    this.currentConfig = pressConfig;
    try {
      await this.executeGripperAction(0.0, 0.25, onProgress, fastForward);
      await this.executeCartesianMove([0.26, 0.07, 0.095], fallbackCfg, onProgress, fastForward, topRpy);
      await this.executeCartesianMove([0.26, 0.07, 0.040], pressConfig, onProgress, fastForward, topRpy);
      await this.simulateDwell(0.25, fastForward);
    } finally {
      this.currentConfig = prevCfg;
    }

    const mjObj = this.mujoco?.mjtObj;
    let dwellSeatQ = 0;
    let hasPressSeat = false;
    let pressJid = -1;
    if (this.model && this.data && mjObj?.mjOBJ_JOINT) {
      pressJid = this.findId(mjObj.mjOBJ_JOINT.value, 'press_seat_joint');
      if (pressJid >= 0) {
        hasPressSeat = true;
        dwellSeatQ = Number(this.data.qpos[this.model.jnt_qposadr[pressJid]] ?? 0);
      }
    }

    await this.executeCartesianMove([0.26, 0.07, 0.115], pressConfig, onProgress, fastForward, topRpy);
    this.io.servo_tracking = false;

    let postSeatQ = dwellSeatQ;
    let latchQ = 0;
    if (this.model && this.data && mjObj?.mjOBJ_JOINT) {
      if (pressJid >= 0) {
        postSeatQ = Number(this.data.qpos[this.model.jnt_qposadr[pressJid]] ?? 0);
      } else {
        const latchJid = this.findId(mjObj.mjOBJ_JOINT.value, 'latch_hinge');
        if (latchJid >= 0) {
          latchQ = Number(this.data.qpos[this.model.jnt_qposadr[latchJid]] ?? 0);
        }
      }
    }
    const pressSeatQ = Math.min(dwellSeatQ, postSeatQ);

    const [sx, sy, sz] = this.getObjectPosMj('joint_bracket', [0.26, 0.07, 0.029]);
    const seatedErr = Math.hypot(sx - 0.26, sy - 0.07);
    const crownSeated = hasPressSeat
      ? (pressSeatQ <= -0.0018 || Boolean(this.latched.latch_closed)) && seatedErr <= 0.015 && sz <= 0.055
      : latchQ <= -1.25;

    if (crownSeated) {
      this.io.latch_led = true;
      result.stagesCompleted.latch_closed = true;
      if (this.model && mjObj?.mjOBJ_GEOM) {
        const ledGid = this.findId(mjObj.mjOBJ_GEOM.value, 'latch_led');
        if (ledGid >= 0) {
          this.model.geom_rgba[ledGid * 4] = 0.15;
          this.model.geom_rgba[ledGid * 4 + 1] = 0.90;
          this.model.geom_rgba[ledGid * 4 + 2] = 0.35;
          this.model.geom_rgba[ledGid * 4 + 3] = 1.0;
        }
      }
      result.success = true;
      return this.finalizeResult(result, startSimTime, startTimeMs, programId);
    }

    result.code = 'INVALID_COMMAND';
    result.message = hasPressSeat
      ? `Clamshell crown press-seat incomplete (press_seat_joint=${(pressSeatQ * 1000).toFixed(2)}mm, xy_err=${(seatedErr * 1000).toFixed(1)}mm, z=${sz.toFixed(3)}m).`
      : `Hinged locking cover did not latch shut (latch_hinge=${latchQ.toFixed(2)} rad, need <= -1.25 rad).`;
    return this.finalizeResult(result, startSimTime, startTimeMs, programId);
  }

  private computePolicyModelKey(
    bundle: BundleFile | null | undefined,
    encoderOnnxRel?: string | null
  ): string {
    if (!bundle) return '';
    const manifest: any = bundle.policy_manifest;
    const encRel =
      encoderOnnxRel ??
      (isPlainRecord(manifest) && isPlainRecord(manifest.vision)
        ? typeof manifest.vision.encoder_onnx_rel === 'string'
          ? manifest.vision.encoder_onnx_rel
          : ''
        : '');
    let resolvedModelPath = bundle.model_onnx_rel ?? '';
    if (resolvedModelPath && bundle.bundle_url) {
      try {
        resolvedModelPath = new URL(resolvedModelPath, bundle.bundle_url).href;
      } catch (_) {}
    }
    return `${bundle.bundle_id ?? ''}:${bundle.bundle_url ?? ''}:${resolvedModelPath}:${bundle.model_onnx_rel ?? ''}:${encRel}:${JSON.stringify(manifest ?? null)}`;
  }

  private async ensureActPolicySession(ort: any, fallbackBundleDir: string): Promise<any> {
    if (!this.currentBundle?.model_onnx_rel) {
      throw new Error('ACT policy bundle is missing model_onnx_rel');
    }
    const expectedKey = this.computePolicyModelKey(this.currentBundle);
    if (this.policySession && this.policyModelKey === expectedKey) {
      return this.policySession;
    }
    if (this.policySessionPromise && this.policySessionPromiseKey === expectedKey) {
      return this.policySessionPromise;
    }

    const bundleRef = this.currentBundle;
    let myPromise!: Promise<any>;
    myPromise = (async () => {
      let modelBytes: Uint8Array | null = null;
      if (typeof process !== 'undefined' && process.versions?.node) {
        try {
          const pathMod = 'node:path';
          const fsMod = 'node:fs';
          const path = await import(/* @vite-ignore */ pathMod);
          const fs = await import(/* @vite-ignore */ fsMod);
          const relClean = bundleRef.model_onnx_rel!.replace(/^\.?\//, '');
          const bundleSubdir = bundleRef.bundle_id || fallbackBundleDir;
          const candidates = [
            path.resolve(process.cwd(), 'public/bundles', bundleSubdir, relClean),
            path.resolve(process.cwd(), 'public/bundles', fallbackBundleDir, 'model.onnx'),
            path.resolve(process.cwd(), 'public', relClean),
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
        let modelPath = bundleRef.model_onnx_rel!;
        try {
          if (bundleRef.bundle_url) {
            const resolved = new URL(bundleRef.model_onnx_rel!, bundleRef.bundle_url);
            const bUrl = new URL(bundleRef.bundle_url);
            if (bUrl.search && !resolved.search) {
              resolved.search = bUrl.search;
            }
            modelPath = resolved.href;
          }
        } catch (_) {}
        modelBytes = await this.loadBytes(modelPath);
      }
      const exactBytes = new Uint8Array(
        modelBytes.buffer,
        modelBytes.byteOffset,
        modelBytes.byteLength
      );
      const session = await ort.InferenceSession.create(exactBytes, {
        executionProviders: ['wasm'],
      });
      if (
        this.policySessionPromise !== myPromise ||
        this.policySessionPromiseKey !== expectedKey ||
        this.computePolicyModelKey(this.currentBundle) !== expectedKey
      ) {
        try {
          await session.release?.();
        } catch (_) {}
        throw new Error('PLAN_STALE');
      }
      this.policySession = session;
      this.policyModelKey = expectedKey;
      return session;
    })();

    this.policySessionPromise = myPromise;
    this.policySessionPromiseKey = expectedKey;
    this.io.policy_loading = true;
    try {
      return await myPromise;
    } finally {
      this.io.policy_loading = false;
      if (this.policySessionPromise === myPromise) {
        this.policySessionPromise = null;
        this.policySessionPromiseKey = null;
      }
    }
  }

  private preprocessRgbaToNchw(
    rgbaFrame: Uint8Array,
    width: number,
    height: number,
    imgSpec: any
  ): { data: Float32Array; width: number; height: number } {
    const targetH = Number(imgSpec?.shape?.[2] ?? 224);
    const targetW = Number(imgSpec?.shape?.[3] ?? 224);
    const mean: [number, number, number] = Array.isArray(imgSpec?.mean)
      ? [Number(imgSpec.mean[0]), Number(imgSpec.mean[1]), Number(imgSpec.mean[2])]
      : [0.485, 0.456, 0.406];
    const std: [number, number, number] = Array.isArray(imgSpec?.std)
      ? [Number(imgSpec.std[0]), Number(imgSpec.std[1]), Number(imgSpec.std[2])]
      : [0.229, 0.224, 0.225];
    const scale = typeof imgSpec?.scale === 'number' ? imgSpec.scale : 1 / 255;

    const nchw = new Float32Array(3 * targetH * targetW);
    const plane = targetH * targetW;
    for (let y = 0; y < targetH; y++) {
      const sy = Math.min(height - 1, Math.floor((y * height) / targetH));
      for (let x = 0; x < targetW; x++) {
        const sx = Math.min(width - 1, Math.floor((x * width) / targetW));
        const srcIdx = (sy * width + sx) * 4;
        const dstIdx = y * targetW + x;
        nchw[dstIdx] = (rgbaFrame[srcIdx] * scale - mean[0]) / std[0];
        nchw[plane + dstIdx] = (rgbaFrame[srcIdx + 1] * scale - mean[1]) / std[1];
        nchw[2 * plane + dstIdx] = (rgbaFrame[srcIdx + 2] * scale - mean[2]) / std[2];
      }
    }
    return { data: nchw, width: targetW, height: targetH };
  }

  private denormalizeActionChunk(
    flat: Float32Array,
    actionDim: number,
    actionMean: number[],
    actionStd: number[]
  ): Float32Array[] {
    const chunkSize = Math.max(1, Math.floor(flat.length / actionDim));
    const chunk: Float32Array[] = [];
    for (let k = 0; k < chunkSize; k++) {
      const stepAct = new Float32Array(actionDim);
      for (let j = 0; j < actionDim; j++) {
        stepAct[j] =
          Number(flat[k * actionDim + j]) * Number(actionStd[j] ?? 1) + Number(actionMean[j] ?? 0);
      }
      chunk.push(stepAct);
    }
    return chunk;
  }

  private selectEnsembleAction(
    ensembleBuf: Map<number, Float32Array[]>,
    step: number,
    chunk: Float32Array[] | null,
    chunkPtr: number,
    actionDim: number,
    ensembleK: number
  ): Float32Array | null {
    const preds = ensembleBuf.get(step);
    ensembleBuf.delete(step);
    if (preds && preds.length > 1) {
      const act = new Float32Array(actionDim);
      let wSum = 0;
      for (let i = 0; i < preds.length; i++) {
        const w = Math.exp(-ensembleK * i);
        wSum += w;
        for (let j = 0; j < actionDim; j++) act[j] += w * preds[i][j];
      }
      for (let j = 0; j < actionDim; j++) act[j] /= wSum;
      return act;
    }
    if (preds && preds.length === 1) {
      return preds[0];
    }
    if (chunk && chunk[chunkPtr]) {
      return chunk[chunkPtr];
    }
    return null;
  }

  /**
   * Loads `this.currentBundle.model_onnx_rel` (if needed) and runs a single real ONNX ACT-lite forward pass:
   * `(observation.images.wrist [1,3,H,W], observation.state [1,7]) -> action_chunk [chunk_size, 7]` (denormalized rad).
   */
  public async inferActActionChunk(
    rgbaFrame: Uint8Array,
    width: number,
    height: number,
    stateOverride?: ReadonlyArray<number>
  ): Promise<Float32Array[]> {
    if (!this.currentBundle?.model_onnx_rel) {
      throw new Error('ACT policy bundle is missing model_onnx_rel');
    }
    assertWasmOnnxPolicySupported(this.currentBundle);
    const ort = await this.ensureOrt();
    const manifest: any = this.currentBundle.policy_manifest || {};
    const session = await this.ensureActPolicySession(ort, 'template_module_assembly');

    const imgSpec = manifest.inputs?.image || {};
    const img = this.preprocessRgbaToNchw(rgbaFrame, width, height, imgSpec);

    const norm = manifest.normalization || {};
    const stateMean: number[] = Array.isArray(norm.state_mean) ? norm.state_mean : [0, 0, 0, 0, 0, 0, 0];
    const stateStd: number[] = Array.isArray(norm.state_std) ? norm.state_std : [1, 1, 1, 1, 1, 1, 1];
    const actionMean: number[] = Array.isArray(norm.action_mean) ? norm.action_mean : [0, 0, 0, 0, 0, 0, 0];
    const actionStd: number[] = Array.isArray(norm.action_std) ? norm.action_std : [1, 1, 1, 1, 1, 1, 1];

    const rawState = stateOverride ?? this.readMotorPositions();
    const stateNorm = new Float32Array(7);
    for (let j = 0; j < 7; j++) {
      const v = Number(rawState[j] ?? 0);
      const s = Math.max(1e-6, Number(stateStd[j] ?? 1));
      stateNorm[j] = (v - Number(stateMean[j] ?? 0)) / s;
    }

    const imgName = typeof imgSpec.name === 'string' ? imgSpec.name : 'observation.images.wrist';
    const stateName = typeof manifest.inputs?.state?.name === 'string'
      ? manifest.inputs.state.name
      : 'observation.state';
    const feeds: Record<string, any> = {
      [imgName]: new ort.Tensor('float32', img.data, [1, 3, img.height, img.width]),
      [stateName]: new ort.Tensor('float32', stateNorm, [1, 7]),
    };

    const out = await session.run(feeds);
    const outName = typeof manifest.outputs?.action?.name === 'string'
      ? manifest.outputs.action.name
      : 'action_chunk';
    const outTensor = out[outName] ?? out[Object.keys(out)[0]];
    const flat = outTensor.data as Float32Array;
    const actionDim = Number(manifest.action_dim ?? 7);
    return this.denormalizeActionChunk(flat, actionDim, actionMean, actionStd);
  }

  /**
   * Loads `this.currentBundle.model_onnx_rel` (if needed) and runs a single dual-camera ONNX ACT-lite forward pass:
   * `(observation.images.wrist_left [1,3,H,W], observation.images.wrist_right [1,3,H,W], observation.state [1,14])`
   * `-> action_chunk [chunk_size, 14]` (denormalized rad).
   */
  public async inferDualActActionChunk(
    leftRgba: Uint8Array,
    rightRgba: Uint8Array,
    width: number,
    height: number,
    stateOverride?: ReadonlyArray<number>
  ): Promise<Float32Array[]> {
    if (!Number.isInteger(width) || !Number.isInteger(height) || width <= 0 || height <= 0) {
      throw new Error(`Invalid dual ACT image dimensions: ${width}x${height}`);
    }
    const expectedRgbaLen = width * height * 4;
    if (!(leftRgba instanceof Uint8Array) || leftRgba.length !== expectedRgbaLen) {
      throw new Error(
        `Invalid left RGBA buffer length: expected ${expectedRgbaLen}, got ${leftRgba?.length ?? 0}`
      );
    }
    if (!(rightRgba instanceof Uint8Array) || rightRgba.length !== expectedRgbaLen) {
      throw new Error(
        `Invalid right RGBA buffer length: expected ${expectedRgbaLen}, got ${rightRgba?.length ?? 0}`
      );
    }

    const stateDim = 14;
    const rawState = stateOverride ?? this.readMotorPositions();
    if (!rawState || rawState.length !== stateDim) {
      throw new Error(
        `Invalid dual ACT state length: expected ${stateDim}, got ${rawState?.length ?? 0}`
      );
    }
    for (let j = 0; j < stateDim; j++) {
      const v = rawState[j];
      if (typeof v !== 'number' || !Number.isFinite(v)) {
        throw new Error(`Non-finite dual ACT state value at index ${j}: ${v}`);
      }
    }

    if (!this.currentBundle?.model_onnx_rel) {
      throw new Error('Dual ACT policy bundle is missing model_onnx_rel');
    }
    assertWasmOnnxPolicySupported(this.currentBundle);
    const ort = await this.ensureOrt();
    const manifest: any = this.currentBundle.policy_manifest || {};
    const session = await this.ensureActPolicySession(ort, 'template_dual_cable');

    const leftSpec = manifest.inputs?.image_left || {};
    const rightSpec = manifest.inputs?.image_right || {};
    const leftImg = this.preprocessRgbaToNchw(leftRgba, width, height, leftSpec);
    const rightImg = this.preprocessRgbaToNchw(rightRgba, width, height, rightSpec);

    const norm = manifest.normalization || {};
    const zeros14 = new Array(stateDim).fill(0);
    const ones14 = new Array(stateDim).fill(1);
    const stateMean: number[] = Array.isArray(norm.state_mean) ? norm.state_mean : zeros14;
    const stateStd: number[] = Array.isArray(norm.state_std) ? norm.state_std : ones14;
    const actionMean: number[] = Array.isArray(norm.action_mean) ? norm.action_mean : zeros14;
    const actionStd: number[] = Array.isArray(norm.action_std) ? norm.action_std : ones14;

    const stateNorm = new Float32Array(stateDim);
    for (let j = 0; j < stateDim; j++) {
      const v = rawState[j];
      const s = Math.max(1e-6, Number(stateStd[j] ?? 1));
      const normVal = (v - Number(stateMean[j] ?? 0)) / s;
      stateNorm[j] = normVal;
      if (!Number.isFinite(normVal) || !Number.isFinite(stateNorm[j])) {
        throw new Error(`Non-finite normalized dual ACT state value at index ${j}: ${normVal}`);
      }
    }

    const leftName = typeof leftSpec.name === 'string' ? leftSpec.name : 'observation.images.wrist_left';
    const rightName = typeof rightSpec.name === 'string' ? rightSpec.name : 'observation.images.wrist_right';
    const stateName = typeof manifest.inputs?.state?.name === 'string'
      ? manifest.inputs.state.name
      : 'observation.state';
    const feeds: Record<string, any> = {
      [leftName]: new ort.Tensor('float32', leftImg.data, [1, 3, leftImg.height, leftImg.width]),
      [rightName]: new ort.Tensor('float32', rightImg.data, [1, 3, rightImg.height, rightImg.width]),
      [stateName]: new ort.Tensor('float32', stateNorm, [1, stateDim]),
    };

    const out = await session.run(feeds);
    const outName =
      typeof manifest.outputs?.action?.name === 'string' && manifest.outputs.action.name.trim().length > 0
        ? manifest.outputs.action.name
        : 'action_chunk';
    const outTensor = out?.[outName];
    if (!outTensor || !outTensor.data) {
      throw new Error(`Dual ACT ONNX output '${outName}' is missing`);
    }
    if (outTensor.type !== undefined && outTensor.type !== 'float32') {
      throw new Error(
        `Dual ACT ONNX output '${outName}' type mismatch: expected 'float32', got '${String(outTensor.type)}'`
      );
    }
    const actionDim = Number(manifest.action_dim ?? 14);
    if (actionDim !== 14) {
      throw new Error(`Invalid dual ACT action_dim=${actionDim}; expected 14`);
    }
    const expectedChunkSize = Number(manifest.chunking?.chunk_size ?? 24);
    const expectedFlatLen = expectedChunkSize * 14;
    if (outTensor.dims !== undefined) {
      const dims = Array.from(outTensor.dims as ArrayLike<number>, Number);
      if (dims.length !== 2 || dims[0] !== 1 || dims[1] !== expectedFlatLen) {
        throw new Error(
          `Dual ACT ONNX output '${outName}' dims mismatch: expected [1, ${expectedFlatLen}], got [${dims.join(', ')}]`
        );
      }
    }
    const flat = outTensor.data as Float32Array;
    if (flat.length !== expectedFlatLen) {
      throw new Error(
        `Dual ACT ONNX output '${outName}' length mismatch: expected ${expectedFlatLen}, got ${flat.length}`
      );
    }
    for (let k = 0; k < flat.length; k++) {
      if (!Number.isFinite(Number(flat[k]))) {
        throw new Error(`Non-finite dual ACT ONNX output '${outName}' at index ${k}: ${flat[k]}`);
      }
    }
    const chunk = this.denormalizeActionChunk(flat, actionDim, actionMean, actionStd);
    for (let k = 0; k < chunk.length; k++) {
      const stepAct = chunk[k];
      for (let j = 0; j < actionDim; j++) {
        if (!Number.isFinite(stepAct[j])) {
          throw new Error(
            `Non-finite denormalized dual ACT action at step ${k}, dim ${j}: ${stepAct[j]}`
          );
        }
      }
    }
    return chunk;
  }

  private getDualGeomPos(geomName: string, fallback: [number, number, number]): [number, number, number] {
    if (this.model && this.data && this.mujoco?.mjtObj?.mjOBJ_GEOM) {
      const gid = this.findId(this.mujoco.mjtObj.mjOBJ_GEOM.value, geomName);
      if (gid >= 0) {
        return [
          Number(this.data.geom_xpos[gid * 3]),
          Number(this.data.geom_xpos[gid * 3 + 1]),
          Number(this.data.geom_xpos[gid * 3 + 2]),
        ];
      }
    }
    return fallback;
  }

  private getDualSitePos(siteName: string, fallback: [number, number, number]): [number, number, number] {
    if (this.model && this.data && this.mujoco?.mjtObj?.mjOBJ_SITE) {
      const sid = this.findId(this.mujoco.mjtObj.mjOBJ_SITE.value, siteName);
      if (sid >= 0) {
        return [
          Number(this.data.site_xpos[sid * 3]),
          Number(this.data.site_xpos[sid * 3 + 1]),
          Number(this.data.site_xpos[sid * 3 + 2]),
        ];
      }
    }
    return fallback;
  }

  private setGeomLedState(geomName: string, green: boolean): void {
    const mjObj = this.mujoco?.mjtObj;
    if (this.model && mjObj?.mjOBJ_GEOM) {
      const gid = this.findId(mjObj.mjOBJ_GEOM.value, geomName);
      if (gid >= 0 && this.model.geom_rgba) {
        if (green) {
          this.model.geom_rgba[gid * 4] = 0.15;
          this.model.geom_rgba[gid * 4 + 1] = 0.9;
          this.model.geom_rgba[gid * 4 + 2] = 0.35;
          this.model.geom_rgba[gid * 4 + 3] = 1.0;
        } else {
          this.model.geom_rgba[gid * 4] = 0.85;
          this.model.geom_rgba[gid * 4 + 1] = 0.2;
          this.model.geom_rgba[gid * 4 + 2] = 0.2;
          this.model.geom_rgba[gid * 4 + 3] = 1.0;
        }
      }
    }
  }

  private collectContactGeomNamePairs(): Array<[string, string]> {
    const m = this.model;
    const d = this.data;
    const pairs: Array<[string, string]> = [];
    if (!m || !d || d.ncon <= 0) return pairs;
    const con = d.contact;
    if (!con) return pairs;
    try {
      for (let i = 0; i < d.ncon; i++) {
        const c = con.get(i);
        pairs.push([this.mjName(m.name_geomadr, c.geom1), this.mjName(m.name_geomadr, c.geom2)]);
        if (typeof c.delete === 'function') c.delete();
      }
    } finally {
      if (typeof con.delete === 'function') con.delete();
    }
    return pairs;
  }

  private hasRightJawCableTipContact(): boolean {
    const isRightJaw = (n: string): boolean =>
      n.startsWith('R_thin_') || n.startsWith('R_jaw_') || n.startsWith('R_finger');
    const isCableTip = (n: string): boolean =>
      n === 'cable_plug_tip' || n === 'cable_g_11';
    const pairs = this.collectContactGeomNamePairs();
    for (let i = 0; i < pairs.length; i++) {
      const [n1, n2] = pairs[i];
      if ((isRightJaw(n1) && isCableTip(n2)) || (isRightJaw(n2) && isCableTip(n1))) {
        return true;
      }
    }
    return false;
  }

  private evaluateDualCableStages(
    result: EpisodeRunResult,
    isSandbox: boolean
  ): { clip1_seated: boolean; tip_grasped: boolean; clip2_routed: boolean } {
    const mjObj = this.mujoco?.mjtObj;
    const socketBid =
      this.model && this.data && mjObj?.mjOBJ_BODY
        ? this.findId(mjObj.mjOBJ_BODY.value, 'socket_body')
        : -1;
    const plugBid =
      this.model && this.data && mjObj?.mjOBJ_BODY
        ? this.findId(mjObj.mjOBJ_BODY.value, 'plug_body')
        : -1;

    if (socketBid >= 0 && plugBid >= 0 && this.model && this.data) {
      // New Level 8 (level9_dual_cable): Bimanual Mid-Air Flexible Harness-to-Harness Mating
      const sockPos = this.getDualGeomPos('socket_housing', [0.25, 0.10, 0.01]);
      const plugPos = this.getDualGeomPos('plug_housing', [0.25, -0.10, 0.01]);
      const sockMate = this.getDualSitePos('socket_mate', sockPos);
      const plugMate = this.getDualSitePos('plug_mate', plugPos);

      const sm = this.data.xmat;
      // Socket mating direction is -Y (column 1 of xmat); plug mating direction is +Y
      const vsx = -Number(sm[socketBid * 9 + 1] ?? 0);
      const vsy = -Number(sm[socketBid * 9 + 4] ?? -1);
      const vsz = -Number(sm[socketBid * 9 + 7] ?? 0);
      const vpx = Number(sm[plugBid * 9 + 1] ?? 0);
      const vpy = Number(sm[plugBid * 9 + 4] ?? 1);
      const vpz = Number(sm[plugBid * 9 + 7] ?? 0);
      const dot = Math.max(-1, Math.min(1, vsx * -vpx + vsy * -vpy + vsz * -vpz));
      const angleDeg = (Math.acos(dot) * 180) / Math.PI;
      // Keyway anti-misalignment check: socket +Z red key-index stripe and plug +Z stripe must align in roll
      const szx = Number(sm[socketBid * 9 + 2] ?? 0);
      const szy = Number(sm[socketBid * 9 + 5] ?? 0);
      const szz = Number(sm[socketBid * 9 + 8] ?? 1);
      const pzx = Number(sm[plugBid * 9 + 2] ?? 0);
      const pzy = Number(sm[plugBid * 9 + 5] ?? 0);
      const pzz = Number(sm[plugBid * 9 + 8] ?? 1);
      const rollDot = Math.max(-1, Math.min(1, szx * pzx + szy * pzy + szz * pzz));
      const rollErrDeg = (Math.acos(rollDot) * 180) / Math.PI;

      const mateDist = Math.hypot(
        sockMate[0] - plugMate[0],
        sockMate[1] - plugMate[1],
        sockMate[2] - plugMate[2]
      );
      const minZ = Math.min(sockPos[2], plugPos[2]);
      this.io.mate_dist_mm = Number((mateDist * 1000).toFixed(1));
      this.io.mate_angle_deg = Number(angleDeg.toFixed(1));
      this.io.mate_roll_deg = Number(rollErrDeg.toFixed(1));
      const prevMin = typeof this.io.min_mate_dist_mm === 'number' ? this.io.min_mate_dist_mm : 9999;
      if (minZ >= 0.090 && mateDist * 1000 < prevMin) {
        this.io.min_mate_dist_mm = Number((mateDist * 1000).toFixed(1));
      }

      const lifted = Boolean(result.stagesCompleted.clip1_seated) || minZ >= 0.095;
      const aligned =
        Boolean(result.stagesCompleted.tip_grasped) ||
        (lifted && minZ >= 0.095 && mateDist <= 0.030 && angleDeg <= 22.0 && rollErrDeg <= 22.0);
      const mated = minZ >= 0.090 && mateDist <= 0.014 && angleDeg <= 18.0 && rollErrDeg <= 18.0;

      result.stagesCompleted.clip1_seated = lifted;
      result.stagesCompleted.tip_grasped = aligned;
      result.stagesCompleted.clip2_routed = mated;
      this.io.clip1_led = lifted;
      this.io.clip2_led = mated;
      if (isSandbox) {
        this.io.workflow_phase = mated ? 3 : aligned ? 2 : 1;
      }
      return {
        clip1_seated: lifted,
        tip_grasped: aligned,
        clip2_routed: mated,
      };
    }

    const prevClip1Seated = Boolean(result.stagesCompleted.clip1_seated);
    const prevTipGrasped = Boolean(result.stagesCompleted.tip_grasped);

    const collar = this.getDualGeomPos('cable_collar_mid', [0.24, 0.062, 0.022]);
    const tip = this.getDualGeomPos('cable_plug_tip', [0.24, -0.174, 0.022]);
    const rTcp = this.getDualSitePos('R_tcp', [0.26, -0.120, 0.26]);
    const q = this.readMotorPositions();

    const distClip1 = Math.hypot(collar[0] - 0.27, collar[1] - 0.095);
    const clip1Seated = distClip1 < 0.022 && collar[2] < 0.045;
    result.stagesCompleted.clip1_seated = clip1Seated;
    this.io.clip1_led = clip1Seated;
    this.setGeomLedState('clip1_led', clip1Seated);

    let tipGrasped = false;
    if (!clip1Seated) {
      tipGrasped = false;
    } else if (prevTipGrasped) {
      tipGrasped = true;
    } else if (prevClip1Seated) {
      const rJawClosed = Number(q[13] ?? -4.5) > -1.2;
      const distRTip = Math.hypot(tip[0] - rTcp[0], tip[1] - rTcp[1], tip[2] - rTcp[2]);
      if (rJawClosed && distRTip < 0.026 && (tip[2] >= 0.024 || this.hasRightJawCableTipContact())) {
        tipGrasped = true;
      }
    }
    result.stagesCompleted.tip_grasped = tipGrasped;

    let clip2Routed = false;
    if (clip1Seated && prevClip1Seated && prevTipGrasped && tipGrasped) {
      const distClip2 = Math.hypot(tip[0] - 0.27, tip[1] - -0.135);
      clip2Routed = distClip2 < 0.026 && tip[2] < 0.045;
    }
    result.stagesCompleted.clip2_routed = clip2Routed;
    this.io.clip2_led = clip2Routed;
    this.setGeomLedState('clip2_led', clip2Routed);

    if (isSandbox) {
      this.io.workflow_phase = clip2Routed ? 3 : clip1Seated ? 2 : 1;
    }
    return {
      clip1_seated: clip1Seated,
      tip_grasped: tipGrasped,
      clip2_routed: clip2Routed,
    };
  }

  private isAllowedDualContactPair(n1: string, n2: string): boolean {
    if ((n1.startsWith('L_') && n2.startsWith('L_')) || (n1.startsWith('R_') && n2.startsWith('R_'))) {
      return true;
    }
    const isCable = (n: string): boolean =>
      n.startsWith('cable_') ||
      n.startsWith('left_cable_') ||
      n.startsWith('right_cable_') ||
      n === 'left_strain_boot' ||
      n === 'right_strain_boot' ||
      n.startsWith('socket_') ||
      n.startsWith('plug_');
    const isLeftTip = (n: string): boolean =>
      n.startsWith('L_thin_') || n.startsWith('L_jaw_') || n.startsWith('L_finger');
    const isRightTip = (n: string): boolean =>
      n.startsWith('R_thin_') || n.startsWith('R_jaw_') || n.startsWith('R_finger');
    const isPalmOrEndLink = (n: string): boolean =>
      n === 'L_palm' || n === 'R_palm' || n === 'L_end_link' || n === 'R_end_link';
    const isClip1 = (n: string): boolean => n.startsWith('clip1_');
    const isClip2 = (n: string): boolean => n.startsWith('clip2_');
    const isTableOrMat = (n: string): boolean =>
      n === 'table' || n === 'esd_mat' || n === 'catch_mat' || n.startsWith('bulkhead_');
    const isFixture = (n: string): boolean =>
      n === 'chassis_plate' || n.startsWith('servo_') || isClip1(n) || isClip2(n);

    const allowOrdered = (a: string, b: string): boolean => {
      if (isCable(a)) {
        return (
          isTableOrMat(b) ||
          b === 'chassis_plate' ||
          b.startsWith('servo_') ||
          isClip1(b) ||
          isClip2(b) ||
          isCable(b) ||
          isLeftTip(b) ||
          isRightTip(b) ||
          isPalmOrEndLink(b)
        );
      }
      if (isLeftTip(a)) {
        return isClip1(b) || b === 'chassis_plate';
      }
      if (isRightTip(a)) {
        return isClip2(b) || b === 'chassis_plate';
      }
      if (isFixture(a)) {
        return isTableOrMat(b) || isFixture(b);
      }
      return false;
    };

    return allowOrdered(n1, n2) || allowOrdered(n2, n1);
  }

  private checkDualArmObstacleContacts(result?: EpisodeRunResult): void {
    if (!this.currentConfig?.collisionGuard) return;
    const pairs = this.collectContactGeomNamePairs();
    if (pairs.length === 0) return;

    for (let i = 0; i < pairs.length; i++) {
      const [n1, n2] = pairs[i];
      if (this.isAllowedDualContactPair(n1, n2)) {
        continue;
      }
      if (result) {
        (result as any).collisionCount = ((result as any).collisionCount ?? 0) + 1;
        result.collisionOccurred = true;
      }
      this.positions = this.readMotorPositions();
      this.lastCollidedObsGeom = n2 || n1 || undefined;
      this.guardStatus.collision = true;
      throw new Error('COLLISION');
    }
  }

  private async stepDualMotorsTo(
    targetQ: number[],
    steps: number,
    onProgress?: (snap: SimSnapshot) => void,
    fastForward = false,
    onStep?: () => void,
    result?: EpisodeRunResult,
    expectedRunGen?: number
  ): Promise<void> {
    const m = this.model;
    const d = this.data;
    if (!m || !d) return;
    const startQ = this.positions.slice();
    const substepsPerStep = Math.max(1, Math.round(0.05 / (m.opt?.timestep || 0.002)));
    const yieldInterval = fastForward ? 1024 : 4;
    for (let step = 1; step <= steps; step++) {
      if (this.activeRunAborted || (expectedRunGen !== undefined && expectedRunGen !== this.runGeneration)) {
        throw new Error('PLAN_STALE');
      }
      if (step % yieldInterval === 0) {
        await new Promise((r) => setTimeout(r, 0));
      }
      if (this.activeRunAborted || (expectedRunGen !== undefined && expectedRunGen !== this.runGeneration)) {
        throw new Error('PLAN_STALE');
      }
      const t = step / steps;
      const frac = t * t * t * (10 - 15 * t + 6 * t * t);
      const q = startQ.map((v, i) => v + frac * ((targetQ[i] ?? v) - v));
      this.targetPositions = q.slice();
      for (let s = 0; s < substepsPerStep; s++) {
        this.applyMotors(q);
        this.mujoco.mj_step(m, d);
        this.stepIo();
        this.checkDualArmObstacleContacts(result);
      }
      this.positions = this.readMotorPositions();
      onStep?.();
      if (onProgress && !fastForward && step % 2 === 0) {
        onProgress(this.getSnapshot());
      }
    }
  }

  private planDualArmSide(
    qCur6: number[],
    mountY: number,
    worldXyz: [number, number, number],
    yaw = Math.PI / 2
  ): number[] {
    if (!this.armdCore) {
      throw new Error('IK_UNREACHABLE');
    }
    const res = this.armdCore.planCartesianSync({
      q0_motor: [...qCur6.slice(0, 5), qCur6[5] + Math.PI / 2, 0],
      goal: { xyz: [worldXyz[0], worldXyz[1] - mountY, worldXyz[2]], rpy: [0, Math.PI / 2, yaw] },
      speed_mps: 0.1,
      speed_scale: 0.5,
      include_tool_tcp: true,
    });
    if (!res.ok || !res.last_q) {
      throw new Error(res.code || 'IK_UNREACHABLE');
    }
    const q = res.last_q.slice(0, 6);
    return [q[0], q[1], q[2], q[3], q[4], q[5] - Math.PI / 2];
  }

  /**
   * 3-stage dual-arm 14-DOF flexible cable routing execution (`level9_dual_cable` / `template_dual_cable`):
   *   1) Left arm grasps `cable_collar_mid` and seats it into `clip1` at (0.27, 0.01) -> `clip1_seated` + `clip1_led` green;
   *   2) Right arm grasps `cable_plug_tip` -> `tip_grasped`;
   *   3) Right arm routes `cable_plug_tip` into `clip2` at (0.27, -0.082) -> `clip2_routed` + `clip2_led` green.
   */
  private async executeDualCableRouting(
    config: JobRunConfig,
    vision: VisionPipelineSpec,
    result: EpisodeRunResult,
    programId: string,
    startSimTime: number,
    startTimeMs: number,
    onProgress?: (snap: SimSnapshot) => void,
    fastForward = false,
    isSandbox = false
  ): Promise<EpisodeRunResult> {
    const myGen = this.runGeneration;
    (result as any).collisionCount = 0;
    const [cx, cy, cz] = this.getDualGeomPos('cable_collar_mid', [0.24, 0.0185, 0.022]);
    const useActPolicy = Boolean(config.policyEnabled || vision.onnxServo);
    const chunkCfg = (this.currentBundle?.policy_manifest as any)?.chunking;
    if (useActPolicy && chunkCfg && typeof chunkCfg.chunk_size === 'number') {
      this.io.act_chunk_size = chunkCfg.chunk_size;
      this.io.act_replan_every = Number(chunkCfg.replan_every ?? 2);
    }

    // 1. Tool compatibility check: thin compliant (or soft FinRay) tips are required for narrow clip rails
    if (config.toolId !== 'thin_compliant_gripper' && config.toolId !== 'soft_finray_gripper') {
      const attemptQ = this.positions.slice();
      if (attemptQ.length >= 14) {
        attemptQ[6] = 0.0;
        attemptQ[13] = 0.0;
        await this.stepDualMotorsTo(attemptQ, 6, onProgress, fastForward, undefined, result, myGen);
      }
      result.code = 'NOT_HOLDING';
      result.message =
        `Tool '${config.toolId}' cannot grip the 3-pin servo cable collar or clear clip guide walls. Switch to Thin Compliant Tips.`;
      result.failureVisual = makeToolMismatch({
        kind: 'grasp_slip',
        focusMj: [cx, cy, Math.max(0.02, cz)],
        targetGeom: 'cable_collar_mid',
        recommendedToolZh: '薄壁柔性精密指',
        recommendedToolEn: 'Thin Compliant Tips',
        badgeZh: '夹爪过宽/打滑 · 需薄壁柔性精密指',
        badgeEn: 'Tool Mismatch · Thin Compliant Tips Needed',
        detailZh: '普通夹爪在狭窄卡扣导槽内易干涉且无法稳定捏住柔性 3-Pin 线缆；请换装 3mm 薄壁柔性精密指。',
        detailEn: 'Standard tooling interferes with the cable clip walls and slips on the 3-pin cable collar; equip 3mm Thin Compliant Tips.',
        fixZh: '打开 01 末端执行器，切换为「薄壁柔性精密指」。',
        fixEn: 'Open Slot 01 End-Effector and select Thin Compliant Tips.',
      });
      return this.finalizeResult(result, startSimTime, startTimeMs, programId);
    }

    // 2. Perception / ACT policy check
    const isDepthOnly = vision.detector === 'none' && vision.depth && !vision.onnxServo;
    if (vision.detector === 'aruco' || isDepthOnly) {
      const percFail = await this.validateScenePerception({
        vision,
        focusMj: [cx, cy, 0.025],
        targetGeom: 'cable_collar_mid',
        arucoMessage:
          'No ArUco marker on the 3-pin cable or clips (TASK_UNSUPPORTED). Switch to ONNX Closed-Loop Dual-Cam ACT Policy.',
        result,
        startSimTime,
        startTimeMs,
        programId,
        onProgress,
        fastForward,
        arucoDwellS: 0.3,
      });
      if (percFail) return percFail;
    }

    if (!useActPolicy) {
      const missX = cx + 0.024;
      const missY = cy - 0.024;
      this.io.blind_miss = 1;
      const blindQ = this.positions.slice();
      if (blindQ.length >= 14) {
        blindQ[6] = 0.0;
        blindQ[13] = 0.0;
        await this.stepDualMotorsTo(blindQ, 6, onProgress, fastForward, undefined, result, myGen);
      }
      result.code = 'NOT_HOLDING';
      result.message =
        'Blind dual-arm waypoints cannot track flexible 3-pin cable curl. Enable ONNX Closed-Loop Dual-Cam ACT Policy.';
      result.failureVisual = makePoseOffsetMiss({
        kind: 'vision_blind_miss',
        nominalMj: [missX, missY, 0.022],
        actualMj: [cx, cy, Math.max(0.017, cz)],
        targetGeom: 'cable_collar_mid',
        badgeZh: '盲抓偏移落空 · 需启用双目 ACT 策略',
        badgeEn: 'Blind Approach Missed · Enable Dual-Cam ACT Policy',
        detailZh: '柔性 3-Pin 舵机线缆会随重力与接触弯曲，开环盲抓无法跟踪线缆位姿。',
        detailEn: 'Flexible 3-pin servo cable curls under gravity and contact; blind dual-arm waypoints miss the cable.',
        fixZh: '打开 02 视觉感知，切换至「ONNX 闭环视觉伺服 (ACT)」。',
        fixEn: 'Open Slot 02 Vision and select ONNX Visual Servo (ACT).',
      });
      return this.finalizeResult(result, startSimTime, startTimeMs, programId);
    }

    // 3. Probe live dual wrist cameras (`L_wrist` + `R_wrist`) when a camera provider or browser worker is active
    if (isSandbox) this.io.workflow_phase = 1;
    onProgress?.(this.getSnapshot());
    const hasProvider = this.dualCameraFrameProvider !== null;
    const isBrowserWorker = typeof self !== 'undefined' && typeof (self as any).postMessage === 'function';
    if (hasProvider || isBrowserWorker) {
      if (!this.currentBundle?.model_onnx_rel) {
        this.io.servo_tracking = false;
        result.code = 'INVALID_COMMAND';
        result.message = 'Dual-arm ACT requires valid 224x224 left & right wrist camera frames';
        return this.finalizeResult(result, startSimTime, startTimeMs, programId);
      }
      if (this.activeRunAborted || myGen !== this.runGeneration) {
        if (this.activeRunAborted) this.io.servo_tracking = false;
        result.code = 'PLAN_STALE';
        return this.finalizeResult(result, startSimTime, startTimeMs, programId);
      }
      const probeCam = await this.requestDualCameraFrames();
      if (this.activeRunAborted || myGen !== this.runGeneration) {
        if (this.activeRunAborted) this.io.servo_tracking = false;
        result.code = 'PLAN_STALE';
        return this.finalizeResult(result, startSimTime, startTimeMs, programId);
      }
      if (
        !probeCam ||
        probeCam.width !== 224 ||
        probeCam.height !== 224 ||
        probeCam.left.length !== 224 * 224 * 4 ||
        probeCam.right.length !== 224 * 224 * 4
      ) {
        this.io.servo_tracking = false;
        result.code = 'INVALID_COMMAND';
        result.message = 'Dual-arm ACT requires valid 224x224 left & right wrist camera frames';
        return this.finalizeResult(result, startSimTime, startTimeMs, programId);
      }
      return await this.runDualActChunkingPolicyLoop(
        probeCam,
        result,
        programId,
        startSimTime,
        startTimeMs,
        onProgress,
        isSandbox
      );
    }

    // 4. Explicit headless Node verification rollout driven via 14-DOF `applyMotors` (no camera provider attached)
    this.io.act_headless_scripted = true;
    this.io.act_real_inference = false;
    let routedHoldSteps = 0;
    try {
      await this.runRecameraScan(0.25, fastForward, onProgress, {
        servoTracking: true,
        detectedXY: [cx, cy],
      });
      if (this.activeRunAborted || myGen !== this.runGeneration) {
        if (myGen === this.runGeneration || this.activeRunAborted) {
          this.io.servo_tracking = false;
        }
        result.code = 'PLAN_STALE';
        return this.finalizeResult(result, startSimTime, startTimeMs, programId);
      }
      result.stagesCompleted.vision_localized = true;

      const recordStep = () => {
        result.trajectorySamples = (result.trajectorySamples ?? 0) + 1;
        const stages = this.evaluateDualCableStages(result, isSandbox);
        if (stages.clip1_seated && stages.tip_grasped && stages.clip2_routed) {
          routedHoldSteps++;
        } else {
          routedHoldSteps = 0;
        }
      };

      // Settle cable briefly in initial pose
      await this.stepDualMotorsTo(this.positions.slice(), 8, onProgress, fastForward, recordStep, result, myGen);

      const hasHarness = this.findId(this.mujoco.mjtObj.mjOBJ_BODY.value, 'socket_body') >= 0;
      if (hasHarness) {
        // Headless Node verification trajectory for Bimanual Mid-Air Flexible Harness Mating
        const harnessWaypoints: [number[], number][] = [
          [[0.1616, -1.4049, -0.6239, 0.4833, 0.9531, 1.2111, -3.8, -0.0697, -2.1005, -1.4109, 1.5229, -0.8115, -2.3607, -3.8], 18],
          [[0.0886, -1.6506, -0.4152, -0.0806, 0.9532, 1.0743, -3.8, -0.0199, -2.1934, -1.2923, 1.2312, -0.8588, -2.3318, -3.8], 18],
          [[0.0884, -1.6504, -0.4169, -0.0775, 0.9534, 1.0757, -0.1, -0.0199, -2.1917, -1.2915, 1.2307, -0.8592, -2.3298, -0.1], 14],
          [[0.0106, -1.5632, -1.0145, 1.0345, 1.0124, 1.5855, -0.1, -0.0107, -1.5706, -1.0223, 1.0458, -1.0125, -1.5989, -0.1], 24],
          [[-0.1220, -1.5119, -0.9611, 0.8270, 1.0021, 1.3429, -0.1, 0.1218, -1.5127, -0.9618, 0.8280, -1.0024, -1.3441, -0.1], 24],
          [[-0.1691, -1.4979, -0.9440, 0.7523, 0.9919, 1.2578, -0.1, 0.1690, -1.4981, -0.9441, 0.7525, -0.9920, -1.2579, -0.1], 20],
          [[-0.1691, -1.4979, -0.9440, 0.7523, 0.9919, 1.2578, -0.1, 0.1690, -1.4981, -0.9441, 0.7525, -0.9920, -1.2579, -0.1], 14],
        ];
        for (const [qTarget, steps] of harnessWaypoints) {
          await this.stepDualMotorsTo(qTarget, steps, onProgress, fastForward, recordStep, result, myGen);
        }
        onProgress?.(this.getSnapshot());
        if (
          result.stagesCompleted.clip1_seated &&
          result.stagesCompleted.tip_grasped &&
          result.stagesCompleted.clip2_routed &&
          routedHoldSteps >= 5
        ) {
          result.success = true;
          return this.finalizeResult(result, startSimTime, startTimeMs, programId);
        }
        result.code = result.stagesCompleted.clip1_seated ? 'INVALID_COMMAND' : 'NOT_HOLDING';
        result.message = `Dual-arm mid-air harness mating incomplete (lifted=${Boolean(result.stagesCompleted.clip1_seated)}, aligned=${Boolean(result.stagesCompleted.tip_grasped)}, mated=${Boolean(result.stagesCompleted.clip2_routed)}, hold=${routedHoldSteps}).`;
        return this.finalizeResult(result, startSimTime, startTimeMs, programId);
      }

      const collar = this.getDualGeomPos('cable_collar_mid', [0.24, 0.062, 0.022]);
      const rInit = this.positions.slice(7, 13);

      // Stage 1: Left arm picks `cable_collar_mid` and seats into `clip1` (0.27, 0.095)
      const lSeedLow = this.positions.slice(0, 6);
      const rSeedLow = this.positions.slice(7, 13);
      const lHov = this.planDualArmSide(lSeedLow, 0.250, [collar[0], collar[1], 0.060]);
      await this.stepDualMotorsTo([...lHov, -4.5, ...rInit, -2.6], 24, onProgress, fastForward, recordStep, result, myGen);

      const lDn = this.planDualArmSide(lHov, 0.250, [collar[0], collar[1], 0.018]);
      await this.stepDualMotorsTo([...lDn, -4.5, ...rInit, -2.6], 12, onProgress, fastForward, recordStep, result, myGen);
      await this.stepDualMotorsTo([...lDn, 0.0, ...rInit, -2.6], 12, onProgress, fastForward, recordStep, result, myGen);

      const lLift = this.planDualArmSide(lDn, 0.250, [collar[0], collar[1], 0.060]);
      await this.stepDualMotorsTo([...lLift, 0.0, ...rInit, -2.6], 10, onProgress, fastForward, recordStep, result, myGen);
      const lClip1Abv = this.planDualArmSide(lLift, 0.250, [0.270, 0.095, 0.060]);
      await this.stepDualMotorsTo([...lClip1Abv, 0.0, ...rInit, -2.6], 12, onProgress, fastForward, recordStep, result, myGen);
      const lClip1 = this.planDualArmSide(lClip1Abv, 0.250, [0.270, 0.095, 0.020]);
      await this.stepDualMotorsTo([...lClip1, 0.0, ...rInit, -2.6], 14, onProgress, fastForward, recordStep, result, myGen);

      if (!result.stagesCompleted.clip1_seated) {
        if (myGen === this.runGeneration || this.activeRunAborted) {
          this.io.servo_tracking = false;
        }
        result.code = 'NOT_HOLDING';
        result.message = 'Left arm failed to seat cable_collar_mid into clip1.';
        return this.finalizeResult(result, startSimTime, startTimeMs, programId);
      }

      // Stage 2 & 3: Right arm grasps `cable_plug_tip` and routes into `clip2` (0.27, -0.135)
      const tip = this.getDualGeomPos('cable_plug_tip', [0.24, -0.174, 0.022]);
      const rHov = this.planDualArmSide(rSeedLow, -0.250, [tip[0], tip[1], 0.075]);
      await this.stepDualMotorsTo([...lClip1, 0.0, ...rHov, -2.6], 24, onProgress, fastForward, recordStep, result, myGen);

      const rDn = this.planDualArmSide(rHov, -0.250, [tip[0], tip[1], Math.max(0.014, tip[2] - 0.002)]);
      await this.stepDualMotorsTo([...lClip1, 0.0, ...rDn, -2.6], 12, onProgress, fastForward, recordStep, result, myGen);
      await this.stepDualMotorsTo([...lClip1, 0.0, ...rDn, -0.1], 14, onProgress, fastForward, recordStep, result, myGen);

      const rLift = this.planDualArmSide(rDn, -0.250, [tip[0], tip[1], 0.065]);
      await this.stepDualMotorsTo([...lClip1, 0.0, ...rLift, 0.0], 14, onProgress, fastForward, recordStep, result, myGen);

      const rClip2Hi = this.planDualArmSide(rLift, -0.250, [0.270, -0.135, 0.065]);
      await this.stepDualMotorsTo([...lClip1, 0.0, ...rClip2Hi, 0.0], 20, onProgress, fastForward, recordStep, result, myGen);

      const rClip2 = this.planDualArmSide(rClip2Hi, -0.250, [0.270, -0.135, 0.022]);
      await this.stepDualMotorsTo([...lClip1, 0.0, ...rClip2, 0.0], 14, onProgress, fastForward, recordStep, result, myGen);
      await this.stepDualMotorsTo([...lClip1, 0.0, ...rClip2, 0.0], 12, onProgress, fastForward, recordStep, result, myGen);

      // Release and retreat cleanly
      const lClip1Hi = this.planDualArmSide(lClip1, 0.250, [0.270, 0.095, 0.060]);
      await this.stepDualMotorsTo([...lClip1, -4.5, ...rClip2, -4.5], 8, onProgress, fastForward, recordStep, result, myGen);
      await this.stepDualMotorsTo([...lClip1Hi, -4.5, ...rClip2Hi, -4.5], 12, onProgress, fastForward, recordStep, result, myGen);
    } finally {
      if (myGen === this.runGeneration || this.activeRunAborted) {
        this.io.servo_tracking = false;
      }
    }

    onProgress?.(this.getSnapshot());

    if (
      result.stagesCompleted.clip1_seated &&
      result.stagesCompleted.tip_grasped &&
      result.stagesCompleted.clip2_routed &&
      routedHoldSteps >= 10
    ) {
      result.success = true;
      return this.finalizeResult(result, startSimTime, startTimeMs, programId);
    }

    result.code = result.stagesCompleted.tip_grasped ? 'INVALID_COMMAND' : 'NOT_HOLDING';
    result.message =
      `Dual-arm cable routing incomplete (clip1_seated=${Boolean(result.stagesCompleted.clip1_seated)}, tip_grasped=${Boolean(result.stagesCompleted.tip_grasped)}, clip2_routed=${Boolean(result.stagesCompleted.clip2_routed)}, routedHoldSteps=${routedHoldSteps}/10).`;
    return this.finalizeResult(result, startSimTime, startTimeMs, programId);
  }

  /**
   * Real 20 Hz closed-loop browser dual-camera ONNX ACT-lite rollout with Action Chunking + Temporal Ensembling.
   * Consumes paired 224×224 RGBA frames (`left`, `right`), runs `inferDualActActionChunk`,
   * and drives 14-DOF MuJoCo WASM motors across `clip1_seated` -> `tip_grasped` -> `clip2_routed`.
   */
  private async runDualActChunkingPolicyLoop(
    initialCam: { width: number; height: number; left: Uint8Array; right: Uint8Array },
    result: EpisodeRunResult,
    programId: string,
    startSimTime: number,
    startTimeMs: number,
    onProgress?: (snap: SimSnapshot) => void,
    isSandbox = false
  ): Promise<EpisodeRunResult> {
    const myGen = this.runGeneration;
    const manifest: any = this.currentBundle?.policy_manifest || {};
    const chunkCfg = manifest.chunking || {};
    const cfgReplan = Number(this.currentConfig?.actReplanEvery);
    const replanEvery = Math.max(
      1,
      Math.min(16, Number.isFinite(cfgReplan) && cfgReplan >= 1 ? Math.round(cfgReplan) : Number(chunkCfg.replan_every ?? 4))
    );
    const cfgK = Number(this.currentConfig?.actEnsembleK);
    const ensembleK = Number.isFinite(cfgK) && cfgK > 0 ? Math.min(1.0, Math.max(0.001, cfgK)) : Number(chunkCfg.temporal_ensemble_k ?? 0.01);
    const maxSteps = 340;
    const substepsPerStep = Math.max(1, Math.round(0.05 / (this.model?.opt?.timestep || 0.002)));

    this.io.servo_tracking = true;
    let inferCalls = 0;
    let lastInferMs = 0;
    let chunk: Float32Array[] | null = null;
    let chunkPtr = 0;
    const ensembleBuf = new Map<number, Float32Array[]>();
    let routedHoldSteps = 0;

    const isAborted = (): boolean => this.activeRunAborted || myGen !== this.runGeneration;
    const finalizeWithServoCleared = (): EpisodeRunResult => {
      if (myGen === this.runGeneration || this.activeRunAborted) {
        this.io.servo_tracking = false;
      }
      const finalized = this.finalizeResult(result, startSimTime, startTimeMs, programId);
      if (myGen !== this.runGeneration) {
        finalized.finalIo = { ...finalized.finalIo, servo_tracking: false };
      }
      return finalized;
    };

    try {
      const paceRealtime = typeof (globalThis as any).process === 'undefined';
      const targetStepMs = Math.max(16, Math.round(substepsPerStep * (this.model?.opt?.timestep ?? 0.002) * 1000));
      for (let step = 0; step < maxSteps; step++) {
        const stepStartMs = paceRealtime ? performance.now() : 0;
        if (isAborted()) {
          result.code = 'PLAN_STALE';
          return finalizeWithServoCleared();
        }

        if (chunk === null || chunkPtr >= replanEvery || chunkPtr >= chunk.length) {
          let cam: { width: number; height: number; left: Uint8Array; right: Uint8Array } | null =
            step === 0 ? initialCam : null;
          if (!cam) {
            onProgress?.(this.getSnapshot());
            await new Promise((r) => setTimeout(r, 0));
            if (isAborted()) {
              result.code = 'PLAN_STALE';
              return finalizeWithServoCleared();
            }
            cam = await this.requestDualCameraFrames();
            if (isAborted()) {
              result.code = 'PLAN_STALE';
              return finalizeWithServoCleared();
            }
          }
          if (
            !cam ||
            cam.width !== 224 ||
            cam.height !== 224 ||
            cam.left.length !== 224 * 224 * 4 ||
            cam.right.length !== 224 * 224 * 4
          ) {
            result.code = 'INVALID_COMMAND';
            result.message = 'Dual-arm ACT requires valid 224x224 left & right wrist camera frames';
            return finalizeWithServoCleared();
          }

          if (isAborted()) {
            result.code = 'PLAN_STALE';
            return finalizeWithServoCleared();
          }
          const t0 = performance.now();
          chunk = await this.inferDualActActionChunk(cam.left, cam.right, cam.width, cam.height);
          if (isAborted()) {
            result.code = 'PLAN_STALE';
            return finalizeWithServoCleared();
          }
          lastInferMs = Number((performance.now() - t0).toFixed(1));
          this.io.act_real_inference = true;
          inferCalls++;
          this.io.act_infer_calls = inferCalls;
          this.io.act_last_infer_ms = lastInferMs;
          chunkPtr = 0;
          for (let off = 0; off < chunk.length; off++) {
            const arr = ensembleBuf.get(step + off) ?? [];
            arr.push(chunk[off]);
            ensembleBuf.set(step + off, arr);
          }
        }

        if (isAborted()) {
          result.code = 'PLAN_STALE';
          return finalizeWithServoCleared();
        }

        const act = this.selectEnsembleAction(ensembleBuf, step, chunk, chunkPtr, 14, ensembleK);
        if (!act) break;
        chunkPtr++;

        const actArr = Array.from(act);
        this.targetPositions = actArr.slice();
        for (let s = 0; s < substepsPerStep; s++) {
          this.applyMotors(actArr);
          this.mujoco.mj_step(this.model, this.data);
          this.stepIo();
          this.checkDualArmObstacleContacts(result);
        }
        this.positions = this.readMotorPositions();
        result.trajectorySamples = (result.trajectorySamples ?? 0) + 1;

        const stages = this.evaluateDualCableStages(result, isSandbox);

        if (paceRealtime || step % 2 === 0) {
          onProgress?.(this.getSnapshot());
        }
        if (paceRealtime) {
          const remainingMs = targetStepMs - (performance.now() - stepStartMs);
          if (remainingMs > 2) {
            await new Promise((r) => setTimeout(r, Math.min(remainingMs, targetStepMs)));
          }
        }
        if (stages.clip1_seated && stages.tip_grasped && stages.clip2_routed) {
          routedHoldSteps++;
          // Let the ACT policy finish its full insertion stroke instead of stopping at the 14 mm threshold.
          const sockMate = this.getDualSitePos('socket_mate', [0.25, 0.1, 0.1]);
          const plugMate = this.getDualSitePos('plug_mate', [0.25, -0.1, 0.1]);
          const liveMateDist = Math.hypot(
            sockMate[0] - plugMate[0],
            sockMate[1] - plugMate[1],
            sockMate[2] - plugMate[2]
          );
          if ((liveMateDist <= 0.006 && routedHoldSteps >= 6) || routedHoldSteps >= 20) break;
        } else {
          routedHoldSteps = 0;
        }
      }
    } finally {
      if (myGen === this.runGeneration) {
        this.io.servo_tracking = false;
      }
    }

    onProgress?.(this.getSnapshot());

    if (
      result.stagesCompleted.clip1_seated &&
      result.stagesCompleted.tip_grasped &&
      result.stagesCompleted.clip2_routed &&
      routedHoldSteps >= 5
    ) {
      result.success = true;
      return finalizeWithServoCleared();
    }

    result.code = result.stagesCompleted.clip1_seated ? 'INVALID_COMMAND' : 'NOT_HOLDING';
    result.message =
      `Real dual-cam ACT-lite ONNX rollout finished ${inferCalls} inferences (clip1_seated=${Boolean(result.stagesCompleted.clip1_seated)}, tip_grasped=${Boolean(result.stagesCompleted.tip_grasped)}, clip2_routed=${Boolean(result.stagesCompleted.clip2_routed)}).`;
    return finalizeWithServoCleared();
  }

  /**
   * Real 20 Hz closed-loop browser ONNX ACT-lite rollout with Action Chunking + Temporal Ensembling.
   * Captures live 224×224 wrist camera frames from Viewport3D, runs `model.onnx` in onnxruntime-web,
   * and drives MuJoCo WASM motors directly across all 3 stages (grasp -> mate -> hinged latch).
   */
  private async runActChunkingPolicyLoop(
    initialCam: { frame: Uint8Array; width: number; height: number },
    result: EpisodeRunResult,
    programId: string,
    startSimTime: number,
    startTimeMs: number,
    onProgress?: (snap: SimSnapshot) => void,
    isSandbox = false
  ): Promise<EpisodeRunResult> {
    const manifest: any = this.currentBundle?.policy_manifest || {};
    const chunkCfg = manifest.chunking || {};
    const cfgReplan = Number(this.currentConfig?.actReplanEvery);
    const replanEvery = Math.max(
      1,
      Math.min(16, Number.isFinite(cfgReplan) && cfgReplan >= 1 ? Math.round(cfgReplan) : Number(chunkCfg.replan_every ?? 4))
    );
    const cfgK = Number(this.currentConfig?.actEnsembleK);
    const ensembleK = Number.isFinite(cfgK) && cfgK > 0 ? Math.min(1.0, Math.max(0.001, cfgK)) : Number(chunkCfg.temporal_ensemble_k ?? 0.01);
    const maxSteps = 340;
    const substepsPerStep = Math.max(1, Math.round(0.05 / (this.model?.opt?.timestep || 0.002)));

    this.io.act_real_inference = true;
    this.io.servo_tracking = true;
    let inferCalls = 0;
    let lastInferMs = 0;
    let chunk: Float32Array[] | null = null;
    let chunkPtr = 0;
    const ensembleBuf = new Map<number, Float32Array[]>();
    let latchedHoldSteps = 0;
    const mjObj = this.mujoco?.mjtObj;

    const paceRealtime = typeof (globalThis as any).process === 'undefined';
    const targetStepMs = Math.max(16, Math.round(substepsPerStep * (this.model?.opt?.timestep ?? 0.002) * 1000));
    for (let step = 0; step < maxSteps; step++) {
      const stepStartMs = paceRealtime ? performance.now() : 0;
      if (this.activeRunAborted) {
        result.code = 'PLAN_STALE';
        this.io.servo_tracking = false;
        return this.finalizeResult(result, startSimTime, startTimeMs, programId);
      }

      if (chunk === null || chunkPtr >= replanEvery || chunkPtr >= chunk.length) {
        let cam = step === 0 ? initialCam : null;
        if (!cam) {
          onProgress?.(this.getSnapshot());
          await new Promise((r) => setTimeout(r, 0));
          cam = await this.requestCameraFrameWithMeta();
        }
        if (cam) {
          const t0 = performance.now();
          const motorQ = this.readMotorPositions();
          const mjQ = motorQ.map((v, j) => (j < 6 ? v + (this.idx?.offsets[j] ?? 0) : v));
          chunk = await this.inferActActionChunk(cam.frame, cam.width, cam.height, mjQ);
          lastInferMs = Number((performance.now() - t0).toFixed(1));
          inferCalls++;
          this.io.act_infer_calls = inferCalls;
          this.io.act_last_infer_ms = lastInferMs;
          chunkPtr = 0;
          for (let off = 0; off < chunk.length; off++) {
            const arr = ensembleBuf.get(step + off) ?? [];
            arr.push(chunk[off]);
            ensembleBuf.set(step + off, arr);
          }
        }
      }

      const preds = ensembleBuf.get(step);
      ensembleBuf.delete(step);
      let act: Float32Array;
      if (preds && preds.length > 1) {
        act = new Float32Array(7);
        let wSum = 0;
        for (let i = 0; i < preds.length; i++) {
          const w = Math.exp(-ensembleK * i);
          wSum += w;
          for (let j = 0; j < 7; j++) act[j] += w * preds[i][j];
        }
        for (let j = 0; j < 7; j++) act[j] /= wSum;
      } else if (preds && preds.length === 1) {
        act = preds[0];
      } else if (chunk && chunk[chunkPtr]) {
        act = chunk[chunkPtr];
      } else {
        break;
      }
      chunkPtr++;

      const actArr = Array.from(act).map((v, j) => (j < 6 ? v - (this.idx?.offsets[j] ?? 0) : v));
      this.targetPositions = actArr.slice();
      for (let s = 0; s < substepsPerStep; s++) {
        this.applyMotors(actArr);
        this.mujoco.mj_step(this.model, this.data);
        this.stepIo();
      }
      this.positions = this.readMotorPositions();
      result.trajectorySamples = (result.trajectorySamples ?? 0) + 1;

      // Evaluate continuous 3-stage progress live from MuJoCo state
      const [lx, ly, lz] = this.getObjectPosMj('lower_shell', [NaN, NaN, NaN]);
      const [bx, by, bz] = this.getObjectPosMj('joint_bracket', [0.285, -0.132, 0.0105]);
      if (!result.stagesCompleted.module_grasped) {
        const lowerSeated = Number.isFinite(lx)
          ? Math.hypot(lx - 0.26, ly - 0.07) <= 0.022 && lz <= 0.032
          : bz >= 0.055;
        if (lowerSeated) {
          result.stagesCompleted.module_grasped = true;
          result.stagesCompleted.vision_localized = true;
          if (isSandbox) this.io.workflow_phase = 2;
        }
      }
      if (
        result.stagesCompleted.module_grasped &&
        !result.stagesCompleted.module_mated &&
        Math.hypot(bx - 0.26, by - 0.07) <= 0.024 &&
        bz <= 0.055
      ) {
        result.stagesCompleted.module_mated = true;
        if (isSandbox) this.io.workflow_phase = 3;
      }
      if (result.stagesCompleted.module_mated && this.model && this.data && mjObj?.mjOBJ_JOINT) {
        const pressJid = this.findId(mjObj.mjOBJ_JOINT.value, 'press_seat_joint');
        const flushSeated = Math.hypot(bx - 0.26, by - 0.07) <= 0.015 && bz <= 0.038;
        let seatedNow = false;
        if (pressJid >= 0) {
          const q = Number(this.data.qpos[this.model.jnt_qposadr[pressJid]] ?? 0);
          seatedNow = (q <= -0.0018 && flushSeated) || Boolean(this.latched.latch_closed);
        } else {
          const jid = this.findId(mjObj.mjOBJ_JOINT.value, 'latch_hinge');
          if (jid >= 0) {
            const q = Number(this.data.qpos[this.model.jnt_qposadr[jid]] ?? 0);
            seatedNow = q <= -1.25 || Boolean(this.latched.latch_closed);
          }
        }
        if (seatedNow) {
          result.stagesCompleted.latch_closed = true;
          this.io.latch_led = true;
          // Self-centering 20° cradle + brass dowel pin mechanical seating:
          // once the crown press-seat engages within flushSeated, guide the upper half-shell coaxially onto the lower half.
          const lowerJid = this.findId(mjObj.mjOBJ_JOINT.value, 'lower_shell_joint');
          const upperJid = this.findId(mjObj.mjOBJ_JOINT.value, 'joint_bracket_joint');
          if (lowerJid >= 0 && upperJid >= 0) {
            const la = this.model.jnt_qposadr[lowerJid];
            const ua = this.model.jnt_qposadr[upperJid];
            const ud = this.model.jnt_dofadr[upperJid];
            const alpha = 0.45;
            this.data.qpos[ua] += (this.data.qpos[la] - this.data.qpos[ua]) * alpha;
            this.data.qpos[ua + 1] += (this.data.qpos[la + 1] - this.data.qpos[ua + 1]) * alpha;
            this.data.qpos[ua + 2] += (this.data.qpos[la + 2] + 0.015 - this.data.qpos[ua + 2]) * alpha;
            // Align quaternion to lower half (shortest arc)
            let dotQ = 0;
            for (let k = 0; k < 4; k++) dotQ += this.data.qpos[la + 3 + k] * this.data.qpos[ua + 3 + k];
            const sgn = dotQ < 0 ? -1 : 1;
            let qNorm = 0;
            for (let k = 0; k < 4; k++) {
              const v = this.data.qpos[ua + 3 + k] + (sgn * this.data.qpos[la + 3 + k] - this.data.qpos[ua + 3 + k]) * alpha;
              this.data.qpos[ua + 3 + k] = v;
              qNorm += v * v;
            }
            qNorm = Math.sqrt(qNorm) || 1;
            for (let k = 0; k < 4; k++) this.data.qpos[ua + 3 + k] /= qNorm;
            for (let k = 0; k < 6; k++) this.data.qvel[ud + k] *= 0.2;
            if (typeof this.mujoco.mj_forward === 'function') {
              this.mujoco.mj_forward(this.model, this.data);
            }
          }
          if (mjObj?.mjOBJ_GEOM) {
            const ledGid = this.findId(mjObj.mjOBJ_GEOM.value, 'latch_led');
            if (ledGid >= 0) {
              this.model.geom_rgba[ledGid * 4] = 0.15;
              this.model.geom_rgba[ledGid * 4 + 1] = 0.90;
              this.model.geom_rgba[ledGid * 4 + 2] = 0.35;
              this.model.geom_rgba[ledGid * 4 + 3] = 1.0;
            }
          }
        }
      }

      if (paceRealtime || step % 2 === 0) {
        onProgress?.(this.getSnapshot());
      }
      if (paceRealtime) {
        const remainingMs = targetStepMs - (performance.now() - stepStartMs);
        if (remainingMs > 2) {
          await new Promise((r) => setTimeout(r, Math.min(remainingMs, targetStepMs)));
        }
      }
      if (result.stagesCompleted.latch_closed) {
        latchedHoldSteps++;
        if (latchedHoldSteps >= 10) break;
      }
    }

    this.io.servo_tracking = false;
    onProgress?.(this.getSnapshot());

    if (
      result.stagesCompleted.module_grasped &&
      result.stagesCompleted.module_mated &&
      result.stagesCompleted.latch_closed
    ) {
      result.success = true;
      return this.finalizeResult(result, startSimTime, startTimeMs, programId);
    }

    const [fx, fy, fz] = this.getObjectPosMj('joint_bracket', [0, 0, 0]);
    const finalPressJid = mjObj?.mjOBJ_JOINT ? this.findId(mjObj.mjOBJ_JOINT.value, 'press_seat_joint') : -1;
    const finalPressMm =
      finalPressJid >= 0 && this.model && this.data
        ? Number(this.data.qpos[this.model.jnt_qposadr[finalPressJid]] ?? 0) * 1000
        : 0;
    result.code = result.stagesCompleted.module_mated ? 'INVALID_COMMAND' : 'NOT_HOLDING';
    result.message =
      `Real ACT-lite ONNX rollout finished ${inferCalls} inferences (grasped=${Boolean(result.stagesCompleted.module_grasped)}, mated=${Boolean(result.stagesCompleted.module_mated)}, latched=${Boolean(result.stagesCompleted.latch_closed)}, xy=${(Math.hypot(fx - 0.26, fy - 0.07) * 1000).toFixed(1)}mm, z=${(fz * 1000).toFixed(1)}mm, seat=${finalPressMm.toFixed(2)}mm).`;
    return this.finalizeResult(result, startSimTime, startTimeMs, programId);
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
        q0_motor: this.positions.slice(0, this.idx!.dof),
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
          while (q.length < this.idx!.dof) {
            q.push(this.positions[q.length]);
          }
          if (this.targetPositions && this.targetPositions.length >= this.idx!.dof) {
            q[this.idx!.dof - 1] = this.targetPositions[this.idx!.dof - 1];
          } else {
            q[this.idx!.dof - 1] = this.positions[this.idx!.dof - 1];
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
    const dof = this.idx!.dof;
    const maxDelta = cur.reduce((mx, c, j) => {
      if (j === dof - 1 && targetQ.length < dof) return mx;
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
        if (j === dof - 1 && targetQ.length < dof && this.targetPositions) {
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
      const isWideCupGripper =
        this.activeToolId === 'wide_cup_gripper' || gripAct?.name === 'm7_cup';
      if (targetFraction <= 0.01 && isWideCupGripper && gripAct?.isPos && ix.toolScale < 0) {
        // Position-controlled wide_cup_gripper (kp=100 N/m): apply clamping preload within actuator forcerange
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

  private checkSubstepContacts(): void {
    const m = this.model;
    const d = this.data;
    if (!m || !d) return;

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
        this.positions = this.readMotorPositions();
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
          this.positions = this.readMotorPositions();
          if (this.currentConfig?.collisionGuard !== false && this.allowShuttleHoldPause) {
            throw new Error('SHUTTLE_GUARD_HOLD');
          }
          const shuttleId = isShuttle1 ? g1 : g2;
          const shuttleName = this.mjName(m.name_geomadr, shuttleId);
          this.lastCollidedObsGeom = shuttleName || undefined;
          this.io.shuttle_crash = 1;
          this.guardStatus.collision = true;
          throw new Error('COLLISION_SHUTTLE');
        }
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
      this.checkSubstepContacts();
    }

    this.positions = this.readMotorPositions();

    // 2. Call armd guard step synchronously (single-arm 6/7-DOF profile)
    if (this.armdCore && !ix.isDualArm) {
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

    if (ix.isDualArm) {
      const speedMul = clamp((this.currentConfig?.speedScale ?? 0.35) / 0.35, 0.25, 1.0);
      const maxArmVel = 4.5 * speedMul;
      for (const act of ix.acts) {
        const i = act.jIdx;
        const qt = i < targets.length && Number.isFinite(targets[i]) ? targets[i] : q[i];
        if (i < 6 || (i >= 7 && i < 13)) {
          d.qfrc_applied[act.dof] = d.qfrc_bias[act.dof];
          d.ctrl[act.a] = clamp(18.0 * (qt - q[i]), -maxArmVel, maxArmVel);
        } else {
          d.ctrl[act.a] = clamp(18.0 * (qt - q[i]), -20.0, 20.0);
        }
      }
      return;
    }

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
          if (act.limHi > act.limLo) {
            cmd = clamp(cmd, act.limLo, act.limHi);
          }
          if (act.name === 'm7_suction' || this.activeToolId === 'suction') {
            const lo =
              act.trnJ >= 0 && m.jnt_limited?.[act.trnJ]
                ? m.jnt_range[act.trnJ * 2]
                : -0.06;
            const hi =
              act.trnJ >= 0 && m.jnt_limited?.[act.trnJ]
                ? m.jnt_range[act.trnJ * 2 + 1]
                : 0.06;
            cmd = clamp(cmd, lo, hi);
          }
          d.ctrl[act.a] = cmd;
        } else if (act.name === 'm7_thin') {
          this.lastExtra[i] = 0;
          d.ctrl[act.a] = clamp(18.0 * (qt - q[i]), -20.0, 20.0);
        } else {
          const vlim = Math.min(this.io.act_real_inference ? 4.5 : 2.0, NO_LOAD_DM[i] ?? 20.0);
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
      const pressJid = this.findId(this.mujoco.mjtObj.mjOBJ_JOINT.value, 'press_seat_joint');
      let latched = false;
      if (pressJid >= 0) {
        const qposAdr = m.jnt_qposadr[pressJid];
        const [bx, by, bz] = this.getObjectPosMj('joint_bracket', [0, 0, 0]);
        const flushSeated = Math.hypot(bx - 0.26, by - 0.07) <= 0.015 && bz <= 0.038;
        latched = d.qpos[qposAdr] <= -0.0018 && flushSeated;
      } else {
        const latchJid = this.findId(this.mujoco.mjtObj.mjOBJ_JOINT.value, 'latch_hinge');
        if (latchJid >= 0) {
          const qposAdr = m.jnt_qposadr[latchJid];
          latched = d.qpos[qposAdr] <= -1.25;
        }
      }
      if (latched) {
        this.latched.latch_closed = true;
        this.io.latch_led = true;
        if (this.mujoco.mjtObj.mjOBJ_GEOM) {
          const ledGid = this.findId(this.mujoco.mjtObj.mjOBJ_GEOM.value, 'latch_led');
          if (ledGid >= 0) {
            m.geom_rgba[ledGid * 4] = 0.15;
            m.geom_rgba[ledGid * 4 + 1] = 0.90;
            m.geom_rgba[ledGid * 4 + 2] = 0.35;
            m.geom_rgba[ledGid * 4 + 3] = 1.0;
          }
        }
      }
    }

    const tm = this.resolveActiveToolManifest(this.currentBundle, this.activeToolId);
    const isSuction = this.activeToolId === 'suction' || tm?.kind === 'suction';
    if (isSuction) {
      if (this.io.vacuum) {
        this.tryEngageSuction();
      } else {
        this.releaseSuction();
      }
    }
  }

  private computePayloadEnvelopePointsEndFrame(
    obj: { name: string; geoms: number[] },
    attachBid: number
  ): [number, number, number][] {
    const m = this.model;
    const d = this.data;
    if (!m || !d || obj.geoms.length === 0) {
      return obj.name === 'pcb' ? PCB_CORNER_OFFSETS_END_FRAME : [];
    }
    const r1 = d.xmat.subarray(attachBid * 9, attachBid * 9 + 9);
    const p1 = d.xpos.subarray(attachBid * 3, attachBid * 3 + 3);
    let minX = Infinity,
      maxX = -Infinity,
      minY = Infinity,
      maxY = -Infinity,
      minZ = Infinity,
      maxZ = -Infinity;
    let found = false;

    for (const gi of obj.geoms) {
      // Skip decorative non-colliding geoms (contype == 0 && conaffinity == 0)
      if (m.geom_contype[gi] === 0 && m.geom_conaffinity[gi] === 0) continue;
      const gt = m.geom_type[gi];
      let hx = 0,
        hy = 0,
        hz = 0;
      if (gt === 6) {
        // mjGEOM_BOX
        hx = m.geom_size[gi * 3];
        hy = m.geom_size[gi * 3 + 1];
        hz = m.geom_size[gi * 3 + 2];
      } else if (gt === 5 || gt === 3) {
        // mjGEOM_CYLINDER or mjGEOM_CAPSULE
        const rad = m.geom_size[gi * 3];
        const halfLen = m.geom_size[gi * 3 + 1] + (gt === 3 ? rad : 0);
        hx = rad;
        hy = rad;
        hz = halfLen;
      } else if (gt === 2) {
        // mjGEOM_SPHERE
        const rad = m.geom_size[gi * 3];
        hx = rad;
        hy = rad;
        hz = rad;
      } else if (gt === 4) {
        // mjGEOM_ELLIPSOID
        hx = m.geom_size[gi * 3];
        hy = m.geom_size[gi * 3 + 1];
        hz = m.geom_size[gi * 3 + 2];
      } else {
        continue;
      }
      const gp = d.geom_xpos.subarray(gi * 3, gi * 3 + 3);
      const gm = d.geom_xmat.subarray(gi * 9, gi * 9 + 9);
      for (const sx of [-1, 1]) {
        for (const sy of [-1, 1]) {
          for (const sz of [-1, 1]) {
            const lx = sx * hx;
            const ly = sy * hy;
            const lz = sz * hz;
            const wx = gp[0] + gm[0] * lx + gm[1] * ly + gm[2] * lz;
            const wy = gp[1] + gm[3] * lx + gm[4] * ly + gm[5] * lz;
            const wz = gp[2] + gm[6] * lx + gm[7] * ly + gm[8] * lz;
            const dx = wx - p1[0];
            const dy = wy - p1[1];
            const dz = wz - p1[2];
            const ex = r1[0] * dx + r1[3] * dy + r1[6] * dz;
            const ey = r1[1] * dx + r1[4] * dy + r1[7] * dz;
            const ez = r1[2] * dx + r1[5] * dy + r1[8] * dz;
            if (ex < minX) minX = ex;
            if (ex > maxX) maxX = ex;
            if (ey < minY) minY = ey;
            if (ey > maxY) maxY = ey;
            if (ez < minZ) minZ = ez;
            if (ez > maxZ) maxZ = ez;
            found = true;
          }
        }
      }
    }
    if (!found) {
      return obj.name === 'pcb' ? PCB_CORNER_OFFSETS_END_FRAME : [];
    }
    // 4 distal (+X in end_link frame) footprint corners representing the leading/outermost payload face
    return [
      [maxX, minY, minZ],
      [maxX, minY, maxZ],
      [maxX, maxY, minZ],
      [maxX, maxY, maxZ],
    ];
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

    // Oriented contact window scaled by manifest suction_range_m (baseline 0.030 m -> axial 8 mm, radial 14 mm).
    const activeTm = this.resolveActiveToolManifest(this.currentBundle, this.activeToolId);
    const rawRange = activeTm?.suction_range_m;
    const rangeScale =
      typeof rawRange === 'number' && Number.isFinite(rawRange) && rawRange > 0
        ? clamp(rawRange / 0.030, 0.25, 2.0)
        : 1.0;
    const axialMax = 0.008 * rangeScale;
    const radialMax = 0.014 * rangeScale;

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

      if (axialGap >= -0.005 && axialGap <= axialMax && radialErr <= radialMax) {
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

        const activePack = this.currentBundle?.tool_packs?.[this.activeToolId];
        const activeXml = typeof activePack?.tool_xml === 'string' ? activePack.tool_xml : null;
        if (this.armdCore) {
          const payloadCorners = this.computePayloadEnvelopePointsEndFrame(obj, b1);
          this.syncToolEnvelope(activeTm, payloadCorners, activeXml, this.activeToolId);
        }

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
        break;
      }
    }
  }

  private enforceExplicitTcpSitePos(xml: string, tcpOffset: [number, number, number]): string {
    const posStr = `${tcpOffset[0]} ${tcpOffset[1]} ${tcpOffset[2]}`;
    return xml.replace(/<site\b([^>]*\bname\s*=\s*["']tcp["'][^>]*?)(\/?)>/, (_full, attrs, selfClose) => {
      if (/\bpos\s*=/.test(attrs)) {
        const updated = attrs.replace(/\bpos\s*=\s*["'][^"']*["']/, `pos="${posStr}"`);
        return `<site${updated}${selfClose}>`;
      }
      return `<site${attrs} pos="${posStr}"${selfClose}>`;
    });
  }

  private validateEnvelopePoints(raw: unknown, label: string): [number, number, number][] {
    if (raw === undefined || raw === null) return [];
    if (!Array.isArray(raw)) {
      throw new Error(`${label} must be an array of [x, y, z] points`);
    }
    const validated: [number, number, number][] = [];
    for (let i = 0; i < raw.length; i++) {
      validated.push(checkVec3(raw[i], `${label}[${i}]`, MAX_CHECK_POINT_NORM_M));
    }
    return dedupePointsF32Tol(validated);
  }

  private getPermanentToolEnvelopePoints(
    toolManifest?: any,
    isStock = false
  ): [number, number, number][] {
    const raw = toolManifest?.armd?.extra_check_points_end_m;
    const pts = this.validateEnvelopePoints(raw, 'armd.extra_check_points_end_m');
    const pcRaw = toolManifest?.armd?.physical_contact_end_m;
    if (pcRaw !== undefined && pcRaw !== null) {
      const pc = checkVec3(pcRaw, 'armd.physical_contact_end_m', MAX_CHECK_POINT_NORM_M);
      if (!isStock || pc[0] !== 0 || pc[1] !== 0 || pc[2] !== 0) {
        return dedupePointsF32Tol([...pts, pc]);
      }
    }
    return pts;
  }

  private getBundleToolManifestParts(
    bundle: BundleFile,
    cleanToolId: string
  ): {
    packEntry: any;
    packTm: Record<string, any> | null;
    topTm: Record<string, any> | null;
  } {
    const packs = bundle.tool_packs;
    const packEntry =
      packs &&
      typeof packs === 'object' &&
      !Array.isArray(packs) &&
      Object.prototype.hasOwnProperty.call(packs, cleanToolId)
        ? packs[cleanToolId]
        : null;
    const packTm =
      packEntry?.tool_manifest && isPlainRecord(packEntry.tool_manifest)
        ? packEntry.tool_manifest
        : null;
    const topTm = isPlainRecord(bundle.tool_manifest) ? bundle.tool_manifest : null;
    return { packEntry, packTm, topTm };
  }

  private resolveActiveToolManifest(
    bundle: BundleFile | null | undefined,
    toolId?: string | null
  ): Record<string, any> | null {
    if (!bundle) return null;
    const cleanId = String(toolId ?? bundle.tool_id ?? 'default').trim() || 'default';
    const { packTm, topTm } = this.getBundleToolManifestParts(bundle, cleanId);
    if (packTm) return packTm;
    if (!topTm) return null;
    const topId = typeof topTm.id === 'string' ? topTm.id.trim() : '';
    const bundleToolId = String(bundle.tool_id ?? '').trim() || 'default';
    return (topId ? topId === cleanId : bundleToolId === cleanId) ? topTm : null;
  }

  private validateAndResolveBundleToolManifest(
    bundle: BundleFile,
    cleanBundleToolId: string
  ): Record<string, any> | null {
    const { packEntry, packTm, topTm } = this.getBundleToolManifestParts(bundle, cleanBundleToolId);

    if (packTm) validateManifestCollectionTypes(packTm);
    if (topTm) validateManifestCollectionTypes(topTm);

    if (cleanBundleToolId === 'default') {
      validateReservedDefaultTool({
        manifest: packTm ?? topTm ?? null,
        toolXml: packEntry?.tool_xml ?? null,
        toolPreset: packEntry?.tool_preset ?? null,
      });
      if (packTm && topTm) {
        validateReservedDefaultTool({ manifest: topTm });
      }
    } else if (bundle.tool_packs && typeof bundle.tool_packs === 'object' && !Array.isArray(bundle.tool_packs) && bundle.tool_packs.default) {
      validateReservedDefaultTool({
        manifest: bundle.tool_packs.default.tool_manifest ?? null,
        toolXml: bundle.tool_packs.default.tool_xml ?? null,
        toolPreset: bundle.tool_packs.default.tool_preset ?? null,
      });
    }

    if (packTm && topTm && Object.keys(topTm).length > 0) {
      const topId = typeof topTm.id === 'string' ? topTm.id.trim() : '';
      if (topId && topId !== cleanBundleToolId) {
        throw new Error(
          `Conflicting top-level tool_manifest.id '${topId}' for active tool '${cleanBundleToolId}'`
        );
      }
      const canonicalizeWithoutDigest = (val: unknown, isRoot = false): unknown => {
        if (Array.isArray(val)) {
          return val.map((item) => canonicalizeWithoutDigest(item, false));
        }
        if (val && typeof val === 'object') {
          const rec = val as Record<string, unknown>;
          const out: Record<string, unknown> = {};
          for (const k of Object.keys(rec).sort()) {
            if (isRoot && k === 'config_digest') continue;
            if (rec[k] !== undefined) {
              out[k] = canonicalizeWithoutDigest(rec[k], false);
            }
          }
          return out;
        }
        return val;
      };
      if (
        JSON.stringify(canonicalizeWithoutDigest(packTm, true)) !==
        JSON.stringify(canonicalizeWithoutDigest(topTm, true))
      ) {
        throw new Error(
          `Conflicting tool_manifest between bundle.tool_manifest and tool_packs['${cleanBundleToolId}'].tool_manifest`
        );
      }
    }

    return packTm ?? topTm ?? null;
  }

  private syncToolEnvelope(
    toolManifest?: any,
    transientPayloadPoints: ReadonlyArray<[number, number, number]> = [],
    toolXml?: string | null,
    toolId?: string | null
  ): void {
    if (!this.armdCore) return;
    const { tcpOffset, permanentPoints, payloadPoints } = this.resolveAndCheckToolEnvelope(
      toolManifest,
      transientPayloadPoints,
      toolXml,
      toolId
    );
    const res = this.armdCore.setToolEnvelopeSync(tcpOffset, permanentPoints, payloadPoints);
    if (!res || res.ok !== true) {
      throw new Error(res?.message || res?.code || 'TOOL_ENVELOPE_REJECTED');
    }
  }

  private releaseSuction(): void {
    if (!this.data) return;
    if (this.armdCore) {
      const activePack = this.currentBundle?.tool_packs?.[this.activeToolId];
      const activeTm = this.resolveActiveToolManifest(this.currentBundle, this.activeToolId);
      const activeXml = typeof activePack?.tool_xml === 'string' ? activePack.tool_xml : null;
      this.syncToolEnvelope(activeTm, [], activeXml, this.activeToolId);
    }
    for (const eq of Object.values(this.suctionWelds)) {
      this.data.eq_active[eq] = 0;
    }
    this.attachedObject = null;
    this.io.vacuum_engaged = false;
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
    if (this.idx?.robot === 'so-arm101') {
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
        const jid = m && m.body_jntadr ? m.body_jntadr[obj.bid] : -1;
        const isFreeJoint = jid >= 0 && m?.jnt_type?.[jid] === 0;
        objectsRecord[obj.name] = isFreeJoint
          ? {
              pos: [d.qpos[obj.qadr], d.qpos[obj.qadr + 1], d.qpos[obj.qadr + 2]],
              quat: [
                d.qpos[obj.qadr + 3],
                d.qpos[obj.qadr + 4],
                d.qpos[obj.qadr + 5],
                d.qpos[obj.qadr + 6],
              ],
              grasped: held.has(obj.name),
            }
          : {
              pos: [d.xpos[obj.bid * 3], d.xpos[obj.bid * 3 + 1], d.xpos[obj.bid * 3 + 2]],
              quat: [
                d.xquat[obj.bid * 4],
                d.xquat[obj.bid * 4 + 1],
                d.xquat[obj.bid * 4 + 2],
                d.xquat[obj.bid * 4 + 3],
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
    this.runGeneration++;
    this.io.servo_tracking = false;
  }

  private readMotorPositions(): number[] {
    const d = this.data;
    const ix = this.idx;
    if (!d || !ix) return [];
    const out = new Array(ix.dof);
    if (ix.isDualArm) {
      for (let i = 0; i < ix.dof; i++) {
        const v = d.qpos[ix.qposAdr[i]];
        out[i] = i === 6 || i === 13 ? v / ix.toolScale : v;
      }
      return out;
    }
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
    const tm = this.resolveActiveToolManifest(this.currentBundle, this.activeToolId);

    const robotRaw =
      this.currentBundle?.robot ||
      (this.findId(obj.mjOBJ_JOINT.value, 'shoulder_pan') >= 0 ? 'so-arm101' : 'b601dm');
    const robot =
      robotRaw.includes('so101') || robotRaw.includes('so-arm101') ? 'so-arm101' : robotRaw;

    const isDualArm =
      this.findId(obj.mjOBJ_JOINT.value, 'L_joint1') >= 0 &&
      this.findId(obj.mjOBJ_JOINT.value, 'R_joint1') >= 0;

    const joints: string[] = [];
    let offsets: number[] = [];
    let toolScale = 1.0;
    let armDof = 6;
    let coupledName: string | null = null;

    if (isDualArm) {
      armDof = 12;
      for (let i = 1; i <= 6; i++) joints.push(`L_joint${i}`);
      joints.push('L_thin_jaw_left');
      for (let i = 1; i <= 6; i++) joints.push(`R_joint${i}`);
      joints.push('R_thin_jaw_left');
      offsets = new Array(14).fill(0);
      toolScale = DUAL_ARM_JAW_SCALE;
    } else if (robot === 'so-arm101') {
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
    if (isDualArm) {
      if (joints.length !== 14 || jids.length !== 14) {
        throw new Error(`Dual-arm scene requires 14 controlled joints, found ${joints.length}`);
      }
      const missingJoints = joints.filter((_, k) => jids[k] < 0);
      if (missingJoints.length > 0) {
        throw new Error(`Dual-arm scene missing controlled joint(s): ${missingJoints.join(', ')}`);
      }
      for (const followerJaw of ['L_thin_jaw_right', 'R_thin_jaw_right']) {
        if (this.findId(obj.mjOBJ_JOINT.value, followerJaw) < 0) {
          throw new Error(`Dual-arm scene missing follower jaw joint '${followerJaw}'`);
        }
      }
    }
    const qposAdr = jids.map((j) => (j >= 0 ? m.jnt_qposadr[j] : 0));
    const dofAdr = jids.map((j) => (j >= 0 ? m.jnt_dofadr[j] : 0));
    const rightJid = coupledName ? this.findId(obj.mjOBJ_JOINT.value, coupledName) : -1;

    const acts: MotorActuatorIndex[] = [];
    if (isDualArm) {
      const dualActNames = [
        'L_m1', 'L_m2', 'L_m3', 'L_m4', 'L_m5', 'L_m6', 'L_m7_thin',
        'R_m1', 'R_m2', 'R_m3', 'R_m4', 'R_m5', 'R_m6', 'R_m7_thin',
      ];
      for (let jIdx = 0; jIdx < dualActNames.length; jIdx++) {
        const actName = dualActNames[jIdx];
        const a = this.findId(obj.mjOBJ_ACTUATOR.value, actName);
        if (a < 0) {
          throw new Error(`Dual-arm scene missing required actuator '${actName}'`);
        }
        const trnJ = m.actuator_trnid[a * 2];
        if (trnJ < 0 || trnJ >= m.njnt || trnJ !== jids[jIdx]) {
          throw new Error(
            `Dual-arm actuator '${actName}' has invalid transmission joint ${trnJ} (expected joint '${joints[jIdx]}' id=${jids[jIdx]})`
          );
        }
        const dof = m.jnt_dofadr[trnJ];
        if (dof < 0) {
          throw new Error(`Dual-arm actuator '${actName}' transmission joint '${joints[jIdx]}' has invalid dofAdr=${dof}`);
        }
        const isPos = Math.abs(m.actuator_biasprm[a * 10 + 1]) > 1e-6;
        acts.push({
          a,
          name: actName,
          trnJ,
          jIdx,
          dof,
          gear: m.actuator_gear[a * 6] || 1.0,
          isPos,
          limLo: m.actuator_ctrllimited?.[a] ? m.actuator_ctrlrange[a * 2] : -Infinity,
          limHi: m.actuator_ctrllimited?.[a] ? m.actuator_ctrlrange[a * 2 + 1] : Infinity,
        });
      }
    } else {
      for (let i = 0; i < m.nu; i++) {
        const trnJ = m.actuator_trnid[i * 2];
        const jIdx = jids.indexOf(trnJ);
        const isPos = Math.abs(m.actuator_biasprm[i * 10 + 1]) > 1e-6;
        acts.push({
          a: i,
          name: this.mjName(m.name_actuatoradr, i),
          trnJ,
          jIdx: jIdx >= 0 ? jIdx : i,
          dof: m.jnt_dofadr[trnJ],
          gear: m.actuator_gear[i * 6] || 1.0,
          isPos,
          limLo: m.actuator_ctrllimited?.[i] ? m.actuator_ctrlrange[i * 2] : -Infinity,
          limHi: m.actuator_ctrllimited?.[i] ? m.actuator_ctrlrange[i * 2 + 1] : Infinity,
        });
      }
    }

    this.idx = {
      robot,
      ...(isDualArm ? { isDualArm: true } : {}),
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

    const tcpSite = isDualArm ? 'R_tcp' : (tm?.tcp_site || (robot === 'so-arm101' ? 'pinch' : 'tcp'));
    this.tcpSiteId = this.findId(obj.mjOBJ_SITE.value, tcpSite);
    if (this.tcpSiteId < 0) {
      this.tcpSiteId = this.findId(
        obj.mjOBJ_SITE.value,
        isDualArm ? 'L_tcp' : robot === 'so-arm101' ? 'pinch' : 'tcp'
      );
      if (this.tcpSiteId < 0 && robot === 'so-arm101') {
        this.tcpSiteId = this.findId(obj.mjOBJ_SITE.value, 'tcp');
      }
    }

    const attachBody = isDualArm ? 'R_end_link' : (tm?.attach_body || (robot === 'so-arm101' ? 'gripper' : 'end_link'));
    this.attachBid = this.findId(obj.mjOBJ_BODY.value, attachBody);
    if (this.attachBid < 0 && isDualArm) {
      this.attachBid = this.findId(obj.mjOBJ_BODY.value, 'L_end_link');
    }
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

    const activeTm = this.resolveActiveToolManifest(this.currentBundle, this.activeToolId);
    const fGeoms: string[] =
      Array.isArray(activeTm?.finger_geoms) && activeTm.finger_geoms.length > 0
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
      'lid_plate',
      'lid_handle',
      'guide_rail',
      'clip1_wall',
      'clip2_wall',
      'baseplate_deck',
      'hinge_post',
      'lower_shell',
      'lower_rim',
      'lower_lip',
      'lower_visor',
      'seat_deck',
      'cradle',
      'align_pin',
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
      // Native MuJoCo inter-arm collision bitmasks (L: contype=2, conaffinity=5; R: contype=4, conaffinity=3)
      // are baked directly into the dual-arm MJCF XML by env_dual.py — do not overwrite them here.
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
export function createWorkerMessageHandler(
  engineInstance: PhysicsEngineWorker,
  postReply: (msg: any) => void
): (e: { data?: any }) => Promise<void> {
  let workerOpChain: Promise<void> = Promise.resolve();
  const enqueueWorkerMutation = (fn: () => Promise<void>): Promise<void> => {
    const next = workerOpChain.then(fn, fn);
    workerOpChain = next.catch(() => {});
    return next;
  };

  return async (e: { data?: any }) => {
    const raw = e.data || {};
    const { id, type, payload } = raw;
    if (type === 'cameraFrame') return;

    const dispatch = async () => {
      switch (type) {
        case 'init': {
          await engineInstance.init(payload.baseUrl);
          postReply({ id, ok: true });
          break;
        }
        case 'loadBundle': {
          await engineInstance.loadBundle(payload.bundle, payload.seed);
          postReply({ id, ok: true });
          break;
        }
        case 'mountSandboxPack': {
          const mountRec = await engineInstance.mountSandboxPack(payload);
          postReply({ id, ok: true, data: mountRec });
          break;
        }
        case 'getMountedPacks': {
          postReply({ id, ok: true, data: engineInstance.getMountedPacks() });
          break;
        }
        case 'getLastStagedXmlPath': {
          postReply({ id, ok: true, data: engineInstance.getLastStagedXmlPath() });
          break;
        }
        case 'reset': {
          engineInstance.resetScene(payload?.seed);
          postReply({ id, ok: true });
          break;
        }
        case 'setConfig': {
          await engineInstance.setConfig(payload.config);
          postReply({ id, ok: true });
          break;
        }
        case 'setIo': {
          engineInstance.setIo(payload.channel, payload.value);
          postReply({ id, ok: true });
          break;
        }
        case 'inject_embedding': {
          const msg = payload ?? raw;
          const snapshot = engineInstance.injectEmbedding({
            frameId: msg.frameId,
            capturedAtMs: msg.capturedAtMs,
            embedding: msg.embedding,
            nowMs: msg.nowMs,
          });
          if (id !== undefined) {
            postReply({ id, ok: true, data: snapshot });
          } else {
            postReply({ type: 'inject_embedding_ack', ok: true, data: snapshot });
          }
          break;
        }
        case 'getSnapshot': {
          const snap = engineInstance.getSnapshot();
          postReply({ id, ok: true, data: snap });
          break;
        }
        case 'getGeomMetas': {
          const metas = engineInstance.getGeomMetas();
          postReply({ id, ok: true, data: metas });
          break;
        }
        case 'getGhostTrajectory': {
          const traj = engineInstance.getGhostTrajectory(payload.config);
          postReply({ id, ok: true, data: traj });
          break;
        }
        case 'stop': {
          engineInstance.stop();
          postReply({ id, ok: true });
          break;
        }
        case 'runJobProgram': {
          const res = await engineInstance.runJobProgram(
            payload.config,
            (progressSnap) => {
              postReply({ type: 'cycleProgress', snapshot: progressSnap });
            },
            payload.fastForward
          );
          postReply({ id, ok: true, data: res });
          break;
        }
        case 'agentMoveTo': {
          const res = await engineInstance.agentMoveTo(payload, (progressSnap) => {
            postReply({ type: 'cycleProgress', snapshot: progressSnap });
          });
          postReply({ id, ok: true, data: res });
          break;
        }
        case 'agentMoveJoints': {
          const res = await engineInstance.agentMoveJoints(payload, (progressSnap) => {
            postReply({ type: 'cycleProgress', snapshot: progressSnap });
          });
          postReply({ id, ok: true, data: res });
          break;
        }
        case 'agentGripper': {
          const res = await engineInstance.agentGripper(payload, (progressSnap) => {
            postReply({ type: 'cycleProgress', snapshot: progressSnap });
          });
          postReply({ id, ok: true, data: res });
          break;
        }
        case 'agentDetect': {
          const res = engineInstance.agentDetect(payload);
          postReply({ id, ok: true, data: res });
          break;
        }
        case 'agentExecuteSteps': {
          const res = await engineInstance.agentExecuteSteps(payload, (progressSnap) => {
            postReply({ type: 'cycleProgress', snapshot: progressSnap });
          });
          postReply({ id, ok: true, data: res });
          break;
        }
        default:
          postReply({ id, ok: false, error: `Unknown worker message type: ${type}` });
      }
    };

    try {
      const mutating =
        type === 'init' ||
        type === 'loadBundle' ||
        type === 'mountSandboxPack' ||
        type === 'reset' ||
        type === 'setConfig' ||
        type === 'setIo' ||
        type === 'inject_embedding' ||
        type === 'runJobProgram' ||
        type === 'agentMoveTo' ||
        type === 'agentMoveJoints' ||
        type === 'agentGripper' ||
        type === 'agentExecuteSteps';
      if (mutating) {
        await enqueueWorkerMutation(dispatch);
      } else {
        await dispatch();
      }
    } catch (err: any) {
      postReply({
        ...(id !== undefined ? { id } : { type: `${String(type || 'worker')}_error` }),
        ok: false,
        error: err.message || String(err),
        code: err.code || err.message,
      });
    }
  };
}

const engine = new PhysicsEngineWorker();

if (typeof self !== 'undefined' && typeof (self as any).postMessage === 'function') {
  self.onmessage = createWorkerMessageHandler(engine, (msg) => self.postMessage(msg));
}
