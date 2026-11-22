/**
 * Canonical tool configuration digest (`v1:<sha256>`) and `armd` overlay validation.
 *
 * Matches `canonical_tool_spec.md` §1 byte-for-byte with `rebot-armd-public/src/tool.rs`
 * and `rebot-companion/rebot_companion/tool_digest.py`.
 */

import { computeSha256HexWithFallback, sha256HexPureJs } from '../engine/sandboxSpec.ts';
import type { ToolArmdOverlay, ToolManifest } from './types.ts';

export const MAX_TCP_OFFSET_NORM_M = 0.30;
export const MAX_CHECK_POINT_NORM_M = 0.50;
export const MAX_EXTRA_CHECK_POINTS = 32;
export const MAX_JAW_OPENING_M = 0.20;
export const MIN_EDGE_TO_LOW_M = -0.10;
export const MAX_EDGE_TO_LOW_M = 0.10;
export const MAX_MICRO_INPUT_ABS = 1_000_000_000;
export const VALID_TOOL_KINDS = new Set(['gripper', 'suction', 'screwdriver']);
export const VALID_HOLDING_MODES = new Set(['torque_and_gap', 'position_gap', 'load_and_gap']);
export const TOOL_CONFIG_DIGEST_RE = /^v1:[0-9a-f]{64}$/;

export interface ImmutableRobotToolBaseline {
  gripper_limits: [number, number] | null;
  base_check_points_end_m: ReadonlyArray<[number, number, number]>;
  gripper_policy: {
    closed_rad: number;
    open_rad: number;
    holding_gap_rad: number;
    holding_load_fraction: number | null;
    holding_mode: 'torque_and_gap' | 'position_gap' | 'load_and_gap';
    holding_torque_nm: number;
    contact_torque_nm: number | null;
    settle_ms: number;
    squeeze_rad: number;
    max_close_torque_nm: number | null;
    max_lead_rad: number | null;
    stream_contact_speed_rad_s: number | null;
    stock_jaw_opening_nominal?: Array<[number, number]> | null;
  };
  grasp: {
    max_grasp_width_m: number;
    grasp_height_m: number;
    stock_edge_to_low_m: number | null;
  };
}

export const ROBOT_BASE_CHECK_POINTS_END_M: Readonly<Record<string, ReadonlyArray<[number, number, number]>>> = {
  b601dm: [
    [-0.16, -0.0925, -0.0347],
    [-0.16, -0.0925, 0.0347],
    [-0.16, 0.0925, -0.0347],
    [-0.16, 0.0925, 0.0347],
    [0.0, -0.0925, -0.0347],
    [0.0, -0.0925, 0.0347],
    [0.0, 0.0925, -0.0347],
    [0.0, 0.0925, 0.0347],
  ],
  b601rs: [
    [-0.17, -0.09, -0.035],
    [-0.17, -0.09, 0.035],
    [-0.17, 0.09, -0.035],
    [-0.17, 0.09, 0.035],
    [0.0, -0.09, -0.035],
    [0.0, -0.09, 0.035],
    [0.0, 0.09, -0.035],
    [0.0, 0.09, 0.035],
  ],
  so101: [
    [0.0, 0.0, 0.0],
    [-0.1, -0.045, -0.035],
    [-0.1, -0.045, 0.035],
    [-0.1, 0.045, -0.035],
    [-0.1, 0.045, 0.035],
  ],
  so100: [
    [0.0, 0.0, 0.0],
    [-0.1, -0.045, -0.035],
    [-0.1, -0.045, 0.035],
    [-0.1, 0.045, -0.035],
    [-0.1, 0.045, 0.035],
  ],
};

/**
 * Immutable per-robot baseline policy and grasp defaults used for canonical hashing.
 * Never sourced from calibrated live `/api/v1/observation/schema` payloads.
 */
export const IMMUTABLE_ROBOT_TOOL_BASELINES: Readonly<Record<string, ImmutableRobotToolBaseline>> = {
  b601dm: {
    gripper_limits: [-5.75, 0.1],
    base_check_points_end_m: ROBOT_BASE_CHECK_POINTS_END_M.b601dm,
    gripper_policy: {
      closed_rad: 0.0,
      open_rad: -5.7,
      holding_gap_rad: 0.30,
      holding_load_fraction: null,
      holding_mode: 'torque_and_gap',
      holding_torque_nm: 0.0667,
      contact_torque_nm: 0.6,
      settle_ms: 300,
      squeeze_rad: 0.15,
      max_close_torque_nm: 1.0,
      max_lead_rad: 0.35,
      stream_contact_speed_rad_s: 0.3,
      stock_jaw_opening_nominal: null,
    },
    grasp: {
      max_grasp_width_m: 0.075,
      grasp_height_m: 0.015,
      stock_edge_to_low_m: 0.0023,
    },
  },
  so101: {
    gripper_limits: [-0.174533, 1.745329],
    base_check_points_end_m: ROBOT_BASE_CHECK_POINTS_END_M.so101,
    gripper_policy: {
      closed_rad: 0.0,
      open_rad: 1.5,
      holding_gap_rad: 0.08,
      holding_load_fraction: 0.18,
      holding_mode: 'load_and_gap',
      holding_torque_nm: 0.0,
      contact_torque_nm: null,
      settle_ms: 300,
      squeeze_rad: 0.05,
      max_close_torque_nm: null,
      max_lead_rad: null,
      stream_contact_speed_rad_s: null,
      stock_jaw_opening_nominal: [
        [0.0, 0.0],
        [1.5, 0.065],
      ],
    },
    grasp: {
      max_grasp_width_m: 0.065,
      grasp_height_m: 0.015,
      stock_edge_to_low_m: null,
    },
  },
  so100: {
    gripper_limits: [-0.174533, 1.745329],
    base_check_points_end_m: ROBOT_BASE_CHECK_POINTS_END_M.so100,
    gripper_policy: {
      closed_rad: 0.0,
      open_rad: 1.5,
      holding_gap_rad: 0.08,
      holding_load_fraction: 0.18,
      holding_mode: 'load_and_gap',
      holding_torque_nm: 0.0,
      contact_torque_nm: null,
      settle_ms: 300,
      squeeze_rad: 0.05,
      max_close_torque_nm: null,
      max_lead_rad: null,
      stream_contact_speed_rad_s: null,
      stock_jaw_opening_nominal: [
        [0.0, 0.0],
        [1.5, 0.065],
      ],
    },
    grasp: {
      max_grasp_width_m: 0.065,
      grasp_height_m: 0.015,
      stock_edge_to_low_m: null,
    },
  },
};

export function getImmutableRobotToolBaseline(robotId: unknown): ImmutableRobotToolBaseline | null {
  const norm = normalizeRobotIdForToolDigest(robotId);
  return Object.prototype.hasOwnProperty.call(IMMUTABLE_ROBOT_TOOL_BASELINES, norm)
    ? IMMUTABLE_ROBOT_TOOL_BASELINES[norm]
    : null;
}

export function getBaseCheckPointsForRobot(robotId: unknown): ReadonlyArray<[number, number, number]> {
  const norm = normalizeRobotIdForToolDigest(robotId);
  return Object.prototype.hasOwnProperty.call(ROBOT_BASE_CHECK_POINTS_END_M, norm)
    ? ROBOT_BASE_CHECK_POINTS_END_M[norm]
    : [];
}

/**
 * Deduplicate 3D check points using 32-bit float tolerance (1e-6 m per axis),
 * matching `ArmConfig::rebuild_effective_check_points` in `rebot-armd-public/src/model.rs`.
 */
export function dedupePointsF32Tol(
  points: ReadonlyArray<ReadonlyArray<number>>
): Array<[number, number, number]> {
  const effective: Array<[number, number, number]> = [];
  const f32Keys: Array<[number, number, number]> = [];
  for (const pt of points) {
    const x = Number(pt[0]);
    const y = Number(pt[1]);
    const z = Number(pt[2]);
    const f0 = Math.fround(x);
    const f1 = Math.fround(y);
    const f2 = Math.fround(z);
    if (
      !f32Keys.some(
        (e) =>
          Math.abs(Math.fround(e[0] - f0)) <= 1e-6 &&
          Math.abs(Math.fround(e[1] - f1)) <= 1e-6 &&
          Math.abs(Math.fround(e[2] - f2)) <= 1e-6
      )
    ) {
      f32Keys.push([f0, f1, f2]);
      effective.push([x, y, z]);
    }
  }
  return effective;
}

/**
 * Compute the deduplicated 5-layer union count (`base + tcp_offset + physical_contact_end_m + extra_check_points_end_m`)
 * identically to `ArmConfig::rebuild_effective_check_points` in `rebot-armd-public/src/model.rs`.
 */
export function countEffectiveCheckPointsEndM(
  basePoints: ReadonlyArray<ReadonlyArray<number>>,
  tcpOffset: ReadonlyArray<number>,
  extraPoints: ReadonlyArray<ReadonlyArray<number>>,
  physicalContactEndM: ReadonlyArray<number> | null = null,
  isStock = false
): number {
  const tx = Number(tcpOffset[0] ?? 0);
  const ty = Number(tcpOffset[1] ?? 0);
  const tz = Number(tcpOffset[2] ?? 0);
  const hasTcp = tx !== 0 || ty !== 0 || tz !== 0;
  const hasPc =
    physicalContactEndM !== null &&
    physicalContactEndM.length === 3 &&
    (!isStock ||
      Number(physicalContactEndM[0]) !== 0 ||
      Number(physicalContactEndM[1]) !== 0 ||
      Number(physicalContactEndM[2]) !== 0);
  if (basePoints.length === 0 && !hasTcp && !hasPc && extraPoints.length === 0) {
    return 0;
  }
  const combined: Array<[number, number, number]> = [];
  for (const p of basePoints) {
    combined.push([Number(p[0]), Number(p[1]), Number(p[2])]);
  }
  if (hasTcp) {
    combined.push([tx, ty, tz]);
  }
  if (hasPc && physicalContactEndM) {
    combined.push([
      Number(physicalContactEndM[0]),
      Number(physicalContactEndM[1]),
      Number(physicalContactEndM[2]),
    ]);
  }
  for (const p of extraPoints) {
    combined.push([Number(p[0]), Number(p[1]), Number(p[2])]);
  }
  return dedupePointsF32Tol(combined).length;
}

const MANIFEST_TOP_KEYS = new Set([
  'id',
  'name',
  'kind',
  'version',
  'description',
  'tool_xml',
  'robots',
  'attach_body',
  'replace_bodies',
  'replace_geoms',
  'replace_equalities',
  'replace_actuators',
  'driven_joint',
  'coupled_joint',
  'actuator',
  'motor_to_joint_scale',
  'finger_geoms',
  'tcp_site',
  'tcp_offset',
  'suction_range_m',
  'io',
  'assets',
  'armd',
  'config_digest',
  'pack_digest',
]);

const ARMD_TOP_KEYS = new Set([
  'extra_check_points_end_m',
  'physical_contact_end_m',
  'contact_opening_m',
  'dynamics',
  'gripper_policy',
  'grasp',
]);

const DYNAMICS_KEYS = new Set(['mass_delta_kg', 'com_moment_delta_nm']);

const GRIPPER_POLICY_KEYS = new Set([
  'closed_rad',
  'open_rad',
  'jaw_opening_nominal',
  'holding_gap_rad',
  'holding_torque_nm',
  'contact_torque_nm',
  'squeeze_rad',
  'max_close_torque_nm',
]);

const GRASP_KEYS = new Set(['max_grasp_width_m', 'grasp_height_m', 'edge_to_low_m']);

const textEncoder = new TextEncoder();

function isPlainObject(val: unknown): val is Record<string, any> {
  return Boolean(val) && typeof val === 'object' && !Array.isArray(val);
}

function finiteNumber(val: unknown, name: string): number {
  if (typeof val !== 'number' || !Number.isFinite(val)) {
    throw new Error(`${name} must be a finite number, got ${JSON.stringify(val)}`);
  }
  return val;
}

function optFiniteNumber(val: unknown, name: string): number | null {
  if (val === undefined || val === null) return null;
  return finiteNumber(val, name);
}

/**
 * Convert a floating-point value to micro-units (`i64`) using exact fractional-part
 * half-away-from-zero rounding with `-0` normalized to `0` and unified `|x| <= 1_000_000_000`.
 */
export function toMicroInt(val: unknown, name = 'value'): number {
  const num = finiteNumber(val, name);
  if (Math.abs(num) > MAX_MICRO_INPUT_ABS) {
    throw new Error(`${name} micro-unit value out of range (|x| <= ${MAX_MICRO_INPUT_ABS}): ${num}`);
  }
  const scaled = num * 1_000_000;
  const absS = Math.abs(scaled);
  const tr = Math.trunc(absS);
  const mag = tr + (absS - tr >= 0.5 ? 1 : 0);
  const rounded = scaled < 0 && mag !== 0 ? -mag : mag;
  if (!Number.isSafeInteger(rounded)) {
    throw new Error(`${name} micro-unit value out of safe integer range: ${num}`);
  }
  return Object.is(rounded, -0) || rounded === 0 ? 0 : rounded;
}

function toMicroOpt(val: unknown, name: string): number | null {
  if (val === undefined || val === null) return null;
  return toMicroInt(val, name);
}

function normalizeZeroVec3(coords: [number, number, number]): [number, number, number] {
  return [
    Object.is(coords[0], -0) || coords[0] === 0 ? 0 : coords[0],
    Object.is(coords[1], -0) || coords[1] === 0 ? 0 : coords[1],
    Object.is(coords[2], -0) || coords[2] === 0 ? 0 : coords[2],
  ];
}

export function checkVec3(
  val: unknown,
  name: string,
  maxNorm?: number
): [number, number, number] {
  if (!Array.isArray(val) || val.length !== 3) {
    throw new Error(`${name} must be a 3-element array`);
  }
  const coords: [number, number, number] = normalizeZeroVec3([
    finiteNumber(val[0], `${name}[0]`),
    finiteNumber(val[1], `${name}[1]`),
    finiteNumber(val[2], `${name}[2]`),
  ]);
  if (maxNorm !== undefined) {
    const norm = Math.hypot(coords[0], coords[1], coords[2]);
    if (norm > maxNorm) {
      throw new Error(`|${name}|=${norm.toFixed(4)} m exceeds maximum ${maxNorm.toFixed(2)} m`);
    }
  }
  return coords;
}

export function validateToolKind(kind: unknown): 'gripper' | 'suction' | 'screwdriver' {
  if (kind === undefined) return 'gripper';
  if (typeof kind !== 'string') {
    throw new Error(`tool kind must be a string, got ${JSON.stringify(kind)}`);
  }
  if (!VALID_TOOL_KINDS.has(kind)) {
    throw new Error(`Unsupported tool kind '${kind}'; expected gripper, suction, or screwdriver`);
  }
  return kind as 'gripper' | 'suction' | 'screwdriver';
}

export function validateToolAttachBody(attachBody: unknown): string {
  if (attachBody === undefined) return '';
  if (typeof attachBody !== 'string') {
    throw new Error(`attach_body must be a string, got ${JSON.stringify(attachBody)}`);
  }
  if (attachBody === '') {
    return '';
  }
  if (attachBody !== 'end_link') {
    throw new Error(`Unsupported attach_body '${attachBody}'; only '' or 'end_link' is allowed`);
  }
  return 'end_link';
}

const MANIFEST_STRING_ARRAY_FIELDS = [
  'replace_bodies',
  'replace_geoms',
  'replace_equalities',
  'replace_actuators',
  'finger_geoms',
] as const;

const MANIFEST_ARRAY_FIELDS = [
  ...MANIFEST_STRING_ARRAY_FIELDS,
  'io',
  'assets',
] as const;

export function validateManifestCollectionTypes(manifest: Record<string, any>): void {
  if (!isPlainObject(manifest)) {
    throw new Error('manifest must be a JSON object');
  }
  for (const field of MANIFEST_ARRAY_FIELDS) {
    if (Object.prototype.hasOwnProperty.call(manifest, field)) {
      const val = manifest[field];
      if (!Array.isArray(val)) {
        throw new Error(`tool manifest field '${field}' must be an array`);
      }
      if ((MANIFEST_STRING_ARRAY_FIELDS as readonly string[]).includes(field)) {
        for (let i = 0; i < val.length; i++) {
          if (typeof val[i] !== 'string') {
            throw new Error(`tool manifest field '${field}[${i}]' must be a string`);
          }
        }
      }
    }
  }
}

const KNOWN_CANONICAL_ROBOTS = new Set(['b601dm', 'b601rs', 'so101', 'so100']);

export function validateToolRobots(
  robots: unknown,
  targetRobot?: string | null,
  toolId = 'default'
): string[] {
  if (robots === undefined) return [];
  if (!Array.isArray(robots)) {
    throw new Error(`tool '${toolId}': robots must be an array of robot profile IDs`);
  }
  const normalizedList: string[] = [];
  for (let i = 0; i < robots.length; i++) {
    const raw = robots[i];
    if (typeof raw !== 'string') {
      throw new Error(`tool '${toolId}': robots[${i}] must be a string`);
    }
    const norm = normalizeRobotIdForToolDigest(raw);
    if (!KNOWN_CANONICAL_ROBOTS.has(norm)) {
      throw new Error(`tool '${toolId}': unknown robot target '${raw}'`);
    }
    normalizedList.push(norm);
  }
  if (normalizedList.length > 0 && targetRobot) {
    const normTarget = normalizeRobotIdForToolDigest(targetRobot);
    if (!normalizedList.includes(normTarget)) {
      throw new Error(
        `tool '${toolId}': robot '${normTarget}' is not in supported robots [${normalizedList.join(', ')}]`
      );
    }
  }
  return normalizedList;
}

/**
 * Resolve effective `tcp_offset` (aligned with `rebot-armd-public/src/tool.rs`):
 * - Explicit `manifest.tcp_offset` (including `[0, 0, 0]`) is validated and returned.
 * - Stock `'default'` defaults to `[0, 0, 0]` when omitted.
 * - Non-stock (`id != 'default'`) tools MUST declare an explicit `tcp_offset: [x, y, z]`.
 */
export function resolveEffectiveToolTcpOffset(
  manifest: Record<string, any>,
  _toolXml?: string | null,
  expectedToolId?: string | null
): [number, number, number] {
  if (manifest?.id !== undefined && manifest?.id !== null && typeof manifest.id !== 'string') {
    throw new Error(`tool manifest id must be a string, got ${JSON.stringify(manifest.id)}`);
  }
  const manifestId = typeof manifest?.id === 'string' ? manifest.id.trim() : '';
  const packId = typeof expectedToolId === 'string' ? expectedToolId.trim() : '';
  if (packId && manifestId && manifestId !== packId) {
    throw new Error(`tool manifest id '${manifestId}' does not match pack id '${packId}'`);
  }
  const toolId = manifestId || packId || 'default';
  if (manifest?.tcp_offset !== undefined && manifest?.tcp_offset !== null) {
    return checkVec3(manifest.tcp_offset, 'tcp_offset', MAX_TCP_OFFSET_NORM_M);
  }
  if (toolId === 'default') {
    return [0, 0, 0];
  }
  throw new Error(`non-stock tool '${toolId}' must declare explicit tcp_offset: [x, y, z]`);
}

/**
 * Enforce that reserved stock tool id `'default'` carries no custom XML, non-stock preset,
 * non-gripper kind, non-zero `tcp_offset`, non-`'tcp'` `tcp_site`, IO channels, or `armd` overlay.
 */
export function validateReservedDefaultTool(opts: {
  manifest?: Record<string, any> | null;
  toolXml?: string | null;
  toolPreset?: string | null;
}): void {
  if (typeof opts.toolPreset === 'string' && opts.toolPreset.trim().length > 0) {
    if (opts.toolPreset.trim() !== 'default') {
      throw new Error(
        `Reserved tool 'default' cannot use non-stock preset '${opts.toolPreset.trim()}'`
      );
    }
  }
  if (typeof opts.toolXml === 'string' && opts.toolXml.trim().length > 0) {
    throw new Error("Reserved tool 'default' cannot carry custom tool_xml");
  }
  const m = opts.manifest;
  if (!m) return;
  if (!isPlainObject(m)) {
    throw new Error("Reserved tool 'default' manifest must be a JSON object");
  }
  validateManifestCollectionTypes(m);
  if (m.id !== undefined && m.id !== null) {
    if (typeof m.id !== 'string') {
      throw new Error(`Reserved tool 'default' manifest id must be a string, got ${JSON.stringify(m.id)}`);
    }
    const id = m.id.trim();
    if (id.length > 0 && id !== 'default') {
      throw new Error(`Reserved tool 'default' manifest id must be 'default', got '${id}'`);
    }
  }
  if (typeof m.tool_xml === 'string' && m.tool_xml.trim().length > 0) {
    throw new Error("Reserved tool 'default' cannot specify custom tool_xml");
  }
  if (m.tool_xml !== undefined && m.tool_xml !== null && typeof m.tool_xml !== 'string') {
    throw new Error("Reserved tool 'default' tool_xml must be a string");
  }
  const kind = validateToolKind(m.kind);
  if (kind !== 'gripper') {
    throw new Error("Stock tool 'default' must have kind 'gripper'");
  }
  validateToolAttachBody(m.attach_body);
  if (m.tcp_offset !== undefined && m.tcp_offset !== null) {
    const off = checkVec3(m.tcp_offset, 'tcp_offset', MAX_TCP_OFFSET_NORM_M);
    if (off[0] !== 0 || off[1] !== 0 || off[2] !== 0) {
      throw new Error("Stock tool 'default' must have zero tcp_offset");
    }
  }
  if (typeof m.tcp_site === 'string' && m.tcp_site.trim() !== 'tcp') {
    throw new Error("Stock tool 'default' cannot override tcp_site");
  }
  if (m.tcp_site !== undefined && m.tcp_site !== null && typeof m.tcp_site !== 'string') {
    throw new Error("Stock tool 'default' tcp_site must be a string");
  }
  const nonEmptyArrayFields = [
    'replace_bodies',
    'replace_geoms',
    'replace_equalities',
    'replace_actuators',
    'finger_geoms',
    'io',
    'assets',
  ] as const;
  for (const field of nonEmptyArrayFields) {
    if (Array.isArray(m[field]) && m[field].length > 0) {
      throw new Error(
        `Stock tool 'default' cannot declare custom MJCF composition or hardware directives (${field})`
      );
    }
  }
  for (const field of ['driven_joint', 'coupled_joint', 'actuator'] as const) {
    if (m[field] !== undefined && m[field] !== null) {
      throw new Error(
        `Stock tool 'default' cannot declare custom MJCF composition or hardware directives (${field})`
      );
    }
  }
  if (m.armd !== undefined && m.armd !== null) {
    throw new Error("Stock tool 'default' cannot carry an 'armd' overlay block");
  }
}

/** Validate piecewise-linear jaw opening pairs `[[rad, opening_m], ...]`. */
export function validateJawOpeningPoints(
  points: unknown,
  opts?: {
    closedRad?: number | null;
    openRad?: number | null;
    name?: string;
    gripperLimits?: [number, number] | null;
  }
): Array<[number, number]> {
  const name = opts?.name ?? 'armd.gripper_policy.jaw_opening_nominal';
  if (!Array.isArray(points) || points.length < 2) {
    throw new Error(`${name} must contain at least 2 [rad, opening_m] pairs`);
  }
  const parsed: Array<[number, number]> = [];
  for (let idx = 0; idx < points.length; idx++) {
    const pair = points[idx];
    if (!Array.isArray(pair) || pair.length !== 2) {
      throw new Error(`${name}[${idx}] must be a 2-element [rad, opening_m] pair`);
    }
    const rad = finiteNumber(pair[0], `${name}[${idx}][0]`);
    const opening = finiteNumber(pair[1], `${name}[${idx}][1]`);
    if (opening < 0 || opening > MAX_JAW_OPENING_M) {
      throw new Error(`${name}[${idx}] opening ${opening} m must be in [0.0, ${MAX_JAW_OPENING_M}]`);
    }
    if (opts?.gripperLimits) {
      const [limMin, limMax] = opts.gripperLimits;
      const rad32 = Math.fround(rad);
      if (rad32 < Math.fround(limMin) - 1e-4 || rad32 > Math.fround(limMax) + 1e-4) {
        throw new Error(
          `${name}[${idx}] j7 ${rad} outside gripper joint limits [${limMin}, ${limMax}]`
        );
      }
    }
    parsed.push([rad, opening]);
  }

  const dj0 = parsed[1][0] - parsed[0][0];
  const dw0 = parsed[1][1] - parsed[0][1];
  if (Math.abs(dj0) < 1e-6 || Math.abs(dw0) < 1e-6) {
    throw new Error(`${name} points must be strictly monotonic`);
  }
  for (let idx = 1; idx < parsed.length; idx++) {
    const dj = parsed[idx][0] - parsed[idx - 1][0];
    const dw = parsed[idx][1] - parsed[idx - 1][1];
    if (Math.abs(dj) < 1e-6 || Math.abs(dw) < 1e-6) {
      throw new Error(`${name} points must be strictly monotonic`);
    }
    if ((dj > 0) !== (dj0 > 0) || (dw > 0) !== (dw0 > 0)) {
      throw new Error(`${name} points must be strictly monotonic`);
    }
  }

  if (opts?.closedRad !== undefined && opts?.closedRad !== null && opts?.openRad !== undefined && opts?.openRad !== null) {
    const cRad = finiteNumber(opts.closedRad, 'closed_rad');
    const oRad = finiteNumber(opts.openRad, 'open_rad');
    if (Math.abs(oRad - cRad) < 1e-6) {
      throw new Error('closed_rad and open_rad must be distinct');
    }
    if ((dw0 / dj0) * (oRad - cRad) <= 0) {
      throw new Error(`${name} is inverted relative to closed_rad=${cRad} -> open_rad=${oRad}`);
    }
  }
  return parsed;
}

const SIM_DEFAULT_JAW_OPENING: ReadonlyArray<[number, number]> = [
  [0.0, 0.0],
  [-5.7, 0.085],
];

function evalJawOpeningM(points: ReadonlyArray<[number, number]>, j7Rad: number): number {
  if (points.length === 0) return 0.0;
  if (points.length === 1) return points[0][1];
  const pFirst = points[0];
  const pLast = points[points.length - 1];
  const dir = pLast[0] - pFirst[0];
  if (dir > 0) {
    if (j7Rad <= pFirst[0]) return pFirst[1];
    if (j7Rad >= pLast[0]) return pLast[1];
  } else {
    if (j7Rad >= pFirst[0]) return pFirst[1];
    if (j7Rad <= pLast[0]) return pLast[1];
  }
  for (let i = 0; i < points.length - 1; i++) {
    const p0 = points[i];
    const p1 = points[i + 1];
    const span = p1[0] - p0[0];
    if (Math.abs(span) > 1e-6) {
      const t = (j7Rad - p0[0]) / span;
      if (t >= 0.0 && t <= 1.0) {
        return p0[1] + t * (p1[1] - p0[1]);
      }
    }
  }
  return pLast[1];
}

function stripNullishFields(obj: Record<string, any> | null | undefined): Record<string, any> {
  if (!obj || !isPlainObject(obj)) return {};
  const out: Record<string, any> = {};
  for (const [k, v] of Object.entries(obj)) {
    if (v !== undefined && v !== null) {
      out[k] = v;
    }
  }
  return out;
}

function validateEffectiveGripperPolicy(
  merged: Record<string, any>,
  jawPoints: Array<[number, number]> | null,
  maxGraspWidthM: number | null,
  gripperLimits: [number, number] | null = null
): void {
  const closedRad = optFiniteNumber(merged.closed_rad, 'gripper_policy.closed_rad');
  const openRad = optFiniteNumber(merged.open_rad, 'gripper_policy.open_rad');
  const holdingGap = optFiniteNumber(merged.holding_gap_rad, 'gripper_policy.holding_gap_rad');
  const holdingTorque = optFiniteNumber(merged.holding_torque_nm, 'gripper_policy.holding_torque_nm');
  const squeeze = optFiniteNumber(merged.squeeze_rad, 'gripper_policy.squeeze_rad');
  const settleMs =
    merged.settle_ms !== undefined && merged.settle_ms !== null
      ? finiteNumber(merged.settle_ms, 'gripper_policy.settle_ms')
      : null;
  const holdingLoadFrac = optFiniteNumber(
    merged.holding_load_fraction,
    'gripper_policy.holding_load_fraction'
  );
  const maxCloseTorque = optFiniteNumber(
    merged.max_close_torque_nm,
    'gripper_policy.max_close_torque_nm'
  );
  const contactTorque = optFiniteNumber(
    merged.contact_torque_nm,
    'gripper_policy.contact_torque_nm'
  );
  const maxLead = optFiniteNumber(merged.max_lead_rad, 'gripper_policy.max_lead_rad');
  const streamContactSpeed = optFiniteNumber(
    merged.stream_contact_speed_rad_s,
    'gripper_policy.stream_contact_speed_rad_s'
  );

  if (gripperLimits) {
    const [limMin, limMax] = gripperLimits;
    const min32 = Math.fround(limMin);
    const max32 = Math.fround(limMax);
    if (closedRad !== null && (Math.fround(closedRad) < min32 || Math.fround(closedRad) > max32)) {
      throw new Error(
        `Invalid gripper policy: closed_rad ${closedRad} outside gripper joint limits [${limMin}, ${limMax}]`
      );
    }
    if (openRad !== null && (Math.fround(openRad) < min32 || Math.fround(openRad) > max32)) {
      throw new Error(
        `Invalid gripper policy: open_rad ${openRad} outside gripper joint limits [${limMin}, ${limMax}]`
      );
    }
  }
  if (closedRad !== null && openRad !== null && Math.abs(closedRad - openRad) < 0.1) {
    throw new Error('Invalid gripper policy: closed_rad and open_rad must differ by at least 0.1 rad');
  }
  if (holdingGap !== null && holdingGap < 0) {
    throw new Error('Invalid gripper policy: holding_gap_rad must be >= 0');
  }
  if (holdingTorque !== null && holdingTorque < 0) {
    throw new Error('Invalid gripper policy: holding_torque_nm must be >= 0');
  }
  if (squeeze !== null && (squeeze < 0 || squeeze > 0.5)) {
    throw new Error('Invalid gripper policy: 0 <= squeeze_rad <= 0.5');
  }
  if (settleMs !== null && (!Number.isInteger(settleMs) || settleMs <= 0 || settleMs > 5000)) {
    throw new Error('Invalid gripper policy: settle_ms must be an integer in [1, 5000]');
  }
  if (holdingLoadFrac !== null && (holdingLoadFrac < 0 || holdingLoadFrac > 1)) {
    throw new Error('Invalid gripper policy: holding_load_fraction must be in 0.0..=1.0');
  }
  if (
    (maxCloseTorque !== null && maxCloseTorque <= 0) ||
    (contactTorque !== null && contactTorque <= 0) ||
    (maxLead !== null && maxLead <= 0) ||
    (streamContactSpeed !== null && streamContactSpeed <= 0)
  ) {
    throw new Error(
      'Invalid gripper policy: max_close_torque_nm, contact_torque_nm, max_lead_rad and stream_contact_speed_rad_s must be positive'
    );
  }
  if (
    maxCloseTorque !== null &&
    contactTorque !== null &&
    (contactTorque >= maxCloseTorque ||
      Math.fround(contactTorque) >= Math.fround(maxCloseTorque) ||
      toMicroInt(contactTorque, 'contact_torque_nm') >=
        toMicroInt(maxCloseTorque, 'max_close_torque_nm'))
  ) {
    throw new Error('Invalid gripper policy: contact_torque_nm must be below max_close_torque_nm');
  }
  const holdingMode =
    typeof merged.holding_mode === 'string' ? merged.holding_mode.trim().toLowerCase() : null;
  if (holdingMode === 'load_and_gap' && (holdingLoadFrac ?? 0) <= 0) {
    throw new Error(
      'Invalid gripper policy: LoadAndGap holding mode requires holding_load_fraction > 0.0'
    );
  }

  if (jawPoints !== null && closedRad !== null && openRad !== null) {
    validateJawOpeningPoints(jawPoints, {
      closedRad,
      openRad,
      name: 'gripper_policy.jaw_opening_nominal',
      gripperLimits,
    });
    const wClosed = evalJawOpeningM(jawPoints, closedRad);
    const wOpen = evalJawOpeningM(jawPoints, openRad);
    if (wOpen <= wClosed + 1e-6) {
      throw new Error(
        `Invalid gripper policy: jaw_opening at open_rad (${wOpen.toFixed(4)} m) must be wider than at closed_rad (${wClosed.toFixed(4)} m)`
      );
    }
    const joMin = Math.min(...jawPoints.map((p) => p[0]));
    const joMax = Math.max(...jawPoints.map((p) => p[0]));
    const polMin = Math.min(closedRad, openRad);
    const polMax = Math.max(closedRad, openRad);
    if (joMin > polMin + 1e-4 || joMax < polMax - 1e-4) {
      throw new Error(
        `Invalid gripper policy: jaw_opening span [${joMin.toFixed(4)}, ${joMax.toFixed(4)}] does not cover policy span [${polMin.toFixed(4)}, ${polMax.toFixed(4)}]`
      );
    }
  }

  if (maxGraspWidthM !== null && maxGraspWidthM > 0 && openRad !== null) {
    const curve = jawPoints ?? SIM_DEFAULT_JAW_OPENING;
    const wOpen = evalJawOpeningM(curve, openRad);
    if (wOpen + 1e-6 < maxGraspWidthM) {
      throw new Error(
        `Invalid gripper policy: reachable open width ${wOpen.toFixed(4)} m is below max_grasp_width_m ${maxGraspWidthM.toFixed(4)} m`
      );
    }
  }
}

/** Strictly validate a `tool_manifest.armd` overlay block, rejecting unknown keys and invalid values. */
export function validateArmdOverlay(
  armd: unknown,
  opts?: {
    tcpOffset?: unknown;
    closedRad?: number | null;
    openRad?: number | null;
    kind?: string | null;
    baseGripperPolicy?: Record<string, any> | null;
    maxGraspWidthM?: number | null;
    robotId?: string | null;
    gripperLimits?: [number, number] | null;
    baseCheckPoints?: ReadonlyArray<[number, number, number]> | null;
  }
): ToolArmdOverlay {
  const tcpCoords =
    opts?.tcpOffset !== undefined && opts.tcpOffset !== null
      ? checkVec3(opts.tcpOffset, 'tcp_offset', MAX_TCP_OFFSET_NORM_M)
      : [0, 0, 0];
  if (!isPlainObject(armd)) {
    throw new Error('armd overlay must be a JSON object');
  }
  const unknown = Object.keys(armd).filter((k) => !ARMD_TOP_KEYS.has(k)).sort();
  if (unknown.length > 0) {
    throw new Error(`Unknown key(s) in armd overlay: ${unknown.join(', ')}`);
  }
  if (opts?.kind !== undefined && opts.kind !== null) {
    const kind = validateToolKind(opts.kind);
    if (kind !== 'gripper' && (armd.gripper_policy != null || armd.grasp != null)) {
      throw new Error(`Tool with kind '${kind}' cannot specify armd.gripper_policy or armd.grasp`);
    }
  }

  const parsedExtraPts: [number, number, number][] = [];
  if (armd.extra_check_points_end_m !== undefined && armd.extra_check_points_end_m !== null) {
    const pts = armd.extra_check_points_end_m;
    if (!Array.isArray(pts)) {
      throw new Error('armd.extra_check_points_end_m must be a list of [x, y, z] points');
    }
    if (pts.length > MAX_EXTRA_CHECK_POINTS) {
      throw new Error(
        `armd.extra_check_points_end_m has ${pts.length} points, exceeding max ${MAX_EXTRA_CHECK_POINTS}`
      );
    }
    for (let idx = 0; idx < pts.length; idx++) {
      parsedExtraPts.push(
        checkVec3(pts[idx], `armd.extra_check_points_end_m[${idx}]`, MAX_CHECK_POINT_NORM_M)
      );
    }
  }
  const physicalContactPt =
    armd.physical_contact_end_m !== undefined && armd.physical_contact_end_m !== null
      ? checkVec3(armd.physical_contact_end_m, 'armd.physical_contact_end_m', MAX_CHECK_POINT_NORM_M)
      : null;

  const basePts =
    opts?.baseCheckPoints ?? (opts?.robotId ? getBaseCheckPointsForRobot(opts.robotId) : []);
  if (basePts.length > 0) {
    const effCount = countEffectiveCheckPointsEndM(
      basePts,
      tcpCoords,
      parsedExtraPts,
      physicalContactPt,
      false
    );
    if (effCount > MAX_EXTRA_CHECK_POINTS) {
      throw new Error(
        `effective check_points_end_m count ${effCount} (base ${basePts.length} + tcp_offset + extra) exceeds limit ${MAX_EXTRA_CHECK_POINTS}`
      );
    }
  }

  if (armd.contact_opening_m !== undefined && armd.contact_opening_m !== null) {
    const opening = finiteNumber(armd.contact_opening_m, 'armd.contact_opening_m');
    if (opening < 0 || opening > MAX_JAW_OPENING_M) {
      throw new Error(`armd.contact_opening_m=${opening} must be in [0.0, ${MAX_JAW_OPENING_M}]`);
    }
  }

  if (armd.dynamics !== undefined && armd.dynamics !== null) {
    if (!isPlainObject(armd.dynamics)) {
      throw new Error('armd.dynamics must be a JSON object');
    }
    const unknownDyn = Object.keys(armd.dynamics).filter((k) => !DYNAMICS_KEYS.has(k)).sort();
    if (unknownDyn.length > 0) {
      throw new Error(`Unknown key(s) in armd.dynamics: ${unknownDyn.join(', ')}`);
    }
    optFiniteNumber(armd.dynamics.mass_delta_kg, 'armd.dynamics.mass_delta_kg');
    optFiniteNumber(armd.dynamics.com_moment_delta_nm, 'armd.dynamics.com_moment_delta_nm');
  }

  if (armd.gripper_policy !== undefined && armd.gripper_policy !== null) {
    const gp = armd.gripper_policy;
    if (!isPlainObject(gp)) {
      throw new Error('armd.gripper_policy must be a JSON object');
    }
    const unknownGp = Object.keys(gp).filter((k) => !GRIPPER_POLICY_KEYS.has(k)).sort();
    if (unknownGp.length > 0) {
      throw new Error(`Unknown key(s) in armd.gripper_policy: ${unknownGp.join(', ')}`);
    }
    const baseGp = opts?.baseGripperPolicy ?? null;
    const effClosed =
      optFiniteNumber(gp.closed_rad, 'armd.gripper_policy.closed_rad') ??
      opts?.closedRad ??
      optFiniteNumber(baseGp?.closed_rad, 'base.closed_rad');
    const effOpen =
      optFiniteNumber(gp.open_rad, 'armd.gripper_policy.open_rad') ??
      opts?.openRad ??
      optFiniteNumber(baseGp?.open_rad, 'base.open_rad');

    const holdingGap = optFiniteNumber(gp.holding_gap_rad, 'armd.gripper_policy.holding_gap_rad');
    if (holdingGap !== null && holdingGap < 0) {
      throw new Error('armd.gripper_policy.holding_gap_rad must be >= 0');
    }
    const holdingTorque = optFiniteNumber(gp.holding_torque_nm, 'armd.gripper_policy.holding_torque_nm');
    if (holdingTorque !== null && holdingTorque < 0) {
      throw new Error('armd.gripper_policy.holding_torque_nm must be >= 0');
    }
    const squeeze = optFiniteNumber(gp.squeeze_rad, 'armd.gripper_policy.squeeze_rad');
    if (squeeze !== null && (squeeze < 0 || squeeze > 0.5)) {
      throw new Error('armd.gripper_policy.squeeze_rad must be in [0.0, 0.5]');
    }
    const contactTorque = optFiniteNumber(gp.contact_torque_nm, 'armd.gripper_policy.contact_torque_nm');
    if (contactTorque !== null && contactTorque <= 0) {
      throw new Error('armd.gripper_policy.contact_torque_nm must be > 0');
    }
    const maxCloseTorque = optFiniteNumber(gp.max_close_torque_nm, 'armd.gripper_policy.max_close_torque_nm');
    if (maxCloseTorque !== null && maxCloseTorque <= 0) {
      throw new Error('armd.gripper_policy.max_close_torque_nm must be > 0');
    }
    const effContactTorque =
      contactTorque ?? optFiniteNumber(baseGp?.contact_torque_nm, 'base.contact_torque_nm');
    const effMaxCloseTorque =
      maxCloseTorque ?? optFiniteNumber(baseGp?.max_close_torque_nm, 'base.max_close_torque_nm');
    const resolvedGripperLimits =
      opts?.gripperLimits ??
      (opts?.robotId ? getImmutableRobotToolBaseline(opts.robotId)?.gripper_limits ?? null : null);
    if (resolvedGripperLimits) {
      const [limMin, limMax] = resolvedGripperLimits;
      const min32 = Math.fround(limMin);
      const max32 = Math.fround(limMax);
      if (effClosed !== null && (Math.fround(effClosed) < min32 || Math.fround(effClosed) > max32)) {
        throw new Error(
          `armd.gripper_policy.closed_rad ${effClosed} outside gripper joint limits [${limMin}, ${limMax}]`
        );
      }
      if (effOpen !== null && (Math.fround(effOpen) < min32 || Math.fround(effOpen) > max32)) {
        throw new Error(
          `armd.gripper_policy.open_rad ${effOpen} outside gripper joint limits [${limMin}, ${limMax}]`
        );
      }
    }
    if (
      effContactTorque !== null &&
      effMaxCloseTorque !== null &&
      (effContactTorque >= effMaxCloseTorque ||
        Math.fround(effContactTorque) >= Math.fround(effMaxCloseTorque) ||
        toMicroInt(effContactTorque, 'armd.gripper_policy.contact_torque_nm') >=
          toMicroInt(effMaxCloseTorque, 'armd.gripper_policy.max_close_torque_nm'))
    ) {
      throw new Error('armd.gripper_policy.contact_torque_nm must be < max_close_torque_nm');
    }
    if (gp.jaw_opening_nominal !== undefined && gp.jaw_opening_nominal !== null) {
      validateJawOpeningPoints(gp.jaw_opening_nominal, {
        closedRad: effClosed,
        openRad: effOpen,
        gripperLimits: resolvedGripperLimits,
      });
    }
  }

  if (armd.grasp !== undefined && armd.grasp !== null) {
    const grasp = armd.grasp;
    if (!isPlainObject(grasp)) {
      throw new Error('armd.grasp must be a JSON object');
    }
    const unknownGrasp = Object.keys(grasp).filter((k) => !GRASP_KEYS.has(k)).sort();
    if (unknownGrasp.length > 0) {
      throw new Error(`Unknown key(s) in armd.grasp: ${unknownGrasp.join(', ')}`);
    }
    const maxW = optFiniteNumber(grasp.max_grasp_width_m, 'armd.grasp.max_grasp_width_m');
    if (maxW !== null && (maxW < 0 || maxW > MAX_JAW_OPENING_M)) {
      throw new Error(`armd.grasp.max_grasp_width_m=${maxW} must be in [0.0, ${MAX_JAW_OPENING_M}]`);
    }
    const graspH = optFiniteNumber(grasp.grasp_height_m, 'armd.grasp.grasp_height_m');
    if (graspH !== null && (graspH < 0.005 || graspH > 0.2)) {
      throw new Error('armd.grasp.grasp_height_m must be in [0.005, 0.2] m');
    }
    const edgeToLow = optFiniteNumber(grasp.edge_to_low_m, 'armd.grasp.edge_to_low_m');
    if (edgeToLow !== null && (edgeToLow < MIN_EDGE_TO_LOW_M || edgeToLow > MAX_EDGE_TO_LOW_M)) {
      throw new Error(
        `armd.grasp.edge_to_low_m=${edgeToLow} must be in [${MIN_EDGE_TO_LOW_M}, ${MAX_EDGE_TO_LOW_M}] m`
      );
    }
  }

  return JSON.parse(JSON.stringify(armd)) as ToolArmdOverlay;
}

/** Normalize robot profile/wire alias to canonical digest `robot_id`. */
export function normalizeRobotIdForToolDigest(rawRobotId: unknown): string {
  const key = String(rawRobotId ?? '')
    .trim()
    .toLowerCase()
    .replace(/-/g, '_');
  switch (key) {
    case 'rebot_b601dm':
    case 'b601dm':
    case 'rebot_dm':
      return 'b601dm';
    case 'rebot_b601_rs':
    case 'rebot_b601rs':
    case 'b601rs':
    case 'b601_rs':
    case 'rebot_rs':
      return 'b601rs';
    case 'so_arm101':
    case 'so101':
      return 'so101';
    case 'so_arm100':
    case 'so100':
      return 'so100';
    default:
      return String(rawRobotId ?? '').trim();
  }
}

function canonicalGripperPolicy(
  armdGp: Record<string, any> | null | undefined,
  resolvedGripperPolicy: Record<string, any> | null | undefined,
  isStock: boolean,
  maxGraspWidthM: number | null,
  gripperLimits: [number, number] | null = null
): Record<string, any> | null {
  if (!armdGp && !resolvedGripperPolicy) return null;
  const merged: Record<string, any> = {
    ...stripNullishFields(resolvedGripperPolicy),
    ...stripNullishFields(armdGp),
  };

  let rawJaw = armdGp?.jaw_opening_nominal;
  if ((rawJaw === undefined || rawJaw === null) && isStock) {
    if (
      merged.stock_jaw_opening_nominal !== undefined &&
      merged.stock_jaw_opening_nominal !== null
    ) {
      rawJaw = merged.stock_jaw_opening_nominal;
    } else if (merged.jaw_opening !== undefined && merged.jaw_opening !== null) {
      rawJaw = isPlainObject(merged.jaw_opening) ? merged.jaw_opening.points : merged.jaw_opening;
    }
  } else if (
    (rawJaw === undefined || rawJaw === null) &&
    resolvedGripperPolicy &&
    !isStock &&
    resolvedGripperPolicy.jaw_opening !== undefined &&
    resolvedGripperPolicy.jaw_opening !== null
  ) {
    rawJaw = isPlainObject(resolvedGripperPolicy.jaw_opening)
      ? resolvedGripperPolicy.jaw_opening.points
      : resolvedGripperPolicy.jaw_opening;
  }

  let jawFloatPairs: Array<[number, number]> | null = null;
  let jawPairs: Array<[number, number]> | null = null;
  if (rawJaw !== undefined && rawJaw !== null) {
    if (!Array.isArray(rawJaw)) {
      throw new Error('jaw_opening_nominal must be an array');
    }
    jawFloatPairs = rawJaw.map((pair: unknown): [number, number] => {
      if (!Array.isArray(pair) || pair.length !== 2) {
        throw new Error('jaw_opening_nominal entry must be [rad, opening_m]');
      }
      return [
        finiteNumber(pair[0], 'jaw_opening_nominal.rad'),
        finiteNumber(pair[1], 'jaw_opening_nominal.opening'),
      ];
    });
    jawPairs = jawFloatPairs
      .map((pair): [number, number] => [
        toMicroInt(pair[0], 'jaw_opening_nominal.rad'),
        toMicroInt(pair[1], 'jaw_opening_nominal.opening'),
      ])
      .sort((a, b) => a[0] - b[0] || a[1] - b[1]);
  }

  validateEffectiveGripperPolicy(merged, jawFloatPairs, maxGraspWidthM, gripperLimits);

  let holdingMode: string | null = null;
  if (merged.holding_mode !== undefined && merged.holding_mode !== null) {
    if (typeof merged.holding_mode !== 'string') {
      throw new Error(`gripper_policy.holding_mode must be a string, got ${JSON.stringify(merged.holding_mode)}`);
    }
    const normMode = merged.holding_mode.trim().toLowerCase();
    if (!VALID_HOLDING_MODES.has(normMode)) {
      throw new Error(`Unsupported gripper_policy.holding_mode '${merged.holding_mode}'`);
    }
    holdingMode = normMode;
  }

  const settleMs =
    merged.settle_ms !== undefined && merged.settle_ms !== null ? merged.settle_ms : 300;

  return {
    closed_urad: toMicroOpt(merged.closed_rad, 'gripper_policy.closed_rad'),
    contact_torque_unm: toMicroOpt(merged.contact_torque_nm, 'gripper_policy.contact_torque_nm'),
    holding_gap_urad: toMicroOpt(merged.holding_gap_rad, 'gripper_policy.holding_gap_rad'),
    holding_load_fraction_um: toMicroOpt(
      merged.holding_load_fraction,
      'gripper_policy.holding_load_fraction'
    ),
    holding_mode: holdingMode,
    holding_torque_unm: toMicroOpt(merged.holding_torque_nm, 'gripper_policy.holding_torque_nm'),
    jaw_opening_nominal: jawPairs,
    max_close_torque_unm: toMicroOpt(merged.max_close_torque_nm, 'gripper_policy.max_close_torque_nm'),
    max_lead_urad: toMicroOpt(merged.max_lead_rad, 'gripper_policy.max_lead_rad'),
    open_urad: toMicroOpt(merged.open_rad, 'gripper_policy.open_rad'),
    settle_ms: settleMs,
    squeeze_urad: toMicroOpt(merged.squeeze_rad, 'gripper_policy.squeeze_rad'),
    stream_contact_speed_urad_s: toMicroOpt(
      merged.stream_contact_speed_rad_s,
      'gripper_policy.stream_contact_speed_rad_s'
    ),
  };
}

function sortKeysDeep(val: unknown): unknown {
  if (Array.isArray(val)) {
    return val.map(sortKeysDeep);
  }
  if (isPlainObject(val)) {
    const out: Record<string, unknown> = {};
    for (const key of Object.keys(val).sort()) {
      out[key] = sortKeysDeep(val[key]);
    }
    return out;
  }
  return val;
}

/** Build the canonical micro-unit payload object for `tool_config_digest` (`v1`). */
export function canonicalToolConfigPayload(
  manifest: ToolManifest | Record<string, any>,
  robotId: string,
  resolvedGripperPolicy?: Record<string, any> | null,
  opts?: { toolXml?: string | null }
): Record<string, any> {
  if (!isPlainObject(manifest)) {
    throw new Error('manifest must be a JSON object');
  }
  validateManifestCollectionTypes(manifest);
  const unknownTop = Object.keys(manifest).filter((k) => !MANIFEST_TOP_KEYS.has(k)).sort();
  if (unknownTop.length > 0) {
    throw new Error(`Unknown key(s) in tool manifest: ${unknownTop.join(', ')}`);
  }
  const robot = normalizeRobotIdForToolDigest(robotId);
  if (!robot) {
    throw new Error('robot_id must be a non-empty string');
  }
  if (!KNOWN_CANONICAL_ROBOTS.has(robot)) {
    throw new Error(`Unknown robot_id '${String(robotId)}'`);
  }

  let toolId = 'default';
  if (manifest.id !== undefined && manifest.id !== null) {
    if (typeof manifest.id !== 'string' || !manifest.id.trim()) {
      throw new Error(`tool manifest id must be a non-empty string, got ${JSON.stringify(manifest.id)}`);
    }
    toolId = manifest.id.trim();
  }
  const kind = validateToolKind(manifest.kind);
  validateToolAttachBody(manifest.attach_body);
  validateToolRobots(manifest.robots, robot, toolId);
  const isStock = toolId === 'default';

  if (isStock) {
    validateReservedDefaultTool({ manifest, toolXml: opts?.toolXml ?? null });
  } else if (robot === 'b601rs' && kind === 'gripper') {
    throw new Error(`tool '${toolId}' has kind 'gripper' but profile 'b601rs' has no gripper joint`);
  }
  const tcpCoords = resolveEffectiveToolTcpOffset(manifest, opts?.toolXml, toolId);
  if (isStock && (tcpCoords[0] !== 0 || tcpCoords[1] !== 0 || tcpCoords[2] !== 0)) {
    throw new Error("Stock tool 'default' must have zero tcp_offset");
  }
  const tcpOffsetUm: [number, number, number] = [
    toMicroInt(tcpCoords[0], 'tcp_offset[0]'),
    toMicroInt(tcpCoords[1], 'tcp_offset[1]'),
    toMicroInt(tcpCoords[2], 'tcp_offset[2]'),
  ];

  const baseline = getImmutableRobotToolBaseline(robot);
  const baseCheckPoints = getBaseCheckPointsForRobot(robot);
  const armdRaw = manifest.armd;
  if (armdRaw !== undefined && armdRaw !== null) {
    validateArmdOverlay(armdRaw, {
      tcpOffset: tcpCoords,
      closedRad: kind === 'gripper' ? (baseline?.gripper_policy.closed_rad ?? null) : null,
      openRad: kind === 'gripper' ? (baseline?.gripper_policy.open_rad ?? null) : null,
      kind,
      baseGripperPolicy: kind === 'gripper' ? (baseline?.gripper_policy ?? null) : null,
      robotId: robot,
      gripperLimits: baseline?.gripper_limits ?? null,
      baseCheckPoints,
    });
  } else if (baseCheckPoints.length > 0) {
    const effCount = countEffectiveCheckPointsEndM(baseCheckPoints, tcpCoords, []);
    if (effCount > MAX_EXTRA_CHECK_POINTS) {
      throw new Error(
        `effective check_points_end_m count ${effCount} exceeds limit ${MAX_EXTRA_CHECK_POINTS}`
      );
    }
  }
  const armdMap: Record<string, any> = isPlainObject(armdRaw) ? armdRaw : {};

  const ptsRaw: unknown[] = Array.isArray(armdMap.extra_check_points_end_m)
    ? armdMap.extra_check_points_end_m
    : [];
  const ptsMap = new Map<string, [number, number, number]>();
  for (let idx = 0; idx < ptsRaw.length; idx++) {
    const pt = checkVec3(ptsRaw[idx], `extra_check_points_end_m[${idx}]`, MAX_CHECK_POINT_NORM_M);
    const micro: [number, number, number] = [
      toMicroInt(pt[0], `extra_check_points_end_m[${idx}][0]`),
      toMicroInt(pt[1], `extra_check_points_end_m[${idx}][1]`),
      toMicroInt(pt[2], `extra_check_points_end_m[${idx}][2]`),
    ];
    ptsMap.set(`${micro[0]},${micro[1]},${micro[2]}`, micro);
  }
  const extraPointsUm = Array.from(ptsMap.values()).sort(
    (a, b) => a[0] - b[0] || a[1] - b[1] || a[2] - b[2]
  );

  let physicalContactUm: [number, number, number] | null;
  if (armdMap.physical_contact_end_m !== undefined && armdMap.physical_contact_end_m !== null) {
    const phys = checkVec3(armdMap.physical_contact_end_m, 'armd.physical_contact_end_m');
    physicalContactUm = [
      toMicroInt(phys[0], 'physical_contact_end_m[0]'),
      toMicroInt(phys[1], 'physical_contact_end_m[1]'),
      toMicroInt(phys[2], 'physical_contact_end_m[2]'),
    ];
  } else if (isStock) {
    physicalContactUm = [0, 0, 0];
  } else {
    physicalContactUm = null;
  }

  let contactOpeningUm: number | null;
  if (armdMap.contact_opening_m !== undefined && armdMap.contact_opening_m !== null) {
    contactOpeningUm = toMicroInt(armdMap.contact_opening_m, 'armd.contact_opening_m');
  } else if (isStock) {
    contactOpeningUm = 0;
  } else {
    contactOpeningUm = null;
  }

  const dynRaw = armdMap.dynamics;
  const dynamicsOut = isPlainObject(dynRaw)
    ? {
        com_moment_delta_unm: toMicroOpt(dynRaw.com_moment_delta_nm, 'dynamics.com_moment_delta_nm'),
        mass_delta_mg: toMicroOpt(dynRaw.mass_delta_kg, 'dynamics.mass_delta_kg'),
      }
    : null;

  let maxGraspWidthUm: number | null = null;
  let graspHeightUm: number | null = null;
  let edgeToLowUm: number | null = null;
  let gripperPolicyOut: Record<string, any> | null = null;

  if (kind === 'gripper') {
    const graspRaw = isPlainObject(armdMap.grasp) ? armdMap.grasp : null;
    const maxGraspWidthM =
      graspRaw?.max_grasp_width_m !== undefined && graspRaw.max_grasp_width_m !== null
        ? graspRaw.max_grasp_width_m
        : (baseline?.grasp.max_grasp_width_m ?? null);
    const graspHeightM =
      graspRaw?.grasp_height_m !== undefined && graspRaw.grasp_height_m !== null
        ? graspRaw.grasp_height_m
        : (baseline?.grasp.grasp_height_m ?? null);
    const edgeToLowM =
      graspRaw?.edge_to_low_m !== undefined && graspRaw.edge_to_low_m !== null
        ? graspRaw.edge_to_low_m
        : isStock
          ? (baseline?.grasp.stock_edge_to_low_m ?? null)
          : null;

    maxGraspWidthUm = toMicroOpt(maxGraspWidthM, 'armd.grasp.max_grasp_width_m');
    graspHeightUm = toMicroOpt(graspHeightM, 'armd.grasp.grasp_height_m');
    edgeToLowUm = toMicroOpt(edgeToLowM, 'armd.grasp.edge_to_low_m');

    const armdGp = isPlainObject(armdMap.gripper_policy) ? armdMap.gripper_policy : null;
    const baseGp = resolvedGripperPolicy
      ? { ...(baseline?.gripper_policy ?? {}), ...stripNullishFields(resolvedGripperPolicy) }
      : (baseline?.gripper_policy ?? null);
    gripperPolicyOut = canonicalGripperPolicy(
      armdGp,
      baseGp,
      isStock,
      maxGraspWidthM,
      baseline?.gripper_limits ?? null
    );
  }

  return {
    contact_opening_um: contactOpeningUm,
    dynamics: dynamicsOut,
    edge_to_low_um: edgeToLowUm,
    extra_points_um: extraPointsUm,
    grasp_height_um: graspHeightUm,
    gripper_policy: gripperPolicyOut,
    kind,
    max_grasp_width_um: maxGraspWidthUm,
    physical_contact_um: physicalContactUm,
    robot_id: robot,
    tcp_offset_um: tcpOffsetUm,
    tool_id: toolId,
    v: 1,
  };
}

/** Serialize canonical tool config payload as compact sorted-key UTF-8 JSON. */
export function canonicalToolConfigJson(
  manifest: ToolManifest | Record<string, any>,
  robotId: string,
  resolvedGripperPolicy?: Record<string, any> | null,
  opts?: { toolXml?: string | null }
): string {
  const payload = canonicalToolConfigPayload(manifest, robotId, resolvedGripperPolicy, opts);
  return JSON.stringify(sortKeysDeep(payload));
}

/** Compute `v1:<sha256>` canonical tool config digest (async WebCrypto with pure-JS fallback). */
export async function computeToolConfigDigest(
  manifest: ToolManifest | Record<string, any>,
  robotId: string,
  resolvedGripperPolicy?: Record<string, any> | null,
  opts?: { toolXml?: string | null }
): Promise<string> {
  const json = canonicalToolConfigJson(manifest, robotId, resolvedGripperPolicy, opts);
  const shaHex = await computeSha256HexWithFallback(textEncoder.encode(json));
  return `v1:${shaHex}`;
}

/** Synchronous variant of `computeToolConfigDigest` using pure-JS SHA-256. */
export function computeToolConfigDigestSync(
  manifest: ToolManifest | Record<string, any>,
  robotId: string,
  resolvedGripperPolicy?: Record<string, any> | null,
  opts?: { toolXml?: string | null }
): string {
  const json = canonicalToolConfigJson(manifest, robotId, resolvedGripperPolicy, opts);
  const shaHex = sha256HexPureJs(textEncoder.encode(json));
  return `v1:${shaHex}`;
}
