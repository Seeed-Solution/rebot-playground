/**
 * ArmdCoreWasm: Type-safe, detached-ArrayBuffer-safe FFI wrapper for armd_core.wasm.
 * Provides kinematics, collision/torque/following-error guards, and Cartesian motion planning.
 */

import type { KeepoutBoxSpec } from '../adapters/types.ts';
import { MAX_CHECK_POINT_NORM_M, dedupePointsF32Tol } from '../adapters/toolDigest.ts';

export interface ArmdVersionResponse {
  ok: boolean;
  armd_version?: string;
  core_version?: number;
  code?: string;
  message?: string;
}

export interface ArmdProfileResponse {
  ok: boolean;
  profile?: {
    dof: number;
    arm_dof: number;
    model_offsets_rad: number[];
    limits?: any;
    workspace?: any;
    camera_mount?: any;
    speed_cap?: any;
    action_speed_max?: { linear_mps: number; angular_rps: number };
    following_error?: any;
    collision?: any;
    torque_guard?: any;
  };
  code?: string;
  message?: string;
}

export interface ArmdKeepoutResponse {
  ok: boolean;
  workspace_revision?: number;
  effective_boxes?: any[];
  code?: string;
  message?: string;
}

export interface ArmdEnvelopeResponse {
  ok: boolean;
  workspace_revision?: number;
  code?: string;
  message?: string;
}

export interface ArmdFkResponse {
  ok: boolean;
  xyz?: [number, number, number];
  rpy?: [number, number, number];
  rot_mat?: number[][];
  code?: string;
  message?: string;
}

export interface ArmdPlanCartesianRequest {
  q0_motor: number[];
  j7?: number;
  goal: {
    xyz: [number, number, number];
    rpy?: [number, number, number];
    mat?: number[][];
  };
  speed_mps?: number;
  angular_rps?: number;
  speed_scale?: number;
  auto_yaw?: boolean;
  include_tool_tcp?: boolean;
}

export interface ArmdPlanCartesianResponse {
  ok: boolean;
  path_id?: number;
  generation?: number;
  workspace_revision?: number;
  duration_s?: number;
  power_scale?: number;
  samples?: number;
  last_q?: number[];
  code?: string;
  message?: string;
}

export interface ArmdSamplePathResponse {
  ok: boolean;
  q_motor?: number[];
  done?: boolean;
  progress?: number;
  code?: string;
  message?: string;
}

export interface ArmdCheckWorkspaceResponse {
  ok: boolean;
  violation_total?: number;
  violated?: boolean;
  worst?: {
    point: number[];
    limit: string;
    value: number;
    bound: number;
    keepout: boolean;
  } | null;
  code?: string;
  message?: string;
}

export interface ArmdStepGuardsRequest {
  dt_s: number;
  torqued: boolean;
  q_cmd: number[];
  q_meas: number[];
  torques_nm: number[];
  collision_enabled: boolean;
  collision_sensitivity?: 'low' | 'medium' | 'high';
}

export interface ArmdStepGuardsResponse {
  ok: boolean;
  following_error?: boolean;
  following_error_joint?: number | null;
  collision?: boolean;
  collision_fault?: boolean;
  collision_hold?: boolean;
  torque_hold?: boolean;
  fault?: string | null;
  code?: string | null;
  simulation_s?: number;
  message?: string;
}

export interface ArmdComposeMjcfRequest {
  base_xml?: string;
  scene_world_xml?: string;
  tool_manifest?: any;
  tool_xml?: string;
  tool_preset?: string;
}

export interface ArmdComposeMjcfResponse {
  ok: boolean;
  xml?: string;
  mjcf_xml?: string;
  tool_manifest?: any;
  code?: string;
  message?: string;
}

export class ArmdCoreWasm {
  private instance: WebAssembly.Instance;
  private memory: WebAssembly.Memory;
  private allocFn: (len: number) => number;
  private deallocFn: (ptr: number, len: number) => void;
  private callJsonFn: (ptr: number, len: number) => bigint;
  private freeResultFn: (ptr: number, len: number) => void;
  private baseCheckPointCount = 8;
  private layeredEnvelopeAbi = false;
  private registeredKeepoutBoxes: Array<{
    name: string;
    min_m: [number, number, number];
    max_m: [number, number, number];
  }> = [];
  private profileWorkspace: {
    floor_z_m?: number | null;
    table_z_m?: number | null;
    box_min_m?: [number, number, number];
    box_max_m?: [number, number, number];
    max_reach_m?: number | null;
  } | null = null;
  private fullEnvelopePointsEndM: [number, number, number][] = [];
  private legacyCompressedOverflow = false;
  private acceptedPathIds = new Set<number>();
  private rejectedPathIds = new Set<number>();
  private allowRawSamplePath = false;
  private allowRawPlanCartesian = false;
  private allowRawInitProfile = false;
  private allowRawSetKeepout = false;
  private allowRawSetToolEnvelope = false;
  private allowRawCheckWorkspace = false;
  private lastToolEnvelopeState: {
    tcpOffset: [number, number, number];
    permanentPointsEndM: [number, number, number][];
    transientPayloadPointsEndM: [number, number, number][];
  } | null = null;

  private constructor(instance: WebAssembly.Instance) {
    this.instance = instance;
    const exports = instance.exports as Record<string, any>;
    if (!exports.memory || !exports.armd_alloc || !exports.armd_dealloc || !exports.armd_call_json || !exports.armd_free_result) {
      throw new Error('WASM module missing required armd_core ABI exports (armd_alloc, armd_dealloc, armd_call_json, armd_free_result, memory)');
    }
    this.memory = exports.memory as WebAssembly.Memory;
    this.allocFn = exports.armd_alloc as (len: number) => number;
    this.deallocFn = exports.armd_dealloc as (ptr: number, len: number) => void;
    this.callJsonFn = exports.armd_call_json as (ptr: number, len: number) => bigint;
    this.freeResultFn = exports.armd_free_result as (ptr: number, len: number) => void;
  }

  public getInstance(): WebAssembly.Instance {
    return this.instance;
  }

  public static async loadFromBytes(wasmBytes: ArrayBuffer | Uint8Array): Promise<ArmdCoreWasm> {
    const bytes = wasmBytes instanceof Uint8Array ? wasmBytes : new Uint8Array(wasmBytes);
    const compiled = (await WebAssembly.instantiate(bytes, {})) as any;
    const instance = compiled.instance || compiled;
    return new ArmdCoreWasm(instance);
  }

  public static async loadFromUrl(url: string): Promise<ArmdCoreWasm> {
    const globalAny = globalThis as any;
    if (typeof fetch === 'function') {
      try {
        const res = await fetch(url);
        if (!res.ok) {
          throw new Error(`Failed to fetch wasm from ${url}: HTTP ${res.status}`);
        }
        const buf = await res.arrayBuffer();
        return ArmdCoreWasm.loadFromBytes(buf);
      } catch (err) {
        // Fallback for file paths in Node if fetch fails
        if (typeof globalAny.process !== 'undefined' && globalAny.process.versions?.node) {
          const fs = await (Function('return import("node:fs")')() as Promise<any>);
          const cleanPath = url.startsWith('file://') ? new URL(url).pathname : url;
          const buf = fs.readFileSync(cleanPath);
          return ArmdCoreWasm.loadFromBytes(buf);
        }
        throw err;
      }
    }
    if (typeof globalAny.process !== 'undefined' && globalAny.process.versions?.node) {
      const fs = await (Function('return import("node:fs")')() as Promise<any>);
      const cleanPath = url.startsWith('file://') ? new URL(url).pathname : url;
      const buf = fs.readFileSync(cleanPath);
      return ArmdCoreWasm.loadFromBytes(buf);
    }
    throw new Error(`Neither fetch nor fs is available to load ${url}`);
  }

  /**
   * Safe FFI call helper.
   * Ensures that memory.buffer is always queried fresh after allocation & execution,
   * avoiding WebAssembly memory.grow detached ArrayBuffer exceptions.
   */
  public callJson<T = any>(req: unknown): T {
    if (req && typeof req === 'object') {
      const r = req as any;
      const op = r.op;
      if (op === 'init_profile' && !this.allowRawInitProfile) {
        return this.initProfileSync(
          r.robot ?? 'b601dm',
          r.config_json ?? undefined,
          r.urdf_xml ?? undefined
        ) as T;
      }
      if (op === 'set_keepout' && !this.allowRawSetKeepout) {
        if (!Array.isArray(r.boxes)) {
          return {
            ok: false,
            code: 'INVALID_COMMAND',
            message: 'boxes must be an array',
          } as T;
        }
        return this.setKeepoutSync(r.boxes) as T;
      }
      if (op === 'set_tool_envelope' && !this.allowRawSetToolEnvelope) {
        const permRaw = r.permanent_tool_check_points_end_m ?? r.extra_check_points_end_m ?? [];
        const transRaw = r.transient_payload_check_points_end_m ?? [];
        if (!Array.isArray(permRaw) || !Array.isArray(transRaw)) {
          return {
            ok: false,
            code: 'INVALID_COMMAND',
            message: 'tool envelope check points must be arrays',
          } as T;
        }
        return this.setToolEnvelopeSync(
          r.tcp_offset,
          permRaw as [number, number, number][],
          transRaw as [number, number, number][]
        ) as T;
      }
      if (op === 'check_workspace' && !this.allowRawCheckWorkspace) {
        if (!Array.isArray(r.q_motor)) {
          return {
            ok: false,
            code: 'INVALID_COMMAND',
            message: 'q_motor must be an array',
          } as T;
        }
        return this.checkWorkspaceSync(r.q_motor) as T;
      }
      if (op === 'plan_cartesian' && !this.allowRawPlanCartesian) {
        return this.planCartesianSync(r as ArmdPlanCartesianRequest) as T;
      }
      if (op === 'sample_path' && !this.allowRawSamplePath) {
        return this.samplePathSync(r.path_id, r.t_s) as T;
      }
    }
    const reqStr = JSON.stringify(req);
    const encoder = new TextEncoder();
    const reqBytes = encoder.encode(reqStr);
    const reqLen = reqBytes.length;

    const reqPtr = this.allocFn(reqLen);
    try {
      // Re-read memory.buffer freshly right here!
      new Uint8Array(this.memory.buffer, reqPtr, reqLen).set(reqBytes);

      const res = this.callJsonFn(reqPtr, reqLen);
      const resPtr = Number(res >> 32n);
      const resLen = Number(res & 0xffffffffn);

      try {
        // Re-read memory.buffer freshly and slice a copy before freeing!
        const resBytes = new Uint8Array(this.memory.buffer, resPtr, resLen).slice();
        const decoder = new TextDecoder();
        const resStr = decoder.decode(resBytes);
        return JSON.parse(resStr);
      } finally {
        this.freeResultFn(resPtr, resLen);
      }
    } finally {
      this.deallocFn(reqPtr, reqLen);
    }
  }

  public supportsLayeredEnvelopeAbi(): boolean {
    return this.layeredEnvelopeAbi;
  }

  public versionSync(): ArmdVersionResponse {
    const res = this.callJson<ArmdVersionResponse>({ op: 'version' });
    if (res?.ok && typeof res.core_version === 'number' && res.core_version >= 2) {
      this.layeredEnvelopeAbi = true;
    }
    return res;
  }

  public async version(): Promise<ArmdVersionResponse> {
    return this.versionSync();
  }

  public initProfileSync(robot = 'b601dm', configJson?: any, urdfXml?: string): ArmdProfileResponse {
    this.allowRawInitProfile = true;
    let res: ArmdProfileResponse;
    try {
      res = this.callJson<ArmdProfileResponse>({
        op: 'init_profile',
        robot,
        config_json: configJson ?? null,
        urdf_xml: urdfXml ?? null,
      });
    } finally {
      this.allowRawInitProfile = false;
    }
    if (res?.ok && Array.isArray(res.profile?.workspace?.check_points_end_m)) {
      this.baseCheckPointCount = res.profile!.workspace.check_points_end_m.length;
    }
    if (res?.ok) {
      this.profileWorkspace = res.profile?.workspace ?? null;
      this.registeredKeepoutBoxes = [];
      this.fullEnvelopePointsEndM = [];
      this.legacyCompressedOverflow = false;
      this.acceptedPathIds.clear();
      this.rejectedPathIds.clear();
      this.lastToolEnvelopeState = null;
    }
    if (res?.ok && (res.profile as any)?.capabilities?.layered_tool_envelope === true) {
      this.layeredEnvelopeAbi = true;
    }
    return res;
  }

  public async initProfile(robot = 'b601dm', configJson?: any, urdfXml?: string): Promise<ArmdProfileResponse> {
    return this.initProfileSync(robot, configJson, urdfXml);
  }

  public setKeepoutSync(boxes: KeepoutBoxSpec[]): ArmdKeepoutResponse {
    if (!Array.isArray(boxes)) {
      return { ok: false, code: 'INVALID_COMMAND', message: 'boxes must be an array' };
    }
    const formattedBoxes = boxes.map((b) => ({
      name: b?.name,
      min_m: b?.min_m || b?.min,
      max_m: b?.max_m || b?.max,
    }));
    this.allowRawSetKeepout = true;
    let res: ArmdKeepoutResponse;
    try {
      res = this.callJson<ArmdKeepoutResponse>({
        op: 'set_keepout',
        boxes: formattedBoxes,
      });
    } finally {
      this.allowRawSetKeepout = false;
    }
    if (res?.ok) {
      const rawBoxes = Array.isArray(res.effective_boxes) ? res.effective_boxes : formattedBoxes;
      this.registeredKeepoutBoxes = rawBoxes
        .filter(
          (b: any) =>
            b &&
            Array.isArray(b.min_m) &&
            b.min_m.length === 3 &&
            Array.isArray(b.max_m) &&
            b.max_m.length === 3
        )
        .map((b: any) => ({
          name: String(b.name ?? 'keepout'),
          min_m: [Number(b.min_m[0]), Number(b.min_m[1]), Number(b.min_m[2])] as [number, number, number],
          max_m: [Number(b.max_m[0]), Number(b.max_m[1]), Number(b.max_m[2])] as [number, number, number],
        }));
    }
    return res;
  }

  public async setKeepout(boxes: KeepoutBoxSpec[]): Promise<ArmdKeepoutResponse> {
    return this.setKeepoutSync(boxes);
  }

  private validateEnvelopePoint(pt: unknown, label: string): string | null {
    if (!Array.isArray(pt) || pt.length !== 3) {
      return `${label} must be a 3-element [x, y, z] point`;
    }
    const [x, y, z] = pt;
    if (
      typeof x !== 'number' ||
      !Number.isFinite(x) ||
      typeof y !== 'number' ||
      !Number.isFinite(y) ||
      typeof z !== 'number' ||
      !Number.isFinite(z)
    ) {
      return `${label} coordinates must be finite numbers`;
    }
    const norm = Math.hypot(x, y, z);
    if (!Number.isFinite(norm) || norm > MAX_CHECK_POINT_NORM_M) {
      return `${label} norm ${Number.isFinite(norm) ? norm.toFixed(4) : String(norm)} m exceeds max check point norm ${MAX_CHECK_POINT_NORM_M.toFixed(2)} m`;
    }
    return null;
  }

  private resolveBaseCheckPointCount(targetRobot?: string | null): number {
    if (!targetRobot) return this.baseCheckPointCount;
    const norm = targetRobot.trim().toLowerCase().replace(/-/g, '_');
    if (norm.includes('so101') || norm.includes('so_arm101') || norm.includes('so100') || norm.includes('so_arm100')) {
      return 5;
    }
    if (norm.includes('b601')) {
      return 8;
    }
    return this.baseCheckPointCount;
  }

  private prepareToolEnvelopePayload(
    tcpOffset: [number, number, number],
    permanentPointsEndM: [number, number, number][] = [],
    transientPayloadPointsEndM?: [number, number, number][],
    targetRobot?: string | null
  ):
    | {
        ok: true;
        payloadPoints: [number, number, number][];
        merged: [number, number, number][];
        legacyExtra: [number, number, number][];
        compressed: boolean;
      }
    | { ok: false; res: ArmdEnvelopeResponse } {
    if (
      !Array.isArray(tcpOffset) ||
      tcpOffset.length !== 3 ||
      !tcpOffset.every((v) => typeof v === 'number' && Number.isFinite(v))
    ) {
      return {
        ok: false,
        res: {
          ok: false,
          code: 'INVALID_COMMAND',
          message: 'tcp_offset must be 3 finite numbers',
        },
      };
    }
    const payloadPoints = transientPayloadPointsEndM ?? [];
    for (let i = 0; i < permanentPointsEndM.length; i++) {
      const err = this.validateEnvelopePoint(
        permanentPointsEndM[i],
        `permanent_tool_check_points_end_m[${i}]`
      );
      if (err) {
        return { ok: false, res: { ok: false, code: 'INVALID_COMMAND', message: err } };
      }
    }
    for (let i = 0; i < payloadPoints.length; i++) {
      const err = this.validateEnvelopePoint(
        payloadPoints[i],
        `transient_payload_check_points_end_m[${i}]`
      );
      if (err) {
        return { ok: false, res: { ok: false, code: 'INVALID_COMMAND', message: err } };
      }
    }

    const merged = dedupePointsF32Tol([...permanentPointsEndM, ...payloadPoints]);

    if (this.layeredEnvelopeAbi) {
      return {
        ok: true,
        payloadPoints,
        merged,
        legacyExtra: merged,
        compressed: false,
      };
    }

    const baseCount = this.resolveBaseCheckPointCount(targetRobot);
    const legacyTotalCap = 16;
    const legacyExtraCap = Math.max(0, legacyTotalCap - baseCount);
    if (merged.length > legacyTotalCap) {
      return {
        ok: false,
        res: {
          ok: false,
          code: 'INVALID_COMMAND',
          message: `Combined tool envelope check points (${merged.length}) exceed legacy WASM max ${legacyTotalCap} (${legacyExtraCap} extra slots)`,
        },
      };
    }

    let legacyExtra = merged;
    const compressed = merged.length > legacyExtraCap;
    if (compressed) {
      let minX = Infinity;
      let maxX = -Infinity;
      let minY = Infinity;
      let maxY = -Infinity;
      let minZ = Infinity;
      let maxZ = -Infinity;
      for (const [x, y, z] of merged) {
        if (x < minX) minX = x;
        if (x > maxX) maxX = x;
        if (y < minY) minY = y;
        if (y > maxY) maxY = y;
        if (z < minZ) minZ = z;
        if (z > maxZ) maxZ = z;
      }
      const xs = minX === maxX ? [minX] : [minX, maxX];
      const ys = minY === maxY ? [minY] : [minY, maxY];
      const zs = minZ === maxZ ? [minZ] : [minZ, maxZ];
      const aabb: [number, number, number][] = [];
      for (const x of xs) {
        for (const y of ys) {
          for (const z of zs) {
            if (Math.hypot(x, y, z) > MAX_CHECK_POINT_NORM_M) {
              return {
                ok: false,
                res: {
                  ok: false,
                  code: 'INVALID_COMMAND',
                  message: `Conservative AABB corner [${x}, ${y}, ${z}] exceeds max check point norm ${MAX_CHECK_POINT_NORM_M.toFixed(2)} m`,
                },
              };
            }
            aabb.push([x, y, z]);
          }
        }
      }
      if (aabb.length > legacyExtraCap) {
        return {
          ok: false,
          res: {
            ok: false,
            code: 'INVALID_COMMAND',
            message: `Tool envelope requires ${aabb.length} bounding corners, exceeding legacy WASM remaining slots (${legacyExtraCap})`,
          },
        };
      }
      legacyExtra = aabb;
    }

    return { ok: true, payloadPoints, merged, legacyExtra, compressed };
  }

  /** Validate candidate tool envelope + overflow AABB limits without mutating WASM or TS state. */
  public validateToolEnvelopeSync(
    tcpOffset: [number, number, number],
    permanentPointsEndM: [number, number, number][] = [],
    transientPayloadPointsEndM?: [number, number, number][],
    targetRobot?: string | null
  ): ArmdEnvelopeResponse {
    const prep = this.prepareToolEnvelopePayload(
      tcpOffset,
      permanentPointsEndM,
      transientPayloadPointsEndM,
      targetRobot
    );
    if (!prep.ok) return prep.res;
    return { ok: true };
  }

  public setToolEnvelopeSync(
    tcpOffset: [number, number, number],
    permanentPointsEndM: [number, number, number][] = [],
    transientPayloadPointsEndM?: [number, number, number][]
  ): ArmdEnvelopeResponse {
    const prep = this.prepareToolEnvelopePayload(
      tcpOffset,
      permanentPointsEndM,
      transientPayloadPointsEndM
    );
    if (!prep.ok) {
      return prep.res;
    }
    const { payloadPoints, merged, legacyExtra, compressed } = prep;

    if (this.layeredEnvelopeAbi) {
      const req: Record<string, any> = {
        op: 'set_tool_envelope',
        tcp_offset: tcpOffset,
        extra_check_points_end_m: merged,
        permanent_tool_check_points_end_m: permanentPointsEndM,
        transient_payload_check_points_end_m: payloadPoints,
      };
      this.allowRawSetToolEnvelope = true;
      let res: ArmdEnvelopeResponse;
      try {
        res = this.callJson<ArmdEnvelopeResponse>(req);
      } finally {
        this.allowRawSetToolEnvelope = false;
      }
      if (res?.ok) {
        this.fullEnvelopePointsEndM = merged.map((pt) => [pt[0], pt[1], pt[2]]);
        this.legacyCompressedOverflow = false;
        this.lastToolEnvelopeState = {
          tcpOffset: [tcpOffset[0], tcpOffset[1], tcpOffset[2]],
          permanentPointsEndM: permanentPointsEndM.map((p) => [p[0], p[1], p[2]]),
          transientPayloadPointsEndM: payloadPoints.map((p) => [p[0], p[1], p[2]]),
        };
      }
      return res;
    }

    this.allowRawSetToolEnvelope = true;
    let res: ArmdEnvelopeResponse;
    try {
      res = this.callJson<ArmdEnvelopeResponse>({
        op: 'set_tool_envelope',
        tcp_offset: tcpOffset,
        extra_check_points_end_m: legacyExtra,
      });
    } finally {
      this.allowRawSetToolEnvelope = false;
    }
    if (res?.ok) {
      this.fullEnvelopePointsEndM = merged.map((pt) => [pt[0], pt[1], pt[2]]);
      this.legacyCompressedOverflow = compressed;
      this.lastToolEnvelopeState = {
        tcpOffset: [tcpOffset[0], tcpOffset[1], tcpOffset[2]],
        permanentPointsEndM: permanentPointsEndM.map((p) => [p[0], p[1], p[2]]),
        transientPayloadPointsEndM: payloadPoints.map((p) => [p[0], p[1], p[2]]),
      };
    }
    return res;
  }

  public getToolEnvelopeState(): {
    tcpOffset: [number, number, number];
    permanentPointsEndM: [number, number, number][];
    transientPayloadPointsEndM: [number, number, number][];
  } | null {
    if (!this.lastToolEnvelopeState) return null;
    return {
      tcpOffset: [...this.lastToolEnvelopeState.tcpOffset] as [number, number, number],
      permanentPointsEndM: this.lastToolEnvelopeState.permanentPointsEndM.map(
        (p) => [...p] as [number, number, number]
      ),
      transientPayloadPointsEndM: this.lastToolEnvelopeState.transientPayloadPointsEndM.map(
        (p) => [...p] as [number, number, number]
      ),
    };
  }

  public async setToolEnvelope(
    tcpOffset: [number, number, number],
    permanentPointsEndM: [number, number, number][] = [],
    transientPayloadPointsEndM?: [number, number, number][]
  ): Promise<ArmdEnvelopeResponse> {
    return this.setToolEnvelopeSync(tcpOffset, permanentPointsEndM, transientPayloadPointsEndM);
  }

  public fkPoseSync(qMotor: number[], includeToolTcp = false): ArmdFkResponse {
    return this.callJson<ArmdFkResponse>({
      op: 'fk_pose',
      q_motor: qMotor.slice(0, 6),
      include_tool_tcp: includeToolTcp,
    });
  }

  public async fkPose(qMotor: number[], includeToolTcp = false): Promise<ArmdFkResponse> {
    return this.fkPoseSync(qMotor, includeToolTcp);
  }

  private evaluateFullEnvelopeConstraints(qMotor: number[]):
    | {
        ok: true;
        entries: Array<{
          key: string;
          depth: number;
          violated: boolean;
          point: [number, number, number];
          limit: string;
          value: number;
          bound: number;
          keepout: boolean;
        }>;
      }
    | { ok: false; message: string } {
    const fk = this.fkPoseSync(qMotor, false);
    if (!fk?.ok || !Array.isArray(fk.xyz) || fk.xyz.length < 3 || !Array.isArray(fk.rot_mat) || fk.rot_mat.length < 3) {
      return { ok: false, message: fk?.message || 'fk_pose failed during full tool envelope check' };
    }
    const r = fk.rot_mat;
    const ws = this.profileWorkspace;
    const entries: Array<{
      key: string;
      depth: number;
      violated: boolean;
      point: [number, number, number];
      limit: string;
      value: number;
      bound: number;
      keepout: boolean;
    }> = [];

    for (let ptIdx = 0; ptIdx < this.fullEnvelopePointsEndM.length; ptIdx++) {
      const pt = this.fullEnvelopePointsEndM[ptIdx];
      if (!pt.every((v) => Number.isFinite(v))) {
        return { ok: false, message: `Non-finite envelope point at index ${ptIdx}` };
      }
      const wx = fk.xyz[0] + r[0][0] * pt[0] + r[0][1] * pt[1] + r[0][2] * pt[2];
      const wy = fk.xyz[1] + r[1][0] * pt[0] + r[1][1] * pt[1] + r[1][2] * pt[2];
      const wz = fk.xyz[2] + r[2][0] * pt[0] + r[2][1] * pt[1] + r[2][2] * pt[2];
      if (!Number.isFinite(wx) || !Number.isFinite(wy) || !Number.isFinite(wz)) {
        return { ok: false, message: `Non-finite transformed world point at index ${ptIdx}` };
      }
      const worldPt: [number, number, number] = [wx, wy, wz];

      for (let boxIdx = 0; boxIdx < this.registeredKeepoutBoxes.length; boxIdx++) {
        const box = this.registeredKeepoutBoxes[boxIdx];
        const depth = Math.min(
          wx - box.min_m[0],
          box.max_m[0] - wx,
          wy - box.min_m[1],
          box.max_m[1] - wy,
          wz - box.min_m[2],
          box.max_m[2] - wz
        );
        entries.push({
          key: `pt${ptIdx}:ko:${boxIdx}`,
          depth,
          violated: depth >= 0,
          point: worldPt,
          limit: `keepout:${box.name}`,
          value: depth,
          bound: 0,
          keepout: true,
        });
      }

      if (typeof ws?.floor_z_m === 'number') {
        const depth = ws.floor_z_m - wz;
        entries.push({
          key: `pt${ptIdx}:floor_z`,
          depth,
          violated: depth > 1e-6,
          point: worldPt,
          limit: 'floor_z_m',
          value: wz,
          bound: ws.floor_z_m,
          keepout: false,
        });
      }

      if (typeof ws?.table_z_m === 'number') {
        const depth = ws.table_z_m - wz;
        entries.push({
          key: `pt${ptIdx}:table_z`,
          depth,
          violated: depth > 1e-6,
          point: worldPt,
          limit: 'table_z_m',
          value: wz,
          bound: ws.table_z_m,
          keepout: false,
        });
      }

      if (Array.isArray(ws?.box_min_m) && ws.box_min_m.length === 3 && Array.isArray(ws?.box_max_m) && ws.box_max_m.length === 3) {
        const axes = ['x', 'y', 'z'] as const;
        for (let a = 0; a < 3; a++) {
          const minD = ws.box_min_m[a] - worldPt[a];
          entries.push({
            key: `pt${ptIdx}:box_min_${axes[a]}`,
            depth: minD,
            violated: minD > 1e-6,
            point: worldPt,
            limit: `box_min_${axes[a]}`,
            value: worldPt[a],
            bound: ws.box_min_m[a],
            keepout: false,
          });
          const maxD = worldPt[a] - ws.box_max_m[a];
          entries.push({
            key: `pt${ptIdx}:box_max_${axes[a]}`,
            depth: maxD,
            violated: maxD > 1e-6,
            point: worldPt,
            limit: `box_max_${axes[a]}`,
            value: worldPt[a],
            bound: ws.box_max_m[a],
            keepout: false,
          });
        }
      }

      if (typeof ws?.max_reach_m === 'number') {
        const reach = Math.hypot(wx, wy, wz);
        const depth = reach - ws.max_reach_m;
        entries.push({
          key: `pt${ptIdx}:max_reach`,
          depth,
          violated: depth > 1e-6,
          point: worldPt,
          limit: 'max_reach_m',
          value: reach,
          bound: ws.max_reach_m,
          keepout: false,
        });
      }
    }

    return { ok: true, entries };
  }

  public planCartesianSync(req: ArmdPlanCartesianRequest): ArmdPlanCartesianResponse {
    if (!req || typeof req !== 'object' || Array.isArray(req)) {
      return {
        ok: false,
        code: 'INVALID_COMMAND',
        message: 'plan_cartesian request must be an object',
      };
    }
    if (
      !Array.isArray(req.q0_motor) ||
      req.q0_motor.length < 6 ||
      !req.q0_motor.slice(0, 6).every((v) => typeof v === 'number' && Number.isFinite(v))
    ) {
      return {
        ok: false,
        code: 'INVALID_COMMAND',
        message: 'q0_motor must be an array of at least 6 finite numbers',
      };
    }
    if (!req.goal || typeof req.goal !== 'object' || Array.isArray(req.goal)) {
      return {
        ok: false,
        code: 'INVALID_COMMAND',
        message: 'goal must be an object',
      };
    }
    this.allowRawPlanCartesian = true;
    let planRes: ArmdPlanCartesianResponse;
    try {
      planRes = this.callJson<ArmdPlanCartesianResponse>({
        op: 'plan_cartesian',
        q0_motor: req.q0_motor.slice(0, 6),
        j7: req.j7 ?? 0.0,
        goal: req.goal,
        speed_mps: req.speed_mps,
        angular_rps: req.angular_rps,
        speed_scale: req.speed_scale,
        auto_yaw: req.auto_yaw,
        include_tool_tcp: req.include_tool_tcp,
      });
    } finally {
      this.allowRawPlanCartesian = false;
    }
    if (!planRes?.ok || !planRes.path_id) {
      return planRes;
    }

    if (this.legacyCompressedOverflow && this.fullEnvelopePointsEndM.length > 0) {
      const rejectPlan = (message: string): ArmdPlanCartesianResponse => {
        this.acceptedPathIds.delete(planRes.path_id!);
        this.rejectedPathIds.add(planRes.path_id!);
        return { ok: false, code: 'WORKSPACE_VIOLATION', message };
      };

      const eval0 = this.evaluateFullEnvelopeConstraints(req.q0_motor);
      if (!eval0.ok) {
        return rejectPlan(eval0.message);
      }
      const minDepths = new Map<string, number>();
      for (const e of eval0.entries) {
        minDepths.set(e.key, e.depth);
      }

      const durationS = typeof planRes.duration_s === 'number' && planRes.duration_s > 0 ? planRes.duration_s : 0;
      const steps = Math.max(planRes.samples ?? 0, Math.ceil(durationS / 0.02), 8);
      const sampleQs: number[][] = [];
      for (let i = 0; i <= steps; i++) {
        const t = durationS > 0 ? (durationS * i) / steps : 0;
        const sample = this.samplePathRawSync(planRes.path_id, t);
        if (!sample?.ok || !Array.isArray(sample.q_motor)) {
          return rejectPlan(
            sample?.message || 'Failed to sample planned path for full tool envelope verification'
          );
        }
        sampleQs.push(sample.q_motor);
      }
      if (Array.isArray(planRes.last_q) && planRes.last_q.length > 0) {
        sampleQs.push(planRes.last_q);
      }

      for (const q of sampleQs) {
        const evalQ = this.evaluateFullEnvelopeConstraints(q);
        if (!evalQ.ok) {
          return rejectPlan(evalQ.message);
        }
        for (const e of evalQ.entries) {
          const prevMin = minDepths.get(e.key) ?? -Infinity;
          if (e.violated && (prevMin < 0 || e.depth > prevMin + 1e-6)) {
            return rejectPlan(
              `Workspace violation (${e.limit}) on full tool envelope at [${e.point.map((v) => v.toFixed(4)).join(', ')}]`
            );
          }
          if (e.depth < prevMin) {
            minDepths.set(e.key, e.depth);
          }
        }
      }
    }

    this.rejectedPathIds.delete(planRes.path_id);
    this.acceptedPathIds.add(planRes.path_id);
    return planRes;
  }

  public async planCartesian(req: ArmdPlanCartesianRequest): Promise<ArmdPlanCartesianResponse> {
    return this.planCartesianSync(req);
  }

  private samplePathRawSync(pathId: number, tS: number): ArmdSamplePathResponse {
    this.allowRawSamplePath = true;
    try {
      return this.callJson<ArmdSamplePathResponse>({
        op: 'sample_path',
        path_id: pathId,
        t_s: tS,
      });
    } finally {
      this.allowRawSamplePath = false;
    }
  }

  public samplePathSync(pathId: number, tS: number): ArmdSamplePathResponse {
    if (typeof pathId === 'number' && this.rejectedPathIds.has(pathId)) {
      return {
        ok: false,
        code: 'WORKSPACE_VIOLATION',
        message: `Path ${pathId} was rejected by full tool envelope verification`,
      };
    }
    if (typeof pathId !== 'number' || !this.acceptedPathIds.has(pathId)) {
      return {
        ok: false,
        code: 'INVALID_COMMAND',
        message: `Path ${String(pathId)} is not an accepted planned path`,
      };
    }
    return this.samplePathRawSync(pathId, tS);
  }

  public async samplePath(pathId: number, tS: number): Promise<ArmdSamplePathResponse> {
    return this.samplePathSync(pathId, tS);
  }

  public checkWorkspaceSync(qMotor: number[]): ArmdCheckWorkspaceResponse {
    const q7 = qMotor.length >= 7 ? qMotor.slice(0, 7) : [...qMotor, ...new Array(7 - qMotor.length).fill(0)];
    this.allowRawCheckWorkspace = true;
    let res: ArmdCheckWorkspaceResponse;
    try {
      res = this.callJson<ArmdCheckWorkspaceResponse>({
        op: 'check_workspace',
        q_motor: q7,
      });
    } finally {
      this.allowRawCheckWorkspace = false;
    }
    if (!res?.ok || res.violated) {
      return res;
    }
    if (this.legacyCompressedOverflow && this.fullEnvelopePointsEndM.length > 0) {
      const evalQ = this.evaluateFullEnvelopeConstraints(q7);
      if (!evalQ.ok) {
        return { ok: false, code: 'WORKSPACE_VIOLATION', message: evalQ.message };
      }
      const violated = evalQ.entries.filter((e) => e.violated);
      if (violated.length > 0) {
        let worst = violated[0];
        for (const v of violated) {
          if (v.depth > worst.depth) worst = v;
        }
        return {
          ok: true,
          violation_total: violated.length,
          violated: true,
          worst: {
            point: worst.point,
            limit: worst.limit,
            value: worst.value,
            bound: worst.bound,
            keepout: worst.keepout,
          },
        };
      }
    }
    return res;
  }

  public async checkWorkspace(qMotor: number[]): Promise<ArmdCheckWorkspaceResponse> {
    return this.checkWorkspaceSync(qMotor);
  }

  public resetGuardsSync(): { ok: boolean; code?: string; message?: string } {
    return this.callJson<{ ok: boolean; code?: string; message?: string }>({ op: 'reset_guards' });
  }

  public async resetGuards(): Promise<{ ok: boolean; code?: string; message?: string }> {
    return this.resetGuardsSync();
  }

  public stepGuardsSync(req: ArmdStepGuardsRequest): ArmdStepGuardsResponse {
    return this.callJson<ArmdStepGuardsResponse>({
      op: 'step_guards',
      dt_s: req.dt_s,
      torqued: req.torqued,
      q_cmd: req.q_cmd,
      q_meas: req.q_meas,
      torques_nm: req.torques_nm,
      collision_enabled: req.collision_enabled,
      collision_sensitivity: req.collision_sensitivity,
    });
  }

  public async stepGuards(req: ArmdStepGuardsRequest): Promise<ArmdStepGuardsResponse> {
    return this.stepGuardsSync(req);
  }

  public composeMjcfSync(req: ArmdComposeMjcfRequest): ArmdComposeMjcfResponse {
    return this.callJson<ArmdComposeMjcfResponse>({
      op: 'compose_mjcf',
      base_xml: req.base_xml,
      scene_world_xml: req.scene_world_xml,
      tool_manifest: req.tool_manifest,
      tool_xml: req.tool_xml,
      tool_preset: req.tool_preset,
    });
  }

  public async composeMjcf(req: ArmdComposeMjcfRequest): Promise<ArmdComposeMjcfResponse> {
    return this.composeMjcfSync(req);
  }
}
