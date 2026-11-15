/**
 * ArmdCoreWasm: Type-safe, detached-ArrayBuffer-safe FFI wrapper for armd_core.wasm.
 * Provides kinematics, collision/torque/following-error guards, and Cartesian motion planning.
 */

import type { KeepoutBoxSpec } from '../adapters/types.ts';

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

  public versionSync(): ArmdVersionResponse {
    return this.callJson<ArmdVersionResponse>({ op: 'version' });
  }

  public async version(): Promise<ArmdVersionResponse> {
    return this.versionSync();
  }

  public initProfileSync(robot = 'b601dm', configJson?: any, urdfXml?: string): ArmdProfileResponse {
    return this.callJson<ArmdProfileResponse>({
      op: 'init_profile',
      robot,
      config_json: configJson ?? null,
      urdf_xml: urdfXml ?? null,
    });
  }

  public async initProfile(robot = 'b601dm', configJson?: any, urdfXml?: string): Promise<ArmdProfileResponse> {
    return this.initProfileSync(robot, configJson, urdfXml);
  }

  public setKeepoutSync(boxes: KeepoutBoxSpec[]): ArmdKeepoutResponse {
    const formattedBoxes = boxes.map((b) => ({
      name: b.name,
      min_m: b.min_m || b.min,
      max_m: b.max_m || b.max,
    }));
    return this.callJson<ArmdKeepoutResponse>({
      op: 'set_keepout',
      boxes: formattedBoxes,
    });
  }

  public async setKeepout(boxes: KeepoutBoxSpec[]): Promise<ArmdKeepoutResponse> {
    return this.setKeepoutSync(boxes);
  }

  public setToolEnvelopeSync(
    tcpOffset: [number, number, number],
    extraPointsEndM: [number, number, number][] = []
  ): ArmdEnvelopeResponse {
    return this.callJson<ArmdEnvelopeResponse>({
      op: 'set_tool_envelope',
      tcp_offset: tcpOffset,
      extra_check_points_end_m: extraPointsEndM,
    });
  }

  public async setToolEnvelope(
    tcpOffset: [number, number, number],
    extraPointsEndM: [number, number, number][] = []
  ): Promise<ArmdEnvelopeResponse> {
    return this.setToolEnvelopeSync(tcpOffset, extraPointsEndM);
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

  public planCartesianSync(req: ArmdPlanCartesianRequest): ArmdPlanCartesianResponse {
    return this.callJson<ArmdPlanCartesianResponse>({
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
  }

  public async planCartesian(req: ArmdPlanCartesianRequest): Promise<ArmdPlanCartesianResponse> {
    return this.planCartesianSync(req);
  }

  public samplePathSync(pathId: number, tS: number): ArmdSamplePathResponse {
    return this.callJson<ArmdSamplePathResponse>({
      op: 'sample_path',
      path_id: pathId,
      t_s: tS,
    });
  }

  public async samplePath(pathId: number, tS: number): Promise<ArmdSamplePathResponse> {
    return this.samplePathSync(pathId, tS);
  }

  public checkWorkspaceSync(qMotor: number[]): ArmdCheckWorkspaceResponse {
    const q7 = qMotor.length >= 7 ? qMotor.slice(0, 7) : [...qMotor, ...new Array(7 - qMotor.length).fill(0)];
    return this.callJson<ArmdCheckWorkspaceResponse>({
      op: 'check_workspace',
      q_motor: q7,
    });
  }

  public async checkWorkspace(qMotor: number[]): Promise<ArmdCheckWorkspaceResponse> {
    return this.checkWorkspaceSync(qMotor);
  }

  public resetGuardsSync(): { ok: boolean } {
    return this.callJson<{ ok: boolean }>({ op: 'reset_guards' });
  }

  public async resetGuards(): Promise<{ ok: boolean }> {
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
