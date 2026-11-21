/**
 * Job Bundle Zip Exporter for reBot Cyclops.
 * Generates deploy_profile.json, Python 3.8 main.py, feasibility_report.md, and README_DEPLOY.md,
 * then packages them into a self-contained job_bundle.zip via fflate.
 */

import { strToU8, zipSync } from 'fflate';
import {
  CANONICAL_POSE_ROLE_MAP,
  resolveCanonicalPoseName,
  type ArmdPoseBinding,
} from '../adapters/ArmdLiveAdapter.ts';
import type {
  BundleFile,
  CustomSandboxAssetV1,
  EpisodeRunResult,
  FeasibilitySummary,
  JobRunConfig,
  LevelSpec,
  RobotId,
  SandboxBlock as BaseSandboxBlock,
  SandboxSceneSpec,
  SandboxTemplateSpec,
  SandboxWorkflowSpec,
  VisionDetectorKind,
  VisionPresetId,
  WorkflowPickVision,
} from '../adapters/types.ts';
import {
  computeVisionIonBudget,
  derivePickVisionFromConfig,
  resolveVisionPipeline,
} from '../engine/levels.ts';
import {
  computeEffectiveKeepoutBoxes,
  deriveRealArmRequirements,
  inferRequiredHardwareIo,
} from '../engine/realArmDeploy.ts';
import {
  clampFirstRunMoveSpeed,
  defaultBlocksForTemplate,
  defaultSandboxSceneForTemplate,
  getTemplateObstacleLayout,
  isSandboxTemplateId,
  normalizeSandboxSceneForTemplate,
  resolveSandboxPoseName,
  type SandboxBlock,
} from '../engine/sandboxSpec.ts';

export interface DeployProfileV1 {
  format: 'rebot-deploy-profile/v1';
  profile_id: string;
  robot: RobotId;
  scene_id: string;
  tool_id: string;
  created_at: string;
  poses: Record<string, number[]>;
  pose_bindings?: Record<string, ArmdPoseBinding>;
  keepout_boxes: Array<{
    name: string;
    min_m: [number, number, number];
    max_m: [number, number, number];
  }>;
  motion: {
    speed_scale: number;
    linear_speed_mps: number;
  };
  safety: {
    collision_guard_enabled: boolean;
    collision_sensitivity: 'low' | 'medium' | 'high';
    physical_estop?: boolean;
    hardware?: {
      physical_estop: boolean;
    };
    keepout_boxes?: Array<{
      name: string;
      min_m: [number, number, number];
      max_m: [number, number, number];
    }>;
  };
  vision: {
    preset: VisionPresetId | WorkflowPickVision;
    detector: VisionDetectorKind;
    depth: boolean;
    mask_focus: boolean;
    onnx_servo: boolean;
    ion_budget_mb: number;
    ion_limit_mb: number;
    source?: 'video_embedding';
    layout?: 'embedding_v1';
    action_space?: 'joint_positions';
    state_dim?: number;
    embedding_dim?: number;
    history_len?: number;
    max_staleness_ms?: number;
    fps_staleness_budget_ms?: number;
    max_window_span_ms?: number;
    encoder_artifact_sha256?: string;
    preprocess_config_sha256?: string;
    live_execution_mode?: 'live_gated';
    wasm_note?: string;
  };
  program: {
    cycles?: number;
    via_point_z?: number;
    dwell_s?: number;
    ng_sorting?: boolean;
    policy_enabled?: boolean;
    target_label?: string;
    custom_asset?: {
      id: string;
      name: string;
      target_label?: string;
    };
    workflow?: SandboxWorkflowSpec;
    sandbox_scene?: SandboxSceneSpec;
    sandbox_blocks?: SandboxBlock[];
  };
}

const HEX_SHA256_RE = /^[0-9a-fA-F]{64}$/;
const MAX_WASM_POLICY_INPUT_WIDTH = 1024;
const MAX_EMBEDDING_STALENESS_MS = 500;
const MAX_EMBEDDING_WINDOW_SPAN_MS = 2000;
const DEFAULT_POLICY_STATE_DIM = 7;

interface VideoEmbeddingDeployMeta {
  source: 'video_embedding';
  layout: 'embedding_v1';
  action_space: 'joint_positions';
  state_dim: number;
  embedding_dim: number;
  history_len: number;
  max_staleness_ms: number;
  fps_staleness_budget_ms?: number;
  max_window_span_ms: number;
  encoder_artifact_sha256: string;
  preprocess_config_sha256: string;
  live_execution_mode: 'live_gated';
  wasm_note: string;
}

function isRmlpExportReference(value: unknown): boolean {
  if (typeof value !== 'string') return false;
  const clean = value.trim().split(/[?#]/)[0].toLowerCase();
  return clean.endsWith('.rmlp') || clean === 'rmlp' || clean.startsWith('rebot-rmlp');
}

function extractVideoEmbeddingProfileMeta(
  config: JobRunConfig,
  bundle?: BundleFile
): VideoEmbeddingDeployMeta | null {
  const manifest =
    bundle?.policy_manifest ??
    (config as unknown as { policyManifest?: any; policy_manifest?: any }).policyManifest ??
    (config as unknown as { policy_manifest?: any }).policy_manifest;

  const rmlpCandidates = [
    bundle?.model_onnx_rel,
    (bundle as any)?.model_file,
    (manifest as any)?.model_onnx_rel,
    (manifest as any)?.model_file,
    (manifest as any)?.format,
    (manifest as any)?.model_format,
    (manifest as any)?.policy_type,
    (manifest as any)?.vision?.source,
  ];
  for (const cand of rmlpCandidates) {
    if (isRmlpExportReference(cand)) {
      throw new Error(
        `WASM_RMLP_UNSUPPORTED: Browser WASM and playground exporter reject .rmlp policy references (${String(cand)}).`
      );
    }
  }

  if (!manifest || typeof manifest !== 'object') return null;
  const vision = (manifest as any).vision;
  if (!vision || typeof vision !== 'object' || vision.source !== 'video_embedding') {
    return null;
  }

  if ((manifest as any).format !== 'rebot-onnx-policy/v1') {
    throw new Error(
      `INVALID_MANIFEST: expected format 'rebot-onnx-policy/v1', got '${String((manifest as any).format)}'`
    );
  }
  if ((manifest as any).action_space !== 'joint_positions') {
    throw new Error(
      `UNSUPPORTED_ACTION_SPACE: video_embedding policy requires action_space === 'joint_positions', got '${String((manifest as any).action_space)}'`
    );
  }

  const layout = vision.layout;
  const embeddingDim = vision.embedding_dim ?? (manifest as any).embedding_dim;
  const historyLen = vision.history_len ?? (manifest as any).history_len;
  const encoderSha = vision.encoder_artifact_sha256 ?? (manifest as any).encoder_artifact_sha256;
  const preprocessSha = vision.preprocess_config_sha256 ?? (manifest as any).preprocess_config_sha256;
  const maxStaleness = vision.max_staleness_ms ?? (manifest as any).max_staleness_ms;
  const fpsStaleness = vision.fps_staleness_budget_ms ?? (manifest as any).fps_staleness_budget_ms;
  const maxWindowSpan = vision.max_window_span_ms ?? (manifest as any).max_window_span_ms;

  let shapeStateDim: number | undefined;
  const stateShape = (manifest as any).inputs?.state?.shape;
  if (stateShape !== undefined) {
    if (!Array.isArray(stateShape) || stateShape.length === 0) {
      throw new Error('INVALID_MANIFEST: inputs.state.shape must be a non-empty array');
    }
    const lastDim = stateShape[stateShape.length - 1];
    if (!Number.isInteger(lastDim) || lastDim < 1) {
      throw new Error(`INVALID_MANIFEST: invalid inputs.state.shape last dim '${String(lastDim)}'`);
    }
    shapeStateDim = lastDim;
  }
  const explicitStateDim = (manifest as any).state_dim;
  if (explicitStateDim !== undefined && (!Number.isInteger(explicitStateDim) || explicitStateDim < 1)) {
    throw new Error(`INVALID_MANIFEST: state_dim must be an integer >= 1, got '${String(explicitStateDim)}'`);
  }
  if (shapeStateDim !== undefined && explicitStateDim !== undefined && shapeStateDim !== explicitStateDim) {
    throw new Error(
      `INVALID_MANIFEST: conflicting state_dim (${explicitStateDim}) and inputs.state.shape (${shapeStateDim})`
    );
  }
  const stateDim: number = explicitStateDim ?? shapeStateDim ?? DEFAULT_POLICY_STATE_DIM;

  if (layout !== 'embedding_v1') {
    throw new Error(`INVALID_MANIFEST: video_embedding layout must be 'embedding_v1', got '${String(layout)}'`);
  }
  if (!Number.isInteger(embeddingDim) || embeddingDim < 1) {
    throw new Error(`INVALID_MANIFEST: embedding_dim must be >= 1, got '${String(embeddingDim)}'`);
  }
  if (!Number.isInteger(historyLen) || historyLen < 1) {
    throw new Error(`INVALID_MANIFEST: history_len must be >= 1, got '${String(historyLen)}'`);
  }
  const totalWidth = stateDim + embeddingDim * historyLen;
  if (totalWidth > MAX_WASM_POLICY_INPUT_WIDTH) {
    throw new Error(
      `WIDTH_BUDGET_EXCEEDED: state_dim (${stateDim}) + embedding_dim (${embeddingDim}) * history_len (${historyLen}) = ${totalWidth} exceeds ${MAX_WASM_POLICY_INPUT_WIDTH}`
    );
  }
  if (
    !Number.isInteger(maxStaleness) ||
    maxStaleness < 1 ||
    maxStaleness > MAX_EMBEDDING_STALENESS_MS
  ) {
    throw new Error(
      `INVALID_MANIFEST: max_staleness_ms must be an integer in 1..=${MAX_EMBEDDING_STALENESS_MS}, got '${String(maxStaleness)}'`
    );
  }
  if (fpsStaleness !== undefined && fpsStaleness !== null) {
    if (!Number.isInteger(fpsStaleness) || fpsStaleness < 1) {
      throw new Error(
        `INVALID_MANIFEST: fps_staleness_budget_ms must be an integer >= 1, got '${String(fpsStaleness)}'`
      );
    }
  }
  if (
    !Number.isInteger(maxWindowSpan) ||
    maxWindowSpan < 1 ||
    maxWindowSpan > MAX_EMBEDDING_WINDOW_SPAN_MS
  ) {
    throw new Error(
      `INVALID_MANIFEST: max_window_span_ms must be an integer in 1..=${MAX_EMBEDDING_WINDOW_SPAN_MS}, got '${String(maxWindowSpan)}'`
    );
  }
  if (historyLen > 1 && maxWindowSpan < maxStaleness) {
    throw new Error(
      `INVALID_MANIFEST: history_len (${historyLen}) > 1 requires max_window_span_ms (${maxWindowSpan}) >= max_staleness_ms (${maxStaleness})`
    );
  }
  if (typeof encoderSha !== 'string' || !HEX_SHA256_RE.test(encoderSha)) {
    throw new Error('INVALID_MANIFEST: encoder_artifact_sha256 must be a 64-char hex string');
  }
  if (typeof preprocessSha !== 'string' || !HEX_SHA256_RE.test(preprocessSha)) {
    throw new Error('INVALID_MANIFEST: preprocess_config_sha256 must be a 64-char hex string');
  }

  return {
    source: 'video_embedding',
    layout: 'embedding_v1',
    action_space: 'joint_positions',
    state_dim: stateDim,
    embedding_dim: embeddingDim,
    history_len: historyLen,
    max_staleness_ms: maxStaleness,
    ...(typeof fpsStaleness === 'number' ? { fps_staleness_budget_ms: fpsStaleness } : {}),
    max_window_span_ms: maxWindowSpan,
    encoder_artifact_sha256: encoderSha.toLowerCase(),
    preprocess_config_sha256: preprocessSha.toLowerCase(),
    live_execution_mode: 'live_gated',
    wasm_note:
      'Real-arm live runs on armd onboard live_gated, never from browser WASM; PC rebot-policy is mock/sim/shadow only.',
  };
}

export function defaultPosesForRobot(robot: RobotId): Record<string, number[]> {
  if (robot === 'so-arm101') {
    return {
      home: [0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
      scan: [0.0, -0.45, 0.45, 0.95, 0.0, 0.0],
      pick: [0.269, -0.475, 1.007, 0.568, 0.0, 0.0],
      place: [-0.340, -0.480, 1.010, 0.570, 0.0, 0.0],
    };
  }
  return {
    home: [0.0, 0.0, 0.0, 0.0, 0.0, 1.5708, 0.0],
    scan: [0.0, -1.167, -1.565, 1.435, 0.0, 1.5708, 0.0],
    pick: [-0.515, -1.188, -0.903, 0.811, -0.253, 1.118, 0.0],
    place: [0.450, -1.210, -0.890, 0.820, 0.220, 2.020, 0.0],
  };
}

export function buildDeployProfileJson(
  config: JobRunConfig,
  levelOrTemplate: LevelSpec | SandboxTemplateSpec,
  _result?: EpisodeRunResult,
  bundle?: BundleFile,
  customAsset?: CustomSandboxAssetV1 | null,
  poseBindings?: ReadonlyArray<ArmdPoseBinding> | Record<string, ArmdPoseBinding> | null
): DeployProfileV1 {
  const robot: RobotId = customAsset?.robot ?? ('robot' in levelOrTemplate ? levelOrTemplate.robot : 'b601dm');

  // Strict safety clamping: max speed_scale <= 0.3 for first real run on arm, linear <= 0.04 m/s
  const safeSpeedScale = clampFirstRunSpeedScale(config.speedScale);
  const safeLinearMps = clampFirstRunLinearMps(config.linearSpeedMps);

  const keepoutBoxes: Array<{
    name: string;
    min_m: [number, number, number];
    max_m: [number, number, number];
  }> = [];

  if (config.keepoutActive) {
    const manifestBoxes = bundle?.scene_manifest?.keepout_boxes;
    if (Array.isArray(manifestBoxes) && manifestBoxes.length > 0) {
      for (const box of manifestBoxes) {
        keepoutBoxes.push({
          name: box.name || 'keepout',
          min_m: (box.min_m || box.min) as [number, number, number],
          max_m: (box.max_m || box.max) as [number, number, number],
        });
      }
    } else {
      const sceneId = levelOrTemplate.id;
      if (sceneId === 'level4_inspection' || sceneId === 'template_pcb') {
        keepoutBoxes.push({
          name: 'divider_wall',
          min_m: [0.175, -0.07, 0.0],
          max_m: [0.325, -0.06, 0.055],
        });
        keepoutBoxes.push({
          name: 'bin_divider',
          min_m: [0.198, 0.09, 0.0],
          max_m: [0.212, 0.19, 0.042],
        });
      } else if (sceneId === 'level5_policy') {
        keepoutBoxes.push({
          name: 'divider_wall',
          min_m: [0.175, -0.07, 0.0],
          max_m: [0.325, -0.06, 0.055],
        });
      } else if (sceneId === 'level3_pcb') {
        keepoutBoxes.push({
          name: 'divider_wall',
          min_m: [0.175, -0.07, 0.0],
          max_m: [0.325, -0.06, 0.055],
        });
        keepoutBoxes.push({
          name: 'aoi_column',
          min_m: [0.242, -0.082, 0.0],
          max_m: [0.292, -0.048, 0.155],
        });
      } else if (sceneId.includes('coffee') || sceneId.includes('speed')) {
        keepoutBoxes.push({
          name: 'espresso_column',
          min_m: [0.365, 0.03, 0.0],
          max_m: [0.46, 0.175, 0.25],
        });
      } else if (sceneId === 'template_screwdriver') {
        keepoutBoxes.push({
          name: 'rear_guard_keepout',
          min_m: [0.32, -0.07, 0.0],
          max_m: [0.34, 0.07, 0.08],
        });
      } else if (sceneId === 'template_so101_pick') {
        // empty []
      }
    }
  }

  const effectiveKeepouts = computeEffectiveKeepoutBoxes({
    templateId: levelOrTemplate.id,
    baseKeepouts: keepoutBoxes,
    sandboxScene: config.sandboxScene,
    customKeepouts: customAsset?.keepoutBoxes ?? config.customKeepoutBoxes ?? [],
    keepoutActive: Boolean(config.keepoutActive),
  });
  keepoutBoxes.length = 0;
  for (const box of effectiveKeepouts) {
    keepoutBoxes.push({
      name: box.name,
      min_m: [...(box.min_m ?? box.min)] as [number, number, number],
      max_m: [...(box.max_m ?? box.max)] as [number, number, number],
    });
  }

  const rawPoses = { ...defaultPosesForRobot(robot), ...(config.taughtPoses || {}) };
  const poses: Record<string, number[]> = Object.fromEntries(
    Object.entries(rawPoses).map(([k, v]) => [k, Array.isArray(v) ? [...v] : []])
  );

  const videoEmbeddingMeta = extractVideoEmbeddingProfileMeta(config, bundle);
  const visionPipe = resolveVisionPipeline(config);
  const ion = computeVisionIonBudget(visionPipe);
  const derivedVision =
    config.sandboxWorkflow?.pickVision ?? derivePickVisionFromConfig(config);
  const visionPreset =
    config.visionPreset ?? (config.policyEnabled || videoEmbeddingMeta ? 'closed_loop' : derivedVision);
  const explicitTargetLabel =
    config.sandboxBlocks?.find((b) => b.kind === 'detect')?.targetLabel?.trim() ||
    customAsset?.targetLabel?.trim() ||
    undefined;

  const normalizedBindings = normalizePoseBindingsMap(poseBindings);
  const profile: DeployProfileV1 = {
    format: 'rebot-deploy-profile/v1',
    profile_id: `job_${levelOrTemplate.id}_${Date.now()}`,
    robot,
    scene_id: levelOrTemplate.id,
    tool_id: config.toolId,
    created_at: new Date().toISOString(),
    poses,
    ...(Object.keys(normalizedBindings).length > 0 ? { pose_bindings: normalizedBindings } : {}),
    keepout_boxes: keepoutBoxes,
    motion: {
      speed_scale: safeSpeedScale,
      linear_speed_mps: safeLinearMps,
    },
    safety: {
      collision_guard_enabled: config.collisionGuard ?? true,
      collision_sensitivity: 'medium',
      keepout_boxes: keepoutBoxes,
      physical_estop: robot !== 'so-arm101',
      hardware: {
        physical_estop: robot !== 'so-arm101',
      },
    },
    vision: {
      preset: visionPreset,
      detector: visionPipe.detector,
      depth: visionPipe.depth,
      mask_focus: visionPipe.maskFocus,
      onnx_servo: Boolean(visionPipe.onnxServo || videoEmbeddingMeta),
      ion_budget_mb: ion.usedMb,
      ion_limit_mb: ion.totalMb,
      ...(videoEmbeddingMeta ? videoEmbeddingMeta : {}),
    },
    program: {
      cycles: 10,
      via_point_z: finiteOr(config.viaPointZ, 0.11),
      dwell_s: finiteOr(config.dwellS, 1.5),
      ng_sorting: config.ngSorting ?? false,
      policy_enabled: Boolean(config.policyEnabled || videoEmbeddingMeta),
      ...(explicitTargetLabel ? { target_label: explicitTargetLabel } : {}),
      ...(customAsset
        ? {
            custom_asset: {
              id: customAsset.id,
              name: customAsset.name,
              ...(customAsset.targetLabel ? { target_label: customAsset.targetLabel } : {}),
            },
          }
        : {}),
      ...(config.sandboxWorkflow ? { workflow: { ...config.sandboxWorkflow } } : {}),
      ...(config.sandboxScene
        ? { sandbox_scene: normalizeSandboxSceneForTemplate(levelOrTemplate.id, config.sandboxScene) }
        : {}),
      ...(config.sandboxBlocks && config.sandboxBlocks.length > 0
        ? { sandbox_blocks: config.sandboxBlocks.map((b) => ({ ...b })) }
        : {}),
    },
  };

  return profile;
}

function finiteOr(v: unknown, fallback: number): number {
  return typeof v === 'number' && Number.isFinite(v) ? v : fallback;
}

function clampFirstRunSpeedScale(v: unknown): number {
  return Math.min(0.3, Math.max(0.1, finiteOr(v, 0.3)));
}

function clampFirstRunLinearMps(v: unknown): number {
  return Math.min(0.04, Math.max(0.005, finiteOr(v, 0.04)));
}

function commentSafe(s: string): string {
  return String(s).replace(/[\r\n]+/g, '');
}

function pyStr(s: string): string {
  return JSON.stringify(String(s));
}

function normalizePoseBindingsMap(
  poseBindings?: ReadonlyArray<ArmdPoseBinding> | Record<string, ArmdPoseBinding> | null
): Record<string, ArmdPoseBinding> {
  const out: Record<string, ArmdPoseBinding> = {};
  if (!poseBindings) return out;
  const items = Array.isArray(poseBindings) ? poseBindings : Object.values(poseBindings);
  for (const item of items) {
    if (!item || typeof item.name !== 'string' || !item.name.trim()) continue;
    const rawName = item.name.trim();
    const canonicalName = Object.prototype.hasOwnProperty.call(CANONICAL_POSE_ROLE_MAP, rawName)
      ? resolveCanonicalPoseName(rawName)
      : rawName;
    out[canonicalName] = {
      name: canonicalName,
      ...(item.role ? { role: item.role } : {}),
      pose_id: String(item.pose_id ?? '').trim(),
      content_sha256: String(item.content_sha256 ?? '').trim(),
      ...(Array.isArray(item.joint_names) ? { joint_names: item.joint_names.map(String) } : {}),
    };
  }
  return out;
}

function buildRequiredPosesList(
  requiredPoseNames: string[],
  poseBindings?: ReadonlyArray<ArmdPoseBinding> | Record<string, ArmdPoseBinding> | null
): Array<{
  name: string;
  pose_id: string | null;
  content_sha256: string | null;
  joint_names: string[] | null;
}> {
  const bindingsMap = normalizePoseBindingsMap(poseBindings);
  const orderedNames: string[] = [];
  for (const rawName of requiredPoseNames) {
    const clean = rawName.trim();
    if (clean && !orderedNames.includes(clean)) orderedNames.push(clean);
  }

  return orderedNames.map((name) => {
    const bound = bindingsMap[name];
    return {
      name,
      pose_id: bound?.pose_id || null,
      content_sha256: bound?.content_sha256 || null,
      joint_names: bound?.joint_names ? [...bound.joint_names] : null,
    };
  });
}

function renderRequiredPosesPy(
  entries: Array<{
    name: string;
    pose_id: string | null;
    content_sha256: string | null;
    joint_names: string[] | null;
  }>
): string {
  const lines = entries.map((e) => {
    const pid = e.pose_id ? pyStr(e.pose_id) : 'None';
    const sha = e.content_sha256 ? pyStr(e.content_sha256) : 'None';
    const jn = e.joint_names ? `[${e.joint_names.map((j) => pyStr(j)).join(', ')}]` : 'None';
    return `    {"name": ${pyStr(e.name)}, "pose_id": ${pid}, "content_sha256": ${sha}, "joint_names": ${jn}},`;
  });
  return `REQUIRED_POSES = [\n${lines.join('\n')}\n]`;
}

const SANDBOX_RUNTIME_HELPERS_PY = `def _resolve_armd_base_url() -> str:
    raw = (os.environ.get("REBOT_HOST") or "127.0.0.1").strip()
    if not raw:
        raw = "127.0.0.1"
    if "://" in raw:
        return raw.rstrip("/")
    if raw.startswith("["):
        if "]:" in raw:
            return f"http://{raw}"
        return f"http://{raw.split(']', 1)[0]}]:8765"
    if raw.count(":") == 1:
        return f"http://{raw}"
    if ":" in raw:
        return f"http://[{raw}]:8765"
    return f"http://{raw}:8765"


def _get_preflight_auth_headers(base_url: str) -> Dict[str, str]:
    headers: Dict[str, str] = {"Accept": "application/json"}
    env_token = (os.environ.get("REBOT_OPERATOR_TOKEN") or "").strip()
    if not env_token:
        return headers
    parsed = urllib.parse.urlparse(base_url)
    host = (parsed.hostname or "").lower()
    is_loopback = host in ("127.0.0.1", "localhost", "::1")
    allow_insecure = os.environ.get("REBOT_ALLOW_INSECURE_OPERATOR_AUTH", "") == "1"
    if parsed.scheme != "https" and not is_loopback and not allow_insecure:
        raise RuntimeError(
            "INSECURE_TRANSPORT: Refusing to send REBOT_OPERATOR_TOKEN over plain http:// "
            "to non-loopback host without REBOT_ALLOW_INSECURE_OPERATOR_AUTH=1"
        )
    headers["Authorization"] = f"Bearer {env_token}"
    return headers


class _NoRedirectHandler(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        raise RuntimeError(
            f"REDIRECT_BLOCKED: Refusing HTTP {code} redirect while reading {req.full_url}"
        )


def _fetch_poses_payload(base_url: str, headers: Dict[str, str]) -> Dict[str, Any]:
    req = urllib.request.Request(f"{base_url}/api/v1/poses", headers=headers, method="GET")
    opener = urllib.request.build_opener(_NoRedirectHandler())
    try:
        with opener.open(req, timeout=5.0) as resp:
            if resp.status >= 400:
                raise RuntimeError(f"HTTP {resp.status} reading {base_url}/api/v1/poses")
            data = json.loads(resp.read().decode("utf-8"))
    except urllib.error.HTTPError as err:
        raise RuntimeError(f"HTTP {err.code} reading {base_url}/api/v1/poses: {err.reason}") from err
    except (urllib.error.URLError, OSError) as err:
        raise RuntimeError(f"Failed to read {base_url}/api/v1/poses: {err}") from err
    if not isinstance(data, dict) or not isinstance(data.get("poses"), list):
        raise RuntimeError("Invalid /api/v1/poses response: expected JSON object with 'poses' list")
    return data


def _is_hex_sha256(value: Any) -> bool:
    if not isinstance(value, str) or len(value) != 64:
        return False
    for ch in value:
        if ch not in "0123456789abcdefABCDEF":
            return False
    return True


def verify_poses_preflight(
    required_poses: List[Dict[str, Any]],
    expected_snapshot: Optional[Dict[str, Dict[str, Any]]] = None,
    base_url: Optional[str] = None,
) -> Dict[str, Dict[str, Any]]:
    """Read-only GET /api/v1/poses check verifying pose_id, content_sha256, joint_names, and not stale."""
    resolved_base = base_url if base_url else _resolve_armd_base_url()
    headers = _get_preflight_auth_headers(resolved_base)
    data = _fetch_poses_payload(resolved_base, headers)
    top_joint_names = data.get("joint_names")
    by_name: Dict[str, Dict[str, Any]] = {}
    for entry in data.get("poses", []):
        if isinstance(entry, dict) and isinstance(entry.get("name"), str):
            by_name[entry["name"]] = entry

    verified: Dict[str, Dict[str, Any]] = {}
    for req in required_poses:
        name = str(req["name"])
        exp_id = req.get("pose_id")
        if not isinstance(exp_id, str) or not exp_id.strip():
            raise RuntimeError(f"POSE_BINDING_MISSING: Pose '{name}' missing expected pose_id binding")
        exp_sha = req.get("content_sha256")
        if not _is_hex_sha256(exp_sha):
            raise RuntimeError(
                f"POSE_BINDING_MISSING: Pose '{name}' missing expected 64-char content_sha256 binding"
            )
        exp_joints = req.get("joint_names")
        if (
            not isinstance(exp_joints, list)
            or len(exp_joints) == 0
            or not all(isinstance(j, str) and j for j in exp_joints)
        ):
            raise RuntimeError(f"POSE_BINDING_MISSING: Pose '{name}' missing expected joint_names binding")

        if name not in by_name:
            raise RuntimeError(f"POSE_NOT_FOUND: Required pose '{name}' not found in /api/v1/poses")
        actual = by_name[name]
        stale_val = actual.get("stale")
        if stale_val is not None and stale_val is not False:
            raise RuntimeError(f"DATA_STALE: Pose '{name}' is stale ({stale_val}); re-teach before running")

        actual_id = actual.get("pose_id") or actual.get("id")
        if not isinstance(actual_id, str) or not actual_id.strip():
            raise RuntimeError(f"POSE_ID_MISSING: Pose '{name}' missing pose_id/id")
        if actual_id != exp_id:
            raise RuntimeError(
                f"POSE_ID_MISMATCH: Pose '{name}' pose_id mismatch (expected {exp_id}, got {actual_id})"
            )

        actual_sha = actual.get("content_sha256")
        if not _is_hex_sha256(actual_sha):
            raise RuntimeError(f"POSE_HASH_MISSING: Pose '{name}' missing valid 64-char content_sha256")
        if actual_sha != exp_sha:
            raise RuntimeError(
                f"POSE_HASH_MISMATCH: Pose '{name}' content_sha256 mismatch (expected {exp_sha}, got {actual_sha})"
            )

        actual_joints = actual.get("joint_names") if actual.get("joint_names") is not None else top_joint_names
        if (
            not isinstance(actual_joints, list)
            or len(actual_joints) == 0
            or not all(isinstance(j, str) and j for j in actual_joints)
        ):
            raise RuntimeError(f"POSE_JOINTS_MISSING: Pose '{name}' missing valid joint_names")
        if list(actual_joints) != list(exp_joints):
            raise RuntimeError(
                f"POSE_JOINTS_MISMATCH: Pose '{name}' joint_names mismatch (expected {exp_joints}, got {actual_joints})"
            )

        if expected_snapshot is not None and name in expected_snapshot:
            prev = expected_snapshot[name]
            if (
                actual_id != prev["pose_id"]
                or actual_sha != prev["content_sha256"]
                or list(actual_joints) != list(prev["joint_names"])
            ):
                raise RuntimeError(
                    f"POSE_CHANGED_BETWEEN_PHASES: Pose '{name}' changed between Phase 1 and Phase 2 preflight"
                )

        verified[name] = {
            "pose_id": actual_id,
            "content_sha256": actual_sha,
            "joint_names": list(actual_joints),
        }
    return verified


def run_step(arm: Arm, label: str, fn):
    """Execute a single motion/action step, retrying only this step once on COLLISION."""
    arm.feed()
    print(f"-> {label}...")
    try:
        return fn()
    except ActionFailed as exc:
        if exc.code == "COLLISION":
            print(f"[COLLISION] Guard stopped at '{label}'. Waiting for workspace to clear...")
            arm.wait_until_clear(timeout_s=10)
            print(f"Workspace clear, retrying step '{label}' once...")
            arm.feed()
            return fn()
        raise


def set_tool_io(name: str, value):
    """Post tool IO state to simulation IO proxy if configured, or fail safely."""
    io_url = os.environ.get("REBOT_SIM_IO_URL")
    if io_url:
        target = f"{io_url.rstrip('/')}/sim/io"
        req = urllib.request.Request(
            target,
            data=json.dumps({name: value}).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        try:
            with urllib.request.urlopen(req, timeout=2.0) as resp:
                if resp.status >= 400:
                    raise RuntimeError(f"HTTP {resp.status} posting IO '{name}' to {target}")
        except urllib.error.HTTPError as err:
            raise RuntimeError(f"HTTP {err.code} posting IO '{name}' to {target}: {err.reason}") from err
        except (urllib.error.URLError, OSError) as err:
            raise RuntimeError(f"Failed to connect to IO proxy at {target}: {err}") from err
    elif os.environ.get("REBOT_ALLOW_DRY_IO") == "1":
        print(f"[DRY_IO] IO '{name}' set to {value} (REBOT_ALLOW_DRY_IO=1)")
    else:
        if REQUIRED_HARDWARE_IO:
            raise RuntimeError(
                f"Tool '{TOOL_ID}' requires digital IO '{name}', but neither "
                "REBOT_SIM_IO_URL nor REBOT_ALLOW_DRY_IO=1 is set. "
                "Set REBOT_SIM_IO_URL or run with REBOT_ALLOW_DRY_IO=1."
            )


def get_sim_io() -> dict:
    """Read simulation IO state from proxy."""
    io_url = os.environ.get("REBOT_SIM_IO_URL")
    if not io_url:
        return {}
    target = f"{io_url.rstrip('/')}/sim/io"
    req = urllib.request.Request(target, headers={"Accept": "application/json"}, method="GET")
    try:
        with urllib.request.urlopen(req, timeout=2.0) as resp:
            if resp.status >= 400:
                raise RuntimeError(f"HTTP {resp.status} reading IO from {target}")
            return json.loads(resp.read().decode("utf-8"))
    except urllib.error.HTTPError as err:
        raise RuntimeError(f"HTTP {err.code} reading IO from {target}: {err.reason}") from err
    except (urllib.error.URLError, OSError) as err:
        raise RuntimeError(f"Failed to connect to IO proxy at {target}: {err}") from err`;

export function renderSandboxPython38Script(params: {
  templateId: string;
  robot: RobotId;
  toolId: string;
  speedScale: number;
  linearSpeedMps: number;
  viaPointZ: number;
  dwellS: number;
  ngSorting: boolean;
  cycles: number;
  scene: SandboxSceneSpec;
  blocks: SandboxBlock[];
  requiredHardwareIo?: string[];
  poseBindings?: Record<string, ArmdPoseBinding> | ReadonlyArray<ArmdPoseBinding> | null;
  videoEmbedding?: VideoEmbeddingDeployMeta | null;
}): string {
  const {
    templateId,
    robot,
    toolId,
    ngSorting,
    scene,
    blocks,
  } = params;
  const requiredIo = inferRequiredHardwareIo({
    toolId,
    configRequiredIo: params.requiredHardwareIo,
  });
  const usesSuctionIo = requiredIo.some((ch) => ch.toLowerCase().includes('vacuum'));
  const usesSpindleIo = requiredIo.some((ch) => ch.toLowerCase().includes('spindle'));
  const ioListLiteral = `[${requiredIo.map((ch) => pyStr(ch)).join(', ')}]`;
  const speedScale = clampFirstRunSpeedScale(params.speedScale);
  const linearSpeedMps = clampFirstRunLinearMps(params.linearSpeedMps);
  const viaPointZ = finiteOr(params.viaPointZ, 0.11);
  const dwellS = finiteOr(params.dwellS, 1.5);
  const maxBlockDwell = blocks.reduce((max, b) => {
    if (b.kind === 'station' && (b.station ?? 'dwell') !== 'aoi') {
      return Math.max(max, finiteOr(b.dwellS, dwellS));
    }
    return max;
  }, dwellS);
  const guardTimeoutS = Math.max(15.0, Math.ceil(maxBlockDwell + 10.0));
  const cycles = Math.max(1, Math.round(finiteOr(params.cycles, 10)));

  const isSo101 = robot === 'so-arm101' || templateId === 'template_so101_pick';
  const autoYaw = isSo101 ? ', auto_yaw=True' : '';
  const layout = getTemplateObstacleLayout(templateId);

  const pickXyz: [number, number, number] =
    templateId === 'template_coffee'
      ? [0.27, -0.1, 0.052]
      : templateId === 'template_screwdriver'
        ? [0.23, -0.025, 0.022]
        : templateId === 'template_so101_pick'
          ? [0.22, -0.068, 0.015]
          : [0.23, -0.14, 0.018];
  const stationXyz: [number, number, number] =
    templateId === 'template_coffee'
      ? [0.32, 0.088, 0.058]
      : templateId === 'template_screwdriver'
        ? [0.27, 0.025, 0.022]
        : templateId === 'template_so101_pick'
          ? [0.22, 0.01, 0.085]
          : [0.27, 0.01, 0.03];
  const primaryXyz: [number, number, number] =
    templateId === 'template_coffee'
      ? [0.255, -0.14, 0.05]
      : templateId === 'template_screwdriver'
        ? [0.25, 0.0, 0.09]
        : templateId === 'template_so101_pick'
          ? [0.22, 0.08, 0.045]
          : [0.26, 0.14, 0.03];
  const ngBinXyz: [number, number, number] = [0.16, 0.14, 0.03];

  const hasNgPlace = blocks.some((b) => b.kind === 'place' && b.target === 'ng_bin');
  const hasPrimaryPlace = blocks.some(
    (b) => b.kind === 'place' && (b.target === 'primary' || b.target === 'tray' || !b.target)
  );
  const fmtTuple = (p: [number, number, number]): string =>
    `(${p[0].toFixed(3)}, ${p[1].toFixed(3)}, ${p[2].toFixed(3)})`;

  const usesVision = blocks.some((b) => b.kind === 'detect' && (b.vision ?? 'fixed') !== 'fixed');
  const stepLines: string[] = [
    `    detected = None`,
    `    is_ng = False`,
    `    is_holding = False`,
    `    detect_failed = False`,
    `    placed = False`,
    ...(usesVision
      ? [`    run_step(arm, "Move to scan pose", lambda: arm.move_to_pose(${pyStr(resolveCanonicalPoseName('scan'))}, speed_scale=speed_scale, tag="scan"))`]
      : []),
  ];

  const pushGuarded = (idx: number, blockKind: string, innerLines: string[]): void => {
    const hasPriorVisionDetect = blocks
      .slice(0, idx)
      .some((b) => b.kind === 'detect' && (b.vision ?? 'fixed') !== 'fixed');
    const hasDownstreamDetectFail = blocks
      .slice(idx + 1)
      .some((b) => b.kind === 'branch_ng' && (b.condition ?? 'ng') === 'detect_fail');
    if (hasPriorVisionDetect && hasDownstreamDetectFail) {
      stepLines.push(
        `    if not detect_failed:`,
        ...innerLines.map((l) => (l ? `    ${l}` : '')),
        `    else:`,
        `        print(${pyStr(`Skipping ${commentSafe(blockKind)}: detection failed`)})`
      );
    } else {
      stepLines.push(...innerLines);
    }
  };

  blocks.forEach((block, idx) => {
    const stepNum = idx + 1;
    const tagPrefix = `Step ${stepNum}/${blocks.length}: ${commentSafe(block.kind)}`;
    stepLines.push('');
    stepLines.push(`    # Block ${stepNum}: ${commentSafe(block.kind)} (${commentSafe(block.id)})`);

    switch (block.kind) {
      case 'detect': {
        const vision = block.vision ?? 'fixed';
        const hasDetectFailBranch = blocks
          .slice(idx + 1)
          .some((b) => b.kind === 'branch_ng' && (b.condition ?? 'ng') === 'detect_fail');
        if (vision === 'fixed') {
          stepLines.push(
            `    # Fixed nominal pick pose (no camera detection)`,
            `    detected = None`,
            `    detect_failed = False`,
            `    is_ng = False`
          );
        } else {
          const blkLabel = block.targetLabel?.trim() || '';
          const detectCall = blkLabel
            ? `arm.detect(label=${pyStr(blkLabel)}, min_score=0.4)`
            : `arm.detect(min_score=0.4)`;
          stepLines.push(
            `    # Vision localization (${commentSafe(vision)}) via reCamera`,
            ...(hasDetectFailBranch
              ? [
                  `    try:`,
                  `        detections = run_step(arm, ${pyStr(`Detect workpiece (${vision})`)}, lambda: ${detectCall})`,
                  `    except ActionFailed as exc:`,
                  `        print(f"Detection failed ({exc.code}): {exc}; routing to detect_fail recovery")`,
                  `        detections = []`,
                ]
              : [
                  `    detections = run_step(arm, ${pyStr(`Detect workpiece (${vision})`)}, lambda: ${detectCall})`,
                ]),
            `    detected = detections[0] if detections else None`,
            `    detect_failed = detected is None`,
            ...(hasDetectFailBranch
              ? []
              : [
                  `    if detect_failed:`,
                  `        raise ActionFailed("TARGET_LOST", "No target detected; refusing blind motion")`,
                ]),
            `    if detected is not None:`,
            `        print(f"Detected {detected.label} (score={detected.score:.2f})")`,
            `        is_ng = "ng" in str(getattr(detected, "label", "")).lower()`,
            `    if os.environ.get("REBOT_SIM_IO_URL"):`,
            `        sim_io = get_sim_io()`,
            `        is_ng = is_ng or bool(sim_io.get("board_ng"))`
          );
        }
        break;
      }

      case 'pick': {
        const hasNotHoldingBranch = blocks
          .slice(idx + 1)
          .some((b) => b.kind === 'branch_ng' && b.condition === 'not_holding');
        const hasDetectFailBranch = blocks
          .slice(idx + 1)
          .some((b) => b.kind === 'branch_ng' && b.condition === 'detect_fail');
        const detectFailLines = hasDetectFailBranch
          ? [
              `    if detect_failed:`,
              `        print("Skipping pick: detection failed")`,
              `        is_holding = False`,
            ]
          : [
              `    if detect_failed:`,
              `        raise ActionFailed("TARGET_LOST", "No target detected; refusing blind grasp")`,
            ];
        if (usesSpindleIo) {
          stepLines.push(
            ...detectFailLines,
            `    else:`,
            `        run_step(arm, "Approach screw 1", lambda: arm.move_to((${pickXyz[0].toFixed(3)}, ${pickXyz[1].toFixed(3)}, 0.090), speed=linear_speed${autoYaw}))`,
            `        run_step(arm, "Descend to screw 1", lambda: arm.move_to(${fmtTuple(pickXyz)}, speed=linear_speed${autoYaw}))`,
            `        set_tool_io("spindle_rpm", 300)`,
            `        time.sleep(0.40)`,
            `        set_tool_io("spindle_rpm", 0)`,
            `        is_holding = True`,
            `        run_step(arm, "Retract from screw 1", lambda: arm.move_to((${pickXyz[0].toFixed(3)}, ${pickXyz[1].toFixed(3)}, 0.090), speed=linear_speed${autoYaw}))`
          );
        } else if (usesSuctionIo) {
          stepLines.push(
            ...detectFailLines,
            `    elif detected is not None:`,
            `        grasp_res = run_step(arm, "Grasp detected workpiece", lambda: arm.grasp(detected))`,
            `        is_holding = bool(getattr(grasp_res, "holding", False))`,
            ...(hasNotHoldingBranch
              ? []
              : [
                  `        if not is_holding:`,
                  `            raise ActionFailed("NOT_HOLDING", "Vacuum suction did not hold detected PCB")`,
                ]),
            `    else:`,
            `        run_step(arm, "Approach pick above", lambda: arm.move_to((${pickXyz[0].toFixed(3)}, ${pickXyz[1].toFixed(3)}, 0.080), speed=linear_speed${autoYaw}))`,
            `        run_step(arm, "Descend to PCB", lambda: arm.move_to(${fmtTuple(pickXyz)}, speed=linear_speed${autoYaw}))`,
            `        run_step(arm, "Engage suction", lambda: set_tool_io("vacuum", True))`,
            `        is_holding = True`,
            `        run_step(arm, "Lift PCB", lambda: arm.move_to((${pickXyz[0].toFixed(3)}, ${pickXyz[1].toFixed(3)}, 0.080), speed=linear_speed${autoYaw}))`
          );
        } else {
          stepLines.push(
            ...detectFailLines,
            `    elif detected is not None:`,
            `        grasp_res = run_step(arm, "Grasp detected workpiece", lambda: arm.grasp(detected))`,
            `        is_holding = bool(getattr(grasp_res, "holding", False))`,
            ...(hasNotHoldingBranch
              ? []
              : [
                  `        if not is_holding:`,
                  `            raise ActionFailed("NOT_HOLDING", "Gripper missed detected workpiece")`,
                ]),
            `    else:`,
            `        run_step(arm, "Open gripper", lambda: arm.gripper_open(tag=${pyStr(`${tagPrefix} (open)`)}))`,
            `        run_step(arm, "Approach pick above", lambda: arm.move_to((${pickXyz[0].toFixed(3)}, ${pickXyz[1].toFixed(3)}, 0.095), speed=linear_speed${autoYaw}, tag=${pyStr(`${tagPrefix} (approach)`)}))`,
            `        run_step(arm, "Descend to workpiece", lambda: arm.move_to(${fmtTuple(pickXyz)}, speed=linear_speed${autoYaw}, tag=${pyStr(`${tagPrefix} (descend)`)}))`,
            `        def _close_grasp():`,
            `            res = arm.gripper_close(tag=${pyStr(`${tagPrefix} (close)`)})`,
            ...(hasNotHoldingBranch
              ? [`            return bool(getattr(res, "holding", False))`]
              : [
                  `            if not res.holding:`,
                  `                raise ActionFailed("NOT_HOLDING", "Gripper closed without holding workpiece")`,
                  `            return True`,
                ]),
            `        is_holding = bool(run_step(arm, "Close gripper", _close_grasp))`,
            `        run_step(arm, "Lift workpiece", lambda: arm.move_to((${pickXyz[0].toFixed(3)}, ${pickXyz[1].toFixed(3)}, 0.095), speed=linear_speed${autoYaw}, tag=${pyStr(`${tagPrefix} (lift)`)}))`
          );
        }
        break;
      }

      case 'via': {
        const clearance = block.clearance ?? (finiteOr(block.viaZ, 0.11) >= 0.09 ? 'high' : 'low');
        const viaZ = finiteOr(block.viaZ, clearance === 'low' ? 0.06 : 0.11);
        if (clearance === 'bypass') {
          const [wp0, wp1] = layout.bypassWaypoints;
          const safeBypassZ = Math.max(viaZ, scene.dividerHeightMm > 0 ? scene.dividerHeightMm / 1000 + 0.035 : viaZ);
          pushGuarded(idx, 'via', [
            `    # Lateral bypass around divider & AOI gantry`,
            `    run_step(arm, "Bypass waypoint 1", lambda: arm.move_to((${wp0[0].toFixed(3)}, ${wp0[1].toFixed(3)}, ${safeBypassZ.toFixed(3)}), speed=linear_speed${autoYaw}, tag=${pyStr(`${tagPrefix} (bypass 1)`)}))`,
            `    run_step(arm, "Bypass waypoint 2", lambda: arm.move_to((${wp1[0].toFixed(3)}, ${wp1[1].toFixed(3)}, ${safeBypassZ.toFixed(3)}), speed=linear_speed${autoYaw}, tag=${pyStr(`${tagPrefix} (bypass 2)`)}))`,
          ]);
        } else {
          pushGuarded(idx, 'via', [
            `    # Over-wall transit (${commentSafe(clearance)}, viaZ=${viaZ.toFixed(3)} m)`,
            `    run_step(arm, ${pyStr(`Transit via clearance (${Math.round(viaZ * 1000)}mm)`)}, lambda: arm.move_to((${layout.wallXY[0].toFixed(3)}, ${layout.wallXY[1].toFixed(3)}, ${viaZ.toFixed(3)}), speed=linear_speed${autoYaw}, tag=${pyStr(`${tagPrefix} (${Math.round(viaZ * 1000)}mm)`)}))`,
          ]);
        }
        break;
      }

      case 'station': {
        const stKind = block.station ?? 'dwell';
        const stationLines: string[] = [];
        if (stKind === 'aoi') {
          const aoiPt = layout.aoiPos ?? [0.266, -0.065, 0];
          stationLines.push(
            `    # AOI camera inspection & shuttle interlock`,
            `    run_step(arm, "Move to AOI inspection vantage", lambda: arm.move_to((${(aoiPt[0] - 0.055).toFixed(3)}, ${(aoiPt[1] + 0.04).toFixed(3)}, 0.120), speed=linear_speed${autoYaw}))`,
            `    aoi_dets = run_step(arm, "AOI quality scan", lambda: arm.detect(min_score=0.4))`,
            `    if aoi_dets and "ng" in str(getattr(aoi_dets[0], "label", "")).lower():`,
            `        is_ng = True`,
            `    if os.environ.get("REBOT_SIM_IO_URL") or os.environ.get("REBOT_ALLOW_DRY_IO") == "1":`,
            `        set_tool_io("shuttle_interlock", True)`
          );
        } else {
          const blockDwell = finiteOr(block.dwellS, dwellS);
          if (usesSpindleIo) {
            stationLines.push(
              `    # Fasten screw 2 at assembly carrier`,
              `    run_step(arm, "Approach screw 2", lambda: arm.move_to((${stationXyz[0].toFixed(3)}, ${stationXyz[1].toFixed(3)}, 0.090), speed=linear_speed${autoYaw}))`,
              `    run_step(arm, "Descend to screw 2", lambda: arm.move_to(${fmtTuple(stationXyz)}, speed=linear_speed${autoYaw}))`,
              `    set_tool_io("spindle_rpm", 300)`,
              `    time.sleep(${blockDwell.toFixed(2)})`,
              `    arm.feed()`,
              `    set_tool_io("spindle_rpm", 0)`,
              `    run_step(arm, "Retract from screw 2", lambda: arm.move_to((${stationXyz[0].toFixed(3)}, ${stationXyz[1].toFixed(3)}, 0.090), speed=linear_speed${autoYaw}))`
            );
          } else if (templateId === 'template_coffee') {
            stationLines.push(
              `    # Espresso drip tray & brew switch dwell`,
              `    run_step(arm, "Approach drip tray", lambda: arm.move_to((0.320, 0.088, 0.105), speed=linear_speed${autoYaw}))`,
              `    run_step(arm, "Lower cup on tray", lambda: arm.move_to(${fmtTuple(stationXyz)}, speed=linear_speed${autoYaw}))`,
              `    run_step(arm, "Release cup on tray", lambda: arm.gripper_open())`,
              `    run_step(arm, "Move to brew switch", lambda: arm.move_to((0.250, 0.170, 0.145), speed=linear_speed${autoYaw}))`,
              `    run_step(arm, "Close jaws for switch", lambda: arm.gripper_close())`,
              `    run_step(arm, "Depress brew button", lambda: arm.move_to((0.250, 0.170, 0.093), speed=linear_speed${autoYaw}))`,
              `    time.sleep(${blockDwell.toFixed(2)})`,
              `    arm.feed()`,
              `    run_step(arm, "Regrasp cup on tray", lambda: arm.move_to(${fmtTuple(stationXyz)}, speed=linear_speed${autoYaw}))`,
              `    run_step(arm, "Close gripper on cup", lambda: arm.gripper_close())`
            );
          } else if (templateId === 'template_pcb') {
            stationLines.push(
              `    # ICT continuity fixture dwell (${blockDwell.toFixed(2)}s)`,
              `    run_step(arm, "Approach ICT fixture", lambda: arm.move_to((${stationXyz[0].toFixed(3)}, ${stationXyz[1].toFixed(3)}, 0.090), speed=linear_speed${autoYaw}))`,
              `    run_step(arm, "Lower PCB onto fixture", lambda: arm.move_to(${fmtTuple(stationXyz)}, speed=linear_speed${autoYaw}))`,
              ...(usesSuctionIo
                ? [
                    `    run_step(arm, "Release suction on fixture", lambda: set_tool_io("vacuum", False))`,
                    `    time.sleep(${blockDwell.toFixed(2)})`,
                    `    arm.feed()`,
                    `    run_step(arm, "Re-engage suction on tested PCB", lambda: set_tool_io("vacuum", True))`,
                  ]
                : [
                    `    run_step(arm, "Release workpiece on fixture", lambda: arm.gripper_open())`,
                    `    time.sleep(${blockDwell.toFixed(2)})`,
                    `    arm.feed()`,
                    `    run_step(arm, "Grasp tested PCB on fixture", lambda: arm.gripper_close())`,
                  ]),
              `    run_step(arm, "Lift tested PCB", lambda: arm.move_to((${stationXyz[0].toFixed(3)}, ${stationXyz[1].toFixed(3)}, 0.090), speed=linear_speed${autoYaw}))`,
              `    if os.environ.get("REBOT_SIM_IO_URL"):`,
              `        sim_io = get_sim_io()`,
              `        is_ng = is_ng or (sim_io.get("board_ng") is True or sim_io.get("fixture_test_pass") is False)`
            );
          } else {
            stationLines.push(
              `    # Process station dwell (${blockDwell.toFixed(2)}s)`,
              `    run_step(arm, "Move to process station", lambda: arm.move_to(${fmtTuple(stationXyz)}, speed=linear_speed${autoYaw}))`,
              `    time.sleep(${blockDwell.toFixed(2)})`,
              `    arm.feed()`
            );
          }
        }
        pushGuarded(idx, 'station', stationLines);
        break;
      }

      case 'place': {
        const target = block.target ?? 'primary';
        const placeLines: string[] = [];
        if (target === 'ng_bin') {
          const ngPose = resolveCanonicalPoseName('ng_bin');
          if (hasPrimaryPlace) {
            placeLines.push(
              `    if is_ng and not placed:`,
              `        run_step(arm, "Place NG workpiece in ${ngPose}", lambda: arm.place(pose=${pyStr(ngPose)}, speed_scale=speed_scale, tag=${pyStr(`${tagPrefix} (${ngPose})`)}))`,
              `        is_holding = False`,
              `        placed = True`
            );
          } else {
            placeLines.push(
              `    if not placed:`,
              `        run_step(arm, "Quarantine workpiece in ${ngPose}", lambda: arm.place(pose=${pyStr(ngPose)}, speed_scale=speed_scale, tag=${pyStr(`${tagPrefix} (${ngPose})`)}))`,
              `        is_holding = False`,
              `        placed = True`
            );
          }
        } else {
          const poseName = resolveCanonicalPoseName(target);
          if (hasNgPlace) {
            placeLines.push(
              `    if not is_ng and not placed:`,
              `        run_step(arm, ${pyStr(`Place good workpiece at ${poseName}`)}, lambda: arm.place(pose=${pyStr(poseName)}, speed_scale=speed_scale, tag=${pyStr(`${tagPrefix} (${poseName})`)}))`,
              `        is_holding = False`,
              `        placed = True`
            );
          } else {
            placeLines.push(
              `    if is_ng:`,
              `        raise ActionFailed("INVALID_COMMAND", "NG workpiece detected without a bin_ng route")`,
              `    if not placed:`,
              `        run_step(arm, ${pyStr(`Place workpiece at ${poseName}`)}, lambda: arm.place(pose=${pyStr(poseName)}, speed_scale=speed_scale, tag=${pyStr(`${tagPrefix} (${poseName})`)}))`,
              `        is_holding = False`,
              `        placed = True`
            );
          }
        }
        pushGuarded(idx, 'place', placeLines);
        break;
      }

      case 'move_pose': {
        const poseName = resolveSandboxPoseName(block.pose, 'scan');
        const blkSpeed = Math.min(speedScale, clampFirstRunMoveSpeed(block.speed_scale, speedScale));
        pushGuarded(idx, 'move_pose', [
          `    # Move to named pose ${commentSafe(poseName)} (speed_scale=${blkSpeed.toFixed(2)})`,
          `    run_step(arm, ${pyStr(`Move to pose ${poseName}`)}, lambda: arm.move_to_pose(${pyStr(poseName)}, speed_scale=${blkSpeed.toFixed(2)}, tag=${pyStr(`${tagPrefix} (${poseName})`)}))`,
        ]);
        break;
      }

      case 'branch_ng': {
        const condition = block.condition ?? 'ng';
        const ngPose = resolveSandboxPoseName(block.ng_pose ?? 'bin_ng', 'bin_ng');
        const okPose = resolveSandboxPoseName(block.ok_pose ?? 'primary', 'primary');
        const blkSpeed = Math.min(speedScale, clampFirstRunMoveSpeed(block.speed_scale, speedScale));
        const condExpr =
          condition === 'not_holding'
            ? 'not is_holding'
            : condition === 'detect_fail'
              ? 'detect_failed'
              : 'is_ng';
        const branchLines = [
          `    # Conditional NG branch (${commentSafe(condition)}): NG -> ${commentSafe(ngPose)}, OK -> ${commentSafe(okPose)}`,
          `    if ${condExpr}:`,
          `        print(${pyStr(`-> Branch (${condition}) -> NG pose '${ngPose}'`)})`,
          `        if is_holding and not placed:`,
          `            run_step(arm, ${pyStr(`Place NG workpiece at ${ngPose}`)}, lambda: arm.place(pose=${pyStr(ngPose)}, speed_scale=${blkSpeed.toFixed(2)}, tag=${pyStr(`${tagPrefix} (NG -> ${ngPose})`)}))`,
          `            is_holding = False`,
          `            placed = True`,
          `        else:`,
          `            run_step(arm, ${pyStr(`Move to NG pose ${ngPose}`)}, lambda: arm.move_to_pose(${pyStr(ngPose)}, speed_scale=${blkSpeed.toFixed(2)}, tag=${pyStr(`${tagPrefix} (NG -> ${ngPose})`)}))`,
          `    else:`,
          `        print(${pyStr(`-> Branch (${condition}) -> OK pose '${okPose}'`)})`,
          `        if is_holding and not placed:`,
          `            run_step(arm, ${pyStr(`Place OK workpiece at ${okPose}`)}, lambda: arm.place(pose=${pyStr(okPose)}, speed_scale=${blkSpeed.toFixed(2)}, tag=${pyStr(`${tagPrefix} (OK -> ${okPose})`)}))`,
          `            is_holding = False`,
          `            placed = True`,
          `        else:`,
          `            run_step(arm, ${pyStr(`Move to OK pose ${okPose}`)}, lambda: arm.move_to_pose(${pyStr(okPose)}, speed_scale=${blkSpeed.toFixed(2)}, tag=${pyStr(`${tagPrefix} (OK -> ${okPose})`)}))`,
        ];
        if (condition === 'detect_fail') {
          stepLines.push(...branchLines, `    detect_failed = False`);
        } else {
          pushGuarded(idx, 'branch_ng', branchLines);
        }
        break;
      }
    }
  });

  stepLines.push('');
  stepLines.push(`    run_step(arm, "Return to home pose", lambda: arm.move_to_pose(${pyStr(resolveCanonicalPoseName('home'))}, speed_scale=speed_scale, tag="return home"))`);

  const blocksConfigLiteral = blocks
    .map((b) => {
      const parts = [`"id": ${pyStr(b.id)}`, `"kind": ${pyStr(b.kind)}`];
      if (b.kind === 'detect' || b.kind === 'pick' || b.kind === 'via' || b.kind === 'station' || b.kind === 'place') {
        if (b.vision) parts.push(`"vision": ${pyStr(b.vision)}`);
        if (b.targetLabel) parts.push(`"target_label": ${pyStr(b.targetLabel)}`);
        if (b.station) parts.push(`"station": ${pyStr(b.station)}`);
        if (b.dwellS !== undefined) parts.push(`"dwell_s": ${finiteOr(b.dwellS, dwellS).toFixed(2)}`);
        if (b.clearance) parts.push(`"clearance": ${pyStr(b.clearance)}`);
        if (b.viaZ !== undefined) parts.push(`"via_z": ${finiteOr(b.viaZ, viaPointZ).toFixed(3)}`);
        if (b.target) parts.push(`"target": ${pyStr(b.target)}`);
      } else if (b.kind === 'move_pose') {
        parts.push(`"pose": ${pyStr(resolveSandboxPoseName(b.pose, 'scan'))}`);
        if (b.speed_scale !== undefined) {
          parts.push(`"speed_scale": ${Math.min(speedScale, clampFirstRunMoveSpeed(b.speed_scale, speedScale)).toFixed(2)}`);
        }
      } else if (b.kind === 'branch_ng') {
        if (b.condition) parts.push(`"condition": ${pyStr(b.condition)}`);
        if (b.ng_pose) parts.push(`"ng_pose": ${pyStr(resolveSandboxPoseName(b.ng_pose, 'bin_ng'))}`);
        if (b.ok_pose) parts.push(`"ok_pose": ${pyStr(resolveSandboxPoseName(b.ok_pose, 'primary'))}`);
        if (b.speed_scale !== undefined) {
          parts.push(`"speed_scale": ${Math.min(speedScale, clampFirstRunMoveSpeed(b.speed_scale, speedScale)).toFixed(2)}`);
        }
      }
      return `        {${parts.join(', ')}},`;
    })
    .join('\n');

  const safeTemplateComment = commentSafe(templateId).replace(/"""/g, '\\"\\"\\"');
  const scriptPoseNames: string[] = usesVision ? [resolveCanonicalPoseName('scan')] : [];
  for (const blk of blocks) {
    if (blk.kind === 'place') {
      scriptPoseNames.push(resolveCanonicalPoseName(blk.target ?? 'primary'));
    } else if (blk.kind === 'move_pose') {
      scriptPoseNames.push(resolveSandboxPoseName(blk.pose, 'scan'));
    } else if (blk.kind === 'branch_ng') {
      scriptPoseNames.push(resolveSandboxPoseName(blk.ng_pose ?? 'bin_ng', 'bin_ng'));
      scriptPoseNames.push(resolveSandboxPoseName(blk.ok_pose ?? 'primary', 'primary'));
    }
  }
  scriptPoseNames.push(resolveCanonicalPoseName('home'));
  const normalizedBindings = normalizePoseBindingsMap(params.poseBindings);
  const requiredPoseEntries = buildRequiredPosesList(scriptPoseNames, normalizedBindings);
  const ve = params.videoEmbedding ?? null;
  const veFpsLine =
    ve && typeof ve.fps_staleness_budget_ms === 'number'
      ? `\n        "fps_staleness_budget_ms": ${ve.fps_staleness_budget_ms},`
      : '';
  const veConfigBlock = ve
    ? `\n    "video_embedding": {\n        "source": ${pyStr(ve.source)},\n        "layout": ${pyStr(ve.layout)},\n        "action_space": ${pyStr(ve.action_space)},\n        "state_dim": ${ve.state_dim},\n        "embedding_dim": ${ve.embedding_dim},\n        "history_len": ${ve.history_len},\n        "max_staleness_ms": ${ve.max_staleness_ms},${veFpsLine}\n        "max_window_span_ms": ${ve.max_window_span_ms},\n        "encoder_artifact_sha256": ${pyStr(ve.encoder_artifact_sha256)},\n        "preprocess_config_sha256": ${pyStr(ve.preprocess_config_sha256)},\n        "live_execution_mode": "live_gated",\n    },`
    : '';
  const veBannerNote = ve
    ? `\n# NOTE: Real-arm live inference for video_embedding runs on armd onboard live_gated, never from browser WASM.\n# PC rebot-policy is strictly mock/sim/shadow only.`
    : '';
  const sandboxMainFn = ve
    ? `def main() -> int:
    print(f"=== reBot Video-Embedding Live-Gated Handoff [{SCENE_ID}] ===")
    armd_base_url = _resolve_armd_base_url()
    try:
        verify_poses_preflight(REQUIRED_POSES, base_url=armd_base_url)
    except Exception as exc:
        print(f"[PREFLIGHT_PHASE1_FAILED] {exc}", file=sys.stderr)
        return 3

    ve_cfg = CONFIG["video_embedding"]
    print("[LIVE_GATED] Read-only preflight passed. No torque enabled and no motion executed from PC.")
    print(f"[LIVE_GATED] encoder_artifact_sha256={ve_cfg['encoder_artifact_sha256']}")
    print(f"[LIVE_GATED] preprocess_config_sha256={ve_cfg['preprocess_config_sha256']}")
    print(
        "[LIVE_GATED] Activate and run this video_embedding policy onboard armd (live_gated). "
        "Browser WASM never drives real-arm servos, and PC rebot-policy is mock/sim/shadow only."
    )
    return 0`
    : `def run_single_cycle(arm: Arm) -> bool:
    """Execute one complete sandbox block cycle for ${safeTemplateComment}."""
    speed_scale = CONFIG["speed_scale"]
    linear_speed = CONFIG["linear_speed_mps"]

${stepLines.join('\n')}
    print("Sandbox cycle completed successfully.")
    return True


def main() -> int:
    print(f"=== Starting reBot Sandbox Runner [{SCENE_ID}, speed_scale={CONFIG['speed_scale']}] ===")
    armd_base_url = _resolve_armd_base_url()
    try:
        phase1_poses = verify_poses_preflight(REQUIRED_POSES, base_url=armd_base_url)
    except Exception as exc:
        print(f"[PREFLIGHT_PHASE1_FAILED] {exc}", file=sys.stderr)
        return 3

    print(f"Connecting to arm ({armd_base_url})...")
    with Arm(host=armd_base_url, enable=False, park_on_exit=False, force=False) as arm:
        try:
            verify_poses_preflight(REQUIRED_POSES, expected_snapshot=phase1_poses, base_url=armd_base_url)
        except Exception as exc:
            print(f"[PREFLIGHT_PHASE2_FAILED] {exc}", file=sys.stderr)
            return 4

        try:
            arm.enable()
            safety = arm.safety()
            hardware = safety.get("hardware", {})
            if not hardware.get("physical_estop", True):
                print("WARNING: Arm has no physical E-stop. Software stops only; operator must be ready to cut power.")

            arm.home()
            arm.guard(CONFIG["guard_timeout_s"])

            for cycle in range(1, CONFIG["max_cycles"] + 1):
                print(f"\\n--- Cycle {cycle}/{CONFIG['max_cycles']} ---")
                arm.feed()
                try:
                    run_single_cycle(arm)
                except ActionFailed as exc:
                    print(f"Action failed with code {exc.code}: {exc.message}")
                    return 1
                except ArmFaultError as exc:
                    print(f"Fatal arm fault {exc.code}: {exc.message}. Please check arm cockpit.")
                    return 2

                time.sleep(0.5)
        finally:
            arm.park()

    print("\\n=== All planned sandbox cycles completed safely. Arm parked. ===")
    return 0`;

  return `#!/usr/bin/env python3
"""Auto-generated sandbox deployment script for reBot companion arm.
Generated by reBot Cyclops Sandbox (${safeTemplateComment}). Compatible with Python 3.8+ stdlib and rebot SDK only.
"""
from __future__ import annotations

import json
import os
import sys
import time
from typing import Any, Dict, List, Optional
import urllib.error
import urllib.parse
import urllib.request
from rebot import ActionFailed, Arm, ArmFaultError, RebotError

SCENE_ID = ${pyStr(templateId)}
TOOL_ID = ${pyStr(toolId)}
ROBOT = ${pyStr(robot)}
REQUIRED_HARDWARE_IO = ${ioListLiteral}
${renderRequiredPosesPy(requiredPoseEntries)}${veBannerNote}

# Beginner-friendly configuration: edit values here before running on the real arm.
CONFIG = {
    "speed_scale": ${speedScale.toFixed(2)},          # Joint speed scale (keep <= 0.5 for first real runs)
    "linear_speed_mps": ${linearSpeedMps.toFixed(3)},   # Cartesian speed in metres/second
    "via_point_z": ${viaPointZ.toFixed(3)},        # Default transit clearance Z (m)
    "dwell_s": ${dwellS.toFixed(2)},             # Station dwell duration (s)
    "ng_sorting": ${ngSorting ? 'True' : 'False'},         # Route defective parts to bin_ng
    "max_cycles": ${cycles},               # Bounded loop cycle limit
    "guard_timeout_s": ${guardTimeoutS.toFixed(1)},         # Watchdog timeout; arm.feed() refreshes each cycle
    "scene": {
        "divider_height_mm": ${scene.dividerHeightMm},
        "aoi_column_enabled": ${scene.aoiColumnEnabled ? 'True' : 'False'},
        "shuttle_mode": ${pyStr(scene.shuttleMode)},
        "jitter_mm": ${scene.jitterMm},
        "ng_rate_pct": ${scene.ngRatePct},
    },
    "poses": {
        "pick_xyz": ${fmtTuple(pickXyz)},
        "station_xyz": ${fmtTuple(stationXyz)},
        "primary_xyz": ${fmtTuple(primaryXyz)},
        "bin_ng_xyz": ${fmtTuple(ngBinXyz)},
    },${veConfigBlock}
    "blocks": [
${blocksConfigLiteral}
    ],
}


${SANDBOX_RUNTIME_HELPERS_PY}


${sandboxMainFn}


if __name__ == "__main__":
    sys.exit(main())
`;
}

export function generateSandboxPythonScript(
  templateId: string,
  config: JobRunConfig,
  poseBindings?: ReadonlyArray<ArmdPoseBinding> | Record<string, ArmdPoseBinding> | null
): string {
  const tid = isSandboxTemplateId(templateId) ? templateId : 'template_pcb';
  const scene = normalizeSandboxSceneForTemplate(
    tid,
    config.sandboxScene ?? defaultSandboxSceneForTemplate(tid)
  );
  const blocks =
    config.sandboxBlocks && config.sandboxBlocks.length > 0
      ? config.sandboxBlocks.map((b) => ({ ...b }))
      : defaultBlocksForTemplate(tid);
  const robot: RobotId = config.robot ?? (tid === 'template_so101_pick' ? 'so-arm101' : 'b601dm');
  const safeSpeedScale = clampFirstRunSpeedScale(config.speedScale);
  const safeLinearMps = clampFirstRunLinearMps(config.linearSpeedMps);

  return renderSandboxPython38Script({
    templateId: tid,
    robot,
    toolId: config.toolId || 'default',
    speedScale: safeSpeedScale,
    linearSpeedMps: safeLinearMps,
    viaPointZ: finiteOr(config.viaPointZ, 0.11),
    dwellS: finiteOr(config.dwellS, 1.5),
    ngSorting: config.ngSorting ?? false,
    cycles: 10,
    scene,
    blocks,
    requiredHardwareIo: config.requiredHardwareIo,
    poseBindings,
  });
}

export function buildPython38MainPy(profile: DeployProfileV1): string {
  const sceneId = profile.scene_id || '';
  const profileVideoEmbedding: VideoEmbeddingDeployMeta | null =
    profile.vision?.source === 'video_embedding' &&
    profile.vision.layout === 'embedding_v1' &&
    typeof profile.vision.embedding_dim === 'number' &&
    typeof profile.vision.history_len === 'number' &&
    typeof profile.vision.encoder_artifact_sha256 === 'string' &&
    typeof profile.vision.preprocess_config_sha256 === 'string'
      ? {
          source: 'video_embedding',
          layout: 'embedding_v1',
          action_space: profile.vision.action_space ?? 'joint_positions',
          state_dim: profile.vision.state_dim ?? DEFAULT_POLICY_STATE_DIM,
          embedding_dim: profile.vision.embedding_dim,
          history_len: profile.vision.history_len,
          max_staleness_ms: profile.vision.max_staleness_ms ?? 300,
          ...(typeof profile.vision.fps_staleness_budget_ms === 'number'
            ? { fps_staleness_budget_ms: profile.vision.fps_staleness_budget_ms }
            : {}),
          max_window_span_ms: profile.vision.max_window_span_ms ?? 700,
          encoder_artifact_sha256: profile.vision.encoder_artifact_sha256,
          preprocess_config_sha256: profile.vision.preprocess_config_sha256,
          live_execution_mode: 'live_gated',
          wasm_note:
            profile.vision.wasm_note ??
            'Real-arm live runs on armd onboard live_gated, never from browser WASM; PC rebot-policy is mock/sim/shadow only.',
        }
      : null;

  if (
    isSandboxTemplateId(sceneId) &&
    profile.program.sandbox_blocks &&
    profile.program.sandbox_blocks.length > 0
  ) {
    return renderSandboxPython38Script({
      templateId: sceneId,
      robot: profile.robot,
      toolId: profile.tool_id || 'default',
      speedScale: clampFirstRunSpeedScale(profile.motion.speed_scale),
      linearSpeedMps: clampFirstRunLinearMps(profile.motion.linear_speed_mps),
      viaPointZ: finiteOr(profile.program.via_point_z, 0.11),
      dwellS: finiteOr(profile.program.dwell_s, 1.5),
      ngSorting: profile.program.ng_sorting ?? false,
      cycles: Math.max(1, Math.round(finiteOr(profile.program.cycles, 10))),
      scene: normalizeSandboxSceneForTemplate(sceneId, profile.program.sandbox_scene),
      blocks: profile.program.sandbox_blocks.map((b) => ({ ...b })),
      poseBindings: profile.pose_bindings,
      videoEmbedding: profileVideoEmbedding,
    });
  }

  const toolId = profile.tool_id || 'default';
  const isSo101 = profile.robot === 'so-arm101';
  const autoYaw = isSo101 ? ', auto_yaw=True' : '';
  const viaPointZ = finiteOr(profile.program.via_point_z, 0.11);
  const dwellS = finiteOr(profile.program.dwell_s, 1.5);
  const ngSorting = profile.program.ng_sorting ?? false;
  const speedScale = clampFirstRunSpeedScale(profile.motion.speed_scale);
  const linearSpeed = clampFirstRunLinearMps(profile.motion.linear_speed_mps);
  const maxCycles = Math.max(1, Math.round(finiteOr(profile.program.cycles, 10)));
  const ionBudgetMb = finiteOr(profile.vision?.ion_budget_mb, 29.5);

  const isCoffee =
    sceneId.includes('coffee') ||
    sceneId.includes('speed') ||
    sceneId === 'level1_coffee' ||
    sceneId === 'level2_speed';
  const isBrew =
    sceneId === 'level1_coffee' ||
    sceneId === 'template_coffee' ||
    (isCoffee && !sceneId.includes('speed'));
  const isPCB =
    sceneId.includes('pcb') ||
    sceneId.includes('inspection') ||
    sceneId.includes('level3') ||
    sceneId.includes('level4') ||
    sceneId.includes('level5');
  const isInspection =
    sceneId === 'level4_inspection' || sceneId === 'template_pcb' || sceneId.includes('inspection');
  const isPolicy = sceneId === 'level5_policy' || Boolean(profile.program.policy_enabled);
  const isScrewdriver = sceneId.includes('screwdriver') || toolId === 'screwdriver';
  const isSo101Pick = sceneId.includes('so101') || isSo101;
  const workflow = profile.program.workflow;
  const derivedVisionMode =
    workflow?.pickVision ??
    (profile.vision?.onnx_servo
      ? 'closed_loop'
      : profile.vision?.detector && profile.vision.detector !== 'none'
        ? profile.vision.detector
        : profile.vision?.depth
          ? 'depth_only'
          : profile.vision?.preset || 'blind');
  const wfPickVision = derivedVisionMode;
  const activeVisionPreset =
    profile.vision?.preset && profile.vision.preset !== 'blind'
      ? profile.vision.preset
      : wfPickVision;
  const wfStationMode = workflow?.stationMode ?? 'default_process';
  const wfRouteMode = workflow?.routeMode ?? 'standard_place';
  const skipStation = wfStationMode === 'skip_station';
  const isolateAll = wfRouteMode === 'isolate_all';
  const archSafe = wfRouteMode === 'arch_safe';
  const coffeeHoverZ = archSafe ? Math.max(viaPointZ, 0.165) : 0.13;
  const brewSettleS =
    wfStationMode === 'quick_touch' ? Math.max(0.08, dwellS - 0.25) : 0.60;
  const pcbViaZ = archSafe ? Math.max(viaPointZ, 0.16) : viaPointZ;
  const screwViaZ = archSafe ? Math.max(viaPointZ, 0.16) : 0.09;
  const so101ViaZ = archSafe ? Math.max(viaPointZ, 0.16) : 0.09;

  let cycleBody = '';

  if (isCoffee) {
    const coffeeDropDest = isolateAll ? '(0.16, 0.14, 0.048)' : '(0.25, -0.16, 0.048)';
    const coffeeApproachDest = isolateAll ? '(0.16, 0.14, 0.115)' : '(0.25, -0.16, 0.115)';
    cycleBody = `    # Phase 1: vision
    # Grasp cup from pickup table (pick_vision=${commentSafe(wfPickVision)})
    run_step(arm, "Move to scan pose", lambda: arm.move_to_pose("scan", speed_scale=speed_scale))
    run_step(arm, "Open gripper", lambda: arm.gripper_open())
    run_step(arm, "Approach cup above", lambda: arm.move_to((0.27, -0.10, ${coffeeHoverZ.toFixed(3)}), speed=linear_speed${autoYaw}))
    run_step(arm, "Descend to cup", lambda: arm.move_to((0.27, -0.10, 0.042), speed=linear_speed${autoYaw}))
    def _grasp_cup():
        res = arm.gripper_close()
        if not res.holding:
            raise ActionFailed("NOT_HOLDING", "Gripper closed but cup workpiece not holding")
    run_step(arm, "Close gripper on cup", _grasp_cup)
    run_step(arm, "Lift cup", lambda: arm.move_to((0.27, -0.10, ${coffeeHoverZ.toFixed(3)}), speed=linear_speed${autoYaw}))

    # Phase 2: station
${
  skipStation
    ? `    # Middle espresso station skipped (stationMode='skip_station')`
    : `    # Transit to drip tray [0.315, 0.085]
    run_step(arm, "Transit intermediate", lambda: arm.move_to((0.25, 0.0, ${coffeeHoverZ.toFixed(3)}), speed=linear_speed${autoYaw}))
    run_step(arm, "Approach drip tray", lambda: arm.move_to((0.315, 0.085, 0.115), speed=linear_speed${autoYaw}))
    run_step(arm, "Lower cup onto drip tray", lambda: arm.move_to((0.315, 0.085, 0.050), speed=linear_speed${autoYaw}))
    run_step(arm, "Release cup on tray", lambda: arm.gripper_open())
    run_step(arm, "Retract above tray", lambda: arm.move_to((0.315, 0.085, 0.115), speed=linear_speed${autoYaw}))
${
  isBrew
    ? `
    # Brew button press
    run_step(arm, "Move above brew button", lambda: arm.move_to((0.25, 0.17, 0.145), speed=linear_speed${autoYaw}))
    run_step(arm, "Close gripper for plunger", lambda: arm.gripper_close())
    run_step(arm, "Depress brew button", lambda: arm.move_to((0.25, 0.17, 0.093), speed=linear_speed${autoYaw}))
    time.sleep(0.25)
    if os.environ.get("REBOT_SIM_IO_URL") or os.environ.get("REBOT_ALLOW_DRY_IO") == "1":
        set_tool_io("brew_button_pressed", True)
        set_tool_io("brew_led", True)
    run_step(arm, "Retract above brew button", lambda: arm.move_to((0.25, 0.17, 0.145), speed=linear_speed${autoYaw}))
    time.sleep(${brewSettleS.toFixed(2)})
    run_step(arm, "Open gripper", lambda: arm.gripper_open())
`
    : ''
}
    # Regrasp cup from drip tray
    run_step(arm, "Approach drip tray for regrasp", lambda: arm.move_to((0.315, 0.085, 0.115), speed=linear_speed${autoYaw}))
    run_step(arm, "Descend onto cup at tray", lambda: arm.move_to((0.315, 0.085, 0.050), speed=linear_speed${autoYaw}))
    def _regrasp_cup():
        res = arm.gripper_close()
        if not res.holding:
            raise ActionFailed("NOT_HOLDING", "Failed to regrasp cup from drip tray")
    run_step(arm, "Regrasp cup", _regrasp_cup)
    run_step(arm, "Lift cup from tray", lambda: arm.move_to((0.315, 0.085, 0.115), speed=linear_speed${autoYaw}))`
}

    # Phase 3: route
    run_step(arm, "Transit to target zone", lambda: arm.move_to((0.25, 0.0, ${coffeeHoverZ.toFixed(3)}), speed=linear_speed${autoYaw}))
    run_step(arm, "Approach ${isolateAll ? 'quarantine zone' : 'pickup counter'}", lambda: arm.move_to(${coffeeApproachDest}, speed=linear_speed${autoYaw}))
    run_step(arm, "Lower cup to ${isolateAll ? 'quarantine' : 'counter'}", lambda: arm.move_to(${coffeeDropDest}, speed=linear_speed${autoYaw}))
    run_step(arm, "Release cup", lambda: arm.gripper_open())
    run_step(arm, "Retract to home", lambda: arm.move_to_pose("home", speed_scale=speed_scale))`;
  } else if (isPCB) {
    const pcbDropDest = isolateAll ? '(0.16, 0.14, 0.030)' : '(0.27, 0.01, 0.030)';
    cycleBody = `    # Phase 1: vision
    # Approach infeed with divider clearance via_z=${pcbViaZ.toFixed(3)} (pick_vision=${commentSafe(wfPickVision)})
    run_step(arm, "Move to scan pose", lambda: arm.move_to_pose("scan", speed_scale=speed_scale))
    run_step(arm, "Approach infeed above divider", lambda: arm.move_to((0.23, -0.14, ${pcbViaZ.toFixed(3)}), speed=linear_speed${autoYaw}))
    run_step(arm, "Descend to PCB", lambda: arm.move_to((0.23, -0.14, 0.018), speed=linear_speed${autoYaw}))
    run_step(arm, "Engage suction", lambda: set_tool_io("vacuum", True))
    run_step(arm, "Lift over divider", lambda: arm.move_to((0.23, -0.14, ${pcbViaZ.toFixed(3)}), speed=linear_speed${autoYaw}))
${
  isPolicy
    ? `
    # Policy servoing: check detections or run onnx policy
    print("[POLICY] Closed-loop ONNX vision guidance: run via 'rebot-policy --policy onnx:...'")
    try:
        detections = arm.detect(min_score=0.4)
        if detections:
            print(f"Detected {len(detections)} workpiece(s): best={detections[0].label} ({detections[0].score:.2f})")
    except Exception as det_err:
        print(f"[POLICY] Vision detection check: {det_err}")
`
    : ''
}${
  isInspection
    ? `
    # Phase 2: station
${
  skipStation
    ? `    # ICT test fixture skipped (stationMode='skip_station')`
    : `    # Place on test fixture and dwell
    run_step(arm, "Approach test fixture", lambda: arm.move_to((0.27, 0.01, ${pcbViaZ.toFixed(3)}), speed=linear_speed${autoYaw}))
    run_step(arm, "Place on fixture", lambda: arm.move_to((0.27, 0.01, 0.030), speed=linear_speed${autoYaw}))
    run_step(arm, "Release suction on fixture", lambda: set_tool_io("vacuum", False))
    run_step(arm, f"Fixture test dwell ({dwell_s}s)", lambda: time.sleep(dwell_s))
    run_step(arm, "Regrasp tested PCB", lambda: set_tool_io("vacuum", True))
    run_step(arm, "Lift tested PCB", lambda: arm.move_to((0.27, 0.01, ${pcbViaZ.toFixed(3)}), speed=linear_speed${autoYaw}))`
}

    # Phase 3: route
${
  isolateAll
    ? `    # Quarantine routing (routeMode='isolate_all')
    dest = (0.16, 0.14, 0.030)
    print("-> Quarantine routing all boards to NG/quarantine bin (0.16, 0.14)...")`
    : skipStation
      ? `    dest = (0.26, 0.14, 0.030)
    print("-> Routing board directly to PASS bin (0.26, 0.14)...")`
      : `    # NG / PASS sorting
    if os.environ.get("REBOT_SIM_IO_URL"):
        sim_io = get_sim_io()
        is_ng = sim_io.get("board_ng") is True or sim_io.get("fixture_test_pass") is False
    else:
        fixture_env = os.environ.get("REBOT_FIXTURE_RESULT", "").strip().upper()
        if fixture_env not in ("PASS", "NG"):
            raise RuntimeError(
                "Missing or invalid REBOT_FIXTURE_RESULT environment variable ('PASS' or 'NG' required when REBOT_SIM_IO_URL is unset)"
            )
        is_ng = (fixture_env == "NG")

    if is_ng and not ng_sorting:
        raise ActionFailed("INVALID_COMMAND", "Defective NG board detected with NG sorting disabled")

    if is_ng:
        dest = (0.16, 0.14, 0.030)
        print("-> Routing NG board to NG bin (0.16, 0.14)...")
    else:
        dest = (0.26, 0.14, 0.030)
        print("-> Routing PASS board to PASS bin (0.26, 0.14)...")`
}

    run_step(arm, "Transit to destination bin", lambda: arm.move_to((dest[0], dest[1], ${pcbViaZ.toFixed(3)}), speed=linear_speed${autoYaw}))
    run_step(arm, "Lower into bin", lambda: arm.move_to(dest, speed=linear_speed${autoYaw}))
    run_step(arm, "Release into bin", lambda: set_tool_io("vacuum", False))
    run_step(arm, "Retract above bin", lambda: arm.move_to((dest[0], dest[1], ${pcbViaZ.toFixed(3)}), speed=linear_speed${autoYaw}))`
    : `
    # Phase 2: station
    # Standard transfer across divider wall
    # Phase 3: route
${
  sceneId === 'level3_pcb' && profile.keepout_boxes.length > 0
    ? `    run_step(arm, "Bypass AOI pillar (inboard entry)", lambda: arm.move_to((0.192, -0.10, ${pcbViaZ.toFixed(3)}), speed=linear_speed${autoYaw}))
    run_step(arm, "Bypass AOI pillar (shuttle corridor)", lambda: arm.move_to((0.192, -0.01, ${pcbViaZ.toFixed(3)}), speed=linear_speed${autoYaw}))
`
    : ''
}    run_step(arm, "Transit across divider", lambda: arm.move_to((${isolateAll ? '0.16, 0.14' : '0.27, 0.01'}, ${pcbViaZ.toFixed(3)}), speed=linear_speed${autoYaw}))
    run_step(arm, "Lower to target", lambda: arm.move_to(${pcbDropDest}, speed=linear_speed${autoYaw}))
    run_step(arm, "Release vacuum", lambda: set_tool_io("vacuum", False))
    run_step(arm, "Retract above target", lambda: arm.move_to((${isolateAll ? '0.16, 0.14' : '0.27, 0.01'}, ${pcbViaZ.toFixed(3)}), speed=linear_speed${autoYaw}))`
}
    run_step(arm, "Retract to home", lambda: arm.move_to_pose("home", speed_scale=speed_scale))`;
  } else if (isScrewdriver) {
    const screwDwell = wfStationMode === 'quick_touch' ? Math.min(0.5, dwellS) : 0.5;
    cycleBody = `    # Phase 1: vision
    run_step(arm, "Move to scan pose", lambda: arm.move_to_pose("scan", speed_scale=speed_scale))

    # Fasten screw 1 at (0.23, -0.025)
    run_step(arm, "Approach screw 1", lambda: arm.move_to((0.23, -0.025, ${screwViaZ.toFixed(3)}), speed=linear_speed${autoYaw}))
    run_step(arm, "Descend to screw 1", lambda: arm.move_to((0.23, -0.025, 0.022), speed=linear_speed${autoYaw}))
    set_tool_io("spindle_rpm", 300)
    time.sleep(${screwDwell.toFixed(2)})
    set_tool_io("spindle_rpm", 0)
    run_step(arm, "Retract from screw 1", lambda: arm.move_to((0.23, -0.025, ${screwViaZ.toFixed(3)}), speed=linear_speed${autoYaw}))

    # Phase 2: station
${
  skipStation
    ? `    # Screw 2 torque station dwell skipped (stationMode='skip_station')`
    : `    # Fasten screw 2 at (0.27, 0.025)
    run_step(arm, "Approach screw 2", lambda: arm.move_to((0.27, 0.025, ${screwViaZ.toFixed(3)}), speed=linear_speed${autoYaw}))
    run_step(arm, "Descend to screw 2", lambda: arm.move_to((0.27, 0.025, 0.022), speed=linear_speed${autoYaw}))
    set_tool_io("spindle_rpm", 300)
    time.sleep(${screwDwell.toFixed(2)})
    set_tool_io("spindle_rpm", 0)
    run_step(arm, "Retract from screw 2", lambda: arm.move_to((0.27, 0.025, ${screwViaZ.toFixed(3)}), speed=linear_speed${autoYaw}))`
}

    # Phase 3: route
${
  isolateAll
    ? `    run_step(arm, "Move to quarantine bin", lambda: arm.move_to((0.16, 0.14, ${screwViaZ.toFixed(3)}), speed=linear_speed${autoYaw}))
    run_step(arm, "Pause at quarantine zone", lambda: arm.move_to((0.16, 0.14, 0.030), speed=linear_speed${autoYaw}))`
    : `    # Direct retract to home`
}
    run_step(arm, "Retract to home", lambda: arm.move_to_pose("home", speed_scale=speed_scale))`;
  } else if (isSo101Pick) {
    const soDropHover = isolateAll ? `(0.16, 0.14, ${so101ViaZ.toFixed(3)})` : `(0.22, 0.08, ${so101ViaZ.toFixed(3)})`;
    const soDropPose = isolateAll ? '(0.16, 0.14, 0.035)' : '(0.22, 0.08, 0.035)';
    cycleBody = `    # Phase 1: vision
    run_step(arm, "Move to scan pose", lambda: arm.move_to_pose("scan", speed_scale=speed_scale))
    run_step(arm, "Open gripper", lambda: arm.gripper_open())
    run_step(arm, "Approach cube above", lambda: arm.move_to((0.22, -0.05, ${so101ViaZ.toFixed(3)}), speed=linear_speed, auto_yaw=True))
    run_step(arm, "Descend to cube", lambda: arm.move_to((0.22, -0.05, 0.026), speed=linear_speed, auto_yaw=True))
    def _grasp_cube():
        res = arm.gripper_close()
        if not res.holding:
            raise ActionFailed("NOT_HOLDING", "SO-ARM101 parallel jaws missed cube")
    run_step(arm, "Close gripper on cube", _grasp_cube)
    run_step(arm, "Lift cube", lambda: arm.move_to((0.22, -0.05, ${so101ViaZ.toFixed(3)}), speed=linear_speed, auto_yaw=True))

    # Phase 2: station
${
  skipStation
    ? `    # Staging dwell skipped (stationMode='skip_station')`
    : wfStationMode === 'quick_touch'
      ? `    time.sleep(${Math.min(0.4, dwellS).toFixed(2)})`
      : `    # Direct staging transit`
}

    # Phase 3: route
    run_step(arm, "Transit to ${isolateAll ? 'quarantine zone' : 'place pose'}", lambda: arm.move_to(${soDropHover}, speed=linear_speed, auto_yaw=True))
    run_step(arm, "Lower cube into ${isolateAll ? 'quarantine' : 'place'}", lambda: arm.move_to(${soDropPose}, speed=linear_speed, auto_yaw=True))
    run_step(arm, "Open gripper to release cube", lambda: arm.gripper_open())
    run_step(arm, "Retract to home", lambda: arm.move_to_pose("home", speed_scale=speed_scale))`;
  } else {
    cycleBody = `    # Phase 1: vision
    run_step(arm, "Move to scan pose", lambda: arm.move_to_pose("scan", speed_scale=speed_scale))
    # Phase 2: station
${skipStation ? `    # Station bypassed (stationMode='skip_station')` : `    run_step(arm, "Nominal motion", lambda: arm.move_to((0.25, 0.0, 0.12), speed=linear_speed${autoYaw}))`}
    # Phase 3: route
    run_step(arm, "Retract to home", lambda: arm.move_to_pose("home", speed_scale=speed_scale))`;
  }

  const normalizedBindings = normalizePoseBindingsMap(profile.pose_bindings);
  const defaultNonSandboxPoses = [
    resolveCanonicalPoseName('scan'),
    resolveCanonicalPoseName('home'),
  ];
  const requiredPoseEntries = buildRequiredPosesList(defaultNonSandboxPoses, normalizedBindings);
  const veFpsLine =
    profileVideoEmbedding && typeof profileVideoEmbedding.fps_staleness_budget_ms === 'number'
      ? `\n        "fps_staleness_budget_ms": ${profileVideoEmbedding.fps_staleness_budget_ms},`
      : '';
  const veConfigBlock = profileVideoEmbedding
    ? `\n    "video_embedding": {\n        "source": ${pyStr(profileVideoEmbedding.source)},\n        "layout": ${pyStr(profileVideoEmbedding.layout)},\n        "action_space": ${pyStr(profileVideoEmbedding.action_space)},\n        "state_dim": ${profileVideoEmbedding.state_dim},\n        "embedding_dim": ${profileVideoEmbedding.embedding_dim},\n        "history_len": ${profileVideoEmbedding.history_len},\n        "max_staleness_ms": ${profileVideoEmbedding.max_staleness_ms},${veFpsLine}\n        "max_window_span_ms": ${profileVideoEmbedding.max_window_span_ms},\n        "encoder_artifact_sha256": ${pyStr(profileVideoEmbedding.encoder_artifact_sha256)},\n        "preprocess_config_sha256": ${pyStr(profileVideoEmbedding.preprocess_config_sha256)},\n        "live_execution_mode": "live_gated",\n    },`
    : '';
  const veBannerNote = profileVideoEmbedding
    ? `\n# NOTE: Real-arm live inference for video_embedding runs on armd onboard live_gated, never from browser WASM.\n# PC rebot-policy is strictly mock/sim/shadow only.`
    : '';
  const companionBodyFn = profileVideoEmbedding
    ? `def main() -> int:
    print(f"=== reBot Video-Embedding Live-Gated Handoff [{SCENE_ID}] ===")
    armd_base_url = _resolve_armd_base_url()
    try:
        verify_poses_preflight(REQUIRED_POSES, base_url=armd_base_url)
    except Exception as exc:
        print(f"[PREFLIGHT_PHASE1_FAILED] {exc}", file=sys.stderr)
        return 3

    ve_cfg = CONFIG["video_embedding"]
    print("[LIVE_GATED] Read-only preflight passed. No torque enabled and no motion executed from PC.")
    print(f"[LIVE_GATED] encoder_artifact_sha256={ve_cfg['encoder_artifact_sha256']}")
    print(f"[LIVE_GATED] preprocess_config_sha256={ve_cfg['preprocess_config_sha256']}")
    print(
        "[LIVE_GATED] Activate and run this video_embedding policy onboard armd (live_gated). "
        "Browser WASM never drives real-arm servos, and PC rebot-policy is mock/sim/shadow only."
    )
    return 0`
    : `def run_single_cycle(arm: Arm) -> bool:
    """Execute one complete cycle for scene ${commentSafe(sceneId).replace(/"""/g, '\\"\\"\\"')}."""
    speed_scale = CONFIG["speed_scale"]
    linear_speed = CONFIG["linear_speed_mps"]
    via_z = CONFIG["via_point_z"]
    dwell_s = CONFIG["dwell_s"]
    ng_sorting = CONFIG["ng_sorting"]

${cycleBody}
    print("Cycle completed successfully.")
    return True


def main() -> int:
    print(f"=== Starting reBot Companion Runner [speed_scale={CONFIG['speed_scale']}] ===")
    armd_base_url = _resolve_armd_base_url()
    try:
        phase1_poses = verify_poses_preflight(REQUIRED_POSES, base_url=armd_base_url)
    except Exception as exc:
        print(f"[PREFLIGHT_PHASE1_FAILED] {exc}", file=sys.stderr)
        return 3

    print(f"Connecting to arm ({armd_base_url})...")
    with Arm(host=armd_base_url, enable=False, park_on_exit=False, force=False) as arm:
        try:
            verify_poses_preflight(REQUIRED_POSES, expected_snapshot=phase1_poses, base_url=armd_base_url)
        except Exception as exc:
            print(f"[PREFLIGHT_PHASE2_FAILED] {exc}", file=sys.stderr)
            return 4

        try:
            arm.enable()
            safety = arm.safety()
            hardware = safety.get("hardware", {})
            if not hardware.get("physical_estop", True):
                print("WARNING: Arm has no physical E-stop. Software stops only; operator must be ready to cut power.")

            arm.home()
            arm.guard(CONFIG["guard_timeout_s"])

            for cycle in range(1, CONFIG["max_cycles"] + 1):
                print(f"\\n--- Cycle {cycle}/{CONFIG['max_cycles']} ---")
                arm.feed()
                try:
                    run_single_cycle(arm)
                except ActionFailed as exc:
                    print(f"Action failed with code {exc.code}: {exc.message}")
                    return 1
                except ArmFaultError as exc:
                    print(f"Fatal arm fault {exc.code}: {exc.message}. Please check arm cockpit.")
                    return 2

                time.sleep(0.5)
        finally:
            arm.park()

    print("\\n=== All planned cycles completed safely. Arm parked. ===")
    return 0`;

  return `#!/usr/bin/env python3
"""Auto-generated deployment script for reBot companion arm.
Generated by reBot Cyclops. Compatible with Python 3.8+ stdlib and rebot SDK only.
"""
from __future__ import annotations

import json
import os
import sys
import time
from typing import Any, Dict, List, Optional
import urllib.error
import urllib.parse
import urllib.request
from rebot import ActionFailed, Arm, ArmFaultError, RebotError

SCENE_ID = ${pyStr(sceneId)}
TOOL_ID = ${pyStr(toolId)}
ROBOT = ${pyStr(profile.robot)}
REQUIRED_HARDWARE_IO = []
${renderRequiredPosesPy(requiredPoseEntries)}${veBannerNote}

CONFIG = {
    "speed_scale": ${speedScale.toFixed(2)},
    "linear_speed_mps": ${linearSpeed.toFixed(3)},
    "via_point_z": ${viaPointZ.toFixed(3)},
    "dwell_s": ${dwellS.toFixed(2)},
    "ng_sorting": ${ngSorting ? 'True' : 'False'},
    "max_cycles": ${maxCycles},
    "guard_timeout_s": 15.0,
    "vision_preset": ${pyStr(activeVisionPreset)},
    "vision_mode": ${pyStr(wfPickVision)},
    "ion_budget_mb": ${ionBudgetMb},${veConfigBlock}
    "workflow": {
        "pick_vision": ${pyStr(wfPickVision)},
        "station_mode": ${pyStr(wfStationMode)},
        "route_mode": ${pyStr(wfRouteMode)},
    },
}

WORKFLOW = CONFIG["workflow"]


${SANDBOX_RUNTIME_HELPERS_PY}


${companionBodyFn}


if __name__ == "__main__":
    sys.exit(main())
`;
}

export function buildFeasibilityReportMd(
  summary: FeasibilitySummary,
  profile: DeployProfileV1
): string {
  const bomRows = summary.bom
    .map(
      (b) =>
        `| ${b.category} | \`${b.sku}\` | ${b.nameZh} / ${b.nameEn} | ${b.qty} | ¥${b.unitPriceRmb} | $${b.unitPriceUsd} |`
    )
    .join('\n');

  const recList = summary.recommendations
    .map((r, i) => `${i + 1}. **${r.zh}**\n   *${r.en}*`)
    .join('\n');

  return `# reBot Cyclops Industrial Feasibility & Deployment Report
**Profile ID:** \`${profile.profile_id}\`  
**Generated At:** ${profile.created_at}  
**Target Robot:** \`${profile.robot}\` | **Tool ID:** \`${profile.tool_id}\`

---

## 1. Executive Summary & KPIs
- **Feasibility Verdict:** **${summary.safetyMargin.toUpperCase()}** (${summary.pass ? 'PASS' : 'FAIL'})
- **Cycle Time:** **${summary.cycleTimeS.toFixed(2)} s**
- **Calculated Throughput:** **${summary.uph} UPH** (Units Per Hour)
- **Safe Speed Scale:** \`${profile.motion.speed_scale.toFixed(2)}\` (clamped for commissioning safety)
- **Collision Guard:** \`${profile.safety.collision_guard_enabled ? 'Active in simulation (medium sensitivity; enable in Cockpit for physical arm)' : 'Disabled'}\`
- **Onboard Edge Compute:** \`Seeed reCamera 2002w (SG2002 RISC-V + 1 TOPS INT8 NPU — runs armd 50Hz & rebot-vision onboard)\`
- **reCamera Vision & ION Budget:** \`${profile.vision?.detector ?? 'none'}\` (${profile.vision?.ion_budget_mb ?? 29.5} MB / ${profile.vision?.ion_limit_mb ?? 62.9} MB) [Preset: \`${profile.vision?.preset ?? 'blind'}\`]
${profile.vision?.source === 'video_embedding' ? `- **Video Embedding Policy:** \`source=${profile.vision.source}\`, \`layout=${profile.vision.layout ?? 'embedding_v1'}\`, \`embedding_dim=${profile.vision.embedding_dim}\`, \`history_len=${profile.vision.history_len}\`, \`encoder_artifact_sha256=${profile.vision.encoder_artifact_sha256}\`, \`preprocess_config_sha256=${profile.vision.preprocess_config_sha256}\` (real-arm \`live\` runs on \`armd\` onboard \`live_gated\`, never from browser WASM)\n` : ''}
---

## 2. Engineering Recommendations
${recList || 'None. Process operates safely within nominal parameters.'}

---

## 3. Recommended Bill of Materials (BOM)
| Category | SKU | Description (ZH / EN) | Qty | Unit (RMB) | Unit (USD) |
| :--- | :--- | :--- | :--- | :--- | :--- |
${bomRows}
| **Total** | | **Complete Hardware Kit** | | **¥${summary.totalCostRmb.toLocaleString()}** | **$${summary.totalCostUsd.toLocaleString()}** |

> **Disclaimer:** ${summary.disclaimer}

---
*Report generated by reBot Cyclops Simulation & Configurator Engine.*
`;
}

export function buildReadmeDeployMd(profile: DeployProfileV1): string {
  const blocks = profile.program?.sandbox_blocks ?? [];
  const req =
    blocks.length > 0
      ? deriveRealArmRequirements({
          templateId: profile.scene_id,
          config: {
            programId: profile.scene_id,
            toolId: profile.tool_id,
            speedScale: profile.motion.speed_scale,
            linearSpeedMps: profile.motion.linear_speed_mps,
            keepoutActive: profile.keepout_boxes.length > 0,
            policyEnabled: profile.program.policy_enabled,
            robot: profile.robot,
          },
          blocks: blocks as BaseSandboxBlock[],
        })
      : null;
  const poseSection = req
    ? `\n### Required Named Poses\nVerify or teach these poses in the armd cockpit before running:\n${req.requiredPoses.map((p) => `- \`${p.name}\`: ${p.labelEn} / ${p.labelZh}`).join('\n')}\n`
    : '';
  const videoEmbeddingSection =
    profile.vision?.source === 'video_embedding'
      ? `\n### Video Embedding Policy (\`${profile.vision.layout ?? 'embedding_v1'}\`)\n- **Vision Source:** \`${profile.vision.source}\`\n- **Layout:** \`${profile.vision.layout ?? 'embedding_v1'}\`\n- **Action Space:** \`${profile.vision.action_space ?? 'joint_positions'}\`\n- **Embedding Dim / History Len:** \`${profile.vision.embedding_dim}\` x \`${profile.vision.history_len}\`${typeof profile.vision.fps_staleness_budget_ms === 'number' ? `\n- **FPS Staleness Budget (ms):** \`${profile.vision.fps_staleness_budget_ms}\`` : ''}\n- **Encoder Artifact SHA-256:** \`${profile.vision.encoder_artifact_sha256}\`\n- **Preprocess Config SHA-256:** \`${profile.vision.preprocess_config_sha256}\`\n- **Execution Boundary:** Real-arm \`live\` runs on \`armd\` onboard \`live_gated\`, never from browser WASM. PC \`rebot-policy\` is strictly \`mock\`/\`sim\`/\`shadow\` only.\n`
      : '';

  return `# Deployment Guide: \`${profile.profile_id}\`

This archive contains the production deployment profile and execution script generated from the **reBot Cyclops** simulator.

## Package Contents
1. \`deploy_profile.json\`: Normalized kinematic, safety, keep-out, and pose parameters (\`rebot-deploy-profile/v1\`).
2. \`main.py\`: Python 3.8+ stdlib and \`rebot\` SDK compatible execution runner.
3. \`feasibility_report.md\`: Verified cycle time, UPH throughput, and hardware BOM list.
4. \`README_DEPLOY.md\`: This guide.
${poseSection}${videoEmbeddingSection}
## Quick Start on Real Arm

### Step 1: Apply Profile on Device
Transfer \`deploy_profile.json\` to Seeed reCamera (onboard SG2002 controller running \`armd\` at \`192.168.42.1\`) and apply parameters:
\`\`\`bash
# Apply poses and keepout boundaries directly into armd
rebot-scene apply-profile deploy_profile.json --yes
\`\`\`

### Step 2: Install Application Script
Deploy \`main.py\` into the application runner directory:
\`\`\`bash
mkdir -p /userdata/rebot-apps/${profile.scene_id}
cp main.py /userdata/rebot-apps/${profile.scene_id}/main.py
\`\`\`

### Step 3: Test and Launch
Run a dry test from your PC:
\`\`\`bash
REBOT_HOST=192.168.42.1 python3 main.py
\`\`\`
Or enable as a managed service on the device:
\`\`\`bash
/etc/init.d/K92rebot-teleop app-start ${profile.scene_id}
\`\`\`
`;
}

export function createJobBundleZip(
  profile: DeployProfileV1,
  summary: FeasibilitySummary
): Uint8Array {
  const profileJson = JSON.stringify(profile, null, 2);
  const mainPy = buildPython38MainPy(profile);
  const reportMd = buildFeasibilityReportMd(summary, profile);
  const readmeMd = buildReadmeDeployMd(profile);

  const zipped = zipSync({
    'deploy_profile.json': strToU8(profileJson),
    'main.py': strToU8(mainPy),
    'feasibility_report.md': strToU8(reportMd),
    'README_DEPLOY.md': strToU8(readmeMd),
  });

  return zipped;
}
