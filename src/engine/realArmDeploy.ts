/**
 * Real-Arm Deployment Requirements, Custom Asset Validation & Preflight Foolproofing.
 * Pure data/validation logic shared by SandboxWorkbench, RealArmWizardModal, zipExporter, and tests.
 */

import type {
  ArmdDetectionResult,
  ArmdProbeResult,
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
} from '../adapters/types.ts';
import { getTemplate } from './levels.ts';
import {
  SAFE_LABEL_RE,
  defaultTargetLabelForTemplate,
  isSandboxTemplateId,
  validateSandboxPatch,
} from './sandboxSpec.ts';

const SAFE_ID_RE = /^[A-Za-z0-9_-]{1,64}$/;
const MAX_KEEPOUT_BOXES = 16;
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
    value.every((n) => typeof n === 'number' && Number.isFinite(n))
  );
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

  const rawFormat = raw.format;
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

  const rawRobot = raw.robot ?? manifest?.robot ?? 'b601dm';
  if (rawRobot !== 'b601dm' && rawRobot !== 'so-arm101') {
    return { ok: false, error: `Unsupported robot '${String(rawRobot)}'. Expected 'b601dm' or 'so-arm101'.` };
  }
  const robot: RobotId = rawRobot;

  const rawBaseTemplate = raw.baseTemplateId ?? raw.base_template_id;
  let baseTemplateId: SandboxTemplateId;
  if (rawBaseTemplate !== undefined) {
    if (typeof rawBaseTemplate !== 'string' || !isSandboxTemplateId(rawBaseTemplate)) {
      return {
        ok: false,
        error: `Invalid baseTemplateId '${String(rawBaseTemplate)}'.`,
      };
    }
    baseTemplateId = rawBaseTemplate;
  } else {
    baseTemplateId = robot === 'so-arm101' ? 'template_so101_pick' : 'template_coffee';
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

  const rawTableZ = raw.tableZ ?? raw.table_z ?? manifest?.table_z_m;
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
    if (!Array.isArray(rawKeepouts)) {
      return { ok: false, error: 'keepoutBoxes must be an array.' };
    }
    if (rawKeepouts.length > MAX_KEEPOUT_BOXES) {
      return { ok: false, error: `keepoutBoxes cannot exceed ${MAX_KEEPOUT_BOXES} items.` };
    }
    keepoutBoxes = [];
    for (let i = 0; i < rawKeepouts.length; i++) {
      const boxRes = normalizeBoxInput(rawKeepouts[i], i);
      if (!boxRes.ok) return boxRes;
      keepoutBoxes.push(boxRes.box);
    }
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
  };

  return { ok: true, asset };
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
  const { templateId, config, blocks, customAsset, baseKeepoutBoxes = [] } = params;
  const tpl = getTemplate(templateId);
  const robot: RobotId = customAsset?.robot ?? config.robot ?? tpl?.robot ?? 'b601dm';
  const toolId = config.toolId || customAsset?.toolId || 'default';

  const requiredHardwareIo: string[] = [];
  if (toolId === 'suction') requiredHardwareIo.push('vacuum');
  if (toolId === 'screwdriver') requiredHardwareIo.push('spindle_rpm');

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
    if (blk.kind !== 'place') continue;
    const tgt = blk.target ?? 'primary';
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
    const merged = [...baseKeepoutBoxes, ...(customAsset?.keepoutBoxes ?? [])];
    const seenBox = new Set<string>();
    for (const box of merged) {
      const min = (box.min_m ?? box.min) as [number, number, number] | undefined;
      const max = (box.max_m ?? box.max) as [number, number, number] | undefined;
      if (!min || !max) continue;
      if (seenBox.has(box.name)) continue;
      seenBox.add(box.name);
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
  visionTestResult?: ArmdDetectionResult | null;
}): PreflightEvaluation {
  const { requirements, probe, sandboxPassed, safetyAck, visionTestResult } = params;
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
        : `请填写设备地址（如 http://192.168.42.1:8080）并点击“连接并预检”。${probe?.error ? ` (${probe.error})` : ''}`,
      detailEn: mixed
        ? `Browser blocks HTTP requests to ${probe?.apiBaseUrl} from an HTTPS page.`
        : `Enter device URL (e.g. http://192.168.42.1:8080) and click Connect & Probe.${probe?.error ? ` (${probe.error})` : ''}`,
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

  // 10. Safety acknowledgment + physical estop notice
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
  const canTeachPoses = canSyncProfile && !posesCapMissing;
  const canRunFirstCycle =
    canTeachPoses &&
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
  const cleanHost = host.trim() || '192.168.42.1';
  return {
    applyProfile: `REBOT_HOST=${cleanHost} rebot-scene apply-profile deploy_profile.json --yes`,
    runPc: `REBOT_HOST=${cleanHost} python3 main.py`,
    installDevice: `mkdir -p /userdata/rebot-apps/${safeScene} && cp main.py /userdata/rebot-apps/${safeScene}/main.py`,
    startService: `/etc/init.d/K92rebot-teleop app-start ${safeScene}`,
  };
}
