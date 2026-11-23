/**
 * Unified Failure Archetype Catalog (Single Source of Truth).
 * Builds structured FailureVisualSpec payloads across all 11 failure archetypes
 * and guarantees every failed EpisodeRunResult carries actionable Zh/En diagnostics.
 */

import type {
  EpisodeRunResult,
  FailureVisualKind,
  FailureVisualParams,
  FailureVisualSpec,
  JobRunConfig,
} from '../adapters/types.ts';

export const FAILURE_IO_KEYS: readonly string[] = [
  'cup_crush',
  'cup_spilled',
  'cup_tipped',
  'spill_x',
  'spill_y',
  'spill_z',
  'spill_hex',
  'suction_leak',
  'blind_miss',
  'aruco_fail',
  'aruco_target',
  'depth_no_semantics',
  'pcb_tool_mismatch',
  'tool_mismatch_x',
  'tool_mismatch_y',
  'tool_mismatch_z',
  'ng_mixed_in_pass',
  'ion_oom',
  'crash_x',
  'crash_y',
  'crash_z',
  'nominal_x',
  'nominal_y',
  'actual_x',
  'actual_y',
  'speed_lag_clip',
  'lag_sag_mm',
  'effective_clear_mm',
  'shuttle_crash',
  'collision_hold_active',
  'shuttle_guard_saved',
  'shuttle_ext',
  'shuttle_extended',
];

function parseHexColor(val: number | string | undefined): number | undefined {
  if (typeof val === 'number' && Number.isFinite(val)) return val;
  if (typeof val === 'string') {
    const cleaned = val.trim().replace(/^#/, '0x');
    const parsed = Number.parseInt(cleaned, 16);
    if (Number.isFinite(parsed)) return parsed;
  }
  return undefined;
}

export function makeCrushSpill(opts: {
  focusMj: [number, number, number];
  targetGeom?: string;
  fluidHex?: number;
  foamHex?: number;
  crushFactor?: number;
  tipOver?: boolean;
  kind?: FailureVisualKind;
  badgeZh?: string;
  badgeEn?: string;
  detailZh?: string;
  detailEn?: string;
  fixZh?: string;
  fixEn?: string;
}): FailureVisualSpec {
  return {
    archetype: 'crush_spill',
    kind: opts.kind ?? 'cup_crushed_spill',
    focusMj: opts.focusMj,
    params: {
      targetGeom: opts.targetGeom ?? 'cup',
      fluidHex: opts.fluidHex ?? 0x241006,
      foamHex: opts.foamHex ?? 0xc08a4e,
      crushFactor: opts.crushFactor ?? 1,
      tipOver: opts.tipOver ?? true,
    },
    badgeZh: opts.badgeZh ?? '纸杯夹瘪破裂 · 咖啡溢洒',
    badgeEn: opts.badgeEn ?? 'Cup Crushed & Spilled',
    detailZh: opts.detailZh ?? '窄二指爪局部压强集中，夹扁锥形纸杯导致液体溢出滑落',
    detailEn: opts.detailEn ?? 'Narrow jaws concentrated pressure, crushing the tapered cup and spilling coffee',
    fixZh:
      opts.fixZh ??
      '在 01 末端夹具插槽切换为环口托杯夹爪 (Cup Ring Holder)：两个半环合拢成整圈托住杯身，限位块防止夹扁纸杯。',
    fixEn:
      opts.fixEn ??
      'In slot 01 End-Effector switch to the Cup Ring Holder: two half-rings close into a full collar with limit stops, so the cup is held without being crushed.',
  };
}

export function makeVacuumLeak(opts: {
  focusMj: [number, number, number];
  targetGeom?: string;
  kind?: FailureVisualKind;
  badgeZh?: string;
  badgeEn?: string;
  detailZh?: string;
  detailEn?: string;
  fixZh?: string;
  fixEn?: string;
}): FailureVisualSpec {
  return {
    archetype: 'vacuum_leak',
    kind: opts.kind ?? 'suction_open_rim_leak',
    focusMj: opts.focusMj,
    params: {
      targetGeom: opts.targetGeom ?? 'cup',
      withVacuumLeak: true,
    },
    badgeZh: opts.badgeZh ?? '敞口杯沿漏气 · 无法建压',
    badgeEn: opts.badgeEn ?? 'Open-Rim Vacuum Leak',
    detailZh: opts.detailZh ?? '纸杯顶部敞口中空，吸盘抽气漏空无法吸附杯身',
    detailEn: opts.detailEn ?? 'Open cup top has no surface for suction cups to seal against',
    fixZh:
      opts.fixZh ??
      '真空吸嘴只适合 PCB 等平整表面；纸杯顶部敞口无法建立真空。在 01 末端夹具插槽切换为环口托杯夹爪 (Cup Ring Holder)。',
    fixEn:
      opts.fixEn ??
      'Vacuum suction needs a flat sealing surface such as a PCB; an open cup top cannot hold vacuum. In slot 01 End-Effector switch to the Cup Ring Holder.',
  };
}

export function makeToolMismatch(opts: {
  kind: 'screwdriver_puncture_spill' | 'pcb_wrong_tool' | 'screw_wrong_tool' | 'grasp_slip';
  focusMj: [number, number, number];
  targetGeom?: string;
  tipOver?: boolean;
  fluidHex?: number;
  foamHex?: number | string;
  recommendedToolZh?: string;
  recommendedToolEn?: string;
  badgeZh?: string;
  badgeEn?: string;
  detailZh?: string;
  detailEn?: string;
  fixZh?: string;
  fixEn?: string;
}): FailureVisualSpec {
  const foamNum = parseHexColor(opts.foamHex);
  const params: FailureVisualParams = {
    targetGeom:
      opts.targetGeom ??
      (opts.kind === 'screwdriver_puncture_spill'
        ? 'cup'
        : opts.kind === 'pcb_wrong_tool'
          ? 'pcb'
          : opts.kind === 'screw_wrong_tool'
            ? 'screw1_head'
            : 'cube'),
  };
  if (opts.tipOver !== undefined) params.tipOver = opts.tipOver;
  if (opts.fluidHex !== undefined) params.fluidHex = opts.fluidHex;
  if (foamNum !== undefined) params.foamHex = foamNum;

  switch (opts.kind) {
    case 'screwdriver_puncture_spill':
      return {
        archetype: 'tool_mismatch',
        kind: 'screwdriver_puncture_spill',
        focusMj: opts.focusMj,
        params,
        badgeZh: opts.badgeZh ?? '电批顶翻纸杯 · 液体倾洒',
        badgeEn: opts.badgeEn ?? 'Bit Knocked Over Cup',
        detailZh: opts.detailZh ?? '旋转刚性批头无法夹持容器，下探直接顶翻纸杯',
        detailEn: opts.detailEn ?? 'Spinning driver bit struck the rim and knocked the cup over',
        fixZh:
          opts.fixZh ??
          '电批用于拧紧螺丝，不能夹持容器。在 01 末端夹具插槽切换为环口托杯夹爪 (Cup Ring Holder)。',
        fixEn:
          opts.fixEn ??
          'The screwdriver is for fastening and cannot hold containers. In slot 01 End-Effector switch to the Cup Ring Holder.',
      };
    case 'pcb_wrong_tool':
      return {
        archetype: 'tool_mismatch',
        kind: 'pcb_wrong_tool',
        focusMj: opts.focusMj,
        params,
        badgeZh: opts.badgeZh ?? '平铺薄板无法夹取',
        badgeEn: opts.badgeEn ?? 'Cannot Grip Flat PCB',
        detailZh: opts.detailZh ?? '1.6 mm 平铺电路板侧面无夹持间隙，需换用真空吸嘴',
        detailEn: opts.detailEn ?? 'Flat 1.6 mm PCB has no side clearance for jaws; vacuum suction required',
        fixZh:
          opts.fixZh ??
          '在 01 末端夹具插槽切换为真空吸嘴 (Vacuum Suction)，从板面中心吸取 PCB。',
        fixEn:
          opts.fixEn ??
          'In slot 01 End-Effector switch to Vacuum Suction and pick the PCB from the centre of its top face.',
      };
    case 'screw_wrong_tool':
      return {
        archetype: 'tool_mismatch',
        kind: 'screw_wrong_tool',
        focusMj: opts.focusMj,
        params,
        badgeZh: opts.badgeZh ?? '末端工具不匹配 · 无法锁付螺钉',
        badgeEn: opts.badgeEn ?? 'Wrong Tool for Screw Driving',
        detailZh: opts.detailZh ?? '当前夹爪无法驱动 M3 螺钉旋转定扭锁付，需换用电动定扭螺丝刀',
        detailEn: opts.detailEn ?? 'Current gripper cannot drive M3 fasteners; electric torque screwdriver required',
        fixZh:
          opts.fixZh ??
          `在 01 末端夹具插槽切换为${opts.recommendedToolZh ?? '电动定扭螺丝刀 (Electric Torque Screwdriver)'}。`,
        fixEn:
          opts.fixEn ??
          `In slot 01 End-Effector switch to ${opts.recommendedToolEn ?? 'Electric Torque Screwdriver'}.`,
      };
    case 'grasp_slip':
      return {
        archetype: 'tool_mismatch',
        kind: 'grasp_slip',
        focusMj: opts.focusMj,
        params,
        badgeZh: opts.badgeZh ?? '工件滑脱或未抓牢',
        badgeEn: opts.badgeEn ?? 'Workpiece Slipped / Missed',
        detailZh: opts.detailZh ?? '工件未被稳固抓取或在转移过程中滑脱，请核对末端夹具与抓取位置',
        detailEn: opts.detailEn ?? 'Workpiece was not grasped securely or slipped in transit; verify tooling and grasp pose',
        fixZh:
          opts.fixZh ??
          (opts.recommendedToolZh
            ? `确认末端工具与工件匹配，建议切换或检查 ${opts.recommendedToolZh}。`
            : '确认末端工具与工件匹配：PCB 用真空吸嘴，纸杯用环口托杯夹爪（整圈托杯，防滑脱、防夹扁）。'),
        fixEn:
          opts.fixEn ??
          (opts.recommendedToolEn
            ? `Match the tool to the part and inspect or switch to ${opts.recommendedToolEn}.`
            : 'Match the tool to the part: vacuum suction for PCBs, the Cup Ring Holder for cups (full collar; no slip, no crushing).'),
      };
  }
}

export function makePoseOffsetMiss(opts: {
  kind: 'vision_blind_miss' | 'policy_drift_miss';
  nominalMj: [number, number, number];
  actualMj: [number, number, number];
  targetGeom?: string;
  withVacuumLeak?: boolean;
  badgeZh?: string;
  badgeEn?: string;
  detailZh?: string;
  detailEn?: string;
  fixZh?: string;
  fixEn?: string;
}): FailureVisualSpec {
  const offsetMm = Math.round(
    Math.hypot(opts.actualMj[0] - opts.nominalMj[0], opts.actualMj[1] - opts.nominalMj[1]) * 1000
  );
  const midZ = opts.kind === 'vision_blind_miss' ? 0.045 : 0.025;
  const focusMj: [number, number, number] = [
    (opts.nominalMj[0] + opts.actualMj[0]) / 2,
    (opts.nominalMj[1] + opts.actualMj[1]) / 2,
    midZ,
  ];
  const params: FailureVisualParams = {
    targetGeom: opts.targetGeom ?? (opts.kind === 'vision_blind_miss' ? 'cup' : 'pcb'),
    nominalMj: opts.nominalMj,
    actualMj: opts.actualMj,
  };
  if (opts.withVacuumLeak !== undefined) {
    params.withVacuumLeak = opts.withVacuumLeak;
  }

  if (opts.kind === 'vision_blind_miss') {
    return {
      archetype: 'pose_offset_miss',
      kind: 'vision_blind_miss',
      focusMj,
      secondaryMj: [opts.actualMj[0], opts.actualMj[1], opts.actualMj[2] || 0.035],
      params,
      badgeZh: opts.badgeZh ?? '固定点盲抓扑空',
      badgeEn: opts.badgeEn ?? 'Blind Pick Missed',
      detailZh: opts.detailZh ?? `纸杯已偏移 ${offsetMm} mm，盲抓仍按原示教点下探`,
      detailEn: opts.detailEn ?? `Cup shifted ${offsetMm} mm from taught pose; blind grasp missed`,
      fixZh:
        opts.fixZh ??
        '在 02 reCamera 视觉插槽选择「目标识别对准」(YOLO, 38.0 MB)，由腕部相机定位纸杯后再抓取。',
      fixEn:
        opts.fixEn ??
        'In slot 02 reCamera Vision choose YOLO Target Align (38.0 MB) so the wrist camera localizes the cup before grasping.',
    };
  }

  return {
    archetype: 'pose_offset_miss',
    kind: 'policy_drift_miss',
    focusMj,
    secondaryMj: [opts.actualMj[0], opts.actualMj[1], opts.actualMj[2] || 0.015],
    params,
    badgeZh: opts.badgeZh ?? '开环盲吸偏离漏气',
    badgeEn: opts.badgeEn ?? 'Open-Loop Drift Miss',
    detailZh: opts.detailZh ?? `来料已漂移 ${offsetMm} mm，无视觉闭环导致吸嘴抽空`,
    detailEn: opts.detailEn ?? `PCB drifted ${offsetMm} mm; open-loop nozzle missed and leaked`,
    fixZh:
      opts.fixZh ??
      '开启 ONNX 视觉闭环策略（或在 02 reCamera 视觉插槽选择「实时闭环追踪」），由俯视相机修正吸取位置。',
    fixEn:
      opts.fixEn ??
      'Enable ONNX Policy (or choose Closed-Loop ONNX in slot 02 reCamera Vision) so the overhead camera corrects the pick position.',
  };
}

export function makePerceptionReject(opts: {
  kind: 'aruco_no_tag' | 'mask_unsupported' | 'depth_no_semantics';
  focusMj: [number, number, number];
  targetGeom?: string;
  sceneId?: string;
  badgeZh?: string;
  badgeEn?: string;
  detailZh?: string;
  detailEn?: string;
  fixZh?: string;
  fixEn?: string;
}): FailureVisualSpec {
  const params: FailureVisualParams | undefined = opts.targetGeom
    ? { targetGeom: opts.targetGeom }
    : undefined;

  let defaults: {
    badgeZh: string;
    badgeEn: string;
    detailZh: string;
    detailEn: string;
    fixZh: string;
    fixEn: string;
  };

  if (opts.kind === 'mask_unsupported') {
    defaults = {
      badgeZh: '缺少分割掩码算子',
      badgeEn: 'Missing Segmentation Mask',
      detailZh: '掩码聚焦需搭配 YOLO 实例分割算子',
      detailEn: 'Mask Focus requires YOLO Segment detector',
      fixZh: '在 02 reCamera 视觉插槽把检测算子切换为 YOLO 实例分割 (yolo_segment)，或关闭掩码聚焦。',
      fixEn: 'In slot 02 reCamera Vision, switch the detector to YOLO Segment (yolo_segment) or turn Mask Focus off.',
    };
  } else if (opts.kind === 'depth_no_semantics') {
    defaults = {
      badgeZh: '纯深度缺少语义 · 无法识别目标',
      badgeEn: 'Depth Only · No Target Semantics',
      detailZh: '单目深度估计 (+20.5 MB ION) 仅输出相对表面高度 (Z relief)，不包含目标类别或抓取语义，无法定位抓取点',
      detailEn: 'Monocular depth estimation (+20.5 MB ION) only outputs relative surface height (Z relief), not target class or grasp affordance semantics',
      fixZh: '在 02 reCamera 视觉插槽搭配 YOLO 检测/旋转框/分割，或切换为实时闭环伺服 (closed_loop)，让 reCamera 2002w 能识别具体抓取目标。',
      fixEn: 'In slot 02 reCamera Vision, pair depth with YOLO or switch to Closed-Loop ONNX (closed_loop) so reCamera 2002w can localize what to grasp.',
    };
  } else {
    const isPolicy = Boolean(opts.sceneId && (opts.sceneId.includes('level5') || opts.sceneId.includes('policy')));
    const isPcb =
      isPolicy ||
      opts.targetGeom === 'pcb' ||
      Boolean(opts.sceneId?.includes('pcb')) ||
      Boolean(opts.sceneId?.includes('level3')) ||
      Boolean(opts.sceneId?.includes('level4'));
    const isCarrier = opts.targetGeom === 'carrier_base' || Boolean(opts.sceneId?.includes('screwdriver'));
    const isCube = opts.targetGeom === 'cube' || Boolean(opts.sceneId?.includes('so101'));

    defaults = {
      badgeZh: '未检测到二维码靶标',
      badgeEn: 'No ArUco Tag Found',
      detailZh: isPolicy
        ? 'PCB 表面无 ArUco 二维码靶标，需使用视觉闭环策略'
        : isPcb
          ? 'PCB 表面无 ArUco 二维码靶标，需改用 YOLO 目标检测'
          : isCarrier
            ? '工装治具表面无 ArUco 靶标，无法使用二维码定位'
            : isCube
              ? '桌面方块表面无 ArUco 靶标，无法使用二维码定位'
              : '纸杯表面无 ArUco 编码标签，需改用 YOLO 目标检测',
      detailEn: isPolicy
        ? 'PCB has no fiducial marker; switch to Closed-Loop ONNX Policy'
        : isPcb
          ? 'PCB has no fiducial marker; use YOLO detection instead'
          : isCarrier
            ? 'Carrier fixture has no ArUco fiducial marker for tag localization'
            : isCube
              ? 'Desktop cube has no ArUco fiducial marker for tag localization'
              : 'Paper cup has no fiducial marker; use YOLO detection instead',
      fixZh: isPolicy
        ? '选择「实时闭环追踪」(YOLO + 策略伺服)。'
        : '选择「目标识别对准」(YOLO) 或「实时闭环追踪」。',
      fixEn: isPolicy
        ? 'Choose Closed-Loop ONNX (YOLO + policy servo).'
        : 'Choose YOLO Target Align or Closed-Loop ONNX.',
    };
  }

  return {
    archetype: 'perception_reject',
    kind: opts.kind,
    focusMj: opts.focusMj,
    params,
    badgeZh: opts.badgeZh ?? defaults.badgeZh,
    badgeEn: opts.badgeEn ?? defaults.badgeEn,
    detailZh: opts.detailZh ?? defaults.detailZh,
    detailEn: opts.detailEn ?? defaults.detailEn,
    fixZh: opts.fixZh ?? defaults.fixZh,
    fixEn: opts.fixEn ?? defaults.fixEn,
  };
}

export function makeResourceOverflow(opts: {
  focusMj?: [number, number, number];
  usedMb: number;
  totalMb: number;
}): FailureVisualSpec {
  return {
    archetype: 'resource_overflow',
    kind: 'ion_oom',
    focusMj: opts.focusMj ?? [0.16, 0.0, 0.34],
    badgeZh: 'SG2002 ION 显存溢出',
    badgeEn: 'SG2002 ION Memory Overflow',
    detailZh: `视觉管线需 ${opts.usedMb.toFixed(1)} MB，超出 ${opts.totalMb.toFixed(1)} MB 上限`,
    detailEn: `Pipeline needs ${opts.usedMb.toFixed(1)} MB > ${opts.totalMb.toFixed(1)} MB limit`,
    fixZh:
      '在 02 reCamera 视觉插槽关闭深度估计 (−20.5 MB)，或把 YOLO 实例分割 (19.5 MB) 换成 YOLO 检测 (8.5 MB) / 旋转框 (8.0 MB)，让 ION 条回到 62.9 MB 以内。',
    fixEn:
      'In slot 02 reCamera Vision, turn off Depth Estimation (−20.5 MB) or swap YOLO Segment (19.5 MB) for YOLO Detect (8.5 MB) / OBB (8.0 MB) until the ION bar is under 62.9 MB.',
  };
}

export function makeCollisionImpact(opts: {
  focusMj: [number, number, number];
  obstacleGeom?: string;
  badgeZh?: string;
  badgeEn?: string;
  detailZh?: string;
  detailEn?: string;
  fixZh?: string;
  fixEn?: string;
}): FailureVisualSpec {
  return {
    archetype: 'collision_impact',
    kind: 'divider_collision',
    focusMj: opts.focusMj,
    params: opts.obstacleGeom ? { obstacleGeom: opts.obstacleGeom } : undefined,
    badgeZh: opts.badgeZh ?? '刚性碰撞停机！',
    badgeEn: opts.badgeEn ?? 'Hard Collision!',
    detailZh: opts.detailZh ?? '末端或夹持工件撞击隔板/立柱障碍物，触发碰撞停机',
    detailEn: opts.detailEn ?? 'Tool or payload struck divider/column obstacle, triggering collision stop',
    fixZh: opts.fixZh ?? '开启禁入区，提高过渡点高度（如 ≥ 0.11 m），并降低速度比例后重试。',
    fixEn: opts.fixEn ?? 'Enable keep-out zones, raise viaPointZ (e.g. >= 0.11 m) and reduce speed scale, then retry.',
  };
}

export function makeKeepoutViolation(opts: {
  kind: 'keepout_intercepted' | 'keepout_unarmed';
  focusMj: [number, number, number];
  obstacleGeom?: string;
  badgeZh?: string;
  badgeEn?: string;
  detailZh?: string;
  detailEn?: string;
  fixZh?: string;
  fixEn?: string;
}): FailureVisualSpec {
  const params: FailureVisualParams | undefined = opts.obstacleGeom
    ? { obstacleGeom: opts.obstacleGeom }
    : undefined;

  if (opts.kind === 'keepout_unarmed') {
    return {
      archetype: 'keepout_violation',
      kind: 'keepout_unarmed',
      focusMj: opts.focusMj,
      params,
      badgeZh: opts.badgeZh ?? '安全禁入区未启用',
      badgeEn: opts.badgeEn ?? 'Keepout Protection Disabled',
      detailZh: opts.detailZh ?? '隔板安全禁入区未启用，运动规划缺少碰撞防护边界',
      detailEn: opts.detailEn ?? 'Safety keep-out protection around the divider wall is disabled',
      fixZh: opts.fixZh ?? '在 04 安全边界插槽开启禁入区保护 (Keep-out Active)。',
      fixEn: opts.fixEn ?? 'Enable Keep-out protection in slot 04 Safety Boundaries.',
    };
  }

  return {
    archetype: 'keepout_violation',
    kind: 'keepout_intercepted',
    focusMj: opts.focusMj,
    params,
    badgeZh: opts.badgeZh ?? '安全禁入区拦截',
    badgeEn: opts.badgeEn ?? 'Keepout Box Intercepted',
    detailZh: opts.detailZh ?? '规划轨迹穿过安全禁入区边界，运动指令被提前拦截',
    detailEn: opts.detailEn ?? 'Planned path entered keepout boundary; motion rejected before collision',
    fixZh: opts.fixZh ?? '将过渡点高度提高到 ≥ 0.11 m，越过隔板顶面。',
    fixEn: opts.fixEn ?? 'Raise viaPointZ >= 0.11 m to clear the divider top.',
  };
}

export function makeProcessUnmet(opts: {
  kind: 'ict_dwell_short' | 'cycle_timeout' | 'kinematic_limit';
  focusMj: [number, number, number];
  targetGeom?: string;
  dwellS?: number;
  minDwellS?: number;
  badgeZh?: string;
  badgeEn?: string;
  detailZh?: string;
  detailEn?: string;
  fixZh?: string;
  fixEn?: string;
}): FailureVisualSpec {
  const params: FailureVisualParams | undefined = opts.targetGeom
    ? { targetGeom: opts.targetGeom }
    : undefined;

  switch (opts.kind) {
    case 'ict_dwell_short': {
      const dwellS = opts.dwellS ?? 0.1;
      const minDwellS = opts.minDwellS ?? 1.2;
      return {
        archetype: 'process_unmet',
        kind: 'ict_dwell_short',
        focusMj: opts.focusMj,
        params,
        badgeZh: opts.badgeZh ?? `保压不足 (${dwellS.toFixed(1)}s < ${minDwellS.toFixed(1)}s)`,
        badgeEn: opts.badgeEn ?? `Short Dwell (${dwellS.toFixed(1)}s < ${minDwellS.toFixed(1)}s)`,
        detailZh: opts.detailZh ?? `治具探针接触时间不足 ${minDwellS.toFixed(1)}s，良品被误判为 NG 剔废`,
        detailEn: opts.detailEn ?? `Probe contact < ${minDwellS.toFixed(1)}s caused false NG rejection`,
        fixZh: opts.fixZh ?? '治具驻留时间提高到 ≥ 1.2 s，保证探针接触稳定后再判定。',
        fixEn: opts.fixEn ?? 'Increase fixture dwell to >= 1.2 s so probe contact settles before the test verdict.',
      };
    }
    case 'kinematic_limit':
      return {
        archetype: 'process_unmet',
        kind: 'kinematic_limit',
        focusMj: opts.focusMj,
        params,
        badgeZh: opts.badgeZh ?? '逆解不可达 / 分支跳变',
        badgeEn: opts.badgeEn ?? 'IK Unreachable / Branch Flip',
        detailZh: opts.detailZh ?? '目标位姿超出可达空间或逆解分支发生跳变',
        detailEn: opts.detailEn ?? 'Target pose is unreachable or the IK branch flipped',
        fixZh: opts.fixZh ?? '降低过渡点高度或调整工件位置至臂展范围内。',
        fixEn: opts.fixEn ?? 'Lower the via point or move the part inside arm reach.',
      };
    case 'cycle_timeout':
      return {
        archetype: 'process_unmet',
        kind: 'cycle_timeout',
        focusMj: opts.focusMj,
        params,
        badgeZh: opts.badgeZh ?? '节拍超时',
        badgeEn: opts.badgeEn ?? 'Cycle Timeout',
        detailZh: opts.detailZh ?? '单循环执行耗时超出目标节拍上限',
        detailEn: opts.detailEn ?? 'Cycle exceeded the time limit',
        fixZh: opts.fixZh ?? '在不触发跟踪误差的前提下适度提高速度。',
        fixEn: opts.fixEn ?? 'Raise speed moderately without triggering following error.',
      };
  }
}

export function makeBinContamination(opts: {
  focusMj: [number, number, number];
  binGeom?: string;
  targetGeom?: string;
  badgeZh?: string;
  badgeEn?: string;
  detailZh?: string;
  detailEn?: string;
  fixZh?: string;
  fixEn?: string;
}): FailureVisualSpec {
  return {
    archetype: 'bin_contamination',
    kind: 'ng_mixed_pass_bin',
    focusMj: opts.focusMj,
    params: {
      binGeom: opts.binGeom ?? 'outfeed_mat',
      targetGeom: opts.targetGeom ?? 'pcb',
    },
    badgeZh: opts.badgeZh ?? '不良品混入良品仓！',
    badgeEn: opts.badgeEn ?? 'Defective PCB in PASS Bin!',
    detailZh: opts.detailZh ?? '保压不足判 NG 且未开分选，不良板被直接混入绿色良品仓',
    detailEn: opts.detailEn ?? 'Failed board routed into green PASS bin with NG sorting disabled',
    fixZh: opts.fixZh ?? '开启 NG 双料仓分选，让不良板进入红色 NG 料仓；同时把驻留时间提高到 ≥ 1.2 s。',
    fixEn: opts.fixEn ?? 'Enable NG sorting so failed boards go to the red NG bin, and raise dwell to >= 1.2 s.',
  };
}

export function makeServoOverload(opts: {
  focusMj: [number, number, number];
  isTorqueHold?: boolean;
}): FailureVisualSpec {
  if (opts.isTorqueHold) {
    return {
      archetype: 'servo_overload',
      kind: 'servo_overload',
      focusMj: opts.focusMj,
      badgeZh: '力矩保护保持停机',
      badgeEn: 'Torque Hold Triggered',
      detailZh: '关节力矩触发安全保护门限，机械臂保持锁止',
      detailEn: 'Joint torque exceeded safety guard threshold; arm held',
      fixZh: '降低速度比例与直线速度，开启碰撞检测保护。',
      fixEn: 'Lower speed scale and linear speed; enable collision guard.',
    };
  }
  return {
    archetype: 'servo_overload',
    kind: 'servo_overload',
    focusMj: opts.focusMj,
    badgeZh: '伺服跟随误差超限',
    badgeEn: 'Servo Following Error',
    detailZh: '关节负载或速度过高导致伺服跟随超差停机',
    detailEn: 'Joint load or speed exceeded servo tracking window',
    fixZh: '速度比例降至 ≤ 0.4。',
    fixEn: 'Reduce speed scale <= 0.4.',
  };
}

export function ensureFailureVisual(
  result: EpisodeRunResult,
  sceneId: string,
  config?: JobRunConfig,
  fallbackFocusMj?: [number, number, number]
): EpisodeRunResult {
  if (
    result.success ||
    result.failureVisual ||
    result.code === 'LEASE_BUSY' ||
    result.code === 'CONNECTION' ||
    result.code === 'IO_READONLY' ||
    result.code === 'PLAN_STALE'
  ) {
    return result;
  }

  const io = result.finalIo || {};
  const msg = result.message || '';
  const defaultFocus: [number, number, number] =
    fallbackFocusMj ??
    (typeof io.crash_x === 'number' && typeof io.crash_y === 'number' && typeof io.crash_z === 'number'
      ? [io.crash_x, io.crash_y, io.crash_z]
      : [0.25, 0.0, 0.08]);

  let spec: FailureVisualSpec;

  if (
    result.code === 'INVALID_COMMAND' &&
    (sceneId.includes('level3') ||
      sceneId.includes('level5') ||
      sceneId.includes('policy') ||
      (sceneId.includes('pcb') &&
        !sceneId.includes('template') &&
        !sceneId.includes('inspection') &&
        !sceneId.includes('level4'))) &&
    (io.keepout_active !== true || /keep.?out/i.test(msg))
  ) {
    spec = makeKeepoutViolation({
      kind: 'keepout_unarmed',
      focusMj: fallbackFocusMj ?? [0.25, -0.05, 0.1],
      obstacleGeom: 'divider_wall',
    });
  } else if (result.code === 'TIMEOUT') {
    spec = makeProcessUnmet({
      kind: 'cycle_timeout',
      focusMj: defaultFocus,
    });
  } else if (result.code === 'IK_UNREACHABLE' || result.code === 'IK_BRANCH_FLIP') {
    spec = makeProcessUnmet({
      kind: 'kinematic_limit',
      focusMj: defaultFocus,
    });
  } else if (result.code === 'FOLLOWING_ERROR' || result.code === 'TORQUE_HOLD' || result.torqueHoldOccurred) {
    spec = makeServoOverload({
      focusMj: defaultFocus,
      isTorqueHold: result.code === 'TORQUE_HOLD' || result.torqueHoldOccurred,
    });
  } else if (result.code === 'COLLISION' || result.collisionOccurred) {
    spec = makeCollisionImpact({
      focusMj: defaultFocus,
    });
  } else if (result.code === 'WORKSPACE_VIOLATION') {
    spec = makeKeepoutViolation({
      kind: 'keepout_intercepted',
      focusMj: defaultFocus,
    });
  } else if (result.code === 'ION_BUDGET_EXCEEDED') {
    const m = msg.match(/(\d+(?:\.\d+)?)\s*MB\s*>\s*(\d+(?:\.\d+)?)\s*MB/i);
    const usedMb = m ? Number(m[1]) : 63.0;
    const totalMb = m ? Number(m[2]) : 62.9;
    spec = makeResourceOverflow({ usedMb, totalMb });
  } else if (result.code === 'TASK_UNSUPPORTED') {
    const isMask =
      /mask/i.test(msg) ||
      Boolean(config?.visionPipeline?.maskFocus && config.visionPipeline.detector !== 'yolo_segment');
    const isDepthOnly =
      Boolean(io.depth_no_semantics) ||
      /depth_no_semantics|depth.*semantic|depth.*relief/i.test(msg) ||
      Boolean(
        config?.visionPipeline &&
          config.visionPipeline.detector === 'none' &&
          config.visionPipeline.depth &&
          !config.visionPipeline.onnxServo
      );
    spec = makePerceptionReject({
      kind: isMask ? 'mask_unsupported' : isDepthOnly ? 'depth_no_semantics' : 'aruco_no_tag',
      focusMj: fallbackFocusMj ?? [0.25, 0.0, 0.05],
      sceneId,
    });
  } else if (result.code === 'NOT_HOLDING') {
    spec = makeToolMismatch({
      kind: 'grasp_slip',
      focusMj: fallbackFocusMj ?? [0.25, -0.08, 0.04],
    });
  } else if (io.ng_mixed_in_pass === 1) {
    spec = makeBinContamination({
      focusMj: fallbackFocusMj ?? [0.26, 0.14, 0.03],
    });
  } else {
    spec = makeProcessUnmet({
      kind:
        sceneId.includes('level4') || sceneId.includes('inspection') || sceneId.includes('template_pcb')
          ? 'ict_dwell_short'
          : 'cycle_timeout',
      focusMj: defaultFocus,
      dwellS: config?.dwellS,
    });
  }

  return {
    ...result,
    failureVisual: spec,
  };
}
