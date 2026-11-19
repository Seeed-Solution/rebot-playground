/**
 * Levels and Templates Definition for reBot Cyclops.
 * Defines 5-level campaign, 4 sandbox templates, dynamic BOM pricing, and UPH calculation.
 */

import type {
  BomLineItem,
  EpisodeRunResult,
  FailureCode,
  FeasibilitySummary,
  JobRunConfig,
  LevelSpec,
  LoadoutSlotId,
  RobotId,
  SandboxTemplateSpec,
  SandboxWorkflowSpec,
  VisionIonBudget,
  VisionPipelineSpec,
  VisionPresetId,
  WorkflowPickVision,
  WorkflowRouteMode,
  WorkflowStationMode,
} from '../adapters/types.ts';
import { ensureFailureVisual } from './failureCatalog.ts';

export const SG2002_ION = {
  totalMb: 62.9,
  baseMb: 21.5,
  reserveMb: 8.0,
  detectors: {
    none: 0,
    aruco: 1.5,
    yolo_detect: 8.5,
    yolo_obb: 8.0,
    yolo_segment: 19.5,
  },
  depthMb: 20.5,
  onnxServoMb: 4.5,
  maskFocusMb: 0.0,
} as const;

export function presetToPipeline(preset?: VisionPresetId): VisionPipelineSpec {
  switch (preset) {
    case 'aruco':
      return { detector: 'aruco', depth: false, maskFocus: false, onnxServo: false };
    case 'yolo_detect':
      return { detector: 'yolo_detect', depth: false, maskFocus: false, onnxServo: false };
    case 'closed_loop':
      return { detector: 'yolo_detect', depth: false, maskFocus: false, onnxServo: true };
    case 'blind':
    default:
      return { detector: 'none', depth: false, maskFocus: false, onnxServo: false };
  }
}

export function resolveVisionPipeline(
  config: Pick<JobRunConfig, 'visionPreset' | 'visionPipeline'> & { policyEnabled?: boolean }
): VisionPipelineSpec {
  if (config.visionPipeline) {
    if (
      config.visionPreset &&
      config.visionPreset !== 'blind' &&
      config.visionPipeline.detector === 'none'
    ) {
      return presetToPipeline(config.visionPreset);
    }
    return { ...config.visionPipeline };
  }
  if (config.visionPreset) {
    return presetToPipeline(config.visionPreset);
  }
  if (config.policyEnabled) {
    return presetToPipeline('closed_loop');
  }
  return presetToPipeline('blind');
}

export function computeVisionIonBudget(input: VisionPipelineSpec | JobRunConfig): VisionIonBudget {
  const pipeline = 'detector' in input ? input : resolveVisionPipeline(input);
  const items: Array<{ label: string; mb: number }> = [
    { label: 'Base Runtime', mb: SG2002_ION.baseMb },
    { label: 'Safety Reserve', mb: SG2002_ION.reserveMb },
  ];

  if (pipeline.detector && pipeline.detector !== 'none') {
    const mb = SG2002_ION.detectors[pipeline.detector] ?? 0;
    if (mb > 0) {
      const label =
        pipeline.detector === 'aruco'
          ? 'ArUco Marker Detector'
          : pipeline.detector === 'yolo_detect'
            ? 'YOLO Target Alignment'
            : pipeline.detector === 'yolo_obb'
              ? 'YOLO OBB Alignment'
              : 'YOLO Instance Segmentation';
      items.push({ label, mb });
    }
  }

  if (pipeline.depth) {
    items.push({ label: 'Mono Depth (reCamera 2002w)', mb: SG2002_ION.depthMb });
  }

  if (pipeline.onnxServo) {
    items.push({ label: 'ONNX Policy Servo', mb: SG2002_ION.onnxServoMb });
  }

  const sum = items.reduce((acc, it) => acc + it.mb, 0);
  const usedMb = Number(sum.toFixed(1));
  const remainingMb = Number((SG2002_ION.totalMb - usedMb).toFixed(1));
  const exceeded = usedMb > SG2002_ION.totalMb;

  return {
    totalMb: SG2002_ION.totalMb,
    usedMb,
    baseMb: SG2002_ION.baseMb,
    reserveMb: SG2002_ION.reserveMb,
    remainingMb,
    exceeded,
    items,
  };
}

export function inferFaultSlots(
  code: FailureCode | string | null | undefined,
  config: JobRunConfig,
  programId?: string
): LoadoutSlotId[] {
  if (!code) return [];

  if (code === 'ION_BUDGET_EXCEEDED' || code === 'POLICY_NOT_READY') {
    return ['vision'];
  }

  if (code === 'TASK_UNSUPPORTED') {
    const v = resolveVisionPipeline(config);
    if (
      (v.maskFocus && v.detector !== 'yolo_segment') ||
      v.detector === 'aruco' ||
      config.visionPreset === 'aruco' ||
      (v.detector === 'none' && v.depth && !v.onnxServo)
    ) {
      return ['vision'];
    }
    return ['tool'];
  }

  if (code === 'NOT_HOLDING') {
    const pid = programId || config.programId || '';
    const v = resolveVisionPipeline(config);
    if (pid.includes('screwdriver') && config.toolId !== 'screwdriver') {
      return ['tool'];
    }
    if (pid.includes('so101')) {
      return ['tool'];
    }
    if (pid.includes('coffee') || pid.includes('level1') || pid.includes('level2') || pid.includes('vision')) {
      if (pid.includes('level2') || pid.includes('vision')) {
        const out: LoadoutSlotId[] = [];
        if (config.toolId !== 'wide_cup_gripper') out.push('tool');
        if (v.detector === 'none' && !v.onnxServo) out.push('vision');
        return out.length ? out : ['vision'];
      }
      return ['tool'];
    }
    if (pid.includes('policy') || pid.includes('level5')) {
      const out: LoadoutSlotId[] = [];
      if (config.toolId !== 'suction') out.push('tool');
      if (!config.policyEnabled && !v.onnxServo) out.push('vision');
      return out.length ? out : ['vision'];
    }
    return ['tool'];
  }

  if (code === 'COLLISION' || code === 'WORKSPACE_VIOLATION' || code === 'FOLLOWING_ERROR' || code === 'TORQUE_HOLD') {
    const pid = programId || config.programId || '';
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
    const out: LoadoutSlotId[] = [];
    if (
      code === 'FOLLOWING_ERROR' ||
      (config.viaPointZ ?? 0.11) < 0.09 ||
      !dyn.dynamicSafe ||
      config.speedScale > 0.5 ||
      config.linearSpeedMps > 0.08
    ) {
      out.push('motion');
    }
    if (
      !config.keepoutActive ||
      (config.collisionGuard === false && pid.includes('level3')) ||
      (code === 'TORQUE_HOLD' && !config.collisionGuard)
    ) {
      out.push('safety');
    }
    return out.length ? out : ['motion', 'safety'];
  }

  if (code === 'INVALID_COMMAND') {
    const pid = programId || config.programId || '';
    if (pid.includes('inspection') || pid.includes('level4') || pid.includes('template_pcb')) {
      if ((config.dwellS ?? 0) < 1.2) {
        return ['motion'];
      }
      if (!config.ngSorting) {
        return ['safety'];
      }
    }
    if (
      (pid.includes('level3') ||
        (pid.includes('pcb') &&
          !pid.includes('template') &&
          !pid.includes('inspection') &&
          !pid.includes('level4'))) &&
      !config.keepoutActive
    ) {
      return ['safety'];
    }
    if (pid.includes('policy') || pid.includes('level5')) {
      if (!config.keepoutActive) {
        return ['safety'];
      }
    }
    return ['motion'];
  }

  if (code === 'TIMEOUT') {
    return ['motion'];
  }

  return ['safety'];
}

export const LEVELS: LevelSpec[] = [
  {
    id: 'level1_coffee',
    index: 1,
    titleZh: '末端夹爪选型：咖啡纸杯抓取',
    titleEn: 'End-Effector Matching: Coffee Cup Grasp',
    subtitleZh: '窄爪易滑脱挤瘪，选配环口托杯夹爪',
    subtitleEn: 'Narrow jaws slip or crush cups; use split-ring cup holder',
    industrialScenarioZh:
      '无人咖啡亭出杯工位：采用分体式环口托杯夹爪（带机械限位）360° 抱托 48mm 锥形纸杯，不滑脱、不挤瘪，直立送达取杯台。',
    industrialScenarioEn:
      'Unmanned coffee kiosk: cradle 48mm tapered paper cups with a mechanical-stop split-ring holder—zero slip, zero crush—and serve upright.',
    bundlePath: './bundles/level1_coffee/bundle.json',
    unlockedSlots: ['tool'],
    autoOpenSlot: 'tool',
    initialConfig: {
      programId: 'level1_coffee',
      toolId: 'default',
      visionPreset: 'blind',
      visionPipeline: presetToPipeline('blind'),
      speedScale: 0.35,
      linearSpeedMps: 0.04,
      keepoutActive: true,
      collisionGuard: true,
      policyEnabled: false,
    },
    recommendedConfig: {
      programId: 'level1_coffee',
      toolId: 'wide_cup_gripper',
      speedScale: 0.35,
      linearSpeedMps: 0.04,
      keepoutActive: true,
      collisionGuard: true,
    },
    controls: {
      toolSelector: true,
    },
    passCriteria: {
      requireTaskCompleted: true,
      requireNoCollision: true,
      requireNoHold: true,
    },
  },
  {
    id: 'level2_vision',
    index: 2,
    titleZh: '手眼视觉：偏移咖啡杯定位与识别',
    titleEn: 'Hand-Eye Vision: Displaced Cup Localization',
    subtitleZh: '杯位偏离固定取杯点，为 reCamera 匹配正确的视觉算法',
    subtitleEn: 'Cup sits off the nominal mat; equip reCamera with the right vision algorithm',
    industrialScenarioZh:
      '无人咖啡亭出杯工位：纸杯偏离标称取杯垫，固定点盲抓失败。需为腕部 reCamera 匹配正确的视觉算法，实现动态手眼位姿补偿与直立出杯。',
    industrialScenarioEn:
      'Unmanned coffee kiosk: paper cup sits off the nominal mat; fixed blind pose misses. Equip wrist reCamera with the right vision algorithm for dynamic pose compensation and upright serving.',
    bundlePath: './bundles/level2_speed/bundle.json',
    unlockedSlots: ['tool', 'vision'],
    autoOpenSlot: 'vision',
    initialConfig: {
      programId: 'level2_vision',
      toolId: 'wide_cup_gripper',
      visionPreset: 'blind',
      visionPipeline: presetToPipeline('blind'),
      speedScale: 0.35,
      linearSpeedMps: 0.04,
      keepoutActive: true,
      collisionGuard: true,
      policyEnabled: false,
    },
    recommendedConfig: {
      programId: 'level2_vision',
      toolId: 'wide_cup_gripper',
      visionPreset: 'yolo_detect',
      visionPipeline: presetToPipeline('yolo_detect'),
      speedScale: 0.35,
      linearSpeedMps: 0.04,
      keepoutActive: true,
      collisionGuard: true,
    },
    controls: {
      toolSelector: true,
      visionSelector: true,
    },
    passCriteria: {
      maxCycleTimeS: 300.0,
      requireTaskCompleted: true,
      requireNoCollision: true,
      requireNoHold: true,
    },
  },
  {
    id: 'level3_pcb',
    index: 3,
    titleZh: '电子产线：真空吸取与隔板避障',
    titleEn: 'Electronics Cell: Vacuum Suction & Divider Keep-out',
    subtitleZh: '拐角速度滞后净高、扫码立柱绕行与协同滑台防撞',
    subtitleEn: 'Dynamic corner clearance, AOI pillar bypass & shuttle guard',
    industrialScenarioZh:
      'SMT 隔板上下料工位：过快会触发伺服跟随滞后（拐角下垂吃掉过板净高），直连捷径挡有 150mm 扫码立柱需电子围栏绕行，绕行通道旁有周期伸出的协同气动滑台需接触防撞驻留续跑。',
    industrialScenarioEn:
      'SMT transfer cell: high speed induces servo lag (corner-cutting sag eats into divider clearance); direct path crosses a 150mm AOI pillar requiring keep-out bypass, while a co-working shuttle periodically enters the bypass corridor requiring collision guard hold-and-resume.',
    bundlePath: './bundles/level3_pcb/bundle.json',
    unlockedSlots: ['tool', 'motion', 'safety'],
    autoOpenSlot: 'motion',
    initialConfig: {
      programId: 'level3_pcb',
      toolId: 'suction',
      speedScale: 0.9,
      linearSpeedMps: 0.14,
      viaPointZ: 0.04,
      keepoutActive: false,
      collisionGuard: true,
      policyEnabled: false,
    },
    recommendedConfig: {
      programId: 'level3_pcb',
      toolId: 'suction',
      speedScale: 0.35,
      linearSpeedMps: 0.04,
      viaPointZ: 0.11,
      keepoutActive: true,
      collisionGuard: true,
    },
    controls: {
      toolSelector: true,
      speedSliders: true,
      viaPointZ: true,
      keepoutToggle: true,
      collisionGuard: true,
    },
    passCriteria: {
      maxCycleTimeS: 120.0,
      requireTaskCompleted: true,
      requireNoCollision: true,
      requireNoHold: true,
      customCheck: (r) => r.finalIo?.keepout_active === true,
    },
  },
  {
    id: 'level4_inspection',
    index: 4,
    titleZh: 'ICT 治具测试：下压驻留与良品分选',
    titleEn: 'ICT Test Cell: Dwell Time & NG Sorting',
    subtitleZh: '测试探针需充分接触，不良品分流出料',
    subtitleEn: 'Probe contact dwell time & defect bin sorting',
    industrialScenarioZh:
      '主板下线电气测试：PCB 放入治具后需保压驻留 1.2s 以上使探针可靠接触，否则测报 NG 导致误剔废。',
    industrialScenarioEn:
      'Mainboard electrical test: PCB must dwell in fixture >=1.2s for reliable probe contact, or fails test as NG.',
    bundlePath: './bundles/level4_inspection/bundle.json',
    unlockedSlots: ['tool', 'motion', 'safety'],
    autoOpenSlot: 'motion',
    initialConfig: {
      programId: 'level4_inspection',
      toolId: 'suction',
      speedScale: 0.3,
      linearSpeedMps: 0.04,
      keepoutActive: true,
      viaPointZ: 0.11,
      dwellS: 0.1,
      ngSorting: false,
      collisionGuard: false,
      policyEnabled: false,
    },
    recommendedConfig: {
      programId: 'level4_inspection',
      dwellS: 1.5,
      ngSorting: true,
    },
    controls: {
      toolSelector: true,
      dwellSlider: true,
      ngSorting: true,
      speedSliders: true,
      viaPointZ: true,
      keepoutToggle: true,
      collisionGuard: true,
    },
    passCriteria: {
      requirePassIo: true,
      requireTaskCompleted: true,
      requireNoCollision: true,
    },
  },
  {
    id: 'level5_policy',
    index: 5,
    titleZh: 'AI 具身多模态：手眼伺服与动态补偿',
    titleEn: 'Embodied AI: Multimodal Visual Servoing',
    subtitleZh: '轻量级 ONNX 策略闭环控制',
    subtitleEn: 'Lightweight ONNX policy closed-loop control',
    industrialScenarioZh:
      '来料位置微漂移工位：通过端载相机与 ONNX 神经网络策略实时闭环对准吸取。',
    industrialScenarioEn:
      'Feeder position drift: real-time wrist camera and ONNX policy closed-loop visual alignment.',
    bundlePath: './bundles/level5_policy/bundle.json',
    unlockedSlots: ['tool', 'vision', 'motion', 'safety'],
    autoOpenSlot: 'vision',
    initialConfig: {
      programId: 'level5_policy',
      toolId: 'suction',
      visionPreset: 'blind',
      visionPipeline: presetToPipeline('blind'),
      speedScale: 0.35,
      linearSpeedMps: 0.04,
      viaPointZ: 0.04,
      keepoutActive: false,
      collisionGuard: true,
      policyEnabled: false,
    },
    recommendedConfig: {
      programId: 'level5_policy',
      toolId: 'suction',
      visionPreset: 'closed_loop',
      visionPipeline: presetToPipeline('closed_loop'),
      speedScale: 0.3,
      linearSpeedMps: 0.04,
      viaPointZ: 0.11,
      keepoutActive: true,
      collisionGuard: true,
      policyEnabled: true,
    },
    controls: {
      toolSelector: true,
      visionSelector: true,
      policyToggle: true,
      speedSliders: true,
      viaPointZ: true,
      keepoutToggle: true,
      collisionGuard: true,
    },
    passCriteria: {
      maxCycleTimeS: 180.0,
      requireTaskCompleted: true,
      requireNoCollision: true,
      requireNoHold: true,
      customCheck: (r) => r.finalIo?.keepout_active === true,
    },
  },
];

export const SANDBOX_TEMPLATES: SandboxTemplateSpec[] = [
  {
    id: 'template_coffee',
    nameZh: '咖啡亭出杯全套方案',
    nameEn: 'Coffee Kiosk Dispensing Workcell',
    shortNameZh: '咖啡出杯',
    shortNameEn: 'Coffee Kiosk',
    descriptionZh: 'B601-DM 机械臂搭载 reCamera 腕部视觉与环口托杯夹爪，无损抱托纸杯、按键冲煮并直立送达取杯台。',
    descriptionEn: 'B601-DM arm with wrist reCamera and split-ring cup holder for crush-free cup cradling, brewing, and upright serving.',
    bundlePath: './bundles/template_coffee/bundle.json',
    robot: 'b601dm',
    defaultTool: 'wide_cup_gripper',
    recommendedTools: ['wide_cup_gripper', 'default'],
    initialConfig: {
      programId: 'template_coffee',
      toolId: 'wide_cup_gripper',
      visionPreset: 'yolo_detect',
      visionPipeline: presetToPipeline('yolo_detect'),
      speedScale: 0.3,
      linearSpeedMps: 0.04,
      keepoutActive: true,
      collisionGuard: true,
    },
  },
  {
    id: 'template_pcb',
    nameZh: 'PCB 治具测试与分选工作站',
    nameEn: 'PCB ICT Testing & Sorting Cell',
    shortNameZh: 'PCB 分选',
    shortNameEn: 'PCB Sorting',
    descriptionZh: '真空吸嘴快速搬运、治具保压电气测试、良品与不良品双通道自动分选。',
    descriptionEn: 'Vacuum suction transfer, fixture electrical test dwell, and dual-bin good/NG sorting.',
    bundlePath: './bundles/template_pcb/bundle.json',
    robot: 'b601dm',
    defaultTool: 'suction',
    recommendedTools: ['suction', 'default'],
    initialConfig: {
      programId: 'template_pcb',
      toolId: 'suction',
      visionPreset: 'yolo_detect',
      visionPipeline: presetToPipeline('yolo_detect'),
      speedScale: 0.3,
      linearSpeedMps: 0.04,
      keepoutActive: true,
      viaPointZ: 0.11,
      dwellS: 1.5,
      ngSorting: true,
      collisionGuard: true,
    },
  },
  {
    id: 'template_so101_pick',
    nameZh: 'SO-ARM101 桌面轻量分选平台',
    nameEn: 'SO-ARM101 Desktop Pick-and-Place Platform',
    shortNameZh: '桌面轻量分选',
    shortNameEn: 'Desktop Pick',
    descriptionZh: '低成本轻量级教育与原型桌面机械臂，配原厂平行爪，适合小型工件抓取。',
    descriptionEn: 'Low-cost desktop educational arm with stock parallel jaws for light assembly.',
    bundlePath: './bundles/template_so101_pick/bundle.json',
    robot: 'so-arm101',
    defaultTool: 'default',
    recommendedTools: ['default'],
    initialConfig: {
      programId: 'template_so101_pick',
      toolId: 'default',
      visionPreset: 'blind',
      visionPipeline: presetToPipeline('blind'),
      speedScale: 0.3,
      linearSpeedMps: 0.03,
      keepoutActive: true,
      collisionGuard: false,
    },
  },
  {
    id: 'template_screwdriver',
    nameZh: 'M3 自动定扭螺丝打螺丝工位',
    nameEn: 'M3 Automatic Screw Driving Cell',
    shortNameZh: 'M3 自动锁付',
    shortNameEn: 'Screw Driving',
    descriptionZh: '搭载电动定扭数控螺丝刀末端，支持转速与扭矩控制，自动拧紧主板装配螺钉。',
    descriptionEn: 'Equipped with electric torque screwdriver spindle for automatic electronics fastening.',
    bundlePath: './bundles/template_screwdriver/bundle.json',
    robot: 'b601dm',
    defaultTool: 'screwdriver',
    recommendedTools: ['screwdriver', 'default'],
    initialConfig: {
      programId: 'template_screwdriver',
      toolId: 'screwdriver',
      visionPreset: 'blind',
      visionPipeline: presetToPipeline('blind'),
      speedScale: 0.3,
      linearSpeedMps: 0.04,
      keepoutActive: true,
      collisionGuard: true,
    },
  },
];

export function getLevel(idOrIndex: string | number): LevelSpec | undefined {
  if (typeof idOrIndex === 'number') {
    return LEVELS.find((l) => l.index === idOrIndex);
  }
  return LEVELS.find((l) => l.id === idOrIndex || String(l.index) === idOrIndex);
}

export function getTemplate(id: string): SandboxTemplateSpec | undefined {
  return SANDBOX_TEMPLATES.find((t) => t.id === id);
}

export const PICK_VISION_PATCH_MAP: Record<
  WorkflowPickVision,
  { visionPreset?: VisionPresetId; visionPipeline: VisionPipelineSpec; policyEnabled: boolean }
> = {
  blind: {
    visionPreset: 'blind',
    visionPipeline: { detector: 'none', depth: false, maskFocus: false, onnxServo: false },
    policyEnabled: false,
  },
  aruco: {
    visionPreset: 'aruco',
    visionPipeline: { detector: 'aruco', depth: false, maskFocus: false, onnxServo: false },
    policyEnabled: false,
  },
  depth_only: {
    visionPreset: undefined,
    visionPipeline: { detector: 'none', depth: true, maskFocus: false, onnxServo: false },
    policyEnabled: false,
  },
  yolo_detect: {
    visionPreset: 'yolo_detect',
    visionPipeline: { detector: 'yolo_detect', depth: false, maskFocus: false, onnxServo: false },
    policyEnabled: false,
  },
  yolo_obb: {
    visionPreset: undefined,
    visionPipeline: { detector: 'yolo_obb', depth: false, maskFocus: false, onnxServo: false },
    policyEnabled: false,
  },
  yolo_segment: {
    visionPreset: undefined,
    visionPipeline: { detector: 'yolo_segment', depth: true, maskFocus: true, onnxServo: false },
    policyEnabled: false,
  },
  closed_loop: {
    visionPreset: 'closed_loop',
    visionPipeline: { detector: 'yolo_detect', depth: false, maskFocus: false, onnxServo: true },
    policyEnabled: true,
  },
};

const QUICK_TOUCH_DWELL_S = 0.4;
const ARCH_SAFE_VIA_Z_M = 0.14;

export function derivePickVisionFromConfig(
  config: Pick<JobRunConfig, 'visionPreset' | 'visionPipeline'>
): WorkflowPickVision {
  const v = resolveVisionPipeline(config);
  if (v.onnxServo) return 'closed_loop';
  if (v.detector === 'none' && v.depth) return 'depth_only';
  if (v.detector === 'none') return 'blind';
  if (v.detector === 'aruco') return 'aruco';
  if (v.detector === 'yolo_segment') return 'yolo_segment';
  if (v.detector === 'yolo_obb') return 'yolo_obb';
  return 'yolo_detect';
}

export function defaultWorkflowForTemplate(
  templateId: string,
  config?: JobRunConfig
): SandboxWorkflowSpec {
  const baseConfig = config ?? getTemplate(templateId)?.initialConfig ?? getLevel(templateId)?.initialConfig;
  const pickVision: WorkflowPickVision = baseConfig ? derivePickVisionFromConfig(baseConfig) : 'blind';
  return {
    pickVision,
    stationMode: 'default_process',
    routeMode: 'standard_place',
  };
}

function cloneJobConfig(config: JobRunConfig): JobRunConfig {
  return {
    ...config,
    visionPipeline: config.visionPipeline ? { ...config.visionPipeline } : undefined,
    taughtPoses: config.taughtPoses ? { ...config.taughtPoses } : undefined,
    sandboxWorkflow: config.sandboxWorkflow ? { ...config.sandboxWorkflow } : undefined,
    sandboxScene: config.sandboxScene ? { ...config.sandboxScene } : undefined,
    sandboxBlocks: config.sandboxBlocks ? config.sandboxBlocks.map((b) => ({ ...b })) : undefined,
  };
}

export function applyWorkflowStepPatch(
  config: JobRunConfig,
  templateId: string,
  patch: Partial<SandboxWorkflowSpec>
): JobRunConfig {
  const next = cloneJobConfig(config);
  const tplConfig = getTemplate(templateId)?.initialConfig;
  const prevWf = config.sandboxWorkflow
    ? { ...config.sandboxWorkflow }
    : defaultWorkflowForTemplate(templateId, config);
  const wf: SandboxWorkflowSpec = {
    ...prevWf,
    ...patch,
  };
  next.sandboxWorkflow = wf;

  if (patch.pickVision !== undefined) {
    const mapped = PICK_VISION_PATCH_MAP[wf.pickVision];
    if (mapped.visionPreset !== undefined) {
      next.visionPreset = mapped.visionPreset;
    } else {
      delete next.visionPreset;
    }
    next.visionPipeline = { ...mapped.visionPipeline };
    next.policyEnabled = mapped.policyEnabled;
  }

  if (patch.stationMode !== undefined) {
    if (wf.stationMode === 'skip_station') {
      next.dwellS = 0;
    } else if (wf.stationMode === 'quick_touch') {
      next.dwellS = QUICK_TOUCH_DWELL_S;
    } else {
      if (tplConfig?.dwellS !== undefined) {
        next.dwellS = tplConfig.dwellS;
      } else {
        delete next.dwellS;
      }
    }
  }

  if (patch.routeMode !== undefined) {
    if (wf.routeMode === 'standard_place') {
      if (tplConfig?.viaPointZ !== undefined) {
        next.viaPointZ = tplConfig.viaPointZ;
      } else {
        delete next.viaPointZ;
      }
      if (tplConfig?.ngSorting !== undefined) {
        next.ngSorting = tplConfig.ngSorting;
      } else {
        delete next.ngSorting;
      }
      if (tplConfig?.collisionGuard !== undefined) {
        next.collisionGuard = tplConfig.collisionGuard;
      }
    } else if (wf.routeMode === 'arch_safe') {
      const baseViaZ = tplConfig?.viaPointZ ?? 0.11;
      next.viaPointZ = Math.max(baseViaZ, next.viaPointZ ?? baseViaZ, ARCH_SAFE_VIA_Z_M);
      next.collisionGuard = true;
      next.keepoutActive = true;
      if (prevWf.routeMode === 'isolate_all') {
        if (tplConfig?.ngSorting !== undefined) {
          next.ngSorting = tplConfig.ngSorting;
        } else {
          delete next.ngSorting;
        }
      }
    } else if (wf.routeMode === 'isolate_all') {
      next.ngSorting = true;
      if (prevWf.routeMode === 'arch_safe') {
        if (tplConfig?.viaPointZ !== undefined) {
          next.viaPointZ = tplConfig.viaPointZ;
        } else {
          delete next.viaPointZ;
        }
        if (tplConfig?.collisionGuard !== undefined) {
          next.collisionGuard = tplConfig.collisionGuard;
        }
      }
    }
  }

  return next;
}

export function syncWorkflowFromSlotPatch(
  config: JobRunConfig,
  templateId: string,
  prevConfig?: JobRunConfig
): JobRunConfig {
  const next = cloneJobConfig(config);
  const tplConfig = getTemplate(templateId)?.initialConfig;
  const prevWf =
    prevConfig?.sandboxWorkflow ??
    config.sandboxWorkflow ??
    defaultWorkflowForTemplate(templateId, prevConfig ?? config);

  const pickVision = derivePickVisionFromConfig(config);

  let stationMode: WorkflowStationMode = prevWf.stationMode;
  const dwellChanged = prevConfig ? config.dwellS !== prevConfig.dwellS : true;
  if (dwellChanged || config.dwellS !== undefined) {
    if (config.dwellS === 0) {
      stationMode = 'skip_station';
    } else if (
      config.dwellS !== undefined &&
      config.dwellS > 0 &&
      config.dwellS < 0.8 &&
      (tplConfig?.dwellS === undefined || config.dwellS < tplConfig.dwellS)
    ) {
      stationMode = 'quick_touch';
    } else if (config.dwellS !== undefined && config.dwellS >= 0.8) {
      stationMode = 'default_process';
    } else if (config.dwellS === undefined && dwellChanged) {
      stationMode = 'default_process';
    }
  }

  const defaultViaZ = tplConfig?.viaPointZ ?? 0.11;
  const defaultNgSorting = tplConfig?.ngSorting;
  let routeMode: WorkflowRouteMode = prevWf.routeMode;
  const ngChanged = prevConfig ? config.ngSorting !== prevConfig.ngSorting : false;
  const viaChanged = prevConfig ? config.viaPointZ !== prevConfig.viaPointZ : false;

  if (ngChanged) {
    if (config.ngSorting) {
      routeMode = 'isolate_all';
    } else if ((config.viaPointZ ?? defaultViaZ) >= ARCH_SAFE_VIA_Z_M) {
      routeMode = 'arch_safe';
    } else {
      routeMode = 'standard_place';
    }
  } else if (viaChanged) {
    if ((config.viaPointZ ?? defaultViaZ) >= ARCH_SAFE_VIA_Z_M) {
      routeMode = 'arch_safe';
    } else if (prevWf.routeMode === 'isolate_all' && config.ngSorting) {
      routeMode = 'isolate_all';
    } else {
      routeMode = 'standard_place';
    }
  } else if (!prevConfig) {
    if (config.ngSorting && defaultNgSorting !== true) {
      routeMode = 'isolate_all';
    } else if ((config.viaPointZ ?? defaultViaZ) >= ARCH_SAFE_VIA_Z_M) {
      routeMode = 'arch_safe';
    } else if (prevWf.routeMode === 'isolate_all' && config.ngSorting) {
      routeMode = 'isolate_all';
    } else {
      routeMode = 'standard_place';
    }
  } else if (prevWf.routeMode === 'isolate_all' && !config.ngSorting) {
    routeMode = (config.viaPointZ ?? defaultViaZ) >= ARCH_SAFE_VIA_Z_M ? 'arch_safe' : 'standard_place';
  }

  next.sandboxWorkflow = {
    pickVision,
    stationMode,
    routeMode,
  };
  return next;
}

export const MAX_SIM_LINEAR_SPEED_MPS = 0.15;

export function computeEffectiveLinearSpeedMps(
  linearSpeedMps = 0.05,
  speedScale = 0.3
): number {
  return Math.min(MAX_SIM_LINEAR_SPEED_MPS, linearSpeedMps) * speedScale;
}

export const DIVIDER_WALL_TOP_M = 0.05;
export const SAFE_DIVIDER_CLEARANCE_M = 0.075;

export interface DynamicClearanceMetrics {
  viaPointZ: number;
  viaMm: number;
  effSpeedMps: number;
  cornerSagM: number;
  cornerSagMm: number;
  effectiveZ: number;
  effectiveMm: number;
  safeThresholdMm: number;
  marginMm: number;
  staticSafe: boolean;
  dynamicSafe: boolean;
  lagInducedClip: boolean;
  servoOverloadRisk: boolean;
}

export function computeDynamicClearance(
  viaPointZ = 0.11,
  speedScale = 0.3,
  linearSpeedMps = 0.05,
  wallTopM = DIVIDER_WALL_TOP_M
): DynamicClearanceMetrics {
  const clampedVia = Math.max(0.02, viaPointZ);
  const effSpeedMps = computeEffectiveLinearSpeedMps(linearSpeedMps, speedScale);
  const excessSpeed = Math.max(0, effSpeedMps - 0.016);
  const rawSagM = Math.max(0, speedScale - 0.36) * 0.032 + excessSpeed * 0.26;
  const cornerSagM = Math.min(Math.max(0, clampedVia - 0.018), rawSagM);
  const viaMm = Math.round(clampedVia * 1000);
  const cornerSagMm = Math.round(cornerSagM * 1000);
  const effectiveMm = viaMm - cornerSagMm;
  const effectiveZ = clampedVia - cornerSagM;
  const safeThresholdMm = wallTopM > 0 ? Math.round(wallTopM * 1000) + 25 : 0;
  const marginMm = effectiveMm - safeThresholdMm;
  return {
    viaPointZ: clampedVia,
    viaMm,
    effSpeedMps,
    cornerSagM,
    cornerSagMm,
    effectiveZ,
    effectiveMm,
    safeThresholdMm,
    marginMm,
    staticSafe: viaMm >= safeThresholdMm,
    dynamicSafe: effectiveMm >= safeThresholdMm,
    lagInducedClip: viaMm >= safeThresholdMm && effectiveMm < safeThresholdMm,
    servoOverloadRisk: speedScale > 0.65 || effSpeedMps > 0.075,
  };
}

export function evaluateLevelPass(
  spec: LevelSpec,
  result: EpisodeRunResult,
  config?: JobRunConfig
): EpisodeRunResult {
  const cloned: EpisodeRunResult = {
    ...result,
    stagesCompleted: { ...result.stagesCompleted },
    finalIo: { ...result.finalIo },
  };
  const crit = spec.passCriteria;
  if (!crit) return cloned.success ? cloned : ensureFailureVisual(cloned, spec.id, config);

  // 1. Physical / task faults FIRST
  if (crit.requireNoCollision && cloned.collisionOccurred) {
    cloned.success = false;
    cloned.code = 'COLLISION';
    cloned.message = cloned.message || 'Collision detected during level execution';
    return ensureFailureVisual(cloned, spec.id, config);
  }

  if (crit.requireNoHold && cloned.torqueHoldOccurred) {
    cloned.success = false;
    cloned.code = 'TORQUE_HOLD';
    cloned.message = cloned.message || 'Torque limit / collision hold triggered';
    return ensureFailureVisual(cloned, spec.id, config);
  }

  if (!cloned.success && cloned.code) {
    // Preserve original error code and return early (never overwrite physical/action fault with TIMEOUT)
    return ensureFailureVisual(cloned, spec.id, config);
  }

  // 2. Task & I/O criteria
  if (crit.requireTaskCompleted && !cloned.success) {
    cloned.code = cloned.code || 'INVALID_COMMAND';
    return ensureFailureVisual(cloned, spec.id, config);
  }

  if (crit.requirePassIo && cloned.finalIo?.fixture_test_pass !== true) {
    cloned.success = false;
    cloned.code = 'INVALID_COMMAND';
    cloned.message = 'ICT fixture electrical test did not pass (fixture_test_pass !== true)';
    return ensureFailureVisual(cloned, spec.id, config);
  }

  if (crit.requireNgSorted && cloned.finalIo?.board_ng === true && !cloned.stagesCompleted?.ng_bin) {
    cloned.success = false;
    cloned.code = 'INVALID_COMMAND';
    cloned.message = 'Defective NG board was not sorted into NG bin';
    return ensureFailureVisual(cloned, spec.id, config);
  }

  if (crit.customCheck && !crit.customCheck(cloned)) {
    cloned.success = false;
    cloned.code = cloned.code || 'INVALID_COMMAND';
    cloned.message =
      cloned.message ||
      (spec.id.includes('level3') || spec.id.includes('level5')
        ? 'Safety keep-out zone disabled; enable keep-out protection around divider wall.'
        : 'Level safety check failed.');
    return ensureFailureVisual(cloned, spec.id, config);
  }

  // 3. Timing / throughput criteria LAST
  if (crit.maxCycleTimeS !== undefined && cloned.cycleTimeS > crit.maxCycleTimeS) {
    cloned.success = false;
    cloned.code = 'TIMEOUT';
    cloned.message = `Cycle time (${cloned.cycleTimeS.toFixed(2)}s) exceeded maximum allowed limit (${crit.maxCycleTimeS.toFixed(2)}s).`;
    return ensureFailureVisual(cloned, spec.id, config);
  }

  if (crit.minUph !== undefined && (cloned.cycleTimeS <= 0 || 3600 / cloned.cycleTimeS < crit.minUph)) {
    cloned.success = false;
    cloned.code = 'TIMEOUT';
    cloned.message = `Throughput (${cloned.cycleTimeS > 0 ? (3600 / cloned.cycleTimeS).toFixed(1) : 0} UPH) below minimum required (${crit.minUph} UPH).`;
    return ensureFailureVisual(cloned, spec.id, config);
  }

  return cloned.success ? cloned : ensureFailureVisual(cloned, spec.id, config);
}

export function computeFeasibilityAndBom(
  config: JobRunConfig,
  result: EpisodeRunResult,
  levelOrTemplate?: LevelSpec | SandboxTemplateSpec
): FeasibilitySummary {
  const cycleTimeS = result.cycleTimeS > 0 ? result.cycleTimeS : 15.0;
  const uph = cycleTimeS > 0 ? Math.round(3600 / cycleTimeS) : 0;
  const effectiveLinearMps = computeEffectiveLinearSpeedMps(
    config.linearSpeedMps ?? 0.05,
    config.speedScale ?? 0.3
  );

  const maxCycleTimeS =
    levelOrTemplate && 'passCriteria' in levelOrTemplate
      ? levelOrTemplate.passCriteria?.maxCycleTimeS
      : undefined;

  const robot: RobotId =
    levelOrTemplate && 'robot' in levelOrTemplate ? levelOrTemplate.robot : 'b601dm';

  let safetyMargin: 'Pass' | 'Warn' | 'Fail' = 'Pass';
  if (result.collisionOccurred || result.torqueHoldOccurred || !result.success) {
    safetyMargin = 'Fail';
  } else if (
    config.speedScale > 0.5 ||
    config.keepoutActive === false ||
    (maxCycleTimeS !== undefined && cycleTimeS > maxCycleTimeS * 0.9)
  ) {
    safetyMargin = 'Warn';
  }

  const bom: BomLineItem[] = [];

  // 1. Robot
  if (robot === 'so-arm101') {
    bom.push({
      category: 'Robot',
      sku: 'SEEED-102110750',
      nameZh: 'SO-ARM101 桌面级学习机械臂 (STS3215 舵机)',
      nameEn: 'SO-ARM101 Desktop 6-DOF Manipulator (STS3215 Servos)',
      qty: 1,
      unitPriceRmb: 1999,
      unitPriceUsd: 280,
      required: true,
      reasonZh: '低成本桌面机械臂平台，适合轻量级抓取与算法教学验证',
      reasonEn: 'Cost-effective desktop arm platform for lightweight manipulation',
    });
  } else {
    bom.push({
      category: 'Robot',
      sku: 'SEEED-102110756',
      nameZh: 'reBot B601-DM 工业级直驱力控机械臂',
      nameEn: 'reBot B601-DM 6-DOF Industrial Direct-Drive Arm',
      qty: 1,
      unitPriceRmb: 12800,
      unitPriceUsd: 1780,
      required: true,
      reasonZh: '6自由度直驱工业级本体，集成重力补偿与碰撞保护，满足高频产线节拍',
      reasonEn: '6-DOF direct-drive industrial manipulator with gravity compensation & collision guard',
    });
  }

  // 2. End-Effector Tool Kit
  if (config.toolId === 'wide_cup_gripper') {
    bom.push({
      category: 'End-Effector',
      sku: 'SEEED-EE-WCG01',
      nameZh: '分体式环口托杯夹爪套件 (48mm 锥形纸杯防挤瘪限位版)',
      nameEn: 'Split-Ring Contoured Cup Holder Kit (48mm Cup w/ Crush-Stop)',
      qty: 1,
      unitPriceRmb: 680,
      unitPriceUsd: 95,
      required: true,
      reasonZh: '双半圆弧形环口 360° 抱托锥形杯身与隔热套下缘，内置机械硬限位防止纸杯挤瘪变形',
      reasonEn: '360° split-ring collar cradles tapered cup sleeve with mechanical travel stops to prevent crushing',
    });
  } else if (config.toolId === 'suction') {
    bom.push({
      category: 'End-Effector',
      sku: 'SEEED-EE-VAC01',
      nameZh: '工业级真空吸嘴套件含文丘里发生器与气电阀组',
      nameEn: 'Industrial Vacuum Suction Kit w/ Venturi Generator & Valve',
      qty: 1,
      unitPriceRmb: 850,
      unitPriceUsd: 120,
      required: true,
      reasonZh: '平整真空吸盘配合气动文丘里管，实现无损快速吸取 PCB 与薄片工件',
      reasonEn: 'Flat suction cup with Venturi vacuum generator for non-destructive PCB handling',
    });
  } else if (config.toolId === 'screwdriver') {
    bom.push({
      category: 'End-Effector',
      sku: 'SEEED-EE-SCR01',
      nameZh: '电动定扭数控螺丝刀末端模组 (M2-M4)',
      nameEn: 'Electric Torque-Controlled Screwdriver Module (M2-M4)',
      qty: 1,
      unitPriceRmb: 1450,
      unitPriceUsd: 200,
      required: true,
      reasonZh: '数控定扭矩旋转主轴，支持螺丝吸附与拧紧到位检测',
      reasonEn: 'Precision torque-controlled spindle for automated screw driving',
    });
  } else {
    bom.push({
      category: 'End-Effector',
      sku: 'SEEED-EE-PAR01',
      nameZh: '原厂基础二指平行爪套件',
      nameEn: 'Standard 2-Finger Parallel Jaw Gripper',
      qty: 1,
      unitPriceRmb: 350,
      unitPriceUsd: 50,
      required: true,
      reasonZh: '机械臂标配双指连动电动平行夹爪',
      reasonEn: 'Standard parallel 2-finger motorized jaw gripper',
    });
  }

  // 3. Vision & Compute: Seeed reCamera 2002w (SG2002) runs armd & vision onboard
  const visionPipe = resolveVisionPipeline(config);
  const needsVision =
    config.policyEnabled ||
    visionPipe.detector !== 'none' ||
    (levelOrTemplate &&
      (levelOrTemplate.id === 'level5_policy' ||
        levelOrTemplate.id === 'level4_inspection' ||
        levelOrTemplate.id === 'level2_vision'));
  if (robot !== 'so-arm101') {
    bom.push({
      category: 'Vision & Compute',
      sku: 'SEEED-102991896',
      nameZh: 'Seeed reCamera 2002w 端侧 AI 视觉与算力主控 (SG2002 1 TOPS, 含 B4 CAN 底板与腕部支架)',
      nameEn: 'Seeed reCamera 2002w Edge AI Vision & Compute Controller (SG2002 1 TOPS, w/ B4 CAN Board & Wrist Mount)',
      qty: 1,
      unitPriceRmb: 699,
      unitPriceUsd: 99,
      required: true,
      reasonZh: needsVision
        ? '单颗 SG2002 (RISC-V + 1 TOPS NPU, 62.9 MB ION) 一体运行 armd 50Hz CAN 电机控制、YOLO 视觉推理与 ONNX 闭环伺服，无需外接算力主机'
        : '单颗 SG2002 (RISC-V + 1 TOPS NPU) 一体承载 armd 50Hz CAN 实时轨迹控制守护进程、网页驾驶舱与腕部视觉监看，无需外接算力主机',
      reasonEn: needsVision
        ? 'Single SG2002 SoC (RISC-V + 1 TOPS NPU, 62.9 MB ION) runs armd 50Hz CAN control, YOLO vision, and ONNX servoing onboard — no external IPC/Jetson'
        : 'Single SG2002 SoC (RISC-V + 1 TOPS NPU) runs armd 50Hz CAN trajectory supervisor, web cockpit, and wrist monitoring onboard — no external host',
    });
  } else {
    bom.push({
      category: 'Vision & Compute',
      sku: 'SEEED-102991896',
      nameZh: 'Seeed reCamera 2002w 端侧 AI 视觉与算力主控 (SG2002 1 TOPS, 含腕部支架)',
      nameEn: 'Seeed reCamera 2002w Edge AI Vision & Compute Controller (SG2002 1 TOPS, w/ Wrist Mount)',
      qty: 1,
      unitPriceRmb: 699,
      unitPriceUsd: 99,
      required: true,
      reasonZh: '单颗 SG2002 (RISC-V + 1 TOPS NPU) 一体承载 armd 控制守护进程、腕部视觉定位与端侧脚本运行，无需外接算力主机',
      reasonEn: 'Single SG2002 SoC (RISC-V + 1 TOPS NPU) runs armd supervisor, wrist vision localization, and onboard scripts — no external host',
    });
  }

  // 4. Safety / Power Accessories
  if (robot !== 'so-arm101') {
    bom.push({
      category: 'Safety',
      sku: 'SEEED-SAFE-KIT01',
      nameZh: '工业急停断电保护模块与 24V 供电套件',
      nameEn: 'Industrial E-Stop Power Discharge Module & 24V Supply Kit',
      qty: 1,
      unitPriceRmb: 380,
      unitPriceUsd: 53,
      required: true,
      reasonZh: '物理安全急停与 24V 光耦隔离保护接口，保障产线人机协作与突发断电安全',
      reasonEn: 'Physical E-stop discharge module and 24V isolated safety IO interface',
    });
  } else {
    bom.push({
      category: 'Accessories',
      sku: 'SEEED-114993610',
      nameZh: '12V 5A 桌面电源适配器与桌面固定夹具套件',
      nameEn: '12V 5A Desktop Power Adapter & Table Clamp Kit',
      qty: 1,
      unitPriceRmb: 120,
      unitPriceUsd: 18,
      required: true,
      reasonZh: 'SO-ARM101 无硬件急停（仅软件停机），配备 12V 独立供电电源与桌面夹具以便随时断电保护',
      reasonEn: '12V DC supply and table clamp for SO-ARM101 (software stops only; keep power switch accessible)',
    });
  }

  const totalCostRmb = bom.reduce((acc, item) => acc + item.unitPriceRmb * item.qty, 0);
  const totalCostUsd = bom.reduce((acc, item) => acc + item.unitPriceUsd * item.qty, 0);

  const recommendations: Array<{ zh: string; en: string }> = [];

  if (result.collisionOccurred) {
    recommendations.push({
      zh: '发生碰撞停机！请检查工作区禁捕区配置或降低关节速度比例。',
      en: 'Collision stop triggered. Check workspace keepout boundaries or reduce speed scale.',
    });
  }
  if (result.torqueHoldOccurred) {
    recommendations.push({
      zh: '触发关节力矩自锁！建议放慢末端线速度或延长驻留时间以缓解瞬态冲击。',
      en: 'Torque hold triggered. Lower linear speed or increase dwell time to reduce dynamic shock.',
    });
  }
  if (result.code === 'NOT_HOLDING') {
    recommendations.push({
      zh: '工件滑脱或未成功抓取！请确认夹爪型号匹配（如针对纸杯选配环口托杯夹爪，针对PCB选配真空吸嘴）。',
      en: 'Workpiece slip or grasp missed. Verify end-effector tooling matches workpiece geometry.',
    });
  }
  if (result.code === 'WORKSPACE_VIOLATION') {
    recommendations.push({
      zh: '越界违规或触碰禁捕区！请调整抬升高度（Via Point Z）或校准路径点。',
      en: 'Keepout box or workspace violation. Increase viaPointZ or adjust trajectory waypoints.',
    });
  }
  if (result.code === 'FOLLOWING_ERROR') {
    recommendations.push({
      zh: '伺服跟踪失步！指令速度超出电机力矩极限，请将速度比例限制在 0.5 以下。',
      en: 'Servo following error. Commanded velocity exceeds torque limits; clamp speed scale <= 0.5.',
    });
  }
  if (result.success) {
    recommendations.push({
      zh: `节拍验证通过！单循环耗时 ${cycleTimeS.toFixed(2)}s，预估综合生产效率 ${uph} UPH。`,
      en: `Feasibility passed! Cycle time ${cycleTimeS.toFixed(2)}s, estimated throughput ${uph} UPH.`,
    });
  }
  if (uph < 30) {
    recommendations.push({
      zh: `生产节拍偏低（当前 UPH: ${uph} < 30）。在确保安全禁捕区与夹持稳固的前提下，可适当优化路径或提升速度比例。`,
      en: `Production throughput is low (${uph} UPH < 30). Consider trajectory optimization or moderate speed increase within safe keepout boundaries.`,
    });
  }
  if (config.sandboxWorkflow?.stationMode === 'skip_station') {
    recommendations.push({
      zh: '当前工作流已跳过过站作业 (skip_station)，请确认工艺是否允许直通放料。',
      en: 'Workflow bypasses middle station processing (skip_station); verify direct pick-to-place meets process requirements.',
    });
  }
  if (config.sandboxWorkflow?.routeMode === 'isolate_all') {
    recommendations.push({
      zh: '当前工作流处于全隔离模式 (isolate_all)，全部来料将分流至隔离/NG 料仓。',
      en: 'Workflow is in quarantine routing mode (isolate_all); all parts route to the quarantine / NG bin.',
    });
  }

  return {
    uph,
    cycleTimeS,
    safetyMargin,
    pass: result.success && safetyMargin !== 'Fail',
    recommendations,
    bom,
    totalCostRmb,
    totalCostUsd,
    disclaimer:
      'Estimated Reference Price (RMB/USD). Hardware prices exclude VAT and shipping. Actual quotation subject to local distributor & duty.',
    effectiveLinearMps,
  };
}
