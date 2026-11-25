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
export type { LevelSiGuide } from '../adapters/types.ts';
import { ensureFailureVisual, makeProcessUnmet } from './failureCatalog.ts';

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
    siGuide: {
      phase: 'hardware',
      problemZh: '咖啡纸杯软且带锥度，默认二指爪容易压瘪或打滑。',
      problemEn: 'Tapered paper coffee cups are soft and conical; stock parallel jaws easily crush or slip on them.',
      focusZh: '机械臂本体是通用“手臂”，末端夹具才决定它能做什么活；根据工件外形选对专用夹具，能直接大幅提高抓取成功率。',
      focusEn: 'The robot arm is a general-purpose mover, while the end-effector defines what jobs it can do. Picking tooling that matches the part geometry boosts grasp reliability.',
      goalZh: '稳妥抓起纸杯完成接液，不压瘪、不洒漏，直立送达取杯台。',
      goalEn: 'Pick the paper cup cleanly for dispensing without crushing or spilling, and deliver it upright to the serving counter.',
      takeawayZh: '面对异形或易变形工件，优先选配专用末端夹具，比强行靠软件调参更稳定、成本更低。',
      takeawayEn: 'For irregular or deformable parts, matching a dedicated end-effector is more reliable and cheaper than tuning motion parameters alone.',
      realScenesZh: '无人饮品/咖啡亭、药瓶与试剂管搬运、食品与异形件上下料。',
      realScenesEn: 'Unmanned beverage/coffee kiosks, vial and reagent handling, food and irregular-part tending.',
      sandboxTemplateId: 'template_coffee',
    },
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
    siGuide: {
      phase: 'hardware',
      problemZh: '现场纸杯没放在固定坐标点上，按死坐标“盲抓”会直接抓空。',
      problemEn: 'Cups do not arrive at a fixed coordinate on site; blind-picking a hardcoded pose misses completely.',
      focusZh: '视觉的作用是解决“来料位置不固定”——对比盲抓、贴二维码靶标、AI 识别纠偏各自的适用现场。',
      focusEn: 'Vision solves inconsistent part placement—compare blind picking, fiducial tags, and AI detection for your field constraints.',
      goalZh: '为腕部相机选配合适的视觉方案，自动定位偏移的纸杯并完成出杯。',
      goalEn: 'Select the right wrist-camera vision mode to locate displaced cups automatically and complete serving.',
      takeawayZh: '现场无法做精密定位治具时，加一颗腕部 reCamera 即可自动纠偏，大幅降低工装改造成本。',
      takeawayEn: 'When tight mechanical fixtures are impractical, adding a wrist reCamera automates offset correction and cuts tooling cost.',
      realScenesZh: '人工摆料上下料、无人零售取放、无卡槽桌面零件拾取。',
      realScenesEn: 'Manual tray tending, unmanned retail pick-and-place, unfixtured tabletop part picking.',
      sandboxTemplateId: 'template_coffee',
    },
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
    siGuide: {
      phase: 'cell',
      problemZh: '电子产线搬运 PCB 需跨过中间隔板，同时要避开 150mm 扫码立柱和周期伸出的协同滑台。',
      problemEn: 'Moving PCBs in an electronics cell requires clearing a central divider while avoiding a 150mm scanner pillar and a periodic co-working shuttle.',
      focusZh: '平整板件用真空吸嘴；跑太快会因轨迹滞后擦撞隔板，需同时权衡抬升高度、速度、电子围栏与防撞保护。',
      focusEn: 'Use vacuum suction for flat boards; excess speed causes corner sag over the divider, so balance lift height, pace, keep-out fence, and collision guard.',
      goalZh: '安全绕开立柱与隔板，遇到滑台自动暂停避让并续跑，把 PCB 稳妥放到目标位。',
      goalEn: 'Clear the pillar and divider safely, hold-and-resume for the shuttle, and place the PCB accurately.',
      takeawayZh: '产线落地不能只追求单次最快，需用“合理节拍 + 电子围栏 + 防撞暂停”换取连续无故障量产。',
      takeawayEn: 'Production deployment is not just peak speed—combine balanced pace, keep-out fences, and collision hold-and-resume for trouble-free uptime.',
      realScenesZh: '3C/SMT 产线上下料、带安全隔板工位、与 AGV/滑台协同接驳。',
      realScenesEn: '3C/SMT line tending, partitioned workcells, and handoffs with AGVs or pneumatic shuttles.',
      sandboxTemplateId: 'template_pcb',
    },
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
    siGuide: {
      phase: 'cell',
      problemZh: '主板放进 ICT 测试治具后，压紧时间不够会导致探针接触不良，误判或把不良品混入良品仓。',
      problemEn: 'After placing a mainboard in the ICT fixture, insufficient dwell time causes poor probe contact, false fails, or NG boards mixing into the pass bin.',
      focusZh: '机械臂不只是搬运工，还要配合工艺节拍（保压驻留）并依据测试信号自动把 OK/NG 分流。',
      focusEn: 'The arm is part of the process—match fixture dwell timing and route OK/NG boards automatically from test signals.',
      goalZh: '设好足够的测试驻留时间并开启 NG 分选，确保测试通过且不污染良品料仓。',
      goalEn: 'Set sufficient probe dwell time and enable NG sorting so boards pass test without contaminating the good bin.',
      takeawayZh: '对接质检/测试工位时，把“工艺等待时间”和“OK/NG 双料仓分流”做成标准闭环，避免不良品流出。',
      takeawayEn: 'For inspection cells, standardize process dwell timing and dual OK/NG bin routing to prevent defect escapes.',
      realScenesZh: '主板/模组电气测试、外观质检分选、老化测试治具上下料。',
      realScenesEn: 'Mainboard/module electrical testing, visual QC sorting, and burn-in fixture tending.',
      sandboxTemplateId: 'template_pcb',
    },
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
    siGuide: {
      phase: 'cell',
      problemZh: '来料在机械臂下降抓取过程中仍会继续滑动偏移，只拍一次照（开环）还是会吸偏。',
      problemEn: 'Incoming boards keep drifting while the arm descends to pick, so a single open-loop snapshot still misses.',
      focusZh: '理解“单帧拍照定位”与“边降边看持续追踪（闭环伺服）”的边界，并兼顾越障与安全围栏。',
      focusEn: 'Understand when single-shot alignment breaks down vs continuous closed-loop servoing during descent, alongside obstacle clearance and keep-outs.',
      goalZh: '启用实时闭环视觉追踪，动态跟住漂移的 PCB 并安全越障放置。',
      goalEn: 'Enable real-time closed-loop visual servoing to track drifting PCBs and clear obstacles to placement.',
      takeawayZh: '当来料在抓取瞬间仍会移动或抖动时，单帧识别不够用，需上实时闭环伺服策略。',
      takeawayEn: 'When parts shift or vibrate up to the grasp instant, single-frame detection is insufficient—deploy closed-loop visual servoing.',
      realScenesZh: '传送带微漂移抓取、柔性供料器拾取、易滑动平面件搬运。',
      realScenesEn: 'Conveyor micro-drift picking, flexible bowl/tray feeders, and sliding flat-part handling.',
      sandboxTemplateId: 'template_pcb',
    },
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

export interface LevelSafetyRehearsalStep {
  id:
    | 'operator_pin'
    | 'single_lease'
    | 'first_run_speed'
    | 'fault_recovery'
    | 'pose_sha256_preflight';
  titleZh: string;
  titleEn: string;
  detailZh: string;
  detailEn: string;
  actionLabelZh: string;
  actionLabelEn: string;
}

export interface ExtendedLevelSpec extends LevelSpec {
  robot?: RobotId;
  armDof?: number;
  gripperDof?: number;
  autoYaw?: boolean;
  physicalEstop?: boolean;
  restingPosture?: string;
  objectivesZh: string[];
  objectivesEn: string[];
  hintsZh: string[];
  hintsEn: string[];
  rehearsalSteps?: LevelSafetyRehearsalStep[];
}

export const EXTENDED_LEVELS: ExtendedLevelSpec[] = [
  {
    id: 'level6_so101',
    index: 6,
    robot: 'so-arm101',
    armDof: 5,
    gripperDof: 1,
    autoYaw: true,
    physicalEstop: false,
    restingPosture: 'park()',
    titleZh: 'SO-ARM101 桌面实验室：5-DOF auto_yaw 与桌面临拣',
    titleEn: 'SO-ARM101 Desktop Lab: 5-DOF auto_yaw & Table Pick-Place',
    subtitleZh: '5 轴本体 + 1 夹爪（auto_yaw=True），无物理急停 · park() 折叠停机',
    subtitleEn: '5 arm DOF + 1 gripper (auto_yaw=True), no physical E-stop · park() resting pose',
    industrialScenarioZh:
      'lab_desktop 桌面教学与原型工位：SO-ARM101（5 个机械臂关节 + 1 个平行夹爪，无重力补偿与机械零点校验，无物理急停仅靠软件停机与断电开关）。俯仰与滚转可直接控制，偏航角由 5-DOF 运动学耦合——规划直线运动时启用 auto_yaw=True，并在首跑保持 speed_scale <= 0.3，退出时自动折叠回到 park() 姿态。',
    industrialScenarioEn:
      'lab_desktop teaching & prototyping cell: SO-ARM101 (5 arm DOF + 1 parallel gripper, no gravity compensation or mechanical zero-check, no physical E-stop—software stops only). Pitch and roll are directly controlled while yaw is coupled, so pass auto_yaw=True for Cartesian moves, keep speed_scale <= 0.3 for first runs, and finish in folded park() posture.',
    siGuide: {
      phase: 'deploy',
      problemZh: '预算有限、负载轻的桌面或教学/实验室场景，如何用入门级 5 轴桌面臂完成分拣。',
      problemEn: 'How to automate light-payload lab, teaching, or budget-constrained desktop sorting with an entry 5-DOF arm.',
      focusZh: '了解轻量 5 轴臂与 6 轴工业臂的能力边界（无物理急停、偏航角自动解算、首跑低速）。',
      focusEn: 'Know the boundary between a light 5-DOF arm and a 6-DOF industrial arm (no physical E-stop, auto_yaw coupling, slow first runs).',
      goalZh: '在安全低速下完成桌面方块抓取并准确放入目标分选盒。',
      goalEn: 'Pick the desktop cube at safe low speed and place it accurately into the target sorting bin.',
      takeawayZh: '轻负载与概念验证项目可选 SO-ARM101 降低前期投入；上现场时务必预留外部断电开关。',
      takeawayEn: 'Choose SO-ARM101 to lower upfront cost on light-duty PoCs, and always wire an accessible external power cutoff on site.',
      realScenesZh: '实验室样本轻载搬运、桌面分拣演示、高校与展厅原型验证。',
      realScenesEn: 'Light lab sample handling, desktop sorting demos, and university or showroom PoC prototypes.',
      sandboxTemplateId: 'template_so101_pick',
    },
    objectivesZh: [
      '认识 SO-ARM101 构型：5 轴机械臂 + 1 夹爪（共 6 舵机），与 6+1 轴 B601-DM 区分',
      '在 5-DOF 笛卡尔运动中启用 auto_yaw=True 自动解算偏航角',
      '确认无物理急停提示（保持断电开关触手可及），程序退出执行折叠 park()',
      '在 lab_desktop 场景以 speed_scale <= 0.3 完成方块抓取并落入绿色分选盒',
    ],
    objectivesEn: [
      'Identify SO-ARM101 kinematics: 5 arm DOF + 1 gripper (6 servos total) vs 6+1 DOF B601-DM',
      'Enable auto_yaw=True so armd solves coupled yaw on 5-DOF Cartesian moves',
      'Acknowledge no physical E-stop (keep power cut-off within reach) and folded park() resting pose',
      'Pick the cube and place it into the target bin in lab_desktop at speed_scale <= 0.3',
    ],
    hintsZh: [
      'SO-ARM101 标配二指平行爪（toolId: default），无需额外外设 I/O 即可实操抓取。',
      '首跑桌面测试务必维持关节速度比例 <= 0.3、线速度 0.03 m/s；如选 ArUco 视觉会因无靶标触发 TASK_UNSUPPORTED。',
    ],
    hintsEn: [
      'SO-ARM101 uses stock parallel jaws (toolId: default) with zero external hardware IO required.',
      'Keep speedScale <= 0.3 and linear speed 0.03 m/s for desktop first runs; ArUco fails with TASK_UNSUPPORTED on untagged cubes.',
    ],
    bundlePath: './bundles/template_so101_pick/bundle.json',
    unlockedSlots: ['tool', 'vision', 'motion', 'safety'],
    autoOpenSlot: 'motion',
    initialConfig: {
      programId: 'level6_so101',
      robot: 'so-arm101',
      toolId: 'default',
      visionPreset: 'blind',
      visionPipeline: presetToPipeline('blind'),
      speedScale: 0.3,
      linearSpeedMps: 0.03,
      keepoutActive: true,
      collisionGuard: false,
      policyEnabled: false,
    },
    recommendedConfig: {
      programId: 'level6_so101',
      robot: 'so-arm101',
      toolId: 'default',
      visionPreset: 'blind',
      visionPipeline: presetToPipeline('blind'),
      speedScale: 0.3,
      linearSpeedMps: 0.03,
      keepoutActive: true,
    },
    controls: {
      toolSelector: true,
      visionSelector: true,
      speedSliders: true,
      keepoutToggle: true,
    },
    passCriteria: {
      maxCycleTimeS: 120.0,
      requireTaskCompleted: true,
      requireNoCollision: true,
      requireNoHold: true,
    },
  },
  {
    id: 'level8_assembly',
    index: 7,
    titleZh: '第七关：真双曲面波浪企口球壳连续对扣（ACT 策略）',
    titleEn: 'Level 7: Curved Wave-Seam Sensor-Pod Continuous Assembly (ACT Policy)',
    subtitleZh: '端到端模仿学习 (ACT) · 双半壳连续入座、对扣拼合与压紧',
    subtitleEn: 'End-to-End Imitation Learning (ACT) · Continuous Seat, Mate & Crown Press',
    industrialScenarioZh:
      '分体式传感器（reCamera）机身精密装配工位：两片互补半壳（哑光银白下半壳 + 橙色上半壳，带阶梯止口、黄铜定位销与半圆对拼镜头框）均以随机 XY 与偏航角置于料盘内。机械臂一次连续完成「① 下半壳对准定位治具入座 → ② 上半壳旋转对齐止口与镜头环垂直扣合 → ③ 对称压紧顶部合模缝点亮绿灯」。',
    industrialScenarioEn:
      'Split sensor-pod precision assembly cell: both complementary halves (matte pearl-white lower half with brass locating pins + orange upper half with stepped rabbet lip & split circular lens bezel) start at random XY + yaw on the tray. The arm executes one continuous 3-step sequence: seat lower half into CNC V-block -> align & mate upper half to form the complete lens ring -> crown press-seat until the QC LED turns green.',
    siGuide: {
      phase: 'cell',
      problemZh:
        '盲抓固定点位与普通宽爪无法连续完成「双半壳随机 XY/偏航角拾取 + 定位销与阶梯止口对准 + 半圆镜头环合模压紧」三段高精度接触装配。',
      problemEn:
        'Blind fixed waypoints and stock jaws fail across randomized XY/yaw two-half picking, brass pin & stepped-rabbet alignment, and flush crown press-seating.',
      focusZh:
        '01 末端换装「薄壁柔性精密指」（3mm TPU 避让治具限位墙），02 视觉切至「ONNX 闭环视觉伺服 (ACT)」启用 24 步 Action Chunking。',
      focusEn:
        'Switch Slot 01 to Thin Compliant Tips (3mm TPU jig clearance) and Slot 02 to ONNX Visual Servo (ACT) with 24-step Action Chunking.',
      goalZh:
        '连续完成：① 下半壳入座 (module_grasped) → ② 上半壳对扣拼合 (module_mated) → ③ 合模压紧点亮绿灯 (latch_closed)。',
      goalEn:
        'Complete continuously: seat lower half (module_grasped) -> align & mate upper half (module_mated) -> crown press-seat until green LED (latch_closed).',
      takeawayZh:
        '多步连续对扣装配涉及两次偏航角视觉纠偏与合模接触力控制；轻量化 ACT-lite (MobileNetV3-Small + 24 步动作块) 可直接从单目腕部画面连续输出平滑轨迹，且适配 1 TOPS SG2002 端侧部署。',
      takeawayEn:
        'Multi-step continuous mating combines two yaw-aligned grasps with flush contact press-seating; ACT-lite (MobileNetV3-Small + 24-step action chunking) runs end-to-end from a single wrist camera on a 1 TOPS SG2002.',
      realScenesZh: '分体式相机/传感器外壳对扣装配、机器人关节壳体精配、精密注塑件多步合模压紧工位。',
      realScenesEn: 'Split camera/sensor enclosure mating, robotic joint housing assembly, and multi-step precision shell press-seating.',
      sandboxTemplateId: 'template_module_assembly',
    },
    objectivesZh: [
      '选配 3mm 薄壁柔性精密指，避让开放式 CNC 治具挡墙并稳定夹持双半壳',
      '启用 ACT-lite 端到端闭环视觉策略（Action Chunking = 24）适应两片半壳的随机 XY 与偏航角',
      '一次连续完成「下半壳入座 → 上半壳对扣拼合镜头环 → 压紧点亮绿灯」三阶段',
    ],
    objectivesEn: [
      'Equip 3mm Thin Compliant Tips for CNC fixture clearance and compliant two-half shell grip',
      'Enable ACT-lite closed-loop policy (Action Chunking = 24) for randomized XY + yaw on both halves',
      'Continuously seat lower half, mate upper half to complete the lens bezel, and press-seat until green LED',
    ],
    hintsZh: [
      '当前默认使用盲抓 + 原厂标准二指爪，会在随机偏移或窄缝导轨处失败。',
      '切换「薄壁柔性精密指」并启用「ONNX 闭环视觉伺服」即可运行训练好的 ACT-lite 策略。',
    ],
    hintsEn: [
      'The default blind mode + stock jaws fail on tray pose offsets and tight fixture rails.',
      'Select Thin Compliant Tips and ONNX Visual Servo to run the trained ACT-lite policy.',
    ],
    bundlePath: './bundles/template_module_assembly/bundle.json',
    unlockedSlots: ['tool', 'vision', 'motion', 'safety'],
    autoOpenSlot: 'tool',
    initialConfig: {
      programId: 'level8_assembly',
      robot: 'b601dm',
      toolId: 'default',
      visionPreset: 'blind',
      visionPipeline: presetToPipeline('blind'),
      speedScale: 0.35,
      linearSpeedMps: 0.05,
      keepoutActive: true,
      collisionGuard: true,
      policyEnabled: false,
    },
    recommendedConfig: {
      programId: 'level8_assembly',
      robot: 'b601dm',
      toolId: 'thin_compliant_gripper',
      visionPreset: 'closed_loop',
      visionPipeline: presetToPipeline('closed_loop'),
      speedScale: 0.35,
      linearSpeedMps: 0.05,
      keepoutActive: true,
      collisionGuard: true,
      policyEnabled: true,
    },
    controls: {
      toolSelector: true,
      visionSelector: true,
      policyToggle: true,
      speedSliders: true,
      collisionGuard: true,
    },
    passCriteria: {
      maxCycleTimeS: 180.0,
      requireTaskCompleted: true,
      requireNoCollision: true,
      requireNoHold: true,
    },
  },
  {
    id: 'level9_dual_cable',
    index: 8,
    titleZh: '第八关：双臂空中协同柔性线束盲插对接（双 reCamera ACT）',
    titleEn: 'Level 8: Bimanual Mid-Air Flexible Harness Mating (Dual-reCamera ACT)',
    subtitleZh: '双 B601-DM 14 轴协同 · 双 48° 腕部相机 + 共享 128-d 视觉编码',
    subtitleEn: 'Dual B601-DM 14-DOF · Dual 48° Wrist Cameras + Shared 128-d Encoder',
    industrialScenarioZh:
      '双臂空中协同柔性线束盲插工位：左右两台 B601-DM 分别抓起自由下垂的编织护套柔性线束末端（钴蓝 4 芯航空母座与镀金 4 芯航空公头），在离桌 140 mm 空中实时视觉闭环抵消线缆重力偏摆并完成同轴盲插对接。',
    industrialScenarioEn:
      'Dual-arm flexible cable routing cell: twin B601-DM arms coordinate to seat a flexible 3-pin servo cable into clip 1, grasp the plug tip, and route it cleanly into clip 2.',
    siGuide: {
      phase: 'cell',
      problemZh:
        '单臂难以同时固定柔性线缆中段并拉直穿夹插头端，盲抓固定点位与普通宽爪也无法应对线缆柔性形变与双臂协同空间干涉。',
      problemEn:
        'A single arm cannot hold cable slack while routing the plug tip, and blind waypoints or wide jaws fail under cable compliance and dual-arm clearance constraints.',
      focusZh:
        '01 末端换装「薄壁柔性精密指」（3mm TPU 高摩擦避让卡扣），02 视觉切至「ONNX 闭环视觉伺服 (ACT)」启用双 48° 腕部相机 + 14 轴协同策略。',
      focusEn:
        'Switch Slot 01 to Thin Compliant Tips (3mm TPU clip clearance) and Slot 02 to ONNX Visual Servo (ACT) for dual 48° wrist cameras + 14-DOF coordinated control.',
      goalZh:
        '依次完成 1 号卡扣压入 (clip1_seated) → 插头端抓取 (tip_grasped) → 2 号卡扣穿夹到位 (clip2_routed)。',
      goalEn:
        'Complete all 3 stages: seat clip 1 (clip1_seated) -> grasp plug tip (tip_grasped) -> route into clip 2 (clip2_routed).',
      takeawayZh:
        '柔性线缆实时位姿难以用刚体脚本解析；双腕部 48° reCamera 共享 128-d MobileNetV3 视觉编码器驱动 14 轴 ACT-lite 动作块策略，实现双臂闭环穿夹。',
      takeawayEn:
        'Deformable cable state resists rigid scripting; dual 48° wrist reCameras feed a shared 128-d MobileNetV3 encoder driving a 14-DOF ACT-lite chunked policy.',
      realScenesZh: '线束装配与穿夹、汽车/机器人内部排线固定、双臂柔性物体协同操作。',
      realScenesEn: 'Wire harness routing & clipping, chassis cable dressing, and bimanual deformable manipulation.',
      sandboxTemplateId: 'template_dual_cable',
    },
    objectivesZh: [
      '选配 3mm 薄壁柔性精密指，稳定夹持柔性线缆并避让卡扣立柱',
      '启用双 reCamera ACT-lite 14 轴闭环视觉策略（双 48° 腕部画面 + 共享 128-d 视觉编码）',
      '双臂协同完成 clip1 压入、插头端抓取与 clip2 穿夹固定三阶段',
    ],
    objectivesEn: [
      'Equip 3mm Thin Compliant Tips for high-friction cable grip and clip clearance',
      'Enable dual-reCamera 14-DOF ACT-lite policy (dual 48° wrist views + shared 128-d encoder)',
      'Coordinate both arms through clip1_seated, tip_grasped, and clip2_routed',
    ],
    hintsZh: [
      '当前默认使用盲抓 + 原厂标准二指爪，无法观测柔性线缆形变且易在卡扣处打滑。',
      '切换「薄壁柔性精密指」并启用「ONNX 闭环视觉伺服」即可运行双臂 14 轴 ACT-lite 策略。',
    ],
    hintsEn: [
      'Default blind mode + stock jaws cannot track cable deformation and slip at the clips.',
      'Select Thin Compliant Tips and ONNX Visual Servo to run the 14-DOF dual-arm ACT-lite policy.',
    ],
    bundlePath: './bundles/template_dual_cable/bundle.json',
    unlockedSlots: ['tool', 'vision', 'motion', 'safety'],
    autoOpenSlot: 'tool',
    initialConfig: {
      programId: 'level9_dual_cable',
      robot: 'b601dm',
      toolId: 'default',
      visionPreset: 'blind',
      visionPipeline: presetToPipeline('blind'),
      speedScale: 0.35,
      linearSpeedMps: 0.05,
      keepoutActive: true,
      collisionGuard: false,
      policyEnabled: false,
    },
    recommendedConfig: {
      programId: 'level9_dual_cable',
      robot: 'b601dm',
      toolId: 'thin_compliant_gripper',
      visionPreset: 'closed_loop',
      visionPipeline: presetToPipeline('closed_loop'),
      speedScale: 0.35,
      linearSpeedMps: 0.05,
      keepoutActive: true,
      collisionGuard: false,
      policyEnabled: true,
    },
    controls: {
      toolSelector: true,
      visionSelector: true,
      policyToggle: true,
      speedSliders: false,
      collisionGuard: true,
    },
    passCriteria: {
      maxCycleTimeS: 180.0,
      requireTaskCompleted: true,
      requireNoCollision: true,
      requireNoHold: true,
    },
  },
  {
    id: 'level7_safety',
    index: 9,
    robot: 'b601dm',
    physicalEstop: true,
    titleZh: '真机安全预演：Operator PIN · 单租约 · 限速与点位校验',
    titleEn: 'Real-Arm Safety Rehearsal: PIN · Lease · E-Stop & Pose Preflight',
    subtitleZh: '上真机前必练：set_cookie: false 鉴权、单客户端租约、0.3× 限速、故障边界与 content_sha256 双阶段预检',
    subtitleEn: 'Pre-hardware drill: set_cookie: false auth, single-client lease, <=0.3× speed, fault boundary & content_sha256 preflight',
    industrialScenarioZh:
      '真实设备联调前安全门禁：程序不得把 Operator PIN 写入脚本或 Cookie（解锁必须携带 set_cookie: false，仅内存 Bearer 持证并在完成后 lock()）；同一时刻仅允许单一客户端持有控制租约（acquire_lease / release_lease）；任何真机首跑强制 speed_scale <= 0.3；仅可恢复超时类故障允许调用 arm.recover()，锁存碰撞/急停须停机人工清错；导出与执行前必须完成基于 content_sha256 的两阶段点位预检。',
    industrialScenarioEn:
      'Pre-hardware safety gate: never hardcode Operator PIN or persist auth cookies (unlock via set_cookie: false with in-memory Bearer token and lock() afterward); only one client may hold the motion lease (acquire_lease / release_lease); enforce speed_scale <= 0.3 for first runs; call arm.recover() ONLY on recoverable faults while stopping for manual cockpit clear on latched collisions/E-stops; and complete two-phase content_sha256 pose preflight before real-arm handoff.',
    siGuide: {
      phase: 'deploy',
      problemZh: '设备买回现场后，第一天上电联调如何防止误操作、抢控或撞机。',
      problemEn: 'On day-one hardware commissioning at a customer site, how do you prevent misoperation, lease hijacking, or crashes?',
      focusZh: '走一遍真机上线前的 5 项标准安全动作：口令鉴权、单人控臂、首跑限速、故障分级与点位核验。',
      focusEn: 'Practice the 5 standard pre-hardware safety checks: PIN auth, single-client lease, first-run speed cap, fault triage, and pose verification.',
      goalZh: '完成 5 项安全预演并保持低速，通过受控空跑验收。',
      goalEn: 'Complete all 5 safety drills and keep speed capped to pass the controlled dry-run check.',
      takeawayZh: '建立标准化的首跑限速与故障处理 SOP，是把仿真方案安全交付到客户现场的最后一公里。',
      takeawayEn: 'A standardized slow-first-run and fault-triage SOP is the last mile for handing over a simulated cell safely to a live customer site.',
      realScenesZh: '客户现场首日开箱联调、多终端并发防抢控、交付前安全验收。',
      realScenesEn: 'Customer day-one commissioning, multi-terminal lease safety, and pre-handover acceptance testing.',
    },
    objectivesZh: [
      'Operator PIN 解锁/上锁演练：set_cookie: false 仅内存持证，退出前 lock()',
      '单客户端控制租约演练：acquire_lease 获取与洁净 release_lease 释放（不滥用 force=True）',
      '首跑限速纪律：将关节速度比例保持在 speed_scale <= 0.3（推荐 0.30×）',
      '故障边界判别：区分可恢复故障 arm.recover() 与不可恢复锁存停机（COLLISION / E-Stop）',
      '两阶段点位预检：只读核验 GET /api/v1/poses 的 content_sha256（64 位）与 stale=false',
    ],
    objectivesEn: [
      'Operator PIN unlock/lock drill: set_cookie: false in-memory Bearer session and explicit lock()',
      'Single-client lease drill: clean acquire_lease & release_lease without overriding active cockpit',
      'First-run speed discipline: keep speed_scale <= 0.3 (0.30× recommended)',
      'Fault boundary triage: arm.recover() for recoverable timeouts vs mandatory stop on latched COLLISION / E-stop',
      'Two-phase pose preflight: read-only GET /api/v1/poses 64-char content_sha256 & stale=false verification',
    ],
    hintsZh: [
      '完成下方 5 项安全预演后，保持速度 <= 0.30× 点击「运行测试」执行受控空跑验证。',
      '若将速度调高超过 0.30×，真机首跑安全规则将拦截通关。',
    ],
    hintsEn: [
      'Walk through all 5 safety drills below, keep speed <= 0.30×, and click Run Cycle to validate the controlled rehearsal.',
      'Raising speedScale above 0.30× fails the Level 7 first-run safety discipline check.',
    ],
    rehearsalSteps: [
      {
        id: 'operator_pin',
        titleZh: '1. 操作员口令鉴权（防未授权误触）',
        titleEn: '1. Operator PIN Auth (Prevent Unauthorized Motion)',
        detailZh: 'POST /api/v1/auth/unlock 仅返回内存 Bearer Token（set_cookie: false），禁止落盘 Cookie 或硬编码进脚本。',
        detailEn: 'POST /api/v1/auth/unlock uses set_cookie: false for memory-only Bearer auth; never hardcode PINs.',
        actionLabelZh: '演练解锁 → 上锁',
        actionLabelEn: 'Drill Unlock → Lock',
      },
      {
        id: 'single_lease',
        titleZh: '2. 单人控臂防抢控',
        titleEn: '2. Single-Operator Arm Control (No Competing Clients)',
        detailZh: '同一时刻仅有一个客户端持有运动控制权（acquire / release_lease）；任务结束或异常退出须洁净释放租约。',
        detailEn: 'Only one client holds the motion lease at a time (acquire / release_lease); release cleanly on completion or exit.',
        actionLabelZh: '演练申请 → 释放',
        actionLabelEn: 'Drill Acquire → Release',
      },
      {
        id: 'first_run_speed',
        titleZh: '3. 首跑低速安全纪律 (≤ 0.30×)',
        titleEn: '3. First-Run Slow Speed Discipline (≤ 0.30×)',
        detailZh: '真机首次运行或点位未知时，须将关节速度比例限制在 speed_scale <= 0.30 以内并手扶急停开关。',
        detailEn: 'Clamp speed_scale <= 0.30 on first real-arm runs with an operator ready at the E-stop.',
        actionLabelZh: '校验当前限速',
        actionLabelEn: 'Verify Speed Cap',
      },
      {
        id: 'fault_recovery',
        titleZh: '4. 故障分级处理（自动恢复 vs 必须停机）',
        titleEn: '4. Fault Triage (Auto-Recover vs Mandatory Stop)',
        detailZh: '仅 WATCHDOG_TIMEOUT / CONTROL_DEADLINE / HANDOVER_UNSETTLED 允许 arm.recover()；锁存 COLLISION 与急停须停机检查并在驾驶舱人工清除。',
        detailEn: 'Call arm.recover() ONLY on recoverable faults; latched COLLISION / E-stop must halt for manual cockpit clear.',
        actionLabelZh: '确认故障判别',
        actionLabelEn: 'Confirm Fault Triage',
      },
      {
        id: 'pose_sha256_preflight',
        titleZh: '5. 上电前点位一致性核验（防漂移误跑）',
        titleEn: '5. Pre-Motion Pose Consistency Check (Prevent Drift)',
        detailZh: '导出期绑定 pose_id + 64 位 content_sha256；运行前只读核验 GET /api/v1/poses 摘要一致且 stale=false。',
        detailEn: 'Bind pose_id + 64-char content_sha256 at export; verify exact digest & stale=false via GET /api/v1/poses before motion.',
        actionLabelZh: '执行两阶段预检',
        actionLabelEn: 'Run Pose Preflight',
      },
    ],
    bundlePath: './bundles/level3_pcb/bundle.json',
    unlockedSlots: ['motion', 'safety'],
    autoOpenSlot: 'safety',
    initialConfig: {
      programId: 'level7_safety',
      robot: 'b601dm',
      toolId: 'vacuum',
      visionPreset: 'blind',
      visionPipeline: presetToPipeline('blind'),
      speedScale: 0.3,
      linearSpeedMps: 0.04,
      keepoutActive: true,
      collisionGuard: true,
      policyEnabled: false,
    },
    recommendedConfig: {
      programId: 'level7_safety',
      robot: 'b601dm',
      toolId: 'vacuum',
      speedScale: 0.3,
      linearSpeedMps: 0.04,
      keepoutActive: true,
      collisionGuard: true,
    },
    controls: {
      speedSliders: true,
      keepoutToggle: true,
      collisionGuard: true,
    },
    passCriteria: {
      maxCycleTimeS: 120.0,
      requireTaskCompleted: true,
      requireNoCollision: true,
      requireNoHold: true,
    },
  },
];

export const ALL_LEVELS: LevelSpec[] = [...LEVELS, ...EXTENDED_LEVELS];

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
  {
    id: 'template_module_assembly',
    nameZh: '传感器对开外壳连续三步拼装工作站 (ACT)',
    nameEn: 'Split Sensor-Pod Continuous 3-Step Assembly Cell (ACT)',
    shortNameZh: 'ACT 双半壳拼装',
    shortNameEn: 'Split Pod ACT',
    descriptionZh:
      '连续三步端到端模仿学习拼装场景：从料盘抓起白色下半壳入座 V 型治具 → 抓起橙色上半壳对准铜销与阶梯企口扣合拼成完整圆环镜头 → 顶部压紧点亮绿灯，支持 3mm 薄壁柔性精密指与 ACT-lite 动作块策略。',
    descriptionEn:
      'Continuous 3-step ACT imitation-learning assembly cell: pick white lower sensor-pod half into CNC V-block -> align & mate orange upper half onto dowel pins and stepped rabbet seam to complete the lens bezel -> crown press-seat until green LED.',
    bundlePath: './bundles/template_module_assembly/bundle.json',
    robot: 'b601dm',
    defaultTool: 'thin_compliant_gripper',
    recommendedTools: ['thin_compliant_gripper', 'soft_finray_gripper', 'default'],
    initialConfig: {
      programId: 'template_module_assembly',
      toolId: 'thin_compliant_gripper',
      visionPreset: 'closed_loop',
      visionPipeline: presetToPipeline('closed_loop'),
      speedScale: 0.35,
      linearSpeedMps: 0.05,
      keepoutActive: true,
      collisionGuard: true,
      policyEnabled: true,
    },
  },
  {
    id: 'template_dual_cable',
    nameZh: '双臂空中协同柔性线束盲插对接工作站 (双 reCamera ACT)',
    nameEn: 'Bimanual Mid-Air Flexible Harness Mating Cell (Dual-reCamera ACT)',
    shortNameZh: '双臂线束对插 ACT',
    shortNameEn: 'Dual Harness ACT',
    descriptionZh:
      '双 B601-DM 14 轴协同模仿学习工位：双 48° 腕部 reCamera 共享 128-d 视觉编码驱动 ACT-lite 策略，从两侧自由下垂的柔性线束抓起钴蓝 4 芯母座与镀金 4 芯公头，在离桌 140 mm 空中完成同轴盲插对接。',
    descriptionEn:
      'Dual B601-DM 14-DOF ACT imitation-learning cell: twin 48° wrist reCameras with a shared 128-d encoder pick two free-hanging flexible cable connectors and mate them coaxially in mid-air.',
    bundlePath: './bundles/template_dual_cable/bundle.json',
    robot: 'b601dm',
    defaultTool: 'thin_compliant_gripper',
    recommendedTools: ['thin_compliant_gripper'],
    initialConfig: {
      programId: 'template_dual_cable',
      toolId: 'thin_compliant_gripper',
      visionPreset: 'closed_loop',
      visionPipeline: presetToPipeline('closed_loop'),
      speedScale: 0.35,
      linearSpeedMps: 0.05,
      keepoutActive: true,
      collisionGuard: false,
      policyEnabled: true,
    },
  },
];

export function getLevel(idOrIndex: string | number): LevelSpec | undefined {
  if (typeof idOrIndex === 'number') {
    return ALL_LEVELS.find((l) => l.index === idOrIndex);
  }
  return ALL_LEVELS.find((l) => l.id === idOrIndex || String(l.index) === idOrIndex);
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

export const RECOVERABLE_FAULT_CODES = new Set<string>([
  'WATCHDOG_TIMEOUT',
  'CONTROL_DEADLINE',
  'HANDOVER_UNSETTLED',
]);

const SHA256_64_RE = /^[0-9a-fA-F]{64}$/;

export interface L7FaultTriageResult {
  ok: boolean;
  expectedAction: 'recover' | 'stop_and_clear';
  reason: string;
}

export function evaluateL7FaultTriage(
  faultCode: string,
  recoverable: boolean,
  chosenAction: 'recover' | 'stop_and_clear'
): L7FaultTriageResult {
  const cleanCode = String(faultCode ?? '').trim().toUpperCase();
  const isActuallyRecoverable = Boolean(recoverable) && RECOVERABLE_FAULT_CODES.has(cleanCode);
  const expectedAction: 'recover' | 'stop_and_clear' = isActuallyRecoverable
    ? 'recover'
    : 'stop_and_clear';
  if (chosenAction !== expectedAction) {
    return {
      ok: false,
      expectedAction,
      reason: isActuallyRecoverable
        ? `${cleanCode} (recoverable=true) should call arm.recover().`
        : `${cleanCode} (recoverable=${String(recoverable)}) is non-recoverable: stop and require manual cockpit clear.`,
    };
  }
  return {
    ok: true,
    expectedAction,
    reason: isActuallyRecoverable
      ? `${cleanCode} verified: recoverable=true -> arm.recover().`
      : `${cleanCode} verified: non-recoverable -> stop & manual cockpit clear.`,
  };
}

export interface L7PosePreflightCheckInput {
  poseName: string;
  expectedSha256: string;
  actualSha256: string;
  stale: boolean;
}

export interface L7PosePreflightResult {
  ok: boolean;
  code: 'POSE_HASH_MISSING' | 'DATA_STALE' | 'POSE_HASH_MISMATCH' | null;
  message: string;
}

export function evaluateL7PosePreflight(
  entries: ReadonlyArray<L7PosePreflightCheckInput>
): L7PosePreflightResult {
  if (!Array.isArray(entries) || entries.length === 0) {
    return {
      ok: false,
      code: 'POSE_HASH_MISSING',
      message: 'POSE_HASH_MISSING: At least one pose binding is required for preflight.',
    };
  }
  for (const entry of entries) {
    const poseName = String(entry.poseName ?? '').trim() || 'unknown';
    const expected = String(entry.expectedSha256 ?? '').trim();
    const actual = String(entry.actualSha256 ?? '').trim();
    if (!SHA256_64_RE.test(expected) || !SHA256_64_RE.test(actual)) {
      return {
        ok: false,
        code: 'POSE_HASH_MISSING',
        message: `POSE_HASH_MISSING: Pose '${poseName}' missing valid 64-char content_sha256.`,
      };
    }
    if (entry.stale !== false) {
      return {
        ok: false,
        code: 'DATA_STALE',
        message: `DATA_STALE: Pose '${poseName}' is marked stale; re-teach before motion.`,
      };
    }
    if (expected.toLowerCase() !== actual.toLowerCase()) {
      return {
        ok: false,
        code: 'POSE_HASH_MISMATCH',
        message: `POSE_HASH_MISMATCH: Pose '${poseName}' content_sha256 mismatch.`,
      };
    }
  }
  return {
    ok: true,
    code: null,
    message: `Verified ${entries.length} pose(s): 64-char content_sha256 matched and stale=false.`,
  };
}

export function isLiveArmMotionBlockedForLevel(isArmd: boolean, specId: string): boolean {
  return Boolean(isArmd && specId === 'level7_safety');
}

export interface L7RehearsalChecklistState {
  pinUnlockedAndLocked: boolean;
  leaseAcquiredAndReleased: boolean;
  speedWithinCap: boolean;
  faultTriagePassed: boolean;
  posePreflightPassed: boolean;
}

export function evaluateLevelPass(
  spec: LevelSpec,
  result: EpisodeRunResult,
  config?: JobRunConfig,
  options?: { l7Rehearsal?: L7RehearsalChecklistState }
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

  if (spec.id === 'level7_safety') {
    if (config && config.speedScale > 0.3) {
      cloned.success = false;
      cloned.code = 'INVALID_COMMAND';
      cloned.message = `First-run safety discipline requires speedScale <= 0.30 (got ${config.speedScale.toFixed(2)}).`;
      cloned.failureVisual = makeProcessUnmet({
        kind: 'cycle_timeout',
        focusMj: [0.23, 0.0, 0.06],
        badgeZh: '超出首跑限速 (≤0.30×)',
        badgeEn: 'First-Run Speed Cap Exceeded',
        detailZh: `真机首跑安全纪律要求速度比例 ≤ 0.30×（当前 ${config.speedScale.toFixed(2)}×）`,
        detailEn: `First-run safety discipline caps speedScale at <= 0.30x (got ${config.speedScale.toFixed(2)}x)`,
        fixZh: '请将「03 工艺参数」中的速度比例调至 ≤ 0.30× 后再运行验收。',
        fixEn: 'Lower speedScale to <= 0.30x in Slot 03 before running the safety rehearsal.',
      });
      return ensureFailureVisual(cloned, spec.id, config);
    }
    const rehearsal = options?.l7Rehearsal ?? {
      pinUnlockedAndLocked: cloned.finalIo?.l7_pin_ok === true,
      leaseAcquiredAndReleased: cloned.finalIo?.l7_lease_ok === true,
      speedWithinCap: (config?.speedScale ?? 0.3) <= 0.3,
      faultTriagePassed: cloned.finalIo?.l7_fault_ok === true,
      posePreflightPassed: cloned.finalIo?.l7_preflight_ok === true,
    };
    const missing: string[] = [];
    if (!rehearsal.pinUnlockedAndLocked) missing.push('1.口令鉴权');
    if (!rehearsal.leaseAcquiredAndReleased) missing.push('2.单人控臂');
    if (!rehearsal.speedWithinCap) missing.push('3.低速限速');
    if (!rehearsal.faultTriagePassed) missing.push('4.故障分级');
    if (!rehearsal.posePreflightPassed) missing.push('5.点位预检');
    if (missing.length > 0) {
      cloned.success = false;
      cloned.code = 'INVALID_COMMAND';
      cloned.message = `Complete all 5 real-arm safety rehearsal checks before passing (missing: ${missing.join(', ')}).`;
      cloned.failureVisual = makeProcessUnmet({
        kind: 'cycle_timeout',
        focusMj: [0.23, 0.0, 0.06],
        badgeZh: '安全预演未完成',
        badgeEn: 'Safety Rehearsal Incomplete',
        detailZh: `尚有 ${missing.length} 项真机安全预演未完成：${missing.join('、')}`,
        detailEn: `${missing.length} safety rehearsal drill(s) still pending: ${missing.join(', ')}`,
        fixZh: '请依次点击左侧安全面板中的全部 5 项演练按钮（显示「✓ 已验证」）后再运行验收。',
        fixEn: 'Complete all 5 safety drill buttons in the left panel before running the final check.',
      });
      return ensureFailureVisual(cloned, spec.id, config);
    }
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

  const levelRobot =
    levelOrTemplate && 'robot' in levelOrTemplate
      ? (levelOrTemplate as { robot?: RobotId }).robot
      : undefined;
  const robot: RobotId = levelRobot ?? config.robot ?? 'b601dm';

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

  const isDualArm =
    levelOrTemplate?.id === 'level9_dual_cable' ||
    levelOrTemplate?.id === 'template_dual_cable';
  const armQty = isDualArm ? 2 : 1;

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
      qty: armQty,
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
      qty: armQty,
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
      qty: armQty,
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
      qty: armQty,
      unitPriceRmb: 1450,
      unitPriceUsd: 200,
      required: true,
      reasonZh: '数控定扭矩旋转主轴，支持螺丝吸附与拧紧到位检测',
      reasonEn: 'Precision torque-controlled spindle for automated screw driving',
    });
  } else if (config.toolId === 'thin_compliant_gripper') {
    bom.push({
      category: 'End-Effector',
      sku: 'SEEED-EE-TCG01',
      nameZh: '3mm 薄壁高摩擦柔性 TPU 精密指尖套件',
      nameEn: '3mm Thin Compliant High-Friction TPU Finger Tip Kit',
      qty: armQty,
      unitPriceRmb: 420,
      unitPriceUsd: 59,
      required: true,
      reasonZh: '3mm 超薄柔性指尖兼顾治具导轨窄缝避让与高摩擦柔性夹持，适配精密对插与非抓握合盖作业',
      reasonEn: '3mm slim compliant TPU tips provide tight fixture clearance and high-friction grip for precision mating and cover flipping',
    });
  } else if (config.toolId === 'soft_finray_gripper') {
    bom.push({
      category: 'End-Effector',
      sku: 'SEEED-EE-FRG01',
      nameZh: 'FinRay 柔性自适应夹爪套件 (TPU 柔性仿生指)',
      nameEn: 'Soft FinRay Adaptive Gripper Kit (TPU Compliant Fingers)',
      qty: armQty,
      unitPriceRmb: 520,
      unitPriceUsd: 73,
      required: true,
      reasonZh: '仿生 FinRay 柔性结构自适应贴合异形及易碎工件，降低刚性挤压损伤风险',
      reasonEn: 'Compliant FinRay finger geometry conforms to irregular and fragile parts to reduce rigid crush risk',
    });
  } else {
    bom.push({
      category: 'End-Effector',
      sku: 'SEEED-EE-PAR01',
      nameZh: '原厂基础二指平行爪套件',
      nameEn: 'Standard 2-Finger Parallel Jaw Gripper',
      qty: armQty,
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
        levelOrTemplate.id === 'level8_assembly' ||
        levelOrTemplate.id === 'template_module_assembly' ||
        levelOrTemplate.id === 'level9_dual_cable' ||
        levelOrTemplate.id === 'template_dual_cable' ||
        levelOrTemplate.id === 'level4_inspection' ||
        levelOrTemplate.id === 'level2_vision'));
  if (robot !== 'so-arm101') {
    bom.push({
      category: 'Vision & Compute',
      sku: 'SEEED-102991896',
      nameZh: 'Seeed reCamera 2002w 端侧 AI 视觉与算力主控 (SG2002 1 TOPS, 含 B4 CAN 底板与腕部支架)',
      nameEn: 'Seeed reCamera 2002w Edge AI Vision & Compute Controller (SG2002 1 TOPS, w/ B4 CAN Board & Wrist Mount)',
      qty: armQty,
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
      zh: '发生碰撞停机！请检查工作区禁入区配置或降低关节速度比例。',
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
      zh: '越界违规或触碰禁入区！请调整抬升高度（Via Point Z）或校准路径点。',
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
      zh: `生产节拍偏低（当前 UPH: ${uph} < 30）。在确保安全禁入区与夹持稳固的前提下，可适当优化路径或提升速度比例。`,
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
