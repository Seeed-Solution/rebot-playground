/**
 * Levels and Templates Definition for reBot Cyclops.
 * Defines 5-level campaign, 4 sandbox templates, dynamic BOM pricing, and UPH calculation.
 */

import type {
  BomLineItem,
  EpisodeRunResult,
  FeasibilitySummary,
  JobRunConfig,
  LevelSpec,
  RobotId,
  SandboxTemplateSpec,
} from '../adapters/types.ts';

export const LEVELS: LevelSpec[] = [
  {
    id: 'level1_coffee',
    index: 1,
    titleZh: '末端夹爪选型：咖啡纸杯抓取',
    titleEn: 'End-Effector Matching: Coffee Cup Grasp',
    subtitleZh: '窄爪易滑脱，选配宽硅胶夹爪',
    subtitleEn: 'Narrow jaws slip on paper cups; select wide silicone jaws',
    industrialScenarioZh:
      '无人咖啡亭杯道出杯工位：要求夹持 48mm 纸杯不滑脱、不变形，顺利转移至接杯台。',
    industrialScenarioEn:
      'Unmanned coffee kiosk: grasp 48mm paper cup reliably without slip or crush, transferring to dispense station.',
    bundlePath: './bundles/level1_coffee/bundle.json',
    initialConfig: {
      programId: 'level1_coffee',
      toolId: 'default',
      speedScale: 0.3,
      linearSpeedMps: 0.04,
      keepoutActive: true,
      collisionGuard: false,
      policyEnabled: false,
    },
    recommendedConfig: {
      programId: 'level1_coffee',
      toolId: 'wide_cup_gripper',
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
    id: 'level2_speed',
    index: 2,
    titleZh: '节拍极限与碰撞防护：冲撞柱体',
    titleEn: 'Cycle Time vs Collision Guard: Column Clearance',
    subtitleZh: '超速失步与碰撞保护',
    subtitleEn: 'Overspeed following error vs collision stop',
    industrialScenarioZh:
      '咖啡亭出杯过道存在咖啡机支撑柱。盲目拉满速度或关闭碰撞检测将导致硬碰撞停机。',
    industrialScenarioEn:
      'Coffee kiosk transit path contains structural pillar. Blindly maximizing speed or disabling guard causes hard crash.',
    bundlePath: './bundles/level2_speed/bundle.json',
    initialConfig: {
      programId: 'level2_speed',
      toolId: 'wide_cup_gripper',
      speedScale: 1.0,
      linearSpeedMps: 0.25,
      keepoutActive: false,
      collisionGuard: false,
      policyEnabled: false,
    },
    recommendedConfig: {
      programId: 'level2_speed',
      speedScale: 0.4,
      linearSpeedMps: 0.05,
      keepoutActive: true,
      collisionGuard: true,
    },
    controls: {
      speedSliders: true,
      keepoutToggle: true,
      collisionGuard: true,
    },
    passCriteria: {
      maxCycleTimeS: 95.0,
      requireNoCollision: true,
      requireNoHold: true,
      requireTaskCompleted: true,
    },
  },
  {
    id: 'level3_pcb',
    index: 3,
    titleZh: '电子产线：真空吸取与隔板避障',
    titleEn: 'Electronics Cell: Vacuum Suction & Divider Keep-out',
    subtitleZh: '吸取工件尺寸包络与禁捕区校验',
    subtitleEn: 'Workpiece envelope & keepout boundary protection',
    industrialScenarioZh:
      'SMT 上料隔板工位：机械臂抓取 PCB 后工件尺寸增大，若轨迹未抬高或禁捕区未生效将撞击隔板。',
    industrialScenarioEn:
      'SMT feeder station: grasping PCB enlarges tool envelope; without keepout/Z-via, it collides with divider wall.',
    bundlePath: './bundles/level3_pcb/bundle.json',
    initialConfig: {
      programId: 'level3_pcb',
      toolId: 'suction',
      speedScale: 0.3,
      linearSpeedMps: 0.04,
      keepoutActive: false,
      viaPointZ: 0.04,
      collisionGuard: true,
      policyEnabled: false,
    },
    recommendedConfig: {
      programId: 'level3_pcb',
      keepoutActive: true,
      viaPointZ: 0.11,
    },
    controls: {
      keepoutToggle: true,
      viaPointZ: true,
      speedSliders: true,
    },
    passCriteria: {
      requireTaskCompleted: true,
      requireNoCollision: true,
      requireNoHold: true,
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
      dwellSlider: true,
      ngSorting: true,
      speedSliders: true,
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
    initialConfig: {
      programId: 'level5_policy',
      toolId: 'suction',
      speedScale: 0.3,
      linearSpeedMps: 0.04,
      keepoutActive: true,
      collisionGuard: true,
      policyEnabled: false,
    },
    recommendedConfig: {
      programId: 'level5_policy',
      policyEnabled: true,
    },
    controls: {
      policyToggle: true,
      speedSliders: true,
    },
    passCriteria: {
      requireTaskCompleted: true,
      requireNoCollision: true,
    },
  },
];

export const SANDBOX_TEMPLATES: SandboxTemplateSpec[] = [
  {
    id: 'template_coffee',
    nameZh: '咖啡亭出杯全套方案',
    nameEn: 'Coffee Kiosk Dispensing Workcell',
    descriptionZh: 'B601-DM 工业级机械臂配宽硅胶抓取爪，实现平稳接杯、按键冲煮、送达接杯台。',
    descriptionEn: 'B601-DM arm with wide silicone gripper for cup grasping, button pressing, and delivery.',
    bundlePath: './bundles/template_coffee/bundle.json',
    robot: 'b601dm',
    defaultTool: 'wide_cup_gripper',
    recommendedTools: ['wide_cup_gripper', 'default'],
    initialConfig: {
      programId: 'template_coffee',
      toolId: 'wide_cup_gripper',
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
    descriptionZh: '真空吸嘴快速搬运、治具保压电气测试、良品与不良品双通道自动分选。',
    descriptionEn: 'Vacuum suction transfer, fixture electrical test dwell, and dual-bin good/NG sorting.',
    bundlePath: './bundles/template_pcb/bundle.json',
    robot: 'b601dm',
    defaultTool: 'suction',
    recommendedTools: ['suction', 'default'],
    initialConfig: {
      programId: 'template_pcb',
      toolId: 'suction',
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
    descriptionZh: '低成本轻量级教育与原型桌面机械臂，配原厂平行爪，适合小型工件抓取。',
    descriptionEn: 'Low-cost desktop educational arm with stock parallel jaws for light assembly.',
    bundlePath: './bundles/template_so101_pick/bundle.json',
    robot: 'so-arm101',
    defaultTool: 'default',
    recommendedTools: ['default'],
    initialConfig: {
      programId: 'template_so101_pick',
      toolId: 'default',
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
    descriptionZh: '搭载电动定扭数控螺丝刀末端，支持转速与扭矩控制，自动拧紧主板装配螺钉。',
    descriptionEn: 'Equipped with electric torque screwdriver spindle for automatic electronics fastening.',
    bundlePath: './bundles/template_screwdriver/bundle.json',
    robot: 'b601dm',
    defaultTool: 'screwdriver',
    recommendedTools: ['screwdriver', 'default'],
    initialConfig: {
      programId: 'template_screwdriver',
      toolId: 'screwdriver',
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

export const MAX_SIM_LINEAR_SPEED_MPS = 0.15;

export function computeEffectiveLinearSpeedMps(
  linearSpeedMps = 0.05,
  speedScale = 0.3
): number {
  return Math.min(MAX_SIM_LINEAR_SPEED_MPS, linearSpeedMps) * speedScale;
}

export function evaluateLevelPass(spec: LevelSpec, result: EpisodeRunResult): EpisodeRunResult {
  const cloned: EpisodeRunResult = {
    ...result,
    stagesCompleted: { ...result.stagesCompleted },
    finalIo: { ...result.finalIo },
  };
  const crit = spec.passCriteria;
  if (!crit) return cloned;

  // 1. Physical / task faults FIRST
  if (crit.requireNoCollision && cloned.collisionOccurred) {
    cloned.success = false;
    cloned.code = 'COLLISION';
    cloned.message = cloned.message || 'Collision detected during level execution';
    return cloned;
  }

  if (crit.requireNoHold && cloned.torqueHoldOccurred) {
    cloned.success = false;
    cloned.code = 'TORQUE_HOLD';
    cloned.message = cloned.message || 'Torque limit / collision hold triggered';
    return cloned;
  }

  if (!cloned.success && cloned.code) {
    // Preserve original error code and return early (never overwrite physical/action fault with TIMEOUT)
    return cloned;
  }

  // 2. Task & I/O criteria
  if (crit.requireTaskCompleted && !cloned.success) {
    cloned.code = cloned.code || 'INVALID_COMMAND';
    return cloned;
  }

  if (crit.requirePassIo && cloned.finalIo?.fixture_test_pass !== true) {
    cloned.success = false;
    cloned.code = 'INVALID_COMMAND';
    cloned.message = 'ICT fixture electrical test did not pass (fixture_test_pass !== true)';
    return cloned;
  }

  if (crit.requireNgSorted && cloned.finalIo?.board_ng === true && !cloned.stagesCompleted?.ng_bin) {
    cloned.success = false;
    cloned.code = 'INVALID_COMMAND';
    cloned.message = 'Defective NG board was not sorted into NG bin';
    return cloned;
  }

  if (crit.customCheck && !crit.customCheck(cloned)) {
    cloned.success = false;
    cloned.code = cloned.code || 'INVALID_COMMAND';
    return cloned;
  }

  // 3. Timing / throughput criteria LAST
  if (crit.maxCycleTimeS !== undefined && cloned.cycleTimeS > crit.maxCycleTimeS) {
    cloned.success = false;
    cloned.code = 'TIMEOUT';
    cloned.message = `Cycle time (${cloned.cycleTimeS.toFixed(2)}s) exceeded maximum allowed limit (${crit.maxCycleTimeS.toFixed(2)}s).`;
    return cloned;
  }

  if (crit.minUph !== undefined && (cloned.cycleTimeS <= 0 || 3600 / cloned.cycleTimeS < crit.minUph)) {
    cloned.success = false;
    cloned.code = 'TIMEOUT';
    cloned.message = `Throughput (${cloned.cycleTimeS > 0 ? (3600 / cloned.cycleTimeS).toFixed(1) : 0} UPH) below minimum required (${crit.minUph} UPH).`;
    return cloned;
  }

  return cloned;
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
      nameZh: 'reBot B601-DM 工业级直驱双目力控机械臂',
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
      nameZh: '高摩擦力宽口硅胶平行夹爪套件 (48mm纸杯定制)',
      nameEn: 'Wide High-Friction Silicone Cup Gripper Kit (48mm Cup)',
      qty: 1,
      unitPriceRmb: 680,
      unitPriceUsd: 95,
      required: true,
      reasonZh: '高摩擦力硅胶加宽指套，增大纸杯接触面积，避免高速转移时滑脱',
      reasonEn: 'High-friction silicone pads with enlarged contact area to prevent paper cup slip',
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

  // 3. Vision Kit (if policy enabled or level is Level 5 / Level 4)
  const needsVision =
    config.policyEnabled ||
    (levelOrTemplate && (levelOrTemplate.id === 'level5_policy' || levelOrTemplate.id === 'level4_inspection'));
  if (needsVision) {
    bom.push({
      category: 'Vision',
      sku: 'SEEED-101021088',
      nameZh: 'SenseCraft 端载全局快门 RGB 相机模组 (1080p, 60fps)',
      nameEn: 'SenseCraft Global Shutter Wrist Camera Module (1080p, 60fps)',
      qty: 1,
      unitPriceRmb: 480,
      unitPriceUsd: 68,
      required: true,
      reasonZh: '手眼标定全局快门相机，支持低延迟多模态神经网络闭环视觉伺服',
      reasonEn: 'Wrist global shutter camera for low-latency visual servoing & defect inspection',
    });
  }

  // 4. Compute
  bom.push({
    category: 'Compute',
    sku: 'SEEED-110110145',
    nameZh: 'reComputer J4012 边缘算力主机 (Jetson Orin NX 16GB, 100 TOPS)',
    nameEn: 'reComputer J4012 Edge AI Host (Jetson Orin NX 16GB, 100 TOPS)',
    qty: 1,
    unitPriceRmb: 4500,
    unitPriceUsd: 625,
    required: true,
    reasonZh: '边缘推理与关节实时轨迹规划核心主机，承载 armd 守护进程与 ONNX 模型运行',
    reasonEn: 'Edge AI host running armd supervisor and real-time ONNX policy inference',
  });

  // 5. Safety Kit
  bom.push({
    category: 'Safety',
    sku: 'SEEED-SAFE-KIT01',
    nameZh: '工业急停蘑菇头开关与 24V 光耦隔离安全 IO 扩展箱',
    nameEn: 'Industrial E-Stop Switch & 24V Isolated Safety IO Enclosure',
    qty: 1,
    unitPriceRmb: 380,
    unitPriceUsd: 53,
    required: true,
    reasonZh: '物理安全急停与 24V 光耦隔离信号接口，保障产线人机协作与突发停机安全',
    reasonEn: 'Physical E-stop and optoisolated 24V safety IO breakout enclosure',
  });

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
      zh: '工件滑脱或未成功抓取！请确认夹爪型号匹配（如针对纸杯选配宽硅胶爪，针对PCB选配真空吸嘴）。',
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
