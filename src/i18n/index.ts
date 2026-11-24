/**
 * Bilingual (zh-CN / EN) string table and language state for reBot Cyclops.
 */

export type Lang = 'zh' | 'en';

const STORAGE_KEY = 'cyclops_lang';

const STRINGS = {
  brandSubtitle: { zh: '工业机器人工作站部署仿真沙盒', en: 'Industrial Robot Cell Deployment Simulator' },
  modeCampaign: { zh: '闯关模式', en: 'Campaign' },
  modeSandbox: { zh: '沙盒模式', en: 'Sandbox' },
  langToggle: { zh: 'EN', en: '中文' },
  langToggleTitle: { zh: 'Switch to English', en: '切换为中文' },
  engineWasm: { zh: '本地 WASM 仿真', en: 'Local WASM Sim' },
  engineArmd: { zh: 'armd 真机直连', en: 'armd Live Arm' },

  scenario: { zh: '工业场景', en: 'Industrial Scenario' },
  templates: { zh: '方案模板', en: 'Cell Templates' },
  parameters: { zh: '工艺参数', en: 'Process Parameters' },
  tool: { zh: '末端执行器', en: 'End-Effector' },
  toolGuideIntro: {
    zh: '机械臂本体通用，末端夹具决定它能做什么场景——按工件形状选专用夹具可大幅提高成功率。',
    en: 'The arm is general-purpose; the end-effector defines what jobs it can do. Match the tool to the workpiece for higher grasp success.',
  },
  toolDefault: { zh: '标准二指爪', en: 'Parallel Jaw' },
  toolDefaultTip: { zh: '适合规则硬质小件（方块/零件）；夹软杯或锥形件易打滑压瘪', en: 'Rigid flat-sided parts; slips or crushes tapered/soft cups' },
  toolWide: { zh: '环口托杯夹爪', en: 'Cup Ring Holder' },
  toolWideTip: { zh: '360° 仿形托持杯身，抓锥形/薄壁软质容器成功率最高', en: '360° contoured cradle; highest reliability on tapered/soft cups' },
  toolSuction: { zh: '真空吸嘴', en: 'Vacuum Suction' },
  toolSuctionTip: { zh: '适合平整光滑平面（PCB/面板/纸盒）；镂空或曲面会漏气', en: 'Flat smooth surfaces (PCBs, panels, cartons); leaks on open rims' },
  toolScrewdriver: { zh: '定扭螺丝刀', en: 'Torque Screwdriver' },
  toolScrewdriverTip: { zh: '专用定扭锁付工具，仅用于拧螺丝，不可搬运工件', en: 'Dedicated torque fastening; cannot pick or carry parts' },
  toolSoftFinray: { zh: 'FinRay 柔性夹爪', en: 'Soft FinRay Gripper' },
  toolSoftFinrayTip: { zh: '柔性自适应异形/易碎件（果蔬等）；对无支撑薄壁软杯仍有挤压风险', en: 'Adaptive soft fingers for irregular/fragile items; may still deform thin cups' },
  toolThinCompliant: { zh: '薄壁柔性精密指', en: 'Thin Compliant Tips' },
  toolThinCompliantTip: { zh: '3mm 薄壁高摩擦 TPU 精密指尖，专为紧密治具对插与非抓握合盖拨动设计', en: '3mm thin high-friction TPU tips for tight-clearance fixture mating and hinged latch flipping' },
  toolUnavailable: { zh: '当前方案未提供该工具包', en: 'Tool pack not available in this cell' },
  speedScale: { zh: '关节速度比例', en: 'Joint Speed Scale' },
  speedScaleTip: { zh: '> 0.5 时伺服跟踪误差与碰撞风险上升', en: 'Above 0.5 raises following-error and collision risk' },
  linearSpeed: { zh: '末端直线速度', en: 'Linear TCP Speed' },
  linearSpeedTip: { zh: '笛卡尔直线段 TCP 速度上限', en: 'Cartesian segment TCP speed cap' },
  effectiveTcpSpeed: { zh: '实际末端移速', en: 'Actual Move Speed' },
  effectiveTcpSpeedTip: {
    zh: '末端搬运直线的真实移动速度（过快易引发伺服跟踪失步）',
    en: 'True TCP speed along straight moves (excess speed risks servo lag)',
  },
  keepout: { zh: '禁入区防护', en: 'Keep-out Zones' },
  keepoutTip: { zh: '启用场景禁入盒，规划器绕开立柱与隔板', en: 'Enable scene keep-out boxes so the planner avoids pillars and dividers' },
  viaZ: { zh: '过渡点高度 Z', en: 'Via-point Clearance Z' },
  viaZTip: { zh: '搬运段抬升高度，需高于隔板顶面加工件厚度', en: 'Transit lift height; must clear divider top plus workpiece' },
  dwell: { zh: '治具驻留时间', en: 'Fixture Dwell Time' },
  dwellTip: { zh: '探针可靠接触需 ≥ 1.2 s', en: 'Reliable probe contact needs ≥ 1.2 s' },
  ngSorting: { zh: 'NG 双料仓分选', en: 'Dual-bin NG Sorting' },
  ngSortingTip: { zh: '测试不通过的板件送入 NG 料仓', en: 'Route failed boards to the NG bin' },
  collisionGuard: { zh: '碰撞检测保护', en: 'Collision Guard' },
  collisionGuardTip: { zh: '外力异常时保护性停机', en: 'Protective stop on abnormal external torque' },
  policy: { zh: 'ONNX 视觉闭环策略', en: 'ONNX Visual Policy' },
  policyTip: { zh: '俯视相机 64×64 图像输入策略网络，实时修正吸取位置', en: '64×64 overhead camera frame feeds the policy to correct pick position' },
  on: { zh: '开', en: 'ON' },
  off: { zh: '关', en: 'OFF' },

  applyRecommended: { zh: '应用推荐参数', en: 'Apply Recommended' },
  runCycle: { zh: '运行测试', en: 'Run Cycle' },
  running: { zh: '运行中…', en: 'Running…' },
  stop: { zh: '停止', en: 'Stop' },
  reset: { zh: '重置', en: 'Reset' },
  runBatch: { zh: '10× 批量测试', en: '10× Batch Test' },
  openBom: { zh: 'BOM 报价', en: 'BOM Quote' },
  exportZip: { zh: '导出部署包', en: 'Export Bundle' },
  loading: { zh: '加载场景中…', en: 'Loading cell…' },
  loadFailed: { zh: '场景加载失败', en: 'Failed to load cell' },
  engineInitFailed: { zh: '仿真引擎初始化失败', en: 'Simulation engine failed to initialize' },

  kpiCycle: { zh: '节拍 (s)', en: 'Cycle Time (s)' },
  kpiUph: { zh: 'UPH', en: 'UPH' },
  kpiSafety: { zh: '安全裕度', en: 'Safety Margin' },
  levelPassed: { zh: '本关通过', en: 'Level passed' },
  nextLevel: { zh: '下一关', en: 'Next Level' },

  batchProgress: { zh: '批量进度', en: 'Batch progress' },
  batchPassed: { zh: '通过', en: 'Passed' },
  batchMeanCycle: { zh: '平均节拍', en: 'Mean Cycle Time' },
  batchUph: { zh: '预估 UPH', en: 'Estimated UPH' },

  diagTitle: { zh: '故障诊断', en: 'Fault Diagnosis' },
  diagCause: { zh: '原因', en: 'Root cause' },
  diagFix: { zh: '建议调整', en: 'Recommended change' },

  hudTcp: { zh: '末端位置', en: 'End Pos' },
  hudSimTime: { zh: '耗时', en: 'Elapsed' },
  hudStage: { zh: '状态', en: 'Status' },
  hudOutput: { zh: '产能', en: 'Output' },
  hudOutputUnit: { zh: '{n} 件/时', en: '{n} /hr' },
  hudIdle: { zh: '待机', en: 'Idle' },
  pipTitle: { zh: 'policy_cam · 64×64 · ONNX Visual Servo', en: 'policy_cam · 64×64 · ONNX Visual Servo' },
  pipLegend: { zh: '青色 + 为策略预测位置，绿点为实际位置', en: 'Cyan + = policy prediction, green dot = actual' },

  bomTitle: { zh: '可行性报告与 BOM', en: 'Feasibility Report & BOM' },
  bomVerdict: { zh: '结论', en: 'Verdict' },
  bomRecs: { zh: '工程建议', en: 'Engineering Recommendations' },
  bomTable: { zh: '硬件清单', en: 'Bill of Materials' },
  bomCategory: { zh: '类别', en: 'Category' },
  bomSku: { zh: 'SKU', en: 'SKU' },
  bomItem: { zh: '名称', en: 'Item' },
  bomQty: { zh: '数量', en: 'Qty' },
  bomPriceRmb: { zh: '单价 (RMB)', en: 'Unit (RMB)' },
  bomPriceUsd: { zh: '单价 (USD)', en: 'Unit (USD)' },
  bomReason: { zh: '选型理由', en: 'Selection Reason' },
  bomTotal: { zh: '硬件投入合计', en: 'Total Hardware Investment' },
  bomCopyQuote: { zh: '复制配置报价单', en: 'Copy Quote Summary' },
  bomCopied: { zh: '已复制报价单', en: 'Quote Copied' },
  bomCopyFailed: { zh: '复制失败，请手动复制', en: 'Copy failed' },
  bomInquiryBtn: { zh: '联系选型支持 / 采购咨询', en: 'Request Quote / Hardware Support' },
  bomSiHint: {
    zh: '可直接复制配置报价单用于客户方案汇报；已有真机设备时可下载部署包。',
    en: 'Copy the quote summary for customer proposals, or download the deploy bundle if you already have hardware.',
  },
  bomDisclaimerDefault: {
    zh: '参考硬件报价（RMB/USD），不含税费、运费与非标夹具定制费，实际采购以正式报价单为准。',
    en: 'Estimated Reference Price (RMB/USD). Hardware prices exclude VAT and shipping. Actual quotation subject to local distributor & duty.',
  },
  bomExport: { zh: '下载真机部署包 (job_bundle.zip)', en: 'Download Deploy Bundle (job_bundle.zip)' },
  close: { zh: '关闭', en: 'Close' },

  armdTitle: { zh: 'armd 真机连接', en: 'armd Live Connection' },
  armdConnected: { zh: '已连接', en: 'Connected' },
  armdDisconnected: { zh: '未连接', en: 'Disconnected' },
  armdLeaseFree: { zh: '控制权空闲', en: 'Control lease free' },
  armdLeaseBusy: { zh: '控制权被占用', en: 'Control lease held by' },
  armdPreempt: { zh: '抢占控制权', en: 'Preempt Lease' },
  armdPreemptConfirmTitle: { zh: '确认抢占控制权？', en: 'Preempt control lease?' },
  armdPreemptConfirmBody: {
    zh: '当前控制权由 {holder} 持有。抢占将中断其正在执行的操作，机械臂可能随即响应本页面指令。请确认工作区内无人员。',
    en: 'The lease is held by {holder}. Preempting interrupts its current operation and the arm will accept commands from this page. Confirm the workcell is clear of people.',
  },
  armdPreemptConfirm: { zh: '确认抢占', en: 'Preempt' },
  cancel: { zh: '取消', en: 'Cancel' },
  armdEstopMissing: {
    zh: '未检测到物理急停：请确保断电开关触手可及',
    en: 'Physical E-stop missing: ensure power cut switch is accessible',
  },
  armdNoGeoms: { zh: '真机模式不渲染场景几何，仅显示遥测', en: 'Live mode shows telemetry only; no scene geometry' },

  resetView: { zh: '视角', en: 'View' },
  resetViewTitle: { zh: '重置相机视角', en: 'Reset camera view' },
  mission: { zh: '任务', en: 'Mission' },
  guidePhaseHardware: { zh: '阶段 1 · 硬件选型', en: 'Phase 1 · Hardware Selection' },
  guidePhaseCell: { zh: '阶段 2 · 产线落地', en: 'Phase 2 · Cell Integration' },
  guidePhaseDeploy: { zh: '阶段 3 · 真机准备', en: 'Phase 3 · Real-Arm Readiness' },
  guideProblem: { zh: '现场问题', en: 'Field Problem' },
  guideFocus: { zh: '选型重点', en: 'What to Decide' },
  guideGoal: { zh: '过关验收', en: 'Pass Goal' },
  missionCollapse: { zh: '收起任务卡', en: 'Collapse mission card' },
  missionExpand: { zh: '展开任务卡', en: 'Expand mission card' },
  passTitle: { zh: '测试通过', en: 'Cycle passed' },
  passTakeawayTitle: { zh: '本关选型结论', en: 'Selection Takeaway' },
  passRealScenesLabel: { zh: '对应你的场景', en: 'Applies to Your Scenes' },
  passViewBom: { zh: '查看参考 BOM', en: 'View BOM Quote' },
  passTrySandbox: { zh: '去沙盒试搭类似场景', en: 'Model Similar Cell in Sandbox' },
  passAllSummaryNote: {
    zh: '已完成全部 7 关：你已掌握末端、视觉、产线节拍与真机安全选型方法，可直接进沙盒匹配自己的现场或导出 BOM 报价。',
    en: 'All 7 levels cleared: you now have the full selection playbook for tooling, vision, cell logic, and real-arm safety. Jump into Sandbox or copy the BOM quote for your project.',
  },
  allLevelsPassed: { zh: '全部关卡已通关，可进入沙盒模式自由搭建', en: 'All levels cleared. Try Sandbox mode next.' },
  runAgain: { zh: '再次运行', en: 'Run Again' },
  batchSummary: { zh: '批量测试汇总', en: 'Batch Summary' },
  hudCycleUph: { zh: '节拍 / UPH', en: 'Cycle / UPH' },
  hudAria: { zh: '仿真遥测', en: 'Simulation telemetry' },
  dockAria: { zh: '运行控制', en: 'Run controls' },
  levelsAria: { zh: '关卡', en: 'Levels' },

  failureUnknown: { zh: '任务未完成', en: 'Task not completed' },

  // loadout deck
  deckAria: { zh: '工作站配置插槽', en: 'Workcell loadout slots' },
  slotTool: { zh: '末端夹具', en: 'End-Effector' },
  slotVision: { zh: 'reCamera 视觉', en: 'reCamera Vision' },
  slotMotion: { zh: '工艺参数', en: 'Process' },
  slotSafety: { zh: '安全与逻辑', en: 'Safety & Logic' },
  slotLocked: { zh: '🔒 教学托管', en: '🔒 Managed' },
  slotLockedHint: { zh: '本关由教学托管该模块，专注当前高亮插槽即可', en: 'This module is managed for this level; focus on the unlocked slots' },
  slotClose: { zh: '关闭插槽', en: 'Close slot' },
  slotEmpty: { zh: '本关该插槽无可调参数', en: 'No adjustable settings in this slot for this level' },
  slotFault: { zh: '故障相关插槽', en: 'Fault-related slot' },
  diagCheckSlots: { zh: '检查插槽', en: 'Check slot' },
  badgeKeepout: { zh: '禁入', en: 'Keep-out' },
  badgeGuard: { zh: '防撞', en: 'Guard' },
  badgeNg: { zh: 'NG 分选', en: 'NG' },
  badgePolicy: { zh: '策略', en: 'Policy' },
  badgeCustom: { zh: '自定义管线', en: 'Custom pipeline' },

  // vision tier 1
  visionGuideIntro: {
    zh: '视觉用于解决“来料位置会变化”的问题：有精密治具就盲抓，位置会偏再按现场条件选算法。',
    en: 'Vision solves part-position variation: use blind pick with tight fixtures, or match the algorithm to how parts move.',
  },
  visionTier1: { zh: '视觉方案', en: 'Vision Preset' },
  visionBlind: { zh: '固定点位盲抓', en: 'Fixed Blind Pose' },
  visionBlindTip: { zh: '适用：有精密定位治具，工件每次分毫不差', en: 'Best when: tight fixture keeps part at the exact same pose' },
  visionAruco: { zh: '靶标基准定位', en: 'ArUco Fiducial' },
  visionArucoTip: { zh: '适用：托盘或治具表面允许贴二维码靶标', en: 'Best when: tray or part can carry a printed fiducial tag' },
  visionYolo: { zh: '目标识别对准', en: 'YOLO Target Align' },
  visionYoloTip: { zh: '适用：工件散放会偏移，但抓取瞬间保持静止', en: 'Best when: untagged parts sit off-center but stay still during pick' },
  visionClosed: { zh: '实时闭环追踪', en: 'Closed-Loop ONNX' },
  visionClosedTip: { zh: '适用：下降抓取过程中工件仍在滑动或漂移', en: 'Best when: parts keep drifting or shifting while approaching' },

  // vision preset X-Ray
  visionXraySummary: { zh: '内部 3 阶段管线透视（X-Ray）', en: 'Internal 3-stage pipeline X-Ray' },
  visionXrayStage1: { zh: '① 识别算子', en: '① Detector' },
  visionXrayStage2: { zh: '② 单目深度 / 掩码', en: '② Mono Depth / Mask' },
  visionXrayStage3: { zh: '③ 控制回路', en: '③ Control Loop' },
  visionXrayCostDelta: { zh: '算法 +{mb} MB · 共 {total} MB', en: 'Algo +{mb} MB · {total} MB' },
  xrayBlindDet: { zh: '无检测（+0 MB）', en: 'None (+0 MB)' },
  xrayBlindDepth: { zh: '关闭 · 固定标称 Z', en: 'Off · fixed nominal Z' },
  xrayBlindLoop: { zh: '固定点位开环盲抓', en: 'Fixed-pose open-loop' },
  xrayArucoDet: { zh: 'ArUco 靶标（+1.5 MB）', en: 'ArUco Tag (+1.5 MB)' },
  xrayArucoDepth: { zh: '关闭 · 靶标 PnP 测距', en: 'Off · tag PnP pose' },
  xrayArucoLoop: { zh: '单帧靶标定位开环抓取', en: 'Single-shot tag open-loop' },
  xrayYoloDet: { zh: 'YOLO 检测（+8.5 MB）', en: 'YOLO Detect (+8.5 MB)' },
  xrayYoloDepth: { zh: '关闭 · 2D 像素对齐', en: 'Off · 2D pixel align' },
  xrayYoloLoop: { zh: '单帧拍照锁定初始坐标 → 开环盲抓', en: 'Single-shot snap → open-loop descent' },
  xrayClosedDet: { zh: 'YOLO 检测（+8.5 MB）', en: 'YOLO Detect (+8.5 MB)' },
  xrayClosedDepth: { zh: '关闭（仅单目可选）', en: 'Off (mono depth off)' },
  xrayClosedLoop: { zh: 'ONNX 伺服（+4.5 MB）· 下降持续重锁定闭环', en: 'ONNX servo (+4.5 MB) · continuous descent re-lock' },
  xrayDepthOn: { zh: '单目深度（+20.5 MB）', en: 'Mono depth (+20.5 MB)' },
  xrayDepthOff: { zh: '深度关闭', en: 'Depth off' },
  xrayMaskOn: { zh: ' · 掩码聚焦', en: ' · Mask focus' },
  xrayLoopOpen: { zh: '开环单帧执行', en: 'Open-loop single-shot' },
  xrayLoopServo: { zh: 'ONNX 闭环伺服（+4.5 MB）', en: 'ONNX closed-loop (+4.5 MB)' },

  // vision tier 2 composer
  composerTitle: { zh: '视觉管线编排：先走什么 → 再走什么', en: 'Pipeline composer: what runs first → next' },
  stageDetector: { zh: '检测算子', en: 'Detector' },
  stageDepth: { zh: '深度与掩码', en: 'Depth & Focus' },
  stageServo: { zh: '决策伺服', en: 'Servo Policy' },
  detNone: { zh: '无检测', en: 'None' },
  detAruco: { zh: 'ArUco 靶标', en: 'ArUco' },
  detYoloDetect: { zh: 'YOLO 检测', en: 'YOLO Detect' },
  detYoloObb: { zh: 'YOLO 旋转框', en: 'YOLO OBB' },
  detYoloSegment: { zh: 'YOLO 实例分割', en: 'YOLO Segment' },
  depthToggle: { zh: '深度估计', en: 'Depth Estimation' },
  depthTip: { zh: '腕部 reCamera 2002w 单目深度估计，仅提供 Z 向相对起伏（+20.5 MB ION）', en: 'Monocular depth estimation on wrist reCamera 2002w — Z relief only (+20.5 MB ION)' },
  depthOnlyTitle: { zh: '仅单目深度无法单独识别目标（TASK_UNSUPPORTED）', en: 'Monocular depth alone cannot locate targets (TASK_UNSUPPORTED)' },
  depthOnlyBody: {
    zh: '腕部仅搭载单目 RGB reCamera 2002w（无双目硬件深度相机）；+20.5 MB ION 单目深度仅提供 Z 向相对起伏而无目标语义，未搭配 YOLO 或 ONNX 闭环时运行将报 TASK_UNSUPPORTED。',
    en: 'Wrist carries monocular RGB reCamera 2002w only (no stereo depth camera). +20.5 MB ION monocular depth yields Z relief without object semantics and fails with TASK_UNSUPPORTED unless paired with YOLO or ONNX closed-loop.',
  },
  maskFocusToggle: { zh: '掩码聚焦', en: 'Mask Focus' },
  maskFocusTip: { zh: '仅在实例掩码区域内取点', en: 'Sample grasp points inside the instance mask only' },
  maskFocusNeedsSeg: { zh: '掩码聚焦需要 YOLO 实例分割 (yolo_segment)，当前检测算子不输出掩码，运行将报 TASK_UNSUPPORTED', en: 'Mask Focus needs YOLO instance segmentation (yolo_segment); the current detector outputs no mask, so the run will fail with TASK_UNSUPPORTED' },
  servoToggle: { zh: 'ONNX 策略伺服', en: 'ONNX Policy Servo' },
  servoTip: { zh: '64×64 相机帧输入策略网络，闭环修正抓取位置', en: '64×64 camera frame feeds the policy for closed-loop pick correction' },

  // ION meter
  ionTitle: { zh: 'SG2002 ION 内存', en: 'SG2002 ION Memory' },
  ionBase: { zh: '基础运行时', en: 'Base runtime' },
  ionReserve: { zh: '安全预留', en: 'Reserve' },
  ionDetector: { zh: '检测算子', en: 'Detector' },
  ionDepth: { zh: '深度', en: 'Depth' },
  ionServo: { zh: '策略伺服', en: 'Servo' },
  ionRemaining: { zh: '剩余 {mb} MB', en: '{mb} MB free' },
  ionOverflow: { zh: '超出 SG2002 62.9 MB ION 上限', en: 'Exceeds the SG2002 62.9 MB ION limit' },
  ionNearLimit: { zh: '接近 ION 上限', en: 'Near the ION limit' },

  // slot 03: clearance (viaZ)
  viaZTitle: { zh: '跨隔板抬升高度', en: 'Obstacle Clearance Height' },
  viaZSub: { zh: '搬运跨越 50 mm 隔板的安全净高（安全线 ≥ 75 mm）', en: 'Lift height to clear 50 mm divider (safe >= 75 mm)' },
  viaZPreset40: { zh: '40 mm 穿墙撞击', en: '40 mm Hit Wall' },
  viaZPreset110: { zh: '110 mm 安全越障', en: '110 mm Safe Clear' },
  viaZPreset145: { zh: '145 mm 高空绕行', en: '145 mm High Clear' },
  viaZStatusDanger: { zh: '✕ 低于 75mm 安全线，必撞隔板', en: '✕ Below 75 mm limit — hits wall' },
  viaZStatusWarn: { zh: '⚠ 贴近隔板顶缘，建议 ≥ 110 mm', en: '⚠ Close to wall top — recommend >= 110 mm' },
  viaZStatusOk: { zh: '✓ 安全越障（高出安全线 +{mm} mm）', en: '✓ Safe clearance (+{mm} mm margin)' },
  viaZZoneDanger: { zh: '危险撞墙 <75mm', en: 'Hit <75mm' },
  viaZZoneSafeLine: { zh: '安全线 75mm', en: '75mm safe' },
  viaZZoneClear: { zh: '安全越障', en: 'Clear' },
  coupledEquation: {
    zh: '计划 {via}mm − 拐角下垂 {sag}mm = 实测净高 {eff}mm',
    en: 'Plan {via}mm − Sag {sag}mm = Effective {eff}mm',
  },
  coupledLagClipWarn: {
    zh: '⚠ 静态高于 75mm，但超速内切下垂 −{sag}mm → 实测 {eff}mm 擦撞隔板',
    en: '⚠ Static >75mm, but speed sag −{sag}mm -> {eff}mm hits divider',
  },
  coupledOkZeroLag: {
    zh: '✓ 低速无拐角内切下垂（实测与计划 {via}mm 一致，高于 75mm 安全线 +{margin}mm）',
    en: '✓ Zero corner sag (matches planned {via}mm, +{margin}mm above 75mm limit)',
  },
  coupledOkWithLag: {
    zh: '⚠ 产生 −{sag}mm 拐角内切，实测 {eff}mm 仍高于 75mm 安全线（+{margin}mm）',
    en: '⚠ −{sag}mm corner sag leaves {eff}mm effective (>=75mm safe, +{margin}mm)',
  },
  coupledStaticDanger: {
    zh: '✕ 计划仅 {via}mm（叠加 −{sag}mm 下垂后仅 {eff}mm），必撞 50mm 隔板',
    en: '✕ Planned {via}mm (drops to {eff}mm with −{sag}mm sag) — hits 50mm wall',
  },
  dualTrackLegend: {
    zh: '虚线：计划轨迹 ｜ 实线：动力学实际轨迹',
    en: 'Dashed: Planned | Solid: Actual Lagged Path',
  },

  // slot 03: ICT dwell
  dwellTitle: { zh: 'ICT 针床下压测试时长', en: 'ICT Probe Contact Dwell' },
  dwellSub: { zh: '主板放入治具后保持下压，让测试探针完成通电自检的时间', en: 'Hold time in test fixture for spring probes to complete electrical check' },
  dwellPresetShort: { zh: '0.1s 秒抬中断', en: '0.1s Abort' },
  dwellPresetValid: { zh: '1.5s 完整自检', en: '1.5s Valid Test' },
  dwellPresetExt: { zh: '2.2s 长时复测', en: '2.2s Extended' },
  dwellSegLock: { zh: '探针压合', en: 'Probe Lock' },
  dwellSegTest: { zh: '通电自检', en: 'Power Self-Test' },
  dwellSegLatch: { zh: '锁存结果 ≥1.2s', en: 'Latch >=1.2s' },
  dwellStatusShort: { zh: '✕ 未满 1.2s 提前抬起，测试中断', en: '✕ Under 1.2s — probe test aborts' },
  dwellStatusOk: { zh: '✓ 满 1.2s 自检完成，可靠判别 PASS/NG', en: '✓ >= 1.2s — reliable PASS/NG test' },

  // slot 03: speed & servo load
  speedTitle: { zh: '运行节拍与电机负载', en: 'Motion Pace & Servo Load' },
  paceSafeLabel: { zh: '稳态调试', en: 'Safe Setup' },
  paceSafeSpec: { zh: '0.30× · 0.04 m/s', en: '0.30× · 0.04 m/s' },
  paceSafeSub: { zh: '零下垂 · 严格贴合折线', en: '0mm sag · crisp corners' },
  paceStdLabel: { zh: '标准产线', en: 'Std Line' },
  paceStdSpec: { zh: '0.45× · 0.06 m/s', en: '0.45× · 0.06 m/s' },
  paceStdSub: { zh: '轻微内切 −6mm · 稳定平衡', en: '~6mm sag · balanced' },
  paceFastLabel: { zh: '极限超速', en: 'Max Risk' },
  paceFastSpec: { zh: '0.90× · 0.14 m/s', en: '0.90× · 0.14 m/s' },
  paceFastSub: { zh: '内切 −46mm · 易撞板或失步', en: '−46mm sag · lag & clip risk' },
  speedFineTune: { zh: '微调倍率与上限', en: 'Fine-tune Scale & Cap' },
  speedStatusOk: { zh: '✓ 电机负载平稳', en: '✓ Servo Load Nominal' },
  speedStatusWarn: { zh: '⚠ >0.50× 跟踪失步风险高', en: '⚠ >0.50× Servo Lag Risk' },

  // slot 04: consequence cards
  keepoutCardLabel: { zh: '电子围栏绕行', en: 'Keep-out Fence' },
  keepoutCardTag: { zh: '事前路径防撞', en: 'Pre-move Path Guard' },
  keepoutOnEffect: {
    zh: '✓ 激活红框电子围栏：规划器自动从 X=192mm 侧向绕开 150mm 扫码立柱',
    en: '✓ Active: planner detours laterally (X=192mm) around 150mm AOI pillar',
  },
  keepoutOffEffect: {
    zh: '✕ 围栏已关闭：沿直连捷径横穿，即使抬高 Z 轴也会撞上 150mm 扫码立柱',
    en: '✕ Disabled: direct shortcut strikes 150mm AOI pillar even at high Z',
  },

  guardCardLabel: { zh: '接触力矩急停', en: 'Torque Impact Stop' },
  guardCardTag: { zh: '事中电机保护', en: 'In-motion Motor Guard' },
  guardOnEffect: {
    zh: '✓ 遇邻站气动滑台伸出轻触即停（COLLISION_HOLD），待 0.6s 缩回后自动续跑',
    en: '✓ Halts cleanly on shuttle contact (COLLISION_HOLD), waits 0.6s clear & resumes',
  },
  guardOffEffect: {
    zh: '✕ 关闭防撞：绕行遇气动滑台伸出不刹车，电机持续硬顶并撞落吸盘上的 PCB',
    en: '✕ Disabled: motors push hard through extended shuttle and drop held PCB',
  },

  ngCardLabel: { zh: '不良品分流路由', en: 'NG Bin Routing' },
  ngCardTag: { zh: '质检分仓逻辑', en: 'QC Bin Logic' },
  ngOnEffect: { zh: '✓ 合格板 → 绿仓 ｜ 故障板 → NG 红仓隔离', en: '✓ PASS -> Green Bin | NG -> Isolated Red Bin' },
  ngOffEffect: { zh: '✕ 未分流：坏板直接混入良品绿仓，引发整批污染', en: '✕ Unsorted: failed NG boards contaminate PASS bin' },

  policyCardLabel: { zh: 'ONNX 视觉闭环纠偏', en: 'ONNX Visual Servo' },
  policyCardTag: { zh: '来料偏移补偿', en: 'Infeed Drift Align' },
  policyOnEffect: { zh: '✓ 俯视相机实时纠偏，自动对准偏移电路板', en: '✓ Overhead camera corrects pick XY for drifted boards' },
  policyOffEffect: { zh: '✕ 固定点盲吸：来料稍有偏移即漏吸报空', en: '✕ Blind pick: drifted boards cause vacuum leak misses' },

  // level 4 progressive folds
  motionFoldTitle: { zh: '已沿用上关避障与速度参数（{z} mm · {scale}×）', en: 'Inherited obstacle & speed ({z} mm · {scale}×)' },
  safetyFoldTitle: { zh: '基础安全防护（电子围栏 · 碰撞急停）', en: 'Base safety guards (Fence · Impact stop)' },

  // sandbox workflow assembler
  wfTitle: { zh: '工序流程组装', en: 'Workflow Assembler' },
  wfPhase1: { zh: '① 寻位取料', en: '① Locate & Pick' },
  wfPhase2: { zh: '② 过站作业', en: '② Station Process' },
  wfPhase3: { zh: '③ 判别放料', en: '③ Route & Place' },
  wfTuneVision: { zh: '精调视觉', en: 'Tune Vision' },
  wfTuneMotion: { zh: '精调工艺', en: 'Tune Process' },
  wfTuneSafety: { zh: '精调安全', en: 'Tune Safety' },

  wfPickBlind: { zh: '盲抓', en: 'Blind' },
  wfPickAruco: { zh: 'ArUco', en: 'ArUco' },
  wfPickDepthOnly: { zh: '仅深度 +20.5MB 仅Z', en: 'Depth +20.5MB Z-only' },
  wfPickYoloDetect: { zh: 'YOLO 检测', en: 'YOLO' },
  wfPickYoloObb: { zh: 'YOLO 旋转框', en: 'YOLO-OBB' },
  wfPickYoloSegment: { zh: 'YOLO 分割', en: 'YOLO-Seg' },
  wfPickClosedLoop: { zh: 'ONNX 闭环', en: 'Closed-Loop' },

  wfCoffeeStationDefault: { zh: '按键冲煮', en: 'Brew Press' },
  wfCoffeeStationQuick: { zh: '轻触出杯 0.4s', en: 'Quick Tap 0.4s' },
  wfCoffeeStationSkip: { zh: '跳过冲煮', en: 'Skip Brew' },
  wfCoffeeRouteStd: { zh: '标准取杯台', en: 'Serve Counter' },
  wfCoffeeRouteArch: { zh: '高拱避障出杯', en: 'High-Arc Safe' },
  wfCoffeeRouteIso: { zh: '全转隔离区', en: 'Isolate All' },

  wfPcbStationDefault: { zh: 'ICT 压测 ≥1.5s', en: 'ICT Dwell 1.5s' },
  wfPcbStationQuick: { zh: '短触自检 0.4s', en: 'Quick Probe 0.4s' },
  wfPcbStationSkip: { zh: '跳过治具直通', en: 'Skip ICT' },
  wfPcbRouteStd: { zh: 'PASS/NG 分仓', en: 'PASS/NG Split' },
  wfPcbRouteArch: { zh: '高抬越过隔板', en: 'High-Clear Wall' },
  wfPcbRouteIso: { zh: '全隔离 NG 仓', en: 'Isolate All NG' },

  wfScrewStationDefault: { zh: '定扭拧紧保压', en: 'Torque Fasten' },
  wfScrewStationQuick: { zh: '快速预拧 0.4s', en: 'Quick Drive 0.4s' },
  wfScrewStationSkip: { zh: '跳过锁付', en: 'Skip Fasten' },
  wfScrewRouteStd: { zh: '标准下料', en: 'Standard Out' },
  wfScrewRouteArch: { zh: '高拱避障放料', en: 'High-Arc Safe' },
  wfScrewRouteIso: { zh: '全转隔离仓', en: 'Quarantine All' },

  wfAssemblyStationDefault: { zh: '半壳对扣 + 顶部压紧', en: 'Clamshell Mate + Crown Press' },
  wfAssemblyStationQuick: { zh: '快速对扣不压紧', en: 'Quick Mate Only' },
  wfAssemblyStationSkip: { zh: '跳过拼合直通', en: 'Skip Mating' },
  wfAssemblyRouteStd: { zh: '压紧绿灯完成', en: 'Press-Seat & Verify LED' },
  wfAssemblyRouteArch: { zh: '高抬安全越障', en: 'High-Arc Clear' },
  wfAssemblyRouteIso: { zh: '不合格件隔离', en: 'Quarantine Part' },

  wfSo101StationDefault: { zh: '暂存台停顿', en: 'Staging Dwell' },
  wfSo101StationQuick: { zh: '快速中转 0.4s', en: 'Quick Stage 0.4s' },
  wfSo101StationSkip: { zh: '直通搬运', en: 'Skip Staging' },
  wfSo101RouteStd: { zh: '标准料盘', en: 'Target Tray' },
  wfSo101RouteArch: { zh: '高拱防撞', en: 'High-Arc Safe' },
  wfSo101RouteIso: { zh: '全转隔离区', en: 'Isolate All' },

  // sandbox v2 modular blocks, cell & chaos, bridge, script modal
  'sandbox.tab.blocks': { zh: '积木流程', en: 'Blocks' },
  'sandbox.tab.cell': { zh: '环境组件与扰动', en: 'Cell & Chaos' },
  'sandbox.btn.viewScript': { zh: '查看 Python', en: 'View Python' },
  'sandbox.btn.copyScript': { zh: '复制脚本', en: 'Copy Script' },
  'sandbox.btn.copied': { zh: '已复制', en: 'Copied' },
  'sandbox.btn.resetBlocks': { zh: '恢复默认', en: 'Reset Default' },
  'sandbox.btn.addBlock': { zh: '添加积木', en: 'Add Block' },
  'sandbox.btn.moveUp': { zh: '上移', en: 'Move Up' },
  'sandbox.btn.moveDown': { zh: '下移', en: 'Move Down' },
  'sandbox.btn.deleteBlock': { zh: '删除', en: 'Remove' },
  'sandbox.blocks.summary': { zh: '共 {count} 步 · 按顺序执行', en: '{count} steps · sequential' },
  'sandbox.blocks.emptyHint': { zh: '至少保留 1 个动作积木', en: 'Keep at least 1 block' },
  'sandbox.block.detect': { zh: '视觉识别', en: 'Detect' },
  'sandbox.block.pick': { zh: '抓取目标', en: 'Pick' },
  'sandbox.block.via': { zh: '过渡绕行', en: 'Via / Bypass' },
  'sandbox.block.station': { zh: '工位动作', en: 'Station' },
  'sandbox.block.place': { zh: '放置分拣', en: 'Place' },
  'sandbox.param.vision': { zh: '识别模式', en: 'Vision' },
  'sandbox.param.vision.fixed': { zh: '盲抓标定点', en: 'Fixed Pose' },
  'sandbox.param.vision.rgb': { zh: 'RGB 识别', en: 'RGB Detect' },
  'sandbox.param.vision.yolo': { zh: 'YOLO 闭环', en: 'YOLO Closed-Loop' },
  'sandbox.param.clearance': { zh: '过障方式', en: 'Clearance' },
  'sandbox.param.clearance.low': { zh: '低位直跨', en: 'Low Direct' },
  'sandbox.param.clearance.high': { zh: '高空抬升', en: 'High Arch' },
  'sandbox.param.clearance.bypass': { zh: '侧向绕行', en: 'Lateral Bypass' },
  'sandbox.param.viaZ': { zh: '过渡高度', en: 'Via Height' },
  'sandbox.param.station': { zh: '工位类型', en: 'Station Type' },
  'sandbox.param.station.dwell': { zh: '装配/冲泡驻留', en: 'Process Dwell' },
  'sandbox.param.station.aoi': { zh: 'AOI 复检', en: 'AOI Check' },
  'sandbox.param.dwellS': { zh: '驻留时长', en: 'Dwell Time' },
  'sandbox.param.target': { zh: '落点目标', en: 'Destination' },
  'sandbox.param.target.primary': { zh: '主工位 / 良品区', en: 'Primary / OK' },
  'sandbox.param.target.ng_bin': { zh: 'NG 废料盒', en: 'NG Bin' },
  'sandbox.param.target.tray': { zh: '托盘出料口', en: 'Output Tray' },
  'sandbox.cell.presets': { zh: '产线预设', en: 'Cell Presets' },
  'sandbox.cell.obstacles': { zh: '产线障碍物', en: 'Obstacles' },
  'sandbox.cell.chaos': { zh: '随机扰动', en: 'Chaos' },
  'sandbox.cell.divider': { zh: '中央隔板高度', en: 'Divider Height' },
  'sandbox.cell.divider.off': { zh: '无', en: 'None' },
  'sandbox.cell.aoi': { zh: 'AOI 光学立柱', en: 'AOI Gantry' },
  'sandbox.cell.shuttle': { zh: '协同滑台', en: 'Shuttle Arm' },
  'sandbox.cell.shuttle.off': { zh: '关闭', en: 'Off' },
  'sandbox.cell.shuttle.normal': { zh: '常速', en: 'Normal' },
  'sandbox.cell.shuttle.fast': { zh: '高速', en: 'Fast' },
  'sandbox.cell.jitter': { zh: '来料位置偏移', en: 'Pose Jitter' },
  'sandbox.cell.ngRate': { zh: '不良品率', en: 'NG Rate' },
  'sandbox.cell.so101Note': {
    zh: '5-DOF SO-101 仅支持最高 80mm 隔板与偏移扰动',
    en: '5-DOF SO-101 supports up to 80mm divider & pose jitter',
  },
  'sandbox.bridge.badge': {
    zh: 'HOST BRIDGE · rebot-sandbox/v1',
    en: 'HOST BRIDGE · rebot-sandbox/v1',
  },
  'sandbox.bridge.label': {
    zh: 'Page Bridge',
    en: 'Page Bridge',
  },
  'sandbox.bridge.state.disconnected': {
    zh: '未连接',
    en: 'Disconnected',
  },
  'sandbox.bridge.state.connecting': {
    zh: '连接中…',
    en: 'Connecting…',
  },
  'sandbox.bridge.state.connected': {
    zh: '已连接',
    en: 'Connected',
  },
  'sandbox.bridge.state.error': {
    zh: '连接异常',
    en: 'Error',
  },
  'sandbox.bridge.popoverTitle': {
    zh: 'Page Bridge 配对',
    en: 'Page Bridge Pairing',
  },
  'sandbox.bridge.popoverDesc': {
    zh: '输入本机配对码连接外部控制台（rebot-sandbox/v1 仍保持可用）。',
    en: 'Enter a local pairing code to link an external console (rebot-sandbox/v1 stays active).',
  },
  'sandbox.bridge.codeLabel': {
    zh: '配对码 / 本地 WS 地址',
    en: 'Pairing Code / Local WS URL',
  },
  'sandbox.bridge.codePlaceholder': {
    zh: '127.0.0.1:8080:token',
    en: '127.0.0.1:8080:token',
  },
  'sandbox.bridge.connect': {
    zh: '连接',
    en: 'Connect',
  },
  'sandbox.bridge.disconnect': {
    zh: '断开连接',
    en: 'Disconnect',
  },
  'sandbox.bridge.endpointLabel': {
    zh: '本地端点',
    en: 'Endpoint',
  },
  'sandbox.bridge.sessionLabel': {
    zh: '会话 ID',
    en: 'Session ID',
  },
  'sandbox.bridge.close': {
    zh: '关闭配对面板',
    en: 'Close pairing panel',
  },
  'sandbox.bridge.errorEmpty': {
    zh: '请输入配对码（格式：127.0.0.1:端口:令牌）',
    en: 'Enter a pairing code (127.0.0.1:port:token)',
  },
  'sandbox.bridge.errorNonLoopback': {
    zh: '仅允许本机回环地址（127.0.0.1 / localhost / [::1]）',
    en: 'Only loopback hosts (127.0.0.1, localhost, [::1]) are allowed',
  },
  'sandbox.bridge.errorInvalidPort': {
    zh: '端口无效，须为 1–65535 的整数',
    en: 'Invalid port; expected an integer between 1 and 65535',
  },
  'sandbox.bridge.errorEmptyToken': {
    zh: '缺少配对令牌（pair token）',
    en: 'Pairing token cannot be empty',
  },
  'sandbox.bridge.errorUnsupportedScheme': {
    zh: '仅支持 ws:// 本地协议',
    en: 'Only ws:// scheme is supported for local pairing',
  },
  'sandbox.bridge.errorInvalidTarget': {
    zh: '配对码格式无效，示例：127.0.0.1:8080:token',
    en: 'Invalid pairing format. Example: 127.0.0.1:8080:token',
  },
  'sandbox.bridge.localLaunchNote': {
    zh: 'HTTPS 页面可能阻止本地 ws:// 回环连接，可通过本地桥接打开并完成配对。',
    en: 'HTTPS pages may block local ws:// loopback connections. Open via Local Bridge to pair.',
  },
  'sandbox.bridge.localLaunchBtn': {
    zh: '通过本地桥接打开 (127.0.0.1)',
    en: 'Open via Local Bridge (127.0.0.1)',
  },
  'sandbox.modal.title': {
    zh: 'rebot.Arm Python 3.8 脚本',
    en: 'rebot.Arm Python 3.8 Script',
  },
  'sandbox.modal.subtitle': {
    zh: '对应当前积木流与工位参数 · 只读视图，可直接复制到真机运行',
    en: 'Generated 1:1 from active blocks & scene · Read-only, ready to copy to device',
  },
  'sandbox.modal.close': { zh: '关闭', en: 'Close' },
  'sandbox.status.failedAt': {
    zh: '失败积木 #{index}: {label}',
    en: 'Failed at Step #{index}: {label}',
  },
  'sandbox.batch.ngSorted': { zh: 'NG 分拣命中率', en: 'NG Sort Accuracy' },
  'sandbox.param.targetLabel': { zh: '目标标签', en: 'Target Label' },
  'sandbox.param.targetLabelPlaceholder': { zh: '如 cup / bottle / cube', en: 'e.g. cup / bottle / cube' },
  'sandbox.btn.importAsset': { zh: '导入素材', en: 'Import Asset' },
  'sandbox.btn.deployRealArm': { zh: '部署到真机', en: 'Deploy to Arm' },
  'sandbox.asset.badge': { zh: '自定义素材', en: 'Custom Asset' },
  'sandbox.asset.clear': { zh: '恢复默认场景', en: 'Clear custom asset' },
  'sandbox.nav.addScene': { zh: '添加场景', en: 'Add Scene' },
  'sandbox.nav.addSceneTitle': {
    zh: '导入本地 JSON 或同步 armd / Agent 场景',
    en: 'Import local JSON or sync armd / Agent scene',
  },
  'sandbox.nav.moreScenes': { zh: '更多扩展场景', en: 'More custom scenes' },
  'sandbox.nav.removeScene': { zh: '移除场景', en: 'Remove scene' },
  'sandbox.nav.sourceAgent': { zh: 'Agent', en: 'Agent' },
  'sandbox.nav.sourceArmd': { zh: 'armd', en: 'armd' },
  'sandbox.nav.sourceLocal': { zh: '自定义', en: 'Custom' },
  'sandbox.nav.customGroup': { zh: '扩展场景', en: 'Custom scenes' },
  'importAsset.title': { zh: '导入自定义场景素材', en: 'Import Custom Scene Asset' },
  'importAsset.subtitle': {
    zh: '支持本地 JSON（rebot-sandbox-asset/v1 / scene.json）或直接同步 armd 上由 Agent 上传的场景包。',
    en: 'Supports local JSON (rebot-sandbox-asset/v1 / scene.json) or syncing Agent-uploaded scene packs directly from armd.',
  },
  'importAsset.tabLocal': { zh: '本地 JSON', en: 'Local JSON' },
  'importAsset.tabArmd': { zh: '从 armd 同步', en: 'Sync from armd' },
  'importAsset.uploadFile': { zh: '选择 JSON 文件', en: 'Choose JSON File' },
  'importAsset.loadSample': { zh: '加载工作坊示例', en: 'Load Workshop Sample' },
  'importAsset.apply': { zh: '校验并导入', en: 'Validate & Import' },
  'importAsset.invalidJson': { zh: 'JSON 解析失败：{error}', en: 'Invalid JSON: {error}' },
  'importAsset.armdFetch': { zh: '拉取场景列表', en: 'Fetch Catalog' },
  'importAsset.armdFetching': { zh: '读取中…', en: 'Fetching…' },
  'importAsset.armdLoadActive': { zh: '加载当前激活场景', en: 'Load Active Scene' },
  'importAsset.armdLoadBtn': { zh: '加载到工作区', en: 'Load' },
  'importAsset.armdEmpty': { zh: '请先输入 armd 地址并点击“拉取场景列表”。', en: 'Enter the armd endpoint and click Fetch Catalog.' },
  'importAsset.armdBadgeBuiltin': { zh: '内置', en: 'Built-in' },
  'importAsset.armdBadgeAgent': { zh: 'Agent / 自定义', en: 'Agent / Custom' },
  'importAsset.armdActiveLine': {
    zh: 'armd 当前：模式 {mode} · 场景 {scene} · 工具 {tool} · 策略 {policy}',
    en: 'armd active: mode {mode} · scene {scene} · tool {tool} · policy {policy}',
  },
  'importAsset.armdMixedContent': {
    zh: '当前页面为 HTTPS，浏览器拦截了对局域网 HTTP armd 的请求，请使用同源代理或本地 HTTP 打开。',
    en: 'Browser blocked mixed HTTPS->HTTP request to armd. Use same-origin proxy or local HTTP.',
  },
  'importAsset.armdUnsupported': {
    zh: '当前 armd 未启用 /api/v1/sandbox/* 接口，请升级设备端 rebot-armd。',
    en: 'This armd does not expose /api/v1/sandbox/* endpoints. Please update rebot-armd.',
  },
  'realArm.title': { zh: '真机部署向导 (armd)', en: 'Real-Arm Deployment Wizard (armd)' },
  'realArm.subtitle': {
    zh: '严格按“预检 → 安全同步 → 点位与视觉自检 → 低速首跑”引导上机。',
    en: 'Guided deployment: Preflight → Safety Sync → Pose & Vision Check → Slow First Run.',
  },
  'realArm.step1': { zh: '1. 连接预检', en: '1. Preflight' },
  'realArm.step2': { zh: '2. 同步安全参数', en: '2. Safety Sync' },
  'realArm.step3': { zh: '3. 点位与视觉自检', en: '3. Poses & Vision' },
  'realArm.step4': { zh: '4. 低速首跑与导出', en: '4. First Run' },
  'realArm.urlLabel': { zh: 'armd 地址', en: 'armd Endpoint URL' },
  'realArm.probeBtn': { zh: '连接并预检', en: 'Connect & Probe' },
  'realArm.probing': { zh: '探测中…', en: 'Probing…' },
  'realArm.estopBtn': { zh: '急停 STOP', en: 'E-STOP' },
  'realArm.preemptBtn': { zh: '抢占控制权', en: 'Preempt Lease' },
  'realArm.preemptHint': {
    zh: '当前控制权被 {holder} 占用。确认工作区无人后可抢占。',
    en: 'Lease held by {holder}. Confirm workspace is clear before preempting.',
  },
  'realArm.syncBtn': { zh: '写入安全配置到真机', en: 'Write Keepout & Guard to Arm' },
  'realArm.syncDone': { zh: '安全配置已写入 armd（限速 speed_scale <= {speed}）。', en: 'Safety config synced to armd (speed_scale <= {speed}).' },
  'realArm.poseSaved': { zh: '已保存', en: 'Saved' },
  'realArm.poseMissing': { zh: '未配置', en: 'Missing' },
  'realArm.posePreview': { zh: '低速预览移动', en: 'Preview Move' },
  'realArm.poseSave': { zh: '保存当前位置', en: 'Save Current Pose' },
  'realArm.poseHint': {
    zh: '请在驾驶舱拖动或点动机械臂到对应姿态后，点击“保存当前位置”。',
    en: 'Jog or move the arm to the target pose in the cockpit, then click Save Current Pose.',
  },
  'realArm.visionTitle': { zh: '现场视觉实拍自检', en: 'Live Camera Vision Self-Check' },
  'realArm.visionBtn': { zh: '测试识别', en: 'Test Detection' },
  'realArm.visionTesting': { zh: '识别中…', en: 'Detecting…' },
  'realArm.safetyAckLabel': {
    zh: '我已确认工作区无人员及障碍物，急停或断电开关触手可及。',
    en: 'I confirm the workspace is clear and E-stop / power cut-off is within reach.',
  },
  'realArm.runFirstBtn': { zh: '低速试跑 1 次', en: 'Run 1 Slow Cycle' },
  'realArm.runningFirst': { zh: '真机执行中…', en: 'Running on Arm…' },
  'realArm.firstRunPass': { zh: '真机首跑通过（节拍 {time}s）', en: 'First real-arm cycle passed ({time}s)' },
  'realArm.faultNotice': {
    zh: '设备发生错误/故障 ({code})：{message}。请人工检查现场并在 armd 驾驶舱手动清错。',
    en: 'Device error/fault ({code}): {message}. Inspect workspace and clear fault manually in cockpit.',
  },
  'realArm.offlineCliTitle': { zh: '改用离线 CLI 部署（或浏览器无法直连时）', en: 'Offline CLI Deployment Fallback' },
  'realArm.exportZipBtn': { zh: '导出真机部署包 (.zip)', en: 'Export Deploy Bundle (.zip)' },
  'realArm.prevStep': { zh: '上一步', en: 'Back' },
  'realArm.nextStep': { zh: '下一步', en: 'Next' },

  // L1 3-step interactive onboarding tour
  'onboarding.aria': { zh: 'L1 新手交互引导', en: 'L1 Interactive Onboarding Tour' },
  'onboarding.badge': { zh: 'L1 新手引导', en: 'L1 Quick Tour' },
  'onboarding.stepCounter': { zh: '第 {current} / {total} 步', en: 'Step {current} of {total}' },
  'onboarding.next': { zh: '下一步', en: 'Next' },
  'onboarding.finish': { zh: '完成引导', en: 'Finish' },
  'onboarding.back': { zh: '上一步', en: 'Back' },
  'onboarding.skip': { zh: '跳过', en: 'Skip' },
  'onboarding.replay': { zh: '新手引导', en: 'Replay Tour' },
  'onboarding.replayTitle': { zh: '重新打开 L1 三步新手引导', en: 'Replay the L1 3-step onboarding tour' },
  'onboarding.pillarArm': { zh: '通用手臂', en: 'Arm' },
  'onboarding.pillarTool': { zh: '末端夹具 · 决定干什么', en: 'Tool · What it does' },
  'onboarding.pillarVision': { zh: '视觉 · 应对位置变化', en: 'Vision · Part offset' },
  'onboarding.pillarSafety': { zh: '工艺安全 · 稳定量产', en: 'Safety · Production' },
  'onboarding.road1': { zh: 'L1–L2 硬件选型', en: 'L1–L2 Hardware' },
  'onboarding.road2': { zh: 'L3–L5 产线落地', en: 'L3–L5 Cell Logic' },
  'onboarding.road3': { zh: 'L6–L7 真机准备', en: 'L6–L7 Real Arm' },
  'onboarding.step1.title': {
    zh: '1. 观察机械臂：一套工位由 4 块组成',
    en: '1. Observe the Arm: 4 Building Blocks of a Cell',
  },
  'onboarding.step1.body': {
    zh: '不用懂机械臂原理——落地产线只需做 4 个选型：通用手臂负责移动，末端夹具决定能干什么活，视觉解决来料偏移，工艺安全保证稳定量产。',
    en: 'No robotics background needed: a cell comes down to 4 choices — the arm moves, the end-effector defines the job, vision handles offset parts, and process/safety keep it reliable.',
  },
  'onboarding.step1.hint': {
    zh: '点击下方「打开 01 夹具插槽」查看各夹具适用说明，根据咖啡纸杯的特点自己判断该换哪个夹具。',
    en: 'Read each tool’s workpiece fit in Slot 01 and decide which end-effector matches a tapered paper cup.',
  },
  'onboarding.step1.action': {
    zh: '打开 01 夹具插槽',
    en: 'Open Slot 01 Tool',
  },
  'onboarding.step2.title': {
    zh: '2. 运行首个 WASM 仿真，验证选型因果',
    en: '2. Run Your First WASM Motion Cycle',
  },
  'onboarding.step2.body': {
    zh: '点击底部「运行测试」在本地物理引擎中实测。选错会直接看到物理后果与原因，选对就能拿到节拍（UPH）与硬件 BOM 参考。',
    en: 'Click Run Cycle to test your choice in local physics. Wrong picks show real physical causes; right picks unlock Cycle Time, UPH, and BOM estimates.',
  },
  'onboarding.step2.hint': {
    zh: '建议先故意用默认二指爪跑一次，直观感受为什么“选对夹具”比调参数更关键。',
    en: 'Try running once with the default jaws to see firsthand why tooling choice matters most.',
  },
  'onboarding.step2.action': {
    zh: '立即运行仿真',
    en: 'Run Sim Cycle',
  },
  'onboarding.step3.title': {
    zh: '3. 走完 7 关，把选型方法带回你的场景',
    en: '3. Complete the 7-Level Path to Your Real Cell',
  },
  'onboarding.step3.body': {
    zh: '每过一关都会沉淀一条现场选型结论与硬件预算参考；全部走完后，可在「沙盒模式」套用最接近你客户现场的模板并导出报价单。',
    en: 'Each level distills a field selection takeaway and BOM estimate. Finish or jump into Sandbox anytime to model your customer’s cell and copy a quote.',
  },
  'onboarding.step3.hint': {
    zh: '随时可点击任务卡内的「新手引导」重温这 4 块工位构成。',
    en: 'Click Replay Tour in the L1 mission card anytime to revisit this overview.',
  },
  'onboarding.step3.action': {
    zh: '前往沙盒模式',
    en: 'Explore Sandbox',
  },

  // L6 & L7 mission details & safety rehearsal
  'level.objectives': { zh: '关卡目标', en: 'Objectives' },
  'level.hints': { zh: '工程提示', en: 'Engineering Hints' },
  'level.so101Notice': {
    zh: '5-DOF 提示：5 轴机械臂 + 1 夹爪（偏航耦合，需 auto_yaw=True）；无物理急停，请保持断电开关触手可及，停机采用折叠 park() 姿态。',
    en: '5-DOF Notice: 5 arm DOF + 1 gripper (coupled yaw, use auto_yaw=True); no physical E-stop—keep power cut-off within reach; resting posture is folded park().',
  },
  'level7.rehearsalTitle': {
    zh: '真机安全预演检查台（{done} / {total} 已完成）',
    en: 'Real-Arm Safety Rehearsal ({done} / {total} verified)',
  },
  'level7.verified': { zh: '已验证', en: 'Verified' },
  'level7.pending': { zh: '待演练', en: 'Pending' },
  'level7.resetRehearsal': { zh: '重置预演', en: 'Reset Rehearsal' },
  'level7.clampSpeedBtn': { zh: '限速至 0.30×', en: 'Clamp <= 0.30×' },
  'level7.pinUnlocked': {
    zh: '会话已解锁 (Bearer · set_cookie: false)',
    en: 'Unlocked (Bearer · set_cookie: false)',
  },
  'level7.pinLocked': {
    zh: '已锁定 (锁定时清空内存 Token)',
    en: 'Locked (in-memory token cleared)',
  },
  'level7.leaseHeld': {
    zh: '已持单客户端租约 (lease_granted) → 可安全释放',
    en: 'Single-client lease held (lease_granted) → ready to release',
  },
  'level7.leaseReleased': {
    zh: '已完成申请与洁净释放 (release_lease)',
    en: 'Acquired & cleanly released (release_lease)',
  },
  'level7.faultPass': {
    zh: '已区分：WATCHDOG_TIMEOUT 可 recover()；COLLISION 锁存须停机人工清错',
    en: 'Verified: WATCHDOG_TIMEOUT allows recover(); latched COLLISION stops for manual clear',
  },
  'level7.preflightPass': {
    zh: '两阶段校验通过：64 位 content_sha256 与 stale=false 一致',
    en: 'Two-phase verified: 64-char content_sha256 & stale=false confirmed',
  },
} as const;

export type StringKey = keyof typeof STRINGS;

function detectInitial(): Lang {
  try {
    const stored = localStorage.getItem(STORAGE_KEY);
    if (stored === 'zh' || stored === 'en') return stored;
  } catch (_) {
    // storage unavailable
  }
  return 'zh';
}

let current: Lang = detectInitial();
const listeners = new Set<(lang: Lang) => void>();

export function getLang(): Lang {
  return current;
}

export function setLang(lang: Lang): void {
  if (lang === current) return;
  current = lang;
  try {
    localStorage.setItem(STORAGE_KEY, lang);
  } catch (_) {
    // storage unavailable
  }
  document.documentElement.lang = lang === 'zh' ? 'zh-CN' : 'en';
  listeners.forEach((cb) => cb(lang));
}

export function onLangChange(cb: (lang: Lang) => void): () => void {
  listeners.add(cb);
  return () => listeners.delete(cb);
}

export function t(key: StringKey, vars?: Record<string, string | number>): string {
  let s: string = STRINGS[key][current];
  if (vars) {
    for (const [k, v] of Object.entries(vars)) s = s.replace(`{${k}}`, String(v));
  }
  return s;
}

/** Pick zh/en variant from a pair of fields. */
export function pick(zh: string, en: string): string {
  return current === 'zh' ? zh : en;
}
