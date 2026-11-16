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
  toolDefault: { zh: '标准二指爪', en: 'Parallel Jaw' },
  toolWide: { zh: '宽硅胶夹爪', en: 'Wide Silicone Gripper' },
  toolSuction: { zh: '真空吸嘴', en: 'Vacuum Suction' },
  toolScrewdriver: { zh: '定扭螺丝刀', en: 'Torque Screwdriver' },
  toolUnavailable: { zh: '当前方案未提供该工具包', en: 'Tool pack not available in this cell' },
  speedScale: { zh: '关节速度比例', en: 'Joint Speed Scale' },
  speedScaleTip: { zh: '> 0.5 时伺服跟踪误差与碰撞风险上升', en: 'Above 0.5 raises following-error and collision risk' },
  linearSpeed: { zh: '末端直线速度', en: 'Linear TCP Speed' },
  linearSpeedTip: { zh: '笛卡尔直线段 TCP 速度上限', en: 'Cartesian segment TCP speed cap' },
  effectiveTcpSpeed: { zh: '有效 TCP 线速度', en: 'Effective TCP Speed' },
  effectiveTcpSpeedTip: {
    zh: '= min(末端直线速度, 规划器上限 {cap} m/s) × 关节速度比例',
    en: '= min(linear TCP speed, planner cap {cap} m/s) × joint speed scale',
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

  hudTcp: { zh: 'TCP', en: 'TCP' },
  hudSimTime: { zh: '仿真时间', en: 'Sim Time' },
  hudStage: { zh: '工序', en: 'Stage' },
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
  missionCollapse: { zh: '收起任务卡', en: 'Collapse mission card' },
  missionExpand: { zh: '展开任务卡', en: 'Expand mission card' },
  paramsToggle: { zh: '工艺参数', en: 'Parameters' },
  paramsClose: { zh: '关闭工艺参数', en: 'Close parameters' },
  passTitle: { zh: '测试通过', en: 'Cycle passed' },
  allLevelsPassed: { zh: '全部关卡已通关，可进入沙盒模式自由搭建', en: 'All levels cleared. Try Sandbox mode next.' },
  runAgain: { zh: '再次运行', en: 'Run Again' },
  batchSummary: { zh: '批量测试汇总', en: 'Batch Summary' },
  hudCycleUph: { zh: '节拍 / UPH', en: 'Cycle / UPH' },
  hudAria: { zh: '仿真遥测', en: 'Simulation telemetry' },
  dockAria: { zh: '运行控制', en: 'Run controls' },
  levelsAria: { zh: '关卡', en: 'Levels' },

  failureUnknown: { zh: '任务未完成', en: 'Task not completed' },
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
