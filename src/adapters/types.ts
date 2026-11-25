/**
 * Shared Type Definitions for reBot Cyclops Simulator, Adapters, Engine & Exporter.
 * Adheres strictly to Stage 3A specification.
 */

export type SimMode = 'game' | 'armd';

export type RobotId = 'b601dm' | 'so-arm101';

export type ToolId =
  | 'default'
  | 'wide_cup_gripper'
  | 'suction'
  | 'screwdriver'
  | 'soft_finray_gripper'
  | 'thin_compliant_gripper'
  | string;

export interface ToolArmdDynamicsSpec {
  mass_delta_kg?: number | null;
  com_moment_delta_nm?: number | null;
}

export interface ToolArmdGripperPolicySpec {
  closed_rad?: number | null;
  open_rad?: number | null;
  jaw_opening_nominal?: Array<[number, number]> | null;
  holding_gap_rad?: number | null;
  holding_torque_nm?: number | null;
  contact_torque_nm?: number | null;
  squeeze_rad?: number | null;
  max_close_torque_nm?: number | null;
}

export interface ToolArmdGraspSpec {
  max_grasp_width_m?: number | null;
  grasp_height_m?: number | null;
  edge_to_low_m?: number | null;
}

export interface ToolArmdOverlay {
  extra_check_points_end_m?: Array<[number, number, number]> | null;
  physical_contact_end_m?: [number, number, number] | null;
  contact_opening_m?: number | null;
  dynamics?: ToolArmdDynamicsSpec | null;
  gripper_policy?: ToolArmdGripperPolicySpec | null;
  grasp?: ToolArmdGraspSpec | null;
}

export interface ToolManifest {
  id: string;
  name?: string;
  kind?: string;
  version?: string;
  description?: string;
  tool_xml?: string;
  robots?: string[];
  attach_body?: string;
  replace_bodies?: string[];
  replace_geoms?: string[];
  replace_equalities?: string[];
  replace_actuators?: string[];
  driven_joint?: string | null;
  coupled_joint?: string | null;
  actuator?: string | null;
  motor_to_joint_scale?: number;
  finger_geoms?: string[];
  tcp_site?: string;
  tcp_offset?: [number, number, number];
  config_digest?: string;
  io?: Array<{ name: string; kind?: string; direction?: string; default?: boolean | number }>;
  assets?: unknown[];
  armd?: ToolArmdOverlay | null;
  [key: string]: unknown;
}

export interface ActiveToolInfo {
  schema_version: number;
  id: string;
  is_stock: boolean;
  kind: string;
  tcp_offset_m: [number, number, number];
  config_digest: string;
  pack_digest?: string | null;
  commissioning_required: boolean;
}

export interface ObservationSchema {
  robot?: string;
  profile_id?: string;
  dof?: number;
  arm_dof?: number;
  capabilities?: Record<string, any>;
  active_tool?: ActiveToolInfo | null;
  [key: string]: unknown;
}

export type FailureCode =
  | 'IK_UNREACHABLE'
  | 'IK_BRANCH_FLIP'
  | 'WORKSPACE_VIOLATION'
  | 'INVALID_COMMAND'
  | 'NOT_HOLDING'
  | 'FOLLOWING_ERROR'
  | 'COLLISION'
  | 'TORQUE_HOLD'
  | 'PLAN_STALE'
  | 'LEASE_BUSY'
  | 'IO_READONLY'
  | 'CONNECTION'
  | 'TIMEOUT'
  | 'TASK_UNSUPPORTED'
  | 'ION_BUDGET_EXCEEDED'
  | 'KEEPOUT_SYNC_FAILED'
  | 'COMMISSIONING_REQUIRED';

export type FailureArchetype =
  | 'crush_spill'
  | 'vacuum_leak'
  | 'tool_mismatch'
  | 'pose_offset_miss'
  | 'perception_reject'
  | 'resource_overflow'
  | 'collision_impact'
  | 'keepout_violation'
  | 'process_unmet'
  | 'bin_contamination'
  | 'servo_overload';

export type FailureVisualKind =
  | 'cup_crushed_spill'
  | 'suction_open_rim_leak'
  | 'screwdriver_puncture_spill'
  | 'vision_blind_miss'
  | 'aruco_no_tag'
  | 'divider_collision'
  | 'keepout_intercepted'
  | 'pcb_wrong_tool'
  | 'ict_dwell_short'
  | 'ng_mixed_pass_bin'
  | 'policy_drift_miss'
  | 'ion_oom'
  | 'mask_unsupported'
  | 'depth_no_semantics'
  | 'servo_overload'
  | 'screw_wrong_tool'
  | 'keepout_unarmed'
  | 'grasp_slip'
  | 'kinematic_limit'
  | 'cycle_timeout';

export interface FailureVisualParams {
  targetGeom?: string;
  obstacleGeom?: string;
  binGeom?: string;
  nominalMj?: [number, number, number];
  actualMj?: [number, number, number];
  fluidHex?: number;
  foamHex?: number;
  crushFactor?: number;
  tipOver?: boolean;
  withVacuumLeak?: boolean;
}

export interface FailureVisualSpec {
  archetype: FailureArchetype;
  kind: FailureVisualKind;
  focusMj: [number, number, number];
  secondaryMj?: [number, number, number];
  params?: FailureVisualParams;
  badgeZh: string;
  badgeEn: string;
  detailZh: string;
  detailEn: string;
  fixZh?: string;
  fixEn?: string;
}

export type LoadoutSlotId = 'tool' | 'vision' | 'motion' | 'safety';
export type VisionPresetId = 'blind' | 'aruco' | 'yolo_detect' | 'closed_loop';
export type VisionDetectorKind = 'none' | 'aruco' | 'yolo_detect' | 'yolo_obb' | 'yolo_segment';

export interface VisionPipelineSpec {
  detector: VisionDetectorKind;
  depth: boolean;
  maskFocus: boolean;
  onnxServo: boolean;
}

export type WorkflowPickVision =
  | 'blind'
  | 'aruco'
  | 'depth_only'
  | 'yolo_detect'
  | 'yolo_obb'
  | 'yolo_segment'
  | 'closed_loop';

export type WorkflowStationMode =
  | 'default_process'
  | 'quick_touch'
  | 'skip_station';

export type WorkflowRouteMode =
  | 'standard_place'
  | 'arch_safe'
  | 'isolate_all';

export interface SandboxWorkflowSpec {
  pickVision: WorkflowPickVision;
  stationMode: WorkflowStationMode;
  routeMode: WorkflowRouteMode;
}

export type SandboxTemplateId =
  | 'template_coffee'
  | 'template_pcb'
  | 'template_so101_pick'
  | 'template_screwdriver'
  | 'template_module_assembly'
  | 'template_dual_cable';

export type DividerHeightMm = 0 | 50 | 80 | 110;
export type ShuttleMode = 'off' | 'normal' | 'fast';
export type JitterLevelMm = 0 | 15 | 28;
export type NgRatePct = 0 | 30 | 100;

export interface SandboxSceneSpec {
  dividerHeightMm: DividerHeightMm;
  aoiColumnEnabled: boolean;
  shuttleMode: ShuttleMode;
  jitterMm: JitterLevelMm;
  ngRatePct: NgRatePct;
}

export type SandboxBlockKind = 'detect' | 'pick' | 'via' | 'station' | 'place';
export type SandboxVisionMode = 'fixed' | 'rgb' | 'yolo';
export type SandboxViaClearance = 'low' | 'high' | 'bypass';
export type SandboxBlockTarget = 'primary' | 'ng_bin' | 'tray';

export interface SandboxBlock {
  id: string;
  kind: SandboxBlockKind;
  vision?: SandboxVisionMode;
  targetLabel?: string;
  station?: 'aoi' | 'dwell';
  dwellS?: number;
  viaZ?: number;
  clearance?: SandboxViaClearance;
  target?: SandboxBlockTarget;
}

export interface CustomSandboxAssetV1 {
  format: 'rebot-sandbox-asset/v1';
  id: string;
  name: string;
  baseTemplateId: SandboxTemplateId;
  robot: RobotId;
  toolId: ToolId;
  targetLabel?: string;
  tableZ?: number;
  objectSizeMm?: [number, number, number];
  scene?: Partial<SandboxSceneSpec>;
  blocks?: SandboxBlock[];
  keepoutBoxes?: KeepoutBoxSpec[];
  source?: 'local' | 'armd' | 'agent';
  armdSceneId?: string;
  armdBaseUrl?: string;
  armdPolicyId?: string | null;
  armdMode?: 'none' | 'wasm' | 'sim';
  suggestedPoses?: string[];
  hasComposedXml?: boolean;
  requiredHardwareIo?: string[];
}

export interface ArmdSandboxPackSummary {
  id: string;
  name: string;
  version?: string;
  kind?: string;
  builtin?: boolean;
  format?: string;
  action_dim?: number;
}

export interface ArmdSandboxCatalogResult {
  reachable: boolean;
  apiBaseUrl: string;
  mixedContentBlocked?: boolean;
  unsupported?: boolean;
  status?: number;
  error?: string;
  mode: 'none' | 'wasm' | 'sim';
  activeScene: string;
  activeTool: string;
  activePolicy: string | null;
  wasmRuntimeReady: boolean;
  scenes: ArmdSandboxPackSummary[];
  tools: ArmdSandboxPackSummary[];
  policies: ArmdSandboxPackSummary[];
}

export interface ArmdSandboxSceneResult {
  ok: boolean;
  apiBaseUrl: string;
  mixedContentBlocked?: boolean;
  unsupported?: boolean;
  notFound?: boolean;
  status?: number;
  error?: string;
  id?: string;
  manifest?: Record<string, unknown>;
  files?: string[];
}

export interface ArmdSandboxBundleResult {
  ok: boolean;
  apiBaseUrl: string;
  mixedContentBlocked?: boolean;
  unsupported?: boolean;
  notFound?: boolean;
  status?: number;
  error?: string;
  mode?: 'none' | 'wasm' | 'sim';
  activeScene?: string;
  activeTool?: string;
  activePolicy?: string | null;
  composedXml?: string;
  sceneManifest?: Record<string, unknown> | null;
  toolManifest?: Record<string, unknown> | null;
  policyManifest?: Record<string, unknown> | null;
}

export interface RequiredPoseSpec {
  name: string;
  role: 'scan' | 'pick' | 'station' | 'place' | 'ng_bin' | 'tray';
  labelZh: string;
  labelEn: string;
}

export interface RealArmRequirements {
  templateId: string;
  customAssetId?: string;
  customAssetName?: string;
  robot: RobotId;
  toolId: ToolId;
  usesVision: boolean;
  visionMode: SandboxVisionMode;
  targetLabel: string | null;
  requiredCapabilities: string[];
  requiredPoses: RequiredPoseSpec[];
  requiredHardwareIo: string[];
  usesPolicy: boolean;
  hardwareReady: boolean;
  keepoutBoxes: Array<{
    name: string;
    min_m: [number, number, number];
    max_m: [number, number, number];
  }>;
  firstRunSpeedScale: number;
  firstRunLinearMps: number;
}

export interface ArmdProbeResult {
  reachable: boolean;
  apiBaseUrl: string;
  mixedContentBlocked?: boolean;
  error?: string;
  robot?: RobotId | null;
  dof?: number;
  armDof?: number;
  capabilities: Record<string, any>;
  activeTool?: ActiveToolInfo | null;
  safety?: {
    physical_estop: boolean;
    limits?: any;
    raw?: any;
  };
  poses: Array<{ name: string; positions?: number[] }>;
  keepoutCount: number;
  observation?: {
    safety_state?: string;
    is_torqued?: boolean;
    fault?: any;
    lease_owner?: string | null;
    lease_busy?: boolean;
    positions?: number[];
  };
}

export interface ArmdDetectionHit {
  label: string;
  score: number;
  box_norm: [number, number, number, number];
  frame_id?: number;
  ts_ms?: number;
}

export interface ArmdDetectionResult {
  ok: boolean;
  detections: ArmdDetectionHit[];
  allLabels: string[];
  frameId?: number;
  tsMs?: number;
  error?: string;
}

export type PreflightCheckStatus = 'pass' | 'warn' | 'block';

export interface PreflightCheckItem {
  id: string;
  status: PreflightCheckStatus;
  titleZh: string;
  titleEn: string;
  detailZh: string;
  detailEn: string;
  fixZh?: string;
  fixEn?: string;
}

export interface PreflightEvaluation {
  items: PreflightCheckItem[];
  blockers: PreflightCheckItem[];
  canSyncProfile: boolean;
  canTeachPoses: boolean;
  canRunFirstCycle: boolean;
}

export interface SandboxPatch {
  templateId?: SandboxTemplateId;
  scene?: Partial<SandboxSceneSpec>;
  blocks?: SandboxBlock[];
  toolId?: ToolId;
  speedScale?: number;
  linearSpeedMps?: number;
  viaPointZ?: number;
  dwellS?: number;
  ngSorting?: boolean;
  keepoutActive?: boolean;
  collisionGuard?: boolean;
}

export interface VisionIonBudget {
  totalMb: number;
  usedMb: number;
  baseMb: number;
  reserveMb: number;
  remainingMb: number;
  exceeded: boolean;
  items: Array<{ label: string; mb: number }>;
}

export interface KeepoutBoxSpec {
  name: string;
  min: [number, number, number];
  max: [number, number, number];
  min_m?: [number, number, number];
  max_m?: [number, number, number];
}

export interface WayPointSpec {
  name?: string;
  pose?: string;
  xyz?: [number, number, number];
  rpy?: [number, number, number];
  speed_mps?: number;
  speed_scale?: number;
  auto_yaw?: boolean;
  include_tool_tcp?: boolean;
  action?: 'move' | 'grip_close' | 'grip_open' | 'suction_on' | 'suction_off' | 'dwell' | 'io_set';
  dwell_s?: number;
  io?: Record<string, boolean | number>;
}

export interface GeomMeta {
  id: number;
  name: string;
  bodyName?: string;
  type: number; // MuJoCo mjtGeom (0=plane, 2=sphere, 3=capsule, 5=cylinder, 6=box, 7=mesh)
  typeName?: string;
  size: [number, number, number] | number[];
  rgba: [number, number, number, number];
  bodyId: number;
  group: number;
  contype: number;
  conaffinity: number;
  meshId: number;
  meshVert?: Float32Array; // baked vertices if type === 7 (length = vertnum * 3)
  meshFace?: Int32Array; // baked triangle indices if type === 7 (length = facenum * 3)
  pos?: [number, number, number];
  quat?: [number, number, number, number];
  hidden?: boolean;
  isTool?: boolean;
  isIndicator?: boolean;
  isFloor?: boolean;
  isObstacle?: boolean;
}

export interface GuardStatus {
  following_error: boolean;
  following_error_joint?: number | null;
  collision: boolean;
  collision_fault: boolean;
  collision_hold: boolean;
  torque_hold: boolean;
  fault?: string | null;
  code?: string | null;
  simulation_s: number;
}

export interface SafetyProfileInfo {
  dof: number;
  arm_dof: number;
  model_offsets_rad: number[];
  limits?: any;
  workspace?: any;
  camera_mount?: any;
  speed_cap?: any;
  action_speed_max?: {
    linear_mps: number;
    angular_rps: number;
  };
  following_error?: any;
  collision?: any;
  torque_guard?: any;
  physical_estop?: boolean;
}

export interface JobRunConfig {
  programId?: string;
  toolId: ToolId;
  speedScale: number;
  linearSpeedMps: number;
  keepoutActive: boolean;
  viaPointZ?: number;
  dwellS?: number;
  ngSorting?: boolean;
  collisionGuard?: boolean;
  policyEnabled?: boolean;
  taughtPoses?: Record<string, number[]>;
  visionPreset?: VisionPresetId;
  visionPipeline?: VisionPipelineSpec;
  robot?: RobotId;
  sandboxWorkflow?: SandboxWorkflowSpec;
  sandboxScene?: SandboxSceneSpec;
  sandboxBlocks?: SandboxBlock[];
  customKeepoutBoxes?: KeepoutBoxSpec[];
  requiredHardwareIo?: string[];
  pathMode?: 'bypass' | 'direct_high';
  onNg?: 'sort_ng' | 'drop_stop' | 'hold_only';
  actReplanEvery?: number;
  actEnsembleK?: number;
}

export interface LevelControls {
  toolSelector?: boolean;
  speedSliders?: boolean;
  keepoutToggle?: boolean;
  viaPointZ?: boolean;
  dwellSlider?: boolean;
  ngSorting?: boolean;
  collisionGuard?: boolean;
  policyToggle?: boolean;
  visionSelector?: boolean;
  visionComposer?: boolean;
}

export interface LevelPassCriteria {
  maxCycleTimeS?: number;
  minUph?: number;
  requirePassIo?: boolean;
  requireTaskCompleted?: boolean;
  requireNoCollision?: boolean;
  requireNoHold?: boolean;
  requireNgSorted?: boolean;
  customCheck?: (result: EpisodeRunResult) => boolean;
}

export interface LevelSiGuide {
  phase: 'hardware' | 'cell' | 'deploy';
  problemZh: string;
  problemEn: string;
  focusZh: string;
  focusEn: string;
  goalZh: string;
  goalEn: string;
  takeawayZh: string;
  takeawayEn: string;
  realScenesZh: string;
  realScenesEn: string;
  sandboxTemplateId?: string;
}

export interface LevelSpec {
  id: string;
  index: number;
  titleZh: string;
  titleEn: string;
  subtitleZh: string;
  subtitleEn: string;
  industrialScenarioZh: string;
  industrialScenarioEn: string;
  siGuide?: LevelSiGuide;
  bundlePath: string;
  initialConfig: JobRunConfig;
  recommendedConfig: Partial<JobRunConfig>;
  controls: LevelControls;
  passCriteria: LevelPassCriteria;
  unlockedSlots?: LoadoutSlotId[];
  autoOpenSlot?: LoadoutSlotId;
}

export interface SandboxTemplateSpec {
  id: SandboxTemplateId;
  nameZh: string;
  nameEn: string;
  shortNameZh?: string;
  shortNameEn?: string;
  descriptionZh: string;
  descriptionEn: string;
  bundlePath: string;
  robot: RobotId;
  defaultTool: ToolId;
  recommendedTools: ToolId[];
  initialConfig: JobRunConfig;
}

export interface BomLineItem {
  category: 'Robot' | 'End-Effector' | 'Vision' | 'Compute' | 'Vision & Compute' | 'Safety' | 'Accessories';
  sku: string;
  nameZh: string;
  nameEn: string;
  qty: number;
  unitPriceRmb: number;
  unitPriceUsd: number;
  required: boolean;
  reasonZh: string;
  reasonEn: string;
}

export interface FeasibilitySummary {
  uph: number;
  cycleTimeS: number;
  safetyMargin: 'Pass' | 'Warn' | 'Fail';
  pass: boolean;
  recommendations: Array<{ zh: string; en: string }>;
  bom: BomLineItem[];
  totalCostRmb: number;
  totalCostUsd: number;
  disclaimer: string;
  effectiveLinearMps?: number;
}

export interface EpisodeRunResult {
  success: boolean;
  code?: FailureCode | null;
  message?: string;
  cycleTimeS: number;
  simTimeS: number;
  stagesCompleted: Record<string, boolean>;
  collisionOccurred: boolean;
  torqueHoldOccurred: boolean;
  finalIo: Record<string, boolean | number>;
  trajectorySamples?: number;
  telemetry?: any;
  failureVisual?: FailureVisualSpec | null;
  failedBlockId?: string;
  failedBlockIndex?: number;
}

export interface SimSnapshot {
  seq: number;
  simTimeS: number;
  positions: number[];
  targetPositions?: number[];
  tcp: [number, number, number];
  objects: Record<
    string,
    {
      pos: [number, number, number];
      quat: [number, number, number, number];
      grasped: boolean;
    }
  >;
  task?: {
    completed: boolean;
    success: boolean;
    score: number;
    current_stage: string | null;
    stages: Record<string, boolean>;
  } | null;
  io: Record<string, boolean | number>;
  guardStatus?: GuardStatus | null;
  policy?: {
    name: string;
    enabled: boolean;
    steps: number;
  } | null;
  leaseHolder?: string | null;
  leaseBusy?: boolean;
  attachedObject?: string | null;
  geomPos?: Float32Array; // flat ngeom * 3 world positions (m)
  geomMat?: Float32Array; // flat ngeom * 9 row-major rotation matrices from d.geom_xmat
  camPos?: [number, number, number]; // policy_cam position if present in scene
  camMat?: number[]; // policy_cam 9-float rotation matrix from d.cam_xmat
  policyDebug?: {
    predictedXY?: [number, number];
    actualXY?: [number, number];
    mass?: number;
    step?: number;
  } | null;
}

export interface BundleFile {
  format: 'rebot-playground-bundle/v1';
  bundle_id: string;
  robot: RobotId;
  scene_id: string;
  tool_id: string;
  mjcf_xml: string;
  scene_manifest: any;
  tool_manifest: ToolManifest | Record<string, any> | null;
  policy_manifest?: any;
  model_onnx_rel?: string;
  base_xml?: string;
  scene_world_xml?: string | null;
  tool_packs?: Record<string, { config_digest?: string; tool_manifest?: ToolManifest | Record<string, any>; tool_xml?: string; tool_preset?: string }>;
  mesh_files?: string[];
  bundle_url?: string;
}

export interface BatchRunResult {
  runs: number;
  passed: number;
  meanCycleTimeS: number;
  uph: number;
  ngSortedCorrectly: number;
  safetyMargin: 'Pass' | 'Warn' | 'Fail';
  results: EpisodeRunResult[];
}

export interface DualCameraFramePayload {
  kind: 'dual';
  width: number;
  height: number;
  left: Uint8Array;
  right: Uint8Array;
}

export type CameraFrameResult = Uint8Array | DualCameraFramePayload | null;

export type PolicyCameraProvider = () => CameraFrameResult | Promise<CameraFrameResult>;

export interface SimAdapter {
  readonly mode: SimMode;
  init(baseUrl: string, options?: { apiBaseUrl?: string }): Promise<void>;
  loadBundle(bundle: BundleFile, seed?: number, opts?: { skipRemoteActivate?: boolean }): Promise<void>;
  reset(seed?: number): Promise<void>;
  setConfig(config: JobRunConfig): Promise<void>;
  setIo(channel: string, value: boolean | number): Promise<void>;
  runCycle(onProgress?: (snapshot: SimSnapshot) => void): Promise<EpisodeRunResult>;
  stop(): Promise<void>;
  getSnapshot(): Promise<SimSnapshot | null>;
  getGeomMetas(): Promise<GeomMeta[]>;
  destroy(): Promise<void>;
  preemptLease?(): Promise<void>;
  getGhostTrajectory?(config: JobRunConfig): Promise<Array<[number, number, number]>>;
  runBatch?(runs: number, onRunDone?: (runIndex: number, result: EpisodeRunResult) => void): Promise<BatchRunResult>;
  setCameraFrameProvider?(fn: PolicyCameraProvider | null): void;
  onGeomMetasUpdated?(cb: ((metas: GeomMeta[]) => void) | null): void;
}
