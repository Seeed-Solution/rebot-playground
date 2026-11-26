import { execFileSync } from 'node:child_process';
import crypto from 'node:crypto';
import fs from 'node:fs';
import path from 'node:path';
import { strFromU8, unzipSync } from 'fflate';
import { describe, expect, it, vi } from 'vitest';

import { ArmdLiveAdapter } from '../src/adapters/ArmdLiveAdapter.ts';
import {
  assemblePolicyInputWithEmbedding,
  assembleTemporalClipTensor,
  assertWasmOnnxPolicySupported,
  createWorkerMessageHandler,
  denormalizePolicyAction,
  EmbeddingWindowBuffer,
  parsePreprocessConfig,
  PhysicsEngineWorker,
  preprocessFrameForEncoder,
  validateVideoEmbeddingManifest,
} from '../src/engine/physics.worker.ts';
import { StaticWasmAdapter } from '../src/adapters/StaticWasmAdapter.ts';
import type {
  EpisodeRunResult,
  JobRunConfig,
  KeepoutBoxSpec,
  SandboxBlock,
  SandboxPatch,
  SandboxSceneSpec,
  SandboxTemplateId,
  SandboxWorkflowSpec,
} from '../src/adapters/types.ts';
import {
  installSandboxBridge,
  SANDBOX_BRIDGE_PROTOCOL,
  type SandboxArtifactExport,
  type SandboxBridgeController,
  type SandboxBridgeEvent,
  type SandboxBridgeResponse,
  type SandboxStateSnapshot,
} from '../src/adapters/sandboxBridge.ts';
import { ArmdCoreWasm } from '../src/engine/armdCore.ts';
import { ensureFailureVisual } from '../src/engine/failureCatalog.ts';
import {
  applyWorkflowStepPatch,
  computeDynamicClearance,
  computeFeasibilityAndBom,
  computeVisionIonBudget,
  defaultWorkflowForTemplate,
  derivePickVisionFromConfig,
  evaluateLevelPass,
  getLevel,
  getTemplate,
  inferFaultSlots,
  LEVELS,
  presetToPipeline,
  resolveVisionPipeline,
  SANDBOX_TEMPLATES,
  SG2002_ION,
  syncWorkflowFromSlotPatch,
} from '../src/engine/levels.ts';
import {
  SCENE_PREVIEWS,
  computePreviewDynamicTrajectory,
  computePreviewGhostTrajectory,
  getScenePreviewSnapshot,
} from '../src/engine/scenePreviews.ts';
import {
  CUSTOM_KEEPOUT_GEOM_PREFIX,
  MAX_KEEPOUT_BOXES,
  blocksToJobConfigPatch,
  createSandboxBlock,
  defaultBlocksForTemplate,
  defaultSandboxSceneForTemplate,
  getTemplateSandboxCapabilities,
  normalizeSandboxSceneForTemplate,
  patchSceneWorldXmlAndKeepouts,
  SANDBOX_SCENE_PRESETS,
  syncBlocksFromSlotPatch,
  validateSandboxPatch,
} from '../src/engine/sandboxSpec.ts';
import {
  buildDeployProfileJson,
  buildFeasibilityReportMd,
  buildPython38MainPy,
  buildReadmeDeployMd,
  createJobBundleZip,
  defaultPosesForRobot,
  generateSandboxPythonScript,
} from '../src/exporter/zipExporter.ts';
import { getLang, setLang, t, type StringKey } from '../src/i18n/index.ts';
import {
  clearFunnelEvents,
  getFunnelEvents,
  recordFunnelEvent,
} from '../src/telemetry/funnel.ts';
import { ALL_CONTROLS, buildSlotControls } from '../src/ui/Controls.ts';
import { buildSandboxWorkbench, openPythonScriptModal } from '../src/ui/SandboxWorkbench.ts';
import { buildVisionPanel } from '../src/ui/VisionPanel.ts';
import { buildWorkflowComposer } from '../src/ui/WorkflowComposer.ts';

describe('ArmdCoreWasm FFI & Safety Guards', () => {
  const publicWasmPath = path.resolve(__dirname, '../public/wasm/armd_core.wasm');
  const targetWasmPath =
    process.env.ARMD_WASM_PATH ||
    path.resolve(__dirname, '../../rebot-armd-public/target/wasm32-unknown-unknown/release/armd.wasm');
  const wasmPath = fs.existsSync(publicWasmPath)
    ? publicWasmPath
    : fs.existsSync(targetWasmPath)
      ? targetWasmPath
      : null;

  it('runs live FFI tests or gracefully skips if armd.wasm unbuilt', async () => {
    if (!wasmPath) {
      console.log('Skipping ArmdCoreWasm live FFI tests (armd.wasm unbuilt)');
      return;
    }

    const wasmBytes = fs.readFileSync(wasmPath);
    const armd = await ArmdCoreWasm.loadFromBytes(wasmBytes);

    // 1. Version
    const ver = await armd.version();
    expect(ver.ok).toBe(true);
    expect(ver.core_version).toBe(1);

    // 2. Profile initialization for B601-DM
    const prof = await armd.initProfile('b601dm');
    expect(prof.ok).toBe(true);
    expect(prof.profile?.dof).toBe(7);
    expect(prof.profile?.arm_dof).toBe(6);
    expect(prof.profile?.model_offsets_rad).toEqual([0, 0, 0, 0, 0, -Math.PI / 2]);

    // 3. Forward Kinematics
    const fk = await armd.fkPose([0, 0, 0, 0, 0, 0]);
    expect(fk.ok).toBe(true);
    expect(fk.xyz).toHaveLength(3);
    expect(fk.rot_mat).toBeDefined();

    // 4. Keepout Boxes
    const ko = await armd.setKeepout([
      { name: 'test_wall', min: [0.1, -0.1, 0.0], max: [0.3, 0.1, 0.2] },
    ]);
    expect(ko.ok).toBe(true);
    expect(ko.workspace_revision).toBeGreaterThanOrEqual(1);

    // 5. Tool Envelope
    const env = await armd.setToolEnvelope([0, 0, 0.05], [[0.03, 0.02, 0.005]]);
    expect(env.ok).toBe(true);
    expect(env.workspace_revision).toBeGreaterThanOrEqual(2);

    // 6. Workspace Check
    const ws = await armd.checkWorkspace([0, 0, 0, 0, 0, 0, 0]);
    expect(ws.ok).toBe(true);
    expect(typeof ws.violated).toBe('boolean');

    // Clear keepout boxes so nominal workspace trajectory is unobstructed
    await armd.setKeepout([]);

    // 7. Cartesian Planning & Path Sampling (using nominal safe pose)
    const inspectQ = [0.0, -1.167, -1.565, 1.435, 0.0, Math.PI / 2];
    const inspectFk = await armd.fkPose(inspectQ);
    expect(inspectFk.ok).toBe(true);
    expect(inspectFk.xyz).toBeDefined();

    const plan = await armd.planCartesian({
      q0_motor: inspectQ,
      goal: { xyz: [inspectFk.xyz![0] + 0.03, inspectFk.xyz![1], inspectFk.xyz![2]] },
      speed_mps: 0.04,
      speed_scale: 0.5,
    });
    expect(plan.ok).toBe(true);
    expect(plan.path_id).toBeGreaterThan(0);
    expect(plan.duration_s).toBeGreaterThan(0);

    const sample = await armd.samplePath(plan.path_id!, 0.1);
    expect(sample.ok).toBe(true);
    expect(sample.q_motor).toHaveLength(7);

    // 8. Safety Guards
    const reset = await armd.resetGuards();
    expect(reset.ok).toBe(true);

    const guard = await armd.stepGuards({
      dt_s: 0.016,
      torqued: true,
      q_cmd: [0, 0, 0, 0, 0, 0, 0],
      q_meas: [0, 0, 0, 0, 0, 0, 0],
      torques_nm: [0, 0, 0, 0, 0, 0, 0],
      collision_enabled: false,
    });
    expect(guard.ok).toBe(true);
    expect(guard.following_error).toBe(false);

    // 9. Synchronous counterparts (*Sync) for hot simulation loops
    const verSync = armd.versionSync();
    expect(verSync.ok).toBe(true);
    expect(verSync.core_version).toBe(1);

    const fkSync = armd.fkPoseSync([0, 0, 0, 0, 0, 0]);
    expect(fkSync.ok).toBe(true);
    expect(fkSync.xyz).toHaveLength(3);

    const guardSync = armd.stepGuardsSync({
      dt_s: 0.016,
      torqued: true,
      q_cmd: [0, 0, 0, 0, 0, 0, 0],
      q_meas: [0, 0, 0, 0, 0, 0, 0],
      torques_nm: [0, 0, 0, 0, 0, 0, 0],
      collision_enabled: false,
    });
    expect(guardSync.ok).toBe(true);
    expect(guardSync.following_error).toBe(false);
    expect(guard.collision).toBe(false);

    // 9. Memory safety loop: verify memory.grow and detached buffers don't crash
    for (let i = 0; i < 20; i++) {
      const res = await armd.checkWorkspace([0, 0, 0, 0, 0, 0, 0]);
      expect(res.ok).toBe(true);
    }
  });
});

describe('Levels & BOM Feasibility Calculation', () => {
  it('defines the 5 industrial campaign levels correctly', () => {
    expect(LEVELS).toHaveLength(5);
    LEVELS.forEach((lvl, idx) => {
      expect(lvl.index).toBe(idx + 1);
      expect(lvl.bundlePath).toContain(`level${idx + 1}`);
      expect(lvl.titleZh).toBeTruthy();
      expect(lvl.titleEn).toBeTruthy();
    });

    // Check level misconfigurations for instructive user learning
    const l1 = getLevel(1)!;
    expect(l1.id).toBe('level1_coffee');
    expect(l1.unlockedSlots).toEqual(['tool']);
    expect(l1.autoOpenSlot).toBe('tool');
    expect(l1.initialConfig.toolId).toBe('default');
    expect(l1.recommendedConfig.toolId).toBe('wide_cup_gripper');

    const l2 = getLevel(2)!;
    expect(l2.id).toBe('level2_vision');
    expect(l2.unlockedSlots).toEqual(['tool', 'vision']);
    expect(l2.autoOpenSlot).toBe('vision');
    expect(l2.initialConfig.toolId).toBe('wide_cup_gripper');
    expect(l2.initialConfig.visionPreset).toBe('blind');
    expect(l2.recommendedConfig.visionPreset).toBe('yolo_detect');

    const l3 = getLevel(3)!;
    expect(l3.id).toBe('level3_pcb');
    expect(l3.unlockedSlots).toEqual(['tool', 'motion', 'safety']);
    expect(l3.autoOpenSlot).toBe('motion');
    expect(l3.initialConfig.viaPointZ).toBe(0.04);
    expect(l3.initialConfig.speedScale).toBe(0.9);
    expect(l3.recommendedConfig.viaPointZ).toBe(0.11);
    expect(l3.recommendedConfig.speedScale).toBe(0.35);

    const l4 = getLevel(4)!;
    expect(l4.id).toBe('level4_inspection');
    expect(l4.unlockedSlots).toEqual(['tool', 'motion', 'safety']);
    expect(l4.initialConfig.dwellS).toBe(0.1);
    expect(l4.initialConfig.ngSorting).toBe(false);

    const l5 = getLevel(5)!;
    expect(l5.id).toBe('level5_policy');
    expect(l5.unlockedSlots).toEqual(['tool', 'vision', 'motion', 'safety']);
    expect(l5.autoOpenSlot).toBe('vision');
    expect(l5.initialConfig.policyEnabled).toBe(false);
    expect(l5.recommendedConfig.policyEnabled).toBe(true);
  });

  it('defines the 6 sandbox templates correctly', () => {
    expect(SANDBOX_TEMPLATES).toHaveLength(6);
    const tmplIds = SANDBOX_TEMPLATES.map((t) => t.id);
    expect(tmplIds).toEqual([
      'template_coffee',
      'template_pcb',
      'template_so101_pick',
      'template_screwdriver',
      'template_module_assembly',
      'template_dual_cable',
    ]);

    const coffeeTmpl = getTemplate('template_coffee')!;
    expect(coffeeTmpl.defaultTool).toBe('wide_cup_gripper');
  });

  it('computes UPH, safety margin, and BOM correctly', () => {
    const config: JobRunConfig = {
      toolId: 'suction',
      speedScale: 0.3,
      linearSpeedMps: 0.04,
      keepoutActive: true,
      policyEnabled: false,
    };

    const successResult: EpisodeRunResult = {
      success: true,
      code: null,
      cycleTimeS: 12.0,
      simTimeS: 12.0,
      stagesCompleted: { stage1: true },
      collisionOccurred: false,
      torqueHoldOccurred: false,
      finalIo: {},
    };

    const summary = computeFeasibilityAndBom(config, successResult, getLevel(3));
    expect(summary.uph).toBe(300); // 3600 / 12 = 300
    expect(summary.safetyMargin).toBe('Pass');
    expect(summary.pass).toBe(true);
    expect(summary.bom.length).toBeGreaterThanOrEqual(4);
    expect(summary.bom.some((b) => b.category === 'Vision & Compute' && b.sku === 'SEEED-102991896')).toBe(true);
    expect(summary.bom.some((b) => /J4012|reComputer|Jetson|110110145/i.test(`${b.sku} ${b.nameZh} ${b.nameEn}`))).toBe(false);
    expect(summary.totalCostRmb).toBe(14729);
    expect(summary.totalCostUsd).toBe(2052);

    // Level 1 wide_cup_gripper BOM (no J4012/Jetson)
    const l1Summary = computeFeasibilityAndBom(
      { ...config, toolId: 'wide_cup_gripper' },
      successResult,
      getLevel(1)
    );
    expect(l1Summary.totalCostRmb).toBe(14559);
    expect(l1Summary.totalCostUsd).toBe(2027);
    expect(l1Summary.bom.some((b) => /J4012|reComputer|Jetson|110110145/i.test(`${b.sku} ${b.nameZh} ${b.nameEn}`))).toBe(false);

    // template_so101_pick BOM (so-arm101 + default)
    const so101Summary = computeFeasibilityAndBom(
      { ...config, toolId: 'default' },
      successResult,
      getTemplate('template_so101_pick')!
    );
    expect(so101Summary.bom.map((b) => b.sku)).toEqual(
      expect.arrayContaining(['SEEED-102110750', 'SEEED-102991896', 'SEEED-114993610'])
    );
    expect(so101Summary.bom.some((b) => /J4012|reComputer|Jetson|110110145/i.test(`${b.sku} ${b.nameZh} ${b.nameEn}`))).toBe(false);
    expect(so101Summary.totalCostRmb).toBe(3168);
    expect(so101Summary.totalCostUsd).toBe(447);

    // Collision failure test
    const collisionResult: EpisodeRunResult = {
      ...successResult,
      success: false,
      code: 'COLLISION',
      collisionOccurred: true,
    };
    const failSummary = computeFeasibilityAndBom(config, collisionResult, getLevel(3));
    expect(failSummary.safetyMargin).toBe('Fail');
    expect(failSummary.pass).toBe(false);
    expect(failSummary.recommendations.some((r) => r.en.includes('Collision stop'))).toBe(true);
  });

  it('evaluateLevelPass on level2_vision fails with code === TIMEOUT when cycleTimeS > 300.0', () => {
    const lvl2 = getLevel(2)!;
    const baseResult: EpisodeRunResult = {
      success: true,
      code: null,
      cycleTimeS: 305.0,
      simTimeS: 305.0,
      stagesCompleted: { stage: true },
      collisionOccurred: false,
      torqueHoldOccurred: false,
      finalIo: {},
    };
    const evaluated = evaluateLevelPass(lvl2, baseResult);
    expect(evaluated.success).toBe(false);
    expect(evaluated.code).toBe('TIMEOUT');
    expect(evaluated.message).toContain('Cycle time');
  });

  it('computes SG2002 vision ION memory budget correctly', () => {
    expect(SG2002_ION.totalMb).toBe(62.9);
    expect(SG2002_ION.baseMb).toBe(21.5);
    expect(SG2002_ION.reserveMb).toBe(8.0);

    // 1. Blind / baseline
    const bBlind = computeVisionIonBudget({
      detector: 'none',
      depth: false,
      maskFocus: false,
      onnxServo: false,
    });
    expect(bBlind.usedMb).toBe(29.5); // 21.5 + 8.0
    expect(bBlind.remainingMb).toBe(33.4); // 62.9 - 29.5
    expect(bBlind.exceeded).toBe(false);

    // 2. YOLO Detect + ONNX Servo (fit in memory)
    const bYoloServo = computeVisionIonBudget({
      detector: 'yolo_detect',
      depth: false,
      maskFocus: false,
      onnxServo: true,
    });
    expect(bYoloServo.usedMb).toBe(42.5); // 21.5 + 8.0 + 8.5 + 4.5
    expect(bYoloServo.remainingMb).toBe(20.4);
    expect(bYoloServo.exceeded).toBe(false);

    // 3. YOLO Segment + Depth (exceeds 62.9 MB budget)
    const bHeavy = computeVisionIonBudget({
      detector: 'yolo_segment',
      depth: true,
      maskFocus: false,
      onnxServo: false,
    });
    expect(bHeavy.usedMb).toBe(69.5); // 21.5 + 8.0 + 19.5 + 20.5
    expect(bHeavy.remainingMb).toBe(-6.6);
    expect(bHeavy.exceeded).toBe(true);
    const depthItem = bHeavy.items.find((it) => it.mb === SG2002_ION.depthMb);
    expect(depthItem?.label).toBe('Mono Depth (reCamera 2002w)');
    expect(depthItem?.label).not.toContain('Stereo');

    // 4. JobRunConfig input resolution
    const bCfg = computeVisionIonBudget({
      toolId: 'suction',
      speedScale: 0.3,
      linearSpeedMps: 0.04,
      keepoutActive: true,
      policyEnabled: true,
    });
    expect(bCfg.usedMb).toBe(42.5);
    expect(bCfg.exceeded).toBe(false);
  });

  it('infers fault slots accurately from failure codes and configurations', () => {
    const dummyCfg: JobRunConfig = {
      toolId: 'default',
      speedScale: 0.35,
      linearSpeedMps: 0.04,
      keepoutActive: true,
    };

    // 1. ION_BUDGET_EXCEEDED & POLICY_NOT_READY -> vision
    expect(inferFaultSlots('ION_BUDGET_EXCEEDED', dummyCfg)).toEqual(['vision']);
    expect(inferFaultSlots('POLICY_NOT_READY', dummyCfg)).toEqual(['vision']);

    // 2. TASK_UNSUPPORTED
    expect(inferFaultSlots('TASK_UNSUPPORTED', { ...dummyCfg, visionPreset: 'aruco' })).toEqual(['vision']);
    expect(
      inferFaultSlots('TASK_UNSUPPORTED', {
        ...dummyCfg,
        visionPipeline: { detector: 'yolo_detect', depth: false, maskFocus: true, onnxServo: false },
      })
    ).toEqual(['vision']);
    expect(inferFaultSlots('TASK_UNSUPPORTED', dummyCfg)).toEqual(['tool']);

    // 3. NOT_HOLDING
    // Level 1 Coffee with default tool -> tool
    expect(inferFaultSlots('NOT_HOLDING', dummyCfg, 'level1_coffee')).toEqual(['tool']);
    // Level 2 Vision with blind -> vision
    expect(
      inferFaultSlots(
        'NOT_HOLDING',
        { ...dummyCfg, toolId: 'wide_cup_gripper', visionPreset: 'blind' },
        'level2_vision'
      )
    ).toEqual(['vision']);
    // Level 5 Policy without policyEnabled -> vision
    expect(
      inferFaultSlots(
        'NOT_HOLDING',
        { ...dummyCfg, toolId: 'suction', policyEnabled: false },
        'level5_policy'
      )
    ).toEqual(['vision']);

    // 4. COLLISION / WORKSPACE_VIOLATION
    expect(
      inferFaultSlots(
        'COLLISION',
        { ...dummyCfg, viaPointZ: 0.04, keepoutActive: true },
        'level3_pcb'
      )
    ).toEqual(['motion']);
    expect(
      inferFaultSlots(
        'COLLISION',
        { ...dummyCfg, viaPointZ: 0.11, keepoutActive: false },
        'level3_pcb'
      )
    ).toEqual(['safety']);
    expect(
      inferFaultSlots(
        'COLLISION',
        { ...dummyCfg, viaPointZ: 0.04, keepoutActive: false },
        'level3_pcb'
      )
    ).toEqual(['motion', 'safety']);

    // 5. INVALID_COMMAND
    expect(
      inferFaultSlots('INVALID_COMMAND', { ...dummyCfg, dwellS: 0.1, ngSorting: true }, 'level4_inspection')
    ).toEqual(['motion']);
    expect(
      inferFaultSlots('INVALID_COMMAND', { ...dummyCfg, dwellS: 1.5, ngSorting: false }, 'level4_inspection')
    ).toEqual(['safety']);

    // 6. TIMEOUT
    expect(inferFaultSlots('TIMEOUT', dummyCfg)).toEqual(['motion']);
    expect(inferFaultSlots(null, dummyCfg)).toEqual([]);

    // 7. Sandbox templates: template_screwdriver, template_so101_pick & template_pcb
    expect(inferFaultSlots('NOT_HOLDING', { ...dummyCfg, toolId: 'default' }, 'template_screwdriver')).toEqual([
      'tool',
    ]);
    expect(inferFaultSlots('NOT_HOLDING', { ...dummyCfg, toolId: 'default' }, 'template_so101_pick')).toEqual([
      'tool',
    ]);
    expect(
      inferFaultSlots(
        'INVALID_COMMAND',
        { ...dummyCfg, keepoutActive: false, dwellS: 0.3, ngSorting: false },
        'template_pcb'
      )
    ).toEqual(['motion']);
  });

  it('ensureFailureVisual synthesizes typed FailureVisualSpec across fallback failure codes', () => {
    const baseFail: EpisodeRunResult = {
      success: false,
      code: null,
      cycleTimeS: 10.0,
      simTimeS: 10.0,
      stagesCompleted: {},
      collisionOccurred: false,
      torqueHoldOccurred: false,
      finalIo: {},
    };

    const timeoutRes = ensureFailureVisual({ ...baseFail, code: 'TIMEOUT' }, 'level2_vision');
    expect(timeoutRes.failureVisual?.archetype).toBe('process_unmet');
    expect(timeoutRes.failureVisual?.kind).toBe('cycle_timeout');

    const ikRes = ensureFailureVisual({ ...baseFail, code: 'IK_BRANCH_FLIP' }, 'level3_pcb');
    expect(ikRes.failureVisual?.archetype).toBe('process_unmet');
    expect(ikRes.failureVisual?.kind).toBe('kinematic_limit');

    const colRes = ensureFailureVisual(
      { ...baseFail, code: 'COLLISION', collisionOccurred: true },
      'level3_pcb'
    );
    expect(colRes.failureVisual?.archetype).toBe('collision_impact');
    expect(colRes.failureVisual?.kind).toBe('divider_collision');

    const wsRes = ensureFailureVisual({ ...baseFail, code: 'WORKSPACE_VIOLATION' }, 'level3_pcb');
    expect(wsRes.failureVisual?.archetype).toBe('keepout_violation');
    expect(wsRes.failureVisual?.kind).toBe('keepout_intercepted');

    const ionRes = ensureFailureVisual(
      {
        ...baseFail,
        code: 'ION_BUDGET_EXCEEDED',
        message: 'ION budget exceeded: 69.5 MB > 62.9 MB limit',
      },
      'level2_vision'
    );
    expect(ionRes.failureVisual?.archetype).toBe('resource_overflow');
    expect(ionRes.failureVisual?.kind).toBe('ion_oom');
    expect(ionRes.failureVisual?.detailEn).toContain('69.5 MB > 62.9 MB');

    const notHoldingRes = ensureFailureVisual({ ...baseFail, code: 'NOT_HOLDING' }, 'template_so101_pick');
    expect(notHoldingRes.failureVisual?.archetype).toBe('tool_mismatch');
    expect(notHoldingRes.failureVisual?.kind).toBe('grasp_slip');

    const keepoutUnarmedRes = ensureFailureVisual(
      {
        ...baseFail,
        code: 'INVALID_COMMAND',
        message: 'Safety keep-out zone disabled',
        finalIo: { keepout_active: false },
      },
      'level3_pcb'
    );
    expect(keepoutUnarmedRes.failureVisual?.archetype).toBe('keepout_violation');
    expect(keepoutUnarmedRes.failureVisual?.kind).toBe('keepout_unarmed');

    const templatePcbRes = ensureFailureVisual(
      {
        ...baseFail,
        code: 'INVALID_COMMAND',
        finalIo: { keepout_active: false },
      },
      'template_pcb',
      { toolId: 'suction', speedScale: 0.35, linearSpeedMps: 0.04, keepoutActive: false, dwellS: 0.3 }
    );
    expect(templatePcbRes.failureVisual?.archetype).toBe('process_unmet');
    expect(templatePcbRes.failureVisual?.kind).toBe('ict_dwell_short');

    const ioReadonlyRes = ensureFailureVisual({ ...baseFail, code: 'IO_READONLY' }, 'level4_inspection');
    expect(ioReadonlyRes.failureVisual).toBeUndefined();

    const planStaleRes = ensureFailureVisual({ ...baseFail, code: 'PLAN_STALE' }, 'level4_inspection');
    expect(planStaleRes.failureVisual).toBeUndefined();
  });

  it('evaluateLevelPass strictly respects priority hierarchy: physical faults -> task/IO criteria -> timing criteria', () => {
    const lvl4 = getLevel(4)!;

    // 1. Physical collision takes precedence over IO failure and timeout
    const colResult: EpisodeRunResult = {
      success: false,
      code: 'COLLISION',
      cycleTimeS: 120.0,
      simTimeS: 120.0,
      stagesCompleted: {},
      collisionOccurred: true,
      torqueHoldOccurred: false,
      finalIo: { fixture_test_pass: false },
    };
    const evalCol = evaluateLevelPass(lvl4, colResult);
    expect(evalCol.success).toBe(false);
    expect(evalCol.code).toBe('COLLISION');

    // 2. Torque hold takes precedence over IO failure and timeout
    const holdResult: EpisodeRunResult = {
      success: false,
      code: 'TORQUE_HOLD',
      cycleTimeS: 120.0,
      simTimeS: 120.0,
      stagesCompleted: {},
      collisionOccurred: false,
      torqueHoldOccurred: true,
      finalIo: { fixture_test_pass: false },
    };
    const evalHold = evaluateLevelPass(lvl4, holdResult);
    expect(evalHold.success).toBe(false);
    expect(evalHold.code).toBe('TORQUE_HOLD');

    // 3. IO failure takes precedence over timeout
    const ioResult: EpisodeRunResult = {
      success: true,
      code: null,
      cycleTimeS: 120.0,
      simTimeS: 120.0,
      stagesCompleted: { fixture_tested: true },
      collisionOccurred: false,
      torqueHoldOccurred: false,
      finalIo: { fixture_test_pass: false },
    };
    const evalIo = evaluateLevelPass(lvl4, ioResult);
    expect(evalIo.success).toBe(false);
    expect(evalIo.code).toBe('INVALID_COMMAND');
    expect(evalIo.message).toContain('fixture_test_pass');
  });

  it('computeDynamicClearance models slow, standard, lag-induced clip, and tight margin regimes', () => {
    const slow = computeDynamicClearance(0.11, 0.35, 0.04);
    expect(slow.cornerSagMm).toBe(0);
    expect(slow.effectiveMm).toBe(110);
    expect(slow.staticSafe).toBe(true);
    expect(slow.dynamicSafe).toBe(true);
    expect(slow.lagInducedClip).toBe(false);

    const std = computeDynamicClearance(0.11, 0.45, 0.06);
    expect(std.cornerSagMm).toBe(6);
    expect(std.effectiveMm).toBe(104);
    expect(std.dynamicSafe).toBe(true);
    expect(std.lagInducedClip).toBe(false);

    const lagClip = computeDynamicClearance(0.11, 0.90, 0.14);
    expect(lagClip.cornerSagMm).toBe(46);
    expect(lagClip.effectiveMm).toBe(64);
    expect(lagClip.staticSafe).toBe(true);
    expect(lagClip.dynamicSafe).toBe(false);
    expect(lagClip.lagInducedClip).toBe(true);
    expect(lagClip.servoOverloadRisk).toBe(true);

    const tight = computeDynamicClearance(0.08, 0.45, 0.06);
    expect(tight.cornerSagMm).toBe(6);
    expect(tight.effectiveMm).toBe(74);
    expect(tight.staticSafe).toBe(true);
    expect(tight.dynamicSafe).toBe(false);
    expect(tight.lagInducedClip).toBe(true);
  });
});

describe('Job Bundle Exporter (zipExporter)', () => {
  const level = getLevel(3)!;
  const config: JobRunConfig = {
    toolId: 'suction',
    speedScale: 0.25,
    linearSpeedMps: 0.035,
    keepoutActive: true,
    viaPointZ: 0.11,
    dwellS: 1.5,
    ngSorting: true,
  };

  it('builds valid deploy_profile.json conforming to rebot-deploy-profile/v1', () => {
    const profile = buildDeployProfileJson(config, level);
    expect(profile.format).toBe('rebot-deploy-profile/v1');
    expect(profile.robot).toBe('b601dm');
    expect(profile.tool_id).toBe('suction');
    expect(profile.motion.speed_scale).toBeLessThanOrEqual(0.3);
    expect(profile.motion.linear_speed_mps).toBeLessThanOrEqual(0.04);
    expect(profile.safety.keepout_boxes).toHaveLength(2);
    expect(profile.keepout_boxes).toHaveLength(2);
    expect(profile.keepout_boxes.map((b) => b.name)).toEqual(['divider_wall', 'aoi_column']);
    expect(profile.program.cycles).toBe(10);
    expect(profile.poses.home).toBeDefined();
    expect(defaultPosesForRobot('so-arm101').home).toHaveLength(6);
    expect(defaultPosesForRobot('b601dm').home).toHaveLength(7);
    expect(profile.vision).toBeDefined();
    expect(profile.vision.ion_limit_mb).toBe(62.9);
    expect(profile.vision.preset).toBeDefined();
  });

  it('builds Python 3.8 stdlib-only main.py adhering to safety standards', () => {
    const profile = buildDeployProfileJson(config, level);
    const py = buildPython38MainPy(profile);

    expect(py).toContain('from rebot import ActionFailed, Arm, ArmFaultError, RebotError');
    expect(py).toContain('"speed_scale": 0.25');
    expect(py).toContain('"linear_speed_mps": 0.035');
    expect(py).toContain('"vision_preset":');
    expect(py).toContain('"ion_budget_mb":');
    expect(py).toContain('with Arm(');
    expect(py).toContain('arm.guard(');
    expect(py).toContain('arm.feed()');
    expect(py).toContain('arm.wait_until_clear(');
    expect(py).toContain('for cycle in range(');
  });

  it('builds SO-ARM101 deploy profile with auto_yaw and estop warning', () => {
    const soLevel = { ...level, robot: 'so-arm101' as const };
    const soConfig: JobRunConfig = { ...config, robot: 'so-arm101' };
    const profile = buildDeployProfileJson(soConfig, soLevel);
    expect(profile.robot).toBe('so-arm101');
    expect(profile.safety.physical_estop).toBe(false);
    expect(profile.safety.hardware.physical_estop).toBe(false);
    expect(profile.poses.home).toHaveLength(6);

    const py = buildPython38MainPy(profile);
    expect(py).toContain('auto_yaw=True');
    expect(py).toMatch(/physical e-stop/i);
  });

  it('buildDeployProfileJson preserves bundle keepout_boxes and generates scene-appropriate programs', () => {
    const b4 = JSON.parse(fs.readFileSync(path.resolve(process.cwd(), 'public/bundles/level4_inspection/bundle.json'), 'utf8'));
    const b5 = JSON.parse(fs.readFileSync(path.resolve(process.cwd(), 'public/bundles/level5_policy/bundle.json'), 'utf8'));

    const lvl4 = getLevel(4)!;
    const cfg4: JobRunConfig = { toolId: 'suction', speedScale: 0.3, linearSpeedMps: 0.04, keepoutActive: true, dwellS: 1.5 };
    const prof4 = buildDeployProfileJson(cfg4, lvl4, undefined, b4);
    expect(prof4.keepout_boxes).toHaveLength(2);
    expect(prof4.safety.keepout_boxes).toHaveLength(2);

    const lvl5 = getLevel(5)!;
    const cfg5: JobRunConfig = { toolId: 'suction', speedScale: 0.3, linearSpeedMps: 0.04, keepoutActive: true, policyEnabled: true };
    const prof5 = buildDeployProfileJson(cfg5, lvl5, undefined, b5);
    expect(prof5.keepout_boxes).toHaveLength(1);
    expect(prof5.safety.keepout_boxes).toHaveLength(1);

    const py5 = buildPython38MainPy(prof5);
    expect(py5).toContain('[POLICY] Closed-loop ONNX vision guidance');
    expect(py5).toContain('detect');

    // Distinct scene-appropriate programs
    const pyCoffee = buildPython38MainPy(buildDeployProfileJson({ toolId: 'wide_cup_gripper', speedScale: 0.3, linearSpeedMps: 0.04, keepoutActive: true }, getLevel(1)!));
    expect(pyCoffee).toContain('brew');

    const pyL3 = buildPython38MainPy(buildDeployProfileJson({ toolId: 'suction', speedScale: 0.3, linearSpeedMps: 0.04, keepoutActive: true, viaPointZ: 0.11 }, getLevel(3)!));
    expect(pyL3).toContain('vacuum');
    expect(pyL3).toContain('(0.192, -0.10, 0.110)');
    expect(pyL3).toContain('(0.192, -0.01, 0.110)');
    expect(pyL3).toContain('arm.wait_until_clear');

    const profL3 = buildDeployProfileJson({ toolId: 'suction', speedScale: 0.3, linearSpeedMps: 0.04, keepoutActive: true, viaPointZ: 0.11 }, getLevel(3)!);
    expect(profL3.keepout_boxes.map((b) => b.name)).toEqual(['divider_wall', 'aoi_column']);
    expect(profL3.safety.keepout_boxes?.map((b) => b.name)).toEqual(['divider_wall', 'aoi_column']);

    const pyL4 = buildPython38MainPy(prof4);
    expect(pyL4.toLowerCase()).toContain('fixture');
    expect(pyL4.toLowerCase()).toContain('pass');

    const pySo101 = buildPython38MainPy(buildDeployProfileJson({ toolId: 'default', speedScale: 0.3, linearSpeedMps: 0.04, keepoutActive: false }, getTemplate('template_so101_pick')!));
    expect(pySo101).toContain('auto_yaw=True');

    const pyScrewdriver = buildPython38MainPy(buildDeployProfileJson({ toolId: 'screwdriver', speedScale: 0.3, linearSpeedMps: 0.04, keepoutActive: false }, getTemplate('template_screwdriver')!));
    expect(pyScrewdriver).toContain('spindle');
  });

  it('buildPython38MainPy propagates set_tool_io HTTP errors and validates REBOT_FIXTURE_RESULT in ("PASS", "NG")', () => {
    const lvl4 = getLevel(4)!;
    const cfg4: JobRunConfig = { toolId: 'suction', speedScale: 0.3, linearSpeedMps: 0.04, keepoutActive: true, dwellS: 1.5, ngSorting: true };
    const prof4 = buildDeployProfileJson(cfg4, lvl4);
    const py = buildPython38MainPy(prof4);

    expect(py).toContain('def set_tool_io(name: str, value):');
    expect(py).toContain('except urllib.error.HTTPError as err:');
    expect(py).toContain('raise RuntimeError(f"HTTP {err.code} posting IO \'{name}\' to {target}: {err.reason}") from err');
    expect(py).toContain('def get_sim_io() -> dict:');
    expect(py).toContain('if fixture_env not in ("PASS", "NG"):');
    expect(py).toContain('raise ActionFailed("INVALID_COMMAND", "Defective NG board detected with NG sorting disabled")');
  });

  it('builds feasibility_report.md and README_DEPLOY.md', () => {
    const profile = buildDeployProfileJson(config, level);
    const summary = computeFeasibilityAndBom(
      config,
      {
        success: true,
        code: null,
        cycleTimeS: 15.0,
        simTimeS: 15.0,
        stagesCompleted: {},
        collisionOccurred: false,
        torqueHoldOccurred: false,
        finalIo: {},
      },
      level
    );

    const report = buildFeasibilityReportMd(summary, profile);
    expect(report).toContain('reBot Cyclops Industrial Feasibility & Deployment Report');
    expect(report).toContain('240 UPH');
    expect(report).toContain('SEEED-102110756');
    expect(report).toContain('Onboard Edge Compute:');
    expect(report).toContain('reCamera 2002w');
    expect(report).not.toMatch(/J4012|Jetson|Edge Host/);

    const readme = buildReadmeDeployMd(profile);
    expect(readme).toContain('rebot-scene apply-profile deploy_profile.json --yes');
    expect(readme).toContain('/userdata/rebot-apps/');
    expect(readme).toContain('Seeed reCamera');
    expect(readme).toContain('192.168.42.1');
    expect(readme).not.toMatch(/J4012|Jetson|Edge Host/);
  });

  it('creates an unzippable job_bundle.zip with all 4 required files', () => {
    const profile = buildDeployProfileJson(config, level);
    const summary = computeFeasibilityAndBom(
      config,
      {
        success: true,
        code: null,
        cycleTimeS: 15.0,
        simTimeS: 15.0,
        stagesCompleted: {},
        collisionOccurred: false,
        torqueHoldOccurred: false,
        finalIo: {},
      },
      level
    );

    const zipBytes = createJobBundleZip(profile, summary);
    expect(zipBytes).toBeInstanceOf(Uint8Array);
    expect(zipBytes.length).toBeGreaterThan(500);

    const unzipped = unzipSync(zipBytes);
    const fileNames = Object.keys(unzipped);
    expect(fileNames.sort()).toEqual([
      'README_DEPLOY.md',
      'deploy_profile.json',
      'feasibility_report.md',
      'main.py',
    ]);

    const deployJson = JSON.parse(strFromU8(unzipped['deploy_profile.json']));
    expect(deployJson.format).toBe('rebot-deploy-profile/v1');
    expect(deployJson.tool_id).toBe('suction');
  });
});

describe('Privacy-safe Funnel Telemetry', () => {
  it('records funnel progression events without PII', () => {
    clearFunnelEvents();
    expect(getFunnelEvents()).toHaveLength(0);

    recordFunnelEvent('landing_view');
    recordFunnelEvent('level_start', { levelId: 'level1_coffee' });
    recordFunnelEvent('level_fail', { levelId: 'level1_coffee', failureCode: 'NOT_HOLDING' });
    recordFunnelEvent('level_pass', { levelId: 'level1_coffee', estimatedUph: 240 });
    recordFunnelEvent('bundle_export', { levelId: 'level1_coffee', toolId: 'wide_cup_gripper' });

    const events = getFunnelEvents();
    expect(events).toHaveLength(5);
    expect(events[0].event).toBe('landing_view');
    expect(events[2].failureCode).toBe('NOT_HOLDING');
    expect(events[3].estimatedUph).toBe(240);

    // Verify timestamp exists and no PII fields
    for (const ev of events) {
      expect(ev.timestamp).toBeTruthy();
      expect((ev as any).ip).toBeUndefined();
      expect((ev as any).email).toBeUndefined();
    }
  });
});

describe('ArmdLiveAdapter Relative URLs & Lease Logic', () => {
  it('resolves relative API and WS URLs cleanly without cross-origin leaks even at subpath', async () => {
    const origFetch = globalThis.fetch;
    const hadWs = 'WebSocket' in globalThis;
    const origWs = (globalThis as any).WebSocket;
    (globalThis as any).WebSocket = undefined;
    globalThis.fetch = (async () => ({ ok: false, status: 503, json: async () => ({}) }) as Response) as typeof fetch;

    try {
      const adapter = new ArmdLiveAdapter();
      expect(adapter.getApiBaseUrl()).toBe('http://127.0.0.1:8765');
      expect(adapter.resolveApiUrl('api/v1/sandbox/state')).toBe('http://127.0.0.1:8765/api/v1/sandbox/state');
      expect(adapter.resolveWsUrl()).toBe('ws://127.0.0.1:8765/api/v1/ws?obs_hz=10&auth=explicit');

      await adapter.init('./');

      const apiUrl = adapter.resolveApiUrl('api/v1/sandbox/state');
      expect(apiUrl).toBe('http://127.0.0.1:8765/api/v1/sandbox/state');

      const wsUrl = adapter.resolveWsUrl();
      expect(wsUrl).toBe('ws://127.0.0.1:8765/api/v1/ws?obs_hz=10&auth=explicit');
      expect(new URL(apiUrl).port).toBe(new URL(wsUrl).port);

      // Explicit override (:8080) & subpath resolution: in reverse proxy /armd-proxy/, api/v1 resolves under subpath while WS uses host:port
      const subAdapter = new ArmdLiveAdapter();
      await subAdapter.init('/rebot-cyclops/', { apiBaseUrl: 'http://127.0.0.1:8080' });
      expect(subAdapter.resolveApiUrl('api/v1/safety/describe')).toBe('http://127.0.0.1:8080/api/v1/safety/describe');
      expect(subAdapter.resolveWsUrl()).toBe('ws://127.0.0.1:8080/api/v1/ws?obs_hz=10&auth=explicit');

      const proxyAdapter = new ArmdLiveAdapter();
      await proxyAdapter.init('/rebot-cyclops/', { apiBaseUrl: 'https://robot.local:8080/armd-proxy' });
      expect(proxyAdapter.resolveApiUrl('api/v1/safety/describe')).toBe('https://robot.local:8080/armd-proxy/api/v1/safety/describe');
      expect(proxyAdapter.resolveWsUrl()).toBe('wss://robot.local:8080/armd-proxy/api/v1/ws?obs_hz=10&auth=explicit');

      // ?armdUrl= query override with explicit :8080 and subpath preserves original semantics
      const hadWin = 'window' in globalThis;
      const hadLoc = 'location' in globalThis;
      const origWin = (globalThis as any).window;
      const origLoc = (globalThis as any).location;
      try {
        const fakeLoc = {
          origin: 'http://127.0.0.1:5173',
          protocol: 'http:',
          hostname: '127.0.0.1',
          search: '?armdUrl=http%3A%2F%2F192.168.42.1%3A8080%2Fsub',
        };
        (globalThis as any).window = { location: fakeLoc };
        (globalThis as any).location = fakeLoc;

        const queryAdapter = new ArmdLiveAdapter();
        await queryAdapter.init('./');
        expect(queryAdapter.resolveApiUrl('api/v1/observation')).toBe('http://192.168.42.1:8080/sub/api/v1/observation');
        expect(queryAdapter.resolveWsUrl()).toBe('ws://192.168.42.1:8080/sub/api/v1/ws?obs_hz=10&auth=explicit');
      } finally {
        if (hadWin) (globalThis as any).window = origWin;
        else delete (globalThis as any).window;
        if (hadLoc) (globalThis as any).location = origLoc;
        else delete (globalThis as any).location;
      }
    } finally {
      globalThis.fetch = origFetch;
      if (hadWs) (globalThis as any).WebSocket = origWs;
      else delete (globalThis as any).WebSocket;
    }
  });

  it('handles WS lease flow: lease_rejected (LEASE_BUSY) -> preemptLease -> command -> action succeeded -> releaseLease', async () => {
    const origWs = globalThis.WebSocket;
    const origFetch = globalThis.fetch;

    try {
      globalThis.fetch = (async (url: any) => {
        const u = String(url);
        if (
          u.includes('api/v1/safety/describe') ||
          u.includes('api/v1/sandbox/state') ||
          u.includes('api/v1/observation')
        ) {
          return {
            ok: true,
            status: 200,
            json: async () => ({
              mode: 'sim',
              device: { follower: 'sim', dof: 7 },
              active_tool: 'default',
              epoch_id: 1,
              positions: [0, 0, 0, 0, 0, 0, 0],
            }),
          } as any;
        }
        return { ok: true, status: 200, json: async () => ({}) } as any;
      }) as any;

      let activeWsInstance: any = null;

      class MockWs {
        public static OPEN = 1;
        public static CLOSED = 3;
        public readyState = 1;
        public url: string;
        public onopen: any = null;
        public onmessage: any = null;
        public onerror: any = null;
        public onclose: any = null;
        public sent: any[] = [];
        private listeners: Record<string, Function[]> = {};

        constructor(url: string) {
          this.url = url;
          activeWsInstance = this;
          setTimeout(() => {
            this.dispatchEvent('open');
            if (this.onopen) this.onopen();
            this.respond({ type: 'epoch_sync', epoch_id: 1 });
          }, 0);
        }

        public addEventListener(type: string, fn: Function) {
          if (!this.listeners[type]) this.listeners[type] = [];
          this.listeners[type].push(fn);
        }

        public removeEventListener(type: string, fn: Function) {
          if (this.listeners[type]) {
            this.listeners[type] = this.listeners[type].filter((f) => f !== fn);
          }
        }

        public dispatchEvent(type: string, ev?: any) {
          if (this.listeners[type]) {
            this.listeners[type].forEach((fn) => fn(ev));
          }
        }

        public send(dataStr: string) {
          const msg = JSON.parse(dataStr);
          this.sent.push(msg);

          if (msg.type === 'acquire_lease') {
            if (msg.force) {
              this.respond({
                type: 'lease_granted',
                seq: msg.seq,
                generation: 1,
                client_id: msg.client_id,
              });
            } else {
              this.respond({
                type: 'lease_rejected',
                seq: msg.seq,
                error: 'controller_busy',
                holder: 'cockpit-session-1',
              });
            }
          } else if (msg.type === 'command') {
            if (msg.path.startsWith('/api/v1/action/')) {
              this.respond({
                type: 'command_ack',
                request_id: msg.request_id,
                ok: true,
                action_id: 42,
                duration_s: 0.1,
              });
              setTimeout(() => {
                this.respond({
                  positions: [0, 0, 0, 0, 0, 0, 0],
                  action: { id: 42, kind: 'action', state: 'done', holding: true },
                });
              }, 5);
            } else {
              this.respond({
                type: 'command_ack',
                request_id: msg.request_id,
                ok: true,
              });
            }
          } else if (msg.type === 'release_lease') {
            this.respond({ type: 'lease_released' });
          }
        }

        public respond(obj: any) {
          const ev = { data: JSON.stringify(obj) };
          if (this.onmessage) this.onmessage(ev);
          this.dispatchEvent('message', ev);
        }

        public close() {
          this.readyState = 3;
          if (this.onclose) this.onclose();
          this.dispatchEvent('close');
        }
      }

      (globalThis as any).WebSocket = MockWs;

      const adapter = new ArmdLiveAdapter();
      await adapter.init('./');

      // 1. acquire_lease with force: false gets rejected -> LEASE_BUSY
      const res1 = await adapter.runCycle();
      expect(res1.success).toBe(false);
      expect(res1.code).toBe('LEASE_BUSY');
      expect(res1.message).toContain('cockpit-session-1');
      expect((adapter as any).leaseBusy).toBe(true);

      // 2. preemptLease overrides lease
      await adapter.preemptLease();
      expect((adapter as any).leaseBusy).toBe(false);
      expect(adapter.getGeneration()).toBe(1);

      // 3. runCycle runs commands over WS and completes successfully
      const res2 = await adapter.runCycle();
      expect(res2.success).toBe(true);
      expect(res2.stagesCompleted.home).toBe(true);
      expect(res2.stagesCompleted.scan).toBe(true);

      // Verify command payloads match rebot/client.py specification:
      const cmdFrames = activeWsInstance.sent.filter((m: any) => m.type === 'command');
      expect(cmdFrames.length).toBeGreaterThan(0);
      for (const cmd of cmdFrames) {
        expect(cmd.client_id).toBe((adapter as any).clientId);
      }

      const torqueCmd = cmdFrames.find((m: any) => m.path === '/api/v1/torque');
      expect(torqueCmd).toBeDefined();
      expect(torqueCmd.body).toEqual({ enable: true });

      const moveCmds = cmdFrames.filter((m: any) => m.path === '/api/v1/action/move_to_pose');
      expect(moveCmds.length).toBeGreaterThan(0);
      for (const mc of moveCmds) {
        expect(typeof mc.body.name).toBe('string');
        expect(mc.body.pose).toBeUndefined();
        expect(mc.body.speed_scale).toBeLessThanOrEqual(0.3);
      }

      // 4. releaseLease sends release_lease over WS
      await adapter.releaseLease();
      expect(adapter.getGeneration()).toBe(0);
      expect(activeWsInstance.sent.some((m: any) => m.type === 'release_lease')).toBe(true);

      await adapter.destroy();
    } finally {
      (globalThis as any).WebSocket = origWs;
      globalThis.fetch = origFetch;
    }
  });

  it('WS command envelope & epoch_id sync: adopts epoch from epoch_sync and GET /api/v1/observation', async () => {
    const origWs = globalThis.WebSocket;
    const origFetch = globalThis.fetch;

    try {
      let activeWsInstance: any = null;

      class MockWsSync {
        public static OPEN = 1;
        public static CLOSED = 3;
        public readyState = 1;
        public url: string;
        public onopen: any = null;
        public onmessage: any = null;
        public onerror: any = null;
        public onclose: any = null;
        public sent: any[] = [];
        private listeners: Record<string, Function[]> = {};

        constructor(url: string) {
          this.url = url;
          activeWsInstance = this;
          setTimeout(() => {
            this.dispatchEvent('open');
            if (this.onopen) this.onopen();
            this.respond({ type: 'epoch_sync', epoch_id: 1 });
          }, 0);
        }

        public addEventListener(type: string, fn: Function) {
          if (!this.listeners[type]) this.listeners[type] = [];
          this.listeners[type].push(fn);
        }

        public removeEventListener(type: string, fn: Function) {
          if (this.listeners[type]) {
            this.listeners[type] = this.listeners[type].filter((f) => f !== fn);
          }
        }

        public dispatchEvent(type: string, ev?: any) {
          if (this.listeners[type]) {
            this.listeners[type].forEach((fn) => fn(ev));
          }
        }

        public send(dataStr: string) {
          const msg = JSON.parse(dataStr);
          this.sent.push(msg);

          if (msg.type === 'acquire_lease') {
            this.respond({
              type: 'lease_granted',
              seq: msg.seq,
              generation: 1,
              client_id: msg.client_id,
            });
          } else if (msg.type === 'command') {
            this.respond({
              type: 'command_ack',
              request_id: msg.request_id,
              ok: true,
            });
          }
        }

        public respond(obj: any) {
          const ev = { data: JSON.stringify(obj) };
          if (this.onmessage) this.onmessage(ev);
          this.dispatchEvent('message', ev);
        }

        public close() {
          this.readyState = 3;
          if (this.onclose) this.onclose();
          this.dispatchEvent('close');
        }
      }

      (globalThis as any).WebSocket = MockWsSync;

      // 1. Adoption via GET /api/v1/observation before first command
      globalThis.fetch = (async (url: any) => {
        const u = String(url);
        if (u.includes('api/v1/safety/describe')) {
          return { ok: true, status: 200, json: async () => ({}) } as any;
        }
        if (u.includes('api/v1/observation')) {
          return {
            ok: true,
            status: 200,
            json: async () => ({ epoch_id: 88, positions: [0, 0, 0, 0, 0, 0, 0] }),
          } as any;
        }
        return { ok: true, status: 200, json: async () => ({}) } as any;
      }) as any;

      const adapter = new ArmdLiveAdapter();
      await adapter.init('./');
      await adapter.acquireLease(true);

      await adapter.sendCommand('/api/v1/torque', { enable: true });
      expect(adapter.getEpochId()).toBe(88);
      const firstCmd = activeWsInstance.sent.find((m: any) => m.path === '/api/v1/torque');
      expect(firstCmd.epoch_id).toBe(88);
      expect(firstCmd.client_id).toBe((adapter as any).clientId);

      // 2. Adoption via epoch_sync frame
      activeWsInstance.respond({ type: 'epoch_sync', epoch_id: 105 });
      expect(adapter.getEpochId()).toBe(105);

      await adapter.sendCommand('/api/v1/motion/home', {});
      const secondCmd = activeWsInstance.sent.find((m: any) => m.path === '/api/v1/motion/home');
      expect(secondCmd.epoch_id).toBe(105);

      await adapter.destroy();
    } finally {
      (globalThis as any).WebSocket = origWs;
      globalThis.fetch = origFetch;
    }
  });

  it('dispatches distinct task-specific sequences for coffee, so101, screwdriver, and pcb/level3', async () => {
    const origWs = globalThis.WebSocket;
    const origFetch = globalThis.fetch;

    try {
      let activeWsInstance: any = null;

      class MockWsTasks {
        public static OPEN = 1;
        public static CLOSED = 3;
        public readyState = 1;
        public url: string;
        public onopen: any = null;
        public onmessage: any = null;
        public onerror: any = null;
        public onclose: any = null;
        public sent: any[] = [];
        private listeners: Record<string, Function[]> = {};

        constructor(url: string) {
          this.url = url;
          activeWsInstance = this;
          setTimeout(() => {
            this.dispatchEvent('open');
            if (this.onopen) this.onopen();
            this.respond({ type: 'epoch_sync', epoch_id: 1 });
          }, 0);
        }

        public addEventListener(type: string, fn: Function) {
          if (!this.listeners[type]) this.listeners[type] = [];
          this.listeners[type].push(fn);
        }

        public removeEventListener(type: string, fn: Function) {
          if (this.listeners[type]) {
            this.listeners[type] = this.listeners[type].filter((f) => f !== fn);
          }
        }

        public dispatchEvent(type: string, ev?: any) {
          if (this.listeners[type]) {
            this.listeners[type].forEach((fn) => fn(ev));
          }
        }

        public send(dataStr: string) {
          const msg = JSON.parse(dataStr);
          this.sent.push(msg);

          if (msg.type === 'acquire_lease') {
            this.respond({
              type: 'lease_granted',
              seq: msg.seq,
              generation: 1,
              client_id: msg.client_id,
            });
          } else if (msg.type === 'command') {
            if (msg.path.startsWith('/api/v1/action/')) {
              const actId = Math.floor(Math.random() * 1000) + 1;
              this.respond({
                type: 'command_ack',
                request_id: msg.request_id,
                ok: true,
                action_id: actId,
                duration_s: 0.1,
              });
              setTimeout(() => {
                this.respond({
                  positions: [0, 0, 0, 0, 0, 0, 0],
                  action: { id: actId, kind: msg.path.split('/').pop(), state: 'running' },
                });
                setTimeout(() => {
                  this.respond({
                    positions: [0, 0, 0, 0, 0, 0, 0],
                    action: {
                      id: actId,
                      kind: msg.path.split('/').pop(),
                      state: 'done',
                      holding: true,
                    },
                  });
                }, 2);
              }, 2);
            } else {
              this.respond({
                type: 'command_ack',
                request_id: msg.request_id,
                ok: true,
              });
            }
          } else if (msg.type === 'release_lease') {
            this.respond({ type: 'lease_released' });
          }
        }

        public respond(obj: any) {
          const ev = { data: JSON.stringify(obj) };
          if (this.onmessage) this.onmessage(ev);
          this.dispatchEvent('message', ev);
        }

        public close() {
          this.readyState = 3;
          if (this.onclose) this.onclose();
          this.dispatchEvent('close');
        }
      }

      let expectedToolForSchema = 'wide_cup_gripper';
      (globalThis as any).WebSocket = MockWsTasks;
      globalThis.fetch = (async (url: any) => {
        const u = String(url);
        if (u.includes('api/v1/observation/schema')) {
          return {
            ok: true,
            status: 200,
            json: async () => ({
              robot: 'b601dm',
              dof: 7,
              active_tool: {
                schema_version: 1,
                id: expectedToolForSchema,
                is_stock: expectedToolForSchema === 'default',
                kind:
                  expectedToolForSchema === 'screwdriver'
                    ? 'screwdriver'
                    : expectedToolForSchema === 'suction'
                      ? 'suction'
                      : 'gripper',
                tcp_offset_m: [0, 0, 0],
                config_digest: `v1:${'a'.repeat(64)}`,
                pack_digest: null,
                commissioning_required: expectedToolForSchema !== 'default',
              },
            }),
          } as any;
        }
        if (u.includes('api/v1/sandbox/bundle')) {
          return {
            ok: true,
            status: 200,
            json: async () => ({
              mode: 'sim',
              robot: 'b601dm',
              active_tool: expectedToolForSchema,
              tool_manifest: {
                id: expectedToolForSchema,
                kind:
                  expectedToolForSchema === 'screwdriver'
                    ? 'screwdriver'
                    : expectedToolForSchema === 'suction'
                      ? 'suction'
                      : 'gripper',
                tcp_offset: [0, 0, 0],
              },
            }),
          } as any;
        }
        if (
          u.includes('api/v1/safety/describe') ||
          u.includes('api/v1/sandbox/state') ||
          u.includes('api/v1/observation')
        ) {
          return {
            ok: true,
            status: 200,
            json: async () => ({
              mode: 'sim',
              device: { follower: 'sim', dof: 7 },
              active_tool: expectedToolForSchema,
              epoch_id: 1,
              positions: [0, 0, 0, 0, 0, 0, 0],
            }),
          } as any;
        }
        return { ok: true, status: 200, json: async () => ({}) } as any;
      }) as any;

      // 1. Coffee task
      expectedToolForSchema = 'wide_cup_gripper';
      const coffeeAdapter = new ArmdLiveAdapter();
      await coffeeAdapter.init('./');
      coffeeAdapter.setToolContext('wide_cup_gripper', { id: 'wide_cup_gripper', kind: 'gripper', tcp_offset: [0, 0, 0] }, 'b601dm');
      await coffeeAdapter.setConfig({
        programId: 'level1_coffee',
        toolId: 'wide_cup_gripper',
        speedScale: 0.3,
        linearSpeedMps: 0.1,
        keepoutActive: false,
      });
      const coffeeRes = await coffeeAdapter.runCycle();
      expect(coffeeRes.success).toBe(true);
      expect(coffeeRes.stagesCompleted.cup_served).toBe(true);
      expect(coffeeRes.stagesCompleted.brew_pressed).toBe(true);
      const coffeeCmdPaths = activeWsInstance.sent.filter((m: any) => m.type === 'command').map((m: any) => m.path);
      expect(coffeeCmdPaths).toContain('/api/v1/action/gripper');
      expect(coffeeCmdPaths).toContain('/api/v1/action/place');
      await coffeeAdapter.destroy();

      // 2. SO-ARM101 pick task
      expectedToolForSchema = 'default';
      const so101Adapter = new ArmdLiveAdapter();
      await so101Adapter.init('./');
      await so101Adapter.setConfig({
        programId: 'template_so101_pick',
        toolId: 'default',
        speedScale: 0.3,
        linearSpeedMps: 0.1,
        keepoutActive: false,
      });
      const so101Res = await so101Adapter.runCycle();
      expect(so101Res.success).toBe(true);
      expect(so101Res.stagesCompleted.cube_picked).toBe(true);
      expect(so101Res.stagesCompleted.cube_sorted).toBe(true);
      const so101PoseNames = activeWsInstance.sent
        .filter((m: any) => m.path === '/api/v1/action/move_to_pose')
        .map((m: any) => m.body.name);
      expect(so101PoseNames).toContain('above_pick');
      expect(so101PoseNames).toContain('pick_cube');
      await so101Adapter.destroy();

      // 3. Screwdriver task
      expectedToolForSchema = 'screwdriver';
      const screwAdapter = new ArmdLiveAdapter();
      await screwAdapter.init('./');
      screwAdapter.setToolContext('screwdriver', { id: 'screwdriver', kind: 'screwdriver', tcp_offset: [0, 0, 0] }, 'b601dm');
      await screwAdapter.setConfig({
        programId: 'template_screwdriver',
        toolId: 'screwdriver',
        speedScale: 0.3,
        linearSpeedMps: 0.1,
        keepoutActive: false,
      });
      const screwRes = await screwAdapter.runCycle();
      expect(screwRes.success).toBe(true);
      expect(screwRes.stagesCompleted.screw1_fastened).toBe(true);
      expect(screwRes.stagesCompleted.screw2_fastened).toBe(true);
      const screwPoseNames = activeWsInstance.sent
        .filter((m: any) => m.path === '/api/v1/action/move_to_pose')
        .map((m: any) => m.body.name);
      expect(screwPoseNames).toContain('fasten_screw1');
      expect(screwPoseNames).toContain('fasten_screw2');
      await screwAdapter.destroy();

      // 4. PCB / level 3 task
      expectedToolForSchema = 'suction';
      const pcbAdapter = new ArmdLiveAdapter();
      await pcbAdapter.init('./');
      pcbAdapter.setToolContext('suction', { id: 'suction', kind: 'suction', tcp_offset: [0, 0, 0] }, 'b601dm');
      await pcbAdapter.setConfig({
        programId: 'level3_pcb',
        toolId: 'suction',
        speedScale: 0.3,
        linearSpeedMps: 0.1,
        keepoutActive: false,
      });
      const pcbRes = await pcbAdapter.runCycle();
      expect(pcbRes.success).toBe(true);
      expect(pcbRes.stagesCompleted.pcb_picked).toBe(true);
      expect(pcbRes.stagesCompleted.pcb_placed).toBe(true);
      const pcbPoseNames = activeWsInstance.sent
        .filter((m: any) => m.path === '/api/v1/action/move_to_pose')
        .map((m: any) => m.body.name);
      expect(pcbPoseNames).toContain('infeed_approach');
      expect(pcbPoseNames).toContain('divider_clear');
      await pcbAdapter.destroy();

      // 5. Level 4 inspection: missing fixture_test_pass in snapshot I/O returns INVALID_COMMAND
      expectedToolForSchema = 'suction';
      const inspAdapter = new ArmdLiveAdapter();
      await inspAdapter.init('./');
      inspAdapter.setToolContext('suction', { id: 'suction', kind: 'suction', tcp_offset: [0, 0, 0] }, 'b601dm');
      await inspAdapter.setConfig({
        programId: 'level4_inspection',
        toolId: 'suction',
        speedScale: 0.3,
        linearSpeedMps: 0.1,
        keepoutActive: false,
        dwellS: 0.05,
      });
      const inspResMissing = await inspAdapter.runCycle();
      expect(inspResMissing.success).toBe(false);
      expect(inspResMissing.code).toBe('INVALID_COMMAND');
      expect(inspResMissing.message).toContain('fixture_test_pass');
      await inspAdapter.destroy();
    } finally {
      (globalThis as any).WebSocket = origWs;
      globalThis.fetch = origFetch;
    }
  });

  it('returns structured failure on action/command errors and releases lease in finally', async () => {
    const origWs = globalThis.WebSocket;
    const origFetch = globalThis.fetch;

    try {
      let activeWsInstance: any = null;
      let injectError: 'POSE_NOT_FOUND' | 'COLLISION' | null = null;

      class MockWsErrors {
        public static OPEN = 1;
        public static CLOSED = 3;
        public readyState = 1;
        public url: string;
        public onopen: any = null;
        public onmessage: any = null;
        public onerror: any = null;
        public onclose: any = null;
        public sent: any[] = [];
        private listeners: Record<string, Function[]> = {};

        constructor(url: string) {
          this.url = url;
          activeWsInstance = this;
          setTimeout(() => {
            this.dispatchEvent('open');
            if (this.onopen) this.onopen();
            this.respond({ type: 'epoch_sync', epoch_id: 1 });
          }, 0);
        }

        public addEventListener(type: string, fn: Function) {
          if (!this.listeners[type]) this.listeners[type] = [];
          this.listeners[type].push(fn);
        }

        public removeEventListener(type: string, fn: Function) {
          if (this.listeners[type]) {
            this.listeners[type] = this.listeners[type].filter((f) => f !== fn);
          }
        }

        public dispatchEvent(type: string, ev?: any) {
          if (this.listeners[type]) {
            this.listeners[type].forEach((fn) => fn(ev));
          }
        }

        public send(dataStr: string) {
          const msg = JSON.parse(dataStr);
          this.sent.push(msg);

          if (msg.type === 'acquire_lease') {
            this.respond({
              type: 'lease_granted',
              seq: msg.seq,
              generation: 1,
              client_id: msg.client_id,
            });
          } else if (msg.type === 'command') {
            if (injectError === 'POSE_NOT_FOUND' && msg.path === '/api/v1/action/move_to_pose') {
              this.respond({
                type: 'command_ack',
                request_id: msg.request_id,
                ok: false,
                code: 'POSE_NOT_FOUND',
                message: 'Pose was not taught in armd',
              });
              return;
            }

            if (injectError === 'COLLISION' && msg.path === '/api/v1/action/move_to_pose') {
              this.respond({
                type: 'command_ack',
                request_id: msg.request_id,
                ok: true,
                action_id: 77,
                duration_s: 0.1,
              });
              setTimeout(() => {
                this.respond({
                  positions: [0, 0, 0, 0, 0, 0, 0],
                  action: {
                    id: 77,
                    kind: 'move_to_pose',
                    state: 'failed',
                    code: 'COLLISION',
                    message: 'Collision guard tripped',
                  },
                });
              }, 2);
              return;
            }

            this.respond({
              type: 'command_ack',
              request_id: msg.request_id,
              ok: true,
            });
          } else if (msg.type === 'release_lease') {
            this.respond({ type: 'lease_released' });
          }
        }

        public respond(obj: any) {
          const ev = { data: JSON.stringify(obj) };
          if (this.onmessage) this.onmessage(ev);
          this.dispatchEvent('message', ev);
        }

        public close() {
          this.readyState = 3;
          if (this.onclose) this.onclose();
          this.dispatchEvent('close');
        }
      }

      (globalThis as any).WebSocket = MockWsErrors;
      globalThis.fetch = (async (url: any) => {
        const u = String(url);
        if (
          u.includes('api/v1/safety/describe') ||
          u.includes('api/v1/sandbox/state') ||
          u.includes('api/v1/observation')
        ) {
          return {
            ok: true,
            status: 200,
            json: async () => ({
              mode: 'sim',
              device: { follower: 'sim', dof: 7 },
              active_tool: 'default',
              epoch_id: 1,
              positions: [0, 0, 0, 0, 0, 0, 0],
            }),
          } as any;
        }
        return { ok: true, status: 200, json: async () => ({}) } as any;
      }) as any;

      // 1. POSE_NOT_FOUND error
      injectError = 'POSE_NOT_FOUND';
      const adapter1 = new ArmdLiveAdapter();
      await adapter1.init('./');
      const failRes1 = await adapter1.runCycle();
      expect(failRes1.success).toBe(false);
      expect(failRes1.code).toBe('POSE_NOT_FOUND');
      expect(failRes1.message).toContain('Pose');
      expect(adapter1.getGeneration()).toBe(0);
      expect(activeWsInstance.sent.some((m: any) => m.type === 'release_lease')).toBe(true);
      await adapter1.destroy();

      // 2. COLLISION action error
      injectError = 'COLLISION';
      const adapter2 = new ArmdLiveAdapter();
      await adapter2.init('./');
      const failRes2 = await adapter2.runCycle();
      expect(failRes2.success).toBe(false);
      expect(failRes2.code).toBe('COLLISION');
      expect(failRes2.collisionOccurred).toBe(true);
      expect(adapter2.getGeneration()).toBe(0);
      expect(activeWsInstance.sent.some((m: any) => m.type === 'release_lease')).toBe(true);
      await adapter2.destroy();
    } finally {
      (globalThis as any).WebSocket = origWs;
      globalThis.fetch = origFetch;
    }
  });

  it('stop() sends WS /api/v1/motion/stop only when connected and generation > 0, zero HTTP POST calls', async () => {
    const origWs = globalThis.WebSocket;
    const origFetch = globalThis.fetch;

    try {
      let activeWsInstance: any = null;
      const fetchCalls: { url: string; method?: string }[] = [];

      class MockWsStop {
        public static OPEN = 1;
        public static CLOSED = 3;
        public readyState = 1;
        public url: string;
        public onopen: any = null;
        public onmessage: any = null;
        public onerror: any = null;
        public onclose: any = null;
        public sent: any[] = [];
        private listeners: Record<string, Function[]> = {};

        constructor(url: string) {
          this.url = url;
          activeWsInstance = this;
          setTimeout(() => {
            this.dispatchEvent('open');
            if (this.onopen) this.onopen();
            this.respond({ type: 'epoch_sync', epoch_id: 1 });
          }, 0);
        }

        public addEventListener(type: string, fn: Function) {
          if (!this.listeners[type]) this.listeners[type] = [];
          this.listeners[type].push(fn);
        }

        public removeEventListener(type: string, fn: Function) {
          if (this.listeners[type]) {
            this.listeners[type] = this.listeners[type].filter((f) => f !== fn);
          }
        }

        public dispatchEvent(type: string, ev?: any) {
          if (this.listeners[type]) {
            this.listeners[type].forEach((fn) => fn(ev));
          }
        }

        public send(dataStr: string) {
          const msg = JSON.parse(dataStr);
          this.sent.push(msg);

          if (msg.type === 'acquire_lease') {
            this.respond({
              type: 'lease_granted',
              seq: msg.seq,
              generation: 1,
              client_id: msg.client_id,
            });
          } else if (msg.type === 'command') {
            this.respond({
              type: 'command_ack',
              request_id: msg.request_id,
              ok: true,
            });
          }
        }

        public respond(obj: any) {
          const ev = { data: JSON.stringify(obj) };
          if (this.onmessage) this.onmessage(ev);
          this.dispatchEvent('message', ev);
        }

        public close() {
          this.readyState = 3;
          if (this.onclose) this.onclose();
          this.dispatchEvent('close');
        }
      }

      (globalThis as any).WebSocket = MockWsStop;
      globalThis.fetch = (async (url: any, opts?: any) => {
        const u = String(url);
        fetchCalls.push({ url: u, method: opts?.method });
        if (
          u.includes('api/v1/safety/describe') ||
          u.includes('api/v1/sandbox/state') ||
          u.includes('api/v1/observation')
        ) {
          return {
            ok: true,
            status: 200,
            json: async () => ({
              mode: 'sim',
              device: { follower: 'sim', dof: 7 },
              active_tool: 'default',
              epoch_id: 1,
              positions: [0, 0, 0, 0, 0, 0, 0],
            }),
          } as any;
        }
        return { ok: true, status: 200, json: async () => ({}) } as any;
      }) as any;

      const adapter = new ArmdLiveAdapter();
      await adapter.init('./');

      // 1. When generation === 0: stop() does nothing
      expect(adapter.getGeneration()).toBe(0);
      await adapter.stop();
      expect(activeWsInstance.sent.some((m: any) => m.path === '/api/v1/motion/stop')).toBe(false);
      expect(fetchCalls.some((c) => c.url.includes('motion/stop'))).toBe(false);

      // 2. When generation > 0: stop() sends WS command, ZERO HTTP POST calls
      await adapter.acquireLease(true);
      expect(adapter.getGeneration()).toBe(1);

      await adapter.stop();
      const wsStopCmds = activeWsInstance.sent.filter((m: any) => m.path === '/api/v1/motion/stop');
      expect(wsStopCmds.length).toBe(1);
      expect(wsStopCmds[0].type).toBe('command');
      expect(wsStopCmds[0].client_id).toBe((adapter as any).clientId);
      // Verify ZERO HTTP calls were made for motion/stop
      expect(fetchCalls.some((c) => c.url.includes('motion/stop'))).toBe(false);

      // 3. When disconnected: stop() does nothing
      await adapter.destroy();
      await adapter.stop();
      expect(fetchCalls.some((c) => c.url.includes('motion/stop'))).toBe(false);
    } finally {
      (globalThis as any).WebSocket = origWs;
      globalThis.fetch = origFetch;
    }
  });

  it('getSnapshot() falls back to GET /api/v1/observation when sandbox/state fails', async () => {
    const origFetch = globalThis.fetch;
    try {
      globalThis.fetch = (async (url: any) => {
        const u = String(url);
        if (u.includes('api/v1/sandbox/state')) {
          return { ok: false, status: 404, statusText: 'Not Found' } as any;
        }
        if (u.includes('api/v1/observation')) {
          return {
            ok: true,
            status: 200,
            json: async () => ({
              epoch_id: 55,
              timestamp: 14.82,
              positions: [0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7],
              tcp: { xyz_m: [0.22, -0.05, 0.18] },
              safety_state: 'Armed',
            }),
          } as any;
        }
        return { ok: true, status: 200, json: async () => ({}) } as any;
      }) as any;

      const adapter = new ArmdLiveAdapter();
      const snap = await adapter.getSnapshot();

      expect(snap).not.toBeNull();
      expect(snap!.simTimeS).toBe(14.82);
      expect(snap!.positions).toEqual([0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7]);
      expect(snap!.tcp).toEqual([0.22, -0.05, 0.18]);
      expect(adapter.getEpochId()).toBe(55);
      await adapter.destroy();
    } finally {
      globalThis.fetch = origFetch;
    }
  });

  it('surfaces CONNECTION code when backend safety/describe or WS connect fails', async () => {
    const origFetch = globalThis.fetch;
    const origWs = globalThis.WebSocket;
    try {
      globalThis.fetch = (async () => {
        throw new Error('fetch failed (ECONNREFUSED)');
      }) as any;
      (globalThis as any).WebSocket = undefined;

      const adapter = new ArmdLiveAdapter();
      await adapter.init('./');
      const result = await adapter.runCycle();
      expect(result.success).toBe(false);
      expect(result.code).toBe('CONNECTION');
    } finally {
      globalThis.fetch = origFetch;
      (globalThis as any).WebSocket = origWs;
    }
  });

  it('rejects with CONNECTION when armd backend fails to synchronize epoch_id', async () => {
    const origWs = globalThis.WebSocket;
    const origFetch = globalThis.fetch;
    try {
      class MockWsNoEpoch {
        public static OPEN = 1;
        public static CLOSED = 3;
        public readyState = 1;
        public url: string;
        public onopen: any = null;
        public onmessage: any = null;
        public onerror: any = null;
        public onclose: any = null;
        public sent: any[] = [];
        private listeners: Record<string, Function[]> = {};

        constructor(url: string) {
          this.url = url;
          setTimeout(() => {
            this.dispatchEvent('open');
            if (this.onopen) this.onopen();
            // Intentionally omit epoch_sync
          }, 0);
        }

        public addEventListener(type: string, fn: Function) {
          if (!this.listeners[type]) this.listeners[type] = [];
          this.listeners[type].push(fn);
        }

        public removeEventListener(type: string, fn: Function) {
          if (this.listeners[type]) {
            this.listeners[type] = this.listeners[type].filter((f) => f !== fn);
          }
        }

        public dispatchEvent(type: string, ev?: any) {
          if (this.listeners[type]) {
            this.listeners[type].forEach((fn) => fn(ev));
          }
        }

        public send(dataStr: string) {
          const msg = JSON.parse(dataStr);
          this.sent.push(msg);
          if (msg.type === 'acquire_lease') {
            this.respond({
              type: 'lease_granted',
              seq: msg.seq,
              generation: 1,
              client_id: msg.client_id,
            });
          }
        }

        public respond(obj: any) {
          const ev = { data: JSON.stringify(obj) };
          if (this.onmessage) this.onmessage(ev);
          this.dispatchEvent('message', ev);
        }

        public close() {
          this.readyState = 3;
        }
      }

      (globalThis as any).WebSocket = MockWsNoEpoch;
      globalThis.fetch = (async (url: any) => {
        const u = String(url);
        if (u.includes('api/v1/safety/describe')) {
          return { ok: true, status: 200, json: async () => ({ capabilities: {} }) } as any;
        }
        return { ok: false, status: 404, statusText: 'Not Found' } as any;
      }) as any;

      const adapter = new ArmdLiveAdapter();
      await adapter.init('./');
      await adapter.acquireLease(true);

      await expect(adapter.sendCommand('/api/v1/torque', { enable: true })).rejects.toMatchObject({
        code: 'CONNECTION',
      });
      await adapter.destroy();
    } finally {
      (globalThis as any).WebSocket = origWs;
      globalThis.fetch = origFetch;
    }
  });

  it('rejects with TIMEOUT when action duration expires', async () => {
    const origWs = globalThis.WebSocket;
    const origFetch = globalThis.fetch;
    try {
      class MockWsTimeoutAction {
        public static OPEN = 1;
        public static CLOSED = 3;
        public readyState = 1;
        public url: string;
        public onopen: any = null;
        public onmessage: any = null;
        public onerror: any = null;
        public onclose: any = null;
        public sent: any[] = [];
        private listeners: Record<string, Function[]> = {};

        constructor(url: string) {
          this.url = url;
          setTimeout(() => {
            this.dispatchEvent('open');
            if (this.onopen) this.onopen();
            this.respond({ type: 'epoch_sync', epoch_id: 1 });
          }, 0);
        }

        public addEventListener(type: string, fn: Function) {
          if (!this.listeners[type]) this.listeners[type] = [];
          this.listeners[type].push(fn);
        }

        public removeEventListener(type: string, fn: Function) {
          if (this.listeners[type]) {
            this.listeners[type] = this.listeners[type].filter((f) => f !== fn);
          }
        }

        public dispatchEvent(type: string, ev?: any) {
          if (this.listeners[type]) {
            this.listeners[type].forEach((fn) => fn(ev));
          }
        }

        public send(dataStr: string) {
          const msg = JSON.parse(dataStr);
          this.sent.push(msg);
          if (msg.type === 'acquire_lease') {
            this.respond({
              type: 'lease_granted',
              seq: msg.seq,
              generation: 1,
              client_id: msg.client_id,
            });
          } else if (msg.type === 'command') {
            this.respond({
              type: 'command_ack',
              request_id: msg.request_id,
              ok: true,
              action_id: 999,
              duration_s: 0.001,
            });
          }
        }

        public respond(obj: any) {
          const ev = { data: JSON.stringify(obj) };
          if (this.onmessage) this.onmessage(ev);
          this.dispatchEvent('message', ev);
        }

        public close() {
          this.readyState = 3;
        }
      }

      (globalThis as any).WebSocket = MockWsTimeoutAction;
      globalThis.fetch = (async (url: any) => {
        const u = String(url);
        if (u.includes('api/v1/safety/describe') || u.includes('api/v1/observation')) {
          return {
            ok: true,
            status: 200,
            json: async () => ({ epoch_id: 1, positions: [0, 0, 0, 0, 0, 0, 0] }),
          } as any;
        }
        return { ok: true, status: 200, json: async () => ({}) } as any;
      }) as any;

      const adapter = new ArmdLiveAdapter();
      await adapter.init('./');
      await adapter.acquireLease(true);

      const vi = await import('vitest').then((m) => m.vi);
      vi.useFakeTimers();
      try {
        const cmdPromise = adapter.sendCommand('/api/v1/action/move_to_pose', { name: 'ready' });
        cmdPromise.catch(() => {});
        await Promise.resolve();
        await Promise.resolve();
        await vi.advanceTimersByTimeAsync(20000);
        await expect(cmdPromise).rejects.toMatchObject({
          code: 'TIMEOUT',
        });
      } finally {
        vi.useRealTimers();
      }
      await adapter.destroy();
    } finally {
      (globalThis as any).WebSocket = origWs;
      globalThis.fetch = origFetch;
    }
  }, 30000);
});

describe('StaticWasmAdapter API & Batch Runs', () => {
  it('implements getGhostTrajectory and runBatch correctly in fallback environment', async () => {
    const adapter = new StaticWasmAdapter();
    await adapter.init('./');
    adapter.setCameraFrameProvider(() => new Uint8Array(64 * 64 * 4));

    const ghost = await adapter.getGhostTrajectory({} as any);
    expect(Array.isArray(ghost)).toBe(true);

    const batch = await adapter.runBatch(3);
    expect(batch.runs).toBe(3);
    expect(batch.results).toHaveLength(3);
    expect(['Pass', 'Warn', 'Fail']).toContain(batch.safetyMargin);
    await adapter.destroy();
  });
});

describe('Deterministic Scene Previews & Ghost Trajectory Helper', () => {
  it('contains all 5 campaign levels and B601 templates in SCENE_PREVIEWS', () => {
    const requiredKeys = [
      'level1_coffee',
      'level2_vision',
      'level3_pcb',
      'level4_inspection',
      'level5_policy',
      'template_coffee',
      'template_pcb',
      'template_screwdriver',
    ];
    for (const key of requiredKeys) {
      expect(SCENE_PREVIEWS[key]).toBeDefined();
      expect(SCENE_PREVIEWS[key].sceneId).toBe(key);
      expect(SCENE_PREVIEWS[key].robot).toBe('b601dm');
      expect(Array.isArray(SCENE_PREVIEWS[key].metas)).toBe(true);
      expect(SCENE_PREVIEWS[key].metas.length).toBeGreaterThan(0);
    }
  });

  it('getScenePreviewSnapshot returns geomPos, geomMat and positions matching max geom id for every preview', () => {
    for (const preview of Object.values(SCENE_PREVIEWS)) {
      const snap = getScenePreviewSnapshot(preview);
      expect(snap).toBeDefined();
      expect(snap.positions.length).toBeGreaterThanOrEqual(6);

      const maxId = Math.max(...preview.metas.map((m) => m.id));
      expect(snap.geomPos).toBeDefined();
      expect(snap.geomMat).toBeDefined();
      expect(snap.geomPos!.length).toBeGreaterThanOrEqual((maxId + 1) * 3);
      expect(snap.geomMat!.length).toBeGreaterThanOrEqual((maxId + 1) * 9);
      expect(snap.tcp).toHaveLength(3);
      expect(snap.safetyState).toBe('idle');
      expect(snap.isTorqued).toBe(true);
    }
  });

  it('computePreviewGhostTrajectory generates trajectory and reflects viaPointZ', () => {
    const traj = computePreviewGhostTrajectory('level3_pcb', {
      ...LEVELS[2].initialConfig,
      viaPointZ: 0.14,
    });
    expect(traj.length).toBeGreaterThan(0);
    const hasViaZ = traj.some((pt) => Math.abs(pt[2] - 0.14) < 1e-4);
    expect(hasViaZ).toBe(true);
  });

  it('computePreviewGhostTrajectory detours around AOI column only when keepoutActive is true on level3_pcb', () => {
    const straight = computePreviewGhostTrajectory('level3_pcb', {
      ...LEVELS[2].recommendedConfig,
      keepoutActive: false,
    });
    const hasDetourStraight = straight.some(
      (pt) => Math.abs(pt[0] - 0.192) < 1e-4 && pt[1] >= -0.105 && pt[1] <= -0.005
    );
    expect(hasDetourStraight).toBe(false);

    const detour = computePreviewGhostTrajectory('level3_pcb', {
      ...LEVELS[2].recommendedConfig,
      keepoutActive: true,
    });
    const hasEntryDetour = detour.some(
      (pt) => Math.abs(pt[0] - 0.192) < 1e-5 && Math.abs(pt[1] - -0.10) < 1e-5
    );
    const hasExitDetour = detour.some(
      (pt) => Math.abs(pt[0] - 0.192) < 1e-5 && Math.abs(pt[1] - -0.01) < 1e-5
    );
    expect(hasEntryDetour).toBe(true);
    expect(hasExitDetour).toBe(true);
  });

  it('computePreviewDynamicTrajectory dips below 0.075 m at high speed while remaining flat at slow recommended speed', () => {
    const fastCfg: JobRunConfig = {
      ...LEVELS[2].recommendedConfig,
      speedScale: 0.9,
      linearSpeedMps: 0.14,
    };
    const fastIdeal = computePreviewGhostTrajectory('level3_pcb', fastCfg);
    const fastDyn = computePreviewDynamicTrajectory('level3_pcb', fastCfg);

    const idealBand = fastIdeal.filter(
      (pt) => pt[0] >= 0.18 && pt[1] >= -0.08 && pt[1] <= -0.05
    );
    const dynBand = fastDyn.filter(
      (pt) => pt[0] >= 0.18 && pt[1] >= -0.08 && pt[1] <= -0.05
    );
    expect(idealBand.length).toBeGreaterThan(0);
    expect(dynBand.length).toBeGreaterThan(0);
    expect(idealBand.every((pt) => Math.abs(pt[2] - 0.11) < 1e-5)).toBe(true);

    const minFastDynZ = Math.min(...dynBand.map((pt) => pt[2]));
    expect(minFastDynZ).toBeLessThan(0.075);
    expect(minFastDynZ).toBeCloseTo(0.064, 2);

    const slowDyn = computePreviewDynamicTrajectory('level3_pcb', {
      ...LEVELS[2].recommendedConfig,
    });
    const slowBand = slowDyn.filter(
      (pt) => pt[0] >= 0.18 && pt[1] >= -0.08 && pt[1] <= -0.05
    );
    expect(slowBand.length).toBeGreaterThan(0);
    expect(slowBand.every((pt) => Math.abs(pt[2] - 0.11) < 1e-5)).toBe(true);
  });
});

interface MockElement {
  tagName: string;
  attrs: Record<string, string>;
  children: Array<MockElement | string>;
  parentElement: MockElement | null;
  style: Record<string, string>;
  disabled: boolean;
  value: string;
  open: boolean;
  classList: {
    add: (...cls: string[]) => void;
    remove: (...cls: string[]) => void;
    toggle: (cls: string, force?: boolean) => boolean;
    contains: (cls: string) => boolean;
  };
  setAttribute: (k: string, v: string) => void;
  getAttribute: (k: string) => string | null;
  hasAttribute: (k: string) => boolean;
  append: (...nodes: Array<MockElement | string>) => void;
  addEventListener: (type: string, fn: (ev: unknown) => void) => void;
  dispatchEvent: (ev: { type: string; target?: MockElement; bubbles?: boolean }) => boolean;
  click: () => void;
  listeners: Map<string, Array<(ev: unknown) => void>>;
  textContent: string;
}

function makeMockElement(tag: string): MockElement {
  const classes = new Set<string>();
  const attrs: Record<string, string> = {};
  const children: Array<MockElement | string> = [];
  const listeners = new Map<string, Array<(ev: unknown) => void>>();
  const syncClassAttr = () => {
    if (classes.size > 0) attrs.class = Array.from(classes).join(' ');
    else delete attrs.class;
  };
  const node: MockElement = {
    tagName: tag.toUpperCase(),
    attrs,
    children,
    parentElement: null,
    style: {},
    disabled: false,
    value: '',
    open: false,
    listeners,
    classList: {
      add(...cls: string[]) {
        for (const c of cls) if (c) classes.add(c);
        syncClassAttr();
      },
      remove(...cls: string[]) {
        for (const c of cls) classes.delete(c);
        syncClassAttr();
      },
      toggle(cls: string, force?: boolean) {
        const next = force !== undefined ? force : !classes.has(cls);
        if (next) classes.add(cls);
        else classes.delete(cls);
        syncClassAttr();
        return next;
      },
      contains(cls: string) {
        return classes.has(cls);
      },
    },
    setAttribute(k: string, v: string) {
      const str = String(v);
      attrs[k] = str;
      if (k === 'class') {
        classes.clear();
        for (const c of str.split(/\s+/)) if (c) classes.add(c);
      } else if (k === 'value') {
        node.value = str;
      } else if (k === 'open') {
        node.open = true;
      }
    },
    getAttribute(k: string) {
      return Object.prototype.hasOwnProperty.call(attrs, k) ? attrs[k] : null;
    },
    hasAttribute(k: string) {
      if (k === 'open') return node.open || Object.prototype.hasOwnProperty.call(attrs, 'open');
      return Object.prototype.hasOwnProperty.call(attrs, k);
    },
    append(...items: Array<MockElement | string>) {
      for (const item of items) {
        if (typeof item !== 'string') item.parentElement = node;
        children.push(item);
      }
    },
    addEventListener(type: string, fn: (ev: unknown) => void) {
      const list = listeners.get(type) ?? [];
      list.push(fn);
      listeners.set(type, list);
    },
    dispatchEvent(ev: { type: string; target?: MockElement; bubbles?: boolean }) {
      const eventObj = { target: node, ...ev };
      for (const fn of listeners.get(ev.type) ?? []) {
        fn(eventObj);
      }
      return true;
    },
    click() {
      node.dispatchEvent({ type: 'click', bubbles: true });
    },
    get textContent(): string {
      return children.map((c) => (typeof c === 'string' ? c : c.textContent)).join('');
    },
    set textContent(v: string) {
      children.length = 0;
      if (v !== undefined && v !== null && v !== '') {
        children.push(String(v));
      }
    },
  };
  return node;
}

function dispatchEvent(el: MockElement, type: string, ev: unknown = { type, target: el }): void {
  for (const fn of el.listeners.get(type) ?? []) {
    fn(ev);
  }
}

function withMockDocument<T>(fn: () => T): T {
  const hadDoc = 'document' in globalThis;
  const origDoc = (globalThis as any).document;
  (globalThis as any).document = {
    documentElement: { lang: 'zh-CN' },
    createElement: (tag: string) => makeMockElement(tag),
  };
  try {
    return fn();
  } finally {
    if (hadDoc) (globalThis as any).document = origDoc;
    else delete (globalThis as any).document;
  }
}

function walkElements(root: MockElement): MockElement[] {
  const out: MockElement[] = [root];
  for (const child of root.children) {
    if (typeof child !== 'string') out.push(...walkElements(child));
  }
  return out;
}

function findByTestId(root: MockElement, testid: string): MockElement | undefined {
  return walkElements(root).find((n) => n.getAttribute('data-testid') === testid);
}

function findByClass(root: MockElement, cls: string): MockElement | undefined {
  return walkElements(root).find((n) => n.classList.contains(cls));
}

function collectTestIds(root: MockElement): string[] {
  return walkElements(root)
    .map((n) => n.getAttribute('data-testid'))
    .filter((id): id is string => Boolean(id));
}

function hasAncestor(node: MockElement, pred: (anc: MockElement) => boolean): boolean {
  let cur = node.parentElement;
  while (cur) {
    if (pred(cur)) return true;
    cur = cur.parentElement;
  }
  return false;
}

const noop = () => {};

describe('Slot 03 & Slot 04 Controls Redesign', () => {

  it('produces zero duplicate data-testid attributes across campaign levels and sandbox', () => {
    withMockDocument(() => {
      const cases = [
        {
          name: 'level3_pcb',
          config: getLevel(3)!.initialConfig,
          controls: getLevel(3)!.controls,
          sceneId: 'level3_pcb',
          isCampaign: true,
        },
        {
          name: 'level4_inspection',
          config: getLevel(4)!.initialConfig,
          controls: getLevel(4)!.controls,
          sceneId: 'level4_inspection',
          isCampaign: true,
        },
        {
          name: 'level5_policy',
          config: getLevel(5)!.initialConfig,
          controls: getLevel(5)!.controls,
          sceneId: 'level5_policy',
          isCampaign: true,
        },
        {
          name: 'sandbox_template_pcb',
          config: getTemplate('template_pcb')!.initialConfig,
          controls: ALL_CONTROLS,
          sceneId: 'template_pcb',
          isCampaign: false,
        },
      ];

      for (const c of cases) {
        for (const slot of ['motion', 'safety'] as const) {
          const root = buildSlotControls(slot, {
            config: c.config,
            controls: c.controls,
            availableTools: ['suction', 'default'],
            disabled: false,
            sceneId: c.sceneId,
            isCampaign: c.isCampaign,
            onChange: noop,
          }) as unknown as MockElement;
          const ids = collectTestIds(root);
          expect(ids.length, `${c.name}/${slot}`).toBeGreaterThan(0);
          expect(new Set(ids).size, `duplicate testid in ${c.name}/${slot}: ${ids.join(',')}`).toBe(ids.length);
        }
      }
    });
  });

  it('implements Level 4 progressive focus folds in Slot 03 and Slot 04', () => {
    withMockDocument(() => {
      const lvl4 = getLevel(4)!;

      const motionRoot = buildSlotControls('motion', {
        config: lvl4.initialConfig,
        controls: lvl4.controls,
        availableTools: ['suction'],
        disabled: false,
        sceneId: lvl4.id,
        isCampaign: true,
        onChange: noop,
      }) as unknown as MockElement;

      const dwellSlider = findByTestId(motionRoot, 'dwell-slider');
      expect(dwellSlider).toBeDefined();
      expect(hasAncestor(dwellSlider!, (n) => n.tagName === 'DETAILS')).toBe(false);

      const motionFold = findByTestId(motionRoot, 'motion-secondary-fold');
      expect(motionFold).toBeDefined();
      expect(motionFold!.tagName).toBe('DETAILS');
      expect(motionFold!.hasAttribute('open')).toBe(false);

      for (const id of ['via-z-slider', 'speed-scale-slider', 'linear-speed-slider']) {
        const el = findByTestId(motionRoot, id);
        expect(el, `${id} should exist in level4 motion`).toBeDefined();
        expect(hasAncestor(el!, (n) => n === motionFold)).toBe(true);
      }

      const safetyRoot = buildSlotControls('safety', {
        config: lvl4.initialConfig,
        controls: lvl4.controls,
        availableTools: ['suction'],
        disabled: false,
        sceneId: lvl4.id,
        isCampaign: true,
        onChange: noop,
      }) as unknown as MockElement;

      const ngToggle = findByTestId(safetyRoot, 'ng-sorting-toggle');
      expect(ngToggle).toBeDefined();
      expect(hasAncestor(ngToggle!, (n) => n.tagName === 'DETAILS')).toBe(false);

      const safetyFold = findByTestId(safetyRoot, 'safety-secondary-fold');
      expect(safetyFold).toBeDefined();
      expect(safetyFold!.tagName).toBe('DETAILS');
      expect(safetyFold!.hasAttribute('open')).toBe(false);

      for (const id of ['keepout-toggle', 'collision-guard-toggle']) {
        const el = findByTestId(safetyRoot, id);
        expect(el, `${id} should exist in level4 safety`).toBeDefined();
        expect(hasAncestor(el!, (n) => n === safetyFold)).toBe(true);
      }
    });
  });

  it('renders Level 3 and Level 5 Slot 03 & Slot 04 primary controls without secondary folds', () => {
    withMockDocument(() => {
      for (const lvl of [getLevel(3)!, getLevel(5)!]) {
        const motionRoot = buildSlotControls('motion', {
          config: lvl.initialConfig,
          controls: lvl.controls,
          availableTools: ['suction'],
          disabled: false,
          sceneId: lvl.id,
          isCampaign: true,
          onChange: noop,
        }) as unknown as MockElement;

        expect(findByTestId(motionRoot, 'motion-secondary-fold')).toBeUndefined();
        for (const id of ['via-z-slider', 'effective-tcp-speed']) {
          const el = findByTestId(motionRoot, id);
          expect(el, `${lvl.id} missing ${id}`).toBeDefined();
          expect(hasAncestor(el!, (n) => n.tagName === 'DETAILS')).toBe(false);
        }

        const safetyRoot = buildSlotControls('safety', {
          config: lvl.initialConfig,
          controls: lvl.controls,
          availableTools: ['suction'],
          disabled: false,
          sceneId: lvl.id,
          isCampaign: true,
          onChange: noop,
        }) as unknown as MockElement;

        expect(findByTestId(safetyRoot, 'safety-secondary-fold')).toBeUndefined();
        const keepout = findByTestId(safetyRoot, 'keepout-toggle');
        expect(keepout).toBeDefined();
        expect(hasAncestor(keepout!, (n) => n.tagName === 'DETAILS')).toBe(false);
      }
    });
  });

  it('formats effective-tcp-speed cleanly without internal formula strings', () => {
    withMockDocument(() => {
      const lvl3 = getLevel(3)!;
      const motionRoot = buildSlotControls('motion', {
        config: {
          ...lvl3.initialConfig,
          linearSpeedMps: 0.04,
          speedScale: 0.3,
        },
        controls: lvl3.controls,
        availableTools: ['suction'],
        disabled: false,
        sceneId: lvl3.id,
        isCampaign: true,
        onChange: noop,
      }) as unknown as MockElement;

      const eff = findByTestId(motionRoot, 'effective-tcp-speed');
      expect(eff).toBeDefined();
      expect(eff!.textContent).toMatch(/0\.012\s*m\/s/);
      for (const forbidden of ['min(', '规划器上限', 'planner cap']) {
        expect(eff!.textContent).not.toContain(forbidden);
        expect(motionRoot.textContent).not.toContain(forbidden);
      }
    });
  });

  it('handles sliders, presets, and dwell-fill scaleX transforms in Slot 03', () => {
    withMockDocument(() => {
      const lvl3 = getLevel(3)!;
      const lvl3Changes: Array<{ patch: Partial<JobRunConfig>; commit: boolean }> = [];
      const lvl3Root = buildSlotControls('motion', {
        config: { ...lvl3.initialConfig, viaPointZ: 0.11 },
        controls: lvl3.controls,
        availableTools: ['suction'],
        disabled: false,
        sceneId: lvl3.id,
        isCampaign: true,
        onChange: (patch, commit) => lvl3Changes.push({ patch, commit }),
      }) as unknown as MockElement;

      const viaCard = findByClass(lvl3Root, 'ctl-clearance')!;
      const viaReadout = findByClass(viaCard, 'ctl-value')!;
      const viaStatus = findByClass(viaCard, 'ctl-status')!;
      const coupledStrip = findByTestId(lvl3Root, 'coupled-clearance-strip')!;
      expect(viaReadout.textContent).toBe('110 mm');
      expect(viaStatus.classList.contains('is-danger')).toBe(true);
      expect(coupledStrip.textContent).toMatch(/64\s*mm/);

      const viaSlider = findByTestId(lvl3Root, 'via-z-slider')!;
      viaSlider.value = '0.045';
      dispatchEvent(viaSlider, 'input');
      expect(lvl3Changes[0]).toEqual({ patch: { viaPointZ: 0.045 }, commit: false });
      expect(viaReadout.textContent).toBe('45 mm');
      expect(viaStatus.classList.contains('is-danger')).toBe(true);

      dispatchEvent(viaSlider, 'change');
      expect(lvl3Changes[1]).toEqual({ patch: { viaPointZ: 0.045 }, commit: true });

      const viaPreset110 = findByTestId(lvl3Root, 'via-z-preset-110')!;
      dispatchEvent(viaPreset110, 'click');
      expect(lvl3Changes[2]).toEqual({ patch: { viaPointZ: 0.11 }, commit: true });
      expect(viaReadout.textContent).toBe('110 mm');
      expect(viaStatus.classList.contains('is-danger')).toBe(true);

      const paceStd = findByTestId(lvl3Root, 'pace-preset-std')!;
      dispatchEvent(paceStd, 'click');
      const eff = findByTestId(lvl3Root, 'effective-tcp-speed')!;
      expect(eff.textContent).toMatch(/0\.027\s*m\/s/);
      expect(lvl3Changes[3]).toEqual({
        patch: { speedScale: 0.45, linearSpeedMps: 0.06 },
        commit: true,
      });
      // pace-preset-std (0.45x * 0.06 m/s) has 6mm corner sag -> effective 104mm (>= 75mm), clearing is-danger to is-warn
      expect(viaStatus.classList.contains('is-danger')).toBe(false);
      expect(viaStatus.classList.contains('is-warn')).toBe(true);
      expect(coupledStrip.textContent).toMatch(/104\s*mm/);
      expect(coupledStrip.textContent).toMatch(/6\s*mm/);

      // Recommended config (0.35x * 0.04 m/s, viaPointZ 0.11) renders is-ok with 0mm corner sag
      const lvl3RecRoot = buildSlotControls('motion', {
        config: { ...lvl3.recommendedConfig },
        controls: lvl3.controls,
        availableTools: ['suction'],
        disabled: false,
        sceneId: lvl3.id,
        isCampaign: true,
        onChange: () => {},
      }) as unknown as MockElement;
      const recViaCard = findByClass(lvl3RecRoot, 'ctl-clearance')!;
      const recViaStatus = findByClass(recViaCard, 'ctl-status')!;
      const recCoupledStrip = findByTestId(lvl3RecRoot, 'coupled-clearance-strip')!;
      expect(recViaStatus.classList.contains('is-ok')).toBe(true);
      expect(recCoupledStrip.textContent).toMatch(/110\s*mm/);
      expect(recCoupledStrip.textContent).toMatch(/0\s*mm/);

      const lvl4 = getLevel(4)!;
      const lvl4Changes: Array<{ patch: Partial<JobRunConfig>; commit: boolean }> = [];
      const lvl4Root = buildSlotControls('motion', {
        config: lvl4.initialConfig,
        controls: lvl4.controls,
        availableTools: ['suction'],
        disabled: false,
        sceneId: lvl4.id,
        isCampaign: true,
        onChange: (patch, commit) => lvl4Changes.push({ patch, commit }),
      }) as unknown as MockElement;

      const dwellCard = findByClass(lvl4Root, 'ctl-dwell')!;
      const dwellFill = findByClass(dwellCard, 'dwell-fill')!;
      const dwellStatus = findByClass(dwellCard, 'ctl-status')!;
      const dwellSlider = findByTestId(lvl4Root, 'dwell-slider')!;

      dwellSlider.value = '1.8';
      dispatchEvent(dwellSlider, 'input');
      expect(lvl4Changes[0]).toEqual({ patch: { dwellS: 1.8 }, commit: false });
      expect(dwellFill.style.transform).toBe('scaleX(0.720)');
      expect(dwellFill.style.width).toBeUndefined();

      const dwellPresetShort = findByTestId(lvl4Root, 'dwell-preset-0.1')!;
      dispatchEvent(dwellPresetShort, 'click');
      expect(dwellFill.style.transform).toBe('scaleX(0.040)');
      expect(dwellStatus.classList.contains('is-danger')).toBe(true);
      expect(lvl4Changes[1]).toEqual({ patch: { dwellS: 0.1 }, commit: true });
    });
  });

  it('toggles Slot 04 consequence cards with ARIA state and exact servoPatch', () => {
    withMockDocument(() => {
      const lvl4 = getLevel(4)!;
      const lvl4Changes: Array<{ patch: Partial<JobRunConfig>; commit: boolean }> = [];
      const lvl4Safety = buildSlotControls('safety', {
        config: { ...lvl4.initialConfig, ngSorting: false },
        controls: lvl4.controls,
        availableTools: ['suction'],
        disabled: false,
        sceneId: lvl4.id,
        isCampaign: true,
        onChange: (patch, commit) => lvl4Changes.push({ patch, commit }),
      }) as unknown as MockElement;

      const ngToggle = findByTestId(lvl4Safety, 'ng-sorting-toggle')!;
      expect(ngToggle.getAttribute('aria-checked')).toBe('false');
      expect(ngToggle.classList.contains('is-on')).toBe(false);

      dispatchEvent(ngToggle, 'click');
      expect(ngToggle.getAttribute('aria-checked')).toBe('true');
      expect(ngToggle.classList.contains('is-on')).toBe(true);
      expect(lvl4Changes).toEqual([{ patch: { ngSorting: true }, commit: true }]);

      const lvl5 = getLevel(5)!;
      const lvl5Changes: Array<{ patch: Partial<JobRunConfig>; commit: boolean }> = [];
      const lvl5Safety = buildSlotControls('safety', {
        config: lvl5.initialConfig,
        controls: lvl5.controls,
        availableTools: ['suction'],
        disabled: false,
        sceneId: lvl5.id,
        isCampaign: true,
        onChange: (patch, commit) => lvl5Changes.push({ patch, commit }),
      }) as unknown as MockElement;

      const policyToggle = findByTestId(lvl5Safety, 'policy-toggle')!;
      expect(policyToggle.getAttribute('aria-checked')).toBe('false');
      dispatchEvent(policyToggle, 'click');
      expect(policyToggle.getAttribute('aria-checked')).toBe('true');
      expect(lvl5Changes).toEqual([
        {
          patch: {
            visionPipeline: {
              detector: 'yolo_detect',
              depth: false,
              maskFocus: false,
              onnxServo: true,
            },
            visionPreset: 'closed_loop',
            policyEnabled: true,
          },
          commit: true,
        },
      ]);
    });
  });

  it('suppresses all onChange callbacks when disabled is true across Slot 03, Slot 04, and Slot 01', () => {
    withMockDocument(() => {
      const lvl4 = getLevel(4)!;
      let calls = 0;
      const onChange = () => {
        calls += 1;
      };

      const motionRoot = buildSlotControls('motion', {
        config: lvl4.initialConfig,
        controls: lvl4.controls,
        availableTools: ['suction'],
        disabled: true,
        sceneId: lvl4.id,
        isCampaign: true,
        onChange,
      }) as unknown as MockElement;

      for (const [id, ev] of [
        ['via-z-slider', 'input'],
        ['via-z-slider', 'change'],
        ['via-z-preset-110', 'click'],
        ['dwell-slider', 'input'],
        ['dwell-slider', 'change'],
        ['speed-scale-slider', 'input'],
        ['speed-scale-slider', 'change'],
        ['linear-speed-slider', 'input'],
        ['linear-speed-slider', 'change'],
        ['pace-preset-safe', 'click'],
      ] as const) {
        const el = findByTestId(motionRoot, id)!;
        expect(el, `missing ${id}`).toBeDefined();
        if (ev !== 'click') el.value = '0.2';
        dispatchEvent(el, ev);
      }

      const safetyRoot = buildSlotControls('safety', {
        config: lvl4.initialConfig,
        controls: lvl4.controls,
        availableTools: ['suction'],
        disabled: true,
        sceneId: lvl4.id,
        isCampaign: true,
        onChange,
      }) as unknown as MockElement;

      for (const id of ['keepout-toggle', 'ng-sorting-toggle'] as const) {
        const el = findByTestId(safetyRoot, id)!;
        expect(el, `missing ${id}`).toBeDefined();
        dispatchEvent(el, 'click');
      }

      const toolRoot = buildSlotControls('tool', {
        config: { ...lvl4.initialConfig, toolId: 'default' },
        controls: lvl4.controls,
        availableTools: ['default', 'suction'],
        disabled: true,
        sceneId: lvl4.id,
        isCampaign: true,
        onChange,
      }) as unknown as MockElement;

      const suctionPill = findByTestId(toolRoot, 'tool-select-suction')!;
      expect(suctionPill).toBeDefined();
      dispatchEvent(suctionPill, 'click');

      expect(calls).toBe(0);
    });
  });

  it('renders template_pcb sandbox Slot 03 & Slot 04 flat without Level 4 folds', () => {
    withMockDocument(() => {
      const tpl = getTemplate('template_pcb')!;

      const motionRoot = buildSlotControls('motion', {
        config: tpl.initialConfig,
        controls: ALL_CONTROLS,
        availableTools: ['suction', 'default'],
        disabled: false,
        sceneId: tpl.id,
        isCampaign: false,
        onChange: noop,
      }) as unknown as MockElement;

      expect(findByTestId(motionRoot, 'dwell-slider')).toBeDefined();
      expect(findByTestId(motionRoot, 'motion-secondary-fold')).toBeUndefined();

      const safetyRoot = buildSlotControls('safety', {
        config: tpl.initialConfig,
        controls: ALL_CONTROLS,
        availableTools: ['suction', 'default'],
        disabled: false,
        sceneId: tpl.id,
        isCampaign: false,
        onChange: noop,
      }) as unknown as MockElement;

      expect(findByTestId(safetyRoot, 'ng-sorting-toggle')).toBeDefined();
      expect(findByTestId(safetyRoot, 'safety-secondary-fold')).toBeUndefined();
    });
  });
});

describe('Step 4: VisionPanel, WorkflowComposer, BOM/i18n, Ghost Trajectory & Exporter', () => {
  const okResult: EpisodeRunResult = {
    success: true,
    code: null,
    cycleTimeS: 14.0,
    simTimeS: 14.0,
    stagesCompleted: { stage1: true },
    collisionOccurred: false,
    torqueHoldOccurred: false,
    finalIo: {},
  };

  it('uses 直驱力控 and omits 双目 in B601-DM BOM and STRINGS.depthTip, with zero Playground in English STRINGS', () => {
    const b601Cfg: JobRunConfig = {
      toolId: 'suction',
      speedScale: 0.3,
      linearSpeedMps: 0.04,
      keepoutActive: true,
      policyEnabled: false,
    };
    const b601Summary = computeFeasibilityAndBom(b601Cfg, okResult, getLevel(3));
    const b601Item = b601Summary.bom.find((b) => b.sku === 'SEEED-102110756');
    expect(b601Item).toBeDefined();
    expect(b601Item!.nameZh).toContain('直驱力控');
    for (const item of b601Summary.bom) {
      expect(`${item.nameZh} ${item.nameEn} ${item.reasonZh} ${item.reasonEn}`).not.toContain('双目');
    }

    withMockDocument(() => {
      const prevLang = getLang();
      try {
        setLang('zh');
        expect(t('depthTip')).not.toContain('双目');
        setLang('en');
        expect(t('depthTip')).not.toContain('双目');

        const i18nSrc = fs.readFileSync(path.resolve(process.cwd(), 'src/i18n/index.ts'), 'utf8');
        const stringsBlockMatch = i18nSrc.match(/const STRINGS = \{([\s\S]*?)\} as const;/);
        expect(stringsBlockMatch).not.toBeNull();
        const keys = Array.from(stringsBlockMatch![1].matchAll(/^\s{2}([a-zA-Z0-9_]+):\s*\{/gm)).map(
          (m) => m[1] as StringKey
        );
        expect(keys.length).toBeGreaterThan(100);
        for (const k of keys) {
          const enVal = t(k);
          expect(enVal, `English STRINGS.${k} must not contain 'Playground'`).not.toMatch(/playground/i);
        }
      } finally {
        setLang(prevLang);
      }
    });
  });

  it('infers vision fault slot and synthesizes depth_no_semantics FailureVisual for depth_only TASK_UNSUPPORTED', () => {
    const depthOnlyConfig: JobRunConfig = {
      toolId: 'wide_cup_gripper',
      speedScale: 0.35,
      linearSpeedMps: 0.04,
      keepoutActive: true,
      visionPipeline: {
        detector: 'none',
        depth: true,
        maskFocus: false,
        onnxServo: false,
      },
      policyEnabled: false,
    };

    expect(inferFaultSlots('TASK_UNSUPPORTED', depthOnlyConfig, 'level2_vision')).toEqual(['vision']);

    const failBase: EpisodeRunResult = {
      success: false,
      code: 'TASK_UNSUPPORTED',
      cycleTimeS: 4.5,
      simTimeS: 4.5,
      stagesCompleted: {},
      collisionOccurred: false,
      torqueHoldOccurred: false,
      finalIo: { depth_no_semantics: 1 },
    };
    const withIo = ensureFailureVisual(failBase, 'level2_vision', depthOnlyConfig);
    expect(withIo.failureVisual?.archetype).toBe('perception_reject');
    expect(withIo.failureVisual?.kind).toBe('depth_no_semantics');

    const withoutIo = ensureFailureVisual(
      { ...failBase, finalIo: {} },
      'template_pcb',
      depthOnlyConfig
    );
    expect(withoutIo.failureVisual?.archetype).toBe('perception_reject');
    expect(withoutIo.failureVisual?.kind).toBe('depth_no_semantics');
  });

  it('renders VisionPanel X-Ray disclosure state, depth-only hint, and disabled click guards', () => {
    withMockDocument(() => {
      const lvl2 = getLevel(2)!;
      const lvl2Root = buildSlotControls('vision', {
        config: lvl2.initialConfig,
        controls: lvl2.controls,
        availableTools: ['wide_cup_gripper'],
        disabled: false,
        sceneId: 'level2_vision',
        isCampaign: true,
        onChange: noop,
      }) as unknown as MockElement;
      const lvl2Xray = findByTestId(lvl2Root, 'vision-preset-xray');
      expect(lvl2Xray).toBeDefined();
      expect(lvl2Xray!.tagName).toBe('DETAILS');
      expect(lvl2Xray!.open).toBe(false);

      const lvl5 = getLevel(5)!;
      const lvl5Root = buildSlotControls('vision', {
        config: lvl5.initialConfig,
        controls: lvl5.controls,
        availableTools: ['suction'],
        disabled: false,
        sceneId: 'level5_policy',
        isCampaign: true,
        onChange: noop,
      }) as unknown as MockElement;
      const lvl5Xray = findByTestId(lvl5Root, 'vision-preset-xray');
      expect(lvl5Xray).toBeDefined();
      expect(lvl5Xray!.open).toBe(true);

      // Switching from blind -> depth_only renders [data-testid="depth-only-hint"], while yolo_detect does not
      const tplPcb = getTemplate('template_pcb')!;
      const blindCfg: JobRunConfig = {
        ...tplPcb.initialConfig,
        visionPreset: 'blind',
        visionPipeline: presetToPipeline('blind'),
      };
      const changes: Array<{ patch: Partial<JobRunConfig>; commit: boolean }> = [];
      const composerBlindRoot = buildSlotControls('vision', {
        config: blindCfg,
        controls: ALL_CONTROLS,
        availableTools: ['suction', 'default'],
        disabled: false,
        sceneId: tplPcb.id,
        isCampaign: false,
        onChange: (patch, commit) => changes.push({ patch, commit }),
      }) as unknown as MockElement;
      expect(findByTestId(composerBlindRoot, 'depth-only-hint')).toBeUndefined();

      const depthToggle = findByTestId(composerBlindRoot, 'vision-depth-toggle')!;
      expect(depthToggle).toBeDefined();
      depthToggle.click();
      expect(changes).toHaveLength(1);
      const depthOnlyCfg: JobRunConfig = { ...blindCfg, ...changes[0].patch };
      expect(depthOnlyCfg.visionPipeline).toEqual({
        detector: 'none',
        depth: true,
        maskFocus: false,
        onnxServo: false,
      });

      const depthOnlyRoot = buildSlotControls('vision', {
        config: depthOnlyCfg,
        controls: ALL_CONTROLS,
        availableTools: ['suction', 'default'],
        disabled: false,
        sceneId: tplPcb.id,
        isCampaign: false,
        onChange: noop,
      }) as unknown as MockElement;
      expect(findByTestId(depthOnlyRoot, 'depth-only-hint')).toBeDefined();

      // Also verify campaign-mode (without visionComposer) renders depth-only-hint for depth_only and omits for yolo_detect
      const campaignDepthPanel = buildVisionPanel({
        config: depthOnlyCfg,
        controls: { visionSelector: true },
        availableTools: ['wide_cup_gripper'],
        disabled: false,
        sceneId: 'level2_vision',
        isCampaign: true,
        onChange: noop,
      }) as unknown as MockElement[];
      expect(
        campaignDepthPanel.some((n) => findByTestId(n, 'depth-only-hint') !== undefined)
      ).toBe(true);

      const yoloRoot = buildSlotControls('vision', {
        config: {
          ...tplPcb.initialConfig,
          visionPreset: 'yolo_detect',
          visionPipeline: presetToPipeline('yolo_detect'),
        },
        controls: ALL_CONTROLS,
        availableTools: ['suction', 'default'],
        disabled: false,
        sceneId: tplPcb.id,
        isCampaign: false,
        onChange: noop,
      }) as unknown as MockElement;
      expect(findByTestId(yoloRoot, 'depth-only-hint')).toBeUndefined();

      // Negative guard test: disabled: true suppresses onChange on real click events
      let disabledCalls = 0;
      const disabledRoot = buildSlotControls('vision', {
        config: blindCfg,
        controls: ALL_CONTROLS,
        availableTools: ['suction', 'default'],
        disabled: true,
        sceneId: tplPcb.id,
        isCampaign: false,
        onChange: () => {
          disabledCalls += 1;
        },
      }) as unknown as MockElement;

      for (const testid of [
        'vision-select-closed_loop',
        'vision-depth-toggle',
        'detector-kind-yolo_segment',
      ] as const) {
        const el = findByTestId(disabledRoot, testid)!;
        expect(el, `missing ${testid}`).toBeDefined();
        expect(el.disabled).toBe(true);
        el.dispatchEvent({ type: 'click', bubbles: true });
        el.click();
      }
      expect(disabledCalls).toBe(0);
    });
  });

  it('synchronizes WorkflowComposer stages bidirectionally with Slot 02/03/04 and enforces disabled guard', () => {
    const pcbInit = { ...getTemplate('template_pcb')!.initialConfig };
    const coffeeInit = { ...getTemplate('template_coffee')!.initialConfig };

    // Forward sync: Stage 1 (pickVision -> visionPreset / visionPipeline / policyEnabled)
    const pcbDepth = applyWorkflowStepPatch(pcbInit, 'template_pcb', { pickVision: 'depth_only' });
    expect(pcbDepth.visionPreset).toBeUndefined();
    expect(pcbDepth.visionPipeline).toEqual({
      detector: 'none',
      depth: true,
      maskFocus: false,
      onnxServo: false,
    });
    expect(pcbDepth.policyEnabled).toBe(false);
    expect(pcbDepth.sandboxWorkflow?.pickVision).toBe('depth_only');

    const pcbClosed = applyWorkflowStepPatch(pcbDepth, 'template_pcb', { pickVision: 'closed_loop' });
    expect(pcbClosed.visionPreset).toBe('closed_loop');
    expect(pcbClosed.visionPipeline).toEqual({
      detector: 'yolo_detect',
      depth: false,
      maskFocus: false,
      onnxServo: true,
    });
    expect(pcbClosed.policyEnabled).toBe(true);

    // Closed-loop workflow pickVision stays within SG2002 ION budget (42.5 MB <= 62.9 MB),
    // adding depth on top reaches 63.0 MB and exceeds budget, and restoring defaultWorkflowForTemplate returns to yolo_detect (38.0 MB)
    const tplCoffee = getTemplate('template_coffee')!;
    const coffeeClosed = applyWorkflowStepPatch(tplCoffee.initialConfig, 'template_coffee', {
      pickVision: 'closed_loop',
    });
    const closedIon = computeVisionIonBudget(coffeeClosed);
    expect(closedIon.exceeded).toBe(false);
    expect(closedIon.usedMb).toBe(42.5);

    const closedWithDepthIon = computeVisionIonBudget({
      ...coffeeClosed,
      visionPipeline: {
        ...coffeeClosed.visionPipeline!,
        depth: true,
      },
    });
    expect(closedWithDepthIon.usedMb).toBe(63.0);
    expect(closedWithDepthIon.exceeded).toBe(true);

    const coffeeRestored = applyWorkflowStepPatch(
      coffeeClosed,
      'template_coffee',
      defaultWorkflowForTemplate('template_coffee', tplCoffee.initialConfig)
    );
    expect(coffeeRestored.visionPreset).toBe('yolo_detect');
    const restoredIon = computeVisionIonBudget(coffeeRestored);
    expect(restoredIon.usedMb).toBe(38.0);
    expect(restoredIon.exceeded).toBe(false);

    // Forward sync: Stage 2 (stationMode -> dwellS)
    const pcbQuick = applyWorkflowStepPatch(pcbInit, 'template_pcb', { stationMode: 'quick_touch' });
    expect(pcbQuick.dwellS).toBe(0.4);
    const pcbSkip = applyWorkflowStepPatch(pcbQuick, 'template_pcb', { stationMode: 'skip_station' });
    expect(pcbSkip.dwellS).toBe(0);
    const pcbRestored = applyWorkflowStepPatch(pcbSkip, 'template_pcb', {
      stationMode: 'default_process',
    });
    expect(pcbRestored.dwellS).toBe(1.5);

    // Forward sync: Stage 3 (routeMode -> viaPointZ / ngSorting)
    const pcbArch = applyWorkflowStepPatch(pcbInit, 'template_pcb', { routeMode: 'arch_safe' });
    expect(pcbArch.viaPointZ).toBe(0.14);
    expect(pcbArch.collisionGuard).toBe(true);
    expect(pcbArch.keepoutActive).toBe(true);

    const coffeeIso = applyWorkflowStepPatch(coffeeInit, 'template_coffee', {
      routeMode: 'isolate_all',
    });
    expect(coffeeIso.ngSorting).toBe(true);
    const coffeeStd = applyWorkflowStepPatch(coffeeIso, 'template_coffee', {
      routeMode: 'standard_place',
    });
    expect(coffeeStd.ngSorting).toBeUndefined();
    expect(coffeeStd.viaPointZ).toBeUndefined();

    // Reverse sync: Slot 02/03/04 patches -> Stage 1/2/3 workflow pills
    const syncDepth = syncWorkflowFromSlotPatch(
      {
        ...pcbInit,
        visionPreset: undefined,
        visionPipeline: { detector: 'none', depth: true, maskFocus: false, onnxServo: false },
      },
      'template_pcb',
      pcbInit
    );
    expect(syncDepth.sandboxWorkflow?.pickVision).toBe('depth_only');

    const syncQuick = syncWorkflowFromSlotPatch({ ...pcbInit, dwellS: 0.4 }, 'template_pcb', pcbInit);
    expect(syncQuick.sandboxWorkflow?.stationMode).toBe('quick_touch');
    const syncSkip = syncWorkflowFromSlotPatch({ ...syncQuick, dwellS: 0 }, 'template_pcb', syncQuick);
    expect(syncSkip.sandboxWorkflow?.stationMode).toBe('skip_station');
    const syncDefaultDwell = syncWorkflowFromSlotPatch(
      { ...syncSkip, dwellS: 1.5 },
      'template_pcb',
      syncSkip
    );
    expect(syncDefaultDwell.sandboxWorkflow?.stationMode).toBe('default_process');

    const syncArch = syncWorkflowFromSlotPatch(
      { ...pcbInit, viaPointZ: 0.15 },
      'template_pcb',
      pcbInit
    );
    expect(syncArch.sandboxWorkflow?.routeMode).toBe('arch_safe');

    const syncIso = syncWorkflowFromSlotPatch(
      { ...coffeeInit, ngSorting: true },
      'template_coffee',
      coffeeInit
    );
    expect(syncIso.sandboxWorkflow?.routeMode).toBe('isolate_all');
    const syncIsoOff = syncWorkflowFromSlotPatch(
      { ...syncIso, ngSorting: false },
      'template_coffee',
      syncIso
    );
    expect(syncIsoOff.sandboxWorkflow?.routeMode).toBe('standard_place');
    expect(derivePickVisionFromConfig(syncDepth)).toBe('depth_only');
    expect(defaultWorkflowForTemplate('template_pcb', pcbInit)).toEqual({
      pickVision: 'yolo_detect',
      stationMode: 'default_process',
      routeMode: 'standard_place',
    });

    // DOM tests for buildWorkflowComposer
    withMockDocument(() => {
      const wfPatches: Array<Partial<SandboxWorkflowSpec>> = [];
      const openedSlots: string[] = [];

      const root = buildWorkflowComposer({
        templateId: 'template_pcb',
        config: pcbInit,
        activePhase: 2,
        disabled: false,
        onWorkflowChange: (patch) => wfPatches.push(patch),
        onOpenSlot: (slot) => openedSlots.push(slot),
      }) as unknown as MockElement;

      const phase1 = walkElements(root).find((n) => n.getAttribute('data-phase') === '1')!;
      const phase2 = walkElements(root).find((n) => n.getAttribute('data-phase') === '2')!;
      const phase3 = walkElements(root).find((n) => n.getAttribute('data-phase') === '3')!;
      expect(phase1.classList.contains('is-active-phase')).toBe(false);
      expect(phase2.classList.contains('is-active-phase')).toBe(true);
      expect(phase3.classList.contains('is-active-phase')).toBe(false);

      findByTestId(root, 'wf-pick-depth_only')!.click();
      findByTestId(root, 'wf-station-skip_station')!.click();
      findByTestId(root, 'wf-route-isolate_all')!.click();
      expect(wfPatches).toEqual([
        { pickVision: 'depth_only' },
        { stationMode: 'skip_station' },
        { routeMode: 'isolate_all' },
      ]);

      findByTestId(root, 'wf-open-slot-vision')!.click();
      findByTestId(root, 'wf-open-slot-motion')!.click();
      findByTestId(root, 'wf-open-slot-safety')!.click();
      expect(openedSlots).toEqual(['vision', 'motion', 'safety']);

      // Disabled guard
      let disabledWfCalls = 0;
      let disabledOpenCalls = 0;
      const disabledRoot = buildWorkflowComposer({
        templateId: 'template_pcb',
        config: pcbInit,
        activePhase: 1,
        disabled: true,
        onWorkflowChange: () => {
          disabledWfCalls += 1;
        },
        onOpenSlot: () => {
          disabledOpenCalls += 1;
        },
      }) as unknown as MockElement;

      for (const id of [
        'wf-pick-closed_loop',
        'wf-station-quick_touch',
        'wf-route-arch_safe',
        'wf-open-slot-vision',
        'wf-open-slot-motion',
        'wf-open-slot-safety',
      ]) {
        const btn = findByTestId(disabledRoot, id)!;
        expect(btn.disabled).toBe(true);
        btn.dispatchEvent({ type: 'click', bubbles: true });
        btn.click();
      }
      expect(disabledWfCalls).toBe(0);
      expect(disabledOpenCalls).toBe(0);
    });
  });

  it('computes workflow-aware preview ghost trajectories for skip_station, isolate_all, and arch_safe', () => {
    const pcbInit = getTemplate('template_pcb')!.initialConfig;
    const coffeeInit = getTemplate('template_coffee')!.initialConfig;

    // 1. Default workflow matches baseline exactly
    const pcbBaseline = computePreviewGhostTrajectory('template_pcb', pcbInit);
    const pcbDefaultWf = computePreviewGhostTrajectory('template_pcb', {
      ...pcbInit,
      sandboxWorkflow: {
        pickVision: 'yolo_detect',
        stationMode: 'default_process',
        routeMode: 'standard_place',
      },
    });
    expect(pcbDefaultWf).toEqual(pcbBaseline);
    expect(pcbBaseline.some((pt) => Math.hypot(pt[0] - 0.27, pt[1] - 0.01) < 1e-4)).toBe(true);

    const coffeeBaseline = computePreviewGhostTrajectory('template_coffee', coffeeInit);
    const coffeeDefaultWf = computePreviewGhostTrajectory('template_coffee', {
      ...coffeeInit,
      sandboxWorkflow: {
        pickVision: 'yolo_detect',
        stationMode: 'default_process',
        routeMode: 'standard_place',
      },
    });
    expect(coffeeDefaultWf).toEqual(coffeeBaseline);
    expect(coffeeBaseline.some((pt) => Math.hypot(pt[0] - 0.324, pt[1] - 0.084) < 1e-4)).toBe(true);

    // 2. skip_station removes middle station waypoints
    const pcbSkip = computePreviewGhostTrajectory('template_pcb', {
      ...pcbInit,
      sandboxWorkflow: {
        pickVision: 'yolo_detect',
        stationMode: 'skip_station',
        routeMode: 'standard_place',
      },
    });
    expect(pcbSkip.some((pt) => Math.hypot(pt[0] - 0.27, pt[1] - 0.01) < 1e-4)).toBe(false);

    const coffeeSkip = computePreviewGhostTrajectory('template_coffee', {
      ...coffeeInit,
      sandboxWorkflow: {
        pickVision: 'yolo_detect',
        stationMode: 'skip_station',
        routeMode: 'standard_place',
      },
    });
    expect(coffeeSkip.some((pt) => Math.hypot(pt[0] - 0.324, pt[1] - 0.084) < 1e-4)).toBe(false);
    expect(coffeeSkip.some((pt) => Math.hypot(pt[0] - 0.25, pt[1] - 0.17) < 1e-4)).toBe(false);

    // 3. isolate_all ends at quarantine [0.16, 0.14, ...]
    const pcbIso = computePreviewGhostTrajectory('template_pcb', {
      ...pcbInit,
      sandboxWorkflow: {
        pickVision: 'yolo_detect',
        stationMode: 'default_process',
        routeMode: 'isolate_all',
      },
    });
    const pcbEnd = pcbIso[pcbIso.length - 1];
    expect(pcbEnd[0]).toBeCloseTo(0.16, 4);
    expect(pcbEnd[1]).toBeCloseTo(0.14, 4);

    const coffeeIso = computePreviewGhostTrajectory('template_coffee', {
      ...coffeeInit,
      sandboxWorkflow: {
        pickVision: 'yolo_detect',
        stationMode: 'default_process',
        routeMode: 'isolate_all',
      },
    });
    const coffeeEnd = coffeeIso[coffeeIso.length - 1];
    expect(coffeeEnd[0]).toBeCloseTo(0.16, 4);
    expect(coffeeEnd[1]).toBeCloseTo(0.14, 4);

    // 4. arch_safe raises transit Z (>= 0.16 PCB, >= 0.165 coffee)
    const pcbArch = computePreviewGhostTrajectory('template_pcb', {
      ...pcbInit,
      sandboxWorkflow: {
        pickVision: 'yolo_detect',
        stationMode: 'default_process',
        routeMode: 'arch_safe',
      },
    });
    expect(Math.max(...pcbArch.map((pt) => pt[2]))).toBeGreaterThanOrEqual(0.16);

    const coffeeArch = computePreviewGhostTrajectory('template_coffee', {
      ...coffeeInit,
      sandboxWorkflow: {
        pickVision: 'yolo_detect',
        stationMode: 'default_process',
        routeMode: 'arch_safe',
      },
    });
    expect(Math.max(...coffeeArch.map((pt) => pt[2]))).toBeGreaterThanOrEqual(0.165);

    // 5. template_screwdriver uses screw coordinates (not PCB [0.23, -0.14]) across all workflow modes
    const screwInit = getTemplate('template_screwdriver')!.initialConfig;
    const screwDefault = computePreviewGhostTrajectory('template_screwdriver', screwInit);
    expect(screwDefault.some((pt) => Math.hypot(pt[0] - 0.23, pt[1] - -0.025) < 1e-4)).toBe(true);
    expect(screwDefault.some((pt) => Math.hypot(pt[0] - 0.27, pt[1] - 0.025) < 1e-4)).toBe(true);
    expect(screwDefault.some((pt) => Math.hypot(pt[0] - 0.23, pt[1] - -0.14) < 1e-4)).toBe(false);

    const screwSkip = computePreviewGhostTrajectory('template_screwdriver', {
      ...screwInit,
      sandboxWorkflow: {
        pickVision: 'blind',
        stationMode: 'skip_station',
        routeMode: 'standard_place',
      },
    });
    expect(screwSkip.some((pt) => Math.hypot(pt[0] - 0.23, pt[1] - -0.025) < 1e-4)).toBe(true);
    expect(screwSkip.some((pt) => Math.hypot(pt[0] - 0.27, pt[1] - 0.025) < 1e-4)).toBe(false);

    const screwIso = computePreviewGhostTrajectory('template_screwdriver', {
      ...screwInit,
      sandboxWorkflow: {
        pickVision: 'blind',
        stationMode: 'default_process',
        routeMode: 'isolate_all',
      },
    });
    const screwIsoEnd = screwIso[screwIso.length - 1];
    expect(screwIsoEnd[0]).toBeCloseTo(0.16, 4);
    expect(screwIsoEnd[1]).toBeCloseTo(0.14, 4);
    expect(screwIsoEnd[2]).toBeCloseTo(0.028, 4);

    const screwArch = computePreviewGhostTrajectory('template_screwdriver', {
      ...screwInit,
      sandboxWorkflow: {
        pickVision: 'blind',
        stationMode: 'default_process',
        routeMode: 'arch_safe',
      },
    });
    expect(Math.max(...screwArch.map((pt) => pt[2]))).toBeGreaterThanOrEqual(0.16);

    // 6. template_so101_pick uses SO-ARM101 pick/staging/bin coordinates (not PCB coords)
    const soInit = getTemplate('template_so101_pick')!.initialConfig;
    const soDefault = computePreviewGhostTrajectory('template_so101_pick', soInit);
    expect(soDefault.some((pt) => Math.hypot(pt[0] - 0.22, pt[1] - -0.068) < 1e-4)).toBe(true);
    expect(soDefault.some((pt) => Math.hypot(pt[0] - 0.22, pt[1] - 0.01) < 1e-4)).toBe(true);
    expect(soDefault.some((pt) => Math.hypot(pt[0] - 0.23, pt[1] - -0.14) < 1e-4)).toBe(false);
    const soDefaultEnd = soDefault[soDefault.length - 1];
    expect(soDefaultEnd[0]).toBeCloseTo(0.22, 4);
    expect(soDefaultEnd[1]).toBeCloseTo(0.08, 4);
    expect(soDefaultEnd[2]).toBeCloseTo(0.045, 4);

    const soSkip = computePreviewGhostTrajectory('template_so101_pick', {
      ...soInit,
      sandboxWorkflow: {
        pickVision: 'blind',
        stationMode: 'skip_station',
        routeMode: 'standard_place',
      },
    });
    expect(soSkip.some((pt) => Math.hypot(pt[0] - 0.22, pt[1] - 0.01) < 1e-4)).toBe(false);

    const soIso = computePreviewGhostTrajectory('template_so101_pick', {
      ...soInit,
      sandboxWorkflow: {
        pickVision: 'blind',
        stationMode: 'default_process',
        routeMode: 'isolate_all',
      },
    });
    const soIsoEnd = soIso[soIso.length - 1];
    expect(soIsoEnd[0]).toBeCloseTo(0.16, 4);
    expect(soIsoEnd[1]).toBeCloseTo(0.14, 4);
    expect(soIsoEnd[2]).toBeCloseTo(0.045, 4);

    const soArch = computePreviewGhostTrajectory('template_so101_pick', {
      ...soInit,
      sandboxWorkflow: {
        pickVision: 'blind',
        stationMode: 'default_process',
        routeMode: 'arch_safe',
      },
    });
    expect(Math.max(...soArch.map((pt) => pt[2]))).toBeGreaterThanOrEqual(0.16);
  });

  it('embeds program.workflow in deploy_profile.json and emits valid Python 3.8 syntax in main.py', () => {
    const wfSkipIso: SandboxWorkflowSpec = {
      pickVision: 'yolo_detect',
      stationMode: 'skip_station',
      routeMode: 'isolate_all',
    };
    const wfArchQuick: SandboxWorkflowSpec = {
      pickVision: 'closed_loop',
      stationMode: 'quick_touch',
      routeMode: 'arch_safe',
    };

    const cases = [
      { tpl: getTemplate('template_pcb')!, wf: wfSkipIso },
      { tpl: getTemplate('template_coffee')!, wf: wfSkipIso },
      { tpl: getTemplate('template_screwdriver')!, wf: wfArchQuick },
      { tpl: getTemplate('template_so101_pick')!, wf: wfSkipIso },
    ];

    for (const { tpl, wf } of cases) {
      const cfg = applyWorkflowStepPatch(tpl.initialConfig, tpl.id, wf);
      const profile = buildDeployProfileJson(cfg, tpl);
      expect(profile.program.workflow).toEqual(wf);

      const py = buildPython38MainPy(profile);
      expect(py).toContain('WORKFLOW = CONFIG["workflow"]');
      expect(py).toContain('# Phase 1: vision');
      expect(py).toContain('# Phase 2: station');
      expect(py).toContain('# Phase 3: route');
      expect(py).toContain(`"station_mode": "${wf.stationMode}"`);
      expect(py).toContain(`"route_mode": "${wf.routeMode}"`);
      if (wf.stationMode === 'skip_station') {
        expect(py).toContain("stationMode='skip_station'");
      }
      if (wf.routeMode === 'isolate_all') {
        expect(py).toContain('(0.16, 0.14');
      }

      // Verify Python 3.8 syntax via ast.parse(..., feature_version=(3, 8))
      execFileSync(
        'python3',
        ['-c', 'import sys, ast; ast.parse(sys.stdin.read(), feature_version=(3, 8))'],
        { input: py, encoding: 'utf8' }
      );
    }

    // Custom composer pipelines (yolo_obb, depth_only) must not report "blind" in CONFIG
    for (const pickVision of ['yolo_obb', 'depth_only'] as const) {
      const tpl = getTemplate('template_pcb')!;
      const cfg = applyWorkflowStepPatch(tpl.initialConfig, tpl.id, { pickVision });
      expect(cfg.visionPreset).toBeUndefined();
      const profile = buildDeployProfileJson(cfg, tpl);
      expect(profile.vision.preset).toBe(pickVision);
      const py = buildPython38MainPy(profile);
      expect(py).toContain(`"vision_preset": "${pickVision}"`);
      expect(py).toContain(`"vision_mode": "${pickVision}"`);
      expect(py).not.toContain('"vision_preset": "blind"');
      expect(py).not.toContain('"vision_mode": "blind"');
    }

    // Coffee template brew settle dwell honors quick_touch vs default_process while preserving 0.25s press dwell
    const coffeeTpl = getTemplate('template_coffee')!;
    const pyCoffeeDefault = buildPython38MainPy(
      buildDeployProfileJson(
        applyWorkflowStepPatch(coffeeTpl.initialConfig, coffeeTpl.id, { stationMode: 'default_process' }),
        coffeeTpl
      )
    );
    expect(pyCoffeeDefault).toContain('time.sleep(0.25)');
    expect(pyCoffeeDefault).toContain('time.sleep(0.60)');

    const pyCoffeeQuick = buildPython38MainPy(
      buildDeployProfileJson(
        applyWorkflowStepPatch(coffeeTpl.initialConfig, coffeeTpl.id, { stationMode: 'quick_touch' }),
        coffeeTpl
      )
    );
    expect(pyCoffeeQuick).toContain('time.sleep(0.25)');
    expect(pyCoffeeQuick).toContain('time.sleep(0.15)');
  });
});

describe('Sandbox workbench, bridge, spec & Python 3.8 exporter', () => {
  interface SandboxMockElement extends MockElement {
    focus: (opts?: unknown) => void;
    select: () => void;
    remove: () => void;
    replaceChildren: (...nodes: Array<MockElement | string>) => void;
    appendChild: (node: MockElement) => MockElement;
    contains: (node: unknown) => boolean;
    querySelector: (selector: string) => SandboxMockElement | null;
    querySelectorAll: (selector: string) => SandboxMockElement[];
    isConnected: boolean;
    offsetParent: Record<string, never> | null;
    id: string;
  }

  function makeSandboxMockElement(
    tag: string,
    getActive: () => SandboxMockElement | null,
    setActive: (el: SandboxMockElement | null) => void,
    isConnectedFn: (el: SandboxMockElement) => boolean
  ): SandboxMockElement {
    const base = makeMockElement(tag) as SandboxMockElement;
    base.offsetParent = {};
    base.id = '';
    const origSetAttr = base.setAttribute.bind(base);
    base.setAttribute = (k: string, v: string) => {
      origSetAttr(k, v);
      if (k === 'id') base.id = String(v);
    };
    Object.defineProperty(base, 'isConnected', {
      get: () => isConnectedFn(base),
      configurable: true,
    });
    base.focus = () => {
      setActive(base);
    };
    base.select = () => {};
    const origDispatch = base.dispatchEvent.bind(base);
    base.dispatchEvent = (ev: { type: string; target?: MockElement; bubbles?: boolean }) =>
      origDispatch({
        stopPropagation: () => {},
        preventDefault: () => {},
        ...ev,
      } as { type: string; target?: MockElement; bubbles?: boolean });
    base.click = () => {
      base.dispatchEvent({ type: 'click', bubbles: true });
    };
    base.remove = () => {
      if (base.parentElement) {
        const idx = base.parentElement.children.indexOf(base);
        if (idx >= 0) base.parentElement.children.splice(idx, 1);
        base.parentElement = null;
      }
    };
    base.replaceChildren = (...nodes: Array<MockElement | string>) => {
      for (const child of base.children) {
        if (typeof child !== 'string') child.parentElement = null;
      }
      base.children.length = 0;
      base.append(...nodes);
    };
    base.appendChild = (node: MockElement) => {
      base.append(node);
      return node;
    };
    base.contains = (target: unknown) => {
      if (!target || typeof target === 'string') return false;
      return walkElements(base).includes(target as MockElement);
    };
    const matchesSelector = (node: SandboxMockElement, selector: string): boolean => {
      const s = selector.trim();
      const attrMatch = s.match(/^\[([a-zA-Z0-9_-]+)="([^"]+)"\]$/);
      if (attrMatch) return node.getAttribute(attrMatch[1]) === attrMatch[2];
      if (s.startsWith('.')) return node.classList.contains(s.slice(1));
      if (s === 'button' || s === 'input' || s === 'select' || s === 'textarea') {
        return node.tagName === s.toUpperCase();
      }
      if (s === '[href]') return node.hasAttribute('href');
      if (s.startsWith('[tabindex]')) {
        const ti = node.getAttribute('tabindex');
        return ti !== null && ti !== '-1';
      }
      return false;
    };
    base.querySelectorAll = (selector: string) => {
      const parts = selector.split(',').map((p) => p.trim()).filter(Boolean);
      return walkElements(base)
        .filter((n) => n !== base)
        .map((n) => n as SandboxMockElement)
        .filter((n) => parts.some((p) => matchesSelector(n, p)));
    };
    base.querySelector = (selector: string) => base.querySelectorAll(selector)[0] ?? null;
    void getActive;
    return base;
  }

  function withSandboxMockDom<T>(
    fn: (env: {
      body: SandboxMockElement;
      docListeners: Map<string, Array<(ev: unknown) => void>>;
    }) => T
  ): T {
    const hadDoc = 'document' in globalThis;
    const hadWin = 'window' in globalThis;
    const origDoc = (globalThis as any).document;
    const origWin = (globalThis as any).window;

    let activeEl: SandboxMockElement | null = null;
    const docListeners = new Map<string, Array<(ev: unknown) => void>>();
    const bodyRef: { current: SandboxMockElement | null } = { current: null };
    const isConnectedFn = (el: SandboxMockElement): boolean => {
      if (!bodyRef.current) return false;
      return walkElements(bodyRef.current).includes(el);
    };
    const createEl = (tag: string): SandboxMockElement =>
      makeSandboxMockElement(tag, () => activeEl, (el) => { activeEl = el; }, isConnectedFn);
    const body = createEl('body');
    bodyRef.current = body;

    (globalThis as any).document = {
      documentElement: { lang: 'en' },
      body,
      get activeElement() {
        return activeEl;
      },
      createElement: createEl,
      createElementNS: (_ns: string, tag: string) => createEl(tag),
      querySelector: (selector: string) => body.querySelector(selector),
      querySelectorAll: (selector: string) => body.querySelectorAll(selector),
      addEventListener: (type: string, fn: (ev: unknown) => void) => {
        const list = docListeners.get(type) ?? [];
        list.push(fn);
        docListeners.set(type, list);
      },
      removeEventListener: (type: string, fn: (ev: unknown) => void) => {
        const list = docListeners.get(type);
        if (!list) return;
        const idx = list.indexOf(fn);
        if (idx >= 0) list.splice(idx, 1);
      },
    };
    (globalThis as any).window = {
      setTimeout: globalThis.setTimeout.bind(globalThis),
      clearTimeout: globalThis.clearTimeout.bind(globalThis),
    };

    try {
      return fn({ body, docListeners });
    } finally {
      if (hadDoc) (globalThis as any).document = origDoc;
      else delete (globalThis as any).document;
      if (hadWin) (globalThis as any).window = origWin;
      else delete (globalThis as any).window;
    }
  }

  it('computes dynamic clearance thresholds accurately across wallTopM values', () => {
    expect(computeDynamicClearance(0.11, 0.3, 0.05, 0).safeThresholdMm).toBe(0);
    expect(computeDynamicClearance().safeThresholdMm).toBe(75);
    expect(computeDynamicClearance(0.11, 0.3, 0.05, 0.05).safeThresholdMm).toBe(75);
    expect(computeDynamicClearance(0.11, 0.3, 0.05, 0.08).safeThresholdMm).toBe(105);
    expect(computeDynamicClearance(0.11, 0.3, 0.05, 0.11).safeThresholdMm).toBe(135);
  });

  it('recomposes MJCF XML and keepouts cleanly for divider, AOI gantry, and shuttle', () => {
    const baseXml = `<mujoco model="coffee_kiosk_world">
  <worldbody>
    <geom name="pickup_mat" type="box" pos="0.25 -0.16 0.001" size="0.065 0.065 0.001"/>
  </worldbody>
</mujoco>`;
    const baseKeepouts: KeepoutBoxSpec[] = [
      { name: 'espresso_column', min: [0.365, 0.03, 0], max: [0.46, 0.175, 0.25] },
    ];

    // 1. Inject divider + AOI gantry + shuttle on template_coffee
    const injected = patchSceneWorldXmlAndKeepouts(baseXml, baseKeepouts, 'template_coffee', {
      dividerHeightMm: 80,
      aoiColumnEnabled: true,
      shuttleMode: 'normal',
      jitterMm: 0,
      ngRatePct: 0,
    });
    expect(injected.xml).toContain('name="divider_wall"');
    expect(injected.xml).toContain('name="aoi_gantry"');
    expect(injected.xml).toContain('name="feeder_shuttle_base"');
    expect(injected.keepouts.map((k) => k.name)).toEqual([
      'espresso_column',
      'divider_wall',
      'aoi_column',
    ]);
    const dividerKo = injected.keepouts.find((k) => k.name === 'divider_wall')!;
    expect(dividerKo.max[2]).toBeCloseTo(0.085, 4);

    // 2. Re-patch to clean baseline: removes all injected bodies/geoms and dynamic keepouts with zero leftovers
    const cleaned = patchSceneWorldXmlAndKeepouts(
      injected.xml,
      injected.keepouts,
      'template_coffee',
      {
        dividerHeightMm: 0,
        aoiColumnEnabled: false,
        shuttleMode: 'off',
        jitterMm: 0,
        ngRatePct: 0,
      }
    );
    for (const leftover of [
      'divider_wall',
      'aoi_gantry',
      'aoi_column',
      'aoi_scanner_head',
      'feeder_shuttle_base',
      'feeder_shuttle_arm',
      'shuttle_housing',
      'shuttle_arm',
    ]) {
      expect(cleaned.xml).not.toContain(leftover);
    }
    expect(cleaned.keepouts.map((k) => k.name)).toEqual(['espresso_column']);

    // 3. template_so101_pick clamps dividerHeightMm 110 -> 80 and disables AOI / shuttle
    const soPatched = patchSceneWorldXmlAndKeepouts(baseXml, [], 'template_so101_pick', {
      dividerHeightMm: 110,
      aoiColumnEnabled: true,
      shuttleMode: 'fast',
      jitterMm: 15,
      ngRatePct: 100,
    });
    expect(soPatched.normalizedScene).toEqual({
      dividerHeightMm: 80,
      aoiColumnEnabled: false,
      shuttleMode: 'off',
      jitterMm: 15,
      ngRatePct: 0,
    });
    expect(soPatched.xml).toContain('name="divider_wall"');
    expect(soPatched.xml).not.toContain('aoi_gantry');
    expect(soPatched.xml).not.toContain('feeder_shuttle_base');
    expect(soPatched.keepouts.map((k) => k.name)).toEqual(['divider_wall']);

    // 4. Missing </worldbody> throws explicit error
    expect(() =>
      patchSceneWorldXmlAndKeepouts('<mujoco><worldbody/></mujoco>', [], 'template_pcb', {
        dividerHeightMm: 50,
        aoiColumnEnabled: false,
        shuttleMode: 'off',
        jitterMm: 0,
        ngRatePct: 0,
      })
    ).toThrow(/<\/worldbody>/);
  });

  it('validates sandbox patches atomically without mutating caller inputs', () => {
    const unknownKeyRes = validateSandboxPatch({ unknownField: 123 }, 'template_pcb');
    expect(unknownKeyRes.ok).toBe(false);
    if (!unknownKeyRes.ok) expect(unknownKeyRes.code).toBe('INVALID_PATCH');

    const emptyBlocksRes = validateSandboxPatch({ blocks: [] }, 'template_pcb');
    expect(emptyBlocksRes.ok).toBe(false);
    if (!emptyBlocksRes.ok) expect(emptyBlocksRes.code).toBe('INVALID_PATCH');

    const tooManyBlocks = Array.from({ length: 13 }, (_, i) => ({
      id: `blk_${i}`,
      kind: 'pick' as const,
    }));
    const overLimitRes = validateSandboxPatch({ blocks: tooManyBlocks }, 'template_pcb');
    expect(overLimitRes.ok).toBe(false);
    if (!overLimitRes.ok) expect(overLimitRes.code).toBe('INVALID_PATCH');

    const dupIdsRes = validateSandboxPatch(
      {
        blocks: [
          { id: 'dup_1', kind: 'detect', vision: 'yolo' },
          { id: 'dup_1', kind: 'pick' },
        ],
      },
      'template_pcb'
    );
    expect(dupIdsRes.ok).toBe(false);
    if (!dupIdsRes.ok) expect(dupIdsRes.code).toBe('INVALID_PATCH');

    const badTopViaZ = validateSandboxPatch({ viaPointZ: 0.01 }, 'template_pcb');
    expect(badTopViaZ.ok).toBe(false);
    if (!badTopViaZ.ok) expect(badTopViaZ.code).toBe('INVALID_PATCH');

    const badBlockViaZ = validateSandboxPatch(
      { blocks: [{ id: 'v1', kind: 'via', clearance: 'high', viaZ: 0.45 }] },
      'template_pcb'
    );
    expect(badBlockViaZ.ok).toBe(false);
    if (!badBlockViaZ.ok) expect(badBlockViaZ.code).toBe('INVALID_PATCH');

    const badSpeedLow = validateSandboxPatch({ speedScale: 0.01 }, 'template_pcb');
    expect(badSpeedLow.ok).toBe(false);
    if (!badSpeedLow.ok) expect(badSpeedLow.code).toBe('INVALID_PATCH');

    const badSpeedHigh = validateSandboxPatch({ speedScale: 1.5 }, 'template_pcb');
    expect(badSpeedHigh.ok).toBe(false);
    if (!badSpeedHigh.ok) expect(badSpeedHigh.code).toBe('INVALID_PATCH');

    // Unsupported capability on template_so101_pick + non-mutation assertion on frozen caller object
    const frozenInput = Object.freeze({
      scene: Object.freeze({
        dividerHeightMm: 80 as const,
        aoiColumnEnabled: true,
      }),
      blocks: Object.freeze([Object.freeze({ id: 'd1', kind: 'detect', vision: 'yolo' })]),
    });
    const soAoiRes = validateSandboxPatch(frozenInput, 'template_so101_pick');
    expect(soAoiRes.ok).toBe(false);
    if (!soAoiRes.ok) expect(soAoiRes.code).toBe('UNSUPPORTED_CAPABILITY');
    expect(frozenInput.scene.aoiColumnEnabled).toBe(true);

    // Valid patch clones nested objects instead of aliasing caller references
    const validInput: SandboxPatch = {
      scene: { dividerHeightMm: 80, jitterMm: 15 },
      blocks: [{ id: 'b1', kind: 'detect', vision: 'yolo' }],
      speedScale: 0.3,
    };
    const snapshot = structuredClone(validInput);
    const validRes = validateSandboxPatch(validInput, 'template_pcb');
    expect(validRes.ok).toBe(true);
    expect(validInput).toEqual(snapshot);
    if (validRes.ok) {
      validInput.scene!.dividerHeightMm = 0;
      validInput.blocks![0].vision = 'fixed';
      expect(validRes.patch.scene?.dividerHeightMm).toBe(80);
      expect(validRes.patch.blocks?.[0].vision).toBe('yolo');
    }
  });

  it('synchronizes blocks <-> JobRunConfig bidirectionally while preserving unrelated blocks', () => {
    const blocksNoVia: SandboxBlock[] = [
      createSandboxBlock('detect', 'template_pcb', { vision: 'rgb' }),
      createSandboxBlock('pick', 'template_pcb'),
      createSandboxBlock('station', 'template_pcb', { station: 'dwell', dwellS: 1.5 }),
      createSandboxBlock('place', 'template_pcb', { target: 'primary' }),
    ];
    const scene80: SandboxSceneSpec = {
      dividerHeightMm: 80,
      aoiColumnEnabled: false,
      shuttleMode: 'off',
      jitterMm: 0,
      ngRatePct: 0,
    };
    const cfgPatch = blocksToJobConfigPatch('template_pcb', blocksNoVia, scene80);
    expect(cfgPatch.viaPointZ).toBe(0.045);
    expect(cfgPatch.pathMode).toBe('direct_high');
    expect(cfgPatch.keepoutActive).toBe(true);

    const soBlocks: SandboxBlock[] = [
      createSandboxBlock('detect', 'template_so101_pick', { vision: 'rgb' }),
      createSandboxBlock('pick', 'template_so101_pick'),
      createSandboxBlock('place', 'template_so101_pick', { target: 'primary' }),
    ];
    const patchClean = blocksToJobConfigPatch('template_so101_pick', soBlocks, {
      dividerHeightMm: 0,
      aoiColumnEnabled: false,
      shuttleMode: 'off',
      jitterMm: 0,
      ngRatePct: 0,
    });
    expect(patchClean.keepoutActive).toBeUndefined();
    const patchDivider80 = blocksToJobConfigPatch('template_so101_pick', soBlocks, {
      dividerHeightMm: 80,
      aoiColumnEnabled: false,
      shuttleMode: 'off',
      jitterMm: 0,
      ngRatePct: 0,
    });
    expect(patchDivider80.keepoutActive).toBe(true);

    // Sync Slot 02 (vision), Slot 03 (motion), Slot 04 (safety) preserving unrelated blocks (pick + station(aoi))
    const initialBlocks: SandboxBlock[] = [
      { id: 'b_det', kind: 'detect', vision: 'fixed' },
      { id: 'b_pick', kind: 'pick' },
      { id: 'b_via', kind: 'via', clearance: 'high', viaZ: 0.11 },
      { id: 'b_aoi', kind: 'station', station: 'aoi' },
      { id: 'b_dwell', kind: 'station', station: 'dwell', dwellS: 1.5 },
      { id: 'b_place', kind: 'place', target: 'primary' },
    ];
    const afterVision = syncBlocksFromSlotPatch('template_pcb', initialBlocks, 'vision', {
      visionPreset: 'closed_loop',
    });
    expect(afterVision.find((b) => b.id === 'b_det')?.vision).toBe('yolo');
    expect(afterVision.map((b) => b.id)).toEqual([
      'b_det',
      'b_pick',
      'b_via',
      'b_aoi',
      'b_dwell',
      'b_place',
    ]);

    const afterMotion = syncBlocksFromSlotPatch('template_pcb', afterVision, 'motion', {
      viaPointZ: 0.14,
      dwellS: 0.4,
    });
    expect(afterMotion.find((b) => b.id === 'b_via')?.viaZ).toBe(0.14);
    expect(afterMotion.find((b) => b.id === 'b_dwell')?.dwellS).toBe(0.4);
    expect(afterMotion.find((b) => b.id === 'b_aoi')).toEqual({
      id: 'b_aoi',
      kind: 'station',
      station: 'aoi',
    });

    const afterSafety = syncBlocksFromSlotPatch('template_pcb', afterMotion, 'safety', {
      ngSorting: true,
    });
    expect(afterSafety.some((b) => b.kind === 'place' && b.target === 'ng_bin')).toBe(true);
    expect(afterSafety.slice(0, 6).map((b) => b.id)).toEqual([
      'b_det',
      'b_pick',
      'b_via',
      'b_aoi',
      'b_dwell',
      'b_place',
    ]);
    expect(initialBlocks[0].vision).toBe('fixed');
  });

  it('generates valid Python 3.8 script in block order and passes ast.parse', () => {
    const pcbTpl = getTemplate('template_pcb')!;
    const customBlocks: SandboxBlock[] = [
      { id: 'blk_det', kind: 'detect', vision: 'yolo' },
      { id: 'blk_pick', kind: 'pick' },
      { id: 'blk_via', kind: 'via', clearance: 'bypass', viaZ: 0.11 },
      { id: 'blk_aoi', kind: 'station', station: 'aoi' },
      { id: 'blk_ng', kind: 'place', target: 'ng_bin' },
    ];
    const customScene: SandboxSceneSpec = {
      dividerHeightMm: 80,
      aoiColumnEnabled: true,
      shuttleMode: 'normal',
      jitterMm: 15,
      ngRatePct: 30,
    };
    const cfg: JobRunConfig = {
      ...pcbTpl.initialConfig,
      sandboxScene: customScene,
      sandboxBlocks: customBlocks,
    };

    const py = generateSandboxPythonScript('template_pcb', cfg);
    expect(py).toContain('CONFIG = {');
    expect(py).toContain('with Arm(host=armd_base_url, enable=False, park_on_exit=False, force=False) as arm:');
    expect(py).toContain('arm.guard(CONFIG["guard_timeout_s"])');
    expect(py).toContain('arm.feed()');

    // Verify exact arm.* call sequence in run_single_cycle
    const idxScan = py.indexOf('arm.move_to_pose("scan"');
    const idxDetect1 = py.indexOf('arm.detect(min_score=0.4)');
    const idxGrasp = py.indexOf('arm.grasp(detected)');
    const idxBypass1 = py.indexOf('Bypass waypoint 1');
    const idxBypass2 = py.indexOf('Bypass waypoint 2');
    const idxAoiMove = py.indexOf('Move to AOI inspection vantage');
    const idxAoiDetect = py.indexOf('AOI quality scan');
    const idxPlaceNg = py.indexOf('arm.place(pose="bin_ng"');
    const idxHome = py.indexOf('arm.move_to_pose("home"');
    expect(idxScan).toBeGreaterThan(-1);
    expect(idxDetect1).toBeGreaterThan(idxScan);
    expect(idxGrasp).toBeGreaterThan(idxDetect1);
    expect(idxBypass1).toBeGreaterThan(idxGrasp);
    expect(idxBypass2).toBeGreaterThan(idxBypass1);
    expect(idxAoiMove).toBeGreaterThan(idxBypass2);
    expect(idxAoiDetect).toBeGreaterThan(idxAoiMove);
    expect(idxPlaceNg).toBeGreaterThan(idxAoiDetect);
    expect(idxHome).toBeGreaterThan(idxPlaceNg);

    // Also validate buildPython38MainPy delegation and Python 3.8 AST parsing
    const profile = buildDeployProfileJson(cfg, pcbTpl);
    const mainPy = buildPython38MainPy(profile);
    expect(mainPy).toContain('# Block 3: via (blk_via)');
    expect(mainPy).toContain('# Block 4: station (blk_aoi)');
    for (const source of [py, mainPy]) {
      execFileSync(
        'python3',
        ['-c', 'import sys, ast; ast.parse(sys.stdin.read(), feature_version=(3, 8))'],
        { input: source, encoding: 'utf8' }
      );
    }
  });

  it('renders SandboxWorkbench, handles block add/reorder/delete/cell presets, and opens Python modal', () => {
    withSandboxMockDom(({ body }) => {
      const tpl = getTemplate('template_pcb')!;
      let blocks = defaultBlocksForTemplate('template_pcb');
      let scene = defaultSandboxSceneForTemplate('template_pcb');
      const tabChanges: string[] = [];
      const expandedChanges: Array<string | null> = [];

      const renderWb = (activeTab: 'blocks' | 'cell') =>
        buildSandboxWorkbench({
          templateId: 'template_pcb',
          scene,
          blocks,
          config: { ...tpl.initialConfig, sandboxScene: scene, sandboxBlocks: blocks },
          activeTab,
          disabled: false,
          onTabChange: (tab) => tabChanges.push(tab),
          onExpandedChange: (id) => expandedChanges.push(id),
          onBlocksChange: (next) => {
            blocks = next;
          },
          onSceneChange: (next) => {
            scene = next;
          },
          onResetDefaults: () => {},
        }) as unknown as MockElement;

      const root = renderWb('blocks');
      const cards = walkElements(root).filter(
        (n) => n.getAttribute('data-testid') === 'sandbox-block-card'
      );
      expect(cards.length).toBe(5);

      // Add block via sandbox-add-via
      const beforeAdd = blocks.length;
      findByTestId(root, 'sandbox-add-via')!.click();
      expect(blocks.length).toBe(beforeAdd + 1);
      expect(blocks[blocks.length - 1].kind).toBe('via');
      expect(expandedChanges[expandedChanges.length - 1]).toBe(blocks[blocks.length - 1].id);

      // Reorder up / down
      const rootAfterAdd = renderWb('blocks');
      const idAt0 = blocks[0].id;
      const idAt1 = blocks[1].id;
      findByTestId(rootAfterAdd, 'block-up-1')!.click();
      expect(blocks[0].id).toBe(idAt1);
      expect(blocks[1].id).toBe(idAt0);

      const rootAfterUp = renderWb('blocks');
      findByTestId(rootAfterUp, 'block-down-0')!.click();
      expect(blocks[0].id).toBe(idAt0);
      expect(blocks[1].id).toBe(idAt1);

      // Delete block at index 2
      const rootAfterDown = renderWb('blocks');
      const removedId = blocks[2].id;
      findByTestId(rootAfterDown, 'block-del-2')!.click();
      expect(blocks.some((b) => b.id === removedId)).toBe(false);

      // Toggle Cell & Chaos tab and click preset
      findByTestId(rootAfterDown, 'sandbox-tab-cell')!.click();
      expect(tabChanges).toEqual(['cell']);

      const cellRoot = renderWb('cell');
      findByTestId(cellRoot, 'sandbox-preset-full_cell_chaos')!.click();
      expect(scene).toEqual(SANDBOX_SCENE_PRESETS.full_cell_chaos.build('template_pcb'));

      // Open Python Script Modal via toolbar button & directly, verify testids + non-empty code + close
      findByTestId(cellRoot, 'sandbox-view-python-btn')!.click();
      const modalFromBtn = body.querySelector('[data-testid="python-script-modal"]');
      expect(modalFromBtn).not.toBeNull();
      modalFromBtn!.querySelector('[data-testid="python-modal-close-btn"]')!.click();
      expect(body.querySelector('[data-testid="python-script-modal"]')).toBeNull();

      openPythonScriptModal({
        templateId: 'template_pcb',
        config: tpl.initialConfig,
        scene,
        blocks,
      });
      const modal = body.querySelector('[data-testid="python-script-modal"]');
      expect(modal).not.toBeNull();
      const codeEl = modal!.querySelector('[data-testid="python-modal-code"]');
      expect(codeEl).not.toBeNull();
      expect(codeEl!.textContent).toContain('with Arm(host=armd_base_url, enable=False, park_on_exit=False, force=False) as arm:');
      expect(codeEl!.textContent.length).toBeGreaterThan(200);

      modal!.querySelector('[data-testid="python-modal-close-btn"]')!.click();
      expect(body.querySelector('[data-testid="python-script-modal"]')).toBeNull();
    });
  });

  it('installs sandboxBridge (rebot-sandbox/v1), dispatches RPC methods, rejects invalid/unknown, and ignores non-protocol messages', async () => {
    const listeners = new Map<string, Array<(ev: unknown) => void>>();
    const postedToHost: Array<{ msg: unknown; origin: string }> = [];
    const postedToReply: Array<{ msg: unknown; origin: string }> = [];

    let state: SandboxStateSnapshot = {
      mode: 'sandbox',
      templateId: 'template_pcb',
      scene: defaultSandboxSceneForTemplate('template_pcb'),
      blocks: defaultBlocksForTemplate('template_pcb'),
      config: { ...getTemplate('template_pcb')!.initialConfig },
      lastResult: null,
      capabilities: getTemplateSandboxCapabilities('template_pcb'),
    };

    const mockResult: EpisodeRunResult = {
      success: true,
      code: null,
      cycleTimeS: 4.2,
      simTimeS: 4.2,
      stagesCompleted: { pcb_picked: true, pass_bin: true },
      collisionOccurred: false,
      torqueHoldOccurred: false,
      finalIo: {},
    };

    let controllerCallCount = 0;
    const controller: SandboxBridgeController = {
      getState: () => {
        controllerCallCount += 1;
        return state;
      },
      applyPatch: async (patch: unknown) => {
        controllerCallCount += 1;
        const v = validateSandboxPatch(patch, state.templateId);
        if (!v.ok) {
          return { ok: false, error: { code: v.code, message: v.error } };
        }
        const nextScene = normalizeSandboxSceneForTemplate(state.templateId, {
          ...state.scene,
          ...v.patch.scene,
        });
        const nextBlocks = v.patch.blocks ?? state.blocks;
        state = { ...state, scene: nextScene, blocks: nextBlocks };
        return { ok: true, state };
      },
      runTest: async (_seed?: number) => {
        controllerCallCount += 1;
        state = { ...state, lastResult: mockResult };
        return mockResult;
      },
      runBatch: async (count = 3) => ({ runs: count, passed: count }),
      reset: async () => state,
      exportArtifact: (): SandboxArtifactExport => {
        controllerCallCount += 1;
        return {
          protocol: SANDBOX_BRIDGE_PROTOCOL,
          templateId: state.templateId,
          deployProfile: buildDeployProfileJson(state.config, getTemplate(state.templateId)!),
          pythonScript: generateSandboxPythonScript(state.templateId, state.config),
          scene: state.scene,
          blocks: state.blocks,
        };
      },
    };

    const replyParent = {
      postMessage(msg: unknown, origin = '') {
        postedToHost.push({ msg, origin });
      },
    };
    const mockWindow = {
      parent: replyParent,
      location: { origin: 'https://host.example', href: 'https://host.example/' },
      addEventListener(type: string, fn: (ev: unknown) => void) {
        const list = listeners.get(type) ?? [];
        list.push(fn);
        listeners.set(type, list);
      },
      removeEventListener(type: string, fn: (ev: unknown) => void) {
        const list = listeners.get(type);
        if (!list) return;
        const idx = list.indexOf(fn);
        if (idx >= 0) list.splice(idx, 1);
      },
      postMessage(msg: unknown, origin = '') {
        postedToHost.push({ msg, origin });
      },
    } as unknown as Window & { __REBOT_SANDBOX__?: any };

    const { emitEvent, dispose } = installSandboxBridge(controller, mockWindow);
    expect(mockWindow.__REBOT_SANDBOX__?.protocol).toBe('rebot-sandbox/v1');

    const rpcSource = {
      postMessage(msg: unknown, origin: string) {
        postedToReply.push({ msg, origin });
      },
    };
    (mockWindow as any).opener = rpcSource;

    const sendRpc = async (
      data: unknown,
      origin = 'https://host.example',
      source: unknown = rpcSource
    ): Promise<SandboxBridgeResponse | undefined> => {
      postedToReply.length = 0;
      const ev = { data, origin, source };
      for (const fn of listeners.get('message') ?? []) {
        fn(ev);
      }
      await new Promise((r) => setTimeout(r, 0));
      if (postedToReply[0]) {
        expect(postedToReply[0].origin).toBe('https://host.example');
      }
      return postedToReply[0]?.msg as SandboxBridgeResponse | undefined;
    };

    // 0. Cross-origin and unauthorized-source messages are silently ignored
    const countBeforeOrigin = controllerCallCount;
    expect(
      await sendRpc({ protocol: SANDBOX_BRIDGE_PROTOCOL, id: 'evil_1', method: 'getState' }, 'https://evil.example')
    ).toBeUndefined();
    expect(
      await sendRpc({ protocol: SANDBOX_BRIDGE_PROTOCOL, id: 'evil_2', method: 'getState' }, 'https://host.example', {})
    ).toBeUndefined();
    expect(controllerCallCount).toBe(countBeforeOrigin);

    // 1. Messages without protocol === 'rebot-sandbox/v1' are ignored
    const countBeforeIgnored = controllerCallCount;
    expect(await sendRpc({ protocol: 'other-proto/v1', id: 'ign_1', method: 'getState' })).toBeUndefined();
    expect(await sendRpc({ id: 'ign_2', method: 'getState' })).toBeUndefined();
    expect(controllerCallCount).toBe(countBeforeIgnored);

    // 2. getState
    const rState = await sendRpc({ protocol: SANDBOX_BRIDGE_PROTOCOL, id: 'm1', method: 'getState' });
    expect(rState?.ok).toBe(true);
    expect((rState?.result as SandboxStateSnapshot).templateId).toBe('template_pcb');

    // 3. applyPatch (valid + invalid rejection)
    const rPatchOk = await sendRpc({
      protocol: SANDBOX_BRIDGE_PROTOCOL,
      id: 'm2',
      method: 'applyPatch',
      params: { scene: { dividerHeightMm: 80 } },
    });
    expect(rPatchOk?.ok).toBe(true);
    expect((rPatchOk?.result as SandboxStateSnapshot).scene.dividerHeightMm).toBe(80);

    const rPatchBad = await sendRpc({
      protocol: SANDBOX_BRIDGE_PROTOCOL,
      id: 'm3',
      method: 'applyPatch',
      params: { badField: true },
    });
    expect(rPatchBad?.ok).toBe(false);
    expect(rPatchBad?.error?.code).toBe('INVALID_PATCH');

    // 4. runTest
    const rRun = await sendRpc({
      protocol: SANDBOX_BRIDGE_PROTOCOL,
      id: 'm4',
      method: 'runTest',
      params: { seed: 42 },
    });
    expect(rRun?.ok).toBe(true);
    expect((rRun?.result as EpisodeRunResult).success).toBe(true);

    // 5. exportArtifact
    const rExport = await sendRpc({
      protocol: SANDBOX_BRIDGE_PROTOCOL,
      id: 'm5',
      method: 'exportArtifact',
    });
    expect(rExport?.ok).toBe(true);
    const artifact = rExport?.result as SandboxArtifactExport;
    expect(artifact.protocol).toBe('rebot-sandbox/v1');
    expect(artifact.pythonScript).toContain('with Arm(host=armd_base_url, enable=False, park_on_exit=False, force=False) as arm:');

    // 6. UNKNOWN_METHOD
    const rUnknown = await sendRpc({
      protocol: SANDBOX_BRIDGE_PROTOCOL,
      id: 'm6',
      method: 'unknownAction',
    });
    expect(rUnknown?.ok).toBe(false);
    expect(rUnknown?.error?.code).toBe('UNKNOWN_METHOD');

    // 7. emitEvent + subscribe + dispose
    const seenEvents: SandboxBridgeEvent[] = [];
    const unsub = mockWindow.__REBOT_SANDBOX__!.subscribe((ev: SandboxBridgeEvent) => {
      seenEvents.push(ev);
    });
    emitEvent('stateChanged', { templateId: 'template_pcb' });
    expect(seenEvents).toHaveLength(1);
    expect(seenEvents[0].event).toBe('stateChanged');
    expect(postedToHost.length).toBeGreaterThanOrEqual(1);
    expect(postedToHost.every((p) => p.origin === 'https://host.example')).toBe(true);
    unsub();

    dispose();
    expect(mockWindow.__REBOT_SANDBOX__).toBeUndefined();
    expect(listeners.get('message')?.length ?? 0).toBe(0);
  });

  it('R1 regression: validateSandboxPatch rejects unsafe quotes/newlines in block.id and toolId with INVALID_PATCH', () => {
    for (const unsafeId of ['a";import os', 'a\nb']) {
      const badBlockId = validateSandboxPatch(
        { blocks: [{ id: unsafeId, kind: 'pick' }] },
        'template_pcb'
      );
      expect(badBlockId.ok).toBe(false);
      if (!badBlockId.ok) expect(badBlockId.code).toBe('INVALID_PATCH');

      const badToolId = validateSandboxPatch({ toolId: unsafeId }, 'template_pcb');
      expect(badToolId.ok).toBe(false);
      if (!badToolId.ok) expect(badToolId.code).toBe('INVALID_PATCH');
    }
  });

  it('R1 regression: generateSandboxPythonScript sanitizes untrusted quotes/newlines and NaN numbers into valid Python 3.8 AST', () => {
    const pcbTpl = getTemplate('template_pcb')!;
    const untrustedBlocks: SandboxBlock[] = [
      { id: 'a";import os', kind: 'detect', vision: 'rgb' },
      { id: 'a\nb', kind: 'pick' },
      { id: 'via";\nimport sys', kind: 'via', clearance: 'high', viaZ: Number.NaN },
      { id: 'st\n#evil', kind: 'station', station: 'dwell', dwellS: Number.NaN },
      { id: 'plc"1', kind: 'place', target: 'primary' },
    ];
    const cfg: JobRunConfig = {
      ...pcbTpl.initialConfig,
      toolId: 'a";import os\n#',
      speedScale: Number.NaN,
      linearSpeedMps: Number.NaN,
      viaPointZ: Number.NaN,
      dwellS: Number.NaN,
      sandboxScene: defaultSandboxSceneForTemplate('template_pcb'),
      sandboxBlocks: untrustedBlocks,
    };

    const py = generateSandboxPythonScript('template_pcb', cfg);
    expect(py).not.toContain('NaN');
    expect(py).toContain('TOOL_ID = "a\\";import os\\n#"');
    execFileSync(
      'python3',
      ['-c', 'import sys, ast; ast.parse(sys.stdin.read(), feature_version=(3, 8))'],
      { input: py, encoding: 'utf8' }
    );
  });

  it('R1 regression: validateSandboxPatch rejects station=aoi and target=ng_bin inside blocks for template_so101_pick (UNSUPPORTED_CAPABILITY)', () => {
    const aoiBlockRes = validateSandboxPatch(
      { blocks: [{ id: 'so_aoi', kind: 'station', station: 'aoi' }] },
      'template_so101_pick'
    );
    expect(aoiBlockRes.ok).toBe(false);
    if (!aoiBlockRes.ok) expect(aoiBlockRes.code).toBe('UNSUPPORTED_CAPABILITY');

    const ngBlockRes = validateSandboxPatch(
      { blocks: [{ id: 'so_ng', kind: 'place', target: 'ng_bin' }] },
      'template_so101_pick'
    );
    expect(ngBlockRes.ok).toBe(false);
    if (!ngBlockRes.ok) expect(ngBlockRes.code).toBe('UNSUPPORTED_CAPABILITY');
  });

  it('R1 regression: installSandboxBridge rejects runBatch with count=0 and count=100 using INVALID_PARAMS', async () => {
    const listeners = new Map<string, Array<(ev: unknown) => void>>();
    const postedToReply: Array<{ msg: unknown; origin: string }> = [];
    let batchCalled = 0;

    const state: SandboxStateSnapshot = {
      mode: 'sandbox',
      templateId: 'template_pcb',
      scene: defaultSandboxSceneForTemplate('template_pcb'),
      blocks: defaultBlocksForTemplate('template_pcb'),
      config: { ...getTemplate('template_pcb')!.initialConfig },
      lastResult: null,
      capabilities: getTemplateSandboxCapabilities('template_pcb'),
    };

    const controller: SandboxBridgeController = {
      getState: () => state,
      applyPatch: async () => ({ ok: true, state }),
      runTest: async () => ({
        success: true,
        code: null,
        cycleTimeS: 1.0,
        simTimeS: 1.0,
        stagesCompleted: {},
        collisionOccurred: false,
        torqueHoldOccurred: false,
        finalIo: {},
      }),
      runBatch: async (count = 3) => {
        batchCalled += 1;
        return { runs: count, passed: count };
      },
      reset: async () => state,
      exportArtifact: () => ({
        protocol: SANDBOX_BRIDGE_PROTOCOL,
        templateId: state.templateId,
        deployProfile: buildDeployProfileJson(state.config, getTemplate(state.templateId)!),
        pythonScript: generateSandboxPythonScript(state.templateId, state.config),
        scene: state.scene,
        blocks: state.blocks,
      }),
    };

    const replySource = {
      postMessage(msg: unknown, origin: string) {
        postedToReply.push({ msg, origin });
      },
    };
    const mockWindow = {
      parent: null as unknown,
      opener: replySource,
      location: { origin: 'https://host.example', href: 'https://host.example/' },
      addEventListener(type: string, fn: (ev: unknown) => void) {
        const list = listeners.get(type) ?? [];
        list.push(fn);
        listeners.set(type, list);
      },
      removeEventListener(type: string, fn: (ev: unknown) => void) {
        const list = listeners.get(type);
        if (!list) return;
        const idx = list.indexOf(fn);
        if (idx >= 0) list.splice(idx, 1);
      },
      postMessage() {},
    } as unknown as Window & { __REBOT_SANDBOX__?: any };

    const { dispose } = installSandboxBridge(controller, mockWindow);
    const sendRpc = async (data: unknown): Promise<SandboxBridgeResponse | undefined> => {
      postedToReply.length = 0;
      const ev = {
        data,
        origin: 'https://host.example',
        source: replySource,
      };
      for (const fn of listeners.get('message') ?? []) {
        fn(ev);
      }
      await new Promise((r) => setTimeout(r, 0));
      return postedToReply[0]?.msg as SandboxBridgeResponse | undefined;
    };

    try {
      const resZero = await sendRpc({
        protocol: SANDBOX_BRIDGE_PROTOCOL,
        id: 'batch_0',
        method: 'runBatch',
        params: { count: 0 },
      });
      expect(resZero?.ok).toBe(false);
      expect(resZero?.error?.code).toBe('INVALID_PARAMS');

      const resOver = await sendRpc({
        protocol: SANDBOX_BRIDGE_PROTOCOL,
        id: 'batch_100',
        method: 'runBatch',
        params: { count: 100 },
      });
      expect(resOver?.ok).toBe(false);
      expect(resOver?.error?.code).toBe('INVALID_PARAMS');
      expect(batchCalled).toBe(0);
    } finally {
      dispose();
    }
  });

  it('R1 regression: SandboxWorkbench renders .wf-block-head-btn <button> with aria-expanded and openPythonScriptModal deduplicates modals and keydown listeners', () => {
    withSandboxMockDom(({ body, docListeners }) => {
      const tpl = getTemplate('template_pcb')!;
      const blocks = defaultBlocksForTemplate('template_pcb');
      const scene = defaultSandboxSceneForTemplate('template_pcb');
      const expandedChanges: Array<string | null> = [];

      const root = buildSandboxWorkbench({
        templateId: 'template_pcb',
        scene,
        blocks,
        config: { ...tpl.initialConfig, sandboxScene: scene, sandboxBlocks: blocks },
        activeTab: 'blocks',
        expandedBlockId: blocks[0].id,
        disabled: false,
        onTabChange: () => {},
        onExpandedChange: (id) => expandedChanges.push(id),
        onBlocksChange: () => {},
        onSceneChange: () => {},
        onResetDefaults: () => {},
      }) as unknown as MockElement;

      const headBtns = walkElements(root).filter((n) => n.classList.contains('wf-block-head-btn'));
      expect(headBtns).toHaveLength(blocks.length);
      headBtns.forEach((btn, idx) => {
        expect(btn.tagName).toBe('BUTTON');
        expect(btn.getAttribute('type')).toBe('button');
        expect(btn.getAttribute('aria-expanded')).toBe(idx === 0 ? 'true' : 'false');
      });

      headBtns[1].click();
      expect(expandedChanges).toEqual([blocks[1].id]);

      // Calling openPythonScriptModal twice leaves at most 1 modal and 1 keydown listener, and closing cleans up completely
      openPythonScriptModal({
        templateId: 'template_pcb',
        config: tpl.initialConfig,
        scene,
        blocks,
      });
      openPythonScriptModal({
        templateId: 'template_pcb',
        config: tpl.initialConfig,
        scene,
        blocks,
      });

      const modals = body.querySelectorAll('[data-testid="python-script-modal"]');
      expect(modals).toHaveLength(1);
      expect(docListeners.get('keydown') ?? []).toHaveLength(1);

      modals[0].querySelector('[data-testid="python-modal-close-btn"]')!.click();
      expect(body.querySelectorAll('[data-testid="python-script-modal"]')).toHaveLength(0);
      expect(docListeners.get('keydown') ?? []).toHaveLength(0);
    });
  });

  it('R2 regression: template_so101_pick rejects ngSorting=true with UNSUPPORTED_CAPABILITY and syncBlocksFromSlotPatch does not add ng_bin', () => {
    const res = validateSandboxPatch({ ngSorting: true }, 'template_so101_pick');
    expect(res.ok).toBe(false);
    if (!res.ok) expect(res.code).toBe('UNSUPPORTED_CAPABILITY');

    const baseBlocks = defaultBlocksForTemplate('template_so101_pick');
    const synced = syncBlocksFromSlotPatch('template_so101_pick', baseBlocks, 'safety', {
      ngSorting: true,
    });
    expect(synced.some((b) => b.kind === 'place' && b.target === 'ng_bin')).toBe(false);
    expect(synced).toEqual(baseBlocks);
  });

  it('R2 regression: direct window.__REBOT_SANDBOX__.runBatch(0) and runBatch(100) reject with error.code === INVALID_PARAMS', async () => {
    const listeners = new Map<string, Array<(ev: unknown) => void>>();
    let batchCalled = 0;

    const state: SandboxStateSnapshot = {
      mode: 'sandbox',
      templateId: 'template_pcb',
      scene: defaultSandboxSceneForTemplate('template_pcb'),
      blocks: defaultBlocksForTemplate('template_pcb'),
      config: { ...getTemplate('template_pcb')!.initialConfig },
      lastResult: null,
      capabilities: getTemplateSandboxCapabilities('template_pcb'),
    };

    const controller: SandboxBridgeController = {
      getState: () => state,
      applyPatch: async () => ({ ok: true, state }),
      runTest: async () => ({
        success: true,
        code: null,
        cycleTimeS: 1.0,
        simTimeS: 1.0,
        stagesCompleted: {},
        collisionOccurred: false,
        torqueHoldOccurred: false,
        finalIo: {},
      }),
      runBatch: async (count = 3) => {
        batchCalled += 1;
        return { runs: count, passed: count };
      },
      reset: async () => state,
      exportArtifact: () => ({
        protocol: SANDBOX_BRIDGE_PROTOCOL,
        templateId: state.templateId,
        deployProfile: buildDeployProfileJson(state.config, getTemplate(state.templateId)!),
        pythonScript: generateSandboxPythonScript(state.templateId, state.config),
        scene: state.scene,
        blocks: state.blocks,
      }),
    };

    const mockWindow = {
      parent: null as unknown,
      addEventListener(type: string, fn: (ev: unknown) => void) {
        const list = listeners.get(type) ?? [];
        list.push(fn);
        listeners.set(type, list);
      },
      removeEventListener(type: string, fn: (ev: unknown) => void) {
        const list = listeners.get(type);
        if (!list) return;
        const idx = list.indexOf(fn);
        if (idx >= 0) list.splice(idx, 1);
      },
      postMessage() {},
    } as unknown as Window & { __REBOT_SANDBOX__?: any };

    const { dispose } = installSandboxBridge(controller, mockWindow);
    try {
      await expect(mockWindow.__REBOT_SANDBOX__!.runBatch(0)).rejects.toMatchObject({
        code: 'INVALID_PARAMS',
      });
      await expect(mockWindow.__REBOT_SANDBOX__!.runBatch(100)).rejects.toMatchObject({
        code: 'INVALID_PARAMS',
      });
      expect(batchCalled).toBe(0);
    } finally {
      dispose();
    }
  });

  it('R2 regression: SandboxWorkbench renders data-testid="block-toggle-0" on .wf-block-head-btn', () => {
    withSandboxMockDom(() => {
      const tpl = getTemplate('template_pcb')!;
      const blocks = defaultBlocksForTemplate('template_pcb');
      const scene = defaultSandboxSceneForTemplate('template_pcb');

      const root = buildSandboxWorkbench({
        templateId: 'template_pcb',
        scene,
        blocks,
        config: { ...tpl.initialConfig, sandboxScene: scene, sandboxBlocks: blocks },
        activeTab: 'blocks',
        expandedBlockId: blocks[0].id,
        disabled: false,
        onTabChange: () => {},
        onExpandedChange: () => {},
        onBlocksChange: () => {},
        onSceneChange: () => {},
        onResetDefaults: () => {},
      }) as unknown as MockElement;

      const headBtns = walkElements(root).filter((n) => n.classList.contains('wf-block-head-btn'));
      expect(headBtns.length).toBeGreaterThan(0);
      expect(headBtns[0].getAttribute('data-testid')).toBe('block-toggle-0');
    });
  });

  it('R2 regression: generateSandboxPythonScript(template_pcb) with dwellS=5.0 emits guard_timeout_s=15.0 and arm.feed() after time.sleep(5.00)', () => {
    const pcbTpl = getTemplate('template_pcb')!;
    const scene = defaultSandboxSceneForTemplate('template_pcb');
    const blocks = defaultBlocksForTemplate('template_pcb').map((b) =>
      b.kind === 'station' ? { ...b, dwellS: 5.0 } : b
    );
    const cfg: JobRunConfig = {
      ...pcbTpl.initialConfig,
      dwellS: 5.0,
      sandboxScene: scene,
      sandboxBlocks: blocks,
    };

    const py = generateSandboxPythonScript('template_pcb', cfg);
    expect(py).toContain('"guard_timeout_s": 15.0');
    expect(py).toContain('time.sleep(5.00)\n    arm.feed()');
  });

  it('patchSceneWorldXmlAndKeepouts overrides template keepouts in XML/boxes and armd.wasm enforces imported keepouts', async () => {
    const baseXml = '<mujoco><worldbody></worldbody></mujoco>';
    const sceneSpec = {
      ...defaultSandboxSceneForTemplate('template_pcb'),
      dividerHeightMm: 110 as const,
    };
    const deviceDivider: KeepoutBoxSpec = {
      name: 'divider_wall',
      min: [0.2, -0.02, 0.0],
      max: [0.3, 0.02, 0.11],
      min_m: [0.2, -0.02, 0.0],
      max_m: [0.3, 0.02, 0.11],
    };
    const customBlocker: KeepoutBoxSpec = {
      name: 'imported_guard',
      min: [0.1, -0.04, 0.25],
      max: [0.45, 0.04, 0.45],
      min_m: [0.1, -0.04, 0.25],
      max_m: [0.45, 0.04, 0.45],
    };

    const patchedCustom = patchSceneWorldXmlAndKeepouts(baseXml, [], 'template_pcb', sceneSpec, [
      deviceDivider,
      customBlocker,
    ]);
    // Device divider_wall coordinates Y=[-0.02, 0.02] override template divider_wall Y=[-0.07, -0.06]
    const divBox = patchedCustom.keepouts.find((b) => b.name === 'divider_wall')!;
    expect(divBox.min).toEqual([0.2, -0.02, 0.0]);
    expect(divBox.max).toEqual([0.3, 0.02, 0.11]);
    expect(patchedCustom.xml).toContain('name="divider_wall" type="box" pos="0.25 0 0.055"');
    expect(patchedCustom.xml).toContain(`name="${CUSTOM_KEEPOUT_GEOM_PREFIX}0_imported_guard" type="box" pos="0.275 0 0.35"`);

    // Clearing customKeepouts restores template divider geometry
    const patchedDefault = patchSceneWorldXmlAndKeepouts(baseXml, [], 'template_pcb', sceneSpec, []);
    const tplDiv = patchedDefault.keepouts.find((b) => b.name === 'divider_wall')!;
    expect(tplDiv.min[1]).toBeLessThan(-0.05);
    expect(patchedDefault.xml).not.toContain('imported_guard');
    expect(patchedDefault.xml).not.toContain(CUSTOM_KEEPOUT_GEOM_PREFIX);

    // Preserves non-obstacle 'cup' geom, omits duplicate 'aoi_column', stays idempotent on re-patch, rejects >16 boxes
    const cupXml = '<mujoco><worldbody><geom name="cup" type="cylinder" pos="0.2 0 0.03" size="0.03 0.03"/><body name="aoi_gantry" pos="0 0 0"><geom name="aoi_column" type="box" pos="0 0 0" size="0.01 0.01 0.01"/></body></worldbody></mujoco>';
    const pcbWithAoi = { ...sceneSpec, aoiColumnEnabled: true };
    const overridden = patchSceneWorldXmlAndKeepouts(cupXml, [], 'template_pcb', pcbWithAoi, [
      { name: 'cup', min: [0.18, -0.04, 0], max: [0.24, 0.04, 0.08] },
      { name: 'aoi_column', min: [0.24, -0.02, 0], max: [0.29, 0.02, 0.14] },
    ]);
    expect(overridden.xml).toContain('name="cup"');
    expect(overridden.xml).toContain(`name="${CUSTOM_KEEPOUT_GEOM_PREFIX}0_cup"`);
    expect(overridden.xml.match(/name="aoi_column"/g)).toBeNull();
    expect(overridden.xml).toContain(`name="${CUSTOM_KEEPOUT_GEOM_PREFIX}1_aoi_column"`);
    const repatched = patchSceneWorldXmlAndKeepouts(overridden.xml, [], 'template_pcb', pcbWithAoi, []);
    expect(repatched.xml).not.toContain(CUSTOM_KEEPOUT_GEOM_PREFIX);
    expect(repatched.xml).toContain('name="cup"');

    const overflowCustom = Array.from({ length: MAX_KEEPOUT_BOXES + 1 }, (_, i) => ({
      name: `extra_${i}`,
      min: [0.1, -0.05, 0] as [number, number, number],
      max: [0.2, 0.05, 0.1] as [number, number, number],
    }));
    expect(() =>
      patchSceneWorldXmlAndKeepouts(baseXml, [], 'template_pcb', sceneSpec, overflowCustom)
    ).toThrow(/exceeds maximum/);

    // Live armd.wasm enforcement when built
    const publicWasmPath = path.resolve(__dirname, '../public/wasm/armd_core.wasm');
    const targetWasmPath =
      process.env.ARMD_WASM_PATH ||
      path.resolve(__dirname, '../../rebot-armd-public/target/wasm32-unknown-unknown/release/armd.wasm');
    const wasmPath = fs.existsSync(publicWasmPath)
      ? publicWasmPath
      : fs.existsSync(targetWasmPath)
        ? targetWasmPath
        : null;
    if (!wasmPath) return;

    const armd = await ArmdCoreWasm.loadFromBytes(fs.readFileSync(wasmPath));
    await armd.initProfile('b601dm');
    await armd.setKeepout([]);
    const inspectQ = [0.0, -1.167, -1.565, 1.435, 0.0, Math.PI / 2];
    const fk = await armd.fkPose(inspectQ);
    expect(fk.ok && fk.xyz).toBeTruthy();
    const goalXyz: [number, number, number] = [
      fk.xyz![0] + 0.04,
      fk.xyz![1],
      fk.xyz![2],
    ];
    const clearPlan = await armd.planCartesian({
      q0_motor: inspectQ,
      goal: { xyz: goalXyz },
      speed_mps: 0.04,
      speed_scale: 0.5,
    });
    expect(clearPlan.ok).toBe(true);

    // Install imported keepout across that exact goal point -> planner rejects with WORKSPACE_VIOLATION
    await armd.setKeepout([
      {
        name: 'imported_path_blocker',
        min: [goalXyz[0] - 0.05, goalXyz[1] - 0.05, goalXyz[2] - 0.05],
        max: [goalXyz[0] + 0.05, goalXyz[1] + 0.05, goalXyz[2] + 0.05],
      },
    ]);
    const blockedPlan = await armd.planCartesian({
      q0_motor: inspectQ,
      goal: { xyz: goalXyz },
      speed_mps: 0.04,
      speed_scale: 0.5,
    });
    expect(blockedPlan.ok).toBe(false);
    expect(String(blockedPlan.error || blockedPlan.code || '')).toContain('WORKSPACE_VIOLATION');

    // PhysicsEngineWorker rejects >16 keepout boxes synchronously via installKeepoutsOrThrow & preserves atomic handles on invalid XML
    const worker = new PhysicsEngineWorker();
    await worker.init('./public');
    expect(() => (worker as any).installKeepoutsOrThrow(overflowCustom)).toThrow(/exceeds max limit/);

    const pcbBundlePath = path.resolve(process.cwd(), 'public/bundles/template_pcb/bundle.json');
    if (fs.existsSync(pcbBundlePath)) {
      const pcbBundle = JSON.parse(fs.readFileSync(pcbBundlePath, 'utf8'));
      pcbBundle.bundle_url = path.resolve(process.cwd(), 'public/bundles/template_pcb') + '/';
      await worker.loadBundle(pcbBundle, 42);
      await worker.ensureSandboxSceneComposed(
        'template_pcb',
        defaultSandboxSceneForTemplate('template_pcb'),
        [
          { name: 'fixture_A', min: [0.18, -0.05, 0], max: [0.24, 0.05, 0.09] },
          { name: 'cup_pad_left', min: [0.16, 0.08, 0], max: [0.20, 0.12, 0.04] },
        ]
      );
      const metasNow = worker.getGeomMetas();
      const fixtureMeta = metasNow.find((g) => g.name === `${CUSTOM_KEEPOUT_GEOM_PREFIX}0_fixture_A`);
      const padMeta = metasNow.find((g) => g.name === `${CUSTOM_KEEPOUT_GEOM_PREFIX}1_cup_pad_left`);
      expect(fixtureMeta).toBeDefined();
      expect(padMeta).toBeDefined();
      expect((worker as any).obstacleGeoms.has(fixtureMeta!.id)).toBe(true);
      expect((worker as any).obstacleGeoms.has(padMeta!.id)).toBe(true);
      expect((worker as any).leftFingerGeoms.has(padMeta!.id)).toBe(false);
      expect((worker as any).rightFingerGeoms.has(padMeta!.id)).toBe(false);
      expect((worker as any).armToolGeoms.has(padMeta!.id)).toBe(false);

      const prevModel = (worker as any).model;
      const prevBundleRef = (worker as any).currentBundle;
      const prevIoSnap = { ...(worker as any).io };
      const prevKeepoutsSnap = JSON.parse(JSON.stringify((worker as any).baseKeepouts));
      let policyReleaseCalls = 0;
      const mockPolicySession = { release: async () => { policyReleaseCalls += 1; } };
      (worker as any).policySession = mockPolicySession;

      // 1. Failed loadBundle with broken XML leaves handles, metadata, IO, keepouts, and policySession intact
      await expect(
        worker.loadBundle({ ...pcbBundle, mjcf_xml: '<mujoco><broken' }, 42)
      ).rejects.toThrow();
      expect((worker as any).model).toBe(prevModel);
      expect((worker as any).currentBundle).toBe(prevBundleRef);
      expect((worker as any).io).toEqual(prevIoSnap);
      expect((worker as any).baseKeepouts).toEqual(prevKeepoutsSnap);
      expect(policyReleaseCalls).toBe(0);
      expect((worker as any).policySession).toBe(mockPolicySession);

      // 2. Failed loadBundle with valid XML but 17 manifest keepout boxes also preserves previous engine state atomically
      const seventeenBoxes = Array.from({ length: 17 }, (_, i) => ({
        name: `overflow_manifest_${i}`,
        min: [0.18 + i * 0.005, -0.04, 0],
        max: [0.19 + i * 0.005, 0.04, 0.05],
      }));
      await expect(
        worker.loadBundle(
          {
            ...pcbBundle,
            bundle_id: 'overflow_bundle',
            scene_manifest: { ...(pcbBundle.scene_manifest || {}), keepout_boxes: seventeenBoxes },
          },
          42
        )
      ).rejects.toThrow(/exceeds max limit/);
      expect((worker as any).model).toBe(prevModel);
      expect((worker as any).currentBundle).toBe(prevBundleRef);
      expect((worker as any).io).toEqual(prevIoSnap);
      expect((worker as any).baseKeepouts).toEqual(prevKeepoutsSnap);
      expect(policyReleaseCalls).toBe(0);
      expect((worker as any).policySession).toBe(mockPolicySession);

      // Existing worker can still run cleanly after failed atomic loadBundle attempts
      (worker as any).policySession = null;
      const runCfg = { ...getTemplate('template_pcb')!.initialConfig, toolId: 'suction' };
      await worker.setConfig(runCfg);
      const postFailCycle = await worker.runJobProgram(runCfg, undefined, true);
      expect(postFailCycle).toBeDefined();
    }
  }, 20000);

  it('StaticWasmAdapter serializes concurrent setConfig RPCs and generateSandboxPythonScript handles template_pcb+default vs custom_suction', async () => {
    // 1. StaticWasmAdapter.setConfig serialization + failed queued setConfig preserves last accepted config (High #11)
    const origWorker = (globalThis as any).Worker;
    const rpcEvents: string[] = [];
    const runConfigsSent: Array<string | undefined> = [];
    class MockDelayedWorker {
      onmessage: ((ev: { data: any }) => void) | null = null;
      onerror: ((ev: any) => void) | null = null;
      postMessage(msg: any) {
        if (msg.type === 'init') {
          setTimeout(() => this.onmessage?.({ data: { id: msg.id, ok: true, data: {} } }), 0);
          return;
        }
        if (msg.type === 'setConfig') {
          const tag = msg.payload?.config?.toolId;
          rpcEvents.push(`start:${tag}`);
          if (tag === 'reject_second') {
            setTimeout(() => {
              rpcEvents.push(`err:${tag}`);
              this.onmessage?.({ data: { id: msg.id, ok: false, error: 'REJECTED_CFG' } });
            }, 2);
            return;
          }
          const delay = tag === 'first_slow' ? 25 : 2;
          setTimeout(() => {
            rpcEvents.push(`end:${tag}`);
            this.onmessage?.({ data: { id: msg.id, ok: true, data: {} } });
          }, delay);
          return;
        }
        if (msg.type === 'runJobProgram') {
          runConfigsSent.push(msg.payload?.config?.toolId);
          setTimeout(
            () =>
              this.onmessage?.({
                data: {
                  id: msg.id,
                  ok: true,
                  data: {
                    success: true,
                    code: null,
                    cycleTimeS: 1,
                    simTimeS: 1,
                    stagesCompleted: {},
                    collisionOccurred: false,
                    torqueHoldOccurred: false,
                    finalIo: {},
                  },
                },
              }),
            0
          );
        }
      }
      terminate() {}
    }
    try {
      (globalThis as any).Worker = MockDelayedWorker;
      const wasmAdapter = new StaticWasmAdapter();
      await wasmAdapter.init('./');
      const baseCfg = { ...getTemplate('template_pcb')!.initialConfig };
      const p1 = wasmAdapter.setConfig({ ...baseCfg, toolId: 'first_slow' });
      const p2 = wasmAdapter.setConfig({ ...baseCfg, toolId: 'second_fast' });
      await Promise.all([p1, p2]);
      expect(rpcEvents).toEqual([
        'start:first_slow',
        'end:first_slow',
        'start:second_fast',
        'end:second_fast',
      ]);

      await wasmAdapter.setConfig({ ...baseCfg, toolId: 'accepted_cfg_a' });
      await expect(
        wasmAdapter.setConfig({ ...baseCfg, toolId: 'reject_second' })
      ).rejects.toThrow(/REJECTED_CFG/);
      await wasmAdapter.runCycle();
      expect(runConfigsSent).toEqual(['accepted_cfg_a']);

      expect(await wasmAdapter.destroy()).toBeUndefined();
    } finally {
      (globalThis as any).Worker = origWorker;
    }

    // 2. Python script export: template_pcb + default uses gripper without vacuum IO; custom suction emits vacuum IO
    const pcbTpl = getTemplate('template_pcb')!;
    const pyGrip = generateSandboxPythonScript('template_pcb', {
      ...pcbTpl.initialConfig,
      toolId: 'default',
    });
    expect(pyGrip).toContain('REQUIRED_HARDWARE_IO = []');
    expect(pyGrip).toContain('arm.gripper_open');
    expect(pyGrip).not.toContain('set_tool_io("vacuum"');

    const pyVac = generateSandboxPythonScript('template_pcb', {
      ...pcbTpl.initialConfig,
      toolId: 'custom_vac_head',
      requiredHardwareIo: ['vacuum_valve'],
    });
    expect(pyVac).toContain('REQUIRED_HARDWARE_IO = ["vacuum_valve"]');
    expect(pyVac).toContain('set_tool_io("vacuum", True)');

    const pySuction = generateSandboxPythonScript('template_pcb', {
      ...pcbTpl.initialConfig,
      toolId: 'suction',
    });
    expect(pySuction).toContain('REQUIRED_HARDWARE_IO = ["vacuum"]');
  });
});

describe('Contract C: WASM video_embedding Policy Pipeline & Exporter Parity', () => {
  const ENCODER_SHA = 'a'.repeat(64);
  const PREPROCESS_SHA = 'b'.repeat(64);

  function makeVideoEmbeddingManifest(overrides: Record<string, any> = {}) {
    const base = {
      format: 'rebot-onnx-policy/v1',
      name: 'pcb_video_emb_policy',
      robot: 'b601dm',
      action_space: 'joint_positions',
      action_dim: 7,
      state_dim: 7,
      model_file: 'policy.onnx',
      inputs: {
        state: { name: 'observation.state', shape: [1, 7], dtype: 'float32' },
        observation: { name: 'observation', shape: [1, 7 + 4 * 4], dtype: 'float32' },
      },
      outputs: {
        joint_positions: { name: 'joint_positions', shape: [1, 7], dtype: 'float32' },
      },
      vision: {
        source: 'video_embedding',
        layout: 'embedding_v1',
        embedding_dim: 4,
        history_len: 4,
        max_staleness_ms: 300,
        max_window_span_ms: 700,
        encoder_artifact_sha256: ENCODER_SHA,
        preprocess_config_sha256: PREPROCESS_SHA,
      },
    };
    const mergedVision = { ...base.vision, ...(overrides.vision || {}) };
    const merged: Record<string, any> = {
      ...base,
      ...overrides,
      vision: mergedVision,
    };
    if (!overrides.inputs) {
      merged.inputs = {
        state: { name: 'observation.state', shape: [1, merged.state_dim], dtype: 'float32' },
        observation: {
          name: 'observation',
          shape: [1, merged.state_dim + mergedVision.embedding_dim * mergedVision.history_len],
          dtype: 'float32',
        },
      };
    }
    return merged;
  }

  it('T=4 (10 Hz, max_staleness_ms=300, max_window_span_ms=700): concatenates [state_norm, emb_0..emb_3] and applies optional normalization', () => {
    const manifest = validateVideoEmbeddingManifest(
      makeVideoEmbeddingManifest({
        normalization: {
          state: {
            mean: [1, 2, 3, 4, 5, 6, 7],
            std: [2, 2, 2, 2, 2, 2, 2],
          },
        },
        vision: {
          embedding_dim: 3,
          history_len: 4,
          max_staleness_ms: 300,
          max_window_span_ms: 700,
          embedding_norm: {
            mean: [10, 20, 30],
            std: [2, 4, 5],
          },
        },
      })
    );

    const buffer = new EmbeddingWindowBuffer(manifest);
    buffer.push({ frameId: 1, capturedAtMs: 1000, embedding: [12, 24, 35] }, 1050);
    buffer.push({ frameId: 2, capturedAtMs: 1100, embedding: [14, 28, 40] }, 1150);
    buffer.push({ frameId: 3, capturedAtMs: 1200, embedding: [16, 32, 45] }, 1250);
    buffer.push({ frameId: 4, capturedAtMs: 1300, embedding: [18, 36, 50] }, 1400);

    const state = [3, 4, 5, 6, 7, 8, 9];
    const assembled = assemblePolicyInputWithEmbedding({
      state,
      window: buffer,
      manifest,
      nowMs: 1500, // 1500 - 1300 = 200 <= 300ms
    });

    expect(assembled).toBeInstanceOf(Float32Array);
    expect(assembled).toHaveLength(7 + 3 * 4);
    expect(Array.from(assembled)).toEqual([
      // state_norm = (state - [1..7]) / 2 = [1, 1, 1, 1, 1, 1, 1]
      1, 1, 1, 1, 1, 1, 1,
      // emb_0 norm = ([12,24,35] - [10,20,30]) / [2,4,5] = [1, 1, 1]
      1, 1, 1,
      // emb_1 norm = [2, 2, 2]
      2, 2, 2,
      // emb_2 norm = [3, 3, 3]
      3, 3, 3,
      // emb_3 norm = [4, 4, 4]
      4, 4, 4,
    ]);

    // Ring buffer eviction on 5th frame shifts window to frames 2..5
    buffer.push({ frameId: 5, capturedAtMs: 1400, embedding: [20, 40, 55] }, 1450);
    const shifted = assemblePolicyInputWithEmbedding({
      state: [1, 2, 3, 4, 5, 6, 7],
      window: buffer,
      manifest,
      nowMs: 1500,
    });
    expect(Array.from(shifted)).toEqual([
      0, 0, 0, 0, 0, 0, 0,
      2, 2, 2,
      3, 3, 3,
      4, 4, 4,
      5, 5, 5,
    ]);
  });

  it('T=1 video-model self-aggregated single vector mode produces [state_norm, emb_0]', () => {
    const manifest = validateVideoEmbeddingManifest(
      makeVideoEmbeddingManifest({
        state_dim: 6,
        vision: {
          embedding_dim: 4,
          history_len: 1,
          max_staleness_ms: 250,
          max_window_span_ms: 500,
        },
      })
    );

    const buffer = new EmbeddingWindowBuffer(manifest);
    buffer.push({ frameId: 10, capturedAtMs: 2000, embedding: [0.25, -0.5, 1.5, 2.0] }, 2050);

    const assembled = assemblePolicyInputWithEmbedding({
      state: [0.1, 0.2, 0.3, 0.4, 0.5, 0.6],
      window: buffer,
      manifest,
      nowMs: 2150,
    });

    expect(assembled).toBeInstanceOf(Float32Array);
    expect(assembled).toHaveLength(10);
    expect(assembled[0]).toBeCloseTo(0.1, 5);
    expect(assembled[5]).toBeCloseTo(0.6, 5);
    expect(assembled[6]).toBeCloseTo(0.25, 5);
    expect(assembled[7]).toBeCloseTo(-0.5, 5);
    expect(assembled[8]).toBeCloseTo(1.5, 5);
    expect(assembled[9]).toBeCloseTo(2.0, 5);
  });

  it('rejects width budget state_dim + D * T > 1024 and accepts exact 1024 boundary', () => {
    // Boundary accepted: 4 + 255 * 4 = 1024
    const exactOk = validateVideoEmbeddingManifest(
      makeVideoEmbeddingManifest({
        state_dim: 4,
        vision: {
          embedding_dim: 255,
          history_len: 4,
        },
      })
    );
    expect(exactOk.totalInputWidth).toBe(1024);

    // Exceeds budget: 7 + 256 * 4 = 1031 > 1024
    expect(() =>
      validateVideoEmbeddingManifest(
        makeVideoEmbeddingManifest({
          state_dim: 7,
          vision: {
            embedding_dim: 256,
            history_len: 4,
          },
        })
      )
    ).toThrow(/WIDTH_BUDGET_EXCEEDED/);

    // Also validates bounds on staleness, window span, SHA-256, and embedding_norm
    expect(() =>
      validateVideoEmbeddingManifest(
        makeVideoEmbeddingManifest({ vision: { max_staleness_ms: 501 } })
      )
    ).toThrow(/max_staleness_ms/);
    expect(() =>
      validateVideoEmbeddingManifest(
        makeVideoEmbeddingManifest({ vision: { max_window_span_ms: 2001 } })
      )
    ).toThrow(/max_window_span_ms/);
    expect(() =>
      validateVideoEmbeddingManifest(
        makeVideoEmbeddingManifest({ vision: { encoder_artifact_sha256: 'deadbeef' } })
      )
    ).toThrow(/encoder_artifact_sha256/);
    expect(() =>
      validateVideoEmbeddingManifest(
        makeVideoEmbeddingManifest({ vision: { preprocess_config_sha256: 'z'.repeat(64) } })
      )
    ).toThrow(/preprocess_config_sha256/);
  });

  it('explicitly rejects .rmlp policies in WASM with WASM_RMLP_UNSUPPORTED', async () => {
    expect(() => assertWasmOnnxPolicySupported('policies/arm_policy.rmlp')).toThrow(
      /WASM_RMLP_UNSUPPORTED/
    );
    expect(() =>
      validateVideoEmbeddingManifest(
        makeVideoEmbeddingManifest({ model_file: 'policies/arm_policy.rmlp' })
      )
    ).toThrow(/WASM_RMLP_UNSUPPORTED/);
    expect(() =>
      validateVideoEmbeddingManifest(
        makeVideoEmbeddingManifest({ format: 'rebot-rmlp/v1' })
      )
    ).toThrow(/WASM_RMLP_UNSUPPORTED/);

    const worker = new PhysicsEngineWorker();
    expect(() =>
      worker.configureVideoEmbeddingPolicy(
        makeVideoEmbeddingManifest({ model_onnx_rel: './arm_policy.rmlp' })
      )
    ).toThrow(/WASM_RMLP_UNSUPPORTED/);

    await expect(
      worker.loadBundle({
        format: 'rebot-playground-bundle/v1',
        bundle_id: 'rmlp_rejected',
        robot: 'b601dm',
        scene_id: 'level5_policy',
        tool_id: 'suction',
        mjcf_xml: '<mujoco/>',
        scene_manifest: {},
        tool_manifest: {},
        model_onnx_rel: './live_only.rmlp',
      })
    ).rejects.toThrow(/WASM_RMLP_UNSUPPORTED/);
  });

  it('rejects future-ahead (> now + 25ms), stale, expired window span, non-monotonic frameId, and NaN/Inf embeddings without mutating ring buffer', () => {
    const manifest = validateVideoEmbeddingManifest(
      makeVideoEmbeddingManifest({
        vision: {
          embedding_dim: 2,
          history_len: 4,
          max_staleness_ms: 300,
          max_window_span_ms: 700,
        },
      })
    );
    const buffer = new EmbeddingWindowBuffer(manifest);
    buffer.push({ frameId: 10, capturedAtMs: 1000, embedding: [1, 2] }, 1020);
    buffer.push({ frameId: 11, capturedAtMs: 1100, embedding: [3, 4] }, 1120);
    buffer.push({ frameId: 12, capturedAtMs: 1200, embedding: [5, 6] }, 1220);

    const beforeSnap = buffer.snapshot();

    // 1. Future-ahead frame (> now + 25ms)
    expect(() =>
      buffer.push({ frameId: 13, capturedAtMs: 1326, embedding: [7, 8] }, 1300)
    ).toThrow(/FUTURE_FRAME_REJECTED/);
    expect(buffer.snapshot()).toEqual(beforeSnap);

    // 2. Stale frame (> max_staleness_ms = 300)
    expect(() =>
      buffer.push({ frameId: 13, capturedAtMs: 1250, embedding: [7, 8] }, 1551)
    ).toThrow(/STALE_EMBEDDING/);
    expect(buffer.snapshot()).toEqual(beforeSnap);

    // 3. Expired window span (> max_window_span_ms = 700; nowMs=1700 retains 1000, capturedAtMs=1710 -> span 710 > 700)
    expect(() =>
      buffer.push({ frameId: 13, capturedAtMs: 1710, embedding: [7, 8] }, 1700)
    ).toThrow(/WINDOW_SPAN_EXCEEDED/);
    expect(buffer.snapshot()).toEqual(beforeSnap);

    // 4. Non-monotonic frameId (<= 12)
    expect(() =>
      buffer.push({ frameId: 12, capturedAtMs: 1300, embedding: [7, 8] }, 1310)
    ).toThrow(/NON_MONOTONIC_FRAME_ID/);
    expect(() =>
      buffer.push({ frameId: 9, capturedAtMs: 1300, embedding: [7, 8] }, 1310)
    ).toThrow(/NON_MONOTONIC_FRAME_ID/);
    expect(buffer.snapshot()).toEqual(beforeSnap);

    // 5. NaN / Inf / -Inf / wrong-length embeddings
    expect(() =>
      buffer.push({ frameId: 13, capturedAtMs: 1300, embedding: [Number.NaN, 8] }, 1310)
    ).toThrow(/NON_FINITE_EMBEDDING/);
    expect(() =>
      buffer.push({ frameId: 13, capturedAtMs: 1300, embedding: [7, Number.POSITIVE_INFINITY] }, 1310)
    ).toThrow(/NON_FINITE_EMBEDDING/);
    expect(() =>
      buffer.push({ frameId: 13, capturedAtMs: 1300, embedding: [7, Number.NEGATIVE_INFINITY] }, 1310)
    ).toThrow(/NON_FINITE_EMBEDDING/);
    expect(() =>
      buffer.push({ frameId: 13, capturedAtMs: 1300, embedding: [7] }, 1310)
    ).toThrow(/INVALID_EMBEDDING_DIM/);
    expect(buffer.snapshot()).toEqual(beforeSnap);

    // Valid 4th frame at 1300ms succeeds after all rejections
    buffer.push({ frameId: 13, capturedAtMs: 1300, embedding: [7, 8] }, 1310);
    expect(buffer.isReady()).toBe(true);
    expect(buffer.getWindow(1400).map((e) => e.frameId)).toEqual([10, 11, 12, 13]);
  });

  it('handles worker inject_embedding messages and chained encoder.onnx -> ring buffer -> policy.onnx execution', async () => {
    const worker = new PhysicsEngineWorker();
    const preprocessJson = JSON.stringify({
      width: 2,
      height: 2,
      mean: [0, 0, 0],
      std: [1, 1, 1],
      scale: 1 / 255,
      layout: 'NCHW',
      color_order: 'RGB',
    });
    const preprocessSha = crypto.createHash('sha256').update(preprocessJson).digest('hex');
    const preprocess = parsePreprocessConfig(JSON.parse(preprocessJson));
    const manifest = makeVideoEmbeddingManifest({
      state_dim: 3,
      action_dim: 3,
      inputs: {
        state: { name: 'observation.state', shape: [1, 3], dtype: 'float32' },
        observation: { name: 'observation', shape: [1, 3 + 2 * 2], dtype: 'float32' },
      },
      outputs: {
        joint_positions: { name: 'joint_positions', shape: [1, 3], dtype: 'float32' },
      },
      vision: {
        source: 'video_embedding',
        layout: 'embedding_v1',
        embedding_dim: 2,
        history_len: 2,
        max_staleness_ms: 300,
        max_window_span_ms: 700,
        encoder_artifact_sha256: ENCODER_SHA,
        preprocess_config_sha256: preprocessSha,
      },
    });
    worker.configureVideoEmbeddingPolicy(manifest, preprocessJson);

    // 1. Worker inject_embedding message dispatcher
    const replies: any[] = [];
    const handler = createWorkerMessageHandler(worker, (msg) => replies.push(msg));
    await handler({
      data: {
        id: 1,
        type: 'inject_embedding',
        frameId: 1,
        capturedAtMs: 5000,
        nowMs: 5020,
        embedding: [0.2, 0.4],
      },
    });
    await handler({
      data: {
        id: 2,
        type: 'inject_embedding',
        frameId: 1, // non-monotonic -> rejected without mutating
        capturedAtMs: 5100,
        nowMs: 5120,
        embedding: [9.9, 9.9],
      },
    });
    expect(replies[0].ok).toBe(true);
    expect(replies[0].data.size).toBe(1);
    expect(replies[1].ok).toBe(false);
    expect(replies[1].code).toBe('NON_MONOTONIC_FRAME_ID');
    expect(worker.getEmbeddingBuffer()!.snapshot().entries.map((e) => e.frameId)).toEqual([1]);

    // 2. Chained encoder.onnx -> ring buffer -> policy.onnx via mocked ort sessions
    class MockTensor {
      constructor(public type: string, public data: Float32Array, public dims: number[]) {}
    }
    (worker as any).ortPromise = Promise.resolve({ Tensor: MockTensor });

    const seenEncoderInputs: number[][] = [];
    (worker as any).encoderSession = {
      inputNames: ['image'],
      outputNames: ['embedding'],
      run: async (feeds: Record<string, any>) => {
        seenEncoderInputs.push(Array.from(feeds.image.data));
        return { embedding: { data: new Float32Array([0.6, 0.8]) } };
      },
    };

    const seenPolicyInputs: number[][] = [];
    (worker as any).policySession = {
      inputNames: ['observation'],
      outputNames: ['joint_positions'],
      run: async (feeds: Record<string, any>) => {
        seenPolicyInputs.push(Array.from(feeds.observation.data));
        return { joint_positions: { data: new Float32Array([0.11, -0.22, 0.33]) } };
      },
    };

    // 2x2 RGBA frame (all [255, 0, 127.5->128, 255])
    const rgbaFrame = new Uint8Array([
      255, 0, 0, 255,
      255, 0, 0, 255,
      255, 0, 0, 255,
      255, 0, 0, 255,
    ]);
    const ppOut = preprocessFrameForEncoder(rgbaFrame, 2, 2, preprocess);
    expect(ppOut).toHaveLength(12);
    expect(ppOut[0]).toBeCloseTo(1.0, 5);
    expect(ppOut[4]).toBeCloseTo(0.0, 5);

    const stepOut = await worker.runVideoEmbeddingPolicyStep({
      frame: rgbaFrame,
      width: 2,
      height: 2,
      frameId: 2,
      capturedAtMs: 5100,
      nowMs: 5120,
      state: [0.5, -0.5, 0.25],
    });

    expect(stepOut.status).toBe('ok');
    expect(seenEncoderInputs).toHaveLength(1);
    expect(seenPolicyInputs).toHaveLength(1);
    expect(seenPolicyInputs[0]).toHaveLength(7);
    expect(seenPolicyInputs[0][0]).toBeCloseTo(0.5, 5);
    expect(seenPolicyInputs[0][1]).toBeCloseTo(-0.5, 5);
    expect(seenPolicyInputs[0][2]).toBeCloseTo(0.25, 5);
    expect(seenPolicyInputs[0][3]).toBeCloseTo(0.2, 5);
    expect(seenPolicyInputs[0][4]).toBeCloseTo(0.4, 5);
    expect(seenPolicyInputs[0][5]).toBeCloseTo(0.6, 5);
    expect(seenPolicyInputs[0][6]).toBeCloseTo(0.8, 5);
    expect(Array.from(stepOut.jointPositions!).map((v) => Number(v.toFixed(2)))).toEqual([
      0.11, -0.22, 0.33,
    ]);
  });

  it('preserves video_embedding metadata and live_gated boundary in exported deploy_profile.json, main.py, and docs', () => {
    const lvl5 = getLevel(5)!;
    const cfg5: JobRunConfig = {
      toolId: 'suction',
      speedScale: 0.3,
      linearSpeedMps: 0.04,
      keepoutActive: true,
      policyEnabled: true,
    };
    const veManifest = makeVideoEmbeddingManifest({
      vision: {
        source: 'video_embedding',
        layout: 'embedding_v1',
        embedding_dim: 64,
        history_len: 4,
        max_staleness_ms: 300,
        max_window_span_ms: 700,
        encoder_artifact_sha256: ENCODER_SHA,
        preprocess_config_sha256: PREPROCESS_SHA,
      },
    });
    const fakeBundle: any = {
      format: 'rebot-playground-bundle/v1',
      bundle_id: 'level5_video_emb',
      robot: 'b601dm',
      scene_id: 'level5_policy',
      tool_id: 'suction',
      mjcf_xml: '<mujoco/>',
      scene_manifest: { keepout_boxes: [] },
      tool_manifest: {},
      model_onnx_rel: './policy.onnx',
      policy_manifest: veManifest,
    };

    const profile = buildDeployProfileJson(cfg5, lvl5, undefined, fakeBundle);
    expect(profile.vision.source).toBe('video_embedding');
    expect(profile.vision.layout).toBe('embedding_v1');
    expect(profile.vision.action_space).toBe('joint_positions');
    expect(profile.vision.embedding_dim).toBe(64);
    expect(profile.vision.history_len).toBe(4);
    expect(profile.vision.encoder_artifact_sha256).toBe(ENCODER_SHA);
    expect(profile.vision.preprocess_config_sha256).toBe(PREPROCESS_SHA);
    expect(profile.vision.live_execution_mode).toBe('live_gated');
    expect(profile.vision.wasm_note).toContain('live_gated');

    const py = buildPython38MainPy(profile);
    expect(py).toContain('"source": "video_embedding"');
    expect(py).toContain('"layout": "embedding_v1"');
    expect(py).toContain('"embedding_dim": 64');
    expect(py).toContain('"history_len": 4');
    expect(py).toContain(ENCODER_SHA);
    expect(py).toContain(PREPROCESS_SHA);
    expect(py).toContain('live_gated');
    expect(py).toContain('never from browser WASM');
    // P12 & P-R2-1: must NOT emit scripted scan/pick fallback moves, PC rebot-policy, or arm.enable()/home()/park()
    expect(py).not.toContain('rebot-policy --policy');
    expect(py).not.toContain('arm.move_to((0.23, -0.14');
    expect(py).not.toContain('arm.detect(');
    expect(py).not.toContain('arm.enable(');
    expect(py).not.toContain('arm.home(');
    expect(py).not.toContain('arm.park(');

    // Sandbox template path also omits arm.enable()/arm.home()/arm.park()
    const pcbTpl = getTemplate('template_pcb')!;
    const sandboxVeProfile = buildDeployProfileJson(
      { ...pcbTpl.initialConfig, sandboxBlocks: defaultBlocksForTemplate('template_pcb') },
      pcbTpl,
      undefined,
      { ...fakeBundle, scene_id: 'template_pcb' }
    );
    const sandboxPy = buildPython38MainPy(sandboxVeProfile);
    expect(sandboxPy).toContain('"source": "video_embedding"');
    expect(sandboxPy).not.toContain('arm.enable(');
    expect(sandboxPy).not.toContain('arm.home(');
    expect(sandboxPy).not.toContain('arm.park(');
    execFileSync('python3', ['-c', 'import ast, sys; ast.parse(sys.stdin.read())'], {
      input: sandboxPy,
      encoding: 'utf8',
    });

    // Verify generated main.py passes Python 3.8 AST syntax validation
    execFileSync('python3', ['-c', 'import ast, sys; ast.parse(sys.stdin.read())'], {
      input: py,
      encoding: 'utf8',
    });

    const summary = computeFeasibilityAndBom(
      cfg5,
      {
        success: true,
        code: null,
        cycleTimeS: 10.0,
        simTimeS: 10.0,
        stagesCompleted: { task_completed: true },
        collisionOccurred: false,
        torqueHoldOccurred: false,
        finalIo: {},
      },
      lvl5
    );
    const zipped = unzipSync(createJobBundleZip(profile, summary));
    const reportMd = strFromU8(zipped['feasibility_report.md']);
    const readmeMd = strFromU8(zipped['README_DEPLOY.md']);
    const parsedProfile = JSON.parse(strFromU8(zipped['deploy_profile.json']));

    expect(parsedProfile.vision.source).toBe('video_embedding');
    expect(parsedProfile.vision.layout).toBe('embedding_v1');
    expect(parsedProfile.vision.embedding_dim).toBe(64);
    expect(parsedProfile.vision.history_len).toBe(4);
    expect(parsedProfile.vision.encoder_artifact_sha256).toBe(ENCODER_SHA);
    expect(parsedProfile.vision.preprocess_config_sha256).toBe(PREPROCESS_SHA);
    expect(reportMd).toContain('video_embedding');
    expect(reportMd).toContain('live_gated');
    expect(readmeMd).toContain('embedding_v1');
    expect(readmeMd).toContain('live_gated');
    expect(readmeMd).toContain('never from browser WASM');
    expect(readmeMd).toContain('mock');
  });

  it('P1 & P4: rejects unsupported action_space, validates actionDim output length, and applies joint-space actuation without Cartesian XY slicing', async () => {
    expect(() =>
      validateVideoEmbeddingManifest(
        makeVideoEmbeddingManifest({ action_space: 'cartesian_xy_target' })
      )
    ).toThrow(/UNSUPPORTED_ACTION_SPACE/);
    expect(() =>
      validateVideoEmbeddingManifest(
        makeVideoEmbeddingManifest({ action_space: undefined })
      )
    ).toThrow(/UNSUPPORTED_ACTION_SPACE/);

    const worker = new PhysicsEngineWorker();
    const manifest = makeVideoEmbeddingManifest({
      state_dim: 7,
      action_dim: 7,
      vision: {
        embedding_dim: 2,
        history_len: 1,
        max_staleness_ms: 300,
        max_window_span_ms: 700,
      },
    });
    worker.configureVideoEmbeddingPolicy(manifest);
    worker.injectEmbedding({ frameId: 1, capturedAtMs: 1000, nowMs: 1010, embedding: [0.1, 0.2] });

    class MockTensor {
      constructor(public type: string, public data: Float32Array, public dims: number[]) {}
    }
    (worker as any).ortPromise = Promise.resolve({ Tensor: MockTensor });

    // Mismatched output length (2 instead of 7) rejected
    (worker as any).policySession = {
      inputNames: ['observation'],
      outputNames: ['joint_positions'],
      run: async () => ({ joint_positions: { data: new Float32Array([0.1, 0.2]) } }),
    };
    await expect(
      worker.runVideoEmbeddingPolicyStep({ nowMs: 1020, state: [0, 0, 0, 0, 0, 0, 0] })
    ).rejects.toThrow(/INVALID_ACTION_DIM/);

    // Valid 7-DOF output applied directly via stepSimulation in joint space (no Cartesian slicing)
    const targetJoints = [0.1, -0.2, 0.3, -0.4, 0.5, 1.2, -0.3];
    (worker as any).policySession = {
      inputNames: ['observation'],
      outputNames: ['joint_positions'],
      run: async () => ({ joint_positions: { data: new Float32Array(targetJoints) } }),
    };
    const steppedTargets: number[][] = [];
    (worker as any).model = {};
    (worker as any).data = {};
    (worker as any).idx = { dof: 7 };
    (worker as any).stepSimulation = (q: number[]) => {
      steppedTargets.push(q);
    };

    const res = await worker.runVideoEmbeddingPolicyStep({
      nowMs: 1020,
      state: [0, 0, 0, 0, 0, 0, 0],
      applyJointAction: true,
    });
    expect(res.status).toBe('ok');
    expect(steppedTargets).toHaveLength(1);
    expect(steppedTargets[0].map((v) => Number(v.toFixed(2)))).toEqual(targetJoints);
  });

  it('P2 & P13: returns warming_up during T>1 startup and recovers after long capture gaps by evicting expired frames', async () => {
    const worker = new PhysicsEngineWorker();
    const manifest = makeVideoEmbeddingManifest({
      state_dim: 2,
      action_dim: 2,
      inputs: {
        state: { name: 'observation.state', shape: [1, 2], dtype: 'float32' },
        observation: { name: 'observation', shape: [1, 2 + 2 * 4], dtype: 'float32' },
      },
      outputs: {
        joint_positions: { name: 'joint_positions', shape: [1, 2], dtype: 'float32' },
      },
      vision: {
        embedding_dim: 2,
        history_len: 4,
        max_staleness_ms: 300,
        max_window_span_ms: 700,
      },
    });
    worker.configureVideoEmbeddingPolicy(manifest);
    class MockTensor {
      constructor(public type: string, public data: Float32Array, public dims: number[]) {}
    }
    (worker as any).ortPromise = Promise.resolve({ Tensor: MockTensor });
    (worker as any).policySession = {
      inputNames: ['observation'],
      outputNames: ['joint_positions'],
      run: async () => ({ joint_positions: { data: new Float32Array([0.4, -0.4]) } }),
    };

    // P2: 2 of 4 frames -> warming_up without throwing INCOMPLETE_WINDOW
    worker.injectEmbedding({ frameId: 1, capturedAtMs: 1000, nowMs: 1010, embedding: [1, 1] });
    worker.injectEmbedding({ frameId: 2, capturedAtMs: 1100, nowMs: 1110, embedding: [2, 2] });
    const warm1 = await worker.runVideoEmbeddingPolicyStep({ nowMs: 1120, state: [0, 0] });
    expect(warm1.status).toBe('warming_up');
    expect(warm1.frames).toBe(2);
    expect(warm1.required).toBe(4);
    expect(warm1.jointPositions).toBeNull();

    // Finish initial warm-up
    worker.injectEmbedding({ frameId: 3, capturedAtMs: 1200, nowMs: 1210, embedding: [3, 3] });
    worker.injectEmbedding({ frameId: 4, capturedAtMs: 1300, nowMs: 1310, embedding: [4, 4] });
    const ok1 = await worker.runVideoEmbeddingPolicyStep({ nowMs: 1320, state: [0, 0] });
    expect(ok1.status).toBe('ok');

    // P13: Long 3-second capture outage -> fresh frame arrives at 4300ms (evicts stale 1000..1300)
    worker.injectEmbedding({ frameId: 5, capturedAtMs: 4300, nowMs: 4310, embedding: [5, 5] });
    expect(worker.getEmbeddingBuffer()!.size()).toBe(1);
    const rewarm = await worker.runVideoEmbeddingPolicyStep({ nowMs: 4320, state: [0, 0] });
    expect(rewarm.status).toBe('warming_up');
    expect(rewarm.frames).toBe(1);

    worker.injectEmbedding({ frameId: 6, capturedAtMs: 4400, nowMs: 4410, embedding: [6, 6] });
    worker.injectEmbedding({ frameId: 7, capturedAtMs: 4500, nowMs: 4510, embedding: [7, 7] });
    worker.injectEmbedding({ frameId: 8, capturedAtMs: 4600, nowMs: 4610, embedding: [8, 8] });
    const recovered = await worker.runVideoEmbeddingPolicyStep({ nowMs: 4620, state: [0, 0] });
    expect(recovered.status).toBe('ok');
    expect(Array.from(recovered.assembledInput!).slice(2)).toEqual([5, 5, 6, 6, 7, 7, 8, 8]);
  });

  it('P3: honors canonical normalization.state_mean/state_std and action_mean/action_std', async () => {
    const manifest = validateVideoEmbeddingManifest(
      makeVideoEmbeddingManifest({
        state_dim: 2,
        action_dim: 2,
        inputs: {
          state: { name: 'observation.state', shape: [1, 2], dtype: 'float32' },
          observation: { name: 'observation', shape: [1, 4], dtype: 'float32' },
        },
        outputs: {
          joint_positions: { name: 'joint_positions', shape: [1, 2], dtype: 'float32' },
        },
        normalization: {
          state_mean: [1.0, -2.0],
          state_std: [0.5, 4.0],
          action_mean: [0.5, -1.0],
          action_std: [2.0, 0.25],
        },
        vision: {
          embedding_dim: 2,
          history_len: 1,
          max_staleness_ms: 300,
          max_window_span_ms: 700,
        },
      })
    );

    const assembled = assemblePolicyInputWithEmbedding({
      state: [2.0, 2.0], // [(2-1)/0.5, (2-(-2))/4] = [2.0, 1.0]
      window: [[0.3, 0.4]],
      manifest,
    });
    expect(Array.from(assembled).map((v) => Number(v.toFixed(4)))).toEqual([2.0, 1.0, 0.3, 0.4]);

    const denorm = denormalizePolicyAction([1.5, -4.0], manifest);
    // [1.5*2.0 + 0.5, -4.0*0.25 + (-1.0)] = [3.5, -2.0]
    expect(Array.from(denorm).map((v) => Number(v.toFixed(4)))).toEqual([3.5, -2.0]);
  });

  it('P5, P6, P14, P15: enforces preprocess SHA-256, uses actual source dims, buffers 5D temporal clips, and supports nearest-neighbor resize', async () => {
    // P5: unhashed inline preprocess_config rejected
    const worker = new PhysicsEngineWorker();
    expect(() =>
      worker.configureVideoEmbeddingPolicy(
        makeVideoEmbeddingManifest({
          vision: {
            preprocess_config: { width: 4, height: 4 },
          },
        })
      )
    ).toThrow(/PREPROCESS_CONFIG_UNVERIFIED/);
    expect(() =>
      worker.configureVideoEmbeddingPolicy(makeVideoEmbeddingManifest(), { width: 4, height: 4 })
    ).toThrow(/PREPROCESS_CONFIG_UNVERIFIED/);

    // P5: mismatched SHA-256 rejected during encoder verification
    const badJson = JSON.stringify({ width: 4, height: 4 });
    worker.configureVideoEmbeddingPolicy(
      makeVideoEmbeddingManifest({
        state_dim: 2,
        action_dim: 2,
        inputs: {
          state: { name: 'observation.state', shape: [1, 2], dtype: 'float32' },
          observation: { name: 'observation', shape: [1, 4], dtype: 'float32' },
        },
        outputs: { joint_positions: { name: 'joint_positions', shape: [1, 2], dtype: 'float32' } },
        vision: { embedding_dim: 2, history_len: 1, preprocess_config_sha256: 'c'.repeat(64) },
      }),
      badJson
    );
    class MockTensor {
      constructor(public type: string, public data: Float32Array, public dims: number[]) {}
    }
    (worker as any).ortPromise = Promise.resolve({ Tensor: MockTensor });
    (worker as any).encoderSession = {
      inputNames: ['image'],
      outputNames: ['embedding'],
      run: async () => ({ embedding: { data: new Float32Array([1, 2]) } }),
    };
    (worker as any).policySession = {
      inputNames: ['observation'],
      outputNames: ['joint_positions'],
      run: async () => ({ joint_positions: { data: new Float32Array([0, 0]) } }),
    };
    await expect(
      worker.runVideoEmbeddingPolicyStep({
        frame: new Uint8Array(64 * 64 * 4),
        width: 64,
        height: 64,
        nowMs: 1000,
        capturedAtMs: 990,
      })
    ).rejects.toThrow(/ARTIFACT_SHA256_MISMATCH/);

    // P15: nearest vs bilinear resize produces exact nearest-neighbor pixels
    const src2x2 = new Uint8Array([
      0, 0, 0, 255,   255, 0, 0, 255,
      0, 255, 0, 255, 0, 0, 255, 255,
    ]);
    const nearestCfg = parsePreprocessConfig({
      width: 4,
      height: 4,
      mean: [0, 0, 0],
      std: [1, 1, 1],
      scale: 1 / 255,
      layout: 'NCHW',
      resize_mode: 'nearest',
    });
    const bilinearCfg = parsePreprocessConfig({
      width: 4,
      height: 4,
      mean: [0, 0, 0],
      std: [1, 1, 1],
      scale: 1 / 255,
      layout: 'NCHW',
      resize_mode: 'bilinear',
    });
    const nearestOut = preprocessFrameForEncoder(src2x2, 2, 2, nearestCfg);
    const bilinearOut = preprocessFrameForEncoder(src2x2, 2, 2, bilinearCfg);
    // Nearest pixel (0, 1) snaps sharply to 0.0 (col 0) whereas bilinear blends 0.25
    expect(nearestOut[1]).toBe(0);
    expect(bilinearOut[1]).toBeCloseTo(0.25, 5);

    // P6 + P14: 64x64 RGBA source frame resized to 224x224 with temporal_frames=3 -> 5D [1, 3, 3, 224, 224]
    const clipPpJson = JSON.stringify({
      width: 224,
      height: 224,
      mean: [0, 0, 0],
      std: [1, 1, 1],
      scale: 1 / 255,
      layout: 'NTCHW',
      temporal_frames: 3,
      resize_mode: 'nearest',
    });
    const clipPpSha = crypto.createHash('sha256').update(clipPpJson).digest('hex');
    const clipWorker = new PhysicsEngineWorker();
    clipWorker.configureVideoEmbeddingPolicy(
      makeVideoEmbeddingManifest({
        state_dim: 2,
        action_dim: 2,
        inputs: {
          state: { name: 'observation.state', shape: [1, 2], dtype: 'float32' },
          observation: { name: 'observation', shape: [1, 4], dtype: 'float32' },
        },
        outputs: { joint_positions: { name: 'joint_positions', shape: [1, 2], dtype: 'float32' } },
        vision: {
          embedding_dim: 2,
          history_len: 1,
          preprocess_config_sha256: clipPpSha,
        },
      }),
      clipPpJson
    );
    (clipWorker as any).ortPromise = Promise.resolve({ Tensor: MockTensor });
    const seenClipDims: number[][] = [];
    (clipWorker as any).encoderSession = {
      inputNames: ['clip'],
      outputNames: ['embedding'],
      run: async (feeds: Record<string, any>) => {
        seenClipDims.push(feeds.clip.dims);
        return { embedding: { data: new Float32Array([0.9, 0.1]) } };
      },
    };
    (clipWorker as any).policySession = {
      inputNames: ['observation'],
      outputNames: ['joint_positions'],
      run: async () => ({ joint_positions: { data: new Float32Array([0.5, -0.5]) } }),
    };

    // Pass 64x64 RGBA buffer without explicit width/height (like Viewport3D) -> infers 64x64, NOT 224x224!
    const rgba64 = new Uint8Array(64 * 64 * 4);
    const w1 = await clipWorker.runVideoEmbeddingPolicyStep({ frame: rgba64, capturedAtMs: 100, nowMs: 110, state: [0, 0] });
    const w2 = await clipWorker.runVideoEmbeddingPolicyStep({ frame: rgba64, capturedAtMs: 200, nowMs: 210, state: [0, 0] });
    expect(w1.status).toBe('warming_up');
    expect(w1.frames).toBe(1);
    expect(w2.status).toBe('warming_up');
    expect(w2.frames).toBe(2);
    expect(seenClipDims).toHaveLength(0);

    const w3 = await clipWorker.runVideoEmbeddingPolicyStep({ frame: rgba64, capturedAtMs: 300, nowMs: 310, state: [0, 0] });
    expect(w3.status).toBe('ok');
    expect(seenClipDims).toEqual([[1, 3, 3, 224, 224]]);

    // NCTHW layout produces [1, 3, T_clip, H, W]
    const ncthwCfg = parsePreprocessConfig({ width: 2, height: 2, layout: 'NCTHW', temporal_frames: 2 });
    const ncthwClip = assembleTemporalClipTensor(
      [new Float32Array(12).fill(1), new Float32Array(12).fill(2)],
      ncthwCfg
    );
    expect(ncthwClip.shape).toEqual([1, 3, 2, 2, 2]);
  });

  it('P7, P9, P10, P11: enforces oldest-frame age + fps_staleness_budget_ms, post-encoder clock sample, encoderless injected execution, and monotonic frameId advance', async () => {
    // P7: oldest-frame age & fps_staleness_budget_ms
    const p7Manifest = validateVideoEmbeddingManifest(
      makeVideoEmbeddingManifest({
        vision: {
          embedding_dim: 2,
          history_len: 2,
          max_staleness_ms: 300,
          fps_staleness_budget_ms: 150,
          max_window_span_ms: 700,
        },
      })
    );
    const p7Buf = new EmbeddingWindowBuffer(p7Manifest);
    p7Buf.push({ frameId: 1, capturedAtMs: 1000, embedding: [1, 1] }, 1050);
    p7Buf.push({ frameId: 2, capturedAtMs: 1550, embedding: [2, 2] }, 1600);
    // At nowMs=1680: newest age = 130 <= 150, BUT oldest age = 680 <= 700 (ok)
    expect(p7Buf.getWindow(1680)).toHaveLength(2);
    // At nowMs=1701: newest age = 151 > fps_staleness_budget_ms (150) -> STALE_EMBEDDING
    expect(() => p7Buf.getWindow(1701)).toThrow(/STALE_EMBEDDING/);

    // Oldest frame age > max_window_span_ms even when newest is within fps_staleness_budget_ms:
    const p7BufSpan = new EmbeddingWindowBuffer(
      validateVideoEmbeddingManifest(
        makeVideoEmbeddingManifest({
          vision: {
            embedding_dim: 2,
            history_len: 2,
            max_staleness_ms: 300,
            fps_staleness_budget_ms: 250,
            max_window_span_ms: 700,
          },
        })
      )
    );
    p7BufSpan.push({ frameId: 1, capturedAtMs: 1000, embedding: [1, 1] }, 1050);
    p7BufSpan.push({ frameId: 2, capturedAtMs: 1600, embedding: [2, 2] }, 1650);
    // At nowMs=1750: newest age = 150 <= 250, span(1600-1000)=600 <= 700, BUT nowMs - oldest = 750 > 700!
    expect(() => p7BufSpan.getWindow(1750)).toThrow(/WINDOW_SPAN_EXCEEDED/);

    // P9: Post-encoder clock re-sample catches encoder latency exceeding staleness budget
    const ppJson = JSON.stringify({ width: 2, height: 2, layout: 'NCHW' });
    const ppSha = crypto.createHash('sha256').update(ppJson).digest('hex');
    const p9Worker = new PhysicsEngineWorker();
    p9Worker.configureVideoEmbeddingPolicy(
      makeVideoEmbeddingManifest({
        state_dim: 2,
        action_dim: 2,
        inputs: {
          state: { name: 'observation.state', shape: [1, 2], dtype: 'float32' },
          observation: { name: 'observation', shape: [1, 4], dtype: 'float32' },
        },
        outputs: { joint_positions: { name: 'joint_positions', shape: [1, 2], dtype: 'float32' } },
        vision: {
          embedding_dim: 2,
          history_len: 1,
          max_staleness_ms: 100,
          max_window_span_ms: 700,
          preprocess_config_sha256: ppSha,
        },
      }),
      ppJson
    );
    class MockTensor {
      constructor(public type: string, public data: Float32Array, public dims: number[]) {}
    }
    (p9Worker as any).ortPromise = Promise.resolve({ Tensor: MockTensor });
    let fakeClock = 2000;
    const perfSpy = vi.spyOn(performance, 'now').mockImplementation(() => fakeClock);
    try {
      (p9Worker as any).encoderSession = {
        inputNames: ['image'],
        outputNames: ['embedding'],
        run: async () => {
          fakeClock += 250; // encoder took 250ms > max_staleness_ms=100ms
          return { embedding: { data: new Float32Array([0.1, 0.2]) } };
        },
      };
      (p9Worker as any).policySession = {
        inputNames: ['observation'],
        outputNames: ['joint_positions'],
        run: async () => ({ joint_positions: { data: new Float32Array([0, 0]) } }),
      };
      await expect(
        p9Worker.runVideoEmbeddingPolicyStep({
          frame: new Uint8Array(2 * 2 * 4),
          width: 2,
          height: 2,
          state: [0, 0],
        })
      ).rejects.toThrow(/STALE_EMBEDDING/);
    } finally {
      perfSpy.mockRestore();
    }

    // P10 & P11: Encoderless injected-feature execution + monotonic frameId advance
    const p10Worker = new PhysicsEngineWorker();
    p10Worker.configureVideoEmbeddingPolicy(
      makeVideoEmbeddingManifest({
        state_dim: 2,
        action_dim: 2,
        inputs: {
          state: { name: 'observation.state', shape: [1, 2], dtype: 'float32' },
          observation: { name: 'observation', shape: [1, 4], dtype: 'float32' },
        },
        outputs: { joint_positions: { name: 'joint_positions', shape: [1, 2], dtype: 'float32' } },
        vision: {
          embedding_dim: 2,
          history_len: 1,
          max_staleness_ms: 300,
          max_window_span_ms: 700,
        },
      })
    );
    (p10Worker as any).ortPromise = Promise.resolve({ Tensor: MockTensor });
    (p10Worker as any).policySession = {
      inputNames: ['observation'],
      outputNames: ['joint_positions'],
      run: async () => ({ joint_positions: { data: new Float32Array([0.7, -0.7]) } }),
    };

    p10Worker.injectEmbedding({ frameId: 42, capturedAtMs: 3000, nowMs: 3010, embedding: [0.3, 0.4] });
    // P11: nextCameraFrameId advanced past injected frameId
    expect(p10Worker.getNextCameraFrameId()).toBe(43);

    // P10: runs policy.onnx directly from injected window without encoderSession
    const p10Res = await p10Worker.runVideoEmbeddingPolicyStep({ nowMs: 3020, state: [0, 0] });
    expect(p10Res.status).toBe('ok');
    expect(Array.from(p10Res.jointPositions!).map((v) => Number(v.toFixed(1)))).toEqual([0.7, -0.7]);
  });

  it('P8: exporter validates width budget, staleness/window bounds, action_space, SHA-256 digests, and rejects .rmlp', () => {
    const lvl5 = getLevel(5)!;
    const cfg5: JobRunConfig = {
      toolId: 'suction',
      speedScale: 0.3,
      linearSpeedMps: 0.04,
      keepoutActive: true,
      policyEnabled: true,
    };
    const makeExportBundle = (manifestOverrides: Record<string, any> = {}, bundleOverrides: Record<string, any> = {}) => ({
      format: 'rebot-playground-bundle/v1' as const,
      bundle_id: 'export_check',
      robot: 'b601dm' as const,
      scene_id: 'level5_policy',
      tool_id: 'suction',
      mjcf_xml: '<mujoco/>',
      scene_manifest: { keepout_boxes: [] },
      tool_manifest: {},
      model_onnx_rel: './policy.onnx',
      policy_manifest: makeVideoEmbeddingManifest(manifestOverrides),
      ...bundleOverrides,
    });

    expect(() =>
      buildDeployProfileJson(cfg5, lvl5, undefined, makeExportBundle({ vision: { embedding_dim: 256, history_len: 4 } }))
    ).toThrow(/WIDTH_BUDGET_EXCEEDED/);
    expect(() =>
      buildDeployProfileJson(cfg5, lvl5, undefined, makeExportBundle({ vision: { max_staleness_ms: 501 } }))
    ).toThrow(/max_staleness_ms/);
    expect(() =>
      buildDeployProfileJson(cfg5, lvl5, undefined, makeExportBundle({ vision: { max_window_span_ms: 2001 } }))
    ).toThrow(/max_window_span_ms/);
    expect(() =>
      buildDeployProfileJson(cfg5, lvl5, undefined, makeExportBundle({ vision: { encoder_artifact_sha256: 'bad' } }))
    ).toThrow(/encoder_artifact_sha256/);
    expect(() =>
      buildDeployProfileJson(cfg5, lvl5, undefined, makeExportBundle({ action_space: 'cartesian_xy_target' }))
    ).toThrow(/UNSUPPORTED_ACTION_SPACE/);
    expect(() =>
      buildDeployProfileJson(cfg5, lvl5, undefined, makeExportBundle({}, { model_onnx_rel: './arm.rmlp' }))
    ).toThrow(/WASM_RMLP_UNSUPPORTED/);
    // P-R2-10: reject non-integer fps_staleness_budget_ms and history_len > 1 with max_window_span_ms < max_staleness_ms
    expect(() =>
      buildDeployProfileJson(
        cfg5,
        lvl5,
        undefined,
        makeExportBundle({ vision: { fps_staleness_budget_ms: 120.5 } })
      )
    ).toThrow(/fps_staleness_budget_ms/);
    expect(() =>
      buildDeployProfileJson(
        cfg5,
        lvl5,
        undefined,
        makeExportBundle({ vision: { history_len: 4, max_staleness_ms: 400, max_window_span_ms: 300 } })
      )
    ).toThrow(/max_window_span_ms/);

    const fpsProfile = buildDeployProfileJson(
      cfg5,
      lvl5,
      undefined,
      makeExportBundle({ vision: { fps_staleness_budget_ms: 150 } })
    );
    expect(fpsProfile.vision.fps_staleness_budget_ms).toBe(150);
    expect(buildPython38MainPy(fpsProfile)).toContain('"fps_staleness_budget_ms": 150');
  });

  it('P-R2-3, P-R2-4, P-R2-5, P-R2-7, P-R2-8, P-R2-9, P-R2-10, P-R2-11, P-R2-12, P-R2-14, P-R2-16: enforces strict output names, continuous encoder capture, CAMERA_FRAME_TIMEOUT, goal-driven completion, preprocess aliases, post-policy freshness, and atomic frameId', async () => {
    class MockTensor {
      constructor(public type: string, public data: Float32Array, public dims: number[]) {}
    }

    // P-R2-10 in worker: reject non-integer fps_staleness_budget_ms and history_len > 1 with max_window_span_ms < max_staleness_ms
    expect(() =>
      validateVideoEmbeddingManifest(
        makeVideoEmbeddingManifest({ vision: { fps_staleness_budget_ms: 123.4 } })
      )
    ).toThrow(/fps_staleness_budget_ms/);
    expect(() =>
      validateVideoEmbeddingManifest(
        makeVideoEmbeddingManifest({
          vision: { history_len: 3, max_staleness_ms: 400, max_window_span_ms: 300 },
        })
      )
    ).toThrow(/max_window_span_ms/);

    // P-R2-11 & P-R2-12: resize_method / interpolation / clip_len aliases + aligned nearest sampling
    const aliasCfg = parsePreprocessConfig({
      width: 4,
      height: 4,
      resize_method: 'nearest',
      interpolation: 'nearest',
      clip_len: 3,
      layout: 'NTCHW',
    });
    expect(aliasCfg.resizeMode).toBe('nearest');
    expect(aliasCfg.temporalFrames).toBe(3);

    // 4x2 source -> 2x2 nearest aligned center: x=0 -> floor((0.5)*4/2)=1, x=1 -> floor((1.5)*4/2)=3
    const src4x2 = new Uint8Array([
      10, 0, 0,  20, 0, 0,  30, 0, 0,  40, 0, 0,
      50, 0, 0,  60, 0, 0,  70, 0, 0,  80, 0, 0,
    ]);
    const alignedCfg = parsePreprocessConfig({
      width: 2,
      height: 2,
      mean: [0, 0, 0],
      std: [1, 1, 1],
      scale: 1.0,
      interpolation: 'nearest',
      layout: 'NCHW',
    });
    const alignedOut = preprocessFrameForEncoder(src4x2, 4, 2, alignedCfg);
    expect(Array.from(alignedOut.subarray(0, 4))).toEqual([20, 40, 60, 80]);

    // P-R2-3: reject policy output lacking joint_positions / action
    const p3Worker = new PhysicsEngineWorker();
    p3Worker.configureVideoEmbeddingPolicy(
      makeVideoEmbeddingManifest({
        state_dim: 2,
        action_dim: 2,
        inputs: {
          state: { name: 'observation.state', shape: [1, 2], dtype: 'float32' },
          observation: { name: 'observation', shape: [1, 4], dtype: 'float32' },
        },
        outputs: {},
        vision: { embedding_dim: 2, history_len: 1, max_staleness_ms: 300, max_window_span_ms: 700 },
      })
    );
    p3Worker.injectEmbedding({ frameId: 1, capturedAtMs: 1000, nowMs: 1010, embedding: [0.1, 0.2] });
    (p3Worker as any).ortPromise = Promise.resolve({ Tensor: MockTensor });
    (p3Worker as any).policySession = {
      inputNames: ['observation'],
      outputNames: ['confidence'],
      run: async () => ({ confidence: { data: new Float32Array([0.9, 0.8]) } }),
    };
    await expect(
      p3Worker.runVideoEmbeddingPolicyStep({ nowMs: 1020, state: [0, 0] })
    ).rejects.toThrow(/POLICY_OUTPUT_MISSING/);

    // P-R2-7 + P-R2-8 + P-R2-14 + P-R2-16
    const ppJson = JSON.stringify({ width: 2, height: 2, layout: 'NCHW' });
    const ppSha = crypto.createHash('sha256').update(ppJson).digest('hex');
    const encWorker = new PhysicsEngineWorker();
    encWorker.configureVideoEmbeddingPolicy(
      makeVideoEmbeddingManifest({
        state_dim: 2,
        action_dim: 2,
        inputs: {
          state: { name: 'observation.state', shape: [1, 2], dtype: 'float32' },
          observation: { name: 'observation', shape: [1, 4], dtype: 'float32' },
        },
        outputs: { joint_positions: { name: 'joint_positions', shape: [1, 2], dtype: 'float32' } },
        vision: {
          embedding_dim: 2,
          history_len: 1,
          max_staleness_ms: 150,
          max_window_span_ms: 700,
          preprocess_config_sha256: ppSha,
        },
      }),
      ppJson
    );
    (encWorker as any).ortPromise = Promise.resolve({ Tensor: MockTensor });

    let encCalls = 0;
    (encWorker as any).encoderSession = {
      inputNames: ['image'],
      outputNames: ['embedding'],
      run: async () => {
        encCalls += 1;
        return { embedding: { data: new Float32Array([encCalls, encCalls * 2]) } };
      },
    };
    (encWorker as any).policySession = {
      inputNames: ['observation'],
      outputNames: ['joint_positions'],
      run: async () => ({ joint_positions: { data: new Float32Array([0.1, 0.2]) } }),
    };

    // P-R2-16: failed push (stale) does NOT advance nextCameraFrameId
    await expect(
      encWorker.runVideoEmbeddingPolicyStep({
        frame: new Uint8Array(2 * 2 * 4),
        width: 2,
        height: 2,
        capturedAtMs: 1000,
        nowMs: 1500, // stale > 150ms
        state: [0, 0],
      })
    ).rejects.toThrow(/STALE_EMBEDDING/);
    expect(encWorker.getNextCameraFrameId()).toBe(1);

    // P-R2-7 & P-R2-8: With local encoder, step without options.frame requests camera frame even when buffer.isReady() is true, and throws CAMERA_FRAME_TIMEOUT when camera returns null
    let camRequestCount = 0;
    (encWorker as any).requestCameraFrameWithMeta = async () => {
      camRequestCount += 1;
      if (camRequestCount === 1) {
        return { frame: new Uint8Array(2 * 2 * 4), width: 2, height: 2 };
      }
      return null;
    };
    const step1 = await encWorker.runVideoEmbeddingPolicyStep({
      capturedAtMs: 2000,
      nowMs: 2010,
      state: [0, 0],
    });
    expect(step1.status).toBe('ok');
    expect(encWorker.getNextCameraFrameId()).toBe(2);
    expect(encWorker.getEmbeddingBuffer()!.isReady()).toBe(true);
    // Second step STILL tries to capture fresh frame and rejects with CAMERA_FRAME_TIMEOUT on null
    await expect(
      encWorker.runVideoEmbeddingPolicyStep({ capturedAtMs: 2050, nowMs: 2060, state: [0, 0] })
    ).rejects.toThrow(/CAMERA_FRAME_TIMEOUT/);
    expect(camRequestCount).toBe(2);

    // P-R2-14: Re-checks window freshness after await policySession.run(...) before applying joints
    let p14Clock = 5000;
    const p14Spy = vi.spyOn(performance, 'now').mockImplementation(() => p14Clock);
    let appliedJoints = 0;
    try {
      (encWorker as any).encoderSession = null;
      (encWorker as any).requestCameraFrameWithMeta = async () => null;
      encWorker.injectEmbedding({ frameId: 50, capturedAtMs: 5000, nowMs: 5000, embedding: [1, 1] });
      (encWorker as any).policySession = {
        inputNames: ['observation'],
        outputNames: ['joint_positions'],
        run: async () => {
          p14Clock += 300; // policy inference exceeded max_staleness_ms=150
          return { joint_positions: { data: new Float32Array([0.5, 0.5]) } };
        },
      };
      (encWorker as any).applyPolicyJointPositions = () => {
        appliedJoints += 1;
      };
      await expect(
        encWorker.runVideoEmbeddingPolicyStep({ state: [0, 0], applyJointAction: true })
      ).rejects.toThrow(/STALE_EMBEDDING/);
      expect(appliedJoints).toBe(0);
    } finally {
      p14Spy.mockRestore();
    }

    // P-R2-4 & P-R2-9: Injected-ready window skips requestCameraFrameWithMeta and does NOT force task_completed=true when goal is unmet
    const progWorker = new PhysicsEngineWorker();
    await progWorker.init('./public');
    const l5Bundle = JSON.parse(
      fs.readFileSync(path.resolve(process.cwd(), 'public/bundles/level5_policy/bundle.json'), 'utf8')
    );
    l5Bundle.bundle_url = path.resolve(process.cwd(), 'public/bundles/level5_policy') + '/';
    l5Bundle.policy_manifest = makeVideoEmbeddingManifest({
      state_dim: 7,
      action_dim: 7,
      inputs: {
        state: { name: 'observation.state', shape: [1, 7], dtype: 'float32' },
        observation: { name: 'observation', shape: [1, 7 + 2 * 2], dtype: 'float32' },
      },
      outputs: { joint_positions: { name: 'joint_positions', shape: [1, 7], dtype: 'float32' } },
      vision: { embedding_dim: 2, history_len: 2, max_staleness_ms: 500, max_window_span_ms: 1000 },
    });
    await progWorker.loadBundle(l5Bundle, 42);
    // Inject after loadBundle (since loadBundle resets buffer)
    const nowReal = performance.now();
    progWorker.injectEmbedding({ frameId: 1, capturedAtMs: nowReal - 50, nowMs: nowReal, embedding: [0.1, 0.2] });
    progWorker.injectEmbedding({ frameId: 2, capturedAtMs: nowReal - 10, nowMs: nowReal, embedding: [0.3, 0.4] });
    (progWorker as any).ortPromise = Promise.resolve({ Tensor: MockTensor });
    (progWorker as any).policySession = {
      inputNames: ['observation'],
      outputNames: ['joint_positions'],
      run: async () => ({
        joint_positions: { data: new Float32Array([0.0, -1.167, -1.565, 1.88, 0.0, Math.PI / 2, 0.0]) },
      }),
    };
    let camCalledInMode3b = 0;
    (progWorker as any).requestCameraFrameWithMeta = async () => {
      camCalledInMode3b += 1;
      return null;
    };
    const l5Cfg: JobRunConfig = {
      ...getLevel(5)!.recommendedConfig,
      toolId: 'suction',
      speedScale: 0.35,
      linearSpeedMps: 0.04,
      keepoutActive: true,
      policyEnabled: true,
    };
    await progWorker.setConfig(l5Cfg);
    const runRes = await progWorker.runJobProgram(l5Cfg, undefined, true);
    expect(camCalledInMode3b).toBe(0);
    expect(runRes.stagesCompleted.policy_joint_step).toBe(true);
    expect(runRes.stagesCompleted.task_completed).toBe(false);
    expect(runRes.success).toBe(false);
  });
});
