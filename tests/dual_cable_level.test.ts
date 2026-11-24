import fs from 'node:fs';
import path from 'node:path';
import { describe, expect, it } from 'vitest';
import type { BundleFile, JobRunConfig } from '../src/adapters/types.ts';
import {
  ALL_LEVELS,
  EXTENDED_LEVELS,
  SANDBOX_TEMPLATES,
  computeFeasibilityAndBom,
  getLevel,
  getTemplate,
} from '../src/engine/levels.ts';
import { PhysicsEngineWorker } from '../src/engine/physics.worker.ts';
import { isSandboxTemplateId } from '../src/engine/sandboxSpec.ts';
import { generateSandboxPythonScript } from '../src/exporter/zipExporter.ts';

const BUNDLE_DIR = path.resolve(process.cwd(), 'public/bundles/template_dual_cable');
const BUNDLE_PATH = path.join(BUNDLE_DIR, 'bundle.json');
const MODEL_PATH = path.join(BUNDLE_DIR, 'model.onnx');

function loadDualCableBundle(): BundleFile {
  return JSON.parse(fs.readFileSync(BUNDLE_PATH, 'utf8')) as BundleFile;
}

describe('Level 9 & Sandbox template_dual_cable (Dual-Arm 14-DOF ACT-lite)', () => {
  it('registers level9_dual_cable in EXTENDED_LEVELS and template_dual_cable in SANDBOX_TEMPLATES', () => {
    expect(EXTENDED_LEVELS.some((l) => l.id === 'level9_dual_cable')).toBe(true);
    expect(ALL_LEVELS.some((l) => l.id === 'level9_dual_cable')).toBe(true);
    expect(getLevel('level9_dual_cable')?.index).toBe(9);
    expect(getLevel('level9_dual_cable')?.unlockedSlots).toEqual(['tool', 'vision']);
    expect(getLevel(9)?.id).toBe('level9_dual_cable');

    expect(SANDBOX_TEMPLATES.some((t) => t.id === 'template_dual_cable')).toBe(true);
    expect(getTemplate('template_dual_cable')?.defaultTool).toBe('thin_compliant_gripper');
    expect(isSandboxTemplateId('template_dual_cable')).toBe(true);
  });

  it('ships valid bundle.json + model.onnx with 14-DOF dual-arm policy_manifest and chunking=24', () => {
    expect(fs.existsSync(BUNDLE_PATH)).toBe(true);
    expect(fs.existsSync(MODEL_PATH)).toBe(true);
    expect(fs.statSync(MODEL_PATH).size).toBeGreaterThan(1_000_000);

    const bundle = loadDualCableBundle() as any;
    expect(bundle.format).toBe('rebot-playground-bundle/v1');
    expect(bundle.scene_id).toBe('dual_cable_routing');
    expect(bundle.dual_arm).toBe(true);
    expect(bundle.tool_id).toBe('thin_compliant_gripper');
    expect(bundle.model_onnx_rel).toBe('./model.onnx');

    const manifest = bundle.policy_manifest;
    expect(manifest).toBeDefined();
    expect(manifest.action_dim).toBe(14);
    expect(manifest.inputs?.image_left?.name).toBe('observation.images.wrist_left');
    expect(manifest.inputs?.image_right?.name).toBe('observation.images.wrist_right');
    expect(manifest.inputs?.state?.name).toBe('observation.state');
    expect(manifest.chunking).toEqual({
      chunk_size: 24,
      replan_every: 4,
      temporal_ensemble_k: 0.01,
    });
  });

  it('loads 14-DOF dual-arm MuJoCo scene, enforces tool + ACT vision, and completes all 3 cable routing stages', async () => {
    const bundle = loadDualCableBundle();
    const worker = new PhysicsEngineWorker();
    await worker.init('http://127.0.0.1/');
    await worker.loadBundle(bundle, 42);

    const initSnap = worker.getSnapshot();
    expect(initSnap.positions).toHaveLength(14);
    for (const pos of initSnap.positions) {
      expect(Number.isFinite(pos)).toBe(true);
    }

    const level = getLevel('level9_dual_cable');
    const baseCfg: JobRunConfig = level
      ? { ...level.initialConfig }
      : {
          programId: 'level9_dual_cable',
          robot: 'b601dm',
          toolId: 'default',
          visionPreset: 'blind',
          visionPipeline: { detector: 'none', depth: false, maskFocus: false, onnxServo: false },
          speedScale: 0.35,
          linearSpeedMps: 0.05,
          keepoutActive: true,
          collisionGuard: false,
          policyEnabled: false,
        };

    // 1. Default tool must fail with NOT_HOLDING
    const failTool = await worker.runJobProgram({ ...baseCfg, toolId: 'default' }, undefined, true);
    expect(failTool.success).toBe(false);
    expect(failTool.code).toBe('NOT_HOLDING');

    // 2. Thin compliant tool + blind vision must fail with NOT_HOLDING
    worker.resetScene(42);
    const failBlind = await worker.runJobProgram(
      {
        ...baseCfg,
        toolId: 'thin_compliant_gripper',
        visionPreset: 'blind',
        visionPipeline: { detector: 'none', depth: false, maskFocus: false, onnxServo: false },
        policyEnabled: false,
      },
      undefined,
      true
    );
    expect(failBlind.success).toBe(false);
    expect(failBlind.code).toBe('NOT_HOLDING');

    // 3. Recommended config (thin_compliant_gripper + closed_loop + policyEnabled) passes all 3 stages
    worker.resetScene(42);
    const passCfg: JobRunConfig = level
      ? { ...level.initialConfig, ...level.recommendedConfig }
      : {
          ...baseCfg,
          toolId: 'thin_compliant_gripper',
          visionPreset: 'closed_loop',
          visionPipeline: { detector: 'yolo_detect', depth: false, maskFocus: false, onnxServo: true },
          policyEnabled: true,
        };
    const passRes = await worker.runJobProgram(passCfg, undefined, true);
    expect(passRes.success).toBe(true);
    expect(passRes.stagesCompleted.clip1_seated).toBe(true);
    expect(passRes.stagesCompleted.tip_grasped).toBe(true);
    expect(passRes.stagesCompleted.clip2_routed).toBe(true);
    expect(passRes.finalIo.clip1_led).toBe(true);
    expect(passRes.finalIo.clip2_led).toBe(true);
    expect(passRes.finalIo.act_chunk_size).toBe(24);
    expect(passRes.finalIo.act_headless_scripted).toBe(true);
    expect(passRes.finalIo.act_real_inference).not.toBe(true);
    expect((passRes as any).collisionCount).toBe(0);
    expect(passRes.collisionOccurred).toBe(false);
  }, 60_000);

  it('runs template_dual_cable cleanly in Sandbox mode', async () => {
    const tpl = getTemplate('template_dual_cable')!;
    expect(tpl).toBeDefined();
    const bundle = loadDualCableBundle();
    const worker = new PhysicsEngineWorker();
    await worker.init('http://127.0.0.1/');
    await worker.loadBundle(bundle, 7);

    const res = await worker.runJobProgram({ ...tpl.initialConfig }, undefined, true);
    expect(res.success).toBe(true);
    expect(res.stagesCompleted.clip1_seated).toBe(true);
    expect(res.stagesCompleted.tip_grasped).toBe(true);
    expect(res.stagesCompleted.clip2_routed).toBe(true);
    expect(res.finalIo.clip1_led).toBe(true);
    expect(res.finalIo.clip2_led).toBe(true);
  }, 60_000);

  it('runs real onnxruntime-web dual-camera forward inference on model.onnx and returns 24x14 finite floats', async () => {
    const bundle = loadDualCableBundle();
    const worker = new PhysicsEngineWorker();
    await worker.init('http://127.0.0.1/');
    await worker.loadBundle(bundle, 42);

    const leftRgba = new Uint8Array(224 * 224 * 4);
    const rightRgba = new Uint8Array(224 * 224 * 4);
    for (let i = 0; i < 224 * 224; i++) {
      leftRgba[i * 4] = 42;
      leftRgba[i * 4 + 1] = 110;
      leftRgba[i * 4 + 2] = 156;
      leftRgba[i * 4 + 3] = 255;

      rightRgba[i * 4] = 60;
      rightRgba[i * 4 + 1] = 128;
      rightRgba[i * 4 + 2] = 92;
      rightRgba[i * 4 + 3] = 255;
    }

    const chunk = await worker.inferDualActActionChunk(leftRgba, rightRgba, 224, 224);
    expect(chunk).toHaveLength(24);
    for (const stepAct of chunk) {
      expect(stepAct).toHaveLength(14);
      for (let j = 0; j < 14; j++) {
        expect(Number.isFinite(stepAct[j])).toBe(true);
      }
    }
  }, 60_000);

  it('drives real dual-cam ONNX ACT chunking + temporal ensembling via setDualCameraFrameProvider and moves both arms', async () => {
    const bundle = loadDualCableBundle();
    const worker = new PhysicsEngineWorker();
    await worker.init('http://127.0.0.1/');
    await worker.loadBundle(bundle, 42);

    const leftRgba = new Uint8Array(224 * 224 * 4);
    const rightRgba = new Uint8Array(224 * 224 * 4);
    for (let i = 0; i < 224 * 224; i++) {
      leftRgba[i * 4] = 42;
      leftRgba[i * 4 + 1] = 110;
      leftRgba[i * 4 + 2] = 156;
      leftRgba[i * 4 + 3] = 255;

      rightRgba[i * 4] = 60;
      rightRgba[i * 4 + 1] = 128;
      rightRgba[i * 4 + 2] = 92;
      rightRgba[i * 4 + 3] = 255;
    }

    let providerCalls = 0;
    worker.setDualCameraFrameProvider(() => {
      providerCalls++;
      return { kind: 'dual', width: 224, height: 224, left: leftRgba, right: rightRgba };
    });

    const initPos = worker.getSnapshot().positions.slice();
    const level = getLevel('level9_dual_cable')!;
    const passCfg: JobRunConfig = {
      ...level.initialConfig,
      ...level.recommendedConfig,
      collisionGuard: false,
    };

    const maxLeftDelta = new Array(7).fill(0);
    const maxRightDelta = new Array(7).fill(0);
    const res = await worker.runJobProgram(
      passCfg,
      (snap) => {
        for (let i = 0; i < 7; i++) {
          maxLeftDelta[i] = Math.max(maxLeftDelta[i], Math.abs((snap.positions[i] ?? 0) - (initPos[i] ?? 0)));
          maxRightDelta[i] = Math.max(
            maxRightDelta[i],
            Math.abs((snap.positions[7 + i] ?? 0) - (initPos[7 + i] ?? 0))
          );
        }
      },
      true
    );

    const endPos = worker.getSnapshot().positions;
    for (let i = 0; i < 7; i++) {
      maxLeftDelta[i] = Math.max(maxLeftDelta[i], Math.abs((endPos[i] ?? 0) - (initPos[i] ?? 0)));
      maxRightDelta[i] = Math.max(maxRightDelta[i], Math.abs((endPos[7 + i] ?? 0) - (initPos[7 + i] ?? 0)));
    }

    expect(providerCalls).toBeGreaterThanOrEqual(1);
    expect(res.finalIo.act_real_inference).toBe(true);
    expect(Number(res.finalIo.act_infer_calls)).toBeGreaterThanOrEqual(1);
    expect(res.finalIo.act_headless_scripted).not.toBe(true);
    expect(res.finalIo.servo_tracking).toBe(false);
    expect(Math.max(...maxLeftDelta)).toBeGreaterThan(0.01);
    expect(Math.max(...maxRightDelta)).toBeGreaterThan(0.01);
  }, 120_000);

  it('enforces fail-closed live camera, strict ONNX input validation, closed-jaw tip grasp ordering, and clean stop() abort', async () => {
    const bundle = loadDualCableBundle();
    const worker = new PhysicsEngineWorker();
    await worker.init('http://127.0.0.1/');
    await worker.loadBundle(bundle, 42);

    const level = getLevel('level9_dual_cable')!;
    const passCfg: JobRunConfig = { ...level.initialConfig, ...level.recommendedConfig };

    // 1. Null provider must fail closed (never silently fall back to scripted rollout)
    worker.setDualCameraFrameProvider(() => null);
    const nullFail = await worker.runJobProgram(passCfg, undefined, true);
    expect(nullFail.success).toBe(false);
    expect(nullFail.code).toBe('INVALID_COMMAND');
    expect(nullFail.finalIo.act_real_inference).not.toBe(true);
    expect(nullFail.finalIo.act_headless_scripted).not.toBe(true);

    // 2. Short RGBA buffer or NaN state passed to inferDualActActionChunk must throw
    const validRgba = new Uint8Array(224 * 224 * 4);
    await expect(
      worker.inferDualActActionChunk(new Uint8Array(128), validRgba, 224, 224)
    ).rejects.toThrow();

    const nanState = new Array(14).fill(0);
    nanState[4] = Number.NaN;
    await expect(
      worker.inferDualActActionChunk(validRgba, validRgba, 224, 224, nanState)
    ).rejects.toThrow();

    // 15-element state must be rejected (never silently truncated)
    const oversizedState = new Array(15).fill(0);
    await expect(
      worker.inferDualActActionChunk(validRgba, validRgba, 224, 224, oversizedState)
    ).rejects.toThrow(/Invalid dual ACT state length/);

    // 3. Open right jaw near cable_plug_tip must NOT trigger tip_grasped
    worker.setDualCameraFrameProvider(null);
    worker.resetScene(42);
    const wAny = worker as any;
    wAny.activeRunAborted = false;
    wAny.currentConfig = passCfg;
    const stageResult: any = { stagesCompleted: {} };
    await wAny.stepDualMotorsTo(worker.getSnapshot().positions.slice(), 8, undefined, true);
    const collar = wAny.getDualGeomPos('cable_collar_mid', [0.24, 0.062, 0.022]);
    const lInit = worker.getSnapshot().positions.slice(0, 6);
    const rInit = worker.getSnapshot().positions.slice(7, 13);
    const lSeedLow = [-0.5478, -1.6521, -1.2073, 1.1261, 0.0001, -2.1184];
    const rSeedLow = [0.245, -1.51, -1.1456, 1.2064, 0.0001, -1.3256];
    const lHov = wAny.planDualArmSide(lSeedLow, 0.250, [collar[0], collar[1], 0.06]);
    await wAny.stepDualMotorsTo([...lHov, -4.5, ...rInit, -4.5], 24, undefined, true);
    const lDn = wAny.planDualArmSide(lHov, 0.250, [collar[0], collar[1], 0.018]);
    await wAny.stepDualMotorsTo([...lDn, -4.5, ...rInit, -4.5], 12, undefined, true);
    await wAny.stepDualMotorsTo([...lDn, 0.0, ...rInit, -4.5], 12, undefined, true);
    const lLift = wAny.planDualArmSide(lDn, 0.250, [collar[0], collar[1], 0.060]);
    await wAny.stepDualMotorsTo([...lLift, 0.0, ...rInit, -4.5], 10, undefined, true);
    const lClip1Abv = wAny.planDualArmSide(lLift, 0.250, [0.270, 0.095, 0.060]);
    await wAny.stepDualMotorsTo([...lClip1Abv, 0.0, ...rInit, -4.5], 12, undefined, true);
    const lClip1 = wAny.planDualArmSide(lClip1Abv, 0.250, [0.270, 0.095, 0.020]);
    await wAny.stepDualMotorsTo([...lClip1, 0.0, ...rInit, -4.5], 14, undefined, true);

    const tip = wAny.getDualGeomPos('cable_plug_tip', [0.24, -0.174, 0.022]);
    const rHov = wAny.planDualArmSide(rSeedLow, -0.250, [tip[0], tip[1], 0.075]);
    await wAny.stepDualMotorsTo([...lClip1, 0.0, ...rHov, -2.6], 24, undefined, true);
    const rDn = wAny.planDualArmSide(rHov, -0.250, [tip[0], tip[1], Math.max(0.018, tip[2])]);
    await wAny.stepDualMotorsTo([...lClip1, 0.0, ...rDn, -2.6], 12, undefined, true);

    const openSnap = worker.getSnapshot();
    const curTip = wAny.getDualGeomPos('cable_plug_tip', tip);
    const curRTcp = wAny.getDualSitePos('R_tcp', [0, 0, 0]);
    expect(
      Math.hypot(curTip[0] - curRTcp[0], curTip[1] - curRTcp[1], curTip[2] - curRTcp[2])
    ).toBeLessThan(0.025);
    expect(openSnap.positions[13]).toBeLessThan(-1.2);
    wAny.evaluateDualCableStages(stageResult, false);
    expect(stageResult.stagesCompleted.clip1_seated).toBe(true);
    expect(stageResult.stagesCompleted.tip_grasped).toBe(false);

    // Closing the right jaw (> -1.2) on the plug tip with clip1_seated must trigger tip_grasped
    await wAny.stepDualMotorsTo([...lClip1, 0.0, ...rDn, 0.0], 12, undefined, true);
    const closedSnap = worker.getSnapshot();
    expect(closedSnap.positions[13]).toBeGreaterThan(-1.2);
    wAny.evaluateDualCableStages(stageResult, false);
    expect(stageResult.stagesCompleted.tip_grasped).toBe(true);

    // 4. Calling stop() aborts cleanly and clears servo_tracking
    worker.resetScene(42);
    let calls = 0;
    worker.setDualCameraFrameProvider(() => {
      calls++;
      if (calls >= 2) {
        worker.stop();
      }
      return { kind: 'dual', width: 224, height: 224, left: validRgba, right: validRgba };
    });
    const abortedRes = await worker.runJobProgram({ ...passCfg, collisionGuard: false }, undefined, true);
    expect(abortedRes.success).toBe(false);
    expect(abortedRes.code).toBe('PLAN_STALE');
    expect(abortedRes.finalIo.servo_tracking).toBe(false);
    expect(worker.getSnapshot().io.servo_tracking).toBe(false);

    // 5. Concurrent inferDualActActionChunk calls share one ONNX session promise and same-bundle reload reuses session
    worker.setDualCameraFrameProvider(null);
    const sessionBefore = wAny.policySession;
    expect(sessionBefore).not.toBeNull();
    const [c1, c2] = await Promise.all([
      worker.inferDualActActionChunk(validRgba, validRgba, 224, 224),
      worker.inferDualActActionChunk(validRgba, validRgba, 224, 224),
    ]);
    expect(c1).toHaveLength(24);
    expect(c2).toHaveLength(24);
    await worker.loadBundle(bundle, 42);
    expect(wAny.policySession).toBe(sessionBefore);

    // 6. Dual-arm collisionGuard detects unexpected arm-to-arm collision and records collisionCount
    worker.resetScene(42);
    wAny.activeRunAborted = false;
    wAny.currentConfig = { ...passCfg, collisionGuard: true };
    const colResult: any = { stagesCompleted: {}, collisionOccurred: false, collisionCount: 0 };
    // Drive left arm directly into servo_left obstacle (contype=1) to verify collisionGuard fires COLLISION
    const lCollide = wAny.planDualArmSide(lSeedLow, 0.250, [0.24, 0.215, 0.015]);
    const rCollide = rInit.slice();
    await expect(
      wAny.stepDualMotorsTo([...lCollide, 0.0, ...rCollide, 0.0], 24, undefined, true, undefined, colResult)
    ).rejects.toThrow('COLLISION');
    expect(colResult.collisionOccurred).toBe(true);
    expect(colResult.collisionCount).toBeGreaterThanOrEqual(1);

    // 7. speedScale scales dual-arm max joint velocity in applyMotors (clamped [0.25, 1.0])
    worker.resetScene(42);
    const bigStepTarget = worker.getSnapshot().positions.slice();
    bigStepTarget[0] += 2.0;
    bigStepTarget[7] -= 2.0;
    wAny.currentConfig = { ...passCfg, speedScale: 0.35 };
    wAny.applyMotors(bigStepTarget);
    const fullCtrlL = Math.abs(wAny.data.ctrl[wAny.idx.acts[0].a]);
    const fullCtrlR = Math.abs(wAny.data.ctrl[wAny.idx.acts[7].a]);
    expect(fullCtrlL).toBeCloseTo(4.5, 4);
    expect(fullCtrlR).toBeCloseTo(4.5, 4);

    wAny.currentConfig = { ...passCfg, speedScale: 0.05 };
    wAny.applyMotors(bigStepTarget);
    const clampedCtrlL = Math.abs(wAny.data.ctrl[wAny.idx.acts[0].a]);
    const clampedCtrlR = Math.abs(wAny.data.ctrl[wAny.idx.acts[7].a]);
    expect(clampedCtrlL).toBeCloseTo(4.5 * 0.25, 4);
    expect(clampedCtrlR).toBeCloseTo(4.5 * 0.25, 4);
  }, 120_000);

  it('quotes 2x robot and 2x reCamera in dual-arm BOM and costs strictly more than single-arm Level 8', () => {
    const level8 = getLevel('level8_assembly')!;
    const level9 = getLevel('level9_dual_cable')!;
    expect(level8).toBeDefined();
    expect(level9).toBeDefined();

    const cfg8: JobRunConfig = { ...level8.initialConfig, ...level8.recommendedConfig };
    const cfg9: JobRunConfig = { ...level9.initialConfig, ...level9.recommendedConfig };
    const mockPassResult = {
      success: true,
      code: null,
      cycleTimeS: 12.0,
      simTimeS: 12.0,
      stagesCompleted: {},
      collisionOccurred: false,
      torqueHoldOccurred: false,
      finalIo: {},
    };

    const bom8 = computeFeasibilityAndBom(cfg8, mockPassResult, level8);
    const bom9 = computeFeasibilityAndBom(cfg9, mockPassResult, level9);

    const robot9 = bom9.bom.find((item) => item.category === 'Robot');
    const vision9 = bom9.bom.find((item) => item.category === 'Vision & Compute' || item.category === 'Vision');
    expect(robot9?.qty).toBe(2);
    expect(vision9?.qty).toBe(2);
    expect(bom9.totalCostRmb).toBeGreaterThan(bom8.totalCostRmb);
    expect(bom9.totalCostUsd).toBeGreaterThan(bom8.totalCostUsd);
  });

  it('blocks single-arm Python export for level9_dual_cable and dual_cable_routing, resets LED IO, and rejects cross-arm/obstacle contact pairs', async () => {
    const level9 = getLevel('level9_dual_cable')!;
    const cfg9: JobRunConfig = { ...level9.initialConfig, ...level9.recommendedConfig };

    for (const targetId of ['level9_dual_cable', 'dual_cable_routing', 'template_dual_cable']) {
      const py = generateSandboxPythonScript(targetId, cfg9);
      expect(py).toContain('UNSUPPORTED:');
      expect(py).toContain('Dual-arm template export is not yet supported');
      expect(py).toContain('raise NotImplementedError(UNSUPPORTED_REASON)');
      expect(py).not.toContain('template_pcb');
    }

    const bundle = loadDualCableBundle();
    const worker = new PhysicsEngineWorker();
    await worker.init('http://127.0.0.1/');
    await worker.loadBundle(bundle, 42);

    const wAny = worker as any;
    // Contact-pair filter: reject cross-arm, arm-table, and arm-servo contacts; allow valid cable/tip/same-arm pairs
    expect(wAny.isAllowedDualContactPair('L_thin_left_tip', 'R_link6')).toBe(false);
    expect(wAny.isAllowedDualContactPair('L_jaw_left', 'R_thin_right_tip')).toBe(false);
    expect(wAny.isAllowedDualContactPair('L_link4', 'table')).toBe(false);
    expect(wAny.isAllowedDualContactPair('R_thin_left_tip', 'servo_right')).toBe(false);
    expect(wAny.isAllowedDualContactPair('cable_g_0', 'servo_left')).toBe(true);
    expect(wAny.isAllowedDualContactPair('R_thin_left_tip', 'cable_plug_tip')).toBe(true);
    expect(wAny.isAllowedDualContactPair('cable_g_5', 'L_palm')).toBe(true);
    expect(wAny.isAllowedDualContactPair('R_end_link', 'cable_plug_tip')).toBe(true);
    expect(wAny.isAllowedDualContactPair('L_palm', 'R_palm')).toBe(false);
    expect(wAny.isAllowedDualContactPair('L_link4', 'L_link5')).toBe(true);

    // resetScene() must clear clip1_led and clip2_led IO flags back to false
    const passRes = await worker.runJobProgram(cfg9, undefined, true);
    expect(passRes.success).toBe(true);
    expect(worker.getSnapshot().io.clip1_led).toBe(true);
    expect(worker.getSnapshot().io.clip2_led).toBe(true);
    worker.resetScene(42);
    expect(worker.getSnapshot().io.clip1_led).toBe(false);
    expect(worker.getSnapshot().io.clip2_led).toBe(false);
  }, 60_000);
});
