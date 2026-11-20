import { describe, it, expect, beforeAll } from 'vitest';
import * as fs from 'node:fs';
import * as path from 'node:path';
import { PhysicsEngineWorker } from '../src/engine/physics.worker.ts';
import {
  LEVELS,
  SANDBOX_TEMPLATES,
  applyWorkflowStepPatch,
  evaluateLevelPass,
  getTemplate,
  presetToPipeline,
} from '../src/engine/levels.ts';
import { blocksToJobConfigPatch, patchSceneWorldXmlAndKeepouts } from '../src/engine/sandboxSpec.ts';
import type {
  BundleFile,
  JobRunConfig,
  SandboxBlock,
  SandboxSceneSpec,
} from '../src/adapters/types.ts';

function loadBundle(name: string): BundleFile {
  const p = path.resolve(process.cwd(), 'public/bundles', name, 'bundle.json');
  const bundle = JSON.parse(fs.readFileSync(p, 'utf8'));
  bundle.bundle_url = path.resolve(process.cwd(), 'public/bundles', name) + '/';
  return bundle;
}

describe('Real Physics & MuJoCo Engine Integration', () => {
  let worker: PhysicsEngineWorker;

  beforeAll(async () => {
    worker = new PhysicsEngineWorker();
    await worker.init('./public');
  }, 15000);

  it('initializes real MuJoCo WASM and ArmdCoreWasm FFI', () => {
    expect(worker).toBeDefined();
    expect(worker.getGeomMetas).toBeDefined();
  });

  it('Level 1 (Coffee Kiosk): default/suction/screwdriver fail with distinct physical failureVisuals while wide_cup_gripper passes', async () => {
    const bundle = loadBundle('level1_coffee');
    await worker.loadBundle(bundle, 42);

    // Initial config: default narrow jaws crush cup & spill coffee
    const cfgInit = LEVELS[0].initialConfig;
    const resInit = await worker.runJobProgram(cfgInit, undefined, true);
    expect(resInit.success).toBe(false);
    expect(resInit.code).toBe('NOT_HOLDING');
    expect(resInit.failureVisual?.archetype).toBe('crush_spill');
    expect(resInit.failureVisual?.kind).toBe('cup_crushed_spill');
    expect(resInit.finalIo.cup_crush).toBe(1);
    expect(resInit.finalIo.cup_spilled).toBe(1);

    // Suction tool: open rim leaks vacuum
    worker.resetScene(42);
    const resSuction = await worker.runJobProgram({ ...cfgInit, toolId: 'suction' }, undefined, true);
    expect(resSuction.success).toBe(false);
    expect(resSuction.code).toBe('NOT_HOLDING');
    expect(resSuction.failureVisual?.archetype).toBe('vacuum_leak');
    expect(resSuction.failureVisual?.kind).toBe('suction_open_rim_leak');
    expect(resSuction.finalIo.suction_leak).toBe(1);

    // Screwdriver tool: spinning bit knocks over cup
    worker.resetScene(42);
    const resScrewdriver = await worker.runJobProgram({ ...cfgInit, toolId: 'screwdriver' }, undefined, true);
    expect(resScrewdriver.success).toBe(false);
    expect(resScrewdriver.code).toBe('NOT_HOLDING');
    expect(resScrewdriver.failureVisual?.archetype).toBe('tool_mismatch');
    expect(resScrewdriver.failureVisual?.kind).toBe('screwdriver_puncture_spill');
    expect(resScrewdriver.finalIo.cup_tipped).toBe(1);

    // Recommended config: hot-swap to wide silicone cup gripper
    const cfgRec = { ...LEVELS[0].initialConfig, ...LEVELS[0].recommendedConfig };
    await worker.hotSwapTool(cfgRec.toolId);
    const snapAfterSwap = worker.getSnapshot();
    expect(snapAfterSwap.positions[1]).toBeCloseTo(-1.167, 2);
    expect(snapAfterSwap.tcp[2]).toBeGreaterThan(0.25);
    await worker.hotSwapTool('default');
    await worker.hotSwapTool(cfgRec.toolId);
    const cupGeom = worker.getGeomMetas().find((g) => g.name === 'cup');
    expect(cupGeom).toBeDefined();
    const basePads = worker.getGeomMetas().filter((g) => g.name.endsWith('_base_pad'));
    expect(basePads.map((g) => g.name).sort()).toEqual(['cup_base_pad', 'pod_base_pad']);

    const traySamples: Array<{ x: number; y: number; z: number; upZ: number }> = [];
    const resRec = await worker.runJobProgram(
      cfgRec,
      (snap) => {
        if (!snap.geomPos || !snap.geomMat || !cupGeom) return;
        const x = snap.geomPos[cupGeom.id * 3];
        const y = snap.geomPos[cupGeom.id * 3 + 1];
        const z = snap.geomPos[cupGeom.id * 3 + 2];
        const upZ = snap.geomMat[cupGeom.id * 9 + 8];
        const cupUngrasped = snap.objects?.cup?.grasped === false;
        const onTray = Math.hypot(x - 0.33, y - 0.10) < 0.03;
        const armAwayFromCup = Math.hypot(snap.tcp[0] - x, snap.tcp[1] - y) > 0.05;
        if (cupUngrasped && onTray && armAwayFromCup) {
          traySamples.push({ x, y, z, upZ });
        }
      },
      false
    );
    expect(resRec.success).toBe(true);
    expect(resRec.stagesCompleted.cup_served).toBe(true);
    expect(resRec.stagesCompleted.brewed).toBe(true);
    expect(resRec.finalIo.cup_crush).toBeUndefined();
    expect(resRec.finalIo.cup_spilled).toBeUndefined();

    expect(traySamples.length).toBeGreaterThanOrEqual(10);
    for (let i = 0; i < traySamples.length; i++) {
      expect(traySamples[i].upZ).toBeGreaterThan(0.99);
      if (i > 0) {
        const prev = traySamples[i - 1];
        const cur = traySamples[i];
        const drift = Math.hypot(cur.x - prev.x, cur.y - prev.y, cur.z - prev.z);
        expect(drift).toBeLessThan(0.001);
        expect(Math.abs(cur.upZ - prev.upZ)).toBeLessThan(0.002);
      }
    }

    const snap = worker.getSnapshot();
    const cupX = snap.geomPos![cupGeom!.id * 3];
    const cupY = snap.geomPos![cupGeom!.id * 3 + 1];
    const cupZ = snap.geomPos![cupGeom!.id * 3 + 2];
    const upZ = snap.geomMat![cupGeom!.id * 9 + 8];
    console.log(`[Level 1 Cup Final] x=${cupX.toFixed(4)}, y=${cupY.toFixed(4)}, z=${cupZ.toFixed(4)}, upZ=${upZ.toFixed(4)}, traySamples=${traySamples.length}`);
    expect(upZ).toBeGreaterThan(0.99);
    expect(cupZ).toBeGreaterThan(0.032);
    expect(Math.hypot(cupX - 0.25, cupY - -0.16)).toBeLessThan(0.065);
  }, 25000);

  it('Level 2 (Hand-Eye Vision Localization): blind misses displaced cup, aruco unsupported, yolo passes across seeds 1-5', async () => {
    const bundle = loadBundle('level2_speed');
    await worker.loadBundle(bundle, 42);

    // 1. Initial config: blind approach misses displaced paper cup -> NOT_HOLDING
    const cfgInit = LEVELS[1].initialConfig;
    const resInit = await worker.runJobProgram(cfgInit, undefined, true);
    expect(resInit.success).toBe(false);
    expect(resInit.code).toBe('NOT_HOLDING');
    expect(resInit.message).toContain('Blind approach to fixed pose missed displaced cup');
    expect(resInit.failureVisual?.archetype).toBe('pose_offset_miss');
    expect(resInit.failureVisual?.kind).toBe('vision_blind_miss');
    expect(resInit.finalIo.blind_miss).toBe(1);

    // 2. ArUco preset: marker not present on coffee cup -> TASK_UNSUPPORTED
    const cfgAruco = {
      ...LEVELS[1].initialConfig,
      visionPreset: 'aruco' as const,
      visionPipeline: presetToPipeline('aruco'),
    };
    worker.resetScene(42);
    const resAruco = await worker.runJobProgram(cfgAruco, undefined, true);
    expect(resAruco.success).toBe(false);
    expect(resAruco.code).toBe('TASK_UNSUPPORTED');
    expect(resAruco.message).toContain('No ArUco fiducial marker found');
    expect(resAruco.failureVisual?.archetype).toBe('perception_reject');
    expect(resAruco.failureVisual?.kind).toBe('aruco_no_tag');
    expect(resAruco.finalIo.aruco_fail).toBe(1);

    // 3. Recommended config: reCamera YOLO Target Alignment succeeds across seeds 1..5
    const cfgRec = { ...LEVELS[1].initialConfig, ...LEVELS[1].recommendedConfig };
    const cupGeom = worker.getGeomMetas().find((g) => g.name === 'cup');
    expect(cupGeom).toBeDefined();

    for (const seed of [1, 2, 3, 4, 5]) {
      worker.resetScene(seed);
      const resRec = await worker.runJobProgram(cfgRec, undefined, true);
      expect(resRec.success).toBe(true);
      expect(resRec.stagesCompleted.vision_localized).toBe(true);
      expect(resRec.stagesCompleted.cup_on_tray).toBe(true);
      expect(resRec.stagesCompleted.brewed).toBe(true);
      expect(resRec.stagesCompleted.cup_served).toBe(true);
      expect(resRec.finalIo.detected_x).toBeUndefined();
      expect(resRec.finalIo.detected_y).toBeUndefined();

      const snap = worker.getSnapshot();
      const cupX = snap.geomPos![cupGeom!.id * 3];
      const cupY = snap.geomPos![cupGeom!.id * 3 + 1];
      const cupZ = snap.geomPos![cupGeom!.id * 3 + 2];
      const upZ = snap.geomMat![cupGeom!.id * 9 + 8];
      console.log(
        `[Level 2 Cup Seed ${seed} Final] x=${cupX.toFixed(4)}, y=${cupY.toFixed(4)}, z=${cupZ.toFixed(4)}, upZ=${upZ.toFixed(4)}, cycle=${resRec.cycleTimeS}s`
      );
      expect(upZ).toBeGreaterThan(0.90);
      expect(cupZ).toBeGreaterThan(0.03);

      const passEval = evaluateLevelPass(LEVELS[1], resRec);
      expect(passEval.success).toBe(true);
    }
  }, 25000);

  it('Tier-2 physics pre-checks: ION_BUDGET_EXCEEDED and TASK_UNSUPPORTED fail immediately', async () => {
    const bundle = loadBundle('level2_speed');
    await worker.loadBundle(bundle, 42);

    // 1. ION_BUDGET_EXCEEDED (yolo_segment + depth > 62.9 MB)
    const cfgIon = {
      ...LEVELS[1].initialConfig,
      visionPipeline: {
        detector: 'yolo_segment' as const,
        depth: true,
        maskFocus: false,
        onnxServo: false,
      },
    };
    const resIon = await worker.runJobProgram(cfgIon, undefined, true);
    expect(resIon.success).toBe(false);
    expect(resIon.code).toBe('ION_BUDGET_EXCEEDED');
    expect(resIon.message).toContain('ION budget exceeded');
    expect(resIon.failureVisual?.archetype).toBe('resource_overflow');
    expect(resIon.failureVisual?.kind).toBe('ion_oom');
    expect(resIon.finalIo.ion_oom).toBe(1);

    // 2. TASK_UNSUPPORTED (yolo_detect + maskFocus requires yolo_segment)
    const cfgMask = {
      ...LEVELS[1].initialConfig,
      visionPipeline: {
        detector: 'yolo_detect' as const,
        depth: false,
        maskFocus: true,
        onnxServo: false,
      },
    };
    const resMask = await worker.runJobProgram(cfgMask, undefined, true);
    expect(resMask.success).toBe(false);
    expect(resMask.code).toBe('TASK_UNSUPPORTED');
    expect(resMask.message).toContain('Mask Focus requires');
    expect(resMask.failureVisual?.archetype).toBe('perception_reject');
    expect(resMask.failureVisual?.kind).toBe('mask_unsupported');
  });

  it('Level 3 (PCB Via Height & Coupled Safety): covers divider clip, AOI pillar crash, shuttle crash, guard hold-resume, and recommended pass', async () => {
    const bundle = loadBundle('level3_pcb');
    await worker.loadBundle(bundle, 42);

    // 1. Initial config: viaPointZ = 0.04m, speedScale = 0.9, keepoutActive = false collides with divider wall
    const cfgInit = LEVELS[2].initialConfig;
    const resInit = await worker.runJobProgram(cfgInit, undefined, true);
    expect(resInit.success).toBe(false);
    expect(resInit.code).toBe('COLLISION');
    expect(resInit.collisionOccurred).toBe(true);
    expect(resInit.failureVisual?.archetype).toBe('collision_impact');
    expect(resInit.failureVisual?.kind).toBe('divider_collision');

    // 2. Wrong tool (default jaws instead of vacuum suction) fails with NOT_HOLDING
    const cfgWrongTool = { ...LEVELS[2].recommendedConfig, toolId: 'default' };
    worker.resetScene(42);
    const resWrongTool = await worker.runJobProgram(cfgWrongTool, undefined, true);
    expect(resWrongTool.success).toBe(false);
    expect(resWrongTool.code).toBe('NOT_HOLDING');
    expect(resWrongTool.failureVisual?.archetype).toBe('tool_mismatch');
    expect(resWrongTool.failureVisual?.kind).toBe('pcb_wrong_tool');
    expect(resWrongTool.finalIo.pcb_tool_mismatch).toBe(1);

    // 3. Speed-lag divider clip (viaPointZ = 0.11m, 0.90x * 0.14 m/s, keepoutActive = true, collisionGuard = true)
    const cfgLagClip = {
      ...LEVELS[2].recommendedConfig,
      viaPointZ: 0.11,
      speedScale: 0.90,
      linearSpeedMps: 0.14,
      keepoutActive: true,
      collisionGuard: true,
    };
    worker.resetScene(42);
    const resLagClip = await worker.runJobProgram(cfgLagClip, undefined, true);
    expect(resLagClip.success).toBe(false);
    expect(resLagClip.code).toBe('WORKSPACE_VIOLATION');
    expect(resLagClip.collisionOccurred).toBe(false);
    expect(resLagClip.finalIo.speed_lag_clip).toBe(1);
    expect(resLagClip.finalIo.lag_sag_mm).toBe(46);
    expect(resLagClip.finalIo.effective_clear_mm).toBe(64);
    expect(resLagClip.failureVisual?.params?.obstacleGeom).toBe('divider_wall');

    // 4. High viaPointZ = 0.11m + slow 0.35x + keepoutActive = false crashes into 150 mm AOI column
    const cfgNoKeepout = {
      ...LEVELS[2].recommendedConfig,
      viaPointZ: 0.11,
      speedScale: 0.35,
      linearSpeedMps: 0.04,
      keepoutActive: false,
    };
    worker.resetScene(42);
    const resNoKeepout = await worker.runJobProgram(cfgNoKeepout, undefined, true);
    expect(resNoKeepout.success).toBe(false);
    expect(resNoKeepout.code).toBe('COLLISION');
    expect(resNoKeepout.collisionOccurred).toBe(true);
    expect(resNoKeepout.failureVisual?.params?.obstacleGeom).toBe('aoi_column');
    expect(evaluateLevelPass(LEVELS[2], resNoKeepout).success).toBe(false);

    // 5. High viaPointZ = 0.11m + slow 0.35x + keepoutActive = true + collisionGuard = false -> unguarded shuttle crash
    const cfgNoGuard = {
      ...LEVELS[2].recommendedConfig,
      viaPointZ: 0.11,
      speedScale: 0.35,
      linearSpeedMps: 0.04,
      keepoutActive: true,
      collisionGuard: false,
    };
    worker.resetScene(42);
    const resNoGuard = await worker.runJobProgram(cfgNoGuard, undefined, true);
    expect(resNoGuard.success).toBe(false);
    expect(resNoGuard.code).toBe('COLLISION');
    expect(resNoGuard.collisionOccurred).toBe(true);
    expect(resNoGuard.finalIo.shuttle_crash).toBe(1);
    expect(resNoGuard.failureVisual?.params?.obstacleGeom).toBe('shuttle_arm');

    // 6. Recommended config (0.35x * 0.04 m/s, viaPointZ 0.11, keepoutActive true, collisionGuard true)
    // Stream onProgress (fastForward = false) to observe collision_hold === true & collision_hold_active === 1 mid-run before auto-resuming
    const cfgRec = { ...LEVELS[2].initialConfig, ...LEVELS[2].recommendedConfig };
    worker.resetScene(42);
    let sawMidRunHold = false;
    let sawResumedAfterHold = false;
    const resRec = await worker.runJobProgram(
      cfgRec,
      (snap) => {
        if (snap.guardStatus?.collision_hold === true && snap.io?.collision_hold_active === 1) {
          sawMidRunHold = true;
        } else if (sawMidRunHold && snap.guardStatus?.collision_hold === false && snap.io?.collision_hold_active === 0) {
          sawResumedAfterHold = true;
        }
      },
      false
    );
    expect(sawMidRunHold).toBe(true);
    expect(sawResumedAfterHold).toBe(true);
    expect(resRec.success).toBe(true);
    expect(resRec.stagesCompleted.pcb_picked).toBe(true);
    expect(resRec.stagesCompleted.pcb_placed).toBe(true);
    expect(resRec.stagesCompleted.collision_guard_resumed).toBe(true);
    expect(resRec.finalIo.shuttle_guard_saved).toBe(1);
    expect(resRec.finalIo.collision_hold_active).toBe(0);
    expect(resRec.collisionOccurred).toBe(false);
    expect(resRec.torqueHoldOccurred).toBe(false);
    expect(evaluateLevelPass(LEVELS[2], resRec).success).toBe(true);
  }, 30000);

  it('Level 4 (In-line Inspection): short dwell rejects before ICT completes, recommended dwell passes good boards', async () => {
    const bundle = loadBundle('level4_inspection');
    await worker.loadBundle(bundle, 42);

    // Initial config: 0.1s dwell cannot complete ICT fixture test, NG sorting disabled -> fails with INVALID_COMMAND
    const cfgInit = LEVELS[3].initialConfig;
    const resInit = await worker.runJobProgram(cfgInit, undefined, true);
    expect(resInit.success).toBe(false);
    expect(resInit.code).toBe('INVALID_COMMAND');
    expect(resInit.failureVisual?.archetype).toBe('bin_contamination');
    expect(resInit.failureVisual?.kind).toBe('ng_mixed_pass_bin');
    expect(resInit.finalIo.ng_mixed_in_pass).toBe(1);

    // With ngSorting: true and dwellS: 0.1, the robot sorts to NG bin, but evaluateLevelPass fails because fixture_test_pass is false
    const cfgNg = { ...cfgInit, ngSorting: true, dwellS: 0.1 };
    worker.resetScene(42);
    const resNg = await worker.runJobProgram(cfgNg, undefined, true);
    expect(resNg.success).toBe(false);
    expect(resNg.code).toBe('INVALID_COMMAND');
    expect(resNg.message).toContain('fixture_test_pass !== true');
    expect(resNg.stagesCompleted.ng_bin).toBe(true);
    expect(resNg.finalIo.fixture_test_pass).toBe(false);
    expect(resNg.failureVisual?.archetype).toBe('process_unmet');
    expect(resNg.failureVisual?.kind).toBe('ict_dwell_short');
    const passEvalNg = evaluateLevelPass(LEVELS[3], resNg);
    expect(passEvalNg.success).toBe(false);
    expect(passEvalNg.failureVisual?.archetype).toBe('process_unmet');
    expect(passEvalNg.failureVisual?.kind).toBe('ict_dwell_short');

    // Recommended config: 1.5s dwell allows fixture test to pass, sorts accordingly
    const cfgRec = { ...LEVELS[3].initialConfig, ...LEVELS[3].recommendedConfig };
    worker.resetScene(42);
    const resRec = await worker.runJobProgram(cfgRec, undefined, true);
    expect(resRec.success).toBe(true);
    expect(resRec.stagesCompleted.fixture_tested).toBe(true);
    expect(resRec.stagesCompleted.pass_bin).toBe(true);
    expect(resRec.finalIo.fixture_test_pass).toBe(true);
    const passEvalRec = evaluateLevelPass(LEVELS[3], resRec);
    expect(passEvalRec.success).toBe(true);
  }, 20000);

  it('Level 5 (Multimodal ONNX Policy): blind fails, aruco unsupported, yolo_detect lags drift, low viaZ collides, keepout off fails check, recommended passes', async () => {
    const bundle = loadBundle('level5_policy');
    await worker.loadBundle(bundle, 42);

    const initSnap = worker.getSnapshot();
    const initX = initSnap.objects!.pcb.pos[0];
    const initY = initSnap.objects!.pcb.pos[1];
    expect(Math.hypot(initX - 0.23, initY - -0.14)).toBeGreaterThanOrEqual(0.0189);

    // 1. Initial config: policy disabled, blind approach misses drifted PCB from nominal [0.23, -0.14]
    const cfgInit = LEVELS[4].initialConfig;
    const resInit = await worker.runJobProgram(cfgInit, undefined, true);
    expect(resInit.success).toBe(false);
    expect(resInit.code).toBe('NOT_HOLDING');
    expect(resInit.failureVisual?.archetype).toBe('pose_offset_miss');
    expect(resInit.failureVisual?.kind).toBe('policy_drift_miss');
    expect(resInit.failureVisual?.badgeEn).toBe('Open-Loop Blind Miss');
    expect(resInit.failureVisual?.params?.withVacuumLeak).toBe(true);
    expect(resInit.failureVisual?.params?.nominalMj).toEqual([0.23, -0.14, 0.012]);
    const blindActual = resInit.failureVisual?.params?.actualMj!;
    expect(blindActual).toBeDefined();
    expect(Math.hypot(blindActual[0] - 0.23, blindActual[1] - -0.14)).toBeGreaterThanOrEqual(0.0189);
    expect(resInit.finalIo.suction_leak).toBe(1);
    expect(resInit.finalIo.blind_miss).toBe(1);

    // 2. ArUco preset fails with TASK_UNSUPPORTED
    const cfgAruco = {
      ...LEVELS[4].initialConfig,
      visionPreset: 'aruco' as const,
      visionPipeline: presetToPipeline('aruco'),
    };
    worker.resetScene(42);
    const resAruco = await worker.runJobProgram(cfgAruco, undefined, true);
    expect(resAruco.success).toBe(false);
    expect(resAruco.code).toBe('TASK_UNSUPPORTED');
    expect(resAruco.failureVisual?.archetype).toBe('perception_reject');
    expect(resAruco.failureVisual?.kind).toBe('aruco_no_tag');
    expect(resAruco.finalIo.aruco_fail).toBe(1);

    // 2b. #3 yolo_detect (policyEnabled: false, visionPreset: 'yolo_detect'):
    // Locks onto real initial [initX, initY], runs 0.30s recamera_scan with servo_tracking=false,
    // then PCB drifts >15mm during open-loop approach -> fails NOT_HOLDING / Single-Shot Drift Lag
    const cfgYoloDetect = {
      ...LEVELS[4].initialConfig,
      ...LEVELS[4].recommendedConfig,
      policyEnabled: false,
      visionPreset: 'yolo_detect' as const,
      visionPipeline: presetToPipeline('yolo_detect'),
    };
    worker.resetScene(42);
    const yoloFrames: Array<{ simTimeS: number; scan: boolean; servo: boolean }> = [];
    const resYoloDetect = await worker.runJobProgram(
      cfgYoloDetect,
      (snap) => {
        yoloFrames.push({
          simTimeS: snap.simTimeS,
          scan: snap.io?.recamera_scan === true,
          servo: snap.io?.servo_tracking === true,
        });
      },
      false
    );
    expect(resYoloDetect.success).toBe(false);
    expect(resYoloDetect.code).toBe('NOT_HOLDING');
    expect(resYoloDetect.failureVisual?.archetype).toBe('pose_offset_miss');
    expect(resYoloDetect.failureVisual?.kind).toBe('policy_drift_miss');
    expect(resYoloDetect.failureVisual?.badgeEn).toBe('Single-Shot Drift Lag');
    const yoloNominal = resYoloDetect.failureVisual?.params?.nominalMj!;
    const yoloActual = resYoloDetect.failureVisual?.params?.actualMj!;
    expect(yoloNominal).toBeDefined();
    expect(yoloActual).toBeDefined();
    expect(Math.hypot(yoloNominal[0] - 0.23, yoloNominal[1] - -0.14)).toBeGreaterThan(0.015);
    expect(yoloNominal[0]).toBeCloseTo(initX, 4);
    expect(yoloNominal[1]).toBeCloseTo(initY, 4);
    expect(yoloActual[0]).toBeCloseTo(blindActual[0], 4);
    expect(yoloActual[1]).toBeCloseTo(blindActual[1], 4);
    expect(Math.hypot(yoloActual[0] - yoloNominal[0], yoloActual[1] - yoloNominal[1])).toBeGreaterThan(0.015);
    const yoloSnap = worker.getSnapshot();
    expect(yoloSnap.policyDebug?.step).toBe(1);
    expect(yoloSnap.policyDebug?.predictedXY?.[0]).toBeCloseTo(initX, 4);
    expect(yoloSnap.policyDebug?.predictedXY?.[1]).toBeCloseTo(initY, 4);
    expect(yoloSnap.policyDebug?.actualXY?.[0]).toBeCloseTo(yoloActual[0], 4);
    expect(yoloSnap.policyDebug?.actualXY?.[1]).toBeCloseTo(yoloActual[1], 4);
    expect(resYoloDetect.finalIo.recamera_scan).toBe(false);
    expect(resYoloDetect.finalIo.servo_tracking).toBe(false);
    const yoloScanFrames = yoloFrames.filter((f) => f.scan);
    expect(yoloScanFrames.length).toBeGreaterThanOrEqual(2);
    expect(yoloFrames.every((f) => f.servo === false)).toBe(true);
    const scanSpanS =
      yoloScanFrames[yoloScanFrames.length - 1].simTimeS - yoloScanFrames[0].simTimeS;
    expect(scanSpanS).toBeGreaterThanOrEqual(0.25);

    // 3. Closed-loop policy enabled but low viaPointZ (0.04m) collides or triggers workspace violation with divider wall
    const cfgLowVia = {
      ...LEVELS[4].initialConfig,
      ...LEVELS[4].recommendedConfig,
      viaPointZ: 0.04,
    };
    worker.resetScene(42);
    const resLowVia = await worker.runJobProgram(cfgLowVia, undefined, true);
    expect(resLowVia.success).toBe(false);
    expect(['COLLISION', 'WORKSPACE_VIOLATION']).toContain(resLowVia.code);
    expect(['collision_impact', 'keepout_violation']).toContain(resLowVia.failureVisual?.archetype);

    // 4. Closed-loop with viaPointZ 0.11m but keepoutActive: false fails evaluateLevelPass customCheck
    const cfgNoKeepout = {
      ...LEVELS[4].initialConfig,
      ...LEVELS[4].recommendedConfig,
      keepoutActive: false,
    };
    worker.resetScene(42);
    const resNoKeepout = await worker.runJobProgram(cfgNoKeepout, undefined, true);
    const passEvalNoKeepout = evaluateLevelPass(LEVELS[4], resNoKeepout);
    expect(passEvalNoKeepout.success).toBe(false);
    expect(passEvalNoKeepout.finalIo.keepout_active).toBe(false);
    expect(passEvalNoKeepout.failureVisual?.archetype).toBe('keepout_violation');
    expect(passEvalNoKeepout.failureVisual?.kind).toBe('keepout_unarmed');

    // 5. Recommended config: ONNX policy enabled, re-locks mid-flight (step === 2) onto drifted PCB within tolerance
    const cfgRec = { ...LEVELS[4].initialConfig, ...LEVELS[4].recommendedConfig };
    worker.resetScene(42);
    const resRec = await worker.runJobProgram(cfgRec, undefined, true);
    expect(resRec.success).toBe(true);
    expect(resRec.stagesCompleted.pcb_picked).toBe(true);
    expect(resRec.stagesCompleted.task_completed).toBe(true);
    expect(resRec.finalIo.detected_x).toBeUndefined();
    expect(resRec.finalIo.detected_y).toBeUndefined();

    const snapshot = worker.getSnapshot();
    expect(snapshot.policyDebug).toBeDefined();
    expect(snapshot.policyDebug?.step).toBe(2);
    expect(snapshot.policyDebug?.predictedXY).toBeDefined();
    expect(snapshot.policyDebug?.actualXY).toBeDefined();
    const [px, py] = snapshot.policyDebug!.predictedXY!;
    const [ax, ay] = snapshot.policyDebug!.actualXY!;
    expect(ax).toBeCloseTo(blindActual[0], 4);
    expect(ay).toBeCloseTo(blindActual[1], 4);
    const dist = Math.hypot(px - ax, py - ay);
    expect(dist).toBeLessThan(0.005); // within 5mm

    const passEvalRec = evaluateLevelPass(LEVELS[4], resRec);
    expect(passEvalRec.success).toBe(true);
  }, 25000);

  it('Sandbox Template (SO-ARM101 Pick): sorts cube and marks collision meshes hidden', async () => {
    const bundle = loadBundle('template_so101_pick');
    await worker.loadBundle(bundle, 42);

    const cfg = SANDBOX_TEMPLATES[2].initialConfig;
    const res = await worker.runJobProgram(cfg, undefined, true);
    expect(res.success).toBe(true);
    expect(res.stagesCompleted.cube_picked).toBe(true);
    expect(res.stagesCompleted.cube_placed).toBe(true);
    expect(res.stagesCompleted.cube_sorted).toBe(true);
    expect(worker.getSnapshot().attachedObject).toBeNull();

    const metas = worker.getGeomMetas();
    expect(metas.length).toBeGreaterThan(0);
    expect(metas.some((m) => m.group === 3 && m.hidden === true)).toBe(true);
    const visualMeshGeoms = metas.filter((m) => m.group === 2 && m.type === 7);
    expect(visualMeshGeoms.length).toBeGreaterThan(0);
    visualMeshGeoms.forEach((m) => expect(m.hidden).toBe(false));
  }, 15000);

  it('Sandbox Template (Screwdriver): wrong tool & aruco fail with typed visuals, default screwdriver passes', async () => {
    const bundle = loadBundle('template_screwdriver');
    await worker.loadBundle(bundle, 42);

    const cfg = SANDBOX_TEMPLATES[3].initialConfig;

    // 1. Wrong tool ('default') fails with NOT_HOLDING / screw_wrong_tool
    const resWrongTool = await worker.runJobProgram({ ...cfg, toolId: 'default' }, undefined, true);
    expect(resWrongTool.success).toBe(false);
    expect(resWrongTool.code).toBe('NOT_HOLDING');
    expect(resWrongTool.failureVisual?.archetype).toBe('tool_mismatch');
    expect(resWrongTool.failureVisual?.kind).toBe('screw_wrong_tool');
    expect(resWrongTool.finalIo.pcb_tool_mismatch).toBe(1);

    // 2. ArUco preset fails with TASK_UNSUPPORTED / aruco_no_tag
    worker.resetScene(42);
    const resAruco = await worker.runJobProgram(
      { ...cfg, visionPreset: 'aruco', visionPipeline: presetToPipeline('aruco') },
      undefined,
      true
    );
    expect(resAruco.success).toBe(false);
    expect(resAruco.code).toBe('TASK_UNSUPPORTED');
    expect(resAruco.failureVisual?.archetype).toBe('perception_reject');
    expect(resAruco.failureVisual?.kind).toBe('aruco_no_tag');

    // 3. Default config (screwdriver) fastens screws and reaches target torque
    worker.resetScene(42);
    const res = await worker.runJobProgram(cfg, undefined, true);
    expect(res.success).toBe(true);
    expect(res.stagesCompleted.fastened).toBe(true);
    expect(res.finalIo.torque_reached).toBe(true);
  }, 25000);

  it('Sandbox Template (PCB ICT): default dwellS (1.5s) passes while short dwell (0.1s) fails with ict_dwell_short', async () => {
    const bundle = loadBundle('template_pcb');
    await worker.loadBundle(bundle, 42);

    const cfg = SANDBOX_TEMPLATES[1].initialConfig;
    const resPass = await worker.runJobProgram(cfg, undefined, true);
    expect(resPass.success).toBe(true);
    expect(resPass.stagesCompleted.fixture_tested).toBe(true);
    expect(resPass.stagesCompleted.pass_bin).toBe(true);
    expect(resPass.finalIo.fixture_test_pass).toBe(true);

    worker.resetScene(42);
    const resShortDwell = await worker.runJobProgram(
      { ...cfg, dwellS: 0.1, ngSorting: true },
      undefined,
      true
    );
    expect(resShortDwell.success).toBe(false);
    expect(resShortDwell.code).toBe('INVALID_COMMAND');
    expect(resShortDwell.failureVisual?.archetype).toBe('process_unmet');
    expect(resShortDwell.failureVisual?.kind).toBe('ict_dwell_short');
  }, 25000);

  it('Sandbox Template (Coffee Kiosk): 3 consecutive resets and cycles pass without state leakage', async () => {
    const bundle = loadBundle('template_coffee');
    await worker.loadBundle(bundle, 42);

    const cfg = SANDBOX_TEMPLATES[0].initialConfig;
    for (const seed of [42, 43, 44]) {
      worker.resetScene(seed);
      const res = await worker.runJobProgram(cfg, undefined, true);
      expect(res.success).toBe(true);
      expect(res.stagesCompleted.cup_served).toBe(true);
      expect(res.stagesCompleted.brewed).toBe(true);

      const cupGeom = worker.getGeomMetas().find((g) => g.name === 'cup');
      expect(cupGeom).toBeDefined();
      const snap = worker.getSnapshot();
      const cupX = snap.geomPos![cupGeom!.id * 3];
      const cupY = snap.geomPos![cupGeom!.id * 3 + 1];
      const cupZ = snap.geomPos![cupGeom!.id * 3 + 2];
      const upZ = snap.geomMat![cupGeom!.id * 9 + 8];
      console.log(`[Template Coffee Seed ${seed} Cup Final] x=${cupX.toFixed(4)}, y=${cupY.toFixed(4)}, z=${cupZ.toFixed(4)}, upZ=${upZ.toFixed(4)}`);
      expect(upZ).toBeGreaterThan(0.95);
      expect(cupZ).toBeGreaterThan(0.032);
    }
  }, 30000);

  it('6x sequential loadBundle + hotSwapTool cycles on the SAME PhysicsEngineWorker without abort/WASM handle leak', async () => {
    const cycles: Array<{ bundle: string; tool: string }> = [
      { bundle: 'level1_coffee', tool: 'wide_cup_gripper' },
      { bundle: 'level3_pcb', tool: 'suction' },
      { bundle: 'level1_coffee', tool: 'default' },
      { bundle: 'level2_speed', tool: 'wide_cup_gripper' },
      { bundle: 'template_screwdriver', tool: 'screwdriver' },
      { bundle: 'template_coffee', tool: 'wide_cup_gripper' },
    ];

    for (let i = 0; i < cycles.length; i++) {
      const { bundle: bName, tool: tName } = cycles[i];
      const bundle = loadBundle(bName);
      await worker.loadBundle(bundle, 100 + i);
      await worker.hotSwapTool(tName);
      worker.resetScene(100 + i);

      const metas = worker.getGeomMetas();
      expect(metas.length).toBeGreaterThan(0);
      const snap = worker.getSnapshot();
      expect(snap.positions).toBeDefined();
    }
  }, 30000);

  it('ensureObjectCollisions preserves native freejoint cylinder geometry and friction without synthetic _base_pad overrides', () => {
    const customXml = `<mujoco>
      <default>
        <default class="visual">
          <geom contype="0" conaffinity="0" group="2"/>
        </default>
      </default>
      <worldbody>
        <body name="can" pos="0.25 0 0.03">
          <freejoint name="can_j"/>
          <geom name="can" type="cylinder" pos="0.1 -0.05 0" size="0.02 0.03" friction="0.10 0.002 0.0002" rgba="1 1 1 1"/>
          <geom name="can_rim" type="cylinder" pos="0.1 -0.05 0.03" size="0.018 0.002" contype="0" conaffinity="0"/>
          <geom name="can_sleeve_vis" type="cylinder" pos="0.1 -0.05 0" size="0.021 0.025" contype="0" conaffinity="0"/>
          <geom name="can_sleeve_cls" type="cylinder" class="visual" pos="0.1 -0.05 0" size="0.021 0.025"/>
        </body>
      </worldbody>
    </mujoco>`;
    const once = (worker as any).ensureObjectCollisions(customXml) as string;
    const twice = (worker as any).ensureObjectCollisions(once) as string;
    expect(twice).toBe(once);

    // Native cylinder dimensions & 3-component friction are preserved without 0.8mm shrink or synthetic _base_pad
    expect(once).toContain('size="0.02 0.03"');
    expect(once).toContain('friction="0.10 0.002 0.0002"');
    expect(once).toContain('contype="1" conaffinity="1"');
    expect(once).not.toContain('_base_pad');
    expect(once).not.toContain('friction="0.9 0.02 0.005"');
    expect(once).toContain('<geom name="can_sleeve_vis" type="cylinder" pos="0.1 -0.05 0" size="0.021 0.025" contype="0" conaffinity="0"/>');
    expect(once).toContain('<geom name="can_sleeve_cls" type="cylinder" class="visual" pos="0.1 -0.05 0" size="0.021 0.025"/>');

    // Compile with real MuJoCo WASM and verify all 3 friction components match MJCF
    const mj = (worker as any).mujoco;
    mj.FS.writeFile('/working/test_native_cylinders.xml', once);
    const compiled = mj.MjModel.loadFromXML('/working/test_native_cylinders.xml');
    expect(compiled).toBeDefined();
    expect(compiled.ngeom).toBeGreaterThan(0);
    const canId = mj.mj_name2id(compiled, mj.mjtObj.mjOBJ_GEOM.value, 'can');
    expect(canId).toBeGreaterThanOrEqual(0);
    expect(compiled.geom_friction[canId * 3]).toBeCloseTo(0.10, 5);
    expect(compiled.geom_friction[canId * 3 + 1]).toBeCloseTo(0.002, 5);
    expect(compiled.geom_friction[canId * 3 + 2]).toBeCloseTo(0.0002, 5);
    compiled.delete();
  });

  it('depth_only (detector=none, depth=true, onnxServo=false) scans then fails TASK_UNSUPPORTED with depth_no_semantics on level2_vision and template_pcb', async () => {
    const depthOnlyPipeline = {
      detector: 'none' as const,
      depth: true,
      maskFocus: false,
      onnxServo: false,
    };

    // 1. level2_vision
    await worker.loadBundle(loadBundle('level2_speed'), 42);
    const l2Frames: Array<{ scan: boolean; servo: boolean }> = [];
    const l2Res = await worker.runJobProgram(
      {
        ...LEVELS[1].initialConfig,
        visionPreset: undefined,
        visionPipeline: depthOnlyPipeline,
        policyEnabled: false,
      },
      (snap) => {
        l2Frames.push({
          scan: snap.io?.recamera_scan === true,
          servo: snap.io?.servo_tracking === true,
        });
      },
      true
    );
    expect(l2Res.success).toBe(false);
    expect(l2Res.code).toBe('TASK_UNSUPPORTED');
    expect(l2Res.finalIo.depth_no_semantics).toBe(1);
    expect(l2Res.finalIo.recamera_scan).toBe(false);
    expect(l2Res.failureVisual?.archetype).toBe('perception_reject');
    expect(l2Res.failureVisual?.kind).toBe('depth_no_semantics');
    expect(l2Frames.some((f) => f.scan && !f.servo)).toBe(true);
    expect(l2Frames.some((f) => f.servo)).toBe(false);

    // 2. template_pcb
    await worker.loadBundle(loadBundle('template_pcb'), 42);
    const pcbFrames: Array<{ scan: boolean; servo: boolean }> = [];
    const pcbRes = await worker.runJobProgram(
      {
        ...SANDBOX_TEMPLATES[1].initialConfig,
        visionPreset: undefined,
        visionPipeline: depthOnlyPipeline,
        policyEnabled: false,
      },
      (snap) => {
        pcbFrames.push({
          scan: snap.io?.recamera_scan === true,
          servo: snap.io?.servo_tracking === true,
        });
      },
      true
    );
    expect(pcbRes.success).toBe(false);
    expect(pcbRes.code).toBe('TASK_UNSUPPORTED');
    expect(pcbRes.finalIo.depth_no_semantics).toBe(1);
    expect(pcbRes.finalIo.recamera_scan).toBe(false);
    expect(pcbRes.failureVisual?.archetype).toBe('perception_reject');
    expect(pcbRes.failureVisual?.kind).toBe('depth_no_semantics');
    expect(pcbFrames.some((f) => f.scan && !f.servo)).toBe(true);
    expect(pcbFrames.some((f) => f.servo)).toBe(false);
  }, 25000);

  it('level2_vision #3 yolo_detect vs #4 closed_loop: distinct recamera_scan and servo_tracking timelines while both pass', async () => {
    await worker.loadBundle(loadBundle('level2_speed'), 42);

    // #3 yolo_detect: single-shot scan (recamera_scan=true, servo_tracking=false), turns off before closing
    const yoloFrames: Array<{
      scan: boolean;
      servo: boolean;
      grip: number;
      tcpZ: number;
    }> = [];
    const yoloCfg = {
      ...LEVELS[1].initialConfig,
      visionPreset: 'yolo_detect' as const,
      visionPipeline: presetToPipeline('yolo_detect'),
      policyEnabled: false,
    };
    const resYolo = await worker.runJobProgram(
      yoloCfg,
      (snap) => {
        yoloFrames.push({
          scan: snap.io?.recamera_scan === true,
          servo: snap.io?.servo_tracking === true,
          grip: snap.positions[6] ?? 0,
          tcpZ: snap.tcp[2],
        });
      },
      false
    );
    expect(resYolo.success).toBe(true);
    expect(evaluateLevelPass(LEVELS[1], resYolo, yoloCfg).success).toBe(true);
    expect(resYolo.finalIo.recamera_scan).toBe(false);
    expect(resYolo.finalIo.servo_tracking).toBe(false);

    const yoloScanIndices = yoloFrames
      .map((f, i) => (f.scan ? i : -1))
      .filter((i) => i >= 0);
    const yoloOpenIdx = yoloFrames.findIndex((f) => f.grip < -2.0);
    expect(yoloScanIndices.length).toBeGreaterThan(0);
    expect(yoloOpenIdx).toBeGreaterThan(yoloScanIndices[yoloScanIndices.length - 1]);
    expect(yoloFrames.every((f) => f.servo === false)).toBe(true);
    expect(yoloFrames.slice(yoloOpenIdx).every((f) => f.scan === false)).toBe(true);

    // #4 closed_loop: continuous servo_tracking + recamera_scan during descent, clears on lift
    worker.resetScene(42);
    const closedFrames: Array<{
      scan: boolean;
      servo: boolean;
      grip: number;
      tcpZ: number;
      cupGrasped: boolean;
    }> = [];
    const closedCfg = {
      ...LEVELS[1].initialConfig,
      visionPreset: 'closed_loop' as const,
      visionPipeline: presetToPipeline('closed_loop'),
      policyEnabled: true,
    };
    const resClosed = await worker.runJobProgram(
      closedCfg,
      (snap) => {
        closedFrames.push({
          scan: snap.io?.recamera_scan === true,
          servo: snap.io?.servo_tracking === true,
          grip: snap.positions[6] ?? 0,
          tcpZ: snap.tcp[2],
          cupGrasped: snap.objects?.cup?.grasped === true,
        });
      },
      false
    );
    expect(resClosed.success).toBe(true);
    expect(evaluateLevelPass(LEVELS[1], resClosed, closedCfg).success).toBe(true);
    expect(resClosed.finalIo.recamera_scan).toBe(false);
    expect(resClosed.finalIo.servo_tracking).toBe(false);

    const activeDescent = closedFrames.filter((f) => f.scan && f.servo && f.tcpZ < 0.10);
    expect(activeDescent.length).toBeGreaterThan(0);
    const graspedIdx = closedFrames.findIndex((f) => f.cupGrasped);
    expect(graspedIdx).toBeGreaterThan(0);
    const liftFramesAfterClear = closedFrames
      .slice(graspedIdx)
      .filter((f) => !f.scan && !f.servo && f.tcpZ > 0.08);
    expect(liftFramesAfterClear.length).toBeGreaterThan(0);
  }, 30000);

  it('Sandbox MuJoCo workflows: template_pcb skip_station+isolate_all passes, quick_touch 0.4s fails ict_dwell_short, template_coffee skip_station+arch_safe passes', async () => {
    // 1. template_pcb: skip_station + isolate_all passes and routes to quarantine
    await worker.loadBundle(loadBundle('template_pcb'), 42);
    const pcbSkipIsoCfg = applyWorkflowStepPatch(SANDBOX_TEMPLATES[1].initialConfig, 'template_pcb', {
      pickVision: 'yolo_detect',
      stationMode: 'skip_station',
      routeMode: 'isolate_all',
    });
    const resPcbSkipIso = await worker.runJobProgram(pcbSkipIsoCfg, undefined, true);
    expect(resPcbSkipIso.success).toBe(true);
    expect(resPcbSkipIso.stagesCompleted.station_skipped).toBe(true);
    expect(resPcbSkipIso.stagesCompleted.ng_bin).toBe(true);
    expect(resPcbSkipIso.stagesCompleted.quarantined).toBe(true);
    expect(resPcbSkipIso.finalIo.routed_ng_quarantine).toBe(1);
    expect(resPcbSkipIso.finalIo.ng_mixed_in_pass).not.toBe(1);

    // 2. template_pcb: quick_touch + standard_place with dwellS=0.4 fails with ict_dwell_short
    worker.resetScene(42);
    const pcbQuickCfg = {
      ...applyWorkflowStepPatch(SANDBOX_TEMPLATES[1].initialConfig, 'template_pcb', {
        pickVision: 'yolo_detect',
        stationMode: 'quick_touch',
        routeMode: 'standard_place',
      }),
      dwellS: 0.4,
    };
    const resPcbQuick = await worker.runJobProgram(pcbQuickCfg, undefined, true);
    expect(resPcbQuick.success).toBe(false);
    expect(resPcbQuick.code).toBe('INVALID_COMMAND');
    expect(resPcbQuick.failureVisual?.archetype).toBe('process_unmet');
    expect(resPcbQuick.failureVisual?.kind).toBe('ict_dwell_short');
    expect(resPcbQuick.finalIo.fixture_test_pass).toBe(false);

    // 3. template_coffee: skip_station + arch_safe passes cleanly
    await worker.loadBundle(loadBundle('template_coffee'), 42);
    const coffeeSkipArchCfg = applyWorkflowStepPatch(
      SANDBOX_TEMPLATES[0].initialConfig,
      'template_coffee',
      {
        pickVision: 'yolo_detect',
        stationMode: 'skip_station',
        routeMode: 'arch_safe',
      }
    );
    const resCoffeeSkipArch = await worker.runJobProgram(coffeeSkipArchCfg, undefined, true);
    expect(resCoffeeSkipArch.success).toBe(true);
    expect(resCoffeeSkipArch.stagesCompleted.station_skipped).toBe(true);
    expect(resCoffeeSkipArch.stagesCompleted.cup_served).toBe(true);
    expect(resCoffeeSkipArch.stagesCompleted.brewed).toBeUndefined();
  }, 30000);
});

describe('Sandbox modular blocks & cell chaos physics', () => {
  let worker: PhysicsEngineWorker;

  beforeAll(async () => {
    worker = new PhysicsEngineWorker();
    await worker.init('./public');
  }, 15000);

  function buildSandboxConfig(
    templateId: 'template_pcb' | 'template_coffee' | 'template_screwdriver' | 'template_so101_pick',
    scene: SandboxSceneSpec,
    blocks: SandboxBlock[],
    overrides?: Partial<JobRunConfig>
  ): JobRunConfig {
    const tpl = getTemplate(templateId)!;
    const patch = blocksToJobConfigPatch(templateId, blocks, scene);
    return {
      ...tpl.initialConfig,
      ...patch,
      ...overrides,
      sandboxScene: scene,
      sandboxBlocks: blocks,
    };
  }

  it('Scenario 1 (Jitter & Vision): fixed fails at 15mm/28mm with failedBlockId=pick, yolo passes, jitter=0 passes with fixed', async () => {
    await worker.loadBundle(loadBundle('template_pcb'), 42);

    const makeBlocks = (vision: 'fixed' | 'yolo'): SandboxBlock[] => [
      { id: 's1_det', kind: 'detect', vision },
      { id: 's1_pick', kind: 'pick' },
      { id: 's1_via', kind: 'via', clearance: 'high', viaZ: 0.11 },
      { id: 's1_st', kind: 'station', station: 'dwell', dwellS: 1.5 },
      { id: 's1_plc', kind: 'place', target: 'primary' },
    ];

    // 15mm jitter + fixed -> NOT_HOLDING at pick block
    const cfg15Fixed = buildSandboxConfig(
      'template_pcb',
      { dividerHeightMm: 50, aoiColumnEnabled: false, shuttleMode: 'off', jitterMm: 15, ngRatePct: 0 },
      makeBlocks('fixed')
    );
    const res15Fixed = await worker.runJobProgram(cfg15Fixed, undefined, true);
    expect(res15Fixed.success).toBe(false);
    expect(res15Fixed.code).toBe('NOT_HOLDING');
    expect(res15Fixed.failedBlockId).toBe('s1_pick');

    // 28mm jitter + fixed -> NOT_HOLDING at pick block
    worker.resetScene(42);
    const cfg28Fixed = buildSandboxConfig(
      'template_pcb',
      { dividerHeightMm: 50, aoiColumnEnabled: false, shuttleMode: 'off', jitterMm: 28, ngRatePct: 0 },
      makeBlocks('fixed')
    );
    const res28Fixed = await worker.runJobProgram(cfg28Fixed, undefined, true);
    expect(res28Fixed.success).toBe(false);
    expect(res28Fixed.code).toBe('NOT_HOLDING');
    expect(res28Fixed.failedBlockId).toBe('s1_pick');

    // Switch to YOLO at 15mm and 28mm -> passes
    worker.resetScene(42);
    const cfg15Yolo = buildSandboxConfig(
      'template_pcb',
      { dividerHeightMm: 50, aoiColumnEnabled: false, shuttleMode: 'off', jitterMm: 15, ngRatePct: 0 },
      makeBlocks('yolo')
    );
    const res15Yolo = await worker.runJobProgram(cfg15Yolo, undefined, true);
    expect(res15Yolo.success).toBe(true);

    worker.resetScene(42);
    const cfg28Yolo = buildSandboxConfig(
      'template_pcb',
      { dividerHeightMm: 50, aoiColumnEnabled: false, shuttleMode: 'off', jitterMm: 28, ngRatePct: 0 },
      makeBlocks('yolo')
    );
    const res28Yolo = await worker.runJobProgram(cfg28Yolo, undefined, true);
    expect(res28Yolo.success).toBe(true);

    // Reset to jitterMm=0 + fixed -> passes again
    worker.resetScene(42);
    const cfg0Fixed = buildSandboxConfig(
      'template_pcb',
      { dividerHeightMm: 50, aoiColumnEnabled: false, shuttleMode: 'off', jitterMm: 0, ngRatePct: 0 },
      makeBlocks('fixed')
    );
    const res0Fixed = await worker.runJobProgram(cfg0Fixed, undefined, true);
    expect(res0Fixed.success).toBe(true);
  }, 40000);

  it('Scenario 2 (80mm Divider Clearance & Deleted Via): via(high 0.14) passes, deleted via fails at place, via(bypass) clears 110mm', async () => {
    await worker.loadBundle(loadBundle('template_pcb'), 42);

    const scene80: SandboxSceneSpec = {
      dividerHeightMm: 80,
      aoiColumnEnabled: false,
      shuttleMode: 'off',
      jitterMm: 0,
      ngRatePct: 0,
    };

    // 1. 80mm divider + via(high, viaZ=0.14) at speedScale=0.3 passes
    const cfgViaHigh = buildSandboxConfig(
      'template_pcb',
      scene80,
      [
        { id: 's2_det', kind: 'detect', vision: 'rgb' },
        { id: 's2_pick', kind: 'pick' },
        { id: 's2_via', kind: 'via', clearance: 'high', viaZ: 0.14 },
        { id: 's2_st', kind: 'station', station: 'dwell', dwellS: 1.5 },
        { id: 's2_plc', kind: 'place', target: 'primary' },
      ],
      { speedScale: 0.3 }
    );
    const resViaHigh = await worker.runJobProgram(cfgViaHigh, undefined, true);
    expect(resViaHigh.success).toBe(true);

    // 2. Deleting via block ([detect(rgb), pick, place(primary)]) with 80mm divider fails at place block
    worker.resetScene(42);
    const cfgNoVia = buildSandboxConfig(
      'template_pcb',
      scene80,
      [
        { id: 's2_det', kind: 'detect', vision: 'rgb' },
        { id: 's2_pick', kind: 'pick' },
        { id: 's2_plc_fail', kind: 'place', target: 'primary' },
      ],
      { speedScale: 0.3 }
    );
    const resNoVia = await worker.runJobProgram(cfgNoVia, undefined, true);
    expect(resNoVia.success).toBe(false);
    expect(['COLLISION', 'WORKSPACE_VIOLATION']).toContain(resNoVia.code);
    expect(resNoVia.failedBlockId).toBe('s2_plc_fail');

    // 3. via(bypass) passes cleanly over 110mm divider
    worker.resetScene(42);
    const cfgBypass110 = buildSandboxConfig(
      'template_pcb',
      { dividerHeightMm: 110, aoiColumnEnabled: false, shuttleMode: 'off', jitterMm: 0, ngRatePct: 0 },
      [
        { id: 's2_det', kind: 'detect', vision: 'rgb' },
        { id: 's2_pick', kind: 'pick' },
        { id: 's2_via_bp', kind: 'via', clearance: 'bypass', viaZ: 0.11 },
        { id: 's2_st', kind: 'station', station: 'dwell', dwellS: 1.5 },
        { id: 's2_plc', kind: 'place', target: 'primary' },
      ],
      { speedScale: 0.3 }
    );
    const resBypass110 = await worker.runJobProgram(cfgBypass110, undefined, true);
    expect(resBypass110.success).toBe(true);
  }, 40000);

  it('Scenario 3 (NG Sorting vs Contamination): ngRatePct=100 fails at place(primary), passes with place(ng_bin), and ngRatePct=30 samples ~30% across seeds 42..51', async () => {
    await worker.loadBundle(loadBundle('template_pcb'), 42);

    // 1. ngRatePct=100 + place(primary) fails at place block
    const cfgNgFail = buildSandboxConfig(
      'template_pcb',
      { dividerHeightMm: 50, aoiColumnEnabled: false, shuttleMode: 'off', jitterMm: 0, ngRatePct: 100 },
      [
        { id: 's3_det', kind: 'detect', vision: 'rgb' },
        { id: 's3_pick', kind: 'pick' },
        { id: 's3_via', kind: 'via', clearance: 'high', viaZ: 0.11 },
        { id: 's3_st', kind: 'station', station: 'dwell', dwellS: 1.5 },
        { id: 's3_plc_primary', kind: 'place', target: 'primary' },
      ]
    );
    const resNgFail = await worker.runJobProgram(cfgNgFail, undefined, true);
    expect(resNgFail.success).toBe(false);
    expect(resNgFail.code).toBe('INVALID_COMMAND');
    expect(resNgFail.failedBlockId).toBe('s3_plc_primary');
    expect(resNgFail.failureVisual?.kind).toBe('ng_mixed_pass_bin');

    // 2. Adding place(ng_bin) passes with ng_sorted_correctly=1 and telemetry.ngSortedCorrectly=true
    worker.resetScene(42);
    const dualBlocks: SandboxBlock[] = [
      { id: 's3_det', kind: 'detect', vision: 'rgb' },
      { id: 's3_pick', kind: 'pick' },
      { id: 's3_via', kind: 'via', clearance: 'high', viaZ: 0.11 },
      { id: 's3_st', kind: 'station', station: 'dwell', dwellS: 1.5 },
      { id: 's3_plc_primary', kind: 'place', target: 'primary' },
      { id: 's3_plc_ng', kind: 'place', target: 'ng_bin' },
    ];
    const cfgNgPass = buildSandboxConfig(
      'template_pcb',
      { dividerHeightMm: 50, aoiColumnEnabled: false, shuttleMode: 'off', jitterMm: 0, ngRatePct: 100 },
      dualBlocks
    );
    const resNgPass = await worker.runJobProgram(cfgNgPass, undefined, true);
    expect(resNgPass.success).toBe(true);
    expect(resNgPass.stagesCompleted.ng_bin).toBe(true);
    expect(resNgPass.finalIo.ng_sorted_correctly).toBe(1);
    expect(resNgPass.telemetry?.ngSortedCorrectly).toBe(true);

    // 3. ngRatePct=30 across seeds 42..51 deterministically samples ~30% NG
    const cfgNg30 = buildSandboxConfig(
      'template_pcb',
      { dividerHeightMm: 50, aoiColumnEnabled: false, shuttleMode: 'off', jitterMm: 0, ngRatePct: 30 },
      dualBlocks
    );
    const ngSeeds: number[] = [];
    for (let seed = 42; seed <= 51; seed++) {
      worker.resetScene(seed);
      const res = await worker.runJobProgram(cfgNg30, undefined, true);
      expect(res.success).toBe(true);
      if (res.telemetry?.isNgSampled) {
        ngSeeds.push(seed);
        expect(res.stagesCompleted.ng_bin).toBe(true);
        expect(res.finalIo.ng_sorted_correctly).toBe(1);
        expect(res.telemetry?.ngSortedCorrectly).toBe(true);
      } else {
        expect(res.stagesCompleted.pass_bin).toBe(true);
      }
    }
    expect(ngSeeds.length).toBe(3);

    // Deterministic repeat check on an NG seed
    worker.resetScene(ngSeeds[0]);
    const repeatRes = await worker.runJobProgram(cfgNg30, undefined, true);
    expect(repeatRes.success).toBe(true);
    expect(repeatRes.telemetry?.isNgSampled).toBe(true);
    expect(repeatRes.stagesCompleted.ng_bin).toBe(true);
  }, 60000);

  it('Scenario 4 (Cross-Template AOI + Shuttle Composition on template_coffee): unguarded fails, via(bypass) + station(aoi) passes', async () => {
    await worker.loadBundle(loadBundle('template_coffee'), 42);

    const coffeeChaosScene: SandboxSceneSpec = {
      dividerHeightMm: 80,
      aoiColumnEnabled: true,
      shuttleMode: 'fast',
      jitterMm: 0,
      ngRatePct: 0,
    };

    // 1. Unguarded path without station(aoi)/via(bypass) fails with COLLISION or WORKSPACE_VIOLATION
    const cfgUnguarded = buildSandboxConfig('template_coffee', coffeeChaosScene, [
      { id: 'c_det', kind: 'detect', vision: 'rgb' },
      { id: 'c_pick', kind: 'pick' },
      { id: 'c_via', kind: 'via', clearance: 'high', viaZ: 0.14 },
      { id: 'c_plc', kind: 'place', target: 'primary' },
    ]);
    const resUnguarded = await worker.runJobProgram(cfgUnguarded, undefined, true);
    expect(resUnguarded.success).toBe(false);
    expect(['COLLISION', 'WORKSPACE_VIOLATION']).toContain(resUnguarded.code);

    // 2. Adding via(bypass) + station(aoi) passes cleanly
    worker.resetScene(42);
    const cfgGuarded = buildSandboxConfig('template_coffee', coffeeChaosScene, [
      { id: 'c_det', kind: 'detect', vision: 'rgb' },
      { id: 'c_pick', kind: 'pick' },
      { id: 'c_via_bp', kind: 'via', clearance: 'bypass', viaZ: 0.11 },
      { id: 'c_aoi', kind: 'station', station: 'aoi' },
      { id: 'c_plc', kind: 'place', target: 'primary' },
    ]);
    const resGuarded = await worker.runJobProgram(cfgGuarded, undefined, true);
    expect(resGuarded.success).toBe(true);
    expect(resGuarded.stagesCompleted.aoi_inspected).toBe(true);
    expect(resGuarded.finalIo.shuttle_interlock_ok).toBe(1);
    expect(resGuarded.stagesCompleted.cup_served).toBe(true);
  }, 40000);

  it('Scenario 5 (template_screwdriver & template_so101_pick): modular blocks pass with 80mm divider and jitter', async () => {
    // 1. template_screwdriver with jitterMm=15, dividerHeightMm=80 + detect(yolo)->pick->via(bypass)->station(dwell)->place(primary)
    await worker.loadBundle(loadBundle('template_screwdriver'), 42);
    const cfgScrew = buildSandboxConfig(
      'template_screwdriver',
      { dividerHeightMm: 80, aoiColumnEnabled: false, shuttleMode: 'off', jitterMm: 15, ngRatePct: 0 },
      [
        { id: 'sw_det', kind: 'detect', vision: 'yolo' },
        { id: 'sw_pick', kind: 'pick' },
        { id: 'sw_via', kind: 'via', clearance: 'bypass', viaZ: 0.11 },
        { id: 'sw_st', kind: 'station', station: 'dwell', dwellS: 1.5 },
        { id: 'sw_plc', kind: 'place', target: 'primary' },
      ]
    );
    const resScrew = await worker.runJobProgram(cfgScrew, undefined, true);
    expect(resScrew.success).toBe(true);
    expect(resScrew.stagesCompleted.fastened).toBe(true);

    // 2. template_so101_pick with dividerHeightMm=80 and via(high, viaZ=0.14)
    await worker.loadBundle(loadBundle('template_so101_pick'), 42);
    const cfgSo = buildSandboxConfig(
      'template_so101_pick',
      { dividerHeightMm: 80, aoiColumnEnabled: false, shuttleMode: 'off', jitterMm: 0, ngRatePct: 0 },
      [
        { id: 'so_det', kind: 'detect', vision: 'yolo' },
        { id: 'so_pick', kind: 'pick' },
        { id: 'so_via', kind: 'via', clearance: 'high', viaZ: 0.14 },
        { id: 'so_plc', kind: 'place', target: 'primary' },
      ]
    );
    const resSo = await worker.runJobProgram(cfgSo, undefined, true);
    expect(resSo.success).toBe(true);
    expect(resSo.stagesCompleted.cube_placed).toBe(true);
  }, 40000);

  it('Scenario 6 (template_coffee regression): deleting pick fails NOT_HOLDING at station; direct [detect, pick, place] passes without IK_BRANCH_FLIP', async () => {
    await worker.loadBundle(loadBundle('template_coffee'), 42);

    const cleanScene: SandboxSceneSpec = {
      dividerHeightMm: 0,
      aoiColumnEnabled: false,
      shuttleMode: 'off',
      jitterMm: 0,
      ngRatePct: 0,
    };

    // 1. Deleting pick ([detect(rgb), station(dwell), place(primary)]) fails cleanly with NOT_HOLDING at station block
    const cfgNoPick = buildSandboxConfig('template_coffee', cleanScene, [
      { id: 'cf_det_1', kind: 'detect', vision: 'rgb' },
      { id: 'cf_st_1', kind: 'station', station: 'dwell', dwellS: 1.5 },
      { id: 'cf_plc_1', kind: 'place', target: 'primary' },
    ]);
    const resNoPick = await worker.runJobProgram(cfgNoPick, undefined, true);
    expect(resNoPick.success).toBe(false);
    expect(resNoPick.code).toBe('NOT_HOLDING');
    expect(resNoPick.failedBlockId).toBe('cf_st_1');

    // 2. Direct [detect(rgb), pick, place(primary)] passes without IK_BRANCH_FLIP
    worker.resetScene(42);
    const cfgDirect = buildSandboxConfig('template_coffee', cleanScene, [
      { id: 'cf_det_2', kind: 'detect', vision: 'rgb' },
      { id: 'cf_pick_2', kind: 'pick' },
      { id: 'cf_plc_2', kind: 'place', target: 'primary' },
    ]);
    const resDirect = await worker.runJobProgram(cfgDirect, undefined, true);
    expect(resDirect.success).toBe(true);
    expect(resDirect.code).toBeNull();
    expect(resDirect.stagesCompleted.cup_served).toBe(true);
  }, 40000);

  it('R2 regression (template_pcb): omitted pick ([detect(rgb), station(dwell, 1.5)]) fails with NOT_HOLDING at station block', async () => {
    await worker.loadBundle(loadBundle('template_pcb'), 42);

    const cleanScene: SandboxSceneSpec = {
      dividerHeightMm: 0,
      aoiColumnEnabled: false,
      shuttleMode: 'off',
      jitterMm: 0,
      ngRatePct: 0,
    };

    const cfgNoPick = buildSandboxConfig('template_pcb', cleanScene, [
      { id: 'pcb_det_nopick', kind: 'detect', vision: 'rgb' },
      { id: 'pcb_st_nopick', kind: 'station', station: 'dwell', dwellS: 1.5 },
    ]);
    const resNoPick = await worker.runJobProgram(cfgNoPick, undefined, true);
    expect(resNoPick.success).toBe(false);
    expect(resNoPick.code).toBe('NOT_HOLDING');
    expect(resNoPick.failedBlockId).toBe('pcb_st_nopick');
  }, 40000);

  it('P2-T2.1 (Shuttle Collider): shuttle geoms have non-zero contype/conaffinity and trigger COLLISION_SHUTTLE only on real MuJoCo contact', async () => {
    const tplBundle = loadBundle('template_pcb');
    const patched = patchSceneWorldXmlAndKeepouts(
      tplBundle.scene_world_xml ?? '',
      tplBundle.scene_manifest?.keepout_boxes ?? [],
      'template_pcb',
      {
        dividerHeightMm: 50,
        aoiColumnEnabled: false,
        shuttleMode: 'fast',
        jitterMm: 0,
        ngRatePct: 0,
      }
    );
    expect(patched.xml).toContain('name="shuttle_housing"');
    expect(patched.xml).toContain('name="shuttle_arm"');
    expect(patched.xml).not.toMatch(/name="shuttle_(?:housing|arm)"[^>]*contype="0"/);
    expect(patched.xml).not.toMatch(/name="shuttle_(?:housing|arm)"[^>]*conaffinity="0"/);

    await worker.loadBundle(tplBundle, 42);
    const cfgFastNoGuard = buildSandboxConfig(
      'template_pcb',
      { dividerHeightMm: 50, aoiColumnEnabled: false, shuttleMode: 'fast', jitterMm: 0, ngRatePct: 0 },
      [
        { id: 'sh_det', kind: 'detect', vision: 'rgb' },
        { id: 'sh_pick', kind: 'pick' },
        { id: 'sh_via', kind: 'via', clearance: 'high', viaZ: 0.11 },
        { id: 'sh_plc', kind: 'place', target: 'primary' },
      ],
      { collisionGuard: false }
    );
    const resCrash = await worker.runJobProgram(cfgFastNoGuard, undefined, true);
    const metas = worker.getGeomMetas();
    const housingMeta = metas.find((g) => g.name === 'shuttle_housing');
    const armMeta = metas.find((g) => g.name === 'shuttle_arm');
    expect(housingMeta).toBeDefined();
    expect(armMeta).toBeDefined();
    expect(housingMeta!.contype).toBeGreaterThan(0);
    expect(housingMeta!.conaffinity).toBeGreaterThan(0);
    expect(armMeta!.contype).toBeGreaterThan(0);
    expect(armMeta!.conaffinity).toBeGreaterThan(0);

    expect(resCrash.success).toBe(false);
    expect(resCrash.code).toBe('COLLISION');
    expect(resCrash.collisionOccurred).toBe(true);
    expect(resCrash.finalIo.shuttle_crash).toBe(1);
    expect(resCrash.failureVisual?.params?.obstacleGeom).toBe('shuttle_arm');

    // Raising viaZ above shuttle_arm Z envelope (0.114 m) clears shuttle without physical contact
    // even when collisionGuard is enabled (0 hold, 0 resume, 0 shuttle_guard_saved)
    worker.resetScene(42);
    const cfgHighClearGuarded = buildSandboxConfig(
      'template_pcb',
      { dividerHeightMm: 50, aoiColumnEnabled: false, shuttleMode: 'fast', jitterMm: 0, ngRatePct: 0 },
      [
        { id: 'sh_det_hi', kind: 'detect', vision: 'rgb' },
        { id: 'sh_pick_hi', kind: 'pick' },
        { id: 'sh_via_hi', kind: 'via', clearance: 'high', viaZ: 0.16 },
        { id: 'sh_plc_hi', kind: 'place', target: 'primary' },
      ],
      { collisionGuard: true }
    );
    let sawHoldOnClearPath = false;
    const resClear = await worker.runJobProgram(
      cfgHighClearGuarded,
      (snap) => {
        if (snap.guardStatus?.collision_hold || snap.io?.collision_hold_active === 1) {
          sawHoldOnClearPath = true;
        }
      },
      false
    );
    expect(resClear.success).toBe(true);
    expect(sawHoldOnClearPath).toBe(false);
    expect(resClear.finalIo.shuttle_crash).toBeUndefined();
    expect(resClear.finalIo.shuttle_guard_saved).toBeUndefined();
    expect(resClear.stagesCompleted.collision_guard_resumed).toBeUndefined();

    // Transient flash-contact inside a single 0.016s control step (touch on early mj_step substep, separated by substep 8)
    worker.resetScene(42);
    const m = (worker as any).model;
    const d = (worker as any).data;
    const mj = (worker as any).mujoco;
    const pcbObj = (worker as any).objects.find((o: any) => o.name === 'pcb');
    const shuttleJid = (worker as any).findId(mj.mjtObj.mjOBJ_JOINT.value, 'shuttle_slide');
    expect(pcbObj).toBeDefined();
    expect(shuttleJid).toBeGreaterThanOrEqual(0);
    (worker as any).currentConfig = { ...cfgFastNoGuard, collisionGuard: false };
    (worker as any).allowShuttleHoldPause = false;
    (worker as any).shuttleHoldInProgress = false;
    (worker as any).io.shuttle_ext = 0.052;
    d.qpos[pcbObj.qadr] = 0.192;
    d.qpos[pcbObj.qadr + 1] = -0.025;
    d.qpos[pcbObj.qadr + 2] = 0.114;
    const origMjStep = mj.mj_step.bind(mj);
    let substepCounter = 0;
    mj.mj_step = (mod: any, dat: any) => {
      substepCounter++;
      // Only overlap on substep 2 (top face of shuttle_arm at z=0.114); move PCB away before substep 8
      if (substepCounter === 2) {
        dat.qpos[m.jnt_qposadr[shuttleJid]] = 0.052;
        dat.qpos[pcbObj.qadr] = 0.192;
        dat.qpos[pcbObj.qadr + 1] = -0.025;
        dat.qpos[pcbObj.qadr + 2] = 0.114;
      } else if (substepCounter >= 3) {
        dat.qpos[pcbObj.qadr + 2] = 0.25;
      }
      return origMjStep(mod, dat);
    };
    try {
      expect(() => (worker as any).stepSimulation((worker as any).positions.slice(), 0.016)).toThrow('COLLISION_SHUTTLE');
      expect((worker as any).lastCollidedObsGeom).toBe('shuttle_arm');
    } finally {
      mj.mj_step = origMjStep;
    }
  }, 40000);

  it('P2-T2.1 (Keepout Integrity): divider_wall keepout is never uninstalled during lagInducedClip crossing', async () => {
    await worker.loadBundle(loadBundle('level3_pcb'), 42);
    const installedBatches: string[][] = [];
    const armdCore = (worker as any).armdCore;
    const origSetKeepout = armdCore.setKeepoutSync.bind(armdCore);
    armdCore.setKeepoutSync = (boxes: Array<{ name: string }>) => {
      installedBatches.push(boxes.map((b) => b.name));
      return origSetKeepout(boxes);
    };

    try {
      const cfgLagClip: JobRunConfig = {
        ...LEVELS[2].initialConfig,
        ...LEVELS[2].recommendedConfig,
        viaPointZ: 0.11,
        speedScale: 0.90,
        linearSpeedMps: 0.14,
        keepoutActive: true,
        collisionGuard: true,
      };
      const res = await worker.runJobProgram(cfgLagClip, undefined, true);
      expect(res.success).toBe(false);
      expect(res.code).toBe('WORKSPACE_VIOLATION');
      expect(res.finalIo.speed_lag_clip).toBe(1);
      expect(res.failureVisual?.params?.obstacleGeom).toBe('divider_wall');
      expect(installedBatches.length).toBeGreaterThan(0);
      for (const batch of installedBatches) {
        expect(batch).toContain('divider_wall');
      }
    } finally {
      armdCore.setKeepoutSync = origSetKeepout;
    }
  }, 30000);

  it('P2-T2.1 (Native MJCF Friction): runtime preserves all 3 MJCF geom_friction components without overwriting', async () => {
    await worker.loadBundle(loadBundle('level1_coffee'), 42);
    const model1 = (worker as any).model;
    const cupGid = (worker as any).findGeomId('cup');
    const cupPadGid = (worker as any).findGeomId('cup_base_pad');
    const leftFrontGid = (worker as any).findGeomId('left_front');
    expect(cupGid).toBeGreaterThanOrEqual(0);
    expect(cupPadGid).toBeGreaterThanOrEqual(0);
    expect(leftFrontGid).toBeGreaterThanOrEqual(0);
    // MJCF cup has friction="0.10 0.002 0.0002", cup_base_pad has "0.9 0.02 0.005", default jaw has "1.5 0.04 0.01"
    expect(model1.geom_friction[cupGid * 3]).toBeCloseTo(0.10, 5);
    expect(model1.geom_friction[cupGid * 3 + 1]).toBeCloseTo(0.002, 5);
    expect(model1.geom_friction[cupGid * 3 + 2]).toBeCloseTo(0.0002, 5);
    expect(model1.geom_friction[cupPadGid * 3]).toBeCloseTo(0.9, 5);
    expect(model1.geom_friction[cupPadGid * 3 + 1]).toBeCloseTo(0.02, 5);
    expect(model1.geom_friction[cupPadGid * 3 + 2]).toBeCloseTo(0.005, 5);
    expect(model1.geom_friction[leftFrontGid * 3]).toBeCloseTo(1.5, 5);
    expect(model1.geom_friction[leftFrontGid * 3 + 1]).toBeCloseTo(0.04, 5);
    expect(model1.geom_friction[leftFrontGid * 3 + 2]).toBeCloseTo(0.01, 5);

    await worker.hotSwapTool('wide_cup_gripper');
    const modelWide = (worker as any).model;
    const cupGidWide = (worker as any).findGeomId('cup');
    const padLeftGid = (worker as any).findGeomId('cup_pad_left');
    expect(modelWide.geom_friction[cupGidWide * 3]).toBeCloseTo(0.10, 5);
    expect(modelWide.geom_friction[cupGidWide * 3 + 1]).toBeCloseTo(0.002, 5);
    expect(modelWide.geom_friction[cupGidWide * 3 + 2]).toBeCloseTo(0.0002, 5);
    expect(modelWide.geom_friction[padLeftGid * 3]).toBeCloseTo(2.6, 5);
    expect(modelWide.geom_friction[padLeftGid * 3 + 1]).toBeCloseTo(0.05, 5);
    expect(modelWide.geom_friction[padLeftGid * 3 + 2]).toBeCloseTo(0.005, 5);

    await worker.loadBundle(loadBundle('level3_pcb'), 42);
    const model3 = (worker as any).model;
    const pcbGid = (worker as any).findGeomId('pcb');
    expect(pcbGid).toBeGreaterThanOrEqual(0);
    expect(model3.geom_friction[pcbGid * 3]).toBeCloseTo(1.4, 5);
    expect(model3.geom_friction[pcbGid * 3 + 1]).toBeCloseTo(0.01, 5);
    expect(model3.geom_friction[pcbGid * 3 + 2]).toBeCloseTo(0.001, 5);
  }, 30000);

  it('P2-T2.1 (Camera FOV & Noise Vision): out-of-FOV targets are not detected in rgb/yolo branches and noise degrades localization', async () => {
    await worker.loadBundle(loadBundle('template_pcb'), 42);
    try {
      // 1. Out-of-FOV check via narrow FOV + 28mm jitter for BOTH rgb and yolo
      worker.setVisionModelConfig({ fovyDeg: 8, noiseSigmaPxRgb: 0, noiseSigmaPxYolo: 0 });
      for (const vision of ['rgb', 'yolo'] as const) {
        worker.resetScene(42);
        const cfgOutFov = buildSandboxConfig(
          'template_pcb',
          { dividerHeightMm: 50, aoiColumnEnabled: false, shuttleMode: 'off', jitterMm: 28, ngRatePct: 0 },
          [
            { id: `fov_${vision}_det`, kind: 'detect', vision },
            { id: `fov_${vision}_pick`, kind: 'pick' },
          ]
        );
        const resOut = await worker.runJobProgram(cfgOutFov, undefined, true);
        expect(resOut.success).toBe(false);
        expect(resOut.code).toBe('NOT_HOLDING');
        expect(resOut.failedBlockId).toBe(`fov_${vision}_det`);
        expect(resOut.stagesCompleted.vision_localized).not.toBe(true);
        expect(resOut.finalIo.vision_detected).toBe(false);
        expect(resOut.finalIo.target_out_of_fov).toBe(1);
        expect(resOut.finalIo.detected_x).toBeUndefined();
        expect(resOut.finalIo.detected_y).toBeUndefined();
      }

      // 2. Direct unit check of camera projection bounds
      const behind = worker.detectTargetInCameraView([0.23, -0.14, 0.30], [0.23, -0.14], 'yolo');
      expect(behind.detected).toBe(false);
      expect(behind.reason).toBe('BEHIND_CAMERA');

      const outside = worker.detectTargetInCameraView([0.45, -0.14, 0.011], [0.23, -0.14], 'yolo', {
        ...SANDBOX_TEMPLATES[1].initialConfig,
        visionModelConfig: { fovyDeg: 45 },
      } as any);
      expect(outside.detected).toBe(false);
      expect(outside.reason).toBe('OUT_OF_FOV');

      // 3. Configurable measurement noise check: zero noise localizes accurately, large pixel noise introduces >11mm error and misses pick
      worker.setVisionModelConfig({ fovyDeg: 45, noiseSigmaPxYolo: 0 });
      worker.resetScene(42);
      const pcbSnap = worker.getSnapshot();
      const pcbPos = pcbSnap.objects!.pcb.pos;
      const cleanDet = worker.detectTargetInCameraView(pcbPos, [0.23, -0.14], 'yolo');
      expect(cleanDet.detected).toBe(true);
      expect(Math.hypot(cleanDet.worldXY![0] - pcbPos[0], cleanDet.worldXY![1] - pcbPos[1])).toBeLessThan(0.001);

      worker.setVisionModelConfig({ fovyDeg: 45, noiseSigmaPxYolo: 120 });
      worker.resetScene(42);
      const noisyDet = worker.detectTargetInCameraView(pcbPos, [0.23, -0.14], 'yolo');
      expect(noisyDet.detected).toBe(true);
      expect(Math.hypot(noisyDet.worldXY![0] - pcbPos[0], noisyDet.worldXY![1] - pcbPos[1])).toBeGreaterThan(0.011);

      const cfgNoisy = buildSandboxConfig(
        'template_pcb',
        { dividerHeightMm: 50, aoiColumnEnabled: false, shuttleMode: 'off', jitterMm: 28, ngRatePct: 0 },
        [
          { id: 'noisy_det', kind: 'detect', vision: 'yolo' },
          { id: 'noisy_pick', kind: 'pick' },
        ]
      );
      const resNoisy = await worker.runJobProgram(cfgNoisy, undefined, true);
      expect(resNoisy.success).toBe(false);
      expect(resNoisy.code).toBe('NOT_HOLDING');
      expect(resNoisy.failedBlockId).toBe('noisy_pick');
    } finally {
      worker.setVisionModelConfig({});
    }
  }, 40000);

  it('P2-T2.1 (Gripper Preload Isolation): wide_cup_gripper sends -0.12m clamping ctrl while suction valve ctrl stays within [-0.06, 0.06]', async () => {
    // 1. wide_cup_gripper sends -0.12m preload on m7_cup when closing (targetFraction = 0)
    await worker.loadBundle(loadBundle('level1_coffee'), 42);
    await worker.hotSwapTool('wide_cup_gripper');
    (worker as any).activeRunAborted = false;
    await (worker as any).executeGripperAction(0.0, 0.08, undefined, true);
    const cupAct = (worker as any).idx.acts.find((a: any) => a.jIdx === (worker as any).idx.dof - 1);
    expect(cupAct?.name).toBe('m7_cup');
    expect((worker as any).data.ctrl[cupAct.a]).toBeCloseTo(-0.12, 5);

    // 2. suction tool never receives -0.12m preload on m7_suction (clamped to [-0.06, 0.06], value 0 on close)
    await worker.loadBundle(loadBundle('level3_pcb'), 42);
    (worker as any).activeRunAborted = false;
    await (worker as any).executeGripperAction(0.0, 0.08, undefined, true);
    const sucAct = (worker as any).idx.acts.find((a: any) => a.jIdx === (worker as any).idx.dof - 1);
    expect(sucAct?.name).toBe('m7_suction');
    expect((worker as any).data.ctrl[sucAct.a]).toBe(0);
    expect((worker as any).data.ctrl[sucAct.a]).toBeGreaterThanOrEqual(-0.06);
    expect((worker as any).data.ctrl[sucAct.a]).toBeLessThanOrEqual(0.06);

    // Even if an explicit motor target commands -0.12m in joint space, applyMotors clamps suction ctrl to [-0.06, 0.06]
    const q = (worker as any).positions.slice();
    q[q.length - 1] = -0.12 / (worker as any).idx.toolScale;
    (worker as any).applyMotors(q);
    expect((worker as any).data.ctrl[sucAct.a]).toBeCloseTo(-0.06, 5);
  }, 30000);

  it('P2-T2.1 (Bound Wrist Camera Resolution): SO-101 resolves actual MuJoCo hand_cam instead of virtual overhead fallback', async () => {
    await worker.loadBundle(loadBundle('template_so101_pick'), 42);
    worker.setVisionModelConfig({ noiseSigmaPxYolo: 0, noiseSigmaPxRgb: 0 });
    try {
      // At resting q0, virtual overhead at [0.22, -0.068, 0.24] would see cube at [0.22, -0.05, 0.015],
      // but actual wrist-mounted hand_cam points at [0.158, -0.001], so cube is OUT_OF_FOV
      const cubeAtRest = worker.getSnapshot().objects!.cube.pos;
      const atRestDet = worker.detectTargetInCameraView(cubeAtRest, [0.22, -0.068], 'yolo');
      expect(atRestDet.detected).toBe(false);
      expect(atRestDet.reason).toBe('OUT_OF_FOV');

      // Aim wrist hand_cam at the pick zone via scan pose: cube at nominal [0.22, -0.05] is detected inside [0..639, 0..479]
      (worker as any).activeRunAborted = false;
      await (worker as any).executeMoveJoints([0.22, -0.75, 0.65, 1.50, Math.PI / 2, 0.5], 0.5, undefined, true);
      const centeredDet = worker.detectTargetInCameraView(cubeAtRest, [0.22, -0.068], 'yolo');
      expect(centeredDet.detected).toBe(true);
      expect(centeredDet.pixelUV![0]).toBeGreaterThanOrEqual(0);
      expect(centeredDet.pixelUV![0]).toBeLessThanOrEqual(639);
      expect(centeredDet.pixelUV![1]).toBeGreaterThanOrEqual(0);
      expect(centeredDet.pixelUV![1]).toBeLessThanOrEqual(479);

      // Displace cube 40mm in -Y ([0.22, -0.090, 0.015]): still inside wide 45deg overhead fallback (±91mm),
      // yet outside actual 24.65deg hand_cam FOV -> must return OUT_OF_FOV
      const shiftedOutOfWristFov: [number, number, number] = [0.22, -0.090, 0.015];
      const offWristDet = worker.detectTargetInCameraView(shiftedOutOfWristFov, [0.22, -0.068], 'yolo');
      expect(offWristDet.detected).toBe(false);
      expect(offWristDet.reason).toBe('OUT_OF_FOV');
    } finally {
      worker.setVisionModelConfig({});
    }
  }, 30000);
});
