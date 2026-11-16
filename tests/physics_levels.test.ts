import { describe, it, expect, beforeAll } from 'vitest';
import * as fs from 'node:fs';
import * as path from 'node:path';
import { PhysicsEngineWorker } from '../src/engine/physics.worker.ts';
import { LEVELS, SANDBOX_TEMPLATES, evaluateLevelPass } from '../src/engine/levels.ts';
import type { BundleFile } from '../src/adapters/types.ts';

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

  it('Level 1 (Coffee Kiosk): default gripper fails with NOT_HOLDING while wide_cup_gripper passes', async () => {
    const bundle = loadBundle('level1_coffee');
    await worker.loadBundle(bundle, 42);

    // Initial config: default narrow jaws
    const cfgInit = LEVELS[0].initialConfig;
    const resInit = await worker.runJobProgram(cfgInit, undefined, true);
    expect(resInit.success).toBe(false);
    expect(resInit.code).toBe('NOT_HOLDING');

    // Recommended config: hot-swap to wide silicone cup gripper
    const cfgRec = { ...LEVELS[0].initialConfig, ...LEVELS[0].recommendedConfig };
    await worker.hotSwapTool(cfgRec.toolId);
    const snapAfterSwap = worker.getSnapshot();
    expect(snapAfterSwap.positions[1]).toBeCloseTo(-1.167, 2);
    expect(snapAfterSwap.tcp[2]).toBeGreaterThan(0.25);
    await worker.hotSwapTool('default');
    await worker.hotSwapTool(cfgRec.toolId);
    const resRec = await worker.runJobProgram(cfgRec, undefined, true);
    expect(resRec.success).toBe(true);
    expect(resRec.stagesCompleted.cup_served).toBe(true);
    expect(resRec.stagesCompleted.brewed).toBe(true);
  }, 15000);

  it('Level 2 (Speed vs Obstacle): initial without keepout collides, recommended with keepout clears safely', async () => {
    const bundle = loadBundle('level2_speed');
    await worker.loadBundle(bundle, 42);

    // Initial config: keepout inactive -> attempts straight line and collides with espresso column
    const cfgInit = LEVELS[1].initialConfig;
    const resInit = await worker.runJobProgram(cfgInit, undefined, true);
    expect(resInit.success).toBe(false);
    expect(resInit.code).toBe('COLLISION');
    expect(resInit.collisionOccurred).toBe(true);

    // Recommended config: keepout active -> detours around column safely
    const cfgRec = { ...LEVELS[1].initialConfig, ...LEVELS[1].recommendedConfig };
    worker.resetScene(42);
    const resRec = await worker.runJobProgram(cfgRec, undefined, true);
    expect(resRec.success).toBe(true);
    expect(resRec.stagesCompleted.column_cleared).toBe(true);
  }, 15000);

  it('Level 3 (PCB Via Height): low viaZ (0.04m) collides with divider wall, recommended viaZ (0.11m) passes', async () => {
    const bundle = loadBundle('level3_pcb');
    await worker.loadBundle(bundle, 42);

    // Initial config: viaPointZ = 0.04m collides with divider wall
    const cfgInit = LEVELS[2].initialConfig;
    const resInit = await worker.runJobProgram(cfgInit, undefined, true);
    expect(resInit.success).toBe(false);
    expect(resInit.code).toBe('COLLISION');
    expect(resInit.collisionOccurred).toBe(true);

    // Recommended config: viaPointZ = 0.11m clears divider wall
    const cfgRec = { ...LEVELS[2].initialConfig, ...LEVELS[2].recommendedConfig };
    worker.resetScene(42);
    const resRec = await worker.runJobProgram(cfgRec, undefined, true);
    expect(resRec.success).toBe(true);
    expect(resRec.stagesCompleted.pcb_picked).toBe(true);
    expect(resRec.stagesCompleted.pcb_placed).toBe(true);
  }, 15000);

  it('Level 4 (In-line Inspection): short dwell rejects before ICT completes, recommended dwell passes good boards', async () => {
    const bundle = loadBundle('level4_inspection');
    await worker.loadBundle(bundle, 42);

    // Initial config: 0.1s dwell cannot complete ICT fixture test, NG sorting disabled -> fails with INVALID_COMMAND
    const cfgInit = LEVELS[3].initialConfig;
    const resInit = await worker.runJobProgram(cfgInit, undefined, true);
    expect(resInit.success).toBe(false);
    expect(resInit.code).toBe('INVALID_COMMAND');

    // With ngSorting: true and dwellS: 0.1, the robot sorts to NG bin, but evaluateLevelPass fails because fixture_test_pass is false
    const cfgNg = { ...cfgInit, ngSorting: true, dwellS: 0.1 };
    worker.resetScene(42);
    const resNg = await worker.runJobProgram(cfgNg, undefined, true);
    expect(resNg.success).toBe(false);
    expect(resNg.code).toBe('INVALID_COMMAND');
    expect(resNg.message).toContain('fixture_test_pass !== true');
    expect(resNg.stagesCompleted.ng_bin).toBe(true);
    expect(resNg.finalIo.fixture_test_pass).toBe(false);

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
  }, 15000);

  it('Level 5 (Multimodal ONNX Policy): blind open-loop misses jittered PCB, ONNX vision policy guides pick', async () => {
    const bundle = loadBundle('level5_policy');
    await worker.loadBundle(bundle, 42);

    // Initial config: policy disabled, blind approach misses jittered PCB
    const cfgInit = LEVELS[4].initialConfig;
    const resInit = await worker.runJobProgram(cfgInit, undefined, true);
    expect(resInit.success).toBe(false);
    expect(resInit.code).toBe('NOT_HOLDING');

    // Recommended config: ONNX policy enabled, predicts PCB position within tolerance
    const cfgRec = { ...LEVELS[4].initialConfig, ...LEVELS[4].recommendedConfig };
    worker.resetScene(42);
    const resRec = await worker.runJobProgram(cfgRec, undefined, true);
    expect(resRec.success).toBe(true);
    expect(resRec.stagesCompleted.pcb_picked).toBe(true);
    expect(resRec.stagesCompleted.task_completed).toBe(true);

    const snapshot = worker.getSnapshot();
    expect(snapshot.policyDebug).toBeDefined();
    expect(snapshot.policyDebug?.predictedXY).toBeDefined();
    expect(snapshot.policyDebug?.actualXY).toBeDefined();
    const [px, py] = snapshot.policyDebug!.predictedXY!;
    const [ax, ay] = snapshot.policyDebug!.actualXY!;
    const dist = Math.hypot(px - ax, py - ay);
    expect(dist).toBeLessThan(0.005); // within 5mm
  }, 15000);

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

  it('Sandbox Template (Screwdriver): fastens screws and reaches target torque', async () => {
    const bundle = loadBundle('template_screwdriver');
    await worker.loadBundle(bundle, 42);

    const cfg = SANDBOX_TEMPLATES[3].initialConfig;
    const res = await worker.runJobProgram(cfg, undefined, true);
    expect(res.success).toBe(true);
    expect(res.stagesCompleted.fastened).toBe(true);
    expect(res.finalIo.torque_reached).toBe(true);
  }, 15000);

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
});
