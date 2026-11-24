import fs from 'node:fs';
import path from 'node:path';
import { describe, expect, it } from 'vitest';
import type { BundleFile } from '../src/adapters/types.ts';
import { ALL_LEVELS, EXTENDED_LEVELS, SANDBOX_TEMPLATES, getLevel, getTemplate } from '../src/engine/levels.ts';
import { PhysicsEngineWorker } from '../src/engine/physics.worker.ts';
import { isSandboxTemplateId } from '../src/engine/sandboxSpec.ts';

const BUNDLE_DIR = path.resolve(process.cwd(), 'public/bundles/template_module_assembly');
const BUNDLE_PATH = path.join(BUNDLE_DIR, 'bundle.json');
const MODEL_PATH = path.join(BUNDLE_DIR, 'model.onnx');

function loadAssemblyBundle(): BundleFile {
  return JSON.parse(fs.readFileSync(BUNDLE_PATH, 'utf8')) as BundleFile;
}

describe('Level 8 & Sandbox template_module_assembly (MIT ACT-lite)', () => {
  it('registers level8_assembly in EXTENDED_LEVELS and template_module_assembly in SANDBOX_TEMPLATES', () => {
    expect(EXTENDED_LEVELS.some((l) => l.id === 'level8_assembly')).toBe(true);
    expect(ALL_LEVELS.some((l) => l.id === 'level8_assembly')).toBe(true);
    expect(getLevel('level8_assembly')?.index).toBe(8);
    expect(getLevel(8)?.id).toBe('level8_assembly');

    expect(SANDBOX_TEMPLATES.some((t) => t.id === 'template_module_assembly')).toBe(true);
    expect(getTemplate('template_module_assembly')?.defaultTool).toBe('thin_compliant_gripper');
    expect(isSandboxTemplateId('template_module_assembly')).toBe(true);
  });

  it('ships valid bundle.json + model.onnx with thin_compliant_gripper digest and chunking=24', () => {
    expect(fs.existsSync(BUNDLE_PATH)).toBe(true);
    expect(fs.existsSync(MODEL_PATH)).toBe(true);
    expect(fs.statSync(MODEL_PATH).size).toBeGreaterThan(1_000_000);

    const bundle = loadAssemblyBundle();
    expect(bundle.format).toBe('rebot-playground-bundle/v1');
    expect(bundle.scene_id).toBe('module_assembly');
    expect(bundle.tool_id).toBe('thin_compliant_gripper');
    expect(bundle.model_onnx_rel).toBe('./model.onnx');
    expect(bundle.tool_packs?.thin_compliant_gripper?.config_digest).toMatch(/^v1:[0-9a-f]{64}$/);
    const chunking = (bundle.policy_manifest as any)?.chunking;
    expect(chunking).toEqual({
      chunk_size: 24,
      replan_every: 12,
      temporal_ensemble_k: 0.01,
    });
  });

  it('enforces tool + vision requirements in Level 8 and passes all 3 MuJoCo physics stages with ACT config', async () => {
    const level = getLevel('level8_assembly')!;
    const bundle = loadAssemblyBundle();
    const worker = new PhysicsEngineWorker();
    await worker.init('http://127.0.0.1/');
    await worker.loadBundle(bundle, 42);

    // 1. Default initialConfig (default tool + blind) must fail with NOT_HOLDING
    const failTool = await worker.runJobProgram({ ...level.initialConfig }, undefined, true);
    expect(failTool.success).toBe(false);
    expect(failTool.code).toBe('NOT_HOLDING');

    // 2. Thin compliant tool + blind must fail with NOT_HOLDING (pose offset miss)
    worker.resetScene(42);
    const failBlind = await worker.runJobProgram(
      { ...level.initialConfig, toolId: 'thin_compliant_gripper' },
      undefined,
      true
    );
    expect(failBlind.success).toBe(false);
    expect(failBlind.code).toBe('NOT_HOLDING');

    // 3. Recommended config (thin_compliant_gripper + closed_loop ACT policy) passes all 3 stages
    worker.resetScene(42);
    const passRes = await worker.runJobProgram(
      { ...level.initialConfig, ...level.recommendedConfig },
      undefined,
      true
    );
    expect(passRes.success).toBe(true);
    expect(passRes.stagesCompleted.module_grasped).toBe(true);
    expect(passRes.stagesCompleted.module_mated).toBe(true);
    expect(passRes.stagesCompleted.latch_closed).toBe(true);
    expect(passRes.finalIo.latch_led).toBe(true);
    expect(passRes.finalIo.act_chunk_size).toBe(24);
  }, 60_000);

  it('runs template_module_assembly cleanly in Sandbox mode', async () => {
    const tpl = getTemplate('template_module_assembly')!;
    const bundle = loadAssemblyBundle();
    const worker = new PhysicsEngineWorker();
    await worker.init('http://127.0.0.1/');
    await worker.loadBundle(bundle, 7);

    const res = await worker.runJobProgram({ ...tpl.initialConfig }, undefined, true);
    expect(res.success).toBe(true);
    expect(res.stagesCompleted.module_grasped).toBe(true);
    expect(res.stagesCompleted.module_mated).toBe(true);
    expect(res.stagesCompleted.latch_closed).toBe(true);
    expect(res.finalIo.latch_led).toBe(true);
  }, 60_000);

  it('runs real onnxruntime-web forward inference on model.onnx and returns finite 24x7 denormalized action chunks', async () => {
    const bundle = loadAssemblyBundle();
    const worker = new PhysicsEngineWorker();
    await worker.init('http://127.0.0.1/');
    await worker.loadBundle(bundle, 42);

    const syntheticFrame = new Uint8Array(224 * 224 * 4);
    for (let i = 0; i < 224 * 224; i++) {
      syntheticFrame[i * 4] = 46;
      syntheticFrame[i * 4 + 1] = 112;
      syntheticFrame[i * 4 + 2] = 158;
      syntheticFrame[i * 4 + 3] = 255;
    }

    const chunk = await worker.inferActActionChunk(
      syntheticFrame,
      224,
      224,
      [0.0, -1.65, -1.27, 1.18, 0.0, 0.0, -2.6]
    );
    expect(chunk).toHaveLength(24);
    for (const stepAct of chunk) {
      expect(stepAct).toHaveLength(7);
      for (let j = 0; j < 7; j++) {
        expect(Number.isFinite(stepAct[j])).toBe(true);
      }
    }
  }, 60_000);
});
