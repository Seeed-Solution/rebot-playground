import fs from 'node:fs';
import path from 'node:path';
import { describe, expect, it } from 'vitest';
import type { BundleFile, JobRunConfig } from '../src/adapters/types.ts';
import { ALL_LEVELS, EXTENDED_LEVELS, SANDBOX_TEMPLATES, getLevel, getTemplate } from '../src/engine/levels.ts';
import { PhysicsEngineWorker } from '../src/engine/physics.worker.ts';
import { isSandboxTemplateId } from '../src/engine/sandboxSpec.ts';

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
      replan_every: 2,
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
});
