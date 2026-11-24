import fs from 'node:fs';
import path from 'node:path';
import { describe, expect, it } from 'vitest';
import type { BundleFile } from '../src/adapters/types.ts';
import {
  SANDBOX_BRIDGE_METHODS,
  buildAgentPromptForSandbox,
  buildSandboxApiSchema,
} from '../src/adapters/sandboxBridge.ts';
import { PhysicsEngineWorker } from '../src/engine/physics.worker.ts';

const ASSEMBLY_BUNDLE_PATH = path.resolve(
  process.cwd(),
  'public/bundles/template_module_assembly/bundle.json'
);

describe('Agent-First Sandbox Atomic APIs & Prompt/Schema Generator', () => {
  it('registers all 7 atomic Agent methods in SANDBOX_BRIDGE_METHODS and generates prompt + schema', () => {
    const names = SANDBOX_BRIDGE_METHODS.map((m) => m.name);
    for (const req of ['moveTo', 'moveJoints', 'gripper', 'setIo', 'captureCamera', 'detect', 'executeSteps']) {
      expect(names).toContain(req);
    }

    const prompt = buildAgentPromptForSandbox({
      templateId: 'template_module_assembly',
      robot: 'b601dm',
      toolId: 'thin_compliant_gripper',
      bridgeEndpoint: 'ws://127.0.0.1:8080/bridge',
    });
    expect(prompt).toContain('template_module_assembly');
    expect(prompt).toContain('moveTo');
    expect(prompt).toContain('captureCamera');
    expect(prompt).toContain('executeSteps');
    expect(prompt).toContain('ws://127.0.0.1:8080/bridge');

    const schema = buildSandboxApiSchema({
      templateId: 'template_module_assembly',
      robot: 'b601dm',
      toolId: 'thin_compliant_gripper',
    }) as any;
    expect(schema.protocol).toBe('rebot-sandbox/v1');
    expect(schema.methods).toHaveLength(SANDBOX_BRIDGE_METHODS.length);
  });

  it('executes atomic detect, moveTo, gripper, and executeSteps in real MuJoCo WASM', async () => {
    const bundle = JSON.parse(fs.readFileSync(ASSEMBLY_BUNDLE_PATH, 'utf8')) as BundleFile;
    const worker = new PhysicsEngineWorker();
    await worker.init('http://127.0.0.1/');
    await worker.loadBundle(bundle, 42);

    const det = worker.agentDetect({ label: 'joint_bracket' });
    expect(det.ok).toBe(true);
    expect(det.objects.length).toBeGreaterThanOrEqual(1);
    const jb = det.objects[0];
    expect(jb.name).toBe('joint_bracket');

    const moveRes = await worker.agentMoveTo({
      xyz: [0.25, -0.09, 0.16],
      rpy: [0, Math.PI / 2, 0],
      speedScale: 0.4,
    });
    expect(moveRes.ok).toBe(true);
    expect(Math.hypot(moveRes.tcp[0] - 0.25, moveRes.tcp[1] - -0.09)).toBeLessThan(0.02);

    const gripRes = await worker.agentGripper({ fraction: 1.0 });
    expect(gripRes.ok).toBe(true);
    expect(gripRes.fraction).toBe(1.0);

    const batchRes = await worker.agentExecuteSteps({
      steps: [
        { op: 'moveTo', xyz: [0.25, -0.09, 0.14], rpy: [0, Math.PI / 2, 0], speedScale: 0.4 },
        { op: 'gripper', fraction: 0.0 },
        { op: 'wait', seconds: 0.1 },
      ],
    });
    expect(batchRes.ok).toBe(true);
    expect(batchRes.completed).toBe(3);
    expect(batchRes.results).toHaveLength(3);
  }, 60_000);
});
