import fs from 'node:fs';
import path from 'node:path';
import { strFromU8, unzipSync } from 'fflate';
import { describe, expect, it } from 'vitest';

import { ArmdLiveAdapter } from '../src/adapters/ArmdLiveAdapter.ts';
import { StaticWasmAdapter } from '../src/adapters/StaticWasmAdapter.ts';
import type { EpisodeRunResult, JobRunConfig } from '../src/adapters/types.ts';
import { ArmdCoreWasm } from '../src/engine/armdCore.ts';
import {
  computeFeasibilityAndBom,
  evaluateLevelPass,
  getLevel,
  getTemplate,
  LEVELS,
  SANDBOX_TEMPLATES,
} from '../src/engine/levels.ts';
import {
  buildDeployProfileJson,
  buildFeasibilityReportMd,
  buildPython38MainPy,
  buildReadmeDeployMd,
  createJobBundleZip,
  defaultPosesForRobot,
} from '../src/exporter/zipExporter.ts';
import {
  clearFunnelEvents,
  getFunnelEvents,
  recordFunnelEvent,
} from '../src/telemetry/funnel.ts';

describe('ArmdCoreWasm FFI & Safety Guards', () => {
  const publicWasmPath = path.resolve(__dirname, '../public/wasm/armd_core.wasm');
  const targetWasmPath = '/home/harvest/project/rebot-armd-public/target/wasm32-unknown-unknown/release/armd.wasm';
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
    expect(l1.initialConfig.toolId).toBe('default');
    expect(l1.recommendedConfig.toolId).toBe('wide_cup_gripper');

    const l2 = getLevel(2)!;
    expect(l2.initialConfig.speedScale).toBe(1.0);
    expect(l2.initialConfig.keepoutActive).toBe(false);

    const l3 = getLevel(3)!;
    expect(l3.initialConfig.viaPointZ).toBe(0.04);
    expect(l3.recommendedConfig.viaPointZ).toBe(0.11);

    const l4 = getLevel(4)!;
    expect(l4.initialConfig.dwellS).toBe(0.1);
    expect(l4.initialConfig.ngSorting).toBe(false);

    const l5 = getLevel(5)!;
    expect(l5.initialConfig.policyEnabled).toBe(false);
    expect(l5.recommendedConfig.policyEnabled).toBe(true);
  });

  it('defines the 4 sandbox templates correctly', () => {
    expect(SANDBOX_TEMPLATES).toHaveLength(4);
    const tmplIds = SANDBOX_TEMPLATES.map((t) => t.id);
    expect(tmplIds).toEqual([
      'template_coffee',
      'template_pcb',
      'template_so101_pick',
      'template_screwdriver',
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
    expect(summary.totalCostRmb).toBeGreaterThan(15000);
    expect(summary.totalCostUsd).toBeGreaterThan(2000);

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

  it('evaluateLevelPass on level2_speed fails with code === TIMEOUT when cycleTimeS > 95.0', () => {
    const lvl2 = getLevel(2)!;
    const baseResult: EpisodeRunResult = {
      success: true,
      code: null,
      cycleTimeS: 95.5,
      simTimeS: 95.5,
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
    expect(profile.safety.keepout_boxes).toHaveLength(1);
    expect(profile.keepout_boxes).toHaveLength(1);
    expect(profile.program.cycles).toBe(10);
    expect(profile.poses.home).toBeDefined();
    expect(defaultPosesForRobot('so-arm101').home).toHaveLength(6);
    expect(defaultPosesForRobot('b601dm').home).toHaveLength(7);
  });

  it('builds Python 3.8 stdlib-only main.py adhering to safety standards', () => {
    const profile = buildDeployProfileJson(config, level);
    const py = buildPython38MainPy(profile);

    expect(py).toContain('from rebot import ActionFailed, Arm, ArmFaultError, RebotError');
    expect(py).toContain('"speed_scale": 0.25');
    expect(py).toContain('"linear_speed_mps": 0.035');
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

    const pyL3 = buildPython38MainPy(buildDeployProfileJson({ toolId: 'suction', speedScale: 0.3, linearSpeedMps: 0.04, keepoutActive: true }, getLevel(3)!));
    expect(pyL3).toContain('vacuum');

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

    const readme = buildReadmeDeployMd(profile);
    expect(readme).toContain('rebot-scene apply-profile deploy_profile.json --yes');
    expect(readme).toContain('/userdata/rebot-apps/');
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
  it('resolves relative API and WS URLs cleanly without cross-origin leaks even at subpath', () => {
    const adapter = new ArmdLiveAdapter();
    adapter.init('./');

    const apiUrl = adapter.resolveApiUrl('api/v1/sandbox/state');
    expect(apiUrl).toBe('http://127.0.0.1:8080/api/v1/sandbox/state');

    const wsUrl = adapter.resolveWsUrl();
    expect(wsUrl).toContain('api/v1/ws');

    // Subpath resolution: in reverse proxy /rebot-cyclops/, api/v1 mounts at root origin
    const subAdapter = new ArmdLiveAdapter();
    subAdapter.init('/rebot-cyclops/', { apiBaseUrl: 'http://127.0.0.1:8080' });
    expect(subAdapter.resolveApiUrl('api/v1/safety/describe')).toBe('http://127.0.0.1:8080/api/v1/safety/describe');
    expect(subAdapter.resolveWsUrl()).toContain('api/v1/ws');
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
            json: async () => ({ epoch_id: 1, positions: [0, 0, 0, 0, 0, 0, 0] }),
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

      (globalThis as any).WebSocket = MockWsTasks;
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
            json: async () => ({ epoch_id: 1, positions: [0, 0, 0, 0, 0, 0, 0] }),
          } as any;
        }
        return { ok: true, status: 200, json: async () => ({}) } as any;
      }) as any;

      // 1. Coffee task
      const coffeeAdapter = new ArmdLiveAdapter();
      await coffeeAdapter.init('./');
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
      const screwAdapter = new ArmdLiveAdapter();
      await screwAdapter.init('./');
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
      const pcbAdapter = new ArmdLiveAdapter();
      await pcbAdapter.init('./');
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
      const inspAdapter = new ArmdLiveAdapter();
      await inspAdapter.init('./');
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
            json: async () => ({ epoch_id: 1, positions: [0, 0, 0, 0, 0, 0, 0] }),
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
            json: async () => ({ epoch_id: 1, positions: [0, 0, 0, 0, 0, 0, 0] }),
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
