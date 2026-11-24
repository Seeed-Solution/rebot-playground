import { execFileSync } from 'node:child_process';
import fs from 'node:fs';
import os from 'node:os';
import path from 'node:path';
import { describe, expect, it } from 'vitest';
import { ArmdLiveAdapter } from '../src/adapters/ArmdLiveAdapter.ts';
import {
  canonicalToolConfigJson,
  canonicalToolConfigPayload,
  checkVec3,
  computeToolConfigDigest,
  computeToolConfigDigestSync,
  countEffectiveCheckPointsEndM,
  dedupePointsF32Tol,
  resolveEffectiveToolTcpOffset,
  toMicroInt,
  validateArmdOverlay,
  validateManifestCollectionTypes,
  validateReservedDefaultTool,
  validateToolAttachBody,
  validateToolKind,
} from '../src/adapters/toolDigest.ts';
// @ts-ignore JS CLI module exports testable helpers without executing CLI when imported
import { atomicWriteBundleFiles, normalizeRobotAlias } from '../scripts/sync_tool_packs_and_bundles.mjs';
import type { BundleFile, ToolManifest } from '../src/adapters/types.ts';
import { ArmdCoreWasm } from '../src/engine/armdCore.ts';
import { PhysicsEngineWorker } from '../src/engine/physics.worker.ts';
import {
  deriveRealArmRequirements,
  evaluatePreflightChecks,
} from '../src/engine/realArmDeploy.ts';
import {
  ALL_CONTROLS,
  buildSlotControls,
  resolveCompatibleBundleTools,
  resolveToolDisplayLabel,
} from '../src/ui/Controls.ts';

const BUNDLES_DIR = path.resolve(process.cwd(), 'public/bundles');
const COMPANION_TOOLS_DIR = path.resolve(
  process.cwd(),
  '../rebot-companion/rebot_companion/scenes/builtin/tools'
);

const FINRAY_EXPECTED_DIGEST =
  'v1:377d453f74a2016a65bd15dfd2a471fc3c6afe9d3cf9c8f0c494fea024d14360';

const FINRAY_EXPECTED_JSON =
  '{"contact_opening_um":3600,' +
  '"dynamics":{"com_moment_delta_unm":18000,"mass_delta_mg":35000},' +
  '"edge_to_low_um":null,' +
  '"extra_points_um":[' +
  '[0,-82000,-22000],[0,-82000,22000],[0,82000,-22000],[0,82000,22000],' +
  '[32000,-82000,-22000],[32000,-82000,22000],[32000,0,-22000],[32000,0,22000],' +
  '[32000,82000,-22000],[32000,82000,22000]' +
  '],' +
  '"grasp_height_um":15000,' +
  '"gripper_policy":{"closed_urad":0,"contact_torque_unm":600000,"holding_gap_urad":300000,' +
  '"holding_load_fraction_um":null,"holding_mode":"torque_and_gap","holding_torque_unm":66700,' +
  '"jaw_opening_nominal":[[-5700000,88600],[0,3600]],' +
  '"max_close_torque_unm":1000000,"max_lead_urad":350000,"open_urad":-5700000,"settle_ms":300,"squeeze_urad":150000,"stream_contact_speed_urad_s":300000},' +
  '"kind":"gripper",' +
  '"max_grasp_width_um":75000,' +
  '"physical_contact_um":[28800,0,0],' +
  '"robot_id":"b601dm",' +
  '"tcp_offset_um":[28800,0,0],' +
  '"tool_id":"soft_finray_gripper",' +
  '"v":1}';

const DEFAULT_EXPECTED_DIGEST =
  'v1:4d9ba4f81085d7ee9cbf2b17ce608f0b6b420d6014789ae22cd109163dac993d';

const DEFAULT_EXPECTED_JSON =
  '{"contact_opening_um":0,' +
  '"dynamics":null,' +
  '"edge_to_low_um":2300,' +
  '"extra_points_um":[],' +
  '"grasp_height_um":15000,' +
  '"gripper_policy":{"closed_urad":0,"contact_torque_unm":600000,"holding_gap_urad":300000,' +
  '"holding_load_fraction_um":null,"holding_mode":"torque_and_gap","holding_torque_unm":66700,"jaw_opening_nominal":null,' +
  '"max_close_torque_unm":1000000,"max_lead_urad":350000,"open_urad":-5700000,"settle_ms":300,"squeeze_urad":150000,"stream_contact_speed_urad_s":300000},' +
  '"kind":"gripper",' +
  '"max_grasp_width_um":75000,' +
  '"physical_contact_um":[0,0,0],' +
  '"robot_id":"b601dm",' +
  '"tcp_offset_um":[0,0,0],' +
  '"tool_id":"default",' +
  '"v":1}';

const SO101_DEFAULT_EXPECTED_DIGEST =
  'v1:4a99263dd305f5bf7e7f0f6a96dc2802b6be9b4255e26b88fcbd53f3112c0ef0';

const SO101_DEFAULT_EXPECTED_JSON =
  '{"contact_opening_um":0,' +
  '"dynamics":null,' +
  '"edge_to_low_um":null,' +
  '"extra_points_um":[],' +
  '"grasp_height_um":15000,' +
  '"gripper_policy":{"closed_urad":0,"contact_torque_unm":null,"holding_gap_urad":80000,' +
  '"holding_load_fraction_um":180000,"holding_mode":"load_and_gap","holding_torque_unm":0,"jaw_opening_nominal":[[0,0],[1500000,65000]],' +
  '"max_close_torque_unm":null,"max_lead_urad":null,"open_urad":1500000,"settle_ms":300,"squeeze_urad":50000,"stream_contact_speed_urad_s":null},' +
  '"kind":"gripper",' +
  '"max_grasp_width_um":65000,' +
  '"physical_contact_um":[0,0,0],' +
  '"robot_id":"so101",' +
  '"tcp_offset_um":[0,0,0],' +
  '"tool_id":"default",' +
  '"v":1}';

const SO100_DEFAULT_EXPECTED_DIGEST =
  'v1:a6d6472780495b49ed7b4284271d71afe15d9379804c758565dee1fc24a78f7f';

const SO100_DEFAULT_EXPECTED_JSON =
  '{"contact_opening_um":0,' +
  '"dynamics":null,' +
  '"edge_to_low_um":null,' +
  '"extra_points_um":[],' +
  '"grasp_height_um":15000,' +
  '"gripper_policy":{"closed_urad":0,"contact_torque_unm":null,"holding_gap_urad":80000,' +
  '"holding_load_fraction_um":180000,"holding_mode":"load_and_gap","holding_torque_unm":0,"jaw_opening_nominal":[[0,0],[1500000,65000]],' +
  '"max_close_torque_unm":null,"max_lead_urad":null,"open_urad":1500000,"settle_ms":300,"squeeze_urad":50000,"stream_contact_speed_urad_s":null},' +
  '"kind":"gripper",' +
  '"max_grasp_width_um":65000,' +
  '"physical_contact_um":[0,0,0],' +
  '"robot_id":"so100",' +
  '"tcp_offset_um":[0,0,0],' +
  '"tool_id":"default",' +
  '"v":1}';

const SO101_INHERITED_GRIPPER_EXPECTED_DIGEST =
  'v1:c756a002814cbf60a16067c3c9e169e5e59249e9637338fbaac85f1e384d957d';

const SO101_INHERITED_GRIPPER_EXPECTED_JSON =
  '{"contact_opening_um":null,' +
  '"dynamics":null,' +
  '"edge_to_low_um":null,' +
  '"extra_points_um":[],' +
  '"grasp_height_um":15000,' +
  '"gripper_policy":{"closed_urad":0,"contact_torque_unm":null,"holding_gap_urad":80000,' +
  '"holding_load_fraction_um":180000,"holding_mode":"load_and_gap","holding_torque_unm":0,"jaw_opening_nominal":[[0,0],[1500000,70000]],' +
  '"max_close_torque_unm":null,"max_lead_urad":null,"open_urad":1500000,"settle_ms":300,"squeeze_urad":50000,"stream_contact_speed_urad_s":null},' +
  '"kind":"gripper",' +
  '"max_grasp_width_um":65000,' +
  '"physical_contact_um":null,' +
  '"robot_id":"so101",' +
  '"tcp_offset_um":[20000,0,0],' +
  '"tool_id":"so101_inherited_gripper",' +
  '"v":1}';

// R4 M10: cross-runtime Rust armd --tool-info vector for non-stock gripper inheriting SO-100 defaults
const SO100_INHERITED_GRIPPER_EXPECTED_DIGEST =
  'v1:13e2bf25073ca596132d4355c0a0f92fb6c510fc4459b6580965963efdf19fff';

const SO100_INHERITED_GRIPPER_EXPECTED_JSON =
  '{"contact_opening_um":null,' +
  '"dynamics":null,' +
  '"edge_to_low_um":null,' +
  '"extra_points_um":[],' +
  '"grasp_height_um":15000,' +
  '"gripper_policy":{"closed_urad":0,"contact_torque_unm":null,"holding_gap_urad":80000,' +
  '"holding_load_fraction_um":180000,"holding_mode":"load_and_gap","holding_torque_unm":0,"jaw_opening_nominal":[[0,0],[1500000,70000]],' +
  '"max_close_torque_unm":null,"max_lead_urad":null,"open_urad":1500000,"settle_ms":300,"squeeze_urad":50000,"stream_contact_speed_urad_s":null},' +
  '"kind":"gripper",' +
  '"max_grasp_width_um":65000,' +
  '"physical_contact_um":null,' +
  '"robot_id":"so100",' +
  '"tcp_offset_um":[20000,0,0],' +
  '"tool_id":"so100_inherited_gripper",' +
  '"v":1}';

const B601RS_NO_GRIPPER_EXPECTED_DIGEST =
  'v1:940a10d6d0dadaa2c6d2fdf7771cb8e226805c3300233dff9661fc5b8cf89636';

const B601RS_NO_GRIPPER_EXPECTED_JSON =
  '{"contact_opening_um":0,' +
  '"dynamics":null,' +
  '"edge_to_low_um":null,' +
  '"extra_points_um":[],' +
  '"grasp_height_um":null,' +
  '"gripper_policy":null,' +
  '"kind":"gripper",' +
  '"max_grasp_width_um":null,' +
  '"physical_contact_um":[0,0,0],' +
  '"robot_id":"b601rs",' +
  '"tcp_offset_um":[0,0,0],' +
  '"tool_id":"default",' +
  '"v":1}';

/** Self-contained canonical fixture so tests never depend on sibling ../rebot-companion checkout (m3). */
const SOFT_FINRAY_TOOL_FIXTURE: ToolManifest = {
  id: 'soft_finray_gripper',
  name: 'Soft FinRay Parallel Gripper (Plan A)',
  kind: 'gripper',
  version: '1.0.0',
  description:
    'FinRay compliant fingers (332000195) on rigid mounts (332000196) bolted to stock B601-DM 2-SLIDER-FIX (10x15mm M3). +28.8mm tip extension, 3.6mm closed gap.',
  tool_xml: 'tool.xml',
  robots: ['b601dm'],
  attach_body: 'end_link',
  replace_bodies: ['finger_left', 'finger_right'],
  replace_geoms: [],
  replace_equalities: ['jaw_coupling'],
  replace_actuators: ['m7'],
  driven_joint: 'finray_jaw_left',
  coupled_joint: 'finray_jaw_right',
  actuator: 'm7_finray',
  motor_to_joint_scale: -0.007456140350877194,
  finger_geoms: [
    'finray_left_tip',
    'finray_left_body',
    'finray_right_tip',
    'finray_right_body',
  ],
  tcp_site: 'finray_tcp',
  tcp_offset: [0.0288, 0.0, 0.0],
  io: [],
  assets: [],
  armd: {
    extra_check_points_end_m: [
      [0.032, 0.082, 0.022],
      [0.032, 0.082, -0.022],
      [0.032, -0.082, 0.022],
      [0.032, -0.082, -0.022],
      [0.032, 0.0, 0.022],
      [0.032, 0.0, -0.022],
      [0.0, 0.082, 0.022],
      [0.0, 0.082, -0.022],
      [0.0, -0.082, 0.022],
      [0.0, -0.082, -0.022],
    ],
    physical_contact_end_m: [0.0288, 0.0, 0.0],
    contact_opening_m: 0.0036,
    dynamics: {
      mass_delta_kg: 0.035,
      com_moment_delta_nm: 0.018,
    },
    gripper_policy: {
      jaw_opening_nominal: [
        [-5.7, 0.0886],
        [0.0, 0.0036],
      ],
      holding_gap_rad: 0.3,
      holding_torque_nm: 0.0667,
      contact_torque_nm: 0.6,
      squeeze_rad: 0.15,
      max_close_torque_nm: 1.0,
    },
    grasp: {
      max_grasp_width_m: 0.075,
      grasp_height_m: 0.015,
      edge_to_low_m: null,
    },
  },
};

function readBundle(name: string): BundleFile {
  return JSON.parse(
    fs.readFileSync(path.join(BUNDLES_DIR, name, 'bundle.json'), 'utf8')
  ) as BundleFile;
}

function readOptionalCompanionTool(id: string): ToolManifest | null {
  const p = path.join(COMPANION_TOOLS_DIR, id, 'tool.json');
  if (!fs.existsSync(p)) return null;
  return JSON.parse(fs.readFileSync(p, 'utf8')) as ToolManifest;
}

interface MockNode {
  tagName: string;
  attrs: Record<string, string>;
  children: Array<MockNode | string>;
  disabled: boolean;
  className: string;
  listeners: Map<string, Array<(ev: any) => void>>;
  setAttribute(k: string, v: string): void;
  getAttribute(k: string): string | null;
  append(...items: Array<MockNode | string>): void;
  addEventListener(type: string, fn: (ev: any) => void): void;
  dispatchEvent(ev: { type: string; bubbles?: boolean }): boolean;
  click(): void;
  textContent: string;
}

function makeMockNode(tagName: string): MockNode {
  const attrs: Record<string, string> = {};
  const children: Array<MockNode | string> = [];
  const listeners = new Map<string, Array<(ev: any) => void>>();
  const node: MockNode = {
    tagName: tagName.toUpperCase(),
    attrs,
    children,
    disabled: false,
    className: '',
    listeners,
    setAttribute(k: string, v: string) {
      attrs[k] = String(v);
      if (k === 'class') node.className = String(v);
    },
    getAttribute(k: string) {
      return Object.prototype.hasOwnProperty.call(attrs, k) ? attrs[k] : null;
    },
    append(...items: Array<MockNode | string>) {
      children.push(...items);
    },
    addEventListener(type: string, fn: (ev: any) => void) {
      const list = listeners.get(type) ?? [];
      list.push(fn);
      listeners.set(type, list);
    },
    dispatchEvent(ev: { type: string; bubbles?: boolean }) {
      const eventObj = { target: node, ...ev };
      for (const fn of listeners.get(ev.type) ?? []) fn(eventObj);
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
      if (v) children.push(String(v));
    },
  };
  return node;
}

function withDom<T>(fn: () => T): T {
  const hadDoc = 'document' in globalThis;
  const origDoc = (globalThis as any).document;
  (globalThis as any).document = {
    documentElement: { lang: 'en' },
    createElement: (tag: string) => makeMockNode(tag),
  };
  try {
    return fn();
  } finally {
    if (hadDoc) (globalThis as any).document = origDoc;
    else delete (globalThis as any).document;
  }
}

function collectTestIds(root: MockNode): string[] {
  const ids: string[] = [];
  const visit = (n: MockNode) => {
    const tid = n.getAttribute('data-testid');
    if (tid) ids.push(tid);
    for (const c of n.children) if (typeof c !== 'string') visit(c);
  };
  visit(root);
  return ids;
}

function findTestId(root: MockNode, id: string): MockNode | undefined {
  let found: MockNode | undefined;
  const visit = (n: MockNode) => {
    if (found) return;
    if (n.getAttribute('data-testid') === id) {
      found = n;
      return;
    }
    for (const c of n.children) if (typeof c !== 'string') visit(c);
  };
  visit(root);
  return found;
}

function makeFakeWs(
  sentCommands: Array<{ path: string; body: any }>,
  counters?: { leases: number }
) {
  return class FakeWs {
    public static OPEN = 1;
    public static CLOSED = 3;
    public readyState = 1;
    public onopen: any = null;
    public onmessage: any = null;
    public onclose: any = null;
    public onerror: any = null;
    constructor(_url: string) {
      setTimeout(() => {
        this.onopen?.({});
        this.onmessage?.({ data: JSON.stringify({ type: 'epoch_sync', epoch_id: 1 }) });
      }, 0);
    }
    send(raw: string) {
      const msg = JSON.parse(raw);
      if (msg.type === 'acquire_lease') {
        if (counters) counters.leases += 1;
        setTimeout(() => {
          this.onmessage?.({
            data: JSON.stringify({
              type: 'lease_granted',
              seq: msg.seq,
              generation: 1,
              client_id: msg.client_id,
            }),
          });
        }, 0);
      } else if (msg.type === 'command') {
        sentCommands.push({ path: msg.path, body: msg.body });
        setTimeout(() => {
          if (msg.path.startsWith('/api/v1/action/')) {
            const actId = msg.request_id + 100;
            this.onmessage?.({
              data: JSON.stringify({
                type: 'command_ack',
                request_id: msg.request_id,
                ok: true,
                action_id: actId,
                duration_s: 0.01,
              }),
            });
            setTimeout(() => {
              this.onmessage?.({
                data: JSON.stringify({
                  positions: [0, 0, 0, 0, 0, 1.57, 0],
                  action: { id: actId, state: 'done', holding: true },
                }),
              });
            }, 0);
          } else {
            this.onmessage?.({
              data: JSON.stringify({ type: 'command_ack', request_id: msg.request_id, ok: true }),
            });
          }
        }, 0);
      } else if (msg.type === 'release_lease') {
        setTimeout(() => {
          this.onmessage?.({ data: JSON.stringify({ type: 'lease_released' }) });
        }, 0);
      }
    }
    close() {
      this.readyState = 3;
    }
  };
}

describe('Phase 3: Canonical Tool Digest, Bundle Sync, Dynamic Controls, Live Identity & Envelope', () => {
  it('computes exact cross-language canonical JSON and SHA-256 digest with immutable baseline, half-away-from-zero ties, and strict overlay/tcp parity (M9, M10, M11, M17, B10, m3)', async () => {
    const finrayManifest = SOFT_FINRAY_TOOL_FIXTURE;

    // Optional cross-repo check when sibling ../rebot-companion checkout is present (m3)
    const companionFinray = readOptionalCompanionTool('soft_finray_gripper');
    if (companionFinray) {
      expect(companionFinray.armd).toEqual(finrayManifest.armd);
    }

    // M10: immutable b601dm baseline (closed_rad/open_rad not needed from live schema)
    const json = canonicalToolConfigJson(finrayManifest, 'rebot_b601dm');
    expect(json).toBe(FINRAY_EXPECTED_JSON);

    const asyncDigest = await computeToolConfigDigest(finrayManifest, 'b601dm');
    const syncDigest = computeToolConfigDigestSync(finrayManifest, 'rebot_b601dm');
    expect(asyncDigest).toBe(FINRAY_EXPECTED_DIGEST);
    expect(syncDigest).toBe(FINRAY_EXPECTED_DIGEST);

    // Stock default on b601dm uses immutable baseline (including edge_to_low_um=2300, grasp_height_um=15000, holding_mode, max_lead_urad)
    const negZeroStock = canonicalToolConfigJson(
      { id: 'default', kind: 'gripper', tcp_offset: [-0.0, 0.0, -0.0] },
      'b601dm'
    );
    expect(negZeroStock).toBe(DEFAULT_EXPECTED_JSON);
    expect(computeToolConfigDigestSync({ id: 'default', kind: 'gripper' }, 'b601dm')).toBe(
      DEFAULT_EXPECTED_DIGEST
    );

    // M10 & M13: immutable so101/so100/b601rs baselines + holding_load_fraction_um sensitivity + inherited gripper pack
    expect(canonicalToolConfigJson({ id: 'default', kind: 'gripper' }, 'so-arm101')).toBe(
      SO101_DEFAULT_EXPECTED_JSON
    );
    expect(computeToolConfigDigestSync({ id: 'default', kind: 'gripper' }, 'so101')).toBe(
      SO101_DEFAULT_EXPECTED_DIGEST
    );
    expect(canonicalToolConfigJson({ id: 'default', kind: 'gripper' }, 'so-arm100')).toBe(
      SO100_DEFAULT_EXPECTED_JSON
    );
    expect(computeToolConfigDigestSync({ id: 'default', kind: 'gripper' }, 'so100')).toBe(
      SO100_DEFAULT_EXPECTED_DIGEST
    );
    const so101InheritedManifest: ToolManifest = {
      id: 'so101_inherited_gripper',
      kind: 'gripper',
      robots: ['so101'],
      tcp_offset: [0.02, 0.0, 0.0],
      armd: {
        gripper_policy: {
          jaw_opening_nominal: [
            [0.0, 0.0],
            [1.5, 0.07],
          ],
        },
      },
    };
    expect(canonicalToolConfigJson(so101InheritedManifest, 'so101')).toBe(
      SO101_INHERITED_GRIPPER_EXPECTED_JSON
    );
    expect(computeToolConfigDigestSync(so101InheritedManifest, 'so101')).toBe(
      SO101_INHERITED_GRIPPER_EXPECTED_DIGEST
    );
    // Major 7: non-stock SO-101 gripper omitting jaw_opening_nominal fails reachable opening check (< max_grasp_width_m 0.065)
    expect(() =>
      canonicalToolConfigJson(
        { id: 'so101_no_jaw', kind: 'gripper', tcp_offset: [0.02, 0, 0] },
        'so101'
      )
    ).toThrow(/reachable open width/);
    const so100InheritedManifest: ToolManifest = {
      id: 'so100_inherited_gripper',
      kind: 'gripper',
      robots: ['so100'],
      tcp_offset: [0.02, 0.0, 0.0],
      armd: {
        gripper_policy: {
          jaw_opening_nominal: [
            [0.0, 0.0],
            [1.5, 0.07],
          ],
        },
      },
    };
    expect(canonicalToolConfigJson(so100InheritedManifest, 'so100')).toBe(
      SO100_INHERITED_GRIPPER_EXPECTED_JSON
    );
    expect(computeToolConfigDigestSync(so100InheritedManifest, 'so100')).toBe(
      SO100_INHERITED_GRIPPER_EXPECTED_DIGEST
    );
    expect(computeToolConfigDigestSync(so100InheritedManifest, 'so-arm100')).toBe(
      SO100_INHERITED_GRIPPER_EXPECTED_DIGEST
    );
    const b601rsJson = canonicalToolConfigJson({ id: 'default', kind: 'gripper' }, 'b601rs');
    expect(b601rsJson).toBe(B601RS_NO_GRIPPER_EXPECTED_JSON);
    expect(JSON.parse(b601rsJson).gripper_policy).toBeNull();
    expect(computeToolConfigDigestSync({ id: 'default', kind: 'gripper' }, 'b601rs')).toBe(
      B601RS_NO_GRIPPER_EXPECTED_DIGEST
    );
    // Changing holding_load_fraction or settle_ms MUST change digest (M13, 5f1cfed)
    expect(
      computeToolConfigDigestSync(
        { id: 'default', kind: 'gripper' },
        'so101',
        { holding_load_fraction: 0.25 }
      )
    ).not.toBe(SO101_DEFAULT_EXPECTED_DIGEST);
    expect(
      computeToolConfigDigestSync(
        { id: 'default', kind: 'gripper' },
        'b601dm',
        { settle_ms: 600 }
      )
    ).not.toBe(DEFAULT_EXPECTED_DIGEST);
    expect(() =>
      computeToolConfigDigestSync({ id: 'default', kind: 'gripper' }, 'b601dm', { settle_ms: 0 })
    ).toThrow(/settle_ms/);

    // M9: exact fractional-part half-away-from-zero tie breaking, -0 normalization, and unified |x| <= 1_000_000_000 bounds
    expect(toMicroInt(0.0000005)).toBe(1);
    expect(toMicroInt(-0.0000005)).toBe(-1);
    expect(toMicroInt(-0.0)).toBe(0);
    expect(Object.is(toMicroInt(-0.0), -0)).toBe(false);
    expect(Object.is(toMicroInt(-0.0000001), -0)).toBe(false);
    expect(toMicroInt(1_000_000_000)).toBe(1_000_000_000_000_000);
    expect(toMicroInt(-1_000_000_000)).toBe(-1_000_000_000_000_000);
    expect(toMicroInt(4503599.62737)).toBe(4503599627370);
    expect(() => toMicroInt(1_000_000_000.000001)).toThrow(/out of range/);
    expect(() => toMicroInt(-1_000_000_000.000001)).toThrow(/out of range/);
    expect(() => toMicroInt(4503599627.370497)).toThrow(/out of range/);

    // M17: changing grasp_height_m or edge_to_low_m alters digest
    const changedGraspHeight = structuredClone(finrayManifest);
    changedGraspHeight.armd!.grasp!.grasp_height_m = 0.025;
    expect(computeToolConfigDigestSync(changedGraspHeight, 'b601dm')).not.toBe(FINRAY_EXPECTED_DIGEST);

    const changedEdgeToLow = structuredClone(finrayManifest);
    changedEdgeToLow.armd!.grasp!.edge_to_low_m = 0.005;
    expect(computeToolConfigDigestSync(changedEdgeToLow, 'b601dm')).not.toBe(FINRAY_EXPECTED_DIGEST);

    // M11: kind, attach_body, edge_to_low_m, and unknown overlay keys are strictly validated
    expect(() => validateArmdOverlay({ bogus: 1 })).toThrow(/Unknown key/);
    expect(() =>
      validateArmdOverlay({ grasp: { edge_to_low_m: 0.11 } })
    ).toThrow(/edge_to_low_m/);
    expect(() =>
      validateArmdOverlay({ grasp: { edge_to_low_m: -0.11 } })
    ).toThrow(/edge_to_low_m/);
    expect(() =>
      canonicalToolConfigJson({ id: 'bad_kind', kind: 'laser' }, 'b601dm')
    ).toThrow(/kind/);
    expect(() =>
      canonicalToolConfigJson({ id: 'bad_attach', kind: 'gripper', attach_body: 'link5' }, 'b601dm')
    ).toThrow(/attach_body/);
    expect(() =>
      validateArmdOverlay({
        gripper_policy: {
          closed_rad: 0.0,
          open_rad: -5.7,
          jaw_opening_nominal: [
            [-5.7, 0.0036],
            [0.0, 0.0886],
          ],
        },
      })
    ).toThrow(/inverted/);

    // Single-authority TCP rule: stock 'default' defaults to [0,0,0], while non-stock tools MUST declare explicit tcp_offset: [x, y, z]
    // (no XML <site> derivation in TypeScript).
    const xmlWithSite =
      '<mujoco><worldbody><body name="mount" pos="0.01 0 0"><site name="tip_tcp" pos="0.02 0.005 0"/></body></worldbody></mujoco>';
    expect(resolveEffectiveToolTcpOffset({ id: 'default' })).toEqual([0, 0, 0]);
    expect(
      resolveEffectiveToolTcpOffset(
        { id: 'explicit_zero_tcp', tcp_site: 'tip_tcp', tcp_offset: [0, 0, 0] },
        xmlWithSite
      )
    ).toEqual([0, 0, 0]);
    expect(
      resolveEffectiveToolTcpOffset({ id: 'explicit_tcp', tcp_offset: [0.03, 0.005, 0] }, xmlWithSite)
    ).toEqual([0.03, 0.005, 0]);
    expect(() =>
      resolveEffectiveToolTcpOffset({ id: 'omitted_tcp', tcp_site: 'tip_tcp' }, xmlWithSite)
    ).toThrow(/non-stock tool 'omitted_tcp' must declare explicit tcp_offset: \[x, y, z\]/);
    expect(() =>
      canonicalToolConfigJson({ id: 'omitted_tcp', kind: 'gripper', tcp_site: 'tip_tcp' }, 'b601dm', null, {
        toolXml: xmlWithSite,
      })
    ).toThrow(/non-stock tool 'omitted_tcp' must declare explicit tcp_offset: \[x, y, z\]/);
    expect(() =>
      resolveEffectiveToolTcpOffset({ id: 'missing_tcp_no_xml' }, null)
    ).toThrow(/non-stock tool 'missing_tcp_no_xml' must declare explicit tcp_offset: \[x, y, z\]/);
    expect(() =>
      resolveEffectiveToolTcpOffset({ id: 'oversize_tcp', tcp_offset: [0.35, 0, 0] })
    ).toThrow(/exceeds maximum/);
  });

  it('syncs soft_finray_gripper (with lossless armd overlay), wide_cup_gripper, and screwdriver into B601 bundles only', () => {
    const finrayManifest = SOFT_FINRAY_TOOL_FIXTURE;
    const b601Bundles = [
      'level1_coffee',
      'level2_speed',
      'level3_pcb',
      'level4_inspection',
      'level5_policy',
      'template_coffee',
      'template_pcb',
      'template_screwdriver',
    ];
    for (const name of b601Bundles) {
      const b = readBundle(name);
      expect(b.tool_packs?.soft_finray_gripper, `${name} missing soft_finray_gripper`).toBeDefined();
      expect(b.tool_packs?.soft_finray_gripper?.tool_manifest?.armd).toEqual(finrayManifest.armd);
      expect(b.tool_packs?.wide_cup_gripper?.tool_manifest?.tcp_offset).toEqual([0.022, 0, 0]);
      expect(b.tool_packs?.screwdriver?.tool_manifest?.tcp_offset).toEqual([0.05061, -0.068, 0]);
    }

    const so101Bundle = readBundle('template_so101_pick');
    expect(so101Bundle.tool_packs?.soft_finray_gripper).toBeUndefined();
  });

  it('dynamically discovers validated compatible tool_packs in Controls.ts and never falls back when declared tool_packs all fail (B12, M14)', () => {
    withDom(() => {
      const coffeeBundle = readBundle('level1_coffee');
      const discovered = resolveCompatibleBundleTools(coffeeBundle);
      expect(discovered.map((t) => t.id)).toContain('soft_finray_gripper');
      expect(discovered.map((t) => t.id)).toContain('wide_cup_gripper');

      const picked: string[] = [];
      const rootWithFinray = buildSlotControls('tool', {
        config: {
          toolId: 'default',
          speedScale: 0.3,
          linearSpeedMps: 0.04,
          keepoutActive: true,
        },
        controls: ALL_CONTROLS,
        availableTools: discovered.map((d) => d.id),
        bundle: coffeeBundle,
        disabled: false,
        onChange: (patch) => {
          if (patch.toolId) picked.push(patch.toolId);
        },
      }) as unknown as MockNode;

      const idsWith = collectTestIds(rootWithFinray);
      expect(idsWith).toContain('tool-select-soft_finray_gripper');
      findTestId(rootWithFinray, 'tool-select-soft_finray_gripper')!.click();
      expect(picked).toEqual(['soft_finray_gripper']);

      // Bundle omitting soft_finray_gripper (and filtering incompatible robot packs)
      const withoutFinrayBundle: BundleFile = {
        ...coffeeBundle,
        tool_packs: {
          default: coffeeBundle.tool_packs!.default,
          wide_cup_gripper: coffeeBundle.tool_packs!.wide_cup_gripper,
          so101_only: {
            tool_manifest: { id: 'so101_only', name: 'SO101 Only', robots: ['so101'] },
            tool_xml: '<mujoco><worldbody/></mujoco>',
          },
        },
      };
      const rootWithoutFinray = buildSlotControls('tool', {
        config: {
          toolId: 'default',
          speedScale: 0.3,
          linearSpeedMps: 0.04,
          keepoutActive: true,
        },
        controls: ALL_CONTROLS,
        availableTools: resolveCompatibleBundleTools(withoutFinrayBundle).map((d) => d.id),
        bundle: withoutFinrayBundle,
        disabled: false,
        onChange: () => {},
      }) as unknown as MockNode;

      const idsWithout = collectTestIds(rootWithoutFinray);
      expect(idsWithout).toEqual(['tool-select-default', 'tool-select-wide_cup_gripper']);
      expect(idsWithout).not.toContain('tool-select-soft_finray_gripper');
      expect(idsWithout).not.toContain('tool-select-so101_only');

      // M14 & B12: bundle declaring tool_packs where ALL packs are invalid/rejected (0 valid items)
      // MUST NOT fall back to TOOLS or re-inject rejected toolId
      const allRejectedBundle: BundleFile = {
        ...coffeeBundle,
        tool_id: 'bad_unverified_tool',
        tool_packs: {
          no_manifest: { tool_xml: '<mujoco><worldbody/></mujoco>' },
          bad_digest: {
            tool_manifest: {
              ...SOFT_FINRAY_TOOL_FIXTURE,
              config_digest: 'v1:' + '0'.repeat(64),
            } as any,
            tool_xml: '<mujoco><worldbody/></mujoco>',
          },
          bad_kind: {
            tool_manifest: { id: 'bad_kind', kind: 'plasma_torch', robots: ['b601dm'] },
            tool_xml: '<mujoco><worldbody/></mujoco>',
          },
        },
      };
      expect(resolveCompatibleBundleTools(allRejectedBundle)).toEqual([]);
      const rootAllRejected = buildSlotControls('tool', {
        config: {
          toolId: 'bad_unverified_tool',
          speedScale: 0.3,
          linearSpeedMps: 0.04,
          keepoutActive: true,
        },
        controls: ALL_CONTROLS,
        availableTools: [],
        bundle: allRejectedBundle,
        disabled: false,
        onChange: () => {},
      }) as unknown as MockNode;
      const rejectedIds = collectTestIds(rootAllRejected);
      expect(rejectedIds).toContain('tool-packs-empty-error');
      expect(rejectedIds.some((id) => id.startsWith('tool-select-'))).toBe(false);
    });
  });

  it('enforces B1 commissioning, B12 independent digest, B13 moveToPose gate, M8 wire validation, M13 sim-vs-hardware target, and M15 atomic preflight cache', async () => {
    const origFetch = globalThis.fetch;
    const origWs = (globalThis as any).WebSocket;
    const finrayManifest = SOFT_FINRAY_TOOL_FIXTURE;
    const coffeeBundle = readBundle('level1_coffee');
    const bundleWithFinray: BundleFile = {
      ...coffeeBundle,
      tool_id: 'soft_finray_gripper',
      tool_manifest: finrayManifest,
    };

    const sentCommands: Array<{ path: string; body: any }> = [];
    const wsCounters = { leases: 0 };
    let schemaResponder = (): any => ({
      robot: 'b601dm',
      profile_id: 'rebot_b601dm',
      dof: 7,
      capabilities: { poses: true, place: true, grasp: true },
      active_tool: {
        schema_version: 1,
        id: 'soft_finray_gripper',
        is_stock: false,
        kind: 'gripper',
        tcp_offset_m: [0.0288, 0.0, 0.0],
        config_digest: FINRAY_EXPECTED_DIGEST,
        pack_digest: null,
        commissioning_required: true,
      },
    });
    let sandboxStateResponder = (): any => ({
      mode: 'armd',
      active_scene: bundleWithFinray.scene_id,
      active_tool: 'soft_finray_gripper',
    });

    (globalThis as any).WebSocket = makeFakeWs(sentCommands, wsCounters);
    globalThis.fetch = (async (url: RequestInfo | URL) => {
      const u = String(url);
      if (u.includes('/api/v1/safety/describe')) {
        return {
          ok: true,
          status: 200,
          json: async () => ({ device: { follower: 'b601dm', dof: 7 } }),
        } as Response;
      }
      if (u.includes('/api/v1/sandbox/state')) {
        return {
          ok: true,
          status: 200,
          json: async () => sandboxStateResponder(),
        } as Response;
      }
      if (u.includes('/api/v1/observation/schema')) {
        return { ok: true, status: 200, json: async () => schemaResponder() } as Response;
      }
      if (u.includes('/api/v1/observation')) {
        return {
          ok: true,
          status: 200,
          json: async () => ({ epoch_id: 1, safety_state: 'idle', positions: [0, 0, 0, 0, 0, 1.57, 0] }),
        } as Response;
      }
      if (u.includes('/api/v1/detection/trigger')) {
        return {
          ok: true,
          status: 200,
          json: async () => ({
            frame_id: 1,
            ts_ms: 100,
            detections: [{ label: 'cup', score: 0.95, box_norm: [0.3, 0.3, 0.5, 0.5] }],
          }),
        } as Response;
      }
      if (u.includes('/api/v1/action/grasp')) {
        return { ok: true, status: 200, json: async () => ({ reachable: true }) } as Response;
      }
      return { ok: true, status: 200, json: async () => ({ ok: true }) } as Response;
    }) as typeof fetch;

    try {
      const adapter = new ArmdLiveAdapter();
      await adapter.init('./', { apiBaseUrl: 'http://192.168.42.1:8765' });
      await adapter.loadBundle(bundleWithFinray, 42);
      const cfg = {
        toolId: 'soft_finray_gripper',
        speedScale: 0.3,
        linearSpeedMps: 0.04,
        keepoutActive: false,
      };
      await adapter.setConfig(cfg);
      const blocks = [
        { id: 'm1', kind: 'move_pose' as const, pose: 'scan', speed_scale: 0.3 },
      ];

      // 1. B1: commissioning_required: true MUST be rejected BEFORE lease acquisition / motion!
      const uncommissioned = await adapter.runSandboxBlocksLive(blocks, cfg);
      expect(uncommissioned.success).toBe(false);
      expect(uncommissioned.code).toBe('COMMISSIONING_REQUIRED');
      expect(wsCounters.leases).toBe(0);
      expect(sentCommands.length).toBe(0);

      // M15: Because the above preflight failed, remoteBundleNeedsSync MUST remain true!
      // Verify by switching remote active_scene to something else; retry must still detect scene drift.
      const prevStateFn = sandboxStateResponder;
      sandboxStateResponder = () => ({
        mode: 'armd',
        active_scene: 'drifted_other_scene',
        active_tool: 'soft_finray_gripper',
      });
      schemaResponder = () => ({
        robot: 'b601dm',
        profile_id: 'rebot_b601dm',
        dof: 7,
        capabilities: { poses: true, place: true, grasp: true },
        active_tool: {
          schema_version: 1,
          id: 'soft_finray_gripper',
          is_stock: false,
          kind: 'gripper',
          tcp_offset_m: [0.0288, 0.0, 0.0],
          config_digest: FINRAY_EXPECTED_DIGEST,
          pack_digest: null,
          commissioning_required: false,
        },
      });
      const sceneDriftAfterFail = await adapter.runSandboxBlocksLive(blocks, cfg);
      expect(sceneDriftAfterFail.success).toBe(false);
      expect(sceneDriftAfterFail.code).toBe('PLAN_STALE');
      expect(sceneDriftAfterFail.message).toContain('drifted_other_scene');
      expect(wsCounters.leases).toBe(0);
      sandboxStateResponder = prevStateFn;

      // B13: moveToPose preview also rejects commissioning_required=true with 0 lease / 0 torque / 0 motion
      schemaResponder = () => ({
        robot: 'b601dm',
        profile_id: 'rebot_b601dm',
        dof: 7,
        active_tool: {
          schema_version: 1,
          id: 'soft_finray_gripper',
          is_stock: false,
          kind: 'gripper',
          tcp_offset_m: [0.0288, 0.0, 0.0],
          config_digest: FINRAY_EXPECTED_DIGEST,
          pack_digest: null,
          commissioning_required: true,
        },
      });
      await expect(adapter.moveToPose('scan', 0.25)).rejects.toThrow(/commissioning/i);
      expect(wsCounters.leases).toBe(0);
      expect(sentCommands.length).toBe(0);

      // Commissioned (commissioning_required: false) + matching id + digest passes!
      schemaResponder = () => ({
        robot: 'b601dm',
        profile_id: 'rebot_b601dm',
        dof: 7,
        capabilities: { poses: true, place: true, grasp: true },
        active_tool: {
          schema_version: 1,
          id: 'soft_finray_gripper',
          is_stock: false,
          kind: 'gripper',
          tcp_offset_m: [0.0288, 0.0, 0.0],
          config_digest: FINRAY_EXPECTED_DIGEST,
          pack_digest: null,
          commissioning_required: false,
        },
      });
      const ok1 = await adapter.runSandboxBlocksLive(blocks, cfg);
      expect(ok1.success).toBe(true);
      expect(sentCommands.length).toBeGreaterThan(0);

      // 2. Cached reuse path MUST re-verify schema and reject digest drift
      sentCommands.length = 0;
      wsCounters.leases = 0;
      schemaResponder = () => ({
        robot: 'b601dm',
        dof: 7,
        active_tool: {
          schema_version: 1,
          id: 'soft_finray_gripper',
          is_stock: false,
          kind: 'gripper',
          tcp_offset_m: [0.0288, 0.0, 0.0],
          config_digest: 'v1:' + 'f'.repeat(64),
          pack_digest: null,
          commissioning_required: false,
        },
      });
      const mismatchCached = await adapter.runSandboxBlocksLive(blocks, cfg);
      expect(mismatchCached.success).toBe(false);
      expect(mismatchCached.code).toBe('PLAN_STALE');
      expect(mismatchCached.message).toContain('config_digest');
      expect(wsCounters.leases).toBe(0);
      expect(sentCommands.length).toBe(0);

      // B13: moveToPose rejects digest mismatch with 0 lease / 0 torque / 0 motion
      await expect(adapter.moveToPose('scan', 0.25)).rejects.toThrow(/config_digest/);
      expect(wsCounters.leases).toBe(0);
      expect(sentCommands.length).toBe(0);

      // 3. M8: Malformed active_tool payloads ({}, bad version, non-boolean, bad digest, NaN offset, omitted even for default) reject
      const malformedPayloads = [
        {},
        {
          schema_version: 2,
          id: 'default',
          is_stock: true,
          kind: 'gripper',
          tcp_offset_m: [0, 0, 0],
          config_digest: DEFAULT_EXPECTED_DIGEST,
          commissioning_required: false,
        },
        {
          schema_version: 1,
          id: 'default',
          is_stock: 'true',
          kind: 'gripper',
          tcp_offset_m: [0, 0, 0],
          config_digest: DEFAULT_EXPECTED_DIGEST,
          commissioning_required: false,
        },
        {
          schema_version: 1,
          id: 'default',
          is_stock: true,
          kind: 'gripper',
          tcp_offset_m: [0.5, 0, 0],
          config_digest: DEFAULT_EXPECTED_DIGEST,
          commissioning_required: false,
        },
        {
          schema_version: 1,
          id: 'default',
          is_stock: true,
          kind: 'gripper',
          tcp_offset_m: [0, 0, 0],
          config_digest: 'bad-digest',
          commissioning_required: false,
        },
      ];
      for (const badAt of malformedPayloads) {
        schemaResponder = () => ({ robot: 'b601dm', dof: 7, active_tool: badAt });
        const res = await adapter.runSandboxBlocksLive(blocks, { ...cfg, toolId: 'default' });
        expect(res.success).toBe(false);
        expect(res.code).toBe('PLAN_STALE');
        expect(wsCounters.leases).toBe(0);
      }

      // Omitted active_tool rejected for BOTH non-stock and stock default
      schemaResponder = () => ({ robot: 'b601dm', dof: 7, capabilities: { poses: true } });
      const legacyNonStock = await adapter.runSandboxBlocksLive(blocks, cfg);
      expect(legacyNonStock.success).toBe(false);
      expect(legacyNonStock.code).toBe('PLAN_STALE');
      const legacyStock = await adapter.runSandboxBlocksLive(blocks, { ...cfg, toolId: 'default' });
      expect(legacyStock.success).toBe(false);
      expect(legacyStock.code).toBe('PLAN_STALE');
      const legacyRunCycle = await adapter.runCycle();
      expect(legacyRunCycle.success).toBe(false);
      expect(legacyRunCycle.code).toBe('PLAN_STALE');
      await expect(adapter.moveToPose('scan', 0.25)).rejects.toThrow(/active_tool/);
      expect(wsCounters.leases).toBe(0);
      expect(sentCommands.length).toBe(0);

      // 4. B12: Fresh non-stock adapter WITHOUT local manifest MUST reject even if schema returns valid active_tool!
      const noManifestAdapter = new ArmdLiveAdapter();
      await noManifestAdapter.init('./', { apiBaseUrl: 'http://192.168.42.1:8765' });
      schemaResponder = () => ({
        robot: 'b601dm',
        dof: 7,
        active_tool: {
          schema_version: 1,
          id: 'soft_finray_gripper',
          is_stock: false,
          kind: 'gripper',
          tcp_offset_m: [0.0288, 0.0, 0.0],
          config_digest: FINRAY_EXPECTED_DIGEST,
          pack_digest: null,
          commissioning_required: false,
        },
      });
      const noManifestRes = await noManifestAdapter.runSandboxBlocksLive(blocks, cfg);
      expect(noManifestRes.success).toBe(false);
      expect(noManifestRes.code).toBe('PLAN_STALE');
      expect(noManifestRes.message).toContain('tool_manifest');
      expect((noManifestAdapter as any).confirmedToolIdentity).toBeNull();
      await expect(
        noManifestAdapter.moveToPose('scan', 0.25, { expectedToolId: 'soft_finray_gripper' })
      ).rejects.toThrow(/tool_manifest/);
      expect(wsCounters.leases).toBe(0);
      await noManifestAdapter.destroy();

      // B12: Stale manifest.config_digest that disagrees with manifest contents is rejected
      const staleManifestBundle: BundleFile = {
        ...coffeeBundle,
        tool_id: 'soft_finray_gripper',
        tool_manifest: {
          ...finrayManifest,
          config_digest: 'v1:' + 'e'.repeat(64),
        } as any,
      };
      const staleManifestAdapter = new ArmdLiveAdapter();
      await staleManifestAdapter.init('./', { apiBaseUrl: 'http://192.168.42.1:8765' });
      await staleManifestAdapter.loadBundle(staleManifestBundle, 42);
      const staleDigestRes = await staleManifestAdapter.runSandboxBlocksLive(blocks, cfg);
      expect(staleDigestRes.success).toBe(false);
      expect(staleDigestRes.code).toBe('PLAN_STALE');
      expect(staleDigestRes.message).toContain('recomputed');
      expect(wsCounters.leases).toBe(0);
      await staleManifestAdapter.destroy();

      // 5. M13: Positively identified simulation sandbox allows sandbox tool switch even when supervisor schema reports stock default
      globalThis.fetch = (async (url: RequestInfo | URL) => {
        const u = String(url);
        if (u.includes('/api/v1/safety/describe')) {
          return {
            ok: true,
            status: 200,
            json: async () => ({ device: { follower: 'sim', dof: 7 } }),
          } as Response;
        }
        if (u.includes('/api/v1/sandbox/activate')) {
          return { ok: true, status: 200, json: async () => ({ ok: true }) } as Response;
        }
        if (u.includes('/api/v1/sandbox/state')) {
          return {
            ok: true,
            status: 200,
            json: async () => ({
              mode: 'sim',
              active_scene: bundleWithFinray.scene_id,
              active_tool: 'soft_finray_gripper',
            }),
          } as Response;
        }
        if (u.includes('/api/v1/sandbox/bundle')) {
          return {
            ok: true,
            status: 200,
            json: async () => ({
              mode: 'sim',
              robot: 'b601dm',
              active_scene: bundleWithFinray.scene_id,
              active_tool: 'soft_finray_gripper',
              tool_manifest: finrayManifest,
            }),
          } as Response;
        }
        if (u.includes('/api/v1/observation/schema')) {
          return {
            ok: true,
            status: 200,
            json: async () => ({
              robot: 'b601dm',
              dof: 7,
              active_tool: {
                schema_version: 1,
                id: 'default',
                is_stock: true,
                kind: 'gripper',
                tcp_offset_m: [0, 0, 0],
                config_digest: DEFAULT_EXPECTED_DIGEST,
                pack_digest: null,
                commissioning_required: false,
              },
            }),
          } as Response;
        }
        if (u.includes('/api/v1/observation')) {
          return {
            ok: true,
            status: 200,
            json: async () => ({ epoch_id: 1, safety_state: 'idle', positions: [0, 0, 0, 0, 0, 1.57, 0] }),
          } as Response;
        }
        return { ok: true, status: 200, json: async () => ({ ok: true }) } as Response;
      }) as typeof fetch;

      const simAdapter = new ArmdLiveAdapter();
      await simAdapter.init('./', { apiBaseUrl: 'http://127.0.0.1:8765' });
      await simAdapter.loadBundle(bundleWithFinray, 42);
      await simAdapter.setConfig(cfg);
      sentCommands.length = 0;
      const simOk = await simAdapter.runSandboxBlocksLive(blocks, cfg);
      expect(simOk.success).toBe(true);
      expect(sentCommands.length).toBeGreaterThan(0);

      // M13 negative: mismatched sandbox tool is still rejected in sim mode
      sentCommands.length = 0;
      const simMismatch = await simAdapter.runSandboxBlocksLive(blocks, { ...cfg, toolId: 'wide_cup_gripper' });
      expect(simMismatch.success).toBe(false);
      expect(simMismatch.code).toBe('PLAN_STALE');
      expect(sentCommands.length).toBe(0);
      await simAdapter.destroy();

      await adapter.destroy();
    } finally {
      globalThis.fetch = origFetch;
      (globalThis as any).WebSocket = origWs;
    }
  });

  it('enforces M12 envelope transaction: updates separate permanent/payload layers on success and preserves prior model, weld, envelope, and path on rejection', async () => {
    const publicWasmPath = path.resolve(process.cwd(), 'public/wasm/armd_core.wasm');
    const wasmBytes = fs.readFileSync(publicWasmPath);
    const armdCore = await ArmdCoreWasm.loadFromBytes(wasmBytes);
    armdCore.initProfileSync('b601dm');

    const envelopeCalls: Array<{
      tcpOffset: [number, number, number];
      permanentPoints: [number, number, number][];
      transientPoints: [number, number, number][];
    }> = [];
    const origSetEnvelope = armdCore.setToolEnvelopeSync.bind(armdCore);
    armdCore.setToolEnvelopeSync = (
      tcpOffset: [number, number, number],
      permanentPointsEndM: [number, number, number][] = [],
      transientPayloadPointsEndM: [number, number, number][] = []
    ) => {
      envelopeCalls.push({
        tcpOffset: [...tcpOffset] as [number, number, number],
        permanentPoints: permanentPointsEndM.map((p) => [...p] as [number, number, number]),
        transientPoints: transientPayloadPointsEndM.map((p) => [...p] as [number, number, number]),
      });
      return origSetEnvelope(tcpOffset, permanentPointsEndM, transientPayloadPointsEndM);
    };

    const worker = new PhysicsEngineWorker();
    (worker as any).armdCore = armdCore;

    const finrayManifest = SOFT_FINRAY_TOOL_FIXTURE;
    const pcbBundle = readBundle('level3_pcb');
    const finrayBundle: BundleFile = {
      ...pcbBundle,
      tool_id: 'soft_finray_gripper',
      tool_manifest: finrayManifest,
    };
    (worker as any).currentBundle = finrayBundle;
    (worker as any).activeToolId = 'soft_finray_gripper';

    const expectedFinrayPermanent = [
      ...(finrayManifest.armd!.extra_check_points_end_m!),
      finrayManifest.armd!.physical_contact_end_m!,
    ];

    // 1. Permanent points only (empty transient payload)
    (worker as any).syncToolEnvelope(finrayManifest, []);
    expect(envelopeCalls).toHaveLength(1);
    expect(envelopeCalls[0].tcpOffset).toEqual([0.0288, 0, 0]);
    expect(envelopeCalls[0].permanentPoints).toEqual(expectedFinrayPermanent);
    expect(envelopeCalls[0].transientPoints).toEqual([]);

    // 2. Payload engage sends permanent and transient payload points separately
    const payloadCorners: [number, number, number][] = [
      [0.03, 0.022, 0.005],
      [-0.03, -0.022, 0.005],
    ];
    (worker as any).syncToolEnvelope(finrayManifest, payloadCorners);
    expect(envelopeCalls).toHaveLength(2);
    expect(envelopeCalls[1].permanentPoints).toEqual(expectedFinrayPermanent);
    expect(envelopeCalls[1].transientPoints).toEqual(payloadCorners);

    // 3. Payload release restores permanent tool points with empty transient payload
    (worker as any).data = { eq_active: { 0: 1 } };
    (worker as any).suctionWelds = { pcb: 0 };
    (worker as any).attachedObject = 'pcb';
    (worker as any).io = { vacuum_engaged: true };
    (worker as any).releaseSuction();
    expect(envelopeCalls).toHaveLength(3);
    expect(envelopeCalls[2].permanentPoints).toEqual(expectedFinrayPermanent);
    expect(envelopeCalls[2].transientPoints).toEqual([]);
    expect((worker as any).data.eq_active[0]).toBe(0);
    expect((worker as any).attachedObject).toBeNull();
    expect((worker as any).io.vacuum_engaged).toBe(false);

    // 4. M12 Negative: Plan a valid Cartesian path on the accepted FinRay envelope, then attempt
    //    (a) malformed corner point, (b) real WASM rejection (>16 check points) + WASM-rejected check during suction release,
    //    and (c) WASM-rejected envelope during hotSwapTool. Prior model, weld, envelope & path MUST remain unchanged!
    const q0 = [0.0, -1.167, -1.565, 1.435, 0.0, Math.PI / 2];
    const fkBefore = armdCore.fkPoseSync(q0, true);
    expect(fkBefore.ok).toBe(true);
    const planBefore = armdCore.planCartesianSync({
      q0_motor: q0,
      j7: 0,
      goal: { xyz: [fkBefore.xyz![0] + 0.02, fkBefore.xyz![1], fkBefore.xyz![2]] },
      speed_mps: 0.05,
      include_tool_tcp: true,
    });
    expect(planBefore.ok).toBe(true);
    const pathId = planBefore.path_id!;
    const wsBefore = armdCore.checkWorkspaceSync(q0);

    // 4a. Malformed corner point MUST throw (never silently dropped)
    expect(() =>
      (worker as any).syncToolEnvelope(
        {
          ...finrayManifest,
          armd: {
            ...finrayManifest.armd,
            extra_check_points_end_m: [[0.01, Number.NaN, 0]],
          },
        },
        []
      )
    ).toThrow(/finite/);

    // 4a-real: Real WASM rejection when transient envelope exceeds WASM limit keeps prior workspace & path intact
    const tooManyPayloadCorners = Array.from({ length: 20 }, (_, i) => [0.01 + i * 0.002, 0.02, 0.01] as [number, number, number]);
    expect(() => (worker as any).syncToolEnvelope(finrayManifest, tooManyPayloadCorners)).toThrow(
      /check points|TOOL_ENVELOPE_REJECTED|INVALID_COMMAND/
    );
    expect(armdCore.checkWorkspaceSync(q0)).toEqual(wsBefore);
    expect(armdCore.samplePathSync(pathId, 0.01).ok).toBe(true);

    // 4b. WASM rejection during releaseSuction keeps weld, attachedObject, vacuum_engaged, envelope, and path intact
    const tooManyPoints = Array.from({ length: 28 }, (_, i) => [0.01 + i * 0.002, 0.02, 0.01]);
    (worker as any).data = { eq_active: { 0: 1 } };
    (worker as any).suctionWelds = { pcb: 0 };
    (worker as any).attachedObject = 'pcb';
    (worker as any).io = { vacuum_engaged: true };
    (worker as any).currentBundle = {
      ...finrayBundle,
      tool_packs: {
        soft_finray_gripper: {
          tool_manifest: {
            ...finrayManifest,
            armd: { ...finrayManifest.armd, extra_check_points_end_m: tooManyPoints },
          },
        },
      },
    };
    const prevSetEnv = armdCore.setToolEnvelopeSync;
    armdCore.setToolEnvelopeSync = () => ({
      ok: false,
      code: 'INVALID_COMMAND',
      message: 'check points exceed limit 32',
    });
    expect(() => (worker as any).releaseSuction()).toThrow(/exceed limit 32|exceed max 32|TOOL_ENVELOPE_REJECTED/);
    expect((worker as any).data.eq_active[0]).toBe(1);
    expect((worker as any).attachedObject).toBe('pcb');
    expect((worker as any).io.vacuum_engaged).toBe(true);
    expect(armdCore.checkWorkspaceSync(q0)).toEqual(wsBefore);
    expect(armdCore.samplePathSync(pathId, 0.01).ok).toBe(true);

    // 4c. hotSwapTool rejection preserves prior model, data, activeToolId, manifest, envelope, and path
    const sentinelModel = { id: 'prior_model' };
    const sentinelData = { id: 'prior_data', eq_active: { 0: 1 } };
    (worker as any).model = sentinelModel;
    (worker as any).data = sentinelData;
    (worker as any).activeToolId = 'soft_finray_gripper';
    (worker as any).currentBundle = {
      ...finrayBundle,
      tool_packs: {
        ...finrayBundle.tool_packs,
        bad_env_tool: {
          tool_manifest: {
            ...finrayManifest,
            id: 'bad_env_tool',
            armd: {
              ...finrayManifest.armd,
              extra_check_points_end_m: Array.from({ length: 25 }, (_, i) => [0.01 + i * 0.002, 0.02, 0.01]),
            },
          },
          tool_xml: finrayBundle.tool_packs!.soft_finray_gripper!.tool_xml,
        },
      },
    };
    (worker as any).mujoco = {
      FS: {
        mkdirTree: () => {},
        writeFile: () => {},
        unlink: () => {},
        rmdir: () => {},
        stat: () => ({}),
        readdir: () => [],
        isDir: () => false,
      },
      MjModel: { loadFromXML: () => ({ delete: () => {} }) },
      MjData: class { delete() {} },
      mj_forward: () => {},
    };

    await expect(worker.hotSwapTool('bad_env_tool')).rejects.toThrow(/exceed.*16|exceeds? limit 32|TOOL_ENVELOPE_REJECTED/);
    armdCore.setToolEnvelopeSync = prevSetEnv;
    expect((worker as any).model).toBe(sentinelModel);
    expect((worker as any).data).toBe(sentinelData);
    expect((worker as any).activeToolId).toBe('soft_finray_gripper');
    expect((worker as any).currentBundle.tool_manifest).toEqual(finrayManifest);
    expect(armdCore.checkWorkspaceSync(q0)).toEqual(wsBefore);
    expect(armdCore.samplePathSync(pathId, 0.01).ok).toBe(true);
  });

  it('enforces B01 unknown-follower hardware gate, M03 post-success scene & sim-pack drift, and M08 strict wire identity', async () => {
    const origFetch = globalThis.fetch;
    const origWs = (globalThis as any).WebSocket;
    const finrayManifest = SOFT_FINRAY_TOOL_FIXTURE;
    const coffeeBundle = readBundle('level1_coffee');
    const bundleWithFinray: BundleFile = {
      ...coffeeBundle,
      tool_id: 'soft_finray_gripper',
      tool_manifest: finrayManifest,
    };
    const blocks = [{ id: 'm1', kind: 'move_pose' as const, pose: 'scan', speed_scale: 0.3 }];
    const cfg = {
      toolId: 'soft_finray_gripper',
      speedScale: 0.3,
      linearSpeedMps: 0.04,
      keepoutActive: false,
    };

    try {
      // 1. B01: follower probe unavailable (null) + sandbox/state says mode=sim + matching active_tool
      //    + mismatching hardware digest MUST reject BEFORE lease acquisition (0 lease / 0 torque / 0 motion)
      const sentB01: Array<{ path: string; body: any }> = [];
      const b01Counters = { leases: 0 };
      (globalThis as any).WebSocket = makeFakeWs(sentB01, b01Counters);
      globalThis.fetch = (async (url: RequestInfo | URL) => {
        const u = String(url);
        if (u.includes('/api/v1/safety/describe')) {
          return { ok: false, status: 503, json: async () => ({ error: 'unavailable' }) } as Response;
        }
        if (u.includes('/api/v1/sandbox/state')) {
          return {
            ok: true,
            status: 200,
            json: async () => ({
              mode: 'sim',
              active_scene: bundleWithFinray.scene_id,
              active_tool: 'soft_finray_gripper',
            }),
          } as Response;
        }
        if (u.includes('/api/v1/observation/schema')) {
          return {
            ok: true,
            status: 200,
            json: async () => ({
              robot: 'b601dm',
              dof: 7,
              active_tool: {
                schema_version: 1,
                id: 'soft_finray_gripper',
                is_stock: false,
                kind: 'gripper',
                tcp_offset_m: [0.0288, 0.0, 0.0],
                config_digest: 'v1:' + '9'.repeat(64),
                pack_digest: null,
                commissioning_required: false,
              },
            }),
          } as Response;
        }
        return { ok: true, status: 200, json: async () => ({ ok: true }) } as Response;
      }) as typeof fetch;

      const b01Adapter = new ArmdLiveAdapter();
      await b01Adapter.init('./', { apiBaseUrl: 'http://127.0.0.1:8765' });
      expect(b01Adapter.getFollower()).toBeNull();
      await b01Adapter.loadBundle(bundleWithFinray, 42);
      const b01Run = await b01Adapter.runSandboxBlocksLive(blocks, cfg);
      expect(b01Run.success).toBe(false);
      expect(b01Run.code).toBe('PLAN_STALE');
      expect(b01Run.message).toContain('config_digest');
      expect(b01Counters.leases).toBe(0);
      expect(sentB01).toHaveLength(0);
      await expect(b01Adapter.moveToPose('scan', 0.25)).rejects.toThrow(/config_digest/);
      expect(b01Counters.leases).toBe(0);
      expect(sentB01).toHaveLength(0);
      await b01Adapter.destroy();

      // 2. M03: Post-success scene drift + sim same-ID replacement pack + missing sandbox & schema identity
      let simStatePayload: any = {
        mode: 'sim',
        active_scene: bundleWithFinray.scene_id,
        active_tool: 'soft_finray_gripper',
      };
      let simBundlePayload: any = {
        mode: 'sim',
        robot: 'b601dm',
        active_scene: bundleWithFinray.scene_id,
        active_tool: 'soft_finray_gripper',
        scene_digest: 'sha256:' + '1'.repeat(64),
        tool_digest: 'sha256:' + '2'.repeat(64),
        tool_manifest: finrayManifest,
      };
      let simSchemaPayload: any = {
        robot: 'b601dm',
        dof: 7,
        active_tool: {
          schema_version: 1,
          id: 'default',
          is_stock: true,
          kind: 'gripper',
          tcp_offset_m: [0, 0, 0],
          config_digest: DEFAULT_EXPECTED_DIGEST,
          pack_digest: null,
          commissioning_required: false,
        },
      };
      const sentM03: Array<{ path: string; body: any }> = [];
      const m03Counters = { leases: 0 };
      (globalThis as any).WebSocket = makeFakeWs(sentM03, m03Counters);
      globalThis.fetch = (async (url: RequestInfo | URL) => {
        const u = String(url);
        if (u.includes('/api/v1/safety/describe')) {
          return {
            ok: true,
            status: 200,
            json: async () => ({ device: { follower: 'sim', dof: 7 } }),
          } as Response;
        }
        if (u.includes('/api/v1/sandbox/activate')) {
          return { ok: true, status: 200, json: async () => ({ ok: true }) } as Response;
        }
        if (u.includes('/api/v1/sandbox/state')) {
          return { ok: true, status: 200, json: async () => simStatePayload } as Response;
        }
        if (u.includes('/api/v1/sandbox/bundle')) {
          return { ok: true, status: 200, json: async () => simBundlePayload } as Response;
        }
        if (u.includes('/api/v1/observation/schema')) {
          return { ok: true, status: 200, json: async () => simSchemaPayload } as Response;
        }
        if (u.includes('/api/v1/observation')) {
          return {
            ok: true,
            status: 200,
            json: async () => ({ epoch_id: 1, safety_state: 'idle', positions: [0, 0, 0, 0, 0, 1.57, 0] }),
          } as Response;
        }
        return { ok: true, status: 200, json: async () => ({ ok: true }) } as Response;
      }) as typeof fetch;

      const m03Adapter = new ArmdLiveAdapter();
      await m03Adapter.init('./', { apiBaseUrl: 'http://127.0.0.1:8765' });
      await m03Adapter.loadBundle(bundleWithFinray, 42);
      await m03Adapter.setConfig(cfg);

      // First dispatch passes and publishes cache
      const firstOk = await m03Adapter.runSandboxBlocksLive(blocks, cfg);
      expect(firstOk.success).toBe(true);
      expect(m03Counters.leases).toBe(1);

      // Post-success same-ID replacement tool pack (tool_digest changes) -> MUST reject!
      m03Counters.leases = 0;
      sentM03.length = 0;
      simBundlePayload = {
        ...simBundlePayload,
        tool_digest: 'sha256:' + '3'.repeat(64),
      };
      const replacedPackRes = await m03Adapter.runSandboxBlocksLive(blocks, cfg);
      expect(replacedPackRes.success).toBe(false);
      expect(replacedPackRes.code).toBe('PLAN_STALE');
      expect(m03Counters.leases).toBe(0);

      // Post-success remote scene drift -> MUST reject!
      simBundlePayload = { ...simBundlePayload, tool_digest: 'sha256:' + '2'.repeat(64) };
      simStatePayload = { ...simStatePayload, active_scene: 'drifted_scene' };
      const driftedSceneRes = await m03Adapter.runSandboxBlocksLive(blocks, cfg);
      expect(driftedSceneRes.success).toBe(false);
      expect(driftedSceneRes.code).toBe('PLAN_STALE');
      expect(m03Counters.leases).toBe(0);

      // Missing both sandbox active_tool and valid schema active_tool -> MUST reject (never fall through)
      const noBundleSimAdapter = new ArmdLiveAdapter();
      await noBundleSimAdapter.init('./', { apiBaseUrl: 'http://127.0.0.1:8765' });
      simStatePayload = { mode: 'sim', active_scene: bundleWithFinray.scene_id };
      simSchemaPayload = { robot: 'b601dm', dof: 7 };
      const missingBothRes = await noBundleSimAdapter.runSandboxBlocksLive(blocks, cfg);
      expect(missingBothRes.success).toBe(false);
      expect(missingBothRes.code).toBe('PLAN_STALE');
      await noBundleSimAdapter.destroy();
      await m03Adapter.destroy();

      // 2b. M03 (R3): Disappearance of previously verified remote manifest / pack_digest -> PLAN_STALE,
      //     and missing remote tool_xml is NEVER substituted by local tool_xml
      const sentM03R3: Array<{ path: string; body: any }> = [];
      const m03R3Counters = { leases: 0 };
      let m03R3BundlePayload: any = {
        mode: 'sim',
        robot: 'b601dm',
        active_scene: bundleWithFinray.scene_id,
        active_tool: 'soft_finray_gripper',
        tool_manifest: finrayManifest,
      };
      (globalThis as any).WebSocket = makeFakeWs(sentM03R3, m03R3Counters);
      globalThis.fetch = (async (url: RequestInfo | URL) => {
        const u = String(url);
        if (u.includes('/api/v1/safety/describe')) {
          return {
            ok: true,
            status: 200,
            json: async () => ({ device: { follower: 'sim', dof: 7 } }),
          } as Response;
        }
        if (u.includes('/api/v1/sandbox/activate')) {
          return { ok: true, status: 200, json: async () => ({ ok: true }) } as Response;
        }
        if (u.includes('/api/v1/sandbox/state')) {
          return {
            ok: true,
            status: 200,
            json: async () => ({
              mode: 'sim',
              active_scene: bundleWithFinray.scene_id,
              active_tool: 'soft_finray_gripper',
            }),
          } as Response;
        }
        if (u.includes('/api/v1/sandbox/bundle')) {
          return { ok: true, status: 200, json: async () => m03R3BundlePayload } as Response;
        }
        if (u.includes('/api/v1/observation/schema')) {
          return { ok: true, status: 200, json: async () => simSchemaPayload } as Response;
        }
        if (u.includes('/api/v1/observation')) {
          return {
            ok: true,
            status: 200,
            json: async () => ({ epoch_id: 1, safety_state: 'idle', positions: [0, 0, 0, 0, 0, 1.57, 0] }),
          } as Response;
        }
        return { ok: true, status: 200, json: async () => ({ ok: true }) } as Response;
      }) as typeof fetch;

      const m03R3Adapter = new ArmdLiveAdapter();
      await m03R3Adapter.init('./', { apiBaseUrl: 'http://127.0.0.1:8765' });
      await m03R3Adapter.loadBundle(bundleWithFinray, 42);
      await m03R3Adapter.setConfig(cfg);
      const m03Ok1 = await m03R3Adapter.runSandboxBlocksLive(blocks, cfg);
      expect(m03Ok1.success).toBe(true);
      expect(m03R3Counters.leases).toBe(1);

      // Remove previously verified remote tool_manifest (now null, no pack_digest) -> MUST reject as PLAN_STALE!
      m03R3Counters.leases = 0;
      sentM03R3.length = 0;
      m03R3BundlePayload = {
        mode: 'sim',
        robot: 'b601dm',
        active_scene: bundleWithFinray.scene_id,
        active_tool: 'soft_finray_gripper',
        tool_manifest: null,
        tool_digest: null,
      };
      const manifestDisappeared = await m03R3Adapter.runSandboxBlocksLive(blocks, cfg);
      expect(manifestDisappeared.success).toBe(false);
      expect(manifestDisappeared.code).toBe('PLAN_STALE');
      expect(m03R3Counters.leases).toBe(0);
      expect(sentM03R3).toHaveLength(0);

      // Non-stock manifest omitting tcp_offset MUST be rejected with PLAN_STALE even when local bundle has tool_xml
      const localXmlManifest = {
        ...finrayManifest,
        tcp_offset: undefined,
        tcp_site: 'finray_tcp',
      };
      const localXmlBundle: BundleFile = {
        ...bundleWithFinray,
        tool_manifest: localXmlManifest,
        tool_packs: {
          ...bundleWithFinray.tool_packs,
          soft_finray_gripper: {
            tool_manifest: localXmlManifest,
            tool_xml: '<mujoco><worldbody><body name="m"><site name="finray_tcp" pos="0.0288 0 0"/></body></worldbody></mujoco>',
          },
        },
      };
      const xmlNoFallbackAdapter = new ArmdLiveAdapter();
      await xmlNoFallbackAdapter.init('./', { apiBaseUrl: 'http://127.0.0.1:8765' });
      await xmlNoFallbackAdapter.loadBundle(localXmlBundle, 42);
      await xmlNoFallbackAdapter.setConfig(cfg);
      m03R3BundlePayload = {
        mode: 'sim',
        robot: 'b601dm',
        active_scene: localXmlBundle.scene_id,
        active_tool: 'soft_finray_gripper',
        tool_manifest: localXmlManifest,
        tool_xml: null,
      };
      const missingRemoteXmlRes = await xmlNoFallbackAdapter.runSandboxBlocksLive(blocks, cfg);
      expect(missingRemoteXmlRes.success).toBe(false);
      expect(missingRemoteXmlRes.code).toBe('PLAN_STALE');
      expect(missingRemoteXmlRes.message).toMatch(/tcp_offset/);
      await xmlNoFallbackAdapter.destroy();
      await m03R3Adapter.destroy();

      // 2b-R4 (M03): First non-stock sim dispatch MUST establish independent remote evidence!
      // Both absent remote tool_manifest (with no expected pack_digest) and incomplete remote tool_manifest
      // (missing robot, id, kind, or tcp_offset) MUST fail with PLAN_STALE BEFORE lease acquisition (0 leases / 0 motion).
      const m03FirstCounters = { leases: 0 };
      const sentM03First: Array<{ path: string; body: any }> = [];
      let m03FirstBundlePayload: any = {
        mode: 'sim',
        robot: 'b601dm',
        active_scene: bundleWithFinray.scene_id,
        active_tool: 'soft_finray_gripper',
      };
      (globalThis as any).WebSocket = makeFakeWs(sentM03First, m03FirstCounters);
      globalThis.fetch = (async (url: RequestInfo | URL) => {
        const u = String(url);
        if (u.includes('/api/v1/safety/describe')) {
          return { ok: true, status: 200, json: async () => ({ device: { follower: 'sim', dof: 7 } }) } as Response;
        }
        if (u.includes('/api/v1/sandbox/activate')) {
          return { ok: true, status: 200, json: async () => ({ ok: true }) } as Response;
        }
        if (u.includes('/api/v1/sandbox/state')) {
          return {
            ok: true,
            status: 200,
            json: async () => ({
              mode: 'sim',
              active_scene: bundleWithFinray.scene_id,
              active_tool: 'soft_finray_gripper',
            }),
          } as Response;
        }
        if (u.includes('/api/v1/sandbox/bundle')) {
          return { ok: true, status: 200, json: async () => m03FirstBundlePayload } as Response;
        }
        if (u.includes('/api/v1/observation/schema')) {
          return {
            ok: true,
            status: 200,
            json: async () => ({
              robot: 'b601dm',
              dof: 7,
              active_tool: {
                schema_version: 1,
                id: 'default',
                is_stock: true,
                kind: 'gripper',
                tcp_offset_m: [0, 0, 0],
                config_digest: DEFAULT_EXPECTED_DIGEST,
                pack_digest: null,
                commissioning_required: false,
              },
            }),
          } as Response;
        }
        return { ok: true, status: 200, json: async () => ({ ok: true }) } as Response;
      }) as typeof fetch;

      const m03FirstCases: Array<{ label: string; payload: any }> = [
        {
          label: 'absent remote tool_manifest and no pack_digest',
          payload: {
            mode: 'sim',
            robot: 'b601dm',
            active_scene: bundleWithFinray.scene_id,
            active_tool: 'soft_finray_gripper',
          },
        },
        {
          label: 'incomplete remote bundle missing robot',
          payload: {
            mode: 'sim',
            active_scene: bundleWithFinray.scene_id,
            active_tool: 'soft_finray_gripper',
            tool_manifest: finrayManifest,
          },
        },
        {
          label: 'incomplete remote tool_manifest missing id',
          payload: {
            mode: 'sim',
            robot: 'b601dm',
            active_scene: bundleWithFinray.scene_id,
            active_tool: 'soft_finray_gripper',
            tool_manifest: { ...finrayManifest, id: undefined },
          },
        },
        {
          label: 'incomplete remote tool_manifest missing kind',
          payload: {
            mode: 'sim',
            robot: 'b601dm',
            active_scene: bundleWithFinray.scene_id,
            active_tool: 'soft_finray_gripper',
            tool_manifest: { ...finrayManifest, kind: undefined },
          },
        },
        {
          label: 'incomplete remote tool_manifest missing tcp_offset',
          payload: {
            mode: 'sim',
            robot: 'b601dm',
            active_scene: bundleWithFinray.scene_id,
            active_tool: 'soft_finray_gripper',
            tool_manifest: { ...finrayManifest, tcp_offset: undefined },
          },
        },
      ];

      for (const tc of m03FirstCases) {
        m03FirstBundlePayload = tc.payload;
        const freshSimAdapter = new ArmdLiveAdapter();
        await freshSimAdapter.init('./', { apiBaseUrl: 'http://127.0.0.1:8765' });
        await freshSimAdapter.loadBundle(bundleWithFinray, 42);
        await freshSimAdapter.setConfig(cfg);
        const res = await freshSimAdapter.runSandboxBlocksLive(blocks, cfg);
        expect(res.success, tc.label).toBe(false);
        expect(res.code, tc.label).toBe('PLAN_STALE');
        expect((freshSimAdapter as any).confirmedSimIdentity, tc.label).toBeNull();
        expect(m03FirstCounters.leases, tc.label).toBe(0);
        expect(sentM03First, tc.label).toHaveLength(0);
        await expect(freshSimAdapter.moveToPose('scan', 0.25)).rejects.toMatchObject({
          code: 'PLAN_STALE',
        });
        expect(m03FirstCounters.leases, tc.label).toBe(0);
        expect(sentM03First, tc.label).toHaveLength(0);
        await freshSimAdapter.destroy();
      }

      // 2c. B01 (R3): Same-URL sim-to-hardware backend restart MUST re-probe safety/describe on every dispatch,
      //     switch out of sim shortcut, and reject mismatched hardware tool with 0 lease / 0 torque / 0 motion
      let restartFollower = 'sim';
      const sentRestart: Array<{ path: string; body: any }> = [];
      const restartCounters = { leases: 0 };
      (globalThis as any).WebSocket = makeFakeWs(sentRestart, restartCounters);
      globalThis.fetch = (async (url: RequestInfo | URL) => {
        const u = String(url);
        if (u.includes('/api/v1/safety/describe')) {
          return {
            ok: true,
            status: 200,
            json: async () => ({ device: { follower: restartFollower, dof: 7 } }),
          } as Response;
        }
        if (u.includes('/api/v1/sandbox/activate')) {
          return { ok: true, status: 200, json: async () => ({ ok: true }) } as Response;
        }
        if (u.includes('/api/v1/sandbox/state')) {
          return {
            ok: true,
            status: 200,
            json: async () => ({
              mode: 'sim',
              active_scene: bundleWithFinray.scene_id,
              active_tool: 'soft_finray_gripper',
            }),
          } as Response;
        }
        if (u.includes('/api/v1/sandbox/bundle')) {
          return {
            ok: true,
            status: 200,
            json: async () => ({
              mode: 'sim',
              robot: 'b601dm',
              active_scene: bundleWithFinray.scene_id,
              active_tool: 'soft_finray_gripper',
              tool_manifest: finrayManifest,
            }),
          } as Response;
        }
        if (u.includes('/api/v1/observation/schema')) {
          return {
            ok: true,
            status: 200,
            json: async () => ({
              robot: 'b601dm',
              dof: 7,
              active_tool: {
                schema_version: 1,
                id: 'default',
                is_stock: true,
                kind: 'gripper',
                tcp_offset_m: [0, 0, 0],
                config_digest: DEFAULT_EXPECTED_DIGEST,
                pack_digest: null,
                commissioning_required: false,
              },
            }),
          } as Response;
        }
        if (u.includes('/api/v1/observation')) {
          return {
            ok: true,
            status: 200,
            json: async () => ({ epoch_id: 1, safety_state: 'idle', positions: [0, 0, 0, 0, 0, 1.57, 0] }),
          } as Response;
        }
        return { ok: true, status: 200, json: async () => ({ ok: true }) } as Response;
      }) as typeof fetch;

      const restartAdapter = new ArmdLiveAdapter();
      await restartAdapter.init('./', { apiBaseUrl: 'http://127.0.0.1:8765' });
      await restartAdapter.loadBundle(bundleWithFinray, 42);
      await restartAdapter.setConfig(cfg);
      const firstSimDispatch = await restartAdapter.runSandboxBlocksLive(blocks, cfg);
      expect(firstSimDispatch.success).toBe(true);
      expect(restartCounters.leases).toBe(1);

      // Same URL daemon restarts as real hardware ('b601dm') with mismatched active_tool ('default' vs 'soft_finray_gripper')
      restartFollower = 'b601dm';
      restartCounters.leases = 0;
      sentRestart.length = 0;
      const afterRestartBlocks = await restartAdapter.runSandboxBlocksLive(blocks, cfg);
      expect(afterRestartBlocks.success).toBe(false);
      expect(afterRestartBlocks.code).toBe('PLAN_STALE');
      expect(restartCounters.leases).toBe(0);
      expect(sentRestart).toHaveLength(0);

      const afterRestartCycle = await restartAdapter.runCycle();
      expect(afterRestartCycle.success).toBe(false);
      expect(afterRestartCycle.code).toBe('PLAN_STALE');
      expect(restartCounters.leases).toBe(0);
      expect(sentRestart).toHaveLength(0);

      await expect(restartAdapter.moveToPose('scan', 0.25)).rejects.toThrow(/does not match|PLAN_STALE/);
      expect(restartCounters.leases).toBe(0);
      expect(sentRestart).toHaveLength(0);
      await restartAdapter.destroy();

      // 2d. B01 (R4): Overlapping lagging probeDevice() returning stale 'sim' during await sandbox/state
      //     MUST NOT hijack a dispatch whose fresh safety/describe probe already observed hardware 'b601dm'.
      //     Assert both runSandboxBlocksLive and moveToPose run hardware preflight, reject tool mismatch, and send 0 lease / 0 torque / 0 motion.
      const sentRace: Array<{ path: string; body: any }> = [];
      const raceCounters = { leases: 0 };
      let holdNextProbeDescribe = false;
      let resolveLaggingProbeDescribe: ((res: Response) => void) | null = null;
      let activeProbePromise: Promise<any> | null = null;
      (globalThis as any).WebSocket = makeFakeWs(sentRace, raceCounters);
      globalThis.fetch = (async (url: RequestInfo | URL) => {
        const u = String(url);
        if (u.includes('/api/v1/safety/describe')) {
          if (holdNextProbeDescribe) {
            holdNextProbeDescribe = false;
            return await new Promise<Response>((resolve) => {
              resolveLaggingProbeDescribe = resolve;
            });
          }
          return {
            ok: true,
            status: 200,
            json: async () => ({ device: { follower: 'b601dm', dof: 7 } }),
          } as Response;
        }
        if (u.includes('/api/v1/sandbox/state')) {
          if (resolveLaggingProbeDescribe && activeProbePromise) {
            const resolveFn = resolveLaggingProbeDescribe;
            resolveLaggingProbeDescribe = null;
            resolveFn({
              ok: true,
              status: 200,
              json: async () => ({ device: { follower: 'sim', dof: 7 } }),
            } as Response);
            await activeProbePromise;
            activeProbePromise = null;
          }
          return {
            ok: true,
            status: 200,
            json: async () => ({
              mode: 'sim',
              active_scene: bundleWithFinray.scene_id,
              active_tool: 'soft_finray_gripper',
            }),
          } as Response;
        }
        if (u.includes('/api/v1/sandbox/bundle')) {
          return {
            ok: true,
            status: 200,
            json: async () => ({
              mode: 'sim',
              robot: 'b601dm',
              active_scene: bundleWithFinray.scene_id,
              active_tool: 'soft_finray_gripper',
              tool_manifest: finrayManifest,
            }),
          } as Response;
        }
        if (u.includes('/api/v1/observation/schema')) {
          return {
            ok: true,
            status: 200,
            json: async () => ({
              robot: 'b601dm',
              dof: 7,
              active_tool: {
                schema_version: 1,
                id: 'default',
                is_stock: true,
                kind: 'gripper',
                tcp_offset_m: [0, 0, 0],
                config_digest: DEFAULT_EXPECTED_DIGEST,
                pack_digest: null,
                commissioning_required: false,
              },
            }),
          } as Response;
        }
        if (u.includes('/api/v1/poses')) {
          return { ok: true, status: 200, json: async () => ({ poses: [] }) } as Response;
        }
        if (u.includes('/api/v1/workspace/keepout')) {
          return { ok: true, status: 200, json: async () => ({ boxes: [] }) } as Response;
        }
        if (u.includes('/api/v1/observation')) {
          return {
            ok: true,
            status: 200,
            json: async () => ({ epoch_id: 1, safety_state: 'idle', positions: [0, 0, 0, 0, 0, 1.57, 0] }),
          } as Response;
        }
        return { ok: true, status: 200, json: async () => ({ ok: true }) } as Response;
      }) as typeof fetch;

      const raceAdapter = new ArmdLiveAdapter();
      await raceAdapter.init('./', { apiBaseUrl: 'http://127.0.0.1:8765' });
      await raceAdapter.loadBundle(bundleWithFinray, 42);
      await raceAdapter.setConfig(cfg);

      // Start lagging probeDevice() (sim) before runSandboxBlocksLive (b601dm), resolve it during await sandbox/state
      holdNextProbeDescribe = true;
      activeProbePromise = raceAdapter.probeDevice();
      const raceRun = await raceAdapter.runSandboxBlocksLive(blocks, cfg);
      expect(raceAdapter.getFollower()).toBe('sim');
      expect(raceRun.success).toBe(false);
      expect(raceRun.code).toBe('PLAN_STALE');
      expect(raceRun.message).toContain("Active armd tool 'default' does not match");
      expect(raceCounters.leases).toBe(0);
      expect(sentRace).toHaveLength(0);

      // Repeat the same concurrent race on moveToPose
      holdNextProbeDescribe = true;
      activeProbePromise = raceAdapter.probeDevice();
      await expect(raceAdapter.moveToPose('scan', 0.25)).rejects.toMatchObject({
        code: 'PLAN_STALE',
      });
      expect(raceAdapter.getFollower()).toBe('sim');
      expect(raceCounters.leases).toBe(0);
      expect(sentRace).toHaveLength(0);
      await raceAdapter.destroy();

      // 3. M08: Strict wire identity validation parity in parseActiveToolInfo
      const m08Adapter = new ArmdLiveAdapter();
      const parseAt = (raw: unknown) => (m08Adapter as any).parseActiveToolInfo(raw);
      expect(
        parseAt({
          schema_version: 1,
          id: ' default ',
          is_stock: true,
          kind: 'gripper',
          tcp_offset_m: [0, 0, 0],
          config_digest: DEFAULT_EXPECTED_DIGEST,
          pack_digest: null,
          commissioning_required: false,
        })
      ).toBeNull();
      expect(
        parseAt({
          schema_version: 1,
          id: 'bad.tool!',
          is_stock: false,
          kind: 'gripper',
          tcp_offset_m: [0, 0, 0],
          config_digest: FINRAY_EXPECTED_DIGEST,
          pack_digest: null,
          commissioning_required: false,
        })
      ).toBeNull();
      expect(
        parseAt({
          schema_version: 1,
          id: 'soft_finray_gripper',
          is_stock: false,
          kind: 'Gripper',
          tcp_offset_m: [0, 0, 0],
          config_digest: FINRAY_EXPECTED_DIGEST,
          pack_digest: null,
          commissioning_required: false,
        })
      ).toBeNull();
      expect(
        parseAt({
          schema_version: 1,
          id: 'soft_finray_gripper',
          is_stock: false,
          kind: 'gripper',
          tcp_offset_m: [0, 0, 0],
          config_digest: FINRAY_EXPECTED_DIGEST,
          pack_digest: 'bad-pack-digest',
          commissioning_required: false,
        })
      ).toBeNull();
      expect(
        parseAt({
          schema_version: 1,
          id: 'soft_finray_gripper',
          is_stock: true,
          kind: 'gripper',
          tcp_offset_m: [0, 0, 0],
          config_digest: FINRAY_EXPECTED_DIGEST,
          pack_digest: null,
          commissioning_required: false,
        })
      ).toBeNull();
      expect(
        parseAt({
          schema_version: 1,
          id: 'default',
          is_stock: false,
          kind: 'gripper',
          tcp_offset_m: [0, 0, 0],
          config_digest: DEFAULT_EXPECTED_DIGEST,
          pack_digest: null,
          commissioning_required: false,
        })
      ).toBeNull();
      expect(
        parseAt({
          schema_version: 1,
          id: 'soft_finray_gripper',
          is_stock: false,
          kind: 'gripper',
          tcp_offset_m: [0.0288, 0, 0],
          config_digest: FINRAY_EXPECTED_DIGEST,
          pack_digest: 'sha256:' + 'a'.repeat(64),
          commissioning_required: false,
        })
      ).not.toBeNull();
    } finally {
      globalThis.fetch = origFetch;
      (globalThis as any).WebSocket = origWs;
    }
  });

  it('enforces M01 real WASM permanent-corner planning, M02 hotSwapTool VFS/mount rollback, and M04 default stock reservation', async () => {
    // 1. M01: Real pinned WASM changes planCartesianSync legality solely from one permanent tool corner
    const publicWasmPath = path.resolve(process.cwd(), 'public/wasm/armd_core.wasm');
    const wasmBytes = fs.readFileSync(publicWasmPath);
    const armdCore = await ArmdCoreWasm.loadFromBytes(wasmBytes);
    armdCore.versionSync();
    armdCore.initProfileSync('b601dm');

    const q0 = [0.0, -1.167, -1.565, 1.435, 0.0, Math.PI / 2];
    const fk = armdCore.fkPoseSync(q0, false);
    expect(fk.ok).toBe(true);
    const goal = { xyz: [fk.xyz![0] + 0.02, fk.xyz![1], fk.xyz![2]] as [number, number, number] };
    armdCore.setKeepoutSync([
      { name: 'finray_side_guard', min_m: [0.302, 0.06, 0.0], max_m: [0.40, 0.14, 0.35] },
    ]);

    expect(armdCore.setToolEnvelopeSync([0, 0, 0], [], []).ok).toBe(true);
    const planWithoutPerm = armdCore.planCartesianSync({ q0_motor: q0, j7: 0, goal, speed_mps: 0.05 });
    expect(planWithoutPerm.ok).toBe(true);

    // One single permanent tool corner intersecting finray_side_guard MUST flip planner to WORKSPACE_VIOLATION
    expect(armdCore.setToolEnvelopeSync([0, 0, 0], [[0.032, 0.082, 0.022]], []).ok).toBe(true);
    const planWithOnePermCorner = armdCore.planCartesianSync({ q0_motor: q0, j7: 0, goal, speed_mps: 0.05 });
    expect(planWithOnePermCorner.ok).toBe(false);
    expect(planWithOnePermCorner.code).toBe('WORKSPACE_VIOLATION');

    // Full FinRay permanent envelope (10 points -> packed to 8 outer corners) also reaches planner and catches finray_side_guard
    expect(
      armdCore.setToolEnvelopeSync(
        [0.0288, 0, 0],
        SOFT_FINRAY_TOOL_FIXTURE.armd!.extra_check_points_end_m!,
        []
      ).ok
    ).toBe(true);
    const planWithFullFinray = armdCore.planCartesianSync({ q0_motor: q0, j7: 0, goal, speed_mps: 0.05 });
    expect(planWithFullFinray.ok).toBe(false);
    expect(planWithFullFinray.code).toBe('WORKSPACE_VIOLATION');

    // M01 (R3): Narrow keepout box containing ONLY a discarded original point ([0.032, 0.0, 0.022], y=0)
    // and NONE of the 8 AABB outer corners (y=+/-0.082) MUST still trigger WORKSPACE_VIOLATION!
    armdCore.setKeepoutSync([
      { name: 'narrow_center_post', min_m: [0.302, -0.01, 0.25], max_m: [0.35, 0.01, 0.32] },
    ]);
    const planWithNarrowCenterPost = armdCore.planCartesianSync({ q0_motor: q0, j7: 0, goal, speed_mps: 0.05 });
    expect(planWithNarrowCenterPost.ok).toBe(false);
    expect(planWithNarrowCenterPost.code).toBe('WORKSPACE_VIOLATION');
    // Verify checkWorkspaceSync at the goal pose also flags the discarded center point
    armdCore.setKeepoutSync([]);
    const clearGoalPlan = armdCore.planCartesianSync({ q0_motor: q0, j7: 0, goal, speed_mps: 0.05 });
    expect(clearGoalPlan.ok).toBe(true);
    armdCore.setKeepoutSync([
      { name: 'narrow_center_post', min_m: [0.302, -0.01, 0.25], max_m: [0.35, 0.01, 0.32] },
    ]);
    const wsAtGoal = armdCore.checkWorkspaceSync(clearGoalPlan.last_q!);
    expect(wsAtGoal.ok).toBe(true);
    expect(wsAtGoal.violated).toBe(true);

    // M01 (R4): Malformed / NaN / Inf / over-norm points in an overflowing (>8 points) envelope
    // MUST be rejected BEFORE AABB compression or state mutation, leaving prior envelope intact.
    const priorWs = armdCore.checkWorkspaceSync(clearGoalPlan.last_q!);
    const priorPlan = armdCore.planCartesianSync({ q0_motor: q0, j7: 0, goal, speed_mps: 0.05 });
    const baseOverflowPoints: [number, number, number][] = [
      [0.032, 0.082, 0.022],
      [0.032, 0.082, -0.022],
      [0.032, -0.082, 0.022],
      [0.032, -0.082, -0.022],
      [0.0, 0.082, 0.022],
      [0.0, 0.082, -0.022],
      [0.0, -0.082, 0.022],
      [0.0, -0.082, -0.022],
      [0.016, 0.0, 0.01],
    ];
    const malformedCases: Array<[number, number, number][]> = [
      [...baseOverflowPoints, [0.01, Number.NaN, 0.0]],
      [...baseOverflowPoints, [Number.POSITIVE_INFINITY, 0.0, 0.0]],
      [...baseOverflowPoints, [0.55, 0.0, 0.0]],
    ];
    for (const badPts of malformedCases) {
      const badPerm = armdCore.setToolEnvelopeSync([0.0288, 0, 0], badPts, []);
      expect(badPerm.ok).toBe(false);
      expect(badPerm.code).toBe('INVALID_COMMAND');
      expect(armdCore.checkWorkspaceSync(clearGoalPlan.last_q!)).toEqual(priorWs);
      expect(armdCore.planCartesianSync({ q0_motor: q0, j7: 0, goal, speed_mps: 0.05 }).ok).toBe(
        priorPlan.ok
      );

      const badTransient = armdCore.setToolEnvelopeSync([0.0288, 0, 0], baseOverflowPoints, [badPts[badPts.length - 1]]);
      expect(badTransient.ok).toBe(false);
      expect(badTransient.code).toBe('INVALID_COMMAND');
      expect(armdCore.checkWorkspaceSync(clearGoalPlan.last_q!)).toEqual(priorWs);
    }

    // 2. M02: hotSwapTool failure during XML staging or MjModel load rolls back newly committed mount & VFS state
    const worker = new PhysicsEngineWorker();
    (worker as any).armdCore = armdCore;
    const coffeeBundle = readBundle('level1_coffee');
    const vfsFiles = new Map<string, Uint8Array | string>();
    const vfsDirs = new Set<string>(['/working', '/working/packs', '/working/staging']);
    const fakeMj: any = {
      FS: {
        mkdirTree: (dir: string) => {
          vfsDirs.add(dir);
        },
        mkdir: (dir: string) => {
          vfsDirs.add(dir);
        },
        writeFile: (p: string, data: any) => {
          vfsFiles.set(p, data);
        },
        unlink: (p: string) => {
          vfsFiles.delete(p);
        },
        rmdir: (d: string) => {
          vfsDirs.delete(d);
        },
        stat: (p: string) => {
          if (vfsDirs.has(p)) return { mode: 0o040755 };
          if (vfsFiles.has(p)) return { mode: 0o100644, size: 10 };
          throw new Error('ENOENT');
        },
        readdir: (d: string) => {
          const prefix = d.endsWith('/') ? d : `${d}/`;
          const children = new Set<string>();
          for (const k of [...vfsDirs, ...vfsFiles.keys()]) {
            if (k.startsWith(prefix)) {
              const rest = k.slice(prefix.length);
              if (rest && !rest.includes('/')) children.add(rest);
            }
          }
          return ['.', '..', ...children];
        },
        isDir: (mode: number) => (mode & 0o040000) !== 0,
      },
      MjModel: { loadFromXML: () => ({ delete: () => {} }) },
      MjData: class { delete() {} },
      mj_forward: () => {},
    };
    (worker as any).mujoco = fakeMj;
    const priorMount = {
      kind: 'tool' as const,
      id: 'default',
      digest: 'prior',
      mountDir: '/working/packs/tool/default/prior',
      files: [],
      fileDigests: {},
    };
    (worker as any).activeToolMount = priorMount;
    (worker as any).activeToolId = 'default';
    (worker as any).currentBundle = {
      ...coffeeBundle,
      tool_packs: {
        ...coffeeBundle.tool_packs,
        bad_stage_tool: {
          tool_manifest: { ...SOFT_FINRAY_TOOL_FIXTURE, id: 'bad_stage_tool' },
          tool_xml: coffeeBundle.tool_packs!.soft_finray_gripper!.tool_xml,
        },
      },
    };
    const origStage = (worker as any).stageXmlToIsolatedTx;
    (worker as any).stageXmlToIsolatedTx = () => {
      throw new Error('INJECTED_STAGING_FAILURE');
    };
    await expect(worker.hotSwapTool('bad_stage_tool')).rejects.toThrow(/INJECTED_STAGING_FAILURE/);
    (worker as any).stageXmlToIsolatedTx = origStage;
    expect((worker as any).activeToolMount).toBe(priorMount);
    expect((worker as any).activeToolId).toBe('default');
    expect((worker as any).mountedPacks.size).toBe(0);
    expect(Array.from(vfsFiles.keys())).toEqual([]);

    // M02 (R3): Inject failure inside FS.writeFile during real stageXmlToIsolatedTx;
    // VFS directories and files before vs after MUST be identical (0 leaked staging dirs).
    const dirsBeforeWriteFail = Array.from(vfsDirs).sort();
    const filesBeforeWriteFail = Array.from(vfsFiles.keys()).sort();
    const origWriteFile = fakeMj.FS.writeFile;
    fakeMj.FS.writeFile = (p: string, data: any) => {
      if (p.includes('/working/staging/')) {
        throw new Error('INJECTED_VFS_WRITE_FAILURE');
      }
      return origWriteFile(p, data);
    };
    await expect(worker.hotSwapTool('bad_stage_tool')).rejects.toThrow(/INJECTED_VFS_WRITE_FAILURE/);
    fakeMj.FS.writeFile = origWriteFile;
    expect(Array.from(vfsDirs).sort()).toEqual(dirsBeforeWriteFail);
    expect(Array.from(vfsFiles.keys()).sort()).toEqual(filesBeforeWriteFail);

    // 3. M04: Reject custom content masquerading as stock 'default'
    expect(() =>
      canonicalToolConfigJson({ id: 'default', kind: 'gripper', armd: {} }, 'b601dm')
    ).toThrow(/armd/);
    expect(() =>
      canonicalToolConfigJson({ id: 'default', kind: 'suction' }, 'b601dm')
    ).toThrow(/gripper/);
    expect(() =>
      validateReservedDefaultTool({ toolPreset: 'suction' })
    ).toThrow(/non-stock preset/);
    expect(() =>
      validateReservedDefaultTool({ toolXml: '<mujoco><worldbody/></mujoco>' })
    ).toThrow(/custom tool_xml/);

    const poisonedBundle: BundleFile = {
      ...coffeeBundle,
      tool_packs: {
        default: {
          tool_preset: 'suction',
          tool_xml: '<mujoco><worldbody/></mujoco>',
          tool_manifest: { id: 'default', kind: 'suction', tcp_offset: [0.05, 0, 0] },
        },
        wide_cup_gripper: coffeeBundle.tool_packs!.wide_cup_gripper,
      },
    };
    const compatibleTools = resolveCompatibleBundleTools(poisonedBundle);
    expect(compatibleTools.map((t) => t.id)).not.toContain('default');
    expect(compatibleTools.map((t) => t.id)).toContain('wide_cup_gripper');

    (worker as any).currentBundle = poisonedBundle;
    (worker as any).activeToolId = 'wide_cup_gripper';
    await expect(worker.hotSwapTool('default')).rejects.toThrow(/Reserved tool 'default'|Stock tool 'default'/);
  });

  it('enforces Blocker 1 endpoint race, Major 1-3 preflight/wizard parity, Major 4-6 atomic rollback & path rejection, Major 7-10 & Minor 1-4', async () => {
    const finrayManifest = SOFT_FINRAY_TOOL_FIXTURE;
    const coffeeBundle = readBundle('level1_coffee');
    const bundleWithFinray: BundleFile = {
      ...coffeeBundle,
      tool_id: 'soft_finray_gripper',
      tool_manifest: finrayManifest,
    };
    const blocks = [{ id: 'm1', kind: 'move_pose' as const, pose: 'scan', speed_scale: 0.3 }];
    const cfg = {
      toolId: 'soft_finray_gripper',
      speedScale: 0.3,
      linearSpeedMps: 0.04,
      keepoutActive: false,
    };

    // 1. Major 8, 9, 10 & Rust contract parity (deny_unknown_fields + stream_contact_speed_urad_s)
    // Major 8: explicit null in armd.gripper_policy preserves baseline defaults
    const finrayWithNullPolicyFields: ToolManifest = {
      ...finrayManifest,
      armd: {
        ...finrayManifest.armd,
        gripper_policy: {
          ...finrayManifest.armd!.gripper_policy,
          holding_gap_rad: null,
          contact_torque_nm: null,
        },
      },
    };
    expect(computeToolConfigDigestSync(finrayWithNullPolicyFields, 'b601dm')).toBe(
      FINRAY_EXPECTED_DIGEST
    );

    // Major 9: single-field override violating inherited baseline constraints is rejected
    expect(() =>
      canonicalToolConfigJson(
        {
          id: 'bad_contact_torque',
          kind: 'gripper',
          tcp_offset: [0.02, 0, 0],
          armd: { gripper_policy: { contact_torque_nm: 1.1 } },
        },
        'b601dm'
      )
    ).toThrow(/contact_torque_nm/);
    expect(() =>
      validateArmdOverlay(
        { gripper_policy: { contact_torque_nm: 1.1 } },
        {
          kind: 'gripper',
          baseGripperPolicy: { max_close_torque_nm: 1.0, contact_torque_nm: 0.6 },
        }
      )
    ).toThrow(/contact_torque_nm/);
    expect(() =>
      canonicalToolConfigJson(
        {
          id: 'bad_max_close',
          kind: 'gripper',
          tcp_offset: [0.02, 0, 0],
          armd: { gripper_policy: { max_close_torque_nm: 0.5 } },
        },
        'b601dm'
      )
    ).toThrow(/contact_torque_nm/);

    // Rust deny_unknown_fields: unknown top-level key rejected
    expect(() =>
      canonicalToolConfigJson(
        { id: 'bad_top', kind: 'gripper', tcp_offset: [0, 0, 0], armd_: { dynamics: {} } } as any,
        'b601dm'
      )
    ).toThrow(/Unknown key/);

    // Major 10: non-stock pack manifest omitting id & tcp_offset cannot default to [0,0,0]
    expect(() =>
      resolveEffectiveToolTcpOffset({ kind: 'gripper' }, null, 'custom')
    ).toThrow(/non-stock tool 'custom' must declare explicit tcp_offset/);
    const customMissingTcpBundle: BundleFile = {
      ...coffeeBundle,
      tool_packs: {
        default: coffeeBundle.tool_packs!.default,
        custom: {
          tool_manifest: { kind: 'gripper', robots: ['b601dm'] } as any,
          tool_xml: '<mujoco><worldbody/></mujoco>',
        },
      },
    };
    expect(resolveCompatibleBundleTools(customMissingTcpBundle).map((t) => t.id)).toEqual(['default']);

    // Minor 1: tool ID "constructor" does not crash TOOL_LABEL_KEYS prototype lookup
    expect(resolveToolDisplayLabel('constructor', { name: 'Constructor Tool' })).toBe(
      'Constructor Tool'
    );
    expect(resolveToolDisplayLabel('constructor', null)).toBe('constructor');
    const constructorBundle: BundleFile = {
      ...coffeeBundle,
      tool_packs: {
        default: coffeeBundle.tool_packs!.default,
        constructor: {
          tool_manifest: {
            id: 'constructor',
            name: 'Constructor Gripper',
            kind: 'gripper',
            robots: ['b601dm'],
            tcp_offset: [0.01, 0, 0],
          },
          tool_xml: '<mujoco><worldbody/></mujoco>',
        },
      },
    };
    expect(resolveCompatibleBundleTools(constructorBundle).map((t) => t.id)).toContain('constructor');

    // 2. Major 3 (wizard parity): evaluatePreflightChecks rejects stale manifest.config_digest stamp
    const req = deriveRealArmRequirements({
      templateId: 'template_coffee',
      config: {
        toolId: 'soft_finray_gripper',
        visionPreset: 'blind',
        speedScale: 0.3,
        linearSpeedMps: 0.04,
        keepoutActive: true,
      },
      blocks: [],
    });
    const staleStampEval = evaluatePreflightChecks({
      requirements: req,
      probe: {
        reachable: true,
        apiBaseUrl: 'http://192.168.42.1:8765',
        robot: 'b601dm',
        dof: 7,
        armDof: 6,
        capabilities: { poses: true, place: true, keepout: true },
        poses: req.requiredPoses.map((p) => ({ name: p.name })),
        keepoutCount: 1,
        safety: { physical_estop: true },
        activeTool: {
          schema_version: 1,
          id: 'soft_finray_gripper',
          is_stock: false,
          kind: 'gripper',
          tcp_offset_m: [0.0288, 0, 0],
          config_digest: FINRAY_EXPECTED_DIGEST,
          pack_digest: null,
          commissioning_required: false,
        },
      },
      sandboxPassed: true,
      safetyAck: true,
      profileSynced: true,
      expectedToolManifest: {
        ...finrayManifest,
        config_digest: 'v1:' + 'e'.repeat(64),
      },
    });
    const toolMatchItem = staleStampEval.items.find((i) => i.id === 'tool_match');
    expect(toolMatchItem?.status).toBe('block');
    expect(toolMatchItem?.titleEn).toBe('Active Tool Digest Verification Failed');
    expect(toolMatchItem?.titleEn).not.toBe('Active Tool Verified');

    // 3. Blocker 1, Major 1, Major 2, Major 3 (ArmdLiveAdapter sim + hardware race)
    const origFetch = globalThis.fetch;
    const origWs = (globalThis as any).WebSocket;
    try {
      // Major 1 & Major 2 & Major 3 (sim mode)
      const simSent: Array<{ path: string; body: any }> = [];
      const simCounters = { leases: 0 };
      let simBundleRes: any = {
        mode: 'sim',
        robot: 'b601dm',
        active_scene: bundleWithFinray.scene_id,
        active_tool: 'soft_finray_gripper',
        tool_digest: 'unknown',
      };
      (globalThis as any).WebSocket = makeFakeWs(simSent, simCounters);
      globalThis.fetch = (async (url: RequestInfo | URL) => {
        const u = String(url);
        if (u.includes('/api/v1/safety/describe')) {
          return { ok: true, status: 200, json: async () => ({ device: { follower: 'sim', dof: 7 } }) } as Response;
        }
        if (u.includes('/api/v1/sandbox/activate')) {
          return { ok: true, status: 200, json: async () => ({ ok: true }) } as Response;
        }
        if (u.includes('/api/v1/sandbox/state')) {
          return {
            ok: true,
            status: 200,
            json: async () => ({
              mode: 'sim',
              active_scene: bundleWithFinray.scene_id,
              active_tool: 'soft_finray_gripper',
            }),
          } as Response;
        }
        if (u.includes('/api/v1/sandbox/bundle')) {
          return { ok: true, status: 200, json: async () => simBundleRes } as Response;
        }
        if (u.includes('/api/v1/observation/schema')) {
          return {
            ok: true,
            status: 200,
            json: async () => ({
              robot: 'b601dm',
              dof: 7,
              active_tool: {
                schema_version: 1,
                id: 'default',
                is_stock: true,
                kind: 'gripper',
                tcp_offset_m: [0, 0, 0],
                config_digest: DEFAULT_EXPECTED_DIGEST,
                pack_digest: null,
                commissioning_required: false,
              },
            }),
          } as Response;
        }
        return { ok: true, status: 200, json: async () => ({ ok: true }) } as Response;
      }) as typeof fetch;

      // Major 1: "unknown" placeholder tool_digest must NOT pass first non-stock sim dispatch
      const m1Bundle: BundleFile = {
        ...coffeeBundle,
        tool_id: 'soft_finray_gripper',
        tool_manifest: undefined as any,
        tool_packs: {
          soft_finray_gripper: { tool_digest: 'unknown' } as any,
        },
      };
      const m1Adapter = new ArmdLiveAdapter();
      await m1Adapter.init('./', { apiBaseUrl: 'http://127.0.0.1:8765' });
      await m1Adapter.loadBundle(m1Bundle, 42);
      const m1Res = await m1Adapter.runSandboxBlocksLive(blocks, cfg);
      expect(m1Res.success).toBe(false);
      expect(m1Res.code).toBe('PLAN_STALE');
      expect(simCounters.leases).toBe(0);
      expect(simSent).toHaveLength(0);
      await m1Adapter.destroy();

      // Major 2: No local manifest and no local pack_digest must NOT pass even when remote returns matching-ID tool_manifest
      simBundleRes = {
        mode: 'sim',
        robot: 'b601dm',
        active_scene: bundleWithFinray.scene_id,
        active_tool: 'soft_finray_gripper',
        tool_manifest: finrayManifest,
      };
      const m2Bundle: BundleFile = {
        ...coffeeBundle,
        tool_id: 'soft_finray_gripper',
        tool_manifest: undefined as any,
        tool_packs: {},
      };
      const m2Adapter = new ArmdLiveAdapter();
      await m2Adapter.init('./', { apiBaseUrl: 'http://127.0.0.1:8765' });
      await m2Adapter.loadBundle(m2Bundle, 42);
      const m2Res = await m2Adapter.runSandboxBlocksLive(blocks, cfg);
      expect(m2Res.success).toBe(false);
      expect(m2Res.code).toBe('PLAN_STALE');
      expect(simCounters.leases).toBe(0);
      expect(simSent).toHaveLength(0);
      await m2Adapter.destroy();

      // Major 3 (sim): Stale local manifest.config_digest stamp is rejected before lease/motion
      const m3SimBundle: BundleFile = {
        ...coffeeBundle,
        tool_id: 'soft_finray_gripper',
        tool_manifest: { ...finrayManifest, config_digest: 'v1:' + 'e'.repeat(64) } as any,
      };
      const m3SimAdapter = new ArmdLiveAdapter();
      await m3SimAdapter.init('./', { apiBaseUrl: 'http://127.0.0.1:8765' });
      await m3SimAdapter.loadBundle(m3SimBundle, 42);
      const m3SimRes = await m3SimAdapter.runSandboxBlocksLive(blocks, cfg);
      expect(m3SimRes.success).toBe(false);
      expect(m3SimRes.code).toBe('PLAN_STALE');
      expect(m3SimRes.message).toContain('recomputed');
      expect(simCounters.leases).toBe(0);
      await m3SimAdapter.destroy();

      // Blocker 1: Endpoint switch during verification/digest/lease sends 0 lease / torque / motion to replacement endpoint
      const wsEndpointsOpened: string[] = [];
      const sentToReplacement: Array<{ url: string; msg: any }> = [];
      class TrackingWs {
        public static OPEN = 1;
        public static CLOSED = 3;
        public readyState = 1;
        public onopen: any = null;
        public onmessage: any = null;
        public onclose: any = null;
        public onerror: any = null;
        private url: string;
        constructor(url: string) {
          this.url = url;
          wsEndpointsOpened.push(url);
          setTimeout(() => {
            this.onopen?.({});
            this.onmessage?.({ data: JSON.stringify({ type: 'epoch_sync', epoch_id: 1 }) });
          }, 0);
        }
        send(raw: string) {
          const msg = JSON.parse(raw);
          if (this.url.includes('192.168.42.99') || this.url.includes('192.168.42.100')) {
            sentToReplacement.push({ url: this.url, msg });
          }
          if (msg.type === 'acquire_lease') {
            setTimeout(() => {
              this.onmessage?.({
                data: JSON.stringify({ type: 'lease_granted', seq: msg.seq, generation: 1, client_id: msg.client_id }),
              });
            }, 0);
          } else if (msg.type === 'command') {
            setTimeout(() => {
              this.onmessage?.({ data: JSON.stringify({ type: 'command_ack', request_id: msg.request_id, ok: true }) });
            }, 0);
          }
        }
        close() {
          this.readyState = 3;
        }
      }
      (globalThis as any).WebSocket = TrackingWs;

      let resolveSlowBundle!: (r: Response) => void;
      globalThis.fetch = (async (url: RequestInfo | URL) => {
        const u = String(url);
        if (u.includes('/api/v1/safety/describe')) {
          return { ok: true, status: 200, json: async () => ({ device: { follower: 'sim', dof: 7 } }) } as Response;
        }
        if (u.includes('/api/v1/sandbox/state')) {
          return {
            ok: true,
            status: 200,
            json: async () => ({
              mode: 'sim',
              active_scene: bundleWithFinray.scene_id,
              active_tool: 'soft_finray_gripper',
            }),
          } as Response;
        }
        if (u.includes('/api/v1/sandbox/bundle')) {
          return await new Promise<Response>((r) => {
            resolveSlowBundle = r;
          });
        }
        return { ok: true, status: 200, json: async () => ({ ok: true }) } as Response;
      }) as typeof fetch;

      const b1Adapter = new ArmdLiveAdapter();
      await b1Adapter.init('./', { apiBaseUrl: 'http://192.168.42.1:8765' });
      await b1Adapter.loadBundle(bundleWithFinray, 42, { skipRemoteActivate: true });

      const posePromise = b1Adapter.moveToPose('scan', 0.25, {
        expectedToolId: 'soft_finray_gripper',
        expectedToolManifest: finrayManifest,
      });
      await new Promise((r) => setTimeout(r, 15));
      b1Adapter.configureEndpoint('http://192.168.42.99:8765');
      resolveSlowBundle({
        ok: true,
        status: 200,
        json: async () => ({
          mode: 'sim',
          robot: 'b601dm',
          active_scene: bundleWithFinray.scene_id,
          active_tool: 'soft_finray_gripper',
          tool_manifest: finrayManifest,
        }),
      } as Response);
      await expect(posePromise).rejects.toMatchObject({ code: 'ENDPOINT_CHANGED' });
      expect(wsEndpointsOpened.filter((u) => u.includes('192.168.42.99'))).toHaveLength(0);
      expect(sentToReplacement).toHaveLength(0);

      // Also test configureEndpoint() mid-digest computation via WebCrypto subtle.digest await
      const subtleOrig = globalThis.crypto?.subtle?.digest;
      if (globalThis.crypto?.subtle && typeof subtleOrig === 'function') {
        let switchedDuringDigest = false;
        (globalThis.crypto.subtle as any).digest = async (alg: any, data: any) => {
          const buf = await subtleOrig.call(globalThis.crypto.subtle, alg, data);
          if (!switchedDuringDigest) {
            switchedDuringDigest = true;
            b1Adapter.configureEndpoint('http://192.168.42.100:8765');
          }
          return buf;
        };
        try {
          globalThis.fetch = (async (url: RequestInfo | URL) => {
            const u = String(url);
            if (u.includes('/api/v1/safety/describe')) {
              return { ok: true, status: 200, json: async () => ({ device: { follower: 'b601dm', dof: 7 } }) } as Response;
            }
            if (u.includes('/api/v1/sandbox/state')) {
              return {
                ok: true,
                status: 200,
                json: async () => ({
                  mode: 'armd',
                  active_scene: bundleWithFinray.scene_id,
                  active_tool: 'soft_finray_gripper',
                }),
              } as Response;
            }
            if (u.includes('/api/v1/observation/schema')) {
              return {
                ok: true,
                status: 200,
                json: async () => ({
                  robot: 'b601dm',
                  dof: 7,
                  active_tool: {
                    schema_version: 1,
                    id: 'soft_finray_gripper',
                    is_stock: false,
                    kind: 'gripper',
                    tcp_offset_m: [0.0288, 0, 0],
                    config_digest: FINRAY_EXPECTED_DIGEST,
                    pack_digest: null,
                    commissioning_required: false,
                  },
                }),
              } as Response;
            }
            return { ok: true, status: 200, json: async () => ({ ok: true }) } as Response;
          }) as typeof fetch;

          await b1Adapter.loadBundle(bundleWithFinray, 42, { skipRemoteActivate: true });
          const digestRaceRes = await b1Adapter.runSandboxBlocksLive(blocks, cfg);
          expect(digestRaceRes.success).toBe(false);
          expect(digestRaceRes.code).toBe('ENDPOINT_CHANGED');
          expect(wsEndpointsOpened.filter((u) => u.includes('192.168.42.100'))).toHaveLength(0);
          expect(sentToReplacement).toHaveLength(0);
        } finally {
          (globalThis.crypto.subtle as any).digest = subtleOrig;
        }
      }
      await b1Adapter.destroy();
    } finally {
      globalThis.fetch = origFetch;
      (globalThis as any).WebSocket = origWs;
    }

    // 4. Major 6: Rejected WASM path ID cannot be sampled while prior accepted path remains sampleable
    const publicWasmPath = path.resolve(process.cwd(), 'public/wasm/armd_core.wasm');
    const wasmBytes = fs.readFileSync(publicWasmPath);
    const armdCore = await ArmdCoreWasm.loadFromBytes(wasmBytes);
    armdCore.versionSync();
    armdCore.initProfileSync('b601dm');
    const q0 = [0.0, -1.167, -1.565, 1.435, 0.0, Math.PI / 2];
    const fk = armdCore.fkPoseSync(q0, false);

    // Install >8 points with center point [0.032, 0.0, 0.022] and keepout at x > 0.302
    const overflowPts: [number, number, number][] = [
      [0.032, 0.082, 0.022],
      [0.032, 0.082, -0.022],
      [0.032, -0.082, 0.022],
      [0.032, -0.082, -0.022],
      [0.0, 0.082, 0.022],
      [0.0, 0.082, -0.022],
      [0.0, -0.082, 0.022],
      [0.0, -0.082, -0.022],
      [0.032, 0.0, 0.022],
    ];
    expect(armdCore.setToolEnvelopeSync([0.0288, 0, 0], overflowPts, []).ok).toBe(true);
    armdCore.setKeepoutSync([
      { name: 'narrow_center_post', min_m: [0.302, -0.01, 0.25], max_m: [0.35, 0.01, 0.32] },
    ]);

    // Safe move (-0.02m in x, away from narrow_center_post) is accepted
    const safeGoal = { xyz: [fk.xyz![0] - 0.02, fk.xyz![1], fk.xyz![2]] as [number, number, number] };
    const acceptedPlan = armdCore.planCartesianSync({ q0_motor: q0, j7: 0, goal: safeGoal, speed_mps: 0.05 });
    expect(acceptedPlan.ok).toBe(true);
    const acceptedPathId = acceptedPlan.path_id!;
    expect(armdCore.samplePathSync(acceptedPathId, 0.01).ok).toBe(true);

    // Violating move (+0.02m in x, pushing [0.032, 0, 0.022] into narrow_center_post) is rejected by TS check
    const badGoal = { xyz: [fk.xyz![0] + 0.02, fk.xyz![1], fk.xyz![2]] as [number, number, number] };
    const rejectedPlan = armdCore.planCartesianSync({ q0_motor: q0, j7: 0, goal: badGoal, speed_mps: 0.05 });
    expect(rejectedPlan.ok).toBe(false);
    expect(rejectedPlan.code).toBe('WORKSPACE_VIOLATION');
    // WASM internally allocated acceptedPathId + 1 for the rejected plan; samplePathSync MUST refuse it!
    expect(armdCore.samplePathSync(acceptedPathId + 1, 0.01).ok).toBe(false);
    expect(armdCore.samplePathSync(acceptedPathId, 0.01).ok).toBe(true);

    // 5. Major 4 & Major 5: loadBundle preserves prior model/session/mounts/bundle on envelope failure & resolves single active manifest
    const worker = new PhysicsEngineWorker();
    (worker as any).armdCore = armdCore;
    armdCore.initProfileSync('b601dm');
    armdCore.setToolEnvelopeSync([0.0288, 0, 0], finrayManifest.armd!.extra_check_points_end_m!, []);
    const priorModel = { delete: () => { throw new Error('MUST_NOT_DISPOSE_PRIOR_MODEL'); } };
    const priorData = { delete: () => { throw new Error('MUST_NOT_DISPOSE_PRIOR_DATA'); } };
    const priorSession = { release: async () => { throw new Error('MUST_NOT_RELEASE_POLICY'); } };
    const priorMount = {
      kind: 'tool' as const,
      id: 'soft_finray_gripper',
      digest: 'prior',
      mountDir: '/working/packs/tool/soft_finray_gripper/prior',
      files: [],
      fileDigests: {},
    };
    (worker as any).model = priorModel;
    (worker as any).data = priorData;
    (worker as any).policySession = priorSession;
    (worker as any).activeToolMount = priorMount;
    (worker as any).activeToolId = 'soft_finray_gripper';
    (worker as any).currentBundle = bundleWithFinray;
    (worker as any).idx = { robot: 'b601dm' };
    (worker as any).mujoco = {
      mjtObj: { mjOBJ_JOINT: { value: 3 } },
      mj_name2id: () => -1,
      FS: {
        mkdirTree: () => {},
        writeFile: () => {},
        unlink: () => {},
        rmdir: () => {},
        stat: () => ({ mode: 0o100644, size: 1 }),
        readdir: () => ['.', '..'],
        isDir: (m: number) => (m & 0o040000) !== 0,
      },
      MjModel: { loadFromXML: () => ({ delete: () => {} }) },
      MjData: class { delete() {} },
      mj_forward: () => {},
    };

    // Overflow (>8 points) whose AABB corner exceeds 0.50m norm: sqrt(0.35^2 + 0.35^2 + 0.20^2) = 0.5339m > 0.50m
    const overflowBadAabbPoints: [number, number, number][] = [
      [0.35, 0.0, 0.0],
      [0.0, 0.35, 0.0],
      [0.0, 0.0, 0.20],
      [-0.01, 0.0, 0.0],
      [0.0, -0.01, 0.0],
      [0.0, 0.0, -0.01],
      [0.05, 0.05, 0.0],
      [0.05, -0.05, 0.0],
      [0.10, 0.0, 0.05],
    ];
    const badAabbBundle: BundleFile = {
      ...coffeeBundle,
      tool_id: 'bad_aabb_tool',
      tool_manifest: {
        id: 'bad_aabb_tool',
        kind: 'gripper',
        tcp_offset: [0.02, 0, 0],
        armd: { extra_check_points_end_m: overflowBadAabbPoints },
      },
      tool_packs: {
        bad_aabb_tool: {
          tool_manifest: {
            id: 'bad_aabb_tool',
            kind: 'gripper',
            tcp_offset: [0.02, 0, 0],
            armd: { extra_check_points_end_m: overflowBadAabbPoints },
          },
          tool_xml: '<mujoco><worldbody/></mujoco>',
        },
      },
    };
    await expect(worker.loadBundle(badAabbBundle, 42)).rejects.toThrow(/0\.50 m|AABB/);
    expect((worker as any).model).toBe(priorModel);
    expect((worker as any).data).toBe(priorData);
    expect((worker as any).policySession).toBe(priorSession);
    expect((worker as any).activeToolMount).toBe(priorMount);
    expect((worker as any).currentBundle).toBe(bundleWithFinray);
    expect(armdCore.getToolEnvelopeState()?.tcpOffset).toEqual([0.0288, 0, 0]);

    // Major 5: poisoned top-level tool_manifest with tool_id='default' is rejected even when tool_packs.default is clean
    const poisonedDefaultBundle: BundleFile = {
      ...coffeeBundle,
      tool_id: 'default',
      tool_manifest: { tcp_offset: [0.05, 0, 0] },
      tool_packs: {
        default: { tool_preset: 'default', tool_manifest: { id: 'default', kind: 'gripper' } },
      },
    };
    await expect(worker.loadBundle(poisonedDefaultBundle, 42)).rejects.toThrow(/default/);

    // 6. Minor 2, 3, 4: sync_tool_packs_and_bundles.mjs rejects array tool_packs, is atomic across failures, and prunes stale packs
    const armdBinPath = path.resolve(process.cwd(), '../rebot-armd-public/target/debug/armd');
    const toolsDirPath = path.resolve(process.cwd(), '../rebot-companion/rebot_companion/scenes/builtin/tools');
    if (fs.existsSync(armdBinPath) && fs.existsSync(toolsDirPath)) {
      const tmpRoot = fs.mkdtempSync(path.join(os.tmpdir(), 'sync-bundles-test-'));
      try {
        const scriptPath = path.resolve(process.cwd(), 'scripts/sync_tool_packs_and_bundles.mjs');
        const bDir = path.join(tmpRoot, 'public', 'bundles');
        fs.mkdirSync(path.join(bDir, 'a_good'), { recursive: true });
        fs.mkdirSync(path.join(bDir, 'b_bad'), { recursive: true });
        const origGood = JSON.stringify(
          {
            bundle_id: 'a_good',
            robot: 'b601dm',
            tool_id: 'default',
            tool_packs: { default: { tool_preset: 'default' }, soft_finray_gripper: { stale: true } },
          },
          null,
          2
        );
        fs.writeFileSync(path.join(bDir, 'a_good', 'bundle.json'), origGood);
        fs.writeFileSync(
          path.join(bDir, 'b_bad', 'bundle.json'),
          JSON.stringify({ bundle_id: 'b_bad', robot: 'b601dm', tool_id: 'default', tool_packs: [] })
        );
        // M3 & M4: fails on b_bad (array tool_packs) and leaves a_good untouched on disk
        expect(() =>
          execFileSync('node', [scriptPath], {
            cwd: tmpRoot,
            env: { ...process.env, ARMD_BIN: armdBinPath, REBOT_TOOLS_DIR: toolsDirPath },
            stdio: 'pipe',
          })
        ).toThrow();
        expect(fs.readFileSync(path.join(bDir, 'a_good', 'bundle.json'), 'utf8')).toBe(origGood);

        // M2: unsupported canonical pack on non-matching robot (so-arm101) is pruned
        fs.rmSync(path.join(bDir, 'b_bad'), { recursive: true, force: true });
        fs.mkdirSync(path.join(bDir, 'c_so101'), { recursive: true });
        fs.writeFileSync(
          path.join(bDir, 'c_so101', 'bundle.json'),
          JSON.stringify({
            bundle_id: 'c_so101',
            robot: 'so-arm101',
            tool_id: 'default',
            tool_packs: { default: { tool_preset: 'default' }, soft_finray_gripper: { stale: true } },
          })
        );
        execFileSync('node', [scriptPath], {
          cwd: tmpRoot,
          env: { ...process.env, ARMD_BIN: armdBinPath, REBOT_TOOLS_DIR: toolsDirPath },
          stdio: 'pipe',
        });
        const updatedSo101 = JSON.parse(
          fs.readFileSync(path.join(bDir, 'c_so101', 'bundle.json'), 'utf8')
        );
        expect(updatedSo101.tool_packs.soft_finray_gripper).toBeUndefined();
      } finally {
        fs.rmSync(tmpRoot, { recursive: true, force: true });
      }
    }
  });

  it('enforces Codex R2 B-01..B-03, M-01..M-09, and m-01..m-06 across ArmdLiveAdapter, PhysicsEngineWorker, toolDigest, Controls, armdCore, and bundle sync', async () => {
    const finrayManifest = SOFT_FINRAY_TOOL_FIXTURE;
    const coffeeBundle = readBundle('level1_coffee');
    const bundleWithFinray: BundleFile = {
      ...coffeeBundle,
      tool_id: 'soft_finray_gripper',
      tool_manifest: finrayManifest,
      tool_packs: {
        ...(coffeeBundle.tool_packs ?? {}),
        soft_finray_gripper: {
          config_digest: FINRAY_EXPECTED_DIGEST,
          tool_manifest: finrayManifest,
          tool_xml:
            coffeeBundle.tool_packs?.soft_finray_gripper?.tool_xml ?? '<mujoco><worldbody/></mujoco>',
        },
      },
    };

    // --- 1. M-06, M-07, M-08, M-09, m-05: Strict Rust parity in toolDigest.ts & Controls.ts ---
    // M-06: default stock manifest rejects tool_xml, replace_*, driven_joint, coupled_joint, actuator, finger_geoms, assets
    for (const forbiddenPatch of [
      { tool_xml: 'other.xml' },
      { replace_bodies: ['hand'] },
      { replace_geoms: ['jaw'] },
      { replace_equalities: ['eq1'] },
      { replace_actuators: ['act1'] },
      { driven_joint: 'j_tool' },
      { coupled_joint: 'j_coupled' },
      { actuator: 'act_tool' },
      { finger_geoms: ['f1'] },
      { assets: [{ path: 'a.stl' }] },
      { tcp_site: '' },
    ]) {
      expect(() =>
        validateReservedDefaultTool({ manifest: { id: 'default', kind: 'gripper', ...forbiddenPatch } })
      ).toThrow();
    }

    // M-07: grasp_height_m [0.005, 0.2], contact_torque_nm f32 parity, gripper limits & J7 curve limits
    expect(() =>
      validateArmdOverlay({ grasp: { grasp_height_m: 0.002 } }, { kind: 'gripper' })
    ).toThrow(/0\.005/);
    expect(() =>
      validateArmdOverlay({ grasp: { grasp_height_m: 0.25 } }, { kind: 'gripper' })
    ).toThrow(/0\.2/);
    expect(() =>
      canonicalToolConfigJson(
        {
          id: 'f32_eq_torque',
          kind: 'gripper',
          tcp_offset: [0.01, 0, 0],
          armd: { gripper_policy: { contact_torque_nm: 0.999999999, max_close_torque_nm: 1.0 } },
        },
        'b601dm'
      )
    ).toThrow(/contact_torque_nm/);
    expect(() =>
      canonicalToolConfigJson(
        {
          id: 'out_of_limit_open',
          kind: 'gripper',
          tcp_offset: [0.01, 0, 0],
          armd: { gripper_policy: { open_rad: -6.0 } },
        },
        'b601dm'
      )
    ).toThrow(/limits/);
    expect(() =>
      canonicalToolConfigJson(
        {
          id: 'out_of_limit_jaw',
          kind: 'gripper',
          tcp_offset: [0.01, 0, 0],
          armd: {
            gripper_policy: {
              open_rad: 1.5,
              jaw_opening_nominal: [
                [0.0, 0.0],
                [2.0, 0.065],
              ],
            },
          },
        },
        'so101'
      )
    ).toThrow(/limits/);
    expect(() =>
      canonicalToolConfigJson(
        { id: 'non_stock_rs_gripper', kind: 'gripper', tcp_offset: [0.01, 0, 0] },
        'b601rs'
      )
    ).toThrow(/no gripper/);

    // M-08: reject leading/trailing whitespace on kind/attach_body and invalid robots in toolDigest & Controls
    expect(() =>
      canonicalToolConfigJson({ id: 'ws_kind', kind: ' gripper ', tcp_offset: [0.01, 0, 0] }, 'b601dm')
    ).toThrow(/kind/);
    expect(() =>
      canonicalToolConfigJson(
        { id: 'ws_attach', kind: 'gripper', attach_body: ' end_link ', tcp_offset: [0.01, 0, 0] },
        'b601dm'
      )
    ).toThrow(/attach_body/);
    for (const badRobots of ['so101', null, ['unknown_arm'], ['so101']] as any[]) {
      expect(() =>
        canonicalToolConfigJson(
          { id: 'bad_robots', kind: 'gripper', robots: badRobots, tcp_offset: [0.01, 0, 0] },
          'b601dm'
        )
      ).toThrow(/robot/);
    }
    const filteredPacks = resolveCompatibleBundleTools(
      {
        ...coffeeBundle,
        robot: 'b601dm',
        tool_packs: {
          default: { tool_preset: 'default', tool_manifest: { id: 'default', kind: 'gripper' } },
          bad_str_robots: {
            tool_xml: '<mujoco><worldbody/></mujoco>',
            tool_manifest: { id: 'bad_str_robots', kind: 'gripper', robots: 'so101' as any, tcp_offset: [0.01, 0, 0] },
          },
          bad_unknown_robot: {
            tool_xml: '<mujoco><worldbody/></mujoco>',
            tool_manifest: { id: 'bad_unknown_robot', kind: 'gripper', robots: ['mars_arm'], tcp_offset: [0.01, 0, 0] },
          },
          mismatch_so101: {
            tool_xml: '<mujoco><worldbody/></mujoco>',
            tool_manifest: { id: 'mismatch_so101', kind: 'gripper', robots: ['so101'], tcp_offset: [0.01, 0, 0] },
          },
        },
      },
      'b601dm'
    );
    expect(filteredPacks.map((p) => p.id)).toEqual(['default']);

    // M-09: 4-layer union count (8 base + 1 tcp_offset + 24 extra = 33 > 32 rejected; 23 extra = 32 accepted)
    const pts23 = Array.from({ length: 23 }, (_, i) => [0.02 + i * 0.002, 0.01, 0.01]);
    const pts24 = Array.from({ length: 24 }, (_, i) => [0.02 + i * 0.002, 0.01, 0.01]);
    expect(() =>
      canonicalToolConfigJson(
        {
          id: 'ok_32_pts',
          kind: 'gripper',
          tcp_offset: [0.01, 0, 0],
          armd: { extra_check_points_end_m: pts23 as any },
        },
        'b601dm'
      )
    ).not.toThrow();
    expect(() =>
      canonicalToolConfigJson(
        {
          id: 'over_32_pts',
          kind: 'gripper',
          tcp_offset: [0.01, 0, 0],
          armd: { extra_check_points_end_m: pts24 as any },
        },
        'b601dm'
      )
    ).toThrow(/32/);

    // m-05: exact norm boundary without 1e-12 grace
    expect(() => checkVec3([0.3 + 1e-13, 0, 0], 'tcp_offset', 0.3)).toThrow(/exceeds maximum 0\.30/);
    expect(() =>
      checkVec3([0.5 + 1e-13, 0, 0], 'extra_check_points_end_m[0]', 0.5)
    ).toThrow(/exceeds maximum 0\.50/);

    // --- 2. M-01, M-02, M-03, M-04, m-04, m-06: Real WASM + MuJoCo PhysicsEngineWorker ---
    const publicWasmPath = path.resolve(process.cwd(), 'public/wasm/armd_core.wasm');
    const wasmBytes = fs.readFileSync(publicWasmPath);
    const armdCore = await ArmdCoreWasm.loadFromBytes(wasmBytes);
    armdCore.versionSync();

    // Real initialized worker (load real bundle, plan path, step simulation)
    const realWorker = new PhysicsEngineWorker();
    await realWorker.init('./');
    const customIoBundle: BundleFile = {
      ...bundleWithFinray,
      tool_packs: {
        ...bundleWithFinray.tool_packs,
        suction: {
          tool_xml: '<mujoco><worldbody/></mujoco>',
          tool_manifest: {
            id: 'suction',
            kind: 'suction',
            tcp_offset: [0, 0, 0.03],
            io: [
              { name: 'vacuum_engaged', direction: 'input', default: false },
              { name: 'vacuum', direction: 'output', default: false },
            ],
          },
        },
        custom_io: {
          tool_xml: '<mujoco><worldbody/></mujoco>',
          tool_manifest: {
            id: 'custom_io',
            kind: 'screwdriver',
            tcp_offset: [0, 0, 0.04],
            io: [
              { name: 'custom_sensor', direction: 'input', default: false },
              { name: 'vacuum_engaged', direction: 'output', default: false },
            ],
          },
        },
      },
    };
    await realWorker.loadBundle(customIoBundle, 42);
    const realCore = (realWorker as any).armdCore as ArmdCoreWasm;
    const q0 = [0.0, -1.167, -1.565, 1.435, 0.0, Math.PI / 2];
    const fk = realCore.fkPoseSync(q0, false);
    const safeGoal = { xyz: [fk.xyz![0] - 0.02, fk.xyz![1], fk.xyz![2]] as [number, number, number] };
    const acceptedPlan = realCore.planCartesianSync({ q0_motor: q0, j7: 0, goal: safeGoal, speed_mps: 0.05 });
    expect(acceptedPlan.ok).toBe(true);
    const acceptedPathId = acceptedPlan.path_id!;

    // m-04: raw callJson({ op: 'sample_path' }) blocks rejected path IDs
    const overflowPts: [number, number, number][] = [
      [0.032, 0.082, 0.022],
      [0.032, 0.082, -0.022],
      [0.032, -0.082, 0.022],
      [0.032, -0.082, -0.022],
      [0.0, 0.082, 0.022],
      [0.0, 0.082, -0.022],
      [0.0, -0.082, 0.022],
      [0.0, -0.082, -0.022],
      [0.032, 0.0, 0.022],
    ];
    armdCore.initProfileSync('b601dm');
    expect(armdCore.setToolEnvelopeSync([0.0288, 0, 0], overflowPts, []).ok).toBe(true);
    armdCore.setKeepoutSync([
      { name: 'narrow_center_post', min_m: [0.302, -0.01, 0.25], max_m: [0.35, 0.01, 0.32] },
    ]);
    const pGood = armdCore.planCartesianSync({ q0_motor: q0, j7: 0, goal: safeGoal, speed_mps: 0.05 });
    expect(pGood.ok).toBe(true);
    const pBad = armdCore.planCartesianSync({
      q0_motor: q0,
      j7: 0,
      goal: { xyz: [fk.xyz![0] + 0.02, fk.xyz![1], fk.xyz![2]] },
      speed_mps: 0.05,
    });
    expect(pBad.ok).toBe(false);
    const rawCallRes = armdCore.callJson<any>({ op: 'sample_path', path_id: pGood.path_id! + 1, t_s: 0.01 });
    expect(rawCallRes.ok).toBe(false);
    expect(rawCallRes.code).toBe('WORKSPACE_VIOLATION');

    // M-01 & m-06: failing loadBundle (overflow AABB > 0.50 m AND template recomposition failure)
    // leaves real model/data steppable AND previously accepted path_id sampleable
    const badAabbBundle: BundleFile = {
      ...coffeeBundle,
      tool_id: 'bad_aabb_tool',
      tool_manifest: {
        id: 'bad_aabb_tool',
        kind: 'gripper',
        tcp_offset: [0.02, 0, 0],
        armd: {
          extra_check_points_end_m: [
            [0.35, 0.0, 0.0],
            [0.0, 0.35, 0.0],
            [0.0, 0.0, 0.2],
            [-0.01, 0.0, 0.0],
            [0.0, -0.01, 0.0],
            [0.0, 0.0, -0.01],
            [0.05, 0.05, 0.0],
            [0.05, -0.05, 0.0],
            [0.1, 0.0, 0.05],
          ],
        },
      },
      tool_packs: {
        bad_aabb_tool: {
          tool_manifest: {
            id: 'bad_aabb_tool',
            kind: 'gripper',
            tcp_offset: [0.02, 0, 0],
            armd: {
              extra_check_points_end_m: [
                [0.35, 0.0, 0.0],
                [0.0, 0.35, 0.0],
                [0.0, 0.0, 0.2],
                [-0.01, 0.0, 0.0],
                [0.0, -0.01, 0.0],
                [0.0, 0.0, -0.01],
                [0.05, 0.05, 0.0],
                [0.05, -0.05, 0.0],
                [0.1, 0.0, 0.05],
              ],
            },
          },
          tool_xml: '<mujoco><worldbody/></mujoco>',
        },
      },
    };
    await expect(realWorker.loadBundle(badAabbBundle, 42)).rejects.toThrow(/0\.50 m|AABB/);
    // Actually sample previously accepted path AND step the retained MuJoCo model (m-06 / R3 m1)
    expect(realCore.samplePathSync(acceptedPathId, 0.01).ok).toBe(true);
    const snapBeforeStep = (realWorker as any).getSnapshot();
    (realWorker as any).stepSimulation(snapBeforeStep.positions, 0.02);
    const snapAfterAabbFail = (realWorker as any).getSnapshot();
    expect(Array.isArray(snapAfterAabbFail.positions)).toBe(true);
    expect(snapAfterAabbFail.simTimeS).toBeGreaterThan(snapBeforeStep.simTimeS);
    expect((realWorker as any).data.time).toBeGreaterThan(0);

    // M-01: template recomposition failure inside loadBundle happens BEFORE initProfileSync/disposeSceneHandles
    // so prior accepted path AND MuJoCo model/data remain usable
    const tplBundle: BundleFile = {
      ...readBundle('template_coffee'),
      bundle_url: 'bundles/template_coffee/bundle.json',
    };
    (realWorker as any).currentConfig = {
      programId: 'template_coffee',
      toolId: 'default',
      speedScale: 0.3,
      keepoutActive: true,
      sandboxScene: { dividerHeightMm: 100 },
    };
    const origComposeTpl = realCore.composeMjcfSync.bind(realCore);
    realCore.composeMjcfSync = (() => ({ ok: false, message: 'TPL_COMPOSE_FAIL' })) as any;
    try {
      await expect(realWorker.loadBundle(tplBundle, 42)).rejects.toThrow(/TPL_COMPOSE_FAIL|Failed to recompile/);
    } finally {
      realCore.composeMjcfSync = origComposeTpl;
      (realWorker as any).currentConfig = null;
    }
    expect(realCore.samplePathSync(acceptedPathId, 0.01).ok).toBe(true);
    const snapBeforeTpl = (realWorker as any).getSnapshot();
    (realWorker as any).stepSimulation(snapBeforeTpl.positions, 0.02);
    expect((realWorker as any).getSnapshot().simTimeS).toBeGreaterThan(snapBeforeTpl.simTimeS);

    // M-02: unknown robot profile (e.g. 'b601rs' on pinned WASM) aborts loadBundle without silently keeping old profile
    await expect(
      realWorker.loadBundle({ ...coffeeBundle, robot: 'b601rs' as any }, 42)
    ).rejects.toThrow(/unknown robot profile/i);
    expect(realCore.samplePathSync(acceptedPathId, 0.01).ok).toBe(true);
    const snapBeforeRs = (realWorker as any).getSnapshot();
    (realWorker as any).stepSimulation(snapBeforeRs.positions, 0.02);
    expect((realWorker as any).getSnapshot().simTimeS).toBeGreaterThan(snapBeforeRs.simTimeS);

    // M-03: hotSwapTool updates readOnly inputChannels for setIo
    await realWorker.hotSwapTool('suction');
    expect(() => realWorker.setIo('vacuum_engaged', true)).toThrow('IO_READONLY');
    expect(() => realWorker.setIo('vacuum', true)).not.toThrow();
    await realWorker.hotSwapTool('custom_io');
    expect(() => realWorker.setIo('custom_sensor', true)).toThrow('IO_READONLY');
    expect(() => realWorker.setIo('vacuum_engaged', true)).not.toThrow();
    await realWorker.hotSwapTool('default');
    expect(() => realWorker.setIo('custom_sensor', true)).not.toThrow();

    // M-04: hotSwapTool propagates compose failure and setConfig rolls back currentConfig & activeToolId
    const baseCfg = (realWorker as any).currentConfig ?? {
      programId: 'level1_coffee',
      toolId: 'default',
      speedScale: 0.3,
      keepoutActive: true,
    };
    await realWorker.setConfig(baseCfg);
    const origCompose = realCore.composeMjcfSync.bind(realCore);
    realCore.composeMjcfSync = (() => ({ ok: false, message: 'SIMULATED_COMPOSE_FAIL' })) as any;
    try {
      await expect(realWorker.hotSwapTool('suction')).rejects.toThrow(/hot-swap|SIMULATED_COMPOSE_FAIL/i);
      await expect(
        realWorker.setConfig({ ...baseCfg, programId: 'template_coffee', toolId: 'suction' })
      ).rejects.toThrow();
      expect((realWorker as any).activeToolId).toBe('default');
      expect((realWorker as any).currentConfig).toEqual(baseCfg);
    } finally {
      realCore.composeMjcfSync = origCompose;
    }

    // --- 3. B-01, B-02, B-03, M-05: ArmdLiveAdapter concurrency, snapshot, init/destroy, and cache preservation ---
    const origFetch = globalThis.fetch;
    const origWs = (globalThis as any).WebSocket;
    try {
      const wsSentByUrl: Array<{ url: string; msg: any }> = [];
      const httpReqs: Array<{ url: string; method: string; body: string | null }> = [];
      class MockWs {
        public static OPEN = 1;
        public static CLOSED = 3;
        public readyState = 1;
        public onopen: any = null;
        public onmessage: any = null;
        public onclose: any = null;
        public onerror: any = null;
        public url: string;
        constructor(url: string) {
          this.url = url;
          setTimeout(() => {
            this.onopen?.({});
            this.onmessage?.({ data: JSON.stringify({ type: 'epoch_sync', epoch_id: 1 }) });
          }, 0);
        }
        send(raw: string) {
          const msg = JSON.parse(raw);
          wsSentByUrl.push({ url: this.url, msg });
          if (msg.type === 'acquire_lease') {
            setTimeout(() => {
              this.onmessage?.({
                data: JSON.stringify({
                  type: 'lease_granted',
                  seq: msg.seq,
                  generation: 1,
                  client_id: msg.client_id,
                }),
              });
            }, 0);
          } else if (msg.type === 'command') {
            setTimeout(() => {
              this.onmessage?.({
                data: JSON.stringify({
                  type: 'command_ack',
                  request_id: msg.request_id,
                  ok: true,
                  holding: true,
                }),
              });
            }, 0);
          }
        }
        close() {
          this.readyState = 3;
        }
      }
      (globalThis as any).WebSocket = MockWs;

      // B-01 & B-03: runCycle snapshot + switch before first getSnapshot returns
      let switchOnSnapshot = false;
      let resolveDelayedSnap!: (r: Response) => void;
      let adapterB1!: ArmdLiveAdapter;
      let hideRemoteManifest = false;
      let failNextActivate = false;
      let delayedLockResolve: (() => void) | null = null;

      globalThis.fetch = (async (url: RequestInfo | URL, init?: RequestInit) => {
        const u = String(url);
        const method = init?.method ?? 'GET';
        httpReqs.push({ url: u, method, body: typeof init?.body === 'string' ? init.body : null });
        if (u.includes('/api/v1/auth/lock')) {
          if (delayedLockResolve) {
            await new Promise<void>((r) => {
              const prev = delayedLockResolve!;
              delayedLockResolve = () => {
                prev();
                r();
              };
            });
          }
          return { ok: true, status: 200, json: async () => ({ ok: true }) } as Response;
        }
        if (u.includes('/api/v1/safety/describe')) {
          return { ok: true, status: 200, json: async () => ({ device: { follower: 'sim', dof: 7 } }) } as Response;
        }
        if (u.includes('/api/v1/sandbox/activate')) {
          if (failNextActivate) {
            return { ok: false, status: 503, statusText: 'Busy', json: async () => ({ code: 'SIM_BUSY' }) } as Response;
          }
          return { ok: true, status: 200, json: async () => ({ ok: true }) } as Response;
        }
        if (u.includes('/api/v1/sandbox/bundle')) {
          return {
            ok: true,
            status: 200,
            json: async () => ({
              mode: 'sim',
              robot: 'b601dm',
              active_scene: bundleWithFinray.scene_id,
              active_tool: 'soft_finray_gripper',
              ...(hideRemoteManifest ? {} : { tool_manifest: finrayManifest }),
            }),
          } as Response;
        }
        if (u.includes('/api/v1/sandbox/state')) {
          if (switchOnSnapshot) {
            return await new Promise<Response>((r) => {
              resolveDelayedSnap = r;
            });
          }
          return {
            ok: true,
            status: 200,
            json: async () => ({
              mode: 'sim',
              active_scene: bundleWithFinray.scene_id,
              active_tool: 'soft_finray_gripper',
              seq: 1,
              sim_time_s: 0.1,
              positions: [0, 0, 0, 0, 0, 1.57, 0],
              tcp: [0.2, 0, 0.2],
              io: {},
            }),
          } as Response;
        }
        if (u.includes('/api/v1/observation')) {
          return { ok: true, status: 200, json: async () => ({ epoch_id: 1, io: {} }) } as Response;
        }
        return { ok: true, status: 200, json: async () => ({ ok: true }) } as Response;
      }) as typeof fetch;

      // M-05: failed loadBundle preserves confirmedSimIdentity so later remote manifest disappearance is caught
      adapterB1 = new ArmdLiveAdapter();
      await adapterB1.init('./', { apiBaseUrl: 'http://192.168.42.10:8765' });
      await adapterB1.loadBundle(bundleWithFinray, 42);
      await adapterB1.setConfig({ programId: 'template_coffee', toolId: 'soft_finray_gripper', speedScale: 0.3, keepoutActive: false });
      const firstSimRun = await adapterB1.runSandboxBlocksLive(
        [{ id: 'b1', kind: 'detect', vision: 'fixed' }],
        { programId: 'template_coffee', toolId: 'soft_finray_gripper', speedScale: 0.3, keepoutActive: false }
      );
      expect(firstSimRun.success).toBe(true);
      failNextActivate = true;
      await expect(adapterB1.loadBundle(coffeeBundle, 99)).rejects.toThrow();
      failNextActivate = false;
      hideRemoteManifest = true;
      const afterFailedSwap = await adapterB1.runSandboxBlocksLive(
        [{ id: 'b1', kind: 'detect', vision: 'fixed' }],
        { programId: 'template_coffee', toolId: 'soft_finray_gripper', speedScale: 0.3, keepoutActive: false }
      );
      expect(afterFailedSwap.success).toBe(false);
      expect(afterFailedSwap.code).toBe('PLAN_STALE');
      expect(afterFailedSwap.message).toMatch(/disappeared|missing/);
      hideRemoteManifest = false;

      // B-03: runCycle snapshots currentConfig at entry so mutating programId mid-flight does not jump to screwdriver/spindle
      await adapterB1.setConfig({
        programId: 'template_coffee',
        toolId: 'soft_finray_gripper',
        speedScale: 0.3,
        keepoutActive: false,
      });
      wsSentByUrl.length = 0;
      httpReqs.length = 0;
      let mutatedCfg = false;
      const origGetSnap = adapterB1.getSnapshot.bind(adapterB1);
      adapterB1.getSnapshot = (async (ep?: number) => {
        if (!mutatedCfg) {
          mutatedCfg = true;
          await adapterB1.setConfig({
            programId: 'screwdriver',
            toolId: 'soft_finray_gripper',
            speedScale: 0.3,
            keepoutActive: false,
          });
        }
        return await origGetSnap(ep);
      }) as any;
      const snapCycleRes = await adapterB1.runCycle();
      expect(snapCycleRes.success).toBe(true);
      expect(snapCycleRes.stagesCompleted.cup_served).toBe(true);
      expect(snapCycleRes.stagesCompleted.screw1_fastened).toBeUndefined();
      expect(httpReqs.some((r) => r.body?.includes('spindle_rpm'))).toBe(false);
      adapterB1.getSnapshot = origGetSnap;

      // B-01: switching endpoint inside runCycle before snap0 returns sends 0 commands (0 gripper open, 0 stop) to replacement
      wsSentByUrl.length = 0;
      httpReqs.length = 0;
      await adapterB1.setConfig({
        programId: 'template_coffee',
        toolId: 'soft_finray_gripper',
        speedScale: 0.3,
        keepoutActive: false,
      });
      switchOnSnapshot = true;
      const runCycleRace = adapterB1.runCycle();
      await new Promise((r) => setTimeout(r, 25));
      adapterB1.configureEndpoint('http://192.168.42.77:8765');
      resolveDelayedSnap({
        ok: true,
        status: 200,
        json: async () => ({ mode: 'sim', active_scene: bundleWithFinray.scene_id, active_tool: 'soft_finray_gripper', io: {} }),
      } as Response);
      const raceRes = await runCycleRace;
      expect(raceRes.success).toBe(false);
      expect(raceRes.code).toBe('ENDPOINT_CHANGED');
      expect(wsSentByUrl.filter((s) => s.url.includes('192.168.42.77'))).toHaveLength(0);
      expect(httpReqs.filter((r) => r.url.includes('192.168.42.77'))).toHaveLength(0);
      switchOnSnapshot = false;

      // B-01 (runSandboxBlocksLive): switching endpoint before snap0 returns sends 0 commands / 0 stop to replacement
      await adapterB1.init('./', { apiBaseUrl: 'http://192.168.42.10:8765' });
      await adapterB1.loadBundle(bundleWithFinray, 42);
      wsSentByUrl.length = 0;
      httpReqs.length = 0;
      switchOnSnapshot = true;
      const blocksRace = adapterB1.runSandboxBlocksLive(
        [{ id: 'p1', kind: 'move_pose', pose: 'scan' }],
        { programId: 'template_coffee', toolId: 'soft_finray_gripper', speedScale: 0.3, keepoutActive: false }
      );
      await new Promise((r) => setTimeout(r, 25));
      adapterB1.configureEndpoint('http://192.168.42.78:8765');
      resolveDelayedSnap({
        ok: true,
        status: 200,
        json: async () => ({ mode: 'sim', active_scene: bundleWithFinray.scene_id, active_tool: 'soft_finray_gripper', io: {} }),
      } as Response);
      const blocksRaceRes = await blocksRace;
      expect(blocksRaceRes.success).toBe(false);
      expect(blocksRaceRes.code).toBe('ENDPOINT_CHANGED');
      expect(wsSentByUrl.filter((s) => s.url.includes('192.168.42.78'))).toHaveLength(0);
      expect(httpReqs.filter((r) => r.url.includes('192.168.42.78'))).toHaveLength(0);
      switchOnSnapshot = false;

      // B-02: init() increments endpointGeneration synchronously BEFORE awaiting old token lock & before exposing new URL; destroy() increments too
      (adapterB1 as any).operatorToken = 'tok-old';
      const genBeforeInit = adapterB1.getEndpointGeneration();
      let lockPromiseRelease!: () => void;
      delayedLockResolve = () => {};
      const lockGate = new Promise<void>((r) => {
        lockPromiseRelease = r;
      });
      const prevFetch = globalThis.fetch;
      globalThis.fetch = (async (url: RequestInfo | URL, init?: RequestInit) => {
        const u = String(url);
        if (u.includes('/api/v1/auth/lock')) {
          await lockGate;
          return { ok: true, status: 200, json: async () => ({ ok: true }) } as Response;
        }
        return await prevFetch(url, init);
      }) as typeof fetch;
      const initPromise = adapterB1.init('./', { apiBaseUrl: 'http://192.168.42.88:8765' });
      expect(adapterB1.getEndpointGeneration()).toBeGreaterThan(genBeforeInit);
      expect(() => (adapterB1 as any).assertEndpointGeneration(genBeforeInit, 'race')).toThrow(
        /Endpoint changed during race/
      );
      lockPromiseRelease();
      await initPromise;
      const genBeforeDestroy = adapterB1.getEndpointGeneration();
      let releaseDescOnDestroy!: () => void;
      const descOnDestroyGate = new Promise<void>((r) => {
        releaseDescOnDestroy = r;
      });
      globalThis.fetch = (async (url: RequestInfo | URL, init?: RequestInit) => {
        const u = String(url);
        if (u.includes('/api/v1/sandbox/bundle')) {
          await descOnDestroyGate;
        }
        return await prevFetch(url, init);
      }) as typeof fetch;
      await adapterB1.loadBundle(bundleWithFinray, 42, { skipRemoteActivate: true });
      const destroyPreflight = adapterB1.runSandboxBlocksLive(
        [{ id: 'b1', kind: 'detect', vision: 'fixed' }],
        { programId: 'template_coffee', toolId: 'soft_finray_gripper', speedScale: 0.3, keepoutActive: false }
      );
      await new Promise((r) => setTimeout(r, 15));
      await adapterB1.destroy();
      expect(adapterB1.getEndpointGeneration()).toBeGreaterThan(genBeforeDestroy);
      releaseDescOnDestroy();
      const destroyRaceRes = await destroyPreflight;
      expect(destroyRaceRes.success).toBe(false);
      expect(destroyRaceRes.code).toBe('ENDPOINT_CHANGED');
    } finally {
      globalThis.fetch = origFetch;
      (globalThis as any).WebSocket = origWs;
    }

    // --- 4. m-01, m-02, m-03: sync_tool_packs_and_bundles.mjs ---
    const armdBinPath = path.resolve(process.cwd(), '../rebot-armd-public/target/debug/armd');
    const toolsDirPath = path.resolve(process.cwd(), '../rebot-companion/rebot_companion/scenes/builtin/tools');
    if (fs.existsSync(armdBinPath) && fs.existsSync(toolsDirPath)) {
      const tmpRoot = fs.mkdtempSync(path.join(os.tmpdir(), 'sync-bundles-r2-'));
      try {
        const scriptPath = path.resolve(process.cwd(), 'scripts/sync_tool_packs_and_bundles.mjs');
        const bDir = path.join(tmpRoot, 'public', 'bundles');
        fs.mkdirSync(path.join(bDir, 'null_packs'), { recursive: true });
        fs.writeFileSync(
          path.join(bDir, 'null_packs', 'bundle.json'),
          JSON.stringify({ bundle_id: 'null_packs', robot: 'b601dm', tool_id: 'default', tool_packs: null })
        );
        // m-01: explicit tool_packs: null must fail
        expect(() =>
          execFileSync('node', [scriptPath], {
            cwd: tmpRoot,
            env: { ...process.env, ARMD_BIN: armdBinPath, REBOT_TOOLS_DIR: toolsDirPath },
            stdio: 'pipe',
          })
        ).toThrow();

        // m-02: SO-101 dangling active tool_id after pruning unsupported packs must fail
        fs.rmSync(path.join(bDir, 'null_packs'), { recursive: true, force: true });
        fs.mkdirSync(path.join(bDir, 'so101_dangling'), { recursive: true });
        fs.writeFileSync(
          path.join(bDir, 'so101_dangling', 'bundle.json'),
          JSON.stringify({
            bundle_id: 'so101_dangling',
            robot: 'so-arm101',
            tool_id: 'soft_finray_gripper',
            tool_packs: { default: { tool_preset: 'default' }, soft_finray_gripper: { stale: true } },
          })
        );
        expect(() =>
          execFileSync('node', [scriptPath], {
            cwd: tmpRoot,
            env: { ...process.env, ARMD_BIN: armdBinPath, REBOT_TOOLS_DIR: toolsDirPath },
            stdio: 'pipe',
          })
        ).toThrow();

        // m-03: atomic rename leaves no .tmp-* leftovers on success
        fs.rmSync(path.join(bDir, 'so101_dangling'), { recursive: true, force: true });
        fs.mkdirSync(path.join(bDir, 'clean_so101'), { recursive: true });
        fs.writeFileSync(
          path.join(bDir, 'clean_so101', 'bundle.json'),
          JSON.stringify({
            bundle_id: 'clean_so101',
            robot: 'so-arm101',
            tool_id: 'default',
            tool_packs: { default: { tool_preset: 'default' } },
          })
        );
        execFileSync('node', [scriptPath], {
          cwd: tmpRoot,
          env: { ...process.env, ARMD_BIN: armdBinPath, REBOT_TOOLS_DIR: toolsDirPath },
          stdio: 'pipe',
        });
        const leftovers = fs
          .readdirSync(path.join(bDir, 'clean_so101'))
          .filter((f) => f.includes('.tmp-'));
        expect(leftovers).toHaveLength(0);
      } finally {
        fs.rmSync(tmpRoot, { recursive: true, force: true });
      }
    }
  });

  it('enforces Codex R3 B1-B2, M1-M10, and m1-m5 across ArmdLiveAdapter, PhysicsEngineWorker, toolDigest, Controls, and armdCore', async () => {
    const finrayManifest = SOFT_FINRAY_TOOL_FIXTURE;
    const coffeeBundle = readBundle('level1_coffee');
    const pcbBundle = readBundle('level3_pcb');
    const bundleWithFinray: BundleFile = {
      ...coffeeBundle,
      tool_id: 'soft_finray_gripper',
      tool_manifest: finrayManifest,
      tool_packs: {
        ...(coffeeBundle.tool_packs ?? {}),
        soft_finray_gripper: {
          config_digest: FINRAY_EXPECTED_DIGEST,
          tool_manifest: finrayManifest,
          tool_xml:
            coffeeBundle.tool_packs?.soft_finray_gripper?.tool_xml ?? '<mujoco><worldbody/></mujoco>',
        },
      },
    };

    // --- 1. M4, M6, m4, m5 in toolDigest.ts ---
    // M4: non-array collection fields rejected by validateReservedDefaultTool, validateManifestCollectionTypes, and canonicalToolConfigJson
    for (const badCol of [
      { finger_geoms: 'jaw' },
      { replace_bodies: 'hand' },
      { replace_geoms: 123 },
      { replace_equalities: {} },
      { replace_actuators: null },
      { io: 'vacuum' },
      { assets: { path: 'a.stl' } },
      { finger_geoms: [123] },
    ] as any[]) {
      expect(() => validateManifestCollectionTypes(badCol)).toThrow(/array|string/);
      expect(() =>
        validateReservedDefaultTool({ manifest: { id: 'default', kind: 'gripper', ...badCol } })
      ).toThrow();
      expect(() =>
        canonicalToolConfigJson(
          { id: 'bad_col', kind: 'gripper', tcp_offset: [0.01, 0, 0], ...badCol },
          'b601dm'
        )
      ).toThrow();
    }

    // M6 & m5: physical_contact_end_m included in 32-point budget + Math.fround f32 dedup precision
    const pts23 = Array.from({ length: 23 }, (_, i) => [0.02 + i * 0.002, 0.01, 0.01]);
    expect(() =>
      canonicalToolConfigJson(
        {
          id: 'over_32_with_pc',
          kind: 'gripper',
          tcp_offset: [0.01, 0, 0],
          armd: {
            physical_contact_end_m: [0.05, 0.05, 0.05],
            extra_check_points_end_m: pts23 as any,
          },
        },
        'b601dm'
      )
    ).toThrow(/32/);
    expect(
      countEffectiveCheckPointsEndM([], [0, 0, 0], [[-1e-14, 0, 0], [1e-6, 0, 0]], null, false)
    ).toBe(1);

    // m4: explicit kind: null, attach_body: null, and whitespace-only attach_body rejected
    expect(() => validateToolKind(null)).toThrow(/string/);
    expect(() => validateToolAttachBody(null)).toThrow(/string/);
    expect(() => validateToolAttachBody('   ')).toThrow(/attach_body/);

    // --- 2. m2 & m3 in Controls.ts ---
    // m2: b601rs picker rejects non-stock kind='gripper' even when config_digest is omitted
    const rsTools = resolveCompatibleBundleTools(
      {
        ...coffeeBundle,
        robot: 'b601rs',
        tool_packs: {
          default: { tool_preset: 'default', tool_manifest: { id: 'default', kind: 'gripper' } },
          rs_bad_gripper: {
            tool_xml: '<mujoco><worldbody/></mujoco>',
            tool_manifest: { id: 'rs_bad_gripper', kind: 'gripper', tcp_offset: [0.01, 0, 0] },
          },
          rs_ok_suction: {
            tool_xml: '<mujoco><worldbody/></mujoco>',
            tool_manifest: { id: 'rs_ok_suction', kind: 'suction', tcp_offset: [0.01, 0, 0] },
          },
        },
      },
      'b601rs'
    );
    expect(rsTools.map((x) => x.id)).toEqual(['default', 'rs_ok_suction']);

    // m-1: Controls toolPanel unconditionally executes under withDom and rejects explicit tool_packs: null and [] with tool-packs-empty-error
    withDom(() => {
      for (const badToolPacks of [null as any, [] as any]) {
        const rootForBadPacks = buildSlotControls('tool', {
          bundle: { ...coffeeBundle, tool_packs: badToolPacks },
          config: { programId: 'level1_coffee', toolId: 'default', speedScale: 0.3, keepoutActive: true },
          controls: ALL_CONTROLS,
          availableTools: ['default', 'wide_cup_gripper'],
          disabled: false,
          onChange: () => {},
        } as any) as unknown as MockNode;
        expect(collectTestIds(rootForBadPacks)).toContain('tool-packs-empty-error');
      }
    });

    // --- 3. M10 in ArmdCoreWasm ---
    const publicWasmPath = path.resolve(process.cwd(), 'public/wasm/armd_core.wasm');
    const wasmBytes = fs.readFileSync(publicWasmPath);
    const armdCore = await ArmdCoreWasm.loadFromBytes(wasmBytes);
    armdCore.versionSync();
    armdCore.initProfileSync('b601dm');
    const q0 = [0.0, -1.167, -1.565, 1.435, 0.0, Math.PI / 2];
    const fk = armdCore.fkPoseSync(q0, false);
    const overflowPts: [number, number, number][] = [
      [0.032, 0.082, 0.022],
      [0.032, 0.082, -0.022],
      [0.032, -0.082, 0.022],
      [0.032, -0.082, -0.022],
      [0.0, 0.082, 0.022],
      [0.0, 0.082, -0.022],
      [0.0, -0.082, 0.022],
      [0.0, -0.082, -0.022],
      [0.032, 0.0, 0.022],
    ];
    expect(armdCore.setToolEnvelopeSync([0.0288, 0, 0], overflowPts, []).ok).toBe(true);
    armdCore.setKeepoutSync([
      { name: 'narrow_center_post', min_m: [0.302, -0.01, 0.25], max_m: [0.35, 0.01, 0.32] },
    ]);
    // Direct raw callJson({ op: 'plan_cartesian' }) still runs full envelope check & blocks bad move
    const rawPlanRes = armdCore.callJson<any>({
      op: 'plan_cartesian',
      q0_motor: q0,
      j7: 0,
      goal: { xyz: [fk.xyz![0] + 0.02, fk.xyz![1], fk.xyz![2]] },
      speed_mps: 0.05,
    });
    expect(rawPlanRes.ok).toBe(false);
    expect(rawPlanRes.code).toBe('WORKSPACE_VIOLATION');
    // Whitelist-only sample_path blocks unaccepted arbitrary path IDs
    const rawUnacceptedSample = armdCore.callJson<any>({ op: 'sample_path', path_id: 999999, t_s: 0.01 });
    expect(rawUnacceptedSample.ok).toBe(false);
    expect(rawUnacceptedSample.code).toBe('INVALID_COMMAND');

    // --- 4. M1, M2, M3, M4, M5, M6 in PhysicsEngineWorker ---
    const realWorker = new PhysicsEngineWorker();
    await realWorker.init('./');
    await realWorker.loadBundle(bundleWithFinray, 42);
    const realCore = (realWorker as any).armdCore as ArmdCoreWasm;
    // M6: physical_contact_end_m is included in permanentPointsEndM on armdCore
    expect(realCore.getToolEnvelopeState()?.permanentPointsEndM).toContainEqual(
      finrayManifest.armd!.physical_contact_end_m!
    );
    const okPlan = realCore.planCartesianSync({
      q0_motor: q0,
      j7: 0,
      goal: { xyz: [fk.xyz![0] - 0.02, fk.xyz![1], fk.xyz![2]] },
      speed_mps: 0.05,
    });
    expect(okPlan.ok).toBe(true);
    const keepPathId = okPlan.path_id!;
    (realWorker as any).stepSimulation((realWorker as any).getSnapshot().positions, 0.02);
    const timeBeforeFailures = (realWorker as any).data.time;
    expect(timeBeforeFailures).toBeGreaterThan(0);
    const modelBeforeFailures = (realWorker as any).model;

    // M1: flipped keepout bounds (min >= max) rejected BEFORE initProfileSync -> accepted path & model preserved
    const flippedKeepoutBundle: BundleFile = {
      ...coffeeBundle,
      scene_manifest: {
        ...(coffeeBundle.scene_manifest ?? {}),
        keepout_boxes: [{ name: 'flipped_box', min: [0.3, 0.0, 0.1], max: [0.2, 0.1, 0.2] }],
      },
    };
    await expect(realWorker.loadBundle(flippedKeepoutBundle, 42)).rejects.toThrow(/min < max/);
    expect(realCore.samplePathSync(keepPathId, 0.01).ok).toBe(true);
    expect((realWorker as any).model).toBe(modelBeforeFailures);

    // M4 in worker: non-array finger_geoms rejected BEFORE disposing model
    const badFingerBundle: BundleFile = {
      ...bundleWithFinray,
      tool_manifest: { ...finrayManifest, finger_geoms: 'jaw' as any },
      tool_packs: {
        ...bundleWithFinray.tool_packs,
        soft_finray_gripper: {
          ...bundleWithFinray.tool_packs!.soft_finray_gripper!,
          tool_manifest: { ...finrayManifest, finger_geoms: 'jaw' as any },
        },
      },
    };
    await expect(realWorker.loadBundle(badFingerBundle, 42)).rejects.toThrow(/array/);
    expect((realWorker as any).model).toBe(modelBeforeFailures);

    // M5: robots incompatibility rejected in both loadBundle and hotSwapTool on B601DM
    const so101OnlyManifest = {
      id: 'so101_only_tool',
      kind: 'gripper' as const,
      robots: ['so101'],
      tcp_offset: [0.01, 0, 0] as [number, number, number],
    };
    const so101ToolOnDmBundle: BundleFile = {
      ...coffeeBundle,
      tool_id: 'so101_only_tool',
      tool_manifest: so101OnlyManifest as any,
      tool_packs: {
        ...(coffeeBundle.tool_packs ?? {}),
        so101_only_tool: {
          tool_manifest: so101OnlyManifest as any,
          tool_xml: '<mujoco><worldbody/></mujoco>',
        },
      },
    };
    await expect(realWorker.loadBundle(so101ToolOnDmBundle, 42)).rejects.toThrow(/not in supported robots/);
    expect((realWorker as any).model).toBe(modelBeforeFailures);

    const bundleWithSo101Pack: BundleFile = {
      ...coffeeBundle,
      tool_packs: {
        ...(coffeeBundle.tool_packs ?? {}),
        so101_only_tool: {
          tool_manifest: so101OnlyManifest as any,
          tool_xml: '<mujoco><worldbody/></mujoco>',
        },
      },
    };
    await realWorker.loadBundle(bundleWithSo101Pack, 42);
    const modelAfterBundleLoad = (realWorker as any).model;
    (realWorker as any).stepSimulation((realWorker as any).getSnapshot().positions, 0.02);
    const timeAfterStep = (realWorker as any).data.time;
    expect(timeAfterStep).toBeGreaterThan(0);

    await expect(realWorker.hotSwapTool('so101_only_tool')).rejects.toThrow(/not in supported robots/);
    expect((realWorker as any).model).toBe(modelAfterBundleLoad);

    // M2: setConfig validates keepouts BEFORE hotSwapTool -> preserves model instance and simTime > 0
    const tooManyKeepouts = Array.from({ length: 17 }, (_, i) => ({
      name: `ko_${i}`,
      min: [0.1, 0.1 + i * 0.01, 0.1] as [number, number, number],
      max: [0.15, 0.105 + i * 0.01, 0.15] as [number, number, number],
    }));
    await expect(
      realWorker.setConfig({
        programId: 'level1_coffee',
        toolId: 'suction',
        speedScale: 0.3,
        keepoutActive: true,
        customKeepoutBoxes: tooManyKeepouts,
      })
    ).rejects.toThrow(/exceeds max limit/);
    expect((realWorker as any).model).toBe(modelAfterBundleLoad);
    expect((realWorker as any).data.time).toBe(timeAfterStep);
    expect((realWorker as any).activeToolId).toBe(bundleWithSo101Pack.tool_id);

    // M3: loading template with customKeepoutBoxes preserves unpatched baseKeepouts so later removing customKeepoutBoxes removes ghost box
    const tplCoffee: BundleFile = {
      ...readBundle('template_coffee'),
      bundle_url: 'bundles/template_coffee/bundle.json',
    };
    await realWorker.setConfig({
      programId: 'template_coffee',
      toolId: 'default',
      speedScale: 0.3,
      keepoutActive: true,
      sandboxScene: { dividerHeightMm: 60 },
      customKeepoutBoxes: [{ name: 'ghost_box', min: [0.2, 0.2, 0.05], max: [0.3, 0.3, 0.2] }],
    });
    await realWorker.loadBundle(tplCoffee, 42);
    expect(((realWorker as any).baseKeepouts as any[]).some((b) => b.name === 'ghost_box')).toBe(false);
    expect((realWorker as any).getEffectiveKeepouts((realWorker as any).currentConfig).some((b: any) => b.name === 'ghost_box')).toBe(true);
    await realWorker.setConfig({
      programId: 'template_coffee',
      toolId: 'default',
      speedScale: 0.3,
      keepoutActive: true,
      sandboxScene: { dividerHeightMm: 60 },
      customKeepoutBoxes: [],
    });
    expect((realWorker as any).getEffectiveKeepouts((realWorker as any).currentConfig).some((b: any) => b.name === 'ghost_box')).toBe(false);
    expect(((realWorker as any).armdCore.registeredKeepoutBoxes as any[]).some((b) => b.name === 'ghost_box')).toBe(false);

    // --- 5. B1, B2, M7, M8, M9 in ArmdLiveAdapter ---
    const origFetch = globalThis.fetch;
    const origWs = (globalThis as any).WebSocket;
    try {
      const wsSentByUrl: Array<{ url: string; msg: any }> = [];
      const httpReqs: Array<{ url: string; method: string; body: string | null }> = [];
      let delayStopAck = false;
      let releaseStopAck: (() => void) | null = null;

      class R3MockWs {
        public static OPEN = 1;
        public static CLOSED = 3;
        public readyState = 1;
        public onopen: any = null;
        public onmessage: any = null;
        public onclose: any = null;
        public onerror: any = null;
        public url: string;
        constructor(url: string) {
          this.url = url;
          setTimeout(() => {
            this.onopen?.({});
            this.onmessage?.({ data: JSON.stringify({ type: 'epoch_sync', epoch_id: 1 }) });
          }, 0);
        }
        send(raw: string) {
          const msg = JSON.parse(raw);
          wsSentByUrl.push({ url: this.url, msg });
          if (msg.type === 'acquire_lease') {
            setTimeout(() => {
              this.onmessage?.({
                data: JSON.stringify({
                  type: 'lease_granted',
                  seq: msg.seq,
                  generation: 1,
                  client_id: msg.client_id,
                }),
              });
            }, 0);
          } else if (msg.type === 'command') {
            if (msg.path === '/api/v1/motion/stop' && delayStopAck) {
              releaseStopAck = () => {
                this.onmessage?.({
                  data: JSON.stringify({ type: 'command_ack', request_id: msg.request_id, ok: true }),
                });
              };
              return;
            }
            setTimeout(() => {
              this.onmessage?.({
                data: JSON.stringify({
                  type: 'command_ack',
                  request_id: msg.request_id,
                  ok: true,
                  holding: true,
                }),
              });
            }, 0);
          }
        }
        close() {
          this.readyState = 3;
        }
      }
      (globalThis as any).WebSocket = R3MockWs;

      let activeServerScene = coffeeBundle.scene_id;
      let pauseOnBundle = false;
      let releaseBundleFetch!: () => void;
      let pauseOnSnap = false;
      let releaseSnapFetch!: () => void;

      globalThis.fetch = (async (url: RequestInfo | URL, init?: RequestInit) => {
        const u = String(url);
        const method = init?.method ?? 'GET';
        httpReqs.push({ url: u, method, body: typeof init?.body === 'string' ? init.body : null });
        if (u.includes('/api/v1/safety/describe')) {
          return { ok: true, status: 200, json: async () => ({ device: { follower: 'sim', dof: 7 } }) } as Response;
        }
        if (u.includes('/api/v1/sandbox/activate')) {
          const b = JSON.parse(String(init?.body ?? '{}'));
          if (b.scene) activeServerScene = b.scene;
          return { ok: true, status: 200, json: async () => ({ ok: true }) } as Response;
        }
        if (u.includes('/api/v1/sandbox/bundle')) {
          if (pauseOnBundle) {
            await new Promise<void>((r) => {
              releaseBundleFetch = r;
            });
          }
          return {
            ok: true,
            status: 200,
            json: async () => ({
              mode: 'sim',
              robot: 'b601dm',
              active_scene: activeServerScene,
              active_tool: 'soft_finray_gripper',
              tool_manifest: finrayManifest,
            }),
          } as Response;
        }
        if (u.includes('/api/v1/sandbox/state')) {
          if (pauseOnSnap) {
            await new Promise<void>((r) => {
              releaseSnapFetch = r;
            });
            return {
              ok: true,
              status: 200,
              json: async () => ({
                mode: 'sim',
                active_scene: activeServerScene,
                active_tool: 'soft_finray_gripper',
                seq: 99,
                sim_time_s: 999,
                positions: [0, 0, 0, 0, 0, 1.57, 0],
                tcp: [0.2, 0, 0.2],
                io: { leaked: true },
              }),
            } as Response;
          }
          return {
            ok: true,
            status: 200,
            json: async () => ({
              mode: 'sim',
              active_scene: activeServerScene,
              active_tool: 'soft_finray_gripper',
              seq: 1,
              sim_time_s: 0.1,
              positions: [0, 0, 0, 0, 0, 1.57, 0],
              tcp: [0.2, 0, 0.2],
              io: {},
            }),
          } as Response;
        }
        if (u.includes('/api/v1/observation')) {
          return { ok: true, status: 200, json: async () => ({ epoch_id: 777, io: {} }) } as Response;
        }
        return { ok: true, status: 200, json: async () => ({ ok: true }) } as Response;
      }) as typeof fetch;

      // B1: replacing bundle A (coffee_kiosk + finray) with bundle B (pcb_inspection + same finray) under same endpoint during preflight aborts with PLAN_STALE and runs 0 commands
      const adapter = new ArmdLiveAdapter();
      await adapter.init('./', { apiBaseUrl: 'http://192.168.42.10:8765' });
      const finrayPcbBundle: BundleFile = {
        ...pcbBundle,
        tool_id: 'soft_finray_gripper',
        tool_manifest: finrayManifest,
        tool_packs: {
          ...(pcbBundle.tool_packs ?? {}),
          soft_finray_gripper: bundleWithFinray.tool_packs!.soft_finray_gripper!,
        },
      };
      await adapter.loadBundle(bundleWithFinray, 42);
      await adapter.setConfig({
        programId: 'template_coffee',
        toolId: 'soft_finray_gripper',
        speedScale: 0.3,
        keepoutActive: true,
      });
      wsSentByUrl.length = 0;
      pauseOnBundle = true;
      const b1Cycle = adapter.runCycle();
      await new Promise((r) => setTimeout(r, 20));
      await adapter.loadBundle(finrayPcbBundle, 42, { skipRemoteActivate: true });
      pauseOnBundle = false;
      releaseBundleFetch();
      const b1CycleRes = await b1Cycle;
      expect(b1CycleRes.success).toBe(false);
      expect(b1CycleRes.code).toBe('PLAN_STALE');
      expect(wsSentByUrl).toHaveLength(0);

      // M8: runSandboxBlocksLive snapshots caller's config and blocks array at entry
      await adapter.loadBundle(bundleWithFinray, 42);
      const callerBlocks: any[] = [{ id: 'blk_move', kind: 'move_pose', pose: 'scan' }];
      const callerCfg: any = {
        programId: 'template_coffee',
        toolId: 'soft_finray_gripper',
        speedScale: 0.3,
        keepoutActive: false,
      };
      wsSentByUrl.length = 0;
      const m8Res = await adapter.runSandboxBlocksLive(callerBlocks, callerCfg, {
        onBlockStart: () => {
          callerBlocks[0].pose = 'tampered_pose';
          callerCfg.keepoutActive = true;
        },
      });
      expect(m8Res.success).toBe(true);
      expect(
        wsSentByUrl.some((s) => s.msg.type === 'command' && s.msg.body?.name === 'tampered_pose')
      ).toBe(false);
      expect(
        wsSentByUrl.some((s) => s.msg.type === 'command' && s.msg.body?.name === 'scan')
      ).toBe(true);

      // M7: configureEndpoint clears latestSnapshot & epochId synchronously and discards stale background getSnapshot() poll
      await adapter.getSnapshot();
      expect((adapter as any).latestSnapshot).not.toBeNull();
      pauseOnSnap = true;
      const stalePoll = adapter.getSnapshot();
      await new Promise((r) => setTimeout(r, 15));
      adapter.configureEndpoint('http://192.168.42.20:8765');
      expect((adapter as any).latestSnapshot).toBeNull();
      expect(adapter.getEpochId()).toBe(0);
      pauseOnSnap = false;
      releaseSnapFetch();
      const pollOut = await stalePoll;
      expect(pollOut).toBeNull();
      expect((adapter as any).latestSnapshot).toBeNull();
      expect(adapter.getEpochId()).toBe(0);

      // M9: preemptLease aborts if endpoint changes before lease WS command is sent to new endpoint
      (adapter as any).ws = null;
      const epGenPreempt = adapter.getEndpointGeneration();
      const preemptPromise = adapter.preemptLease(epGenPreempt);
      adapter.configureEndpoint('http://192.168.42.30:8765');
      await expect(preemptPromise).rejects.toMatchObject({ code: 'ENDPOINT_CHANGED' });
      expect(
        wsSentByUrl.filter((s) => s.url.includes('192.168.42.30') && s.msg.type === 'acquire_lease')
      ).toHaveLength(0);

      // B2: emergencyStop captures epGen, targetBaseUrl & auth headers before stop(); switching A -> B mid-stop still sends 1 e_stop to A and 0 to B
      await adapter.init('./', { apiBaseUrl: 'http://192.168.42.40:8765' });
      await adapter.acquireLease(false);
      httpReqs.length = 0;
      delayStopAck = true;
      const estopPromise = adapter.emergencyStop();
      await new Promise((r) => setTimeout(r, 15));
      adapter.configureEndpoint('http://192.168.42.50:8765');
      delayStopAck = false;
      releaseStopAck?.();
      await estopPromise;
      expect(
        httpReqs.filter((r) => r.url.includes('192.168.42.40') && r.url.includes('safety/e_stop'))
      ).toHaveLength(1);
      expect(
        httpReqs.filter((r) => r.url.includes('192.168.42.50') && r.url.includes('safety/e_stop'))
      ).toHaveLength(0);

      await adapter.destroy();
    } finally {
      globalThis.fetch = origFetch;
      (globalThis as any).WebSocket = origWs;
    }
  });

  it('enforces Codex R3 m6: sync_tool_packs_and_bundles.mjs rejects tool_packs: null, dangling tools on SO-101, and writes atomically without external armd/companion', () => {
    const tmpRoot = fs.mkdtempSync(path.join(os.tmpdir(), 'sync-bundles-r3-m6-'));
    try {
      const scriptPath = path.resolve(process.cwd(), 'scripts/sync_tool_packs_and_bundles.mjs');
      const stubToolsDir = path.join(tmpRoot, 'tools');
      for (const tid of ['screwdriver', 'wide_cup_gripper', 'soft_finray_gripper', 'thin_compliant_gripper', 'suction']) {
        const d = path.join(stubToolsDir, tid);
        fs.mkdirSync(d, { recursive: true });
        fs.writeFileSync(
          path.join(d, 'tool.json'),
          JSON.stringify({ id: tid, kind: tid === 'suction' ? 'suction' : tid === 'screwdriver' ? 'screwdriver' : 'gripper', robots: ['b601dm'], tcp_offset: [0.01, 0, 0] })
        );
        fs.writeFileSync(path.join(d, 'tool.xml'), '<mujoco><worldbody/></mujoco>');
      }
      const stubArmd = path.join(tmpRoot, 'stub_armd.cjs');
      fs.writeFileSync(
        stubArmd,
        `#!/usr/bin/env node\nconst m = JSON.parse(require('fs').readFileSync(process.argv[3], 'utf8'));\nconsole.log(JSON.stringify({ ok: true, id: m.id, config_digest: 'v1:' + '0'.repeat(64) }));\n`,
        { mode: 0o755 }
      );
      const bDir = path.join(tmpRoot, 'public', 'bundles');

      // 1. tool_packs: null rejected
      fs.mkdirSync(path.join(bDir, 'null_packs'), { recursive: true });
      fs.writeFileSync(
        path.join(bDir, 'null_packs', 'bundle.json'),
        JSON.stringify({ bundle_id: 'null_packs', robot: 'b601dm', tool_id: 'default', tool_packs: null })
      );
      expect(() =>
        execFileSync('node', [scriptPath], {
          cwd: tmpRoot,
          env: { ...process.env, ARMD_BIN: stubArmd, REBOT_TOOLS_DIR: stubToolsDir },
          stdio: 'pipe',
        })
      ).toThrow();

      // 2. dangling active tool_id on SO-101 after pruning rejected
      fs.rmSync(path.join(bDir, 'null_packs'), { recursive: true, force: true });
      fs.mkdirSync(path.join(bDir, 'dangling_so101'), { recursive: true });
      fs.writeFileSync(
        path.join(bDir, 'dangling_so101', 'bundle.json'),
        JSON.stringify({
          bundle_id: 'dangling_so101',
          robot: 'so-arm101',
          tool_id: 'soft_finray_gripper',
          tool_packs: { default: { tool_preset: 'default' }, soft_finray_gripper: { stale: true } },
        })
      );
      expect(() =>
        execFileSync('node', [scriptPath], {
          cwd: tmpRoot,
          env: { ...process.env, ARMD_BIN: stubArmd, REBOT_TOOLS_DIR: stubToolsDir },
          stdio: 'pipe',
        })
      ).toThrow();

      // 3. atomic write succeeds cleanly with no leftover .tmp-* files
      fs.rmSync(path.join(bDir, 'dangling_so101'), { recursive: true, force: true });
      fs.mkdirSync(path.join(bDir, 'ok_so101'), { recursive: true });
      fs.writeFileSync(
        path.join(bDir, 'ok_so101', 'bundle.json'),
        JSON.stringify({
          bundle_id: 'ok_so101',
          robot: 'so-arm101',
          tool_id: 'default',
          tool_packs: { default: { tool_preset: 'default' }, soft_finray_gripper: { stale: true } },
        })
      );
      execFileSync('node', [scriptPath], {
        cwd: tmpRoot,
        env: { ...process.env, ARMD_BIN: stubArmd, REBOT_TOOLS_DIR: stubToolsDir },
        stdio: 'pipe',
      });
      const updated = JSON.parse(fs.readFileSync(path.join(bDir, 'ok_so101', 'bundle.json'), 'utf8'));
      expect(updated.tool_packs.soft_finray_gripper).toBeUndefined();
      expect(fs.readdirSync(path.join(bDir, 'ok_so101')).filter((f) => f.includes('.tmp-'))).toHaveLength(0);
    } finally {
      fs.rmSync(tmpRoot, { recursive: true, force: true });
    }
  });

  it('enforces Codex R4 B-1, B-2, M-3, M-4, M-5, M-6 in ArmdLiveAdapter', async () => {
    const coffeeBundle = readBundle('level1_coffee');
    const pcbBundle = readBundle('level3_pcb');
    const finrayManifest = SOFT_FINRAY_TOOL_FIXTURE;
    const finrayDigest = await computeToolConfigDigest(finrayManifest, 'b601dm');
    const finrayCoffee: BundleFile = {
      ...coffeeBundle,
      tool_id: 'soft_finray_gripper',
      tool_manifest: finrayManifest,
      tool_packs: {
        ...(coffeeBundle.tool_packs ?? {}),
        soft_finray_gripper: {
          config_digest: finrayDigest,
          tool_manifest: { ...finrayManifest, config_digest: finrayDigest },
        },
      },
    };
    const finrayPcb: BundleFile = {
      ...pcbBundle,
      tool_id: 'soft_finray_gripper',
      tool_manifest: finrayManifest,
      tool_packs: {
        ...(pcbBundle.tool_packs ?? {}),
        soft_finray_gripper: {
          config_digest: finrayDigest,
          tool_manifest: { ...finrayManifest, config_digest: finrayDigest },
        },
      },
    };

    const origFetch = globalThis.fetch;
    const origWs = (globalThis as any).WebSocket;
    const wsSentByUrl: Array<{ url: string; msg: any }> = [];
    const httpReqs: Array<{ url: string; method: string; headers?: any; body?: string }> = [];
    let delayActivate = false;
    let releaseActivate: (() => void) | null = null;
    let delayLeaseAck = false;
    let releaseLeaseAck: (() => void) | null = null;
    let delayStopAck = false;
    let releaseStopAck: (() => void) | null = null;
    let delayWsOpen = false;
    let releaseWsOpen: (() => void) | null = null;

    class R4StubWs {
      static OPEN = 1;
      public readyState = 0;
      public onopen: ((ev?: any) => void) | null = null;
      public onmessage: ((ev: { data: string }) => void) | null = null;
      public onclose: (() => void) | null = null;
      public onerror: ((ev?: any) => void) | null = null;
      public url: string;
      private listeners = new Map<string, Array<(ev?: any) => void>>();

      constructor(url: string) {
        this.url = url;
        if (!delayWsOpen) {
          setTimeout(() => {
            this.readyState = 1;
            this.fire('open', {});
          }, 0);
        } else {
          releaseWsOpen = () => {
            this.readyState = 1;
            this.fire('open', {});
          };
        }
      }

      addEventListener(type: string, fn: (ev?: any) => void) {
        const list = this.listeners.get(type) ?? [];
        list.push(fn);
        this.listeners.set(type, list);
      }

      removeEventListener(type: string, fn: (ev?: any) => void) {
        const list = this.listeners.get(type) ?? [];
        this.listeners.set(type, list.filter((f) => f !== fn));
      }

      private fire(type: string, ev: any) {
        if (type === 'open') this.onopen?.(ev);
        if (type === 'message') this.onmessage?.(ev);
        if (type === 'close') this.onclose?.(ev);
        if (type === 'error') this.onerror?.(ev);
        for (const fn of this.listeners.get(type) ?? []) fn(ev);
      }

      send(raw: string) {
        const msg = JSON.parse(raw);
        wsSentByUrl.push({ url: this.url, msg });
        if (msg.type === 'auth') {
          this.fire('message', {
            data: JSON.stringify({ type: 'auth_ack', seq: msg.seq, ok: true, role: 'operator' }),
          });
          return;
        }
        if (msg.type === 'acquire_lease') {
          const emitAck = () =>
            this.fire('message', {
              data: JSON.stringify({
                type: 'lease_granted',
                seq: msg.seq,
                generation: 11,
                client_id: msg.client_id,
              }),
            });
          if (delayLeaseAck) {
            releaseLeaseAck = emitAck;
          } else {
            queueMicrotask(emitAck);
          }
          return;
        }
        if (msg.type === 'command') {
          const emitCmdAck = () =>
            this.fire('message', {
              data: JSON.stringify({
                type: 'command_ack',
                request_id: msg.request_id,
                ok: true,
                revision: 1,
              }),
            });
          if (msg.path === '/api/v1/motion/stop' && delayStopAck) {
            releaseStopAck = emitCmdAck;
          } else {
            setTimeout(emitCmdAck, 0);
          }
        }
      }

      close() {
        this.readyState = 3;
      }
    }

    try {
      (globalThis as any).WebSocket = R4StubWs;
      globalThis.fetch = (async (input: any, init?: RequestInit) => {
        const u = String(input);
        const method = init?.method ?? 'GET';
        const body = typeof init?.body === 'string' ? init.body : undefined;
        httpReqs.push({ url: u, method, headers: init?.headers, body });
        if (u.includes('/api/v1/auth/unlock')) {
          return {
            ok: true,
            status: 200,
            json: async () => ({ ok: true, role: 'operator', token: 'tok-endpoint-A', expires_in_s: 1800 }),
          } as Response;
        }
        if (u.includes('/api/v1/safety/describe')) {
          return {
            ok: true,
            status: 200,
            json: async () => ({ device: { follower: 'sim' }, limits: {}, hardware: {} }),
          } as Response;
        }
        if (u.includes('/api/v1/sandbox/activate')) {
          if (delayActivate) {
            await new Promise<void>((res) => {
              releaseActivate = res;
            });
          }
          return { ok: true, status: 200, json: async () => ({ ok: true }) } as Response;
        }
        if (u.includes('/api/v1/sandbox/state')) {
          return {
            ok: true,
            status: 200,
            json: async () => ({
              mode: 'sim',
              active_scene: 'coffee_kiosk',
              active_tool: 'soft_finray_gripper',
              robot: 'b601dm',
              positions: [0, 0, 0, 0, 0, 1.57, 0],
              io: {},
            }),
          } as Response;
        }
        if (u.includes('/api/v1/sandbox/bundle')) {
          return {
            ok: true,
            status: 200,
            json: async () => ({
              robot: 'b601dm',
              active_scene: 'coffee_kiosk',
              active_tool: 'soft_finray_gripper',
              tool_manifest: finrayManifest,
            }),
          } as Response;
        }
        if (u.includes('/api/v1/observation')) {
          return { ok: true, status: 200, json: async () => ({ epoch_id: 901, io: {} }) } as Response;
        }
        if (u.includes('/api/v1/workspace/keepout')) {
          return { ok: true, status: 200, json: async () => ({ revision: 1, boxes: [] }) } as Response;
        }
        return { ok: true, status: 200, json: async () => ({ ok: true }) } as Response;
      }) as typeof fetch;

      const adapter = new ArmdLiveAdapter();
      await adapter.init('./', { apiBaseUrl: 'http://192.168.42.61:8765' });

      // B-1: Switching bundle inside runCycle onProgress aborts immediately with PLAN_STALE and emits 0 motion/gripper commands after home
      await adapter.loadBundle(finrayCoffee, 42);
      await adapter.setConfig({
        programId: 'template_coffee',
        toolId: 'soft_finray_gripper',
        speedScale: 0.3,
        keepoutActive: false,
      });
      wsSentByUrl.length = 0;
      const b1CycleRes = await adapter.runCycle(() => {
        void adapter.loadBundle(finrayPcb, 42, { skipRemoteActivate: true });
      });
      expect(b1CycleRes.success).toBe(false);
      expect(b1CycleRes.code).toBe('PLAN_STALE');
      const sentCmdPaths = wsSentByUrl
        .filter((s) => s.msg.type === 'command')
        .map((s) => s.msg.path);
      expect(sentCmdPaths).not.toContain('/api/v1/action/gripper');
      expect(sentCmdPaths).not.toContain('/api/v1/action/move_to_pose');
      expect(sentCmdPaths).not.toContain('/api/v1/action/place');

      // B-1 + M-4: runSandboxBlocksLive onProgress bundle switch aborts with PLAN_STALE & 0 block motions;
      // mutating onBlockStart arg or caller's bundle keepout_boxes mid-run does not affect executed poses/keepouts
      await adapter.loadBundle(finrayCoffee, 42);
      wsSentByUrl.length = 0;
      const b1BlocksRes = await adapter.runSandboxBlocksLive(
        [{ id: 'b1', kind: 'move_pose', pose: 'scan' }],
        { programId: 'template_coffee', toolId: 'soft_finray_gripper', speedScale: 0.3, keepoutActive: false },
        {
          onProgress: () => {
            void adapter.loadBundle(finrayPcb, 42, { skipRemoteActivate: true });
          },
        }
      );
      expect(b1BlocksRes.success).toBe(false);
      expect(b1BlocksRes.code).toBe('PLAN_STALE');
      expect(
        wsSentByUrl.filter((s) => s.msg.type === 'command' && s.msg.path === '/api/v1/action/move_to_pose')
      ).toHaveLength(0);

      const mutableKeepoutBundle: BundleFile = structuredClone(finrayCoffee);
      mutableKeepoutBundle.scene_manifest = {
        ...(mutableKeepoutBundle.scene_manifest ?? {}),
        keepout_boxes: [
          { name: 'orig_box', min_m: [0.1, 0.1, 0.0], max_m: [0.2, 0.2, 0.2] },
        ],
      };
      await adapter.loadBundle(mutableKeepoutBundle, 42);
      wsSentByUrl.length = 0;
      const m4Res = await adapter.runSandboxBlocksLive(
        [{ id: 'b_keep', kind: 'move_pose', pose: 'scan' }],
        { programId: 'template_coffee', toolId: 'soft_finray_gripper', speedScale: 0.3, keepoutActive: true },
        {
          onBlockStart: (_idx, blkArg) => {
            (blkArg as any).pose = 'tampered_callback_pose';
            mutableKeepoutBundle.scene_manifest!.keepout_boxes![0].min_m = [0.99, 0.99, 0.99];
          },
        }
      );
      expect(m4Res.success).toBe(true);
      const keepoutWrite = wsSentByUrl.find(
        (s) => s.msg.type === 'command' && s.msg.path === '/api/v1/workspace/keepout'
      );
      expect(keepoutWrite?.msg.body.boxes.some((b: any) => b.name === 'orig_box' && b.min_m[0] === 0.1)).toBe(true);
      expect(
        wsSentByUrl.some((s) => s.msg.type === 'command' && s.msg.body?.name === 'tampered_callback_pose')
      ).toBe(false);

      // M-3: Bundle change mid-acquireLease releases newly acquired lease & clears heartbeat immediately
      await adapter.loadBundle(finrayCoffee, 42);
      wsSentByUrl.length = 0;
      delayLeaseAck = true;
      const m3CycleP = adapter.runCycle();
      await new Promise((r) => setTimeout(r, 15));
      await adapter.loadBundle(finrayPcb, 42, { skipRemoteActivate: true });
      delayLeaseAck = false;
      releaseLeaseAck?.();
      const m3CycleRes = await m3CycleP;
      expect(m3CycleRes.success).toBe(false);
      expect(m3CycleRes.code).toBe('PLAN_STALE');
      expect(adapter.getGeneration()).toBe(0);
      expect((adapter as any).heartbeatTimer).toBeNull();
      expect(wsSentByUrl.some((s) => s.msg.type === 'release_lease')).toBe(true);

      // M-6: Out-of-order loadBundle (slow remote activate A followed by fast skipRemoteActivate B) keeps B active
      await adapter.init('./', { apiBaseUrl: 'http://192.168.42.62:8765' });
      delayActivate = true;
      const slowActivateA = adapter.loadBundle(finrayCoffee, 42);
      await new Promise((r) => setTimeout(r, 10));
      await adapter.loadBundle(finrayPcb, 42, { skipRemoteActivate: true });
      delayActivate = false;
      releaseActivate?.();
      await slowActivateA;
      expect(adapter.getCurrentBundle()?.scene_id).toBe(finrayPcb.scene_id);
      expect(adapter.getConfirmedBundle()).toBeNull();

      // M-5: Default-arg acquireLease() and stop() reject/abort when endpoint changes during ensureWsConnected
      (adapter as any).ws = null;
      delayWsOpen = true;
      const leaseNoArgP = adapter.acquireLease();
      adapter.configureEndpoint('http://192.168.42.63:8765');
      delayWsOpen = false;
      releaseWsOpen?.();
      await expect(leaseNoArgP).rejects.toMatchObject({ code: 'ENDPOINT_CHANGED' });
      expect(
        wsSentByUrl.filter((s) => s.url.includes('192.168.42.63') && s.msg.type === 'acquire_lease')
      ).toHaveLength(0);

      await adapter.init('./', { apiBaseUrl: 'http://192.168.42.64:8765' });
      await adapter.acquireLease(false);
      wsSentByUrl.length = 0;
      const stopNoArgP = adapter.stop();
      adapter.configureEndpoint('http://192.168.42.65:8765');
      await stopNoArgP;
      expect(
        wsSentByUrl.filter((s) => s.url.includes('192.168.42.65') && s.msg.path === '/api/v1/motion/stop')
      ).toHaveLength(0);

      // B-2 with operator token: emergencyStop still POSTs safety/e_stop to captured endpoint A with A's auth token even after A->B mid-stop
      await adapter.init('./', { apiBaseUrl: 'http://192.168.42.66:8765' });
      const unlockRes = await adapter.unlockOperator('1234');
      expect(unlockRes.ok).toBe(true);
      await adapter.acquireLease(false);
      httpReqs.length = 0;
      delayStopAck = true;
      const estopAuthP = adapter.emergencyStop();
      await new Promise((r) => setTimeout(r, 15));
      adapter.configureEndpoint('http://192.168.42.67:8765');
      delayStopAck = false;
      releaseStopAck?.();
      await estopAuthP;
      const aEstopReqs = httpReqs.filter((r) => r.url.includes('192.168.42.66') && r.url.includes('safety/e_stop'));
      const bEstopReqs = httpReqs.filter((r) => r.url.includes('192.168.42.67') && r.url.includes('safety/e_stop'));
      expect(aEstopReqs).toHaveLength(1);
      expect((aEstopReqs[0].headers as any)?.Authorization).toBe('Bearer tok-endpoint-A');
      expect(bEstopReqs).toHaveLength(0);

      await adapter.destroy();
    } finally {
      globalThis.fetch = origFetch;
      (globalThis as any).WebSocket = origWs;
    }
  });

  it('enforces Codex R4 M-1, M-2, M-7, M-8, M-9 in PhysicsEngineWorker, ArmdCoreWasm, toolDigest, and synced bundles', async () => {
    const coffeeBundle = readBundle('level1_coffee');
    const pcbBundle = readBundle('level3_pcb');
    const wasmBytes = fs.readFileSync(path.resolve(process.cwd(), 'public/wasm/armd_core.wasm'));

    // M-8: All synced bundles have 0 degree-based euler attributes in mjcf_xml
    for (const dir of fs.readdirSync(BUNDLES_DIR).sort()) {
      const p = path.join(BUNDLES_DIR, dir, 'bundle.json');
      if (!fs.existsSync(p)) continue;
      const b = JSON.parse(fs.readFileSync(p, 'utf8')) as BundleFile;
      expect(b.mjcf_xml).not.toMatch(/euler="(?:0 90 0|0 0 -?45)"/);
    }

    // M-7: Raw callJson({ op: 'set_keepout' }) & callJson({ op: 'set_tool_envelope' }) enforce TS full-envelope checkWorkspaceSync
    const core = await ArmdCoreWasm.loadFromBytes(wasmBytes);
    core.versionSync();
    core.initProfileSync('b601dm');
    const q0 = [0.0, -1.167, -1.565, 1.435, 0.0, Math.PI / 2];
    const fk = core.fkPoseSync(q0, false);
    const overflowPts: [number, number, number][] = [
      [0.03, 0.06, 0.02],
      [0.03, 0.06, -0.02],
      [0.03, -0.06, 0.02],
      [0.03, -0.06, -0.02],
      [0.05, 0.06, 0.02],
      [0.05, 0.06, -0.02],
      [0.05, -0.06, 0.02],
      [0.05, -0.06, -0.02],
      [0.04, 0.0, 0.0], // strictly interior to AABB; only caught when TS full-envelope checkWorkspaceSync runs
    ];
    const envViaCallJson = core.callJson({
      op: 'set_tool_envelope',
      tcp_offset: [0.02, 0, 0],
      extra_check_points_end_m: overflowPts,
    });
    expect(envViaCallJson.ok).toBe(true);
    const interiorPt = overflowPts[8];
    const r = fk.rot_mat!;
    const wx = fk.xyz![0] + r[0][0] * interiorPt[0] + r[0][1] * interiorPt[1] + r[0][2] * interiorPt[2];
    const wy = fk.xyz![1] + r[1][0] * interiorPt[0] + r[1][1] * interiorPt[1] + r[1][2] * interiorPt[2];
    const wz = fk.xyz![2] + r[2][0] * interiorPt[0] + r[2][1] * interiorPt[1] + r[2][2] * interiorPt[2];
    const koViaCallJson = core.callJson({
      op: 'set_keepout',
      boxes: [{ name: 'raw_calljson_box', min_m: [wx - 0.005, wy - 0.005, wz - 0.005], max_m: [wx + 0.005, wy + 0.005, wz + 0.005] }],
    });
    expect(koViaCallJson.ok).toBe(true);
    const wsCheck = core.checkWorkspaceSync(q0);
    expect(wsCheck.ok).toBe(true);
    expect(wsCheck.violated).toBe(true);
    expect(wsCheck.worst?.keepout).toBe(true);

    // M-9: f32 tolerance dedupe collapses [-1e-14, 0, 0] and [1e-6, 0, 0] cleanly so 17 points -> 16 (or <= MAX_EXTRA_CHECK_POINTS) consistently
    const f32DupPoints: [number, number, number][] = [
      [-1e-14, 0.0, 0.0],
      [1e-6, 0.0, 0.0],
    ];
    for (let i = 1; i <= 15; i++) {
      f32DupPoints.push([0.05, i * 0.01, 0.0]);
    }
    expect(dedupePointsF32Tol(f32DupPoints)).toHaveLength(16);
    expect(countEffectiveCheckPointsEndM([], [0, 0, 0], f32DupPoints)).toBe(16);
    expect(core.setToolEnvelopeSync([0, 0, 0], f32DupPoints, []).ok).toBe(true);

    // M-1 & M-2: PhysicsEngineWorker rejects malformed keepout shapes & f32-degenerate bounds BEFORE initProfileSync/hotSwapTool, preserving prior state
    const worker = new PhysicsEngineWorker();
    await worker.init('./public');
    await worker.loadBundle(coffeeBundle, 42);
    (worker as any).stepSimulation(worker.getSnapshot().positions, 0.02);
    const tBefore = worker.getSnapshot().simTimeS;
    expect(tBefore).toBeGreaterThan(0);

    const malformedKeepouts: any[] = [
      { keepout_boxes: {} }, // non-array
      { keepout_boxes: [{ name: 'short_vec', min_m: [0.1, 0.2], max_m: [0.2, 0.3, 0.4] }] },
      { keepout_boxes: [{ name: 'long_vec', min_m: [0.1, 0.2, 0.3, 0.4], max_m: [0.2, 0.3, 0.4] }] },
      { keepout_boxes: [{ name: 'str_coerce', min_m: ['0.1', 0.2, 0.3], max_m: [0.2, 0.3, 0.4] }] },
      { keepout_boxes: [{ name: 'missing_max', min_m: [0.1, 0.2, 0.3] }] },
      { keepout_boxes: [{ name: 'f32_degen', min_m: [1.0, 0.0, 0.0], max_m: [1.000000001, 0.5, 0.5] }] },
    ];
    for (const badSm of malformedKeepouts) {
      await expect(
        worker.loadBundle(
          {
            ...coffeeBundle,
            scene_manifest: { ...(coffeeBundle.scene_manifest ?? {}), ...badSm },
          },
          42
        )
      ).rejects.toThrow();
      (worker as any).stepSimulation(worker.getSnapshot().positions, 0.01);
      expect(worker.getSnapshot().simTimeS).toBeGreaterThan(tBefore);
    }

    // M-2 in setConfig: f32-degenerate customKeepoutBoxes rejects BEFORE hotSwapTool
    const tBeforeCfg = worker.getSnapshot().simTimeS;
    await expect(
      worker.setConfig({
        programId: 'level1_coffee',
        toolId: 'wide_cup_gripper',
        speedScale: 0.3,
        keepoutActive: true,
        customKeepoutBoxes: [{ name: 'f32_degen_cfg', min: [1.0, 0.0, 0.0], max: [1.000000001, 0.5, 0.5] }],
      })
    ).rejects.toThrow();
    expect((worker as any).activeToolId).toBe('default');
    (worker as any).stepSimulation(worker.getSnapshot().positions, 0.01);
    expect(worker.getSnapshot().simTimeS).toBeGreaterThan(tBeforeCfg);

    // M-8 startup loadBundle on level3_pcb keeps zero stale degree-based eulers
    await worker.loadBundle(pcbBundle, 42);
    expect((worker as any).activeToolId).toBe('suction');

    // R5-1: validateKeepoutBoxesPure rejects fround -> Infinity ([0,0,0] vs [1e100,1,1]) BEFORE initProfileSync
    const tBeforeR5 = worker.getSnapshot().simTimeS;
    await expect(
      worker.loadBundle(
        {
          ...coffeeBundle,
          scene_manifest: {
            ...(coffeeBundle.scene_manifest ?? {}),
            keepout_boxes: [{ name: 'inf_f32', min_m: [0, 0, 0], max_m: [1e100, 1, 1] }],
          },
        },
        42
      )
    ).rejects.toThrow();
    expect((worker as any).activeToolId).toBe('suction');
    (worker as any).stepSimulation(worker.getSnapshot().positions, 0.01);
    expect(worker.getSnapshot().simTimeS).toBeGreaterThan(tBeforeR5);

    // R5-9: callJson({ op: 'sample_path' }) delegates directly to samplePathSync for rejected, invalid, and non-numeric path IDs
    expect(core.callJson({ op: 'sample_path', path_id: 'bad' as any, t_s: 0.01 })).toMatchObject({
      ok: false,
      code: 'INVALID_COMMAND',
    });
    expect(core.callJson({ op: 'sample_path', path_id: 987654, t_s: 0.01 })).toMatchObject({
      ok: false,
      code: 'INVALID_COMMAND',
    });

    // R6 M8: Keep-out name > 64 UTF-8 bytes (30 CJK chars = 90 bytes) rejected BEFORE initProfileSync
    const cjk30 = '禁'.repeat(30);
    expect(cjk30.length).toBe(30);
    expect(new TextEncoder().encode(cjk30).length).toBe(90);
    const tBeforeM8 = worker.getSnapshot().simTimeS;
    await expect(
      worker.loadBundle(
        {
          ...coffeeBundle,
          scene_manifest: {
            ...(coffeeBundle.scene_manifest ?? {}),
            keepout_boxes: [{ name: cjk30, min_m: [0, 0, 0], max_m: [0.1, 0.1, 0.1] }],
          },
        },
        42
      )
    ).rejects.toThrow(/UTF-8/);
    expect((worker as any).activeToolId).toBe('suction');
    (worker as any).stepSimulation(worker.getSnapshot().positions, 0.01);
    expect(worker.getSnapshot().simTimeS).toBeGreaterThan(tBeforeM8);

    // R6 m1: callJson({ op: 'plan_cartesian' }) returns structured INVALID_COMMAND on malformed q0_motor/goal instead of throwing TypeError
    expect(core.callJson({ op: 'plan_cartesian' })).toMatchObject({ ok: false, code: 'INVALID_COMMAND' });
    expect(core.callJson({ op: 'plan_cartesian', q0_motor: [0, 0] })).toMatchObject({ ok: false, code: 'INVALID_COMMAND' });
    expect(core.callJson({ op: 'plan_cartesian', q0_motor: [0, 0, 0, 0, 0, 0], goal: null })).toMatchObject({
      ok: false,
      code: 'INVALID_COMMAND',
    });

    // R6 m2: Nested object key-order differences inside armd.grasp do not trigger false manifest conflict
    const finrayManifestR6 = SOFT_FINRAY_TOOL_FIXTURE;
    const reorderedGraspManifest: any = {
      ...structuredClone(finrayManifestR6),
      armd: {
        ...structuredClone(finrayManifestR6.armd),
        grasp: Object.fromEntries(Object.entries(finrayManifestR6.armd!.grasp!).reverse()),
      },
    };
    const reorderedBundle: BundleFile = {
      ...coffeeBundle,
      tool_id: 'soft_finray_gripper',
      tool_manifest: reorderedGraspManifest,
      tool_packs: {
        ...(coffeeBundle.tool_packs ?? {}),
        soft_finray_gripper: {
          ...coffeeBundle.tool_packs!.soft_finray_gripper!,
          tool_manifest: structuredClone(finrayManifestR6),
        },
      },
    };
    await worker.loadBundle(reorderedBundle, 42);
    expect((worker as any).activeToolId).toBe('soft_finray_gripper');
  });

  it('enforces Codex R5 R5-2..R5-8 in ArmdLiveAdapter', async () => {
    const coffeeBundle = readBundle('level1_coffee');
    const pcbBundle = readBundle('level3_pcb');
    const finrayManifest = SOFT_FINRAY_TOOL_FIXTURE;
    const finrayDigest = await computeToolConfigDigest(finrayManifest, 'b601dm');
    const finrayCoffee: BundleFile = {
      ...coffeeBundle,
      tool_id: 'soft_finray_gripper',
      tool_manifest: finrayManifest,
      tool_packs: {
        ...(coffeeBundle.tool_packs ?? {}),
        soft_finray_gripper: {
          config_digest: finrayDigest,
          tool_manifest: { ...finrayManifest, config_digest: finrayDigest },
        },
      },
    };
    const finrayPcb: BundleFile = {
      ...pcbBundle,
      tool_id: 'soft_finray_gripper',
      tool_manifest: finrayManifest,
      tool_packs: {
        ...(pcbBundle.tool_packs ?? {}),
        soft_finray_gripper: {
          config_digest: finrayDigest,
          tool_manifest: { ...finrayManifest, config_digest: finrayDigest },
        },
      },
    };
    const finrayPcbInspect: BundleFile = {
      ...readBundle('level4_inspection'),
      tool_id: 'soft_finray_gripper',
      tool_manifest: finrayManifest,
      tool_packs: {
        ...(readBundle('level4_inspection').tool_packs ?? {}),
        soft_finray_gripper: {
          config_digest: finrayDigest,
          tool_manifest: { ...finrayManifest, config_digest: finrayDigest },
        },
      },
    };

    const origFetch = globalThis.fetch;
    const origWs = (globalThis as any).WebSocket;
    const wsSent: any[] = [];
    const activateOrder: Array<{ scene: string; phase: 'start' | 'end' }> = [];
    const detectLabelsSeen: Array<string | null> = [];
    let activeWsInstance: any = null;
    let holdFirstActivate = false;
    let releaseFirstActivate: (() => void) | null = null;
    let holdFirstSnap = false;
    let releaseFirstSnap: (() => void) | null = null;
    let holdFirstMove = false;
    let releaseFirstMove: (() => void) | null = null;
    let estopMode: 'ok' | '403' | '500' | 'reject' = 'ok';
    let snapCounter = 0;

    class R5StubWs {
      static OPEN = 1;
      public readyState = 1;
      public onopen: ((ev?: any) => void) | null = null;
      public onmessage: ((ev: { data: string }) => void) | null = null;
      public onclose: (() => void) | null = null;
      public onerror: ((ev?: any) => void) | null = null;
      private listeners = new Map<string, Array<(ev?: any) => void>>();

      constructor(_url: string) {
        activeWsInstance = this;
        queueMicrotask(() => this.fire('open', {}));
      }

      addEventListener(type: string, fn: (ev?: any) => void) {
        const list = this.listeners.get(type) ?? [];
        list.push(fn);
        this.listeners.set(type, list);
      }

      removeEventListener(type: string, fn: (ev?: any) => void) {
        const list = this.listeners.get(type) ?? [];
        this.listeners.set(type, list.filter((f) => f !== fn));
      }

      fire(type: string, ev: any) {
        if (type === 'open') this.onopen?.(ev);
        if (type === 'message') this.onmessage?.(ev);
        if (type === 'close') this.onclose?.(ev);
        if (type === 'error') this.onerror?.(ev);
        for (const fn of this.listeners.get(type) ?? []) fn(ev);
      }

      send(raw: string) {
        const msg = JSON.parse(raw);
        wsSent.push(msg);
        if (msg.type === 'acquire_lease') {
          queueMicrotask(() =>
            this.fire('message', {
              data: JSON.stringify({
                type: 'lease_granted',
                seq: msg.seq,
                generation: 20 + msg.seq,
                client_id: msg.client_id,
              }),
            })
          );
          return;
        }
        if (msg.type === 'command') {
          const emitAck = () =>
            this.fire('message', {
              data: JSON.stringify({ type: 'command_ack', request_id: msg.request_id, ok: true, revision: 1 }),
            });
          if (msg.path === '/api/v1/action/move_to_pose' && holdFirstMove) {
            holdFirstMove = false;
            releaseFirstMove = emitAck;
          } else {
            queueMicrotask(emitAck);
          }
        }
      }

      close() {
        this.readyState = 3;
      }
    }

    let currentSceneOnServer = 'coffee_kiosk';
    try {
      (globalThis as any).WebSocket = R5StubWs;
      globalThis.fetch = (async (input: any, init?: RequestInit) => {
        const u = String(input);
        if (u.includes('/api/v1/safety/describe')) {
          return {
            ok: true,
            status: 200,
            json: async () => ({ device: { follower: 'sim' }, limits: {}, hardware: {} }),
          } as Response;
        }
        if (u.includes('/api/v1/sandbox/activate')) {
          const parsed = typeof init?.body === 'string' ? JSON.parse(init.body) : {};
          const scene = String(parsed.scene || '');
          activateOrder.push({ scene, phase: 'start' });
          if (holdFirstActivate) {
            holdFirstActivate = false;
            await new Promise<void>((res) => {
              releaseFirstActivate = res;
            });
          }
          currentSceneOnServer = scene;
          activateOrder.push({ scene, phase: 'end' });
          return { ok: true, status: 200, json: async () => ({ ok: true }) } as Response;
        }
        if (u.includes('/api/v1/sandbox/state')) {
          if (holdFirstSnap) {
            holdFirstSnap = false;
            await new Promise<void>((res) => {
              releaseFirstSnap = res;
            });
          }
          snapCounter += 1;
          return {
            ok: true,
            status: 200,
            json: async () => ({
              mode: 'sim',
              active_scene: currentSceneOnServer,
              active_tool: 'soft_finray_gripper',
              robot: 'b601dm',
              seq: snapCounter,
              positions: [0, 0, 0, 0, 0, 1.57, 0],
              io: { fixture_test_pass: true },
            }),
          } as Response;
        }
        if (u.includes('/api/v1/sandbox/bundle')) {
          return {
            ok: true,
            status: 200,
            json: async () => ({
              robot: 'b601dm',
              active_scene: currentSceneOnServer,
              active_tool: 'soft_finray_gripper',
              tool_manifest: finrayManifest,
            }),
          } as Response;
        }
        if (u.includes('/api/v1/observation')) {
          return { ok: true, status: 200, json: async () => ({ epoch_id: 950, io: {} }) } as Response;
        }
        if (u.includes('/api/v1/detection/trigger')) {
          const urlObj = new URL(u);
          // Read trigger pipeline; ArmdLiveAdapter filters hits client-side, verify label via trigger/latest or hits
          void urlObj;
          return {
            ok: true,
            status: 200,
            json: async () => ({
              detections: [
                { label: 'cup_original', score: 0.92, box_norm: [0.4, 0.4, 0.5, 0.5] },
                { label: 'cup_tampered', score: 0.99, box_norm: [0.1, 0.1, 0.2, 0.2] },
              ],
            }),
          } as Response;
        }
        if (u.includes('/api/v1/action/grasp')) {
          const body = typeof init?.body === 'string' ? JSON.parse(init.body) : {};
          detectLabelsSeen.push(body.label ?? null);
          return { ok: true, status: 200, json: async () => ({ reachable: true }) } as Response;
        }
        if (u.includes('/api/v1/safety/e_stop')) {
          if (estopMode === 'reject') {
            throw new Error('ECONNREFUSED');
          }
          if (estopMode === '403') {
            return {
              ok: false,
              status: 403,
              json: async () => ({ code: 'OPERATOR_REQUIRED', message: 'Operator PIN required' }),
            } as Response;
          }
          if (estopMode === '500') {
            return {
              ok: false,
              status: 500,
              json: async () => ({ message: 'Internal fault' }),
            } as Response;
          }
          return { ok: true, status: 200, json: async () => ({ ok: true }) } as Response;
        }
        return { ok: true, status: 200, json: async () => ({ ok: true }) } as Response;
      }) as typeof fetch;

      const adapter = new ArmdLiveAdapter();
      await adapter.init('./', { apiBaseUrl: 'http://192.168.42.71:8765' });

      // R5-2: Late lease_granted arriving after pendingLease removal/timeout must release_lease immediately and NOT set generation/heartbeat
      wsSent.length = 0;
      activeWsInstance.fire('message', {
        data: JSON.stringify({
          type: 'lease_granted',
          seq: 999999,
          generation: 777,
          client_id: 'late_ghost',
        }),
      });
      expect(adapter.getGeneration()).toBe(0);
      expect((adapter as any).heartbeatTimer).toBeNull();
      expect(wsSent.some((m) => m.type === 'release_lease' && m.generation === 777)).toBe(true);

      // R5-4: Concurrent loadBundle(A), loadBundle(B), loadBundle(C) serializes POSTs: A completes first, stale B is skipped, C runs last and wins
      activateOrder.length = 0;
      holdFirstActivate = true;
      const pA = adapter.loadBundle(finrayCoffee, 42);
      await new Promise((r) => setTimeout(r, 10));
      const pB = adapter.loadBundle(finrayPcb, 42);
      const pC = adapter.loadBundle(finrayPcbInspect, 42);
      releaseFirstActivate?.();
      await Promise.all([pA, pB, pC]);
      expect(activateOrder).toEqual([
        { scene: finrayCoffee.scene_id, phase: 'start' },
        { scene: finrayCoffee.scene_id, phase: 'end' },
        { scene: finrayPcbInspect.scene_id, phase: 'start' },
        { scene: finrayPcbInspect.scene_id, phase: 'end' },
      ]);
      expect(adapter.getCurrentBundle()?.scene_id).toBe(finrayPcbInspect.scene_id);
      expect(adapter.getConfirmedBundle()?.scene_id).toBe(finrayPcbInspect.scene_id);

      // R5-5: emergencyStop rejects on 403, 500, and fetch reject (never resolves silently)
      estopMode = '403';
      await expect(adapter.emergencyStop()).rejects.toMatchObject({ code: 'OPERATOR_REQUIRED' });
      estopMode = '500';
      await expect(adapter.emergencyStop()).rejects.toThrow(/Internal fault|HTTP 500/);
      estopMode = 'reject';
      await expect(adapter.emergencyStop()).rejects.toThrow(/ECONNREFUSED/);
      estopMode = 'ok';

      // R5-7 + M7: Default-arg getSnapshot() discards response and bundle switch clears latestSnapshot
      await adapter.loadBundle(finrayCoffee, 42);
      const freshSnap = await adapter.getSnapshot();
      expect(freshSnap).not.toBeNull();
      expect(freshSnap!.seq).toBeGreaterThan(0);
      holdFirstSnap = true;
      const staleSnapP = adapter.getSnapshot();
      await new Promise((r) => setTimeout(r, 10));
      await adapter.loadBundle(finrayPcb, 42, { skipRemoteActivate: true });
      releaseFirstSnap?.();
      const staleSnapOut = await staleSnapP;
      expect(staleSnapOut).toBeNull();
      expect((adapter as any).latestSnapshot).toBeNull();

      // R5-8: Final onProgress bundle switch returns PLAN_STALE in BOTH runCycle and runSandboxBlocksLive
      await adapter.loadBundle(finrayCoffee, 42);
      await adapter.setConfig({
        programId: 'template_coffee',
        toolId: 'soft_finray_gripper',
        speedScale: 0.3,
        keepoutActive: false,
      });
      let cycleSnaps = 0;
      const r58Cycle = await adapter.runCycle(() => {
        cycleSnaps += 1;
        if (cycleSnaps === 2) {
          void adapter.loadBundle(finrayPcb, 42, { skipRemoteActivate: true });
        }
      });
      expect(r58Cycle.success).toBe(false);
      expect(r58Cycle.code).toBe('PLAN_STALE');

      await adapter.loadBundle(finrayCoffee, 42);
      let blockSnaps = 0;
      const r58Blocks = await adapter.runSandboxBlocksLive(
        [{ id: 'b1', kind: 'move_pose', pose: 'scan' }],
        { programId: 'template_coffee', toolId: 'soft_finray_gripper', speedScale: 0.3, keepoutActive: false },
        {
          onProgress: () => {
            blockSnaps += 1;
            if (blockSnaps === 3) {
              void adapter.loadBundle(finrayPcb, 42, { skipRemoteActivate: true });
            }
          },
        }
      );
      expect(r58Blocks.success).toBe(false);
      expect(r58Blocks.code).toBe('PLAN_STALE');

      // R5-6: runSandboxBlocksLive snapshots opts.targetLabel & opts.signal at entry (onBlockStart mutations ignored)
      await adapter.loadBundle(finrayCoffee, 42);
      detectLabelsSeen.length = 0;
      const entrySigCtl = new AbortController();
      const swappedAbortedCtl = new AbortController();
      swappedAbortedCtl.abort();
      const mutableOpts: any = {
        targetLabel: 'cup_original',
        signal: entrySigCtl.signal,
        onBlockStart: () => {
          mutableOpts.targetLabel = 'cup_tampered';
          mutableOpts.signal = swappedAbortedCtl.signal;
        },
      };
      const r56Res = await adapter.runSandboxBlocksLive(
        [
          { id: 'd1', kind: 'detect', vision: 'yolo' },
          { id: 'p1', kind: 'pick' },
        ],
        { programId: 'template_coffee', toolId: 'soft_finray_gripper', speedScale: 0.3, keepoutActive: false },
        mutableOpts
      );
      expect(r56Res.success).toBe(true);
      expect(detectLabelsSeen).toEqual(['cup_original']);

      // R5-3: Overlapping run1 exiting stale/late must NOT stop/release run2's active lease & heartbeat
      await adapter.loadBundle(finrayCoffee, 42);
      holdFirstMove = true;
      const run1P = adapter.runSandboxBlocksLive(
        [{ id: 'r1', kind: 'move_pose', pose: 'scan' }],
        { programId: 'template_coffee', toolId: 'soft_finray_gripper', speedScale: 0.3, keepoutActive: false }
      );
      await new Promise((r) => setTimeout(r, 15));
      const releaseRun1Move = releaseFirstMove;
      // Start run2 while run1 is paused in move_to_pose, and pause run2 in its move_to_pose
      holdFirstMove = true;
      const run2P = adapter.runSandboxBlocksLive(
        [{ id: 'r2', kind: 'move_pose', pose: 'scan' }],
        { programId: 'template_coffee', toolId: 'soft_finray_gripper', speedScale: 0.3, keepoutActive: false }
      );
      await new Promise((r) => setTimeout(r, 15));
      const releaseRun2Move = releaseFirstMove;
      wsSent.length = 0;
      // Unblock run1 while run2 is still active -> run1 detects supersession, exits stale, and MUST NOT stop or release run2's lease/heartbeat
      releaseRun1Move?.();
      const run1Res = await run1P;
      expect(run1Res.success).toBe(false);
      expect(run1Res.code).toBe('PLAN_STALE');
      expect(wsSent.some((m) => m.type === 'release_lease')).toBe(false);
      expect(wsSent.some((m) => m.type === 'command' && m.path === '/api/v1/motion/stop')).toBe(false);
      expect((adapter as any).heartbeatTimer).not.toBeNull();
      expect(adapter.getGeneration()).toBeGreaterThan(0);
      // Finish run2 cleanly
      releaseRun2Move?.();
      const run2Res = await run2P;
      expect(run2Res.success).toBe(true);

      await adapter.destroy();
    } finally {
      globalThis.fetch = origFetch;
      (globalThis as any).WebSocket = origWs;
    }
  });

  it('enforces Codex R6 B1, M1, M2, M3, M4, M5, M7 in ArmdLiveAdapter', async () => {
    const coffeeBundle = readBundle('level1_coffee');
    const pcbBundle = readBundle('level3_pcb');
    const inspectBundle = readBundle('level4_inspection');
    const finrayManifest = SOFT_FINRAY_TOOL_FIXTURE;
    const finrayDigest = await computeToolConfigDigest(finrayManifest, 'b601dm');
    const mkBundle = (base: BundleFile): BundleFile => ({
      ...base,
      tool_id: 'soft_finray_gripper',
      tool_manifest: finrayManifest,
      tool_packs: {
        ...(base.tool_packs ?? {}),
        soft_finray_gripper: {
          config_digest: finrayDigest,
          tool_manifest: { ...finrayManifest, config_digest: finrayDigest },
        },
      },
    });
    const finrayCoffee = mkBundle(coffeeBundle);
    const finrayPcb = mkBundle(pcbBundle);
    const finrayInspect = mkBundle(inspectBundle);

    const origFetch = globalThis.fetch;
    const origWs = (globalThis as any).WebSocket;
    const wsSent: any[] = [];
    let activeWs: any = null;
    let activeSceneOnServer = coffeeBundle.scene_id;
    let failStateAndObs = false;
    let hangObs = false;
    let hangActivateOn61 = false;
    let pauseNextActivate = false;
    let releasePausedActivate: (() => void) | null = null;
    let failActivateC = false;
    let holdHomeAck = false;
    let releaseHomeAck: (() => void) | null = null;
    let estopStatus = 200;

    class R6StubWs {
      static OPEN = 1;
      public readyState = 1;
      public onopen: ((ev?: any) => void) | null = null;
      public onmessage: ((ev: { data: string }) => void) | null = null;
      public onclose: (() => void) | null = null;
      public onerror: ((ev?: any) => void) | null = null;
      private listeners = new Map<string, Array<(ev?: any) => void>>();

      constructor(_url: string) {
        activeWs = this;
        queueMicrotask(() => this.fire('open', {}));
      }

      addEventListener(type: string, fn: (ev?: any) => void) {
        const list = this.listeners.get(type) ?? [];
        list.push(fn);
        this.listeners.set(type, list);
      }

      removeEventListener(type: string, fn: (ev?: any) => void) {
        const list = this.listeners.get(type) ?? [];
        this.listeners.set(type, list.filter((f) => f !== fn));
      }

      fire(type: string, ev: any) {
        if (type === 'open') this.onopen?.(ev);
        if (type === 'message') this.onmessage?.(ev);
        if (type === 'close') this.onclose?.(ev);
        if (type === 'error') this.onerror?.(ev);
        for (const fn of this.listeners.get(type) ?? []) fn(ev);
      }

      send(raw: string) {
        const msg = JSON.parse(raw);
        wsSent.push(msg);
        if (msg.type === 'acquire_lease') {
          queueMicrotask(() =>
            this.fire('message', {
              data: JSON.stringify({
                type: 'lease_granted',
                seq: msg.seq,
                generation: 40 + msg.seq,
                client_id: msg.client_id,
              }),
            })
          );
          return;
        }
        if (msg.type === 'command') {
          const emitAck = () =>
            this.fire('message', {
              data: JSON.stringify({ type: 'command_ack', request_id: msg.request_id, ok: true, revision: 1 }),
            });
          if (msg.path === '/api/v1/motion/home' && holdHomeAck) {
            holdHomeAck = false;
            releaseHomeAck = emitAck;
          } else {
            queueMicrotask(emitAck);
          }
        }
      }

      close() {
        this.readyState = 3;
      }
    }

    try {
      (globalThis as any).WebSocket = R6StubWs;
      globalThis.fetch = (async (input: any, init?: RequestInit) => {
        const u = String(input);
        if (u.includes('/api/v1/safety/describe')) {
          return {
            ok: true,
            status: 200,
            json: async () => ({ device: { follower: 'sim' }, limits: {}, hardware: {} }),
          } as Response;
        }
        if (u.includes('/api/v1/sandbox/activate')) {
          if (u.includes('192.168.42.81') && hangActivateOn61) {
            return await new Promise<Response>((_resolve, reject) => {
              init?.signal?.addEventListener('abort', () => {
                const abortErr: any = new Error('Aborted');
                abortErr.name = 'AbortError';
                reject(abortErr);
              });
            });
          }
          const parsed = typeof init?.body === 'string' ? JSON.parse(init.body) : {};
          const scene = String(parsed.scene || '');
          if (pauseNextActivate) {
            pauseNextActivate = false;
            await new Promise<void>((res) => {
              releasePausedActivate = res;
            });
          }
          if (failActivateC && scene === inspectBundle.scene_id) {
            return {
              ok: false,
              status: 500,
              json: async () => ({ code: 'ACTIVATE_FAILED', message: 'Simulated C failure' }),
            } as Response;
          }
          activeSceneOnServer = scene;
          return { ok: true, status: 200, json: async () => ({ ok: true }) } as Response;
        }
        if (u.includes('/api/v1/sandbox/state')) {
          if (failStateAndObs) {
            return { ok: false, status: 500, json: async () => ({ ok: false }) } as Response;
          }
          return {
            ok: true,
            status: 200,
            json: async () => ({
              mode: 'sim',
              active_scene: activeSceneOnServer,
              active_tool: 'soft_finray_gripper',
              robot: 'b601dm',
              seq: 1,
              positions: [0, 0, 0, 0, 0, 1.57, 0],
              io: { fixture_test_pass: true },
            }),
          } as Response;
        }
        if (u.includes('/api/v1/sandbox/bundle')) {
          return {
            ok: true,
            status: 200,
            json: async () => ({
              robot: 'b601dm',
              active_scene: activeSceneOnServer,
              active_tool: 'soft_finray_gripper',
              tool_manifest: finrayManifest,
            }),
          } as Response;
        }
        if (u.includes('/api/v1/observation')) {
          if (hangObs) {
            return await new Promise<Response>(() => {});
          }
          if (failStateAndObs) {
            return { ok: false, status: 500, json: async () => ({ ok: false }) } as Response;
          }
          return { ok: true, status: 200, json: async () => ({ epoch_id: 960, io: { fixture_test_pass: true } }) } as Response;
        }
        if (u.includes('/api/v1/safety/e_stop')) {
          if (estopStatus >= 400) {
            return { ok: false, status: estopStatus, json: async () => ({ message: 'e_stop error' }) } as Response;
          }
          return { ok: true, status: 200, json: async () => ({ ok: true }) } as Response;
        }
        return { ok: true, status: 200, json: async () => ({ ok: true }) } as Response;
      }) as typeof fetch;

      const adapter = new ArmdLiveAdapter();
      await adapter.init('./', { apiBaseUrl: 'http://192.168.42.81:8765' });

      // M2: Compensating release_lease ACK after retry B installed new lease MUST NOT clear retry B's lease or heartbeat
      const lateRelStartLen = wsSent.length;
      activeWs.fire('message', {
        data: JSON.stringify({ type: 'lease_granted', seq: 88888, generation: 99, client_id: 'old_timeout' }),
      });
      const compRelMsg = wsSent.slice(lateRelStartLen).find((m) => m.type === 'release_lease' && m.generation === 99);
      expect(compRelMsg).toBeDefined();
      const retryB = await adapter.acquireLease(false);
      expect(retryB.ok).toBe(true);
      const retryBGen = adapter.getGeneration();
      expect(retryBGen).toBeGreaterThan(0);
      expect((adapter as any).heartbeatTimer).not.toBeNull();
      // Server emits compensating lease_released (with seq & old generation, plus bare un-sequenced test)
      activeWs.fire('message', {
        data: JSON.stringify({ type: 'lease_released', seq: compRelMsg.seq, generation: 99 }),
      });
      expect(adapter.getGeneration()).toBe(retryBGen);
      expect((adapter as any).heartbeatTimer).not.toBeNull();
      await adapter.releaseLease();

      // M3: loadBundle(O) -> loadBundle(A) (in-flight POST reaches server & switches server to A) + queued loadBundle(C) fails -> O MUST NOT remain confirmed!
      await adapter.loadBundle(finrayCoffee, 42);
      expect(adapter.getConfirmedBundle()?.scene_id).toBe(coffeeBundle.scene_id);
      failActivateC = true;
      pauseNextActivate = true;
      const pActivateA = adapter.loadBundle(finrayPcb, 42);
      await new Promise((r) => setTimeout(r, 10));
      const pActivateC = adapter.loadBundle(finrayInspect, 42);
      releasePausedActivate?.();
      await pActivateA;
      await expect(pActivateC).rejects.toThrow(/Simulated C failure/);
      failActivateC = false;
      expect(adapter.getConfirmedBundle()).toBeNull();
      expect((adapter as any).confirmedSimIdentity).toBeNull();
      expect((adapter as any).remoteBundleNeedsSync).toBe(true);

      // M7: Switching bundle clears latestSnapshot so subsequent state/obs failure returns null (never leaks old fixture_test_pass)
      await adapter.loadBundle(finrayCoffee, 42);
      const cachedSnap = await adapter.getSnapshot();
      expect(cachedSnap?.io?.fixture_test_pass).toBe(true);
      await adapter.loadBundle(finrayPcb, 42, { skipRemoteActivate: true });
      failStateAndObs = true;
      expect(await adapter.getSnapshot()).toBeNull();
      failStateAndObs = false;

      // B1 + M1: While run A is paused in home, early-rejected run B (policyEnabled=true) does NOT steal activeRunOwnerId;
      // then real run C supersedes run A -> run A aborts at sendCommand without sending 'open'/'scan' and without releasing C's lease
      await adapter.loadBundle(finrayCoffee, 42);
      await adapter.setConfig({
        programId: 'template_coffee',
        toolId: 'soft_finray_gripper',
        speedScale: 0.3,
        keepoutActive: false,
      });
      holdHomeAck = true;
      const runCycleA = adapter.runCycle();
      await new Promise((r) => setTimeout(r, 15));
      const releaseHomeA = releaseHomeAck;
      // M1: Invalid run B returns INVALID_COMMAND synchronously without touching A's ownership
      const badRunB = await adapter.runSandboxBlocksLive(
        [{ id: 'bad', kind: 'move_pose', pose: 'scan' }],
        { programId: 'template_coffee', toolId: 'soft_finray_gripper', speedScale: 0.3, keepoutActive: false, policyEnabled: true }
      );
      expect(badRunB.success).toBe(false);
      expect(badRunB.code).toBe('INVALID_COMMAND');
      // Now start legitimate run C (paused at its home too) -> supersedes A
      holdHomeAck = true;
      const runBlocksC = adapter.runSandboxBlocksLive(
        [{ id: 'c1', kind: 'move_pose', pose: 'scan' }],
        { programId: 'template_coffee', toolId: 'soft_finray_gripper', speedScale: 0.3, keepoutActive: false }
      );
      await new Promise((r) => setTimeout(r, 15));
      const releaseHomeC = releaseHomeAck;
      const sentBeforeUnblockA = wsSent.length;
      releaseHomeA?.();
      const resA = await runCycleA;
      expect(resA.success).toBe(false);
      expect(resA.code).toBe('PLAN_STALE');
      const sentAfterA = wsSent.slice(sentBeforeUnblockA);
      expect(sentAfterA.some((m) => m.path === '/api/v1/action/gripper' || m.path === '/api/v1/motion/stop' || m.type === 'release_lease')).toBe(false);
      releaseHomeC?.();
      const resC = await runBlocksC;
      expect(resC.success).toBe(true);

      // M5: emergencyStop resolves/rejects immediately via HTTP safety/e_stop even when /api/v1/observation hangs inside stop()
      await adapter.acquireLease(false);
      (adapter as any).epochSeen = false;
      hangObs = true;
      const t0 = Date.now();
      await adapter.emergencyStop();
      expect(Date.now() - t0).toBeLessThan(1000);
      estopStatus = 500;
      await expect(adapter.emergencyStop()).rejects.toThrow(/e_stop error|HTTP 500/);
      estopStatus = 200;
      hangObs = false;
      await adapter.releaseLease();

      // M4: Hung POST api/v1/sandbox/activate on endpoint A does NOT block subsequent loadBundle after configureEndpoint(B)
      hangActivateOn61 = true;
      const hungActA = adapter.loadBundle(finrayCoffee, 42);
      await new Promise((r) => setTimeout(r, 10));
      adapter.configureEndpoint('http://192.168.42.82:8765');
      await expect(hungActA).rejects.toMatchObject({ code: 'ENDPOINT_CHANGED' });
      const tActB = Date.now();
      await adapter.loadBundle(finrayPcb, 42);
      expect(Date.now() - tActB).toBeLessThan(1000);
      expect(adapter.getConfirmedBundle()?.scene_id).toBe(pcbBundle.scene_id);
      hangActivateOn61 = false;

      await adapter.destroy();
    } finally {
      globalThis.fetch = origFetch;
      (globalThis as any).WebSocket = origWs;
    }
  });

  it('R7: closes B1, B2, M1..M7, m1, and m2 security & concurrency regressions', async () => {
    // 1. m1: toolDigest rejects unknown robotId (even when manifest.robots omitted) and non-string manifest.id
    expect(() =>
      canonicalToolConfigPayload(
        { id: 'custom_probe', kind: 'gripper', tcp_offset: [0, 0, 0.05] },
        'unknown_arm_9000'
      )
    ).toThrow(/Unknown robot_id/i);
    expect(() =>
      computeToolConfigDigestSync(
        { id: ['s'] as any, kind: 'gripper', tcp_offset: [0, 0, 0.05] },
        'b601dm'
      )
    ).toThrow(/id must be/i);
    expect(() =>
      computeToolConfigDigestSync(
        { id: 123 as any, kind: 'gripper', tcp_offset: [0, 0, 0.05] },
        'b601dm'
      )
    ).toThrow(/id must be/i);

    // 2. M7: sync_tool_packs_and_bundles normalizes robot aliases consistently with toolDigest.ts
    expect(normalizeRobotAlias('rebot_b601dm')).toBe('b601dm');
    expect(normalizeRobotAlias('rebot_b601_rs')).toBe('b601rs');
    expect(normalizeRobotAlias('so-arm101')).toBe('so101');
    expect(normalizeRobotAlias('so_arm100')).toBe('so100');

    // 3. m2: atomicWriteBundleFiles rolls back earlier files cleanly if a later rename fails
    const tmpRoot = fs.mkdtempSync(path.join(os.tmpdir(), 'rebot-r7-m2-'));
    try {
      const f1 = path.join(tmpRoot, 'b1.json');
      const f2 = path.join(tmpRoot, 'b2.json');
      fs.writeFileSync(f1, '{"v":1}\n');
      fs.writeFileSync(f2, '{"v":1}\n');
      const flakyFs = {
        ...fs,
        renameSync(src: fs.PathLike, dst: fs.PathLike) {
          if (String(dst) === f2 && !String(src).includes('.bak-')) {
            throw new Error('ENOSPC simulated rename failure on b2');
          }
          return fs.renameSync(src, dst);
        },
      };
      expect(() =>
        atomicWriteBundleFiles(
          [
            { name: 'b1', path: f1, content: '{"v":2}\n' },
            { name: 'b2', path: f2, content: '{"v":2}\n' },
          ],
          flakyFs as typeof fs
        )
      ).toThrow(/ENOSPC simulated rename failure/);
      expect(fs.readFileSync(f1, 'utf8')).toBe('{"v":1}\n');
      expect(fs.readFileSync(f2, 'utf8')).toBe('{"v":1}\n');
      expect(fs.readdirSync(tmpRoot).sort()).toEqual(['b1.json', 'b2.json']);
    } finally {
      fs.rmSync(tmpRoot, { recursive: true, force: true });
    }

    // 4. M6: recompileBundleScene retains top-level bundle.tool_manifest & extra_check_points_end_m
    // even when tool_packs[id] carries only tool_xml without nested tool_manifest
    const pcbBundlePath = path.resolve(BUNDLES_DIR, 'template_pcb', 'bundle.json');
    const baseBundle = JSON.parse(fs.readFileSync(pcbBundlePath, 'utf8')) as BundleFile;
    const finrayManifest = JSON.parse(
      fs.readFileSync(path.join(COMPANION_TOOLS_DIR, 'soft_finray_gripper', 'tool.json'), 'utf8')
    );
    const finrayXml = fs.readFileSync(
      path.join(COMPANION_TOOLS_DIR, 'soft_finray_gripper', 'tool.xml'),
      'utf8'
    );
    const topManifestBundle: BundleFile = structuredClone(baseBundle);
    topManifestBundle.tool_id = 'soft_finray_gripper';
    topManifestBundle.tool_manifest = {
      ...finrayManifest,
      armd: {
        ...finrayManifest.armd,
        extra_check_points_end_m: [[0.14, 0.0, 0.03]],
      },
    };
    topManifestBundle.tool_packs = {
      default: { tool_preset: 'default' },
      soft_finray_gripper: {
        tool_xml: finrayXml,
      } as any,
    };
    const worker = new PhysicsEngineWorker();
    await worker.init('./public');
    await worker.loadBundle(topManifestBundle, 42);
    await (worker as any).recompileBundleScene('soft_finray_gripper', topManifestBundle.scene_world_xml, 42);
    const afterRecompileManifest = (worker as any).currentBundle?.tool_manifest;
    expect(afterRecompileManifest?.id).toBe('soft_finray_gripper');
    expect(afterRecompileManifest?.armd?.extra_check_points_end_m).toEqual([[0.14, 0.0, 0.03]]);

    // 5. M1, M2, M3, M5, B1, B2 on ArmdLiveAdapter
    const origFetch = globalThis.fetch;
    const origWs = (globalThis as any).WebSocket;

    const finrayDigest = await computeToolConfigDigest(finrayManifest, 'b601dm', null, { toolXml: finrayXml });
    const coffeeBundle = JSON.parse(
      fs.readFileSync(path.resolve(BUNDLES_DIR, 'template_coffee', 'bundle.json'), 'utf8')
    ) as BundleFile;
    const finrayCoffee: BundleFile = structuredClone(coffeeBundle);
    finrayCoffee.tool_id = 'soft_finray_gripper';
    finrayCoffee.tool_manifest = { ...finrayManifest, config_digest: finrayDigest };
    (finrayCoffee as any).tool_packs = {
      ...(finrayCoffee as any).tool_packs,
      soft_finray_gripper: { config_digest: finrayDigest, tool_manifest: finrayCoffee.tool_manifest, tool_xml: finrayXml },
    };
    const finrayPcb: BundleFile = structuredClone(baseBundle);
    finrayPcb.tool_id = 'soft_finray_gripper';
    finrayPcb.tool_manifest = { ...finrayManifest, config_digest: finrayDigest };
    (finrayPcb as any).tool_packs = {
      ...(finrayPcb as any).tool_packs,
      soft_finray_gripper: { config_digest: finrayDigest, tool_manifest: finrayCoffee.tool_manifest, tool_xml: finrayXml },
    };

    const wsSent: any[] = [];
    const wsInstances: any[] = [];
    let activeBundleRef = finrayCoffee;
    let activateMode: 'ok' | 'neterr' | 'hang_err_json' = 'ok';
    let estopHttpStatus = 200;
    let holdObsForCommand = false;
    const obsWaiters: Array<() => void> = [];
    let partialObsMode = false;

    class MockWsR7 {
      static OPEN = 1;
      readyState = 1;
      onopen: (() => void) | null = null;
      onmessage: ((ev: any) => void) | null = null;
      onclose: (() => void) | null = null;
      onerror: (() => void) | null = null;
      constructor(public url: string) {
        wsInstances.push(this);
        queueMicrotask(() => this.onopen?.());
      }
      send(raw: string) {
        const msg = JSON.parse(raw);
        wsSent.push(msg);
        if (msg.type === 'acquire_lease') {
          queueMicrotask(() => {
            this.onmessage?.({ data: JSON.stringify({ type: 'lease_granted', seq: msg.seq, generation: 9, client_id: msg.client_id }) });
          });
        } else if (msg.type === 'command') {
          queueMicrotask(() => {
            this.onmessage?.({ data: JSON.stringify({ type: 'command_ack', request_id: msg.request_id, ok: true }) });
          });
        }
      }
      close() {
        this.readyState = 3;
      }
    }

    (globalThis as any).WebSocket = MockWsR7;
    globalThis.fetch = (async (input: any, init?: RequestInit) => {
      const urlStr = typeof input === 'string' ? input : input?.url || '';
      if (urlStr.includes('api/v1/safety/describe')) {
        return new Response(JSON.stringify({ device: { follower: 'sim' } }), { status: 200 });
      }
      if (urlStr.includes('api/v1/safety/e_stop')) {
        return new Response(JSON.stringify({ code: estopHttpStatus === 403 ? 'OPERATOR_REQUIRED' : 'OK' }), { status: estopHttpStatus });
      }
      if (urlStr.includes('api/v1/sandbox/activate')) {
        if (activateMode === 'neterr') {
          throw new Error('ECONNRESET lost activate response');
        }
        if (activateMode === 'hang_err_json') {
          return {
            ok: false,
            status: 500,
            statusText: 'Internal Error',
            json: () =>
              new Promise((_res, rej) => {
                init?.signal?.addEventListener(
                  'abort',
                  () => rej(Object.assign(new Error('Aborted'), { name: 'AbortError' })),
                  { once: true }
                );
              }),
          } as unknown as Response;
        }
        return new Response(JSON.stringify({ ok: true }), { status: 200 });
      }
      if (urlStr.includes('api/v1/sandbox/state')) {
        if (partialObsMode) {
          return new Response('', { status: 503 });
        }
        return new Response(
          JSON.stringify({
            mode: 'sim',
            active_scene: activeBundleRef.scene_id,
            active_tool: activeBundleRef.tool_id,
            io: { leaked_a: true },
          }),
          { status: 200 }
        );
      }
      if (urlStr.includes('api/v1/sandbox/bundle')) {
        return new Response(
          JSON.stringify({
            active_scene: activeBundleRef.scene_id,
            active_tool: activeBundleRef.tool_id,
            robot: 'b601dm',
            tool_manifest: activeBundleRef.tool_manifest,
            tool_xml: finrayXml,
          }),
          { status: 200 }
        );
      }
      if (urlStr.includes('api/v1/observation/schema')) {
        return new Response(
          JSON.stringify({
            active_tool: {
              schema_version: 1,
              id: 'soft_finray_gripper',
              is_stock: false,
              kind: 'gripper',
              tcp_offset_m: finrayManifest.tcp_offset,
              config_digest: finrayDigest,
              commissioning_required: false,
            },
          }),
          { status: 200 }
        );
      }
      if (urlStr.includes('api/v1/observation')) {
        if (holdObsForCommand) {
          await new Promise<void>((res) => {
            obsWaiters.push(res);
          });
        }
        return new Response(
          JSON.stringify(
            partialObsMode
              ? { epoch_id: 1, positions: [0.1, 0, 0, 0, 0, 1.5, 0] }
              : {
                  epoch_id: 1,
                  positions: [0, 0, 0, 0, 0, 1.5708, 0],
                  tcp: [0.2, 0.1, 0.3],
                  objects: { cup: [0.2, 0, 0.05] },
                  task: { stage: 'old_a' },
                  io: { leaked_a: true },
                }
          ),
          { status: 200 }
        );
      }
      return new Response(JSON.stringify({ ok: true }), { status: 200 });
    }) as any;

    try {
      const adapter = new ArmdLiveAdapter();
      await adapter.init('http://127.0.0.1:8765');
      await adapter.loadBundle(finrayCoffee, 42);

      // M5: Populate latestSnapshot under bundle A, switch to bundle B, receive partial WS + HTTP obs -> ZERO old A fields leak
      await adapter.getSnapshot();
      wsInstances[0].onmessage({
        data: JSON.stringify({
          positions: [0, 0, 0, 0, 0, 1.57, 0],
          objects: { cup: [0.2, 0, 0.05] },
          task: { stage: 'old_a' },
          io: { leaked_a: true },
        }),
      });
      expect((adapter as any).latestSnapshot?.io?.leaked_a).toBe(true);
      await adapter.loadBundle(finrayPcb, 42, { skipRemoteActivate: true });
      partialObsMode = true;
      wsInstances[0].onmessage({ data: JSON.stringify({ positions: [0.1, 0, 0, 0, 0, 1.5, 0] }) });
      expect((adapter as any).latestSnapshot?.io).toEqual({});
      expect((adapter as any).latestSnapshot?.objects).toEqual({});
      expect((adapter as any).latestSnapshot?.task).toBeNull();
      const snapB = await adapter.getSnapshot();
      expect(snapB?.io).toEqual({});
      expect(snapB?.objects).toEqual({});
      expect(snapB?.task).toBeNull();
      partialObsMode = false;
      activeBundleRef = finrayCoffee;
      await adapter.loadBundle(finrayCoffee, 42);

      // M1: 2 late lease_granted frames trigger 2 compensating release_leases; after acquiring lease 9,
      // 2 bare lease_released ACKs + 1 spurious bare lease_released leave lease 9 & heartbeat intact!
      wsInstances[0].onmessage({ data: JSON.stringify({ type: 'lease_granted', seq: 9991, generation: 2 }) });
      wsInstances[0].onmessage({ data: JSON.stringify({ type: 'lease_granted', seq: 9992, generation: 3 }) });
      await adapter.acquireLease(false);
      expect(adapter.getGeneration()).toBe(9);
      wsInstances[0].onmessage({ data: JSON.stringify({ type: 'lease_released' }) });
      wsInstances[0].onmessage({ data: JSON.stringify({ type: 'lease_released' }) });
      wsInstances[0].onmessage({ data: JSON.stringify({ type: 'lease_released' }) });
      expect(adapter.getGeneration()).toBe(9);
      expect((adapter as any).heartbeatTimer).not.toBeNull();
      await adapter.releaseLease();
      wsInstances[0].onmessage({ data: JSON.stringify({ type: 'lease_released' }) });
      expect(adapter.getGeneration()).toBe(0);
      expect((adapter as any).heartbeatTimer).toBeNull();

      // M2 + M3: Network error during activate sets remoteBundleNeedsSync=true & clears confirmedSimIdentity while keeping P0-T0.4 confirmedBundle;
      // and activeActivateAbortCtl is cleaned up even if !res.ok json() body read aborts
      await adapter.runSandboxBlocksLive(
        [{ id: 'm0', kind: 'move_pose', pose: 'scan' }],
        { programId: 'template_coffee', toolId: 'soft_finray_gripper', speedScale: 0.3, keepoutActive: false }
      );
      expect((adapter as any).confirmedSimIdentity).not.toBeNull();
      activateMode = 'neterr';
      await expect(adapter.loadBundle(finrayPcb, 42)).rejects.toThrow(/ECONNRESET/);
      expect(adapter.getConfirmedBundle()?.scene_id).toBe(coffeeBundle.scene_id);
      expect((adapter as any).confirmedSimIdentity).toBeNull();
      expect((adapter as any).remoteBundleNeedsSync).toBe(true);
      activateMode = 'hang_err_json';
      const hungJsonP = adapter.loadBundle(finrayPcb, 42);
      await new Promise((r) => setTimeout(r, 15));
      (adapter as any).activeActivateAbortCtl?.abort();
      await expect(hungJsonP).rejects.toMatchObject({ code: 'CONNECTION' });
      expect((adapter as any).activeActivateAbortCtl).toBeNull();
      activateMode = 'ok';
      await adapter.loadBundle(finrayCoffee, 42);

      // B1: Failing run A entering catch cleanup does NOT send /api/v1/motion/stop if run B already owns activeRunOwnerId
      await adapter.setConfig({
        programId: 'template_coffee',
        toolId: 'soft_finray_gripper',
        speedScale: 0.3,
        keepoutActive: false,
      });
      await adapter.stop(adapter.getEndpointGeneration(), 999999);
      let holdHomeRejectA = true;
      let rejectHomeA: (() => void) | null = null;
      const wsOrigSend = MockWsR7.prototype.send;
      MockWsR7.prototype.send = function (raw: string) {
        const m = JSON.parse(raw);
        if (m.type === 'command' && m.path === '/api/v1/motion/home' && holdHomeRejectA) {
          wsSent.push(m);
          holdHomeRejectA = false;
          rejectHomeA = () => {
            this.onmessage?.({
              data: JSON.stringify({
                type: 'command_reject',
                request_id: m.request_id,
                ok: false,
                code: 'ACTION_FAILED',
                message: 'Home failed',
              }),
            });
          };
          return;
        }
        return wsOrigSend.call(this, raw);
      };
      try {
        const runAFailP = adapter.runCycle();
        await new Promise((r) => setTimeout(r, 15));
        const runBActiveP = adapter.runSandboxBlocksLive(
          [{ id: 'b_takeover', kind: 'move_pose', pose: 'scan' }],
          { programId: 'template_coffee', toolId: 'soft_finray_gripper', speedScale: 0.3, keepoutActive: false }
        );
        await new Promise((r) => setTimeout(r, 15));
        const wsBeforeAReject = wsSent.length;
        rejectHomeA?.();
        const runAFailRes = await runAFailP;
        const runBRes = await runBActiveP;
        expect(runAFailRes.success).toBe(false);
        expect(runBRes.success).toBe(true);
        const sentByAFail = wsSent.slice(wsBeforeAReject);
        expect(sentByAFail.filter((m) => m.path === '/api/v1/motion/stop')).toHaveLength(0);
      } finally {
        MockWsR7.prototype.send = wsOrigSend;
      }

      // B2: emergencyStop() (even when HTTP safety/e_stop returns 403 OPERATOR_REQUIRED) invalidates in-flight moveToPose & runSandboxBlocksLive
      // so neither emits /api/v1/torque or /api/v1/action/move_to_pose
      (adapter as any).epochSeen = false;
      holdObsForCommand = true;
      estopHttpStatus = 403;
      const wsBeforeB2 = wsSent.length;
      const movePreviewP = adapter.moveToPose('scan', 0.25, {
        expectedToolId: 'soft_finray_gripper',
        expectedToolManifest: finrayCoffee.tool_manifest,
        expectedToolXml: finrayXml,
        robotId: 'b601dm',
      });
      const firstCycleP = adapter.runSandboxBlocksLive(
        [{ id: 's1', kind: 'move_pose', pose: 'scan' }],
        { programId: 'template_coffee', toolId: 'soft_finray_gripper', speedScale: 0.3, keepoutActive: false }
      );
      await new Promise((r) => setTimeout(r, 15));
      await expect(adapter.emergencyStop()).rejects.toMatchObject({ code: 'OPERATOR_REQUIRED' });
      holdObsForCommand = false;
      obsWaiters.splice(0).forEach((fn) => fn());
      await expect(movePreviewP).rejects.toMatchObject({ code: 'PLAN_STALE' });
      const firstCycleRes = await firstCycleP;
      expect(firstCycleRes.success).toBe(false);
      expect(firstCycleRes.code).toBe('PLAN_STALE');
      const sentAfterEstop = wsSent.slice(wsBeforeB2);
      expect(sentAfterEstop.filter((m) => m.path === '/api/v1/torque' || m.path === '/api/v1/action/move_to_pose')).toHaveLength(0);

      estopHttpStatus = 200;
      await adapter.destroy();
    } finally {
      globalThis.fetch = origFetch;
      (globalThis as any).WebSocket = origWs;
    }
  }, 20000);

  it('R8: closes M1..M7 and m1..m3 concurrency, lease-fencing, and atomic rollback regressions', async () => {
    // 1. m1: toolDigest rejects explicit id: null (only omitted id === undefined defaults to 'default')
    expect(() =>
      canonicalToolConfigPayload({ id: null as any, kind: 'gripper' }, 'b601dm')
    ).toThrow(/id must be/i);
    expect(() =>
      computeToolConfigDigestSync({ id: null as any, kind: 'gripper' }, 'b601dm')
    ).toThrow(/id must be/i);
    expect(canonicalToolConfigPayload({ kind: 'gripper' }, 'b601dm').tool_id).toBe('default');

    // 2. m2 & m3: atomicWriteBundleFiles cleans partial .tmp on write failure AND surfaces backup-restore errors
    const tmpM2 = fs.mkdtempSync(path.join(os.tmpdir(), 'rebot-r8-m2-'));
    try {
      const f1 = path.join(tmpM2, 'b1.json');
      const f2 = path.join(tmpM2, 'b2.json');
      fs.writeFileSync(f1, '{"v":1}\n');
      fs.writeFileSync(f2, '{"v":1}\n');

      // m2: writeFileSync writes partial .tmp then throws ENOSPC -> .tmp MUST still be unlinked
      const partialWriteFs = {
        ...fs,
        writeFileSync(p: fs.PathOrFileDescriptor, data: string | NodeJS.ArrayBufferView) {
          fs.writeFileSync(p, 'partial');
          if (String(p).includes('b2.json.tmp-')) {
            throw new Error('ENOSPC mid-write');
          }
          fs.writeFileSync(p, data);
        },
      };
      expect(() =>
        atomicWriteBundleFiles(
          [
            { name: 'b1', path: f1, content: '{"v":2}\n' },
            { name: 'b2', path: f2, content: '{"v":2}\n' },
          ],
          partialWriteFs as typeof fs
        )
      ).toThrow(/ENOSPC mid-write/);
      expect(fs.readdirSync(tmpM2).sort()).toEqual(['b1.json', 'b2.json']);

      // m3: rollback restore failure is surfaced with target and backup paths (not silently swallowed)
      const failRestoreFs = {
        ...fs,
        renameSync(src: fs.PathLike, dst: fs.PathLike) {
          if (String(dst) === f2 && !String(src).includes('.bak-')) {
            throw new Error('EXDEV rename b2 failed');
          }
          if (String(dst) === f1 && String(src).includes('.bak-')) {
            throw new Error('EIO restore b1 failed');
          }
          return fs.renameSync(src, dst);
        },
      };
      expect(() =>
        atomicWriteBundleFiles(
          [
            { name: 'b1', path: f1, content: '{"v":2}\n' },
            { name: 'b2', path: f2, content: '{"v":2}\n' },
          ],
          failRestoreFs as typeof fs
        )
      ).toThrow(/rollback errors:.*b1\.json.*b1\.json\.bak-/);
    } finally {
      fs.rmSync(tmpM2, { recursive: true, force: true });
    }

    // 3. M1, M2, M4, M5, M6, M7 on ArmdLiveAdapter
    const origFetch = globalThis.fetch;
    const origWs = (globalThis as any).WebSocket;
    const finrayManifest = JSON.parse(
      fs.readFileSync(path.join(COMPANION_TOOLS_DIR, 'soft_finray_gripper', 'tool.json'), 'utf8')
    );
    const finrayXml = fs.readFileSync(
      path.join(COMPANION_TOOLS_DIR, 'soft_finray_gripper', 'tool.xml'),
      'utf8'
    );
    const finrayDigest = await computeToolConfigDigest(finrayManifest, 'b601dm', null, { toolXml: finrayXml });
    const coffeeBundle = JSON.parse(
      fs.readFileSync(path.resolve(BUNDLES_DIR, 'template_coffee', 'bundle.json'), 'utf8')
    ) as BundleFile;
    const pcbBundle = JSON.parse(
      fs.readFileSync(path.resolve(BUNDLES_DIR, 'template_pcb', 'bundle.json'), 'utf8')
    ) as BundleFile;
    const finrayCoffee: BundleFile = structuredClone(coffeeBundle);
    finrayCoffee.tool_id = 'soft_finray_gripper';
    finrayCoffee.tool_manifest = { ...finrayManifest, config_digest: finrayDigest };
    (finrayCoffee as any).tool_packs = {
      ...(finrayCoffee as any).tool_packs,
      soft_finray_gripper: { config_digest: finrayDigest, tool_manifest: finrayCoffee.tool_manifest, tool_xml: finrayXml },
    };
    const finrayPcb: BundleFile = structuredClone(pcbBundle);
    finrayPcb.tool_id = 'soft_finray_gripper';
    finrayPcb.tool_manifest = { ...finrayManifest, config_digest: finrayDigest };
    (finrayPcb as any).tool_packs = {
      ...(finrayPcb as any).tool_packs,
      soft_finray_gripper: { config_digest: finrayDigest, tool_manifest: finrayCoffee.tool_manifest, tool_xml: finrayXml },
    };

    const wsSent: any[] = [];
    const wsInstances: any[] = [];
    let nextGrantGen = 15;
    let activateHttpMode: 'ok' | 'hold' | '504' = 'ok';
    let releaseHoldActivate: (() => void) | null = null;
    let holdObs = false;
    let releaseObs: (() => void) | null = null;
    let estopStatus = 200;
    let holdEstopJson = false;
    let releaseEstopJson: (() => void) | null = null;
    let obsOmitIoAndFailState = false;

    class MockWsR8 {
      static OPEN = 1;
      readyState = 1;
      onopen: (() => void) | null = null;
      onmessage: ((ev: any) => void) | null = null;
      onclose: (() => void) | null = null;
      onerror: (() => void) | null = null;
      constructor(public url: string) {
        wsInstances.push(this);
        queueMicrotask(() => this.onopen?.());
      }
      send(raw: string) {
        const msg = JSON.parse(raw);
        wsSent.push(msg);
        if (msg.type === 'acquire_lease') {
          const g = ++nextGrantGen;
          queueMicrotask(() => {
            this.onmessage?.({ data: JSON.stringify({ type: 'lease_granted', seq: msg.seq, generation: g, client_id: msg.client_id }) });
          });
        } else if (msg.type === 'command') {
          queueMicrotask(() => {
            this.onmessage?.({ data: JSON.stringify({ type: 'command_ack', request_id: msg.request_id, ok: true }) });
          });
        }
      }
      close() {
        this.readyState = 3;
      }
    }

    (globalThis as any).WebSocket = MockWsR8;
    globalThis.fetch = (async (input: any) => {
      const urlStr = typeof input === 'string' ? input : input?.url || '';
      if (urlStr.includes('api/v1/safety/describe')) {
        return new Response(JSON.stringify({ device: { follower: 'sim' } }), { status: 200 });
      }
      if (urlStr.includes('api/v1/safety/e_stop')) {
        if (holdEstopJson) {
          return {
            ok: false,
            status: estopStatus,
            statusText: 'Forbidden',
            json: async () => {
              await new Promise<void>((res) => {
                releaseEstopJson = res;
              });
              return { code: 'OPERATOR_REQUIRED', error: 'Operator PIN required' };
            },
          } as unknown as Response;
        }
        return new Response(JSON.stringify({ code: estopStatus === 403 ? 'OPERATOR_REQUIRED' : 'OK' }), { status: estopStatus });
      }
      if (urlStr.includes('api/v1/sandbox/activate')) {
        if (activateHttpMode === 'hold') {
          await new Promise<void>((res) => {
            releaseHoldActivate = res;
          });
          return new Response(JSON.stringify({ ok: true }), { status: 200 });
        }
        if (activateHttpMode === '504') {
          return new Response(JSON.stringify({ error: 'Gateway Timeout' }), { status: 504 });
        }
        return new Response(JSON.stringify({ ok: true }), { status: 200 });
      }
      if (urlStr.includes('api/v1/sandbox/state')) {
        if (obsOmitIoAndFailState) {
          return new Response('', { status: 503 });
        }
        return new Response(
          JSON.stringify({ mode: 'sim', active_scene: finrayCoffee.scene_id, active_tool: finrayCoffee.tool_id }),
          { status: 200 }
        );
      }
      if (urlStr.includes('api/v1/sandbox/bundle')) {
        return new Response(
          JSON.stringify({
            active_scene: finrayCoffee.scene_id,
            active_tool: finrayCoffee.tool_id,
            robot: 'b601dm',
            tool_manifest: finrayCoffee.tool_manifest,
            tool_xml: finrayXml,
          }),
          { status: 200 }
        );
      }
      if (urlStr.includes('api/v1/observation/schema')) {
        return new Response(
          JSON.stringify({
            active_tool: {
              schema_version: 1,
              id: 'soft_finray_gripper',
              is_stock: false,
              kind: 'gripper',
              tcp_offset_m: finrayManifest.tcp_offset,
              config_digest: finrayDigest,
              commissioning_required: false,
            },
          }),
          { status: 200 }
        );
      }
      if (urlStr.includes('api/v1/observation')) {
        if (holdObs) {
          await new Promise<void>((res) => {
            releaseObs = res;
          });
        }
        return new Response(
          JSON.stringify(
            obsOmitIoAndFailState
              ? { epoch_id: 1, positions: [0.2, 0, 0, 0, 0, 1.5, 0] }
              : { epoch_id: 1, positions: [0, 0, 0, 0, 0, 1.57, 0], io: { fixtureA: true } }
          ),
          { status: 200 }
        );
      }
      return new Response(JSON.stringify({ ok: true }), { status: 200 });
    }) as any;

    try {
      const adapter = new ArmdLiveAdapter();
      await adapter.init('http://127.0.0.1:8765');
      await adapter.loadBundle(finrayCoffee, 42);

      // M4: Delayed normal releaseLease ACK (seq only, no generation) for gen 16 MUST NOT clear new gen 17 or heartbeat
      await adapter.acquireLease(false);
      expect(adapter.getGeneration()).toBe(16);
      const sentBeforeRel = wsSent.length;
      await adapter.releaseLease();
      const normalRelMsg = wsSent.slice(sentBeforeRel).find((m) => m.type === 'release_lease' && m.generation === 16);
      expect(normalRelMsg?.seq).toBeTypeOf('number');
      await adapter.acquireLease(false);
      expect(adapter.getGeneration()).toBe(17);
      wsInstances[0].onmessage({ data: JSON.stringify({ type: 'lease_released', seq: normalRelMsg.seq }) });
      expect(adapter.getGeneration()).toBe(17);
      expect((adapter as any).heartbeatTimer).not.toBeNull();
      await adapter.releaseLease();

      // M1 + M2: emergencyStop() stops heartbeat & emits release_lease(18) immediately even when BOTH
      // /observation AND 403 e_stop res.json() are simultaneously stalled;
      // and if new lease 19 is acquired before delayed /observation returns, estopOwnerId aborts delayed /motion/stop!
      await adapter.acquireLease(false);
      expect(adapter.getGeneration()).toBe(18);
      (adapter as any).epochSeen = false;
      holdObs = true;
      estopStatus = 403;
      holdEstopJson = true;
      const wsBeforeEstop = wsSent.length;
      const estopStalledP = adapter.emergencyStop();
      await Promise.resolve();
      expect((adapter as any).heartbeatTimer).toBeNull();
      expect(adapter.getGeneration()).toBe(0);
      expect(
        wsSent.slice(wsBeforeEstop).filter((m) => m.type === 'release_lease' && m.generation === 18)
      ).toHaveLength(1);

      // Now let stalled 403 res.json() finish -> rejects OPERATOR_REQUIRED without double-sending release_lease(18)
      holdEstopJson = false;
      releaseEstopJson?.();
      await expect(estopStalledP).rejects.toMatchObject({ code: 'OPERATOR_REQUIRED' });
      expect(
        wsSent.slice(wsBeforeEstop).filter((m) => m.type === 'release_lease' && m.generation === 18)
      ).toHaveLength(1);

      // Acquire lease 19 (newer run) BEFORE delayed /observation resolves for E-stop's best-effort stop()
      await adapter.acquireLease(false);
      expect(adapter.getGeneration()).toBe(19);
      const wsBeforeObsRelease = wsSent.length;
      holdObs = false;
      releaseObs?.();
      await new Promise((r) => setTimeout(r, 15));
      expect(wsSent.slice(wsBeforeObsRelease).filter((m) => m.path === '/api/v1/motion/stop')).toHaveLength(0);
      estopStatus = 200;
      await adapter.releaseLease();

      // M6: In-flight remote sandbox/activate causes runLiveExecutionPreflight to fail immediately with PLAN_STALE
      await adapter.loadBundle(finrayCoffee, 42);
      activateHttpMode = 'hold';
      const inFlightActivateP = adapter.loadBundle(finrayPcb, 42);
      await new Promise((r) => setTimeout(r, 10));
      const blockedDuringActivate = await adapter.runSandboxBlocksLive(
        [{ id: 'm6', kind: 'move_pose', pose: 'scan' }],
        { programId: 'template_coffee', toolId: 'soft_finray_gripper', speedScale: 0.3, keepoutActive: false }
      );
      expect(blockedDuringActivate.success).toBe(false);
      expect(blockedDuringActivate.code).toBe('PLAN_STALE');
      releaseHoldActivate?.();
      await inFlightActivateP;
      activateHttpMode = 'ok';
      await adapter.loadBundle(finrayCoffee, 42);

      // M5 + M6: HTTP 504 on sandbox/activate triggers uncertain invalidation (remoteBundleNeedsSync=true, confirmedSimIdentity=null, bundleGeneration++)
      const bGenBefore504 = (adapter as any).bundleGeneration;
      await adapter.runSandboxBlocksLive(
        [{ id: 'm5_pre', kind: 'move_pose', pose: 'scan' }],
        { programId: 'template_coffee', toolId: 'soft_finray_gripper', speedScale: 0.3, keepoutActive: false }
      );
      expect((adapter as any).confirmedSimIdentity).not.toBeNull();
      activateHttpMode = '504';
      await expect(adapter.loadBundle(finrayPcb, 42)).rejects.toThrow(/504/);
      expect((adapter as any).remoteBundleNeedsSync).toBe(true);
      expect((adapter as any).confirmedSimIdentity).toBeNull();
      expect((adapter as any).bundleGeneration).toBeGreaterThan(bGenBefore504 + 1);
      expect(adapter.getConfirmedBundle()?.scene_id).toBe(coffeeBundle.scene_id);
      activateHttpMode = 'ok';

      // M7: skipRemoteActivate=true keeps latestSnapshotBundleGen = -1 on WS observation frames so stale stream io.fixtureA cannot bleed into B
      await adapter.loadBundle(finrayPcb, 42, { skipRemoteActivate: true });
      obsOmitIoAndFailState = true;
      wsInstances[0].onmessage({
        data: JSON.stringify({ positions: [0, 0, 0, 0, 0, 1.57, 0], io: { fixtureA: true } }),
      });
      expect((adapter as any).latestSnapshotBundleGen).toBe(-1);
      const snapB = await adapter.getSnapshot();
      expect(snapB?.io).toEqual({});
      obsOmitIoAndFailState = false;

      await adapter.destroy();
    } finally {
      globalThis.fetch = origFetch;
      (globalThis as any).WebSocket = origWs;
    }
  }, 20000);
});
