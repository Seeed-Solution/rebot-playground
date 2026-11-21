import { describe, expect, it } from 'vitest';
import { execFileSync } from 'node:child_process';
import fs from 'node:fs';
import path from 'node:path';
import { ArmdLiveAdapter } from '../src/adapters/ArmdLiveAdapter.ts';
import type {
  ArmdDetectionResult,
  ArmdProbeResult,
  BundleFile,
  CustomSandboxAssetV1,
  JobRunConfig,
  RealArmRequirements,
  SandboxBlock,
} from '../src/adapters/types.ts';
import { SANDBOX_TEMPLATES, getLevel, getTemplate } from '../src/engine/levels.ts';
import {
  MAX_KEEPOUT_BOXES,
  SAMPLE_WORKSHOP_ASSET_JSON,
  armdSceneManifestToCustomAsset,
  buildCliDeployCommands,
  computeEffectiveKeepoutBoxes,
  deriveRealArmRequirements,
  evaluatePreflightChecks,
  fetchAndConvertArmdSceneAsset,
  inferRequiredHardwareIo,
  normalizeArmdHttpUrl,
  validateCustomSandboxAsset,
} from '../src/engine/realArmDeploy.ts';
import { validateSandboxPatch } from '../src/engine/sandboxSpec.ts';
import {
  buildDeployProfileJson,
  buildPython38MainPy,
  buildReadmeDeployMd,
  generateSandboxPythonScript,
} from '../src/exporter/zipExporter.ts';
import {
  openCustomAssetImportModal,
  openRealArmWizardModal,
} from '../src/ui/RealArmWizardModal.ts';
import { buildSandboxSceneBar, partitionCustomScenes } from '../src/ui/SandboxSceneBar.ts';
import { buildSandboxWorkbench } from '../src/ui/SandboxWorkbench.ts';
import {
  ACTUAL_TRAIL_MIN_STEP_M,
  shouldAppendActualTrailPoint,
  shouldShowGhostTrajectory,
} from '../src/ui/Viewport3D.ts';

interface TestDomNode {
  tagName: string;
  attrs: Record<string, string>;
  children: Array<TestDomNode | string>;
  parentElement: TestDomNode | null;
  style: Record<string, string>;
  disabled: boolean;
  hidden: boolean;
  checked: boolean;
  value: string;
  open: boolean;
  id: string;
  offsetParent: Record<string, never> | null;
  isConnected: boolean;
  listeners: Map<string, Array<(ev: unknown) => void>>;
  classList: {
    add: (...cls: string[]) => void;
    remove: (...cls: string[]) => void;
    toggle: (cls: string, force?: boolean) => boolean;
    contains: (cls: string) => boolean;
  };
  setAttribute: (k: string, v: string) => void;
  getAttribute: (k: string) => string | null;
  hasAttribute: (k: string) => boolean;
  append: (...nodes: Array<TestDomNode | string>) => void;
  appendChild: (node: TestDomNode) => TestDomNode;
  replaceChildren: (...nodes: Array<TestDomNode | string>) => void;
  remove: () => void;
  contains: (target: unknown) => boolean;
  focus: () => void;
  select: () => void;
  addEventListener: (type: string, fn: (ev: unknown) => void) => void;
  dispatchEvent: (ev: { type: string; target?: TestDomNode; bubbles?: boolean }) => boolean;
  click: () => void;
  querySelector: (selector: string) => TestDomNode | null;
  querySelectorAll: (selector: string) => TestDomNode[];
  textContent: string;
}

function walkNodes(root: TestDomNode): TestDomNode[] {
  const out: TestDomNode[] = [root];
  for (const c of root.children) {
    if (typeof c !== 'string') out.push(...walkNodes(c));
  }
  return out;
}

async function withTestDom<T>(
  fn: (env: { body: TestDomNode; docListeners: Map<string, Array<(ev: unknown) => void>> }) => Promise<T> | T
): Promise<T> {
  const hadDoc = 'document' in globalThis;
  const hadWin = 'window' in globalThis;
  const origDoc = (globalThis as any).document;
  const origWin = (globalThis as any).window;

  let activeEl: TestDomNode | null = null;
  const docListeners = new Map<string, Array<(ev: unknown) => void>>();
  const bodyRef: { current: TestDomNode | null } = { current: null };

  const makeNode = (tag: string): TestDomNode => {
    const classes = new Set<string>();
    const attrs: Record<string, string> = {};
    const children: Array<TestDomNode | string> = [];
    const listeners = new Map<string, Array<(ev: unknown) => void>>();
    const syncClass = () => {
      if (classes.size > 0) attrs.class = Array.from(classes).join(' ');
      else delete attrs.class;
    };
    const node: TestDomNode = {
      tagName: tag.toUpperCase(),
      attrs,
      children,
      parentElement: null,
      style: {},
      disabled: false,
      hidden: false,
      checked: false,
      value: '',
      open: false,
      id: '',
      offsetParent: {},
      get isConnected() {
        if (!bodyRef.current) return false;
        return walkNodes(bodyRef.current).includes(node);
      },
      listeners,
      classList: {
        add(...cls: string[]) {
          for (const c of cls) if (c) classes.add(c);
          syncClass();
        },
        remove(...cls: string[]) {
          for (const c of cls) classes.delete(c);
          syncClass();
        },
        toggle(cls: string, force?: boolean) {
          const next = force !== undefined ? force : !classes.has(cls);
          if (next) classes.add(cls);
          else classes.delete(cls);
          syncClass();
          return next;
        },
        contains(cls: string) {
          return classes.has(cls);
        },
      },
      setAttribute(k: string, v: string) {
        const str = String(v);
        attrs[k] = str;
        if (k === 'id') node.id = str;
        if (k === 'class') {
          classes.clear();
          for (const c of str.split(/\s+/)) if (c) classes.add(c);
        } else if (k === 'value') {
          node.value = str;
        }
      },
      getAttribute(k: string) {
        return Object.prototype.hasOwnProperty.call(attrs, k) ? attrs[k] : null;
      },
      hasAttribute(k: string) {
        return Object.prototype.hasOwnProperty.call(attrs, k);
      },
      append(...items: Array<TestDomNode | string>) {
        for (const item of items) {
          if (typeof item !== 'string') item.parentElement = node;
          children.push(item);
        }
      },
      appendChild(child: TestDomNode) {
        node.append(child);
        return child;
      },
      replaceChildren(...items: Array<TestDomNode | string>) {
        for (const c of children) if (typeof c !== 'string') c.parentElement = null;
        children.length = 0;
        node.append(...items);
      },
      remove() {
        if (node.parentElement) {
          const idx = node.parentElement.children.indexOf(node);
          if (idx >= 0) node.parentElement.children.splice(idx, 1);
          node.parentElement = null;
        }
      },
      contains(target: unknown) {
        if (!target || typeof target === 'string') return false;
        return walkNodes(node).includes(target as TestDomNode);
      },
      focus() {
        activeEl = node;
      },
      select() {},
      addEventListener(type: string, cb: (ev: unknown) => void) {
        const list = listeners.get(type) ?? [];
        list.push(cb);
        listeners.set(type, list);
      },
      dispatchEvent(ev: { type: string; target?: TestDomNode; bubbles?: boolean }) {
        const evObj = {
          target: node,
          stopPropagation: () => {},
          preventDefault: () => {},
          ...ev,
        };
        for (const cb of listeners.get(ev.type) ?? []) cb(evObj);
        return true;
      },
      click() {
        node.dispatchEvent({ type: 'click', bubbles: true });
      },
      querySelectorAll(selector: string) {
        const parts = selector.split(',').map((p) => p.trim()).filter(Boolean);
        return walkNodes(node)
          .filter((n) => n !== node)
          .filter((n) =>
            parts.some((p) => {
              const attrMatch = p.match(/^\[([a-zA-Z0-9_-]+)="([^"]+)"\]$/);
              if (attrMatch) return n.getAttribute(attrMatch[1]) === attrMatch[2];
              if (p.startsWith('.')) return n.classList.contains(p.slice(1));
              if (['button', 'input', 'select', 'textarea'].includes(p)) {
                return n.tagName === p.toUpperCase();
              }
              return false;
            })
          );
      },
      querySelector(selector: string) {
        return node.querySelectorAll(selector)[0] ?? null;
      },
      get textContent() {
        return children.map((c) => (typeof c === 'string' ? c : c.textContent)).join('');
      },
      set textContent(v: string) {
        children.length = 0;
        if (v !== undefined && v !== null && v !== '') children.push(String(v));
      },
    };
    return node;
  };

  const body = makeNode('body');
  bodyRef.current = body;

  (globalThis as any).document = {
    documentElement: { lang: 'en' },
    body,
    get activeElement() {
      return activeEl;
    },
    createElement: makeNode,
    createElementNS: (_ns: string, tag: string) => makeNode(tag),
    querySelector: (s: string) => body.querySelector(s),
    querySelectorAll: (s: string) => body.querySelectorAll(s),
    addEventListener: (type: string, cb: (ev: unknown) => void) => {
      const list = docListeners.get(type) ?? [];
      list.push(cb);
      docListeners.set(type, list);
    },
    removeEventListener: (type: string, cb: (ev: unknown) => void) => {
      const list = docListeners.get(type);
      if (!list) return;
      const idx = list.indexOf(cb);
      if (idx >= 0) list.splice(idx, 1);
    },
  };
  (globalThis as any).window = {
    setTimeout: globalThis.setTimeout.bind(globalThis),
    clearTimeout: globalThis.clearTimeout.bind(globalThis),
  };

  try {
    return await fn({ body, docListeners });
  } finally {
    if (hadDoc) (globalThis as any).document = origDoc;
    else delete (globalThis as any).document;
    if (hadWin) (globalThis as any).window = origWin;
    else delete (globalThis as any).window;
  }
}

describe('Custom Sandbox Asset Validation & Boundary Foolproofing', () => {
  it('validates rebot-sandbox-asset/v1 and normalizes scene.json payloads without mutating inputs', () => {
    const sample = JSON.parse(SAMPLE_WORKSHOP_ASSET_JSON);
    const frozenSample = Object.freeze({ ...sample });
    const res1 = validateCustomSandboxAsset(frozenSample);
    expect(res1.ok).toBe(true);
    if (res1.ok) {
      expect(res1.asset.id).toBe('workshop_cup_sorter');
      expect(res1.asset.targetLabel).toBe('cup');
      expect(res1.asset.blocks).toHaveLength(4);
      // Mutating returned asset must not affect sample
      res1.asset.keepoutBoxes![0].min[0] = 0.5;
      expect(sample.keepoutBoxes[0].min[0]).toBe(0.19);
    }

    // scene.json-shaped payload
    const sceneLike = {
      id: 'custom_bottle_cell',
      name: 'Bottle Sorting Station',
      robot: 'so-arm101',
      default_tool: 'default',
      target_label: 'bottle',
      table_z_m: 0.01,
      keepout_boxes: [{ name: 'guard_wall', min_m: [0.18, -0.02, 0.0], max_m: [0.25, 0.02, 0.06] }],
    };
    const res2 = validateCustomSandboxAsset(sceneLike);
    expect(res2.ok).toBe(true);
    if (res2.ok) {
      expect(res2.asset.baseTemplateId).toBe('template_so101_pick');
      expect(res2.asset.toolId).toBe('default');
      expect(res2.asset.targetLabel).toBe('bottle');
      expect(res2.asset.keepoutBoxes?.[0].min).toEqual([0.18, -0.02, 0.0]);
    }
  });

  it('rejects unsafe IDs, labels, out-of-range tableZ, and keepout boxes invading robot base cylinder', () => {
    const base = JSON.parse(SAMPLE_WORKSHOP_ASSET_JSON);

    expect(validateCustomSandboxAsset({ ...base, id: 'bad id!' }).ok).toBe(false);
    expect(validateCustomSandboxAsset({ ...base, targetLabel: 'cup";rm' }).ok).toBe(false);
    expect(validateCustomSandboxAsset({ ...base, tableZ: 0.5 }).ok).toBe(false);
    expect(validateCustomSandboxAsset({ ...base, objectSizeMm: [5, 20, 20] }).ok).toBe(false);

    // Inverted keepout bounds
    expect(
      validateCustomSandboxAsset({
        ...base,
        keepoutBoxes: [{ name: 'inv', min: [0.3, 0.0, 0.0], max: [0.2, 0.1, 0.1] }],
      }).ok
    ).toBe(false);

    // Keepout invading robot base cylinder r < 0.09m at z < 0.20m
    const baseHit = validateCustomSandboxAsset({
      ...base,
      keepoutBoxes: [{ name: 'bad_base', min: [-0.05, -0.05, 0.0], max: [0.05, 0.05, 0.1] }],
    });
    expect(baseHit.ok).toBe(false);
    if (!baseHit.ok) expect(baseHit.error).toContain('base safety cylinder');

    // Unknown block key rejected via validateSandboxPatch
    expect(
      validateCustomSandboxAsset({
        ...base,
        blocks: [{ id: 'd1', kind: 'detect', vision: 'yolo', evil: true }],
      }).ok
    ).toBe(false);

    // Patch validator accepts safe targetLabel and rejects unsafe targetLabel
    expect(
      validateSandboxPatch(
        { blocks: [{ id: 'd1', kind: 'detect', vision: 'yolo', targetLabel: 'coffee cup' }] },
        'template_coffee'
      ).ok
    ).toBe(true);
    expect(
      validateSandboxPatch(
        { blocks: [{ id: 'd1', kind: 'detect', vision: 'yolo', targetLabel: 'cup\nimport os' }] },
        'template_coffee'
      ).ok
    ).toBe(false);
  });
});

describe('Real-Arm Requirements & Preflight Foolproofing Engine', () => {
  const baseCfg: JobRunConfig = {
    programId: 'template_coffee',
    toolId: 'default',
    speedScale: 0.8,
    linearSpeedMps: 0.12,
    keepoutActive: true,
    collisionGuard: true,
    policyEnabled: false,
    robot: 'b601dm',
  };

  it('derives hardware-ready requirements, poses, and clamped speeds across workflows', () => {
    const visionBlocks: SandboxBlock[] = [
      { id: 'b1', kind: 'detect', vision: 'yolo', targetLabel: 'bottle' },
      { id: 'b2', kind: 'pick' },
      { id: 'b3', kind: 'via', clearance: 'high', viaZ: 0.11 },
      { id: 'b4', kind: 'place', target: 'primary' },
      { id: 'b5', kind: 'place', target: 'ng_bin' },
    ];
    const req = deriveRealArmRequirements({
      templateId: 'template_coffee',
      config: baseCfg,
      blocks: visionBlocks,
      baseKeepoutBoxes: [{ name: 'divider', min: [0.2, -0.05, 0], max: [0.3, 0.05, 0.05] }],
    });

    expect(req.hardwareReady).toBe(true);
    expect(req.usesVision).toBe(true);
    expect(req.targetLabel).toBe('bottle');
    expect(req.requiredHardwareIo).toEqual([]);
    expect(req.requiredPoses.map((p) => p.name)).toEqual(['scan', 'primary', 'bin_ng']);
    expect(req.requiredCapabilities).toEqual(['poses', 'place', 'grasp', 'keepout']);
    expect(req.firstRunSpeedScale).toBe(0.3);
    expect(req.firstRunLinearMps).toBe(0.04);

    // Blind fixed workflow needs pick_target instead of scan
    const fixedReq = deriveRealArmRequirements({
      templateId: 'template_so101_pick',
      config: { ...baseCfg, robot: 'so-arm101' },
      blocks: [
        { id: 'f1', kind: 'detect', vision: 'fixed' },
        { id: 'f2', kind: 'pick' },
        { id: 'f3', kind: 'place', target: 'tray' },
      ],
    });
    expect(fixedReq.usesVision).toBe(false);
    expect(fixedReq.requiredPoses.map((p) => p.name)).toEqual(['pick_target', 'tray']);

    // Suction / screwdriver / policy block hardwareReady
    const suctionReq = deriveRealArmRequirements({
      templateId: 'template_pcb',
      config: { ...baseCfg, toolId: 'suction' },
      blocks: visionBlocks,
    });
    expect(suctionReq.requiredHardwareIo).toEqual(['vacuum']);
    expect(suctionReq.hardwareReady).toBe(false);

    const policyReq = deriveRealArmRequirements({
      templateId: 'template_pcb',
      config: { ...baseCfg, policyEnabled: true },
      blocks: visionBlocks,
    });
    expect(policyReq.usesPolicy).toBe(true);
    expect(policyReq.hardwareReady).toBe(false);
  });

  it('blocks first run until every preflight safety gate passes', () => {
    const req: RealArmRequirements = deriveRealArmRequirements({
      templateId: 'template_coffee',
      config: baseCfg,
      blocks: [
        { id: 'b1', kind: 'detect', vision: 'yolo', targetLabel: 'cup' },
        { id: 'b2', kind: 'pick' },
        { id: 'b3', kind: 'place', target: 'primary' },
      ],
      customAsset: JSON.parse(SAMPLE_WORKSHOP_ASSET_JSON) as CustomSandboxAssetV1,
    });

    const healthyProbe: ArmdProbeResult = {
      reachable: true,
      apiBaseUrl: 'http://192.168.42.1:8765',
      robot: 'b601dm',
      dof: 7,
      capabilities: { poses: true, place: true, grasp: true, keepout: true },
      safety: { physical_estop: true },
      poses: [{ name: 'scan' }, { name: 'primary' }],
      keepoutCount: 1,
      observation: { safety_state: 'idle', is_torqued: false, fault: null },
    };
    const okVision: ArmdDetectionResult = {
      ok: true,
      detections: [{ label: 'cup', score: 0.91, box_norm: [0.3, 0.3, 0.5, 0.5] }],
      allLabels: ['cup'],
    };

    // Passing case
    const passEval = evaluatePreflightChecks({
      requirements: req,
      probe: healthyProbe,
      sandboxPassed: true,
      safetyAck: true,
      profileSynced: true,
      visionTestResult: okVision,
    });
    expect(passEval.canSyncProfile).toBe(true);
    expect(passEval.canTeachPoses).toBe(true);
    expect(passEval.canRunFirstCycle).toBe(true);
    expect(passEval.blockers).toHaveLength(0);

    // 1. Unpassed sandbox blocks everything
    expect(
      evaluatePreflightChecks({
        requirements: req,
        probe: healthyProbe,
        sandboxPassed: false,
        safetyAck: true,
        profileSynced: true,
        visionTestResult: okVision,
      }).canSyncProfile
    ).toBe(false);

    // 2. Mixed content blocks connection
    expect(
      evaluatePreflightChecks({
        requirements: req,
        probe: { ...healthyProbe, reachable: false, mixedContentBlocked: true },
        sandboxPassed: true,
        safetyAck: true,
      }).blockers.some((b) => b.id === 'connection')
    ).toBe(true);

    // 3. Robot mismatch blocks
    expect(
      evaluatePreflightChecks({
        requirements: req,
        probe: { ...healthyProbe, robot: 'so-arm101', dof: 6 },
        sandboxPassed: true,
        safetyAck: true,
        profileSynced: true,
        visionTestResult: okVision,
      }).canSyncProfile
    ).toBe(false);

    // 4. Arm fault blocks
    expect(
      evaluatePreflightChecks({
        requirements: req,
        probe: {
          ...healthyProbe,
          observation: { safety_state: 'FAULT', fault: { code: 'FOLLOWING_ERROR' } },
        },
        sandboxPassed: true,
        safetyAck: true,
        profileSynced: true,
        visionTestResult: okVision,
      }).canSyncProfile
    ).toBe(false);

    // 5. Missing pose blocks runFirstCycle but allows teaching
    const missingPoseEval = evaluatePreflightChecks({
      requirements: req,
      probe: { ...healthyProbe, poses: [{ name: 'scan' }] },
      sandboxPassed: true,
      safetyAck: true,
      profileSynced: true,
      visionTestResult: okVision,
    });
    expect(missingPoseEval.canTeachPoses).toBe(true);
    expect(missingPoseEval.canRunFirstCycle).toBe(false);

    // 6. Custom asset requires live vision test pass before first run
    expect(
      evaluatePreflightChecks({
        requirements: req,
        probe: healthyProbe,
        sandboxPassed: true,
        safetyAck: true,
        profileSynced: true,
        visionTestResult: null,
      }).canRunFirstCycle
    ).toBe(false);

    // 7. Unchecked safetyAck blocks runFirstCycle
    expect(
      evaluatePreflightChecks({
        requirements: req,
        probe: healthyProbe,
        sandboxPassed: true,
        safetyAck: false,
        profileSynced: true,
        visionTestResult: okVision,
      }).canRunFirstCycle
    ).toBe(false);

    // 8. Unsynced profile blocks runFirstCycle with profile_sync blocker while allowing Step 2 sync
    const unsyncedEval = evaluatePreflightChecks({
      requirements: req,
      probe: healthyProbe,
      sandboxPassed: true,
      safetyAck: true,
      profileSynced: false,
      visionTestResult: okVision,
    });
    expect(unsyncedEval.canSyncProfile).toBe(true);
    expect(unsyncedEval.canRunFirstCycle).toBe(false);
    expect(unsyncedEval.blockers.some((b) => b.id === 'profile_sync')).toBe(true);

    // CLI commands helper
    const cmds = buildCliDeployCommands('template_coffee', '192.168.42.1');
    expect(cmds.applyProfile).toContain('rebot-scene apply-profile deploy_profile.json --yes');
    expect(cmds.runPc).toContain('REBOT_HOST=192.168.42.1 python3 main.py');
  });
});

describe('ArmdLiveAdapter Device Probe, Pose Teaching, Detection & Live Block Runner', () => {
  it('probes armd, falls back from 404 trigger to latest, saves poses, triggers e_stop, and runs blocks safely', async () => {
    const origFetch = globalThis.fetch;
    const origWs = (globalThis as any).WebSocket;
    const sentMessages: any[] = [];
    const fetchCalls: Array<{ url: string; method: string; body?: string }> = [];

    class FakeWs {
      static OPEN = 1;
      readyState = 1;
      onopen: (() => void) | null = null;
      onmessage: ((e: { data: string }) => void) | null = null;
      onerror: (() => void) | null = null;
      onclose: (() => void) | null = null;
      constructor(public url: string) {
        setTimeout(() => this.onopen?.(), 0);
      }
      send(raw: string) {
        const msg = JSON.parse(raw);
        sentMessages.push(msg);
        if (msg.type === 'acquire_lease') {
          setTimeout(() => {
            this.onmessage?.({
              data: JSON.stringify({
                type: 'lease_granted',
                seq: msg.seq,
                generation: 7,
                client_id: msg.client_id,
              }),
            });
          }, 0);
        } else if (msg.type === 'command') {
          setTimeout(() => {
            if (msg.path.startsWith('/api/v1/action/')) {
              const actId = msg.request_id + 100;
              this.onmessage?.({
                data: JSON.stringify({
                  type: 'command_ack',
                  request_id: msg.request_id,
                  ok: true,
                  action_id: actId,
                  duration_s: 0.05,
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
                data: JSON.stringify({
                  type: 'command_ack',
                  request_id: msg.request_id,
                  ok: true,
                }),
              });
            }
          }, 0);
        }
      }
      close() {
        this.readyState = 3;
      }
    }

    (globalThis as any).WebSocket = FakeWs;
    globalThis.fetch = (async (url: string, init?: RequestInit) => {
      const method = init?.method || 'GET';
      fetchCalls.push({ url: String(url), method, body: init?.body ? String(init.body) : undefined });

      if (String(url).includes('/api/v1/observation/schema')) {
        return {
          ok: true,
          status: 200,
          json: async () => ({
            robot: 'b601dm',
            dof: 7,
            capabilities: { poses: true, place: true, grasp: true, keepout: true },
          }),
        } as any;
      }
      if (String(url).includes('/api/v1/safety/describe')) {
        return {
          ok: true,
          status: 200,
          json: async () => ({ hardware: { physical_estop: false } }),
        } as any;
      }
      if (String(url).includes('/api/v1/poses')) {
        return {
          ok: true,
          status: 200,
          json: async () => ({ poses: [{ name: 'scan' }, { name: 'primary' }], revision: 1 }),
        } as any;
      }
      if (String(url).includes('/api/v1/workspace/keepout')) {
        return { ok: true, status: 200, json: async () => ({ boxes: [], revision: 1 }) } as any;
      }
      if (String(url).includes('/api/v1/observation')) {
        return {
          ok: true,
          status: 200,
          json: async () => ({
            epoch_id: 3,
            safety_state: 'idle',
            positions: [0, 0, 0, 0, 0, 1.57, 0],
          }),
        } as any;
      }
      if (String(url).includes('/api/v1/detection/trigger')) {
        return { ok: false, status: 404, json: async () => ({}) } as any;
      }
      if (String(url).includes('/api/v1/detection/latest')) {
        return {
          ok: true,
          status: 200,
          json: async () => ({
            frame_id: 12,
            ts_ms: 999,
            detections: [
              { label: 'bottle', score: 0.72, box_norm: [0.1, 0.1, 0.2, 0.2] },
              { label: 'cup', score: 0.94, box_norm: [0.4, 0.4, 0.6, 0.6] },
            ],
          }),
        } as any;
      }
      if (String(url).includes('/api/v1/action/grasp')) {
        return { ok: true, status: 200, json: async () => ({ reachable: true }) } as any;
      }
      return { ok: true, status: 200, json: async () => ({ ok: true }) } as any;
    }) as any;

    try {
      const adapter = new ArmdLiveAdapter();
      adapter.configureEndpoint('http://192.168.42.1:8765');
      const probe = await adapter.probeDevice();
      expect(probe.reachable).toBe(true);
      expect(probe.robot).toBe('b601dm');
      expect(probe.safety?.physical_estop).toBe(false);
      expect(probe.poses.map((p) => p.name)).toEqual(['scan', 'primary']);

      // Invalid pose name rejected before sending WS command
      await expect(adapter.savePose('bad pose!')).rejects.toThrow(/Invalid pose name/);
      await adapter.savePose('bin_a');
      expect(sentMessages.some((m) => m.path === '/api/v1/poses/save' && m.body.name === 'bin_a')).toBe(
        true
      );

      // Detection trigger falls back from 404 to /latest and filters by label
      const det = await adapter.triggerDetection({ label: 'cup', minScore: 0.5 });
      expect(det.ok).toBe(true);
      expect(det.allLabels).toEqual(['bottle', 'cup']);
      expect(det.detections).toHaveLength(1);
      expect(det.detections[0].label).toBe('cup');

      // Live block run clamps speed_scale <= 0.3, dry-runs grasp, places, and releases lease
      const blocks: SandboxBlock[] = [
        { id: 'd1', kind: 'detect', vision: 'yolo', targetLabel: 'cup' },
        { id: 'p1', kind: 'pick' },
        { id: 'v1', kind: 'via', clearance: 'high', viaZ: 0.12 },
        { id: 'pl1', kind: 'place', target: 'primary' },
      ];
      const runRes = await adapter.runSandboxBlocksLive(
        blocks,
        {
          toolId: 'default',
          speedScale: 0.9,
          linearSpeedMps: 0.15,
          keepoutActive: true,
        },
        { speedScaleCap: 0.3 }
      );
      expect(runRes.success).toBe(true);
      const scanCmd = sentMessages.find((m) => m.path === '/api/v1/action/move_to_pose');
      expect(scanCmd.body.speed_scale).toBe(0.3);
      expect(scanCmd.body.tag).toBe('Step 1/4: detect (scan)');
      const graspCmd = sentMessages.find((m) => m.path === '/api/v1/action/grasp');
      expect(graspCmd.body.tag).toBe('Step 2/4: pick (cup)');
      const graspDryCall = fetchCalls.find((c) => c.url.includes('/api/v1/action/grasp'));
      expect(graspDryCall?.body).toContain('"dry_run":true');
      const placeCmd = sentMessages.find((m) => m.path === '/api/v1/action/place');
      expect(placeCmd.body.pose).toBe('primary');
      expect(placeCmd.body.speed_scale).toBe(0.3);
      expect(placeCmd.body.tag).toBe('Step 4/4: place (primary)');
      expect(sentMessages.some((m) => m.type === 'release_lease')).toBe(true);

      // Emergency stop sends HTTP e_stop without lease
      await adapter.emergencyStop();
      expect(fetchCalls.some((c) => c.url.includes('/api/v1/safety/e_stop') && c.method === 'POST')).toBe(
        true
      );

      await adapter.destroy();
    } finally {
      globalThis.fetch = origFetch;
      (globalThis as any).WebSocket = origWs;
    }
  });
});

describe('zipExporter targetLabel & RealArmWizard / Import Modal DOM', () => {
  it('emits label-scoped arm.detect() only when targetLabel is set and documents required poses', () => {
    const tpl = getTemplate('template_coffee')!;
    const labeledBlocks: SandboxBlock[] = [
      { id: 'd1', kind: 'detect', vision: 'yolo', targetLabel: 'cup' },
      { id: 'p1', kind: 'pick' },
      { id: 'pl1', kind: 'place', target: 'primary' },
    ];
    const py = generateSandboxPythonScript('template_coffee', {
      ...tpl.initialConfig,
      toolId: 'default',
      sandboxBlocks: labeledBlocks,
    });
    expect(py).toContain('arm.detect(label="cup", min_score=0.4)');
    expect(py).toContain('tag="scan"');
    expect(py).toContain('tag="Step 3/3: place (primary)"');
    expect(py).toContain('tag="return home"');
    execFileSync(
      'python3',
      ['-c', 'import sys, ast; ast.parse(sys.stdin.read(), feature_version=(3, 8))'],
      { input: py, encoding: 'utf8' }
    );

    const profile = buildDeployProfileJson(
      { ...tpl.initialConfig, toolId: 'default', sandboxBlocks: labeledBlocks },
      tpl,
      undefined,
      undefined,
      JSON.parse(SAMPLE_WORKSHOP_ASSET_JSON)
    );
    expect(profile.program.target_label).toBe('cup');
    expect(profile.program.custom_asset?.id).toBe('workshop_cup_sorter');
    const readme = buildReadmeDeployMd(profile);
    expect(readme).toContain('`scan`');
    expect(readme).toContain('`primary`');
  });

  it('renders detect targetLabel editor, import asset validation, and enforces wizard foolproofing gates in DOM', async () => {
    await withTestDom(async ({ body }) => {
      // 1. SandboxWorkbench targetLabel input + Deploy button
      const tpl = getTemplate('template_coffee')!;
      let blocks: SandboxBlock[] = [
        { id: 'd1', kind: 'detect', vision: 'yolo', targetLabel: 'cup' },
        { id: 'p1', kind: 'pick' },
        { id: 'pl1', kind: 'place', target: 'primary' },
      ];
      let wizardOpened = 0;
      const wb = buildSandboxWorkbench({
        templateId: 'template_coffee',
        scene: { dividerHeightMm: 50, aoiColumnEnabled: false, shuttleMode: 'off', jitterMm: 0, ngRatePct: 0 },
        blocks,
        config: { ...tpl.initialConfig, toolId: 'default' },
        activeTab: 'blocks',
        expandedBlockId: 'd1',
        disabled: false,
        sandboxPassed: true,
        onTabChange: () => {},
        onBlocksChange: (next) => {
          blocks = next;
        },
        onSceneChange: () => {},
        onResetDefaults: () => {},
        onOpenRealArmWizard: () => {
          wizardOpened += 1;
        },
      }) as unknown as TestDomNode;

      const labelInput = wb.querySelector('[data-testid="block-0-label-input"]')!;
      expect(labelInput).not.toBeNull();
      labelInput.value = 'bottle';
      labelInput.dispatchEvent({ type: 'change' });
      expect(blocks[0].targetLabel).toBe('bottle');

      wb.querySelector('[data-testid="sandbox-deploy-real-btn"]')!.click();
      expect(wizardOpened).toBe(1);

      // 2. Import Asset Modal validates bad JSON & accepts sample
      let appliedAsset: CustomSandboxAssetV1 | null = null;
      openCustomAssetImportModal({
        onApply: (asset) => {
          appliedAsset = asset;
        },
      });
      const importModal = body.querySelector('[data-testid="import-asset-modal"]')!;
      const ta = importModal.querySelector('[data-testid="import-asset-textarea"]')!;
      ta.value = '{not valid json';
      importModal.querySelector('[data-testid="import-asset-apply-btn"]')!.click();
      expect(importModal.querySelector('[data-testid="import-asset-error"]')!.hidden).toBe(false);

      importModal.querySelector('[data-testid="import-asset-sample-btn"]')!.click();
      importModal.querySelector('[data-testid="import-asset-apply-btn"]')!.click();
      expect(appliedAsset?.id).toBe('workshop_cup_sorter');

      // 3. Real-Arm Wizard enforces safety gates (including Step 2 profile_sync) & E-stop
      let estopCount = 0;
      let runCalled = 0;
      let syncedKeepouts: any[] = [];
      let syncedCollisionGuard: unknown = null;
      let capturedRunOpts: any = null;
      const fakeAdapter = {
        configureEndpoint: () => {},
        getApiBaseUrl: () => 'http://192.168.42.1:8765',
        probeDevice: async (): Promise<ArmdProbeResult> => ({
          reachable: true,
          apiBaseUrl: 'http://192.168.42.1:8765',
          robot: 'b601dm',
          dof: 7,
          capabilities: { poses: true, place: true, grasp: true, keepout: true },
          safety: { physical_estop: true },
          poses: [{ name: 'pick_target' }, { name: 'scan' }, { name: 'primary' }],
          keepoutCount: syncedKeepouts.length,
          observation: { safety_state: 'idle' },
        }),
        setKeepout: async (boxes: any[]) => {
          syncedKeepouts = boxes;
          return { ok: true };
        },
        setCollisionGuard: async (enabled: boolean) => {
          syncedCollisionGuard = enabled;
          return { ok: true };
        },
        triggerDetection: async (): Promise<ArmdDetectionResult> => ({
          ok: true,
          detections: [{ label: 'cup', score: 0.9, box_norm: [0.3, 0.3, 0.5, 0.5] }],
          allLabels: ['cup'],
        }),
        runSandboxBlocksLive: async (_blocks: any, _cfg: any, runOpts: any) => {
          runCalled += 1;
          capturedRunOpts = runOpts;
          return {
            success: true,
            code: null,
            cycleTimeS: 2.5,
            simTimeS: 2.5,
            stagesCompleted: {},
            collisionOccurred: false,
            torqueHoldOccurred: false,
            finalIo: {},
          };
        },
        emergencyStop: async () => {
          estopCount += 1;
        },
        releaseLease: async () => {},
        destroy: async () => {},
      } as unknown as ArmdLiveAdapter;

      const baseBoxes = [
        { name: 'table_wall', min: [0.15, -0.05, 0] as [number, number, number], max: [0.25, 0.05, 0.08] as [number, number, number] },
      ];
      const wizard = openRealArmWizardModal({
        templateId: 'template_coffee',
        config: { ...tpl.initialConfig, toolId: 'default', keepoutActive: true },
        scene: { dividerHeightMm: 50, aoiColumnEnabled: false, shuttleMode: 'off', jitterMm: 0, ngRatePct: 0 },
        blocks: [{ id: 'd1', kind: 'detect', vision: 'yolo', targetLabel: 'cup' }, { id: 'p1', kind: 'pick' }, { id: 'pl1', kind: 'place', target: 'primary' }],
        baseKeepoutBoxes: baseBoxes,
        sandboxPassed: true,
        createAdapter: () => fakeAdapter,
        onExportZip: () => {},
      });

      const wizModal = body.querySelector('[data-testid="real-arm-wizard-modal"]')!;
      // Step 4 Run button must be disabled before probing & safety ack
      wizModal.querySelector('[data-testid="wizard-step-4"]')!.click();
      expect(wizModal.querySelector('[data-testid="wizard-run-first-btn"]')!.disabled).toBe(true);

      // Probe in Step 1 -> profile_sync gate must still block Step 4 even with safetyAck
      wizModal.querySelector('[data-testid="wizard-step-1"]')!.click();
      wizModal.querySelector('[data-testid="wizard-probe-btn"]')!.click();
      await new Promise((r) => setTimeout(r, 15));
      expect(wizModal.querySelector('[data-testid="wizard-check-profile_sync"]')?.getAttribute('data-status')).toBe('block');

      wizModal.querySelector('[data-testid="wizard-step-4"]')!.click();
      const ack = wizModal.querySelector('[data-testid="wizard-safety-ack"]')!;
      ack.checked = true;
      ack.dispatchEvent({ type: 'change' });
      expect(wizModal.querySelector('[data-testid="wizard-run-first-btn"]')!.disabled).toBe(true);

      // Sync Step 2 -> profile_sync passes and Step 4 Run unlocks & forwards keepoutBoxes
      wizModal.querySelector('[data-testid="wizard-step-2"]')!.click();
      wizModal.querySelector('[data-testid="wizard-sync-btn"]')!.click();
      await new Promise((r) => setTimeout(r, 15));
      expect(wizModal.querySelector('[data-testid="wizard-sync-done"]')).not.toBeNull();
      expect(syncedKeepouts.map((k) => k.name)).toEqual(['table_wall', 'divider_wall']);
      const syncedDivider = syncedKeepouts.find((k) => k.name === 'divider_wall')!;
      expect(syncedDivider.max_m[2]).toBeCloseTo(0.055, 6);
      expect(syncedCollisionGuard).toBe(Boolean(tpl.initialConfig.collisionGuard));

      wizModal.querySelector('[data-testid="wizard-step-4"]')!.click();
      const runBtnReady = wizModal.querySelector('[data-testid="wizard-run-first-btn"]')!;
      expect(runBtnReady.disabled).toBe(false);
      runBtnReady.click();
      await new Promise((r) => setTimeout(r, 15));
      expect(runCalled).toBe(1);
      expect(capturedRunOpts?.keepoutBoxes?.map((k) => k.name)).toEqual(['table_wall', 'divider_wall']);
      expect(capturedRunOpts?.keepoutBoxes?.[0]).toEqual({
        name: 'table_wall',
        min_m: [0.15, -0.05, 0],
        max_m: [0.25, 0.05, 0.08],
      });
      expect(capturedRunOpts?.keepoutBoxes?.[1]?.max_m[2]).toBeCloseTo(0.055, 6);

      // E-stop button triggers adapter.emergencyStop()
      wizModal.querySelector('[data-testid="wizard-estop-btn"]')!.click();
      await new Promise((r) => setTimeout(r, 10));
      expect(estopCount).toBe(1);

      wizard.close();
    });
  });

  it('converts armd SceneManifest packs into CustomSandboxAssetV1 and syncs via ArmdLiveAdapter + import modal armd tab', async () => {
    // 1. Pure conversion: PCB suction Agent scene
    const pcbConv = armdSceneManifestToCustomAsset(
      {
        id: 'pcb_agent_v2',
        name: 'PCB Agent Inspection Cell',
        robots: ['b601dm'],
        default_tool: 'suction',
        objects: [{ name: 'pcb', class_name: 'pcb_board' }],
        keepout_boxes: [{ name: 'center_divider', min: [0.18, -0.02, 0.0], max: [0.32, 0.02, 0.08] }],
        poses: { scan: {}, fixture: {} },
      },
      { armdBaseUrl: 'http://192.168.42.1:8080/', armdMode: 'wasm' }
    );
    expect(pcbConv.ok).toBe(true);
    if (!pcbConv.ok) return;
    expect(pcbConv.asset).toMatchObject({
      id: 'pcb_agent_v2',
      armdSceneId: 'pcb_agent_v2',
      source: 'armd',
      baseTemplateId: 'template_pcb',
      robot: 'b601dm',
      toolId: 'suction',
      targetLabel: 'pcb_board',
      armdMode: 'wasm',
      suggestedPoses: ['scan', 'fixture'],
      scene: { dividerHeightMm: 80 },
    });

    // Dotted pack ids are rejected locally (aligned with armd validate_pack_id)
    expect(armdSceneManifestToCustomAsset({ id: 'pcb.agent.v2', name: 'Dotted' }).ok).toBe(false);

    // 2. Rejects base-invading keepout & invalid id
    expect(
      armdSceneManifestToCustomAsset({
        id: 'bad_base_box',
        name: 'Bad',
        keepout_boxes: [{ name: 'base_hit', min: [-0.02, -0.02, 0.0], max: [0.02, 0.02, 0.1] }],
      }).ok
    ).toBe(false);
    expect(armdSceneManifestToCustomAsset({ id: '../bad', name: 'Bad' }).ok).toBe(false);

    // 3. ArmdLiveAdapter catalog/scene/bundle REST methods + traversal guard + UI modal armd tab
    let fetchCalls = 0;
    const origFetch = globalThis.fetch;
    globalThis.fetch = (async (url: string) => {
      fetchCalls += 1;
      const u = String(url);
      if (u.endsWith('/api/v1/sandbox/catalog')) {
        return {
          ok: true,
          status: 200,
          json: async () => ({
            mode: 'wasm',
            active_scene: 'agent_cell',
            active_tool: 'suction',
            active_policy: 'policy_demo',
            wasm_runtime_ready: true,
            scenes: [
              { id: 'pcb_suction', name: 'PCB Suction Handling', builtin: true },
              { id: 'agent_cell', name: 'Agent Uploaded Cell', builtin: false },
            ],
            tools: [],
            policies: [],
          }),
        } as any;
      }
      if (u.endsWith('/api/v1/sandbox/state')) {
        return {
          ok: true,
          status: 200,
          json: async () => ({
            mode: 'wasm',
            active_scene: 'agent_cell',
            active_tool: 'suction',
            active_policy: 'policy_demo',
          }),
        } as any;
      }
      if (u.endsWith('/api/v1/sandbox/scenes/agent_cell')) {
        return {
          ok: true,
          status: 200,
          json: async () => ({
            id: 'agent_cell',
            manifest: {
              id: 'agent_cell',
              name: 'Agent Uploaded Cell',
              robots: ['b601dm'],
              default_tool: 'suction',
              objects: [{ name: 'module', class_name: 'module' }],
              io: [{ name: 'vacuum', kind: 'bool' }],
            },
          }),
        } as any;
      }
      if (u.endsWith('/api/v1/sandbox/bundle')) {
        return {
          ok: true,
          status: 200,
          json: async () => ({
            mode: 'wasm',
            active_scene: 'agent_cell',
            active_tool: 'suction',
            active_policy: 'policy_demo',
            composed_xml: '<mujoco/>',
            scene_manifest: {
              id: 'agent_cell',
              name: 'Agent Uploaded Cell',
              robots: ['b601dm'],
              default_tool: 'suction',
              objects: [{ name: 'module', class_name: 'module' }],
            },
          }),
        } as any;
      }
      return { ok: false, status: 404, json: async () => ({ error: 'not found' }) } as any;
    }) as any;

    try {
      const adapter = new ArmdLiveAdapter();
      adapter.configureEndpoint('http://127.0.0.1:8080');
      const callsBeforeTraversal = fetchCalls;
      const badScene = await adapter.fetchSandboxScene('../secret');
      expect(badScene.ok).toBe(false);
      expect(fetchCalls).toBe(callsBeforeTraversal);
      const missingScene = await adapter.fetchSandboxScene('missing_pack');
      expect(missingScene.ok).toBe(false);
      expect(missingScene.notFound).toBe(true);
      expect(missingScene.unsupported).toBe(false);

      const bundleConverted = await fetchAndConvertArmdSceneAsset(adapter);
      expect(bundleConverted.ok).toBe(true);
      if (bundleConverted.ok) {
        expect(bundleConverted.asset.hasComposedXml).toBe(true);
        expect(bundleConverted.asset.toolId).toBe('suction');
        expect(bundleConverted.asset.armdPolicyId).toBe('policy_demo');
      }

      // DOM modal armd tab flow + Workbench badge check
      await withTestDom(async ({ body }) => {
        let imported: CustomSandboxAssetV1 | null = null;
        openCustomAssetImportModal({
          defaultArmdUrl: 'http://127.0.0.1:8080',
          onApply: (asset) => {
            imported = asset;
          },
        });
        const modal = body.querySelector('[data-testid="import-asset-modal"]')!;
        modal.querySelector('[data-testid="import-asset-tab-armd"]')!.click();
        modal.querySelector('[data-testid="import-armd-fetch-btn"]')!.click();
        await new Promise((r) => setTimeout(r, 15));

        const loadBtn = modal.querySelector('[data-testid="import-armd-load-agent_cell"]')!;
        expect(loadBtn).not.toBeNull();
        loadBtn.click();
        await new Promise((r) => setTimeout(r, 15));

        expect(imported).toMatchObject({
          id: 'agent_cell',
          source: 'armd',
          armdSceneId: 'agent_cell',
          baseTemplateId: 'template_pcb',
          toolId: 'suction',
          targetLabel: 'module',
        });

        const tpl = getTemplate('template_pcb')!;
        const wb = buildSandboxWorkbench({
          templateId: 'template_pcb',
          scene: { dividerHeightMm: 50, aoiColumnEnabled: false, shuttleMode: 'off', jitterMm: 0, ngRatePct: 0 },
          blocks: [{ id: 'd1', kind: 'detect', vision: 'yolo', targetLabel: 'module' }],
          config: { ...tpl.initialConfig, toolId: 'suction' },
          activeTab: 'blocks',
          expandedBlockId: 'd1',
          disabled: false,
          customAsset: imported,
          onTabChange: () => {},
          onBlocksChange: () => {},
          onSceneChange: () => {},
          onResetDefaults: () => {},
        }) as unknown as TestDomNode;
        expect(wb.querySelector('[data-testid="sandbox-asset-source-badge"]')?.children.join('')).toBe('armd');
      });
    } finally {
      globalThis.fetch = origFetch;
    }
  });

  it('distinguishes SCENE_NOT_FOUND vs UNSUPPORTED vs HTTP 500 ARMD_ERROR cleanly', async () => {
    const adapter = new ArmdLiveAdapter();
    adapter.configureEndpoint('http://127.0.0.1:8080');

    const origFetch = globalThis.fetch;
    try {
      // 1. JSON 404 on missing scene -> SCENE_NOT_FOUND (not UNSUPPORTED)
      globalThis.fetch = (async (input: RequestInfo | URL) => {
        const url = String(input);
        if (url.endsWith('/api/v1/sandbox/catalog')) {
          return {
            ok: true,
            status: 200,
            json: async () => ({ mode: 'none', active_scene: 'default', active_tool: 'default', active_policy: null, scenes: [], tools: [], policies: [] }),
          } as Response;
        }
        if (url.endsWith('/api/v1/sandbox/scenes/missing_scene')) {
          return {
            ok: false,
            status: 404,
            json: async () => ({ error: "Scene pack 'missing_scene' not found" }),
          } as Response;
        }
        return { ok: true, status: 200, json: async () => ({}) } as Response;
      }) as typeof fetch;

      const scNotFound = await adapter.fetchSandboxScene('missing_scene');
      expect(scNotFound.ok).toBe(false);
      expect(scNotFound.notFound).toBe(true);
      expect(scNotFound.unsupported).toBe(false);

      const resNotFound = await fetchAndConvertArmdSceneAsset(adapter, 'missing_scene');
      expect(resNotFound.ok).toBe(false);
      if (!resNotFound.ok) expect(resNotFound.code).toBe('SCENE_NOT_FOUND');

      // 2. Old armd returning empty 404 / 405 on scene -> UNSUPPORTED
      globalThis.fetch = (async (input: RequestInfo | URL) => {
        const url = String(input);
        if (url.endsWith('/api/v1/sandbox/catalog')) {
          return {
            ok: true,
            status: 200,
            json: async () => ({ mode: 'none', active_scene: 'default', active_tool: 'default', active_policy: null, scenes: [], tools: [], policies: [] }),
          } as Response;
        }
        return {
          ok: false,
          status: 404,
          json: async () => { throw new Error('no json'); },
        } as unknown as Response;
      }) as typeof fetch;

      const scUnsup = await adapter.fetchSandboxScene('missing_scene');
      expect(scUnsup.ok).toBe(false);
      expect(scUnsup.unsupported).toBe(true);
      expect(scUnsup.notFound).toBe(false);

      const resUnsup = await fetchAndConvertArmdSceneAsset(adapter, 'missing_scene');
      expect(resUnsup.ok).toBe(false);
      if (!resUnsup.ok) expect(resUnsup.code).toBe('UNSUPPORTED');

      // 3. HTTP 500 on scene & HTTP 500 on catalog -> ARMD_ERROR (and reachable === false)
      globalThis.fetch = (async (input: RequestInfo | URL) => {
        const url = String(input);
        if (url.endsWith('/api/v1/sandbox/catalog')) {
          return {
            ok: true,
            status: 200,
            json: async () => ({ mode: 'none', active_scene: 'default', active_tool: 'default', active_policy: null, scenes: [], tools: [], policies: [] }),
          } as Response;
        }
        return {
          ok: false,
          status: 500,
          json: async () => ({ error: 'internal server error' }),
        } as Response;
      }) as typeof fetch;

      const resScene500 = await fetchAndConvertArmdSceneAsset(adapter, 'broken_scene');
      expect(resScene500.ok).toBe(false);
      if (!resScene500.ok) expect(resScene500.code).toBe('ARMD_ERROR');

      globalThis.fetch = (async () => ({
        ok: false,
        status: 500,
        json: async () => ({ error: 'catalog boom' }),
      }) as Response) as typeof fetch;

      const cat500 = await adapter.fetchSandboxCatalog();
      expect(cat500.reachable).toBe(false);
      const resCat500 = await fetchAndConvertArmdSceneAsset(adapter);
      expect(resCat500.ok).toBe(false);
      if (!resCat500.ok) expect(resCat500.code).toBe('ARMD_ERROR');
    } finally {
      globalThis.fetch = origFetch;
    }
  });

  it('preserves explicit manifest blocks and omits empty keepoutBoxes', () => {
    const conv = armdSceneManifestToCustomAsset({
      id: 'explicit_cell',
      name: 'Explicit Cell',
      base_template_id: 'template_pcb',
      objects: [{ name: 'pcb', class_name: 'custom_board' }],
      keepout_boxes: [{ name: 'divider_wall', min: [0.2, -0.02, 0], max: [0.3, 0.02, 0.11] }],
      blocks: [
        { id: 'd_explicit', kind: 'detect', vision: 'rgb', targetLabel: 'keep_me' },
        { id: 'v_explicit', kind: 'via', clearance: 'low' },
      ],
    });
    expect(conv.ok).toBe(true);
    if (conv.ok) {
      expect(conv.asset.blocks).toEqual([
        { id: 'd_explicit', kind: 'detect', vision: 'rgb', targetLabel: 'keep_me' },
        { id: 'v_explicit', kind: 'via', clearance: 'low' },
      ]);
      expect(conv.asset.keepoutBoxes).toHaveLength(1);
    }

    const convNoKeepout = armdSceneManifestToCustomAsset({
      id: 'no_keepout_cell',
      name: 'No Keepout Cell',
      base_template_id: 'template_pcb',
      keepout_boxes: [],
    });
    expect(convNoKeepout.ok).toBe(true);
    if (convNoKeepout.ok) {
      expect(convNoKeepout.asset.keepoutBoxes).toBeUndefined();
    }
  });

  it('rejects non-http(s) URLs and suppresses in-flight onApply after modal close', async () => {
    const origFetch = globalThis.fetch;
    try {
      await withTestDom(async ({ body }) => {
        let fetchCount = 0;
        let onApplyCount = 0;
        let resolveScene!: (val: Response) => void;

        globalThis.fetch = (async (input: RequestInfo | URL) => {
          fetchCount++;
          const url = String(input);
          if (url.endsWith('/api/v1/sandbox/catalog')) {
            return {
              ok: true,
              status: 200,
              json: async () => ({ mode: 'none', active_scene: 'default', active_tool: 'default', active_policy: null, scenes: [], tools: [], policies: [] }),
            } as Response;
          }
          if (url.endsWith('/api/v1/sandbox/state')) {
            return {
              ok: true,
              status: 200,
              json: async () => ({ mode: 'none', active_scene: 'default', active_tool: 'default', active_policy: null }),
            } as Response;
          }
          return await new Promise<Response>((resolve) => {
            resolveScene = resolve;
          });
        }) as typeof fetch;

        const modal = openCustomAssetImportModal({
          defaultArmdUrl: 'http://127.0.0.1:8080',
          onApply: () => {
            onApplyCount++;
          },
        });

        body.querySelector('[data-testid="import-asset-tab-armd"]')!.click();
        const urlInput = body.querySelector('[data-testid="import-armd-url-input"]') as TestDomNode;
        const fetchBtn = body.querySelector('[data-testid="import-armd-fetch-btn"]') as TestDomNode;
        const errEl = body.querySelector('[data-testid="import-asset-error"]') as TestDomNode;

        // 1. Reject javascript: URL without issuing fetch
        urlInput.value = 'javascript:alert(1)';
        urlInput.dispatchEvent({ type: 'input' });
        fetchBtn.click();
        await new Promise((r) => setTimeout(r, 10));
        expect(fetchCount).toBe(0);
        expect(errEl.hidden).toBe(false);
        expect(errEl.textContent).toContain('http:// or https://');

        // 2. Close modal while load-active fetch is in-flight -> suppresses onApply
        urlInput.value = 'http://127.0.0.1:8080';
        urlInput.dispatchEvent({ type: 'input' });
        const loadActiveBtn = body.querySelector('[data-testid="import-armd-active-btn"]') as TestDomNode;
        loadActiveBtn.click();
        await new Promise((r) => setTimeout(r, 10));
        expect(fetchCount).toBeGreaterThanOrEqual(2);

        modal.close();
        resolveScene({
          ok: true,
          status: 200,
          json: async () => ({
            mode: 'wasm',
            active_scene: 'late_cell',
            active_tool: 'suction',
            scene_manifest: { id: 'late_cell', name: 'Late Cell', base_template_id: 'template_pcb' },
          }),
        } as Response);
        await new Promise((r) => setTimeout(r, 15));
        expect(onApplyCount).toBe(0);
      });
    } finally {
      globalThis.fetch = origFetch;
    }
  });

  it('preserves device divider_wall coordinates through conversion, requirements, and deploy profile (Blocker #1)', () => {
    const conv = armdSceneManifestToCustomAsset({
      id: 'device_divider_cell',
      name: 'Device Divider Cell',
      base_template_id: 'template_pcb',
      keepout_boxes: [{ name: 'divider_wall', min: [0.2, -0.02, 0.0], max: [0.3, 0.02, 0.11] }],
    });
    expect(conv.ok).toBe(true);
    if (!conv.ok) return;

    const tpl = getTemplate('template_pcb')!;
    const templateDivider: Array<{ name: string; min: [number, number, number]; max: [number, number, number] }> = [
      { name: 'divider_wall', min: [0.175, -0.07, 0.0], max: [0.325, -0.06, 0.115] },
    ];
    const req = deriveRealArmRequirements({
      templateId: 'template_pcb',
      config: { ...tpl.initialConfig, keepoutActive: true },
      blocks: conv.asset.blocks!,
      customAsset: conv.asset,
      baseKeepoutBoxes: templateDivider,
    });
    const reqDiv = req.keepoutBoxes.find((b) => b.name === 'divider_wall');
    expect(reqDiv).toEqual({
      name: 'divider_wall',
      min_m: [0.2, -0.02, 0.0],
      max_m: [0.3, 0.02, 0.11],
    });

    const profile = buildDeployProfileJson(
      { ...tpl.initialConfig, keepoutActive: true },
      tpl,
      undefined,
      undefined,
      conv.asset
    );
    const profDiv = profile.keepout_boxes.find((b) => b.name === 'divider_wall');
    expect(profDiv).toEqual({
      name: 'divider_wall',
      min_m: [0.2, -0.02, 0.0],
      max_m: [0.3, 0.02, 0.11],
    });
  });

  it('enforces URL/shell hardening, sparse keepout arrays, robot compatibility, entry-point parity, default tool, and bundle state isolation', async () => {
    // High #3: URL credentials/query stripped & hostname/shell validated
    expect(normalizeArmdHttpUrl('http://user:pass@192.168.42.1:8080/').ok).toBe(false);
    const clean = normalizeArmdHttpUrl('https://robot.local:8443/base?tok=secret#hash');
    expect(clean.ok).toBe(true);
    if (clean.ok) expect(clean.url).toBe('https://robot.local:8443/base/');
    expect(buildCliDeployCommands('template_pcb', '192.168.42.1;rm -rf /').runPc).toBe(
      'REBOT_HOST=192.168.42.1 python3 main.py'
    );
    expect(buildCliDeployCommands('template_pcb', '[::1]').runPc).toBe(
      "REBOT_HOST='[::1]' python3 main.py"
    );

    // High #4: sparse arrays and non-array keepout_boxes rejected
    // eslint-disable-next-line no-sparse-arrays
    const sparseArr = [0.1, , 0.2] as unknown as [number, number, number];
    expect(
      validateCustomSandboxAsset({
        id: 'sparse_box',
        name: 'Sparse Box',
        keepoutBoxes: [{ name: 'b1', min: sparseArr, max: [0.2, 0.1, 0.1] }],
      }).ok
    ).toBe(false);
    expect(
      armdSceneManifestToCustomAsset({
        id: 'bad_ko_type',
        name: 'Bad Keepouts',
        keepout_boxes: 'not-an-array',
      }).ok
    ).toBe(false);

    // High #9: robot <-> template inference and incompatibility rejection
    const so101FromTpl = armdSceneManifestToCustomAsset({
      id: 'so101_cell',
      name: 'SO101 Cell',
      base_template_id: 'template_so101_pick',
    });
    expect(so101FromTpl.ok).toBe(true);
    if (so101FromTpl.ok) expect(so101FromTpl.asset.robot).toBe('so-arm101');
    expect(
      armdSceneManifestToCustomAsset({ id: 'ur_cell', name: 'UR', robots: ['ur5'] }).ok
    ).toBe(false);
    expect(
      armdSceneManifestToCustomAsset({
        id: 'mismatch_cell',
        name: 'Mismatch',
        robot: 'b601dm',
        base_template_id: 'template_so101_pick',
      }).ok
    ).toBe(false);

    // High #10: entry-point parity between raw armd scene.json import and armdSceneManifestToCustomAsset
    const rawPcbManifest = {
      id: 'pcb_parity_cell',
      name: 'PCB Parity Cell',
      world_xml: 'world.xml',
      robots: ['b601dm'],
      default_tool: 'suction',
      objects: [{ name: 'pcb', class_name: 'pcb' }],
      io: [{ name: 'vacuum_valve', kind: 'bool' }],
      keepout_boxes: [{ name: 'divider_wall', min: [0.2, -0.02, 0], max: [0.3, 0.02, 0.02] }],
    };
    const viaConverter = armdSceneManifestToCustomAsset(rawPcbManifest, { source: 'local' });
    const viaValidator = validateCustomSandboxAsset(rawPcbManifest);
    expect(viaConverter.ok && viaValidator.ok).toBe(true);
    if (viaConverter.ok && viaValidator.ok) {
      const stripIds = (bs: SandboxBlock[] = []) => bs.map(({ id: _id, ...rest }) => rest);
      expect(viaValidator.asset.baseTemplateId).toBe(viaConverter.asset.baseTemplateId);
      expect(viaValidator.asset.toolId).toBe(viaConverter.asset.toolId);
      expect(viaValidator.asset.targetLabel).toBe(viaConverter.asset.targetLabel);
      expect(stripIds(viaValidator.asset.blocks)).toEqual(stripIds(viaConverter.asset.blocks));
      expect(viaValidator.asset.keepoutBoxes).toEqual(viaConverter.asset.keepoutBoxes);
      // Low #1: low clearance sets matching viaZ=0.06
      const viaBlk = viaValidator.asset.blocks?.find((b) => b.kind === 'via');
      expect(viaBlk?.clearance).toBe('low');
      expect(viaBlk?.viaZ).toBe(0.06);
    }

    // CamelCase armdPolicyId: null preserved
    const polNullAsset = validateCustomSandboxAsset({
      id: 'pol_null',
      name: 'Pol Null',
      armdPolicyId: null,
    });
    expect(polNullAsset.ok).toBe(true);
    if (polNullAsset.ok) expect('armdPolicyId' in polNullAsset.asset && polNullAsset.asset.armdPolicyId === null).toBe(true);

    // High #8, Medium HTML/null-policy, Low #2 transport failure consistency
    const origFetch = globalThis.fetch;
    try {
      const adapter = new ArmdLiveAdapter();
      adapter.configureEndpoint('http://127.0.0.1:8080');

      // Stock gripper ('default') preserved + explicit null policy not replaced by catalog policy
      globalThis.fetch = (async (input: RequestInfo | URL) => {
        const u = String(input);
        if (u.endsWith('/api/v1/sandbox/catalog')) {
          return {
            ok: true,
            status: 200,
            json: async () => ({
              mode: 'wasm',
              active_scene: 'pcb_suction',
              active_tool: 'default',
              active_policy: 'stale_cat_policy',
              scenes: [{ id: 'pcb_suction', name: 'PCB', builtin: true }],
              tools: [],
              policies: [],
            }),
          } as Response;
        }
        if (u.endsWith('/api/v1/sandbox/state')) {
          return {
            ok: true,
            status: 200,
            json: async () => ({ mode: 'wasm', active_scene: 'pcb_suction', active_tool: 'default', active_policy: 'stale_cat_policy' }),
          } as Response;
        }
        if (u.endsWith('/api/v1/sandbox/scenes/pcb_suction')) {
          return {
            ok: true,
            status: 200,
            json: async () => ({
              id: 'pcb_suction',
              manifest: { id: 'pcb_suction', name: 'PCB', default_tool: 'suction' },
            }),
          } as Response;
        }
        return {
          ok: true,
          status: 200,
          json: async () => ({
            mode: 'sim',
            active_scene: 'pcb_suction',
            active_tool: 'default',
            active_policy: null,
            composed_xml: '<mujoco/>',
            scene_manifest: { id: 'pcb_suction', name: 'PCB', default_tool: 'suction' },
          }),
        } as Response;
      }) as typeof fetch;

      const namedDefaultTool = await fetchAndConvertArmdSceneAsset(adapter, 'pcb_suction');
      expect(namedDefaultTool.ok).toBe(true);
      if (namedDefaultTool.ok) expect(namedDefaultTool.asset.toolId).toBe('default');

      const bundleSnap = await fetchAndConvertArmdSceneAsset(adapter);
      expect(bundleSnap.ok).toBe(true);
      if (bundleSnap.ok) {
        expect(bundleSnap.asset.toolId).toBe('default');
        expect(bundleSnap.asset.armdPolicyId).toBeNull();
        expect(bundleSnap.asset.armdMode).toBe('sim');
      }

      // HTTP 200 non-JSON HTML fallback rejected as INVALID_RESPONSE / ARMD_ERROR
      globalThis.fetch = (async () => ({
        ok: true,
        status: 200,
        json: async () => null,
      }) as Response) as typeof fetch;
      const htmlCat = await adapter.fetchSandboxCatalog();
      expect(htmlCat.reachable).toBe(false);
      expect(htmlCat.error).toBe('INVALID_RESPONSE');

      // Scene network failure -> ARMD_UNREACHABLE
      globalThis.fetch = (async (input: RequestInfo | URL) => {
        if (String(input).endsWith('/api/v1/sandbox/catalog')) {
          return {
            ok: true,
            status: 200,
            json: async () => ({ mode: 'none', active_scene: 'default', active_tool: 'default', active_policy: null, scenes: [], tools: [], policies: [] }),
          } as Response;
        }
        throw new Error('ECONNREFUSED');
      }) as typeof fetch;
      const netDownScene = await fetchAndConvertArmdSceneAsset(adapter, 'agent_cell');
      expect(netDownScene.ok).toBe(false);
      if (!netDownScene.ok) expect(netDownScene.code).toBe('ARMD_UNREACHABLE');
    } finally {
      globalThis.fetch = origFetch;
    }
  });

  it('keeps import modal open on async onApply rejection, clears stale rows on URL edit, and blocks stale open wizard revisions (High #11)', async () => {
    const origFetch = globalThis.fetch;
    try {
      await withTestDom(async ({ body }) => {
        let onApplyRejects = true;
        globalThis.fetch = (async (input: RequestInfo | URL) => {
          const u = String(input);
          if (u.endsWith('/api/v1/sandbox/catalog')) {
            return {
              ok: true,
              status: 200,
              json: async () => ({
                mode: 'wasm',
                active_scene: 'cell_a',
                active_tool: 'default',
                active_policy: null,
                scenes: [{ id: 'cell_a', name: 'Cell A', builtin: false }],
                tools: [],
                policies: [],
              }),
            } as Response;
          }
          if (u.endsWith('/api/v1/sandbox/state')) {
            return {
              ok: true,
              status: 200,
              json: async () => ({ mode: 'wasm', active_scene: 'cell_a', active_tool: 'default', active_policy: null }),
            } as Response;
          }
          return {
            ok: true,
            status: 200,
            json: async () => ({ id: 'cell_a', manifest: { id: 'cell_a', name: 'Cell A' } }),
          } as Response;
        }) as typeof fetch;

        // 1. Local apply keeps modal + textarea when onApply rejects, and URL edit clears catalog rows
        const importModal = openCustomAssetImportModal({
          defaultArmdUrl: 'http://127.0.0.1:8080',
          onApply: async () => {
            if (onApplyRejects) throw new Error('Engine busy during apply');
          },
        });
        const textarea = body.querySelector('[data-testid="import-asset-textarea"]') as TestDomNode;
        textarea.value = SAMPLE_WORKSHOP_ASSET_JSON;
        body.querySelector('[data-testid="import-asset-apply-btn"]')!.click();
        await new Promise((r) => setTimeout(r, 15));
        expect(body.querySelector('[data-testid="import-asset-modal"]')).not.toBeNull();
        expect(textarea.value).toBe(SAMPLE_WORKSHOP_ASSET_JSON);
        expect(body.querySelector('[data-testid="import-asset-error"]')!.textContent).toContain('Engine busy');

        body.querySelector('[data-testid="import-asset-tab-armd"]')!.click();
        body.querySelector('[data-testid="import-armd-fetch-btn"]')!.click();
        await new Promise((r) => setTimeout(r, 15));
        expect(body.querySelector('[data-testid="import-armd-item-cell_a"]')).not.toBeNull();

        const urlInput = body.querySelector('[data-testid="import-armd-url-input"]') as TestDomNode;
        urlInput.value = 'http://192.168.1.99:8080';
        urlInput.dispatchEvent({ type: 'input' });
        expect(body.querySelector('[data-testid="import-armd-item-cell_a"]')).toBeNull();
        importModal.close();

        // 2. Open RealArmWizardModal becomes stale & blocks actions/export when workspaceRevision increments
        const tpl = getTemplate('template_pcb')!;
        let rev = 1;
        let revCb: (() => void) | null = null;
        const wiz = openRealArmWizardModal({
          templateId: 'template_pcb',
          config: { ...tpl.initialConfig },
          scene: { dividerHeightMm: 50, aoiColumnEnabled: false, shuttleMode: 'off', jitterMm: 0, ngRatePct: 0 },
          blocks: [{ id: 'd1', kind: 'detect', vision: 'yolo', targetLabel: 'pcb' }],
          sandboxPassed: true,
          workspaceRevision: 1,
          getCurrentWorkspaceRevision: () => rev,
          registerRevisionInvalidator: (fn) => {
            revCb = fn;
            return () => {
              revCb = null;
            };
          },
          onExportZip: () => {},
        });
        expect(body.querySelector('[data-testid="wizard-check-workspace_stale"]')).toBeNull();
        expect((body.querySelector('[data-testid="wizard-cli-export-btn"]') as TestDomNode).disabled).toBe(false);

        rev = 2;
        revCb?.();
        expect(body.querySelector('[data-testid="wizard-check-workspace_stale"]')).not.toBeNull();
        expect((body.querySelector('[data-testid="wizard-cli-export-btn"]') as TestDomNode).disabled).toBe(true);
        body.querySelector('[data-testid="wizard-step-2"]')!.click();
        expect((body.querySelector('[data-testid="wizard-sync-btn"]') as TestDomNode).disabled).toBe(true);
        body.querySelector('[data-testid="wizard-step-4"]')!.click();
        expect((body.querySelector('[data-testid="wizard-run-first-btn"]') as TestDomNode).disabled).toBe(true);
        expect((body.querySelector('[data-testid="wizard-export-zip-btn"]') as TestDomNode).disabled).toBe(true);
        wiz.close();
      });
    } finally {
      globalThis.fetch = origFetch;
    }
  });

  it('preserves formatless camelCase fields, rejects malformed/conflicting manifests & bundle mismatch, and syncs keepouts before torque in runCycle', async () => {
    // 1. Formatless camelCase keepoutBoxes / targetLabel / baseTemplateId preserved & parity with bundle
    const formatlessCamel = {
      id: 'camel_workshop',
      name: 'Camel Workshop',
      baseTemplateId: 'template_coffee',
      targetLabel: 'mug',
      tableZ: 0.02,
      objectSizeMm: [70, 70, 95],
      keepoutBoxes: [
        { name: 'fixture_A', min: [0.18, -0.05, 0], max: [0.24, 0.05, 0.09] },
      ],
    };
    const vCamel = validateCustomSandboxAsset(formatlessCamel);
    expect(vCamel.ok).toBe(true);
    if (vCamel.ok) {
      expect(vCamel.asset.baseTemplateId).toBe('template_coffee');
      expect(vCamel.asset.targetLabel).toBe('mug');
      expect(vCamel.asset.tableZ).toBe(0.02);
      expect(vCamel.asset.objectSizeMm).toEqual([70, 70, 95]);
      expect(vCamel.asset.keepoutBoxes).toHaveLength(1);
      expect(vCamel.asset.keepoutBoxes![0].name).toBe('fixture_A');
    }

    // Strict rejection: dual camel+snake, malformed declared fields, duplicate names, thin span, >MAX_KEEPOUT_BOXES
    expect(
      validateCustomSandboxAsset({
        id: 'dual_conflict',
        name: 'Dual',
        targetLabel: 'cup',
        target_label: 'mug',
      }).ok
    ).toBe(false);
    expect(
      armdSceneManifestToCustomAsset({ id: 'bad_lbl', name: 'Bad', target_label: 123 as any }).ok
    ).toBe(false);
    expect(
      armdSceneManifestToCustomAsset({ id: 'bad_tz', name: 'Bad', table_z: 'nope' as any }).ok
    ).toBe(false);
    expect(
      armdSceneManifestToCustomAsset({
        id: 'dup_ko',
        name: 'Dup',
        keepout_boxes: [
          { name: 'wall', min: [0.1, -0.02, 0], max: [0.2, 0.02, 0.1] },
          { name: 'wall', min: [0.25, -0.02, 0], max: [0.35, 0.02, 0.1] },
        ],
      }).ok
    ).toBe(false);
    expect(
      armdSceneManifestToCustomAsset({
        id: 'thin_ko',
        name: 'Thin',
        keepout_boxes: [{ name: 'razor', min: [0.2, 0.0, 0], max: [0.2001, 0.05, 0.1] }],
      }).ok
    ).toBe(false);
    const overLimitBoxes = Array.from({ length: MAX_KEEPOUT_BOXES + 1 }, (_, i) => ({
      name: `box_${i}`,
      min: [0.1, -0.05, 0],
      max: [0.2, 0.05, 0.1],
    }));
    expect(
      armdSceneManifestToCustomAsset({ id: 'too_many', name: 'Many', keepout_boxes: overLimitBoxes }).ok
    ).toBe(false);

    // Bundle format parity + activeScene mismatch rejection
    const bundleAssetDefault = validateCustomSandboxAsset({
      format: 'rebot-playground-bundle/v1',
      scene_id: 'pcb_bundle_cell',
      robot: 'b601dm',
      tool_id: 'default',
      scene_manifest: {
        id: 'pcb_bundle_cell',
        name: 'PCB Bundle Cell',
        default_tool: 'suction',
        keepout_boxes: [{ name: 'guard_b', min: [0.2, -0.03, 0], max: [0.26, 0.03, 0.08] }],
      },
      tool_manifest: { io: [{ name: 'vacuum_valve', direction: 'output', kind: 'bool' }] },
    });
    expect(bundleAssetDefault.ok).toBe(true);
    if (bundleAssetDefault.ok) {
      expect(bundleAssetDefault.asset.toolId).toBe('default');
      expect(bundleAssetDefault.asset.requiredHardwareIo).toBeUndefined();
    }

    const bundleAssetCustom = validateCustomSandboxAsset({
      format: 'rebot-playground-bundle/v1',
      scene_id: 'pcb_bundle_cell',
      robot: 'b601dm',
      tool_id: 'custom_vac_head',
      scene_manifest: {
        id: 'pcb_bundle_cell',
        name: 'PCB Bundle Cell',
        default_tool: 'suction',
        keepout_boxes: [{ name: 'guard_b', min: [0.2, -0.03, 0], max: [0.26, 0.03, 0.08] }],
      },
      tool_manifest: { io: [{ name: 'vacuum_valve', direction: 'output', kind: 'bool' }] },
    });
    expect(bundleAssetCustom.ok).toBe(true);
    if (bundleAssetCustom.ok) {
      expect(bundleAssetCustom.asset.toolId).toBe('custom_vac_head');
      expect(bundleAssetCustom.asset.requiredHardwareIo).toContain('vacuum');
    }

    const origFetch = globalThis.fetch;
    const origWs = (globalThis as any).WebSocket;
    try {
      const adapter = new ArmdLiveAdapter();
      adapter.configureEndpoint('http://127.0.0.1:8080');
      globalThis.fetch = (async (input: RequestInfo | URL) => {
        const u = String(input);
        if (u.endsWith('/api/v1/sandbox/catalog')) {
          return {
            ok: true,
            status: 200,
            json: async () => ({
              mode: 'wasm',
              active_scene: 'scene_a',
              active_tool: 'default',
              active_policy: null,
              scenes: [{ id: 'scene_a', name: 'A', builtin: false }],
              tools: [],
              policies: [],
            }),
          } as Response;
        }
        return {
          ok: true,
          status: 200,
          json: async () => ({
            mode: 'wasm',
            active_scene: 'scene_a',
            active_tool: 'default',
            active_policy: null,
            scene_manifest: { id: 'scene_b', name: 'B' },
          }),
        } as Response;
      }) as typeof fetch;
      const mismatchRes = await fetchAndConvertArmdSceneAsset(adapter);
      expect(mismatchRes.ok).toBe(false);
      if (!mismatchRes.ok) expect(mismatchRes.code).toBe('INVALID_ASSET');

      // inferRequiredHardwareIo consistency across deriveRealArmRequirements, generateSandboxPythonScript, runSandboxBlocksLive
      const pcbTpl = getTemplate('template_pcb')!;
      const pcbDefaultCfg: JobRunConfig = { ...pcbTpl.initialConfig, toolId: 'default' };
      const pcbReq = deriveRealArmRequirements({
        templateId: 'template_pcb',
        config: pcbDefaultCfg,
        blocks: [{ id: 'p1', kind: 'pick' }, { id: 'pl1', kind: 'place', target: 'primary' }],
      });
      expect(pcbReq.requiredHardwareIo).toEqual([]);
      const pcbPy = generateSandboxPythonScript('template_pcb', pcbDefaultCfg);
      expect(pcbPy).toContain('REQUIRED_HARDWARE_IO = []');
      expect(pcbPy).toContain('arm.gripper_open');
      expect(pcbPy).not.toContain('set_tool_io("vacuum"');

      expect(
        inferRequiredHardwareIo({
          toolId: 'custom_suction',
          customAsset: {
            format: 'rebot-sandbox-asset/v1',
            id: 'vac_cell',
            name: 'Vac Cell',
            baseTemplateId: 'template_pcb',
            robot: 'b601dm',
            toolId: 'custom_suction',
            requiredHardwareIo: ['vacuum_valve'],
          },
        })
      ).toContain('vacuum');
      const liveIoGateRes = await adapter.runSandboxBlocksLive(
        [{ id: 'p1', kind: 'pick' }],
        { ...pcbDefaultCfg, toolId: 'custom_suction', requiredHardwareIo: ['vacuum_valve'] }
      );
      expect(liveIoGateRes.success).toBe(false);
      expect(liveIoGateRes.code).toBe('INVALID_COMMAND');

      // ArmdLiveAdapter.runCycle installs keepouts BEFORE /api/v1/torque & aborts with KEEPOUT_SYNC_FAILED before torque
      const wsPaths: string[] = [];
      let failKeepoutAck = true;
      class KeepoutOrderWs {
        static OPEN = 1;
        readyState = 1;
        onopen: (() => void) | null = null;
        onmessage: ((e: { data: string }) => void) | null = null;
        onerror: (() => void) | null = null;
        onclose: (() => void) | null = null;
        constructor() {
          setTimeout(() => this.onopen?.(), 0);
        }
        send(raw: string) {
          const msg = JSON.parse(raw);
          if (msg.type === 'acquire_lease') {
            setTimeout(
              () =>
                this.onmessage?.({
                  data: JSON.stringify({
                    type: 'lease_granted',
                    seq: msg.seq,
                    generation: 2,
                    client_id: msg.client_id,
                  }),
                }),
              0
            );
          } else if (msg.type === 'command') {
            wsPaths.push(msg.path);
            setTimeout(() => {
              if (msg.path === '/api/v1/workspace/keepout' && failKeepoutAck) {
                this.onmessage?.({
                  data: JSON.stringify({
                    type: 'command_ack',
                    request_id: msg.request_id,
                    ok: false,
                    error: 'keepout capacity exceeded',
                  }),
                });
                return;
              }
              this.onmessage?.({
                data: JSON.stringify({
                  type: 'command_ack',
                  request_id: msg.request_id,
                  ok: true,
                }),
              });
            }, 0);
          }
        }
        close() {
          this.readyState = 3;
        }
      }
      (globalThis as any).WebSocket = KeepoutOrderWs;
      globalThis.fetch = (async (url: RequestInfo | URL) => {
        const u = String(url);
        if (u.includes('/api/v1/sandbox/state')) {
          return {
            ok: true,
            status: 200,
            json: async () => ({
              mode: 'sim',
              active_scene: 'custom_cell',
              active_tool: 'default',
              epoch_id: 1,
              positions: [0, 0, 0, 0, 0, 0, 0],
            }),
          } as Response;
        }
        if (u.includes('/api/v1/observation/schema')) {
          return { ok: true, status: 200, json: async () => ({ robot: 'b601dm', dof: 7 }) } as Response;
        }
        if (u.includes('/api/v1/observation')) {
          return {
            ok: true,
            status: 200,
            json: async () => ({
              epoch_id: 1,
              safety_state: 'idle',
              positions: [0, 0, 0, 0, 0, 0, 0],
              io: { fixture_test_pass: true },
            }),
          } as Response;
        }
        if (u.includes('/api/v1/workspace/keepout')) {
          return { ok: true, status: 200, json: async () => ({ boxes: [], revision: 1 }) } as Response;
        }
        return { ok: true, status: 200, json: async () => ({ ok: true }) } as Response;
      }) as typeof fetch;

      const liveAdapter = new ArmdLiveAdapter();
      liveAdapter.configureEndpoint('http://127.0.0.1:8080');
      await liveAdapter.loadBundle(
        {
          format: 'rebot-playground-bundle/v1',
          bundle_id: 'b_ko',
          robot: 'b601dm',
          scene_id: 'custom_cell',
          tool_id: 'default',
          mjcf_xml: '<mujoco/>',
          scene_manifest: {
            keepout_boxes: [{ name: 'wall_a', min: [0.2, -0.02, 0], max: [0.3, 0.02, 0.1] }],
          },
          tool_manifest: {},
        },
        42,
        { skipRemoteActivate: true }
      );
      await liveAdapter.setConfig({ ...pcbDefaultCfg, programId: 'level3_pcb', keepoutActive: true });

      const failedSyncRun = await liveAdapter.runCycle();
      expect(failedSyncRun.success).toBe(false);
      expect(failedSyncRun.code).toBe('KEEPOUT_SYNC_FAILED');
      expect(wsPaths).toEqual(['/api/v1/workspace/keepout', '/api/v1/motion/stop']);
      expect(wsPaths).not.toContain('/api/v1/torque');

      wsPaths.length = 0;
      failKeepoutAck = false;
      const okSyncRun = await liveAdapter.runCycle();
      expect(okSyncRun.success).toBe(true);
      expect(wsPaths[0]).toBe('/api/v1/workspace/keepout');
      expect(wsPaths[1]).toBe('/api/v1/torque');
      expect(wsPaths[2]).toBe('/api/v1/motion/home');
      await liveAdapter.destroy();
    } finally {
      (globalThis as any).WebSocket = origWs;
      globalThis.fetch = origFetch;
    }
  });

  it('resets wizard sync/vision/safety state on endpoint change and aborts+stops running cycle on stale revision', async () => {
    await withTestDom(async ({ body }) => {
      const tpl = getTemplate('template_coffee')!;
      let currentEndpoint = 'http://192.168.42.1:8765/';
      let rev = 1;
      let revCb: (() => void) | null = null;
      let stopCalled = 0;
      let capturedSignal: AbortSignal | undefined;
      let resolveRun!: (r: any) => void;

      const adapter = {
        configureEndpoint: (url: string) => {
          currentEndpoint = url.endsWith('/') ? url : `${url}/`;
        },
        getApiBaseUrl: () => currentEndpoint,
        probeDevice: async (): Promise<ArmdProbeResult> => ({
          reachable: true,
          apiBaseUrl: currentEndpoint,
          robot: 'b601dm',
          dof: 7,
          capabilities: { poses: true, place: true, grasp: true, keepout: true },
          safety: { physical_estop: true },
          poses: [{ name: 'pick_target' }, { name: 'scan' }, { name: 'primary' }],
          keepoutCount: 0,
          observation: { safety_state: 'idle' },
        }),
        setKeepout: async () => ({ ok: true }),
        setCollisionGuard: async () => ({ ok: true }),
        runSandboxBlocksLive: (_b: any, _c: any, opts: any) => {
          capturedSignal = opts?.signal;
          return new Promise((res) => {
            resolveRun = res;
          });
        },
        stop: async () => {
          stopCalled += 1;
        },
        emergencyStop: async () => {},
        releaseLease: async () => {},
        destroy: async () => {},
      } as unknown as ArmdLiveAdapter;

      const wiz = openRealArmWizardModal({
        templateId: 'template_coffee',
        config: { ...tpl.initialConfig, toolId: 'default', keepoutActive: true },
        scene: { dividerHeightMm: 50, aoiColumnEnabled: false, shuttleMode: 'off', jitterMm: 0, ngRatePct: 0 },
        blocks: [{ id: 'p1', kind: 'pick' }, { id: 'pl1', kind: 'place', target: 'primary' }],
        sandboxPassed: true,
        workspaceRevision: 1,
        getCurrentWorkspaceRevision: () => rev,
        registerRevisionInvalidator: (fn) => {
          revCb = fn;
          return () => {
            revCb = null;
          };
        },
        createAdapter: () => adapter,
        onExportZip: () => {},
      });

      const modal = body.querySelector('[data-testid="real-arm-wizard-modal"]')!;
      modal.querySelector('[data-testid="wizard-probe-btn"]')!.click();
      await new Promise((r) => setTimeout(r, 15));
      modal.querySelector('[data-testid="wizard-step-2"]')!.click();
      modal.querySelector('[data-testid="wizard-sync-btn"]')!.click();
      await new Promise((r) => setTimeout(r, 15));
      expect(modal.querySelector('[data-testid="wizard-sync-done"]')).not.toBeNull();

      // Edit endpoint URL -> clears probe, syncDone, and safetyAck
      modal.querySelector('[data-testid="wizard-step-1"]')!.click();
      const urlInput = modal.querySelector('[data-testid="wizard-armd-url"]') as TestDomNode;
      urlInput.value = 'http://192.168.42.99:8080';
      urlInput.dispatchEvent({ type: 'input' });
      modal.querySelector('[data-testid="wizard-step-2"]')!.click();
      expect(modal.querySelector('[data-testid="wizard-sync-done"]')).toBeNull();

      // Re-probe + re-sync + ack + start first cycle -> stale revision aborts signal & calls adapter.stop()
      modal.querySelector('[data-testid="wizard-step-1"]')!.click();
      modal.querySelector('[data-testid="wizard-probe-btn"]')!.click();
      await new Promise((r) => setTimeout(r, 15));
      modal.querySelector('[data-testid="wizard-step-2"]')!.click();
      modal.querySelector('[data-testid="wizard-sync-btn"]')!.click();
      await new Promise((r) => setTimeout(r, 15));
      modal.querySelector('[data-testid="wizard-step-4"]')!.click();
      const ack = modal.querySelector('[data-testid="wizard-safety-ack"]')!;
      ack.checked = true;
      ack.dispatchEvent({ type: 'change' });
      modal.querySelector('[data-testid="wizard-run-first-btn"]')!.click();
      await new Promise((r) => setTimeout(r, 10));
      expect(capturedSignal?.aborted).toBe(false);

      rev = 2;
      revCb?.();
      expect(capturedSignal?.aborted).toBe(true);
      expect(stopCalled).toBe(1);

      resolveRun({
        success: false,
        code: 'CANCELLED',
        cycleTimeS: 0,
        simTimeS: 0,
        stagesCompleted: {},
        collisionOccurred: false,
        torqueHoldOccurred: false,
        finalIo: {},
      });
      await new Promise((r) => setTimeout(r, 10));
      wiz.close();

      // openCustomAssetImportModal forwards expectedRevision and aborts remote load on workspace change
      let appliedRev: number | undefined;
      let currentModalRev = 7;
      let onApplyCalls = 0;
      const origFetch = globalThis.fetch;
      try {
        globalThis.fetch = (async (url: RequestInfo | URL) => {
          const u = String(url);
          if (u.endsWith('/api/v1/sandbox/catalog')) {
            return {
              ok: true,
              status: 200,
              json: async () => ({ mode: 'none', active_scene: 'a', active_tool: 'default', active_policy: null, scenes: [], tools: [], policies: [] }),
            } as Response;
          }
          currentModalRev = 8;
          return {
            ok: true,
            status: 200,
            json: async () => ({
              mode: 'wasm',
              active_scene: 'a',
              active_tool: 'default',
              active_policy: null,
              scene_manifest: { id: 'a', name: 'Scene A' },
            }),
          } as Response;
        }) as typeof fetch;

        const impModal = openCustomAssetImportModal({
          defaultArmdUrl: 'http://127.0.0.1:8080',
          getCurrentWorkspaceRevision: () => currentModalRev,
          onApply: (_asset, expRev) => {
            onApplyCalls += 1;
            appliedRev = expRev;
          },
        });
        body.querySelector('[data-testid="import-asset-tab-armd"]')!.click();
        body.querySelector('[data-testid="import-armd-active-btn"]')!.click();
        await new Promise((r) => setTimeout(r, 15));
        expect(onApplyCalls).toBe(0);
        expect(body.querySelector('[data-testid="import-asset-error"]')!.hidden).toBe(false);

        body.querySelector('[data-testid="import-asset-tab-local"]')!.click();
        body.querySelector('[data-testid="import-asset-sample-btn"]')!.click();
        body.querySelector('[data-testid="import-asset-apply-btn"]')!.click();
        await new Promise((r) => setTimeout(r, 15));
        expect(onApplyCalls).toBe(1);
        expect(appliedRev).toBe(8);
        impModal.close();
      } finally {
        globalThis.fetch = origFetch;
      }
    });
  });

  describe('Codex Remediation Regressions (Part 2)', () => {
    function makeMockArmdWs(opts?: {
      onCommand?: (msg: { path: string; body: any }) => void;
      onAcquire?: () => void;
      onRelease?: () => void;
    }) {
      return class MockArmdWs {
        public static OPEN = 1;
        public static CLOSED = 3;
        public readyState = 1;
        public onopen: any = null;
        public onmessage: any = null;
        public onclose: any = null;
        public onerror: any = null;
        private nextActId = 10;
        constructor(_url: string) {
          setTimeout(() => {
            this.onopen?.({});
            this.emit({ type: 'epoch_sync', epoch_id: 1 });
          }, 0);
        }
        private emit(obj: any) {
          this.onmessage?.({ data: JSON.stringify(obj) });
        }
        send(raw: string) {
          const msg = JSON.parse(raw);
          if (msg.type === 'acquire_lease') {
            opts?.onAcquire?.();
            setTimeout(
              () =>
                this.emit({
                  type: 'lease_granted',
                  seq: msg.seq,
                  generation: 1,
                  client_id: msg.client_id,
                }),
              0
            );
            return;
          }
          if (msg.type === 'release_lease') {
            opts?.onRelease?.();
            setTimeout(() => this.emit({ type: 'lease_released', ok: true }), 0);
            return;
          }
          if (msg.type === 'command') {
            opts?.onCommand?.({ path: msg.path, body: msg.body });
            if (typeof msg.path === 'string' && msg.path.startsWith('/api/v1/action/')) {
              const actId = ++this.nextActId;
              setTimeout(() => {
                this.emit({
                  type: 'command_ack',
                  request_id: msg.request_id,
                  ok: true,
                  action_id: actId,
                });
                setTimeout(() => {
                  this.emit({
                    positions: [0, 0, 0, 0, 0, 0, 0],
                    action: {
                      id: actId,
                      kind: msg.path.split('/').pop(),
                      state: 'done',
                      holding: true,
                    },
                  });
                }, 1);
              }, 0);
            } else {
              setTimeout(
                () => this.emit({ type: 'command_ack', request_id: msg.request_id, ok: true }),
                0
              );
            }
          }
        }
        close() {
          this.readyState = 3;
          this.onclose?.();
        }
      };
    }

    it('Blocker #1: aborts mid-flight during dry-run grasp fetch with CANCELLED and zero physical grasp/motion dispatches', async () => {
      const origWs = globalThis.WebSocket;
      const origFetch = globalThis.fetch;
      const wsCmds: Array<{ path: string; body: any }> = [];
      let resolveDryRun!: (res: Response) => void;
      const dryRunPromise = new Promise<Response>((r) => {
        resolveDryRun = r;
      });
      let releaseCount = 0;

      try {
        (globalThis as any).WebSocket = makeMockArmdWs({
          onCommand: (cmd) => wsCmds.push(cmd),
          onRelease: () => {
            releaseCount += 1;
          },
        });
        globalThis.fetch = (async (url: RequestInfo | URL) => {
          const u = String(url);
          if (u.includes('/api/v1/detection/trigger')) {
            return {
              ok: true,
              status: 200,
              json: async () => ({
                frame_id: 7,
                detections: [{ label: 'cup', score: 0.94, box_norm: [0.4, 0.4, 0.6, 0.6] }],
              }),
            } as Response;
          }
          if (u.includes('/api/v1/action/grasp')) {
            return await dryRunPromise;
          }
          if (u.includes('/api/v1/sandbox/state') || u.includes('/api/v1/observation')) {
            return { ok: true, status: 200, json: async () => ({ epoch_id: 1, positions: [0, 0, 0, 0, 0, 0, 0] }) } as Response;
          }
          if (u.includes('/api/v1/workspace/keepout')) {
            return { ok: true, status: 200, json: async () => ({ boxes: [], revision: 1 }) } as Response;
          }
          return { ok: true, status: 200, json: async () => ({}) } as Response;
        }) as typeof fetch;

        const adapter = new ArmdLiveAdapter();
        adapter.configureEndpoint('http://127.0.0.1:8080');
        const ctl = new AbortController();
        const runPromise = adapter.runSandboxBlocksLive(
          [
            { id: 'd1', kind: 'detect', vision: 'yolo', targetLabel: 'cup' },
            { id: 'p1', kind: 'pick' },
            { id: 'pl1', kind: 'place', target: 'primary' },
          ],
          { ...getTemplate('template_coffee')!.initialConfig, toolId: 'default', keepoutActive: false },
          { signal: ctl.signal }
        );

        await new Promise((r) => setTimeout(r, 40));
        expect(wsCmds.map((c) => c.path)).toEqual([
          '/api/v1/torque',
          '/api/v1/motion/home',
          '/api/v1/action/move_to_pose',
        ]);

        ctl.abort();
        resolveDryRun({
          ok: true,
          status: 200,
          json: async () => ({ reachable: true }),
        } as Response);

        const res = await runPromise;
        expect(res.success).toBe(false);
        expect(res.code).toBe('CANCELLED');
        expect(wsCmds.map((c) => c.path)).not.toContain('/api/v1/action/grasp');
        expect(wsCmds.map((c) => c.path)).not.toContain('/api/v1/action/place');
        expect(releaseCount).toBeGreaterThanOrEqual(1);
        await adapter.destroy();
      } finally {
        (globalThis as any).WebSocket = origWs;
        globalThis.fetch = origFetch;
      }
    });

    it('Blocker #2: disables Step 3 pose preview until Step 2 profile sync completes and ignores premature clicks', async () => {
      await withTestDom(async ({ body }) => {
        const tpl = getTemplate('template_coffee')!;
        let moveCalls = 0;
        const fakeAdapter = {
          getApiBaseUrl: () => 'http://192.168.42.1:8765/',
          configureEndpoint: () => {},
          probeDevice: async () => ({
            reachable: true,
            apiBaseUrl: 'http://192.168.42.1:8765/',
            capabilities: { poses: true, place: true, grasp: true, keepout: true },
            safety: { limits: { action_speed_max: 0.3 }, hardware: { physical_estop: false } },
            poses: [{ name: 'scan' }, { name: 'primary' }],
            keepoutCount: 0,
            robot: 'b601dm' as const,
            mixedContentBlocked: false,
            requiresSpeedAck: false,
            activeFault: null,
            leaseOwner: null,
          }),
          listPoses: async () => [{ name: 'scan' }, { name: 'primary' }],
          setKeepout: async () => ({}),
          setCollisionGuard: async () => ({}),
          moveToPose: async () => {
            moveCalls += 1;
            return {};
          },
          savePose: async () => ({}),
          triggerDetection: async () => ({ ok: true, detections: [], allLabels: [] }),
          runSandboxBlocksLive: async () => ({} as any),
          preemptLease: async () => ({ ok: true, generation: 1 }),
          emergencyStop: async () => {},
          releaseLease: async () => {},
          destroy: async () => {},
        } as unknown as ArmdLiveAdapter;

        const wizard = openRealArmWizardModal({
          templateId: 'template_coffee',
          config: { ...tpl.initialConfig, toolId: 'default' },
          blocks: [
            { id: 'd1', kind: 'detect', vision: 'yolo', targetLabel: 'cup' },
            { id: 'p1', kind: 'pick' },
            { id: 'pl1', kind: 'place', target: 'primary' },
          ],
          sandboxPassed: true,
          createAdapter: () => fakeAdapter,
          onExportZip: () => {},
        });

        const modal = body.querySelector('[data-testid="real-arm-wizard-modal"]')!;
        modal.querySelector('[data-testid="wizard-probe-btn"]')!.click();
        await new Promise((r) => setTimeout(r, 15));

        // Skip Step 2 -> go straight to Step 3: previewBtn must be disabled and ignore click
        modal.querySelector('[data-testid="wizard-step-3"]')!.click();
        const previewLocked = modal.querySelector('[data-testid="wizard-pose-move-scan"]')!;
        expect(previewLocked.disabled).toBe(true);
        previewLocked.click();
        await new Promise((r) => setTimeout(r, 15));
        expect(moveCalls).toBe(0);

        // Complete Step 2 sync -> Step 3 previewBtn unlocks and calls moveToPose
        modal.querySelector('[data-testid="wizard-step-2"]')!.click();
        modal.querySelector('[data-testid="wizard-sync-btn"]')!.click();
        await new Promise((r) => setTimeout(r, 15));

        modal.querySelector('[data-testid="wizard-step-3"]')!.click();
        const previewReady = modal.querySelector('[data-testid="wizard-pose-move-scan"]')!;
        expect(previewReady.disabled).toBe(false);
        previewReady.click();
        await new Promise((r) => setTimeout(r, 15));
        expect(moveCalls).toBe(1);
        wizard.close();
      });
    });

    it('Blocker #3 + Medium #15: syncs dividerHeightMm=110 (max_m[2]=0.115) in runCycle/runSandboxBlocksLive and enforces 16-box cap in deploy profile', async () => {
      const origWs = globalThis.WebSocket;
      const origFetch = globalThis.fetch;
      const sentCmds: Array<{ path: string; body: any }> = [];

      try {
        (globalThis as any).WebSocket = makeMockArmdWs({
          onCommand: (cmd) => sentCmds.push(cmd),
        });
        globalThis.fetch = (async (url: RequestInfo | URL) => {
          const u = String(url);
          if (u.includes('/api/v1/sandbox/state') || u.includes('/api/v1/observation')) {
            return { ok: true, status: 200, json: async () => ({ mode: 'sim', epoch_id: 1, positions: [0, 0, 0, 0, 0, 0, 0] }) } as Response;
          }
          if (u.includes('/api/v1/workspace/keepout')) {
            return { ok: true, status: 200, json: async () => ({ boxes: [], revision: 1 }) } as Response;
          }
          return { ok: true, status: 200, json: async () => ({}) } as Response;
        }) as typeof fetch;

        const adapter = new ArmdLiveAdapter();
        adapter.configureEndpoint('http://127.0.0.1:8080');
        const cfg: JobRunConfig = {
          ...getTemplate('template_coffee')!.initialConfig,
          toolId: 'default',
          keepoutActive: true,
          sandboxScene: {
            dividerHeightMm: 110,
            aoiColumnEnabled: false,
            shuttleMode: 'off',
            jitterMm: 0,
            ngRatePct: 0,
          },
        };
        await adapter.setConfig(cfg);

        // 1. runCycle syncs divider_wall with max_m[2] === 0.115 before torque
        const cyc = await adapter.runCycle();
        expect(cyc.success).toBe(true);
        const keepoutCmd1 = sentCmds.find((c) => c.path === '/api/v1/workspace/keepout')!;
        expect(sentCmds[0].path).toBe('/api/v1/workspace/keepout');
        expect(sentCmds[1].path).toBe('/api/v1/torque');
        const wall1 = keepoutCmd1.body.boxes.find((b: any) => b.name === 'divider_wall');
        expect(wall1?.max_m?.[2]).toBeCloseTo(0.115, 6);

        // 2. runSandboxBlocksLive fallback syncs divider_wall with max_m[2] === 0.115 before torque
        sentCmds.length = 0;
        const blkRes = await adapter.runSandboxBlocksLive(
          [
            { id: 'd1', kind: 'detect', vision: 'fixed' },
            { id: 'p1', kind: 'pick' },
            { id: 'pl1', kind: 'place', target: 'primary' },
          ],
          cfg
        );
        expect(blkRes.success).toBe(true);
        expect(sentCmds[0].path).toBe('/api/v1/workspace/keepout');
        expect(sentCmds[1].path).toBe('/api/v1/torque');
        const wall2 = sentCmds[0].body.boxes.find((b: any) => b.name === 'divider_wall');
        expect(wall2?.max_m?.[2]).toBeCloseTo(0.115, 6);
        await adapter.destroy();
      } finally {
        (globalThis as any).WebSocket = origWs;
        globalThis.fetch = origFetch;
      }

      // Medium #15: buildDeployProfileJson rejects 17 distinct boxes and allows 16 when overriding template box
      const coffeeTpl = getTemplate('template_coffee')!;
      const fifteenNewBoxes = Array.from({ length: 15 }, (_, i) => ({
        name: `extra_${i}`,
        min: [0.18 + i * 0.004, -0.04, 0] as [number, number, number],
        max: [0.19 + i * 0.004, 0.04, 0.05] as [number, number, number],
      }));
      expect(() =>
        buildDeployProfileJson(
          {
            ...coffeeTpl.initialConfig,
            keepoutActive: true,
            sandboxScene: { dividerHeightMm: 110, aoiColumnEnabled: false, shuttleMode: 'off', jitterMm: 0, ngRatePct: 0 },
            customKeepoutBoxes: fifteenNewBoxes,
          },
          coffeeTpl
        )
      ).toThrow(/exceeds maximum of 16/);

      const sixteenWithOverride = buildDeployProfileJson(
        {
          ...coffeeTpl.initialConfig,
          keepoutActive: true,
          sandboxScene: { dividerHeightMm: 110, aoiColumnEnabled: false, shuttleMode: 'off', jitterMm: 0, ngRatePct: 0 },
          customKeepoutBoxes: [
            { name: 'espresso_column', min: [0.37, 0.04, 0], max: [0.45, 0.16, 0.22] },
            ...fifteenNewBoxes.slice(0, 14),
          ],
        },
        coffeeTpl
      );
      expect(sixteenWithOverride.keepout_boxes).toHaveLength(16);
    });

    it('High #4: sends bounded approach/descend speed overrides on both dry-run and physical grasp', async () => {
      const origWs = globalThis.WebSocket;
      const origFetch = globalThis.fetch;
      const dryBodies: any[] = [];
      const graspBodies: any[] = [];

      try {
        (globalThis as any).WebSocket = makeMockArmdWs({
          onCommand: (cmd) => {
            if (cmd.path === '/api/v1/action/grasp') graspBodies.push(cmd.body);
          },
        });
        globalThis.fetch = (async (url: RequestInfo | URL, init?: RequestInit) => {
          const u = String(url);
          if (u.includes('/api/v1/detection/trigger')) {
            return {
              ok: true,
              status: 200,
              json: async () => ({
                frame_id: 1,
                detections: [{ label: 'cup', score: 0.95, box_norm: [0.4, 0.4, 0.6, 0.6] }],
              }),
            } as Response;
          }
          if (u.includes('/api/v1/action/grasp')) {
            dryBodies.push(JSON.parse(String(init?.body || '{}')));
            return { ok: true, status: 200, json: async () => ({ reachable: true }) } as Response;
          }
          if (u.includes('/api/v1/sandbox/state') || u.includes('/api/v1/observation')) {
            return { ok: true, status: 200, json: async () => ({ epoch_id: 1, positions: [0, 0, 0, 0, 0, 0, 0] }) } as Response;
          }
          if (u.includes('/api/v1/workspace/keepout')) {
            return { ok: true, status: 200, json: async () => ({ boxes: [], revision: 1 }) } as Response;
          }
          return { ok: true, status: 200, json: async () => ({}) } as Response;
        }) as typeof fetch;

        const adapter = new ArmdLiveAdapter();
        adapter.configureEndpoint('http://127.0.0.1:8080');
        const blocks: SandboxBlock[] = [
          { id: 'd1', kind: 'detect', vision: 'yolo', targetLabel: 'cup' },
          { id: 'p1', kind: 'pick' },
          { id: 'pl1', kind: 'place', target: 'primary' },
        ];

        const resCapped = await adapter.runSandboxBlocksLive(
          blocks,
          { ...getTemplate('template_coffee')!.initialConfig, toolId: 'default', keepoutActive: false, linearSpeedMps: 0.12 }
        );
        expect(resCapped.success).toBe(true);
        expect(dryBodies[0].overrides).toEqual({ approach_speed_mps: 0.04, descend_speed_mps: 0.03 });
        expect(graspBodies[0].overrides).toEqual({ approach_speed_mps: 0.04, descend_speed_mps: 0.03 });

        const resSlow = await adapter.runSandboxBlocksLive(
          blocks,
          { ...getTemplate('template_coffee')!.initialConfig, toolId: 'default', keepoutActive: false, linearSpeedMps: 0.02 }
        );
        expect(resSlow.success).toBe(true);
        expect(dryBodies[1].overrides).toEqual({ approach_speed_mps: 0.02, descend_speed_mps: 0.02 });
        expect(graspBodies[1].overrides).toEqual({ approach_speed_mps: 0.02, descend_speed_mps: 0.02 });
        await adapter.destroy();
      } finally {
        (globalThis as any).WebSocket = origWs;
        globalThis.fetch = origFetch;
      }
    });

    it('High #5: refuses external-IO tools in both runCycle (non-sim mode) and runSandboxBlocksLive before lease/torque/motion', async () => {
      const origWs = globalThis.WebSocket;
      const origFetch = globalThis.fetch;
      let wsOpened = 0;

      class GuardedWs {
        public static OPEN = 1;
        public static CLOSED = 3;
        public readyState = 1;
        public onopen: any = null;
        public onmessage: any = null;
        public onclose: any = null;
        public onerror: any = null;
        constructor(_url: string) {
          wsOpened += 1;
          setTimeout(() => this.onopen?.({}), 0);
        }
        send() {}
        close() {
          this.readyState = 3;
        }
      }

      try {
        (globalThis as any).WebSocket = GuardedWs;
        globalThis.fetch = (async (url: RequestInfo | URL) => {
          const u = String(url);
          if (u.includes('/api/v1/sandbox/state')) {
            return { ok: true, status: 200, json: async () => ({ mode: 'none', epoch_id: 1, positions: [0, 0, 0, 0, 0, 0, 0] }) } as Response;
          }
          if (u.includes('/api/v1/workspace/keepout')) {
            return { ok: true, status: 200, json: async () => ({ boxes: [], revision: 1 }) } as Response;
          }
          return { ok: true, status: 200, json: async () => ({}) } as Response;
        }) as typeof fetch;

        const adapter = new ArmdLiveAdapter();
        adapter.configureEndpoint('http://127.0.0.1:8080');
        const baseCfg = { ...getTemplate('template_pcb')!.initialConfig, programId: 'template_pcb' };

        await adapter.setConfig({ ...baseCfg, toolId: 'suction' });
        const r1 = await adapter.runCycle();
        expect(r1.success).toBe(false);
        expect(r1.code).toBe('INVALID_COMMAND');

        await adapter.setConfig({ ...baseCfg, toolId: 'custom_head', requiredHardwareIo: ['vacuum_valve'] });
        const r2 = await adapter.runCycle();
        expect(r2.success).toBe(false);
        expect(r2.code).toBe('INVALID_COMMAND');

        const r3 = await adapter.runSandboxBlocksLive(
          [{ id: 'd1', kind: 'detect', vision: 'fixed' }, { id: 'p1', kind: 'pick' }],
          { ...baseCfg, toolId: 'custom_head', requiredHardwareIo: ['vacuum_valve'] }
        );
        expect(r3.success).toBe(false);
        expect(r3.code).toBe('INVALID_COMMAND');
        expect(wsOpened).toBe(0);
        await adapter.destroy();
      } finally {
        (globalThis as any).WebSocket = origWs;
        globalThis.fetch = origFetch;
      }
    });

    it('High #6: fetchAndConvertArmdSceneAsset /bundle parity propagates bundle.toolManifest.io matching local bundle validation', async () => {
      const localBundle = {
        format: 'rebot-playground-bundle/v1',
        bundle_id: 'neutral_vac_bundle',
        robot: 'b601dm',
        tool_id: 'custom_head',
        scene_manifest: { id: 'neutral_cell', name: 'Neutral Vac Cell', robots: ['b601dm'] },
        tool_manifest: { id: 'custom_head', io: [{ name: 'vacuum_valve', direction: 'output' }] },
      };
      const localConv = validateCustomSandboxAsset(localBundle);
      expect(localConv.ok).toBe(true);
      if (!localConv.ok) return;

      const remoteConv = await fetchAndConvertArmdSceneAsset({
        getApiBaseUrl: () => 'http://192.168.42.1:8080/',
        fetchSandboxCatalog: async () => ({
          reachable: true,
          apiBaseUrl: 'http://192.168.42.1:8080/',
          mode: 'wasm',
          activeScene: 'neutral_cell',
          activeTool: 'custom_head',
          activePolicy: null,
          wasmRuntimeReady: true,
          scenes: [],
          tools: [],
          policies: [],
        }),
        fetchSandboxScene: async () => ({ ok: false, apiBaseUrl: 'http://192.168.42.1:8080/' }),
        fetchSandboxBundle: async () => ({
          ok: true,
          apiBaseUrl: 'http://192.168.42.1:8080/',
          mode: 'wasm',
          activeScene: 'neutral_cell',
          activeTool: 'custom_head',
          activePolicy: null,
          composedXml: '<mujoco><worldbody/></mujoco>',
          sceneManifest: localBundle.scene_manifest,
          toolManifest: localBundle.tool_manifest,
        }),
      });
      expect(remoteConv.ok).toBe(true);
      if (remoteConv.ok) {
        expect(remoteConv.asset.requiredHardwareIo).toEqual(localConv.asset.requiredHardwareIo);
        expect(remoteConv.asset.requiredHardwareIo).toEqual(['vacuum']);
      }
    });

    it('High #7: ignores stale delayed Step 3 triggerDetection responses after endpoint switch or label change', async () => {
      await withTestDom(async ({ body }) => {
        const tpl = getTemplate('template_coffee')!;
        let endpoint = 'http://192.168.42.1:8080/';
        let resolveDet1!: (r: ArmdDetectionResult) => void;
        let resolveDet2!: (r: ArmdDetectionResult) => void;
        let detCall = 0;

        const adapter = {
          getApiBaseUrl: () => endpoint,
          configureEndpoint: (url: string) => {
            endpoint = url.endsWith('/') ? url : `${url}/`;
          },
          probeDevice: async () => ({
            reachable: true,
            apiBaseUrl: endpoint,
            capabilities: { poses: true, place: true, grasp: true, keepout: true },
            safety: { limits: { action_speed_max: 0.3 }, hardware: { physical_estop: false } },
            poses: [{ name: 'scan' }, { name: 'primary' }],
            keepoutCount: 0,
            robot: 'b601dm' as const,
            mixedContentBlocked: false,
            requiresSpeedAck: false,
            activeFault: null,
            leaseOwner: null,
          }),
          listPoses: async () => [{ name: 'scan' }, { name: 'primary' }],
          setKeepout: async () => ({}),
          setCollisionGuard: async () => ({}),
          triggerDetection: async () => {
            detCall += 1;
            if (detCall === 1) {
              return await new Promise<ArmdDetectionResult>((r) => { resolveDet1 = r; });
            }
            return await new Promise<ArmdDetectionResult>((r) => { resolveDet2 = r; });
          },
          runSandboxBlocksLive: async () => ({} as any),
          emergencyStop: async () => {},
          releaseLease: async () => {},
          destroy: async () => {},
        } as unknown as ArmdLiveAdapter;

        const wizard = openRealArmWizardModal({
          templateId: 'template_coffee',
          config: { ...tpl.initialConfig, toolId: 'default' },
          blocks: [
            { id: 'd1', kind: 'detect', vision: 'yolo', targetLabel: 'cup' },
            { id: 'p1', kind: 'pick' },
            { id: 'pl1', kind: 'place', target: 'primary' },
          ],
          sandboxPassed: true,
          createAdapter: () => adapter,
          onExportZip: () => {},
        });

        const modal = body.querySelector('[data-testid="real-arm-wizard-modal"]')!;
        modal.querySelector('[data-testid="wizard-probe-btn"]')!.click();
        await new Promise((r) => setTimeout(r, 10));

        // 1. Endpoint A detection in flight -> switch to endpoint B and probe B
        modal.querySelector('[data-testid="wizard-step-3"]')!.click();
        modal.querySelector('[data-testid="wizard-test-vision-btn"]')!.click();
        modal.querySelector('[data-testid="wizard-step-1"]')!.click();
        const urlInput = modal.querySelector('[data-testid="wizard-armd-url"]')!;
        urlInput.value = 'http://192.168.42.2:8080';
        urlInput.dispatchEvent({ type: 'input' });
        modal.querySelector('[data-testid="wizard-probe-btn"]')!.click();
        await new Promise((r) => setTimeout(r, 10));

        resolveDet1({ ok: true, detections: [{ label: 'cup', score: 0.9, box_norm: [0.2, 0.2, 0.4, 0.4] }], allLabels: ['cup'] });
        await new Promise((r) => setTimeout(r, 15));
        modal.querySelector('[data-testid="wizard-step-3"]')!.click();
        expect(modal.querySelector('[data-testid="wizard-vision-result"]')).toBeNull();

        // 2. Label 'cup' detection in flight -> change label to 'mug'
        modal.querySelector('[data-testid="wizard-test-vision-btn"]')!.click();
        const labelInput = modal.querySelector('[data-testid="wizard-vision-label-input"]')!;
        labelInput.value = 'mug';
        labelInput.dispatchEvent({ type: 'change' });
        resolveDet2({ ok: true, detections: [{ label: 'cup', score: 0.9, box_norm: [0.2, 0.2, 0.4, 0.4] }], allLabels: ['cup'] });
        await new Promise((r) => setTimeout(r, 15));
        expect(modal.querySelector('[data-testid="wizard-vision-result"]')).toBeNull();
        wizard.close();
      });
    });

    it('High #8: loadBundle with skipRemoteActivate verifies sandbox/state in runCycle (PLAN_STALE on mismatch, succeeds on match)', async () => {
      const origWs = globalThis.WebSocket;
      const origFetch = globalThis.fetch;
      let remoteActiveScene = 'other_scene';
      let wsLeaseCalls = 0;

      try {
        (globalThis as any).WebSocket = makeMockArmdWs({
          onAcquire: () => {
            wsLeaseCalls += 1;
          },
        });
        globalThis.fetch = (async (url: RequestInfo | URL) => {
          const u = String(url);
          if (u.includes('/api/v1/sandbox/state')) {
            return {
              ok: true,
              status: 200,
              json: async () => ({
                mode: 'armd',
                active_scene: remoteActiveScene,
                active_tool: 'default',
                epoch_id: 1,
                positions: [0, 0, 0, 0, 0, 0, 0],
              }),
            } as Response;
          }
          return { ok: true, status: 200, json: async () => ({ epoch_id: 1, positions: [0, 0, 0, 0, 0, 0, 0] }) } as Response;
        }) as typeof fetch;

        const adapter = new ArmdLiveAdapter();
        adapter.configureEndpoint('http://127.0.0.1:8080');
        await adapter.loadBundle(
          {
            format: 'rebot-playground-bundle/v1',
            bundle_id: 'b_stale',
            robot: 'b601dm',
            scene_id: 'template_coffee',
            tool_id: 'default',
            mjcf_xml: '<mujoco/>',
            scene_manifest: {},
            tool_manifest: {},
          },
          42,
          { skipRemoteActivate: true }
        );
        await adapter.setConfig({
          ...getTemplate('template_coffee')!.initialConfig,
          toolId: 'default',
          keepoutActive: false,
        });

        const staleRes = await adapter.runCycle();
        expect(staleRes.success).toBe(false);
        expect(staleRes.code).toBe('PLAN_STALE');
        expect(wsLeaseCalls).toBe(0);

        remoteActiveScene = 'template_coffee';
        const okRes = await adapter.runCycle();
        expect(okRes.success).toBe(true);
        expect(wsLeaseCalls).toBe(1);
        await adapter.destroy();
      } finally {
        (globalThis as any).WebSocket = origWs;
        globalThis.fetch = origFetch;
      }
    });

    it('Medium #14 + #16: maintains table_z_m validation parity and isolates taughtPoses from deploy profile mutation', () => {
      const canonicalValid = validateCustomSandboxAsset({
        format: 'rebot-sandbox-asset/v1',
        id: 'tbl_canonical',
        name: 'Table Canonical',
        baseTemplateId: 'template_pcb',
        robot: 'b601dm',
        table_z_m: 0.03,
      });
      const manifestValid = validateCustomSandboxAsset({
        id: 'tbl_manifest',
        name: 'Table Manifest',
        robots: ['b601dm'],
        table_z_m: 0.03,
      });
      const bundleValid = validateCustomSandboxAsset({
        format: 'rebot-playground-bundle/v1',
        robot: 'b601dm',
        scene_manifest: { id: 'tbl_bundle', name: 'Table Bundle', table_z_m: 0.03 },
      });
      expect(canonicalValid.ok && canonicalValid.asset.tableZ).toBe(0.03);
      expect(manifestValid.ok && manifestValid.asset.tableZ).toBe(0.03);
      expect(bundleValid.ok && bundleValid.asset.tableZ).toBe(0.03);

      expect(
        validateCustomSandboxAsset({
          format: 'rebot-sandbox-asset/v1',
          id: 'tbl_bad',
          name: 'Bad',
          baseTemplateId: 'template_pcb',
          robot: 'b601dm',
          table_z_m: 0.5,
        }).ok
      ).toBe(false);
      expect(validateCustomSandboxAsset({ id: 'tbl_bad_m', name: 'Bad M', table_z_m: 0.5 }).ok).toBe(false);
      expect(
        validateCustomSandboxAsset({
          format: 'rebot-playground-bundle/v1',
          scene_manifest: { id: 'tbl_bad_b', name: 'Bad B', table_z_m: 0.5 },
        }).ok
      ).toBe(false);

      const tpl = getTemplate('template_coffee')!;
      const taughtPoses = { scan: [0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0] };
      const profile = buildDeployProfileJson({ ...tpl.initialConfig, taughtPoses }, tpl);
      profile.poses.scan[0] = 99;
      expect(taughtPoses.scan[0]).toBe(0.1);
    });

    it('SandboxSceneBar renders concise single-line templates, Agent/armd custom scenes, overflow menu, and add button cleanly', async () => {
      await withTestDom(async ({ body }) => {
        const makeScene = (
          id: string,
          name: string,
          source: 'agent' | 'armd' | 'local',
          robot: 'b601dm' | 'so-arm101' = 'b601dm'
        ): CustomSandboxAssetV1 => ({
          format: 'rebot-sandbox-asset/v1',
          id,
          name,
          baseTemplateId: 'template_coffee',
          robot,
          toolId: robot === 'so-arm101' ? 'default' : 'wide_cup_gripper',
          source,
        });

        // 1. Zero custom scenes: 4 concise templates (full title tooltip) + Add Scene button
        let addClicks = 0;
        let selectedTpl = '';
        const bar0 = buildSandboxSceneBar({
          templates: SANDBOX_TEMPLATES,
          activeTemplateId: 'template_coffee',
          customScenes: [],
          activeCustomSceneId: null,
          overflowOpen: false,
          onSelectTemplate: (tp) => {
            selectedTpl = tp.id;
          },
          onSelectCustomScene: () => {},
          onRemoveCustomScene: () => {},
          onToggleOverflow: () => {},
          onAddScene: () => {
            addClicks += 1;
          },
        });
        body.append(bar0);

        const coffeeCard = bar0.querySelector('[data-testid="template-card-template_coffee"]')!;
        expect(coffeeCard.classList.contains('is-active')).toBe(true);
        expect(coffeeCard.getAttribute('aria-pressed')).toBe('true');
        expect(
          [SANDBOX_TEMPLATES[0].nameZh, SANDBOX_TEMPLATES[0].nameEn].includes(
            coffeeCard.getAttribute('title') || ''
          )
        ).toBe(true);

        bar0.querySelector('[data-testid="template-card-template_pcb"]')!.click();
        expect(selectedTpl).toBe('template_pcb');
        bar0.querySelector('[data-testid="sandbox-add-scene-btn"]')!.click();
        expect(addClicks).toBe(1);
        bar0.remove();

        // 2. 1 Agent + 1 armd scene: active custom scene clears base template is-active; remove does not trigger select
        const agentScene = makeScene('agent_cup_cell', 'Agent Bottle Line', 'agent');
        const armdScene = makeScene('armd_pcb_cell', 'Armd Bench Cell', 'armd', 'so-arm101');
        let selectCalls: string[] = [];
        let removeCalls: string[] = [];
        const bar2 = buildSandboxSceneBar({
          templates: SANDBOX_TEMPLATES,
          activeTemplateId: 'template_coffee',
          customScenes: [agentScene, armdScene],
          activeCustomSceneId: 'agent_cup_cell',
          overflowOpen: false,
          onSelectTemplate: () => {},
          onSelectCustomScene: (id) => selectCalls.push(id),
          onRemoveCustomScene: (id) => removeCalls.push(id),
          onToggleOverflow: () => {},
          onAddScene: () => {},
        });
        body.append(bar2);

        expect(
          bar2.querySelector('[data-testid="template-card-template_coffee"]')!.classList.contains('is-active')
        ).toBe(false);
        expect(
          bar2.querySelector('[data-testid="custom-scene-pill-agent_cup_cell"]')!.classList.contains('is-active')
        ).toBe(true);
        expect(
          bar2.querySelector('[data-testid="custom-scene-source-agent_cup_cell"]')?.children.join('')
        ).toBe('Agent');
        expect(
          bar2.querySelector('[data-testid="custom-scene-source-armd_pcb_cell"]')?.children.join('')
        ).toBe('armd');
        expect(bar2.querySelector('[data-testid="custom-scene-overflow-btn"]')).toBeNull();

        bar2.querySelector('[data-testid="custom-scene-remove-armd_pcb_cell"]')!.click();
        expect(removeCalls).toEqual(['armd_pcb_cell']);
        expect(selectCalls).toEqual([]);
        bar2.remove();

        // 3. 4 custom scenes: promotes active overflow scene inline and renders overflow menu cleanly
        const four = [
          makeScene('s1', 'Scene 1', 'agent'),
          makeScene('s2', 'Scene 2', 'armd'),
          makeScene('s3', 'Scene 3', 'local'),
          makeScene('s4', 'Scene 4', 'agent'),
        ];
        const part = partitionCustomScenes(four, 's4', 2);
        expect(part.visible.map((s) => s.id)).toEqual(['s1', 's4']);
        expect(part.overflow.map((s) => s.id)).toEqual(['s2', 's3']);

        selectCalls = [];
        removeCalls = [];
        let toggleState: boolean | null = null;
        const bar4 = buildSandboxSceneBar({
          templates: SANDBOX_TEMPLATES,
          activeTemplateId: 'template_coffee',
          customScenes: four,
          activeCustomSceneId: 's4',
          overflowOpen: true,
          onSelectTemplate: () => {},
          onSelectCustomScene: (id) => selectCalls.push(id),
          onRemoveCustomScene: (id) => removeCalls.push(id),
          onToggleOverflow: (open) => {
            toggleState = open;
          },
          onAddScene: () => {},
        });
        body.append(bar4);

        expect(bar4.querySelector('[data-testid="custom-scene-pill-s4"]')).not.toBeNull();
        const ovBtn = bar4.querySelector('[data-testid="custom-scene-overflow-btn"]')!;
        expect(ovBtn.children.join('')).toBe('+2 ▾');
        ovBtn.click();
        expect(toggleState).toBe(false);

        const ovMenu = bar4.querySelector('[data-testid="custom-scene-overflow-menu"]')!;
        expect(ovMenu.querySelector('[data-testid="custom-scene-overflow-item-s2"]')).not.toBeNull();
        expect(ovMenu.querySelector('[data-testid="custom-scene-overflow-item-s3"]')).not.toBeNull();
        ovMenu.querySelector('[data-testid="custom-scene-overflow-item-s2"]')!.click();
        ovMenu.querySelector('[data-testid="custom-scene-remove-s3"]')!.click();
        expect(selectCalls).toEqual(['s2']);
        expect(removeCalls).toEqual(['s3']);
        bar4.remove();

        // 4. SandboxWorkbench displays Agent badge for agent-sourced custom assets
        const tplCoffee = SANDBOX_TEMPLATES[0];
        const wb = buildSandboxWorkbench({
          templateId: 'template_coffee',
          scene: { dividerHeightMm: 0, aoiColumnEnabled: false, shuttleMode: 'off', jitterMm: 0, ngRatePct: 0 },
          blocks: [],
          config: tplCoffee.initialConfig,
          activeTab: 'blocks',
          expandedBlockId: null,
          activeBlockIndex: null,
          failedBlockId: null,
          failedBlockIndex: null,
          disabled: false,
          customAsset: agentScene,
          sandboxPassed: false,
          onTabChange: () => {},
          onExpandBlock: () => {},
          onChange: () => {},
        });
        body.append(wb);
        expect(wb.querySelector('[data-testid="sandbox-asset-source-badge"]')?.children.join('')).toBe('Agent');
        wb.remove();
      });
    });

    it('P0-T0.4: real-arm and unknown follower loadBundle paths produce 0 remote write requests and never send mode=armd', async () => {
      const origWs = globalThis.WebSocket;
      const origFetch = globalThis.fetch;
      const bundleA: BundleFile = {
        format: 'rebot-playground-bundle/v1',
        bundle_id: 'b_real_1',
        robot: 'so-arm101',
        scene_id: 'template_so101_pick',
        tool_id: 'default',
        mjcf_xml: '<mujoco><worldbody/></mujoco>',
        scene_manifest: {},
        tool_manifest: {},
      };

      const writeRequests: Array<{ method: string; url: string; body?: string }> = [];
      let wsInstances = 0;
      let wsSends = 0;

      class TrackingWs {
        public static OPEN = 1;
        public static CLOSED = 3;
        public readyState = 1;
        public onopen: any = null;
        public onmessage: any = null;
        public onerror: any = null;
        public onclose: any = null;
        constructor(_url: string) {
          wsInstances += 1;
        }
        send() {
          wsSends += 1;
        }
        close() {
          this.readyState = 3;
        }
      }

      try {
        (globalThis as any).WebSocket = TrackingWs;

        // Path 1: Confirmed real-arm follower ('so-arm101') via init() -> loadBundle makes 0 remote write requests
        let describeFollower: string | undefined = 'so-arm101';
        let describeOk = true;
        globalThis.fetch = (async (url: RequestInfo | URL, init?: RequestInit) => {
          const u = String(url);
          const method = (init?.method ?? 'GET').toUpperCase();
          if (method === 'POST' || method === 'PUT' || method === 'DELETE') {
            writeRequests.push({
              method,
              url: u,
              body: init?.body ? String(init.body) : undefined,
            });
          }
          if (u.includes('api/v1/safety/describe')) {
            if (!describeOk) {
              return { ok: false, status: 500, json: async () => ({ error: 'boom' }) } as Response;
            }
            return {
              ok: true,
              status: 200,
              json: async () => ({
                describe_version: 1,
                device: describeFollower ? { follower: describeFollower, dof: 6 } : { dof: 6 },
              }),
            } as Response;
          }
          if (u.includes('/api/v1/workspace/keepout')) {
            return { ok: true, status: 200, json: async () => ({ boxes: [], revision: 1 }) } as Response;
          }
          return { ok: true, status: 200, json: async () => ({}) } as Response;
        }) as typeof fetch;

        const realAdapter = new ArmdLiveAdapter();
        await realAdapter.init('./', { apiBaseUrl: 'http://192.168.42.1:8080' });
        expect(realAdapter.getFollower()).toBe('so-arm101');
        await realAdapter.loadBundle(bundleA, 42);
        expect(writeRequests).toHaveLength(0);
        expect(wsSends).toBe(0);
        expect(realAdapter.getCurrentBundle()).toBe(bundleA);
        expect(realAdapter.getConfirmedBundle()).toBeNull();
        await realAdapter.destroy();

        // Path 2a: Unknown follower (safety/describe lacks device.follower after init) -> 0 remote writes
        describeFollower = undefined;
        wsInstances = 0;
        const unknownAfterInit = new ArmdLiveAdapter();
        await unknownAfterInit.init('./', { apiBaseUrl: 'http://192.168.42.1:8080' });
        expect(unknownAfterInit.getFollower()).toBeNull();
        await unknownAfterInit.loadBundle(bundleA, 42);
        expect(writeRequests).toHaveLength(0);
        expect(wsSends).toBe(0);
        expect(unknownAfterInit.getCurrentBundle()).toBe(bundleA);
        expect(unknownAfterInit.getConfirmedBundle()).toBeNull();
        await unknownAfterInit.destroy();

        // Path 2b: Unknown follower (configureEndpoint only, lazy GET safety/describe returns HTTP 500) -> 0 remote writes & 0 WS
        describeOk = false;
        wsInstances = 0;
        const unknownLazy = new ArmdLiveAdapter();
        unknownLazy.configureEndpoint('http://192.168.42.2:8080');
        await unknownLazy.loadBundle(bundleA, 42);
        expect(writeRequests).toHaveLength(0);
        expect(wsInstances).toBe(0);
        expect(wsSends).toBe(0);
        expect(unknownLazy.getCurrentBundle()).toBe(bundleA);
        expect(unknownLazy.getConfirmedBundle()).toBeNull();
        await unknownLazy.destroy();
      } finally {
        (globalThis as any).WebSocket = origWs;
        globalThis.fetch = origFetch;
      }
    });

    it('P0-T0.4: sim follower loadBundle sends mode=sim + seed, throws on activate failure, and keeps previous confirmed bundle', async () => {
      const origWs = globalThis.WebSocket;
      const origFetch = globalThis.fetch;
      const bundleA: BundleFile = {
        format: 'rebot-playground-bundle/v1',
        bundle_id: 'b_sim_a',
        robot: 'b601dm',
        scene_id: 'pcb_suction',
        tool_id: 'suction',
        mjcf_xml: '<mujoco><worldbody/></mujoco>',
        scene_manifest: {},
        tool_manifest: {},
      };
      const bundleB: BundleFile = {
        format: 'rebot-playground-bundle/v1',
        bundle_id: 'b_sim_b',
        robot: 'b601dm',
        scene_id: 'coffee_kiosk',
        tool_id: 'wide_cup_gripper',
        mjcf_xml: '<mujoco><worldbody/></mujoco>',
        scene_manifest: {},
        tool_manifest: {},
      };

      const activatePayloads: any[] = [];
      let activateMode: 'ok' | 'http503' | 'network_err' = 'ok';

      try {
        (globalThis as any).WebSocket = undefined;
        globalThis.fetch = (async (url: RequestInfo | URL, init?: RequestInit) => {
          const u = String(url);
          if (u.includes('api/v1/safety/describe')) {
            return {
              ok: true,
              status: 200,
              json: async () => ({
                describe_version: 1,
                device: { follower: 'sim', dof: 7 },
              }),
            } as Response;
          }
          if (u.includes('api/v1/sandbox/activate')) {
            activatePayloads.push(JSON.parse(String(init?.body || '{}')));
            if (activateMode === 'network_err') {
              throw new Error('ECONNREFUSED');
            }
            if (activateMode === 'http503') {
              return {
                ok: false,
                status: 503,
                statusText: 'Service Unavailable',
                json: async () => ({ error: 'SIM_NOT_CONFIGURED' }),
              } as Response;
            }
            return { ok: true, status: 200, json: async () => ({ ok: true, mode: 'sim' }) } as Response;
          }
          if (u.includes('/api/v1/workspace/keepout')) {
            return { ok: true, status: 200, json: async () => ({ boxes: [], revision: 1 }) } as Response;
          }
          return { ok: true, status: 200, json: async () => ({}) } as Response;
        }) as typeof fetch;

        const adapter = new ArmdLiveAdapter();
        await adapter.init('./', { apiBaseUrl: 'http://127.0.0.1:8080' });
        expect(adapter.getFollower()).toBe('sim');

        // 1. Successful loadBundle forwards mode='sim' and seed=42 (never 'armd')
        await adapter.loadBundle(bundleA, 42);
        expect(activatePayloads[0]).toEqual({
          mode: 'sim',
          scene: 'pcb_suction',
          tool: 'suction',
          seed: 42,
        });
        expect(adapter.getConfirmedBundle()).toBe(bundleA);
        expect(adapter.getCurrentBundle()).toBe(bundleA);

        // 1b. Seed 0 is preserved (not dropped as falsy)
        await adapter.loadBundle(bundleA, 0);
        expect(activatePayloads[1].seed).toBe(0);

        // 2. Non-2xx activate throws and preserves previous confirmed bundleA
        activateMode = 'http503';
        await expect(adapter.loadBundle(bundleB, 99)).rejects.toThrow(/SIM_NOT_CONFIGURED|503/);
        expect(activatePayloads[2]).toEqual({
          mode: 'sim',
          scene: 'coffee_kiosk',
          tool: 'wide_cup_gripper',
          seed: 99,
        });
        expect(adapter.getConfirmedBundle()).toBe(bundleA);
        expect(adapter.getCurrentBundle()).toBe(bundleA);

        // 3. Network error during activate throws and preserves previous confirmed bundleA
        activateMode = 'network_err';
        await expect(adapter.loadBundle(bundleB, 7)).rejects.toThrow(/ECONNREFUSED/);
        expect(adapter.getConfirmedBundle()).toBe(bundleA);
        expect(adapter.getCurrentBundle()).toBe(bundleA);

        await adapter.destroy();
      } finally {
        (globalThis as any).WebSocket = origWs;
        globalThis.fetch = origFetch;
      }
    });

    it('P0-T0.4: aligns speedScale (0.1..1.0) & linearSpeedMps (0.005..0.15) with deploy_profile.py while preserving first-cycle safety clamps', () => {
      // validateSandboxPatch rejects speeds outside deploy_profile.py bounds
      expect(validateSandboxPatch({ speedScale: 0.05 }, 'template_pcb').ok).toBe(false);
      expect(validateSandboxPatch({ speedScale: 0.099 }, 'template_pcb').ok).toBe(false);
      expect(validateSandboxPatch({ speedScale: 1.01 }, 'template_pcb').ok).toBe(false);
      expect(validateSandboxPatch({ speedScale: 0.1 }, 'template_pcb').ok).toBe(true);
      expect(validateSandboxPatch({ speedScale: 1.0 }, 'template_pcb').ok).toBe(true);

      expect(validateSandboxPatch({ linearSpeedMps: 0.004 }, 'template_pcb').ok).toBe(false);
      expect(validateSandboxPatch({ linearSpeedMps: 0.16 }, 'template_pcb').ok).toBe(false);
      expect(validateSandboxPatch({ linearSpeedMps: 0.25 }, 'template_pcb').ok).toBe(false);
      expect(validateSandboxPatch({ linearSpeedMps: 0.005 }, 'template_pcb').ok).toBe(true);
      expect(validateSandboxPatch({ linearSpeedMps: 0.15 }, 'template_pcb').ok).toBe(true);

      // Exported deploy_profile.json preserves first-cycle safety clamps (<= 0.3 / <= 0.04) within 0.1..1.0 / 0.005..0.15
      const tplPcb = getTemplate('template_pcb')!;
      const highProf = buildDeployProfileJson(
        { ...tplPcb.initialConfig, speedScale: 0.95, linearSpeedMps: 0.14 },
        tplPcb
      );
      expect(highProf.motion.speed_scale).toBe(0.3);
      expect(highProf.motion.linear_speed_mps).toBe(0.04);
      expect(highProf.motion.speed_scale).toBeGreaterThanOrEqual(0.1);
      expect(highProf.motion.speed_scale).toBeLessThanOrEqual(1.0);
      expect(highProf.motion.linear_speed_mps).toBeGreaterThanOrEqual(0.005);
      expect(highProf.motion.linear_speed_mps).toBeLessThanOrEqual(0.15);

      const lowProf = buildDeployProfileJson(
        { ...tplPcb.initialConfig, speedScale: 0.01, linearSpeedMps: 0.001 },
        tplPcb
      );
      expect(lowProf.motion.speed_scale).toBe(0.1);
      expect(lowProf.motion.linear_speed_mps).toBe(0.005);

      const pyFast = generateSandboxPythonScript('template_pcb', {
        ...tplPcb.initialConfig,
        speedScale: 0.9,
        linearSpeedMps: 0.15,
      });
      expect(pyFast).toContain('"speed_scale": 0.30');
      expect(pyFast).toContain('"linear_speed_mps": 0.040');

      const pyClampedFromProfile = buildPython38MainPy({
        ...highProf,
        motion: { speed_scale: 1.5, linear_speed_mps: 0.25 },
      });
      expect(pyClampedFromProfile).toContain('"speed_scale": 0.30');
      expect(pyClampedFromProfile).toContain('"linear_speed_mps": 0.040');

      const pyClampedNonSandbox = buildPython38MainPy({
        ...buildDeployProfileJson({ ...getLevel(3)!.initialConfig, speedScale: 0.9, linearSpeedMps: 0.14 }, getLevel(3)!),
        motion: { speed_scale: 0.9, linear_speed_mps: 0.14 },
      });
      expect(pyClampedNonSandbox).toContain('"speed_scale": 0.30');
      expect(pyClampedNonSandbox).toContain('"linear_speed_mps": 0.040');
    });

    it('P0-T0.4: verifies pcb_suction effective keepout coordinates match rebot-companion scene.json with conditional playground aoi_column', () => {
      const companionScenePath = path.resolve(
        process.cwd(),
        '../rebot-companion/rebot_companion/scenes/builtin/scenes/pcb_suction/scene.json'
      );
      if (fs.existsSync(companionScenePath)) {
        const companionScene = JSON.parse(fs.readFileSync(companionScenePath, 'utf8'));
        const companionDivider = companionScene.keepout_boxes.find((b: any) => b.name === 'divider_wall');
        expect(companionDivider).toEqual({
          name: 'divider_wall',
          min: [0.175, -0.07, 0.0],
          max: [0.325, -0.06, 0.055],
        });
      }

      // 1. level5_policy (clean pcb_suction) matches companion divider_wall with zero drift and no aoi_column
      const b5 = JSON.parse(
        fs.readFileSync(path.resolve(process.cwd(), 'public/bundles/level5_policy/bundle.json'), 'utf8')
      );
      const prof5 = buildDeployProfileJson(
        { ...getLevel(5)!.initialConfig, keepoutActive: true },
        getLevel(5)!,
        undefined,
        b5
      );
      expect(prof5.keepout_boxes).toEqual([
        {
          name: 'divider_wall',
          min_m: [0.175, -0.07, 0.0],
          max_m: [0.325, -0.06, 0.055],
        },
      ]);

      // 2. level3_pcb (pcb_suction + playground AOI pillar) keeps identical divider_wall + exact aoi_column
      const b3 = JSON.parse(
        fs.readFileSync(path.resolve(process.cwd(), 'public/bundles/level3_pcb/bundle.json'), 'utf8')
      );
      const prof3 = buildDeployProfileJson(
        { ...getLevel(3)!.initialConfig, keepoutActive: true },
        getLevel(3)!,
        undefined,
        b3
      );
      expect(prof3.keepout_boxes).toEqual([
        {
          name: 'divider_wall',
          min_m: [0.175, -0.07, 0.0],
          max_m: [0.325, -0.06, 0.055],
        },
        {
          name: 'aoi_column',
          min_m: [0.242, -0.082, 0.0],
          max_m: [0.292, -0.048, 0.155],
        },
      ]);

      // 3. template_pcb conditional aoi_column generation produces identical divider_wall and aoi_column coordinates
      const withoutAoi = computeEffectiveKeepoutBoxes({
        templateId: 'template_pcb',
        baseKeepouts: b5.scene_manifest.keepout_boxes,
        sandboxScene: { dividerHeightMm: 50, aoiColumnEnabled: false, shuttleMode: 'off', jitterMm: 0, ngRatePct: 0 },
        keepoutActive: true,
      });
      expect(withoutAoi.map((b) => b.name)).toEqual(['divider_wall']);
      expect(withoutAoi[0].min).toEqual([0.175, -0.07, 0]);
      expect(withoutAoi[0].max).toEqual([0.325, -0.06, 0.055]);

      const withAoi = computeEffectiveKeepoutBoxes({
        templateId: 'template_pcb',
        baseKeepouts: b5.scene_manifest.keepout_boxes,
        sandboxScene: { dividerHeightMm: 50, aoiColumnEnabled: true, shuttleMode: 'off', jitterMm: 0, ngRatePct: 0 },
        keepoutActive: true,
      });
      expect(withAoi).toEqual([
        { name: 'divider_wall', min: [0.175, -0.07, 0], max: [0.325, -0.06, 0.055] },
        { name: 'aoi_column', min: [0.242, -0.082, 0], max: [0.292, -0.048, 0.155] },
      ]);
    });

    it('T0.1 revision contract: sends observed expected_revision on keepout & pose writes, updates on ACK, and refreshes + surfaces POLICY_REVISION_MISMATCH on conflict', async () => {
      const origWs = globalThis.WebSocket;
      const origFetch = globalThis.fetch;
      const sentCmds: Array<{ path: string; body: any }> = [];
      let serverKeepoutRev = 3;
      let serverPosesRev = 5;
      let injectKeepoutConflictRev: number | null = null;
      let omitKeepoutAckRevision = false;

      class RevisionMockWs {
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
            this.emit({ type: 'epoch_sync', epoch_id: 9 });
          }, 0);
        }
        private emit(obj: any) {
          this.onmessage?.({ data: JSON.stringify(obj) });
        }
        send(raw: string) {
          const msg = JSON.parse(raw);
          if (msg.type === 'acquire_lease') {
            setTimeout(
              () =>
                this.emit({
                  type: 'lease_granted',
                  seq: msg.seq,
                  generation: 1,
                  client_id: msg.client_id,
                }),
              0
            );
            return;
          }
          if (msg.type === 'release_lease') {
            setTimeout(() => this.emit({ type: 'lease_released', ok: true }), 0);
            return;
          }
          if (msg.type === 'command') {
            sentCmds.push({ path: msg.path, body: msg.body });
            if (msg.path === '/api/v1/workspace/keepout') {
              if (typeof msg.body?.expected_revision !== 'number') {
                setTimeout(
                  () =>
                    this.emit({
                      type: 'command_reject',
                      request_id: msg.request_id,
                      status: 400,
                      code: 'INVALID_COMMAND',
                      message: 'expected_revision is required',
                    }),
                  0
                );
                return;
              }
              if (injectKeepoutConflictRev !== null) {
                const cur = injectKeepoutConflictRev;
                serverKeepoutRev = cur;
                setTimeout(
                  () =>
                    this.emit({
                      type: 'command_reject',
                      request_id: msg.request_id,
                      status: 409,
                      code: 'POLICY_REVISION_MISMATCH',
                      error: 'policy_revision_mismatch',
                      message: `expected revision ${msg.body.expected_revision}, current is ${cur}`,
                      current_revision: cur,
                    }),
                  0
                );
                return;
              }
              if (msg.body.expected_revision !== serverKeepoutRev) {
                setTimeout(
                  () =>
                    this.emit({
                      type: 'command_reject',
                      request_id: msg.request_id,
                      status: 409,
                      code: 'POLICY_REVISION_MISMATCH',
                      message: `expected revision ${msg.body.expected_revision}, current is ${serverKeepoutRev}`,
                      current_revision: serverKeepoutRev,
                    }),
                  0
                );
                return;
              }
              serverKeepoutRev += 1;
              setTimeout(
                () =>
                  this.emit({
                    type: 'command_ack',
                    request_id: msg.request_id,
                    ok: true,
                    boxes: msg.body.boxes,
                    source: 'runtime',
                    ...(omitKeepoutAckRevision ? {} : { revision: serverKeepoutRev }),
                  }),
                0
              );
              return;
            }
            if (msg.path === '/api/v1/poses/save') {
              if (typeof msg.body?.expected_revision !== 'number') {
                setTimeout(
                  () =>
                    this.emit({
                      type: 'command_reject',
                      request_id: msg.request_id,
                      status: 400,
                      code: 'INVALID_COMMAND',
                      message: 'expected_revision is required',
                    }),
                  0
                );
                return;
              }
              if (msg.body.expected_revision !== serverPosesRev) {
                setTimeout(
                  () =>
                    this.emit({
                      type: 'command_reject',
                      request_id: msg.request_id,
                      status: 409,
                      code: 'POLICY_REVISION_MISMATCH',
                      message: `expected revision ${msg.body.expected_revision}, current is ${serverPosesRev}`,
                      current_revision: serverPosesRev,
                    }),
                  0
                );
                return;
              }
              serverPosesRev += 1;
              setTimeout(
                () =>
                  this.emit({
                    type: 'command_ack',
                    request_id: msg.request_id,
                    ok: true,
                    pose: { name: msg.body.name },
                    revision: serverPosesRev,
                  }),
                0
              );
              return;
            }
            setTimeout(
              () => this.emit({ type: 'command_ack', request_id: msg.request_id, ok: true }),
              0
            );
          }
        }
        close() {
          this.readyState = 3;
          this.onclose?.();
        }
      }

      try {
        (globalThis as any).WebSocket = RevisionMockWs;
        globalThis.fetch = (async (url: RequestInfo | URL) => {
          const u = String(url);
          if (u.includes('/api/v1/workspace/keepout')) {
            return {
              ok: true,
              status: 200,
              json: async () => ({ boxes: [], source: 'profile', revision: serverKeepoutRev }),
            } as Response;
          }
          if (u.includes('/api/v1/poses')) {
            return {
              ok: true,
              status: 200,
              json: async () => ({ poses: [{ name: 'scan' }], revision: serverPosesRev }),
            } as Response;
          }
          if (u.includes('/api/v1/observation/schema')) {
            return { ok: true, status: 200, json: async () => ({ robot: 'b601dm', dof: 7 }) } as Response;
          }
          if (u.includes('/api/v1/safety/describe')) {
            return {
              ok: true,
              status: 200,
              json: async () => ({ device: { follower: 'b601dm', dof: 7 } }),
            } as Response;
          }
          if (u.includes('/api/v1/observation')) {
            return {
              ok: true,
              status: 200,
              json: async () => ({ epoch_id: 9, safety_state: 'idle', positions: [0, 0, 0, 0, 0, 0, 0] }),
            } as Response;
          }
          if (u.includes('/api/v1/workspace/keepout')) {
            return { ok: true, status: 200, json: async () => ({ boxes: [], revision: 1 }) } as Response;
          }
          return { ok: true, status: 200, json: async () => ({}) } as Response;
        }) as typeof fetch;

        const adapter = new ArmdLiveAdapter();
        adapter.configureEndpoint('http://192.168.42.1:8080');
        await adapter.probeDevice();
        expect(adapter.getKeepoutRevision()).toBe(3);
        expect(adapter.getPosesRevision()).toBe(5);

        // 1. First keepout write carries expected_revision=3 and updates to 4 on ACK
        const box1 = [{ name: 'wall_a', min_m: [0.2, -0.02, 0] as [number, number, number], max_m: [0.3, 0.02, 0.1] as [number, number, number] }];
        await adapter.setKeepout(box1);
        expect(sentCmds[0]).toEqual({
          path: '/api/v1/workspace/keepout',
          body: { boxes: box1, expected_revision: 3 },
        });
        expect(adapter.getKeepoutRevision()).toBe(4);

        // 2. Second keepout write carries incremented expected_revision=4 and updates to 5 on ACK
        await adapter.setKeepout(box1);
        expect(sentCmds[1].body.expected_revision).toBe(4);
        expect(adapter.getKeepoutRevision()).toBe(5);

        // 3. Pose save carries expected_revision=5 and updates to 6 on ACK
        await adapter.savePose('bin_a');
        expect(sentCmds[2]).toEqual({
          path: '/api/v1/poses/save',
          body: { name: 'bin_a', expected_revision: 5 },
        });
        expect(adapter.getPosesRevision()).toBe(6);

        // 4. Conflict (409 POLICY_REVISION_MISMATCH) refreshes keepoutRevision to current_revision=9 and surfaces error without overwriting
        injectKeepoutConflictRev = 9;
        let caught: any = null;
        try {
          await adapter.setKeepout(box1);
        } catch (err) {
          caught = err;
        }
        expect(caught).not.toBeNull();
        expect(caught.code).toBe('POLICY_REVISION_MISMATCH');
        expect(caught.current_revision).toBe(9);
        expect(caught.message).toContain('current_revision=9');
        expect(adapter.getKeepoutRevision()).toBe(9);
        // Only one WS attempt was sent (no silent retry/overwrite)
        expect(sentCmds.filter((c) => c.path === '/api/v1/workspace/keepout')).toHaveLength(3);

        // 5. Subsequent explicit write after conflict uses refreshed expected_revision=9
        injectKeepoutConflictRev = null;
        await adapter.setKeepout(box1);
        expect(sentCmds[4].body.expected_revision).toBe(9);
        expect(adapter.getKeepoutRevision()).toBe(10);

        // 6. ACK omitting revision invalidates cached revision to null (never fabricates expected+1) and forces re-GET
        omitKeepoutAckRevision = true;
        await adapter.setKeepout(box1);
        expect(sentCmds[5].body.expected_revision).toBe(10);
        expect(adapter.getKeepoutRevision()).toBeNull();
        omitKeepoutAckRevision = false;
        await adapter.setKeepout(box1);
        expect(sentCmds[6].body.expected_revision).toBe(11);
        expect(adapter.getKeepoutRevision()).toBe(12);

        await adapter.destroy();
      } finally {
        (globalThis as any).WebSocket = origWs;
        globalThis.fetch = origFetch;
      }
    });

    it('Codex Review Remediation: endpointGeneration race guard, failed safety probe reset, local-preview PLAN_STALE gate, HTTP 503 revision guard, and POLICY_REVISION_MISMATCH preservation in runCycle/runSandboxBlocksLive', async () => {
      const origWs = globalThis.WebSocket;
      const origFetch = globalThis.fetch;
      const bundleA: BundleFile = {
        format: 'rebot-playground-bundle/v1',
        bundle_id: 'b_rev_a',
        robot: 'b601dm',
        scene_id: 'template_coffee',
        tool_id: 'default',
        mjcf_xml: '<mujoco><worldbody/></mujoco>',
        scene_manifest: { keepout_boxes: [{ name: 'wall_a', min: [0.2, -0.02, 0], max: [0.3, 0.02, 0.1] }] },
        tool_manifest: {},
      };

      try {
        // 1. Endpoint switch race + failed safety probe resets cached follower='sim'
        let resolveSlowDescribe!: (r: Response) => void;
        const slowDescribePromise = new Promise<Response>((r) => {
          resolveSlowDescribe = r;
        });
        const activateUrls: string[] = [];

        (globalThis as any).WebSocket = undefined;
        globalThis.fetch = (async (url: RequestInfo | URL) => {
          const u = String(url);
          if (u.startsWith('http://old-sim:8080/') && u.includes('api/v1/safety/describe')) {
            return await slowDescribePromise;
          }
          if (u.startsWith('http://new-real:8080/') && u.includes('api/v1/safety/describe')) {
            return {
              ok: true,
              status: 200,
              json: async () => ({ device: { follower: 'so-arm101', dof: 6 } }),
            } as Response;
          }
          if (u.includes('api/v1/sandbox/activate')) {
            activateUrls.push(u);
            return { ok: true, status: 200, json: async () => ({ ok: true }) } as Response;
          }
          return { ok: true, status: 200, json: async () => ({}) } as Response;
        }) as typeof fetch;

        const raceAdapter = new ArmdLiveAdapter();
        raceAdapter.configureEndpoint('http://old-sim:8080');
        const pendingLoad = raceAdapter.loadBundle(bundleA, 42);
        await new Promise((r) => setTimeout(r, 10));
        // Switch endpoint mid-flight before old-sim safety/describe resolves
        raceAdapter.configureEndpoint('http://new-real:8080');
        resolveSlowDescribe({
          ok: true,
          status: 200,
          json: async () => ({ device: { follower: 'sim', dof: 7 } }),
        } as Response);
        await expect(pendingLoad).rejects.toThrow(/Endpoint changed/);
        expect(activateUrls).toHaveLength(0);
        expect(raceAdapter.getFollower()).toBeNull();

        // Now confirm new-real probe and test failed safety probe resets prior cached follower='sim'
        globalThis.fetch = (async (url: RequestInfo | URL) => {
          const u = String(url);
          if (u.includes('api/v1/safety/describe')) {
            return { ok: true, status: 200, json: async () => ({ device: { follower: 'sim', dof: 7 } }) } as Response;
          }
          return { ok: true, status: 200, json: async () => ({}) } as Response;
        }) as typeof fetch;
        await raceAdapter.probeDevice();
        expect(raceAdapter.getFollower()).toBe('sim');

        // Next probe fails safety/describe -> must clear cached 'sim' immediately
        globalThis.fetch = (async (url: RequestInfo | URL) => {
          const u = String(url);
          if (u.includes('api/v1/safety/describe')) {
            return { ok: false, status: 503, json: async () => ({ error: 'unavailable' }) } as Response;
          }
          if (u.includes('api/v1/sandbox/activate')) {
            activateUrls.push(u);
          }
          return { ok: true, status: 200, json: async () => ({}) } as Response;
        }) as typeof fetch;
        await raceAdapter.probeDevice();
        expect(raceAdapter.getFollower()).toBeNull();
        await raceAdapter.loadBundle(bundleA, 42);
        expect(activateUrls).toHaveLength(0);
        await raceAdapter.destroy();

        // 2. Local preview on real arm keeps remoteBundleNeedsSync=true -> runCycle & runSandboxBlocksLive enforce remote scene match before lease/keepout/torque/home
        let wsCalls = 0;
        let activeScene = 'default';
        class GuardWs {
          public static OPEN = 1;
          public static CLOSED = 3;
          public readyState = 1;
          public onopen: any = null;
          public onmessage: any = null;
          public onclose: any = null;
          public onerror: any = null;
          constructor(_url: string) {
            wsCalls += 1;
            setTimeout(() => {
              this.onopen?.({});
              this.onmessage?.({ data: JSON.stringify({ type: 'epoch_sync', epoch_id: 1 }) });
            }, 0);
          }
          send(raw: string) {
            wsCalls += 1;
            const msg = JSON.parse(raw);
            if (msg.type === 'acquire_lease') {
              setTimeout(
                () =>
                  this.onmessage?.({
                    data: JSON.stringify({ type: 'lease_granted', seq: msg.seq, generation: 1, client_id: msg.client_id }),
                  }),
                0
              );
              return;
            }
            if (msg.type === 'release_lease') {
              setTimeout(() => this.onmessage?.({ data: JSON.stringify({ type: 'lease_released', ok: true }) }), 0);
              return;
            }
            if (msg.type === 'command') {
              if (msg.path === '/api/v1/workspace/keepout') {
                setTimeout(
                  () =>
                    this.onmessage?.({
                      data: JSON.stringify({
                        type: 'command_reject',
                        request_id: msg.request_id,
                        status: 409,
                        code: 'POLICY_REVISION_MISMATCH',
                        message: 'stale rev',
                        current_revision: 12,
                      }),
                    }),
                  0
                );
                return;
              }
              setTimeout(
                () => this.onmessage?.({ data: JSON.stringify({ type: 'command_ack', request_id: msg.request_id, ok: true }) }),
                0
              );
            }
          }
          close() {
            this.readyState = 3;
          }
        }
        (globalThis as any).WebSocket = GuardWs;

        let keepoutGetStatus = 200;
        globalThis.fetch = (async (url: RequestInfo | URL) => {
          const u = String(url);
          if (u.includes('api/v1/safety/describe')) {
            return { ok: true, status: 200, json: async () => ({ device: { follower: 'b601dm', dof: 7 } }) } as Response;
          }
          if (u.includes('api/v1/sandbox/state')) {
            return {
              ok: true,
              status: 200,
              json: async () => ({ mode: 'none', active_scene: activeScene, active_tool: 'default', epoch_id: 1 }),
            } as Response;
          }
          if (u.includes('api/v1/workspace/keepout')) {
            if (keepoutGetStatus !== 200) {
              return { ok: false, status: keepoutGetStatus, json: async () => ({ error: 'HTTP 503' }) } as Response;
            }
            return { ok: true, status: 200, json: async () => ({ boxes: [], revision: 4 }) } as Response;
          }
          if (u.includes('api/v1/poses')) {
            return { ok: false, status: 503, json: async () => ({ error: 'HTTP 503' }) } as Response;
          }
          if (u.includes('api/v1/observation')) {
            return { ok: true, status: 200, json: async () => ({ epoch_id: 1, positions: [0, 0, 0, 0, 0, 0, 0] }) } as Response;
          }
          return { ok: true, status: 200, json: async () => ({}) } as Response;
        }) as typeof fetch;

        const realAdapter = new ArmdLiveAdapter();
        await realAdapter.init('./', { apiBaseUrl: 'http://192.168.42.1:8080' });
        wsCalls = 0;
        await realAdapter.loadBundle(bundleA, 42);
        await realAdapter.setConfig({ ...getTemplate('template_coffee')!.initialConfig, toolId: 'default', keepoutActive: true });

        // Mismatched remote scene -> PLAN_STALE in BOTH runCycle and runSandboxBlocksLive with 0 WS commands
        const staleCyc = await realAdapter.runCycle();
        expect(staleCyc.success).toBe(false);
        expect(staleCyc.code).toBe('PLAN_STALE');
        expect(wsCalls).toBe(0);

        const blocks: SandboxBlock[] = [
          { id: 'd1', kind: 'detect', vision: 'fixed' },
          { id: 'p1', kind: 'pick' },
          { id: 'pl1', kind: 'place', target: 'primary' },
        ];
        const staleBlk = await realAdapter.runSandboxBlocksLive(
          blocks,
          { ...getTemplate('template_coffee')!.initialConfig, toolId: 'default', keepoutActive: true }
        );
        expect(staleBlk.success).toBe(false);
        expect(staleBlk.code).toBe('PLAN_STALE');
        expect(wsCalls).toBe(0);

        // 3. HTTP 503 on GET keepout/poses refuses write BEFORE acquiring lease or sending WS write
        const noRevAdapter = new ArmdLiveAdapter();
        noRevAdapter.configureEndpoint('http://192.168.42.1:8080');
        keepoutGetStatus = 503;
        wsCalls = 0;
        await expect(noRevAdapter.setKeepout([])).rejects.toThrow(/HTTP 503/);
        await expect(noRevAdapter.savePose('bin_a')).rejects.toThrow(/HTTP 503/);
        expect(wsCalls).toBe(0);
        await noRevAdapter.destroy();

        // 4. Matched scene + keepout revision conflict preserves POLICY_REVISION_MISMATCH + current_revision in runCycle and runSandboxBlocksLive
        keepoutGetStatus = 200;
        activeScene = 'template_coffee';
        const conflictCyc: any = await realAdapter.runCycle();
        expect(conflictCyc.success).toBe(false);
        expect(conflictCyc.code).toBe('POLICY_REVISION_MISMATCH');
        expect(conflictCyc.current_revision).toBe(12);
        expect(realAdapter.getKeepoutRevision()).toBe(12);

        const conflictBlk: any = await realAdapter.runSandboxBlocksLive(
          blocks,
          { ...getTemplate('template_coffee')!.initialConfig, toolId: 'default', keepoutActive: true }
        );
        expect(conflictBlk.success).toBe(false);
        expect(conflictBlk.code).toBe('POLICY_REVISION_MISMATCH');
        expect(conflictBlk.current_revision).toBe(12);

        await realAdapter.destroy();
      } finally {
        (globalThis as any).WebSocket = origWs;
        globalThis.fetch = origFetch;
      }
    });

    it('Codex R2 Remediation: rejects omitted active_tool (even for default), aborts mid-verify endpoint switch in runCycle/runSandboxBlocksLive, and aborts mid-GET endpoint switch in sendRevisionedWrite', async () => {
      const origWs = globalThis.WebSocket;
      const origFetch = globalThis.fetch;
      const bundleA: BundleFile = {
        format: 'rebot-playground-bundle/v1',
        bundle_id: 'b_r2_a',
        robot: 'b601dm',
        scene_id: 'template_coffee',
        tool_id: 'default',
        mjcf_xml: '<mujoco><worldbody/></mujoco>',
        scene_manifest: {},
        tool_manifest: {},
      };
      const blocks: SandboxBlock[] = [
        { id: 'd1', kind: 'detect', vision: 'fixed' },
        { id: 'p1', kind: 'pick' },
        { id: 'pl1', kind: 'place', target: 'primary' },
      ];

      let wsCalls = 0;
      class R2GuardWs {
        public static OPEN = 1;
        public static CLOSED = 3;
        public readyState = 1;
        public onopen: any = null;
        public onmessage: any = null;
        public onclose: any = null;
        public onerror: any = null;
        constructor(_url: string) {
          wsCalls += 1;
          setTimeout(() => {
            this.onopen?.({});
            this.onmessage?.({ data: JSON.stringify({ type: 'epoch_sync', epoch_id: 1 }) });
          }, 0);
        }
        send() {
          wsCalls += 1;
        }
        close() {
          this.readyState = 3;
        }
      }

      try {
        (globalThis as any).WebSocket = R2GuardWs;

        // 1. Omitted active_tool in /api/v1/sandbox/state MUST fail with PLAN_STALE even when expectedTool === 'default'
        globalThis.fetch = (async (url: RequestInfo | URL) => {
          const u = String(url);
          if (u.includes('api/v1/safety/describe')) {
            return { ok: true, status: 200, json: async () => ({ device: { follower: 'b601dm', dof: 7 } }) } as Response;
          }
          if (u.includes('api/v1/sandbox/state')) {
            return {
              ok: true,
              status: 200,
              json: async () => ({ mode: 'none', active_scene: 'template_coffee' }),
            } as Response;
          }
          return { ok: true, status: 200, json: async () => ({}) } as Response;
        }) as typeof fetch;

        const missingToolAdapter = new ArmdLiveAdapter();
        await missingToolAdapter.init('./', { apiBaseUrl: 'http://192.168.42.1:8080' });
        await missingToolAdapter.loadBundle(bundleA, 42);
        await missingToolAdapter.setConfig({ ...getTemplate('template_coffee')!.initialConfig, toolId: 'default', keepoutActive: false });
        wsCalls = 0;

        const missCyc = await missingToolAdapter.runCycle();
        expect(missCyc.success).toBe(false);
        expect(missCyc.code).toBe('PLAN_STALE');
        const missBlk = await missingToolAdapter.runSandboxBlocksLive(
          blocks,
          { ...getTemplate('template_coffee')!.initialConfig, toolId: 'default', keepoutActive: false }
        );
        expect(missBlk.success).toBe(false);
        expect(missBlk.code).toBe('PLAN_STALE');
        expect(wsCalls).toBe(0);
        await missingToolAdapter.destroy();

        // 2. Endpoint switch during verifyRemoteBundleSyncState (GET sandbox/state) aborts runCycle & runSandboxBlocksLive with ENDPOINT_CHANGED and 0 WS calls
        let resolveSlowState!: (r: Response) => void;
        globalThis.fetch = (async (url: RequestInfo | URL) => {
          const u = String(url);
          if (u.includes('api/v1/safety/describe')) {
            return { ok: true, status: 200, json: async () => ({ device: { follower: 'b601dm', dof: 7 } }) } as Response;
          }
          if (u.includes('api/v1/sandbox/state')) {
            return await new Promise<Response>((r) => {
              resolveSlowState = r;
            });
          }
          return { ok: true, status: 200, json: async () => ({}) } as Response;
        }) as typeof fetch;

        const switchSyncAdapter = new ArmdLiveAdapter();
        await switchSyncAdapter.init('./', { apiBaseUrl: 'http://192.168.42.1:8080' });
        await switchSyncAdapter.loadBundle(bundleA, 42);
        await switchSyncAdapter.setConfig({ ...getTemplate('template_coffee')!.initialConfig, toolId: 'default', keepoutActive: false });
        wsCalls = 0;

        const cycPromise = switchSyncAdapter.runCycle();
        await new Promise((r) => setTimeout(r, 10));
        switchSyncAdapter.configureEndpoint('http://192.168.42.2:8080');
        resolveSlowState({
          ok: true,
          status: 200,
          json: async () => ({ mode: 'sim', active_scene: 'template_coffee', active_tool: 'default' }),
        } as Response);
        const switchedCyc = await cycPromise;
        expect(switchedCyc.success).toBe(false);
        expect(switchedCyc.code).toBe('ENDPOINT_CHANGED');
        expect(wsCalls).toBe(0);

        // Repeat for runSandboxBlocksLive
        await switchSyncAdapter.loadBundle(bundleA, 42);
        const blkPromise = switchSyncAdapter.runSandboxBlocksLive(
          blocks,
          { ...getTemplate('template_coffee')!.initialConfig, toolId: 'default', keepoutActive: false }
        );
        await new Promise((r) => setTimeout(r, 10));
        switchSyncAdapter.configureEndpoint('http://192.168.42.3:8080');
        resolveSlowState({
          ok: true,
          status: 200,
          json: async () => ({ mode: 'sim', active_scene: 'template_coffee', active_tool: 'default' }),
        } as Response);
        const switchedBlk = await blkPromise;
        expect(switchedBlk.success).toBe(false);
        expect(switchedBlk.code).toBe('ENDPOINT_CHANGED');
        expect(wsCalls).toBe(0);
        await switchSyncAdapter.destroy();

        // 3. Endpoint switch during sendRevisionedWrite (GET workspace/keepout) rejects with ENDPOINT_CHANGED, keeps keepoutRevision null, and opens 0 WS
        let resolveSlowKeepoutGet!: (r: Response) => void;
        globalThis.fetch = (async (url: RequestInfo | URL) => {
          const u = String(url);
          if (u.includes('api/v1/workspace/keepout')) {
            return await new Promise<Response>((r) => {
              resolveSlowKeepoutGet = r;
            });
          }
          return { ok: true, status: 200, json: async () => ({}) } as Response;
        }) as typeof fetch;

        const revRaceAdapter = new ArmdLiveAdapter();
        revRaceAdapter.configureEndpoint('http://192.168.42.10:8080');
        wsCalls = 0;
        const keepoutWritePromise = revRaceAdapter.setKeepout([]);
        await new Promise((r) => setTimeout(r, 10));
        revRaceAdapter.configureEndpoint('http://192.168.42.11:8080');
        resolveSlowKeepoutGet({
          ok: true,
          status: 200,
          json: async () => ({ boxes: [], revision: 77 }),
        } as Response);
        await expect(keepoutWritePromise).rejects.toThrow(/Endpoint changed/);
        expect(revRaceAdapter.getKeepoutRevision()).toBeNull();
        expect(wsCalls).toBe(0);
        await revRaceAdapter.destroy();
      } finally {
        (globalThis as any).WebSocket = origWs;
        globalThis.fetch = origFetch;
      }
    });
  });

  describe('Viewport3D trajectory visibility & actual TCP trail helpers', () => {
    it('shows pre-run ghost trajectory only when stopped and tuning motion or safety', () => {
      expect(shouldShowGhostTrajectory(null)).toBe(false);
      expect(shouldShowGhostTrajectory(undefined)).toBe(false);
      expect(shouldShowGhostTrajectory({ openSlot: null, running: false })).toBe(false);
      expect(shouldShowGhostTrajectory({ openSlot: 'tool', running: false })).toBe(false);
      expect(shouldShowGhostTrajectory({ openSlot: 'vision', running: false })).toBe(false);
      expect(shouldShowGhostTrajectory({ openSlot: 'motion', running: false })).toBe(true);
      expect(shouldShowGhostTrajectory({ openSlot: 'safety', running: false })).toBe(true);
      expect(shouldShowGhostTrajectory({ openSlot: 'motion', running: true })).toBe(false);
      expect(shouldShowGhostTrajectory({ openSlot: 'safety', running: true })).toBe(false);
    });

    it('filters invalid, NaN, and sub-step TCP samples before appending to actual trail', () => {
      expect(shouldAppendActualTrailPoint(null, [0.1, 0.2, 0.3])).toBe(true);
      expect(shouldAppendActualTrailPoint(null, [Number.NaN, 0.2, 0.3])).toBe(false);
      expect(shouldAppendActualTrailPoint(null, [0.1, Number.POSITIVE_INFINITY, 0.3])).toBe(false);

      const last: [number, number, number] = [0.25, -0.1, 0.14];
      expect(
        shouldAppendActualTrailPoint(last, [0.25 + ACTUAL_TRAIL_MIN_STEP_M * 0.5, -0.1, 0.14])
      ).toBe(false);
      expect(
        shouldAppendActualTrailPoint(last, [0.25 + ACTUAL_TRAIL_MIN_STEP_M * 1.5, -0.1, 0.14])
      ).toBe(true);
    });
  });

  describe('armd default port 8765 & explicit URL override parity', () => {
    it('uses 8765 as the default armd port in adapter, modals, and preflight prompts', async () => {
      const adapter = new ArmdLiveAdapter();
      expect(adapter.getApiBaseUrl()).toBe('http://127.0.0.1:8765');
      expect(adapter.resolveApiUrl('api/v1/observation')).toBe('http://127.0.0.1:8765/api/v1/observation');
      expect(adapter.resolveWsUrl()).toBe('ws://127.0.0.1:8765/api/v1/ws?obs_hz=10');

      const req = deriveRealArmRequirements({
        templateId: 'template_coffee',
        config: { ...getTemplate('template_coffee')!.initialConfig, toolId: 'default' },
        blocks: [{ id: 'p1', kind: 'pick' }, { id: 'pl1', kind: 'place', target: 'primary' }],
      });
      const disconnectedEval = evaluatePreflightChecks({
        requirements: req,
        probe: null,
        sandboxPassed: true,
        safetyAck: false,
      });
      const connItem = disconnectedEval.items.find((i) => i.id === 'connection')!;
      expect(connItem.detailZh).toContain('http://192.168.42.1:8765');
      expect(connItem.detailEn).toContain('http://192.168.42.1:8765');

      await withTestDom(async ({ body }) => {
        const importModal = openCustomAssetImportModal({ onApply: () => {} });
        const importInput = body.querySelector('[data-testid="import-armd-url-input"]') as TestDomNode;
        expect(importInput.value).toBe('http://192.168.42.1:8765');
        expect(importInput.getAttribute('placeholder')).toBe('http://192.168.42.1:8765');
        importModal.close();

        const wiz = openRealArmWizardModal({
          templateId: 'template_coffee',
          config: { ...getTemplate('template_coffee')!.initialConfig, toolId: 'default' },
          scene: { dividerHeightMm: 50, aoiColumnEnabled: false, shuttleMode: 'off', jitterMm: 0, ngRatePct: 0 },
          blocks: [{ id: 'p1', kind: 'pick' }, { id: 'pl1', kind: 'place', target: 'primary' }],
          sandboxPassed: true,
          onExportZip: () => {},
        });
        const wizInput = body.querySelector('[data-testid="wizard-armd-url"]') as TestDomNode;
        expect(wizInput.value).toBe('http://192.168.42.1:8765');
        expect(wizInput.getAttribute('placeholder')).toBe('http://192.168.42.1:8765');
        wiz.close();
      });
    });

    it('preserves explicit :8080 and subpath overrides and keeps HTTP/WS ports consistent', async () => {
      const adapter = new ArmdLiveAdapter();
      adapter.configureEndpoint('http://192.168.42.1:8080/armd-proxy');
      expect(adapter.resolveApiUrl('api/v1/safety/describe')).toBe(
        'http://192.168.42.1:8080/armd-proxy/api/v1/safety/describe'
      );
      expect(adapter.resolveWsUrl()).toBe('ws://192.168.42.1:8080/api/v1/ws?obs_hz=10');
      expect(new URL(adapter.resolveApiUrl('api/v1/safety/describe')).port).toBe(
        new URL(adapter.resolveWsUrl()).port
      );

      adapter.configureEndpoint('https://armd.local:8443/edge');
      expect(adapter.resolveApiUrl('api/v1/observation')).toBe('https://armd.local:8443/edge/api/v1/observation');
      expect(adapter.resolveWsUrl()).toBe('wss://armd.local:8443/api/v1/ws?obs_hz=10');

      await withTestDom(async ({ body }) => {
        const wiz = openRealArmWizardModal({
          templateId: 'template_coffee',
          config: { ...getTemplate('template_coffee')!.initialConfig, toolId: 'default' },
          scene: { dividerHeightMm: 50, aoiColumnEnabled: false, shuttleMode: 'off', jitterMm: 0, ngRatePct: 0 },
          blocks: [{ id: 'p1', kind: 'pick' }, { id: 'pl1', kind: 'place', target: 'primary' }],
          sandboxPassed: true,
          defaultArmdUrl: 'http://192.168.42.1:8080/custom-armd',
          onExportZip: () => {},
        });
        const wizInput = body.querySelector('[data-testid="wizard-armd-url"]') as TestDomNode;
        expect(wizInput.value).toBe('http://192.168.42.1:8080/custom-armd');
        wiz.close();
      });
    });
  });
});
