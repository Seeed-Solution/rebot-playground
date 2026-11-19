import { describe, expect, it } from 'vitest';
import { execFileSync } from 'node:child_process';
import { ArmdLiveAdapter } from '../src/adapters/ArmdLiveAdapter.ts';
import type {
  ArmdDetectionResult,
  ArmdProbeResult,
  CustomSandboxAssetV1,
  JobRunConfig,
  RealArmRequirements,
  SandboxBlock,
} from '../src/adapters/types.ts';
import { getTemplate } from '../src/engine/levels.ts';
import {
  SAMPLE_WORKSHOP_ASSET_JSON,
  buildCliDeployCommands,
  deriveRealArmRequirements,
  evaluatePreflightChecks,
  validateCustomSandboxAsset,
} from '../src/engine/realArmDeploy.ts';
import { validateSandboxPatch } from '../src/engine/sandboxSpec.ts';
import {
  buildDeployProfileJson,
  buildReadmeDeployMd,
  generateSandboxPythonScript,
} from '../src/exporter/zipExporter.ts';
import {
  openCustomAssetImportModal,
  openRealArmWizardModal,
} from '../src/ui/RealArmWizardModal.ts';
import { buildSandboxWorkbench } from '../src/ui/SandboxWorkbench.ts';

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
      apiBaseUrl: 'http://192.168.42.1:8080',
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
        visionTestResult: okVision,
      }).canSyncProfile
    ).toBe(false);

    // 5. Missing pose blocks runFirstCycle but allows teaching
    const missingPoseEval = evaluatePreflightChecks({
      requirements: req,
      probe: { ...healthyProbe, poses: [{ name: 'scan' }] },
      sandboxPassed: true,
      safetyAck: true,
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
        visionTestResult: okVision,
      }).canRunFirstCycle
    ).toBe(false);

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
          json: async () => [{ name: 'scan' }, { name: 'primary' }],
        } as any;
      }
      if (String(url).includes('/api/v1/workspace/keepout')) {
        return { ok: true, status: 200, json: async () => ({ boxes: [] }) } as any;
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
      adapter.configureEndpoint('http://192.168.42.1:8080');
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

      // 3. Real-Arm Wizard enforces safety gates & E-stop
      let estopCount = 0;
      let runCalled = 0;
      const fakeAdapter = {
        configureEndpoint: () => {},
        probeDevice: async (): Promise<ArmdProbeResult> => ({
          reachable: true,
          apiBaseUrl: 'http://192.168.42.1:8080',
          robot: 'b601dm',
          dof: 7,
          capabilities: { poses: true, place: true, grasp: true, keepout: true },
          safety: { physical_estop: true },
          poses: [{ name: 'scan' }, { name: 'primary' }],
          keepoutCount: 0,
          observation: { safety_state: 'idle' },
        }),
        triggerDetection: async (): Promise<ArmdDetectionResult> => ({
          ok: true,
          detections: [{ label: 'cup', score: 0.9, box_norm: [0.3, 0.3, 0.5, 0.5] }],
          allLabels: ['cup'],
        }),
        runSandboxBlocksLive: async () => {
          runCalled += 1;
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

      const wizard = openRealArmWizardModal({
        templateId: 'template_coffee',
        config: { ...tpl.initialConfig, toolId: 'default' },
        scene: { dividerHeightMm: 50, aoiColumnEnabled: false, shuttleMode: 'off', jitterMm: 0, ngRatePct: 0 },
        blocks: [{ id: 'd1', kind: 'detect', vision: 'yolo', targetLabel: 'cup' }, { id: 'p1', kind: 'pick' }, { id: 'pl1', kind: 'place', target: 'primary' }],
        sandboxPassed: true,
        createAdapter: () => fakeAdapter,
        onExportZip: () => {},
      });

      const wizModal = body.querySelector('[data-testid="real-arm-wizard-modal"]')!;
      // Step 4 Run button must be disabled before probing & safety ack
      wizModal.querySelector('[data-testid="wizard-step-4"]')!.click();
      expect(wizModal.querySelector('[data-testid="wizard-run-first-btn"]')!.disabled).toBe(true);

      // Probe in Step 1
      wizModal.querySelector('[data-testid="wizard-step-1"]')!.click();
      wizModal.querySelector('[data-testid="wizard-probe-btn"]')!.click();
      await new Promise((r) => setTimeout(r, 10));

      // Check Step 4 still blocked until safety ack checked
      wizModal.querySelector('[data-testid="wizard-step-4"]')!.click();
      const runBtnBeforeAck = wizModal.querySelector('[data-testid="wizard-run-first-btn"]')!;
      expect(runBtnBeforeAck.disabled).toBe(true);

      const ack = wizModal.querySelector('[data-testid="wizard-safety-ack"]')!;
      ack.checked = true;
      ack.dispatchEvent({ type: 'change' });

      const runBtnReady = wizModal.querySelector('[data-testid="wizard-run-first-btn"]')!;
      expect(runBtnReady.disabled).toBe(false);
      runBtnReady.click();
      await new Promise((r) => setTimeout(r, 10));
      expect(runCalled).toBe(1);

      // E-stop button triggers adapter.emergencyStop()
      wizModal.querySelector('[data-testid="wizard-estop-btn"]')!.click();
      await new Promise((r) => setTimeout(r, 10));
      expect(estopCount).toBe(1);

      wizard.close();
    });
  });
});
