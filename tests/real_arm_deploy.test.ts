import { describe, expect, it } from 'vitest';
import { execFileSync } from 'node:child_process';
import crypto from 'node:crypto';
import fs from 'node:fs';
import path from 'node:path';
import {
  ArmdLiveAdapter,
  CANONICAL_POSE_ROLE_MAP,
  resolveCanonicalPoseName,
  type ArmdPoseBinding,
} from '../src/adapters/ArmdLiveAdapter.ts';
import { computeToolConfigDigestSync } from '../src/adapters/toolDigest.ts';
import type {
  ArmdDetectionResult,
  ArmdProbeResult,
  BundleFile,
  CustomSandboxAssetV1,
  EpisodeRunResult,
  JobRunConfig,
  RealArmRequirements,
  SandboxBlock,
} from '../src/adapters/types.ts';
import {
  ALL_LEVELS,
  EXTENDED_LEVELS,
  LEVELS,
  SANDBOX_TEMPLATES,
  computeFeasibilityAndBom,
  evaluateL7FaultTriage,
  evaluateL7PosePreflight,
  evaluateLevelPass,
  getLevel,
  getTemplate,
  isLiveArmMotionBlockedForLevel,
  type ExtendedLevelSpec,
} from '../src/engine/levels.ts';
import { getLang, setLang, t } from '../src/i18n/index.ts';
import {
  ONBOARDING_STEPS,
  ONBOARDING_STORAGE_KEY,
  OnboardingTour,
  type OnboardingStorageLike,
} from '../src/ui/OnboardingTour.ts';
import {
  MAX_KEEPOUT_BOXES,
  SAMPLE_WORKSHOP_ASSET_JSON,
  armdSceneManifestToCustomAsset,
  buildArmdWasmBundle,
  buildCliDeployCommands,
  cloneCustomSandboxAsset,
  computeEffectiveKeepoutBoxes,
  deriveRealArmRequirements,
  evaluatePreflightChecks,
  fetchAndConvertArmdSceneAsset,
  getArmdBundlePayload,
  inferRequiredHardwareIo,
  normalizeArmdHttpUrl,
  validateCustomSandboxAsset,
} from '../src/engine/realArmDeploy.ts';
import { PhysicsEngineWorker } from '../src/engine/physics.worker.ts';
import {
  blocksToJobConfigPatch,
  clampFirstRunMoveSpeed,
  createSandboxBlock,
  resolveSandboxPoseName,
  validateSandboxBlocks,
  validateSandboxPatch,
  type SandboxBlock as ExtendedSandboxBlock,
} from '../src/engine/sandboxSpec.ts';
import {
  buildDeployProfileJson,
  buildPython38MainPy,
  buildReadmeDeployMd,
  generateSandboxPythonScript,
  renderSandboxPython38Script,
} from '../src/exporter/zipExporter.ts';
import {
  SCHEMA_VERSION,
  STORE_SCHEMA,
  createSandboxStore,
  migrateAndValidateProjectRecord,
} from '../src/storage/sandboxStore.ts';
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

    // m02: Missing activeTool exposes unresolved status; Active Tool Verified requires matching digest;
    // commissioning prompt directs to POST /api/v1/tool/commissioning/confirm (not cockpit button).
    const unresolvedItem = passEval.items.find((i) => i.id === 'tool_match');
    expect(unresolvedItem?.status).toBe('warn');
    expect(unresolvedItem?.titleEn).toContain('Unresolved');

    const stockDigest = computeToolConfigDigestSync({ id: 'default', kind: 'gripper' }, 'b601dm');
    const verifiedEval = evaluatePreflightChecks({
      requirements: req,
      probe: {
        ...healthyProbe,
        activeTool: {
          schema_version: 1,
          id: 'default',
          is_stock: true,
          kind: 'gripper',
          tcp_offset_m: [0, 0, 0],
          config_digest: stockDigest,
          pack_digest: null,
          commissioning_required: false,
        },
      },
      sandboxPassed: true,
      safetyAck: true,
      profileSynced: true,
      visionTestResult: okVision,
    });
    expect(verifiedEval.items.find((i) => i.id === 'tool_match')).toMatchObject({
      status: 'pass',
      titleEn: 'Active Tool Verified',
    });

    const digestMismatchEval = evaluatePreflightChecks({
      requirements: req,
      probe: {
        ...healthyProbe,
        activeTool: {
          schema_version: 1,
          id: 'default',
          is_stock: true,
          kind: 'gripper',
          tcp_offset_m: [0, 0, 0],
          config_digest: 'v1:' + '0'.repeat(64),
          pack_digest: null,
          commissioning_required: false,
        },
      },
      sandboxPassed: true,
      safetyAck: true,
      profileSynced: true,
      visionTestResult: okVision,
    });
    expect(digestMismatchEval.canTeachPoses).toBe(false);
    expect(digestMismatchEval.blockers.find((i) => i.id === 'tool_match')?.titleEn).toBe(
      'Active Tool Digest Mismatch'
    );

    const nonStockNoBundleDigest = evaluatePreflightChecks({
      requirements: { ...req, toolId: 'custom_jaw' },
      probe: {
        ...healthyProbe,
        activeTool: {
          schema_version: 1,
          id: 'custom_jaw',
          is_stock: false,
          kind: 'gripper',
          tcp_offset_m: [0.02, 0, 0],
          config_digest: 'v1:' + 'a'.repeat(64),
          pack_digest: null,
          commissioning_required: false,
        },
      },
      sandboxPassed: true,
      safetyAck: true,
      profileSynced: true,
      visionTestResult: okVision,
    });
    const unverifiedItem = nonStockNoBundleDigest.items.find((i) => i.id === 'tool_match');
    expect(unverifiedItem?.status).toBe('warn');
    expect(unverifiedItem?.titleEn).not.toBe('Active Tool Verified');
    expect(unverifiedItem?.titleEn).toContain('Unverified');

    const commissioningEval = evaluatePreflightChecks({
      requirements: { ...req, toolId: 'custom_jaw' },
      probe: {
        ...healthyProbe,
        activeTool: {
          schema_version: 1,
          id: 'custom_jaw',
          is_stock: false,
          kind: 'gripper',
          tcp_offset_m: [0.02, 0, 0],
          config_digest: 'v1:' + 'a'.repeat(64),
          pack_digest: null,
          commissioning_required: true,
        },
      },
      sandboxPassed: true,
      safetyAck: true,
      profileSynced: true,
      visionTestResult: okVision,
    });
    const commItem = commissioningEval.items.find((i) => i.id === 'tool_commissioning');
    expect(commItem?.status).toBe('block');
    expect(commItem?.detailEn).toContain('/api/v1/tool/commissioning/confirm');
    expect(commItem?.detailEn).not.toContain('cockpit');
    expect(commItem?.fixEn).toContain('/api/v1/tool/commissioning/confirm');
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
            active_tool: {
              schema_version: 1,
              id: 'default',
              is_stock: true,
              kind: 'gripper',
              tcp_offset_m: [0, 0, 0],
              config_digest: computeToolConfigDigestSync({ id: 'default', kind: 'gripper' }, 'b601dm'),
              pack_digest: null,
              commissioning_required: false,
            },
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
      const mockPoses = [
        { name: 'pick_target', pose_id: '01JPICK0000000000000000001', content_sha256: '1'.repeat(64), joint_names: ['j1', 'j2', 'j3', 'j4', 'j5', 'j6', 'gripper'], stale: null },
        { name: 'scan', pose_id: '01JSCAN0000000000000000002', content_sha256: '2'.repeat(64), joint_names: ['j1', 'j2', 'j3', 'j4', 'j5', 'j6', 'gripper'], stale: null },
        { name: 'primary', pose_id: '01JPRIM0000000000000000003', content_sha256: '3'.repeat(64), joint_names: ['j1', 'j2', 'j3', 'j4', 'j5', 'j6', 'gripper'], stale: null },
        { name: 'home', pose_id: '01JHOME0000000000000000004', content_sha256: '4'.repeat(64), joint_names: ['j1', 'j2', 'j3', 'j4', 'j5', 'j6', 'gripper'], stale: null },
      ];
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
          poses: mockPoses,
          keepoutCount: syncedKeepouts.length,
          observation: { safety_state: 'idle' },
        }),
        savePose: async (name: string) => {
          const found = mockPoses.find((p) => p.name === name)!;
          return { pose_id: found.pose_id, content_sha256: found.content_sha256, name };
        },
        listPoses: async () => mockPoses,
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

      // Step 3: verify scan, primary, home poses before Step 4 run
      wizModal.querySelector('[data-testid="wizard-step-3"]')!.click();
      wizModal.querySelector('[data-testid="wizard-pose-save-scan"]')!.click();
      await new Promise((r) => setTimeout(r, 15));
      wizModal.querySelector('[data-testid="wizard-pose-save-primary"]')!.click();
      await new Promise((r) => setTimeout(r, 15));
      wizModal.querySelector('[data-testid="wizard-pose-save-home"]')!.click();
      await new Promise((r) => setTimeout(r, 15));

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

      // R5-5: RealArmWizardModal shows real error banner (never "Emergency stop triggered by operator.") when emergencyStop() rejects
      const failEstops: Array<{ err: any; expectText: string }> = [
        { err: Object.assign(new Error('Emergency stop failed: Unauthorized'), { code: 'OPERATOR_REQUIRED' }), expectText: 'OPERATOR_REQUIRED' },
        { err: Object.assign(new Error('Emergency stop failed: HTTP 500'), { code: 'ESTOP_FAILED' }), expectText: 'ESTOP_FAILED' },
      ];
      for (const tc of failEstops) {
        const errAdapter = {
          ...fakeAdapter,
          emergencyStop: async () => {
            throw tc.err;
          },
        } as unknown as ArmdLiveAdapter;
        const errWiz = openRealArmWizardModal({
          templateId: 'template_coffee',
          config: { ...tpl.initialConfig, toolId: 'default', keepoutActive: true },
          scene: { dividerHeightMm: 50, aoiColumnEnabled: false, shuttleMode: 'off', jitterMm: 0, ngRatePct: 0 },
          blocks: [{ id: 'd1', kind: 'detect', vision: 'yolo', targetLabel: 'cup' }],
          baseKeepoutBoxes: baseBoxes,
          sandboxPassed: true,
          createAdapter: () => errAdapter,
          onExportZip: () => {},
        });
        const errModal = body.querySelector('[data-testid="real-arm-wizard-modal"]')!;
        errModal.querySelector('[data-testid="wizard-estop-btn"]')!.click();
        await new Promise((r) => setTimeout(r, 15));
        const banner = errModal.querySelector('[data-testid="wizard-action-error"]');
        expect(banner).not.toBeNull();
        expect(banner!.textContent).toContain(tc.expectText);
        expect(banner!.textContent).not.toContain('Emergency stop triggered by operator');
        errWiz.close();
      }

      // R6 M6: Aborted run finishing with CANCELLED after E-stop failure MUST NOT overwrite E-stop failure banner
      let releaseAbortedCycle: (() => void) | null = null;
      const raceAdapter = {
        ...fakeAdapter,
        runSandboxBlocksLive: async (_blocks: any, _cfg: any, runOpts: any) => {
          await new Promise<void>((res) => {
            releaseAbortedCycle = res;
          });
          expect(runOpts?.signal?.aborted).toBe(true);
          return {
            success: false,
            code: 'CANCELLED',
            message: 'Execution aborted by user.',
            cycleTimeS: 0.1,
            simTimeS: 0.1,
            stagesCompleted: {},
            collisionOccurred: false,
            torqueHoldOccurred: false,
            finalIo: {},
          };
        },
        emergencyStop: async () => {
          throw Object.assign(new Error('Emergency stop failed: HTTP 500'), { code: 'ESTOP_FAILED' });
        },
      } as unknown as ArmdLiveAdapter;
      const raceWiz = openRealArmWizardModal({
        templateId: 'template_coffee',
        config: { ...tpl.initialConfig, toolId: 'default', keepoutActive: true },
        scene: { dividerHeightMm: 50, aoiColumnEnabled: false, shuttleMode: 'off', jitterMm: 0, ngRatePct: 0 },
        blocks: [{ id: 'd1', kind: 'detect', vision: 'yolo', targetLabel: 'cup' }],
        baseKeepoutBoxes: baseBoxes,
        sandboxPassed: true,
        createAdapter: () => raceAdapter,
        onExportZip: () => {},
      });
      const raceModal = body.querySelector('[data-testid="real-arm-wizard-modal"]')!;
      raceModal.querySelector('[data-testid="wizard-step-1"]')!.click();
      raceModal.querySelector('[data-testid="wizard-probe-btn"]')!.click();
      await new Promise((r) => setTimeout(r, 15));
      raceModal.querySelector('[data-testid="wizard-step-2"]')!.click();
      raceModal.querySelector('[data-testid="wizard-sync-btn"]')!.click();
      await new Promise((r) => setTimeout(r, 15));
      raceModal.querySelector('[data-testid="wizard-step-3"]')!.click();
      raceModal.querySelector('[data-testid="wizard-pose-save-scan"]')!.click();
      await new Promise((r) => setTimeout(r, 15));
      raceModal.querySelector('[data-testid="wizard-step-4"]')!.click();
      const raceAck = raceModal.querySelector('[data-testid="wizard-safety-ack"]')!;
      raceAck.checked = true;
      raceAck.dispatchEvent({ type: 'change' });
      raceModal.querySelector('[data-testid="wizard-run-first-btn"]')!.click();
      await new Promise((r) => setTimeout(r, 15));
      raceModal.querySelector('[data-testid="wizard-estop-btn"]')!.click();
      await new Promise((r) => setTimeout(r, 15));
      releaseAbortedCycle?.();
      await new Promise((r) => setTimeout(r, 15));
      const raceBanner = raceModal.querySelector('[data-testid="wizard-action-error"]');
      expect(raceBanner).not.toBeNull();
      expect(raceBanner!.textContent).toContain('ESTOP_FAILED');
      expect(raceBanner!.textContent).not.toContain('CANCELLED');
      raceWiz.close();

      // R7 M4 + B2: Pending E-stop from run A MUST NOT clear runningFirstCycle after run B starts;
      // and E-stop aborts an active pose preview (moveToPose receives signal.aborted === true).
      let releaseEstopM4: (() => void) | null = null;
      let releaseRunB: (() => void) | null = null;
      let runCountM4 = 0;
      let capturedPoseSignal: AbortSignal | undefined;
      let releasePosePreview: (() => void) | null = null;
      const r7Adapter = {
        ...fakeAdapter,
        moveToPose: async (_name: string, _speed?: number, mOpts?: any) => {
          capturedPoseSignal = mOpts?.signal;
          await new Promise<void>((res) => {
            releasePosePreview = res;
          });
          return { ok: true };
        },
        runSandboxBlocksLive: async () => {
          runCountM4 += 1;
          if (runCountM4 === 1) {
            return {
              success: false,
              code: 'CANCELLED',
              message: 'Execution aborted by user.',
              cycleTimeS: 0.05,
              simTimeS: 0.05,
              stagesCompleted: {},
              collisionOccurred: false,
              torqueHoldOccurred: false,
              finalIo: {},
            };
          }
          await new Promise<void>((res) => {
            releaseRunB = res;
          });
          return {
            success: true,
            code: null,
            cycleTimeS: 0.1,
            simTimeS: 0.1,
            stagesCompleted: { returned_home: true },
            collisionOccurred: false,
            torqueHoldOccurred: false,
            finalIo: {},
          };
        },
        emergencyStop: async () => {
          await new Promise<void>((res) => {
            releaseEstopM4 = res;
          });
        },
      } as unknown as ArmdLiveAdapter;
      const r7Wiz = openRealArmWizardModal({
        templateId: 'template_coffee',
        config: { ...tpl.initialConfig, toolId: 'default', keepoutActive: true },
        scene: { dividerHeightMm: 50, aoiColumnEnabled: false, shuttleMode: 'off', jitterMm: 0, ngRatePct: 0 },
        blocks: [{ id: 'd1', kind: 'detect', vision: 'yolo', targetLabel: 'cup' }],
        baseKeepoutBoxes: baseBoxes,
        sandboxPassed: true,
        createAdapter: () => r7Adapter,
        onExportZip: () => {},
      });
      const r7Modal = body.querySelector('[data-testid="real-arm-wizard-modal"]')!;
      r7Modal.querySelector('[data-testid="wizard-step-1"]')!.click();
      r7Modal.querySelector('[data-testid="wizard-probe-btn"]')!.click();
      await new Promise((r) => setTimeout(r, 15));
      r7Modal.querySelector('[data-testid="wizard-step-2"]')!.click();
      r7Modal.querySelector('[data-testid="wizard-sync-btn"]')!.click();
      await new Promise((r) => setTimeout(r, 15));
      r7Modal.querySelector('[data-testid="wizard-step-3"]')!.click();
      r7Modal.querySelector('[data-testid="wizard-pose-save-scan"]')!.click();
      await new Promise((r) => setTimeout(r, 15));
      r7Modal.querySelector('[data-testid="wizard-pose-save-home"]')!.click();
      await new Promise((r) => setTimeout(r, 15));

      // B2 UI: Pose preview passes AbortSignal that E-stop aborts immediately
      r7Modal.querySelector('[data-testid="wizard-pose-move-scan"]')!.click();
      await new Promise((r) => setTimeout(r, 10));
      expect(capturedPoseSignal).toBeDefined();
      expect(capturedPoseSignal?.aborted).toBe(false);
      r7Modal.querySelector('[data-testid="wizard-estop-btn"]')!.click();
      expect(capturedPoseSignal?.aborted).toBe(true);
      releaseEstopM4?.();
      releasePosePreview?.();
      await new Promise((r) => setTimeout(r, 15));

      // M4 UI: Run A -> click E-stop (held) -> Run A settles & user starts Run B -> E-stop A resolves -> Run B stays runningFirstCycle=true!
      r7Modal.querySelector('[data-testid="wizard-step-4"]')!.click();
      const r7Ack = r7Modal.querySelector('[data-testid="wizard-safety-ack"]')!;
      r7Ack.checked = true;
      r7Ack.dispatchEvent({ type: 'change' });
      expect((r7Modal.querySelector('[data-testid="wizard-run-first-btn"]') as any).disabled).toBe(false);
      r7Modal.querySelector('[data-testid="wizard-run-first-btn"]')!.click();
      await new Promise((r) => setTimeout(r, 15));
      expect(runCountM4).toBe(1);
      r7Modal.querySelector('[data-testid="wizard-estop-btn"]')!.click();
      await new Promise((r) => setTimeout(r, 15));
      // Run A resolved CANCELLED, so button is enabled to start Run B while E-stop A HTTP is still pending
      expect((r7Modal.querySelector('[data-testid="wizard-run-first-btn"]') as any).disabled).toBe(false);
      r7Modal.querySelector('[data-testid="wizard-run-first-btn"]')!.click();
      await new Promise((r) => setTimeout(r, 15));
      expect(runCountM4).toBe(2);
      expect((r7Modal.querySelector('[data-testid="wizard-run-first-btn"]') as any).disabled).toBe(true);
      // Delayed E-stop A HTTP completes -> MUST NOT clear runningFirstCycle for active Run B
      releaseEstopM4?.();
      await new Promise((r) => setTimeout(r, 15));
      expect((r7Modal.querySelector('[data-testid="wizard-run-first-btn"]') as any).disabled).toBe(true);
      releaseRunB?.();
      await new Promise((r) => setTimeout(r, 15));
      expect((r7Modal.querySelector('[data-testid="wizard-run-first-btn"]') as any).disabled).toBe(false);

      // R8 M3: Stale E-stop callback after newer Run B starts or after newer E-stop click MUST NOT overwrite actionError/estopErrorSeq/runningFirstCycle
      let estopModeM3: 'hold_fail_a' | 'ok_b' = 'hold_fail_a';
      let releaseEstopA: ((err: any) => void) | null = null;
      let runFailB = false;
      const m3Adapter = {
        ...fakeAdapter,
        runSandboxBlocksLive: async () => {
          if (runFailB) {
            return {
              success: false,
              code: 'TARGET_LOST',
              message: 'Run B failed with TARGET_LOST',
              cycleTimeS: 0.05,
              simTimeS: 0.05,
              stagesCompleted: {},
              collisionOccurred: false,
              torqueHoldOccurred: false,
              finalIo: {},
            };
          }
          await new Promise<void>(() => {
            // stays active while E-stop is tested
          });
          return {} as any;
        },
        emergencyStop: async () => {
          if (estopModeM3 === 'hold_fail_a') {
            await new Promise<void>((_res, rej) => {
              releaseEstopA = rej;
            });
          }
        },
      } as unknown as ArmdLiveAdapter;
      const m3Wiz = openRealArmWizardModal({
        templateId: 'template_coffee',
        config: { ...tpl.initialConfig, toolId: 'default', keepoutActive: true },
        scene: { dividerHeightMm: 50, aoiColumnEnabled: false, shuttleMode: 'off', jitterMm: 0, ngRatePct: 0 },
        blocks: [{ id: 'd1', kind: 'detect', vision: 'yolo', targetLabel: 'cup' }],
        baseKeepoutBoxes: baseBoxes,
        sandboxPassed: true,
        createAdapter: () => m3Adapter,
        onExportZip: () => {},
      });
      const m3Modal = body.querySelector('[data-testid="real-arm-wizard-modal"]')!;
      m3Modal.querySelector('[data-testid="wizard-step-1"]')!.click();
      m3Modal.querySelector('[data-testid="wizard-probe-btn"]')!.click();
      await new Promise((r) => setTimeout(r, 15));
      m3Modal.querySelector('[data-testid="wizard-step-2"]')!.click();
      m3Modal.querySelector('[data-testid="wizard-sync-btn"]')!.click();
      await new Promise((r) => setTimeout(r, 15));
      m3Modal.querySelector('[data-testid="wizard-step-3"]')!.click();
      m3Modal.querySelector('[data-testid="wizard-pose-save-scan"]')!.click();
      await new Promise((r) => setTimeout(r, 15));
      m3Modal.querySelector('[data-testid="wizard-pose-save-home"]')!.click();
      await new Promise((r) => setTimeout(r, 15));
      m3Modal.querySelector('[data-testid="wizard-step-4"]')!.click();
      const m3Ack = m3Modal.querySelector('[data-testid="wizard-safety-ack"]')!;
      m3Ack.checked = true;
      m3Ack.dispatchEvent({ type: 'change' });

      // Case A: Click E-stop 1 (held/rejected) -> click E-stop 2 (succeeds immediately) -> delayed E-stop 1 MUST NOT overwrite ESTOP banner!
      m3Modal.querySelector('[data-testid="wizard-estop-btn"]')!.click();
      await new Promise((r) => setTimeout(r, 10));
      const rejectClick1 = releaseEstopA;
      releaseEstopA = null;
      estopModeM3 = 'ok_b';
      m3Modal.querySelector('[data-testid="wizard-estop-btn"]')!.click();
      await new Promise((r) => setTimeout(r, 15));
      expect(m3Modal.querySelector('[data-testid="wizard-action-error"]')?.textContent).toContain('ESTOP');
      rejectClick1?.(Object.assign(new Error('Stale E-stop 1 failed'), { code: 'ESTOP_FAILED' }));
      await new Promise((r) => setTimeout(r, 15));
      expect(m3Modal.querySelector('[data-testid="wizard-action-error"]')?.textContent).toContain('ESTOP');
      expect(m3Modal.querySelector('[data-testid="wizard-action-error"]')?.textContent).not.toContain('ESTOP_FAILED');

      // Case B: Start Run A -> click E-stop (held) -> start failing Run B -> delayed E-stop A MUST NOT overwrite Run B's TARGET_LOST!
      estopModeM3 = 'hold_fail_a';
      m3Modal.querySelector('[data-testid="wizard-estop-btn"]')!.click();
      await new Promise((r) => setTimeout(r, 10));
      const rejectStaleEstop = releaseEstopA;
      runFailB = true;
      m3Modal.querySelector('[data-testid="wizard-run-first-btn"]')!.click();
      await new Promise((r) => setTimeout(r, 15));
      expect(m3Modal.querySelector('[data-testid="wizard-action-error"]')?.textContent).toContain('TARGET_LOST');
      rejectStaleEstop?.(Object.assign(new Error('Old E-stop rejected late'), { code: 'ESTOP_FAILED' }));
      await new Promise((r) => setTimeout(r, 15));
      expect(m3Modal.querySelector('[data-testid="wizard-action-error"]')?.textContent).toContain('TARGET_LOST');
      expect(m3Modal.querySelector('[data-testid="wizard-action-error"]')?.textContent).not.toContain('ESTOP_FAILED');

      m3Wiz.close();
      r7Wiz.close();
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
        if (u.includes('/api/v1/observation')) {
          return {
            ok: true,
            status: 200,
            json: async () => ({ epoch_id: 1, t: 0, safety_state: 'idle', q: [0, 0, 0, 0, 0, 0, 0] }),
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
        // Blocker 2: both export buttons are disabled until required workflow poses are verified
        expect((body.querySelector('[data-testid="wizard-cli-export-btn"]') as TestDomNode).disabled).toBe(true);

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
        if (u.includes('/api/v1/safety/describe')) {
          return {
            ok: true,
            status: 200,
            json: async () => ({ device: { follower: 'sim', dof: 7 } }),
          } as Response;
        }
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

      const mockPoses2 = [
        { name: 'pick_target', pose_id: '01JPICK0000000000000000001', content_sha256: '1'.repeat(64), joint_names: ['j1', 'j2', 'j3', 'j4', 'j5', 'j6', 'gripper'], stale: null },
        { name: 'scan', pose_id: '01JSCAN0000000000000000002', content_sha256: '2'.repeat(64), joint_names: ['j1', 'j2', 'j3', 'j4', 'j5', 'j6', 'gripper'], stale: null },
        { name: 'primary', pose_id: '01JPRIM0000000000000000003', content_sha256: '3'.repeat(64), joint_names: ['j1', 'j2', 'j3', 'j4', 'j5', 'j6', 'gripper'], stale: null },
        { name: 'home', pose_id: '01JHOME0000000000000000004', content_sha256: '4'.repeat(64), joint_names: ['j1', 'j2', 'j3', 'j4', 'j5', 'j6', 'gripper'], stale: null },
      ];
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
          poses: mockPoses2,
          keepoutCount: 0,
          observation: { safety_state: 'idle' },
        }),
        savePose: async (name: string) => {
          const found = mockPoses2.find((p) => p.name === name)!;
          return { pose_id: found.pose_id, content_sha256: found.content_sha256, name };
        },
        listPoses: async () => mockPoses2,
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
      modal.querySelector('[data-testid="wizard-step-3"]')!.click();
      modal.querySelector('[data-testid="wizard-pose-save-pick_target"]')!.click();
      await new Promise((r) => setTimeout(r, 15));
      modal.querySelector('[data-testid="wizard-pose-save-primary"]')!.click();
      await new Promise((r) => setTimeout(r, 15));
      modal.querySelector('[data-testid="wizard-pose-save-home"]')!.click();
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
                  config_digest: computeToolConfigDigestSync({ id: 'default', kind: 'gripper' }, 'b601dm'),
                  pack_digest: null,
                  commissioning_required: false,
                },
              }),
            } as Response;
          }
          if (u.includes('/api/v1/sandbox/state') || u.includes('/api/v1/observation')) {
            return { ok: true, status: 200, json: async () => ({ epoch_id: 1, positions: [0, 0, 0, 0, 0, 0, 0] }) } as Response;
          }
          if (u.includes('/api/v1/workspace/keepout')) {
            return { ok: true, status: 200, json: async () => ({ boxes: [], revision: 1 }) } as Response;
          }
          if (u.includes('/api/v1/observation')) {
          return {
            ok: true,
            status: 200,
            json: async () => ({ epoch_id: 1, t: 0, safety_state: 'idle', q: [0, 0, 0, 0, 0, 0, 0] }),
          } as Response;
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
          if (u.includes('/api/v1/safety/describe')) {
            return {
              ok: true,
              status: 200,
              json: async () => ({ device: { follower: 'sim', dof: 7 } }),
            } as Response;
          }
          if (u.includes('/api/v1/sandbox/state') || u.includes('/api/v1/observation')) {
            return { ok: true, status: 200, json: async () => ({ mode: 'sim', active_tool: 'default', epoch_id: 1, positions: [0, 0, 0, 0, 0, 0, 0] }) } as Response;
          }
          if (u.includes('/api/v1/workspace/keepout')) {
            return { ok: true, status: 200, json: async () => ({ boxes: [], revision: 1 }) } as Response;
          }
          if (u.includes('/api/v1/observation')) {
          return {
            ok: true,
            status: 200,
            json: async () => ({ epoch_id: 1, t: 0, safety_state: 'idle', q: [0, 0, 0, 0, 0, 0, 0] }),
          } as Response;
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
                  config_digest: computeToolConfigDigestSync({ id: 'default', kind: 'gripper' }, 'b601dm'),
                  pack_digest: null,
                  commissioning_required: false,
                },
              }),
            } as Response;
          }
          if (u.includes('/api/v1/sandbox/state') || u.includes('/api/v1/observation')) {
            return { ok: true, status: 200, json: async () => ({ epoch_id: 1, positions: [0, 0, 0, 0, 0, 0, 0] }) } as Response;
          }
          if (u.includes('/api/v1/workspace/keepout')) {
            return { ok: true, status: 200, json: async () => ({ boxes: [], revision: 1 }) } as Response;
          }
          if (u.includes('/api/v1/observation')) {
          return {
            ok: true,
            status: 200,
            json: async () => ({ epoch_id: 1, t: 0, safety_state: 'idle', q: [0, 0, 0, 0, 0, 0, 0] }),
          } as Response;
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
          if (u.includes('/api/v1/observation')) {
          return {
            ok: true,
            status: 200,
            json: async () => ({ epoch_id: 1, t: 0, safety_state: 'idle', q: [0, 0, 0, 0, 0, 0, 0] }),
          } as Response;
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
                  config_digest: computeToolConfigDigestSync({ id: 'default', kind: 'gripper' }, 'b601dm'),
                  pack_digest: null,
                  commissioning_required: false,
                },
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
          if (u.includes('/api/v1/observation')) {
          return {
            ok: true,
            status: 200,
            json: async () => ({ epoch_id: 1, t: 0, safety_state: 'idle', q: [0, 0, 0, 0, 0, 0, 0] }),
          } as Response;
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
          if (u.includes('/api/v1/observation')) {
          return {
            ok: true,
            status: 200,
            json: async () => ({ epoch_id: 1, t: 0, safety_state: 'idle', q: [0, 0, 0, 0, 0, 0, 0] }),
          } as Response;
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
          if (u.includes('/api/v1/observation')) {
          return {
            ok: true,
            status: 200,
            json: async () => ({ epoch_id: 1, t: 0, safety_state: 'idle', q: [0, 0, 0, 0, 0, 0, 0] }),
          } as Response;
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
          if (u.includes('/api/v1/observation')) {
          return {
            ok: true,
            status: 200,
            json: async () => ({ epoch_id: 1, t: 0, safety_state: 'idle', q: [0, 0, 0, 0, 0, 0, 0] }),
          } as Response;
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
          if (u.includes('/api/v1/observation')) {
          return {
            ok: true,
            status: 200,
            json: async () => ({ epoch_id: 1, t: 0, safety_state: 'idle', q: [0, 0, 0, 0, 0, 0, 0] }),
          } as Response;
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
          if (u.includes('/api/v1/observation')) {
          return {
            ok: true,
            status: 200,
            json: async () => ({ epoch_id: 1, t: 0, safety_state: 'idle', q: [0, 0, 0, 0, 0, 0, 0] }),
          } as Response;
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
          if (u.includes('api/v1/observation/schema')) {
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
                  config_digest: computeToolConfigDigestSync({ id: 'default', kind: 'gripper' }, 'b601dm'),
                  pack_digest: null,
                  commissioning_required: false,
                },
              }),
            } as Response;
          }
          if (u.includes('api/v1/observation')) {
            return { ok: true, status: 200, json: async () => ({ epoch_id: 1, positions: [0, 0, 0, 0, 0, 0, 0] }) } as Response;
          }
          if (u.includes('/api/v1/observation')) {
          return {
            ok: true,
            status: 200,
            json: async () => ({ epoch_id: 1, t: 0, safety_state: 'idle', q: [0, 0, 0, 0, 0, 0, 0] }),
          } as Response;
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
          if (u.includes('/api/v1/observation')) {
          return {
            ok: true,
            status: 200,
            json: async () => ({ epoch_id: 1, t: 0, safety_state: 'idle', q: [0, 0, 0, 0, 0, 0, 0] }),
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
          if (u.includes('/api/v1/observation')) {
          return {
            ok: true,
            status: 200,
            json: async () => ({ epoch_id: 1, t: 0, safety_state: 'idle', q: [0, 0, 0, 0, 0, 0, 0] }),
          } as Response;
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
          if (u.includes('/api/v1/observation')) {
          return {
            ok: true,
            status: 200,
            json: async () => ({ epoch_id: 1, t: 0, safety_state: 'idle', q: [0, 0, 0, 0, 0, 0, 0] }),
          } as Response;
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
      expect(adapter.resolveWsUrl()).toBe('ws://127.0.0.1:8765/api/v1/ws?obs_hz=10&auth=explicit');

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
      expect(adapter.resolveWsUrl()).toBe('ws://192.168.42.1:8080/armd-proxy/api/v1/ws?obs_hz=10&auth=explicit');
      expect(new URL(adapter.resolveApiUrl('api/v1/safety/describe')).port).toBe(
        new URL(adapter.resolveWsUrl()).port
      );

      adapter.configureEndpoint('https://armd.local:8443/edge');
      expect(adapter.resolveApiUrl('api/v1/observation')).toBe('https://armd.local:8443/edge/api/v1/observation');
      expect(adapter.resolveWsUrl()).toBe('wss://armd.local:8443/edge/api/v1/ws?obs_hz=10&auth=explicit');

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

  describe('P0-3 (Contract A.2 + A.4): Bearer Session Isolation, auth_ack, content_sha256 Pose Binding & Two-Phase Preflight', () => {
    it('sends set_cookie: false on unlock, Bearer on authenticated HTTP calls & lock, and isolates endpoint switching', async () => {
      const origFetch = globalThis.fetch;
      const origWs = (globalThis as any).WebSocket;
      const calls: Array<{ url: string; method: string; authHeader: string | null; body?: any }> = [];

      (globalThis as any).WebSocket = undefined;
      globalThis.fetch = (async (url: RequestInfo | URL, init?: RequestInit) => {
        const u = String(url);
        const method = init?.method || 'GET';
        const hdrs = (init?.headers ?? {}) as Record<string, string>;
        const authHeader = hdrs.Authorization ?? hdrs.authorization ?? null;
        let parsedBody: any = undefined;
        if (typeof init?.body === 'string') {
          try {
            parsedBody = JSON.parse(init.body);
          } catch {
            parsedBody = init.body;
          }
        }
        calls.push({ url: u, method, authHeader, body: parsedBody });

        if (u.endsWith('/api/v1/auth/unlock')) {
          return {
            ok: true,
            status: 200,
            json: async () => ({
              role: 'operator',
              token: u.includes('192.168.42.10') ? 'tok_ep1_secret' : 'tok_ep2_secret',
              expires_in_s: 1800,
            }),
          } as Response;
        }
        if (u.endsWith('/api/v1/auth/lock')) {
          return { ok: true, status: 200, json: async () => ({ role: 'program' }) } as Response;
        }
        if (u.includes('/api/v1/poses')) {
          return { ok: true, status: 200, json: async () => ({ poses: [], revision: 1 }) } as Response;
        }
        if (u.includes('/api/v1/detection/trigger')) {
          return { ok: true, status: 200, json: async () => ({ detections: [] }) } as Response;
        }
        if (u.includes('/api/v1/observation')) {
          return {
            ok: true,
            status: 200,
            json: async () => ({ epoch_id: 1, t: 0, safety_state: 'idle', q: [0, 0, 0, 0, 0, 0, 0] }),
          } as Response;
        }
        return { ok: true, status: 200, json: async () => ({}) } as Response;
      }) as typeof fetch;

      try {
        const adapter = new ArmdLiveAdapter();
        adapter.configureEndpoint('http://192.168.42.10:8765');
        const genBefore = adapter.getSocketGeneration();

        const unlockRes = await adapter.unlockOperator('123456');
        expect(unlockRes.ok).toBe(true);
        expect(unlockRes.role).toBe('operator');
        expect(adapter.getOperatorToken()).toBe('tok_ep1_secret');

        const unlockCall = calls.find((c) => c.url.endsWith('/api/v1/auth/unlock'));
        expect(unlockCall?.method).toBe('POST');
        expect(unlockCall?.body).toEqual({ pin: '123456', set_cookie: false });

        await adapter.listPoses();
        await adapter.triggerDetection({ minScore: 0.3 });
        const ep1AuthedCalls = calls.filter(
          (c) => c.url.startsWith('http://192.168.42.10:8765/') && !c.url.endsWith('/auth/unlock')
        );
        expect(ep1AuthedCalls.length).toBeGreaterThanOrEqual(2);
        for (const c of ep1AuthedCalls) {
          expect(c.authHeader).toBe('Bearer tok_ep1_secret');
        }

        // Switch endpoint: immediately clears local token, bumps socketGeneration,
        // sends POST /api/v1/auth/lock with oldToken ONLY to oldEndpoint, NEVER sends oldToken to newEndpoint
        adapter.configureEndpoint('http://192.168.42.20:8765');
        expect(adapter.getOperatorToken()).toBeNull();
        expect(adapter.getAuthState().role).toBe('program');
        expect(adapter.isWsOperatorAuthenticated()).toBe(false);
        expect(adapter.getSocketGeneration()).toBeGreaterThan(genBefore);

        await new Promise((r) => setTimeout(r, 10));
        const lockCalls = calls.filter((c) => c.url.endsWith('/api/v1/auth/lock'));
        expect(lockCalls).toHaveLength(1);
        expect(lockCalls[0].url).toBe('http://192.168.42.10:8765/api/v1/auth/lock');
        expect(lockCalls[0].method).toBe('POST');
        expect(lockCalls[0].authHeader).toBe('Bearer tok_ep1_secret');

        await adapter.listPoses();
        const ep2Calls = calls.filter((c) => c.url.startsWith('http://192.168.42.20:8765/'));
        expect(ep2Calls.length).toBeGreaterThanOrEqual(1);
        for (const c of ep2Calls) {
          expect(c.authHeader).toBeNull();
        }
        expect(calls.some((c) => c.url.includes('192.168.42.20') && c.authHeader === 'Bearer tok_ep1_secret')).toBe(
          false
        );

        // Explicit lockOperator on new endpoint sends Bearer token and clears local state
        await adapter.unlockOperator('654321');
        expect(adapter.getOperatorToken()).toBe('tok_ep2_secret');
        await adapter.lockOperator();
        expect(adapter.getOperatorToken()).toBeNull();
        const ep2Lock = calls.find(
          (c) => c.url === 'http://192.168.42.20:8765/api/v1/auth/lock'
        );
        expect(ep2Lock?.authHeader).toBe('Bearer tok_ep2_secret');

        await adapter.destroy();
      } finally {
        globalThis.fetch = origFetch;
        (globalThis as any).WebSocket = origWs;
      }
    });

    it('rejects/ignores stale WS auth_ack (mismatched seq, socketGeneration, or non-operator role) and accepts exact match', async () => {
      const origFetch = globalThis.fetch;
      const origWs = (globalThis as any).WebSocket;
      const wsInstances: any[] = [];

      class ControlledWs {
        static OPEN = 1;
        readyState = 1;
        onopen: (() => void) | null = null;
        onmessage: ((e: { data: string }) => void) | null = null;
        onerror: (() => void) | null = null;
        onclose: (() => void) | null = null;
        sent: any[] = [];
        constructor(public url: string) {
          wsInstances.push(this);
          setTimeout(() => this.onopen?.(), 0);
        }
        send(raw: string) {
          this.sent.push(JSON.parse(raw));
        }
        emit(obj: any) {
          this.onmessage?.({ data: JSON.stringify(obj) });
        }
        close() {
          this.readyState = 3;
        }
      }

      (globalThis as any).WebSocket = ControlledWs;
      globalThis.fetch = (async (url: RequestInfo | URL) => {
        const u = String(url);
        if (u.endsWith('/api/v1/auth/unlock')) {
          return {
            ok: true,
            status: 200,
            json: async () => ({ role: 'operator', token: 'ws_tok_1', expires_in_s: 1800 }),
          } as Response;
        }
        if (u.endsWith('/api/v1/auth/lock')) {
          return { ok: true, status: 200, json: async () => ({ role: 'program' }) } as Response;
        }
        if (u.includes('/api/v1/safety/describe')) {
          return {
            ok: true,
            status: 200,
            json: async () => ({ hardware: { operator_auth_enforced: true } }),
          } as Response;
        }
        if (u.includes('/api/v1/observation')) {
          return {
            ok: true,
            status: 200,
            json: async () => ({ epoch_id: 1, t: 0, safety_state: 'idle', q: [0, 0, 0, 0, 0, 0, 0] }),
          } as Response;
        }
        return { ok: true, status: 200, json: async () => ({}) } as Response;
      }) as typeof fetch;

      try {
        const adapter = new ArmdLiveAdapter();
        await adapter.init('./', { apiBaseUrl: 'http://192.168.42.30:8765' });
        await new Promise((r) => setTimeout(r, 10));
        expect(wsInstances).toHaveLength(1);
        const ws1 = wsInstances[0];
        expect(ws1.url).toBe('ws://192.168.42.30:8765/api/v1/ws?obs_hz=10&auth=explicit');
        const sockGen1 = adapter.getSocketGeneration();

        // WS starts unauthenticated regardless of any upgrade cookie
        expect(adapter.isWsOperatorAuthenticated()).toBe(false);

        // 1. Mismatched seq is ignored; matching seq with role !== 'operator' rejects
        const unlockPromise1 = adapter.unlockOperator('111111');
        await new Promise((r) => setTimeout(r, 10));
        const authMsg1 = ws1.sent.find((m: any) => m.type === 'auth');
        expect(authMsg1).toBeDefined();
        expect(authMsg1.token).toBe('ws_tok_1');
        expect(typeof authMsg1.seq).toBe('number');

        // Inject wrong seq with operator role -> must NOT authenticate
        ws1.emit({ type: 'auth_ack', seq: authMsg1.seq + 99, role: 'operator', auth_enforced: true });
        expect(adapter.isWsOperatorAuthenticated()).toBe(false);

        // Inject matching seq with role === 'program' -> rejects and stays unauthenticated
        ws1.emit({ type: 'auth_ack', seq: authMsg1.seq, role: 'program', auth_enforced: true });
        await expect(unlockPromise1).rejects.toThrow(/role=program/);
        expect(adapter.isWsOperatorAuthenticated()).toBe(false);

        // 2. Stale socketGeneration (from old socket after endpoint change) is ignored
        const authPromise2 = adapter.authenticateWs(500);
        await new Promise((r) => setTimeout(r, 10));
        const authMsg2 = ws1.sent.filter((m: any) => m.type === 'auth')[1];
        adapter.configureEndpoint('http://192.168.42.31:8765');
        expect(adapter.getSocketGeneration()).toBeGreaterThan(sockGen1);
        // Old socket receives delayed operator ack -> must be ignored/rejected
        ws1.emit({ type: 'auth_ack', seq: authMsg2.seq, role: 'operator', auth_enforced: true });
        await expect(authPromise2).rejects.toThrow();
        expect(adapter.isWsOperatorAuthenticated()).toBe(false);

        // 3. Matching (endpoint, socketGeneration, seq, role='operator') succeeds
        const unlockPromise3 = adapter.unlockOperator('222222').catch(() => null);
        await adapter.authenticateWs(1000).catch(() => {});
        // Re-test on fresh open WS from init on new endpoint
        await adapter.init('./', { apiBaseUrl: 'http://192.168.42.32:8765' });
        await unlockPromise3;
        await new Promise((r) => setTimeout(r, 10));
        const ws2 = wsInstances[wsInstances.length - 1];
        const unlockPromise4 = adapter.unlockOperator('333333');
        await new Promise((r) => setTimeout(r, 10));
        const authMsg4 = ws2.sent.find((m: any) => m.type === 'auth');
        expect(authMsg4).toBeDefined();
        ws2.emit({
          type: 'auth_ack',
          seq: authMsg4.seq,
          role: 'operator',
          auth_enforced: true,
          expires_in_s: 1800,
        });
        const okRes = await unlockPromise4;
        expect(okRes.ok).toBe(true);
        expect(adapter.isWsOperatorAuthenticated()).toBe(true);

        await adapter.destroy();
      } finally {
        globalThis.fetch = origFetch;
        (globalThis as any).WebSocket = origWs;
      }
    });

    it('uses canonical role mapping, verifies Step 3 content_sha256 without overwriting/drift or unrelated poses, and requires home on both export buttons', async () => {
      expect(CANONICAL_POSE_ROLE_MAP).toEqual({
        home: 'home',
        scan: 'scan',
        pick: 'pick_target',
        pick_target: 'pick_target',
        place: 'primary',
        primary: 'primary',
        ng_bin: 'bin_ng',
        bin_ng: 'bin_ng',
        tray: 'tray',
      });
      expect(resolveCanonicalPoseName('ng_bin')).toBe('bin_ng');
      expect(resolveCanonicalPoseName('place')).toBe('primary');
      expect(resolveCanonicalPoseName('pick')).toBe('pick_target');

      await withTestDom(async ({ body }) => {
        const tpl = getTemplate('template_pcb')!;
        const shaHome = '0'.repeat(64);
        const shaScan = 'a'.repeat(64);
        const shaPrimary = 'b'.repeat(64);
        const shaBinNg = 'c'.repeat(64);
        const shaUnrelated = 'd'.repeat(64);
        const shaBad = 'f'.repeat(64);
        let returnMismatchForScan = true;
        let returnStaleForPrimary = false;
        let driftScanOnReadback = false;
        let includeVerifiedInProbe = false;
        let currentEp = 'https://gw.local/edge/';
        let exportedBindings: ArmdPoseBinding[] | undefined;
        let exportCount = 0;
        let runCount = 0;

        const fakeAdapter = {
          getApiBaseUrl: () => currentEp,
          configureEndpoint: (u: string) => {
            currentEp = u.endsWith('/') ? u : `${u}/`;
          },
          getAuthState: () => ({
            authEnforced: true,
            role: 'operator',
            hasToken: true,
            expiresInS: 1800,
            wsAuthenticated: true,
          }),
          probeDevice: async () => ({
            reachable: true,
            apiBaseUrl: currentEp,
            robot: 'b601dm' as const,
            dof: 7,
            capabilities: { poses: true, place: true, grasp: true, keepout: true },
            safety: { physical_estop: true },
            poses: includeVerifiedInProbe
              ? [
                  { name: 'home', pose_id: '01JHOME0000000000000000000', content_sha256: shaHome, joint_names: ['j1', 'j2', 'j3', 'j4', 'j5', 'j6', 'gripper'], stale: null },
                  { name: 'scan', pose_id: '01JSCAN0000000000000000001', content_sha256: shaScan, joint_names: ['j1', 'j2', 'j3', 'j4', 'j5', 'j6', 'gripper'], stale: null },
                  { name: 'primary', pose_id: '01JPRIM0000000000000000002', content_sha256: shaPrimary, joint_names: ['j1', 'j2', 'j3', 'j4', 'j5', 'j6', 'gripper'], stale: null },
                  { name: 'bin_ng', pose_id: '01JNG000000000000000000003', content_sha256: shaBinNg, joint_names: ['j1', 'j2', 'j3', 'j4', 'j5', 'j6', 'gripper'], stale: null },
                  { name: 'calib_check', pose_id: '01JCAL00000000000000000099', content_sha256: shaUnrelated, joint_names: ['j1', 'j2', 'j3', 'j4', 'j5', 'j6', 'gripper'], stale: null },
                ]
              : [
                  // Unrelated maintenance pose present in initial probe must NEVER be bound or required (Major 11)
                  {
                    name: 'calib_check',
                    pose_id: '01JCAL00000000000000000099',
                    content_sha256: shaUnrelated,
                    joint_names: ['j1', 'j2', 'j3', 'j4', 'j5', 'j6', 'gripper'],
                    stale: null,
                  },
                ],
            keepoutCount: 0,
            observation: { safety_state: 'idle' },
            authEnforced: true,
          }),
          setKeepout: async () => ({ ok: true }),
          setCollisionGuard: async () => ({ ok: true }),
          runSandboxBlocksLive: async () => {
            runCount += 1;
            return {
              success: true,
              code: null,
              cycleTimeS: 1.0,
              simTimeS: 1.0,
              stagesCompleted: {},
              collisionOccurred: false,
              torqueHoldOccurred: false,
              finalIo: {},
            };
          },
          savePose: async (name: string) => {
            if (name === 'home') return { pose_id: '01JHOME0000000000000000000', content_sha256: shaHome, name };
            if (name === 'scan') return { pose_id: '01JSCAN0000000000000000001', content_sha256: shaScan, name };
            if (name === 'primary') return { pose_id: '01JPRIM0000000000000000002', content_sha256: shaPrimary, name };
            return { pose_id: '01JNG000000000000000000003', content_sha256: shaBinNg, name };
          },
          listPoses: async () => [
            {
              name: 'home',
              pose_id: '01JHOME0000000000000000000',
              content_sha256: shaHome,
              joint_names: ['j1', 'j2', 'j3', 'j4', 'j5', 'j6', 'gripper'],
              stale: null,
            },
            {
              name: 'scan',
              pose_id: '01JSCAN0000000000000000001',
              content_sha256: returnMismatchForScan || driftScanOnReadback ? shaBad : shaScan,
              joint_names: ['j1', 'j2', 'j3', 'j4', 'j5', 'j6', 'gripper'],
              stale: null,
            },
            {
              name: 'primary',
              pose_id: '01JPRIM0000000000000000002',
              content_sha256: shaPrimary,
              joint_names: ['j1', 'j2', 'j3', 'j4', 'j5', 'j6', 'gripper'],
              stale: returnStaleForPrimary ? { reason: 'joint_zero' } : null,
            },
            {
              name: 'bin_ng',
              pose_id: '01JNG000000000000000000003',
              content_sha256: shaBinNg,
              joint_names: ['j1', 'j2', 'j3', 'j4', 'j5', 'j6', 'gripper'],
              stale: null,
            },
            {
              name: 'calib_check',
              pose_id: '01JCAL00000000000000000099',
              content_sha256: shaUnrelated,
              joint_names: ['j1', 'j2', 'j3', 'j4', 'j5', 'j6', 'gripper'],
              stale: null,
            },
          ],
          triggerDetection: async () => ({
            ok: true,
            detections: [{ label: 'pcb', score: 0.95, box_norm: [0.3, 0.3, 0.5, 0.5] }],
            allLabels: ['pcb'],
          }),
          releaseLease: async () => {},
          lockOperator: async () => {},
          destroy: async () => {},
        } as unknown as ArmdLiveAdapter;

        const wizard = openRealArmWizardModal({
          templateId: 'template_pcb',
          config: { ...tpl.initialConfig, toolId: 'default', keepoutActive: true },
          scene: { dividerHeightMm: 50, aoiColumnEnabled: false, shuttleMode: 'off', jitterMm: 0, ngRatePct: 0 },
          blocks: [
            { id: 'd1', kind: 'detect', vision: 'yolo', targetLabel: 'pcb' },
            { id: 'p1', kind: 'pick' },
            { id: 'pl1', kind: 'place', target: 'primary' },
            { id: 'pl2', kind: 'place', target: 'ng_bin' },
          ],
          sandboxPassed: true,
          defaultArmdUrl: 'https://gw.local/edge',
          createAdapter: () => fakeAdapter,
          onExportZip: (bindings) => {
            exportCount += 1;
            exportedBindings = bindings;
          },
        });

        const modal = body.querySelector('[data-testid="real-arm-wizard-modal"]')!;
        // Finding 6 (R2): CLI commands preserve full normalized endpoint URL including scheme + path
        expect(modal.querySelector('.wizard-cli-box')?.textContent).toContain('REBOT_HOST=https://gw.local/edge');
        // Blocker 2: Step 1 export button starts disabled when poses aren't verified
        expect(modal.querySelector('[data-testid="wizard-cli-export-btn"]')!.disabled).toBe(true);

        modal.querySelector('[data-testid="wizard-probe-btn"]')!.click();
        await new Promise((r) => setTimeout(r, 15));

        // Step 3: Save scan when readback content_sha256 mismatches -> blocks export!
        modal.querySelector('[data-testid="wizard-step-3"]')!.click();
        modal.querySelector('[data-testid="wizard-pose-save-scan"]')!.click();
        await new Promise((r) => setTimeout(r, 15));

        expect(modal.querySelector('[data-testid="wizard-pose-binding-error"]')?.textContent).toContain('POSE_HASH_MISMATCH');
        expect(modal.querySelector('[data-testid="wizard-pose-scan"]')?.getAttribute('data-pose-sha256')).toBeNull();
        modal.querySelector('[data-testid="wizard-step-4"]')!.click();
        const exportBtnBlocked = modal.querySelector('[data-testid="wizard-export-zip-btn"]')!;
        expect(exportBtnBlocked.disabled).toBe(true);
        exportBtnBlocked.click();
        expect(exportCount).toBe(0);

        // Now fix scan readback, but return stale for primary -> saving scan succeeds, saving primary fails on DATA_STALE
        returnMismatchForScan = false;
        returnStaleForPrimary = true;
        modal.querySelector('[data-testid="wizard-step-3"]')!.click();
        modal.querySelector('[data-testid="wizard-pose-save-scan"]')!.click();
        await new Promise((r) => setTimeout(r, 15));
        expect(modal.querySelector('[data-testid="wizard-pose-scan"]')?.getAttribute('data-pose-sha256')).toBe(shaScan);
        modal.querySelector('[data-testid="wizard-pose-save-primary"]')!.click();
        await new Promise((r) => setTimeout(r, 15));
        expect(modal.querySelector('[data-testid="wizard-pose-binding-error"]')?.textContent).toContain('DATA_STALE');
        modal.querySelector('[data-testid="wizard-step-4"]')!.click();
        expect(modal.querySelector('[data-testid="wizard-export-zip-btn"]')!.disabled).toBe(true);

        // Major 4: If scan drifts in readback while saving bin_ng, surface POSE_DRIFT_DETECTED,
        // NEVER silently replace scan's verified binding, and block BOTH export AND live first-cycle run (R2 Blocker)!
        returnStaleForPrimary = false;
        driftScanOnReadback = true;
        modal.querySelector('[data-testid="wizard-step-2"]')!.click();
        modal.querySelector('[data-testid="wizard-sync-btn"]')!.click();
        await new Promise((r) => setTimeout(r, 15));
        modal.querySelector('[data-testid="wizard-step-3"]')!.click();
        modal.querySelector('[data-testid="wizard-pose-save-primary"]')!.click();
        await new Promise((r) => setTimeout(r, 15));
        modal.querySelector('[data-testid="wizard-pose-save-bin_ng"]')!.click();
        await new Promise((r) => setTimeout(r, 15));
        expect(modal.querySelector('[data-testid="wizard-pose-binding-error"]')?.textContent).toContain('POSE_DRIFT_DETECTED');
        expect(modal.querySelector('[data-testid="wizard-pose-scan"]')?.getAttribute('data-pose-sha256')).toBe(shaScan);
        modal.querySelector('[data-testid="wizard-step-4"]')!.click();
        const ackInputDrift = modal.querySelector('[data-testid="wizard-safety-ack"]')!;
        ackInputDrift.checked = true;
        ackInputDrift.dispatchEvent({ type: 'change' });
        const runBtnDrift = modal.querySelector('[data-testid="wizard-run-first-btn"]')!;
        expect(runBtnDrift.disabled).toBe(true);
        runBtnDrift.click();
        await new Promise((r) => setTimeout(r, 10));
        expect(runCount).toBe(0);
        expect(modal.querySelector('[data-testid="wizard-export-zip-btn"]')!.disabled).toBe(true);

        // Restore scan readback and save scan, primary, bin_ng (omitting home first -> still blocked!)
        driftScanOnReadback = false;
        modal.querySelector('[data-testid="wizard-step-3"]')!.click();
        modal.querySelector('[data-testid="wizard-pose-save-scan"]')!.click();
        await new Promise((r) => setTimeout(r, 15));
        modal.querySelector('[data-testid="wizard-pose-save-primary"]')!.click();
        await new Promise((r) => setTimeout(r, 15));
        modal.querySelector('[data-testid="wizard-pose-save-bin_ng"]')!.click();
        await new Promise((r) => setTimeout(r, 15));

        expect(modal.querySelector('[data-testid="wizard-pose-binding-error"]')).toBeNull();
        // Blocker 1 & 2: home is not yet verified, so both export buttons and live run remain disabled!
        modal.querySelector('[data-testid="wizard-step-1"]')!.click();
        expect(modal.querySelector('[data-testid="wizard-cli-export-btn"]')!.disabled).toBe(true);
        modal.querySelector('[data-testid="wizard-step-4"]')!.click();
        expect(modal.querySelector('[data-testid="wizard-export-zip-btn"]')!.disabled).toBe(true);
        expect(modal.querySelector('[data-testid="wizard-run-first-btn"]')!.disabled).toBe(true);

        // Save home too -> all 4 poses verified -> verify POSE_DRIFT_DETECTED even with all 4 poses saved still blocks run
        modal.querySelector('[data-testid="wizard-step-3"]')!.click();
        modal.querySelector('[data-testid="wizard-pose-save-home"]')!.click();
        await new Promise((r) => setTimeout(r, 15));
        driftScanOnReadback = true;
        modal.querySelector('[data-testid="wizard-pose-save-bin_ng"]')!.click();
        await new Promise((r) => setTimeout(r, 15));
        expect(modal.querySelector('[data-testid="wizard-pose-binding-error"]')?.textContent).toContain('POSE_DRIFT_DETECTED');
        modal.querySelector('[data-testid="wizard-step-4"]')!.click();
        expect(modal.querySelector('[data-testid="wizard-run-first-btn"]')!.disabled).toBe(true);
        modal.querySelector('[data-testid="wizard-run-first-btn"]')!.click();
        expect(runCount).toBe(0);

        // Fix drift and re-save bin_ng -> all 4 workflow poses clean and ready!
        driftScanOnReadback = false;
        modal.querySelector('[data-testid="wizard-step-3"]')!.click();
        modal.querySelector('[data-testid="wizard-pose-save-bin_ng"]')!.click();
        await new Promise((r) => setTimeout(r, 15));

        expect(modal.querySelector('[data-testid="wizard-pose-binding-error"]')).toBeNull();
        expect(modal.querySelector('[data-testid="wizard-pose-scan"]')?.getAttribute('data-pose-sha256')).toBe(shaScan);
        expect(modal.querySelector('[data-testid="wizard-pose-bin_ng"]')?.getAttribute('data-pose-sha256')).toBe(shaBinNg);
        expect(modal.querySelector('[data-testid="wizard-pose-home"]')?.getAttribute('data-pose-sha256')).toBe(shaHome);

        modal.querySelector('[data-testid="wizard-step-1"]')!.click();
        expect(modal.querySelector('[data-testid="wizard-cli-export-btn"]')!.disabled).toBe(false);

        // R2 Minor 8: same-endpoint reprobe preserves and verifies existing pose bindings instead of clearing them
        includeVerifiedInProbe = true;
        modal.querySelector('[data-testid="wizard-probe-btn"]')!.click();
        await new Promise((r) => setTimeout(r, 15));
        expect(modal.querySelector('[data-testid="wizard-cli-export-btn"]')!.disabled).toBe(false);
        modal.querySelector('[data-testid="wizard-step-3"]')!.click();
        expect(modal.querySelector('[data-testid="wizard-pose-scan"]')?.getAttribute('data-pose-sha256')).toBe(shaScan);

        modal.querySelector('[data-testid="wizard-step-4"]')!.click();
        const exportBtnReady = modal.querySelector('[data-testid="wizard-export-zip-btn"]')!;
        expect(exportBtnReady.disabled).toBe(false);
        exportBtnReady.click();
        expect(exportCount).toBe(1);
        expect(exportedBindings?.map((b) => b.name).sort()).toEqual(['bin_ng', 'home', 'primary', 'scan']);
        expect(exportedBindings?.find((b) => b.name === 'bin_ng')?.content_sha256).toBe(shaBinNg);

        // Switching to a different endpoint clears verified bindings
        modal.querySelector('[data-testid="wizard-step-1"]')!.click();
        const urlInputDiff = modal.querySelector('[data-testid="wizard-armd-url"]') as TestDomNode;
        urlInputDiff.value = 'http://192.168.42.99:8765';
        urlInputDiff.dispatchEvent({ type: 'input' });
        expect(modal.querySelector('[data-testid="wizard-cli-export-btn"]')!.disabled).toBe(true);

        wizard.close();
      });
    });

    it('executes two-phase pose preflight in BOTH renderSandboxPython38Script and buildPython38MainPy (negative Phase 2 mutation = 0 side effects; positive = enable+motion+park)', () => {
      const tpl = getTemplate('template_coffee')!;
      const lvl = getLevel(1)!;
      const jointNames = ['j1', 'j2', 'j3', 'j4', 'j5', 'j6', 'gripper'];
      const bindings: ArmdPoseBinding[] = [
        { name: 'home', role: 'home', pose_id: '01JHOME0000000000000000001', content_sha256: '1'.repeat(64), joint_names: jointNames },
        { name: 'scan', role: 'scan', pose_id: '01JSCAN0000000000000000002', content_sha256: '2'.repeat(64), joint_names: jointNames },
        { name: 'primary', role: 'place', pose_id: '01JPRIM0000000000000000003', content_sha256: '3'.repeat(64), joint_names: jointNames },
        // Major 11: unrelated pose in supplied bindings must NOT be added to REQUIRED_POSES
        { name: 'calib_check', role: 'maintenance', pose_id: '01JCAL00000000000000000099', content_sha256: '4'.repeat(64), joint_names: jointNames },
      ];

      // 1. Sandbox script (renderSandboxPython38Script via generateSandboxPythonScript)
      const sandboxPy = generateSandboxPythonScript(
        'template_coffee',
        {
          ...tpl.initialConfig,
          toolId: 'default',
          sandboxBlocks: [
            { id: 'd1', kind: 'detect', vision: 'yolo', targetLabel: 'cup' },
            { id: 'p1', kind: 'pick' },
            { id: 'pl1', kind: 'place', target: 'primary' },
          ],
        },
        bindings
      );

      // 2. Non-sandbox script (buildPython38MainPy for level1_coffee)
      const nonSandboxProfile = buildDeployProfileJson(
        { ...lvl.initialConfig, toolId: 'wide_cup_gripper' },
        lvl,
        undefined,
        undefined,
        null,
        [bindings[0], bindings[1], bindings[3]]
      );
      const nonSandboxPy = buildPython38MainPy(nonSandboxProfile);

      // Blocker 1 & 2: omitting home from bindings still keeps home in REQUIRED_POSES (fails closed with None binding!)
      const sandboxMissingHomePy = generateSandboxPythonScript(
        'template_coffee',
        {
          ...tpl.initialConfig,
          toolId: 'default',
          sandboxBlocks: [
            { id: 'd1', kind: 'detect', vision: 'yolo', targetLabel: 'cup' },
            { id: 'p1', kind: 'pick' },
            { id: 'pl1', kind: 'place', target: 'primary' },
          ],
        },
        bindings.filter((b) => b.name !== 'home')
      );
      const nonSandboxMissingHomePy = buildPython38MainPy(
        buildDeployProfileJson(
          { ...lvl.initialConfig, toolId: 'wide_cup_gripper' },
          lvl,
          undefined,
          undefined,
          null,
          [bindings[1]]
        )
      );

      for (const src of [sandboxPy, nonSandboxPy, sandboxMissingHomePy, nonSandboxMissingHomePy]) {
        execFileSync(
          'python3',
          ['-c', 'import sys, ast; ast.parse(sys.stdin.read(), feature_version=(3, 8))'],
          { input: src, encoding: 'utf8' }
        );
        expect(src).toContain('with Arm(host=armd_base_url, enable=False, park_on_exit=False, force=False) as arm:');
        // Major 11: unrelated calib_check never injected into REQUIRED_POSES
        expect(src).not.toContain('calib_check');
      }
      expect(sandboxMissingHomePy).toContain('"name": "home", "pose_id": None');
      expect(nonSandboxMissingHomePy).toContain('"name": "home", "pose_id": None');

      const pyHarness = `
import http.server, json, os, subprocess, sys, tempfile, threading

scripts = json.loads(sys.stdin.read())
joint_names = ${JSON.stringify(jointNames)}
base_poses = [
    {"name": "home", "id": "01JHOME0000000000000000001", "content_sha256": "${'1'.repeat(64)}", "joint_names": joint_names, "stale": None},
    {"name": "scan", "id": "01JSCAN0000000000000000002", "content_sha256": "${'2'.repeat(64)}", "joint_names": joint_names, "stale": None},
    {"name": "primary", "id": "01JPRIM0000000000000000003", "content_sha256": "${'3'.repeat(64)}", "joint_names": joint_names, "stale": None},
]

MOCK_REBOT = """
import json, os

def _record(event, **kw):
    path = os.environ["MOCK_REBOT_LOG"]
    with open(path, "a", encoding="utf-8") as f:
        f.write(json.dumps({"event": event, **kw}) + "\\\\n")

class RebotError(Exception):
    def __init__(self, code="ERROR", message=""):
        super().__init__(message)
        self.code = code
        self.message = message

class ActionFailed(RebotError):
    pass

class ArmFaultError(RebotError):
    pass

class _Result:
    holding = True

class _Det:
    label = "cup"
    score = 0.95

class Arm:
    def __init__(self, host=None, port=None, enable=True, park_on_exit=True, force=False, **kw):
        _record("init", host=host, enable=enable, park_on_exit=park_on_exit, force=force)
        self.enable_called = False
        if enable:
            self.enable()
    def __enter__(self):
        _record("lease_acquired")
        return self
    def __exit__(self, *exc):
        _record("lease_released")
    def enable(self):
        self.enable_called = True
        _record("enable")
        if os.environ.get("MOCK_FAIL_ENABLE") == "1":
            raise RebotError("ENABLE_PARTIAL_FAIL", "simulated partial enable failure")
    def safety(self):
        _record("safety")
        return {"hardware": {"physical_estop": True}}
    def home(self):
        _record("home")
    def guard(self, t):
        _record("guard", t=t)
    def feed(self):
        pass
    def park(self):
        _record("park")
    def move_to_pose(self, name, **kw):
        _record("motion", fn="move_to_pose", name=name)
    def move_to(self, xyz, **kw):
        _record("motion", fn="move_to", xyz=list(xyz))
    def place(self, **kw):
        _record("motion", fn="place", **kw)
    def detect(self, **kw):
        return [_Det()]
    def grasp(self, d, **kw):
        _record("motion", fn="grasp")
        return _Result()
    def gripper_open(self, **kw):
        _record("motion", fn="gripper_open")
    def gripper_close(self, **kw):
        _record("motion", fn="gripper_close")
        return _Result()
"""

state = {"mode": "positive", "get_count": 0, "unlock_count": 0, "paths": [], "auth_headers": []}

class Handler(http.server.BaseHTTPRequestHandler):
    def log_message(self, *args):
        pass
    def do_POST(self):
        if self.path.endswith("/api/v1/auth/unlock"):
            state["unlock_count"] += 1
        self.send_response(200)
        self.end_headers()
    def do_GET(self):
        if not self.path.endswith("/api/v1/poses"):
            self.send_response(404)
            self.end_headers()
            return
        state["get_count"] += 1
        state["paths"].append(self.path)
        state["auth_headers"].append(self.headers.get("Authorization"))
        poses = [dict(p) for p in base_poses]
        if state["mode"] == "phase2_mutate" and state["get_count"] >= 2:
            poses[1]["content_sha256"] = "${'9'.repeat(64)}"
        body = json.dumps({"poses": poses, "revision": state["get_count"]}).encode("utf-8")
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.end_headers()
        self.wfile.write(body)

srv = http.server.ThreadingHTTPServer(("127.0.0.1", 0), Handler)
port = srv.server_address[1]
t = threading.Thread(target=srv.serve_forever, daemon=True)
t.start()

try:
    with tempfile.TemporaryDirectory() as tmp:
        pkg = os.path.join(tmp, "rebot")
        os.makedirs(pkg)
        with open(os.path.join(pkg, "__init__.py"), "w", encoding="utf-8") as f:
            f.write(MOCK_REBOT)

        out = {}
        for label, src in [("sandbox", scripts["sandbox"]), ("non_sandbox", scripts["non_sandbox"])]:
            src1 = src.replace('"max_cycles": 10,', '"max_cycles": 1,')
            script_path = os.path.join(tmp, f"{label}.py")
            with open(script_path, "w", encoding="utf-8") as f:
                f.write(src1)

            # A. Phase 2 mutation negative test + Major 5 (REBOT_OPERATOR_PIN must NOT trigger unlock in preflight)
            state["mode"] = "phase2_mutate"
            state["get_count"] = 0
            state["unlock_count"] = 0
            state["paths"] = []
            state["auth_headers"] = []
            log_neg = os.path.join(tmp, f"{label}_neg.jsonl")
            env_neg = dict(os.environ, PYTHONPATH=tmp, REBOT_HOST=f"127.0.0.1:{port}", REBOT_OPERATOR_TOKEN="tok_py_test", REBOT_OPERATOR_PIN="9999", MOCK_REBOT_LOG=log_neg)
            res_neg = subprocess.run([sys.executable, script_path], env=env_neg, capture_output=True, text=True, timeout=15)
            events_neg = [json.loads(line) for line in open(log_neg, encoding="utf-8")] if os.path.exists(log_neg) else []
            counts_neg = {}
            for ev in events_neg:
                counts_neg[ev["event"]] = counts_neg.get(ev["event"], 0) + 1
            out[f"{label}_neg"] = {
                "rc": res_neg.returncode,
                "stderr": res_neg.stderr,
                "get_count": state["get_count"],
                "unlock_count": state["unlock_count"],
                "auth_headers": list(state["auth_headers"]),
                "counts": counts_neg,
                "init_args": [ev for ev in events_neg if ev["event"] == "init"],
            }

            # B. Positive test with full subpath URL (Blocker 3: http://127.0.0.1:<port>/armd-sub)
            state["mode"] = "positive"
            state["get_count"] = 0
            state["unlock_count"] = 0
            state["paths"] = []
            state["auth_headers"] = []
            log_pos = os.path.join(tmp, f"{label}_pos.jsonl")
            subpath_host = f"http://127.0.0.1:{port}/armd-sub"
            env_pos = dict(os.environ, PYTHONPATH=tmp, REBOT_HOST=subpath_host, REBOT_OPERATOR_TOKEN="tok_py_test", MOCK_REBOT_LOG=log_pos)
            res_pos = subprocess.run([sys.executable, script_path], env=env_pos, capture_output=True, text=True, timeout=15)
            events_pos = [json.loads(line) for line in open(log_pos, encoding="utf-8")] if os.path.exists(log_pos) else []
            counts_pos = {}
            for ev in events_pos:
                counts_pos[ev["event"]] = counts_pos.get(ev["event"], 0) + 1
            out[f"{label}_pos"] = {
                "rc": res_pos.returncode,
                "stderr": res_pos.stderr,
                "get_count": state["get_count"],
                "paths": list(state["paths"]),
                "expected_host": subpath_host,
                "init_args": [ev for ev in events_pos if ev["event"] == "init"],
                "counts": counts_pos,
            }

        # C. Blocker 1 + 2: Missing home binding fails closed in Phase 1 before Arm()
        miss_path = os.path.join(tmp, "missing_home.py")
        with open(miss_path, "w", encoding="utf-8") as f:
            f.write(scripts["missing_home"])
        state["mode"] = "positive"
        state["get_count"] = 0
        log_miss = os.path.join(tmp, "miss.jsonl")
        env_miss = dict(os.environ, PYTHONPATH=tmp, REBOT_HOST=f"127.0.0.1:{port}", MOCK_REBOT_LOG=log_miss)
        res_miss = subprocess.run([sys.executable, miss_path], env=env_miss, capture_output=True, text=True, timeout=15)
        out["missing_home"] = {
            "rc": res_miss.returncode,
            "stderr": res_miss.stderr,
            "arm_events": len(open(log_miss, encoding="utf-8").readlines()) if os.path.exists(log_miss) else 0,
        }

        # D. Major 6: Plain http:// non-loopback with REBOT_OPERATOR_TOKEN refuses INSECURE_TRANSPORT (0 HTTP calls)
        state["get_count"] = 0
        log_insec = os.path.join(tmp, "insec.jsonl")
        env_insec = dict(os.environ, PYTHONPATH=tmp, REBOT_HOST="http://192.168.42.1:8765", REBOT_OPERATOR_TOKEN="tok_secret", MOCK_REBOT_LOG=log_insec)
        env_insec.pop("REBOT_ALLOW_INSECURE_OPERATOR_AUTH", None)
        res_insec = subprocess.run([sys.executable, os.path.join(tmp, "sandbox.py")], env=env_insec, capture_output=True, text=True, timeout=15)
        out["insecure_transport"] = {
            "rc": res_insec.returncode,
            "stderr": res_insec.stderr,
            "get_count": state["get_count"],
        }

        # E. Major 7: Arm.enable() failure still runs finally: arm.park()
        log_en_fail = os.path.join(tmp, "en_fail.jsonl")
        env_en_fail = dict(os.environ, PYTHONPATH=tmp, REBOT_HOST=f"127.0.0.1:{port}", MOCK_FAIL_ENABLE="1", MOCK_REBOT_LOG=log_en_fail)
        res_en_fail = subprocess.run([sys.executable, os.path.join(tmp, "sandbox.py")], env=env_en_fail, capture_output=True, text=True, timeout=15)
        events_en = [json.loads(line) for line in open(log_en_fail, encoding="utf-8")] if os.path.exists(log_en_fail) else []
        counts_en = {}
        for ev in events_en:
            counts_en[ev["event"]] = counts_en.get(ev["event"], 0) + 1
        out["enable_fail_parks"] = {
            "rc": res_en_fail.returncode,
            "stderr": res_en_fail.stderr,
            "counts": counts_en,
        }

        # F. Minor 13: IPv6 _resolve_armd_base_url parity with rebot._http.host_url
        ns = {}
        src_lines = []
        capturing = False
        for ln in scripts["sandbox"].splitlines():
            if ln.startswith("def _resolve_armd_base_url"):
                capturing = True
            if ln.startswith("def _get_preflight_auth_headers"):
                break
            if capturing:
                src_lines.append(ln)
        exec("import os, urllib.parse\\n" + "\\n".join(src_lines), ns)
        resolve_fn = ns["_resolve_armd_base_url"]
        ipv6_cases = {}
        for raw in ["::1", "[::1]", "[::1]:9000", "http://[::1]:8765/base/"]:
            os.environ["REBOT_HOST"] = raw
            ipv6_cases[raw] = resolve_fn()
        out["ipv6_cases"] = ipv6_cases

        print(json.dumps(out))
finally:
    srv.shutdown()
`;

      const rawReport = execFileSync('python3', ['-c', pyHarness], {
        input: JSON.stringify({
          sandbox: sandboxPy,
          non_sandbox: nonSandboxPy,
          missing_home: sandboxMissingHomePy,
        }),
        encoding: 'utf8',
      });
      const report = JSON.parse(rawReport);

      for (const label of ['sandbox', 'non_sandbox']) {
        const neg = report[`${label}_neg`];
        expect(neg.rc).not.toBe(0);
        expect(neg.stderr).toContain('POSE_HASH_MISMATCH');
        expect(neg.get_count).toBe(2);
        expect(neg.unlock_count).toBe(0);
        expect(neg.auth_headers).toEqual(['Bearer tok_py_test', 'Bearer tok_py_test']);
        expect(neg.init_args[0]).toMatchObject({ enable: false, park_on_exit: false, force: false });
        expect(neg.counts.lease_acquired ?? 0).toBe(1);
        expect(neg.counts.lease_released ?? 0).toBe(1);
        expect(neg.counts.enable ?? 0).toBe(0);
        expect(neg.counts.home ?? 0).toBe(0);
        expect(neg.counts.park ?? 0).toBe(0);
        expect(neg.counts.motion ?? 0).toBe(0);

        const pos = report[`${label}_pos`];
        expect(pos.rc).toBe(0);
        expect(pos.get_count).toBe(2);
        expect(pos.paths).toEqual(['/armd-sub/api/v1/poses', '/armd-sub/api/v1/poses']);
        expect(pos.init_args[0].host).toBe(pos.expected_host);
        expect(pos.counts.lease_acquired).toBe(1);
        expect(pos.counts.enable).toBe(1);
        expect(pos.counts.home).toBeGreaterThanOrEqual(1);
        expect(pos.counts.motion).toBeGreaterThan(0);
        expect(pos.counts.park).toBe(1);
        expect(pos.counts.lease_released).toBe(1);
      }

      expect(report.missing_home.rc).not.toBe(0);
      expect(report.missing_home.stderr).toContain('POSE_BINDING_MISSING');
      expect(report.missing_home.arm_events).toBe(0);

      expect(report.insecure_transport.rc).not.toBe(0);
      expect(report.insecure_transport.stderr).toContain('INSECURE_TRANSPORT');
      expect(report.insecure_transport.get_count).toBe(0);

      expect(report.enable_fail_parks.rc).not.toBe(0);
      expect(report.enable_fail_parks.counts.enable).toBe(1);
      expect(report.enable_fail_parks.counts.park).toBe(1);
      expect(report.enable_fail_parks.counts.lease_released).toBe(1);

      expect(report.ipv6_cases).toEqual({
        '::1': 'http://[::1]:8765',
        '[::1]': 'http://[::1]:8765',
        '[::1]:9000': 'http://[::1]:9000',
        'http://[::1]:8765/base/': 'http://[::1]:8765/base',
      });
    });

    it('enforces credentials: omit on all fetches, rejects unlock/lock races & same-endpoint init token leaks, and requires safe-integer WS auth_ack seq', async () => {
      const origFetch = globalThis.fetch;
      const origWs = (globalThis as any).WebSocket;
      const fetchLogs: Array<{ url: string; method: string; credentials: any; authHeader: string | null }> = [];
      const wsInstances: any[] = [];
      let delayUnlockResolve: ((res: Response) => void) | null = null;
      let unlockSeq = 0;

      class StrictSeqWs {
        static OPEN = 1;
        readyState = 1;
        onopen: (() => void) | null = null;
        onmessage: ((e: { data: string }) => void) | null = null;
        onerror: (() => void) | null = null;
        onclose: (() => void) | null = null;
        sent: any[] = [];
        constructor(public url: string) {
          wsInstances.push(this);
          setTimeout(() => this.onopen?.(), 0);
        }
        send(raw: string) {
          this.sent.push(JSON.parse(raw));
        }
        emit(obj: any) {
          this.onmessage?.({ data: JSON.stringify(obj) });
        }
        close() {
          this.readyState = 3;
        }
      }

      (globalThis as any).WebSocket = StrictSeqWs;
      globalThis.fetch = (async (url: RequestInfo | URL, init?: RequestInit) => {
        const u = String(url);
        const method = init?.method || 'GET';
        const hdrs = (init?.headers ?? {}) as Record<string, string>;
        fetchLogs.push({
          url: u,
          method,
          credentials: init?.credentials,
          authHeader: hdrs.Authorization ?? hdrs.authorization ?? null,
        });

        if (u.endsWith('/api/v1/auth/unlock')) {
          unlockSeq += 1;
          const myToken = `tok_race_${unlockSeq}`;
          if (delayUnlockResolve) {
            return await new Promise<Response>((resolve) => {
              delayUnlockResolve = resolve;
            });
          }
          return {
            ok: true,
            status: 200,
            json: async () => ({ role: 'operator', token: myToken, expires_in_s: 1800 }),
          } as Response;
        }
        if (u.endsWith('/api/v1/auth/lock')) {
          return { ok: true, status: 200, json: async () => ({ role: 'program' }) } as Response;
        }
        if (u.includes('/api/v1/safety/describe')) {
          return {
            ok: true,
            status: 200,
            json: async () => ({ hardware: { operator_auth_enforced: true } }),
          } as Response;
        }
        if (u.includes('/api/v1/poses')) {
          return { ok: true, status: 200, json: async () => ({ poses: [], revision: 1 }) } as Response;
        }
        if (u.includes('/api/v1/detection/trigger')) {
          return { ok: true, status: 200, json: async () => ({ detections: [] }) } as Response;
        }
        if (u.includes('/api/v1/observation')) {
          return { ok: true, status: 200, json: async () => ({ t: 0, safety_state: 'idle', q: [0, 0, 0, 0, 0, 0, 0] }) } as Response;
        }
        if (u.includes('/api/v1/observation')) {
          return {
            ok: true,
            status: 200,
            json: async () => ({ epoch_id: 1, t: 0, safety_state: 'idle', q: [0, 0, 0, 0, 0, 0, 0] }),
          } as Response;
        }
        return { ok: true, status: 200, json: async () => ({}) } as Response;
      }) as typeof fetch;

      try {
        const adapter = new ArmdLiveAdapter();
        await adapter.init('./', { apiBaseUrl: 'http://192.168.42.50:8765' });
        await new Promise((r) => setTimeout(r, 10));

        // 1. Minor 12: non-integer seq (boolean true, string "1") in auth_ack must be ignored
        const ws1 = wsInstances[0];
        const authPromise = adapter.authenticateWs(400);
        await new Promise((r) => setTimeout(r, 5));
        const sentAuth = ws1.sent.find((m: any) => m.type === 'auth');
        expect(typeof sentAuth.seq).toBe('number');
        ws1.emit({ type: 'auth_ack', seq: true, role: 'operator', auth_enforced: true });
        ws1.emit({ type: 'auth_ack', seq: String(sentAuth.seq), role: 'operator', auth_enforced: true });
        expect(adapter.isWsOperatorAuthenticated()).toBe(false);
        ws1.emit({ type: 'auth_ack', seq: sentAuth.seq, role: 'operator', auth_enforced: true });
        await authPromise;
        expect(adapter.isWsOperatorAuthenticated()).toBe(true);

        // 2. Major 10: same-endpoint init() while holding a token MUST revoke the old token on that endpoint
        const fastUnlockPromise = adapter.unlockOperator('1234');
        await new Promise((r) => setTimeout(r, 10));
        const fastAuthMsg = ws1.sent.filter((m: any) => m.type === 'auth').pop();
        expect(fastAuthMsg).toBeDefined();
        ws1.emit({ type: 'auth_ack', seq: fastAuthMsg.seq, role: 'operator', auth_enforced: true, expires_in_s: 1800 });
        const fastUnlock = await fastUnlockPromise;
        expect(fastUnlock.ok).toBe(true);
        const firstTok = adapter.getOperatorToken();
        expect(firstTok).toBeTruthy();

        await adapter.init('./', { apiBaseUrl: 'http://192.168.42.50:8765' });
        await new Promise((r) => setTimeout(r, 10));
        expect(adapter.getOperatorToken()).toBeNull();
        expect(
          fetchLogs.some(
            (c) =>
              c.url === 'http://192.168.42.50:8765/api/v1/auth/lock' &&
              c.authHeader === `Bearer ${firstTok}`
          )
        ).toBe(true);

        // 3. Major 9: delayed unlockOperator raced by lockOperator() discards & revokes leaked token
        delayUnlockResolve = () => {};
        const racedUnlockPromise = adapter.unlockOperator('1234');
        await new Promise((r) => setTimeout(r, 5));
        await adapter.lockOperator();
        delayUnlockResolve({
          ok: true,
          status: 200,
          json: async () => ({ role: 'operator', token: 'tok_raced_leak', expires_in_s: 1800 }),
        } as Response);
        delayUnlockResolve = null;
        const racedRes = await racedUnlockPromise;
        await new Promise((r) => setTimeout(r, 10));
        expect(racedRes.ok).toBe(false);
        expect(racedRes.code).toBe('AUTH_ABORTED');
        expect(adapter.getOperatorToken()).toBeNull();
        expect(
          fetchLogs.some(
            (c) =>
              c.url === 'http://192.168.42.50:8765/api/v1/auth/lock' &&
              c.authHeader === 'Bearer tok_raced_leak'
          )
        ).toBe(true);

        // 4. Major 8: exercise remaining HTTP methods and assert credentials === 'omit' on EVERY fetch
        await adapter.listPoses();
        await adapter.triggerDetection({ minScore: 0.3 });
        await adapter.loadBundle({ id: 'b', version: 1, title: 'b', initialConfig: {} } as any, undefined, { skipRemoteActivate: false }).catch(() => {});
        await adapter.setIo('conveyor', true).catch(() => {});
        await adapter.getSnapshot().catch(() => {});
        await adapter.emergencyStop().catch(() => {});

        expect(fetchLogs.length).toBeGreaterThanOrEqual(8);
        for (const entry of fetchLogs) {
          expect(entry.credentials).toBe('omit');
        }

        await adapter.destroy();
      } finally {
        globalThis.fetch = origFetch;
        (globalThis as any).WebSocket = origWs;
      }
    });

    it('blocks HTTP 302 redirects in Python preflight, omits scan on fixed-vision export, preserves /edge WS path, enforces strict joint_names/endpoint checks, and revokes tokens on replace/destroy/lock error', async () => {
      // 1. R2 Major 5: Fixed-vision sandbox workflow omits scan from both cycle motion & REQUIRED_POSES
      const tplCoffee = getTemplate('template_coffee')!;
      const jointNames = ['j1', 'j2', 'j3', 'j4', 'j5', 'j6', 'gripper'];
      const fixedPy = generateSandboxPythonScript(
        'template_coffee',
        {
          ...tplCoffee.initialConfig,
          toolId: 'default',
          sandboxBlocks: [
            { id: 'd_fix', kind: 'detect', vision: 'fixed' },
            { id: 'p_fix', kind: 'pick' },
            { id: 'pl_fix', kind: 'place', target: 'primary' },
          ],
        },
        [
          { name: 'primary', role: 'place', pose_id: '01JPRIM0000000000000000003', content_sha256: '3'.repeat(64), joint_names: jointNames },
          { name: 'home', role: 'home', pose_id: '01JHOME0000000000000000001', content_sha256: '1'.repeat(64), joint_names: jointNames },
        ]
      );
      execFileSync(
        'python3',
        ['-c', 'import sys, ast; ast.parse(sys.stdin.read(), feature_version=(3, 8))'],
        { input: fixedPy, encoding: 'utf8' }
      );
      expect(fixedPy).not.toContain('move_to_pose("scan"');
      expect(fixedPy).not.toContain('"name": "scan"');
      expect(fixedPy).toContain('"name": "primary"');
      expect(fixedPy).toContain('"name": "home"');

      // 2. R2 Major 2: HTTP 302 redirect in Python preflight MUST abort (REDIRECT_BLOCKED) without sending Bearer to redirect target
      const redirectReportRaw = execFileSync(
        'python3',
        [
          '-c',
          `
import http.server, json, os, subprocess, sys, tempfile, threading
script_src = sys.stdin.read()
target_hits = []
class TargetHandler(http.server.BaseHTTPRequestHandler):
    def log_message(self, *args): pass
    def do_GET(self):
        target_hits.append({"path": self.path, "auth": self.headers.get("Authorization")})
        self.send_response(200)
        self.end_headers()
        self.wfile.write(b'{"poses":[]}')

target_srv = http.server.ThreadingHTTPServer(("127.0.0.1", 0), TargetHandler)
target_port = target_srv.server_address[1]
threading.Thread(target=target_srv.serve_forever, daemon=True).start()

class RedirectHandler(http.server.BaseHTTPRequestHandler):
    def log_message(self, *args): pass
    def do_GET(self):
        self.send_response(302)
        self.send_header("Location", f"http://127.0.0.1:{target_port}/api/v1/poses")
        self.end_headers()

redir_srv = http.server.ThreadingHTTPServer(("127.0.0.1", 0), RedirectHandler)
redir_port = redir_srv.server_address[1]
threading.Thread(target=redir_srv.serve_forever, daemon=True).start()

try:
    with tempfile.TemporaryDirectory() as tmp:
        pkg = os.path.join(tmp, "rebot")
        os.makedirs(pkg)
        with open(os.path.join(pkg, "__init__.py"), "w") as f:
            f.write("class RebotError(Exception): pass\\nclass ActionFailed(RebotError): pass\\nclass ArmFaultError(RebotError): pass\\nclass Arm: pass\\n")
        sp = os.path.join(tmp, "main.py")
        with open(sp, "w") as f:
            f.write(script_src)
        env = dict(os.environ, PYTHONPATH=tmp, REBOT_HOST=f"127.0.0.1:{redir_port}", REBOT_OPERATOR_TOKEN="tok_secret_redir")
        res = subprocess.run([sys.executable, sp], env=env, capture_output=True, text=True, timeout=10)
        print(json.dumps({"rc": res.returncode, "stderr": res.stderr, "target_hits": target_hits}))
finally:
    redir_srv.shutdown()
    target_srv.shutdown()
`,
        ],
        { input: fixedPy, encoding: 'utf8' }
      );
      const redirReport = JSON.parse(redirectReportRaw);
      expect(redirReport.rc).not.toBe(0);
      expect(redirReport.stderr).toContain('REDIRECT_BLOCKED');
      expect(redirReport.target_hits).toEqual([]);

      // 3. R2 Major 3, 4, 7: /edge WS path, strict joint_names / endpoint change in saveAndBindPose,
      //    and revocation on unlock replacement, destroy(), and failed lock HTTP 500
      const origFetch = globalThis.fetch;
      const origWs = (globalThis as any).WebSocket;
      const wsUrls: string[] = [];
      const lockCalls: Array<{ url: string; auth: string | null }> = [];
      let lockShouldFail500 = false;
      let unlockCounter = 0;
      let listPosesMode: 'bad_type' | 'missing' | 'valid' | 'switch_mid' = 'bad_type';
      let adapterRef: ArmdLiveAdapter | null = null;

      class PathMockWs {
        static OPEN = 1;
        readyState = 1;
        onopen: (() => void) | null = null;
        onmessage: ((e: { data: string }) => void) | null = null;
        onerror: (() => void) | null = null;
        onclose: (() => void) | null = null;
        constructor(public url: string) {
          wsUrls.push(url);
          setTimeout(() => this.onopen?.(), 0);
        }
        send(raw: string) {
          const msg = JSON.parse(raw);
          if (msg.type === 'auth') {
            setTimeout(() => {
              this.onmessage?.({
                data: JSON.stringify({
                  type: 'auth_ack',
                  seq: msg.seq,
                  role: msg.token ? 'operator' : 'program',
                  auth_enforced: true,
                }),
              });
            }, 0);
          } else if (msg.type === 'acquire_lease') {
            setTimeout(() => {
              this.onmessage?.({
                data: JSON.stringify({
                  type: 'lease_granted',
                  seq: msg.seq,
                  generation: 1,
                }),
              });
            }, 0);
          } else if (msg.type === 'command' && msg.path === '/api/v1/poses/save') {
            setTimeout(() => {
              this.onmessage?.({
                data: JSON.stringify({
                  type: 'command_ack',
                  request_id: msg.request_id,
                  ok: true,
                  pose_id: '01JTEST0000000000000000001',
                  content_sha256: 'a'.repeat(64),
                  joint_names: ['ack_should_not_be_used'],
                }),
              });
            }, 0);
          }
        }
        close() {
          this.readyState = 3;
        }
      }

      (globalThis as any).WebSocket = PathMockWs;
      globalThis.fetch = (async (url: RequestInfo | URL, init?: RequestInit) => {
        const u = String(url);
        const hdrs = (init?.headers ?? {}) as Record<string, string>;
        if (u.endsWith('/api/v1/auth/unlock')) {
          unlockCounter += 1;
          return {
            ok: true,
            status: 200,
            json: async () => ({ role: 'operator', token: `tok_${unlockCounter}`, expires_in_s: 1800 }),
          } as Response;
        }
        if (u.endsWith('/api/v1/auth/lock')) {
          lockCalls.push({ url: u, auth: hdrs.Authorization ?? null });
          return { ok: !lockShouldFail500, status: lockShouldFail500 ? 500 : 200, json: async () => ({}) } as Response;
        }
        if (u.includes('/api/v1/safety/describe')) {
          return {
            ok: true,
            status: 200,
            json: async () => ({ hardware: { operator_auth_enforced: true } }),
          } as Response;
        }
        if (u.includes('/api/v1/poses')) {
          if (listPosesMode === 'switch_mid') {
            adapterRef?.configureEndpoint('https://other-gw.local/edge2');
          }
          return {
            ok: true,
            status: 200,
            json: async () => ({
              revision: 1,
              poses: [
                {
                  name: 'scan',
                  pose_id: '01JTEST0000000000000000001',
                  content_sha256: 'a'.repeat(64),
                  ...(listPosesMode === 'bad_type'
                    ? { joint_names: ['j1', 123] }
                    : listPosesMode === 'missing'
                      ? {}
                      : { joint_names: ['j1', 'j2'] }),
                  stale: null,
                },
              ],
            }),
          } as Response;
        }
        if (u.includes('/api/v1/observation')) {
          return {
            ok: true,
            status: 200,
            json: async () => ({ epoch_id: 1, t: 0, safety_state: 'idle', q: [0, 0, 0, 0, 0, 0, 0] }),
          } as Response;
        }
        return { ok: true, status: 200, json: async () => ({}) } as Response;
      }) as typeof fetch;

      try {
        const adapter = new ArmdLiveAdapter();
        adapterRef = adapter;
        await adapter.init('./', { apiBaseUrl: 'https://gw.local/edge' });
        await new Promise((r) => setTimeout(r, 15));
        expect(wsUrls[0]).toBe('wss://gw.local/edge/api/v1/ws?obs_hz=10&auth=explicit');

        // R2 Major 7: unlock replacing existing token on same endpoint revokes old token
        const u1 = await adapter.unlockOperator('1111');
        expect(u1.ok).toBe(true);
        const u2 = await adapter.unlockOperator('1111');
        expect(u2.ok).toBe(true);
        expect(lockCalls).toContainEqual({
          url: 'https://gw.local/edge/api/v1/auth/lock',
          auth: 'Bearer tok_1',
        });

        // R2 Major 4: non-string or missing GET joint_names throws POSE_JOINTS_MISSING (never coerces or falls back to ack)
        listPosesMode = 'bad_type';
        await expect(adapter.saveAndBindPose('scan')).rejects.toMatchObject({ code: 'POSE_JOINTS_MISSING' });
        listPosesMode = 'missing';
        await expect(adapter.saveAndBindPose('scan')).rejects.toMatchObject({ code: 'POSE_JOINTS_MISSING' });

        // Valid GET joint_names succeeds, while mid-readback endpoint change throws ENDPOINT_CHANGED
        listPosesMode = 'valid';
        const boundOk = await adapter.saveAndBindPose('scan');
        expect(boundOk.joint_names).toEqual(['j1', 'j2']);
        listPosesMode = 'switch_mid';
        await expect(adapter.saveAndBindPose('scan')).rejects.toMatchObject({ code: 'ENDPOINT_CHANGED' });

        // Re-unlock on new endpoint, verify lockOperator() surfaces HTTP 500 failure (returns false & sets flag),
        // and destroy() revokes active token
        await adapter.unlockOperator('2222');
        lockShouldFail500 = true;
        const lockOk = await adapter.lockOperator();
        expect(lockOk).toBe(false);
        expect(adapter.getAuthState().lastLockRevocationFailed).toBe(true);

        lockShouldFail500 = false;
        await adapter.unlockOperator('2222');
        const activeTok = adapter.getOperatorToken();
        expect(activeTok).toBeTruthy();
        await adapter.destroy();
        expect(lockCalls).toContainEqual({
          url: 'https://other-gw.local/edge2/api/v1/auth/lock',
          auth: `Bearer ${activeTok}`,
        });
      } finally {
        globalThis.fetch = origFetch;
        (globalThis as any).WebSocket = origWs;
      }
    });
  });

  describe('P1-2 (Contract B.3): Digest & Per-Asset SHA-256 Propagation + Pack Upload Helpers', () => {
    it('propagates scene_digest, tool_digest, and per-asset sha256 from armd bundle into PhysicsEngineWorker and verifies before VFS write', async () => {
      const makeTetraStl = (): Uint8Array => {
        const tris = [
          [[0, 0, 0], [0.06, 0, 0], [0, 0.04, 0]],
          [[0, 0, 0], [0, 0.04, 0], [0.01, 0.01, 0.05]],
          [[0, 0, 0], [0.01, 0.01, 0.05], [0.06, 0, 0]],
          [[0.06, 0, 0], [0.01, 0.01, 0.05], [0, 0.04, 0]],
        ];
        const buf = new ArrayBuffer(84 + 50 * tris.length);
        const dv = new DataView(buf);
        dv.setUint32(80, tris.length, true);
        tris.forEach((t, idx) => {
          const off = 84 + idx * 50;
          [0, 0, 1, ...t[0], ...t[1], ...t[2]].forEach((v, j) => dv.setFloat32(off + j * 4, v, true));
        });
        return new Uint8Array(buf);
      };

      const sceneMeshBytes = makeTetraStl();
      const toolMeshBytes = makeTetraStl();
      const sceneMeshSha = crypto.createHash('sha256').update(sceneMeshBytes).digest('hex');
      const toolMeshSha = crypto.createHash('sha256').update(toolMeshBytes).digest('hex');
      const sceneDigest = 'c'.repeat(64);
      const toolDigest = 'd'.repeat(64);

      const composedXml = `<mujoco model="armd_bundle_cell">
  <compiler angle="radian"/>
  <asset>
    <mesh name="workpiece" file="meshes/workpiece.stl"/>
    <mesh name="custom_jaw" file="tool_meshes/jaw.stl"/>
  </asset>
  <worldbody>
    <geom name="floor" type="plane" pos="0 0 -0.1" size="1 1 0.1"/>
    <body name="part" pos="0.25 0 0.02">
      <geom name="part_geom" type="mesh" mesh="workpiece"/>
    </body>
    <body name="base_link" pos="0 0 0">
      <body name="link1" pos="0 0 0.08"><joint name="joint1" axis="0 0 1" range="-3 3"/><geom type="box" size="0.02 0.02 0.02"/>
        <body name="link2" pos="0 0 0.05"><joint name="joint2" axis="0 1 0" range="-2 0"/><geom type="box" size="0.02 0.02 0.02"/>
          <body name="link3" pos="0 0 0.05"><joint name="joint3" axis="0 1 0" range="-2 0"/><geom type="box" size="0.02 0.02 0.02"/>
            <body name="link4" pos="0 0 0.05"><joint name="joint4" axis="0 0 1" range="-3 3"/><geom type="box" size="0.02 0.02 0.02"/>
              <body name="link5" pos="0 0 0.05"><joint name="joint5" axis="0 1 0" range="-2 2"/><geom type="box" size="0.02 0.02 0.02"/>
                <body name="link6" pos="0 0 0.05"><joint name="joint6" axis="0 0 1" range="-3 3"/><geom type="box" size="0.02 0.02 0.02"/>
                  <body name="end_link" pos="0 0 0.05"><site name="tcp" pos="0 0 0"/><geom name="jaw_vis" type="mesh" mesh="custom_jaw"/>
                    <body name="finger_left"><joint name="finger_left" type="slide" axis="0 1 0" range="0 0.04"/><geom name="left_front" type="box" size="0.01 0.005 0.01"/></body>
                    <body name="finger_right"><joint name="finger_right" type="slide" axis="0 -1 0" range="0 0.04"/><geom name="right_front" type="box" size="0.01 0.005 0.01"/></body>
                  </body>
                </body>
              </body>
            </body>
          </body>
        </body>
      </body>
    </body>
  </worldbody>
  <actuator>
    <velocity name="m1" joint="joint1"/><velocity name="m2" joint="joint2"/><velocity name="m3" joint="joint3"/>
    <velocity name="m4" joint="joint4"/><velocity name="m5" joint="joint5"/><velocity name="m6" joint="joint6"/>
    <velocity name="m7" joint="finger_left"/>
  </actuator>
</mujoco>`;

      const origFetch = globalThis.fetch;
      const uploadedPosts: Array<{ url: string; body: any }> = [];
      let tamperSceneAsset = false;

      globalThis.fetch = (async (input: RequestInfo | URL, init?: RequestInit) => {
        const u = String(input);
        if (u.endsWith('/api/v1/sandbox/catalog')) {
          return {
            ok: true,
            status: 200,
            json: async () => ({
              mode: 'wasm',
              active_scene: 'digest_cell',
              active_tool: 'custom_jaw_tool',
              active_policy: null,
              wasm_runtime_ready: true,
              scenes: [{ id: 'digest_cell', name: 'Digest Cell' }],
              tools: [{ id: 'custom_jaw_tool', name: 'Custom Jaw' }],
              policies: [],
            }),
          } as Response;
        }
        if (u.endsWith('/api/v1/sandbox/state')) {
          return {
            ok: true,
            status: 200,
            json: async () => ({
              mode: 'wasm',
              active_scene: 'digest_cell',
              active_tool: 'custom_jaw_tool',
              active_policy: null,
            }),
          } as Response;
        }
        if (u.endsWith('/api/v1/sandbox/bundle')) {
          return {
            ok: true,
            status: 200,
            json: async () => ({
              mode: 'wasm',
              active_scene: 'digest_cell',
              active_tool: 'custom_jaw_tool',
              active_policy: null,
              scene_digest: sceneDigest,
              tool_digest: toolDigest,
              composed_xml: composedXml,
              scene_manifest: {
                id: 'digest_cell',
                name: 'Digest Cell',
                robots: ['b601dm'],
                default_tool: 'custom_jaw_tool',
              },
              tool_manifest: {
                id: 'custom_jaw_tool',
                name: 'Custom Jaw',
                tcp_offset: [0, 0, 0],
                io: [],
              },
              scene_assets: [{ path: 'meshes/workpiece.stl', sha256: sceneMeshSha }],
              tool_assets: [{ path: 'tool_meshes/jaw.stl', sha256: toolMeshSha }],
            }),
          } as Response;
        }
        if (u.includes('/api/v1/sandbox/scenes/digest_cell/files/meshes/workpiece.stl')) {
          const out = tamperSceneAsset ? new Uint8Array(sceneMeshBytes).map((b, i) => (i === 0 ? b ^ 0xff : b)) : sceneMeshBytes;
          return { ok: true, status: 200, arrayBuffer: async () => out.buffer } as Response;
        }
        if (u.includes('/api/v1/sandbox/tools/custom_jaw_tool/files/tool_meshes/jaw.stl')) {
          return { ok: true, status: 200, arrayBuffer: async () => toolMeshBytes.buffer } as Response;
        }
        if (
          init?.method === 'POST' &&
          (u.endsWith('/api/v1/sandbox/scenes') || u.endsWith('/api/v1/sandbox/tools'))
        ) {
          const body = JSON.parse(String(init.body));
          uploadedPosts.push({ url: u, body });
          // Assert armd UploadSceneRequest / UploadToolRequest path-keyed wire map schema
          expect(body.files && typeof body.files === 'object' && !Array.isArray(body.files)).toBe(true);
          const isScene = u.endsWith('/api/v1/sandbox/scenes');
          const decoded: Array<[string, Buffer]> = [];
          for (const [rel, entry] of Object.entries(body.files as Record<string, any>)) {
            if (typeof entry === 'string') {
              decoded.push([rel, Buffer.from(entry, 'utf8')]);
            } else {
              expect(entry).toMatchObject({ encoding: 'base64', data: expect.any(String) });
              decoded.push([rel, Buffer.from(entry.data, 'base64')]);
            }
          }
          decoded.sort(([a], [b]) => (a < b ? -1 : a > b ? 1 : 0));
          const hasher = crypto.createHash('sha256');
          for (const [rel, buf] of decoded) {
            const lenBuf = Buffer.alloc(8);
            lenBuf.writeUInt32LE(buf.length >>> 0, 0);
            lenBuf.writeUInt32LE(Math.floor(buf.length / 0x100000000), 4);
            hasher.update(Buffer.from(rel, 'utf8'));
            hasher.update(Buffer.from([0x00]));
            hasher.update(lenBuf);
            hasher.update(buf);
          }
          const framedDigest = hasher.digest('hex');
          return {
            ok: true,
            status: 200,
            json: async () =>
              isScene
                ? { ok: true, id: body.id, pack_digest: framedDigest }
                : { ok: true, id: body.id, sha256: framedDigest },
          } as Response;
        }
        return { ok: false, status: 404, json: async () => ({ error: 'not found' }) } as Response;
      }) as typeof fetch;

      try {
        const adapter = new ArmdLiveAdapter();
        adapter.configureEndpoint('http://127.0.0.1:8765');

        // 1. uploadScenePack / uploadToolPack helpers: reject invalid pack locally, send path-keyed files map
        //    including primary XML (world.xml/tool.xml) & manifest (scene.json/tool.json), and read pack_digest/sha256
        await expect(
          adapter.uploadScenePack('bad.id', { 'a.stl': sceneMeshBytes })
        ).rejects.toMatchObject({ code: 'INVALID_PACK_ID' });
        expect(uploadedPosts).toHaveLength(0);

        const sceneXmlText = '<mujoco><asset><mesh file="meshes/workpiece.stl"/></asset><worldbody/></mujoco>';
        const upScene = await adapter.uploadScenePack(
          'digest_cell',
          { 'meshes/workpiece.stl': sceneMeshBytes },
          { xml: sceneXmlText }
        );
        expect(upScene.ok).toBe(true);
        expect(upScene.digest).toMatch(/^[0-9a-f]{64}$/);
        expect(Object.keys(uploadedPosts[0].body.files).sort()).toEqual([
          'meshes/workpiece.stl',
          'scene.json',
          'world.xml',
        ]);
        expect(uploadedPosts[0].body.files['world.xml']).toBe(sceneXmlText);
        expect(JSON.parse(uploadedPosts[0].body.files['scene.json'])).toMatchObject({ id: 'digest_cell' });
        expect(uploadedPosts[0].body.files['meshes/workpiece.stl']).toMatchObject({
          encoding: 'base64',
          data: expect.any(String),
        });
        expect(upScene.files.find((f) => f.path === 'meshes/workpiece.stl')?.sha256).toBe(sceneMeshSha);

        const upTool = await adapter.uploadToolPack('custom_jaw_tool', {
          'tool_meshes/jaw.stl': toolMeshBytes,
        });
        expect(upTool.ok).toBe(true);
        expect(upTool.digest).toMatch(/^[0-9a-f]{64}$/);
        expect(Object.keys(uploadedPosts[1].body.files).sort()).toEqual([
          'tool.json',
          'tool.xml',
          'tool_meshes/jaw.stl',
        ]);
        expect(JSON.parse(uploadedPosts[1].body.files['tool.json'])).toMatchObject({ id: 'custom_jaw_tool' });
        expect(uploadedPosts).toHaveLength(2);

        // 2. fetchSandboxBundle + fetchAndConvertArmdSceneAsset + cloneCustomSandboxAsset propagate digests & per-asset sha256
        const conv = await fetchAndConvertArmdSceneAsset(adapter);
        expect(conv.ok).toBe(true);
        if (!conv.ok) return;
        expect(conv.bundleData?.sceneDigest).toBe(sceneDigest);
        expect(conv.bundleData?.toolDigest).toBe(toolDigest);
        expect(conv.bundleData?.sceneAssets?.[0]).toMatchObject({
          path: 'meshes/workpiece.stl',
          sha256: sceneMeshSha,
        });
        expect(conv.bundleData?.toolAssets?.[0]).toMatchObject({
          path: 'tool_meshes/jaw.stl',
          sha256: toolMeshSha,
        });

        const clonedAsset = cloneCustomSandboxAsset(conv.asset)!;
        const attachedPayload = getArmdBundlePayload(clonedAsset)!;
        expect(attachedPayload.sceneDigest).toBe(sceneDigest);
        expect(attachedPayload.toolDigest).toBe(toolDigest);

        // Fetch asset bytes and load into PhysicsEngineWorker -> mounts both scene & tool packs under full 64-hex SHA-256
        const fetchedSceneBytes = await adapter.fetchSandboxPackAsset('scene', 'digest_cell', 'meshes/workpiece.stl');
        const fetchedToolBytes = await adapter.fetchSandboxPackAsset('tool', 'custom_jaw_tool', 'tool_meshes/jaw.stl');
        const wasmBundle = buildArmdWasmBundle({
          asset: clonedAsset,
          bundleData: attachedPayload,
          fetchedAssets: [
            { path: 'meshes/workpiece.stl', kind: 'scene', sha256: sceneMeshSha, bytes: fetchedSceneBytes },
            { path: 'tool_meshes/jaw.stl', kind: 'tool', sha256: toolMeshSha, bytes: fetchedToolBytes },
          ],
        });
        expect(wasmBundle.scene_digest).toBe(sceneDigest);
        expect(wasmBundle.tool_digest).toBe(toolDigest);

        const worker = new PhysicsEngineWorker();
        await worker.init('./public');
        await worker.loadBundle(wasmBundle, 42);

        const mounts = worker.getMountedPacks();
        expect(mounts.map((m) => m.mountDir).sort()).toEqual([
          `/working/packs/scene/digest_cell/${sceneDigest}`,
          `/working/packs/tool/custom_jaw_tool/${toolDigest}`,
        ]);
        const stagedXml = worker.getLastStagedXmlContent()!;
        expect(stagedXml).toContain(
          `/working/packs/scene/digest_cell/${sceneDigest}/meshes/workpiece.stl`
        );
        expect(stagedXml).toContain(
          `/working/packs/tool/custom_jaw_tool/${toolDigest}/tool_meshes/jaw.stl`
        );

        // 3. Tampered asset bytes fail per-asset SHA-256 verification BEFORE touching VFS
        tamperSceneAsset = true;
        const badBytes = await adapter.fetchSandboxPackAsset('scene', 'digest_cell', 'meshes/workpiece.stl');
        const badBundle = buildArmdWasmBundle({
          asset: clonedAsset,
          bundleData: attachedPayload,
          fetchedAssets: [
            { path: 'meshes/workpiece.stl', kind: 'scene', sha256: sceneMeshSha, bytes: badBytes },
            { path: 'tool_meshes/jaw.stl', kind: 'tool', sha256: toolMeshSha, bytes: fetchedToolBytes },
          ],
        });
        await expect(worker.loadBundle(badBundle, 42)).rejects.toMatchObject({
          code: 'ASSET_SHA256_MISMATCH',
        });
      } finally {
        globalThis.fetch = origFetch;
      }
    });
  });
});

function createMockIndexedDbFactory(): {
  factory: IDBFactory;
  rawInjectRecord: (dbName: string, storeName: string, key: string, value: unknown) => void;
} {
  const databases = new Map<string, Map<string, Map<string, unknown>>>();

  const getDbStores = (name: string): Map<string, Map<string, unknown>> => {
    let db = databases.get(name);
    if (!db) {
      db = new Map();
      databases.set(name, db);
    }
    return db;
  };

  const makeRequest = <T>(exec: () => T): IDBRequest<T> => {
    const req: any = {
      result: undefined,
      error: null,
      onsuccess: null,
      onerror: null,
    };
    setTimeout(() => {
      try {
        req.result = exec();
        req.onsuccess?.({ target: req });
      } catch (err) {
        req.error = err;
        req.onerror?.({ target: req });
      }
    }, 0);
    return req as IDBRequest<T>;
  };

  const factory = {
    open(name: string, _version?: number): IDBOpenDBRequest {
      const stores = getDbStores(name);
      const isNew = stores.size === 0;
      const db: any = {
        name,
        version: _version ?? 1,
        onversionchange: null,
        objectStoreNames: {
          contains: (s: string) => stores.has(s),
        },
        createObjectStore: (s: string) => {
          if (!stores.has(s)) stores.set(s, new Map());
          return { createIndex: () => {} };
        },
        transaction: (storeNames: string | string[], _mode?: string) => {
          const names = Array.isArray(storeNames) ? storeNames : [storeNames];
          const tx: any = {
            error: null,
            oncomplete: null,
            onerror: null,
            onabort: null,
            objectStore: (sName: string) => {
              if (!names.includes(sName)) {
                throw new Error(`Store ${sName} not in transaction`);
              }
              let map = stores.get(sName);
              if (!map) {
                map = new Map();
                stores.set(sName, map);
              }
              return {
                put: (val: any) =>
                  makeRequest(() => {
                    const key = String(val?.id ?? val?.key ?? '');
                    map!.set(key, JSON.parse(JSON.stringify(val)));
                    return key;
                  }),
                get: (key: string) =>
                  makeRequest(() => {
                    const v = map!.get(String(key));
                    return v === undefined ? undefined : JSON.parse(JSON.stringify(v));
                  }),
                getAll: () =>
                  makeRequest(() =>
                    Array.from(map!.values()).map((v) => JSON.parse(JSON.stringify(v)))
                  ),
                delete: (key: string) =>
                  makeRequest(() => {
                    map!.delete(String(key));
                    return undefined;
                  }),
                clear: () =>
                  makeRequest(() => {
                    map!.clear();
                    return undefined;
                  }),
              };
            },
          };
          setTimeout(() => tx.oncomplete?.({ target: tx }), 5);
          return tx;
        },
        close: () => {},
      };

      const openReq: any = {
        result: db,
        error: null,
        onupgradeneeded: null,
        onsuccess: null,
        onerror: null,
        onblocked: null,
      };
      setTimeout(() => {
        if (isNew) {
          openReq.onupgradeneeded?.({ target: openReq });
        }
        openReq.onsuccess?.({ target: openReq });
      }, 0);
      return openReq as IDBOpenDBRequest;
    },
  } as unknown as IDBFactory;

  return {
    factory,
    rawInjectRecord: (dbName, storeName, key, value) => {
      const db = getDbStores(dbName);
      let s = db.get(storeName);
      if (!s) {
        s = new Map();
        db.set(storeName, s);
      }
      s.set(key, value);
    },
  };
}

describe('P1-3: Versioned IndexedDB Workspace Persistence (sandboxStore.ts)', () => {
  it('supports save/load/list/delete round-trip and falls back cleanly when indexedDB is absent or throws', async () => {
    const store = createSandboxStore({ indexedDB: null });
    expect(store.schema).toBe(STORE_SCHEMA);
    expect(store.schemaVersion).toBe(SCHEMA_VERSION);
    expect(await store.getBackendKind()).toBe('memory');

    const proj1 = await store.saveProject({
      id: 'proj_pcb_1',
      name: 'PCB NG Sorter',
      updatedAt: 1_700_000_001_000,
      sceneId: 'template_pcb',
      toolId: 'suction',
      robot: 'b601dm',
      blocks: [
        { id: 'd1', kind: 'detect', vision: 'yolo', targetLabel: 'pcb' },
        { id: 'm1', kind: 'move_pose', pose: 'inspect_top', speed_scale: 0.4 },
        { id: 'b1', kind: 'branch_ng', condition: 'ng', ng_pose: 'bin_ng', ok_pose: 'primary', speed_scale: 0.3 },
      ],
      customPackMeta: { id: 'pack_1', source: 'local', baseTemplateId: 'template_pcb' },
      poseBindings: {
        inspect_top: {
          name: 'inspect_top',
          pose_id: '01JINSP0000000000000000001',
          content_sha256: 'a'.repeat(64),
        },
      },
    });
    expect(proj1.schema).toBe('rebot-sandbox-store/v1');
    expect(proj1.schemaVersion).toBe(1);
    expect(proj1.blocks[1]).toEqual({ id: 'm1', kind: 'move_pose', pose: 'inspect_top', speed_scale: 0.4 });

    const proj2 = await store.saveProject({
      id: 'proj_coffee_2',
      name: 'Coffee Station',
      updatedAt: 1_700_000_002_000,
      sceneId: 'template_coffee',
      toolId: 'wide_cup_gripper',
      robot: 'b601dm',
      blocks: [{ id: 'd2', kind: 'detect', vision: 'yolo' }],
    });

    await store.setActiveProjectId(proj1.id);
    expect(await store.getActiveProjectId()).toBe('proj_pcb_1');

    const loaded = await store.loadProject('proj_pcb_1');
    expect(loaded).not.toBeNull();
    expect(loaded?.poseBindings.inspect_top?.pose_id).toBe('01JINSP0000000000000000001');
    expect(loaded?.customPackMeta?.id).toBe('pack_1');
    // Mutating returned object does not mutate stored state
    loaded!.name = 'MUTATED';
    expect((await store.loadProject('proj_pcb_1'))?.name).toBe('PCB NG Sorter');

    const list = await store.listProjects();
    expect(list.map((p) => p.id)).toEqual([proj2.id, proj1.id]);

    expect(await store.deleteProject(proj1.id)).toBe(true);
    expect(await store.loadProject(proj1.id)).toBeNull();
    expect(await store.getActiveProjectId()).toBeNull();
    expect(await store.deleteProject('does_not_exist')).toBe(false);

    // Throwing IDBFactory falls back to memory without rejecting
    const throwingIdb = {
      open: () => {
        throw new Error('SecurityError: IDB disabled');
      },
    } as unknown as IDBFactory;
    const fallbackStore = createSandboxStore({ indexedDB: throwingIdb });
    expect(await fallbackStore.getBackendKind()).toBe('memory');
    const saved = await fallbackStore.saveProject({
      id: 'safe_fallback',
      name: 'Private Mode Project',
      sceneId: 'template_so101_pick',
      toolId: 'default',
      robot: 'so-arm101',
      blocks: [{ id: 'm_pick', kind: 'move_pose', pose: 'pick', speed_scale: 0.3 }],
    });
    expect(saved.robot).toBe('so-arm101');
    expect((await fallbackStore.loadProject('safe_fallback'))?.name).toBe('Private Mode Project');
  });

  it('validates versioned IndexedDB records, runs migrations, and recovers from corrupt DB entries', async () => {
    const mockIdb = createMockIndexedDbFactory();
    const store = createSandboxStore({
      dbName: 'test_p13_idb',
      indexedDB: mockIdb.factory,
      migrations: {
        0: (raw) => ({
          ...raw,
          schema: STORE_SCHEMA,
          schemaVersion: 1,
          sceneId: raw.legacyScene ?? 'template_pcb',
          toolId: 'suction',
          robot: 'b601dm',
          customPackMeta: { migratedFromV0: true },
          poseBindings: {},
        }),
      },
    });

    expect(await store.getBackendKind()).toBe('indexeddb');
    await store.saveProject({
      id: 'valid_proj',
      name: 'Valid IDB Project',
      updatedAt: 1_700_000_010_000,
      sceneId: 'template_pcb',
      toolId: 'suction',
      robot: 'b601dm',
      blocks: [
        { id: 'd1', kind: 'detect', vision: 'yolo' },
        { id: 'br1', kind: 'branch_ng', condition: 'ng', ng_pose: 'bin_ng', ok_pose: 'primary', speed_scale: 0.3 },
      ],
    });

    // Inject corrupt entries + a legacy v0 entry + a future v99 entry directly into mock IndexedDB
    mockIdb.rawInjectRecord('test_p13_idb', 'projects', 'corrupt_null_blocks', {
      id: 'corrupt_null_blocks',
      name: 'Broken',
      schema: STORE_SCHEMA,
      schemaVersion: 1,
      sceneId: 'template_pcb',
      toolId: 'suction',
      robot: 'b601dm',
      blocks: 'not-an-array',
    });
    mockIdb.rawInjectRecord('test_p13_idb', 'projects', 'corrupt_wrong_schema', {
      id: 'corrupt_wrong_schema',
      name: 'Wrong Schema',
      schema: 'other/v1',
      schemaVersion: 1,
      sceneId: 'template_pcb',
      toolId: 'suction',
      robot: 'b601dm',
      blocks: [{ id: 'd1', kind: 'detect', vision: 'yolo' }],
    });
    mockIdb.rawInjectRecord('test_p13_idb', 'projects', 'future_v99', {
      id: 'future_v99',
      name: 'Future Schema',
      schema: 'rebot-sandbox-store/v99',
      schemaVersion: 99,
      sceneId: 'template_pcb',
      toolId: 'suction',
      robot: 'b601dm',
      blocks: [{ id: 'd1', kind: 'detect', vision: 'yolo' }],
    });
    mockIdb.rawInjectRecord('test_p13_idb', 'projects', 'legacy_v0', {
      id: 'legacy_v0',
      name: 'Legacy V0 Project',
      updatedAt: 1_700_000_005_000,
      legacyScene: 'template_pcb',
      blocks: [{ id: 'm1', kind: 'move_pose', pose: 'scan', speed_scale: 0.9 }],
    });

    const listed = await store.listProjects();
    expect(listed.map((p) => p.id)).toEqual(['valid_proj', 'legacy_v0']);
    expect(store.getLastCorruptSkippedCount()).toBe(3);

    const migrated = await store.loadProject('legacy_v0');
    expect(migrated?.schema).toBe(STORE_SCHEMA);
    expect(migrated?.schemaVersion).toBe(SCHEMA_VERSION);
    expect(migrated?.customPackMeta).toEqual({ migratedFromV0: true });
    expect((migrated?.blocks[0] as any).speed_scale).toBe(0.5);

    expect(await store.loadProject('corrupt_null_blocks')).toBeNull();
    expect(await store.loadProject('future_v99')).toBeNull();
    expect(migrateAndValidateProjectRecord(null)).toBeNull();
    expect(migrateAndValidateProjectRecord({ schemaVersion: -1 })).toBeNull();
    store.close();
  });
});

describe('P1-3: move_pose & branch_ng Workflow Blocks (Spec, UI, WASM, Live, Python 3.8)', () => {
  it('validates move_pose and branch_ng blocks, clamps speed_scale to 0.1..0.5, and rejects unsafe inputs', () => {
    expect(clampFirstRunMoveSpeed(0.95)).toBe(0.5);
    expect(clampFirstRunMoveSpeed(0.02)).toBe(0.1);
    expect(clampFirstRunMoveSpeed(0.35)).toBe(0.35);
    expect(resolveSandboxPoseName('pick')).toBe('pick_target');
    expect(resolveSandboxPoseName('custom_bin_2')).toBe('custom_bin_2');

    const validRes = validateSandboxBlocks(
      [
        { id: 'd1', kind: 'detect', vision: 'yolo', targetLabel: 'pcb' },
        { id: 'm1', kind: 'move_pose', pose: 'inspect_a', speed_scale: 0.9 },
        { id: 'b1', kind: 'branch_ng', condition: 'not_holding', ng_pose: 'bin_ng', ok_pose: 'tray_ok', speed_scale: 0.05 },
      ],
      'template_pcb'
    );
    expect(validRes.ok).toBe(true);
    if (validRes.ok) {
      expect(validRes.blocks[1]).toEqual({ id: 'm1', kind: 'move_pose', pose: 'inspect_a', speed_scale: 0.5 });
      expect(validRes.blocks[2]).toEqual({
        id: 'b1',
        kind: 'branch_ng',
        condition: 'not_holding',
        ng_pose: 'bin_ng',
        ok_pose: 'tray_ok',
        speed_scale: 0.1,
      });
    }

    // Also validates via validateSandboxPatch
    expect(
      validateSandboxPatch(
        { blocks: [{ id: 'm1', kind: 'move_pose', pose: 'scan', speed_scale: 0.4 }] },
        'template_coffee'
      ).ok
    ).toBe(true);

    // Rejects unsafe pose names, invalid conditions, out-of-range speed_scale, unknown keys
    expect(validateSandboxBlocks([{ id: 'm1', kind: 'move_pose', pose: 'bad pose!' }], 'template_pcb').ok).toBe(false);
    expect(validateSandboxBlocks([{ id: 'm1', kind: 'move_pose', pose: 'scan', speed_scale: 1.5 }], 'template_pcb').ok).toBe(false);
    expect(validateSandboxBlocks([{ id: 'm1', kind: 'move_pose', pose: 'scan', speed_scale: 0 }], 'template_pcb').ok).toBe(false);
    expect(validateSandboxBlocks([{ id: 'b1', kind: 'branch_ng', condition: 'invalid_cond' }], 'template_pcb').ok).toBe(false);
    expect(validateSandboxBlocks([{ id: 'b1', kind: 'branch_ng', ng_pose: 'bad;rm' }], 'template_pcb').ok).toBe(false);
    expect(validateSandboxBlocks([{ id: 'b1', kind: 'branch_ng', evil: 1 }], 'template_pcb').ok).toBe(false);
    expect(createSandboxBlock('move_pose', 'template_pcb')).toMatchObject({ kind: 'move_pose', pose: 'scan', speed_scale: 0.3 });
    expect(createSandboxBlock('branch_ng', 'template_pcb')).toMatchObject({
      kind: 'branch_ng',
      condition: 'ng',
      ng_pose: 'bin_ng',
      ok_pose: 'primary',
      speed_scale: 0.3,
    });
  });

  it('supports adding, editing, and project switching for move_pose & branch_ng in SandboxWorkbench UI', async () => {
    await withTestDom(async () => {
      const tpl = getTemplate('template_pcb')!;
      let blocks: ExtendedSandboxBlock[] = [
        { id: 'd1', kind: 'detect', vision: 'yolo' },
        { id: 'm1', kind: 'move_pose', pose: 'scan', speed_scale: 0.3 },
        { id: 'b1', kind: 'branch_ng', condition: 'ng', ng_pose: 'bin_ng', ok_pose: 'primary', speed_scale: 0.3 },
      ];
      let switchedTo: string | null = null;
      let createdNew = 0;
      let deletedId: string | null = null;

      const wb = buildSandboxWorkbench({
        templateId: 'template_pcb',
        scene: { dividerHeightMm: 50, aoiColumnEnabled: false, shuttleMode: 'off', jitterMm: 0, ngRatePct: 0 },
        blocks: blocks as unknown as SandboxBlock[],
        config: { ...tpl.initialConfig, toolId: 'suction' },
        activeTab: 'blocks',
        expandedBlockId: 'm1',
        disabled: false,
        projectStore: {
          projects: [
            { id: 'p1', name: 'PCB Line A', updatedAt: 200, sceneId: 'template_pcb' },
            { id: 'p2', name: 'Coffee Line B', updatedAt: 100, sceneId: 'template_coffee' },
          ],
          activeProjectId: 'p1',
          storageBackend: 'indexeddb',
          onSelectProject: (id) => {
            switchedTo = id;
          },
          onNewProject: () => {
            createdNew += 1;
          },
          onDeleteProject: (id) => {
            deletedId = id;
          },
        },
        onTabChange: () => {},
        onBlocksChange: (next) => {
          blocks = next as unknown as ExtendedSandboxBlock[];
        },
        onSceneChange: () => {},
        onResetDefaults: () => {},
      }) as unknown as TestDomNode;

      // Project switcher controls
      expect(wb.querySelector('[data-testid="sandbox-project-storage-badge"]')?.textContent).toBe('IDB');
      const selectEl = wb.querySelector('[data-testid="sandbox-project-select"]')!;
      selectEl.value = 'p2';
      selectEl.dispatchEvent({ type: 'change' });
      expect(switchedTo).toBe('p2');
      wb.querySelector('[data-testid="sandbox-project-new-btn"]')!.click();
      expect(createdNew).toBe(1);
      wb.querySelector('[data-testid="sandbox-project-del-btn"]')!.click();
      expect(deletedId).toBe('p1');

      // Edit move_pose pose input & verify callback
      const poseInput = wb.querySelector('[data-testid="block-1-pose-input"]')!;
      expect(poseInput).not.toBeNull();
      poseInput.value = 'fixture_inspect';
      poseInput.dispatchEvent({ type: 'change' });
      expect((blocks[1] as any).pose).toBe('fixture_inspect');

      // Add a new branch_ng block via add bar
      wb.querySelector('[data-testid="sandbox-add-branch_ng"]')!.click();
      expect(blocks[blocks.length - 1].kind).toBe('branch_ng');

      // Re-render with branch_ng expanded and edit condition & poses
      const wbBranch = buildSandboxWorkbench({
        templateId: 'template_pcb',
        scene: { dividerHeightMm: 50, aoiColumnEnabled: false, shuttleMode: 'off', jitterMm: 0, ngRatePct: 0 },
        blocks: blocks as unknown as SandboxBlock[],
        config: { ...tpl.initialConfig, toolId: 'suction' },
        activeTab: 'blocks',
        expandedBlockId: 'b1',
        disabled: false,
        onTabChange: () => {},
        onBlocksChange: (next) => {
          blocks = next as unknown as ExtendedSandboxBlock[];
        },
        onSceneChange: () => {},
        onResetDefaults: () => {},
      }) as unknown as TestDomNode;

      wbBranch.querySelector('[data-testid="block-2-condition-not_holding"]')!.click();
      expect((blocks[2] as any).condition).toBe('not_holding');
      const ngInput = wbBranch.querySelector('[data-testid="block-2-ng-pose-input"]')!;
      ngInput.value = 'quarantine_a';
      ngInput.dispatchEvent({ type: 'change' });
      expect((blocks[2] as any).ng_pose).toBe('quarantine_a');
    });
  });

  it('executes move_pose and branch_ng deterministically in WASM PhysicsEngineWorker (OK, NG, and not_holding)', async () => {
    const bundlePath = path.resolve(process.cwd(), 'public/bundles', 'template_pcb', 'bundle.json');
    const bundle = JSON.parse(fs.readFileSync(bundlePath, 'utf8')) as BundleFile;
    bundle.bundle_url = path.resolve(process.cwd(), 'public/bundles', 'template_pcb') + '/';

    const worker = new PhysicsEngineWorker();
    await worker.init('./public');
    await worker.loadBundle(bundle, 42);

    const tpl = getTemplate('template_pcb')!;
    const workflowBlocks: ExtendedSandboxBlock[] = [
      { id: 'd1', kind: 'detect', vision: 'yolo' },
      { id: 'm1', kind: 'move_pose', pose: 'scan', speed_scale: 0.4 },
      { id: 'p1', kind: 'pick' },
      { id: 'v1', kind: 'via', clearance: 'high', viaZ: 0.11 },
      { id: 'b1', kind: 'branch_ng', condition: 'ng', ng_pose: 'bin_ng', ok_pose: 'primary', speed_scale: 0.3 },
    ];

    // 1. OK branch (ngRatePct = 0) -> routes to primary
    const okScene = {
      dividerHeightMm: 50 as const,
      aoiColumnEnabled: false,
      shuttleMode: 'off' as const,
      jitterMm: 0 as const,
      ngRatePct: 0 as const,
    };
    const okCfg: JobRunConfig = {
      ...tpl.initialConfig,
      ...blocksToJobConfigPatch('template_pcb', workflowBlocks, okScene),
      sandboxScene: okScene,
      sandboxBlocks: workflowBlocks as unknown as SandboxBlock[],
    };
    const okRes = await worker.runJobProgram(okCfg, undefined, true);
    expect(okRes.success).toBe(true);
    expect(okRes.stagesCompleted.move_pose_scan).toBe(true);
    expect(okRes.stagesCompleted.branch_ok_taken).toBe(true);
    expect(okRes.stagesCompleted.branch_ok_primary).toBe(true);
    expect(okRes.finalIo.branch_ng_taken).toBe(0);

    // 2. NG branch (ngRatePct = 100) -> routes to bin_ng
    worker.resetScene(42);
    const ngScene = { ...okScene, ngRatePct: 100 as const };
    const ngCfg: JobRunConfig = {
      ...tpl.initialConfig,
      ...blocksToJobConfigPatch('template_pcb', workflowBlocks, ngScene),
      sandboxScene: ngScene,
      sandboxBlocks: workflowBlocks as unknown as SandboxBlock[],
    };
    const ngRes = await worker.runJobProgram(ngCfg, undefined, true);
    expect(ngRes.success).toBe(true);
    expect(ngRes.stagesCompleted.branch_ng_taken).toBe(true);
    expect(ngRes.stagesCompleted.branch_ng_bin_ng).toBe(true);
    expect(ngRes.stagesCompleted.ng_bin).toBe(true);
    expect(ngRes.stagesCompleted.quarantined).toBe(true);
    expect(ngRes.finalIo.routed_ng_quarantine).toBe(1);
    expect(ngRes.finalIo.ng_sorted_correctly).toBe(1);

    // 3. not_holding branch without pick -> falls back cleanly to bin_ng move_pose
    worker.resetScene(42);
    const notHoldBlocks: ExtendedSandboxBlock[] = [
      { id: 'd1', kind: 'detect', vision: 'yolo' },
      { id: 'b1', kind: 'branch_ng', condition: 'not_holding', ng_pose: 'bin_ng', ok_pose: 'primary', speed_scale: 0.3 },
    ];
    const notHoldCfg: JobRunConfig = {
      ...tpl.initialConfig,
      ...blocksToJobConfigPatch('template_pcb', notHoldBlocks, okScene),
      sandboxScene: okScene,
      sandboxBlocks: notHoldBlocks as unknown as SandboxBlock[],
    };
    const notHoldRes = await worker.runJobProgram(notHoldCfg, undefined, true);
    expect(notHoldRes.success).toBe(true);
    expect(notHoldRes.stagesCompleted.branch_ng_taken).toBe(true);
    expect(notHoldRes.stagesCompleted.ng_bin).toBeUndefined();
    expect(notHoldRes.stagesCompleted.quarantined).toBeUndefined();
    expect(notHoldRes.finalIo.routed_ng_quarantine).toBeUndefined();
  }, 30000);

  it('executes move_pose and branch_ng (OK & NG branches) via ArmdLiveAdapter.runSandboxBlocksLive', async () => {
    const origFetch = globalThis.fetch;
    const origWs = (globalThis as any).WebSocket;

    const runScenario = async (opts: {
      boardNg: boolean;
      holding?: boolean;
      detectHits?: Array<{ label: string; score: number; box_norm: [number, number, number, number] }>;
      blocks: ExtendedSandboxBlock[];
    }) => {
      const sentCommands: Array<{ path: string; body: any }> = [];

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
          if (msg.type === 'acquire_lease') {
            setTimeout(() => {
              this.onmessage?.({
                data: JSON.stringify({
                  type: 'lease_granted',
                  seq: msg.seq,
                  generation: 9,
                  client_id: msg.client_id,
                }),
              });
            }, 0);
          } else if (msg.type === 'command') {
            sentCommands.push({ path: msg.path, body: msg.body });
            setTimeout(() => {
              if (msg.path.startsWith('/api/v1/action/')) {
                const actId = msg.request_id + 500;
                this.onmessage?.({
                  data: JSON.stringify({
                    type: 'command_ack',
                    request_id: msg.request_id,
                    ok: true,
                    action_id: actId,
                    duration_s: 0.02,
                  }),
                });
                setTimeout(() => {
                  this.onmessage?.({
                    data: JSON.stringify({
                      positions: [0, 0, 0, 0, 0, 1.57, 0],
                      action: { id: actId, state: 'done', holding: opts.holding ?? true },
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
      globalThis.fetch = (async (url: string) => {
        const u = String(url);
        if (u.includes('/api/v1/observation/schema')) {
          return {
            ok: true,
            status: 200,
            json: async () => ({
              robot: 'b601dm',
              dof: 7,
              capabilities: { poses: true, place: true, grasp: true },
              active_tool: {
                schema_version: 1,
                id: 'default',
                is_stock: true,
                kind: 'gripper',
                tcp_offset_m: [0, 0, 0],
                config_digest: computeToolConfigDigestSync({ id: 'default', kind: 'gripper' }, 'b601dm'),
                pack_digest: null,
                commissioning_required: false,
              },
            }),
          } as any;
        }
        if (u.includes('/api/v1/observation')) {
          return {
            ok: true,
            status: 200,
            json: async () => ({
              epoch_id: 1,
              safety_state: 'idle',
              positions: [0, 0, 0, 0, 0, 1.57, 0],
              io: { board_ng: opts.boardNg },
            }),
          } as any;
        }
        if (u.includes('/api/v1/detection/trigger')) {
          return {
            ok: true,
            status: 200,
            json: async () => ({
              frame_id: 1,
              ts_ms: 100,
              detections:
                opts.detectHits ?? [{ label: opts.boardNg ? 'cup_ng' : 'cup', score: 0.92, box_norm: [0.3, 0.3, 0.5, 0.5] }],
            }),
          } as any;
        }
        if (u.includes('/api/v1/action/grasp')) {
          return { ok: true, status: 200, json: async () => ({ reachable: true }) } as any;
        }
        return { ok: true, status: 200, json: async () => ({ ok: true }) } as any;
      }) as any;

      const adapter = new ArmdLiveAdapter();
      adapter.configureEndpoint('http://192.168.42.1:8765');
      const res = await adapter.runSandboxBlocksLive(
        opts.blocks,
        {
          toolId: 'default',
          speedScale: 0.9,
          linearSpeedMps: 0.04,
          keepoutActive: false,
        },
        { speedScaleCap: 0.3 }
      );
      await adapter.destroy();
      return { res, sentCommands };
    };

    try {
      const blocks: ExtendedSandboxBlock[] = [
        { id: 'd1', kind: 'detect', vision: 'yolo', targetLabel: '' },
        { id: 'm1', kind: 'move_pose', pose: 'pick', speed_scale: 0.8 },
        { id: 'm2', kind: 'move_pose', pose: 'bin_a', speed_scale: 0.25 },
        { id: 'p1', kind: 'pick' },
        { id: 'b1', kind: 'branch_ng', condition: 'ng', ng_pose: 'bin_ng_custom', ok_pose: 'tray_a', speed_scale: 0.8 },
      ];

      // 1. OK branch -> place at tray_a; move_pose('pick') maps canonically to 'pick_target' with speed capped <= 0.3
      const okRun = await runScenario({ boardNg: false, blocks });
      expect(okRun.res.success).toBe(true);
      expect(okRun.res.stagesCompleted.move_pose_pick_target).toBe(true);
      expect(okRun.res.stagesCompleted.move_pose_bin_a).toBe(true);
      expect(okRun.res.stagesCompleted.branch_ok_taken).toBe(true);
      expect(okRun.res.stagesCompleted.branch_ok_tray_a).toBe(true);
      const moveCmds = okRun.sentCommands.filter((c) => c.path === '/api/v1/action/move_to_pose');
      expect(moveCmds.find((c) => c.body.name === 'pick_target')?.body.speed_scale).toBe(0.3);
      expect(moveCmds.find((c) => c.body.name === 'bin_a')?.body.speed_scale).toBe(0.25);
      const okPlace = okRun.sentCommands.find((c) => c.path === '/api/v1/action/place');
      expect(okPlace?.body.pose).toBe('tray_a');
      expect(okPlace?.body.speed_scale).toBe(0.3);

      // 2. NG branch -> place at bin_ng_custom
      const ngRun = await runScenario({ boardNg: true, blocks });
      expect(ngRun.res.success).toBe(true);
      expect(ngRun.res.stagesCompleted.branch_ng_taken).toBe(true);
      expect(ngRun.res.stagesCompleted.branch_ng_bin_ng_custom).toBe(true);
      expect(ngRun.res.stagesCompleted.ng_bin).toBe(true);
      const ngPlace = ngRun.sentCommands.find((c) => c.path === '/api/v1/action/place');
      expect(ngPlace?.body.pose).toBe('bin_ng_custom');

      // 3. not_holding branch -> pick returns holding:false, routes via move_to_pose('bin_ng')
      const notHoldRun = await runScenario({
        boardNg: false,
        holding: false,
        blocks: [
          { id: 'd1', kind: 'detect', vision: 'yolo' },
          { id: 'p1', kind: 'pick' },
          { id: 'b1', kind: 'branch_ng', condition: 'not_holding', ng_pose: 'bin_ng', ok_pose: 'primary', speed_scale: 0.3 },
        ],
      });
      expect(notHoldRun.res.success).toBe(true);
      expect(notHoldRun.res.stagesCompleted.pick_missed).toBe(true);
      expect(notHoldRun.res.stagesCompleted.branch_ng_taken).toBe(true);
      expect(
        notHoldRun.sentCommands.some((c) => c.path === '/api/v1/action/move_to_pose' && c.body.name === 'bin_ng')
      ).toBe(true);

      // 4. detect_fail branch -> empty detections triggers branch_ng('detect_fail') -> move_to_pose('fallback_pose')
      const detectFailRun = await runScenario({
        boardNg: false,
        detectHits: [],
        blocks: [
          { id: 'd1', kind: 'detect', vision: 'yolo' },
          { id: 'b1', kind: 'branch_ng', condition: 'detect_fail', ng_pose: 'fallback_pose', ok_pose: 'primary', speed_scale: 0.2 },
        ],
      });
      expect(detectFailRun.res.success).toBe(true);
      expect(detectFailRun.res.stagesCompleted.detect_failed).toBe(true);
      expect(detectFailRun.res.stagesCompleted.branch_ng_taken).toBe(true);
      expect(detectFailRun.res.stagesCompleted.branch_ng_fallback_pose).toBe(true);
    } finally {
      globalThis.fetch = origFetch;
      (globalThis as any).WebSocket = origWs;
    }
  });

  it('emits valid Python 3.8 code for move_pose & branch_ng and includes all referenced poses in REQUIRED_POSES', () => {
    const py = renderSandboxPython38Script({
      templateId: 'template_coffee',
      robot: 'b601dm',
      toolId: 'default',
      speedScale: 0.3,
      linearSpeedMps: 0.04,
      viaPointZ: 0.11,
      dwellS: 1.5,
      ngSorting: true,
      cycles: 2,
      scene: { dividerHeightMm: 50, aoiColumnEnabled: false, shuttleMode: 'off', jitterMm: 0, ngRatePct: 0 },
      blocks: [
        { id: 'd1', kind: 'detect', vision: 'yolo', targetLabel: 'cup' },
        { id: 'm1', kind: 'move_pose', pose: 'pick', speed_scale: 0.9 },
        { id: 'm2', kind: 'move_pose', pose: 'inspect_top', speed_scale: 0.25 },
        { id: 'p1', kind: 'pick' },
        {
          id: 'b1',
          kind: 'branch_ng',
          condition: 'ng',
          ng_pose: 'quarantine_a',
          ok_pose: 'serve_tray',
          speed_scale: 0.8,
        },
        {
          id: 'b2',
          kind: 'branch_ng',
          condition: 'not_holding',
          ng_pose: 'retry_bin',
          ok_pose: 'primary',
          speed_scale: 0.2,
        },
      ],
      poseBindings: [
        { name: 'scan', pose_id: '01JSCAN0000000000000000001', content_sha256: '1'.repeat(64) },
        { name: 'pick_target', pose_id: '01JPICK0000000000000000002', content_sha256: '2'.repeat(64) },
        { name: 'inspect_top', pose_id: '01JINSP0000000000000000003', content_sha256: '3'.repeat(64) },
        { name: 'quarantine_a', pose_id: '01JQUAR0000000000000000004', content_sha256: '4'.repeat(64) },
        { name: 'serve_tray', pose_id: '01JSERV0000000000000000005', content_sha256: '5'.repeat(64) },
        { name: 'retry_bin', pose_id: '01JRETR0000000000000000006', content_sha256: '6'.repeat(64) },
        { name: 'primary', pose_id: '01JPRIM0000000000000000007', content_sha256: '7'.repeat(64) },
        { name: 'home', pose_id: '01JHOME0000000000000000008', content_sha256: '8'.repeat(64) },
      ],
    });

    // Must parse strictly as Python 3.8
    execFileSync(
      'python3',
      ['-c', 'import sys, ast; ast.parse(sys.stdin.read(), feature_version=(3, 8))'],
      { input: py, encoding: 'utf8' }
    );

    // Emits clamped move_to_pose and branch_ng conditional routing (<= SPEED_SCALE 0.30)
    expect(py).toContain('arm.move_to_pose("pick_target", speed_scale=0.30');
    expect(py).toContain('arm.move_to_pose("inspect_top", speed_scale=0.25');
    expect(py).toContain('if is_ng:');
    expect(py).toContain('arm.place(pose="quarantine_a", speed_scale=0.30');
    expect(py).toContain('arm.place(pose="serve_tray", speed_scale=0.30');
    expect(py).toContain('if not is_holding:');
    expect(py).toContain('arm.move_to_pose("retry_bin", speed_scale=0.20');

    // REQUIRED_POSES includes scan, pick_target (canonicalized from 'pick'), inspect_top, quarantine_a, serve_tray, retry_bin, primary, home
    const requiredPoseNamesRaw = execFileSync(
      'python3',
      [
        '-c',
        [
          'import ast, json, sys',
          'tree = ast.parse(sys.stdin.read())',
          'for node in tree.body:',
          '    if isinstance(node, ast.Assign):',
          '        for t in node.targets:',
          '            if getattr(t, "id", None) == "REQUIRED_POSES":',
          '                val = ast.literal_eval(node.value)',
          '                print(json.dumps([p["name"] for p in val]))',
        ].join('\n'),
      ],
      { input: py, encoding: 'utf8' }
    );
    const requiredPoseNames = JSON.parse(requiredPoseNamesRaw.trim());
    expect(requiredPoseNames).toEqual(
      expect.arrayContaining([
        'scan',
        'pick_target',
        'inspect_top',
        'quarantine_a',
        'serve_tray',
        'retry_bin',
        'primary',
        'home',
      ])
    );
  });
});

describe('P1-4: L1 3-Step Interactive OnboardingTour', () => {
  function makeMemoryStorage(initial: Record<string, string> = {}): OnboardingStorageLike & {
    data: Map<string, string>;
  } {
    const data = new Map<string, string>(Object.entries(initial));
    return {
      data,
      getItem: (k: string) => (data.has(k) ? data.get(k)! : null),
      setItem: (k: string, v: string) => {
        data.set(k, String(v));
      },
      removeItem: (k: string) => {
        data.delete(k);
      },
    };
  }

  it('progresses through steps 0 -> 1 -> 2 -> completed, supports back, and persists completion', async () => {
    await withTestDom(({ body }) => {
      const prevLang = getLang();
      setLang('en');
      try {
        const storage = makeMemoryStorage();
        let completedCalls = 0;
        const actionSteps: number[] = [];
        const tour = new OnboardingTour({
          storage,
          onComplete: () => {
            completedCalls++;
          },
          onAction: (idx) => {
            actionSteps.push(idx);
          },
        });
        body.append(tour.root);

        expect(tour.startIfFirstVisit()).toBe(true);
        expect(tour.isOpen()).toBe(true);
        expect(tour.getState().step).toBe(0);
        expect(tour.root.hidden).toBe(false);

        const backBtn = tour.root.querySelector('[data-testid="onboarding-back-btn"]')!;
        const nextBtn = tour.root.querySelector('[data-testid="onboarding-next-btn"]')!;
        const actionBtn = tour.root.querySelector('[data-testid="onboarding-action-btn"]')!;
        const progressEl = tour.root.querySelector('[data-testid="onboarding-step-progress"]')!;
        const titleEl = tour.root.querySelector('[data-testid="onboarding-step-title"]')!;

        expect(backBtn.disabled).toBe(true);
        expect(progressEl.textContent).toBe('Step 1 of 3');
        expect(titleEl.textContent).toContain('Observe the Arm');

        // Action callback fires for step 0
        actionBtn.click();
        expect(actionSteps).toEqual([0]);

        // Step 0 -> 1
        nextBtn.click();
        expect(tour.getState().step).toBe(1);
        expect(backBtn.disabled).toBe(false);
        expect(progressEl.textContent).toBe('Step 2 of 3');
        expect(titleEl.textContent).toContain('WASM Motion Cycle');

        // Back 1 -> 0 -> Next 1 -> 2
        backBtn.click();
        expect(tour.getState().step).toBe(0);
        nextBtn.click();
        nextBtn.click();
        expect(tour.getState().step).toBe(2);
        expect(progressEl.textContent).toBe('Step 3 of 3');
        expect(nextBtn.textContent).toBe(t('onboarding.finish'));

        // Step 2 -> completed
        nextBtn.click();
        expect(completedCalls).toBe(1);
        expect(tour.isOpen()).toBe(false);
        expect(tour.root.hidden).toBe(true);
        expect(tour.getState().completed).toBe(true);
        expect(tour.getState().status).toBe('completed');
        expect(storage.data.get(ONBOARDING_STORAGE_KEY)).toBe('completed');

        // New instance respects persisted completion and does not auto-open
        const secondTour = new OnboardingTour({ storage });
        expect(secondTour.shouldAutoShow()).toBe(false);
        expect(secondTour.startIfFirstVisit()).toBe(false);
        expect(secondTour.getState().completed).toBe(true);
      } finally {
        setLang(prevLang);
      }
    });
  });

  it('supports skip/dismiss persistence, replay button, and level sync hiding', async () => {
    await withTestDom(({ body }) => {
      const storage = makeMemoryStorage();
      let dismissedCalls = 0;
      const tour = new OnboardingTour({
        storage,
        onDismiss: () => {
          dismissedCalls++;
        },
      });
      body.append(tour.root);

      // Sync to L1 opens tour; switching to L2 hides temporarily without dismissing
      tour.syncForLevel(1);
      expect(tour.isOpen()).toBe(true);
      tour.syncForLevel(2);
      expect(tour.isOpen()).toBe(false);
      expect(tour.getState().dismissed).toBe(false);
      tour.syncForLevel(1);
      expect(tour.isOpen()).toBe(true);

      // Skip marks dismissed & persists
      const skipBtn = tour.root.querySelector('[data-testid="onboarding-skip-btn"]')!;
      skipBtn.click();
      expect(dismissedCalls).toBe(1);
      expect(tour.isOpen()).toBe(false);
      expect(tour.getState().dismissed).toBe(true);
      expect(storage.data.get(ONBOARDING_STORAGE_KEY)).toBe('dismissed');

      // Persisted dismissal suppresses auto-open in fresh instance
      const reloaded = new OnboardingTour({ storage });
      expect(reloaded.startIfFirstVisit()).toBe(false);

      // Replay button brings it back cleanly at step 0
      const replayBtn = OnboardingTour.createReplayButton(() => reloaded.replay());
      body.append(replayBtn);
      replayBtn.click();
      expect(reloaded.isOpen()).toBe(true);
      expect(reloaded.getState().step).toBe(0);
      expect(reloaded.getState().dismissed).toBe(false);
      expect(storage.data.get(ONBOARDING_STORAGE_KEY)).toBeUndefined();
    });
  });

  it('renders bilingual zh/en copy and falls back gracefully when localStorage is unavailable', async () => {
    await withTestDom(({ body }) => {
      const prevLang = getLang();
      const throwingStorage: OnboardingStorageLike = {
        getItem: () => {
          throw new Error('SecurityError');
        },
        setItem: () => {
          throw new Error('QuotaExceededError');
        },
        removeItem: () => {
          throw new Error('SecurityError');
        },
      };

      try {
        // Explicit null storage (no localStorage)
        const noStorageTour = new OnboardingTour({ storage: null, autoOpen: true });
        body.append(noStorageTour.root);
        expect(ONBOARDING_STEPS).toHaveLength(3);
        expect(noStorageTour.isOpen()).toBe(true);

        setLang('zh');
        noStorageTour.render();
        const titleEl = noStorageTour.root.querySelector('[data-testid="onboarding-step-title"]')!;
        expect(titleEl.textContent).toContain('观察机械臂');

        setLang('en');
        noStorageTour.render();
        expect(titleEl.textContent).toContain('Observe the Arm');

        noStorageTour.next();
        noStorageTour.next();
        noStorageTour.next();
        expect(noStorageTour.getState().completed).toBe(true);

        // Throwing storage never throws uncaught exceptions
        const safeTour = new OnboardingTour({ storage: throwingStorage, autoOpen: true });
        expect(safeTour.isOpen()).toBe(true);
        safeTour.skip();
        expect(safeTour.getState().dismissed).toBe(true);
        safeTour.replay();
        expect(safeTour.isOpen()).toBe(true);
      } finally {
        setLang(prevLang);
      }
    });
  });

  it('anchors .onboarding-tour via CSS top-right without inline bottom: 86px overlap on .slot-popover', async () => {
    await withTestDom(({ body }) => {
      const storage = makeMemoryStorage();
      const tour = new OnboardingTour({ storage, autoOpen: true });
      body.append(tour.root);

      expect(tour.root.classList.contains('onboarding-tour')).toBe(true);
      expect(tour.root.getAttribute('class')).toContain('onboarding-tour');
      expect(tour.root.style.bottom).not.toBe('86px');
      expect(tour.root.style.bottom ?? '').toBe('');

      const cssPath = path.resolve(process.cwd(), 'src/styles/main.css');
      const cssText = fs.readFileSync(cssPath, 'utf8');
      const tourBlockMatch = cssText.match(/\.onboarding-tour\s*\{([^}]*)\}/);
      expect(tourBlockMatch).not.toBeNull();
      const tourBlock = tourBlockMatch![1];
      expect(tourBlock).toMatch(/bottom:\s*auto\b/);
      expect(tourBlock).toMatch(/top:\s*calc\(var\(--edge-t,\s*12px\)\s*\+\s*58px\)/);
    });
  });
});

describe('P1-4: Campaign Levels L6 (SO-ARM101) & L7 (Real-Arm Safety Rehearsal)', () => {
  it('keeps LEVELS backward-compatible (L1-L5) while exposing L6 and L7 in ALL_LEVELS & getLevel()', () => {
    expect(LEVELS).toHaveLength(5);
    expect(EXTENDED_LEVELS).toHaveLength(4);
    expect(ALL_LEVELS).toHaveLength(9);
    expect(ALL_LEVELS.map((l) => l.index)).toEqual([1, 2, 3, 4, 5, 6, 7, 8, 9]);
    expect(getLevel(6)?.id).toBe('level6_so101');
    expect(getLevel('6')?.id).toBe('level6_so101');
    expect(getLevel('level6_so101')?.index).toBe(6);
    expect(getLevel(9)?.id).toBe('level7_safety');
    expect(getLevel('9')?.id).toBe('level7_safety');
    expect(getLevel('level7_safety')?.index).toBe(9);
  });

  it('defines Level 6 for SO-ARM101 lab_desktop with 5-DOF auto_yaw, no physical E-stop, park(), and bilingual metadata', () => {
    const l6 = getLevel(6) as ExtendedLevelSpec;
    expect(l6).toBeDefined();
    expect(l6.robot).toBe('so-arm101');
    expect(l6.armDof).toBe(5);
    expect(l6.gripperDof).toBe(1);
    expect(l6.autoYaw).toBe(true);
    expect(l6.physicalEstop).toBe(false);
    expect(l6.restingPosture).toBe('park()');
    expect(l6.initialConfig.robot).toBe('so-arm101');
    expect(l6.initialConfig.speedScale).toBeLessThanOrEqual(0.3);
    expect(l6.bundlePath).toContain('template_so101_pick');

    expect(l6.titleZh).toContain('SO-ARM101');
    expect(l6.titleEn).toContain('SO-ARM101');
    expect(l6.industrialScenarioZh).toContain('lab_desktop');
    expect(l6.industrialScenarioEn).toContain('lab_desktop');
    expect(l6.industrialScenarioZh).toContain('auto_yaw');
    expect(l6.industrialScenarioEn).toContain('auto_yaw');
    expect(l6.objectivesZh.length).toBeGreaterThanOrEqual(3);
    expect(l6.objectivesEn.length).toBe(l6.objectivesZh.length);
    expect(l6.hintsZh.length).toBeGreaterThanOrEqual(2);
    expect(l6.hintsEn.length).toBe(l6.hintsZh.length);

    const bom = computeFeasibilityAndBom(
      l6.initialConfig,
      {
        success: true,
        code: null,
        cycleTimeS: 10.5,
        simTimeS: 10.5,
        stagesCompleted: { cube_picked: true, cube_placed: true },
        collisionOccurred: false,
        torqueHoldOccurred: false,
        finalIo: {},
      },
      l6
    );
    expect(bom.bom.some((item) => item.sku === 'SEEED-102110750')).toBe(true);
  });

  it('defines Level 7 real-arm safety rehearsal covering PIN, lease, speed cap, recover(), and content_sha256 preflight', () => {
    const l7 = getLevel('level7_safety') as ExtendedLevelSpec;
    expect(l7).toBeDefined();
    expect(l7.initialConfig.speedScale).toBeLessThanOrEqual(0.3);
    expect(l7.titleZh).toBeTruthy();
    expect(l7.titleEn).toBeTruthy();
    expect(l7.objectivesZh.length).toBe(5);
    expect(l7.objectivesEn.length).toBe(5);
    expect(l7.hintsZh.length).toBeGreaterThanOrEqual(2);
    expect(l7.hintsEn.length).toBe(l7.hintsZh.length);

    const steps = l7.rehearsalSteps ?? [];
    expect(steps.map((s) => s.id)).toEqual([
      'operator_pin',
      'single_lease',
      'first_run_speed',
      'fault_recovery',
      'pose_sha256_preflight',
    ]);
    const joinedEn = steps.map((s) => `${s.titleEn} ${s.detailEn}`).join(' ');
    expect(joinedEn).toContain('set_cookie: false');
    expect(joinedEn).toContain('acquire');
    expect(joinedEn).toContain('release_lease');
    expect(joinedEn).toContain('speed_scale <= 0.30');
    expect(joinedEn).toContain('arm.recover()');
    expect(joinedEn).toContain('content_sha256');

    const baseRes: EpisodeRunResult = {
      success: true,
      code: null,
      cycleTimeS: 8.0,
      simTimeS: 8.0,
      stagesCompleted: {},
      collisionOccurred: false,
      torqueHoldOccurred: false,
      finalIo: { keepout_active: true },
    };
    const allChecks = {
      pinUnlockedAndLocked: true,
      leaseAcquiredAndReleased: true,
      speedWithinCap: true,
      faultTriagePassed: true,
      posePreflightPassed: true,
    };
    expect(evaluateLevelPass(l7, baseRes, { ...l7.initialConfig, speedScale: 0.3 }).success).toBe(false);
    expect(
      evaluateLevelPass(l7, baseRes, { ...l7.initialConfig, speedScale: 0.3 }, { l7Rehearsal: allChecks }).success
    ).toBe(true);
    const fastFail = evaluateLevelPass(
      l7,
      baseRes,
      { ...l7.initialConfig, speedScale: 0.5 },
      { l7Rehearsal: allChecks }
    );
    expect(fastFail.success).toBe(false);
    expect(fastFail.code).toBe('INVALID_COMMAND');
    expect(fastFail.message).toContain('speedScale <= 0.30');
  });
});

describe('Codex R1 Regression Fixes (B1-B4, M6, m1, M10-M12, M14, m4)', () => {
  it('B1: blocks live hardware execution on Level 7 in ?mode=armd while allowing WASM/other levels', () => {
    expect(isLiveArmMotionBlockedForLevel(true, 'level7_safety')).toBe(true);
    expect(isLiveArmMotionBlockedForLevel(false, 'level7_safety')).toBe(false);
    expect(isLiveArmMotionBlockedForLevel(true, 'level6_so101')).toBe(false);
    expect(isLiveArmMotionBlockedForLevel(true, 'level1_coffee')).toBe(false);
  });

  it('B2: derives move_pose & branch_ng poses in requirements and preserves custom pose names in RealArmWizardModal Step 3', async () => {
    const blocks: ExtendedSandboxBlock[] = [
      { id: 'd1', kind: 'detect', vision: 'yolo', targetLabel: 'pcb' },
      { id: 'm1', kind: 'move_pose', pose: 'inspect_top', speed_scale: 0.25 },
      { id: 'p1', kind: 'pick' },
      {
        id: 'b1',
        kind: 'branch_ng',
        condition: 'ng',
        ng_pose: 'quarantine_a',
        ok_pose: 'serve_tray',
        speed_scale: 0.3,
      },
    ];
    const req = deriveRealArmRequirements({
      templateId: 'template_pcb',
      config: {
        toolId: 'default',
        speedScale: 0.3,
        linearSpeedMps: 0.04,
        keepoutActive: true,
        collisionGuard: true,
      },
      blocks: blocks as unknown as SandboxBlock[],
    });
    expect(req.requiredPoses.map((p) => p.name)).toEqual([
      'scan',
      'inspect_top',
      'quarantine_a',
      'serve_tray',
    ]);

    await withTestDom(async ({ body }) => {
      const fakePoses = ['scan', 'inspect_top', 'quarantine_a', 'serve_tray', 'home'].map((name, i) => ({
        name,
        pose_id: `01JPOSE000000000000000000${i}`,
        content_sha256: String(i + 1).repeat(64),
        joint_names: ['joint1', 'joint2', 'joint3', 'joint4', 'joint5', 'joint6', 'gripper'],
        stale: false,
      }));
      const fakeAdapter = {
        configureEndpoint: () => {},
        probeDevice: async (): Promise<ArmdProbeResult> => ({
          reachable: true,
          apiBaseUrl: 'http://192.168.42.1:8765/',
          robot: 'b601dm',
          dof: 7,
          capabilities: { poses: true, place: true, grasp: true, keepout: true },
          safety: { physical_estop: true },
          poses: fakePoses,
          keepoutCount: 0,
          observation: { safety_state: 'idle', is_torqued: false, fault: null },
        }),
        getAuthStatus: () => ({ authEnforced: false, role: 'program', hasToken: false }),
        listPoses: async () => fakePoses,
        savePose: async (name: string) => {
          const entry = fakePoses.find((p) => p.name === name)!;
          return { ok: true, pose_id: entry.pose_id, content_sha256: entry.content_sha256, pose: entry };
        },
        setKeepout: async () => {},
        setCollisionGuard: async () => {},
        releaseLease: async () => {},
        emergencyStop: async () => {},
        destroy: async () => {},
      } as unknown as ArmdLiveAdapter;

      let exportedBindings: any[] = [];
      const modal = openRealArmWizardModal({
        templateId: 'template_pcb',
        config: {
          toolId: 'default',
          speedScale: 0.3,
          linearSpeedMps: 0.04,
          keepoutActive: true,
          collisionGuard: true,
        },
        scene: { dividerHeightMm: 50, aoiColumnEnabled: false, shuttleMode: 'off', jitterMm: 0, ngRatePct: 0 },
        blocks: blocks as unknown as SandboxBlock[],
        sandboxPassed: true,
        createAdapter: () => fakeAdapter,
        onExportZip: (bindings) => {
          exportedBindings = bindings ?? [];
        },
      });
      await new Promise((r) => setTimeout(r, 15));
      body.querySelector('[data-testid="wizard-probe-btn"]')!.click();
      await new Promise((r) => setTimeout(r, 15));
      body.querySelector('[data-testid="wizard-step-2"]')!.click();
      await new Promise((r) => setTimeout(r, 10));
      body.querySelector('[data-testid="wizard-sync-btn"]')!.click();
      await new Promise((r) => setTimeout(r, 15));
      body.querySelector('[data-testid="wizard-step-3"]')!.click();
      await new Promise((r) => setTimeout(r, 10));

      expect(body.querySelector('[data-testid="wizard-pose-inspect_top"]')).not.toBeNull();
      expect(body.querySelector('[data-testid="wizard-pose-quarantine_a"]')).not.toBeNull();
      expect(body.querySelector('[data-testid="wizard-pose-serve_tray"]')).not.toBeNull();
      expect(body.querySelector('[data-testid="wizard-pose-home"]')).not.toBeNull();

      for (const pName of ['scan', 'inspect_top', 'quarantine_a', 'serve_tray', 'home']) {
        body.querySelector(`[data-testid="wizard-pose-save-${pName}"]`)!.click();
        await new Promise((r) => setTimeout(r, 10));
      }

      body.querySelector('[data-testid="wizard-step-4"]')!.click();
      await new Promise((r) => setTimeout(r, 10));
      body.querySelector('[data-testid="wizard-export-zip-btn"]')!.click();
      expect(exportedBindings.map((b) => b.name)).toEqual(
        expect.arrayContaining(['scan', 'inspect_top', 'quarantine_a', 'serve_tray', 'home'])
      );
      modal.close();
    });
  });

  it('B3 & B4: clamps move_pose/branch_ng speed_scale <= SPEED_SCALE (0.30) and skips blind pick when detect fails', async () => {
    const blocks: ExtendedSandboxBlock[] = [
      { id: 'd1', kind: 'detect', vision: 'yolo', targetLabel: 'cup' },
      { id: 'm1', kind: 'move_pose', pose: 'inspect_top', speed_scale: 0.5 },
      { id: 'p1', kind: 'pick' },
      {
        id: 'b1',
        kind: 'branch_ng',
        condition: 'detect_fail',
        ng_pose: 'fallback_pose',
        ok_pose: 'primary',
        speed_scale: 0.5,
      },
    ];
    const py = renderSandboxPython38Script({
      templateId: 'template_coffee',
      robot: 'b601dm',
      toolId: 'default',
      speedScale: 0.3,
      linearSpeedMps: 0.04,
      viaPointZ: 0.11,
      dwellS: 1.5,
      ngSorting: false,
      cycles: 1,
      scene: { dividerHeightMm: 0, aoiColumnEnabled: false, shuttleMode: 'off', jitterMm: 0, ngRatePct: 0 },
      blocks,
    });
    expect(py).toContain('arm.move_to_pose("inspect_top", speed_scale=0.30');
    expect(py).toContain('arm.move_to_pose("fallback_pose", speed_scale=0.30');
    expect(py).toContain('if detect_failed:');
    expect(py).toContain('Skipping pick: detection failed');

    // ArmdLiveAdapter skips pick & blind pick_target when detect returns empty and jumps to branch_ng(detect_fail)
    const origFetch = globalThis.fetch;
    const origWs = (globalThis as any).WebSocket;
    const sentCommands: Array<{ path: string; body: any }> = [];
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
        if (msg.type === 'acquire_lease') {
          setTimeout(() => {
            this.onmessage?.({
              data: JSON.stringify({ type: 'lease_granted', seq: msg.seq, generation: 1, client_id: msg.client_id }),
            });
          }, 0);
        } else if (msg.type === 'command') {
          sentCommands.push({ path: msg.path, body: msg.body });
          setTimeout(() => {
            if (msg.path.startsWith('/api/v1/action/')) {
              const actId = msg.request_id + 10;
              this.onmessage?.({
                data: JSON.stringify({ type: 'command_ack', request_id: msg.request_id, ok: true, action_id: actId, duration_s: 0.01 }),
              });
              setTimeout(() => {
                this.onmessage?.({
                  data: JSON.stringify({ positions: [0, 0, 0, 0, 0, 1.57, 0], action: { id: actId, state: 'done', holding: false } }),
                });
              }, 0);
            } else {
              this.onmessage?.({ data: JSON.stringify({ type: 'command_ack', request_id: msg.request_id, ok: true }) });
            }
          }, 0);
        }
      }
      close() {
        this.readyState = 3;
      }
    }
    (globalThis as any).WebSocket = FakeWs;
    globalThis.fetch = (async (url: string) => {
      const u = String(url);
      if (u.includes('/api/v1/observation/schema')) {
        return {
          ok: true,
          status: 200,
          json: async () => ({
            robot: 'b601dm',
            dof: 7,
            capabilities: { poses: true, place: true, grasp: true },
            active_tool: {
              schema_version: 1,
              id: 'default',
              is_stock: true,
              kind: 'gripper',
              tcp_offset_m: [0, 0, 0],
              config_digest: computeToolConfigDigestSync({ id: 'default', kind: 'gripper' }, 'b601dm'),
              pack_digest: null,
              commissioning_required: false,
            },
          }),
        } as any;
      }
      if (u.includes('/api/v1/observation')) {
        return { ok: true, status: 200, json: async () => ({ epoch_id: 1, safety_state: 'idle', positions: [0, 0, 0, 0, 0, 1.57, 0], io: {} }) } as any;
      }
      if (u.includes('/api/v1/detection/trigger')) {
        return { ok: true, status: 200, json: async () => ({ frame_id: 1, ts_ms: 100, detections: [] }) } as any;
      }
      return { ok: true, status: 200, json: async () => ({ ok: true }) } as any;
    }) as any;
    try {
      const adapter = new ArmdLiveAdapter();
      adapter.configureEndpoint('http://192.168.42.1:8765');
      const runRes = await adapter.runSandboxBlocksLive(
        [
          { id: 'd1', kind: 'detect', vision: 'yolo', targetLabel: 'cup' },
          { id: 'p1', kind: 'pick' },
          { id: 'b1', kind: 'branch_ng', condition: 'detect_fail', ng_pose: 'fallback_pose', ok_pose: 'primary', speed_scale: 0.5 },
        ],
        { toolId: 'default', speedScale: 0.3, linearSpeedMps: 0.04, keepoutActive: false },
        { speedScaleCap: 0.3 }
      );
      await adapter.destroy();
      expect(runRes.success).toBe(true);
      expect(runRes.stagesCompleted.pick_skipped_detect_fail).toBe(true);
      expect(runRes.stagesCompleted.ng_bin).toBeUndefined();
      expect(sentCommands.some((c) => c.path === '/api/v1/action/grasp')).toBe(false);
      expect(sentCommands.some((c) => c.path === '/api/v1/action/gripper')).toBe(false);
      expect(sentCommands.some((c) => c.path === '/api/v1/action/move_to_pose' && c.body.name === 'pick_target')).toBe(false);
      expect(sentCommands.some((c) => c.path === '/api/v1/action/move_to_pose' && c.body.name === 'fallback_pose')).toBe(true);
    } finally {
      globalThis.fetch = origFetch;
      (globalThis as any).WebSocket = origWs;
    }
  });

  it('M6 & m1: propagates IndexedDB write errors without swapping to empty memory store and enforces maxProjects eviction in IDB', async () => {
    const mockIdb = createMockIndexedDbFactory();
    const store = createSandboxStore({
      dbName: 'test_m6_m1_idb',
      indexedDB: mockIdb.factory,
      maxProjects: 2,
    });
    await store.saveProject({
      id: 'p1',
      name: 'One',
      updatedAt: 1000,
      sceneId: 'template_pcb',
      toolId: 'suction',
      robot: 'b601dm',
      blocks: [{ id: 'd1', kind: 'detect', vision: 'yolo' }],
    });
    await store.saveProject({
      id: 'p2',
      name: 'Two',
      updatedAt: 2000,
      sceneId: 'template_pcb',
      toolId: 'suction',
      robot: 'b601dm',
      blocks: [{ id: 'd1', kind: 'detect', vision: 'yolo' }],
    });
    await store.saveProject({
      id: 'p3',
      name: 'Three',
      updatedAt: 3000,
      sceneId: 'template_pcb',
      toolId: 'suction',
      robot: 'b601dm',
      blocks: [{ id: 'd1', kind: 'detect', vision: 'yolo' }],
    });
    const list = await store.listProjects();
    expect(list.map((p) => p.id)).toEqual(['p3', 'p2']);

    // Simulate IndexedDB write quota failure on a new store pointing at an existing DB
    const quotaFailFactory = {
      open: (name: string, version?: number) => {
        const innerReq = mockIdb.factory.open(name, version);
        const patchDb = (db: any) => {
          if (!db || db.__quotaPatched) return;
          db.__quotaPatched = true;
          const origTx = db.transaction.bind(db);
          db.transaction = (stores: string | string[], mode?: string) => {
            if (mode === 'readwrite') {
              const tx: any = {
                error: new Error('QuotaExceededError'),
                oncomplete: null,
                onerror: null,
                onabort: null,
                objectStore: () => ({
                  put: () => {
                    const req: any = { result: undefined, error: new Error('QuotaExceededError'), onsuccess: null, onerror: null };
                    setTimeout(() => req.onerror?.({ target: req }), 0);
                    return req;
                  },
                }),
              };
              setTimeout(() => tx.onerror?.({ target: tx }), 2);
              return tx;
            }
            return origTx(stores, mode);
          };
        };
        let userOnSuccess: ((ev: any) => void) | null = null;
        Object.defineProperty(innerReq, 'onsuccess', {
          configurable: true,
          get: () => userOnSuccess,
          set: (fn) => {
            userOnSuccess = fn
              ? (ev: any) => {
                  patchDb(innerReq.result);
                  fn(ev);
                }
              : null;
          },
        });
        return innerReq;
      },
    } as unknown as IDBFactory;

    const failStore = createSandboxStore({ dbName: 'test_m6_m1_idb', indexedDB: quotaFailFactory });
    await expect(
      failStore.saveProject({
        id: 'p4',
        name: 'Quota Fail',
        updatedAt: 4000,
        sceneId: 'template_pcb',
        toolId: 'suction',
        robot: 'b601dm',
        blocks: [{ id: 'd1', kind: 'detect', vision: 'yolo' }],
      })
    ).rejects.toThrow(/QuotaExceededError/);
    expect(await failStore.getBackendKind()).toBe('indexeddb');
    expect((await failStore.listProjects()).map((p) => p.id)).toEqual(['p3', 'p2']);
  });

  it('M11 & M12: evaluates L7 fault triage and content_sha256 preflight inputs rather than blindly passing', () => {
    expect(evaluateL7FaultTriage('WATCHDOG_TIMEOUT', true, 'recover').ok).toBe(true);
    expect(evaluateL7FaultTriage('WATCHDOG_TIMEOUT', true, 'stop_and_clear').ok).toBe(false);
    expect(evaluateL7FaultTriage('COLLISION', false, 'recover').ok).toBe(false);
    expect(evaluateL7FaultTriage('COLLISION', false, 'stop_and_clear').ok).toBe(true);

    const validSha = 'a'.repeat(64);
    expect(
      evaluateL7PosePreflight([{ poseName: 'home', expectedSha256: validSha, actualSha256: validSha, stale: false }]).ok
    ).toBe(true);
    expect(
      evaluateL7PosePreflight([{ poseName: 'home', expectedSha256: validSha, actualSha256: 'b'.repeat(64), stale: false }]).code
    ).toBe('POSE_HASH_MISMATCH');
    expect(
      evaluateL7PosePreflight([{ poseName: 'home', expectedSha256: validSha, actualSha256: validSha, stale: true }]).code
    ).toBe('DATA_STALE');
    expect(
      evaluateL7PosePreflight([{ poseName: 'home', expectedSha256: 'short', actualSha256: validSha, stale: false }]).code
    ).toBe('POSE_HASH_MISSING');
  });

  it('M14 & m4: completes tour when Step 3 Go to Sandbox action runs and clears completed on skip during replay', async () => {
    await withTestDom(({ body }) => {
      const data = new Map<string, string>();
      const storage: OnboardingStorageLike = {
        getItem: (k) => (data.has(k) ? data.get(k)! : null),
        setItem: (k, v) => data.set(k, v),
        removeItem: (k) => data.delete(k),
      };
      let actionCount = 0;
      const tour = new OnboardingTour({
        storage,
        autoOpen: true,
        onAction: () => {
          actionCount++;
        },
      });
      body.append(tour.root);

      const nextBtn = tour.root.querySelector('[data-testid="onboarding-next-btn"]')!;
      const actionBtn = tour.root.querySelector('[data-testid="onboarding-action-btn"]')!;
      const skipBtn = tour.root.querySelector('[data-testid="onboarding-skip-btn"]')!;

      // Advance to Step 3 and click action button -> marks completed and persists
      nextBtn.click();
      nextBtn.click();
      expect(tour.getState().step).toBe(2);
      actionBtn.click();
      expect(actionCount).toBe(1);
      expect(tour.getState().completed).toBe(true);
      expect(tour.isOpen()).toBe(false);
      expect(data.get(ONBOARDING_STORAGE_KEY)).toBe('completed');
      expect(tour.startIfFirstVisit()).toBe(false);

      // Replay and skip -> in-memory completed resets to false consistently with 'dismissed'
      tour.replay();
      expect(tour.isOpen()).toBe(true);
      skipBtn.click();
      expect(tour.getState().completed).toBe(false);
      expect(tour.getState().dismissed).toBe(true);
      expect(data.get(ONBOARDING_STORAGE_KEY)).toBe('dismissed');
    });
  });

  it('R2 B-01, M-01, M-02, M-03: skips intervening move_pose(tray) on detect_fail across ArmdLiveAdapter/Python/WASM and preserves custom poseBindings in REQUIRED_POSES', async () => {
    const detectFailPipeline: ExtendedSandboxBlock[] = [
      { id: 'd1', kind: 'detect', vision: 'yolo', targetLabel: 'cup' },
      { id: 'p1', kind: 'pick' },
      { id: 'm1', kind: 'move_pose', pose: 'tray', speed_scale: 0.3 },
      {
        id: 'b1',
        kind: 'branch_ng',
        condition: 'detect_fail',
        ng_pose: 'bin_ng',
        ok_pose: 'primary',
        speed_scale: 0.3,
      },
    ];

    // 1. ArmdLiveAdapter: detect(empty) -> skip pick & move_pose('tray') -> bin_ng ONLY
    const origFetch = globalThis.fetch;
    const origWs = (globalThis as any).WebSocket;
    const sentCommands: Array<{ path: string; body: any }> = [];
    class FakeWsR2 {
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
        if (msg.type === 'acquire_lease') {
          setTimeout(() => {
            this.onmessage?.({
              data: JSON.stringify({ type: 'lease_granted', seq: msg.seq, generation: 1, client_id: msg.client_id }),
            });
          }, 0);
        } else if (msg.type === 'command') {
          sentCommands.push({ path: msg.path, body: msg.body });
          setTimeout(() => {
            if (msg.path.startsWith('/api/v1/action/')) {
              const actId = msg.request_id + 10;
              this.onmessage?.({
                data: JSON.stringify({ type: 'command_ack', request_id: msg.request_id, ok: true, action_id: actId, duration_s: 0.01 }),
              });
              setTimeout(() => {
                this.onmessage?.({
                  data: JSON.stringify({ positions: [0, 0, 0, 0, 0, 1.57, 0], action: { id: actId, state: 'done', holding: false } }),
                });
              }, 0);
            } else {
              this.onmessage?.({ data: JSON.stringify({ type: 'command_ack', request_id: msg.request_id, ok: true }) });
            }
          }, 0);
        }
      }
      close() {
        this.readyState = 3;
      }
    }
    (globalThis as any).WebSocket = FakeWsR2;
    globalThis.fetch = (async (url: string) => {
      const u = String(url);
      if (u.includes('/api/v1/observation/schema')) {
        return {
          ok: true,
          status: 200,
          json: async () => ({
            robot: 'b601dm',
            dof: 7,
            capabilities: { poses: true, place: true, grasp: true },
            active_tool: {
              schema_version: 1,
              id: 'default',
              is_stock: true,
              kind: 'gripper',
              tcp_offset_m: [0, 0, 0],
              config_digest: computeToolConfigDigestSync({ id: 'default', kind: 'gripper' }, 'b601dm'),
              pack_digest: null,
              commissioning_required: false,
            },
          }),
        } as any;
      }
      if (u.includes('/api/v1/observation')) {
        return { ok: true, status: 200, json: async () => ({ epoch_id: 1, safety_state: 'idle', positions: [0, 0, 0, 0, 0, 1.57, 0], io: {} }) } as any;
      }
      if (u.includes('/api/v1/detection/trigger')) {
        return { ok: true, status: 200, json: async () => ({ frame_id: 1, ts_ms: 100, detections: [] }) } as any;
      }
      return { ok: true, status: 200, json: async () => ({ ok: true }) } as any;
    }) as any;
    try {
      const adapter = new ArmdLiveAdapter();
      adapter.configureEndpoint('http://192.168.42.1:8765');
      const liveRes = await adapter.runSandboxBlocksLive(
        detectFailPipeline,
        { toolId: 'default', speedScale: 0.3, linearSpeedMps: 0.04, keepoutActive: false },
        { speedScaleCap: 0.3 }
      );
      await adapter.destroy();
      expect(liveRes.success).toBe(true);
      expect(liveRes.stagesCompleted.pick_skipped_detect_fail).toBe(true);
      expect(liveRes.stagesCompleted.move_pose_skipped_detect_fail).toBe(true);
      expect(liveRes.stagesCompleted.move_pose_tray).toBeUndefined();
      const movePoseNames = sentCommands
        .filter((c) => c.path === '/api/v1/action/move_to_pose')
        .map((c) => c.body.name);
      expect(movePoseNames).toEqual(['scan', 'bin_ng']);
      expect(sentCommands.some((c) => c.path === '/api/v1/action/grasp')).toBe(false);
    } finally {
      globalThis.fetch = origFetch;
      (globalThis as any).WebSocket = origWs;
    }

    // 2. zipExporter Python 3.8: catches ActionFailed and skips pick + move_pose('tray') in real python3 execution
    const pyDetectFail = renderSandboxPython38Script({
      templateId: 'template_coffee',
      robot: 'b601dm',
      toolId: 'default',
      speedScale: 0.3,
      linearSpeedMps: 0.04,
      viaPointZ: 0.11,
      dwellS: 1.5,
      ngSorting: false,
      cycles: 1,
      scene: { dividerHeightMm: 0, aoiColumnEnabled: false, shuttleMode: 'off', jitterMm: 0, ngRatePct: 0 },
      blocks: detectFailPipeline,
    });
    expect(pyDetectFail).toContain('except ActionFailed as exc:');
    expect(pyDetectFail).toContain('Skipping move_pose: detection failed');
    const pyExecResultRaw = execFileSync(
      'python3',
      [
        '-c',
        [
          'import ast, json, sys, types',
          'src = sys.stdin.read()',
          'ast.parse(src, feature_version=(3, 8))',
          'rebot_mod = types.ModuleType("rebot")',
          'class ActionFailed(Exception):',
          '    def __init__(self, code, message=""):',
          '        super().__init__(message)',
          '        self.code = code',
          'class ArmFaultError(Exception): pass',
          'class RebotError(Exception): pass',
          'class Arm: pass',
          'rebot_mod.Arm = Arm',
          'rebot_mod.ActionFailed = ActionFailed',
          'rebot_mod.ArmFaultError = ArmFaultError',
          'rebot_mod.RebotError = RebotError',
          'sys.modules["rebot"] = rebot_mod',
          'ns = {}',
          'exec(src, ns)',
          'results = {}',
          'for mode in ("empty", "raise"):',
          '    calls = []',
          '    class FakeArm:',
          '        def feed(self): pass',
          '        def move_to_pose(self, name, **kw): calls.append(("pose", name))',
          '        def place(self, **kw): calls.append(("place", kw.get("pose")))',
          '        def grasp(self, *a, **kw): calls.append(("grasp",))',
          '        def gripper_close(self, *a, **kw): calls.append(("gripper_close",))',
          '        def detect(self, **kw):',
          '            if mode == "raise": raise ActionFailed("TARGET_LOST", "no target")',
          '            return []',
          '    ns["run_single_cycle"](FakeArm())',
          '    results[mode] = calls',
          'print(json.dumps(results))',
        ].join('\n'),
      ],
      { input: pyDetectFail, encoding: 'utf8' }
    );
    const lastLine = pyExecResultRaw.trim().split('\n').pop() ?? '{}';
    const pyExecResults = JSON.parse(lastLine);
    expect(pyExecResults.empty).toEqual([['pose', 'scan'], ['pose', 'bin_ng'], ['pose', 'home']]);
    expect(pyExecResults.raise).toEqual([['pose', 'scan'], ['pose', 'bin_ng'], ['pose', 'home']]);

    // 3. WASM PhysicsEngineWorker: out-of-FOV detect fails -> skips pick & move_pose('tray') -> bin_ng
    const bundlePath = path.resolve(process.cwd(), 'public/bundles', 'template_pcb', 'bundle.json');
    const bundle = JSON.parse(fs.readFileSync(bundlePath, 'utf8')) as BundleFile;
    bundle.bundle_url = path.resolve(process.cwd(), 'public/bundles', 'template_pcb') + '/';
    const worker = new PhysicsEngineWorker();
    await worker.init('./public');
    await worker.loadBundle(bundle, 42);
    worker.setVisionModelConfig({ fovyDeg: 8, noiseSigmaPxRgb: 0, noiseSigmaPxYolo: 0 });
    const tpl = getTemplate('template_pcb')!;
    const outFovScene = {
      dividerHeightMm: 50 as const,
      aoiColumnEnabled: false,
      shuttleMode: 'off' as const,
      jitterMm: 28 as const,
      ngRatePct: 0 as const,
    };
    const wasmRes = await worker.runJobProgram(
      {
        ...tpl.initialConfig,
        ...blocksToJobConfigPatch('template_pcb', detectFailPipeline, outFovScene),
        sandboxScene: outFovScene,
        sandboxBlocks: detectFailPipeline as unknown as SandboxBlock[],
      },
      undefined,
      true
    );
    expect(wasmRes.success).toBe(true);
    expect(wasmRes.stagesCompleted.pick_skipped_detect_fail).toBe(true);
    expect(wasmRes.stagesCompleted.move_pose_skipped_detect_fail).toBe(true);
    expect(wasmRes.stagesCompleted.move_pose_tray).toBeUndefined();
    expect(wasmRes.stagesCompleted.branch_ng_taken).toBe(true);
    expect(wasmRes.stagesCompleted.branch_ng_bin_ng).toBe(true);

    // 4. M-02: custom poseBindings with role: 'place' / 'ng_bin' keep their custom names in REQUIRED_POSES & deploy_profile
    const jointNames = ['joint1', 'joint2', 'joint3', 'joint4', 'joint5', 'joint6', 'gripper'];
    const customBlocks: ExtendedSandboxBlock[] = [
      { id: 'd1', kind: 'detect', vision: 'yolo', targetLabel: 'pcb' },
      { id: 'm1', kind: 'move_pose', pose: 'inspect_top', speed_scale: 0.25 },
      { id: 'p1', kind: 'pick' },
      {
        id: 'b1',
        kind: 'branch_ng',
        condition: 'ng',
        ng_pose: 'quarantine_a',
        ok_pose: 'serve_tray',
        speed_scale: 0.3,
      },
    ];
    const wizardStyleBindings = [
      { name: 'scan', role: 'scan', pose_id: '01JSCAN0000000000000000001', content_sha256: '1'.repeat(64), joint_names: jointNames },
      { name: 'inspect_top', role: 'place', pose_id: '01JINSP0000000000000000002', content_sha256: '2'.repeat(64), joint_names: jointNames },
      { name: 'quarantine_a', role: 'ng_bin', pose_id: '01JQUAR0000000000000000003', content_sha256: '3'.repeat(64), joint_names: jointNames },
      { name: 'serve_tray', role: 'place', pose_id: '01JSERV0000000000000000004', content_sha256: '4'.repeat(64), joint_names: jointNames },
      { name: 'home', role: 'home', pose_id: '01JHOME0000000000000000005', content_sha256: '5'.repeat(64), joint_names: jointNames },
    ];
    const customPy = generateSandboxPythonScript(
      'template_pcb',
      {
        ...tpl.initialConfig,
        toolId: 'suction',
        sandboxBlocks: customBlocks as unknown as SandboxBlock[],
      },
      wizardStyleBindings
    );
    const extractedPosesRaw = execFileSync(
      'python3',
      [
        '-c',
        [
          'import ast, json, sys',
          'tree = ast.parse(sys.stdin.read())',
          'for node in tree.body:',
          '    if isinstance(node, ast.Assign):',
          '        for t in node.targets:',
          '            if getattr(t, "id", None) == "REQUIRED_POSES":',
          '                print(json.dumps(ast.literal_eval(node.value)))',
        ].join('\n'),
      ],
      { input: customPy, encoding: 'utf8' }
    );
    const extractedPoses = JSON.parse(extractedPosesRaw.trim()) as Array<any>;
    const byName = Object.fromEntries(extractedPoses.map((p) => [p.name, p]));
    expect(byName.inspect_top?.pose_id).toBe('01JINSP0000000000000000002');
    expect(byName.inspect_top?.content_sha256).toBe('2'.repeat(64));
    expect(byName.quarantine_a?.pose_id).toBe('01JQUAR0000000000000000003');
    expect(byName.quarantine_a?.content_sha256).toBe('3'.repeat(64));
    expect(byName.serve_tray?.pose_id).toBe('01JSERV0000000000000000004');
    expect(byName.serve_tray?.content_sha256).toBe('4'.repeat(64));
    const profile = buildDeployProfileJson(
      { ...tpl.initialConfig, toolId: 'suction', sandboxBlocks: customBlocks as unknown as SandboxBlock[] },
      tpl,
      undefined,
      undefined,
      null,
      wizardStyleBindings
    );
    expect(profile.pose_bindings?.inspect_top?.pose_id).toBe('01JINSP0000000000000000002');
    expect(profile.pose_bindings?.quarantine_a?.pose_id).toBe('01JQUAR0000000000000000003');
    expect(profile.pose_bindings?.serve_tray?.pose_id).toBe('01JSERV0000000000000000004');
    const mainPy = buildPython38MainPy(profile);
    expect(mainPy).toContain('"name": "inspect_top", "pose_id": "01JINSP0000000000000000002"');
    expect(mainPy).toContain('"name": "quarantine_a", "pose_id": "01JQUAR0000000000000000003"');
    expect(mainPy).toContain('"name": "serve_tray", "pose_id": "01JSERV0000000000000000004"');
  }, 30000);
});
