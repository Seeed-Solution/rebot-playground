/**
 * Standardized Host / Agent Bridge (`rebot-sandbox/v1`) for reBot Cyclops.
 * Exposes both `window.__REBOT_SANDBOX__` and a typed `postMessage` JSON-RPC channel.
 */

import type {
  CustomSandboxAssetV1,
  EpisodeRunResult,
  JobRunConfig,
  SandboxBlock,
  SandboxSceneSpec,
  SandboxTemplateId,
} from './types.ts';
import type { TemplateSandboxCapabilities } from '../engine/sandboxSpec.ts';
import {
  PageBridgeClient,
  extractHashConnectTarget,
  stripBridgeHashFromUrl,
  type ConnectTarget,
  type HashWindowLike,
  type PageBridgeEventDescriptor,
  type PageBridgeMethodDescriptor,
  type PageBridgeStatus,
  type PageBridgeWebSocketFactory,
} from './pageBridgeClient.ts';

export type MethodDescriptor = PageBridgeMethodDescriptor;

export const SANDBOX_BRIDGE_PROTOCOL = 'rebot-sandbox/v1' as const;

export type SandboxBridgeMethod =
  | 'getState'
  | 'applyPatch'
  | 'runTest'
  | 'runBatch'
  | 'reset'
  | 'exportArtifact'
  | 'importCustomAsset'
  | 'clearCustomAsset'
  | 'listArmdSandboxPacks'
  | 'loadArmdSandboxScene'
  | 'moveTo'
  | 'moveJoints'
  | 'gripper'
  | 'setIo'
  | 'captureCamera'
  | 'detect'
  | 'executeSteps';

export type SandboxBridgeEventName =
  | 'ready'
  | 'stateChanged'
  | 'runStarted'
  | 'runCompleted'
  | 'batchCompleted'
  | 'reset'
  | (string & {});

export interface SandboxBridgeRequest {
  protocol: typeof SANDBOX_BRIDGE_PROTOCOL;
  id: string;
  method: SandboxBridgeMethod;
  params?: unknown;
}

export interface SandboxBridgeError {
  code: string;
  message: string;
}

export interface SandboxBridgeResponse {
  protocol: typeof SANDBOX_BRIDGE_PROTOCOL;
  id: string;
  ok: boolean;
  result?: unknown;
  error?: SandboxBridgeError;
}

export interface SandboxBridgeEvent {
  protocol: typeof SANDBOX_BRIDGE_PROTOCOL;
  event: SandboxBridgeEventName;
  payload: unknown;
}

export interface SandboxStateSnapshot {
  mode: 'campaign' | 'sandbox';
  templateId: SandboxTemplateId;
  scene: SandboxSceneSpec;
  blocks: SandboxBlock[];
  config: JobRunConfig;
  lastResult: EpisodeRunResult | null;
  capabilities: TemplateSandboxCapabilities;
  customAsset?: CustomSandboxAssetV1 | null;
  customScenes?: Array<{
    id: string;
    name: string;
    robot: string;
    baseTemplateId: string;
    source?: 'local' | 'armd' | 'agent';
    active: boolean;
  }>;
}

export interface SandboxArtifactExport {
  protocol: typeof SANDBOX_BRIDGE_PROTOCOL;
  templateId: SandboxTemplateId;
  deployProfile: unknown;
  pythonScript: string;
  scene: SandboxSceneSpec;
  blocks: SandboxBlock[];
  customAsset?: CustomSandboxAssetV1 | null;
}

export interface SandboxBridgeController {
  getState: () => SandboxStateSnapshot;
  applyPatch: (
    patch: unknown
  ) => Promise<{ ok: boolean; state?: SandboxStateSnapshot; error?: { code: string; message: string } }>;
  importCustomAsset?: (params: unknown) => Promise<unknown>;
  clearCustomAsset?: () => Promise<unknown>;
  listArmdSandboxPacks?: (params?: unknown) => Promise<unknown>;
  loadArmdSandboxScene?: (params?: unknown) => Promise<unknown>;
  moveTo?: (params: unknown) => Promise<unknown>;
  moveJoints?: (params: unknown) => Promise<unknown>;
  gripper?: (params: unknown) => Promise<unknown>;
  setIo?: (params: unknown) => Promise<unknown>;
  captureCamera?: (params?: unknown) => Promise<unknown>;
  detect?: (params?: unknown) => Promise<unknown>;
  executeSteps?: (params: unknown) => Promise<unknown>;
  runTest: (seed?: number) => Promise<EpisodeRunResult>;
  runBatch: (count?: number) => Promise<unknown>;
  reset: (seed?: number) => Promise<SandboxStateSnapshot>;
  exportArtifact: () => SandboxArtifactExport;
}

export type SandboxBridgeListener = (event: SandboxBridgeEvent) => void;

export interface SandboxBridgeApi {
  readonly protocol: typeof SANDBOX_BRIDGE_PROTOCOL;
  getState: () => SandboxStateSnapshot;
  applyPatch: (
    patch: unknown
  ) => Promise<{ ok: boolean; state?: SandboxStateSnapshot; error?: { code: string; message: string } }>;
  importCustomAsset?: (params: unknown) => Promise<unknown>;
  clearCustomAsset?: () => Promise<unknown>;
  listArmdSandboxPacks?: (params?: unknown) => Promise<unknown>;
  loadArmdSandboxScene?: (params?: unknown) => Promise<unknown>;
  moveTo?: (params: unknown) => Promise<unknown>;
  moveJoints?: (params: unknown) => Promise<unknown>;
  gripper?: (params: unknown) => Promise<unknown>;
  setIo?: (params: unknown) => Promise<unknown>;
  captureCamera?: (params?: unknown) => Promise<unknown>;
  detect?: (params?: unknown) => Promise<unknown>;
  executeSteps?: (params: unknown) => Promise<unknown>;
  runTest: (seed?: number) => Promise<EpisodeRunResult>;
  runBatch: (count?: number) => Promise<unknown>;
  reset: (seed?: number) => Promise<SandboxStateSnapshot>;
  exportArtifact: () => SandboxArtifactExport;
  subscribe: (fn: SandboxBridgeListener) => () => void;
}

declare global {
  interface Window {
    __REBOT_SANDBOX__?: SandboxBridgeApi;
  }
}

const ALLOWED_METHODS = new Set<string>([
  'getState',
  'applyPatch',
  'importCustomAsset',
  'clearCustomAsset',
  'listArmdSandboxPacks',
  'loadArmdSandboxScene',
  'runTest',
  'runBatch',
  'reset',
  'exportArtifact',
  'moveTo',
  'moveJoints',
  'gripper',
  'setIo',
  'captureCamera',
  'detect',
  'executeSteps',
]);

export const SANDBOX_BRIDGE_METHODS: MethodDescriptor[] = [
  {
    name: 'getState',
    kind: 'read',
    summary: 'Return current cell mode, template, scene obstacles/chaos, workflow blocks, config, last result, and capabilities.',
    inputSchema: {
      type: 'object',
      additionalProperties: false,
      properties: {},
    },
    examples: [{}],
    timeoutMs: 5000,
  },
  {
    name: 'applyPatch',
    kind: 'write',
    summary: 'Atomically validate and apply a partial update to template, scene, blocks, tool, or process/safety parameters.',
    inputSchema: {
      type: 'object',
      additionalProperties: false,
      properties: {
        templateId: {
          type: 'string',
          enum: ['template_coffee', 'template_pcb', 'template_so101_pick', 'template_screwdriver', 'template_module_assembly', 'template_dual_cable'],
        },
        scene: {
          type: 'object',
          properties: {
            dividerHeightMm: { type: 'integer', enum: [0, 50, 80, 110] },
            aoiColumnEnabled: { type: 'boolean' },
            shuttleMode: { type: 'string', enum: ['off', 'normal', 'fast'] },
            jitterMm: { type: 'integer', enum: [0, 15, 28] },
            ngRatePct: { type: 'integer', enum: [0, 30, 100] },
          },
        },
        blocks: { type: 'array' },
        toolId: { type: 'string' },
        speedScale: { type: 'number', minimum: 0.1, maximum: 1.0 },
        linearSpeedMps: { type: 'number', minimum: 0.01, maximum: 0.5 },
        viaPointZ: { type: 'number' },
        dwellS: { type: 'number' },
        ngSorting: { type: 'boolean' },
        keepoutActive: { type: 'boolean' },
        collisionGuard: { type: 'boolean' },
      },
    },
    examples: [
      { scene: { dividerHeightMm: 80, aoiColumnEnabled: true } },
      { templateId: 'template_pcb', viaPointZ: 0.11, dwellS: 1.5 },
    ],
    timeoutMs: 15000,
  },
  {
    name: 'runTest',
    kind: 'action',
    summary: 'Run a single simulated workcell episode and return pass/fail status, cycle time, and diagnostics.',
    inputSchema: {
      type: 'object',
      additionalProperties: false,
      properties: {
        seed: { type: 'integer', description: 'Optional RNG seed for deterministic episode execution.' },
      },
    },
    examples: [{ seed: 42 }],
    timeoutMs: 120000,
  },
  {
    name: 'runBatch',
    kind: 'action',
    summary: 'Run a batch of 1 to 50 simulated episodes and return aggregated UPH, pass count, and safety metrics.',
    inputSchema: {
      type: 'object',
      additionalProperties: false,
      properties: {
        count: { type: 'integer', minimum: 1, maximum: 50, description: 'Number of episodes to run (default 10).' },
      },
    },
    examples: [{ count: 10 }],
    timeoutMs: 300000,
  },
  {
    name: 'reset',
    kind: 'action',
    summary: 'Reset the simulation cell to its initial pose and return the updated state snapshot.',
    inputSchema: {
      type: 'object',
      additionalProperties: false,
      properties: {
        seed: { type: 'integer', description: 'Optional RNG seed for reset.' },
      },
    },
    examples: [{ seed: 42 }],
    timeoutMs: 30000,
  },
  {
    name: 'exportArtifact',
    kind: 'read',
    summary: 'Export the deploy profile JSON, Python 3.8 script, and active scene/block specification.',
    inputSchema: {
      type: 'object',
      additionalProperties: false,
      properties: {},
    },
    examples: [{}],
    timeoutMs: 10000,
  },
  {
    name: 'importCustomAsset',
    kind: 'write',
    summary:
      'Validate and import a custom sandbox scene asset (rebot-sandbox-asset/v1 or armd scene.json) into the active workbench.',
    inputSchema: {
      type: 'object',
      properties: {
        asset: {
          type: 'object',
          description: 'CustomSandboxAssetV1 object (format: "rebot-sandbox-asset/v1").',
          required: ['format', 'id', 'name', 'baseTemplateId', 'robot', 'toolId'],
          properties: {
            format: { type: 'string', const: 'rebot-sandbox-asset/v1' },
            id: { type: 'string', description: 'Unique slug id, e.g. "my_cup_cell".' },
            name: { type: 'string', description: 'Human-readable scene name.' },
            baseTemplateId: {
              type: 'string',
              enum: [
                'template_coffee',
                'template_pcb',
                'template_so101_pick',
                'template_screwdriver',
                'template_module_assembly',
                'template_dual_cable',
              ],
            },
            robot: { type: 'string', enum: ['b601dm', 'so-arm101'] },
            toolId: {
              type: 'string',
              description: 'Tool id, e.g. "default", "cup_ring_finger", "suction", "thin_compliant_gripper", "screwdriver".',
            },
            targetLabel: { type: 'string', description: 'Optional vision detector label, e.g. "cup" or "pcb".' },
            tableZ: { type: 'number', description: 'Optional table surface height in metres.' },
            objectSizeMm: {
              type: 'array',
              items: { type: 'number' },
              minItems: 3,
              maxItems: 3,
              description: 'Optional target object [L, W, H] in mm.',
            },
            scene: {
              type: 'object',
              description: 'Optional scene overrides: { dividerHeightMm, aoiColumnEnabled, jitterMm, ngRatePct }.',
            },
            keepoutBoxes: {
              type: 'array',
              description: 'Optional keep-out boxes: [{ name, min: [x,y,z], max: [x,y,z] }] in metres.',
              items: { type: 'object' },
            },
            blocks: {
              type: 'array',
              description: 'Optional workflow blocks override (detect / via / station / place / branch_ng).',
              items: { type: 'object' },
            },
          },
        },
      },
    },
    examples: [
      {
        asset: {
          format: 'rebot-sandbox-asset/v1',
          id: 'cup_sorter',
          name: 'Cup Sorter',
          baseTemplateId: 'template_coffee',
          robot: 'b601dm',
          toolId: 'cup_ring_finger',
          targetLabel: 'cup',
          objectSizeMm: [72, 72, 95],
          scene: { dividerHeightMm: 45, jitterMm: 8 },
          keepoutBoxes: [{ name: 'coffee_machine', min: [0.18, 0.04, 0.0], max: [0.38, 0.24, 0.28] }],
        },
      },
    ],
    timeoutMs: 15000,
  },
  {
    name: 'clearCustomAsset',
    kind: 'write',
    summary: 'Clear any active custom sandbox asset and restore default template keep-outs.',
    inputSchema: {
      type: 'object',
      additionalProperties: false,
      properties: {},
    },
    examples: [{}],
    timeoutMs: 10000,
  },
  {
    name: 'listArmdSandboxPacks',
    kind: 'read',
    summary: 'Fetch GET /api/v1/sandbox/catalog and /state from an armd endpoint to discover Agent-uploaded scenes, tools, and policies.',
    inputSchema: {
      type: 'object',
      additionalProperties: false,
      properties: {
        armdUrl: { type: 'string', description: 'Optional armd HTTP base URL (e.g. http://192.168.42.1:8765).' },
      },
    },
    examples: [{ armdUrl: 'http://127.0.0.1:8765' }],
    timeoutMs: 10000,
  },
  {
    name: 'loadArmdSandboxScene',
    kind: 'write',
    summary: 'Fetch a scene manifest from armd (/api/v1/sandbox/scenes/{id} or active /bundle) and load it into the sandbox.',
    inputSchema: {
      type: 'object',
      additionalProperties: false,
      properties: {
        sceneId: { type: 'string', description: 'Scene ID on armd; omit to load the currently active armd sandbox scene.' },
        armdUrl: { type: 'string', description: 'Optional armd HTTP base URL.' },
      },
    },
    examples: [{ sceneId: 'pcb_suction', armdUrl: 'http://127.0.0.1:8765' }],
    timeoutMs: 15000,
  },
  {
    name: 'moveTo',
    kind: 'action',
    summary: 'Move TCP to Cartesian target [x, y, z] (metres) with optional [roll, pitch, yaw] through MuJoCo + armd_core IK & safety guards.',
    inputSchema: {
      type: 'object',
      required: ['xyz'],
      additionalProperties: false,
      properties: {
        xyz: { type: 'array', items: { type: 'number' }, minItems: 3, maxItems: 3 },
        rpy: { type: 'array', items: { type: 'number' }, minItems: 3, maxItems: 3 },
        speedScale: { type: 'number', minimum: 0.1, maximum: 1.0 },
        linearSpeedMps: { type: 'number', minimum: 0.01, maximum: 0.25 },
      },
    },
    examples: [{ xyz: [0.25, -0.09, 0.12], rpy: [0, 1.5708, 0], speedScale: 0.35 }],
    timeoutMs: 30000,
  },
  {
    name: 'moveJoints',
    kind: 'action',
    summary: 'Move arm/gripper joints directly to target radian positions.',
    inputSchema: {
      type: 'object',
      required: ['positions'],
      additionalProperties: false,
      properties: {
        positions: { type: 'array', items: { type: 'number' }, minItems: 6, maxItems: 7 },
        speedScale: { type: 'number', minimum: 0.1, maximum: 1.0 },
      },
    },
    examples: [{ positions: [0, -1.167, -1.565, 1.435, 0, 1.5708, 0], speedScale: 0.35 }],
    timeoutMs: 30000,
  },
  {
    name: 'gripper',
    kind: 'action',
    summary: 'Open or close the gripper (0.0 closed .. 1.0 open) and report contact-grasped objects.',
    inputSchema: {
      type: 'object',
      required: ['fraction'],
      additionalProperties: false,
      properties: {
        fraction: { type: 'number', minimum: 0, maximum: 1 },
      },
    },
    examples: [{ fraction: 1.0 }, { fraction: 0.0 }],
    timeoutMs: 15000,
  },
  {
    name: 'setIo',
    kind: 'write',
    summary: 'Write an output IO channel (e.g. vacuum suction or screwdriver spindle).',
    inputSchema: {
      type: 'object',
      required: ['channel', 'value'],
      additionalProperties: false,
      properties: {
        channel: { type: 'string' },
        value: { oneOf: [{ type: 'boolean' }, { type: 'number' }] },
      },
    },
    examples: [{ channel: 'vacuum', value: true }],
    timeoutMs: 10000,
  },
  {
    name: 'captureCamera',
    kind: 'read',
    summary: 'Capture a live WebGL frame from the wrist or overhead camera as a base64 PNG data URL.',
    inputSchema: {
      type: 'object',
      additionalProperties: false,
      properties: {
        camera: { type: 'string', enum: ['wrist', 'overhead'] },
        size: { type: 'integer', minimum: 64, maximum: 512 },
      },
    },
    examples: [{ camera: 'wrist', size: 224 }],
    timeoutMs: 10000,
  },
  {
    name: 'detect',
    kind: 'read',
    summary: 'Return current scene object detections (name, label, 3D pos, quat) along with TCP and joint state.',
    inputSchema: {
      type: 'object',
      additionalProperties: false,
      properties: {
        label: { type: 'string', description: 'Optional substring filter on object label or name.' },
      },
    },
    examples: [{}, { label: 'joint_bracket' }],
    timeoutMs: 10000,
  },
  {
    name: 'executeSteps',
    kind: 'action',
    summary: 'Execute an ordered batch of atomic steps (moveTo, moveJoints, gripper, setIo, wait) in a single RPC.',
    inputSchema: {
      type: 'object',
      required: ['steps'],
      additionalProperties: false,
      properties: {
        steps: {
          type: 'array',
          items: { type: 'object' },
          minItems: 1,
          maxItems: 50,
        },
      },
    },
    examples: [
      {
        steps: [
          { op: 'moveTo', xyz: [0.25, -0.09, 0.12], rpy: [0, 1.5708, 0] },
          { op: 'gripper', fraction: 1.0 },
          { op: 'wait', seconds: 0.2 },
        ],
      },
    ],
    timeoutMs: 120000,
  },
];

export const SANDBOX_BRIDGE_EVENTS: PageBridgeEventDescriptor[] = [
  { name: 'ready', summary: 'Emitted once when the simulation engine and scene finish initial load.' },
  { name: 'stateChanged', summary: 'Emitted after blocks, scene, template, or parameters change.' },
  { name: 'runStarted', summary: 'Emitted when a single test episode starts.' },
  { name: 'runCompleted', summary: 'Emitted when a single test episode settles with an EpisodeRunResult.' },
  { name: 'batchCompleted', summary: 'Emitted when a batch run finishes with a BatchRunResult.' },
  { name: 'reset', summary: 'Emitted when the simulation cell is reset.' },
];

export function buildSandboxApiSchema(context?: {
  templateId?: string;
  robot?: string;
  toolId?: string;
  bridgeEndpoint?: string | null;
}): Record<string, unknown> {
  return {
    protocol: SANDBOX_BRIDGE_PROTOCOL,
    transport: {
      windowGlobal: 'window.__REBOT_SANDBOX__',
      pageBridgeProtocol: 'sensecraft-page/v1',
      bridgeEndpoint: context?.bridgeEndpoint ?? null,
    },
    activeContext: {
      templateId: context?.templateId ?? null,
      robot: context?.robot ?? 'b601dm',
      toolId: context?.toolId ?? 'default',
    },
    methods: SANDBOX_BRIDGE_METHODS,
    events: SANDBOX_BRIDGE_EVENTS,
  };
}

export function buildAgentPromptForSandbox(context: {
  templateId: string;
  robot?: string;
  toolId?: string;
  bridgeEndpoint?: string | null;
  pageUrl?: string | null;
}): string {
  const defaultUrl = `https://sensecraft-statics.seeed.cc/solution-app/rebot-cyclops/index.html?mode=sandbox&template=${encodeURIComponent(context.templateId)}`;
  const liveUrl =
    context.pageUrl ||
    (typeof window !== 'undefined' && window.location?.href ? window.location.href.split('#')[0] : defaultUrl);
  const lines: string[] = [
    '# reBot Cyclops Sandbox Agent API (`rebot-sandbox/v1`)',
    '',
    `- Active scene: \`${context.templateId}\``,
    `- Robot: \`${context.robot ?? 'b601dm'}\` | Tool: \`${context.toolId ?? 'default'}\``,
    `- Call via Page Bridge WebSocket (\`sensecraft-page/v1\`)${context.bridgeEndpoint ? ` at \`${context.bridgeEndpoint}\`` : ''} or \`window.__REBOT_SANDBOX__.<method>(params)\`.`,
    '',
    '## Quick Connect via SenseCraft CLI (`solution-cli`, works with any local Agent)',
    '',
    '1. Install once (if `solution-cli` is not in PATH):',
    '   ```bash',
    '   npx @seeed-studio/solution-cli install',
    '   ```',
    '2. Check for an active browser session; if `sessions` is empty, open & auto-pair the sandbox (no manual token needed):',
    '   ```bash',
    '   solution-cli page list --json',
    `   solution-cli page open "${liveUrl}" --wait`,
    '   ```',
    '3. Inspect and call sandbox RPCs directly from the shell:',
    '   ```bash',
    '   solution-cli page describe --json',
    '   solution-cli page call getState --json',
    '   solution-cli page call detect --json',
    '   solution-cli page call runTest --params \'{"seed":42}\' --json',
    '   ```',
    '',
    '## Available Methods',
    '',
  ];
  for (const m of SANDBOX_BRIDGE_METHODS) {
    const ex = m.examples && m.examples.length > 0 ? ` — e.g. \`${JSON.stringify(m.examples[0])}\`` : '';
    lines.push(`- \`${m.name}\` [${m.kind}]: ${m.summary}${ex}`);
  }
  lines.push(
    '',
    '## Recommended Workflow',
    '1. Inspect scene & objects: `getState()`, `detect()`, or `captureCamera({ camera: "wrist", size: 224 })`.',
    '2. Import custom 3D assets or device scenes (optional): `importCustomAsset({ ... })` or `listArmdSandboxPacks()` -> `loadArmdSandboxScene(...)`.',
    '3. Control the arm: `moveTo`, `moveJoints`, `gripper`, `setIo`, or batch `executeSteps`.',
    '4. Verify & export: `runTest({ seed: 42 })` / `runBatch({ count: 10 })`, then `exportArtifact()`.'
  );
  return lines.join('\n');
}

export interface InstallSandboxBridgeOptions {
  webSocketFactory?: PageBridgeWebSocketFactory;
  autoConnect?: boolean;
  allowedOrigins?: string[];
  eventTargetOrigin?: string;
}

function resolveSelfOrigin(targetWindow: Window): string | null {
  try {
    const loc = targetWindow.location;
    if (loc?.origin && loc.origin !== 'null') {
      return loc.origin;
    }
    if (loc?.href) {
      const parsed = new URL(loc.href);
      if (parsed.origin && parsed.origin !== 'null') {
        return parsed.origin;
      }
    }
  } catch {
    // Ignore restricted location access
  }
  return null;
}

export interface InstalledSandboxBridge {
  emitEvent: (event: SandboxBridgeEvent['event'], payload: unknown) => void;
  dispose: () => void;
  connectPageBridge: (target: string | ConnectTarget) => ConnectTarget | null;
  disconnectPageBridge: () => void;
  getPageBridgeStatus: () => PageBridgeStatus;
  onPageBridgeStatusChange: (cb: (status: PageBridgeStatus) => void) => () => void;
  initialHashTarget?: string | null;
}

export class BridgeRpcError extends Error {
  readonly code: string;

  constructor(code: string, message: string) {
    super(message);
    this.code = code;
    this.name = 'BridgeRpcError';
  }
}

function isRecord(value: unknown): value is Record<string, unknown> {
  return typeof value === 'object' && value !== null;
}

function extractSeedParam(params: unknown): number | undefined {
  if (typeof params === 'number' && Number.isFinite(params)) return params;
  if (isRecord(params) && typeof params.seed === 'number' && Number.isFinite(params.seed)) {
    return params.seed;
  }
  return undefined;
}

function validateBatchCount(rawCount: unknown): number | undefined {
  if (rawCount === undefined) return undefined;
  if (
    typeof rawCount !== 'number' ||
    !Number.isInteger(rawCount) ||
    rawCount < 1 ||
    rawCount > 50
  ) {
    throw new BridgeRpcError(
      'INVALID_PARAMS',
      'runBatch count must be an integer between 1 and 50.'
    );
  }
  return rawCount;
}

function extractCountParam(params: unknown): unknown {
  if (params === undefined) return undefined;
  if (isRecord(params)) {
    if (!('count' in params) || params.count === undefined) return undefined;
    return params.count;
  }
  return params;
}

/**
 * Install the `rebot-sandbox/v1` global API, `postMessage` listener, and
 * `sensecraft-page/v1` WebSocket Page Bridge client on `targetWindow`.
 */
export function installSandboxBridge(
  controller: SandboxBridgeController,
  targetWindow: Window = window,
  options: InstallSandboxBridgeOptions = {}
): InstalledSandboxBridge {
  const listeners = new Set<SandboxBridgeListener>();

  const runBatch = async (count?: number): Promise<unknown> => {
    const validCount = validateBatchCount(count);
    return controller.runBatch(validCount);
  };

  const dispatchMethod = async (method: string, params: unknown): Promise<unknown> => {
    if (!ALLOWED_METHODS.has(method)) {
      throw new BridgeRpcError('UNKNOWN_METHOD', `Unknown bridge method: '${method}'.`);
    }
    switch (method as SandboxBridgeMethod) {
      case 'getState':
        return controller.getState();
      case 'applyPatch': {
        const patchRes = await controller.applyPatch(params);
        if (!patchRes.ok) {
          const err = patchRes.error ?? {
            code: 'INVALID_PATCH',
            message: 'Patch rejected.',
          };
          throw new BridgeRpcError(err.code, err.message);
        }
        return patchRes.state ?? patchRes;
      }
      case 'runTest':
        return controller.runTest(extractSeedParam(params));
      case 'runBatch':
        return runBatch(extractCountParam(params) as number | undefined);
      case 'reset':
        return controller.reset(extractSeedParam(params));
      case 'exportArtifact':
        return controller.exportArtifact();
      case 'importCustomAsset':
        if (!controller.importCustomAsset) {
          throw new BridgeRpcError('UNSUPPORTED', 'importCustomAsset is not supported by this bridge instance.');
        }
        return controller.importCustomAsset(params);
      case 'clearCustomAsset':
        if (!controller.clearCustomAsset) {
          throw new BridgeRpcError('UNSUPPORTED', 'clearCustomAsset is not supported by this bridge instance.');
        }
        return controller.clearCustomAsset();
      case 'listArmdSandboxPacks':
        if (!controller.listArmdSandboxPacks) {
          throw new BridgeRpcError('UNSUPPORTED', 'listArmdSandboxPacks is not supported by this bridge instance.');
        }
        return controller.listArmdSandboxPacks(params);
      case 'loadArmdSandboxScene':
        if (!controller.loadArmdSandboxScene) {
          throw new BridgeRpcError('UNSUPPORTED', 'loadArmdSandboxScene is not supported by this bridge instance.');
        }
        return controller.loadArmdSandboxScene(params);
      case 'moveTo':
        if (!controller.moveTo) {
          throw new BridgeRpcError('UNSUPPORTED', 'moveTo is not supported by this bridge instance.');
        }
        return controller.moveTo(params);
      case 'moveJoints':
        if (!controller.moveJoints) {
          throw new BridgeRpcError('UNSUPPORTED', 'moveJoints is not supported by this bridge instance.');
        }
        return controller.moveJoints(params);
      case 'gripper':
        if (!controller.gripper) {
          throw new BridgeRpcError('UNSUPPORTED', 'gripper is not supported by this bridge instance.');
        }
        return controller.gripper(params);
      case 'setIo':
        if (!controller.setIo) {
          throw new BridgeRpcError('UNSUPPORTED', 'setIo is not supported by this bridge instance.');
        }
        return controller.setIo(params);
      case 'captureCamera':
        if (!controller.captureCamera) {
          throw new BridgeRpcError('UNSUPPORTED', 'captureCamera is not supported by this bridge instance.');
        }
        return controller.captureCamera(params);
      case 'detect':
        if (!controller.detect) {
          throw new BridgeRpcError('UNSUPPORTED', 'detect is not supported by this bridge instance.');
        }
        return controller.detect(params);
      case 'executeSteps':
        if (!controller.executeSteps) {
          throw new BridgeRpcError('UNSUPPORTED', 'executeSteps is not supported by this bridge instance.');
        }
        return controller.executeSteps(params);
    }
  };

  const api: SandboxBridgeApi = {
    protocol: SANDBOX_BRIDGE_PROTOCOL,
    getState: () => controller.getState(),
    applyPatch: (patch: unknown) => controller.applyPatch(patch),
    ...(controller.importCustomAsset ? { importCustomAsset: (p: unknown) => controller.importCustomAsset!(p) } : {}),
    ...(controller.clearCustomAsset ? { clearCustomAsset: () => controller.clearCustomAsset!() } : {}),
    ...(controller.listArmdSandboxPacks ? { listArmdSandboxPacks: (p?: unknown) => controller.listArmdSandboxPacks!(p) } : {}),
    ...(controller.loadArmdSandboxScene ? { loadArmdSandboxScene: (p?: unknown) => controller.loadArmdSandboxScene!(p) } : {}),
    ...(controller.moveTo ? { moveTo: (p: unknown) => controller.moveTo!(p) } : {}),
    ...(controller.moveJoints ? { moveJoints: (p: unknown) => controller.moveJoints!(p) } : {}),
    ...(controller.gripper ? { gripper: (p: unknown) => controller.gripper!(p) } : {}),
    ...(controller.setIo ? { setIo: (p: unknown) => controller.setIo!(p) } : {}),
    ...(controller.captureCamera ? { captureCamera: (p?: unknown) => controller.captureCamera!(p) } : {}),
    ...(controller.detect ? { detect: (p?: unknown) => controller.detect!(p) } : {}),
    ...(controller.executeSteps ? { executeSteps: (p: unknown) => controller.executeSteps!(p) } : {}),
    runTest: (seed?: number) => controller.runTest(seed),
    runBatch,
    reset: (seed?: number) => controller.reset(seed),
    exportArtifact: () => controller.exportArtifact(),
    subscribe: (fn: SandboxBridgeListener) => {
      if (typeof fn !== 'function') return () => {};
      listeners.add(fn);
      return () => {
        listeners.delete(fn);
      };
    },
  };

  targetWindow.__REBOT_SANDBOX__ = api;

  const hashTarget = extractHashConnectTarget(targetWindow as unknown as HashWindowLike);

  const pageBridge = new PageBridgeClient({
    app: 'rebot-cyclops',
    version: '1.0.0',
    title: () => targetWindow.document?.title ?? 'reBot Cyclops',
    url: () => stripBridgeHashFromUrl(targetWindow.location?.href ?? ''),
    methods: SANDBOX_BRIDGE_METHODS,
    events: SANDBOX_BRIDGE_EVENTS,
    onCall: (method, params) => dispatchMethod(method, params),
    webSocketFactory: options.webSocketFactory,
    targetWindow,
  });

  if (hashTarget && options.autoConnect !== false) {
    try {
      pageBridge.connect(hashTarget);
    } catch {
      // Status is already recorded as 'error' on PageBridgeClient.
    }
  }

  const selfOrigin = resolveSelfOrigin(targetWindow);
  const allowedOriginSet = new Set<string>(
    (options.allowedOrigins && options.allowedOrigins.length > 0
      ? options.allowedOrigins
      : selfOrigin
        ? [selfOrigin]
        : []
    ).filter((o) => Boolean(o) && o !== 'null' && o !== '*')
  );
  const isAuthorizedSource = (source: unknown): boolean => {
    if (!source) return false;
    if (source === targetWindow || source === targetWindow.parent) return true;
    try {
      if (targetWindow.opener && source === targetWindow.opener) return true;
    } catch {
      // Cross-origin opener property access can throw in restricted contexts
    }
    return false;
  };

  const postResponse = (ev: MessageEvent, response: SandboxBridgeResponse): void => {
    const replyTarget =
      ev.source && typeof (ev.source as { postMessage?: unknown }).postMessage === 'function'
        ? (ev.source as Window)
        : targetWindow;
    const targetOrigin = typeof ev.origin === 'string' && ev.origin !== 'null' ? ev.origin : '';
    if (!targetOrigin || targetOrigin === '*' || !allowedOriginSet.has(targetOrigin)) {
      return;
    }
    if (typeof replyTarget?.postMessage === 'function') {
      replyTarget.postMessage(response, targetOrigin);
    }
  };

  const handler: EventListener = (rawEv: Event): void => {
    const ev = rawEv as MessageEvent;
    if (typeof ev.origin !== 'string' || !ev.origin || ev.origin === 'null' || !allowedOriginSet.has(ev.origin)) {
      return;
    }
    if (!isAuthorizedSource(ev.source)) {
      return;
    }
    const data = ev.data;
    if (
      !isRecord(data) ||
      data.protocol !== SANDBOX_BRIDGE_PROTOCOL ||
      typeof data.id !== 'string' ||
      typeof data.method !== 'string'
    ) {
      return;
    }

    const { id, method, params } = data;
    if (!ALLOWED_METHODS.has(method)) {
      postResponse(ev, {
        protocol: SANDBOX_BRIDGE_PROTOCOL,
        id,
        ok: false,
        error: {
          code: 'UNKNOWN_METHOD',
          message: `Unknown bridge method: '${method}'.`,
        },
      });
      return;
    }

    void (async () => {
      try {
        const result = await dispatchMethod(method, params);
        postResponse(ev, {
          protocol: SANDBOX_BRIDGE_PROTOCOL,
          id,
          ok: true,
          result,
        });
      } catch (err) {
        const code = err instanceof BridgeRpcError ? err.code : 'BRIDGE_ERROR';
        const message = err instanceof Error ? err.message : String(err);
        postResponse(ev, {
          protocol: SANDBOX_BRIDGE_PROTOCOL,
          id,
          ok: false,
          error: {
            code,
            message,
          },
        });
      }
    })();
  };

  targetWindow.addEventListener('message', handler);

  const emitEvent = (event: SandboxBridgeEvent['event'], payload: unknown): void => {
    const msg: SandboxBridgeEvent = {
      protocol: SANDBOX_BRIDGE_PROTOCOL,
      event,
      payload,
    };
    for (const fn of Array.from(listeners)) {
      try {
        fn(msg);
      } catch {
        // Ignore subscriber failures so other listeners continue receiving events.
      }
    }
    const postTarget =
      targetWindow.parent && targetWindow.parent !== targetWindow
        ? targetWindow.parent
        : targetWindow;
    const evTargetOrigin = options.eventTargetOrigin ?? selfOrigin;
    if (
      typeof postTarget?.postMessage === 'function' &&
      evTargetOrigin &&
      evTargetOrigin !== 'null' &&
      evTargetOrigin !== '*'
    ) {
      postTarget.postMessage(msg, evTargetOrigin);
    }
    pageBridge.emitEvent(event, payload);
  };

  const dispose = (): void => {
    targetWindow.removeEventListener('message', handler);
    listeners.clear();
    pageBridge.dispose();
    if (targetWindow.__REBOT_SANDBOX__ === api) {
      delete targetWindow.__REBOT_SANDBOX__;
    }
  };

  return {
    emitEvent,
    dispose,
    connectPageBridge: (target: string | ConnectTarget) => pageBridge.connect(target),
    disconnectPageBridge: () => pageBridge.disconnect(),
    getPageBridgeStatus: () => pageBridge.getStatus(),
    onPageBridgeStatusChange: (cb: (status: PageBridgeStatus) => void) => pageBridge.onStatusChange(cb),
    initialHashTarget: hashTarget,
  };
}
