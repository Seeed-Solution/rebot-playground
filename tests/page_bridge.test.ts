import fs from 'node:fs';
import path from 'node:path';
import { describe, expect, it, vi } from 'vitest';

import {
  PAGE_BRIDGE_PROTOCOL,
  PageBridgeClient,
  PageBridgeTargetError,
  buildLocalLaunchFallbackUrl,
  extractHashConnectTarget,
  parseConnectTarget,
  stripBridgeHashFromUrl,
  type PageBridgeHostWindowLike,
  type PageBridgeParentWindowLike,
  type PageBridgeStatus,
  type PageBridgeWebSocketLike,
} from '../src/adapters/pageBridgeClient.ts';
import {
  SANDBOX_BRIDGE_METHODS,
  SANDBOX_BRIDGE_PROTOCOL,
  installSandboxBridge,
  type SandboxArtifactExport,
  type SandboxBridgeController,
  type SandboxStateSnapshot,
} from '../src/adapters/sandboxBridge.ts';
import type { EpisodeRunResult, JobRunConfig } from '../src/adapters/types.ts';
import { getTemplate } from '../src/engine/levels.ts';
import { cloneCustomSandboxAsset, normalizeArmdHttpUrl } from '../src/engine/realArmDeploy.ts';
import {
  defaultBlocksForTemplate,
  defaultSandboxSceneForTemplate,
  getTemplateSandboxCapabilities,
  normalizeSandboxSceneForTemplate,
  validateSandboxPatch,
} from '../src/engine/sandboxSpec.ts';
import { buildDeployProfileJson, generateSandboxPythonScript } from '../src/exporter/zipExporter.ts';
import { setLang, t } from '../src/i18n/index.ts';
import { buildSandboxWorkbench } from '../src/ui/SandboxWorkbench.ts';

class MockWebSocket implements PageBridgeWebSocketLike {
  readyState = 0; // CONNECTING
  readonly url: string;
  readonly sent: string[] = [];
  closedWith: { code?: number; reason?: string } | null = null;
  onopen: ((ev: unknown) => void) | null = null;
  onmessage: ((ev: { data?: unknown }) => void) | null = null;
  onerror: ((ev: unknown) => void) | null = null;
  onclose: ((ev: { code?: number; reason?: string }) => void) | null = null;

  constructor(url: string) {
    this.url = url;
  }

  send(data: string): void {
    this.sent.push(data);
  }

  close(code?: number, reason?: string): void {
    this.closedWith = { code, reason };
    this.readyState = 3; // CLOSED
    this.onclose?.({ code, reason });
  }

  simulateOpen(): void {
    this.readyState = 1; // OPEN
    this.onopen?.({});
  }

  simulateMessage(payload: unknown): void {
    this.onmessage?.({ data: JSON.stringify(payload) });
  }

  simulateError(): void {
    this.onerror?.(new Error('mock ws error'));
  }
}

function makeTestController(): SandboxBridgeController {
  let state: SandboxStateSnapshot = {
    mode: 'sandbox',
    templateId: 'template_pcb',
    scene: defaultSandboxSceneForTemplate('template_pcb'),
    blocks: defaultBlocksForTemplate('template_pcb'),
    config: { ...getTemplate('template_pcb')!.initialConfig },
    lastResult: null,
    capabilities: getTemplateSandboxCapabilities('template_pcb'),
    customAsset: null,
  };

  const mockResult: EpisodeRunResult = {
    success: true,
    code: null,
    cycleTimeS: 3.8,
    simTimeS: 3.8,
    stagesCompleted: { pcb_picked: true },
    collisionOccurred: false,
    torqueHoldOccurred: false,
    finalIo: {},
  };

  return {
    getState: () => state,
    applyPatch: async (patch: unknown) => {
      const v = validateSandboxPatch(patch, state.templateId);
      if (!v.ok) {
        return { ok: false, error: { code: v.code, message: v.error } };
      }
      state = {
        ...state,
        scene: normalizeSandboxSceneForTemplate(state.templateId, {
          ...state.scene,
          ...v.patch.scene,
        }),
        blocks: v.patch.blocks ?? state.blocks,
      };
      return { ok: true, state };
    },
    importCustomAsset: async (params: unknown) => {
      const rec = (typeof params === 'object' && params !== null && 'asset' in params
        ? (params as { asset: any }).asset
        : params) as any;
      if (!rec || typeof rec.id !== 'string' || !rec.id) {
        throw new Error('INVALID_ASSET');
      }
      state = { ...state, customAsset: rec };
      return { ok: true, asset: rec, state };
    },
    clearCustomAsset: async () => {
      state = { ...state, customAsset: null };
      return { ok: true, state };
    },
    listArmdSandboxPacks: async () => ({
      ok: true,
      reachable: true,
      mode: 'wasm',
      activeScene: 'agent_cell',
      activeTool: 'suction',
      activePolicy: null,
      wasmRuntimeReady: true,
      scenes: [{ id: 'agent_cell', name: 'Agent Cell', builtin: false }],
      tools: [{ id: 'suction', name: 'Vacuum Suction', builtin: true }],
      policies: [],
    }),
    loadArmdSandboxScene: async (params?: unknown) => {
      const sceneId =
        typeof params === 'object' && params !== null && typeof (params as any).sceneId === 'string'
          ? (params as any).sceneId
          : 'agent_cell';
      const loaded = {
        format: 'rebot-sandbox-asset/v1' as const,
        id: sceneId,
        name: `Synced ${sceneId}`,
        baseTemplateId: 'template_pcb' as const,
        robot: 'b601dm' as const,
        toolId: 'suction' as const,
        source: 'armd' as const,
        armdSceneId: sceneId,
      };
      state = { ...state, customAsset: loaded };
      return { ok: true, asset: loaded, armdSceneId: sceneId, state };
    },
    runTest: async () => {
      state = { ...state, lastResult: mockResult };
      return mockResult;
    },
    runBatch: async (count = 3) => ({ runs: count, passed: count }),
    reset: async () => state,
    exportArtifact: (): SandboxArtifactExport => ({
      protocol: SANDBOX_BRIDGE_PROTOCOL,
      templateId: state.templateId,
      deployProfile: buildDeployProfileJson(state.config, getTemplate(state.templateId)!, undefined, undefined, state.customAsset),
      pythonScript: generateSandboxPythonScript(state.templateId, state.config as JobRunConfig),
      scene: state.scene,
      blocks: state.blocks,
      customAsset: state.customAsset ?? null,
    }),
  };
}

describe('PageBridgeClient (sensecraft-page/v1)', () => {
  it('remains strictly domain-agnostic with zero robotics/Cyclops identifiers', () => {
    const src = fs.readFileSync(
      path.resolve(process.cwd(), 'src/adapters/pageBridgeClient.ts'),
      'utf8'
    );
    expect(src.toLowerCase()).not.toMatch(/rebot|cyclops|sandbox|mujoco|armd|playground/);
  });

  it('parseConnectTarget accepts valid loopback formats and rejects non-loopback/invalid inputs', () => {
    expect(parseConnectTarget('127.0.0.1:8080:tok_1')).toEqual({
      host: '127.0.0.1',
      port: 8080,
      pairToken: 'tok_1',
      wsUrl: 'ws://127.0.0.1:8080/api/gateway/page/ws?pair=tok_1',
      endpoint: '127.0.0.1:8080',
    });

    expect(parseConnectTarget('localhost:9001:abc:def')).toEqual({
      host: 'localhost',
      port: 9001,
      pairToken: 'abc:def',
      wsUrl: 'ws://localhost:9001/api/gateway/page/ws?pair=abc%3Adef',
      endpoint: 'localhost:9001',
    });

    expect(parseConnectTarget('[::1]:8443:tok_v6')).toEqual({
      host: '[::1]',
      port: 8443,
      pairToken: 'tok_v6',
      wsUrl: 'ws://[::1]:8443/api/gateway/page/ws?pair=tok_v6',
      endpoint: '[::1]:8443',
    });

    expect(parseConnectTarget('7777:tok_default')).toEqual({
      host: '127.0.0.1',
      port: 7777,
      pairToken: 'tok_default',
      wsUrl: 'ws://127.0.0.1:7777/api/gateway/page/ws?pair=tok_default',
      endpoint: '127.0.0.1:7777',
    });

    expect(
      parseConnectTarget('ws://127.0.0.1:8080/api/gateway/page/ws?pair=tok%2Bplus')
    ).toEqual({
      host: '127.0.0.1',
      port: 8080,
      pairToken: 'tok+plus',
      wsUrl: 'ws://127.0.0.1:8080/api/gateway/page/ws?pair=tok%2Bplus',
      endpoint: '127.0.0.1:8080',
    });

    expect(
      parseConnectTarget('ws://[::1]:8080/api/gateway/page/ws?pair=tok6')
    ).toMatchObject({
      host: '[::1]',
      port: 8080,
      pairToken: 'tok6',
    });

    // Reject non-loopback hosts
    for (const badHost of [
      '192.168.1.5:8080:tok',
      'evil.com:8080:tok',
      '[fe80::1]:8080:tok',
      'wss://evil.com/api/gateway/page/ws?pair=tok',
      'ws://192.168.1.5:8080/api/gateway/page/ws?pair=tok',
    ]) {
      expect(() => parseConnectTarget(badHost)).toThrowError(PageBridgeTargetError);
      try {
        parseConnectTarget(badHost);
      } catch (err) {
        expect((err as PageBridgeTargetError).code).toBe('NON_LOOPBACK_HOST');
      }
    }

    // Reject wss:// on loopback
    try {
      parseConnectTarget('wss://127.0.0.1:8080/api/gateway/page/ws?pair=tok');
      expect.unreachable('should reject wss://');
    } catch (err) {
      expect(err).toBeInstanceOf(PageBridgeTargetError);
      expect((err as PageBridgeTargetError).code).toBe('UNSUPPORTED_SCHEME');
    }

    // Reject invalid/out-of-range ports
    for (const badPort of [
      '127.0.0.1:0:tok',
      '127.0.0.1:65536:tok',
      '127.0.0.1:abc:tok',
      '0:tok',
      '70000:tok',
      'ws://127.0.0.1/api/gateway/page/ws?pair=tok',
    ]) {
      try {
        parseConnectTarget(badPort);
        expect.unreachable(`should reject port in ${badPort}`);
      } catch (err) {
        expect(err).toBeInstanceOf(PageBridgeTargetError);
        expect((err as PageBridgeTargetError).code).toBe('INVALID_PORT');
      }
    }

    // Reject empty pair tokens
    for (const badToken of [
      '127.0.0.1:8080:',
      '8080:   ',
      'ws://127.0.0.1:8080/api/gateway/page/ws',
      'ws://127.0.0.1:8080/api/gateway/page/ws?pair=',
    ]) {
      try {
        parseConnectTarget(badToken);
        expect.unreachable(`should reject empty token in ${badToken}`);
      } catch (err) {
        expect(err).toBeInstanceOf(PageBridgeTargetError);
        expect((err as PageBridgeTargetError).code).toBe('EMPTY_TOKEN');
      }
    }

    // Reject malformed inputs
    for (const malformed of ['', '   ', 'invalid', 'ws://127.0.0.1:8080/wrong?pair=tok']) {
      expect(() => parseConnectTarget(malformed)).toThrowError(PageBridgeTargetError);
    }
  });

  it('extractHashConnectTarget scrubs sc_bridge via history.replaceState while preserving remaining hash', () => {
    const replaced: string[] = [];
    const win1 = {
      location: {
        href: 'https://app.example/cell?sandbox=1#sc_bridge=127.0.0.1%3A8080%3Atok_only',
        hash: '#sc_bridge=127.0.0.1%3A8080%3Atok_only',
      },
      history: {
        replaceState: (_d: unknown, _u: string, url?: string | URL | null) => {
          replaced.push(String(url));
        },
      },
    };
    expect(extractHashConnectTarget(win1)).toBe('127.0.0.1:8080:tok_only');
    expect(replaced).toEqual(['https://app.example/cell?sandbox=1']);

    replaced.length = 0;
    const win2 = {
      location: {
        href: 'https://app.example/cell#tab=1&sc_bridge=8080%3Atok%2B2&panel=cell',
        hash: '#tab=1&sc_bridge=8080%3Atok%2B2&panel=cell',
      },
      history: {
        replaceState: (_d: unknown, _u: string, url?: string | URL | null) => {
          replaced.push(String(url));
        },
      },
    };
    expect(extractHashConnectTarget(win2)).toBe('8080:tok+2');
    expect(replaced).toEqual(['https://app.example/cell#tab=1&panel=cell']);

    replaced.length = 0;
    const win3 = {
      location: {
        href: 'https://app.example/cell#tab=1',
        hash: '#tab=1',
      },
      history: {
        replaceState: (_d: unknown, _u: string, url?: string | URL | null) => {
          replaced.push(String(url));
        },
      },
    };
    expect(extractHashConnectTarget(win3)).toBeNull();
    expect(replaced).toEqual([]);

    expect(extractHashConnectTarget(undefined)).toBeNull();
    expect(stripBridgeHashFromUrl('https://app.example/#a=1&sc_bridge=8080:tok&b=2')).toBe(
      'https://app.example/#a=1&b=2'
    );
  });

  it('extractHashConnectTarget returns the token gracefully when history.replaceState throws SecurityError', () => {
    const winRestricted = {
      location: {
        href: 'https://app.example/cell#sc_bridge=127.0.0.1%3A8080%3Atok_sec',
        hash: '#sc_bridge=127.0.0.1%3A8080%3Atok_sec',
      },
      history: {
        replaceState: () => {
          throw new DOMException('SecurityError', 'SecurityError');
        },
      },
    };
    expect(extractHashConnectTarget(winRestricted)).toBe('127.0.0.1:8080:tok_sec');
  });

  it('installSandboxBridge auto-connects from #sc_bridge, completes hello/welcome/call/event roundtrip, and cleans up on dispose()', async () => {
    const listeners = new Map<string, Array<(ev: unknown) => void>>();
    const postedToHost: unknown[] = [];
    const replacedUrls: string[] = [];
    const sockets: MockWebSocket[] = [];

    const mockWindow = {
      parent: {
        postMessage(msg: unknown) {
          postedToHost.push(msg);
        },
      },
      document: { title: 'reBot Cyclops · Cell Simulator' },
      location: {
        href: 'https://local.test/?sandbox=1#tab=blocks&sc_bridge=127.0.0.1%3A8080%3Apair_secret',
        hash: '#tab=blocks&sc_bridge=127.0.0.1%3A8080%3Apair_secret',
      },
      history: {
        replaceState(_d: unknown, _u: string, url?: string | URL | null) {
          const next = String(url ?? '');
          replacedUrls.push(next);
          mockWindow.location.href = next;
          const idx = next.indexOf('#');
          mockWindow.location.hash = idx >= 0 ? next.slice(idx) : '';
        },
      },
      addEventListener(type: string, fn: (ev: unknown) => void) {
        const list = listeners.get(type) ?? [];
        list.push(fn);
        listeners.set(type, list);
      },
      removeEventListener(type: string, fn: (ev: unknown) => void) {
        const list = listeners.get(type) ?? [];
        const idx = list.indexOf(fn);
        if (idx >= 0) list.splice(idx, 1);
      },
      postMessage(msg: unknown) {
        postedToHost.push(msg);
      },
    } as unknown as Window & { __REBOT_SANDBOX__?: unknown };

    const controller = makeTestController();
    const bridge = installSandboxBridge(controller, mockWindow, {
      webSocketFactory: (url) => {
        const ws = new MockWebSocket(url);
        sockets.push(ws);
        return ws;
      },
    });

    const seenStatuses: PageBridgeStatus[] = [];
    const unsub = bridge.onPageBridgeStatusChange((s) => seenStatuses.push(s));

    // Hash scrubbed immediately before/during WS connect
    expect(replacedUrls).toEqual(['https://local.test/?sandbox=1#tab=blocks']);
    expect(sockets).toHaveLength(1);
    expect(sockets[0].url).toBe('ws://127.0.0.1:8080/api/gateway/page/ws?pair=pair_secret');
    expect(bridge.getPageBridgeStatus().state).toBe('connecting');

    // WS opens -> sends hello with all registered method descriptors and events, url scrubbed
    const ws = sockets[0];
    ws.simulateOpen();
    expect(ws.sent).toHaveLength(1);
    const hello = JSON.parse(ws.sent[0]);
    expect(hello.type).toBe('hello');
    expect(hello.protocol).toBe(PAGE_BRIDGE_PROTOCOL);
    expect(hello.app).toBe('rebot-cyclops');
    expect(hello.version).toBe('1.0.0');
    expect(hello.title).toBe('reBot Cyclops · Cell Simulator');
    expect(hello.url).toBe('https://local.test/?sandbox=1#tab=blocks');
    expect(hello.methods).toHaveLength(SANDBOX_BRIDGE_METHODS.length);
    expect(hello.methods.map((m: { name: string }) => m.name)).toEqual(
      SANDBOX_BRIDGE_METHODS.map((m) => m.name)
    );
    expect(hello.events.length).toBeGreaterThanOrEqual(4);

    // Server sends welcome -> connected
    ws.simulateMessage({
      type: 'welcome',
      protocol: PAGE_BRIDGE_PROTOCOL,
      sessionId: 'sess-abcd1234',
    });
    expect(bridge.getPageBridgeStatus()).toEqual({
      state: 'connected',
      endpoint: '127.0.0.1:8080',
      sessionId: 'sess-abcd1234',
      error: null,
    });

    // Incoming call: getState
    ws.simulateMessage({
      type: 'call',
      protocol: PAGE_BRIDGE_PROTOCOL,
      id: 'call_1',
      method: 'getState',
      params: {},
    });
    await new Promise((r) => setTimeout(r, 0));
    const res1 = JSON.parse(ws.sent[1]);
    expect(res1).toMatchObject({
      type: 'result',
      protocol: PAGE_BRIDGE_PROTOCOL,
      id: 'call_1',
      ok: true,
    });
    expect(res1.result.templateId).toBe('template_pcb');

    // Incoming call: importCustomAsset -> listArmdSandboxPacks -> loadArmdSandboxScene -> clearCustomAsset
    ws.simulateMessage({
      type: 'call',
      protocol: PAGE_BRIDGE_PROTOCOL,
      id: 'call_import',
      method: 'importCustomAsset',
      params: { asset: { id: 'agent_bin_sort', name: 'Agent Bin Sort' } },
    });
    await new Promise((r) => setTimeout(r, 0));
    const resImport = JSON.parse(ws.sent[2]);
    expect(resImport).toMatchObject({ type: 'result', id: 'call_import', ok: true });
    expect(resImport.result.state.customAsset.id).toBe('agent_bin_sort');

    ws.simulateMessage({
      type: 'call',
      protocol: PAGE_BRIDGE_PROTOCOL,
      id: 'call_list_armd',
      method: 'listArmdSandboxPacks',
      params: { armdUrl: 'http://127.0.0.1:8080' },
    });
    await new Promise((r) => setTimeout(r, 0));
    const resListArmd = JSON.parse(ws.sent[3]);
    expect(resListArmd).toMatchObject({ type: 'result', id: 'call_list_armd', ok: true });
    expect(resListArmd.result.scenes[0].id).toBe('agent_cell');

    ws.simulateMessage({
      type: 'call',
      protocol: PAGE_BRIDGE_PROTOCOL,
      id: 'call_load_armd',
      method: 'loadArmdSandboxScene',
      params: { sceneId: 'agent_cell' },
    });
    await new Promise((r) => setTimeout(r, 0));
    const resLoadArmd = JSON.parse(ws.sent[4]);
    expect(resLoadArmd).toMatchObject({ type: 'result', id: 'call_load_armd', ok: true });
    expect(resLoadArmd.result.state.customAsset).toMatchObject({
      id: 'agent_cell',
      source: 'armd',
      armdSceneId: 'agent_cell',
    });

    ws.simulateMessage({
      type: 'call',
      protocol: PAGE_BRIDGE_PROTOCOL,
      id: 'call_clear',
      method: 'clearCustomAsset',
      params: {},
    });
    await new Promise((r) => setTimeout(r, 0));
    const resClear = JSON.parse(ws.sent[5]);
    expect(resClear).toMatchObject({ type: 'result', id: 'call_clear', ok: true });
    expect(resClear.result.state.customAsset).toBeNull();

    // Incoming call: unknown method
    ws.simulateMessage({
      type: 'call',
      protocol: PAGE_BRIDGE_PROTOCOL,
      id: 'call_2',
      method: 'doesNotExist',
      params: {},
    });
    await new Promise((r) => setTimeout(r, 0));
    const res2 = JSON.parse(ws.sent[6]);
    expect(res2).toEqual({
      type: 'result',
      protocol: PAGE_BRIDGE_PROTOCOL,
      id: 'call_2',
      ok: false,
      error: {
        code: 'UNKNOWN_METHOD',
        message: "Unknown bridge method: 'doesNotExist'.",
      },
    });

    // emitEvent forwards to BOTH rebot-sandbox/v1 postMessage AND sensecraft-page/v1 WS
    bridge.emitEvent('stateChanged', { templateId: 'template_pcb' });
    expect(postedToHost.some((m: any) => m.protocol === SANDBOX_BRIDGE_PROTOCOL && m.event === 'stateChanged')).toBe(true);
    const evMsg = JSON.parse(ws.sent[7]);
    expect(evMsg).toEqual({
      type: 'event',
      protocol: PAGE_BRIDGE_PROTOCOL,
      event: 'stateChanged',
      payload: { templateId: 'template_pcb' },
    });

    // dispose closes WS and cleans up window global + listeners
    unsub();
    bridge.dispose();
    expect(ws.closedWith).not.toBeNull();
    expect(ws.readyState).toBe(3);
    expect(mockWindow.__REBOT_SANDBOX__).toBeUndefined();
    expect(listeners.get('message')?.length ?? 0).toBe(0);
    expect(seenStatuses.map((s) => s.state)).toEqual(['connecting', 'connected']);
  });

  it('PageBridgeClient disconnect() transitions to disconnected and ignores further emitEvent', () => {
    const sockets: MockWebSocket[] = [];
    const client = new PageBridgeClient({
      app: 'generic-app',
      version: '0.1.0',
      methods: [],
      events: [],
      onCall: async () => null,
      webSocketFactory: (url) => {
        const ws = new MockWebSocket(url);
        sockets.push(ws);
        return ws;
      },
    });

    client.connect('9090:manual_tok');
    sockets[0].simulateOpen();
    sockets[0].simulateMessage({
      type: 'welcome',
      protocol: PAGE_BRIDGE_PROTOCOL,
      sessionId: 'sess-manual',
    });
    expect(client.getStatus().state).toBe('connected');

    client.disconnect();
    expect(client.getStatus()).toEqual({
      state: 'disconnected',
      endpoint: null,
      sessionId: null,
      error: null,
    });
    expect(client.emitEvent('ready', {})).toBe(false);
    client.dispose();
  });

  it('PageBridgeClient.connect() validates ConnectTarget objects and sets error status on invalid targets', () => {
    const sockets: MockWebSocket[] = [];
    const statuses: PageBridgeStatus[] = [];
    const client = new PageBridgeClient({
      app: 'generic-app',
      version: '0.1.0',
      methods: [],
      events: [],
      onCall: async () => null,
      onStatusChange: (s) => statuses.push(s),
      webSocketFactory: (url) => {
        const ws = new MockWebSocket(url);
        sockets.push(ws);
        return ws;
      },
    });

    // Rejects non-loopback ConnectTarget object and sets error status
    let caughtNonLoopback: unknown;
    try {
      client.connect({
        host: 'evil.com' as any,
        port: 8080,
        pairToken: 'tok',
        wsUrl: 'wss://evil.com/api/gateway/page/ws?pair=tok',
        endpoint: 'evil.com:8080',
      });
    } catch (err) {
      caughtNonLoopback = err;
    }
    expect(caughtNonLoopback).toBeInstanceOf(PageBridgeTargetError);
    expect((caughtNonLoopback as PageBridgeTargetError).code).toBe('NON_LOOPBACK_HOST');
    expect(client.getStatus()).toMatchObject({
      state: 'error',
      endpoint: null,
      sessionId: null,
      error: { code: 'NON_LOOPBACK_HOST' },
    });
    expect(statuses[statuses.length - 1]?.state).toBe('error');
    expect(sockets).toHaveLength(0);

    // Rejects wss:// scheme even with loopback host
    let caughtScheme: unknown;
    try {
      client.connect({
        host: '127.0.0.1',
        port: 8080,
        pairToken: 'tok',
        wsUrl: 'wss://127.0.0.1:8080/api/gateway/page/ws?pair=tok',
        endpoint: '127.0.0.1:8080',
      });
    } catch (err) {
      caughtScheme = err;
    }
    expect(caughtScheme).toBeInstanceOf(PageBridgeTargetError);
    expect((caughtScheme as PageBridgeTargetError).code).toBe('UNSUPPORTED_SCHEME');
    expect(client.getStatus().state).toBe('error');

    // Rejects wrong WS path or mismatched wsUrl
    for (const badObj of [
      {
        host: '127.0.0.1' as const,
        port: 8080,
        pairToken: 'tok',
        wsUrl: 'ws://127.0.0.1:8080/wrong?pair=tok',
        endpoint: '127.0.0.1:8080',
      },
      {
        host: '127.0.0.1' as const,
        port: 8080,
        pairToken: 'tok',
        wsUrl: 'ws://localhost:8080/api/gateway/page/ws?pair=tok',
        endpoint: '127.0.0.1:8080',
      },
    ]) {
      let caught: unknown;
      try {
        client.connect(badObj);
      } catch (err) {
        caught = err;
      }
      expect(caught).toBeInstanceOf(PageBridgeTargetError);
      expect((caught as PageBridgeTargetError).code).toBe('INVALID_TARGET');
      expect(client.getStatus().state).toBe('error');
    }

    // Accepts a valid pre-built ConnectTarget object
    const validTarget = parseConnectTarget('127.0.0.1:8080:tok_ok');
    expect(client.connect(validTarget)).toEqual(validTarget);
    expect(sockets).toHaveLength(1);
    expect(sockets[0].url).toBe('ws://127.0.0.1:8080/api/gateway/page/ws?pair=tok_ok');
    expect(client.getStatus().state).toBe('connecting');

    client.dispose();
  });

  it('extractHashConnectTarget extracts sc_bridge=parent and scrubs it', () => {
    const replaced: string[] = [];
    const win = {
      location: {
        href: 'https://app.example/cell#tab=blocks&sc_bridge=parent',
        hash: '#tab=blocks&sc_bridge=parent',
      },
      history: {
        replaceState: (_d: unknown, _u: string, url?: string | URL | null) => {
          replaced.push(String(url));
        },
      },
    };
    expect(extractHashConnectTarget(win)).toBe('parent');
    expect(replaced).toEqual(['https://app.example/cell#tab=blocks']);
  });

  it('parent transport completes hello retry, welcome, call/result, emitEvent, bridge_closed, and dispose cleanup', async () => {
    vi.useFakeTimers();
    try {
      const listeners = new Map<string, Array<(ev: Event) => void>>();
      const postedToParent: Array<{ msg: unknown; origin: string }> = [];

      const parentWin: PageBridgeParentWindowLike = {
        postMessage(msg: unknown, targetOrigin: string) {
          postedToParent.push({ msg, origin: targetOrigin });
        },
      };

      const targetWin: PageBridgeHostWindowLike = {
        parent: parentWin,
        addEventListener(type: string, fn: (ev: Event) => void) {
          const list = listeners.get(type) ?? [];
          list.push(fn);
          listeners.set(type, list);
        },
        removeEventListener(type: string, fn: (ev: Event) => void) {
          const list = listeners.get(type) ?? [];
          const idx = list.indexOf(fn);
          if (idx >= 0) list.splice(idx, 1);
        },
      };

      const dispatchFromParent = (data: unknown, source: unknown = parentWin, origin = 'https://console.local') => {
        for (const fn of [...(listeners.get('message') ?? [])]) {
          fn({ data, source, origin } as unknown as MessageEvent);
        }
      };

      const statuses: PageBridgeStatus[] = [];
      const client = new PageBridgeClient({
        app: 'generic-app',
        version: '1.2.3',
        title: 'Test App',
        url: 'https://app.example/cell#sc_bridge=parent&tab=blocks',
        methods: [
          { name: 'ping', kind: 'read', summary: 'Ping' },
        ],
        events: [{ name: 'ready', summary: 'Ready' }],
        onCall: async (method, params) => {
          if (method === 'ping') return { pong: params };
          const err = new Error('boom') as Error & { code: string };
          err.code = 'BAD_METHOD';
          throw err;
        },
        onStatusChange: (s) => statuses.push(s),
        targetWindow: targetWin,
        parentWindow: parentWin,
      });

      expect(client.connect('parent')).toBeNull();
      expect(client.getStatus()).toEqual({
        state: 'connecting',
        endpoint: 'parent',
        sessionId: null,
        error: null,
      });
      expect(client.emitEvent('ready', { ignored: true })).toBe(false);

      // Initial hello + 2 retries at 250ms intervals
      expect(postedToParent).toHaveLength(1);
      expect(postedToParent[0]).toEqual({
        msg: {
          type: 'hello',
          protocol: PAGE_BRIDGE_PROTOCOL,
          app: 'generic-app',
          version: '1.2.3',
          title: 'Test App',
          url: 'https://app.example/cell#tab=blocks',
          methods: [{ name: 'ping', kind: 'read', summary: 'Ping' }],
          events: [{ name: 'ready', summary: 'Ready' }],
        },
        origin: '*',
      });

      await vi.advanceTimersByTimeAsync(500);
      expect(postedToParent).toHaveLength(3);

      // Ignores messages from non-parent source or wrong protocol
      dispatchFromParent({ type: 'welcome', protocol: PAGE_BRIDGE_PROTOCOL, sessionId: 'evil' }, {});
      dispatchFromParent({ type: 'welcome', protocol: 'wrong/v1', sessionId: 'evil' }, parentWin);
      expect(client.getStatus().state).toBe('connecting');

      // Welcome stops retries, remembers parentOrigin, and transitions to connected
      dispatchFromParent({
        type: 'welcome',
        protocol: PAGE_BRIDGE_PROTOCOL,
        endpoint: '127.0.0.1:4321',
        sessionId: 'sess-parent-1',
      });
      expect(client.getStatus()).toEqual({
        state: 'connected',
        endpoint: '127.0.0.1:4321',
        sessionId: 'sess-parent-1',
        error: null,
      });
      await vi.advanceTimersByTimeAsync(1000);
      expect(postedToParent).toHaveLength(3);

      // Incoming call -> result posted with remembered origin
      dispatchFromParent({
        type: 'call',
        protocol: PAGE_BRIDGE_PROTOCOL,
        id: 'c1',
        method: 'ping',
        params: { x: 1 },
      });
      await vi.advanceTimersByTimeAsync(0);
      expect(postedToParent[3]).toEqual({
        msg: {
          type: 'result',
          protocol: PAGE_BRIDGE_PROTOCOL,
          id: 'c1',
          ok: true,
          result: { pong: { x: 1 } },
        },
        origin: 'https://console.local',
      });

      // emitEvent -> parent postMessage with remembered origin
      expect(client.emitEvent('ready', { ok: true })).toBe(true);
      expect(postedToParent[4]).toEqual({
        msg: {
          type: 'event',
          protocol: PAGE_BRIDGE_PROTOCOL,
          event: 'ready',
          payload: { ok: true },
        },
        origin: 'https://console.local',
      });

      // bridge_closed with non-1000 transitions to error and cleans up listener
      dispatchFromParent({
        type: 'bridge_closed',
        protocol: PAGE_BRIDGE_PROTOCOL,
        code: 1011,
        reason: 'Relay dropped',
      });
      expect(client.getStatus()).toEqual({
        state: 'error',
        endpoint: '127.0.0.1:4321',
        sessionId: null,
        error: { code: 'CONNECTION_CLOSED', message: 'Relay dropped' },
      });
      expect(listeners.get('message') ?? []).toHaveLength(0);
      expect(client.emitEvent('ready', { afterClose: true })).toBe(false);

      // Reconnect and test clean bridge_closed (1000) -> disconnected
      client.connect('parent');
      dispatchFromParent({
        type: 'welcome',
        protocol: PAGE_BRIDGE_PROTOCOL,
        sessionId: 'sess-parent-2',
      });
      expect(client.getStatus().endpoint).toBe('127.0.0.1');
      dispatchFromParent({
        type: 'bridge_closed',
        protocol: PAGE_BRIDGE_PROTOCOL,
        code: 1000,
      });
      expect(client.getStatus()).toEqual({
        state: 'disconnected',
        endpoint: null,
        sessionId: null,
        error: null,
      });

      // Reconnect and verify dispose() posts disconnect and cleans up timers/listeners
      const beforeReconnectCount = postedToParent.length;
      client.connect('parent');
      dispatchFromParent({
        type: 'welcome',
        protocol: PAGE_BRIDGE_PROTOCOL,
        sessionId: 'sess-parent-3',
      });
      client.dispose();
      expect(listeners.get('message') ?? []).toHaveLength(0);
      expect(postedToParent.slice(beforeReconnectCount)).toContainEqual({
        msg: { type: 'disconnect', protocol: PAGE_BRIDGE_PROTOCOL },
        origin: 'https://console.local',
      });
      expect(statuses.map((s) => s.state)).toContain('connected');
    } finally {
      vi.useRealTimers();
    }
  });

  it('connect("parent") throws INVALID_TARGET and sets error status when parent === window', () => {
    const selfWin: PageBridgeHostWindowLike & PageBridgeParentWindowLike = {
      postMessage: () => {},
      addEventListener: () => {},
      removeEventListener: () => {},
    };
    selfWin.parent = selfWin;

    const client = new PageBridgeClient({
      app: 'generic-app',
      version: '1.0.0',
      methods: [],
      events: [],
      onCall: async () => null,
      targetWindow: selfWin,
    });

    let caught: unknown;
    try {
      client.connect('parent');
    } catch (err) {
      caught = err;
    }
    expect(caught).toBeInstanceOf(PageBridgeTargetError);
    expect((caught as PageBridgeTargetError).code).toBe('INVALID_TARGET');
    expect(client.getStatus()).toEqual({
      state: 'error',
      endpoint: null,
      sessionId: null,
      error: {
        code: 'INVALID_TARGET',
        message: 'Parent window is not available for parent bridge transport.',
      },
    });
    client.dispose();
  });

  it('buildLocalLaunchFallbackUrl handles valid loopback targets, rejects parent/non-loopback/invalid URLs', () => {
    expect(
      buildLocalLaunchFallbackUrl(
        '127.0.0.1:8080:tok_1',
        'https://example.com/app?x=1#sc_bridge=127.0.0.1:8080:tok_1&tab=blocks'
      )
    ).toBe(
      'http://127.0.0.1:8080/api/gateway/page/launch-code?code=127.0.0.1%3A8080%3Atok_1&url=https%3A%2F%2Fexample.com%2Fapp%3Fx%3D1%23tab%3Dblocks'
    );

    expect(
      buildLocalLaunchFallbackUrl('9001:my_tok', 'http://localhost:5173/')
    ).toBe(
      'http://127.0.0.1:9001/api/gateway/page/launch-code?code=127.0.0.1%3A9001%3Amy_tok&url=http%3A%2F%2Flocalhost%3A5173%2F'
    );

    expect(buildLocalLaunchFallbackUrl('parent', 'https://example.com/app')).toBeNull();
    expect(buildLocalLaunchFallbackUrl('evil.com:8080:tok', 'https://example.com/app')).toBeNull();
    expect(buildLocalLaunchFallbackUrl('invalid', 'https://example.com/app')).toBeNull();
    expect(buildLocalLaunchFallbackUrl('127.0.0.1:8080:tok', 'file:///tmp/index.html')).toBeNull();
    expect(buildLocalLaunchFallbackUrl('127.0.0.1:8080:tok', 'not-a-url')).toBeNull();
  });
});

describe('SandboxWorkbench Page Bridge Pairing UI', () => {
  it('contains zero occurrences of the word Playground in UI strings', () => {
    const i18nSrc = fs.readFileSync(path.resolve(process.cwd(), 'src/i18n/index.ts'), 'utf8');
    const wbSrc = fs.readFileSync(
      path.resolve(process.cwd(), 'src/ui/SandboxWorkbench.ts'),
      'utf8'
    );
    expect(i18nSrc.toLowerCase()).not.toContain('playground');
    expect(wbSrc.toLowerCase()).not.toContain('playground');
  });

  it('renders interactive badge, pairing popover, connect/disconnect controls, Escape & outside-click dismissal with focus return', () => {
    const hadDoc = 'document' in globalThis;
    const hadWin = 'window' in globalThis;
    const origDoc = (globalThis as any).document;
    const origWin = (globalThis as any).window;

    interface MockNode {
      tagName: string;
      attrs: Record<string, string>;
      children: Array<MockNode | string>;
      parentElement: MockNode | null;
      listeners: Map<string, Array<(ev: unknown) => void>>;
      value: string;
      disabled: boolean;
      classList: { contains: (c: string) => boolean };
      setAttribute: (k: string, v: string) => void;
      getAttribute: (k: string) => string | null;
      addEventListener: (t: string, fn: (ev: unknown) => void) => void;
      append: (...nodes: Array<MockNode | string>) => void;
      appendChild: (node: MockNode) => MockNode;
      contains: (target: unknown) => boolean;
      focus: () => void;
      click: () => void;
      querySelector: (sel: string) => MockNode | null;
      querySelectorAll: (sel: string) => MockNode[];
      isConnected: boolean;
    }

    let activeEl: MockNode | null = null;
    const docListeners = new Map<string, Array<(ev: unknown) => void>>();
    const bodyRef: { current: MockNode | null } = { current: null };

    const walk = (root: MockNode): MockNode[] => {
      const out: MockNode[] = [root];
      for (const c of root.children) {
        if (typeof c !== 'string') out.push(...walk(c));
      }
      return out;
    };

    const createNode = (tag: string): MockNode => {
      const node: MockNode = {
        tagName: tag.toUpperCase(),
        attrs: {},
        children: [],
        parentElement: null,
        listeners: new Map(),
        value: '',
        disabled: false,
        classList: {
          contains: (cls: string) => (node.attrs.class ?? '').split(/\s+/).includes(cls),
        },
        setAttribute(k: string, v: string) {
          node.attrs[k] = String(v);
        },
        getAttribute(k: string) {
          return k in node.attrs ? node.attrs[k] : null;
        },
        addEventListener(t: string, fn: (ev: unknown) => void) {
          const list = node.listeners.get(t) ?? [];
          list.push(fn);
          node.listeners.set(t, list);
        },
        append(...items: Array<MockNode | string>) {
          for (const it of items) {
            if (typeof it !== 'string') it.parentElement = node;
            node.children.push(it);
          }
        },
        appendChild(child: MockNode) {
          node.append(child);
          return child;
        },
        contains(target: unknown) {
          if (!target || typeof target === 'string') return false;
          return walk(node).includes(target as MockNode);
        },
        focus() {
          activeEl = node;
        },
        click() {
          const ev = {
            type: 'click',
            target: node,
            stopPropagation: () => {},
            preventDefault: () => {},
          };
          for (const fn of node.listeners.get('click') ?? []) fn(ev);
        },
        querySelector(sel: string) {
          return node.querySelectorAll(sel)[0] ?? null;
        },
        querySelectorAll(sel: string) {
          const m = sel.match(/^\[([a-zA-Z0-9_-]+)="([^"]+)"\]$/);
          return walk(node)
            .filter((n) => n !== node)
            .filter((n) => (m ? n.getAttribute(m[1]) === m[2] : false));
        },
        get isConnected() {
          return bodyRef.current ? walk(bodyRef.current).includes(node) : false;
        },
      };
      return node;
    };

    const body = createNode('body');
    bodyRef.current = body;

    (globalThis as any).document = {
      documentElement: { lang: 'en' },
      body,
      get activeElement() {
        return activeEl;
      },
      createElement: createNode,
      createElementNS: (_ns: string, tag: string) => createNode(tag),
      addEventListener(t: string, fn: (ev: unknown) => void) {
        const list = docListeners.get(t) ?? [];
        list.push(fn);
        docListeners.set(t, list);
      },
      removeEventListener(t: string, fn: (ev: unknown) => void) {
        const list = docListeners.get(t) ?? [];
        const idx = list.indexOf(fn);
        if (idx >= 0) list.splice(idx, 1);
      },
    };
    (globalThis as any).window = {
      setTimeout: globalThis.setTimeout.bind(globalThis),
      clearTimeout: globalThis.clearTimeout.bind(globalThis),
    };

    try {
      setLang('en');
      const tpl = getTemplate('template_pcb')!;
      const blocks = defaultBlocksForTemplate('template_pcb');
      const scene = defaultSandboxSceneForTemplate('template_pcb');
      const toggleCalls: boolean[] = [];
      const connectCalls: string[] = [];
      let disconnectCalls = 0;

      const mount = (
        status: PageBridgeStatus,
        popoverOpen: boolean,
        inlineError: string | null = null,
        localLaunchUrl: string | null = null,
        onOpenLocalLaunch?: (url: string) => void
      ): MockNode => {
        const wb = buildSandboxWorkbench({
          templateId: 'template_pcb',
          scene,
          blocks,
          config: { ...tpl.initialConfig, sandboxScene: scene, sandboxBlocks: blocks },
          activeTab: 'blocks',
          disabled: false,
          pageBridge: {
            status,
            popoverOpen,
            draftCode: '',
            inlineError,
            localLaunchUrl,
            onTogglePopover: (open) => toggleCalls.push(open),
            onConnect: (code) => connectCalls.push(code),
            onDisconnect: () => {
              disconnectCalls += 1;
            },
            onOpenLocalLaunch,
          },
          onTabChange: () => {},
          onBlocksChange: () => {},
          onSceneChange: () => {},
          onResetDefaults: () => {},
        }) as unknown as MockNode;
        body.children.length = 0;
        body.append(wb);
        return wb;
      };

      // 1. Disconnected badge
      const wb1 = mount(
        { state: 'disconnected', endpoint: null, sessionId: null, error: null },
        false
      );
      const badge1 = wb1.querySelector('[data-testid="sandbox-bridge-badge"]')!;
      expect(badge1.tagName).toBe('BUTTON');
      expect(badge1.getAttribute('aria-expanded')).toBe('false');
      expect(badge1.getAttribute('aria-haspopup')).toBe('dialog');
      expect(wb1.querySelector('[data-testid="sandbox-bridge-popover"]')).toBeNull();
      badge1.click();
      expect(toggleCalls).toEqual([true]);

      // 2. Open popover in error state -> input + connect + inline error
      const wb2 = mount(
        {
          state: 'error',
          endpoint: null,
          sessionId: null,
          error: { code: 'NON_LOOPBACK_HOST', message: 'Non-loopback rejected' },
        },
        true,
        'Only loopback hosts are allowed'
      );
      const badge2 = wb2.querySelector('[data-testid="sandbox-bridge-badge"]')!;
      expect(badge2.getAttribute('aria-expanded')).toBe('true');
      const input2 = wb2.querySelector('[data-testid="bridge-code-input"]')!;
      expect(input2.getAttribute('placeholder')).toBe('127.0.0.1:8080:token');
      expect(t('sandbox.bridge.codePlaceholder')).toBe('127.0.0.1:8080:token');
      expect(t('sandbox.bridge.errorInvalidTarget')).toContain('127.0.0.1:8080:token');
      setLang('zh');
      expect(t('sandbox.bridge.codePlaceholder')).toBe('127.0.0.1:8080:token');
      expect(t('sandbox.bridge.errorInvalidTarget')).toContain('127.0.0.1:8080:token');
      setLang('en');
      const err2 = wb2.querySelector('[data-testid="bridge-inline-error"]')!;
      expect(err2.children.join('')).toContain('Only loopback hosts');
      input2.value = '127.0.0.1:8080:my_tok';
      wb2.querySelector('[data-testid="bridge-connect-btn"]')!.click();
      expect(connectCalls).toEqual(['127.0.0.1:8080:my_tok']);

      // 3. Escape closes popover, removes doc listeners, returns focus to badge
      input2.focus();
      for (const fn of [...(docListeners.get('keydown') ?? [])]) {
        fn({ key: 'Escape', preventDefault: () => {}, stopPropagation: () => {} });
      }
      expect(toggleCalls).toEqual([true, false]);
      expect(activeEl).toBe(badge2);
      expect(docListeners.get('keydown') ?? []).toHaveLength(0);
      expect(docListeners.get('pointerdown') ?? []).toHaveLength(0);

      // 4. Click outside closes popover and returns focus to badge
      const wb3 = mount(
        {
          state: 'connected',
          endpoint: '127.0.0.1:8080',
          sessionId: 'sess-abcdef99',
          error: null,
        },
        true
      );
      const badge3 = wb3.querySelector('[data-testid="sandbox-bridge-badge"]')!;
      expect(
        wb3.querySelector('[data-testid="sandbox-bridge-session-badge"]')!.children.join('')
      ).toBe('sess-abc');
      expect(wb3.querySelector('[data-testid="bridge-session-id"]')!.children.join('')).toBe(
        'sess-abcdef99'
      );
      wb3.querySelector('[data-testid="bridge-disconnect-btn"]')!.click();
      expect(disconnectCalls).toBe(1);

      for (const fn of [...(docListeners.get('pointerdown') ?? [])]) {
        fn({ target: body });
      }
      expect(toggleCalls).toEqual([true, false, false]);
      expect(activeEl).toBe(badge3);
      expect(docListeners.get('keydown') ?? []).toHaveLength(0);
      expect(docListeners.get('pointerdown') ?? []).toHaveLength(0);

      // 5. Error state with localLaunchUrl renders Local Bridge fallback button and triggers callback
      const openedUrls: string[] = [];
      const fallbackUrl =
        'http://127.0.0.1:8080/api/gateway/page/launch-code?code=127.0.0.1%3A8080%3Amy_tok&url=https%3A%2F%2Fapp.example%2F';
      const wb4 = mount(
        {
          state: 'error',
          endpoint: '127.0.0.1:8080',
          sessionId: null,
          error: { code: 'CONNECTION_ERROR', message: 'Failed to connect' },
        },
        true,
        'Failed to connect',
        fallbackUrl,
        (url) => openedUrls.push(url)
      );
      const localBtn = wb4.querySelector('[data-testid="bridge-local-launch-btn"]');
      expect(localBtn).not.toBeNull();
      localBtn!.click();
      expect(openedUrls).toEqual([fallbackUrl]);
    } finally {
      if (hadDoc) (globalThis as any).document = origDoc;
      else delete (globalThis as any).document;
      if (hadWin) (globalThis as any).window = origWin;
      else delete (globalThis as any).window;
    }
  });

  it('rejects cross-origin and unknown-source postMessage RPCs, pins emitEvent origin, and clones assets cleanly', async () => {
    const listeners = new Map<string, Array<(ev: unknown) => void>>();
    const parentPosts: Array<{ msg: unknown; origin: string }> = [];
    const replyPosts: Array<{ msg: unknown; origin: string }> = [];
    const calls: string[] = [];

    const parentWin = {
      postMessage(msg: unknown, origin: string) {
        parentPosts.push({ msg, origin });
      },
    };
    const mockWin = {
      parent: parentWin,
      location: { origin: 'https://local.test', href: 'https://local.test/?sandbox=1' },
      addEventListener(type: string, fn: (ev: unknown) => void) {
        const list = listeners.get(type) ?? [];
        list.push(fn);
        listeners.set(type, list);
      },
      removeEventListener(type: string, fn: (ev: unknown) => void) {
        const list = listeners.get(type);
        if (!list) return;
        const idx = list.indexOf(fn);
        if (idx >= 0) list.splice(idx, 1);
      },
      postMessage(msg: unknown, origin: string) {
        parentPosts.push({ msg, origin });
      },
    } as unknown as Window;

    const controller: SandboxBridgeController = {
      getState: () => ({
        mode: 'sandbox',
        templateId: 'template_pcb',
        scene: defaultSandboxSceneForTemplate('template_pcb'),
        blocks: defaultBlocksForTemplate('template_pcb'),
        config: { ...getTemplate('template_pcb')!.initialConfig },
        lastResult: null,
        capabilities: getTemplateSandboxCapabilities('template_pcb'),
      }),
      applyPatch: async () => ({ ok: true }),
      importCustomAsset: async () => {
        calls.push('importCustomAsset');
        return { ok: true };
      },
      clearCustomAsset: async () => {
        calls.push('clearCustomAsset');
        return { ok: true };
      },
      listArmdSandboxPacks: async () => {
        calls.push('listArmdSandboxPacks');
        return { ok: true, scenes: [] };
      },
      loadArmdSandboxScene: async () => {
        calls.push('loadArmdSandboxScene');
        return { ok: true };
      },
      runTest: async () => ({} as EpisodeRunResult),
      runBatch: async () => ({}),
      reset: async () => ({} as SandboxStateSnapshot),
      exportArtifact: () => ({} as SandboxArtifactExport),
    };

    const bridge = installSandboxBridge(controller, mockWin, { autoConnect: false });
    const dispatchMsg = async (origin: string, source: unknown, method: string) => {
      replyPosts.length = 0;
      const ev = {
        origin,
        source,
        data: { protocol: SANDBOX_BRIDGE_PROTOCOL, id: `id_${method}`, method, params: {} },
      };
      for (const fn of [...(listeners.get('message') ?? [])]) fn(ev);
      await new Promise((r) => setTimeout(r, 0));
    };

    const foreignSource = {
      postMessage(msg: unknown, origin: string) {
        replyPosts.push({ msg, origin });
      },
    };

    // 1. Cross-origin and foreign/null source requests must be silently dropped
    for (const method of ['listArmdSandboxPacks', 'importCustomAsset', 'loadArmdSandboxScene', 'clearCustomAsset']) {
      await dispatchMsg('https://evil.example', parentWin, method);
      expect(replyPosts).toHaveLength(0);
      await dispatchMsg('https://local.test', foreignSource, method);
      expect(replyPosts).toHaveLength(0);
      await dispatchMsg('https://local.test', null, method);
      expect(replyPosts).toHaveLength(0);
    }
    expect(calls).toHaveLength(0);

    // 2. Authorized same-origin parent succeeds and replies strictly to 'https://local.test'
    const replyParent = {
      postMessage(msg: unknown, origin: string) {
        replyPosts.push({ msg, origin });
      },
    };
    (mockWin as any).opener = replyParent;
    await dispatchMsg('https://local.test', replyParent, 'listArmdSandboxPacks');
    expect(calls).toEqual(['listArmdSandboxPacks']);
    expect(replyPosts).toHaveLength(1);
    expect(replyPosts[0].origin).toBe('https://local.test');

    // 3. emitEvent posts with 'https://local.test' (never '*')
    parentPosts.length = 0;
    bridge.emitEvent('stateChanged', { templateId: 'template_pcb' });
    expect(parentPosts).toHaveLength(1);
    expect(parentPosts[0].origin).toBe('https://local.test');
    bridge.dispose();

    // 4. cloneCustomSandboxAsset detaches nested arrays/objects & requiredHardwareIo
    const origAsset = {
      format: 'rebot-sandbox-asset/v1' as const,
      id: 'detached_cell',
      name: 'Detached Cell',
      baseTemplateId: 'template_pcb' as const,
      robot: 'b601dm' as const,
      toolId: 'suction',
      requiredHardwareIo: ['vacuum'],
      keepoutBoxes: [
        { name: 'guard', min: [0.15, -0.02, 0.0] as [number, number, number], max: [0.25, 0.02, 0.05] as [number, number, number] },
      ],
    };
    const cloned = cloneCustomSandboxAsset(origAsset)!;
    cloned.keepoutBoxes![0].min[0] = 0.99;
    cloned.requiredHardwareIo![0] = 'spindle_rpm';
    expect(origAsset.keepoutBoxes[0].min[0]).toBe(0.15);
    expect(origAsset.requiredHardwareIo).toEqual(['vacuum']);

    // 5. normalizeArmdHttpUrl rejects non-http/credential URLs while accepting valid LAN http/https URLs (default 8765 & explicit :8080/subpath)
    expect(normalizeArmdHttpUrl('http://192.168.42.1:8765')).toMatchObject({
      ok: true,
      url: 'http://192.168.42.1:8765/',
    });
    expect(normalizeArmdHttpUrl('http://192.168.42.1:8080/proxy?token=1')).toMatchObject({
      ok: true,
      url: 'http://192.168.42.1:8080/proxy/',
    });
    expect(normalizeArmdHttpUrl('http://192.168.42.1:8080')).toMatchObject({
      ok: true,
      url: 'http://192.168.42.1:8080/',
    });
    expect(normalizeArmdHttpUrl('javascript:alert(1)').ok).toBe(false);
    expect(normalizeArmdHttpUrl('http://user:pass@192.168.42.1:8765').ok).toBe(false);

    // 6. SANDBOX_BRIDGE_METHODS armd schemas/examples use 8765 while PageBridge pairing gateway keeps :8080
    const listPacks = SANDBOX_BRIDGE_METHODS.find((m) => m.name === 'listArmdSandboxPacks')!;
    const loadScene = SANDBOX_BRIDGE_METHODS.find((m) => m.name === 'loadArmdSandboxScene')!;
    expect(listPacks.inputSchema.properties.armdUrl.description).toContain('http://192.168.42.1:8765');
    expect(listPacks.examples).toEqual([{ armdUrl: 'http://127.0.0.1:8765' }]);
    expect(loadScene.examples).toEqual([{ sceneId: 'pcb_suction', armdUrl: 'http://127.0.0.1:8765' }]);

    expect(parseConnectTarget('127.0.0.1:8080:tok_check')).toMatchObject({
      port: 8080,
      wsUrl: 'ws://127.0.0.1:8080/api/gateway/page/ws?pair=tok_check',
    });

    // 6. exportArtifact deep-clones deployProfile.poses so external mutation never leaks to state.config.taughtPoses (Medium #16)
    const ctrl = makeTestController();
    await ctrl.applyPatch({
      templateId: 'template_pcb',
      blocks: [
        { id: 'd1', kind: 'detect', vision: 'yolo', targetLabel: 'pcb' },
        { id: 'p1', kind: 'pick' },
        { id: 'pl1', kind: 'place', target: 'primary' },
      ],
    });
    const stBefore = ctrl.getState();
    stBefore.config.taughtPoses = { scan: [0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0] };
    const artifact = ctrl.exportArtifact();
    artifact.deployProfile.poses.scan[0] = 99;
    expect(stBefore.config.taughtPoses.scan[0]).toBe(0.1);
  });
});
