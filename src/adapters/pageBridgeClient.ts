/**
 * Domain-agnostic `sensecraft-page/v1` WebSocket Page Bridge client.
 * Connects a browser page to a local loopback gateway and exposes typed RPC
 * method descriptors and event forwarding.
 */

export const PAGE_BRIDGE_PROTOCOL = 'sensecraft-page/v1' as const;
export const PAGE_BRIDGE_WS_PATH = '/api/gateway/page/ws' as const;
export const PAGE_BRIDGE_HASH_PARAM = 'sc_bridge' as const;

export type PageBridgeMethodKind = 'read' | 'write' | 'action';

export interface PageBridgeMethodDescriptor {
  name: string;
  kind: PageBridgeMethodKind;
  summary: string;
  inputSchema?: Record<string, unknown>;
  examples?: unknown[];
  timeoutMs?: number;
}

export interface PageBridgeEventDescriptor {
  name: string;
  summary: string;
  payloadSchema?: Record<string, unknown>;
}

export interface PageBridgeError {
  code: string;
  message: string;
}

export type PageBridgeTargetErrorCode =
  | 'INVALID_TARGET'
  | 'NON_LOOPBACK_HOST'
  | 'INVALID_PORT'
  | 'EMPTY_TOKEN'
  | 'UNSUPPORTED_SCHEME';

export class PageBridgeTargetError extends Error {
  readonly code: PageBridgeTargetErrorCode;

  constructor(code: PageBridgeTargetErrorCode, message: string) {
    super(message);
    this.code = code;
    this.name = 'PageBridgeTargetError';
  }
}

export type LoopbackHost = '127.0.0.1' | 'localhost' | '[::1]';

export interface ConnectTarget {
  host: LoopbackHost;
  port: number;
  pairToken: string;
  wsUrl: string;
  endpoint: string;
}

export type PageBridgeConnectionState = 'disconnected' | 'connecting' | 'connected' | 'error';

export interface PageBridgeStatus {
  state: PageBridgeConnectionState;
  endpoint: string | null;
  sessionId: string | null;
  error: PageBridgeError | null;
}

export interface PageBridgeWebSocketLike {
  readonly readyState: number;
  onopen: ((ev: unknown) => void) | null;
  onmessage: ((ev: { data?: unknown }) => void) | null;
  onerror: ((ev: unknown) => void) | null;
  onclose: ((ev: { code?: number; reason?: string }) => void) | null;
  send(data: string): void;
  close(code?: number, reason?: string): void;
}

export type PageBridgeWebSocketFactory = (url: string) => PageBridgeWebSocketLike;

export interface PageBridgeParentWindowLike {
  postMessage: (message: unknown, targetOrigin: string) => void;
}

export interface PageBridgeHostWindowLike {
  parent?: PageBridgeParentWindowLike | null;
  addEventListener: (type: string, listener: (ev: Event) => void) => void;
  removeEventListener: (type: string, listener: (ev: Event) => void) => void;
}

export interface PageBridgeClientOptions {
  app: string;
  version: string;
  title?: string | (() => string);
  url?: string | (() => string);
  methods: PageBridgeMethodDescriptor[];
  events: PageBridgeEventDescriptor[];
  onCall: (method: string, params: unknown) => Promise<unknown> | unknown;
  onStatusChange?: (status: PageBridgeStatus) => void;
  webSocketFactory?: PageBridgeWebSocketFactory;
  targetWindow?: PageBridgeHostWindowLike;
  hostWindow?: PageBridgeHostWindowLike;
  parentWindow?: PageBridgeParentWindowLike | null;
}

export interface HashWindowLike {
  location?: {
    hash?: string;
    href?: string;
    pathname?: string;
    search?: string;
  };
  history?: {
    replaceState?: (data: unknown, unused: string, url?: string | URL | null) => void;
  };
}

const WS_OPEN = 1;
const PARENT_HELLO_RETRY_MS = 250;
const PARENT_HELLO_MAX_RETRIES = 10;

interface ParentTransportState {
  hostWindow: PageBridgeHostWindowLike;
  parentWindow: PageBridgeParentWindowLike;
  targetOrigin: string;
  retryTimer: ReturnType<typeof setTimeout> | null;
  helloAcknowledged: boolean;
  listener: (ev: Event) => void;
}

function isRecord(value: unknown): value is Record<string, unknown> {
  return typeof value === 'object' && value !== null;
}

function normalizeLoopbackHost(rawHost: string): LoopbackHost | null {
  const lower = rawHost.trim().toLowerCase();
  if (lower === '127.0.0.1') return '127.0.0.1';
  if (lower === 'localhost') return 'localhost';
  if (lower === '::1' || lower === '[::1]') return '[::1]';
  return null;
}

function parseStrictPort(rawPort: string): number {
  const trimmed = rawPort.trim();
  if (!/^\d+$/.test(trimmed)) {
    throw new PageBridgeTargetError(
      'INVALID_PORT',
      `Invalid port '${rawPort}': expected an integer between 1 and 65535.`
    );
  }
  const port = Number(trimmed);
  if (!Number.isInteger(port) || port < 1 || port > 65535) {
    throw new PageBridgeTargetError(
      'INVALID_PORT',
      `Port '${rawPort}' is out of range (1-65535).`
    );
  }
  return port;
}

function validatePairToken(rawToken: string): string {
  const token = rawToken.trim();
  if (!token) {
    throw new PageBridgeTargetError('EMPTY_TOKEN', 'Pairing token must not be empty.');
  }
  if (/\s/.test(token)) {
    throw new PageBridgeTargetError('INVALID_TARGET', 'Pairing token must not contain whitespace.');
  }
  return token;
}

function buildConnectTarget(host: LoopbackHost, port: number, pairToken: string): ConnectTarget {
  const endpoint = `${host}:${port}`;
  const wsUrl = `ws://${endpoint}${PAGE_BRIDGE_WS_PATH}?pair=${encodeURIComponent(pairToken)}`;
  return { host, port, pairToken, wsUrl, endpoint };
}

/**
 * Parse and validate a pairing target string.
 * Accepted formats:
 * - `127.0.0.1:<port>:<pair_token>`
 * - `localhost:<port>:<pair_token>`
 * - `[::1]:<port>:<pair_token>`
 * - `<port>:<pair_token>` (defaults to `127.0.0.1`)
 * - `ws://127.0.0.1:<port>/api/gateway/page/ws?pair=<token>` (also `localhost` / `[::1]`)
 */
export function parseConnectTarget(input: string): ConnectTarget {
  if (typeof input !== 'string') {
    throw new PageBridgeTargetError('INVALID_TARGET', 'Connect target must be a string.');
  }
  const trimmed = input.trim();
  if (!trimmed) {
    throw new PageBridgeTargetError('INVALID_TARGET', 'Connect target must not be empty.');
  }

  if (trimmed.includes('://')) {
    let parsed: URL;
    try {
      parsed = new URL(trimmed);
    } catch {
      throw new PageBridgeTargetError('INVALID_TARGET', 'Malformed WebSocket connect URL.');
    }

    const host = normalizeLoopbackHost(parsed.hostname);
    if (!host) {
      throw new PageBridgeTargetError(
        'NON_LOOPBACK_HOST',
        `Refusing non-loopback host '${parsed.hostname || '(empty)'}'.`
      );
    }
    if (parsed.protocol !== 'ws:') {
      throw new PageBridgeTargetError(
        'UNSUPPORTED_SCHEME',
        `Unsupported URL scheme '${parsed.protocol}'; only ws:// is allowed.`
      );
    }
    if (parsed.username || parsed.password) {
      throw new PageBridgeTargetError('INVALID_TARGET', 'Credentials in WebSocket URL are not allowed.');
    }
    if (!parsed.port) {
      throw new PageBridgeTargetError('INVALID_PORT', 'WebSocket connect URL must include an explicit port.');
    }
    const port = parseStrictPort(parsed.port);
    if (parsed.pathname !== PAGE_BRIDGE_WS_PATH) {
      throw new PageBridgeTargetError(
        'INVALID_TARGET',
        `Unexpected WebSocket path '${parsed.pathname}'; expected '${PAGE_BRIDGE_WS_PATH}'.`
      );
    }
    const rawPair = parsed.searchParams.get('pair') ?? '';
    const pairToken = validatePairToken(rawPair);
    return buildConnectTarget(host, port, pairToken);
  }

  // <port>:<pair_token> (defaults to 127.0.0.1)
  const portOnlyMatch = /^(\d+):(.*)$/.exec(trimmed);
  if (portOnlyMatch) {
    const port = parseStrictPort(portOnlyMatch[1]);
    const pairToken = validatePairToken(portOnlyMatch[2]);
    return buildConnectTarget('127.0.0.1', port, pairToken);
  }

  // [<ipv6>]:<port>:<pair_token>
  const bracketedMatch = /^\[([^\]]+)\]:([^:]+):(.*)$/.exec(trimmed);
  if (bracketedMatch) {
    const host = normalizeLoopbackHost(bracketedMatch[1]);
    if (!host) {
      throw new PageBridgeTargetError(
        'NON_LOOPBACK_HOST',
        `Refusing non-loopback host '[${bracketedMatch[1]}]'.`
      );
    }
    const port = parseStrictPort(bracketedMatch[2]);
    const pairToken = validatePairToken(bracketedMatch[3]);
    return buildConnectTarget(host, port, pairToken);
  }

  // <host>:<port>:<pair_token>
  const hostPortTokenMatch = /^([^:]+):([^:]+):(.*)$/.exec(trimmed);
  if (hostPortTokenMatch) {
    const host = normalizeLoopbackHost(hostPortTokenMatch[1]);
    if (!host) {
      throw new PageBridgeTargetError(
        'NON_LOOPBACK_HOST',
        `Refusing non-loopback host '${hostPortTokenMatch[1]}'.`
      );
    }
    const port = parseStrictPort(hostPortTokenMatch[2]);
    const pairToken = validatePairToken(hostPortTokenMatch[3]);
    return buildConnectTarget(host, port, pairToken);
  }

  throw new PageBridgeTargetError(
    'INVALID_TARGET',
    'Invalid pairing target; expected <host>:<port>:<token>, <port>:<token>, or ws:// loopback URL.'
  );
}

/**
 * Strip `sc_bridge` from a URL's fragment without disturbing other hash params.
 */
export function stripBridgeHashFromUrl(rawUrl: string): string {
  if (!rawUrl) return '';
  const hashIdx = rawUrl.indexOf('#');
  if (hashIdx < 0) return rawUrl;
  const base = rawUrl.slice(0, hashIdx);
  const rawHash = rawUrl.slice(hashIdx + 1);
  if (!rawHash) return base;
  const parts = rawHash.split('&').filter((p) => p.length > 0);
  const kept = parts.filter(
    (p) => p !== PAGE_BRIDGE_HASH_PARAM && !p.startsWith(`${PAGE_BRIDGE_HASH_PARAM}=`)
  );
  return kept.length > 0 ? `${base}#${kept.join('&')}` : base;
}

/**
 * Detect `sc_bridge=<connect_code>` in `location.hash` and scrub it immediately
 * via `history.replaceState` so the single-use pair token is removed from the URL bar.
 */
export function extractHashConnectTarget(
  targetWindow: HashWindowLike | undefined = typeof window !== 'undefined' ? window : undefined
): string | null {
  const loc = targetWindow?.location;
  if (!loc || typeof loc.hash !== 'string' || !loc.hash) return null;

  const rawHash = loc.hash.startsWith('#') ? loc.hash.slice(1) : loc.hash;
  if (!rawHash) return null;

  const parts = rawHash.split('&').filter((p) => p.length > 0);
  let foundValue: string | null = null;
  const kept: string[] = [];

  for (const part of parts) {
    if (part === PAGE_BRIDGE_HASH_PARAM || part.startsWith(`${PAGE_BRIDGE_HASH_PARAM}=`)) {
      const eqIdx = part.indexOf('=');
      const rawVal = eqIdx >= 0 ? part.slice(eqIdx + 1) : '';
      if (foundValue === null) {
        try {
          foundValue = decodeURIComponent(rawVal);
        } catch {
          foundValue = rawVal;
        }
      }
      continue;
    }
    kept.push(part);
  }

  if (foundValue === null) return null;

  const nextHash = kept.length > 0 ? `#${kept.join('&')}` : '';
  let cleanedUrl: string;
  if (typeof loc.href === 'string' && loc.href.length > 0) {
    const hashIdx = loc.href.indexOf('#');
    const baseHref = hashIdx >= 0 ? loc.href.slice(0, hashIdx) : loc.href;
    cleanedUrl = `${baseHref}${nextHash}`;
  } else {
    cleanedUrl = `${loc.pathname ?? ''}${loc.search ?? ''}${nextHash}`;
  }

  try {
    targetWindow?.history?.replaceState?.(null, '', cleanedUrl);
  } catch {
    /* ignore SecurityError in restricted frames */
  }

  const trimmed = foundValue.trim();
  return trimmed.length > 0 ? trimmed : null;
}

function resolveStringField(value: string | (() => string) | undefined): string {
  if (typeof value === 'function') {
    try {
      return value() ?? '';
    } catch {
      return '';
    }
  }
  return value ?? '';
}

function validateConnectTargetObject(rawTarget: ConnectTarget): ConnectTarget {
  if (!isRecord(rawTarget)) {
    throw new PageBridgeTargetError(
      'INVALID_TARGET',
      'Connect target must be a string or ConnectTarget object.'
    );
  }
  if (typeof rawTarget.host !== 'string') {
    throw new PageBridgeTargetError('INVALID_TARGET', 'Connect target host must be a string.');
  }
  const host = normalizeLoopbackHost(rawTarget.host);
  if (!host) {
    throw new PageBridgeTargetError(
      'NON_LOOPBACK_HOST',
      `Refusing non-loopback host '${rawTarget.host || '(empty)'}'.`
    );
  }
  if (typeof rawTarget.port !== 'number') {
    throw new PageBridgeTargetError(
      'INVALID_PORT',
      `Invalid port '${String(rawTarget.port)}': expected an integer between 1 and 65535.`
    );
  }
  const port = parseStrictPort(String(rawTarget.port));
  const pairToken = validatePairToken(
    typeof rawTarget.pairToken === 'string' ? rawTarget.pairToken : ''
  );

  if (typeof rawTarget.wsUrl !== 'string' || !rawTarget.wsUrl.includes('://')) {
    throw new PageBridgeTargetError(
      'INVALID_TARGET',
      'Connect target wsUrl must be a ws:// loopback URL.'
    );
  }
  const wsTarget = parseConnectTarget(rawTarget.wsUrl);
  if (
    wsTarget.host !== host ||
    wsTarget.port !== port ||
    wsTarget.pairToken !== pairToken
  ) {
    throw new PageBridgeTargetError(
      'INVALID_TARGET',
      'ConnectTarget fields do not match wsUrl.'
    );
  }
  if (
    typeof rawTarget.endpoint !== 'string' ||
    rawTarget.endpoint.trim().toLowerCase() !== wsTarget.endpoint
  ) {
    throw new PageBridgeTargetError(
      'INVALID_TARGET',
      'ConnectTarget endpoint does not match normalized host and port.'
    );
  }

  return wsTarget;
}

/**
 * Build an HTTP local-bridge launch-code fallback URL when an HTTPS page cannot
 * reach a loopback WebSocket directly. Returns `null` for `'parent'`, invalid,
 * or non-loopback targets, or non-HTTP(S) page URLs.
 */
export function buildLocalLaunchFallbackUrl(
  rawTarget: string | ConnectTarget,
  currentUrl: string
): string | null {
  if (typeof rawTarget === 'string' && rawTarget.trim() === 'parent') {
    return null;
  }

  let target: ConnectTarget;
  try {
    target =
      typeof rawTarget === 'string'
        ? parseConnectTarget(rawTarget)
        : validateConnectTargetObject(rawTarget);
  } catch {
    return null;
  }

  if (typeof currentUrl !== 'string' || !currentUrl.trim()) {
    return null;
  }
  let parsedUrl: URL;
  try {
    parsedUrl = new URL(currentUrl);
  } catch {
    return null;
  }
  if (parsedUrl.protocol !== 'http:' && parsedUrl.protocol !== 'https:') {
    return null;
  }

  const cleanUrl = stripBridgeHashFromUrl(currentUrl);
  const code = `${target.endpoint}:${target.pairToken}`;
  return `http://${target.endpoint}/api/gateway/page/launch-code?code=${encodeURIComponent(code)}&url=${encodeURIComponent(cleanUrl)}`;
}

function defaultWebSocketFactory(url: string): PageBridgeWebSocketLike {
  const Ctor = (globalThis as { WebSocket?: new (u: string) => PageBridgeWebSocketLike }).WebSocket;
  if (typeof Ctor !== 'function') {
    throw new Error('WebSocket constructor is not available in this environment.');
  }
  return new Ctor(url);
}

export class PageBridgeClient {
  private readonly options: PageBridgeClientOptions;
  private readonly statusListeners = new Set<(status: PageBridgeStatus) => void>();
  private ws: PageBridgeWebSocketLike | null = null;
  private parentTransport: ParentTransportState | null = null;
  private manualDisconnect = false;
  private disposed = false;
  private status: PageBridgeStatus = {
    state: 'disconnected',
    endpoint: null,
    sessionId: null,
    error: null,
  };

  constructor(options: PageBridgeClientOptions) {
    this.options = options;
    if (options.onStatusChange) {
      this.statusListeners.add(options.onStatusChange);
      try {
        options.onStatusChange(this.getStatus());
      } catch {
        // Isolate subscriber errors.
      }
    }
  }

  getStatus(): PageBridgeStatus {
    return {
      ...this.status,
      error: this.status.error ? { ...this.status.error } : null,
    };
  }

  onStatusChange(cb: (status: PageBridgeStatus) => void): () => void {
    if (typeof cb !== 'function') return () => {};
    this.statusListeners.add(cb);
    try {
      cb(this.getStatus());
    } catch {
      // Isolate subscriber errors.
    }
    return () => {
      this.statusListeners.delete(cb);
    };
  }

  connect(rawTarget: string | ConnectTarget): ConnectTarget | null {
    if (this.disposed) {
      throw new Error('PageBridgeClient has been disposed.');
    }

    if (typeof rawTarget === 'string' && rawTarget.trim() === 'parent') {
      this.connectParentTransport();
      return null;
    }

    let target: ConnectTarget;
    try {
      target =
        typeof rawTarget === 'string'
          ? parseConnectTarget(rawTarget)
          : validateConnectTargetObject(rawTarget);
    } catch (err) {
      const code =
        err instanceof PageBridgeTargetError ? err.code : 'INVALID_TARGET';
      const message = err instanceof Error ? err.message : String(err);
      this.setStatus({
        state: 'error',
        endpoint: null,
        sessionId: null,
        error: { code, message },
      });
      throw err;
    }

    this.closeCurrentTransport(true);
    this.manualDisconnect = false;

    const factory = this.options.webSocketFactory ?? defaultWebSocketFactory;
    let ws: PageBridgeWebSocketLike;
    try {
      ws = factory(target.wsUrl);
    } catch (err) {
      const message = err instanceof Error ? err.message : String(err);
      this.setStatus({
        state: 'error',
        endpoint: target.endpoint,
        sessionId: null,
        error: { code: 'WEBSOCKET_UNAVAILABLE', message },
      });
      throw err;
    }

    this.ws = ws;
    this.setStatus({
      state: 'connecting',
      endpoint: target.endpoint,
      sessionId: null,
      error: null,
    });

    ws.onopen = () => {
      if (this.ws !== ws || this.disposed) return;
      this.sendJson(ws, this.buildHelloFrame());
    };

    ws.onmessage = (ev) => {
      if (this.ws !== ws || this.disposed) return;
      this.handleMessage(ws, ev?.data);
    };

    ws.onerror = () => {
      if (this.ws !== ws || this.disposed || this.manualDisconnect) return;
      this.setStatus({
        state: 'error',
        endpoint: target.endpoint,
        sessionId: null,
        error: {
          code: 'CONNECTION_ERROR',
          message: `Failed to connect to ${target.endpoint}.`,
        },
      });
    };

    ws.onclose = (ev) => {
      if (this.ws !== ws) return;
      this.ws = null;
      if (this.disposed) return;
      if (this.manualDisconnect) {
        this.manualDisconnect = false;
        this.setStatus({
          state: 'disconnected',
          endpoint: null,
          sessionId: null,
          error: null,
        });
        return;
      }

      if (this.status.state === 'error' && this.status.error) {
        return;
      }

      const code = typeof ev?.code === 'number' ? ev.code : undefined;
      const reason = typeof ev?.reason === 'string' && ev.reason ? ev.reason : '';
      if (this.status.state === 'connected' && code === 1000) {
        this.setStatus({
          state: 'disconnected',
          endpoint: null,
          sessionId: null,
          error: null,
        });
        return;
      }

      this.setStatus({
        state: 'error',
        endpoint: target.endpoint,
        sessionId: null,
        error: {
          code: 'CONNECTION_CLOSED',
          message: reason || `Connection closed${code !== undefined ? ` (${code})` : ''}.`,
        },
      });
    };

    return target;
  }

  disconnect(): void {
    this.manualDisconnect = true;
    this.closeCurrentTransport(true);
    this.setStatus({
      state: 'disconnected',
      endpoint: null,
      sessionId: null,
      error: null,
    });
  }

  emitEvent(event: string, payload: unknown): boolean {
    if (this.disposed) {
      return false;
    }
    const frame = {
      type: 'event',
      protocol: PAGE_BRIDGE_PROTOCOL,
      event,
      payload,
    };
    if (this.parentTransport) {
      if (this.status.state !== 'connected') {
        return false;
      }
      try {
        this.parentTransport.parentWindow.postMessage(frame, this.parentTransport.targetOrigin);
        return true;
      } catch {
        return false;
      }
    }
    if (!this.ws || this.ws.readyState !== WS_OPEN) {
      return false;
    }
    return this.sendJson(this.ws, frame);
  }

  dispose(): void {
    if (this.disposed) return;
    this.disposed = true;
    this.manualDisconnect = true;
    this.closeCurrentTransport(true);
    this.status = {
      state: 'disconnected',
      endpoint: null,
      sessionId: null,
      error: null,
    };
    this.statusListeners.clear();
  }

  private buildHelloFrame(): Record<string, unknown> {
    return {
      type: 'hello',
      protocol: PAGE_BRIDGE_PROTOCOL,
      app: this.options.app,
      version: this.options.version,
      title: resolveStringField(this.options.title),
      url: stripBridgeHashFromUrl(resolveStringField(this.options.url)),
      methods: this.options.methods,
      events: this.options.events,
    };
  }

  private connectParentTransport(): void {
    const hostWindow =
      this.options.targetWindow ??
      this.options.hostWindow ??
      (typeof window !== 'undefined'
        ? (window as unknown as PageBridgeHostWindowLike)
        : undefined);
    const parentWindow =
      this.options.parentWindow !== undefined
        ? this.options.parentWindow
        : (hostWindow?.parent ?? null);
    const hasParent = Boolean(
      hostWindow &&
        typeof hostWindow.addEventListener === 'function' &&
        typeof hostWindow.removeEventListener === 'function' &&
        parentWindow &&
        parentWindow !== (hostWindow as unknown) &&
        typeof parentWindow.postMessage === 'function'
    );

    if (!hasParent || !hostWindow || !parentWindow) {
      const message = 'Parent window is not available for parent bridge transport.';
      this.setStatus({
        state: 'error',
        endpoint: null,
        sessionId: null,
        error: { code: 'INVALID_TARGET', message },
      });
      throw new PageBridgeTargetError('INVALID_TARGET', message);
    }

    this.closeCurrentTransport(true);
    this.manualDisconnect = false;

    const transport: ParentTransportState = {
      hostWindow,
      parentWindow,
      targetOrigin: '*',
      retryTimer: null,
      helloAcknowledged: false,
      listener: () => {},
    };

    transport.listener = (rawEv: Event) => {
      if (this.parentTransport !== transport || this.disposed) return;
      const ev = rawEv as MessageEvent;
      if (
        ev.source !== parentWindow ||
        !isRecord(ev.data) ||
        ev.data.protocol !== PAGE_BRIDGE_PROTOCOL ||
        typeof ev.data.type !== 'string'
      ) {
        return;
      }
      this.handleParentMessage(transport, ev, ev.data);
    };

    hostWindow.addEventListener('message', transport.listener);
    this.parentTransport = transport;
    this.setStatus({
      state: 'connecting',
      endpoint: 'parent',
      sessionId: null,
      error: null,
    });

    const postHello = (): void => {
      if (this.parentTransport !== transport || this.disposed) return;
      try {
        parentWindow.postMessage(this.buildHelloFrame(), '*');
      } catch {
        // Ignore transient postMessage failures while retrying.
      }
    };

    postHello();

    let retries = 0;
    const scheduleRetry = (): void => {
      if (
        this.parentTransport !== transport ||
        this.disposed ||
        transport.helloAcknowledged ||
        retries >= PARENT_HELLO_MAX_RETRIES
      ) {
        transport.retryTimer = null;
        return;
      }
      transport.retryTimer = setTimeout(() => {
        transport.retryTimer = null;
        if (
          this.parentTransport !== transport ||
          this.disposed ||
          transport.helloAcknowledged
        ) {
          return;
        }
        retries += 1;
        postHello();
        scheduleRetry();
      }, PARENT_HELLO_RETRY_MS);
    };
    scheduleRetry();
  }

  private clearParentRetryTimer(transport: ParentTransportState): void {
    if (transport.retryTimer !== null) {
      clearTimeout(transport.retryTimer);
      transport.retryTimer = null;
    }
  }

  private closeCurrentTransport(notifyParent: boolean): void {
    this.closeCurrentSocket();
    this.closeCurrentParentTransport(notifyParent);
  }

  private closeCurrentParentTransport(notifyParent: boolean): void {
    const transport = this.parentTransport;
    if (!transport) return;
    this.parentTransport = null;
    transport.helloAcknowledged = true;
    this.clearParentRetryTimer(transport);
    try {
      transport.hostWindow.removeEventListener('message', transport.listener);
    } catch {
      // Ignore listener removal failures.
    }
    if (notifyParent) {
      try {
        transport.parentWindow.postMessage(
          { type: 'disconnect', protocol: PAGE_BRIDGE_PROTOCOL },
          transport.targetOrigin
        );
      } catch {
        // Ignore postMessage failures during teardown.
      }
    }
  }

  private closeCurrentSocket(): void {
    const prev = this.ws;
    if (!prev) return;
    this.ws = null;
    prev.onopen = null;
    prev.onmessage = null;
    prev.onerror = null;
    prev.onclose = null;
    try {
      prev.close(1000, 'client disconnect');
    } catch {
      // Ignore close failures on already-closed sockets.
    }
  }

  private setStatus(next: PageBridgeStatus): void {
    this.status = next;
    const snapshot = this.getStatus();
    for (const cb of Array.from(this.statusListeners)) {
      try {
        cb(snapshot);
      } catch {
        // Isolate subscriber errors.
      }
    }
  }

  private sendJson(ws: PageBridgeWebSocketLike, payload: unknown): boolean {
    if (ws.readyState !== WS_OPEN) return false;
    try {
      ws.send(JSON.stringify(payload));
      return true;
    } catch {
      return false;
    }
  }

  private extractGatewayError(msg: Record<string, unknown>): PageBridgeError {
    const errObj = isRecord(msg.error) ? msg.error : msg;
    const code = typeof errObj.code === 'string' ? errObj.code : 'GATEWAY_ERROR';
    const message =
      typeof errObj.message === 'string' ? errObj.message : 'Page Bridge gateway error.';
    return { code, message };
  }

  private handleCallMessage(
    msg: Record<string, unknown>,
    isActive: () => boolean,
    send: (payload: unknown) => void
  ): void {
    if (typeof msg.id !== 'string' || typeof msg.method !== 'string') return;
    const callId = msg.id;
    const method = msg.method;
    const params = msg.params;

    void (async () => {
      try {
        const result = await this.options.onCall(method, params);
        if (!isActive() || this.disposed) return;
        send({
          type: 'result',
          protocol: PAGE_BRIDGE_PROTOCOL,
          id: callId,
          ok: true,
          result,
        });
      } catch (err) {
        if (!isActive() || this.disposed) return;
        const code =
          isRecord(err) && typeof err.code === 'string'
            ? err.code
            : err instanceof Error && 'code' in err && typeof (err as { code?: unknown }).code === 'string'
              ? ((err as { code: string }).code)
              : 'INTERNAL_ERROR';
        const message = err instanceof Error ? err.message : String(err);
        send({
          type: 'result',
          protocol: PAGE_BRIDGE_PROTOCOL,
          id: callId,
          ok: false,
          error: { code, message },
        });
      }
    })();
  }

  private handleParentMessage(
    transport: ParentTransportState,
    ev: MessageEvent,
    msg: Record<string, unknown>
  ): void {
    if (msg.type === 'welcome') {
      transport.helloAcknowledged = true;
      this.clearParentRetryTimer(transport);
      transport.targetOrigin =
        typeof ev.origin === 'string' && ev.origin && ev.origin !== 'null' ? ev.origin : '*';
      const sessionId = typeof msg.sessionId === 'string' && msg.sessionId ? msg.sessionId : null;
      const endpoint =
        typeof msg.endpoint === 'string' && msg.endpoint ? msg.endpoint : '127.0.0.1';
      this.setStatus({
        state: 'connected',
        endpoint,
        sessionId,
        error: null,
      });
      return;
    }

    if (msg.type === 'error') {
      const prevEndpoint = this.status.endpoint;
      this.closeCurrentParentTransport(false);
      this.setStatus({
        state: 'error',
        endpoint: prevEndpoint,
        sessionId: null,
        error: this.extractGatewayError(msg),
      });
      return;
    }

    if (msg.type === 'bridge_closed') {
      const prevEndpoint = this.status.endpoint;
      this.closeCurrentParentTransport(false);
      if (msg.code === 1000) {
        this.setStatus({
          state: 'disconnected',
          endpoint: null,
          sessionId: null,
          error: null,
        });
        return;
      }
      const closeCode = typeof msg.code === 'number' ? msg.code : undefined;
      const reason = typeof msg.reason === 'string' && msg.reason ? msg.reason : '';
      const errCode =
        typeof msg.errorCode === 'string' && msg.errorCode ? msg.errorCode : 'CONNECTION_CLOSED';
      this.setStatus({
        state: 'error',
        endpoint: prevEndpoint,
        sessionId: null,
        error: {
          code: errCode,
          message: reason || `Connection closed${closeCode !== undefined ? ` (${closeCode})` : ''}.`,
        },
      });
      return;
    }

    if (msg.type === 'call') {
      this.handleCallMessage(
        msg,
        () => this.parentTransport === transport,
        (payload) => {
          try {
            transport.parentWindow.postMessage(payload, transport.targetOrigin);
          } catch {
            // Ignore postMessage failure if parent closed mid-call.
          }
        }
      );
    }
  }

  private handleMessage(ws: PageBridgeWebSocketLike, rawData: unknown): void {
    if (typeof rawData !== 'string') return;
    let msg: unknown;
    try {
      msg = JSON.parse(rawData);
    } catch {
      return;
    }
    if (!isRecord(msg) || msg.protocol !== PAGE_BRIDGE_PROTOCOL || typeof msg.type !== 'string') {
      return;
    }

    if (msg.type === 'welcome') {
      const sessionId = typeof msg.sessionId === 'string' && msg.sessionId ? msg.sessionId : null;
      this.setStatus({
        state: 'connected',
        endpoint: this.status.endpoint,
        sessionId,
        error: null,
      });
      return;
    }

    if (msg.type === 'error') {
      this.setStatus({
        state: 'error',
        endpoint: this.status.endpoint,
        sessionId: null,
        error: this.extractGatewayError(msg),
      });
      return;
    }

    if (msg.type === 'call') {
      this.handleCallMessage(
        msg,
        () => this.ws === ws,
        (payload) => {
          this.sendJson(ws, payload);
        }
      );
    }
  }
}
