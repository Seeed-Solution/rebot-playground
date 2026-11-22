/**
 * ArmdLiveAdapter: Connects reBot Cyclops to live armd backend via same-origin relative URLs and WebSockets.
 * Manages client leases, polls arm telemetry, and triggers real arm actions using real armd WS protocol.
 */

import type {
  ActiveToolInfo,
  ArmdDetectionHit,
  ArmdDetectionResult,
  ArmdProbeResult,
  ArmdSandboxBundleResult,
  ArmdSandboxCatalogResult,
  ArmdSandboxPackSummary,
  ArmdSandboxSceneResult,
  BundleFile,
  CustomSandboxAssetV1,
  EpisodeRunResult,
  GeomMeta,
  JobRunConfig,
  ObservationSchema,
  RobotId,
  SandboxBlock,
  SimAdapter,
  SimMode,
  SimSnapshot,
  ToolManifest,
} from './types.ts';
import {
  MAX_TCP_OFFSET_NORM_M,
  TOOL_CONFIG_DIGEST_RE,
  VALID_TOOL_KINDS,
  computeToolConfigDigest,
  normalizeRobotIdForToolDigest,
} from './toolDigest.ts';
import {
  computeEffectiveKeepoutBoxes,
  inferRequiredHardwareIo,
} from '../engine/realArmDeploy.ts';
import {
  FULL_SHA256_HEX_RE,
  clampFirstRunMoveSpeed,
  computeFramedPackDigest,
  computeSha256HexWithFallback,
  resolveSandboxPoseName,
  validateFullSha256Hex,
  validatePackId,
  validateSafePackRelativePath,
  validateSandboxPack,
  type SandboxBlock as ExtendedSandboxBlock,
  type SandboxPackFileInput,
} from '../engine/sandboxSpec.ts';

export interface ArmdSandboxPackAssetEntry {
  path: string;
  sha256?: string;
  kind?: 'scene' | 'tool';
  base64?: string;
  bytes?: Uint8Array;
  text?: string;
  url?: string;
  sizeBytes?: number;
}

export interface ArmdSandboxSceneDetailedResult extends ArmdSandboxSceneResult {
  digest?: string;
  assets?: ArmdSandboxPackAssetEntry[];
  assetDigests?: Record<string, string>;
}

export interface ArmdSandboxBundleDetailedResult extends ArmdSandboxBundleResult {
  sceneDigest?: string;
  toolDigest?: string;
  policyDigest?: string;
  scene_digest?: string;
  tool_digest?: string;
  policy_digest?: string;
  assets?: ArmdSandboxPackAssetEntry[];
  sceneAssets?: ArmdSandboxPackAssetEntry[];
  toolAssets?: ArmdSandboxPackAssetEntry[];
  assetDigests?: Record<string, string>;
}

const POSE_NAME_RE = /^[A-Za-z0-9_-]{1,64}$/;
const SANDBOX_PACK_ID_RE = /^[A-Za-z0-9][A-Za-z0-9_-]{0,63}$/;
const PACK_DIGEST_RE = /^sha256:[0-9a-f]{64}$/;

/**
 * Single canonical pose role -> armd pose name mapping shared across adapter, wizard, and exporter.
 */
export const CANONICAL_POSE_ROLE_MAP = {
  home: 'home',
  scan: 'scan',
  pick: 'pick_target',
  pick_target: 'pick_target',
  place: 'primary',
  primary: 'primary',
  ng_bin: 'bin_ng',
  bin_ng: 'bin_ng',
  tray: 'tray',
} as const;

export type CanonicalPoseRole = keyof typeof CANONICAL_POSE_ROLE_MAP;
export type CanonicalPoseName = (typeof CANONICAL_POSE_ROLE_MAP)[CanonicalPoseRole];

export function resolveCanonicalPoseName(roleOrTarget: string): CanonicalPoseName {
  const key = String(roleOrTarget ?? '').trim() as CanonicalPoseRole;
  if (Object.prototype.hasOwnProperty.call(CANONICAL_POSE_ROLE_MAP, key)) {
    return CANONICAL_POSE_ROLE_MAP[key];
  }
  return 'primary';
}

export interface ArmdPoseEntry {
  id?: string;
  pose_id?: string;
  name: string;
  positions?: number[];
  content_sha256?: string;
  joint_names?: string[];
  stale?: unknown;
}

export interface ArmdPoseBinding {
  name: string;
  role?: string;
  pose_id: string;
  content_sha256: string;
  joint_names?: string[];
}

export interface ArmdUnlockResult {
  ok: boolean;
  role: 'program' | 'operator';
  token?: string | null;
  expiresInS?: number | null;
  authEnforced?: boolean;
  code?: string;
  error?: string;
  retryAfterS?: number;
}

export class ArmdLiveAdapter implements SimAdapter {
  public readonly mode: SimMode = 'armd';
  private baseUrl = './';
  private apiBaseUrl = 'http://127.0.0.1:8765';
  private ws: WebSocket | null = null;
  private wsUrl = 'ws://127.0.0.1:8765/api/v1/ws?obs_hz=10&auth=explicit';
  private connected = false;

  private clientId = `cyclops_${Math.random().toString(36).substring(2, 9)}`;
  private nextSeq = 1;
  private nextRequestId = 1;
  private generation = 0;
  private epochId = 0;
  private epochSeen = false;
  private heartbeatTimer: any = null;

  private operatorToken: string | null = null;
  private authRole: 'program' | 'operator' = 'program';
  private authEnforced: boolean | null = null;
  private authExpiresInS: number | null = null;
  private authGeneration = 0;
  private socketGeneration = 0;
  private authSeq = 0;
  private wsAuthenticated = false;
  private wsAuthEndpoint: string | null = null;
  private wsAuthGeneration: number | null = null;
  private wsAuthSeq: number | null = null;

  private leaseHolder: string | null = null;
  private leaseBusy = false;
  private currentConfig: JobRunConfig | null = null;
  private currentBundle: BundleFile | null = null;
  private confirmedBundle: BundleFile | null = null;
  private confirmedToolIdentity: {
    toolId: string;
    configDigest: string;
    packDigest: string | null;
    endpointGen: number;
  } | null = null;
  private confirmedSimIdentity: {
    endpointGen: number;
    sceneId: string | null;
    toolId: string;
    sceneDigest: string | null;
    toolDigest: string | null;
    configDigest: string | null;
    remoteConfigDigest: string | null;
  } | null = null;
  private toolContext: {
    toolId: string;
    manifest: ToolManifest | Record<string, any> | null;
    robotId?: string | null;
    toolXml?: string | null;
  } | null = null;
  private remoteBundleNeedsSync = false;
  private follower: string | null = null;
  private safetyDescribeFetched = false;
  private endpointGeneration = 0;
  private bundleGeneration = 0;
  private activationSeq = 0;
  private remoteActivationQueue: Promise<void> = Promise.resolve();
  private remoteActivationGen = 0;
  private pendingRemoteActivationCount = 0;
  private activeActivateAbortCtl: AbortController | null = null;
  private nextRunOwnerId = 0;
  private activeRunOwnerId = 0;
  private keepoutRevision: number | null = null;
  private posesRevision: number | null = null;
  private latestSnapshot: SimSnapshot | null = null;
  private latestSnapshotBundleGen = -1;
  private pendingCompensatingReleaseQueue: number[] = [];
  private pendingCompensatingReleaseSeqToGen = new Map<number, number>();
  private pendingNormalReleaseSeqToGen = new Map<number, number>();
  private activeReleasePending = false;

  private pendingAuth = new Map<
    number,
    {
      endpoint: string;
      socketGeneration: number;
      seq: number;
      timer: any;
      resolve: (val: {
        ok: boolean;
        role: 'operator';
        seq: number;
        auth_enforced?: boolean;
        expires_in_s?: number | null;
      }) => void;
      reject: (err: any) => void;
    }
  >();
  private pendingLease = new Map<number, { resolve: (val: any) => void; reject: (err: any) => void }>();
  private pendingCommands = new Map<number, { resolve: (val: any) => void; reject: (err: any) => void }>();
  private pendingActions = new Map<string | number, { resolve: (val?: any) => void; reject: (err: any) => void }>();

  public isConnected(): boolean {
    return this.connected;
  }

  public getGeneration(): number {
    return this.generation;
  }

  public getEpochId(): number {
    return this.epochId;
  }

  public getBaseUrl(): string {
    return this.baseUrl;
  }

  public getApiBaseUrl(): string {
    return this.apiBaseUrl;
  }

  public getConfirmedBundle(): BundleFile | null {
    return this.confirmedBundle;
  }

  public getCurrentBundle(): BundleFile | null {
    return this.currentBundle;
  }

  public getFollower(): string | null {
    return this.follower;
  }

  public getKeepoutRevision(): number | null {
    return this.keepoutRevision;
  }

  public getPosesRevision(): number | null {
    return this.posesRevision;
  }

  public getSocketGeneration(): number {
    return this.socketGeneration;
  }

  public getAuthSeq(): number {
    return this.authSeq;
  }

  public getOperatorToken(): string | null {
    return this.operatorToken;
  }

  public getAuthState(): {
    authEnforced: boolean | null;
    role: 'program' | 'operator';
    hasToken: boolean;
    expiresInS: number | null;
    wsAuthenticated: boolean;
    wsAuthSeq: number | null;
    lastLockRevocationFailed: boolean;
    lastLockRevocationError: string | null;
  } {
    return {
      authEnforced: this.authEnforced,
      role: this.authRole,
      hasToken: Boolean(this.operatorToken),
      expiresInS: this.authExpiresInS,
      wsAuthenticated: this.isWsOperatorAuthenticated(),
      wsAuthSeq: this.wsAuthSeq,
      lastLockRevocationFailed: Boolean(this.lastLockRevocationError),
      lastLockRevocationError: this.lastLockRevocationError,
    };
  }

  public isWsOperatorAuthenticated(): boolean {
    return (
      this.wsAuthenticated &&
      this.ws !== null &&
      (this.ws.readyState === WebSocket.OPEN || this.ws.readyState === 1) &&
      this.wsAuthEndpoint === this.apiBaseUrl &&
      this.wsAuthGeneration === this.socketGeneration &&
      this.wsAuthSeq !== null
    );
  }

  private rejectPendingMap(
    map: Map<any, { reject: (err: any) => void; timer?: any }>,
    code: string,
    message = code
  ): void {
    for (const pending of map.values()) {
      if (pending.timer !== undefined) clearTimeout(pending.timer);
      const err: any = new Error(message);
      err.code = code;
      pending.reject(err);
    }
    map.clear();
  }

  private clearLocalAuthState(): void {
    this.authGeneration += 1;
    this.operatorToken = null;
    this.authRole = 'program';
    this.authExpiresInS = null;
    this.wsAuthenticated = false;
    this.wsAuthEndpoint = null;
    this.wsAuthGeneration = null;
    this.wsAuthSeq = null;
    this.rejectPendingMap(this.pendingAuth, 'ENDPOINT_CHANGED', 'Auth state reset');
  }

  private fetchNoCookies(url: string, init?: RequestInit): Promise<Response> {
    return fetch(url, { ...(init ?? {}), credentials: 'omit' });
  }

  private rejectPendingWsRequests(code: string): void {
    this.rejectPendingMap(this.pendingAuth, code);
    this.rejectPendingMap(this.pendingLease, code);
    this.rejectPendingMap(this.pendingCommands, code);
    this.rejectPendingMap(this.pendingActions, code);
  }

  private resetTransportAndAuthState(reason: string): void {
    this.stopHeartbeat();
    if (this.ws) {
      try {
        this.ws.close();
      } catch (_) {}
      this.ws = null;
    }
    this.clearLocalAuthState();
    this.authEnforced = null;
    this.rejectPendingWsRequests(reason);
    this.socketGeneration += 1;
    this.generation = 0;
    this.epochId = 0;
    this.epochSeen = false;
    this.leaseHolder = null;
    this.leaseBusy = false;
    this.latestSnapshot = null;
    this.latestSnapshotBundleGen = -1;
    this.pendingCompensatingReleaseQueue.length = 0;
    this.pendingCompensatingReleaseSeqToGen.clear();
    this.pendingNormalReleaseSeqToGen.clear();
    this.activeReleasePending = false;
    try {
      this.activeActivateAbortCtl?.abort();
    } catch (_) {}
    this.activeActivateAbortCtl = null;
    this.remoteActivationQueue = Promise.resolve();
    this.remoteActivationGen += 1;
    this.pendingRemoteActivationCount = 0;
  }

  private isMixedContentBlockedUrl(baseUrl: string): boolean {
    if (typeof window === 'undefined' || typeof location === 'undefined') return false;
    try {
      const target = new URL(baseUrl);
      const isLoopback =
        target.hostname === '127.0.0.1' ||
        target.hostname === 'localhost' ||
        target.hostname === '[::1]';
      return location.protocol === 'https:' && target.protocol === 'http:' && !isLoopback;
    } catch (_) {
      return false;
    }
  }

  private withAuthHeaders(headers?: Record<string, string>): Record<string, string> | undefined {
    if (!this.operatorToken) {
      return headers;
    }
    return {
      ...(headers ?? {}),
      Authorization: `Bearer ${this.operatorToken}`,
    };
  }

  private lastLockRevocationError: string | null = null;

  private async postLockOnEndpoint(endpointUrl: string, token: string): Promise<boolean> {
    if (!token || !endpointUrl || this.isMixedContentBlockedUrl(endpointUrl)) {
      this.lastLockRevocationError = 'LOCK_REVOCATION_BLOCKED';
      return false;
    }
    const base = endpointUrl.endsWith('/') ? endpointUrl : `${endpointUrl}/`;
    let lockUrl: string;
    try {
      lockUrl = new URL('api/v1/auth/lock', base).href;
    } catch (_) {
      this.lastLockRevocationError = 'INVALID_LOCK_URL';
      return false;
    }
    try {
      const res = await this.fetchNoCookies(this.toFetchUrl(lockUrl), {
        method: 'POST',
        headers: {
          Authorization: `Bearer ${token}`,
          'Content-Type': 'application/json',
        },
      });
      if (!res?.ok) {
        this.lastLockRevocationError = `HTTP_${res?.status ?? 'UNKNOWN'}`;
        return false;
      }
      this.lastLockRevocationError = null;
      return true;
    } catch (err: any) {
      this.lastLockRevocationError = err?.message || 'LOCK_REVOCATION_FAILED';
      return false;
    }
  }

  private parseRevision(value: unknown): number | null {
    return typeof value === 'number' && Number.isInteger(value) && value >= 0 ? value : null;
  }

  private extractFollower(safetyData: any): string | null {
    const raw = safetyData?.device?.follower;
    if (typeof raw === 'string' && raw.trim().length > 0) {
      return raw.trim();
    }
    return null;
  }

  public configureEndpoint(apiBaseUrl: string): void {
    const trimmed = apiBaseUrl.trim();
    if (!trimmed) return;
    const normalized = trimmed.endsWith('/') ? trimmed : `${trimmed}/`;
    if (normalized === this.apiBaseUrl) return;

    // Increment endpointGeneration & bundleGeneration synchronously BEFORE mutating URLs or transport state
    // so any in-flight operation fails generation checks before seeing the new endpoint.
    this.endpointGeneration += 1;
    this.bundleGeneration += 1;
    this.activationSeq += 1;
    this.remoteActivationGen += 1;
    this.pendingRemoteActivationCount = 0;
    this.activeRunOwnerId = ++this.nextRunOwnerId;
    try {
      this.activeActivateAbortCtl?.abort();
    } catch (_) {}
    this.activeActivateAbortCtl = null;
    this.remoteActivationQueue = Promise.resolve();
    this.remoteActivationGen += 1;
    this.pendingRemoteActivationCount = 0;
    this.latestSnapshot = null;
    this.latestSnapshotBundleGen = -1;

    // Capture (oldEndpoint, oldToken) BEFORE mutating state
    const oldEndpoint = this.apiBaseUrl;
    const oldToken = this.operatorToken;

    this.resetTransportAndAuthState('ENDPOINT_CHANGED');
    this.connected = false;
    this.currentBundle = null;
    this.confirmedBundle = null;
    this.confirmedToolIdentity = null;
    this.confirmedSimIdentity = null;
    this.toolContext = null;
    this.remoteBundleNeedsSync = false;
    this.follower = null;
    this.safetyDescribeFetched = false;
    this.keepoutRevision = null;
    this.posesRevision = null;
    this.latestSnapshot = null;
    this.apiBaseUrl = normalized;
    this.wsUrl = this.buildWsUrl(this.apiBaseUrl);

    // Revoke oldToken ONLY on oldEndpoint — NEVER send oldToken to newEndpoint
    if (oldToken) {
      void this.postLockOnEndpoint(oldEndpoint, oldToken);
    }
  }

  public resolveApiUrl(relPath: string): string {
    const cleanRel = relPath.replace(/^\/+/, '');
    const base = this.apiBaseUrl.endsWith('/') ? this.apiBaseUrl : `${this.apiBaseUrl}/`;
    return new URL(cleanRel, base).href;
  }

  public resolveWsUrl(): string {
    return this.wsUrl;
  }

  public getEndpointGeneration(): number {
    return this.endpointGeneration;
  }

  private buildWsUrl(apiBaseUrl: string): string {
    try {
      const u = new URL(apiBaseUrl);
      const wsProto = u.protocol === 'https:' ? 'wss:' : 'ws:';
      const cleanPath = u.pathname.replace(/\/+$/, '');
      return `${wsProto}//${u.host}${cleanPath}/api/v1/ws?obs_hz=10&auth=explicit`;
    } catch (_) {
      return 'ws://127.0.0.1:8765/api/v1/ws?obs_hz=10&auth=explicit';
    }
  }

  private setupUrls(baseUrl: string, options?: { apiBaseUrl?: string }): void {
    this.baseUrl = baseUrl;
    let chosenApi = options?.apiBaseUrl;

    if (!chosenApi && typeof window !== 'undefined' && typeof location !== 'undefined') {
      const q = new URLSearchParams(location.search).get('armdUrl');
      if (q) {
        chosenApi = q;
      } else {
        chosenApi = location.origin;
      }
    }

    if (!chosenApi) {
      chosenApi = 'http://127.0.0.1:8765';
    }

    this.apiBaseUrl = chosenApi.endsWith('/') ? chosenApi : `${chosenApi}/`;
    this.wsUrl = this.buildWsUrl(this.apiBaseUrl);
  }

  private toFetchUrl(url: string): string {
    if (typeof window === 'undefined' && !url.startsWith('http://') && !url.startsWith('https://')) {
      return new URL(url, 'http://127.0.0.1:8765/').href;
    }
    return url;
  }

  public async init(baseUrl: string, options?: { apiBaseUrl?: string }): Promise<void> {
    // Invalidate all in-flight operations synchronously BEFORE publishing new URLs or awaiting old token lock.
    this.endpointGeneration += 1;
    this.bundleGeneration += 1;
    this.activationSeq += 1;
    this.remoteActivationGen += 1;
    this.pendingRemoteActivationCount = 0;
    this.activeRunOwnerId = ++this.nextRunOwnerId;
    try {
      this.activeActivateAbortCtl?.abort();
    } catch (_) {}
    this.activeActivateAbortCtl = null;
    this.remoteActivationQueue = Promise.resolve();
    this.remoteActivationGen += 1;
    this.pendingRemoteActivationCount = 0;
    this.latestSnapshot = null;
    this.latestSnapshotBundleGen = -1;
    const gen = this.endpointGeneration;
    const oldEndpoint = this.apiBaseUrl;
    const oldToken = this.operatorToken;
    this.currentBundle = null;
    this.confirmedBundle = null;
    this.confirmedToolIdentity = null;
    this.confirmedSimIdentity = null;
    this.toolContext = null;
    this.remoteBundleNeedsSync = false;
    this.follower = null;
    this.safetyDescribeFetched = false;
    this.keepoutRevision = null;
    this.posesRevision = null;
    this.latestSnapshot = null;
    this.setupUrls(baseUrl, options);
    const endpointChanged = oldEndpoint !== this.apiBaseUrl;
    if (endpointChanged || oldToken || this.ws) {
      this.resetTransportAndAuthState('ENDPOINT_CHANGED');
    }
    if (oldToken) {
      await this.postLockOnEndpoint(oldEndpoint, oldToken);
      if (gen !== this.endpointGeneration) return;
    }
    // Check connection via safety description
    try {
      const url = this.resolveApiUrl('api/v1/safety/describe');
      const headers = this.withAuthHeaders();
      const res = await this.fetchNoCookies(this.toFetchUrl(url), headers ? { headers } : undefined);
      if (gen !== this.endpointGeneration) return;
      if (res.ok) {
        this.connected = true;
        const safetyData =
          typeof (res as any).json === 'function' ? await res.json().catch(() => null) : null;
        if (gen !== this.endpointGeneration) return;
        this.follower = this.extractFollower(safetyData);
        if (typeof safetyData?.hardware?.operator_auth_enforced === 'boolean') {
          this.authEnforced = safetyData.hardware.operator_auth_enforced;
        }
        this.safetyDescribeFetched = true;
        this.initWs();
      } else {
        this.connected = false;
        this.follower = null;
        this.safetyDescribeFetched = false;
      }
    } catch (_) {
      if (gen !== this.endpointGeneration) return;
      // Offline / unstarted live backend
      this.connected = false;
      this.follower = null;
      this.safetyDescribeFetched = false;
    }
  }

  private initWs(): void {
    if (typeof WebSocket === 'undefined') return;
    if (this.ws) {
      try {
        this.ws.close();
      } catch (_) {}
      this.ws = null;
    }
    this.wsAuthenticated = false;
    this.wsAuthEndpoint = null;
    this.wsAuthGeneration = null;
    this.wsAuthSeq = null;
    this.socketGeneration += 1;
    const mySocketGen = this.socketGeneration;
    const myEndpoint = this.apiBaseUrl;
    const myEndpointGen = this.endpointGeneration;
    try {
      const wsUrl = this.resolveWsUrl();
      const ws = new WebSocket(wsUrl);
      this.ws = ws;

      ws.onopen = () => {
        if (
          this.ws !== ws ||
          mySocketGen !== this.socketGeneration ||
          myEndpoint !== this.apiBaseUrl ||
          myEndpointGen !== this.endpointGeneration
        ) {
          return;
        }
        this.connected = true;
      };

      ws.onmessage = (event) => {
        if (
          this.ws !== ws ||
          mySocketGen !== this.socketGeneration ||
          myEndpoint !== this.apiBaseUrl ||
          myEndpointGen !== this.endpointGeneration
        ) {
          return;
        }
        try {
          const data = JSON.parse(event.data);
          this.handleWsMessage(data, myEndpoint, mySocketGen, myEndpointGen);
        } catch (_) {}
      };

      ws.onerror = () => {
        if (
          this.ws !== ws ||
          mySocketGen !== this.socketGeneration ||
          myEndpoint !== this.apiBaseUrl ||
          myEndpointGen !== this.endpointGeneration
        ) {
          return;
        }
        this.connected = false;
      };
      ws.onclose = () => {
        if (
          this.ws !== ws ||
          mySocketGen !== this.socketGeneration ||
          myEndpointGen !== this.endpointGeneration
        ) {
          return;
        }
        this.stopHeartbeat();
        this.ws = null;
        this.connected = false;
        this.epochSeen = false;
        this.wsAuthenticated = false;
        this.wsAuthEndpoint = null;
        this.wsAuthGeneration = null;
        this.wsAuthSeq = null;
        this.rejectPendingWsRequests('CONNECTION');
      };
    } catch (_) {}
  }

  private ensureWsConnectedRaw(timeoutMs = 3000): Promise<void> {
    if (typeof WebSocket === 'undefined') {
      return Promise.reject(new Error('CONNECTION'));
    }
    if (this.ws && (this.ws.readyState === WebSocket.OPEN || this.ws.readyState === 1)) {
      return Promise.resolve();
    }
    if (
      !this.ws ||
      this.ws.readyState === WebSocket.CLOSED ||
      this.ws.readyState === 3 ||
      this.ws.readyState === WebSocket.CLOSING ||
      this.ws.readyState === 2
    ) {
      this.initWs();
    }
    const ws = this.ws;
    if (!ws) {
      return Promise.reject(new Error('CONNECTION'));
    }
    if (ws.readyState === WebSocket.OPEN || ws.readyState === 1) {
      return Promise.resolve();
    }

    return new Promise<void>((resolve, reject) => {
      let settled = false;
      let timer: any = null;

      const cleanup = () => {
        if (timer) clearTimeout(timer);
        if (typeof (ws as any).removeEventListener === 'function') {
          (ws as any).removeEventListener('open', onOpen);
          (ws as any).removeEventListener('error', onError);
          (ws as any).removeEventListener('close', onClose);
        }
      };

      const onOpen = (ev?: any) => {
        if (settled) return;
        settled = true;
        cleanup();
        this.connected = true;
        if (prevOnOpen) prevOnOpen.call(ws, ev);
        resolve();
      };

      const onError = (ev?: any) => {
        if (settled) return;
        settled = true;
        cleanup();
        if (prevOnError) prevOnError.call(ws, ev);
        reject(new Error('CONNECTION'));
      };

      const onClose = (ev?: any) => {
        if (settled) return;
        settled = true;
        cleanup();
        if (prevOnClose) prevOnClose.call(ws, ev);
        reject(new Error('CONNECTION'));
      };

      const prevOnOpen = ws.onopen;
      const prevOnError = ws.onerror;
      const prevOnClose = ws.onclose;

      if (typeof (ws as any).addEventListener === 'function') {
        (ws as any).addEventListener('open', onOpen);
        (ws as any).addEventListener('error', onError);
        (ws as any).addEventListener('close', onClose);
      } else {
        ws.onopen = onOpen;
        ws.onerror = onError;
        ws.onclose = onClose;
      }

      timer = setTimeout(() => {
        if (settled) return;
        settled = true;
        cleanup();
        reject(new Error('CONNECTION'));
      }, timeoutMs);
    });
  }

  private async ensureWsConnected(timeoutMs = 3000, expectedEndpointGen?: number): Promise<void> {
    if (expectedEndpointGen !== undefined) {
      this.assertEndpointGeneration(expectedEndpointGen, 'ws connection');
    }
    await this.ensureWsConnectedRaw(timeoutMs);
    if (expectedEndpointGen !== undefined) {
      this.assertEndpointGeneration(expectedEndpointGen, 'ws connection');
    }
    if (this.operatorToken && !this.isWsOperatorAuthenticated()) {
      await this.authenticateWs(timeoutMs);
      if (expectedEndpointGen !== undefined) {
        this.assertEndpointGeneration(expectedEndpointGen, 'ws auth');
      }
    }
  }

  public async authenticateWs(timeoutMs = 3000): Promise<{
    ok: boolean;
    role: 'operator';
    seq: number;
    auth_enforced?: boolean;
    expires_in_s?: number | null;
  }> {
    await this.ensureWsConnectedRaw(timeoutMs);
    const ws = this.ws;
    if (!ws || (ws.readyState !== WebSocket.OPEN && ws.readyState !== 1)) {
      const err: any = new Error('CONNECTION');
      err.code = 'CONNECTION';
      throw err;
    }

    const expectedEndpoint = this.apiBaseUrl;
    const expectedSocketGen = this.socketGeneration;
    const seq = ++this.authSeq;
    const token = this.operatorToken;

    this.wsAuthenticated = false;
    this.wsAuthEndpoint = null;
    this.wsAuthGeneration = null;
    this.wsAuthSeq = null;

    return await new Promise((resolve, reject) => {
      const timer = setTimeout(() => {
        if (this.pendingAuth.has(seq)) {
          this.pendingAuth.delete(seq);
          const err: any = new Error('AUTH_TIMEOUT');
          err.code = 'TIMEOUT';
          reject(err);
        }
      }, timeoutMs);

      this.pendingAuth.set(seq, {
        endpoint: expectedEndpoint,
        socketGeneration: expectedSocketGen,
        seq,
        timer,
        resolve,
        reject,
      });

      ws.send(
        JSON.stringify({
          type: 'auth',
          seq,
          token,
        })
      );
    });
  }

  public async unlockOperator(pin: string): Promise<ArmdUnlockResult> {
    if (this.isMixedContentBlocked()) {
      return { ok: false, role: 'program', code: 'MIXED_CONTENT', error: 'MIXED_CONTENT' };
    }
    const gen = this.endpointGeneration;
    const authGen = this.authGeneration;
    const endpoint = this.apiBaseUrl;
    const url = this.toFetchUrl(this.resolveApiUrl('api/v1/auth/unlock'));
    let res: Response;
    let data: any = null;
    try {
      res = await this.fetchNoCookies(url, {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ pin: String(pin ?? ''), set_cookie: false }),
      });
      data = typeof (res as any).json === 'function' ? await res.json().catch(() => null) : null;
    } catch (err: any) {
      return {
        ok: false,
        role: 'program',
        code: 'CONNECTION',
        error: err?.message || 'CONNECTION',
      };
    }

    if (gen !== this.endpointGeneration || authGen !== this.authGeneration || endpoint !== this.apiBaseUrl) {
      const leakedToken = typeof data?.token === 'string' && data.token ? data.token : null;
      if (leakedToken) {
        void this.postLockOnEndpoint(endpoint, leakedToken);
      }
      const isEpChanged = gen !== this.endpointGeneration || endpoint !== this.apiBaseUrl;
      return {
        ok: false,
        role: 'program',
        code: isEpChanged ? 'ENDPOINT_CHANGED' : 'AUTH_ABORTED',
        error: isEpChanged ? 'Endpoint changed during unlock' : 'Auth locked or reset during unlock',
      };
    }

    if (!res.ok) {
      return {
        ok: false,
        role: 'program',
        code: data?.code || (res.status === 403 ? 'INVALID_PIN' : res.status === 429 ? 'RATE_LIMITED' : 'AUTH_FAILED'),
        error: data?.message || data?.error || `HTTP ${res.status}`,
        ...(typeof data?.retry_after_s === 'number' ? { retryAfterS: data.retry_after_s } : {}),
      };
    }

    const token = typeof data?.token === 'string' && data.token ? data.token : null;
    const role = data?.role === 'operator' ? 'operator' : 'program';
    const expiresInS = typeof data?.expires_in_s === 'number' ? data.expires_in_s : null;
    if (role !== 'operator') {
      return {
        ok: false,
        role: 'program',
        code: 'OPERATOR_REQUIRED',
        error: 'Unlock response did not grant operator role.',
      };
    }

    const prevToken = this.operatorToken;
    this.operatorToken = token;
    this.authRole = 'operator';
    this.authExpiresInS = expiresInS;
    this.authEnforced = token !== null;

    if (prevToken && prevToken !== token) {
      await this.postLockOnEndpoint(endpoint, prevToken);
      if (gen !== this.endpointGeneration || authGen !== this.authGeneration || endpoint !== this.apiBaseUrl) {
        if (token) {
          void this.postLockOnEndpoint(endpoint, token);
        }
        return {
          ok: false,
          role: 'program',
          code: 'AUTH_ABORTED',
          error: 'Auth state changed while revoking previous operator token',
        };
      }
    }

    if (this.ws && (this.ws.readyState === WebSocket.OPEN || this.ws.readyState === 1)) {
      await this.authenticateWs();
    }

    return {
      ok: true,
      role: 'operator',
      token,
      expiresInS,
      authEnforced: this.authEnforced,
    };
  }

  public async lockOperator(): Promise<boolean> {
    const oldEndpoint = this.apiBaseUrl;
    const oldToken = this.operatorToken;
    this.clearLocalAuthState();
    if (this.ws && (this.ws.readyState === WebSocket.OPEN || this.ws.readyState === 1)) {
      const seq = ++this.authSeq;
      try {
        this.ws.send(JSON.stringify({ type: 'auth', seq, token: null }));
      } catch (_) {}
    }
    if (oldToken) {
      return await this.postLockOnEndpoint(oldEndpoint, oldToken);
    }
    return true;
  }

  private handleWsMessage(
    data: any,
    msgEndpoint: string = this.apiBaseUrl,
    msgSocketGen: number = this.socketGeneration,
    msgEndpointGen: number = this.endpointGeneration
  ): void {
    if (!data || typeof data !== 'object') return;
    if (msgEndpointGen !== this.endpointGeneration || msgEndpoint !== this.apiBaseUrl) {
      return;
    }

    // 1. Typed control replies
    if (data.type) {
      switch (data.type) {
        case 'auth_ack': {
          if (typeof data.seq !== 'number' || !Number.isSafeInteger(data.seq)) return;
          const ackSeq = data.seq;
          const pending = this.pendingAuth.get(ackSeq);
          if (!pending) return;
          if (
            msgEndpoint !== this.apiBaseUrl ||
            msgSocketGen !== this.socketGeneration ||
            pending.endpoint !== this.apiBaseUrl ||
            pending.socketGeneration !== this.socketGeneration ||
            pending.seq !== ackSeq
          ) {
            return;
          }
          clearTimeout(pending.timer);
          this.pendingAuth.delete(ackSeq);
          if (typeof data.auth_enforced === 'boolean') {
            this.authEnforced = data.auth_enforced;
          }
          if (data.role === 'operator') {
            this.wsAuthenticated = true;
            this.wsAuthEndpoint = msgEndpoint;
            this.wsAuthGeneration = msgSocketGen;
            this.wsAuthSeq = ackSeq;
            this.authRole = 'operator';
            if (typeof data.expires_in_s === 'number' || data.expires_in_s === null) {
              this.authExpiresInS = data.expires_in_s;
            }
            pending.resolve({
              ok: true,
              role: 'operator',
              seq: ackSeq,
              auth_enforced: data.auth_enforced,
              expires_in_s: data.expires_in_s ?? null,
            });
          } else {
            this.wsAuthenticated = false;
            this.wsAuthEndpoint = null;
            this.wsAuthGeneration = null;
            this.wsAuthSeq = null;
            this.authRole = 'program';
            const err: any = new Error(
              `WebSocket operator auth rejected (role=${String(data.role ?? 'unknown')})`
            );
            err.code = 'OPERATOR_REQUIRED';
            err.role = data.role;
            pending.reject(err);
          }
          return;
        }

        case 'lease_granted': {
          const seq = data.seq;
          const grantedGen = Number(data.generation) || 0;
          if (!seq || !this.pendingLease.has(seq)) {
            if (
              grantedGen > 0 &&
              this.ws &&
              (this.ws.readyState === WebSocket.OPEN || this.ws.readyState === 1)
            ) {
              const relSeq = this.nextSeq++;
              this.pendingCompensatingReleaseQueue.push(grantedGen);
              this.pendingCompensatingReleaseSeqToGen.set(relSeq, grantedGen);
              try {
                this.ws.send(
                  JSON.stringify({
                    type: 'release_lease',
                    seq: relSeq,
                    generation: grantedGen,
                  })
                );
              } catch (_) {
                this.pendingCompensatingReleaseSeqToGen.delete(relSeq);
                const idx = this.pendingCompensatingReleaseQueue.lastIndexOf(grantedGen);
                if (idx >= 0) {
                  this.pendingCompensatingReleaseQueue.splice(idx, 1);
                }
              }
            }
            return;
          }
          const { resolve } = this.pendingLease.get(seq)!;
          this.pendingLease.delete(seq);
          this.activeReleasePending = false;
          this.generation = grantedGen;
          this.leaseBusy = false;
          this.leaseHolder = data.client_id || this.clientId;
          this.startHeartbeat();
          resolve({ ok: true, generation: this.generation });
          return;
        }

        case 'lease_rejected': {
          this.leaseBusy = true;
          this.leaseHolder = data.holder || (data.error === 'preemption_cooldown' ? 'cooldown' : 'busy');
          const seq = data.seq;
          if (seq && this.pendingLease.has(seq)) {
            const { resolve } = this.pendingLease.get(seq)!;
            this.pendingLease.delete(seq);
            resolve({ ok: false, error: data.error, holder: this.leaseHolder });
          }
          return;
        }

        case 'epoch_sync': {
          if (typeof data.epoch_id === 'number' && Number.isFinite(data.epoch_id)) {
            this.epochId = data.epoch_id;
            this.epochSeen = true;
          }
          return;
        }

        case 'lease_lost': {
          this.activeReleasePending = false;
          this.generation = 0;
          this.stopHeartbeat();
          this.leaseBusy = true;
          return;
        }

        case 'lease_released': {
          const ackSeq = typeof data.seq === 'number' && Number.isFinite(data.seq) ? data.seq : null;
          const releasedGen =
            typeof data.generation === 'number' && Number.isFinite(data.generation)
              ? data.generation
              : null;
          const consumeQueuedCompensatingGen = (targetGen: number | null): void => {
            if (targetGen === null) {
              this.pendingCompensatingReleaseQueue.shift();
              return;
            }
            const idx = this.pendingCompensatingReleaseQueue.indexOf(targetGen);
            if (idx >= 0) {
              this.pendingCompensatingReleaseQueue.splice(idx, 1);
            }
          };
          if (ackSeq !== null && this.pendingCompensatingReleaseSeqToGen.has(ackSeq)) {
            const queuedGen = this.pendingCompensatingReleaseSeqToGen.get(ackSeq) ?? null;
            this.pendingCompensatingReleaseSeqToGen.delete(ackSeq);
            consumeQueuedCompensatingGen(releasedGen ?? queuedGen);
            if (releasedGen === null || releasedGen !== this.generation) {
              return;
            }
          }
          if (ackSeq !== null && this.pendingNormalReleaseSeqToGen.has(ackSeq)) {
            const normalReleasedGen = this.pendingNormalReleaseSeqToGen.get(ackSeq)!;
            this.pendingNormalReleaseSeqToGen.delete(ackSeq);
            const effectiveGen = releasedGen ?? normalReleasedGen;
            if (this.generation > 0 && effectiveGen !== this.generation) {
              return;
            }
          } else if (releasedGen !== null) {
            const idx = this.pendingCompensatingReleaseQueue.indexOf(releasedGen);
            if (idx >= 0) {
              this.pendingCompensatingReleaseQueue.splice(idx, 1);
              for (const [s, g] of this.pendingCompensatingReleaseSeqToGen.entries()) {
                if (g === releasedGen) {
                  this.pendingCompensatingReleaseSeqToGen.delete(s);
                  break;
                }
              }
              if (releasedGen !== this.generation) {
                return;
              }
            }
            if (this.generation > 0 && releasedGen !== this.generation) {
              return;
            }
          } else if (ackSeq === null) {
            if (this.pendingCompensatingReleaseQueue.length > 0) {
              const compGen = this.pendingCompensatingReleaseQueue.shift();
              if (compGen !== undefined) {
                for (const [s, g] of this.pendingCompensatingReleaseSeqToGen.entries()) {
                  if (g === compGen) {
                    this.pendingCompensatingReleaseSeqToGen.delete(s);
                    break;
                  }
                }
              }
              return;
            }
            if (!this.activeReleasePending) {
              return;
            }
          } else if (!this.activeReleasePending) {
            return;
          }
          if (this.pendingNormalReleaseSeqToGen.size === 0) {
            this.activeReleasePending = false;
          }
          this.generation = 0;
          this.stopHeartbeat();
          return;
        }

        case 'command_ack': {
          const reqId = data.request_id;
          if (reqId && this.pendingCommands.has(reqId)) {
            const { resolve, reject } = this.pendingCommands.get(reqId)!;
            this.pendingCommands.delete(reqId);
            if (data.ok === false) {
              reject(this.buildWsCommandError(data));
            } else {
              resolve(data);
            }
          }
          return;
        }

        case 'command_reject': {
          const reqId = data.request_id;
          if (reqId && this.pendingCommands.has(reqId)) {
            const { reject } = this.pendingCommands.get(reqId)!;
            this.pendingCommands.delete(reqId);
            reject(this.buildWsCommandError(data));
          }
          return;
        }
      }
    }

    // 2. Untyped observation frames
    if (
      data.positions ||
      data.state ||
      data.safety_state !== undefined ||
      data.epoch_id !== undefined
    ) {
      if (typeof data.epoch_id === 'number' && Number.isFinite(data.epoch_id)) {
        this.epochId = data.epoch_id;
        this.epochSeen = true;
      }

      const canTrustRemoteStream = !this.remoteBundleNeedsSync;
      const validPrevSnapshot =
        canTrustRemoteStream &&
        this.latestSnapshot &&
        this.latestSnapshotBundleGen === this.bundleGeneration
          ? this.latestSnapshot
          : null;
      const positions =
        data.positions ||
        data.state?.positions ||
        (validPrevSnapshot?.positions ?? [0, 0, 0, 0, 0, 1.5708, 0]);
      const tcp =
        data.tcp ||
        data.state?.tcp ||
        (validPrevSnapshot?.tcp ?? [0, 0, 0]);

      this.latestSnapshot = {
        seq: data.seq ?? ((validPrevSnapshot?.seq ?? 0) + 1),
        simTimeS: data.sim_time_s ?? data.simTimeS ?? (validPrevSnapshot?.simTimeS ?? 0),
        positions,
        tcp,
        objects: data.objects ?? (validPrevSnapshot?.objects ?? {}),
        task: data.task ?? (validPrevSnapshot?.task ?? null),
        io: data.io ?? (validPrevSnapshot?.io ?? {}),
        leaseHolder: data.lease_owner ?? data.lease_holder ?? this.leaseHolder,
        leaseBusy: data.lease_busy ?? this.leaseBusy,
      };
      this.latestSnapshotBundleGen = canTrustRemoteStream ? this.bundleGeneration : -1;

      const checkAction = (act: any) => {
        if (!act || !act.id) return;
        const actId = act.id;
        const waiter = this.pendingActions.get(actId) || this.pendingActions.get(String(actId));
        if (waiter) {
          const st = act.state ?? act.status;
          if (st === 'done' || st === 'succeeded' || st === 'completed' || st === 'success') {
            this.pendingActions.delete(actId);
            this.pendingActions.delete(String(actId));
            waiter.resolve(act);
          } else if (st === 'failed' || st === 'cancelled' || st === 'error') {
            this.pendingActions.delete(actId);
            this.pendingActions.delete(String(actId));
            const errCode = act.code || act.error || (st === 'cancelled' ? 'CANCELLED' : 'ACTION_FAILED');
            const err = new Error(act.message || act.error || errCode);
            (err as any).code = errCode;
            waiter.reject(err);
          }
        }
      };

      if (data.action) checkAction(data.action);
      if (data.previous_action) checkAction(data.previous_action);
    }
  }

  private startHeartbeat(): void {
    this.stopHeartbeat();
    this.heartbeatTimer = setInterval(() => {
      if (this.ws && (this.ws.readyState === WebSocket.OPEN || this.ws.readyState === 1) && this.generation > 0) {
        this.ws.send(
          JSON.stringify({
            type: 'heartbeat',
            client_id: this.clientId,
            generation: this.generation,
            epoch_id: this.epochId,
          })
        );
      }
    }, 1000);
  }

  private stopHeartbeat(): void {
    if (this.heartbeatTimer) {
      clearInterval(this.heartbeatTimer);
      this.heartbeatTimer = null;
    }
  }

  public async acquireLease(
    force = false,
    expectedEndpointGen?: number
  ): Promise<{ ok: boolean; holder?: string; generation?: number }> {
    const epGen = expectedEndpointGen ?? this.endpointGeneration;
    this.assertEndpointGeneration(epGen, 'lease acquisition');
    await this.ensureWsConnected(3000, epGen);
    this.assertEndpointGeneration(epGen, 'lease acquisition');

    const seq = this.nextSeq++;
    const leaseGen = epGen;
    return new Promise((resolve, reject) => {
      let timer: any = null;
      this.pendingLease.set(seq, {
        resolve: (val) => {
          if (timer) {
            clearTimeout(timer);
            timer = null;
          }
          if (leaseGen !== this.endpointGeneration) {
            const err: any = new Error('Endpoint changed during lease acquisition.');
            err.code = 'ENDPOINT_CHANGED';
            reject(err);
            return;
          }
          if (!val.ok && (val.error === 'controller_busy' || val.error === 'preemption_cooldown')) {
            this.leaseBusy = true;
          }
          resolve(val);
        },
        reject: (err) => {
          if (timer) {
            clearTimeout(timer);
            timer = null;
          }
          reject(err);
        },
      });
      if (leaseGen !== this.endpointGeneration) {
        this.pendingLease.delete(seq);
        const err: any = new Error('Endpoint changed during lease acquisition.');
        err.code = 'ENDPOINT_CHANGED';
        reject(err);
        return;
      }
      this.ws?.send(
        JSON.stringify({
          type: 'acquire_lease',
          client_id: this.clientId,
          seq,
          force: Boolean(force),
        })
      );
      timer = setTimeout(() => {
        timer = null;
        if (this.pendingLease.has(seq)) {
          this.pendingLease.delete(seq);
          resolve({ ok: false, holder: 'timeout' });
        }
      }, 3000);
    });
  }

  public async preemptLease(expectedEndpointGen?: number): Promise<void> {
    const epGen = expectedEndpointGen ?? this.endpointGeneration;
    this.assertEndpointGeneration(epGen, 'lease preemption');
    const res = await this.acquireLease(true, epGen);
    this.assertEndpointGeneration(epGen, 'lease preemption');
    if (res.ok) {
      this.leaseBusy = false;
      this.leaseHolder = this.clientId;
    }
  }

  private releaseInterruptedLease(targetGen: number): void {
    if (
      targetGen <= 0 ||
      !this.ws ||
      (this.ws.readyState !== WebSocket.OPEN && this.ws.readyState !== 1)
    ) {
      return;
    }
    if (this.generation > 0 && this.generation === targetGen) {
      return;
    }
    const relSeq = this.nextSeq++;
    this.pendingCompensatingReleaseQueue.push(targetGen);
    this.pendingCompensatingReleaseSeqToGen.set(relSeq, targetGen);
    try {
      this.ws.send(
        JSON.stringify({
          type: 'release_lease',
          seq: relSeq,
          generation: targetGen,
        })
      );
    } catch (_) {
      this.pendingCompensatingReleaseSeqToGen.delete(relSeq);
      const idx = this.pendingCompensatingReleaseQueue.lastIndexOf(targetGen);
      if (idx >= 0) {
        this.pendingCompensatingReleaseQueue.splice(idx, 1);
      }
    }
  }

  public async releaseLease(): Promise<void> {
    this.stopHeartbeat();
    const releasedGen = this.generation;
    if (this.ws && (this.ws.readyState === WebSocket.OPEN || this.ws.readyState === 1) && releasedGen > 0) {
      const relSeq = this.nextSeq++;
      this.pendingNormalReleaseSeqToGen.set(relSeq, releasedGen);
      try {
        this.ws.send(
          JSON.stringify({
            type: 'release_lease',
            seq: relSeq,
            generation: releasedGen,
          })
        );
        this.activeReleasePending = true;
      } catch (_) {
        this.pendingNormalReleaseSeqToGen.delete(relSeq);
      }
    }
    this.generation = 0;
  }

  private buildWsCommandError(data: any): Error {
    const errCode =
      data?.error === 'controller_busy' || data?.error === 'preemption_cooldown'
        ? 'LEASE_BUSY'
        : (data?.code || data?.error || data?.message || 'COMMAND_REJECTED');
    const err = new Error(data?.message || errCode);
    (err as any).code = errCode;
    if (typeof data?.status === 'number') {
      (err as any).status = data.status;
    }
    const curRev = this.parseRevision(data?.current_revision);
    if (curRev !== null) {
      (err as any).current_revision = curRev;
    }
    return err;
  }

  public async sendCommand(
    path: string,
    body: any,
    expectedEndpointGen?: number,
    expectedBundleGen?: number,
    expectedRunOwnerId?: number,
    signal?: AbortSignal,
    leaseGenOverride?: number
  ): Promise<any> {
    const assertSignalNotAborted = () => {
      if (signal?.aborted) {
        const err: any = new Error(`Execution aborted by user during ${path}.`);
        err.code = 'CANCELLED';
        throw err;
      }
      if (leaseGenOverride !== undefined && this.generation > 0 && this.generation !== leaseGenOverride) {
        const err: any = new Error(`Lease generation changed during ${path}.`);
        err.code = 'PLAN_STALE';
        throw err;
      }
    };
    assertSignalNotAborted();
    if (expectedEndpointGen !== undefined) {
      this.assertEndpointGeneration(expectedEndpointGen, path);
    }
    if (expectedBundleGen !== undefined) {
      this.assertBundleGeneration(expectedBundleGen, path);
    }
    if (expectedRunOwnerId !== undefined) {
      this.assertRunOwner(expectedRunOwnerId, path);
    }
    await this.ensureWsConnected(3000, expectedEndpointGen);
    assertSignalNotAborted();
    if (expectedEndpointGen !== undefined) {
      this.assertEndpointGeneration(expectedEndpointGen, path);
    }
    if (expectedBundleGen !== undefined) {
      this.assertBundleGeneration(expectedBundleGen, path);
    }
    if (expectedRunOwnerId !== undefined) {
      this.assertRunOwner(expectedRunOwnerId, path);
    }

    if (!this.epochSeen) {
      try {
        const obsUrl = this.resolveApiUrl('api/v1/observation');
        const headers = this.withAuthHeaders();
        const obsRes = await this.fetchNoCookies(this.toFetchUrl(obsUrl), {
          ...(headers ? { headers } : {}),
          ...(signal ? { signal } : {}),
        });
        assertSignalNotAborted();
        if (expectedEndpointGen !== undefined) {
          this.assertEndpointGeneration(expectedEndpointGen, path);
        }
        if (expectedBundleGen !== undefined) {
          this.assertBundleGeneration(expectedBundleGen, path);
        }
        if (expectedRunOwnerId !== undefined) {
          this.assertRunOwner(expectedRunOwnerId, path);
        }
        if (obsRes.ok) {
          const obsData = await obsRes.json();
          assertSignalNotAborted();
          if (expectedEndpointGen !== undefined) {
            this.assertEndpointGeneration(expectedEndpointGen, path);
          }
          if (expectedBundleGen !== undefined) {
            this.assertBundleGeneration(expectedBundleGen, path);
          }
          if (expectedRunOwnerId !== undefined) {
            this.assertRunOwner(expectedRunOwnerId, path);
          }
          if (typeof obsData.epoch_id === 'number' && Number.isFinite(obsData.epoch_id)) {
            this.epochId = obsData.epoch_id;
            this.epochSeen = true;
          }
        }
      } catch (obsErr: any) {
        if (
          obsErr?.code === 'ENDPOINT_CHANGED' ||
          obsErr?.code === 'PLAN_STALE' ||
          obsErr?.code === 'CANCELLED'
        ) {
          throw obsErr;
        }
        assertSignalNotAborted();
      }
    }

    assertSignalNotAborted();
    if (expectedEndpointGen !== undefined) {
      this.assertEndpointGeneration(expectedEndpointGen, path);
    }
    if (expectedBundleGen !== undefined) {
      this.assertBundleGeneration(expectedBundleGen, path);
    }
    if (expectedRunOwnerId !== undefined) {
      this.assertRunOwner(expectedRunOwnerId, path);
    }
    if (!this.epochSeen) {
      const err = new Error('Unable to synchronize armd epoch_id');
      (err as any).code = 'CONNECTION';
      throw err;
    }

    const reqId = this.nextRequestId++;
    const ack: any = await new Promise((resolve, reject) => {
      if (signal?.aborted) {
        const err: any = new Error(`Execution aborted by user during ${path}.`);
        err.code = 'CANCELLED';
        reject(err);
        return;
      }
      if (expectedEndpointGen !== undefined && expectedEndpointGen !== this.endpointGeneration) {
        const err: any = new Error(`Endpoint changed during ${path}.`);
        err.code = 'ENDPOINT_CHANGED';
        reject(err);
        return;
      }
      if (expectedBundleGen !== undefined && expectedBundleGen !== this.bundleGeneration) {
        const err: any = new Error(`Loaded bundle changed during ${path}.`);
        err.code = 'PLAN_STALE';
        reject(err);
        return;
      }
      if (expectedRunOwnerId !== undefined && expectedRunOwnerId !== this.activeRunOwnerId) {
        const err: any = new Error(`Run superseded by a newer execution during ${path}.`);
        err.code = 'PLAN_STALE';
        reject(err);
        return;
      }
      if (leaseGenOverride !== undefined && this.generation > 0 && this.generation !== leaseGenOverride) {
        const err: any = new Error(`Lease generation changed during ${path}.`);
        err.code = 'PLAN_STALE';
        reject(err);
        return;
      }
      let cmdTimer: any = null;
      const cleanupCmd = () => {
        if (cmdTimer !== null) {
          clearTimeout(cmdTimer);
          cmdTimer = null;
        }
        if (signal && onAbort) {
          signal.removeEventListener('abort', onAbort);
        }
      };
      const onAbort = signal
        ? () => {
            if (this.pendingCommands.has(reqId)) {
              this.pendingCommands.delete(reqId);
              cleanupCmd();
              const err: any = new Error(`Execution aborted by user during ${path}.`);
              err.code = 'CANCELLED';
              reject(err);
            }
          }
        : null;
      if (signal && onAbort) {
        signal.addEventListener('abort', onAbort, { once: true });
      }
      this.pendingCommands.set(reqId, {
        resolve: (val) => {
          cleanupCmd();
          resolve(val);
        },
        reject: (err) => {
          cleanupCmd();
          reject(err);
        },
      });
      this.ws?.send(
        JSON.stringify({
          type: 'command',
          request_id: reqId,
          path,
          body,
          generation: leaseGenOverride !== undefined ? leaseGenOverride : this.generation,
          epoch_id: this.epochId,
          client_id: this.clientId,
        })
      );
      cmdTimer = setTimeout(() => {
        if (this.pendingCommands.has(reqId)) {
          this.pendingCommands.delete(reqId);
          cleanupCmd();
          reject(new Error('COMMAND_TIMEOUT'));
        }
      }, 5000);
    });

    assertSignalNotAborted();
    if (expectedEndpointGen !== undefined) {
      this.assertEndpointGeneration(expectedEndpointGen, path);
    }
    if (expectedBundleGen !== undefined) {
      this.assertBundleGeneration(expectedBundleGen, path);
    }
    if (expectedRunOwnerId !== undefined) {
      this.assertRunOwner(expectedRunOwnerId, path);
    }
    if (ack && ack.ok === false) {
      throw this.buildWsCommandError(ack);
    }

    const actionId = ack.action_id;
    if (actionId !== undefined && actionId !== null) {
      const durationSec = ack.duration_s ?? ack.expected_duration_s;
      const timeoutMs = Math.min(
        60000,
        Math.max(15000, Math.ceil((Number(durationSec) || 0) * 1000) + 10000)
      );
      const finalAction = await new Promise<any>((resolve, reject) => {
        if (signal?.aborted) {
          const err: any = new Error(`Execution aborted by user during ${path}.`);
          err.code = 'CANCELLED';
          reject(err);
          return;
        }
        let actTimer: any = null;
        const cleanupAct = () => {
          if (actTimer !== null) {
            clearTimeout(actTimer);
            actTimer = null;
          }
          if (signal && onAbort) {
            signal.removeEventListener('abort', onAbort);
          }
        };
        const onAbort = signal
          ? () => {
              if (this.pendingActions.has(actionId) || this.pendingActions.has(String(actionId))) {
                this.pendingActions.delete(actionId);
                this.pendingActions.delete(String(actionId));
                cleanupAct();
                const err: any = new Error(`Execution aborted by user during ${path}.`);
                err.code = 'CANCELLED';
                reject(err);
              }
            }
          : null;
        if (signal && onAbort) {
          signal.addEventListener('abort', onAbort, { once: true });
        }
        const wrappedResolve = (val: any) => {
          cleanupAct();
          resolve(val);
        };
        const wrappedReject = (err: any) => {
          cleanupAct();
          reject(err);
        };
        this.pendingActions.set(actionId, { resolve: wrappedResolve, reject: wrappedReject });
        this.pendingActions.set(String(actionId), { resolve: wrappedResolve, reject: wrappedReject });
        actTimer = setTimeout(() => {
          if (this.pendingActions.has(actionId)) {
            this.pendingActions.delete(actionId);
            this.pendingActions.delete(String(actionId));
            cleanupAct();
            const err = new Error('ACTION_TIMEOUT');
            (err as any).code = 'TIMEOUT';
            reject(err);
          }
        }, timeoutMs);
      });
      assertSignalNotAborted();
      if (expectedEndpointGen !== undefined) {
        this.assertEndpointGeneration(expectedEndpointGen, path);
      }
      if (expectedBundleGen !== undefined) {
        this.assertBundleGeneration(expectedBundleGen, path);
      }
      if (expectedRunOwnerId !== undefined) {
        this.assertRunOwner(expectedRunOwnerId, path);
      }
      return { ...ack, action: finalAction };
    }

    return ack;
  }

  public async loadBundle(
    bundle: BundleFile,
    seed?: number,
    opts?: { skipRemoteActivate?: boolean }
  ): Promise<void> {
    const actSeq = ++this.activationSeq;
    const queueGen = this.remoteActivationGen;
    if (opts?.skipRemoteActivate) {
      this.confirmedToolIdentity = null;
      this.confirmedSimIdentity = null;
      this.toolContext = null;
      this.bundleGeneration += 1;
      this.latestSnapshot = null;
      this.latestSnapshotBundleGen = -1;
      this.currentBundle = bundle;
      this.remoteBundleNeedsSync = true;
      return;
    }

    const gen = this.endpointGeneration;
    if (!this.safetyDescribeFetched && !this.isMixedContentBlocked()) {
      const descRes = await this.fetchJsonSafe('api/v1/safety/describe');
      if (gen !== this.endpointGeneration || queueGen !== this.remoteActivationGen) {
        const err: any = new Error('Endpoint changed during safety probe');
        err.code = 'ENDPOINT_CHANGED';
        throw err;
      }
      if (actSeq !== this.activationSeq) {
        return;
      }
      if (descRes.ok) {
        this.follower = this.extractFollower(descRes.data);
        this.safetyDescribeFetched = true;
      } else {
        this.follower = null;
        this.safetyDescribeFetched = false;
      }
    }

    // Real arm or unknown follower: local preview only, 0 remote write requests.
    // Keep remoteBundleNeedsSync=true so runCycle/runSandboxBlocksLive must verify remote state first.
    if (this.follower !== 'sim') {
      if (actSeq !== this.activationSeq) {
        return;
      }
      this.confirmedToolIdentity = null;
      this.confirmedSimIdentity = null;
      this.toolContext = null;
      this.bundleGeneration += 1;
      this.latestSnapshot = null;
      this.latestSnapshotBundleGen = -1;
      this.currentBundle = bundle;
      this.remoteBundleNeedsSync = true;
      return;
    }

    const url = this.resolveApiUrl('api/v1/sandbox/activate');
    const body: Record<string, unknown> = {
      mode: 'sim',
      scene: bundle.scene_id,
      tool: bundle.tool_id,
    };
    if (typeof seed === 'number' && Number.isFinite(seed)) {
      body.seed = seed;
    }

    const runQueuedActivate = async () => {
      if (gen !== this.endpointGeneration || queueGen !== this.remoteActivationGen) {
        const err: any = new Error('Endpoint changed during sandbox activate');
        err.code = 'ENDPOINT_CHANGED';
        throw err;
      }
      if (actSeq !== this.activationSeq) {
        return;
      }

      // Bump bundleGeneration & clear cached snapshots BEFORE sending a server-mutating POST
      // so any already-in-flight runCycle/runSandboxBlocksLive sees PLAN_STALE, while preserving
      // confirmedBundle on a single failed activate (P0-T0.4) unless a prior queued activate succeeded (M3).
      this.bundleGeneration += 1;
      this.latestSnapshot = null;
      this.latestSnapshotBundleGen = -1;

      const markUncertainActivationState = () => {
        this.confirmedToolIdentity = null;
        this.confirmedSimIdentity = null;
        this.toolContext = null;
        this.remoteBundleNeedsSync = true;
        this.bundleGeneration += 1;
        this.latestSnapshot = null;
        this.latestSnapshotBundleGen = -1;
      };

      const ctl = typeof AbortController !== 'undefined' ? new AbortController() : null;
      if (ctl) {
        this.activeActivateAbortCtl = ctl;
      }
      const activateTimer = ctl ? setTimeout(() => ctl.abort(), 10000) : null;
      let res: Response;
      let errData: any = null;
      try {
        try {
          res = await this.fetchNoCookies(this.toFetchUrl(url), {
            method: 'POST',
            headers: this.withAuthHeaders({ 'Content-Type': 'application/json' }),
            body: JSON.stringify(body),
            ...(ctl ? { signal: ctl.signal } : {}),
          });
        } catch (fetchErr: any) {
          if (gen !== this.endpointGeneration || queueGen !== this.remoteActivationGen) {
            const err: any = new Error('Endpoint changed during sandbox activate');
            err.code = 'ENDPOINT_CHANGED';
            throw err;
          }
          markUncertainActivationState();
          const err: any = new Error(
            `Failed to activate sim sandbox: ${fetchErr?.name === 'AbortError' ? 'timeout' : fetchErr?.message || 'CONNECTION'}`
          );
          err.code = 'CONNECTION';
          throw err;
        }

        if (gen !== this.endpointGeneration || queueGen !== this.remoteActivationGen) {
          const err: any = new Error('Endpoint changed during sandbox activate');
          err.code = 'ENDPOINT_CHANGED';
          throw err;
        }
        if (!res.ok) {
          let jsonReadTimedOutOrFailed = false;
          if (typeof (res as any).json === 'function') {
            errData = await Promise.race([
              res.json().catch(() => {
                jsonReadTimedOutOrFailed = true;
                return null;
              }),
              ctl
                ? new Promise<null>((resolve) => {
                    if (ctl.signal.aborted) {
                      jsonReadTimedOutOrFailed = true;
                      resolve(null);
                      return;
                    }
                    ctl.signal.addEventListener(
                      'abort',
                      () => {
                        jsonReadTimedOutOrFailed = true;
                        resolve(null);
                      },
                      { once: true }
                    );
                  })
                : Promise.resolve(null),
            ]);
          }
          if (gen !== this.endpointGeneration || queueGen !== this.remoteActivationGen) {
            const err: any = new Error('Endpoint changed during sandbox activate');
            err.code = 'ENDPOINT_CHANGED';
            throw err;
          }
          if (actSeq !== this.activationSeq) {
            if (ctl?.signal.aborted || jsonReadTimedOutOrFailed || res.status === 502 || res.status === 504) {
              markUncertainActivationState();
            }
            return;
          }
          if (ctl?.signal.aborted) {
            markUncertainActivationState();
            const err: any = new Error('Failed to activate sim sandbox: timeout');
            err.code = 'CONNECTION';
            throw err;
          }
          if (res.status === 502 || res.status === 504) {
            markUncertainActivationState();
          }
          const detail = errData?.error || errData?.message || res.statusText || `HTTP ${res.status}`;
          const err = new Error(`Failed to activate sim sandbox (${res.status}): ${detail}`);
          (err as any).code = errData?.code || 'CONNECTION';
          throw err;
        }
      } finally {
        if (activateTimer !== null) clearTimeout(activateTimer);
        if (this.activeActivateAbortCtl === ctl) {
          this.activeActivateAbortCtl = null;
        }
      }
      if (actSeq !== this.activationSeq) {
        // Server state already switched to this bundle even though a newer loadBundle is pending/queued:
        // invalidate prior confirmed bundle/identity so subsequent failure on the queued request cannot leave old O confirmed.
        this.confirmedToolIdentity = null;
        this.confirmedSimIdentity = null;
        this.toolContext = null;
        this.confirmedBundle = null;
        this.remoteBundleNeedsSync = true;
        this.bundleGeneration += 1;
        this.latestSnapshot = null;
        this.latestSnapshotBundleGen = -1;
        return;
      }

      this.confirmedToolIdentity = null;
      this.confirmedSimIdentity = null;
      this.toolContext = null;
      this.bundleGeneration += 1;
      this.latestSnapshot = null;
      this.latestSnapshotBundleGen = -1;
      this.currentBundle = bundle;
      this.confirmedBundle = bundle;
      this.remoteBundleNeedsSync = false;
    };

    if (queueGen === this.remoteActivationGen) {
      this.pendingRemoteActivationCount += 1;
    }
    const opPromise = this.remoteActivationQueue
      .then(runQueuedActivate, runQueuedActivate)
      .finally(() => {
        if (queueGen === this.remoteActivationGen) {
          this.pendingRemoteActivationCount = Math.max(0, this.pendingRemoteActivationCount - 1);
        }
      });
    if (queueGen === this.remoteActivationGen) {
      this.remoteActivationQueue = opPromise.then(
        () => undefined,
        () => undefined
      );
    }
    await opPromise;
  }

  public async reset(_seed?: number): Promise<void> {
    const epGen = this.endpointGeneration;
    try {
      await this.sendCommand('/api/v1/motion/home', {}, epGen);
    } catch (_) {}
  }

  public async setConfig(config: JobRunConfig): Promise<void> {
    this.currentConfig = config;
  }

  public async setIo(
    channel: string,
    value: boolean | number,
    expectedEndpointGen?: number,
    expectedBundleGen?: number,
    expectedRunOwnerId?: number
  ): Promise<void> {
    if (expectedEndpointGen !== undefined) {
      this.assertEndpointGeneration(expectedEndpointGen, 'setIo');
    }
    if (expectedBundleGen !== undefined) {
      this.assertBundleGeneration(expectedBundleGen, 'setIo');
    }
    if (expectedRunOwnerId !== undefined) {
      this.assertRunOwner(expectedRunOwnerId, 'setIo');
    }
    const url = this.resolveApiUrl('api/v1/sandbox/io');
    const res = await this.fetchNoCookies(this.toFetchUrl(url), {
      method: 'POST',
      headers: this.withAuthHeaders({ 'Content-Type': 'application/json' }),
      body: JSON.stringify({ [channel]: value }),
    });
    if (expectedEndpointGen !== undefined) {
      this.assertEndpointGeneration(expectedEndpointGen, 'setIo');
    }
    if (expectedBundleGen !== undefined) {
      this.assertBundleGeneration(expectedBundleGen, 'setIo');
    }
    if (expectedRunOwnerId !== undefined) {
      this.assertRunOwner(expectedRunOwnerId, 'setIo');
    }
    if (!res.ok) {
      const data = await res.json().catch(() => ({}));
      const err = new Error(
        data.message ||
          (data.code === 'IO_READONLY' ? 'IO_READONLY' : `setIo failed with HTTP ${res.status}`)
      );
      (err as any).code = data.code || 'INVALID_COMMAND';
      throw err;
    }
  }

  public setToolContext(
    toolId: string,
    manifest: ToolManifest | Record<string, any> | null = null,
    robotId?: string | null,
    toolXml?: string | null
  ): void {
    const cleanId = String(toolId ?? '').trim() || 'default';
    this.toolContext = {
      toolId: cleanId,
      manifest,
      robotId: robotId ?? null,
      toolXml: toolXml ?? null,
    };
  }

  private stageRemoteBundleSyncCheck(
    stateRes: { ok: boolean; status: number; data: any } | null,
    expectedTool?: string,
    expectedEndpointGen?: number,
    bundleSnap?: BundleFile | null,
    expectedBundleGen?: number
  ): EpisodeRunResult | null {
    if (expectedEndpointGen !== undefined && expectedEndpointGen !== this.endpointGeneration) {
      return {
        success: false,
        code: 'ENDPOINT_CHANGED' as any,
        message: 'Endpoint changed during sandbox state verification.',
        cycleTimeS: 0,
        simTimeS: 0,
        stagesCompleted: {},
        collisionOccurred: false,
        torqueHoldOccurred: false,
        finalIo: {},
      };
    }
    if (expectedBundleGen !== undefined && expectedBundleGen !== this.bundleGeneration) {
      return {
        success: false,
        code: 'PLAN_STALE',
        message: 'Loaded bundle changed during sandbox state verification.',
        cycleTimeS: 0,
        simTimeS: 0,
        stagesCompleted: {},
        collisionOccurred: false,
        torqueHoldOccurred: false,
        finalIo: {},
      };
    }
    const targetBundle = bundleSnap !== undefined ? bundleSnap : this.currentBundle;
    if (!targetBundle) return null;
    const st =
      stateRes?.ok &&
      stateRes.data &&
      typeof stateRes.data === 'object' &&
      !Array.isArray(stateRes.data)
        ? stateRes.data
        : null;
    const wantedTool =
      typeof expectedTool === 'string' && expectedTool.trim().length > 0
        ? expectedTool.trim()
        : typeof targetBundle.tool_id === 'string' && targetBundle.tool_id.trim().length > 0
          ? targetBundle.tool_id.trim()
          : '';
    const activeTool =
      typeof st?.active_tool === 'string' && st.active_tool.trim().length > 0
        ? st.active_tool.trim()
        : null;
    const toolMatches = Boolean(wantedTool) && activeTool !== null && activeTool === wantedTool;
    if (!st || st.active_scene !== targetBundle.scene_id || !toolMatches) {
      return {
        success: false,
        code: 'PLAN_STALE',
        message: st
          ? st.active_scene !== targetBundle.scene_id
            ? `Active armd scene '${String(st.active_scene ?? 'none')}' does not match loaded bundle '${targetBundle.scene_id}'.`
            : `Active armd tool '${String(st.active_tool ?? 'none')}' does not match configured tool '${wantedTool || 'none'}'.`
          : 'Unable to confirm active armd sandbox scene/tool before execution.',
        cycleTimeS: 0,
        simTimeS: 0,
        stagesCompleted: {},
        collisionOccurred: false,
        torqueHoldOccurred: false,
        finalIo: {},
      };
    }
    return null;
  }

  private assertEndpointGeneration(gen: number, phase = 'operation'): void {
    if (gen !== this.endpointGeneration) {
      const err: any = new Error(`Endpoint changed during ${phase}.`);
      err.code = 'ENDPOINT_CHANGED';
      throw err;
    }
  }

  private assertBundleGeneration(gen: number | undefined, phase = 'operation'): void {
    if (gen !== undefined && gen !== this.bundleGeneration) {
      const err: any = new Error(`Loaded bundle changed during ${phase}.`);
      err.code = 'PLAN_STALE';
      throw err;
    }
  }

  private assertRunOwner(runOwnerId: number | undefined, phase = 'operation'): void {
    if (runOwnerId !== undefined && runOwnerId !== this.activeRunOwnerId) {
      const err: any = new Error(`Run superseded by a newer execution during ${phase}.`);
      err.code = 'PLAN_STALE';
      throw err;
    }
  }

  private cloneBundleSnapshot(bundle: BundleFile | null): BundleFile | null {
    if (!bundle) return null;
    try {
      return structuredClone(bundle);
    } catch {
      return JSON.parse(JSON.stringify(bundle));
    }
  }

  private endpointChangedRunResult(phase = 'operation'): EpisodeRunResult {
    return {
      success: false,
      code: 'ENDPOINT_CHANGED' as any,
      message: `Endpoint changed during ${phase}.`,
      cycleTimeS: 0,
      simTimeS: 0,
      stagesCompleted: {},
      collisionOccurred: false,
      torqueHoldOccurred: false,
      finalIo: {},
    };
  }

  private wrapKeepoutSyncError(syncErr: any): Error {
    const err: any = new Error(
      `Failed to install keepout boxes before motion: ${syncErr?.message || String(syncErr)}`
    );
    err.code =
      syncErr?.code === 'LEASE_BUSY' ||
      syncErr?.code === 'CONNECTION' ||
      syncErr?.code === 'TIMEOUT' ||
      syncErr?.code === 'POLICY_REVISION_MISMATCH' ||
      syncErr?.code === 'ENDPOINT_CHANGED'
        ? syncErr.code
        : 'KEEPOUT_SYNC_FAILED';
    if (typeof syncErr?.current_revision === 'number') {
      err.current_revision = syncErr.current_revision;
    }
    return err;
  }

  private resolveToolManifestForId(
    toolId: string,
    bundleSnap?: BundleFile | null
  ): ToolManifest | Record<string, any> | null {
    const cleanId = String(toolId ?? '').trim() || 'default';
    if (
      this.toolContext &&
      this.toolContext.toolId === cleanId &&
      this.toolContext.manifest &&
      typeof this.toolContext.manifest === 'object' &&
      !Array.isArray(this.toolContext.manifest)
    ) {
      return this.toolContext.manifest;
    }
    const candidates =
      bundleSnap !== undefined ? [bundleSnap] : [this.currentBundle, this.confirmedBundle];
    for (const bundle of candidates) {
      if (!bundle) continue;
      const topManifest = bundle.tool_manifest;
      if (
        topManifest &&
        typeof topManifest === 'object' &&
        !Array.isArray(topManifest) &&
        String(topManifest.id ?? '').trim() === cleanId
      ) {
        return topManifest;
      }
      const packManifest = bundle.tool_packs?.[cleanId]?.tool_manifest;
      if (packManifest && typeof packManifest === 'object' && !Array.isArray(packManifest)) {
        return packManifest;
      }
      if (
        topManifest &&
        typeof topManifest === 'object' &&
        !Array.isArray(topManifest) &&
        String(bundle.tool_id ?? '').trim() === cleanId
      ) {
        return topManifest;
      }
    }
    return null;
  }

  private resolveToolXmlForId(toolId: string, bundleSnap?: BundleFile | null): string | null {
    const cleanId = String(toolId ?? '').trim() || 'default';
    if (
      this.toolContext &&
      this.toolContext.toolId === cleanId &&
      typeof this.toolContext.toolXml === 'string' &&
      this.toolContext.toolXml.trim().length > 0
    ) {
      return this.toolContext.toolXml;
    }
    const candidates =
      bundleSnap !== undefined ? [bundleSnap] : [this.currentBundle, this.confirmedBundle];
    for (const bundle of candidates) {
      if (!bundle) continue;
      const packXml = bundle.tool_packs?.[cleanId]?.tool_xml;
      if (typeof packXml === 'string' && packXml.trim().length > 0) {
        return packXml;
      }
    }
    return null;
  }

  private parseActiveToolInfo(raw: unknown): ActiveToolInfo | null {
    if (!raw || typeof raw !== 'object' || Array.isArray(raw)) return null;
    const obj = raw as Record<string, any>;

    if (obj.schema_version !== 1) return null;
    if (typeof obj.id !== 'string' || !SANDBOX_PACK_ID_RE.test(obj.id)) return null;
    const id = obj.id;

    if (typeof obj.is_stock !== 'boolean') return null;
    if (typeof obj.commissioning_required !== 'boolean') return null;

    if (typeof obj.kind !== 'string' || !VALID_TOOL_KINDS.has(obj.kind)) return null;
    const kind = obj.kind;

    if (typeof obj.config_digest !== 'string' || !TOOL_CONFIG_DIGEST_RE.test(obj.config_digest)) {
      return null;
    }
    const configDigest = obj.config_digest;

    if (!Array.isArray(obj.tcp_offset_m) || obj.tcp_offset_m.length !== 3) return null;
    const tcpOffset: [number, number, number] = [0, 0, 0];
    for (let i = 0; i < 3; i++) {
      const val = obj.tcp_offset_m[i];
      if (typeof val !== 'number' || !Number.isFinite(val)) return null;
      tcpOffset[i] = Object.is(val, -0) || val === 0 ? 0 : val;
    }
    const tcpNorm = Math.hypot(tcpOffset[0], tcpOffset[1], tcpOffset[2]);
    if (tcpNorm > MAX_TCP_OFFSET_NORM_M + 1e-12) return null;

    if (obj.pack_digest !== undefined && obj.pack_digest !== null) {
      if (typeof obj.pack_digest !== 'string' || !PACK_DIGEST_RE.test(obj.pack_digest)) {
        return null;
      }
    }

    // Bidirectional stock consistency invariants
    const isZeroOffset = tcpOffset[0] === 0 && tcpOffset[1] === 0 && tcpOffset[2] === 0;
    if (obj.is_stock) {
      if (id !== 'default' || kind !== 'gripper' || obj.commissioning_required !== false || !isZeroOffset) {
        return null;
      }
    } else if (id === 'default') {
      return null;
    }

    return {
      schema_version: 1,
      id,
      is_stock: obj.is_stock,
      kind,
      tcp_offset_m: tcpOffset,
      config_digest: configDigest,
      pack_digest: typeof obj.pack_digest === 'string' ? obj.pack_digest : null,
      commissioning_required: obj.commissioning_required,
    };
  }

  /**
   * Verify live supervisor `/api/v1/observation/schema` `active_tool` identity (`id` + `config_digest`)
   * and commissioning state (`commissioning_required === false`).
   * Omitted or malformed `active_tool` is rejected for ALL tools (including stock `default`).
   */
  public async verifyLiveToolIdentity(opts?: {
    expectedToolId?: string;
    expectedToolManifest?: ToolManifest | Record<string, any> | null;
    expectedToolXml?: string | null;
    expectedConfigDigest?: string | null;
    robotId?: string | null;
    resolvedGripperPolicy?: Record<string, any> | null;
    endpointGen?: number;
    expectedBundle?: BundleFile | null;
    bundleGen?: number;
    schemaRes?: { ok: boolean; status: number; data: any };
  }): Promise<{
    ok: boolean;
    schema?: ObservationSchema;
    activeTool?: ActiveToolInfo | null;
    expectedToolId: string;
    expectedConfigDigest?: string | null;
    failure?: EpisodeRunResult;
  }> {
    const epGen = opts?.endpointGen ?? this.endpointGeneration;
    const bGen = opts?.bundleGen ?? this.bundleGeneration;
    const bundleSnap = opts?.expectedBundle !== undefined ? opts.expectedBundle : this.currentBundle;
    const configRobotSnap = opts?.robotId ?? this.toolContext?.robotId ?? bundleSnap?.robot ?? this.currentConfig?.robot ?? null;
    const wantedTool =
      String(
        opts?.expectedToolId ?? this.currentConfig?.toolId ?? bundleSnap?.tool_id ?? 'default'
      ).trim() || 'default';

    const makeFail = (code: string, message: string): EpisodeRunResult => ({
      success: false,
      code: code as any,
      message,
      cycleTimeS: 0,
      simTimeS: 0,
      stagesCompleted: {},
      collisionOccurred: false,
      torqueHoldOccurred: false,
      finalIo: {},
    });

    const schemaRes = opts?.schemaRes ?? (await this.fetchJsonSafe('api/v1/observation/schema'));
    if (epGen !== this.endpointGeneration) {
      return {
        ok: false,
        expectedToolId: wantedTool,
        failure: this.endpointChangedRunResult('tool identity verification'),
      };
    }
    if (bGen !== this.bundleGeneration) {
      return {
        ok: false,
        expectedToolId: wantedTool,
        failure: makeFail('PLAN_STALE', 'Loaded bundle changed during tool identity verification.'),
      };
    }
    if (bGen !== this.bundleGeneration) {
      return {
        ok: false,
        expectedToolId: wantedTool,
        failure: makeFail('PLAN_STALE', 'Loaded bundle changed during tool identity verification.'),
      };
    }

    if (
      !schemaRes.ok ||
      !schemaRes.data ||
      typeof schemaRes.data !== 'object' ||
      Array.isArray(schemaRes.data)
    ) {
      const code = !schemaRes.ok && schemaRes.status === 0 ? 'CONNECTION' : 'PLAN_STALE';
      return {
        ok: false,
        expectedToolId: wantedTool,
        failure: makeFail(
          code,
          'Unable to verify active tool identity: /api/v1/observation/schema is missing or unreadable.'
        ),
      };
    }

    const schema = schemaRes.data as ObservationSchema;
    const rawActiveTool = schema.active_tool;

    if (rawActiveTool === undefined || rawActiveTool === null) {
      return {
        ok: false,
        schema,
        activeTool: null,
        expectedToolId: wantedTool,
        failure: makeFail(
          'PLAN_STALE',
          `armd /api/v1/observation/schema omitted 'active_tool'; refusing physical execution for '${wantedTool}' without explicit v1 tool identity.`
        ),
      };
    }

    const activeTool = this.parseActiveToolInfo(rawActiveTool);
    if (!activeTool) {
      return {
        ok: false,
        schema,
        activeTool: null,
        expectedToolId: wantedTool,
        failure: makeFail(
          'PLAN_STALE',
          'Malformed active_tool payload in /api/v1/observation/schema.'
        ),
      };
    }

    if (activeTool.id !== wantedTool) {
      return {
        ok: false,
        schema,
        activeTool,
        expectedToolId: wantedTool,
        failure: makeFail(
          'PLAN_STALE',
          `Active armd tool '${activeTool.id}' does not match configured tool '${wantedTool}'.`
        ),
      };
    }

    if (wantedTool === 'default' && activeTool.is_stock === false) {
      return {
        ok: false,
        schema,
        activeTool,
        expectedToolId: wantedTool,
        failure: makeFail('PLAN_STALE', "Active armd tool 'default' reported is_stock=false."),
      };
    }
    if (wantedTool !== 'default' && activeTool.is_stock === true) {
      return {
        ok: false,
        schema,
        activeTool,
        expectedToolId: wantedTool,
        failure: makeFail(
          'PLAN_STALE',
          `Non-stock tool '${wantedTool}' cannot run when armd reports is_stock=true.`
        ),
      };
    }

    const manifest = opts?.expectedToolManifest ?? this.resolveToolManifestForId(wantedTool, bundleSnap);
    const toolXml = opts?.expectedToolXml ?? this.resolveToolXmlForId(wantedTool, bundleSnap);
    const rawRobot =
      configRobotSnap ??
      schema.profile_id ??
      schema.robot ??
      'b601dm';
    const normalizedRobot = normalizeRobotIdForToolDigest(rawRobot) || 'b601dm';

    if (wantedTool !== 'default' && !manifest && !opts?.expectedConfigDigest) {
      return {
        ok: false,
        schema,
        activeTool,
        expectedToolId: wantedTool,
        failure: makeFail(
          'PLAN_STALE',
          `Missing local bundle tool_manifest for non-stock tool '${wantedTool}'; refusing execution without independent config_digest verification.`
        ),
      };
    }

    let computedDigest: string | null = null;
    if (manifest || wantedTool === 'default') {
      const effectiveManifest: Record<string, any> =
        manifest && Object.keys(manifest).length > 0
          ? { ...(manifest as Record<string, any>), ...(manifest.id ? {} : { id: wantedTool }) }
          : { id: 'default', kind: 'gripper' };
      try {
        computedDigest = await computeToolConfigDigest(
          effectiveManifest,
          normalizedRobot,
          opts?.resolvedGripperPolicy ?? null,
          { toolXml }
        );
      } catch (err: any) {
        if (epGen !== this.endpointGeneration) {
          return {
            ok: false,
            expectedToolId: wantedTool,
            failure: this.endpointChangedRunResult('tool digest computation'),
          };
        }
        return {
          ok: false,
          schema,
          activeTool,
          expectedToolId: wantedTool,
          failure: makeFail(
            'PLAN_STALE',
            `Failed to compute canonical tool config digest for '${wantedTool}': ${err?.message ?? err}`
          ),
        };
      }
      if (epGen !== this.endpointGeneration) {
        return {
          ok: false,
          expectedToolId: wantedTool,
          failure: this.endpointChangedRunResult('tool digest computation'),
        };
      }
      if (bGen !== this.bundleGeneration) {
        return {
          ok: false,
          expectedToolId: wantedTool,
          failure: makeFail('PLAN_STALE', 'Loaded bundle changed during tool digest computation.'),
        };
      }
    }

    const stampMismatch = this.checkLocalManifestDigestStamp(manifest, computedDigest, wantedTool);
    if (stampMismatch) {
      return {
        ok: false,
        schema,
        activeTool,
        expectedToolId: wantedTool,
        expectedConfigDigest: computedDigest,
        failure: makeFail('PLAN_STALE', stampMismatch),
      };
    }

    let expectedDigest: string | null = null;
    if (typeof opts?.expectedConfigDigest === 'string' && opts.expectedConfigDigest.trim().length > 0) {
      const explicitOpt = opts.expectedConfigDigest.trim();
      if (!TOOL_CONFIG_DIGEST_RE.test(explicitOpt)) {
        return {
          ok: false,
          schema,
          activeTool,
          expectedToolId: wantedTool,
          failure: makeFail('PLAN_STALE', `Invalid expectedConfigDigest '${explicitOpt}'.`),
        };
      }
      if (computedDigest && explicitOpt !== computedDigest) {
        return {
          ok: false,
          schema,
          activeTool,
          expectedToolId: wantedTool,
          expectedConfigDigest: computedDigest,
          failure: makeFail(
            'PLAN_STALE',
            `Expected digest '${explicitOpt}' conflicts with bundle digest '${computedDigest}' for '${wantedTool}'.`
          ),
        };
      }
      expectedDigest = explicitOpt;
    } else {
      expectedDigest = computedDigest;
    }

    if (!expectedDigest) {
      return {
        ok: false,
        schema,
        activeTool,
        expectedToolId: wantedTool,
        failure: makeFail(
          'PLAN_STALE',
          `Unable to resolve independent expected config_digest for '${wantedTool}'.`
        ),
      };
    }

    if (activeTool.config_digest.toLowerCase() !== expectedDigest.toLowerCase()) {
      return {
        ok: false,
        schema,
        activeTool,
        expectedToolId: wantedTool,
        expectedConfigDigest: expectedDigest,
        failure: makeFail(
          'PLAN_STALE',
          `Active armd tool config_digest '${activeTool.config_digest}' does not match expected '${expectedDigest}' for '${wantedTool}'.`
        ),
      };
    }

    if (activeTool.commissioning_required) {
      return {
        ok: false,
        schema,
        activeTool,
        expectedToolId: wantedTool,
        expectedConfigDigest: expectedDigest,
        failure: makeFail(
          'COMMISSIONING_REQUIRED',
          `Active armd tool '${activeTool.id}' requires commissioning acceptance (commissioning_required=true); confirm via POST /api/v1/tool/commissioning/confirm before normal execution.`
        ),
      };
    }

    if (
      this.confirmedToolIdentity &&
      this.confirmedToolIdentity.endpointGen === epGen &&
      this.confirmedToolIdentity.toolId === wantedTool &&
      (activeTool.config_digest.toLowerCase() !== this.confirmedToolIdentity.configDigest.toLowerCase() ||
        (this.confirmedToolIdentity.packDigest !== null &&
          activeTool.pack_digest !== this.confirmedToolIdentity.packDigest))
    ) {
      return {
        ok: false,
        schema,
        activeTool,
        expectedToolId: wantedTool,
        expectedConfigDigest: this.confirmedToolIdentity.configDigest,
        failure: makeFail(
          'PLAN_STALE',
          activeTool.config_digest.toLowerCase() !== this.confirmedToolIdentity.configDigest.toLowerCase()
            ? `Cached armd tool config_digest '${this.confirmedToolIdentity.configDigest}' changed to '${activeTool.config_digest}'.`
            : `Cached armd tool pack_digest '${this.confirmedToolIdentity.packDigest}' changed to '${activeTool.pack_digest ?? 'none'}'.`
        ),
      };
    }

    if (epGen !== this.endpointGeneration) {
      return {
        ok: false,
        expectedToolId: wantedTool,
        failure: this.endpointChangedRunResult('tool identity verification'),
      };
    }
    if (bGen !== this.bundleGeneration) {
      return {
        ok: false,
        expectedToolId: wantedTool,
        failure: makeFail('PLAN_STALE', 'Loaded bundle changed during tool identity verification.'),
      };
    }

    this.confirmedToolIdentity = {
      toolId: activeTool.id,
      configDigest: activeTool.config_digest,
      packDigest: activeTool.pack_digest ?? null,
      endpointGen: epGen,
    };

    return {
      ok: true,
      schema,
      activeTool,
      expectedToolId: wantedTool,
      expectedConfigDigest: expectedDigest,
    };
  }

  private checkLocalManifestDigestStamp(
    manifest: ToolManifest | Record<string, any> | null | undefined,
    computedDigest: string | null,
    wantedTool: string
  ): string | null {
    if (!manifest || (manifest as any).config_digest === undefined || (manifest as any).config_digest === null) {
      return null;
    }
    const advertisedRaw = (manifest as any).config_digest;
    const advertised = typeof advertisedRaw === 'string' ? advertisedRaw.trim() : '';
    if (!TOOL_CONFIG_DIGEST_RE.test(advertised) || (computedDigest && advertised !== computedDigest)) {
      return `Local manifest config_digest '${String(advertisedRaw)}' does not match recomputed canonical digest '${computedDigest}' for '${wantedTool}'.`;
    }
    return null;
  }

  private normalizePackDigestValue(raw: unknown): string | null {
    if (typeof raw !== 'string') return null;
    const norm = raw.trim().toLowerCase();
    if (PACK_DIGEST_RE.test(norm)) return norm;
    if (FULL_SHA256_HEX_RE.test(norm)) return `sha256:${norm}`;
    return null;
  }

  /**
   * Unified atomic preflight for `runCycle`, `runSandboxBlocksLive`, and `moveToPose`:
   * - Re-verifies follower identity, remote bundle scene sync, and target tool/pack digests on EVERY dispatch
   * - Unknown follower (`null`) NEVER enters sim sandbox fallback; runs strict hardware verification
   * - Publishes `remoteBundleNeedsSync`, `confirmedBundle`, `confirmedToolIdentity`, and `confirmedSimIdentity` ONLY if all checks pass.
   */
  private async runLiveExecutionPreflight(opts: {
    expectedToolId?: string;
    expectedToolManifest?: ToolManifest | Record<string, any> | null;
    expectedToolXml?: string | null;
    robotId?: string | null;
    requiredIo?: ReadonlyArray<string>;
    endpointGen?: number;
    expectedBundle?: BundleFile | null;
    bundleGen?: number;
    runOwnerId?: number;
    signal?: AbortSignal;
  }): Promise<{ ok: true } | { ok: false; failure: EpisodeRunResult }> {
    const epGen = opts.endpointGen ?? this.endpointGeneration;
    const bGen = opts.bundleGen ?? this.bundleGeneration;
    const bundleSnap = opts.expectedBundle !== undefined ? opts.expectedBundle : this.currentBundle;
    const configRobotSnap = opts.robotId ?? this.toolContext?.robotId ?? bundleSnap?.robot ?? this.currentConfig?.robot ?? 'b601dm';
    const wantedTool =
      String(
        opts.expectedToolId ?? this.currentConfig?.toolId ?? bundleSnap?.tool_id ?? 'default'
      ).trim() || 'default';
    const requiredIo = opts.requiredIo ?? [];

    const makeFail = (code: string, message: string): EpisodeRunResult => ({
      success: false,
      code: code as any,
      message,
      cycleTimeS: 0,
      simTimeS: 0,
      stagesCompleted: {},
      collisionOccurred: false,
      torqueHoldOccurred: false,
      finalIo: {},
    });

    const checkRunContext = (phase: string): EpisodeRunResult | null => {
      if (opts.signal?.aborted) {
        return makeFail('CANCELLED', `Execution aborted by operator during ${phase}.`);
      }
      if (epGen !== this.endpointGeneration) {
        return this.endpointChangedRunResult(phase);
      }
      if (bGen !== this.bundleGeneration) {
        return makeFail('PLAN_STALE', `Loaded bundle changed during ${phase}.`);
      }
      if (this.pendingRemoteActivationCount > 0) {
        return makeFail('PLAN_STALE', `Remote sandbox activation is in progress during ${phase}.`);
      }
      if (opts.runOwnerId !== undefined && opts.runOwnerId < this.activeRunOwnerId) {
        return makeFail('PLAN_STALE', `Run superseded by newer execution or E-stop during ${phase}.`);
      }
      return null;
    };

    const initialErr = checkRunContext('preflight entry');
    if (initialErr) return { ok: false, failure: initialErr };

    // B01: Always perform a fresh positive supervisor probe on EVERY dispatch so a same-URL
    // sim-to-hardware backend restart never reuses a stale cached `follower === 'sim'`.
    // Keep the result in a dispatch-local constant (`probedFollower`) so an overlapping
    // `probeDevice()` overwriting `this.follower` during later awaits cannot alter branching.
    let probedFollower: string | null = null;
    if (!this.isMixedContentBlocked()) {
      const descRes = await this.fetchJsonSafe('api/v1/safety/describe');
      const postDescErr = checkRunContext('safety probe');
      if (postDescErr) return { ok: false, failure: postDescErr };
      if (descRes.ok) {
        probedFollower = this.extractFollower(descRes.data);
        this.follower = probedFollower;
        if (typeof descRes.data?.hardware?.operator_auth_enforced === 'boolean') {
          this.authEnforced = descRes.data.hardware.operator_auth_enforced;
        }
        this.safetyDescribeFetched = true;
      } else {
        probedFollower = null;
        this.follower = null;
        this.safetyDescribeFetched = false;
      }
    } else {
      probedFollower = null;
      this.follower = null;
      this.safetyDescribeFetched = false;
    }

    const stateRes = await this.fetchJsonSafe('api/v1/sandbox/state');
    const postStateErr = checkRunContext('sandbox state verification');
    if (postStateErr) return { ok: false, failure: postStateErr };

    const staleErr = this.stageRemoteBundleSyncCheck(stateRes, wantedTool, epGen, bundleSnap, bGen);
    if (staleErr) {
      return { ok: false, failure: staleErr };
    }

    const st =
      stateRes?.ok &&
      stateRes.data &&
      typeof stateRes.data === 'object' &&
      !Array.isArray(stateRes.data)
        ? stateRes.data
        : null;
    const stateMode = typeof st?.mode === 'string' ? st.mode.trim().toLowerCase() : '';

    // B01: Require dispatch-local probedFollower === 'sim' for sim/wasm branch; unknown follower (null)
    // or hardware follower MUST NEVER skip hardware identity checks even if sandbox/state reports mode=sim|wasm.
    const isExplicitSimFollower = probedFollower === 'sim';
    const isSimSandbox = isExplicitSimFollower && (stateMode === 'sim' || stateMode === 'wasm');

    if (requiredIo.length > 0 && !(isExplicitSimFollower && stateMode === 'sim')) {
      return {
        ok: false,
        failure: makeFail(
          'INVALID_COMMAND',
          `External hardware I/O (${requiredIo.join(', ')}) requires verified sim mode; refused on live/unverified armd.`
        ),
      };
    }

    let nextSimIdentity: {
      endpointGen: number;
      sceneId: string | null;
      toolId: string;
      sceneDigest: string | null;
      toolDigest: string | null;
      configDigest: string | null;
      remoteConfigDigest: string | null;
    } | null = null;

    if (isSimSandbox) {
      const sandboxTool =
        typeof st?.active_tool === 'string' && st.active_tool.trim().length > 0
          ? st.active_tool.trim()
          : null;
      if (sandboxTool !== null) {
        if (sandboxTool !== wantedTool) {
          return {
            ok: false,
            failure: makeFail(
              'PLAN_STALE',
              `Active sandbox tool '${sandboxTool}' does not match configured tool '${wantedTool}'.`
            ),
          };
        }
      } else {
        const schemaRes = await this.fetchJsonSafe('api/v1/observation/schema');
        const postSchemaErr = checkRunContext('sandbox tool verification');
        if (postSchemaErr) return { ok: false, failure: postSchemaErr };
        const rawSchemaTool = schemaRes?.ok ? (schemaRes.data as any)?.active_tool : undefined;
        const parsedSchemaTool = this.parseActiveToolInfo(rawSchemaTool);
        if (!parsedSchemaTool || parsedSchemaTool.id !== wantedTool) {
          return {
            ok: false,
            failure: makeFail(
              'PLAN_STALE',
              parsedSchemaTool
                ? `Active sandbox tool '${parsedSchemaTool.id}' does not match configured tool '${wantedTool}'.`
                : `Unable to confirm sandbox or schema active_tool identity for '${wantedTool}'.`
            ),
          };
        }
      }

      // M03: Verify local vs remote pack/config digests on every dispatch in sim mode
      // to catch same-ID replacement packs and post-success drift.
      const manifest = opts.expectedToolManifest ?? this.resolveToolManifestForId(wantedTool, bundleSnap);
      const toolXml = opts.expectedToolXml ?? this.resolveToolXmlForId(wantedTool, bundleSnap);
      const normalizedRobot = normalizeRobotIdForToolDigest(configRobotSnap) || 'b601dm';

      let expectedConfigDigest: string | null = null;
      if (manifest || wantedTool === 'default') {
        const effectiveManifest: Record<string, any> =
          manifest && Object.keys(manifest).length > 0
            ? { ...(manifest as Record<string, any>), ...(manifest.id ? {} : { id: wantedTool }) }
            : { id: 'default', kind: 'gripper' };
        try {
          expectedConfigDigest = await computeToolConfigDigest(
            effectiveManifest,
            normalizedRobot,
            null,
            { toolXml }
          );
        } catch (err: any) {
          const digestCatchErr = checkRunContext('tool digest computation');
          if (digestCatchErr) return { ok: false, failure: digestCatchErr };
          return {
            ok: false,
            failure: makeFail(
              'PLAN_STALE',
              `Failed to compute canonical tool config digest for '${wantedTool}': ${err?.message ?? err}`
            ),
          };
        }
        const postDigestErr = checkRunContext('tool digest computation');
        if (postDigestErr) return { ok: false, failure: postDigestErr };
        const stampMismatch = this.checkLocalManifestDigestStamp(manifest, expectedConfigDigest, wantedTool);
        if (stampMismatch) {
          return { ok: false, failure: makeFail('PLAN_STALE', stampMismatch) };
        }
      }

      const bundleAny = bundleSnap as any;
      const localPack = bundleSnap?.tool_packs?.[wantedTool] as any;
      const expectedToolPackDigest = this.normalizePackDigestValue(
        localPack?.tool_digest ??
          localPack?.digest ??
          (bundleSnap?.tool_id === wantedTool
            ? bundleAny?.tool_digest ?? bundleAny?.toolDigest
            : null) ??
          (manifest as any)?.pack_digest
      );
      if (wantedTool !== 'default' && !expectedConfigDigest && !expectedToolPackDigest) {
        return {
          ok: false,
          failure: makeFail(
            'PLAN_STALE',
            `Missing local bundle tool_manifest or valid pack_digest for non-stock tool '${wantedTool}'; refusing sim dispatch without independent verification.`
          ),
        };
      }
      const expectedSceneDigest = this.normalizePackDigestValue(
        bundleAny?.scene_digest ?? bundleAny?.sceneDigest
      );

      const bundleRes = await this.fetchJsonSafe('api/v1/sandbox/bundle');
      const postBundleErr = checkRunContext('sandbox bundle verification');
      if (postBundleErr) return { ok: false, failure: postBundleErr };
      const bundleData =
        bundleRes?.ok &&
        bundleRes.data &&
        typeof bundleRes.data === 'object' &&
        !Array.isArray(bundleRes.data)
          ? (bundleRes.data as Record<string, any>)
          : null;
      const hasStructuredBundle = Boolean(
        bundleData &&
          ('active_scene' in bundleData ||
            'active_tool' in bundleData ||
            'tool_digest' in bundleData ||
            'tool_pack_digest' in bundleData ||
            'scene_digest' in bundleData ||
            'scene_pack_digest' in bundleData ||
            'tool_manifest' in bundleData)
      );

      if (hasStructuredBundle && bundleData) {
        if (
          typeof bundleData.active_scene === 'string' &&
          bundleSnap &&
          bundleData.active_scene.trim() !== bundleSnap.scene_id
        ) {
          return {
            ok: false,
            failure: makeFail(
              'PLAN_STALE',
              `Active sandbox bundle scene '${bundleData.active_scene}' does not match '${bundleSnap.scene_id}'.`
            ),
          };
        }
        if (
          typeof bundleData.active_tool === 'string' &&
          bundleData.active_tool.trim() !== wantedTool
        ) {
          return {
            ok: false,
            failure: makeFail(
              'PLAN_STALE',
              `Active sandbox bundle tool '${bundleData.active_tool}' does not match '${wantedTool}'.`
            ),
          };
        }
      }

      const remoteSceneDigest = this.normalizePackDigestValue(
        bundleData?.scene_pack_digest ??
          bundleData?.scene_digest ??
          st?.scene_pack_digest ??
          st?.scene_digest
      );
      const remoteToolDigest = this.normalizePackDigestValue(
        bundleData?.tool_pack_digest ??
          bundleData?.tool_digest ??
          st?.tool_pack_digest ??
          st?.tool_digest
      );

      if (expectedSceneDigest && remoteSceneDigest !== expectedSceneDigest) {
        return {
          ok: false,
          failure: makeFail(
            'PLAN_STALE',
            `Active sandbox scene digest '${remoteSceneDigest ?? 'none'}' does not match expected '${expectedSceneDigest}'.`
          ),
        };
      }
      if (expectedToolPackDigest && remoteToolDigest !== expectedToolPackDigest) {
        return {
          ok: false,
          failure: makeFail(
            'PLAN_STALE',
            `Active sandbox tool digest '${remoteToolDigest ?? 'none'}' does not match expected '${expectedToolPackDigest}' for '${wantedTool}'.`
          ),
        };
      }

      let remoteConfigDigest: string | null = null;
      const remoteManifest =
        bundleData?.tool_manifest &&
        typeof bundleData.tool_manifest === 'object' &&
        !Array.isArray(bundleData.tool_manifest)
          ? (bundleData.tool_manifest as Record<string, any>)
          : null;
      if (remoteManifest) {
        // M03: Never fill missing remote identity fields (robot, id, kind, tool_xml) from local expectations.
        const remoteRobotRaw =
          typeof bundleData?.robot === 'string' && bundleData.robot.trim().length > 0
            ? bundleData.robot.trim()
            : typeof st?.robot === 'string' && st.robot.trim().length > 0
              ? st.robot.trim()
              : '';
        if (!remoteRobotRaw) {
          return {
            ok: false,
            failure: makeFail(
              'PLAN_STALE',
              `Remote sandbox bundle for '${wantedTool}' is missing required 'robot' identity field.`
            ),
          };
        }
        const remoteRobot = normalizeRobotIdForToolDigest(remoteRobotRaw);
        const remoteManifestId =
          typeof remoteManifest.id === 'string' ? remoteManifest.id.trim() : '';
        if (!remoteManifestId) {
          return {
            ok: false,
            failure: makeFail(
              'PLAN_STALE',
              `Remote sandbox tool_manifest for '${wantedTool}' is missing required 'id' field.`
            ),
          };
        }
        if (remoteManifestId !== wantedTool) {
          return {
            ok: false,
            failure: makeFail(
              'PLAN_STALE',
              `Remote sandbox tool_manifest id '${remoteManifestId}' does not match expected '${wantedTool}'.`
            ),
          };
        }
        if (typeof remoteManifest.kind !== 'string' || remoteManifest.kind.trim().length === 0) {
          return {
            ok: false,
            failure: makeFail(
              'PLAN_STALE',
              `Remote sandbox tool_manifest for '${wantedTool}' is missing required 'kind' field.`
            ),
          };
        }
        const remoteXml = typeof bundleData?.tool_xml === 'string' ? bundleData.tool_xml : null;
        try {
          remoteConfigDigest = await computeToolConfigDigest(
            remoteManifest,
            remoteRobot,
            null,
            { toolXml: remoteXml }
          );
        } catch (err: any) {
          const remoteDigestErr = checkRunContext('remote tool digest computation');
          if (remoteDigestErr) return { ok: false, failure: remoteDigestErr };
          return {
            ok: false,
            failure: makeFail(
              'PLAN_STALE',
              `Remote sandbox tool_manifest for '${wantedTool}' is invalid: ${err?.message ?? err}`
            ),
          };
        }
        const postRemoteDigestErr = checkRunContext('remote tool digest computation');
        if (postRemoteDigestErr) return { ok: false, failure: postRemoteDigestErr };
        if (
          remoteManifest.config_digest !== undefined &&
          remoteManifest.config_digest !== null &&
          (typeof remoteManifest.config_digest !== 'string' ||
            remoteManifest.config_digest.trim().toLowerCase() !== remoteConfigDigest.toLowerCase())
        ) {
          return {
            ok: false,
            failure: makeFail(
              'PLAN_STALE',
              `Remote sandbox tool_manifest config_digest '${String(remoteManifest.config_digest)}' does not match recomputed '${remoteConfigDigest}' for '${wantedTool}'.`
            ),
          };
        }
        if (
          expectedConfigDigest &&
          remoteConfigDigest.toLowerCase() !== expectedConfigDigest.toLowerCase()
        ) {
          return {
            ok: false,
            failure: makeFail(
              'PLAN_STALE',
              `Remote sandbox tool config_digest '${remoteConfigDigest}' does not match expected '${expectedConfigDigest}' for '${wantedTool}'.`
            ),
          };
        }
      }

      // M03: First non-stock sim dispatch MUST establish matched independent remote evidence
      // (a local+remote validated config_digest match or a local+remote valid pack_digest match).
      const configDigestMatched = Boolean(
        expectedConfigDigest &&
          remoteConfigDigest &&
          remoteConfigDigest.toLowerCase() === expectedConfigDigest.toLowerCase()
      );
      const packDigestMatched = Boolean(
        expectedToolPackDigest &&
          remoteToolDigest &&
          remoteToolDigest === expectedToolPackDigest
      );
      const hasIndependentRemoteEvidence = configDigestMatched || packDigestMatched;
      if (wantedTool !== 'default' && !hasIndependentRemoteEvidence) {
        return {
          ok: false,
          failure: makeFail(
            'PLAN_STALE',
            `Remote sandbox bundle for non-stock tool '${wantedTool}' is missing matching tool_manifest or pack_digest evidence.`
          ),
        };
      }

      const curSceneId = bundleSnap?.scene_id ?? null;
      if (
        this.confirmedSimIdentity &&
        this.confirmedSimIdentity.endpointGen === epGen &&
        this.confirmedSimIdentity.sceneId === curSceneId &&
        this.confirmedSimIdentity.toolId === wantedTool
      ) {
        if (
          this.confirmedSimIdentity.sceneDigest &&
          remoteSceneDigest !== this.confirmedSimIdentity.sceneDigest
        ) {
          return {
            ok: false,
            failure: makeFail(
              'PLAN_STALE',
              `Cached sandbox scene digest '${this.confirmedSimIdentity.sceneDigest}' drifted to '${remoteSceneDigest ?? 'none'}'.`
            ),
          };
        }
        if (
          this.confirmedSimIdentity.toolDigest &&
          remoteToolDigest !== this.confirmedSimIdentity.toolDigest
        ) {
          return {
            ok: false,
            failure: makeFail(
              'PLAN_STALE',
              `Cached sandbox tool digest '${this.confirmedSimIdentity.toolDigest}' drifted to '${remoteToolDigest ?? 'none'}' for '${wantedTool}'.`
            ),
          };
        }
        // M03: Disappearance of previously verified remote tool_manifest evidence is PLAN_STALE
        if (this.confirmedSimIdentity.remoteConfigDigest && !remoteConfigDigest) {
          return {
            ok: false,
            failure: makeFail(
              'PLAN_STALE',
              `Previously verified remote sandbox tool_manifest evidence ('${this.confirmedSimIdentity.remoteConfigDigest}') disappeared for '${wantedTool}'.`
            ),
          };
        }
        if (
          this.confirmedSimIdentity.configDigest &&
          remoteConfigDigest &&
          remoteConfigDigest.toLowerCase() !== this.confirmedSimIdentity.configDigest.toLowerCase()
        ) {
          return {
            ok: false,
            failure: makeFail(
              'PLAN_STALE',
              `Cached sandbox tool config_digest '${this.confirmedSimIdentity.configDigest}' drifted to '${remoteConfigDigest}' for '${wantedTool}'.`
            ),
          };
        }
      }

      // M03: Keep observed remote identity strictly separate from local expectedConfigDigest.
      nextSimIdentity = {
        endpointGen: epGen,
        sceneId: curSceneId,
        toolId: wantedTool,
        sceneDigest: remoteSceneDigest,
        toolDigest: remoteToolDigest,
        configDigest: remoteConfigDigest,
        remoteConfigDigest,
      };
    } else {
      const toolVerify = await this.verifyLiveToolIdentity({
        expectedToolId: wantedTool,
        expectedToolManifest: opts.expectedToolManifest,
        expectedToolXml: opts.expectedToolXml,
        robotId: configRobotSnap,
        endpointGen: epGen,
        expectedBundle: bundleSnap,
        bundleGen: bGen,
      });
      const postToolVerifyErr = checkRunContext('tool identity verification');
      if (postToolVerifyErr) return { ok: false, failure: postToolVerifyErr };
      if (!toolVerify.ok && toolVerify.failure) {
        return { ok: false, failure: toolVerify.failure };
      }
    }

    const finalPreflightErr = checkRunContext('preflight verification');
    if (finalPreflightErr) return { ok: false, failure: finalPreflightErr };

    // Publish remote bundle & sim identity caches ONLY after full preflight succeeds
    if (nextSimIdentity) {
      this.confirmedSimIdentity = nextSimIdentity;
    }
    if (this.remoteBundleNeedsSync && bundleSnap && bGen === this.bundleGeneration) {
      this.remoteBundleNeedsSync = false;
      this.confirmedBundle = bundleSnap;
    }

    return { ok: true };
  }

  public async runCycle(onProgress?: (snapshot: SimSnapshot) => void): Promise<EpisodeRunResult> {
    const startTime = Date.now();
    const epGen = this.endpointGeneration;
    const bundleGen = this.bundleGeneration;
    const stagesCompleted: Record<string, boolean> = {};
    let finalIo: Record<string, any> = {};

    // Snapshot config and bundle at entry so mid-flight mutations cannot redirect branches/parameters.
    const runCfg: JobRunConfig | null = this.currentConfig
      ? {
          ...this.currentConfig,
          customKeepoutBoxes: this.currentConfig.customKeepoutBoxes
            ? this.currentConfig.customKeepoutBoxes.map((b) => ({
                ...b,
                min: [...b.min] as [number, number, number],
                max: [...b.max] as [number, number, number],
              }))
            : undefined,
          sandboxScene: this.currentConfig.sandboxScene
            ? { ...this.currentConfig.sandboxScene }
            : undefined,
          requiredHardwareIo: this.currentConfig.requiredHardwareIo
            ? [...this.currentConfig.requiredHardwareIo]
            : undefined,
        }
      : null;
    const runBundle = this.cloneBundleSnapshot(this.currentBundle);

    const requiredIo = inferRequiredHardwareIo({
      toolId: runCfg?.toolId,
      configRequiredIo: runCfg?.requiredHardwareIo,
    });
    const myRunId = ++this.nextRunOwnerId;

    const preflight = await this.runLiveExecutionPreflight({
      expectedToolId: runCfg?.toolId ?? runBundle?.tool_id,
      robotId: runCfg?.robot ?? runBundle?.robot,
      requiredIo,
      endpointGen: epGen,
      expectedBundle: runBundle,
      bundleGen,
      runOwnerId: myRunId,
    });
    if (epGen !== this.endpointGeneration) {
      return this.endpointChangedRunResult('preflight verification');
    }
    if (bundleGen !== this.bundleGeneration || myRunId < this.activeRunOwnerId) {
      return {
        success: false,
        code: 'PLAN_STALE',
        message:
          myRunId < this.activeRunOwnerId
            ? 'Run superseded by newer execution during preflight verification.'
            : 'Loaded bundle changed during preflight verification.',
        cycleTimeS: 0,
        simTimeS: 0,
        stagesCompleted: {},
        collisionOccurred: false,
        torqueHoldOccurred: false,
        finalIo: {},
      };
    }
    if (!preflight.ok) return preflight.failure;
    this.activeRunOwnerId = myRunId;

    // 1. Acquire control lease (force: false unless already held via preemptLease)
    const alreadyHeld = this.generation > 0 && !this.leaseBusy;
    if (!alreadyHeld) {
      let controlRes: { ok: boolean; holder?: string; generation?: number };
      try {
        controlRes = await this.acquireLease(false, epGen);
      } catch (err: any) {
        if (err?.code === 'ENDPOINT_CHANGED' || epGen !== this.endpointGeneration) {
          return this.endpointChangedRunResult('lease acquisition');
        }
        return {
          success: false,
          code: 'CONNECTION',
          message: 'Unable to connect to armd backend: ' + (err?.message || 'Network error'),
          cycleTimeS: 0,
          simTimeS: 0,
          stagesCompleted: {},
          collisionOccurred: false,
          torqueHoldOccurred: false,
          finalIo: {},
        };
      }
      if (epGen !== this.endpointGeneration) {
        return this.endpointChangedRunResult('lease acquisition');
      }
      if (bundleGen !== this.bundleGeneration || this.activeRunOwnerId !== myRunId) {
        if (epGen === this.endpointGeneration && this.activeRunOwnerId === myRunId) {
          if (this.generation > 0) {
            await this.releaseLease().catch(() => {});
          }
          this.leaseHolder = null;
          this.stopHeartbeat();
        }
        return {
          success: false,
          code: 'PLAN_STALE',
          message:
            this.activeRunOwnerId !== myRunId
              ? 'Run superseded by newer execution during lease acquisition.'
              : 'Loaded bundle changed during lease acquisition.',
          cycleTimeS: 0,
          simTimeS: 0,
          stagesCompleted: {},
          collisionOccurred: false,
          torqueHoldOccurred: false,
          finalIo: {},
        };
      }

      if (!controlRes.ok) {
        this.leaseBusy = true;
        this.leaseHolder = controlRes.holder || 'cockpit';
        return {
          success: false,
          code: 'LEASE_BUSY',
          message: `Control lease held by '${this.leaseHolder}'. Use preemptLease() to override.`,
          cycleTimeS: 0,
          simTimeS: 0,
          stagesCompleted: {},
          collisionOccurred: false,
          torqueHoldOccurred: false,
          finalIo: {},
        };
      }
    }

    const assertCycleContext = () => {
      this.assertEndpointGeneration(epGen, 'runCycle');
      this.assertBundleGeneration(bundleGen, 'runCycle');
      this.assertRunOwner(myRunId, 'runCycle');
    };

    try {
      const closeAndRequireHolding = async (description = 'grasp') => {
        assertCycleContext();
        const res = await this.sendCommand(
          '/api/v1/action/gripper',
          {
            command: 'close',
            grasp: true,
          },
          epGen,
          bundleGen,
          myRunId
        );
        assertCycleContext();
        if ((res?.action && res.action.holding === false) || res?.holding === false) {
          const err: any = new Error(`${description} failed: NOT_HOLDING`);
          err.code = 'NOT_HOLDING';
          throw err;
        }
        return res;
      };

      // 2. Sync keepouts to device BEFORE enabling torque or issuing any motion
      if (runCfg?.keepoutActive) {
        try {
          assertCycleContext();
          const effectiveBoxes = computeEffectiveKeepoutBoxes({
            templateId: runCfg?.programId ?? runBundle?.scene_id,
            baseKeepouts: runBundle?.scene_manifest?.keepout_boxes ?? [],
            sandboxScene: runCfg?.sandboxScene,
            customKeepouts: runCfg?.customKeepoutBoxes ?? [],
            keepoutActive: true,
          });
          if (effectiveBoxes.length > 0) {
            assertCycleContext();
            await this.setKeepout(
              effectiveBoxes.map((b) => ({
                name: b.name,
                min_m: (b.min_m ?? b.min) as [number, number, number],
                max_m: (b.max_m ?? b.max) as [number, number, number],
              })),
              epGen,
              bundleGen,
              myRunId
            );
          }
        } catch (syncErr: any) {
          if (syncErr?.code === 'ENDPOINT_CHANGED' || syncErr?.code === 'PLAN_STALE') throw syncErr;
          throw this.wrapKeepoutSyncError(syncErr);
        }
      }

      assertCycleContext();
      // 3. Enable torque
      await this.sendCommand('/api/v1/torque', { enable: true }, epGen, bundleGen, myRunId);
      assertCycleContext();
      stagesCompleted.torque_enabled = true;

      // 3. Move home
      await this.sendCommand('/api/v1/motion/home', {}, epGen, bundleGen, myRunId);
      assertCycleContext();
      stagesCompleted.home = true;

      const snap0 = await this.getSnapshot(epGen, bundleGen, myRunId);
      assertCycleContext();
      if (snap0 && onProgress) {
        onProgress(snap0);
        assertCycleContext();
      }

      const speedScale = Math.min(0.3, Math.max(0.1, runCfg?.speedScale ?? 0.3));
      const sceneOrProg = (
        runCfg?.programId ||
        runBundle?.scene_id ||
        (runBundle as any)?.manifest?.id ||
        ''
      ).toLowerCase();

      if (
        sceneOrProg.includes('coffee') ||
        sceneOrProg.includes('level1') ||
        sceneOrProg.includes('level2')
      ) {
        // Coffee sequence
        await this.sendCommand('/api/v1/action/gripper', { command: 'open' }, epGen, bundleGen, myRunId);
        await this.sendCommand('/api/v1/action/move_to_pose', {
          name: 'scan',
          speed_scale: speedScale,
        }, epGen, bundleGen, myRunId);
        stagesCompleted.scan = true;

        await this.sendCommand('/api/v1/action/move_to_pose', {
          name: 'drip_approach',
          speed_scale: speedScale,
        }, epGen, bundleGen, myRunId);
        await this.sendCommand('/api/v1/action/move_to_pose', {
          name: 'drip_tray',
          speed_scale: speedScale,
        }, epGen, bundleGen, myRunId);
        await closeAndRequireHolding('cup_grasp');
        stagesCompleted.cup_on_tray = true;

        await this.sendCommand('/api/v1/action/move_to_pose', {
          name: 'brew_above',
          speed_scale: speedScale,
        }, epGen, bundleGen, myRunId);
        await this.sendCommand('/api/v1/action/move_to_pose', {
          name: 'brew_press',
          speed_scale: speedScale,
        }, epGen, bundleGen, myRunId);
        stagesCompleted.brew_pressed = true;
        stagesCompleted.brewed = true;

        await this.sendCommand('/api/v1/action/move_to_pose', {
          name: 'brew_above',
          speed_scale: speedScale,
        }, epGen, bundleGen, myRunId);
        await this.sendCommand('/api/v1/action/move_to_pose', {
          name: 'pickup_approach',
          speed_scale: speedScale,
        }, epGen, bundleGen, myRunId);
        await closeAndRequireHolding('cup_regrasp');
        await this.sendCommand('/api/v1/action/place', {
          pose: 'pickup_counter',
          speed_scale: speedScale,
        }, epGen, bundleGen, myRunId);
        stagesCompleted.cup_served = true;
      } else if (sceneOrProg.includes('so101')) {
        // SO-ARM101 sequence
        await this.sendCommand('/api/v1/action/gripper', { command: 'open' }, epGen, bundleGen, myRunId);
        await this.sendCommand('/api/v1/action/move_to_pose', {
          name: 'ready',
          speed_scale: speedScale,
        }, epGen, bundleGen, myRunId);
        stagesCompleted.ready = true;

        await this.sendCommand('/api/v1/action/move_to_pose', {
          name: 'above_pick',
          speed_scale: speedScale,
        }, epGen, bundleGen, myRunId);
        await this.sendCommand('/api/v1/action/move_to_pose', {
          name: 'pick_cube',
          speed_scale: speedScale,
        }, epGen, bundleGen, myRunId);
        await closeAndRequireHolding('pick_cube');
        stagesCompleted.cube_picked = true;

        await this.sendCommand('/api/v1/action/move_to_pose', {
          name: 'above_place',
          speed_scale: speedScale,
        }, epGen, bundleGen, myRunId);
        await this.sendCommand('/api/v1/action/place', {
          pose: 'place_cube',
          speed_scale: speedScale,
        }, epGen, bundleGen, myRunId);
        stagesCompleted.cube_placed = true;
        stagesCompleted.cube_sorted = true;

        await this.sendCommand('/api/v1/action/move_to_pose', {
          name: 'ready',
          speed_scale: speedScale,
        }, epGen, bundleGen, myRunId);
      } else if (sceneOrProg.includes('screwdriver')) {
        // Screwdriver sequence
        await this.sendCommand('/api/v1/action/move_to_pose', {
          name: 'ready',
          speed_scale: speedScale,
        }, epGen, bundleGen, myRunId);
        stagesCompleted.ready = true;

        await this.sendCommand('/api/v1/action/move_to_pose', {
          name: 'above_screw1',
          speed_scale: speedScale,
        }, epGen, bundleGen, myRunId);
        await this.sendCommand('/api/v1/action/move_to_pose', {
          name: 'fasten_screw1',
          speed_scale: speedScale,
        }, epGen, bundleGen, myRunId);
        await this.setIo('spindle_rpm', 300, epGen, bundleGen, myRunId);
        await this.setIo('spindle_rpm', 0, epGen, bundleGen, myRunId);
        stagesCompleted.screw1_fastened = true;

        await this.sendCommand('/api/v1/action/move_to_pose', {
          name: 'above_screw1',
          speed_scale: speedScale,
        }, epGen, bundleGen, myRunId);
        await this.sendCommand('/api/v1/action/move_to_pose', {
          name: 'above_screw2',
          speed_scale: speedScale,
        }, epGen, bundleGen, myRunId);
        await this.sendCommand('/api/v1/action/move_to_pose', {
          name: 'fasten_screw2',
          speed_scale: speedScale,
        }, epGen, bundleGen, myRunId);
        await this.setIo('spindle_rpm', 300, epGen, bundleGen, myRunId);
        await this.setIo('spindle_rpm', 0, epGen, bundleGen, myRunId);
        stagesCompleted.screw2_fastened = true;
        stagesCompleted.fastened = true;

        await this.sendCommand('/api/v1/action/move_to_pose', {
          name: 'ready',
          speed_scale: speedScale,
        }, epGen, bundleGen, myRunId);
      } else if (
        sceneOrProg.includes('policy') ||
        sceneOrProg.includes('level5') ||
        Boolean(runCfg?.policyEnabled)
      ) {
        const err: any = new Error(
          'Learned policy closed-loop servoing is not supported on live armd adapter without rebot-policy daemon'
        );
        err.code = 'INVALID_COMMAND';
        throw err;
      } else {
        // PCB / Level 3 / Level 4 / Inspection / Default
        await this.setIo('vacuum', false, epGen, bundleGen, myRunId).catch((e) => {
          if (e?.code === 'ENDPOINT_CHANGED' || e?.code === 'PLAN_STALE') throw e;
        });
        await this.sendCommand('/api/v1/action/gripper', { command: 'open' }, epGen, bundleGen, myRunId).catch((e) => {
          if (e?.code === 'ENDPOINT_CHANGED' || e?.code === 'PLAN_STALE') throw e;
        });
        await this.sendCommand('/api/v1/action/move_to_pose', {
          name: 'scan',
          speed_scale: speedScale,
        }, epGen, bundleGen, myRunId);
        stagesCompleted.scan = true;

        await this.sendCommand('/api/v1/action/move_to_pose', {
          name: 'infeed_approach',
          speed_scale: speedScale,
        }, epGen, bundleGen, myRunId);
        await this.sendCommand('/api/v1/action/move_to_pose', {
          name: 'infeed_pick',
          speed_scale: speedScale,
        }, epGen, bundleGen, myRunId);
        await this.setIo('vacuum', true, epGen, bundleGen, myRunId);
        stagesCompleted.pcb_picked = true;

        await this.sendCommand('/api/v1/action/move_to_pose', {
          name: 'divider_clear',
          speed_scale: speedScale,
        }, epGen, bundleGen, myRunId);

        const isInspection =
          sceneOrProg.includes('inspection') ||
          sceneOrProg.includes('level4') ||
          sceneOrProg.includes('template_pcb');

        if (isInspection) {
          await this.sendCommand('/api/v1/action/move_to_pose', {
            name: 'fixture_approach',
            speed_scale: speedScale,
          }, epGen, bundleGen, myRunId);
          await this.sendCommand('/api/v1/action/place', {
            pose: 'fixture_place',
            speed_scale: speedScale,
          }, epGen, bundleGen, myRunId);
          await this.setIo('vacuum', false, epGen, bundleGen, myRunId);

          const dwellS = runCfg?.dwellS ?? 0.1;
          await new Promise((r) => setTimeout(r, Math.min(2000, Math.max(50, dwellS * 1000))));
          assertCycleContext();

          const snap = await this.getSnapshot(epGen, bundleGen, myRunId);
          assertCycleContext();
          if (snap?.io) {
            finalIo = { ...snap.io };
          }
          if (typeof snap?.io?.fixture_test_pass !== 'boolean') {
            const err: any = new Error(
              'Fixture inspection result (fixture_test_pass) missing from armd snapshot I/O'
            );
            err.code = 'INVALID_COMMAND';
            throw err;
          }
          const fixturePass = snap.io.fixture_test_pass;
          stagesCompleted.fixture_tested = true;

          // Regrasp PCB
          await this.setIo('vacuum', true, epGen, bundleGen, myRunId);
          await this.sendCommand('/api/v1/action/move_to_pose', {
            name: 'fixture_approach',
            speed_scale: speedScale,
          }, epGen, bundleGen, myRunId);

          if (!fixturePass) {
            if (runCfg?.ngSorting) {
              await this.sendCommand('/api/v1/action/place', {
                pose: resolveCanonicalPoseName('ng_bin'),
                speed_scale: speedScale,
              }, epGen, bundleGen, myRunId);
              await this.setIo('vacuum', false, epGen, bundleGen, myRunId);
              stagesCompleted.ng_bin = true;
            } else {
              const err: any = new Error(
                'Defective board placed in pass bin (NG sorting disabled).'
              );
              err.code = 'INVALID_COMMAND';
              throw err;
            }
          } else {
            await this.sendCommand('/api/v1/action/place', {
              pose: 'pass_bin',
              speed_scale: speedScale,
            }, epGen, bundleGen, myRunId);
            await this.setIo('vacuum', false, epGen, bundleGen, myRunId);
            stagesCompleted.pass_bin = true;
          }
        } else {
          // Level 3 / standard PCB transfer
          await this.sendCommand('/api/v1/action/move_to_pose', {
            name: 'fixture_approach',
            speed_scale: speedScale,
          }, epGen, bundleGen, myRunId);
          await this.sendCommand('/api/v1/action/place', {
            pose: 'fixture_place',
            speed_scale: speedScale,
          }, epGen, bundleGen, myRunId);
          await this.setIo('vacuum', false, epGen, bundleGen, myRunId);
          stagesCompleted.pcb_placed = true;
        }
      }

      const finalSnap = await this.getSnapshot(epGen, bundleGen, myRunId);
      assertCycleContext();
      if (finalSnap && onProgress) {
        onProgress(finalSnap);
        assertCycleContext();
      }
      if (finalSnap?.io) {
        finalIo = { ...finalIo, ...finalSnap.io };
      }

      const elapsedS = (Date.now() - startTime) / 1000;
      return {
        success: true,
        code: null,
        cycleTimeS: elapsedS,
        simTimeS: elapsedS,
        stagesCompleted,
        collisionOccurred: false,
        torqueHoldOccurred: false,
        finalIo,
      };
    } catch (err: any) {
      if (epGen === this.endpointGeneration && this.activeRunOwnerId === myRunId) {
        await this.stop(epGen, myRunId).catch(() => {});
      }
      const elapsedS = (Date.now() - startTime) / 1000;
      const rawMsg = err?.message || String(err);
      let code: any = err?.code || null;
      if (!code) {
        if (rawMsg.includes('LEASE_BUSY')) code = 'LEASE_BUSY';
        else if (rawMsg.includes('COLLISION')) code = 'COLLISION';
        else if (rawMsg.includes('POSE_NOT_FOUND')) code = 'POSE_NOT_FOUND';
        else if (rawMsg.includes('ESTOP')) code = 'ESTOP';
        else if (rawMsg.includes('TIMEOUT')) code = 'TIMEOUT';
        else if (rawMsg.includes('CONNECTION')) code = 'CONNECTION';
        else if (rawMsg.includes('INVALID_COMMAND')) code = 'INVALID_COMMAND';
        else if (rawMsg.includes('NOT_HOLDING')) code = 'NOT_HOLDING';
        else {
          const match = rawMsg.match(/[A-Z][A-Z0-9_]{2,}/);
          code = match ? match[0] : 'FAILED';
        }
      }

      const failRes: EpisodeRunResult = {
        success: false,
        code,
        message: rawMsg,
        cycleTimeS: elapsedS,
        simTimeS: elapsedS,
        stagesCompleted,
        collisionOccurred: code === 'COLLISION',
        torqueHoldOccurred: code === 'TORQUE_HOLD',
        finalIo,
      };
      if (typeof err?.current_revision === 'number') {
        (failRes as any).current_revision = err.current_revision;
      }
      return failRes;
    } finally {
      if (epGen === this.endpointGeneration && this.activeRunOwnerId === myRunId) {
        if (this.generation > 0) {
          await this.releaseLease().catch(() => {});
        }
        this.leaseHolder = null;
        this.stopHeartbeat();
      }
    }
  }

  public async stop(
    expectedEndpointGen?: number,
    expectedRunOwnerId?: number,
    leaseGenOverride?: number
  ): Promise<void> {
    const epGen = expectedEndpointGen ?? this.endpointGeneration;
    if (epGen !== this.endpointGeneration) {
      return;
    }
    if (expectedRunOwnerId !== undefined && expectedRunOwnerId !== this.activeRunOwnerId) {
      return;
    }
    const effectiveGen = leaseGenOverride !== undefined ? leaseGenOverride : this.generation;
    if (this.ws && (this.ws.readyState === WebSocket.OPEN || this.ws.readyState === 1) && effectiveGen > 0) {
      try {
        await this.sendCommand(
          '/api/v1/motion/stop',
          {},
          epGen,
          undefined,
          expectedRunOwnerId,
          undefined,
          effectiveGen
        );
      } catch (_) {}
    }
  }

  public async emergencyStop(): Promise<void> {
    const epGen = this.endpointGeneration;
    const targetBaseUrl = this.apiBaseUrl;
    const capturedHeaders = this.withAuthHeaders();
    // Synchronously invalidate all in-flight runs (preflight, moveToPose, runCycle, runSandboxBlocksLive)
    // so none can proceed to acquire lease or emit /api/v1/torque or motion commands even if HTTP fails.
    const estopOwnerId = ++this.nextRunOwnerId;
    this.activeRunOwnerId = estopOwnerId;
    const interruptedGen = this.generation;
    if (interruptedGen > 0) {
      this.stopHeartbeat();
      this.generation = 0;
      this.leaseHolder = null;
    }
    let releasedInterrupted = false;
    const releaseInterruptedOnce = () => {
      if (releasedInterrupted || interruptedGen <= 0 || epGen !== this.endpointGeneration) {
        return;
      }
      releasedInterrupted = true;
      this.releaseInterruptedLease(interruptedGen);
    };

    const base = targetBaseUrl.endsWith('/') ? targetBaseUrl : `${targetBaseUrl}/`;
    const estopUrl = this.toFetchUrl(new URL('api/v1/safety/e_stop', base).href);
    // Fire-and-forget best-effort WS stop fenced with estopOwnerId & interruptedGen so a stalled /observation
    // never blocks HTTP e_stop and a delayed /motion/stop never fires under a newer run's generation.
    // Immediately emit compensating release_lease(interruptedGen) once (synchronously after /motion/stop if WS
    // is open and epoch_id is known, otherwise immediately alongside background stop()) so even simultaneously
    // stalled /observation and 403 res.json() cannot delay releasing the interrupted lease.
    if (interruptedGen > 0) {
      const wsReady = Boolean(this.ws && (this.ws.readyState === WebSocket.OPEN || this.ws.readyState === 1));
      if (wsReady && this.epochSeen) {
        try {
          const reqId = this.nextRequestId++;
          this.ws!.send(
            JSON.stringify({
              type: 'command',
              request_id: reqId,
              path: '/api/v1/motion/stop',
              body: {},
              generation: interruptedGen,
              epoch_id: this.epochId,
              client_id: this.clientId,
            })
          );
        } catch (_) {}
        releaseInterruptedOnce();
      } else {
        void this.stop(epGen, estopOwnerId, interruptedGen)
          .catch(() => {})
          .finally(releaseInterruptedOnce);
        if (wsReady) {
          releaseInterruptedOnce();
        }
      }
    }
    try {
      const res = await this.fetchNoCookies(
        estopUrl,
        capturedHeaders ? { method: 'POST', headers: capturedHeaders } : { method: 'POST' }
      );
      if (!res || !res.ok) {
        let detail = res ? `HTTP ${res.status}` : 'Empty response';
        let code = 'ESTOP_FAILED';
        if (res && typeof (res as any).json === 'function') {
          const data = await (res as any).json().catch(() => null);
          if (data?.message || data?.error) detail = String(data.message || data.error);
          if (data?.code) code = String(data.code);
          else if (res.status === 401 || res.status === 403) code = 'OPERATOR_REQUIRED';
        }
        const err: any = new Error(`Emergency stop failed: ${detail}`);
        err.code = code;
        if (res && typeof res.status === 'number') {
          err.status = res.status;
        }
        throw err;
      }
    } finally {
      releaseInterruptedOnce();
    }
  }

  private async fetchJsonSafe(relPath: string, timeoutMs = 4000): Promise<{ ok: boolean; status: number; data: any }> {
    const url = this.toFetchUrl(this.resolveApiUrl(relPath));
    const headers = this.withAuthHeaders();
    const hasAbort = typeof AbortController !== 'undefined';
    const ctl = hasAbort ? new AbortController() : null;
    const timer = ctl ? setTimeout(() => ctl.abort(), timeoutMs) : null;
    try {
      const init: RequestInit | undefined =
        ctl || headers
          ? {
              ...(ctl ? { signal: ctl.signal } : {}),
              ...(headers ? { headers } : {}),
            }
          : undefined;
      const res = await this.fetchNoCookies(url, init);
      const data = await res.json().catch(() => null);
      return { ok: Boolean(res.ok), status: res.status ?? (res.ok ? 200 : 500), data };
    } catch (err: any) {
      return { ok: false, status: 0, data: { error: err?.message || 'FETCH_ERROR' } };
    } finally {
      if (timer) clearTimeout(timer);
    }
  }

  private inferRobotFromSchema(schema: any): RobotId | null {
    if (!schema || typeof schema !== 'object') return null;
    const rawName = String(
      schema.robot ?? schema.profile ?? schema.arm ?? schema.model ?? ''
    ).toLowerCase();
    if (rawName.includes('so-arm101') || rawName.includes('so101')) return 'so-arm101';
    if (rawName.includes('b601')) return 'b601dm';
    const dof = Number(schema.dof ?? schema.arm_dof);
    if (dof === 6) return 'so-arm101';
    if (dof === 7) return 'b601dm';
    return null;
  }

  private isMixedContentBlocked(): boolean {
    if (typeof window === 'undefined' || typeof location === 'undefined') return false;
    try {
      const target = new URL(this.apiBaseUrl);
      const isLoopback =
        target.hostname === '127.0.0.1' ||
        target.hostname === 'localhost' ||
        target.hostname === '[::1]';
      return location.protocol === 'https:' && target.protocol === 'http:' && !isLoopback;
    } catch (_) {
      return false;
    }
  }

  public async probeDevice(): Promise<ArmdProbeResult> {
    if (this.isMixedContentBlocked()) {
      return {
        reachable: false,
        apiBaseUrl: this.apiBaseUrl,
        mixedContentBlocked: true,
        error: 'MIXED_CONTENT',
        capabilities: {},
        poses: [],
        keepoutCount: 0,
      };
    }

    const gen = this.endpointGeneration;
    const [schemaRes, safetyRes, posesRes, keepoutRes, obsRes] = await Promise.all([
      this.fetchJsonSafe('api/v1/observation/schema'),
      this.fetchJsonSafe('api/v1/safety/describe'),
      this.fetchJsonSafe('api/v1/poses'),
      this.fetchJsonSafe('api/v1/workspace/keepout'),
      this.fetchJsonSafe('api/v1/observation'),
    ]);

    if (gen !== this.endpointGeneration) {
      return {
        reachable: false,
        apiBaseUrl: this.apiBaseUrl,
        error: 'ENDPOINT_CHANGED',
        capabilities: {},
        poses: [],
        keepoutCount: 0,
      };
    }

    const reachable = schemaRes.ok || safetyRes.ok || obsRes.ok;
    if (!reachable) {
      const errMsg =
        schemaRes.data?.error || safetyRes.data?.error || obsRes.data?.error || 'CONNECTION';
      this.connected = false;
      this.follower = null;
      this.safetyDescribeFetched = false;
      return {
        reachable: false,
        apiBaseUrl: this.apiBaseUrl,
        error: String(errMsg),
        capabilities: {},
        poses: [],
        keepoutCount: 0,
      };
    }

    this.connected = true;
    if (obsRes.ok && typeof obsRes.data?.epoch_id === 'number' && Number.isFinite(obsRes.data.epoch_id)) {
      this.epochId = obsRes.data.epoch_id;
      this.epochSeen = true;
    }

    const schema = schemaRes.ok ? schemaRes.data : {};
    const safetyRaw = safetyRes.ok ? safetyRes.data : null;
    if (safetyRes.ok) {
      this.follower = this.extractFollower(safetyRaw);
      if (typeof safetyRaw?.hardware?.operator_auth_enforced === 'boolean') {
        this.authEnforced = safetyRaw.hardware.operator_auth_enforced;
      }
      this.safetyDescribeFetched = true;
    } else {
      this.follower = null;
      this.safetyDescribeFetched = false;
    }
    if (posesRes.ok) {
      const posesRev = this.parseRevision(posesRes.data?.revision);
      if (posesRev !== null) this.posesRevision = posesRev;
    }
    const rawPoses = posesRes.ok
      ? Array.isArray(posesRes.data)
        ? posesRes.data
        : posesRes.data?.poses ?? []
      : [];
    const topJointNames = Array.isArray(posesRes.data?.joint_names)
      ? posesRes.data.joint_names.map(String)
      : undefined;
    const poses: ArmdPoseEntry[] = rawPoses
      .filter((p: any) => p && typeof p.name === 'string')
      .map((p: any) => ({
        name: String(p.name),
        ...(typeof p.id === 'string' && p.id ? { id: p.id } : {}),
        ...(typeof p.pose_id === 'string' && p.pose_id
          ? { pose_id: p.pose_id }
          : typeof p.id === 'string' && p.id
            ? { pose_id: p.id }
            : {}),
        ...(Array.isArray(p.positions) ? { positions: p.positions.map(Number) } : {}),
        ...(typeof p.content_sha256 === 'string' ? { content_sha256: p.content_sha256 } : {}),
        ...(Array.isArray(p.joint_names)
          ? { joint_names: p.joint_names.map(String) }
          : topJointNames
            ? { joint_names: topJointNames }
            : {}),
        ...(p.stale !== undefined ? { stale: p.stale } : {}),
      }));

    if (keepoutRes.ok) {
      const keepoutRev = this.parseRevision(keepoutRes.data?.revision);
      if (keepoutRev !== null) this.keepoutRevision = keepoutRev;
    }
    const keepoutBoxes = keepoutRes.ok
      ? Array.isArray(keepoutRes.data)
        ? keepoutRes.data
        : keepoutRes.data?.boxes ?? []
      : [];

    const obs = obsRes.ok ? obsRes.data : null;
    const physicalEstop = Boolean(
      safetyRaw?.hardware?.physical_estop ?? safetyRaw?.physical_estop ?? true
    );

    const parsedActiveTool = this.parseActiveToolInfo(schema?.active_tool);
    const probeResult: ArmdProbeResult & { authEnforced?: boolean } = {
      reachable: true,
      apiBaseUrl: this.apiBaseUrl,
      robot: this.inferRobotFromSchema(schema),
      dof: typeof schema?.dof === 'number' ? schema.dof : undefined,
      armDof: typeof schema?.arm_dof === 'number' ? schema.arm_dof : undefined,
      capabilities: schema?.capabilities && typeof schema.capabilities === 'object' ? schema.capabilities : {},
      ...(parsedActiveTool ? { activeTool: parsedActiveTool } : {}),
      safety: safetyRaw
        ? { physical_estop: physicalEstop, limits: safetyRaw.limits, raw: safetyRaw }
        : undefined,
      poses,
      keepoutCount: Array.isArray(keepoutBoxes) ? keepoutBoxes.length : 0,
      observation: obs
        ? {
            safety_state: obs.safety_state,
            is_torqued: obs.is_torqued,
            fault: obs.fault ?? null,
            lease_owner: obs.lease_owner ?? obs.lease_holder ?? null,
            lease_busy: Boolean(obs.lease_busy),
            positions: obs.positions ?? obs.state?.positions,
          }
        : undefined,
      ...(typeof this.authEnforced === 'boolean' ? { authEnforced: this.authEnforced } : {}),
    };
    return probeResult;
  }

  public async listPoses(): Promise<ArmdPoseEntry[]> {
    const gen = this.endpointGeneration;
    const res = await this.fetchJsonSafe('api/v1/poses');
    if (!res.ok) return [];
    if (gen === this.endpointGeneration) {
      const posesRev = this.parseRevision(res.data?.revision);
      if (posesRev !== null) this.posesRevision = posesRev;
    }
    const raw = Array.isArray(res.data) ? res.data : res.data?.poses ?? [];
    const isValidJointArray = (v: unknown): v is string[] =>
      Array.isArray(v) && v.length > 0 && v.every((j) => typeof j === 'string' && j.trim().length > 0);
    const topJointNames = isValidJointArray(res.data?.joint_names)
      ? [...res.data.joint_names]
      : undefined;
    return raw
      .filter((p: any) => p && typeof p.name === 'string')
      .map((p: any) => {
        const resolvedJoints =
          p.joint_names !== undefined
            ? isValidJointArray(p.joint_names)
              ? [...p.joint_names]
              : undefined
            : topJointNames
              ? [...topJointNames]
              : undefined;
        return {
          name: String(p.name),
          ...(typeof p.id === 'string' && p.id ? { id: p.id } : {}),
          ...(typeof p.pose_id === 'string' && p.pose_id
            ? { pose_id: p.pose_id }
            : typeof p.id === 'string' && p.id
              ? { pose_id: p.id }
              : {}),
          ...(Array.isArray(p.positions) ? { positions: p.positions.map(Number) } : {}),
          ...(typeof p.content_sha256 === 'string' ? { content_sha256: p.content_sha256 } : {}),
          ...(resolvedJoints ? { joint_names: resolvedJoints } : {}),
          ...(p.stale !== undefined ? { stale: p.stale } : {}),
        };
      });
  }

  private normalizePackSummaries(rawList: unknown): ArmdSandboxPackSummary[] {
    if (!Array.isArray(rawList)) return [];
    return rawList
      .filter((item: any) => item && typeof item.id === 'string')
      .map((item: any) => ({
        id: String(item.id),
        name: String(item.name || item.id),
        ...(typeof item.version === 'string' ? { version: item.version } : {}),
        ...(typeof item.kind === 'string' ? { kind: item.kind } : {}),
        ...(typeof item.builtin === 'boolean' ? { builtin: item.builtin } : {}),
        ...(typeof item.format === 'string' ? { format: item.format } : {}),
        ...(typeof item.action_dim === 'number' ? { action_dim: item.action_dim } : {}),
      }));
  }

  public async fetchSandboxCatalog(): Promise<ArmdSandboxCatalogResult> {
    if (this.isMixedContentBlocked()) {
      return {
        reachable: false,
        apiBaseUrl: this.apiBaseUrl,
        mixedContentBlocked: true,
        error: 'MIXED_CONTENT',
        mode: 'none',
        activeScene: 'default',
        activeTool: 'default',
        activePolicy: null,
        wasmRuntimeReady: false,
        scenes: [],
        tools: [],
        policies: [],
      };
    }

    const [catRes, stateRes] = await Promise.all([
      this.fetchJsonSafe('api/v1/sandbox/catalog'),
      this.fetchJsonSafe('api/v1/sandbox/state'),
    ]);

    if (!catRes.ok) {
      const unsupported = catRes.status === 404 || catRes.status === 405 || catRes.status === 501;
      const errMsg = catRes.data?.error || (unsupported ? 'UNSUPPORTED' : catRes.status ? `HTTP ${catRes.status}` : 'CONNECTION');
      return {
        reachable: false,
        apiBaseUrl: this.apiBaseUrl,
        unsupported,
        status: catRes.status,
        error: String(errMsg),
        mode: 'none',
        activeScene: 'default',
        activeTool: 'default',
        activePolicy: null,
        wasmRuntimeReady: false,
        scenes: [],
        tools: [],
        policies: [],
      };
    }

    const cat = catRes.data;
    if (
      !cat ||
      typeof cat !== 'object' ||
      Array.isArray(cat) ||
      (!Array.isArray(cat.scenes) && typeof cat.mode !== 'string')
    ) {
      return {
        reachable: false,
        apiBaseUrl: this.apiBaseUrl,
        status: catRes.status,
        error: 'INVALID_RESPONSE',
        mode: 'none',
        activeScene: 'default',
        activeTool: 'default',
        activePolicy: null,
        wasmRuntimeReady: false,
        scenes: [],
        tools: [],
        policies: [],
      };
    }
    const st = stateRes.ok && stateRes.data && typeof stateRes.data === 'object' && !Array.isArray(stateRes.data)
      ? stateRes.data
      : {};
    const rawMode = st.mode ?? cat.mode ?? 'none';
    const mode: 'none' | 'wasm' | 'sim' = rawMode === 'wasm' || rawMode === 'sim' ? rawMode : 'none';
    const hasStatePolicy = Object.prototype.hasOwnProperty.call(st, 'active_policy');
    const activePolicyRaw = hasStatePolicy ? st.active_policy : (cat.active_policy ?? null);

    return {
      reachable: true,
      apiBaseUrl: this.apiBaseUrl,
      mode,
      activeScene: String(st.active_scene ?? cat.active_scene ?? 'default'),
      activeTool: String(st.active_tool ?? cat.active_tool ?? 'default'),
      activePolicy: activePolicyRaw ? String(activePolicyRaw) : null,
      wasmRuntimeReady: Boolean(cat.wasm_runtime_ready),
      scenes: this.normalizePackSummaries(cat.scenes),
      tools: this.normalizePackSummaries(cat.tools),
      policies: this.normalizePackSummaries(cat.policies),
    };
  }

  private normalizeBundleAssetEntries(
    raw: unknown,
    defaultKind?: 'scene' | 'tool',
    digestMap?: Record<string, string>
  ): ArmdSandboxPackAssetEntry[] {
    const out: ArmdSandboxPackAssetEntry[] = [];
    const seen = new Set<string>();
    const pushItem = (entry: ArmdSandboxPackAssetEntry) => {
      if (!entry.path || seen.has(entry.path)) return;
      seen.add(entry.path);
      if (!entry.sha256 && digestMap && typeof digestMap[entry.path] === 'string') {
        entry.sha256 = digestMap[entry.path];
      }
      out.push(entry);
    };

    const buildEntry = (path: string, rec: Record<string, any>) => {
      const k = rec.kind === 'tool' ? 'tool' : rec.kind === 'scene' ? 'scene' : defaultKind;
      const b64 =
        typeof rec.base64 === 'string'
          ? rec.base64
          : typeof rec.content_base64 === 'string'
            ? rec.content_base64
            : undefined;
      pushItem({
        path,
        ...(k ? { kind: k } : {}),
        ...(typeof rec.sha256 === 'string' ? { sha256: rec.sha256.trim().toLowerCase() } : {}),
        ...(b64 !== undefined ? { base64: b64 } : {}),
        ...(rec.bytes instanceof Uint8Array ? { bytes: rec.bytes } : {}),
        ...(typeof rec.text === 'string' ? { text: rec.text } : {}),
        ...(typeof rec.url === 'string' ? { url: rec.url } : {}),
        ...(typeof rec.size_bytes === 'number' ? { sizeBytes: rec.size_bytes } : {}),
      });
    };

    if (Array.isArray(raw)) {
      for (const item of raw) {
        if (typeof item === 'string' && item.trim()) {
          pushItem({
            path: item.trim(),
            ...(defaultKind ? { kind: defaultKind } : {}),
          });
        } else if (item && typeof item === 'object') {
          const rec = item as Record<string, any>;
          const p = typeof rec.path === 'string' ? rec.path : typeof rec.rel_path === 'string' ? rec.rel_path : typeof rec.name === 'string' ? rec.name : '';
          if (p.trim()) buildEntry(p.trim(), rec);
        }
      }
    } else if (raw && typeof raw === 'object') {
      for (const [p, val] of Object.entries(raw as Record<string, any>)) {
        if (!p.trim()) continue;
        if (typeof val === 'string') {
          pushItem({
            path: p.trim(),
            sha256: val.trim().toLowerCase(),
            ...(defaultKind ? { kind: defaultKind } : {}),
          });
        } else if (val && typeof val === 'object') {
          buildEntry(p.trim(), val);
        }
      }
    }
    return out;
  }

  private normalizeAssetDigestMap(raw: unknown): Record<string, string> | undefined {
    if (!raw || typeof raw !== 'object' || Array.isArray(raw)) return undefined;
    const out: Record<string, string> = {};
    for (const [k, v] of Object.entries(raw as Record<string, unknown>)) {
      if (typeof v === 'string' && v.trim()) {
        out[k] = v.trim().toLowerCase();
      }
    }
    return Object.keys(out).length > 0 ? out : undefined;
  }

  private encodeBytesToBase64(bytes: Uint8Array): string {
    const NodeBuffer = (globalThis as any).Buffer;
    if (typeof NodeBuffer !== 'undefined') {
      return NodeBuffer.from(bytes.buffer, bytes.byteOffset, bytes.byteLength).toString('base64');
    }
    let bin = '';
    const chunk = 0x8000;
    for (let i = 0; i < bytes.length; i += chunk) {
      bin += String.fromCharCode(...bytes.subarray(i, i + chunk));
    }
    return btoa(bin);
  }

  public async fetchSandboxScene(sceneId: string): Promise<ArmdSandboxSceneDetailedResult> {
    const cleanId = String(sceneId ?? '').trim();
    if (!SANDBOX_PACK_ID_RE.test(cleanId)) {
      return {
        ok: false,
        apiBaseUrl: this.apiBaseUrl,
        error: `Invalid scene id '${cleanId}'`,
      };
    }
    if (this.isMixedContentBlocked()) {
      return {
        ok: false,
        apiBaseUrl: this.apiBaseUrl,
        mixedContentBlocked: true,
        error: 'MIXED_CONTENT',
      };
    }
    const res = await this.fetchJsonSafe(`api/v1/sandbox/scenes/${encodeURIComponent(cleanId)}`);
    if (!res.ok) {
      const hasApiError = typeof res.data?.error === 'string' && res.data.error.trim().length > 0;
      const notFound = res.status === 404 && hasApiError;
      const unsupported = res.status === 405 || res.status === 501 || (res.status === 404 && !hasApiError);
      return {
        ok: false,
        apiBaseUrl: this.apiBaseUrl,
        unsupported,
        notFound,
        status: res.status,
        error: String(res.data?.error || (res.status ? `HTTP ${res.status}` : 'CONNECTION')),
      };
    }
    const data = res.data;
    if (!data || typeof data !== 'object' || Array.isArray(data)) {
      return {
        ok: false,
        apiBaseUrl: this.apiBaseUrl,
        status: res.status,
        error: 'INVALID_RESPONSE',
      };
    }
    const digestRaw =
      data.pack_digest ??
      data.digest ??
      data.scene_digest ??
      data.manifest?.pack_digest ??
      data.manifest?.digest;
    const assetDigests =
      this.normalizeAssetDigestMap(data.asset_digests ?? data.manifest?.asset_digests);
    const assets = this.normalizeBundleAssetEntries(
      data.assets ?? data.manifest?.assets,
      'scene',
      assetDigests
    );
    return {
      ok: true,
      apiBaseUrl: this.apiBaseUrl,
      id: String(data.id ?? cleanId),
      manifest: data.manifest && typeof data.manifest === 'object' ? data.manifest : undefined,
      files: Array.isArray(data.files) ? data.files.map(String) : undefined,
      ...(typeof digestRaw === 'string' && digestRaw.trim() ? { digest: digestRaw.trim().toLowerCase() } : {}),
      ...(assets.length > 0 ? { assets } : {}),
      ...(assetDigests ? { assetDigests } : {}),
    };
  }

  public async fetchSandboxBundle(): Promise<ArmdSandboxBundleDetailedResult> {
    if (this.isMixedContentBlocked()) {
      return {
        ok: false,
        apiBaseUrl: this.apiBaseUrl,
        mixedContentBlocked: true,
        error: 'MIXED_CONTENT',
      };
    }
    const res = await this.fetchJsonSafe('api/v1/sandbox/bundle');
    if (!res.ok) {
      const hasApiError = typeof res.data?.error === 'string' && res.data.error.trim().length > 0;
      const notFound = res.status === 404 && hasApiError;
      const unsupported = res.status === 405 || res.status === 501 || (res.status === 404 && !hasApiError);
      return {
        ok: false,
        apiBaseUrl: this.apiBaseUrl,
        unsupported,
        notFound,
        status: res.status,
        error: String(res.data?.error || (res.status ? `HTTP ${res.status}` : 'CONNECTION')),
      };
    }
    const d = res.data;
    if (!d || typeof d !== 'object' || Array.isArray(d)) {
      return {
        ok: false,
        apiBaseUrl: this.apiBaseUrl,
        status: res.status,
        error: 'INVALID_RESPONSE',
      };
    }
    const mode: 'none' | 'wasm' | 'sim' = d.mode === 'wasm' || d.mode === 'sim' ? d.mode : 'none';
    const sceneManifest = d.scene_manifest && typeof d.scene_manifest === 'object' ? d.scene_manifest : null;
    const toolManifest = d.tool_manifest && typeof d.tool_manifest === 'object' ? d.tool_manifest : null;
    const policyManifest = d.policy_manifest && typeof d.policy_manifest === 'object' ? d.policy_manifest : null;

    const pickDigest = (raw: unknown): string | undefined =>
      typeof raw === 'string' && raw.trim() ? raw.trim().toLowerCase() : undefined;
    const sceneDigest = pickDigest(
      d.scene_pack_digest ?? d.scene_digest ?? sceneManifest?.pack_digest ?? sceneManifest?.digest ?? sceneManifest?.sha256
    );
    const toolDigest = pickDigest(
      d.tool_pack_digest ?? d.tool_digest ?? toolManifest?.pack_digest ?? toolManifest?.digest ?? toolManifest?.sha256
    );
    const policyDigest = pickDigest(
      d.policy_pack_digest ?? d.policy_digest ?? policyManifest?.pack_digest ?? policyManifest?.digest ?? policyManifest?.sha256
    );

    const assetDigests = {
      ...(this.normalizeAssetDigestMap(sceneManifest?.asset_digests) ?? {}),
      ...(this.normalizeAssetDigestMap(toolManifest?.asset_digests) ?? {}),
      ...(this.normalizeAssetDigestMap(d.asset_digests) ?? {}),
    };
    const hasAssetDigests = Object.keys(assetDigests).length > 0;

    const sceneAssets = this.normalizeBundleAssetEntries(
      d.scene_assets ?? d.scene_files ?? sceneManifest?.assets,
      'scene',
      hasAssetDigests ? assetDigests : undefined
    );
    const toolAssets = this.normalizeBundleAssetEntries(
      d.tool_assets ?? d.tool_files ?? toolManifest?.assets,
      'tool',
      hasAssetDigests ? assetDigests : undefined
    );
    const topAssets = this.normalizeBundleAssetEntries(
      d.assets ?? d.files,
      undefined,
      hasAssetDigests ? assetDigests : undefined
    );
    const combinedAssets =
      topAssets.length > 0
        ? topAssets
        : [...sceneAssets, ...toolAssets];

    return {
      ok: true,
      apiBaseUrl: this.apiBaseUrl,
      mode,
      activeScene: typeof d.active_scene === 'string' ? d.active_scene : undefined,
      activeTool: typeof d.active_tool === 'string' ? d.active_tool : undefined,
      activePolicy: d.active_policy ? String(d.active_policy) : null,
      composedXml: typeof d.composed_xml === 'string' ? d.composed_xml : undefined,
      sceneManifest,
      toolManifest,
      policyManifest,
      ...(sceneDigest !== undefined ? { sceneDigest, scene_digest: sceneDigest } : {}),
      ...(toolDigest !== undefined ? { toolDigest, tool_digest: toolDigest } : {}),
      ...(policyDigest !== undefined ? { policyDigest, policy_digest: policyDigest } : {}),
      ...(combinedAssets.length > 0 ? { assets: combinedAssets } : {}),
      ...(sceneAssets.length > 0 ? { sceneAssets } : {}),
      ...(toolAssets.length > 0 ? { toolAssets } : {}),
      ...(hasAssetDigests ? { assetDigests } : {}),
    };
  }

  public async fetchSandboxPackAsset(
    kind: 'scene' | 'tool',
    packId: string,
    relPath: string
  ): Promise<Uint8Array> {
    if (this.isMixedContentBlocked()) {
      const err: any = new Error('MIXED_CONTENT');
      err.code = 'MIXED_CONTENT';
      throw err;
    }
    const cleanId = validatePackId(packId, `${kind}_id`);
    const cleanRel = validateSafePackRelativePath(relPath, { fieldName: 'relPath' });
    const kindSegment = kind === 'scene' ? 'scenes' : 'tools';
    const encodedRel = cleanRel.split('/').map(encodeURIComponent).join('/');
    const url = this.toFetchUrl(
      this.resolveApiUrl(`api/v1/sandbox/${kindSegment}/${encodeURIComponent(cleanId)}/files/${encodedRel}`)
    );
    const headers = this.withAuthHeaders();
    const res = await this.fetchNoCookies(url, headers ? { headers } : undefined);
    if (!res.ok) {
      const err: any = new Error(`Failed to fetch ${kind} pack asset '${cleanRel}': HTTP ${res.status}`);
      err.code = res.status === 404 ? 'DANGLING_ASSET_REF' : 'CONNECTION';
      throw err;
    }
    const buf = await res.arrayBuffer();
    return new Uint8Array(buf);
  }

  private async uploadSandboxPack(
    kind: 'scene' | 'tool',
    packId: string,
    files:
      | Record<string, Uint8Array | string>
      | ReadonlyArray<{ path: string; data: Uint8Array | string; sha256?: string }>,
    opts: {
      validate?: boolean;
      digest?: string;
      xml?: string;
      manifest?: Record<string, unknown> | string;
    } = {}
  ): Promise<{ ok: boolean; id: string; digest: string; files: Array<{ path: string; sha256: string }>; response?: any }> {
    if (this.isMixedContentBlocked()) {
      const err: any = new Error('MIXED_CONTENT');
      err.code = 'MIXED_CONTENT';
      throw err;
    }
    const cleanId = validatePackId(packId, `${kind}_id`);
    const gen = this.endpointGeneration;
    const primaryXmlName = kind === 'scene' ? 'world.xml' : 'tool.xml';
    const manifestFileName = kind === 'scene' ? 'scene.json' : 'tool.json';

    const rawEntries: Array<{ path: string; data: Uint8Array | string; sha256?: string }> = Array.isArray(files)
      ? files.map((e) => ({ ...e }))
      : Object.entries(files).map(([p, data]) => ({ path: p, data }));

    const enc = new TextEncoder();
    const dec = new TextDecoder('utf-8', { fatal: true });
    const entryMap = new Map<string, { path: string; data: Uint8Array | string; bytes: Uint8Array; sha256?: string }>();

    for (const entry of rawEntries) {
      const cleanPath = validateSafePackRelativePath(entry.path, { fieldName: 'pack.file' });
      const bytes = typeof entry.data === 'string' ? enc.encode(entry.data) : entry.data;
      entryMap.set(cleanPath, {
        path: cleanPath,
        data: entry.data,
        bytes,
        ...(entry.sha256 !== undefined ? { sha256: entry.sha256 } : {}),
      });
    }

    const hadExplicitXmlFile = entryMap.has(primaryXmlName);
    if (!hadExplicitXmlFile) {
      const xmlText = opts.xml !== undefined ? opts.xml : '<mujoco><worldbody/></mujoco>';
      entryMap.set(primaryXmlName, {
        path: primaryXmlName,
        data: xmlText,
        bytes: enc.encode(xmlText),
      });
    }
    if (!entryMap.has(manifestFileName)) {
      const manifestText =
        typeof opts.manifest === 'string'
          ? opts.manifest
          : JSON.stringify(
              opts.manifest && typeof opts.manifest === 'object'
                ? { id: cleanId, ...opts.manifest }
                : { id: cleanId, name: cleanId }
            );
      entryMap.set(manifestFileName, {
        path: manifestFileName,
        data: manifestText,
        bytes: enc.encode(manifestText),
      });
    }

    const normalizedEntries = Array.from(entryMap.values());
    const packFiles: SandboxPackFileInput[] = normalizedEntries.map((e) => ({
      path: e.path,
      bytes: e.bytes,
      ...(e.sha256 !== undefined ? { sha256: e.sha256 } : {}),
    }));

    const primaryXmlEntry = entryMap.get(primaryXmlName)!;
    const effectiveXml =
      opts.xml !== undefined
        ? opts.xml
        : typeof primaryXmlEntry.data === 'string'
          ? primaryXmlEntry.data
          : dec.decode(primaryXmlEntry.bytes);

    let fileDigests: Map<string, string>;
    if (opts.validate !== false) {
      const validated = await validateSandboxPack({
        packId: cleanId,
        xml: effectiveXml,
        files: packFiles,
        requireRefClosure: opts.xml !== undefined || hadExplicitXmlFile,
      });
      fileDigests = validated.fileDigests;
    } else {
      fileDigests = new Map<string, string>();
      for (const f of packFiles) {
        const actual = await computeSha256HexWithFallback(f.bytes);
        if (f.sha256 !== undefined) {
          const expected = validateFullSha256Hex(f.sha256, `asset[${f.path}].sha256`);
          if (actual !== expected) {
            throw new Error(`ASSET_SHA256_MISMATCH: ${f.path}`);
          }
        }
        fileDigests.set(f.path, actual);
      }
    }

    const digest =
      opts.digest !== undefined
        ? validateFullSha256Hex(opts.digest, `${kind}_digest`)
        : await computeFramedPackDigest(packFiles);

    const filesMap: Record<string, string | { encoding: 'base64'; data: string }> = {};
    for (const entry of normalizedEntries) {
      if (typeof entry.data === 'string') {
        filesMap[entry.path] = entry.data;
      } else {
        filesMap[entry.path] = {
          encoding: 'base64',
          data: this.encodeBytesToBase64(entry.bytes),
        };
      }
    }

    const kindSegment = kind === 'scene' ? 'scenes' : 'tools';
    const url = this.toFetchUrl(this.resolveApiUrl(`api/v1/sandbox/${kindSegment}`));
    const res = await this.fetchNoCookies(url, {
      method: 'POST',
      headers: this.withAuthHeaders({ 'Content-Type': 'application/json' }),
      body: JSON.stringify({
        id: cleanId,
        files: filesMap,
      }),
    });
    this.assertEndpointGeneration(gen, `uploadSandboxPack(${kind})`);
    const data = typeof (res as any).json === 'function' ? await res.json().catch(() => null) : null;
    if (!res.ok) {
      const err: any = new Error(data?.error || data?.message || `HTTP ${res.status}`);
      err.code = data?.code || 'UPLOAD_FAILED';
      err.status = res.status;
      throw err;
    }

    const responseDigestRaw =
      typeof data?.pack_digest === 'string'
        ? data.pack_digest
        : typeof data?.sha256 === 'string'
          ? data.sha256
          : typeof data?.digest === 'string'
            ? data.digest
            : digest;

    return {
      ok: true,
      id: cleanId,
      digest: responseDigestRaw.trim().toLowerCase(),
      files: normalizedEntries.map((e) => ({ path: e.path, sha256: fileDigests.get(e.path)! })),
      response: data,
    };
  }

  public async uploadScenePack(
    packId: string,
    files:
      | Record<string, Uint8Array | string>
      | ReadonlyArray<{ path: string; data: Uint8Array | string; sha256?: string }>,
    opts?: {
      validate?: boolean;
      digest?: string;
      xml?: string;
      manifest?: Record<string, unknown> | string;
    }
  ) {
    return this.uploadSandboxPack('scene', packId, files, opts);
  }

  public async uploadToolPack(
    packId: string,
    files:
      | Record<string, Uint8Array | string>
      | ReadonlyArray<{ path: string; data: Uint8Array | string; sha256?: string }>,
    opts?: {
      validate?: boolean;
      digest?: string;
      xml?: string;
      manifest?: Record<string, unknown> | string;
    }
  ) {
    return this.uploadSandboxPack('tool', packId, files, opts);
  }

  public async ensureLease(
    force = false,
    expectedEndpointGen?: number
  ): Promise<{ ok: boolean; holder?: string; generation?: number }> {
    if (expectedEndpointGen !== undefined) {
      this.assertEndpointGeneration(expectedEndpointGen, 'lease acquisition');
    }
    if (!force && this.generation > 0 && !this.leaseBusy) {
      return { ok: true, holder: this.leaseHolder ?? this.clientId, generation: this.generation };
    }
    const res = await this.acquireLease(force, expectedEndpointGen);
    if (expectedEndpointGen !== undefined) {
      this.assertEndpointGeneration(expectedEndpointGen, 'lease acquisition');
    }
    if (res.ok) {
      this.leaseBusy = false;
      this.leaseHolder = this.clientId;
    }
    return res;
  }

  private async requireLease(force = false, expectedEndpointGen?: number): Promise<void> {
    const res = await this.ensureLease(force, expectedEndpointGen);
    if (expectedEndpointGen !== undefined) {
      this.assertEndpointGeneration(expectedEndpointGen, 'lease acquisition');
    }
    if (!res.ok) {
      const err: any = new Error(`Control lease held by '${res.holder || 'other'}'.`);
      err.code = 'LEASE_BUSY';
      err.holder = res.holder || 'other';
      throw err;
    }
  }

  private async sendRevisionedWrite(opts: {
    wsPath: '/api/v1/workspace/keepout' | '/api/v1/poses/save';
    getPath: 'api/v1/workspace/keepout' | 'api/v1/poses';
    label: string;
    body: Record<string, any>;
    getRevision: () => number | null;
    setRevision: (rev: number | null) => void;
    expectedEndpointGen?: number;
    expectedBundleGen?: number;
    expectedRunOwnerId?: number;
  }): Promise<any> {
    const gen = opts.expectedEndpointGen ?? this.endpointGeneration;
    const bGen = opts.expectedBundleGen;
    const rId = opts.expectedRunOwnerId;
    if (opts.expectedEndpointGen !== undefined) {
      this.assertEndpointGeneration(opts.expectedEndpointGen, `${opts.label.toLowerCase()} write`);
    }
    if (bGen !== undefined) {
      this.assertBundleGeneration(bGen, `${opts.label.toLowerCase()} write`);
    }
    if (rId !== undefined) {
      this.assertRunOwner(rId, `${opts.label.toLowerCase()} write`);
    }
    if (opts.getRevision() === null) {
      const preRes = await this.fetchJsonSafe(opts.getPath);
      this.assertEndpointGeneration(gen, `${opts.label.toLowerCase()} revision read`);
      if (bGen !== undefined) {
        this.assertBundleGeneration(bGen, `${opts.label.toLowerCase()} revision read`);
      }
      if (rId !== undefined) {
        this.assertRunOwner(rId, `${opts.label.toLowerCase()} revision read`);
      }
      if (!preRes.ok) {
        const err: any = new Error(
          `Failed to observe current ${opts.label.toLowerCase()} revision (${preRes.status ? `HTTP ${preRes.status}` : preRes.data?.error || 'CONNECTION'}) before write.`
        );
        err.code = preRes.status && preRes.status < 500 ? 'INVALID_COMMAND' : 'CONNECTION';
        throw err;
      }
      const rev = this.parseRevision(preRes.data?.revision);
      if (rev === null) {
        const err: any = new Error(
          `Missing valid ${opts.label.toLowerCase()} revision from ${opts.getPath}; refusing unrevisioned write.`
        );
        err.code = 'INVALID_COMMAND';
        throw err;
      }
      opts.setRevision(rev);
    }

    const expected = opts.getRevision();
    if (expected === null) {
      const err: any = new Error(`Missing ${opts.label.toLowerCase()} revision; refusing unrevisioned write.`);
      err.code = 'INVALID_COMMAND';
      throw err;
    }

    await this.requireLease(false, gen);
    this.assertEndpointGeneration(gen, `${opts.label.toLowerCase()} lease acquisition`);
    if (bGen !== undefined) {
      this.assertBundleGeneration(bGen, `${opts.label.toLowerCase()} lease acquisition`);
    }
    if (rId !== undefined) {
      this.assertRunOwner(rId, `${opts.label.toLowerCase()} lease acquisition`);
    }
    const payload = { ...opts.body, expected_revision: expected };

    try {
      const ack = await this.sendCommand(opts.wsPath, payload, gen, bGen, rId);
      this.assertEndpointGeneration(gen, `${opts.label.toLowerCase()} write`);
      if (bGen !== undefined) {
        this.assertBundleGeneration(bGen, `${opts.label.toLowerCase()} write`);
      }
      if (rId !== undefined) {
        this.assertRunOwner(rId, `${opts.label.toLowerCase()} write`);
      }
      const nextRev = this.parseRevision(ack?.revision);
      opts.setRevision(nextRev);
      return ack;
    } catch (err: any) {
      if (err?.code === 'ENDPOINT_CHANGED' || gen !== this.endpointGeneration) {
        if (err?.code === 'ENDPOINT_CHANGED') throw err;
        this.assertEndpointGeneration(gen, `${opts.label.toLowerCase()} write`);
      }
      if (err?.code === 'PLAN_STALE' || (bGen !== undefined && bGen !== this.bundleGeneration)) {
        if (err?.code === 'PLAN_STALE') throw err;
        this.assertBundleGeneration(bGen, `${opts.label.toLowerCase()} write`);
      }
      if (rId !== undefined && rId !== this.activeRunOwnerId) {
        this.assertRunOwner(rId, `${opts.label.toLowerCase()} write`);
      }
      if (err?.code === 'POLICY_REVISION_MISMATCH') {
        let currentRev = this.parseRevision(err?.current_revision);
        if (currentRev === null) {
          const latestRes = await this.fetchJsonSafe(opts.getPath);
          this.assertEndpointGeneration(gen, `${opts.label.toLowerCase()} conflict refresh`);
          if (bGen !== undefined) {
            this.assertBundleGeneration(bGen, `${opts.label.toLowerCase()} conflict refresh`);
          }
          if (rId !== undefined) {
            this.assertRunOwner(rId, `${opts.label.toLowerCase()} conflict refresh`);
          }
          currentRev = latestRes.ok ? this.parseRevision(latestRes.data?.revision) : null;
        }
        this.assertEndpointGeneration(gen, `${opts.label.toLowerCase()} conflict refresh`);
        if (bGen !== undefined) {
          this.assertBundleGeneration(bGen, `${opts.label.toLowerCase()} conflict refresh`);
        }
        if (rId !== undefined) {
          this.assertRunOwner(rId, `${opts.label.toLowerCase()} conflict refresh`);
        }
        opts.setRevision(currentRev);
        const revText = currentRev !== null ? ` (current_revision=${currentRev})` : '';
        const mismatchErr = new Error(
          `${opts.label} revision conflict${revText}: ${err?.message || 'POLICY_REVISION_MISMATCH'}. Reload state and retry.`
        );
        (mismatchErr as any).code = 'POLICY_REVISION_MISMATCH';
        if (currentRev !== null) {
          (mismatchErr as any).current_revision = currentRev;
        }
        throw mismatchErr;
      }
      throw err;
    }
  }

  public async savePose(name: string, positions?: number[]): Promise<any> {
    const clean = String(name ?? '').trim();
    if (!POSE_NAME_RE.test(clean)) {
      const err: any = new Error(`Invalid pose name '${clean}'. Expected /^[A-Za-z0-9_-]{1,64}$/.`);
      err.code = 'INVALID_COMMAND';
      throw err;
    }
    const body: Record<string, any> = { name: clean };
    if (positions) {
      body.positions = positions.map(Number);
    }
    return await this.sendRevisionedWrite({
      wsPath: '/api/v1/poses/save',
      getPath: 'api/v1/poses',
      label: 'Pose',
      body,
      getRevision: () => this.posesRevision,
      setRevision: (rev) => {
        this.posesRevision = rev;
      },
    });
  }

  public async saveAndBindPose(name: string, positions?: number[]): Promise<ArmdPoseBinding> {
    const clean = String(name ?? '').trim();
    const poseError = (code: string, message: string): Error => {
      const err: any = new Error(message);
      err.code = code;
      return err;
    };
    const gen = this.endpointGeneration;
    const endpoint = this.apiBaseUrl;
    const ack = await this.savePose(clean, positions);
    if (gen !== this.endpointGeneration || endpoint !== this.apiBaseUrl) {
      throw poseError('ENDPOINT_CHANGED', `Endpoint changed while saving pose '${clean}'.`);
    }
    const ackPose = ack?.pose && typeof ack.pose === 'object' ? ack.pose : null;
    const ackPoseId = String(ack?.pose_id ?? ackPose?.pose_id ?? ackPose?.id ?? '').trim();
    const ackSha = String(ack?.content_sha256 ?? ackPose?.content_sha256 ?? '').trim();

    if (!ackSha || !FULL_SHA256_HEX_RE.test(ackSha)) {
      throw poseError('POSE_HASH_MISSING', `Pose '${clean}' save ack missing valid 64-char content_sha256.`);
    }
    if (!ackPoseId) {
      throw poseError('POSE_ID_MISSING', `Pose '${clean}' save ack missing pose_id.`);
    }

    const readbackList = await this.listPoses();
    if (gen !== this.endpointGeneration || endpoint !== this.apiBaseUrl) {
      throw poseError('ENDPOINT_CHANGED', `Endpoint changed while reading back pose '${clean}'.`);
    }
    const readback = readbackList.find((p) => p.name === clean);
    if (!readback) {
      throw poseError('POSE_NOT_FOUND', `Pose '${clean}' not found in GET /api/v1/poses readback.`);
    }
    if (readback.stale !== undefined && readback.stale !== null && readback.stale !== false) {
      throw poseError('DATA_STALE', `Pose '${clean}' is marked stale in GET /api/v1/poses readback.`);
    }
    const readbackSha = typeof readback.content_sha256 === 'string' ? readback.content_sha256.trim() : '';
    if (!readbackSha || !FULL_SHA256_HEX_RE.test(readbackSha)) {
      throw poseError('POSE_HASH_MISSING', `Pose '${clean}' readback missing valid 64-char content_sha256.`);
    }
    if (readbackSha !== ackSha) {
      throw poseError(
        'POSE_HASH_MISMATCH',
        `Pose '${clean}' content_sha256 mismatch between save ack (${ackSha}) and readback (${readbackSha}).`
      );
    }
    const readbackId = String(readback.pose_id ?? readback.id ?? '').trim();
    if (!readbackId || readbackId !== ackPoseId) {
      throw poseError(
        'POSE_ID_MISMATCH',
        `Pose '${clean}' pose_id mismatch between save ack (${ackPoseId}) and readback (${readbackId || 'missing'}).`
      );
    }
    if (
      !Array.isArray(readback.joint_names) ||
      readback.joint_names.length === 0 ||
      !readback.joint_names.every((j) => typeof j === 'string' && j.trim().length > 0)
    ) {
      throw poseError('POSE_JOINTS_MISSING', `Pose '${clean}' GET /api/v1/poses readback missing valid string-array joint_names.`);
    }

    return {
      name: clean,
      pose_id: readbackId,
      content_sha256: readbackSha,
      joint_names: [...readback.joint_names],
    };
  }

  public async moveToPose(
    name: string,
    speedScale = 0.25,
    opts?: {
      expectedToolId?: string;
      expectedToolManifest?: ToolManifest | Record<string, any> | null;
      expectedToolXml?: string | null;
      robotId?: string | null;
      signal?: AbortSignal;
    }
  ): Promise<any> {
    const clean = String(name ?? '').trim();
    if (!POSE_NAME_RE.test(clean)) {
      const err: any = new Error(`Invalid pose name '${clean}'.`);
      err.code = 'INVALID_COMMAND';
      throw err;
    }
    const entrySignal = opts?.signal;
    if (entrySignal?.aborted) {
      const err: any = new Error('Pose preview aborted by operator.');
      err.code = 'CANCELLED';
      throw err;
    }
    const epGen = this.endpointGeneration;
    const bundleGen = this.bundleGeneration;
    const myRunId = ++this.nextRunOwnerId;
    const runBundle = this.cloneBundleSnapshot(this.currentBundle);
    const preflight = await this.runLiveExecutionPreflight({
      expectedToolId: opts?.expectedToolId ?? this.currentConfig?.toolId ?? runBundle?.tool_id,
      expectedToolManifest: opts?.expectedToolManifest,
      expectedToolXml: opts?.expectedToolXml,
      robotId: opts?.robotId,
      requiredIo: [],
      endpointGen: epGen,
      expectedBundle: runBundle,
      bundleGen,
      runOwnerId: myRunId,
      signal: entrySignal,
    });
    if (entrySignal?.aborted) {
      const err: any = new Error('Pose preview aborted by operator.');
      err.code = 'CANCELLED';
      throw err;
    }
    this.assertEndpointGeneration(epGen, 'moveToPose preflight');
    if (bundleGen !== this.bundleGeneration || myRunId < this.activeRunOwnerId) {
      const err: any = new Error(
        myRunId < this.activeRunOwnerId
          ? 'moveToPose superseded by newer execution.'
          : 'Loaded bundle changed during moveToPose preflight.'
      );
      err.code = 'PLAN_STALE';
      throw err;
    }
    if (!preflight.ok) {
      const err: any = new Error(preflight.failure.message || preflight.failure.code || 'PLAN_STALE');
      err.code = preflight.failure.code || 'PLAN_STALE';
      throw err;
    }
    this.activeRunOwnerId = myRunId;
    const safeSpeed = Math.min(0.3, Math.max(0.1, Number.isFinite(speedScale) ? speedScale : 0.25));
    const hadLeaseBefore = this.generation > 0 && !this.leaseBusy;
    await this.requireLease(false, epGen);
    this.assertEndpointGeneration(epGen, 'moveToPose lease');
    if (entrySignal?.aborted || bundleGen !== this.bundleGeneration || this.activeRunOwnerId !== myRunId) {
      if (!hadLeaseBefore && epGen === this.endpointGeneration && this.activeRunOwnerId === myRunId) {
        if (this.generation > 0) await this.releaseLease().catch(() => {});
        this.leaseHolder = null;
        this.stopHeartbeat();
      }
      const err: any = new Error(
        entrySignal?.aborted
          ? 'Pose preview aborted by operator.'
          : this.activeRunOwnerId !== myRunId
            ? 'moveToPose superseded by newer execution.'
            : 'Loaded bundle changed during moveToPose lease acquisition.'
      );
      err.code = entrySignal?.aborted ? 'CANCELLED' : 'PLAN_STALE';
      throw err;
    }
    await this.sendCommand('/api/v1/torque', { enable: true }, epGen, bundleGen, myRunId, entrySignal);
    this.assertEndpointGeneration(epGen, 'moveToPose torque');
    if (entrySignal?.aborted) {
      const err: any = new Error('Pose preview aborted by operator.');
      err.code = 'CANCELLED';
      throw err;
    }
    if (bundleGen !== this.bundleGeneration || this.activeRunOwnerId !== myRunId) {
      const err: any = new Error(
        this.activeRunOwnerId !== myRunId
          ? 'moveToPose superseded by newer execution.'
          : 'Loaded bundle changed during moveToPose torque enable.'
      );
      err.code = 'PLAN_STALE';
      throw err;
    }
    return await this.sendCommand(
      '/api/v1/action/move_to_pose',
      {
        name: clean,
        speed_scale: safeSpeed,
      },
      epGen,
      bundleGen,
      myRunId,
      entrySignal
    );
  }

  public async setKeepout(
    boxes: Array<{ name: string; min_m: [number, number, number]; max_m: [number, number, number] }>,
    expectedEndpointGen?: number,
    expectedBundleGen?: number,
    expectedRunOwnerId?: number
  ): Promise<any> {
    if (expectedEndpointGen !== undefined) {
      this.assertEndpointGeneration(expectedEndpointGen, 'setKeepout');
    }
    if (expectedBundleGen !== undefined) {
      this.assertBundleGeneration(expectedBundleGen, 'setKeepout');
    }
    if (expectedRunOwnerId !== undefined) {
      this.assertRunOwner(expectedRunOwnerId, 'setKeepout');
    }
    if (boxes.length > 16) {
      const err: any = new Error('Keepout box count cannot exceed 16.');
      err.code = 'INVALID_COMMAND';
      throw err;
    }
    return await this.sendRevisionedWrite({
      wsPath: '/api/v1/workspace/keepout',
      getPath: 'api/v1/workspace/keepout',
      label: 'Keepout',
      body: {
        boxes: boxes.map((b) => ({
          name: b.name,
          min_m: [b.min_m[0], b.min_m[1], b.min_m[2]],
          max_m: [b.max_m[0], b.max_m[1], b.max_m[2]],
        })),
      },
      getRevision: () => this.keepoutRevision,
      setRevision: (rev) => {
        this.keepoutRevision = rev;
      },
      expectedEndpointGen,
      expectedBundleGen,
      expectedRunOwnerId,
    });
  }

  public async setCollisionGuard(
    enabled: boolean,
    sensitivity: 'low' | 'medium' | 'high' = 'medium'
  ): Promise<any> {
    const epGen = this.endpointGeneration;
    await this.requireLease(false, epGen);
    this.assertEndpointGeneration(epGen, 'setCollisionGuard');
    return await this.sendCommand('/api/v1/safety/collision', { enabled, sensitivity }, epGen);
  }

  public async triggerDetection(opts?: {
    label?: string | null;
    minScore?: number;
    waitMs?: number;
    signal?: AbortSignal;
    endpointGen?: number;
    bundleGen?: number;
    runOwnerId?: number;
  }): Promise<ArmdDetectionResult> {
    if (opts?.endpointGen !== undefined && opts.endpointGen !== this.endpointGeneration) {
      return { ok: false, detections: [], allLabels: [], error: 'ENDPOINT_CHANGED' };
    }
    if (opts?.bundleGen !== undefined && opts.bundleGen !== this.bundleGeneration) {
      return { ok: false, detections: [], allLabels: [], error: 'PLAN_STALE' };
    }
    if (opts?.runOwnerId !== undefined && opts.runOwnerId !== this.activeRunOwnerId) {
      return { ok: false, detections: [], allLabels: [], error: 'PLAN_STALE' };
    }
    if (opts?.signal?.aborted) {
      return { ok: false, detections: [], allLabels: [], error: 'CANCELLED' };
    }
    const waitMs = Math.max(0, Math.min(5000, Math.round(opts?.waitMs ?? 2500)));
    const minScore = typeof opts?.minScore === 'number' ? opts.minScore : 0.3;
    const wantLabel = opts?.label ? opts.label.trim().toLowerCase() : null;

    let body: any = null;
    try {
      const trigUrl = this.toFetchUrl(this.resolveApiUrl(`api/v1/detection/trigger?wait_ms=${waitMs}`));
      let res = await this.fetchNoCookies(trigUrl, {
        method: 'POST',
        headers: this.withAuthHeaders({ 'Content-Type': 'application/json' }),
        body: JSON.stringify({ pipelines: ['yolo'] }),
        ...(opts?.signal ? { signal: opts.signal } : {}),
      });
      if (opts?.endpointGen !== undefined && opts.endpointGen !== this.endpointGeneration) {
        return { ok: false, detections: [], allLabels: [], error: 'ENDPOINT_CHANGED' };
      }
      if (opts?.bundleGen !== undefined && opts.bundleGen !== this.bundleGeneration) {
        return { ok: false, detections: [], allLabels: [], error: 'PLAN_STALE' };
      }
      if (opts?.runOwnerId !== undefined && opts.runOwnerId !== this.activeRunOwnerId) {
        return { ok: false, detections: [], allLabels: [], error: 'PLAN_STALE' };
      }
      if (res.status === 404) {
        if (opts?.signal?.aborted) {
          return { ok: false, detections: [], allLabels: [], error: 'CANCELLED' };
        }
        const latestUrl = this.toFetchUrl(this.resolveApiUrl(`api/v1/detection/latest?wait_ms=${waitMs}`));
        const latestHeaders = this.withAuthHeaders();
        const latestInit: RequestInit | undefined =
          opts?.signal || latestHeaders
            ? {
                ...(opts?.signal ? { signal: opts.signal } : {}),
                ...(latestHeaders ? { headers: latestHeaders } : {}),
              }
            : undefined;
        res = await this.fetchNoCookies(latestUrl, latestInit);
        if (opts?.endpointGen !== undefined && opts.endpointGen !== this.endpointGeneration) {
          return { ok: false, detections: [], allLabels: [], error: 'ENDPOINT_CHANGED' };
        }
        if (opts?.bundleGen !== undefined && opts.bundleGen !== this.bundleGeneration) {
          return { ok: false, detections: [], allLabels: [], error: 'PLAN_STALE' };
        }
        if (opts?.runOwnerId !== undefined && opts.runOwnerId !== this.activeRunOwnerId) {
          return { ok: false, detections: [], allLabels: [], error: 'PLAN_STALE' };
        }
      }
      if (!res.ok) {
        return {
          ok: false,
          detections: [],
          allLabels: [],
          error: `HTTP ${res.status}`,
        };
      }
      body = await res.json();
      if (opts?.endpointGen !== undefined && opts.endpointGen !== this.endpointGeneration) {
        return { ok: false, detections: [], allLabels: [], error: 'ENDPOINT_CHANGED' };
      }
      if (opts?.bundleGen !== undefined && opts.bundleGen !== this.bundleGeneration) {
        return { ok: false, detections: [], allLabels: [], error: 'PLAN_STALE' };
      }
      if (opts?.runOwnerId !== undefined && opts.runOwnerId !== this.activeRunOwnerId) {
        return { ok: false, detections: [], allLabels: [], error: 'PLAN_STALE' };
      }
    } catch (err: any) {
      return {
        ok: false,
        detections: [],
        allLabels: [],
        error: err?.message || 'CONNECTION',
      };
    }

    const frameId = typeof body?.frame_id === 'number' ? body.frame_id : undefined;
    const tsMs = typeof body?.ts_ms === 'number' ? body.ts_ms : undefined;
    const rawList: any[] = Array.isArray(body?.detections)
      ? body.detections
      : Array.isArray(body?.results)
        ? body.results
        : [];

    const allLabelSet = new Set<string>();
    const hits: ArmdDetectionHit[] = [];

    for (const d of rawList) {
      if (!d || typeof d !== 'object') continue;
      const lbl = String(d.label ?? d.class_name ?? d.name ?? '').trim();
      if (lbl) allLabelSet.add(lbl);
      const score = Number(d.score ?? d.confidence ?? d.prob ?? 0);
      const rawBox = d.box_norm ?? d.bbox_norm ?? d.box;
      if (!Array.isArray(rawBox) || rawBox.length < 4) continue;
      const boxNorm: [number, number, number, number] = [
        Number(rawBox[0]),
        Number(rawBox[1]),
        Number(rawBox[2]),
        Number(rawBox[3]),
      ];
      if (!boxNorm.every((n) => Number.isFinite(n))) continue;
      if (score < minScore) continue;
      if (wantLabel && lbl.toLowerCase() !== wantLabel) continue;
      hits.push({
        label: lbl || 'object',
        score,
        box_norm: boxNorm,
        ...(typeof d.frame_id === 'number' ? { frame_id: d.frame_id } : frameId !== undefined ? { frame_id: frameId } : {}),
        ...(typeof d.ts_ms === 'number' ? { ts_ms: d.ts_ms } : tsMs !== undefined ? { ts_ms: tsMs } : {}),
      });
    }

    hits.sort((a, b) => b.score - a.score);
    return {
      ok: true,
      detections: hits,
      allLabels: Array.from(allLabelSet),
      frameId,
      tsMs,
    };
  }

  public async runSandboxBlocksLive(
    blocks: ReadonlyArray<ExtendedSandboxBlock | SandboxBlock>,
    config: JobRunConfig,
    opts?: {
      speedScaleCap?: number;
      targetLabel?: string | null;
      customAsset?: CustomSandboxAssetV1 | null;
      keepoutBoxes?: Array<{ name: string; min_m: [number, number, number]; max_m: [number, number, number] }>;
      expectedToolManifest?: ToolManifest | Record<string, any> | null;
      expectedToolXml?: string | null;
      onBlockStart?: (index: number, block: ExtendedSandboxBlock) => void;
      onProgress?: (snapshot: SimSnapshot) => void;
      signal?: AbortSignal;
    }
  ): Promise<EpisodeRunResult> {
    const startTime = Date.now();
    const epGen = this.endpointGeneration;
    const bundleGen = this.bundleGeneration;
    const runBundle = this.cloneBundleSnapshot(this.currentBundle);
    // Snapshot blocks, config, explicit keepouts, and opts refs at entry so caller/callback mutations mid-flight cannot alter behavior.
    const entryTargetLabel = opts?.targetLabel ?? null;
    const entrySignal = opts?.signal;
    const entryExpectedToolManifest = opts?.expectedToolManifest;
    const entryExpectedToolXml = opts?.expectedToolXml;
    const runBlocks = blocks.map((b) => structuredClone(b)) as ExtendedSandboxBlock[];
    const runCfg: JobRunConfig = {
      ...config,
      customKeepoutBoxes: config.customKeepoutBoxes
        ? config.customKeepoutBoxes.map((b) => ({
            ...b,
            min: [...b.min] as [number, number, number],
            max: [...b.max] as [number, number, number],
          }))
        : undefined,
      sandboxScene: config.sandboxScene ? { ...config.sandboxScene } : undefined,
      requiredHardwareIo: config.requiredHardwareIo ? [...config.requiredHardwareIo] : undefined,
    };
    const runKeepoutBoxes = opts?.keepoutBoxes
      ? opts.keepoutBoxes.map((b) => ({
          name: b.name,
          min_m: [...b.min_m] as [number, number, number],
          max_m: [...b.max_m] as [number, number, number],
        }))
      : undefined;
    const runCustomKeepoutBoxes = opts?.customAsset?.keepoutBoxes
      ? opts.customAsset.keepoutBoxes.map((b) => ({
          ...b,
          min: [...b.min] as [number, number, number],
          max: [...b.max] as [number, number, number],
        }))
      : undefined;

    const stagesCompleted: Record<string, boolean> = {};
    const speedCap = Math.min(0.3, Math.max(0.1, opts?.speedScaleCap ?? 0.3));
    const speedScale = Math.min(speedCap, Math.max(0.1, runCfg.speedScale ?? 0.3));

    if (runCfg.policyEnabled) {
      return {
        success: false,
        code: 'INVALID_COMMAND',
        message: 'Learned policy closed-loop servoing requires rebot-policy daemon.',
        cycleTimeS: 0,
        simTimeS: 0,
        stagesCompleted,
        collisionOccurred: false,
        torqueHoldOccurred: false,
        finalIo: {},
      };
    }

    const requiredIo = inferRequiredHardwareIo({
      toolId: runCfg.toolId,
      customAsset: opts?.customAsset,
      configRequiredIo: runCfg.requiredHardwareIo,
    });
    if (requiredIo.length > 0) {
      return {
        success: false,
        code: 'INVALID_COMMAND',
        message: `Tool '${runCfg.toolId}' requires external hardware IO (${requiredIo.join(', ')}) not driven by armd in live mode.`,
        cycleTimeS: 0,
        simTimeS: 0,
        stagesCompleted,
        collisionOccurred: false,
        torqueHoldOccurred: false,
        finalIo: {},
      };
    }
    const myRunId = ++this.nextRunOwnerId;

    const preflight = await this.runLiveExecutionPreflight({
      expectedToolId: runCfg.toolId,
      expectedToolManifest: entryExpectedToolManifest,
      expectedToolXml: entryExpectedToolXml,
      robotId: runCfg.robot,
      requiredIo: [],
      endpointGen: epGen,
      expectedBundle: runBundle,
      bundleGen,
      runOwnerId: myRunId,
      signal: entrySignal,
    });
    if (entrySignal?.aborted) {
      return {
        success: false,
        code: 'CANCELLED' as any,
        message: 'Execution aborted by user.',
        cycleTimeS: 0,
        simTimeS: 0,
        stagesCompleted: {},
        collisionOccurred: false,
        torqueHoldOccurred: false,
        finalIo: {},
      };
    }
    if (epGen !== this.endpointGeneration) {
      return this.endpointChangedRunResult('preflight verification');
    }
    if (bundleGen !== this.bundleGeneration || myRunId < this.activeRunOwnerId) {
      return {
        success: false,
        code: 'PLAN_STALE',
        message:
          myRunId < this.activeRunOwnerId
            ? 'Run superseded by newer execution during preflight verification.'
            : 'Loaded bundle changed during preflight verification.',
        cycleTimeS: 0,
        simTimeS: 0,
        stagesCompleted: {},
        collisionOccurred: false,
        torqueHoldOccurred: false,
        finalIo: {},
      };
    }
    if (!preflight.ok) return preflight.failure;
    this.activeRunOwnerId = myRunId;

    try {
      await this.requireLease(false, epGen);
    } catch (err: any) {
      if (err?.code === 'ENDPOINT_CHANGED' || epGen !== this.endpointGeneration) {
        return this.endpointChangedRunResult('lease acquisition');
      }
      return {
        success: false,
        code: err?.code || 'CONNECTION',
        message: err?.message || 'Unable to acquire armd lease.',
        cycleTimeS: 0,
        simTimeS: 0,
        stagesCompleted,
        collisionOccurred: false,
        torqueHoldOccurred: false,
        finalIo: {},
      };
    }
    if (epGen !== this.endpointGeneration) {
      return this.endpointChangedRunResult('lease acquisition');
    }
    if (bundleGen !== this.bundleGeneration || this.activeRunOwnerId !== myRunId) {
      if (epGen === this.endpointGeneration && this.activeRunOwnerId === myRunId) {
        if (this.generation > 0) {
          await this.releaseLease().catch(() => {});
        }
        this.leaseHolder = null;
        this.stopHeartbeat();
      }
      return {
        success: false,
        code: 'PLAN_STALE',
        message:
          this.activeRunOwnerId !== myRunId
            ? 'Run superseded by newer execution during lease acquisition.'
            : 'Loaded bundle changed during lease acquisition.',
        cycleTimeS: 0,
        simTimeS: 0,
        stagesCompleted: {},
        collisionOccurred: false,
        torqueHoldOccurred: false,
        finalIo: {},
      };
    }

    let failedBlockId: string | undefined;
    let failedBlockIndex: number | undefined;
    let detectedHit: ArmdDetectionHit | null = null;
    let isHolding = false;
    let detectFailed = false;
    let partIsNg = runCfg.sandboxScene?.ngRatePct === 100;
    let alreadyPlaced = false;
    let approachHeightM = 0.08;
    const approachSpeedMps = Math.min(
      0.04,
      Math.max(0.005, Number.isFinite(runCfg.linearSpeedMps) ? runCfg.linearSpeedMps : 0.04)
    );
    const descendSpeedMps = Math.min(0.03, approachSpeedMps);
    const graspOverrides = {
      approach_speed_mps: approachSpeedMps,
      descend_speed_mps: descendSpeedMps,
    };

    const checkAbort = () => {
      this.assertEndpointGeneration(epGen, 'runSandboxBlocksLive');
      if (bundleGen !== this.bundleGeneration) {
        const err: any = new Error('Loaded bundle changed during execution.');
        err.code = 'PLAN_STALE';
        throw err;
      }
      if (this.activeRunOwnerId !== myRunId) {
        const err: any = new Error('Run superseded by a newer execution.');
        err.code = 'PLAN_STALE';
        throw err;
      }
      if (entrySignal?.aborted) {
        const err: any = new Error('Execution aborted by user.');
        err.code = 'CANCELLED';
        throw err;
      }
    };

    try {
      checkAbort();
      if (runCfg.keepoutActive) {
        try {
          const boxesToSync =
            runKeepoutBoxes !== undefined
              ? runKeepoutBoxes
              : computeEffectiveKeepoutBoxes({
                  templateId: runCfg.programId ?? runBundle?.scene_id,
                  baseKeepouts: runBundle?.scene_manifest?.keepout_boxes ?? [],
                  sandboxScene: runCfg.sandboxScene,
                  customKeepouts: runCustomKeepoutBoxes ?? runCfg.customKeepoutBoxes ?? [],
                  keepoutActive: true,
                }).map((b) => ({
                  name: b.name,
                  min_m: (b.min_m ?? b.min) as [number, number, number],
                  max_m: (b.max_m ?? b.max) as [number, number, number],
                }));
          if (boxesToSync.length > 0) {
            checkAbort();
            await this.setKeepout(boxesToSync, epGen, bundleGen, myRunId);
          }
        } catch (syncErr: any) {
          if (
            syncErr?.code === 'CANCELLED' ||
            syncErr?.code === 'ENDPOINT_CHANGED' ||
            syncErr?.code === 'PLAN_STALE'
          ) {
            throw syncErr;
          }
          throw this.wrapKeepoutSyncError(syncErr);
        }
      }
      checkAbort();
      await this.sendCommand('/api/v1/torque', { enable: true }, epGen, bundleGen, myRunId, entrySignal);
      checkAbort();
      stagesCompleted.torque_enabled = true;

      checkAbort();
      await this.sendCommand('/api/v1/motion/home', {}, epGen, bundleGen, myRunId, entrySignal);
      checkAbort();
      stagesCompleted.home = true;

      const snap0 = await this.getSnapshot(epGen, bundleGen, myRunId);
      checkAbort();
      if (snap0) {
        if (snap0.io?.board_ng === true || snap0.io?.fixture_test_pass === false) {
          partIsNg = true;
        }
        if (opts?.onProgress) {
          opts.onProgress(snap0);
          checkAbort();
        }
      }

      for (let idx = 0; idx < runBlocks.length; idx++) {
        checkAbort();
        const blk = runBlocks[idx] as ExtendedSandboxBlock;
        failedBlockId = blk.id;
        failedBlockIndex = idx;
        if (opts?.onBlockStart) {
          opts.onBlockStart(idx, structuredClone(blk));
          checkAbort();
        }
        const stepTag = `Step ${idx + 1}/${runBlocks.length}: ${blk.kind}`;
        const isDetectFailRecoveryBlock =
          blk.kind === 'branch_ng' && (blk.condition ?? 'ng') === 'detect_fail';
        if (detectFailed && blk.kind !== 'detect' && !isDetectFailRecoveryBlock) {
          if (blk.kind === 'pick') {
            isHolding = false;
            stagesCompleted.pick_skipped_detect_fail = true;
          } else {
            stagesCompleted[`${blk.kind}_skipped_detect_fail`] = true;
          }
          continue;
        }

        switch (blk.kind) {
          case 'detect': {
            const vision = blk.vision ?? 'fixed';
            const hasDetectFailBranch = runBlocks
              .slice(idx + 1)
              .some((b) => b.kind === 'branch_ng' && (b as any).condition === 'detect_fail');
            if (vision === 'fixed') {
              detectedHit = null;
              detectFailed = false;
              stagesCompleted.detect_fixed = true;
            } else {
              checkAbort();
              await this.sendCommand('/api/v1/action/move_to_pose', {
                name: resolveCanonicalPoseName('scan'),
                speed_scale: speedScale,
                tag: `${stepTag} (scan)`,
              }, epGen, bundleGen, myRunId, entrySignal);
              stagesCompleted.scan = true;
              checkAbort();
              const detRes = await this.triggerDetection({
                label: blk.targetLabel?.trim() || entryTargetLabel || null,
                minScore: 0.35,
                waitMs: 2500,
                signal: entrySignal,
                endpointGen: epGen,
                bundleGen,
                runOwnerId: myRunId,
              });
              checkAbort();
              if (!detRes.ok || detRes.detections.length === 0) {
                if (hasDetectFailBranch) {
                  detectFailed = true;
                  detectedHit = null;
                  stagesCompleted.detect_failed = true;
                  break;
                }
                const err: any = new Error(
                  detRes.error
                    ? `Detection error: ${detRes.error}`
                    : `No matching target detected (saw: ${detRes.allLabels.join(', ') || 'none'}).`
                );
                err.code = 'TARGET_LOST';
                throw err;
              }
              detectedHit = detRes.detections[0];
              detectFailed = false;
              if (String(detectedHit.label ?? '').toLowerCase().includes('ng')) {
                partIsNg = true;
              }
              stagesCompleted.detected = true;
            }
            break;
          }

          case 'pick': {
            if (detectFailed) {
              isHolding = false;
              stagesCompleted.pick_skipped_detect_fail = true;
              break;
            }
            const hasNotHoldingBranch = runBlocks
              .slice(idx + 1)
              .some((b) => b.kind === 'branch_ng' && (b as any).condition === 'not_holding');
            if (detectedHit) {
              checkAbort();
              const dryUrl = this.toFetchUrl(this.resolveApiUrl('api/v1/action/grasp'));
              const dryBody: Record<string, any> = {
                label: detectedHit.label,
                box_norm: detectedHit.box_norm,
                dry_run: true,
                overrides: graspOverrides,
              };
              if (detectedHit.frame_id !== undefined) dryBody.frame_id = detectedHit.frame_id;
              if (detectedHit.ts_ms !== undefined) dryBody.ts_ms = detectedHit.ts_ms;
              let dryRes: Response;
              try {
                dryRes = await this.fetchNoCookies(dryUrl, {
                  method: 'POST',
                  headers: this.withAuthHeaders({ 'Content-Type': 'application/json' }),
                  body: JSON.stringify(dryBody),
                  ...(entrySignal ? { signal: entrySignal } : {}),
                });
              } catch (fetchErr) {
                checkAbort();
                throw fetchErr;
              }
              checkAbort();
              if (dryRes.ok) {
                const dryJson = await dryRes.json().catch(() => null);
                checkAbort();
                if (dryJson && dryJson.reachable === false) {
                  const err: any = new Error(dryJson.message || 'Detected target is out of reach.');
                  err.code = dryJson.code || 'IK_UNREACHABLE';
                  throw err;
                }
              }
              checkAbort();
              const graspBody: Record<string, any> = {
                label: detectedHit.label,
                box_norm: detectedHit.box_norm,
                tag: `${stepTag} (${detectedHit.label})`,
                overrides: graspOverrides,
              };
              if (detectedHit.frame_id !== undefined) graspBody.frame_id = detectedHit.frame_id;
              if (detectedHit.ts_ms !== undefined) graspBody.ts_ms = detectedHit.ts_ms;
              const graspRes = await this.sendCommand('/api/v1/action/grasp', graspBody, epGen, bundleGen, myRunId, entrySignal);
              checkAbort();
              if (graspRes?.action?.holding === false || graspRes?.holding === false) {
                if (hasNotHoldingBranch) {
                  isHolding = false;
                  stagesCompleted.pick_missed = true;
                  break;
                }
                const err: any = new Error('Gripper closed without holding detected target.');
                err.code = 'NOT_HOLDING';
                throw err;
              }
              isHolding = true;
              stagesCompleted.picked = true;
            } else {
              checkAbort();
              await this.sendCommand('/api/v1/action/gripper', { command: 'open', tag: `${stepTag} (open)` }, epGen, bundleGen, myRunId, entrySignal);
              checkAbort();
              await this.sendCommand('/api/v1/action/move_to_pose', {
                name: resolveCanonicalPoseName('pick_target'),
                speed_scale: speedScale,
                tag: `${stepTag} (pick_target)`,
              }, epGen, bundleGen, myRunId, entrySignal);
              checkAbort();
              const closeRes = await this.sendCommand('/api/v1/action/gripper', {
                command: 'close',
                grasp: true,
                tag: `${stepTag} (close)`,
              }, epGen, bundleGen, myRunId, entrySignal);
              checkAbort();
              if (closeRes?.action?.holding === false || closeRes?.holding === false) {
                if (hasNotHoldingBranch) {
                  isHolding = false;
                  stagesCompleted.pick_missed = true;
                  break;
                }
                const err: any = new Error('Gripper closed without holding workpiece at pick_target.');
                err.code = 'NOT_HOLDING';
                throw err;
              }
              isHolding = true;
              stagesCompleted.picked = true;
            }
            break;
          }

          case 'via': {
            if (blk.clearance !== 'bypass' && typeof blk.viaZ === 'number' && Number.isFinite(blk.viaZ)) {
              approachHeightM = Math.max(0.03, Math.min(0.25, blk.viaZ));
            } else {
              approachHeightM = 0.08;
            }
            stagesCompleted.via = true;
            break;
          }

          case 'station': {
            const ms = Math.min(3000, Math.max(100, Math.round((blk.dwellS ?? runCfg.dwellS ?? 1.0) * 1000)));
            const endAt = Date.now() + ms;
            while (Date.now() < endAt) {
              checkAbort();
              await new Promise((r) => setTimeout(r, Math.min(50, Math.max(5, endAt - Date.now()))));
            }
            checkAbort();
            stagesCompleted.station = true;
            break;
          }

          case 'place': {
            if (alreadyPlaced) break;
            checkAbort();
            const tgt = blk.target ?? 'primary';
            const poseName = resolveCanonicalPoseName(tgt);
            await this.sendCommand('/api/v1/action/place', {
              pose: poseName,
              approach_height_m: approachHeightM,
              release: true,
              retreat: true,
              speed_scale: speedScale,
              tag: `${stepTag} (${poseName})`,
            }, epGen, bundleGen, myRunId, entrySignal);
            checkAbort();
            isHolding = false;
            alreadyPlaced = true;
            stagesCompleted[`placed_${poseName}`] = true;
            break;
          }

          case 'move_pose': {
            checkAbort();
            const poseName = resolveSandboxPoseName(blk.pose, 'scan');
            const blkSpeed = Math.min(
              speedCap,
              clampFirstRunMoveSpeed(blk.speed_scale, speedScale)
            );
            await this.sendCommand('/api/v1/action/move_to_pose', {
              name: poseName,
              speed_scale: blkSpeed,
              tag: `${stepTag} (${poseName})`,
            }, epGen, bundleGen, myRunId, entrySignal);
            checkAbort();
            stagesCompleted[`move_pose_${poseName}`] = true;
            break;
          }

          case 'branch_ng': {
            checkAbort();
            const condition = blk.condition ?? 'ng';
            const ngPose = resolveSandboxPoseName(blk.ng_pose ?? 'bin_ng', 'bin_ng');
            const okPose = resolveSandboxPoseName(blk.ok_pose ?? 'primary', 'primary');
            const blkSpeed = Math.min(
              speedCap,
              clampFirstRunMoveSpeed(blk.speed_scale, speedScale)
            );
            const takeNg =
              condition === 'not_holding'
                ? !isHolding
                : condition === 'detect_fail'
                  ? detectFailed
                  : partIsNg;
            const targetPose = takeNg ? ngPose : okPose;
            const movedPart = isHolding && !alreadyPlaced;
            if (movedPart) {
              await this.sendCommand('/api/v1/action/place', {
                pose: targetPose,
                approach_height_m: approachHeightM,
                release: true,
                retreat: true,
                speed_scale: blkSpeed,
                tag: `${stepTag} (${takeNg ? 'NG' : 'OK'} -> ${targetPose})`,
              }, epGen, bundleGen, myRunId, entrySignal);
              checkAbort();
              isHolding = false;
              alreadyPlaced = true;
            } else {
              await this.sendCommand('/api/v1/action/move_to_pose', {
                name: targetPose,
                speed_scale: blkSpeed,
                tag: `${stepTag} (${takeNg ? 'NG' : 'OK'} -> ${targetPose})`,
              }, epGen, bundleGen, myRunId, entrySignal);
              checkAbort();
            }
            stagesCompleted[takeNg ? 'branch_ng_taken' : 'branch_ok_taken'] = true;
            stagesCompleted[`branch_${takeNg ? 'ng' : 'ok'}_${targetPose}`] = true;
            if (takeNg && movedPart) {
              stagesCompleted.ng_bin = true;
            }
            if (condition === 'detect_fail') {
              detectFailed = false;
            }
            break;
          }
        }

        const stepSnap = await this.getSnapshot(epGen, bundleGen, myRunId);
        checkAbort();
        if (stepSnap) {
          if (stepSnap.io?.board_ng === true || stepSnap.io?.fixture_test_pass === false) {
            partIsNg = true;
          }
          if (opts?.onProgress) {
            opts.onProgress(stepSnap);
            checkAbort();
          }
        }
      }

      checkAbort();
      await this.sendCommand('/api/v1/motion/home', {}, epGen, bundleGen, myRunId, entrySignal);
      checkAbort();
      stagesCompleted.returned_home = true;

      const finalSnap = await this.getSnapshot(epGen, bundleGen, myRunId);
      checkAbort();
      if (finalSnap && opts?.onProgress) {
        opts.onProgress(finalSnap);
        checkAbort();
      }

      const elapsedS = (Date.now() - startTime) / 1000;
      return {
        success: true,
        code: null,
        cycleTimeS: elapsedS,
        simTimeS: elapsedS,
        stagesCompleted,
        collisionOccurred: false,
        torqueHoldOccurred: false,
        finalIo: finalSnap?.io ?? {},
      };
    } catch (err: any) {
      if (epGen === this.endpointGeneration && this.activeRunOwnerId === myRunId) {
        await this.stop(epGen, myRunId).catch(() => {});
      }
      const elapsedS = (Date.now() - startTime) / 1000;
      const rawMsg = err?.message || String(err);
      let code: any = err?.code || null;
      if (!code) {
        const match = rawMsg.match(/[A-Z][A-Z0-9_]{2,}/);
        code = match ? match[0] : 'FAILED';
      }
      const failRes: EpisodeRunResult = {
        success: false,
        code,
        message: rawMsg,
        cycleTimeS: elapsedS,
        simTimeS: elapsedS,
        stagesCompleted,
        collisionOccurred: code === 'COLLISION',
        torqueHoldOccurred: code === 'TORQUE_HOLD',
        finalIo: {},
        failedBlockId,
        failedBlockIndex,
      };
      if (typeof err?.current_revision === 'number') {
        (failRes as any).current_revision = err.current_revision;
      }
      return failRes;
    } finally {
      if (epGen === this.endpointGeneration && this.activeRunOwnerId === myRunId) {
        if (this.generation > 0) {
          await this.releaseLease().catch(() => {});
        }
        this.leaseHolder = null;
        this.stopHeartbeat();
      }
    }
  }

  public async getSnapshot(
    expectedEndpointGen?: number,
    expectedBundleGen?: number,
    expectedRunOwnerId?: number
  ): Promise<SimSnapshot | null> {
    const gen = expectedEndpointGen ?? this.endpointGeneration;
    const entryBundleGen = expectedBundleGen ?? this.bundleGeneration;
    const endpoint = this.apiBaseUrl;
    if (expectedEndpointGen !== undefined) {
      this.assertEndpointGeneration(expectedEndpointGen, 'getSnapshot');
    }
    if (expectedBundleGen !== undefined) {
      this.assertBundleGeneration(expectedBundleGen, 'getSnapshot');
    }
    if (expectedRunOwnerId !== undefined) {
      this.assertRunOwner(expectedRunOwnerId, 'getSnapshot');
    }
    // 1. Try sandbox state
    try {
      const url = this.resolveApiUrl('api/v1/sandbox/state');
      const headers = this.withAuthHeaders();
      const res = await this.fetchNoCookies(this.toFetchUrl(url), headers ? { headers } : undefined);
      if (expectedEndpointGen !== undefined) {
        this.assertEndpointGeneration(expectedEndpointGen, 'getSnapshot');
      } else if (gen !== this.endpointGeneration || endpoint !== this.apiBaseUrl) {
        return null;
      }
      if (expectedBundleGen !== undefined) {
        this.assertBundleGeneration(expectedBundleGen, 'getSnapshot');
      } else if (entryBundleGen !== this.bundleGeneration) {
        return null;
      }
      if (expectedRunOwnerId !== undefined) {
        this.assertRunOwner(expectedRunOwnerId, 'getSnapshot');
      }
      if (res.ok) {
        const data = await res.json();
        if (expectedEndpointGen !== undefined) {
          this.assertEndpointGeneration(expectedEndpointGen, 'getSnapshot');
        } else if (gen !== this.endpointGeneration || endpoint !== this.apiBaseUrl) {
          return null;
        }
        if (expectedBundleGen !== undefined) {
          this.assertBundleGeneration(expectedBundleGen, 'getSnapshot');
        } else if (entryBundleGen !== this.bundleGeneration) {
          return null;
        }
        if (expectedRunOwnerId !== undefined) {
          this.assertRunOwner(expectedRunOwnerId, 'getSnapshot');
        }
        this.latestSnapshot = {
          seq: data.seq || 0,
          simTimeS: data.sim_time_s || 0,
          positions: data.positions || [0, 0, 0, 0, 0, 1.5708, 0],
          tcp: data.tcp || [0, 0, 0],
          objects: data.objects || {},
          task: data.task || null,
          io: data.io || {},
          leaseHolder: this.leaseHolder,
          leaseBusy: this.leaseBusy,
        };
        this.latestSnapshotBundleGen = entryBundleGen;
        return this.latestSnapshot;
      }
    } catch (err: any) {
      if (err?.code === 'ENDPOINT_CHANGED' || err?.code === 'PLAN_STALE') throw err;
    }

    // 2. Fallback to GET /api/v1/observation
    try {
      const obsUrl = this.resolveApiUrl('api/v1/observation');
      const headers = this.withAuthHeaders();
      const obsRes = await this.fetchNoCookies(this.toFetchUrl(obsUrl), headers ? { headers } : undefined);
      if (expectedEndpointGen !== undefined) {
        this.assertEndpointGeneration(expectedEndpointGen, 'getSnapshot');
      } else if (gen !== this.endpointGeneration || endpoint !== this.apiBaseUrl) {
        return null;
      }
      if (expectedBundleGen !== undefined) {
        this.assertBundleGeneration(expectedBundleGen, 'getSnapshot');
      } else if (entryBundleGen !== this.bundleGeneration) {
        return null;
      }
      if (expectedRunOwnerId !== undefined) {
        this.assertRunOwner(expectedRunOwnerId, 'getSnapshot');
      }
      if (obsRes.ok) {
        const data = await obsRes.json();
        if (expectedEndpointGen !== undefined) {
          this.assertEndpointGeneration(expectedEndpointGen, 'getSnapshot');
        } else if (gen !== this.endpointGeneration || endpoint !== this.apiBaseUrl) {
          return null;
        }
        if (expectedBundleGen !== undefined) {
          this.assertBundleGeneration(expectedBundleGen, 'getSnapshot');
        } else if (entryBundleGen !== this.bundleGeneration) {
          return null;
        }
        if (expectedRunOwnerId !== undefined) {
          this.assertRunOwner(expectedRunOwnerId, 'getSnapshot');
        }
        if (typeof data.epoch_id === 'number' && Number.isFinite(data.epoch_id)) {
          this.epochId = data.epoch_id;
          this.epochSeen = true;
        }
        const validPrevSnapshot =
          this.latestSnapshot && this.latestSnapshotBundleGen === entryBundleGen
            ? this.latestSnapshot
            : null;
        const positions =
          data.positions ||
          data.state?.positions ||
          (validPrevSnapshot?.positions ?? [0, 0, 0, 0, 0, 1.5708, 0]);
        let tcp: [number, number, number] = [0, 0, 0];
        if (Array.isArray(data.tcp) && data.tcp.length >= 3) {
          tcp = [data.tcp[0], data.tcp[1], data.tcp[2]];
        } else if (data.tcp && Array.isArray(data.tcp.xyz_m) && data.tcp.xyz_m.length >= 3) {
          tcp = [data.tcp.xyz_m[0], data.tcp.xyz_m[1], data.tcp.xyz_m[2]];
        } else if (data.state?.tcp && Array.isArray(data.state.tcp) && data.state.tcp.length >= 3) {
          tcp = [data.state.tcp[0], data.state.tcp[1], data.state.tcp[2]];
        } else if (validPrevSnapshot?.tcp) {
          tcp = validPrevSnapshot.tcp;
        }

        this.latestSnapshot = {
          seq: (validPrevSnapshot?.seq ?? 0) + 1,
          simTimeS: data.timestamp ?? (validPrevSnapshot?.simTimeS ?? 0),
          positions,
          tcp,
          objects: data.objects ?? (validPrevSnapshot?.objects ?? {}),
          task: data.task ?? (validPrevSnapshot?.task ?? null),
          io: data.io ?? (validPrevSnapshot?.io ?? {}),
          leaseHolder: data.lease_owner ?? data.lease_holder ?? this.leaseHolder,
          leaseBusy: data.lease_busy ?? this.leaseBusy,
        };
        this.latestSnapshotBundleGen = entryBundleGen;
        return this.latestSnapshot;
      }
    } catch (err: any) {
      if (err?.code === 'ENDPOINT_CHANGED' || err?.code === 'PLAN_STALE') throw err;
    }

    if (expectedEndpointGen !== undefined) {
      this.assertEndpointGeneration(expectedEndpointGen, 'getSnapshot');
    } else if (gen !== this.endpointGeneration || endpoint !== this.apiBaseUrl) {
      return null;
    }
    if (expectedBundleGen !== undefined) {
      this.assertBundleGeneration(expectedBundleGen, 'getSnapshot');
    } else if (entryBundleGen !== this.bundleGeneration) {
      return null;
    }
    if (expectedRunOwnerId !== undefined) {
      this.assertRunOwner(expectedRunOwnerId, 'getSnapshot');
    }
    return this.latestSnapshotBundleGen === this.bundleGeneration ? this.latestSnapshot : null;
  }

  public async getGeomMetas(): Promise<GeomMeta[]> {
    return [];
  }

  public async destroy(): Promise<void> {
    this.endpointGeneration += 1;
    this.bundleGeneration += 1;
    this.activationSeq += 1;
    this.remoteActivationGen += 1;
    this.pendingRemoteActivationCount = 0;
    this.activeRunOwnerId = ++this.nextRunOwnerId;
    const oldEndpoint = this.apiBaseUrl;
    const oldToken = this.operatorToken;
    this.stopHeartbeat();
    this.epochId = 0;
    this.epochSeen = false;
    this.latestSnapshot = null;
    this.latestSnapshotBundleGen = -1;
    this.clearLocalAuthState();
    this.socketGeneration += 1;
    if (this.ws) {
      try {
        this.ws.close();
      } catch (_) {}
      this.ws = null;
    }
    this.rejectPendingWsRequests('ADAPTER_DESTROYED');
    this.connected = false;
    if (oldToken) {
      await this.postLockOnEndpoint(oldEndpoint, oldToken);
    }
  }
}
