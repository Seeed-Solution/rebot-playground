/**
 * StaticWasmAdapter: Implements SimAdapter for mode="game", talking cleanly to
 * physics.worker.ts via typed RPC and event messages with Transferable buffers.
 */

import type {
  BatchRunResult,
  BundleFile,
  CameraFrameResult,
  DualCameraFramePayload,
  EpisodeRunResult,
  GeomMeta,
  JobRunConfig,
  SimAdapter,
  SimMode,
  SimSnapshot,
} from './types.ts';

function isDualCameraFrame(frame: CameraFrameResult): frame is DualCameraFramePayload {
  return Boolean(frame && typeof frame === 'object' && 'kind' in frame && frame.kind === 'dual');
}

export class StaticWasmAdapter implements SimAdapter {
  public readonly mode: SimMode = 'game';
  private worker: Worker | null = null;
  private nextMsgId = 1;
  private pending = new Map<
    number,
    {
      resolve: (val: any) => void;
      reject: (err: any) => void;
    }
  >();
  private onProgressCallback?: (snap: SimSnapshot) => void;
  private currentConfig: JobRunConfig | null = null;
  private cachedSnapshot: SimSnapshot | null = null;
  private cachedGeomMetas: GeomMeta[] = [];
  private cameraFrameProvider: (() => CameraFrameResult | Promise<CameraFrameResult>) | null = null;
  private geomMetasCallback: ((metas: GeomMeta[]) => void) | null = null;
  private batchAborted = false;
  private configChain: Promise<void> = Promise.resolve();

  public onGeomMetasUpdated(cb: ((metas: GeomMeta[]) => void) | null): void {
    this.geomMetasCallback = cb;
  }

  public setCameraFrameProvider(fn: (() => CameraFrameResult | Promise<CameraFrameResult>) | null): void {
    this.cameraFrameProvider = fn;
  }

  public async init(baseUrl: string, _options?: { apiBaseUrl?: string }): Promise<void> {
    if (typeof Worker !== 'undefined') {
      this.worker = new Worker(new URL('../engine/physics.worker.ts', import.meta.url), {
        type: 'module',
      });

      this.worker.onmessage = (e: MessageEvent) => {
        const { id, ok, data, error, type, snapshot, geomMetas, requestId } = e.data || {};

        if (type === 'cycleProgress' && snapshot) {
          this.cachedSnapshot = snapshot;
          if (this.onProgressCallback) {
            this.onProgressCallback(snapshot);
          }
          return;
        }

        if (type === 'geomMetasUpdated' && geomMetas) {
          this.cachedGeomMetas = geomMetas;
          if (this.geomMetasCallback) {
            this.geomMetasCallback(geomMetas);
          }
          return;
        }

        if (type === 'requestCameraFrame') {
          if (this.cameraFrameProvider) {
            Promise.resolve()
              .then(() => this.cameraFrameProvider!())
              .then((frame) => {
                if (isDualCameraFrame(frame)) {
                  this.worker?.postMessage(
                    {
                      type: 'cameraFrame',
                      requestId,
                      frame: null,
                      dualFrame: {
                        kind: 'dual',
                        width: frame.width,
                        height: frame.height,
                        left: frame.left,
                        right: frame.right,
                      },
                    },
                    [frame.left.buffer, frame.right.buffer]
                  );
                  return;
                }
                this.worker?.postMessage(
                  { type: 'cameraFrame', requestId, frame: frame ?? null },
                  frame ? [frame.buffer] : []
                );
              })
              .catch((err) => {
                console.error('[StaticWasmAdapter] cameraFrameProvider error:', err);
                this.worker?.postMessage({ type: 'cameraFrame', requestId, frame: null });
              });
          } else {
            this.worker?.postMessage({ type: 'cameraFrame', requestId, frame: null });
          }
          return;
        }

        if (id && this.pending.has(id)) {
          const { resolve, reject } = this.pending.get(id)!;
          this.pending.delete(id);
          if (ok) {
            resolve(data);
          } else {
            reject(new Error(error || 'Worker request failed'));
          }
        }
      };

      await this.sendRpc('init', { baseUrl });
    }
  }

  public async loadBundle(bundle: BundleFile, seed = 42): Promise<void> {
    if (!bundle.bundle_url && typeof location !== 'undefined') {
      bundle.bundle_url = new URL('./', location.href).href;
    }
    await this.sendRpc('loadBundle', { bundle, seed });
  }

  public async reset(seed = 42): Promise<void> {
    await this.sendRpc('reset', { seed });
  }

  public async setConfig(config: JobRunConfig): Promise<void> {
    const prevChain = this.configChain;
    let release!: () => void;
    this.configChain = new Promise<void>((r) => {
      release = r;
    });
    await prevChain;
    try {
      await this.sendRpc('setConfig', { config });
      this.currentConfig = config;
    } finally {
      release();
    }
  }

  public async setIo(channel: string, value: boolean | number): Promise<void> {
    await this.sendRpc('setIo', { channel, value });
  }

  public async agentMoveTo(
    params: {
      xyz: [number, number, number];
      rpy?: [number, number, number];
      speedScale?: number;
      linearSpeedMps?: number;
    },
    onProgress?: (snapshot: SimSnapshot) => void
  ): Promise<Record<string, unknown>> {
    this.onProgressCallback = onProgress;
    try {
      return await this.sendRpc<Record<string, unknown>>('agentMoveTo', params);
    } finally {
      this.onProgressCallback = undefined;
    }
  }

  public async agentMoveJoints(
    params: { positions: number[]; speedScale?: number },
    onProgress?: (snapshot: SimSnapshot) => void
  ): Promise<Record<string, unknown>> {
    this.onProgressCallback = onProgress;
    try {
      return await this.sendRpc<Record<string, unknown>>('agentMoveJoints', params);
    } finally {
      this.onProgressCallback = undefined;
    }
  }

  public async agentGripper(
    params: { fraction: number },
    onProgress?: (snapshot: SimSnapshot) => void
  ): Promise<Record<string, unknown>> {
    this.onProgressCallback = onProgress;
    try {
      return await this.sendRpc<Record<string, unknown>>('agentGripper', params);
    } finally {
      this.onProgressCallback = undefined;
    }
  }

  public async agentDetect(params?: { label?: string }): Promise<Record<string, unknown>> {
    return await this.sendRpc<Record<string, unknown>>('agentDetect', params ?? {});
  }

  public async agentExecuteSteps(
    params: { steps: Array<Record<string, unknown>> },
    onProgress?: (snapshot: SimSnapshot) => void
  ): Promise<Record<string, unknown>> {
    this.onProgressCallback = onProgress;
    try {
      return await this.sendRpc<Record<string, unknown>>('agentExecuteSteps', params);
    } finally {
      this.onProgressCallback = undefined;
    }
  }

  public async runCycle(onProgress?: (snapshot: SimSnapshot) => void): Promise<EpisodeRunResult> {
    this.onProgressCallback = onProgress;
    try {
      const result = await this.sendRpc<EpisodeRunResult>('runJobProgram', {
        config: this.currentConfig,
      });
      return result;
    } finally {
      this.onProgressCallback = undefined;
    }
  }

  public async getGhostTrajectory(config: JobRunConfig): Promise<Array<[number, number, number]>> {
    if (!this.worker) return [];
    try {
      return (
        (await this.sendRpc<Array<[number, number, number]>>('getGhostTrajectory', { config })) ||
        []
      );
    } catch (_) {
      return [];
    }
  }

  public async runBatch(
    runs: number,
    onRunDone?: (runIndex: number, result: EpisodeRunResult) => void
  ): Promise<BatchRunResult> {
    this.batchAborted = false;
    const results: EpisodeRunResult[] = [];
    let passed = 0;
    let totalCycleTime = 0;
    let ngSortedCorrectly = 0;

    for (let i = 0; i < runs; i++) {
      if (this.batchAborted) break;
      await this.reset(42 + i);
      if (this.batchAborted) break;
      const res = await this.sendRpc<EpisodeRunResult>('runJobProgram', {
        config: this.currentConfig,
        fastForward: true,
      });
      if (this.batchAborted) break;
      this.cachedSnapshot = await this.getSnapshot();
      results.push(res);
      if (res.success) {
        passed++;
        totalCycleTime += res.cycleTimeS;
      }
      if (res.stagesCompleted?.ng_bin) {
        ngSortedCorrectly++;
      }
      if (onRunDone) {
        onRunDone(i, res);
      }
    }

    const meanCycleTimeS = passed > 0 ? totalCycleTime / passed : 0;
    const uph = meanCycleTimeS > 0 ? Math.round(3600 / meanCycleTimeS) : 0;
    const passRatio = runs > 0 ? passed / runs : 0;
    let safetyMargin: 'Pass' | 'Warn' | 'Fail' =
      passRatio >= 0.95 ? 'Pass' : passRatio >= 0.7 ? 'Warn' : 'Fail';
    if (this.batchAborted || results.length < runs) {
      safetyMargin = 'Fail';
    }

    return {
      runs,
      passed,
      meanCycleTimeS,
      uph,
      ngSortedCorrectly,
      safetyMargin,
      results,
    };
  }

  public async stop(): Promise<void> {
    this.batchAborted = true;
    await this.sendRpc('stop', {});
  }

  public async getSnapshot(): Promise<SimSnapshot | null> {
    if (!this.worker) return this.cachedSnapshot;
    try {
      const snap = await this.sendRpc<SimSnapshot>('getSnapshot', {});
      this.cachedSnapshot = snap;
      return snap;
    } catch (_) {
      return this.cachedSnapshot;
    }
  }

  public async getGeomMetas(): Promise<GeomMeta[]> {
    if (!this.worker) return this.cachedGeomMetas;
    try {
      const metas = await this.sendRpc<GeomMeta[]>('getGeomMetas', {});
      if (metas && metas.length > 0) {
        this.cachedGeomMetas = metas;
      }
      return this.cachedGeomMetas;
    } catch (_) {
      return this.cachedGeomMetas;
    }
  }

  public async destroy(): Promise<void> {
    this.batchAborted = true;
    if (this.worker) {
      this.worker.terminate();
      this.worker = null;
    }
    for (const p of this.pending.values()) {
      p.reject(new Error('ADAPTER_DESTROYED'));
    }
    this.pending.clear();
  }

  private sendRpc<T = any>(type: string, payload: any): Promise<T> {
    return new Promise((resolve, reject) => {
      if (!this.worker) {
        // Fallback or mocked environment
        resolve({} as T);
        return;
      }
      const id = this.nextMsgId++;
      this.pending.set(id, { resolve, reject });
      this.worker.postMessage({ id, type, payload });
    });
  }
}
