/**
 * ArmdLiveAdapter: Connects reBot Cyclops to live armd backend via same-origin relative URLs and WebSockets.
 * Manages client leases, polls arm telemetry, and triggers real arm actions using real armd WS protocol.
 */

import type {
  BundleFile,
  EpisodeRunResult,
  GeomMeta,
  JobRunConfig,
  SimAdapter,
  SimMode,
  SimSnapshot,
} from './types.ts';

export class ArmdLiveAdapter implements SimAdapter {
  public readonly mode: SimMode = 'armd';
  private baseUrl = './';
  private apiBaseUrl = 'http://127.0.0.1:8080';
  private ws: WebSocket | null = null;
  private wsUrl = 'ws://127.0.0.1:8080/api/v1/ws?obs_hz=10';
  private connected = false;

  private clientId = `cyclops_${Math.random().toString(36).substring(2, 9)}`;
  private nextSeq = 1;
  private nextRequestId = 1;
  private generation = 0;
  private epochId = 0;
  private epochSeen = false;
  private heartbeatTimer: any = null;

  private leaseHolder: string | null = null;
  private leaseBusy = false;
  private currentConfig: JobRunConfig | null = null;
  private currentBundle: BundleFile | null = null;
  private latestSnapshot: SimSnapshot | null = null;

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

  public resolveApiUrl(relPath: string): string {
    const cleanRel = relPath.replace(/^\/+/, '');
    const base = this.apiBaseUrl.endsWith('/') ? this.apiBaseUrl : `${this.apiBaseUrl}/`;
    return new URL(cleanRel, base).href;
  }

  public resolveWsUrl(): string {
    return this.wsUrl;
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
      chosenApi = 'http://127.0.0.1:8080';
    }

    this.apiBaseUrl = chosenApi.endsWith('/') ? chosenApi : `${chosenApi}/`;

    try {
      const u = new URL(this.apiBaseUrl);
      const wsProto = u.protocol === 'https:' ? 'wss:' : 'ws:';
      this.wsUrl = `${wsProto}//${u.host}/api/v1/ws?obs_hz=10`;
    } catch (_) {
      this.wsUrl = 'ws://127.0.0.1:8080/api/v1/ws?obs_hz=10';
    }
  }

  private toFetchUrl(url: string): string {
    if (typeof window === 'undefined' && !url.startsWith('http://') && !url.startsWith('https://')) {
      return new URL(url, 'http://127.0.0.1:8080/').href;
    }
    return url;
  }

  public async init(baseUrl: string, options?: { apiBaseUrl?: string }): Promise<void> {
    this.setupUrls(baseUrl, options);
    // Check connection via safety description
    try {
      const url = this.resolveApiUrl('api/v1/safety/describe');
      const res = await fetch(this.toFetchUrl(url));
      if (res.ok) {
        this.connected = true;
        this.initWs();
      } else {
        this.connected = false;
      }
    } catch (_) {
      // Offline / unstarted live backend
      this.connected = false;
    }
  }

  private initWs(): void {
    if (typeof WebSocket === 'undefined') return;
    try {
      const wsUrl = this.resolveWsUrl();
      this.ws = new WebSocket(wsUrl);

      this.ws.onopen = () => {
        this.connected = true;
      };

      this.ws.onmessage = (event) => {
        try {
          const data = JSON.parse(event.data);
          this.handleWsMessage(data);
        } catch (_) {}
      };

      this.ws.onerror = () => {
        this.connected = false;
      };
      this.ws.onclose = () => {
        this.stopHeartbeat();
        this.ws = null;
        this.connected = false;
        this.epochSeen = false;
      };
    } catch (_) {}
  }

  private ensureWsConnected(timeoutMs = 3000): Promise<void> {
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

  private handleWsMessage(data: any): void {
    if (!data || typeof data !== 'object') return;

    // 1. Typed control replies
    if (data.type) {
      switch (data.type) {
        case 'lease_granted': {
          this.generation = Number(data.generation) || 0;
          this.leaseBusy = false;
          this.leaseHolder = data.client_id || this.clientId;
          this.startHeartbeat();
          const seq = data.seq;
          if (seq && this.pendingLease.has(seq)) {
            const { resolve } = this.pendingLease.get(seq)!;
            this.pendingLease.delete(seq);
            resolve({ ok: true, generation: this.generation });
          }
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
          this.generation = 0;
          this.stopHeartbeat();
          this.leaseBusy = true;
          return;
        }

        case 'lease_released': {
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
              const errCode =
                data.error === 'controller_busy' || data.error === 'preemption_cooldown'
                  ? 'LEASE_BUSY'
                  : (data.code || data.error || data.message || 'COMMAND_REJECTED');
              const err = new Error(data.message || errCode);
              (err as any).code = errCode;
              reject(err);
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
            const errCode = data.code || data.error || data.message || 'COMMAND_REJECTED';
            const err = new Error(data.message || errCode);
            (err as any).code = errCode;
            reject(err);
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

      const positions =
        data.positions ||
        data.state?.positions ||
        (this.latestSnapshot?.positions ?? [0, 0, 0, 0, 0, 1.5708, 0]);
      const tcp =
        data.tcp ||
        data.state?.tcp ||
        (this.latestSnapshot?.tcp ?? [0, 0, 0]);

      this.latestSnapshot = {
        seq: data.seq ?? ((this.latestSnapshot?.seq ?? 0) + 1),
        simTimeS: data.sim_time_s ?? data.simTimeS ?? (this.latestSnapshot?.simTimeS ?? 0),
        positions,
        tcp,
        objects: data.objects ?? (this.latestSnapshot?.objects ?? {}),
        task: data.task ?? (this.latestSnapshot?.task ?? null),
        io: data.io ?? (this.latestSnapshot?.io ?? {}),
        leaseHolder: data.lease_owner ?? data.lease_holder ?? this.leaseHolder,
        leaseBusy: data.lease_busy ?? this.leaseBusy,
      };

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

  public async acquireLease(force = false): Promise<{ ok: boolean; holder?: string; generation?: number }> {
    await this.ensureWsConnected();

    const seq = this.nextSeq++;
    return new Promise((resolve, reject) => {
      this.pendingLease.set(seq, {
        resolve: (val) => {
          if (!val.ok && (val.error === 'controller_busy' || val.error === 'preemption_cooldown')) {
            this.leaseBusy = true;
          }
          resolve(val);
        },
        reject,
      });
      this.ws?.send(
        JSON.stringify({
          type: 'acquire_lease',
          client_id: this.clientId,
          seq,
          force: Boolean(force),
        })
      );
      setTimeout(() => {
        if (this.pendingLease.has(seq)) {
          this.pendingLease.delete(seq);
          resolve({ ok: false, holder: 'timeout' });
        }
      }, 3000);
    });
  }

  public async preemptLease(): Promise<void> {
    const res = await this.acquireLease(true);
    if (res.ok) {
      this.leaseBusy = false;
      this.leaseHolder = this.clientId;
    }
  }

  public async releaseLease(): Promise<void> {
    this.stopHeartbeat();
    if (this.ws && (this.ws.readyState === WebSocket.OPEN || this.ws.readyState === 1) && this.generation > 0) {
      try {
        this.ws.send(
          JSON.stringify({
            type: 'release_lease',
            generation: this.generation,
          })
        );
      } catch (_) {}
    }
    this.generation = 0;
  }

  public async sendCommand(path: string, body: any): Promise<any> {
    await this.ensureWsConnected();

    if (!this.epochSeen) {
      try {
        const obsUrl = this.resolveApiUrl('api/v1/observation');
        const obsRes = await fetch(this.toFetchUrl(obsUrl));
        if (obsRes.ok) {
          const obsData = await obsRes.json();
          if (typeof obsData.epoch_id === 'number' && Number.isFinite(obsData.epoch_id)) {
            this.epochId = obsData.epoch_id;
            this.epochSeen = true;
          }
        }
      } catch (_) {}
    }

    if (!this.epochSeen) {
      const err = new Error('Unable to synchronize armd epoch_id');
      (err as any).code = 'CONNECTION';
      throw err;
    }

    const reqId = this.nextRequestId++;
    const ack: any = await new Promise((resolve, reject) => {
      this.pendingCommands.set(reqId, { resolve, reject });
      this.ws?.send(
        JSON.stringify({
          type: 'command',
          request_id: reqId,
          path,
          body,
          generation: this.generation,
          epoch_id: this.epochId,
          client_id: this.clientId,
        })
      );
      setTimeout(() => {
        if (this.pendingCommands.has(reqId)) {
          this.pendingCommands.delete(reqId);
          reject(new Error('COMMAND_TIMEOUT'));
        }
      }, 5000);
    });

    if (ack && ack.ok === false) {
      const errCode =
        ack.error === 'controller_busy' || ack.error === 'preemption_cooldown'
          ? 'LEASE_BUSY'
          : (ack.code || ack.error || ack.message || 'COMMAND_REJECTED');
      const err = new Error(ack.message || errCode);
      (err as any).code = errCode;
      throw err;
    }

    const actionId = ack.action_id;
    if (actionId !== undefined && actionId !== null) {
      const durationSec = ack.duration_s ?? ack.expected_duration_s;
      const timeoutMs = Math.min(
        60000,
        Math.max(15000, Math.ceil((Number(durationSec) || 0) * 1000) + 10000)
      );
      const finalAction = await new Promise<any>((resolve, reject) => {
        this.pendingActions.set(actionId, { resolve, reject });
        this.pendingActions.set(String(actionId), { resolve, reject });
        setTimeout(() => {
          if (this.pendingActions.has(actionId)) {
            this.pendingActions.delete(actionId);
            this.pendingActions.delete(String(actionId));
            const err = new Error('ACTION_TIMEOUT');
            (err as any).code = 'TIMEOUT';
            reject(err);
          }
        }, timeoutMs);
      });
      return { ...ack, action: finalAction };
    }

    return ack;
  }

  public async loadBundle(bundle: BundleFile, _seed?: number): Promise<void> {
    this.currentBundle = bundle;
    const url = this.resolveApiUrl('api/v1/sandbox/activate');
    const body = {
      mode: 'armd',
      scene: bundle.scene_id,
      tool: bundle.tool_id,
    };
    try {
      await fetch(this.toFetchUrl(url), {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify(body),
      });
    } catch (_) {}
  }

  public async reset(_seed?: number): Promise<void> {
    try {
      await this.sendCommand('/api/v1/motion/home', {});
    } catch (_) {}
  }

  public async setConfig(config: JobRunConfig): Promise<void> {
    this.currentConfig = config;
  }

  public async setIo(channel: string, value: boolean | number): Promise<void> {
    const url = this.resolveApiUrl('api/v1/sandbox/io');
    const res = await fetch(this.toFetchUrl(url), {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ [channel]: value }),
    });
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

  public async runCycle(onProgress?: (snapshot: SimSnapshot) => void): Promise<EpisodeRunResult> {
    const startTime = Date.now();
    const stagesCompleted: Record<string, boolean> = {};
    let finalIo: Record<string, any> = {};

    // 1. Acquire control lease (force: false unless already held via preemptLease)
    const alreadyHeld = this.generation > 0 && !this.leaseBusy;
    if (!alreadyHeld) {
      let controlRes: { ok: boolean; holder?: string; generation?: number };
      try {
        controlRes = await this.acquireLease(false);
      } catch (err: any) {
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

    try {
      const closeAndRequireHolding = async (description = 'grasp') => {
        const res = await this.sendCommand('/api/v1/action/gripper', {
          command: 'close',
          grasp: true,
        });
        if ((res?.action && res.action.holding === false) || res?.holding === false) {
          const err: any = new Error(`${description} failed: NOT_HOLDING`);
          err.code = 'NOT_HOLDING';
          throw err;
        }
        return res;
      };

      // 2. Enable torque
      await this.sendCommand('/api/v1/torque', { enable: true });
      stagesCompleted.torque_enabled = true;

      // 3. Move home
      await this.sendCommand('/api/v1/motion/home', {});
      stagesCompleted.home = true;

      const snap0 = await this.getSnapshot();
      if (snap0 && onProgress) onProgress(snap0);

      const speedScale = Math.min(0.3, Math.max(0.1, this.currentConfig?.speedScale ?? 0.3));
      const sceneOrProg = (
        this.currentConfig?.programId ||
        this.currentBundle?.scene_id ||
        (this.currentBundle as any)?.manifest?.id ||
        ''
      ).toLowerCase();

      if (
        sceneOrProg.includes('coffee') ||
        sceneOrProg.includes('level1') ||
        sceneOrProg.includes('level2')
      ) {
        // Coffee sequence
        await this.sendCommand('/api/v1/action/gripper', { command: 'open' });
        await this.sendCommand('/api/v1/action/move_to_pose', {
          name: 'scan',
          speed_scale: speedScale,
        });
        stagesCompleted.scan = true;

        await this.sendCommand('/api/v1/action/move_to_pose', {
          name: 'drip_approach',
          speed_scale: speedScale,
        });
        await this.sendCommand('/api/v1/action/move_to_pose', {
          name: 'drip_tray',
          speed_scale: speedScale,
        });
        await closeAndRequireHolding('cup_grasp');
        stagesCompleted.cup_on_tray = true;

        await this.sendCommand('/api/v1/action/move_to_pose', {
          name: 'brew_above',
          speed_scale: speedScale,
        });
        await this.sendCommand('/api/v1/action/move_to_pose', {
          name: 'brew_press',
          speed_scale: speedScale,
        });
        stagesCompleted.brew_pressed = true;
        stagesCompleted.brewed = true;

        await this.sendCommand('/api/v1/action/move_to_pose', {
          name: 'brew_above',
          speed_scale: speedScale,
        });
        await this.sendCommand('/api/v1/action/move_to_pose', {
          name: 'pickup_approach',
          speed_scale: speedScale,
        });
        await closeAndRequireHolding('cup_regrasp');
        await this.sendCommand('/api/v1/action/place', {
          pose: 'pickup_counter',
          speed_scale: speedScale,
        });
        stagesCompleted.cup_served = true;
      } else if (sceneOrProg.includes('so101')) {
        // SO-ARM101 sequence
        await this.sendCommand('/api/v1/action/gripper', { command: 'open' });
        await this.sendCommand('/api/v1/action/move_to_pose', {
          name: 'ready',
          speed_scale: speedScale,
        });
        stagesCompleted.ready = true;

        await this.sendCommand('/api/v1/action/move_to_pose', {
          name: 'above_pick',
          speed_scale: speedScale,
        });
        await this.sendCommand('/api/v1/action/move_to_pose', {
          name: 'pick_cube',
          speed_scale: speedScale,
        });
        await closeAndRequireHolding('pick_cube');
        stagesCompleted.cube_picked = true;

        await this.sendCommand('/api/v1/action/move_to_pose', {
          name: 'above_place',
          speed_scale: speedScale,
        });
        await this.sendCommand('/api/v1/action/place', {
          pose: 'place_cube',
          speed_scale: speedScale,
        });
        stagesCompleted.cube_placed = true;
        stagesCompleted.cube_sorted = true;

        await this.sendCommand('/api/v1/action/move_to_pose', {
          name: 'ready',
          speed_scale: speedScale,
        });
      } else if (sceneOrProg.includes('screwdriver')) {
        // Screwdriver sequence
        await this.sendCommand('/api/v1/action/move_to_pose', {
          name: 'ready',
          speed_scale: speedScale,
        });
        stagesCompleted.ready = true;

        await this.sendCommand('/api/v1/action/move_to_pose', {
          name: 'above_screw1',
          speed_scale: speedScale,
        });
        await this.sendCommand('/api/v1/action/move_to_pose', {
          name: 'fasten_screw1',
          speed_scale: speedScale,
        });
        await this.setIo('spindle_rpm', 300);
        await this.setIo('spindle_rpm', 0);
        stagesCompleted.screw1_fastened = true;

        await this.sendCommand('/api/v1/action/move_to_pose', {
          name: 'above_screw1',
          speed_scale: speedScale,
        });
        await this.sendCommand('/api/v1/action/move_to_pose', {
          name: 'above_screw2',
          speed_scale: speedScale,
        });
        await this.sendCommand('/api/v1/action/move_to_pose', {
          name: 'fasten_screw2',
          speed_scale: speedScale,
        });
        await this.setIo('spindle_rpm', 300);
        await this.setIo('spindle_rpm', 0);
        stagesCompleted.screw2_fastened = true;
        stagesCompleted.fastened = true;

        await this.sendCommand('/api/v1/action/move_to_pose', {
          name: 'ready',
          speed_scale: speedScale,
        });
      } else if (
        sceneOrProg.includes('policy') ||
        sceneOrProg.includes('level5') ||
        Boolean(this.currentConfig?.policyEnabled)
      ) {
        const err: any = new Error(
          'Learned policy closed-loop servoing is not supported on live armd adapter without rebot-policy daemon'
        );
        err.code = 'INVALID_COMMAND';
        throw err;
      } else {
        // PCB / Level 3 / Level 4 / Inspection / Default
        await this.setIo('vacuum', false).catch(() => {});
        await this.sendCommand('/api/v1/action/gripper', { command: 'open' }).catch(() => {});
        await this.sendCommand('/api/v1/action/move_to_pose', {
          name: 'scan',
          speed_scale: speedScale,
        });
        stagesCompleted.scan = true;

        await this.sendCommand('/api/v1/action/move_to_pose', {
          name: 'infeed_approach',
          speed_scale: speedScale,
        });
        await this.sendCommand('/api/v1/action/move_to_pose', {
          name: 'infeed_pick',
          speed_scale: speedScale,
        });
        await this.setIo('vacuum', true);
        stagesCompleted.pcb_picked = true;

        await this.sendCommand('/api/v1/action/move_to_pose', {
          name: 'divider_clear',
          speed_scale: speedScale,
        });

        const isInspection =
          sceneOrProg.includes('inspection') ||
          sceneOrProg.includes('level4') ||
          sceneOrProg.includes('template_pcb');

        if (isInspection) {
          await this.sendCommand('/api/v1/action/move_to_pose', {
            name: 'fixture_approach',
            speed_scale: speedScale,
          });
          await this.sendCommand('/api/v1/action/place', {
            pose: 'fixture_place',
            speed_scale: speedScale,
          });
          await this.setIo('vacuum', false);

          const dwellS = this.currentConfig?.dwellS ?? 0.1;
          await new Promise((r) => setTimeout(r, Math.min(2000, Math.max(50, dwellS * 1000))));

          const snap = await this.getSnapshot();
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
          await this.setIo('vacuum', true);
          await this.sendCommand('/api/v1/action/move_to_pose', {
            name: 'fixture_approach',
            speed_scale: speedScale,
          });

          if (!fixturePass) {
            if (this.currentConfig?.ngSorting) {
              await this.sendCommand('/api/v1/action/place', {
                pose: 'ng_bin',
                speed_scale: speedScale,
              });
              await this.setIo('vacuum', false);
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
            });
            await this.setIo('vacuum', false);
            stagesCompleted.pass_bin = true;
          }
        } else {
          // Level 3 / standard PCB transfer
          await this.sendCommand('/api/v1/action/move_to_pose', {
            name: 'fixture_approach',
            speed_scale: speedScale,
          });
          await this.sendCommand('/api/v1/action/place', {
            pose: 'fixture_place',
            speed_scale: speedScale,
          });
          await this.setIo('vacuum', false);
          stagesCompleted.pcb_placed = true;
        }
      }

      const finalSnap = await this.getSnapshot();
      if (finalSnap && onProgress) onProgress(finalSnap);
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
      await this.stop().catch(() => {});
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

      return {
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
    } finally {
      if (this.generation > 0) {
        await this.releaseLease().catch(() => {});
      }
      this.leaseHolder = null;
      this.stopHeartbeat();
    }
  }

  public async stop(): Promise<void> {
    if (this.ws && (this.ws.readyState === WebSocket.OPEN || this.ws.readyState === 1) && this.generation > 0) {
      try {
        await this.sendCommand('/api/v1/motion/stop', {});
      } catch (_) {}
    }
  }

  public async getSnapshot(): Promise<SimSnapshot | null> {
    // 1. Try sandbox state
    try {
      const url = this.resolveApiUrl('api/v1/sandbox/state');
      const res = await fetch(this.toFetchUrl(url));
      if (res.ok) {
        const data = await res.json();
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
        return this.latestSnapshot;
      }
    } catch (_) {}

    // 2. Fallback to GET /api/v1/observation
    try {
      const obsUrl = this.resolveApiUrl('api/v1/observation');
      const obsRes = await fetch(this.toFetchUrl(obsUrl));
      if (obsRes.ok) {
        const data = await obsRes.json();
        if (typeof data.epoch_id === 'number' && Number.isFinite(data.epoch_id)) {
          this.epochId = data.epoch_id;
          this.epochSeen = true;
        }
        const positions =
          data.positions ||
          data.state?.positions ||
          (this.latestSnapshot?.positions ?? [0, 0, 0, 0, 0, 1.5708, 0]);
        let tcp: [number, number, number] = [0, 0, 0];
        if (Array.isArray(data.tcp) && data.tcp.length >= 3) {
          tcp = [data.tcp[0], data.tcp[1], data.tcp[2]];
        } else if (data.tcp && Array.isArray(data.tcp.xyz_m) && data.tcp.xyz_m.length >= 3) {
          tcp = [data.tcp.xyz_m[0], data.tcp.xyz_m[1], data.tcp.xyz_m[2]];
        } else if (data.state?.tcp && Array.isArray(data.state.tcp) && data.state.tcp.length >= 3) {
          tcp = [data.state.tcp[0], data.state.tcp[1], data.state.tcp[2]];
        } else if (this.latestSnapshot?.tcp) {
          tcp = this.latestSnapshot.tcp;
        }

        this.latestSnapshot = {
          seq: (this.latestSnapshot?.seq ?? 0) + 1,
          simTimeS: data.timestamp ?? (this.latestSnapshot?.simTimeS ?? 0),
          positions,
          tcp,
          objects: data.objects ?? (this.latestSnapshot?.objects ?? {}),
          task: data.task ?? (this.latestSnapshot?.task ?? null),
          io: data.io ?? (this.latestSnapshot?.io ?? {}),
          leaseHolder: data.lease_owner ?? data.lease_holder ?? this.leaseHolder,
          leaseBusy: data.lease_busy ?? this.leaseBusy,
        };
        return this.latestSnapshot;
      }
    } catch (_) {}

    return this.latestSnapshot;
  }

  public async getGeomMetas(): Promise<GeomMeta[]> {
    return [];
  }

  public async destroy(): Promise<void> {
    this.stopHeartbeat();
    this.epochSeen = false;
    if (this.ws) {
      try {
        this.ws.close();
      } catch (_) {}
      this.ws = null;
    }
    for (const p of this.pendingLease.values()) p.reject(new Error('ADAPTER_DESTROYED'));
    for (const p of this.pendingCommands.values()) p.reject(new Error('ADAPTER_DESTROYED'));
    for (const p of this.pendingActions.values()) p.reject(new Error('ADAPTER_DESTROYED'));
    this.pendingLease.clear();
    this.pendingCommands.clear();
    this.pendingActions.clear();
    this.connected = false;
  }
}
