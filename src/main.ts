/**
 * reBot Cyclops application controller: wires adapters, viewport, configurator dock,
 * diagnostics, BOM modal, export and armd live mode.
 */

import './styles/main.css';
import type {
  BatchRunResult,
  BundleFile,
  EpisodeRunResult,
  JobRunConfig,
  LevelSpec,
  SandboxTemplateSpec,
  SimAdapter,
  SimSnapshot,
} from './adapters/types.ts';
import { StaticWasmAdapter } from './adapters/StaticWasmAdapter.ts';
import { ArmdLiveAdapter } from './adapters/ArmdLiveAdapter.ts';
import { LEVELS, SANDBOX_TEMPLATES, computeFeasibilityAndBom, evaluateLevelPass } from './engine/levels.ts';
import { buildDeployProfileJson, createJobBundleZip } from './exporter/zipExporter.ts';
import { recordFunnelEvent } from './telemetry/funnel.ts';
import { getLang, onLangChange, pick, t } from './i18n/index.ts';
import { Viewport3D, type KeepoutBox } from './ui/Viewport3D.ts';
import { Header, type AppMode } from './ui/Header.ts';
import { ALL_CONTROLS, buildControls } from './ui/Controls.ts';
import { DiagnosticBanner } from './ui/DiagnosticBanner.ts';
import { BomModal } from './ui/BomModal.ts';
import { PolicyPip } from './ui/PolicyPip.ts';
import { ArmdOverlay } from './ui/ArmdOverlay.ts';
import { el, fmt } from './ui/dom.ts';

type Spec = LevelSpec | SandboxTemplateSpec;

const GHOST_KEYS: Array<keyof JobRunConfig> = ['viaPointZ', 'linearSpeedMps', 'speedScale', 'keepoutActive'];
const PROGRESS_KEY = 'cyclops_progress';
const BATCH_RUNS = 10;

function isLevel(s: Spec): s is LevelSpec {
  return 'index' in s;
}

function loadProgress(): Set<string> {
  try {
    return new Set(JSON.parse(localStorage.getItem(PROGRESS_KEY) || '[]'));
  } catch (_) {
    return new Set();
  }
}

class App {
  private readonly isArmd = new URLSearchParams(window.location.search).get('mode') === 'armd';
  private readonly baseUrl = new URL('./', window.location.href).href;
  private adapter: SimAdapter;
  private runPromise: Promise<void> | null = null;
  private adapterUsed = false;

  private readonly header: Header;
  private viewport!: Viewport3D;
  private readonly stage: HTMLElement;
  private readonly hudLayer: HTMLElement;
  private readonly pip = new PolicyPip();
  private readonly diag = new DiagnosticBanner();
  private readonly bom: BomModal;
  private readonly armd: ArmdOverlay | null = null;
  private readonly missionSlot: HTMLElement;
  private readonly statusSlot: HTMLElement;
  private readonly resultSlot: HTMLElement;
  private readonly dockBar: HTMLElement;
  private readonly paramsPopover: HTMLElement;
  private readonly paramsTitle: HTMLElement;
  private readonly paramsCloseBtn: HTMLButtonElement;
  private readonly paramsBody: HTMLElement;

  private mode: AppMode = 'campaign';
  private spec: Spec = LEVELS[0];
  private config: JobRunConfig = { ...LEVELS[0].initialConfig, programId: LEVELS[0].id };
  private bundle: BundleFile | null = null;
  private keepoutBoxes: KeepoutBox[] = [];
  private result: EpisodeRunResult | null = null;
  private batch: BatchRunResult | null = null;
  private batchProgress = 0;
  private running = false;
  private loading = true;
  private loadError: string | null = null;
  private loadToken = 0;
  /** Tail of the serialized loadSpec chain. */
  private loadChain: Promise<void> = Promise.resolve();
  private lastSnap: SimSnapshot | null = null;
  private passed = loadProgress();
  private commitTimer = 0;
  /** Params popover state survives every renderDock(). */
  private paramsOpen = false;
  private paramsKey = '';
  /** A pointer is held inside the popover (slider drag): defer control rebuilds until release. */
  private paramsPointerDown = false;
  private paramsDirty = false;
  private missionCollapsed = window.matchMedia('(max-width: 767px), (max-height: 500px)').matches;

  constructor(root: HTMLElement) {
    this.adapter = this.isArmd ? new ArmdLiveAdapter() : new StaticWasmAdapter();

    this.header = new Header(this.isArmd, (m) => void this.setMode(m), () => this.viewport?.resetView());
    this.stage = el('div', { class: 'viewport-wrap' });
    this.bom = new BomModal(() => this.exportZip());

    if (this.adapter instanceof ArmdLiveAdapter) {
      this.armd = new ArmdOverlay((snap) => this.applySnapshot(snap));
    }

    // Left column: persistent slots so stateful nodes (diag, armd banner) are never re-parented.
    this.missionSlot = el('div', { class: 'hud-slot' });
    this.statusSlot = el('div', { class: 'hud-slot' });
    this.resultSlot = el('div', { class: 'hud-slot' });
    const leftCol = el('div', { class: 'hud-left' }, [
      this.missionSlot,
      this.armd ? this.armd.root : null,
      this.statusSlot,
      this.diag.root,
      this.resultSlot,
    ]);

    // Params popover: built once; only its body is rebuilt, and never mid-drag.
    this.paramsTitle = el('h3', { class: 'popover-title', id: 'params-popover-title' });
    this.paramsCloseBtn = el('button', { type: 'button', class: 'icon-btn', 'data-testid': 'params-close-btn' }, ['✕']);
    this.paramsCloseBtn.addEventListener('click', () => this.setParamsOpen(false, true));
    this.paramsBody = el('div', { class: 'popover-body' });
    this.paramsPopover = el('section', {
      class: 'glass-card params-popover',
      id: 'params-popover',
      'data-testid': 'params-popover',
      role: 'dialog',
      'aria-labelledby': 'params-popover-title',
      hidden: '',
    }, [el('div', { class: 'popover-head' }, [this.paramsTitle, this.paramsCloseBtn]), this.paramsBody]);
    this.paramsPopover.addEventListener('pointerdown', () => {
      this.paramsPointerDown = true;
    });
    const release = () => {
      if (!this.paramsPointerDown) return;
      this.paramsPointerDown = false;
      if (this.paramsDirty) window.setTimeout(() => this.renderParams(), 0);
    };
    window.addEventListener('pointerup', release);
    window.addEventListener('pointercancel', release);

    const pipWrap = el('div', { class: 'pip-anchor' }, [this.pip.root]);
    this.dockBar = el('nav', { class: 'glass-dock dock-bar' });
    this.hudLayer = el('div', { class: 'hud-layer' }, [
      this.header.root,
      el('div', { class: 'hud-mid' }, [leftCol, pipWrap, this.paramsPopover]),
      el('div', { class: 'hud-bottom' }, [this.dockBar]),
    ]);

    // Close the popover on a press on the 3D canvas (orbit drags start there) or Escape.
    this.stage.addEventListener('pointerdown', () => {
      if (this.paramsOpen) this.setParamsOpen(false, false);
    });
    document.addEventListener('keydown', (e) => {
      if (e.key !== 'Escape' || !this.paramsOpen || this.bom.isOpen()) return;
      if (this.armd && !this.armd.confirmRoot.hidden) return;
      e.preventDefault();
      this.setParamsOpen(false, true);
    });

    root.replaceChildren(this.stage, this.hudLayer, this.bom.root, ...(this.armd ? [this.armd.confirmRoot] : []));

    onLangChange(() => {
      this.header.render();
      this.pip.renderText();
      this.diag.render();
      this.armd?.render();
      if (this.bom.isOpen()) this.bom.render();
      this.renderHud();
      this.renderDock();
      document.title = `reBot Cyclops · ${t('brandSubtitle')}`;
    });
    document.documentElement.lang = getLang() === 'zh' ? 'zh-CN' : 'en';
    document.title = `reBot Cyclops · ${t('brandSubtitle')}`;
  }

  async start(): Promise<void> {
    this.viewport = new Viewport3D(this.stage);
    this.viewport.setBaseUrl(this.baseUrl);
    this.viewport.onPolicyFrame((f) => this.pip.paintFrame(f));
    this.renderHud();
    this.renderDock();
    recordFunnelEvent(this.isArmd ? 'armd_mode_connect' : 'landing_view');
    try {
      await this.adapter.init(this.baseUrl);
    } catch (err) {
      this.loadError = `${t('engineInitFailed')}: ${(err as Error)?.message ?? err}`;
      this.renderDock();
      return;
    }
    this.bindAdapter();
    if (this.armd && this.adapter instanceof ArmdLiveAdapter) await this.armd.attach(this.adapter);
    await this.loadSpec(LEVELS[0]);
  }

  // ------------------------------------------------------------------ loading

  private bindAdapter(): void {
    const adapter = this.adapter;
    adapter.onGeomMetasUpdated?.((metas) => {
      if (adapter !== this.adapter) return;
      this.pushViewportContext();
      this.viewport.rebuildScene(metas);
      void adapter.getSnapshot().then((s) => this.applySnapshot(s));
    });
  }

  /**
   * One worker's MuJoCo WASM heap grows to the 2 GB limit after a few scene loads + batches
   * ("Cannot enlarge memory" -> "Aborted(native code called abort())", re-verified 2026-11-15
   * after disposeSceneHandles() landed), so each scene gets a fresh worker (~200 ms).
   */
  private async recycleStaticAdapter(): Promise<void> {
    if (this.isArmd || !this.adapterUsed) {
      this.adapterUsed = true;
      return;
    }
    const old = this.adapter;
    old.onGeomMetasUpdated?.(null);
    old.setCameraFrameProvider?.(null);
    await old.destroy();
    this.adapter = new StaticWasmAdapter();
    await this.adapter.init(this.baseUrl);
    this.bindAdapter();
  }

  private async setMode(m: AppMode): Promise<void> {
    if (m === this.mode) return;
    this.mode = m;
    this.header.setMode(m);
    await this.loadSpec(m === 'campaign' ? LEVELS[0] : SANDBOX_TEMPLATES[0]);
  }

  /**
   * Serializes scene loads: each call waits for the previous load to settle, and only the
   * most recent request runs to completion (older queued requests are skipped).
   */
  private loadSpec(spec: Spec): Promise<void> {
    const token = ++this.loadToken;
    const next = this.loadChain.then(() => (token === this.loadToken ? this.doLoadSpec(spec, token) : undefined));
    this.loadChain = next.catch(() => {});
    return next;
  }

  private async doLoadSpec(spec: Spec, token: number): Promise<void> {
    if (this.running) await this.stop();
    if (this.runPromise) await this.runPromise.catch(() => {});
    this.spec = spec;
    this.config = { ...spec.initialConfig, programId: spec.id };
    this.result = null;
    this.batch = null;
    this.batchProgress = 0;
    this.loading = true;
    this.loadError = null;
    this.pip.setVisible(spec.id === 'level5_policy');
    this.diag.show(null, spec.id);
    this.renderDock();

    try {
      const absBundleUrl = new URL(spec.bundlePath, this.baseUrl).href;
      const bundle: BundleFile = await fetch(absBundleUrl).then((r) => {
        if (!r.ok) throw new Error(`Failed to load bundle: ${r.statusText}`);
        return r.json();
      });
      bundle.bundle_url = new URL('./', absBundleUrl).href;
      if (token !== this.loadToken) return;

      await this.recycleStaticAdapter();
      if (token !== this.loadToken) return;
      await this.adapter.loadBundle(bundle, 42);
      if (token !== this.loadToken) return;
      this.bundle = bundle;
      this.keepoutBoxes = this.extractKeepouts(bundle);

      const metas = await this.adapter.getGeomMetas();
      this.pushViewportContext();
      this.viewport.rebuildScene(metas);
      await this.adapter.setConfig(this.config);
      this.applySnapshot(await this.adapter.getSnapshot());
      this.viewport.setKeepoutBoxes(this.keepoutBoxes, this.config.keepoutActive);
      await this.refreshGhost();

      if (this.adapter.setCameraFrameProvider) {
        this.adapter.setCameraFrameProvider(
          spec.id === 'level5_policy' ? () => this.viewport.capturePolicyCamFrame() : null
        );
      }
      if (isLevel(spec)) recordFunnelEvent('level_start', { levelId: spec.id, toolId: this.config.toolId });
    } catch (err) {
      if (token === this.loadToken) this.loadError = `${t('loadFailed')}: ${(err as Error)?.message ?? err}`;
    } finally {
      if (token === this.loadToken) {
        this.loading = false;
        this.renderDock();
      }
    }
  }

  private extractKeepouts(bundle: BundleFile): KeepoutBox[] {
    const raw: any[] = bundle.scene_manifest?.keepout_boxes ?? [];
    return raw
      .map((b) => ({ name: String(b.name ?? ''), min: b.min_m ?? b.min, max: b.max_m ?? b.max }))
      .filter((b) => Array.isArray(b.min) && Array.isArray(b.max) && b.min.length === 3 && b.max.length === 3);
  }

  /** Robot / scene / effective tool for the 3D visuals; must precede every rebuildScene(). */
  private pushViewportContext(): void {
    if (!this.viewport) return;
    const s = this.spec;
    this.viewport.setContext({
      robot: this.bundle?.robot ?? ('robot' in s ? s.robot : 'b601dm'),
      sceneId: this.bundle?.scene_id ?? s.id,
      // The worker hot-swaps to config.toolId on setConfig, so that is the tool carried in sim.
      toolId: this.config.toolId,
    });
  }

  private availableTools(): string[] {
    const packs = this.bundle?.tool_packs ? Object.keys(this.bundle.tool_packs) : [];
    if (packs.length > 0) return packs;
    return [this.bundle?.tool_id ?? this.config.toolId];
  }

  // ------------------------------------------------------------------ config

  private onConfigChange(patch: Partial<JobRunConfig>, commit: boolean): void {
    this.config = { ...this.config, ...patch, programId: this.spec.id };
    const keys = Object.keys(patch) as Array<keyof JobRunConfig>;
    if (keys.includes('toolId')) this.pushViewportContext();
    if (!commit) {
      // Slider drag: preview the ghost path without re-rendering the dock
      window.clearTimeout(this.commitTimer);
      this.commitTimer = window.setTimeout(() => void this.syncConfig(keys), 120);
      return;
    }
    window.clearTimeout(this.commitTimer);
    this.invalidateResult();
    void this.syncConfig(keys).then(() => this.renderDock());
    this.renderDock();
  }

  private async syncConfig(keys: Array<keyof JobRunConfig>): Promise<void> {
    await this.adapter.setConfig(this.config);
    if (keys.includes('keepoutActive')) this.viewport.setKeepoutBoxes(this.keepoutBoxes, this.config.keepoutActive);
    if (keys.some((k) => GHOST_KEYS.includes(k))) await this.refreshGhost();
  }

  private async refreshGhost(): Promise<void> {
    if (!this.adapter.getGhostTrajectory) return;
    const points = await this.adapter.getGhostTrajectory(this.config);
    this.viewport.updateGhostTrajectory(points);
  }

  private applyRecommended(): void {
    const s = this.spec;
    const patch: Partial<JobRunConfig> = isLevel(s) ? s.recommendedConfig : { ...s.initialConfig, toolId: s.defaultTool };
    this.onConfigChange({ ...patch }, true);
  }

  private invalidateResult(): void {
    this.result = null;
    this.batch = null;
    this.batchProgress = 0;
    this.diag.show(null, this.spec.id);
  }

  // ------------------------------------------------------------------ runs

  private applySnapshot(snap: SimSnapshot | null): void {
    if (!snap) return;
    this.lastSnap = snap;
    this.viewport.updateSnapshot(snap);
    if (snap.policyDebug) this.pip.setDebug(snap.policyDebug);
    this.renderHud();
  }

  private async runCycle(): Promise<void> {
    if (this.running || this.loading) return;
    this.running = true;
    this.invalidateResult();
    this.renderDock();
    let res: EpisodeRunResult;
    try {
      if (!this.isArmd) await this.adapter.reset(42);
      await this.adapter.setConfig(this.config);
      res = await this.adapter.runCycle((snap) => this.applySnapshot(snap));
      if (isLevel(this.spec)) res = evaluateLevelPass(this.spec, res);
      this.applySnapshot(await this.adapter.getSnapshot());
    } catch (err) {
      res = this.errorResult(err);
    }
    this.running = false;
    this.result = res;
    this.afterResult(this.result);
  }

  private async runBatch(): Promise<void> {
    if (this.running || this.loading || !this.adapter.runBatch) return;
    this.running = true;
    this.invalidateResult();
    this.renderDock();
    try {
      await this.adapter.setConfig(this.config);
      const batch = await this.adapter.runBatch(BATCH_RUNS, (i) => {
        this.batchProgress = i + 1;
        this.renderBatchProgress();
      });
      this.batch = batch;
      this.applySnapshot(await this.adapter.getSnapshot());
      // Strict: the batch passes only if every requested run completed and passed
      const completedAll = batch.results.length === batch.runs;
      const allPassed = completedAll && batch.passed === batch.runs;
      const firstFail = batch.results.find((r) => !r.success);
      const detail = firstFail?.message ? `: ${firstFail.message}` : !completedAll ? ' (aborted early)' : '';
      this.result = {
        ...(batch.results[batch.results.length - 1] ?? this.errorResult(null)),
        cycleTimeS: batch.meanCycleTimeS,
        success: allPassed,
        code: allPassed ? null : (firstFail?.code ?? 'INVALID_COMMAND'),
        message: allPassed ? undefined : `Batch ${batch.passed}/${batch.runs} passed${detail}`,
        collisionOccurred: batch.results.some((r) => r.collisionOccurred),
        torqueHoldOccurred: batch.results.some((r) => r.torqueHoldOccurred),
      };
    } catch (err) {
      this.result = this.errorResult(err);
    }
    this.running = false;
    this.afterResult(this.result);
  }

  private track(p: Promise<void>): void {
    const tracked: Promise<void> = p.finally(() => {
      if (this.runPromise === tracked) this.runPromise = null;
    });
    this.runPromise = tracked;
  }

  private errorResult(err: unknown): EpisodeRunResult {
    return {
      success: false,
      code: null,
      message: err ? String((err as Error)?.message ?? err) : undefined,
      cycleTimeS: 0,
      simTimeS: 0,
      stagesCompleted: {},
      collisionOccurred: false,
      torqueHoldOccurred: false,
      finalIo: {},
    };
  }

  private afterResult(res: EpisodeRunResult): void {
    if (res.code === 'LEASE_BUSY') this.armd?.markLeaseBusy(this.lastSnap?.leaseHolder);
    const s = this.spec;
    const uph = res.cycleTimeS > 0 ? Math.round(3600 / res.cycleTimeS) : 0;
    if (isLevel(s)) {
      if (res.success) {
        this.passed.add(s.id);
        try {
          localStorage.setItem(PROGRESS_KEY, JSON.stringify([...this.passed]));
        } catch (_) {
          // storage unavailable
        }
        recordFunnelEvent('level_pass', { levelId: s.id, estimatedUph: uph, toolId: this.config.toolId });
      } else {
        recordFunnelEvent('level_fail', { levelId: s.id, failureCode: res.code ?? undefined, toolId: this.config.toolId });
      }
    } else {
      recordFunnelEvent('sandbox_complete', {
        levelId: s.id,
        estimatedUph: uph,
        toolId: this.config.toolId,
        metadata: this.batch ? { runs: this.batch.runs, passed: this.batch.passed } : { runs: 1 },
      });
    }
    this.diag.show(res, s.id);
    this.renderDock();
  }

  private async stop(): Promise<void> {
    await this.adapter.stop().catch(() => {});
  }

  private async reset(): Promise<void> {
    if (this.running) await this.stop();
    if (this.runPromise) await this.runPromise.catch(() => {});
    if (!this.isArmd) {
      await this.adapter.reset(42);
      this.applySnapshot(await this.adapter.getSnapshot());
    }
    this.invalidateResult();
    this.renderDock();
  }

  /** BOM/export are available after a passing campaign run, or any completed sandbox run. */
  private reportReady(): boolean {
    if (!this.result || this.running) return false;
    return isLevel(this.spec) ? this.result.success : true;
  }

  private summary() {
    return computeFeasibilityAndBom(this.config, this.result!, this.spec);
  }

  private openBom(): void {
    if (!this.reportReady()) return;
    this.bom.open(this.summary());
    recordFunnelEvent('bom_open', { levelId: this.spec.id, toolId: this.config.toolId });
  }

  private exportZip(): void {
    if (!this.reportReady() || !this.result) return;
    const profile = buildDeployProfileJson(this.config, this.spec, this.result, this.bundle ?? undefined);
    const zip = createJobBundleZip(profile, this.summary());
    const blob = new Blob([zip.slice()], { type: 'application/zip' });
    const url = URL.createObjectURL(blob);
    const a = el('a', { href: url, download: `rebot_cyclops_${profile.scene_id}_bundle.zip` });
    document.body.append(a);
    a.click();
    a.remove();
    setTimeout(() => URL.revokeObjectURL(url), 1000);
    recordFunnelEvent('bundle_export', { levelId: this.spec.id, toolId: this.config.toolId });
  }

  // ------------------------------------------------------------------ render

  private setParamsOpen(open: boolean, returnFocus: boolean): void {
    if (open === this.paramsOpen) return;
    this.paramsOpen = open;
    this.paramsPointerDown = false;
    this.paramsPopover.hidden = !open;
    const toggle = this.dockBar.querySelector<HTMLButtonElement>('[data-testid="params-toggle-btn"]');
    toggle?.setAttribute('aria-expanded', String(open));
    toggle?.classList.toggle('is-open', open);
    if (open) {
      this.renderParams(true);
      this.paramsPopover.querySelector<HTMLElement>('input:not(:disabled), button:not(:disabled)')?.focus({ preventScroll: true });
    } else if (returnFocus) {
      toggle?.focus({ preventScroll: true });
    }
  }

  /**
   * Rebuilds the controls inside the popover only when their inputs changed, never while a
   * pointer is held inside it (slider drag), and restores focus / scroll afterwards.
   */
  private renderParams(force = false): void {
    const s = this.spec;
    const controls = isLevel(s) ? s.controls : ALL_CONTROLS;
    const tools = this.availableTools();
    const disabled = this.running || this.loading;
    const key = JSON.stringify([s.id, this.config, controls, tools, disabled, getLang()]);
    if (!force && key === this.paramsKey) return;
    if (this.paramsPointerDown) {
      this.paramsDirty = true;
      return;
    }
    this.paramsDirty = false;
    this.paramsKey = key;
    const active = document.activeElement as HTMLElement | null;
    const focusId = active && this.paramsBody.contains(active) ? active.getAttribute('data-testid') : null;
    const scrollTop = this.paramsBody.scrollTop;
    this.paramsTitle.textContent = t('parameters');
    this.paramsCloseBtn.setAttribute('aria-label', t('paramsClose'));
    this.paramsCloseBtn.title = t('paramsClose');
    this.paramsBody.replaceChildren(
      buildControls({ config: this.config, controls, availableTools: tools, disabled, onChange: (patch, commit) => this.onConfigChange(patch, commit) })
    );
    this.paramsBody.scrollTop = scrollTop;
    if (focusId) this.paramsBody.querySelector<HTMLElement>(`[data-testid="${focusId}"]`)?.focus({ preventScroll: true });
  }

  private renderHud(): void {
    const s = this.lastSnap;
    const tcp = s?.tcp ?? [0, 0, 0];
    const stages = s?.task?.stages ?? {};
    const done = Object.keys(stages).filter((k) => stages[k]);
    const stage = s?.task?.current_stage ?? (this.running ? done[done.length - 1] : null) ?? t('hudIdle');
    const pill = (label: string, value: string, cls = '') =>
      el('div', { class: `glass-pill tele ${cls}` }, [el('span', { class: 'tele-label' }, [label]), el('span', { class: 'tele-value mono' }, [value])]);
    const r = this.result;
    const slot = this.header.telemetrySlot;
    slot.setAttribute('aria-label', t('hudAria'));
    slot.replaceChildren(
      pill(t('hudTcp'), `${fmt(tcp[0], 3)}, ${fmt(tcp[1], 3)}, ${fmt(tcp[2], 3)}`, 'tele-tcp'),
      pill(t('hudSimTime'), `${fmt(s?.simTimeS ?? 0, 2)} s`),
      pill(t('hudStage'), stage, 'tele-stage'),
      ...(r && r.cycleTimeS > 0 ? [pill(t('hudCycleUph'), `${fmt(r.cycleTimeS, 2)} s · ${Math.round(3600 / r.cycleTimeS)}`)] : [])
    );
  }

  private renderBatchProgress(): void {
    const node = this.resultSlot.querySelector('.batch-progress-value');
    if (node) node.textContent = `${this.batchProgress}/${BATCH_RUNS}`;
    const bar = this.resultSlot.querySelector<HTMLElement>('.batch-bar-fill');
    if (bar) bar.style.width = `${(this.batchProgress / BATCH_RUNS) * 100}%`;
  }

  private renderNav(): void {
    const s = this.spec;
    if (this.mode === 'campaign') {
      this.header.navSlot.replaceChildren(
        el('div', { class: 'glass-pill seg level-pills', role: 'group', 'aria-label': t('levelsAria') }, LEVELS.map((lv) => {
          const b = el('button', {
            type: 'button',
            class: `seg-btn step ${lv.id === s.id ? 'is-active' : ''} ${this.passed.has(lv.id) ? 'is-passed' : ''}`,
            'data-testid': `level-step-${lv.index}`,
            'aria-current': String(lv.id === s.id),
            title: pick(lv.titleZh, lv.titleEn),
          }, [`L${lv.index}`]);
          b.addEventListener('click', () => {
            if (lv.id !== this.spec.id) void this.loadSpec(lv);
          });
          return b;
        }))
      );
    } else {
      this.header.navSlot.replaceChildren(
        el('div', { class: 'glass-pill seg template-pills', role: 'group', 'aria-label': t('templates') }, SANDBOX_TEMPLATES.map((tp) => {
          const b = el('button', {
            type: 'button',
            class: `seg-btn template-card ${tp.id === s.id ? 'is-active' : ''}`,
            'data-testid': `template-card-${tp.id}`,
            'aria-pressed': String(tp.id === s.id),
            title: pick(tp.nameZh, tp.nameEn),
          }, [
            el('span', { class: 'template-name' }, [pick(tp.nameZh, tp.nameEn)]),
            el('span', { class: 'template-robot mono' }, [tp.robot === 'so-arm101' ? 'SO-101' : 'B601']),
          ]);
          b.addEventListener('click', () => {
            if (tp.id !== this.spec.id) void this.loadSpec(tp);
          });
          return b;
        }))
      );
    }
  }

  private renderMission(): void {
    const s = this.spec;
    const kicker = isLevel(s) ? `LEVEL ${s.index} / ${LEVELS.length}` : s.robot === 'so-arm101' ? 'SO-ARM101' : 'reBot B601-DM';
    const title = isLevel(s) ? pick(s.titleZh, s.titleEn) : pick(s.nameZh, s.nameEn);
    const toggle = el('button', {
      type: 'button',
      class: 'icon-btn mission-toggle',
      'data-testid': 'mission-toggle-btn',
      'aria-expanded': String(!this.missionCollapsed),
      'aria-label': this.missionCollapsed ? t('missionExpand') : t('missionCollapse'),
      title: this.missionCollapsed ? t('missionExpand') : t('missionCollapse'),
    }, [this.missionCollapsed ? '▾' : '▴']);
    const flip = () => {
      this.missionCollapsed = !this.missionCollapsed;
      this.renderMission();
      this.missionSlot.querySelector<HTMLElement>('.mission-toggle')?.focus({ preventScroll: true });
    };
    toggle.addEventListener('click', flip);

    if (this.missionCollapsed) {
      const chip = el('div', { class: 'glass-pill mission-chip' }, [
        el('span', { class: 'mission-chip-kicker mono' }, [isLevel(s) ? `L${s.index}` : t('mission')]),
        el('span', { class: 'mission-chip-title' }, [title]),
        toggle,
      ]);
      this.missionSlot.replaceChildren(chip);
      return;
    }
    const body: HTMLElement[] = isLevel(s)
      ? [
          el('p', { class: 'mission-sub' }, [pick(s.subtitleZh, s.subtitleEn)]),
          el('div', { class: 'mission-label' }, [t('scenario')]),
          el('p', { class: 'mission-body' }, [pick(s.industrialScenarioZh, s.industrialScenarioEn)]),
        ]
      : [el('p', { class: 'mission-body' }, [pick(s.descriptionZh, s.descriptionEn)])];
    this.missionSlot.replaceChildren(
      el('section', { class: 'glass-card mission' }, [
        el('div', { class: 'mission-head' }, [
          el('div', { class: 'mission-kicker mono' }, [el('span', { class: 'brand-dot', 'aria-hidden': 'true' }), kicker]),
          toggle,
        ]),
        el('h2', { class: 'mission-title' }, [title]),
        ...body,
      ])
    );
  }

  private renderDock(): void {
    const active = document.activeElement as HTMLElement | null;
    const focusId = active && this.hudLayer.contains(active) && !this.paramsBody.contains(active) ? active.getAttribute('data-testid') : null;

    const s = this.spec;
    const busy = this.running || this.loading;

    this.renderNav();
    this.renderMission();

    // Loading / load error
    this.statusSlot.replaceChildren(
      ...(this.loading ? [el('div', { class: 'glass-pill notice' }, [el('span', { class: 'spinner', 'aria-hidden': 'true' }), t('loading')])] : []),
      ...(this.loadError ? [el('div', { class: 'glass-card notice-fail', role: 'alert' }, [this.loadError])] : [])
    );

    // Pass card / KPI card, batch card
    const results: HTMLElement[] = [];
    let nextOffered = false;
    if (this.result && this.result.success && !this.running) {
      const sum = this.summary();
      const safetyCls = sum.safetyMargin === 'Pass' ? 'kpi-pass' : sum.safetyMargin === 'Warn' ? 'kpi-warn' : 'kpi-fail';
      const card = el('section', { class: 'glass-card pass-card', 'data-testid': 'pass-card' }, [
        el('div', { class: 'pass-row' }, [
          el('span', { class: 'badge badge-pass mono' }, ['PASS']),
          el('span', { class: 'pass-title' }, [isLevel(s) ? t('levelPassed') : t('passTitle')]),
        ]),
        el('div', { class: 'kpi-strip' }, [
          el('div', { class: 'kpi' }, [el('span', { class: 'kpi-label' }, [t('kpiCycle')]), el('span', { class: 'kpi-value mono' }, [fmt(sum.cycleTimeS)])]),
          el('div', { class: 'kpi' }, [el('span', { class: 'kpi-label' }, [t('kpiUph')]), el('span', { class: 'kpi-value mono' }, [String(sum.uph)])]),
          el('div', { class: `kpi ${safetyCls}` }, [el('span', { class: 'kpi-label' }, [t('kpiSafety')]), el('span', { class: 'kpi-value mono' }, [sum.safetyMargin.toUpperCase()])]),
        ]),
      ]);
      if (isLevel(s)) {
        const next = LEVELS.find((l) => l.index === s.index + 1);
        if (next) {
          nextOffered = true;
          const nb = el('button', { type: 'button', class: 'glass-btn btn-primary btn-block', 'data-testid': 'next-level-btn' }, [`${t('nextLevel')} → L${next.index}`]);
          nb.addEventListener('click', () => void this.loadSpec(next));
          card.append(nb);
        } else {
          card.append(el('p', { class: 'pass-note' }, [t('allLevelsPassed')]));
        }
      }
      results.push(card);
    }
    if (!isLevel(s) && (this.batch || this.running)) {
      const b = this.batch;
      const n = b ? b.runs : this.batchProgress;
      results.push(
        el('section', { class: 'glass-card batch', 'data-testid': 'batch-card' }, [
          el('div', { class: 'batch-head' }, [
            el('span', { class: 'card-title' }, [b ? t('batchSummary') : t('batchProgress')]),
            el('span', { class: 'batch-progress-value mono' }, [`${n}/${BATCH_RUNS}`]),
          ]),
          el('div', { class: 'batch-bar' }, [el('div', { class: 'batch-bar-fill', style: `width:${(n / BATCH_RUNS) * 100}%` })]),
          b
            ? el('div', { class: 'kpi-strip' }, [
                el('div', { class: 'kpi' }, [el('span', { class: 'kpi-label' }, [t('batchPassed')]), el('span', { class: 'kpi-value mono' }, [`${b.passed}/${b.runs}`])]),
                el('div', { class: 'kpi' }, [el('span', { class: 'kpi-label' }, [t('batchMeanCycle')]), el('span', { class: 'kpi-value mono' }, [`${fmt(b.meanCycleTimeS)} s`])]),
                el('div', { class: 'kpi' }, [el('span', { class: 'kpi-label' }, [t('batchUph')]), el('span', { class: 'kpi-value mono' }, [String(b.uph)])]),
                el('div', { class: `kpi ${b.safetyMargin === 'Pass' ? 'kpi-pass' : b.safetyMargin === 'Warn' ? 'kpi-warn' : 'kpi-fail'}` }, [
                  el('span', { class: 'kpi-label' }, [t('kpiSafety')]),
                  el('span', { class: 'kpi-value mono' }, [b.safetyMargin.toUpperCase()]),
                ]),
              ])
            : null,
        ])
      );
    }
    this.resultSlot.replaceChildren(...results);

    // Bottom dock
    const btn = (testid: string, icon: string, label: string, cls: string, onClick: () => void, disabled: boolean, hidden = false) => {
      const b = el('button', { type: 'button', class: `glass-btn ${cls}`, 'data-testid': testid, 'aria-label': label, title: label }, [
        el('span', { class: 'ico', 'aria-hidden': 'true' }, [icon]),
        el('span', { class: 'lbl' }, [label]),
      ]);
      b.disabled = disabled;
      b.hidden = hidden;
      b.addEventListener('click', onClick);
      return b;
    };
    const ready = this.reportReady();
    const runLabel = this.running ? t('running') : nextOffered ? t('runAgain') : t('runCycle');
    const toolKey = ({ default: 'toolDefault', wide_cup_gripper: 'toolWide', suction: 'toolSuction', screwdriver: 'toolScrewdriver' } as const)[
      this.config.toolId as 'default'
    ];
    const paramsBtn = btn('params-toggle-btn', '⚙', t('paramsToggle'), `btn-params ${this.paramsOpen ? 'is-open' : ''}`, () => this.setParamsOpen(!this.paramsOpen, false), false);
    paramsBtn.setAttribute('aria-expanded', String(this.paramsOpen));
    paramsBtn.setAttribute('aria-controls', 'params-popover');
    paramsBtn.append(
      el('span', { class: 'params-badge mono' }, [`${toolKey ? t(toolKey) : this.config.toolId} · ${fmt(this.config.speedScale ?? 0.3, 2)}×`])
    );
    this.dockBar.setAttribute('aria-label', t('dockAria'));
    this.dockBar.replaceChildren(
      btn('run-cycle-btn', this.running ? '◌' : '▶', runLabel, nextOffered ? 'btn-run' : 'btn-primary btn-run', () => this.track(this.runCycle()), busy || !!this.loadError),
      btn('stop-btn', '■', t('stop'), 'btn-danger-ghost btn-icon-sm', () => void this.stop(), !this.running),
      btn('reset-btn', '↺', t('reset'), 'btn-icon-sm', () => void this.reset(), this.loading),
      btn('apply-recommended-btn', '⚡', t('applyRecommended'), 'btn-apply', () => this.applyRecommended(), busy),
      paramsBtn,
      btn('run-batch-btn', '⧉', t('runBatch'), 'btn-batch', () => this.track(this.runBatch()), busy || !!this.loadError || !this.adapter.runBatch, isLevel(s)),
      btn('open-bom-btn', '¥', t('openBom'), 'btn-report', () => this.openBom(), !ready, !ready),
      btn('export-zip-btn', '⇩', t('exportZip'), 'btn-report btn-accent', () => this.exportZip(), !ready, !ready)
    );

    this.renderParams();
    this.renderHud();

    // Restore focus if the focused HUD control was replaced by this render
    if (focusId && active && !active.isConnected) {
      const target = this.hudLayer.querySelector<HTMLElement>(`[data-testid="${focusId}"]`);
      if (target && !(target as HTMLButtonElement).disabled && !target.hidden) target.focus({ preventScroll: true });
    }
  }
}

const root = document.getElementById('app');
if (root) {
  const app = new App(root);
  void app.start();
}
