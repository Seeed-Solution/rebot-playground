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
  private readonly pipWrap: HTMLElement;
  private readonly hud: HTMLElement;
  private readonly pip = new PolicyPip();
  private readonly diag = new DiagnosticBanner();
  private readonly bom: BomModal;
  private readonly armd: ArmdOverlay | null = null;
  private readonly dock: HTMLElement;
  private readonly drawerToggle: HTMLButtonElement;
  private readonly layout: HTMLElement;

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
  private drawerExpanded = false;

  constructor(root: HTMLElement) {
    this.adapter = this.isArmd ? new ArmdLiveAdapter() : new StaticWasmAdapter();

    this.header = new Header(this.isArmd, (m) => void this.setMode(m));
    const stage = el('section', { class: 'stage' });
    this.hud = el('div', { class: 'hud' });
    const pipWrap = el('div', { class: 'pip-anchor' }, [this.pip.root]);
    this.dock = el('div', { class: 'dock-scroll' });
    this.drawerToggle = el('button', { class: 'drawer-toggle', 'data-testid': 'mobile-drawer-toggle', type: 'button', 'aria-expanded': 'false' }, [
      el('span', { class: 'drawer-grip', 'aria-hidden': 'true' }),
    ]);
    this.drawerToggle.addEventListener('click', () => this.toggleDrawer());
    const aside = el('aside', { class: 'dock' }, [this.drawerToggle, this.dock]);
    this.layout = el('main', { class: 'layout' }, [stage, aside]);
    this.bom = new BomModal(() => this.exportZip());

    if (this.adapter instanceof ArmdLiveAdapter) {
      this.armd = new ArmdOverlay((snap) => this.applySnapshot(snap));
    }

    root.replaceChildren(this.header.root, this.layout, this.bom.root, ...(this.armd ? [this.armd.confirmRoot] : []));
    this.stage = stage;
    this.pipWrap = pipWrap;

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
    this.stage.append(this.hud, this.pipWrap);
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

  private availableTools(): string[] {
    const packs = this.bundle?.tool_packs ? Object.keys(this.bundle.tool_packs) : [];
    if (packs.length > 0) return packs;
    return [this.bundle?.tool_id ?? this.config.toolId];
  }

  // ------------------------------------------------------------------ config

  private onConfigChange(patch: Partial<JobRunConfig>, commit: boolean): void {
    this.config = { ...this.config, ...patch, programId: this.spec.id };
    const keys = Object.keys(patch) as Array<keyof JobRunConfig>;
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

  private toggleDrawer(): void {
    this.drawerExpanded = !this.drawerExpanded;
    this.layout.classList.toggle('drawer-expanded', this.drawerExpanded);
    this.drawerToggle.setAttribute('aria-expanded', String(this.drawerExpanded));
  }

  // ------------------------------------------------------------------ render

  private renderHud(): void {
    const s = this.lastSnap;
    const tcp = s?.tcp ?? [0, 0, 0];
    const stages = s?.task?.stages ?? {};
    const done = Object.keys(stages).filter((k) => stages[k]);
    const stage = s?.task?.current_stage ?? (this.running ? done[done.length - 1] : null) ?? t('hudIdle');
    const pill = (label: string, value: string) =>
      el('div', { class: 'hud-pill' }, [el('span', { class: 'hud-label' }, [label]), el('span', { class: 'hud-value mono' }, [value])]);
    this.hud.replaceChildren(
      pill(t('hudTcp'), `${fmt(tcp[0], 3)}, ${fmt(tcp[1], 3)}, ${fmt(tcp[2], 3)} m`),
      pill(t('hudSimTime'), `${fmt(s?.simTimeS ?? 0, 2)} s`),
      pill(t('hudStage'), stage),
      ...(this.result && this.result.cycleTimeS > 0 ? [pill(t('kpiCycle'), fmt(this.result.cycleTimeS, 2))] : [])
    );
  }

  private renderBatchProgress(): void {
    const node = this.dock.querySelector('.batch-progress-value');
    if (node) node.textContent = `${this.batchProgress}/${BATCH_RUNS}`;
    const bar = this.dock.querySelector<HTMLElement>('.batch-bar-fill');
    if (bar) bar.style.width = `${(this.batchProgress / BATCH_RUNS) * 100}%`;
  }

  private renderDock(): void {
    const scrollTop = this.dock.scrollTop;
    const s = this.spec;
    const busy = this.running || this.loading;
    const nodes: Array<HTMLElement | null> = [];

    if (this.mode === 'campaign') {
      nodes.push(
        el('nav', { class: 'steps', 'aria-label': t('modeCampaign') }, LEVELS.map((lv) => {
          const b = el('button', {
            type: 'button',
            class: `step ${lv.id === s.id ? 'is-active' : ''} ${this.passed.has(lv.id) ? 'is-passed' : ''}`,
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
      nodes.push(
        el('div', { class: 'templates' }, [
          el('h3', { class: 'card-title' }, [t('templates')]),
          el('div', { class: 'template-grid' }, SANDBOX_TEMPLATES.map((tp) => {
            const b = el('button', {
              type: 'button',
              class: `template-card ${tp.id === s.id ? 'is-active' : ''}`,
              'data-testid': `template-card-${tp.id}`,
              'aria-pressed': String(tp.id === s.id),
            }, [
              el('span', { class: 'template-name' }, [pick(tp.nameZh, tp.nameEn)]),
              el('span', { class: 'template-robot mono' }, [tp.robot === 'so-arm101' ? 'SO-ARM101' : 'B601-DM']),
            ]);
            b.addEventListener('click', () => {
              if (tp.id !== this.spec.id) void this.loadSpec(tp);
            });
            return b;
          })),
        ])
      );
    }

    // Scenario card
    if (isLevel(s)) {
      nodes.push(
        el('section', { class: 'card scenario' }, [
          el('div', { class: 'scenario-kicker mono' }, [`LEVEL ${s.index} / ${LEVELS.length}`]),
          el('h2', { class: 'scenario-title' }, [pick(s.titleZh, s.titleEn)]),
          el('p', { class: 'scenario-sub' }, [pick(s.subtitleZh, s.subtitleEn)]),
          el('div', { class: 'scenario-label' }, [t('scenario')]),
          el('p', { class: 'scenario-body' }, [pick(s.industrialScenarioZh, s.industrialScenarioEn)]),
        ])
      );
    } else {
      nodes.push(
        el('section', { class: 'card scenario' }, [
          el('div', { class: 'scenario-kicker mono' }, [s.robot === 'so-arm101' ? 'SO-ARM101' : 'reBot B601-DM']),
          el('h2', { class: 'scenario-title' }, [pick(s.nameZh, s.nameEn)]),
          el('p', { class: 'scenario-body' }, [pick(s.descriptionZh, s.descriptionEn)]),
        ])
      );
    }

    if (this.armd) nodes.push(this.armd.root);
    if (this.loading) nodes.push(el('div', { class: 'notice' }, [t('loading')]));
    if (this.loadError) nodes.push(el('div', { class: 'notice notice-fail', role: 'alert' }, [this.loadError]));
    nodes.push(this.diag.root);

    // Results
    if (this.result && this.result.success && !this.running) {
      const sum = this.summary();
      const safetyCls = sum.safetyMargin === 'Pass' ? 'kpi-pass' : sum.safetyMargin === 'Warn' ? 'kpi-warn' : 'kpi-fail';
      const strip = el('section', { class: 'kpi-strip' }, [
        el('div', { class: 'kpi' }, [el('span', { class: 'kpi-label' }, [t('kpiCycle')]), el('span', { class: 'kpi-value mono' }, [fmt(sum.cycleTimeS)])]),
        el('div', { class: 'kpi' }, [el('span', { class: 'kpi-label' }, [t('kpiUph')]), el('span', { class: 'kpi-value mono' }, [String(sum.uph)])]),
        el('div', { class: `kpi ${safetyCls}` }, [el('span', { class: 'kpi-label' }, [t('kpiSafety')]), el('span', { class: 'kpi-value mono' }, [sum.safetyMargin.toUpperCase()])]),
      ]);
      nodes.push(strip);
      if (isLevel(s)) {
        const next = LEVELS.find((l) => l.index === s.index + 1);
        const row = el('div', { class: 'pass-row' }, [el('span', { class: 'badge badge-pass mono' }, ['PASS']), el('span', {}, [t('levelPassed')])]);
        if (next) {
          const nb = el('button', { type: 'button', class: 'btn btn-sm' }, [`${t('nextLevel')} → L${next.index}`]);
          nb.addEventListener('click', () => void this.loadSpec(next));
          row.append(nb);
        }
        nodes.push(row);
      }
    }

    // Batch panel (sandbox)
    if (!isLevel(s)) {
      const b = this.batch;
      const batchCard = el('section', { class: 'card batch' }, [
          el('div', { class: 'batch-head' }, [
            el('span', { class: 'ctl-label' }, [t('batchProgress')]),
            el('span', { class: 'batch-progress-value mono' }, [`${b ? b.runs : this.batchProgress}/${BATCH_RUNS}`]),
          ]),
          el('div', { class: 'batch-bar' }, [el('div', { class: 'batch-bar-fill', style: `width:${((b ? b.runs : this.batchProgress) / BATCH_RUNS) * 100}%` })]),
          b
            ? el('div', { class: 'batch-stats' }, [
                el('div', { class: 'kpi' }, [el('span', { class: 'kpi-label' }, [t('batchPassed')]), el('span', { class: 'kpi-value mono' }, [`${b.passed}/${b.runs}`])]),
                el('div', { class: 'kpi' }, [el('span', { class: 'kpi-label' }, [t('batchMeanCycle')]), el('span', { class: 'kpi-value mono' }, [`${fmt(b.meanCycleTimeS)} s`])]),
                el('div', { class: 'kpi' }, [el('span', { class: 'kpi-label' }, [t('batchUph')]), el('span', { class: 'kpi-value mono' }, [String(b.uph)])]),
                el('div', { class: `kpi ${b.safetyMargin === 'Pass' ? 'kpi-pass' : b.safetyMargin === 'Warn' ? 'kpi-warn' : 'kpi-fail'}` }, [
                  el('span', { class: 'kpi-label' }, [t('kpiSafety')]),
                  el('span', { class: 'kpi-value mono' }, [b.safetyMargin.toUpperCase()]),
                ]),
              ])
            : null,
      ]);
      batchCard.hidden = !(b || this.running);
      nodes.push(batchCard);
    }

    nodes.push(
      buildControls({
        config: this.config,
        controls: isLevel(s) ? s.controls : ALL_CONTROLS,
        availableTools: this.availableTools(),
        disabled: busy,
        onChange: (patch, commit) => this.onConfigChange(patch, commit),
      })
    );

    // Actions
    const btn = (testid: string, label: string, cls: string, onClick: () => void, disabled: boolean, hidden = false) => {
      const b = el('button', { type: 'button', class: `btn ${cls}`, 'data-testid': testid }, [label]);
      b.disabled = disabled;
      b.hidden = hidden;
      b.addEventListener('click', onClick);
      return b;
    };
    const ready = this.reportReady();
    nodes.push(
      el('section', { class: 'actions' }, [
        el('div', { class: 'action-row' }, [
          btn('apply-recommended-btn', t('applyRecommended'), 'btn-ghost', () => this.applyRecommended(), busy),
        ]),
        el('div', { class: 'action-row' }, [
          btn('run-cycle-btn', this.running ? t('running') : t('runCycle'), 'btn-primary', () => this.track(this.runCycle()), busy || !!this.loadError),
          btn('stop-btn', t('stop'), 'btn-danger-ghost', () => void this.stop(), !this.running),
          btn('reset-btn', t('reset'), 'btn-ghost', () => void this.reset(), this.loading),
        ]),
        el('div', { class: 'action-row' }, [
          btn('run-batch-btn', t('runBatch'), '', () => this.track(this.runBatch()), busy || !!this.loadError || !this.adapter.runBatch, isLevel(s)),
        ]),
        el('div', { class: 'action-row' }, [
          btn('open-bom-btn', t('openBom'), '', () => this.openBom(), !ready),
          btn('export-zip-btn', t('exportZip'), 'btn-accent', () => this.exportZip(), !ready),
        ]),
      ])
    );

    this.dock.replaceChildren(...nodes.filter((n): n is HTMLElement => n !== null));
    this.dock.scrollTop = scrollTop;
    this.renderHud();
  }
}

const root = document.getElementById('app');
if (root) {
  const app = new App(root);
  void app.start();
}
