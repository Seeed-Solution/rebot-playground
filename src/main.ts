/**
 * reBot Cyclops application controller: wires adapters, viewport, configurator dock,
 * diagnostics, BOM modal, export and armd live mode.
 */

import './styles/main.css';
import type {
  BatchRunResult,
  BundleFile,
  CustomSandboxAssetV1,
  EpisodeRunResult,
  JobRunConfig,
  LevelControls,
  LevelSpec,
  LoadoutSlotId,
  SandboxBlock as BaseSandboxBlock,
  SandboxSceneSpec,
  SandboxTemplateId,
  SandboxTemplateSpec,
  SimAdapter,
  SimSnapshot,
} from './adapters/types.ts';
import { StaticWasmAdapter } from './adapters/StaticWasmAdapter.ts';
import { ArmdLiveAdapter, type ArmdPoseBinding } from './adapters/ArmdLiveAdapter.ts';
import {
  BridgeRpcError,
  SANDBOX_BRIDGE_PROTOCOL,
  installSandboxBridge,
  type InstalledSandboxBridge,
  type SandboxArtifactExport,
  type SandboxStateSnapshot,
} from './adapters/sandboxBridge.ts';
import {
  PageBridgeTargetError,
  buildLocalLaunchFallbackUrl,
  type PageBridgeStatus,
} from './adapters/pageBridgeClient.ts';
import {
  ALL_LEVELS,
  LEVELS,
  SANDBOX_TEMPLATES,
  computeFeasibilityAndBom,
  evaluateL7FaultTriage,
  evaluateL7PosePreflight,
  evaluateLevelPass,
  getTemplate,
  inferFaultSlots,
  isLiveArmMotionBlockedForLevel,
  resolveVisionPipeline,
  type ExtendedLevelSpec,
  type L7RehearsalChecklistState,
} from './engine/levels.ts';
import {
  blocksToJobConfigPatch,
  computeSandboxDynamicTrajectory,
  computeSandboxGhostTrajectory,
  defaultBlocksForTemplate,
  defaultSandboxSceneForTemplate,
  getSandboxBlockLabel,
  getTemplateSandboxCapabilities,
  isSandboxTemplateId,
  normalizeSandboxSceneForTemplate,
  syncBlocksFromSlotPatch,
  validateSandboxPatch,
  type SandboxBaseControlPoints,
  type SandboxBlock,
} from './engine/sandboxSpec.ts';
import {
  createSandboxStore,
  type SandboxProjectCustomPackMeta,
  type SandboxProjectRecord,
  type SaveSandboxProjectInput,
} from './storage/sandboxStore.ts';
import { ensureFailureVisual } from './engine/failureCatalog.ts';
import {
  buildDeployProfileJson,
  createJobBundleZip,
  generateSandboxPythonScript,
} from './exporter/zipExporter.ts';
import {
  buildArmdWasmBundle,
  cloneCustomSandboxAsset,
  computeEffectiveKeepoutBoxes,
  fetchAndConvertArmdSceneAsset,
  getArmdBundlePayload,
  normalizeArmdHttpUrl,
  validateCustomSandboxAsset,
} from './engine/realArmDeploy.ts';
import { recordFunnelEvent } from './telemetry/funnel.ts';
import { getLang, onLangChange, pick, t } from './i18n/index.ts';
import { Viewport3D, type KeepoutBox } from './ui/Viewport3D.ts';
import { Header, type AppMode } from './ui/Header.ts';
import { ALL_CONTROLS, buildSlotControls, resolveCompatibleBundleTools, resolveToolDisplayLabel } from './ui/Controls.ts';
import { LoadoutDeck, SLOT_IDS, isActPolicyScene, slotTitle } from './ui/LoadoutDeck.ts';
import { visionBadge } from './ui/VisionPanel.ts';
import { buildSandboxWorkbench, type SandboxWorkbenchTab } from './ui/SandboxWorkbench.ts';
import { buildSandboxSceneBar } from './ui/SandboxSceneBar.ts';
import { DiagnosticBanner } from './ui/DiagnosticBanner.ts';
import { BomModal } from './ui/BomModal.ts';
import { PolicyPip } from './ui/PolicyPip.ts';
import { ArmdOverlay } from './ui/ArmdOverlay.ts';
import { openCustomAssetImportModal, openRealArmWizardModal } from './ui/RealArmWizardModal.ts';
import { OnboardingTour } from './ui/OnboardingTour.ts';
import { el, fmt } from './ui/dom.ts';
import {
  SCENE_PREVIEWS,
  computePreviewDynamicTrajectory,
  computePreviewGhostTrajectory,
  getScenePreviewSnapshot,
} from './engine/scenePreviews.ts';

type Spec = LevelSpec | SandboxTemplateSpec;

const GHOST_KEYS: Array<keyof JobRunConfig> = [
  'viaPointZ',
  'linearSpeedMps',
  'speedScale',
  'keepoutActive',
  'collisionGuard',
  'dwellS',
  'ngSorting',
  'sandboxWorkflow',
  'sandboxScene',
  'sandboxBlocks',
  'pathMode',
  'actReplanEvery',
  'actEnsembleK',
];
const PROGRESS_KEY = 'cyclops_progress';
const BATCH_RUNS = 10;
const BUNDLE_ASSET_VERSION = '8';
const CAMPAIGN_LEVELS = ALL_LEVELS.filter((l) => l.id !== 'level7_safety');

function isLevel(s: Spec): s is LevelSpec {
  return 'index' in s;
}

function getSandboxBasePoints(templateId: SandboxTemplateId): SandboxBaseControlPoints {
  switch (templateId) {
    case 'template_coffee':
      return { pick: [0.27, -0.1, 0.052], place: [0.255, -0.14, 0.05], ng: [0.16, 0.14, 0.055] };
    case 'template_screwdriver':
      return { pick: [0.23, -0.025, 0.022], place: [0.27, 0.025, 0.022], ng: [0.16, 0.14, 0.03] };
    case 'template_so101_pick':
      return { pick: [0.22, -0.068, 0.015], place: [0.22, 0.08, 0.045], ng: [0.16, 0.14, 0.045] };
    case 'template_module_assembly':
    case 'template_dual_cable':
      return { pick: [0.25, -0.09, 0.025], place: [0.26, 0.07, 0.032], ng: [0.16, 0.14, 0.035] };
    case 'template_pcb':
    default:
      return { pick: [0.23, -0.14, 0.018], place: [0.26, 0.14, 0.03], ng: [0.16, 0.14, 0.03] };
  }
}

function loadProgress(): Set<string> {
  try {
    return new Set(JSON.parse(localStorage.getItem(PROGRESS_KEY) || '[]'));
  } catch (_) {
    return new Set();
  }
}

function createInitialL7RehearsalState(): {
  pinPhase: 'locked' | 'unlocked' | 'done';
  leasePhase: 'free' | 'acquired' | 'done';
  faultScenario: 'WATCHDOG_TIMEOUT' | 'COLLISION';
  faultFeedback: string | null;
  faultDone: boolean;
  preflightCase: 'valid' | 'mismatch' | 'stale';
  preflightFeedback: string | null;
  preflightDone: boolean;
} {
  return {
    pinPhase: 'locked',
    leasePhase: 'free',
    faultScenario: 'WATCHDOG_TIMEOUT',
    faultFeedback: null,
    faultDone: false,
    preflightCase: 'valid',
    preflightFeedback: null,
    preflightDone: false,
  };
}

class App {
  private readonly isArmd = new URLSearchParams(window.location.search).get('mode') === 'armd';
  private readonly explicitUrlTemplate: SandboxTemplateId | null = (() => {
    const tpl = new URLSearchParams(window.location.search).get('template');
    return tpl && isSandboxTemplateId(tpl) ? tpl : null;
  })();
  private readonly initialSandboxTemplate: SandboxTemplateId | null = (() => {
    const params = new URLSearchParams(window.location.search);
    const validTpl = this.explicitUrlTemplate;
    const sandboxFlag =
      params.get('sandbox') === '1' ||
      params.get('sandbox') === 'true' ||
      params.get('mode') === 'sandbox';
    if (validTpl) return validTpl;
    if (sandboxFlag) return SANDBOX_TEMPLATES[0].id as SandboxTemplateId;
    return null;
  })();
  private readonly baseUrl = new URL('./', window.location.href).href;
  private adapter: SimAdapter;
  private runPromise: Promise<void> | null = null;
  private adapterUsed = false;
  /** WASM mode: single cached adapter.init() (cleared on failure so a later load can retry). */
  private adapterInitPromise: Promise<void> | null = null;
  /** WASM mode: serialized background hydration (bundle fetch + MuJoCo load) behind the instant preview. */
  private engineQueue: Promise<void> = Promise.resolve();
  /** Resolves when the current scene's engine hydration settles (success or failure). */
  private engineReadyPromise: Promise<void> = Promise.resolve();
  private engineReady = false;
  private previewToolIds: string[] = [];
  /** Set by stop()/reset() to cancel a run that is still waiting for engine warmup. */
  private warmupAbort = false;

  private readonly header: Header;
  private viewport!: Viewport3D;
  private readonly stage: HTMLElement;
  private readonly hudLayer: HTMLElement;
  private readonly pip = new PolicyPip();
  private readonly diag = new DiagnosticBanner((slot) => {
    if (this.unlockedSlots().has(slot)) this.setSlotOpen(slot, false, true);
  });
  private readonly bom: BomModal;
  private readonly armd: ArmdOverlay | null = null;
  private readonly onboardingTour: OnboardingTour;
  private readonly missionSlot: HTMLElement;
  private readonly statusSlot: HTMLElement;
  private readonly resultSlot: HTMLElement;
  private readonly hudLeft: HTMLElement;
  private readonly sandboxGuideSlot: HTMLElement;
  private sandboxGuideCollapsed = typeof window !== 'undefined' && window.innerWidth < 1024;
  private sandboxTuned = false;
  private sandboxGuideDismissed = (() => {
    try {
      return localStorage.getItem('cyclops_sandbox_guide_dismissed') === '1';
    } catch (_) {
      return false;
    }
  })();
  private readonly dockBar: HTMLElement;
  private readonly deck: LoadoutDeck;
  private readonly slotPopover: HTMLElement;
  private readonly slotTitleEl: HTMLElement;
  private readonly slotCloseBtn: HTMLButtonElement;
  private readonly slotBody: HTMLElement;

  private mode: AppMode = 'campaign';
  private spec: Spec = LEVELS[0];
  private config: JobRunConfig = { ...LEVELS[0].initialConfig, programId: LEVELS[0].id };
  private bundle: BundleFile | null = null;
  private baseKeepoutBoxes: KeepoutBox[] = [];
  private keepoutBoxes: KeepoutBox[] = [];
  private result: EpisodeRunResult | null = null;
  private batch: BatchRunResult | null = null;
  private batchProgress = 0;
  private batchTotalRuns = BATCH_RUNS;
  private batchNgSampledCount = 0;
  private running = false;
  private runSeedOffset = 0;
  private loading = true;
  private loadError: string | null = null;
  private loadToken = 0;
  /** Tail of the serialized loadSpec chain. */
  private loadChain: Promise<void> = Promise.resolve();
  private lastSnap: SimSnapshot | null = null;
  private passed = loadProgress();
  private commitTimer = 0;
  /** Open loadout slot drawer; survives every renderDock(). */
  private openSlot: LoadoutSlotId | null = null;
  private slotKey = '';
  private slotContextKey = '';
  /** A pointer is held inside the drawer (slider drag): defer control rebuilds until release. */
  private slotPointerDown = false;
  private slotDirty = false;
  private missionCollapsed = this.defaultMissionCollapsed();

  private defaultMissionCollapsed(): boolean {
    return typeof window !== 'undefined' && typeof window.matchMedia === 'function'
      ? window.matchMedia('(max-width: 767px), (max-height: 500px)').matches
      : false;
  }

  private syncOnboardingOpenSlotClass(): void {
    this.slotPopover.classList.toggle('below-tour', this.onboardingTour.isOpen());
  }

  // Sandbox workbench session state & versioned IndexedDB persistence
  private readonly sandboxStore = createSandboxStore();
  private sandboxProjects: SandboxProjectRecord[] = [];
  private activeSandboxProjectId: string | null = null;
  private sandboxStorageBackend: 'indexeddb' | 'memory' = 'indexeddb';
  private sandboxSaveTimer = 0;
  private sandboxSaveToken = 0;
  private restoringSandboxProject = false;
  private initialSandboxRestored = false;
  private sandboxScene: SandboxSceneSpec = defaultSandboxSceneForTemplate('template_pcb');
  private sandboxBlocks: SandboxBlock[] = defaultBlocksForTemplate('template_pcb');
  private sandboxTab: SandboxWorkbenchTab = 'api';
  private sandboxExpandedBlockId: string | null = null;
  private sandboxActiveBlockIndex: number | null = null;
  private sandboxFailedBlockId: string | null = null;
  private sandboxFailedBlockIndex: number | null = null;
  private customSandboxAsset: CustomSandboxAssetV1 | null = null;
  private customSandboxScenes: CustomSandboxAssetV1[] = [];
  private customScenesPopoverOpen = false;
  private sandboxPassedKey: string | null = null;
  private bridgeHandle: InstalledSandboxBridge | null = null;
  private bridgeReadyEmitted = false;
  private pageBridgeStatus: PageBridgeStatus = {
    state: 'disconnected',
    endpoint: null,
    sessionId: null,
    error: null,
  };
  private bridgePopoverOpen = false;
  private bridgeDraftCode = '';
  private bridgeInlineError: string | null = null;
  private lastAttemptedBridgeTarget: string | null = null;
  private bridgeStatusUnsub: (() => void) | null = null;
  private workspaceRevision = 0;
  private l7RehearsalState = createInitialL7RehearsalState();
  private mutationToken = 0;
  private applyingAsset = false;
  private wizardRevisionListeners = new Set<() => void>();
  private wizardPoseBindings: ArmdPoseBinding[] | null = null;
  private lastArmdUrl: string | null = (() => {
    try {
      const q = new URLSearchParams(window.location.search).get('armdUrl');
      if (!q) return null;
      const norm = normalizeArmdHttpUrl(q);
      return norm.ok ? norm.url : null;
    } catch {
      return null;
    }
  })();

  private bumpWorkspaceRevision(): void {
    this.workspaceRevision++;
    this.wizardPoseBindings = null;
    for (const fn of Array.from(this.wizardRevisionListeners)) {
      try {
        fn();
      } catch {
        // Ignore stale modal listener errors
      }
    }
  }

  constructor(root: HTMLElement) {
    this.adapter = this.isArmd ? new ArmdLiveAdapter() : new StaticWasmAdapter();

    this.header = new Header(this.isArmd, (m) => void this.setMode(m), () => this.viewport?.resetView());
    if (this.initialSandboxTemplate) {
      this.mode = 'sandbox';
      this.header.setMode('sandbox');
    }
    this.stage = el('div', { class: 'viewport-wrap' });
    this.bom = new BomModal(() => this.exportZip());

    if (this.adapter instanceof ArmdLiveAdapter) {
      this.armd = new ArmdOverlay((snap) => this.applySnapshot(snap));
    }

    // Left column: persistent slots so stateful nodes (diag, armd banner) are never re-parented.
    this.missionSlot = el('div', { class: 'hud-slot' });
    this.statusSlot = el('div', { class: 'hud-slot' });
    this.resultSlot = el('div', { class: 'hud-slot' });
    this.hudLeft = el('div', { class: 'hud-left' }, [
      this.missionSlot,
      this.armd ? this.armd.root : null,
      this.statusSlot,
      this.diag.root,
      this.resultSlot,
    ]);
    this.sandboxGuideSlot = el('div', {
      class: 'sandbox-guide-slot',
    });

    // Slot drawer: built once; only its body is rebuilt, and never mid-drag.
    this.slotTitleEl = el('h3', { class: 'popover-title', id: 'slot-popover-title' });
    this.slotCloseBtn = el('button', { type: 'button', class: 'icon-btn', 'data-testid': 'slot-close-btn' }, ['✕']);
    this.slotCloseBtn.addEventListener('click', () => this.setSlotOpen(null, true));
    this.slotBody = el('div', { class: 'popover-body' });
    this.slotPopover = el('section', {
      class: 'glass-card slot-popover',
      id: 'slot-popover',
      'data-testid': 'slot-popover',
      role: 'dialog',
      'aria-labelledby': 'slot-popover-title',
      hidden: '',
    }, [el('div', { class: 'popover-head' }, [this.slotTitleEl, this.slotCloseBtn]), this.slotBody]);
    this.slotPopover.addEventListener('pointerdown', () => {
      this.slotPointerDown = true;
    });
    const release = () => {
      if (!this.slotPointerDown) return;
      this.slotPointerDown = false;
      if (this.slotDirty) window.setTimeout(() => this.renderSlot(), 0);
    };
    window.addEventListener('pointerup', release);
    window.addEventListener('pointercancel', release);

    this.deck = new LoadoutDeck((slot) => this.setSlotOpen(this.openSlot === slot ? null : slot, false, true));

    this.onboardingTour = new OnboardingTour({
      onAction: (stepIdx) => {
        if (stepIdx === 0) {
          this.viewport?.resetView();
          if (this.unlockedSlots().has('tool')) {
            this.setSlotOpen('tool', false, true);
          }
        } else if (stepIdx === 1) {
          if (!this.running && !this.loading && !this.applyingAsset && !this.loadError) {
            this.track(this.runCycle().then(() => {}));
          }
        } else if (stepIdx === 2) {
          void this.setMode('sandbox');
        }
      },
      onStepChange: () => this.syncOnboardingOpenSlotClass(),
      onComplete: () => this.syncOnboardingOpenSlotClass(),
      onDismiss: () => this.syncOnboardingOpenSlotClass(),
    });

    const pipWrap = el('div', { class: 'pip-anchor' }, [this.pip.root]);
    this.dockBar = el('nav', { class: 'dock-bar' });
    this.hudLayer = el('div', { class: 'hud-layer' }, [
      this.header.root,
      el('div', { class: 'hud-mid' }, [this.hudLeft, pipWrap, this.sandboxGuideSlot, this.slotPopover]),
      this.onboardingTour.root,
      el('div', { class: 'hud-bottom' }, [
        el('div', { class: 'glass-dock bottom-cluster' }, [this.deck.root, el('span', { class: 'dock-divider', 'aria-hidden': 'true' }), this.dockBar]),
      ]),
    ]);

    // Close the drawer on a press on the 3D canvas (orbit drags start there) or Escape.
    this.stage.addEventListener('pointerdown', () => {
      if (this.openSlot) this.setSlotOpen(null, false);
    });
    document.addEventListener('pointerdown', (e) => {
      if (!this.customScenesPopoverOpen) return;
      const target = e.target;
      if (target instanceof Element && target.closest('[data-testid="sandbox-scene-bar"]')) {
        return;
      }
      this.customScenesPopoverOpen = false;
      this.renderNav();
    });
    document.addEventListener('keydown', (e) => {
      if (e.key !== 'Escape') return;
      if (this.customScenesPopoverOpen) {
        this.customScenesPopoverOpen = false;
        this.renderNav();
        if (!this.openSlot) return;
      }
      if (!this.openSlot || this.bom.isOpen()) return;
      if (this.armd && !this.armd.confirmRoot.hidden) return;
      e.preventDefault();
      this.setSlotOpen(null, true);
    });

    root.replaceChildren(this.stage, this.hudLayer, this.bom.root, ...(this.armd ? [this.armd.confirmRoot] : []));

    onLangChange(() => {
      this.header.render();
      this.pip.renderText();
      this.diag.render();
      this.onboardingTour.render();
      this.viewport?.refreshFailureCalloutLang();
      this.armd?.render();
      if (this.bom.isOpen()) this.bom.render();
      this.renderHud();
      this.renderDock();
      this.pushParamPreview();
      this.refreshKeepouts();
      document.title = `reBot Cyclops · ${t('brandSubtitle')}`;
    });
    document.documentElement.lang = getLang() === 'zh' ? 'zh-CN' : 'en';
    document.title = `reBot Cyclops · ${t('brandSubtitle')}`;
  }

  async start(): Promise<void> {
    this.installBridge();
    const autoSandbox =
      !this.initialSandboxTemplate &&
      (this.pageBridgeStatus.state === 'connecting' ||
        this.pageBridgeStatus.state === 'connected' ||
        (this.pageBridgeStatus.state === 'error' &&
          Boolean(
            this.lastAttemptedBridgeTarget &&
              buildLocalLaunchFallbackUrl(this.lastAttemptedBridgeTarget, window.location.href)
          )));
    if (autoSandbox) {
      this.mode = 'sandbox';
      this.header.setMode('sandbox');
    }
    this.viewport = new Viewport3D(this.stage);
    this.viewport.setBaseUrl(this.baseUrl);
    this.viewport.onPolicyFrame((f) => this.pip.paintFrame(f));
    this.viewport.onDualPolicyFrame((l, r, sz) => this.pip.paintDualFrames(l, r, sz));
    this.renderHud();
    this.renderDock();
    recordFunnelEvent(this.isArmd ? 'armd_mode_connect' : 'landing_view');
    const sandboxTplId = this.initialSandboxTemplate ?? (autoSandbox ? 'template_pcb' : null);
    const initialSpec: Spec = sandboxTplId
      ? (SANDBOX_TEMPLATES.find((tpl) => tpl.id === sandboxTplId) ??
        SANDBOX_TEMPLATES[0])
      : LEVELS[0];
    if (!this.isArmd) {
      // WASM: render the level preview on frame 1; MuJoCo init + bundle load hydrate in the background
      void this.ensureAdapterInit().catch(() => {});
      await this.loadSpec(initialSpec);
      void this.initSandboxPersistence(sandboxTplId !== null && !this.explicitUrlTemplate);
      return;
    }
    try {
      await this.adapter.init(this.baseUrl);
    } catch (err) {
      this.loadError = `${t('engineInitFailed')}: ${(err as Error)?.message ?? err}`;
      this.renderDock();
      this.markBridgeReady();
      return;
    }
    this.bindAdapter();
    if (this.armd && this.adapter instanceof ArmdLiveAdapter) await this.armd.attach(this.adapter);
    await this.loadSpec(initialSpec);
    void this.initSandboxPersistence(sandboxTplId !== null && !this.explicitUrlTemplate);
  }

  private cloneJobConfig(cfg: JobRunConfig): JobRunConfig {
    return {
      ...cfg,
      ...(cfg.taughtPoses
        ? {
            taughtPoses: Object.fromEntries(
              Object.entries(cfg.taughtPoses).map(([k, v]) => [k, [...v]])
            ),
          }
        : {}),
      ...(cfg.visionPipeline ? { visionPipeline: { ...cfg.visionPipeline } } : {}),
      ...(cfg.sandboxWorkflow ? { sandboxWorkflow: { ...cfg.sandboxWorkflow } } : {}),
      ...(cfg.sandboxScene ? { sandboxScene: { ...cfg.sandboxScene } } : {}),
      ...(cfg.sandboxBlocks
        ? { sandboxBlocks: cfg.sandboxBlocks.map((b) => ({ ...b })) as BaseSandboxBlock[] }
        : {}),
      ...(cfg.customKeepoutBoxes
        ? {
            customKeepoutBoxes: cfg.customKeepoutBoxes.map((b) => ({
              name: b.name,
              min: [...(b.min ?? b.min_m)] as [number, number, number],
              max: [...(b.max ?? b.max_m)] as [number, number, number],
              ...(b.min_m ? { min_m: [...b.min_m] as [number, number, number] } : {}),
              ...(b.max_m ? { max_m: [...b.max_m] as [number, number, number] } : {}),
            })),
          }
        : {}),
      ...(cfg.requiredHardwareIo ? { requiredHardwareIo: [...cfg.requiredHardwareIo] } : {}),
    };
  }

  private cloneEpisodeResult(res: EpisodeRunResult | null): EpisodeRunResult | null {
    if (!res) return null;
    return {
      ...res,
      stagesCompleted: { ...(res.stagesCompleted ?? {}) },
      finalIo: { ...(res.finalIo ?? {}) },
      ...(res.failureVisual
        ? {
            failureVisual: {
              ...res.failureVisual,
              focusMj: [...res.failureVisual.focusMj] as [number, number, number],
              ...(res.failureVisual.secondaryMj
                ? { secondaryMj: [...res.failureVisual.secondaryMj] as [number, number, number] }
                : {}),
              ...(res.failureVisual.params
                ? {
                    params: {
                      ...res.failureVisual.params,
                      ...(res.failureVisual.params.nominalMj
                        ? { nominalMj: [...res.failureVisual.params.nominalMj] as [number, number, number] }
                        : {}),
                      ...(res.failureVisual.params.actualMj
                        ? { actualMj: [...res.failureVisual.params.actualMj] as [number, number, number] }
                        : {}),
                    },
                  }
                : {}),
            },
          }
        : {}),
    };
  }

  private captureWorkspaceSnapshot() {
    const cloneBoxes = (boxes: KeepoutBox[]) =>
      boxes.map((b) => ({
        name: b.name,
        min: [...b.min] as [number, number, number],
        max: [...b.max] as [number, number, number],
      }));
    return {
      mode: this.mode,
      spec: this.spec,
      bundle: this.bundle,
      result: this.cloneEpisodeResult(this.result),
      batch: this.batch,
      batchProgress: this.batchProgress,
      batchTotalRuns: this.batchTotalRuns,
      batchNgSampledCount: this.batchNgSampledCount,
      config: this.cloneJobConfig(this.config),
      sandboxScene: { ...this.sandboxScene },
      sandboxBlocks: this.sandboxBlocks.map((b) => ({ ...b })),
      sandboxExpandedBlockId: this.sandboxExpandedBlockId,
      sandboxFailedBlockId: this.sandboxFailedBlockId,
      sandboxFailedBlockIndex: this.sandboxFailedBlockIndex,
      customSandboxAsset: cloneCustomSandboxAsset(this.customSandboxAsset),
      customSandboxScenes: this.cloneCustomScenesList(this.customSandboxScenes),
      sandboxPassedKey: this.sandboxPassedKey,
      baseKeepoutBoxes: cloneBoxes(this.baseKeepoutBoxes),
      keepoutBoxes: cloneBoxes(this.keepoutBoxes),
      loadError: this.loadError,
    };
  }

  private cloneCustomScenesList(list: ReadonlyArray<CustomSandboxAssetV1>): CustomSandboxAssetV1[] {
    const out: CustomSandboxAssetV1[] = [];
    for (const item of list) {
      const cloned = cloneCustomSandboxAsset(item);
      if (cloned) out.push(cloned);
    }
    return out;
  }

  private upsertCustomSandboxScene(asset: CustomSandboxAssetV1): void {
    const cloned = cloneCustomSandboxAsset(asset);
    if (!cloned) return;
    const idx = this.customSandboxScenes.findIndex((s) => s.id === cloned.id);
    if (idx >= 0) {
      this.customSandboxScenes = this.customSandboxScenes.map((s, i) => (i === idx ? cloned : s));
    } else {
      this.customSandboxScenes = [...this.customSandboxScenes, cloned].slice(-12);
    }
  }

  private openImportAssetModal(): void {
    openCustomAssetImportModal({
      defaultArmdUrl: this.lastArmdUrl ?? undefined,
      getCurrentWorkspaceRevision: () => this.workspaceRevision,
      onArmdUrlChange: (url) => {
        this.lastArmdUrl = url;
      },
      onApply: (asset, expectedRevision) => this.applyCustomSandboxAsset(asset, expectedRevision),
    });
  }

  private async restoreWorkspaceSnapshot(
    prev: ReturnType<App['captureWorkspaceSnapshot']>,
    cause: unknown
  ): Promise<void> {
    const hadSpecChange = this.mode !== prev.mode || this.spec.id !== prev.spec.id;
    let engineRestored = true;
    this.mode = prev.mode;
    this.header.setMode(prev.mode);
    this.spec = prev.spec;
    if (hadSpecChange) {
      try {
        await this.loadSpec(prev.spec, { preserveOpToken: true, skipRemoteActivate: this.isArmd });
        if (!this.isArmd && this.warmingUp()) {
          await this.engineReadyPromise;
        }
        if (this.loadError) {
          engineRestored = false;
        }
      } catch {
        engineRestored = false;
      }
    }
    this.mode = prev.mode;
    this.header.setMode(prev.mode);
    this.spec = prev.spec;
    this.bundle = prev.bundle;
    this.config = prev.config;
    this.sandboxScene = prev.sandboxScene;
    this.sandboxBlocks = prev.sandboxBlocks;
    this.sandboxExpandedBlockId = prev.sandboxExpandedBlockId;
    this.sandboxFailedBlockId = prev.sandboxFailedBlockId;
    this.sandboxFailedBlockIndex = prev.sandboxFailedBlockIndex;
    this.customSandboxAsset = prev.customSandboxAsset;
    this.customSandboxScenes = prev.customSandboxScenes;
    this.customScenesPopoverOpen = false;
    this.baseKeepoutBoxes = prev.baseKeepoutBoxes;
    this.keepoutBoxes = prev.keepoutBoxes;
    this.updatePipVisibility();
    this.hudLeft.classList.toggle('is-sandbox', !isLevel(prev.spec));
    const restoreKeys = Array.from(
      new Set<keyof JobRunConfig>([
        ...(Object.keys(prev.config) as Array<keyof JobRunConfig>),
        'customKeepoutBoxes',
        'requiredHardwareIo',
      ])
    );
    if (engineRestored) {
      try {
        await this.syncConfig(restoreKeys, prev.config);
      } catch {
        engineRestored = false;
      }
    }
    if (engineRestored) {
      this.loadError = prev.loadError;
      this.sandboxPassedKey = prev.sandboxPassedKey;
      this.result = prev.result;
      this.batch = prev.batch;
      this.batchProgress = prev.batchProgress;
      this.batchTotalRuns = prev.batchTotalRuns;
      this.batchNgSampledCount = prev.batchNgSampledCount;
    } else {
      this.sandboxPassedKey = null;
      this.result = null;
      this.batch = null;
      this.batchProgress = 0;
      this.batchTotalRuns = BATCH_RUNS;
      this.batchNgSampledCount = 0;
      this.loadError = this.loadError ?? (cause instanceof Error ? cause.message : String(cause));
      this.bumpWorkspaceRevision();
    }
    this.pushViewportContext();
    this.pushParamPreview();
    this.refreshKeepouts();
    this.updateGhostPreview(SCENE_PREVIEWS[prev.spec.id]?.sceneId ?? prev.spec.id);
    if (this.result) {
      this.diag.show(this.result, prev.spec.id, {
        config: prev.config,
        faultSlots: this.faultSlots(),
      });
    } else {
      this.viewport?.clearActualTrail();
      this.diag.show(null, prev.spec.id);
    }
    this.renderNav();
    this.renderMission();
    this.renderDock();
  }

  private getSandboxStateSnapshot(): SandboxStateSnapshot {
    const templateId: SandboxTemplateId = isSandboxTemplateId(this.spec.id)
      ? this.spec.id
      : 'template_pcb';
    return {
      mode: this.mode,
      templateId,
      scene: { ...this.sandboxScene },
      blocks: this.sandboxBlocks.map((b) => ({ ...b })) as BaseSandboxBlock[],
      config: this.cloneJobConfig(this.config),
      lastResult: this.cloneEpisodeResult(this.result),
      capabilities: { ...getTemplateSandboxCapabilities(templateId) },
      customAsset: cloneCustomSandboxAsset(this.customSandboxAsset),
      customScenes: this.customSandboxScenes.map((item) => ({
        id: item.id,
        name: item.name,
        robot: item.robot,
        baseTemplateId: item.baseTemplateId,
        source: item.source ?? 'local',
        active: this.customSandboxAsset?.id === item.id,
      })),
    };
  }

  private exportSandboxArtifact(): SandboxArtifactExport {
    const templateId: SandboxTemplateId = isSandboxTemplateId(this.spec.id)
      ? this.spec.id
      : 'template_pcb';
    const tplSpec = SANDBOX_TEMPLATES.find((tpl) => tpl.id === templateId) ?? this.spec;
    const clonedAsset = cloneCustomSandboxAsset(this.customSandboxAsset);
    return {
      protocol: SANDBOX_BRIDGE_PROTOCOL,
      templateId,
      deployProfile: buildDeployProfileJson(
        this.config,
        tplSpec,
        this.result ?? undefined,
        this.bundle ?? undefined,
        clonedAsset,
        this.wizardPoseBindings
      ),
      pythonScript: generateSandboxPythonScript(templateId, this.config, this.wizardPoseBindings),
      scene: { ...this.sandboxScene },
      blocks: this.sandboxBlocks.map((b) => ({ ...b })) as BaseSandboxBlock[],
      customAsset: clonedAsset,
    };
  }

  private resolveBridgeArmdUrl(rawUrl?: unknown): string {
    if (rawUrl !== undefined) {
      if (typeof rawUrl !== 'string' || !rawUrl.trim()) {
        throw new BridgeRpcError('INVALID_PARAMS', 'armdUrl must be a non-empty http(s) URL string.');
      }
      const norm = normalizeArmdHttpUrl(rawUrl);
      if (!norm.ok) {
        throw new BridgeRpcError('INVALID_PARAMS', norm.error);
      }
      return norm.url;
    }
    const candidate =
      this.lastArmdUrl ??
      (this.adapter instanceof ArmdLiveAdapter ? this.adapter.getApiBaseUrl() : null) ??
      'http://192.168.42.1:8765/';
    const norm = normalizeArmdHttpUrl(candidate);
    if (!norm.ok) {
      throw new BridgeRpcError('INVALID_PARAMS', norm.error);
    }
    return norm.url;
  }

  private formatPageBridgeError(code: string | null | undefined, fallback: string): string {
    switch (code) {
      case 'NON_LOOPBACK_HOST':
        return t('sandbox.bridge.errorNonLoopback');
      case 'INVALID_PORT':
        return t('sandbox.bridge.errorInvalidPort');
      case 'EMPTY_TOKEN':
        return t('sandbox.bridge.errorEmptyToken');
      case 'UNSUPPORTED_SCHEME':
        return t('sandbox.bridge.errorUnsupportedScheme');
      case 'INVALID_TARGET':
        return t('sandbox.bridge.errorInvalidTarget');
      default:
        return fallback;
    }
  }

  private markBridgeReady(): void {
    if (this.bridgeReadyEmitted) return;
    this.bridgeReadyEmitted = true;
    this.bridgeHandle?.emitEvent('ready', this.getSandboxStateSnapshot());
  }

  private installBridge(): void {
    if (this.bridgeHandle) return;
    this.bridgeHandle = installSandboxBridge({
      getState: () => this.getSandboxStateSnapshot(),
      applyPatch: async (rawPatch: unknown) => {
        if (this.running || this.loading || this.applyingAsset) {
          return {
            ok: false,
            error: {
              code: 'BUSY',
              message: 'Cannot applyPatch while simulation is running or loading.',
            },
          };
        }
        const currentTid: SandboxTemplateId = isSandboxTemplateId(this.spec.id)
          ? this.spec.id
          : 'template_pcb';
        const validation = validateSandboxPatch(rawPatch, currentTid);
        if (!validation.ok) {
          return {
            ok: false,
            error: { code: validation.code, message: validation.error },
          };
        }
        const p = validation.patch;
        const targetTid: SandboxTemplateId = p.templateId ?? currentTid;

        const prev = this.captureWorkspaceSnapshot();
        const opToken = ++this.mutationToken;
        const staleOp = () => opToken !== this.mutationToken;
        window.clearTimeout(this.commitTimer);
        this.applyingAsset = true;

        try {
          if (this.mode !== 'sandbox' || this.spec.id !== targetTid) {
            this.mode = 'sandbox';
            this.header.setMode('sandbox');
            const targetSpec =
              SANDBOX_TEMPLATES.find((tpl) => tpl.id === targetTid) ?? SANDBOX_TEMPLATES[0];
            await this.loadSpec(targetSpec, { preserveOpToken: true, skipRemoteActivate: this.isArmd });
          }
          if (staleOp()) {
            throw new BridgeRpcError('CONFLICT', 'Superseded by a newer workspace action.');
          }

          if (!this.isArmd && this.warmingUp()) {
            await this.engineReadyPromise;
          }
          if (staleOp()) {
            throw new BridgeRpcError('CONFLICT', 'Superseded by a newer workspace action.');
          }
          if (this.loadError) {
            throw new Error(this.loadError);
          }

          const nextScene = normalizeSandboxSceneForTemplate(targetTid, {
            ...this.sandboxScene,
            ...(p.scene ?? {}),
          });
          let nextBlocks: SandboxBlock[] = p.blocks
            ? (p.blocks.map((b) => ({ ...b })) as SandboxBlock[])
            : this.sandboxBlocks.map((b) => ({ ...b }));

          if (p.viaPointZ !== undefined) {
            nextBlocks = syncBlocksFromSlotPatch(targetTid, nextBlocks, 'motion', {
              viaPointZ: p.viaPointZ,
            });
          }
          if (p.dwellS !== undefined) {
            nextBlocks = syncBlocksFromSlotPatch(targetTid, nextBlocks, 'motion', {
              dwellS: p.dwellS,
            });
          }
          if (p.ngSorting !== undefined) {
            nextBlocks = syncBlocksFromSlotPatch(targetTid, nextBlocks, 'safety', {
              ngSorting: p.ngSorting,
            });
          }
          const pExt = p as Partial<JobRunConfig>;
          if (pExt.visionPreset !== undefined || pExt.visionPipeline !== undefined) {
            nextBlocks = syncBlocksFromSlotPatch(targetTid, nextBlocks, 'vision', {
              ...(pExt.visionPreset !== undefined ? { visionPreset: pExt.visionPreset } : {}),
              ...(pExt.visionPipeline !== undefined ? { visionPipeline: pExt.visionPipeline } : {}),
            });
          }

          const derived = blocksToJobConfigPatch(targetTid, nextBlocks, nextScene);
          const nextConfig: JobRunConfig = {
            ...this.config,
            ...derived,
            sandboxScene: nextScene,
            sandboxBlocks: nextBlocks as BaseSandboxBlock[],
            programId: targetTid,
          };
          if (p.toolId !== undefined) nextConfig.toolId = p.toolId;
          if (p.speedScale !== undefined) nextConfig.speedScale = p.speedScale;
          if (p.linearSpeedMps !== undefined) nextConfig.linearSpeedMps = p.linearSpeedMps;
          if (p.viaPointZ !== undefined) nextConfig.viaPointZ = p.viaPointZ;
          if (p.dwellS !== undefined) nextConfig.dwellS = p.dwellS;
          if (p.ngSorting !== undefined) nextConfig.ngSorting = p.ngSorting;
          if (p.keepoutActive !== undefined) nextConfig.keepoutActive = p.keepoutActive;
          if (p.collisionGuard !== undefined) nextConfig.collisionGuard = p.collisionGuard;

          const patchKeys = Object.keys(nextConfig) as Array<keyof JobRunConfig>;
          await this.syncConfig(patchKeys, nextConfig);
          if (staleOp()) {
            throw new BridgeRpcError('CONFLICT', 'Superseded by a newer workspace action.');
          }

          this.sandboxScene = nextScene;
          this.sandboxBlocks = nextBlocks;
          if (
            this.sandboxExpandedBlockId &&
            !nextBlocks.some((b) => b.id === this.sandboxExpandedBlockId)
          ) {
            this.sandboxExpandedBlockId = nextBlocks[0]?.id ?? null;
          }
          this.sandboxFailedBlockId = null;
          this.sandboxFailedBlockIndex = null;
          this.config = nextConfig;
          this.updatePipVisibility();
          this.recomputeSandboxKeepouts();
          if (p.toolId !== undefined) this.pushViewportContext();
          this.pushParamPreview();
          this.refreshKeepouts();
          this.updateGhostPreview(SCENE_PREVIEWS[targetTid]?.sceneId ?? targetTid);
          await this.refreshGhost();
          this.invalidateResult();
          this.viewport.showFailureFocus(null);
          this.bumpWorkspaceRevision();
          this.applyingAsset = false;
          this.renderDock();
          this.scheduleSandboxAutoSave();

          const snapshot = this.getSandboxStateSnapshot();
          this.bridgeHandle?.emitEvent('stateChanged', snapshot);
          return { ok: true, state: snapshot };
        } catch (err) {
          if (!staleOp()) {
            await this.restoreWorkspaceSnapshot(prev, err);
          }
          const message = err instanceof Error ? err.message : String(err);
          return { ok: false, error: { code: 'PATCH_FAILED', message } };
        } finally {
          this.applyingAsset = false;
          this.renderDock();
        }
      },
      runTest: async (seed?: number) => {
        if (this.running || this.loading || this.applyingAsset || !this.lastSnap || this.loadError) {
          throw new BridgeRpcError('BUSY', 'Simulation is busy or not ready.');
        }
        const res = await this.runCycle(seed ?? 42);
        return res ?? this.errorResult(new Error('RUN_ABORTED'));
      },
      runBatch: async (count?: number) => {
        if (this.running || this.loading || this.applyingAsset || !this.lastSnap || this.loadError) {
          throw new BridgeRpcError('BUSY', 'Simulation is busy or not ready.');
        }
        if (
          count !== undefined &&
          (typeof count !== 'number' || !Number.isInteger(count) || count < 1 || count > 50)
        ) {
          throw new BridgeRpcError('INVALID_PARAMS', 'runBatch count must be an integer between 1 and 50.');
        }
        await this.runBatch(count ?? BATCH_RUNS);
        if (!this.batch) {
          throw new Error(this.result?.message ?? 'Batch run did not complete.');
        }
        return this.batch;
      },
      reset: async (seed?: number) => {
        if (this.running || this.loading || this.applyingAsset) {
          throw new BridgeRpcError('BUSY', 'Simulation is busy or loading.');
        }
        await this.reset(seed ?? 42);
        const snap = this.getSandboxStateSnapshot();
        this.bridgeHandle?.emitEvent('reset', snap);
        return snap;
      },
      exportArtifact: () => this.exportSandboxArtifact(),
      moveTo: async (params: unknown) => {
        if (this.running || this.loading || this.applyingAsset || !(this.adapter instanceof StaticWasmAdapter)) {
          throw new BridgeRpcError('BUSY', 'Simulation is busy or not running in WASM sandbox mode.');
        }
        const p = (typeof params === 'object' && params !== null ? params : {}) as Record<string, unknown>;
        if (!Array.isArray(p.xyz) || p.xyz.length !== 3) {
          throw new BridgeRpcError('INVALID_PARAMS', 'moveTo requires xyz: [x, y, z].');
        }
        const res = await this.adapter.agentMoveTo(
          {
            xyz: [Number(p.xyz[0]), Number(p.xyz[1]), Number(p.xyz[2])],
            rpy: Array.isArray(p.rpy) && p.rpy.length === 3
              ? [Number(p.rpy[0]), Number(p.rpy[1]), Number(p.rpy[2])]
              : undefined,
            speedScale: typeof p.speedScale === 'number' ? p.speedScale : undefined,
            linearSpeedMps: typeof p.linearSpeedMps === 'number' ? p.linearSpeedMps : undefined,
          },
          (snap) => this.applySnapshot(snap)
        );
        return res;
      },
      moveJoints: async (params: unknown) => {
        if (this.running || this.loading || this.applyingAsset || !(this.adapter instanceof StaticWasmAdapter)) {
          throw new BridgeRpcError('BUSY', 'Simulation is busy or not running in WASM sandbox mode.');
        }
        const p = (typeof params === 'object' && params !== null ? params : {}) as Record<string, unknown>;
        if (!Array.isArray(p.positions) || p.positions.length < 6) {
          throw new BridgeRpcError('INVALID_PARAMS', 'moveJoints requires positions: number[6..7].');
        }
        return this.adapter.agentMoveJoints(
          {
            positions: p.positions.map(Number),
            speedScale: typeof p.speedScale === 'number' ? p.speedScale : undefined,
          },
          (snap) => this.applySnapshot(snap)
        );
      },
      gripper: async (params: unknown) => {
        if (this.running || this.loading || this.applyingAsset || !(this.adapter instanceof StaticWasmAdapter)) {
          throw new BridgeRpcError('BUSY', 'Simulation is busy or not running in WASM sandbox mode.');
        }
        const p = (typeof params === 'object' && params !== null ? params : {}) as Record<string, unknown>;
        if (typeof p.fraction !== 'number' || !Number.isFinite(p.fraction)) {
          throw new BridgeRpcError('INVALID_PARAMS', 'gripper requires fraction in [0, 1].');
        }
        return this.adapter.agentGripper({ fraction: p.fraction }, (snap) => this.applySnapshot(snap));
      },
      setIo: async (params: unknown) => {
        if (this.running || this.loading || this.applyingAsset) {
          throw new BridgeRpcError('BUSY', 'Simulation is busy or loading.');
        }
        const p = (typeof params === 'object' && params !== null ? params : {}) as Record<string, unknown>;
        if (typeof p.channel !== 'string' || !p.channel.trim()) {
          throw new BridgeRpcError('INVALID_PARAMS', 'setIo requires channel and value.');
        }
        await this.adapter.setIo(p.channel, p.value as boolean | number);
        const snap = await this.adapter.getSnapshot();
        if (snap) this.applySnapshot(snap);
        return { ok: true, channel: p.channel, value: p.value, io: snap?.io ?? {} };
      },
      captureCamera: async (params?: unknown) => {
        const p = (typeof params === 'object' && params !== null ? params : {}) as Record<string, unknown>;
        const camera = p.camera === 'overhead' ? 'overhead' : 'wrist';
        const size = camera === 'overhead'
          ? 64
          : Math.max(64, Math.min(512, Math.round(Number(p.size ?? 224) || 224)));
        const rgba =
          camera === 'overhead'
            ? this.viewport.capturePolicyCamFrame()
            : this.viewport.captureWristCamFrame(size);
        let dataUrl = '';
        if (typeof document !== 'undefined') {
          const canvas = document.createElement('canvas');
          canvas.width = size;
          canvas.height = size;
          const ctx = canvas.getContext('2d');
          if (ctx) {
            const imgData = new ImageData(new Uint8ClampedArray(rgba), size, size);
            ctx.putImageData(imgData, 0, 0);
            dataUrl = canvas.toDataURL('image/png');
          }
        }
        return { ok: true, camera, width: size, height: size, format: 'image/png;base64', dataUrl };
      },
      detect: async (params?: unknown) => {
        if (!(this.adapter instanceof StaticWasmAdapter)) {
          throw new BridgeRpcError('UNSUPPORTED', 'detect requires WASM sandbox adapter.');
        }
        const p = (typeof params === 'object' && params !== null ? params : {}) as Record<string, unknown>;
        return this.adapter.agentDetect({ label: typeof p.label === 'string' ? p.label : undefined });
      },
      executeSteps: async (params: unknown) => {
        if (this.running || this.loading || this.applyingAsset || !(this.adapter instanceof StaticWasmAdapter)) {
          throw new BridgeRpcError('BUSY', 'Simulation is busy or not running in WASM sandbox mode.');
        }
        const p = (typeof params === 'object' && params !== null ? params : {}) as Record<string, unknown>;
        if (!Array.isArray(p.steps) || p.steps.length === 0) {
          throw new BridgeRpcError('INVALID_PARAMS', 'executeSteps requires non-empty steps array.');
        }
        return this.adapter.agentExecuteSteps(
          { steps: p.steps as Array<Record<string, unknown>> },
          (snap) => this.applySnapshot(snap)
        );
      },
      importCustomAsset: async (params: unknown) => {
        if (this.running || this.loading || this.applyingAsset) {
          throw new BridgeRpcError('BUSY', 'Simulation is busy or loading.');
        }
        const payload =
          typeof params === 'object' && params !== null && !Array.isArray(params) && 'asset' in params
            ? (params as { asset?: unknown }).asset
            : params;
        const val = validateCustomSandboxAsset(payload);
        if (!val.ok) {
          throw new BridgeRpcError('INVALID_ASSET', val.error);
        }
        const taggedAsset: CustomSandboxAssetV1 =
          val.asset.source === 'armd' || val.asset.source === 'agent'
            ? val.asset
            : { ...val.asset, source: 'agent' };
        await this.applyCustomSandboxAsset(taggedAsset);
        return { ok: true, asset: cloneCustomSandboxAsset(taggedAsset), state: this.getSandboxStateSnapshot() };
      },
      clearCustomAsset: async () => {
        if (this.running || this.loading || this.applyingAsset) {
          throw new BridgeRpcError('BUSY', 'Simulation is busy or loading.');
        }
        await this.clearCustomSandboxAsset();
        return { ok: true, state: this.getSandboxStateSnapshot() };
      },
      listArmdSandboxPacks: async (params?: unknown) => {
        if (params !== undefined && (typeof params !== 'object' || params === null || Array.isArray(params))) {
          throw new BridgeRpcError('INVALID_PARAMS', 'listArmdSandboxPacks params must be a plain object.');
        }
        const rawUrl =
          typeof params === 'object' && params !== null && 'armdUrl' in params
            ? (params as { armdUrl?: unknown }).armdUrl
            : undefined;
        const endpoint = this.resolveBridgeArmdUrl(rawUrl);
        const client = new ArmdLiveAdapter();
        client.configureEndpoint(endpoint);
        const cat = await client.fetchSandboxCatalog();
        return { ok: cat.reachable && !cat.unsupported && !cat.error, ...cat };
      },
      loadArmdSandboxScene: async (params?: unknown) => {
        if (this.running || this.loading || this.applyingAsset) {
          throw new BridgeRpcError('BUSY', 'Simulation is busy or loading.');
        }
        if (params !== undefined && (typeof params !== 'object' || params === null || Array.isArray(params))) {
          throw new BridgeRpcError('INVALID_PARAMS', 'loadArmdSandboxScene params must be a plain object.');
        }
        const rec = (params ?? {}) as { sceneId?: unknown; armdUrl?: unknown };
        let sceneId: string | undefined;
        if ('sceneId' in rec && rec.sceneId !== undefined) {
          if (typeof rec.sceneId !== 'string' || !/^[A-Za-z0-9][A-Za-z0-9_-]{0,63}$/.test(rec.sceneId.trim())) {
            throw new BridgeRpcError(
              'INVALID_PARAMS',
              'sceneId must match /^[A-Za-z0-9][A-Za-z0-9_-]{0,63}$/ when provided.'
            );
          }
          sceneId = rec.sceneId.trim();
        }
        const endpoint = this.resolveBridgeArmdUrl(rec.armdUrl);
        const client = new ArmdLiveAdapter();
        client.configureEndpoint(endpoint);
        const startToken = this.mutationToken;
        const startRev = this.workspaceRevision;
        const res = await fetchAndConvertArmdSceneAsset(client, sceneId);
        if (!res.ok) {
          throw new BridgeRpcError(res.code, res.error);
        }
        if (
          startToken !== this.mutationToken ||
          startRev !== this.workspaceRevision ||
          this.running ||
          this.loading ||
          this.applyingAsset
        ) {
          throw new BridgeRpcError('CONFLICT', 'Workspace state changed while loading remote scene.');
        }
        await this.applyCustomSandboxAsset(res.asset, startRev);
        if (rec.armdUrl !== undefined) {
          this.lastArmdUrl = client.getApiBaseUrl();
        }
        return {
          ok: true,
          asset: cloneCustomSandboxAsset(res.asset),
          armdSceneId: res.asset.armdSceneId ?? res.asset.id,
          state: this.getSandboxStateSnapshot(),
        };
      },
    });
    this.bridgeStatusUnsub?.();
    this.bridgeStatusUnsub = this.bridgeHandle.onPageBridgeStatusChange((status) => {
      this.pageBridgeStatus = status;
      if (status.state === 'connected') {
        this.bridgeInlineError = null;
        this.bridgeDraftCode = '';
        this.lastAttemptedBridgeTarget = null;
      } else if (status.state === 'error' && status.error) {
        this.bridgeInlineError = this.formatPageBridgeError(
          status.error.code,
          status.error.message
        );
      }
      if (!isLevel(this.spec) && this.viewport) {
        this.renderMission();
      }
    });
    if (this.bridgeHandle.initialHashTarget && this.pageBridgeStatus.state !== 'connected') {
      this.lastAttemptedBridgeTarget = this.bridgeHandle.initialHashTarget;
    }
  }

  /** WASM mode: lazily starts adapter.init() once; on failure records loadError and allows a retry. */
  private ensureAdapterInit(): Promise<void> {
    if (!this.adapterInitPromise) {
      const adapter = this.adapter;
      const p = adapter.init(this.baseUrl).then(
        () => {
          if (adapter === this.adapter) this.bindAdapter();
        },
        (err: unknown) => {
          if (this.adapterInitPromise === p) this.adapterInitPromise = null;
          this.loadError = `${t('engineInitFailed')}: ${(err as Error)?.message ?? err}`;
          this.renderDock();
          throw err;
        }
      );
      this.adapterInitPromise = p;
    }
    return this.adapterInitPromise;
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
    if (m === 'sandbox') {
      await this.enterSandbox();
      return;
    }
    this.cancelPendingSandboxAutoSave();
    this.mode = m;
    this.header.setMode(m);
    await this.loadSpec(LEVELS[0]);
  }

  private async enterSandbox(templateId?: string): Promise<void> {
    const targetTpl =
      (templateId ? SANDBOX_TEMPLATES.find((tp) => tp.id === templateId) : undefined) ??
      SANDBOX_TEMPLATES[0];
    this.cancelPendingSandboxAutoSave();
    this.mode = 'sandbox';
    this.header.setMode('sandbox');
    this.onboardingTour.close();
    this.syncOnboardingOpenSlotClass();
    await this.loadSpec(targetTpl);
    void this.initSandboxPersistence(!templateId && !this.initialSandboxRestored);
  }

  private cancelPendingSandboxAutoSave(): void {
    window.clearTimeout(this.sandboxSaveTimer);
    this.sandboxSaveTimer = 0;
    this.sandboxSaveToken++;
  }

  private async initSandboxPersistence(restoreActive: boolean): Promise<void> {
    try {
      this.sandboxStorageBackend = await this.sandboxStore.getBackendKind();
      this.sandboxProjects = await this.sandboxStore.listProjects();
      const savedActiveId = await this.sandboxStore.getActiveProjectId();
      if (!restoreActive) {
        this.activeSandboxProjectId = null;
        if (this.explicitUrlTemplate) {
          this.initialSandboxRestored = true;
        }
        if (this.mode === 'sandbox') {
          this.renderMission();
        }
        return;
      }
      if (!this.initialSandboxRestored && this.mode === 'sandbox') {
        this.initialSandboxRestored = true;
        const candidateId =
          (savedActiveId && this.sandboxProjects.some((p) => p.id === savedActiveId)
            ? savedActiveId
            : this.sandboxProjects[0]?.id) ?? null;
        if (candidateId) {
          await this.restoreSandboxProject(candidateId);
          return;
        }
      }
      if (!this.activeSandboxProjectId && savedActiveId && this.sandboxProjects.some((p) => p.id === savedActiveId)) {
        this.activeSandboxProjectId = savedActiveId;
      }
      if (this.mode === 'sandbox') {
        this.renderMission();
      }
    } catch {
      // Never crash app on storage failure
    }
  }

  private captureSandboxSaveInput(targetProjectId: string | null): SaveSandboxProjectInput {
    const existing = targetProjectId
      ? this.sandboxProjects.find((p) => p.id === targetProjectId)
      : undefined;
    const defaultName =
      this.customSandboxAsset?.name ??
      (isLevel(this.spec) ? pick(this.spec.titleZh, this.spec.titleEn) : pick(this.spec.nameZh, this.spec.nameEn));
    const projectName = existing?.name ?? defaultName;
    const customPackMeta: SandboxProjectCustomPackMeta | null = this.customSandboxAsset
      ? {
          id: this.customSandboxAsset.id,
          name: this.customSandboxAsset.name,
          source: this.customSandboxAsset.source ?? 'local',
          baseTemplateId: this.customSandboxAsset.baseTemplateId,
          ...(this.customSandboxAsset.armdSceneId ? { armdSceneId: this.customSandboxAsset.armdSceneId } : {}),
          ...(this.customSandboxAsset.armdBaseUrl ? { armdBaseUrl: this.customSandboxAsset.armdBaseUrl } : {}),
          ...(this.customSandboxAsset.targetLabel ? { targetLabel: this.customSandboxAsset.targetLabel } : {}),
          asset: cloneCustomSandboxAsset(this.customSandboxAsset) ?? undefined,
        }
      : null;
    const poseBindings: Record<string, ArmdPoseBinding> = {};
    for (const b of this.wizardPoseBindings ?? []) {
      if (b?.name) poseBindings[b.name] = { ...b };
    }
    return {
      ...(targetProjectId ? { id: targetProjectId } : {}),
      name: projectName,
      sceneId: this.spec.id,
      toolId: this.config.toolId,
      robot: this.config.robot ?? ('robot' in this.spec ? this.spec.robot : 'b601dm'),
      scene: { ...this.sandboxScene },
      speedScale: this.config.speedScale,
      linearSpeedMps: this.config.linearSpeedMps,
      keepoutActive: this.config.keepoutActive,
      collisionGuard: this.config.collisionGuard,
      blocks: this.sandboxBlocks.map((b) => ({ ...b })),
      customPackMeta,
      poseBindings,
    };
  }

  private scheduleSandboxAutoSave(): void {
    if (
      this.mode !== 'sandbox' ||
      isLevel(this.spec) ||
      this.restoringSandboxProject ||
      this.loading ||
      this.applyingAsset
    ) {
      return;
    }
    this.cancelPendingSandboxAutoSave();
    const saveToken = this.sandboxSaveToken;
    const captured = this.captureSandboxSaveInput(this.activeSandboxProjectId);
    this.sandboxSaveTimer = window.setTimeout(() => {
      void this.persistCapturedSandboxProject(captured, saveToken);
    }, 220);
  }

  private async persistCapturedSandboxProject(
    captured: SaveSandboxProjectInput,
    saveToken: number
  ): Promise<void> {
    if (
      saveToken !== this.sandboxSaveToken ||
      this.mode !== 'sandbox' ||
      isLevel(this.spec) ||
      this.restoringSandboxProject
    ) {
      return;
    }
    try {
      const saved = await this.sandboxStore.saveProject(captured);
      if (saveToken !== this.sandboxSaveToken || this.mode !== 'sandbox' || this.restoringSandboxProject) {
        return;
      }
      this.activeSandboxProjectId = saved.id;
      await this.sandboxStore.setActiveProjectId(saved.id);
      this.sandboxProjects = await this.sandboxStore.listProjects();
      if (!this.running && !this.slotPointerDown) {
        this.renderMission();
      }
    } catch (err) {
      this.loadError = err instanceof Error ? err.message : String(err);
      this.renderDock();
    }
  }

  private async finalizeSandboxProjectSwitch(
    tid: SandboxTemplateId,
    syncKeys: Array<keyof JobRunConfig>
  ): Promise<void> {
    this.recomputeSandboxKeepouts();
    this.pushViewportContext();
    this.pushParamPreview();
    this.refreshKeepouts();
    this.updateGhostPreview(SCENE_PREVIEWS[tid]?.sceneId ?? tid);
    await this.syncConfig(syncKeys, this.config);
    this.bumpWorkspaceRevision();
    this.renderDock();
    this.bridgeHandle?.emitEvent('stateChanged', this.getSandboxStateSnapshot());
  }

  private async restoreSandboxProject(projectId: string): Promise<void> {
    if (this.running || this.loading || this.applyingAsset) return;
    this.cancelPendingSandboxAutoSave();
    const proj = await this.sandboxStore.loadProject(projectId);
    if (!proj) return;
    this.restoringSandboxProject = true;
    try {
      if (this.mode !== 'sandbox') {
        this.mode = 'sandbox';
        this.header.setMode('sandbox');
      }
      this.sandboxPassedKey = null;
      this.sandboxActiveBlockIndex = null;
      this.sandboxFailedBlockId = null;
      this.sandboxFailedBlockIndex = null;
      this.invalidateResult();
      this.viewport?.showFailureFocus(null);
      if (proj.customPackMeta?.asset) {
        const val = validateCustomSandboxAsset(proj.customPackMeta.asset);
        if (val.ok) {
          await this.applyCustomSandboxAsset(val.asset);
        } else {
          this.customSandboxAsset = null;
        }
      } else {
        const tplSpec =
          SANDBOX_TEMPLATES.find((tp) => tp.id === proj.sceneId) ?? SANDBOX_TEMPLATES[0];
        if (this.spec.id !== tplSpec.id || this.customSandboxAsset) {
          await this.loadSpec(tplSpec, { skipRemoteActivate: this.isArmd });
        }
        if (!this.isArmd && this.warmingUp()) {
          await this.engineReadyPromise;
        }
      }
      const tid: SandboxTemplateId = isSandboxTemplateId(this.spec.id) ? this.spec.id : 'template_pcb';
      const nextScene = normalizeSandboxSceneForTemplate(tid, proj.scene ?? this.sandboxScene);
      const nextBlocks = proj.blocks.map((b) => ({ ...b }));
      const patch = blocksToJobConfigPatch(tid, nextBlocks, nextScene);
      this.sandboxScene = nextScene;
      this.sandboxBlocks = nextBlocks;
      this.sandboxExpandedBlockId = nextBlocks[0]?.id ?? null;
      this.config = {
        ...this.config,
        ...patch,
        programId: tid,
        robot: proj.robot,
        toolId: proj.toolId || this.config.toolId,
        ...(proj.speedScale !== undefined ? { speedScale: proj.speedScale } : {}),
        ...(proj.linearSpeedMps !== undefined ? { linearSpeedMps: proj.linearSpeedMps } : {}),
        ...(proj.keepoutActive !== undefined ? { keepoutActive: proj.keepoutActive } : {}),
        ...(proj.collisionGuard !== undefined ? { collisionGuard: proj.collisionGuard } : {}),
      };
      const restoredBindings = Object.values(proj.poseBindings ?? {});
      this.wizardPoseBindings = restoredBindings.length > 0 ? restoredBindings.map((b) => ({ ...b })) : null;
      this.activeSandboxProjectId = proj.id;
      await this.sandboxStore.setActiveProjectId(proj.id);
      this.sandboxProjects = await this.sandboxStore.listProjects();
      await this.finalizeSandboxProjectSwitch(tid, [
        'toolId',
        'robot',
        'speedScale',
        'linearSpeedMps',
        'keepoutActive',
        'collisionGuard',
        'sandboxBlocks',
        'sandboxScene',
        'sandboxWorkflow',
        'visionPreset',
        'visionPipeline',
        'policyEnabled',
        'viaPointZ',
        'pathMode',
        'dwellS',
        'ngSorting',
      ]);
    } catch {
      // Never crash on corrupt/stale project restore
    } finally {
      this.restoringSandboxProject = false;
    }
  }

  private async createNewSandboxProject(): Promise<void> {
    if (this.running || this.loading || this.applyingAsset || this.mode !== 'sandbox') return;
    this.cancelPendingSandboxAutoSave();
    const tid: SandboxTemplateId = isSandboxTemplateId(this.spec.id) ? this.spec.id : 'template_pcb';
    const tpl = SANDBOX_TEMPLATES.find((tItem) => tItem.id === tid) ?? SANDBOX_TEMPLATES[0];
    const hadCustomAsset = Boolean(this.customSandboxAsset);
    this.activeSandboxProjectId = null;
    this.wizardPoseBindings = null;
    this.customSandboxAsset = null;
    this.sandboxPassedKey = null;
    this.sandboxActiveBlockIndex = null;
    this.sandboxFailedBlockId = null;
    this.sandboxFailedBlockIndex = null;
    this.invalidateResult();
    this.viewport?.showFailureFocus(null);

    if (hadCustomAsset) {
      await this.loadSpec(tpl, { preserveOpToken: true, skipRemoteActivate: this.isArmd });
      if (!this.isArmd && this.warmingUp()) {
        await this.engineReadyPromise;
      }
    }

    this.sandboxScene = defaultSandboxSceneForTemplate(tid);
    this.sandboxBlocks = defaultBlocksForTemplate(tid);
    this.sandboxExpandedBlockId =
      this.sandboxBlocks.find((b) => b.kind === 'via' || b.kind === 'detect')?.id ??
      this.sandboxBlocks[0]?.id ??
      null;
    const patch = blocksToJobConfigPatch(tid, this.sandboxBlocks, this.sandboxScene);
    this.config = { ...tpl.initialConfig, ...patch, programId: tid };
    const nextIdx = this.sandboxProjects.length + 1;
    const name = `${pick(tpl.shortNameZh ?? tpl.nameZh, tpl.shortNameEn ?? tpl.nameEn)} #${nextIdx}`;
    try {
      const saved = await this.sandboxStore.saveProject({
        name,
        sceneId: tid,
        toolId: this.config.toolId,
        robot: this.config.robot ?? tpl.robot,
        scene: this.sandboxScene,
        speedScale: this.config.speedScale,
        linearSpeedMps: this.config.linearSpeedMps,
        keepoutActive: this.config.keepoutActive,
        collisionGuard: this.config.collisionGuard,
        blocks: this.sandboxBlocks,
        customPackMeta: null,
        poseBindings: {},
      });
      this.activeSandboxProjectId = saved.id;
      await this.sandboxStore.setActiveProjectId(saved.id);
      this.sandboxProjects = await this.sandboxStore.listProjects();
    } catch (err) {
      this.loadError = err instanceof Error ? err.message : String(err);
    }
    await this.finalizeSandboxProjectSwitch(tid, [
      'toolId',
      'robot',
      'sandboxBlocks',
      'sandboxScene',
      'sandboxWorkflow',
      'visionPreset',
      'visionPipeline',
      'policyEnabled',
      'viaPointZ',
      'pathMode',
      'dwellS',
      'ngSorting',
      'keepoutActive',
    ]);
  }

  private async deleteSandboxProject(projectId: string): Promise<void> {
    if (this.running || this.loading || this.applyingAsset) return;
    this.cancelPendingSandboxAutoSave();
    await this.sandboxStore.deleteProject(projectId);
    this.sandboxProjects = await this.sandboxStore.listProjects();
    if (this.activeSandboxProjectId === projectId) {
      this.activeSandboxProjectId = null;
      if (this.sandboxProjects.length > 0) {
        await this.restoreSandboxProject(this.sandboxProjects[0].id);
        return;
      }
      await this.sandboxStore.setActiveProjectId(null);
    }
    this.renderMission();
  }

  /**
   * Serializes scene loads: each call waits for the previous load to settle, and only the
   * most recent request runs to completion (older queued requests are skipped).
   */
  private loadSpec(
    spec: Spec,
    opts?: { preserveOpToken?: boolean; skipRemoteActivate?: boolean }
  ): Promise<void> {
    window.clearTimeout(this.commitTimer);
    if (!opts?.preserveOpToken) {
      this.cancelPendingSandboxAutoSave();
    }
    const token = ++this.loadToken;
    if (!opts?.preserveOpToken) {
      this.mutationToken++;
      this.bumpWorkspaceRevision();
    }
    const next = this.loadChain.then(() =>
      token === this.loadToken ? this.doLoadSpec(spec, token, opts) : undefined
    );
    this.loadChain = next.catch(() => {});
    return next;
  }

  private async doLoadSpec(
    spec: Spec,
    token: number,
    opts?: { skipRemoteActivate?: boolean }
  ): Promise<void> {
    if (this.running) await this.stop();
    if (this.runPromise) await this.runPromise.catch(() => {});
    const prevArmdSnapshot = this.isArmd && this.bundle ? this.captureWorkspaceSnapshot() : null;
    this.spec = spec;
    this.sandboxActiveBlockIndex = null;
    this.sandboxFailedBlockId = null;
    this.sandboxFailedBlockIndex = null;
    this.customSandboxAsset = null;
    this.customScenesPopoverOpen = false;
    this.sandboxPassedKey = null;
    if (!isLevel(spec)) {
      const tplId: SandboxTemplateId = isSandboxTemplateId(spec.id) ? spec.id : 'template_pcb';
      this.sandboxScene = defaultSandboxSceneForTemplate(tplId);
      this.sandboxBlocks = defaultBlocksForTemplate(tplId);
      this.sandboxExpandedBlockId =
        this.sandboxBlocks.find((b) => b.kind === 'via' || b.kind === 'detect')?.id ??
        this.sandboxBlocks[0]?.id ??
        null;
      const patch = blocksToJobConfigPatch(tplId, this.sandboxBlocks, this.sandboxScene);
      this.config = { ...spec.initialConfig, ...patch, programId: spec.id };
    } else {
      this.config = { ...spec.initialConfig, programId: spec.id };
    }
    this.hudLeft.classList.toggle('is-sandbox', !isLevel(spec));
    this.result = null;
    this.batch = null;
    this.batchProgress = 0;
    this.batchTotalRuns = BATCH_RUNS;
    this.batchNgSampledCount = 0;
    this.loading = true;
    this.loadError = null;
    this.updatePipVisibility();
    this.diag.show(null, spec.id);
    this.viewport?.showFailureFocus(null);
    this.viewport?.clearActualTrail();
    this.missionCollapsed = this.defaultMissionCollapsed();
    this.onboardingTour.syncForLevel(this.mode === 'campaign' && isLevel(spec) ? spec.index : null);
    this.syncOnboardingOpenSlotClass();
    // Desktop and tablet/split-screen windows: open the level's primary slot unless L1 tour is open; narrow phones stay collapsed over the 3D scene.
    const auto = isLevel(spec) ? spec.autoOpenSlot : undefined;
    const tourBlocksAutoSlot = isLevel(spec) && spec.index === 1 && this.onboardingTour.isOpen();
    const nextSlot =
      auto && window.innerWidth >= 520 && this.unlockedSlots().has(auto) && !tourBlocksAutoSlot ? auto : null;
    if (nextSlot && nextSlot === this.openSlot) {
      this.slotPointerDown = false;
      this.slotKey = '';
      this.renderSlot(true);
    } else {
      this.setSlotOpen(nextSlot, false);
    }
    this.syncOnboardingOpenSlotClass();
    this.renderDock();

    if (!this.isArmd) {
      await this.loadSpecWasm(spec, token);
      return;
    }
    try {
      const absBundleUrl = new URL(
        spec.bundlePath + (spec.bundlePath.includes('?') ? '' : `?v=${BUNDLE_ASSET_VERSION}`),
        this.baseUrl
      ).href;
      const bundle: BundleFile = await fetch(absBundleUrl).then((r) => {
        if (!r.ok) throw new Error(`Failed to load bundle: ${r.statusText}`);
        return r.json();
      });
      const bundleBase = new URL('./', absBundleUrl);
      bundleBase.search = new URL(absBundleUrl).search;
      bundle.bundle_url = bundleBase.href;
      if (token !== this.loadToken) return;

      await this.recycleStaticAdapter();
      if (token !== this.loadToken) return;
      await this.adapter.loadBundle(bundle, 42, {
        skipRemoteActivate: Boolean(opts?.skipRemoteActivate || this.isLiveHardwareBlockedForSpec(spec)),
      });
      if (token !== this.loadToken) return;
      this.bundle = bundle;
      this.baseKeepoutBoxes = this.extractKeepouts(bundle);
      this.recomputeSandboxKeepouts();

      const metas = await this.adapter.getGeomMetas();
      this.pushViewportContext();
      this.viewport.rebuildScene(metas);
      if (!this.isLiveHardwareBlockedForSpec(spec)) {
        await this.adapter.setConfig(this.config);
        this.applySnapshot(await this.adapter.getSnapshot());
      }
      this.refreshKeepouts();
      this.pushParamPreview();
      await this.refreshGhost();

      if (this.adapter.setCameraFrameProvider) {
        this.adapter.setCameraFrameProvider(
          spec.id === 'level5_policy'
            ? () => this.viewport.capturePolicyCamFrame()
            : spec.id === 'level8_assembly' || spec.id === 'template_module_assembly'
              ? () => this.viewport.captureWristCamFrame(224)
              : spec.id === 'level9_dual_cable' ||
                  spec.id === 'template_dual_cable' ||
                  bundle?.scene_id === 'dual_cable_routing'
                ? () => this.viewport.captureDualWristCamFrames(224)
                : null
        );
      }
      if (isLevel(spec)) recordFunnelEvent('level_start', { levelId: spec.id, toolId: this.config.toolId });
    } catch (err) {
      if (token === this.loadToken) {
        if (prevArmdSnapshot && this.bundle === prevArmdSnapshot.bundle) {
          const prevMode: AppMode = isLevel(prevArmdSnapshot.spec) ? 'campaign' : 'sandbox';
          this.mode = prevMode;
          this.header.setMode(prevMode);
          this.spec = prevArmdSnapshot.spec;
          this.config = prevArmdSnapshot.config;
          this.sandboxScene = prevArmdSnapshot.sandboxScene;
          this.sandboxBlocks = prevArmdSnapshot.sandboxBlocks;
          this.sandboxExpandedBlockId = prevArmdSnapshot.sandboxExpandedBlockId;
          this.customSandboxAsset = prevArmdSnapshot.customSandboxAsset;
          this.sandboxPassedKey = prevArmdSnapshot.sandboxPassedKey;
          this.result = prevArmdSnapshot.result;
          this.batch = prevArmdSnapshot.batch;
          this.batchProgress = prevArmdSnapshot.batchProgress;
          this.batchTotalRuns = prevArmdSnapshot.batchTotalRuns;
          this.batchNgSampledCount = prevArmdSnapshot.batchNgSampledCount;
          this.baseKeepoutBoxes = prevArmdSnapshot.baseKeepoutBoxes;
          this.keepoutBoxes = prevArmdSnapshot.keepoutBoxes;
          this.hudLeft.classList.toggle('is-sandbox', !isLevel(prevArmdSnapshot.spec));
          this.pushViewportContext();
        }
        this.loadError = `${t('loadFailed')}: ${(err as Error)?.message ?? err}`;
      }
    } finally {
      if (token === this.loadToken) {
        this.loading = false;
        this.engineReady = true;
        this.renderDock();
        this.pushParamPreview();
        this.refreshKeepouts();
        this.markBridgeReady();
      }
    }
  }

  /**
   * WASM load: with a baked preview the full workbench renders immediately and the bundle fetch +
   * MuJoCo hydration run on engineQueue; without one (SO-ARM101) the load waits for the engine.
   */
  private async loadSpecWasm(spec: Spec, token: number): Promise<void> {
    this.bundle = null;
    const preview = SCENE_PREVIEWS[spec.id];
    const absBundleUrl = new URL(
      spec.bundlePath + (spec.bundlePath.includes('?') ? '' : `?v=${BUNDLE_ASSET_VERSION}`),
      this.baseUrl
    ).href;
    const bundleFetch: Promise<BundleFile> = fetch(absBundleUrl).then((r) => {
      if (!r.ok) throw new Error(`Failed to load bundle: ${r.statusText}`);
      return r.json() as Promise<BundleFile>;
    });
    bundleFetch.catch(() => {}); // surfaced through the job below

    this.engineReady = false;
    if (preview) {
      this.loading = false;
      this.baseKeepoutBoxes = preview.keepoutBoxes as KeepoutBox[];
      this.recomputeSandboxKeepouts();
      this.previewToolIds = preview.toolIds.slice();
      this.pushViewportContext();
      this.viewport.rebuildScene(preview.metas);
      this.applySnapshot(getScenePreviewSnapshot(preview));
      this.refreshKeepouts();
      this.pushParamPreview();
      this.updateGhostPreview(preview.sceneId);
      this.renderDock();
      if (isLevel(spec)) recordFunnelEvent('level_start', { levelId: spec.id, toolId: this.config.toolId });
    } else {
      this.loading = true;
      this.baseKeepoutBoxes = [];
      this.recomputeSandboxKeepouts();
      this.previewToolIds = [];
      this.pushParamPreview();
      this.refreshKeepouts();
      this.renderDock();
    }

    const job = this.engineQueue.then(() => this.hydrateEngine(spec, token, absBundleUrl, bundleFetch, !preview));
    this.engineQueue = job.catch(() => {});
    this.engineReadyPromise = this.engineQueue;
    if (!preview) await this.engineQueue;
  }

  private async hydrateEngine(
    spec: Spec,
    token: number,
    absBundleUrl: string,
    bundleFetch: Promise<BundleFile>,
    blocking: boolean
  ): Promise<void> {
    const stale = () => token !== this.loadToken;
    if (stale()) return;
    try {
      const [bundle] = await Promise.all([bundleFetch, this.ensureAdapterInit()]);
      if (stale()) return;
      const bundleBase = new URL('./', absBundleUrl);
      bundleBase.search = new URL(absBundleUrl).search;
      bundle.bundle_url = bundleBase.href;
      await this.recycleStaticAdapter();
      if (stale()) return;
      await this.adapter.loadBundle(bundle, 42);
      if (stale()) return;
      this.bundle = bundle;
      this.baseKeepoutBoxes = this.extractKeepouts(bundle);
      this.recomputeSandboxKeepouts();
      await this.adapter.setConfig(this.config);
      if (stale()) return;
      const metas = await this.adapter.getGeomMetas();
      if (stale()) return;
      // A run clicked during warmup is still parked on engineReadyPromise, so swapping the preview
      // for the exact MuJoCo scene here cannot disturb an in-flight episode.
      this.pushViewportContext();
      this.viewport.rebuildScene(metas);
      this.applySnapshot(await this.adapter.getSnapshot());
      if (stale()) return;
      this.refreshKeepouts();
      this.pushParamPreview();
      if (this.adapter.setCameraFrameProvider) {
        this.adapter.setCameraFrameProvider(
          spec.id === 'level5_policy'
            ? () => this.viewport.capturePolicyCamFrame()
            : spec.id === 'level8_assembly' || spec.id === 'template_module_assembly'
              ? () => this.viewport.captureWristCamFrame(224)
              : spec.id === 'level9_dual_cable' ||
                  spec.id === 'template_dual_cable' ||
                  bundle?.scene_id === 'dual_cable_routing'
                ? () => this.viewport.captureDualWristCamFrames(224)
                : null
        );
      }
      this.engineReady = true;
      await this.refreshGhost();
      if (stale()) return;
      if (blocking && isLevel(spec)) recordFunnelEvent('level_start', { levelId: spec.id, toolId: this.config.toolId });
    } catch (err) {
      if (stale()) return;
      this.loadError = `${t('loadFailed')}: ${(err as Error)?.message ?? err}`;
      this.engineReady = false;
    } finally {
      if (!stale()) {
        this.loading = false;
        this.renderDock();
        this.pushParamPreview();
        this.refreshKeepouts();
        this.markBridgeReady();
      }
    }
  }

  private recomputeSandboxKeepouts(): void {
    const effective = computeEffectiveKeepoutBoxes({
      templateId: !isLevel(this.spec) && isSandboxTemplateId(this.spec.id) ? this.spec.id : null,
      baseKeepouts: this.baseKeepoutBoxes,
      sandboxScene: !isLevel(this.spec) && isSandboxTemplateId(this.spec.id) ? this.sandboxScene : null,
      customKeepouts: this.customSandboxAsset?.keepoutBoxes ?? this.config.customKeepoutBoxes ?? [],
      keepoutActive: true,
    });
    this.keepoutBoxes = effective.map((b) => ({
      name: b.name,
      min: [...(b.min_m ?? b.min)] as [number, number, number],
      max: [...(b.max_m ?? b.max)] as [number, number, number],
    }));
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
      robot: this.bundle?.robot ?? SCENE_PREVIEWS[s.id]?.robot ?? ('robot' in s ? s.robot : 'b601dm'),
      sceneId: this.bundle?.scene_id ?? SCENE_PREVIEWS[s.id]?.sceneId ?? s.id,
      // The worker hot-swaps to config.toolId on setConfig, so that is the tool carried in sim.
      toolId: this.config.toolId,
    });
  }

  private lastVisionPipMs = 0;
  private updatePipVisibility(): void {
    const id = this.spec.id;
    const pipe = resolveVisionPipeline(this.config);
    const visionActive = Boolean(this.config.policyEnabled) || pipe.detector !== 'none';
    const isL5 = id === 'level5_policy';
    const isActSingle = id === 'level8_assembly' || id === 'template_module_assembly';
    const isActDual = id === 'level9_dual_cable' || id === 'template_dual_cable';
    if (isActDual) {
      this.pip.setMode('act_dual');
      this.pip.setVisible(visionActive);
    } else if (isActSingle) {
      this.pip.setMode('act_single');
      this.pip.setVisible(visionActive);
    } else if (isL5) {
      this.pip.setMode('policy_l5');
      this.pip.setVisible(visionActive);
    } else {
      const tag =
        pipe.detector === 'aruco'
          ? 'AprilTag'
          : pipe.onnxServo
            ? 'YOLO · 追踪'
            : 'YOLO';
      this.pip.setMode('vision_detect', tag);
      this.pip.setVisible(visionActive);
      if (visionActive) this.refreshVisionPip(true);
    }
  }

  private refreshVisionPip(force = false): void {
    const id = this.spec.id;
    if (
      id === 'level5_policy' ||
      id === 'level8_assembly' ||
      id === 'template_module_assembly' ||
      id === 'level9_dual_cable' ||
      id === 'template_dual_cable'
    ) {
      return;
    }
    if (this.pip.root.hidden || !this.viewport) return;
    const now = performance.now();
    if (!force && now - this.lastVisionPipMs < 160) return;
    this.lastVisionPipMs = now;

    const pipe = resolveVisionPipeline(this.config);
    const isTag = pipe.detector === 'aruco';
    const targets: Array<{ geomHints: string[]; label: string; score?: number; color?: string }> =
      id.includes('coffee') || id === 'level1_coffee' || id === 'level2_speed'
        ? [
            { geomHints: ['cup'], label: isTag ? 'Tag #0' : 'cup', score: isTag ? undefined : 0.96, color: '#84cc16' },
            { geomHints: ['pod'], label: isTag ? 'Tag #1' : 'pod', score: isTag ? undefined : 0.92, color: '#38bdf8' },
          ]
        : id.includes('pcb') || id === 'level3_pcb' || id === 'level4_inspection'
          ? [{ geomHints: ['pcb'], label: isTag ? 'AprilTag #0' : 'pcb', score: isTag ? undefined : 0.97, color: '#84cc16' }]
          : id.includes('screw')
            ? [{ geomHints: ['screw'], label: isTag ? 'Tag #0' : 'screw', score: isTag ? undefined : 0.94, color: '#facc15' }]
            : [{ geomHints: ['cube', 'block', 'target', 'object'], label: isTag ? 'Tag #0' : 'cube', score: isTag ? undefined : 0.95, color: '#84cc16' }];

    const preview = this.viewport.captureWristVisionPreview(160, targets);
    if (preview) {
      this.pip.paintVisionFrame(preview.frame, preview.boxes);
    }
  }

  private pushParamPreview(): void {
    this.viewport?.setParamPreview({
      openSlot: this.openSlot,
      sceneId: this.spec.id,
      config: this.config,
      controls: this.controlsFor(),
      running: this.running,
      isSandbox: !isLevel(this.spec),
      visionPreset: this.config.visionPreset,
      visionPipeline: resolveVisionPipeline(this.config),
      sandboxWorkflow: this.config.sandboxWorkflow,
    });
  }

  private refreshKeepouts(): void {
    if (!this.viewport) return;
    const showInactiveGhost =
      !this.running &&
      this.openSlot === 'safety' &&
      Boolean(this.controlsFor().keepoutToggle);
    this.viewport.setKeepoutBoxes(this.keepoutBoxes, this.config.keepoutActive, showInactiveGhost);
  }

  private hasInvalidToolPacksDeclaration(): boolean {
    return Boolean(
      this.bundle &&
        Object.prototype.hasOwnProperty.call(this.bundle, 'tool_packs') &&
        (!this.bundle.tool_packs ||
          typeof this.bundle.tool_packs !== 'object' ||
          Array.isArray(this.bundle.tool_packs))
    );
  }

  private hasDeclaredToolPacks(): boolean {
    return Boolean(
      this.bundle?.tool_packs &&
        typeof this.bundle.tool_packs === 'object' &&
        !Array.isArray(this.bundle.tool_packs)
    );
  }

  private hasInvalidToolSelection(): boolean {
    if (this.hasInvalidToolPacksDeclaration()) return true;
    if (!this.hasDeclaredToolPacks()) return false;
    const tools = this.availableTools();
    return tools.length === 0 || !tools.includes(this.config.toolId);
  }

  private availableTools(): string[] {
    if (this.hasInvalidToolPacksDeclaration()) {
      return [];
    }
    if (this.hasDeclaredToolPacks()) {
      return resolveCompatibleBundleTools(this.bundle, this.config.robot).map((entry) => entry.id);
    }
    if (!this.bundle && this.previewToolIds.length > 0) return this.previewToolIds;
    return [this.bundle?.tool_id ?? this.config.toolId];
  }

  // ------------------------------------------------------------------ config

  private onConfigChange(
    patch: Partial<JobRunConfig>,
    commit: boolean,
    replaceConfig = false
  ): void {
    if (this.running || this.loading || this.applyingAsset) return;
    const opToken = this.mutationToken;
    const prevConfig = this.config;
    let nextConfig: JobRunConfig = replaceConfig
      ? ({ ...patch, programId: this.spec.id } as JobRunConfig)
      : { ...this.config, ...patch, programId: this.spec.id };

    if (!isLevel(this.spec) && isSandboxTemplateId(this.spec.id) && !('sandboxBlocks' in patch)) {
      const slotHint: LoadoutSlotId =
        this.openSlot ??
        ('visionPreset' in patch || 'visionPipeline' in patch || 'policyEnabled' in patch
          ? 'vision'
          : 'ngSorting' in patch || 'keepoutActive' in patch || 'collisionGuard' in patch
            ? 'safety'
            : 'toolId' in patch
              ? 'tool'
              : 'motion');
      this.sandboxBlocks = syncBlocksFromSlotPatch(
        this.spec.id,
        this.sandboxBlocks,
        slotHint,
        patch
      );
      const derived = blocksToJobConfigPatch(
        this.spec.id,
        this.sandboxBlocks,
        this.sandboxScene
      );
      nextConfig = {
        ...nextConfig,
        sandboxBlocks: this.sandboxBlocks.map((b) => ({ ...b })) as BaseSandboxBlock[],
        sandboxScene: { ...this.sandboxScene },
        sandboxWorkflow: derived.sandboxWorkflow,
        pathMode: derived.pathMode,
        onNg: derived.onNg,
      };
      if (!('keepoutActive' in patch)) {
        nextConfig.keepoutActive = replaceConfig
          ? Boolean(derived.keepoutActive ?? prevConfig.keepoutActive)
          : prevConfig.keepoutActive;
      }
    }

    this.config = nextConfig;
    this.updatePipVisibility();
    const keys: Array<keyof JobRunConfig> = replaceConfig
      ? Array.from(
          new Set<keyof JobRunConfig>([
            ...(Object.keys(patch) as Array<keyof JobRunConfig>),
            'sandboxWorkflow',
            'sandboxScene',
            'sandboxBlocks',
            'viaPointZ',
            'dwellS',
            'ngSorting',
            'visionPreset',
            'visionPipeline',
            'keepoutActive',
          ])
        )
      : (Object.keys(patch) as Array<keyof JobRunConfig>);
    if (keys.includes('toolId')) this.pushViewportContext();
    this.pushParamPreview();
    if (keys.includes('keepoutActive')) this.refreshKeepouts();
    const affectsGhost =
      keys.some((k) => GHOST_KEYS.includes(k)) ||
      keys.includes('visionPreset') ||
      keys.includes('visionPipeline');
    if (!commit) {
      // Slider drag: preview the ghost path without re-rendering the dock
      if (affectsGhost) {
        const sceneId = SCENE_PREVIEWS[this.spec.id]?.sceneId ?? this.spec.id;
        this.updateGhostPreview(sceneId);
      }
      window.clearTimeout(this.commitTimer);
      this.commitTimer = window.setTimeout(() => {
        if (
          this.running ||
          this.loading ||
          this.applyingAsset ||
          opToken !== this.mutationToken
        ) {
          return;
        }
        void this.syncConfig(keys);
      }, 120);
      return;
    }
    window.clearTimeout(this.commitTimer);
    if (affectsGhost) {
      const sceneId = SCENE_PREVIEWS[this.spec.id]?.sceneId ?? this.spec.id;
      this.updateGhostPreview(sceneId);
    }
    this.sandboxFailedBlockId = null;
    this.sandboxFailedBlockIndex = null;
    this.invalidateResult();
    this.viewport.showFailureFocus(null);
    void this.syncConfig(keys).then(() => {
      if (opToken !== this.mutationToken || this.applyingAsset) return;
      this.bumpWorkspaceRevision();
      this.renderDock();
      if (!isLevel(this.spec)) {
        this.bridgeHandle?.emitEvent('stateChanged', this.getSandboxStateSnapshot());
        this.scheduleSandboxAutoSave();
      }
    });
    this.renderDock();
  }

  private async onSandboxWorkbenchChange(
    nextBlocks: SandboxBlock[],
    nextScene: SandboxSceneSpec
  ): Promise<void> {
    if (
      this.running ||
      this.loading ||
      this.applyingAsset ||
      isLevel(this.spec) ||
      !isSandboxTemplateId(this.spec.id)
    ) {
      return;
    }
    const tplId = this.spec.id;
    const normalizedScene = normalizeSandboxSceneForTemplate(tplId, nextScene);
    const clonedBlocks = nextBlocks.map((b) => ({ ...b }));
    this.sandboxScene = normalizedScene;
    this.sandboxBlocks = clonedBlocks;
    if (
      this.sandboxExpandedBlockId &&
      !clonedBlocks.some((b) => b.id === this.sandboxExpandedBlockId)
    ) {
      this.sandboxExpandedBlockId = clonedBlocks[0]?.id ?? null;
    }

    const patch = blocksToJobConfigPatch(tplId, clonedBlocks, normalizedScene);
    this.config = { ...this.config, ...patch, programId: this.spec.id };
    this.updatePipVisibility();

    this.recomputeSandboxKeepouts();
    this.pushParamPreview();
    this.refreshKeepouts();
    const sceneId = SCENE_PREVIEWS[this.spec.id]?.sceneId ?? this.spec.id;
    this.updateGhostPreview(sceneId);
    this.sandboxFailedBlockId = null;
    this.sandboxFailedBlockIndex = null;
    this.invalidateResult();
    this.viewport.showFailureFocus(null);
    this.renderDock();

    const keys: Array<keyof JobRunConfig> = [
      'sandboxBlocks',
      'sandboxScene',
      'sandboxWorkflow',
      'visionPreset',
      'visionPipeline',
      'policyEnabled',
      'viaPointZ',
      'pathMode',
      'dwellS',
      'ngSorting',
      'onNg',
      'keepoutActive',
    ];
    await this.syncConfig(keys);
    this.bumpWorkspaceRevision();
    this.renderDock();
    this.bridgeHandle?.emitEvent('stateChanged', this.getSandboxStateSnapshot());
    this.scheduleSandboxAutoSave();
  }

  /** Engine still hydrating behind the preview (WASM only): config lives in this.config until loadBundle. */
  private warmingUp(): boolean {
    return !this.isArmd && !this.engineReady;
  }

  private async syncConfig(
    keys: Array<keyof JobRunConfig>,
    configOverride?: JobRunConfig
  ): Promise<void> {
    const cfg = configOverride ?? this.config;
    if (this.warmingUp()) {
      // hydrateEngine() applies this.config right after loadBundle
      if (!configOverride || configOverride === this.config) {
        this.refreshKeepouts();
        await this.refreshGhost();
      }
      return;
    }
    await this.adapter.setConfig(cfg);
    if (!configOverride || configOverride === this.config) {
      if (keys.includes('keepoutActive') || keys.includes('customKeepoutBoxes')) {
        this.refreshKeepouts();
      }
      if (keys.some((k) => GHOST_KEYS.includes(k))) await this.refreshGhost();
    }
  }

  private updateGhostPreview(sceneId: string, idealOverride?: Array<[number, number, number]>): void {
    if (!isLevel(this.spec) && isSandboxTemplateId(this.spec.id)) {
      const basePts = getSandboxBasePoints(this.spec.id);
      const ideal = computeSandboxGhostTrajectory(
        this.spec.id,
        this.sandboxBlocks,
        this.sandboxScene,
        this.config,
        basePts
      );
      const dyn =
        idealOverride && idealOverride.length >= 2
          ? idealOverride
          : computeSandboxDynamicTrajectory(
              this.spec.id,
              this.sandboxBlocks,
              this.sandboxScene,
              this.config,
              basePts
            );
      this.viewport.updateGhostTrajectory(ideal, dyn);
      return;
    }
    const ideal =
      idealOverride && !sceneId.includes('level3')
        ? idealOverride
        : computePreviewGhostTrajectory(sceneId, this.config);
    const dyn = computePreviewDynamicTrajectory(sceneId, this.config);
    this.viewport.updateGhostTrajectory(ideal, dyn);
  }

  private async refreshGhost(): Promise<void> {
    const sceneId = SCENE_PREVIEWS[this.spec.id]?.sceneId ?? this.spec.id;
    if (this.warmingUp()) {
      this.updateGhostPreview(sceneId);
      return;
    }
    if (!this.adapter.getGhostTrajectory) return;
    const points = await this.adapter.getGhostTrajectory(this.config);
    this.updateGhostPreview(sceneId, points);
  }

  private applyRecommended(): void {
    if (this.running || this.loading || this.applyingAsset) return;
    const s = this.spec;
    if (isLevel(s)) {
      this.onConfigChange({ ...s.recommendedConfig }, true);
      return;
    }
    const tplId: SandboxTemplateId = isSandboxTemplateId(s.id) ? s.id : 'template_pcb';
    this.sandboxScene = defaultSandboxSceneForTemplate(tplId);
    this.sandboxBlocks = defaultBlocksForTemplate(tplId);
    this.sandboxExpandedBlockId =
      this.sandboxBlocks.find((b) => b.kind === 'via' || b.kind === 'detect')?.id ??
      this.sandboxBlocks[0]?.id ??
      null;
    const patch = blocksToJobConfigPatch(tplId, this.sandboxBlocks, this.sandboxScene);
    this.recomputeSandboxKeepouts();
    const customKeepouts = this.customSandboxAsset?.keepoutBoxes?.map((b) => ({
      name: b.name,
      min: [...(b.min_m ?? b.min)] as [number, number, number],
      max: [...(b.max_m ?? b.max)] as [number, number, number],
    }));
    const recommendedCfg: JobRunConfig = {
      ...s.initialConfig,
      ...patch,
      robot: this.customSandboxAsset?.robot ?? s.robot,
      toolId: s.defaultTool,
      ...(customKeepouts?.length
        ? { customKeepoutBoxes: customKeepouts, keepoutActive: true }
        : {}),
      ...(this.customSandboxAsset?.requiredHardwareIo
        ? { requiredHardwareIo: [...this.customSandboxAsset.requiredHardwareIo] }
        : {}),
    };
    this.onConfigChange(recommendedCfg, true, true);
  }

  private invalidateResult(): void {
    this.result = null;
    this.batch = null;
    this.batchProgress = 0;
    this.batchTotalRuns = BATCH_RUNS;
    this.batchNgSampledCount = 0;
    this.viewport?.clearActualTrail();
    this.diag.show(null, this.spec.id);
  }

  // ------------------------------------------------------------------ runs

  private syncSandboxBlockProgressDom(): void {
    const cards = this.missionSlot.querySelectorAll<HTMLElement>('[data-testid="sandbox-block-card"]');
    for (const card of Array.from(cards)) {
      const idx = Number(card.dataset.blockIndex);
      card.classList.toggle('is-running', this.sandboxActiveBlockIndex === idx);
    }
  }

  private applySnapshot(snap: SimSnapshot | null): void {
    if (!snap) return;
    this.lastSnap = snap;
    this.viewport.updateSnapshot(snap);
    if (snap.policyDebug) this.pip.setDebug(snap.policyDebug);
    this.refreshVisionPip(false);
    if (!isLevel(this.spec) && this.running) {
      const snapWithBlock = snap as SimSnapshot & {
        blockProgress?: { blockIndex?: number };
      };
      const rawIdx =
        snapWithBlock.blockProgress?.blockIndex !== undefined
          ? snapWithBlock.blockProgress.blockIndex
          : snap.io?.block_index !== undefined
            ? Number(snap.io.block_index)
            : undefined;
      const blockIdx =
        typeof rawIdx === 'number' && Number.isFinite(rawIdx) ? rawIdx : null;
      if (blockIdx !== this.sandboxActiveBlockIndex) {
        this.sandboxActiveBlockIndex = blockIdx;
        this.syncSandboxBlockProgressDom();
      }
    }
    this.renderHud();
  }

  private isLiveHardwareBlockedForSpec(spec: Spec = this.spec): boolean {
    return isLiveArmMotionBlockedForLevel(this.isArmd, spec.id) && isLevel(spec);
  }

  private getL7ChecklistState(): L7RehearsalChecklistState {
    return {
      pinUnlockedAndLocked: this.l7RehearsalState.pinPhase === 'done',
      leaseAcquiredAndReleased: this.l7RehearsalState.leasePhase === 'done',
      speedWithinCap: (this.config.speedScale ?? 0.3) <= 0.3,
      faultTriagePassed: this.l7RehearsalState.faultDone,
      posePreflightPassed: this.l7RehearsalState.preflightDone,
    };
  }

  private async runCycle(seed = 42): Promise<EpisodeRunResult | null> {
    if (this.running || this.loading || this.applyingAsset) return null;
    if (this.hasInvalidToolSelection()) {
      const blockedRes: EpisodeRunResult = {
        success: false,
        code: 'INVALID_COMMAND',
        message: pick(
          '当前包未包含有效的兼容工具配置，已禁用运行。',
          'Execution disabled: bundle declared tool_packs with no valid compatible tool.'
        ),
        cycleTimeS: 0,
        simTimeS: 0,
        stagesCompleted: {},
        collisionOccurred: false,
        torqueHoldOccurred: false,
        finalIo: {},
      };
      this.result = blockedRes;
      this.afterResult(blockedRes);
      return blockedRes;
    }
    if (this.isLiveHardwareBlockedForSpec()) {
      const blockedRes: EpisodeRunResult = {
        success: false,
        code: 'INVALID_COMMAND',
        message: pick(
          'Level 7 仅限本地安全预演，禁止在 ?mode=armd 下驱动真机。请切回 WASM 仿真或使用沙盒真机向导。',
          'Level 7 is a pre-hardware rehearsal only; live hardware execution is blocked in ?mode=armd.'
        ),
        cycleTimeS: 0,
        simTimeS: 0,
        stagesCompleted: {},
        collisionOccurred: false,
        torqueHoldOccurred: false,
        finalIo: {},
      };
      this.result = blockedRes;
      this.afterResult(blockedRes);
      return blockedRes;
    }
    this.running = true;
    this.sandboxActiveBlockIndex = null;
    this.sandboxFailedBlockId = null;
    this.sandboxFailedBlockIndex = null;
    this.warmupAbort = false;
    // keep the scene (pick, scan cone, reticle) unobstructed while the cycle runs
    this.setSlotOpen(null, false);
    this.pushParamPreview();
    this.refreshKeepouts();
    if (window.innerWidth < 768 && !this.missionCollapsed) {
      this.missionCollapsed = true;
      this.renderMission();
    }
    this.invalidateResult();
    this.viewport.showFailureFocus(null);
    this.renderDock();
    if (this.warmingUp()) {
      await this.engineReadyPromise;
      if (this.warmupAbort || !this.engineReady || this.loadError || !this.running) {
        this.warmupAbort = false;
        this.running = false;
        this.sandboxActiveBlockIndex = null;
        this.pushParamPreview();
        this.refreshKeepouts();
        this.renderDock();
        return null;
      }
    }
    this.bridgeHandle?.emitEvent('runStarted', { templateId: this.spec.id, seed });
    let res: EpisodeRunResult;
    try {
      if (!this.isArmd) await this.adapter.reset(seed);
      await this.adapter.setConfig(this.config);
      this.viewport.clearActualTrail();
      res = await this.adapter.runCycle((snap) => this.applySnapshot(snap));
      if (isLevel(this.spec)) {
        res = evaluateLevelPass(this.spec, res, this.config, {
          l7Rehearsal: this.spec.id === 'level7_safety' ? this.getL7ChecklistState() : undefined,
        });
      }
      this.applySnapshot(await this.adapter.getSnapshot());
    } catch (err) {
      res = this.errorResult(err);
    }
    this.running = false;
    this.sandboxActiveBlockIndex = null;
    if (!isLevel(this.spec) && !res.success) {
      this.sandboxFailedBlockId = res.failedBlockId ?? null;
      this.sandboxFailedBlockIndex =
        typeof res.failedBlockIndex === 'number' ? res.failedBlockIndex : null;
    }
    this.result = res;
    this.afterResult(this.result);
    this.bridgeHandle?.emitEvent('runCompleted', this.result);
    return this.result;
  }

  private async runBatch(count = BATCH_RUNS): Promise<void> {
    if (this.running || this.loading || this.applyingAsset || !this.adapter.runBatch) return;
    if (this.hasInvalidToolSelection() || this.isLiveHardwareBlockedForSpec()) return;
    const safeCount = typeof count === 'number' && Number.isFinite(count) ? count : BATCH_RUNS;
    const totalRuns = Math.min(50, Math.max(1, Math.round(safeCount)));
    this.running = true;
    this.sandboxActiveBlockIndex = null;
    this.sandboxFailedBlockId = null;
    this.sandboxFailedBlockIndex = null;
    this.warmupAbort = false;
    this.setSlotOpen(null, false);
    this.pushParamPreview();
    this.refreshKeepouts();
    this.invalidateResult();
    this.batchTotalRuns = totalRuns;
    this.viewport.showFailureFocus(null);
    this.renderDock();
    if (this.warmingUp()) {
      await this.engineReadyPromise;
      if (this.warmupAbort || !this.engineReady || this.loadError || !this.running) {
        this.warmupAbort = false;
        this.running = false;
        this.sandboxActiveBlockIndex = null;
        this.pushParamPreview();
        this.refreshKeepouts();
        this.renderDock();
        return;
      }
    }
    try {
      await this.adapter.setConfig(this.config);
      const batch = await this.adapter.runBatch(totalRuns, (i) => {
        this.batchProgress = i + 1;
        this.renderBatchProgress();
      });
      const ngSampledRuns = batch.results.filter((r) =>
        Boolean(r.telemetry?.isNgSampled || r.finalIo?.ng_sampled || r.finalIo?.board_ng)
      );
      const ngSortedCorrect = ngSampledRuns.filter((r) =>
        Boolean(r.telemetry?.ngSortedCorrectly || r.stagesCompleted?.ng_bin)
      ).length;
      this.batchNgSampledCount = ngSampledRuns.length;
      if (ngSampledRuns.length > 0) {
        batch.ngSortedCorrectly = ngSortedCorrect;
      }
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
      this.bridgeHandle?.emitEvent('batchCompleted', batch);
    } catch (err) {
      this.result = this.errorResult(err);
    }
    this.running = false;
    this.sandboxActiveBlockIndex = null;
    this.viewport.clearActualTrail();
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
    this.sandboxActiveBlockIndex = null;
    const s = this.spec;
    const resolved = res.success ? res : ensureFailureVisual(res, s.id, this.config, this.lastSnap?.tcp);
    this.result = resolved;
    if (resolved.code === 'LEASE_BUSY') this.armd?.markLeaseBusy(this.lastSnap?.leaseHolder);
    const uph = resolved.cycleTimeS > 0 ? Math.round(3600 / resolved.cycleTimeS) : 0;
    if (isLevel(s)) {
      if (resolved.success) {
        this.passed.add(s.id);
        try {
          localStorage.setItem(PROGRESS_KEY, JSON.stringify([...this.passed]));
        } catch (_) {
          // storage unavailable
        }
        this.missionCollapsed = true;
        this.renderMission();
        recordFunnelEvent('level_pass', { levelId: s.id, estimatedUph: uph, toolId: this.config.toolId });
      } else {
        recordFunnelEvent('level_fail', { levelId: s.id, failureCode: resolved.code ?? undefined, toolId: this.config.toolId });
      }
    } else {
      if (resolved.success) {
        this.sandboxPassedKey = this.currentSandboxPassKey();
      }
      recordFunnelEvent('sandbox_complete', {
        levelId: s.id,
        estimatedUph: uph,
        toolId: this.config.toolId,
        metadata: this.batch ? { runs: this.batch.runs, passed: this.batch.passed } : { runs: 1 },
      });
    }
    const faults = this.faultSlots();
    this.diag.show(resolved, s.id, { config: this.config, faultSlots: faults });
    this.viewport.showFailureFocus(!resolved.success && !this.batch ? (resolved.failureVisual ?? null) : null);
    if (!resolved.success && !this.batch && isLevel(s) && window.innerWidth >= 520) {
      const unlocked = this.unlockedSlots();
      const targetSlot =
        SLOT_IDS.find((id) => unlocked.has(id) && faults.has(id)) ??
        (s.autoOpenSlot && unlocked.has(s.autoOpenSlot) ? s.autoOpenSlot : null);
      if (targetSlot) this.setSlotOpen(targetSlot, false);
    }
    this.renderDock();
    this.pushParamPreview();
    this.refreshKeepouts();
  }

  private async stop(): Promise<void> {
    if (this.warmingUp()) {
      // nothing is executing yet: cancel a run parked on engineReadyPromise instead of poking the worker
      if (this.running) this.warmupAbort = true;
      return;
    }
    await this.adapter.stop().catch(() => {});
  }

  private async reset(seed = 42): Promise<void> {
    this.sandboxActiveBlockIndex = null;
    this.sandboxFailedBlockId = null;
    this.sandboxFailedBlockIndex = null;
    this.viewport.showFailureFocus(null);
    if (this.warmingUp()) {
      // Engine not loaded yet: re-show the preview pose and cancel any run waiting for warmup
      if (this.running) this.warmupAbort = true;
      const preview = SCENE_PREVIEWS[this.spec.id];
      if (preview) this.applySnapshot(getScenePreviewSnapshot(preview));
      this.invalidateResult();
      this.renderDock();
      this.pushParamPreview();
      this.refreshKeepouts();
      return;
    }
    if (this.running) await this.stop();
    if (this.runPromise) await this.runPromise.catch(() => {});
    if (!this.isArmd) {
      await this.adapter.reset(seed);
      this.applySnapshot(await this.adapter.getSnapshot());
    }
    this.invalidateResult();
    this.renderDock();
    this.pushParamPreview();
    this.refreshKeepouts();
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

  private currentSandboxPassKey(): string {
    return JSON.stringify([
      this.spec.id,
      this.config.toolId,
      this.config.speedScale,
      this.config.linearSpeedMps,
      this.config.keepoutActive,
      this.config.collisionGuard,
      this.config.policyEnabled,
      this.sandboxScene,
      this.sandboxBlocks,
      this.customSandboxAsset ?? null,
    ]);
  }

  private isSandboxPassed(): boolean {
    return (
      !isLevel(this.spec) &&
      this.sandboxPassedKey !== null &&
      this.sandboxPassedKey === this.currentSandboxPassKey()
    );
  }

  private async applyCustomSandboxAsset(
    rawAsset: CustomSandboxAssetV1,
    expectedRevision?: number
  ): Promise<void> {
    if (this.running || this.loading || this.applyingAsset) {
      throw new BridgeRpcError('BUSY', 'Cannot apply custom asset while simulation is running or loading.');
    }
    this.cancelPendingSandboxAutoSave();
    if (expectedRevision !== undefined && expectedRevision !== this.workspaceRevision) {
      throw new BridgeRpcError('CONFLICT', 'Workspace changed before custom asset could be applied.');
    }
    const asset = cloneCustomSandboxAsset(rawAsset);
    if (!asset) {
      throw new Error('Invalid custom asset.');
    }
    const targetTpl = getTemplate(asset.baseTemplateId) ?? SANDBOX_TEMPLATES[0];
    const prev = this.captureWorkspaceSnapshot();

    const opToken = ++this.mutationToken;
    const staleOp = () => opToken !== this.mutationToken;
    window.clearTimeout(this.commitTimer);
    this.applyingAsset = true;
    const specChanged = this.mode !== 'sandbox' || this.spec.id !== targetTpl.id;

    try {
      if (specChanged) {
        this.mode = 'sandbox';
        this.header.setMode('sandbox');
        await this.loadSpec(targetTpl, {
          preserveOpToken: true,
          skipRemoteActivate: this.isArmd,
        });
      }
      if (staleOp()) {
        throw new BridgeRpcError('CONFLICT', 'Superseded by a newer workspace action.');
      }
      if (!this.isArmd && this.warmingUp()) {
        await this.engineReadyPromise;
      }
      if (staleOp()) {
        throw new BridgeRpcError('CONFLICT', 'Superseded by a newer workspace action.');
      }
      if (this.loadError) {
        throw new Error(this.loadError);
      }

      const armdBundle = getArmdBundlePayload(rawAsset) ?? getArmdBundlePayload(asset);
      if (
        !this.isArmd &&
        armdBundle &&
        armdBundle.composedXml &&
        (armdBundle.sceneDigest ||
          armdBundle.toolDigest ||
          armdBundle.assets?.length ||
          armdBundle.sceneAssets?.length ||
          armdBundle.toolAssets?.length)
      ) {
        const allEntries = [
          ...(armdBundle.sceneAssets ?? []),
          ...(armdBundle.toolAssets ?? []),
          ...(armdBundle.assets ?? []),
        ];
        const hydratedEntries = [];
        const assetClient = asset.armdBaseUrl ? new ArmdLiveAdapter() : null;
        if (assetClient && asset.armdBaseUrl) {
          assetClient.configureEndpoint(asset.armdBaseUrl);
        }
        const sceneIdForFetch = asset.armdSceneId || armdBundle.activeScene || asset.id;
        const toolIdForFetch = armdBundle.activeTool || asset.toolId || 'default';
        const seenEntryKeys = new Set<string>();
        const fetchCache = new Map<string, Promise<Uint8Array>>();
        for (const entry of allEntries) {
          const kind: 'scene' | 'tool' = entry.kind === 'tool' ? 'tool' : 'scene';
          const dedupeKey = `${kind}:${entry.path}`;
          if (seenEntryKeys.has(dedupeKey)) {
            continue;
          }
          seenEntryKeys.add(dedupeKey);
          if (entry.bytes || entry.base64 !== undefined || entry.text !== undefined) {
            hydratedEntries.push({ ...entry, kind });
            continue;
          }
          if (assetClient) {
            const packId = kind === 'tool' ? toolIdForFetch : sceneIdForFetch;
            const cacheKey = `${kind}:${packId}:${entry.path}`;
            let pendingFetch = fetchCache.get(cacheKey);
            if (!pendingFetch) {
              pendingFetch = assetClient.fetchSandboxPackAsset(kind, packId, entry.path);
              fetchCache.set(cacheKey, pendingFetch);
            }
            const bytes = await pendingFetch;
            if (staleOp()) {
              throw new BridgeRpcError('CONFLICT', 'Superseded by a newer workspace action.');
            }
            hydratedEntries.push({ ...entry, kind, bytes });
          } else {
            hydratedEntries.push({ ...entry, kind });
          }
        }
        const wasmBundle = buildArmdWasmBundle({
          asset,
          bundleData: armdBundle,
          fetchedAssets: hydratedEntries,
        });
        await this.adapter.loadBundle(wasmBundle, 42);
        if (staleOp()) {
          throw new BridgeRpcError('CONFLICT', 'Superseded by a newer workspace action.');
        }
        this.bundle = wasmBundle;
        this.baseKeepoutBoxes = this.extractKeepouts(wasmBundle);
        const metas = await this.adapter.getGeomMetas();
        this.viewport.rebuildScene(metas);
      }

      const nextScene = normalizeSandboxSceneForTemplate(
        targetTpl.id,
        asset.scene ? { ...this.sandboxScene, ...asset.scene } : this.sandboxScene
      );
      let nextBlocks: SandboxBlock[] = asset.blocks
        ? (asset.blocks.map((b) => ({ ...b })) as SandboxBlock[])
        : defaultBlocksForTemplate(targetTpl.id);
      if (asset.targetLabel) {
        nextBlocks = nextBlocks.map((b) =>
          b.kind === 'detect' && !b.targetLabel ? { ...b, targetLabel: asset.targetLabel } : b
        );
      }

      const patch = blocksToJobConfigPatch(targetTpl.id, nextBlocks, nextScene);
      const nextCustomKeepouts = asset.keepoutBoxes?.length
        ? asset.keepoutBoxes.map((b) => ({
            name: b.name,
            min: [...(b.min_m ?? b.min)] as [number, number, number],
            max: [...(b.max_m ?? b.max)] as [number, number, number],
          }))
        : undefined;
      const nextCfg: JobRunConfig = {
        ...this.config,
        ...patch,
        programId: targetTpl.id,
        robot: asset.robot,
        toolId: asset.toolId || this.config.toolId,
        sandboxScene: nextScene,
        sandboxBlocks: nextBlocks as BaseSandboxBlock[],
        keepoutActive: nextCustomKeepouts
          ? true
          : Boolean(patch.keepoutActive ?? this.config.keepoutActive),
      };
      if (nextCustomKeepouts) {
        nextCfg.customKeepoutBoxes = nextCustomKeepouts;
      } else {
        delete nextCfg.customKeepoutBoxes;
      }
      if (asset.requiredHardwareIo !== undefined) {
        nextCfg.requiredHardwareIo = [...asset.requiredHardwareIo];
      } else {
        delete nextCfg.requiredHardwareIo;
      }

      // Validate merged keepout budget BEFORE mutating app state or calling setConfig
      computeEffectiveKeepoutBoxes({
        templateId: targetTpl.id,
        baseKeepouts: this.baseKeepoutBoxes,
        sandboxScene: nextScene,
        customKeepouts: nextCustomKeepouts ?? [],
        keepoutActive: true,
      });

      await this.syncConfig(
        [
          'robot',
          'toolId',
          'requiredHardwareIo',
          'keepoutActive',
          'customKeepoutBoxes',
          'sandboxBlocks',
          'sandboxScene',
          'sandboxWorkflow',
          'visionPreset',
          'visionPipeline',
          'policyEnabled',
          'viaPointZ',
          'pathMode',
          'dwellS',
          'ngSorting',
        ],
        nextCfg
      );
      if (staleOp()) {
        throw new BridgeRpcError('CONFLICT', 'Superseded by a newer workspace action.');
      }

      this.customSandboxAsset = asset;
      this.upsertCustomSandboxScene(asset);
      this.customScenesPopoverOpen = false;
      this.sandboxPassedKey = null;
      this.sandboxScene = nextScene;
      this.sandboxBlocks = nextBlocks;
      this.sandboxExpandedBlockId =
        nextBlocks.find((b) => b.kind === 'detect' || b.kind === 'via')?.id ?? nextBlocks[0]?.id ?? null;
      this.config = nextCfg;

      this.updatePipVisibility();
      this.recomputeSandboxKeepouts();
      this.pushViewportContext();
      this.pushParamPreview();
      this.refreshKeepouts();
      const sceneId = SCENE_PREVIEWS[this.spec.id]?.sceneId ?? this.spec.id;
      this.updateGhostPreview(sceneId);
      await this.refreshGhost();
      this.invalidateResult();
      this.viewport.showFailureFocus(null);
      this.applyingAsset = false;
      this.renderDock();
      this.bumpWorkspaceRevision();
      this.bridgeHandle?.emitEvent('stateChanged', this.getSandboxStateSnapshot());
      this.scheduleSandboxAutoSave();
    } catch (err) {
      if (!staleOp()) {
        await this.restoreWorkspaceSnapshot(prev, err);
      }
      throw err;
    } finally {
      this.applyingAsset = false;
      this.renderDock();
    }
  }

  private async clearCustomSandboxAsset(): Promise<void> {
    if (this.running || this.loading || this.applyingAsset) {
      throw new BridgeRpcError('BUSY', 'Cannot clear custom asset while simulation is running or loading.');
    }
    this.cancelPendingSandboxAutoSave();
    if (
      !this.customSandboxAsset &&
      !(this.config.customKeepoutBoxes && this.config.customKeepoutBoxes.length > 0) &&
      !(this.config.requiredHardwareIo && this.config.requiredHardwareIo.length > 0)
    ) {
      return;
    }

    const clearedAssetId = this.customSandboxAsset?.id ?? null;
    const opToken = ++this.mutationToken;
    const staleOp = () => opToken !== this.mutationToken;
    window.clearTimeout(this.commitTimer);
    this.applyingAsset = true;
    try {
      if (!this.isArmd && this.warmingUp()) {
        await this.engineReadyPromise;
      }
      if (staleOp()) {
        throw new BridgeRpcError('CONFLICT', 'Superseded by a newer workspace action.');
      }

      if (!isLevel(this.spec) && isSandboxTemplateId(this.spec.id)) {
        const tplId = this.spec.id;
        const nextScene = defaultSandboxSceneForTemplate(tplId);
        const nextBlocks = defaultBlocksForTemplate(tplId);
        const patch = blocksToJobConfigPatch(tplId, nextBlocks, nextScene);
        const nextCfg: JobRunConfig = {
          ...this.config,
          ...patch,
          programId: tplId,
          robot: this.spec.robot,
          toolId: this.spec.defaultTool,
          sandboxScene: nextScene,
          sandboxBlocks: nextBlocks as BaseSandboxBlock[],
        };
        delete nextCfg.customKeepoutBoxes;
        delete nextCfg.requiredHardwareIo;

        await this.syncConfig(
          [
            'robot',
            'toolId',
            'requiredHardwareIo',
            'keepoutActive',
            'customKeepoutBoxes',
            'sandboxBlocks',
            'sandboxScene',
            'sandboxWorkflow',
            'visionPreset',
            'visionPipeline',
            'policyEnabled',
            'viaPointZ',
            'pathMode',
            'dwellS',
            'ngSorting',
          ],
          nextCfg
        );
        if (staleOp()) {
          throw new BridgeRpcError('CONFLICT', 'Superseded by a newer workspace action.');
        }

        this.customSandboxAsset = null;
        if (clearedAssetId) {
          this.customSandboxScenes = this.customSandboxScenes.filter((s) => s.id !== clearedAssetId);
        }
        this.customScenesPopoverOpen = false;
        this.sandboxPassedKey = null;
        this.sandboxScene = nextScene;
        this.sandboxBlocks = nextBlocks;
        this.sandboxExpandedBlockId =
          nextBlocks.find((b) => b.kind === 'via' || b.kind === 'detect')?.id ??
          nextBlocks[0]?.id ??
          null;
        this.config = nextCfg;
        this.updatePipVisibility();
        this.recomputeSandboxKeepouts();
        this.pushViewportContext();
        this.pushParamPreview();
        this.refreshKeepouts();
        const sceneId = SCENE_PREVIEWS[this.spec.id]?.sceneId ?? this.spec.id;
        this.updateGhostPreview(sceneId);
        await this.refreshGhost();
        this.sandboxFailedBlockId = null;
        this.sandboxFailedBlockIndex = null;
        this.invalidateResult();
        this.viewport.showFailureFocus(null);
        this.applyingAsset = false;
        this.renderDock();
      } else {
        const nextCfg: JobRunConfig = { ...this.config };
        delete nextCfg.customKeepoutBoxes;
        delete nextCfg.requiredHardwareIo;
        await this.syncConfig(['customKeepoutBoxes', 'requiredHardwareIo'], nextCfg);
        if (staleOp()) {
          throw new BridgeRpcError('CONFLICT', 'Superseded by a newer workspace action.');
        }
        this.customSandboxAsset = null;
        if (clearedAssetId) {
          this.customSandboxScenes = this.customSandboxScenes.filter((s) => s.id !== clearedAssetId);
        }
        this.customScenesPopoverOpen = false;
        this.sandboxPassedKey = null;
        this.config = nextCfg;
        this.recomputeSandboxKeepouts();
        this.refreshKeepouts();
        this.invalidateResult();
        this.applyingAsset = false;
        this.renderDock();
      }
      this.bumpWorkspaceRevision();
      this.bridgeHandle?.emitEvent('stateChanged', this.getSandboxStateSnapshot());
      this.scheduleSandboxAutoSave();
    } finally {
      this.applyingAsset = false;
      this.renderDock();
    }
  }

  private async removeCustomSandboxScene(sceneId: string): Promise<void> {
    if (this.running || this.loading || this.applyingAsset) return;
    if (this.customSandboxAsset?.id === sceneId) {
      await this.clearCustomSandboxAsset();
      return;
    }
    const next = this.customSandboxScenes.filter((s) => s.id !== sceneId);
    if (next.length === this.customSandboxScenes.length) return;
    this.customSandboxScenes = next;
    if (next.length <= 2) {
      this.customScenesPopoverOpen = false;
    }
    this.bumpWorkspaceRevision();
    this.renderNav();
    this.renderDock();
    this.bridgeHandle?.emitEvent('stateChanged', this.getSandboxStateSnapshot());
  }

  private openRealArmWizard(): void {
    if (isLevel(this.spec)) return;
    const openRev = this.workspaceRevision;
    openRealArmWizardModal({
      templateId: this.spec.id,
      config: this.config,
      bundle: this.bundle,
      scene: this.sandboxScene,
      blocks: this.sandboxBlocks as BaseSandboxBlock[],
      customAsset: cloneCustomSandboxAsset(this.customSandboxAsset),
      baseKeepoutBoxes: this.keepoutBoxes,
      sandboxPassed: this.isSandboxPassed(),
      defaultArmdUrl: this.lastArmdUrl ?? undefined,
      workspaceRevision: openRev,
      getCurrentWorkspaceRevision: () => this.workspaceRevision,
      registerRevisionInvalidator: (fn) => {
        this.wizardRevisionListeners.add(fn);
        return () => {
          this.wizardRevisionListeners.delete(fn);
        };
      },
      onArmdUrlChange: (url) => {
        if (this.lastArmdUrl !== url) {
          this.wizardPoseBindings = null;
        }
        this.lastArmdUrl = url;
      },
      onTargetLabelChange: (label) => {
        if (this.workspaceRevision !== openRev || this.running || this.loading || this.applyingAsset) {
          return;
        }
        const nextBlocks = this.sandboxBlocks.map((b) =>
          b.kind === 'detect' ? { ...b, targetLabel: label || undefined } : { ...b }
        );
        void this.onSandboxWorkbenchChange(nextBlocks, this.sandboxScene);
      },
      onExportZip: (poseBindings) => {
        if (this.workspaceRevision !== openRev) return;
        if (poseBindings && poseBindings.length > 0) {
          this.wizardPoseBindings = poseBindings.map((p) => ({ ...p }));
          this.scheduleSandboxAutoSave();
        }
        this.exportZip(true, poseBindings);
      },
    });
  }

  private exportZip(force = false, poseBindings?: ArmdPoseBinding[]): void {
    if (!force && (!this.reportReady() || !this.result)) return;
    const fallbackResult: EpisodeRunResult = this.result ?? {
      success: false,
      code: null,
      cycleTimeS: 0,
      simTimeS: 0,
      stagesCompleted: {},
      collisionOccurred: false,
      torqueHoldOccurred: false,
      finalIo: {},
    };
    const profile = buildDeployProfileJson(
      this.config,
      this.spec,
      fallbackResult,
      this.bundle ?? undefined,
      this.customSandboxAsset,
      poseBindings ?? this.wizardPoseBindings
    );
    const summary = computeFeasibilityAndBom(this.config, fallbackResult, this.spec);
    const zip = createJobBundleZip(profile, summary);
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

  private controlsFor(): LevelControls {
    if (isLevel(this.spec)) return this.spec.controls;
    if (
      isSandboxTemplateId(this.spec.id) &&
      !getTemplateSandboxCapabilities(this.spec.id).supportsNg
    ) {
      return { ...ALL_CONTROLS, ngSorting: false };
    }
    return ALL_CONTROLS;
  }

  /** Campaign levels unlock slots progressively; sandbox unlocks all four. */
  private unlockedSlots(): Set<LoadoutSlotId> {
    const s = this.spec;
    return new Set(this.mode === 'campaign' && isLevel(s) ? (s.unlockedSlots ?? SLOT_IDS) : SLOT_IDS);
  }

  private faultSlots(): Set<LoadoutSlotId> {
    const r = this.result;
    if (!r || r.success || !r.code || this.running) return new Set();
    return new Set(inferFaultSlots(r.code, this.config, this.spec.id));
  }

  private slotBadges(): Record<LoadoutSlotId, string> {
    if (this.mode === 'sandbox') {
      const sc = this.sandboxScene;
      const caps = getTemplateSandboxCapabilities(this.spec.id);
      const shuttleLabel =
        sc.shuttleMode === 'fast'
          ? pick('高速', 'Fast')
          : sc.shuttleMode === 'normal'
            ? pick('常速', 'Normal')
            : pick('关', 'Off');
      const fixtureParts: string[] = [];
      if (caps.supportsAoi) fixtureParts.push(`AOI${sc.aoiColumnEnabled ? '✓' : '×'}`);
      if (caps.supportsShuttle) fixtureParts.push(`${pick('穿梭', 'Move')}:${shuttleLabel}`);
      return {
        tool: caps.maxDividerMm > 0 ? `${sc.dividerHeightMm} mm` : pick('无隔板', 'Fixed'),
        vision: fixtureParts.length > 0 ? fixtureParts.join(' · ') : pick('固定工位', 'Fixed cell'),
        motion: caps.supportsJitter ? `±${sc.jitterMm} mm` : pick('无抖动', 'Fixed'),
        safety: caps.supportsNg ? `${sc.ngRatePct}%` : pick('无 NG 盒', 'N/A'),
      };
    }
    const c = this.config;
    const ctl = this.controlsFor();
    const isLevel4Focus = this.mode === 'campaign' && this.spec.id === 'level4_inspection';
    const packs = this.bundle?.tool_packs;
    const packManifest =
      packs &&
      typeof packs === 'object' &&
      !Array.isArray(packs) &&
      Object.prototype.hasOwnProperty.call(packs, c.toolId)
        ? packs[c.toolId]?.tool_manifest
        : undefined;
    const toolBadge = resolveToolDisplayLabel(c.toolId, packManifest);
    const motion: string[] = [];
    if (isLevel4Focus && ctl.dwellSlider) motion.push(`${fmt(c.dwellS ?? 1.0, 1)}s`);
    if (ctl.speedSliders || !(ctl.viaPointZ || ctl.dwellSlider)) motion.push(`${fmt(c.speedScale ?? 0.3, 2)}×`);
    if (ctl.viaPointZ) motion.push(`Z ${Math.round((c.viaPointZ ?? 0.11) * 1000)}mm`);
    if (!isLevel4Focus && ctl.dwellSlider) motion.push(`${fmt(c.dwellS ?? 1.0, 1)}s`);
    const mark = (on: boolean | undefined) => (on ? '✓' : '✗');
    const safety: string[] = [];
    if (isLevel4Focus && ctl.ngSorting) safety.push(`${t('badgeNg')}${mark(c.ngSorting)}`);
    if (ctl.keepoutToggle || !(ctl.collisionGuard || ctl.ngSorting || ctl.policyToggle)) safety.push(`${t('badgeKeepout')}${mark(c.keepoutActive)}`);
    if (ctl.collisionGuard) safety.push(`${t('badgeGuard')}${mark(c.collisionGuard)}`);
    if (!isLevel4Focus && ctl.ngSorting) safety.push(`${t('badgeNg')}${mark(c.ngSorting)}`);
    if (ctl.policyToggle) safety.push(`${t('badgePolicy')}${mark(c.policyEnabled)}`);
    if (isActPolicyScene(this.spec.id)) {
      const actOn = c.policyEnabled !== false && c.visionPreset === 'closed_loop';
      const replan = Math.max(1, Math.round(c.actReplanEvery ?? 4));
      const ensK = c.actEnsembleK ?? 0.01;
      const isDual = this.spec.id === 'level9_dual_cable' || this.spec.id === 'template_dual_cable';
      return {
        tool: toolBadge,
        vision: actOn
          ? pick(isDual ? 'ACT-lite · 双臂 14-DOF' : 'ACT-lite · 24步块', isDual ? 'ACT-lite · 14-DOF' : 'ACT-lite · 24-step')
          : pick('传统规则盲抓', 'Blind Waypoints'),
        motion: pick(`重规划 ${replan}步 · k=${ensK}`, `Replan ${replan} · k=${ensK}`),
        safety: pick(
          `armd 防撞${mark(c.collisionGuard)} · 限位${mark(c.keepoutActive)}`,
          `armd Guard${mark(c.collisionGuard)} · Limits${mark(c.keepoutActive)}`
        ),
      };
    }
    return {
      tool: toolBadge,
      vision: visionBadge(c),
      motion: motion.join(' · '),
      safety: safety.join(' '),
    };
  }

  private sandboxVisibleEnvSlots(): Set<LoadoutSlotId> {
    const caps = getTemplateSandboxCapabilities(this.spec.id);
    const out = new Set<LoadoutSlotId>();
    if (caps.maxDividerMm > 0) out.add('tool');
    if (caps.supportsAoi || caps.supportsShuttle) out.add('vision');
    if (caps.supportsJitter) out.add('motion');
    if (caps.supportsNg) out.add('safety');
    return out;
  }

  private renderDeck(): void {
    const isSandbox = this.mode === 'sandbox';
    const visibleSlots = isSandbox ? this.sandboxVisibleEnvSlots() : undefined;
    if (visibleSlots && this.openSlot && !visibleSlots.has(this.openSlot)) {
      this.openSlot = null;
      this.slotPopover.hidden = true;
    }
    this.deck.render({
      unlocked: this.unlockedSlots(),
      open: this.openSlot,
      faults: this.faultSlots(),
      badges: this.slotBadges(),
      actMode: isActPolicyScene(this.spec.id),
      sandboxEnvMode: isSandbox,
      visibleSlots,
    });
    const dividerEl = this.deck.root.nextElementSibling as HTMLElement | null;
    if (dividerEl && dividerEl.classList.contains('dock-divider')) {
      dividerEl.hidden = this.deck.root.hidden;
    }
  }

  private setSlotOpen(slot: LoadoutSlotId | null, returnFocus: boolean, focusInside = false): void {
    if (slot === this.openSlot) {
      this.syncOnboardingOpenSlotClass();
      return;
    }
    const prev = this.openSlot;
    this.openSlot = slot;
    if (slot && !isLevel(this.spec)) this.sandboxTuned = true;
    this.slotPointerDown = false;
    this.slotPopover.hidden = !slot;
    this.syncOnboardingOpenSlotClass();
    this.renderSandboxDeployGuide();
    if (!slot) this.slotContextKey = '';
    if (slot !== null && typeof window !== 'undefined' && window.innerWidth <= 767 && !this.missionCollapsed) {
      this.missionCollapsed = true;
      this.renderMission();
    }
    this.renderDeck();
    this.pushParamPreview();
    this.refreshKeepouts();
    if (slot) {
      this.renderSlot(true);
      if (focusInside) this.slotPopover.querySelector<HTMLElement>('input:not(:disabled), button:not(:disabled)')?.focus({ preventScroll: true });
    } else if (returnFocus && prev) {
      this.deck.focusSlot(prev);
    }
  }

  /**
   * Rebuilds the open slot's controls only when their inputs changed, never while a pointer is
   * held inside the drawer (slider drag), and restores focus / scroll afterwards.
   */
  private renderSlot(force = false): void {
    const slot = this.openSlot;
    if (!slot) return;
    const s = this.spec;
    const controls = this.controlsFor();
    const tools = this.availableTools();
    const disabled = this.running || this.loading || this.applyingAsset;
    const key = JSON.stringify([slot, s.id, this.mode, this.config, this.sandboxScene, controls, tools, disabled, getLang()]);
    if (!force && key === this.slotKey) return;
    if (this.slotPointerDown) {
      this.slotDirty = true;
      return;
    }
    this.slotDirty = false;
    this.slotKey = key;
    const contextKey = `${slot}|${this.mode}|${s.id}`;
    const sameContext = contextKey === this.slotContextKey;
    this.slotContextKey = contextKey;
    const active = sameContext ? (document.activeElement as HTMLElement | null) : null;
    const focusId = active && this.slotBody.contains(active) ? active.getAttribute('data-testid') : null;
    const scrollTop = sameContext ? this.slotBody.scrollTop : 0;
    const foldStates = new Map<string, boolean>();
    if (sameContext) {
      for (const d of Array.from(this.slotBody.querySelectorAll<HTMLDetailsElement>('details'))) {
        const k = d.dataset.testid || d.className;
        if (k) foldStates.set(k, d.open);
      }
    }
    this.slotPopover.dataset.slot = slot;
    this.slotTitleEl.textContent = slotTitle(slot, isActPolicyScene(this.spec.id), this.mode === 'sandbox');
    this.slotCloseBtn.setAttribute('aria-label', t('slotClose'));
    this.slotCloseBtn.title = t('slotClose');
    this.slotBody.replaceChildren(
      this.mode === 'sandbox'
        ? this.buildSandboxEnvSlotControls(slot, disabled)
        : buildSlotControls(slot, {
            config: this.config,
            controls,
            availableTools: tools,
            bundle: this.bundle,
            disabled,
            sceneId: this.spec.id,
            isCampaign: this.mode === 'campaign',
            onChange: (patch, commit) => this.onConfigChange(patch, commit),
          })
    );
    if (sameContext) {
      for (const d of Array.from(this.slotBody.querySelectorAll<HTMLDetailsElement>('details'))) {
        const k = d.dataset.testid || d.className;
        if (k && foldStates.has(k)) {
          d.open = foldStates.get(k)!;
        }
      }
      this.slotBody.scrollTop = scrollTop;
      if (focusId) this.slotBody.querySelector<HTMLElement>(`[data-testid="${focusId}"]`)?.focus({ preventScroll: true });
    } else {
      this.slotBody.scrollTop = 0;
    }
  }

  private buildSandboxEnvSlotControls(slot: LoadoutSlotId, disabled: boolean): HTMLElement {
    const sc = this.sandboxScene;
    const caps = getTemplateSandboxCapabilities(this.spec.id);
    const updateScene = (patch: Partial<SandboxSceneSpec>) => {
      if (disabled) return;
      void this.onSandboxWorkbenchChange(this.sandboxBlocks, { ...this.sandboxScene, ...patch });
    };
    const makeChoiceRow = <T extends string | number>(
      label: string,
      options: Array<{ value: T; text: string; disabled?: boolean }>,
      current: T,
      onPick: (v: T) => void
    ) =>
      el('div', { style: 'display:flex; flex-direction:column; gap:6px;' }, [
        el('div', { style: 'font-size:11.5px; font-weight:600; color:#e2e8f0;' }, [label]),
        el(
          'div',
          { style: 'display:flex; flex-wrap:wrap; gap:6px;' },
          options.map((opt) => {
            const active = opt.value === current;
            const btn = el(
              'button',
              {
                type: 'button',
                class: `glass-btn ${active ? 'btn-primary' : ''}`,
                style: 'font-size:11.5px; padding:5px 10px; min-height:30px;',
              },
              [opt.text]
            );
            btn.disabled = disabled || Boolean(opt.disabled);
            btn.addEventListener('click', () => onPick(opt.value));
            return btn;
          })
        ),
      ]);

    const bodyNodes: HTMLElement[] = [];
    if (slot === 'tool') {
      if (caps.maxDividerMm <= 0) {
        bodyNodes.push(
          el('p', { style: 'margin:0; font-size:11.5px; color:#94a3b8; line-height:1.5;' }, [
            pick('当前沙盒模板为固定台面，不支持添加中置隔板。', 'This template uses a fixed workspace without a center divider.'),
          ])
        );
      } else {
        const heights = ([0, 50, 80, 110] as const).filter((h) => h <= caps.maxDividerMm);
        bodyNodes.push(
          makeChoiceRow(
            pick('中置隔板高度（考验 Agent 越障/绕行规划）', 'Center Divider Height (tests Agent obstacle avoidance)'),
            heights.map((h) => ({ value: h, text: h === 0 ? pick('无隔板 (0 mm)', 'None (0 mm)') : `${h} mm` })),
            sc.dividerHeightMm,
            (v) => updateScene({ dividerHeightMm: v })
          )
        );
      }
    } else if (slot === 'vision') {
      if (!caps.supportsAoi && !caps.supportsShuttle) {
        bodyNodes.push(
          el('p', { style: 'margin:0; font-size:11.5px; color:#94a3b8; line-height:1.5;' }, [
            pick('当前模板工位治具固定，无额外 AOI 柱或穿梭台开关。', 'Fixtures are fixed for this template (no AOI column or shuttle toggle).'),
          ])
        );
      } else {
        if (caps.supportsAoi) {
          bodyNodes.push(
            makeChoiceRow(
              pick('AOI 遮挡柱（增加视觉遮挡与禁入区）', 'AOI Column (adds occlusion & keep-out)'),
              [
                { value: 'off', text: pick('关闭', 'Off') },
                { value: 'on', text: pick('启用 AOI 柱', 'Enable AOI') },
              ],
              sc.aoiColumnEnabled ? 'on' : 'off',
              (v) => updateScene({ aoiColumnEnabled: v === 'on' })
            )
          );
        }
        if (caps.supportsShuttle) {
          bodyNodes.push(
            makeChoiceRow(
              pick('动态来料滑台（考验 Agent 追踪/时机控制）', 'Dynamic Shuttle (tests Agent tracking & timing)'),
              [
                { value: 'off', text: pick('关闭', 'Off') },
                { value: 'normal', text: pick('常速滑台', 'Normal') },
                { value: 'fast', text: pick('高速滑台', 'Fast') },
              ],
              sc.shuttleMode,
              (v) => updateScene({ shuttleMode: v as SandboxSceneSpec['shuttleMode'] })
            )
          );
        }
      }
    } else if (slot === 'motion') {
      if (!caps.supportsJitter) {
        bodyNodes.push(
          el('p', { style: 'margin:0; font-size:11.5px; color:#94a3b8; line-height:1.5;' }, [
            pick('当前模板不支持工件位姿抖动注入。', 'Pose jitter perturbation is not supported on this template.'),
          ])
        );
      } else {
        bodyNodes.push(
          makeChoiceRow(
            pick('工件位姿随机抖动（考验 Agent 视觉闭环定位）', 'Object Pose Jitter (tests Agent vision localization)'),
            ([0, 15, 28] as const).map((j) => ({
              value: j,
              text: j === 0 ? pick('无抖动 (±0 mm)', 'None (±0 mm)') : `±${j} mm`,
            })),
            sc.jitterMm,
            (v) => updateScene({ jitterMm: v })
          )
        );
      }
    } else {
      if (!caps.supportsNg) {
        bodyNodes.push(
          el('p', { style: 'margin:0; font-size:11.5px; color:#94a3b8; line-height:1.5;' }, [
            pick('当前模板无 NG 分拣盒，不支持混料率注入。', 'This template has no NG bin for defect injection.'),
          ])
        );
      } else {
        bodyNodes.push(
          makeChoiceRow(
            pick('来料 NG 混料率（考验 Agent 质检分拣逻辑）', 'NG Defect Rate (tests Agent inspection branching)'),
            ([0, 30, 100] as const).map((r) => ({
              value: r,
              text: r === 0 ? pick('全部良品 (0%)', 'All OK (0%)') : `${r}% NG`,
            })),
            sc.ngRatePct,
            (v) => updateScene({ ngRatePct: v })
          )
        );
      }
    }

    bodyNodes.push(
      el('p', {
        style: 'margin:4px 0 0; padding-top:8px; border-top:1px solid rgba(255,255,255,0.08); font-size:10.5px; color:#94a3b8; line-height:1.45;',
      }, [
        pick(
          '沙盒模式下，机械臂夹具 / 视觉 / 工艺参数由 Agent 通过 applyPatch 自动配置；人只需在此设置测试环境与扰动。',
          'In Sandbox mode, the Agent tunes tool / vision / motion via applyPatch; use these controls to set test perturbations.'
        ),
      ])
    );

    return el('div', { class: 'slot-controls', style: 'display:flex; flex-direction:column; gap:10px;' }, bodyNodes);
  }

  private renderSandboxDeployGuide(): void {
    const s = this.spec;
    const shouldShow =
      !isLevel(s) &&
      !this.isArmd &&
      !this.sandboxGuideDismissed &&
      this.openSlot === null;
    if (!shouldShow) {
      this.sandboxGuideSlot.replaceChildren();
      this.sandboxGuideSlot.hidden = true;
      return;
    }
    this.sandboxGuideSlot.hidden = false;
    const passed = Boolean(this.result?.success);
    const tuned = this.sandboxTuned || passed;
    const doneCount = (passed ? 1 : 0) + (tuned ? 1 : 0);
    const isAct = isActPolicyScene(s.id);
    const busy = this.running || this.loading || this.applyingAsset;

    const toggleCollapseBtn = el('button', {
      type: 'button',
      class: 'icon-btn',
      'data-testid': 'sandbox-guide-toggle-btn',
      title: this.sandboxGuideCollapsed ? pick('展开指引', 'Expand guide') : pick('收起指引', 'Collapse guide'),
      style: 'width:24px; height:24px; font-size:11px; flex-shrink:0;',
    }, [this.sandboxGuideCollapsed ? '▾' : '▴']);
    toggleCollapseBtn.addEventListener('click', () => {
      this.sandboxGuideCollapsed = !this.sandboxGuideCollapsed;
      this.renderSandboxDeployGuide();
    });

    const dismissBtn = el('button', {
      type: 'button',
      class: 'icon-btn',
      'data-testid': 'sandbox-guide-dismiss-btn',
      title: pick('不再自动提示', 'Dismiss guide'),
      style: 'width:24px; height:24px; font-size:12px; flex-shrink:0;',
    }, ['✕']);
    dismissBtn.addEventListener('click', () => {
      this.sandboxGuideDismissed = true;
      try {
        localStorage.setItem('cyclops_sandbox_guide_dismissed', '1');
      } catch (_) {}
      this.renderSandboxDeployGuide();
    });

    const runBtn = el('button', {
      type: 'button',
      class: 'glass-btn',
      'data-testid': 'sandbox-guide-run-btn',
      style: 'font-size:11px; padding:3px 9px; min-height:26px; white-space:nowrap; flex-shrink:0;',
    }, [passed ? pick('再跑一次', 'Run Again') : pick('▶ 立即试跑', '▶ Run Now')]);
    runBtn.disabled = busy || !!this.loadError;
    runBtn.addEventListener('click', () => this.track(this.runCycle(42 + this.runSeedOffset++).then(() => {})));

    const openWizardBtn = el('button', {
      type: 'button',
      class: `glass-btn ${passed ? 'btn-primary' : ''}`,
      'data-testid': 'sandbox-guide-open-wizard-btn',
      style: 'flex:1; justify-content:center; font-size:12px; padding:7px 10px; white-space:nowrap;',
    }, [pick(passed ? '进入真机部署向导 →' : '查看真机部署向导', passed ? 'Open Real-Arm Wizard →' : 'Preview Deploy Wizard')]);
    openWizardBtn.addEventListener('click', () => this.openRealArmWizard());

    if (this.sandboxGuideCollapsed) {
      const compactActionBtn = passed
        ? el('button', {
            type: 'button',
            class: 'glass-btn btn-primary',
            'data-testid': 'sandbox-guide-open-wizard-btn',
            style: 'font-size:11px; padding:3px 9px; min-height:26px; white-space:nowrap; flex-shrink:0;',
          }, [pick('部署向导 →', 'Deploy →')])
        : runBtn;
      if (passed) {
        compactActionBtn.addEventListener('click', () => this.openRealArmWizard());
      }
      this.sandboxGuideSlot.replaceChildren(
        el('section', {
          class: 'glass-card sandbox-guide-compact',
          'data-testid': 'sandbox-deploy-guide',
          'data-collapsed': 'true',
          style: 'padding:7px 10px; display:flex; align-items:center; justify-content:space-between; gap:8px; backdrop-filter:blur(16px); border:1px solid rgba(132,204,22,0.34);',
        }, [
          el('div', { style: 'display:flex; align-items:center; gap:6px; min-width:0; overflow:hidden;' }, [
            el('span', { style: 'font-size:12px; font-weight:700; color:#d9f99d; white-space:nowrap;' }, [
              pick('🚀 真机上线指引', '🚀 Real-Arm Guide'),
            ]),
            el('span', { class: 'mono', style: 'font-size:10.5px; color:rgba(203,213,225,0.75); white-space:nowrap;' }, [
              `${doneCount}/3`,
            ]),
          ]),
          el('div', { style: 'display:flex; align-items:center; gap:5px; flex-shrink:0;' }, [
            compactActionBtn,
            toggleCollapseBtn,
            dismissBtn,
          ]),
        ])
      );
      return;
    }

    const stepRow = (
      num: string,
      done: boolean,
      title: string,
      opts?: { active?: boolean; tag?: string; rightEl?: HTMLElement | null }
    ) =>
      el('div', {
        style:
          `display:flex; align-items:center; justify-content:space-between; gap:8px; padding:6px 8px; border-radius:8px; ` +
          (done
            ? 'background:rgba(34,197,94,0.12); border:1px solid rgba(34,197,94,0.32);'
            : opts?.active
              ? 'background:rgba(132,204,22,0.09); border:1px solid rgba(132,204,22,0.34);'
              : 'background:rgba(255,255,255,0.03); border:1px solid rgba(255,255,255,0.08);'),
      }, [
        el('div', { style: 'display:flex; align-items:center; gap:7px; min-width:0; flex:1;' }, [
          el('span', {
            class: 'mono',
            style: `font-size:11px; font-weight:700; flex-shrink:0; color:${done ? '#4ade80' : opts?.active ? '#d9f99d' : '#94a3b8'};`,
          }, [done ? '✓' : num]),
          el('span', { style: 'font-size:11.5px; color:#e2e8f0; line-height:1.35;' }, [title]),
        ]),
        ...(opts?.tag
          ? [el('span', { class: 'mono', style: 'font-size:10px; color:#94a3b8; white-space:nowrap; flex-shrink:0;' }, [opts.tag])]
          : []),
        ...(opts?.rightEl ? [opts.rightEl] : []),
      ]);

    this.sandboxGuideSlot.replaceChildren(
      el('section', {
        class: 'glass-card',
        'data-testid': 'sandbox-deploy-guide',
        'data-collapsed': 'false',
        style: 'padding:12px 13px; display:flex; flex-direction:column; gap:8px; backdrop-filter:blur(16px); border:1px solid rgba(132,204,22,0.30);',
      }, [
        el('div', { style: 'display:flex; align-items:center; justify-content:space-between; gap:8px;' }, [
          el('span', { style: 'font-size:12.5px; font-weight:700; color:#d9f99d;' }, [
            pick('🚀 沙盒 → 真机上线指引', '🚀 Sandbox → Real-Arm Guide'),
          ]),
          el('div', { style: 'display:flex; align-items:center; gap:4px; flex-shrink:0;' }, [
            toggleCollapseBtn,
            dismissBtn,
          ]),
        ]),
        el('p', { style: 'margin:0; font-size:11px; color:rgba(203,213,225,0.85); line-height:1.45;' }, [
          pick(
            isAct
              ? '按以下 3 步验证 ACT 端到端策略并导出真机部署包：'
              : '按以下 3 步完成仿真验证，再一键下发到实体 reBot 机械臂：',
            isAct
              ? 'Follow 3 steps to verify the ACT policy and export for real hardware:'
              : 'Follow 3 steps to verify in sim, then deploy safely to a real reBot arm:'
          ),
        ]),
        stepRow('1', passed, pick('在沙盒跑通一次仿真测试', 'Pass 1 sandbox sim run'), {
          active: !passed,
          rightEl: runBtn,
        }),
        stepRow(
          '2',
          tuned,
          pick(
            '底部可设隔板 / 抖动 / NG 扰动给 Agent 出题',
            'Set divider / jitter / NG perturbations below'
          ),
          { tag: tuned ? undefined : pick('可选', 'Opt') }
        ),
        stepRow(
          '3',
          false,
          pick(
            isAct ? '导出 ACT 部署包并在设备运行 rebot-policy' : '连接 armd 预检点位并 ≤0.30× 首跑',
            isAct ? 'Export ACT bundle & run rebot-policy' : 'Connect armd, preflight & <=0.30x run'
          ),
          { active: passed }
        ),
        el('div', { style: 'display:flex; gap:6px; margin-top:2px;' }, [openWizardBtn]),
      ])
    );
  }

  private renderHud(): void {
    const s = this.lastSnap;
    const tcp = s?.tcp ?? [0, 0, 0];
    const stages = s?.task?.stages ?? {};
    const done = Object.keys(stages).filter((k) => stages[k]);
    const isHold =
      this.running &&
      (Boolean(s?.guardStatus?.collision_hold) || Boolean(s?.io?.collision_hold_active));
    const isPolicyLoading = this.running && Boolean(s?.io?.policy_loading);
    const stage = isHold
      ? pick('防撞驻留 · 等滑台缩回', 'COLLISION_HOLD · Wait')
      : isPolicyLoading
        ? pick('加载 ACT 策略模型…', 'Loading ACT model…')
        : (s?.task?.current_stage ?? (this.running ? done[done.length - 1] : null) ?? t('hudIdle'));
    const pill = (label: string, value: string, cls = '') =>
      el('div', { class: `glass-pill tele ${cls}` }, [el('span', { class: 'tele-label' }, [label]), el('span', { class: 'tele-value mono' }, [value])]);
    const stagePill = pill(t('hudStage'), stage, isHold || isPolicyLoading ? 'tele-stage tele-warn' : 'tele-stage');
    if (isHold || isPolicyLoading) {
      const valEl = stagePill.querySelector<HTMLElement>('.tele-value');
      if (valEl) valEl.style.color = '#fbbf24';
    }
    const r = this.result;
    const displayTimeS = this.running ? (s?.simTimeS ?? 0) : (r && r.cycleTimeS > 0 ? r.cycleTimeS : (s?.simTimeS ?? 0));
    const slot = this.header.telemetrySlot;
    slot.setAttribute('aria-label', t('hudAria'));
    slot.replaceChildren(
      stagePill,
      pill(t('hudSimTime'), `${fmt(displayTimeS, 2)} s`),
      ...(r && r.cycleTimeS > 0 ? [pill(t('hudOutput'), t('hudOutputUnit', { n: Math.round(3600 / r.cycleTimeS) }))] : []),
      ...(this.isArmd ? [pill(t('hudTcp'), `${fmt(tcp[0], 3)}, ${fmt(tcp[1], 3)}, ${fmt(tcp[2], 3)} m`, 'tele-tcp')] : [])
    );
  }

  private renderBatchProgress(): void {
    const total = Math.max(1, this.batchTotalRuns);
    const node = this.resultSlot.querySelector('.batch-progress-value');
    if (node) node.textContent = `${this.batchProgress}/${total}`;
    const bar = this.resultSlot.querySelector<HTMLElement>('.batch-bar-fill');
    if (bar) bar.style.width = `${(this.batchProgress / total) * 100}%`;
  }

  private renderNav(): void {
    const s = this.spec;
    if (this.mode === 'campaign') {
      this.header.navSlot.replaceChildren(
        el('div', { class: 'glass-pill seg level-pills', role: 'group', 'aria-label': t('levelsAria') }, CAMPAIGN_LEVELS.map((lv) => {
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
      const busy = this.running || this.loading || this.applyingAsset;
      this.header.navSlot.replaceChildren(
        buildSandboxSceneBar({
          templates: SANDBOX_TEMPLATES,
          activeTemplateId: s.id,
          customScenes: this.customSandboxScenes,
          activeCustomSceneId: this.customSandboxAsset?.id ?? null,
          overflowOpen: this.customScenesPopoverOpen,
          disabled: busy,
          onSelectTemplate: (tp) => {
            this.customScenesPopoverOpen = false;
            if (tp.id !== this.spec.id || this.customSandboxAsset) {
              void this.loadSpec(tp);
            } else {
              this.renderNav();
            }
          },
          onSelectCustomScene: (sceneId) => {
            this.customScenesPopoverOpen = false;
            if (this.customSandboxAsset?.id === sceneId) {
              this.renderNav();
              return;
            }
            const target = this.customSandboxScenes.find((item) => item.id === sceneId);
            if (target) {
              void this.applyCustomSandboxAsset(target).catch((err) => {
                this.loadError = err instanceof Error ? err.message : String(err);
                this.renderDock();
              });
            }
          },
          onRemoveCustomScene: (sceneId) => {
            void this.removeCustomSandboxScene(sceneId).catch((err) => {
              this.loadError = err instanceof Error ? err.message : String(err);
              this.renderDock();
            });
          },
          onToggleOverflow: (open) => {
            this.customScenesPopoverOpen = open;
            this.renderNav();
          },
          onAddScene: () => {
            this.customScenesPopoverOpen = false;
            this.openImportAssetModal();
          },
        })
      );
    }
  }

  private buildLevelMissionExtras(s: LevelSpec): HTMLElement[] {
    const extras: HTMLElement[] = [];
    if (s.index === 1 && !this.isArmd) {
      extras.push(
        OnboardingTour.createReplayButton(() => {
          this.onboardingTour.replay();
          this.syncOnboardingOpenSlotClass();
        })
      );
    }

    const ext = s as Partial<ExtendedLevelSpec>;
    if (ext.robot === 'so-arm101') {
      const note = el('p', {
        class: 'mission-body',
        'data-testid': 'level6-so101-notice',
      }, [t('level.so101Notice')]);
      note.style.marginTop = '8px';
      note.style.padding = '7px 10px';
      note.style.borderRadius = '10px';
      note.style.background = 'rgba(245, 158, 11, 0.12)';
      note.style.border = '1px solid rgba(245, 158, 11, 0.35)';
      note.style.fontSize = '12px';
      extras.push(note);
    }

    if (s.id !== 'level6_so101' && s.id !== 'level7_safety') {
      const appendBulletList = (
        zhItems: string[] | undefined,
        enItems: string[] | undefined,
        labelKey: 'level.objectives' | 'level.hints',
        className: string,
        testId: string,
        muted = false
      ) => {
        const items = pick(zhItems?.join('\n') ?? '', enItems?.join('\n') ?? '').split('\n').filter(Boolean);
        if (items.length === 0) return;
        extras.push(el('div', { class: 'mission-label' }, [t(labelKey)]));
        const list = el('ul', { class: className, 'data-testid': testId }, items.map((item) => el('li', {}, [item])));
        list.style.margin = '4px 0 0';
        list.style.paddingLeft = '18px';
        list.style.fontSize = '12px';
        if (muted) list.style.color = 'var(--muted, #cbd5e1)';
        else list.style.lineHeight = '1.45';
        extras.push(list);
      };
      appendBulletList(ext.objectivesZh, ext.objectivesEn, 'level.objectives', 'mission-objectives', 'level-objectives');
      appendBulletList(ext.hintsZh, ext.hintsEn, 'level.hints', 'mission-hints', 'level-hints', true);
    }

    if (s.id === 'level7_safety' && ext.rehearsalSteps && ext.rehearsalSteps.length > 0) {
      const checklist = this.getL7ChecklistState();
      const doneMap: Record<string, boolean> = {
        operator_pin: checklist.pinUnlockedAndLocked,
        single_lease: checklist.leaseAcquiredAndReleased,
        first_run_speed: checklist.speedWithinCap,
        fault_recovery: checklist.faultTriagePassed,
        pose_sha256_preflight: checklist.posePreflightPassed,
      };
      const doneCount = Object.values(doneMap).filter(Boolean).length;
      const box = el('div', {
        class: 'l7-rehearsal',
        'data-testid': 'l7-safety-rehearsal',
      });
      box.style.marginTop = '6px';
      box.style.padding = '10px';
      box.style.borderRadius = '12px';
      box.style.background = 'rgba(255, 255, 255, 0.04)';
      box.style.border = '1px solid rgba(255, 255, 255, 0.14)';

      const resetBtn = el('button', {
        type: 'button',
        class: 'glass-btn',
        'data-testid': 'l7-reset-rehearsal-btn',
      }, [t('level7.resetRehearsal')]);
      resetBtn.style.minHeight = '26px';
      resetBtn.style.padding = '0 8px';
      resetBtn.style.fontSize = '11px';
      resetBtn.addEventListener('click', () => {
        this.l7RehearsalState = createInitialL7RehearsalState();
        this.renderMission();
      });

      const hdr = el('div', {}, [
        el('span', { class: 'mission-label', style: 'margin:0' }, [
          t('level7.rehearsalTitle', { done: doneCount, total: ext.rehearsalSteps.length }),
        ]),
        resetBtn,
      ]);
      hdr.style.display = 'flex';
      hdr.style.alignItems = 'center';
      hdr.style.justifyContent = 'space-between';
      hdr.style.gap = '6px';
      hdr.style.marginBottom = '8px';
      box.append(hdr);

      for (const step of ext.rehearsalSteps) {
        const verified = Boolean(doneMap[step.id]);
        const row = el('div', {
          class: 'l7-step-row',
          'data-testid': `l7-step-${step.id}`,
        });
        row.style.padding = '7px 8px';
        row.style.borderRadius = '8px';
        row.style.marginBottom = '6px';
        row.style.background = verified ? 'rgba(140, 192, 32, 0.10)' : 'rgba(15, 23, 42, 0.45)';
        row.style.border = verified
          ? '1px solid rgba(163, 230, 53, 0.35)'
          : '1px solid rgba(255, 255, 255, 0.08)';

        const statusBadge = el('span', { class: 'mono' }, [
          verified ? `✓ ${t('level7.verified')}` : t('level7.pending'),
        ]);
        statusBadge.style.fontSize = '11px';
        statusBadge.style.color = verified ? '#bef264' : '#cbd5e1';

        const topRow = el('div', {}, [
          el('strong', { style: 'font-size:12px' }, [pick(step.titleZh, step.titleEn)]),
          statusBadge,
        ]);
        topRow.style.display = 'flex';
        topRow.style.alignItems = 'center';
        topRow.style.justifyContent = 'space-between';
        topRow.style.gap = '6px';

        const detail = el('p', { style: 'font-size:11.5px;margin:4px 0;color:var(--muted,#cbd5e1)' }, [
          pick(step.detailZh, step.detailEn),
        ]);
        row.append(topRow, detail);

        if (step.id === 'operator_pin' && this.l7RehearsalState.pinPhase === 'unlocked') {
          row.append(el('div', { class: 'mono', style: 'font-size:11px;color:#38bdf8;margin-bottom:4px' }, [t('level7.pinUnlocked')]));
        } else if (step.id === 'operator_pin' && this.l7RehearsalState.pinPhase === 'done') {
          row.append(el('div', { class: 'mono', style: 'font-size:11px;color:#bef264;margin-bottom:4px' }, [t('level7.pinLocked')]));
        } else if (step.id === 'single_lease' && this.l7RehearsalState.leasePhase === 'acquired') {
          row.append(el('div', { class: 'mono', style: 'font-size:11px;color:#38bdf8;margin-bottom:4px' }, [t('level7.leaseHeld')]));
        } else if (step.id === 'single_lease' && this.l7RehearsalState.leasePhase === 'done') {
          row.append(el('div', { class: 'mono', style: 'font-size:11px;color:#bef264;margin-bottom:4px' }, [t('level7.leaseReleased')]));
        } else if (step.id === 'fault_recovery') {
          const isRecovFault = this.l7RehearsalState.faultScenario === 'WATCHDOG_TIMEOUT';
          const toggleFaultBtn = el('button', {
            type: 'button',
            class: 'glass-btn',
            'data-testid': 'l7-fault-scenario-toggle',
          }, [
            isRecovFault
              ? 'WATCHDOG_TIMEOUT (recoverable: true)'
              : 'COLLISION (recoverable: false)',
          ]);
          toggleFaultBtn.style.minHeight = '24px';
          toggleFaultBtn.style.padding = '0 8px';
          toggleFaultBtn.style.fontSize = '11px';
          toggleFaultBtn.style.marginBottom = '4px';
          toggleFaultBtn.addEventListener('click', () => {
            this.l7RehearsalState.faultScenario = isRecovFault ? 'COLLISION' : 'WATCHDOG_TIMEOUT';
            this.l7RehearsalState.faultFeedback = null;
            this.renderMission();
          });
          row.append(toggleFaultBtn);
          if (this.l7RehearsalState.faultFeedback) {
            row.append(el('div', {
              class: 'mono',
              'data-testid': 'l7-fault-feedback',
              style: `font-size:11px;color:${this.l7RehearsalState.faultDone ? '#bef264' : '#fca5a5'};margin-bottom:4px`,
            }, [this.l7RehearsalState.faultFeedback]));
          }
          const recoverBtn = el('button', {
            type: 'button',
            class: 'glass-btn',
            'data-testid': 'l7-btn-fault_recovery',
          }, ['arm.recover()']);
          const stopBtn = el('button', {
            type: 'button',
            class: 'glass-btn',
            'data-testid': 'l7-btn-fault_stop',
          }, [pick('停机人工清错', 'Stop & Clear')]);
          for (const b of [recoverBtn, stopBtn]) {
            b.style.minHeight = '28px';
            b.style.padding = '0 10px';
            b.style.fontSize = '11.5px';
          }
          const runTriage = (choice: 'recover' | 'stop_and_clear') => {
            const code = this.l7RehearsalState.faultScenario;
            const res = evaluateL7FaultTriage(code, code === 'WATCHDOG_TIMEOUT', choice);
            this.l7RehearsalState.faultDone = res.ok;
            this.l7RehearsalState.faultFeedback = res.reason;
            this.renderMission();
          };
          recoverBtn.addEventListener('click', () => runTriage('recover'));
          stopBtn.addEventListener('click', () => runTriage('stop_and_clear'));
          const actRow = el('div', { style: 'display:flex;gap:6px;flex-wrap:wrap' }, [recoverBtn, stopBtn]);
          row.append(actRow);
          box.append(row);
          continue;
        } else if (step.id === 'pose_sha256_preflight') {
          const sampleMeta: Record<'valid' | 'mismatch' | 'stale', { zh: string; en: string; next: 'valid' | 'mismatch' | 'stale' }> = {
            valid: { zh: '样例: 64位摘要匹配 + stale=false', en: 'Sample: matching SHA-256 + stale=false', next: 'mismatch' },
            mismatch: { zh: '样例: 摘要不匹配 (POSE_HASH_MISMATCH)', en: 'Sample: POSE_HASH_MISMATCH', next: 'stale' },
            stale: { zh: '样例: 点位过期 (DATA_STALE)', en: 'Sample: DATA_STALE', next: 'valid' },
          };
          const curSample = sampleMeta[this.l7RehearsalState.preflightCase];
          const cycleBtn = el('button', {
            type: 'button',
            class: 'glass-btn',
            'data-testid': 'l7-preflight-sample-toggle',
          }, [pick(curSample.zh, curSample.en)]);
          cycleBtn.style.minHeight = '24px';
          cycleBtn.style.padding = '0 8px';
          cycleBtn.style.fontSize = '11px';
          cycleBtn.style.marginBottom = '4px';
          cycleBtn.addEventListener('click', () => {
            this.l7RehearsalState.preflightCase = curSample.next;
            this.l7RehearsalState.preflightFeedback = null;
            this.renderMission();
          });
          row.append(cycleBtn);
          if (this.l7RehearsalState.preflightFeedback) {
            row.append(el('div', {
              class: 'mono',
              'data-testid': 'l7-preflight-feedback',
              style: `font-size:11px;color:${this.l7RehearsalState.preflightDone ? '#bef264' : '#fca5a5'};margin-bottom:4px`,
            }, [this.l7RehearsalState.preflightFeedback]));
          }
        }

        const btnLabel =
          step.id === 'first_run_speed' && !checklist.speedWithinCap
            ? t('level7.clampSpeedBtn')
            : pick(step.actionLabelZh, step.actionLabelEn);
        const btn = el('button', {
          type: 'button',
          class: 'glass-btn',
          'data-testid': `l7-btn-${step.id}`,
        }, [btnLabel]);
        btn.style.minHeight = '28px';
        btn.style.padding = '0 10px';
        btn.style.fontSize = '11.5px';
        btn.addEventListener('click', () => {
          if (step.id === 'operator_pin') {
            this.l7RehearsalState.pinPhase =
              this.l7RehearsalState.pinPhase === 'locked' ? 'unlocked' : 'done';
          } else if (step.id === 'single_lease') {
            this.l7RehearsalState.leasePhase =
              this.l7RehearsalState.leasePhase === 'free' ? 'acquired' : 'done';
          } else if (step.id === 'first_run_speed') {
            if ((this.config.speedScale ?? 0.3) > 0.3) {
              this.onConfigChange({ speedScale: 0.3, linearSpeedMps: 0.04 }, true);
              return;
            }
          } else if (step.id === 'pose_sha256_preflight') {
            const expected = 'a'.repeat(64);
            const actual =
              this.l7RehearsalState.preflightCase === 'mismatch' ? 'b'.repeat(64) : expected;
            const stale = this.l7RehearsalState.preflightCase === 'stale';
            const checkRes = evaluateL7PosePreflight([
              { poseName: 'home', expectedSha256: expected, actualSha256: actual, stale },
            ]);
            this.l7RehearsalState.preflightDone = checkRes.ok;
            this.l7RehearsalState.preflightFeedback = checkRes.message;
          }
          this.renderMission();
        });
        row.append(btn);
        box.append(row);
      }

      extras.push(box);
    }

    return extras;
  }

  private renderMission(): void {
    const prevMission = this.missionSlot.querySelector<HTMLElement>('.mission');
    const prevScroll = prevMission ? prevMission.scrollTop : 0;
    const activeEl = document.activeElement as HTMLElement | null;
    const focusId =
      activeEl && this.missionSlot.contains(activeEl) ? activeEl.getAttribute('data-testid') : null;

    const s = this.spec;
    const kicker = isLevel(s) ? `LEVEL ${s.index} / ${CAMPAIGN_LEVELS.length}` : s.robot === 'so-arm101' ? 'SO-ARM101' : 'reBot B601-DM';
    const phaseTag =
      isLevel(s) && s.siGuide
        ? el('span', { class: 'mission-phase-tag' }, [
            t(
              s.siGuide.phase === 'hardware'
                ? 'guidePhaseHardware'
                : s.siGuide.phase === 'cell'
                  ? 'guidePhaseCell'
                  : 'guidePhaseDeploy'
            ),
          ])
        : null;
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
    const guideRow = (labelKey: 'guideProblem' | 'guideFocus' | 'guideGoal', valueText: string) =>
      el('div', { class: 'mission-guide-row' }, [
        el('span', { class: 'mission-guide-k' }, [t(labelKey)]),
        el('span', { class: 'mission-guide-v' }, [valueText]),
      ]);
    const body: HTMLElement[] = isLevel(s)
      ? [
          ...(s.id === 'level7_safety' && s.siGuide
            ? [
                el('p', { class: 'mission-sub mission-goal-compact' }, [
                  pick(s.siGuide.goalZh, s.siGuide.goalEn),
                ]),
              ]
            : s.siGuide
              ? [
                  el('div', { class: 'mission-guide' }, [
                    guideRow('guideProblem', pick(s.siGuide.problemZh, s.siGuide.problemEn)),
                    guideRow('guideFocus', pick(s.siGuide.focusZh, s.siGuide.focusEn)),
                    guideRow('guideGoal', pick(s.siGuide.goalZh, s.siGuide.goalEn)),
                  ]),
                ]
              : [
                  el('p', { class: 'mission-sub' }, [pick(s.subtitleZh, s.subtitleEn)]),
                  el('div', { class: 'mission-label' }, [t('scenario')]),
                  el('p', { class: 'mission-body' }, [pick(s.industrialScenarioZh, s.industrialScenarioEn)]),
                ]),
          ...this.buildLevelMissionExtras(s),
        ]
      : [
          el('p', { class: 'mission-body' }, [pick(s.descriptionZh, s.descriptionEn)]),
          buildSandboxWorkbench({
            templateId: s.id,
            scene: this.sandboxScene,
            blocks: this.sandboxBlocks,
            config: this.config,
            activeTab: this.sandboxTab,
            expandedBlockId: this.sandboxExpandedBlockId,
            activeBlockIndex: this.sandboxActiveBlockIndex,
            failedBlockId: this.sandboxFailedBlockId,
            failedBlockIndex: this.sandboxFailedBlockIndex,
            disabled: this.running || this.loading || this.applyingAsset,
            customAsset: this.customSandboxAsset,
            sandboxPassed: this.isSandboxPassed(),
            onImportAsset: () => this.openImportAssetModal(),
            onClearCustomAsset: () => {
              void this.clearCustomSandboxAsset().catch((err) => {
                this.loadError = err instanceof Error ? err.message : String(err);
                this.renderDock();
              });
            },
            onOpenRealArmWizard: !this.isArmd ? () => this.openRealArmWizard() : undefined,
            projectStore: {
              projects: this.sandboxProjects.map((p) => ({
                id: p.id,
                name: p.name,
                updatedAt: p.updatedAt,
                sceneId: p.sceneId,
              })),
              activeProjectId: this.activeSandboxProjectId,
              storageBackend: this.sandboxStorageBackend,
              onSelectProject: (projectId) => {
                void this.restoreSandboxProject(projectId);
              },
              onNewProject: () => {
                void this.createNewSandboxProject();
              },
              onDeleteProject: (projectId) => {
                void this.deleteSandboxProject(projectId);
              },
            },
            pageBridge: {
              status: this.pageBridgeStatus,
              popoverOpen: this.bridgePopoverOpen,
              draftCode: this.bridgeDraftCode,
              inlineError: this.bridgeInlineError,
              localLaunchUrl:
                this.pageBridgeStatus.state === 'error' &&
                window.location.protocol === 'https:' &&
                window.top === window &&
                this.lastAttemptedBridgeTarget
                  ? buildLocalLaunchFallbackUrl(
                      this.lastAttemptedBridgeTarget,
                      window.location.href
                    )
                  : null,
              onTogglePopover: (open) => {
                this.bridgePopoverOpen = open;
                if (!open && this.pageBridgeStatus.state !== 'error') {
                  this.bridgeInlineError = null;
                }
                this.renderMission();
              },
              onDraftCodeChange: (code) => {
                this.bridgeDraftCode = code;
              },
              onConnect: (rawCode) => {
                const code = rawCode.trim();
                this.bridgeDraftCode = rawCode;
                if (!code) {
                  this.bridgeInlineError = t('sandbox.bridge.errorEmpty');
                  this.renderMission();
                  return;
                }
                this.lastAttemptedBridgeTarget = code;
                this.bridgeInlineError = null;
                try {
                  this.bridgeHandle?.connectPageBridge(code);
                } catch (err) {
                  const errCode = err instanceof PageBridgeTargetError ? err.code : null;
                  const fallback = err instanceof Error ? err.message : String(err);
                  this.bridgeInlineError = this.formatPageBridgeError(errCode, fallback);
                  this.renderMission();
                }
              },
              onDisconnect: () => {
                this.lastAttemptedBridgeTarget = null;
                this.bridgeInlineError = null;
                this.bridgeHandle?.disconnectPageBridge();
              },
              onOpenLocalLaunch: (url) => {
                window.location.assign(url);
              },
            },
            onTabChange: (tab) => {
              this.sandboxTab = tab;
              this.renderMission();
            },
            onExpandedChange: (blockId) => {
              this.sandboxExpandedBlockId = blockId;
              this.renderMission();
            },
            onBlocksChange: (nextBlocks) =>
              void this.onSandboxWorkbenchChange(nextBlocks, this.sandboxScene),
            onSceneChange: (nextScene) =>
              void this.onSandboxWorkbenchChange(this.sandboxBlocks, nextScene),
            onResetDefaults: () => this.applyRecommended(),
            onOpenSlot: (slot) => this.setSlotOpen(slot, false, true),
          }),
        ];
    this.missionSlot.replaceChildren(
      el('section', { class: 'glass-card mission' }, [
        el('div', { class: 'mission-head' }, [
          el('div', { class: 'mission-kicker mono' }, [
            el('span', { class: 'brand-dot', 'aria-hidden': 'true' }),
            kicker,
            phaseTag,
          ]),
          toggle,
        ]),
        el('h2', { class: 'mission-title' }, [title]),
        ...body,
      ])
    );

    const nextMission = this.missionSlot.querySelector<HTMLElement>('.mission');
    if (nextMission) nextMission.scrollTop = prevScroll;
    if (focusId) {
      const target = this.missionSlot.querySelector<HTMLElement>(`[data-testid="${focusId}"]`);
      if (target && !(target as HTMLButtonElement).disabled) {
        target.focus({ preventScroll: true });
      }
    }
  }

  private renderDock(): void {
    const active = document.activeElement as HTMLElement | null;
    const focusId = active && this.hudLayer.contains(active) && !this.slotBody.contains(active) ? active.getAttribute('data-testid') : null;

    const s = this.spec;
    const busy = this.running || this.loading || this.applyingAsset;

    this.renderNav();
    this.renderMission();

    // Loading / load error / sandbox failed block status
    let failedBlockBanner: HTMLElement | null = null;
    if (
      !isLevel(s) &&
      !this.running &&
      this.result &&
      !this.result.success &&
      this.sandboxFailedBlockIndex !== null
    ) {
      const failedBlk = this.sandboxBlocks[this.sandboxFailedBlockIndex];
      const failedLabel = failedBlk
        ? getSandboxBlockLabel(failedBlk, getLang())
        : (this.sandboxFailedBlockId ?? '');
      failedBlockBanner = el('div', {
        class: 'glass-card notice-fail sandbox-failed-banner',
        'data-testid': 'sandbox-failed-status',
        role: 'status',
      }, [
        t('sandbox.status.failedAt', {
          index: this.sandboxFailedBlockIndex + 1,
          label: failedLabel,
        }),
      ]);
    }

    const l7ArmdBlockedBanner = this.isLiveHardwareBlockedForSpec()
      ? el('div', {
          class: 'glass-card notice-fail',
          'data-testid': 'l7-armd-blocked-notice',
          role: 'status',
        }, [
          pick(
            'Level 7 仅限本地安全预演：?mode=armd 下已禁止直接运行真机动作。',
            'Level 7 is rehearsal-only: live arm motion is blocked in ?mode=armd.'
          ),
        ])
      : null;

    this.statusSlot.replaceChildren(
      ...(this.loading ? [el('div', { class: 'glass-pill notice' }, [el('span', { class: 'spinner', 'aria-hidden': 'true' }), t('loading')])] : []),
      ...(this.loadError ? [el('div', { class: 'glass-card notice-fail', role: 'alert' }, [this.loadError])] : []),
      ...(l7ArmdBlockedBanner ? [l7ArmdBlockedBanner] : []),
      ...(failedBlockBanner ? [failedBlockBanner] : [])
    );

    // Pass card / KPI card, batch card
    const ready = this.reportReady();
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
      if (isLevel(s) && s.siGuide) {
        const guide = s.siGuide;
        card.append(
          el('div', { class: 'pass-takeaway' }, [
            el('div', { class: 'pass-takeaway-row' }, [
              el('span', { class: 'mission-guide-k' }, [t('passTakeawayTitle')]),
              el('span', { class: 'mission-guide-v' }, [pick(guide.takeawayZh, guide.takeawayEn)]),
            ]),
            el('div', { class: 'pass-takeaway-row' }, [
              el('span', { class: 'mission-guide-k' }, [t('passRealScenesLabel')]),
              el('span', { class: 'mission-guide-v' }, [pick(guide.realScenesZh, guide.realScenesEn)]),
            ]),
          ])
        );
      }
      if (isLevel(s)) {
        const next = CAMPAIGN_LEVELS.find((l) => l.index === s.index + 1);
        const bomBtn = el(
          'button',
          {
            type: 'button',
            class: 'glass-btn',
            'data-testid': 'pass-view-bom-btn',
          },
          [t('passViewBom')]
        );
        bomBtn.disabled = !ready;
        bomBtn.addEventListener('click', () => this.openBom());

        const sandboxTplId = s.siGuide?.sandboxTemplateId;
        if (next) {
          nextOffered = true;
          const nb = el('button', { type: 'button', class: 'glass-btn btn-primary btn-block', 'data-testid': 'next-level-btn' }, [`${t('nextLevel')} → L${next.index}`]);
          nb.addEventListener('click', () => void this.loadSpec(next));
          card.append(nb);

          const secondaryActions: HTMLElement[] = [bomBtn];
          if (s.id === 'level5_policy') {
            const sandboxBtn = el(
              'button',
              {
                type: 'button',
                class: 'glass-btn',
                'data-testid': 'pass-try-sandbox-btn',
              },
              [t('passTrySandbox')]
            );
            sandboxBtn.addEventListener('click', () => void this.enterSandbox(sandboxTplId));
            secondaryActions.push(sandboxBtn);
          }
          card.append(el('div', { class: 'pass-actions' }, secondaryActions));
        } else {
          card.append(el('p', { class: 'pass-note' }, [t('passAllSummaryNote')]));
          const sandboxBtn = el(
            'button',
            {
              type: 'button',
              class: 'glass-btn btn-primary',
              'data-testid': 'pass-try-sandbox-btn',
            },
            [t('passTrySandbox')]
          );
          sandboxBtn.addEventListener('click', () => void this.enterSandbox(sandboxTplId));
          card.append(el('div', { class: 'pass-actions' }, [sandboxBtn, bomBtn]));
        }
      } else if (!this.isArmd) {
        const deployBtn = el('button', {
          type: 'button',
          class: 'glass-btn btn-primary btn-block',
          'data-testid': 'deploy-real-arm-btn',
        }, [t('sandbox.btn.deployRealArm')]);
        deployBtn.addEventListener('click', () => this.openRealArmWizard());
        card.append(deployBtn);
      }
      results.push(card);
    }
    if (!isLevel(s) && (this.batch || this.running)) {
      const b = this.batch;
      const total = Math.max(1, b ? b.runs : this.batchTotalRuns);
      const n = b ? b.runs : this.batchProgress;
      const showNgMetric =
        Boolean(b) && (this.sandboxScene.ngRatePct > 0 || this.batchNgSampledCount > 0);
      const ngSortedText = b
        ? this.batchNgSampledCount > 0
          ? `${Math.round((b.ngSortedCorrectly / this.batchNgSampledCount) * 100)}% (${b.ngSortedCorrectly}/${this.batchNgSampledCount})`
          : `${b.ngSortedCorrectly}/0`
        : '';
      results.push(
        el('section', { class: 'glass-card batch', 'data-testid': 'batch-card' }, [
          el('div', { class: 'batch-head' }, [
            el('span', { class: 'card-title' }, [b ? t('batchSummary') : t('batchProgress')]),
            el('span', { class: 'batch-progress-value mono' }, [`${n}/${total}`]),
          ]),
          el('div', { class: 'batch-bar' }, [el('div', { class: 'batch-bar-fill', style: `width:${(n / total) * 100}%` })]),
          b
            ? el('div', { class: 'kpi-strip' }, [
                el('div', { class: 'kpi' }, [el('span', { class: 'kpi-label' }, [t('batchPassed')]), el('span', { class: 'kpi-value mono' }, [`${b.passed}/${b.runs}`])]),
                el('div', { class: 'kpi' }, [el('span', { class: 'kpi-label' }, [t('batchMeanCycle')]), el('span', { class: 'kpi-value mono' }, [`${fmt(b.meanCycleTimeS)} s`])]),
                el('div', { class: 'kpi' }, [el('span', { class: 'kpi-label' }, [t('batchUph')]), el('span', { class: 'kpi-value mono' }, [String(b.uph)])]),
                ...(showNgMetric
                  ? [
                      el('div', { class: 'kpi', 'data-testid': 'batch-ng-sorted' }, [
                        el('span', { class: 'kpi-label' }, [t('sandbox.batch.ngSorted')]),
                        el('span', { class: 'kpi-value mono' }, [ngSortedText]),
                      ]),
                    ]
                  : []),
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
    const runLabel = this.running ? t('running') : nextOffered ? t('runAgain') : t('runCycle');
    const liveBlocked = this.isLiveHardwareBlockedForSpec();
    const toolBlocked = this.hasInvalidToolSelection();
    this.dockBar.setAttribute('aria-label', t('dockAria'));
    this.dockBar.replaceChildren(
      btn('run-cycle-btn', this.running ? '◌' : '▶', runLabel, nextOffered ? 'btn-run' : 'btn-primary btn-run', () => this.track(this.runCycle(42 + this.runSeedOffset++).then(() => {})), busy || !!this.loadError || liveBlocked || toolBlocked),
      btn('stop-btn', '■', t('stop'), 'btn-danger-ghost btn-icon-sm', () => void this.stop(), !this.running),
      btn('reset-btn', '↺', t('reset'), 'btn-icon-sm', () => void this.reset(), this.loading),
      btn('apply-recommended-btn', '⚡', t('applyRecommended'), 'btn-apply', () => this.applyRecommended(), busy),
      btn('run-batch-btn', '⧉', t('runBatch'), 'btn-batch', () => this.track(this.runBatch()), busy || !!this.loadError || !this.adapter.runBatch || toolBlocked, isLevel(s)),
      btn('open-bom-btn', '¥', t('openBom'), 'btn-report', () => this.openBom(), !ready, !ready),
      btn('export-zip-btn', '⇩', t('exportZip'), 'btn-report btn-accent', () => this.exportZip(), !ready, !ready)
    );

    this.renderDeck();
    this.renderSlot();
    this.renderSandboxDeployGuide();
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
