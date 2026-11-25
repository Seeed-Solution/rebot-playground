/**
 * Custom Asset Import Modal & 4-Step Real-Arm (armd) Deployment Wizard.
 * Strictly data-driven from RealArmRequirements and PreflightEvaluation.
 */

import {
  ArmdLiveAdapter,
  type ArmdPoseBinding,
  type ArmdPoseEntry,
} from '../adapters/ArmdLiveAdapter.ts';
import { resolveSandboxPoseName } from '../engine/sandboxSpec.ts';
import type {
  ArmdDetectionResult,
  ArmdProbeResult,
  ArmdSandboxCatalogResult,
  BundleFile,
  CustomSandboxAssetV1,
  EpisodeRunResult,
  JobRunConfig,
  KeepoutBoxSpec,
  PreflightCheckItem,
  SandboxBlock,
  SandboxSceneSpec,
  ToolManifest,
} from '../adapters/types.ts';
import {
  SAMPLE_WORKSHOP_ASSET_JSON,
  buildCliDeployCommands,
  deriveRealArmRequirements,
  evaluatePreflightChecks,
  fetchAndConvertArmdSceneAsset,
  normalizeArmdHttpUrl,
  validateCustomSandboxAsset,
} from '../engine/realArmDeploy.ts';
import { pick, t } from '../i18n/index.ts';
import { trapFocus } from './BomModal.ts';
import { el } from './dom.ts';

export interface CustomAssetImportOptions {
  defaultArmdUrl?: string;
  getCurrentWorkspaceRevision?: () => number;
  onArmdUrlChange?: (url: string) => void;
  createAdapter?: () => ArmdLiveAdapter;
  onApply: (asset: CustomSandboxAssetV1, expectedRevision?: number) => void | Promise<void>;
}

export interface RealArmWizardOptions {
  templateId: string;
  config: JobRunConfig;
  bundle?: BundleFile | null;
  scene: SandboxSceneSpec;
  blocks: SandboxBlock[];
  customAsset?: CustomSandboxAssetV1 | null;
  baseKeepoutBoxes?: KeepoutBoxSpec[];
  sandboxPassed: boolean;
  defaultArmdUrl?: string;
  onArmdUrlChange?: (url: string) => void;
  createAdapter?: () => ArmdLiveAdapter;
  onTargetLabelChange?: (label: string) => void;
  onExportZip: (poseBindings?: ArmdPoseBinding[]) => void;
  onFirstRunPassed?: (res: EpisodeRunResult) => void;
  workspaceRevision?: number;
  getCurrentWorkspaceRevision?: () => number;
  registerRevisionInvalidator?: (fn: () => void) => () => void;
}

let activeImportClose: (() => void) | null = null;
let activeWizardClose: (() => void) | null = null;

function defaultEndpointUrl(): string {
  if (typeof window !== 'undefined' && typeof location !== 'undefined') {
    if (location.protocol === 'http:' && location.hostname && location.hostname !== 'localhost') {
      return location.origin;
    }
  }
  return 'http://192.168.42.1:8765';
}

function readErrorMessage(err: unknown): { code: string; message: string } {
  if (err && typeof err === 'object') {
    const anyErr = err as { code?: unknown; message?: unknown };
    const code = typeof anyErr.code === 'string' && anyErr.code ? anyErr.code : 'ERROR';
    const message = typeof anyErr.message === 'string' && anyErr.message ? anyErr.message : code;
    return { code, message };
  }
  return { code: 'ERROR', message: String(err) };
}

/** Open a focus-trapped modal for importing local JSON or syncing Agent scenes from armd. */
export function openCustomAssetImportModal(opts: CustomAssetImportOptions): { close: () => void } {
  activeImportClose?.();
  const existing = document.querySelector<HTMLElement>('[data-testid="import-asset-modal"]');
  existing?.remove();

  const lastFocus = document.activeElement as HTMLElement | null;
  let activeTab: 'local' | 'armd' = 'local';
  let armdUrl = opts.defaultArmdUrl || defaultEndpointUrl();
  let catalog: ArmdSandboxCatalogResult | null = null;
  let busy = false;
  let closed = false;
  let requestSeq = 0;

  const closeBtn = el('button', {
    type: 'button',
    class: 'modal-close',
    'data-testid': 'import-asset-close-btn',
    'aria-label': t('close'),
    title: t('close'),
  }, ['✕']);

  const tabLocalBtn = el('button', {
    type: 'button',
    role: 'tab',
    class: 'import-asset-tab is-active',
    'data-testid': 'import-asset-tab-local',
    'aria-selected': 'true',
  }, [t('importAsset.tabLocal')]);

  const tabArmdBtn = el('button', {
    type: 'button',
    role: 'tab',
    class: 'import-asset-tab',
    'data-testid': 'import-asset-tab-armd',
    'aria-selected': 'false',
  }, [t('importAsset.tabArmd')]);

  const fileInput = el('input', {
    type: 'file',
    accept: '.json,application/json',
    class: 'import-asset-file-input',
    'data-testid': 'import-asset-file-input',
  }) as HTMLInputElement;
  fileInput.hidden = true;

  const uploadBtn = el('button', {
    type: 'button',
    class: 'btn btn-sm',
    'data-testid': 'import-asset-upload-btn',
  }, [t('importAsset.uploadFile')]);

  const sampleBtn = el('button', {
    type: 'button',
    class: 'btn btn-sm',
    'data-testid': 'import-asset-sample-btn',
  }, [t('importAsset.loadSample')]);

  const textarea = el('textarea', {
    class: 'import-asset-textarea mono',
    'data-testid': 'import-asset-textarea',
    rows: '12',
    spellcheck: 'false',
    placeholder: SAMPLE_WORKSHOP_ASSET_JSON,
  }) as HTMLTextAreaElement;

  const armdUrlInput = el('input', {
    type: 'text',
    class: 'wizard-url-input mono',
    'data-testid': 'import-armd-url-input',
    placeholder: 'http://192.168.42.1:8765',
    'aria-label': t('realArm.urlLabel'),
  }) as HTMLInputElement;
  armdUrlInput.value = armdUrl;

  const fetchCatBtn = el('button', {
    type: 'button',
    class: 'btn btn-primary btn-sm',
    'data-testid': 'import-armd-fetch-btn',
  }, [t('importAsset.armdFetch')]);

  const loadActiveBtn = el('button', {
    type: 'button',
    class: 'btn btn-sm',
    'data-testid': 'import-armd-active-btn',
  }, [t('importAsset.armdLoadActive')]);

  const armdStatusEl = el('div', {
    class: 'import-armd-status',
    'data-testid': 'import-armd-status',
  }, [t('importAsset.armdEmpty')]);

  const armdListEl = el('div', {
    class: 'import-armd-list',
    'data-testid': 'import-armd-scene-list',
  });

  const localPane = el('div', { class: 'import-local-pane', 'data-testid': 'import-local-pane' }, [
    el('div', { class: 'import-asset-toolbar' }, [uploadBtn, sampleBtn, fileInput]),
    textarea,
  ]);

  const armdPane = el('div', { class: 'import-armd-pane', 'data-testid': 'import-armd-pane' }, [
    el('div', { class: 'import-armd-row' }, [armdUrlInput, fetchCatBtn, loadActiveBtn]),
    armdStatusEl,
    armdListEl,
  ]);
  armdPane.hidden = true;

  const errBox = el('div', {
    class: 'wizard-alert wizard-alert-block',
    role: 'alert',
    'data-testid': 'import-asset-error',
  });
  errBox.hidden = true;

  const applyBtn = el('button', {
    type: 'button',
    class: 'btn btn-primary',
    'data-testid': 'import-asset-apply-btn',
  }, [t('importAsset.apply')]);

  const cancelBtn = el('button', {
    type: 'button',
    class: 'btn',
    'data-testid': 'import-asset-cancel-btn',
  }, [t('cancel')]);

  const showError = (msg: string | null) => {
    errBox.hidden = !msg;
    errBox.textContent = msg ?? '';
  };

  const makeAdapter = () => {
    const norm = normalizeArmdHttpUrl(armdUrl);
    if (!norm.ok) {
      throw new Error(norm.error);
    }
    const adapter = opts.createAdapter ? opts.createAdapter() : new ArmdLiveAdapter();
    adapter.configureEndpoint(norm.url);
    return adapter;
  };

  const syncTabs = () => {
    const isLocal = activeTab === 'local';
    tabLocalBtn.classList.toggle('is-active', isLocal);
    tabLocalBtn.setAttribute('aria-selected', String(isLocal));
    tabArmdBtn.classList.toggle('is-active', !isLocal);
    tabArmdBtn.setAttribute('aria-selected', String(!isLocal));
    localPane.hidden = !isLocal;
    armdPane.hidden = isLocal;
    applyBtn.hidden = !isLocal;
  };

  const renderCatalog = () => {
    if (closed) return;
    armdUrlInput.disabled = busy;
    fetchCatBtn.disabled = busy;
    loadActiveBtn.disabled = busy;
    fetchCatBtn.textContent = busy ? t('importAsset.armdFetching') : t('importAsset.armdFetch');

    if (!catalog) {
      armdStatusEl.textContent = t('importAsset.armdEmpty');
      armdListEl.replaceChildren();
      return;
    }
    if (!catalog.reachable || catalog.unsupported || catalog.error) {
      armdStatusEl.textContent = catalog.mixedContentBlocked
        ? t('importAsset.armdMixedContent')
        : catalog.unsupported
          ? t('importAsset.armdUnsupported')
          : catalog.error || 'CONNECTION';
      armdListEl.replaceChildren();
      return;
    }

    armdStatusEl.textContent = t('importAsset.armdActiveLine', {
      mode: catalog.mode,
      scene: catalog.activeScene,
      tool: catalog.activeTool,
      policy: catalog.activePolicy || 'none',
    });

    const items = catalog.scenes.map((sc) => {
      const loadBtn = el('button', {
        type: 'button',
        class: 'btn btn-sm btn-primary',
        'data-testid': `import-armd-load-${sc.id}`,
      }, [t('importAsset.armdLoadBtn')]);
      loadBtn.disabled = busy;
      loadBtn.addEventListener('click', () => {
        void loadSceneFromArmd(sc.id);
      });

      const badge = el('span', { class: 'wizard-pill' }, [
        sc.builtin ? t('importAsset.armdBadgeBuiltin') : t('importAsset.armdBadgeAgent'),
      ]);

      return el('div', { class: 'import-armd-item', 'data-testid': `import-armd-item-${sc.id}` }, [
        el('div', { class: 'import-armd-item-meta' }, [
          el('div', { class: 'import-armd-item-head' }, [
            el('span', { class: 'mono' }, [sc.id]),
            badge,
          ]),
          el('span', { class: 'wizard-hint' }, [sc.name]),
        ]),
        loadBtn,
      ]);
    });
    armdListEl.replaceChildren(...items);
  };

  const fetchCatalog = async () => {
    if (busy || closed) return;
    const reqId = ++requestSeq;
    busy = true;
    showError(null);
    renderCatalog();
    try {
      const adapter = makeAdapter();
      const nextCatalog = await adapter.fetchSandboxCatalog();
      if (closed || reqId !== requestSeq || activeTab !== 'armd') return;
      catalog = nextCatalog;
      if (!catalog.reachable || catalog.unsupported || catalog.error) {
        showError(
          catalog.mixedContentBlocked
            ? t('importAsset.armdMixedContent')
            : catalog.unsupported
              ? t('importAsset.armdUnsupported')
              : catalog.error || 'ARMD_UNREACHABLE'
        );
      }
    } catch (err) {
      if (closed || reqId !== requestSeq) return;
      showError(err instanceof Error ? err.message : String(err));
    } finally {
      if (!closed && reqId === requestSeq) {
        busy = false;
        renderCatalog();
      }
    }
  };

  const loadSceneFromArmd = async (sceneId?: string) => {
    if (busy || closed) return;
    const reqId = ++requestSeq;
    const startRev = opts.getCurrentWorkspaceRevision?.();
    busy = true;
    showError(null);
    renderCatalog();
    try {
      const adapter = makeAdapter();
      const res = await fetchAndConvertArmdSceneAsset(adapter, sceneId);
      if (closed || reqId !== requestSeq || activeTab !== 'armd') return;
      if (res.ok) catalog = res.catalog;
      else if (res.catalog) catalog = res.catalog;
      if (!res.ok) {
        showError(
          res.code === 'MIXED_CONTENT'
            ? t('importAsset.armdMixedContent')
            : res.code === 'UNSUPPORTED'
              ? t('importAsset.armdUnsupported')
              : res.error
        );
        return;
      }
      if (startRev !== undefined && opts.getCurrentWorkspaceRevision?.() !== startRev) {
        showError('Workspace state changed while loading remote scene.');
        return;
      }
      await opts.onApply(res.asset, startRev);
      if (closed || reqId !== requestSeq) return;
      opts.onArmdUrlChange?.(adapter.getApiBaseUrl());
      close();
    } catch (err) {
      if (closed || reqId !== requestSeq) return;
      showError(err instanceof Error ? err.message : String(err));
    } finally {
      if (!closed && reqId === requestSeq) {
        busy = false;
        renderCatalog();
      }
    }
  };

  tabLocalBtn.addEventListener('click', () => {
    activeTab = 'local';
    requestSeq++;
    busy = false;
    showError(null);
    syncTabs();
  });

  tabArmdBtn.addEventListener('click', () => {
    activeTab = 'armd';
    requestSeq++;
    busy = false;
    showError(null);
    syncTabs();
    renderCatalog();
  });

  armdUrlInput.addEventListener('input', () => {
    armdUrl = armdUrlInput.value;
    requestSeq++;
    busy = false;
    catalog = null;
    showError(null);
    renderCatalog();
  });

  fetchCatBtn.addEventListener('click', () => {
    void fetchCatalog();
  });

  loadActiveBtn.addEventListener('click', () => {
    void loadSceneFromArmd();
  });

  uploadBtn.addEventListener('click', () => {
    fileInput.click();
  });

  fileInput.addEventListener('change', () => {
    const file = fileInput.files?.[0];
    if (!file) return;
    if (typeof file.text === 'function') {
      void file.text().then((txt) => {
        textarea.value = txt;
        showError(null);
      });
    }
  });

  sampleBtn.addEventListener('click', () => {
    textarea.value = SAMPLE_WORKSHOP_ASSET_JSON;
    showError(null);
  });

  const dialog = el('div', {
    class: 'modal-dialog wizard-modal-dialog',
    role: 'dialog',
    'aria-modal': 'true',
    'aria-labelledby': 'import-asset-title',
  }, [
    el('header', { class: 'modal-head' }, [
      el('div', {}, [
        el('h2', { id: 'import-asset-title' }, [t('importAsset.title')]),
        el('p', { class: 'python-modal-sub' }, [t('importAsset.subtitle')]),
      ]),
      closeBtn,
    ]),
    el('div', { class: 'import-asset-tabs', role: 'tablist' }, [tabLocalBtn, tabArmdBtn]),
    localPane,
    armdPane,
    errBox,
    el('footer', { class: 'modal-foot' }, [cancelBtn, applyBtn]),
  ]);

  const backdrop = el('div', {
    class: 'modal-backdrop',
    'data-testid': 'import-asset-modal',
  }, [dialog]);

  const close = () => {
    closed = true;
    requestSeq++;
    if (activeImportClose === close) activeImportClose = null;
    document.removeEventListener('keydown', onKeyDown);
    backdrop.remove();
    if (lastFocus && lastFocus.isConnected) {
      lastFocus.focus({ preventScroll: true });
    }
  };

  activeImportClose = close;

  const onKeyDown = (e: KeyboardEvent) => {
    if (e.key === 'Escape') {
      e.preventDefault();
      close();
      return;
    }
    trapFocus(dialog, e);
  };

  applyBtn.addEventListener('click', () => {
    if (busy || closed) return;
    let parsed: unknown;
    try {
      parsed = JSON.parse(textarea.value);
    } catch (err) {
      showError(t('importAsset.invalidJson', { error: (err as Error)?.message ?? String(err) }));
      return;
    }
    const res = validateCustomSandboxAsset(parsed);
    if (!res.ok) {
      showError(res.error);
      return;
    }
    const reqId = ++requestSeq;
    const startRev = opts.getCurrentWorkspaceRevision?.();
    showError(null);
    busy = true;
    applyBtn.disabled = true;
    void (async () => {
      try {
        await opts.onApply(res.asset, startRev);
        if (!closed && reqId === requestSeq) close();
      } catch (err) {
        if (!closed && reqId === requestSeq) showError(err instanceof Error ? err.message : String(err));
      } finally {
        if (!closed && reqId === requestSeq) {
          busy = false;
          applyBtn.disabled = false;
        }
      }
    })();
  });

  closeBtn.addEventListener('click', close);
  cancelBtn.addEventListener('click', close);
  backdrop.addEventListener('click', (e) => {
    if (e.target === backdrop) close();
  });

  syncTabs();
  document.addEventListener('keydown', onKeyDown);
  document.body.append(backdrop);
  closeBtn.focus({ preventScroll: true });
  return { close };
}

/** Open the 4-step guided Real-Arm Deployment Wizard modal. */
export function openRealArmWizardModal(opts: RealArmWizardOptions): { close: () => void } {
  activeWizardClose?.();
  const existing = document.querySelector<HTMLElement>('[data-testid="real-arm-wizard-modal"]');
  existing?.remove();

  const lastFocus = document.activeElement as HTMLElement | null;
  const adapter = opts.createAdapter ? opts.createAdapter() : new ArmdLiveAdapter();
  let blocks: SandboxBlock[] = opts.blocks.map((b) => ({ ...b }));
  let currentStep: 1 | 2 | 3 | 4 = 1;
  let armdUrl = opts.defaultArmdUrl || defaultEndpointUrl();
  let probe: ArmdProbeResult | null = null;
  let probedUrl: string | null = null;
  let probing = false;
  let syncing = false;
  let syncDone = false;
  let syncedUrl: string | null = null;
  let syncedRevision: number | null = null;
  let probeSeq = 0;
  let syncSeq = 0;
  let visionSeq = 0;
  let busyPoseName: string | null = null;
  let testingVision = false;
  let visionTestResult: ArmdDetectionResult | null = null;
  let safetyAck = false;
  let runningFirstCycle = false;
  let activeRunBlockIdx: number | null = null;
  let firstRunResult: EpisodeRunResult | null = null;
  let actionError: { code: string; message: string } | null = null;
  let leasePreemptHolder: string | null = null;
  let preemptConfirmOpen = false;
  let runAbortCtl: AbortController | null = null;
  let poseAbortCtl: AbortController | null = null;
  let activeRunSeq = 0;
  let estopClickSeq = 0;
  let estopErrorSeq = 0;
  let closed = false;
  const poseBindings = new Map<string, ArmdPoseBinding>();
  let poseVerificationError: string | null = null;
  let poseVerificationBlocked = false;
  let authBusy = false;
  let operatorPinDraft = '';

  const SHA256_HEX_RE = /^[0-9a-fA-F]{64}$/;

  const getEndpointUrl = (): string => {
    if (typeof adapter.getApiBaseUrl === 'function') {
      const apiUrl = adapter.getApiBaseUrl();
      if (apiUrl) return apiUrl;
    }
    if (probe?.apiBaseUrl) return probe.apiBaseUrl;
    const norm = normalizeArmdHttpUrl(armdUrl);
    return norm.ok ? norm.url : armdUrl;
  };

  const resetEndpointState = (preserveBindings = false) => {
    visionSeq++;
    testingVision = false;
    busyPoseName = null;
    probe = null;
    actionError = null;
    leasePreemptHolder = null;
    if (preserveBindings) return;
    probedUrl = null;
    visionTestResult = null;
    safetyAck = false;
    syncDone = false;
    syncedUrl = null;
    syncedRevision = null;
    poseBindings.clear();
    poseVerificationError = null;
    poseVerificationBlocked = false;
    authBusy = false;
    operatorPinDraft = '';
  };

  const closeBtn = el('button', {
    type: 'button',
    class: 'modal-close',
    'data-testid': 'wizard-close-btn',
    'aria-label': t('close'),
    title: t('close'),
  }, ['✕']);

  const estopBtn = el('button', {
    type: 'button',
    class: 'btn wizard-estop-btn',
    'data-testid': 'wizard-estop-btn',
  }, [t('realArm.estopBtn')]);

  const stepBar = el('div', { class: 'wizard-steps', role: 'tablist' });
  const bodyHost = el('div', { class: 'wizard-body' });
  const footHost = el('footer', { class: 'modal-foot wizard-foot' });

  const dialog = el('div', {
    class: 'modal-dialog wizard-modal-dialog',
    role: 'dialog',
    'aria-modal': 'true',
    'aria-labelledby': 'real-arm-wizard-title',
  }, [
    el('header', { class: 'modal-head' }, [
      el('div', {}, [
        el('h2', { id: 'real-arm-wizard-title' }, [t('realArm.title')]),
        el('p', { class: 'python-modal-sub' }, [t('realArm.subtitle')]),
      ]),
      el('div', { class: 'wizard-head-actions' }, [estopBtn, closeBtn]),
    ]),
    stepBar,
    bodyHost,
    footHost,
  ]);

  const backdrop = el('div', {
    class: 'modal-backdrop',
    'data-testid': 'real-arm-wizard-modal',
  }, [dialog]);

  const resolveWizardToolPack = (
    toolId: string
  ): {
    manifest: ToolManifest | Record<string, any> | null;
    xml: string | null;
  } => {
    const b = opts.bundle;
    if (!b) return { manifest: null, xml: null };
    const pack = b.tool_packs?.[toolId];
    const packManifest =
      pack?.tool_manifest && typeof pack.tool_manifest === 'object' && !Array.isArray(pack.tool_manifest)
        ? pack.tool_manifest
        : null;
    const topManifest =
      b.tool_manifest &&
      typeof b.tool_manifest === 'object' &&
      !Array.isArray(b.tool_manifest) &&
      (String(b.tool_manifest.id ?? '').trim() === toolId || String(b.tool_id ?? '').trim() === toolId)
        ? b.tool_manifest
        : null;
    const xml = typeof pack?.tool_xml === 'string' && pack.tool_xml.trim() ? pack.tool_xml : null;
    return { manifest: packManifest ?? topManifest, xml };
  };

  const currentRequirements = () =>
    deriveRealArmRequirements({
      templateId: opts.templateId,
      config: opts.config,
      blocks,
      scene: opts.scene,
      customAsset: opts.customAsset,
      baseKeepoutBoxes: opts.baseKeepoutBoxes,
    });

  const isValidJointNames = (v: unknown): v is string[] =>
    Array.isArray(v) && v.length > 0 && v.every((j) => typeof j === 'string' && j.trim().length > 0);

  const workflowPoseSpecs = (
    req: ReturnType<typeof currentRequirements>
  ): Array<{ name: string; role: string; labelZh: string; labelEn: string }> => {
    const list: Array<{ name: string; role: string; labelZh: string; labelEn: string }> = [];
    const seen = new Set<string>();
    for (const p of req.requiredPoses) {
      const resolvedName = resolveSandboxPoseName(p.name || p.role, 'primary');
      if (!resolvedName || seen.has(resolvedName)) continue;
      seen.add(resolvedName);
      list.push({
        ...p,
        name: resolvedName,
      });
    }
    const homeName = resolveSandboxPoseName('home', 'home');
    if (!seen.has(homeName)) {
      list.push({
        name: homeName,
        role: 'home',
        labelZh: '归位点 (home)',
        labelEn: 'Home Pose (home)',
      });
    }
    return list;
  };

  const isValidPoseBinding = (b: ArmdPoseBinding | undefined): b is ArmdPoseBinding =>
    Boolean(
      b &&
        typeof b.pose_id === 'string' &&
        b.pose_id.trim().length > 0 &&
        typeof b.content_sha256 === 'string' &&
        SHA256_HEX_RE.test(b.content_sha256) &&
        isValidJointNames(b.joint_names)
    );

  const areAllWorkflowPosesVerified = (req: ReturnType<typeof currentRequirements>): boolean =>
    workflowPoseSpecs(req).every((p) => isValidPoseBinding(poseBindings.get(p.name)));

  const getExportPoseBindings = (req: ReturnType<typeof currentRequirements>): ArmdPoseBinding[] => {
    const out: ArmdPoseBinding[] = [];
    for (const spec of workflowPoseSpecs(req)) {
      const b = poseBindings.get(spec.name);
      if (isValidPoseBinding(b)) out.push({ ...b, joint_names: [...b.joint_names!] });
    }
    return out;
  };

  const verifyExistingBindingsAgainstPoses = (
    poses: ReadonlyArray<ArmdPoseEntry>,
    req: ReturnType<typeof currentRequirements>,
    skipPoseName?: string
  ) => {
    const byName = new Map<string, ArmdPoseEntry>();
    for (const rawPose of poses) {
      const pose = rawPose as ArmdPoseEntry;
      if (pose && typeof pose.name === 'string') {
        byName.set(pose.name, pose);
      }
    }
    const reqNames = new Set(workflowPoseSpecs(req).map((p) => p.name));
    for (const reqName of reqNames) {
      const entry = byName.get(reqName);
      if (entry && entry.stale !== undefined && entry.stale !== null && entry.stale !== false) {
        poseBindings.delete(reqName);
        poseVerificationBlocked = true;
        poseVerificationError = `DATA_STALE: Pose '${reqName}' is marked stale; re-teach before exporting.`;
        return;
      }
    }
    for (const [verifiedName, expected] of poseBindings.entries()) {
      if (verifiedName === skipPoseName || !reqNames.has(verifiedName as any)) continue;
      const actual = byName.get(verifiedName);
      if (!actual) {
        poseVerificationBlocked = true;
        poseVerificationError = `POSE_DRIFT_DETECTED: Previously verified pose '${verifiedName}' missing in readback.`;
        return;
      }
      const actualId = String(actual.pose_id ?? actual.id ?? '').trim();
      const actualSha = typeof actual.content_sha256 === 'string' ? actual.content_sha256.trim() : '';
      const actualJoints = isValidJointNames(actual.joint_names) ? actual.joint_names : null;
      const jointsMatch =
        actualJoints !== null &&
        actualJoints.length === (expected.joint_names?.length ?? 0) &&
        actualJoints.every((j, idx) => j === expected.joint_names?.[idx]);
      if (actualId !== expected.pose_id || actualSha !== expected.content_sha256 || !jointsMatch) {
        poseVerificationBlocked = true;
        poseVerificationError = `POSE_DRIFT_DETECTED: Previously verified pose '${verifiedName}' changed on device; re-verify before exporting.`;
        return;
      }
    }
  };

  const formatWizardCliCommands = (sceneId: string) => {
    const norm = normalizeArmdHttpUrl(armdUrl);
    const fullEndpoint = norm.ok ? norm.url.replace(/\/+$/, '') : 'http://192.168.42.1:8765';
    const base = buildCliDeployCommands(sceneId, norm.ok ? norm.hostname : '192.168.42.1');
    const quotedEndpoint = /[^A-Za-z0-9._:/-]/.test(fullEndpoint)
      ? `'${fullEndpoint.replace(/'/g, "'\\''")}'`
      : fullEndpoint;
    return {
      ...base,
      applyProfile: `REBOT_HOST=${quotedEndpoint} rebot-scene apply-profile deploy_profile.json --yes`,
      runPc: `REBOT_HOST=${quotedEndpoint} python3 main.py`,
    };
  };

  const isExportBlocked = (req: ReturnType<typeof currentRequirements>): boolean =>
    isStaleWorkspace() || runningFirstCycle || poseVerificationBlocked || !areAllWorkflowPosesVerified(req);

  const handleExportZipClick = () => {
    const reqNow = currentRequirements();
    if (isExportBlocked(reqNow)) return;
    opts.onExportZip(getExportPoseBindings(reqNow));
  };

  const isStaleWorkspace = () =>
    opts.workspaceRevision !== undefined &&
    opts.getCurrentWorkspaceRevision !== undefined &&
    opts.getCurrentWorkspaceRevision() !== opts.workspaceRevision;

  const isProfileSynced = () =>
    Boolean(
      syncDone &&
        probedUrl &&
        syncedUrl === probedUrl &&
        syncedRevision === (opts.workspaceRevision ?? null) &&
        !isStaleWorkspace()
    );

  const currentEvaluation = () => {
    const req = currentRequirements();
    const toolPack = opts.bundle?.tool_packs?.[req.toolId];
    const expectedToolManifest =
      toolPack?.tool_manifest ??
      (opts.bundle?.tool_id === req.toolId ? opts.bundle?.tool_manifest : null) ??
      null;
    const expectedToolXml = toolPack?.tool_xml ?? null;
    const baseEval = evaluatePreflightChecks({
      requirements: req,
      probe,
      sandboxPassed: opts.sandboxPassed,
      safetyAck,
      profileSynced: isProfileSynced(),
      visionTestResult,
      expectedToolManifest,
      expectedToolXml,
    });
    if (!isStaleWorkspace()) {
      return baseEval;
    }
    const staleItem: PreflightCheckItem = {
      id: 'workspace_stale',
      status: 'block',
      titleZh: '工作台状态已变更，请重新打开部署向导',
      titleEn: 'Workspace changed while wizard was open',
      detailZh: '当前场景、工作流或自定义资产已被修改或导入，请关闭并重新通过仿真验证后再部署。',
      detailEn: 'The sandbox scene, blocks, or custom asset changed after this wizard opened. Reopen after passing simulation.',
    };
    return {
      items: [staleItem, ...baseEval.items],
      blockers: [staleItem, ...baseEval.blockers],
      canSyncProfile: false,
      canTeachPoses: false,
      canRunFirstCycle: false,
    };
  };

  const handleLeaseOrActionError = (err: unknown) => {
    const { code, message } = readErrorMessage(err);
    if (code === 'LEASE_BUSY') {
      const anyErr = err as { holder?: unknown };
      leasePreemptHolder = String(anyErr?.holder || probe?.observation?.lease_owner || 'cockpit');
      preemptConfirmOpen = false;
    }
    actionError = { code, message };
  };

  const renderPreemptBanner = (): HTMLElement | null => {
    if (!leasePreemptHolder) return null;
    const preemptBtn = el('button', {
      type: 'button',
      class: 'btn btn-danger btn-sm',
      'data-testid': 'wizard-preempt-btn',
    }, [t('realArm.preemptBtn')]);
    preemptBtn.addEventListener('click', () => {
      if (!preemptConfirmOpen) {
        preemptConfirmOpen = true;
        render();
        return;
      }
      const myProbeSeq = ++probeSeq;
      void (async () => {
        try {
          await adapter.preemptLease();
          if (closed || myProbeSeq !== probeSeq) return;
          leasePreemptHolder = null;
          preemptConfirmOpen = false;
          actionError = null;
          const nextProbe = await adapter.probeDevice();
          if (closed || myProbeSeq !== probeSeq) return;
          probe = nextProbe;
          probedUrl = nextProbe.reachable ? getEndpointUrl() : null;
        } catch (err) {
          if (closed || myProbeSeq !== probeSeq) return;
          handleLeaseOrActionError(err);
        }
        if (!closed) render();
      })();
    });

    return el('div', { class: 'wizard-alert wizard-alert-warn', 'data-testid': 'wizard-preempt-banner' }, [
      el('div', { class: 'wizard-alert-row' }, [
        el('span', {}, [t('realArm.preemptHint', { holder: leasePreemptHolder })]),
        preemptBtn,
      ]),
      preemptConfirmOpen
        ? el('p', { class: 'wizard-confirm-note' }, [
            t('armdPreemptConfirmBody', { holder: leasePreemptHolder }),
          ])
        : null,
    ]);
  };

  const renderErrorBanner = (): HTMLElement | null => {
    if (!actionError) return null;
    const isFault = /FAULT|ESTOP|COLLISION|THERMAL|BUS_LOSS|JOINT_LIMIT|FOLLOWING_ERROR/i.test(
      actionError.code
    );
    return el('div', {
      class: `wizard-alert ${isFault ? 'wizard-alert-block' : 'wizard-alert-warn'}`,
      role: 'alert',
      'data-testid': 'wizard-action-error',
    }, [
      isFault
        ? t('realArm.faultNotice', { code: actionError.code, message: actionError.message })
        : `${actionError.code}: ${actionError.message}`,
    ]);
  };

  const renderStep1 = (req: ReturnType<typeof currentRequirements>, evalRes: ReturnType<typeof currentEvaluation>): HTMLElement[] => {
    const urlInput = el('input', {
      type: 'text',
      class: 'wizard-url-input mono',
      'data-testid': 'wizard-armd-url',
      placeholder: 'http://192.168.42.1:8765',
      'aria-label': t('realArm.urlLabel'),
    }) as HTMLInputElement;
    urlInput.value = armdUrl;
    urlInput.disabled = probing || runningFirstCycle;
    urlInput.addEventListener('input', () => {
      armdUrl = urlInput.value;
      probeSeq++;
      syncSeq++;
      resetEndpointState();
      render();
    });

    const probeBtn = el('button', {
      type: 'button',
      class: 'btn btn-primary btn-sm',
      'data-testid': 'wizard-probe-btn',
    }, [probing ? t('realArm.probing') : t('realArm.probeBtn')]);
    probeBtn.disabled = probing || runningFirstCycle;
    probeBtn.addEventListener('click', () => {
      const norm = normalizeArmdHttpUrl(armdUrl);
      const prevProbedUrl = probedUrl;
      const isSameEndpoint = Boolean(norm.ok && prevProbedUrl && norm.url === prevProbedUrl);
      const myProbeSeq = ++probeSeq;
      syncSeq++;
      resetEndpointState(isSameEndpoint);
      probing = true;
      render();
      void (async () => {
        try {
          if (!norm.ok) {
            throw new Error(norm.error);
          }
          adapter.configureEndpoint(norm.url);
          const nextProbe = await adapter.probeDevice();
          if (closed || myProbeSeq !== probeSeq) return;
          probe = nextProbe;
          if (nextProbe.reachable) {
            probedUrl = getEndpointUrl();
            opts.onArmdUrlChange?.(probedUrl);
            if (isSameEndpoint) {
              poseVerificationBlocked = false;
              poseVerificationError = null;
            }
            verifyExistingBindingsAgainstPoses(nextProbe.poses as ArmdPoseEntry[], currentRequirements());
          } else {
            probedUrl = null;
          }
        } catch (err) {
          if (closed || myProbeSeq !== probeSeq) return;
          handleLeaseOrActionError(err);
        } finally {
          if (myProbeSeq === probeSeq) {
            probing = false;
            if (!closed) render();
          }
        }
      })();
    });

    const isActTpl =
      req.templateId === 'template_module_assembly' ||
      req.templateId === 'template_dual_cable' ||
      req.templateId === 'level8_assembly' ||
      req.templateId === 'level9_dual_cable';
    const isDualAct = req.templateId === 'template_dual_cable' || req.templateId === 'level9_dual_cable';

    const reqPills = el(
      'div',
      { class: 'wizard-req-pills' },
      isActTpl
        ? [
            el('span', { class: 'wizard-pill mono' }, [isDualAct ? 'Robot: Dual B601-DM (14-DOF)' : 'Robot: B601-DM (7-DOF)']),
            el('span', { class: 'wizard-pill mono' }, [`Tool: ${req.toolId}`]),
            el('span', { class: 'wizard-pill mono' }, [isDualAct ? 'Policy: Dual-Cam ACT-lite' : 'Policy: ACT-lite (24-step)']),
            el('span', { class: 'wizard-pill mono' }, ['Deploy: rebot-policy (SG2002 / PC)']),
            el('span', { class: 'wizard-pill mono' }, [`Cap: <= ${req.firstRunSpeedScale.toFixed(2)}x`]),
          ]
        : [
            el('span', { class: 'wizard-pill mono' }, [`Robot: ${req.robot}`]),
            el('span', { class: 'wizard-pill mono' }, [`Tool: ${req.toolId}`]),
            ...(req.targetLabel ? [el('span', { class: 'wizard-pill mono' }, [`Label: ${req.targetLabel}`])] : []),
            el('span', { class: 'wizard-pill mono' }, [`Poses: ${req.requiredPoses.map((p) => p.name).join(', ') || 'none'}`]),
            el('span', { class: 'wizard-pill mono' }, [`Cap: <= ${req.firstRunSpeedScale.toFixed(2)}x`]),
          ]
    );

    const checklist = el(
      'div',
      { class: 'wizard-preflight-list', 'data-testid': 'wizard-preflight-list' },
      evalRes.items.map((item) => {
        // Step 4 safety confirmation is not a Step 1 failure; display calmly as a future step reminder
        const isDeferredAck = item.id === 'safety_ack' && item.status === 'block';
        const isActPolicyItem = isActTpl && item.id === 'policy_daemon' && item.status === 'block';
        const visualCls = isDeferredAck ? 'is-info' : `is-${item.status}`;
        const badgeText = isDeferredAck
          ? pick('第 4 步确认', 'STEP 4')
          : isActPolicyItem
            ? pick('端侧 CLI', 'EDGE CLI')
            : item.status.toUpperCase();
        const fixText = isActPolicyItem
          ? pick(
              'ACT 端到端策略需导出部署包后在真机/PC 上运行：rebot-policy --policy onnx:<dir> --i-am-at-the-arm（armd 底层护栏自动生效）。',
              'Export the ACT bundle and run on device/PC: rebot-policy --policy onnx:<dir> --i-am-at-the-arm (armd guard stays active).'
            )
          : pick(item.fixZh || '', item.fixEn || '');
        return el('div', {
          class: `wizard-preflight-item ${visualCls}`,
          'data-testid': `wizard-check-${item.id}`,
          'data-status': item.status,
          style: isDeferredAck
            ? 'border-color:rgba(148,163,184,0.28); background:rgba(148,163,184,0.06);'
            : '',
        }, [
          el('div', { class: 'wizard-preflight-head' }, [
            el('span', { class: 'wizard-preflight-badge mono' }, [badgeText]),
            el('span', { class: 'wizard-preflight-title' }, [pick(item.titleZh, item.titleEn)]),
          ]),
          el('p', { class: 'wizard-preflight-detail' }, [pick(item.detailZh, item.detailEn)]),
          fixText ? el('p', { class: 'wizard-preflight-fix' }, [fixText]) : null,
        ]);
      })
    );

    const cliCmds = formatWizardCliCommands(req.templateId);
    const cliExportBtn = el('button', {
      type: 'button',
      class: 'btn btn-sm',
      'data-testid': 'wizard-cli-export-btn',
    }, [t('realArm.exportZipBtn')]);
    cliExportBtn.disabled = isExportBlocked(req);
    cliExportBtn.addEventListener('click', handleExportZipClick);

    const authState =
      typeof (adapter as any).getAuthState === 'function' ? (adapter as any).getAuthState() : null;
    const authEnforced = Boolean((probe as any)?.authEnforced ?? authState?.authEnforced);
    let authCard: HTMLElement | null = null;
    if (probe?.reachable && authEnforced) {
      const unlocked = Boolean(authState?.hasToken && authState?.role === 'operator');
      const pinInput = el('input', {
        type: 'password',
        class: 'wizard-url-input mono',
        'data-testid': 'wizard-operator-pin',
        placeholder: 'Operator PIN',
        'aria-label': 'Operator PIN',
      }) as HTMLInputElement;
      pinInput.value = operatorPinDraft;
      pinInput.disabled = authBusy || runningFirstCycle || unlocked;
      pinInput.addEventListener('input', () => {
        operatorPinDraft = pinInput.value;
      });

      const unlockBtn = el('button', {
        type: 'button',
        class: 'btn btn-primary btn-sm',
        'data-testid': 'wizard-unlock-btn',
      }, [authBusy ? '...' : unlocked ? 'Unlocked' : 'Unlock']);
      unlockBtn.disabled = authBusy || runningFirstCycle || unlocked;
      unlockBtn.addEventListener('click', () => {
        if (authBusy || unlocked || typeof (adapter as any).unlockOperator !== 'function') return;
        const myProbeSeq = probeSeq;
        authBusy = true;
        actionError = null;
        render();
        void (async () => {
          try {
            const res = await (adapter as any).unlockOperator(operatorPinDraft);
            if (closed || myProbeSeq !== probeSeq) return;
            operatorPinDraft = '';
            if (!res?.ok) {
              actionError = {
                code: res?.code || 'AUTH_FAILED',
                message: res?.error || 'Operator unlock failed.',
              };
            }
          } catch (err) {
            if (closed || myProbeSeq !== probeSeq) return;
            handleLeaseOrActionError(err);
          } finally {
            if (!closed && myProbeSeq === probeSeq) {
              authBusy = false;
              render();
            }
          }
        })();
      });

      const lockBtn = el('button', {
        type: 'button',
        class: 'btn btn-sm',
        'data-testid': 'wizard-lock-btn',
      }, ['Lock']);
      lockBtn.disabled = authBusy || runningFirstCycle || !unlocked;
      lockBtn.addEventListener('click', () => {
        if (authBusy || !unlocked || typeof (adapter as any).lockOperator !== 'function') return;
        authBusy = true;
        render();
        void (adapter as any)
          .lockOperator()
          .then((revoked: boolean | void) => {
            if (!closed && revoked === false) {
              actionError = {
                code: 'LOCK_REVOKE_FAILED',
                message: 'Failed to revoke operator session on device.',
              };
            }
          })
          .catch((err: any) => {
            if (!closed) {
              handleLeaseOrActionError(err);
            }
          })
          .finally(() => {
            if (!closed) {
              authBusy = false;
              render();
            }
          });
      });

      authCard = el('div', { class: 'wizard-card', 'data-testid': 'wizard-auth-card' }, [
        el('div', { class: 'wizard-url-row' }, [
          el('label', { class: 'wizard-field-label' }, ['Operator PIN']),
          pinInput,
          unlockBtn,
          lockBtn,
        ]),
      ]);
    }

    const isHttpsPage = typeof location !== 'undefined' && location.protocol === 'https:';
    const cliDetails = el('details', { class: 'wizard-cli-details' }, [
      el('summary', {}, [
        isHttpsPage || isActTpl
          ? pick('推荐：离线 CLI / 部署包上机（绕过 HTTPS 混合内容限制）', 'Recommended: Offline CLI / Bundle Deploy (HTTPS-safe)')
          : t('realArm.offlineCliTitle'),
      ]),
      ...(isHttpsPage
        ? [
            el('p', { class: 'wizard-preflight-detail', style: 'margin:6px 0;' }, [
              pick(
                '当前为 HTTPS 线上页面，浏览器会拦截直连局域网 http://192.168.42.1:8765；建议直接导出部署包并在本机或设备终端执行下方命令。',
                'HTTPS pages block direct LAN HTTP requests to http://192.168.42.1:8765; export the bundle and run the CLI commands below.'
              ),
            ]),
          ]
        : []),
      el('pre', { class: 'wizard-cli-box mono' }, [
        isActTpl
          ? `${cliCmds.applyProfile}\nREBOT_HOST=http://192.168.42.1:8765 rebot-policy --policy onnx:./bundle --i-am-at-the-arm`
          : `${cliCmds.applyProfile}\n${cliCmds.runPc}`,
      ]),
      cliExportBtn,
    ]) as HTMLDetailsElement;
    if (isHttpsPage || isActTpl) {
      cliDetails.open = true;
    }

    return [
      el('div', { class: 'wizard-url-row' }, [
        el('label', { class: 'wizard-field-label' }, [t('realArm.urlLabel')]),
        urlInput,
        probeBtn,
      ]),
      ...(authCard ? [authCard] : []),
      reqPills,
      checklist,
      cliDetails,
    ];
  };

  const renderStep2 = (req: ReturnType<typeof currentRequirements>, evalRes: ReturnType<typeof currentEvaluation>): HTMLElement[] => {
    const syncBtn = el('button', {
      type: 'button',
      class: 'btn btn-primary',
      'data-testid': 'wizard-sync-btn',
    }, [t('realArm.syncBtn')]);
    syncBtn.disabled = !evalRes.canSyncProfile || syncing || runningFirstCycle;
    syncBtn.addEventListener('click', () => {
      const mySyncSeq = ++syncSeq;
      const myEndpoint = getEndpointUrl();
      const myRevision = opts.workspaceRevision ?? null;
      syncing = true;
      syncDone = false;
      syncedUrl = null;
      syncedRevision = null;
      actionError = null;
      leasePreemptHolder = null;
      render();
      void (async () => {
        try {
          const aborted = () =>
            closed ||
            isStaleWorkspace() ||
            mySyncSeq !== syncSeq ||
            !probedUrl ||
            myEndpoint !== probedUrl;
          if (aborted()) return;
          if (opts.config.keepoutActive) {
            await adapter.setKeepout(req.keepoutBoxes);
          } else if (probe?.capabilities?.keepout) {
            await adapter.setKeepout([]);
          }
          if (aborted()) return;
          await adapter.setCollisionGuard(Boolean(opts.config.collisionGuard), 'medium');
          if (aborted()) return;
          syncDone = true;
          syncedUrl = myEndpoint;
          syncedRevision = myRevision;
          const nextProbe = await adapter.probeDevice();
          if (!aborted()) {
            probe = nextProbe;
            probedUrl = nextProbe.reachable ? getEndpointUrl() : null;
            if (!nextProbe.reachable) {
              syncDone = false;
              syncedUrl = null;
              syncedRevision = null;
            }
          }
        } catch (err) {
          if (!closed && mySyncSeq === syncSeq) {
            handleLeaseOrActionError(err);
          }
        } finally {
          if (mySyncSeq === syncSeq) {
            syncing = false;
            if (!closed) render();
          }
        }
      })();
    });

    const keepoutList =
      req.keepoutBoxes.length > 0
        ? el(
            'ul',
            { class: 'wizard-keepout-list mono' },
            req.keepoutBoxes.map((b) =>
              el('li', {}, [
                `${b.name}: [${b.min_m.map((v) => v.toFixed(3)).join(', ')}] .. [${b.max_m.map((v) => v.toFixed(3)).join(', ')}]`,
              ])
            )
          )
        : el('p', { class: 'wizard-muted' }, ['Keep-out boxes: []']);

    return [
      el('div', { class: 'wizard-card' }, [
        el('div', { class: 'wizard-req-pills' }, [
          el('span', { class: 'wizard-pill mono' }, [`speed_scale <= ${req.firstRunSpeedScale.toFixed(2)}`]),
          el('span', { class: 'wizard-pill mono' }, [`linear <= ${req.firstRunLinearMps.toFixed(3)} m/s`]),
          el('span', { class: 'wizard-pill mono' }, [`collision_guard: ${opts.config.collisionGuard ? 'ON' : 'OFF'}`]),
        ]),
        keepoutList,
        syncBtn,
        isProfileSynced()
          ? el('div', { class: 'wizard-alert wizard-alert-pass', 'data-testid': 'wizard-sync-done' }, [
              t('realArm.syncDone', { speed: req.firstRunSpeedScale.toFixed(2) }),
            ])
          : null,
      ]),
    ];
  };

  const renderStep3 = (req: ReturnType<typeof currentRequirements>, evalRes: ReturnType<typeof currentEvaluation>): HTMLElement[] => {
    const savedSet = new Set((probe?.poses ?? []).map((p) => p.name));
    const poseCards = workflowPoseSpecs(req).map((pose) => {
      const poseName = pose.name;
      const isSaved = savedSet.has(poseName);
      const bound = poseBindings.get(poseName);
      const isBusy = busyPoseName === poseName;

      const previewBtn = el('button', {
        type: 'button',
        class: 'btn btn-sm',
        'data-testid': `wizard-pose-move-${poseName}`,
      }, [t('realArm.posePreview')]);
      previewBtn.disabled =
        !isProfileSynced() ||
        !isSaved ||
        !evalRes.canTeachPoses ||
        Boolean(busyPoseName) ||
        runningFirstCycle;
      previewBtn.addEventListener('click', () => {
        if (!isProfileSynced() || !currentEvaluation().canTeachPoses || isStaleWorkspace()) {
          return;
        }
        void (async () => {
          busyPoseName = poseName;
          actionError = null;
          const ctrl = typeof AbortController !== 'undefined' ? new AbortController() : null;
          poseAbortCtl = ctrl;
          const startEstopSeq = estopErrorSeq;
          render();
          try {
            const toolPack = resolveWizardToolPack(req.toolId);
            await adapter.moveToPose(poseName, req.firstRunSpeedScale, {
              expectedToolId: req.toolId,
              expectedToolManifest: toolPack.manifest,
              expectedToolXml: toolPack.xml,
              robotId: req.robot,
              signal: ctrl?.signal,
            });
          } catch (err) {
            if (estopErrorSeq === startEstopSeq) {
              handleLeaseOrActionError(err);
            }
          } finally {
            if (poseAbortCtl === ctrl) {
              poseAbortCtl = null;
            }
            busyPoseName = null;
            if (!closed) render();
          }
        })();
      });

      const saveBtn = el('button', {
        type: 'button',
        class: 'btn btn-primary btn-sm',
        'data-testid': `wizard-pose-save-${poseName}`,
      }, [isBusy ? '...' : t('realArm.poseSave')]);
      saveBtn.disabled = !evalRes.canTeachPoses || Boolean(busyPoseName) || runningFirstCycle;
      saveBtn.addEventListener('click', () => {
        const myProbeSeq = probeSeq;
        const myEndpoint = getEndpointUrl();
        const myEndpointGen =
          typeof (adapter as any).getEndpointGeneration === 'function'
            ? (adapter as any).getEndpointGeneration()
            : null;
        const isStaleSaveContext = () =>
          closed ||
          myProbeSeq !== probeSeq ||
          myEndpoint !== getEndpointUrl() ||
          (myEndpointGen !== null && (adapter as any).getEndpointGeneration() !== myEndpointGen);

        void (async () => {
          busyPoseName = poseName;
          actionError = null;
          poseVerificationError = null;
          render();
          try {
            const ack = await adapter.savePose(poseName);
            if (isStaleSaveContext()) return;
            const ackPose = ack?.pose && typeof ack.pose === 'object' ? ack.pose : null;
            const ackPoseId = String(ack?.pose_id ?? ackPose?.pose_id ?? ackPose?.id ?? '').trim();
            const ackSha = String(ack?.content_sha256 ?? ackPose?.content_sha256 ?? '').trim();

            const poses = (await adapter.listPoses()) as ArmdPoseEntry[];
            if (isStaleSaveContext()) return;
            if (probe) probe = { ...probe, poses };

            const failPose = (code: string, message: string): never => {
              const err: any = new Error(message);
              err.code = code;
              throw err;
            };
            const readback = poses.find((p) => p.name === poseName);
            if (!readback) {
              failPose('POSE_NOT_FOUND', `Pose '${poseName}' missing from GET /api/v1/poses readback.`);
            }
            if (readback!.stale !== undefined && readback!.stale !== null && readback!.stale !== false) {
              failPose('DATA_STALE', `Pose '${poseName}' is marked stale in readback.`);
            }
            const readbackSha = typeof readback!.content_sha256 === 'string' ? readback!.content_sha256.trim() : '';
            if (!ackSha || !SHA256_HEX_RE.test(ackSha)) {
              failPose('POSE_HASH_MISSING', `Pose '${poseName}' save ack missing valid content_sha256.`);
            }
            if (!readbackSha || !SHA256_HEX_RE.test(readbackSha)) {
              failPose('POSE_HASH_MISSING', `Pose '${poseName}' readback missing valid content_sha256.`);
            }
            if (readbackSha !== ackSha) {
              failPose(
                'POSE_HASH_MISMATCH',
                `Pose '${poseName}' content_sha256 mismatch (ack=${ackSha}, readback=${readbackSha}).`
              );
            }
            const readbackId = String(readback!.pose_id ?? readback!.id ?? '').trim();
            if (!ackPoseId || !readbackId || readbackId !== ackPoseId) {
              failPose(
                'POSE_ID_MISMATCH',
                `Pose '${poseName}' pose_id mismatch (ack=${ackPoseId || 'missing'}, readback=${readbackId || 'missing'}).`
              );
            }
            if (!isValidJointNames(readback!.joint_names)) {
              failPose(
                'POSE_JOINTS_MISSING',
                `Pose '${poseName}' GET /api/v1/poses readback missing valid string-array joint_names.`
              );
            }

            poseBindings.set(poseName, {
              name: poseName,
              role: poseName === 'home' ? 'home' : pose.role,
              pose_id: readbackId,
              content_sha256: readbackSha,
              joint_names: [...readback!.joint_names!],
            });
            poseVerificationBlocked = false;
            poseVerificationError = null;
            verifyExistingBindingsAgainstPoses(poses, currentRequirements(), poseName);
          } catch (err) {
            if (isStaleSaveContext()) return;
            poseBindings.delete(poseName);
            poseVerificationBlocked = true;
            const parsed = readErrorMessage(err);
            poseVerificationError = `${parsed.code}: ${parsed.message}`;
            handleLeaseOrActionError(err);
          } finally {
            if (!closed && myProbeSeq === probeSeq) {
              busyPoseName = null;
              render();
            }
          }
        })();
      });

      return el('div', {
        class: `wizard-pose-card ${isSaved ? 'is-saved' : 'is-missing'}`,
        'data-testid': `wizard-pose-${poseName}`,
        ...(bound ? { 'data-pose-id': bound.pose_id, 'data-pose-sha256': bound.content_sha256 } : {}),
      }, [
        el('div', { class: 'wizard-pose-info' }, [
          el('span', { class: 'wizard-pose-name' }, [pick(pose.labelZh, pose.labelEn)]),
          el('span', { class: `wizard-preflight-badge mono ${isSaved ? 'is-pass' : 'is-block'}` }, [
            bound
              ? `${t('realArm.poseSaved')} (${bound.content_sha256.slice(0, 8)})`
              : isSaved
                ? t('realArm.poseSaved')
                : t('realArm.poseMissing'),
          ]),
        ]),
        el('div', { class: 'wizard-pose-actions' }, [previewBtn, saveBtn]),
      ]);
    });

    const sections: HTMLElement[] = [
      el('p', { class: 'wizard-muted' }, [t('realArm.poseHint')]),
      ...(poseVerificationError
        ? [
            el('div', {
              class: 'wizard-alert wizard-alert-block',
              role: 'alert',
              'data-testid': 'wizard-pose-binding-error',
            }, [poseVerificationError]),
          ]
        : []),
      el('div', { class: 'wizard-pose-list' }, poseCards),
    ];

    if (req.usesVision) {
      const labelInput = el('input', {
        type: 'text',
        class: 'wf-label-input mono',
        'data-testid': 'wizard-vision-label-input',
        placeholder: req.targetLabel || 'cup',
      }) as HTMLInputElement;
      labelInput.value = req.targetLabel || '';
      labelInput.disabled = testingVision || runningFirstCycle || isStaleWorkspace();
      labelInput.addEventListener('input', () => {
        visionSeq++;
        testingVision = false;
        visionTestResult = null;
      });
      labelInput.addEventListener('change', () => {
        if (isStaleWorkspace()) return;
        visionSeq++;
        testingVision = false;
        const clean = labelInput.value.trim();
        blocks = blocks.map((b) =>
          b.kind === 'detect' ? { ...b, targetLabel: clean || undefined } : b
        );
        visionTestResult = null;
        opts.onTargetLabelChange?.(clean);
        render();
      });

      const testVisionBtn = el('button', {
        type: 'button',
        class: 'btn btn-primary btn-sm',
        'data-testid': 'wizard-test-vision-btn',
      }, [testingVision ? t('realArm.visionTesting') : t('realArm.visionBtn')]);
      testVisionBtn.disabled = !probe?.reachable || testingVision || runningFirstCycle || isStaleWorkspace();
      testVisionBtn.addEventListener('click', () => {
        const myVisionSeq = ++visionSeq;
        const myEndpoint = getEndpointUrl();
        const myRevision = opts.workspaceRevision ?? null;
        const myReqLabel = (req.targetLabel || '').trim();
        const labelNow = labelInput.value.trim() || req.targetLabel;
        testingVision = true;
        actionError = null;
        render();
        void (async () => {
          try {
            const detRes = await adapter.triggerDetection({
              label: labelNow,
              minScore: 0.35,
              waitMs: 2500,
            });
            const reqLabelNow = (currentRequirements().targetLabel || '').trim();
            if (
              closed ||
              myVisionSeq !== visionSeq ||
              isStaleWorkspace() ||
              getEndpointUrl() !== myEndpoint ||
              (opts.workspaceRevision ?? null) !== myRevision ||
              reqLabelNow !== myReqLabel
            ) {
              return;
            }
            visionTestResult = detRes;
          } catch (err) {
            const reqLabelNow = (currentRequirements().targetLabel || '').trim();
            if (
              closed ||
              myVisionSeq !== visionSeq ||
              isStaleWorkspace() ||
              getEndpointUrl() !== myEndpoint ||
              (opts.workspaceRevision ?? null) !== myRevision ||
              reqLabelNow !== myReqLabel
            ) {
              return;
            }
            handleLeaseOrActionError(err);
          } finally {
            if (myVisionSeq === visionSeq) {
              testingVision = false;
            }
            if (!closed && myVisionSeq === visionSeq) render();
          }
        })();
      });

      let visionSummary: HTMLElement | null = null;
      if (visionTestResult) {
        const ok = visionTestResult.ok && visionTestResult.detections.length > 0;
        visionSummary = el('div', {
          class: `wizard-alert ${ok ? 'wizard-alert-pass' : 'wizard-alert-block'}`,
          'data-testid': 'wizard-vision-result',
        }, [
          ok
            ? `OK: ${visionTestResult.detections.map((d) => `${d.label} (${(d.score * 100).toFixed(0)}%)`).join(', ')}`
            : visionTestResult.error
              ? `Error: ${visionTestResult.error}`
              : `No match (saw: ${visionTestResult.allLabels.join(', ') || 'none'})`,
        ]);
      }

      sections.push(
        el('div', { class: 'wizard-card', 'data-testid': 'wizard-vision-card' }, [
          el('div', { class: 'wizard-pose-info' }, [
            el('strong', {}, [t('realArm.visionTitle')]),
            el('div', { class: 'wizard-vision-row' }, [labelInput, testVisionBtn]),
          ]),
          visionSummary,
        ])
      );
    }

    return sections;
  };

  const renderStep4 = (req: ReturnType<typeof currentRequirements>, evalRes: ReturnType<typeof currentEvaluation>): HTMLElement[] => {
    const ackInput = el('input', {
      type: 'checkbox',
      'data-testid': 'wizard-safety-ack',
    }) as HTMLInputElement;
    ackInput.checked = safetyAck;
    ackInput.disabled = runningFirstCycle;
    ackInput.addEventListener('change', () => {
      safetyAck = Boolean(ackInput.checked);
      render();
    });

    const ackRow = el('label', { class: 'wizard-ack-row' }, [
      ackInput,
      el('span', {}, [t('realArm.safetyAckLabel')]),
    ]);

    const runBtn = el('button', {
      type: 'button',
      class: 'btn btn-primary',
      'data-testid': 'wizard-run-first-btn',
    }, [runningFirstCycle ? t('realArm.runningFirst') : t('realArm.runFirstBtn')]);
    runBtn.disabled =
      !evalRes.canRunFirstCycle ||
      runningFirstCycle ||
      poseVerificationBlocked ||
      !areAllWorkflowPosesVerified(req);
    runBtn.addEventListener('click', () => {
      const reqNow = currentRequirements();
      if (
        !currentEvaluation().canRunFirstCycle ||
        runningFirstCycle ||
        poseVerificationBlocked ||
        !areAllWorkflowPosesVerified(reqNow)
      ) {
        return;
      }
      void (async () => {
        const myRunSeq = ++activeRunSeq;
        runningFirstCycle = true;
        activeRunBlockIdx = 0;
        firstRunResult = null;
        actionError = null;
        leasePreemptHolder = null;
        const ctrl = typeof AbortController !== 'undefined' ? new AbortController() : null;
        runAbortCtl = ctrl;
        const startEstopSeq = estopErrorSeq;
        render();
        try {
          const toolPack = resolveWizardToolPack(reqNow.toolId);
          const res = await adapter.runSandboxBlocksLive(
            blocks,
            {
              ...opts.config,
              speedScale: req.firstRunSpeedScale,
              linearSpeedMps: req.firstRunLinearMps,
            },
            {
              speedScaleCap: 0.3,
              targetLabel: req.targetLabel,
              customAsset: opts.customAsset,
              keepoutBoxes: req.keepoutBoxes,
              expectedToolManifest: toolPack.manifest,
              expectedToolXml: toolPack.xml,
              signal: ctrl?.signal,
              onBlockStart: (idx) => {
                activeRunBlockIdx = idx;
                if (!closed) render();
              },
            }
          );
          firstRunResult = res;
          if (!res.success) {
            if (estopErrorSeq === startEstopSeq) {
              actionError = { code: res.code || 'FAILED', message: res.message || 'First cycle failed.' };
            }
          } else {
            opts.onFirstRunPassed?.(res);
          }
        } catch (err) {
          if (estopErrorSeq === startEstopSeq) {
            handleLeaseOrActionError(err);
          }
        } finally {
          if (runAbortCtl === ctrl && myRunSeq === activeRunSeq) {
            runningFirstCycle = false;
            activeRunBlockIdx = null;
            runAbortCtl = null;
          }
          if (!closed) render();
        }
      })();
    });

    const stepList = el(
      'div',
      { class: 'wizard-run-blocks' },
      blocks.map((b, i) =>
        el('div', {
          class: `wizard-run-step ${activeRunBlockIdx === i ? 'is-running' : ''} ${
            firstRunResult && !firstRunResult.success && firstRunResult.failedBlockIndex === i ? 'is-failed' : ''
          }`,
        }, [`${i + 1}. ${b.kind}${b.targetLabel ? ` (${b.targetLabel})` : ''}`])
      )
    );

    const exportBtn = el('button', {
      type: 'button',
      class: 'btn',
      'data-testid': 'wizard-export-zip-btn',
    }, [t('realArm.exportZipBtn')]);
    exportBtn.disabled = isExportBlocked(req);
    exportBtn.addEventListener('click', handleExportZipClick);

    const blockerHints =
      evalRes.blockers.length > 0
        ? el('div', { class: 'wizard-alert wizard-alert-warn', 'data-testid': 'wizard-run-blockers' }, [
            evalRes.blockers.map((b) => pick(b.titleZh, b.titleEn)).join(' · '),
          ])
        : null;

    const passBanner =
      firstRunResult?.success
        ? el('div', { class: 'wizard-alert wizard-alert-pass', 'data-testid': 'wizard-first-run-pass' }, [
            t('realArm.firstRunPass', { time: firstRunResult.cycleTimeS.toFixed(2) }),
          ])
        : null;

    const cliCmds = formatWizardCliCommands(req.templateId);

    const items: Array<HTMLElement | null> = [
      ackRow,
      blockerHints,
      stepList,
      el('div', { class: 'wizard-run-actions' }, [runBtn, exportBtn]),
      passBanner,
      firstRunResult?.success
        ? el('pre', { class: 'wizard-cli-box mono' }, [
            `${cliCmds.installDevice}\n${cliCmds.startService}`,
          ])
        : null,
    ];
    return items.filter((n): n is HTMLElement => Boolean(n));
  };

  const render = () => {
    const activeEl =
      typeof document !== 'undefined' ? (document.activeElement as HTMLElement | null) : null;
    const activeTestId =
      activeEl &&
      typeof dialog.contains === 'function' &&
      dialog.contains(activeEl) &&
      typeof activeEl.getAttribute === 'function'
        ? activeEl.getAttribute('data-testid')
        : null;
    const selStart =
      activeTestId === 'wizard-armd-url' ? (activeEl as HTMLInputElement).selectionStart : null;
    const selEnd =
      activeTestId === 'wizard-armd-url' ? (activeEl as HTMLInputElement).selectionEnd : null;

    const req = currentRequirements();
    const evalRes = currentEvaluation();

    const stepDefs: Array<{ num: 1 | 2 | 3 | 4; label: string }> = [
      { num: 1, label: t('realArm.step1') },
      { num: 2, label: t('realArm.step2') },
      { num: 3, label: t('realArm.step3') },
      { num: 4, label: t('realArm.step4') },
    ];
    stepBar.replaceChildren(
      ...stepDefs.map((s) => {
        const b = el('button', {
          type: 'button',
          role: 'tab',
          class: `wizard-step-btn ${currentStep === s.num ? 'is-active' : ''}`,
          'data-testid': `wizard-step-${s.num}`,
          'aria-selected': String(currentStep === s.num),
        }, [s.label]);
        b.disabled = runningFirstCycle;
        b.addEventListener('click', () => {
          currentStep = s.num;
          render();
        });
        return b;
      })
    );

    let stepNodes: HTMLElement[];
    if (currentStep === 1) stepNodes = renderStep1(req, evalRes);
    else if (currentStep === 2) stepNodes = renderStep2(req, evalRes);
    else if (currentStep === 3) stepNodes = renderStep3(req, evalRes);
    else stepNodes = renderStep4(req, evalRes);

    bodyHost.replaceChildren(
      ...[renderPreemptBanner(), renderErrorBanner(), ...stepNodes].filter(
        (n): n is HTMLElement => Boolean(n)
      )
    );

    const prevBtn = el('button', {
      type: 'button',
      class: 'btn',
      'data-testid': 'wizard-prev-btn',
    }, [t('realArm.prevStep')]);
    prevBtn.disabled = currentStep === 1 || runningFirstCycle;
    prevBtn.addEventListener('click', () => {
      if (currentStep > 1) {
        currentStep = (currentStep - 1) as 1 | 2 | 3 | 4;
        render();
      }
    });

    const step1HasHardBlock =
      currentStep === 1 && evalRes.items.some((i) => i.status === 'block' && i.id !== 'safety_ack');
    const nextBtn = el('button', {
      type: 'button',
      class: step1HasHardBlock ? 'btn' : 'btn btn-primary',
      'data-testid': 'wizard-next-btn',
      style: step1HasHardBlock ? 'opacity:0.68;' : '',
    }, [t('realArm.nextStep')]);
    nextBtn.disabled = currentStep === 4 || runningFirstCycle;
    nextBtn.addEventListener('click', () => {
      if (currentStep < 4) {
        currentStep = (currentStep + 1) as 1 | 2 | 3 | 4;
        render();
      }
    });

    footHost.replaceChildren(prevBtn, nextBtn);

    if (activeTestId === 'wizard-armd-url' && typeof dialog.querySelector === 'function') {
      const target = dialog.querySelector<HTMLInputElement>('[data-testid="wizard-armd-url"]');
      if (target && !target.disabled && typeof target.focus === 'function') {
        target.focus({ preventScroll: true });
        if (
          typeof selStart === 'number' &&
          typeof selEnd === 'number' &&
          typeof target.setSelectionRange === 'function'
        ) {
          target.setSelectionRange(selStart, selEnd);
        }
      }
    }
  };

  estopBtn.addEventListener('click', () => {
    const estopRunSeq = activeRunSeq;
    const myEstopClickSeq = ++estopClickSeq;
    runAbortCtl?.abort();
    poseAbortCtl?.abort();
    void adapter.emergencyStop().then(
      () => {
        if (!closed && estopRunSeq === activeRunSeq && myEstopClickSeq === estopClickSeq) {
          estopErrorSeq += 1;
          runningFirstCycle = false;
          actionError = { code: 'ESTOP', message: 'Emergency stop triggered by operator.' };
          render();
        }
      },
      (err: any) => {
        if (!closed && estopRunSeq === activeRunSeq && myEstopClickSeq === estopClickSeq) {
          estopErrorSeq += 1;
          runningFirstCycle = false;
          actionError = {
            code: String(err?.code || 'ESTOP_FAILED'),
            message:
              err?.message ||
              'Emergency stop command failed — check connection or cut physical power immediately.',
          };
          render();
        }
      }
    );
  });

  const unsubRevision = opts.registerRevisionInvalidator?.(() => {
    if (isStaleWorkspace()) {
      syncSeq++;
      probeSeq++;
      visionSeq++;
      testingVision = false;
      syncDone = false;
      syncedUrl = null;
      syncedRevision = null;
      runAbortCtl?.abort();
      poseAbortCtl?.abort();
      if (runningFirstCycle) {
        void adapter.stop().catch(() => {});
      }
    }
    if (!closed) render();
  });

  const close = () => {
    if (closed) return;
    closed = true;
    unsubRevision?.();
    if (activeWizardClose === close) activeWizardClose = null;
    runAbortCtl?.abort();
    poseAbortCtl?.abort();
    document.removeEventListener('keydown', onKeyDown);
    backdrop.remove();
    const lockPromise =
      typeof (adapter as any).lockOperator === 'function'
        ? (adapter as any).lockOperator().catch(() => {})
        : Promise.resolve();
    void Promise.allSettled([adapter.releaseLease().catch(() => {}), lockPromise]).finally(() =>
      adapter.destroy().catch(() => {})
    );
    if (lastFocus && lastFocus.isConnected) {
      lastFocus.focus({ preventScroll: true });
    }
  };

  activeWizardClose = close;

  const onKeyDown = (e: KeyboardEvent) => {
    if (e.key === 'Escape') {
      e.preventDefault();
      close();
      return;
    }
    trapFocus(dialog, e);
  };

  closeBtn.addEventListener('click', close);
  backdrop.addEventListener('click', (e) => {
    if (e.target === backdrop && !runningFirstCycle) close();
  });

  document.addEventListener('keydown', onKeyDown);
  render();
  document.body.append(backdrop);
  closeBtn.focus({ preventScroll: true });

  return { close };
}
