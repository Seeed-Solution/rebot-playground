/**
 * Custom Asset Import Modal & 4-Step Real-Arm (armd) Deployment Wizard.
 * Strictly data-driven from RealArmRequirements and PreflightEvaluation.
 */

import { ArmdLiveAdapter } from '../adapters/ArmdLiveAdapter.ts';
import type {
  ArmdDetectionResult,
  ArmdProbeResult,
  CustomSandboxAssetV1,
  EpisodeRunResult,
  JobRunConfig,
  KeepoutBoxSpec,
  SandboxBlock,
  SandboxSceneSpec,
} from '../adapters/types.ts';
import {
  SAMPLE_WORKSHOP_ASSET_JSON,
  buildCliDeployCommands,
  deriveRealArmRequirements,
  evaluatePreflightChecks,
  validateCustomSandboxAsset,
} from '../engine/realArmDeploy.ts';
import { pick, t } from '../i18n/index.ts';
import { trapFocus } from './BomModal.ts';
import { el } from './dom.ts';

export interface CustomAssetImportOptions {
  onApply: (asset: CustomSandboxAssetV1) => void;
}

export interface RealArmWizardOptions {
  templateId: string;
  config: JobRunConfig;
  scene: SandboxSceneSpec;
  blocks: SandboxBlock[];
  customAsset?: CustomSandboxAssetV1 | null;
  baseKeepoutBoxes?: KeepoutBoxSpec[];
  sandboxPassed: boolean;
  defaultArmdUrl?: string;
  createAdapter?: () => ArmdLiveAdapter;
  onTargetLabelChange?: (label: string) => void;
  onExportZip: () => void;
  onFirstRunPassed?: (res: EpisodeRunResult) => void;
}

let activeImportClose: (() => void) | null = null;
let activeWizardClose: (() => void) | null = null;

function defaultEndpointUrl(): string {
  if (typeof window !== 'undefined' && typeof location !== 'undefined') {
    if (location.protocol === 'http:' && location.hostname && location.hostname !== 'localhost') {
      return location.origin;
    }
  }
  return 'http://192.168.42.1:8080';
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

/** Open a focus-trapped modal for importing and validating a custom sandbox asset JSON. */
export function openCustomAssetImportModal(opts: CustomAssetImportOptions): { close: () => void } {
  activeImportClose?.();
  const existing = document.querySelector<HTMLElement>('[data-testid="import-asset-modal"]');
  existing?.remove();

  const lastFocus = document.activeElement as HTMLElement | null;

  const closeBtn = el('button', {
    type: 'button',
    class: 'modal-close',
    'data-testid': 'import-asset-close-btn',
    'aria-label': t('close'),
    title: t('close'),
  }, ['✕']);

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
    el('div', { class: 'import-asset-toolbar' }, [uploadBtn, sampleBtn, fileInput]),
    textarea,
    errBox,
    el('footer', { class: 'modal-foot' }, [cancelBtn, applyBtn]),
  ]);

  const backdrop = el('div', {
    class: 'modal-backdrop',
    'data-testid': 'import-asset-modal',
  }, [dialog]);

  const close = () => {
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
    showError(null);
    opts.onApply(res.asset);
    close();
  });

  closeBtn.addEventListener('click', close);
  cancelBtn.addEventListener('click', close);
  backdrop.addEventListener('click', (e) => {
    if (e.target === backdrop) close();
  });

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
  let probing = false;
  let syncing = false;
  let syncDone = false;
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
  let closed = false;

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

  const currentRequirements = () =>
    deriveRealArmRequirements({
      templateId: opts.templateId,
      config: opts.config,
      blocks,
      scene: opts.scene,
      customAsset: opts.customAsset,
      baseKeepoutBoxes: opts.baseKeepoutBoxes,
    });

  const currentEvaluation = () =>
    evaluatePreflightChecks({
      requirements: currentRequirements(),
      probe,
      sandboxPassed: opts.sandboxPassed,
      safetyAck,
      visionTestResult,
    });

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
      void (async () => {
        try {
          await adapter.preemptLease();
          leasePreemptHolder = null;
          preemptConfirmOpen = false;
          actionError = null;
          probe = await adapter.probeDevice();
        } catch (err) {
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
      placeholder: 'http://192.168.42.1:8080',
      'aria-label': t('realArm.urlLabel'),
    }) as HTMLInputElement;
    urlInput.value = armdUrl;
    urlInput.disabled = probing || runningFirstCycle;
    urlInput.addEventListener('input', () => {
      armdUrl = urlInput.value;
    });

    const probeBtn = el('button', {
      type: 'button',
      class: 'btn btn-primary btn-sm',
      'data-testid': 'wizard-probe-btn',
    }, [probing ? t('realArm.probing') : t('realArm.probeBtn')]);
    probeBtn.disabled = probing || runningFirstCycle;
    probeBtn.addEventListener('click', () => {
      void (async () => {
        probing = true;
        actionError = null;
        leasePreemptHolder = null;
        render();
        try {
          adapter.configureEndpoint(armdUrl);
          probe = await adapter.probeDevice();
        } catch (err) {
          handleLeaseOrActionError(err);
        } finally {
          probing = false;
          if (!closed) render();
        }
      })();
    });

    const reqPills = el('div', { class: 'wizard-req-pills' }, [
      el('span', { class: 'wizard-pill mono' }, [`Robot: ${req.robot}`]),
      el('span', { class: 'wizard-pill mono' }, [`Tool: ${req.toolId}`]),
      ...(req.targetLabel ? [el('span', { class: 'wizard-pill mono' }, [`Label: ${req.targetLabel}`])] : []),
      el('span', { class: 'wizard-pill mono' }, [`Poses: ${req.requiredPoses.map((p) => p.name).join(', ') || 'none'}`]),
      el('span', { class: 'wizard-pill mono' }, [`Cap: <= ${req.firstRunSpeedScale.toFixed(2)}x`]),
    ]);

    const checklist = el(
      'div',
      { class: 'wizard-preflight-list', 'data-testid': 'wizard-preflight-list' },
      evalRes.items.map((item) =>
        el('div', {
          class: `wizard-preflight-item is-${item.status}`,
          'data-testid': `wizard-check-${item.id}`,
          'data-status': item.status,
        }, [
          el('div', { class: 'wizard-preflight-head' }, [
            el('span', { class: 'wizard-preflight-badge mono' }, [item.status.toUpperCase()]),
            el('span', { class: 'wizard-preflight-title' }, [pick(item.titleZh, item.titleEn)]),
          ]),
          el('p', { class: 'wizard-preflight-detail' }, [pick(item.detailZh, item.detailEn)]),
          item.fixZh || item.fixEn
            ? el('p', { class: 'wizard-preflight-fix' }, [pick(item.fixZh || '', item.fixEn || '')])
            : null,
        ])
      )
    );

    const cliCmds = buildCliDeployCommands(
      req.templateId,
      (() => {
        try {
          return new URL(armdUrl).hostname;
        } catch {
          return '192.168.42.1';
        }
      })()
    );
    const cliExportBtn = el('button', {
      type: 'button',
      class: 'btn btn-sm',
      'data-testid': 'wizard-cli-export-btn',
    }, [t('realArm.exportZipBtn')]);
    cliExportBtn.addEventListener('click', () => opts.onExportZip());

    const cliDetails = el('details', { class: 'wizard-cli-details' }, [
      el('summary', {}, [t('realArm.offlineCliTitle')]),
      el('pre', { class: 'wizard-cli-box mono' }, [
        `${cliCmds.applyProfile}\n${cliCmds.runPc}`,
      ]),
      cliExportBtn,
    ]);

    return [
      el('div', { class: 'wizard-url-row' }, [
        el('label', { class: 'wizard-field-label' }, [t('realArm.urlLabel')]),
        urlInput,
        probeBtn,
      ]),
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
      void (async () => {
        syncing = true;
        actionError = null;
        leasePreemptHolder = null;
        render();
        try {
          if (opts.config.keepoutActive) {
            await adapter.setKeepout(req.keepoutBoxes);
          }
          await adapter.setCollisionGuard(Boolean(opts.config.collisionGuard), 'medium');
          syncDone = true;
          probe = await adapter.probeDevice();
        } catch (err) {
          handleLeaseOrActionError(err);
        } finally {
          syncing = false;
          if (!closed) render();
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
        syncDone
          ? el('div', { class: 'wizard-alert wizard-alert-pass', 'data-testid': 'wizard-sync-done' }, [
              t('realArm.syncDone', { speed: req.firstRunSpeedScale.toFixed(2) }),
            ])
          : null,
      ]),
    ];
  };

  const renderStep3 = (req: ReturnType<typeof currentRequirements>, evalRes: ReturnType<typeof currentEvaluation>): HTMLElement[] => {
    const savedSet = new Set((probe?.poses ?? []).map((p) => p.name));
    const poseCards = req.requiredPoses.map((pose) => {
      const isSaved = savedSet.has(pose.name);
      const isBusy = busyPoseName === pose.name;

      const previewBtn = el('button', {
        type: 'button',
        class: 'btn btn-sm',
        'data-testid': `wizard-pose-move-${pose.name}`,
      }, [t('realArm.posePreview')]);
      previewBtn.disabled = !isSaved || !evalRes.canTeachPoses || Boolean(busyPoseName) || runningFirstCycle;
      previewBtn.addEventListener('click', () => {
        void (async () => {
          busyPoseName = pose.name;
          actionError = null;
          render();
          try {
            await adapter.moveToPose(pose.name, req.firstRunSpeedScale);
          } catch (err) {
            handleLeaseOrActionError(err);
          } finally {
            busyPoseName = null;
            if (!closed) render();
          }
        })();
      });

      const saveBtn = el('button', {
        type: 'button',
        class: 'btn btn-primary btn-sm',
        'data-testid': `wizard-pose-save-${pose.name}`,
      }, [isBusy ? '...' : t('realArm.poseSave')]);
      saveBtn.disabled = !evalRes.canTeachPoses || Boolean(busyPoseName) || runningFirstCycle;
      saveBtn.addEventListener('click', () => {
        void (async () => {
          busyPoseName = pose.name;
          actionError = null;
          render();
          try {
            await adapter.savePose(pose.name);
            const poses = await adapter.listPoses();
            if (probe) probe = { ...probe, poses };
          } catch (err) {
            handleLeaseOrActionError(err);
          } finally {
            busyPoseName = null;
            if (!closed) render();
          }
        })();
      });

      return el('div', {
        class: `wizard-pose-card ${isSaved ? 'is-saved' : 'is-missing'}`,
        'data-testid': `wizard-pose-${pose.name}`,
      }, [
        el('div', { class: 'wizard-pose-info' }, [
          el('span', { class: 'wizard-pose-name' }, [pick(pose.labelZh, pose.labelEn)]),
          el('span', { class: `wizard-preflight-badge mono ${isSaved ? 'is-pass' : 'is-block'}` }, [
            isSaved ? t('realArm.poseSaved') : t('realArm.poseMissing'),
          ]),
        ]),
        el('div', { class: 'wizard-pose-actions' }, [previewBtn, saveBtn]),
      ]);
    });

    const sections: HTMLElement[] = [
      el('p', { class: 'wizard-muted' }, [t('realArm.poseHint')]),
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
      labelInput.disabled = testingVision || runningFirstCycle;
      labelInput.addEventListener('change', () => {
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
      testVisionBtn.disabled = !probe?.reachable || testingVision || runningFirstCycle;
      testVisionBtn.addEventListener('click', () => {
        void (async () => {
          testingVision = true;
          actionError = null;
          render();
          try {
            const labelNow = labelInput.value.trim() || req.targetLabel;
            visionTestResult = await adapter.triggerDetection({
              label: labelNow,
              minScore: 0.35,
              waitMs: 2500,
            });
          } catch (err) {
            handleLeaseOrActionError(err);
          } finally {
            testingVision = false;
            if (!closed) render();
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
    runBtn.disabled = !evalRes.canRunFirstCycle || runningFirstCycle;
    runBtn.addEventListener('click', () => {
      void (async () => {
        runningFirstCycle = true;
        activeRunBlockIdx = 0;
        firstRunResult = null;
        actionError = null;
        leasePreemptHolder = null;
        runAbortCtl = typeof AbortController !== 'undefined' ? new AbortController() : null;
        render();
        try {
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
              signal: runAbortCtl?.signal,
              onBlockStart: (idx) => {
                activeRunBlockIdx = idx;
                if (!closed) render();
              },
            }
          );
          firstRunResult = res;
          if (!res.success) {
            actionError = { code: res.code || 'FAILED', message: res.message || 'First cycle failed.' };
          } else {
            opts.onFirstRunPassed?.(res);
          }
        } catch (err) {
          handleLeaseOrActionError(err);
        } finally {
          runningFirstCycle = false;
          activeRunBlockIdx = null;
          runAbortCtl = null;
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
    exportBtn.addEventListener('click', () => opts.onExportZip());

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

    const cliCmds = buildCliDeployCommands(req.templateId);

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

    const nextBtn = el('button', {
      type: 'button',
      class: 'btn btn-primary',
      'data-testid': 'wizard-next-btn',
    }, [t('realArm.nextStep')]);
    nextBtn.disabled = currentStep === 4 || runningFirstCycle;
    nextBtn.addEventListener('click', () => {
      if (currentStep < 4) {
        currentStep = (currentStep + 1) as 1 | 2 | 3 | 4;
        render();
      }
    });

    footHost.replaceChildren(prevBtn, nextBtn);
  };

  estopBtn.addEventListener('click', () => {
    runAbortCtl?.abort();
    void adapter.emergencyStop().finally(() => {
      if (!closed) {
        runningFirstCycle = false;
        actionError = { code: 'ESTOP', message: 'Emergency stop triggered by operator.' };
        render();
      }
    });
  });

  const close = () => {
    if (closed) return;
    closed = true;
    if (activeWizardClose === close) activeWizardClose = null;
    runAbortCtl?.abort();
    document.removeEventListener('keydown', onKeyDown);
    backdrop.remove();
    void adapter.releaseLease().catch(() => {}).finally(() => adapter.destroy().catch(() => {}));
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
