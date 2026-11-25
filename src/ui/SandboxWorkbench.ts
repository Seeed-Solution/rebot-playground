/**
 * Sandbox Workbench: modular sequential block pipeline editor, cell/obstacle & chaos
 * configurator, and read-only Python 3.8 script modal for Sandbox Mode.
 */

import type {
  CustomSandboxAssetV1,
  DividerHeightMm,
  JitterLevelMm,
  JobRunConfig,
  LoadoutSlotId,
  NgRatePct,
  SandboxBlockTarget,
  SandboxSceneSpec,
  SandboxTemplateId,
  SandboxViaClearance,
  SandboxVisionMode,
  ShuttleMode,
} from '../adapters/types.ts';
import {
  SANDBOX_SCENE_PRESETS,
  type SandboxBlock,
  type SandboxBlockKind,
  type SandboxNgCondition,
  type SandboxScenePresetId,
  clampFirstRunMoveSpeed,
  createSandboxBlock,
  defaultTargetLabelForTemplate,
  getTemplateSandboxCapabilities,
  isSandboxTemplateId,
  normalizeSandboxSceneForTemplate,
} from '../engine/sandboxSpec.ts';
import type { PageBridgeStatus } from '../adapters/pageBridgeClient.ts';
import {
  SANDBOX_BRIDGE_METHODS,
  buildAgentPromptForSandbox,
  buildSandboxApiSchema,
} from '../adapters/sandboxBridge.ts';
import { generateSandboxPythonScript } from '../exporter/zipExporter.ts';
import { pick, t } from '../i18n/index.ts';
import { trapFocus } from './BomModal.ts';
import { resolveToolDisplayLabel } from './Controls.ts';
import { el } from './dom.ts';

export type SandboxWorkbenchTab = 'api' | 'blocks' | 'cell';

export interface SandboxWorkbenchBridgeProps {
  status: PageBridgeStatus;
  popoverOpen: boolean;
  draftCode?: string;
  inlineError?: string | null;
  localLaunchUrl?: string | null;
  onTogglePopover: (open: boolean) => void;
  onDraftCodeChange?: (code: string) => void;
  onConnect: (code: string) => void;
  onDisconnect: () => void;
  onOpenLocalLaunch?: (url: string) => void;
}

export interface SandboxWorkbenchProjectProps {
  projects: ReadonlyArray<{ id: string; name: string; updatedAt: number; sceneId: string }>;
  activeProjectId: string | null;
  storageBackend?: 'indexeddb' | 'memory';
  onSelectProject: (projectId: string) => void;
  onNewProject: () => void;
  onDeleteProject: (projectId: string) => void;
}

export interface SandboxWorkbenchOptions {
  templateId: SandboxTemplateId | string;
  scene: SandboxSceneSpec;
  blocks: SandboxBlock[];
  config: JobRunConfig;
  activeTab: SandboxWorkbenchTab;
  expandedBlockId?: string | null;
  activeBlockIndex?: number | null;
  failedBlockId?: string | null;
  failedBlockIndex?: number | null;
  disabled: boolean;
  customAsset?: CustomSandboxAssetV1 | null;
  sandboxPassed?: boolean;
  pageBridge?: SandboxWorkbenchBridgeProps;
  projectStore?: SandboxWorkbenchProjectProps;
  onTabChange: (tab: SandboxWorkbenchTab) => void;
  onExpandedChange?: (blockId: string | null) => void;
  onBlocksChange: (blocks: SandboxBlock[]) => void;
  onSceneChange: (scene: SandboxSceneSpec) => void;
  onResetDefaults: () => void;
  onOpenSlot?: (slot: LoadoutSlotId) => void;
  onImportAsset?: () => void;
  onClearCustomAsset?: () => void;
  onOpenRealArmWizard?: () => void;
}

export interface PythonScriptModalOptions {
  templateId: string;
  config: JobRunConfig;
  scene?: SandboxSceneSpec;
  blocks?: SandboxBlock[];
}

type SvgIconName =
  | 'up'
  | 'down'
  | 'delete'
  | 'add'
  | 'code'
  | 'copy'
  | 'check'
  | 'reset'
  | 'close'
  | 'link';

const SVG_NS = 'http://www.w3.org/2000/svg';
const MAX_BLOCKS = 12;
const BLOCK_KINDS: readonly SandboxBlockKind[] = [
  'detect',
  'pick',
  'via',
  'station',
  'place',
  'move_pose',
  'branch_ng',
];
const PRESET_IDS: readonly SandboxScenePresetId[] = ['baseline', 'high_divider', 'full_cell_chaos'];
const DIVIDER_OPTIONS: readonly DividerHeightMm[] = [0, 50, 80, 110];
const SHUTTLE_OPTIONS: readonly ShuttleMode[] = ['off', 'normal', 'fast'];
const JITTER_OPTIONS: readonly JitterLevelMm[] = [0, 15, 28];
const NG_OPTIONS: readonly NgRatePct[] = [0, 30, 100];
const VIA_Z_CHIPS: readonly number[] = [0.04, 0.08, 0.11, 0.145];
const DWELL_S_CHIPS: readonly number[] = [0.1, 0.4, 1.5, 2.2];
const MOVE_POSE_QUICK_POSES: readonly string[] = ['scan', 'home', 'pick_target', 'primary', 'bin_ng', 'tray'];
const MOVE_SPEED_CHIPS: readonly number[] = [0.15, 0.3, 0.5];
const NG_CONDITIONS: readonly SandboxNgCondition[] = ['ng', 'not_holding', 'detect_fail'];

function blockKindLabel(kind: SandboxBlockKind): string {
  if (kind === 'move_pose') return pick('点位移动', 'Move Pose');
  if (kind === 'branch_ng') return pick('NG 条件分支', 'Branch NG');
  return t(`sandbox.block.${kind}`);
}

function svgIcon(name: SvgIconName): SVGSVGElement {
  const svg = document.createElementNS(SVG_NS, 'svg');
  svg.setAttribute('viewBox', '0 0 16 16');
  svg.setAttribute('width', '14');
  svg.setAttribute('height', '14');
  svg.setAttribute('fill', 'none');
  svg.setAttribute('stroke', 'currentColor');
  svg.setAttribute('stroke-width', '1.8');
  svg.setAttribute('stroke-linecap', 'round');
  svg.setAttribute('stroke-linejoin', 'round');
  svg.setAttribute('aria-hidden', 'true');

  const add = (tag: string, attrs: Record<string, string>) => {
    const node = document.createElementNS(SVG_NS, tag);
    for (const [k, v] of Object.entries(attrs)) node.setAttribute(k, v);
    svg.appendChild(node);
  };

  switch (name) {
    case 'up':
      add('polyline', { points: '4 10 8 6 12 10' });
      break;
    case 'down':
      add('polyline', { points: '4 6 8 10 12 6' });
      break;
    case 'delete':
      add('polyline', { points: '3 4.5 13 4.5' });
      add('path', { d: 'M6 4.5V3h4v1.5' });
      add('path', { d: 'M4.5 4.5l.7 8.5h5.6l.7-8.5' });
      break;
    case 'add':
      add('line', { x1: '8', y1: '3.5', x2: '8', y2: '12.5' });
      add('line', { x1: '3.5', y1: '8', x2: '12.5', y2: '8' });
      break;
    case 'code':
      add('polyline', { points: '5.5 5 2.5 8 5.5 11' });
      add('polyline', { points: '10.5 5 13.5 8 10.5 11' });
      add('line', { x1: '9.2', y1: '3.5', x2: '6.8', y2: '12.5' });
      break;
    case 'copy':
      add('rect', { x: '5.5', y: '5.5', width: '8', height: '8', rx: '1.5' });
      add('path', { d: 'M3.5 10.5H3A1.5 1.5 0 0 1 1.5 9V3A1.5 1.5 0 0 1 3 1.5h6A1.5 1.5 0 0 1 10.5 3v.5' });
      break;
    case 'check':
      add('polyline', { points: '3.5 8.5 6.5 11.5 12.5 4.5' });
      break;
    case 'reset':
      add('path', { d: 'M3 8a5 5 0 1 0 1.5-3.5' });
      add('polyline', { points: '3 2.5 3 5.5 6 5.5' });
      break;
    case 'close':
      add('line', { x1: '4', y1: '4', x2: '12', y2: '12' });
      add('line', { x1: '12', y1: '4', x2: '4', y2: '12' });
      break;
    case 'link':
      add('path', { d: 'M6.5 9.5a3.5 3.5 0 0 0 5 0l2-2a3.5 3.5 0 0 0-5-5l-1 1' });
      add('path', { d: 'M9.5 6.5a3.5 3.5 0 0 0-5 0l-2 2a3.5 3.5 0 0 0 5 5l1-1' });
      break;
  }
  return svg;
}

async function copyTextToClipboard(text: string): Promise<boolean> {
  try {
    if (navigator.clipboard && typeof navigator.clipboard.writeText === 'function') {
      await navigator.clipboard.writeText(text);
      return true;
    }
  } catch {
    // Fallback below.
  }
  try {
    const ta = document.createElement('textarea');
    ta.value = text;
    ta.setAttribute('readonly', '');
    ta.style.position = 'fixed';
    ta.style.left = '-9999px';
    ta.style.top = '0';
    document.body.appendChild(ta);
    ta.select();
    const ok = document.execCommand('copy');
    ta.remove();
    return ok;
  } catch {
    return false;
  }
}

function buildEffectiveConfig(opts: {
  templateId: string;
  config: JobRunConfig;
  scene?: SandboxSceneSpec;
  blocks?: SandboxBlock[];
}): JobRunConfig {
  const tid = isSandboxTemplateId(opts.templateId) ? opts.templateId : 'template_pcb';
  return {
    ...opts.config,
    programId: opts.templateId,
    sandboxScene: opts.scene
      ? normalizeSandboxSceneForTemplate(tid, opts.scene)
      : opts.config.sandboxScene,
    sandboxBlocks: (opts.blocks
      ? opts.blocks.map((b) => ({ ...b }))
      : opts.config.sandboxBlocks?.map((b) => ({ ...b }))) as JobRunConfig['sandboxBlocks'],
  };
}

function blockSummaryChip(block: SandboxBlock, config: JobRunConfig): string {
  switch (block.kind) {
    case 'detect': {
      const m = block.vision ?? 'fixed';
      const base = m === 'yolo' ? 'YOLO' : m === 'rgb' ? 'RGB' : 'Fixed';
      return m !== 'fixed' && block.targetLabel ? `${base} · ${block.targetLabel}` : base;
    }
    case 'pick':
      return resolveToolDisplayLabel(config.toolId);
    case 'via': {
      if (block.clearance === 'bypass') return 'Bypass';
      const mm = Math.round((block.viaZ ?? (block.clearance === 'low' ? 0.06 : 0.11)) * 1000);
      return `${mm}mm`;
    }
    case 'station': {
      if (block.station === 'aoi') return 'AOI';
      return `${(block.dwellS ?? 1.5).toFixed(1)}s`;
    }
    case 'place': {
      if (block.target === 'ng_bin') return 'NG Bin';
      if (block.target === 'tray') return 'Tray';
      return 'Primary';
    }
    case 'move_pose': {
      const pose = block.pose?.trim() || 'scan';
      const spd = clampFirstRunMoveSpeed(block.speed_scale, 0.3).toFixed(2);
      return `${pose} · ${spd}×`;
    }
    case 'branch_ng': {
      const cond = block.condition ?? 'ng';
      const ngPose = block.ng_pose?.trim() || 'bin_ng';
      const okPose = block.ok_pose?.trim() || 'primary';
      return `${cond} → ${ngPose}/${okPose}`;
    }
  }
}

function makeChipButton(
  label: string,
  active: boolean,
  disabled: boolean,
  testid: string,
  onClick: () => void,
  extraClass = ''
): HTMLButtonElement {
  const cls = ['wf-chip', active ? 'is-active' : '', extraClass].filter(Boolean).join(' ');
  const btn = el('button', {
    type: 'button',
    class: cls,
    'data-testid': testid,
    'aria-pressed': String(active),
  }, [label]);
  btn.disabled = disabled;
  btn.addEventListener('click', (e) => {
    e.stopPropagation();
    if (disabled) return;
    onClick();
  });
  return btn;
}

function scenesEqual(a: SandboxSceneSpec, b: SandboxSceneSpec): boolean {
  return (
    a.dividerHeightMm === b.dividerHeightMm &&
    a.aoiColumnEnabled === b.aoiColumnEnabled &&
    a.shuttleMode === b.shuttleMode &&
    a.jitterMm === b.jitterMm &&
    a.ngRatePct === b.ngRatePct
  );
}

function bindCopyAction(
  btn: HTMLButtonElement,
  iconWrap: HTMLElement,
  labelEl: HTMLElement,
  getText: () => string
): () => void {
  let timer = 0;
  const clearTimer = () => {
    window.clearTimeout(timer);
    timer = 0;
  };
  btn.addEventListener('click', () => {
    void copyTextToClipboard(getText()).then((ok) => {
      if (!ok || !btn.isConnected) return;
      iconWrap.replaceChildren(svgIcon('check'));
      labelEl.textContent = t('sandbox.btn.copied');
      btn.classList.add('is-copied');
      clearTimer();
      timer = window.setTimeout(() => {
        timer = 0;
        if (!btn.isConnected) return;
        iconWrap.replaceChildren(svgIcon('copy'));
        labelEl.textContent = t('sandbox.btn.copyScript');
        btn.classList.remove('is-copied');
      }, 1800);
    });
  });
  return clearTimer;
}

let activePythonModalClose: (() => void) | null = null;

/** Open a focus-trapped read-only modal displaying the generated Python 3.8 script. */
export function openPythonScriptModal(opts: PythonScriptModalOptions): void {
  activePythonModalClose?.();
  const existing = document.querySelector<HTMLElement>('[data-testid="python-script-modal"]');
  existing?.remove();

  const lastFocus = document.activeElement as HTMLElement | null;
  const isActTemplate =
    opts.templateId === 'template_module_assembly' || opts.templateId === 'template_dual_cable';
  const scriptText = isActTemplate
    ? [
        `# ${opts.templateId === 'template_dual_cable' ? 'Dual-Arm B601-DM (14-DOF)' : 'reBot B601-DM (7-DOF)'} ACT-lite ONNX Policy`,
        '# ACT 端到端策略不走传统点位 Python 脚本（rebot.Arm），而是由 rebot-policy 加载训练好的 model.onnx 闭环推理。',
        '# 请点击「部署到真机」导出 ONNX 部署包后，在 PC 或 reCamera 终端运行：',
        '',
        `rebot-policy --policy onnx:./${opts.templateId} --armd http://192.168.42.1:8765 --i-am-at-the-arm`,
      ].join('\n')
    : generateSandboxPythonScript(opts.templateId, buildEffectiveConfig(opts));

  const copyLabel = el('span', {}, [t('sandbox.btn.copyScript')]);
  const copyIconWrap = el('span', { class: 'btn-ico-wrap' }, [svgIcon('copy')]);
  const copyBtn = el('button', {
    type: 'button',
    class: 'btn btn-sm',
    'data-testid': 'python-modal-copy-btn',
  }, [copyIconWrap, copyLabel]);

  const closeBtn = el('button', {
    type: 'button',
    class: 'modal-close',
    'data-testid': 'python-modal-close-btn',
    'aria-label': t('sandbox.modal.close'),
    title: t('sandbox.modal.close'),
  }, [svgIcon('close')]);

  const codeEl = el('code', { 'data-testid': 'python-modal-code' }, [scriptText]);
  const preEl = el('pre', { class: 'python-modal-pre', tabindex: '0' }, [codeEl]);

  const dialog = el('div', {
    class: 'modal-dialog python-modal-dialog',
    role: 'dialog',
    'aria-modal': 'true',
    'aria-labelledby': 'python-modal-title',
  }, [
    el('header', { class: 'modal-head' }, [
      el('div', { class: 'python-modal-titles' }, [
        el('h2', { id: 'python-modal-title' }, [t('sandbox.modal.title')]),
        el('p', { class: 'python-modal-sub' }, [t('sandbox.modal.subtitle')]),
      ]),
      el('div', { class: 'python-modal-head-actions' }, [copyBtn, closeBtn]),
    ]),
    preEl,
  ]);

  const backdrop = el('div', {
    class: 'modal-backdrop',
    'data-testid': 'python-script-modal',
  }, [dialog]);

  const clearCopyTimer = bindCopyAction(copyBtn, copyIconWrap, copyLabel, () => scriptText);

  const close = () => {
    if (activePythonModalClose === close) activePythonModalClose = null;
    clearCopyTimer();
    document.removeEventListener('keydown', onKeyDown);
    backdrop.remove();
    if (lastFocus && lastFocus.isConnected) {
      lastFocus.focus({ preventScroll: true });
    }
  };

  activePythonModalClose = close;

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
    if (e.target === backdrop) close();
  });

  document.addEventListener('keydown', onKeyDown);
  document.body.appendChild(backdrop);
  closeBtn.focus({ preventScroll: true });
}

function buildBlockParams(
  block: SandboxBlock,
  index: number,
  expanded: boolean,
  opts: SandboxWorkbenchOptions,
  caps: ReturnType<typeof getTemplateSandboxCapabilities>
): HTMLElement | null {
  const updateBlock = (patch: Record<string, unknown>) => {
    const next = opts.blocks.map((b, i) => (i === index ? ({ ...b, ...patch } as SandboxBlock) : { ...b }));
    opts.onBlocksChange(next);
  };

  switch (block.kind) {
    case 'detect': {
      const current: SandboxVisionMode = block.vision ?? 'fixed';
      const modes: SandboxVisionMode[] = ['fixed', 'rgb', 'yolo'];
      const defaultLbl = defaultTargetLabelForTemplate(opts.templateId);
      const currentLbl = block.targetLabel ?? '';
      const labelQuickChips = ['cup', 'bottle', 'cube'];
      const rows: HTMLElement[] = [
        el('div', { class: 'wf-param-row' }, [
          el('span', { class: 'wf-param-label' }, [t('sandbox.param.vision')]),
          el(
            'div',
            { class: 'wf-chip-group' },
            modes.map((m) =>
              makeChipButton(
                t(`sandbox.param.vision.${m}`),
                current === m,
                opts.disabled,
                `block-${index}-vision-${m}`,
                () => updateBlock({ vision: m })
              )
            )
          ),
        ]),
      ];

      if (current !== 'fixed') {
        const labelInput = el('input', {
          type: 'text',
          class: 'wf-label-input mono',
          'data-testid': `block-${index}-label-input`,
          placeholder: defaultLbl,
          'aria-label': t('sandbox.param.targetLabel'),
        }) as HTMLInputElement;
        labelInput.value = currentLbl;
        labelInput.disabled = opts.disabled;
        labelInput.addEventListener('click', (e) => e.stopPropagation());
        labelInput.addEventListener('change', () => {
          const val = labelInput.value.trim();
          updateBlock({ targetLabel: val || undefined });
        });

        rows.push(
          el('div', { class: 'wf-param-row' }, [
            el('span', { class: 'wf-param-label' }, [t('sandbox.param.targetLabel')]),
            el('div', { class: 'wf-chip-group' }, [
              ...labelQuickChips.map((lbl) =>
                makeChipButton(
                  lbl,
                  (currentLbl || defaultLbl) === lbl,
                  opts.disabled,
                  `block-${index}-label-${lbl}`,
                  () => updateBlock({ targetLabel: lbl }),
                  'mono'
                )
              ),
              labelInput,
            ]),
          ])
        );
      }

      return el('div', { class: 'wf-block-params' }, rows);
    }

    case 'pick':
      return null;

    case 'via': {
      const clearance: SandboxViaClearance =
        block.clearance ?? ((block.viaZ ?? 0.11) >= 0.09 ? 'high' : 'low');
      const viaZ = block.viaZ ?? (clearance === 'low' ? 0.06 : 0.11);
      const clearances: SandboxViaClearance[] = ['low', 'high', 'bypass'];

      const rows: HTMLElement[] = [
        el('div', { class: 'wf-param-row' }, [
          el('span', { class: 'wf-param-label' }, [t('sandbox.param.clearance')]),
          el(
            'div',
            { class: 'wf-chip-group' },
            clearances.map((c) =>
              makeChipButton(
                t(`sandbox.param.clearance.${c}`),
                clearance === c,
                opts.disabled,
                `block-${index}-clearance-${c}`,
                () =>
                  updateBlock({
                    clearance: c,
                    viaZ: c === 'low' ? 0.06 : Math.max(0.11, viaZ >= 0.09 ? viaZ : 0.11),
                  })
              )
            )
          ),
        ]),
      ];

      if (clearance !== 'bypass') {
        rows.push(
          el('div', { class: 'wf-param-row' }, [
            el('span', { class: 'wf-param-label' }, [t('sandbox.param.viaZ')]),
            el(
              'div',
              { class: 'wf-chip-group' },
              VIA_Z_CHIPS.map((zVal) => {
                const mm = Math.round(zVal * 1000);
                const active = Math.abs(viaZ - zVal) < 0.004;
                return makeChipButton(
                  `${mm}mm`,
                  active,
                  opts.disabled,
                  `block-${index}-viaz-${mm}`,
                  () =>
                    updateBlock({
                      viaZ: zVal,
                      clearance: zVal >= 0.09 ? 'high' : 'low',
                    }),
                  'mono'
                );
              })
            ),
          ])
        );
      }

      if (expanded && clearance !== 'bypass') {
        const range = el('input', {
          type: 'range',
          class: 'wf-range',
          min: '0.03',
          max: '0.18',
          step: '0.005',
          value: viaZ.toFixed(3),
          'data-testid': `block-${index}-viaz-slider`,
          'aria-label': t('sandbox.param.viaZ'),
        }) as HTMLInputElement;
        range.disabled = opts.disabled;
        const readout = el('span', { class: 'wf-range-val mono' }, [`${Math.round(viaZ * 1000)}mm`]);
        range.addEventListener('click', (e) => e.stopPropagation());
        range.addEventListener('input', () => {
          readout.textContent = `${Math.round(Number(range.value) * 1000)}mm`;
        });
        range.addEventListener('change', () => {
          const zVal = Number(range.value);
          updateBlock({
            viaZ: zVal,
            clearance: zVal >= 0.09 ? 'high' : 'low',
          });
        });
        rows.push(el('div', { class: 'wf-range-row' }, [range, readout]));
      }

      return el('div', { class: 'wf-block-params' }, rows);
    }

    case 'station': {
      const stKind = block.station ?? 'dwell';
      const dwellS = block.dwellS ?? 1.5;
      const rows: HTMLElement[] = [
        el('div', { class: 'wf-param-row' }, [
          el('span', { class: 'wf-param-label' }, [t('sandbox.param.station')]),
          el('div', { class: 'wf-chip-group' }, [
            makeChipButton(
              t('sandbox.param.station.dwell'),
              stKind === 'dwell',
              opts.disabled,
              `block-${index}-station-dwell`,
              () => updateBlock({ station: 'dwell', dwellS: block.dwellS ?? 1.5 })
            ),
            makeChipButton(
              t('sandbox.param.station.aoi'),
              stKind === 'aoi',
              opts.disabled || !caps.supportsAoi,
              `block-${index}-station-aoi`,
              () => updateBlock({ station: 'aoi' })
            ),
          ]),
        ]),
      ];

      if (stKind === 'dwell') {
        rows.push(
          el('div', { class: 'wf-param-row' }, [
            el('span', { class: 'wf-param-label' }, [t('sandbox.param.dwellS')]),
            el(
              'div',
              { class: 'wf-chip-group' },
              DWELL_S_CHIPS.map((sVal) =>
                makeChipButton(
                  `${sVal.toFixed(1)}s`,
                  Math.abs(dwellS - sVal) < 0.05,
                  opts.disabled,
                  `block-${index}-dwell-${sVal.toFixed(1)}`,
                  () => updateBlock({ station: 'dwell', dwellS: sVal }),
                  'mono'
                )
              )
            ),
          ])
        );

        if (expanded) {
          const range = el('input', {
            type: 'range',
            class: 'wf-range',
            min: '0.1',
            max: '2.5',
            step: '0.1',
            value: dwellS.toFixed(1),
            'data-testid': `block-${index}-dwell-slider`,
            'aria-label': t('sandbox.param.dwellS'),
          }) as HTMLInputElement;
          range.disabled = opts.disabled;
          const readout = el('span', { class: 'wf-range-val mono' }, [`${dwellS.toFixed(1)}s`]);
          range.addEventListener('click', (e) => e.stopPropagation());
          range.addEventListener('input', () => {
            readout.textContent = `${Number(range.value).toFixed(1)}s`;
          });
          range.addEventListener('change', () => {
            updateBlock({ station: 'dwell', dwellS: Number(range.value) });
          });
          rows.push(el('div', { class: 'wf-range-row' }, [range, readout]));
        }
      }

      return el('div', { class: 'wf-block-params' }, rows);
    }

    case 'place': {
      const target: SandboxBlockTarget = block.target ?? 'primary';
      const targets: SandboxBlockTarget[] = ['primary', 'ng_bin', 'tray'];
      return el('div', { class: 'wf-block-params' }, [
        el('span', { class: 'wf-param-label' }, [t('sandbox.param.target')]),
        el(
          'div',
          { class: 'wf-chip-group' },
          targets.map((tgt) =>
            makeChipButton(
              t(`sandbox.param.target.${tgt}`),
              target === tgt,
              opts.disabled || (tgt === 'ng_bin' && !caps.supportsNg),
              `block-${index}-target-${tgt}`,
              () => updateBlock({ target: tgt })
            )
          )
        ),
      ]);
    }

    case 'move_pose':
    case 'branch_ng': {
      const currentSpeed = clampFirstRunMoveSpeed(block.speed_scale, 0.3);
      const makePoseInput = (
        value: string,
        placeholder: string,
        testId: string,
        ariaLabel: string,
        onCommit: (val: string) => void
      ): HTMLInputElement => {
        const input = el('input', {
          type: 'text',
          class: 'wf-label-input mono',
          'data-testid': testId,
          placeholder,
          'aria-label': ariaLabel,
        }) as HTMLInputElement;
        input.value = value;
        input.disabled = opts.disabled;
        input.addEventListener('click', (e) => e.stopPropagation());
        input.addEventListener('change', () => onCommit(input.value.trim()));
        return input;
      };
      const makeSpeedRow = (testIdPrefix: string): HTMLElement =>
        el('div', { class: 'wf-param-row' }, [
          el('span', { class: 'wf-param-label' }, [pick('速度比例', 'Speed')]),
          el(
            'div',
            { class: 'wf-chip-group' },
            MOVE_SPEED_CHIPS.map((s) =>
              makeChipButton(
                `${s.toFixed(2)}×`,
                Math.abs(currentSpeed - s) < 0.025,
                opts.disabled,
                `block-${index}-${testIdPrefix}-${s.toFixed(2)}`,
                () => updateBlock({ speed_scale: s }),
                'mono'
              )
            )
          ),
        ]);

      if (block.kind === 'move_pose') {
        const currentPose = block.pose?.trim() || 'scan';
        const poseInput = makePoseInput(
          currentPose,
          'scan',
          `block-${index}-pose-input`,
          pick('目标点位名称', 'Target Pose Name'),
          (val) => {
            if (val) updateBlock({ pose: val });
          }
        );

        const rows: HTMLElement[] = [
          el('div', { class: 'wf-param-row' }, [
            el('span', { class: 'wf-param-label' }, [pick('目标点位', 'Pose')]),
            el('div', { class: 'wf-chip-group' }, [
              ...MOVE_POSE_QUICK_POSES.map((p) =>
                makeChipButton(
                  p,
                  currentPose === p,
                  opts.disabled,
                  `block-${index}-pose-${p}`,
                  () => updateBlock({ pose: p }),
                  'mono'
                )
              ),
              poseInput,
            ]),
          ]),
          makeSpeedRow('speed'),
        ];

        if (expanded) {
          const range = el('input', {
            type: 'range',
            class: 'wf-range',
            min: '0.1',
            max: '0.5',
            step: '0.05',
            value: currentSpeed.toFixed(2),
            'data-testid': `block-${index}-speed-slider`,
            'aria-label': pick('速度比例', 'Speed Scale'),
          }) as HTMLInputElement;
          range.disabled = opts.disabled;
          const readout = el('span', { class: 'wf-range-val mono' }, [`${currentSpeed.toFixed(2)}×`]);
          range.addEventListener('click', (e) => e.stopPropagation());
          range.addEventListener('input', () => {
            readout.textContent = `${Number(range.value).toFixed(2)}×`;
          });
          range.addEventListener('change', () => {
            updateBlock({ speed_scale: clampFirstRunMoveSpeed(Number(range.value), 0.3) });
          });
          rows.push(el('div', { class: 'wf-range-row' }, [range, readout]));
        }

        return el('div', { class: 'wf-block-params' }, rows);
      }

      const condition: SandboxNgCondition = block.condition ?? 'ng';
      const ngPose = block.ng_pose?.trim() || 'bin_ng';
      const okPose = block.ok_pose?.trim() || 'primary';

      const condLabel = (c: SandboxNgCondition): string => {
        if (c === 'not_holding') return pick('未夹持', 'Not Holding');
        if (c === 'detect_fail') return pick('未检出', 'Detect Fail');
        return pick('NG 不良', 'NG Part');
      };

      const ngInput = makePoseInput(
        ngPose,
        'bin_ng',
        `block-${index}-ng-pose-input`,
        pick('NG 跳转点位', 'NG Pose'),
        (val) => updateBlock({ ng_pose: val || 'bin_ng' })
      );
      const okInput = makePoseInput(
        okPose,
        'primary',
        `block-${index}-ok-pose-input`,
        pick('OK 跳转点位', 'OK Pose'),
        (val) => updateBlock({ ok_pose: val || 'primary' })
      );

      return el('div', { class: 'wf-block-params' }, [
        el('div', { class: 'wf-param-row' }, [
          el('span', { class: 'wf-param-label' }, [pick('触发条件', 'Condition')]),
          el(
            'div',
            { class: 'wf-chip-group' },
            NG_CONDITIONS.map((c) =>
              makeChipButton(
                condLabel(c),
                condition === c,
                opts.disabled,
                `block-${index}-condition-${c}`,
                () => updateBlock({ condition: c })
              )
            )
          ),
        ]),
        el('div', { class: 'wf-param-row' }, [
          el('span', { class: 'wf-param-label' }, [pick('NG 点位', 'NG Pose')]),
          el('div', { class: 'wf-chip-group' }, [
            makeChipButton('bin_ng', ngPose === 'bin_ng', opts.disabled, `block-${index}-ng-pose-bin_ng`, () =>
              updateBlock({ ng_pose: 'bin_ng' }), 'mono'),
            ngInput,
          ]),
        ]),
        el('div', { class: 'wf-param-row' }, [
          el('span', { class: 'wf-param-label' }, [pick('OK 点位', 'OK Pose')]),
          el('div', { class: 'wf-chip-group' }, [
            makeChipButton('primary', okPose === 'primary', opts.disabled, `block-${index}-ok-pose-primary`, () =>
              updateBlock({ ok_pose: 'primary' }), 'mono'),
            makeChipButton('tray', okPose === 'tray', opts.disabled, `block-${index}-ok-pose-tray`, () =>
              updateBlock({ ok_pose: 'tray' }), 'mono'),
            okInput,
          ]),
        ]),
        makeSpeedRow('branch-speed'),
      ]);
    }
  }
}

function buildBlocksTab(
  opts: SandboxWorkbenchOptions,
  tid: SandboxTemplateId,
  caps: ReturnType<typeof getTemplateSandboxCapabilities>
): HTMLElement {
  const blocks = opts.blocks;

  const summary = el('div', { class: 'sandbox-blocks-meta' }, [
    el('span', { class: 'sandbox-blocks-summary mono' }, [
      t('sandbox.blocks.summary', { count: blocks.length }),
    ]),
    blocks.length <= 1
      ? el('span', { class: 'sandbox-blocks-hint' }, [t('sandbox.blocks.emptyHint')])
      : null,
  ]);

  const list = el(
    'div',
    { class: 'wf-block-list', role: 'list' },
    blocks.map((block, index) => {
      const isExpanded = opts.expandedBlockId === block.id;
      const isRunning = opts.activeBlockIndex === index;
      const isFailed =
        opts.failedBlockIndex === index ||
        (Boolean(opts.failedBlockId) && opts.failedBlockId === block.id);

      const cardCls = [
        'wf-block-item',
        'wf-block-card',
        isExpanded ? 'is-expanded' : '',
        isRunning ? 'is-running' : '',
        isFailed ? 'is-failed' : '',
      ]
        .filter(Boolean)
        .join(' ');

      const upBtn = el('button', {
        type: 'button',
        class: 'wf-act-btn',
        'data-testid': `block-up-${index}`,
        'aria-label': t('sandbox.btn.moveUp'),
        title: t('sandbox.btn.moveUp'),
      }, [svgIcon('up')]);
      upBtn.disabled = opts.disabled || index === 0;
      upBtn.addEventListener('click', (e) => {
        e.stopPropagation();
        if (opts.disabled || index === 0) return;
        const next = blocks.map((b) => ({ ...b }));
        const [item] = next.splice(index, 1);
        next.splice(index - 1, 0, item);
        opts.onBlocksChange(next);
      });

      const downBtn = el('button', {
        type: 'button',
        class: 'wf-act-btn',
        'data-testid': `block-down-${index}`,
        'aria-label': t('sandbox.btn.moveDown'),
        title: t('sandbox.btn.moveDown'),
      }, [svgIcon('down')]);
      downBtn.disabled = opts.disabled || index === blocks.length - 1;
      downBtn.addEventListener('click', (e) => {
        e.stopPropagation();
        if (opts.disabled || index === blocks.length - 1) return;
        const next = blocks.map((b) => ({ ...b }));
        const [item] = next.splice(index, 1);
        next.splice(index + 1, 0, item);
        opts.onBlocksChange(next);
      });

      const delBtn = el('button', {
        type: 'button',
        class: 'wf-act-btn is-danger',
        'data-testid': `block-del-${index}`,
        'aria-label': t('sandbox.btn.deleteBlock'),
        title: blocks.length <= 1 ? t('sandbox.blocks.emptyHint') : t('sandbox.btn.deleteBlock'),
      }, [svgIcon('delete')]);
      delBtn.disabled = opts.disabled || blocks.length <= 1;
      delBtn.addEventListener('click', (e) => {
        e.stopPropagation();
        if (opts.disabled || blocks.length <= 1) return;
        const next = blocks.filter((_, i) => i !== index).map((b) => ({ ...b }));
        opts.onBlocksChange(next);
      });

      const headBtn = el('button', {
        type: 'button',
        class: 'wf-block-head-btn',
        'data-testid': `block-toggle-${index}`,
        'aria-expanded': String(isExpanded),
      }, [
        el('span', { class: 'wf-step-num mono' }, [String(index + 1).padStart(2, '0')]),
        el('span', { class: 'wf-block-kind' }, [blockKindLabel(block.kind)]),
        el('span', { class: 'wf-block-summary mono' }, [blockSummaryChip(block, opts.config)]),
      ]);

      headBtn.addEventListener('click', () => {
        if (!opts.onExpandedChange) return;
        opts.onExpandedChange(isExpanded ? null : block.id);
      });

      const head = el('div', { class: 'wf-block-head' }, [
        headBtn,
        el('div', { class: 'wf-block-actions' }, [upBtn, downBtn, delBtn]),
      ]);

      const params = buildBlockParams(block, index, isExpanded, opts, caps);
      const attrs: Record<string, string> = {
        class: cardCls,
        role: 'listitem',
        'data-testid': 'sandbox-block-card',
        'data-block-id': block.id,
        'data-block-kind': block.kind,
        'data-block-index': String(index),
      };
      if (isFailed) attrs['data-failed'] = 'true';

      return el('div', attrs, [head, params]);
    })
  );

  const addBar = el('div', { class: 'sandbox-add-bar', 'data-testid': 'sandbox-add-bar' }, [
    el('span', { class: 'sandbox-add-label' }, [t('sandbox.btn.addBlock')]),
    el(
      'div',
      { class: 'sandbox-add-btns' },
      BLOCK_KINDS.map((kind) => {
        const btn = el('button', {
          type: 'button',
          class: 'wf-add-btn',
          'data-testid': `sandbox-add-${kind}`,
        }, [svgIcon('add'), el('span', {}, [blockKindLabel(kind)])]);
        btn.disabled = opts.disabled || blocks.length >= MAX_BLOCKS;
        btn.addEventListener('click', () => {
          if (opts.disabled || blocks.length >= MAX_BLOCKS) return;
          const created = createSandboxBlock(kind, tid);
          const next = [...blocks.map((b) => ({ ...b })), created];
          opts.onExpandedChange?.(created.id);
          opts.onBlocksChange(next);
        });
        return btn;
      })
    ),
  ]);

  return el('div', { class: 'sandbox-panel' }, [summary, list, addBar]);
}

function buildCellTab(
  opts: SandboxWorkbenchOptions,
  tid: SandboxTemplateId,
  caps: ReturnType<typeof getTemplateSandboxCapabilities>
): HTMLElement {
  const scene = normalizeSandboxSceneForTemplate(tid, opts.scene);

  const updateScene = (patch: Partial<SandboxSceneSpec>) => {
    opts.onSceneChange(normalizeSandboxSceneForTemplate(tid, { ...scene, ...patch }));
  };

  const presetRow = el(
    'div',
    { class: 'cell-preset-row' },
    PRESET_IDS.map((pid) => {
      const preset = SANDBOX_SCENE_PRESETS[pid];
      const built = preset.build(tid);
      const active = scenesEqual(scene, built);
      const btn = el('button', {
        type: 'button',
        class: `wf-chip cell-preset-btn ${active ? 'is-active' : ''}`,
        'data-testid': `sandbox-preset-${pid}`,
        'aria-pressed': String(active),
        title: pick(preset.descriptionZh, preset.descriptionEn),
      }, [pick(preset.labelZh, preset.labelEn)]);
      btn.disabled = opts.disabled;
      btn.addEventListener('click', () => {
        if (opts.disabled) return;
        opts.onSceneChange(preset.build(tid));
      });
      return btn;
    })
  );

  const dividerChips = DIVIDER_OPTIONS.map((mm) =>
    makeChipButton(
      mm === 0 ? t('sandbox.cell.divider.off') : `${mm}mm`,
      scene.dividerHeightMm === mm,
      opts.disabled || mm > caps.maxDividerMm,
      `scene-divider-${mm}`,
      () => updateScene({ dividerHeightMm: mm }),
      mm === 0 ? '' : 'mono'
    )
  );

  const aoiBtn = el('button', {
    type: 'button',
    class: `wf-chip cell-toggle-btn ${scene.aoiColumnEnabled ? 'is-active' : ''}`,
    'data-testid': 'scene-aoi-toggle',
    'aria-pressed': String(scene.aoiColumnEnabled),
  }, [scene.aoiColumnEnabled ? t('on') : t('off')]);
  aoiBtn.disabled = opts.disabled || !caps.supportsAoi;
  aoiBtn.addEventListener('click', () => {
    if (opts.disabled || !caps.supportsAoi) return;
    updateScene({ aoiColumnEnabled: !scene.aoiColumnEnabled });
  });

  const shuttleChips = SHUTTLE_OPTIONS.map((mode) =>
    makeChipButton(
      t(`sandbox.cell.shuttle.${mode}`),
      scene.shuttleMode === mode,
      opts.disabled || !caps.supportsShuttle,
      `scene-shuttle-${mode}`,
      () => updateScene({ shuttleMode: mode })
    )
  );

  const jitterChips = JITTER_OPTIONS.map((mm) =>
    makeChipButton(
      `${mm}mm`,
      scene.jitterMm === mm,
      opts.disabled || !caps.supportsJitter,
      `scene-jitter-${mm}`,
      () => updateScene({ jitterMm: mm }),
      'mono'
    )
  );

  const ngChips = NG_OPTIONS.map((pct) =>
    makeChipButton(
      `${pct}%`,
      scene.ngRatePct === pct,
      opts.disabled || !caps.supportsNg,
      `scene-ng-${pct}`,
      () => updateScene({ ngRatePct: pct }),
      'mono'
    )
  );

  return el('div', { class: 'sandbox-panel' }, [
    el('section', { class: 'cell-section' }, [
      el('div', { class: 'cell-section-title' }, [t('sandbox.cell.presets')]),
      presetRow,
    ]),
    el('section', { class: 'cell-section' }, [
      el('div', { class: 'cell-section-title' }, [t('sandbox.cell.obstacles')]),
      el('div', { class: 'cell-row' }, [
        el('span', { class: 'cell-row-label' }, [t('sandbox.cell.divider')]),
        el('div', { class: 'wf-chip-group' }, dividerChips),
      ]),
      el('div', { class: 'cell-row cell-row-inline' }, [
        el('span', { class: 'cell-row-label' }, [t('sandbox.cell.aoi')]),
        aoiBtn,
      ]),
      el('div', { class: 'cell-row' }, [
        el('span', { class: 'cell-row-label' }, [t('sandbox.cell.shuttle')]),
        el('div', { class: 'wf-chip-group' }, shuttleChips),
      ]),
    ]),
    el('section', { class: 'cell-section' }, [
      el('div', { class: 'cell-section-title' }, [t('sandbox.cell.chaos')]),
      el('div', { class: 'cell-row' }, [
        el('span', { class: 'cell-row-label' }, [t('sandbox.cell.jitter')]),
        el('div', { class: 'wf-chip-group' }, jitterChips),
      ]),
      el('div', { class: 'cell-row' }, [
        el('span', { class: 'cell-row-label' }, [t('sandbox.cell.ngRate')]),
        el('div', { class: 'wf-chip-group' }, ngChips),
      ]),
    ]),
    !caps.supportsAoi
      ? el('p', { class: 'cell-cap-note' }, [t('sandbox.cell.so101Note')])
      : null,
  ]);
}

let activeBridgePopoverCleanup: (() => void) | null = null;

function isInteractiveTarget(target: unknown): boolean {
  if (!target || typeof target !== 'object') return false;
  const maybeEl = target as { closest?: (sel: string) => unknown; tagName?: string };
  if (typeof maybeEl.closest === 'function') {
    return Boolean(maybeEl.closest('button, input, select, textarea, a, [tabindex]'));
  }
  const tag = typeof maybeEl.tagName === 'string' ? maybeEl.tagName.toUpperCase() : '';
  return tag === 'BUTTON' || tag === 'INPUT' || tag === 'SELECT' || tag === 'TEXTAREA' || tag === 'A';
}

function buildBridgeControl(opts: SandboxWorkbenchOptions): HTMLElement {
  activeBridgePopoverCleanup?.();
  activeBridgePopoverCleanup = null;

  const bridge: SandboxWorkbenchBridgeProps = opts.pageBridge ?? {
    status: { state: 'disconnected', endpoint: null, sessionId: null, error: null },
    popoverOpen: false,
    draftCode: '',
    inlineError: null,
    onTogglePopover: () => {},
    onConnect: () => {},
    onDisconnect: () => {},
  };

  const { status, popoverOpen } = bridge;
  const shortSession =
    status.state === 'connected' && status.sessionId
      ? status.sessionId.slice(0, 8)
      : null;

  const badgeBtn = el('button', {
    type: 'button',
    class: `sandbox-bridge-badge mono is-${status.state}`,
    'data-testid': 'sandbox-bridge-badge',
    'aria-expanded': String(popoverOpen),
    'aria-haspopup': 'dialog',
    title: t('sandbox.bridge.popoverTitle'),
  }, [
    el('span', { class: 'sandbox-bridge-dot', 'aria-hidden': 'true' }),
    svgIcon('link'),
    el('span', { class: 'sandbox-bridge-label' }, [t('sandbox.bridge.label')]),
    el('span', { class: 'sandbox-bridge-state' }, [t(`sandbox.bridge.state.${status.state}`)]),
    shortSession
      ? el('span', {
          class: 'sandbox-bridge-session',
          'data-testid': 'sandbox-bridge-session-badge',
        }, [shortSession])
      : null,
  ]);

  badgeBtn.addEventListener('click', (e) => {
    e.stopPropagation();
    bridge.onTogglePopover(!popoverOpen);
  });

  const metaRow = el('div', { class: 'sandbox-header-meta' }, [badgeBtn]);
  const controlWrap = el('div', { class: 'sandbox-bridge-control' }, [metaRow]);

  if (!popoverOpen) {
    return controlWrap;
  }

  const closePopover = (returnFocus: boolean): void => {
    activeBridgePopoverCleanup?.();
    activeBridgePopoverCleanup = null;
    if (returnFocus && typeof badgeBtn.focus === 'function') {
      badgeBtn.focus({ preventScroll: true });
    }
    bridge.onTogglePopover(false);
  };

  const closeBtn = el('button', {
    type: 'button',
    class: 'wf-act-btn sandbox-bridge-close',
    'data-testid': 'bridge-popover-close-btn',
    'aria-label': t('sandbox.bridge.close'),
    title: t('sandbox.bridge.close'),
  }, [svgIcon('close')]);
  closeBtn.addEventListener('click', (e) => {
    e.stopPropagation();
    closePopover(true);
  });

  const bodyNodes: Array<HTMLElement | null> = [
    el('div', { class: 'sandbox-bridge-popover-head' }, [
      el('span', { class: 'sandbox-bridge-popover-title', id: 'sandbox-bridge-popover-title' }, [
        t('sandbox.bridge.popoverTitle'),
      ]),
      closeBtn,
    ]),
    el('p', { class: 'sandbox-bridge-popover-desc' }, [t('sandbox.bridge.popoverDesc')]),
  ];

  if (status.state === 'connected') {
    bodyNodes.push(
      el('div', { class: 'sandbox-bridge-connected-info', 'data-testid': 'bridge-connected-info' }, [
        el('div', { class: 'sandbox-bridge-info-row' }, [
          el('span', { class: 'sandbox-bridge-info-key' }, [t('sandbox.bridge.endpointLabel')]),
          el('span', { class: 'sandbox-bridge-info-val mono' }, [status.endpoint ?? '—']),
        ]),
        el('div', { class: 'sandbox-bridge-info-row' }, [
          el('span', { class: 'sandbox-bridge-info-key' }, [t('sandbox.bridge.sessionLabel')]),
          el('span', {
            class: 'sandbox-bridge-info-val mono',
            'data-testid': 'bridge-session-id',
          }, [status.sessionId ?? '—']),
        ]),
      ])
    );
    const disconnectBtn = el('button', {
      type: 'button',
      class: 'sandbox-tool-btn is-danger sandbox-bridge-disconnect-btn',
      'data-testid': 'bridge-disconnect-btn',
    }, [t('sandbox.bridge.disconnect')]);
    disconnectBtn.addEventListener('click', (e) => {
      e.stopPropagation();
      bridge.onDisconnect();
    });
    bodyNodes.push(disconnectBtn);
  } else {
    const inputEl = el('input', {
      id: 'sandbox-bridge-code-input',
      type: 'text',
      class: 'sandbox-bridge-input mono',
      'data-testid': 'bridge-code-input',
      placeholder: t('sandbox.bridge.codePlaceholder'),
      autocomplete: 'off',
      spellcheck: 'false',
    });
    inputEl.value = bridge.draftCode ?? '';
    inputEl.addEventListener('input', () => {
      bridge.onDraftCodeChange?.(inputEl.value);
    });
    inputEl.addEventListener('keydown', (e) => {
      if (e.key === 'Enter') {
        e.preventDefault();
        bridge.onConnect(inputEl.value);
      }
    });

    const connectBtn = el('button', {
      type: 'button',
      class: 'sandbox-tool-btn sandbox-bridge-connect-btn',
      'data-testid': 'bridge-connect-btn',
    }, [
      status.state === 'connecting'
        ? t('sandbox.bridge.state.connecting')
        : t('sandbox.bridge.connect'),
    ]);
    connectBtn.disabled = status.state === 'connecting';
    connectBtn.addEventListener('click', (e) => {
      e.stopPropagation();
      bridge.onConnect(inputEl.value);
    });

    const currentUrl =
      typeof window !== 'undefined' && window.location?.href
        ? window.location.href.split('#')[0]
        : 'https://sensecraft-statics.seeed.cc/solution-app/rebot-cyclops/index.html?mode=sandbox';

    bodyNodes.push(
      el('label', { class: 'sandbox-bridge-field-label', for: 'sandbox-bridge-code-input' }, [
        t('sandbox.bridge.codeLabel'),
      ]),
      el('div', { class: 'sandbox-bridge-form-row' }, [inputEl, connectBtn]),
      el('details', { class: 'sandbox-bridge-guide', open: 'open', 'data-testid': 'bridge-setup-guide' }, [
        el('summary', { class: 'sandbox-bridge-guide-summary' }, [
          pick('用 SenseCraft CLI 一键启动后端（推荐）', 'Start backend with SenseCraft CLI (Recommended)'),
        ]),
        el('div', { class: 'sandbox-bridge-guide-body' }, [
          el('p', {}, [
            el('strong', {}, [pick('1. 安装 SenseCraft CLI（本机 PC，仅需一次）：', '1. Install SenseCraft CLI (local PC, once): ')]),
          ]),
          el('code', { class: 'sandbox-bridge-guide-cmd mono' }, [
            'npx @seeed-studio/solution-cli install',
          ]),
          el('p', {}, [
            el('strong', {}, [pick('2. 一键打开当前沙盒并自动配对 Page Bridge：', '2. Open & auto-pair Page Bridge: ')]),
          ]),
          el('code', { class: 'sandbox-bridge-guide-cmd mono' }, [
            `solution-cli page open "${currentUrl}" --wait`,
          ]),
          el('p', {}, [
            pick(
              '自动通过本地跳板绕过 Chrome HTTPS 本地网络拦截；配对后 Agent 可直接运行 solution-cli page call getState / detect / runTest。仅网页仿真无需安装。',
              'Routes via the local launcher to bypass Chrome HTTPS local-network blocks. Then Agents can run solution-cli page call getState / detect / runTest. Browser-only sim needs no backend.'
            ),
          ]),
          el('p', {}, [
            el('strong', {}, [pick('3. 部署到 reCamera 真机：', '3. Deploy to real reCamera arm: ')]),
            pick(
              '可用 solution-cli deploy rebot_agent_arm 部署 armd 到 reCamera（192.168.42.1:8765），或点「部署到真机」导出离线脚本 / ACT 策略包。',
              'Use solution-cli deploy rebot_agent_arm to deploy armd to reCamera (192.168.42.1:8765), or click "Deploy to Arm" to export offline scripts / ACT bundles.'
            ),
          ]),
        ]),
      ])
    );
  }

  const errText =
    bridge.inlineError ||
    (status.state === 'error' ? status.error?.message ?? null : null);
  if (errText) {
    bodyNodes.push(
      el('div', {
        class: 'sandbox-bridge-error',
        role: 'alert',
        'data-testid': 'bridge-inline-error',
      }, [errText])
    );
  }

  const localLaunchUrl = status.state === 'error' ? bridge.localLaunchUrl ?? null : null;
  if (localLaunchUrl) {
    const localLaunchBtn = el('button', {
      type: 'button',
      class: 'sandbox-tool-btn sandbox-bridge-local-launch-btn',
      'data-testid': 'bridge-local-launch-btn',
    }, [t('sandbox.bridge.localLaunchBtn')]);
    localLaunchBtn.addEventListener('click', (e) => {
      e.stopPropagation();
      bridge.onOpenLocalLaunch?.(localLaunchUrl);
    });
    bodyNodes.push(
      el('div', {
        class: 'sandbox-bridge-local-fallback',
        'data-testid': 'bridge-local-launch-box',
      }, [
        el('p', { class: 'sandbox-bridge-local-note' }, [t('sandbox.bridge.localLaunchNote')]),
        localLaunchBtn,
      ])
    );
  }

  const popover = el('section', {
    class: 'sandbox-bridge-popover',
    role: 'dialog',
    'aria-labelledby': 'sandbox-bridge-popover-title',
    'data-testid': 'sandbox-bridge-popover',
  }, bodyNodes);

  popover.addEventListener('pointerdown', (e) => {
    e.stopPropagation();
  });

  controlWrap.append(popover);

  const onDocKeyDown = (ev: Event): void => {
    if (!controlWrap.isConnected) {
      activeBridgePopoverCleanup?.();
      activeBridgePopoverCleanup = null;
      return;
    }
    const ke = ev as KeyboardEvent;
    if (ke.key !== 'Escape') return;
    ke.preventDefault();
    ke.stopPropagation();
    closePopover(true);
  };

  const onDocPointerDown = (ev: Event): void => {
    if (!controlWrap.isConnected) {
      activeBridgePopoverCleanup?.();
      activeBridgePopoverCleanup = null;
      return;
    }
    const target = ev.target as Node | null;
    if (target && controlWrap.contains(target)) return;
    const returnFocus = !isInteractiveTarget(target);
    closePopover(returnFocus);
  };

  document.addEventListener('keydown', onDocKeyDown);
  document.addEventListener('pointerdown', onDocPointerDown);
  activeBridgePopoverCleanup = () => {
    document.removeEventListener('keydown', onDocKeyDown);
    document.removeEventListener('pointerdown', onDocPointerDown);
  };

  return controlWrap;
}

function buildAgentApiTab(opts: SandboxWorkbenchOptions, tid: SandboxTemplateId): HTMLElement {
  const bridgeEndpoint = opts.pageBridge?.status?.endpoint ?? null;
  const ctx = {
    templateId: tid,
    robot: opts.config.robot ?? (tid === 'template_so101_pick' ? 'so-arm101' : 'b601dm'),
    toolId: opts.config.toolId,
    bridgeEndpoint,
  };

  const copyPromptIcon = el('span', { class: 'btn-ico-wrap' }, [svgIcon('copy')]);
  const copyPromptLabel = el('span', {}, [pick('复制给 Agent', 'Copy for Agent')]);
  const copyPromptBtn = el('button', {
    type: 'button',
    class: 'sandbox-tool-btn is-primary',
    'data-testid': 'sandbox-copy-agent-prompt-btn',
  }, [copyPromptIcon, copyPromptLabel]);
  bindCopyAction(copyPromptBtn, copyPromptIcon, copyPromptLabel, () => buildAgentPromptForSandbox(ctx));

  const copySchemaIcon = el('span', { class: 'btn-ico-wrap' }, [svgIcon('code')]);
  const copySchemaLabel = el('span', {}, [pick('复制 JSON Schema', 'Copy JSON Schema')]);
  const copySchemaBtn = el('button', {
    type: 'button',
    class: 'sandbox-tool-btn',
    'data-testid': 'sandbox-copy-api-schema-btn',
  }, [copySchemaIcon, copySchemaLabel]);
  bindCopyAction(copySchemaBtn, copySchemaIcon, copySchemaLabel, () =>
    JSON.stringify(buildSandboxApiSchema(ctx), null, 2)
  );

  const groups: Array<{ titleZh: string; titleEn: string; names: string[] }> = [
    {
      titleZh: '观测与视觉',
      titleEn: 'Observe & Vision',
      names: ['getState', 'detect', 'captureCamera'],
    },
    {
      titleZh: '原子控制',
      titleEn: 'Atomic Control',
      names: ['moveTo', 'moveJoints', 'gripper', 'setIo', 'executeSteps'],
    },
    {
      titleZh: '仿真评测',
      titleEn: 'Run & Evaluate',
      names: ['runTest', 'runBatch', 'reset'],
    },
    {
      titleZh: '环境与资产',
      titleEn: 'Scene & Deploy',
      names: ['applyPatch', 'exportArtifact', 'importCustomAsset', 'listArmdSandboxPacks', 'loadArmdSandboxScene'],
    },
  ];

  const byName = new Map(SANDBOX_BRIDGE_METHODS.map((m) => [m.name, m]));
  const sections: HTMLElement[] = [];

  for (const grp of groups) {
    const items: HTMLElement[] = [];
    for (const name of grp.names) {
      const desc = byName.get(name);
      if (!desc) continue;
      const exStr =
        desc.examples && desc.examples.length > 0 ? JSON.stringify(desc.examples[0]) : '{}';
      items.push(
        el('div', { class: 'wf-step-card sandbox-api-card', 'data-testid': `sandbox-api-${desc.name}` }, [
          el('div', { class: 'wf-step-head' }, [
            el('span', { class: 'wf-step-title mono' }, [desc.name]),
            el('span', { class: 'wf-step-badge mono' }, [desc.kind.toUpperCase()]),
          ]),
          el('div', { class: 'sandbox-api-summary' }, [desc.summary]),
          el('code', { class: 'sandbox-api-example mono' }, [`${desc.name}(${exStr})`]),
        ])
      );
    }
    if (items.length > 0) {
      sections.push(
        el('div', { class: 'sandbox-api-group' }, [
          el('div', { class: 'sandbox-api-group-title' }, [pick(grp.titleZh, grp.titleEn)]),
          ...items,
        ])
      );
    }
  }

  return el('div', { class: 'sandbox-api-panel', 'data-testid': 'sandbox-api-panel' }, [
    el('p', { class: 'sandbox-api-intro' }, [
      pick(
        '网页仿真无需后端即可直接运行；点击「复制给 Agent」交给任意本机 Agent 即可自动配对、导入素材并操控沙盒，调试完成后点「部署到真机」。',
        'Browser simulation needs no backend. Click "Copy for Agent" so any local Agent can pair, import scenes, and control the sandbox; click "Deploy to Arm" when ready.'
      ),
    ]),
    el('div', { class: 'sandbox-toolbar sandbox-api-actions' }, [copyPromptBtn, copySchemaBtn]),
    el('details', { class: 'sandbox-bridge-guide', 'data-testid': 'sandbox-api-reference-details' }, [
      el('summary', { class: 'sandbox-bridge-guide-summary' }, [
        pick(
          `查看 ${SANDBOX_BRIDGE_METHODS.length} 个 Agent RPC 接口定义（仅供开发者调试）`,
          `Inspect ${SANDBOX_BRIDGE_METHODS.length} Agent RPC definitions (developer reference)`
        ),
      ]),
      el('div', { style: 'display:flex; flex-direction:column; gap:8px; margin-top:8px;' }, sections),
    ]),
  ]);
}

/** Build the Sandbox Workbench containing Agent API manifest, cell & chaos controls, and Python modal trigger. */
export function buildSandboxWorkbench(opts: SandboxWorkbenchOptions): HTMLElement {
  const tid: SandboxTemplateId = isSandboxTemplateId(opts.templateId)
    ? opts.templateId
    : 'template_pcb';
  const caps = getTemplateSandboxCapabilities(tid);

  const tabApiBtn = el('button', {
    type: 'button',
    role: 'tab',
    class: `sandbox-tab-btn ${opts.activeTab === 'api' || opts.activeTab === 'blocks' ? 'is-active' : ''}`,
    'data-testid': 'sandbox-tab-api',
    'aria-selected': String(opts.activeTab === 'api'),
  }, [pick('Agent API', 'Agent API')]);
  tabApiBtn.addEventListener('click', () => {
    if (opts.activeTab !== 'api') opts.onTabChange('api');
  });

  const tabCellBtn = el('button', {
    type: 'button',
    role: 'tab',
    class: `sandbox-tab-btn ${opts.activeTab === 'cell' ? 'is-active' : ''}`,
    'data-testid': 'sandbox-tab-cell',
    'aria-selected': String(opts.activeTab === 'cell'),
  }, [t('sandbox.tab.cell')]);
  tabCellBtn.addEventListener('click', () => {
    if (opts.activeTab !== 'cell') opts.onTabChange('cell');
  });

  const isActTemplate = tid === 'template_module_assembly' || tid === 'template_dual_cable';

  const viewBtn = el('button', {
    type: 'button',
    class: 'sandbox-tool-btn',
    'data-testid': 'sandbox-view-python-btn',
  }, [svgIcon('code'), el('span', {}, [t('sandbox.btn.viewScript')])]);
  viewBtn.addEventListener('click', () => {
    openPythonScriptModal({
      templateId: tid,
      config: opts.config,
      scene: opts.scene,
      blocks: opts.blocks,
    });
  });

  const copyIconWrap = el('span', { class: 'btn-ico-wrap' }, [svgIcon('copy')]);
  const copyLabel = el('span', {}, [t('sandbox.btn.copyScript')]);
  const copyBtn = el('button', {
    type: 'button',
    class: 'sandbox-tool-btn',
    'data-testid': 'sandbox-copy-python-btn',
  }, [copyIconWrap, copyLabel]);
  bindCopyAction(copyBtn, copyIconWrap, copyLabel, () =>
    generateSandboxPythonScript(tid, buildEffectiveConfig(opts))
  );

  const resetBtn = el('button', {
    type: 'button',
    class: 'sandbox-tool-btn',
    'data-testid': 'sandbox-reset-blocks-btn',
  }, [svgIcon('reset'), el('span', {}, [t('sandbox.btn.resetBlocks')])]);
  resetBtn.disabled = opts.disabled;
  resetBtn.addEventListener('click', () => {
    if (opts.disabled) return;
    opts.onResetDefaults();
  });

  const toolbarBtns: HTMLElement[] = isActTemplate ? [resetBtn] : [viewBtn, copyBtn, resetBtn];

  if (opts.onImportAsset) {
    const importBtn = el('button', {
      type: 'button',
      class: 'sandbox-tool-btn',
      'data-testid': 'sandbox-import-asset-btn',
    }, [svgIcon('add'), el('span', {}, [t('sandbox.btn.importAsset')])]);
    importBtn.disabled = opts.disabled;
    importBtn.addEventListener('click', () => {
      if (opts.disabled) return;
      opts.onImportAsset?.();
    });
    toolbarBtns.push(importBtn);
  }

  if (opts.onOpenRealArmWizard) {
    const deployBtn = el('button', {
      type: 'button',
      class: `sandbox-tool-btn sandbox-deploy-btn ${opts.sandboxPassed ? 'is-ready' : ''}`,
      'data-testid': 'sandbox-deploy-real-btn',
    }, [
      svgIcon('link'),
      el('span', {}, [t('sandbox.btn.deployRealArm')]),
    ]);
    deployBtn.disabled = opts.disabled;
    deployBtn.addEventListener('click', () => {
      if (opts.disabled) return;
      opts.onOpenRealArmWizard?.();
    });
    toolbarBtns.push(deployBtn);
  }

  let assetChip: HTMLElement | null = null;
  if (opts.customAsset) {
    const clearBtn = el('button', {
      type: 'button',
      class: 'wf-act-btn',
      'data-testid': 'sandbox-clear-asset-btn',
      'aria-label': t('sandbox.asset.clear'),
      title: t('sandbox.asset.clear'),
    }, [svgIcon('close')]);
    clearBtn.disabled = opts.disabled;
    clearBtn.addEventListener('click', () => {
      if (opts.disabled) return;
      opts.onClearCustomAsset?.();
    });
    assetChip = el('div', { class: 'sandbox-asset-chip', 'data-testid': 'sandbox-custom-asset-chip' }, [
      el('span', { class: 'sandbox-asset-badge' }, [t('sandbox.asset.badge')]),
      ...(opts.customAsset.source === 'armd' || opts.customAsset.source === 'agent'
        ? [
            el(
              'span',
              {
                class: `sandbox-asset-source-badge is-source-${opts.customAsset.source}`,
                'data-testid': 'sandbox-asset-source-badge',
              },
              [opts.customAsset.source === 'armd' ? 'armd' : 'Agent']
            ),
          ]
        : []),
      el('span', { class: 'sandbox-asset-name mono' }, [opts.customAsset.name]),
      clearBtn,
    ]);
  }

  const buildProjectControl = (): HTMLElement | null => {
    const ps = opts.projectStore;
    if (!ps) return null;

    const selectEl = el('select', {
      class: 'wf-label-input mono',
      'data-testid': 'sandbox-project-select',
      'aria-label': pick('工作区项目', 'Workspace Project'),
    }) as HTMLSelectElement;
    selectEl.disabled = opts.disabled;

    if (ps.projects.length === 0) {
      const emptyOpt = el('option', { value: '' }, [pick('默认临时工程', 'Unsaved Workspace')]) as HTMLOptionElement;
      selectEl.appendChild(emptyOpt);
    } else {
      for (const proj of ps.projects) {
        const opt = el('option', { value: proj.id }, [`${proj.name} (${proj.sceneId})`]) as HTMLOptionElement;
        if (proj.id === ps.activeProjectId) opt.selected = true;
        selectEl.appendChild(opt);
      }
      if (ps.activeProjectId) {
        selectEl.value = ps.activeProjectId;
      }
    }
    selectEl.addEventListener('change', () => {
      if (opts.disabled || !selectEl.value) return;
      ps.onSelectProject(selectEl.value);
    });

    const newBtn = el('button', {
      type: 'button',
      class: 'sandbox-tool-btn',
      'data-testid': 'sandbox-project-new-btn',
      title: pick('新建工程', 'New Project'),
    }, [svgIcon('add'), el('span', {}, [pick('新建', 'New')])]);
    newBtn.disabled = opts.disabled;
    newBtn.addEventListener('click', () => {
      if (opts.disabled) return;
      ps.onNewProject();
    });

    const delBtn = el('button', {
      type: 'button',
      class: 'wf-act-btn is-danger',
      'data-testid': 'sandbox-project-del-btn',
      'aria-label': pick('删除当前工程', 'Delete Project'),
      title: pick('删除当前工程', 'Delete Project'),
    }, [svgIcon('delete')]);
    delBtn.disabled = opts.disabled || !ps.activeProjectId;
    delBtn.addEventListener('click', () => {
      if (opts.disabled || !ps.activeProjectId) return;
      ps.onDeleteProject(ps.activeProjectId);
    });

    const storageLabel = ps.storageBackend === 'memory' ? 'MEM' : 'IDB';
    const badgeEl = el('span', {
      class: 'sandbox-bridge-session mono',
      'data-testid': 'sandbox-project-storage-badge',
      title:
        ps.storageBackend === 'memory'
          ? pick('内存持久化回退模式', 'In-memory fallback storage')
          : pick('IndexedDB 自动持久化', 'IndexedDB auto-saved'),
    }, [storageLabel]);

    return el('div', { class: 'wf-param-row', 'data-testid': 'sandbox-project-bar' }, [
      el('span', { class: 'wf-param-label' }, [pick('工程', 'Project')]),
      selectEl,
      newBtn,
      delBtn,
      badgeEl,
    ]);
  };

  const projectBar = buildProjectControl();
  const header = el('div', { class: 'sandbox-header' }, [
    buildBridgeControl(opts),
    ...(projectBar ? [projectBar] : []),
    ...(assetChip ? [assetChip] : []),
    el('div', { class: 'sandbox-tabs', role: 'tablist' }, [tabApiBtn, tabCellBtn]),
    el('div', { class: 'sandbox-toolbar' }, toolbarBtns),
  ]);

  const body =
    opts.activeTab === 'api'
      ? buildAgentApiTab(opts, tid)
      : opts.activeTab === 'blocks'
        ? buildBlocksTab(opts, tid, caps)
        : buildCellTab(opts, tid, caps);

  return el('div', { class: 'sandbox-wb', 'data-testid': 'sandbox-workbench' }, [header, body]);
}
