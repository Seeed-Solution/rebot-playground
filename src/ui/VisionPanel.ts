/**
 * Slot 02 reCamera vision panel: Tier-1 preset cards (campaign + sandbox), Tier-2 three-stage
 * pipeline composer (sandbox), and the live SG2002 ION memory meter.
 */

import type { JobRunConfig, VisionDetectorKind, VisionPipelineSpec, VisionPresetId } from '../adapters/types.ts';
import { pick, t, type StringKey } from '../i18n/index.ts';
import { el, fmt } from './dom.ts';
import { SG2002_ION, computeVisionIonBudget, presetToPipeline, resolveVisionPipeline } from '../engine/levels.ts';
import type { ControlsOptions } from './Controls.ts';

export const VISION_PRESETS: Array<{ id: VisionPresetId; label: StringKey; tip: StringKey; glyph: string }> = [
  { id: 'blind', label: 'visionBlind', tip: 'visionBlindTip', glyph: '⌖' },
  { id: 'aruco', label: 'visionAruco', tip: 'visionArucoTip', glyph: '▦' },
  { id: 'yolo_detect', label: 'visionYolo', tip: 'visionYoloTip', glyph: '⬚' },
  { id: 'closed_loop', label: 'visionClosed', tip: 'visionClosedTip', glyph: '⟲' },
];

const DETECTORS: Array<{ id: VisionDetectorKind; label: StringKey }> = [
  { id: 'none', label: 'detNone' },
  { id: 'aruco', label: 'detAruco' },
  { id: 'yolo_detect', label: 'detYoloDetect' },
  { id: 'yolo_obb', label: 'detYoloObb' },
  { id: 'yolo_segment', label: 'detYoloSegment' },
];

export const ION_AMBER_MB = 52;

function samePipeline(a: VisionPipelineSpec, b: VisionPipelineSpec): boolean {
  return a.detector === b.detector && a.depth === b.depth && a.maskFocus === b.maskFocus && a.onnxServo === b.onnxServo;
}

/** The Tier-1 preset whose pipeline equals this one, or null for a custom composer pipeline. */
export function matchingPreset(p: VisionPipelineSpec): VisionPresetId | null {
  return VISION_PRESETS.find((v) => samePipeline(presetToPipeline(v.id), p))?.id ?? null;
}

/**
 * Closest preset id for a composed pipeline. Keeps resolveVisionPipeline() from substituting the
 * preset's pipeline (it does so when preset != blind and detector == none).
 */
function derivePreset(p: VisionPipelineSpec): VisionPresetId {
  if (p.detector === 'none') return 'blind';
  if (p.detector === 'aruco') return 'aruco';
  return p.onnxServo ? 'closed_loop' : 'yolo_detect';
}

export function pipelinePatch(p: VisionPipelineSpec): Partial<JobRunConfig> {
  return { visionPipeline: p, visionPreset: derivePreset(p), policyEnabled: p.onnxServo };
}

/** policy-toggle / vision-servo-toggle: both drive policyEnabled and visionPipeline.onnxServo. */
export function servoPatch(config: JobRunConfig, on: boolean): Partial<JobRunConfig> {
  const p = resolveVisionPipeline(config);
  if (on && p.detector === 'none') return pipelinePatch({ ...presetToPipeline('closed_loop'), depth: p.depth });
  return pipelinePatch({ ...p, onnxServo: on });
}

/** Short badge text for the vision slot: preset / detector + used MB. */
/** Compact deck-slot names (full names live in the drawer cards). */
const PRESET_SHORT: Record<VisionPresetId, [string, string]> = {
  blind: ['盲抓', 'Blind'],
  aruco: ['ArUco', 'ArUco'],
  yolo_detect: ['目标对准', 'YOLO Align'],
  closed_loop: ['闭环追踪', 'Closed-Loop'],
};
const DETECTOR_SHORT: Record<VisionDetectorKind, [string, string]> = {
  none: ['无检测', 'None'],
  aruco: ['ArUco', 'ArUco'],
  yolo_detect: ['YOLO', 'YOLO'],
  yolo_obb: ['YOLO-OBB', 'YOLO-OBB'],
  yolo_segment: ['YOLO-Seg', 'YOLO-Seg'],
};

/** Deck badge: algorithm first, then a short ION figure, e.g. '目标对准 · 38.0M' / 'YOLO-Seg+D · 69.5M'. */
export function visionBadge(config: JobRunConfig): string {
  const p = resolveVisionPipeline(config);
  const preset = matchingPreset(p);
  const name = preset
    ? pick(...PRESET_SHORT[preset])
    : `${pick(...(DETECTOR_SHORT[p.detector] ?? DETECTOR_SHORT.none))}${p.depth ? '+D' : ''}${p.onnxServo ? '+S' : ''}`;
  const b = computeVisionIonBudget(p);
  return `${name} · ${fmt(b.usedMb, 1)}M`;
}

function switchRow(testid: string, label: StringKey, tip: string, on: boolean, disabled: boolean, onToggle: () => void, extraCls = ''): HTMLElement {
  const btn = el('button', {
    type: 'button',
    class: `switch ${on ? 'is-on' : ''}`,
    role: 'switch',
    'aria-checked': String(on),
    'data-testid': testid,
    'aria-label': t(label),
  }, [el('span', { class: 'switch-knob' }), el('span', { class: 'switch-text' }, [on ? t('on') : t('off')])]);
  btn.disabled = disabled;
  btn.addEventListener('click', () => {
    if (disabled) return;
    onToggle();
  });
  return el('div', { class: `ctl ctl-row ${extraCls}` }, [
    el('div', { class: 'ctl-col' }, [el('span', { class: 'ctl-label' }, [t(label)]), el('span', { class: 'ctl-tip' }, [tip])]),
    btn,
  ]);
}

const mbTag = (mb: number) => el('span', { class: 'mb-tag mono' }, [`+${fmt(mb, 1)} MB`]);

function isDepthOnlyPipeline(p: VisionPipelineSpec): boolean {
  return p.detector === 'none' && p.depth && !p.onnxServo;
}

function buildDepthOnlyHint(): HTMLElement {
  return el('div', { class: 'depth-only-hint', 'data-testid': 'depth-only-hint', role: 'alert' }, [
    el('div', { class: 'depth-only-title' }, [t('depthOnlyTitle')]),
    el('p', { class: 'depth-only-body' }, [t('depthOnlyBody')]),
  ]);
}

const XRAY_PRESET_KEYS: Record<VisionPresetId, { det: StringKey; depth: StringKey; loop: StringKey }> = {
  blind: { det: 'xrayBlindDet', depth: 'xrayBlindDepth', loop: 'xrayBlindLoop' },
  aruco: { det: 'xrayArucoDet', depth: 'xrayArucoDepth', loop: 'xrayArucoLoop' },
  yolo_detect: { det: 'xrayYoloDet', depth: 'xrayYoloDepth', loop: 'xrayYoloLoop' },
  closed_loop: { det: 'xrayClosedDet', depth: 'xrayClosedDepth', loop: 'xrayClosedLoop' },
};

function presetXray(o: ControlsOptions, current: VisionPipelineSpec): HTMLElement {
  const activePreset = matchingPreset(current);
  const budget = computeVisionIonBudget(current);
  const algoDelta = Math.max(0, Number((budget.usedMb - budget.baseMb - budget.reserveMb).toFixed(1)));

  let detText: string;
  let depthText: string;
  let loopText: string;
  if (activePreset) {
    const k = XRAY_PRESET_KEYS[activePreset];
    detText = t(k.det);
    depthText = t(k.depth);
    loopText = t(k.loop);
  } else {
    const detSpec = DETECTORS.find((d) => d.id === current.detector) ?? DETECTORS[0];
    const detMb = SG2002_ION.detectors[current.detector] ?? 0;
    detText = `${t(detSpec.label)} (+${fmt(detMb, 1)} MB)`;
    depthText = `${t(current.depth ? 'xrayDepthOn' : 'xrayDepthOff')}${current.maskFocus ? t('xrayMaskOn') : ''}`;
    loopText = t(current.onnxServo ? 'xrayLoopServo' : 'xrayLoopOpen');
  }

  const stepNode = (stageKey: StringKey, value: string, extraCls = '') =>
    el('div', { class: `preset-xray-step ${extraCls}`.trim() }, [
      el('span', { class: 'preset-xray-stage' }, [t(stageKey)]),
      el('span', { class: 'preset-xray-val' }, [value]),
    ]);

  const details = el('details', { class: 'preset-xray', 'data-testid': 'vision-preset-xray' }, [
    el('summary', { class: 'preset-xray-sum' }, [
      el('span', { class: 'preset-xray-title' }, [t('visionXraySummary')]),
      el('span', { class: 'preset-xray-badge mono' }, [
        t('visionXrayCostDelta', { mb: fmt(algoDelta, 1), total: fmt(budget.usedMb, 1) }),
      ]),
    ]),
    el('div', { class: 'preset-xray-flow' }, [
      stepNode('visionXrayStage1', detText, current.detector !== 'none' ? 'is-on' : ''),
      el('span', { class: 'preset-xray-arrow', 'aria-hidden': 'true' }, ['→']),
      stepNode('visionXrayStage2', depthText, current.depth || current.maskFocus ? 'is-on' : ''),
      el('span', { class: 'preset-xray-arrow', 'aria-hidden': 'true' }, ['→']),
      stepNode('visionXrayStage3', loopText, current.onnxServo ? 'is-servo' : ''),
    ]),
  ]);
  details.open = o.sceneId === 'level5_policy';
  return details;
}

function presetCards(o: ControlsOptions, current: VisionPipelineSpec): HTMLElement {
  const active = matchingPreset(current);
  const cards = VISION_PRESETS.map((v) => {
    const isActive = active === v.id;
    const mb = computeVisionIonBudget(presetToPipeline(v.id)).usedMb;
    const b = el('button', {
      type: 'button',
      class: `vision-card vision-card-${v.id} ${isActive ? 'is-active' : ''}`,
      'data-testid': `vision-select-${v.id}`,
      'aria-pressed': String(isActive),
    }, [
      el('span', { class: 'vision-card-glyph', 'aria-hidden': 'true' }, [v.glyph]),
      el('span', { class: 'vision-card-name' }, [t(v.label)]),
      el('span', { class: 'vision-card-tip' }, [t(v.tip)]),
      el('span', { class: 'vision-card-mb mono' }, [`${fmt(mb, 1)} MB`]),
    ]);
    b.disabled = o.disabled;
    b.addEventListener('click', () => {
      if (o.disabled || isActive) return;
      o.onChange({ visionPreset: v.id, visionPipeline: presetToPipeline(v.id), policyEnabled: v.id === 'closed_loop' }, true);
    });
    return b;
  });
  return el('div', { class: 'ctl' }, [
    el('span', { class: 'ctl-label' }, [t('visionTier1')]),
    el('p', { class: 'slot-guide-intro' }, [t('visionGuideIntro')]),
    el('div', { class: 'vision-cards' }, cards),
    presetXray(o, current),
  ]);
}

function composer(o: ControlsOptions, p: VisionPipelineSpec): HTMLElement {
  const set = (patch: Partial<VisionPipelineSpec>) => o.onChange(pipelinePatch({ ...p, ...patch }), true);
  const detBtns = DETECTORS.map((d) => {
    const isActive = p.detector === d.id;
    const mb = SG2002_ION.detectors[d.id];
    const b = el('button', {
      type: 'button',
      class: `pill det-pill ${isActive ? 'is-active' : ''}`,
      'data-testid': `detector-kind-${d.id}`,
      'aria-pressed': String(isActive),
    }, [el('span', {}, [t(d.label)]), mb > 0 ? mbTag(mb) : null]);
    b.disabled = o.disabled;
    b.addEventListener('click', () => {
      if (o.disabled || isActive) return;
      set({ detector: d.id });
    });
    return b;
  });
  const maskBad = p.maskFocus && p.detector !== 'yolo_segment';
  const depthOnly = isDepthOnlyPipeline(p);
  const stage = (n: number, title: StringKey, body: HTMLElement[]) =>
    el('div', { class: 'stage' }, [
      el('div', { class: 'stage-head' }, [el('span', { class: 'stage-num mono' }, [String(n)]), el('span', { class: 'stage-title' }, [t(title)])]),
      ...body,
    ]);
  return el('div', { class: 'vision-composer', 'data-testid': 'vision-composer' }, [
    el('div', { class: 'composer-title' }, [t('composerTitle')]),
    stage(1, 'stageDetector', [el('div', { class: 'det-row' }, detBtns)]),
    el('div', { class: 'stage-arrow', 'aria-hidden': 'true' }, ['↓']),
    stage(2, 'stageDepth', [
      switchRow('vision-depth-toggle', 'depthToggle', t('depthTip'), p.depth, o.disabled, () => set({ depth: !p.depth }), depthOnly ? 'ctl-warn' : ''),
      ...(depthOnly ? [buildDepthOnlyHint()] : []),
      switchRow('vision-mask-focus-toggle', 'maskFocusToggle', t('maskFocusTip'), p.maskFocus, o.disabled, () => set({ maskFocus: !p.maskFocus }), maskBad ? 'ctl-warn' : ''),
      ...(maskBad ? [el('p', { class: 'inline-hint', role: 'note' }, [t('maskFocusNeedsSeg')])] : []),
    ]),
    el('div', { class: 'stage-arrow', 'aria-hidden': 'true' }, ['↓']),
    stage(3, 'stageServo', [
      switchRow('vision-servo-toggle', 'servoToggle', `${t('servoTip')} · +${fmt(SG2002_ION.onnxServoMb, 1)} MB`, p.onnxServo, o.disabled, () => o.onChange(servoPatch(o.config, !p.onnxServo), true)),
    ]),
  ]);
}

/** Segmented SG2002 ION bar: base + reserve + detector + depth + servo against the 62.9 MB cap. */
export function buildIonMeter(p: VisionPipelineSpec): HTMLElement {
  const b = computeVisionIonBudget(p);
  const det = SG2002_ION.detectors[p.detector] ?? 0;
  type Seg = { cls: string; label: StringKey; mb: number };
  const all: Seg[] = [
    { cls: 'seg-base', label: 'ionBase', mb: b.baseMb },
    { cls: 'seg-reserve', label: 'ionReserve', mb: b.reserveMb },
    { cls: 'seg-det', label: 'ionDetector', mb: det },
    { cls: 'seg-depth', label: 'ionDepth', mb: p.depth ? SG2002_ION.depthMb : 0 },
    { cls: 'seg-servo', label: 'ionServo', mb: p.onnxServo ? SG2002_ION.onnxServoMb : 0 },
  ];
  const segs = all.filter((s) => s.mb > 0);
  const scale = Math.max(b.totalMb, b.usedMb);
  const state = b.exceeded ? 'is-over' : b.usedMb >= ION_AMBER_MB ? 'is-amber' : 'is-ok';
  return el('div', { class: `ion-meter ${state}`, 'data-testid': 'vision-ion-meter', 'data-used-mb': fmt(b.usedMb, 1), 'data-exceeded': String(b.exceeded) }, [
    el('div', { class: 'ion-head' }, [
      el('span', { class: 'ctl-label' }, [t('ionTitle')]),
      el('span', { class: 'ion-value mono' }, [`${fmt(b.usedMb, 1)} / ${fmt(b.totalMb, 1)} MB`]),
    ]),
    el('div', {
      class: 'ion-bar',
      role: 'meter',
      'aria-valuemin': '0',
      'aria-valuemax': String(b.totalMb),
      'aria-valuenow': String(b.usedMb),
      'aria-label': t('ionTitle'),
    }, [
      ...segs.map((s) => el('span', { class: `ion-seg ${s.cls}`, style: `width:${((s.mb / scale) * 100).toFixed(2)}%`, title: `${t(s.label)} ${fmt(s.mb, 1)} MB` })),
      el('span', { class: 'ion-limit', style: `left:${((b.totalMb / scale) * 100).toFixed(2)}%`, 'aria-hidden': 'true' }),
    ]),
    el('div', { class: 'ion-legend' }, segs.map((s) => el('span', { class: 'ion-key' }, [el('i', { class: `ion-dot ${s.cls}`, 'aria-hidden': 'true' }), `${t(s.label)} ${fmt(s.mb, 1)}`]))),
    b.exceeded
      ? el('p', { class: 'ion-warn', role: 'alert' }, [`${t('ionOverflow')} (+${fmt(b.usedMb - b.totalMb, 1)} MB)`])
      : el('p', { class: 'ion-sub' }, [b.usedMb >= ION_AMBER_MB ? `${t('ionNearLimit')} · ` : '', t('ionRemaining', { mb: fmt(b.remainingMb, 1) })]),
  ]);
}

export function buildVisionPanel(o: ControlsOptions): HTMLElement[] {
  const p = resolveVisionPipeline(o.config);
  const out: HTMLElement[] = [presetCards(o, p)];
  if (o.controls.visionComposer) {
    out.push(composer(o, p));
  } else if (isDepthOnlyPipeline(p)) {
    out.push(buildDepthOnlyHint());
  }
  out.push(buildIonMeter(p));
  return out;
}
