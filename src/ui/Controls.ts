/**
 * Configurator controls: tool pills, sliders and toggles. Groups not enabled for
 * the current level stay in the DOM with `hidden` set.
 */

import type { JobRunConfig, LevelControls } from '../adapters/types.ts';
import { t, type StringKey } from '../i18n/index.ts';
import { el, fmt } from './dom.ts';
import { computeEffectiveLinearSpeedMps, MAX_SIM_LINEAR_SPEED_MPS } from '../engine/levels.ts';

export const ALL_CONTROLS: Required<LevelControls> = {
  toolSelector: true,
  speedSliders: true,
  keepoutToggle: true,
  viaPointZ: true,
  dwellSlider: true,
  ngSorting: true,
  collisionGuard: true,
  policyToggle: true,
};

const TOOLS: Array<{ id: string; label: StringKey }> = [
  { id: 'default', label: 'toolDefault' },
  { id: 'wide_cup_gripper', label: 'toolWide' },
  { id: 'suction', label: 'toolSuction' },
  { id: 'screwdriver', label: 'toolScrewdriver' },
];

export interface ControlsOptions {
  config: JobRunConfig;
  controls: LevelControls;
  availableTools: string[];
  disabled: boolean;
  /** live = still dragging (update labels / preview), commit = final value */
  onChange: (patch: Partial<JobRunConfig>, commit: boolean) => void;
}

interface SliderSpec {
  key: 'speedScale' | 'linearSpeedMps' | 'viaPointZ' | 'dwellS';
  testid: string;
  label: StringKey;
  tip: StringKey;
  min: number;
  max: number;
  step: number;
  unit: string;
  digits: number;
  fallback: number;
  warnAbove?: number;
}

const SLIDERS: Record<string, SliderSpec> = {
  speedScale: { key: 'speedScale', testid: 'speed-scale-slider', label: 'speedScale', tip: 'speedScaleTip', min: 0.1, max: 1.0, step: 0.05, unit: '×', digits: 2, fallback: 0.3, warnAbove: 0.5 },
  linearSpeedMps: { key: 'linearSpeedMps', testid: 'linear-speed-slider', label: 'linearSpeed', tip: 'linearSpeedTip', min: 0.01, max: 0.25, step: 0.01, unit: 'm/s', digits: 2, fallback: 0.04 },
  viaPointZ: { key: 'viaPointZ', testid: 'via-z-slider', label: 'viaZ', tip: 'viaZTip', min: 0.03, max: 0.16, step: 0.005, unit: 'm', digits: 3, fallback: 0.11 },
  dwellS: { key: 'dwellS', testid: 'dwell-slider', label: 'dwell', tip: 'dwellTip', min: 0.1, max: 2.5, step: 0.1, unit: 's', digits: 1, fallback: 1.0 },
};

function slider(spec: SliderSpec, o: ControlsOptions, onLive?: (v: number) => void): HTMLElement {
  const value = (o.config[spec.key] as number | undefined) ?? spec.fallback;
  const out = el('output', { class: 'ctl-value mono' }, [`${fmt(value, spec.digits)} ${spec.unit}`]);
  const input = el('input', {
    type: 'range',
    class: 'range',
    'data-testid': spec.testid,
    min: String(spec.min),
    max: String(spec.max),
    step: String(spec.step),
    value: String(value),
    'aria-label': t(spec.label),
  });
  input.disabled = o.disabled;
  const wrap = el('div', { class: 'ctl' }, [
    el('div', { class: 'ctl-head' }, [el('label', { class: 'ctl-label', title: t(spec.tip) }, [t(spec.label)]), out]),
    input,
    el('div', { class: 'ctl-tip' }, [t(spec.tip)]),
  ]);
  const paintWarn = (v: number) => wrap.classList.toggle('ctl-warn', spec.warnAbove !== undefined && v > spec.warnAbove);
  paintWarn(value);
  input.addEventListener('input', () => {
    const v = Number(input.value);
    out.textContent = `${fmt(v, spec.digits)} ${spec.unit}`;
    paintWarn(v);
    onLive?.(v);
    o.onChange({ [spec.key]: v }, false);
  });
  input.addEventListener('change', () => o.onChange({ [spec.key]: Number(input.value) }, true));
  return wrap;
}

function toggle(
  key: 'keepoutActive' | 'ngSorting' | 'collisionGuard' | 'policyEnabled',
  testid: string,
  label: StringKey,
  tip: StringKey,
  o: ControlsOptions
): HTMLElement {
  const on = Boolean(o.config[key]);
  const btn = el('button', {
    type: 'button',
    class: `switch ${on ? 'is-on' : ''}`,
    role: 'switch',
    'aria-checked': String(on),
    'data-testid': testid,
    'aria-label': t(label),
  }, [el('span', { class: 'switch-knob' }), el('span', { class: 'switch-text' }, [on ? t('on') : t('off')])]);
  btn.disabled = o.disabled;
  btn.addEventListener('click', () => o.onChange({ [key]: !on }, true));
  return el('div', { class: 'ctl ctl-row' }, [
    el('div', { class: 'ctl-col' }, [el('span', { class: 'ctl-label' }, [t(label)]), el('span', { class: 'ctl-tip' }, [t(tip)])]),
    btn,
  ]);
}

/** Effective TCP linear speed = speedScale × linearSpeedMps, updated live while dragging. */
function speedGroup(o: ControlsOptions): HTMLElement[] {
  let scale = o.config.speedScale ?? SLIDERS.speedScale.fallback;
  let linear = o.config.linearSpeedMps ?? SLIDERS.linearSpeedMps.fallback;
  const value = el('output', { class: 'ctl-value mono', 'data-testid': 'effective-tcp-speed' });
  const paint = () => {
    value.textContent = `${computeEffectiveLinearSpeedMps(linear, scale).toFixed(3)} m/s`;
  };
  paint();
  const readout = el('div', { class: 'ctl ctl-readout' }, [
    el('div', { class: 'ctl-head' }, [el('span', { class: 'ctl-label' }, [t('effectiveTcpSpeed')]), value]),
    el('div', { class: 'ctl-tip' }, [t('effectiveTcpSpeedTip', { cap: MAX_SIM_LINEAR_SPEED_MPS.toFixed(2) })]),
  ]);
  return [
    slider(SLIDERS.speedScale, o, (v) => {
      scale = v;
      paint();
    }),
    slider(SLIDERS.linearSpeedMps, o, (v) => {
      linear = v;
      paint();
    }),
    readout,
  ];
}

export function buildControls(o: ControlsOptions): HTMLElement {
  const c = o.controls;
  const toolPills = TOOLS.map(({ id, label }) => {
    const available = o.availableTools.includes(id);
    const active = o.config.toolId === id;
    const b = el('button', {
      type: 'button',
      class: `pill ${active ? 'is-active' : ''}`,
      'data-testid': `tool-select-${id}`,
      'aria-pressed': String(active),
      title: available ? t(label) : t('toolUnavailable'),
    }, [t(label)]);
    b.disabled = o.disabled || !available;
    b.addEventListener('click', () => {
      if (!active) o.onChange({ toolId: id }, true);
    });
    return b;
  });

  const group = (show: boolean | undefined, ...nodes: HTMLElement[]) => {
    const g = el('div', { class: 'ctl-group' }, nodes);
    g.hidden = !show;
    return g;
  };

  return el('section', { class: 'card controls' }, [
    el('h3', { class: 'card-title' }, [t('parameters')]),
    group(c.toolSelector, el('div', { class: 'ctl' }, [el('span', { class: 'ctl-label' }, [t('tool')]), el('div', { class: 'pill-row' }, toolPills)])),
    group(c.speedSliders, ...speedGroup(o)),
    group(c.keepoutToggle, toggle('keepoutActive', 'keepout-toggle', 'keepout', 'keepoutTip', o)),
    group(c.viaPointZ, slider(SLIDERS.viaPointZ, o)),
    group(c.dwellSlider, slider(SLIDERS.dwellS, o)),
    group(c.ngSorting, toggle('ngSorting', 'ng-sorting-toggle', 'ngSorting', 'ngSortingTip', o)),
    group(c.collisionGuard, toggle('collisionGuard', 'collision-guard-toggle', 'collisionGuard', 'collisionGuardTip', o)),
    group(c.policyToggle, toggle('policyEnabled', 'policy-toggle', 'policy', 'policyTip', o)),
  ]);
}
