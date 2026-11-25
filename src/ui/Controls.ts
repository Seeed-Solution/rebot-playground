/**
 * Loadout slot controls: tool pills (slot 01), vision panel (slot 02), process cards (slot 03)
 * and safety consequence cards (slot 04). Only the open slot's controls are in the DOM, so every
 * data-testid exists at most once.
 */

import type { BundleFile, JobRunConfig, LevelControls, LoadoutSlotId, RobotId } from '../adapters/types.ts';
import {
  TOOL_CONFIG_DIGEST_RE,
  computeToolConfigDigestSync,
  getImmutableRobotToolBaseline,
  normalizeRobotIdForToolDigest,
  resolveEffectiveToolTcpOffset,
  validateArmdOverlay,
  validateManifestCollectionTypes,
  validateReservedDefaultTool,
  validateToolAttachBody,
  validateToolKind,
  validateToolRobots,
} from '../adapters/toolDigest.ts';
import { validatePackId } from '../engine/sandboxSpec.ts';
import { pick, t, type StringKey } from '../i18n/index.ts';
import { el, fmt } from './dom.ts';
import { computeDynamicClearance, computeEffectiveLinearSpeedMps, presetToPipeline } from '../engine/levels.ts';
import { isActPolicyScene } from './LoadoutDeck.ts';
import { buildVisionPanel, servoPatch } from './VisionPanel.ts';

export const ALL_CONTROLS: Required<LevelControls> = {
  toolSelector: true,
  speedSliders: true,
  keepoutToggle: true,
  viaPointZ: true,
  dwellSlider: true,
  ngSorting: true,
  collisionGuard: true,
  policyToggle: true,
  visionSelector: true,
  visionComposer: true,
};

export const TOOL_LABEL_KEYS: Record<string, StringKey> = {
  default: 'toolDefault',
  wide_cup_gripper: 'toolWide',
  suction: 'toolSuction',
  screwdriver: 'toolScrewdriver',
  soft_finray_gripper: 'toolSoftFinray',
  thin_compliant_gripper: 'toolThinCompliant',
};

export const TOOL_TIP_KEYS: Record<string, StringKey> = {
  default: 'toolDefaultTip',
  wide_cup_gripper: 'toolWideTip',
  suction: 'toolSuctionTip',
  screwdriver: 'toolScrewdriverTip',
  soft_finray_gripper: 'toolSoftFinrayTip',
  thin_compliant_gripper: 'toolThinCompliantTip',
};

export const TOOLS: Array<{ id: string; label: StringKey }> = [
  { id: 'default', label: 'toolDefault' },
  { id: 'wide_cup_gripper', label: 'toolWide' },
  { id: 'suction', label: 'toolSuction' },
  { id: 'screwdriver', label: 'toolScrewdriver' },
  { id: 'soft_finray_gripper', label: 'toolSoftFinray' },
  { id: 'thin_compliant_gripper', label: 'toolThinCompliant' },
];

export interface ControlsOptions {
  config: JobRunConfig;
  controls: LevelControls;
  availableTools: string[];
  bundle?: BundleFile | null;
  disabled: boolean;
  sceneId?: string;
  isCampaign?: boolean;
  /** live = still dragging (update labels / preview), commit = final value */
  onChange: (patch: Partial<JobRunConfig>, commit: boolean) => void;
}

const VIA_Z_MIN = 0.03;
const VIA_Z_MAX = 0.16;
const VIA_Z_STEP = 0.005;
const VIA_Z_FALLBACK = 0.11;
const VIA_Z_SAFE_MM = 75;
const VIA_Z_WARN_MM = 95;

const DWELL_MIN = 0.1;
const DWELL_MAX = 2.5;
const DWELL_STEP = 0.1;
const DWELL_FALLBACK = 1.0;
const DWELL_VALID_S = 1.2;

const SCALE_MIN = 0.1;
const SCALE_MAX = 1.0;
const SCALE_STEP = 0.05;
const SCALE_FALLBACK = 0.3;

const LINEAR_MIN = 0.01;
const LINEAR_MAX = 0.25;
const LINEAR_STEP = 0.01;
const LINEAR_FALLBACK = 0.04;

function clamp(v: number, min: number, max: number): number {
  return Math.max(min, Math.min(max, v));
}

function setTone(node: HTMLElement, tone: 'is-danger' | 'is-warn' | 'is-ok'): void {
  node.classList.remove('is-danger', 'is-warn', 'is-ok');
  node.classList.add(tone);
}

/* ------------------------------------------------------------- Slot 03: Obstacle Clearance */

const VIA_Z_PRESETS: Array<{ value: number; testid: string; label: StringKey }> = [
  { value: 0.04, testid: 'via-z-preset-40', label: 'viaZPreset40' },
  { value: 0.11, testid: 'via-z-preset-110', label: 'viaZPreset110' },
  { value: 0.145, testid: 'via-z-preset-145', label: 'viaZPreset145' },
];

interface MotionCoupledState {
  z: number;
  scale: number;
  linear: number;
  onViaZLive?: (z: number) => void;
  onSpeedLive?: (scale: number, linear: number) => void;
  syncViaZ?: () => void;
}

function viaZCard(o: ControlsOptions, coupled?: MotionCoupledState): HTMLElement {
  const initialZ = coupled?.z ?? o.config.viaPointZ ?? VIA_Z_FALLBACK;
  const dividerHeightMm = o.config.sandboxScene?.dividerHeightMm;
  const hasExplicitDivider = dividerHeightMm !== undefined;
  const wallTopM = hasExplicitDivider ? dividerHeightMm / 1000 : undefined;
  const noDivider = dividerHeightMm === 0;
  const safeMm = noDivider ? 0 : (hasExplicitDivider ? dividerHeightMm + 25 : VIA_Z_SAFE_MM);
  const warnMm = noDivider ? 0 : (hasExplicitDivider ? safeMm + 20 : VIA_Z_WARN_MM);

  const readout = el('output', { class: 'ctl-value mono' });

  const lagSpan = el('span', { class: 'clearance-lag-span', 'aria-hidden': 'true' });
  lagSpan.hidden = true;
  const thumb = el('span', { class: 'clearance-thumb', 'aria-hidden': 'true' });
  const safePctNum = noDivider
    ? 0
    : clamp(((safeMm / 1000 - VIA_Z_MIN) / (VIA_Z_MAX - VIA_Z_MIN)) * 100, 0, 100);
  const warnPctNum = noDivider
    ? 0
    : clamp(((warnMm / 1000 - VIA_Z_MIN) / (VIA_Z_MAX - VIA_Z_MIN)) * 100, safePctNum, 100);
  const safePct = safePctNum.toFixed(2);
  const warnPct = warnPctNum.toFixed(2);

  const safeLine = el('span', { class: 'clearance-safe-line', style: `left: ${safePct}%`, 'aria-hidden': 'true' });
  if (noDivider) safeLine.hidden = true;

  const lblDanger = noDivider
    ? pick('无隔板', 'No divider')
    : !hasExplicitDivider || dividerHeightMm === 50
      ? t('viaZZoneDanger')
      : pick(`危险撞墙 <${safeMm}mm`, `Hit <${safeMm}mm`);
  const lblSafe = noDivider
    ? pick('无安全线限制', 'No wall limit')
    : !hasExplicitDivider || dividerHeightMm === 50
      ? t('viaZZoneSafeLine')
      : pick(`安全线 ${safeMm}mm`, `${safeMm}mm safe`);

  const meter = el('div', { class: 'clearance-meter' }, [
    el('div', { class: 'clearance-track' }, [
      el('span', { class: 'clearance-zone-danger', style: `width: ${safePct}%` }),
      el('span', { class: 'clearance-zone-warn', style: `left: ${safePct}%; width: ${(warnPctNum - safePctNum).toFixed(2)}%` }),
      el('span', { class: 'clearance-zone-ok', style: `left: ${warnPct}%; width: ${(100 - warnPctNum).toFixed(2)}%` }),
      safeLine,
      lagSpan,
      thumb,
    ]),
    el('div', { class: 'clearance-labels' }, [
      el('span', { class: 'clearance-lbl-danger' }, [lblDanger]),
      el('span', { class: 'clearance-lbl-safe' }, [lblSafe]),
      el('span', { class: 'clearance-lbl-ok' }, [t('viaZZoneClear')]),
    ]),
  ]);

  const coupledEq = el('div', { class: 'coupled-eq mono' });
  const coupledMsg = el('div', { class: 'coupled-msg ctl-status' });
  const coupledLegend = el('div', { class: 'coupled-legend' }, [t('dualTrackLegend')]);
  coupledLegend.hidden = true;
  const coupledStrip = el('div', { class: 'coupled-clearance-strip', 'data-testid': 'coupled-clearance-strip' }, [
    coupledEq,
    coupledMsg,
    coupledLegend,
  ]);

  const input = el('input', {
    type: 'range',
    class: 'range',
    'data-testid': 'via-z-slider',
    min: String(VIA_Z_MIN),
    max: String(VIA_Z_MAX),
    step: String(VIA_Z_STEP),
    value: String(initialZ),
    'aria-label': t('viaZTitle'),
  });
  input.disabled = o.disabled;

  const presetLabel = (spec: { value: number; label: StringKey }): string => {
    if (noDivider) {
      if (spec.value <= 0.05) return pick('40 mm 低位直跨', '40 mm Low Direct');
      if (spec.value <= 0.12) return pick('110 mm 标准抬升', '110 mm Standard');
      return pick('145 mm 高位绕行', '145 mm High Clear');
    }
    if (hasExplicitDivider && dividerHeightMm !== 50) {
      const pMm = Math.round(spec.value * 1000);
      if (pMm < safeMm) return pick(`${pMm} mm 穿墙撞击`, `${pMm} mm Hit Wall`);
      if (pMm <= 120) return pick(`${pMm} mm 安全越障`, `${pMm} mm Safe Clear`);
      return pick(`${pMm} mm 高空绕行`, `${pMm} mm High Clear`);
    }
    return t(spec.label);
  };

  const presetBtns = VIA_Z_PRESETS.map((p) => {
    const btn = el('button', {
      type: 'button',
      class: 'preset-btn',
      'data-testid': p.testid,
      'aria-pressed': 'false',
    }, [presetLabel(p)]);
    btn.disabled = o.disabled;
    btn.addEventListener('click', () => {
      if (o.disabled) return;
      input.value = String(p.value);
      paint(p.value);
      o.onChange({ viaPointZ: p.value }, true);
    });
    return { spec: p, btn };
  });

  const subText = noDivider
    ? pick('当前无中央隔板，调节搬运段过渡抬升高度 Z', 'No central divider active; adjust transit lift height Z')
    : !hasExplicitDivider || dividerHeightMm === 50
      ? t('viaZSub')
      : pick(
          `吸起工件后横向跨越 ${dividerHeightMm} mm 隔板的安全净高（隔板 + 工件安全线 ≥ ${safeMm} mm）`,
          `Lift height to clear the ${dividerHeightMm} mm central divider wall (safe >= ${safeMm} mm)`
        );

  const card = el('div', { class: 'ctl-card ctl-clearance' }, [
    el('div', { class: 'ctl-card-head' }, [
      el('span', { class: 'ctl-card-title' }, [t('viaZTitle')]),
      readout,
    ]),
    el('p', { class: 'ctl-card-sub' }, [subText]),
    meter,
    coupledStrip,
    el('div', { class: 'preset-row' }, presetBtns.map((p) => p.btn)),
    input,
  ]);

  const paint = (z: number) => {
    if (coupled) coupled.z = z;
    const scale = coupled ? coupled.scale : (o.config.speedScale ?? SCALE_FALLBACK);
    const linear = coupled ? coupled.linear : (o.config.linearSpeedMps ?? LINEAR_FALLBACK);
    const dyn = computeDynamicClearance(z, scale, linear, wallTopM);
    const mm = Math.round(z * 1000);
    readout.textContent = `${mm} mm`;

    const tone: 'is-danger' | 'is-warn' | 'is-ok' = noDivider
      ? (dyn.cornerSagMm >= 4 ? 'is-warn' : 'is-ok')
      : !dyn.dynamicSafe
        ? 'is-danger'
        : mm < warnMm || dyn.effectiveMm < warnMm || dyn.cornerSagMm >= 4
          ? 'is-warn'
          : 'is-ok';
    setTone(card, tone);
    setTone(coupledMsg, tone);

    coupledEq.textContent = t('coupledEquation', {
      via: dyn.viaMm,
      sag: dyn.cornerSagMm,
      eff: dyn.effectiveMm,
    });
    let stripTone: 'is-danger' | 'is-warn' | 'is-ok';
    if (noDivider) {
      if (dyn.cornerSagMm >= 4) {
        stripTone = 'is-warn';
        coupledMsg.textContent = pick(
          `⚠ 产生 −${dyn.cornerSagMm}mm 拐角内切，实测净高 ${dyn.effectiveMm}mm（当前无隔板）`,
          `⚠ −${dyn.cornerSagMm}mm corner sag leaves ${dyn.effectiveMm}mm effective (no divider)`
        );
      } else {
        stripTone = 'is-ok';
        coupledMsg.textContent = pick(
          `✓ 低速无拐角内切下垂（实测净高 ${dyn.effectiveMm}mm · 当前无隔板）`,
          `✓ Zero corner sag (${dyn.effectiveMm}mm clearance · no divider)`
        );
      }
    } else if (!dyn.staticSafe) {
      stripTone = 'is-danger';
      coupledMsg.textContent =
        !hasExplicitDivider || dividerHeightMm === 50
          ? t('coupledStaticDanger', {
              via: dyn.viaMm,
              sag: dyn.cornerSagMm,
              eff: dyn.effectiveMm,
            })
          : pick(
              `✕ 计划仅 ${dyn.viaMm}mm（叠加 −${dyn.cornerSagMm}mm 下垂后仅 ${dyn.effectiveMm}mm），必撞 ${dividerHeightMm}mm 隔板`,
              `✕ Planned ${dyn.viaMm}mm (drops to ${dyn.effectiveMm}mm with −${dyn.cornerSagMm}mm sag) — hits ${dividerHeightMm}mm wall`
            );
    } else if (dyn.lagInducedClip) {
      stripTone = 'is-danger';
      coupledMsg.textContent =
        !hasExplicitDivider || dividerHeightMm === 50
          ? t('coupledLagClipWarn', {
              sag: dyn.cornerSagMm,
              eff: dyn.effectiveMm,
            })
          : pick(
              `⚠ 静态高于 ${safeMm}mm，但超速内切下垂 −${dyn.cornerSagMm}mm → 实测 ${dyn.effectiveMm}mm 擦撞隔板`,
              `⚠ Static >${safeMm}mm, but speed sag −${dyn.cornerSagMm}mm -> ${dyn.effectiveMm}mm hits divider`
            );
    } else if (dyn.cornerSagMm >= 4) {
      stripTone = 'is-warn';
      coupledMsg.textContent =
        !hasExplicitDivider || dividerHeightMm === 50
          ? t('coupledOkWithLag', {
              sag: dyn.cornerSagMm,
              eff: dyn.effectiveMm,
              margin: dyn.marginMm,
            })
          : pick(
              `⚠ 产生 −${dyn.cornerSagMm}mm 拐角内切，实测 ${dyn.effectiveMm}mm 仍高于 ${safeMm}mm 安全线（+${dyn.marginMm}mm）`,
              `⚠ −${dyn.cornerSagMm}mm corner sag leaves ${dyn.effectiveMm}mm effective (>=${safeMm}mm safe, +${dyn.marginMm}mm)`
            );
    } else {
      stripTone = 'is-ok';
      coupledMsg.textContent =
        !hasExplicitDivider || dividerHeightMm === 50
          ? t('coupledOkZeroLag', {
              via: dyn.viaMm,
              margin: dyn.marginMm,
            })
          : pick(
              `✓ 低速无拐角内切下垂（实测与计划 ${dyn.viaMm}mm 一致，高于 ${safeMm}mm 安全线 +${dyn.marginMm}mm）`,
              `✓ Zero corner sag (matches planned ${dyn.viaMm}mm, +${dyn.marginMm}mm above ${safeMm}mm limit)`
            );
    }
    setTone(coupledStrip, stripTone);
    coupledLegend.hidden = dyn.cornerSagMm < 3;

    const pct = clamp(((z - VIA_Z_MIN) / (VIA_Z_MAX - VIA_Z_MIN)) * 100, 0, 100);
    thumb.style.left = `${pct.toFixed(1)}%`;

    if (dyn.cornerSagMm >= 3) {
      const effPct = clamp(((dyn.effectiveZ - VIA_Z_MIN) / (VIA_Z_MAX - VIA_Z_MIN)) * 100, 0, 100);
      const widthPct = Math.max(0, pct - effPct);
      lagSpan.hidden = widthPct <= 0.1;
      lagSpan.style.left = `${effPct.toFixed(1)}%`;
      lagSpan.style.width = `${widthPct.toFixed(1)}%`;
      setTone(lagSpan, dyn.dynamicSafe ? 'is-warn' : 'is-danger');
    } else {
      lagSpan.hidden = true;
    }

    for (const { spec, btn } of presetBtns) {
      const active = Math.abs(z - spec.value) < 0.003;
      btn.classList.toggle('is-active', active);
      btn.setAttribute('aria-pressed', String(active));
    }

    coupled?.onViaZLive?.(z);
  };

  if (coupled) coupled.syncViaZ = () => paint(coupled.z);
  paint(initialZ);

  input.addEventListener('input', () => {
    if (o.disabled) return;
    const v = Number(input.value);
    paint(v);
    o.onChange({ viaPointZ: v }, false);
  });
  input.addEventListener('change', () => {
    if (o.disabled) return;
    const v = Number(input.value);
    paint(v);
    o.onChange({ viaPointZ: v }, true);
  });

  return card;
}

/* ------------------------------------------------------------- Slot 03: ICT Dwell */

const DWELL_PRESETS: Array<{ value: number; testid: string; label: StringKey }> = [
  { value: 0.1, testid: 'dwell-preset-0.1', label: 'dwellPresetShort' },
  { value: 1.5, testid: 'dwell-preset-1.5', label: 'dwellPresetValid' },
  { value: 2.2, testid: 'dwell-preset-2.2', label: 'dwellPresetExt' },
];

function dwellCard(o: ControlsOptions): HTMLElement {
  const initialD = o.config.dwellS ?? DWELL_FALLBACK;
  const readout = el('output', { class: 'ctl-value mono' });
  const status = el('div', { class: 'ctl-status' });
  const fill = el('span', { class: 'dwell-fill' });
  const thresholdPct = ((DWELL_VALID_S / DWELL_MAX) * 100).toFixed(1);

  const timeline = el('div', { class: 'dwell-timeline' }, [
    el('div', { class: 'dwell-segs' }, [
      el('span', { class: 'dwell-seg-lbl' }, [t('dwellSegLock')]),
      el('span', { class: 'dwell-seg-lbl' }, [t('dwellSegTest')]),
      el('span', { class: 'dwell-seg-lbl' }, [t('dwellSegLatch')]),
    ]),
    el('div', { class: 'dwell-track' }, [
      fill,
      el('span', { class: 'dwell-threshold', style: `left: ${thresholdPct}%`, 'aria-hidden': 'true' }),
    ]),
    el('div', { class: 'dwell-ticks mono' }, [
      el('span', {}, ['0.1s']),
      el('span', { class: 'dwell-tick-valid', style: `left: ${thresholdPct}%` }, ['1.2s']),
      el('span', {}, ['2.5s']),
    ]),
  ]);

  const input = el('input', {
    type: 'range',
    class: 'range',
    'data-testid': 'dwell-slider',
    min: String(DWELL_MIN),
    max: String(DWELL_MAX),
    step: String(DWELL_STEP),
    value: String(initialD),
    'aria-label': t('dwellTitle'),
  });
  input.disabled = o.disabled;

  const presetBtns = DWELL_PRESETS.map((p) => {
    const btn = el('button', {
      type: 'button',
      class: 'preset-btn',
      'data-testid': p.testid,
      'aria-pressed': 'false',
    }, [t(p.label)]);
    btn.disabled = o.disabled;
    btn.addEventListener('click', () => {
      if (o.disabled) return;
      input.value = String(p.value);
      paint(p.value);
      o.onChange({ dwellS: p.value }, true);
    });
    return { spec: p, btn };
  });

  const card = el('div', { class: 'ctl-card ctl-dwell' }, [
    el('div', { class: 'ctl-card-head' }, [
      el('span', { class: 'ctl-card-title' }, [t('dwellTitle')]),
      readout,
    ]),
    el('p', { class: 'ctl-card-sub' }, [t('dwellSub')]),
    status,
    timeline,
    el('div', { class: 'preset-row' }, presetBtns.map((p) => p.btn)),
    input,
  ]);

  const paint = (d: number) => {
    readout.textContent = `${fmt(d, 1)} s`;
    const ok = d >= DWELL_VALID_S - 1e-6;
    const tone = ok ? 'is-ok' : 'is-danger';
    setTone(card, tone);
    setTone(status, tone);
    setTone(fill, tone);
    status.textContent = t(ok ? 'dwellStatusOk' : 'dwellStatusShort');

    const scale = clamp(d / DWELL_MAX, 0.02, 1);
    fill.style.transform = `scaleX(${scale.toFixed(3)})`;

    for (const { spec, btn } of presetBtns) {
      const active = Math.abs(d - spec.value) < 0.05;
      btn.classList.toggle('is-active', active);
      btn.setAttribute('aria-pressed', String(active));
    }
  };

  paint(initialD);

  input.addEventListener('input', () => {
    if (o.disabled) return;
    const v = Number(input.value);
    paint(v);
    o.onChange({ dwellS: v }, false);
  });
  input.addEventListener('change', () => {
    if (o.disabled) return;
    const v = Number(input.value);
    paint(v);
    o.onChange({ dwellS: v }, true);
  });

  return card;
}

/* ------------------------------------------------------------- Slot 03: Speed & Servo Load */

const PACE_PRESETS: Array<{
  testid: string;
  scale: number;
  linear: number;
  label: StringKey;
  spec: StringKey;
  sub: StringKey;
  risk?: boolean;
}> = [
  { testid: 'pace-preset-safe', scale: 0.3, linear: 0.04, label: 'paceSafeLabel', spec: 'paceSafeSpec', sub: 'paceSafeSub' },
  { testid: 'pace-preset-std', scale: 0.45, linear: 0.06, label: 'paceStdLabel', spec: 'paceStdSpec', sub: 'paceStdSub' },
  { testid: 'pace-preset-fast', scale: 0.9, linear: 0.14, label: 'paceFastLabel', spec: 'paceFastSpec', sub: 'paceFastSub', risk: true },
];

function speedCard(o: ControlsOptions, coupled?: MotionCoupledState): HTMLElement {
  let scale = coupled?.scale ?? o.config.speedScale ?? SCALE_FALLBACK;
  let linear = coupled?.linear ?? o.config.linearSpeedMps ?? LINEAR_FALLBACK;

  const status = el('div', { class: 'ctl-status' });
  const effOut = el('output', { class: 'ctl-value mono', 'data-testid': 'effective-tcp-speed' });
  const scaleOut = el('output', { class: 'ctl-value mono' });
  const linearOut = el('output', { class: 'ctl-value mono' });
  const fineSummaryNum = el('span', { class: 'ctl-subfold-val mono' });

  const scaleInput = el('input', {
    type: 'range',
    class: 'range',
    'data-testid': 'speed-scale-slider',
    min: String(SCALE_MIN),
    max: String(SCALE_MAX),
    step: String(SCALE_STEP),
    value: String(scale),
    'aria-label': t('speedScale'),
  });
  scaleInput.disabled = o.disabled;

  const linearInput = el('input', {
    type: 'range',
    class: 'range',
    'data-testid': 'linear-speed-slider',
    min: String(LINEAR_MIN),
    max: String(LINEAR_MAX),
    step: String(LINEAR_STEP),
    value: String(linear),
    'aria-label': t('linearSpeed'),
  });
  linearInput.disabled = o.disabled;

  const paceBtns = PACE_PRESETS.map((p) => {
    const btn = el('button', {
      type: 'button',
      class: `pace-btn ${p.risk ? 'is-risk' : ''}`,
      'data-testid': p.testid,
      'aria-pressed': 'false',
    }, [
      el('span', { class: 'pace-name' }, [t(p.label)]),
      el('span', { class: 'pace-spec mono' }, [t(p.spec)]),
      el('span', { class: 'pace-sub' }, [t(p.sub)]),
    ]);
    btn.disabled = o.disabled;
    btn.addEventListener('click', () => {
      if (o.disabled) return;
      scale = p.scale;
      linear = p.linear;
      scaleInput.value = String(scale);
      linearInput.value = String(linear);
      paint();
      o.onChange({ speedScale: scale, linearSpeedMps: linear }, true);
    });
    return { spec: p, btn };
  });

  const readoutStrip = el('div', { class: 'ctl-readout' }, [
    el('div', { class: 'ctl-head' }, [
      el('span', { class: 'ctl-label' }, [t('effectiveTcpSpeed')]),
      effOut,
    ]),
    el('div', { class: 'ctl-tip' }, [t('effectiveTcpSpeedTip')]),
  ]);

  const fineTuneFold = el('details', { class: 'ctl-subfold' }, [
    el('summary', { class: 'ctl-subfold-sum' }, [
      el('span', { class: 'ctl-subfold-title' }, [t('speedFineTune')]),
      fineSummaryNum,
    ]),
    el('div', { class: 'ctl-subfold-body' }, [
      el('div', { class: 'ctl' }, [
        el('div', { class: 'ctl-head' }, [el('label', { class: 'ctl-label' }, [t('speedScale')]), scaleOut]),
        scaleInput,
        el('div', { class: 'ctl-tip' }, [t('speedScaleTip')]),
      ]),
      el('div', { class: 'ctl' }, [
        el('div', { class: 'ctl-head' }, [el('label', { class: 'ctl-label' }, [t('linearSpeed')]), linearOut]),
        linearInput,
        el('div', { class: 'ctl-tip' }, [t('linearSpeedTip')]),
      ]),
    ]),
  ]);

  const card = el('div', { class: 'ctl-card ctl-speed' }, [
    el('div', { class: 'ctl-card-head' }, [
      el('span', { class: 'ctl-card-title' }, [t('speedTitle')]),
      status,
    ]),
    el('div', { class: 'pace-grid' }, paceBtns.map((p) => p.btn)),
    readoutStrip,
    fineTuneFold,
  ]);

  const paint = () => {
    const eff = computeEffectiveLinearSpeedMps(linear, scale);
    const mmPerSec = Math.round(eff * 1000);
    effOut.textContent = `${mmPerSec} mm/s · ${eff.toFixed(3)} m/s`;
    scaleOut.textContent = `${fmt(scale, 2)} ×`;
    linearOut.textContent = `${fmt(linear, 2)} m/s`;
    fineSummaryNum.textContent = `${fmt(scale, 2)}× · ${fmt(linear, 2)} m/s`;

    if (coupled) {
      coupled.scale = scale;
      coupled.linear = linear;
    }

    const wallTopM =
      o.config.sandboxScene?.dividerHeightMm !== undefined
        ? o.config.sandboxScene.dividerHeightMm / 1000
        : undefined;
    const dyn = o.controls.viaPointZ
      ? computeDynamicClearance(
          coupled ? coupled.z : (o.config.viaPointZ ?? VIA_Z_FALLBACK),
          scale,
          linear,
          wallTopM
        )
      : null;
    const warn = scale > 0.5 + 1e-6;
    const tone: 'is-danger' | 'is-warn' | 'is-ok' =
      dyn?.lagInducedClip ? 'is-danger' : warn ? 'is-warn' : 'is-ok';
    setTone(card, tone);
    setTone(status, tone);
    status.textContent = t(warn ? 'speedStatusWarn' : 'speedStatusOk');

    for (const { spec, btn } of paceBtns) {
      const active = Math.abs(scale - spec.scale) < 0.025 && Math.abs(linear - spec.linear) < 0.006;
      btn.classList.toggle('is-active', active);
      btn.setAttribute('aria-pressed', String(active));
    }

    coupled?.syncViaZ?.();
    coupled?.onSpeedLive?.(scale, linear);
  };

  paint();

  scaleInput.addEventListener('input', () => {
    if (o.disabled) return;
    scale = Number(scaleInput.value);
    paint();
    o.onChange({ speedScale: scale }, false);
  });
  scaleInput.addEventListener('change', () => {
    if (o.disabled) return;
    scale = Number(scaleInput.value);
    paint();
    o.onChange({ speedScale: scale }, true);
  });

  linearInput.addEventListener('input', () => {
    if (o.disabled) return;
    linear = Number(linearInput.value);
    paint();
    o.onChange({ linearSpeedMps: linear }, false);
  });
  linearInput.addEventListener('change', () => {
    if (o.disabled) return;
    linear = Number(linearInput.value);
    paint();
    o.onChange({ linearSpeedMps: linear }, true);
  });

  return card;
}

/* ------------------------------------------------------------- Slot 04: Consequence Cards */

interface LogicCardSpec {
  key: 'keepoutActive' | 'collisionGuard' | 'ngSorting' | 'policyEnabled';
  testid: string;
  label: StringKey;
  tag: StringKey;
  onEffect: StringKey;
  offEffect: StringKey;
  patchFor?: (config: JobRunConfig, on: boolean) => Partial<JobRunConfig>;
}

const LOGIC_CARDS: Record<'keepout' | 'collisionGuard' | 'ngSorting' | 'policy', LogicCardSpec> = {
  keepout: {
    key: 'keepoutActive',
    testid: 'keepout-toggle',
    label: 'keepoutCardLabel',
    tag: 'keepoutCardTag',
    onEffect: 'keepoutOnEffect',
    offEffect: 'keepoutOffEffect',
  },
  collisionGuard: {
    key: 'collisionGuard',
    testid: 'collision-guard-toggle',
    label: 'guardCardLabel',
    tag: 'guardCardTag',
    onEffect: 'guardOnEffect',
    offEffect: 'guardOffEffect',
  },
  ngSorting: {
    key: 'ngSorting',
    testid: 'ng-sorting-toggle',
    label: 'ngCardLabel',
    tag: 'ngCardTag',
    onEffect: 'ngOnEffect',
    offEffect: 'ngOffEffect',
  },
  policy: {
    key: 'policyEnabled',
    testid: 'policy-toggle',
    label: 'policyCardLabel',
    tag: 'policyCardTag',
    onEffect: 'policyOnEffect',
    offEffect: 'policyOffEffect',
    patchFor: (cfg, on) => servoPatch(cfg, on),
  },
};

function logicCard(spec: LogicCardSpec, o: ControlsOptions): HTMLElement {
  let on = Boolean(o.config[spec.key]);
  const switchText = el('span', { class: 'switch-text' });
  const btn = el('button', {
    type: 'button',
    class: `switch ${on ? 'is-on' : ''}`,
    role: 'switch',
    'aria-checked': String(on),
    'data-testid': spec.testid,
    'aria-label': t(spec.label),
  }, [el('span', { class: 'switch-knob' }), switchText]);
  btn.disabled = o.disabled;

  const effect = el('div', { class: 'logic-effect' });
  const card = el('div', { class: 'logic-card' }, [
    el('div', { class: 'logic-head' }, [
      el('div', { class: 'logic-title-wrap' }, [
        el('span', { class: 'logic-label' }, [t(spec.label)]),
        el('span', { class: 'logic-tag' }, [t(spec.tag)]),
      ]),
      btn,
    ]),
    effect,
  ]);

  const paint = (state: boolean) => {
    card.classList.toggle('is-on', state);
    card.classList.toggle('is-off', !state);
    btn.classList.toggle('is-on', state);
    btn.setAttribute('aria-checked', String(state));
    switchText.textContent = state ? t('on') : t('off');
    effect.classList.toggle('is-on', state);
    effect.classList.toggle('is-off', !state);
    effect.textContent = t(state ? spec.onEffect : spec.offEffect);
  };

  paint(on);

  btn.addEventListener('click', () => {
    if (o.disabled) return;
    on = !on;
    paint(on);
    const patch = spec.patchFor ? spec.patchFor(o.config, on) : { [spec.key]: on };
    o.onChange(patch, true);
  });

  return card;
}

/* ------------------------------------------------------------- Slot 01: Tools */

export function resolveToolDisplayLabel(id: string, manifest?: Record<string, any> | null): string {
  const key = Object.prototype.hasOwnProperty.call(TOOL_LABEL_KEYS, id)
    ? TOOL_LABEL_KEYS[id]
    : undefined;
  if (key) return t(key);
  if (manifest && typeof manifest.name === 'string' && manifest.name.trim().length > 0) {
    return manifest.name.trim();
  }
  return id;
}

/** Validate and filter compatible `tool_packs` from a loaded bundle for dynamic tool selection. */
export function resolveCompatibleBundleTools(
  bundle?: BundleFile | null,
  robotOverride?: RobotId
): Array<{ id: string; label: string }> {
  const packs = bundle?.tool_packs;
  if (!packs || typeof packs !== 'object' || Array.isArray(packs)) return [];

  const targetRobot = normalizeRobotIdForToolDigest(robotOverride ?? bundle?.robot ?? 'b601dm');
  const baseline = getImmutableRobotToolBaseline(targetRobot);
  const out: Array<{ id: string; label: string }> = [];

  for (const [rawId, pack] of Object.entries(packs)) {
    let cleanId: string;
    try {
      cleanId = validatePackId(rawId, 'tool_id');
    } catch {
      continue;
    }
    if (!pack || typeof pack !== 'object' || Array.isArray(pack)) continue;

    const manifest =
      pack.tool_manifest && typeof pack.tool_manifest === 'object' && !Array.isArray(pack.tool_manifest)
        ? (pack.tool_manifest as Record<string, any>)
        : null;

    const toolXml = typeof pack.tool_xml === 'string' && pack.tool_xml.trim().length > 0 ? pack.tool_xml : null;
    if (cleanId === 'default') {
      try {
        validateReservedDefaultTool({
          manifest,
          toolXml,
          toolPreset: typeof pack.tool_preset === 'string' ? pack.tool_preset : null,
        });
      } catch {
        continue;
      }
    } else {
      const hasPreset = typeof pack.tool_preset === 'string' && pack.tool_preset.trim().length > 0;
      if (!toolXml && !hasPreset) continue;
      if (!manifest) continue;
    }

    if (manifest) {
      if (typeof manifest.id === 'string' && manifest.id.trim().length > 0 && manifest.id.trim() !== cleanId) {
        continue;
      }
      try {
        validateManifestCollectionTypes(manifest);
        validateToolRobots(manifest.robots, targetRobot, cleanId);
        const kind = validateToolKind(manifest.kind);
        validateToolAttachBody(manifest.attach_body);
        if (cleanId !== 'default' && targetRobot === 'b601rs' && kind === 'gripper') {
          continue;
        }
        const effectiveTcp = resolveEffectiveToolTcpOffset(manifest, toolXml, cleanId);
        if (cleanId === 'default') {
          if (kind !== 'gripper') continue;
          if (effectiveTcp[0] !== 0 || effectiveTcp[1] !== 0 || effectiveTcp[2] !== 0) continue;
        }
        if (manifest.armd !== undefined && manifest.armd !== null) {
          validateArmdOverlay(manifest.armd, {
            tcpOffset: effectiveTcp,
            closedRad: kind === 'gripper' ? (baseline?.gripper_policy.closed_rad ?? null) : null,
            openRad: kind === 'gripper' ? (baseline?.gripper_policy.open_rad ?? null) : null,
            kind,
            baseGripperPolicy: kind === 'gripper' ? (baseline?.gripper_policy ?? null) : null,
            robotId: targetRobot,
            gripperLimits: baseline?.gripper_limits ?? null,
          });
        }
        if (manifest.config_digest !== undefined && manifest.config_digest !== null) {
          if (
            typeof manifest.config_digest !== 'string' ||
            !TOOL_CONFIG_DIGEST_RE.test(manifest.config_digest.trim())
          ) {
            continue;
          }
          const manifestForDigest =
            typeof manifest.id === 'string' && manifest.id.trim().length > 0
              ? manifest
              : { ...manifest, id: cleanId };
          const computed = computeToolConfigDigestSync(manifestForDigest, targetRobot, null, { toolXml });
          if (manifest.config_digest.trim().toLowerCase() !== computed.toLowerCase()) {
            continue;
          }
        }
      } catch {
        continue;
      }
    }

    out.push({ id: cleanId, label: resolveToolDisplayLabel(cleanId, manifest) });
  }

  out.sort((a, b) => {
    if (a.id === 'default') return -1;
    if (b.id === 'default') return 1;
    return 0;
  });
  return out;
}

function toolPanel(o: ControlsOptions): HTMLElement[] {
  const hasExplicitToolPacksKey = Boolean(
    o.bundle && Object.prototype.hasOwnProperty.call(o.bundle, 'tool_packs')
  );
  const hasDeclaredToolPacks = Boolean(
    o.bundle?.tool_packs &&
      typeof o.bundle.tool_packs === 'object' &&
      !Array.isArray(o.bundle.tool_packs)
  );
  const hasInvalidToolPacks = hasExplicitToolPacksKey && !hasDeclaredToolPacks;
  const bundleTools = hasDeclaredToolPacks
    ? resolveCompatibleBundleTools(o.bundle, o.config.robot)
    : [];

  if (hasInvalidToolPacks || (hasDeclaredToolPacks && bundleTools.length === 0)) {
    return [
      el('div', { class: 'ctl' }, [
        el('span', { class: 'ctl-label' }, [t('tool')]),
        el(
          'div',
          {
            class: 'pill-row',
            'data-testid': 'tool-packs-empty-error',
            role: 'status',
          },
          [el('span', { class: 'ctl-status is-danger' }, [t('toolUnavailable')])]
        ),
      ]),
    ];
  }

  const items: Array<{ id: string; labelText: string; available: boolean }> =
    hasDeclaredToolPacks
      ? bundleTools.map((entry) => ({
          id: entry.id,
          labelText: entry.label,
          available: o.availableTools.includes(entry.id),
        }))
      : (() => {
          const base = TOOLS.map(({ id, label }) => ({
            id,
            labelText: t(label),
            available: o.availableTools.includes(id),
          }));
          const knownIds = new Set(TOOLS.map((item) => item.id));
          for (const extraId of o.availableTools) {
            if (knownIds.has(extraId)) continue;
            knownIds.add(extraId);
            base.push({
              id: extraId,
              labelText: resolveToolDisplayLabel(extraId, null),
              available: true,
            });
          }
          return base;
        })();

  const toolPills = items.map(({ id, labelText, available }) => {
    const active = o.config.toolId === id;
    const tipKey = Object.prototype.hasOwnProperty.call(TOOL_TIP_KEYS, id)
      ? TOOL_TIP_KEYS[id]
      : undefined;
    const children: Array<HTMLElement> = [el('span', { class: 'tool-card-name' }, [labelText])];
    if (tipKey) {
      children.push(el('span', { class: 'tool-card-tip' }, [t(tipKey)]));
    }
    const b = el('button', {
      type: 'button',
      class: `tool-card pill ${active ? 'is-active' : ''}`,
      'data-testid': `tool-select-${id}`,
      'aria-pressed': String(active),
      title: available ? labelText : t('toolUnavailable'),
    }, children);
    b.disabled = o.disabled || !available;
    b.addEventListener('click', () => {
      if (o.disabled || !available || active) return;
      o.onChange({ toolId: id }, true);
    });
    return b;
  });
  return [
    el('div', { class: 'ctl' }, [
      el('div', { class: 'tool-cards' }, toolPills),
    ]),
  ];
}

/* ------------------------------------------------------------- ACT Policy Panels (L7/L8) */

function buildActParadigmPanel(o: ControlsOptions): HTMLElement[] {
  const isDual = o.sceneId === 'level9_dual_cable' || o.sceneId === 'template_dual_cable';
  const actOn = o.config.policyEnabled !== false && o.config.visionPreset === 'closed_loop';

  const makeCard = (
    testid: string,
    active: boolean,
    title: string,
    desc: string,
    memLabel: string,
    onClick: () => void
  ) => {
    const b = el(
      'button',
      {
        type: 'button',
        class: `logic-card ${active ? 'is-on' : ''}`,
        'data-testid': testid,
        'aria-pressed': String(active),
        style:
          `display:flex; flex-direction:column; gap:5px; text-align:left; padding:10px 11px; border-radius:10px; cursor:pointer; ` +
          (active
            ? 'background:rgba(36, 174, 134, 0.14); border:1px solid rgba(56, 211, 159, 0.65); color:#eaf6f0;'
            : 'background:rgba(255, 255, 255, 0.03); border:1px solid rgba(255, 255, 255, 0.10); color:rgba(226, 232, 240, 0.85);'),
      },
      [
        el('div', { style: 'font-size:12.5px; font-weight:600; line-height:1.3;' }, [title]),
        el('div', { style: 'font-size:11px; line-height:1.45; opacity:0.82;' }, [desc]),
        el('div', { class: 'mono', style: `font-size:11px; margin-top:auto; padding-top:4px; color:${active ? '#5be8b5' : 'rgba(148,163,184,0.85)'};` }, [memLabel]),
      ]
    );
    b.disabled = o.disabled;
    b.addEventListener('click', onClick);
    return b;
  };

  const blindCard = makeCard(
    'act-mode-blind',
    !actOn,
    pick('传统规则点位（盲抓对照）', 'Rigid Waypoints (Baseline)'),
    pick(
      isDual
        ? '固定点位无法感知自由下垂的柔性线束形变与空中重力偏摆，对插必然偏移。'
        : '固定点位无法感知随机偏航的双曲面波浪企口，直接下压会错位卡滞。',
      isDual
        ? 'Fixed waypoints cannot track dangling flexible harness sag or mid-air deflection.'
        : 'Fixed waypoints cannot align randomized double-curved wave-seam shells.'
    ),
    '29.5 MB',
    () =>
      o.onChange(
        {
          visionPreset: 'blind',
          visionPipeline: presetToPipeline('blind'),
          policyEnabled: false,
        },
        true
      )
  );

  const actCard = makeCard(
    'act-mode-policy',
    actOn,
    pick(
      isDual ? 'ACT-lite 端到端策略（双臂 14-DOF）' : 'ACT-lite 端到端策略（单臂 7-DOF）',
      isDual ? 'ACT-lite End-to-End Policy (14-DOF)' : 'ACT-lite End-to-End Policy (7-DOF)'
    ),
    pick(
      isDual
        ? '双 48° 腕部 reCamera 共享 MobileNetV3 INT8 视觉编码 → 24 步双臂联合动作块，实时空中闭环盲插。'
        : '腕部 reCamera 驱动 MobileNetV3 INT8 编码 → 24 步平滑动作块，连续完成入座、对扣与压紧。',
      isDual
        ? 'Dual 48° wrist reCameras share a MobileNetV3 INT8 encoder -> 24-step 14-DOF action chunks for mid-air mating.'
        : 'Wrist reCamera drives MobileNetV3 INT8 -> 24-step smooth action chunks through seat, mate & press.'
    ),
    isDual ? '38.4 MB' : '36.8 MB',
    () =>
      o.onChange(
        {
          visionPreset: 'closed_loop',
          visionPipeline: presetToPipeline('closed_loop'),
          policyEnabled: true,
        },
        true
      )
  );

  const encMb = actOn ? (isDual ? 4.9 : 3.3) : 0;
  const rmlpMb = actOn ? 4.0 : 0;
  const totalMb = 21.5 + 8.0 + encMb + rmlpMb;
  const pct = (mb: number) => `${Math.min(100, (mb / 62.9) * 100).toFixed(1)}%`;

  const ionBar = el('div', { class: 'ion-card', 'data-testid': 'act-ion-budget' }, [
    el('div', { class: 'ion-head' }, [
      el('span', { class: 'ion-title' }, [pick('SG2002 1 TOPS 端侧部署内存', 'SG2002 1 TOPS Edge Memory')]),
      el('span', { class: 'ion-val mono' }, [`${totalMb.toFixed(1)} / 62.9 MB`]),
    ]),
    el('div', { class: 'ion-track' }, [
      el('div', { class: 'ion-seg ion-base', style: `width:${pct(21.5)}` }),
      el('div', { class: 'ion-seg ion-guard', style: `width:${pct(8.0)}` }),
      ...(encMb > 0 ? [el('div', { class: 'ion-seg ion-det', style: `width:${pct(encMb)}` })] : []),
      ...(rmlpMb > 0 ? [el('div', { class: 'ion-seg ion-pol', style: `width:${pct(rmlpMb)}` })] : []),
    ]),
    el('div', { class: 'ion-legend mono' }, [
      pick(
        actOn
          ? `基础运行时 21.5 · armd 护栏 8.0 · 视觉编码 INT8 ${encMb.toFixed(1)} · RMLP 动作块头 ${rmlpMb.toFixed(1)}（剩余 ${(62.9 - totalMb).toFixed(1)} MB）`
          : `基础运行时 21.5 · armd 护栏 8.0 · 未启用策略（剩余 ${(62.9 - totalMb).toFixed(1)} MB）`,
        actOn
          ? `Base 21.5 · armd Guard 8.0 · Vision INT8 ${encMb.toFixed(1)} · RMLP Head ${rmlpMb.toFixed(1)} (${(62.9 - totalMb).toFixed(1)} MB free)`
          : `Base 21.5 · armd Guard 8.0 · Policy off (${(62.9 - totalMb).toFixed(1)} MB free)`
      ),
    ]),
  ]);

  const pipelineFold = el('details', { class: 'ctl-fold', 'data-testid': 'act-pipeline-fold' }, [
    el('summary', { class: 'ctl-fold-sum' }, [
      el('span', { class: 'ctl-fold-label' }, [
        pick('ACT 端到端数据流透视（无手工过渡点）', 'ACT End-to-End Pipeline (No Hand-Coded Waypoints)'),
      ]),
    ]),
    el('div', { class: 'ctl-fold-body' }, [
      el('p', { class: 'ctl-hint mono', style: 'margin:0; line-height:1.6;' }, [
        pick(
          isDual
            ? '双腕部 reCamera (224×224 ×2) → 共享 MobileNetV3-Small INT8 + SpatialSoftmax (256-d) → 拼接 14-DOF 关节状态 → RMLP 动作块头 (24×14) → 指数时序集成 → armd 底层防碰撞护栏 → 14 轴伺服。'
            : '腕部 reCamera (224×224) → MobileNetV3-Small INT8 + SpatialSoftmax (128-d) → 拼接 7-DOF 关节状态 → RMLP 动作块头 (24×7) → 指数时序集成 → armd 底层防碰撞护栏 → 7 轴伺服。',
          isDual
            ? 'Dual Wrist reCamera (224x224 x2) -> Shared MobileNetV3 INT8 + SpatialSoftmax (256-d) + 14-DOF state -> RMLP Head (24x14) -> Temporal Ensemble -> armd Guard -> 14-DOF Servos.'
            : 'Wrist reCamera (224x224) -> MobileNetV3 INT8 + SpatialSoftmax (128-d) + 7-DOF state -> RMLP Head (24x7) -> Temporal Ensemble -> armd Guard -> 7-DOF Servos.'
        ),
      ]),
    ]),
  ]);

  return [
    el('div', { class: 'ctl' }, [
      el('div', { style: 'display:grid; grid-template-columns:1fr 1fr; gap:8px; margin-bottom:10px;' }, [blindCard, actCard]),
      ionBar,
      pipelineFold,
    ]),
  ];
}

function buildActParamsPanel(o: ControlsOptions): HTMLElement[] {
  const curReplan = Math.max(1, Math.round(o.config.actReplanEvery ?? 4));
  const curK = o.config.actEnsembleK ?? 0.01;

  const replanOpts: { v: number; zh: string; en: string }[] = [
    { v: 2, zh: '2 步 · 高灵敏', en: '2 steps · High Freq' },
    { v: 4, zh: '4 步 · 推荐平衡', en: '4 steps · Balanced' },
    { v: 8, zh: '8 步 · 低算力', en: '8 steps · Low CPU' },
  ];
  const kOpts: { v: number; zh: string; en: string }[] = [
    { v: 0.01, zh: '0.01 · 柔和平均', en: '0.01 · Smooth' },
    { v: 0.05, zh: '0.05 · 均衡响应', en: '0.05 · Balanced' },
    { v: 0.15, zh: '0.15 · 快速跟踪', en: '0.15 · Fast' },
  ];

  const makeSegRow = (
    testidPrefix: string,
    opts: { v: number; zh: string; en: string }[],
    current: number,
    onPick: (v: number) => void
  ) =>
    el(
      'div',
      { style: 'display:grid; grid-template-columns:repeat(3,1fr); gap:6px; margin-top:6px;' },
      opts.map((opt) => {
        const active = Math.abs(current - opt.v) < 1e-4;
        const b = el(
          'button',
          {
            type: 'button',
            class: `glass-btn ${active ? 'btn-primary' : ''}`,
            'data-testid': `${testidPrefix}-${opt.v}`,
            'aria-pressed': String(active),
            style: 'font-size:11.5px; padding:6px 8px; justify-content:center;',
          },
          [pick(opt.zh, opt.en)]
        );
        b.disabled = o.disabled;
        b.addEventListener('click', () => onPick(opt.v));
        return b;
      })
    );

  return [
    el('div', { class: 'ctl', 'data-testid': 'act-replan-card' }, [
      el('div', { class: 'ctl-head' }, [
        el('span', { class: 'ctl-label' }, [pick('重规划步长 (replan_every)', 'Replan Stride (replan_every)')]),
        el('span', { class: 'ctl-val mono' }, [pick(`${curReplan} 步 (${(curReplan * 0.05).toFixed(2)} s)`, `${curReplan} steps (${(curReplan * 0.05).toFixed(2)} s)`)]),
      ]),
      el('p', { class: 'ctl-hint' }, [
        pick(
          '每执行多少步重新抓取腕部画面跑一次 ONNX 推理。步长越小视觉纠偏越快，步长越大端侧算力占用越低。',
          'How many 20 Hz control steps before capturing a fresh wrist frame and running ONNX inference.'
        ),
      ]),
      makeSegRow('act-replan', replanOpts, curReplan, (v) => o.onChange({ actReplanEvery: v }, true)),
    ]),
    el('div', { class: 'ctl', 'data-testid': 'act-ensemble-card' }, [
      el('div', { class: 'ctl-head' }, [
        el('span', { class: 'ctl-label' }, [pick('时序集成平滑系数 (temporal_ensemble_k)', 'Temporal Ensemble Decay (k)')]),
        el('span', { class: 'ctl-val mono' }, [`k = ${curK}`]),
      ]),
      el('p', { class: 'ctl-hint' }, [
        pick(
          '对重叠预测的 24 步动作块做指数加权平均：k 越小轨迹越柔顺，k 越大越贴近最新一帧推理。',
          'Exponential weight decay across overlapping 24-step chunks: lower k is smoother, higher k reacts faster.'
        ),
      ]),
      makeSegRow('act-ensemble', kOpts, curK, (v) => o.onChange({ actEnsembleK: v }, true)),
    ]),
    el('div', { class: 'ctl' }, [
      el('p', { class: 'ctl-hint mono', style: 'margin:0; opacity:0.85;' }, [
        pick(
          '控制周期 20 Hz · 动作块 24 步 (1.20 s) · 浏览器实时 ONNX Runtime (WASM)',
          'Control 20 Hz · Chunk 24 steps (1.20 s) · Live Browser ONNX Runtime (WASM)'
        ),
      ]),
    ]),
  ];
}

function buildActGuardPanel(o: ControlsOptions): HTMLElement[] {
  const isDual = o.sceneId === 'level9_dual_cable' || o.sceneId === 'template_dual_cable';
  const nodes: HTMLElement[] = [
    el('div', { class: 'ctl', 'data-testid': 'act-guard-arch' }, [
      el('div', { class: 'ctl-head' }, [
        el('span', { class: 'ctl-label' }, [pick('分层安全架构：策略层 × 底层固件', 'Layered Safety: Policy × Firmware')]),
        el('span', { class: 'ctl-val mono' }, ['armd']),
      ]),
      el('p', { class: 'ctl-hint', style: 'margin:4px 0 0;' }, [
        pick(
          isDual
            ? '上层 ACT-lite 输出 14 轴柔顺动作块，底层 armd 固件独立兜底双臂互撞检测、关节限位与力矩急停，无需手工编写传统规则分支。'
            : '上层 ACT-lite 输出 7 轴端到端动作块，底层 armd 固件独立兜底接触防撞、关节限位与电子围栏，无需手工编写传统规则分支。',
          isDual
            ? 'ACT-lite outputs 14-DOF compliant chunks while armd firmware independently enforces inter-arm collision, joint limits, and torque guards.'
            : 'ACT-lite outputs 7-DOF end-to-end chunks while armd firmware independently enforces collision, joint limits, and keep-out bounds.'
        ),
      ]),
    ]),
  ];
  const makeGuardToggle = (
    testid: string,
    title: string,
    tag: string,
    on: boolean,
    onDesc: string,
    offDesc: string,
    onToggle: (next: boolean) => void
  ) => {
    const btn = el(
      'button',
      {
        type: 'button',
        class: `toggle-pill ${on ? 'is-on' : ''}`,
        'data-testid': testid,
        'aria-pressed': String(on),
        style:
          `padding:4px 12px; border-radius:999px; font-size:11.5px; font-weight:600; cursor:pointer; border:1px solid ` +
          (on ? 'rgba(132,204,22,0.7); background:rgba(132,204,22,0.18); color:#d9f99d;' : 'rgba(255,255,255,0.16); background:rgba(255,255,255,0.05); color:#cbd5e1;'),
      },
      [on ? pick('● 开', '● ON') : pick('○ 关', '○ OFF')]
    );
    btn.disabled = o.disabled;
    btn.addEventListener('click', () => onToggle(!on));
    return el('div', { class: 'ctl', style: 'margin-top:8px;' }, [
      el('div', { class: 'ctl-head' }, [
        el('span', { class: 'ctl-label' }, [`${title} `, el('span', { class: 'mono', style: 'opacity:0.65; font-size:10.5px;' }, [tag])]),
        btn,
      ]),
      el('p', {
        class: 'ctl-hint',
        style:
          `margin:6px 0 0; padding:7px 9px; border-radius:8px; ` +
          (on
            ? 'background:rgba(34,197,94,0.10); border:1px solid rgba(34,197,94,0.32); color:#bbf7d0;'
            : 'background:rgba(239,68,68,0.10); border:1px solid rgba(239,68,68,0.32); color:#fecaca;'),
      }, [on ? onDesc : offDesc]),
    ]);
  };

  nodes.push(
    makeGuardToggle(
      'toggle-collision-guard',
      pick('底层碰撞保护', 'Collision Guard'),
      pick(isDual ? '双臂互撞 + 接触急停' : '固件力矩保护', isDual ? 'Inter-Arm + Torque' : 'Firmware Torque'),
      Boolean(o.config.collisionGuard),
      pick(
        isDual
          ? '✓ 已启用：armd 独立监测双臂连杆互撞与异常外力，触发即停机保持。'
          : '✓ 已启用：armd 独立监测关节接触力矩，发生非预期碰撞立即停机保持。',
        isDual
          ? '✓ Active: armd independently monitors inter-arm and unexpected contact torque.'
          : '✓ Active: armd independently monitors unexpected contact torque and halts.'
      ),
      pick(
        '× 已关闭：仅依赖 ACT 策略轨迹，异常接触或双臂越界时底层不主动急停。',
        '× Off: relying solely on ACT trajectory without firmware collision halt.'
      ),
      (next) => o.onChange({ collisionGuard: next }, true)
    ),
    makeGuardToggle(
      'toggle-keepout',
      pick('工作空间与电子围栏', 'Workspace & Keep-Out'),
      pick('关节限位 + 桌面边界', 'Joint + Table Bounds'),
      Boolean(o.config.keepoutActive),
      pick(
        '✓ 已启用：armd 强制拦截超出工作空间、桌面下方及舱壁禁区的动作指令。',
        '✓ Active: armd blocks commands outside workspace bounds, table plane, or bulkheads.'
      ),
      pick(
        '× 已关闭：放宽电子围栏约束，策略发散时存在碰触边界风险。',
        '× Off: workspace keep-out bounds relaxed.'
      ),
      (next) => o.onChange({ keepoutActive: next }, true)
    )
  );
  return nodes;
}

/* ------------------------------------------------------------- Slot Builder */

/** Controls of one loadout slot, filtered by the level's enabled controls. */
export function buildSlotControls(slot: LoadoutSlotId, o: ControlsOptions): HTMLElement {
  const c = o.controls;
  const nodes: HTMLElement[] = [];
  const isLevel4Focus = Boolean(o.isCampaign && o.sceneId === 'level4_inspection');
  const actMode = isActPolicyScene(o.sceneId);

  if (slot === 'tool') {
    if (c.toolSelector) nodes.push(...toolPanel(o));
  } else if (slot === 'vision') {
    if (actMode) {
      nodes.push(...buildActParadigmPanel(o));
    } else if (c.visionSelector || c.visionComposer) {
      nodes.push(...buildVisionPanel(o));
    }
  } else if (slot === 'motion') {
    if (actMode) {
      nodes.push(...buildActParamsPanel(o));
    } else {
      const coupled: MotionCoupledState = {
        z: o.config.viaPointZ ?? VIA_Z_FALLBACK,
        scale: o.config.speedScale ?? SCALE_FALLBACK,
        linear: o.config.linearSpeedMps ?? LINEAR_FALLBACK,
      };
      if (isLevel4Focus) {
        if (c.dwellSlider) nodes.push(dwellCard(o));
        if (c.viaPointZ || c.speedSliders) {
          const foldLabel = el('span', { class: 'ctl-fold-label' });
          const updateFoldLabel = () => {
            foldLabel.textContent = t('motionFoldTitle', {
              z: Math.round(coupled.z * 1000),
              scale: fmt(coupled.scale, 2),
            });
          };
          coupled.onViaZLive = () => updateFoldLabel();
          coupled.onSpeedLive = () => updateFoldLabel();
          updateFoldLabel();

          const secondary: HTMLElement[] = [];
          if (c.viaPointZ) secondary.push(viaZCard(o, coupled));
          if (c.speedSliders) secondary.push(speedCard(o, coupled));
          nodes.push(el('details', { class: 'ctl-fold', 'data-testid': 'motion-secondary-fold' }, [
            el('summary', { class: 'ctl-fold-sum' }, [foldLabel]),
            el('div', { class: 'ctl-fold-body' }, secondary),
          ]));
        }
      } else {
        if (c.viaPointZ) nodes.push(viaZCard(o, coupled));
        if (c.speedSliders) nodes.push(speedCard(o, coupled));
        if (c.dwellSlider) nodes.push(dwellCard(o));
      }
    }
  } else {
    if (actMode) {
      nodes.push(...buildActGuardPanel(o));
    } else if (isLevel4Focus) {
      if (c.ngSorting) nodes.push(logicCard(LOGIC_CARDS.ngSorting, o));
      const secondary: HTMLElement[] = [];
      if (c.keepoutToggle) secondary.push(logicCard(LOGIC_CARDS.keepout, o));
      if (c.collisionGuard) secondary.push(logicCard(LOGIC_CARDS.collisionGuard, o));
      if (c.policyToggle) secondary.push(logicCard(LOGIC_CARDS.policy, o));
      if (secondary.length > 0) {
        nodes.push(el('details', { class: 'ctl-fold', 'data-testid': 'safety-secondary-fold' }, [
          el('summary', { class: 'ctl-fold-sum' }, [el('span', { class: 'ctl-fold-label' }, [t('safetyFoldTitle')])]),
          el('div', { class: 'ctl-fold-body' }, secondary),
        ]));
      }
    } else {
      if (c.keepoutToggle) nodes.push(logicCard(LOGIC_CARDS.keepout, o));
      if (c.collisionGuard) nodes.push(logicCard(LOGIC_CARDS.collisionGuard, o));
      if (c.ngSorting) nodes.push(logicCard(LOGIC_CARDS.ngSorting, o));
      if (c.policyToggle) nodes.push(logicCard(LOGIC_CARDS.policy, o));
    }
  }

  if (nodes.length === 0) nodes.push(el('p', { class: 'ctl-tip slot-empty' }, [t('slotEmpty')]));
  return el('section', { class: `controls controls-${slot}` }, nodes);
}

/** Whether a slot has at least one control enabled for these level controls. */
export function slotHasControls(slot: LoadoutSlotId, c: LevelControls): boolean {
  if (slot === 'tool') return !!c.toolSelector;
  if (slot === 'vision') return !!(c.visionSelector || c.visionComposer);
  if (slot === 'motion') return !!(c.speedSliders || c.viaPointZ || c.dwellSlider);
  return !!(c.keepoutToggle || c.collisionGuard || c.ngSorting || c.policyToggle);
}
