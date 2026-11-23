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
import { computeDynamicClearance, computeEffectiveLinearSpeedMps } from '../engine/levels.ts';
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
};

export const TOOL_TIP_KEYS: Record<string, StringKey> = {
  default: 'toolDefaultTip',
  wide_cup_gripper: 'toolWideTip',
  suction: 'toolSuctionTip',
  screwdriver: 'toolScrewdriverTip',
  soft_finray_gripper: 'toolSoftFinrayTip',
};

export const TOOLS: Array<{ id: string; label: StringKey }> = [
  { id: 'default', label: 'toolDefault' },
  { id: 'wide_cup_gripper', label: 'toolWide' },
  { id: 'suction', label: 'toolSuction' },
  { id: 'screwdriver', label: 'toolScrewdriver' },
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
  const status = el('div', { class: 'ctl-status' });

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
  const coupledMsg = el('div', { class: 'coupled-msg' });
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
    status,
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
    setTone(status, tone);

    if (noDivider) {
      status.textContent =
        dyn.cornerSagMm >= 4
          ? pick(
              `⚠ 无中央隔板 · 拐角内切 −${dyn.cornerSagMm} mm（实测 ${dyn.effectiveMm} mm）`,
              `⚠ No divider · −${dyn.cornerSagMm} mm corner sag (effective ${dyn.effectiveMm} mm)`
            )
          : pick(
              `✓ 无中央隔板 · 实测净高 ${dyn.effectiveMm} mm`,
              `✓ No divider wall · ${dyn.effectiveMm} mm clearance`
            );
    } else if (!dyn.staticSafe) {
      status.textContent =
        !hasExplicitDivider || dividerHeightMm === 50
          ? t('viaZStatusDanger')
          : pick(
              `✕ 低于 ${safeMm}mm 安全线，必撞 ${dividerHeightMm}mm 隔板`,
              `✕ Below ${safeMm} mm limit — hits ${dividerHeightMm}mm wall`
            );
    } else if (dyn.lagInducedClip) {
      status.textContent =
        !hasExplicitDivider || dividerHeightMm === 50
          ? t('coupledLagClipWarn', {
              sag: dyn.cornerSagMm,
              eff: dyn.effectiveMm,
            })
          : pick(
              `⚠ 静态高于 ${safeMm}mm，但超速内切下垂 −${dyn.cornerSagMm}mm → 实测 ${dyn.effectiveMm}mm 擦撞隔板`,
              `⚠ Static >${safeMm}mm, but speed sag −${dyn.cornerSagMm}mm -> ${dyn.effectiveMm}mm hits divider`
            );
    } else if (mm < warnMm || dyn.effectiveMm < warnMm) {
      status.textContent =
        !hasExplicitDivider || dividerHeightMm === 50
          ? t('viaZStatusWarn')
          : pick(
              `⚠ 贴近 ${dividerHeightMm}mm 隔板顶缘，建议 ≥ ${warnMm} mm`,
              `⚠ Close to ${dividerHeightMm}mm wall top — recommend >= ${warnMm} mm`
            );
    } else {
      status.textContent = t('viaZStatusOk', { mm: Math.max(0, dyn.marginMm) });
    }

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
      el('span', { class: 'ctl-label' }, [t('tool')]),
      el('p', { class: 'slot-guide-intro' }, [t('toolGuideIntro')]),
      el('div', { class: 'tool-cards' }, toolPills),
    ]),
  ];
}

/* ------------------------------------------------------------- Slot Builder */

/** Controls of one loadout slot, filtered by the level's enabled controls. */
export function buildSlotControls(slot: LoadoutSlotId, o: ControlsOptions): HTMLElement {
  const c = o.controls;
  const nodes: HTMLElement[] = [];
  const isLevel4Focus = Boolean(o.isCampaign && o.sceneId === 'level4_inspection');

  if (slot === 'tool') {
    if (c.toolSelector) nodes.push(...toolPanel(o));
  } else if (slot === 'vision') {
    if (c.visionSelector || c.visionComposer) nodes.push(...buildVisionPanel(o));
  } else if (slot === 'motion') {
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
  } else {
    if (isLevel4Focus) {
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
