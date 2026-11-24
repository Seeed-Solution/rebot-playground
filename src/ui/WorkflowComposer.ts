/**
 * Sandbox Workflow Assembler: 3-phase (Locate & Pick -> Station Process -> Route & Place)
 * compact card stack rendered inside the left sandbox mission panel.
 */

import type {
  JobRunConfig,
  LoadoutSlotId,
  SandboxWorkflowSpec,
  WorkflowPickVision,
  WorkflowRouteMode,
  WorkflowStationMode,
} from '../adapters/types.ts';
import { defaultWorkflowForTemplate } from '../engine/levels.ts';
import { t, type StringKey } from '../i18n/index.ts';
import { el } from './dom.ts';

export interface WorkflowComposerOptions {
  templateId: string;
  config: JobRunConfig;
  activePhase?: number;
  disabled: boolean;
  onWorkflowChange: (patch: Partial<SandboxWorkflowSpec>) => void;
  onOpenSlot: (slot: LoadoutSlotId) => void;
}

const PICK_VISION_OPTIONS: Array<{ id: WorkflowPickVision; label: StringKey; warn?: boolean }> = [
  { id: 'blind', label: 'wfPickBlind' },
  { id: 'aruco', label: 'wfPickAruco' },
  { id: 'depth_only', label: 'wfPickDepthOnly', warn: true },
  { id: 'yolo_detect', label: 'wfPickYoloDetect' },
  { id: 'yolo_obb', label: 'wfPickYoloObb' },
  { id: 'yolo_segment', label: 'wfPickYoloSegment' },
  { id: 'closed_loop', label: 'wfPickClosedLoop' },
];

interface CellPhaseLabels {
  station: Record<WorkflowStationMode, StringKey>;
  route: Record<WorkflowRouteMode, StringKey>;
}

const CELL_LABELS: Record<string, CellPhaseLabels> = {
  template_coffee: {
    station: {
      default_process: 'wfCoffeeStationDefault',
      quick_touch: 'wfCoffeeStationQuick',
      skip_station: 'wfCoffeeStationSkip',
    },
    route: {
      standard_place: 'wfCoffeeRouteStd',
      arch_safe: 'wfCoffeeRouteArch',
      isolate_all: 'wfCoffeeRouteIso',
    },
  },
  template_pcb: {
    station: {
      default_process: 'wfPcbStationDefault',
      quick_touch: 'wfPcbStationQuick',
      skip_station: 'wfPcbStationSkip',
    },
    route: {
      standard_place: 'wfPcbRouteStd',
      arch_safe: 'wfPcbRouteArch',
      isolate_all: 'wfPcbRouteIso',
    },
  },
  template_screwdriver: {
    station: {
      default_process: 'wfScrewStationDefault',
      quick_touch: 'wfScrewStationQuick',
      skip_station: 'wfScrewStationSkip',
    },
    route: {
      standard_place: 'wfScrewRouteStd',
      arch_safe: 'wfScrewRouteArch',
      isolate_all: 'wfScrewRouteIso',
    },
  },
  template_so101_pick: {
    station: {
      default_process: 'wfSo101StationDefault',
      quick_touch: 'wfSo101StationQuick',
      skip_station: 'wfSo101StationSkip',
    },
    route: {
      standard_place: 'wfSo101RouteStd',
      arch_safe: 'wfSo101RouteArch',
      isolate_all: 'wfSo101RouteIso',
    },
  },
  template_module_assembly: {
    station: {
      default_process: 'wfAssemblyStationDefault',
      quick_touch: 'wfAssemblyStationQuick',
      skip_station: 'wfAssemblyStationSkip',
    },
    route: {
      standard_place: 'wfAssemblyRouteStd',
      arch_safe: 'wfAssemblyRouteArch',
      isolate_all: 'wfAssemblyRouteIso',
    },
  },
  template_dual_cable: {
    station: {
      default_process: 'wfAssemblyStationDefault',
      quick_touch: 'wfAssemblyStationQuick',
      skip_station: 'wfAssemblyStationSkip',
    },
    route: {
      standard_place: 'wfAssemblyRouteStd',
      arch_safe: 'wfAssemblyRouteArch',
      isolate_all: 'wfAssemblyRouteIso',
    },
  },
};

const STATION_MODES: WorkflowStationMode[] = ['default_process', 'quick_touch', 'skip_station'];
const ROUTE_MODES: WorkflowRouteMode[] = ['standard_place', 'arch_safe', 'isolate_all'];

function makePill(
  testid: string,
  text: string,
  active: boolean,
  disabled: boolean,
  warn: boolean,
  onClick: () => void
): HTMLButtonElement {
  const cls = ['wf-pill', active ? 'is-active' : '', warn ? 'is-warn' : ''].filter(Boolean).join(' ');
  const btn = el('button', {
    type: 'button',
    class: cls,
    'data-testid': testid,
    'aria-pressed': String(active),
  }, [text]);
  btn.disabled = disabled;
  btn.addEventListener('click', () => {
    if (disabled) return;
    onClick();
  });
  return btn;
}

function makeStepCard(
  phase: 1 | 2 | 3,
  titleKey: StringKey,
  slot: LoadoutSlotId,
  linkKey: StringKey,
  activePhase: number | undefined,
  disabled: boolean,
  pills: HTMLButtonElement[],
  onOpenSlot: (slot: LoadoutSlotId) => void
): HTMLElement {
  const linkBtn = el('button', {
    type: 'button',
    class: 'wf-link',
    'data-testid': `wf-open-slot-${slot}`,
  }, [t(linkKey)]);
  linkBtn.disabled = disabled;
  linkBtn.addEventListener('click', () => {
    if (disabled) return;
    onOpenSlot(slot);
  });

  const cls = activePhase === phase ? 'wf-step is-active-phase' : 'wf-step';
  return el('div', { class: cls, 'data-phase': String(phase) }, [
    el('div', { class: 'wf-step-head' }, [
      el('span', { class: 'wf-step-title' }, [t(titleKey)]),
      linkBtn,
    ]),
    el('div', { class: 'wf-pills' }, pills),
  ]);
}

/** Build the 3-stage sandbox workflow assembler card stack. */
export function buildWorkflowComposer(opts: WorkflowComposerOptions): HTMLElement {
  const wf = opts.config.sandboxWorkflow ?? defaultWorkflowForTemplate(opts.templateId, opts.config);
  const cell = CELL_LABELS[opts.templateId] ?? CELL_LABELS.template_so101_pick;

  const pickPills = PICK_VISION_OPTIONS.map((opt) =>
    makePill(
      `wf-pick-${opt.id}`,
      t(opt.label),
      wf.pickVision === opt.id,
      opts.disabled,
      Boolean(opt.warn),
      () => opts.onWorkflowChange({ pickVision: opt.id })
    )
  );

  const stationPills = STATION_MODES.map((mode) =>
    makePill(
      `wf-station-${mode}`,
      t(cell.station[mode]),
      wf.stationMode === mode,
      opts.disabled,
      false,
      () => opts.onWorkflowChange({ stationMode: mode })
    )
  );

  const routePills = ROUTE_MODES.map((mode) =>
    makePill(
      `wf-route-${mode}`,
      t(cell.route[mode]),
      wf.routeMode === mode,
      opts.disabled,
      false,
      () => opts.onWorkflowChange({ routeMode: mode })
    )
  );

  return el('div', { class: 'wf-composer', 'data-testid': 'sandbox-workflow-composer' }, [
    el('div', { class: 'wf-head' }, [el('span', { class: 'wf-title' }, [t('wfTitle')])]),
    makeStepCard(1, 'wfPhase1', 'vision', 'wfTuneVision', opts.activePhase, opts.disabled, pickPills, opts.onOpenSlot),
    makeStepCard(2, 'wfPhase2', 'motion', 'wfTuneMotion', opts.activePhase, opts.disabled, stationPills, opts.onOpenSlot),
    makeStepCard(3, 'wfPhase3', 'safety', 'wfTuneSafety', opts.activePhase, opts.disabled, routePills, opts.onOpenSlot),
  ]);
}
