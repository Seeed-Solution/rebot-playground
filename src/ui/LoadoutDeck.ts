/**
 * Bottom 4-slot loadout deck (01 tool / 02 vision / 03 process / 04 safety). The slot buttons are
 * created once and updated in place, so focus and pointer state survive every render.
 */

import type { LoadoutSlotId } from '../adapters/types.ts';
import { pick, t, type StringKey } from '../i18n/index.ts';
import { el } from './dom.ts';

export const SLOT_IDS: LoadoutSlotId[] = ['tool', 'vision', 'motion', 'safety'];

export const SLOT_META: Record<LoadoutSlotId, { num: string; label: StringKey; icon: string }> = {
  tool: { num: '01', label: 'slotTool', icon: '✋' },
  vision: { num: '02', label: 'slotVision', icon: '◉' },
  motion: { num: '03', label: 'slotMotion', icon: '≋' },
  safety: { num: '04', label: 'slotSafety', icon: '⛨' },
};

export function isActPolicyScene(sceneId?: string | null): boolean {
  return (
    sceneId === 'level8_assembly' ||
    sceneId === 'level9_dual_cable' ||
    sceneId === 'template_module_assembly' ||
    sceneId === 'template_dual_cable'
  );
}

function slotLabelText(slot: LoadoutSlotId, actMode?: boolean, sandboxEnvMode?: boolean): string {
  if (sandboxEnvMode) {
    if (slot === 'tool') return pick('隔板障碍', 'Divider');
    if (slot === 'vision') return pick('工位组件', 'Fixtures');
    if (slot === 'motion') return pick('位姿抖动', 'Jitter');
    return pick('NG 混料率', 'NG Rate');
  }
  if (!actMode) return t(SLOT_META[slot].label);
  if (slot === 'vision') return pick('控制范式', 'Control Mode');
  if (slot === 'motion') return pick('策略参数', 'Policy Params');
  if (slot === 'safety') return pick('底层护栏', 'armd Guard');
  return t(SLOT_META[slot].label);
}

export function slotTitle(slot: LoadoutSlotId, actMode?: boolean, sandboxEnvMode?: boolean): string {
  return `${SLOT_META[slot].num} ${slotLabelText(slot, actMode, sandboxEnvMode)}`;
}

export interface DeckState {
  unlocked: ReadonlySet<LoadoutSlotId>;
  open: LoadoutSlotId | null;
  faults: ReadonlySet<LoadoutSlotId>;
  badges: Record<LoadoutSlotId, string>;
  actMode?: boolean;
  sandboxEnvMode?: boolean;
  visibleSlots?: ReadonlySet<LoadoutSlotId>;
}

interface SlotNodes {
  btn: HTMLButtonElement;
  label: HTMLElement;
  badge: HTMLElement;
}

export class LoadoutDeck {
  readonly root: HTMLElement;
  private readonly slots = {} as Record<LoadoutSlotId, SlotNodes>;
  private readonly hint: HTMLElement;
  private hintTimer = 0;
  private locked = new Set<LoadoutSlotId>();

  constructor(onSlot: (slot: LoadoutSlotId) => void) {
    this.hint = el('div', { class: 'deck-hint', role: 'status', 'aria-live': 'polite', hidden: '' });
    const buttons = SLOT_IDS.map((id) => {
      const label = el('span', { class: 'slot-label' });
      const badge = el('span', { class: 'slot-badge mono' });
      const btn = el('button', {
        type: 'button',
        class: `deck-slot slot-${id}`,
        'data-testid': `slot-${id}`,
        'aria-controls': 'slot-popover',
        'aria-expanded': 'false',
      }, [
        el('span', { class: 'slot-num mono', 'aria-hidden': 'true' }, [SLOT_META[id].num]),
        el('span', { class: 'slot-text' }, [label, badge]),
        el('span', { class: 'slot-alert', 'aria-hidden': 'true' }),
      ]);
      btn.addEventListener('click', () => {
        if (this.locked.has(id)) this.flashLocked();
        else onSlot(id);
      });
      this.slots[id] = { btn, label, badge };
      return btn;
    });
    this.root = el('div', { class: 'loadout-deck', 'data-testid': 'loadout-deck', role: 'toolbar' }, [...buttons, this.hint]);
  }

  render(s: DeckState): void {
    this.root.setAttribute('aria-label', t('deckAria'));
    this.locked = new Set(SLOT_IDS.filter((id) => !s.unlocked.has(id)));
    let anyVisible = false;
    for (const id of SLOT_IDS) {
      const n = this.slots[id];
      const visible = !s.visibleSlots || s.visibleSlots.has(id);
      n.btn.hidden = !visible;
      if (visible) anyVisible = true;
      const locked = this.locked.has(id);
      const open = s.open === id;
      const fault = !locked && s.faults.has(id);
      const title = slotTitle(id, s.actMode, s.sandboxEnvMode);
      n.label.textContent = slotLabelText(id, s.actMode, s.sandboxEnvMode);
      n.badge.textContent = locked ? t('slotLocked') : s.badges[id];
      n.btn.classList.toggle('is-locked', locked);
      n.btn.classList.toggle('is-open', open);
      n.btn.classList.toggle('is-fault', fault);
      n.btn.setAttribute('aria-disabled', String(locked));
      n.btn.setAttribute('aria-expanded', String(open));
      const desc = locked ? t('slotLockedHint') : fault ? `${t('slotFault')} · ${s.badges[id]}` : s.badges[id];
      n.btn.setAttribute('aria-label', `${title} · ${desc}`);
      n.btn.title = `${title}\n${desc}`;
    }
    this.root.hidden = !anyVisible;
  }

  focusSlot(slot: LoadoutSlotId): void {
    this.slots[slot].btn.focus({ preventScroll: true });
  }

  private flashLocked(): void {
    this.hint.textContent = t('slotLockedHint');
    this.hint.hidden = false;
    window.clearTimeout(this.hintTimer);
    this.hintTimer = window.setTimeout(() => {
      this.hint.hidden = true;
    }, 2400);
  }
}
