/**
 * L1 3-Step Interactive Onboarding Tour.
 * Non-blocking, accessible, bilingual (zh/en) guided tour with graceful storage fallback.
 */

import { t, type StringKey } from '../i18n/index.ts';
import { el } from './dom.ts';

export const ONBOARDING_STORAGE_KEY = 'cyclops_l1_onboarding_v1';

export type OnboardingStatus = 'pending' | 'completed' | 'dismissed';

export interface OnboardingStepSpec {
  id: 'observe' | 'run' | 'handoff';
  index: 0 | 1 | 2;
  titleKey: StringKey;
  bodyKey: StringKey;
  hintKey: StringKey;
  actionLabelKey: StringKey;
  targetSelector: string;
}

export const ONBOARDING_STEPS: readonly OnboardingStepSpec[] = [
  {
    id: 'observe',
    index: 0,
    titleKey: 'onboarding.step1.title',
    bodyKey: 'onboarding.step1.body',
    hintKey: 'onboarding.step1.hint',
    actionLabelKey: 'onboarding.step1.action',
    targetSelector: '[data-testid="slot-tool"]',
  },
  {
    id: 'run',
    index: 1,
    titleKey: 'onboarding.step2.title',
    bodyKey: 'onboarding.step2.body',
    hintKey: 'onboarding.step2.hint',
    actionLabelKey: 'onboarding.step2.action',
    targetSelector: '[data-testid="run-cycle-btn"]',
  },
  {
    id: 'handoff',
    index: 2,
    titleKey: 'onboarding.step3.title',
    bodyKey: 'onboarding.step3.body',
    hintKey: 'onboarding.step3.hint',
    actionLabelKey: 'onboarding.step3.action',
    targetSelector: '[data-testid="mode-sandbox-btn"]',
  },
] as const;

export interface OnboardingStorageLike {
  getItem: (key: string) => string | null;
  setItem: (key: string, value: string) => void;
  removeItem?: (key: string) => void;
}

export interface OnboardingTourState {
  step: number;
  open: boolean;
  completed: boolean;
  dismissed: boolean;
  status: OnboardingStatus;
}

export interface OnboardingTourOptions {
  storage?: OnboardingStorageLike | null;
  storageKey?: string;
  autoOpen?: boolean;
  onAction?: (stepIndex: number, step: OnboardingStepSpec) => void;
  onStepChange?: (stepIndex: number, step: OnboardingStepSpec) => void;
  onComplete?: () => void;
  onDismiss?: () => void;
}

function resolveDefaultStorage(): OnboardingStorageLike | null {
  try {
    const candidate =
      typeof localStorage !== 'undefined'
        ? localStorage
        : (globalThis as { localStorage?: OnboardingStorageLike }).localStorage;
    if (
      candidate &&
      typeof candidate.getItem === 'function' &&
      typeof candidate.setItem === 'function'
    ) {
      return candidate;
    }
  } catch {
    // localStorage unavailable (e.g. restricted iframe / SSR / test env)
  }
  return null;
}

export class OnboardingTour {
  readonly root: HTMLElement;
  private readonly storage: OnboardingStorageLike | null;
  private readonly storageKey: string;
  private readonly options: OnboardingTourOptions;

  private step = 0;
  private openState = false;
  private completed = false;
  private dismissed = false;
  private closedForSession = false;

  private readonly badgeEl: HTMLElement;
  private readonly progressEl: HTMLElement;
  private readonly titleEl: HTMLElement;
  private readonly bodyEl: HTMLElement;
  private readonly visualEl: HTMLElement;
  private readonly hintEl: HTMLElement;
  private readonly dotsRow: HTMLElement;
  private readonly actionBtn: HTMLButtonElement;
  private readonly backBtn: HTMLButtonElement;
  private readonly nextBtn: HTMLButtonElement;
  private readonly skipBtn: HTMLButtonElement;

  constructor(options: OnboardingTourOptions = {}) {
    this.options = options;
    this.storageKey = options.storageKey || ONBOARDING_STORAGE_KEY;
    this.storage = options.storage === undefined ? resolveDefaultStorage() : options.storage;

    const persisted = this.readPersistedStatus();
    this.completed = persisted === 'completed';
    this.dismissed = persisted === 'dismissed';

    this.badgeEl = el('span', { class: 'badge mono' });
    this.badgeEl.style.fontSize = '11px';
    this.badgeEl.style.padding = '2px 8px';
    this.badgeEl.style.borderRadius = '999px';
    this.badgeEl.style.background = 'rgba(163, 230, 53, 0.16)';
    this.badgeEl.style.border = '1px solid rgba(163, 230, 53, 0.35)';
    this.badgeEl.style.color = '#d9f99d';

    this.progressEl = el('span', {
      class: 'mono',
      'data-testid': 'onboarding-step-progress',
    });
    this.progressEl.style.fontSize = '11px';
    this.progressEl.style.color = 'var(--muted, #cbd5e1)';

    this.skipBtn = el('button', {
      type: 'button',
      class: 'icon-btn',
      'data-testid': 'onboarding-skip-btn',
    });
    this.skipBtn.style.width = 'auto';
    this.skipBtn.style.height = '28px';
    this.skipBtn.style.padding = '0 10px';
    this.skipBtn.style.margin = '0';
    this.skipBtn.style.fontSize = '12px';
    this.skipBtn.addEventListener('click', () => this.skip());

    const head = el('div', { class: 'onboarding-head' }, [
      el('div', { class: 'onboarding-head-meta' }, [this.badgeEl, this.progressEl]),
      this.skipBtn,
    ]);
    head.style.display = 'flex';
    head.style.alignItems = 'center';
    head.style.justifyContent = 'space-between';
    head.style.gap = '8px';
    const meta = head.firstElementChild as HTMLElement | null;
    if (meta) {
      meta.style.display = 'flex';
      meta.style.alignItems = 'center';
      meta.style.gap = '8px';
    }

    this.titleEl = el('h3', {
      class: 'onboarding-title',
      'data-testid': 'onboarding-step-title',
      id: 'onboarding-step-title',
    });
    this.titleEl.style.fontSize = '14px';
    this.titleEl.style.fontWeight = '700';
    this.titleEl.style.margin = '8px 0 4px';

    this.bodyEl = el('p', {
      class: 'onboarding-body',
      'data-testid': 'onboarding-step-body',
    });
    this.bodyEl.style.fontSize = '12.5px';
    this.bodyEl.style.lineHeight = '1.45';
    this.bodyEl.style.color = 'var(--text, #f4f8fc)';

    this.visualEl = el('div', { class: 'onboarding-visual' });
    this.visualEl.hidden = true;

    this.hintEl = el('p', {
      class: 'onboarding-hint',
      'data-testid': 'onboarding-step-hint',
    });
    this.hintEl.style.fontSize = '12px';
    this.hintEl.style.lineHeight = '1.4';
    this.hintEl.style.margin = '6px 0 0';
    this.hintEl.style.color = 'var(--muted, #cbd5e1)';

    this.dotsRow = el('div', {
      class: 'onboarding-dots',
      role: 'tablist',
    });
    this.dotsRow.style.display = 'flex';
    this.dotsRow.style.alignItems = 'center';
    this.dotsRow.style.gap = '6px';
    this.dotsRow.style.margin = '10px 0';

    this.actionBtn = el('button', {
      type: 'button',
      class: 'glass-btn',
      'data-testid': 'onboarding-action-btn',
    });
    this.actionBtn.style.minHeight = '32px';
    this.actionBtn.style.padding = '0 12px';
    this.actionBtn.style.fontSize = '12px';
    this.actionBtn.addEventListener('click', () => {
      const currentStep = ONBOARDING_STEPS[this.step];
      if (this.step === ONBOARDING_STEPS.length - 1) {
        this.complete();
      }
      this.options.onAction?.(this.step, currentStep);
    });

    this.backBtn = el('button', {
      type: 'button',
      class: 'glass-btn',
      'data-testid': 'onboarding-back-btn',
    });
    this.backBtn.style.minHeight = '34px';
    this.backBtn.style.padding = '0 12px';
    this.backBtn.style.fontSize = '12.5px';
    this.backBtn.addEventListener('click', () => this.back());

    this.nextBtn = el('button', {
      type: 'button',
      class: 'glass-btn btn-primary',
      'data-testid': 'onboarding-next-btn',
    });
    this.nextBtn.style.minHeight = '34px';
    this.nextBtn.style.padding = '0 14px';
    this.nextBtn.style.fontSize = '12.5px';
    this.nextBtn.addEventListener('click', () => this.next());

    const footer = el('div', { class: 'onboarding-foot' }, [
      this.actionBtn,
      el('div', { class: 'onboarding-nav-btns' }, [this.backBtn, this.nextBtn]),
    ]);
    footer.style.display = 'flex';
    footer.style.alignItems = 'center';
    footer.style.justifyContent = 'space-between';
    footer.style.flexWrap = 'wrap';
    footer.style.gap = '8px';
    footer.style.marginTop = '8px';
    const navBtns = footer.lastElementChild as HTMLElement | null;
    if (navBtns) {
      navBtns.style.display = 'flex';
      navBtns.style.alignItems = 'center';
      navBtns.style.gap = '6px';
      navBtns.style.marginLeft = 'auto';
    }

    this.root = el('aside', {
      class: 'glass-card onboarding-tour',
      'data-testid': 'onboarding-tour',
      role: 'region',
      'aria-labelledby': 'onboarding-step-title',
      'aria-live': 'polite',
      hidden: '',
    }, [head, this.titleEl, this.bodyEl, this.visualEl, this.hintEl, this.dotsRow, footer]);

    this.root.addEventListener('keydown', (ev: Event) => {
      const ke = ev as KeyboardEvent;
      if (ke.key === 'Escape') {
        ke.stopPropagation?.();
        this.skip();
      }
    });

    if (options.autoOpen && this.shouldAutoShow()) {
      this.open(0);
    } else {
      this.render();
    }
  }

  static createReplayButton(onClick: () => void): HTMLButtonElement {
    const btn = el('button', {
      type: 'button',
      class: 'glass-btn onboarding-replay-btn',
      'data-testid': 'onboarding-replay-btn',
      title: t('onboarding.replayTitle'),
      'aria-label': t('onboarding.replayTitle'),
    }, [`? ${t('onboarding.replay')}`]);
    btn.style.minHeight = '30px';
    btn.style.padding = '0 10px';
    btn.style.fontSize = '12px';
    btn.style.marginTop = '8px';
    btn.addEventListener('click', onClick);
    return btn;
  }

  private readPersistedStatus(): OnboardingStatus {
    if (!this.storage) return 'pending';
    try {
      const raw = this.storage.getItem(this.storageKey);
      if (raw === 'completed' || raw === 'dismissed') return raw;
    } catch {
      // ignore storage read failure
    }
    return 'pending';
  }

  private writePersistedStatus(status: OnboardingStatus): void {
    if (!this.storage) return;
    try {
      if (status === 'pending') {
        if (typeof this.storage.removeItem === 'function') {
          this.storage.removeItem(this.storageKey);
        } else {
          this.storage.setItem(this.storageKey, 'pending');
        }
      } else {
        this.storage.setItem(this.storageKey, status);
      }
    } catch {
      // ignore storage write failure (graceful fallback)
    }
  }

  getState(): OnboardingTourState {
    const status: OnboardingStatus = this.completed
      ? 'completed'
      : this.dismissed
        ? 'dismissed'
        : 'pending';
    return {
      step: this.step,
      open: this.openState,
      completed: this.completed,
      dismissed: this.dismissed,
      status,
    };
  }

  isOpen(): boolean {
    return this.openState;
  }

  shouldAutoShow(): boolean {
    return !this.completed && !this.dismissed && !this.closedForSession;
  }

  open(stepIndex = 0): void {
    const clamped = Math.max(0, Math.min(ONBOARDING_STEPS.length - 1, Math.trunc(stepIndex)));
    this.step = clamped;
    this.openState = true;
    this.root.hidden = false;
    this.render();
  }

  close(): void {
    this.openState = false;
    this.root.hidden = true;
  }

  startIfFirstVisit(): boolean {
    if (!this.shouldAutoShow()) return false;
    this.open(0);
    return true;
  }

  syncForLevel(levelIndex: number | null): void {
    if (levelIndex === 1) {
      if (!this.openState) {
        this.startIfFirstVisit();
      }
    } else if (this.openState) {
      this.close();
    }
  }

  goToStep(stepIndex: number): void {
    const clamped = Math.max(0, Math.min(ONBOARDING_STEPS.length - 1, Math.trunc(stepIndex)));
    this.step = clamped;
    this.render();
    this.options.onStepChange?.(this.step, ONBOARDING_STEPS[this.step]);
  }

  complete(): void {
    this.completed = true;
    this.dismissed = false;
    this.closedForSession = true;
    this.openState = false;
    this.root.hidden = true;
    this.writePersistedStatus('completed');
    this.render();
    this.options.onComplete?.();
  }

  next(): void {
    if (this.step < ONBOARDING_STEPS.length - 1) {
      this.goToStep(this.step + 1);
      return;
    }
    this.complete();
  }

  back(): void {
    if (this.step <= 0) return;
    this.goToStep(this.step - 1);
  }

  skip(): void {
    this.completed = false;
    this.dismissed = true;
    this.closedForSession = true;
    this.openState = false;
    this.root.hidden = true;
    this.writePersistedStatus('dismissed');
    this.render();
    this.options.onDismiss?.();
  }

  replay(): void {
    this.dismissed = false;
    this.closedForSession = false;
    this.step = 0;
    this.openState = true;
    this.root.hidden = false;
    this.writePersistedStatus(this.completed ? 'completed' : 'pending');
    this.render();
    this.options.onStepChange?.(0, ONBOARDING_STEPS[0]);
  }

  render(): void {
    const current = ONBOARDING_STEPS[this.step];
    const total = ONBOARDING_STEPS.length;
    const isFirst = this.step === 0;
    const isLast = this.step === total - 1;

    this.root.setAttribute('aria-label', t('onboarding.aria'));
    this.root.hidden = !this.openState;
    this.badgeEl.textContent = t('onboarding.badge');
    this.progressEl.textContent = t('onboarding.stepCounter', {
      current: this.step + 1,
      total,
    });
    this.titleEl.textContent = t(current.titleKey);
    this.bodyEl.textContent = t(current.bodyKey);
    if (current.id === 'observe') {
      const pillarKeys: readonly StringKey[] = [
        'onboarding.pillarArm',
        'onboarding.pillarTool',
        'onboarding.pillarVision',
        'onboarding.pillarSafety',
      ];
      this.visualEl.hidden = false;
      this.visualEl.replaceChildren(
        el(
          'div',
          { class: 'onboarding-pillars' },
          pillarKeys.map((k) => el('span', { class: 'onboarding-chip' }, [t(k)]))
        )
      );
    } else if (current.id === 'handoff') {
      const roadKeys: readonly StringKey[] = [
        'onboarding.road1',
        'onboarding.road2',
        'onboarding.road3',
      ];
      this.visualEl.hidden = false;
      this.visualEl.replaceChildren(
        el(
          'div',
          { class: 'onboarding-roadmap' },
          roadKeys.map((k) => el('span', { class: 'onboarding-chip' }, [t(k)]))
        )
      );
    } else {
      this.visualEl.hidden = true;
      this.visualEl.replaceChildren();
    }
    this.hintEl.textContent = t(current.hintKey);

    this.skipBtn.textContent = t('onboarding.skip');
    this.skipBtn.setAttribute('aria-label', t('onboarding.skip'));

    this.backBtn.textContent = t('onboarding.back');
    this.backBtn.disabled = isFirst;

    this.nextBtn.textContent = isLast ? t('onboarding.finish') : t('onboarding.next');

    this.actionBtn.textContent = t(current.actionLabelKey);
    this.actionBtn.hidden = !this.options.onAction;

    const dotNodes = ONBOARDING_STEPS.map((stepSpec, idx) => {
      const active = idx === this.step;
      const dot = el('button', {
        type: 'button',
        class: `onboarding-dot ${active ? 'is-active' : ''}`,
        'data-testid': `onboarding-dot-${idx}`,
        role: 'tab',
        'aria-selected': String(active),
        'aria-label': t(stepSpec.titleKey),
      });
      dot.style.width = active ? '22px' : '10px';
      dot.style.height = '8px';
      dot.style.padding = '0';
      dot.style.borderRadius = '999px';
      dot.style.border = '0';
      dot.style.cursor = 'pointer';
      dot.style.background = active ? 'var(--accent-2, #a3e635)' : 'rgba(255, 255, 255, 0.24)';
      dot.addEventListener('click', () => this.goToStep(idx));
      return dot;
    });
    this.dotsRow.replaceChildren(...dotNodes);
  }

  destroy(): void {
    this.close();
    this.root.remove();
  }
}
