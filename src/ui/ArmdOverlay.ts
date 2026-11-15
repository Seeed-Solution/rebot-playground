/**
 * armd live-mode status banner: connection, lease holder, E-stop ribbon and
 * a confirm-before-preempt flow. Never preempts without explicit confirmation.
 */

import type { SimSnapshot } from '../adapters/types.ts';
import type { ArmdLiveAdapter } from '../adapters/ArmdLiveAdapter.ts';
import { t } from '../i18n/index.ts';
import { el } from './dom.ts';
import { trapFocus } from './BomModal.ts';

const POLL_MS = 333; // ~3 Hz

export class ArmdOverlay {
  readonly root: HTMLElement;
  readonly confirmRoot: HTMLElement;
  private readonly statusDot: HTMLElement;
  private readonly statusText: HTMLElement;
  private readonly leaseText: HTMLElement;
  private readonly preemptBtn: HTMLButtonElement;
  private readonly estopRibbon: HTMLElement;
  private readonly hint: HTMLElement;
  private adapter: ArmdLiveAdapter | null = null;
  private timer = 0;
  private polling = false;
  private leaseBusy = false;
  private leaseHolder: string | null = null;
  private estopMissing = false;
  private readonly confirmDialog: HTMLElement;
  private readonly confirmTitle: HTMLElement;
  private readonly confirmBody: HTMLElement;
  private readonly confirmCancel: HTMLButtonElement;
  private readonly confirmOk: HTMLButtonElement;
  private confirmReturnFocus: HTMLElement | null = null;

  constructor(private readonly onSnapshot: (snap: SimSnapshot) => void) {
    this.statusDot = el('span', { class: 'dot' });
    this.statusText = el('span', { class: 'armd-status' });
    this.leaseText = el('span', { class: 'armd-lease mono' });
    this.preemptBtn = el('button', { class: 'btn btn-danger btn-sm', 'data-testid': 'preempt-lease-btn', type: 'button', disabled: '' });
    this.preemptBtn.addEventListener('click', () => this.openConfirm());
    this.estopRibbon = el('div', { class: 'estop-ribbon', role: 'alert', hidden: '' });
    this.hint = el('div', { class: 'armd-hint' });
    this.root = el('section', { class: 'armd-banner', 'data-testid': 'armd-status-banner', tabindex: '-1', hidden: '' }, [
      this.estopRibbon,
      el('div', { class: 'armd-row' }, [this.statusDot, this.statusText, this.leaseText, this.preemptBtn]),
      this.hint,
    ]);
    // Confirm dialog is built once; polls only update its text in place.
    this.confirmTitle = el('h2', { id: 'armd-confirm-title' });
    this.confirmBody = el('p', { id: 'armd-confirm-body' });
    this.confirmCancel = el('button', { class: 'btn', type: 'button' });
    this.confirmCancel.addEventListener('click', () => this.closeConfirm());
    this.confirmOk = el('button', { class: 'btn btn-danger', type: 'button' });
    this.confirmOk.addEventListener('click', () => void this.confirmPreempt());
    this.confirmDialog = el('div', {
      class: 'modal-dialog modal-sm',
      role: 'dialog',
      'aria-modal': 'true',
      'aria-labelledby': 'armd-confirm-title',
      'aria-describedby': 'armd-confirm-body',
    }, [this.confirmTitle, this.confirmBody, el('footer', { class: 'modal-foot' }, [this.confirmCancel, this.confirmOk])]);
    this.confirmRoot = el('div', { class: 'modal-backdrop', hidden: '' }, [this.confirmDialog]);
    this.confirmRoot.addEventListener('click', (e) => {
      if (e.target === this.confirmRoot) this.closeConfirm();
    });
    document.addEventListener('keydown', (e) => {
      if (this.confirmRoot.hidden) return;
      if (e.key === 'Escape') {
        e.preventDefault();
        this.closeConfirm();
        return;
      }
      trapFocus(this.confirmDialog, e);
    });
    this.render();
  }

  async attach(adapter: ArmdLiveAdapter): Promise<void> {
    this.adapter = adapter;
    this.root.hidden = false;
    await this.fetchSafety();
    this.render();
    this.timer = window.setInterval(() => void this.poll(), POLL_MS);
  }

  /** Called when a run returns LEASE_BUSY. */
  markLeaseBusy(holder?: string | null): void {
    this.leaseBusy = true;
    this.leaseHolder = holder ?? this.leaseHolder ?? 'cockpit';
    this.render();
  }

  private async fetchSafety(): Promise<void> {
    if (!this.adapter?.isConnected()) return;
    try {
      const res = await fetch(this.adapter.resolveApiUrl('api/v1/safety/describe'));
      if (!res.ok) return;
      const data = await res.json();
      const estop = data?.physical_estop ?? data?.safety_profile?.physical_estop ?? data?.hardware?.physical_estop;
      this.estopMissing = estop === false;
    } catch (_) {
      // leave unknown
    }
  }

  private async poll(): Promise<void> {
    if (!this.adapter || this.polling) return;
    this.polling = true;
    try {
      const snap = await this.adapter.getSnapshot();
      if (snap) {
        if (snap.leaseBusy !== undefined) this.leaseBusy = snap.leaseBusy;
        if (snap.leaseHolder !== undefined) this.leaseHolder = snap.leaseHolder ?? null;
        this.onSnapshot(snap);
      }
      this.render();
    } catch (_) {
      // keep last state
    } finally {
      this.polling = false;
    }
  }

  render(): void {
    const connected = this.adapter?.isConnected() ?? false;
    this.statusDot.className = `dot ${connected ? 'dot-ok' : 'dot-fail'}`;
    this.statusText.textContent = `${t('armdTitle')} · ${connected ? t('armdConnected') : t('armdDisconnected')}`;
    this.leaseText.textContent = this.leaseBusy ? `${t('armdLeaseBusy')} ${this.leaseHolder ?? 'cockpit'}` : t('armdLeaseFree');
    this.leaseText.classList.toggle('text-fail', this.leaseBusy);
    this.preemptBtn.textContent = t('armdPreempt');
    this.preemptBtn.disabled = !connected || !this.leaseBusy;
    this.hint.textContent = t('armdNoGeoms');
    this.estopRibbon.textContent = t('armdEstopMissing');
    // physical_estop === false is a safety condition: keep the ribbon up regardless of link state
    this.estopRibbon.hidden = !this.estopMissing;
    this.updateConfirmText();
  }

  private openConfirm(): void {
    this.confirmReturnFocus = document.activeElement as HTMLElement | null;
    this.confirmOk.disabled = false;
    this.updateConfirmText();
    this.confirmRoot.hidden = false;
    this.confirmCancel.focus();
  }

  private closeConfirm(): void {
    if (this.confirmRoot.hidden) return;
    this.confirmRoot.hidden = true;
    const prev = this.confirmReturnFocus;
    this.confirmReturnFocus = null;
    // The preempt button may be disabled after a successful preempt; fall back to the banner
    if (prev && prev.isConnected && !(prev as HTMLButtonElement).disabled) prev.focus();
    else this.root.focus?.();
  }

  /** Text-only update: safe to call on every poll without disturbing focus or clicks. */
  private updateConfirmText(): void {
    this.confirmTitle.textContent = t('armdPreemptConfirmTitle');
    this.confirmBody.textContent = t('armdPreemptConfirmBody', { holder: this.leaseHolder ?? 'cockpit' });
    this.confirmCancel.textContent = t('cancel');
    this.confirmOk.textContent = t('armdPreemptConfirm');
  }

  private async confirmPreempt(): Promise<void> {
    this.confirmOk.disabled = true;
    try {
      await this.adapter?.preemptLease();
      this.leaseBusy = false;
      this.leaseHolder = null;
    } catch (_) {
      // remain busy
    }
    this.render();
    this.closeConfirm();
  }

  dispose(): void {
    window.clearInterval(this.timer);
  }
}
