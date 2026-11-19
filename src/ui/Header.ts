/**
 * Floating top HUD: brand + telemetry capsules (left), campaign/sandbox segmented pill and
 * level/template pills (centre), engine badge, camera reset and language toggle (right).
 */

import { getLang, setLang, t } from '../i18n/index.ts';
import { el } from './dom.ts';

export type AppMode = 'campaign' | 'sandbox';

export class Header {
  readonly root: HTMLElement;
  /** Telemetry capsules are rendered into this slot by the app. */
  readonly telemetrySlot: HTMLElement;
  /** Level steps / sandbox template pills are rendered into this slot by the app. */
  readonly navSlot: HTMLElement;
  private readonly campaignBtn: HTMLButtonElement;
  private readonly sandboxBtn: HTMLButtonElement;
  private readonly engineBadge: HTMLElement;
  private readonly resetViewBtn: HTMLButtonElement;
  private readonly langBtn: HTMLButtonElement;
  private readonly centerEl: HTMLElement;
  private mode: AppMode = 'campaign';

  constructor(private readonly isArmd: boolean, onMode: (m: AppMode) => void, onResetView: () => void) {
    this.campaignBtn = el('button', { class: 'seg-btn', 'data-testid': 'mode-campaign-btn', type: 'button', role: 'tab' });
    this.sandboxBtn = el('button', { class: 'seg-btn', 'data-testid': 'mode-sandbox-btn', type: 'button', role: 'tab' });
    this.campaignBtn.addEventListener('click', () => onMode('campaign'));
    this.sandboxBtn.addEventListener('click', () => onMode('sandbox'));
    this.engineBadge = el('span', { class: `glass-pill engine-badge ${isArmd ? 'engine-armd' : ''}` });
    this.resetViewBtn = el('button', { class: 'glass-pill pill-btn', 'data-testid': 'reset-view-btn', type: 'button' });
    this.resetViewBtn.addEventListener('click', onResetView);
    this.langBtn = el('button', { class: 'glass-pill pill-btn lang-toggle', 'data-testid': 'lang-toggle', type: 'button' });
    this.langBtn.addEventListener('click', () => setLang(getLang() === 'zh' ? 'en' : 'zh'));

    this.telemetrySlot = el('div', { class: 'telemetry', 'aria-live': 'off' });
    this.navSlot = el('div', { class: 'nav-slot' });
    this.centerEl = el('div', { class: 'hud-top-center' }, [
      el('nav', { class: 'glass-pill seg', role: 'tablist' }, [this.campaignBtn, this.sandboxBtn]),
      this.navSlot,
    ]);

    this.root = el('header', { class: 'hud-top' }, [
      el('div', { class: 'hud-top-left' }, [
        el('div', { class: 'glass-pill brand' }, [
          el('span', { class: 'brand-dot', 'aria-hidden': 'true' }),
          el('span', { class: 'brand-name' }, ['reBot Cyclops']),
        ]),
        this.telemetrySlot,
      ]),
      this.centerEl,
      el('div', { class: 'hud-top-right' }, [this.engineBadge, this.resetViewBtn, this.langBtn]),
    ]);
    this.render();
  }

  setMode(m: AppMode): void {
    this.mode = m;
    this.render();
  }

  render(): void {
    this.centerEl.classList.toggle('is-sandbox', this.mode === 'sandbox');
    this.campaignBtn.textContent = t('modeCampaign');
    this.sandboxBtn.textContent = t('modeSandbox');
    this.campaignBtn.setAttribute('aria-selected', String(this.mode === 'campaign'));
    this.sandboxBtn.setAttribute('aria-selected', String(this.mode === 'sandbox'));
    this.engineBadge.replaceChildren(el('span', { class: 'engine-dot', 'aria-hidden': 'true' }), this.isArmd ? t('engineArmd') : t('engineWasm'));
    this.resetViewBtn.replaceChildren(el('span', { class: 'ico', 'aria-hidden': 'true' }, ['⌖']), el('span', { class: 'pill-lbl' }, [t('resetView')]));
    this.resetViewBtn.title = t('resetViewTitle');
    this.resetViewBtn.setAttribute('aria-label', t('resetViewTitle'));
    this.langBtn.textContent = t('langToggle');
    this.langBtn.title = t('langToggleTitle');
  }
}
