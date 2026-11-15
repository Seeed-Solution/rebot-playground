/**
 * Top bar: brand, campaign/sandbox tabs, engine badge and language toggle.
 */

import { getLang, setLang, t } from '../i18n/index.ts';
import { el } from './dom.ts';

export type AppMode = 'campaign' | 'sandbox';

export class Header {
  readonly root: HTMLElement;
  private readonly subtitle: HTMLElement;
  private readonly campaignBtn: HTMLButtonElement;
  private readonly sandboxBtn: HTMLButtonElement;
  private readonly engineBadge: HTMLElement;
  private readonly langBtn: HTMLButtonElement;
  private mode: AppMode = 'campaign';

  constructor(private readonly isArmd: boolean, onMode: (m: AppMode) => void) {
    this.subtitle = el('span', { class: 'brand-sub' });
    this.campaignBtn = el('button', { class: 'tab', 'data-testid': 'mode-campaign-btn', type: 'button', role: 'tab' });
    this.sandboxBtn = el('button', { class: 'tab', 'data-testid': 'mode-sandbox-btn', type: 'button', role: 'tab' });
    this.campaignBtn.addEventListener('click', () => onMode('campaign'));
    this.sandboxBtn.addEventListener('click', () => onMode('sandbox'));
    this.engineBadge = el('span', { class: `engine-badge ${isArmd ? 'engine-armd' : ''}` });
    this.langBtn = el('button', { class: 'btn btn-ghost btn-sm lang-toggle', 'data-testid': 'lang-toggle', type: 'button' });
    this.langBtn.addEventListener('click', () => setLang(getLang() === 'zh' ? 'en' : 'zh'));

    this.root = el('header', { class: 'topbar' }, [
      el('div', { class: 'brand' }, [
        el('span', { class: 'brand-mark', 'aria-hidden': 'true' }),
        el('span', { class: 'brand-name' }, ['reBot Cyclops']),
        this.subtitle,
      ]),
      el('nav', { class: 'tabs', role: 'tablist' }, [this.campaignBtn, this.sandboxBtn]),
      el('div', { class: 'topbar-right' }, [this.engineBadge, this.langBtn]),
    ]);
    this.render();
  }

  setMode(m: AppMode): void {
    this.mode = m;
    this.render();
  }

  render(): void {
    this.subtitle.textContent = t('brandSubtitle');
    this.campaignBtn.textContent = t('modeCampaign');
    this.sandboxBtn.textContent = t('modeSandbox');
    this.campaignBtn.setAttribute('aria-selected', String(this.mode === 'campaign'));
    this.sandboxBtn.setAttribute('aria-selected', String(this.mode === 'sandbox'));
    this.engineBadge.textContent = this.isArmd ? t('engineArmd') : t('engineWasm');
    this.langBtn.textContent = t('langToggle');
    this.langBtn.title = t('langToggleTitle');
  }
}
