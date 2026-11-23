/**
 * Feasibility & BOM report modal.
 */

import type { FeasibilitySummary } from '../adapters/types.ts';
import { getLang, pick, t } from '../i18n/index.ts';
import { el, fmt, money } from './dom.ts';

export interface BomModalOptions {
  inquiryUrl?: string;
  copyText?: (text: string) => Promise<void>;
}

function normalizeHttpUrl(raw?: string): string | null {
  const trimmed = (raw ?? '').trim();
  if (!trimmed) return null;
  try {
    const parsed = new URL(trimmed);
    if (parsed.protocol === 'http:' || parsed.protocol === 'https:') {
      return parsed.href;
    }
  } catch {
    // ignore malformed URL
  }
  return null;
}

const BOM_CATEGORY_ZH: Record<string, string> = {
  Robot: '机械臂',
  'End-Effector': '末端夹具',
  Vision: '视觉',
  Compute: '算力',
  'Vision & Compute': '视觉与算力',
  Safety: '安全套件',
  Accessories: '配件',
};

export function formatBomCategory(category: string): string {
  if (getLang() === 'zh') {
    return BOM_CATEGORY_ZH[category] ?? category;
  }
  return category;
}

export function formatBomDisclaimer(disclaimer: string): string {
  if (getLang() === 'zh' && disclaimer.startsWith('Estimated Reference Price')) {
    return t('bomDisclaimerDefault');
  }
  return disclaimer;
}

export function formatBomQuoteText(summary: FeasibilitySummary): string {
  const isZh = getLang() === 'zh';
  const verdict = summary.pass ? (summary.safetyMargin === 'Warn' ? 'WARN' : 'PASS') : 'FAIL';
  const lines: string[] = [
    t('bomTitle'),
    `${t('bomVerdict')}: ${verdict}`,
    `${t('kpiCycle')}: ${fmt(summary.cycleTimeS)} s | ${t('kpiUph')}: ${summary.uph} | ${t('kpiSafety')}: ${summary.safetyMargin.toUpperCase()}`,
    '',
    `${t('bomTable')}:`,
  ];

  for (const item of summary.bom) {
    const name = pick(item.nameZh, item.nameEn);
    const reason = pick(item.reasonZh, item.reasonEn);
    const qtyLabel = isZh ? `×${item.qty}` : `x${item.qty}`;
    lines.push(
      `- [${formatBomCategory(item.category)}] ${item.sku} | ${name} ${qtyLabel} | ¥${money(item.unitPriceRmb)} / $${money(item.unitPriceUsd)} — ${reason}`
    );
  }

  lines.push('');
  lines.push(`${t('bomTotal')}: ¥${money(summary.totalCostRmb)} · $${money(summary.totalCostUsd)}`);

  if (summary.recommendations.length > 0) {
    lines.push('');
    lines.push(`${t('bomRecs')}:`);
    for (const rec of summary.recommendations) {
      lines.push(`- ${pick(rec.zh, rec.en)}`);
    }
  }

  if (summary.disclaimer) {
    lines.push('');
    lines.push(formatBomDisclaimer(summary.disclaimer));
  }

  return lines.join('\n');
}

const FOCUSABLE =
  'button, [href], input, select, textarea, [tabindex]:not([tabindex="-1"])';

/** Keeps Tab / Shift+Tab focus inside `container`. Returns true if the event was handled. */
export function trapFocus(container: HTMLElement, e: KeyboardEvent): boolean {
  if (e.key !== 'Tab') return false;
  const items = Array.from(container.querySelectorAll<HTMLElement>(FOCUSABLE)).filter(
    (n) => !(n as HTMLButtonElement).disabled && n.offsetParent !== null
  );
  if (items.length === 0) {
    e.preventDefault();
    return true;
  }
  const first = items[0];
  const last = items[items.length - 1];
  const active = document.activeElement as HTMLElement | null;
  const inside = !!active && container.contains(active);
  if (e.shiftKey && (active === first || !inside)) {
    e.preventDefault();
    last.focus();
    return true;
  }
  if (!e.shiftKey && (active === last || !inside)) {
    e.preventDefault();
    first.focus();
    return true;
  }
  return false;
}

export class BomModal {
  readonly root: HTMLElement;
  private readonly dialog: HTMLElement;
  private summary: FeasibilitySummary | null = null;
  private lastFocus: HTMLElement | null = null;
  private copyResetTimer = 0;

  constructor(
    private readonly onExport: () => void,
    private readonly options: BomModalOptions = {}
  ) {
    this.dialog = el('div', { class: 'modal-dialog', role: 'dialog', 'aria-modal': 'true', 'aria-labelledby': 'bom-modal-title' });
    this.root = el('div', { class: 'modal-backdrop', 'data-testid': 'bom-modal', hidden: '' }, [this.dialog]);
    this.root.addEventListener('click', (e) => {
      if (e.target === this.root) this.close();
    });
    document.addEventListener('keydown', (e) => {
      if (this.root.hidden) return;
      if (e.key === 'Escape') {
        e.preventDefault();
        this.close();
        return;
      }
      trapFocus(this.dialog, e);
    });
    this.render();
  }

  isOpen(): boolean {
    return !this.root.hidden;
  }

  open(summary: FeasibilitySummary): void {
    this.summary = summary;
    this.lastFocus = document.activeElement as HTMLElement | null;
    this.render();
    this.root.hidden = false;
    this.dialog.querySelector<HTMLElement>('.modal-close')?.focus();
  }

  close(): void {
    if (this.root.hidden) return;
    globalThis.clearTimeout(this.copyResetTimer);
    this.copyResetTimer = 0;
    this.root.hidden = true;
    const prev = this.lastFocus;
    this.lastFocus = null;
    if (prev && prev.isConnected) prev.focus();
  }

  render(): void {
    const hadFocus = this.isOpen() && this.dialog.contains(document.activeElement);
    this.renderContent();
    if (hadFocus) this.dialog.querySelector<HTMLElement>('.modal-close')?.focus();
  }

  private renderContent(): void {
    globalThis.clearTimeout(this.copyResetTimer);
    this.copyResetTimer = 0;
    const s = this.summary;
    const exportBtn = el('button', { class: 'btn', 'data-testid': 'modal-export-zip-btn', type: 'button' }, [t('bomExport')]);
    exportBtn.addEventListener('click', () => this.onExport());
    if (!s) exportBtn.setAttribute('disabled', '');
    const closeBtn = el('button', { class: 'modal-close', type: 'button', 'aria-label': t('close') }, ['×']);
    closeBtn.addEventListener('click', () => this.close());

    if (!s) {
      this.dialog.replaceChildren(el('header', { class: 'modal-head' }, [el('h2', { id: 'bom-modal-title' }, [t('bomTitle')]), closeBtn]), exportBtn);
      return;
    }

    const copyQuoteBtn = el('button', {
      class: 'btn btn-primary',
      'data-testid': 'modal-copy-quote-btn',
      type: 'button',
    }, [t('bomCopyQuote')]);
    copyQuoteBtn.addEventListener('click', () => {
      globalThis.clearTimeout(this.copyResetTimer);
      const quoteText = formatBomQuoteText(s);
      const copyFn =
        this.options.copyText ??
        (async (text: string) => {
          if (typeof navigator === 'undefined' || !navigator.clipboard?.writeText) {
            throw new Error('Clipboard API unavailable');
          }
          await navigator.clipboard.writeText(text);
        });
      void Promise.resolve(copyFn(quoteText))
        .then(() => {
          copyQuoteBtn.textContent = t('bomCopied');
          this.copyResetTimer = Number(
            globalThis.setTimeout(() => {
              copyQuoteBtn.textContent = t('bomCopyQuote');
            }, 2000)
          );
        })
        .catch(() => {
          copyQuoteBtn.textContent = t('bomCopyFailed');
          this.copyResetTimer = Number(
            globalThis.setTimeout(() => {
              copyQuoteBtn.textContent = t('bomCopyQuote');
            }, 2000)
          );
        });
    });

    const rawInquiryUrl =
      this.options.inquiryUrl !== undefined
        ? this.options.inquiryUrl
        : ((import.meta as any).env?.VITE_INQUIRY_URL || '');
    const validInquiryUrl = normalizeHttpUrl(rawInquiryUrl);
    const inquiryLink = validInquiryUrl
      ? el('a', {
          class: 'btn',
          'data-testid': 'modal-inquiry-link',
          href: validInquiryUrl,
          target: '_blank',
          rel: 'noopener noreferrer',
        }, [t('bomInquiryBtn')])
      : null;

    const verdict = s.pass ? (s.safetyMargin === 'Warn' ? 'WARN' : 'PASS') : 'FAIL';
    const verdictCls = verdict === 'PASS' ? 'badge-pass' : verdict === 'WARN' ? 'badge-warn' : 'badge-fail';

    const rows = s.bom.map((b) =>
      el('tr', {}, [
        el('td', {}, [formatBomCategory(b.category)]),
        el('td', { class: 'mono' }, [b.sku]),
        el('td', {}, [pick(b.nameZh, b.nameEn)]),
        el('td', { class: 'num' }, [String(b.qty)]),
        el('td', { class: 'num' }, [money(b.unitPriceRmb)]),
        el('td', { class: 'num' }, [money(b.unitPriceUsd)]),
        el('td', { class: 'reason' }, [pick(b.reasonZh, b.reasonEn)]),
      ])
    );

    this.dialog.replaceChildren(
      el('header', { class: 'modal-head' }, [el('h2', { id: 'bom-modal-title' }, [t('bomTitle')]), closeBtn]),
      el('div', { class: 'modal-kpis' }, [
        el('div', { class: 'kpi' }, [el('span', { class: 'kpi-label' }, [t('bomVerdict')]), el('span', { class: `badge ${verdictCls} mono` }, [verdict])]),
        el('div', { class: 'kpi' }, [el('span', { class: 'kpi-label' }, [t('kpiCycle')]), el('span', { class: 'kpi-value mono' }, [fmt(s.cycleTimeS)])]),
        el('div', { class: 'kpi' }, [el('span', { class: 'kpi-label' }, [t('kpiUph')]), el('span', { class: 'kpi-value mono' }, [String(s.uph)])]),
        el('div', { class: 'kpi' }, [el('span', { class: 'kpi-label' }, [t('kpiSafety')]), el('span', { class: 'kpi-value mono' }, [s.safetyMargin.toUpperCase()])]),
      ]),
      el('h3', {}, [t('bomRecs')]),
      el('ul', { class: 'recs' }, s.recommendations.map((r) => el('li', {}, [pick(r.zh, r.en)]))),
      el('h3', {}, [t('bomTable')]),
      el('div', { class: 'table-wrap' }, [
        el('table', { class: 'bom-table' }, [
          el('thead', {}, [
            el('tr', {}, [
              el('th', {}, [t('bomCategory')]),
              el('th', {}, [t('bomSku')]),
              el('th', {}, [t('bomItem')]),
              el('th', { class: 'num' }, [t('bomQty')]),
              el('th', { class: 'num' }, [t('bomPriceRmb')]),
              el('th', { class: 'num' }, [t('bomPriceUsd')]),
              el('th', {}, [t('bomReason')]),
            ]),
          ]),
          el('tbody', {}, rows),
        ]),
      ]),
      el('div', { class: 'bom-total' }, [
        el('span', {}, [t('bomTotal')]),
        el('span', { class: 'mono' }, [`¥${money(s.totalCostRmb)} · $${money(s.totalCostUsd)}`]),
      ]),
      el('p', { class: 'disclaimer' }, [formatBomDisclaimer(s.disclaimer)]),
      el('p', { class: 'bom-si-hint' }, [t('bomSiHint')]),
      el('footer', { class: 'modal-foot' }, [
        copyQuoteBtn,
        ...(inquiryLink ? [inquiryLink] : []),
        exportBtn,
      ])
    );
  }
}
