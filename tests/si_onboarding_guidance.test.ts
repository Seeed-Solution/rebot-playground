import { describe, expect, it, vi } from 'vitest';
import type { FeasibilitySummary } from '../src/adapters/types.ts';
import { makeKeepoutViolation } from '../src/engine/failureCatalog.ts';
import { ALL_LEVELS, computeFeasibilityAndBom } from '../src/engine/levels.ts';
import { getLang, setLang, t } from '../src/i18n/index.ts';
import { BomModal, formatBomCategory, formatBomQuoteText } from '../src/ui/BomModal.ts';
import { ALL_CONTROLS, buildSlotControls } from '../src/ui/Controls.ts';
import { DiagnosticBanner } from '../src/ui/DiagnosticBanner.ts';
import { ONBOARDING_STEPS, OnboardingTour, type OnboardingStorageLike } from '../src/ui/OnboardingTour.ts';

interface MockDomNode {
  tagName: string;
  attrs: Record<string, string>;
  children: Array<MockDomNode | string>;
  parentElement: MockDomNode | null;
  style: Record<string, string>;
  disabled: boolean;
  hidden: boolean;
  open: boolean;
  id: string;
  offsetParent: Record<string, unknown>;
  classList: {
    add: (...cls: string[]) => void;
    remove: (...cls: string[]) => void;
    toggle: (cls: string, force?: boolean) => boolean;
    contains: (cls: string) => boolean;
  };
  setAttribute: (k: string, v: string) => void;
  getAttribute: (k: string) => string | null;
  hasAttribute: (k: string) => boolean;
  append: (...items: Array<MockDomNode | string>) => void;
  appendChild: (child: MockDomNode) => MockDomNode;
  replaceChildren: (...items: Array<MockDomNode | string>) => void;
  remove: () => void;
  contains: (target: unknown) => boolean;
  focus: () => void;
  addEventListener: (type: string, cb: (ev: unknown) => void) => void;
  dispatchEvent: (ev: { type: string; target?: MockDomNode; bubbles?: boolean }) => boolean;
  click: () => void;
  querySelectorAll: (selector: string) => MockDomNode[];
  querySelector: (selector: string) => MockDomNode | null;
  textContent: string;
}

function walkNodes(root: MockDomNode): MockDomNode[] {
  const out: MockDomNode[] = [root];
  for (const child of root.children) {
    if (typeof child !== 'string') out.push(...walkNodes(child));
  }
  return out;
}

function collectTestIds(root: MockDomNode): string[] {
  return walkNodes(root)
    .map((n) => n.getAttribute('data-testid'))
    .filter((id): id is string => Boolean(id));
}

async function withMockDom<T>(fn: (body: MockDomNode) => Promise<T> | T): Promise<T> {
  const hadDoc = 'document' in globalThis;
  const hadWin = 'window' in globalThis;
  const origDoc = (globalThis as any).document;
  const origWin = (globalThis as any).window;
  let activeEl: MockDomNode | null = null;

  const makeNode = (tag: string): MockDomNode => {
    const classes = new Set<string>();
    const attrs: Record<string, string> = {};
    const children: Array<MockDomNode | string> = [];
    const listeners = new Map<string, Array<(ev: unknown) => void>>();
    const syncClass = () => {
      if (classes.size > 0) attrs.class = Array.from(classes).join(' ');
      else delete attrs.class;
    };
    const node: MockDomNode = {
      tagName: tag.toUpperCase(),
      attrs,
      children,
      parentElement: null,
      style: {},
      disabled: false,
      hidden: false,
      open: false,
      id: '',
      offsetParent: {},
      classList: {
        add(...cls: string[]) {
          for (const c of cls) if (c) classes.add(c);
          syncClass();
        },
        remove(...cls: string[]) {
          for (const c of cls) classes.delete(c);
          syncClass();
        },
        toggle(cls: string, force?: boolean) {
          const next = force !== undefined ? force : !classes.has(cls);
          if (next) classes.add(cls);
          else classes.delete(cls);
          syncClass();
          return next;
        },
        contains(cls: string) {
          return classes.has(cls);
        },
      },
      setAttribute(k: string, v: string) {
        const str = String(v);
        attrs[k] = str;
        if (k === 'id') node.id = str;
        if (k === 'class') {
          classes.clear();
          for (const c of str.split(/\s+/)) if (c) classes.add(c);
        }
      },
      getAttribute(k: string) {
        return Object.prototype.hasOwnProperty.call(attrs, k) ? attrs[k] : null;
      },
      hasAttribute(k: string) {
        return Object.prototype.hasOwnProperty.call(attrs, k);
      },
      append(...items: Array<MockDomNode | string>) {
        for (const item of items) {
          if (typeof item !== 'string') item.parentElement = node;
          children.push(item);
        }
      },
      appendChild(child: MockDomNode) {
        node.append(child);
        return child;
      },
      replaceChildren(...items: Array<MockDomNode | string>) {
        for (const c of children) if (typeof c !== 'string') c.parentElement = null;
        children.length = 0;
        node.append(...items);
      },
      remove() {
        if (node.parentElement) {
          const idx = node.parentElement.children.indexOf(node);
          if (idx >= 0) node.parentElement.children.splice(idx, 1);
          node.parentElement = null;
        }
      },
      contains(target: unknown) {
        if (!target || typeof target === 'string') return false;
        return walkNodes(node).includes(target as MockDomNode);
      },
      focus() {
        activeEl = node;
      },
      addEventListener(type: string, cb: (ev: unknown) => void) {
        const list = listeners.get(type) ?? [];
        list.push(cb);
        listeners.set(type, list);
      },
      dispatchEvent(ev: { type: string; target?: MockDomNode; bubbles?: boolean }) {
        const evObj = { target: node, stopPropagation: () => {}, preventDefault: () => {}, ...ev };
        for (const cb of listeners.get(ev.type) ?? []) cb(evObj);
        return true;
      },
      click() {
        node.dispatchEvent({ type: 'click', bubbles: true });
      },
      querySelectorAll(selector: string) {
        const parts = selector.split(',').map((p) => p.trim()).filter(Boolean);
        return walkNodes(node)
          .filter((n) => n !== node)
          .filter((n) =>
            parts.some((p) => {
              const attrMatch = p.match(/^\[([a-zA-Z0-9_-]+)="([^"]+)"\]$/);
              if (attrMatch) return n.getAttribute(attrMatch[1]) === attrMatch[2];
              if (p.startsWith('.')) return n.classList.contains(p.slice(1));
              return n.tagName === p.toUpperCase();
            })
          );
      },
      querySelector(selector: string) {
        return node.querySelectorAll(selector)[0] ?? null;
      },
      get textContent() {
        return children.map((c) => (typeof c === 'string' ? c : c.textContent)).join('');
      },
      set textContent(v: string) {
        children.length = 0;
        if (v !== undefined && v !== null && v !== '') children.push(String(v));
      },
    };
    return node;
  };

  const body = makeNode('body');
  (globalThis as any).document = {
    documentElement: { lang: 'en' },
    body,
    get activeElement() {
      return activeEl;
    },
    createElement: makeNode,
    createElementNS: (_ns: string, tag: string) => makeNode(tag),
    addEventListener: () => {},
    removeEventListener: () => {},
  };
  (globalThis as any).window = {
    setTimeout: globalThis.setTimeout.bind(globalThis),
    clearTimeout: globalThis.clearTimeout.bind(globalThis),
  };

  try {
    return await fn(body);
  } finally {
    if (hadDoc) (globalThis as any).document = origDoc;
    else delete (globalThis as any).document;
    if (hadWin) (globalThis as any).window = origWin;
    else delete (globalThis as any).window;
  }
}

describe('SI Onboarding, Pre-Selection Guidance & BOM Quote Conversion', () => {
  it('defines complete bilingual siGuide for all 9 levels without spoiling L1 answer or using banned word', () => {
    expect(ALL_LEVELS).toHaveLength(9);

    const expectedPhases: Record<string, 'hardware' | 'cell' | 'deploy'> = {
      level1_coffee: 'hardware',
      level2_vision: 'hardware',
      level3_pcb: 'cell',
      level4_inspection: 'cell',
      level5_policy: 'cell',
      level6_so101: 'deploy',
      level7_safety: 'deploy',
      level8_assembly: 'cell',
      level9_dual_cable: 'cell',
    };

    for (const lv of ALL_LEVELS) {
      expect(lv.siGuide, `${lv.id} must define siGuide`).toBeDefined();
      const g = lv.siGuide!;
      expect(g.phase).toBe(expectedPhases[lv.id]);

      const textFields = [
        g.problemZh,
        g.problemEn,
        g.focusZh,
        g.focusEn,
        g.goalZh,
        g.goalEn,
        g.takeawayZh,
        g.takeawayEn,
        g.realScenesZh,
        g.realScenesEn,
      ];
      for (const val of textFields) {
        expect(val.trim().length).toBeGreaterThan(0);
      }
      for (const enVal of [g.problemEn, g.focusEn, g.goalEn, g.takeawayEn, g.realScenesEn]) {
        expect(enVal.toLowerCase()).not.toContain('playground');
      }
    }

    const l1 = ALL_LEVELS.find((l) => l.id === 'level1_coffee')!;
    const l1PreRunText = [
      l1.siGuide!.problemZh,
      l1.siGuide!.problemEn,
      l1.siGuide!.focusZh,
      l1.siGuide!.focusEn,
      l1.siGuide!.goalZh,
      l1.siGuide!.goalEn,
    ].join(' ');
    expect(l1PreRunText).not.toContain('环口托杯夹爪');
    expect(l1PreRunText.toLowerCase()).not.toContain('cup ring holder');
    expect(l1.siGuide!.sandboxTemplateId).toBe('template_coffee');
  });

  it('renders tool-card tips in tool slot without redundant intro prose while keeping exact tool-select-* testids', async () => {
    await withMockDom((body) => {
      const prevLang = getLang();
      try {
        for (const lang of ['zh', 'en'] as const) {
          setLang(lang);
          const root = buildSlotControls('tool', {
            config: {
              toolId: 'default',
              speedScale: 0.35,
              linearSpeedMps: 0.04,
              keepoutActive: true,
            },
            controls: ALL_CONTROLS,
            availableTools: [
              'default',
              'wide_cup_gripper',
              'suction',
              'screwdriver',
              'soft_finray_gripper',
              'custom_unknown_tool',
            ],
            disabled: false,
            onChange: () => {},
          }) as unknown as MockDomNode;
          body.replaceChildren(root);

          expect(root.querySelector('.slot-guide-intro')).toBeNull();
          expect(root.querySelector('.ctl-label')).toBeNull();

          expect(collectTestIds(root)).toEqual([
            'tool-select-default',
            'tool-select-wide_cup_gripper',
            'tool-select-suction',
            'tool-select-screwdriver',
            'tool-select-soft_finray_gripper',
            'tool-select-thin_compliant_gripper',
            'tool-select-custom_unknown_tool',
          ]);

          const defaultBtn = root.querySelector('[data-testid="tool-select-default"]')!;
          expect(defaultBtn.querySelector('.tool-card-name')!.textContent).toBe(t('toolDefault'));
          expect(defaultBtn.querySelector('.tool-card-tip')!.textContent).toBe(t('toolDefaultTip'));

          const wideBtn = root.querySelector('[data-testid="tool-select-wide_cup_gripper"]')!;
          expect(wideBtn.querySelector('.tool-card-tip')!.textContent).toBe(t('toolWideTip'));

          const suctionBtn = root.querySelector('[data-testid="tool-select-suction"]')!;
          expect(suctionBtn.querySelector('.tool-card-tip')!.textContent).toBe(t('toolSuctionTip'));

          const screwBtn = root.querySelector('[data-testid="tool-select-screwdriver"]')!;
          expect(screwBtn.querySelector('.tool-card-tip')!.textContent).toBe(t('toolScrewdriverTip'));

          const finrayBtn = root.querySelector('[data-testid="tool-select-soft_finray_gripper"]')!;
          expect(finrayBtn.querySelector('.tool-card-tip')!.textContent).toBe(t('toolSoftFinrayTip'));

          const customBtn = root.querySelector('[data-testid="tool-select-custom_unknown_tool"]')!;
          expect(customBtn.querySelector('.tool-card-name')!.textContent).toBe('custom_unknown_tool');
          expect(customBtn.querySelector('.tool-card-tip')).toBeNull();
        }
      } finally {
        setLang(prevLang);
      }
    });
  });

  it('renders SI field-condition tips in vision slot without redundant intro prose and places ION meter above X-Ray', async () => {
    await withMockDom((body) => {
      const prevLang = getLang();
      try {
        for (const lang of ['zh', 'en'] as const) {
          setLang(lang);
          const root = buildSlotControls('vision', {
            config: {
              toolId: 'wide_cup_gripper',
              visionPreset: 'blind',
              speedScale: 0.35,
              linearSpeedMps: 0.04,
              keepoutActive: true,
            },
            controls: { visionSelector: true },
            availableTools: ['wide_cup_gripper'],
            disabled: false,
            onChange: () => {},
          }) as unknown as MockDomNode;
          body.replaceChildren(root);

          expect(root.querySelector('.slot-guide-intro')).toBeNull();
          const nodes = walkNodes(root);
          const ionIdx = nodes.findIndex((n) => n.getAttribute('data-testid') === 'vision-ion-meter');
          const xrayIdx = nodes.findIndex((n) => n.getAttribute('data-testid') === 'vision-preset-xray');
          expect(ionIdx).toBeGreaterThan(-1);
          expect(xrayIdx).toBeGreaterThan(ionIdx);

          expect(root.querySelector('[data-testid="vision-select-blind"]')!.querySelector('.vision-card-tip')!.textContent).toBe(
            t('visionBlindTip')
          );
          expect(root.querySelector('[data-testid="vision-select-aruco"]')!.querySelector('.vision-card-tip')!.textContent).toBe(
            t('visionArucoTip')
          );
          expect(root.querySelector('[data-testid="vision-select-yolo_detect"]')!.querySelector('.vision-card-tip')!.textContent).toBe(
            t('visionYoloTip')
          );
          expect(root.querySelector('[data-testid="vision-select-closed_loop"]')!.querySelector('.vision-card-tip')!.textContent).toBe(
            t('visionClosedTip')
          );
        }
      } finally {
        setLang(prevLang);
      }
    });
  });

  it('renders OnboardingTour without fake chip strips and places actionable hint before body across all steps', async () => {
    await withMockDom((body) => {
      const prevLang = getLang();
      const storeMap = new Map<string, string>();
      const storage: OnboardingStorageLike = {
        getItem: (k) => storeMap.get(k) ?? null,
        setItem: (k, v) => storeMap.set(k, v),
        removeItem: (k) => storeMap.delete(k),
      };
      try {
        setLang('zh');
        const tour = new OnboardingTour({ storage, autoOpen: true });
        body.append(tour.root as unknown as MockDomNode);

        expect(ONBOARDING_STEPS).toHaveLength(3);
        const root = tour.root as unknown as MockDomNode;

        const assertStepLayout = (expectedStep: number) => {
          expect(tour.getState().step).toBe(expectedStep);
          expect(root.querySelector('.onboarding-visual')).toBeNull();
          expect(root.querySelector('.onboarding-pillars')).toBeNull();
          expect(root.querySelector('.onboarding-roadmap')).toBeNull();
          expect(root.querySelectorAll('.onboarding-chip')).toHaveLength(0);
          const nodes = walkNodes(root);
          const hintIdx = nodes.findIndex((n) => n.getAttribute('data-testid') === 'onboarding-step-hint');
          const bodyIdx = nodes.findIndex((n) => n.getAttribute('data-testid') === 'onboarding-step-body');
          expect(hintIdx).toBeGreaterThan(-1);
          expect(bodyIdx).toBeGreaterThan(hintIdx);
        };

        assertStepLayout(0);
        tour.next();
        assertStepLayout(1);
        tour.next();
        assertStepLayout(2);

        // Back & complete
        tour.back();
        assertStepLayout(1);
        tour.next();
        tour.next();
        expect(tour.getState().completed).toBe(true);
        expect(tour.isOpen()).toBe(false);

        // Replay returns to step 0 cleanly
        tour.replay();
        expect(tour.isOpen()).toBe(true);
        assertStepLayout(0);

        tour.skip();
        expect(tour.getState().dismissed).toBe(true);
      } finally {
        setLang(prevLang);
      }
    });
  });

  it('formats BomModal quote text, copies with feedback, and validates inquiryUrl strictly', async () => {
    const sampleSummary: FeasibilitySummary = {
      uph: 240,
      cycleTimeS: 15,
      safetyMargin: 'Pass',
      pass: true,
      recommendations: [
        { zh: '保持 speed_scale <= 0.35 以确保杯液平稳。', en: 'Keep speed_scale <= 0.35 for steady cup motion.' },
      ],
      bom: [
        {
          category: 'Robot',
          sku: 'SEEED-B601-DM',
          nameZh: 'reBot B601-DM 6轴机械臂',
          nameEn: 'reBot B601-DM 6-DOF Arm',
          qty: 1,
          unitPriceRmb: 12999,
          unitPriceUsd: 1899,
          required: true,
          reasonZh: '核心执行机械臂',
          reasonEn: 'Core robot arm',
        },
        {
          category: 'End-Effector',
          sku: 'SEEED-CUP-RING',
          nameZh: '分体式环口托杯夹爪',
          nameEn: 'Split-Ring Cup Holder',
          qty: 1,
          unitPriceRmb: 699,
          unitPriceUsd: 99,
          required: true,
          reasonZh: '防压瘪托杯',
          reasonEn: 'Crush-free cup cradle',
        },
      ],
      totalCostRmb: 13698,
      totalCostUsd: 1998,
      disclaimer: 'Reference estimate only.',
    };

    await withMockDom(async (body) => {
      const prevLang = getLang();
      vi.useFakeTimers();
      try {
        // 1. Format bilingual quote text
        setLang('zh');
        const zhQuote = formatBomQuoteText(sampleSummary);
        expect(zhQuote).toContain('可行性报告与 BOM');
        expect(zhQuote).toContain('SEEED-CUP-RING');
        expect(zhQuote).toContain('¥13,698');
        expect(zhQuote).toContain('保持 speed_scale <= 0.35');

        setLang('en');
        const enQuote = formatBomQuoteText(sampleSummary);
        expect(enQuote).toContain('Feasibility Report & BOM');
        expect(enQuote).toContain('Split-Ring Cup Holder');
        expect(enQuote).toContain('$1,998');
        expect(enQuote).toContain('Keep speed_scale <= 0.35');

        // 2. Unconfigured inquiryUrl omits link; copy succeeds with feedback
        const copiedPayloads: string[] = [];
        const modalNoLink = new BomModal(() => {}, {
          inquiryUrl: '',
          copyText: async (text) => {
            copiedPayloads.push(text);
          },
        });
        body.append(modalNoLink.root as unknown as MockDomNode);
        modalNoLink.open(sampleSummary);
        const rootNoLink = modalNoLink.root as unknown as MockDomNode;

        expect(rootNoLink.querySelector('.bom-si-hint')!.textContent).toBe(t('bomSiHint'));
        expect(rootNoLink.querySelector('[data-testid="modal-inquiry-link"]')).toBeNull();
        expect(rootNoLink.querySelector('[data-testid="modal-export-zip-btn"]')).not.toBeNull();

        // Hero total + hardware table precede engineering recommendations
        const modalNodes = walkNodes(rootNoLink);
        const heroIdx = modalNodes.findIndex((n) => n.classList.contains('bom-hero'));
        const tableIdx = modalNodes.findIndex((n) => n.classList.contains('bom-table'));
        const recsIdx = modalNodes.findIndex((n) => n.classList.contains('recs'));
        expect(heroIdx).toBeGreaterThan(-1);
        expect(tableIdx).toBeGreaterThan(heroIdx);
        expect(recsIdx).toBeGreaterThan(tableIdx);
        expect(modalNodes[heroIdx].textContent).toContain('$1,998');

        const copyBtn = rootNoLink.querySelector('[data-testid="modal-copy-quote-btn"]')!;
        copyBtn.click();
        await Promise.resolve();
        await Promise.resolve();
        expect(copiedPayloads).toEqual([enQuote]);
        expect(copyBtn.textContent).toBe(t('bomCopied'));
        vi.advanceTimersByTime(2000);
        expect(copyBtn.textContent).toBe(t('bomCopyQuote'));

        // 3. Rejects javascript: URL
        const modalBadUrl = new BomModal(() => {}, {
          inquiryUrl: 'javascript:alert(1)',
        });
        body.append(modalBadUrl.root as unknown as MockDomNode);
        modalBadUrl.open(sampleSummary);
        expect((modalBadUrl.root as unknown as MockDomNode).querySelector('[data-testid="modal-inquiry-link"]')).toBeNull();

        // 4. Accepts valid https:// URL and sets safe link attributes; copy failure shows bomCopyFailed
        const modalValid = new BomModal(() => {}, {
          inquiryUrl: 'https://www.seeedstudio.com/contact?source=cyclops',
          copyText: async () => {
            throw new Error('clipboard denied');
          },
        });
        body.append(modalValid.root as unknown as MockDomNode);
        modalValid.open(sampleSummary);
        const validRoot = modalValid.root as unknown as MockDomNode;
        const link = validRoot.querySelector('[data-testid="modal-inquiry-link"]')!;
        expect(link).not.toBeNull();
        expect(link.tagName).toBe('A');
        expect(link.getAttribute('href')).toBe('https://www.seeedstudio.com/contact?source=cyclops');
        expect(link.getAttribute('target')).toBe('_blank');
        expect(link.getAttribute('rel')).toBe('noopener noreferrer');

        const failCopyBtn = validRoot.querySelector('[data-testid="modal-copy-quote-btn"]')!;
        failCopyBtn.click();
        await Promise.resolve();
        await Promise.resolve();
        expect(failCopyBtn.textContent).toBe(t('bomCopyFailed'));
      } finally {
        vi.useRealTimers();
        setLang(prevLang);
      }
    });
  });

  it('localizes BOM categories & default disclaimer in zh and guards against 禁捕区 typo', async () => {
    await withMockDom((body) => {
      const prevLang = getLang();
      try {
        const l1 = ALL_LEVELS.find((l) => l.id === 'level1_coffee')!;
        const summary = computeFeasibilityAndBom(
          { ...l1.initialConfig, toolId: 'wide_cup_gripper' },
          {
            success: false,
            code: 'WORKSPACE_VIOLATION',
            cycleTimeS: 18,
            simTimeS: 18,
            stagesCompleted: {},
            collisionOccurred: true,
            torqueHoldOccurred: false,
            finalIo: {},
          },
          l1
        );
        summary.bom.push(
          {
            category: 'Vision',
            sku: 'TEST-VIS',
            nameZh: '视觉测试',
            nameEn: 'Vision Test',
            qty: 1,
            unitPriceRmb: 100,
            unitPriceUsd: 15,
            required: false,
            reasonZh: '测试',
            reasonEn: 'Test',
          },
          {
            category: 'Compute',
            sku: 'TEST-CPU',
            nameZh: '算力测试',
            nameEn: 'Compute Test',
            qty: 1,
            unitPriceRmb: 100,
            unitPriceUsd: 15,
            required: false,
            reasonZh: '测试',
            reasonEn: 'Test',
          },
          {
            category: 'Accessories',
            sku: 'TEST-ACC',
            nameZh: '配件测试',
            nameEn: 'Accessories Test',
            qty: 1,
            unitPriceRmb: 50,
            unitPriceUsd: 8,
            required: false,
            reasonZh: '测试',
            reasonEn: 'Test',
          }
        );

        setLang('zh');
        expect(formatBomCategory('Robot')).toBe('机械臂');
        expect(formatBomCategory('End-Effector')).toBe('末端夹具');
        expect(formatBomCategory('Vision')).toBe('视觉');
        expect(formatBomCategory('Compute')).toBe('算力');
        expect(formatBomCategory('Vision & Compute')).toBe('视觉与算力');
        expect(formatBomCategory('Safety')).toBe('安全套件');
        expect(formatBomCategory('Accessories')).toBe('配件');

        const zhQuote = formatBomQuoteText(summary);
        expect(zhQuote).toContain('[机械臂]');
        expect(zhQuote).toContain('[末端夹具]');
        expect(zhQuote).toContain('[视觉与算力]');
        expect(zhQuote).toContain('[安全套件]');
        expect(zhQuote).toContain('参考硬件报价（RMB/USD）');
        expect(zhQuote).not.toContain('Estimated Reference Price');
        expect(zhQuote).not.toContain('禁捕区');
        expect(zhQuote).toContain('禁入区');

        const modal = new BomModal(() => {});
        body.append(modal.root as unknown as MockDomNode);
        modal.open(summary);
        const modalText = (modal.root as unknown as MockDomNode).textContent;
        expect(modalText).toContain('机械臂');
        expect(modalText).toContain('末端夹具');
        expect(modalText).toContain('视觉与算力');
        expect(modalText).toContain('安全套件');
        expect(modalText).toContain('参考硬件报价（RMB/USD）');
        expect(modalText).not.toContain('Estimated Reference Price');
        expect(modalText).not.toContain('禁捕区');

        setLang('en');
        expect(formatBomCategory('Robot')).toBe('Robot');
        const enQuote = formatBomQuoteText(summary);
        expect(enQuote).toContain('[End-Effector]');
        expect(enQuote).toContain('Estimated Reference Price');

        const unarmed = makeKeepoutViolation({ kind: 'keepout_unarmed', focusMj: [0, 0, 0] });
        const intercepted = makeKeepoutViolation({ kind: 'keepout_intercepted', focusMj: [0, 0, 0] });
        expect(`${unarmed.badgeZh} ${unarmed.detailZh} ${intercepted.badgeZh} ${intercepted.detailZh}`).not.toContain(
          '禁捕区'
        );
        expect(unarmed.badgeZh).toContain('安全禁入区');
        expect(intercepted.badgeZh).toContain('安全禁入区');

        // DiagnosticBanner puts title left / code right, fix & slot buttons before cause, and suppresses redundant English r.message in zh
        setLang('zh');
        const diag = new DiagnosticBanner();
        body.append(diag.root as unknown as MockDomNode);
        diag.show(
          {
            success: false,
            code: 'NOT_HOLDING',
            message: 'Narrow parallel jaws crushed paper cup',
            cycleTimeS: 4.2,
            simTimeS: 4.2,
            stagesCompleted: {},
            collisionOccurred: false,
            torqueHoldOccurred: false,
            finalIo: {},
          },
          'level1_coffee',
          { faultSlots: new Set(['tool']) }
        );
        const diagRoot = diag.root as unknown as MockDomNode;
        expect(diagRoot.querySelector('.badge-fail')!.textContent).toBe('NOT_HOLDING');
        expect(diagRoot.querySelector('.diag-msg')).toBeNull();
        const diagNodes = walkNodes(diagRoot);
        const titleIdx = diagNodes.findIndex((n) => n.classList.contains('diag-title'));
        const badgeIdx = diagNodes.findIndex((n) => n.classList.contains('badge-fail'));
        const fixIdx = diagNodes.findIndex((n) => n.classList.contains('diag-fix'));
        const slotBtnIdx = diagNodes.findIndex((n) => n.getAttribute('data-testid') === 'diag-open-slot-tool');
        const causeIdx = diagNodes.findIndex((n) => n.classList.contains('diag-cause'));
        expect(titleIdx).toBeGreaterThan(-1);
        expect(badgeIdx).toBeGreaterThan(titleIdx);
        expect(fixIdx).toBeGreaterThan(-1);
        expect(slotBtnIdx).toBeGreaterThan(fixIdx);
        expect(causeIdx).toBeGreaterThan(slotBtnIdx);
      } finally {
        setLang(prevLang);
      }
    });
  });
});
