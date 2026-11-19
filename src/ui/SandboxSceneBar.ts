/**
 * Top sandbox scene selector strip: renders built-in templates in a compact single-line-first row,
 * alongside dynamic Agent / armd / locally imported custom scenes, overflow menu, and "+ Add Scene".
 */

import type { CustomSandboxAssetV1, SandboxTemplateSpec } from '../adapters/types.ts';
import { pick, t } from '../i18n/index.ts';
import { el } from './dom.ts';

export const INLINE_CUSTOM_SCENE_LIMIT = 2;

export interface SandboxSceneBarOptions {
  templates: ReadonlyArray<SandboxTemplateSpec>;
  activeTemplateId: string;
  customScenes: ReadonlyArray<CustomSandboxAssetV1>;
  activeCustomSceneId: string | null;
  overflowOpen: boolean;
  disabled?: boolean;
  onSelectTemplate: (template: SandboxTemplateSpec) => void;
  onSelectCustomScene: (sceneId: string) => void;
  onRemoveCustomScene: (sceneId: string) => void;
  onToggleOverflow: (open: boolean) => void;
  onAddScene: () => void;
}

function sourceClass(source: CustomSandboxAssetV1['source']): string {
  if (source === 'agent') return 'is-source-agent';
  if (source === 'armd') return 'is-source-armd';
  return 'is-source-local';
}

function sourceLabel(source: CustomSandboxAssetV1['source']): string {
  if (source === 'agent') return t('sandbox.nav.sourceAgent');
  if (source === 'armd') return t('sandbox.nav.sourceArmd');
  return t('sandbox.nav.sourceLocal');
}

export function partitionCustomScenes(
  customScenes: ReadonlyArray<CustomSandboxAssetV1>,
  activeCustomSceneId: string | null,
  inlineLimit = INLINE_CUSTOM_SCENE_LIMIT
): {
  visible: CustomSandboxAssetV1[];
  overflow: CustomSandboxAssetV1[];
} {
  if (customScenes.length <= inlineLimit) {
    return { visible: [...customScenes], overflow: [] };
  }
  const activeIdx = activeCustomSceneId
    ? customScenes.findIndex((s) => s.id === activeCustomSceneId)
    : -1;
  if (activeIdx >= inlineLimit) {
    const visible = [...customScenes.slice(0, Math.max(0, inlineLimit - 1)), customScenes[activeIdx]];
    const visibleIds = new Set(visible.map((s) => s.id));
    const overflow = customScenes.filter((s) => !visibleIds.has(s.id));
    return { visible, overflow };
  }
  return {
    visible: customScenes.slice(0, inlineLimit),
    overflow: customScenes.slice(inlineLimit),
  };
}

export function buildSandboxSceneBar(opts: SandboxSceneBarOptions): HTMLElement {
  const { visible: visibleCustom, overflow: overflowCustom } = partitionCustomScenes(
    opts.customScenes,
    opts.activeCustomSceneId
  );

  const pills: HTMLElement[] = opts.templates.map((tp) => {
    const isActive = !opts.activeCustomSceneId && tp.id === opts.activeTemplateId;
    const fullTitle = pick(tp.nameZh, tp.nameEn);
    const shortTitle = pick(tp.shortNameZh ?? tp.nameZh, tp.shortNameEn ?? tp.nameEn);
    const btn = el(
      'button',
      {
        type: 'button',
        class: `seg-btn template-card ${isActive ? 'is-active' : ''}`,
        'data-testid': `template-card-${tp.id}`,
        'aria-pressed': String(isActive),
        title: fullTitle,
      },
      [
        el('span', { class: 'template-name' }, [shortTitle]),
        el('span', { class: 'template-robot mono' }, [tp.robot === 'so-arm101' ? 'SO-101' : 'B601']),
      ]
    );
    btn.disabled = Boolean(opts.disabled);
    btn.addEventListener('click', () => {
      if (opts.disabled) return;
      opts.onSelectTemplate(tp);
    });
    return btn;
  });

  pills.push(el('span', { class: 'template-divider', 'aria-hidden': 'true' }));

  for (const scene of visibleCustom) {
    const isActive = scene.id === opts.activeCustomSceneId;
    const srcCls = sourceClass(scene.source);
    const srcLbl = sourceLabel(scene.source);
    const robotTag = scene.robot === 'so-arm101' ? 'SO-101' : 'B601';

    const selectBtn = el(
      'button',
      {
        type: 'button',
        class: `seg-btn template-card template-custom-btn ${srcCls} ${isActive ? 'is-active' : ''}`,
        'data-testid': `custom-scene-pill-${scene.id}`,
        'aria-pressed': String(isActive),
        title: `${scene.name} (${srcLbl} · ${robotTag})`,
      },
      [
        el(
          'span',
          {
            class: `template-source-badge ${srcCls}`,
            'data-testid': `custom-scene-source-${scene.id}`,
          },
          [srcLbl]
        ),
        el('span', { class: 'template-name template-custom-name' }, [scene.name]),
        el('span', { class: 'template-robot mono' }, [robotTag]),
      ]
    );
    selectBtn.disabled = Boolean(opts.disabled);
    selectBtn.addEventListener('click', () => {
      if (opts.disabled) return;
      opts.onSelectCustomScene(scene.id);
    });

    const removeBtn = el(
      'button',
      {
        type: 'button',
        class: `template-remove-btn ${isActive ? 'is-active' : ''}`,
        'data-testid': `custom-scene-remove-${scene.id}`,
        'aria-label': `${t('sandbox.nav.removeScene')}: ${scene.name}`,
        title: t('sandbox.nav.removeScene'),
      },
      ['×']
    );
    removeBtn.disabled = Boolean(opts.disabled);
    removeBtn.addEventListener('click', () => {
      if (opts.disabled) return;
      opts.onRemoveCustomScene(scene.id);
    });

    pills.push(
      el(
        'div',
        {
          class: `template-custom-wrap ${srcCls} ${isActive ? 'is-active' : ''}`,
        },
        [selectBtn, removeBtn]
      )
    );
  }

  if (overflowCustom.length > 0) {
    const overflowBtn = el(
      'button',
      {
        type: 'button',
        class: `seg-btn template-overflow-btn ${opts.overflowOpen ? 'is-open' : ''}`,
        'data-testid': 'custom-scene-overflow-btn',
        'aria-expanded': String(opts.overflowOpen),
        'aria-haspopup': 'menu',
        title: t('sandbox.nav.moreScenes'),
      },
      [`+${overflowCustom.length} ▾`]
    );
    overflowBtn.disabled = Boolean(opts.disabled);
    overflowBtn.addEventListener('click', () => {
      if (opts.disabled) return;
      opts.onToggleOverflow(!opts.overflowOpen);
    });
    pills.push(overflowBtn);
  }

  const addCompact = opts.customScenes.length > 0;
  const addBtn = el(
    'button',
    {
      type: 'button',
      class: `seg-btn template-add-btn ${addCompact ? 'is-compact' : ''}`,
      'data-testid': 'sandbox-add-scene-btn',
      title: t('sandbox.nav.addSceneTitle'),
      'aria-label': t('sandbox.nav.addScene'),
    },
    addCompact
      ? [el('span', { class: 'template-add-plus', 'aria-hidden': 'true' }, ['+'])]
      : [
          el('span', { class: 'template-add-plus', 'aria-hidden': 'true' }, ['+']),
          el('span', { class: 'template-add-label' }, [t('sandbox.nav.addScene')]),
        ]
  );
  addBtn.disabled = Boolean(opts.disabled);
  addBtn.addEventListener('click', () => {
    if (opts.disabled) return;
    opts.onAddScene();
  });
  pills.push(addBtn);

  const strip = el(
    'div',
    {
      class: 'glass-pill seg template-pills',
      role: 'group',
      'aria-label': t('templates'),
    },
    pills
  );

  const children: HTMLElement[] = [strip];
  if (opts.overflowOpen && overflowCustom.length > 0) {
    const menuItems = overflowCustom.map((scene) => {
      const isActive = scene.id === opts.activeCustomSceneId;
      const srcCls = sourceClass(scene.source);
      const srcLbl = sourceLabel(scene.source);
      const robotTag = scene.robot === 'so-arm101' ? 'SO-101' : 'B601';

      const selectBtn = el(
        'button',
        {
          type: 'button',
          class: `template-overflow-select ${isActive ? 'is-active' : ''}`,
          role: 'menuitem',
          'data-testid': `custom-scene-overflow-item-${scene.id}`,
        },
        [
          el('span', { class: `template-source-badge ${srcCls}` }, [srcLbl]),
          el('span', { class: 'template-overflow-name' }, [scene.name]),
          el('span', { class: 'template-robot mono' }, [robotTag]),
        ]
      );
      selectBtn.disabled = Boolean(opts.disabled);
      selectBtn.addEventListener('click', () => {
        if (opts.disabled) return;
        opts.onSelectCustomScene(scene.id);
      });

      const removeBtn = el(
        'button',
        {
          type: 'button',
          class: 'template-overflow-remove',
          'data-testid': `custom-scene-remove-${scene.id}`,
          'aria-label': `${t('sandbox.nav.removeScene')}: ${scene.name}`,
          title: t('sandbox.nav.removeScene'),
        },
        ['×']
      );
      removeBtn.disabled = Boolean(opts.disabled);
      removeBtn.addEventListener('click', () => {
        if (opts.disabled) return;
        opts.onRemoveCustomScene(scene.id);
      });

      return el('div', { class: 'template-overflow-row' }, [selectBtn, removeBtn]);
    });

    children.push(
      el(
        'div',
        {
          class: 'template-overflow-menu',
          role: 'menu',
          'data-testid': 'custom-scene-overflow-menu',
        },
        [
          el('div', { class: 'template-overflow-head' }, [t('sandbox.nav.customGroup')]),
          ...menuItems,
        ]
      )
    );
  }

  return el('div', { class: 'template-nav-wrap', 'data-testid': 'sandbox-scene-bar' }, children);
}
