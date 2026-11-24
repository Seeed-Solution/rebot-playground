/**
 * Picture-in-picture HUD for the Level 5 policy_cam 64×64 frame.
 */

import type { SimSnapshot } from '../adapters/types.ts';
import { t } from '../i18n/index.ts';
import { el } from './dom.ts';

const SIZE = 64;
// policy_cam footprint on the tray: centre (0.23, -0.14), half-extent ≈ 0.1325 m (fovy 45° at h=0.329 m)
const CX = 0.23;
const CY = -0.14;
const HALF = 0.1325;

export class PolicyPip {
  readonly root: HTMLElement;
  private readonly canvas: HTMLCanvasElement;
  private readonly ctx: CanvasRenderingContext2D | null;
  private readonly title: HTMLElement;
  private readonly legend: HTMLElement;
  private lastFrame: ImageData | null = null;
  private debug: SimSnapshot['policyDebug'] = null;

  constructor() {
    this.canvas = el('canvas', { class: 'pip-canvas', 'data-testid': 'policy-cam-pip', width: '64', height: '64' });
    this.ctx = this.canvas.getContext('2d');
    this.title = el('div', { class: 'pip-title' });
    this.legend = el('div', { class: 'pip-legend' });
    this.root = el('div', { class: 'pip', hidden: '' }, [this.title, this.canvas, this.legend]);
    this.renderText();
  }

  renderText(): void {
    this.title.textContent = t('pipTitle');
    this.legend.textContent = t('pipLegend');
  }

  setVisible(v: boolean): void {
    this.root.hidden = !v;
    if (!v) {
      this.lastFrame = null;
      this.debug = null;
      this.ctx?.clearRect(0, 0, SIZE, SIZE);
    }
  }

  paintFrame(frame: Uint8Array): void {
    if (!this.ctx) return;
    if (frame.length === SIZE * SIZE * 4) {
      this.lastFrame = new ImageData(new Uint8ClampedArray(frame), SIZE, SIZE);
      this.redraw();
      return;
    }
    const side = Math.round(Math.sqrt(frame.length / 4));
    if (side >= 1 && side * side * 4 === frame.length && typeof document !== 'undefined') {
      const tmp = document.createElement('canvas');
      tmp.width = side;
      tmp.height = side;
      const tctx = tmp.getContext('2d');
      if (tctx) {
        tctx.putImageData(new ImageData(new Uint8ClampedArray(frame), side, side), 0, 0);
        this.ctx.drawImage(tmp, 0, 0, SIZE, SIZE);
        this.lastFrame = this.ctx.getImageData(0, 0, SIZE, SIZE);
        this.redraw();
      }
    }
  }

  setDebug(debug: SimSnapshot['policyDebug']): void {
    if (!debug) return;
    this.debug = debug;
    this.redraw();
  }

  private redraw(): void {
    const ctx = this.ctx;
    if (!ctx) return;
    if (this.lastFrame) ctx.putImageData(this.lastFrame, 0, 0);
    const d = this.debug;
    if (d?.actualXY) {
      const [x, y] = toPx(d.actualXY);
      ctx.fillStyle = '#10b981';
      ctx.fillRect(Math.round(x) - 1, Math.round(y) - 1, 2, 2);
    }
    if (d?.predictedXY) {
      const [x, y] = toPx(d.predictedXY);
      const px = Math.round(x) + 0.5;
      const py = Math.round(y) + 0.5;
      ctx.strokeStyle = '#06b6d4';
      ctx.lineWidth = 1;
      ctx.beginPath();
      ctx.moveTo(px - 5, py);
      ctx.lineTo(px + 5, py);
      ctx.moveTo(px, py - 5);
      ctx.lineTo(px, py + 5);
      ctx.stroke();
    }
  }
}

function toPx(xy: [number, number]): [number, number] {
  return [32 + ((xy[0] - CX) / HALF) * 32, 32 - ((xy[1] - CY) / HALF) * 32];
}
