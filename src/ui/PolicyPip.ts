/**
 * Picture-in-picture HUD for the Level 5 policy_cam 64×64 frame.
 */

import type { SimSnapshot } from '../adapters/types.ts';
import { pick, t } from '../i18n/index.ts';
import { el } from './dom.ts';

const SIZE = 160;
const L5_SIZE = 64;
// policy_cam footprint on the tray: centre (0.23, -0.14), half-extent ≈ 0.1325 m (fovy 45° at h=0.329 m)
const CX = 0.23;
const CY = -0.14;
const HALF = 0.1325;

export type PipMode = 'policy_l5' | 'act_single' | 'act_dual' | 'vision_detect';

export interface VisionDetectionBox {
  x: number;
  y: number;
  w: number;
  h: number;
  label: string;
  score?: number;
  color?: string;
}

export class PolicyPip {
  readonly root: HTMLElement;
  private readonly canvas: HTMLCanvasElement;
  private readonly ctx: CanvasRenderingContext2D | null;
  private readonly title: HTMLElement;
  private readonly legend: HTMLElement;
  private lastFrame: ImageData | null = null;
  private debug: SimSnapshot['policyDebug'] = null;
  private mode: PipMode = 'policy_l5';
  private visionTag = 'YOLO';

  constructor() {
    this.canvas = el('canvas', { class: 'pip-canvas', 'data-testid': 'policy-cam-pip', width: String(SIZE), height: String(SIZE) });
    this.ctx = this.canvas.getContext('2d');
    this.title = el('div', { class: 'pip-title' });
    this.legend = el('div', { class: 'pip-legend' });
    this.root = el('div', { class: 'pip', hidden: '' }, [this.title, this.canvas, this.legend]);
    this.renderText();
  }

  setMode(mode: PipMode, visionTag?: string): void {
    const nextTag = visionTag ?? this.visionTag;
    if (this.mode === mode && this.visionTag === nextTag) return;
    this.mode = mode;
    this.visionTag = nextTag;
    this.lastFrame = null;
    this.debug = null;
    this.ctx?.clearRect(0, 0, this.canvas.width, this.canvas.height);
    this.renderText();
  }

  renderText(): void {
    if (this.mode === 'act_dual') {
      this.title.textContent = pick('双腕 reCamera · L | R ACT', 'Dual Wrist · L | R ACT');
      this.legend.textContent = pick('左臂母座相机 | 右臂公头相机 (224²)', 'L Socket Cam | R Plug Cam (224²)');
    } else if (this.mode === 'act_single') {
      this.title.textContent = pick('腕部 reCamera · ACT 224²', 'Wrist reCamera · ACT 224²');
      this.legend.textContent = pick('实时送入 ONNX 闭环推理帧', 'Live ONNX ACT input frame');
    } else if (this.mode === 'vision_detect') {
      this.title.textContent = pick(`腕部 reCamera · ${this.visionTag}`, `Wrist reCamera · ${this.visionTag}`);
      this.legend.textContent = pick('腕部实拍视角 + 实时目标检测框', 'Live wrist view + detection overlay');
    } else {
      this.title.textContent = t('pipTitle');
      this.legend.textContent = t('pipLegend');
    }
  }

  setVisible(v: boolean): void {
    this.root.hidden = !v;
    if (!v) {
      this.lastFrame = null;
      this.debug = null;
      this.ctx?.clearRect(0, 0, this.canvas.width, this.canvas.height);
    }
  }

  paintFrame(frame: Uint8Array): void {
    if (!this.ctx) return;
    const side = Math.round(Math.sqrt(frame.length / 4));
    if (side >= 1 && side * side * 4 === frame.length && typeof document !== 'undefined') {
      const tmp = document.createElement('canvas');
      tmp.width = side;
      tmp.height = side;
      const tctx = tmp.getContext('2d');
      if (tctx) {
        tctx.putImageData(new ImageData(new Uint8ClampedArray(frame), side, side), 0, 0);
        this.ctx.imageSmoothingEnabled = side > SIZE;
        this.ctx.clearRect(0, 0, SIZE, SIZE);
        this.ctx.drawImage(tmp, 0, 0, SIZE, SIZE);
        this.lastFrame = this.ctx.getImageData(0, 0, SIZE, SIZE);
        this.redraw();
      }
    }
  }

  paintDualFrames(left: Uint8Array, right: Uint8Array, side: number): void {
    if (!this.ctx || side < 1 || typeof document === 'undefined') return;
    const expected = side * side * 4;
    if (left.length !== expected || right.length !== expected) return;
    const tmp = document.createElement('canvas');
    tmp.width = side;
    tmp.height = side;
    const tctx = tmp.getContext('2d');
    if (!tctx) return;
    const halfW = Math.floor(SIZE / 2);
    this.ctx.clearRect(0, 0, SIZE, SIZE);
    this.ctx.imageSmoothingEnabled = true;
    tctx.putImageData(new ImageData(new Uint8ClampedArray(left), side, side), 0, 0);
    this.ctx.drawImage(tmp, 0, 0, halfW, SIZE);
    tctx.putImageData(new ImageData(new Uint8ClampedArray(right), side, side), 0, 0);
    this.ctx.drawImage(tmp, halfW, 0, SIZE - halfW, SIZE);
    // Crisp centre divider + L / R corner labels
    this.ctx.fillStyle = 'rgba(34,211,238,0.65)';
    this.ctx.fillRect(halfW - 1, 0, 2, SIZE);
    this.ctx.font = '700 10px ui-monospace, monospace';
    this.ctx.fillStyle = 'rgba(2,6,23,0.72)';
    this.ctx.fillRect(4, 4, 16, 14);
    this.ctx.fillRect(halfW + 4, 4, 16, 14);
    this.ctx.fillStyle = '#38bdf8';
    this.ctx.fillText('L', 9, 14);
    this.ctx.fillStyle = '#facc15';
    this.ctx.fillText('R', halfW + 9, 14);
    this.lastFrame = this.ctx.getImageData(0, 0, SIZE, SIZE);
  }

  paintVisionFrame(frame: Uint8Array, boxes: ReadonlyArray<VisionDetectionBox>): void {
    if (!this.ctx || typeof document === 'undefined') return;
    const side = Math.round(Math.sqrt(frame.length / 4));
    if (side < 1 || side * side * 4 !== frame.length) return;
    const tmp = document.createElement('canvas');
    tmp.width = side;
    tmp.height = side;
    const tctx = tmp.getContext('2d');
    if (!tctx) return;
    tctx.putImageData(new ImageData(new Uint8ClampedArray(frame), side, side), 0, 0);
    this.ctx.clearRect(0, 0, SIZE, SIZE);
    this.ctx.imageSmoothingEnabled = true;
    this.ctx.drawImage(tmp, 0, 0, SIZE, SIZE);

    // Subtle centre crosshair
    this.ctx.strokeStyle = 'rgba(34,211,238,0.28)';
    this.ctx.lineWidth = 1;
    this.ctx.beginPath();
    this.ctx.moveTo(SIZE / 2 - 6, SIZE / 2);
    this.ctx.lineTo(SIZE / 2 + 6, SIZE / 2);
    this.ctx.moveTo(SIZE / 2, SIZE / 2 - 6);
    this.ctx.lineTo(SIZE / 2, SIZE / 2 + 6);
    this.ctx.stroke();

    for (const b of boxes) {
      const bx = Math.max(2, Math.min(SIZE - 8, b.x * SIZE));
      const by = Math.max(2, Math.min(SIZE - 8, b.y * SIZE));
      const bw = Math.max(10, Math.min(SIZE - bx - 2, b.w * SIZE));
      const bh = Math.max(10, Math.min(SIZE - by - 2, b.h * SIZE));
      const col = b.color || '#84cc16';

      this.ctx.strokeStyle = col;
      this.ctx.lineWidth = 1.6;
      this.ctx.strokeRect(bx, by, bw, bh);

      const tag = b.score !== undefined ? `${b.label} ${b.score.toFixed(2)}` : b.label;
      this.ctx.font = '700 9.5px ui-monospace, monospace';
      const tw = Math.ceil(this.ctx.measureText(tag).width) + 8;
      const th = 13;
      const ly = by >= th + 2 ? by - th : by + 2;
      this.ctx.fillStyle = 'rgba(2, 6, 23, 0.82)';
      this.ctx.fillRect(bx, ly, tw, th);
      this.ctx.fillStyle = col;
      this.ctx.fillText(tag, bx + 4, ly + 9.5);
    }

    if (boxes.length === 0) {
      this.ctx.font = '600 9px ui-monospace, monospace';
      this.ctx.fillStyle = 'rgba(2, 6, 23, 0.68)';
      this.ctx.fillRect(4, SIZE - 17, 64, 13);
      this.ctx.fillStyle = '#94a3b8';
      this.ctx.fillText('SCANNING…', 8, SIZE - 7.5);
    }
    this.lastFrame = this.ctx.getImageData(0, 0, SIZE, SIZE);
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
    if (this.mode !== 'policy_l5') return;
    const d = this.debug;
    const scale = SIZE / L5_SIZE;
    if (d?.actualXY) {
      const [x, y] = toPx(d.actualXY);
      ctx.fillStyle = '#10b981';
      ctx.fillRect(Math.round(x * scale) - 2, Math.round(y * scale) - 2, 5, 5);
    }
    if (d?.predictedXY) {
      const [x, y] = toPx(d.predictedXY);
      const px = Math.round(x * scale) + 0.5;
      const py = Math.round(y * scale) + 0.5;
      ctx.strokeStyle = '#06b6d4';
      ctx.lineWidth = 1.5;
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
