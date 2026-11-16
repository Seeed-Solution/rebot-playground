/**
 * Decorative studio, workstation and per-scene props. Props replace raw MuJoCo geoms and are
 * driven 1:1 from geomPos / geomMat each snapshot (anchor geom frame * fixed offset).
 * All content is authored in MuJoCo coordinates (Z up, metres) under the Z-up root group.
 */

import * as THREE from 'three';
import type { GeomMeta, SimSnapshot } from '../adapters/types.ts';
import {
  ResourceBag,
  box,
  canvasTexture,
  cylX,
  cylZ,
  latheZ,
  mesh,
  rbox,
  setGlow,
  std,
  torusZ,
} from './three/resources.ts';

export type SceneKind = 'coffee' | 'pcb' | 'screw' | 'so101' | 'none';

const SCENE_ID_KIND: Record<string, SceneKind> = {
  coffee_kiosk: 'coffee',
  pcb_suction: 'pcb',
  pcb_inspection: 'pcb',
  screw_fastening: 'screw',
  lab_desktop: 'so101',
};

export function detectSceneKind(sceneId: string, metas: GeomMeta[]): SceneKind {
  const names = new Set(metas.map((m) => m.name));
  if (names.has('espresso_column') || names.has('cup')) return 'coffee';
  if (names.has('pcb')) return 'pcb';
  if (names.has('carrier_base') || names.has('screw1_head')) return 'screw';
  if (names.has('feeder_tray') || names.has('target_bin')) return 'so101';
  return SCENE_ID_KIND[sceneId] || 'none';
}

interface Anchor {
  obj: THREE.Object3D;
  geomId: number;
  offset: THREE.Matrix4 | null;
}

interface Table {
  cx: number;
  cy: number;
  hx: number;
  hy: number;
}

const DEFAULT_TABLE: Table = { cx: 0.25, cy: 0, hx: 0.45, hy: 0.5 };
const FLOOR_Z = -0.75;
const TOP_Z = 0;
const SLAB_BOTTOM = -0.036;

function ioOn(io: Record<string, boolean | number>, k: string): boolean | null {
  const v = io[k];
  if (v === true || v === 1) return true;
  if (v === false || v === 0) return false;
  return null;
}

function translation(x: number, y: number, z: number): THREE.Matrix4 {
  return new THREE.Matrix4().makeTranslation(x, y, z);
}

export class SceneVisuals {
  /** Decorative environment (studio + workstation): hidden during policy_cam capture. */
  readonly root = new THREE.Group();
  private readonly studio = new THREE.Group();
  private readonly workstation = new THREE.Group();
  private readonly props = new THREE.Group();
  private readonly shared = new ResourceBag();
  private wsBag = new ResourceBag();
  private propBag = new ResourceBag();
  private textures: Record<string, THREE.Texture> = {};
  private anchors: Anchor[] = [];
  private kind: SceneKind = 'none';
  private tableKey = '';
  private time = 0;

  // dynamic effect handles (per build)
  private brewBar: THREE.MeshStandardMaterial | null = null;
  private stream: THREE.Mesh | null = null;
  private steam: THREE.Sprite[] = [];
  private brewOn = false;
  private cupGeomId = -1;
  private machineOrigin = new THREE.Vector3(0.41, 0.1, 0);
  private buttonHalo: THREE.MeshBasicMaterial | null = null;
  private targetRing: THREE.MeshBasicMaterial | null = null;
  private fixtureLed: THREE.MeshStandardMaterial | null = null;
  private fixtureHalo: THREE.MeshBasicMaterial | null = null;
  private screws: Array<{
    headId: number;
    xy: [number, number];
    z0: number | null;
    done: boolean;
    led: THREE.MeshStandardMaterial;
    halo: THREE.MeshBasicMaterial;
    active: boolean;
  }> = [];
  private lastSimT = -1;

  constructor() {
    this.root.name = 'scene_visuals';
    this.root.add(this.studio, this.workstation, this.props);
    this.buildStudio();
  }

  get sceneKind(): SceneKind {
    return this.kind;
  }

  // ---------------------------------------------------------------- textures (created once)

  private tex(name: string, make: () => THREE.Texture): THREE.Texture {
    let t = this.textures[name];
    if (!t) {
      t = this.shared.tex(make());
      this.textures[name] = t;
    }
    return t;
  }

  private matTexture(t: Table): THREE.Texture {
    return this.tex('esd_mat', () =>
      canvasTexture(1024, 1024, (c, w, h) => {
        const W = t.hx * 2;
        const H = t.hy * 2;
        const px = (x: number): number => ((x - (t.cx - t.hx)) / W) * w;
        const py = (y: number): number => (((t.cy + t.hy) - y) / H) * h;
        const g = c.createLinearGradient(0, 0, w, h);
        g.addColorStop(0, '#1d2733');
        g.addColorStop(1, '#17202b');
        c.fillStyle = g;
        c.fillRect(0, 0, w, h);
        // fine texture speckle
        for (let i = 0; i < 9000; i++) {
          c.fillStyle = `rgba(255,255,255,${Math.random() * 0.025})`;
          c.fillRect(Math.random() * w, Math.random() * h, 1.5, 1.5);
        }
        const line = (x0: number, y0: number, x1: number, y1: number): void => {
          c.beginPath();
          c.moveTo(px(x0), py(y0));
          c.lineTo(px(x1), py(y1));
          c.stroke();
        };
        const x0 = t.cx - t.hx;
        const x1 = t.cx + t.hx;
        const y0 = t.cy - t.hy;
        const y1 = t.cy + t.hy;
        c.lineWidth = 1;
        c.strokeStyle = 'rgba(148,180,210,0.07)';
        for (let x = Math.ceil(x0 / 0.025) * 0.025; x < x1; x += 0.025) line(x, y0, x, y1);
        for (let y = Math.ceil(y0 / 0.025) * 0.025; y < y1; y += 0.025) line(x0, y, x1, y);
        c.lineWidth = 1.6;
        c.strokeStyle = 'rgba(148,180,210,0.14)';
        for (let x = Math.ceil(x0 / 0.1) * 0.1; x < x1; x += 0.1) line(x, y0, x, y1);
        for (let y = Math.ceil(y0 / 0.1) * 0.1; y < y1; y += 0.1) line(x0, y, x1, y);
        // reach arc around the robot base
        const rpx = (0.45 / W) * w;
        c.setLineDash([14, 10]);
        c.lineWidth = 3;
        c.strokeStyle = 'rgba(140,192,32,0.38)';
        c.beginPath();
        c.arc(px(0), py(0), rpx, -Math.PI / 2, Math.PI / 2);
        c.stroke();
        c.setLineDash([]);
        // robot base crosshair + bolt circle
        c.strokeStyle = 'rgba(163,230,53,0.55)';
        c.lineWidth = 2.5;
        c.beginPath();
        c.arc(px(0), py(0), (0.105 / W) * w, 0, Math.PI * 2);
        c.stroke();
        line(-0.13, 0, -0.11, 0);
        line(0.11, 0, 0.13, 0);
        line(0, 0.11, 0, 0.13);
        line(0, -0.13, 0, -0.11);
        // hazard border band
        const band = 18;
        c.save();
        c.beginPath();
        c.rect(0, 0, w, h);
        c.rect(band, band, w - 2 * band, h - 2 * band);
        c.clip('evenodd');
        for (let k = -h; k < w + h; k += 36) {
          c.fillStyle = 'rgba(234,179,8,0.55)';
          c.beginPath();
          c.moveTo(k, 0);
          c.lineTo(k + 18, 0);
          c.lineTo(k + 18 - h, h);
          c.lineTo(k - h, h);
          c.closePath();
          c.fill();
        }
        c.restore();
        // corner registration marks
        c.strokeStyle = 'rgba(226,232,240,0.35)';
        c.lineWidth = 3;
        for (const [cx, cy, sx, sy] of [
          [band + 14, band + 14, 1, 1],
          [w - band - 14, band + 14, -1, 1],
          [band + 14, h - band - 14, 1, -1],
          [w - band - 14, h - band - 14, -1, -1],
        ]) {
          c.beginPath();
          c.moveTo(cx, cy + sy * 40);
          c.lineTo(cx, cy);
          c.lineTo(cx + sx * 40, cy);
          c.stroke();
        }
        c.fillStyle = 'rgba(203,213,225,0.32)';
        c.font = '600 22px ui-monospace, Menlo, monospace';
        c.fillText('reBot CYCLOPS  ·  ESD PROTECTED WORK AREA', band + 30, h - band - 26);
      })
    );
  }

  private brushedTexture(): THREE.Texture {
    return this.tex('brushed', () =>
      canvasTexture(
        256,
        256,
        (c, w, h) => {
          c.fillStyle = '#b9c0c8';
          c.fillRect(0, 0, w, h);
          for (let i = 0; i < 1400; i++) {
            const v = 150 + Math.random() * 90;
            c.fillStyle = `rgba(${v},${v + 4},${v + 8},0.35)`;
            c.fillRect(0, Math.random() * h, w, Math.random() * 1.2 + 0.3);
          }
        },
        { repeat: [4, 1] }
      )
    );
  }

  private stripeTexture(): THREE.Texture {
    return this.tex('stripe', () =>
      canvasTexture(
        256,
        32,
        (c, w, h) => {
          c.fillStyle = '#111317';
          c.fillRect(0, 0, w, h);
          c.fillStyle = '#facc15';
          for (let k = -h; k < w + h; k += 32) {
            c.beginPath();
            c.moveTo(k, 0);
            c.lineTo(k + 16, 0);
            c.lineTo(k + 16 - h, h);
            c.lineTo(k - h, h);
            c.closePath();
            c.fill();
          }
        },
        { repeat: [2, 1] }
      )
    );
  }

  private ribTexture(): THREE.Texture {
    return this.tex('ribs', () =>
      canvasTexture(
        128,
        128,
        (c, w, h) => {
          c.fillStyle = '#ffffff';
          c.fillRect(0, 0, w, h);
          for (let y = 0; y < h; y += 16) {
            const g = c.createLinearGradient(0, y, 0, y + 16);
            g.addColorStop(0, '#9aa0a8');
            g.addColorStop(0.5, '#ffffff');
            g.addColorStop(1, '#9aa0a8');
            c.fillStyle = g;
            c.fillRect(0, y, w, 16);
          }
        },
        { repeat: [1, 6] }
      )
    );
  }

  private sleeveTexture(): THREE.Texture {
    return this.tex('sleeve', () =>
      canvasTexture(512, 128, (c, w, h) => {
        c.fillStyle = '#b07a46';
        c.fillRect(0, 0, w, h);
        for (let x = 0; x < w; x += 6) {
          c.fillStyle = 'rgba(70,40,15,0.22)';
          c.fillRect(x, 0, 2, h);
        }
        for (const cx of [w * 0.25, w * 0.75]) {
          c.fillStyle = '#f5efe6';
          c.beginPath();
          c.arc(cx, h / 2, 40, 0, Math.PI * 2);
          c.fill();
          c.strokeStyle = '#3f2a17';
          c.lineWidth = 5;
          c.beginPath();
          c.arc(cx, h / 2, 33, 0, Math.PI * 2);
          c.stroke();
          c.fillStyle = '#3f2a17';
          c.font = '700 18px Georgia, serif';
          c.textAlign = 'center';
          c.fillText('ReBot', cx, h / 2 - 2);
          c.font = 'italic 600 15px Georgia, serif';
          c.fillText('Café', cx, h / 2 + 17);
        }
      })
    );
  }

  private pcbTexture(): THREE.Texture {
    return this.tex('pcb', () =>
      canvasTexture(512, 384, (c, w, h) => {
        c.fillStyle = '#148232';
        c.fillRect(0, 0, w, h);
        // faint traces (low contrast so the green-excess centroid is unaffected visually)
        c.strokeStyle = 'rgba(40,170,80,0.55)';
        c.lineWidth = 4;
        for (let i = 0; i < 14; i++) {
          const y = 30 + i * 24;
          c.beginPath();
          c.moveTo(40, y);
          c.lineTo(180 + (i % 3) * 30, y);
          c.lineTo(220 + (i % 3) * 30, y + 20);
          c.lineTo(440, y + 20);
          c.stroke();
        }
        c.strokeStyle = 'rgba(210,235,215,0.22)';
        c.lineWidth = 2;
        c.strokeRect(150, 120, 120, 120);
        c.fillStyle = 'rgba(210,235,215,0.24)';
        c.font = '600 20px ui-monospace, monospace';
        c.fillText('RB-CYC v1.2', 40, h - 24);
        c.fillText('U1', 152, 112);
        // copper corner pads
        c.fillStyle = '#d6a347';
        for (const [x, y] of [[22, 22], [w - 70, 22], [22, h - 22], [w - 70, h - 22]]) {
          c.beginPath();
          c.arc(x, y, 12, 0, Math.PI * 2);
          c.fill();
        }
        // ENIG edge fingers (+x edge)
        c.fillStyle = '#e8c35a';
        for (let y = 50; y < h - 50; y += 18) c.fillRect(w - 34, y, 34, 11);
      })
    );
  }

  private glowTexture(): THREE.Texture {
    return this.tex('glow', () =>
      canvasTexture(128, 128, (c, w, h) => {
        const g = c.createRadialGradient(w / 2, h / 2, 0, w / 2, h / 2, w / 2);
        g.addColorStop(0, 'rgba(255,255,255,0.9)');
        g.addColorStop(0.4, 'rgba(255,255,255,0.35)');
        g.addColorStop(1, 'rgba(255,255,255,0)');
        c.fillStyle = g;
        c.fillRect(0, 0, w, h);
      })
    );
  }

  private dialTexture(): THREE.Texture {
    return this.tex('dial', () =>
      canvasTexture(128, 128, (c, w, h) => {
        c.fillStyle = '#f4f1ea';
        c.beginPath();
        c.arc(w / 2, h / 2, 62, 0, Math.PI * 2);
        c.fill();
        c.strokeStyle = '#1f2937';
        c.lineWidth = 3;
        for (let i = 0; i <= 10; i++) {
          const a = Math.PI * 0.75 + (i / 10) * Math.PI * 1.5;
          c.beginPath();
          c.moveTo(w / 2 + Math.cos(a) * 46, h / 2 + Math.sin(a) * 46);
          c.lineTo(w / 2 + Math.cos(a) * 56, h / 2 + Math.sin(a) * 56);
          c.stroke();
        }
        c.strokeStyle = '#16a34a';
        c.lineWidth = 6;
        c.beginPath();
        c.arc(w / 2, h / 2, 51, Math.PI * 1.55, Math.PI * 1.95);
        c.stroke();
        c.strokeStyle = '#b91c1c';
        c.lineWidth = 3;
        c.beginPath();
        c.moveTo(w / 2, h / 2);
        c.lineTo(w / 2 + Math.cos(Math.PI * 1.75) * 44, h / 2 + Math.sin(Math.PI * 1.75) * 44);
        c.stroke();
        c.fillStyle = '#111';
        c.font = '600 13px sans-serif';
        c.textAlign = 'center';
        c.fillText('BAR', w / 2, h / 2 + 30);
      })
    );
  }

  private timerTexture(): THREE.Texture {
    return this.tex('timer', () =>
      canvasTexture(128, 64, (c, w, h) => {
        c.fillStyle = '#05070a';
        c.fillRect(0, 0, w, h);
        c.fillStyle = '#7dd3fc';
        c.font = '700 34px ui-monospace, monospace';
        c.textAlign = 'center';
        c.textBaseline = 'middle';
        c.fillText('25.0s', w / 2, h / 2 + 2);
      })
    );
  }

  // ---------------------------------------------------------------- studio

  private buildStudio(): void {
    const b = this.shared;
    // floor in MuJoCo z = FLOOR_Z: dark polished epoxy with a soft spotlight pool
    const floorTex = b.tex(
      canvasTexture(512, 512, (c, w, h) => {
        const g = c.createRadialGradient(w / 2, h / 2, 10, w / 2, h / 2, w / 2);
        g.addColorStop(0, '#1a222d');
        g.addColorStop(0.5, '#0f151d');
        g.addColorStop(1, '#0a0e14');
        c.fillStyle = g;
        c.fillRect(0, 0, w, h);
        c.strokeStyle = 'rgba(255,255,255,0.03)';
        for (let i = 0; i <= 16; i++) {
          c.beginPath();
          c.moveTo((i / 16) * w, 0);
          c.lineTo((i / 16) * w, h);
          c.moveTo(0, (i / 16) * h);
          c.lineTo(w, (i / 16) * h);
          c.stroke();
        }
      })
    );
    const floor = mesh(
      b.geo(new THREE.CircleGeometry(6, 64)),
      b.mat(std(0xffffff, 0.0, 0.78, { map: floorTex, envMapIntensity: 0.25 })),
      0.25,
      0,
      FLOOR_Z,
      false
    );
    floor.receiveShadow = true;
    this.studio.add(floor);
  }

  // ---------------------------------------------------------------- workstation

  private buildWorkstation(t: Table): void {
    const key = `${t.cx},${t.cy},${t.hx},${t.hy}`;
    if (key === this.tableKey) return;
    this.tableKey = key;
    this.workstation.clear();
    this.wsBag.dispose();
    this.wsBag = new ResourceBag();
    const b = this.wsBag;
    const brushed = this.brushedTexture();
    const alu = b.mat(std(0xc5ccd4, 0.86, 0.26, { map: brushed, roughnessMap: brushed }));
    const aluDark = b.mat(std(0x2b3139, 0.7, 0.35));
    const blackAnod = b.mat(std(0x16191e, 0.65, 0.3));
    const slab = b.mat(std(0x252b33, 0.4, 0.5));
    const W = t.hx * 2;
    const H = t.hy * 2;
    const rail = 0.03;
    const ws = this.workstation;
    // slab core
    ws.add(mesh(b.geo(box(W - 0.01, H - 0.01, 0.028)), slab, t.cx, t.cy, -0.02));
    // chamfered ESD mat + printed top
    const mat = mesh(
      b.geo(rbox(W - 2 * rail + 0.004, H - 2 * rail + 0.004, 0.008, 0.003, 2)),
      b.mat(std(0x1b232d, 0.05, 0.85)),
      t.cx,
      t.cy,
      -0.0045
    );
    ws.add(mat);
    const top = mesh(
      b.geo(new THREE.PlaneGeometry(W - 2 * rail, H - 2 * rail)),
      b.mat(std(0xffffff, 0.04, 0.82, { map: this.matTexture(t) })),
      t.cx,
      t.cy,
      TOP_Z - 0.0002,
      false
    );
    top.receiveShadow = true;
    ws.add(top);
    // T-slot perimeter rails (top slightly below the worktop so the mat sits proud)
    const railH = 0.036;
    const rz = SLAB_BOTTOM + railH / 2 - 0.0015;
    const grooveMat = b.mat(std(0x0e1116, 0.4, 0.6));
    for (const s of [-1, 1]) {
      ws.add(mesh(b.geo(rbox(W, rail, railH, 0.002)), alu, t.cx, t.cy + s * (t.hy - rail / 2), rz));
      ws.add(mesh(b.geo(box(W - 0.004, 0.002, 0.008)), grooveMat, t.cx, t.cy + s * (t.hy + 0.0002), rz, false));
      ws.add(mesh(b.geo(rbox(rail, H - 2 * rail, railH, 0.002)), alu, t.cx + s * (t.hx - rail / 2), t.cy, rz));
      ws.add(mesh(b.geo(box(0.002, H - 2 * rail, 0.008)), grooveMat, t.cx + s * (t.hx + 0.0002), t.cy, rz, false));
    }
    // legs, stretchers and corner gussets
    const legH = SLAB_BOTTOM - FLOOR_Z;
    const legGeo = b.geo(rbox(0.045, 0.045, legH, 0.003));
    const gus = new THREE.Shape();
    gus.moveTo(0, 0);
    gus.lineTo(0.09, 0);
    gus.lineTo(0, -0.09);
    gus.closePath();
    const gusGeo = b.geo(new THREE.ExtrudeGeometry(gus, { depth: 0.006, bevelEnabled: false }));
    const stretchZ = FLOOR_Z + 0.12;
    for (const sx of [-1, 1]) {
      for (const sy of [-1, 1]) {
        const lx = t.cx + sx * (t.hx - 0.04);
        const ly = t.cy + sy * (t.hy - 0.04);
        ws.add(mesh(legGeo, alu, lx, ly, SLAB_BOTTOM - legH / 2));
        ws.add(mesh(b.geo(rbox(0.07, 0.07, 0.01, 0.003)), blackAnod, lx, ly, FLOOR_Z + 0.005));
        // gussets in the two vertical planes of the corner
        const g1 = mesh(gusGeo, aluDark, lx - sx * 0.0225, ly, SLAB_BOTTOM);
        g1.rotation.set(Math.PI / 2, sx > 0 ? Math.PI : 0, 0);
        g1.position.x = lx - sx * 0.02;
        ws.add(g1);
        const g2 = mesh(gusGeo, aluDark, lx, ly - sy * 0.02, SLAB_BOTTOM);
        g2.rotation.set(Math.PI / 2, sy > 0 ? -Math.PI / 2 : Math.PI / 2, 0);
        ws.add(g2);
      }
      ws.add(mesh(b.geo(box(W - 0.08, 0.03, 0.03)), alu, t.cx, t.cy + sx * (t.hy - 0.04), stretchZ));
      ws.add(mesh(b.geo(box(0.03, H - 0.08, 0.03)), alu, t.cx + sx * (t.hx - 0.04), t.cy, stretchZ));
    }
    // robot mounting flange under base_link (0,0,0) + pedestal column below the slab
    ws.add(mesh(b.geo(cylZ(0.092, 0.095, 0.005, 64)), blackAnod, 0, 0, -0.0015));
    const boltGeo = b.geo(cylZ(0.0045, 0.0045, 0.003, 6));
    const boltMat = b.mat(std(0x9aa3ad, 0.9, 0.25));
    for (let i = 0; i < 8; i++) {
      const a = (i / 8) * Math.PI * 2 + Math.PI / 8;
      ws.add(mesh(boltGeo, boltMat, Math.cos(a) * 0.082, Math.sin(a) * 0.082, 0.002, false));
    }
    const colH = SLAB_BOTTOM - FLOOR_Z;
    ws.add(mesh(b.geo(cylZ(0.055, 0.055, colH, 40)), blackAnod, 0, 0, SLAB_BOTTOM - colH / 2));
    ws.add(mesh(b.geo(cylZ(0.1, 0.1, 0.02, 48)), blackAnod, 0, 0, FLOOR_Z + 0.01));
    ws.add(mesh(b.geo(cylZ(0.075, 0.075, 0.012, 48)), alu, 0, 0, SLAB_BOTTOM - 0.006));
  }

  // ---------------------------------------------------------------- rebuild

  /** Rebuilds props for the scene; returns the geom ids whose raw MuJoCo mesh must be hidden. */
  rebuild(sceneId: string, metas: GeomMeta[]): Set<number> {
    this.clearProps();
    this.kind = detectSceneKind(sceneId, metas);
    const byName = new Map<string, GeomMeta>();
    for (const m of metas) if (m.name && !byName.has(m.name)) byName.set(m.name, m);
    const hidden = new Set<number>();
    const hide = (...names: string[]): void => {
      for (const n of names) {
        const m = byName.get(n);
        if (m) hidden.add(m.id);
      }
    };
    const table = byName.get('table');
    const t: Table = table
      ? {
          cx: table.pos?.[0] ?? DEFAULT_TABLE.cx,
          cy: table.pos?.[1] ?? DEFAULT_TABLE.cy,
          hx: table.size[0] || DEFAULT_TABLE.hx,
          hy: table.size[1] || DEFAULT_TABLE.hy,
        }
      : DEFAULT_TABLE;
    this.buildWorkstation(t);
    hide('table');
    for (const m of metas) if (m.type === 0 || m.name === 'floor') hidden.add(m.id);

    const ctx = { byName, hide };
    if (this.kind === 'coffee') this.buildCoffee(ctx);
    else if (this.kind === 'pcb') this.buildPcb(ctx);
    else if (this.kind === 'screw') this.buildScrew(ctx);
    else if (this.kind === 'so101') this.buildSo101(ctx);
    return hidden;
  }

  private anchor(obj: THREE.Object3D, meta: GeomMeta | undefined, offset: THREE.Matrix4 | null = null): void {
    if (!meta) return;
    obj.matrixAutoUpdate = false;
    const p = meta.pos ?? [0, 0, 0];
    obj.matrix.makeTranslation(p[0], p[1], p[2]);
    if (offset) obj.matrix.multiply(offset);
    obj.matrixWorldNeedsUpdate = true;
    this.props.add(obj);
    this.anchors.push({ obj, geomId: meta.id, offset });
  }

  private clearProps(): void {
    this.props.clear();
    this.propBag.dispose();
    this.propBag = new ResourceBag();
    this.anchors = [];
    this.brewBar = null;
    this.stream = null;
    this.steam = [];
    this.cupGeomId = -1;
    this.buttonHalo = null;
    this.targetRing = null;
    this.fixtureLed = null;
    this.fixtureHalo = null;
    this.screws = [];
    this.brewOn = false;
    this.lastSimT = -1;
  }

  // ---------------------------------------------------------------- coffee kiosk

  private buildCoffee(ctx: { byName: Map<string, GeomMeta>; hide: (...n: string[]) => void }): void {
    const { byName, hide } = ctx;
    const b = this.propBag;
    const steel = b.mat(std(0xd3d8de, 0.88, 0.24, { map: this.brushedTexture() }));
    const obsidian = b.mat(std(0x15181d, 0.35, 0.5));
    const copper = b.mat(std(0xc77d4a, 0.92, 0.28));
    const chrome = b.mat(std(0xf1f4f7, 0.98, 0.06));
    const black = b.mat(std(0x0c0e11, 0.4, 0.45));
    const ceramic = b.mat(new THREE.MeshPhysicalMaterial({ color: 0xf8f6f1, roughness: 0.25, clearcoat: 0.8 }));

    // ---- espresso machine (body frame origin = espresso_machine (0.41, 0.10, 0))
    const column = byName.get('espresso_column');
    if (column) {
      hide('espresso_column', 'espresso_head', 'espresso_spout', 'drip_tray', 'brew_led');
      const p = column.pos ?? [0.41, 0.1, 0.12];
      this.machineOrigin.set(p[0], p[1], p[2] - 0.12);
      const m = new THREE.Group();
      // housing (column envelope x +-0.04, y +-0.065, z 0..0.24)
      m.add(mesh(b.geo(rbox(0.08, 0.124, 0.24, 0.008, 3)), obsidian, 0, 0, 0.12));
      // beveled stainless side panels with vent louvers
      const panelGeo = b.geo(rbox(0.07, 0.004, 0.2, 0.0018, 2));
      const louverGeo = b.geo(rbox(0.04, 0.0016, 0.0035, 0.0007, 1));
      for (const s of [-1, 1]) {
        m.add(mesh(panelGeo, steel, 0.002, s * 0.0635, 0.115));
        for (let i = 0; i < 6; i++) m.add(mesh(louverGeo, black, 0.006, s * 0.0657, 0.04 + i * 0.011, false));
      }
      // copper trim strip
      m.add(mesh(b.geo(box(0.082, 0.126, 0.004)), copper, 0, 0, 0.212));
      // top cup-warming rail + mini ceramic cups
      m.add(mesh(b.geo(rbox(0.078, 0.12, 0.004, 0.0015)), steel, 0, 0, 0.242));
      const railGeo = b.geo(cylX(0.0016, 0.0016, 0.076, 10));
      for (const s of [-1, 1]) m.add(mesh(railGeo, chrome, 0, s * 0.058, 0.252, false));
      const postGeo = b.geo(cylZ(0.0016, 0.0016, 0.01, 8));
      for (const sx of [-1, 1]) for (const sy of [-1, 1]) m.add(mesh(postGeo, chrome, sx * 0.036, sy * 0.058, 0.247, false));
      const miniCup = b.geo(latheZ([[0.0001, 0], [0.008, 0], [0.0105, 0.004], [0.011, 0.014], [0.0098, 0.014], [0.0094, 0.004], [0.0001, 0.003]], 24));
      for (const [x, y] of [[-0.012, -0.03], [0.014, -0.004], [-0.01, 0.026]]) m.add(mesh(miniCup, ceramic, x, y, 0.244));
      // brewing hood (head envelope x -0.10..-0.01, y +-0.05, z 0.13..0.18)
      m.add(mesh(b.geo(rbox(0.09, 0.1, 0.05, 0.007, 3)), steel, -0.055, 0, 0.155));
      m.add(mesh(b.geo(box(0.002, 0.1, 0.004)), copper, -0.1, 0, 0.178, false));
      // analog boiler gauge + digital shot timer on the fascia facing the robot (x = -0.10)
      const gauge = new THREE.Group();
      gauge.add(mesh(b.geo(cylX(0.0125, 0.0125, 0.004, 32)), chrome, 0, 0, 0, false));
      const face = mesh(b.geo(new THREE.CircleGeometry(0.0105, 32)), b.mat(new THREE.MeshBasicMaterial({ map: this.dialTexture() })), -0.0021, 0, 0, false);
      face.rotation.set(0, -Math.PI / 2, -Math.PI / 2);
      gauge.add(face);
      gauge.position.set(-0.1, -0.026, 0.16);
      m.add(gauge);
      const timer = mesh(b.geo(rbox(0.004, 0.026, 0.013, 0.0012)), black, -0.1, 0.024, 0.16, false);
      m.add(timer);
      const timerFace = mesh(
        b.geo(new THREE.PlaneGeometry(0.022, 0.011)),
        b.mat(new THREE.MeshBasicMaterial({ map: this.timerTexture(), toneMapped: false })),
        -0.1022,
        0.024,
        0.16,
        false
      );
      timerFace.rotation.set(Math.PI / 2, -Math.PI / 2, 0);
      m.add(timerFace);
      // emissive brew light bar (io.brew_led)
      this.brewBar = b.mat(std(0x1a0b0b, 0.1, 0.3, { emissive: new THREE.Color(0xef4444), emissiveIntensity: 0.6 }));
      m.add(mesh(b.geo(rbox(0.003, 0.07, 0.004, 0.0012)), this.brewBar, -0.1005, 0, 0.137, false));
      // chrome E61 group head at (-0.055, 0, 0.155) dropping below the hood
      m.add(mesh(b.geo(cylZ(0.02, 0.023, 0.014, 40)), chrome, -0.06, 0, 0.124));
      m.add(mesh(b.geo(torusZ(0.022, 0.002, 40)), chrome, -0.06, 0, 0.131, false));
      // portafilter: basket + handle angled toward +Y (away from the -Y approach)
      m.add(mesh(b.geo(cylZ(0.022, 0.019, 0.01, 40)), chrome, -0.07, 0, 0.112));
      const handle = new THREE.Group();
      const arm = mesh(b.geo(new THREE.CylinderGeometry(0.0045, 0.006, 0.065, 16)), black, 0, 0.032, 0);
      handle.add(arm);
      handle.add(mesh(b.geo(new THREE.SphereGeometry(0.0062, 16, 12)), black, 0, 0.065, 0, false));
      handle.position.set(-0.07, 0.018, 0.112);
      handle.rotation.set(-0.18, 0, 0.28);
      m.add(handle);
      // twin spouts around (-0.080, 0, 0.122)
      const spoutGeo = b.geo(cylZ(0.0032, 0.0022, 0.008, 12));
      for (const y of [-0.0065, 0.0065]) m.add(mesh(spoutGeo, chrome, -0.08, y, 0.103, false));
      // extraction stream (scaled each frame)
      const streamMat = b.mat(
        new THREE.MeshStandardMaterial({ color: 0x8a4b14, emissive: new THREE.Color(0x5a2a06), emissiveIntensity: 0.6, transparent: true, opacity: 0.85, roughness: 0.2 })
      );
      this.stream = mesh(b.geo(cylZ(0.0016, 0.0012, 1, 10, true).translate(0, 0, -0.5)), streamMat, -0.08, 0, 0.099, false);
      this.stream.visible = false;
      m.add(this.stream);
      // slotted drip tray grate over the sump at (-0.10, 0, 0.004)
      m.add(mesh(b.geo(rbox(0.11, 0.12, 0.006, 0.002)), black, -0.1, 0, 0.003));
      const barGeo = b.geo(box(0.1, 0.004, 0.002));
      for (let i = 0; i < 11; i++) m.add(mesh(barGeo, steel, -0.1, -0.05 + i * 0.01, 0.007, false));
      m.add(mesh(b.geo(box(0.004, 0.116, 0.003)), steel, -0.153, 0, 0.0065, false));
      // steam sprites (rise from the cup under the group head while brewing)
      const steamMat = new THREE.SpriteMaterial({ map: this.glowTexture(), color: 0xe2e8f0, transparent: true, opacity: 0, depthWrite: false });
      for (let i = 0; i < 6; i++) {
        const sm = b.mat(steamMat.clone());
        const s = new THREE.Sprite(sm);
        s.scale.set(0.03, 0.03, 0.03);
        s.visible = false;
        m.add(s);
        this.steam.push(s);
      }
      steamMat.dispose();
      this.anchor(m, column, translation(0, 0, -0.12));
    }

    // ---- brew button console + dynamic cap
    const post = byName.get('btn_post');
    if (post) {
      hide('btn_post', 'btn_housing');
      const g = new THREE.Group();
      const alu = b.mat(std(0xb8c0c9, 0.86, 0.22, { map: this.brushedTexture() }));
      g.add(mesh(b.geo(rbox(0.06, 0.06, 0.08, 0.006, 3)), alu, 0, 0, 0.04));
      g.add(mesh(b.geo(rbox(0.05, 0.05, 0.016, 0.004, 2)), obsidian, 0, 0, 0.088));
      this.buttonHalo = b.mat(new THREE.MeshBasicMaterial({ color: 0x22d3ee, transparent: true, opacity: 0.9, toneMapped: false }));
      g.add(mesh(b.geo(new THREE.RingGeometry(0.021, 0.0235, 40)), this.buttonHalo, 0, 0, 0.0962, false));
      this.anchor(g, post, translation(0, 0, -0.04));
    }
    const cap = byName.get('brew_btn_cap');
    if (cap) {
      hide('brew_btn_cap');
      const g = new THREE.Group();
      const red = b.mat(new THREE.MeshPhysicalMaterial({ color: 0xd9381e, roughness: 0.18, clearcoat: 1, clearcoatRoughness: 0.05 }));
      g.add(mesh(b.geo(cylZ(0.019, 0.02, 0.01, 40)), red, 0, 0, -0.002));
      const dome = new THREE.SphereGeometry(0.0195, 32, 12, 0, Math.PI * 2, 0, Math.PI / 2);
      dome.rotateX(Math.PI / 2);
      dome.scale(1, 1, 0.3);
      g.add(mesh(b.geo(dome), red, 0, 0, 0.003));
      this.anchor(g, cap);
    }

    // ---- tapered paper cup (cup geom frame = cylinder centre, height 0.07)
    const cup = byName.get('cup');
    if (cup) {
      hide('cup', 'coffee_top');
      this.cupGeomId = cup.id;
      const g = new THREE.Group();
      const paper = b.mat(std(0xf7f5f0, 0, 0.62, { side: THREE.DoubleSide }));
      const hz = 0.035;
      const rb = 0.019;
      const rt = 0.025;
      const r = (z: number): number => rb + ((z + hz) / (2 * hz)) * (rt - rb);
      g.add(mesh(b.geo(latheZ([[0.0001, -hz], [rb, -hz], [rt, hz]], 40)), paper));
      g.add(mesh(b.geo(latheZ([[rt - 0.0012, hz - 0.0005], [rb - 0.0012, -hz + 0.002], [0.0001, -hz + 0.002]], 40)), paper, 0, 0, 0, false));
      g.add(mesh(b.geo(torusZ(rt, 0.0014, 40)), paper, 0, 0, hz, false));
      const sleeve = b.mat(std(0xffffff, 0, 0.8, { map: this.sleeveTexture(), bumpMap: this.ribTexture(), bumpScale: 0.6 }));
      const z0 = -0.016;
      const z1 = 0.018;
      g.add(mesh(b.geo(cylZ(r(z1) + 0.0012, r(z0) + 0.0012, z1 - z0, 48, true)), sleeve, 0, 0, (z0 + z1) / 2, false));
      const coffee = b.mat(std(0x2b1408, 0, 0.25));
      g.add(mesh(b.geo(new THREE.CircleGeometry(rt - 0.0016, 40)), coffee, 0, 0, hz - 0.004, false));
      const crema = b.mat(std(0xc08a4e, 0, 0.4));
      g.add(mesh(b.geo(new THREE.RingGeometry(0.008, 0.0215, 40)), crema, 0, 0, hz - 0.0038, false));
      this.anchor(g, cup);
    }

    // ---- pickup mat with glowing target ring
    const pmat = byName.get('pickup_mat');
    if (pmat) {
      hide('pickup_mat');
      const sx = (pmat.size[0] || 0.065) * 2;
      const sy = (pmat.size[1] || 0.065) * 2;
      const g = new THREE.Group();
      const sil = b.mat(std(0x1e2733, 0, 0.75, { bumpMap: this.ribTexture(), bumpScale: 0.5 }));
      g.add(mesh(b.geo(rbox(sx, sy, 0.003, 0.0012)), sil, 0, 0, 0.0005));
      this.targetRing = b.mat(new THREE.MeshBasicMaterial({ color: 0x22d3ee, transparent: true, opacity: 0.85, toneMapped: false, side: THREE.DoubleSide }));
      g.add(mesh(b.geo(new THREE.RingGeometry(0.03, 0.034, 48)), this.targetRing, 0, 0, 0.0022, false));
      g.add(mesh(b.geo(new THREE.RingGeometry(0.046, 0.0475, 48)), this.targetRing, 0, 0, 0.0022, false));
      this.anchor(g, pmat);
    }

    // ---- fluted metallic coffee pod
    const pod = byName.get('pod');
    if (pod) {
      hide('pod');
      const R = pod.size[0] || 0.016;
      const hh = pod.size[1] || 0.015;
      const lathe = latheZ([[0.0001, -hh], [R * 0.78, -hh], [R * 0.95, hh * 0.7], [R * 1.02, hh * 0.78], [R * 1.02, hh], [0.0001, hh]], 48);
      const pos = lathe.getAttribute('position');
      for (let i = 0; i < pos.count; i++) {
        const x = pos.getX(i);
        const y = pos.getY(i);
        const z = pos.getZ(i);
        if (z > hh * 0.75) continue;
        const k = 1 + 0.045 * Math.cos(16 * Math.atan2(y, x));
        pos.setXYZ(i, x * k, y * k, z);
      }
      lathe.computeVertexNormals();
      const g = new THREE.Group();
      g.add(mesh(b.geo(lathe), b.mat(std(0xa0522d, 0.9, 0.3))));
      g.add(mesh(b.geo(new THREE.CircleGeometry(R * 0.98, 40)), b.mat(std(0xd8dde3, 0.95, 0.2)), 0, 0, hh + 0.0002, false));
      this.anchor(g, pod);
    }
  }

  // ---------------------------------------------------------------- PCB cells

  private buildPcb(ctx: { byName: Map<string, GeomMeta>; hide: (...n: string[]) => void }): void {
    const { byName, hide } = ctx;
    const b = this.propBag;
    const esdBlack = b.mat(std(0x1c2129, 0.05, 0.7, { bumpMap: this.ribTexture(), bumpScale: 0.4 }));
    const alu = b.mat(std(0xbfc6ce, 0.86, 0.24, { map: this.brushedTexture() }));
    const anodDark = b.mat(std(0x2c333d, 0.72, 0.3));

    const pcb = byName.get('pcb');
    if (pcb) {
      hide('pcb', 'pcb_connector');
      const [hx, hy, hz] = [pcb.size[0] || 0.03, pcb.size[1] || 0.022, pcb.size[2] || 0.003];
      const g = new THREE.Group();
      const edge = b.mat(std(0x0f5f25, 0.1, 0.45));
      const top = b.mat(std(0xffffff, 0.15, 0.38, { map: this.pcbTexture() }));
      const mats = [edge, edge, edge, edge, top, edge];
      g.add(new THREE.Mesh(b.geo(box(hx * 2, hy * 2, hz * 2)), mats));
      const ic = b.mat(std(0x15171a, 0.2, 0.5));
      g.add(mesh(b.geo(rbox(0.013, 0.013, 0.0016, 0.0005)), ic, -0.002, 0.0, hz + 0.0008, false));
      g.add(mesh(b.geo(rbox(0.008, 0.005, 0.0012, 0.0004)), ic, -0.018, 0.01, hz + 0.0006, false));
      const gold = b.mat(std(0xe8c35a, 1, 0.22));
      for (let i = 0; i < 6; i++) g.add(mesh(b.geo(box(0.004, 0.0035, 0.0003)), gold, hx - 0.002, -0.0125 + i * 0.005, hz + 0.0002, false));
      this.anchor(g, pcb);
    }

    const wall = byName.get('divider_wall');
    if (wall) {
      hide('divider_wall');
      const [hx, hy, hz] = [wall.size[0], wall.size[1], wall.size[2]];
      const g = new THREE.Group();
      const railH = 0.008;
      g.add(mesh(b.geo(rbox(hx * 2, hy * 2, railH, 0.0015)), alu, 0, 0, -hz + railH / 2));
      const stanGeo = b.geo(rbox(0.008, hy * 2, hz * 2 - railH, 0.0012));
      for (const x of [-hx + 0.004, 0, hx - 0.004]) g.add(mesh(stanGeo, anodDark, x, 0, railH / 2));
      const pc = b.mat(new THREE.MeshPhysicalMaterial({ color: 0x9fd4ff, roughness: 0.08, transparent: true, opacity: 0.32, clearcoat: 1, depthWrite: false }));
      g.add(mesh(b.geo(box(hx * 2 - 0.016, hy * 1.2, hz * 2 - railH - 0.005)), pc, 0, 0, railH / 2 - 0.0025, false));
      const stripe = b.mat(std(0xffffff, 0.1, 0.5, { map: this.stripeTexture() }));
      g.add(mesh(b.geo(box(hx * 2, hy * 2 + 0.0004, 0.005)), stripe, 0, 0, hz - 0.0025, false));
      this.anchor(g, wall);
    }

    const fbase = byName.get('fixture_base');
    if (fbase) {
      const led = byName.get('test_pass_led') || byName.get('fixture_led');
      const pad = byName.get('fixture_pad');
      hide('fixture_base', 'fixture_pad', 'test_pass_led', 'fixture_led');
      const [hx, hy, hz] = [fbase.size[0], fbase.size[1], fbase.size[2]];
      const bp = fbase.pos ?? [0, 0, 0];
      const g = new THREE.Group();
      g.add(mesh(b.geo(rbox(hx * 2, hy * 2, hz * 2, 0.003, 3)), anodDark, 0, 0, 0));
      g.add(mesh(b.geo(box(hx * 2 - 0.012, hy * 2 - 0.012, 0.0008)), alu, 0, 0, hz + 0.0003, false));
      if (pad) {
        const pp = pad.pos ?? bp;
        const nest = b.mat(std(0x38bdf8, 0.05, 0.6));
        g.add(mesh(b.geo(rbox(pad.size[0] * 2, pad.size[1] * 2, 0.0016, 0.0006)), nest, pp[0] - bp[0], pp[1] - bp[1], pp[2] - bp[2] + 0.0003, false));
        const brass = b.mat(std(0xd4a548, 0.92, 0.22));
        const pin = b.geo(latheZ([[0.0018, 0], [0.0018, 0.004], [0.0008, 0.0055], [0.0001, 0.0056]], 16));
        for (const sx of [-1, 1]) for (const sy of [-1, 1]) {
          g.add(mesh(pin, brass, pp[0] - bp[0] + sx * (pad.size[0] + 0.004), pp[1] - bp[1] + sy * (pad.size[1] + 0.004), hz, false));
        }
      }
      if (led) {
        const lp = led.pos ?? bp;
        const lx = lp[0] - bp[0];
        const ly = lp[1] - bp[1];
        this.fixtureLed = b.mat(std(0x220909, 0.1, 0.3, { emissive: new THREE.Color(0xef4444), emissiveIntensity: 0.05 }));
        g.add(mesh(b.geo(cylZ(0.0055, 0.0065, 0.004, 24)), anodDark, lx, ly, hz + 0.002, false));
        g.add(mesh(b.geo(new THREE.SphereGeometry(0.0055, 20, 12, 0, Math.PI * 2, 0, Math.PI / 2).rotateX(Math.PI / 2)), this.fixtureLed, lx, ly, hz + 0.004, false));
        this.fixtureHalo = b.mat(new THREE.MeshBasicMaterial({ color: 0xef4444, transparent: true, opacity: 0, toneMapped: false, depthWrite: false, blending: THREE.AdditiveBlending }));
        g.add(mesh(b.geo(new THREE.RingGeometry(0.006, 0.012, 32)), this.fixtureHalo, lx, ly, hz + 0.0045, false));
      }
      this.anchor(g, fbase);
    }

    const tray = byName.get('infeed_tray');
    if (tray) {
      hide('infeed_tray');
      this.anchor(this.ribbedTray(tray, esdBlack, alu), tray);
    }
    this.styleGenericBins(ctx, esdBlack);
  }

  private ribbedTray(meta: GeomMeta, base: THREE.Material, rimMat: THREE.Material): THREE.Group {
    const b = this.propBag;
    const [hx, hy, hz] = [meta.size[0], meta.size[1], meta.size[2]];
    const g = new THREE.Group();
    g.add(mesh(b.geo(rbox(hx * 2, hy * 2, hz * 2, Math.min(0.003, hz * 0.9))), base, 0, 0, 0));
    const rimH = 0.003;
    for (const s of [-1, 1]) {
      g.add(mesh(b.geo(box(hx * 2, 0.003, rimH)), rimMat, 0, s * (hy - 0.0015), hz + rimH / 2 - 0.0005, false));
      g.add(mesh(b.geo(box(0.003, hy * 2, rimH)), rimMat, s * (hx - 0.0015), 0, hz + rimH / 2 - 0.0005, false));
    }
    return g;
  }

  /** Bins / walls / liners: same physical dims, upgraded materials. */
  private styleGenericBins(ctx: { byName: Map<string, GeomMeta>; hide: (...n: string[]) => void }, esd: THREE.Material): void {
    const b = this.propBag;
    const wallMat = b.mat(std(0x2d3540, 0.3, 0.45));
    const greenLiner = b.mat(std(0x15803d, 0.05, 0.62, { bumpMap: this.ribTexture(), bumpScale: 0.6 }));
    const redLiner = b.mat(std(0xb91c1c, 0.05, 0.62, { bumpMap: this.ribTexture(), bumpScale: 0.6 }));
    const alu = b.mat(std(0xbfc6ce, 0.86, 0.24, { map: this.brushedTexture() }));
    for (const [name, meta] of ctx.byName) {
      let mat: THREE.Material | null = null;
      if (/^(outfeed|ng|bin)_(bottom|floor)$/.test(name)) mat = esd;
      else if (/_wall_[nsew]$/.test(name)) mat = wallMat;
      else if (/^(outfeed|bin)_mat$/.test(name)) mat = greenLiner;
      else if (name === 'ng_mat') mat = redLiner;
      else if (name === 'bin_divider') mat = alu;
      if (!mat || meta.type !== 6) continue;
      ctx.hide(name);
      const [hx, hy, hz] = [meta.size[0], meta.size[1], meta.size[2]];
      const g = new THREE.Group();
      g.add(mesh(b.geo(rbox(hx * 2, hy * 2, hz * 2, Math.min(0.0025, hz * 0.9))), mat, 0, 0, 0, hz > 0.002));
      this.anchor(g, meta);
    }
  }

  // ---------------------------------------------------------------- screw cell

  private buildScrew(ctx: { byName: Map<string, GeomMeta>; hide: (...n: string[]) => void }): void {
    const { byName, hide } = ctx;
    const b = this.propBag;
    const alu = b.mat(std(0xc9d0d8, 0.86, 0.22, { map: this.brushedTexture() }));
    const pocket = b.mat(std(0x5d6672, 0.75, 0.32));
    const brass = b.mat(std(0xd4a548, 0.92, 0.22));
    const base = byName.get('carrier_base');
    if (base) {
      hide('carrier_base', 'carrier_recess', 'receptacle1', 'receptacle2');
      const [hx, hy, hz] = [base.size[0], base.size[1], base.size[2]];
      const bp = base.pos ?? [0, 0, 0];
      const g = new THREE.Group();
      g.add(mesh(b.geo(rbox(hx * 2, hy * 2, hz * 2, 0.003, 3)), alu, 0, 0, 0));
      const rec = byName.get('carrier_recess');
      if (rec) {
        const rp = rec.pos ?? bp;
        g.add(mesh(b.geo(rbox(rec.size[0] * 2, rec.size[1] * 2, 0.0012, 0.0012)), pocket, rp[0] - bp[0], rp[1] - bp[1], hz - 0.0004, false));
      }
      for (const n of ['receptacle1', 'receptacle2']) {
        const r = byName.get(n);
        if (!r) continue;
        const rp = r.pos ?? bp;
        g.add(mesh(b.geo(cylZ(r.size[0], r.size[0], 0.0012, 24)), brass, rp[0] - bp[0], rp[1] - bp[1], hz + 0.0004, false));
      }
      // fixture dowels at the carrier corners
      const dowel = b.geo(cylZ(0.0025, 0.0025, 0.005, 16));
      for (const sx of [-1, 1]) for (const sy of [-1, 1]) g.add(mesh(dowel, brass, sx * (hx - 0.006), sy * (hy - 0.006), hz + 0.0025, false));
      this.anchor(g, base);
    }
    const blackOxide = b.mat(std(0x1b1d21, 0.8, 0.3));
    const recessMat = b.mat(std(0x050506, 0.3, 0.7));
    for (const i of [1, 2]) {
      const head = byName.get(`screw${i}_head`);
      const led = byName.get(`screw${i}_led`);
      if (head) {
        hide(`screw${i}_head`);
        const R = head.size[0] || 0.0035;
        const H = head.size[1] || 0.003;
        const g = new THREE.Group();
        g.add(mesh(b.geo(latheZ([[0.0001, -H], [R, -H], [R, H * 0.6], [R * 0.85, H], [0.0001, H]], 32)), blackOxide));
        g.add(mesh(b.geo(cylZ(0.0013, 0.0013, 0.0016, 6)), recessMat, 0, 0, H - 0.0006, false));
        g.add(mesh(b.geo(cylZ(0.0015, 0.0015, 0.008, 12)), blackOxide, 0, 0, -H - 0.004, false));
        this.anchor(g, head);
      }
      if (led) {
        hide(`screw${i}_led`);
        const g = new THREE.Group();
        const ledMat = b.mat(std(0x220909, 0.1, 0.3, { emissive: new THREE.Color(0xef4444), emissiveIntensity: 0.05 }));
        const halo = b.mat(new THREE.MeshBasicMaterial({ color: 0xef4444, transparent: true, opacity: 0, toneMapped: false, depthWrite: false, blending: THREE.AdditiveBlending }));
        const r = led.size[0] || 0.004;
        g.add(mesh(b.geo(new THREE.SphereGeometry(r, 20, 12, 0, Math.PI * 2, 0, Math.PI / 2).rotateX(Math.PI / 2)), ledMat, 0, 0, -r * 0.5, false));
        g.add(mesh(b.geo(new THREE.RingGeometry(r * 1.2, r * 2.6, 32)), halo, 0, 0, -r * 0.45, false));
        this.anchor(g, led);
        const hp = head?.pos ?? led.pos ?? [0, 0, 0];
        this.screws.push({ headId: head ? head.id : -1, xy: [hp[0], hp[1]], z0: null, done: false, led: ledMat, halo, active: false });
      }
    }
    const guard = byName.get('screw_guard');
    if (guard) {
      hide('screw_guard');
      const [hx, hy, hz] = [guard.size[0], guard.size[1], guard.size[2]];
      const g = new THREE.Group();
      const frame = b.mat(std(0x2a3038, 0.75, 0.3));
      const f = 0.006;
      for (const s of [-1, 1]) {
        g.add(mesh(b.geo(rbox(hx * 2 + 0.002, f, hz * 2, 0.0015)), frame, 0, s * (hy - f / 2), 0));
        g.add(mesh(b.geo(rbox(hx * 2 + 0.002, hy * 2, f, 0.0015)), frame, 0, 0, s * (hz - f / 2)));
      }
      const pane = b.mat(new THREE.MeshPhysicalMaterial({ color: 0xf97316, roughness: 0.12, transparent: true, opacity: 0.45, clearcoat: 1, depthWrite: false }));
      g.add(mesh(b.geo(box(hx * 0.8, hy * 2 - 2 * f, hz * 2 - 2 * f)), pane, 0, 0, 0, false));
      this.anchor(g, guard);
    }
  }

  // ---------------------------------------------------------------- SO-ARM101 sorting

  private buildSo101(ctx: { byName: Map<string, GeomMeta>; hide: (...n: string[]) => void }): void {
    const { byName, hide } = ctx;
    const b = this.propBag;
    const esd = b.mat(std(0x1f2630, 0.05, 0.7, { bumpMap: this.ribTexture(), bumpScale: 0.4 }));
    const alu = b.mat(std(0xbfc6ce, 0.86, 0.24, { map: this.brushedTexture() }));
    const tray = byName.get('feeder_tray');
    if (tray) {
      hide('feeder_tray');
      this.anchor(this.ribbedTray(tray, esd, alu), tray);
    }
    const cube = byName.get('cube');
    if (cube) {
      hide('cube');
      const s = (cube.size[0] || 0.015) * 2;
      const g = new THREE.Group();
      g.add(mesh(b.geo(rbox(s, s, s, 0.0018, 3)), b.mat(std(0xe0482a, 0.62, 0.32))));
      this.anchor(g, cube);
    }
    this.styleGenericBins(ctx, esd);
  }

  // ---------------------------------------------------------------- per-snapshot sync

  update(snap: SimSnapshot): void {
    const gp = snap.geomPos;
    const gm = snap.geomMat;
    if (gp && gm) {
      for (const a of this.anchors) {
        const i = a.geomId;
        if (i * 3 + 2 >= gp.length || i * 9 + 8 >= gm.length) continue;
        const o = i * 9;
        a.obj.matrix.set(
          gm[o], gm[o + 1], gm[o + 2], gp[i * 3],
          gm[o + 3], gm[o + 4], gm[o + 5], gp[i * 3 + 1],
          gm[o + 6], gm[o + 7], gm[o + 8], gp[i * 3 + 2],
          0, 0, 0, 1
        );
        if (a.offset) a.obj.matrix.multiply(a.offset);
        a.obj.matrixWorldNeedsUpdate = true;
      }
    }
    const io = snap.io || {};
    if (snap.simTimeS < this.lastSimT - 1e-6) this.screws.forEach((s) => (s.done = false));
    this.lastSimT = snap.simTimeS;

    // coffee
    this.brewOn = ioOn(io, 'brew_led') === true;
    if (this.brewBar) setGlow(this.brewBar, this.brewOn ? 0x22c55e : 0xef4444, this.brewOn ? 3 : 0.6);
    if (this.buttonHalo) this.buttonHalo.color.setHex(ioOn(io, 'brew_button_pressed') ? 0xf59e0b : 0x22d3ee);
    if (this.stream) {
      let show = false;
      if (this.brewOn && this.cupGeomId >= 0 && gp) {
        const i = this.cupGeomId;
        const cx = gp[i * 3] - (this.machineOrigin.x - 0.08);
        const cy = gp[i * 3 + 1] - this.machineOrigin.y;
        const top = gp[i * 3 + 2] + 0.031 - this.machineOrigin.z;
        if (Math.hypot(cx, cy) < 0.03 && top < 0.095) {
          show = true;
          this.stream.scale.set(1, 1, Math.max(0.001, 0.099 - top));
        }
      }
      this.stream.visible = show;
    }
    // pcb fixture LED
    if (this.fixtureLed && this.fixtureHalo) {
      const pass = ioOn(io, 'fixture_test_pass');
      const hex = pass === true ? 0x22c55e : pass === false ? 0xef4444 : null;
      setGlow(this.fixtureLed, hex, 3);
      this.fixtureHalo.color.setHex(hex ?? 0xef4444);
      this.fixtureHalo.opacity = hex === null ? 0 : 0.7;
    }
    // screw LEDs: latch green once driven (spindle on with the bit over the screw, or head depressed)
    if (this.screws.length) {
      const rpm = Number(io['spindle_rpm'] ?? 0) || 0;
      const tcp = snap.tcp || [0, 0, 1];
      for (const s of this.screws) {
        let z: number | null = null;
        if (gp && s.headId >= 0 && s.headId * 3 + 2 < gp.length) z = gp[s.headId * 3 + 2];
        if (z !== null && s.z0 === null) s.z0 = z;
        const near = Math.hypot(tcp[0] - s.xy[0], tcp[1] - s.xy[1]) < 0.008 && tcp[2] < 0.035;
        const pressed = z !== null && s.z0 !== null && z < s.z0 - 0.0015;
        s.active = near && rpm > 0;
        if ((s.active || pressed) && rpm > 0) s.done = true;
        if (ioOn(io, 'torque_reached') && near) s.done = true;
        const hex = s.done ? 0x22c55e : s.active ? 0xf59e0b : null;
        setGlow(s.led, hex ?? 0xef4444, hex === null ? 0.5 : 3);
        s.halo.color.setHex(hex ?? 0xef4444);
        s.halo.opacity = hex === null ? 0.12 : 0.75;
      }
    }
  }

  /** Light per-frame effects (steam, ring pulse). */
  animate(dtS: number): void {
    this.time += dtS;
    const t = this.time;
    if (this.targetRing) this.targetRing.opacity = 0.55 + 0.35 * Math.sin(t * 3);
    if (this.steam.length) {
      const show = this.brewOn;
      for (let i = 0; i < this.steam.length; i++) {
        const s = this.steam[i];
        s.visible = show;
        if (!show) continue;
        const ph = (t * 0.35 + i / this.steam.length) % 1;
        s.position.set(-0.08 + Math.sin(t * 1.3 + i) * 0.006, Math.cos(t + i * 2) * 0.006, 0.085 + ph * 0.09);
        const sc = 0.018 + ph * 0.035;
        s.scale.set(sc, sc, sc);
        (s.material as THREE.SpriteMaterial).opacity = 0.22 * Math.sin(ph * Math.PI);
      }
    }
    if (this.stream && this.stream.visible) {
      const k = 1 + 0.12 * Math.sin(t * 40);
      this.stream.scale.x = k;
      this.stream.scale.y = k;
    }
  }

  dispose(): void {
    this.clearProps();
    this.wsBag.dispose();
    this.shared.dispose();
    this.textures = {};
    this.root.removeFromParent();
  }
}
