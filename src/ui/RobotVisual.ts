/**
 * Authentic B601-DM visual: rbm1 mesh decoder + lightweight URDF kinematic tree.
 *
 * - arm.bin layout (scripts/decimate_meshes.py of rebot-armd): per part, Uint16 positions
 *   quantised to the part bbox, then Uint16/Uint32 triangle indices starting at
 *   offset + ceil(nv*6/4)*4. Normals are area-weighted and kept sharp across creases > 35°.
 * - URDF <origin rpy> is extrinsic XYZ (= Three Euler order 'ZYX').
 * - The visual root is the URDF base_link frame = MuJoCo world frame (base_link at the origin).
 */

import * as THREE from 'three';
import type { SimSnapshot, ToolId } from '../adapters/types.ts';
import { ResourceBag, cylX, latheX, mesh, rbox, box, std, torusX, setGlow } from './three/resources.ts';

// ------------------------------------------------------------------ data formats

interface Rbm1Part {
  part: string;
  rgb: [number, number, number];
  offset: number;
  verts: number;
  faces: number;
  index_bytes: number;
  bbox: [number, number, number, number, number, number];
}

interface Rbm1Manifest {
  format: string;
  file: string;
  bytes: number;
  links: Record<string, Rbm1Part[]>;
}

export interface UrdfJoint {
  name: string;
  type: string;
  parent: string;
  child: string;
  xyz: [number, number, number];
  rpy: [number, number, number];
  axis: [number, number, number];
}

export interface UrdfLink {
  name: string;
  meshStem: string | null;
  visualXyz: [number, number, number];
  visualRpy: [number, number, number];
}

export interface UrdfModel {
  root: string;
  links: Map<string, UrdfLink>;
  joints: UrdfJoint[];
}

interface B601Assets {
  urdf: UrdfModel;
  partsByLink: Map<string, Array<{ part: Rbm1Part; geometry: THREE.BufferGeometry }>>;
}

// ------------------------------------------------------------------ constants

export const B601_READY_POSE = [0, -1.167, -1.565, 1.435, 0, Math.PI / 2, 0];
const JAW_M_PER_RAD = 0.0425 / 5.7;
const FINGER_MAX_M = 0.0425;
const WIDE_JAW_MAX_M = 0.052;
const CREASE_COS = Math.cos((35 * Math.PI) / 180);
const STEM_TO_LINK: Record<string, string> = {
  gripper_body: 'end_link',
  finger_L: 'left_finger',
  finger_R: 'right_finger',
};
const FINGER_LINKS = ['left_finger', 'right_finger'];

// ------------------------------------------------------------------ module-level caches (survive rebuilds)

const partGeometryCache = new Map<string, THREE.BufferGeometry>();
const assetCache = new Map<string, Promise<B601Assets>>();

/** Frees GPU buffers of cached arm geometry; CPU data stays so a later renderer re-uploads it. */
export function releaseCachedRobotGpu(): void {
  partGeometryCache.forEach((g) => g.dispose());
}

// ------------------------------------------------------------------ rbm1 decoder

export function decodeRbm1Part(buf: ArrayBuffer, pt: Rbm1Part): THREE.BufferGeometry {
  const nv = pt.verts;
  const nf = pt.faces;
  const bb = pt.bbox;
  const q = new Uint16Array(buf, pt.offset, nv * 3);
  const idxOffset = pt.offset + Math.ceil((nv * 6) / 4) * 4;
  const idx = pt.index_bytes === 4 ? new Uint32Array(buf, idxOffset, nf * 3) : new Uint16Array(buf, idxOffset, nf * 3);
  const P = new Float32Array(nv * 3);
  for (let i = 0; i < P.length; i++) {
    const k = i % 3;
    P[i] = bb[k] + (q[i] * (bb[k + 3] - bb[k])) / 65535;
  }
  const A = new Float32Array(nf * 3);
  const N = new Float32Array(nf * 3);
  const cnt = new Uint32Array(nv + 1);
  for (let f = 0; f < nf; f++) {
    const a = idx[3 * f] * 3;
    const b = idx[3 * f + 1] * 3;
    const c = idx[3 * f + 2] * 3;
    const ux = P[b] - P[a];
    const uy = P[b + 1] - P[a + 1];
    const uz = P[b + 2] - P[a + 2];
    const vx = P[c] - P[a];
    const vy = P[c + 1] - P[a + 1];
    const vz = P[c + 2] - P[a + 2];
    const x = uy * vz - uz * vy;
    const y = uz * vx - ux * vz;
    const z = ux * vy - uy * vx;
    const l = Math.hypot(x, y, z) || 1;
    A[3 * f] = x;
    A[3 * f + 1] = y;
    A[3 * f + 2] = z;
    N[3 * f] = x / l;
    N[3 * f + 1] = y / l;
    N[3 * f + 2] = z / l;
    for (let j = 0; j < 3; j++) cnt[idx[3 * f + j] + 1]++;
  }
  for (let v = 0; v < nv; v++) cnt[v + 1] += cnt[v];
  const inc = new Uint32Array(nf * 3);
  const fill = cnt.slice(0, nv);
  for (let f = 0; f < nf; f++) for (let j = 0; j < 3; j++) inc[fill[idx[3 * f + j]]++] = f;
  const pos = new Float32Array(nf * 9);
  const nor = new Float32Array(nf * 9);
  for (let f = 0; f < nf; f++) {
    for (let j = 0; j < 3; j++) {
      const v = idx[3 * f + j];
      const o = 9 * f + 3 * j;
      let x = 0;
      let y = 0;
      let z = 0;
      for (let k = cnt[v]; k < cnt[v + 1]; k++) {
        const g = inc[k];
        const dot = N[3 * f] * N[3 * g] + N[3 * f + 1] * N[3 * g + 1] + N[3 * f + 2] * N[3 * g + 2];
        if (dot >= CREASE_COS) {
          x += A[3 * g];
          y += A[3 * g + 1];
          z += A[3 * g + 2];
        }
      }
      const l = Math.hypot(x, y, z) || 1;
      pos[o] = P[3 * v];
      pos[o + 1] = P[3 * v + 1];
      pos[o + 2] = P[3 * v + 2];
      nor[o] = x / l;
      nor[o + 1] = y / l;
      nor[o + 2] = z / l;
    }
  }
  const geo = new THREE.BufferGeometry();
  geo.setAttribute('position', new THREE.Float32BufferAttribute(pos, 3));
  geo.setAttribute('normal', new THREE.Float32BufferAttribute(nor, 3));
  geo.computeBoundingSphere();
  return geo;
}

// ------------------------------------------------------------------ URDF parser

function nums3(s: string | null | undefined, def: [number, number, number]): [number, number, number] {
  if (!s) return def;
  const p = s.trim().split(/\s+/).map(Number);
  return [p[0] || 0, p[1] || 0, p[2] || 0];
}

function childEl(el: Element, tag: string): Element | null {
  for (const c of Array.from(el.children)) if (c.tagName === tag) return c;
  return null;
}

export function parseUrdf(text: string): UrdfModel {
  const doc = new DOMParser().parseFromString(text, 'application/xml');
  const robot = doc.documentElement;
  const links = new Map<string, UrdfLink>();
  const joints: UrdfJoint[] = [];
  for (const el of Array.from(robot.children)) {
    if (el.tagName === 'link') {
      const name = el.getAttribute('name') || '';
      const visual = childEl(el, 'visual');
      const origin = visual ? childEl(visual, 'origin') : null;
      const meshEl = visual?.getElementsByTagName('mesh')[0];
      const file = meshEl?.getAttribute('filename') || '';
      const stem = file ? (file.split('/').pop() || '').replace(/\.stl$/i, '') : null;
      links.set(name, {
        name,
        meshStem: stem,
        visualXyz: nums3(origin?.getAttribute('xyz'), [0, 0, 0]),
        visualRpy: nums3(origin?.getAttribute('rpy'), [0, 0, 0]),
      });
    } else if (el.tagName === 'joint') {
      const origin = childEl(el, 'origin');
      joints.push({
        name: el.getAttribute('name') || '',
        type: el.getAttribute('type') || 'fixed',
        parent: childEl(el, 'parent')?.getAttribute('link') || '',
        child: childEl(el, 'child')?.getAttribute('link') || '',
        xyz: nums3(origin?.getAttribute('xyz'), [0, 0, 0]),
        rpy: nums3(origin?.getAttribute('rpy'), [0, 0, 0]),
        axis: nums3(childEl(el, 'axis')?.getAttribute('xyz'), [1, 0, 0]),
      });
    }
  }
  const children = new Set(joints.map((j) => j.child));
  const root = Array.from(links.keys()).find((n) => !children.has(n)) || 'base_link';
  return { root, links, joints };
}

// ------------------------------------------------------------------ asset loading

export function loadB601Assets(baseUrl: string): Promise<B601Assets> {
  const cached = assetCache.get(baseUrl);
  if (cached) return cached;
  const p = (async (): Promise<B601Assets> => {
    const [urdfRes, manRes] = await Promise.all([
      fetch(new URL('models/reBot-DevArm_gripper.urdf', baseUrl).href),
      fetch(new URL('models/b601dm_meshes/manifest.json', baseUrl).href),
    ]);
    if (!urdfRes.ok || !manRes.ok) throw new Error('B601 model assets unavailable');
    const urdf = parseUrdf(await urdfRes.text());
    const man = (await manRes.json()) as Rbm1Manifest;
    if (man.format !== 'rbm1' || !/^[\w.-]+$/.test(man.file || '')) throw new Error('unsupported mesh manifest');
    const binRes = await fetch(new URL(`models/b601dm_meshes/${man.file}`, baseUrl).href);
    if (!binRes.ok) throw new Error('arm.bin unavailable');
    const buf = await binRes.arrayBuffer();
    if (buf.byteLength !== man.bytes) throw new Error('arm.bin size mismatch');
    const partsByLink = new Map<string, Array<{ part: Rbm1Part; geometry: THREE.BufferGeometry }>>();
    for (const [link, parts] of Object.entries(man.links)) {
      partsByLink.set(
        link,
        parts.map((pt) => {
          let g = partGeometryCache.get(pt.part);
          if (!g) {
            g = decodeRbm1Part(buf, pt);
            partGeometryCache.set(pt.part, g);
          }
          return { part: pt, geometry: g };
        })
      );
    }
    return { urdf, partsByLink };
  })();
  assetCache.set(baseUrl, p);
  p.catch(() => assetCache.delete(baseUrl));
  return p;
}

// ------------------------------------------------------------------ materials

function partMaterial(name: string, rgb: [number, number, number]): THREE.MeshStandardMaterial {
  const color = new THREE.Color().setRGB(rgb[0], rgb[1], rgb[2], THREE.SRGBColorSpace);
  let metalness = 0.3;
  let roughness = 0.5;
  if (/seeed_yellow|travel_stop_yellow/.test(name)) {
    color.set('#92c81c');
    metalness = 0.18;
    roughness = 0.34;
  } else if (/anodized_grey|carriage_grey/.test(name)) {
    metalness = 0.72;
    roughness = 0.28;
  } else if (/silver_trim|rack_metal|_metal$/.test(name)) {
    metalness = 0.86;
    roughness = 0.18;
  } else if (/hardware_black/.test(name)) {
    metalness = 0.65;
    roughness = 0.3;
  } else if (/matte_black|finger_black/.test(name)) {
    metalness = 0.22;
    roughness = 0.52;
  }
  return new THREE.MeshStandardMaterial({ color, metalness, roughness });
}

// ------------------------------------------------------------------ visual

interface MotionJoint {
  joint: UrdfJoint;
  obj: THREE.Object3D;
  axis: THREE.Vector3;
}

export class B601RobotVisual {
  /** Robot root in MuJoCo world coordinates (add under the Z-up root group). */
  readonly object = new THREE.Group();
  private readonly links = new Map<string, THREE.Object3D>();
  private readonly linkMeshes = new Map<string, THREE.Object3D>();
  private readonly motion = new Map<string, MotionJoint>();
  private readonly bag = new ResourceBag();
  private toolId: ToolId = 'default';
  private readonly tools = new Map<string, THREE.Group>();
  private wideJaws: THREE.Object3D[] = [];
  private suctionLed: THREE.MeshStandardMaterial | null = null;
  private driverLed: THREE.MeshStandardMaterial | null = null;
  private driverBit: THREE.Object3D | null = null;
  private spindleRpm = 0;
  private bitAngle = 0;

  constructor(assets: B601Assets) {
    this.object.name = 'b601dm_visual';
    const { urdf, partsByLink } = assets;
    for (const link of urdf.links.values()) {
      const g = new THREE.Group();
      g.name = link.name;
      this.links.set(link.name, g);
      const key = (link.meshStem && (STEM_TO_LINK[link.meshStem] || link.meshStem)) || link.name;
      const parts = partsByLink.get(key) || partsByLink.get(link.name) || [];
      if (parts.length) {
        const vis = new THREE.Group();
        vis.position.set(...link.visualXyz);
        vis.quaternion.setFromEuler(new THREE.Euler(link.visualRpy[0], link.visualRpy[1], link.visualRpy[2], 'ZYX'));
        for (const { part, geometry } of parts) {
          const m = new THREE.Mesh(geometry, this.bag.mat(partMaterial(part.part, part.rgb)));
          m.castShadow = true;
          m.receiveShadow = true;
          m.name = part.part;
          vis.add(m);
        }
        g.add(vis);
        this.linkMeshes.set(link.name, vis);
      }
    }
    this.object.add(this.links.get(urdf.root) || new THREE.Group());
    for (const j of urdf.joints) {
      const parent = this.links.get(j.parent);
      const child = this.links.get(j.child);
      if (!parent || !child) continue;
      const origin = new THREE.Group();
      origin.name = `${j.name}_origin`;
      origin.position.set(...j.xyz);
      origin.quaternion.setFromEuler(new THREE.Euler(j.rpy[0], j.rpy[1], j.rpy[2], 'ZYX'));
      const mo = new THREE.Group();
      mo.name = `${j.name}_motion`;
      origin.add(mo);
      mo.add(child);
      parent.add(origin);
      if (j.type === 'revolute' || j.type === 'continuous' || j.type === 'prismatic') {
        this.motion.set(j.name, { joint: j, obj: mo, axis: new THREE.Vector3(...j.axis).normalize() });
      }
    }
    this.setPositions(B601_READY_POSE);
    this.setTool('default');
  }

  /** Link frame (for verification / attachments). */
  getLink(name: string): THREE.Object3D | null {
    return this.links.get(name) || null;
  }

  private setJoint(name: string, value: number): void {
    const mj = this.motion.get(name);
    if (!mj) return;
    if (mj.joint.type === 'prismatic') {
      mj.obj.position.copy(mj.axis).multiplyScalar(value);
    } else {
      mj.obj.quaternion.setFromAxisAngle(mj.axis, value);
    }
  }

  /** Motor-space positions (snapshot convention) -> URDF joints. */
  setPositions(positions: number[]): void {
    const p = positions.length ? positions : B601_READY_POSE;
    for (let i = 0; i < 5; i++) this.setJoint(`joint${i + 1}`, p[i] ?? 0);
    this.setJoint('joint6', (p[5] ?? Math.PI / 2) - Math.PI / 2);
    const g = p[6] ?? 0;
    const finger = THREE.MathUtils.clamp(-g * JAW_M_PER_RAD, 0, FINGER_MAX_M);
    this.setJoint('left_finger_joint', finger);
    this.setJoint('right_finger_joint', finger);
    const wide = THREE.MathUtils.clamp(-g * JAW_M_PER_RAD, 0, WIDE_JAW_MAX_M);
    if (this.wideJaws.length === 2) {
      this.wideJaws[0].position.y = wide;
      this.wideJaws[1].position.y = -wide;
    }
  }

  applySnapshot(snap: SimSnapshot): void {
    this.setPositions(snap.positions || []);
    const io = snap.io || {};
    this.spindleRpm = Number(io['spindle_rpm'] ?? 0) || 0;
    if (this.suctionLed) {
      const on = io['vacuum'] === true || io['vacuum'] === 1;
      const engaged = io['vacuum_engaged'] === true || io['vacuum_engaged'] === 1;
      setGlow(this.suctionLed, on ? (engaged ? 0x34d399 : 0x22d3ee) : null, 2.6);
    }
    if (this.driverLed) {
      const torque = io['torque_reached'] === true || io['torque_reached'] === 1;
      setGlow(this.driverLed, this.spindleRpm > 0 ? 0x4ade80 : torque ? 0xf59e0b : null, 2.4);
    }
  }

  /** Per-frame animation (bit rotation). */
  animate(dtS: number): void {
    if (this.driverBit && this.spindleRpm !== 0 && this.toolId === 'screwdriver') {
      this.bitAngle = (this.bitAngle + ((this.spindleRpm * 2 * Math.PI) / 60) * dtS) % (Math.PI * 2);
      this.driverBit.rotation.x = this.bitAngle;
    }
  }

  setTool(toolId: ToolId): void {
    this.toolId = toolId;
    const kind = toolId === 'wide_cup_gripper' || toolId === 'suction' || toolId === 'screwdriver' ? toolId : 'default';
    const housing = this.linkMeshes.get('end_link');
    if (housing) housing.visible = kind === 'default' || kind === 'wide_cup_gripper';
    for (const f of FINGER_LINKS) {
      const vis = this.linkMeshes.get(f);
      if (vis) vis.visible = kind === 'default';
    }
    if (kind !== 'default' && !this.tools.has(kind)) {
      const end = this.links.get('end_link');
      if (end) {
        const g = kind === 'wide_cup_gripper' ? this.buildWideCup() : kind === 'suction' ? this.buildSuction() : this.buildScrewdriver();
        g.name = `tool_${kind}`;
        end.add(g);
        this.tools.set(kind, g);
      }
    }
    this.tools.forEach((g, k) => (g.visible = k === kind));
  }

  // ---------------------------------------------------------------- end-effectors (end_link frame: -X toward link6)

  private buildWideCup(): THREE.Group {
    const b = this.bag;
    const g = new THREE.Group();
    const anod = b.mat(std(0x8a929c, 0.72, 0.28));
    const dark = b.mat(std(0x1d2127, 0.65, 0.3));
    const silicone = b.mat(
      new THREE.MeshPhysicalMaterial({ color: 0x0f9f8a, metalness: 0, roughness: 0.62, sheen: 0.4, sheenColor: new THREE.Color(0x5eead4) })
    );
    // Concave pad cross-section in the tool YZ plane, extruded along X (x in [-0.032, 0]).
    const shape = new THREE.Shape();
    const hz = 0.024;
    const depth = 0.0045;
    shape.moveTo(-hz, 0);
    for (let i = 1; i <= 16; i++) {
      const z = -hz + (2 * hz * i) / 16;
      shape.lineTo(z, depth * (1 - (z / hz) ** 2));
    }
    shape.lineTo(hz, 0.0135);
    shape.lineTo(-hz, 0.0135);
    shape.closePath();
    const padGeo = new THREE.ExtrudeGeometry(shape, { depth: 0.032, bevelEnabled: true, bevelSize: 0.0012, bevelThickness: 0.0012, bevelSegments: 2, curveSegments: 4 });
    // shape (sx, sy, sz) -> tool (x = sz - 0.032, y = sy, z = -sx)
    padGeo.applyMatrix4(new THREE.Matrix4().set(0, 0, 1, -0.032, 0, 1, 0, 0, -1, 0, 0, 0, 0, 0, 0, 1));
    b.geo(padGeo);
    const ribGeo = b.geo(box(0.03, 0.0012, 0.0016));
    const backGeo = b.geo(rbox(0.03, 0.004, 0.05, 0.0012));
    const bracketGeo = b.geo(rbox(0.026, 0.008, 0.036, 0.002));
    const carriageGeo = b.geo(rbox(0.03, 0.02, 0.044, 0.003));
    const boltGeo = b.geo(cylX(0.0022, 0.0022, 0.002, 6));
    for (const side of [1, -1]) {
      const jaw = new THREE.Group();
      const inner = new THREE.Group();
      if (side < 0) inner.rotation.x = Math.PI; // proper rotation mirrors y and z
      inner.add(mesh(padGeo, silicone));
      for (let k = -2; k <= 2; k++) {
        const z = k * 0.009;
        const rib = mesh(ribGeo, silicone, -0.016, depth * (1 - (z / hz) ** 2) - 0.0004, z);
        inner.add(rib);
      }
      inner.add(mesh(backGeo, anod, -0.016, 0.0155, 0));
      inner.add(mesh(bracketGeo, anod, -0.044, 0.016, 0));
      inner.add(mesh(carriageGeo, anod, -0.065, 0.016, 0));
      for (const z of [-0.012, 0.012]) inner.add(mesh(boltGeo, dark, -0.0505, 0.016, z, false));
      jaw.add(inner);
      g.add(jaw);
      this.wideJaws.push(jaw);
    }
    return g;
  }

  private buildSuction(): THREE.Group {
    const b = this.bag;
    const g = new THREE.Group();
    const anod = b.mat(std(0x39424e, 0.72, 0.3));
    const black = b.mat(std(0x14171b, 0.65, 0.32));
    const chrome = b.mat(std(0xe5e9ee, 0.95, 0.08));
    const brass = b.mat(std(0xc8a24a, 0.9, 0.25));
    const nitrile = b.mat(std(0x1d4ed8, 0.0, 0.58));
    const hose = b.mat(
      new THREE.MeshPhysicalMaterial({ color: 0x67e8f9, metalness: 0, roughness: 0.2, transmission: 0.0, transparent: true, opacity: 0.62, clearcoat: 0.6 })
    );
    this.suctionLed = b.mat(std(0x0b1220, 0.1, 0.35, { emissive: new THREE.Color(0x22d3ee), emissiveIntensity: 0.05 }));
    // link6 flange adapter
    g.add(mesh(b.geo(cylX(0.031, 0.031, 0.01, 32)), black, -0.15, 0, 0));
    // manifold block
    g.add(mesh(b.geo(rbox(0.082, 0.062, 0.062, 0.006, 3)), anod, -0.104, 0, 0));
    const portGeo = b.geo(cylX(0.004, 0.004, 0.003, 12));
    for (const y of [-0.018, 0.018]) for (const z of [-0.018, 0.018]) g.add(mesh(portGeo, black, -0.0625, y, z, false));
    // brass fitting on +Z and coiled translucent air line running back to the flange
    const fit = new THREE.Group();
    fit.add(mesh(b.geo(new THREE.CylinderGeometry(0.0055, 0.0055, 0.006, 6).rotateX(Math.PI / 2)), brass, 0, 0, 0.034));
    fit.add(mesh(b.geo(new THREE.CylinderGeometry(0.0035, 0.0035, 0.01, 16).rotateX(Math.PI / 2)), brass, 0, 0, 0.041));
    fit.position.set(-0.085, 0, 0);
    g.add(fit);
    const pts: THREE.Vector3[] = [];
    const turns = 5;
    for (let i = 0; i <= 160; i++) {
      const t = i / 160;
      const a = t * turns * Math.PI * 2;
      pts.push(new THREE.Vector3(-0.088 - t * 0.058, Math.sin(a) * 0.008, 0.052 + Math.cos(a) * 0.008));
    }
    const curve = new THREE.CatmullRomCurve3([new THREE.Vector3(-0.085, 0, 0.046), ...pts]);
    g.add(mesh(b.geo(new THREE.TubeGeometry(curve, 220, 0.0022, 8, false)), hose, 0, 0, 0, false));
    // chrome telescoping stem
    g.add(mesh(b.geo(cylX(0.012, 0.012, 0.026, 28)), chrome, -0.05, 0, 0));
    g.add(mesh(b.geo(torusX(0.0122, 0.0012, 28)), black, -0.037, 0, 0, false));
    g.add(mesh(b.geo(cylX(0.0085, 0.0085, 0.022, 28)), chrome, -0.026, 0, 0));
    // LED ring on the manifold face
    g.add(mesh(b.geo(torusX(0.019, 0.0022, 40)), this.suctionLed, -0.0628, 0, 0, false));
    // multi-ribbed bellows cup x in [-0.016, 0]
    const prof: Array<[number, number]> = [[0.0001, -0.016], [0.0082, -0.016]];
    const ribs = 3;
    for (let i = 0; i < ribs; i++) {
      const x0 = -0.016 + (i * 0.011) / ribs;
      prof.push([0.0125, x0 + 0.0018], [0.0088, x0 + 0.0036]);
    }
    prof.push([0.0115, -0.0045], [0.0158, -0.0012], [0.0162, 0], [0.0148, 0], [0.0098, -0.0028], [0.0001, -0.003]);
    g.add(mesh(b.geo(latheX(prof, 40)), nitrile, 0, 0, 0));
    return g;
  }

  private buildScrewdriver(): THREE.Group {
    const b = this.bag;
    const g = new THREE.Group();
    const gun = b.mat(std(0x3a3f47, 0.8, 0.32));
    const black = b.mat(std(0x121418, 0.6, 0.35));
    const chrome = b.mat(std(0xe8ecf0, 0.96, 0.07));
    const s2 = b.mat(std(0x9aa3ad, 0.9, 0.22));
    this.driverLed = b.mat(std(0x0b0f14, 0.1, 0.3, { emissive: new THREE.Color(0x4ade80), emissiveIntensity: 0.05 }));
    g.add(mesh(b.geo(cylX(0.031, 0.031, 0.01, 32)), black, -0.15, 0, 0));
    // gunmetal motor body x in [-0.145, -0.075] with cooling flutes
    g.add(mesh(b.geo(cylX(0.022, 0.022, 0.07, 40)), gun, -0.11, 0, 0));
    const finGeo = b.geo(cylX(0.0238, 0.0238, 0.0022, 40));
    for (let i = 0; i < 7; i++) g.add(mesh(finGeo, black, -0.14 + i * 0.0075, 0, 0, false));
    const slotGeo = b.geo(box(0.03, 0.003, 0.0015));
    for (let k = 0; k < 10; k++) {
      const a = (k / 10) * Math.PI * 2;
      const s = mesh(slotGeo, black, -0.094, Math.cos(a) * 0.0219, Math.sin(a) * 0.0219, false);
      s.rotation.x = a;
      g.add(s);
    }
    // torque LED collar
    g.add(mesh(b.geo(cylX(0.0226, 0.0226, 0.004, 40)), this.driverLed, -0.073, 0, 0, false));
    // nose cone, chrome collet
    g.add(mesh(b.geo(latheX([[0.0001, -0.071], [0.022, -0.071], [0.018, -0.064], [0.011, -0.06], [0.0001, -0.06]], 40)), gun, 0, 0, 0));
    g.add(mesh(b.geo(cylX(0.0085, 0.0095, 0.016, 32)), chrome, -0.052, 0, 0));
    g.add(mesh(b.geo(torusX(0.009, 0.0012, 24)), chrome, -0.047, 0, 0, false));
    // S2 hex bit x in [-0.044, 0] rotating about the tool axis
    const bit = new THREE.Group();
    bit.add(mesh(b.geo(cylX(0.003, 0.003, 0.038, 6)), s2, -0.025, 0, 0));
    bit.add(mesh(b.geo(latheX([[0.003, -0.006], [0.0012, -0.0006], [0.0001, 0]], 6)), s2, 0, 0, 0));
    g.add(bit);
    this.driverBit = bit;
    return g;
  }

  dispose(): void {
    this.object.removeFromParent();
    // Shared arm geometry stays cached at module level; only per-instance resources are freed.
    this.bag.dispose();
  }
}
