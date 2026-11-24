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
import { ResourceBag, canvasTexture, cylX, latheX, mesh, rbox, box, std, torusX, setGlow } from './three/resources.ts';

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
  tools: ToolAssets;
}

export interface ToolPose {
  position: [number, number, number];
  quaternion: [number, number, number, number];
}

export interface ToolPoses {
  b601_cam_in_end_link: ToolPose;
  so101_cam_in_wrist_geom: ToolPose;
  screwdriver_bit_origin_end_link: [number, number, number];
  suction_cup_tips_left: [number, number, number];
  suction_cup_tips_right: [number, number, number];
}

/** Decoded tools.bin (reCamera, wrist mounts, end-effectors); geometries live in partGeometryCache. */
export interface ToolAssets {
  parts: Map<string, THREE.BufferGeometry>;
  links: Map<string, string[]>;
  poses: ToolPoses;
}

interface ToolManifest extends Rbm1Manifest {
  poses: ToolPoses;
}

// ------------------------------------------------------------------ constants

export const B601_READY_POSE = [0, -1.167, -1.565, 1.435, 0, Math.PI / 2, 0];
const JAW_M_PER_RAD = 0.0425 / 5.7;
const FINGER_MAX_M = 0.0425;
/** Screwdriver floating carriage stroke toward -X_end while driving / at torque. */
const DRIVER_COMPRESS_M = 0.003;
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
const toolCache = new Map<string, Promise<ToolAssets>>();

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

/** Cache-buster shared with the preload tags in index.html. */
const MODEL_ASSET_VERSION = '4';
const DEFAULT_MESH_FILE = 'arm.bin';

export function loadB601Assets(baseUrl: string): Promise<B601Assets> {
  const cached = assetCache.get(baseUrl);
  if (cached) return cached;
  const p = (async (): Promise<B601Assets> => {
    // Single round trip: URDF, manifest, arm.bin and tools_manifest/tools.bin in parallel. URLs (incl. ?v=4)
    // match the <link rel="preload" as="fetch" crossorigin="anonymous"> tags in index.html so Chrome reuses them.
    const [urdfRes, manRes, binGuess, tools] = await Promise.all([
      fetch(new URL(`models/reBot-DevArm_gripper.urdf?v=${MODEL_ASSET_VERSION}`, baseUrl).href),
      fetch(new URL(`models/b601dm_meshes/manifest.json?v=${MODEL_ASSET_VERSION}`, baseUrl).href),
      fetch(new URL(`models/b601dm_meshes/${DEFAULT_MESH_FILE}?v=${MODEL_ASSET_VERSION}`, baseUrl).href),
      loadToolAssets(baseUrl),
    ]);
    if (!urdfRes.ok || !manRes.ok) throw new Error('B601 model assets unavailable');
    const urdf = parseUrdf(await urdfRes.text());
    const man = (await manRes.json()) as Rbm1Manifest;
    if (man.format !== 'rbm1' || !/^[\w.-]+$/.test(man.file || '')) throw new Error('unsupported mesh manifest');
    let binRes = binGuess;
    if (man.file !== DEFAULT_MESH_FILE) {
      // manifest points at a different blob: drop the speculative body and fetch the named file
      void binGuess.body?.cancel().catch(() => undefined);
      binRes = await fetch(new URL(`models/b601dm_meshes/${man.file}?v=${MODEL_ASSET_VERSION}`, baseUrl).href);
    }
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
    return { urdf, partsByLink, tools };
  })();
  assetCache.set(baseUrl, p);
  p.catch(() => assetCache.delete(baseUrl));
  return p;
}

/** tools_manifest.json + tools.bin (cached per baseUrl; geometry keys prefixed `tool:` to never collide with arm.bin). */
export function loadToolAssets(baseUrl: string): Promise<ToolAssets> {
  const cached = toolCache.get(baseUrl);
  if (cached) return cached;
  const p = (async (): Promise<ToolAssets> => {
    const [manRes, binRes] = await Promise.all([
      fetch(new URL(`models/b601dm_meshes/tools_manifest.json?v=${MODEL_ASSET_VERSION}`, baseUrl).href),
      fetch(new URL(`models/b601dm_meshes/tools.bin?v=${MODEL_ASSET_VERSION}`, baseUrl).href),
    ]);
    if (!manRes.ok || !binRes.ok) throw new Error('tool model assets unavailable');
    const man = (await manRes.json()) as ToolManifest;
    if (man.format !== 'rbm1' || !man.poses) throw new Error('unsupported tool manifest');
    const buf = await binRes.arrayBuffer();
    if (buf.byteLength !== man.bytes) throw new Error('tools.bin size mismatch');
    const parts = new Map<string, THREE.BufferGeometry>();
    const links = new Map<string, string[]>();
    for (const [link, list] of Object.entries(man.links)) {
      links.set(link, list.map((pt) => pt.part));
      for (const pt of list) {
        const key = `tool:${pt.part}`;
        let g = partGeometryCache.get(key);
        if (!g) {
          g = decodeRbm1Part(buf, pt);
          partGeometryCache.set(key, g);
        }
        parts.set(pt.part, g);
      }
    }
    return { parts, links, poses: man.poses };
  })();
  toolCache.set(baseUrl, p);
  p.catch(() => toolCache.delete(baseUrl));
  return p;
}

/** CAD part mesh (shared cached geometry, never registered in a ResourceBag); null when the part is missing. */
function toolPart(tools: ToolAssets, part: string, mat: THREE.Material): THREE.Mesh | null {
  const g = tools.parts.get(part);
  if (!g) return null;
  const m = new THREE.Mesh(g, mat);
  m.name = part;
  m.castShadow = true;
  m.receiveShadow = true;
  return m;
}

function addParts(parent: THREE.Object3D, tools: ToolAssets, spec: Array<[string, THREE.Material]>): void {
  for (const [part, mat] of spec) {
    const m = toolPart(tools, part, mat);
    if (m) parent.add(m);
  }
}

function applyPose(obj: THREE.Object3D, pose: ToolPose): void {
  obj.position.set(...pose.position);
  obj.quaternion.set(...pose.quaternion).normalize();
}

/** Socket-head cap screw, axis along `axis` (unit), head bottom-centred at `seat`. */
function capScrew(bag: ResourceBag, steel: THREE.Material, socket: THREE.Material, seat: THREE.Vector3, axis: THREE.Vector3, r = 0.0026, h = 0.0018): THREE.Group {
  const g = new THREE.Group();
  g.add(mesh(bag.geo(new THREE.CylinderGeometry(r, r, h, 20)), steel, 0, h / 2, 0, false));
  g.add(mesh(bag.geo(new THREE.CylinderGeometry(r * 0.48, r * 0.48, 0.0003, 6)), socket, 0, h + 0.00005, 0, false));
  g.quaternion.setFromUnitVectors(new THREE.Vector3(0, 1, 0), axis.clone().normalize());
  g.position.copy(seat);
  return g;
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

// ------------------------------------------------------------------ Seeed reCamera 2002w

export interface ReCameraOptions {
  /** Uniform scale (1 = real 40 x 40 x 36.5 mm unit). */
  scale?: number;
  /** Draw the 'reCamera' silkscreen on the top plate. */
  label?: boolean;
}

/**
 * Seeed reCamera 2002w in its own frame: optical axis +X (lens at +X), top plate +Z,
 * body centred on the origin (x in [-0.01825, 0.01825], y/z in [-0.02, 0.02]).
 * Every geometry / material / texture is registered in `bag`.
 */
export function buildReCameraUnit(bag: ResourceBag, opts: ReCameraOptions = {}): THREE.Group {
  const root = new THREE.Group();
  root.name = 'recamera_2002w';
  const u = new THREE.Group();
  u.scale.setScalar(opts.scale ?? 1);
  root.add(u);

  const alu = bag.mat(std(0xa9b1ba, 0.86, 0.26));
  const flute = bag.mat(std(0x2a2f36, 0.7, 0.42));
  const rear = bag.mat(std(0x1a1d22, 0.18, 0.72));
  const port = bag.mat(std(0x050608, 0.4, 0.5));
  const face = bag.mat(new THREE.MeshPhysicalMaterial({ color: 0x07080b, metalness: 0.3, roughness: 0.18, clearcoat: 1, clearcoatRoughness: 0.05 }));
  const barrel = bag.mat(std(0x15171b, 0.72, 0.3, { side: THREE.DoubleSide }));
  const glass = bag.mat(
    new THREE.MeshPhysicalMaterial({ color: 0x241c52, metalness: 0.15, roughness: 0.08, clearcoat: 1, clearcoatRoughness: 0.02, side: THREE.DoubleSide })
  );
  const led = (hex: number, k: number) => bag.mat(std(hex, 0, 0.4, { emissive: new THREE.Color(hex), emissiveIntensity: k }));

  // matte B3 CAN/PoE rear cover, CNC aluminium middle body, glossy obsidian faceplate
  u.add(mesh(bag.geo(rbox(0.0095, 0.0392, 0.0392, 0.0035, 3)), rear, -0.0135, 0, 0));
  u.add(mesh(bag.geo(rbox(0.0012, 0.009, 0.0035, 0.0005)), port, -0.0183, 0, -0.008, false));
  u.add(mesh(bag.geo(rbox(0.0012, 0.006, 0.0035, 0.0005)), port, -0.0183, 0.011, -0.008, false));
  u.add(mesh(bag.geo(rbox(0.022, 0.04, 0.04, 0.003, 3)), alu, -0.0005, 0, 0));
  u.add(mesh(bag.geo(rbox(0.0078, 0.04, 0.04, 0.003, 3)), face, 0.0143, 0, 0));
  // cooling flutes on both side walls
  const fluteGeo = bag.geo(box(0.0011, 0.0004, 0.03));
  for (let k = 0; k < 5; k++) {
    for (const y of [0.0201, -0.0201]) u.add(mesh(fluteGeo, flute, -0.009 + k * 0.0035, y, 0, false));
  }
  // stepped M12 wide-angle lens barrel + multi-coated convex optic
  u.add(
    mesh(
      bag.geo(latheX([[0.0001, 0.0182], [0.0085, 0.0182], [0.0085, 0.0232], [0.0074, 0.0236], [0.0074, 0.0266], [0.006, 0.0266], [0.006, 0.0258]], 40)),
      barrel
    )
  );
  u.add(mesh(bag.geo(torusX(0.0085, 0.0004, 40)), flute, 0.0207, 0, 0, false));
  u.add(mesh(bag.geo(latheX([[0.006, 0.0258], [0.0058, 0.0263], [0.0045, 0.0268], [0.0025, 0.0271], [0.0001, 0.0272]], 40)), glass, 0, 0, 0, false));
  // 4 white SMD fill LEDs on the bezel corners, 3 status LEDs (power / eMMC / IO)
  const fillGeo = bag.geo(box(0.0008, 0.0035, 0.0025));
  const fill = led(0xffffff, 1.2);
  for (const y of [0.0135, -0.0135]) for (const z of [0.0135, -0.0135]) u.add(mesh(fillGeo, fill, 0.0183, y, z, false));
  const statGeo = bag.geo(box(0.0006, 0.0018, 0.0012));
  [0x22c55e, 0x38bdf8, 0xf59e0b].forEach((hex, i) => u.add(mesh(statGeo, led(hex, 1.8), 0.0183, 0.008 + i * 0.0035, -0.0165, false)));

  if (opts.label !== false) {
    const tex = bag.tex(
      canvasTexture(512, 160, (c, w, h) => {
        c.clearRect(0, 0, w, h);
        c.fillStyle = '#1b2027';
        c.font = '700 92px "Inter", "Helvetica Neue", Arial, sans-serif';
        c.textBaseline = 'middle';
        c.textAlign = 'left';
        c.fillText('reCamera', 64, h / 2 + 4);
        c.fillStyle = '#92c81c';
        c.beginPath();
        c.arc(34, h / 2, 16, 0, Math.PI * 2);
        c.fill();
      })
    );
    const labelMat = bag.mat(
      new THREE.MeshStandardMaterial({ map: tex, transparent: true, alphaTest: 0.05, metalness: 0.2, roughness: 0.5, polygonOffset: true, polygonOffsetFactor: -2 })
    );
    // text runs along Y on the top plate, read from the rear of the camera
    const lg = bag.geo(new THREE.PlaneGeometry(0.034, 0.0095));
    lg.rotateZ(Math.PI / 2);
    u.add(mesh(lg, labelMat, 0.0035, 0, 0.02006, false));
  }
  return root;
}

/**
 * Seeed reCamera 2002w from the real CAD (tools.bin `recamera_2002w`): S101 front cover, glass-4040 cover glass,
 * ribbed aluminium core cooler, B3_CAN rear cover. Same canonical frame as buildReCameraUnit (optical axis +X,
 * mic-grille plate +Z, centred on the origin). Only flush optical / silkscreen details are added on top.
 */
export function buildAuthenticReCameraUnit(tools: ToolAssets, bag: ResourceBag, opts: ReCameraOptions = {}): THREE.Group {
  const root = new THREE.Group();
  root.name = 'recamera_2002w';
  const u = new THREE.Group();
  u.scale.setScalar(opts.scale ?? 1);
  root.add(u);

  const cover = bag.mat(std(0x13171d, 0.15, 0.62));
  const glass = bag.mat(new THREE.MeshPhysicalMaterial({ color: 0x141028, metalness: 0.2, roughness: 0.06, clearcoat: 1, clearcoatRoughness: 0.04 }));
  const cooler = bag.mat(std(0xb6bfc9, 0.86, 0.24));
  const rear = bag.mat(std(0x1a1e25, 0.18, 0.68));
  addParts(u, tools, [
    ['recamera_front_cover', cover],
    ['recamera_front_glass', glass],
    ['recamera_core_cooler', cooler],
    ['recamera_rear_b3_can', rear],
  ]);

  // M12 lens in the S101 sensor cutout (x 0.0172 .. 0.0245): dark anodized bezel ring + multi-coated optic
  const bezel = bag.mat(std(0x16191e, 0.7, 0.32, { side: THREE.DoubleSide }));
  const optic = bag.mat(
    new THREE.MeshPhysicalMaterial({ color: 0x241c52, metalness: 0.15, roughness: 0.05, clearcoat: 1, clearcoatRoughness: 0.02, iridescence: 0.6, side: THREE.DoubleSide })
  );
  u.add(mesh(bag.geo(latheX([[0.006, 0.0172], [0.0078, 0.0172], [0.0078, 0.0228], [0.0072, 0.0233], [0.0072, 0.024], [0.0058, 0.024], [0.0058, 0.0236]], 40)), bezel, 0, 0, 0, false));
  u.add(mesh(bag.geo(torusX(0.0075, 0.0003, 40)), bag.mat(std(0x2f353d, 0.8, 0.3)), 0.0231, 0, 0, false));
  u.add(mesh(bag.geo(latheX([[0.0058, 0.0236], [0.0052, 0.0241], [0.0035, 0.0244], [0.0001, 0.0245]], 40)), optic, 0, 0, 0, false));

  // 4 white fill-LED dies in the bezel corner cutouts + 3 status LEDs, flush on the cover glass (x 0.01805)
  const led = (hex: number, k: number) => bag.mat(std(hex, 0, 0.4, { emissive: new THREE.Color(hex), emissiveIntensity: k }));
  const fillGeo = bag.geo(box(0.0003, 0.003, 0.0022));
  const fill = led(0xffffff, 1.2);
  for (const y of [0.0135, -0.0135]) for (const z of [0.0135, -0.0135]) u.add(mesh(fillGeo, fill, 0.0182, y, z, false));
  const statGeo = bag.geo(box(0.0003, 0.0016, 0.001));
  [0x22c55e, 0x38bdf8, 0xf59e0b].forEach((hex, i) => u.add(mesh(statGeo, led(hex, 1.8), 0.0182, 0.008 + i * 0.0035, -0.0165, false)));

  if (opts.label !== false) {
    const tex = bag.tex(
      canvasTexture(512, 144, (c, w, h) => {
        c.clearRect(0, 0, w, h);
        c.fillStyle = '#2a3038';
        c.font = '700 84px "Inter", "Helvetica Neue", Arial, sans-serif';
        c.textBaseline = 'middle';
        c.textAlign = 'left';
        c.fillText('reCamera', 70, h / 2 + 4);
        c.fillStyle = '#92c81c';
        c.beginPath();
        c.arc(36, h / 2, 15, 0, Math.PI * 2);
        c.fill();
      })
    );
    const labelMat = bag.mat(
      new THREE.MeshStandardMaterial({ map: tex, transparent: true, alphaTest: 0.05, metalness: 0.3, roughness: 0.5, polygonOffset: true, polygonOffsetFactor: -2 })
    );
    // silkscreen on the +Z face of the core cooler, x in [-0.0018, 0.0058] (inside [-0.006, 0.010]), text along Y
    const lg = bag.geo(new THREE.PlaneGeometry(0.027, 0.0076));
    lg.rotateZ(Math.PI / 2);
    u.add(mesh(lg, labelMat, 0.002, 0, 0.02008, false));
  }
  return root;
}

type ToolKind = 'default' | 'wide_cup_gripper' | 'suction' | 'screwdriver' | 'soft_finray_gripper' | 'thin_compliant_gripper';

export class B601RobotVisual {
  /** Robot root in MuJoCo world coordinates (add under the Z-up root group). */
  readonly object = new THREE.Group();
  private readonly links = new Map<string, THREE.Object3D>();
  private readonly linkMeshes = new Map<string, THREE.Object3D>();
  private readonly fingerBladeMeshes: THREE.Object3D[] = [];
  private readonly motion = new Map<string, MotionJoint>();
  private readonly bag = new ResourceBag();
  private readonly toolAssets: ToolAssets;
  private kind: ToolKind = 'default';
  /** Tool kind -> groups (attached to end_link and/or the finger motion links). */
  private readonly tools = new Map<ToolKind, THREE.Object3D[]>();
  private suctionLed: THREE.MeshStandardMaterial | null = null;
  private suctionTubes: Array<{ mesh: THREE.Mesh; side: 1 | -1 }> = [];
  private tubeFinger = Number.NaN;
  private driverLed: THREE.MeshStandardMaterial | null = null;
  private driverBit: THREE.Object3D | null = null;
  private driverCarriage: THREE.Object3D | null = null;
  private spindleRpm = 0;
  private torqueReached = false;
  private bitAngle = 0;
  private finger = 0;

  constructor(assets: B601Assets) {
    this.object.name = 'b601dm_visual';
    const { urdf, partsByLink, tools } = assets;
    this.toolAssets = tools;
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
          if (/_finger_black$/.test(part.part)) this.fingerBladeMeshes.push(m);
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
    const end = this.links.get('end_link');
    if (end) end.add(this.buildWristReCamera());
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
    // every rail-mounted tool (default blades, 0° cup-ring jaws, suction fingers) rides the same two carriages
    this.finger = THREE.MathUtils.clamp(-g * JAW_M_PER_RAD, 0, FINGER_MAX_M);
    this.setJoint('left_finger_joint', this.finger);
    this.setJoint('right_finger_joint', this.finger);
    if (this.kind === 'suction') this.updateSuctionTubes();
  }

  applySnapshot(snap: SimSnapshot): void {
    this.setPositions(snap.positions || []);
    const io = snap.io || {};
    this.spindleRpm = Number(io['spindle_rpm'] ?? 0) || 0;
    this.torqueReached = io['torque_reached'] === true || io['torque_reached'] === 1;
    if (this.suctionLed) {
      const on = io['vacuum'] === true || io['vacuum'] === 1;
      const engaged = io['vacuum_engaged'] === true || io['vacuum_engaged'] === 1;
      setGlow(this.suctionLed, on ? (engaged ? 0x34d399 : 0x22d3ee) : null, 2.6);
    }
    if (this.driverLed) {
      setGlow(this.driverLed, this.spindleRpm > 0 ? 0x4ade80 : this.torqueReached ? 0xf59e0b : null, 2.4);
    }
  }

  /** Per-frame animation (bit rotation, floating-carriage compression). */
  animate(dtS: number): void {
    if (this.kind !== 'screwdriver') return;
    if (this.driverBit && this.spindleRpm !== 0) {
      this.bitAngle = (this.bitAngle + ((this.spindleRpm * 2 * Math.PI) / 60) * dtS) % (Math.PI * 2);
      this.driverBit.rotation.x = this.bitAngle;
    }
    if (this.driverCarriage) {
      const target = this.spindleRpm > 0 || this.torqueReached ? -DRIVER_COMPRESS_M : 0;
      const k = 1 - Math.exp(-Math.max(0, dtS) * 18);
      this.driverCarriage.position.x += (target - this.driverCarriage.position.x) * k;
      if (this.driverBit) this.driverBit.position.x = this.toolAssets.poses.screwdriver_bit_origin_end_link[0] + this.driverCarriage.position.x;
    }
  }

  setTool(toolId: ToolId): void {
    const kind: ToolKind =
      toolId === 'wide_cup_gripper' ||
      toolId === 'suction' ||
      toolId === 'screwdriver' ||
      toolId === 'soft_finray_gripper' ||
      toolId === 'thin_compliant_gripper'
        ? toolId
        : 'default';
    this.kind = kind;
    // gripper_base rail + carriages stay mounted for every rail tool; the screwdriver replaces the whole gripper
    const housing = this.linkMeshes.get('end_link');
    if (housing) housing.visible = kind !== 'screwdriver';
    for (const f of FINGER_LINKS) {
      const vis = this.linkMeshes.get(f);
      if (vis) vis.visible = kind !== 'screwdriver';
    }
    for (const m of this.fingerBladeMeshes) m.visible = kind === 'default';
    if (kind !== 'default' && !this.tools.has(kind)) {
      const built =
        kind === 'wide_cup_gripper'
          ? this.buildWideCup()
          : kind === 'suction'
            ? this.buildSuction()
            : kind === 'soft_finray_gripper'
              ? this.buildSoftFinray()
              : kind === 'thin_compliant_gripper'
                ? this.buildThinCompliant()
                : this.buildScrewdriver();
      this.tools.set(kind, built);
    }
    this.tools.forEach((objs, k) => objs.forEach((o) => (o.visible = k === kind)));
    if (kind === 'suction') {
      this.tubeFinger = Number.NaN;
      this.updateSuctionTubes();
    }
  }

  /** Attaches `obj` to a URDF link frame and names it; returns obj. */
  private attach(link: string, obj: THREE.Object3D, name: string): THREE.Object3D {
    obj.name = name;
    this.links.get(link)?.add(obj);
    return obj;
  }

  // ---------------------------------------------------------------- end-effectors (end_link frame: -X toward link6)

  /**
   * Permanent wrist reCamera on end_link (visible for every tool): CAD v8 cradle (38° nose-down, J7 clamp) with its
   * removable top pressure bar, the CAD reCamera at poses.b601_cam_in_end_link, braided cable to the link6 clip.
   */
  private buildWristReCamera(): THREE.Group {
    const b = this.bag;
    const t = this.toolAssets;
    const g = new THREE.Group();
    g.name = 'wrist_recamera';
    const pa12 = b.mat(std(0x1d222b, 0.16, 0.58));
    const bar = b.mat(std(0x242933, 0.55, 0.34));
    const green = b.mat(std(0x92c81c, 0.18, 0.34));
    const steel = b.mat(std(0xd4d9df, 0.9, 0.2));
    const socket = b.mat(std(0x0b0d10, 0.4, 0.6));
    const braid = b.mat(std(0x0b0d10, 0.25, 0.78));
    addParts(g, t, [
      ['b601_recamera_mount_v8_body', pa12],
      ['b601_recamera_mount_v8_top_bar', bar],
    ]);

    // top bar: tilted 38° (top face from (-0.0769, 0.0985) to (-0.0564, 0.0825) in x/z); outward normal n
    const n = new THREE.Vector3(0.616, 0, 0.788);
    // M3 socket caps in the two bar holes (CAD hole axes at x = -0.0636, z = 0.0862 mid-plane, y = +0.0242 / -0.0233)
    for (const y of [0.0242, -0.0233]) {
      const seat = new THREE.Vector3(-0.0636, y, 0.0862).addScaledVector(n, 0.0017);
      g.add(capScrew(b, steel, socket, seat, n));
    }
    // Seeed-green chamfer stripe along the front edge of the bar
    const stripe = mesh(b.geo(box(0.0012, 0.05, 0.0003)), green, 0, 0.0005, 0, false);
    stripe.position.set(-0.0596, 0.0005, 0.0849).addScaledVector(n, 0.00016);
    stripe.rotation.y = (38 * Math.PI) / 180;
    g.add(stripe);

    const cam = buildAuthenticReCameraUnit(t, b);
    applyPose(cam, t.poses.b601_cam_in_end_link);
    g.add(cam);

    // braided USB-C/CAN cable: B3_CAN rear port (camera-local (-0.0183, 0, -0.006)) out through the cradle back plate,
    // then down to the link6 cable clip at x = -0.148 (stays at y = 0: clear of sd_body on -Y_end and of the palm)
    cam.updateMatrix();
    const out = new THREE.Vector3(-1, 0, 0).applyQuaternion(cam.quaternion);
    const p0 = new THREE.Vector3(-0.0183, 0, -0.006).applyMatrix4(cam.matrix);
    const p1 = p0.clone().addScaledVector(out, 0.008);
    const cable = new THREE.CatmullRomCurve3([
      p0,
      p1,
      p1.clone().addScaledVector(out, 0.012).add(new THREE.Vector3(-0.004, 0, -0.004)),
      new THREE.Vector3(-0.1445, 0, 0.066),
      new THREE.Vector3(-0.1478, 0, 0.044),
      new THREE.Vector3(-0.148, 0, 0.03),
    ]);
    g.add(mesh(b.geo(new THREE.TubeGeometry(cable, 56, 0.0021, 10, false)), braid, 0, 0, 0, false));
    const grommet = mesh(b.geo(torusX(0.0026, 0.0008, 16)), socket, 0, 0, 0, false);
    grommet.position.copy(p0).addScaledVector(out, 0.0034);
    grommet.quaternion.copy(cam.quaternion);
    g.add(grommet);
    g.add(mesh(b.geo(new THREE.CylinderGeometry(0.0032, 0.0032, 0.005, 16)), braid, -0.148, 0, 0.031));
    return g;
  }

  /**
   * 0° coaxial Cup Ring fingers (B601_Cup_Ring_Finger_L/R): CNC aluminium jaw + silicone liner bolted onto each rail
   * carriage (finger link frames). Closed (q_finger = 0) the flat crush-stop lands meet at y = 0 -> Ø47.2 mm bore;
   * the carriages' own travel opens the ring, so no extra jaw offset is applied.
   */
  private buildWideCup(): THREE.Object3D[] {
    const b = this.bag;
    const t = this.toolAssets;
    const alu = b.mat(std(0xbcc4cd, 0.82, 0.26));
    const liner = b.mat(std(0x17393b, 0.02, 0.62));
    const steel = b.mat(std(0xd0d5db, 0.9, 0.22));
    const socket = b.mat(std(0x0b0d10, 0.4, 0.6));
    const out: THREE.Object3D[] = [];
    for (const [link, s, side] of [
      ['left_finger', 'L', 1],
      ['right_finger', 'R', -1],
    ] as const) {
      const g = new THREE.Group();
      addParts(g, t, [
        [`cup_ring_jaw_${s}`, alu],
        [`cup_ring_liner_${s}`, liner],
      ]);
      // 2x M3 socket caps seated in the flange counterbores (floor x = -0.058, y = ±0.0183, z = ±0.009), axis +X
      for (const z of [0.009, -0.009]) g.add(capScrew(b, steel, socket, new THREE.Vector3(-0.058, side * 0.0183, z), new THREE.Vector3(1, 0, 0), 0.0026, 0.0028));
      out.push(this.attach(link, g, `tool_wide_cup_${s === 'L' ? 'left' : 'right'}`));
    }
    return out;
  }

  /**
   * Authentic Seeed Soft FinRay fingers (Soft_Gripper_Mount + Soft_Gripper_Finger CAD meshes from tools.bin):
   * charcoal PA12 mount bolted flush to each B601 rail carriage + compliant matte teal TPU FinRay lattice finger
   * with inward-facing contact wall + 3x M3 retention cap screws seated on the top mount face.
   */
  private buildSoftFinray(): THREE.Object3D[] {
    const b = this.bag;
    const t = this.toolAssets;
    const pa12 = b.mat(std(0x1f242c, 0.16, 0.56));
    const tpu = b.mat(
      new THREE.MeshPhysicalMaterial({
        color: 0x159a6e,
        metalness: 0.0,
        roughness: 0.52,
        sheen: 0.35,
        sheenColor: new THREE.Color(0x5eead4),
      })
    );
    const steel = b.mat(std(0xd0d5db, 0.9, 0.22));
    const socket = b.mat(std(0x0b0d10, 0.4, 0.6));
    const upZ = new THREE.Vector3(0, 0, 1);

    const out: THREE.Object3D[] = [];
    for (const [link, s, name, side] of [
      ['left_finger', 'L', 'tool_soft_finray_left', 1],
      ['right_finger', 'R', 'tool_soft_finray_right', -1],
    ] as const) {
      const g = new THREE.Group();
      addParts(g, t, [
        [`finray_mount_${s}`, pa12],
        [`finray_finger_${s}`, tpu],
      ]);
      // 3x M3 retention cap screws on the top mount face (z = +0.01675 m) aligned to the CAD pin holes
      for (const [x, y] of [
        [-0.05696, 0.02878],
        [-0.05696, 0.00878],
        [-0.04296, 0.02878],
      ] as const) {
        g.add(capScrew(b, steel, socket, new THREE.Vector3(x, side * y, 0.01675), upZ, 0.0023, 0.0014));
      }
      out.push(this.attach(link, g, name));
    }
    return out;
  }

  /**
   * 3 mm thin compliant TPU parallel tips bolted onto each B601 rail carriage for tight-clearance bracket mating
   * and non-prehensile hinged cover flipping.
   */
  private buildThinCompliant(): THREE.Object3D[] {
    const b = this.bag;
    const mountMat = b.mat(std(0x232933, 0.35, 0.45));
    const steel = b.mat(std(0xd0d5db, 0.9, 0.22));
    const socket = b.mat(std(0x0b0d10, 0.4, 0.6));
    const bladeMat = b.mat(
      new THREE.MeshPhysicalMaterial({
        color: 0x1ea870,
        metalness: 0.0,
        roughness: 0.48,
        sheen: 0.3,
        sheenColor: new THREE.Color(0x6ee7b7),
      })
    );
    const out: THREE.Object3D[] = [];
    for (const [link, name, side] of [
      ['left_finger', 'tool_thin_compliant_left', 1],
      ['right_finger', 'tool_thin_compliant_right', -1],
    ] as const) {
      const g = new THREE.Group();
      // PA12 carriage flange bolted flush onto the B601 rail carriage (x=-0.064..-0.040, y=±0.005..±0.031)
      g.add(mesh(b.geo(rbox(0.024, 0.026, 0.028, 0.0018)), mountMat, -0.052, side * 0.018, 0));
      // 2x M3 socket caps seated on the carriage flange (x=-0.058, y=±0.0183, z=±0.009)
      for (const z of [0.009, -0.009]) {
        g.add(capScrew(b, steel, socket, new THREE.Vector3(-0.058, side * 0.0183, z), new THREE.Vector3(1, 0, 0), 0.0024, 0.0024));
      }
      // Step-in transition bridge from carriage flange (y=±0.018) to inner blade root (y=±0.004, x=-0.044..-0.020)
      g.add(mesh(b.geo(rbox(0.024, 0.018, 0.016, 0.0015)), mountMat, -0.032, side * 0.010, 0));
      // 3 mm thin compliant TPU blade extending forward from mount (x=-0.022..+0.034)
      g.add(mesh(b.geo(rbox(0.056, 0.0032, 0.013, 0.0008)), bladeMat, 0.006, side * 0.0022, 0));
      out.push(this.attach(link, g, name));
    }
    return out;
  }

  /**
   * Dual suction fingers on the B601 rail carriages (finger link frames) + vacuum manifold / solenoid under the
   * gripper base (end_link, z < -0.0345, clear of the wrist reCamera on +Z) with PU air lines to each moving stem.
   */
  private buildSuction(): THREE.Object3D[] {
    const b = this.bag;
    const t = this.toolAssets;
    const pa12 = b.mat(std(0x1c2433, 0.14, 0.6));
    const brass = b.mat(std(0xc9a14a, 0.88, 0.32));
    const bellows = b.mat(new THREE.MeshPhysicalMaterial({ color: 0x1d74d8, metalness: 0, roughness: 0.5, sheen: 0.4, sheenColor: new THREE.Color(0x67e8f9) }));
    const anod = b.mat(std(0x2b323c, 0.72, 0.32));
    const coil = b.mat(std(0x111418, 0.3, 0.5));
    const out: THREE.Object3D[] = [];
    const elbowGeo = b.geo(new THREE.CylinderGeometry(0.0021, 0.0021, 0.006, 12));
    for (const [link, s] of [
      ['left_finger', 'L'],
      ['right_finger', 'R'],
    ] as const) {
      const g = new THREE.Group();
      addParts(g, t, [
        [`suction_finger_${link === 'left_finger' ? 'left' : 'right'}`, pa12],
        [`suction_hardware_brass_${s}`, brass],
        [`suction_bellows_${s}`, bellows],
      ]);
      // brass barb elbow on the -Z side of the stem (stem axis y = ±0.018, z = 0)
      const elbow = mesh(elbowGeo, brass, -0.03, s === 'L' ? 0.018 : -0.018, -0.0115, false);
      elbow.rotation.x = Math.PI / 2;
      g.add(elbow);
      out.push(this.attach(link, g, `tool_suction_${s === 'L' ? 'left' : 'right'}`));
    }
    // manifold block x [-0.100, -0.076], y ±0.016, z [-0.0475, -0.0345] under the gripper base + solenoid coil
    const m = new THREE.Group();
    m.add(mesh(b.geo(rbox(0.024, 0.032, 0.013, 0.002)), anod, -0.088, 0, -0.041));
    m.add(mesh(b.geo(rbox(0.014, 0.018, 0.007, 0.0015)), coil, -0.091, 0, -0.051));
    const barbGeo = b.geo(cylX(0.0021, 0.0021, 0.004, 12));
    for (const y of [0.01, -0.01]) m.add(mesh(barbGeo, brass, -0.074, y, -0.044, false));
    this.suctionLed = b.mat(std(0x0b1220, 0.1, 0.35, { emissive: new THREE.Color(0x22d3ee), emissiveIntensity: 0.05 }));
    m.add(mesh(b.geo(box(0.0006, 0.005, 0.0026)), this.suctionLed, -0.0757, 0, -0.0385, false));
    out.push(this.attach('end_link', m, 'tool_suction_manifold'));
    // translucent PU air lines (end_link frame), re-shaped as the carriages slide
    const hose = b.mat(new THREE.MeshPhysicalMaterial({ color: 0x9ae6f5, metalness: 0, roughness: 0.18, transparent: true, opacity: 0.6, clearcoat: 0.6 }));
    this.suctionTubes = [];
    for (const side of [1, -1] as const) {
      const tube = new THREE.Mesh(new THREE.BufferGeometry(), hose);
      tube.castShadow = false;
      m.add(tube);
      this.suctionTubes.push({ mesh: tube, side });
    }
    return out;
  }

  /** Rebuilds the two air lines from the manifold barbs to the finger elbows when the finger travel changed. */
  private updateSuctionTubes(): void {
    if (!this.suctionTubes.length || Math.abs(this.finger - this.tubeFinger) < 0.0004) return;
    this.tubeFinger = this.finger;
    for (const { mesh: tube, side } of this.suctionTubes) {
      // finger joints are pure ±Y translations of the rail carriages in end_link
      const y = side * (0.018 + this.finger);
      const start = new THREE.Vector3(-0.072, side * 0.01, -0.044);
      const end = new THREE.Vector3(-0.03, y, -0.0145);
      const curve = new THREE.CatmullRomCurve3([
        start,
        new THREE.Vector3(-0.064, side * 0.012, -0.047),
        new THREE.Vector3(-0.05, (side * 0.012 + y) / 2, -0.04),
        new THREE.Vector3(-0.034, y, -0.026),
        end,
      ]);
      tube.geometry.dispose();
      tube.geometry = new THREE.TubeGeometry(curve, 28, 0.0017, 8, false);
    }
  }

  /**
   * Fixed-mount screwdriver (replaces the gripper): CF-PETG stator with MGN7 rail / springs / switch, floating
   * SD-CA300L carriage that compresses 3 mm toward -X_end while driving, PH1 bit spinning about +X at spindleRpm.
   */
  private buildScrewdriver(): THREE.Object3D[] {
    const b = this.bag;
    const t = this.toolAssets;
    const fixed = new THREE.Group();
    addParts(fixed, t, [
      ['sd_body', b.mat(std(0x1a1e24, 0.12, 0.66))],
      ['sd_rail', b.mat(std(0xdfe4ea, 0.92, 0.14))],
      ['sd_springs', b.mat(std(0xa9b2bc, 0.85, 0.3))],
      ['sd_switch', b.mat(std(0x111418, 0.3, 0.5))],
    ]);
    // status LED on the switch housing top face (sd_switch z max 0.0304)
    this.driverLed = b.mat(std(0x0b0f14, 0.1, 0.3, { emissive: new THREE.Color(0x4ade80), emissiveIntensity: 0.05 }));
    fixed.add(mesh(b.geo(box(0.004, 0.0028, 0.0005)), this.driverLed, -0.0574, -0.0144, 0.0306, false));

    const carriage = new THREE.Group();
    addParts(carriage, t, [
      ['sd_carriage_clamp', b.mat(std(0x262b33, 0.25, 0.55))],
      ['sd_driver_housing', b.mat(std(0x3b4048, 0.78, 0.34))],
      ['sd_guide_holder', b.mat(std(0x2a2f37, 0.6, 0.4))],
      ['sd_guide_sleeve', b.mat(std(0xc3c9d0, 0.88, 0.3))],
    ]);
    this.driverCarriage = carriage;

    const bit = new THREE.Group();
    addParts(bit, t, [['sd_ph1_bit', b.mat(std(0x9aa3ad, 0.9, 0.22))]]);
    bit.position.set(...t.poses.screwdriver_bit_origin_end_link);
    this.driverBit = bit;
    return [this.attach('end_link', fixed, 'tool_screwdriver_fixed'), this.attach('end_link', carriage, 'tool_screwdriver_carriage'), this.attach('end_link', bit, 'tool_screwdriver_bit')];
  }

  dispose(): void {
    this.object.removeFromParent();
    this.suctionTubes.forEach((s) => s.mesh.geometry.dispose());
    // Shared arm / tool geometry stays cached at module level; only per-instance resources are freed.
    this.bag.dispose();
  }
}
