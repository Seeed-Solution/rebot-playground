/**
 * Small GPU-resource helpers shared by the robot and scene visuals.
 * All geometry here is authored in MuJoCo frames (Z up, metres).
 */

import * as THREE from 'three';
import { RoundedBoxGeometry } from 'three/examples/jsm/geometries/RoundedBoxGeometry.js';

/** Tracks geometries / materials / textures created for one build so they can be freed together. */
export class ResourceBag {
  private readonly geos = new Set<THREE.BufferGeometry>();
  private readonly mats = new Set<THREE.Material>();
  private readonly texs = new Set<THREE.Texture>();

  geo<T extends THREE.BufferGeometry>(g: T): T {
    this.geos.add(g);
    return g;
  }

  mat<T extends THREE.Material>(m: T): T {
    this.mats.add(m);
    return m;
  }

  tex<T extends THREE.Texture>(t: T): T {
    this.texs.add(t);
    return t;
  }

  dispose(): void {
    this.geos.forEach((g) => g.dispose());
    this.mats.forEach((m) => m.dispose());
    this.texs.forEach((t) => t.dispose());
    this.geos.clear();
    this.mats.clear();
    this.texs.clear();
  }
}

/** Cylinder whose axis is +Z (radiusTop at +Z). */
export function cylZ(rTop: number, rBot: number, h: number, seg = 24, open = false): THREE.BufferGeometry {
  const g = new THREE.CylinderGeometry(rTop, rBot, h, seg, 1, open);
  g.rotateX(Math.PI / 2);
  return g;
}

/** Cylinder whose axis is +X (radiusTop at +X). */
export function cylX(rTop: number, rBot: number, h: number, seg = 24, open = false): THREE.BufferGeometry {
  const g = new THREE.CylinderGeometry(rTop, rBot, h, seg, 1, open);
  g.rotateZ(-Math.PI / 2);
  return g;
}

/** Lathe profile given as [radius, height] pairs revolved around +Z. */
export function latheZ(profile: Array<[number, number]>, seg = 32): THREE.BufferGeometry {
  const g = new THREE.LatheGeometry(
    profile.map(([r, h]) => new THREE.Vector2(r, h)),
    seg
  );
  g.rotateX(Math.PI / 2);
  return g;
}

/** Lathe profile given as [radius, x] pairs revolved around +X. */
export function latheX(profile: Array<[number, number]>, seg = 32): THREE.BufferGeometry {
  const g = new THREE.LatheGeometry(
    profile.map(([r, h]) => new THREE.Vector2(r, h)),
    seg
  );
  g.rotateZ(-Math.PI / 2);
  return g;
}

/** Torus lying in the XY plane (axis +Z). */
export function torusZ(r: number, tube: number, seg = 32): THREE.BufferGeometry {
  return new THREE.TorusGeometry(r, tube, 8, seg);
}

/** Torus whose axis is +X. */
export function torusX(r: number, tube: number, seg = 32): THREE.BufferGeometry {
  const g = new THREE.TorusGeometry(r, tube, 8, seg);
  g.rotateY(Math.PI / 2);
  return g;
}

/** Rounded box with full extents (sx, sy, sz); radius clamped to the smallest half extent. */
export function rbox(sx: number, sy: number, sz: number, radius: number, segments = 2): THREE.BufferGeometry {
  const r = Math.max(0.0001, Math.min(radius, sx / 2 - 1e-5, sy / 2 - 1e-5, sz / 2 - 1e-5));
  return new RoundedBoxGeometry(sx, sy, sz, segments, r);
}

export function box(sx: number, sy: number, sz: number): THREE.BufferGeometry {
  return new THREE.BoxGeometry(sx, sy, sz);
}

export function std(
  color: THREE.ColorRepresentation,
  metalness: number,
  roughness: number,
  extra: THREE.MeshStandardMaterialParameters = {}
): THREE.MeshStandardMaterial {
  const c = new THREE.Color(color);
  return new THREE.MeshStandardMaterial({ color: c, metalness, roughness, ...extra });
}

export function mesh(
  geo: THREE.BufferGeometry,
  mat: THREE.Material,
  x = 0,
  y = 0,
  z = 0,
  shadow = true
): THREE.Mesh {
  const m = new THREE.Mesh(geo, mat);
  m.position.set(x, y, z);
  m.castShadow = shadow;
  m.receiveShadow = true;
  return m;
}

/** Canvas texture (sRGB) drawn once. */
export function canvasTexture(
  w: number,
  h: number,
  draw: (ctx: CanvasRenderingContext2D, w: number, h: number) => void,
  opts: { repeat?: [number, number]; colorSpace?: THREE.ColorSpace } = {}
): THREE.CanvasTexture {
  const canvas = document.createElement('canvas');
  canvas.width = w;
  canvas.height = h;
  const ctx = canvas.getContext('2d');
  if (ctx) draw(ctx, w, h);
  const t = new THREE.CanvasTexture(canvas);
  t.colorSpace = opts.colorSpace ?? THREE.SRGBColorSpace;
  t.anisotropy = 4;
  if (opts.repeat) {
    t.wrapS = THREE.RepeatWrapping;
    t.wrapT = THREE.RepeatWrapping;
    t.repeat.set(opts.repeat[0], opts.repeat[1]);
  }
  t.needsUpdate = true;
  return t;
}

/** Sets an emissive indicator material on/off without touching shader defines. */
export function setGlow(mat: THREE.MeshStandardMaterial, hex: number | null, intensity = 2.2): void {
  if (hex === null) {
    mat.emissiveIntensity = 0.05;
  } else {
    mat.emissive.setHex(hex);
    mat.emissiveIntensity = intensity;
  }
}
