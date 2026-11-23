import * as THREE from 'three';
import { describe, expect, it } from 'vitest';
import { TOOLS } from '../src/ui/Controls.ts';
import { B601RobotVisual } from '../src/ui/RobotVisual.ts';

type B601AssetsFixture = ConstructorParameters<typeof B601RobotVisual>[0];

function withStubCanvasDocument<T>(fn: () => T): T {
  const hadDoc = 'document' in globalThis;
  const origDoc = (globalThis as Record<string, unknown>).document;
  (globalThis as Record<string, unknown>).document = {
    createElement: (tag: string) => {
      if (tag === 'canvas') {
        return {
          width: 0,
          height: 0,
          getContext: () => ({
            clearRect: () => {},
            fillRect: () => {},
            fillText: () => {},
            beginPath: () => {},
            arc: () => {},
            fill: () => {},
            fillStyle: '',
            font: '',
            textBaseline: 'alphabetic',
            textAlign: 'left',
          }),
        };
      }
      return {};
    },
  };
  try {
    return fn();
  } finally {
    if (hadDoc) (globalThis as Record<string, unknown>).document = origDoc;
    else delete (globalThis as Record<string, unknown>).document;
  }
}

function makeSyntheticB601Assets(): B601AssetsFixture {
  const links = new Map<string, B601AssetsFixture['urdf']['links'] extends Map<string, infer V> ? V : never>([
    ['base_link', { name: 'base_link', meshStem: null, visualXyz: [0, 0, 0], visualRpy: [0, 0, 0] }],
    ['end_link', { name: 'end_link', meshStem: null, visualXyz: [0, 0, 0], visualRpy: [0, 0, 0] }],
    ['left_finger', { name: 'left_finger', meshStem: null, visualXyz: [0, 0, 0], visualRpy: [0, 0, 0] }],
    ['right_finger', { name: 'right_finger', meshStem: null, visualXyz: [0, 0, 0], visualRpy: [0, 0, 0] }],
  ]);

  const joints: B601AssetsFixture['urdf']['joints'] = [
    { name: 'wrist_fixed', type: 'fixed', parent: 'base_link', child: 'end_link', xyz: [0, 0, 0], rpy: [0, 0, 0], axis: [1, 0, 0] },
    { name: 'left_finger_joint', type: 'prismatic', parent: 'end_link', child: 'left_finger', xyz: [0, 0, 0], rpy: [0, 0, 0], axis: [0, 1, 0] },
    { name: 'right_finger_joint', type: 'prismatic', parent: 'end_link', child: 'right_finger', xyz: [0, 0, 0], rpy: [0, 0, 0], axis: [0, -1, 0] },
  ];

  const dummyGeo = () => new THREE.BoxGeometry(0.01, 0.01, 0.01);
  const partsByLink: B601AssetsFixture['partsByLink'] = new Map([
    [
      'end_link',
      [
        {
          part: { part: 'gripper_body_grey', rgb: [0.5, 0.5, 0.5], offset: 0, verts: 8, faces: 12, index_bytes: 2, bbox: [0, 0, 0, 1, 1, 1] },
          geometry: dummyGeo(),
        },
      ],
    ],
    [
      'left_finger',
      [
        {
          part: { part: 'left_finger_black', rgb: [0.1, 0.1, 0.1], offset: 0, verts: 8, faces: 12, index_bytes: 2, bbox: [0, 0, 0, 1, 1, 1] },
          geometry: dummyGeo(),
        },
      ],
    ],
  ]);

  return {
    urdf: { root: 'base_link', links, joints },
    partsByLink,
    tools: {
      parts: new Map([
        ['finray_mount_L', dummyGeo()],
        ['finray_finger_L', dummyGeo()],
        ['finray_mount_R', dummyGeo()],
        ['finray_finger_R', dummyGeo()],
      ]),
      links: new Map([
        ['tool_soft_finray_left', ['finray_mount_L', 'finray_finger_L']],
        ['tool_soft_finray_right', ['finray_mount_R', 'finray_finger_R']],
      ]),
      poses: {
        b601_cam_in_end_link: { position: [0, 0, 0], quaternion: [0, 0, 0, 1] },
        so101_cam_in_wrist_geom: { position: [0, 0, 0], quaternion: [0, 0, 0, 1] },
        screwdriver_bit_origin_end_link: [0, 0, 0],
        suction_cup_tips_left: [0, 0, 0],
        suction_cup_tips_right: [0, 0, 0],
      },
    },
  };
}

function countMeshes(root: THREE.Object3D): number {
  let n = 0;
  root.traverse((obj) => {
    if ((obj as THREE.Mesh).isMesh) n++;
  });
  return n;
}

describe('soft_finray_gripper UI and 3D visual wiring', () => {
  it('registers soft_finray_gripper in Controls.TOOLS right after screwdriver', () => {
    const finrayIdx = TOOLS.findIndex((item) => item.id === 'soft_finray_gripper');
    const screwdriverIdx = TOOLS.findIndex((item) => item.id === 'screwdriver');
    expect(screwdriverIdx).toBeGreaterThanOrEqual(0);
    expect(finrayIdx).toBe(screwdriverIdx + 1);
    expect(TOOLS[finrayIdx]).toEqual({ id: 'soft_finray_gripper', label: 'toolSoftFinray' });
  });

  it('toggles B601RobotVisual soft_finray_gripper attachments cleanly and caches groups across switches', () => {
    withStubCanvasDocument(() => {
      const visual = new B601RobotVisual(makeSyntheticB601Assets());
      const endLink = visual.getLink('end_link')!;
      const leftFinger = visual.getLink('left_finger')!;
      const rightFinger = visual.getLink('right_finger')!;
      expect(endLink).toBeTruthy();
      expect(leftFinger).toBeTruthy();
      expect(rightFinger).toBeTruthy();

      const bladeMesh = leftFinger.getObjectByName('left_finger_black')!;
      expect(bladeMesh).toBeTruthy();
      expect(bladeMesh.visible).toBe(true);
      expect(leftFinger.getObjectByName('tool_soft_finray_left')).toBeUndefined();
      expect(rightFinger.getObjectByName('tool_soft_finray_right')).toBeUndefined();

      visual.setTool('soft_finray_gripper');
      expect(bladeMesh.visible).toBe(false);
      expect(endLink.visible).toBe(true);
      expect(endLink.getObjectByName('gripper_body_grey')!.visible).toBe(true);

      const leftFinray = leftFinger.getObjectByName('tool_soft_finray_left')!;
      const rightFinray = rightFinger.getObjectByName('tool_soft_finray_right')!;
      expect(leftFinray).toBeTruthy();
      expect(rightFinray).toBeTruthy();
      expect(leftFinray.parent).toBe(leftFinger);
      expect(rightFinray.parent).toBe(rightFinger);
      expect(leftFinray.visible).toBe(true);
      expect(rightFinray.visible).toBe(true);
      // CAD mount + CAD FinRay finger + 3x M3 retention cap screws
      expect(leftFinray.getObjectByName('finray_mount_L')).toBeTruthy();
      expect(leftFinray.getObjectByName('finray_finger_L')).toBeTruthy();
      expect(rightFinray.getObjectByName('finray_mount_R')).toBeTruthy();
      expect(rightFinray.getObjectByName('finray_finger_R')).toBeTruthy();
      expect(leftFinray.children.length).toBe(5);
      expect(rightFinray.children.length).toBe(5);
      expect(countMeshes(leftFinray)).toBe(8);
      expect(countMeshes(rightFinray)).toBe(8);

      visual.setTool('default');
      expect(leftFinray.visible).toBe(false);
      expect(rightFinray.visible).toBe(false);
      expect(bladeMesh.visible).toBe(true);

      const leftChildCountBefore = leftFinger.children.length;
      const rightChildCountBefore = rightFinger.children.length;

      visual.setTool('soft_finray_gripper');
      expect(leftFinger.children.length).toBe(leftChildCountBefore);
      expect(rightFinger.children.length).toBe(rightChildCountBefore);
      expect(leftFinger.getObjectByName('tool_soft_finray_left')).toBe(leftFinray);
      expect(rightFinger.getObjectByName('tool_soft_finray_right')).toBe(rightFinray);
      expect(leftFinray.visible).toBe(true);
      expect(rightFinray.visible).toBe(true);
      expect(bladeMesh.visible).toBe(false);

      visual.dispose();
    });
  });
});
