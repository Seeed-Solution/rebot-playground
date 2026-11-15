/**
 * Job Bundle Zip Exporter for reBot Cyclops.
 * Generates deploy_profile.json, Python 3.8 main.py, feasibility_report.md, and README_DEPLOY.md,
 * then packages them into a self-contained job_bundle.zip via fflate.
 */

import { strToU8, zipSync } from 'fflate';
import type {
  BundleFile,
  EpisodeRunResult,
  FeasibilitySummary,
  JobRunConfig,
  LevelSpec,
  RobotId,
  SandboxTemplateSpec,
} from '../adapters/types.ts';

export interface DeployProfileV1 {
  format: 'rebot-deploy-profile/v1';
  profile_id: string;
  robot: RobotId;
  scene_id: string;
  tool_id: string;
  created_at: string;
  poses: Record<string, number[]>;
  keepout_boxes: Array<{
    name: string;
    min_m: [number, number, number];
    max_m: [number, number, number];
  }>;
  motion: {
    speed_scale: number;
    linear_speed_mps: number;
  };
  safety: {
    collision_guard_enabled: boolean;
    collision_sensitivity: 'low' | 'medium' | 'high';
    physical_estop?: boolean;
    hardware?: {
      physical_estop: boolean;
    };
    keepout_boxes?: Array<{
      name: string;
      min_m: [number, number, number];
      max_m: [number, number, number];
    }>;
  };
  program: {
    cycles?: number;
    via_point_z?: number;
    dwell_s?: number;
    ng_sorting?: boolean;
    policy_enabled?: boolean;
  };
}

export function defaultPosesForRobot(robot: RobotId): Record<string, number[]> {
  if (robot === 'so-arm101') {
    return {
      home: [0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
      scan: [0.0, -0.45, 0.45, 0.95, 0.0, 0.0],
      pick: [0.269, -0.475, 1.007, 0.568, 0.0, 0.0],
      place: [-0.340, -0.480, 1.010, 0.570, 0.0, 0.0],
    };
  }
  return {
    home: [0.0, 0.0, 0.0, 0.0, 0.0, 1.5708, 0.0],
    scan: [0.0, -1.167, -1.565, 1.435, 0.0, 1.5708, 0.0],
    pick: [-0.515, -1.188, -0.903, 0.811, -0.253, 1.118, 0.0],
    place: [0.450, -1.210, -0.890, 0.820, 0.220, 2.020, 0.0],
  };
}

export function buildDeployProfileJson(
  config: JobRunConfig,
  levelOrTemplate: LevelSpec | SandboxTemplateSpec,
  _result?: EpisodeRunResult,
  bundle?: BundleFile
): DeployProfileV1 {
  const robot: RobotId = 'robot' in levelOrTemplate ? levelOrTemplate.robot : 'b601dm';

  // Strict safety clamping: max speed_scale <= 0.3 for first real run on arm, linear <= 0.04 m/s
  const safeSpeedScale = Math.min(0.3, Math.max(0.1, config.speedScale));
  const safeLinearMps = Math.min(0.04, Math.max(0.005, config.linearSpeedMps));

  const keepoutBoxes: Array<{
    name: string;
    min_m: [number, number, number];
    max_m: [number, number, number];
  }> = [];

  if (config.keepoutActive) {
    const manifestBoxes = bundle?.scene_manifest?.keepout_boxes;
    if (Array.isArray(manifestBoxes) && manifestBoxes.length > 0) {
      for (const box of manifestBoxes) {
        keepoutBoxes.push({
          name: box.name || 'keepout',
          min_m: (box.min_m || box.min) as [number, number, number],
          max_m: (box.max_m || box.max) as [number, number, number],
        });
      }
    } else {
      const sceneId = levelOrTemplate.id;
      if (sceneId === 'level4_inspection' || sceneId === 'template_pcb') {
        keepoutBoxes.push({
          name: 'divider_wall',
          min_m: [0.175, -0.07, 0.0],
          max_m: [0.325, -0.06, 0.055],
        });
        keepoutBoxes.push({
          name: 'bin_divider',
          min_m: [0.198, 0.09, 0.0],
          max_m: [0.212, 0.19, 0.042],
        });
      } else if (sceneId === 'level5_policy' || sceneId === 'level3_pcb') {
        keepoutBoxes.push({
          name: 'divider_wall',
          min_m: [0.175, -0.07, 0.0],
          max_m: [0.325, -0.06, 0.055],
        });
      } else if (sceneId.includes('coffee') || sceneId.includes('speed')) {
        keepoutBoxes.push({
          name: 'espresso_column',
          min_m: [0.365, 0.03, 0.0],
          max_m: [0.46, 0.175, 0.25],
        });
      } else if (sceneId === 'template_screwdriver') {
        keepoutBoxes.push({
          name: 'rear_guard_keepout',
          min_m: [0.32, -0.07, 0.0],
          max_m: [0.34, 0.07, 0.08],
        });
      } else if (sceneId === 'template_so101_pick') {
        // empty []
      }
    }
  }

  const poses = { ...defaultPosesForRobot(robot), ...(config.taughtPoses || {}) };

  const profile: DeployProfileV1 = {
    format: 'rebot-deploy-profile/v1',
    profile_id: `job_${levelOrTemplate.id}_${Date.now()}`,
    robot,
    scene_id: levelOrTemplate.id,
    tool_id: config.toolId,
    created_at: new Date().toISOString(),
    poses,
    keepout_boxes: keepoutBoxes,
    motion: {
      speed_scale: safeSpeedScale,
      linear_speed_mps: safeLinearMps,
    },
    safety: {
      collision_guard_enabled: config.collisionGuard ?? true,
      collision_sensitivity: 'medium',
      keepout_boxes: keepoutBoxes,
      physical_estop: robot !== 'so-arm101',
      hardware: {
        physical_estop: robot !== 'so-arm101',
      },
    },
    program: {
      cycles: 10,
      via_point_z: config.viaPointZ ?? 0.11,
      dwell_s: config.dwellS ?? 1.5,
      ng_sorting: config.ngSorting ?? false,
      policy_enabled: config.policyEnabled ?? false,
    },
  };

  return profile;
}

export function buildPython38MainPy(profile: DeployProfileV1): string {
  const sceneId = profile.scene_id || '';
  const toolId = profile.tool_id || 'default';
  const isSo101 = profile.robot === 'so-arm101';
  const autoYaw = isSo101 ? ', auto_yaw=True' : '';
  const viaPointZ = profile.program.via_point_z ?? 0.11;
  const dwellS = profile.program.dwell_s ?? 1.5;
  const ngSorting = profile.program.ng_sorting ?? false;
  const speedScale = profile.motion.speed_scale;
  const linearSpeed = profile.motion.linear_speed_mps;

  const isCoffee =
    sceneId.includes('coffee') ||
    sceneId.includes('speed') ||
    sceneId === 'level1_coffee' ||
    sceneId === 'level2_speed';
  const isBrew =
    sceneId === 'level1_coffee' ||
    sceneId === 'template_coffee' ||
    (isCoffee && !sceneId.includes('speed'));
  const isPCB =
    sceneId.includes('pcb') ||
    sceneId.includes('inspection') ||
    sceneId.includes('level3') ||
    sceneId.includes('level4') ||
    sceneId.includes('level5');
  const isInspection =
    sceneId === 'level4_inspection' || sceneId === 'template_pcb' || sceneId.includes('inspection');
  const isPolicy = sceneId === 'level5_policy' || Boolean(profile.program.policy_enabled);
  const isScrewdriver = sceneId.includes('screwdriver') || toolId === 'screwdriver';
  const isSo101Pick = sceneId.includes('so101') || isSo101;

  let cycleBody = '';

  if (isCoffee) {
    cycleBody = `    # 1. Grasp cup from pickup table
    run_step(arm, "Move to scan pose", lambda: arm.move_to_pose("scan", speed_scale=speed_scale))
    run_step(arm, "Open gripper", lambda: arm.gripper_open())
    run_step(arm, "Approach cup above", lambda: arm.move_to((0.27, -0.10, 0.13), speed=linear_speed${autoYaw}))
    run_step(arm, "Descend to cup", lambda: arm.move_to((0.27, -0.10, 0.042), speed=linear_speed${autoYaw}))
    def _grasp_cup():
        res = arm.gripper_close()
        if not res.holding:
            raise ActionFailed("NOT_HOLDING", "Gripper closed but cup workpiece not holding")
    run_step(arm, "Close gripper on cup", _grasp_cup)
    run_step(arm, "Lift cup", lambda: arm.move_to((0.27, -0.10, 0.13), speed=linear_speed${autoYaw}))

    # 2. Transit to drip tray [0.315, 0.085]
    run_step(arm, "Transit intermediate", lambda: arm.move_to((0.25, 0.0, 0.13), speed=linear_speed${autoYaw}))
    run_step(arm, "Approach drip tray", lambda: arm.move_to((0.315, 0.085, 0.115), speed=linear_speed${autoYaw}))
    run_step(arm, "Lower cup onto drip tray", lambda: arm.move_to((0.315, 0.085, 0.050), speed=linear_speed${autoYaw}))
    run_step(arm, "Release cup on tray", lambda: arm.gripper_open())
    run_step(arm, "Retract above tray", lambda: arm.move_to((0.315, 0.085, 0.115), speed=linear_speed${autoYaw}))
${
  isBrew
    ? `
    # 3. Brew button press
    run_step(arm, "Move above brew button", lambda: arm.move_to((0.25, 0.17, 0.145), speed=linear_speed${autoYaw}))
    run_step(arm, "Close gripper for plunger", lambda: arm.gripper_close())
    run_step(arm, "Depress brew button", lambda: arm.move_to((0.25, 0.17, 0.093), speed=linear_speed${autoYaw}))
    time.sleep(0.25)
    if os.environ.get("REBOT_SIM_IO_URL") or os.environ.get("REBOT_ALLOW_DRY_IO") == "1":
        set_tool_io("brew_button_pressed", True)
        set_tool_io("brew_led", True)
    run_step(arm, "Retract above brew button", lambda: arm.move_to((0.25, 0.17, 0.145), speed=linear_speed${autoYaw}))
    run_step(arm, "Open gripper", lambda: arm.gripper_open())
`
    : ''
}
    # 4. Regrasp cup from drip tray
    run_step(arm, "Approach drip tray for regrasp", lambda: arm.move_to((0.315, 0.085, 0.115), speed=linear_speed${autoYaw}))
    run_step(arm, "Descend onto cup at tray", lambda: arm.move_to((0.315, 0.085, 0.050), speed=linear_speed${autoYaw}))
    def _regrasp_cup():
        res = arm.gripper_close()
        if not res.holding:
            raise ActionFailed("NOT_HOLDING", "Failed to regrasp cup from drip tray")
    run_step(arm, "Regrasp cup", _regrasp_cup)
    run_step(arm, "Lift cup from tray", lambda: arm.move_to((0.315, 0.085, 0.115), speed=linear_speed${autoYaw}))

    # 5. Place at pickup counter [0.25, -0.16]
    run_step(arm, "Transit to counter", lambda: arm.move_to((0.25, 0.0, 0.13), speed=linear_speed${autoYaw}))
    run_step(arm, "Approach pickup counter", lambda: arm.move_to((0.25, -0.16, 0.115), speed=linear_speed${autoYaw}))
    run_step(arm, "Lower cup to counter", lambda: arm.move_to((0.25, -0.16, 0.048), speed=linear_speed${autoYaw}))
    run_step(arm, "Release cup at counter", lambda: arm.gripper_open())
    run_step(arm, "Retract to home", lambda: arm.move_to_pose("home", speed_scale=speed_scale))`;
  } else if (isPCB) {
    cycleBody = `    # 1. Approach infeed with divider clearance via_z
    run_step(arm, "Move to scan pose", lambda: arm.move_to_pose("scan", speed_scale=speed_scale))
    run_step(arm, "Approach infeed above divider", lambda: arm.move_to((0.23, -0.14, via_z), speed=linear_speed${autoYaw}))
    run_step(arm, "Descend to PCB", lambda: arm.move_to((0.23, -0.14, 0.018), speed=linear_speed${autoYaw}))
    run_step(arm, "Engage suction", lambda: set_tool_io("vacuum", True))
    run_step(arm, "Lift over divider", lambda: arm.move_to((0.23, -0.14, via_z), speed=linear_speed${autoYaw}))
${
  isPolicy
    ? `
    # Policy servoing: check detections or run onnx policy
    print("[POLICY] Closed-loop ONNX vision guidance: run via 'rebot-policy --policy onnx:...'")
    try:
        detections = arm.detect(min_score=0.4)
        if detections:
            print(f"Detected {len(detections)} workpiece(s): best={detections[0].label} ({detections[0].score:.2f})")
    except Exception as det_err:
        print(f"[POLICY] Vision detection check: {det_err}")
`
    : ''
}${
  isInspection
    ? `
    # 2. Place on test fixture and dwell
    run_step(arm, "Approach test fixture", lambda: arm.move_to((0.27, 0.01, via_z), speed=linear_speed${autoYaw}))
    run_step(arm, "Place on fixture", lambda: arm.move_to((0.27, 0.01, 0.030), speed=linear_speed${autoYaw}))
    run_step(arm, "Release suction on fixture", lambda: set_tool_io("vacuum", False))
    run_step(arm, f"Fixture test dwell ({dwell_s}s)", lambda: time.sleep(dwell_s))
    run_step(arm, "Regrasp tested PCB", lambda: set_tool_io("vacuum", True))
    run_step(arm, "Lift tested PCB", lambda: arm.move_to((0.27, 0.01, via_z), speed=linear_speed${autoYaw}))

    # 3. NG / PASS sorting
    if os.environ.get("REBOT_SIM_IO_URL"):
        sim_io = get_sim_io()
        is_ng = sim_io.get("board_ng") is True or sim_io.get("fixture_test_pass") is False
    else:
        fixture_env = os.environ.get("REBOT_FIXTURE_RESULT", "").strip().upper()
        if fixture_env not in ("PASS", "NG"):
            raise RuntimeError(
                "Missing or invalid REBOT_FIXTURE_RESULT environment variable ('PASS' or 'NG' required when REBOT_SIM_IO_URL is unset)"
            )
        is_ng = (fixture_env == "NG")

    if is_ng and not ng_sorting:
        raise ActionFailed("INVALID_COMMAND", "Defective NG board detected with NG sorting disabled")

    if is_ng:
        dest = (0.16, 0.14, 0.030)
        print("-> Routing NG board to NG bin (0.16, 0.14)...")
    else:
        dest = (0.26, 0.14, 0.030)
        print("-> Routing PASS board to PASS bin (0.26, 0.14)...")

    run_step(arm, "Transit to destination bin", lambda: arm.move_to((dest[0], dest[1], via_z), speed=linear_speed${autoYaw}))
    run_step(arm, "Lower into bin", lambda: arm.move_to(dest, speed=linear_speed${autoYaw}))
    run_step(arm, "Release into bin", lambda: set_tool_io("vacuum", False))
    run_step(arm, "Retract above bin", lambda: arm.move_to((dest[0], dest[1], via_z), speed=linear_speed${autoYaw}))`
    : `
    # Standard transfer across divider wall
    run_step(arm, "Transit across divider", lambda: arm.move_to((0.27, 0.01, via_z), speed=linear_speed${autoYaw}))
    run_step(arm, "Lower to target", lambda: arm.move_to((0.27, 0.01, 0.030), speed=linear_speed${autoYaw}))
    run_step(arm, "Release vacuum", lambda: set_tool_io("vacuum", False))
    run_step(arm, "Retract above target", lambda: arm.move_to((0.27, 0.01, via_z), speed=linear_speed${autoYaw}))`
}
    run_step(arm, "Retract to home", lambda: arm.move_to_pose("home", speed_scale=speed_scale))`;
  } else if (isScrewdriver) {
    cycleBody = `    run_step(arm, "Move to scan pose", lambda: arm.move_to_pose("scan", speed_scale=speed_scale))

    # Fasten screw 1 at (0.23, -0.025)
    run_step(arm, "Approach screw 1", lambda: arm.move_to((0.23, -0.025, 0.09), speed=linear_speed${autoYaw}))
    run_step(arm, "Descend to screw 1", lambda: arm.move_to((0.23, -0.025, 0.022), speed=linear_speed${autoYaw}))
    set_tool_io("spindle_rpm", 300)
    time.sleep(0.5)
    set_tool_io("spindle_rpm", 0)
    run_step(arm, "Retract from screw 1", lambda: arm.move_to((0.23, -0.025, 0.09), speed=linear_speed${autoYaw}))

    # Fasten screw 2 at (0.27, 0.025)
    run_step(arm, "Approach screw 2", lambda: arm.move_to((0.27, 0.025, 0.09), speed=linear_speed${autoYaw}))
    run_step(arm, "Descend to screw 2", lambda: arm.move_to((0.27, 0.025, 0.022), speed=linear_speed${autoYaw}))
    set_tool_io("spindle_rpm", 300)
    time.sleep(0.5)
    set_tool_io("spindle_rpm", 0)
    run_step(arm, "Retract from screw 2", lambda: arm.move_to((0.27, 0.025, 0.09), speed=linear_speed${autoYaw}))
    run_step(arm, "Retract to home", lambda: arm.move_to_pose("home", speed_scale=speed_scale))`;
  } else if (isSo101Pick) {
    cycleBody = `    run_step(arm, "Move to scan pose", lambda: arm.move_to_pose("scan", speed_scale=speed_scale))
    run_step(arm, "Open gripper", lambda: arm.gripper_open())
    run_step(arm, "Approach cube above", lambda: arm.move_to((0.22, -0.05, 0.09), speed=linear_speed, auto_yaw=True))
    run_step(arm, "Descend to cube", lambda: arm.move_to((0.22, -0.05, 0.026), speed=linear_speed, auto_yaw=True))
    def _grasp_cube():
        res = arm.gripper_close()
        if not res.holding:
            raise ActionFailed("NOT_HOLDING", "SO-ARM101 parallel jaws missed cube")
    run_step(arm, "Close gripper on cube", _grasp_cube)
    run_step(arm, "Lift cube", lambda: arm.move_to((0.22, -0.05, 0.09), speed=linear_speed, auto_yaw=True))
    run_step(arm, "Transit to place pose", lambda: arm.move_to((0.22, 0.08, 0.09), speed=linear_speed, auto_yaw=True))
    run_step(arm, "Lower cube into place", lambda: arm.move_to((0.22, 0.08, 0.035), speed=linear_speed, auto_yaw=True))
    run_step(arm, "Open gripper to release cube", lambda: arm.gripper_open())
    run_step(arm, "Retract to home", lambda: arm.move_to_pose("home", speed_scale=speed_scale))`;
  } else {
    cycleBody = `    run_step(arm, "Move to scan pose", lambda: arm.move_to_pose("scan", speed_scale=speed_scale))
    run_step(arm, "Nominal motion", lambda: arm.move_to((0.25, 0.0, 0.12), speed=linear_speed${autoYaw}))
    run_step(arm, "Retract to home", lambda: arm.move_to_pose("home", speed_scale=speed_scale))`;
  }

  return `#!/usr/bin/env python3
"""Auto-generated deployment script for reBot companion arm.
Generated by reBot Cyclops. Compatible with Python 3.8+ stdlib and rebot SDK only.
"""
from __future__ import annotations

import json
import os
import sys
import time
import urllib.error
import urllib.request
from rebot import ActionFailed, Arm, ArmFaultError, RebotError

SCENE_ID = "${sceneId}"
TOOL_ID = "${toolId}"

CONFIG = {
    "speed_scale": ${speedScale.toFixed(2)},
    "linear_speed_mps": ${linearSpeed.toFixed(3)},
    "via_point_z": ${viaPointZ.toFixed(3)},
    "dwell_s": ${dwellS.toFixed(2)},
    "ng_sorting": ${ngSorting ? 'True' : 'False'},
    "max_cycles": ${profile.program.cycles ?? 10},
    "guard_timeout_s": 15.0,
}


def run_step(arm: Arm, label: str, fn):
    """Execute a single motion/action step, retrying only this step once on COLLISION."""
    arm.feed()
    print(f"-> {label}...")
    try:
        return fn()
    except ActionFailed as exc:
        if exc.code == "COLLISION":
            print(f"[COLLISION] Guard stopped at '{label}'. Waiting for workspace to clear...")
            arm.wait_until_clear(timeout_s=10)
            print(f"Workspace clear, retrying step '{label}' once...")
            arm.feed()
            return fn()
        raise


def set_tool_io(name: str, value):
    """Post tool IO state to simulation IO proxy if configured, or fail safely."""
    io_url = os.environ.get("REBOT_SIM_IO_URL")
    if io_url:
        target = f"{io_url.rstrip('/')}/sim/io"
        req = urllib.request.Request(
            target,
            data=json.dumps({name: value}).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        try:
            with urllib.request.urlopen(req, timeout=2.0) as resp:
                if resp.status >= 400:
                    raise RuntimeError(f"HTTP {resp.status} posting IO '{name}' to {target}")
        except urllib.error.HTTPError as err:
            raise RuntimeError(f"HTTP {err.code} posting IO '{name}' to {target}: {err.reason}") from err
        except (urllib.error.URLError, OSError) as err:
            raise RuntimeError(f"Failed to connect to IO proxy at {target}: {err}") from err
    elif os.environ.get("REBOT_ALLOW_DRY_IO") == "1":
        print(f"[DRY_IO] IO '{name}' set to {value} (REBOT_ALLOW_DRY_IO=1)")
    else:
        if TOOL_ID in ("suction", "screwdriver"):
            raise RuntimeError(
                f"Tool '{TOOL_ID}' requires digital IO '{name}', but neither "
                "REBOT_SIM_IO_URL nor REBOT_ALLOW_DRY_IO=1 is set. "
                "Set REBOT_SIM_IO_URL or run with REBOT_ALLOW_DRY_IO=1."
            )


def get_sim_io() -> dict:
    """Read simulation IO state from proxy."""
    io_url = os.environ.get("REBOT_SIM_IO_URL")
    if not io_url:
        return {}
    target = f"{io_url.rstrip('/')}/sim/io"
    req = urllib.request.Request(target, headers={"Accept": "application/json"}, method="GET")
    try:
        with urllib.request.urlopen(req, timeout=2.0) as resp:
            if resp.status >= 400:
                raise RuntimeError(f"HTTP {resp.status} reading IO from {target}")
            return json.loads(resp.read().decode("utf-8"))
    except urllib.error.HTTPError as err:
        raise RuntimeError(f"HTTP {err.code} reading IO from {target}: {err.reason}") from err
    except (urllib.error.URLError, OSError) as err:
        raise RuntimeError(f"Failed to connect to IO proxy at {target}: {err}") from err


def run_single_cycle(arm: Arm) -> bool:
    """Execute one complete cycle for scene ${sceneId}."""
    speed_scale = CONFIG["speed_scale"]
    linear_speed = CONFIG["linear_speed_mps"]
    via_z = CONFIG["via_point_z"]
    dwell_s = CONFIG["dwell_s"]
    ng_sorting = CONFIG["ng_sorting"]

${cycleBody}
    print("Cycle completed successfully.")
    return True


def main() -> int:
    print(f"=== Starting reBot Companion Runner [speed_scale={CONFIG['speed_scale']}] ===")
    print("Connecting to arm (REBOT_HOST or 127.0.0.1)...")

    with Arm(force=False) as arm:
        safety = arm.safety()
        hardware = safety.get("hardware", {})
        if not hardware.get("physical_estop", True):
            print("WARNING: Arm has no physical E-stop. Software stops only; operator must be ready to cut power.")

        arm.home()
        arm.guard(CONFIG["guard_timeout_s"])

        for cycle in range(1, CONFIG["max_cycles"] + 1):
            print(f"\\n--- Cycle {cycle}/{CONFIG['max_cycles']} ---")
            arm.feed()
            try:
                run_single_cycle(arm)
            except ActionFailed as exc:
                print(f"Action failed with code {exc.code}: {exc.message}")
                return 1
            except ArmFaultError as exc:
                print(f"Fatal arm fault {exc.code}: {exc.message}. Please check arm cockpit.")
                return 2

            time.sleep(0.5)

    print("\\n=== All planned cycles completed safely. Arm parked. ===")
    return 0


if __name__ == "__main__":
    sys.exit(main())
`;
}

export function buildFeasibilityReportMd(
  summary: FeasibilitySummary,
  profile: DeployProfileV1
): string {
  const bomRows = summary.bom
    .map(
      (b) =>
        `| ${b.category} | \`${b.sku}\` | ${b.nameZh} / ${b.nameEn} | ${b.qty} | ¥${b.unitPriceRmb} | $${b.unitPriceUsd} |`
    )
    .join('\n');

  const recList = summary.recommendations
    .map((r, i) => `${i + 1}. **${r.zh}**\n   *${r.en}*`)
    .join('\n');

  return `# reBot Cyclops Industrial Feasibility & Deployment Report
**Profile ID:** \`${profile.profile_id}\`  
**Generated At:** ${profile.created_at}  
**Target Robot:** \`${profile.robot}\` | **Tool ID:** \`${profile.tool_id}\`

---

## 1. Executive Summary & KPIs
- **Feasibility Verdict:** **${summary.safetyMargin.toUpperCase()}** (${summary.pass ? 'PASS' : 'FAIL'})
- **Cycle Time:** **${summary.cycleTimeS.toFixed(2)} s**
- **Calculated Throughput:** **${summary.uph} UPH** (Units Per Hour)
- **Safe Speed Scale:** \`${profile.motion.speed_scale.toFixed(2)}\` (clamped for commissioning safety)
- **Collision Guard:** \`${profile.safety.collision_guard_enabled ? 'Active in simulation (medium sensitivity; enable in Cockpit for physical arm)' : 'Disabled'}\`

---

## 2. Engineering Recommendations
${recList || 'None. Process operates safely within nominal parameters.'}

---

## 3. Recommended Bill of Materials (BOM)
| Category | SKU | Description (ZH / EN) | Qty | Unit (RMB) | Unit (USD) |
| :--- | :--- | :--- | :--- | :--- | :--- |
${bomRows}
| **Total** | | **Complete Hardware Kit** | | **¥${summary.totalCostRmb.toLocaleString()}** | **$${summary.totalCostUsd.toLocaleString()}** |

> **Disclaimer:** ${summary.disclaimer}

---
*Report generated by reBot Cyclops Simulation & Configurator Engine.*
`;
}

export function buildReadmeDeployMd(profile: DeployProfileV1): string {
  return `# Deployment Guide: \`${profile.profile_id}\`

This archive contains the production deployment profile and execution script generated from the **reBot Cyclops** simulator.

## Package Contents
1. \`deploy_profile.json\`: Normalized kinematic, safety, keep-out, and pose parameters (\`rebot-deploy-profile/v1\`).
2. \`main.py\`: Python 3.8+ stdlib and \`rebot\` SDK compatible execution runner.
3. \`feasibility_report.md\`: Verified cycle time, UPH throughput, and hardware BOM list.
4. \`README_DEPLOY.md\`: This guide.

## Quick Start on Real Arm

### Step 1: Apply Profile on Device
Transfer \`deploy_profile.json\` to your arm host (reCamera / Edge Host) and apply parameters:
\`\`\`bash
# Apply poses and keepout boundaries directly into armd
rebot-scene apply-profile deploy_profile.json --yes
\`\`\`

### Step 2: Install Application Script
Deploy \`main.py\` into the application runner directory:
\`\`\`bash
mkdir -p /userdata/rebot-apps/${profile.scene_id}
cp main.py /userdata/rebot-apps/${profile.scene_id}/main.py
\`\`\`

### Step 3: Test and Launch
Run a dry test from your PC:
\`\`\`bash
REBOT_HOST=192.168.42.1 python3 main.py
\`\`\`
Or enable as a managed service on the device:
\`\`\`bash
/etc/init.d/K92rebot-teleop app-start ${profile.scene_id}
\`\`\`
`;
}

export function createJobBundleZip(
  profile: DeployProfileV1,
  summary: FeasibilitySummary
): Uint8Array {
  const profileJson = JSON.stringify(profile, null, 2);
  const mainPy = buildPython38MainPy(profile);
  const reportMd = buildFeasibilityReportMd(summary, profile);
  const readmeMd = buildReadmeDeployMd(profile);

  const zipped = zipSync({
    'deploy_profile.json': strToU8(profileJson),
    'main.py': strToU8(mainPy),
    'feasibility_report.md': strToU8(reportMd),
    'README_DEPLOY.md': strToU8(readmeMd),
  });

  return zipped;
}
