import fs from 'fs';
import path from 'path';

const SCREWDRIVER_XML = `<mujoco model="builtin_screwdriver_tool">
  <worldbody>
    <site name="driver_tcp" pos="0.05061 -0.068 0" size="0.002"/>
    <geom name="driver_housing" type="cylinder" pos="-0.035 -0.068 0" euler="0 90 0" size="0.022 0.040"
          rgba="0.20 0.24 0.28 1"/>
    <body name="driver_spindle" pos="0.02861 -0.068 0">
      <joint name="spindle_joint" type="hinge" axis="1 0 0" damping="0.1"/>
      <inertial pos="0 0 0" mass="0.03" diaginertia="1e-5 1e-5 1e-5"/>
      <geom name="driver_bit" type="cylinder" pos="0 0 0" euler="0 90 0" size="0.005 0.022"
            rgba="0.72 0.74 0.78 1" friction="1.0 0.01 0.001"/>
    </body>
  </worldbody>
  <actuator>
    <position name="m7_spindle" joint="spindle_joint" kp="10" dampratio="1" forcerange="-5 5"/>
  </actuator>
</mujoco>`;

const WIDE_CUP_XML = `<mujoco model="wide_cup_gripper_tool">
  <worldbody>
    <site name="cup_tcp" pos="0.022 0 0" size="0.002"/>
    <geom name="cup_palm" type="box" pos="-0.090 0 0" size="0.016 0.098 0.032"
          rgba="0.22 0.24 0.28 1"/>
    <geom name="cup_motor_housing" type="box" pos="-0.130 0 0" size="0.023 0.030 0.030"
          rgba="0.16 0.18 0.22 1"/>

    <body name="cup_jaw_left" pos="0 0 0">
      <joint name="cup_jaw_left" type="slide" axis="0 1 0" range="0.0 0.0425" damping="5"/>
      <inertial pos="-0.035 0.015 0" mass="0.035" diaginertia="1e-5 1e-5 1e-5"/>
      <geom name="cup_carriage_left" type="box" pos="-0.058 0.01825 0" size="0.007 0.013 0.016"
            rgba="0.30 0.32 0.36 1"/>
      <geom name="cup_pad_left" type="box" pos="0.022 0.0245 0" size="0.010 0.0025 0.008"
            rgba="0.16 0.45 0.58 1" priority="2" friction="2.6 0.05 0.005" condim="4" contype="3" conaffinity="3"/>
      <geom name="cup_chord_lf" type="box" pos="0.040 0.017 0" euler="0 0 -45" size="0.010 0.0025 0.008"
            rgba="0.16 0.45 0.58 1" priority="2" friction="2.6 0.05 0.005" condim="4" contype="3" conaffinity="3"/>
      <geom name="cup_chord_lr" type="box" pos="0.004 0.017 0" euler="0 0 45" size="0.010 0.0025 0.008"
            rgba="0.16 0.45 0.58 1" priority="2" friction="2.6 0.05 0.005" condim="4" contype="3" conaffinity="3"/>
      <geom name="cup_nose_left" type="box" pos="0.0485 0.0025 0" size="0.003 0.0025 0.0075"
            rgba="0.30 0.32 0.36 1" contype="3" conaffinity="3"/>
    </body>

    <body name="cup_jaw_right" pos="0 0 0">
      <joint name="cup_jaw_right" type="slide" axis="0 -1 0" range="0.0 0.0425" damping="5"/>
      <inertial pos="-0.035 -0.015 0" mass="0.035" diaginertia="1e-5 1e-5 1e-5"/>
      <geom name="cup_carriage_right" type="box" pos="-0.058 -0.01825 0" size="0.007 0.013 0.016"
            rgba="0.30 0.32 0.36 1"/>
      <geom name="cup_pad_right" type="box" pos="0.022 -0.0245 0" size="0.010 0.0025 0.008"
            rgba="0.16 0.45 0.58 1" priority="2" friction="2.6 0.05 0.005" condim="4" contype="3" conaffinity="3"/>
      <geom name="cup_chord_rf" type="box" pos="0.040 -0.017 0" euler="0 0 45" size="0.010 0.0025 0.008"
            rgba="0.16 0.45 0.58 1" priority="2" friction="2.6 0.05 0.005" condim="4" contype="3" conaffinity="3"/>
      <geom name="cup_chord_rr" type="box" pos="0.004 -0.017 0" euler="0 0 -45" size="0.010 0.0025 0.008"
            rgba="0.16 0.45 0.58 1" priority="2" friction="2.6 0.05 0.005" condim="4" contype="3" conaffinity="3"/>
      <geom name="cup_nose_right" type="box" pos="0.0485 -0.0025 0" size="0.003 0.0025 0.0075"
            rgba="0.30 0.32 0.36 1" contype="3" conaffinity="3"/>
    </body>
  </worldbody>

  <equality>
    <joint name="cup_jaw_coupling" joint1="cup_jaw_left" joint2="cup_jaw_right"
           polycoef="0 1 0 0 0" solimp="0.99 0.999 0.0001" solref="0.002 1"/>
  </equality>

  <actuator>
    <position name="m7_cup" joint="cup_jaw_left" kp="100" dampratio="1" forcerange="-20 20"/>
  </actuator>
</mujoco>`;

const CUP_FINGER_GEOMS = ['cup_pad_left', 'cup_chord_lf', 'cup_chord_lr', 'cup_nose_left', 'cup_pad_right', 'cup_chord_rf', 'cup_chord_rr', 'cup_nose_right'];

function stabilizeCoffeeCylinders(xml) {
  let out = xml.replace(
    /<geom\b[^>]*\bname="cup"[^>]*?\/>/,
    (m) => m.replace(/\bsize="0\.024\s+0\.035"/, 'size="0.024 0.0342"')
  );
  if (!out.includes('cup_base_pad')) {
    out = out.replace(
      /(<geom\b[^>]*\bname="cup"[^>]*?\/>)/,
      '$1\n      <geom name="cup_base_pad" type="box" pos="0 0 -0.0340" size="0.0135 0.0135 0.0010" group="3" rgba="0 0 0 0" friction="0.9 0.02 0.005" condim="4" contype="1" conaffinity="1"/>'
    );
  }
  out = out.replace(
    /<geom\b[^>]*\bname="pod"[^>]*?\/>/,
    (m) => m.replace(/\bsize="0\.016\s+0\.015"/, 'size="0.016 0.0142"')
  );
  if (!out.includes('pod_base_pad')) {
    out = out.replace(
      /(<geom\b[^>]*\bname="pod"[^>]*?\/>)/,
      '$1\n      <geom name="pod_base_pad" type="box" pos="0 0 -0.0140" size="0.0105 0.0105 0.0010" group="3" rgba="0 0 0 0" friction="0.9 0.02 0.005" condim="4" contype="1" conaffinity="1"/>'
    );
  }
  return out;
}

const bundlesDir = path.resolve('public/bundles');
const bundleNames = fs.readdirSync(bundlesDir).filter(f => fs.statSync(path.join(bundlesDir, f)).isDirectory());

for (const name of bundleNames) {
  const p = path.join(bundlesDir, name, 'bundle.json');
  if (!fs.existsSync(p)) continue;
  const bundle = JSON.parse(fs.readFileSync(p, 'utf8'));

  // Update tool_packs.screwdriver
  if (bundle.tool_packs && bundle.tool_packs.screwdriver) {
    const sdPack = bundle.tool_packs.screwdriver;
    if (sdPack.tool_manifest) {
      sdPack.tool_manifest.tcp_site = 'driver_tcp';
      sdPack.tool_manifest.tcp_offset = [0.05061, -0.068, 0.0];
    }
    delete sdPack.tool_preset;
    sdPack.tool_xml = SCREWDRIVER_XML;
  }

  // Update tool_packs.wide_cup_gripper
  if (bundle.tool_packs && bundle.tool_packs.wide_cup_gripper) {
    const cupPack = bundle.tool_packs.wide_cup_gripper;
    if (cupPack.tool_manifest) {
      cupPack.tool_manifest.tcp_site = 'cup_tcp';
      cupPack.tool_manifest.tcp_offset = [0.022, 0.0, 0.0];
      cupPack.tool_manifest.finger_geoms = CUP_FINGER_GEOMS;
    }
    delete cupPack.tool_preset;
    cupPack.tool_xml = WIDE_CUP_XML;
  }

  // Update top-level tool_manifest and mjcf_xml for specific bundles
  if (name === 'template_screwdriver') {
    if (bundle.tool_manifest) {
      bundle.tool_manifest.tcp_site = 'driver_tcp';
      bundle.tool_manifest.tcp_offset = [0.05061, -0.068, 0.0];
    }
  }

  if (name === 'level2_speed' || name === 'template_coffee') {
    if (bundle.tool_manifest) {
      bundle.tool_manifest.tcp_site = 'cup_tcp';
      bundle.tool_manifest.tcp_offset = [0.022, 0.0, 0.0];
      bundle.tool_manifest.finger_geoms = CUP_FINGER_GEOMS;
    }
    for (const k of ['mjcf_xml', 'base_xml']) {
      if (bundle[k] && !bundle[k].includes('cup_nose_left')) {
        const noseL = `\n      <geom name="cup_nose_left" type="box" pos="0.0485 0.0025 0" size="0.003 0.0025 0.0075"\n            rgba="0.30 0.32 0.36 1" contype="3" conaffinity="3"/>`;
        const noseR = `\n      <geom name="cup_nose_right" type="box" pos="0.0485 -0.0025 0" size="0.003 0.0025 0.0075"\n            rgba="0.30 0.32 0.36 1" contype="3" conaffinity="3"/>`;
        bundle[k] = bundle[k].replace(
          /(<geom name="cup_chord_lr"[^>]*\/>)/,
          `$1${noseL}`
        ).replace(
          /(<geom name="cup_chord_rr"[^>]*\/>)/,
          `$1${noseR}`
        );
      }
    }
  }

  if (name === 'level1_coffee' || name === 'level2_speed' || name === 'template_coffee') {
    for (const k of ['scene_world_xml', 'mjcf_xml']) {
      if (bundle[k]) {
        bundle[k] = stabilizeCoffeeCylinders(bundle[k]);
      }
    }
  }

  fs.writeFileSync(p, JSON.stringify(bundle, null, 2) + '\n');
  console.log(`Updated bundle ${name}`);
}
