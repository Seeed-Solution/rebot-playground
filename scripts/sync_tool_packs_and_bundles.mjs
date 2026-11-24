import { execFileSync } from 'child_process';
import fs from 'fs';
import path from 'path';
import { fileURLToPath } from 'url';

const SCRIPT_DIR = path.dirname(fileURLToPath(import.meta.url));
const WASM_PATH = path.resolve(SCRIPT_DIR, '../public/wasm/armd_core.wasm');

let cachedCallJson = null;
async function getArmdWasmCallJson() {
  if (cachedCallJson) return cachedCallJson;
  if (!fs.existsSync(WASM_PATH)) {
    throw new Error(`Missing armd_core.wasm at ${WASM_PATH}`);
  }
  const wasmBytes = fs.readFileSync(WASM_PATH);
  const compiled = await WebAssembly.instantiate(wasmBytes, {});
  const instance = compiled.instance || compiled;
  const ex = instance.exports;
  cachedCallJson = (req) => {
    const bytes = new TextEncoder().encode(JSON.stringify(req));
    const ptr = ex.armd_alloc(bytes.length);
    try {
      new Uint8Array(ex.memory.buffer, ptr, bytes.length).set(bytes);
      const res = ex.armd_call_json(ptr, bytes.length);
      const rPtr = Number(res >> 32n);
      const rLen = Number(res & 0xffffffffn);
      try {
        const outBytes = new Uint8Array(ex.memory.buffer, rPtr, rLen).slice();
        return JSON.parse(new TextDecoder().decode(outBytes));
      } finally {
        ex.armd_free_result(rPtr, rLen);
      }
    } finally {
      ex.armd_dealloc(ptr, bytes.length);
    }
  };
  return cachedCallJson;
}

const DEFAULT_TOOLS_DIR = path.resolve('../rebot-companion/rebot_companion/scenes/builtin/tools');
const TOOLS_DIR = path.resolve(process.env.REBOT_TOOLS_DIR || DEFAULT_TOOLS_DIR);
const DEFAULT_ARMD_BIN = path.resolve('../rebot-armd-public/target/debug/armd');
const ARMD_BIN = path.resolve(process.env.ARMD_BIN || DEFAULT_ARMD_BIN);
const SYNCED_B601_TOOL_IDS = ['screwdriver', 'wide_cup_gripper', 'soft_finray_gripper', 'thin_compliant_gripper', 'suction'];
const TOOL_DIGEST_RE = /^v1:[0-9a-f]{64}$/;

export function normalizeRobotAlias(rawRobotId) {
  const key = String(rawRobotId ?? '')
    .trim()
    .toLowerCase()
    .replace(/-/g, '_');
  switch (key) {
    case 'rebot_b601dm':
    case 'b601dm':
    case 'rebot_dm':
      return 'b601dm';
    case 'rebot_b601_rs':
    case 'rebot_b601rs':
    case 'b601rs':
    case 'b601_rs':
    case 'rebot_rs':
      return 'b601rs';
    case 'so_arm101':
    case 'so101':
      return 'so101';
    case 'so_arm100':
    case 'so100':
      return 'so100';
    default:
      return String(rawRobotId ?? '').trim();
  }
}

export function atomicWriteBundleFiles(pendingWrites, fsOps = fs) {
  const staged = [];
  try {
    for (let idx = 0; idx < pendingWrites.length; idx++) {
      const w = pendingWrites[idx];
      const tmpPath = `${w.path}.tmp-${process.pid}-${idx}`;
      const bakPath = `${w.path}.bak-${process.pid}-${idx}`;
      const hadOriginal = fsOps.existsSync(w.path);
      const entry = {
        name: w.name,
        targetPath: w.path,
        tmpPath,
        bakPath,
        hadOriginal,
        backupCreated: false,
        overwritten: false,
      };
      staged.push(entry);
      fsOps.writeFileSync(tmpPath, w.content);
    }
  } catch (err) {
    for (const s of staged) {
      try {
        if (fsOps.existsSync(s.tmpPath)) fsOps.unlinkSync(s.tmpPath);
      } catch (_) {}
    }
    throw err;
  }

  try {
    for (const s of staged) {
      if (s.hadOriginal) {
        fsOps.copyFileSync(s.targetPath, s.bakPath);
        s.backupCreated = true;
      }
      fsOps.renameSync(s.tmpPath, s.targetPath);
      s.overwritten = true;
    }
  } catch (err) {
    const rollbackErrors = [];
    for (let i = staged.length - 1; i >= 0; i--) {
      const s = staged[i];
      if (s.overwritten) {
        if (s.backupCreated) {
          try {
            fsOps.renameSync(s.bakPath, s.targetPath);
          } catch (rbErr) {
            rollbackErrors.push(
              `restore ${s.targetPath} from ${s.bakPath} failed: ${rbErr?.message || rbErr}`
            );
          }
        } else {
          try {
            if (fsOps.existsSync(s.targetPath)) fsOps.unlinkSync(s.targetPath);
          } catch (rbErr) {
            rollbackErrors.push(
              `remove new ${s.targetPath} failed: ${rbErr?.message || rbErr}`
            );
          }
        }
      } else if (s.backupCreated) {
        try {
          if (fsOps.existsSync(s.bakPath)) fsOps.unlinkSync(s.bakPath);
        } catch (rbErr) {
          rollbackErrors.push(`cleanup backup ${s.bakPath} failed: ${rbErr?.message || rbErr}`);
        }
      }
      try {
        if (fsOps.existsSync(s.tmpPath)) fsOps.unlinkSync(s.tmpPath);
      } catch (rbErr) {
        rollbackErrors.push(`cleanup temp ${s.tmpPath} failed: ${rbErr?.message || rbErr}`);
      }
    }
    if (rollbackErrors.length > 0) {
      const wrapped = new Error(
        `${err?.message || err}; rollback errors: ${rollbackErrors.join('; ')}`
      );
      wrapped.cause = err;
      wrapped.rollbackErrors = rollbackErrors;
      throw wrapped;
    }
    throw err;
  }

  for (const s of staged) {
    if (s.backupCreated) {
      try {
        if (fsOps.existsSync(s.bakPath)) fsOps.unlinkSync(s.bakPath);
      } catch (_) {}
    }
  }
}

function queryArmdToolInfo(manifestPath, toolId, robotId) {
  let stdout;
  try {
    stdout = execFileSync(ARMD_BIN, ['--tool-info', manifestPath, '--robot', robotId], {
      encoding: 'utf8',
      stdio: ['ignore', 'pipe', 'pipe'],
    });
  } catch (err) {
    const stderr = err?.stderr ? String(err.stderr).trim() : '';
    const detail = stderr || err?.message || String(err);
    throw new Error(`armd --tool-info failed for '${toolId}' (--robot ${robotId}): ${detail}`);
  }
  const line = stdout.trim().split('\n').filter(Boolean).pop() || '';
  let parsed;
  try {
    parsed = JSON.parse(line);
  } catch (err) {
    throw new Error(`Invalid JSON from armd --tool-info for '${toolId}': ${stdout}`);
  }
  if (!parsed || parsed.ok !== true || parsed.id !== toolId || !TOOL_DIGEST_RE.test(String(parsed.config_digest || ''))) {
    throw new Error(`Unexpected armd --tool-info output for '${toolId}' (--robot ${robotId}): ${line}`);
  }
  return parsed;
}

function loadCanonicalToolPack(toolId) {
  const dir = path.join(TOOLS_DIR, toolId);
  const manifestPath = path.join(dir, 'tool.json');
  const xmlPath = path.join(dir, 'tool.xml');
  if (!fs.existsSync(manifestPath)) {
    throw new Error(`Missing canonical tool.json for '${toolId}' at ${manifestPath}`);
  }
  if (!fs.existsSync(xmlPath)) {
    throw new Error(`Missing canonical tool.xml for '${toolId}' at ${xmlPath}`);
  }
  const manifest = JSON.parse(fs.readFileSync(manifestPath, 'utf8'));
  if (!manifest || typeof manifest !== 'object' || manifest.id !== toolId) {
    throw new Error(`Canonical manifest id mismatch in ${manifestPath}: expected '${toolId}', got '${manifest?.id}'`);
  }
  const xml = fs.readFileSync(xmlPath, 'utf8');
  return { manifestPath, manifest, xml };
}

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

export function runSyncCli() {
  if (!fs.existsSync(TOOLS_DIR)) {
    throw new Error(`Canonical tools directory does not exist: ${TOOLS_DIR}`);
  }
  if (!fs.existsSync(ARMD_BIN)) {
    throw new Error(`Rust armd binary does not exist at ${ARMD_BIN} (set ARMD_BIN to override)`);
  }

  const canonicalPacks = new Map();
  const toolInfoCache = new Map();
  for (const toolId of SYNCED_B601_TOOL_IDS) {
    const pack = loadCanonicalToolPack(toolId);
    canonicalPacks.set(toolId, pack);
    const b601dmInfo = queryArmdToolInfo(pack.manifestPath, toolId, 'b601dm');
    toolInfoCache.set(`${toolId}:b601dm`, b601dmInfo);
    console.log(`[armd --tool-info b601dm] ${toolId}: config_digest=${b601dmInfo.config_digest}`);
  }

  const bundlesDir = path.resolve('public/bundles');
  const bundleNames = fs
    .readdirSync(bundlesDir)
    .filter((f) => fs.statSync(path.join(bundlesDir, f)).isDirectory())
    .sort();

  const pendingWrites = [];

  return (async () => {
    for (const name of bundleNames) {
      const p = path.join(bundlesDir, name, 'bundle.json');
      if (!fs.existsSync(p)) continue;
      const bundle = JSON.parse(fs.readFileSync(p, 'utf8'));

      if (Object.prototype.hasOwnProperty.call(bundle, 'tool_packs')) {
        if (!bundle.tool_packs || typeof bundle.tool_packs !== 'object' || Array.isArray(bundle.tool_packs)) {
          throw new Error(`Invalid bundle.tool_packs in ${p}: expected plain object`);
        }
      }

      const normalizedBundleRobot = normalizeRobotAlias(bundle.robot);
      const isB601 = normalizedBundleRobot === 'b601dm' || normalizedBundleRobot === 'b601rs';
      if (isB601) {
        if (!bundle.tool_packs) {
          bundle.tool_packs = { default: { tool_preset: 'default' } };
        } else if (!Object.prototype.hasOwnProperty.call(bundle.tool_packs, 'default') || !bundle.tool_packs.default) {
          bundle.tool_packs.default = { tool_preset: 'default' };
        }

        for (const [toolId, pack] of canonicalPacks.entries()) {
          const robots = Array.isArray(pack.manifest.robots) ? pack.manifest.robots.map(normalizeRobotAlias) : [];
          if (robots.length > 0 && !robots.includes(normalizedBundleRobot)) {
            if (Object.prototype.hasOwnProperty.call(bundle.tool_packs, toolId)) {
              delete bundle.tool_packs[toolId];
            }
            continue;
          }
          const cacheKey = `${toolId}:${normalizedBundleRobot}`;
          const info =
            toolInfoCache.get(cacheKey) ?? queryArmdToolInfo(pack.manifestPath, toolId, normalizedBundleRobot);
          toolInfoCache.set(cacheKey, info);
          const manifestWithDigest = {
            ...structuredClone(pack.manifest),
            config_digest: info.config_digest,
          };
          bundle.tool_packs[toolId] = {
            config_digest: info.config_digest,
            tool_manifest: manifestWithDigest,
            tool_xml: pack.xml,
          };
        }

        if (
          typeof bundle.tool_id === 'string' &&
          bundle.tool_id !== 'default' &&
          !Object.prototype.hasOwnProperty.call(bundle.tool_packs, bundle.tool_id)
        ) {
          throw new Error(
            `Bundle ${name} active tool_id '${bundle.tool_id}' is not supported for robot '${bundle.robot}'`
          );
        }

        if (typeof bundle.tool_id === 'string' && bundle.tool_packs[bundle.tool_id]?.tool_manifest) {
          bundle.tool_manifest = structuredClone(bundle.tool_packs[bundle.tool_id].tool_manifest);
        }
      } else if (bundle.tool_packs) {
        for (const [toolId, pack] of canonicalPacks.entries()) {
          const robots = Array.isArray(pack.manifest.robots) ? pack.manifest.robots.map(normalizeRobotAlias) : [];
          if (
            robots.length > 0 &&
            !robots.includes(normalizedBundleRobot) &&
            Object.prototype.hasOwnProperty.call(bundle.tool_packs, toolId)
          ) {
            delete bundle.tool_packs[toolId];
          }
        }
      }

      if (bundle.tool_packs) {
        if (
          typeof bundle.tool_id === 'string' &&
          bundle.tool_id !== 'default' &&
          !Object.prototype.hasOwnProperty.call(bundle.tool_packs, bundle.tool_id)
        ) {
          throw new Error(
            `Bundle ${name} active tool_id '${bundle.tool_id}' is not supported or missing in tool_packs for robot '${bundle.robot}'`
          );
        }
        if (bundle.tool_manifest && typeof bundle.tool_manifest === 'object' && !Array.isArray(bundle.tool_manifest)) {
          const topId = typeof bundle.tool_manifest.id === 'string' ? bundle.tool_manifest.id.trim() : '';
          if (topId && topId !== 'default' && !Object.prototype.hasOwnProperty.call(bundle.tool_packs, topId)) {
            throw new Error(
              `Bundle ${name} top-level tool_manifest.id '${topId}' is dangling after pruning for robot '${bundle.robot}'`
            );
          }
          if (
            typeof bundle.tool_id === 'string' &&
            bundle.tool_id.trim().length > 0 &&
            topId &&
            topId !== bundle.tool_id.trim()
          ) {
            throw new Error(
              `Bundle ${name} top-level tool_manifest.id '${topId}' conflicts with active tool_id '${bundle.tool_id}'`
            );
          }
        }
      }

      if (name === 'level1_coffee' || name === 'level2_speed' || name === 'template_coffee') {
        if (bundle.scene_world_xml) {
          bundle.scene_world_xml = stabilizeCoffeeCylinders(bundle.scene_world_xml);
        }
      }

      const activeToolId = typeof bundle.tool_id === 'string' ? bundle.tool_id.trim() : '';
      const activePack = activeToolId ? bundle.tool_packs?.[activeToolId] : null;
      if (
        bundle.base_xml &&
        bundle.scene_world_xml &&
        activeToolId &&
        activeToolId !== 'default' &&
        (activePack?.tool_xml || activePack?.tool_preset)
      ) {
        const callJson = await getArmdWasmCallJson();
        const composeRes = callJson({
          op: 'compose_mjcf',
          base_xml: bundle.base_xml,
          scene_world_xml: bundle.scene_world_xml,
          tool_manifest: activePack.tool_manifest ?? bundle.tool_manifest,
          tool_xml: activePack.tool_xml,
          tool_preset: activePack.tool_preset,
        });
        const composedXml = composeRes?.mjcf_xml || composeRes?.xml;
        if (!composeRes?.ok || typeof composedXml !== 'string' || !composedXml.trim()) {
          throw new Error(
            `WASM compose_mjcf failed for bundle '${name}' (tool='${activeToolId}'): ${composeRes?.message || composeRes?.code || 'unknown error'}`
          );
        }
        bundle.mjcf_xml = composedXml;
      } else if (name === 'level1_coffee' || name === 'level2_speed' || name === 'template_coffee') {
        if (bundle.mjcf_xml) {
          bundle.mjcf_xml = stabilizeCoffeeCylinders(bundle.mjcf_xml);
        }
      }

      pendingWrites.push({
        name,
        path: p,
        content: JSON.stringify(bundle, null, 2) + '\n',
      });
    }

    atomicWriteBundleFiles(pendingWrites, fs);
    for (const w of pendingWrites) {
      console.log(`Updated bundle ${w.name} (tools from ${TOOLS_DIR})`);
    }
  })();
}

const isMainScript =
  typeof process !== 'undefined' &&
  Array.isArray(process.argv) &&
  process.argv[1] &&
  path.resolve(process.argv[1]) === fileURLToPath(import.meta.url);

if (isMainScript) {
  await runSyncCli();
}
