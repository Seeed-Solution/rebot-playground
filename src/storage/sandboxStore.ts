/**
 * Versioned IndexedDB Workspace Persistence for reBot Cyclops Sandbox.
 * Persists sandbox projects with schema versioning, migration hooks, corruption-safe validation,
 * and automatic graceful in-memory fallback when IndexedDB is unavailable.
 */

import type { ArmdPoseBinding } from '../adapters/ArmdLiveAdapter.ts';
import type {
  CustomSandboxAssetV1,
  RobotId,
  SandboxSceneSpec,
} from '../adapters/types.ts';
import {
  defaultBlocksForTemplate,
  isSandboxTemplateId,
  normalizeSandboxSceneForTemplate,
  validateSandboxBlocks,
  type SandboxBlock,
} from '../engine/sandboxSpec.ts';

export const SCHEMA_VERSION = 1 as const;
export const STORE_SCHEMA = 'rebot-sandbox-store/v1' as const;
export const DEFAULT_DB_NAME = 'rebot_cyclops_sandbox_store';
export const PROJECTS_STORE_NAME = 'projects';
export const META_STORE_NAME = 'meta';
export const ACTIVE_PROJECT_META_KEY = 'active_project_id';
export const DEFAULT_MAX_PROJECTS = 50;

const SAFE_PROJECT_ID_RE = /^[A-Za-z0-9._-]{1,128}$/;
const SAFE_SCENE_OR_TOOL_RE = /^[A-Za-z0-9._-]{1,128}$/;
const VALID_ROBOTS: ReadonlySet<RobotId> = new Set<RobotId>(['b601dm', 'so-arm101']);

export interface SandboxProjectCustomPackMeta {
  id?: string;
  name?: string;
  source?: 'local' | 'armd' | 'agent';
  baseTemplateId?: string;
  armdSceneId?: string;
  armdBaseUrl?: string;
  targetLabel?: string;
  asset?: CustomSandboxAssetV1;
  [key: string]: unknown;
}

export interface SandboxProjectRecord {
  id: string;
  name: string;
  updatedAt: number;
  schema: typeof STORE_SCHEMA;
  schemaVersion: number;
  sceneId: string;
  toolId: string;
  robot: RobotId;
  scene?: SandboxSceneSpec;
  speedScale?: number;
  linearSpeedMps?: number;
  keepoutActive?: boolean;
  collisionGuard?: boolean;
  blocks: SandboxBlock[];
  customPackMeta: SandboxProjectCustomPackMeta | null;
  poseBindings: Record<string, ArmdPoseBinding>;
}

export interface SaveSandboxProjectInput {
  id?: string;
  name: string;
  updatedAt?: number;
  sceneId: string;
  toolId: string;
  robot: RobotId;
  scene?: Partial<SandboxSceneSpec>;
  speedScale?: number;
  linearSpeedMps?: number;
  keepoutActive?: boolean;
  collisionGuard?: boolean;
  blocks: SandboxBlock[];
  customPackMeta?: SandboxProjectCustomPackMeta | null;
  poseBindings?: ReadonlyArray<ArmdPoseBinding> | Record<string, ArmdPoseBinding> | null;
}

export type SandboxProjectMigration = (
  raw: Record<string, unknown>,
  fromVersion: number
) => Record<string, unknown> | null;

export interface SandboxStoreOptions {
  dbName?: string;
  indexedDB?: IDBFactory | null;
  migrations?: Record<number, SandboxProjectMigration>;
  maxProjects?: number;
}

export interface SandboxStore {
  readonly schema: typeof STORE_SCHEMA;
  readonly schemaVersion: typeof SCHEMA_VERSION;
  getBackendKind(): Promise<'indexeddb' | 'memory'>;
  saveProject(input: SaveSandboxProjectInput): Promise<SandboxProjectRecord>;
  loadProject(id: string): Promise<SandboxProjectRecord | null>;
  listProjects(): Promise<SandboxProjectRecord[]>;
  deleteProject(id: string): Promise<boolean>;
  getActiveProjectId(): Promise<string | null>;
  setActiveProjectId(id: string | null): Promise<void>;
  getLastCorruptSkippedCount(): number;
  clearAll(): Promise<void>;
  close(): void;
}

function isPlainRecord(value: unknown): value is Record<string, unknown> {
  if (typeof value !== 'object' || value === null || Array.isArray(value)) return false;
  const proto = Object.getPrototypeOf(value);
  return proto === Object.prototype || proto === null;
}

function cloneJsonSafe<T>(value: T): T | null {
  try {
    return JSON.parse(JSON.stringify(value)) as T;
  } catch {
    return null;
  }
}

function generateProjectId(): string {
  const rand = Math.random().toString(36).slice(2, 8);
  return `proj_${Date.now()}_${rand}`;
}

function parseUpdatedAt(raw: unknown): number | null {
  if (typeof raw === 'number' && Number.isFinite(raw) && raw > 0) {
    return Math.round(raw);
  }
  if (typeof raw === 'string' && raw.trim()) {
    const parsed = Date.parse(raw);
    if (Number.isFinite(parsed) && parsed > 0) {
      return Math.round(parsed);
    }
  }
  return null;
}

function sanitizePoseBindings(raw: unknown): Record<string, ArmdPoseBinding> | null {
  if (raw === undefined || raw === null) return {};
  const out: Record<string, ArmdPoseBinding> = {};
  const entries: unknown[] = Array.isArray(raw)
    ? raw
    : isPlainRecord(raw)
      ? Object.entries(raw).map(([key, val]) =>
          isPlainRecord(val) ? { name: typeof val.name === 'string' ? val.name : key, ...val } : val
        )
      : [];
  if (!Array.isArray(raw) && !isPlainRecord(raw)) {
    return null;
  }
  for (const item of entries) {
    if (!isPlainRecord(item)) continue;
    const name = typeof item.name === 'string' ? item.name.trim() : '';
    const poseId = typeof item.pose_id === 'string' ? item.pose_id.trim() : '';
    const sha = typeof item.content_sha256 === 'string' ? item.content_sha256.trim() : '';
    if (!name || !poseId || !sha) continue;
    const binding: ArmdPoseBinding = {
      name,
      pose_id: poseId,
      content_sha256: sha,
    };
    if (typeof item.role === 'string' && item.role.trim()) {
      binding.role = item.role.trim();
    }
    if (Array.isArray(item.joint_names) && item.joint_names.every((j) => typeof j === 'string')) {
      binding.joint_names = [...item.joint_names];
    }
    out[name] = binding;
  }
  return out;
}

function sanitizeCustomPackMeta(raw: unknown): SandboxProjectCustomPackMeta | null {
  if (raw === undefined || raw === null) return null;
  if (!isPlainRecord(raw)) return null;
  const cloned = cloneJsonSafe(raw);
  return cloned && isPlainRecord(cloned) ? (cloned as SandboxProjectCustomPackMeta) : null;
}

const DEFAULT_MIGRATIONS: Record<number, SandboxProjectMigration> = {
  // Legacy v0 records lacked `schema` / `schemaVersion` or stored `templateId` instead of `sceneId`.
  0: (raw) => {
    const next: Record<string, unknown> = { ...raw };
    if (typeof next.sceneId !== 'string' && typeof next.templateId === 'string') {
      next.sceneId = next.templateId;
    }
    if (typeof next.toolId !== 'string') {
      next.toolId = 'default';
    }
    if (next.robot !== 'b601dm' && next.robot !== 'so-arm101') {
      next.robot = next.sceneId === 'template_so101_pick' ? 'so-arm101' : 'b601dm';
    }
    if (!Array.isArray(next.blocks) || next.blocks.length === 0) {
      const tpl = typeof next.sceneId === 'string' ? next.sceneId : 'template_pcb';
      next.blocks = defaultBlocksForTemplate(tpl);
    }
    if (next.customPackMeta === undefined) next.customPackMeta = null;
    if (next.poseBindings === undefined) next.poseBindings = {};
    next.schema = STORE_SCHEMA;
    next.schemaVersion = 1;
    return next;
  },
};

/**
 * Migrate and validate an untrusted raw project record.
 * Never throws: returns `null` when a record is corrupt, unsupported, or from a newer schema version.
 */
export function migrateAndValidateProjectRecord(
  raw: unknown,
  customMigrations?: Record<number, SandboxProjectMigration>
): SandboxProjectRecord | null {
  if (!isPlainRecord(raw)) return null;
  const cloned = cloneJsonSafe(raw);
  if (!cloned || !isPlainRecord(cloned)) return null;

  let working: Record<string, unknown> = cloned;

  let version = 0;
  if (working.schemaVersion !== undefined) {
    if (
      typeof working.schemaVersion !== 'number' ||
      !Number.isInteger(working.schemaVersion) ||
      working.schemaVersion < 0
    ) {
      return null;
    }
    version = working.schemaVersion;
  }

  if (version > SCHEMA_VERSION) {
    // Do not attempt to downgrade or corrupt records from a newer schema.
    return null;
  }

  if (
    version === SCHEMA_VERSION &&
    working.schema !== undefined &&
    working.schema !== STORE_SCHEMA
  ) {
    return null;
  }

  while (version < SCHEMA_VERSION) {
    const hook = customMigrations?.[version] ?? DEFAULT_MIGRATIONS[version];
    if (!hook) return null;
    try {
      const migrated = hook({ ...working }, version);
      if (!migrated || !isPlainRecord(migrated)) return null;
      working = migrated;
      version += 1;
      working.schemaVersion = version;
    } catch {
      return null;
    }
  }

  if (working.schema !== STORE_SCHEMA || working.schemaVersion !== SCHEMA_VERSION) {
    return null;
  }

  const id = typeof working.id === 'string' ? working.id.trim() : '';
  if (!id || !SAFE_PROJECT_ID_RE.test(id)) return null;

  const name = typeof working.name === 'string' ? working.name.trim() : '';
  if (!name || name.length > 120) return null;

  const sceneId = typeof working.sceneId === 'string' ? working.sceneId.trim() : '';
  if (!sceneId || !SAFE_SCENE_OR_TOOL_RE.test(sceneId)) return null;

  const toolId = typeof working.toolId === 'string' ? working.toolId.trim() : '';
  if (!toolId || !SAFE_SCENE_OR_TOOL_RE.test(toolId)) return null;

  const robot = working.robot;
  if (typeof robot !== 'string' || !VALID_ROBOTS.has(robot as RobotId)) return null;

  const updatedAt = parseUpdatedAt(working.updatedAt) ?? Date.now();

  const tplForValidation = isSandboxTemplateId(sceneId)
    ? sceneId
    : isPlainRecord(working.customPackMeta) &&
        typeof working.customPackMeta.baseTemplateId === 'string' &&
        isSandboxTemplateId(working.customPackMeta.baseTemplateId)
      ? working.customPackMeta.baseTemplateId
      : 'template_pcb';

  const blockValidation = validateSandboxBlocks(working.blocks, tplForValidation);
  if (!blockValidation.ok) return null;

  const poseBindings = sanitizePoseBindings(working.poseBindings);
  if (!poseBindings) return null;

  if (
    working.customPackMeta !== undefined &&
    working.customPackMeta !== null &&
    !isPlainRecord(working.customPackMeta)
  ) {
    return null;
  }
  const customPackMeta = sanitizeCustomPackMeta(working.customPackMeta);

  const normalizedScene = isPlainRecord(working.scene)
    ? normalizeSandboxSceneForTemplate(tplForValidation, working.scene as Partial<SandboxSceneSpec>)
    : undefined;

  const record: SandboxProjectRecord = {
    id,
    name,
    updatedAt,
    schema: STORE_SCHEMA,
    schemaVersion: SCHEMA_VERSION,
    sceneId,
    toolId,
    robot: robot as RobotId,
    ...(normalizedScene ? { scene: normalizedScene } : {}),
    ...(typeof working.speedScale === 'number' && Number.isFinite(working.speedScale)
      ? { speedScale: Math.min(1.0, Math.max(0.1, working.speedScale)) }
      : {}),
    ...(typeof working.linearSpeedMps === 'number' && Number.isFinite(working.linearSpeedMps)
      ? { linearSpeedMps: Math.min(0.15, Math.max(0.005, working.linearSpeedMps)) }
      : {}),
    ...(typeof working.keepoutActive === 'boolean' ? { keepoutActive: working.keepoutActive } : {}),
    ...(typeof working.collisionGuard === 'boolean' ? { collisionGuard: working.collisionGuard } : {}),
    blocks: blockValidation.blocks,
    customPackMeta,
    poseBindings,
  };

  return record;
}

function idbReqToPromise<T>(req: IDBRequest<T>): Promise<T> {
  return new Promise<T>((resolve, reject) => {
    req.onsuccess = () => resolve(req.result);
    req.onerror = () => reject(req.error ?? new Error('IndexedDB request failed'));
  });
}

function idbTxDone(tx: IDBTransaction): Promise<void> {
  return new Promise<void>((resolve, reject) => {
    tx.oncomplete = () => resolve();
    tx.onerror = () => reject(tx.error ?? new Error('IndexedDB transaction failed'));
    tx.onabort = () => reject(tx.error ?? new Error('IndexedDB transaction aborted'));
  });
}

/**
 * Create a versioned IndexedDB workspace store with automatic graceful in-memory fallback
 * when IndexedDB is unavailable (Node/Vitest, private browsing, or restricted iframes).
 */
export function createSandboxStore(options: SandboxStoreOptions = {}): SandboxStore {
  const dbName = options.dbName ?? DEFAULT_DB_NAME;
  const maxProjects = Math.max(1, Math.min(200, options.maxProjects ?? DEFAULT_MAX_PROJECTS));
  const customMigrations = options.migrations;

  const memProjects = new Map<string, string>();
  const memMeta = new Map<string, string>();
  let dbPromise: Promise<IDBDatabase | null> | null = null;
  let openDbInstance: IDBDatabase | null = null;
  let useMemory = false;
  let lastCorruptSkippedCount = 0;

  const resolveIndexedDbFactory = (): IDBFactory | null => {
    if (options.indexedDB === null) return null;
    if (options.indexedDB !== undefined) return options.indexedDB;
    try {
      const candidate = (globalThis as { indexedDB?: IDBFactory }).indexedDB;
      if (candidate && typeof candidate.open === 'function') {
        return candidate;
      }
    } catch {
      return null;
    }
    return null;
  };

  const openDb = async (): Promise<IDBDatabase | null> => {
    if (useMemory) return null;
    if (dbPromise) return dbPromise;

    dbPromise = new Promise<IDBDatabase | null>((resolve) => {
      const factory = resolveIndexedDbFactory();
      if (!factory) {
        useMemory = true;
        resolve(null);
        return;
      }
      let req: IDBOpenDBRequest;
      try {
        req = factory.open(dbName, SCHEMA_VERSION);
      } catch {
        useMemory = true;
        resolve(null);
        return;
      }

      req.onupgradeneeded = () => {
        try {
          const db = req.result;
          if (!db.objectStoreNames.contains(PROJECTS_STORE_NAME)) {
            const store = db.createObjectStore(PROJECTS_STORE_NAME, { keyPath: 'id' });
            store.createIndex('updatedAt', 'updatedAt', { unique: false });
          }
          if (!db.objectStoreNames.contains(META_STORE_NAME)) {
            db.createObjectStore(META_STORE_NAME, { keyPath: 'key' });
          }
        } catch {
          // Handled in onerror / fallback below.
        }
      };

      req.onsuccess = () => {
        const db = req.result;
        openDbInstance = db;
        db.onversionchange = () => {
          db.close();
          if (openDbInstance === db) openDbInstance = null;
          dbPromise = null;
        };
        resolve(db);
      };

      req.onerror = () => {
        useMemory = true;
        resolve(null);
      };

      req.onblocked = () => {
        useMemory = true;
        resolve(null);
      };
    });

    return dbPromise;
  };

  const buildRecordFromInput = (input: SaveSandboxProjectInput): SandboxProjectRecord => {
    const cleanId =
      typeof input.id === 'string' && SAFE_PROJECT_ID_RE.test(input.id.trim())
        ? input.id.trim()
        : generateProjectId();
    const cleanName = String(input.name ?? '').trim().slice(0, 120) || 'Untitled Sandbox';
    const rawCandidate: Record<string, unknown> = {
      id: cleanId,
      name: cleanName,
      updatedAt:
        typeof input.updatedAt === 'number' && Number.isFinite(input.updatedAt) && input.updatedAt > 0
          ? Math.round(input.updatedAt)
          : Date.now(),
      schema: STORE_SCHEMA,
      schemaVersion: SCHEMA_VERSION,
      sceneId: input.sceneId,
      toolId: input.toolId || 'default',
      robot: input.robot,
      ...(input.scene
        ? {
            scene: normalizeSandboxSceneForTemplate(
              isSandboxTemplateId(input.sceneId) ? input.sceneId : 'template_pcb',
              input.scene
            ),
          }
        : {}),
      ...(input.speedScale !== undefined ? { speedScale: input.speedScale } : {}),
      ...(input.linearSpeedMps !== undefined ? { linearSpeedMps: input.linearSpeedMps } : {}),
      ...(input.keepoutActive !== undefined ? { keepoutActive: input.keepoutActive } : {}),
      ...(input.collisionGuard !== undefined ? { collisionGuard: input.collisionGuard } : {}),
      blocks:
        Array.isArray(input.blocks) && input.blocks.length > 0
          ? input.blocks
          : defaultBlocksForTemplate(input.sceneId),
      customPackMeta: input.customPackMeta ?? null,
      poseBindings: input.poseBindings ?? {},
    };
    const validated = migrateAndValidateProjectRecord(rawCandidate, customMigrations);
    if (!validated) {
      throw new Error('INVALID_PROJECT: Unable to validate sandbox project record.');
    }
    return validated;
  };

  const saveToMemory = (record: SandboxProjectRecord): SandboxProjectRecord => {
    memProjects.set(record.id, JSON.stringify(record));
    if (memProjects.size > maxProjects) {
      const items: SandboxProjectRecord[] = [];
      for (const json of memProjects.values()) {
        try {
          const parsed = migrateAndValidateProjectRecord(JSON.parse(json), customMigrations);
          if (parsed) items.push(parsed);
        } catch {
          // ignore
        }
      }
      items.sort((a, b) => b.updatedAt - a.updatedAt);
      for (const old of items.slice(maxProjects)) {
        memProjects.delete(old.id);
      }
    }
    return cloneJsonSafe(record)!;
  };

  const listFromMemory = (): SandboxProjectRecord[] => {
    const valid: SandboxProjectRecord[] = [];
    let skipped = 0;
    for (const json of memProjects.values()) {
      try {
        const parsed = migrateAndValidateProjectRecord(JSON.parse(json), customMigrations);
        if (parsed) {
          valid.push(parsed);
        } else {
          skipped += 1;
        }
      } catch {
        skipped += 1;
      }
    }
    lastCorruptSkippedCount = skipped;
    valid.sort((a, b) => b.updatedAt - a.updatedAt);
    return valid;
  };

  return {
    schema: STORE_SCHEMA,
    schemaVersion: SCHEMA_VERSION,

    async getBackendKind(): Promise<'indexeddb' | 'memory'> {
      const db = await openDb();
      return db ? 'indexeddb' : 'memory';
    },

    async saveProject(input: SaveSandboxProjectInput): Promise<SandboxProjectRecord> {
      const record = buildRecordFromInput(input);
      const db = await openDb();
      if (!db) {
        return saveToMemory(record);
      }
      const payload = cloneJsonSafe(record)!;
      const putTx = db.transaction(PROJECTS_STORE_NAME, 'readwrite');
      const putDone = idbTxDone(putTx);
      const putStore = putTx.objectStore(PROJECTS_STORE_NAME);
      const putReq = idbReqToPromise(putStore.put(payload));
      await Promise.all([putReq, putDone]);

      const readTx = db.transaction(PROJECTS_STORE_NAME, 'readonly');
      const readDone = idbTxDone(readTx);
      const allRaw = await idbReqToPromise(readTx.objectStore(PROJECTS_STORE_NAME).getAll());
      await readDone;
      if (Array.isArray(allRaw) && allRaw.length > maxProjects) {
        const candidates: Array<{ id: string; updatedAt: number }> = [];
        for (const item of allRaw) {
          if (!isPlainRecord(item) || typeof item.id !== 'string' || !item.id.trim()) continue;
          const id = item.id.trim();
          const ts = parseUpdatedAt(item.updatedAt) ?? 0;
          candidates.push({ id, updatedAt: ts });
        }
        if (candidates.length > maxProjects) {
          candidates.sort((a, b) => {
            if (a.id === record.id && b.id !== record.id) return -1;
            if (b.id === record.id && a.id !== record.id) return 1;
            return b.updatedAt - a.updatedAt;
          });
          const evictTx = db.transaction(PROJECTS_STORE_NAME, 'readwrite');
          const evictDone = idbTxDone(evictTx);
          const evictStore = evictTx.objectStore(PROJECTS_STORE_NAME);
          const delReqs = candidates.slice(maxProjects).map((old) => idbReqToPromise(evictStore.delete(old.id)));
          await Promise.all([...delReqs, evictDone]);
        }
      }
      return cloneJsonSafe(record)!;
    },

    async loadProject(id: string): Promise<SandboxProjectRecord | null> {
      const cleanId = typeof id === 'string' ? id.trim() : '';
      if (!cleanId || !SAFE_PROJECT_ID_RE.test(cleanId)) return null;
      const db = await openDb();
      if (!db) {
        const rawJson = memProjects.get(cleanId);
        if (!rawJson) return null;
        try {
          return migrateAndValidateProjectRecord(JSON.parse(rawJson), customMigrations);
        } catch {
          return null;
        }
      }
      try {
        const tx = db.transaction(PROJECTS_STORE_NAME, 'readonly');
        const store = tx.objectStore(PROJECTS_STORE_NAME);
        const raw = await idbReqToPromise(store.get(cleanId));
        if (!raw) return null;
        return migrateAndValidateProjectRecord(raw, customMigrations);
      } catch {
        const rawJson = memProjects.get(cleanId);
        if (!rawJson) return null;
        try {
          return migrateAndValidateProjectRecord(JSON.parse(rawJson), customMigrations);
        } catch {
          return null;
        }
      }
    },

    async listProjects(): Promise<SandboxProjectRecord[]> {
      const db = await openDb();
      if (!db) {
        return listFromMemory();
      }
      try {
        const tx = db.transaction(PROJECTS_STORE_NAME, 'readonly');
        const store = tx.objectStore(PROJECTS_STORE_NAME);
        const rawList = await idbReqToPromise(store.getAll());
        const valid: SandboxProjectRecord[] = [];
        let skipped = 0;
        for (const item of Array.isArray(rawList) ? rawList : []) {
          const parsed = migrateAndValidateProjectRecord(item, customMigrations);
          if (parsed) {
            valid.push(parsed);
          } else {
            skipped += 1;
          }
        }
        lastCorruptSkippedCount = skipped;
        valid.sort((a, b) => b.updatedAt - a.updatedAt);
        return valid;
      } catch {
        return listFromMemory();
      }
    },

    async deleteProject(id: string): Promise<boolean> {
      const cleanId = typeof id === 'string' ? id.trim() : '';
      if (!cleanId) return false;
      const db = await openDb();
      if (!db) {
        const existed = memProjects.delete(cleanId);
        if (memMeta.get(ACTIVE_PROJECT_META_KEY) === cleanId) {
          memMeta.delete(ACTIVE_PROJECT_META_KEY);
        }
        return existed;
      }
      const tx = db.transaction([PROJECTS_STORE_NAME, META_STORE_NAME], 'readwrite');
      const txDone = idbTxDone(tx);
      const pStore = tx.objectStore(PROJECTS_STORE_NAME);
      const mStore = tx.objectStore(META_STORE_NAME);
      const existingReq = idbReqToPromise(pStore.get(cleanId));
      const delReq = idbReqToPromise(pStore.delete(cleanId));
      const activeReq = idbReqToPromise(mStore.get(ACTIVE_PROJECT_META_KEY));
      const [existing, , activeEntry] = await Promise.all([existingReq, delReq, activeReq]);
      if (isPlainRecord(activeEntry) && activeEntry.value === cleanId) {
        const delMetaTx = db.transaction(META_STORE_NAME, 'readwrite');
        const delMetaDone = idbTxDone(delMetaTx);
        await Promise.all([
          idbReqToPromise(delMetaTx.objectStore(META_STORE_NAME).delete(ACTIVE_PROJECT_META_KEY)),
          delMetaDone,
        ]);
      }
      await txDone;
      return Boolean(existing);
    },

    async getActiveProjectId(): Promise<string | null> {
      const db = await openDb();
      if (!db) {
        const id = memMeta.get(ACTIVE_PROJECT_META_KEY);
        return id && SAFE_PROJECT_ID_RE.test(id) ? id : null;
      }
      try {
        const tx = db.transaction(META_STORE_NAME, 'readonly');
        const store = tx.objectStore(META_STORE_NAME);
        const entry = await idbReqToPromise(store.get(ACTIVE_PROJECT_META_KEY));
        if (isPlainRecord(entry) && typeof entry.value === 'string' && SAFE_PROJECT_ID_RE.test(entry.value)) {
          return entry.value;
        }
        return null;
      } catch {
        const id = memMeta.get(ACTIVE_PROJECT_META_KEY);
        return id && SAFE_PROJECT_ID_RE.test(id) ? id : null;
      }
    },

    async setActiveProjectId(id: string | null): Promise<void> {
      const cleanId = typeof id === 'string' && SAFE_PROJECT_ID_RE.test(id.trim()) ? id.trim() : null;
      const db = await openDb();
      if (!db) {
        if (cleanId) memMeta.set(ACTIVE_PROJECT_META_KEY, cleanId);
        else memMeta.delete(ACTIVE_PROJECT_META_KEY);
        return;
      }
      const tx = db.transaction(META_STORE_NAME, 'readwrite');
      const txDone = idbTxDone(tx);
      const store = tx.objectStore(META_STORE_NAME);
      const req = cleanId
        ? idbReqToPromise(store.put({ key: ACTIVE_PROJECT_META_KEY, value: cleanId }))
        : idbReqToPromise(store.delete(ACTIVE_PROJECT_META_KEY));
      await Promise.all([req, txDone]);
    },

    getLastCorruptSkippedCount(): number {
      return lastCorruptSkippedCount;
    },

    async clearAll(): Promise<void> {
      memProjects.clear();
      memMeta.clear();
      lastCorruptSkippedCount = 0;
      const db = await openDb();
      if (!db) return;
      try {
        const tx = db.transaction([PROJECTS_STORE_NAME, META_STORE_NAME], 'readwrite');
        await idbReqToPromise(tx.objectStore(PROJECTS_STORE_NAME).clear());
        await idbReqToPromise(tx.objectStore(META_STORE_NAME).clear());
        await idbTxDone(tx);
      } catch {
        // ignore
      }
    },

    close(): void {
      if (openDbInstance) {
        try {
          openDbInstance.close();
        } catch {
          // ignore
        }
        openDbInstance = null;
      }
      dbPromise = null;
    },
  };
}
