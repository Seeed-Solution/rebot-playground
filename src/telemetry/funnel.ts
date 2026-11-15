/**
 * Privacy-safe Funnel Telemetry Tracker for reBot Cyclops.
 * Logs event progression (landing, levels, bom, export, armd mode) with ZERO PII.
 */

export type FunnelEventName =
  | 'landing_view'
  | 'level_start'
  | 'level_fail'
  | 'level_pass'
  | 'sandbox_complete'
  | 'bom_open'
  | 'bundle_export'
  | 'armd_mode_connect';

export interface FunnelRecord {
  event: FunnelEventName;
  timestamp: string;
  levelId?: string;
  failureCode?: string;
  estimatedUph?: number;
  toolId?: string;
  metadata?: Record<string, any>;
}

const STORAGE_KEY = 'cyclops_funnel_events';
const MAX_EVENTS = 200;

class FunnelTracker {
  private events: FunnelRecord[] = [];

  constructor() {
    this.loadFromStorage();
    this.attachGlobalWindow();
  }

  private loadFromStorage(): void {
    if (typeof localStorage !== 'undefined') {
      try {
        const raw = localStorage.getItem(STORAGE_KEY);
        if (raw) {
          const parsed = JSON.parse(raw);
          if (Array.isArray(parsed)) {
            this.events = parsed.slice(-MAX_EVENTS);
          }
        }
      } catch (_) {
        // Ignore storage read errors (e.g. storage disabled or quota)
      }
    }
  }

  private saveToStorage(): void {
    if (typeof localStorage !== 'undefined') {
      try {
        localStorage.setItem(STORAGE_KEY, JSON.stringify(this.events.slice(-MAX_EVENTS)));
      } catch (_) {
        // Ignore storage write errors
      }
    }
  }

  private attachGlobalWindow(): void {
    if (typeof window !== 'undefined') {
      const self = this;
      (window as any).__cyclopsFunnel = {
        getEvents: () => self.getEvents(),
        clear: () => self.clear(),
        count: () => self.events.length,
      };
    }
  }

  public record(
    event: FunnelEventName,
    data: {
      levelId?: string;
      failureCode?: string;
      estimatedUph?: number;
      toolId?: string;
      metadata?: Record<string, any>;
    } = {}
  ): FunnelRecord {
    const record: FunnelRecord = {
      event,
      timestamp: new Date().toISOString(),
      levelId: data.levelId,
      failureCode: data.failureCode,
      estimatedUph: data.estimatedUph,
      toolId: data.toolId,
      metadata: data.metadata,
    };

    this.events.push(record);
    if (this.events.length > MAX_EVENTS) {
      this.events = this.events.slice(-MAX_EVENTS);
    }
    this.saveToStorage();

    if (typeof window !== 'undefined' && typeof window.dispatchEvent === 'function') {
      try {
        window.dispatchEvent(
          new CustomEvent('cyclops:funnel', {
            detail: record,
          })
        );
      } catch (_) {
        // CustomEvent dispatch failure ignored
      }
    }

    return record;
  }

  public getEvents(): FunnelRecord[] {
    return [...this.events];
  }

  public clear(): void {
    this.events = [];
    if (typeof localStorage !== 'undefined') {
      try {
        localStorage.removeItem(STORAGE_KEY);
      } catch (_) {}
    }
  }
}

export const funnel = new FunnelTracker();

export function recordFunnelEvent(
  event: FunnelEventName,
  data?: {
    levelId?: string;
    failureCode?: string;
    estimatedUph?: number;
    toolId?: string;
    metadata?: Record<string, any>;
  }
): FunnelRecord {
  return funnel.record(event, data);
}

export function getFunnelEvents(): FunnelRecord[] {
  return funnel.getEvents();
}

export function clearFunnelEvents(): void {
  funnel.clear();
}
