import type { FishingSessionEntry, FishingStatsResponse } from '@/components/FishingReportPanel';
import type { LogEntry } from '@/stores/types';
import { calculateCatchRatePct } from '@/utils/fishingStats';

export interface PondOverlayRun {
  taskId: number | null;
  startedAt: number | null;
  startupPlan: string | null;
}

const planPattern = /鱼影 (cpu|dml:\d{1,2}|coreml|opencv_dnn)，水面 (cpu|dml:\d{1,2}|coreml|opencv_dnn)，(同帧并行|串行)/;

// Before the first settled cast there is deliberately no ledger entry. Only forward
// the selected plan, never a candidate benchmark, an arbitrary log line or a UID.
export function pondStartupPlan(
  logs: readonly LogEntry[] | undefined, taskId: number | null, startedAt: number | null,
): string | null {
  if (!logs || !taskId || !startedAt) return null;
  for (let i = logs.length - 1; i >= Math.max(0, logs.length - 64); i--) {
    const log = logs[i];
    const timestamp = +log.timestamp;
    if (log.taskEvent || !Number.isFinite(timestamp) || timestamp < startedAt) break;
    if (log.type === 'focus' && log.feedbackOrigin?.taskId === taskId &&
        log.message.startsWith('鱼塘自动钓鱼已启动（')) {
      return log.message.match(planPattern)?.[0] ?? null;
    }
  }
  return null;
}

function deviceLabel(device: unknown) {
  if (device === 'cpu') return 'CPU';
  if (device === 'opencv_dnn') return 'CPU (CV)';
  if (device === 'coreml') return 'Core ML';
  if (typeof device === 'string' && /^dml:\d{1,2}$/.test(device)) return 'GPU ' + device.slice(4);
  return null;
}

function lastScan(session: FishingSessionEntry | undefined, startupPlan: string | null) {
  const meta = session?.meta;
  const plan = !session && startupPlan ? startupPlan.match(planPattern) : null;
  const fish = deviceLabel(meta?.pond_fish_device ?? plan?.[1]);
  const water = deviceLabel(meta?.pond_water_device ?? plan?.[2]);
  const parallel = meta?.pond_parallel ?? (plan ? plan[3] === '同帧并行' : null);
  const ms = meta?.pond_scan_ms;
  if (session && (typeof ms !== 'number' || !Number.isFinite(ms) || ms < 0)) return null;
  if (!fish || (!water && meta?.pond_water_device !== 'none') || typeof parallel !== 'boolean') return null;
  return {
    fish, water, parallel: parallel && !!water,
    ms: typeof ms === 'number' ? ms : null,
  };
}

export function buildPondMeter(response: FishingStatsResponse | null, run: PondOverlayRun) {
  const { taskId, startedAt } = run;
  let current: FishingSessionEntry | undefined;
  let catches = 0;
  let casts = 0;
  let seconds = 0;
  // Maa task numbers can repeat after restart. The agent rounds start times to seconds
  // and splits a continuous task into separate records at the 06:00 daily reset.
  if (taskId && startedAt) {
    const since = Math.floor(startedAt / 1000) * 1000;
    for (const day of Object.values(response?.stats?.days ?? {})) {
      if (!Array.isArray(day?.sessions)) continue;
      for (const entry of day.sessions) {
        if (entry?.mode !== 'inland_lake' || entry.meta?.maa_task_id !== taskId) continue;
        const start = Date.parse(entry.started_at);
        if (!Number.isFinite(start) || start < since) continue;
        if (entry.status === 'running') current = entry;
        else if (entry.stop_reason !== '跨日切换') continue;
        catches += Math.max(0, entry.catches || 0);
        casts += Math.max(0, entry.casts || 0);
        seconds += Math.max(0, entry.duration_secs || 0);
      }
    }
  }
  return {
    catches,
    perHour: seconds > 0 ? (3600 * catches / seconds).toFixed(1) : '—',
    catchRate: casts > 0 ? calculateCatchRatePct(catches, casts, 1).toFixed(1) + '%' : '—',
    scan: lastScan(current, run.startupPlan),
  };
}
