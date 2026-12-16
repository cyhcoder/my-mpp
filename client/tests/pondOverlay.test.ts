import { describe, expect, it } from 'vitest';
import type { FishingSessionEntry, FishingStatsResponse } from '@/components/FishingReportPanel';
import type { LogEntry } from '@/stores/types';
import { buildPondMeter, pondStartupPlan } from '@/utils/pondOverlay';

const run = { startedAt: Date.parse('2026-12-16T05:30:00.511+08:00'), taskId: 42, startupPlan: null };
const entry: FishingSessionEntry = {
  id: '1', session_id: 'pond-1', mode: 'inland_lake', status: 'running',
  started_at: '2026-12-16T05:30:00+08:00', duration_secs: 90, casts: 5, catches: 4,
  new_catches: 0, gold_catches: 0, eats: 0, escaped: 1, timeouts: 0,
  meta: { maa_task_id: 42, pond_fish_device: 'dml:1', pond_water_device: 'cpu', pond_parallel: true, pond_scan_ms: 10.2 },
};
function ledger(...sessions: FishingSessionEntry[]): FishingStatsResponse {
  return { selected_key: 'default', accounts: [], stats: {
    scope: 'fishing_stats', schema_version: 1, account_key: 'default', days: { '2026-12-15': { sessions } },
  } };
}

describe('pond task meter', () => {
  it('only forwards the assigned device plan until the first cast, not unrelated text or benchmarks', () => {
    const plan = '鱼影 dml:1，水面 cpu，同帧并行';
    const start: LogEntry = {
      id: '2', timestamp: new Date(run.startedAt + 1000), type: 'focus',
      feedbackOrigin: { taskId: 42, afterId: '1' }, message: '鱼塘自动钓鱼已启动（目标，' + plan + '，其他信息）。',
    };
    const get = (...logs: LogEntry[]) => pondStartupPlan(logs, 42, run.startedAt);
    expect(get(start)).toBe(plan);
    expect(get({ ...start, message: '[鱼塘测速] ' + plan })).toBeNull();
    expect(get({ ...start, timestamp: new Date(0) })).toBeNull();
    expect(get({ ...start, feedbackOrigin: { taskId: 99, afterId: '1' } })).toBeNull();
    expect(get(start, { ...start, taskEvent: { kind: 'succeeded', taskId: 42 } })).toBeNull();
    expect(buildPondMeter(null, { ...run, startupPlan: get(start) })).toMatchObject({
      catches: 0, perHour: '—', catchRate: '—', scan: { fish: 'GPU 1', water: 'CPU', parallel: true, ms: null },
    });
  });

  it('uses one running task, not other modes, completed sessions or reused framework IDs', () => {
    const stats = ledger({ ...entry, started_at: '2026-12-16T04:30:00+08:00' },
      { ...entry, mode: 'assist' }, { ...entry, status: 'completed' }, { ...entry, meta: { maa_task_id: 44 } }, entry);
    expect(buildPondMeter(stats, run)).toEqual({
      catches: 4, perHour: '160.0', catchRate: '80.0%', scan: { fish: 'GPU 1', water: 'CPU', parallel: true, ms: 10.2 },
    });
    expect(buildPondMeter(stats, { ...run, startedAt: null }).catches).toBe(0);
    expect(buildPondMeter(stats, { ...run, taskId: null }).scan).toBeNull();
  });

  it('prefers measured CPU fallback to a planned parallel GPU run and rejects unknown device labels', () => {
    const startupPlan = '鱼影 dml:0，水面 dml:0，同帧并行';
    const meta = { ...entry.meta, pond_fish_device: 'opencv_dnn', pond_parallel: false };
    const scan = (fish: string) => buildPondMeter(ledger({ ...entry, meta: { ...meta, pond_fish_device: fish } }),
      { ...run, startupPlan }).scan;
    expect(scan('opencv_dnn')).toMatchObject({ fish: 'CPU (CV)', parallel: false });
    expect(scan('coreml')).toMatchObject({ fish: 'Core ML' });
    expect(scan('dml:1 secret')).toBeNull();
  });

  it('keeps the full task total across the 06:00 server reset', () => {
    const stats = ledger({ ...entry, status: 'completed', stop_reason: '跨日切换' });
    stats.stats.days['2026-12-16'] = { sessions: [{ ...entry, started_at: '2026-12-16T06:00:00+08:00' }] };
    expect(buildPondMeter(stats, run)).toMatchObject({ catches: 8, perHour: '160.0', catchRate: '80.0%' });
  });
});
