"""Low-overhead device sampling and auditable summaries (no model changes)."""
import json
import os
from pathlib import Path
import statistics
import time


def sample_devices(cards, stop, path, errors, peak, heartbeat=None):
    import pynvml as nv
    import psutil
    try:
        nv.nvmlInit()
        handles = {g: nv.nvmlDeviceGetHandleByIndex(g) for g in cards}
        last_slow = 0
        slow = {}
        rss_sum = 0
        with Path(path).open('x') as log:
            while not stop.is_set():
                now = time.monotonic()
                if now-last_slow >= 1:
                    slow = {}
                    for g, handle in handles.items():
                        pids = [p.pid for p in nv.nvmlDeviceGetComputeRunningProcesses(handle)]
                        slow[g] = dict(pids=pids, power_W=nv.nvmlDeviceGetPowerUsage(handle)/1000,
                                       temperature_C=nv.nvmlDeviceGetTemperature(handle, nv.NVML_TEMPERATURE_GPU),
                                       utilization=nv.nvmlDeviceGetUtilizationRates(handle).gpu)
                    rss_sum = 0
                    for process in [psutil.Process()] + psutil.Process().children(recursive=True):
                        try: rss_sum += process.memory_info().rss
                        except (psutil.NoSuchProcess, psutil.AccessDenied): pass
                    last_slow = now
                    if heartbeat:
                        heartbeat()
                rows = {}
                for g, handle in handles.items():
                    used = nv.nvmlDeviceGetMemoryInfo(handle).used
                    peak[str(g)] = max(peak[str(g)], used/1024**2)
                    rows[str(g)] = dict(memory_bytes=used, **slow[g])
                log.write(json.dumps(dict(unix=time.time(), monotonic=now, gpus=rows,
                    host_memory_used_bytes=psutil.virtual_memory().used,
                    workload_rss_sum_bytes=rss_sum))+'\n')
                log.flush()
                stop.wait(.05)
    except Exception as exc:
        errors.append(repr(exc))
    finally:
        try: nv.nvmlShutdown()
        except Exception: pass


def summarize(path, start=None, end=None):
    count = 0
    prev = None
    intervals = []
    peaks = {}
    energy = 0.
    host_peak = 0
    rss_peak = 0
    utilization_sum = {}
    for line in Path(path).open():
        r = json.loads(line)
        if start is not None and r['monotonic'] < start: continue
        if end is not None and r['monotonic'] > end: continue
        count += 1
        for g, v in r['gpus'].items():
            peaks[g] = max(peaks.get(g, 0), v['memory_bytes'])
            utilization_sum[g] = utilization_sum.get(g,0)+v['utilization']
        host_peak = max(host_peak, r['host_memory_used_bytes'])
        rss_peak = max(rss_peak, r.get('workload_rss_sum_bytes', 0))
        if prev:
            dt = r['monotonic']-prev['monotonic']
            intervals.append(dt)
            energy += dt*sum((v['power_W']+prev['gpus'][g]['power_W'])/2 for g,v in r['gpus'].items())
        prev = r
    if not count: raise RuntimeError(f'No telemetry inside interval: {path}')
    return dict(samples=count, per_gpu_peak_bytes=peaks, peak_memory_GB=max(peaks.values())/1e9,
                sampling_interval_median_s=statistics.median(intervals) if intervals else None,
                sampling_interval_max_s=max(intervals) if intervals else None,
                energy_kWh_estimate=energy/3.6e6, host_system_memory_peak_GB=host_peak/1e9,
                workload_sum_RSS_peak_GB=rss_peak/1e9,
                RSS_caveat='sum over process tree; shared pages may be counted more than once',
                average_sampled_gpu_utilization={g:v/count for g,v in utilization_sum.items()})


def training_summary(directory):
    groups = {}
    for path in Path(directory).glob('*.jsonl'):
        for line in path.open():
            r = json.loads(line)
            d = groups.setdefault(r['label'], dict(worker_update_calls=0, rollout_sequences=0,
                allocated_peak_bytes=0, reserved_peak_bytes=0, workers={}))
            d['worker_update_calls'] += 1
            d['rollout_sequences'] += r['local_rollout_sequences']
            for key in ['allocated_peak_bytes','reserved_peak_bytes']:
                d[key] = max(d[key], r[key])
            d['workers'][str(r['pid'])] = dict(rank=r['rank'], device=r['device'], visible_devices=r['visible_devices'])
    for d in groups.values():
        d['prompt_draws'] = d['rollout_sequences']/8
        d['allocated_peak_GB'] = d['allocated_peak_bytes']/1e9
        d['reserved_peak_GB'] = d['reserved_peak_bytes']/1e9
    return groups
