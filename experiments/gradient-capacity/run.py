#!/usr/bin/env python3
"""Isolated Slurm steps; preserve failed attempts and stop each branch explicitly."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import time


def save(path, value):
    path = Path(path)
    tmp = path.with_suffix(path.suffix + '.tmp')
    tmp.write_text(json.dumps(value, indent=2) + '\n')
    tmp.replace(path)


def read(path):
    try:
        return json.loads(Path(path).read_text())
    except (OSError, ValueError):
        return None


def capture_cgroups(started):
    result = {}
    for path, fields in (started or {}).get('cgroup', {}).get('entries', {}).items():
        result[path] = {}
        for name in fields:
            try:
                result[path][name] = (Path(path) / name).read_text().strip()
            except OSError:
                pass
    return result


def classify(rc, row, failure, stderr, counters):
    if rc == 0 and row:
        return 'completed'
    if failure and failure['exception_type'] in ('MemoryError', '_ArrayMemoryError', 'OutOfMemoryError'):
        return 'memory_allocation_failure'
    if failure and failure['exception_type'] == 'RuntimeError' and any(
            s in failure['message'].lower() for s in ('not enough memory', "can't allocate memory", 'cannot allocate memory', 'out of memory')):
        return 'memory_allocation_failure'
    if any(s in stderr.lower() for s in ('oom_kill', 'oom-kill', 'out of memory')):
        return 'slurm_out_of_memory'
    # Job-level counters belong to this one-case-at-a-time job and no earlier case failed.
    for path, fields in counters.items():
        # Ignore persistent node/user ancestors: they can contain other jobs' events.
        if '/job_' not in path:
            continue
        events = fields.get('memory.events', '')
        if any(line.split()[0] in ('oom', 'oom_kill') and int(line.split()[1]) > 0 for line in events.splitlines()):
            return 'cgroup_out_of_memory'
        if 'oom_kill ' in fields.get('memory.oom_control', ''):
            if any(line.startswith('oom_kill ') and int(line.split()[1]) > 0 for line in fields['memory.oom_control'].splitlines()):
                return 'cgroup_out_of_memory'
    return 'inconclusive_failure'


def run_case(root, n, method):
    key = f'n{n:02d}-{method}'
    output = root / (key + '.json')
    record_path = root / (key + '.process.json')
    assert not any(root.glob(key+'.*')), 'Refusing duplicate or partially executed case'
    cmd = ['srun', '--exclusive', '--exact', '--nodes=1', '--ntasks=1', '--cpus-per-task=48',
           '--cpu-bind=none', '--kill-on-bad-exit=0', sys.executable, '-u', 'measure.py',
           '--qubits', str(n), '--groups', '32', '--method', method, '--output', str(output)]
    save(root / (key + '.launch.json'), dict(command=cmd, job_id=os.environ['SLURM_JOB_ID'], qubits=n, method=method))
    started = None
    counters = {}
    peak = 0
    begin = time.monotonic()
    with (root/(key+'.stdout')).open('w') as out, (root/(key+'.stderr')).open('w') as err, (root/(key+'.rss.csv')).open('w') as trace:
        trace.write('elapsed_seconds,rss_bytes,hwm_bytes\n')
        process = subprocess.Popen(cmd, stdout=out, stderr=err)
        ticks = 0
        while process.poll() is None:
            if started is None:
                started = read(output.with_suffix('.started.json'))
            if started:
                try:
                    stat = dict(line.split(':', 1) for line in Path(f"/proc/{started['pid']}/status").read_text().splitlines())
                    rss = int(stat['VmRSS'].split()[0])*1024
                    hwm = int(stat['VmHWM'].split()[0])*1024
                    peak = max(peak, rss)
                    trace.write(f'{time.monotonic()-begin:.6f},{rss},{hwm}\n')
                except (OSError, KeyError, ProcessLookupError):
                    pass
                if ticks % 10 == 0:
                    current = capture_cgroups(started)
                    for path, fields in current.items():
                        if fields:
                            counters[path] = fields
                    save(root/(key+'.cgroup-last.json'), counters)
                    trace.flush()
            ticks += 1
            time.sleep(.1)
        rc = process.wait()
    if started:
        for path, fields in capture_cgroups(started).items():
            if fields:
                counters[path] = fields
    row = read(output)
    failure = read(output.with_suffix('.failure.json'))
    classification = classify(rc, row, failure, (root/(key+'.stderr')).read_text(), counters)
    if classification in ('memory_allocation_failure','slurm_out_of_memory','cgroup_out_of_memory') and not output.with_suffix('.ready.json').exists():
        classification = 'setup_memory_failure'
    record = dict(key=key, returncode=rc, classification=classification,
                  total_seconds=time.monotonic()-begin, sampled_lifetime_peak_bytes=peak,
                  job_id=os.environ['SLURM_JOB_ID'], step_id=(started or {}).get('step_id'),
                  cgroup_after=counters, command=cmd)
    save(record_path, record)
    print(json.dumps(record), flush=True)
    if classification == 'completed':
        assert row['active_wires'] == list(range(n))
        assert row['source_sha256'] == hashlib.sha256(Path('measure.py').read_bytes()).hexdigest()
        assert row['protocol_sha256'] == hashlib.sha256(Path('protocol.json').read_bytes()).hexdigest()
        assert row['hwm_reset_error'] is None and len(row['gradient']) == 96
        assert row['affinity'] == [row['affinity_before'][0]]
        assert row['threadpools'] and all(p['num_threads'] == 1 for p in row['threadpools'])
    return record


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('phase', choices=['smoke', 'backprop', 'adjoint', 'parameter-shift'])
    ap.add_argument('--start', type=int, default=21)
    ap.add_argument('--stop', type=int, default=32)
    args = ap.parse_args()
    root = Path(args.phase + '-results')
    if args.phase=='smoke':
        root.mkdir(exist_ok=False)
    else:
        root.mkdir(exist_ok=True)
    protocol = json.loads(Path('protocol.json').read_text())
    assert 21 <= args.start <= args.stop <= 32
    schedule = ([(n, m) for n in protocol['smoke_qubits'] for m in protocol['methods']]
                if args.phase == 'smoke' else [(n, args.phase) for n in range(args.start, args.stop+1)])
    if args.phase != 'smoke':
        gate = json.loads(Path('smoke-validation.json').read_text())
        assert gate['checks_passed'] and gate['resource_gate_passed']
        assert gate['source_sha256'] == hashlib.sha256(Path('measure.py').read_bytes()).hexdigest()
        assert gate['protocol_sha256'] == hashlib.sha256(Path('protocol.json').read_bytes()).hexdigest()
    prior=[]
    if args.phase!='smoke':
        for n in range(21,args.start):
            key=f'n{n:02d}-{args.phase}'
            previous=json.loads((root/(key+'.process.json')).read_text())
            row=json.loads((root/(key+'.json')).read_text())
            assert previous['classification']=='completed' and previous['returncode']==0
            assert row['source_sha256']==gate['source_sha256'] and row['protocol_sha256']==gate['protocol_sha256']
            prior.append(previous)
    save(root/('schedule-'+os.environ['SLURM_JOB_ID']+'.json'), schedule)
    results = []
    for n, method in schedule:
        record = run_case(root, n, method)
        results.append(record)
        save(root/'progress.json', prior+results)
        if record['classification'] != 'completed':
            break
    save(root/('branch-summary-'+os.environ['SLURM_JOB_ID']+'.json'), dict(phase=args.phase, start=args.start, stop=args.stop, attempts=len(results),
         completed=sum(r['classification']=='completed' for r in results), terminal=results[-1],
         all_scheduled_completed=len(results)==len(schedule) and all(r['classification']=='completed' for r in results)))
    if args.phase == 'smoke' and (len(results)!=len(schedule) or results[-1]['classification']!='completed'):
        raise RuntimeError('Smoke incomplete; production prohibited')


if __name__ == '__main__':
    main()
