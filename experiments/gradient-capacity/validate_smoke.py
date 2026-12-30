"""Offline validation only: no simulator, cluster submission or large allocations."""
import hashlib
import json
from pathlib import Path
import numpy as np
from independent_oracle import independent_six_qubit_check


def main():
    root = Path(__file__).resolve().parent
    protocol = json.loads((root/'protocol.json').read_text())
    source_hash = hashlib.sha256((root/'measure.py').read_bytes()).hexdigest()
    protocol_hash = hashlib.sha256((root/'protocol.json').read_bytes()).hexdigest()
    rows = []
    for n in protocol['smoke_qubits']:
        for method in protocol['methods']:
            key = f'n{n:02d}-{method}'
            row = json.loads((root/'smoke-results'/(key+'.json')).read_text())
            process = json.loads((root/'smoke-results'/(key+'.process.json')).read_text())
            assert process['returncode']==0 and process['classification']=='completed'
            assert row['qubits']==n and row['method']==method and row['active_wires']==list(range(n))
            assert row['groups']==32 and row['gates']==160 and row['parameters']==96
            assert row['operation_names']==['RY','RX','CNOT','RY','CNOT']*32
            assert row['source_sha256']==source_hash and row['protocol_sha256']==protocol_hash
            assert row['machine']=='aarch64' and row['state_dtype']=='complex128'
            assert row['torch_threads']==row['torch_interop_threads']==1
            assert row['threadpools'] and all(p['num_threads']==1 for p in row['threadpools'])
            assert row['affinity']==[row['affinity_before'][0]] and len(row['affinity_before'])==48
            assert row['hwm_reset_error'] is None
            assert row['baseline']['VmHWM']<=row['baseline']['VmRSS']+2**20
            assert row['rss_peak_bytes']==row['end']['VmHWM']>=row['baseline']['VmRSS']
            assert row['incremental_peak_bytes']==row['rss_peak_bytes']-row['baseline']['VmRSS']
            assert len(row['gradient'])==96 and np.isfinite(row['gradient']).all()
            assert np.linalg.norm(row['gradient'])>1e-12 and np.isfinite(row['value'])
            assert row['elapsed_seconds']>0 and row['cgroup_end']['entries']
            rows.append(row)
    assert len({json.dumps(r['versions'],sort_keys=True) for r in rows})==1
    worst = 0.0
    for n in protocol['smoke_qubits']:
        peers = [r for r in rows if r['qubits']==n]
        ref = peers[0]
        for row in peers:
            assert row['angles_sha256']==ref['angles_sha256']
            assert abs(row['value']-ref['value'])<1e-10
            worst=max(worst,float(np.max(np.abs(np.array(row['gradient'])-ref['gradient']))))
    assert worst<1e-9
    angles=np.random.default_rng(20261102).uniform(-1,1,96)
    value, gradient=independent_six_qubit_check(angles)
    oracle_error=max(float(np.max(np.abs(np.array(r['gradient'])-gradient))) for r in rows if r['qubits']==6)
    assert oracle_error<1e-9
    assert all(abs(r['value']-value)<1e-10 for r in rows if r['qubits']==6)
    limits=[]
    for row in rows:
        for path, fields in row['cgroup_end']['entries'].items():
            if '/job_' not in path:
                continue
            raw=fields.get('memory.limit_in_bytes', fields.get('memory.max', 'max'))
            if raw!='max' and int(raw)<2**50:
                limits.append(int(raw))
    assert limits and len(set(limits))==1, limits
    actual_limit=limits[0]
    plans={}
    for method in protocol['methods']:
        r=next(r for r in rows if r['qubits']==20 and r['method']==method)
        projected=[]
        for n in protocol['qubits']:
            projected.append(dict(qubits=n, peak_GiB=(r['baseline']['VmRSS']+r['incremental_peak_bytes']*2**(n-20))/2**30,
                                  seconds=r['elapsed_seconds']*2**(n-20)))
        threshold=next((x['qubits'] for x in projected if x['peak_GiB']>actual_limit/2**30), None)
        plans[method]=dict(n20_seconds=r['elapsed_seconds'],n20_peak_MiB=r['rss_peak_bytes']/2**20,
                           projected_first_exceeds_actual_cgroup_limit=threshold,
                           projected_successful_case_node_hours=sum(x['seconds'] for x in projected if threshold is None or x['qubits']<threshold)/3600,
                           projections=projected)
    result=dict(checks_passed=True,resource_gate_passed=False,resource_gate_note='Requires explicit review of these measured projections and job limits before production.',
                source_sha256=source_hash,protocol_sha256=protocol_hash,validated_cases=len(rows),max_gradient_error=worst,
                actual_cgroup_limit_bytes=actual_limit, actual_cgroup_limit_GiB=actual_limit/2**30,
                independent_numpy_6q_error=oracle_error,plans=plans,
                planning_caveat='Doubling in qubits projected from n20; native buffers, pruning and runtime may differ. These are not measured capacity thresholds. No runtime estimate for failed allocation is treated as a full successful gradient.')
    (root/'smoke-validation.json').write_text(json.dumps(result,indent=2)+'\n')
    print(json.dumps(result,indent=2))


if __name__=='__main__':
    main()
