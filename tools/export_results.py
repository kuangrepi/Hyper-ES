"""Create a small public result bundle without host paths, IDs or raw outputs."""
import argparse
import csv
import hashlib
import json
from pathlib import Path


def export(source, output):
    output.mkdir(parents=True, exist_ok=False)
    def read(name):
        return json.loads((source/name).read_text())
    def write(name, value):
        (output/name).write_text(json.dumps(value,indent=2)+'\n')
    assert read('status.json')['state'] == 'complete'
    efficiency = read('efficiency.json')
    write('efficiency.json', efficiency)
    with (output/'efficiency.csv').open('w') as f:
        writer=csv.DictWriter(f,fieldnames=list(efficiency[0]),lineterminator='\n');writer.writeheader();writer.writerows(efficiency)
    write('accuracy.json',read('accuracy_comparison.json'))
    write('gradient_samples.json',read('gradient_sample_budget.json'))
    write('software_versions.json',read('software_versions.json'))
    counts=read('training_counts_and_peaks.json')
    for value in counts.values():
        value['worker_count']=len(value.pop('workers'))
    write('native_memory_and_counts.json',counts)
    protocol=read('protocol.json')
    keep=['seed','gpu_count','model','gpu_model','generations','population','grid_evaluations',
          'scale_grid','dare_ps','sigma0','initial_covariance','dropout','paper','paper_reference',
          'paper_conflicts','gpu_hours','hyper_boundary','memory_boundary','baseline_boundary']
    write('protocol.json',{k:protocol[k] for k in keep})
    write('data_protocol.json',read('data_audit.json'))
    stages=[]
    for name in ['directions','grid','es','grpo','test_hyper','test_grpo']:
        t=read(f'{name}.timing.json')
        assert t['returncode']==0 and not t['telemetry_errors']
        stages.append(dict(stage=name,start_unix=t['start']['unix'],end_unix=t['end']['unix'],
                      wall_hours=(t['end']['monotonic']-t['start']['monotonic'])/3600,
                      allocated_gpu_count=len(t['gpus']),resources=read(f'{name}.resources.json')))
    write('stages.json',stages)
    write('timing_boundaries.json',dict(first_direction=read('first_direction.json'),
        last_search_eval=read('last_search_eval.json'),completed_unix=read('status.json')['heartbeat']))
    meta=read('hyper_adapter/cmaes_meta.json')
    assert len(meta['history'])==50 and meta['paper_protocol'] and meta['sigma0']==.3
    write('es_history.json',meta['history'])
    grid=list(csv.DictReader((source/'grid/results.csv').open()))
    assert len(grid)==84
    with (output/'grid.csv').open('w') as f:
        writer=csv.DictWriter(f,fieldnames=list(grid[0]),lineterminator='\n');writer.writeheader();writer.writerows(grid)
    write('MANIFEST.json',dict(files={p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in sorted(output.iterdir())},
        excluded=['model weights','raw generated answers','raw telemetry','local paths and process/GPU UUIDs'],
        note='Sanitized compact export of a completed run; not a benchmark of the newly packaged serial reference.'))
    print(f'Exported {len(list(output.iterdir()))} files to {output}')


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('source',type=Path)
    parser.add_argument('output',type=Path)
    args=parser.parse_args()
    export(args.source,args.output)
