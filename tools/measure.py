"""Measure one foreground command; does not schedule or detach experiments."""
import argparse
import json
import os
from pathlib import Path
import subprocess
import threading
import time

from telemetry import sample_devices, summarize


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--gpus',required=True,help='Physical GPU indices, comma separated')
    parser.add_argument('--output',type=Path,required=True,help='A new output directory')
    parser.add_argument('command',nargs=argparse.REMAINDER)
    args=parser.parse_args()
    cards=[int(g) for g in args.gpus.split(',')]
    cmd=args.command[1:] if args.command[:1]==['--'] else args.command
    if not cmd or len(cards)!=len(set(cards)):
        parser.error('Provide a command and distinct GPU indices')
    import pynvml as nv
    nv.nvmlInit()
    hardware=[]
    for g in cards:
        handle=nv.nvmlDeviceGetHandleByIndex(g)
        if nv.nvmlDeviceGetComputeRunningProcesses(handle):
            raise RuntimeError(f'GPU {g} already has compute processes; refusing a shared-device measurement')
        name=nv.nvmlDeviceGetName(handle)
        hardware.append(dict(index=g,name=name.decode() if isinstance(name,bytes) else name,
                             total_memory_bytes=nv.nvmlDeviceGetMemoryInfo(handle).total))
    nv.nvmlShutdown()
    args.output.mkdir(parents=True,exist_ok=False)
    stop=threading.Event();errors=[];peaks={str(g):0 for g in cards}
    worker=threading.Thread(target=sample_devices,args=(cards,stop,args.output/'gpu.jsonl',errors,peaks))
    worker.start()
    start=time.monotonic();started_unix=time.time()
    rc=None
    try:
        env=dict(os.environ,CUDA_VISIBLE_DEVICES=args.gpus)
        with (args.output/'command.log').open('w') as log:
            rc=subprocess.run(cmd,env=env,stdout=log,stderr=subprocess.STDOUT).returncode
    finally:
        end=time.monotonic();stop.set();worker.join()
    results=dict(start_unix=started_unix,elapsed_hours=(end-start)/3600,
                 allocated_gpu_hours=len(cards)*(end-start)/3600,hardware=hardware,
                 returncode=rc,telemetry_errors=errors,**summarize(args.output/'gpu.jsonl',start,end))
    (args.output/'summary.json').write_text(json.dumps(results,indent=2)+'\n')
    print(json.dumps(results,indent=2))
    raise SystemExit(rc or bool(errors))


if __name__=='__main__':
    main()
