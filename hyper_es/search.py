"""Portable serial reference; supply an evaluator returning accuracy in [0,1]."""
import argparse
import importlib
import json
from pathlib import Path
import tempfile

import cma
import numpy as np
import torch

from .merge import DirectionPool, decode


def run(args):
    output = Path(args.output)
    output.mkdir(parents=True, exist_ok=False)
    module, name = args.evaluator.split(':')
    evaluate = getattr(importlib.import_module(module), name)
    evaluator_config = json.loads(Path(args.evaluator_config).read_text()) if args.evaluator_config else {}
    torch.manual_seed(args.seed)
    pool = DirectionPool(args.adapters, args.device)
    metadata = dict(dimension=pool.dimension, directions=pool.n, groups=pool.groups,
                    generations=args.generations, population=args.population, sigma0=.3,
                    initial_coordinate_stds=1., seed=args.seed, evaluator=args.evaluator,
                    implementation='serial reference; not the measured eight-GPU scheduler')
    (output/'protocol.json').write_text(json.dumps(metadata,indent=2)+'\n')

    def score(drops, weights, scale, grid=False):
        with tempfile.TemporaryDirectory(dir=output, prefix='candidate_') as temp:
            adapter = pool.merge(drops, weights, scale, Path(temp)/'adapter', grid_masks=grid)
            value = float(evaluate(str(adapter), evaluator_config))
            if not np.isfinite(value) or not 0 <= value <= 1:
                raise ValueError('Evaluator must return finite accuracy in [0,1]')
            return value

    uniform = {g: np.ones(pool.n)/pool.n for g in pool.groups}
    grid = []
    for scale in np.round(np.arange(10,31)/10,1):
        for p in [.3,.5,.7,.9]:
            accuracy = score({g:[p]*pool.n for g in pool.groups}, uniform, float(scale), grid=True)
            grid.append(dict(scale=float(scale),dropout=p,accuracy=accuracy))
            (output/'grid.json').write_text(json.dumps(grid,indent=2)+'\n')
    best = max(grid,key=lambda r:r['accuracy'])
    x0 = np.zeros((len(pool.groups),2,pool.n))
    x0[:,0,:] = np.log(best['dropout']/(1-best['dropout']))
    optimizer = cma.CMAEvolutionStrategy(x0.ravel(),.3,dict(
        popsize=args.population,seed=args.seed,CMA_stds=np.ones(pool.dimension),verbose=-9))
    history = []
    for generation in range(args.generations):
        candidates = optimizer.ask()
        values = np.array([score(*decode(x,pool.groups,pool.n),best['scale']) for x in candidates])
        optimizer.tell(candidates, (-(values-values.mean())/(values.std()+1e-8)).tolist())
        history.append(dict(generation=generation+1,accuracy=values.tolist(),sigma=float(optimizer.sigma)))
        (output/'history.json').write_text(json.dumps(history,indent=2)+'\n')
        np.save(output/'mean.npy', optimizer.mean)
    pool.merge(*decode(optimizer.mean,pool.groups,pool.n),best['scale'],output/'adapter')
    (output/'best_grid.json').write_text(json.dumps(best,indent=2)+'\n')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--adapters',nargs='+',required=True)
    parser.add_argument('--output',required=True,help='New directory; existing output is never overwritten')
    parser.add_argument('--evaluator',required=True,help='Importable module:function(adapter_directory, config) -> accuracy')
    parser.add_argument('--evaluator-config',help='Optional JSON configuration for the evaluator')
    parser.add_argument('--device',default='cpu')
    parser.add_argument('--generations',type=int,default=50)
    parser.add_argument('--population',type=int,default=24)
    parser.add_argument('--seed',type=int,default=42)
    args = parser.parse_args()
    if args.generations < 1 or args.population < 2:
        parser.error('generations must be positive and population >= 2')
    run(args)


if __name__ == '__main__':
    main()
