"""DARE without rescaling, weighted TIES, and rank-r LoRA reconstruction."""
import hashlib
import json
from pathlib import Path
import re
import shutil

import numpy as np
import torch
from safetensors.torch import load_file, save_file


def decode(theta, groups, n):
    x = np.asarray(theta, dtype=np.float64).reshape(len(groups), 2, n)
    # Stable sigmoid; no legacy 0.05 + 0.94 * sigmoid restriction.
    p = np.exp(-np.logaddexp(0, -x[:, 0]))
    weights = np.exp(x[:, 1] - x[:, 1].max(axis=1, keepdims=True))
    weights /= weights.sum(axis=1, keepdims=True)
    return dict(zip(groups, p)), dict(zip(groups, weights))


def group_id(prefix):
    layer = re.search(r'layers\.(\d+)\.', prefix)
    if layer is None or not any(s in prefix for s in ['.self_attn.', '.mlp.']):
        raise ValueError(f'Unsupported module: {prefix}')
    return f'layers.{layer[1]}.{"attn" if ".self_attn." in prefix else "mlp"}'


def hash_seed(text):
    return int.from_bytes(hashlib.md5(text.encode()).digest()[:4], 'little') % (2**20)


class DirectionPool:
    """Cache full BA deltas on CPU; stream one module to the merge device."""
    def __init__(self, adapters, device='cpu'):
        if not adapters:
            raise ValueError('At least one adapter is required')
        self.adapters = [Path(p) for p in adapters]
        configs = [json.loads((p/'adapter_config.json').read_text()) for p in self.adapters]
        reference = configs[0]
        for c in configs:
            for field in ['r', 'lora_alpha', 'target_modules', 'base_model_name_or_path']:
                if c.get(field) != reference.get(field):
                    raise ValueError(f'Adapter configuration mismatch: {field}')
            if any(c.get(k) for k in ['use_dora','use_rslora','rank_pattern','alpha_pattern','modules_to_save']):
                raise ValueError('Only ordinary, uniform-rank LoRA adapters are supported')
            if c.get('fan_in_fan_out') or c.get('bias', 'none') != 'none':
                raise ValueError('Transposed weights and trained biases are not supported')
        self.rank = int(reference['r'])
        if self.rank <= 0:
            raise ValueError('Rank must be positive')
        self.scaling = float(reference['lora_alpha']) / self.rank
        if self.rank <= 0 or self.scaling <= 0:
            raise ValueError('Rank and alpha must be positive')
        self.device = device
        self.n = len(adapters)
        self.deltas = []
        expected_keys = None
        for path in self.adapters:
            tensors = load_file(str(path/'adapter_model.safetensors'))
            if expected_keys is not None and set(tensors) != expected_keys:
                raise ValueError('Adapters must have identical tensor keys')
            expected_keys = set(tensors)
            prefixes = [k.removesuffix('.lora_A.weight') for k in tensors if k.endswith('.lora_A.weight')]
            if len(prefixes)*2 != len(tensors):
                raise ValueError('Expected only paired lora_A/lora_B tensors')
            delta = {p: self.scaling*(tensors[p+'.lora_B.weight'].float() @ tensors[p+'.lora_A.weight'].float())
                     for p in prefixes}
            if self.deltas and any(delta[p].shape != self.deltas[0][p].shape for p in delta):
                raise ValueError('Adapter matrix shapes differ')
            self.deltas.append(delta)
        self.modules = {}
        for prefix in self.deltas[0]:
            self.modules.setdefault(group_id(prefix), []).append(prefix)
        self.groups = sorted(self.modules, key=lambda s:(int(s.split('.')[1]), s.split('.')[2]=='mlp'))
        self.dimension = len(self.groups)*2*self.n

    @torch.no_grad()
    def merge(self, drops, weights, scale, output, grid_masks=False):
        if not np.isfinite(scale) or scale <= 0:
            raise ValueError('Scale must be finite and positive')
        output = Path(output)
        output.mkdir(parents=True, exist_ok=False)
        merged = {}
        for group in self.groups:
            w = torch.tensor(weights[group], dtype=torch.float32, device=self.device).view(self.n,1,1)
            if not torch.isfinite(w).all() or (w < 0).any() or w.sum() <= 0:
                raise ValueError('Mixing weights must be finite, nonnegative, and nonzero')
            for prefix in sorted(self.modules[group]):
                sparse = []
                for i, delta in enumerate(self.deltas):
                    p = float(drops[group][i])
                    if not 0 <= p <= 1:
                        raise ValueError('Dropout must lie in [0,1]')
                    dw = delta[prefix].to(self.device)
                    seed = 42+i if grid_masks else 42+i+hash_seed(group)+hash_seed(prefix)
                    generator = torch.Generator(device=self.device).manual_seed(seed)
                    mask = torch.bernoulli(torch.full_like(dw, 1-p), generator=generator)
                    sparse.append(dw*mask)  # Deliberately no 1/(1-p) rescaling.
                stacked = torch.stack(sparse)
                elected = torch.sign((stacked*w).sum(0))
                agree = (torch.sign(stacked)==elected.unsqueeze(0)) | (elected.unsqueeze(0)==0)
                numerator = (stacked*agree*w).sum(0)
                denominator = (agree*w).sum(0)
                delta = torch.where(denominator>0, numerator/denominator, torch.zeros_like(numerator))
                delta = delta*(scale*self.n/self.scaling)
                u,s,v = torch.svd_lowrank(delta, q=min(self.rank+4,min(delta.shape)))
                rank = min(self.rank,len(s))
                root = s[:rank].clamp_min(0).sqrt()
                merged[prefix+'.lora_B.weight'] = (u[:,:rank]*root).half().contiguous().cpu()
                merged[prefix+'.lora_A.weight'] = (root[:,None]*v[:,:rank].T).half().contiguous().cpu()
        save_file(merged, str(output/'adapter_model.safetensors'))
        shutil.copy2(self.adapters[0]/'adapter_config.json', output/'adapter_config.json')
        return output
