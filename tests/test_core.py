import json
from pathlib import Path
import tempfile
import unittest

import numpy as np
import torch
from safetensors.torch import save_file, load_file

from hyper_es.merge import DirectionPool, decode


def toy_score(adapter_directory, config):
    weights=load_file(str(Path(adapter_directory)/'adapter_model.safetensors'))
    value=sum(float(w.float().square().sum()) for w in weights.values())
    return 1/(1+value)


class CoreTest(unittest.TestCase):
    def test_decode(self):
        p,w=decode(np.zeros(20),['layers.0.attn'],10)
        np.testing.assert_allclose(p['layers.0.attn'],.5)
        np.testing.assert_allclose(w['layers.0.attn'],.1)
        x=np.zeros(20);x[:10]=np.log(9)
        p,_=decode(x,['layers.0.attn'],10)
        np.testing.assert_allclose(p['layers.0.attn'],.9)

    def test_merge_identity_and_zero_dropout(self):
        with tempfile.TemporaryDirectory() as t:
            root=Path(t);adapter=root/'input';adapter.mkdir()
            (adapter/'adapter_config.json').write_text(json.dumps(dict(r=2,lora_alpha=4,bias='none')))
            prefix='base_model.model.model.layers.0.self_attn.q_proj'
            a=torch.tensor([[1.,0.,0.],[0.,2.,0.]])
            b=torch.tensor([[1.,0.],[0.,1.],[1.,1.]])
            save_file({prefix+'.lora_A.weight':a,prefix+'.lora_B.weight':b},str(adapter/'adapter_model.safetensors'))
            pool=DirectionPool([adapter])
            output=pool.merge({'layers.0.attn':[0.]},{'layers.0.attn':[1.]},1,root/'output')
            merged=load_file(str(output/'adapter_model.safetensors'))
            actual=merged[prefix+'.lora_B.weight'].float()@merged[prefix+'.lora_A.weight'].float()
            torch.testing.assert_close(actual,b@a,atol=.005,rtol=.005)
            with self.assertRaises(FileExistsError):
                pool.merge({'layers.0.attn':[0.]},{'layers.0.attn':[1.]},1,output)

    def test_search_grid_and_generations(self):
        from types import SimpleNamespace
        from hyper_es.search import run
        torch.set_num_threads(1)
        with tempfile.TemporaryDirectory() as t:
            root=Path(t);adapter=root/'input';adapter.mkdir()
            (adapter/'adapter_config.json').write_text(json.dumps(dict(r=2,lora_alpha=4,bias='none')))
            prefix='base_model.model.model.layers.0.mlp.up_proj'
            save_file({prefix+'.lora_A.weight':torch.ones(2,3),prefix+'.lora_B.weight':torch.ones(3,2)},
                      str(adapter/'adapter_model.safetensors'))
            run(SimpleNamespace(adapters=[str(adapter)],output=str(root/'run'),device='cpu',
                                evaluator=__name__+':toy_score',evaluator_config=None,
                                generations=2,population=4,seed=42))
            self.assertEqual(len(json.loads((root/'run/grid.json').read_text())),84)
            self.assertEqual(len(json.loads((root/'run/history.json').read_text())),2)
            self.assertTrue((root/'run/adapter/adapter_model.safetensors').exists())


if __name__=='__main__':
    unittest.main()
