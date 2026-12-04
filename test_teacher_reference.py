"""Student v3 block against the ORIGINAL Kimi-K3 teacher code, on random tiny weights. CI only.

Executed third-party code: modeling_kimi_linear.py and configuration_kimi_k3.py at a pinned Hugging Face revision
(fetch_teacher_code.py), and flash-linear-attention at a pinned commit, whose Triton kernels run on CPU through the
Triton interpreter. Weight names and layouts come from the original modules' own parameters.

Compared: x + attention(input_layernorm(x)) for three KDA layers and one MLA layer, then
x + shared_experts(post_attention_layernorm(x)): the STUDENT topology. Attention residuals, per-layer FFN and routed
experts are not covered (audit D1, D3, D4).

Usage: python test_teacher_reference.py <teacher code dir> <flash-linear-attention checkout>
"""
import os
os.environ['TRITON_INTERPRET'] = '1'
import builtins
import dataclasses
import importlib
import json
import re
import sys
import types
from pathlib import Path

HERE = Path(__file__).resolve().parent
TEACHER, FLA = Path(sys.argv[1]).resolve(), Path(sys.argv[2]).resolve()
sys.path.insert(0, str(HERE))

import numpy as np
import jax, jax.numpy as jnp
from flax.traverse_util import flatten_dict, unflatten_dict
import torch
import staged_transfer as st


from triton.runtime.autotuner import Autotuner


def first_config(self, tuning_key, configs, bench_fn):
    """The interpreter has nothing to time or cache: autotuning picks the first candidate (all candidates compute the same)."""
    self.cache[tuning_key] = configs[0]
    return True


Autotuner.check_disk_cache = first_config


def bare(name, path):
    """A package without running its __init__: only the submodules the teacher needs get imported."""
    module = types.ModuleType(name); module.__path__ = [str(path)]; sys.modules[name] = module
    return module


fla = bare('fla', FLA / 'fla')
fla.__version__ = re.search(r"__version__\s*=\s*['\"]([^'\"]+)", (FLA / 'fla' / '__init__.py').read_text(encoding='utf-8')).group(1)
fla_modules = bare('fla.modules', FLA / 'fla' / 'modules')
fla.modules = fla_modules
fla.ops = bare('fla.ops', FLA / 'fla' / 'ops')
fla_modules.ShortConvolution = importlib.import_module('fla.modules.causal_conv1d.ops').ShortConvolution
fla_modules.FusedRMSNormGated = importlib.import_module('fla.modules.norm.fused_norm_gate').FusedRMSNormGated
bare('k3teacher', TEACHER)
K3 = importlib.import_module('k3teacher.modeling_kimi_linear')
Config = importlib.import_module('k3teacher.configuration_kimi_k3').KimiLinearConfig


class LoopIndex(int):
    """Compiled Triton loop variables are tensors with `.to()`; the interpreter hands out plain ints."""
    def to(self, *args, **kwargs):
        return self


for module_name, module in list(sys.modules.items()):
    if module_name.startswith('fla.') and module is not None:
        module.range = lambda *args: map(LoopIndex, builtins.range(*args))

results = []


def check(name, ok, detail=''):
    assert ok, (name, detail)
    results.append(f'{name} {detail}'.strip()); print(f'[PASS] {name} {detail}', flush=True)


real = json.loads((TEACHER / 'config.json').read_text(encoding='utf-8'))['text_config']
linear = real['linear_attn_config']
check('real_config_constants_used_by_student',
      real['rms_norm_eps'] == 1e-5 and real['hidden_act'] == 'situ' and real['activation_situ_beta'] == 4.0
      and real['activation_situ_linear_beta'] == 25.0 and real['mla_use_output_gate'] and linear['gate_lower_bound'] == -5.0
      and linear['use_full_rank_gate'] and linear['short_conv_kernel_size'] == 4 and linear['head_dim'] == 128,
      str({k: real.get(k) for k in ('rms_norm_eps', 'activation_situ_beta', 'activation_situ_linear_beta')}))

D, DH, ROPE = 12, 128, 8                # head width stays 128: the student fixes the KDA gate rank at 128


def teacher_layers(heads, seed):
    kw = {k: v for k, v in real.items() if k not in ('quantization_config', '_attn_implementation', 'auto_map', 'dtype', 'torch_dtype', 'architectures')}
    kw.update(vocab_size=16, hidden_size=D, head_dim=None, num_hidden_layers=4, num_attention_heads=heads, num_key_value_heads=heads,
              intermediate_size=20, q_lora_rank=10, kv_lora_rank=6, qk_nope_head_dim=DH, qk_rope_head_dim=ROPE, v_head_dim=DH,
              num_experts=2, num_experts_per_token=1, num_shared_experts=1, moe_intermediate_size=20, routed_expert_hidden_size=6,
              first_k_dense_replace=1, moe_layer_freq=1, num_expert_group=1, topk_group=1, attn_res_block_size=None,
              linear_attn_config=dict(linear, kda_layers=[1, 2, 3], full_attn_layers=[4], num_heads=heads, head_dim=DH))
    cfg = Config(**kw); cfg._attn_implementation = 'eager'
    layers = [K3.KimiDecoderLayer(cfg, i).float().eval() for i in range(4)]
    gen = torch.Generator().manual_seed(seed)
    with torch.no_grad():
        for layer in layers:
            for name, p in layer.named_parameters():
                if p.ndim == 1 and 'norm' in name:
                    p.uniform_(0.05, 0.4, generator=gen)
                else:
                    p.normal_(0, 0.1 if '.f_' in name else 0.35, generator=gen)
    return layers


def export(layers):
    return {f'language_model.model.layers.{i}.{n}': p.detach().numpy().copy() for i, l in enumerate(layers) for n, p in l.named_parameters()}


@torch.no_grad()
def teacher_block(layers, x, keep):
    S = x.shape[1]
    mask = torch.triu(torch.full((S, S), torch.finfo(torch.float32).min), 1)[None, None]
    for i, layer in enumerate(layers):
        layer.self_attn.o_proj.weight[:, keep * DH:] = 0                  # the student keeps the first `keep` heads
        h = layer.input_layernorm(x)
        x = x + (layer.self_attn(hidden_states=h, attention_mask=mask) if i == 3 else layer.self_attn(hidden_states=h))
    ffn = layers[1]
    return x + ffn.block_sparse_moe.shared_experts(ffn.post_attention_layernorm(x))


PC = st.StudentConfig(d_model=D, num_blocks=1, n_layers=4, n_heads=2, d_head=DH, q_lora_rank=10, kv_lora_rank=6,
                      qk_rope_head_dim=ROPE, d_ff=20, mla_positions=(3,), vocab=16, dar_latent=8)


def student_block(T, x, cfg):
    block = st.DARBlock(cfg=cfg, block_idx=0, layer_idx_start=0)
    hist = jnp.zeros((0,) + x.shape, jnp.float32); cs = jnp.zeros((x.shape[1], 2), jnp.float32)
    init = flatten_dict(block.init(jax.random.PRNGKey(0), jnp.asarray(x), hist, cs, cs)['params'], sep='/')
    leaves = {}
    for i in range(4):
        got = st.teacher_mla_leaves(T, i, 2, DH, ROPE, 6) if i == 3 else st.teacher_kda_leaves(T, i, 2, DH)
        leaves.update({f'layer_{i}/{k}': v for k, v in got.items()})
    for w, v in st.teacher_ffn(T, 1, cfg.rev).items():
        leaves['pre_ffn_norm/scale' if w == 'pre_ffn_norm' else f'ffn/{w}/kernel'] = v
    left = [k for k in init if k not in leaves and '/dar/' not in k and not k.endswith('_conv_b') and not (cfg.rev == 'v2' and k == 'pre_ffn_norm/scale')]
    assert not left and set(leaves) <= set(init), (left[:5], sorted(set(leaves) - set(init))[:5])
    for k, v in leaves.items():
        assert np.shape(v) == init[k].shape, (k, np.shape(v), init[k].shape)
    params = {k: np.asarray(leaves.get(k, init[k]), np.float32) for k in init}
    return np.asarray(block.apply({'params': unflatten_dict(params, sep='/')}, jnp.asarray(x), hist, cs, cs)[0], np.float64)


st.BF.update(dtype=jnp.float32, param_dtype=jnp.float32)
xb = np.random.default_rng(31).normal(size=(2, 11, D)).astype(np.float32)
for heads, label, seed in ((2, 'same_heads', 5), (3, 'sliced_heads', 6)):
    layers = teacher_layers(heads, seed)
    T = export(layers)
    want = teacher_block(layers, torch.from_numpy(xb.copy()), 2).numpy().astype(np.float64) - xb
    err = float(np.abs(student_block(T, xb, PC) - xb - want).max() / np.abs(want).max())
    check(f'original_code_block_parity_{label}', err < 2e-4, f'relative max error {err:.2e}')
    err_v2 = float(np.abs(student_block(T, xb, dataclasses.replace(PC, rev='v2')) - xb - want).max() / np.abs(want).max())
    check(f'original_code_detects_v2_{label}', err_v2 > 2e-2, f'v2 relative max error {err_v2:.2e}')

import transformers, triton
versions = f'torch {torch.__version__}, triton {triton.__version__}, transformers {transformers.__version__}'
print('::notice title=teacher reference::' + '%0A'.join(results + [versions]))
print(f'ALL {len(results)} TEACHER-REFERENCE CHECKS PASS')
