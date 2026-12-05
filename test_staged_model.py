"""Model-level unit checks for the staged pipeline (audit 1.4.3, CPU, micro sizes).

Covers the failure classes the 19 core tests could not see:
  (i)  grown-model identity with NONZERO DAR alpha (would catch C4),
  (ii) one optimizer step moves params by ~lr, not ~params (would catch C3),
  (iii) transplant covers every grown leaf with zero-init outputs (would catch C5).
"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
import numpy as np
import jax, jax.numpy as jnp
import optax
from flax.traverse_util import flatten_dict, unflatten_dict
import staged_core
from staged_core import build_growth_plan, cka_penalty
from staged_transfer import (StudentConfig, StudentLM, transplant_params, make_tx, to_master,
                             trainable_mask, merge, sample)

results = []
def check(name, ok, detail=''):
    assert ok, (name, detail)
    results.append(name); print(f'[PASS] {name} {detail}')

BASE = StudentConfig(d_model=16, num_blocks=2, n_layers=8, vocab=64, n_heads=1, d_head=8,
                     q_lora_rank=16, kv_lora_rank=8, d_ff=32, mla_positions=(3, 7), dar_latent=8)
GROWN = StudentConfig(d_model=16, num_blocks=4, n_layers=16, vocab=64, n_heads=1, d_head=8,
                      q_lora_rank=16, kv_lora_rank=8, d_ff=32, mla_positions=(3, 7, 11, 15), dar_latent=8)
base_model = StudentLM(cfg=BASE); grown_model = StudentLM(cfg=GROWN)
ids_small = np.zeros((1, 8), np.int32)
params_base = jax.device_get(base_model.init(jax.random.PRNGKey(0), ids_small)['params'])

# force NONZERO DAR alpha so an un-gated/un-transplanted DAR contribution breaks identity
flat = flatten_dict(params_base, sep='/')
alpha_leaves = [k for k in flat if k.endswith('/dar/alpha_scale')]
assert len(alpha_leaves) == BASE.n_layers
for k in alpha_leaves: flat[k] = np.asarray(flat[k]) + 0.5
params_base = unflatten_dict(flat, sep='/')

plan = build_growth_plan(8, 16, list(range(8, 16)), strategy='spread')
for e in plan:
    if e['role'] == 'copy': e['ffn_source'] = None
grown_abstract = jax.eval_shape(lambda r: grown_model.init(jax.random.PRNGKey(0), ids_small)['params'], jax.random.PRNGKey(0))
gflat = flatten_dict(jax.device_get(grown_abstract), sep='/')
h1 = flatten_dict(params_base, sep='/')
new_flat = transplant_params(h1, gflat, plan, 8, 4, {})

# (iii) coverage + zero-init of copies (audit C5)
check('transplant_covers_all_leaves', set(new_flat) == set(gflat), f'{len(new_flat)} leaves')
check('copy_o_proj_zero_init', float(np.abs(np.asarray(new_flat['block_2/layer_8/mixer/o_proj/kernel'])).sum()) == 0.0)
check('copy_down_proj_zero_init', float(np.abs(np.asarray(new_flat['block_2/ffn/down_proj/kernel'])).sum()) == 0.0)
check('copy_dar_alpha_zero_init', float(np.abs(np.asarray(new_flat['block_2/layer_8/dar/alpha_scale'])).sum()) == 0.0)
check('copy_mixer_duplicated_not_zero', float(np.abs(np.asarray(new_flat['block_2/layer_8/mixer/q_proj/kernel'])).sum()) > 0,
      'dup of base mixer')
check('copy_ffn_gate_duplicated', float(np.abs(np.asarray(new_flat['block_2/ffn/gate_proj/kernel'])).sum()) > 0)
check('base_block_kept', float(np.abs(np.asarray(new_flat['block_0/layer_0/dar/alpha_scale']) - 0.5).sum()) < 1e-9,
      'base alpha stays 0.5')
check('base_ffn_kept', np.array_equal(np.asarray(new_flat['block_1/ffn/down_proj/kernel']),
                                      np.asarray(h1['block_1/ffn/down_proj/kernel'])))

params_grown = unflatten_dict(new_flat, sep='/')
probe_ids = jnp.asarray(np.random.default_rng(5).integers(0, 64, size=(1, 16)), jnp.int32)

# (i) grown identity with NONZERO base DAR alpha (audit C4 class)
lb = base_model.apply({'params': params_base}, probe_ids).astype(jnp.float32)
lg = grown_model.apply({'params': params_grown}, probe_ids).astype(jnp.float32)
d = float(np.abs(np.asarray(lb) - np.asarray(lg)).max())
check('grown_identity_nonzero_alpha', d < 1e-4, f'max_abs_diff={d:.2e}')

# representation shapes for the penalty (audit F1: pre-projection contributions)
_, reps = grown_model.apply({'params': params_grown}, probe_ids, collect_blocks=True)
check('reps_shapes', reps['mixer'].shape == (4, 1, 16, 8) and reps['ffn'].shape == (4, 1, 16, 32),
      f"{reps['mixer'].shape} {reps['ffn'].shape}")
_, cka_g = cka_penalty(reps['mixer'], 1.0, [(2, 0)], 0, 0)
check('copy_source_cka_below_one', float(cka_g[2, 0]) < 0.999, f'CKA(copy2, src0)={float(cka_g[2, 0]):.4f} (different inputs)')
# copy layer_8 must be a duplicate of base layer_0 (index fix: src layer = src_block*4 + li%4)
check('copy_layer_maps_to_source_layer', np.array_equal(np.asarray(new_flat['block_3/layer_13/mixer/q_proj/kernel']),
                                                        np.asarray(h1['block_1/layer_5/mixer/q_proj/kernel'])))
flat_grown = flatten_dict(params_grown, sep='/')
copy_blocks = [2, 3]
mask = trainable_mask(flat_grown, 'blocks', copy_blocks)
check('mask_covers_copies', all(mask[k] for k in flat_grown if k.startswith(('block_2/', 'block_3/'))))
tr3 = to_master(unflatten_dict({k: flat_grown[k] for k in flat_grown if mask[k]}, sep='/'))
fr3 = unflatten_dict({k: flat_grown[k] for k in flat_grown if not mask[k]}, sep='/')

# (ii) optimizer step: params move by ~lr, magnitudes preserved (audit C3 class)
tx = make_tx(tr3); op = tx.init(tr3)
batch = jnp.asarray(np.random.default_rng(6).integers(0, 64, size=(1, 17)), jnp.int32)
def loss_of(params):
    full = merge(params, fr3)
    logits, reps = grown_model.apply({'params': full}, batch[:, :-1], collect_blocks=True)
    ce = optax.softmax_cross_entropy_with_integer_labels(logits.astype(jnp.float32), batch[:, 1:]).mean()
    pen, _ = cka_penalty(reps['mixer'], 0.01, [(2, 0), (3, 1), (2, 3)], 16, 7)
    pen_f, _ = cka_penalty(reps['ffn'], 0.01, [(2, 0), (3, 1), (2, 3)], 16, 7)
    return ce + pen + pen_f, (ce, None)
(loss, (ce, _)), grads = jax.value_and_grad(loss_of, has_aux=True)(tr3)
updates, nop = tx.update(grads, op, tr3)
na = optax.apply_updates(tr3, updates)
w_old = np.asarray(tr3['block_2']['layer_8']['mixer']['q_proj']['kernel'])
w_new = np.asarray(na['block_2']['layer_8']['mixer']['q_proj']['kernel'])
step_size = float(np.abs(w_new - w_old).max())
check('step_moves_by_lr_bound', step_size <= 2.6e-4, f'max|delta|={step_size:.2e} (lr=1e-4)')
g_old = float(np.asarray(tr3['block_2']['pre_ffn_norm']['scale']).astype(np.float32).mean())
g_new = float(np.asarray(na['block_2']['pre_ffn_norm']['scale']).astype(np.float32).mean())
check('no_decay_or_blowup_on_1d', abs(g_new - g_old) <= 2.6e-4, f'norm scale {g_old:.5f}->{g_new:.5f}')
check('step_preserves_magnitude', float(np.abs(w_old).max()) > 1e-3 and float(np.abs(w_new).max()) > float(np.abs(w_old).max()) * 0.9,
      f'|old|max={float(np.abs(w_old).max()):.4f} |new|max={float(np.abs(w_new).max()):.4f}')
check('gradient_flows_to_copy_params', float(np.abs(np.asarray(grads['block_2']['layer_8']['mixer']['q_proj']['kernel'])).max()) > 0,
      'CKA on contributions gives grad at zero-init (audit F1)')
check('ce_finite_step', np.isfinite(float(ce)), f'ce={float(ce):.4f}')

# (ii-b) linear LR warm-up (STAGE_PROTOCOL P2/P5): ramp values, default unchanged, restart with a fresh state
from staged_transfer import lr_schedule
s = lr_schedule(100)
check('warmup_ramp_values', abs(float(s(0)) - 1e-6) < 1e-9 and abs(float(s(99)) - 1e-4) < 1e-9 and abs(float(s(5000)) - 1e-4) < 1e-9
      and abs(float(s(49)) - 5e-5) < 1e-8, f's0={float(s(0)):.2e} s49={float(s(49)):.2e} s99={float(s(99)):.2e}')
check('warmup_off_is_constant', lr_schedule(0) == 1e-4)
small = {'w': jnp.ones((3, 3), jnp.float32)}
g = {'w': jnp.full((3, 3), 0.1, jnp.float32)}
def first_step(warm):
    t = make_tx(small, warmup=warm); state = t.init(small)
    u, _ = t.update(g, state, small)
    return float(np.abs(np.asarray(u['w'])).max())
ratio = first_step(100) / first_step(0)
check('warmup_scales_first_update', abs(ratio - 0.01) < 1e-4, f'first update ratio {ratio:.5f}')

# (ii-c) gradual unfreezing (STAGE_PROTOCOL P2/P3): frozen groups are exactly frozen, a released group starts fresh
from staged_transfer import unfreeze_group
tree = {'block_0': {'layer_0': {'mixer': {'erase_gate': {'kernel': jnp.ones((3, 3))}, 'o_norm': {'scale': jnp.ones((3,))},
                                          'o_proj': {'kernel': jnp.ones((3, 3))}, 'q_proj': {'kernel': jnp.ones((3, 3))}}}}}
leaf = lambda t, name: np.asarray(t['block_0']['layer_0']['mixer'][name]['scale' if name == 'o_norm' else 'kernel'])
names = ('erase_gate', 'o_norm', 'o_proj', 'q_proj')
check('unfreeze_groups', [unfreeze_group(k) for k in ('block_0/layer_0/mixer/erase_gate/kernel', 'block_0/layer_0/mixer/o_norm/scale',
      'block_0/layer_0/mixer/o_proj/kernel', 'block_0/ffn/down_proj/kernel', 'block_0/layer_0/mixer/q_proj/kernel',
      'block_0/pre_ffn_norm/scale', 'final_norm/scale')] == ['new', 'norm', 'out', 'out', 'rest', 'new', 'norm'])
def grads_at(i):
    return jax.tree.map(lambda v: jnp.full(v.shape, 0.01 * (1 + 0.3 * i), jnp.float32), tree)
def trajectory(tx, steps):
    p, st, out = tree, tx.init(tree), []
    upd = jax.jit(tx.update)
    for i in range(steps):
        u, st = upd(grads_at(i), st, p); p = optax.apply_updates(p, u); out.append((u, p, st))
    return out
run = trajectory(make_tx(tree, warmup=2, unfreeze=[3, 5, 7]), 8)
first_step_of = dict(zip(names, (1, 3, 5, 7)))
for name in names:
    k = first_step_of[name]
    moved = [bool(np.any(leaf(u, name) != 0)) for u, _, _ in run]
    check(f'unfreeze_{name}_released_at_step_{k}', moved == [i + 1 >= k for i in range(8)]
          and all(np.array_equal(leaf(run[i][1], name), leaf(tree, name)) for i in range(k - 1)), str(moved))
fresh = make_tx(tree, warmup=2); fs = fresh.init(tree)
u_ref, _ = fresh.update(jax.tree.map(lambda v: v * 0 + 0.01 * (1 + 0.3 * 6), tree), fs, run[5][1])
check('released_group_is_a_fresh_adamw_with_ramp', np.allclose(leaf(run[6][0], 'q_proj'), leaf(u_ref, 'q_proj'), rtol=1e-5, atol=0),
      f"{leaf(run[6][0], 'q_proj')[0, 0]:.6e} vs {leaf(u_ref, 'q_proj')[0, 0]:.6e}")
only_new = {'block_0': {'layer_0': {'mixer': {'erase_gate': tree['block_0']['layer_0']['mixer']['erase_gate']}}}}
big = lambda v: v * 0 + 100.0                                         # frozen groups with huge gradients must not change clipping
tx_u = make_tx(tree, warmup=0, unfreeze=[3, 5, 7]); tx_n = make_tx(only_new, warmup=0)
g_mix = jax.tree.map(big, tree); g_mix['block_0']['layer_0']['mixer']['erase_gate'] = {'kernel': jnp.full((3, 3), 0.01)}
u_a, _ = tx_u.update(g_mix, tx_u.init(tree), tree)
u_b, _ = tx_n.update({'block_0': {'layer_0': {'mixer': {'erase_gate': g_mix['block_0']['layer_0']['mixer']['erase_gate']}}}}, tx_n.init(only_new), only_new)
check('frozen_groups_do_not_enter_clipping', np.allclose(leaf(u_a, 'erase_gate'), leaf(u_b, 'erase_gate'), rtol=1e-6, atol=0))

# (iv) A+B arm: lm_head-trainable mask (audit run 2 follow-up)
mask_default = trainable_mask(flat_grown, 'new', [])
mask_lm = trainable_mask(flat_grown, 'new', [], extra_prefixes=('lm_head/',))
lm_keys = [k for k in flat_grown if k.startswith('lm_head/')]
check('mask_default_excludes_lm_head', all(not mask_default[k] for k in lm_keys))
check('mask_new_lm_head_includes_lm_head', all(mask_lm[k] for k in lm_keys) and len(lm_keys) == 1)
check('mask_new_lm_head_superset', all(mask_lm[k] == (mask_default[k] or k.startswith('lm_head/')) for k in flat_grown))

# (iv) mixer outputs must reach the residual stream (regression: revision 2 dropped
# `x = x + d`, so mixers only acted through DAR; experiment.py adds them directly)
fb = flatten_dict(params_base, sep='/')
z = {k: (np.zeros_like(np.asarray(v)) if k.endswith('/dar/alpha_scale') else v) for k, v in fb.items()}
pz = unflatten_dict(z, sep='/')
pert = dict(z); kk = 'block_0/layer_1/mixer/o_proj/kernel'
pert[kk] = np.asarray(pert[kk]) + np.asarray(0.5, np.asarray(pert[kk]).dtype)
l0 = np.asarray(base_model.apply({'params': pz}, probe_ids).astype(jnp.float32))
l1 = np.asarray(base_model.apply({'params': unflatten_dict(pert, sep='/')}, probe_ids).astype(jnp.float32))
check('mixer_reaches_residual_with_zero_dar', float(np.abs(l1 - l0).max()) > 1e-3, f'max|dlogits|={float(np.abs(l1 - l0).max()):.3e}')

# (v) S2 localization diagnostics: shape, finiteness on a healthy model
_, rb = grown_model.apply({'params': params_grown}, probe_ids, collect_blocks=True)
import staged_transfer as st
check('diag_shape', rb['diag'].shape == (4, 5, len(st.DIAG_FIELDS)), str(rb['diag'].shape))
check('diag_finite_and_no_nonfinite_counts', bool(np.isfinite(np.asarray(rb['diag'])).all()) and float(np.asarray(rb['diag'])[..., 6:].sum()) == 0)
rep_ = st.s2_diag_report(np.asarray(rb['diag']), np.asarray(rb['diag']), [2, 3], l0, l0, l0, (1.0, 1.0))
check('diag_report_no_false_alarm', rep_['summary']['grown_first_nonfinite'] is None and rep_['summary']['nonfinite_logits']['grown_fp32'] == 0)
bad = np.asarray(rb['diag']).copy(); bad[2, 1, 5] = np.inf
check('diag_report_localizes_inf', st.s2_diag_report(bad, bad, [2, 3], l0, l0, l0, (1.0, 1.0))['summary']['grown_first_nonfinite']['block'] == 2)

# (vi) M-001 v2: held-out CE must not depend on the micro-batch size
val = np.random.default_rng(9).integers(0, 64, size=400).astype(np.int32)
m1, d1 = st.heldout_ce(base_model, params_base, {}, val, n_windows=5, batch=1)
m2, d2 = st.heldout_ce(base_model, params_base, {}, val, n_windows=5, batch=2)
m5, d5 = st.heldout_ce(base_model, params_base, {}, val, n_windows=5, batch=4)
check('eval_independent_of_batch', abs(m1 - m2) < 2e-3 and abs(m1 - m5) < 2e-3, f'{m1:.6f} {m2:.6f} {m5:.6f}')
check('eval_same_windows_and_token_count', d1['starts_sha256'] == d2['starts_sha256'] == d5['starts_sha256'] and d1['tokens'] == 5 * st.SEQ == d5['tokens'])
uni = st.unigram_ce(val, val, 64, n_windows=5)
check('unigram_finite_and_below_lnV_plus', 0 < uni < np.log(64) + 0.5, f'{uni:.4f}')

# (vii) M-009 on the real model trees: grown costs more than base, dense part counts every kernel once
base_abs = jax.eval_shape(lambda r: base_model.init(r, ids_small)['params'], jax.random.PRNGKey(0))
fb_, fg_ = st.flops_report(BASE, base_abs), st.flops_report(GROWN, grown_abstract)
kernels = sum(2 * int(np.prod(v.shape)) for k, v in flatten_dict(base_abs, sep='/').items() if k.endswith('/kernel'))
check('flops_dense_matches_kernels', fb_['dense'] == kernels, f'{fb_["dense"]:.0f}')
check('flops_layers_detected', (fb_['gdn_layers'], fb_['mla_layers'], fg_['gdn_layers'], fg_['mla_layers']) == (6, 2, 12, 4))
check('flops_grown_greater_than_base', fg_['total'] > fb_['total'])

# (viii) direct-transfer baseline: S1 may train whole blocks, same set as S3 of the staged arm
gm = trainable_mask(flat_grown, 'blocks', [2, 3])
check('direct_mask_equals_staged_s3_mask', gm == mask)

# (ix) INC-005 diagnostics: localization helpers and the no-remat switch keep the same parameter tree
bad_d = np.asarray(rb['diag']).copy(); bad_d[3, 0, 3] = np.nan
first = st.diag_first_bad(bad_d)
check('diag_first_bad_orders_by_execution', first['block'] == 3 and first['row'] == 0 and first['field'] == 'rep' and st.diag_first_bad(np.asarray(rb['diag'])) is None)
poisoned = {'block_0': {'a': jnp.zeros((2, 2))}, 'block_3': {'b': jnp.array([1.0, jnp.inf, jnp.nan])}}
nb = st.nonfinite_by_block(poisoned)
check('nonfinite_counted_per_block', nb['by_block'] == {'block_0': 0, 'block_3': 2} and nb['total'] == 2 and nb['worst'][0][0] == 'block_3/b', str(nb))
st.REMAT = False
no_remat = flatten_dict(jax.eval_shape(lambda r: StudentLM(cfg=GROWN).init(jax.random.PRNGKey(0), ids_small)['params'], jax.random.PRNGKey(0)), sep='/')
st.REMAT = True
check('no_remat_same_parameter_tree', set(no_remat) == set(gflat) and all(no_remat[k].shape == gflat[k].shape for k in gflat))
healthy = st.diagnose_failure(grown_model, params_grown, {}, jnp.concatenate([batch, batch]), jnp.concatenate([batch, batch]), None)
check('diagnose_failure_healthy_model_reports_nothing', healthy['summary']['A_first'] is None and healthy['summary']['C_first'] is None
      and healthy['summary']['D_params_total'] == 0 and not any('error' in v for v in healthy.values() if isinstance(v, dict)), str(healthy['summary'])[:300])

# (x) E016 barriers: same function with every barrier on, and none inserted by default
plain = np.asarray(grown_model.apply({'params': params_grown}, probe_ids).astype(jnp.float32))
st.BARRIER = {f'{s}@*' for s in st.BARRIER_SITES}
barred = np.asarray(grown_model.apply({'params': params_grown}, probe_ids).astype(jnp.float32))
st.BARRIER = set()
check('barriers_keep_function', float(np.abs(plain - barred).max()) < 1e-3, f'{float(np.abs(plain - barred).max()):.2e}')
names = [v['name'] for v in st.probe_variants()]
check('probe_variants_unique_and_reference_first', len(names) == len(set(names)) == 18 and names[:2] == ['orig', 'orig_repeat'], str(len(names)))

# (xi) E017 controls: random copies keep the identity; the token cache and chunking are exact
import tempfile
rand = st.transplant_params(h1, gflat, plan, 8, 4, {}, copy_init='random', seed=3)
check('random_copies_differ_from_source', not np.array_equal(np.asarray(rand['block_2/layer_8/mixer/q_proj/kernel']), np.asarray(h1['block_0/layer_0/mixer/q_proj/kernel'])))
check('random_copies_zero_outputs', all(not np.any(np.asarray(rand[k])) for k in ('block_2/layer_8/mixer/o_proj/kernel', 'block_2/ffn/down_proj/kernel', 'block_3/layer_12/dar/alpha_scale')))
check('random_copies_deterministic_per_seed', np.array_equal(np.asarray(rand['block_3/ffn/gate_proj/kernel']),
      np.asarray(st.transplant_params(h1, gflat, plan, 8, 4, {}, copy_init='random', seed=3)['block_3/ffn/gate_proj/kernel']))
      and not np.array_equal(np.asarray(rand['block_3/ffn/gate_proj/kernel']),
      np.asarray(st.transplant_params(h1, gflat, plan, 8, 4, {}, copy_init='random', seed=4)['block_3/ffn/gate_proj/kernel'])))
lr = np.asarray(grown_model.apply({'params': unflatten_dict(rand, sep='/')}, probe_ids).astype(jnp.float32))
check('random_copies_identity_at_growth', float(np.abs(lr - lb_np).max()) < 1e-4 if (lb_np := np.asarray(lb)) is not None else False, f'{float(np.abs(lr - lb_np).max()):.2e}')


class FakeTok:
    calls = 0
    def encode(self, text, add_special_tokens=False):
        FakeTok.calls += 1
        return [ord(c) % 251 for c in text]


text = ('abc def' + chr(10)) * 400
reference = np.asarray([ord(c) % 251 for c in text], np.int32)
with tempfile.TemporaryDirectory() as cache:
    first = st.tokenize_cached(FakeTok(), text, cache, 'k', single_call_limit=100, chunk_chars=500)
    calls = FakeTok.calls
    second = st.tokenize_cached(FakeTok(), text, cache, 'k', single_call_limit=100, chunk_chars=500)
check('tokenize_chunked_equals_single_call', np.array_equal(first, reference) and calls > 1, f'{calls} chunks')
check('tokenize_cache_hit_skips_encoding', np.array_equal(second, reference) and FakeTok.calls == calls)

# (xii) student v3 against the teacher formulas (research/MATH_AUDIT_2026-12-03.md)
import dataclasses
check('student_rev_default_v3', st.STUDENT_REV == 'v3' and BASE.rev == 'v3' and BASE.norm_eps == 1e-5 and abs(BASE.kda_q_scale - 8 ** -0.5) < 1e-12)
v2 = dataclasses.replace(BASE, rev='v2')
check('student_rev_v2_reproduces_old_constants', v2.norm_eps == 1e-6 and v2.kda_q_scale == 1.0)


def kda_reference(p, x, H, Dh, scale):
    """KimiDeltaAttention + fla naive_recurrent_kda written independently in float64 numpy."""
    a = lambda *k: np.asarray(p['/'.join(k)], np.float64)
    B, L, _ = x.shape; sig = lambda z: 1 / (1 + np.exp(-z))

    def conv(n):
        u = x @ a(f'{n}_proj', 'kernel'); pad = np.concatenate([np.zeros((B, 3, u.shape[-1])), u], 1)
        y = sum(pad[:, j:j + L] * a(f'{n}_conv_w')[:, j] for j in range(4)) + a(f'{n}_conv_b')
        return (y / (1 + np.exp(-y)) * 1.0).reshape(B, L, H, Dh)
    q, k, v = conv('q'), conv('k'), conv('v')
    q, k = (z / np.sqrt((z * z).sum(-1, keepdims=True) + 1e-12) for z in (q, k))
    beta = sig(x @ a('write_gate', 'kernel') + a('write_gate', 'bias')).reshape(B, L, H, Dh)[..., 0]
    f = (x @ a('f_a_proj', 'kernel') @ a('f_b_proj', 'kernel')).reshape(B, L, H, Dh) + a('dt_bias').reshape(H, Dh)
    g = -5 * sig(np.exp(a('decay_a'))[None, None, :, None] * f)
    S = np.zeros((B, H, Dh, Dh)); out = np.zeros((B, L, H, Dh))      # S[b, h, key, value]
    for i in range(L):
        S = S * np.exp(g[:, i])[..., None]
        S = S + np.einsum('bhk,bhv->bhkv', beta[:, i, :, None] * k[:, i], v[:, i] - np.einsum('bhk,bhkv->bhv', k[:, i], S))
        out[:, i] = np.einsum('bhk,bhkv->bhv', q[:, i] * scale, S)
    n = out / np.sqrt((out * out).mean(-1, keepdims=True) + 1e-5) * a('o_norm', 'scale')
    rep = n.reshape(B, L, H * Dh) * sig(x @ a('out_gate', 'kernel'))
    return rep @ a('o_proj', 'kernel')


old_bf = dict(st.BF)
st.BF.update(dtype=jnp.float32, param_dtype=jnp.float32)
try:
    mcfg = dataclasses.replace(BASE, n_heads=2, d_head=4, d_model=12)
    mix = st.GDN2Mixer(cfg=mcfg)
    xr = np.random.default_rng(11).normal(size=(2, 9, 12)).astype(np.float32)
    flatp = {k: np.asarray(val, np.float32) for k, val in flatten_dict(mix.init(jax.random.PRNGKey(3), jnp.asarray(xr))['params'], sep='/').items()}
    r = np.random.default_rng(12)
    flatp = {k: (r.normal(0, 0.4, val.shape).astype(np.float32) if k != 'o_norm/scale' else np.full(val.shape, 0.7, np.float32)) for k, val in flatp.items()}
    head_gate = r.normal(0, 0.4, (12, 2)).astype(np.float32)          # teacher b_proj: one beta per head
    for n in ('erase_gate', 'write_gate'):
        flatp[f'{n}/kernel'] = np.repeat(head_gate, 4, axis=1); flatp[f'{n}/bias'] = np.zeros(8, np.float32)
    got = np.asarray(mix.apply({'params': unflatten_dict(flatp, sep='/')}, jnp.asarray(xr))[0], np.float64)
finally:
    st.BF.clear(); st.BF.update(old_bf)
want = kda_reference(flatp, xr.astype(np.float64), 2, 4, 4 ** -0.5)
err = float(np.abs(got - want).max() / np.abs(want).max())
check('v3_kda_mixer_matches_teacher_formula', err < 1e-4, f'relative max error {err:.2e}')

fake = {n: np.random.default_rng(i).normal(size=(32, 16) if 'gate_proj' in n or 'up_proj' in n else ((16, 32) if 'down_proj' in n else (16,))).astype(np.float32)
        for i, n in enumerate(st.teacher_ffn_names(7, 'v3'))}
ff = st.teacher_ffn(fake, 7, 'v3')
check('v3_ffn_takes_post_attention_norm', np.array_equal(ff['pre_ffn_norm'], fake['language_model.model.layers.7.post_attention_layernorm.weight'])
      and ff['gate_proj'].shape == (16, 32) and ff['down_proj'].shape == (32, 16))
check('v2_ffn_has_no_norm', 'pre_ffn_norm' not in st.teacher_ffn(fake, 7, 'v2') and len(st.teacher_ffn_names(7, 'v2')) == 3)
plan_t = [dict(e) for e in plan]
for e in plan_t:
    if e['role'] == 'copy': e['ffn_source'] = 7
small = {'gate_proj': ff['gate_proj'], 'up_proj': ff['up_proj'], 'down_proj': ff['down_proj'], 'pre_ffn_norm': np.full(16, 0.04, np.float32)}
nf = st.transplant_params(h1, gflat, plan_t, 8, 4, {7: small})
check('v3_copy_gets_teacher_norm', np.allclose(np.asarray(nf['block_2/pre_ffn_norm/scale'], np.float32), 0.04, atol=1e-3)
      and np.array_equal(np.asarray(nf['block_0/pre_ffn_norm/scale']), np.asarray(h1['block_0/pre_ffn_norm/scale'])))
lt = np.asarray(grown_model.apply({'params': unflatten_dict(nf, sep='/')}, probe_ids).astype(jnp.float32))
check('v3_identity_at_growth_with_teacher_norm', float(np.abs(lt - lb_np).max()) < 1e-4, f'{float(np.abs(lt - lb_np).max()):.2e}')
check('random_copy_keeps_unit_norm', np.allclose(np.asarray(st.transplant_params(h1, gflat, plan_t, 8, 4, {7: small}, copy_init='random')['block_2/pre_ffn_norm/scale'], np.float32), 1.0))

# (xiii) whole-block parity: a fake teacher with K3 tensor names and (out, in) layouts goes through the real mapping
# functions; the student block must equal the teacher sublayer formulas wired in the STUDENT topology (additive
# residual, one FFN per block). Attention residuals / per-layer FFN / routed experts are not covered (audit D1, D3, D4).
sig = lambda z: 1 / (1 + np.exp(-z))
rmsn = lambda x, w, eps: w * x / np.sqrt((x * x).mean(-1, keepdims=True) + eps)
PC = dataclasses.replace(BASE, d_model=12, num_blocks=1, n_layers=4, n_heads=2, d_head=4, q_lora_rank=10, kv_lora_rank=6,
                         qk_rope_head_dim=4, d_ff=20, mla_positions=(3,), vocab=16)


def fake_teacher(H, seed=21):
    r = np.random.default_rng(seed); d, Dh, R, P = 12, 4, 4, H * 4; T = {}
    put = lambda n, shape, s=0.35: T.__setitem__(n, r.normal(0, s, shape).astype(np.float32))
    pos = lambda n, shape: T.__setitem__(n, r.uniform(0.05, 0.4, shape).astype(np.float32))
    for L in range(4):
        p = f'language_model.model.layers.{L}'; a = p + '.self_attn.'
        pos(p + '.input_layernorm.weight', (d,))
        if L < 3:
            for n in 'qkv':
                put(a + f'{n}_proj.weight', (P, d)); put(a + f'{n}_conv1d.weight', (P, 1, 4))
            put(a + 'o_proj.weight', (d, P)); put(a + 'g_proj.weight', (P, d)); put(a + 'b_proj.weight', (H, d))
            put(a + 'f_a_proj.weight', (128, d), 0.1); put(a + 'f_b_proj.weight', (P, 128), 0.1)
            put(a + 'A_log', (H,)); put(a + 'dt_bias', (P,)); pos(a + 'o_norm.weight', (Dh,))
        else:
            put(a + 'q_a_proj.weight', (10, d)); pos(a + 'q_a_layernorm.weight', (10,)); put(a + 'q_b_proj.weight', (H * (Dh + R), 10))
            put(a + 'kv_a_proj_with_mqa.weight', (6 + R, d)); pos(a + 'kv_a_layernorm.weight', (6,))
            put(a + 'kv_b_proj.weight', (H * 2 * Dh, 6)); put(a + 'g_proj.weight', (P, d)); put(a + 'o_proj.weight', (d, P))
    p = 'language_model.model.layers.1'
    pos(p + '.post_attention_layernorm.weight', (d,))
    for n, shape in (('gate_proj', (20, d)), ('up_proj', (20, d)), ('down_proj', (d, 20))):
        put(p + f'.block_sparse_moe.shared_experts.{n}.weight', shape)
    return T


def teacher_kda(T, L, x, H, keep):
    p = f'language_model.model.layers.{L}'; W = lambda n: np.asarray(T[f'{p}.self_attn.{n}'], np.float64)
    h = rmsn(x, T[p + '.input_layernorm.weight'], 1e-5); B, S_, _ = x.shape; Dh = 4

    def conv(n):                                            # ShortConvolution: depthwise causal Conv1d, no bias, silu
        u = h @ W(f'{n}_proj.weight').T; pad = np.concatenate([np.zeros((B, 3, u.shape[-1])), u], 1)
        y = sum(pad[:, j:j + S_] * W(f'{n}_conv1d.weight')[:, 0, j] for j in range(4))
        return (y * sig(y)).reshape(B, S_, H, Dh)
    q, k, v = conv('q'), conv('k'), conv('v')
    q, k = (z / np.sqrt((z * z).sum(-1, keepdims=True) + 1e-12) for z in (q, k))
    f = (h @ W('f_a_proj.weight').T @ W('f_b_proj.weight').T).reshape(B, S_, H, Dh) + W('dt_bias').reshape(H, Dh)
    g = -5 * sig(np.exp(W('A_log'))[None, None, :, None] * f)
    beta = sig(h @ W('b_proj.weight').T)
    S = np.zeros((B, H, Dh, Dh)); o = np.zeros((B, S_, H, Dh))
    for i in range(S_):
        S = S * np.exp(g[:, i])[..., None]
        S = S + np.einsum('bhk,bhv->bhkv', beta[:, i, :, None] * k[:, i], v[:, i] - np.einsum('bhk,bhkv->bhv', k[:, i], S))
        o[:, i] = np.einsum('bhk,bhkv->bhv', q[:, i] * Dh ** -0.5, S)
    gate = sig(h @ W('g_proj.weight').T).reshape(B, S_, H, Dh)
    out = (rmsn(o, W('o_norm.weight'), 1e-5) * gate).reshape(B, S_, H * Dh)
    return out[..., :keep * Dh] @ W('o_proj.weight')[:, :keep * Dh].T


def teacher_mla(T, L, x, H, keep):
    p = f'language_model.model.layers.{L}'; W = lambda n: np.asarray(T[f'{p}.self_attn.{n}'], np.float64)
    h = rmsn(x, T[p + '.input_layernorm.weight'], 1e-5); B, S_, _ = x.shape; Dh = R = 4
    q = (rmsn(h @ W('q_a_proj.weight').T, W('q_a_layernorm.weight'), 1e-6) @ W('q_b_proj.weight').T).reshape(B, S_, H, Dh + R)
    c = h @ W('kv_a_proj_with_mqa.weight').T; kc, kr = c[..., :6], c[..., 6:]
    kv = (rmsn(kc, W('kv_a_layernorm.weight'), 1e-6) @ W('kv_b_proj.weight').T).reshape(B, S_, H, 2 * Dh)
    k = np.concatenate([kv[..., :Dh], np.repeat(kr[:, :, None, :], H, 2)], -1); v = kv[..., Dh:]     # no rotary embedding in K3 MLA
    s = np.einsum('bqhd,bkhd->bhqk', q, k) * (Dh + R) ** -0.5
    s = np.where(np.tril(np.ones((S_, S_), bool)), s, -np.inf); a = np.exp(s - s.max(-1, keepdims=True)); a /= a.sum(-1, keepdims=True)
    o = np.einsum('bhqk,bkhd->bqhd', a, v).reshape(B, S_, H * Dh) * sig(h @ W('g_proj.weight').T)
    return o[..., :keep * Dh] @ W('o_proj.weight')[:, :keep * Dh].T


def teacher_block(T, x, H, keep):
    for L in range(4):
        x = x + (teacher_mla if L == 3 else teacher_kda)(T, L, x, H, keep)
    p = 'language_model.model.layers.1'; W = lambda n: np.asarray(T[f'{p}.block_sparse_moe.shared_experts.{n}.weight'], np.float64)
    h = rmsn(x, T[p + '.post_attention_layernorm.weight'], 1e-5)
    a, u = h @ W('gate_proj').T, h @ W('up_proj').T
    return x + (4 * np.tanh(a / 4) * sig(a) * 25 * np.tanh(u / 25)) @ W('down_proj').T


def student_block(T, x, cfg):
    block = st.DARBlock(cfg=cfg, block_idx=0, layer_idx_start=0)
    hist = jnp.zeros((0,) + x.shape, jnp.float32); cs = jnp.zeros((x.shape[1], 2), jnp.float32)
    init = flatten_dict(block.init(jax.random.PRNGKey(0), jnp.asarray(x), hist, cs, cs)['params'], sep='/')
    leaves = {}
    for L in range(4):
        got = st.teacher_mla_leaves(T, L, 2, 4, 4, 6) if L == 3 else st.teacher_kda_leaves(T, L, 2, 4)
        leaves.update({f'layer_{L}/{k}': val for k, val in got.items()})
    for w, val in st.teacher_ffn(T, 1, cfg.rev).items():
        leaves['pre_ffn_norm/scale' if w == 'pre_ffn_norm' else f'ffn/{w}/kernel'] = val
    left = [k for k in init if k not in leaves and '/dar/' not in k and not k.endswith('_conv_b') and not (cfg.rev == 'v2' and k == 'pre_ffn_norm/scale')]
    assert not left and set(leaves) <= set(init), (left[:5], sorted(set(leaves) - set(init))[:5])
    for k, val in leaves.items():
        assert np.shape(val) == init[k].shape, (k, np.shape(val), init[k].shape)       # no implicit transposes or tiling
    params = {k: np.asarray(leaves.get(k, init[k]), np.float32) for k in init}
    return np.asarray(block.apply({'params': unflatten_dict(params, sep='/')}, jnp.asarray(x), hist, cs, cs)[0], np.float64)


old_bf = dict(st.BF)
st.BF.update(dtype=jnp.float32, param_dtype=jnp.float32)
try:
    xb = np.random.default_rng(31).normal(size=(2, 11, 12)).astype(np.float32)
    for H, label in ((2, 'same_heads'), (3, 'sliced_heads')):
        T = fake_teacher(H)
        want = teacher_block(T, xb.astype(np.float64), H, 2) - xb
        got = student_block(T, xb, PC) - xb
        err = float(np.abs(got - want).max() / np.abs(want).max())
        check(f'v3_block_parity_{label}', err < 2e-4, f'relative max error {err:.2e}')
    T = fake_teacher(2)
    want = teacher_block(T, xb.astype(np.float64), 2, 2) - xb
    err_v2 = float(np.abs(student_block(T, xb, dataclasses.replace(PC, rev='v2')) - xb - want).max() / np.abs(want).max())
    check('parity_test_detects_v2_differences', err_v2 > 2e-2, f'v2 relative max error {err_v2:.2e}')
finally:
    st.BF.clear(); st.BF.update(old_bf)

print(f'ALL {len(results)} STAGED-MODEL CHECKS PASS')
