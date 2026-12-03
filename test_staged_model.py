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

print(f'ALL {len(results)} STAGED-MODEL CHECKS PASS')
