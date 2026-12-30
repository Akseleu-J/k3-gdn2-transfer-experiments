"""Staged transfer pipeline: S1 base block -> S2 growth -> S3 warmup -> S4 full.

Revision 2 (2026-11-19, after AUDIT_RESPONSE_2026-11-19): fixes C1-C6 and
M1/M3-M6/M8-M10, and adopts F1+F2:
  - growth copies use LLaMA-Pro-style zero-init output matrices (mixer o_proj,
    FFN down_proj) and DAR alpha_scale=0 instead of scalar gates: the block is
    an exact identity at growth time and its functional tangent space is
    full-rank from step one;
  - the anti-redundancy loss is centered linear CKA between PRE-PROJECTION
    contribution representations of blocks (mixer before o_proj, FFN hidden
    before down_proj), restricted to (copy, source) and (copy, copy) pairs.
The residual-stream orthogonality penalty of revision 1 is deprecated.

Model classes are a staged variant of the reviewed experiment.py (same math
plus pre-projection representation outputs); experiment.py stays untouched.

Env interface (defaults for a bounded mechanics test):
  K3_STAGED_RUN  smoke|real
  K3_S1_STEPS / K3_S3_STEPS / K3_S4_STEPS   optimizer steps per stage (S4 off at 0)
  K3_LAMBDA_ORTH (1e-2), K3_CKA_TOKENS (512)
  K3_N_BASE (8), K3_TARGET (16), K3_SEQ, K3_BATCH (0 = device count)
  K3_S1_TRAINABLE new|new_lm_head, K3_ALLOW_HIGH_CE0 1|0 (preregistered diagnostic bypass)
  K3_ARTIFACTS, K3_CACHE_DIR, K3_ENWIK8_PATH, K3_REVISION, HF_TOKEN, K3_SEED
Scope: candidate student; no teacher parity, speed or quality claims.
"""
import os, sys, time, json, math, gc, re, struct, traceback, hashlib, zlib, weakref
from pathlib import Path
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
import numpy as np
import jax, jax.numpy as jnp
from jax.sharding import Mesh, NamedSharding, PartitionSpec as P
import ml_dtypes, requests
import importlib.metadata

RUN = os.environ.get('K3_STAGED_RUN', 'smoke')
NAN_AT = int(os.environ.get('K3_TEST_NAN_AT', 0)) if RUN == 'smoke' else 0   # test hook, smoke only: poison S3 step N
S1_STEPS = int(os.environ.get('K3_S1_STEPS', 8 if RUN == 'smoke' else 300))
S3_STEPS = int(os.environ.get('K3_S3_STEPS', 8 if RUN == 'smoke' else 600))
S4_STEPS = int(os.environ.get('K3_S4_STEPS', 0))
WARMUP_STEPS = int(os.environ.get('K3_WARMUP_STEPS', 0))   # linear LR ramp at every optimizer start (0 = constant, E007-E018)
# S1 gradual unfreezing (STAGE_PROTOCOL P3): first steps of teacher norms, output projections, rest; empty = off
UNFREEZE_AT = [int(x) for x in os.environ.get('K3_UNFREEZE_AT', '').split(',') if x.strip()]
LAMBDA_ORTH = float(os.environ.get('K3_LAMBDA_ORTH', 1e-2))
CKA_TOKENS = int(os.environ.get('K3_CKA_TOKENS', 512))
N_BASE = int(os.environ.get('K3_N_BASE', 8))
TARGET = int(os.environ.get('K3_TARGET', 16))
SEQ = int(os.environ.get('K3_SEQ', 64 if RUN == 'smoke' else 128))
BATCH_REQUESTED = int(os.environ.get('K3_BATCH', 0))
SEED = int(os.environ.get('K3_SEED', 0))
S1_TRAINABLE = os.environ.get('K3_S1_TRAINABLE', 'new')  # 'new' or 'new_lm_head' (diagnostic arm A+B)
ALLOW_HIGH_CE0 = os.environ.get('K3_ALLOW_HIGH_CE0', '0') == '1'  # preregistered gate bypass
COPY_SOURCE = os.environ.get('K3_COPY_SOURCE', 'base')   # 'base': duplicate trained base blocks; 'teacher': next teacher layers (bert2BERT AKI)
EVAL_EVERY = int(os.environ.get('K3_EVAL_EVERY', 0))       # held-out CE every N steps (0 = off)
STAGE_MAX_SEC = float(os.environ.get('K3_STAGE_MAX_SEC', 0))   # graceful per-stage wall-clock budget (0 = off)
CKPT_MAX_LEAF_MB = float(os.environ.get('K3_CKPT_MAX_LEAF_MB', 0))   # skip checkpoint leaves above this size (0 = keep all)
ARM_DEADLINE_SEC = float(os.environ.get('K3_ARM_DEADLINE_SEC', 0))    # whole-process soft deadline set by the driver
HBM_DIRTY_FRAC = float(os.environ.get('K3_HBM_DIRTY_FRAC', 0.10))
PROC_T0 = time.monotonic()
assert COPY_SOURCE in ('base', 'teacher'), COPY_SOURCE
REMAT = os.environ.get('K3_REMAT', '1') == '1'            # block rematerialization (diagnostic switch, INC-005)
S3_REMAT = os.environ.get('K3_S3_REMAT', '1' if REMAT else '0') == '1'   # the grown-model step only (E020: finite without)
STEP_DIAG = os.environ.get('K3_STEP_DIAG', '0') == '1'    # also return the train step's own primal diagnostics
PROBE_MATRIX = os.environ.get('K3_PROBE_MATRIX', '0') == '1'   # E016: compile program variants on the first S3 batch, no S3 training
TRAIN_BYTES = int(os.environ.get('K3_TRAIN_BYTES', 2_000_000))   # enwik8 prefix used for training (held-out slice is fixed)
INIT = os.environ.get('K3_INIT', 'teacher')     # 'scratch': no teacher weight anywhere, every parameter trains (control)
assert INIT in ('teacher', 'scratch'), INIT
INIT_RANDOM_BLOCKS = [int(x) for x in os.environ.get('K3_INIT_RANDOM_BLOCKS', '').split(',') if x.strip()]   # control: default Flax init
COPY_INIT = os.environ.get('K3_COPY_INIT', 'base')        # 'base': duplicate trained blocks; 'random': random copies, zero outputs
assert COPY_INIT in ('base', 'random'), COPY_INIT
# Student revision (research/MATH_AUDIT_2026-12-03.md). v3 follows the teacher in three places: FFN input norm =
# post_attention_layernorm of the FFN source layer, KDA query scale head_dim^-0.5, RMS eps 1e-5. v2 = E013-E017.
STUDENT_REV = os.environ.get('K3_STUDENT_REV', 'v3')
assert STUDENT_REV in ('v2', 'v3'), STUDENT_REV
BENCH = os.environ.get('K3_BENCH', '0') == '1'            # M-008: time the training step only, no training
BENCH_STEPS = int(os.environ.get('K3_BENCH_STEPS', 20))
BENCH_CKA = os.environ.get('K3_BENCH_CKA', '0') == '1'
PROGRAM_FALLBACK = os.environ.get('K3_PROGRAM_FALLBACK', '1') == '1'   # retry a rejected step once with optimization barriers
BARRIER_SITES = ('dar', 'norm', 'mixer', 'ffn', 'block')
BARRIER = set()                                           # entries 'site@block' ('*' = every block); empty inserts nothing
ARTIFACTS = os.environ.get('K3_ARTIFACTS', 'artifacts')
os.makedirs(ARTIFACTS, exist_ok=True)
REPORT = {'run': RUN, 'revision': '2-audit-2026-11-19', 'status': 'RUNNING', 'results': [],
          'scope': 'staged transfer candidate; no teacher parity claim'}
RPT_PATH = os.path.join(ARTIFACTS, 'report.json')


def save_rpt():
    p = Path(RPT_PATH); tmp = p.with_suffix('.tmp')
    tmp.write_text(json.dumps(REPORT, indent=2, default=str), encoding='utf-8'); os.replace(tmp, p)


def chk(cat, tid, ok, detail=''):
    REPORT['results'].append(dict(cat=cat, id=tid, status='PASS' if ok else 'FAIL', detail=str(detail)))
    print(f"[{'PASS' if ok else 'FAIL'}] {cat}.{tid}: {detail}", flush=True); save_rpt()
    if not ok: raise AssertionError(f'{cat}.{tid}: {detail}')


def exception_hook(typ, value, tb):
    REPORT['status'] = 'FAILED'; REPORT['exception_type'] = typ.__name__; save_rpt()
    sys.__excepthook__(typ, value, tb)
sys.excepthook = exception_hook
sys.path.insert(0, str(Path(__file__).resolve().parent))
import staged_core
import mem_guard
from staged_core import cka_penalty, build_growth_plan, forward_flops, eval_window_starts

HIGHEST = jax.lax.Precision.HIGHEST
devices = jax.devices(); N_DEV = len(devices)
if RUN == 'real':
    if jax.default_backend() != 'tpu':
        raise RuntimeError('Staged real run requires a TPU backend; detected ' + jax.default_backend())
# INC-003: the global batch never follows the device count (data order, token budget and
# metrics must be identical on 1 and 8 devices).
BATCH = BATCH_REQUESTED if BATCH_REQUESTED > 0 else (8 if RUN == 'real' else 1)
if BATCH % N_DEV:
    raise ValueError(f'K3_BATCH={BATCH} is not divisible by the device count {N_DEV}; set a global batch that is')
EVAL_WINDOWS = int(os.environ.get('K3_EVAL_WINDOWS', 256 if RUN == 'real' else 8))
S1_TRAIN_BLOCKS = [int(x) for x in os.environ.get('K3_S1_TRAIN_BLOCKS', '').split(',') if x.strip()]
BASE_FFN_LAYERS = [int(x) for x in os.environ.get('K3_BASE_FFN_LAYERS', '1').split(',') if x.strip()]
mesh = Mesh(np.array(devices).reshape(-1), ('fsdp',))
batch_sharding = NamedSharding(mesh, P('fsdp', None) if N_DEV > 1 else P())


def fsdp_spec(shape, n_dev=N_DEV):
    if n_dev <= 1: return P()
    c = [(s, i) for i, s in enumerate(shape) if s >= n_dev and s % n_dev == 0]
    if not c: return P()
    _, i = max(c); sp = [None] * len(shape); sp[i] = 'fsdp'; return P(*sp)


def sharded_like(abstract):
    return jax.tree_util.tree_map(lambda a: NamedSharding(mesh, fsdp_spec(a.shape)), abstract)


def reshard_host(tree):
    """Explicit sharded placement for host/device trees (audit run_082324): without
    it, eager fp32 masters and Adam state for lm_head (~14 GB in arm A+B) land on
    one chip and HBM OOMs at tx.init (4.38 G single buffer)."""
    return jax.device_put(tree, jax.tree_util.tree_map(lambda v: NamedSharding(mesh, fsdp_spec(np.shape(v))), tree))


REPORT['env'] = {'python': sys.version, 'jax': jax.__version__, 'backend': jax.default_backend(),
                 'devices': [str(x) for x in devices], 'run': RUN, 'stages': {'S1': S1_STEPS, 'S3': S3_STEPS, 'S4': S4_STEPS},
                 'lambda_orth': LAMBDA_ORTH, 'cka_tokens': CKA_TOKENS, 'n_base': N_BASE, 'target': TARGET,
                 'seq': SEQ, 'batch': BATCH, 'seed': SEED, 'student_rev': STUDENT_REV, 'warmup_steps': WARMUP_STEPS,
                 'unfreeze_at': UNFREEZE_AT, 's3_remat': S3_REMAT, 'init': INIT}
REPORT['packages'] = {k: importlib.metadata.version(k) for k in ['jax', 'jaxlib', 'flax', 'optax', 'numpy', 'ml_dtypes', 'requests']}
save_rpt()
HF_TOKEN = os.environ.get('HF_TOKEN')
K3_SHA = None
# Memory guard: refuse to start on an occupied accelerator (the driver resets and retries),
# then sample allocator statistics passively for the whole process.
REPORT['hbm_start'] = mem_guard.hbm_stats(jax.local_devices())
_dirty = mem_guard.hbm_dirty(REPORT['hbm_start'], HBM_DIRTY_FRAC)
_fake = os.environ.get('K3_TEST_DIRTY_ONCE', '') if RUN == 'smoke' else ''   # test hook, smoke only
if _fake and not os.path.exists(_fake):
    Path(_fake).write_text('x'); _dirty = [0]
if _dirty:
    REPORT['status'] = 'HBM_DIRTY'; REPORT['hbm_dirty_devices'] = _dirty; save_rpt()
    print('[mem-guard] accelerator memory occupied at start on devices', _dirty, flush=True)
    sys.exit(mem_guard.HBM_DIRTY_EXIT)
mem_guard.start_hbm_monitor(jax.local_devices(), os.path.join(ARTIFACTS, 'hbm_monitor.jsonl'))

# ----------------------------- model (staged variant, rev 2) -----------------------------
# Math identical to the reviewed experiment.py; deltas: mixers/FFN additionally
# return their PRE-PROJECTION representation (for the CKA penalty), the dead
# o/sqrt(Dh) scale and unused sow diagnostics are removed.
import dataclasses
from typing import Tuple
import flax.linen as nn
BF = dict(dtype=jnp.bfloat16, param_dtype=jnp.bfloat16)


def situ(x, beta=4.0): return beta * jnp.tanh(x / beta) * jax.nn.sigmoid(x)
def situ_glu(gate, up, bg=4.0, bu=25.0): return situ(gate.astype(jnp.float32), bg) * (bu * jnp.tanh(up.astype(jnp.float32) / bu))


@dataclasses.dataclass(frozen=True)
class StudentConfig:
    d_model: int = 7168; num_blocks: int = 4; layers_per_block: int = 4; n_layers: int = 16; vocab: int = 163840
    tie_embeddings: bool = False; n_heads: int = 32; d_head: int = 128; mla_positions: Tuple[int, ...] = (3, 7, 11, 15)
    q_lora_rank: int = 1536; kv_lora_rank: int = 512; qk_rope_head_dim: int = 64; rope_theta: float = 10000.0
    d_ff: int = 6144; d_conv: int = 4; dar_latent: int = 256
    rev: str = STUDENT_REV
    @property
    def norm_eps(self): return 1e-5 if self.rev == 'v3' else 1e-6
    @property
    def kda_q_scale(self): return self.d_head ** -0.5 if self.rev == 'v3' else 1.0
    @property
    def d_attn_proj(self): return self.n_heads * self.d_head


class RoPE(nn.Module):
    dim: int; theta: float = 10000.0
    @nn.compact
    def __call__(self, L):
        half = self.dim // 2; fr = 1.0 / (self.theta ** (jnp.arange(0, half) / half)); ang = jnp.outer(jnp.arange(L), fr)
        return jnp.cos(ang), jnp.sin(ang)


class DeltaAttentionResidual(nn.Module):
    d_model: int; d_latent: int
    @nn.compact
    def __call__(self, cur, sources):
        a = self.param("alpha_scale", nn.initializers.zeros, ())
        w = self.param("w_l", nn.initializers.zeros, (self.d_model,))
        norm = nn.RMSNorm(epsilon=1e-6, param_dtype=jnp.float32, name="src_norm")
        stack = jnp.stack(sources, 0) if sources else jnp.zeros((1,) + cur.shape, cur.dtype)
        sn = norm(stack.astype(jnp.float32))
        weights = jax.nn.softmax(jnp.einsum("d,nbld->nbl", w, sn), axis=0)
        retrieved = jnp.einsum("nbl,nbld->bld", weights, stack.astype(jnp.float32))
        return (a * retrieved).astype(cur.dtype)


def _amax(t):
    return jnp.max(jnp.abs(jnp.asarray(t).astype(jnp.float32)))      # NaN-propagating


DIAG_FIELDS = ('x_in', 'dar', 'normed_in', 'rep', 'delta', 'inner', 'nonfinite_rep', 'nonfinite_delta')


def _diag_row(x, dar, nx, rep, delta, inner):
    """Per-sublayer magnitudes for localizing non-finite values (S2 diagnostics):
    inner = max|S| of the GDN state / max|scores| of MLA; FFN row has dar=inner=0."""
    nf = lambda t: jnp.sum(~jnp.isfinite(jnp.asarray(t).astype(jnp.float32))).astype(jnp.float32)
    return jnp.stack([_amax(x), _amax(dar), _amax(nx), _amax(rep), _amax(delta), jnp.asarray(inner, jnp.float32), nf(rep), nf(delta)])


class GDN2Mixer(nn.Module):
    cfg: StudentConfig
    @nn.compact
    def __call__(self, x):
        cfg = self.cfg; B, L, _ = x.shape; H, Dh, Pp = cfg.n_heads, cfg.d_head, cfg.d_attn_proj; eps = 1e-6
        def short_conv(name, u):
            w = self.param(f"{name}_conv_w", nn.initializers.normal(0.02), (u.shape[-1], cfg.d_conv))
            b = self.param(f"{name}_conv_b", nn.initializers.zeros, (u.shape[-1],))
            y = jax.lax.conv_general_dilated(u.astype(jnp.float32), w.T[:, None, :].astype(jnp.float32), window_strides=(1,),
                padding=[(cfg.d_conv - 1, 0)], feature_group_count=u.shape[-1], dimension_numbers=("NHC", "HIO", "NHC"))
            return (y + b[None, None, :]).astype(jnp.float32)
        D = lambda n, o, bias=False: nn.Dense(o, use_bias=bias, name=n, **BF)
        q = jax.nn.silu(short_conv("q", D("q_proj", Pp)(x))).reshape(B, L, H, Dh)
        k = jax.nn.silu(short_conv("k", D("k_proj", Pp)(x))).reshape(B, L, H, Dh)
        v = jax.nn.silu(short_conv("v", D("v_proj", Pp)(x))).reshape(B, L, H, Dh)
        l2n = lambda t: t * jax.lax.rsqrt(jnp.sum(t * t, -1, keepdims=True) + eps ** 2)
        q, k = l2n(q), l2n(k)
        if cfg.rev == 'v3':
            q = q * cfg.kda_q_scale                      # teacher KDA kernel: queries are scaled by head_dim^-0.5
        erase = jax.nn.sigmoid(D("erase_gate", Pp, True)(x)).reshape(B, L, H, Dh)
        write = jax.nn.sigmoid(D("write_gate", Pp, True)(x)).reshape(B, L, H, Dh)
        decay_a = self.param("decay_a", nn.initializers.zeros, (H,)).astype(jnp.float32)
        f_b = D("f_b_proj", Pp)(D("f_a_proj", 128)(x))
        dt_bias = self.param("dt_bias", nn.initializers.zeros, (Pp,))
        raw_gate = f_b.reshape(B, L, H, Dh).astype(jnp.float32) + dt_bias.reshape(H, Dh)
        log_decay = -5.0 * jax.nn.sigmoid(jnp.exp(decay_a)[None, None, :, None] * raw_gate)
        out_gate = D("out_gate", Pp)(x)
        S0 = jnp.zeros((B, H, Dh, Dh), jnp.float32)
        def step(carry, xs):
            S, smax = carry
            q_t, k_t, v_t, e_t, w_t, g_t = xs
            S = S * jnp.exp(g_t)[..., None, :]
            Sk = jnp.einsum("bhij,bhj->bhi", S, e_t * k_t)
            S = S + jnp.einsum("bhi,bhj->bhij", w_t * v_t - Sk, k_t)
            smax = jnp.maximum(smax, jnp.max(jnp.abs(S)))   # NaN-propagating state magnitude (diagnostics)
            return (S, smax), jnp.einsum("bhij,bhj->bhi", S, q_t)
        xs = jax.tree.map(lambda t: jnp.swapaxes(t.astype(jnp.float32), 1, 0), (q, k, v, erase, write, log_decay))
        (_, smax), o = jax.lax.scan(jax.checkpoint(step), (S0, jnp.zeros((), jnp.float32)), xs); o = jnp.swapaxes(o, 0, 1).reshape(B, L, Pp)
        rep = nn.RMSNorm(epsilon=1e-5, param_dtype=jnp.bfloat16, name="o_norm")(o.reshape(B, L, H, Dh)).reshape(B, L, Pp) * jax.nn.sigmoid(out_gate)
        return nn.Dense(cfg.d_model, use_bias=False, name="o_proj", **BF)(rep), rep, jnp.maximum(smax, _amax(o))


class MLAMixer(nn.Module):
    cfg: StudentConfig
    @nn.compact
    def __call__(self, x, cos, sin):
        cfg = self.cfg; B, L, _ = x.shape; H, D = cfg.n_heads, cfg.d_head; R = cfg.qk_rope_head_dim
        dense = lambda n, o: nn.Dense(o, use_bias=False, name=n, **BF)
        qa = nn.RMSNorm(epsilon=1e-6, param_dtype=jnp.bfloat16, name="q_a_layernorm")(dense("q_a_proj", cfg.q_lora_rank)(x))
        q = dense("q_b_proj", H * (D + R))(qa).reshape(B, L, H, D + R)
        kc, kr = jnp.split(dense("kv_a_proj_with_mqa", cfg.kv_lora_rank + R)(x), [cfg.kv_lora_rank], -1)
        kc = nn.RMSNorm(epsilon=1e-6, param_dtype=jnp.bfloat16, name="kv_a_layernorm")(kc)
        kv = dense("kv_b_proj", H * 2 * D)(kc).reshape(B, L, H, 2 * D)
        k, v = jnp.split(kv, 2, -1)
        k = jnp.concatenate([k, jnp.broadcast_to(kr[:, :, None, :], (B, L, H, R))], -1)
        scores = jnp.einsum("blhd,bmhd->bhlm", q.astype(jnp.float32), k.astype(jnp.float32)) / math.sqrt(D + R)
        att = jax.nn.softmax(jnp.where(jnp.tril(jnp.ones((L, L), bool))[None, None], scores, -1e30), -1)
        o = jnp.einsum("bhlm,bmhd->blhd", att, v.astype(jnp.float32)).reshape(B, L, H * D)
        rep = o * jax.nn.sigmoid(dense("g_proj", H * D)(x))
        return dense("o_proj", cfg.d_model)(rep), rep, _amax(scores)


class FFNSublayer(nn.Module):
    cfg: StudentConfig
    @nn.compact
    def __call__(self, x):
        g = nn.Dense(self.cfg.d_ff, use_bias=False, name="gate_proj", **BF)(x); u = nn.Dense(self.cfg.d_ff, use_bias=False, name="up_proj", **BF)(x)
        rep = situ_glu(g, u)
        return nn.Dense(self.cfg.d_model, use_bias=False, name="down_proj", **BF)(rep), rep


def _bar(value, site, block):
    """Optional XLA optimization barrier: the value is unchanged, only the compiler may not fuse across it."""
    if f'{site}@{block}' in BARRIER or f'{site}@*' in BARRIER:
        return jax.lax.optimization_barrier(value)
    return value


class DARLayer(nn.Module):
    """Baseline math (experiment.py): DAR is added inside the layer; returns
    (x, mixer delta, pre-projection mixer rep)."""
    cfg: StudentConfig; layer_idx: int
    @nn.compact
    def __call__(self, x, local_deltas, history, cos, sin):
        src = [history[j] for j in range(history.shape[0])] + list(local_deltas)
        dar = DeltaAttentionResidual(self.cfg.d_model, self.cfg.dar_latent, name="dar")(x, src)
        b = self.layer_idx // self.cfg.layers_per_block
        x1 = _bar(x + dar, 'dar', b)
        nx = _bar(nn.RMSNorm(epsilon=self.cfg.norm_eps, param_dtype=jnp.bfloat16, name="pre_sublayer_norm")(x1), 'norm', b)
        if self.layer_idx in self.cfg.mla_positions:
            d, mrep, inner = MLAMixer(cfg=self.cfg, name="mixer")(nx, cos, sin)
        else:
            d, mrep, inner = GDN2Mixer(cfg=self.cfg, name="mixer")(nx)
        d, mrep = _bar((d, mrep), 'mixer', b)
        diag = _diag_row(x, dar, nx, mrep, d, inner)
        return x1, d, mrep, diag


class DARBlock(nn.Module):
    cfg: StudentConfig; block_idx: int; layer_idx_start: int
    @nn.compact
    def __call__(self, x, history, cos, sin):
        ld = []; mreps = []; diags = []
        for i in range(self.cfg.layers_per_block):
            idx = self.layer_idx_start + i
            x, d, mrep, dg = DARLayer(cfg=self.cfg, layer_idx=idx, name=f"layer_{idx}")(x, ld, history, cos, sin)
            ld.append(d); mreps.append(mrep); diags.append(dg)
            x = x + d
        nh = jnp.concatenate([history, sum(ld)[None]], 0)
        nx = nn.RMSNorm(epsilon=self.cfg.norm_eps, param_dtype=jnp.bfloat16, name="pre_ffn_norm")(x)
        f, frep = _bar(FFNSublayer(cfg=self.cfg, name="ffn")(nx), 'ffn', self.block_idx)
        diags.append(_diag_row(x, jnp.zeros((), jnp.float32), nx, frep, f, jnp.zeros((), jnp.float32)))
        x = _bar(x + f, 'block', self.block_idx)
        mixer_rep = jnp.sum(jnp.stack(mreps, 0), 0)      # F_b^{mix} = sum of layer contributions
        return x, nh, mixer_rep, frep, jnp.stack(diags, 0)


class StudentLM(nn.Module):
    cfg: StudentConfig
    @nn.compact
    def __call__(self, ids, collect_blocks=False):
        B, L = ids.shape
        embed = nn.Embed(self.cfg.vocab, self.cfg.d_model, name="embed", **BF)
        x = embed(ids); cos, sin = RoPE(self.cfg.qk_rope_head_dim, self.cfg.rope_theta)(L)
        hist = jnp.zeros((0, B, L, self.cfg.d_model), dtype=x.dtype); RB = nn.remat(DARBlock) if REMAT else DARBlock; mrs = []; frs = []; dgs = []
        for bi in range(self.cfg.num_blocks):
            x, hist, mr, fr, dg = RB(cfg=self.cfg, block_idx=bi, layer_idx_start=bi * self.cfg.layers_per_block, name=f"block_{bi}")(x, hist, cos, sin)
            mrs.append(mr); frs.append(fr); dgs.append(dg)
        x = nn.RMSNorm(epsilon=self.cfg.norm_eps, param_dtype=jnp.bfloat16, name="final_norm")(x)
        logits = embed.attend(x) if self.cfg.tie_embeddings else nn.Dense(self.cfg.vocab, use_bias=False, name="lm_head", **BF)(x)
        if not collect_blocks:
            return logits
        return logits, {'mixer': jnp.stack(mrs, 0), 'ffn': jnp.stack(frs, 0), 'diag': jnp.stack(dgs, 0),
                        'final_absmax': _amax(x)}


# ----------------------------- report/optimizer helpers -----------------------------
import typing
import optax
from flax.traverse_util import flatten_dict, unflatten_dict
import jax.tree_util as jtu

NEW_PAT = re.compile(r'/dar/|/erase_gate/|/write_gate/|/dt_bias$|/pre_ffn_norm/scale$')


def trainable_mask(flat, policy, copy_blocks, extra_prefixes=()):
    out = {}
    for k in flat:
        new = bool(NEW_PAT.search(k))
        in_copy = any(k.startswith(f'block_{b}/') for b in copy_blocks)
        out[k] = new or (policy == 'all') or (policy == 'blocks' and in_copy)             or any(k.startswith(p) for p in extra_prefixes)
    return out


def merge(a, b):
    fa, fb = flatten_dict(a, sep='/'), flatten_dict(b, sep='/')
    return unflatten_dict({**fb, **fa}, sep='/')


def to_master(tr):
    """fp32 master copy of the trainable subtree: a bf16 param cannot absorb an
    Adam step of ~lr=1e-4 once |w| > ~0.03 (bf16 ulp), and norm scales (~1,
    ulp ~8e-3) would never move. Flax Dense/RMSNorm cast to the compute dtype."""
    return jax.tree.map(lambda v: jnp.asarray(v, jnp.float32) if jnp.issubdtype(jnp.asarray(v).dtype, jnp.floating) else v, tr)


BASE_LR = 1e-4


def lr_schedule(warmup):
    """Constant 1e-4, or a linear ramp 1e-4/warmup -> 1e-4 over `warmup` steps (research/STAGE_PROTOCOL.md P2, P5).
    The count lives in the optimizer state, so a fresh state (growth) starts the ramp again."""
    if warmup <= 0:
        return BASE_LR
    return optax.linear_schedule(BASE_LR / warmup, BASE_LR, max(warmup - 1, 1))     # holds BASE_LR afterwards


def make_tx(tr, warmup=None, unfreeze=None):
    """clip + AdamW with decoupled weight decay only on >=2D matrices (audit M6):
    gates, norm scales, DAR scalars and biases are never decayed.
    With `unfreeze` (first steps of the norm, output-projection and remaining groups) the teacher weights
    in `tr` are released group by group (make_unfreeze_tx)."""
    warm = WARMUP_STEPS if warmup is None else warmup
    if unfreeze:
        return make_unfreeze_tx(tr, unfreeze, warm)
    mask2d = jax.tree.map(lambda v: bool(np.ndim(v) >= 2), tr)
    return optax.chain(optax.clip_by_global_norm(1.0),
                       optax.adamw(lr_schedule(warm), weight_decay=0.01, mask=mask2d))


UNFREEZE_GROUPS = ('new', 'norm', 'out', 'rest')
NORM_PAT = re.compile(r'(pre_sublayer_norm|o_norm|q_a_layernorm|kv_a_layernorm|final_norm)/scale$')
OUT_PAT = re.compile(r'/mixer/o_proj/kernel$|/ffn/down_proj/kernel$')


def unfreeze_group(key):
    """STAGE_PROTOCOL P2/P3: own components, then teacher norms, teacher output projections, the rest."""
    if NEW_PAT.search(key): return 'new'
    if NORM_PAT.search(key): return 'norm'
    if OUT_PAT.search(key): return 'out'
    return 'rest'


class UnfreezeState(typing.NamedTuple):
    count: typing.Any
    inner: typing.Any


def make_unfreeze_tx(tr, starts, warmup):
    """One program for all phases. Before its first step a group is exactly frozen: zero gradient (so it does not
    enter the clipping norm), zero update, optimizer state untouched. From its first step it behaves like a fresh
    AdamW with its own warm-up ramp."""
    starts = [int(x) for x in starts]
    assert len(starts) == 3 and 1 < starts[0] < starts[1] < starts[2], f'unfreeze steps must be 3 increasing numbers above 1: {starts}'
    first = dict(zip(UNFREEZE_GROUPS, [1] + starts))
    group = {k: unfreeze_group(k) for k in flatten_dict(tr, sep='/')}
    present = [g for g in UNFREEZE_GROUPS if g in group.values()]
    clip = optax.clip_by_global_norm(1.0)
    inner = {g: optax.adamw(lr_schedule(warmup), weight_decay=0.01, mask=lambda p: {k: bool(np.ndim(v) >= 2) for k, v in p.items()})
             for g in present}

    def part(flat, g):
        return {k: v for k, v in flat.items() if group[k] == g}

    def init(params):
        flat = flatten_dict(params, sep='/')
        return UnfreezeState(jnp.zeros((), jnp.int32), {g: inner[g].init(part(flat, g)) for g in present})

    def update(grads, state, params):
        step = state.count + 1
        gf, pf = flatten_dict(grads, sep='/'), flatten_dict(params, sep='/')
        gf = {k: jnp.where(step >= first[group[k]], v, jnp.zeros_like(v)) for k, v in gf.items()}
        gf, _ = clip.update(gf, clip.init(gf))
        updates, new_inner = {}, {}
        for g in present:
            active = step >= first[g]
            u, s = inner[g].update(part(gf, g), state.inner[g], part(pf, g))
            updates.update({k: jnp.where(active, v, jnp.zeros_like(v)) for k, v in u.items()})
            new_inner[g] = jax.tree.map(lambda n, o: jnp.where(active, n, o), s, state.inner[g])
        return unflatten_dict(updates, sep='/'), UnfreezeState(step, new_inner)

    return optax.GradientTransformation(init, update)


def sample(ids, key, bs, seq):
    starts = jax.random.randint(key, (bs,), 0, len(ids) - seq - 1)
    return np.stack([np.asarray(ids[s:s + seq + 1]) for s in np.asarray(starts)])


def data_key(stage_tag, step):
    # stage-folded keys: S1 and S3 never see the same batch sequence (audit M4)
    return jax.random.fold_in(jax.random.PRNGKey(SEED), stage_tag * 10 ** 6 + step)


_CE_CACHE = {}


def heldout_ce(model, tr, fr, ids, n_windows=None, batch=None):
    """M-001 v2: mean held-out CE (nat/token) over fixed windows; returns (mean, detail)."""
    n_windows = n_windows or EVAL_WINDOWS; batch = batch or BATCH
    starts = eval_window_starts(len(ids), SEQ, n_windows)
    fn = _CE_CACHE.get(id(model))
    if fn is None:
        @jax.jit
        def fn(a, b, window):
            logits = model.apply({'params': merge(a, b)}, window[:, :-1])
            return optax.softmax_cross_entropy_with_integer_labels(logits.astype(jnp.float32), window[:, 1:]).mean(axis=1)
        _CE_CACHE[id(model)] = fn
    values = []
    for i in range(0, len(starts), batch):
        part = starts[i:i + batch]; real = len(part)
        part = np.concatenate([part, np.repeat(part[-1:], batch - real)])          # pad, then drop
        window = np.stack([np.asarray(ids[s:s + SEQ + 1]) for s in part])
        if batch % N_DEV == 0:
            window = jax.device_put(window, batch_sharding)
        values.extend(np.asarray(fn(tr, fr, window))[:real].tolist())
    v = np.asarray(values, np.float64)
    detail = dict(measurement='M-001.v2', windows=int(len(v)), tokens=int(len(v) * SEQ), mean=float(v.mean()),
                  se=float(v.std(ddof=1) / math.sqrt(len(v))) if len(v) > 1 else None,
                  starts_sha256=hashlib.sha256(starts.astype('<i8').tobytes()).hexdigest(),
                  ids_sha256=hashlib.sha256(np.asarray(ids, '<i4').tobytes()).hexdigest())
    return float(v.mean()), detail


def unigram_ce(train_ids, ids, vocab, n_windows=None):
    """M-002 v2: add-one unigram model fitted on train, scored on the M-001 v2 targets."""
    counts = np.bincount(train_ids, minlength=vocab).astype(np.float64) + 1.0
    starts = eval_window_starts(len(ids), SEQ, n_windows or EVAL_WINDOWS)
    targets = np.concatenate([np.asarray(ids[s + 1:s + SEQ + 1]) for s in starts])
    return float(np.mean(-np.log(counts[targets] / counts.sum())))


def flops_report(model_cfg, abstract):
    shapes = {k: tuple(v.shape) for k, v in flatten_dict(abstract, sep='/').items()}
    return forward_flops(shapes, SEQ, model_cfg.n_heads, model_cfg.d_head, model_cfg.qk_rope_head_dim)


def _num(x):
    x = float(x)
    return x if math.isfinite(x) else str(x)


def diag_rows(d):
    """[blocks, sublayers, fields] diagnostics as readable rows."""
    return [dict(block=b, sub=('ffn' if r == d.shape[1] - 1 else f'layer_{b * (d.shape[1] - 1) + r}'),
                 **{f: _num(d[b, r, i]) for i, f in enumerate(DIAG_FIELDS)})
            for b in range(d.shape[0]) for r in range(d.shape[1])]


def diag_first_bad(d):
    """First non-finite value (or non-zero non-finite counter) in execution order."""
    for b in range(d.shape[0]):
        for r in range(d.shape[1]):
            for i, f in enumerate(DIAG_FIELDS):
                v = d[b, r, i]
                if not np.isfinite(v) or (f.startswith('nonfinite') and v > 0):
                    return dict(block=b, row=r, field=f, value=str(v))
    return None


def nonfinite_by_block(tree):
    """Non-finite element counts grouped by top-level module, plus the offending leaves."""
    flat = flatten_dict(tree, sep='/')
    counts = jax.device_get(jax.jit(lambda t: {k: jnp.sum(~jnp.isfinite(v)) for k, v in t.items()})(flat))
    groups = {}
    for k, v in counts.items():
        groups[k.split('/')[0]] = groups.get(k.split('/')[0], 0) + int(v)
    bad = sorted(((int(v), k) for k, v in counts.items() if int(v) > 0), reverse=True)
    return dict(by_block=groups, total=int(sum(groups.values())), leaves_with_nonfinite=len(bad), worst=[[k, v] for v, k in bad[:8]])


def diagnose_failure(model, tr, fr, batch, probe, primal):
    """Localize a rejected step with separate programs, on the unchanged pre-step parameters:
    A forward-only on the same batch; B the train step's own primal values (K3_STEP_DIAG=1);
    C forward-only on the probe batch; D non-finite parameters; E CE-only gradient on the same batch."""
    def ce_per_sequence(a, b, x):
        logits, reps = model.apply({'params': merge(a, b)}, x[:, :-1], collect_blocks=True)
        return optax.softmax_cross_entropy_with_integer_labels(logits.astype(jnp.float32), x[:, 1:]).mean(axis=1), reps
    @jax.jit
    def forward(a, b, x):
        ce, reps = ce_per_sequence(a, b, x)
        return reps['diag'], reps['final_absmax'], ce
    out = {'batch_sha256': hashlib.sha256(np.asarray(jax.device_get(batch)).astype('<i4').tobytes()).hexdigest()}

    def part(name, fn):
        try:
            out[name] = fn()
        except Exception as exc:
            out[name] = {'error': f'{type(exc).__name__}: {exc}'[:600]}

    def run_forward(x):
        diag, final, ce = (np.asarray(v) for v in jax.device_get(forward(tr, fr, x)))
        return dict(first_nonfinite=diag_first_bad(diag), final_absmax=_num(final), per_sequence_ce=[_num(c) for c in ce], rows=diag_rows(diag))

    part('A_forward_same_batch', lambda: run_forward(batch))
    if primal is not None:
        def from_primal():
            diag, final = (np.asarray(v) for v in jax.device_get(primal))
            return dict(first_nonfinite=diag_first_bad(diag), final_absmax=_num(final), rows=diag_rows(diag))
        part('B_train_step_primal', from_primal)
    if probe is not None:
        part('C_forward_probe', lambda: run_forward(probe))
    part('D_params_nonfinite', lambda: nonfinite_by_block(merge(tr, fr)))
    part('E_ce_grad_nonfinite', lambda: nonfinite_by_block(
        jax.jit(jax.grad(lambda a, b, x: ce_per_sequence(a, b, x)[0].mean()))(tr, fr, batch)))
    pick = lambda name, key: out.get(name, {}).get(key, out.get(name, {}).get('error', 'not run'))
    out['summary'] = dict(A_first=pick('A_forward_same_batch', 'first_nonfinite'), B_first=pick('B_train_step_primal', 'first_nonfinite'),
                          C_first=pick('C_forward_probe', 'first_nonfinite'), A_sequence_ce=pick('A_forward_same_batch', 'per_sequence_ce'),
                          D_params_total=pick('D_params_nonfinite', 'total'), E_grad_by_block=pick('E_ce_grad_nonfinite', 'by_block'),
                          remat=REMAT, step_diag=STEP_DIAG)
    return out


def make_train_step(model, tx, collect_gram, stage_tag, step_diag):
    @jax.jit
    def train_step(a, op, b, batch, step):
        def loss_of(params):
            full = merge(params, b)
            logits, reps = model.apply({'params': full}, batch[:, :-1], collect_blocks=True)
            ce = optax.softmax_cross_entropy_with_integer_labels(logits.astype(jnp.float32), batch[:, 1:]).mean()
            if NAN_AT and stage_tag == 3 and not BARRIER:
                ce = ce + jnp.where(step == NAN_AT, jnp.nan, 0.0)
            primal = (reps['diag'], reps['final_absmax']) if step_diag else None
            if not collect_gram:
                return ce, (ce, None, primal)
            pen, gram = cka_penalty(reps['mixer'], LAMBDA_ORTH, PAIRS, CKA_TOKENS, stage_tag * 10 ** 6 + step)
            pen_f, gram_f = cka_penalty(reps['ffn'], LAMBDA_ORTH, PAIRS, CKA_TOKENS, stage_tag * 10 ** 6 + step)
            return ce + pen + pen_f, (ce, (gram, gram_f), primal)
        (loss, (ce, gram, primal)), grads = jax.value_and_grad(loss_of, has_aux=True)(a)
        gn = optax.global_norm(grads); ok = jnp.isfinite(loss) & jnp.isfinite(gn)
        updates, nop = tx.update(grads, op, a)
        na = optax.apply_updates(a, updates)                      # audit C3: apply, not raw deltas
        ntr = jax.tree.map(lambda new, old: jnp.where(ok, new, old), na, a)
        na = jax.tree.map(lambda new, old: jnp.where(ok, new, old), nop, op)
        return ntr, na, loss, ce, gram, gn, ok, primal
    return train_step


def probe_variants():
    every = [f'{s}@*' for s in BARRIER_SITES]
    train = lambda name, **kw: dict(name=name, kind='train', **kw)
    return ([train('orig'), train('orig_repeat'), dict(name='forward_ce', kind='forward', cka=False),
             dict(name='forward_ce_cka', kind='forward', cka=True), train('grad_ce_only', cka=False), train('barrier_all', barrier=every)]
            + [train(f'barrier_block{b}', barrier=[f'{s}@{b}' for s in BARRIER_SITES]) for b in range(4)]
            + [train(f'barrier_b3_{s}', barrier=[f'{s}@3']) for s in BARRIER_SITES]
            + [train('barrier_b2_block', barrier=['block@2']), train('step_diag', step_diag=True), train('no_remat', remat=False)]
            # E020: the same perturbations on the program the comparison arms really run (K3_STEP_DIAG=1)
            + [train('diag_barrier_all', barrier=every, step_diag=True), train('diag_no_remat', step_diag=True, remat=False),
               train('diag_grad_ce_only', step_diag=True, cka=False)])


def run_probe_matrix(model, tr, fr, tx, op, batch):
    """E016: each variant is compiled and run once on identical parameters and batch; nothing is updated."""
    global BARRIER, REMAT
    remat_default = REMAT

    def gram_report(gram):
        if gram is None:
            return None
        return {name: [i for i in range(len(g)) if not np.isfinite(np.asarray(g)[i, i])] for name, g in zip(('mixer', 'ffn'), gram)}

    def run_one(v):                       # arrays stay local, so their buffers are released on return
        if v['kind'] == 'train':
            fn = make_train_step(model, tx, v.get('cka', True), 3, v.get('step_diag', False))
            _, _, loss, ce, gram, gn, ok, _ = fn(tr, op, fr, batch, 1)
            return dict(loss=_num(loss), ce=_num(ce), grad_norm=_num(gn), finite=bool(ok), nonfinite_cka_blocks=gram_report(gram))

        @jax.jit
        def fwd(a, b, x):
            logits, reps = model.apply({'params': merge(a, b)}, x[:, :-1], collect_blocks=True)
            ce = optax.softmax_cross_entropy_with_integer_labels(logits.astype(jnp.float32), x[:, 1:]).mean()
            if not v.get('cka', False):
                return ce, ce, None
            pen, gram = cka_penalty(reps['mixer'], LAMBDA_ORTH, PAIRS, CKA_TOKENS, 3 * 10 ** 6 + 1)
            pen_f, gram_f = cka_penalty(reps['ffn'], LAMBDA_ORTH, PAIRS, CKA_TOKENS, 3 * 10 ** 6 + 1)
            return ce + pen + pen_f, ce, (gram, gram_f)
        loss, ce, gram = fwd(tr, fr, batch)
        return dict(loss=_num(loss), ce=_num(ce), finite=bool(np.isfinite(float(loss))), nonfinite_cka_blocks=gram_report(gram))

    rows = []
    for v in probe_variants():
        row = dict(name=v['name'], kind=v['kind'], barrier=v.get('barrier', []), cka=v.get('cka', True), remat=v.get('remat', remat_default))
        t0 = time.monotonic()
        jax.clear_caches(); gc.collect()
        try:
            BARRIER = set(v.get('barrier', [])); REMAT = v.get('remat', remat_default)
            row.update(run_one(v))
        except Exception as exc:
            row['error'] = f'{type(exc).__name__}: {exc}'[:400]
        finally:
            BARRIER = set(); REMAT = remat_default
        row['seconds'] = round(time.monotonic() - t0, 1)
        rows.append(row); REPORT['probe_matrix'] = rows; save_rpt()
        print('[probe]', json.dumps({k: row[k] for k in row if k != 'barrier'}), flush=True)
    jax.clear_caches(); gc.collect()
    return rows


def run_stage(tag, model, tr, fr, tx, op, steps, ids, report_key, stage_tag, collect_gram, extra=None, eval_fn=None, probe=None,
              eval_at=()):
    """Shared training loop; returns (tr, final_op, report_dict). Optional periodic
    held-out CE (eval_fn, every EVAL_EVERY steps) and a graceful wall-clock budget."""
    rep = {'steps_planned': steps}; t0 = time.monotonic(); last = {}; stopped = False
    mpath = Path(ARTIFACTS, f'{report_key}_metrics.jsonl')
    if extra: rep.update(extra)
    if steps:
        program = {'step': make_train_step(model, tx, collect_gram, stage_tag, STEP_DIAG), 'fallback': False}

        def execute(step, batch):
            nonlocal tr, op
            tr, op, lv, ce, gram, gn, ok, primal = program['step'](tr, op, fr, batch, step)
            row = {'step': step, 'loss': float(lv), 'ce': float(ce), 'grad_norm': float(gn), 'accepted': bool(ok)}
            if gram is not None:
                for name, g in (('mixer', gram[0]), ('ffn', gram[1])):
                    gm = np.asarray(g); n = gm.shape[0]
                    off = gm[~np.eye(n, dtype=bool)]
                    row[f'{name}_cka_mean'] = float(off.mean()); row[f'{name}_cka_max'] = float(off.max())
                    if step % 100 == 1 or step == steps: row[f'{name}_gram'] = gm.round(4).tolist()
            return row, primal

        initial = [weakref.ref(x) for x in jax.tree.leaves((tr, op))]
        for step in range(1, steps + 1):
            batch = jax.device_put(sample(ids, data_key(stage_tag, step), BATCH, SEQ), batch_sharding)   # audit M1
            row, primal = execute(step, batch)
            if step == 1:
                # INC-008: the step program does not donate its inputs, so the initial state stays on the devices as
                # long as anything still references it. Record it before step 2 is loaded.
                gc.collect()
                REPORT[f'state_{report_key}'] = {'initial_state_leaves': len(initial), 'initial_state_alive': sum(r() is not None for r in initial),
                                                 'hbm': mem_guard.hbm_stats(jax.local_devices())}
                save_rpt()
            if not row['accepted'] and PROGRAM_FALLBACK and not program['fallback']:
                try:                       # the rejected update left tr unchanged: these are the pre-step parameters
                    found = diagnose_failure(model, tr, fr, batch, probe, primal)
                except Exception as exc:
                    found = {'diagnostic_error': f'{type(exc).__name__}: {exc}'[:600]}
                REPORT[f'failure_{report_key}'] = found
                global BARRIER
                program['fallback'] = True; BARRIER = {f'{s}@*' for s in BARRIER_SITES}
                program['step'] = None; jax.clear_caches(); gc.collect()     # unload the rejected program first (INC-008)
                program['step'] = make_train_step(model, tx, collect_gram, stage_tag, STEP_DIAG)
                rep['program_fallback'] = {'step': step, 'program': 'optimization_barrier at every site', 'diagnostics': f'failure_{report_key}'}
                REPORT['program_fallback'] = rep['program_fallback']; save_rpt()
                print('[program fallback] rejected step', step, '-> retrying with barriers;', json.dumps(found.get('summary', found), default=str)[:1500], flush=True)
                row, primal = execute(step, batch)
            if eval_fn is not None and (step in eval_at or (EVAL_EVERY and (step % EVAL_EVERY == 0 or step == steps))):
                try:
                    row['ce_val'] = eval_fn(tr)
                    row['elapsed_sec'] = time.monotonic() - t0     # stage time, evaluations included (E024, time to target)
                except Exception as exc:                 # a curve point must not kill the arm; the end value is measured again
                    if 'RESOURCE_EXHAUSTED' not in str(exc): raise
                    row['ce_val_error'] = str(exc)[:200]
            slim = {k: v for k, v in row.items() if not k.endswith('_gram')}
            rep.setdefault('metrics', []).append(slim)
            with mpath.open('a', encoding='utf-8') as mf: mf.write(json.dumps(row) + chr(10))
            REPORT['last_step'] = slim
            if step % 10 == 0 or step == steps or 'ce_val' in row or not row['accepted']: save_rpt()
            print(f'[{tag}]', {k: (round(v, 6) if isinstance(v, float) else v) for k, v in slim.items()}, flush=True)
            if not row['accepted']:
                rep['status'] = 'FAILED_NONFINITE'; rep['failed_step'] = step; REPORT['stages'][report_key] = rep; save_rpt()
                try:                       # the rejected update left tr unchanged: these are the pre-step parameters
                    found = diagnose_failure(model, tr, fr, batch, probe, primal)
                except Exception as exc:
                    found = {'diagnostic_error': f'{type(exc).__name__}: {exc}'[:600]}
                REPORT[f'failure_{report_key}' + ('_after_fallback' if program['fallback'] else '')] = found; save_rpt()
                print('[failure diag]', json.dumps(found.get('summary', found), default=str)[:3000], flush=True)
                raise FloatingPointError(f'{tag}: nonfinite training step; update skipped')
            last = row
            over_stage = STAGE_MAX_SEC and time.monotonic() - t0 > STAGE_MAX_SEC
            over_arm = ARM_DEADLINE_SEC and time.monotonic() - PROC_T0 > ARM_DEADLINE_SEC
            if (over_stage or over_arm) and step < steps:
                stopped = True; rep['stopped_at_step'] = step
                if eval_fn is not None and 'ce_val' not in row: last['ce_val'] = eval_fn(tr)
                rep['stop_reason'] = 'arm_deadline' if over_arm else 'stage_budget'
                print(f"[{tag}] wall-clock {rep['stop_reason']} reached at step {step}; stopping stage gracefully", flush=True)
                break
    rep['status'] = 'STOPPED_TIME_BUDGET' if stopped else 'COMPLETED'; rep['elapsed_seconds'] = time.monotonic() - t0
    rep['hbm'] = mem_guard.hbm_stats(jax.local_devices())
    done = last.get('step', 0)
    rep['steps_done'] = done; rep['train_tokens'] = done * BATCH * SEQ
    per_token = REPORT.get('flops', {}).get(report_key)
    if per_token:
        rep['forward_flops_total'] = per_token * rep['train_tokens']
    if len(rep.get('metrics', [])) > 2000:   # keep report.json bounded; full trace is in *_metrics.jsonl
        m = rep['metrics']; rep['metrics'] = m[:500] + m[-1500:]; rep['metrics_truncated'] = {'kept': 2000, 'total': len(m), 'full': mpath.name}
    if last: rep['last'] = last
    REPORT['stages'][report_key] = rep; save_rpt()
    return tr, op, rep


def ffn_norm_rms(tr, fr):
    """RMS of every block's pre_ffn_norm scale (the FFN input scale; teacher values are ~0.01-0.13)."""
    flat = flatten_dict(merge(tr, fr), sep='/')
    return {k.split('/')[0]: float(np.sqrt(np.mean(np.asarray(jax.device_get(v), np.float64) ** 2)))
            for k, v in sorted(flat.items()) if k.endswith('/pre_ffn_norm/scale')}


def save_trainable(tag, tr):
    flat = {k: np.asarray(v) for k, v in flatten_dict(jax.device_get(tr), sep='/').items()}
    skipped = []
    if CKPT_MAX_LEAF_MB:
        skipped = sorted(k for k, v in flat.items() if v.nbytes > CKPT_MAX_LEAF_MB * 2 ** 20)
        flat = {k: v for k, v in flat.items() if k not in skipped}
    path = Path(ARTIFACTS, f'{tag}_trainable.npz'); temp = path.with_suffix('.tmp')
    with open(temp, 'wb') as f: np.savez(f, **flat)
    os.replace(temp, path)
    sha = hashlib.sha256(path.read_bytes()).hexdigest()
    REPORT['stages'][tag]['checkpoint'] = {'file': path.name, 'sha256': sha, 'kind': 'trainable-only', 'exact_resume': False,
                                           'skipped_large_leaves': skipped}
    save_rpt(); print(f'[checkpoint] {path.name} sha256={sha[:16]}', flush=True)


def s2_diag_report(db, dg, copy_blocks, base_logits, grown_logits, grown_logits_fp32, final_absmax):
    """Readable S2 localization: rows = sublayers (layers + 'ffn') per block."""
    nf = lambda a: int(np.sum(~np.isfinite(a)))
    summary = dict(base_first_nonfinite=diag_first_bad(db), grown_first_nonfinite=diag_first_bad(dg),
                   fp32_note='fp32 parameters only: Flax layers with dtype=bf16 still compute in bf16',
                   nonfinite_logits=dict(base=nf(base_logits), grown_bf16=nf(grown_logits), grown_fp32=nf(grown_logits_fp32)),
                   fp32_grown_vs_base_maxdiff=float(np.nanmax(np.abs(grown_logits_fp32 - base_logits))) if nf(grown_logits_fp32) == 0 else None,
                   final_absmax=dict(base=final_absmax[0], grown=final_absmax[1]),
                   max_inner_by_block_grown=[float(np.nanmax(dg[b, :, DIAG_FIELDS.index('inner')])) if np.isfinite(dg[b, :, DIAG_FIELDS.index('inner')]).all() else 'nonfinite' for b in range(dg.shape[0])],
                   copies=list(copy_blocks))
    return dict(summary=summary, fields=list(DIAG_FIELDS), base=diag_rows(db), grown=diag_rows(dg))


def teacher_ffn_names(layer, rev):
    p = f'language_model.model.layers.{layer}'
    names = [f'{p}.block_sparse_moe.shared_experts.{w}.weight' for w in ('gate_proj', 'up_proj', 'down_proj')]
    return names + ([f'{p}.post_attention_layernorm.weight'] if rev == 'v3' else [])


def teacher_ffn(tensors, layer, rev):
    """Student FFN leaves taken from one teacher layer: shared-expert matrices and, from v3, the norm that feeds them."""
    p = f'language_model.model.layers.{layer}'
    out = {w: np.asarray(tensors[f'{p}.block_sparse_moe.shared_experts.{w}.weight']).T for w in ('gate_proj', 'up_proj', 'down_proj')}
    if rev == 'v3':
        out['pre_ffn_norm'] = np.asarray(tensors[f'{p}.post_attention_layernorm.weight'])
    return out


# Teacher -> student leaf mapping. Teacher Linear weights are (out, in); student Dense kernels are (in, out) and
# every transpose is explicit. Only the first H teacher heads are kept (audit D5).
def teacher_kda_leaves(tensors, layer, H, Dh):
    p = f'language_model.model.layers.{layer}'; a = f'{p}.self_attn'; Ps = H * Dh
    T = lambda n: np.asarray(tensors[f'{a}.{n}'])
    o = {}
    for n in 'qkv':
        o[f'mixer/{n}_proj/kernel'] = T(f'{n}_proj.weight')[:Ps].T
        o[f'mixer/{n}_conv_w'] = T(f'{n}_conv1d.weight').reshape(-1, 4)[:Ps]
    o['mixer/o_proj/kernel'] = T('o_proj.weight')[:, :Ps].T
    o['mixer/out_gate/kernel'] = T('g_proj.weight')[:Ps].T
    gate = np.repeat(T('b_proj.weight')[:H], Dh, axis=0).T           # one beta per head -> every channel of the head
    o['mixer/erase_gate/kernel'] = gate; o['mixer/write_gate/kernel'] = gate
    zero = np.zeros(Ps, np.float32)
    o['mixer/erase_gate/bias'] = zero; o['mixer/write_gate/bias'] = zero
    o['mixer/f_a_proj/kernel'] = T('f_a_proj.weight').T
    o['mixer/f_b_proj/kernel'] = T('f_b_proj.weight')[:Ps].T
    o['mixer/decay_a'] = T('A_log')[:H]
    o['mixer/dt_bias'] = T('dt_bias')[:Ps]
    o['mixer/o_norm/scale'] = T('o_norm.weight')
    o['pre_sublayer_norm/scale'] = np.asarray(tensors[f'{p}.input_layernorm.weight'])
    return o


def teacher_mla_leaves(tensors, layer, H, Dh, rope_dim, kv_rank):
    p = f'language_model.model.layers.{layer}'; a = f'{p}.self_attn'; Ps = H * Dh
    T = lambda n: np.asarray(tensors[f'{a}.{n}'])
    o = {}
    o['mixer/q_a_proj/kernel'] = T('q_a_proj.weight').T
    o['mixer/q_a_layernorm/scale'] = T('q_a_layernorm.weight')
    o['mixer/q_b_proj/kernel'] = T('q_b_proj.weight')[:H * (Dh + rope_dim)].T
    o['mixer/g_proj/kernel'] = T('g_proj.weight')[:Ps].T
    o['mixer/kv_a_proj_with_mqa/kernel'] = T('kv_a_proj_with_mqa.weight').T
    o['mixer/kv_a_layernorm/scale'] = T('kv_a_layernorm.weight')
    o['mixer/kv_b_proj/kernel'] = T('kv_b_proj.weight').reshape(-1, 2 * Dh, kv_rank)[:H].reshape(2 * Ps, kv_rank).T
    o['mixer/o_proj/kernel'] = T('o_proj.weight')[:, :Ps].T
    o['pre_sublayer_norm/scale'] = np.asarray(tensors[f'{p}.input_layernorm.weight'])
    return o


def random_leaf(key, shape, dt, seed):
    """Default-style initialization for a control block (lecun-normal kernels, small conv, unit scales, zero rest)."""
    rng = np.random.default_rng([seed, zlib.crc32(key.encode())])
    if key.endswith('/kernel') and len(shape) == 2:
        return (rng.standard_normal(shape, dtype=np.float32) / np.sqrt(shape[0])).astype(dt)
    if key.endswith('_conv_w'):
        return (0.02 * rng.standard_normal(shape, dtype=np.float32)).astype(dt)
    if key.endswith('/scale'):
        return np.ones(shape, dt)
    return np.zeros(shape, dt)


def transplant_params(h1, gflat, plan, n_base, layers_per_block, copy_ffn, copy_init='base', seed=0):
    """Block-wise transplant (audit C5 fix). Base blocks copy the S1 state;
    copies duplicate their mixer_source block wholesale and zero-init the
    output matrices (mixer o_proj, FFN down_proj) and DAR alpha_scale — an
    exact identity with a full-rank functional tangent (LLaMA Pro style)."""
    nbb = n_base // layers_per_block
    out = {}; block_first = {}
    for e in plan:
        if e['block'] % layers_per_block == 0: block_first[e['block'] // layers_per_block] = e
    for key, aval in gflat.items():
        parts = key.split('/')
        if not parts[0].startswith('block_'):           # embed / final_norm / lm_head: S1 state
            if key not in h1: raise KeyError(f'non-block leaf missing from S1 params: {key}')
            out[key] = np.asarray(h1[key]); continue
        blk = int(parts[0].split('_')[1])
        shape = tuple(aval.shape); dt = np.dtype(jax.dtypes.canonicalize_dtype(aval.dtype))
        e = block_first[blk]
        if e['role'] == 'base':
            if key not in h1: raise KeyError(f'base block leaf missing from S1 params: {key}')
            out[key] = np.asarray(h1[key]); continue
        if parts[1].startswith('layer_'):
            li = int(parts[1].split('_')[1])
            src_block = e['mixer_source'] // layers_per_block
            src_key = f'block_{src_block}/layer_{src_block * layers_per_block + li % layers_per_block}/' + '/'.join(parts[2:])
            if src_key not in h1: raise KeyError(f'mixer_source leaf missing: {src_key}')
            out[key] = random_leaf(key, shape, dt, seed) if copy_init == 'random' else np.asarray(h1[src_key])
            if key.endswith('/mixer/o_proj/kernel') or key.endswith('/dar/alpha_scale'):
                out[key] = np.zeros(shape, dt)
            continue
        if key == f'block_{blk}/pre_ffn_norm/scale':
            src = None if copy_init == 'random' or e['ffn_source'] is None else copy_ffn.get(e['ffn_source'], {}).get('pre_ffn_norm')
            if src is not None and np.shape(src) != shape: raise ValueError(f'{key}: norm patch {np.shape(src)} != {shape}')
            out[key] = np.ones(shape, dt) if src is None else np.asarray(src).astype(dt); continue
        if parts[1] != 'ffn': raise KeyError(f'unexpected grown leaf: {key}')
        name = parts[2]
        if name == 'down_proj':
            out[key] = np.zeros(shape, dt); continue
        if copy_init == 'random':
            out[key] = random_leaf(key, shape, dt, seed); continue
        if e['ffn_source'] is None:                    # smoke: duplicate source FFN (pure stacking ablation)
            src_key = f'block_{e["mixer_source"] // layers_per_block}/ffn/' + '/'.join(parts[2:])
            out[key] = np.asarray(h1[src_key]); continue
        if name not in copy_ffn.get(e['ffn_source'], {}): raise KeyError(f'no teacher FFN tensor for {key}')
        a = np.asarray(copy_ffn[e['ffn_source']][name])
        if a.T.shape == shape: a = a.T
        if a.shape != shape: raise ValueError(f'{key}: FFN patch {a.shape} != {shape}')
        out[key] = a.astype(dt, copy=False)
    missing = [k for k in gflat if k not in out]
    if missing: raise KeyError(f'grown params incomplete: {missing[:8]}')
    return out


# ----------------------------- enwik8 loader (copied from reviewed experiment.py) -----------------------------
import gzip, io, zipfile as _zipfile
ENWIK8_SIZE = 100_000_000
ENWIK8_SHA1 = '57b8363b814821dc9d47aa4d41f58733519076b2'
ENWIK8_URLS = ['https://raw.githubusercontent.com/lucidrains/x-transformers/main/data/enwik8.gz',
               'https://www.mattmahoney.net/dc/enwik8.zip', 'https://mattmahoney.net/dc/enwik8.zip']


def decode_enwik8(blob, size=ENWIK8_SIZE, sha1=ENWIK8_SHA1):
    if blob.startswith(b'PK\x03\x04'):
        with _zipfile.ZipFile(io.BytesIO(blob)) as z:
            names = [n for n in z.namelist() if n.rsplit('/', 1)[-1] == 'enwik8']
            if len(names) != 1 or z.getinfo(names[0]).file_size != size: raise ValueError('ZIP has no unique enwik8 of expected size')
            raw = z.read(names[0])
    elif blob.startswith(b'\x1f\x8b'):
        with gzip.GzipFile(fileobj=io.BytesIO(blob)) as f: raw = f.read(size + 1)
    elif len(blob) == size: raw = blob
    else: raise ValueError(f'Response is neither ZIP, gzip nor expected raw file; bytes={len(blob)}, magic_hex={blob[:8].hex()}')
    if len(raw) != size or hashlib.sha1(raw).hexdigest() != sha1: raise ValueError('enwik8 size/SHA-1 mismatch')
    return raw


def load_enwik8(cache_dir, local_path='', report=None, save_report=lambda: None):
    cache = Path(cache_dir); cache.mkdir(parents=True, exist_ok=True)
    target = cache / 'enwik8'; attempts = []
    if report is not None: report['data_download_attempts'] = attempts
    raw = None; source = ''
    if local_path:
        raw = decode_enwik8(Path(local_path).read_bytes()); source = 'user file'
    elif target.is_file():
        try:
            raw = decode_enwik8(target.read_bytes()); source = 'verified local cache'
        except (ValueError, OSError, _zipfile.BadZipFile): raw = None
    if raw is None:
        for url in ENWIK8_URLS:
            record = {'source': url.split('?', 1)[0]}; attempts.append(record)
            try:
                with requests.get(url, stream=True, timeout=(30, 180), headers={'User-Agent': 'K3-transfer-dataset/4'}) as r:
                    record.update(status=r.status_code); r.raise_for_status(); body = bytearray()
                    for chunk in r.iter_content(1024 * 1024):
                        body.extend(chunk)
                        if len(body) > ENWIK8_SIZE + 1024 * 1024: raise ValueError('Dataset response exceeds download bound')
                raw = decode_enwik8(bytes(body)); source = record['source']; record['verified'] = True
                save_report(); break
            except Exception as exc:
                record.update(verified=False, error_type=type(exc).__name__); save_report(); print('[data source rejected]', record, flush=True)
        if raw is None: raise RuntimeError('No verified enwik8 source succeeded; set K3_ENWIK8_PATH.')
    temp = target.with_suffix('.tmp'); temp.write_bytes(raw); os.replace(temp, target)
    if report is not None:
        report['enwik8_identity'] = {'bytes': len(raw), 'sha1': hashlib.sha1(raw).hexdigest(), 'source': source, 'verified': True}
    save_report(); print('[data] verified enwik8', len(raw), 'bytes; source:', source, flush=True)
    return raw


def tokenize_cached(tok, text, cache_dir, key, single_call_limit=4_000_000, chunk_chars=500_000):
    """Token ids of `text`; long texts are encoded in newline-aligned chunks and cached on disk."""
    path = Path(cache_dir) / f'{key}.npy'
    if path.is_file():
        try:
            return np.load(path)
        except (OSError, ValueError):
            pass
    enc = lambda t: np.asarray(tok.encode(t, add_special_tokens=False), np.int32)
    if len(text) <= single_call_limit:
        ids = enc(text)
    else:
        parts, buf, size = [], [], 0
        for line in text.split(chr(10)):
            buf.append(line); size += len(line) + 1
            if size >= chunk_chars:
                parts.append(enc(chr(10).join(buf) + chr(10))); buf, size = [], 0
        if buf:
            parts.append(enc(chr(10).join(buf)))
        ids = np.concatenate(parts)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.stem + '.tmp.npy'); np.save(tmp, ids); os.replace(tmp, path)
    return ids


def run_bench(model, tr, fr, tx, op, ids, with_cka):
    """M-008.v1: warm per-step time of one training program (compile and first call reported separately)."""
    step_fn = make_train_step(model, tx, with_cka, 1, STEP_DIAG)
    batch = jax.device_put(sample(ids, data_key(7, 1), BATCH, SEQ), batch_sharding)

    def call():
        jax.block_until_ready(step_fn(tr, op, fr, batch, 1))      # outputs are dropped on return

    t0 = time.perf_counter(); call(); first = time.perf_counter() - t0
    for _ in range(3):
        call()
    ident = jax.jit(lambda x: x + 1); zero = jnp.zeros(()); jax.block_until_ready(ident(zero))
    floor = []
    for _ in range(100):
        t0 = time.perf_counter(); jax.block_until_ready(ident(zero)); floor.append(time.perf_counter() - t0)
    rounds = []
    for _ in range(3):
        times = []
        for _ in range(BENCH_STEPS):
            t0 = time.perf_counter(); call(); times.append(time.perf_counter() - t0)
        rounds.append(times)
    allt = np.asarray(rounds).ravel()
    q1, med, q3 = (float(v) for v in np.percentile(allt, [25, 50, 75]))
    return dict(measurement='M-008.v1', program=dict(step_diag=STEP_DIAG, cka=with_cka, remat=REMAT, barrier=sorted(BARRIER)),
                n_layers=model.cfg.n_layers, first_call_s=first, warm_median_s=med, iqr_s=[q1, q3], min_s=float(allt.min()),
                round_medians_s=[float(np.median(r)) for r in rounds], dispatch_floor_median_s=float(np.median(floor)),
                tokens_per_step=BATCH * SEQ, tokens_per_s=BATCH * SEQ / med, forward_flops_per_token=REPORT['flops']['S1_base'],
                device_kind=jax.devices()[0].device_kind, devices=len(jax.devices()), raw_times_s=[round(float(x), 6) for x in allt])


def run_pipeline():
    global PAIRS, REMAT
    REPORT['stages'] = {}

    if RUN == 'smoke':
        base_cfg = StudentConfig(d_model=16, num_blocks=N_BASE // 4, n_layers=N_BASE, vocab=64, n_heads=1, d_head=8,
                                 q_lora_rank=16, kv_lora_rank=8, d_ff=32, mla_positions=tuple(4 * b + 3 for b in range(N_BASE // 4)), dar_latent=8)
        train_ids = np.tile(np.arange(64, dtype=np.int32), 800)
        val_ids = np.tile((np.arange(64) + 17) % 64, 80)          # disjoint phase; audit M3
        REPORT['data'] = {'synthetic': True, 'note': 'smoke mechanics only (micro sizes, audit 1.4.1)'}
    else:
        base_cfg = StudentConfig(num_blocks=N_BASE // 4, n_layers=N_BASE, mla_positions=tuple(4 * b + 3 for b in range(N_BASE // 4)))
        from transformers import AutoTokenizer
        from huggingface_hub import HfApi
        K3_SHA = HfApi(token=HF_TOKEN).model_info('moonshotai/Kimi-K3', revision=os.environ.get('K3_REVISION', 'main')).sha
        REPORT['k3_sha'] = K3_SHA
        tok = AutoTokenizer.from_pretrained('moonshotai/Kimi-K3', revision=K3_SHA, token=HF_TOKEN, trust_remote_code=True)
        raw = load_enwik8(Path(os.environ.get('K3_CACHE_DIR', '/content/k3_cache')) / 'data',
                          local_path=os.environ.get('K3_ENWIK8_PATH', ''), report=REPORT, save_report=save_rpt)
        text = raw[:TRAIN_BYTES].decode('utf-8', errors='replace')           # train slice (default 2 MB = earlier convention)
        val_text = raw[95_000_000:95_200_000].decode('utf-8', errors='replace')   # disjoint held-out; audit M3
        train_ids = tokenize_cached(tok, text, Path(os.environ.get('K3_CACHE_DIR', '/content/k3_cache')) / 'tokens',
                                    f'train_{TRAIN_BYTES}_{ENWIK8_SHA1[:8]}_{K3_SHA[:12]}')
        val_ids = np.asarray(tok.encode(val_text, add_special_tokens=False), np.int32)
        REPORT['data'] = {'train_bytes': TRAIN_BYTES, 'train_tokens': len(train_ids), 'train_ids_sha256': hashlib.sha256(train_ids.astype('<i4').tobytes()).hexdigest(),
                          'val_tokens': len(val_ids), 'disjoint_slices': True, 'full_enwik8': False}
        save_rpt()

    base_model = StudentLM(cfg=base_cfg)
    ids_small = np.zeros((1, 8), np.int32)
    base_abstract = jax.eval_shape(lambda r: base_model.init(r, ids_small)['params'], jax.random.PRNGKey(0))
    rng_init = jax.random.PRNGKey(0)
    wm = None
    params_host = {}

    if RUN == 'smoke':
        params_host = jax.device_get(base_model.init(rng_init, ids_small)['params'])
        chk('S1', 'smoke_init', len(flatten_dict(params_host, sep='/')) > 0)
    else:
        # ---- teacher fetch (copied from reviewed experiment.py; provenance identical) ----
        REPO = 'moonshotai/Kimi-K3'; REV = K3_SHA
        HF_HEADERS = {'Authorization': f'Bearer {HF_TOKEN}'} if HF_TOKEN else {}
        def hf_url(path): return f'https://huggingface.co/{REPO}/resolve/{REV}/{path}'
        def http_get(url, byte_range=None, retries=4):
            h = dict(HF_HEADERS); last = None
            if byte_range: h['Range'] = f'bytes={byte_range[0]}-{byte_range[1]}'
            for a in range(retries):
                try: r = requests.get(url, headers=h, allow_redirects=True, timeout=180, stream=True)
                except requests.RequestException as e: last = e; time.sleep(2 ** a); continue
                if byte_range and r.status_code != 206:
                    r.close(); raise RuntimeError(f'Range not honored: HTTP {r.status_code}')
                if r.status_code in (200, 206):
                    data = r.content; r.close()
                    if byte_range and len(data) != byte_range[1] - byte_range[0] + 1: raise ValueError('Truncated range')
                    return data
                if r.status_code in (429, 500, 502, 503, 504): last = RuntimeError(f'HTTP {r.status_code}'); time.sleep(2 ** a); continue
                r.raise_for_status()
            raise RuntimeError(f'GET failed: {last}')
        # Geometry drift gate (audit C1 fix: defined after hf_url/http_get).
        source_config = json.loads(http_get(hf_url('config.json')))
        Path(ARTIFACTS, 'k3_config.json').write_text(json.dumps(source_config, indent=2), encoding='utf-8')
        tc = source_config['text_config']
        expected = {'hidden_size': 7168, 'num_attention_heads': 96, 'qk_nope_head_dim': 128,
                    'qk_rope_head_dim': 64, 'v_head_dim': 128, 'tie_word_embeddings': False, 'mla_use_output_gate': True}
        for k, v in expected.items(): chk('CONFIG', k, tc.get(k) == v, str(tc.get(k)))
        chk('CONFIG', 'safe_gate', tc['linear_attn_config'].get('gate_lower_bound') == -5.0)
        actual_mla = tuple(i - 1 for i in tc['linear_attn_config']['full_attn_layers'] if i <= TARGET)
        chk('CONFIG', 'layer_mapping', actual_mla == tuple(p for p in (3, 7, 11, 15) if p < TARGET), actual_mla)
        REPORT['k3_geometry'] = {'hidden_size': tc['hidden_size'], 'mla_positions': actual_mla}; save_rpt()
        NP_DTYPES = {'BF16': ml_dtypes.bfloat16, 'F16': np.float16, 'F32': np.float32, 'U8': np.uint8, 'I8': np.int8, 'I32': np.int32, 'I64': np.int64,
                     'F8_E4M3': ml_dtypes.float8_e4m3fn, 'F8_E5M2': ml_dtypes.float8_e5m2, 'F8_E8M0': getattr(ml_dtypes, 'float8_e8m0fnu', None)}
        def load_index(): return json.loads(http_get(hf_url('model.safetensors.index.json')))['weight_map']
        _hc = {}
        def read_shard_header(shard):
            if shard in _hc: return _hc[shard]
            url = hf_url(shard); (n,) = struct.unpack('<Q', http_get(url, (0, 7)))
            hd = json.loads(http_get(url, (8, 7 + n))); hd.pop('__metadata__', None); _hc[shard] = (hd, 8 + n); return _hc[shard]
        def cached_tensor_bytes(p):
            key = hashlib.sha256(json.dumps({k: p[k] for k in ['name', 'url', 'start', 'end', 'dtype', 'shape']}, sort_keys=True).encode()).hexdigest()
            root = Path(os.environ.get('K3_CACHE_DIR', '/content/k3_cache')) / 'tensor_ranges' / REV
            root.mkdir(parents=True, exist_ok=True)
            data_path = root / (key + '.bin'); meta_path = root / (key + '.json'); expected_sz = p['end'] - p['start'] + 1
            if data_path.is_file() and meta_path.is_file():
                try:
                    meta = json.loads(meta_path.read_text()); buf = data_path.read_bytes()
                    if len(buf) == expected_sz and hashlib.sha256(buf).hexdigest() == meta['sha256']: return buf
                except (OSError, ValueError, KeyError): pass
            buf = http_get(p['url'], (p['start'], p['end']))
            if len(buf) != expected_sz: raise ValueError('Tensor byte-range length mismatch')
            try:
                tmp = data_path.with_suffix('.tmp'); tmp.write_bytes(buf); os.replace(tmp, data_path)
                tmp_meta = meta_path.with_suffix('.tmp'); tmp_meta.write_text(json.dumps({'name': p['name'], 'sha256': hashlib.sha256(buf).hexdigest(), 'bytes': len(buf)})); os.replace(tmp_meta, meta_path)
            except OSError as exc: print('[tensor cache write skipped]', type(exc).__name__, flush=True)
            return buf
        def plan_fetch(names, wm):
            bs = defaultdict(list)
            for n in names: bs[wm[n]].append(n)
            plan = []
            for shard, ns in bs.items():
                hd, base = read_shard_header(shard); url = hf_url(shard)
                for n in ns:
                    i = hd[n]; s, e = i['data_offsets']
                    plan.append(dict(name=n, url=url, start=base + s, end=base + e - 1, dtype=i['dtype'], shape=i['shape']))
            return plan
        def fetch_tensors(names, wm, workers=8):
            plan = plan_fetch(names, wm); tot = sum(p['end'] - p['start'] + 1 for p in plan)
            print(f'{len(plan)} tensors, {tot / 1e9:.2f} GB', flush=True)
            def get(p): return p['name'], np.frombuffer(bytearray(cached_tensor_bytes(p)), dtype=NP_DTYPES[p['dtype']]).reshape(p['shape']).copy()
            with ThreadPoolExecutor(workers) as ex: return dict(ex.map(get, plan))
        f32 = lambda a: np.asarray(a)

        wm = load_index()
        max_teacher_layer = max(int(m.split('.')[3]) for m in wm if m.startswith('language_model.model.layers.'))
        REPORT['teacher_depth'] = max_teacher_layer + 1
        KDA_SUF = ['self_attn.q_proj.weight', 'self_attn.k_proj.weight', 'self_attn.v_proj.weight', 'self_attn.o_proj.weight', 'self_attn.g_proj.weight',
                   'self_attn.q_conv1d.weight', 'self_attn.k_conv1d.weight', 'self_attn.v_conv1d.weight', 'self_attn.b_proj.weight',
                   'self_attn.f_a_proj.weight', 'self_attn.f_b_proj.weight', 'self_attn.A_log', 'self_attn.dt_bias', 'self_attn.o_norm.weight', 'input_layernorm.weight']
        MLA_SUF = ['self_attn.q_a_proj.weight', 'self_attn.q_b_proj.weight', 'self_attn.kv_a_proj_with_mqa.weight', 'self_attn.kv_b_proj.weight',
                   'self_attn.q_a_layernorm.weight', 'self_attn.kv_a_layernorm.weight', 'self_attn.o_proj.weight', 'self_attn.g_proj.weight', 'input_layernorm.weight']
        base_ffn = BASE_FFN_LAYERS * base_cfg.num_blocks if len(BASE_FFN_LAYERS) == 1 else BASE_FFN_LAYERS
        assert len(base_ffn) == base_cfg.num_blocks, f'K3_BASE_FFN_LAYERS needs 1 or {base_cfg.num_blocks} entries'
        need = [f'language_model.model.layers.{L}.{s}' for L in range(base_cfg.n_layers) for s in (MLA_SUF if L in base_cfg.mla_positions else KDA_SUF)]
        for t in sorted(set(base_ffn)):
            need += teacher_ffn_names(t, STUDENT_REV)
        need += ['language_model.model.embed_tokens.weight', 'language_model.model.norm.weight', 'language_model.lm_head.weight']
        missing = [n for n in need if n not in wm]
        if missing: raise KeyError(f'Missing required pretrained tensors: {missing}')
        REPORT['fetch_S1'] = {'tensors': len(need)}; save_rpt()
        tensors = fetch_tensors(need, wm); print(f'[fetch] loaded {len(tensors)}', flush=True)

        def _kda(layer, H_s, Dh): return teacher_kda_leaves(tensors, layer, H_s, Dh)
        def _mla(layer, H_s, Dh): return teacher_mla_leaves(tensors, layer, H_s, Dh, base_cfg.qk_rope_head_dim, base_cfg.kv_lora_rank)

        H_s, Dh = base_cfg.n_heads, base_cfg.d_head; patch = {}
        for L in range(base_cfg.n_layers):
            for k, v in (_mla if L in base_cfg.mla_positions else _kda)(L, H_s, Dh).items():
                patch[f'block_{L // base_cfg.layers_per_block}/layer_{L}/{k}'] = v
        for bi in range(base_cfg.num_blocks):
            for w, a in teacher_ffn(tensors, base_ffn[bi], STUDENT_REV).items():
                patch[f'block_{bi}/pre_ffn_norm/scale' if w == 'pre_ffn_norm' else f'block_{bi}/ffn/{w}/kernel'] = a
        REPORT['base_ffn_layers'] = base_ffn
        patch['embed/embedding'] = tensors['language_model.model.embed_tokens.weight']
        patch['final_norm/scale'] = tensors['language_model.model.norm.weight']
        patch['lm_head/kernel'] = tensors['language_model.lm_head.weight'].T
        del tensors; gc.collect()
        init_host = jax.device_get(base_model.init(rng_init, ids_small)['params'])
        for k in [k for k in patch if k.startswith('block_') and int(k.split('/')[0].split('_')[1]) in INIT_RANDOM_BLOCKS]:
            del patch[k]
        if INIT == 'scratch': patch = {}              # every leaf keeps the default Flax initialization
        iflat = flatten_dict(init_host, sep='/'); unused = set(patch); applied = fb = random_kept = 0
        for key, val in iflat.items():
            dt = np.dtype(jax.dtypes.canonicalize_dtype(jnp.asarray(val).dtype)); shape = tuple(np.asarray(val).shape)
            if key in patch:
                a = np.asarray(patch[key])
                if a.shape != shape:
                    if a.T.shape == shape: a = a.T
                    elif a.ndim == 1 and len(shape) == 1 and shape[0] % a.shape[0] == 0: a = np.tile(a, shape[0] // a.shape[0])
                    else: raise ValueError(f'{key}: patch {a.shape} != model {shape}')
                iflat[key] = a.astype(dt, copy=False); applied += 1; unused.discard(key)
            elif INIT == 'scratch':
                random_kept += 1
            elif key.startswith('block_') and int(key.split('/')[0].split('_')[1]) in INIT_RANDOM_BLOCKS:
                random_kept += 1                          # control: keep the default Flax initialization of this block
            elif key.endswith('pre_ffn_norm/scale'):
                iflat[key] = np.ones(shape, dt); fb += 1
            elif '/dar/' in key:
                iflat[key] = (np.ones(shape, dt) if key.endswith('/scale') else np.zeros(shape, dt)); fb += 1
            elif key.endswith('_conv_b'):
                iflat[key] = np.zeros(shape, dt); fb += 1
            elif '/erase_gate/' in key or '/write_gate/' in key or key.endswith('/dt_bias'):
                iflat[key] = np.zeros(shape, dt); fb += 1
            else:
                raise KeyError(f'unexpected unpatched teacher leaf: {key}')
        if unused: raise KeyError(f'unused patch entries (ledger must close): {sorted(unused)[:8]}')
        params_host = unflatten_dict(iflat, sep='/')
        REPORT['S1_patch'] = {'applied': applied, 'new_components': fb, 'unused': 0, 'random_init_blocks': INIT_RANDOM_BLOCKS, 'random_kept_leaves': random_kept}; save_rpt()

    params_base = jax.device_put(params_host, sharded_like(base_abstract))
    pflat = flatten_dict(params_base, sep='/')
    assert all(0 <= b < base_cfg.num_blocks for b in S1_TRAIN_BLOCKS), 'K3_S1_TRAIN_BLOCKS out of range'
    if UNFREEZE_AT:
        assert S1_TRAIN_BLOCKS, 'K3_UNFREEZE_AT needs K3_S1_TRAIN_BLOCKS (the blocks whose teacher weights are released)'
        assert UNFREEZE_AT[-1] <= S1_STEPS, 'K3_UNFREEZE_AT lies beyond K3_S1_STEPS'
    if INIT == 'scratch':
        assert not S1_TRAIN_BLOCKS and not UNFREEZE_AT and TARGET == N_BASE, 'K3_INIT=scratch is a no-growth control with everything trainable'
    mask1 = trainable_mask(pflat, 'all' if INIT == 'scratch' else 'blocks' if S1_TRAIN_BLOCKS else 'new', S1_TRAIN_BLOCKS,
                           extra_prefixes=(('lm_head/',) if S1_TRAINABLE == 'new_lm_head' else ()) + (('final_norm/',) if UNFREEZE_AT else ()))
    if UNFREEZE_AT:
        assert S1_TRAINABLE == 'new', 'K3_UNFREEZE_AT keeps embeddings and lm_head frozen'
        counts = {g: 0 for g in UNFREEZE_GROUPS}
        for k in pflat:
            if mask1[k]: counts[unfreeze_group(k)] += int(np.prod(pflat[k].shape))
        REPORT['unfreeze'] = {'blocks': S1_TRAIN_BLOCKS, 'first_step': dict(zip(UNFREEZE_GROUPS, [1] + UNFREEZE_AT)),
                              'parameters': counts, 'ramp_steps': WARMUP_STEPS, 'frozen': ['embed', 'lm_head']}
    REPORT['flops'] = {'measurement': 'M-009.v1', 'S1_base': flops_report(base_cfg, base_abstract)['total']}
    tr1 = reshard_host(to_master(unflatten_dict({k: pflat[k] for k in pflat if mask1[k]}, sep='/')))
    fr1 = reshard_host(unflatten_dict({k: pflat[k] for k in pflat if not mask1[k]}, sep='/'))
    del params_base, pflat, params_host
    gc.collect()
    tx1 = make_tx(tr1, unfreeze=UNFREEZE_AT); op1 = tx1.init(tr1)
    if BENCH:
        if BENCH_CKA:
            assert N_BASE >= 16, 'K3_BENCH_CKA needs the 16-layer configuration'
            PAIRS = [(2, 0), (2, 3), (3, 1)]
        REPORT['bench'] = run_bench(base_model, tr1, fr1, tx1, op1, train_ids, BENCH_CKA)
        REPORT['stages']['S1_base'] = {'status': 'SKIPPED_BENCH'}; REPORT['stages']['S3_warmup'] = {'status': 'SKIPPED_BENCH'}
        REPORT['status'] = 'COMPLETED'; save_rpt()
        print('[bench]', json.dumps({k: v for k, v in REPORT['bench'].items() if k != 'raw_times_s'}), flush=True)
        return

    def eval_ce(model, tr, fr, ids):
        value, detail = heldout_ce(model, tr, fr, ids)
        REPORT['eval_last'] = detail
        return value

    ce0 = eval_ce(base_model, tr1, fr1, val_ids)
    REPORT['ffn_norm_rms'] = {'init': ffn_norm_rms(tr1, fr1)}
    uni_ce = unigram_ce(train_ids, val_ids, base_cfg.vocab)
    threshold = min(math.log(base_cfg.vocab), uni_ce)
    REPORT['S1_reference'] = {'ce0_val': ce0, 'ce0_detail': REPORT['eval_last'], 'unigram_ce_val': uni_ce, 'stop_threshold': threshold,
                              's1_trainable': S1_TRAINABLE, 's1_train_blocks': S1_TRAIN_BLOCKS, 'global_batch': BATCH,
                              'gate_bypassed': False}; save_rpt()
    chk('S1', 'finite_ce0', np.isfinite(ce0), ce0)
    if RUN == 'real' and ce0 >= threshold:
        if not ALLOW_HIGH_CE0:
            raise RuntimeError(f'S1 CE(0) {ce0:.3f} >= threshold {threshold:.3f} (ln vocab or unigram); staged run stopped (heuristic)')
        REPORT['S1_reference']['gate_bypassed'] = True
        REPORT['S1_reference']['gate_bypass_note'] = 'preregistered diagnostic arm A+B (AUDIT_RUNS_2026-11-21); no quality claim from this run'
        save_rpt(); print('[gate] CE(0) stop bypassed by preregistered diagnostic flag; no quality claim', flush=True)
    tr1, op1, rep1 = run_stage('S1', base_model, tr1, fr1, tx1, op1, S1_STEPS, train_ids, 'S1_base', 1, collect_gram=False,
                               extra={'ce0_val': ce0}, eval_fn=lambda t: eval_ce(base_model, t, fr1, val_ids),
                               eval_at=[x - 1 for x in UNFREEZE_AT])   # held-out CE just before each group is released
    if S1_STEPS: save_trainable('S1_base', tr1)
    chk('S1', 'completed', rep1['status'] in ('COMPLETED', 'STOPPED_TIME_BUDGET'), f"{rep1['status']} ce={rep1.get('last', {}).get('ce')}")
    REPORT['ffn_norm_rms']['after_S1'] = ffn_norm_rms(tr1, fr1)
    REPORT['stages']['S1_base']['ce_val_end'] = eval_ce(base_model, tr1, fr1, val_ids); save_rpt()

    if TARGET == N_BASE:   # compute-matched control arm: no growth, S1 only
        for k in ('S3_warmup', 'S4_full'):
            REPORT['stages'][k] = {'status': 'SKIPPED_CONTROL', 'note': 'K3_TARGET == K3_N_BASE: no-growth control arm'}
        REPORT['status'] = 'COMPLETED'; save_rpt()
        print(json.dumps({'status': 'COMPLETED', 'control_no_growth': True, 'ce_val_end': REPORT['stages']['S1_base']['ce_val_end']}), flush=True)
        return

    # ----------------------------- S2: growth -----------------------------
    if RUN == 'real':
        ffn_key_pat = 'block_sparse_moe.shared_experts.gate_proj.weight'
        candidates = [t for t in range(3, max_teacher_layer - 1) if all(
            f'language_model.model.layers.{t}.block_sparse_moe.shared_experts.{w}.weight' in wm for w in ('gate_proj', 'up_proj', 'down_proj'))]
        plan = build_growth_plan(N_BASE, TARGET, candidates, strategy='depth_proportional')
        for entry in plan:
            if entry['role'] == 'base': entry['ffn_source'] = base_ffn[entry['block'] // 4]   # report what S1 actually loaded
    else:
        plan = build_growth_plan(N_BASE, TARGET, list(range(N_BASE, TARGET)), strategy='spread')
        for entry in plan:
            if entry['role'] == 'copy': entry['ffn_source'] = None   # no teacher: duplicate base FFN
    REPORT['growth_plan'] = plan; save_rpt()
    copy_pairs_src = [(e['block'] // 4, e['mixer_source'] // 4) for e in plan if e['role'] == 'copy' and e['block'] % 4 == 0]
    copy_block_ids = sorted({b for b, _ in copy_pairs_src})
    pair_set = set()
    for c, s in copy_pairs_src:
        pair_set.add((c, s))
    if len(copy_block_ids) > 1: pair_set.add(tuple(copy_block_ids[:2]))
    PAIRS = sorted(pair_set)
    REPORT['penalty_pairs'] = PAIRS; save_rpt()

    grown_cfg = StudentConfig(d_model=base_cfg.d_model, num_blocks=TARGET // 4, layers_per_block=base_cfg.layers_per_block,
                              n_layers=TARGET, vocab=base_cfg.vocab, tie_embeddings=base_cfg.tie_embeddings, n_heads=base_cfg.n_heads,
                              d_head=base_cfg.d_head, mla_positions=tuple(4 * b + 3 for b in range(TARGET // 4)),
                              q_lora_rank=base_cfg.q_lora_rank, kv_lora_rank=base_cfg.kv_lora_rank,
                              qk_rope_head_dim=base_cfg.qk_rope_head_dim, d_ff=base_cfg.d_ff, dar_latent=base_cfg.dar_latent)
    grown_model = StudentLM(cfg=grown_cfg)
    grown_abstract = jax.eval_shape(lambda r: grown_model.init(r, ids_small)['params'], jax.random.PRNGKey(0))
    grown_flops = flops_report(grown_cfg, grown_abstract)['total']
    REPORT['flops'].update(S3_warmup=grown_flops, S4_full=grown_flops)
    gflat = flatten_dict(jax.device_get(grown_abstract), sep='/')
    h1 = flatten_dict(jax.device_get(merge(tr1, fr1)), sep='/')   # S1-TRAINED state (not the pre-S1 init)

    copy_ffn = {}
    if RUN == 'real':
        ffn_layers = sorted({e['ffn_source'] for e in plan if e['role'] == 'copy' and e['ffn_source'] is not None})
        need2 = []
        for t in ffn_layers:
            need2 += teacher_ffn_names(t, STUDENT_REV)
        missing2 = [n for n in need2 if n not in wm]
        if missing2: raise KeyError(f'Missing copy FFN tensors: {missing2}')
        t2 = fetch_tensors(need2, wm)
        for t in ffn_layers:
            copy_ffn[t] = teacher_ffn(t2, t, STUDENT_REV)
        del t2; gc.collect()

    new_flat = transplant_params(h1, gflat, plan, N_BASE, base_cfg.layers_per_block, copy_ffn, copy_init=COPY_INIT, seed=SEED)
    REPORT['copy_source'] = COPY_SOURCE; REPORT['copy_init'] = COPY_INIT
    if COPY_SOURCE == 'teacher' and RUN == 'real':
        # bert2BERT-AKI arm: copy blocks take the mixers of the NEXT teacher layers
        # (N_BASE..TARGET-1) instead of duplicating base blocks; DAR/norm scales still
        # come from the S1 source block, outputs (o_proj, down_proj, DAR scale) stay 0.
        aki_layers = list(range(N_BASE, TARGET))
        need3 = [f'language_model.model.layers.{L}.{s}' for L in aki_layers for s in (MLA_SUF if L in grown_cfg.mla_positions else KDA_SUF)]
        miss3 = [n for n in need3 if n not in wm]
        if miss3: raise KeyError(f'Missing AKI teacher tensors: {miss3[:4]}')
        tensors = fetch_tensors(need3, wm)
        replaced = 0
        for L in aki_layers:
            for k, v in (_mla if L in grown_cfg.mla_positions else _kda)(L, H_s, Dh).items():
                key = f'block_{L // base_cfg.layers_per_block}/layer_{L}/{k}'
                if key.endswith('/mixer/o_proj/kernel'): continue          # stays exactly zero (identity at growth)
                if key not in new_flat: raise KeyError(f'AKI leaf not in grown tree: {key}')
                tgt = new_flat[key]; a = np.asarray(v)
                if a.shape != tgt.shape:
                    if a.T.shape == tgt.shape: a = a.T
                    elif a.ndim == 1 and tgt.ndim == 1 and tgt.shape[0] % a.shape[0] == 0: a = np.tile(a, tgt.shape[0] // a.shape[0])
                    else: raise ValueError(f'{key}: AKI patch {a.shape} != {tgt.shape}')
                new_flat[key] = a.astype(tgt.dtype, copy=False); replaced += 1
        del tensors; gc.collect()
        REPORT['S2_aki'] = {'teacher_layers': aki_layers, 'replaced_leaves': replaced}; save_rpt()
    elif COPY_SOURCE == 'teacher':
        REPORT['S2_aki'] = {'note': 'smoke: no teacher; COPY_SOURCE=teacher falls back to base duplication'}
    params_grown = jax.device_put(unflatten_dict(new_flat, sep='/'), sharded_like(grown_abstract))
    REPORT['S2_transplant'] = {'leaves': len(new_flat), 'copies': copy_block_ids,
                               'zero_init': ['mixer/o_proj', 'ffn/down_proj', 'dar/alpha_scale (copies)']}; save_rpt()

    # function-preservation gate (audit M7): tolerance + KL; bitwise is informational
    @jax.jit
    def _logits_base(a, b, batch): return base_model.apply({'params': merge(a, b)}, batch)
    @jax.jit
    def _logits_grown(a, b, batch): return grown_model.apply({'params': merge(a, b)}, batch)
    probe = jax.device_put(sample(val_ids, data_key(2, 0), BATCH, SEQ), batch_sharding)
    lb = _logits_base(tr1, fr1, probe).astype(jnp.float32)
    lg = _logits_grown(params_grown, {}, probe).astype(jnp.float32)
    maxdiff = float(np.abs(np.asarray(lb) - np.asarray(lg)).max())
    pb = jax.nn.log_softmax(np.asarray(lb), axis=-1); pg = jax.nn.log_softmax(np.asarray(lg), axis=-1)
    kl = float(np.mean(np.sum(np.exp(pb) * (pb - pg), axis=-1)))
    bitwise = bool(np.array_equal(np.asarray(lb), np.asarray(lg)))
    # Exactness is structural: every copy output path is multiplied by an exactly-zero
    # leaf, so the grown function equals the base function in exact arithmetic (eager
    # base-vs-grown diff is 0.0 in local diagnostics). Two separately compiled bf16
    # programs differ by a few bf16 ulps of the logits (local: same model eager vs jit
    # 4.1e-2 > base-vs-grown 1.6e-2), so the numeric gate is ulp-relative.
    zero_leaves = [k for k in new_flat if any(k.startswith(f'block_{b}/') for b in copy_block_ids)
                   and (k.endswith('/mixer/o_proj/kernel') or k.endswith('/ffn/down_proj/kernel') or k.endswith('/dar/alpha_scale'))]
    chk('S2', 'copy_outputs_exactly_zero', len(zero_leaves) > 0 and all(not np.any(np.asarray(new_flat[k])) for k in zero_leaves),
        f'{len(zero_leaves)} zero-init leaves')
    # Localization diagnostics (run 2026-11-26 failed here with NaN grown logits): per
    # block/sublayer magnitudes for base and grown, first non-finite site, and a fp32
    # re-run of the grown forward (separates bf16 overflow from genuine instability).
    @jax.jit
    def _diag_base(a, b, batch): return base_model.apply({'params': merge(a, b)}, batch, collect_blocks=True)[1]
    @jax.jit
    def _diag_grown(a, b, batch): return grown_model.apply({'params': merge(a, b)}, batch, collect_blocks=True)[1]
    db = jax.device_get(_diag_base(tr1, fr1, probe)); dg = jax.device_get(_diag_grown(params_grown, {}, probe))
    g32 = jax.tree.map(lambda v: v.astype(jnp.float32) if jnp.issubdtype(v.dtype, jnp.floating) else v, params_grown)
    lg32 = np.asarray(_logits_grown(g32, {}, probe).astype(jnp.float32)); del g32
    REPORT['S2_diag'] = s2_diag_report(np.asarray(db['diag']), np.asarray(dg['diag']), copy_block_ids,
                                       base_logits=np.asarray(lb), grown_logits=np.asarray(lg), grown_logits_fp32=lg32,
                                       final_absmax=(float(db['final_absmax']), float(dg['final_absmax'])))
    save_rpt(); print('[S2 diag]', json.dumps(REPORT['S2_diag']['summary']), flush=True)
    lmax = float(np.nanmax(np.abs(np.asarray(lb)))) if np.isfinite(np.asarray(lb)).any() else 1.0
    tol = 4.0 * 2.0 ** (math.floor(math.log2(max(lmax, 1e-30))) - 7)   # 4 bf16 ulps at max|logit|
    chk('S2', 'function_preservation_numeric', maxdiff <= tol and kl <= 1e-4,
        f'max_abs_diff={maxdiff:.2e} tol={tol:.2e} kl={kl:.2e} bitwise={bitwise}')
    REPORT['S2_growth'] = {'max_abs_diff': maxdiff, 'tol_4ulp_bf16': tol, 'kl': kl, 'bitwise': bitwise, 'penalty_pairs': PAIRS}; save_rpt()

    # INC-008: nothing of the base stage may stay on the devices during S3 (E019: its optimizer state filled the HBM
    # and the fallback step program could not be loaded). Compiled S1/S2 programs are released too.
    base_state = [weakref.ref(x) for x in jax.tree.leaves((tr1, op1, fr1))]
    del tr1, op1, fr1, tx1, lb, lg, pb, pg                 # pb: a full logit table on one device
    jax.clear_caches(); gc.collect()
    REPORT['S3_memory'] = {'base_state_leaves': len(base_state), 'base_state_alive': sum(r() is not None for r in base_state),
                           'live_array_bytes': sum(x.nbytes for x in jax.live_arrays()), 'hbm': mem_guard.hbm_stats(jax.local_devices())}
    save_rpt()

    # ----------------------------- S3: warmup with CKA penalty on contributions -----------------------------
    pg = flatten_dict(params_grown, sep='/')
    mask3 = trainable_mask(pg, 'blocks', copy_block_ids)
    tr3 = reshard_host(to_master(unflatten_dict({k: pg[k] for k in pg if mask3[k]}, sep='/')))
    fr3 = reshard_host(unflatten_dict({k: pg[k] for k in pg if not mask3[k]}, sep='/'))
    del params_grown, pg, new_flat
    gc.collect()
    tx3 = make_tx(tr3); op3 = tx3.init(tr3)
    if PROBE_MATRIX:
        first = jax.device_put(sample(train_ids, data_key(3, 1), BATCH, SEQ), batch_sharding)
        REPORT['probe_batch_sha256'] = hashlib.sha256(np.asarray(jax.device_get(first)).astype('<i4').tobytes()).hexdigest()
        run_probe_matrix(grown_model, tr3, fr3, tx3, op3, first)
        REPORT['stages']['S3_warmup'] = {'status': 'SKIPPED_PROBE_MATRIX'}; REPORT['stages']['S4_full'] = {'status': 'SKIPPED_PROBE_MATRIX'}
        REPORT['status'] = 'COMPLETED'; save_rpt()
        return
    base_remat, REMAT = REMAT, S3_REMAT                 # read when the S3 step program is traced
    s3_state = [tr3, op3]; del tr3, op3               # no reference to the initial state may stay in this frame
    tr3, op3, rep3 = run_stage('S3', grown_model, s3_state.pop(0), fr3, tx3, s3_state.pop(0), S3_STEPS, train_ids, 'S3_warmup', 3, collect_gram=True,
                               eval_fn=lambda t: eval_ce(grown_model, t, fr3, val_ids), probe=probe)
    REMAT = base_remat
    REPORT['stages']['S3_warmup']['remat'] = S3_REMAT
    jax.clear_caches(); gc.collect()                    # unload the step program before the final evaluation
    if S3_STEPS: save_trainable('S3_warmup', tr3)
    zg = flatten_dict(jax.device_get(merge(tr3, fr3)), sep='/')
    zero_norms = {k: float(np.linalg.norm(np.asarray(v))) for k, v in zg.items()
                  if any(k.startswith(f'block_{b}/') and (k.endswith('/mixer/o_proj/kernel') or k.endswith('/ffn/down_proj/kernel')) for b in copy_block_ids)}
    REPORT['stages']['S3_warmup']['copy_output_norms'] = zero_norms   # audit C6 fix
    REPORT['stages']['S3_warmup']['ce_val_end'] = eval_ce(grown_model, tr3, fr3, val_ids); save_rpt()

    # ----------------------------- S4: optional full training -----------------------------
    if S4_STEPS:
        tr4, op4, rep4 = run_stage('S4', grown_model, tr3, fr3, tx3, op3, S4_STEPS, train_ids, 'S4_full', 4, collect_gram=True, probe=probe)
        save_trainable('S4_full', tr4)
    else:
        REPORT['stages']['S4_full'] = {'status': 'SKIPPED', 'steps_planned': 0,
                                       'note': 'full training on the real dataset is a separate authorized run (STAGED_DESIGN.md S4)'}
    save_rpt()
    REPORT['status'] = 'COMPLETED'; save_rpt()
    print(json.dumps({'status': REPORT['status'], 'stages': {k: v.get('status') for k, v in REPORT['stages'].items()}}, indent=1), flush=True)


if __name__ == '__main__':
    run_pipeline()
