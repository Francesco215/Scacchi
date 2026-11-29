"""In-graph (no Python dispatch) component breakdown of the go9_katatf BF16 training step."""
import os, time
os.environ.setdefault("XLA_PYTHON_CLIENT_PREALLOCATE", "false")
os.environ.setdefault(
    "XLA_FLAGS",
    "--xla_gpu_enable_command_buffer=+WHILE,+CONDITIONAL,+CONVOLUTION "
    "--xla_gpu_graph_min_graph_size=1 "
    "--xla_gpu_command_buffer_scheduling_mode=CONCURRENT",
)
from pathlib import Path
import jax, jax.numpy as jnp, optax
from flax import nnx
from hydra import initialize_config_dir, compose
from scacchi.types import load_config
from scacchi.envs import make_env
from scacchi.network import build_model
from scacchi.pipeline import build_optimizer
from scacchi.play import make_selfplay
from scacchi.loss import make_compute_input_for_lossfn
from scacchi import loss as L, binned

with initialize_config_dir(version_base=None, config_dir=str(Path('scacchi/configs').resolve())):
    cfg = compose(config_name='go9_katatf', overrides=['logging.wandb.enabled=false'])
config = load_config(cfg)
env = make_env(config.env.id, config.env.board_size)
model = build_model(config, num_actions=env.num_actions, observation_shape=env.observation_shape, rngs=nnx.Rngs(0))
optimizer = build_optimizer(model, config)
selfplay = make_selfplay(env, config)
compute_input = make_compute_input_for_lossfn(config)
data = jax.block_until_ready(selfplay(model, jax.random.PRNGKey(0)))
samples = jax.block_until_ready(nnx.jit(lambda d: compute_input(d))(data))
total_rows = samples.obs.shape[0] * samples.obs.shape[1]
flat = jax.tree.map(lambda x: x.reshape((total_rows, *x.shape[2:])) if isinstance(x, jax.Array) else x, samples)
mb = jax.block_until_ready(jax.tree.map(lambda x: x[:1024] if isinstance(x, jax.Array) else x, flat))

graphdef, state = nnx.split(model)
params = nnx.state(model, nnx.Param)
N = 32
idx = jnp.arange(81, dtype=jnp.int32)
s_y = (idx // 9).astype(jnp.float32) - 4.0
s_x = (idx % 9).astype(jnp.float32) - 4.0

def loss_from_output(output, data):
    logits, alpha_v, alpha_q = output.logits, output.value_probs, output.action_probs
    policy_loss_mask = L._mask_or(data.policy_loss_mask, data.value_mask)
    value_loss_mask = L._mask_or(data.value_loss_mask, data.value_mask)
    search_loss_mask = L._mask_or(data.search_loss_mask, policy_loss_mask)
    policy_loss = optax.softmax_cross_entropy(logits, data.policy_tgt.astype(logits.dtype), where=data.policy_mask)
    policy_loss = L._masked_mean(policy_loss, policy_loss_mask)
    v_loss = L._native_binned_loss(data.beta_V_target.astype(alpha_v.dtype), alpha_v, data.v_target_kind, data.v_target_outcome, data.v_target_weight)
    v_loss = L._native_masked_mean(v_loss, value_loss_mask, data.v_target_kind)
    q_raw = L._native_binned_loss(data.beta_Q_target.astype(alpha_q.dtype), alpha_q, data.q_target_kind, data.q_target_outcome, data.q_target_weight)
    q_pair_mask = data.q_supervised_pair_mask & data.policy_mask & search_loss_mask[..., None]
    q_loss = L._native_masked_mean(q_raw, q_pair_mask, data.q_target_kind)
    return policy_loss + v_loss + q_loss

def trunk(m, x):
    seq = x
    for blk in m.blocks:
        seq = blk(seq, s_x, s_y)
    return seq

def rest(m, obs, trunk_delta, mbatch):
    x_in = jnp.concatenate([obs, jnp.ones_like(obs[..., :1])], axis=-1)
    h = m.conv(x_in.astype(m.dtype))
    b = h.shape[0]
    seq = h.reshape((b, 81, 192)) + trunk_delta
    h = jax.nn.silu(m.final_norm(seq)).reshape((b, 9, 9, 192))
    logits, q_logits = m.policy_q_head(h, is_white=None)
    v_logits = m.value_head(h)
    out = binned.BinnedOutput(logits.astype(jnp.float32), binned.from_logits(v_logits), binned.from_logits(q_logits), jnp.asarray(binned.support(m.bins)))
    return loss_from_output(out, mbatch)

def loop(body, init):
    return jax.lax.fori_loop(0, N, lambda i, c: body(c), init)

@jax.jit
def t_full_grad(st, mbatch):
    def body(c):
        def f(s):
            m = nnx.merge(graphdef, s)
            return loss_from_output(m(mbatch.obs, train=True), mbatch)
        l, g = jax.value_and_grad(f)(st)
        gn = sum(jnp.sum(x.astype(jnp.float32)) for x in jax.tree.leaves(g))
        return c + l + 0.0 * gn
    return loop(body, jnp.float32(0))

@jax.jit
def t_fwd(st, mbatch):
    def body(c):
        m = nnx.merge(graphdef, st)
        o = m(mbatch.obs + (c > 1e30), train=True)
        return c + loss_from_output(o, mbatch)
    return loop(body, jnp.float32(0))

@jax.jit
def t_trunk_fb(st, x0):
    def body(c):
        def f(s, x):
            m = nnx.merge(graphdef, s)
            return jnp.sum(trunk(m, x).astype(jnp.float32)) * 1e-4
        g_s, g_x = jax.grad(f, argnums=(0, 1))(st, x0 + (c * 0).astype(x0.dtype))
        gn = sum(jnp.sum(x.astype(jnp.float32)) for x in jax.tree.leaves(g_s)) + jnp.sum(g_x.astype(jnp.float32))
        return c + 1e-9 * gn
    return loop(body, jnp.float32(0))

@jax.jit
def t_trunk_f(st, x0):
    def body(c):
        m = nnx.merge(graphdef, st)
        return c + 1e-9 * jnp.sum(trunk(m, x0 + (c * 0).astype(x0.dtype)).astype(jnp.float32))
    return loop(body, jnp.float32(0))

@jax.jit
def t_rest_fb(st, mbatch, delta):
    def body(c):
        def f(s, d):
            m = nnx.merge(graphdef, s)
            return rest(m, mbatch.obs, d, mbatch)
        l, (g_s, g_d) = jax.value_and_grad(f, argnums=(0, 1))(st, delta + (c * 0).astype(delta.dtype))
        gn = sum(jnp.sum(x.astype(jnp.float32)) for x in jax.tree.leaves(g_s)) + jnp.sum(g_d.astype(jnp.float32))
        return c + l + 0.0 * gn
    return loop(body, jnp.float32(0))

tx = optimizer.tx
opt_state0 = tx.init(params)
@jax.jit
def t_opt(p, grads):
    def body(c):
        pp, os_ = c
        upd, os2 = tx.update(grads, os_, pp)
        return (optax.apply_updates(pp, upd), os2)
    return loop(body, (p, opt_state0))

def bench(name, fn, *args):
    jax.block_until_ready(fn(*args))
    ts = []
    for _ in range(4):
        t0 = time.perf_counter(); jax.block_until_ready(fn(*args)); ts.append(time.perf_counter() - t0)
    print(f"{name:42s}: {min(ts)/N*1e3:7.3f} ms/step")
    return min(ts) / N * 1e3

x0 = jax.random.normal(jax.random.PRNGKey(3), (1024, 81, 192), jnp.bfloat16)
a = bench("model fwd+bwd + loss (value_and_grad)", t_full_grad, state, mb)
bench("model fwd + loss", t_fwd, state, mb)
b = bench("trunk (4 blocks) fwd+bwd", t_trunk_fb, state, x0)
bench("trunk (4 blocks) fwd", t_trunk_f, state, x0)
delta = jnp.zeros((1024, 81, 192), jnp.bfloat16)
c = bench("stem + final_norm + heads + loss fwd+bwd", t_rest_fb, state, mb, delta)
g = jax.grad(lambda p: sum(jnp.sum(x.astype(jnp.float32) ** 2) for x in jax.tree.leaves(p)))(params)
d = bench("optimizer (clip + Muon/NS + Adam)", t_opt, params, g)
print(f"sum trunk+rest+opt = {b + c + d:.3f} ms ; grad+opt = {a + d:.3f} ms")
