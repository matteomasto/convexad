# =============================================================================
# OPTIMIZATION
# =============================================================================
import time
from functools import partial
from typing import Any, NamedTuple, Optional

import numpy as np

import jax
import jax.numpy as jnp
from jax import lax
import optax

from .losses import compute_Icalc, _center_pad, total_loss
from .model import (init_model, init_params_only, make_coords_for, loss_fn,
                    forward, _amplitude_from)
from .support import make_coords, reseed_planes, tighten, to_unit
from .borrow import make_borrower, KIND_NAMES
from .support_freeform import init_freeform_support_params, invert_support_to_logit
from .support_fixed import prepare_fixed_support


def init_population(key, n_restarts, grid_shape, N=64, size_factor=4.0,
                    phase_type="grid", phase_kwargs=None,
                    support_type="single", support_kwargs=None):
    """Vmapped init of `n_restarts` independent instances.

    Returns
    -------
    params0 : pytree with a leading (n_restarts, ...) axis on every leaf.
    model_static : dict, NOT batched (identical across restarts; computed once
        outside vmap because it contains plain Python strings).
    """
    keys = jax.random.split(key, n_restarts)

    # size_factor sets the initial support radius R = min(grid) / size_factor.
    #   scalar        -> the same for every restart (default behaviour)
    #   (lo, hi)      -> log-spaced from lo to hi across the restarts
    #   array (n,)    -> one value per restart
    sf = jnp.asarray(size_factor, jnp.float32)
    if sf.ndim == 0:
        sfs = jnp.full((n_restarts,), sf)
    elif sf.shape == (2,) and n_restarts != 2:
        sfs = jnp.exp(jnp.linspace(jnp.log(sf[0]), jnp.log(sf[1]), n_restarts))
    elif sf.shape == (n_restarts,):
        sfs = sf
    else:
        raise ValueError(
            "size_factor must be a scalar, a (lo, hi) pair, or an array with one "
            f"value per restart ({n_restarts}); got shape {sf.shape}.")

    _, model_static = init_model(
        keys[0], grid_shape, N=N, size_factor=sfs[0],
        phase_type=phase_type, phase_kwargs=phase_kwargs,
        support_type=support_type, support_kwargs=support_kwargs,
    )
    init_one = partial(
        init_params_only, grid_shape=grid_shape, N=N,
        phase_type=phase_type, phase_kwargs=phase_kwargs,
        support_type=support_type, support_kwargs=support_kwargs,
    )
    params0 = jax.vmap(lambda k, s: init_one(k, size_factor=s))(keys, sfs)
    return params0, model_static


def _jvp_via_vjp(f_vjp, y_like, v):
    """J @ v via reverse-mode-only 'vjp of vjp'. Needed because
    halfspace_support only has a custom_vjp -- native jax.jvp/jax.linearize
    raise on it. NOTE: re-validate numerically (finite differences) after any
    change to the backward pass in support.py.
    """
    def h(u):
        return f_vjp(u)[0]
    _, h_vjp = jax.vjp(h, jnp.zeros_like(y_like))
    return h_vjp(v)[0]


def _make_solver(learning_rate, decay_steps, decay_rate, staircase, b1, b2,
                 eps_adam, variant, clip_norm):
    """optax chain: [global norm clip] -> scale_by_<variant> -> decaying lr.

    `learning_rate` may be a traced scalar. The chain's state does not depend
    on its value, so the same optimizer state can be reused after changing it.
    """
    schedule = optax.exponential_decay(
        init_value=learning_rate, transition_steps=decay_steps,
        decay_rate=decay_rate, staircase=staircase,
    )
    if variant == "amsgrad":
        scale = optax.scale_by_amsgrad(b1=b1, b2=b2, eps=eps_adam)
    elif variant == "adabelief":
        scale = optax.scale_by_belief(b1=b1, b2=b2, eps=eps_adam)
    elif variant == "lion":
        scale = optax.scale_by_lion(b1=b1, b2=0.99)
    else:
        raise ValueError(
            f"Unknown variant: {variant!r}, choose 'amsgrad', 'adabelief' or 'lion'.")
    transforms = []
    if clip_norm is not None:
        transforms.append(optax.clip_by_global_norm(clip_norm))
    transforms.append(scale)
    transforms.append(optax.scale_by_learning_rate(schedule))
    return optax.chain(*transforms)


def _advance(params, opt_state, step, stop, static, tol, solver, sign_grad=False):
    """Single instance: take solver steps from (params, opt_state, step) until
    `step == stop` or the gradient norm falls below `tol`. The loss and gradient
    are re-evaluated on entry, so `static` can differ from the previous call.
    Returns (params, opt_state, step, loss at the returned params).
    """
    def f(p):
        return loss_fn(p, static)

    value0, grad0 = jax.value_and_grad(f)(params)

    def cond_fn(carry):
        step, _params, _state, _value, grad = carry
        return jnp.logical_and(step < stop, optax.tree.norm(grad) > tol)

    def body_fn(carry):
        step, params, opt_state, value, grad = carry
        grad_for_update = jax.tree_util.tree_map(jnp.sign, grad) if sign_grad else grad
        direction, opt_state = solver.update(grad_for_update, opt_state, params)
        params = optax.apply_updates(params, direction)
        value, grad = jax.value_and_grad(f)(params)
        return (step + 1, params, opt_state, value, grad)

    step, params, opt_state, value, _grad = lax.while_loop(
        cond_fn, body_fn, (step, params, opt_state, value0, grad0)
    )
    return params, opt_state, step, value


def _solve_one_adam(
    params0, static, max_steps, tol, learning_rate,
    decay_steps=500, decay_rate=0.9, staircase=True,
    b1=0.9, b2=0.98, eps_adam=1e-6,
    variant="amsgrad",
    clip_norm=None,       # global gradient-norm clip, applied before scale_by_*
    sign_grad=False,      # use sign(grad) as the direction fed to scale_by_*
):
    """Single-instance solver with different optimizers."""
    solver = _make_solver(
        learning_rate, decay_steps, decay_rate, staircase, b1, b2, eps_adam,
        variant, clip_norm,
    )
    params, _state, step, value = _advance(
        params0, solver.init(params0), jnp.asarray(0), max_steps, static, tol,
        solver, sign_grad,
    )
    return params, value, step


def residual_fn(params, static):
    """Amplitude-domain residual whose sum-of-squares equals `mse`
    (fidelity term only -- alpha/beta regularizers are not included here).
    """
    support, amplitude, phase = forward(
        params, static["coords"], static["Iobs"], static["eps"],
        static["phase_static"],
        stop_amplitude_grad=static.get("stop_amplitude_grad", False),
        support_data=static.get("support_data"),
    )
    Iobs = static["Iobs"].astype(jnp.float32)
    Icalc = compute_Icalc(support, amplitude, phase, Iobs)
    denom = jnp.sum(jnp.sqrt(Iobs))
    return (jnp.sqrt(Iobs) - jnp.sqrt(Icalc)).ravel() / jnp.sqrt(denom)


class ReconstructionResult(NamedTuple):
    best_params: dict          # single-instance pytree (argmin over restarts)
    best_loss: jnp.ndarray     # scalar
    all_losses: jnp.ndarray    # (n_restarts,)
    all_steps: jnp.ndarray     # (n_restarts,)
    coords: jnp.ndarray        # (D, H, W, 3), shared
    model_static: dict         # shared; phase_type/support_type/etc.
    eps: float
    all_params: Optional[dict] = None
    opt_state: Optional[Any] = None   # (n_restarts, ...) optimizer state, to resume
    support_data: Optional[dict] = None   # support_type="fixed" arrays, shared

    def evaluate(self, Iobs):
        """Recompute (support, amplitude, phase) for the best restart."""
        return forward(self.best_params, self.coords, Iobs, self.eps, self.model_static,
                       support_data=self.support_data)


def _freeze(d):
    """Hashable copy of a small static dict (scalar arrays become floats), so
    jax.jit can cache on it."""
    return tuple(sorted(
        (k, float(v) if getattr(v, "shape", None) == () else v) for k, v in d.items()
    ))


@partial(jax.jit, static_argnames=("cfg",))
def _advance_population(params, opt_state, steps, stop, data, hp, cfg):
    """Advance every restart by up to `stop - steps` solver steps.

    Everything that may change between calls (eps, alpha, beta, learning rate,
    tol, the data, the step limits) is a traced argument, so editing it does
    not recompile; `cfg` holds the structural settings and is static.
    """
    (metric, stop_amplitude_grad, variant, clip_norm, sign_grad, decay_steps,
     decay_rate, staircase, b1, b2, eps_adam, phase_static) = cfg
    static = {
        "coords": data["coords"], "Iobs": data["Iobs"],
        "eps": hp["eps"], "alpha": hp["alpha"], "beta": hp["beta"],
        "metric": metric, "phase_static": dict(phase_static),
        "stop_amplitude_grad": stop_amplitude_grad,
        "support_data": data["support_data"],
    }
    solver = _make_solver(
        hp["lr"], decay_steps, decay_rate, staircase, b1, b2, eps_adam,
        variant, clip_norm,
    )

    def one(p, s, k, stp):
        return _advance(p, s, k, stp, static, hp["tol"], solver, sign_grad)

    return jax.vmap(one)(params, opt_state, steps, stop)


def _is_ready(x):
    return all(getattr(leaf, "is_ready", lambda: True)()
               for leaf in jax.tree_util.tree_leaves(x))


def _wait(x):
    """Return once every array in `x` has been computed. Polls instead of
    blocking so a KeyboardInterrupt is raised at once, not when the chunk ends."""
    while not _is_ready(x):
        time.sleep(0.005)


# ----------------------------------------------------------------------------
# Plane maintenance between chunks (support_type == "single" only)
# ----------------------------------------------------------------------------
def _normalize_support(params):
    """Keep v at unit norm (Adam steps are mostly orthogonal to it, so its norm
    slowly grows and shrinks the effective angular learning rate)."""
    sup = params["support"]
    if isinstance(sup, dict) and "v" in sup:
        return {**params, "support": {**sup, "v": to_unit(sup["v"])}}
    return params


def _make_tightener(tighten_kw):
    """Jitted (population params, coords, eps) -> population params, planes tightened.
    coords is an argument (not a closure) so XLA does not constant-fold over it."""
    def fn(params, coords, eps):
        new_sup = jax.vmap(
            lambda s: tighten(s, coords, eps, **tighten_kw))(params["support"])
        return {**params, "support": new_sup}

    return jax.jit(fn)


def _cut_score(params, static):
    """(D,H,W) map of support voxels the loss wants removed: relu(dL/dS) * S."""
    support, _, phase = forward(
        params, static["coords"], static["Iobs"], static["eps"],
        static["phase_static"],
    )

    def L(S):
        return total_loss(
            S, _amplitude_from(S, static["Iobs"]), phase, static["Iobs"],
            alpha=static["alpha"], beta=static["beta"], metric=static["metric"],
        )

    return jnp.maximum(jax.grad(L)(support), 0.0) * support


def _make_reseeder(alpha, beta, metric, model_static, reseed_kw, use_score):
    """Jitted (key, population params, coords, Iobs, eps) -> (new params, mask (R, N)).
    coords and Iobs are arguments (not closures) so XLA does not constant-fold over them."""
    def fn(key, params, coords, Iobs, eps):
        static = {"coords": coords, "Iobs": Iobs, "eps": eps, "alpha": alpha,
                  "beta": beta, "metric": metric, "phase_static": model_static}
        R = jax.tree_util.tree_leaves(params)[0].shape[0]
        keys = jax.random.split(key, R)
        sup = params["support"]
        if use_score:
            score = jax.vmap(lambda p: _cut_score(p, static))(params)
            new_sup, mask = jax.vmap(
                lambda k, s, sc: reseed_planes(k, s, coords, eps, score=sc, **reseed_kw)
            )(keys, sup, score)
        else:
            new_sup, mask = jax.vmap(
                lambda k, s: reseed_planes(k, s, coords, eps, **reseed_kw)
            )(keys, sup)
        return {**params, "support": new_sup}, mask

    return jax.jit(fn)


def _reset_support_opt_state(opt_state, mask):
    """Zero the optimizer statistics (Adam mu/nu) of reseeded planes.
    `mask` is (n_restarts, N); only leaves under the 'support' key are touched."""
    def f(path, x):
        names = [getattr(p, "key", None) for p in path]
        if ("support" in names and hasattr(x, "ndim") and x.ndim >= 2
                and x.shape[:2] == mask.shape):
            m = mask.reshape(mask.shape + (1,) * (x.ndim - 2))
            return jnp.where(m, jnp.zeros_like(x), x)
        return x

    return jax.tree_util.tree_map_with_path(f, opt_state)


def _borrow_round(borrower, carry, coords, Iobs, hp, data, cfg, rollout, max_steps):
    """Propose plane swaps from the ensemble; keep a restart's swaps only if they pay off.

    Every restart with a proposal is rolled out for `rollout` steps twice: as it is
    (baseline) and with its borrowed planes (Adam statistics of the replaced slots reset).
    Per restart the run with the lower final loss is kept, so the baseline branch is real
    progress and the phase has time to adapt to the new support before the swap is judged.
    All swaps proposed for one restart are accepted or rejected together.

    Returns (new carry, counts): counts[0, k] / counts[1, k] = proposed / accepted swaps
    of kind k (borrow.KIND_FILL, KIND_MOVE, KIND_LAND).
    """
    p, s, st, v = carry
    p_mod, mask, kind, _ = borrower(p, coords, Iobs, hp["eps"])
    proposed = mask.any(axis=1)
    counts = np.zeros((2, 4), int)
    if not bool(proposed.any()):
        return carry, counts
    s_mod = _reset_support_opt_state(s, mask)
    stop = jnp.minimum(st + rollout, max_steps)
    base = _advance_population(p, s, st, stop, data, hp, cfg)
    mod = _advance_population(p_mod, s_mod, st, stop, data, hp, cfg)
    take = proposed & (mod[3] < base[3])      # NaN -> keep the baseline

    def pick(a, b):
        return jnp.where(take.reshape((-1,) + (1,) * (a.ndim - 1)), b, a)

    new = tuple(jax.tree_util.tree_map(pick, base[i], mod[i]) for i in range(4))
    kind, prop_np, take_np = np.asarray(kind), np.asarray(proposed), np.asarray(take)
    for k in (1, 2, 3):
        counts[0, k] = int(((kind == k) & prop_np[:, None]).sum())
        counts[1, k] = int(((kind == k) & take_np[:, None]).sum())
    return new, counts


# ----------------------------------------------------------------------------
# Main entry point
# ----------------------------------------------------------------------------
def reconstruct(
    key, Iobs, n_restarts, N=64, size_factor=4.0, eps=0.6, alpha=0.8, beta=0.1,
    metric="mae", phase_type="grid", phase_kwargs=None, support_type="single",
    support_kwargs=None, max_steps=5000, tol=1e-6, learning_rate=0.05,
    decay_steps=500, decay_rate=0.9, staircase=True, b1=0.9, b2=0.98,
    eps_adam=1e-6, grid_shape=None,
    variant="amsgrad",            # "amsgrad" | "adabelief" | "lion"
    stop_amplitude_grad=False, clip_norm=None, sign_grad=False,
    tighten_every=None,           # tighten planes every K chunks (None = off)
    tighten_start=0,              # ...only once the step count reached this
    tighten_kwargs=None,          # margin, thresh
    reseed_every=None,            # reseed dead/duplicate/killer planes every K chunks
    reseed_start=500,             # ...only once the step count reached this
    reseed_use_score=True,        # place new planes using the loss gradient
    reseed_kwargs=None,           # tau_dead, tau_dup, tau_kill, tau_par, margin, max_reseed
    borrow_every=None,            # restarts exchange planes every K chunks (None = off);
                                  # see borrow.py
    borrow_start=1000,            # ...only once the step count reached this
    borrow_rollout=50,            # steps used to accept/reject a restart's swaps
    borrow_kwargs=None,           # max_borrow, min_gain, cos_match, min_votes, n_dir,
                                  # landscape_rho, max_pool, top_m, min_corr, ... (borrow.py)
    maintain_until=0.7,           # tighten/reseed only while step < maintain_until*max_steps
                                  # (None = always); the rest of the run is pure optimisation
    resume=None, chunk=100, verbose=True,
):
    """Run `n_restarts` independent optimizations in parallel and keep the best.

    support_type="fixed" takes the support from
    support_kwargs={"mask": ..., "border_width": 0, ...} (see
    `prepare_fixed_support`). All restarts share it and differ only in phase;
    N, size_factor and eps have no effect. On resume the stored mask is reused.

    The optimization advances `chunk` steps at a time. Interrupt the kernel (or
    press Ctrl-C) and `reconstruct` returns at once, instead of raising, with
    the result as of the last finished chunk, i.e. the last progress line
    printed. The chunk that was running is dropped. If you interrupt before the
    first chunk has finished, the result is the initial state, with NaN losses.
    Pass it back as `resume=result` to continue from the same parameters,
    optimizer state and step count, with new values of `eps`, `alpha`, `beta`,
    `learning_rate`, `tol` or `max_steps` (a total number of steps, not an
    increment). Changing these does not recompile. Everything else must be as
    in the first call; `n_restarts` and the model arguments are ignored when
    resuming (`key` is only used to seed the plane reseeding).

    Plane maintenance (support_type="single" only), applied between chunks:
      tighten_every  pull planes lying outside the support back to tangency
      reseed_every   re-place dead / duplicate / killer planes (and reset their
                     Adam statistics)
      borrow_every   restarts exchange planes (see borrow.py). Every K chunks the restarts
                     are aligned in a common frame (shift and twin, read from the support
                     and, when the support cannot tell, from the phase). Dead/shadowed
                     slots of a restart are filled, and live planes that match a facet of
                     a better restart are replaced, with that restart's planes; if no donor
                     helps, a dead slot gets the best cut of the restart's own first-order
                     loss landscape. A restart's swaps are kept only if a
                     `borrow_rollout`-step rollout ends with a lower loss than the same
                     rollout without them (the unmodified branch is real progress, so only
                     the other branch is extra cost). Needs step >= borrow_start and
                     step < maintain_until * max_steps. Accepted/proposed swaps per kind
                     are printed at the end.
    All three count chunks (e.g. chunk=100, tighten_every=1 -> every 100 steps). Right
    after either, the stored losses are those from before it, until the next chunk
    finishes. v is re-normalised after every chunk. Maintenance stops once
    step >= maintain_until * max_steps, so the final stretch of the run is plain
    optimisation and can converge without being perturbed.
    """
    Iobs = jnp.asarray(Iobs, dtype=jnp.float32)

    if resume is None:
        if grid_shape is None:
            grid_shape, coords = make_coords_for(Iobs.shape)
        else:
            coords = make_coords(grid_shape)
        params, model_static = init_population(
            key, n_restarts, grid_shape, N=N, size_factor=size_factor,
            phase_type=phase_type, phase_kwargs=phase_kwargs,
            support_type=support_type, support_kwargs=support_kwargs,
        )
        support_data = (
            prepare_fixed_support(grid_shape, **(support_kwargs or {}))
            if support_type == "fixed" else None
        )
        solver = _make_solver(
            learning_rate, decay_steps, decay_rate, staircase, b1, b2, eps_adam,
            variant, clip_norm,
        )
        opt_state = jax.vmap(solver.init)(params)
        steps = jnp.zeros(n_restarts, dtype=jnp.int32)
    else:
        if resume.opt_state is None:
            raise ValueError("`resume` has no optimizer state; it must come from reconstruct().")
        params, opt_state, steps = resume.all_params, resume.opt_state, resume.all_steps
        coords, model_static = resume.coords, resume.model_static
        support_data = resume.support_data

    cfg = (metric, stop_amplitude_grad, variant, clip_norm, sign_grad, decay_steps,
           decay_rate, staircase, b1, b2, eps_adam, _freeze(model_static))
    hp = {k: float(v) for k, v in
          dict(eps=eps, alpha=alpha, beta=beta, lr=learning_rate, tol=tol).items()}
    data = {"coords": coords, "Iobs": Iobs, "support_data": support_data}

    is_single = model_static.get("support_type", "single") == "single"
    if (tighten_every or reseed_every or borrow_every) and not is_single:
        raise ValueError(
            "Plane tightening/reseeding/borrowing only supports support_type='single'.")
    borrower = (make_borrower(hp["alpha"], hp["beta"], metric, dict(model_static),
                              **(borrow_kwargs or {}))
                if borrow_every else None)
    borrow_stats = np.zeros((2, 4), int)      # proposed / accepted swaps per kind
    tightener = (_make_tightener(dict(tighten_kwargs or {}))
                 if tighten_every else None)
    reseeder = (_make_reseeder(hp["alpha"], hp["beta"], metric,
                               dict(model_static), dict(reseed_kwargs or {}),
                               reseed_use_score)
                if reseed_every else None)
    n_chunks = 0

    # `carry` is always a complete state: the initial one, replaced (in one
    # assignment) by each finished chunk. `pending` is the chunk being computed.
    carry = (params, opt_state, steps, jnp.full(steps.shape, jnp.nan))
    pending = None
    try:
        while True:
            pending = _advance_population(
                *carry[:3], jnp.minimum(carry[2] + chunk, max_steps), data, hp, cfg,
            )
            _wait(pending)
            moved = bool(jnp.any(pending[2] > carry[2]))
            carry, pending = pending, None
            n_chunks += 1
            if verbose:
                print(f"\rstep {int(carry[2].max())}/{max_steps}   "
                      f"best loss {float(carry[3].min()):.6g}", end="", flush=True)
            if not moved or bool(jnp.all(carry[2] >= max_steps)):
                break

            # ---- between-chunk maintenance (the loop continues after this) ----
            if is_single:
                p, s, st, v = carry
                step_now = int(st.max())
                p = _normalize_support(p)
                maintain = (maintain_until is None
                            or step_now < maintain_until * max_steps)
                if (maintain and tightener is not None and n_chunks % tighten_every == 0
                        and step_now >= tighten_start):
                    p = tightener(p, coords, hp["eps"])
                if (maintain and reseeder is not None and n_chunks % reseed_every == 0
                        and step_now >= reseed_start):
                    p, mask = reseeder(jax.random.fold_in(key, step_now), p,
                                       coords, Iobs, hp["eps"])
                    s = _reset_support_opt_state(s, mask)
                if (maintain and borrower is not None and n_chunks % borrow_every == 0
                        and step_now >= borrow_start):
                    (p, s, st, v), counts = _borrow_round(
                        borrower, (p, s, st, v), coords, Iobs, hp, data, cfg,
                        borrow_rollout, max_steps)
                    borrow_stats += counts
                carry = (p, s, st, v)
        if verbose:
            print()
            if borrower is not None:
                print("borrow, swaps accepted/proposed: " + ", ".join(
                    f"{name} {borrow_stats[1, k]}/{borrow_stats[0, k]}"
                    for k, name in KIND_NAMES.items()))
    except KeyboardInterrupt:
        if pending is not None and _is_ready(pending):
            carry = pending     # it had just finished; never wait for one that has not
        if verbose:
            print(f"\ninterrupted at step {int(carry[2].max())}: "
                  "pass resume=result to continue")
    params, opt_state, steps, values = carry

    best_idx = jnp.argmin(values)
    best_params = jax.tree_util.tree_map(lambda x: x[best_idx], params)
    return ReconstructionResult(
        best_params=best_params, best_loss=values[best_idx], all_losses=values,
        all_steps=steps, coords=coords, model_static=model_static, eps=eps,
        all_params=params, opt_state=opt_state, support_data=support_data,
    )