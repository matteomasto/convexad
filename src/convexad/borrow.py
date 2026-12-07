"""Plane exchange between restarts for ConvexAD (support_type="single" only).  v2

Restarts are independent hypotheses, so parameters and gradients cannot be averaged
(plane i of restart A has nothing to do with plane i of restart B). What IS comparable
is geometry: a polytope is an intersection of half-spaces, so a plane found by one
restart can be put into another restart once both are expressed in the same frame.

One call = one "borrow round", run between chunks:

 1. ALIGN every restart to the best one (gauges of the problem: translation and twin).
      * shift and twin are read from the SUPPORT magnitude |rho| (robust to phase defects);
      * only when the support cannot tell the two orientations apart (centro-symmetric
        object) is the twin decided from the PHASE, via the complex correlation;
      * the shift is refined to sub-voxel accuracy (parabola through the correlation peak).
 2. POOL the live planes of all comparable restarts in the common frame, drop duplicates
    (the best copy survives) and count "votes" (how many restarts have that facet).
 3. For each host, build CANDIDATES from donors with a better loss, in the host frame, and
    drop those the host already has. Each candidate gets a TARGET slot:
      * "move": the host's live plane that matches it (cos >= cos_match) is replaced.
        This is what repairs a misplaced facet: since S = prod of half-spaces, adding a
        plane can only REMOVE volume, so a facet that over-cuts the object can only be
        fixed by replacing it, never by adding to it;
      * "fill": otherwise the weakest dead/shadowed slot is overwritten.
 4. RANK: first-order predicted loss change  dL ~ sum g * S_without_slot * (sigma_new -
    sigma_old),  g = dL/dS,  for every candidate; the best `top_m` are then re-scored with
    the EXACT loss at fixed phase (one FFT each). The best of those is applied; repeat up to
    `max_borrow` times.
 5. LANDSCAPE fallback (needs no donor): if no donor candidate helps and a dead slot is
    left, scan the first-order loss landscape of the host itself over (direction, offset),
    computed from ONE projection of g*S per direction, and place the best new cut whose
    removed volume stays below `landscape_rho` of the object (trust region of the model).
 6. The caller (optimize._borrow_round) keeps a swap only if a short rollout of the
    modified restart ends with a lower loss than a rollout of the unmodified one.

Plane algebra (object translated by t, then/or twinned):
    twin      S'(x) = S(-x)      : n -> -n, d -> d
    shift     S'(x) = S(x - t)   : n -> n,  d -> d + n.t
    to_ref   = twin (if flip) then shift;  from_ref is the exact inverse.
t is in (x, y, z) order, i.e. the last axis of `coords` (array axes are (z, y, x)).
"""

import numpy as np
import jax
import jax.numpy as jnp
from jax import lax

from .support import _log_support, _t, plane_health, to_unit, fibonacci_sphere
from .model import forward, _amplitude_from
from .losses import total_loss

KIND_NONE, KIND_FILL, KIND_MOVE, KIND_LAND = 0, 1, 2, 3
KIND_NAMES = {KIND_FILL: "donor-fill", KIND_MOVE: "donor-move", KIND_LAND: "landscape-fill"}


# --------------------------------------------------------------------------- #
# Frame transforms for planes
# --------------------------------------------------------------------------- #
def to_ref_frame(n, d, flip, t):
    """Planes (n (...,3), d (...)) of an object -> planes of twin(object) shifted by t."""
    n1 = jnp.where(flip, -n, n)
    return n1, d + jnp.einsum("...c,c->...", n1, t)


def from_ref_frame(n1, d1, flip, t):
    """Exact inverse of `to_ref_frame`."""
    d = d1 - jnp.einsum("...c,c->...", n1, t)
    return jnp.where(flip, -n1, n1), d


# --------------------------------------------------------------------------- #
# Alignment (shift + twin)
# --------------------------------------------------------------------------- #
def _inv(a):
    return a[::-1, ::-1, ::-1]       # exact inversion on the centred grid


def _refine_shift(Fp, s0, passes=((0.25, 2), (0.05, 2))):
    """Sub-voxel peak of |ifft(Fp)| near the integer peak s0 (z, y, x order).

    The correlation of two sharp-edged bodies has a cusp-like peak whose axes are coupled,
    so a separable parabola per axis is biased (observed: 0.3 voxel). Instead the
    correlation is evaluated at fractional shifts with the Fourier shift theorem
    (one weighted sum per point) on a coarse then a fine 5x5x5 grid around the peak.
    """
    fz, fy, fx = (jnp.fft.fftfreq(n) for n in Fp.shape)

    def val(s):
        ez, ey, ex = (jnp.exp(2j * jnp.pi * f * s[i]) for i, f in enumerate((fz, fy, fx)))
        return jnp.abs(jnp.einsum("zyx,z,y,x->", Fp, ez, ey, ex)) / Fp.size

    s, best = s0.astype(jnp.float32), 0.0
    for step, half in passes:
        offs = step * jnp.arange(-half, half + 1, dtype=jnp.float32)
        grid = jnp.stack(jnp.meshgrid(offs, offs, offs, indexing="ij"), -1).reshape(-1, 3)
        vals = lax.map(lambda o: val(s + o), grid)
        k = jnp.argmax(vals)
        s, best = s + grid[k], vals[k]
    return s, best


def _xcorr(F_ref, obj, refine=True):
    """Peak of |ifft(F_ref * conj(F_obj))| and its position t, (x, y, z) order:
    obj(x - t) ~ ref(x). refine=False keeps the integer peak (enough for a comparison)."""
    Fp = F_ref * jnp.conj(jnp.fft.fftn(obj))
    c = jnp.abs(jnp.fft.ifftn(Fp))
    i = jnp.argmax(c)
    idx = jnp.stack(jnp.unravel_index(i, c.shape))                    # (z, y, x)
    n = jnp.asarray(c.shape)
    s0 = jnp.where(idx > n // 2, idx - n, idx)
    if not refine:
        return c.reshape(-1)[i], s0[::-1].astype(jnp.float32)
    s, peak = _refine_shift(Fp, s0)
    return peak, s[::-1]


def make_ref(rho_ref):
    mag = jnp.abs(rho_ref)
    return {"Fc": jnp.fft.fftn(rho_ref), "Fm": jnp.fft.fftn(mag),
            "nm": jnp.sqrt(jnp.sum(mag ** 2))}


def align_to_ref(rho, ref, twin_margin=0.02, support_margin=0.1, use_phase=True):
    """Return (flip, t, corr): the transform (twin if flip, then shift t) that maps the
    complex object `rho` onto the reference, and the support correlation it achieves
    (normalised to [0, 1]).

    Twin: decided by the support when the two orientations differ in support correlation
    by more than `support_margin` (relative). Otherwise (centro-symmetric support) the
    complex correlation decides, i.e. the PHASE: flip only if it wins by `twin_margin`.
    """
    mag = jnp.abs(rho)
    m0, t0 = _xcorr(ref["Fm"], mag)
    m1, t1 = _xcorr(ref["Fm"], _inv(mag))
    by_support = jnp.abs(m1 - m0) > support_margin * jnp.maximum(m0, m1)
    if use_phase:
        c0, _ = _xcorr(ref["Fc"], rho, refine=False)
        c1, _ = _xcorr(ref["Fc"], jnp.conj(_inv(rho)), refine=False)
        by_phase = c1 > c0 * (1.0 + twin_margin)
    else:
        by_phase = jnp.zeros((), bool)
    flip = jnp.where(by_support, m1 > m0, by_phase)
    t = jnp.where(flip, t1, t0)
    corr = jnp.where(flip, m1, m0) / (ref["nm"] * jnp.sqrt(jnp.sum(mag ** 2)) + 1e-12)
    return flip, t, corr


# --------------------------------------------------------------------------- #
# First-order landscape of one new cut (no donor needed)
# --------------------------------------------------------------------------- #
def landscape_cut(w, u, base, dirs, coords, eps, rho, cell=0.5):
    """Best single new half-space under the first-order model, inside a trust region.

    w = g * S_without_slot,  u = S_without_slot,  base = sum(g * S) (current value),
    dirs (Nd, 3) unit normals.  For a plane (n, d)
        dL(n, d) = sum_x w sigma((d - n.x)/eps) - base
    is, for fixed n, the sigmoid-smoothed cumulative of the projection of w on n, so the
    whole (direction, offset) landscape costs one binned projection per direction.
    Only cuts removing at most `rho` of the volume of u are allowed (the model is
    first order in S, so it is trusted for small changes only).
    Returns (n, d, dL); dL = +inf if no feasible cut exists.
    """
    shp = coords.shape[:3]
    R = 0.5 * float(np.sqrt(sum((s - 1) ** 2 for s in shp))) + cell
    nb = int(np.ceil(2.0 * R / cell)) + 1
    centers = -R + cell * (jnp.arange(nb) + 0.5)
    flat = coords.reshape(-1, 3)
    wf, uf = w.reshape(-1), u.reshape(-1)

    def prof(n):
        b = jnp.clip(jnp.floor((flat @ n + R) / cell), 0, nb - 1).astype(jnp.int32)
        return (jnp.bincount(b, weights=wf, length=nb),
                jnp.bincount(b, weights=uf, length=nb))

    Pw, Pu = lax.map(prof, dirs, batch_size=16)                       # (Nd, nb)
    Kt = jax.nn.sigmoid((centers[None, :] - centers[:, None]) / eps)  # [s_b, d_j]
    dL = Pw @ Kt - base
    removed = jnp.sum(uf) - Pu @ Kt
    dLm = jnp.where(removed <= rho * jnp.sum(uf), dL, jnp.inf)
    k = jnp.argmin(dLm)
    a, j = jnp.unravel_index(k, dLm.shape)
    return dirs[a], centers[j], dLm[a, j]


# --------------------------------------------------------------------------- #
# Greedy proposal for one host restart
# --------------------------------------------------------------------------- #
def propose_swaps(sup, loss_of_S, uc, cand_n, cand_d, cand_ok, coords, eps, dirs, L0,
                  *, tau_slot=1e-3, tau_live=1e-2, tau_kill=0.98, min_gain=1e-3,
                  max_borrow=2, cos_match=0.9, cos_same=0.995, d_same=0.75, top_m=8,
                  landscape_rho=0.03, max_rise=0.02):
    """Apply up to `max_borrow` swaps to one restart.

    sup {"v","d"} | loss_of_S: S -> scalar loss at the host's (fixed) phase
    uc (N,) unique_cut | cand_n (P,3), cand_d (P,), cand_ok (P,) in the host frame |
    dirs (Nd,3) or None | L0 host loss.
    The loss and its gradient dL/dS are re-evaluated at the CURRENT support before every swap
    (a stale gradient would keep asking for cuts that an earlier swap already made), and a
    donor swap whose exact fixed-phase loss exceeds the current one by more than `max_rise`
    (relative) is dropped; the landscape cut is held to the same exact check.
    Returns (new support params, mask (N,) of replaced slots, kind (N,) int).
    """
    n = to_unit(sup["v"])
    d = sup["d"]
    N = n.shape[0]
    P = cand_n.shape[0]
    M = min(top_m, P)
    logS = _log_support(n, d, coords, eps)
    live = uc > tau_live
    ok_host = ~jnp.any(uc > tau_kill)       # with a killer present the others only look dead
    thresh = min_gain * jnp.abs(L0)

    C = jnp.where(live[None, :], cand_n @ n.T, -2.0)                  # (P, N)
    i_m = jnp.argmax(C, axis=1)
    matched = jnp.max(C, axis=1) >= cos_match
    already = jnp.any((C > cos_same) & (jnp.abs(cand_d[:, None] - d[None, :]) < d_same), axis=1)
    cand_ok = cand_ok & ~already

    used = jnp.zeros(N, bool)
    cand_used = jnp.zeros(P, bool)
    mask = jnp.zeros(N, bool)
    kind = jnp.zeros(N, jnp.int32)

    for _ in range(max_borrow):
        dead_key = jnp.where(used | (uc >= tau_slot), jnp.inf, uc)
        i_dead = jnp.argmin(dead_key)
        has_dead = jnp.isfinite(dead_key[i_dead])
        S_cur = jnp.exp(logS)
        L_cur, g = jax.value_and_grad(loss_of_S)(S_cur)
        base = jnp.sum(g * S_cur)

        def first_order(args):
            n_c, d_c, t = args
            lsig_t = jax.nn.log_sigmoid(_t(n[t], d[t], coords, eps))
            w = g * jnp.exp(logS - lsig_t)
            return jnp.sum(w * jax.nn.sigmoid(_t(n_c, d_c, coords, eps)))

        # two options per candidate: replace the matched live plane ("move") or overwrite
        # the weakest dead slot ("fill"); the better predicted one wins
        ok_m = matched & ~used[i_m]
        score_m = lax.map(first_order, (cand_n, cand_d, i_m)) - base
        score_f = lax.map(first_order, (cand_n, cand_d, jnp.full((P,), i_dead))) - base
        score_m = jnp.where(ok_m, score_m, jnp.inf)
        score_f = jnp.where(has_dead, score_f, jnp.inf)
        moving = score_m <= score_f
        score = jnp.where(moving, score_m, score_f)
        tgt = jnp.where(moving, i_m, i_dead)
        tgt_ok = ok_m | has_dead
        elig = ok_host & cand_ok & ~cand_used & tgt_ok & (score < -thresh)
        sc = jnp.where(elig, score, jnp.inf)
        _, top = lax.top_k(-sc, M)

        def exact(c):
            t = tgt[c]
            lsig_t = jax.nn.log_sigmoid(_t(n[t], d[t], coords, eps))
            lsig_c = jax.nn.log_sigmoid(_t(cand_n[c], cand_d[c], coords, eps))
            return loss_of_S(jnp.exp(logS - lsig_t + lsig_c))

        Lx = lax.map(exact, top)
        Lx = jnp.where(jnp.isfinite(sc[top]) & jnp.isfinite(Lx)
                       & (Lx <= L_cur * (1.0 + max_rise) + 1e-12), Lx, jnp.inf)
        m = jnp.argmin(Lx)
        c_best = top[m]
        take_d = jnp.isfinite(Lx[m])

        take_l = jnp.zeros((), bool)
        n_l, d_l = jnp.zeros(3), jnp.zeros(())
        if dirs is not None:
            lsig_dead = jax.nn.log_sigmoid(_t(n[i_dead], d[i_dead], coords, eps))
            u = jnp.exp(logS - lsig_dead)
            n_l, d_l, dL_l = landscape_cut(g * u, u, base, dirs, coords, eps, landscape_rho)
            lsig_l = jax.nn.log_sigmoid(_t(n_l, d_l, coords, eps))
            L_l = loss_of_S(jnp.exp(logS - lsig_dead + lsig_l))        # exact check too
            take_l = (~take_d & ok_host & has_dead & (dL_l < -thresh) & jnp.isfinite(L_l)
                      & (L_l <= L_cur * (1.0 + max_rise) + 1e-12))

        take = take_d | take_l
        t_sel = jnp.where(take_d, tgt[c_best], i_dead)
        n_new = jnp.where(take_d, cand_n[c_best], n_l)
        d_new = jnp.where(take_d, cand_d[c_best], d_l)
        lsig_old = jax.nn.log_sigmoid(_t(n[t_sel], d[t_sel], coords, eps))
        lsig_new = jax.nn.log_sigmoid(_t(n_new, d_new, coords, eps))
        logS = jnp.where(take, logS - lsig_old + lsig_new, logS)
        n = n.at[t_sel].set(jnp.where(take, n_new, n[t_sel]))
        d = d.at[t_sel].set(jnp.where(take, d_new, d[t_sel]))
        k_new = jnp.where(take_d, jnp.where(moving[c_best], KIND_MOVE, KIND_FILL), KIND_LAND)
        kind = kind.at[t_sel].set(jnp.where(take, k_new, kind[t_sel]))
        used = used.at[t_sel].set(used[t_sel] | take)
        mask = mask.at[t_sel].set(mask[t_sel] | take)
        cand_used = cand_used.at[c_best].set(cand_used[c_best] | take_d)
    return {"v": n, "d": d}, mask, kind


# --------------------------------------------------------------------------- #
# Population-level borrower
# --------------------------------------------------------------------------- #
def make_borrower(alpha, beta, metric, model_static, *, tau_slot=1e-3, tau_live=1e-2,
                  tau_kill=0.98, min_gain=1e-3, max_borrow=2, min_corr=0.5,
                  twin_margin=0.02, support_margin=0.1, use_phase=True, cos_match=0.9,
                  cos_same=0.995, d_same=0.75, max_pool=128, top_m=8, min_votes=1,
                  n_dir=256, landscape_rho=0.03, min_gap=0.01, max_rise=0.02):
    """Jitted (population params, coords, Iobs, eps)
        -> (new population params, mask (K, N), kind (K, N), info dict).

    tau_slot        slots with unique_cut below this may be overwritten (dead/shadowed)
    tau_live        planes need unique_cut above this to be donors or to be moved
    min_gain        minimum predicted loss drop, relative to the host loss
    max_borrow      swaps per host per round
    min_corr        restarts whose support correlation with the reference is below this
                    are neither donors nor hosts
    twin_margin     phase evidence needed to flip when the support is ambiguous
    support_margin  relative difference of support correlations that decides the twin
    use_phase       False: never flip on phase evidence (support only)
    cos_match       a candidate may replace ("move") a live host plane only if their
                    normals have at least this cosine; it otherwise fills a dead slot; cos_same/d_same: "identical plane" (-> not a candidate)
    max_pool, top_m candidates scored at first order / re-scored exactly per swap
    min_gap         a donor restart must have a loss at least this fraction below the host's
                    (restarts of equal quality have nothing to teach each other)
    max_rise        a donor swap is dropped if it raises the exact loss at fixed phase by
                    more than this fraction (the phase has not adapted yet, so a small
                    rise is tolerated); the landscape fallback obeys it too
    min_votes       a donor facet must be present in at least this many restarts
                    (itself included): consensus facets only. 1 = off
    n_dir           directions of the landscape fallback (0 = off); landscape_rho: largest
                    fraction of the object volume a landscape cut may remove
    coords and Iobs are arguments (not closures) so XLA does not constant-fold them.
    """
    dirs = fibonacci_sphere(n_dir) if n_dir else None

    def fn(params, coords, Iobs, eps):
        params = lax.stop_gradient(params)
        sup = params["support"]
        K, N = sup["d"].shape
        P = K * N
        n_all = to_unit(sup["v"])
        d_all = sup["d"]
        uc = jax.vmap(lambda s: plane_health(s, coords, eps)["unique_cut"])(sup)

        def state(p):
            S, amp, ph = forward(p, coords, Iobs, eps, model_static)
            L = total_loss(S, amp, ph, Iobs, alpha=alpha, beta=beta, metric=metric)
            return S, amp, ph, L

        S_all, amp_all, ph_all, L_all = jax.vmap(state)(params)

        def rho_of(S, amp, ph):
            mod = S * amp
            if not use_phase:
                return mod.astype(jnp.complex64)
            c, s = ph if isinstance(ph, tuple) else (jnp.cos(ph), jnp.sin(ph))
            return lax.complex(mod * c, mod * s)

        rhos = jax.vmap(rho_of)(S_all, amp_all, ph_all)

        # --- align everything to the best restart --------------------------------
        ref = jnp.argmin(jnp.where(jnp.isfinite(L_all), L_all, jnp.inf))
        refd = make_ref(rhos[ref])
        flip, t, corr = lax.map(
            lambda r: align_to_ref(r, refd, twin_margin, support_margin, use_phase), rhos)
        comparable = corr >= min_corr

        # --- pool of live planes in the common frame, deduplicated ---------------
        n1, d1 = jax.vmap(to_ref_frame)(n_all, d_all, flip, t)
        pn, pd = n1.reshape(P, 3), d1.reshape(P)
        live = ((uc > tau_live) & comparable[:, None]).reshape(P)
        owner = jnp.repeat(jnp.arange(K), N)
        ploss = L_all[owner]
        pidx = jnp.arange(P)
        same = (((pn @ pn.T) > cos_same) & (jnp.abs(pd[:, None] - pd[None, :]) < d_same)
                & live[:, None] & live[None, :])
        better = ((ploss[None, :] < ploss[:, None])
                  | ((ploss[None, :] == ploss[:, None]) & (pidx[None, :] < pidx[:, None])))
        other = owner[None, :] != owner[:, None]
        votes = 1 + jnp.sum(same & other, axis=1)
        dup = jnp.any(same & better, axis=1)
        pool_ok = live & ~dup & (votes >= min_votes)

        # --- per-host proposal ---------------------------------------------------
        Pc = min(max_pool, P)

        def per_host(h, p, S, ph, L0, uc_h, flip_h, t_h, comp_h):
            n_h, d_h = from_ref_frame(pn, pd, flip_h, t_h)
            valid = pool_ok & (ploss < L0 * (1.0 - min_gap)) & (owner != h) & comp_h
            key = jnp.where(valid, ploss, jnp.inf)
            order = jnp.argsort(key)[:Pc]

            def loss_of_S(S_):
                return total_loss(S_, _amplitude_from(S_, Iobs), ph, Iobs,
                                  alpha=alpha, beta=beta, metric=metric)

            return propose_swaps(
                p["support"], loss_of_S, uc_h, n_h[order], d_h[order],
                jnp.isfinite(key[order]), coords, eps, dirs, L0,
                tau_slot=tau_slot, tau_live=tau_live, tau_kill=tau_kill, min_gain=min_gain,
                max_borrow=max_borrow, cos_match=cos_match, cos_same=cos_same,
                d_same=d_same, top_m=top_m, landscape_rho=landscape_rho, max_rise=max_rise)

        new_sup, mask, kind = jax.vmap(per_host)(
            jnp.arange(K), params, S_all, ph_all, L_all, uc, flip, t, comparable)
        info = {"ref": ref, "flip": flip, "shift": t, "corr": corr, "loss": L_all,
                "pool": jnp.sum(pool_ok)}
        return {**params, "support": new_sup}, mask, kind, info

    return jax.jit(fn)


# --------------------------------------------------------------------------- #
# Self-test (geometry, alignment, landscape, proposal) -- no optimisation needed
# --------------------------------------------------------------------------- #
if __name__ == "__main__":
    from .support import compute_support, init_support_params, make_coords

    grid = (32, 32, 32)
    coords = make_coords(grid)
    eps = 0.6
    key = jax.random.PRNGKey(0)

    def phi_fn(c):
        return 0.4 * c[..., 0] + 0.15 * c[..., 1] * c[..., 2] / 8.0 + 0.02 * c[..., 0] ** 2

    def support_at(n, d, c):
        s = jnp.ones(c.shape[:3])
        for i in range(n.shape[0]):
            s = s * jax.nn.sigmoid((d[i] - jnp.einsum("dhwc,c->dhw", c, n[i])) / eps)
        return s

    k1, k2 = jax.random.split(key)          # random normals: genuinely asymmetric support
    n0 = to_unit(jax.random.normal(k1, (16, 3)))      # compact: stays inside the grid
    d0 = 5.0 + 1.5 * jax.random.uniform(k2, (16,))
    n0 = n0.at[0].set(to_unit(jnp.array([1.0, 0.3, 0.2])))   # one big cap off the +x side
    d0 = d0.at[0].set(2.0)
    t_true = jnp.array([1.4, -2.6, 0.7])              # (x, y, z), sub-voxel
    ref = make_ref(support_at(n0, d0, coords) * jnp.exp(1j * phi_fn(coords)))
    mm = [float(jnp.sum(support_at(n0, d0, coords) * support_at(n0, d0, -coords))),
          float(jnp.sum(support_at(n0, d0, coords) ** 2))]
    print(f'support asymmetry: overlap(S, S(-x)) / |S|^2 = {mm[0] / mm[1]:.3f}')

    def report(name, rho, exp_flip):
        flip, t, corr = align_to_ref(rho.astype(jnp.complex64), ref)
        m0, _ = _xcorr(ref['Fm'], jnp.abs(rho), False); m1, _ = _xcorr(ref['Fm'], _inv(jnp.abs(rho)), False)
        how = 'support' if abs(float(m1 - m0)) > 0.1 * float(jnp.maximum(m0, m1)) else 'phase'
        err = float(jnp.max(jnp.abs(t - t_true)))
        print(f"{name:34s} flip {bool(flip)!s:5s} (expected {exp_flip!s:5s}) "
              f"max|t err| {err:.2f}  corr {float(corr):.3f}  decided by {how}")

    # twin + sub-voxel shift, asymmetric support: rho_k(x) = conj(rho(t - x))
    c_tw = t_true - coords
    rho_tw = support_at(n0, d0, c_tw) * jnp.exp(-1j * phi_fn(c_tw))
    report("asymmetric, twin+shift", rho_tw, True)
    # pure shift: rho_k(x) = rho(x + t)
    c_sh = coords + t_true
    report("asymmetric, shift only", support_at(n0, d0, c_sh) * jnp.exp(1j * phi_fn(c_sh)), False)
    # twin whose PHASE is garbage: the support must decide
    junk = 3.0 * jnp.sin(0.7 * coords[..., 0] * coords[..., 2] / 6.0 + 1.0)
    report("asymmetric, twin, junk phase", support_at(n0, d0, c_tw) * jnp.exp(1j * junk), True)
    # centro-symmetric support: only the phase can tell the twin
    ns, ds = jnp.concatenate([n0[:8], -n0[:8]]), jnp.concatenate([d0[:8], d0[:8]])
    ref_s = make_ref(support_at(ns, ds, coords) * jnp.exp(1j * phi_fn(coords)))
    rho_s = support_at(ns, ds, c_tw) * jnp.exp(-1j * phi_fn(c_tw))
    flip, t, corr = align_to_ref(rho_s.astype(jnp.complex64), ref_s)
    print(f"{'symmetric support, twin (phase)':34s} flip {bool(flip)!s:5s} (expected True ) "
          f"max|t err| {float(jnp.max(jnp.abs(t - t_true))):.2f}  corr {float(corr):.3f}")
    flip, t, corr = align_to_ref(support_at(ns, ds, coords).astype(jnp.complex64) * 1.0, ref_s,
                                 use_phase=False)
    print(f"{'symmetric support, no phase':34s} flip {bool(flip)!s:5s} (expected False)")

    # plane frame transforms reproduce the twinned + shifted support exactly
    nk, dk = to_ref_frame(n0, d0, jnp.array(True), t_true)
    print("frame algebra: max |S(planes') - S_ref(t - x)| =",
          float(jnp.max(jnp.abs(support_at(nk, dk, coords) - support_at(n0, d0, t_true - coords)))))
    n_b, d_b = from_ref_frame(nk, dk, jnp.array(True), t_true)
    print("round trip: max |d err| =", float(jnp.max(jnp.abs(d_b - d0))),
          "| max |n err| =", float(jnp.max(jnp.abs(n_b - n0))))

    # landscape cut: loss wants the cap x > 4 removed (g > 0 there), keeps the rest (g < 0)
    ball = {"v": fibonacci_sphere(48), "d": jnp.full(48, 10.0)}
    S_b = compute_support(ball, coords, eps)
    g_b = jnp.where(coords[..., 0] > 4.0, 1.0, -0.2)
    base = jnp.sum(g_b * S_b)
    for rho in (0.5, 0.03):
        nl, dl, dLl = landscape_cut(g_b * S_b, S_b, base, fibonacci_sphere(256), coords, eps, rho)
        cap = float(jnp.sum(S_b * (1 - jax.nn.sigmoid((dl - jnp.einsum("dhwc,c->dhw", coords, nl)) / eps))))
        print(f"landscape rho={rho}: n.x = {float(nl[0]):.3f}, d = {float(dl):.2f}, "
              f"removed {cap / float(S_b.sum()):.3f} of volume, predicted dL {float(dLl):.1f}")

    # proposal: a host with one OVER-cutting facet (plane 3 pulled in by 2 voxels) and one
    # dead slot; the donor pool holds the true planes. Loss = |S - S_true|^2.
    S_true = support_at(n0, d0, coords)
    host = {"v": n0, "d": d0.at[3].add(-2.0).at[11].set(40.0)}
    S_h = compute_support(host, coords, eps)
    loss_of_S = lambda S: jnp.sum((S - S_true) ** 2)
    uc = plane_health(host, coords, eps)["unique_cut"]
    new, mask, kind = propose_swaps(host, loss_of_S, uc, n0, d0, jnp.ones(16, bool),
                                    coords, eps, fibonacci_sphere(128), loss_of_S(S_h),
                                    max_borrow=3, landscape_rho=0.3)
    S_n = compute_support(new, coords, eps)
    print("proposal: slots", jnp.nonzero(mask)[0].tolist(), "kinds",
          [KIND_NAMES[int(k)] for k in kind[mask]], "| loss", float(loss_of_S(S_h)), "->",
          float(loss_of_S(S_n)))
