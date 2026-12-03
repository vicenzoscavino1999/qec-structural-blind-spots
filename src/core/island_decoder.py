"""Two-layer Island-Local Cluster Decoder (G + D_in) for multi-round DEMs.

Outer layer G:
    Strictly local, deterministic, synchronous fractional cluster growth on the
    detector hypergraph H_DEM until every island satisfies local solvability
    s|_C in im(H|_{E_admitted(C)}). Only then close the final detector sets.

    verify_canonical_recomposition compares the final islands and predicted
    logical parities on sampled pairs of compatible nonempty island supports.

Inner decoders D_in (pluggable strictly inside each island):
    - 'lsd'    : Local prior-LLR-ordered Gaussian pivoting (zero BP).
    - 'bp_lsd' : Island-local BP+LSD (ldpc.BpLsdDecoder restricted to island).
    - 'mle'    : Exact Most-Likely-Error solver inside the island (vectorized
                 nullspace enumeration for nullity <= 12, HiGHS MILP via
                 scipy.optimize.milp for n_mechs <= mle_cap, fallback to
                 island-local BP+LSD above mle_cap). Also computes exact local
                 logical gap Delta_LLR when nullity <= 12.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Optional, Sequence, Set, Tuple

import ldpc
import numpy as np
import scipy.optimize as opt
import scipy.sparse as sp

from .codes import DEMData
from fractions import Fraction
import math

POSTERIOR_CUT = Fraction(1, 1000)


@dataclass
class Island:
    """One connected solved island produced by outer layer G."""

    dets: Tuple[int, ...]  # sorted global detector indices
    mechs: Tuple[int, ...]  # sorted global mechanism indices in E_closed(C)
    syn_mask: int  # global bitmask of lit detectors in this island
    ticks: int  # number of ticks this island grew before stopping


@dataclass
class DecodeResult:
    """Output of decoding a single shot with (G + D_in)."""

    obs_pred: np.ndarray  # shape (num_observables,), uint8
    islands: List[Island]
    max_island_dets: int
    max_island_mechs: int
    total_island_dets: int
    total_island_mechs: int
    num_islands: int
    ticks: int
    min_logical_gap: float = float("inf")
    max_post_fail: float = 0.0
    mle_fallbacks: int = 0
    structural_zero: bool | None = None
    max_log_post_fail: float = -math.inf
    max_post_fail_exact: Fraction | None = None


def _in_span(mask: int, basis: Dict[int, int]) -> bool:
    r = mask
    while r:
        piv = r.bit_length() - 1
        b = basis.get(piv)
        if b is None:
            return False
        r ^= b
    return True


def _insert_basis(mask: int, basis: Dict[int, int]) -> bool:
    r = mask
    while r:
        piv = r.bit_length() - 1
        b = basis.get(piv)
        if b is None:
            basis[piv] = r
            return True
        r ^= b
    return False


class IslandGrowth:
    """Outer layer G: synchronous fractional cluster growth to local solvability."""

    def __init__(
        self,
        dem: DEMData,
        tau_mode: str = "degree",
        weight_scale: int = 4,
        extra_ticks: int = 0,
    ) -> None:
        self.dem = dem
        self.tau_mode = tau_mode
        self.extra_ticks = extra_ticks
        self.mech_bitmask: List[int] = []
        for d_tup in dem.mech_dets:
            m = 0
            for d in d_tup:
                m |= 1 << d
            self.mech_bitmask.append(m)

        llrs = dem.llrs
        w_min = float(np.min(llrs)) if len(llrs) > 0 else 1.0
        w_med = float(np.median(llrs)) if len(llrs) > 0 else 1.0

        self.thresholds = np.empty(dem.num_mechanisms, dtype=np.int32)
        for e, d_tup in enumerate(dem.mech_dets):
            deg = len(d_tup)
            # Boundary mechanisms (deg=1) have only one growing endpoint, so in
            # synchronous half-edge growth they require the same 2 half-steps as
            # crossing a weight-2 bulk edge (matching Delfosse-Nickerson UF).
            eff_deg = max(2, deg)
            if tau_mode == "degree":
                self.thresholds[e] = eff_deg
            elif tau_mode == "weighted":
                ratio = float(llrs[e]) / max(w_med, 1e-9)
                self.thresholds[e] = max(2, int(round(weight_scale * eff_deg * ratio)))
            elif tau_mode == "sqrt_weighted":
                ratio = float(np.sqrt(llrs[e] / max(w_min, 1e-9)))
                self.thresholds[e] = max(2, int(round(weight_scale * eff_deg * ratio)))
            elif tau_mode == "pure_llr":
                ratio = float(llrs[e]) / max(w_min, 1e-9)
                self.thresholds[e] = max(2, int(round(weight_scale * ratio)))
            else:
                raise ValueError(f"Unknown tau_mode: {tau_mode}")

        # On feasible syndromes the reference growth admits at least one new
        # mechanism per block of Tmax ticks until every island is solvable.
        self.default_tick_limit = (
            len(self.thresholds) * max(map(int, self.thresholds), default=0)
            if tau_mode == "degree" and extra_ticks == 0 else 500
        )

    def grow(self, syndrome: np.ndarray, max_ticks: Optional[int] = None) -> Tuple[List[Island], int]:
        """Run strictly local synchronous growth G on a detector syndrome vector."""
        if max_ticks is None:
            max_ticks = self.default_tick_limit
        lit = np.nonzero(syndrome)[0]
        if len(lit) == 0:
            return [], 0

        det_mechs = self.dem.det_mechs
        mech_dets = self.dem.mech_dets
        mech_bitmask = self.mech_bitmask
        thresholds = self.thresholds

        # Union-Find over touched detectors
        parent: Dict[int, int] = {}
        # Cluster data keyed by root detector id
        c_dets: Dict[int, Set[int]] = {}
        c_mechs: Dict[int, Set[int]] = {}
        c_syn: Dict[int, int] = {}
        c_basis: Dict[int, Dict[int, int]] = {}
        c_active: Dict[int, bool] = {}
        c_ticks: Dict[int, int] = {}
        c_extra_done: Dict[int, int] = {}
        extra_ticks = self.extra_ticks

        def find(x: int) -> int:
            while parent[x] != x:
                parent[x] = parent[parent[x]]
                x = parent[x]
            return x

        def ensure_det(d: int, is_lit: bool = False) -> int:
            if d in parent:
                return find(d)
            parent[d] = d
            c_dets[d] = {d}
            c_mechs[d] = set()
            c_syn[d] = (1 << d) if is_lit else 0
            c_basis[d] = {}
            c_active[d] = is_lit
            c_ticks[d] = 0
            c_extra_done[d] = 0
            return d

        def union(a: int, b: int) -> int:
            ra, rb = find(a), find(b)
            if ra == rb:
                return ra
            if len(c_dets[ra]) < len(c_dets[rb]):
                ra, rb = rb, ra
            parent[rb] = ra
            c_dets[ra].update(c_dets.pop(rb))
            c_mechs[ra].update(c_mechs.pop(rb))
            c_syn[ra] ^= c_syn.pop(rb)
            b_small = c_basis.pop(rb)
            b_big = c_basis[ra]
            for col in b_small.values():
                _insert_basis(col, b_big)
            c_ticks[ra] = max(c_ticks[ra], c_ticks.pop(rb))
            c_active.pop(rb, None)
            # Absorbing another component does not grant another dilation budget.
            c_extra_done[ra] = max(c_extra_done[ra], c_extra_done.pop(rb))
            c_active[ra] = True
            return ra

        # Initialize one active cluster per lit detector
        active_roots: Set[int] = set()
        for d in lit:
            di = int(d)
            r = ensure_det(di, is_lit=True)
            active_roots.add(r)

        mech_sum: Dict[int, int] = {}
        admitted: Set[int] = set()
        tick = 0

        while active_roots and tick < max_ticks:
            tick += 1
            newly_admitted: List[int] = []

            # Step 1: every detector in an active cluster increments its clock by 1
            for r in list(active_roots):
                c_ticks[r] = tick
                for d in c_dets[r]:
                    for e in det_mechs[d]:
                        if e in admitted:
                            continue
                        ns = mech_sum.get(e, 0) + 1
                        mech_sum[e] = ns
                        if ns >= thresholds[e]:
                            admitted.add(e)
                            newly_admitted.append(e)

            touched_roots: Set[int] = set()
            if newly_admitted:
                # Step 2: merge clusters touched by newly admitted mechanisms
                touched_roots_raw: Set[int] = set()
                for e in newly_admitted:
                    ds = mech_dets[e]
                    r0 = ensure_det(ds[0], is_lit=False)
                    for d in ds[1:]:
                        r_other = ensure_det(d, is_lit=False)
                        r0 = union(r0, r_other)
                    c_mechs[r0].add(e)
                    _insert_basis(mech_bitmask[e], c_basis[r0])
                    touched_roots_raw.add(r0)
                touched_roots = {find(r) for r in touched_roots_raw}
            elif extra_ticks == 0:
                continue

            # Step 3: re-check local solvability on all active or touched clusters
            new_active: Set[int] = set()
            for rr in {find(r) for r in active_roots | touched_roots}:
                if _in_span(c_syn[rr], c_basis[rr]):
                    if c_extra_done[rr] >= extra_ticks:
                        c_active[rr] = False
                    else:
                        c_extra_done[rr] += 1
                        c_active[rr] = True
                        new_active.add(rr)
                else:
                    c_extra_done[rr] = 0
                    c_active[rr] = True
                    new_active.add(rr)
            active_roots = new_active

        if active_roots:
            raise RuntimeError(f"Island growth exceeded {max_ticks} ticks with active islands")

        # Collect final islands and close E_final(C) = {e : partial(e) subseteq D(C)}
        # strictly within each frozen island (preserves exact canonical recomposition).
        islands: List[Island] = []
        for r in sorted(c_dets.keys()):
            if c_syn[r] == 0 and len(c_mechs[r]) == 0:
                continue
            dset = c_dets[r]
            mset = set(c_mechs[r])
            seen: Set[int] = set(mset)
            for d in dset:
                for e in det_mechs[d]:
                    if e in seen:
                        continue
                    seen.add(e)
                    if all(dd in dset for dd in mech_dets[e]):
                        mset.add(e)
            islands.append(
                Island(
                    dets=tuple(sorted(dset)),
                    mechs=tuple(sorted(mset)),
                    syn_mask=c_syn[r],
                    ticks=c_ticks[r],
                )
            )
        return islands, tick


# ---------------------------------------------------------------------------
# Inner decoders D_in (strictly restricted to one island)
# ---------------------------------------------------------------------------


def _build_local_problem(
    dem: DEMData, island: Island
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Return dense H_loc (m, n), s_loc (m,), probs_loc (n,), llrs_loc (n,)."""
    det_to_idx = {d: i for i, d in enumerate(island.dets)}
    m = len(island.dets)
    n = len(island.mechs)
    H = np.zeros((m, n), dtype=np.uint8)
    for j, e in enumerate(island.mechs):
        for d in dem.mech_dets[e]:
            H[det_to_idx[d], j] = 1
    s = np.array(
        [(island.syn_mask >> d) & 1 for d in island.dets],
        dtype=np.uint8,
    )
    mech_arr = np.array(island.mechs, dtype=np.int64)
    probs = dem.probs[mech_arr]
    llrs = dem.llrs[mech_arr]
    return H, s, probs, llrs


def _solve_gf2_particular_and_nullspace(
    H: np.ndarray, s: np.ndarray
) -> Tuple[Optional[np.ndarray], np.ndarray]:
    """Solve H x = s (mod 2) and return (x0, null_basis) where null_basis has shape (d_null, n)."""
    m, n = H.shape
    aug = np.hstack([H.copy(), s.reshape(-1, 1)]).astype(np.uint8)
    pivots: List[int] = []
    r = 0
    for c in range(n):
        if r >= m:
            break
        piv = -1
        for i in range(r, m):
            if aug[i, c]:
                piv = i
                break
        if piv == -1:
            continue
        if piv != r:
            aug[[r, piv]] = aug[[piv, r]]
        rows = np.nonzero(aug[:, c])[0]
        for i in rows:
            if i != r:
                aug[i] ^= aug[r]
        pivots.append(c)
        r += 1

    # Check consistency
    if np.any(aug[r:, n]):
        return None, np.zeros((0, n), dtype=np.uint8)

    x0 = np.zeros(n, dtype=np.uint8)
    for row_idx, pcol in enumerate(pivots):
        x0[pcol] = aug[row_idx, n]

    piv_set = set(pivots)
    free_cols = [c for c in range(n) if c not in piv_set]
    null_basis = np.zeros((len(free_cols), n), dtype=np.uint8)
    for idx, fc in enumerate(free_cols):
        null_basis[idx, fc] = 1
        for row_idx, pcol in enumerate(pivots):
            if aug[row_idx, fc]:
                null_basis[idx, pcol] = 1
    return x0, null_basis


def _build_local_sparse(
    dem: DEMData, island: Island
) -> Tuple[sp.csc_matrix, np.ndarray, np.ndarray, np.ndarray]:
    """Return sparse H_loc (m, n), s_loc (m,), probs_loc (n,), llrs_loc (n,)."""
    det_to_idx = {d: i for i, d in enumerate(island.dets)}
    m = len(island.dets)
    n = len(island.mechs)
    rows: List[int] = []
    cols: List[int] = []
    for j, e in enumerate(island.mechs):
        for d in dem.mech_dets[e]:
            rows.append(det_to_idx[d])
            cols.append(j)
    H_csc = sp.csc_matrix(
        (np.ones(len(rows), dtype=np.uint8), (rows, cols)),
        shape=(m, n),
        dtype=np.uint8,
    )
    s = np.array(
        [(island.syn_mask >> d) & 1 for d in island.dets],
        dtype=np.uint8,
    )
    mech_arr = np.array(island.mechs, dtype=np.int64)
    probs = dem.probs[mech_arr]
    llrs = dem.llrs[mech_arr]
    return H_csc, s, probs, llrs


def inner_lsd_solve(dem: DEMData, island: Island) -> np.ndarray:
    """Order-0 local LSD using prior LLRs (greedy lowest-LLR pivot basis, zero BP)."""
    n = len(island.mechs)
    if n == 0:
        return np.zeros(0, dtype=np.uint8)
    if n == 1:
        return np.ones(1, dtype=np.uint8) if island.syn_mask != 0 else np.zeros(1, dtype=np.uint8)

    mech_arr = np.array(island.mechs, dtype=np.int64)
    llrs = dem.llrs[mech_arr]
    order = np.argsort(llrs, kind="stable")

    # Fast bitmask GF(2) column-pivoting in ascending LLR order
    # Each basis entry stores (reduced_syndrome_mask, combination_mask_in_local_indices)
    basis: Dict[int, Tuple[int, int]] = {}
    for pos in order:
        j = int(pos)
        e = island.mechs[j]
        col = 0
        for d in dem.mech_dets[e]:
            col |= 1 << d
        comb = 1 << j
        while col:
            piv = col.bit_length() - 1
            entry = basis.get(piv)
            if entry is None:
                basis[piv] = (col, comb)
                break
            col ^= entry[0]
            comb ^= entry[1]

    # Reduce syn_mask against basis
    r = island.syn_mask
    sol_comb = 0
    while r:
        piv = r.bit_length() - 1
        entry = basis.get(piv)
        if entry is None:
            return np.zeros(n, dtype=np.uint8)
        r ^= entry[0]
        sol_comb ^= entry[1]

    x = np.zeros(n, dtype=np.uint8)
    while sol_comb:
        lsb = sol_comb & -sol_comb
        x[lsb.bit_length() - 1] = 1
        sol_comb ^= lsb
    return x


def inner_bp_lsd_solve(
    dem: DEMData, island: Island, bp_iters: int = 30, lsd_order: int = 0
) -> np.ndarray:
    """Island-local BP+LSD restricted strictly to the island subgraph."""
    n = len(island.mechs)
    if n == 0:
        return np.zeros(0, dtype=np.uint8)
    if n == 1:
        return np.ones(1, dtype=np.uint8) if island.syn_mask != 0 else np.zeros(1, dtype=np.uint8)
    H_csc, s, probs, _ = _build_local_sparse(dem, island)
    dec = ldpc.BpLsdDecoder(
        H_csc,
        error_channel=probs.tolist(),
        max_iter=bp_iters,
        bp_method="minimum_sum",
        ms_scaling_factor=0.625,
        schedule="parallel",
        lsd_order=lsd_order,
    )
    return dec.decode(s).astype(np.uint8)


def inner_mle_solve(
    dem: DEMData,
    island: Island,
    enum_nullity_cap: int = 12,
    milp_mech_cap: int = 80,
) -> Tuple[np.ndarray, float, bool]:
    """Exact Most-Likely-Error solver inside an island.

    Returns (x_local, logical_gap, used_fallback).
    logical_gap is computed exactly when nullity <= enum_nullity_cap (inf if no
    other logical class is reachable inside the island).
    """
    n = len(island.mechs)
    m_det = len(island.dets)
    if n == 0:
        return np.zeros(0, dtype=np.uint8), float("inf"), False
    if n == 1:
        return (
            np.ones(1, dtype=np.uint8) if island.syn_mask != 0 else np.zeros(1, dtype=np.uint8),
            float("inf"),
            False,
        )
    if n > milp_mech_cap and (n - m_det) > enum_nullity_cap:
        return inner_bp_lsd_solve(dem, island), float("nan"), True

    H, s, _, llrs = _build_local_problem(dem, island)

    # Order columns by ascending LLR first so x0 is already a strong feasible solution
    order = np.argsort(llrs, kind="stable")
    H_ord = H[:, order]
    llrs_ord = llrs[order]
    x0, null_basis = _solve_gf2_particular_and_nullspace(H_ord, s)
    if x0 is None:
        return np.zeros(n, dtype=np.uint8), float("inf"), True

    d_null = null_basis.shape[0]
    if d_null == 0:
        x = np.zeros(n, dtype=np.uint8)
        x[order] = x0
        return x, float("inf"), False

    if d_null <= enum_nullity_cap:
        # Vectorized exact enumeration over all 2^d_null local solutions
        num_sols = 1 << d_null
        coeffs = ((np.arange(num_sols, dtype=np.uint32)[:, None] >> np.arange(d_null, dtype=np.uint32)) & 1).astype(np.uint8)
        # sols: (num_sols, n)
        sols = ((coeffs @ null_basis) & 1) ^ x0[None, :]
        costs = sols @ llrs_ord
        best_idx = int(np.argmin(costs))
        best_cost = float(costs[best_idx])

        # Compute exact local logical gap across distinct observable classes
        mech_arr_ord = np.array(island.mechs, dtype=np.int64)[order]
        obs_masks = dem.mech_obs[mech_arr_ord]
        # Compute observable mask for each solution
        sol_obs = np.zeros(num_sols, dtype=np.uint64)
        for j in range(n):
            om = obs_masks[j]
            if om != 0:
                sol_obs ^= np.where(sols[:, j] != 0, om, np.uint64(0))
        best_obs = sol_obs[best_idx]
        diff_mask = sol_obs != best_obs
        if np.any(diff_mask):
            gap = float(np.min(costs[diff_mask]) - best_cost)
        else:
            gap = float("inf")

        x = np.zeros(n, dtype=np.uint8)
        x[order] = sols[best_idx]
        return x, gap, False

    if n <= milp_mech_cap:
        # Exact MILP via HiGHS: min llrs @ x s.t. H x - 2 z = s, x in {0,1}, z in Z>=0
        m = H.shape[0]
        c_vec = np.concatenate([llrs, np.zeros(m, dtype=np.float64)])
        # Build sparse constraint matrix [H, -2 I_m]
        A_eq = sp.hstack(
            [sp.csc_matrix(H.astype(np.float64)), -2.0 * sp.eye(m, format="csc")],
            format="csc",
        )
        b_eq = s.astype(np.float64)
        max_z = np.floor(np.sum(H, axis=1) / 2.0)
        lb = np.zeros(n + m, dtype=np.float64)
        ub = np.concatenate([np.ones(n, dtype=np.float64), max_z])
        integrality = np.ones(n + m, dtype=np.int8)
        res = opt.milp(
            c=c_vec,
            integrality=integrality,
            bounds=opt.Bounds(lb, ub),
            constraints=opt.LinearConstraint(A_eq, b_eq, b_eq),
            options={"presolve": True},
        )
        if res.success and res.x is not None:
            x_sol = np.rint(res.x[:n]).astype(np.uint8) & 1
            if np.array_equal((H @ x_sol) & 1, s):
                return x_sol, float("nan"), False

    # Fallback strictly local to the island
    return inner_bp_lsd_solve(dem, island), float("nan"), True


def logical_class(bits, marks):
    return int(np.bitwise_xor.reduce(marks[bits.astype(bool)], initial=np.uint64(0)))


def _log_ratio(a, b):
    """Log of a ratio of positive integers, including very large exact weights."""
    if 2 * a >= b and a <= 2 * b:
        return math.log1p((a - b) / b)
    shift = a.bit_length() - b.bit_length()
    scaled = a / (b << shift) if shift >= 0 else (a << -shift) / b
    return math.log(scaled) + shift * math.log(2.0)


def _display_probability(exact):
    """Binary64 score that preserves zero and the inclusive 1/1000 decision."""
    rounded = float(exact)
    if rounded == 0 and exact:
        return math.ulp(0.0)
    if rounded == float(POSTERIOR_CUT) and exact > POSTERIOR_CUT:
        return math.nextafter(rounded, math.inf)
    return rounded


def _mlc_decision(dem, island, enum_nullity_cap=12, milp_mech_cap=120):
    """Return an original-order representative, gap, displayed risk, rank flag and exact risk."""
    n = len(island.mechs)

    def fallback():
        x, gap, _ = inner_mle_solve(dem, island, enum_nullity_cap=0, milp_mech_cap=milp_mech_cap)
        return x, gap, math.nan, None, None

    if n - len(island.dets) > enum_nullity_cap:
        return fallback()
    H, syndrome, priors, llrs = _build_local_problem(dem, island)
    order = np.argsort(llrs, kind="stable")
    H, priors = H[:, order], priors[order]
    first, kernel = _solve_gf2_particular_and_nullspace(H, syndrome)
    if first is None:
        return np.zeros(n, dtype=np.uint8), math.inf, 1.0, None, None
    if len(kernel) > enum_nullity_cap:
        return fallback()

    marks = dem.mech_obs[np.asarray(island.mechs, dtype=int)[order]]
    fixed = (priors == 0) | (priors == 1)
    fixed_values = priors[fixed].astype(np.uint8)
    if fixed.any():
        # Restrict the positive-probability affine space; both offsets matter.
        residual = syndrome ^ ((H[:, fixed] @ fixed_values) & 1)
        first, kernel = _solve_gf2_particular_and_nullspace(H[:, ~fixed], residual)
        if first is None:
            raise ValueError("The syndrome has zero probability under the decision prior.")
    free_marks = marks[~fixed]
    offset = logical_class(fixed_values, marks[fixed])
    directions = [logical_class(v, free_marks) for v in kernel]
    structural_zero = not any(directions)  # The logical map annihilates a GF(2) kernel basis.

    coeffs = ((np.arange(1 << len(kernel))[:, None] >> np.arange(len(kernel))) & 1).astype(np.uint8)
    solutions = first ^ ((coeffs @ kernel) & 1)
    classes = np.full(len(solutions), logical_class(first, free_marks) ^ offset, dtype=np.uint64)
    for j, direction in enumerate(directions):
        classes[coeffs[:, j] != 0] ^= np.uint64(direction)

    # Binary64 priors are input data. Convert them to integers before summing any class.
    weights = np.ones(len(solutions), dtype=object)
    for bits, prior in zip(solutions.T, priors[~fixed], strict=True):
        if np.any(bits != bits[0]):
            a, b = float(prior).as_integer_ratio()
            weights *= np.where(bits != 0, np.array(a, dtype=object), np.array(b - a, dtype=object))
    masses = {int(c): int(sum(weights[classes == c])) for c in np.unique(classes)}
    winner = max(masses, key=masses.get)  # Ascending class masks break exact ties.
    rivals = sum(mass for c, mass in masses.items() if c != winner)
    assert (rivals == 0) == structural_zero
    exact = Fraction(rivals, masses[winner] + rivals)
    gap = math.inf if structural_zero else _log_ratio(masses[winner], rivals)

    eligible = np.flatnonzero(classes == winner)
    rep = int(eligible[np.argmax(weights[eligible])])
    ordered = np.empty(n, dtype=np.uint8)
    ordered[fixed], ordered[~fixed] = fixed_values, solutions[rep]
    x = np.empty_like(ordered)
    x[order] = ordered
    return x, gap, _display_probability(exact), structural_zero, exact


def inner_mlc_solve(dem, island, enum_nullity_cap=12, milp_mech_cap=120):
    """Original public tuple, with exact class selection and a threshold-safe displayed risk."""
    x, gap, risk, rank_zero, _ = _mlc_decision(dem, island, enum_nullity_cap, milp_mech_cap)
    return x, gap, risk, rank_zero is None


class IslandDecoder:
    """Full two-layer decoder (G + D_in) on a DEM."""

    def __init__(
        self,
        dem: DEMData,
        inner: str = "bp_lsd",
        tau_mode: str = "degree",
        weight_scale: int = 4,
        extra_ticks: int = 0,
        bp_iters: int = 30,
        lsd_order: int = 0,
        milp_mech_cap: int = 120,
    ) -> None:
        self.dem = dem
        self.inner = inner
        self.growth = IslandGrowth(
            dem, tau_mode=tau_mode, weight_scale=weight_scale, extra_ticks=extra_ticks
        )
        self.bp_iters = bp_iters
        self.lsd_order = lsd_order
        self.milp_mech_cap = milp_mech_cap

    def decode_shot(
        self, syndrome: np.ndarray, islands_precomputed: Optional[Tuple[List[Island], int]] = None
    ) -> DecodeResult:
        if islands_precomputed is None:
            islands, ticks = self.growth.grow(syndrome)
        else:
            islands, ticks = islands_precomputed

        obs_pred = np.zeros(self.dem.num_observables, dtype=np.uint8)
        if not islands:
            return DecodeResult(
                obs_pred=obs_pred,
                islands=[],
                max_island_dets=0,
                max_island_mechs=0,
                total_island_dets=0,
                total_island_mechs=0,
                num_islands=0,
                ticks=ticks,
                structural_zero=True if self.inner == "mlc" else None,
                max_post_fail_exact=Fraction(0) if self.inner == "mlc" else None,
            )

        max_d = 0
        max_m = 0
        tot_d = 0
        tot_m = 0
        min_gap = float("inf")
        max_pfail = 0.0
        structural_zero = True
        max_exact = Fraction(0)
        fallbacks = 0

        for isl in islands:
            nd = len(isl.dets)
            nm = len(isl.mechs)
            if nd > max_d:
                max_d = nd
            if nm > max_m:
                max_m = nm
            tot_d += nd
            tot_m += nm

            if self.inner == "lsd":
                x_loc = inner_lsd_solve(self.dem, isl)
            elif self.inner == "bp_lsd":
                x_loc = inner_bp_lsd_solve(
                    self.dem, isl, bp_iters=self.bp_iters, lsd_order=self.lsd_order
                )
            elif self.inner == "mle":
                x_loc, gap, fb = inner_mle_solve(
                    self.dem, isl, milp_mech_cap=self.milp_mech_cap
                )
                if fb:
                    fallbacks += 1
                if np.isnan(gap) or gap < min_gap:
                    min_gap = gap
            elif self.inner == "mlc":
                x_loc, gap, pfail, rank_zero, exact = _mlc_decision(
                    self.dem, isl, milp_mech_cap=self.milp_mech_cap
                )
                if exact is None:
                    fallbacks += 1
                else:
                    max_exact = max(max_exact, exact)
                structural_zero &= rank_zero is True
                if np.isnan(gap) or gap < min_gap:
                    min_gap = gap
                if np.isnan(pfail):
                    max_pfail = float("nan")
                elif not np.isnan(max_pfail) and pfail > max_pfail:
                    max_pfail = pfail
            else:
                raise ValueError(f"Unknown inner decoder: {self.inner}")

            # Accumulate observable flips strictly from this island
            nz = np.nonzero(x_loc)[0]
            for j in nz:
                e = isl.mechs[int(j)]
                obs_pred ^= self.dem.obs_matrix[:, e]

        return DecodeResult(
            obs_pred=obs_pred,
            islands=islands,
            max_island_dets=max_d,
            max_island_mechs=max_m,
            total_island_dets=tot_d,
            total_island_mechs=tot_m,
            num_islands=len(islands),
            ticks=ticks,
            min_logical_gap=min_gap,
            max_post_fail=max_pfail,
            mle_fallbacks=fallbacks,
            max_log_post_fail=(-float(np.logaddexp(0.0, min_gap)) if self.inner == "mlc" and not fallbacks
                               else math.nan if fallbacks else -math.inf),
            structural_zero=structural_zero if self.inner == "mlc" and not fallbacks else None,
            max_post_fail_exact=max_exact if self.inner == "mlc" and not fallbacks else None,
        )


def verify_canonical_recomposition(
    dem: DEMData,
    tau_mode: str = "degree",
    extra_ticks: int = 0,
    inners: Sequence[str] = ("lsd", "bp_lsd", "mle", "mlc"),
    num_trials: int = 100,
    seed: int = 20261128,
) -> Dict[str, int]:
    """Empirically verify exact canonical recomposition for (G + D_in).

    Samples pairs of fault histories whose final detector supports Y_1, Y_2 are
    compatible (no mechanism touches both Y_1 and Y_2), then checks that:
      1. G(s1 ^ s2) == G(s1) disjoint-union G(s2) (exact same islands!), and
      2. obs_pred(s1 ^ s2) == obs_pred(s1) ^ obs_pred(s2) for EVERY inner decoder!
    """
    rng = np.random.default_rng(seed)
    growth = IslandGrowth(dem, tau_mode=tau_mode, extra_ticks=extra_ticks)
    decoders = {
        name: IslandDecoder(dem, inner=name, tau_mode=tau_mode, extra_ticks=extra_ticks)
        for name in inners
    }

    # Build K1 adjacency for compatibility test: two detectors adjacent if sharing a mechanism
    adj: List[Set[int]] = [set() for _ in range(dem.num_detectors)]
    for d_tup in dem.mech_dets:
        for d in d_tup:
            adj[d].update(d_tup)

    def compatible(y1: Set[int], y2: Set[int]) -> bool:
        if not y1.isdisjoint(y2):
            return False
        for d in y1:
            if not adj[d].isdisjoint(y2):
                return False
        return True

    tested = 0
    mismatches = 0
    attempts = 0
    while tested < num_trials and attempts < num_trials * 20:
        attempts += 1
        # Sample 1-3 random mechanisms for E1 and 1-3 for E2
        k1 = int(rng.integers(1, 4))
        k2 = int(rng.integers(1, 4))
        e1 = rng.choice(dem.num_mechanisms, size=k1, replace=False)
        e2 = rng.choice(dem.num_mechanisms, size=k2, replace=False)

        s1 = np.zeros(dem.num_detectors, dtype=np.uint8)
        for e in e1:
            for d in dem.mech_dets[int(e)]:
                s1[d] ^= 1
        s2 = np.zeros(dem.num_detectors, dtype=np.uint8)
        for e in e2:
            for d in dem.mech_dets[int(e)]:
                s2[d] ^= 1

        isl1, t1 = growth.grow(s1)
        isl2, t2 = growth.grow(s2)
        if not isl1 or not isl2:
            continue
        y1 = {d for isl in isl1 for d in isl.dets}
        y2 = {d for isl in isl2 for d in isl.dets}
        if not compatible(y1, y2):
            continue

        tested += 1
        s12 = s1 ^ s2
        isl12, t12 = growth.grow(s12)

        sig_union = sorted((isl.dets, isl.mechs, isl.syn_mask) for isl in isl1 + isl2)
        sig_joint = sorted((isl.dets, isl.mechs, isl.syn_mask) for isl in isl12)
        if sig_union != sig_joint:
            mismatches += 1
            continue

        for name, dec in decoders.items():
            r1 = dec.decode_shot(s1, islands_precomputed=(isl1, t1))
            r2 = dec.decode_shot(s2, islands_precomputed=(isl2, t2))
            r12 = dec.decode_shot(s12, islands_precomputed=(isl12, t12))
            if not np.array_equal(r12.obs_pred, r1.obs_pred ^ r2.obs_pred):
                mismatches += 1

    return {"tested_compatible_pairs": tested, "mismatches": mismatches}
