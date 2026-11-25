"""Finite-State Markov Channel (FSMC) scenario generator for the RAW/DetNet simulation.

Drop-in replacement for Generate_Fade_Scenario: same call shape, same return shape
    ebno_schedule (list[float], one Eb/N0 per cycle), scenario_info (dict)

Model: birth-death chain over ordered states (0 = Good ... K-1 = worst). Each state has an
Eb/N0 offset in dB relative to nominal. Transitions only go to adjacent states (the usual
FSMC assumption for slowly varying fading). The chain is parameterised by the MEAN DWELL
TIME (in cycles) of each state, which is easy to reason about and to calibrate:
    P(stay in k) = 1 - 1/dwell[k]
    the leave probability is split between k-1 and k+1 (all of it goes inward at the ends).

Usage:
    fsmc = FSMCConfig()                       # defaults: Good / Degraded / Bad
    sched, info = Generate_FSMC_Scenario(rng, nominal_ebno=8.0, num_cycles=40, config=fsmc)
"""
from dataclasses import dataclass, field
import numpy as np


@dataclass
class FSMCConfig:
    names: tuple = ("Good", "Degraded", "Bad")
    # Eb/N0 penalty (dB, subtracted from nominal). Defaults sit inside the calibrated
    # fade_penalty_range (2-6 dB) of the old generator.
    penalty_db: tuple = (0.0, 3.0, 6.0)
    # Mean sojourn time per state, in cycles (1 cycle = 2 slots).
    dwell_cycles: tuple = (12.0, 4.0, 3.0)
    # Split of the leave probability between the lower (better) and higher (worse) neighbour
    # for interior states: fraction going toward the WORSE state.
    p_worse_interior: float = 0.5
    initial_state: object = "stationary"   # "stationary", or a state index

    def __post_init__(self):
        k = len(self.names)
        assert len(self.penalty_db) == k and len(self.dwell_cycles) == k
        assert all(d >= 1.0 for d in self.dwell_cycles), "dwell must be >= 1 cycle"

    @property
    def num_states(self):
        return len(self.names)

    def transition_matrix(self):
        k = self.num_states
        P = np.zeros((k, k))
        for i in range(k):
            leave = 1.0 / self.dwell_cycles[i]
            P[i, i] = 1.0 - leave
            if i == 0:
                P[i, 1] = leave
            elif i == k - 1:
                P[i, k - 2] = leave
            else:
                P[i, i + 1] = leave * self.p_worse_interior
                P[i, i - 1] = leave * (1.0 - self.p_worse_interior)
        return P

    def stationary(self):
        P = self.transition_matrix()
        w, v = np.linalg.eig(P.T)
        pi = np.real(v[:, np.argmin(np.abs(w - 1.0))])
        return pi / pi.sum()

    def mean_penalty_db(self):
        return float(self.stationary() @ np.array(self.penalty_db))


def _runs(mask):
    """(start, length) of each maximal run of True in a boolean array."""
    out, i, n = [], 0, len(mask)
    while i < n:
        if mask[i]:
            j = i
            while j < n and mask[j]:
                j += 1
            out.append((i, j - i))
            i = j
        else:
            i += 1
    return out


def Generate_FSMC_Scenario(rng, nominal_ebno=8.0, num_cycles=20, config=None):
    """Sample one FSMC trajectory. rng must be a numpy Generator (reproducible by seed).

    Returns (ebno_schedule, scenario_info). scenario_info keeps the old keys
    (fade_start, fade_duration, fade_penalty) so existing metric code runs, defined as the
    LONGEST run of non-Good cycles; it also carries the full state sequence and the set of
    all degraded cycles, which is the right basis for "in-fade" metrics under an FSMC.
    """
    cfg = config if config is not None else FSMCConfig()
    P = cfg.transition_matrix()
    k = cfg.num_states

    if cfg.initial_state == "stationary":
        s = int(rng.choice(k, p=cfg.stationary()))
    else:
        s = int(cfg.initial_state)

    states = np.empty(num_cycles, dtype=int)
    for c in range(num_cycles):
        states[c] = s
        s = int(rng.choice(k, p=P[s]))

    penalty = np.array(cfg.penalty_db)[states]
    ebno_schedule = [float(nominal_ebno - p) for p in penalty]

    degraded = states > 0
    runs = _runs(degraded)
    if runs:
        start, length = max(runs, key=lambda r: r[1])
        fade_penalty = float(penalty[start:start + length].mean())
    else:
        start, length, fade_penalty = 0, 0, 0.0

    info = {
        # backward-compatible keys
        "fade_start": int(start),
        "fade_duration": int(length),
        "fade_penalty": fade_penalty,
        # FSMC-specific
        "states": states,
        "state_names": cfg.names,
        "degraded_cycles": set(int(i) for i in np.flatnonzero(degraded)),
        "fraction_degraded": float(degraded.mean()),
        "num_fade_events": len(runs),
    }
    return ebno_schedule, info


if __name__ == "__main__":
    # Self-test: long run -> empirical occupancy and dwell times vs theory.
    cfg = FSMCConfig()
    rng = np.random.default_rng(0)
    N = 400_000
    _, info = Generate_FSMC_Scenario(rng, num_cycles=N, config=cfg)
    st = info["states"]
    pi = cfg.stationary()
    emp = np.bincount(st, minlength=cfg.num_states) / N
    print("P matrix:\n", np.round(cfg.transition_matrix(), 4))
    print(f"{'state':<9}{'stationary':>11}{'empirical':>11}{'dwell(theory)':>15}{'dwell(emp)':>12}")
    for i, name in enumerate(cfg.names):
        runs = _runs(st == i)
        emp_dwell = np.mean([l for _, l in runs])
        print(f"{name:<9}{pi[i]:>11.4f}{emp[i]:>11.4f}{cfg.dwell_cycles[i]:>15.2f}{emp_dwell:>12.2f}")
    print(f"mean penalty (theory) {cfg.mean_penalty_db():.3f} dB; "
          f"empirical {np.array(cfg.penalty_db)[st].mean():.3f} dB")
