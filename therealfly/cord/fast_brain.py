"""
Fast CPU sparse-gather connectome simulator with synaptic decay and conduction delay.

Why this exists:
`flysim.FlyBrain` (and `flysim_gpu.FlyBrainGPU`) model synapses as instantaneous
voltage jumps (`v += w_ji` at step `t`) with zero delay and zero synaptic decay,
which causes the 165,122-neuron CNS to ignite into global 45.5 Hz / 125 Hz
oscillations under sustained VNC drive. Shiu et al. (2024, Nature 634:210)
and Pugliese et al. (2025) instead use:
  - synaptic time constant `tau_syn = 5.0 ms`: `dg/dt = -g / tau_syn`, `g += w_ji`
  - conduction delay `T_dly = 1.8 ms` (9 steps of 0.2 ms)
  - membrane integration: `dv/dt = (v_rest - v + g) / tau_m`

This module implements that exact dynamics using sparse CSC column-gathering over
only the neurons that fired (matching `flysim.FlyBrain` bit-for-bit when switches
are off, and keeping CPU closed-loop simulation fast when VNC firing is bounded).
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import scipy.sparse as sp

from therealfly.data import FLYBRAIN_ROOT

if str(FLYBRAIN_ROOT) not in sys.path:
    sys.path.append(str(FLYBRAIN_ROOT))

from flysim import BUILD as FLYBRAIN_BUILD, Params  # noqa: E402


class FlyBrainBio:
    """
    Connectome LIF simulator supporting synaptic delay (`delay_ms`), exponential
    synaptic current decay (`syn_tau_ms`), and optional global weight scaling (`w_scale`).

    When `delay_ms == 0` and `syn_tau_ms is None` and `w_scale == 1.0`, every step
    executes the exact `flysim.FlyBrain` arithmetic.
    """

    def __init__(
        self,
        graph_path: Path = FLYBRAIN_BUILD / "graph.npz",
        p: Params = Params(),
        delay_ms: float = 0.0,
        syn_tau_ms: float | None = None,
        w_scale: float = 1.0,
    ):
        z = np.load(graph_path, allow_pickle=False)
        W = sp.csr_matrix(
            (z["data"], z["indices"], z["indptr"]),
            shape=tuple(z["shape"]),
        ).tocsc()

        self.W = W
        self.indptr = W.indptr
        self.indices = W.indices
        self.wdata = W.data.astype(np.float32)
        self.n = W.shape[0]
        self.bodies = z["bodies"]
        self.types = z["types"].astype(str)
        self.superclass = z["superclass"].astype(str)
        self.subclass = z["subclass"].astype(str)
        self.receptor = z["receptor"].astype(str)
        self.fru = z["fru"].astype(str)
        self.nt = z["nt"].astype(str)
        self.p = p

        self.type_names, self.type_code = np.unique(self.types, return_inverse=True)
        self.n_types = len(self.type_names)
        self.body_to_i = {int(b): i for i, b in enumerate(self.bodies)}
        self.decay = np.float32(np.exp(-p.dt / p.tau_m))
        self.refr_steps = int(np.ceil(p.refractory / p.dt))

        self.delay_ms = delay_ms
        self.syn_tau_ms = syn_tau_ms
        self.w_scale = float(w_scale)

    @property
    def delay_ms(self) -> float:
        return self._delay_ms

    @delay_ms.setter
    def delay_ms(self, value: float | None) -> None:
        v = 0.0 if value is None else float(value)
        if v < 0.0:
            raise ValueError(f"delay_ms must be >= 0, not {v}")
        d = int(round(v / self.p.dt))
        if abs(d * self.p.dt - v) > 1e-9:
            raise ValueError(f"delay_ms={v} is not a whole multiple of dt={self.p.dt}")
        self._delay_ms = v
        self._delay_steps = d

    @property
    def delay_steps(self) -> int:
        return self._delay_steps

    @property
    def syn_tau_ms(self) -> float | None:
        return self._syn_tau_ms

    @syn_tau_ms.setter
    def syn_tau_ms(self, value: float | None) -> None:
        if value is None or float(value) == 0.0:
            self._syn_tau_ms = None
            self._syn_decay = np.float32(0.0)
        else:
            tau = float(value)
            if tau <= 0.0:
                raise ValueError(f"syn_tau_ms must be > 0 or None, not {tau}")
            self._syn_tau_ms = tau
            self._syn_decay = np.float32(np.exp(-self.p.dt / tau))

    def where(self, *, type_re=None, superclass=None, subclass=None, receptor=None, fru=None):
        import re
        m = np.ones(self.n, dtype=bool)
        if type_re is not None:
            rx = re.compile(type_re, re.I)
            m &= np.array([bool(rx.search(t)) for t in self.types])
        if superclass is not None:
            m &= np.isin(self.superclass, np.atleast_1d(superclass))
        if subclass is not None:
            m &= np.isin(self.subclass, np.atleast_1d(subclass))
        if receptor is not None:
            rx = re.compile(receptor, re.I)
            m &= np.array([bool(rx.search(t)) for t in self.receptor])
        if fru is not None:
            rx = re.compile(fru, re.I)
            m &= np.array([bool(rx.search(t)) for t in self.fru])
        return np.flatnonzero(m)

    def run(
        self,
        drive,
        steps: int,
        gains=None,
        record=None,
        seed: int = 0,
        spike_log: bool = False,
        state: dict | None = None,
    ) -> dict:
        p = self.p
        n = self.n
        d = self._delay_steps
        use_syn = self._syn_tau_ms is not None
        syn_decay = self._syn_decay
        g_to_v = np.float32(1.0 - float(self.decay))
        w_scale = np.float32(self.w_scale)

        if state is None:
            rng = np.random.default_rng(seed)
            v = np.full(n, p.v_rest, dtype=np.float32)
            refr = np.zeros(n, dtype=np.int32)
            ring = [np.zeros(0, dtype=np.float32) for _ in range(d)] if d else None
            g = np.zeros(n, dtype=np.float32) if use_syn else None
        else:
            v = np.array(state["v"], dtype=np.float32, copy=True)
            refr = np.array(state["refr"], dtype=np.int32, copy=True)
            if v.shape != (n,) or refr.shape != (n,):
                raise ValueError(f"state is for {v.shape[0]} neurons, this brain has {n}")
            rng = np.random.default_rng()
            rng.bit_generator.state = state["rng"]
            if d:
                if "delay_ring" not in state:
                    raise ValueError("state lacks 'delay_ring' required by delay_ms > 0")
                arr = np.array(state["delay_ring"], dtype=np.float32, copy=True)
                if arr.shape != (d, n):
                    raise ValueError(f"state['delay_ring'] shape {arr.shape} != {(d, n)}")
                ring = [arr[i] for i in range(d)]
            else:
                ring = None
            if use_syn:
                if "syn_g" not in state:
                    raise ValueError("state lacks 'syn_g' required by syn_tau_ms > 0")
                g = np.array(state["syn_g"], dtype=np.float32, copy=True)
                if g.shape != (n,):
                    raise ValueError(f"state['syn_g'] shape {g.shape} != {(n,)}")
            else:
                g = None

        if gains is None:
            gain_per_neuron = np.ones(n, dtype=np.float32)
        else:
            gain_per_neuron = np.asarray(gains, dtype=np.float32)[self.type_code]

        if drive:
            idx_parts, p_parts = [], []
            for k, r in drive.items():
                ii = np.asarray(k, dtype=np.int64)
                rr = np.asarray(r, dtype=np.float32)
                if rr.ndim == 0:
                    rr = np.full(len(ii), float(rr), dtype=np.float32)
                elif len(rr) != len(ii):
                    raise ValueError(f"drive rates ({len(rr)}) do not match neurons ({len(ii)})")
                idx_parts.append(ii)
                p_parts.append(np.clip(rr * p.dt / 1000.0, 0.0, 1.0))
            ext_idx = np.concatenate(idx_parts) if idx_parts else np.zeros(0, dtype=np.int64)
            ext_p = np.concatenate(p_parts).astype(np.float32) if p_parts else np.zeros(0, dtype=np.float32)
        else:
            ext_idx = np.zeros(0, dtype=np.int64)
            ext_p = np.zeros(0, dtype=np.float32)

        record = record or {}
        counts = {k: np.zeros(len(v_), dtype=np.int64) for k, v_ in record.items()}
        rec_arrays = {k: np.asarray(v_, dtype=np.int64) for k, v_ in record.items()}
        total_spikes = 0
        ever = np.zeros(n, dtype=bool)
        log = [] if spike_log else None

        indptr = self.indptr
        indices = self.indices
        wdata = self.wdata
        thresh = p.v_thresh
        rest = p.v_rest
        reset = p.v_reset
        decay = self.decay
        refr_steps = self.refr_steps
        fired_mask = np.zeros(n, dtype=bool)

        for t in range(int(steps)):
            if use_syn:
                g *= syn_decay
                v = rest + (v - rest) * decay + g * g_to_v
            else:
                v = rest + (v - rest) * decay

            if len(ext_idx):
                hit = ext_idx[rng.random(len(ext_idx)) < ext_p]
                if len(hit):
                    v[hit] = thresh + 1.0

            v[refr > 0] = reset
            fired = np.flatnonzero((v >= thresh) & (refr <= 0))

            if spike_log:
                log.append(fired.astype(np.int32))

            if len(fired):
                total_spikes += len(fired)
                ever[fired] = True
                refr[fired] = refr_steps
                v[fired] = reset

                if rec_arrays:
                    fired_mask.fill(False)
                    fired_mask[fired] = True
                    for name, sel in rec_arrays.items():
                        counts[name] += fired_mask[sel]

            # Build synaptic input for step t (either immediate or from delay ring)
            if d:
                slot = t % d
                due_vec = ring[slot]
                cur_vec = np.zeros(n, dtype=np.float32)
                if len(fired):
                    cur_vec[fired] = gain_per_neuron[fired] * w_scale
                ring[slot] = cur_vec
                due = np.flatnonzero(due_vec)
                due_gain = due_vec[due]
            else:
                due = fired
                due_gain = gain_per_neuron[fired] * w_scale if len(fired) else np.zeros(0, dtype=np.float32)

            if len(due):
                starts = indptr[due]
                cnt = indptr[due + 1] - starts
                tot = int(cnt.sum())
                if tot:
                    off = np.repeat(starts - np.concatenate(([0], np.cumsum(cnt)[:-1])), cnt)
                    pos = off + np.arange(tot)
                    tgt = indices[pos]
                    val = wdata[pos] * np.repeat(due_gain, cnt)
                    add = np.bincount(tgt, weights=val, minlength=n).astype(np.float32)
                    if use_syn:
                        g += add
                    else:
                        v += add

            refr -= 1

        secs = steps * p.dt / 1000.0
        out = {k: c / secs for k, c in counts.items()}
        out["_total_hz"] = total_spikes / secs / n
        out["_spikes_per_sec"] = total_spikes / secs
        out["_fired"] = np.flatnonzero(ever)
        out["_mean_mv"] = float(v.mean())

        next_state = {
            "v": v,
            "refr": refr,
            "rng": rng.bit_generator.state,
        }
        if d:
            shift = int(steps) % d
            ordered = ring[shift:] + ring[:shift]
            next_state["delay_ring"] = np.stack(ordered, axis=0).astype(np.float32)
        if use_syn:
            next_state["syn_g"] = g
        out["_state"] = next_state
        if spike_log:
            out["_spikes"] = log
        return out
