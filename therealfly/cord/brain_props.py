"""
The stock GPU brain with one measured property switched on at a time.

WHY THIS FILE
v1 (cord/rhythm.py) ran the stock leaky integrate-and-fire cord and found a
runaway, in-phase population oscillation that a degree-preserving scramble
of the cord reproduces. The v2 protocol (cord/PROTOCOL_V2.md, frozen before
this file touched the real brain) asks which measured property of fly
neurons, absent from the stock simulator, the wiring needs before it can
make a walking rhythm, if any. Each property is added ALONE to the step of
flysim_gpu.FlyBrainGPU behind a switch that is off by default. With every
switch off the step is the parent's, operation for operation and in the
parent's order, so the run is the stock run bit for bit; the parent's loop
is not delegated to, it is repeated here with the hooks in it, which is
what makes the off-switch test (tests/test_brain_props.py) a real test.
`run_stock()` runs the parent's own loop on the same brain object for that
comparison, because the machine rule is one brain per process.

The switches are attributes, not construction-time choices: the protocol
runs STOCK, A, C and then D on the best of them, on one loaded brain.

WHAT EACH PROPERTY IS (the equations of PROTOCOL_V2.md section 3; the
values are the runner's to set from that document, none is a default here)

  A  delay_ms   The presynaptic output vector of step t enters the sparse
                product at step t + d, d = delay_ms / dt whole steps, from a
                ring of d vectors kept on the device. What is delayed is the
                vector that would have entered the product at step t (fired,
                scaled by the resource and by the gain), so the two other
                properties act at the spike and only the delivery waits; the
                properties are never combined in v2, and this is the order
                a combination would take. Protocol value: 1.4 ms = 7 steps.

  B  adapt      (b_mV, tau_ms). One variable w per neuron, in mV. A spike
                adds b to w; every step w decays by w dt / tau_w and the
                membrane is pulled down by w (1 - exp(-dt / tau_m)), the
                leak's own step factor, so that a constant w holds the
                neuron exactly w below rest and b is the resting offset one
                spike adds (Brette-Gerstner's adaptation current expressed
                as the voltage it would hold). The literal "v -= w every
                step" of the sketch would make b's unit tau_m / dt = 100 x
                smaller and untraceable to a measured adaptation ratio; the
                offset form is what such a ratio converts to. B is dropped
                from v2 for want of a measured value (protocol 3.B); it is
                implemented so that a v3 can switch it on with one.

  C  depress    (f, tau_ms). One resource A per PRESYNAPTIC neuron, 1 at
                rest. On a spike of j its entry in the fired vector is scaled
                by A_j before the product, then A_j <- f A_j; every step
                A_j += (1 - A_j) dt / tau_rec (Euler, the protocol's written
                form). f is the fraction that REMAINS after a spike (Nagel,
                Hong & Wilson 2015's f = 0.78), not Tsodyks-Markram's used
                fraction u = 1 - f. The state is per presynaptic neuron and
                not per synapse because, with one (f, tau) for every synapse
                and every resource starting at 1, every synapse of j holds
                the same number at every step: a per-synapse state (10.2
                million floats, 41 MB on the device, affordable) would be
                the per-neuron one copied 62 times, and the product would
                need its weights rescaled every step for nothing. Protocol
                values: f = 0.78, tau_rec = 893 ms.

WHAT IS CARRIED IN THE STATE
'_state' holds the parent's v, refr and rng, plus, for each property that
is on, 'delay_ring' (d, n) float32 oldest first, 'adapt_w' (n,) float32 and
'depress_A' (n,) float32, so k chained runs equal one run with the property
on. A state that lacks the key of a property that is on is refused
(ValueError) rather than started fresh in silence. A state with these extra
keys continues on the CPU simulator, which reads only its three.

  py -m cord.brain_props --bench   one brain on the GPU, 500 steps per
                                   condition, the timing check of section 7
                                   of the protocol (not a result)
"""
import json
import sys
import time
from collections import OrderedDict
from pathlib import Path

import numpy as np
import torch

from cord.rhythm import FLYBRAIN_ROOT, MIN_FREE_RAM_GB, BUILD as OUR_BUILD, free_ram_gb

# The simulator and the wiring come from the sibling checkout, read-only
# (cord/rhythm.py's TODO applies). Appended, not inserted first, so nothing
# in that checkout can shadow a module of this one.
if str(FLYBRAIN_ROOT) not in sys.path:
    sys.path.append(str(FLYBRAIN_ROOT))
try:
    import flysim_gpu
    from flysim import BUILD as FLYBRAIN_BUILD, Params
    from flysim_gpu import FlyBrainGPU, _Column
except ImportError as e:  # pragma: no cover - the checkout is a machine fact
    raise ImportError(f"the sibling flybrain checkout at {FLYBRAIN_ROOT} is needed (read-only): {e}") from e

BENCH = OUR_BUILD / "cord_v2_props_bench.json"

STATE_KEYS = OrderedDict(delay="delay_ring", adapt="adapt_w", depress="depress_A")


class FlyBrainProps(FlyBrainGPU):
    """
    flysim_gpu.FlyBrainGPU with the three switches of the module docstring.

    delay_ms : 0 (off) or a whole number of dt steps in ms (1.4 = 7 steps)
    adapt    : None (off) or (b_mV, tau_ms)
    depress  : None (off) or (f, tau_ms), f the fraction remaining per spike

    Each is validated when set, so a run never starts on a value the
    protocol could not have written (a delay off the grid, f outside (0, 1],
    a non-positive time constant).
    """

    def __init__(self, graph_path=FLYBRAIN_BUILD / "graph.npz", p=Params(), device="cuda",
                 delay_ms=0.0, adapt=None, depress=None):
        super().__init__(graph_path, p, device=device)
        self.delay_ms = delay_ms
        self.adapt = adapt
        self.depress = depress

    # ---- the switches ------------------------------------------------------

    @property
    def delay_ms(self):
        return self._delay_ms

    @delay_ms.setter
    def delay_ms(self, value):
        value = 0.0 if value is None else float(value)
        if value < 0.0:
            raise ValueError(f"delay_ms must be >= 0, not {value}")
        d = int(round(value / self.p.dt))
        if abs(d * self.p.dt - value) > 1e-9:
            raise ValueError(f"delay_ms = {value} is not a whole number of {self.p.dt} ms steps")
        self._delay_ms, self._delay_steps = value, d

    @property
    def delay_steps(self):
        """The delay in steps; 0 means the property is off."""
        return self._delay_steps

    @property
    def adapt(self):
        return self._adapt

    @adapt.setter
    def adapt(self, value):
        if not value:
            self._adapt = None
            return
        b, tau = (float(x) for x in value)
        if b < 0.0 or tau <= 0.0:
            raise ValueError(f"adapt needs b_mV >= 0 and tau_ms > 0, not {value}")
        self._adapt = (b, tau)

    @property
    def depress(self):
        return self._depress

    @depress.setter
    def depress(self, value):
        if not value:
            self._depress = None
            return
        f, tau = (float(x) for x in value)
        if not (0.0 < f <= 1.0) or tau <= 0.0:
            raise ValueError(f"depress needs 0 < f <= 1 (the fraction remaining) and tau_ms > 0, not {value}")
        self._depress = (f, tau)

    def props(self) -> OrderedDict:
        """The switches as the result file's model block should record them."""
        dt = self.p.dt
        out = OrderedDict()
        out["delay"] = (OrderedDict(on=True, delay_ms=self._delay_ms, delay_steps=self._delay_steps)
                        if self._delay_steps else OrderedDict(on=False))
        out["adapt"] = (OrderedDict(on=True, b_mV=self._adapt[0], tau_w_ms=self._adapt[1],
                                    step_decay=1.0 - dt / self._adapt[1],
                                    step_pull_factor=1.0 - float(self.decay),
                                    form="w += b on spike; w -= w dt/tau_w; v -= w (1 - exp(-dt/tau_m))")
                        if self._adapt else OrderedDict(on=False))
        out["depress"] = (OrderedDict(on=True, f=self._depress[0], tau_rec_ms=self._depress[1],
                                      step_recovery=dt / self._depress[1], per="presynaptic neuron",
                                      form="x_j = fired_j A_j; A_j <- f A_j on spike; A_j += (1 - A_j) dt/tau_rec")
                          if self._depress else OrderedDict(on=False))
        return out

    def any_on(self) -> bool:
        return bool(self._delay_steps or self._adapt or self._depress)

    # ---- the parent's loop, for identity checks ------------------------------

    def run_stock(self, drive, steps, **kw):
        """FlyBrainGPU's own run on this brain object: the stock reference, whatever the switches say."""
        return self.run_batch_stock([drive], steps, seeds=[kw.pop("seed", 0)],
                                    states=None if kw.get("state") is None else [kw.pop("state")],
                                    random_sources=None if kw.get("random_source") is None else [kw.pop("random_source")],
                                    **{k: v for k, v in kw.items() if k not in ("state", "random_source")})[0]

    def run_batch_stock(self, drives, steps, **kw):
        return FlyBrainGPU.run_batch(self, drives, steps, **kw)

    # ---- simulation ------------------------------------------------------------

    @staticmethod
    def _prop_state(state, key, shape, dev):
        """A property's array out of a carried state, copied to the device; refused if absent or mis-shaped."""
        if key not in state:
            raise ValueError(f"the state carries no {key!r}: it was made with that property off, and a run "
                             "with it on does not start it fresh in silence (start from rest instead)")
        arr = np.array(state[key], dtype=np.float32, copy=True)
        if arr.shape != tuple(shape):
            raise ValueError(f"state[{key!r}] has shape {arr.shape}, this run needs {tuple(shape)}")
        return torch.from_numpy(arr).to(dev)

    def run_batch(self, drives, steps, gains=None, record=None, seeds=None, spike_log=False,
                  states=None, random_sources=None):
        """
        FlyBrainGPU.run_batch, the same arguments and returned dicts, with the
        property hooks in the step. The lines without a property in them are
        the parent's, in the parent's order.
        """
        p, n, dev = self.p, self.n, self.device
        d = self._delay_steps
        adapt, depress = self._adapt, self._depress
        if isinstance(drives, dict) or drives is None:
            B = (len(seeds) if isinstance(seeds, (list, tuple, np.ndarray))
                 else len(states) if states is not None else 1)
            drives = [drives] * B
        B = len(drives)
        if seeds is None:
            seeds = list(range(B))
        elif isinstance(seeds, (int, np.integer)):
            seeds = [int(seeds) + b for b in range(B)]
        if states is None:
            states = [None] * B
        if random_sources is None:
            random_sources = [None] * B
        if not (len(seeds) == len(states) == len(random_sources) == B):
            raise ValueError("drives, seeds, states and random_sources must have one entry per column")
        cols = [_Column(n, dr, p.dt, s, st, rs)
                for dr, s, st, rs in zip(drives, seeds, states, random_sources)]

        # membrane and refractory state, (n, B), one column per run
        v = torch.full((n, B), p.v_rest, dtype=torch.float32, device=dev)
        refr = torch.zeros((n, B), dtype=torch.int32, device=dev)
        # the properties' state: a ring of d output vectors, oldest first; w; A
        ring = torch.zeros((d, n, B), dtype=torch.float32, device=dev) if d else None
        w = torch.zeros((n, B), dtype=torch.float32, device=dev) if adapt else None
        A = torch.ones((n, B), dtype=torch.float32, device=dev) if depress else None
        for b, c in enumerate(cols):
            if c.v is not None:
                v[:, b] = torch.from_numpy(c.v).to(dev)
                refr[:, b] = torch.from_numpy(c.refr).to(dev)
                st = states[b]
                if d:
                    ring[:, :, b] = self._prop_state(st, STATE_KEYS["delay"], (d, n), dev)
                if adapt:
                    w[:, b] = self._prop_state(st, STATE_KEYS["adapt"], (n,), dev)
                if depress:
                    A[:, b] = self._prop_state(st, STATE_KEYS["depress"], (n,), dev)

        if gains is None:
            gain = None
        else:
            gain = torch.from_numpy(np.asarray(gains)[self.type_code].astype(np.float32)).to(dev)[:, None]

        E_each = [len(c.ext_idx) for c in cols]
        E = sum(E_each)
        if E:
            rows_np = np.concatenate([c.ext_idx for c in cols])
            cols_np = np.concatenate([np.full(k, b, dtype=np.int64) for b, k in enumerate(E_each)])
            rows = torch.from_numpy(rows_np).to(dev)
            colt = torch.from_numpy(cols_np).to(dev)
            dup = len(np.unique(rows_np * B + cols_np)) != E
            hit_buf = torch.zeros((n, B), dtype=torch.int32, device=dev) if dup else None
            pin = dev.type == "cuda"
        kick = p.v_thresh + 1.0

        record = record or {}
        rec_names = list(record)
        rec_sel = [np.asarray(record[k], dtype=np.int64).ravel() for k in rec_names]
        rec_off = np.cumsum([0] + [len(s) for s in rec_sel])
        rec_idx = torch.from_numpy(np.concatenate(rec_sel) if rec_sel else np.array([], dtype=np.int64)).to(dev)
        rec_counts = torch.zeros((len(rec_idx), B), dtype=torch.int64, device=dev)
        total = torch.zeros(B, dtype=torch.int64, device=dev)
        ever = torch.zeros((n, B), dtype=torch.bool, device=dev)

        if spike_log:
            log_chunk = max(1, min(int(steps), flysim_gpu.LOG_BUFFER_BYTES // max(1, n * B)))
            log_buf = torch.empty((log_chunk, n, B), dtype=torch.bool, device=dev)
            log_host, li = [], 0

        M = self._operator()
        thresh, rest, reset, decay = p.v_thresh, p.v_rest, p.v_reset, float(self.decay)
        refr_steps = self.refr_steps
        if adapt:
            b_mv, tau_w = adapt
            w_keep = 1.0 - p.dt / tau_w          # w -= w dt / tau_w
            pull = 1.0 - decay                   # v -= w (1 - exp(-dt / tau_m))
        if depress:
            f_rem, tau_rec = depress
            k_rec = p.dt / tau_rec               # A += (1 - A) dt / tau_rec
            f_t = torch.tensor(f_rem, dtype=torch.float32, device=dev)
            one_t = torch.tensor(1.0, dtype=torch.float32, device=dev)

        for t in range(int(steps)):
            # leak toward rest, in the CPU's operation order so the bits agree
            v.sub_(rest).mul_(decay).add_(rest)

            if adapt:
                w.mul_(w_keep)
                v.sub_(w, alpha=pull)

            # external Poisson drive, drawn on the host, kicked on the device
            if E:
                mask_np = np.concatenate([c.mask() for c in cols]) if B > 1 else cols[0].mask()
                mask = torch.from_numpy(mask_np)
                if pin:
                    mask = mask.pin_memory().to(dev, non_blocking=True)
                else:
                    mask = mask.to(dev)
                if dup:
                    hit_buf.zero_()
                    hit_buf.index_put_((rows, colt), mask.to(torch.int32), accumulate=True)
                    v.masked_fill_(hit_buf > 0, kick)
                else:
                    v.index_put_((rows, colt), torch.where(mask, kick, v[rows, colt]))

            v.masked_fill_(refr > 0, reset)
            fired = (v >= thresh) & (refr <= 0)

            if spike_log:
                log_buf[li].copy_(fired)
                li += 1
                if li == log_chunk:
                    log_host.append(log_buf.to("cpu", copy=True).numpy())
                    li = 0

            refr.masked_fill_(fired, refr_steps)
            v.masked_fill_(fired, reset)

            # the presynaptic output vector of this step
            x = fired.to(torch.float32)
            if adapt:
                w.add_(x, alpha=b_mv)
            if depress:
                x.mul_(A)                                    # scaled by the resource before the product
                A.mul_(torch.where(fired, f_t, one_t))       # then depleted
                A.add_((one_t - A).mul_(k_rec))              # and recovering, every step
            if gain is not None:
                x.mul_(gain)

            # every outgoing synapse of every fired neuron, all columns at once;
            # with a delay the vector delivered is the one from d steps ago
            if d:
                slot = t % d
                v.add_(torch.sparse.mm(M, ring[slot]))
                ring[slot].copy_(x)
            else:
                v.add_(torch.sparse.mm(M, x))

            total.add_(fired.sum(0))
            ever.logical_or_(fired)
            if len(rec_idx):
                rec_counts.add_(fired.index_select(0, rec_idx).to(torch.int64))

            refr.sub_(1)

        if spike_log and li:
            log_host.append(log_buf[:li].to("cpu", copy=True).numpy())

        # back to the host: (B, n) so each column is one contiguous array
        v_host = v.t().contiguous().cpu().numpy()
        refr_host = refr.t().contiguous().cpu().numpy()
        ever_host = ever.t().contiguous().cpu().numpy()
        rec_host = rec_counts.cpu().numpy()
        total_host = total.cpu().numpy()
        if d:
            # oldest first, so the carried ring does not depend on where this run stopped
            ring_host = torch.roll(ring, -(int(steps) % d), dims=0).permute(2, 0, 1).contiguous().cpu().numpy()
        if adapt:
            w_host = w.t().contiguous().cpu().numpy()
        if depress:
            A_host = A.t().contiguous().cpu().numpy()

        secs = steps * p.dt / 1000.0
        outs = []
        for b, c in enumerate(cols):
            out = {k: rec_host[rec_off[i]:rec_off[i + 1], b] / secs for i, k in enumerate(rec_names)}
            spikes = int(total_host[b])
            out["_total_hz"] = spikes / secs / n
            out["_spikes_per_sec"] = spikes / secs
            out["_fired"] = np.flatnonzero(ever_host[b])
            vb = np.ascontiguousarray(v_host[b])
            out["_mean_mv"] = float(vb.mean())
            state = {"v": vb, "refr": np.ascontiguousarray(refr_host[b]),
                     "rng": c.rng.bit_generator.state}
            if d:
                state[STATE_KEYS["delay"]] = np.ascontiguousarray(ring_host[b])
            if adapt:
                state[STATE_KEYS["adapt"]] = np.ascontiguousarray(w_host[b])
            if depress:
                state[STATE_KEYS["depress"]] = np.ascontiguousarray(A_host[b])
            out["_state"] = state
            if spike_log:
                out["_spikes"] = [np.flatnonzero(chunk[i, :, b]).astype(np.int32)
                                  for chunk in log_host for i in range(len(chunk))]
            outs.append(out)
        return outs


# ---- the timing check on the real brain (not a result) ------------------------

def bench(steps: int = 500, out_path: Path = BENCH, seed: int = 0) -> OrderedDict:
    """
    One brain on the GPU, `steps` steps under v1's drive (DNa01 + DNa02 at
    150 Hz from rest, no warm-up) per condition: the parent's loop, this
    loop with every switch off, A at the protocol's 1.4 ms, C at the
    protocol's (0.78, 893 ms), and B with placeholder numbers that are NOT
    from the literature (B is dropped from v2; its row is a timing of the
    code path only). Prints and writes spikes per second and ms per step.
    Also checks, on the real wiring, that all-off, A with d = 0, C with
    f = 1 and B with b = 0 reproduce the parent's spikes step for step and
    its refractory counters (the protocol's identity checks). The membrane
    is NOT compared to the bit: cuSPARSE sums the synaptic input in float32
    in an order that varies between runs, so two runs of the parent itself
    end with v apart by up to ~1e-3 mV on a few hundred neurons while firing
    the same neurons every step (MEASURED 2026-09-13: 1,000 + 7,500 steps of
    seed 0 on this path reproduce v1's numpy spikes bit for bit, 132,455
    recorded spikes; flysim_gpu's PRECISION note says why). The max |dv| is
    reported next to each identity, with the parent run against itself as
    the control. 0.1 s of brain time per row is a timing check of section 7
    of the protocol, not v2 data; nothing is tuned on it.
    """
    free = free_ram_gb()
    if free < MIN_FREE_RAM_GB:
        raise MemoryError(f"only {free:.1f} GB free; the rule is > {MIN_FREE_RAM_GB} GB before loading a brain")
    print(f"free RAM {free:.1f} GB, loading one brain on cuda", flush=True)
    t0 = time.time()
    fb = FlyBrainProps(device="cuda")
    load_s = time.time() - t0
    print(f"brain loaded in {load_s:.1f} s: {fb.n} neurons, {len(fb.indices):,} entries", flush=True)
    dn = {t: np.flatnonzero(fb.types == t).astype(np.int64) for t in ("DNa01", "DNa02", "MDN", "DNp09")}
    drive = {tuple(int(i) for i in np.concatenate([dn["DNa01"], dn["DNa02"]])): 150.0}
    record = OrderedDict((t, dn[t]) for t in dn)

    def timed(label, fn):
        torch.cuda.synchronize()
        fn(2)                                   # one short call so kernels and cuSPARSE are warm
        torch.cuda.synchronize()
        t1 = time.time()
        out = fn(steps)
        torch.cuda.synchronize()
        wall = time.time() - t1
        row = OrderedDict(label=label, steps=steps, wall_s=round(wall, 3), ms_per_step=round(1000 * wall / steps, 3),
                          spikes_per_sec=float(out["_spikes_per_sec"]), neurons_fired=int(len(out["_fired"])),
                          dn_hz=OrderedDict((t, [float(x) for x in out[t]]) for t in record))
        print(f"{label:34s} {row['ms_per_step']:7.3f} ms/step  {row['spikes_per_sec']:14,.0f} spikes/s  "
              f"{row['neurons_fired']:6d} neurons fired  DNa01 {np.mean(out['DNa01']):.0f} Hz", flush=True)
        return row, out

    def with_props(delay_ms=0.0, adapt=None, depress=None):
        def fn(k):
            fb.delay_ms, fb.adapt, fb.depress = delay_ms, adapt, depress
            return fb.run(drive, k, record=record, seed=seed, spike_log=True)
        return fn

    rows = OrderedDict()
    rows["parent_stock"], ref = timed("parent FlyBrainGPU (stock)",
                                      lambda k: fb.run_stock(drive, k, record=record, seed=seed, spike_log=True))
    rows["parent_stock_again"], ref2 = timed("parent again (the v control)",
                                             lambda k: fb.run_stock(drive, k, record=record, seed=seed, spike_log=True))
    rows["stock_all_off"], off = timed("FlyBrainProps, every switch off", with_props())
    rows["A_delay_1.4ms"], _ = timed("A: delay 1.4 ms (7 steps)", with_props(delay_ms=1.4))
    rows["C_depress_0.78_893ms"], _ = timed("C: depress f=0.78 tau=893 ms", with_props(depress=(0.78, 893.0)))
    rows["B_adapt_TIMING_ONLY"], _ = timed("B: adapt b=1 mV tau=100 ms (timing only)", with_props(adapt=(1.0, 100.0)))
    rows["B_adapt_TIMING_ONLY"]["note"] = ("placeholder parameters, not from the literature; B is dropped from v2 "
                                          "(PROTOCOL_V2.md 3.B); this row times the code path only")
    rows["A_delay_0"], a0 = timed("A with d = 0 (identity check)", with_props(delay_ms=0.0))
    rows["C_f_1"], c1 = timed("C with f = 1 (identity check)", with_props(depress=(1.0, 893.0)))
    rows["B_b_0"], b0 = timed("B with b = 0 (identity check)", with_props(adapt=(0.0, 100.0)))
    fb.delay_ms, fb.adapt, fb.depress = 0.0, None, None

    def same(a, b):
        """The fired set of every step and the refractory counters: what the model decided."""
        return OrderedDict(
            spikes_equal_every_step=bool(len(a["_spikes"]) == len(b["_spikes"])
                                         and all(np.array_equal(x, y) for x, y in zip(a["_spikes"], b["_spikes"]))),
            refr_equal=bool(np.array_equal(a["_state"]["refr"], b["_state"]["refr"])),
            v_neurons_differing=int((a["_state"]["v"] != b["_state"]["v"]).sum()),
            v_max_abs_diff_mv=float(np.abs(a["_state"]["v"] - b["_state"]["v"]).max()))

    identity = OrderedDict(parent_vs_itself=same(ref, ref2), all_off_vs_parent=same(ref, off),
                           delay_0_vs_parent=same(ref, a0), f_1_vs_parent=same(ref, c1), b_0_vs_parent=same(ref, b0))
    identity["note"] = ("spikes and refr are the model's decisions and must agree; v is summed by cuSPARSE in "
                        "float32 in a run-dependent order, so even the parent against itself differs in the "
                        "last bits (the control row)")
    print("identity on the real wiring:", flush=True)
    for k, r in identity.items():
        if isinstance(r, dict):
            print(f"  {k:20s} spikes equal every step = {r['spikes_equal_every_step']}, refr equal = {r['refr_equal']}, "
                  f"v differs on {r['v_neurons_differing']} neurons, max |dv| = {r['v_max_abs_diff_mv']:.2e} mV", flush=True)
    res = OrderedDict()
    res["what"] = ("timing check of cord/brain_props.py on the real brain, one brain, cuda; "
                   f"{steps} steps = {steps * fb.p.dt / 1000:.2f} s of brain time from rest under DNa01 + DNa02 at "
                   "150 Hz, no warm-up; not a v2 result, nothing is tuned on it")
    res["when"] = time.strftime("%Y-%m-%dT%H:%M:%S")
    res["device"] = torch.cuda.get_device_name(0)
    res["torch"] = torch.__version__
    res["free_ram_gb_before_load"] = round(free, 2)
    res["load_s"] = round(load_s, 2)
    res["seed"] = seed
    res["rows"] = rows
    res["identity"] = identity
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(res, indent=1), encoding="utf-8")
    print(f"wrote {out_path}", flush=True)
    return res


if __name__ == "__main__":
    if "--bench" in sys.argv[1:]:
        bench()
    else:
        print(__doc__)
