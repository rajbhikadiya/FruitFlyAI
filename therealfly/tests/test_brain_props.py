"""
cord.brain_props.FlyBrainProps on toy graphs: the switches do what the v2
protocol says and nothing else.

Why these exist. v2 attributes whatever changes in the cord to ONE property
added to the stock step, so the first thing to know is that the step with
every switch off is the stock step to the bit (the parent's own loop and the
numpy ground truth, on the same object), and the second is that each switch
does exactly its equation: a delay of d steps moves a spike's effect by d
steps and not d +/- 1; adaptation lowers the rate of a synaptically driven
neuron and its variable decays by (1 - dt/tau_w) a step; a resource drops
to f on a spike, recovers with tau_rec, and the second of two close spikes
delivers less. Chained runs must equal one run with the property's state
carried, and run_batch must equal run column for column, or the runner's
warm-up-then-drive chaining would silently change the model.

Graphs are written by hand or at random with weights that are whole
multiples of 0.25 mV, so every synaptic sum is exact in float32 and the
tests can ask for the same spikes and the same membrane to the bit, as
flybrain's own GPU tests do. torch's CPU device always, CUDA when present.
The property values used here (f = 0.5, tau = 100 ms, b = 0.5 mV) are toy
values chosen to make the arithmetic visible in a few hundred steps; the
protocol's are in cord/PROTOCOL_V2.md and are not tested for here. No real
brain is loaded (the real-brain timing check is `py -m cord.brain_props
--bench`, one brain, by hand).
"""
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import numpy as np
import scipy.sparse as sp

try:
    import torch
    from cord import brain_props as bp
    from cord.brain_props import FlyBrainProps
    import flysim
    import flysim_gpu
except ImportError as e:  # torch or the sibling checkout absent: nothing here can run
    raise unittest.SkipTest(f"cord.brain_props cannot be imported here: {e}")

DEVICES = ["cpu"] + (["cuda"] if torch.cuda.is_available() else [])
N = 200
TYPES = ["KCab", "KCg", "MBON01", "MBON11", "T04", "T05", "T06", "T07"]
GAINS = np.array([0.5, 1.0, 1.5, 2.0, 0.75, 1.25, 1.0, 0.5], dtype=np.float32)
P = flysim.Params()
REST, THRESH, DT = P.v_rest, P.v_thresh, P.dt


def write_graph(path, n=N, seed=0, unit=0.25, edges=None):
    """
    A graph.npz in the shape flybrain/build_graph.py writes. Random: six
    outgoing synapses per neuron, three quarters excitatory, weight = count x
    unit with count in 1..8. `edges` = [(pre, post, mV), ...] builds one by
    hand. unit = 0.25 keeps every sum exact in float32.
    """
    if edges is None:
        rng = np.random.default_rng(seed)
        pre = np.repeat(np.arange(n), 6)
        post = rng.integers(0, n, size=pre.size)
        keep = pre != post
        pre, post = pre[keep], post[keep]
        count = rng.integers(1, 9, size=pre.size).astype(np.float32)
        sign = np.where(rng.random(n) < 0.75, 1.0, -1.0).astype(np.float32)
        w = (count * unit * sign[pre]).astype(np.float32)
    else:
        pre, post, w = (np.asarray(x) for x in zip(*edges))
        pre, post, w = pre.astype(np.int64), post.astype(np.int64), w.astype(np.float32)
        sign = np.ones(n, dtype=np.float32)
    W = sp.csr_matrix((w, (post, pre)), shape=(n, n), dtype=np.float32)   # W[post, pre]
    W.sum_duplicates()
    typ = np.array([TYPES[i % len(TYPES)] for i in range(n)], dtype=str)
    blank = np.array([""] * n, dtype=str)
    np.savez(path, data=W.data.astype(np.float32), indices=W.indices.astype(np.int32),
             indptr=W.indptr.astype(np.int32), shape=np.array(W.shape, dtype=np.int64),
             bodies=np.arange(n, dtype=np.int64) + 1000, sign=sign, types=typ,
             superclass=blank, subclass=blank, receptor=blank, fru=blank,
             nt=np.where(sign > 0, "acetylcholine", "gaba").astype(str))
    return path


def graph_path(**kw):
    return write_graph(Path(tempfile.mkdtemp(prefix="brain_props_")) / "graph.npz", **kw)


def brains(path=None, **kw):
    """One FlyBrainProps per available device, every switch off, on one graph."""
    path = path or graph_path(**kw)
    return {d: FlyBrainProps(path, P, device=d) for d in DEVICES}


def drive():
    """A scalar-rate group and a per-neuron-rate group, as flybrain's tests use."""
    return {tuple(range(0, 30)): 300.0,
            tuple(range(30, 60)): np.linspace(20.0, 400.0, 30).astype(np.float32)}


def record():
    return {"a": np.arange(0, 50), "b": np.arange(50, 200, 3), "c": [7, 8, 9]}


def rest_state(n, seed=0, v=None, delay=0, adapt=False, depress=False):
    """
    A '_state' at rest (or with the given membranes) and a fresh generator,
    as the CPU makes them, plus the fresh variable of each property asked
    for (an empty ring of `delay` steps, w = 0, A = 1): a run with a property
    on refuses a state without its key, so a hand-made state must carry it.
    """
    vv = np.full(n, REST, dtype=np.float32) if v is None else np.asarray(v, dtype=np.float32)
    st = {"v": vv, "refr": np.zeros(n, dtype=np.int32), "rng": np.random.default_rng(seed).bit_generator.state}
    if delay:
        st["delay_ring"] = np.zeros((delay, n), dtype=np.float32)
    if adapt:
        st["adapt_w"] = np.zeros(n, dtype=np.float32)
    if depress:
        st["depress_A"] = np.ones(n, dtype=np.float32)
    return st


def spike_steps(out, neuron):
    """The steps at which `neuron` fired, from a spike_log run."""
    return [t for t, f in enumerate(out["_spikes"]) if neuron in f]


def set_props(fb, delay_ms=0.0, adapt=None, depress=None):
    fb.delay_ms, fb.adapt, fb.depress = delay_ms, adapt, depress


# each property alone, at toy values, plus the off case; the name is the STATE_KEYS name
PROPS = {
    "off": dict(),
    "delay": dict(delay_ms=1.4),                 # 7 steps, the protocol's grid value
    "adapt": dict(adapt=(0.5, 100.0)),
    "depress": dict(depress=(0.5, 100.0)),
}


def extra_keys(name):
    """The state keys a property adds; none when off."""
    return [] if name == "off" else [bp.STATE_KEYS[name]]


def assert_same_run(tc, a, b, rec=None, spikes=True, extra_state=()):
    """Every returned quantity equal, arrays to the element, the state included."""
    rec = record() if rec is None else rec
    for k in rec:
        np.testing.assert_array_equal(a[k], b[k], err_msg=k)
    np.testing.assert_array_equal(a["_fired"], b["_fired"])
    tc.assertEqual(a["_mean_mv"], b["_mean_mv"])
    tc.assertEqual(a["_total_hz"], b["_total_hz"])
    tc.assertEqual(a["_spikes_per_sec"], b["_spikes_per_sec"])
    np.testing.assert_array_equal(a["_state"]["v"], b["_state"]["v"])
    np.testing.assert_array_equal(a["_state"]["refr"], b["_state"]["refr"])
    tc.assertEqual(a["_state"]["rng"], b["_state"]["rng"])
    for k in extra_state:
        np.testing.assert_array_equal(a["_state"][k], b["_state"][k], err_msg=k)
    if spikes:
        tc.assertEqual(len(a["_spikes"]), len(b["_spikes"]))
        for step, (x, y) in enumerate(zip(a["_spikes"], b["_spikes"])):
            np.testing.assert_array_equal(x, y, err_msg=f"step {step}")


class Schedule:
    """A random source that hits the one driven entry at the given steps and nowhere else (p must be > 0)."""

    def __init__(self, hit_steps):
        self.hits = set(int(t) for t in hit_steps)
        self.t = 0

    def __call__(self, k):
        out = np.ones(k, dtype=np.float64)
        if self.t in self.hits:
            out[:] = 0.0
        self.t += 1
        return out


class TestOffSwitchIdentity(unittest.TestCase):
    """With every switch off the step is the parent's and the numpy ground truth's, to the bit."""

    def test_all_off_equals_parent_loop_and_numpy(self):
        fbs = brains()
        for gains in (None, GAINS):
            for dev, fb in fbs.items():
                with self.subTest(device=dev, gains=gains is not None):
                    self.assertFalse(fb.any_on())
                    ref = fb.run_stock(drive(), 300, gains=gains, record=record(), seed=7, spike_log=True)
                    cpu = flysim.FlyBrain.run(fb, drive(), 300, gains=gains, record=record(), seed=7, spike_log=True)
                    out = fb.run(drive(), 300, gains=gains, record=record(), seed=7, spike_log=True)
                    self.assertGreater(len(out["_fired"]), 20)         # the graph is alive
                    assert_same_run(self, ref, out)
                    assert_same_run(self, cpu, out)
                    for k in bp.STATE_KEYS.values():
                        self.assertNotIn(k, out["_state"])              # nothing extra carried when off

    def test_zero_valued_properties_equal_parent(self):
        """The protocol's identity checks: d = 0, f = 1 and b = 0 are the stock model bit for bit."""
        fbs = brains()
        for dev, fb in fbs.items():
            ref = fb.run_stock(drive(), 300, record=record(), seed=2, spike_log=True)
            for label, kw in (("delay 0", dict(delay_ms=0.0)), ("f = 1", dict(depress=(1.0, 893.0))),
                              ("b = 0", dict(adapt=(0.0, 100.0)))):
                with self.subTest(device=dev, prop=label):
                    set_props(fb, **kw)
                    out = fb.run(drive(), 300, record=record(), seed=2, spike_log=True)
                    assert_same_run(self, ref, out)
            set_props(fb)

    def test_spike_log_chunks_do_not_change_the_log(self):
        """The log buffer crosses chunk boundaries on a small graph when its byte size is shrunk."""
        fbs = brains()
        for dev, fb in fbs.items():
            set_props(fb, depress=(0.5, 100.0))
            whole = fb.run(drive(), 100, seed=5, spike_log=True)
            with mock.patch.object(flysim_gpu, "LOG_BUFFER_BYTES", fb.n * 7):     # 7 steps per chunk
                chunked = fb.run(drive(), 100, seed=5, spike_log=True)
            with self.subTest(device=dev):
                self.assertEqual(len(chunked["_spikes"]), 100)
                assert_same_run(self, whole, chunked, rec={}, extra_state=["depress_A"])
            set_props(fb)


class TestDelay(unittest.TestCase):
    """A: the effect of a spike arrives d steps later than in the stock model, exactly."""

    def setUp(self):
        # a chain 0 -> 1 -> 2 of 8 mV synapses: one spike is enough to fire the next cell
        self.path = graph_path(n=8, edges=[(0, 1, 8.0), (1, 2, 8.0)])
        self.fbs = brains(self.path)

    def test_single_spike_effect_shifts_by_exactly_d_steps(self):
        v0 = np.full(8, REST, dtype=np.float32)
        v0[0] = THRESH + 1.0                                  # neuron 0 fires at step 0
        for dev, fb in self.fbs.items():
            for d in (0, 1, 3, 7):
                with self.subTest(device=dev, d=d):
                    fb.delay_ms = d * DT
                    self.assertEqual(fb.delay_steps, d)
                    out = fb.run({}, 40, state=rest_state(8, v=v0, delay=d), spike_log=True)
                    # stock: 1 fires at step 1 and 2 at step 2; with a delay each hop waits d more steps
                    self.assertEqual(spike_steps(out, 0), [0])
                    self.assertEqual(spike_steps(out, 1), [1 + d])
                    self.assertEqual(spike_steps(out, 2), [2 + 2 * d])
            fb.delay_ms = 0.0

    def test_nothing_arrives_before_d_and_the_ring_carries_the_pending_spike(self):
        v0 = np.full(8, REST, dtype=np.float32)
        v0[0] = THRESH + 1.0
        d = 5
        for dev, fb in self.fbs.items():
            with self.subTest(device=dev):
                fb.delay_ms = d * DT
                a = fb.run({}, d, state=rest_state(8, v=v0, delay=d), spike_log=True)   # steps 0 .. d-1
                self.assertEqual(spike_steps(a, 0), [0])
                self.assertEqual(a["_state"]["v"][1], REST)                       # not a millivolt yet
                ring = a["_state"]["delay_ring"]
                self.assertEqual(ring.shape, (d, 8))
                self.assertEqual(ring[0, 0], 1.0)                                 # oldest first: due next step
                self.assertEqual(ring.sum(), 1.0)
                b = fb.run({}, 1, state=a["_state"], spike_log=True)             # step d: the 8 mV land
                self.assertEqual(b["_state"]["v"][1], REST + 8.0)
                self.assertEqual(spike_steps(b, 1), [])
                c = fb.run({}, 1, state=b["_state"], spike_log=True)             # step d + 1: neuron 1 fires
                self.assertEqual(spike_steps(c, 1), [0])
                self.assertEqual(c["_state"]["delay_ring"][-1, 1], 1.0)          # newest last
                fb.delay_ms = 0.0

    def test_delay_ring_state_is_float32_and_oldest_first_for_any_stop(self):
        """Stopping at a step that is not a multiple of d must hand back the same ring as stopping earlier and continuing."""
        fbs = brains()
        for dev, fb in fbs.items():
            with self.subTest(device=dev):
                fb.delay_ms = 1.4
                whole = fb.run(drive(), 61, seed=4)
                self.assertEqual(whole["_state"]["delay_ring"].dtype, np.float32)
                first = fb.run(drive(), 58, seed=4)
                rest = fb.run(drive(), 3, state=first["_state"])
                np.testing.assert_array_equal(whole["_state"]["delay_ring"], rest["_state"]["delay_ring"])
                np.testing.assert_array_equal(whole["_state"]["v"], rest["_state"]["v"])
                fb.delay_ms = 0.0


class TestAdaptation(unittest.TestCase):
    """B: a synaptically driven neuron fires less with adaptation on, and the variable decays with tau_w."""

    B_MV, TAU_W = 0.5, 100.0
    STEPS = 3000        # 600 ms
    TONIC = {(0,): 5000.0}      # p = 1: neuron 0 is kicked every step and fires every 11 steps (the refractory)

    def setUp(self):
        # neuron 0 -> neuron 1 at 2.5 mV: 1 fires about every 44 steps under 0's tonic 454 Hz
        self.path = graph_path(n=8, edges=[(0, 1, 2.5)])
        self.fbs = brains(self.path)

    def test_lowers_the_rate_and_the_rate_falls_within_the_run(self):
        for dev, fb in self.fbs.items():
            with self.subTest(device=dev):
                off = fb.run(self.TONIC, self.STEPS, record={"n1": [1]}, seed=0, spike_log=True)
                fb.adapt = (self.B_MV, self.TAU_W)
                on = fb.run(self.TONIC, self.STEPS, record={"n1": [1]}, seed=0, spike_log=True)
                fb.adapt = None
                self.assertGreater(off["n1"][0], 80.0)                 # about 114 Hz without adaptation
                self.assertLess(on["n1"][0], off["n1"][0])
                s = np.array(spike_steps(on, 1))
                early = int((s < 1000).sum())                          # first 200 ms
                late = int((s >= self.STEPS - 1000).sum())             # last 200 ms
                self.assertGreater(early, late)
                self.assertEqual(spike_steps(on, 0), spike_steps(off, 0))    # the kicked cell is untouched by w

    def test_w_increments_by_b_on_a_spike_and_decays_by_one_minus_dt_over_tau_a_step(self):
        v0 = np.full(8, REST, dtype=np.float32)
        v0[1] = THRESH + 1.0                                  # neuron 1 fires once, at step 0, on its own
        for dev, fb in self.fbs.items():
            with self.subTest(device=dev):
                fb.adapt = (self.B_MV, self.TAU_W)
                a = fb.run({}, 1, state=rest_state(8, v=v0, adapt=True), spike_log=True)
                self.assertEqual(spike_steps(a, 1), [0])
                self.assertEqual(a["_state"]["adapt_w"][1], np.float32(self.B_MV))
                self.assertEqual(a["_state"]["adapt_w"].sum(), np.float32(self.B_MV))
                self.assertEqual(a["_state"]["v"][1], REST)           # the spike step itself: reset, w not yet pulling
                # the refractory reset overrides the pull for refr_steps steps; on the first free step
                # the membrane sits below rest by w (1 - exp(-dt/tau_m)), w having decayed those steps
                R = fb.refr_steps
                a1 = fb.run({}, R, state=a["_state"])
                self.assertLess(a1["_state"]["v"][1], REST)
                # float32 at 52 mV resolves ~4e-6, hence places=4
                self.assertAlmostEqual(float(REST - a1["_state"]["v"][1]),
                                       self.B_MV * (1.0 - DT / self.TAU_W) ** R * (1.0 - float(fb.decay)), places=4)
                T = 2500                                              # 5 tau_w of silence
                b = fb.run({}, T, state=a["_state"])
                expect = np.float32(self.B_MV) * np.float32(1.0 - DT / self.TAU_W) ** T
                np.testing.assert_allclose(b["_state"]["adapt_w"][1], expect, rtol=1e-3)
                self.assertLess(b["_state"]["adapt_w"][1], 0.01 * self.B_MV)
                fb.adapt = None

    def test_rate_recovers_after_five_tau_of_silence(self):
        for dev, fb in self.fbs.items():
            with self.subTest(device=dev):
                fb.adapt = (self.B_MV, self.TAU_W)
                first = fb.run(self.TONIC, self.STEPS, record={"n1": [1]}, seed=0)
                w_end = first["_state"]["adapt_w"][1]
                self.assertGreater(w_end, 1.0)                                       # adapted
                again = fb.run(self.TONIC, self.STEPS, record={"n1": [1]}, state=first["_state"])
                silent = fb.run({}, 2500, state=first["_state"])
                self.assertLess(silent["_state"]["adapt_w"][1], 0.01 * w_end)
                after = fb.run(self.TONIC, self.STEPS, record={"n1": [1]}, state=silent["_state"])
                fb.adapt = None
                n_first, n_again, n_after = (int(round(x["n1"][0] * self.STEPS * DT / 1000.0))
                                             for x in (first, again, after))
                self.assertLess(n_again, n_first)                  # continuing adapted: fewer spikes
                self.assertLessEqual(abs(n_after - n_first), 2)    # recovered: the first window again
                self.assertGreater(n_after, n_again)


class TestDepression(unittest.TestCase):
    """C: the second of two close presynaptic spikes delivers f of the first; the resource recovers with tau_rec."""

    F, TAU = 0.5, 100.0
    W = 3.0             # subthreshold: neuron 1 never fires, so its membrane reads the delivery
    T1, T2 = 10, 30     # 20 steps = 4 ms apart
    T3 = T2 + 2500      # 5 tau_rec later

    def setUp(self):
        self.path = graph_path(n=8, edges=[(0, 1, self.W)])
        self.fbs = brains(self.path)
        self.k = DT / self.TAU

    def _deliveries(self, fb, depress):
        """v of neuron 1 just before and after each scheduled spike of neuron 0, chained by state."""
        fb.depress = depress
        sched = Schedule([self.T1, self.T2, self.T3])
        dr = {(0,): 1000.0}                               # p = 0.2 > 0, so the schedule's 0.0 is a hit
        state, t, got = None, 0, []
        for hit in (self.T1, self.T2, self.T3):
            a = fb.run(dr, hit - t, state=state, seed=0, random_source=sched)
            b = fb.run(dr, 1, state=a["_state"], random_source=sched, spike_log=True)
            self.assertEqual(spike_steps(b, 0), [0])
            self.assertEqual(spike_steps(b, 1), [])
            before, after = np.float32(a["_state"]["v"][1]), np.float32(b["_state"]["v"][1])
            leaked = np.float32(np.float32(before - np.float32(REST)) * fb.decay) + np.float32(REST)
            got.append((float(after - leaked), b["_state"]))
            state, t = b["_state"], hit + 1
        fb.depress = None
        return got

    def test_second_close_spike_delivers_less_and_the_third_after_recovery_delivers_almost_all(self):
        f, k = self.F, self.k
        A2 = 1.0 - (1.0 - f) * (1.0 - k) ** (self.T2 - self.T1)               # before the second spike
        A3 = 1.0 - (1.0 - f * A2) * (1.0 - k) ** (self.T3 - self.T2)          # before the third
        for dev, fb in self.fbs.items():
            with self.subTest(device=dev):
                stock = self._deliveries(fb, None)
                for d, _ in stock:
                    self.assertAlmostEqual(d, self.W, places=4)                  # the stock synapse never tires
                (d1, s1), (d2, s2), (d3, s3) = self._deliveries(fb, (f, self.TAU))
                self.assertAlmostEqual(d1, self.W, places=4)                     # first spike: the full weight
                self.assertAlmostEqual(d2, self.W * A2, places=3)                # second: f of it, barely recovered
                self.assertLess(d2, 0.6 * self.W)
                self.assertAlmostEqual(d3, self.W * A3, places=3)                # third: recovered to ~99 %
                self.assertGreater(d3, 0.97 * self.W)
                self.assertGreater(d3, d2)
                # the carried resource of the presynaptic cell follows the written recursion
                np.testing.assert_allclose(s1["depress_A"][0], f + (1.0 - f) * k, rtol=1e-5)
                np.testing.assert_allclose(s2["depress_A"][0], f * A2 + (1.0 - f * A2) * k, rtol=1e-4)
                self.assertEqual(s1["depress_A"][1], 1.0)                        # a cell that never fired

    def test_resource_never_leaves_zero_one_and_only_fired_cells_deplete(self):
        fbs = brains()
        for dev, fb in fbs.items():
            with self.subTest(device=dev):
                fb.depress = (self.F, self.TAU)
                out = fb.run(drive(), 300, seed=1)
                A = out["_state"]["depress_A"]
                self.assertEqual(A.dtype, np.float32)
                self.assertTrue(np.all((A > 0.0) & (A <= 1.0)))
                fired = np.zeros(fb.n, dtype=bool)
                fired[out["_fired"]] = True
                self.assertTrue(np.all(A[~fired] == 1.0))
                self.assertTrue(np.all(A[fired] < 1.0))
                fb.depress = None


class TestStateCarryAndBatch(unittest.TestCase):
    """Chained runs equal one run, and run_batch equals run, for each property alone."""

    def test_chunked_equals_whole_for_each_property(self):
        fbs = brains()
        chunks = [50, 70, 120]        # 240 steps; 50 and 120 are not multiples of the 7-step delay
        for dev, fb in fbs.items():
            for name, kw in PROPS.items():
                with self.subTest(device=dev, prop=name):
                    set_props(fb, **kw)
                    whole = fb.run(drive(), sum(chunks), record=record(), seed=3, spike_log=True)
                    state, spikes, counts = None, [], {k: 0.0 for k in record()}
                    for c in chunks:
                        out = fb.run(drive(), c, record=record(), seed=3, state=state, spike_log=True)
                        state = out["_state"]
                        spikes += out["_spikes"]
                        for k in counts:
                            counts[k] = counts[k] + out[k] * c
                    self.assertEqual(len(spikes), len(whole["_spikes"]))
                    for t, (x, y) in enumerate(zip(spikes, whole["_spikes"])):
                        np.testing.assert_array_equal(x, y, err_msg=f"{name} step {t}")
                    for k in counts:
                        np.testing.assert_allclose(counts[k] / sum(chunks), whole[k], rtol=1e-6)
                    for k in ["v", "refr"] + extra_keys(name):
                        np.testing.assert_array_equal(state[k], whole["_state"][k], err_msg=f"{name} {k}")
                    self.assertEqual(state["rng"], whole["_state"]["rng"])
                    set_props(fb)

    def test_run_batch_equals_run_column_for_column_for_each_property(self):
        fbs = brains()
        drives = [drive(), {tuple(range(100, 140)): 250.0}, {}]
        seeds = [0, 1, 2]
        for dev, fb in fbs.items():
            for name, kw in PROPS.items():
                with self.subTest(device=dev, prop=name):
                    set_props(fb, **kw)
                    batch = fb.run_batch(drives, 150, record=record(), seeds=seeds, spike_log=True)
                    self.assertEqual(len(batch), 3)
                    for b, (dr, s) in enumerate(zip(drives, seeds)):
                        single = fb.run(dr, 150, record=record(), seed=s, spike_log=True)
                        assert_same_run(self, single, batch[b], extra_state=extra_keys(name))
                    self.assertEqual(len(batch[2]["_fired"]), 0)        # the undriven column is silent
                    set_props(fb)

    def test_run_batch_continues_carried_states_per_column(self):
        fbs = brains()
        for dev, fb in fbs.items():
            with self.subTest(device=dev):
                fb.delay_ms = 1.4
                first = fb.run_batch([drive(), drive()], 40, seeds=[0, 1])
                cont = fb.run_batch([drive(), drive()], 30, states=[o["_state"] for o in first], spike_log=True)
                for b in range(2):
                    single = fb.run(drive(), 30, state=first[b]["_state"], spike_log=True)
                    assert_same_run(self, single, cont[b], rec={}, extra_state=["delay_ring"])
                fb.delay_ms = 0.0

    def test_state_made_with_a_property_off_is_refused_when_it_is_on(self):
        fbs = brains()
        for dev, fb in fbs.items():
            off = fb.run(drive(), 20, seed=0)
            for name, kw in PROPS.items():
                if name == "off":
                    continue
                with self.subTest(device=dev, prop=name):
                    set_props(fb, **kw)
                    with self.assertRaises(ValueError):
                        fb.run(drive(), 5, state=off["_state"])
                    bad = dict(off["_state"])
                    bad[bp.STATE_KEYS[name]] = np.ones(3, dtype=np.float32)      # the wrong shape
                    with self.assertRaises(ValueError):
                        fb.run(drive(), 5, state=bad)
                    set_props(fb)

    def test_state_with_a_property_continues_on_the_cpu_simulator_and_with_it_off(self):
        """The parent reads v, refr and rng only; an extra key is carried past, never an error."""
        fbs = brains()
        for dev, fb in fbs.items():
            with self.subTest(device=dev):
                fb.depress = (0.5, 100.0)
                on = fb.run(drive(), 50, seed=0)
                fb.depress = None
                a = flysim.FlyBrain.run(fb, drive(), 20, state=on["_state"], spike_log=True)
                b = fb.run(drive(), 20, state=on["_state"], spike_log=True)
                assert_same_run(self, a, b, rec={})
                self.assertNotIn("depress_A", b["_state"])


class TestSwitches(unittest.TestCase):
    """A value the protocol could not have written is refused before any run."""

    @classmethod
    def setUpClass(cls):
        cls.fb = FlyBrainProps(graph_path(n=8, edges=[(0, 1, 1.0)]), P, device="cpu")

    def test_off_grid_or_negative_delay_refused(self):
        for bad in (0.3, 1.5, -0.2):
            with self.assertRaises(ValueError):
                self.fb.delay_ms = bad
        self.fb.delay_ms = 1.4
        self.assertEqual(self.fb.delay_steps, 7)
        self.fb.delay_ms = None
        self.assertEqual(self.fb.delay_steps, 0)

    def test_bad_depress_and_adapt_refused(self):
        for bad in ((0.0, 100.0), (1.5, 100.0), (0.5, 0.0), (0.5, -1.0)):
            with self.assertRaises(ValueError):
                self.fb.depress = bad
        for bad in ((-1.0, 100.0), (1.0, 0.0)):
            with self.assertRaises(ValueError):
                self.fb.adapt = bad
        self.fb.depress = None
        self.fb.adapt = None

    def test_props_report_says_what_is_on(self):
        fb = self.fb
        set_props(fb)
        self.assertFalse(fb.any_on())
        self.assertEqual([p["on"] for p in fb.props().values()], [False, False, False])
        set_props(fb, delay_ms=1.4, depress=(0.78, 893.0))
        rep = fb.props()
        self.assertTrue(fb.any_on())
        self.assertEqual(rep["delay"]["delay_steps"], 7)
        self.assertEqual(rep["depress"]["f"], 0.78)
        self.assertEqual(rep["depress"]["per"], "presynaptic neuron")
        self.assertFalse(rep["adapt"]["on"])
        set_props(fb)


if __name__ == "__main__":
    unittest.main()
