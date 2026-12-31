"""Tests for cord.fast_brain.FlyBrainBio: off-switch bit identity, delay, syn_tau, and state carry."""
import tempfile
import unittest
from pathlib import Path

import numpy as np
import scipy.sparse as sp

import sys
from therealfly.data import FLYBRAIN_ROOT

if str(FLYBRAIN_ROOT) not in sys.path:
    sys.path.append(str(FLYBRAIN_ROOT))

import flysim
from cord.fast_brain import FlyBrainBio


def make_toy_graph(n=30, edges=None, seed=0):
    path = Path(tempfile.mkdtemp(prefix="fast_brain_")) / "graph.npz"
    if edges is None:
        rng = np.random.default_rng(seed)
        pre = np.repeat(np.arange(n), 4)
        post = rng.integers(0, n, size=pre.size)
        keep = pre != post
        pre, post = pre[keep], post[keep]
        w = (rng.integers(1, 6, size=pre.size) * 0.25 * np.where(rng.random(len(pre)) < 0.75, 1.0, -1.0)).astype(np.float32)
    else:
        pre, post, w = (np.asarray(x) for x in zip(*edges))
        pre, post, w = pre.astype(np.int64), post.astype(np.int64), w.astype(np.float32)
    W = sp.csr_matrix((w, (post, pre)), shape=(n, n), dtype=np.float32)
    W.sum_duplicates()
    typ = np.array([f"T{i % 4}" for i in range(n)], dtype=str)
    blank = np.array([""] * n, dtype=str)
    np.savez(
        path,
        data=W.data.astype(np.float32),
        indices=W.indices.astype(np.int32),
        indptr=W.indptr.astype(np.int32),
        shape=np.array(W.shape, dtype=np.int64),
        bodies=np.arange(n, dtype=np.int64) + 1000,
        types=typ,
        superclass=blank,
        subclass=blank,
        receptor=blank,
        fru=blank,
        nt=blank,
    )
    return path


class TestFastBrain(unittest.TestCase):
    def test_off_switches_match_flysim_bit_for_bit(self):
        gp = make_toy_graph()
        ref = flysim.FlyBrain(gp)
        bio = FlyBrainBio(gp, delay_ms=0.0, syn_tau_ms=None)
        drive = {tuple(range(0, 10)): 250.0}
        rec = {"m": np.arange(10, 20)}
        a = ref.run(drive, 200, record=rec, seed=4, spike_log=True)
        b = bio.run(drive, 200, record=rec, seed=4, spike_log=True)
        np.testing.assert_array_equal(a["m"], b["m"])
        np.testing.assert_array_equal(a["_fired"], b["_fired"])
        np.testing.assert_array_equal(a["_state"]["v"], b["_state"]["v"])
        np.testing.assert_array_equal(a["_state"]["refr"], b["_state"]["refr"])
        for sa, sb in zip(a["_spikes"], b["_spikes"]):
            np.testing.assert_array_equal(sa, sb)

    def test_delay_shifts_postsynaptic_spike(self):
        gp = make_toy_graph(n=6, edges=[(0, 1, 8.0), (1, 2, 8.0)])
        bio = FlyBrainBio(gp, delay_ms=1.8, syn_tau_ms=None)
        self.assertEqual(bio.delay_steps, 9)
        v0 = np.full(6, bio.p.v_rest, dtype=np.float32)
        v0[0] = bio.p.v_thresh + 1.0
        st = {
            "v": v0,
            "refr": np.zeros(6, dtype=np.int32),
            "rng": np.random.default_rng(0).bit_generator.state,
            "delay_ring": np.zeros((9, 6), dtype=np.float32),
        }
        out = bio.run({}, 40, state=st, spike_log=True)
        fired_steps = {i: [t for t, spk in enumerate(out["_spikes"]) if i in spk] for i in (0, 1, 2)}
        self.assertEqual(fired_steps[0], [0])
        self.assertEqual(fired_steps[1], [10])
        self.assertEqual(fired_steps[2], [20])

    def test_synaptic_decay_smooths_input_and_carries_chunked_state(self):
        gp = make_toy_graph()
        bio = FlyBrainBio(gp, delay_ms=1.8, syn_tau_ms=5.0)
        drive = {tuple(range(0, 10)): 300.0}
        rec = {"m": np.arange(10, 30)}
        whole = bio.run(drive, 150, record=rec, seed=2, spike_log=True)
        st = None
        all_spikes = []
        for chunk in (40, 55, 55):
            part = bio.run(drive, chunk, record=rec, seed=2, state=st, spike_log=True)
            st = part["_state"]
            all_spikes.extend(part["_spikes"])
        for sa, sb in zip(whole["_spikes"], all_spikes):
            np.testing.assert_array_equal(sa, sb)
        np.testing.assert_array_equal(whole["_state"]["v"], st["v"])
        np.testing.assert_array_equal(whole["_state"]["syn_g"], st["syn_g"])
        np.testing.assert_array_equal(whole["_state"]["delay_ring"], st["delay_ring"])


if __name__ == "__main__":
    unittest.main()
