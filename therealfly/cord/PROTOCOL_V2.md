# Cord protocol v2: which measured property does the wiring need?

Preregistered. Written and frozen on 2026-09-13 at repository commit `df4daef` plus
this file, before any v2 simulation exists. No v2 data was seen while it was
written. If anything below has to change after a run, the change is listed under a
dated "post-result corrections" heading at the end, as v1 did in `cord/rhythm.py`;
the run is repeated only if the change touches the simulation, and the verdict rule
is never touched. Nothing is tuned after a result. A failure is a result.

Every constant is marked MEASURED (with the paper and the figure or table it comes
from) or CHOSEN (with the reason). Offline science: nothing here touches a wallet, a
chain, a key or the network beyond reading public papers.

## 1. The question

Stage 1 (v1, `build/cord_rhythm.json`, README "Results so far") asked whether the
stock leaky integrate-and-fire cord produces a walking rhythm when DNa01 + DNa02 fire
at 150 Hz. It does not: the leg motor neurons oscillate (M1 6/6 at 11.4 Hz) but so
does a degree-preserving scrambled cord (M4: SCRAMBLED fails M1 on 1/6, 5 required),
left and right legs never alternate (M2 0/3 segments), a 45.5 Hz population
oscillation dominates every driven run real or scrambled (the in-band peak is its
fourth harmonic on 6/6 DRIVE and 5/6 SCRAMBLED seeds), 35-44 % of the VNC fires, the
driven cells run at 2.3-2.8 x their input, and the undriven cord is silent. Verdict
FAIL. The reviewers noted that the driver was a choice (DNa01/DNa02 are steering
neurons in the literature), that Pugliese et al. (2025) got 7-15 Hz promotor/remotor
alternation from four connectomes under DNg100 and DNb08 with no left-right
coordination, and that the model's limits were not stated at the verdict.

v2 asks: **which measured properties of fly neurons, absent from the stock simulator,
does the wiring need before it can produce a walking rhythm, if any?** Each property
is added ALONE to the stock model, so whatever changes is attributable to that
property. The literature driver (DNg100, DNb08) is tested on the stock model and on
the best-scoring property, so the driver's effect is separable from the model's.

v1 is the stock baseline of this protocol: the same wiring, the same simulator
parameters, the same drive, the same seeds, the same metrics and the same PASS rule.

## 2. What the stock model is, and what it turned out to omit

The wiring is `flybrain/build/graph.npz` (`flybrain/build_graph.py` on the FlyEM male
CNS v1.0 release): pairs with fewer than 3 synapses dropped; weight = sign x synapse
count x 0.275 mV; sign from the predicted transmitter (acetylcholine +1; GABA,
glutamate, histamine -1; monoamines, unclear, unknown 0); no gap junctions. The
simulator is `flysim.FlyBrain` (numpy) and its GPU port `flysim_gpu.FlyBrainGPU`
(torch, bit-identical spikes for a seed): v_rest -52 mV, v_thresh -45 mV, v_reset
-52 mV, tau_m 20 ms, refractory 2.2 ms, dt 0.2 ms, one set for all 165,122 neurons;
a presynaptic spike at step t adds its weights to the targets' membrane potential in
the same step t (no delay), as an instantaneous jump (no synaptic time constant); no
adaptation, no short-term plasticity, no sensory feedback. `cord/rhythm.py` `MODEL`
lists this and a test holds it to the sibling code.

MEASURED while sourcing this protocol (Shiu et al. 2024, Nature 634:210, Methods,
"Leaky integrate-and-fire model"): the model those LIF parameters were taken from is
not delay-free and not jump-synaptic. Its parameter list reads, verbatim, "tau = 5 ms
(synapse decay timescale [61]); T_dly = 1.8 ms (time delay from spike to change in
membrane potential from ref. [62])", with the synaptic conductance g_i incremented by
w_ji on a presynaptic spike and decaying with tau. Reference 61 is Jürgensen et al.
2021 (Neuromorph. Comput. Eng. 1:024008, a larval olfactory model) and reference 62 is
Paul et al. 2015 (Front. Cell. Neurosci. 9:29, larval neuromuscular junction release);
neither is an adult central measurement, and Shiu's 1.8 ms is a modelling choice.
Pugliese et al. (2025, Extended Data Fig. 5) copied the same set into their LIF check
("tau_membrane = 20 ms, tau_synaptic = 5 ms ... tdelay = 1.8 ms", dt = 0.01 ms). So
the stock `flysim` differs from the published Shiu model in two ways, the delay and
the synaptic decay, and property A below is the first of them. The second (a
synaptic time constant) is not a candidate of v2; it is recorded in section 4.E for a
later protocol, with the measured numbers found.

## 3. Candidate properties: what was found, what is fixed, what is dropped

Each property P has one equation, one parameter set, and is applied to every synapse
of the CNS (brain and cord alike); nothing is applied selectively to the cord, so no
choice of "where" can be tuned. The external Poisson drive is not a synapse (it sets
the driven cell's potential to threshold + 1 mV directly, as in v1) and is untouched
by every property.

### A. Conduction plus synaptic delay (RUN)

Equation. The fired vector of step t is added to the targets' potentials at step
t + d instead of step t: a ring buffer of d fired vectors precedes the sparse
product. Everything else is the stock model. With d = 0 the model is the stock model
bit for bit (a test of the Build agent).

MEASURED, adult Drosophila central-to-central synapse, paired recordings:

- Jeanne & Wilson 2015, Neuron 88:1014, Fig. 5C: "the latency between the PN spike and
  EPSP onset is 1.3 +/- 0.2 msec" (antennal-lobe projection neuron to lateral horn
  neuron, spike recorded in the presynaptic soma, so the value includes the
  presynaptic axon of ~100-200 um plus the synapse).
- Fişek & Wilson 2014, Nat. Neurosci. 17:280, Fig. 3: PN-to-lateral-horn EPSPs "with
  short and consistent latencies (<1.5 ms), indicative of monosynaptic connections".
- Kazama & Wilson 2008, Neuron 58:401, Fig. 1H: the disynaptic ("lateral") component of
  the PN response to antennal-nerve stimulation "is about 1.5 ms later than [the]
  direct component" (one extra synapse plus a short axon inside the antennal lobe).
- Tuthill & Wilson 2016, Cell 164:1046, Discussion: "about 3 msec from the time of a
  femur bristle neuron spike in the periphery to the onset of an EPSP in the VNC", a
  peripheral afferent with several mm of axon; it bounds what a longer axon adds.
- Kadas, Duch & Consoulas 2019, eNeuro 6:ENEURO.0181-19.2019, Fig. 1C, Tables 1-2:
  adult giant-fibre conduction velocity "2.07 +/- 0.21 m/s", delay "0.29 +/- 0.03 ms"
  over ~0.6 mm. The GF is the fly's fastest axon; thin descending axons are slower,
  and no measurement of a DN's brain-to-cord delay was found.

CHOSEN: **d = 7 steps = 1.4 ms** for every synapse. The measured mean is 1.3 ms;
the step grid is 0.2 ms; the mean is rounded up so that no synapse in the model acts
faster than the measured mean, and 1.4 ms lies inside the reported +/- 0.2 ms and
under Fişek's 1.5 ms bound. It is not Shiu's 1.8 ms because that number traces to a
larval neuromuscular junction paper, not to a central synapse. One value for every
synapse ignores axon length: a descending axon of ~1 mm would add of order 0.5 ms at
giant-fibre speed and more at the speed of a thin axon; that is a limit of A, stated
here, not a second parameter.

What A tests: whether the runaway, same-step, in-phase population oscillation of v1
depends on synapses acting within one 0.2 ms step.

### B. Spike-frequency adaptation (DROPPED: no measured parameter found)

The equation would have been w_i += b on a spike of i, w_i -= w_i dt / tau_w each
step, v_i -= w_i (an adaptation current of Brette-Gerstner form), which needs two
numbers measured in an adult Drosophila central neuron: the decay time constant
tau_w and either the per-spike increment b or an adaptation ratio (steady-state over
initial rate at a stated current) from which b follows given tau_w. Neither was
found. What was read, in full text, and did not contain a spike-frequency adaptation
time constant or ratio for an adult central neuron under current injection: Gouwens &
Wilson 2009 (J. Neurosci. 29:6239; passive properties only, Table 1), Kazama & Wilson
2008, Turner, Bazhenov & Laurent 2008 (J. Neurophysiol. 99:734; Kenyon cells: input
resistance >10 GOhm, membrane time constant >200 ms, threshold 21.5 +/- 5.6 mV above
rest, no adaptation numbers), Wilson & Laurent 2005, Nagel & Wilson 2016 (J. Neurosci.
36:4325, antennal-lobe LNs), Azevedo et al. 2020 (eLife 9:e56754, leg motor neurons:
input resistance ~150 / 300 / 700 MOhm and rest -68 / -60 / -48 mV for fast /
intermediate / slow, Fig. 3, no adaptation measured), Hürkey et al. 2023 (Nature
618:118, flight motor neurons: linear f-I over 3-30 Hz, Fig. 1e, no adaptation), Kadas
et al. 2017 (J. Neurosci. 37:10971; larval, not adult), Ryglewski, Kilo & Duch 2014
(Eur. J. Neurosci. 39:1572; adult MN5 spike shape only, Table 1), Srinivasan, Lance &
Levine 2012 (J. Neurophysiol. 107:1356; larval, f-I and first-spike delay only), Cao &
Nitabach 2008 (J. Neurosci. 28:6493) and Sheeba et al. 2008 (J. Neurophysiol. 99:976)
(clock neurons; spontaneous firing and input resistance only), Nagel & Wilson 2011
(Nat. Neurosci. 14:208; transduction adaptation of sensory neurons, no spiking
adaptation), Berger & Crook 2015 (Front. Comput. Neurosci. 9:139; states that its
model cannot produce adaptation), Zhao & Wu 1997 (J. Neurosci. 17:2187; cultured
embryonic "giant" neurons: "adaptive" defined as f_last / f_first < 0.7 over 600 ms
steps, 32 % of wild-type cells, Table 2, no time constant, not adult, not in situ),
Nguyen et al. 2022 (Front. Physiol. 13:845236; adult DN1p clock neurons, 300 ms steps
to 35 pA, "half-life" 2.8-6.9 ms and "plateau" 20.7-21.0 ms from a monoexponential
fit whose abscissa is not stated; a half-life of 3-7 ms is not an adaptation time
constant of the kind the equation needs, so it is not used). Not reachable (HTTP 403
at the publisher, not in PMC): Duch, Vonhoff & Ryglewski 2008 (J. Neurophysiol.
100:2525, adult MN5 in situ) and Choi, Park & Griffith 2004 (J. Neurophysiol. 91:2353,
larval motor neurons). So B is "not sourced", not "does not exist".

Rule applied: a property enters only with a parameter measured in Drosophila and
cited. B is therefore not run in v2. It can be reopened in a later protocol the day a
paper with tau_w and an adaptation ratio for an adult central neuron is in hand, with
the value fixed in writing before the run. No number of "order 100 ms" is taken from
elsewhere, because a number taken from a mammalian neuron or a guess would make any
result of B untraceable to the fly.

### C. Short-term synaptic depression (RUN)

Equation (Nagel, Hong & Wilson 2015, Methods "Modeling", their resource-depletion
formalism, which is Tsodyks-Markram depression without facilitation): each
presynaptic neuron j carries a resource A_j in [0, 1], initially 1. On a spike of j
the fired vector entry of j is scaled by A_j before the sparse product (every synapse
of j is scaled alike), then A_j <- f x A_j. Every step A_j += (1 - A_j) dt / tau_rec.
With f = 1 the model is the stock model bit for bit (a test of the Build agent).
Per-presynaptic-neuron, not per-synapse: the protocol shape allows it and a
per-synapse resource on 10,228,000 entries would be a second 40 MB state that the
sparse product cannot use without a rebuild each step.

MEASURED, adult Drosophila, the ORN-to-PN synapse in the antennal lobe (the only fly
synapse with a fitted depletion model that was found):

- Nagel, Hong & Wilson 2015, Nat. Neurosci. 18:56, Fig. 1c and Methods: the fit of the
  model above to EPSC trains evoked by antennal-nerve stimulation gives "f = 0.78" and
  "tau = 893 ms" for the whole EPSC; fitted separately, the fast EPSC component gives
  f = 0.77, tau = 1006 ms and the slow component f = 0.91, tau = 629 ms (Fig. 2d-e).
- Kazama & Wilson 2008, Neuron 58:401, Fig. 8F-G: depression of the same synapse
  during 20 Hz and 50 Hz, 500 ms trains, stronger for the stronger train.
- Not measured: depression at any central-to-central fly synapse with a fitted model.
  Jeanne & Wilson 2015 and Fişek & Wilson 2014 (PN-to-lateral-horn) report no
  short-term plasticity numbers.

CHOSEN: **f = 0.78, tau_rec = 893 ms**, the whole-EPSC fit, because the stock synapse
is one instantaneous jump with no fast/slow split. Applied to every presynaptic
neuron of the CNS. The ORN-to-PN synapse is a sensory-to-central synapse known for
strong depression; applying its constants to every synapse is the choice that keeps
the property attributable and untuned, and it is stated here as such: C tests "the
strongest measured fly depression, everywhere", not "the cord's own depression".

Arithmetic consequence, written before the run so it is not read as a result: under
sustained firing at rate r the resource settles near A = 1 / (1 + (1 - f) r tau_rec),
which is 0.84 at 1 Hz, 0.34 at 10 Hz, 0.10 at 45 Hz (v1's population oscillation)
and 0.033 at 150 Hz (the drive rate). A driven DN firing at v1's 350-430 Hz would
transmit ~1 % of its stock weight. Whether that quenches the ignition, leaves a
rhythm, or leaves silence is the measurement.

### D. The literature driver: DNg100 and DNb08 (RUN, on STOCK and on the best property)

MEASURED in this dataset (`graph.npz` `types`, exact string match; sides from the
annotation table's `somaSide`, read-only, no brain loaded):

| type | cells | graph indices | bodyIds | soma sides |
|---|---|---|---|---|
| DNg100 | 2 | 36, 46 | 10045, 10056 | L, R |
| DNb08 | 4 | 1910, 1941, 2047, 2386 | 12044, 12075, 12189, 12550 | R, R, L, L |
| DNa01 (v1) | 2 | 406, 704 | 10442, 10760 | L, R |
| DNa02 (v1) | 2 | 332, 130496 | 10360, 523769 | R, L |
| MDN (sanity) | 4 | 706, 1196, 1240, 2194 | 10763, 11288, 11332, 12348 | R, L, R, L |
| DNp09 (sanity) | 2 | 725, 1087 | 10783, 11177 | L, R |

No other type string contains "DNg100" or "DNb08" (the neighbours are DNg10,
DNg101-111 and DNb01-09). `type`, `flywireType` and `mancType` agree for all six
cells. The counts match Pugliese et al. (2025), who report a single DNg100 per side and
"two per side" for DNb08 in the male CNS.

MEASURED in the literature (Pugliese, Chou, Abe, Turcu, Lancaster, Tuthill & Brunton
2025, bioRxiv 10.1101/2025.09.12.675944, PMC13142387): in a rate model (tau ~ N(20 ms,
2 ms), r_max ~ N(200, 10) Hz, rectified tanh, no delays, no adaptation, no plasticity,
tonic constant input, 1 s replicates), DNg100 "reliably drove rhythmic activity in
front leg motor neurons" in MANC, FANC, the male CNS and BANC (Fig. 2a-e), DNb08 in
three of four (not BANC; Fig. 5b), at "~7-15 Hz", with coxa promotor / remotor phase
offsets (Fig. 4d) and "no consistent phase relationship ... between the left and right
coxa promotor motor neurons" (Fig. 4d-e), the core circuit having an eigenfrequency
of ~14 Hz; optogenetic activation raised stepping frequency with laser power. They
stimulated one cell type at a time with a constant input (I_stim 400 in the CNS
datasets for DNg100; 65-180 for DNb08 in MANC/FANC), not a Poisson rate.

CHOSEN: two drivers, run separately: **D1 = DNg100 (both cells)** and **D2 = DNb08
(all four cells)**, each cell at 150 Hz Poisson for 1.5 s after the 0.2 s warm-up,
exactly v1's drive form, so that only the identity of the driven cells changes
between v1 and D. 150 Hz is v1's rate (CHOSEN there from the flybrain roamer's
simulated rates; no measured DN rate exists for these cells) and is kept for
comparability, not because it is physiological. D is run on the STOCK model and on
P*, the best-scoring property of {A, C} by the rule in section 6, so that the
driver's effect and the property's effect are separable. BASELINE is
driver-independent: STOCK BASELINE is v1's (silent on 6/6) and P*'s BASELINE is
BASELINE_P* from the property block; neither is rerun for D.

### E. Recorded for a later protocol, not run in v2: the synaptic time constant

The stock synapse is an instantaneous jump; Shiu's is a 5 ms exponential (a modelling
choice, section 2). MEASURED in the fly: PN-to-Kenyon-cell EPSC decay 2.8 +/- 1.2 ms
and EPSP decay 11.5 +/- 5.3 ms (Turner et al. 2008, Fig. 3D); ORN-to-PN fast EPSC
tau_g = 9.3 ms and slow 80 ms (Nagel et al. 2015, Methods eqs. 3-4); PN-to-lateral-horn
EPSP time constant ~40 ms (Jeanne & Wilson 2015, Fig. 5C). A range, not one number, so
it would need its own preregistration. Not part of v2.

## 4. Conditions, seeds, drive

Runs (every run is 0.2 s silent warm-up + 1.5 s window = 1,000 + 7,500 = 8,500 steps
of 0.2 ms, from rest, chained by state exactly as v1's `run_one`; the property's
state, the ring buffer for A and the resource vector for C, is part of the chained
state and starts empty / at 1):

| block | model | condition | driver | seeds | runs |
|---|---|---|---|---|---|
| v1 (done) | STOCK | DRIVE, SCRAMBLED, BASELINE | DNa01+DNa02 | 0-5 | 18 (not rerun) |
| G0 gate | STOCK on the GPU | DRIVE | DNa01+DNa02 | 0 | 1 |
| A | STOCK + A | DRIVE_A, SCRAMBLED_A, BASELINE_A | DNa01+DNa02 | 0-5 | 18 |
| C | STOCK + C | DRIVE_C, SCRAMBLED_C, BASELINE_C | DNa01+DNa02 | 0-5 | 18 |
| D on STOCK | STOCK | DRIVE_D1, SCRAMBLED_D1, DRIVE_D2, SCRAMBLED_D2 | DNg100; DNb08 | 0-5 | 24 |
| D on P* | STOCK + P* | DRIVE_D1, SCRAMBLED_D1, DRIVE_D2, SCRAMBLED_D2 | DNg100; DNb08 | 0-5 | 24 |

85 new runs. Run order is the table order: G0, A, C, D on STOCK, D on P* (P* is
decided by the section-6 rule from the A and C blocks, in code, before the D-on-P*
block starts; the rule is fixed here, so the choice is not a judgement made on the
data).

- Seeds 0-5, the same integers as v1. The Poisson drive is drawn per step from the
  run's generator seeded with the seed (warm-up draws nothing), so for a given seed
  and driver the external spike trains are identical across STOCK, A and C: the
  models see the same input realisation. D's drivers have other cell counts, so their
  realisations differ from v1's; that is inherent and noted.
- SCRAMBLED: `cord.rhythm.scramble_vnc_targets(indices, vnc, seed)` unchanged (rng
  (seed, 1); every VNC-targeted entry's target permuted among such entries;
  out-degrees, weights and VNC in-degrees preserved), so seed s uses one and the same
  scrambled wiring in every block. BASELINE: no drive.
- The VNC definition, the populations (`build/motor_map.json`, `leg_groups`), the
  recorded neurons (all 708 motor neurons plus the DN sanity types) are v1's. The
  recorded set is extended by DNg100 and DNb08 (6 cells) in every v2 run, so their
  rates are reported undriven under DNa01+DNa02 and driven under D.
- Simulator: `flysim_gpu.FlyBrainGPU` on the RTX 3060, read-only import from the
  sibling checkout; one brain per process; refuse to load below 6 GB free RAM
  (`cord.rhythm.MIN_FREE_RAM_GB`); never two brain processes of our own.

Gate G0 (a check of the port, not a result): the STOCK DRIVE seed-0 run on the GPU
must reproduce v1's recorded spike arrays in `build/cord_spikes.npz` (`DRIVE__s0__steps`
and `__neurons`, restricted to the recorded neurons) bit for bit. If it does not, v2
does not start, and the mismatch is reported. Two further identity tests belong to
the Build agent: A with d = 0 and C with f = 1 reproduce STOCK bit for bit on a short
run with a toy drive.

## 5. Metrics

M1, M2, M3, M4 are v1's corrected metrics, imported from `cord/rhythm.py` and not
reimplemented: `bin_counts` (2 ms bins over the 7,500-step window), `m1_rhythm` (highest
strict local maximum of the normalised autocorrelation of all 381 leg motor neurons at
lags 34-100 bins = 14.7-5 Hz, above the 95th percentile of 200 bin-permutation
surrogates, rng (seed, 2)), `antiphase` (per segment, left vs right, peak a strict
local maximum within one M1 period, pass at 120-240 degrees; not evaluable if silent
or monotone; undefined if M1 gave no period), M3 the same for flexor vs extensor at
the femur-tibia joint (coxa-trochanter secondary; reported, never gating), M4 the
control clause, and `verdicts` for the rule. `CONSTANTS` of `cord/rhythm.py` are
written into the v2 result file unchanged, plus the v2 constants of this document.

Reported per run, no prediction attached, exactly as v1 reported them: mean rate per
leg motor neuron (per leg-side and overall), leg motor neurons active of 381, VNC
active fraction (of 22,743), brain neurons fired, CNS spikes per second, warm-up
spikes, wall seconds, DN rates (driven and sanity types, per cell with side).

Reported per run, new in v2 (descriptive, never gating):

- **M1d, the dominance flag**: `dominant_peak` of `cord/rhythm.py` (v1's post-hoc field,
  now preregistered as a report): the highest strict local maximum of the
  autocorrelation at any lag 1-100 bins, and whether the M1 band peak is that maximum
  (`dominant_lag_bins == peak_lag_bins`). An M1 pass whose band peak is a harmonic of
  a faster oscillation is a pass under v1's rule and is flagged here.
- **Dominant population frequency** = 1000 / (2 x dominant_lag_bins) Hz, per run, and
  the left-right zero-lag correlation per segment (from `antiphase`'s
  `zero_lag_value`).
- **DN saturation** = mean rate of each driven cell over the window / 150 Hz (v1: DNa01
  2.35, DNa02 2.84 under DRIVE).
- For C only: the mean resource A of the driven cells and of the 381 leg motor
  neurons over the window (from the chained state at the end, and the per-step mean
  if the Build agent records it), so "how depressed" is on the record.

Nothing is added to M1-M4, and the band, the bins, the surrogates and the phase
window are v1's.

## 6. PASS per property, and the best-scoring rule

PASS is v1's corrected rule, verbatim from `cord.rhythm.verdicts`: **M1 on >= 5/6
DRIVE seeds AND M2 anti-phase on >= 2/3 segments (>= 5/6 seeds each) AND M4
(SCRAMBLED fails M1 on >= 5/6 seeds, BASELINE fails M1 on 6/6)**. A seed's M2 and M3
count only if its M1 passed. It is evaluated once per (model, driver) block:

- PASS_A from (DRIVE_A, SCRAMBLED_A, BASELINE_A); PASS_C likewise.
- PASS_STOCK_D1 from (DRIVE_D1, SCRAMBLED_D1 on STOCK, v1's BASELINE); PASS_STOCK_D2
  likewise; PASS_P*_D1 and PASS_P*_D2 from the P* runs with BASELINE_P*.

STRICT (reported next to every PASS, not a replacement for it): PASS and M1d true on
>= 5/6 DRIVE seeds. v1's README promised that the next protocol would require the band
peak to be dominant; v2 keeps the v1 rule as the gating rule so that v1 and v2 are
compared on one rule, and carries the promise as STRICT. Section 8 says which of the
two counts as evidence.

Best-scoring property P* (decided in code from the A and C blocks, before D on P*
runs): score each property by the tuple (PASS, SCRAMBLED seeds failing M1 (0-6), M2
segments passing (0-3), DRIVE seeds passing M1 (0-6)) and take the lexicographic
maximum; on a tie, A (listed first). The order puts specificity to the wiring (M4)
before coordination (M2) before rhythm (M1), because M4 and M2 were v1's failures and
M1 passed through a harmonic. P* is run for D even if its score does not beat STOCK's
(False, 1, 0, 6); the cost is 24 runs and the driver comparison is the point of D.

## 7. Budget

One `FlyBrainGPU`: 2.5 GB host (the CSC arrays and annotations), ~200 MB device.
MEASURED on this machine (`flybrain/build/gpu_bench.json`, 2026-09-13): 0.73 ms per
step on the GPU with ~7.9 million spikes per second and one column, so 8,500 steps
cost ~6 s of stepping; the smoke trial (`build/smoke/SMOKE_README.txt`) took 12.5-14.8 s
of wall time for 10,000 steps with the spike log copied to the host. With the extra
state of A (a 7 x n x 1 ring of booleans) or C (an n-vector of resources and one
multiply per step) a run is expected at 7-20 s. 85 runs at 20 s is 28 minutes; six
scrambles (a permutation on the CPU, then the device operator rebuilt once per seed
per block; seconds each) add a few minutes; the analysis (`m1_rhythm` with 200
surrogates per run, `antiphase` per segment and leg) runs in seconds per run without a
brain. The whole of v2 is under an hour; if a run exceeds 60 s the runner stops and
reports rather than continuing into a different budget. CPU fallback: v1 took 26-51 s
per run on numpy, i.e. about 60 minutes for 85 runs; acceptable, slower, same spikes.

## 8. What would count as evidence

A property counts as **needed and sufficient under this drive** only if its block
PASSes STRICT: a rhythm in the stepping band that is the dominant oscillation of the
leg motor population, with left and right legs alternating in two of three segments,
that a degree-preserving scramble of the cord's wiring abolishes and that the
undriven cord does not show. A PASS that is not STRICT (the band peak is a harmonic
of a faster oscillation, as every v1 peak was) is reported as "passes v1's rule
through a harmonic" and is not counted as a walking rhythm. If STOCK + D1 or STOCK +
D2 PASSes STRICT while A and C do not, the missing piece was the driver, not the
model. If P* + D PASSes STRICT and neither P* alone nor STOCK + D does, the driver and
the property are both needed, and that is the finding. If nothing PASSes, the result
is that neither a 1.4 ms delay nor the strongest measured fly depression, each alone
at its measured value, nor the literature driver on either, rescues this LIF cord
under 150 Hz drive, and the next suspects are named in advance: the adaptation that
could not be sourced (B), the synaptic time constant (E), uniform 0.275 mV weights,
zero-weight neuromodulation, no gap junctions, no proprioceptive feedback, and a
drive of 150 Hz on two to four cells that ignites a third of the cord (v1's second
"next" question). Whatever the outcome, the reported numbers (dominant frequency, VNC
fraction, motor rates, DN saturation, and for C the resource) say what each property
did to the ignition, which is a result in itself. No property is retuned, no second
value is tried, no seed is added or dropped, and no metric is changed after the
first v2 run; a follow-up is a v3 with its own frozen document.

## 9. Files, and what the Build agent implements

To be produced by the run, none existing at the time of writing: `build/cord_v2_spikes.npz`
(recorded spikes of every v2 run, the scramble provenance, the per-run meta, the md5
of `graph.npz` and the annotations), `build/cord_v2_rhythm.json` (constants of this
document and of `cord/rhythm.py`, per-run metrics, the six PASS/STRICT verdicts, P*
and its score tuple, the G0 gate result, the model block with the property added),
`build/cord_v2_rhythm.png`, `build/cord_v2_run.log`. v1's files (`build/cord_rhythm.*`,
`build/cord_spikes.npz`) are read, never written.

Code (not written here; this document contains no simulator code): `cord/brain_props.py`
(the delay ring buffer and the presynaptic resource on the GPU port's `run_batch`, each
with an off-switch that reproduces STOCK bit for bit; nothing else changed in the
step), `cord/rhythm_v2.py` (the run list of section 4, the G0 gate, the P* rule, the
analysis by import from `cord/rhythm.py`, the figure), `tests/test_brain_props.py`
(off-switch identity; a delayed chain fires d steps later; a resource depletes by f
and recovers with tau_rec on a toy wiring), `tests/test_rhythm_v2.py` (the run list,
the P* rule on synthetic verdicts, the result file re-derives its verdicts, the
constants match this document). `cord/rhythm.py` may be edited only to expose its
pieces; `tests/test_rhythm.py` must pass unchanged. Run from the repository root:
`py -m cord.rhythm_v2` (one brain, the GPU), `py -m cord.rhythm_v2 --analyze` (no
brain), `py -m pytest -q`.

## 10. Constants, in one place

| constant | value | status |
|---|---|---|
| dt | 0.2 ms | MEASURED (stock simulator, Shiu 2024 parameter set) |
| warm-up / window | 0.2 s / 1.5 s = 1,000 / 7,500 steps | CHOSEN in v1, kept |
| drive rate | 150 Hz Poisson per driven cell | CHOSEN in v1, kept for comparability |
| v1 driver | DNa01 (2) + DNa02 (2) | CHOSEN in v1, kept as the property-block driver |
| D1 / D2 drivers | DNg100 (2) / DNb08 (4), all cells, both sides | MEASURED counts; CHOSEN as drivers after Pugliese 2025 |
| A: delay d | 7 steps = 1.4 ms, every synapse | MEASURED 1.3 +/- 0.2 ms (Jeanne & Wilson 2015 Fig. 5C); CHOSEN rounding up to the grid |
| B | dropped | no measured tau_w / ratio in an adult central neuron found; see 3.B |
| C: f, tau_rec | 0.78, 893 ms, per presynaptic neuron, every synapse | MEASURED (Nagel, Hong & Wilson 2015 Fig. 1c); CHOSEN whole-EPSC fit, presynaptic side |
| seeds | 0, 1, 2, 3, 4, 5 | CHOSEN in v1, kept |
| scramble | `scramble_vnc_targets`, rng (seed, 1) | CHOSEN in v1, kept |
| bins, band, surrogates, phase window | 2 ms; 5-15 Hz = lags 34-100; 200, p95, rng (seed, 2); 120-240 deg | CHOSEN in v1, kept |
| PASS | M1 >= 5/6 DRIVE and M2 >= 2/3 segments (>= 5/6 each) and M4 (SCRAMBLED fails >= 5/6, BASELINE fails 6/6) | CHOSEN in v1, kept |
| STRICT | PASS and M1d on >= 5/6 DRIVE seeds | CHOSEN here (v1's stated next step), reported |
| P* rule | lexicographic max of (PASS, M4 scrambled fails, M2 segments, M1 seeds); tie -> A | CHOSEN here, before data |
| G0 | GPU STOCK DRIVE seed 0 == v1 spikes bit for bit | CHOSEN gate |
| RAM rule | > 6 GB free before loading; one brain per process | CHOSEN (machine rule) |
| run-time stop | any single run > 60 s stops the protocol | CHOSEN budget guard |

## References

- Azevedo, A. W., Dickinson, E. S., Gurung, P., Venkatasubramanian, L., Mann, R. S. &
  Tuthill, J. C. (2020) A size principle for recruitment of Drosophila leg motor
  neurons. eLife 9:e56754. PMC7347388.
- Berger, S. D. & Crook, S. M. (2015) Modeling the influence of ion channels on neuron
  dynamics in Drosophila. Front. Comput. Neurosci. 9:139. PMC4649037.
- Cao, G. & Nitabach, M. N. (2008) Circadian control of membrane excitability in
  Drosophila melanogaster lateral ventral clock neurons. J. Neurosci. 28:6493. PMC2680300.
- Fişek, M. & Wilson, R. I. (2014) Stereotyped connectivity and computations in
  higher-order olfactory neurons. Nat. Neurosci. 17:280-288. PMC3992254.
- Gouwens, N. W. & Wilson, R. I. (2009) Signal propagation in Drosophila central
  neurons. J. Neurosci. 29:6239-6249. PMC2709801.
- Hürkey, S., Niemeyer, N., Schleimer, J.-H., Ryglewski, S., Schreiber, S. & Duch, C.
  (2023) Gap junctions desynchronize a neural circuit to stabilize insect flight.
  Nature 618:118. PMC10232364.
- Jeanne, J. M. & Wilson, R. I. (2015) Convergence, divergence, and reconvergence in a
  feedforward network improves neural speed and accuracy. Neuron 88:1014-1026. PMC5488793.
- Jürgensen, A.-M., Khalili, A., Chicca, E., Indiveri, G. & Nawrot, M. P. (2021) A
  neuromorphic model of olfactory processing and sparse coding in the Drosophila larva
  brain. Neuromorph. Comput. Eng. 1:024008. (Shiu 2024's ref. 61; not read.)
- Kadas, D., Duch, C. & Consoulas, C. (2019) Postnatal increases in axonal conduction
  velocity of an identified Drosophila interneuron require fast sodium current.
  eNeuro 6:ENEURO.0181-19.2019. PMC6709211.
- Kadas, D., Klein, A., Krick, N., Worrell, J. W., Ryglewski, S. & Duch, C. (2017)
  Dendritic and axonal L-type calcium channels cooperate to enhance motoneuron firing
  output during Drosophila flight. J. Neurosci. 37:10971. PMC8130532.
- Kazama, H. & Wilson, R. I. (2008) Homeostatic matching and nonlinear amplification at
  identified central synapses. Neuron 58:401-413. PMC2429849.
- Nagel, K. I. & Wilson, R. I. (2011) Biophysical mechanisms underlying olfactory
  receptor neuron dynamics. Nat. Neurosci. 14:208. PMC3030680.
- Nagel, K. I., Hong, E. J. & Wilson, R. I. (2015) Synaptic and circuit mechanisms
  promoting broadband transmission of olfactory stimulus dynamics. Nat. Neurosci.
  18:56-65. PMC4289142.
- Nagel, K. I. & Wilson, R. I. (2016) Mechanisms underlying population response dynamics
  in inhibitory interneurons of the Drosophila antennal lobe. J. Neurosci. 36:4325.
  PMC4829653.
- Nguyen, D. L., Hutson, A. N., Zhang, Y., Daniels, S. D., Peard, A. R. & Tabuchi, M.
  (2022) Age-related unstructured spike patterns and molecular localization in
  Drosophila circadian neurons. Front. Physiol. 13:845236. PMC8959858.
- Paul, M. M. et al. (2015) Bruchpilot and synaptotagmin collaborate to drive rapid
  glutamate release and active zone differentiation. Front. Cell. Neurosci. 9:29.
  (Shiu 2024's ref. 62, the source of its 1.8 ms delay; not read.)
- Pugliese, S. M., Chou, G. M., Abe, E. T. T., Turcu, D., Lancaster, J. K., Tuthill, J. C.
  & Brunton, B. W. (2025) Connectome simulations identify a central pattern generator
  circuit for fly walking. bioRxiv 10.1101/2025.09.12.675944. PMC13142387.
- Ryglewski, S., Kilo, L. & Duch, C. (2014) Sequential acquisition of cacophony calcium
  currents, sodium channels and voltage-dependent potassium currents affects spike
  shape and dendrite growth during postembryonic maturation of an identified
  Drosophila motoneuron. Eur. J. Neurosci. 39:1572. PMC4433752.
- Sheeba, V., Gu, H., Sharma, V. K., O'Dowd, D. K. & Holmes, T. C. (2008) Circadian- and
  light-dependent regulation of resting membrane potential and spontaneous action
  potential firing of Drosophila circadian pacemaker neurons. J. Neurophysiol. 99:976.
  PMC2692874.
- Shiu, P. K. et al. (2024) A Drosophila computational brain model reveals sensorimotor
  processing. Nature 634:210-219. PMC11446845.
- Srinivasan, S., Lance, K. & Levine, R. B. (2012) Segmental differences in firing
  properties and potassium currents in Drosophila larval motoneurons. J. Neurophysiol.
  107:1356. PMC3311690.
- Turner, G. C., Bazhenov, M. & Laurent, G. (2008) Olfactory representations by
  Drosophila mushroom body neurons. J. Neurophysiol. 99:734-746.
- Tuthill, J. C. & Wilson, R. I. (2016) Parallel transformation of tactile signals in
  central circuits of Drosophila. Cell 164:1046-1059. PMC4879191.
- Wilson, R. I. & Laurent, G. (2005) Role of GABAergic inhibition in shaping odor-evoked
  spatiotemporal patterns in the Drosophila antennal lobe. J. Neurosci. 25:9069.
  PMC6725763.
- Zhao, M. L. & Wu, C. F. (1997) Alterations in frequency coding and activity dependence
  of excitability in cultured neurons of Drosophila memory mutants. J. Neurosci.
  17:2187-2199. PMC6793766.
- Not reachable (publisher 403, not in PMC): Duch, C., Vonhoff, F. & Ryglewski, S. (2008)
  J. Neurophysiol. 100:2525; Choi, J. C., Park, D. & Griffith, L. C. (2004) J.
  Neurophysiol. 91:2353.
