# Day two: two more questions for the cord

2026-09-13. Both protocols were written and committed before any of their data
existed (`cord/PROTOCOL_V2.md`, `cord/PROTOCOL_REFLEX.md`, commit 7d21c35).
Both ran once. Neither changed a constant afterwards.

A note on review. Every earlier result in this repository went through an
adversarial review and a fix pass before it was committed. Today the review of
cord protocol 2 did not run, and the reflex review ran but its fixes were not
applied, because the tooling that runs those passes ran out of capacity. The
reflex review's findings are written out below instead. Treat both results as
recorded, not yet reviewed to the standard of day one.

## Cord protocol 2: measured neuron properties, one at a time

**Question.** Stage 1 found that the stock simulator's cord, driven through
DNa01 and DNa02 at 150 Hz, ignites into a 45.5 Hz population oscillation that
scrambled wiring reproduces. Does adding one measured property of fly neurons
change that into a walking rhythm?

**What was added, alone each time.**

- **A, synaptic delay of 1.4 ms** on every synapse (7 steps of 0.2 ms). Measured
  1.3 ± 0.2 ms spike-to-EPSP onset at a central fly synapse (Jeanne and Wilson
  2015, Neuron 88:1014, Fig. 5C), under 1.5 ms (Fişek and Wilson 2014), about
  1.5 ms per synaptic stage (Kazama and Wilson 2008).
- **C, short-term depression**, release fraction 0.78 and recovery 893 ms, per
  presynaptic neuron. Fitted at the ORN-to-PN synapse (Nagel, Hong and Wilson
  2015, Nat. Neurosci. 18:56, Fig. 1c). Applied to every synapse, which is more
  than that measurement supports; the protocol says so.
- **B, spike-frequency adaptation, was dropped.** No adult Drosophila central
  neuron measurement of its parameters was found in sixteen papers read in
  full. The rule was measured and cited, or left out.
- **D, a different driver:** DNg100 (2 cells) and DNb08 (4 cells), the
  descending neurons Pugliese et al. 2025 used, on the stock cord and on the
  best-scoring property.

**Gate.** The GPU simulator with every property switched off reproduced stage
1's seed-0 run spike for spike (132,455 spikes).

**Verdicts.** 85 runs, six seeds per condition, stage 1's corrected metrics.

| block | M1 band peak (need 5/6) | band peak is the dominant peak | M2 left-right anti-phase (need 2/3) | M4 scrambled fails M1 (need 5/6) | dominant population frequency | PASS |
|---|---|---|---|---|---|---|
| stage 1 stock | 6/6 | 0/6 | 0/3 | 1/6 | 45.5 Hz | false |
| A, delay | 6/6 | 0/6 | 0/3 | 5/6 | 125 Hz | false |
| C, depression | 4/6 | 2/6 | 0/3 | 4/6 | cord nearly silent | false |
| DNg100 on stock | | 0/6 | 0/3 | 3/6 | 45.5 Hz | false |
| DNb08 on stock | | 0/6 | 0/3 | 0/6 | 45.5 Hz | false |
| DNg100, DNb08 on A | | | 0/3 | 3/6, 1/6 | 125 Hz | false |

Blank cells are in `build/cord_v2_rhythm.json`; the table carries only the
columns that decide the verdict.

**What happened.**

- The delay did not create a rhythm. It moved the runaway from 45.5 Hz to
  125 Hz, an 8 ms period, and every band peak was a harmonic of it. It did make
  the scrambled cord fail on 5 of 6 seeds, the one thing it changed.
- Depression stopped the runaway and the cord with it: a burst in the first
  100 ms, then leg motor neurons at 1.5 Hz on average.
- Neither published driver escaped the ignition.

**Reading.** Under these conditions, neither a measured delay nor measured
depression, alone, nor the literature's drivers, turns this cord's activity
into a walking rhythm. Every M1 pass in every block is a harmonic of a faster
population oscillation, except where the cord barely fires. This is a finding
about this simulator with one property added at a time. It is not a finding
about the animal, and it does not test properties in combination.

**One limit found in the metric.** A perfectly balanced left-right anti-phase
rhythm makes the all-leg population beat at twice its frequency, so the
dominance check would call a true rhythm's band peak a harmonic. Nothing here
came close to that case, but a later protocol should score the two sides
separately.

**One finding about the model's lineage.** Shiu et al. 2024, whose parameters
this simulator took, list a 1.8 ms delay and a 5 ms synaptic decay in their
methods. The simulator used here omits both. Pugliese et al. 2025 kept both and
reported within-leg alternation. This project has not yet tested the synaptic
decay, or the two together.

**Files.** `cord/brain_props.py` (the properties on the GPU simulator, 19
tests), `cord/rhythm_v2.py` (the 85-run grid, 39 tests),
`build/cord_v2_rhythm.json`, `build/cord_v2_rhythm.png`,
`build/cord_v2_run.log`, `build/cord_v2_props_bench.json`. The spike file
`build/cord_v2_spikes.npz` (5.9 MB) is not committed.

## The leg-reflex test

**Question.** Does bending one knee on the real body, through the cord's own
proprioceptors, make the knee's flexor and extensor motor neurons respond with
the resistance-reflex sign the literature reports? An extension step should
excite the flexors (Azevedo et al. 2020; Lee et al. 2025).

**What ran.** 312 trials on the GPU simulator. An 18 degree step at 180
degrees per second on the left front, middle and hind knees, extension and
flexion, six seeds, real and scrambled wiring. Two arms: STANDING, with every
mapped proprioceptor driven, and LOCAL, with only the perturbed leg's
chordotonal cells driven.

**Verdict: NOT EVALUABLE.** No reflex was shown, and the protocol's rules say
the data cannot show one either way.

- **LOCAL is not evaluable because the cord ignites.** Driving only 17 to 65
  chordotonal cells of one leg at their resting rate puts 15 to 18 percent of
  the nerve cord into firing within each 10 ms step, before any perturbation.
  A reflex read on top of that is not a reflex, and the protocol's runaway
  gate says so.
- **STANDING is void, not merely not evaluable.** This correction comes from
  the review and replaces the run report's reading. Posing the knee shifts the
  body's standing load across the other legs, so their load-sensing cells
  change by 36 to 176 Hz, and in every flexion case the perturbed leg's own load
  cells saturate at 200 Hz. The flexion stimulus is dominated by a whole-body
  load change rather than the knee angle. The protocol's apparatus check says
  such a failure voids the arm. The run report had understated those changes
  a thousandfold and had read the check as passing once contact was excluded.
- In no case, in either arm, did the flexor-minus-extensor response pass its
  sign test beyond two standard errors. Per-seed values swung by hundreds of Hz
  and changed sign. The scrambled control also showed nothing.
- The closed-loop part, where the cord would drive the knee back, did not run.
  Its gate requires an open-loop pass first.

**Two smaller corrections from the review.**

- The run report compared this test's active fraction with stage 1's, but they
  measure different things: neurons firing within one 10 ms step here, neurons
  firing at any time during the drive window there, over different neuron sets.
  No ratio between them is claimed.
- The protocol said the left front claw touches the floor and that flexion
  lifts it. The data show the reverse: that claw carries zero force in the
  body's keyframe, and flexion presses it into the floor at 41 to 50 dyn.

**Files.** `body/reflex.py` (42 tests), `build/reflex_openloop.json`,
`build/reflex.png`, `build/reflex_openloop_run.log`, and the quick-run files.

## Where this leaves the project

Three protocols and one stage-1 test now agree. This simulator's nerve cord,
with uniform neurons, ignites under any sustained input: descending drive,
published drivers, or resting proprioceptive drive on one leg. A single
measured property either moves the runaway or silences the cord. Nothing so
far has produced a walking rhythm or a reflex from the wiring.

The next test was designed but not run. It replicates the one published model
that reported within-leg alternation, Pugliese et al. 2025, with its delay and
synaptic decay together, on this pipeline. If that reproduces their result,
the body gets a real open-loop trial. If it does not, the difference between
their setup and this one is the next thing to find.
