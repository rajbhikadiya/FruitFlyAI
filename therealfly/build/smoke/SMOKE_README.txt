SMOKE ONLY, NOT A STAGE-2 RESULT.

Stage 1 (build/cord_rhythm.json) reports PASS = false, so the full stage-2 experiment
(3 conditions x 4 seeds x 5 s) has not been run. This folder holds one DRIVE trial,
seed 0, 2 s, force mode, K = 1, on the real brain (FlyBrainGPU on cuda) and the real
flybody body, run to check that brain, coupling, body and scorer connect end to end.
S4 (needs SCRAMBLED) and the stage-2 PASS rule were not computed. Nothing is concluded
from it. It exists twice, because the coupling changed between the two runs:

placeholder_signs/   the first smoke, with SIGN_DEFAULT = +1 on every joint. The review
                     of this run found the knee's sign inverted: the model's tibia joint
                     OPENS with +q (interior angle 11.8 deg at -1.35 rad, 88.9 at 0,
                     163.2 at +1.3), and the coupling put the flexor pool on positive
                     ctrl, so the dominant extensor activity (T1L 163 Hz vs flexor 32;
                     T2L 318 vs 10; T3R 100 vs 27) was sent as flexion: mean tibia ctrl
                     negative on all six knees (-0.16 to -0.76), five of six reach the
                     flexion limit (-1.33 to -1.39 rad; T1R reaches -1.07) and four end
                     there, fell at 0.22 s (min height 0.044 cm, |roll| to 3.09 rad),
                     S2 0/6, S3 -0.11 cm. The
                     collapse follows from the inverted sign and says nothing about the
                     connectome. Kept as the record of what the placeholder did.

(this folder)        the same trial with the measured signs of build/sign_map.json
                     (body/signs.py: 50 ms pulses on all 48 leg actuators, all clean,
                     +ctrl raises q on every one; kinematic proxies at the range ends;
                     tibia, femur and tarsus carry -1, coxa swing on T1/T2 and coxa
                     twist +1; coxa_abduct, femur_twist and the T3 coxa swing stay on
                     the +1 placeholder, disclosed, because no sign is assignable from
                     the muscle name or the proxy is not monotonic). The brain is open
                     loop, so its pool rates are the same to the bit (T1L 32.1 / 163.2
                     Hz). Now the extensor activity extends: mean tibia ctrl positive on
                     all six knees (+0.16 to +0.76), every knee reaches its EXTENSION
                     limit (+1.31 to +1.32 rad) and four of six end there (T1R and T3L
                     fold again after the body is over), and the fly is thrown over
                     instead of folding: fell at
                     0.06 s (min height 0.044 cm, |pitch| to 0.95 rad, |roll| to 3.14
                     rad, i.e. on its back), S2 0/6 legs, S3 -0.26 cm forward (planar
                     0.18 cm), 12.5 s wall. The sign is right and the fly still does not
                     stand under this drive at K = 1; that is what the smoke shows, and
                     it is reported, not hidden. For comparison the same body with every
                     ctrl at zero (the NODRIVE physics) stands 1.76 s and settles at
                     0.078 cm.

Scoring. S1-S3 were computed with the code of body/openloop.py, whose S2 statistic
departs from the written preregistration in three logged ways (high-pass, prominence,
fundamental rule; constants.deviations in the npz meta). The written rule's bare
statistic is reported next to it: on the measured-signs smoke the bare rule passes
5/6 legs (band maxima 0.60-0.95 against thresholds 0.16-0.19) where the implemented
rule passes 0/6, because a knee that swings once from one limit to the other has an
autocorrelation near 1 at every short lag; the zero-ctrl body passes the bare rule on
6/6 legs for the same reason. That disagreement is the reason the deviations exist,
and it is logged, not tuned. S4 in the runner is the strict preregistered rule
(SCRAMBLED fails S2 on every seed); an earlier one-seed margin was removed before any
stage-2 trial was scored.

Files: openloop_DRIVE_0.npz (every step: joints, contacts, height, pool rates, ctrl),
openloop_DRIVE_0.mp4 (100 frames, 640x480 fly + joint panel), frame_first/mid/last.png.
The npz meta records the coupling's signs_source and the placeholder list.
