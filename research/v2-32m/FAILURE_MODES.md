# 32M failure modes (roadmap §4.1 step 3; the 17M file is not assumed to carry over, rules v2 §2)

Opened after Generation 1 (g32-1 + g32-1c) and the Fable audit G32-1 (finding G9). Numbers come from
`research/v2-32m/judged_g32-1{,c}.json` and the raw run files they cite. JevBench readings are "Self-run on JevBench
public items, unofficial" and never select.

## F32-1: injection resistance is a seed lottery at every screened lr (found in g32-1 / g32-1c, 2026-10-30)

- **Evidence.** Gate 1 injection error by run:

  | encoder lr | seeds | injection error |
  |---|---|---|
  | 5e-5 | s0, s1 | .183, .390 |
  | 8e-5 | s0, s1 | .107, .213 |
  | 1.2e-4 | s0, s1, s2, s3 | .047, .022, .218, .297 |

  - None crosses the .40 collapse line, but the 4-seed spread at the chosen lr is .275 (noise floor .149, Fable G4).
  - The spread is driven by wording 2 (recall .94 / .98 / .67 / .36 by seed at lr 1.2e-4, Fable G5).
  - Reference: 17M champion g20-nodrop-s4 .080.
- **Reading.** The training mix has two injection wordings; whether the second one generalises depends on the seed,
  not the lr. A floor-relative rule cannot see this: a recipe averaging .29 would pass against a .149 floor.
- **Consequence (adopted G5).** Gen 2 pre-registers an absolute injection rule (recipe mean and a per-seed
  collapse count) before any lr above 1.2e-4 is judged.

## F32-2: CondaQA and needle stay near chance at 32M (found in g32-1, 2026-10-30)

- **Evidence.** 4-seed means at lr 1.2e-4: CondaQA error .531 (17M floor seeds .540-.547), needle .492 (17M seeds
  .63-.66). Every g32-1 arm is within .50-.62 on CondaQA.
- **Reading.** The capacity step that gave +4.0 pt calib-dev and +7 pt JevBench did not move negation-sensitive
  reading (CondaQA stays out of the mix after the 17M −2.3 pt cost). Needle improved over 17M but is still a coin flip
  on a binary slice. Both are data-bound, not capacity-bound, on current evidence.

## F32-3: two-seed screens overstate the winner (found in g32-1c, 2026-10-30)

- **Evidence.** lr 1.2e-4 calib-dev: screen seeds s0-s1 .8091 / .8030 (mean .8061), confirm seeds s2-s3 .7966 /
  .7932 (mean .7949); 4-seed mean .8005, seed SD .0071.
- **Reading.** Picking the best of three arms on two seeds selects for lucky seeds (winner's curse); the confirm pair
  regressed by 1.1 pt, about one and a half seed SDs.
- **Consequence (adopted G4).** Any setting the loop decides on gets 4 seeds; screens report ranks, not effect sizes.

## Not a failure mode: the 32M scale step

calib-dev +4.0 pt over the 17M g20 recipe on the same data, render and auxiliary terms (every lr arm cleared the 17M
.762 ceiling); JevBench +7 pt (easy .891 vs .729, original .448 vs .417, hard .322 vs .261). The 17M ceiling was
capacity-bound. The §7 gap is 24 correct of 231, mostly on the easy + original files.
