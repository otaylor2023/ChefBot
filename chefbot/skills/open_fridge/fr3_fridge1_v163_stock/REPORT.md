# FR3 refrigerator-opening research report

The selected robot program is **`skills/final/main.py`**, an exact copy of **v163**, lab digest **`eb4c49433dde`**. It uses RGB-D geometry and measured whole-body motion, with **no model, detector, or segmentation calls**.

On 160 unique development scene/seed pairs it achieved **160/160 at 60° and 157/160 at 85°**, averaging **33.1216 seconds and $0 per episode**. The final validation submission achieved **24/24 aggregate successes**, averaging **31.3754 seconds**. Validation exposes one success field, not separate 60° and 85° rates. These are measured simulation results, not a guarantee on unseen fridges or the physical robot.

## Approach

The program uses public pole and wrist RGB-D frames, calibrated camera transforms, measured flange/base poses, and finger width. It never reads scene identifiers, simulator state, stored fridge geometry, or run artifacts. The pole camera is observed before and after seven seconds of hand preparation. The views have nearly the same camera pose and calibration; their main difference is arm occlusion. Cameras are retried separately, and a cached frame can preserve availability after a camera error.

Canny/Hough lines propose vertical bars. Reachable depth samples remove distant surfaces and much of the robot. Foreground depth, physical vertical extent, projected width, and an initial front-facing-surface prior screen candidates. Ranking favors protruding bars near a reachable grasp height and the stated approach distance. Grouping counts support from distinct views. Neighboring bars and the supplied away-from-hinge starting arrangement help choose a door and hinge side. These are geometric priors for this starting arrangement, not general appliance recognition.

A visible RGB line can also propose a parallel opposite boundary 20 or 40 mm away on either side, with pixel separation calculated from public depth and intrinsics. These candidates pass the same depth, orientation, width, ranking, and suppression checks as real edge pairs. This supports a weak or occluded opposite boundary without storing a particular handle shape.

Arm and base approach together over six seconds. Wrist depth modes and connected foreground components refine the bar. Seating tries lateral offsets of 0, ±15, and ±30 mm, using measured tracking error to choose insertion. The tool pose accounts for the fingers' 45° closing axis and pad center 129 mm from the flange. Continuous `gripper_move(0, 0.1)` closure can push up to the API's 70 N limit. Empty closure can trigger deeper insertion; at most two bounded reacquisition attempts are allowed. Width is a contact proxy, not measured force or proof of enclosure.

The controller follows measured pad motion, fits an opening arc, increases pull lead when stalled, and moves the base to support the arm's asymmetric reach. Consistent contradictory motion can reverse hinge direction once. A general 0.5 m radius prior is updated from observed motion.

A pregrasp wrist panel fit becomes the closed reference only with sufficiently low residual. Late panel estimates use tighter local support, inlier, span, and residual checks. Accepted estimates slow the last increments and can trigger a one-second measured-pose hold at a visual estimate of 88°. Otherwise the controller uses its hand-motion stopping rules. Low fit residual is not an angle-accuracy certificate: earlier experiments showed biased relative estimates and outliers despite qualified fits. The returned `ok` is not an independent correct-door or retained-opening certificate.

The program stops on its angle, tracking/stall, slip, iteration, or time conditions, leaving the final command active. It has no general obstacle planner or force feedback. Release, later navigation, and long-term retention were not established.

## Final development comparison and selection

The complete comparison contains all 20 development scenes at seeds 0, 1, 3, 6, 7, 8, 9, and 10. Every pair appears once per policy. These are familiar development scenes with varied perturbations, not unseen-model tests. All frozen trials count, including late slips and unsuccessful returns; successful repetitions never replace original failures.

| Complete 160-pair policy | At least 60° | At least 85° | Mean world time |
|---|---:|---:|---:|
| v128, original geometric policy | 156/160 | 155/160 | 34.1194 s |
| v158, orientation screening only | 158/160 | 153/160 | 34.1369 s |
| v161, shorter fragments | 159/160 | 157/160 | 33.3537 s |
| v163, one-edge support | 160/160 | 157/160 | 33.1216 s |

The previous selected hybrid, v124, has normal-operation evidence on 79 pairs. Sixty cover every scene at seeds 0/1/7, eight are targeted seed-3 cases, and eleven are selected seed-9/10 cases. The eleven were chosen after observing failures of the geometric baseline. Therefore this matched subset is informative but not an unbiased fresh suite.

| Matched 79-pair policy | At least 60° | At least 85° | Mean world time |
|---|---:|---:|---:|
| v124, one small image-model call | 78/79 | 77/79 | 34.0533 s |
| v161, shorter fragments | 78/79 | 77/79 | 33.5076 s |
| v163, one-edge support | 79/79 | 77/79 | 32.8571 s |

The selection decision is recorded in `research_log.md`; it uses the completed development comparisons and final aggregate validation, prioritizing opening success before speed and cost. Exhaustion of the development model budget was not itself a reason to select a zero-model policy. The hybrid already costs much less than one cent. Repeated tuning and small samples do not establish a statistically certain generalization advantage. The [failure-count figure](analysis/figures/final_candidate_failures.png) keeps denominators and both thresholds explicit.

v163 improves the full 160-pair 60° count from v161’s 159 to 160, while tying its 157 successes at 85° and slightly reducing mean time. Against the hybrid on 79 shared pairs, it improves 60° success from 78 to 79 and ties the 77 successes at 85°, reducing mean time by 1.20 s. The 85° tie hides exchanged failures: it rescues dev02 seed0 and dev08 seed10 but regresses on dev11 seed3 and dev17 seed7. The broader matched comparison and aggregate validation support this selection; they do not erase those regressions.

## Validation and exact-package verification

Only the public aggregate interface was used for all six validation submissions. No separate validation 85° result is available.

| Version | Aggregate success | Mean world time | Mean model dollars |
|---|---:|---:|---:|
| v42 | 0.708 over 24 | 34.8442 s | $0.0023 |
| v66 | 0.875 over 24 | 40.6475 s | $0.0026 |
| v82 | 0.833 over 24 | 33.4387 s | $0 |
| v124 | 24/24 | 33.0662 s | $0.0005 |
| v128 | 24/24 | 30.6646 s | $0 |
| v163, selected final | 24/24 | 31.3754 s | $0 |

Final validation job: `val-103251-05ad`. The exact final-package smoke, `dev-103842-c304`, opened to **88.11° in 31.80 s**, with no model calls or model cost. Its keyframes were reviewed. Smoke/repeated episodes are excluded from the 160 unique-pair comparison.

A second actual-final video check on dev08 seed10, `dev-103852-437f`, opened the fridge to **90.00° in 33.40 s**. External keyframes show the fridge opening, resolving the earlier wrist-crop ambiguity. The hand nevertheless loses grip after opening, so this verifies opening rather than sustained enclosure. Both final-package checks report zero sandbox blocks. The final validation aggregate also reports zero harness errors and sandbox blocks.

```sh
./lab run skills/final --scene dev_00_bottom_freezer --seed 0
```

## What worked and what did not

The example reached toward handles but opened neither of its two test doors. Useful subsequent changes included deeper enclosure, continuous closure, adaptive pull lead, base motion, bounded recovery, hinge correction from measured motion, and recovering observations after preparation. Every tested version remains in its own directory; the full experiment history is in `research_log.md`.

| Experiment | Measured outcome | Interpretation |
|---|---|---|
| v66 earlier checkpoint | 71/80 at 60°, 69/80 at 85°; 39.54 s, $0.002445 | Superseded |
| v92 learned detector plus depth | 118/120 and 116/120; 33.98 s, $0 | Strong when service worked, but later unavailable |
| v123 unqualified visual stopping | 118/120 and 101/120 | Biased closed references make angle stopping unreliable |
| v128 qualified visual stopping | 118/120 at both thresholds; 33.85 s | Useful baseline; fresh forty then scored 38/40 and 37/40 |
| v137 postgrasp reference and five-second hold | 118/120 and 116/120; 37.35 s | Reject broad replacement |
| v138 four-second approach | 116/120 and 112/120; 31.42 s | Reject reliability loss for speed |
| v148 simpler controller, five-second hold | 118/120 and 116/120; 36.63 s | Two doors collapsed in the first second |
| v157 foreground threshold 15→5 mm | 60/64 and 57/64 versus 60/64 and 59/64 | Reject |
| v158 orientation screening, original threshold | 62/64 and 61/64 initially; 158/160 and 153/160 broadly | Recognition rescues did not outweigh four new 85° misses |
| v159 lower threshold plus orientation screening | 62/64 and 60/64 | Reject combination |

The shorter-fragment experiment addressed a public-image diagnosis: real edges of the correct bar overlapped for 46 pixels, below the original 55-pixel minimum. Its intended case changed from −0.01°/70.73 s to 88.75°/28.00 s. Its full score is reported above. It still missed a curved bar, retained one biased-angle miss, and introduced a late-slip miss.

One-edge proposals rescued both remaining recognition cases in the initial 64-pair comparison. They scored 64/64 at 60° and 63/64 at 85° in 32.79 s, versus the parent's 62/64 and 61/64 in 35.14 s. The complete 160-pair result, including subsequent regressions, determines the final decision. The curved-bar case opened to 89.83° but then lost contact; the other recognition rescue ended at 88.00° with a nonempty grip. A former biased-angle failure passed through motion fallback because no late visual estimate was accepted. That is not evidence of a general estimator fix. Additional proposal support is not causal proof for every changed trajectory.

Several targeted controller changes helped individual failures but were not combined without testing. Slower late pull chunks improved a 26-case retention set from 25/26 and 23/26 to 25/26 and 24/26; beginning slowdown earlier added 0.53 s without another success. A lateral retry improved an 18-case fast-approach set from 16/18 and 14/18 to 17/18 and 16/18, but one gain occurred without the changed branch. A late recovery permission rescued one 85° miss at a cost of 10.14 s in that episode. These components are not silently included in the selected policy.

Reaching an angle, returning success, and retaining a grasp are different observations. Of 80 five-second holds in v148, 74 ended with nonempty fingers and 78 above 85°. Two doors fell from about 89–90° to 74–75° within the first second. The orientation-only v158 also had two collapses during its existing one-second hold. No longer hold is needed to expose that failure. See the [whole-hold trajectories](analysis/figures/simple_controller_long_holds.png). The final controller retains the tested one-second completion hold rather than an untested retention patch.

## Time, cost, and known failure modes

Final development world time: mean **33.1216 s**, median **31.50 s**, p90 **40.80 s**, maximum **55.87 s**. **160/160** episodes finished under one minute. The expected operating range from these trials is about half a minute, with **$0 in model charges**. There are no external model-service dependencies. World time includes computation while the simulation continues; it is not host execution time.

All final-policy development misses at 85° are listed, including those passing 60°:

| Scene/seed | Final angle | World time |
|---|---:|---:|
| dev_17_french_door_s7 | 82.83° | 29.60 s |
| dev_01_french_door_s8 | 63.46° | 55.73 s |
| dev_11_single_door_s3 | 82.96° | 55.87 s |

Dev01 seed8 keeps about 25 mm finger width but exhausts 90 pull chunks after choosing a high fragment at 0.873 m in the initial arm-root-height convention; it ends with about 9.7 cm hand and 10.5 cm base tracking error. Dev11 seed3 likewise exhausts the pull loop after a high 0.797 m selection, with about 36.6 mm width, 9.3 cm hand error, and 24.9 cm base error. These are reach/tracking limitations, not demonstrated specific collision mechanisms. Dev17 seed7 peaks at 87.98° and then loses grip before a completion hold, ending at 82.83°.

An unchanged v163 video repeat of dev11 seed3 (`dev-103326-1032`) reached 89.43° in 55.80 s. Its keyframes were reviewed. The original 82.96° failure remains in the 160-pair score; the repeat is separate evidence of outcome variation, not a policy fix or a new unique scene/seed.

Known mechanisms include high-fragment selection followed by reach/tracking limitations, late loss of enclosure, biased visual reference or panel fits, and misleading hand-motion angle estimates. An outer-bar prior can select a high fragment even when a lower candidate is present. Strong depth or RGB edges may belong to another compartment or cabinet. No last-minute threshold change was applied to these observed failures.

The full-box projected-width check remains approximate. A diagnostic curved-bar box projected to 90.44 mm, above the 90 mm limit, while a local public-depth section spanned about 31 mm between its 10th and 90th percentiles. This is noisy visible-surface evidence, not ground-truth thickness or an enclosure guarantee. The one-edge proposal mechanism is not a general local-cross-section estimator. Supported handles are vertical protruding bars; horizontal/recessed handles, arbitrary approach poses, severe depth holes, and unrestricted clutter navigation remain unestablished.

## Reproducibility and integrity

`analysis/final_manifest.json` identifies the exact source and verification jobs. SHA256 of final `main.py`: **`f37708d5c2e7006fa6434f3b629fae42d6ea9181692c9bcc8acdc167d3b22ccf`**. `analysis/final_evidence.py` recomputes results from explicitly named public development jobs and asserts that the final file equals the selected version. Its legacy hybrid/geometric fields preserve the earlier v124/v128 comparison; `selected_final` identifies the submitted program. The final 160-pair jobs are `dev-091030-cc35`, `dev-091030-db6a`, `dev-095402-1547`, `dev-095402-5f96`.

Recorded final development trials have **0 sandbox blocks** and all return normally. Runtime imports are `json`, `cv2`, `numpy`, and SciPy transforms, with public robot commands only. No lab code or documentation was modified. Only explicitly permitted controller/time-accounting material was read; no hidden scene assets or validation/test definitions were searched. Public development traces were used for offline diagnosis only. Recorded depth replays used authored perception functions without a simulator; millimetre depth quantization changed some borderline proposals and was documented. No scene-specific geometry or image coordinates enter the runtime program.

Operational failures are included in the research history. Detector API outages affected 94 earlier episodes; the inclusive fresh v95 batch was 14/40, not 14/14. One late unchanged-policy recheck also failed with connection refusal. No service internals were probed or modified. These API failures did not necessarily appear as harness errors. The final policy uses no detector service.

Total research model spending is **$1.4993 of $1.50**. A previous hybrid-package smoke attempted a call that the budget guard denied: its maximum reservation of $0.0009 exceeded the remaining budget. The forecast had used typical actual cost and missed that reservation requirement. That episode ran its existing error fallback and was reported separately from normal operation. No budget guard was bypassed, and no further model request was made. This historical fallback check is not evidence for the newly selected geometric package.


Commit status: the final wrap-up attempted `git add REPORT.md research_log.md skills analysis`. Git could not create `.git/index.lock` because the managed `.git` directory is read-only. The required escalation retry was rejected with `approval request failed`. No commit was created; all version folders, the final program, report, and evidence remain in the workspace.

## Transfer to the physical FR3

The program uses the specified FR3 frames, cameras, hand geometry, gripper semantics, and measured base/flange state. It is a plausible starting point for supervised transfer, but **has not run on the real robot**. Continuous strong closure can heavily load a handle or mount. Real calibration, friction, compliant fingers, seal dynamics, and nearby obstacles can invalidate simulation performance.

Transfer requires verified calibration/control rates, supervised contact trials, obstacle-aware base motion, and an independent correct-compartment and opening-angle check. Without force feedback or a general collision planner, these simulation results do not establish safe autonomous operation in a real kitchen.
