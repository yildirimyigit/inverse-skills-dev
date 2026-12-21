# SocketPress home correction: the confirmatory evaluation (protocol)

**Status:** FROZEN 2026-12-21, before any run on the confirmatory scenes (`frozen_confirm.json`). Nothing is
retrained. The frozen Method, the reward, the policies, the evaluation criteria and every earlier result stay
as they are.

**Asked for (2026-12-21):**
- Freeze the reference controller and evaluate it with both the original and the tightened home predicate, on
  fresh scenes, without retraining. Keep the existing policies unchanged.
- Report per seed: contract satisfaction, complete signed restoration, physical stabilization, the forward
  skill run again, and overall success across all episodes, including those the contract rejects.
- Include the scripted stress tests and keep the existing pass marks.
- No further controller calibration, no predicate change, no Method change.
- Also give option A's consolidated final results, all four main and all four fence-free runs.

## 1. What is tested

- **The controller:** "reference", as in the drift diagnostic (`DIAGNOSTIC.md` §2). At the start of
  `extract(peg,right)`, the left set-point's horizontal lead is reset to `REFERENCE_LEAD_XY` = (−0.04, −3.66) mm,
  and its vertical target is kept. The module `src/inverse_skills/envs/press_reach_clear.py` is unchanged
  since 6837b67. Its lead was measured on the calibration scenes 9400–9419 and is not refitted.
- **The two home predicates,** both unchanged:
  - original: `in_region(socket,home)` with a half-width of 20 mm and a temperature of 10 mm;
  - tightened: `press_reach_home.TightHomePredicate`, 8.5 mm and 4.25 mm, unchanged since 460b768.
- **The policies:** option A's eight selected checkpoints, each checked against the SHA-256 in its run's
  `summary.json`. They are the four main runs (with fences) and the four fence-free runs.

## 2. Episodes (fresh scenes 9800–9849, used for nothing else)

A scene whose forward insertion fails is re-rolled at seed + 10,000 k, as everywhere before.
- **The scripted stress test:** the diagnostic's 21 trials per scene, so 1,050 in all.
  - Each trial runs the forward skill, `grasp`, `approach` and the scripted 8 mm press. A lateral drag of
    the left set-point follows: none once, then 4, 8, 12 and 16 mm toward 0, 45, 90, 135 and 180 degrees.
  - Then the executive runs `extract` and `withdraw`.
- **Learned episodes:** each of the eight runs runs the whole plan from the outside-plate handoff, as in
  Stage 4's "full" condition. That is 50 per run, 400 in all.
- **Code:** the diagnostic's episode functions (`press_home_diagnostic.scripted_episode`,
  `learned_episode`), unchanged, under the reference controller only. The new script,
  `scripts/press_home_confirm.py`, chooses the scenes and runs, and analyses the result.
- **Both predicates on the same states,** as in the diagnostic (§3 there):
  - The executive runs with the original predicate, and the tightened one is scored on the same states.
  - No executive decision during or after the press reads `in_region(socket,home)`. The domain's
    actions do not name it, so it is read only by the start state's plan and by the press's precondition.
  - The analysis checks that the tightened predicate is robustly true at those two points. If it is not,
    the episodes are listed, and the verdicts are given with and without them.

## 3. Measures (as the diagnostic §4)

Per episode:
- **Physical extraction:** every planned step succeeded, and the goal without `in_region(socket,home)` is
  robustly met at the end.
- **Stabilization:** the socket rises at most 1 mm in the first lift.
- **The forward skill again:** it runs whenever the extraction worked, and its effects must robustly hold.
- **Physically restored:** all three of the above.

The rest is scored once per predicate:
- **Contract:** at the handoff to `extract`, before the controller acts, the target and every fence are
  robustly held.
- **Complete signed restoration (G):** every goal literal, of both signs, is robustly met at the end.
- **Overall success (restored):** G is met and the episode is physically restored. It is reported over all
  episodes, those the contract rejects included, and over the contract-held ones.

## 4. Pass marks (the existing ones, unchanged)

**A. The correction** (the diagnostic's "sufficient", §4 there), judged separately for each predicate:
- **Sound:** where the contract holds, at least 98% of scripted and 95% of learned episodes are physically
  restored. "Learned" means the four main runs, pooled, as in the diagnostic.
- **Coherent:** where the contract holds, at least 98% of scripted and 95% of learned episodes are restored.
- **Enough episodes:** the contract holds in at least 50 scripted and 20 learned episodes.
- **The reference:** the scripted press without a drag holds the contract and is restored in at least 49 of
  the 50 scenes.
  - That is H2's mark, which was set for 50 scenes.
  - The diagnostic's 19/20 was the same check on 20 scenes.
  - 49/50 is the stricter of the two.

**B. Each main run, Stage 4's marks for the "full" condition** (option A, PROTOCOL §6), over all 50 episodes:
- G is robustly met in at least 40.
- The socket is stabilized in at least 40.

Stage 4's other marks, the validation C_exec and the relearned operator, are not rerun here.

**The fence-free runs** are reported per seed with no pass mark, as in option A.

## 5. Predictions (written before the run, from the diagnostic on 9700–9719)

- **Reference with the tightened predicate:** sound, but coherent below the marks. The diagnostic gave 91%
  scripted and 89% learned, so the pair is expected **not** to be sufficient.
- **Reference with the original predicate:** not sound for scripted episodes. The forward skill fails
  again after handoffs at 8.5–11.5 mm.
- **Main seeds 0 and 2:** expected to pass B under both predicates.
- **Main seeds 1 and 3:** their presses rarely hold the tightened contract (0 of 18 and 0 of 19 in the
  diagnostic). They are expected to pass B's G mark with the original predicate and to fail it with the
  tightened one.
- **Fence-free runs:** G is expected to be rare under both predicates.

## 6. What follows

The results and the consolidated option A results are reported before anything else. Any retraining needs
your approval.
