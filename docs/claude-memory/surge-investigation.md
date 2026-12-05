---
name: surge-investigation
description: "Systematic investigation of SURGE-D ViT-g (log §15–16, report/investigation.md) — user rules, results; P1a done 2026-11-17 (93029fa): inconclusive primary, within-run effect; awaiting user choice P2 vs seeds 3–5"
metadata:
  node_type: memory
  type: project
  originSessionId: a1a6a2f6-f66d-452c-9e4d-b687075c53dd
  modified: 2026-11-16T21:36:36.260Z
---

User request (2026-11-15): "extensive, systematic experimental investigation of the existing SURGE architecture",
as a senior CV researcher, independent (not promotional). Report `report/investigation.md`, 13 sections (1 baseline …
9 limitations, 10 literature-validated gaps, 11 ranked contributions, 12 recommended direction, 13 proposed
experiments). Each gap needs evidence, motivation, literature, unresolved problem, solution, novelty, validation.
Venues: CVPR/ICCV/ECCV/NeurIPS/ICLR/AAAI/TPAMI/IJCV/IEEE Trans.; peer-reviewed over arXiv.
User rules (verbatim intent): no architecture change before a reliable baseline; no improvements before
understanding findings; never fabricate results; label Completed / Pending / Proposed / Hypothesis; document
negative and unexpected results.

**Why:** the user's end goal is a novel architecture that beats SOTA; §9–13 must rest on the measured findings.
**How to apply:** rules go into `research/log.md` §15 before runs; post-hoc analyses are labelled as such in the
log before they run; §9–13 are written only after queue 15b's results (15C ablations, E2 static, F3 384², A2,
15I zero-shot rest, 15M bias, A3 cost).

Completed by 2026-11-16 (commit e2714ad): A1, B probes, E1/E3, F1/F2, G, H, J, K (MVVA faces), 15L (cut context
helps; gaze lags cuts), 15N (Light-ASD on MVVA: AUC 0.878, top-1 0.883; speaker re-weighting +0.012–0.013 CC on all
MVVA frames vs +0.020 with labels), 15I for MVVA/AViMoS. Queue `scripts/queue_15b.sh` (log `runs/inv/queue_15b.log`)
runs 15C seeds 0–2 → E2 → F3 → A2 → 15I rest → 15M → A3, finishing ~2026-11-17 morning. After 15C: `inv_summary.py
--part ablation`. 15M early run on MVVA/AViMoS exists untracked (`runs/review/inv/m_bias_*.json`); the queue
re-creates it. See [[surge-project-state]].

2026-11-16 08:40: 15C/15D three seeds done, committed 5af7a41 (report §1, §3, §4.5, register; log 15C/15D):
V1 −0.072 effect, V3 −0.024 effect, V4 −0.004 effect, V5 −0.004 effect, lr1e-4 −0.005 effect; V2, V6, lr9e-4
inconclusive; nocc, nonss equivalent. VDA/oVDA/XMem added to §10. Queue 15b now in E2 static (from 08:12).
Earlier: seeds 1–2 took ~1 h 40 min each (no R6).
2026-11-16 13:20: E2 done, committed d4aeab5: static-trained − video −0.0574 [−0.0697, −0.0452] effect (static
0.5280 vs 0.5854); per-frame breakdown `runs/review/inv/e2_per_frame.json` (benefit ×3 low→high motion; larger when
gaze stays). Decomposition (descriptive): encoder alone ~0.035, decoder temporal mixing ~0.024. Queue 15b now F3
(`runs/inv_384_s0`, from ~13:20). Follow-up 15C2 registered (commit ceaaefb): V3a (1×1×1 convs, clip-pooled GroupNorm)
and V3b (3×1×1 convs, per-frame GroupNorm) vs R, seeds 0–2; `scripts/queue_15c.sh 1493` waits for queue 15b
(needs `runs/review/inv/a3_cost.json` and PID 1493 gone), log `runs/inv/queue_15c.log`, then `inv_summary.py --part
v3split`. `runs/inv/queue_15b.log` is broken since 23:23 — watch run dirs instead.
2026-11-16 20:30: F3 done, commit 9d2ec74: 384² − 256² CC +0.0092 [+0.0030, +0.0163] effect (per seed +0.0072,
+0.0083, +0.0120; NSS +0.082, KLD −0.024 effect, SIM inconclusive); training epoch ×2.6; post-hoc: 40/60 videos gain,
gain not associated with GT detail/centre/entropy (all CIs include 0). `inv_summary.py --part res384`. Queue 15b now
A2 (`runs/inv_repro_s0`, from ~20:10), then 15I rest, 15M, A3; then queue 15c (15C2). User asked for conclusions
(2026-11-16 18:30): answered — main proposed direction = cross-window decoder state + higher input resolution;
second = dataset-calibration head + multi-rate/size training if 15M supports; drop decoder variants/audio/surprise.
2026-11-17 00:50: queue 15b done; commit 701ea4b: A2 (repro diff ≤0.0007/epoch), A3 (384² encoder ×2.77 FLOPs,
0.882 TFLOPs/frame), 15I (all zero-shot; ft gains +0.02..+0.16), **15M: bias share 0.02–0.19 on 7/8 datasets →
transfer gap is CONTENT, not bias** (DIEM 0.44 uninformative) → calibration-head direction NOT supported. Note: the
multi-decoder trainer seeds each decoder separately (seed×1000+i), so R vs standard differs in init. Queue 15c (15C2)
running from 00:25 (bash PID 3823), ~04:30 done → `--part v3split` → then write report §9–13.
2026-11-17 01:20: final §9–13 drafted in scratchpad `final_9_13.md` (BLOCK A replaces §9 + §10 intro and adds G1–G6
as 10.1–10.6 with literature moved under "10.7 Literature checked, by topic"; BLOCK B = §11 ranking, §12
recommendation, §13.2–13.7 P1–P6). Only "[15C2]" left to fill. Recommendation: rank 1 stateful decoder + 384² (G1+G2),
rank 2 diverse training content (AViMoS mouse + multi-dataset). Verified new refs: SALICON ICCV 2015
10.1109/ICCV.2015.38 ("integrating information at different image scales"); AIM 2024 report 10.1007/978-3-031-91856-8_11
(VistaHL 2nd: "a spatial detail encoding branch based on a single high-resolution video frame") — added to §10 lit
(uncommitted).
2026-11-17 03:55: 15C2 done → temporal 3×1×1 convs carry the decoder's temporal benefit (V3a −0.0229 effect; V3b
−0.0002 equivalent; clip-pooled GN adds nothing). Report §9–13 applied (status: complete); commit fb17b7b pushed. New
verified ref: MoViNets stream buffer (CVPR 2021, 10.1109/CVPR46437.2021.01576) → G1/P1 now starts with a
parameter-free stream buffer in the decoder's six temporal convs (test-time step 0 on runs/vitg_s0, then P1a trained
with per-step GN, P1b cross-attention). Nothing queued; proposed experiments P1–P6 (§13) await the user's go-ahead.
2026-11-17 09:30: user said "Do 2" → P1 started. Rule = research/log.md §16 (commit c733663, pushed): step 0 (test-time
stream buffer on runs/vitg_s0, descriptive) → P1a train_multi --pairs, decoders R (central loss, default tiling), Rall
(all-position loss, all16), S (per-frame GN + stream buffer, all-position loss, all16 with stream); gate S seed0 ≥
0.5836 → seeds 1–2; primary S vs runs/vitg_s{0,1,2} default tiling (12E). Queue scripts/queue_16p1.sh (log
runs/p1/queue.log; summary inv_summary.py --part p1 → runs/review/inv/summary_p1.json, review files runs/review/p1/).
Expected ~25 min/epoch per seed. P1b (cross-attention) only after its own rule; stop rule in report §12.
2026-11-17 10:50: P1 step 0 (descriptive, runs/vitg_s0, test-time buffer only): all16 0.5803 (−0.0063 vs default
0.5866), all16+stream 0.5880 (+0.0014 [−0.0010, +0.0039] inconclusive vs default; +0.0077 effect vs all16); pos 0–1
vs 8–9 deficit 0.073 → 0.017. P1a seed 0 best (all at 3rd epoch): R 0.5893 (default tiling), Rall 0.5826 (all16),
S 0.5943 (all16+stream) → gate passed; seeds 1–2 running (~13:05), then probes, summary in runs/p1/summary.log.
runs/p1/queue.log is broken again (only first line) — watch run dirs.

2026-11-17 14:10: P1a DONE, commit 93029fa pushed (log §16 results; report §13.2 outcome, §12 status, register row).
Primary S (all16+buffer) vs runs/vitg_s0-2 default tiling: +0.0044 [−0.0009, +0.0098] INCONCLUSIVE → by the rule P1a
does not suffice. Secondary: S − R same run +0.0051 effect (per seed ±0.0001); S − Rall +0.0089 effect; Rall − R
−0.0038 inconclusive. Cross-run 90 % CIs ≈ ±0.0044 > 0.003 margin → "equivalent" was unreachable (design weakness;
use within-run comparators as primary in future rules). Per-position deficit 0–1 vs 8–9: S 0.018 (check <0.01 not
met); post hoc without each video's first window 0.003 (`scripts/p1_first_window.py`) → P1b has little to fix.
Asked the user to choose: (1, recommended) P2 = state + 384² with R and S in the same run (~9–10 h), recorded as
the user's decision departing from the registered P1b; (2) P1a seeds 3–5 six-seed second look at 97.5 % (14D-style,
~3.5 h; vitg_s3-5 refs exist). Nothing queued; GPU idle.
