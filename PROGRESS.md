# LipSense — Progress Log

Updated weekly. Newest entry on top.

---

## 2026-12-03 — Week 14: report fixes

**Done:**
- `generate_report.py`: the Week 13 report spilled its signature block onto page 2. A
  shorter chart, smaller margins and tighter spacing keep the same data (3 students,
  9 commits, Remarks) on one page; checked by regenerating Week 13 into a temp file.
- Workflow: the 26 Nov scheduled run started ~7 h late (07:21 IST on 27 Nov) and
  replaced the hand-made Week 13 report, dropping its Remarks. The workflow now skips
  the commit when `weekly_reports/` already has a report for that week. Tested the
  shell step on three cases (new week / week already present / next week).
- Corrected the Week 13 notes below and in `docs/weekly/README.md`: the workflow ran
  late, it did not fail to run.
- (Dhruv) `inspect_sample.py --all WORD --speaker NAME`: montage of one speaker's samples
  (from the `speaker` column added in Week 13; `untagged` for older samples). If the
  speaker has no samples, it says which speakers the word does have. Tested both cases on
  `bat` (no `dhruv` samples yet; `untagged` gives the 12-sample montage).
- (Dipesh) Web UI: the prediction card shows the round-trip time (`answered in N ms`,
  WebSocket send to reply), in amber above the PRD §6 target of 1 s
  (`LATENCY_TARGET_MS`). History entries keep it, and the CSV export has a new
  `latency_ms` column. Tested the CSV on sample entries; `vite build` passes. Not yet
  checked against the running backend.

**Next:** unchanged. Record more sittings and other speakers (`collect.py --speaker`),
then retrain from scratch.

---

## 2026-11-27 — Week 13: report tooling fixes

The scheduled report workflow had not run by Friday 27 Nov morning (it started ~7 h late
and later replaced this report; see Week 14), and no commits were made in 21–26 Nov.
This week's report was generated locally on Friday 27 Nov.

**Done:**
- `generate_report.py`: `--since` without `--date` showed the default start date in the
  "Evaluation Window" line; a custom window now always shows "from to to". Removed an
  unused import.
- `docs/weekly/README.md`: documented `--date` / `--since` / `--remarks`, and what to
  do when the Thursday workflow does not run.
- (Dhruv) `collect.py --speaker NAME` (required): the speaker is saved as a 5th column
  in `session_log.csv`, and `inspect_sample.py --summary` has a new `speakers` column.
  Prepares the dataset for other speakers, so the model can later be tested on someone
  it never trained on. Existing logs still read fine (their samples count as one
  "untagged" speaker). Tested on a copy of `bat/session_log.csv` and a new log; no
  recording sitting was done this week.
- (Dipesh) Web UI: **Export CSV** button on the history card saves the prediction
  history as `lipsense-history-YYYY-MM-DD.csv` (time, word, confidence, uncertain),
  oldest first. CSV logic is in `src/lib/historyCsv.js`; tested on sample entries,
  including quoting, and `vite build` passes.

**Next:** unchanged. Record more sittings and other speakers, then retrain from scratch.

---

## 2026-11-20 — Week 12: project moved + report cleanup

No work was pushed in Week 11 (9–15 Nov).

**Done:**
- Moved the project folder to `C:\Projects\`, off OneDrive (the `venv/` corruption risk
  noted since Week 1).
- Removed the Week 11 and Week 12 reports that the scheduled workflow generated while
  nothing had been pushed (both showed 0 commits).
- `inspect_sample.py --all WORD --session TAG` saves its montage as
  `_inspect_WORD_TAG.png`, so a per-sitting montage no longer overwrites the full one;
  usage example added to the docstring.
- Web UI footer: removed the stale "Week 6" label.
- `generate_report.py`: `--date` / `--since` regenerate a past week's report over that
  week's own window, and `--remarks` adds a Remarks section (e.g. why a week has no
  commits). Used to regenerate Week 11 (7–12 Nov, 0 commits) with a remark instead of
  an empty report. The duplicate bot-generated Week 10 report (5 Nov) was removed; the
  6 Nov one covers the same commits.

**Next:** unchanged from Week 10. Record more sittings and other speakers, then retrain
from scratch.

---

## 2026-11-06 — Week 10: separate test split + retrain

Done on Friday 6 Nov; no work happened on the usual Thursday (5 Nov). No changes from
Dhruv or Dipesh this week.

**Done:**
- **Separate test split:** `train_val_test_split` in `dataset.py` keeps 60 samples (10 per
  word) out of training and out of best-epoch selection. The split is now train 192 /
  val 48 / test 60. `evaluate.py` uses the test split by default (`--split val` and
  `--split all` still work).
- **Fresh training run** (not `--resume`, because the old model had already seen these
  samples): cnn_lstm, augment x2, up to 80 epochs on GPU. Early stopping ended it at epoch
  50; best epoch 35.
- The Week 9 model and its results were kept in `team_ai_model/model_archive/v2_preroll_40ep/`.
- The first run this week ran out of memory in epoch 1. The second run finished after
  stopping a backend server left running since 31 Oct, but other load on the laptop may
  also have changed, so that server isn't proven to be the cause.

**Results** (best epoch 35; 60 test samples the model never used):

| Metric | Week 9 (val, 240 train samples) | **Week 10 (test, 192 train samples)** |
|---|---|---|
| Overall accuracy | 81.7% | **75.0%** |
| Viseme-group accuracy | 90.0% | **88.3%** |
| Macro-F1 | 0.82 | **0.75** |
| per word (of 10) | bat 7, cat 6, hat 9, mat 8, rat 10, sat 9 | bat 5, cat 7, hat 8, mat 8, rat 9, sat 8 |

Val accuracy for this run was 85.4% on 48 samples, so the test number is what to quote.
bat is now the weakest word: 3 misses went to mat (expected look-alike), 2 to hat (not).
**Caveats:** the two columns are the same 60 samples but not a clean comparison: the Week 9
number was picked on those samples, and the Week 10 model had 20% fewer training samples.
So the drop can't be split between those two causes. With only 60 samples the 75.0% is
good to roughly +/-11 points. All data is still one speaker, so this says nothing yet about
other people. Train accuracy reached 98% against 75% on test, which points to overfitting;
more data should help more than more epochs.

**Next:** record more sittings and other speakers, then retrain from scratch (new samples
change the split, so don't use `--resume`).

---

## 2026-10-29 — Week 9: pre-roll dataset + GPU training

**Done:**
- **Dataset re-recorded with pre-roll:** 2 sittings with different lighting (`day-1`,
  `lamp-2`), 50 samples per word, 300 in total, 0 dark / 0 static. Sample montages of
  mat and bat now show the closed lips in the first frames, which were missing before.
  The 300 old samples (no pre-roll) were moved to
  `team_video_processing/dataset_archive/v1_no_preroll/`, not deleted.
- **GPU training:** the laptop's RTX 3050 was never used because TensorFlow found no CUDA
  libraries. `requirements-gpu.txt` installs CUDA 11.8 + cuDNN 8.9 into the venv only, and
  `cuda_dlls.py` lets TensorFlow find them. One epoch now takes ~36 s instead of ~10 min.
- `train.py` now feeds batches one at a time, so the augmented set doesn't need a second
  full copy in RAM (the first GPU run ran out of memory), and uses batch 8 for validation
  too.
- New training run started (40 epochs, augment x2).
- (Dipesh) Web UI: a "looks similar on the lips: MAT" line under the predicted word, from a
  new `LOOK_ALIKE_GROUPS` list (bat/mat, cat/hat/rat/sat).
- (Dhruv) `inspect_sample.py --all WORD --session TAG` shows only the samples from one
  sitting, so each lighting condition can be checked on its own.

**Results of the new run** (40 epochs on GPU, ~11-36 s per epoch; 60 held-out val samples):

| Metric | Week 8 (no pre-roll, CPU, 15 epochs) | **Week 9 (pre-roll, GPU, 40 epochs)** |
|---|---|---|
| Overall accuracy | 48.3% | **81.7%** |
| Viseme-group accuracy | 73.3% | **90.0%** |
| Macro-F1 | 0.44 | **0.82** |
| mat | 0/10 | **8/10** (the 2 misses -> bat, same look-alike group) |
| per word | bat 6, cat 6, hat 4, mat 0, rat 3, sat 10 | bat 7, cat 6, hat 9, mat 8, rat 10, sat 9 |

The mat -> hat cross-group error from Week 8 is gone; the remaining mat errors are the
expected bat/mat confusion. **Caveats:** several things changed at once (pre-roll, new
recordings, 40 instead of 15 epochs), so the gain can't be credited to pre-roll alone;
the best epoch was still picked on the same 60 val samples; and val accuracy was still
rising at epoch 40.

**Next:** continue training with `--resume`, add a separate test split, and record more
sittings / other speakers.

---

## 2026-10-22 — Week 8: first real results

The Week 7 training run did 15 of 40 epochs (2026-10-15 19:00 → 10-16 06:00) before the
laptop shut down. Best checkpoint: epoch 13. `evaluate.py` on the 60 held-out val
samples (10 per word, never trained on):

| Metric | Value |
|---|---|
| Overall accuracy | **48.3%** (chance = 16.7%) |
| Viseme-group accuracy | **73.3%** |
| Macro-F1 | 0.44 |

| true \ pred | bat | cat | hat | mat | rat | sat |
|---|---|---|---|---|---|---|
| **bat** | 6 | 1 | 2 | 0 | 0 | 1 |
| **cat** | 1 | 6 | 2 | 0 | 0 | 1 |
| **hat** | 2 | 4 | 4 | 0 | 0 | 0 |
| **mat** | 2 | 2 | 6 | 0 | 0 | 0 |
| **rat** | 0 | 1 | 1 | 1 | 3 | 4 |
| **sat** | 0 | 0 | 0 | 0 | 0 | 10 |

**Reading it:**
- Most mistakes stay inside the look-alike group (hat↔cat, rat→sat). That is the
  expected viseme confusion described in PRD §8.
- **mat is never predicted** (0/10, mostly → hat). That is a cross-group error, so it
  is not the expected confusion. Likely cause: `collect.py` only starts recording once
  the mouth *opens* past the threshold, so the lip closure at the start of **m**/**b**
  is cut off. Without that closure, mat looks like hat. mat also had the lowest motion
  score in `inspect_sample --summary`.
- The model leans toward "sat" (rat → sat 4 times).

**Caveats:** the best epoch was chosen on the same 60 val samples, so 48.3% is slightly
optimistic. Training stopped early at epoch 15 while train accuracy was still rising
(68%), so the model is under-trained.

**Fix for the mat problem: pre-roll.** All three capture loops (`collect.py`,
`demo/predict_live.py`, the web UI's `speechCapture.js`) now keep the last 5 frames from
*before* the mouth opens and add them to the front of each utterance, so the b/m lip
closure is captured. The "too short" check counts only spoken frames, so a blink still
gets rejected. Tested the JS logic (6 cases) and added it to `docs/preprocessing-parity.md`.

⚠️ **The current dataset was recorded without pre-roll**, so it has to be recorded again
before retraining. Until then the current model (trained without pre-roll) sees slightly
different input in the live demo.

**`train.py --resume`:** an interrupted run can now continue from its best checkpoint
instead of starting over. It appends to `training_log.csv` and keeps the earlier best
score, so a worse epoch can't overwrite a good checkpoint. Tested on synthetic data
(2 epochs, then resumed to 4).

- (Dipesh) Web UI: press **C** to calibrate, the same key as the Python tools, with a
  "(C)" hint on the button.
- (Dhruv) `collect.py` prints a per-word summary at the end of each session and marks
  words that got fewer than `--samples`. Useful for the re-recording sittings.

**Next:** re-record 2 sittings with pre-roll (bat/mat should now show the closure in
`inspect_sample.py --all`), then retrain overnight with the laptop kept on.

---

## 2026-10-15 — Week 7: second recording sitting + full training run started

**Done:**
- Recorded a second sitting in daylight (`--session day-window`), 25 more samples per
  word. Dataset is now **50 samples/word over 2 sittings**; `inspect_sample.py --summary`
  shows 0 dark / 0 static. Spot-checked new samples visually.
- Started the first full training run on real data (`cnn_lstm`, 40 epochs, augment x2,
  240 train / 60 val). Augmentation went down from x5 to x2 so a CPU-only run stays
  around 3 h. It runs as a separate process, so per-epoch results land in
  `outputs/training_log.csv` even if the run gets interrupted.
- Backend stub predictor now uses the locked bat/cat/hat/mat/rat/sat vocabulary.
- Removed the Week 3 demo snapshot folder used for the mentor review.
- (Dipesh) New `VocabHint` card in the UI that lists the words the model knows (from
  `GET /vocab`), so a first-time user knows what to say.
- (Dhruv) `inspect_sample.py --all` now picks its 12 samples across the whole folder
  instead of only the first 12, so samples from both sittings show up.

**Next:** read the training results → `evaluate.py` (accuracy, viseme-group accuracy,
confusion matrix) → write them up here.

---

## 2026-10-08 — Week 6: evaluation metric for look-alike words

**Done:**
- `evaluate.py`: new **viseme-group accuracy** metric. It counts a prediction as right
  if it lands in the true word's look-alike group (bat/mat, cat/hat/rat/sat). Next to
  plain accuracy, it shows whether mistakes are the expected lip-shape confusions or a
  data problem. Tested on a hand-built confusion matrix.
- (Dhruv) `inspect_sample.py --summary`: new `sessions` column, the number of separate
  recording sittings per word (from the `--session` tags). Right now it's 1 for every word.
- (Dipesh) `HistoryList`: "Average confidence: N% over K predictions" line under the
  history.

**Not done this week:** no new recording sitting and no full training run. Dataset is
still 25 samples/word from one sitting, so there are no accuracy numbers yet.

**Next:** record 2–3 sittings with `--session`, then the full training run →
`evaluate.py` (now including group accuracy).

---

## 2026-10-01 — Week 5: first real-data run + evaluation fixes

(Harsh: model + data. Dhruv and Dipesh each added one change to their own module this week; Harsh is still covering the rest of their modules while they are away.)

**Done:**
- Dataset check: the first recording sitting (2026-09-16) gives 25 samples per word for
  all six words. `inspect_sample.py --summary` shows 0 dark / 0 static samples. Session
  logs committed.
- Started the first training run on real data (`cnn_lstm`, 40 epochs, augment x5) and
  stopped it after a few minutes. On this CPU-only laptop one epoch takes more than 5 min,
  so a full run is about 1.5–3 h. **The full run moves to next week, so there are no
  accuracy numbers yet.**
- `evaluate.py`: now scores only the held-out val split (same split as `train.py`).
  Before, it scored the whole dataset, including training samples, which would have
  inflated the reported accuracy. `--split all` keeps the old behaviour.
- `train.py` / `predict.py`: stopping the run exposed a bug. `class_names.json` was
  written before training, so it no longer matched the saved weights (6 names, 3-class
  weights). Names are now saved with each checkpoint, and `LipReader` rejects a
  mismatched pair.
- `train.py`: live per-epoch log (`outputs/training_log.csv`) + line-buffered output, so a
  long run can be followed and a stopped run keeps its numbers.
- (Dhruv) `collect.py`: `--session` tag. Each `session_log.csv` row now records which
  sitting it came from (default: today's date), so later recordings in different lighting
  can be told apart.
- (Dipesh) `PredictionCard`: "Close call: BAT vs MAT" hint when the top two probabilities
  are within 10% (`CLOSE_CALL_MARGIN`), so the demo shows where look-alike words get confused.

**Next:**
- Record 2–3 more sittings (different lighting/time) toward 100+ samples per word.
- Full `train.py --epochs 40` run (leave the laptop plugged in, no sleep) → `evaluate.py`
  → check `confusion_matrix.png` for viseme-group confusion (bat/mat, cat/hat).

**Blockers:** training time on CPU only (no GPU).

---

## 2026-09-15 — Build 9: locking the real target (accurate similar-word detection)

(Note: "Build N" here is an internal dev-sprint counter, not a calendar week - it's
unrelated to the Form-3 weekly progress report's "Week N", which is based on real
calendar time since project start. This is Build 9, the actual current report is Week 3.)

Full build (Weeks 1-8) was already done; this week turns it toward the project's actual
point: correctly telling apart words that look almost identical on the lips.

**Decisions locked in:**
- **Vocabulary:** `bat, cat, hat, mat, rat, sat` — a rhyming minimal-pair set, chosen on
  purpose because it's the hard case (differ only in the first consonant), not a
  hedge-with-easy-words set. See `PRD.md` §4/§8 for the honest technical framing.
- **Dataset:** self-recorded via `collect.py`, no public dataset for now (fits the
  existing pipeline directly; can add transfer learning later if accuracy needs it).
- **Weekly reports:** generated locally on demand (`python generate_report.py weekly`)
  instead of relying on GitHub Actions, since work isn't being pushed yet (see below).

**Done:**
- `team_ai_model/training/model.py` — new `cnn_lstm` architecture (Conv3D → Bidirectional
  LSTM, keeps frame order instead of averaging it away) as the default, `cnn` (old
  design) kept for comparison via `--architecture`. Self-tested both, ~258K / ~297K
  params.
- `team_video_processing/augment.py` — added `time_warp` (speaking-speed jitter).
- `team_video_processing/data_collection/collect.py` — `--words w1,w2,...` session mode,
  automatic reject-on-bad-quality (dark frames / near-zero motion), `session_log.csv`.
- `team_ai_model/training/train.py` — `--architecture`, `--label-smoothing` flags;
  default `--augment-factor` 3 → 5.
- Full pipeline re-smoke-tested end to end (`train.py --synthetic --epochs 2`) with the
  new architecture — runs clean, ~13-19s/epoch on this CPU-only laptop for a tiny
  synthetic set (real training will take a lot longer; see "Next").
- `.github/workflows/auto_weekly_report.yml` — paused the Thursday schedule
  (`workflow_dispatch` still works for a manual run) since it runs against whatever is
  on GitHub, and nothing is being pushed there right now — left running it would just
  produce empty/stale reports on the remote.
- `PRD.md` / `docs/build-roadmap.md` updated with the vocabulary decision and the
  viseme-ambiguity limitation, written down before results come in rather than after.

**Recording protocol for the real dataset (the part only Harsh can do — needs the
physical webcam):**
- `python team_video_processing/data_collection/collect.py --words bat,cat,hat,mat,rat,sat --samples 25`
  run several times (different sittings) until each word has 100+ samples — don't do it
  all in one sitting, or the model will learn today's lighting/pose instead of the word.
- Say each word a little more deliberately than casual speech — don't full-on
  exaggerate, but a clear, unhurried mouth shape gives the model a bigger signal for the
  initial consonant, which is the entire thing it needs to tell these six words apart.
- Vary lighting / time of day / distance from camera across sittings on purpose.
- After each sitting, spot check a few new samples with
  `python team_video_processing/inspect_sample.py <path-to-a-.npy>` and check
  `dataset/<word>/session_log.csv` for a lot of "rejected" lines (means recalibrate `c`
  or fix lighting).

**Next:** once a real dataset exists, `train.py --epochs 80 --augment-factor 5` →
`evaluate.py` → `demo/validate_model.py`, then look at `confusion_matrix.png` — confusion
clustering inside viseme groups (bat/mat, cat/hat) is expected; confusion spread evenly
across all six means something upstream (data quality, calibration) needs fixing first.

**Blockers:** none. (Same OneDrive/`venv` corruption risk as before — still recommend
moving the project off OneDrive eventually.)

---

## 2026-09-04 — Build sprint: frontend + model kickoff

Dhruv Sharma and Dipesh Yadav are on emergency family leave (~2–3 months). Harsh is
covering the video-processing and UI modules in the meantime; work is tracked against
[`docs/build-roadmap.md`](docs/build-roadmap.md).

**Done:**
- **UI (Week 1)** — `team_ui/frontend/` React + Vite + Tailwind scaffold; static layout
  with all components (Header, WebcamView, StatusBadge, PredictionCard, HistoryList,
  Controls, ErrorBanner) on mock data.
- **UI (Week 2)** — live webcam via `getUserMedia`, Start/Stop, permission/device error
  handling, canvas frame loop.
- **UI (Week 3)** — in-browser lip detection with MediaPipe FaceLandmarker
  (`src/lib/lipDetector.js`): lip ROI box overlay + 112×80 lip crop + inner-lip opening
  ratio, matching the `preprocess.py` contract.
- **Video (Week 2)** — `team_video_processing/face_detection/detector.py`: reusable
  `FaceLandmarkDetector` wrapping dlib face + 68-landmark detection (factored out of
  `collect.py`).
- **AI (Week 3)** — `team_ai_model/training/model.py`: 3D CNN (`build_model` /
  `compile_model`), 3× Conv3D→BN→Pool3D → GlobalAveragePooling3D → Dense → Dropout →
  Softmax. Self-test OK — output `(N, num_classes)`, softmax sums to 1, ~298 K params.
- **UI (Week 4)** — `Calibrate` button + speaking detection + 22-frame sequence buffer
  (`src/lib/speechCapture.js`, `src/hooks/useSpeechCapture.js`), mirroring `collect.py`'s
  calibrate → RECORDING → silence-ends-utterance logic. `sequenceToTensor()` builds the
  `(1,22,80,112,3)` float tensor. Status now idle→calibrating→not_talking→recording→processing.
- **AI (Week 4)** — `training/dataset.py` (loads `dataset/<word>/*.npy`, class order from
  folder names, stratified train/val split, `class_names.json`, synthetic generator) and
  `training/train.py` (ModelCheckpoint on best val_accuracy, EarlyStopping, history
  json + png). Smoke-tested: `train.py --synthetic --epochs 2` runs end to end, loss
  drops 2.07→0.87.
- **Video (Week 4)** — `team_video_processing/augment.py`: flip, brightness/contrast
  jitter, small spatial shift, `augment_batch()`. Self-test OK.
- **Env fix** — `venv/` was corrupted (TensorFlow + pip had missing files, likely
  OneDrive/AV). Recreated from Python 3.10 and reinstalled `requirements.txt`.

- **Backend (Week 5)** — `team_ui/backend/` FastAPI + WebSocket: `GET /health`,
  `GET /vocab`, `WS /ws/predict`. `predictor.py` loads the trained model if present,
  else a `StubPredictor` (random word) so the pipeline runs before the model exists.
  Tested: HTTP endpoints + WS (valid tensor → prediction, bad tensor → error).
- **AI (Week 5)** — `training/predict.py` (`LipReader` — model file → word + confidence
  + probs; `load_reader()` returns None when untrained) and `training/evaluate.py`
  (confusion matrix + per-class accuracy + `metrics.json` via sklearn). Eval pipeline
  smoke-tested with `--synthetic`.

- **UI (Week 6)** — `src/lib/predictClient.js` + `src/hooks/usePredictClient.js`: connects
  to the backend while the camera is on, sends the `sequenceToTensor` output on each
  utterance, shows `{word, confidence}` + a history entry, `<0.6` → "Prediction uncertain".
  `ConnectionBadge` shows backend state + stub/model. `mockData.js` removed; app starts
  empty. End-to-end tested against the stub backend (utterance → word).

- **Demo (Week 7)** — `demo/predict_live.py` (standalone webcam → 3D CNN → word on screen,
  reuses the shared detector + preprocess + `LipReader`), `demo/validate_model.py`
  (accuracy + per-class + text confusion matrix, `--min-accuracy` gate). Video:
  `data_collection/build_dataset.py` (recorded clips → `.npy` + `class_names.json`).
  Tested end to end with a fake dataset: build → train → validate → confusion matrix.
- **Polish (Week 8)** — WebSocket client auto-reconnects with backoff; "predicting…"
  state on the card; mobile layout tweaks (min-w-0, header wrap, smaller padding);
  `docs/preprocessing-parity.md` documents browser vs Python frame parity; backend
  swaps stub → trained model automatically when `model_weights.h5` appears (verified).
  Root `README.md` now has full run instructions.

**Status:** Weeks 1–8 of the build roadmap complete. Web demo + standalone demo + training
+ evaluation all run. Remaining real-world work: record an actual dataset, train, tune.

### Fixes after first real training run (random predictions)
- **Bug:** `train.py` never used `augment.py`. Now augments the training split
  (`--augment-factor`, default 3 → x4 data), plus class weights + `ReduceLROnPlateau`,
  higher default epochs (60) and lower LR (5e-4).
- Added `team_video_processing/inspect_sample.py` — saves a 22-frame montage of a `.npy`
  sample so you can check the recorded crops actually show a centred, moving mouth
  (bad data is the usual cause of random predictions).

**Next:**
- Record a balanced dataset (`collect.py` / `build_dataset.py`) — **50–100+ samples per
  word**, start with 4–5 visually different words. Check a few with `inspect_sample.py`.
  Then `train.py` → `validate_model.py` → demo with the real model.

**Blockers:** none. (Risk: OneDrive keeps corrupting `venv/` — plan to move the project
off OneDrive.)

---

## Week of 2026-09-03 — Foundation + first tasks

**Done:**
- Inspected the repo — no existing code, starting from scratch.
- Created folder structure: `team_ai_model/`, `team_video_processing/`, `team_ui/`, `demo/`, `docs/`.
- Python 3.10 virtual environment created (`venv/`), all dependencies installed
  (TensorFlow 2.10.1, OpenCV 4.8.1, NumPy 1.23.5, dlib 20.0.1).
- Downloaded dlib 68-point landmark model -> `team_ai_model/model/face_weights.dat`.
- `preprocessing/preprocess.py` self-test passes: tensor shape (1, 22, 80, 112, 3).
- **Lead first task** — `PRD.md` + `docs/workflow.md` (requirements + overall workflow).
- **Dhruv Sharma first task** — `team_video_processing/data_collection/collect.py` (collect video dataset).
- **Dipesh Yadav first task** — `team_ui/frontend/DESIGN.md` (basic UI design).
- Set up weekly Form-3 report tooling: `generate_report.py` + `.github/workflows/auto_weekly_report.yml`.
- Weekly logs now live in `docs/weekly/` — see [week-01.md](docs/weekly/week-01.md).

**Next sprint tasks:**
- Lead: dataset planning.
- Dhruv Sharma: video preprocessing.
- Dipesh Yadav: video upload interface (React + Vite + Tailwind scaffold).

**Blockers:** none.

---

## Task ownership — current "first tasks"

| Member | Sprint | First task | File |
|---|---|---|---|
| Harsh Soni (Lead) | AI Model Development | Project planning & requirements | `PRD.md`, `docs/workflow.md` |
| Dhruv Sharma | Video Processing & Data Preparation | Collect video dataset | `team_video_processing/data_collection/collect.py` |
| Dipesh Yadav | UI Integration & Development | Design user interface | `team_ui/frontend/DESIGN.md` |
