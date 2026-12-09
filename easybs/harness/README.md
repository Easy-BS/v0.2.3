# Harness for the C4 experiment (full framework, repeated runs)

## Files

| File | Purpose |
|---|---|
| `cases.json` | 18 inputs: the 9 configurations (case1, case3–case6, A0–A3) and perturbations R2–R7 (R1 = case1), each with its reference values |
| `reference_multizone.json` | A0–A3 answer key: reference relations plus the original room coordinates |
| `worker.py` | Runs one pipeline execution in its own process; also used for Stage B replay |
| `run_batch.py` | Runs all jobs in random order; resumable |
| `score.py` | Scores every run and writes `runs.csv` and `summary.csv` |

## Setup (once)

1. Copy the whole `harness` folder into `D:\xiguan_liang\RFH_E+\LLM_EP_demo\harness\`.
2. Open the Anaconda prompt and run:

```
cd D:\xiguan_liang\RFH_E+\LLM_EP_demo
set OPENAI_API_KEY=sk-...
set EASYBS_MODEL=gpt-4o-mini-2024-07-18
```

Use the snapshot that `freeze_info.py` reported. All runs must use the same value.

## Step 1: dry run (about 5 minutes)

```
python harness\run_batch.py --root . --phase c4 --only case1 A3 --reps 1 --tag dry
python harness\run_batch.py --root . --phase replay --only case1 A3 --reps 1 --tag dry
python harness\score.py --root . --tag dry
```

Check that `harness_runs\dry\case1\rep01\` and `harness_runs\dry\A3\rep01\` both contain:
- `geom.idf` and `geom_modified.idf`
- `eplusout\eplusout.err` and `eplusout\eplusout.csv`
- `final_state.json`, which should include an `extraction_meta` entry
- `replay\worker.json`

If anything is missing, open `worker.log` and `worker_rc.txt` in that folder and send them.

## Step 2: freeze, then run the full batch

Commit or zip the code first, and fill in Sections 2–9 of `protocol_freeze.md`. Then:

```
python harness\run_batch.py --root . --phase c4
python harness\run_batch.py --root . --phase replay
python harness\score.py --root .
```

- **Size:** 9 configurations × 10 repeats + 9 perturbations × 5 repeats = 135 runs, plus 135 replays.
- **Time:** roughly 20–60 s per run, depending on EnergyPlus, so about 2–4 hours. Running overnight is fine.
- **Restarting:** if the batch stops, run the same command again. Finished runs are skipped.

## Optional: repair-loop ablation (multi-zone only)

```
set EASYBS_REPAIR_ATTEMPTS=0
python harness\run_batch.py --root . --phase c4 --only A0 A1 A2 A3 --tag c4_norepair
python harness\score.py --root . --tag c4_norepair
set EASYBS_REPAIR_ATTEMPTS=
```

## What the scores mean

| Column | Meaning |
|---|---|
| `extraction_all_correct` | The raw LLM output matched the reference in every field or relation, before any normalisation or defaults |
| `relations_omitted` / `relations_spurious` | Multi-zone: relations the LLM missed, or added that the text does not state |
| `geometry_exact_match` | The final model matches the reference: room boxes to the millimetre (multi-zone), or the final specification (single-zone) |
| `replay_identical` | Rebuilding from the saved specification, with no LLM call, gave a byte-identical geometry IDF |
| `failure_stage` | First failing check: 1 no IDF, 3 EnergyPlus fatal or incomplete, 4 zone or window count wrong, 5 reference mismatch or blocking diagnostic, 6 pass |
| `wilson_lo` / `wilson_hi` | 95% confidence interval for the pass rate |

## Baselines C1 and C2 (`baselines.py`)

Run from `LLM_EP_demo` with the key set. The 3 batches are independent and can run at the same time in 3 separate Anaconda windows.

```
python harness\baselines.py run --root . --cond c1 --models gpt-4o-mini-2024-07-18 --reps 10
python harness\baselines.py run --root . --cond c1 --models o3 gpt-5.2 gpt-5.5-2026-04-23 --reps 3
python harness\baselines.py run --root . --cond c2 --models gpt-4o-mini-2024-07-18 --reps 10
python harness\baselines.py score --root .
```

- **Output:** `harness_runs\baselines\`, with `baseline_runs.csv` and `baseline_summary.csv`.
- **Restarting:** the runs are resumable, so rerun the same command after an interruption.
- **Prompts:** the exact prompts are in `harness\prompts\` and are documented in `APPENDIX_baselines.md`.
