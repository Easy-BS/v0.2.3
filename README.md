## What's New in v0.2.3

v0.2.3 hardens the multi-zone layout solver, adds a bounded self-repair loop, and ships a full evaluation harness: 135 end-to-end runs, 116 baseline runs and a 32-test solver suite.

### Layout solver: stricter, and it explains itself

- **Post-solution consistency check.** After propagation, every stated relation is re-checked against the finished layout. A layout that violates any relation is rejected with diagnostic D2. This closes a gap in v0.2.2, where 3 of 6 seeded contradictions could pass silently depending on relation order.
- **Six typed diagnostics (D1–D6).** Each names the rooms and relations at fault:
  - D1: under-specified layout;
  - D2: conflicting relations;
  - D3: rooms exceed the plan extents;
  - D4: disconnected plan;
  - D5: overlapping rooms;
  - D6: opening does not fit its wall (non-blocking).
- **Undeclared-room check.** A relation that names a room with no stated size is reported (D1) instead of being skipped.
- **Relation normalizer.** It removes alignment statements parallel to the shared wall, which cannot constrain the free coordinate. These were the most frequent LLM extraction error.
- **Documented conventions.** Equal-extent neighbors with no stated alignment are placed edge to edge. Centering uses integer millimeter arithmetic, so a centered room is at most 0.5 mm off the exact center.

### Bounded self-repair

- When a blocking diagnostic is raised, the diagnostic text, the original request and the rejected specification are returned to the LLM for re-extraction.
- At most 2 attempts are made. Every repaired specification passes through the full solver again, so repair cannot override a diagnostic.
- Repair calls use JSON mode with a retry on unparseable output.
- If repair fails, no IDF is written. The user receives the diagnostics and can amend the description.

### Reproducible evaluation harness

- **Two-stage logging.** Stage A (LLM extraction) and Stage B (deterministic build) are logged and scored separately.
- **Deterministic replay.** Every saved specification can be replayed through Stage B with the LLM switched off.
- **Benchmark inputs.** 9 building configurations and 9 natural-language perturbations, with reference specifications.
- **Baselines.** Direct LLM-to-IDF generation, single-shot and with a template plus up to 3 rounds of EnergyPlus error feedback.
- **Solver verification suite.** 32 tests: 10 controls, 20 seeded faults covering D1–D6, and 2 convention checks.
- **Run records.** Per-run results with timing and token logs.

### Other changes

- The extraction prompt now uses neutral examples that share no values with the evaluation cases.
- Resolved diagnostics are cleared after a successful repair.

---

## Results

| Test | Result |
|---|---|
| End-to-end runs from natural language (gpt-4o-mini, temperature 0) | **125 / 135 passed** (95% CI 0.87–0.96) |
| Single-zone and multi-storey buildings | 95 / 95 |
| Irregular multi-zone plans, no coordinates given | 30 / 40; the other 10 stopped with a diagnostic |
| Runs that produced wrong geometry | **0** |
| Deterministic replay of Stage B | 125 / 125 IDFs byte-identical; 10 / 10 diagnostic stops reproduced |
| Layout-solver verification suite | 32 / 32 (20 / 20 faults detected, 0 false alarms) |
| Direct LLM-to-IDF baselines (gpt-4o-mini, o3, GPT-5.2, GPT-5.5) | 1 / 116 passed |
| Representative case, request to finished annual simulation | 22.2 s mean over 10 runs |

Raw LLM extraction never matched a multi-zone reference exactly (0 / 40). The normalizer, the default rules, the solver and bounded repair bring this to 30 / 40, and every remaining failure is a reported stop, not a silent error.

**Scope:** axis-aligned rectangular rooms, EnergyPlus v8.9.0 and free-floating zones (no HVAC objects). The results describe the tested inputs and are not a general reliability rate for natural-language interpretation.

