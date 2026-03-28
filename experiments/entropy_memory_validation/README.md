# Entropy Memory Validation

This experiment package implements a reproducible validation harness for three claim tracks:
- Entropy-aware replay Pareto behavior (primary claim track 1)
- Entropy-conditioned shifted-projection crossover (primary claim track 2)
- Adaptive memory-mixture efficiency (complementary claim track)

It also executes symbolic theorem-audit checks sourced from `phase_outputs/SYMPY.md`.

## Structure

- `run_experiments.py`: CLI entrypoint
- `configs/validation_config.json`: run configuration (datasets, baselines, seeds, sweeps)
- `src/entropy_validation/`: simulation, symbolic checks, plotting, and reporting modules
- `tests/`: smoke + symbolic correctness tests
- `reports/`: generated results summary and symbolic audit outputs
- `logs/negative_results/`: explicit negative/counterexample ledgers

## Reproducibility

Use the project-local venv and run:

```bash
python run_experiments.py --config configs/validation_config.json --output-dir .
```

The command writes:
- experiment artifacts under `experiments/entropy_memory_validation/`
- figures under `paper/figures/`
- tables under `paper/tables/`
- data under `paper/data/`
- appendix audit files under `paper/appendix/`

## Assumption Audit Bridge

The validation configuration now carries an `assumption_audit` map so theorem assumptions are traceable to concrete checks:
- `A1`/`A2`: entropy-limit decomposition and deterministic retrieval checks
- `A3`/`A4`: protocol-compliance and matched-budget checks
- `B1`/`B2`: shifted-projection feasibility and monotonic-slack checks
- `B3`: `L_F` sensitivity bound checks (currently conditional)
- `B4`: comparator protocol-parity checks

## Notes and Follow-up Closure

- This phase uses deterministic synthetic surrogates to satisfy execution and traceability requirements in a CPU-only environment without external dataset downloads.
- All claim evidence is marked with caveats where real-data benchmark closure is still pending.
- Real-data closure plan: add dataset loaders for CIFAR-100, TinyImageNet, and CORe50 and rerun the same seeds/baselines under the matched-budget protocol.
- `L_F` closure plan: run empirical calibration by stream family and refresh theorem-boundary interpretation with measured confidence intervals.
