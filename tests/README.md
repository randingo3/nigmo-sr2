# Regression tests

CPU-only, about 15 s: `pytest -q`

These tests pin the behaviour of the code as it was before the package restructure:

- `test_archs.py`: state-dict keys/shapes (so old checkpoints keep loading) and
  forward outputs for every architecture.
- `test_losses.py`, `test_degradation.py`, `test_datasets.py`, `test_inference.py`:
  numerics of losses/metrics, degradation presets and filters, dataset samples,
  inference helpers and weight-transfer utilities.

Weights are filled from each parameter's *name* (`helpers.seeded_fill`), so
results don't depend on module construction order. Outputs are compared as
summary statistics against `fixtures/*.json`.

`impl.py` is the only file that knows where the code under test lives.

## Regenerating fixtures

Only regenerate on purpose, i.e. when a behaviour change is intended:

```bash
NIGMO_REGEN=1 pytest tests -q
```

The committed fixtures were captured from commit `b2c38c7` (the original `SISR/` and `VSR/` scripts, before the restructure). `tests/impl.py` maps each pinned behaviour onto the `nigmo_sr` package.
