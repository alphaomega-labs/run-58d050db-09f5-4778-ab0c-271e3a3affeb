# SymPy Audit Report

This report mirrors the SYMPY.md per-contribution obligations.

## H1 Checks
- Entropy decomposition: pass
- Deterministic limit entropy: pass
- TV limit: pass

## H2 Checks
- Shifted projection to A-GEM reduction: pass
- Correction monotonicity in kappa: pass
- Slack threshold algebra: pass

## Boundary/Failure Conditions
- g_ref=0 undefined projection is explicitly tagged and surfaced as a caveat.
- L_F instability treated as scenario-dependent caveat in claim evidence.
- Over-large kappa produces controlled violation flags.

## H3 Carry-Forward
- Simplex and compression-collapse obligations recorded for complementary claim.