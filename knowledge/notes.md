# Knowledge Notes

## Coverage
- Total sources: 40
- Primary: 38
- 2023+: 19

## Seed mapping
- Experience Replay -> https://arxiv.org/abs/1811.11682
- EWC -> https://doi.org/10.1073/pnas.1611835114
- A-GEM -> https://arxiv.org/abs/1812.00420
- LwF -> https://doi.org/10.1007/978-3-319-46493-0_37
- Progressive Networks -> https://arxiv.org/abs/1606.04671

## Synthesis
Replay policy design (sampling, constraints, and memory composition) is a dominant determinant of retention/plasticity under finite memory. Regularization methods are memory-light but can over-constrain adaptation in long streams. Modular/expansion methods mitigate interference but increase capacity or routing complexity.

## Equation anchors
- EWC: L(θ)=L_B(θ)+(λ/2)Σ_i F_i(θ_i-θ_i*)^2
- GEM: projected gradient with constraints <g~,g_k>≥0
- A-GEM: single half-space projection with g_ref
- LwF: supervised + distillation objective

## Gaps
- Limited CPU latency/energy reporting in core continual-learning papers.
- Few works jointly formalize deterministic retrieval and stochastic replay demand in one memory model.
