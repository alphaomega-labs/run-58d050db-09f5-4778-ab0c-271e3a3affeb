# Literature Overview: Entropy-Aware Memory Systems for Continual Learning

## 1) Problem Significance and Scope

The collected corpus converges on one systems-level observation: catastrophic forgetting in continual learning (CL) is not only an optimization pathology, but also a memory-allocation and memory-access pathology. Across classical regularization baselines, replay-centric methods, and modular expansion approaches, the sources consistently treat finite memory and non-iid sequential streams as central assumptions. This is explicit in the canonical objective anchors for Elastic Weight Consolidation (EWC), Learning without Forgetting (LwF), Gradient Episodic Memory (GEM), and A-GEM (`ewc_2017`, `lwf_2016`, `gem_2017`, `agem_2019`). The newer replay literature (`amr_2024`, `adiabatic_2024`, `saliency_2024`, `prototype_2025`, `meta_replay_2025`, `latent_2025`) extends the same tension through sample selection, prioritization, compression, and curriculum effects.

For this project, the key significance is that user constraints are explicitly CPU-only with bounded latency/energy envelopes and finite memory. The corpus is strong on algorithmic anti-forgetting performance but weak on direct system-level latency/energy reporting under CPU-bound execution, a gap already highlighted by upstream acquisition outputs. That asymmetry defines a consequential research opportunity: use CL method families as comparator lineages, but move the contribution target from "which loss wins on accuracy" to "which memory access policy remains efficient, stable, and plastic under stochastic demand pressure."

## 2) Taxonomy Distillation

The sources naturally group into six actionable categories.

First, regularization and parameter-importance consolidation (`ewc_2017`, `si_2017`, `mas_2018`, `rwalk_2018`, with distillation-style transfer in `lwf_2016`). These methods encode stability in parameters or outputs, typically with low explicit episodic memory overhead, but can become adaptation-limited as task divergence grows. Their comparator value is that they define a low-memory-control baseline and a clean objective-level formalism.

Second, constrained replay optimization (`gem_2017`, `agem_2019`, `mir_2019`, `mer_2019`). These methods model interference management directly in gradient space, with replay buffer content serving as memory of previous tasks. They offer explicit mechanisms to protect prior performance while permitting new learning, making them central for deterministic-versus-stochastic access interpretation: replay can be viewed as stochastic memory retrieval with constraint-projection control.

Third, rehearsal and baseline replay lineages (`er_2019`, `derpp_2020`, `gdumb_2020`, `rehearsal_2021`, `rainbow_2021`, `enhanced_er_2023`, `mgser_2024`, `amr_2024`, `sprint_2024`, `saliency_2024`, `adiabatic_2024`, `sketch_2024`, `prototype_2025`, `meta_replay_2025`, `latent_2025`). This category is broad and currently dominant in 2023+ papers in the corpus. Its common strategy is to manipulate what gets retained and replayed, with variation in selection criterion (diversity, saliency, uncertainty, prototype compression, schedule pacing, or latent representation). These sources are most directly relevant for memory-policy co-design.

Fourth, generative and dual-memory replay (`dgr_2017`, `brain_replay_2020`, `hippocampal_2023`, `traj_2023`, plus `chameleon_2023` dual-memory emphasis). These methods shift memory burden from raw storage to model-based generation or structured latent stores, often increasing uncertainty sensitivity but introducing generation fidelity and drift issues. They are the strongest bridge toward stochastic-demand modeling because generated replay is intrinsically probabilistic.

Fifth, modular and architectural expansion (`progressive_2016`, `icarl_2017`, `three_types_2022`, and partially `chameleon_2023` via memory separation). These approaches reduce destructive interference by freezing or routing across modules, but typically trade memory footprint and routing complexity for forgetting control. They are useful as upper-bound comparators for stability under minimal backward interference.

Sixth, evaluation framework and benchmark infrastructure (`scenario_2019`, `delange_2021`, `avalanche_2023`, `mammoth_2024`, `baselines_repo`). These sources do not solve forgetting directly but establish scenario definitions, protocol standardization, and reproducibility scaffolding. For downstream phases, they are mandatory because contradiction resolution around metrics and fairness depends on consistent benchmarking conventions.

## 3) Equation and Assumption Comparison

Only a subset of records contains explicit equation anchors in the current source index, but those anchors are high-value for notation seeding.

EWC (`ewc_2017`) formalizes parameter consolidation by augmenting task loss with a Fisher-weighted quadratic penalty:
`L(theta)=L_B(theta)+(lambda/2)*sum_i F_i(theta_i-theta_i*)^2`.
Interpretation for this project: deterministic retention is approximated by constraining updates in parameter coordinates believed important to old tasks. This acts like deterministic protection in weight space, not memory-access space.

LwF (`lwf_2016`) uses a supervised-plus-distillation objective
`L_total=L_new+lambda_o*L_distill`,
with distillation terms preserving old output behavior. This is similarly memory-light and can be interpreted as output-space retention without explicit replay storage.

Progressive Networks (`progressive_2016`) define new-task columns with lateral links from frozen prior columns:
`h_i^(k)=f(W_i^(k)h_{i-1}^(k)+sum_{j<k}U_i^(k:j)h_{i-1}^(j))`.
This gives strong interference avoidance but with growth in model state and routing complexity.

GEM (`gem_2017`) and A-GEM (`agem_2019`) are explicit constrained-optimization replay methods. GEM solves projection against multiple inequality constraints `<g_tilde, g_k> >= 0`, while A-GEM approximates with a single reference half-space projection for efficiency. Both define a mathematically explicit bridge between replay memory content and permissible gradient updates. In a unified deterministic/stochastic memory-access framing, these constraints formalize how sampled memory traces gate plasticity.

At the assumption level, the index indicates uniform dependence on finite memory and sequential non-iid tasks across all 40 sources. Even if this field is homogenized in extraction, it is directionally correct and consistent with the known CL literature. The unresolved assumption gap is not about whether memory is bounded, but about whether retrieval and update demands are modeled with enough stochastic detail to predict latency/energy tradeoffs under CPU constraints.

## 4) Consensus Map (What Is Established)

Consensus A: replay and memory policy choices materially change retention-plasticity outcomes (`er_2019`, `gem_2017`, `agem_2019`, `mir_2019`, `derpp_2020`, `rainbow_2021`, `amr_2024`, `prototype_2025`). This consensus is strong and empirically stable across years.

Consensus B: regularization-only approaches are resource-light but can under-adapt when streams become long, non-stationary, or highly dissimilar (`ewc_2017`, `si_2017`, `mas_2018`, `rwalk_2018`, contrasted with replay-heavy baselines).

Consensus C: architectural isolation (e.g., progressive expansion) can suppress forgetting but shifts burden to parameter growth and runtime complexity (`progressive_2016`, `three_types_2022`).

Consensus D: benchmark protocol and scenario definitions strongly influence perceived ranking of methods (`scenario_2019`, `delange_2021`, `avalanche_2023`, `mammoth_2024`, `baselines_repo`), so fair comparison requires strict protocol alignment.

Consensus E: core CL literature remains weak on direct system measurements of CPU latency/energy under realistic memory hierarchies, especially for newer replay variants. This is repeated in acquisition gaps and aligns with corpus limitations.

## 5) Contradiction and Tension Analysis

Contradiction 1 (extendable): "Memory-light is enough" versus "Replay is necessary." Regularization methods imply forgetting can be controlled without large buffers, whereas replay lineages repeatedly show buffer management drives stronger retention in many settings (`ewc_2017`, `si_2017`, `mas_2018` vs `er_2019`, `derpp_2020`, `mir_2019`, `amr_2024`). This is not a hard incompatibility; it is regime-dependent and extendable by defining workload boundaries where each family dominates.

Contradiction 2 (blocking for current objective): new replay variants claim improved efficiency or memory efficacy, but corpus evidence is mixed-venue and frequently accuracy-centric without standardized CPU latency/energy reporting (`amr_2024`, `sprint_2024`, `saliency_2024`, `sketch_2024`, `prototype_2025`, `meta_replay_2025`, `latent_2025`). Because the project goal is systems-level memory co-design under bounded latency/energy, this contradiction is blocking until downstream experiment design and validation enforce hardware-aware metrics.

Contradiction 3 (extendable): constrained replay optimization (GEM/A-GEM) versus simplified rehearsal (ER/DER++/GDumb). Stronger constraint formulations may preserve prior tasks better, but simplified rehearsal can be competitive with lower optimization overhead (`gem_2017`, `agem_2019` vs `er_2019`, `derpp_2020`, `gdumb_2020`). This can be resolved empirically under matched memory and wall-clock constraints.

Contradiction 4 (extendable): modular expansion reduces interference but may violate strict resource envelopes (`progressive_2016` vs finite-budget replay/compression methods such as `prototype_2025` and `sketch_2024`). This tension becomes useful if modular methods are treated as stability references, not deployable endpoints.

Contradiction 5 (blocking for formal framing): deterministic retrieval and stochastic replay are often discussed separately; few sources provide a unified formal memory-access model that nests both regimes. This directly matches upstream coverage gaps and blocks derivation quality unless the next phases define explicit access distributions and limiting cases.

## 6) Novelty Boundaries

Established facts from corpus:
1. Catastrophic forgetting is reduced by either preserving old information (regularization/distillation) or revisiting old data representations (replay/generative replay).
2. Replay buffer policy is a first-order factor in performance.
3. Scenario definition and benchmark protocol materially affect conclusions.

Contested or weakly established facts:
1. Whether newest replay variants consistently dominate strong simple baselines under strict compute/memory controls.
2. Whether observed gains persist under CPU-only bounded-latency settings.
3. Whether uncertainty-aware or saliency-aware selection improves robustness when hardware non-idealities are included.

Defensible contribution space:
1. A unified deterministic/stochastic memory-access formalism with explicit workload entropy controls.
2. A systems-level metric stack coupling forgetting/plasticity metrics with latency/energy/access-cost observables.
3. An entropy-aware scheduler or memory policy tested against strongest canonical comparator lineage under matched budget constraints.

This boundary is important because it avoids over-claiming algorithmic novelty where literature is already dense, and instead targets under-measured systems behavior.

## 7) Methodological Gaps and Open Problems

Gap A: standardized CPU-centric efficiency metrics are missing from many CL method reports. Downstream work must define per-update latency, replay throughput, effective memory bandwidth proxy, and energy-per-retained-accuracy as first-class outputs.

Gap B: lack of deterministic/stochastic unification. Current methods operationalize replay stochastically but rarely formalize deterministic retrieval as a limiting regime of access distributions. A formal bridge is needed for derivation and for principled scheduler design.

Gap C: uncertainty and failure-region characterization is shallow. Methods with uncertainty-aware replay or saliency heuristics (`traj_2023`, `saliency_2024`) suggest potential, but failure modes under distribution shift, class imbalance, and long-horizon task churn are incompletely quantified.

Gap D: mixed-venue evidence quality in 2024-2025 replay papers increases risk of over-fitting research direction to less mature claims. The strongest comparator subset should remain anchored on well-established baselines (EWC/LwF/GEM/A-GEM/ER/DER++/GDumb/Progressive) with new methods treated as hypotheses to validate.

Gap E: benchmark heterogeneity. Without strict scenario and protocol control (`scenario_2019`, `avalanche_2023`, `mammoth_2024`), contradiction resolution is confounded by implementation and evaluation drift.

## 8) Comparator Lineage for Downstream Phases

A practical lineage for experiment design and validation:

Tier 1 canonical comparators: `ewc_2017`, `lwf_2016`, `gem_2017`, `agem_2019`, `er_2019`, `derpp_2020`, `gdumb_2020`, `progressive_2016`.

Tier 2 robustness comparators: `mir_2019`, `mer_2019`, `rainbow_2021`, `rwalk_2018`, `mas_2018`.

Tier 3 exploratory modern variants (quality-gated): `amr_2024`, `sprint_2024`, `saliency_2024`, `sketch_2024`, `prototype_2025`, `meta_replay_2025`, `latent_2025`, `chameleon_2023`, `traj_2023`.

Infrastructure for reproducibility: `avalanche_2023`, `mammoth_2024`, `baselines_repo`.

This lineage balances significance, quality control, and novelty exposure while preserving feasibility under CPU-only execution.

## 9) Reusable Notation and Problem Regime Seeds

To prevent downstream phases from re-inventing notation, the following symbols should be treated as seeds: task stream index `t`, memory budget `M`, replay subset `B_t`, gradient `g_t`, projected gradient `g_tilde`, Fisher weight `F_i`, stochastic access variable `A_t`, entropy proxy `H(A_t)`, and system cost tuple `C_t=(lat_t, en_t, bw_t)`. Deterministic retrieval should be represented as low-entropy or degenerate `A_t`; stochastic replay as high-entropy sampled `A_t`.

Failure regions to preserve: memory saturation, long-tail task drift, class-imbalance replay collapse, and latency spikes from expensive replay selection. These regions are essential for meaningful systems claims, not optional appendix details.

## 10) Synthesis for Hypothesis and Derivation Readiness

The strongest source-grounded interpretation is not "invent another replay heuristic," but "define when memory access entropy causes a measurable transition from beneficial plasticity to destabilizing inefficiency under finite memory and CPU constraints." Existing methods provide ingredients: stability priors (EWC/LwF), constraint geometry (GEM/A-GEM), replay policy diversity (ER to prototype/saliency/adaptive variants), and benchmark scaffolding (Avalanche/Mammoth/scenario taxonomies). What is missing is an integrated formal and empirical framework where these ingredients are compared under common memory-access and system-cost abstractions.

Therefore, the next phases should explicitly separate three claim types:
1. Source-established claims: replay policy and constraint design matter for forgetting/plasticity.
2. Proposed bridge claims: deterministic and stochastic memory access can be unified through a single access-distribution formalism with entropy control.
3. Unresolved claims requiring validation: the proposed entropy-aware policy improves both retention-plasticity and CPU-bounded efficiency against canonical baselines.

This claim partition keeps novelty defensible, aligns with corpus evidence, and creates a clear appendix pathway: derivations for access-distribution limiting cases, plus robustness checks for failure regions and metric sensitivity.
