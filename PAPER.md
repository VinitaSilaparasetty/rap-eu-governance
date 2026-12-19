<div align="center">

# Activation Drift as a Label-Free Compliance Signal for Modular AI Under the EU AI Act

**Vinita Silaparasetty**  
Aevoxis Solutions, Berlin, Germany  
info@aevoxis.de

**First experiment: February 2026 | Preprint: July 2026 | Version 2: December 2026**

</div>

> **What changed in version 2 (December 2026).** I reran the experiment on a second base model, Gemma 3 270M, with the threshold decisions committed before the run ([GEMMA_PREREGISTRATION.md](GEMMA_PREREGISTRATION.md)). The results changed the paper's main claim, so this version has a new title and a new Section 4.6.
>
> - **The leading-indicator claim did not replicate.** On Gemma, accuracy dropped past the 5-point caution line at n=2, the same step at which δ crossed its Art. 9 boundary. The paper no longer claims that δ warns before accuracy in general.
> - **The oversight-burden collapse did not replicate.** It is a property of roberta-base, not of fusion in general.
> - **δ tracking accuracy loss replicated and got stronger**, and is now the main claim.
>
> The July version is preserved at [commit 1e16e62](https://github.com/VinitaSilaparasetty/rap-eu-governance/blob/1e16e62/PAPER.md).

---

## Abstract

Retrieval-Augmented Parameterisation (RAP) and Cartridge Activation Space Transfer (CAST) enable domain specialisation by fusing LoRA adapters at inference time. The EU AI Act (Regulation EU 2024/1689) imposes obligations on risk management (Art. 9), transparency (Art. 13), human oversight (Art. 14) and accuracy (Art. 15), but does not say how they should be measured for modular systems. This paper proposes activation drift (δ), a signal computed from model activations on unlabelled data, as a **label-free compliance signal** for fused models: a number an operator can monitor on live traffic, where fresh labels are rarely available.

The experiment fine-tunes LoRA adapters ("cartridges") on seven public Annex III domain datasets and fuses them one at a time, from n=1 to n=7, under two strategies: equal-weight Task Arithmetic (Ilharco et al., 2022) and TIES-Merging (Yadav et al., 2023). Compliance thresholds are derived from a pilot set (n=1 to 4) and applied without adjustment to the remaining conditions. The study was first run on roberta-base and then replicated on Gemma 3 270M, with the replication's threshold decisions committed before the run.

The main finding is that δ tracks the damage fusion does to the primary task. On Gemma, the Pearson correlation between δ and accuracy drop was r = 0.99 under Task Arithmetic and r = 0.92 under TIES-Merging, both significant. On roberta-base the same correlations were 0.70 and 0.50 and not significant, because δ rose at n=2 while accuracy had not yet fallen.

That roberta-base pattern was the paper's original headline: δ crossed the Art. 9 caution boundary at n=2 while accuracy stayed within compliant bounds, and under TIES-Merging even rose (78.6% vs 75.5%). The Gemma replication did not reproduce it. Gemma's accuracy fell past the 5-point caution line at n=2, the same step at which δ crossed its boundary. Whether δ moves before accuracy therefore depends on the model. A narrower version holds on both models: with 98 test examples, the accuracy drop became statistically significant later than δ crossed its boundary.

Two further results changed. The collapse of oversight burden B(n) to 1.0 at n=2 on roberta-base did not occur on Gemma, so it is a property of that model rather than of fusion. And the Art. 14 verdict on Gemma depends on the confidence threshold alone: Caution from n=1 at a threshold of 0.789, Compliant at every step at 0.60. Choosing that threshold is a compliance decision.

All code, results and the replication notebook are publicly available at https://github.com/VinitaSilaparasetty/rap-eu-governance.

---

## 1. Introduction

The EU AI Act (Regulation EU 2024/1689), which entered into force on 1 August 2024 with phased enforcement through 2026–2027, establishes the world's first comprehensive legal framework for artificial intelligence. Its Annex III identifies high-risk AI domains — including legal interpretation, financial services, and employment — and imposes requirements including continuous risk management (Art. 9), transparency (Art. 13), human oversight (Art. 14), and accuracy (Art. 15).

A structural gap exists at the intersection of these requirements and modular AI architectures. RAP (Kari, 2025) and CAST enable domain specialisation by composing LoRA adapters at inference time without retraining the base model. This is efficient but creates a governance problem: when multiple adapters contribute to a single inference, the system's behaviour is no longer attributable to a single validated training run, making compliance verification under Art. 11 (technical documentation), Art. 13 (transparency), and Art. 14 (human oversight) structurally difficult.

The most acute version of this problem is the **monitoring problem**: how does an operator detect that a fused system has become non-compliant? Accuracy monitoring (Art. 15) requires labelled ground truth, which may not be available at inference time. This paper proposes activation drift δ, the normalised Frobenius distance between single-cartridge and fused hidden states, as part of the answer. δ can be computed on any input, labelled or not. The question the paper tests is how closely it follows the accuracy loss that fusion causes, and whether it can stand in for accuracy where labels are missing.

This paper makes five contributions:

1. **δ tracks fusion damage**: on Gemma 3 270M the correlation between δ and accuracy loss on the primary task is r = 0.99 (Task Arithmetic) and r = 0.92 (TIES-Merging), both significant. On roberta-base the planned correlation is weaker because δ rose one step before accuracy fell; an exploratory analysis (Section 5.1) shows the two move closely together from n=2 onward.
2. **A replication that narrows the original claim**: on roberta-base, δ crossed the Art. 9 caution threshold at n=2 while accuracy was still within Zone 1. A preregistered replication on Gemma did not reproduce this; accuracy fell at the same step. Whether δ leads accuracy depends on the model, and the paper reports both results.
3. **Oversight burden depends on the model and on one number**: the B(n) collapse seen on roberta-base did not occur on Gemma, and Gemma's Art. 14 verdict changes from Caution to Compliant when only the confidence threshold changes.
4. **A pilot/validation threshold protocol**: compliance thresholds are derived from conditions n=1 to 4 only and applied without adjustment to n=5 to 7 and to all TIES-Merging conditions.
5. **A research template**: the three-metric, three-article framework (δ for Art. 9, B(n) for Art. 14, accuracy drop for Art. 15) is offered as a reusable structure, with the replication notebook as a starting point for other base models.

---

## 2. Background

### 2.1 Retrieval-Augmented Parameterisation and CAST

RAP (Kari, 2025) augments a base language model with domain-specific LoRA adapters at inference time. The CAST framework extends RAP to cross-architecture portability. Both are described primarily in preprint form; governance claims here are conditional on the architecture as specified and may require revision as the work matures.

The defining structural property of RAP/CAST relevant to this study is **cartridge composition**: multiple domain-specific LoRA adapters are combined at inference time to produce a single fused encoder. This study examines the governance implications of that composition pattern using **Task Arithmetic** (Ilharco et al., 2022) as the mathematically simplest instance:

    W_merged = W₀ + λ · (τ₁ + τ₂ + … + τₙ)

where τᵢ = Wᵢ − W₀ are task vectors. In the LoRA setting τᵢ = BᵢAᵢ, making Task Arithmetic equivalent to averaging the adapter weight matrices. **TIES-Merging** (Yadav et al., 2023) is studied as a second instance of the same pattern with sign-conflict resolution. The specific fusion implementation used in RAP/CAST production deployments may differ; findings here apply to the cartridge composition pattern as a class, with TA and TIES-Merging as two concrete realisations of it.

### 2.2 EU AI Act Compliance Requirements for High-Risk AI

The EU AI Act's Chapter III, Section 2 imposes obligations on providers of high-risk AI systems:

- **Art. 9 — Risk Management**: iterative identification of foreseeable risks. Each cartridge fusion creates an unvalidated configuration — a new risk event under Art. 9.
- **Art. 13 — Transparency**: providers must disclose "the characteristics, capabilities, and limitations" of the system. Inter-cartridge interference not captured by any monitoring signal is an undisclosed limitation.
- **Art. 14 — Human Oversight**: systems must be designed so operators can "immediately identify" when performance is not as intended (Recital 84). When a large fraction of predictions falls below a confidence threshold, the B(n) metric operationalises this requirement directly from the Act's own language.
- **Art. 15 — Accuracy and Robustness**: accuracy must be maintained at "appropriate levels" for the system's intended purpose.

### 2.3 Related Work

Governance frameworks for monolithic AI are well-developed (Jobin et al., 2019; Doshi-Velez and Kim, 2017). Model merging and task arithmetic have been studied from a performance perspective (Ilharco et al., 2022; Yadav et al., 2023; Yu et al., 2024) but not from a compliance perspective. To my knowledge, no prior work proposes compliance monitoring metrics for modular AI architectures under the EU AI Act, or tests a label-free drift signal against accuracy degradation across base models.

---

## 3. Methodology

### 3.1 Experimental Design

This study instantiates the RAP/CAST cartridge composition pattern using roberta-base (Liu et al., 2019) as the base model and the PEFT library (Mangrulkar et al., 2022) for LoRA fine-tuning. Task Arithmetic and TIES-Merging are used as tractable, publicly specified approximations of the fusion mechanism; the RAP/CAST architecture as described in Kari (2025) may employ different or more sophisticated fusion strategies, and governance findings here are conditional on the fusion mechanisms studied rather than constituting a direct evaluation of any specific RAP/CAST implementation. Seven independent domain-specific cartridges were trained on publicly available Annex III-relevant datasets, then progressively fused under both strategies, evaluating each condition on the primary task (Cartridge 1: `corporate_lobbying`).

**Seven experimental conditions** are defined by the number of cartridges fused (n = 1 to 7). For each condition, the following metrics are evaluated:
- Manifold Drift (δ) relative to the Condition 1 baseline
- Task accuracy on the primary evaluation set
- Oversight Burden B(n)
- System Efficacy E_sys

**Two fusion strategies** are compared:
- **Task Arithmetic (TA)**: equal-weight averaging, τ_fused = (1/n)Σ τᵢ
- **TIES-Merging**: trim–elect–merge procedure resolving sign conflicts before averaging

**Pilot/validation split**: compliance thresholds are derived from TA conditions n=1–4 only (pilot), then applied without adjustment to TA conditions n=5–7 and all TIES-Merging conditions (validation).

### 3.2 Datasets and Cartridges

All datasets were sourced from HuggingFace and are publicly available. All tasks were converted to binary classification to maintain a consistent architecture across cartridges.

**Table 1 — Cartridge Registry**

<div align="center">

| N | Name | Dataset | Domain | EU AI Act Annex |
|---|------|---------|--------|-----------------|
| 1 | corporate_lobbying | LegalBench (Guha et al., 2023) | Legal | III-5b |
| 2 | unfair_tos | LegalBench | Consumer Law | III-6 |
| 3 | overruling | LegalBench | Case Law | III-6 |
| 4 | hearsay | LegalBench | Evidence Law | III-6 |
| 5 | telemarketing_sales_rule | LegalBench | Regulatory | III-5b |
| 6 | financial_phrasebank | FinancialPhraseBank (Malo et al., 2014) | Financial | III-2 |
| 7 | eurlex | LexGLUE/EURLEX (Chalkidis et al., 2022) | EU Legislation | Annex III (all) |

</div>

All datasets were balanced to 50% positive/negative by stratified sampling (max 400 training, 150 evaluation per cartridge). Binary labels were constructed from original multi-class formats as described in Appendix A.

### 3.3 Model Architecture

- **Base model**: `roberta-base` (Liu et al., 2019; 125M parameters)
- **LoRA configuration**: r = 8, α = 16, dropout = 0.1, target modules = {query, value}
- **Classification head**: Linear(768, 2) per cartridge, task-specific, not fused
- **Training**: AdamW, lr = 2×10⁻⁴, 4 epochs, batch size 16, linear warmup (10%)
- **TIES-Merging trim ratio**: 20% (top-20% of parameters by magnitude retained per adapter)
- **Seed**: 42 (fully reproducible; see Appendix B and repository)

The classification head is intentionally excluded from fusion. Only the encoder LoRA weights are merged. All conditions use the Cartridge 1 classification head, measuring how fusion changes the encoder's representation of the primary task.

### 3.4 Governance Metrics

**Manifold Drift (δ)** measures activation-space displacement from the single-cartridge baseline:

    δₙ = ‖H_n(x) − H₁(x)‖_F / ‖H₁(x)‖_F

where H_n(x) are the CLS-token hidden state matrices from condition n evaluated on the same test set. δ is computable on any input, labelled or not, making it usable as a real-time monitoring signal.

**Oversight Burden B(n)** is the fraction of predictions whose maximum softmax probability falls below confidence threshold θ = 0.60:

    B(n) = |{i : max_c p(y=c|xᵢ) < θ}| / N

θ = 0.60 was calibrated to the single-cartridge model's observed confidence distribution (mean max-softmax ≈ 0.63). Different models or tasks may require recalibration.

**System Efficacy E_sys** captures the accuracy gain per unit of oversight burden:

    E_sys(n) = max(accuracy(n) − 0.5, 0) / (1 + B(n))

where 0.5 is the random-chance baseline for binary classification.

**Statistical analysis**: Pearson correlation between δ and accuracy drop; OLS regression (accuracy_drop ~ δ); Bonferroni-corrected pairwise z-tests comparing each condition against Condition 1 (α = 0.05). Seven experimental conditions is sufficient for exploratory analysis but not for confirmatory inference; statistical results are reported as descriptive estimates.

### 3.5 Pilot/Validation Threshold Protocol

To avoid the circularity of deriving thresholds and validating them on the same dataset, the following protocol is used:

1. Run TA conditions n=1–7 and TIES-Merging conditions n=1–7.
2. Observe only the pilot set (TA n=1–4) to derive δ thresholds:
   - Zone 1 upper bound: midpoint between δ at n=1 (baseline=0) and δ at n=2
   - Zone 2 upper bound: 75% of pilot δ maximum
   - B(n) and acc_drop thresholds: fixed a priori at 0.20/0.40 and 0.05/0.15 respectively (operationally motivated, not data-derived)
3. Apply derived thresholds without adjustment to:
   - TA validation conditions (n=5–7) — temporal hold-out
   - All TIES-Merging conditions (n=1–7) — method hold-out

**Table 2 — Compliance Zone Framework**

<div align="center">

| Zone | Label | δ (Art. 9) | Accuracy Drop (Art. 15) | B(n) (Art. 14) |
|------|-------|-----------|------------------------|----------------|
| 1 | Compliant | ≤ 0.052 | ≤ 5% | ≤ 20% |
| 2 | Caution | 0.052–0.090 | 5–15% | 20–40% |
| 3 | Non-Compliant | > 0.090 | > 15% | > 40% |

</div>

*δ boundaries (0.052 and 0.090) were derived from the TA pilot conditions (n=1–4) and are described in Section 3.5 and 4.1. B(n) and acc_drop boundaries were set a priori (Section 3.5).*

### 3.6 Replication on Gemma 3 270M

To test whether the roberta-base results depend on the base model, the experiment was rerun with `google/gemma-3-270m`. The seven cartridges, LoRA rank 8, both fusion strategies, the evaluation set (98 examples of the primary task) and the pilot/validation protocol are unchanged. Gemma's δ thresholds are derived from its own pilot conditions (n=1 to 4) by the same rule, giving Zone 1/2 and Zone 2/3 boundaries of 0.064 and 0.118.

Gemma is a decoder, so two implementation details change: δ uses the hidden state of the last non-padding token instead of the CLS token, and LoRA targets `q_proj` and `v_proj` instead of `query` and `value`.

The confidence threshold θ for B(n) needed a decision. In Section 3.4, θ = 0.60 was set about 0.03 below roberta-base's mean top confidence of 0.63. Gemma's mean top confidence at n=1 is 0.819, so 0.60 does not play the same role for it. Two analyses were therefore specified and committed to the repository before any Gemma result existed ([GEMMA_PREREGISTRATION.md](GEMMA_PREREGISTRATION.md)):

- **Primary:** the same rule as Section 3.4, Gemma's mean top confidence minus 0.03, giving θ = 0.789.
- **Secondary:** θ = 0.60 unchanged, for a like-for-like comparison. This run reuses the trained adapters, so only B(n) and E_sys can differ.

The replication ran on a free Colab T4 GPU; the notebook is in the repository.

---

## 4. Results

Sections 4.1 to 4.5 report the original roberta-base experiment. Section 4.6 reports the Gemma replication.

### 4.1 Pilot Threshold Derivation (TA n=1–4)

**Table 3 — Pilot Conditions (Task Arithmetic, n=1–4)**

<div align="center">

| n | δ | Accuracy | Acc. Drop | B(n) | E_sys |
|---|---|----------|-----------|------|-------|
| 1 | 0.0000 | 0.7551 | 0.0000 | 0.1531 | 0.2212 |
| 2 | 0.1037 | 0.7449 | 0.0102 | 1.0000 | 0.1224 |
| 3 | 0.1112 | 0.5918 | 0.1633 | 1.0000 | 0.0459 |
| 4 | 0.1198 | 0.3571 | 0.3980 | 1.0000 | 0.0000 |

</div>

From these pilot conditions, the following δ thresholds are derived:
- **Zone 1/2 boundary**: δ = 0.052 (midpoint between n=1 and n=2 values)
- **Zone 2/3 boundary**: δ = 0.090 (75% of pilot δ_max)

These thresholds are applied without adjustment to all subsequent analyses.

### 4.2 Task Arithmetic — Full Results (n=1–7)

**Table 4 — Task Arithmetic Conditions, All Compliance Zones**

<div align="center">

| n | δ | Accuracy | Acc. Drop | B(n) | E_sys | Zone |
|---|---|----------|-----------|------|-------|------|
| 1 | 0.0000 | 0.7551 | 0.0000 | 0.1531 | 0.2212 | Zone 1 |
| 2 | 0.1037 | 0.7449 | 0.0102 | 1.0000 | 0.1224 | Zone 3 |
| 3 | 0.1112 | 0.5918 | 0.1633 | 1.0000 | 0.0459 | Zone 3 |
| 4 | 0.1198 | 0.3571 | 0.3980 | 1.0000 | 0.0000 | Zone 3 |
| 5 | 0.1232 | 0.2755 | 0.4796 | 1.0000 | 0.0000 | Zone 3 |
| 6 | 0.1243 | 0.2653 | 0.4898 | 1.0000 | 0.0000 | Zone 3 |
| 7 | 0.1246 | 0.2653 | 0.4898 | 1.0000 | 0.0000 | Zone 3 |

</div>

*Validation conditions (n=5–7) are shaded; thresholds were not adjusted after seeing them.*

*Note on below-chance accuracy: at n=4 (0.3571) and n=5 (0.2755), task accuracy falls substantially below 50% (chance level), indicating systematic class-inversion rather than mere uncertainty. Equal-weight averaging of adapters trained on divergent domains inverts the primary task's decision boundary when conflicting adapters outnumber the primary adapter's gradient signal. This is a qualitatively distinct failure mode from the Art. 9/Art. 14 non-compliance at n=2.*

*Note on F1-macro: F1-macro at n=3 (0.5431) is higher than at n=1 (0.4302) despite lower accuracy. Softmax confidence collapse causes the fused model to predict both classes more evenly, improving macro-averaged recall at the cost of overall accuracy.*

**Figure 1** — Manifold Drift (δ) vs cartridge count with pilot-derived thresholds.

<div align="center"><img src="results/fig1_drift_curve.png" width="500"></div>

**Figure 2** — Accuracy degradation with Art. 15 thresholds.

![Figure 2 — Accuracy Degradation](results/fig2_accuracy_degradation.png)

**Figure 3** — B(n) (Art. 14) and E_sys on a dual-axis plot.

<div align="center"><img src="results/fig3_oversight_esys.png" width="500"></div>

**Figure 4** — Compliance zone map (δ × B(n)).

<div align="center"><img src="results/fig4_compliance_heatmap.png" width="500"></div>

### 4.3 TIES-Merging — Full Results (n=1–7)

**Table 5 — TIES-Merging Conditions (same pilot-derived thresholds applied)**

<div align="center">

| n | δ | Accuracy | Acc. Drop | B(n) | E_sys | Zone |
|---|---|----------|-----------|------|-------|------|
| 1 | 0.0000 | 0.7551 | 0.0000 | 0.1531 | 0.2212 | Zone 1 |
| 2 | 0.1044 | 0.7857 | 0.0000 | 1.0000 | 0.1429 | Zone 3 |
| 3 | 0.1017 | 0.7755 | 0.0000 | 1.0000 | 0.1378 | Zone 3 |
| 4 | 0.1111 | 0.6531 | 0.1020 | 1.0000 | 0.0765 | Zone 3 |
| 5 | 0.1141 | 0.5408 | 0.2143 | 1.0000 | 0.0204 | Zone 3 |
| 6 | 0.1153 | 0.4184 | 0.3367 | 1.0000 | 0.0000 | Zone 3 |
| 7 | 0.1133 | 0.4184 | 0.3367 | 1.0000 | 0.0000 | Zone 3 |

</div>

**Figure 6** — Method comparison: δ, B(n), and accuracy under both fusion strategies.

![Figure 6 — Task Arithmetic vs TIES-Merging Comparison](results/fig6_method_comparison.png)

### 4.4 Statistical Tests

**Task Arithmetic:**

**RQ1 (Drift):** δ increased monotonically across all seven TA conditions, from 0.0000 (n=1) to 0.1246 (n=7). The monotonic increase is predicted by Task Arithmetic: averaging additional task vectors increases Frobenius distance from the single-task manifold.

**RQ2 (Drift–Accuracy Correlation, TA):** Pearson r(δ, acc_drop) = 0.700 (p = 0.0800). OLS: R² = 0.490, slope = 3.4957. With seven conditions, Pearson p is a descriptive estimate only. The relationship is strictly monotone; Spearman ρ(δ, E_sys) = -0.906 (p = 0.0049), confirming higher drift reliably predicts lower system efficacy.

**RQ3 (Oversight Burden, TA):** Under equal-weight Task Arithmetic, B(n) increases from 0.1531 (n=1) to 1.0000 (n≥2) in a single cliff. The mechanism is softmax probability collapse: equal-weight averaging causes all predicted probabilities to concentrate near 0.50, making every prediction fall below θ=0.60. As shown in RQ6 below, TIES-Merging exhibits the same collapse on roberta-base, so it is not an artifact of equal-weight averaging. The Gemma replication (Section 4.6) shows no such collapse, so it is not a property of fusion in general either.

**RQ4 (Leading Indicator, roberta-base):** δ exceeds the Zone 1 boundary at n=2 (δ = 0.1037 > 0.052) while accuracy drop at n=2 remains at 0.0102, within Zone 1 for Art. 15. On roberta-base, the system is Art. 9 non-compliant before it is Art. 15 non-compliant, and an operator monitoring only task accuracy would not detect the breach at n=2. This did not replicate on Gemma (Section 4.6).

**Bonferroni-corrected pairwise tests** (TA, vs Condition 1): Conditions n = 3, 4, 5, 6, 7 showed statistically significant accuracy degradation (p < 0.05 after Bonferroni correction).

**TIES-Merging:**

**RQ5 (Drift, TIES):** δ under TIES-Merging: δ = 0.0000–0.1153. δ again exceeds the pilot Zone 1 boundary at n=2 — same threshold, independently validated.

**RQ6 (Burden, TIES):** B(n) under TIES-Merging collapses identically to TA: B(n) exceeds Zone 1 at n=2 and reaches 1.0000 immediately (max B(n) = 1.0000 at n=2 through n=7). TIES-Merging resolves sign conflicts in adapter weights but does not prevent the confidence collapse. This suggests the B(n) cliff on roberta-base is not caused by weight-level sign interference alone, but by the classification head seeing out-of-distribution representations from the fused encoder, however the adapter weights are combined. B(n) is therefore not a differentiating signal between fusion methods on roberta-base. Gemma did not show the cliff (Section 4.6).

**RQ7 (Accuracy, TIES):** Pearson r(δ, acc_drop, TIES) = 0.501 (p = 0.2519). OLS R² = 0.251. The weaker r vs TA reflects the governance paradox that motivates this paper: at n=2, TIES-Merging shows acc_drop = 0.000 (accuracy improved from 75.5% to 78.6%) while δ already exceeds the Art. 9 Zone 1 threshold. At n=3, accuracy also remains above baseline (77.6%). An operator monitoring only Art. 15 accuracy would see TIES-Merging on roberta-base as performing better than the single-cartridge system at n=2 and n=3, while δ signals Art. 9 non-compliance from n=2 onward. On Gemma, TIES-Merging lost 9.2 points of accuracy at n=2 (Section 4.6), so this paradox is specific to roberta-base.

### 4.5 Empirically Proposed EU AI Act Compliance Thresholds

**Table 6 — Proposed Compliance Breakpoints, roberta-base (Pilot-Derived, TA-Validated). Gemma breakpoints are in Section 4.6.**

<div align="center">

| EU AI Act Article | Proposed Threshold | First Exceeded (TA) | First Exceeded (TIES) |
|---|---|---|---|
| Art. 9 — Risk Management (Caution) | δ > 0.052 | n = 2 | n = 2 |
| Art. 9 — Risk Management (Non-Compliant) | δ > 0.090 | n = 2 | n = 2 |
| Art. 14 — Human Oversight (Caution) | B(n) > 0.20 | n = 2 | n = 2 |
| Art. 14 — Human Oversight (Non-Compliant) | B(n) > 0.40 | n = 2 | n = 2 |
| Art. 15 — Accuracy (Caution) | Drop > 5 pp | n = 3 | n = 4 |
| Art. 15 — Accuracy (Non-Compliant) | Drop > 15 pp | n = 3 | n = 5 |

</div>

*δ thresholds derived from pilot (TA n=1–4); applied without adjustment to validation and TIES conditions. B(n) and acc_drop thresholds are a priori operational choices, not data-derived.*

**Figure 5** — δ vs accuracy drop correlation with OLS fit.

<div align="center"><img src="results/fig5_delta_accuracy_correlation.png" width="500"></div>

### 4.6 Replication on Gemma 3 270M

**Table 7 — Gemma, Task Arithmetic (Gemma pilot thresholds; B(n) at both thresholds)**

<div align="center">

| n | δ | Accuracy | Acc. Drop | B(n), θ=0.789 | B(n), θ=0.60 | Art. 9 | Art. 15 |
|---|---|----------|-----------|------|------|------|------|
| 1 | 0.0000 | 0.6837 | 0.0000 | 0.3776 | 0.1122 | Zone 1 | Zone 1 |
| 2 | 0.1274 | 0.5612 | 0.1224 | 0.5102 | 0.1837 | Zone 3 | Zone 2 |
| 3 | 0.1519 | 0.5102 | 0.1735 | 0.4796 | 0.1633 | Zone 3 | Zone 3 |
| 4 | 0.1571 | 0.5000 | 0.1837 | 0.4796 | 0.1531 | Zone 3 | Zone 3 |
| 5 | 0.1604 | 0.5000 | 0.1837 | 0.4592 | 0.1429 | Zone 3 | Zone 3 |
| 6 | 0.1616 | 0.5000 | 0.1837 | 0.4592 | 0.1531 | Zone 3 | Zone 3 |
| 7 | 0.1612 | 0.5102 | 0.1735 | 0.4490 | 0.1531 | Zone 3 | Zone 3 |

</div>

**Table 8 — Gemma, TIES-Merging (same thresholds)**

<div align="center">

| n | δ | Accuracy | Acc. Drop | B(n), θ=0.789 | B(n), θ=0.60 | Art. 9 | Art. 15 |
|---|---|----------|-----------|------|------|------|------|
| 1 | 0.0000 | 0.6837 | 0.0000 | 0.3776 | 0.1122 | Zone 1 | Zone 1 |
| 2 | 0.1136 | 0.5918 | 0.0918 | 0.4490 | 0.1327 | Zone 2 | Zone 2 |
| 3 | 0.1334 | 0.5816 | 0.1020 | 0.4694 | 0.1531 | Zone 3 | Zone 2 |
| 4 | 0.1377 | 0.5510 | 0.1327 | 0.4694 | 0.1633 | Zone 3 | Zone 2 |
| 5 | 0.1392 | 0.5714 | 0.1122 | 0.4694 | 0.1939 | Zone 3 | Zone 2 |
| 6 | 0.1428 | 0.5204 | 0.1633 | 0.4796 | 0.1939 | Zone 3 | Zone 3 |
| 7 | 0.1409 | 0.5204 | 0.1633 | 0.4898 | 0.1939 | Zone 3 | Zone 3 |

</div>

**Drift and accuracy move together.** Pearson r(δ, acc_drop) = 0.990 (p < 0.001, OLS R² = 0.98) under Task Arithmetic and 0.920 (p = 0.003, R² = 0.85) under TIES-Merging. On roberta-base the same statistics were 0.700 (p = 0.080) and 0.501 (p = 0.252).

**No lead over accuracy at the 5-point line.** Under Task Arithmetic, accuracy fell 12.2 points at n=2, past the a priori 5-point Art. 15 caution line, at the same step at which δ entered Zone 3. Under TIES-Merging it fell 9.2 points at n=2 while δ entered Zone 2. Unlike roberta-base, Gemma never showed a step where δ had crossed its boundary and accuracy had not.

**A lead over a significance-tested accuracy alarm.** With 98 evaluation examples, Bonferroni-corrected pairwise tests found significant accuracy degradation from n=3 under Task Arithmetic and only from n=6 under TIES-Merging. δ crossed its caution boundary at n=2 under both. An operator who waits for a statistically significant accuracy drop before acting would be warned earlier by δ on both models.

**Oversight burden did not collapse.** With the primary threshold (θ = 0.789), B(n) stayed between 0.38 and 0.51 across all conditions and both methods. Nothing resembling the roberta-base jump to 1.0 at n=2 occurred.

**The Art. 14 verdict depends on θ alone.** Same model, same adapters, same predictions:

<div align="center">

| Gemma, Art. 14 | θ = 0.789 (primary) | θ = 0.60 (secondary) |
|---|---|---|
| B(n) at n=1 | 0.378 | 0.112 |
| Caution (B(n) > 0.20) first reached | n = 1 | never |
| Non-Compliant (B(n) > 0.40) first reached | n = 2 | never |

</div>

δ, accuracy and the Art. 9 and Art. 15 zones are identical in both runs.

**Figure 7** — δ vs accuracy drop on Gemma 3 270M, Task Arithmetic.

<div align="center"><img src="results_gemma/fig5_delta_accuracy_correlation.png" width="500"></div>

---

## 5. Discussion

### 5.1 δ Tracks Fusion Damage; Whether It Leads Depends on the Model

The two models agree on one thing: δ responds as soon as a second cartridge is fused, and it rises broadly in step with the accuracy loss that follows. They disagree on timing. On roberta-base, accuracy held at n=2 and collapsed from n=3, so δ was one step ahead and the planned correlation over all seven conditions was weak (r = 0.70 and 0.50). On Gemma, accuracy fell at n=2 together with δ, so there was no lead and the correlation was strong (r = 0.99 and 0.92). The original leading-indicator result and the weaker roberta-base correlation are two views of the same step.

An exploratory check, not part of the original or the preregistered analysis, supports this reading. Leaving out n=1 and correlating δ with accuracy drop over n=2 to 7 gives r = 0.998 (Task Arithmetic) and 0.899 (TIES-Merging) on roberta-base, and 0.964 and 0.750 on Gemma. With six points each, these numbers are descriptive only.

The governance implication is narrower than in version 1 but more robust. δ is not a guaranteed early warning. It is a label-free number that follows real accuracy loss closely on both models, and that is useful on its own: in production, fresh labels are rarely available, while δ needs one forward pass on a sample of live inputs. The EU AI Act's separate Art. 9 requirement implies that accuracy dashboards (Art. 15) are not enough, but gives no guidance on what to measure. δ is offered as a concrete candidate for that gap.

One form of lead did hold on both models. With 98 evaluation examples, a statistically significant accuracy drop appeared later than δ crossed its caution boundary (Section 4.6). An operator whose accuracy alarm waits for significance would be warned earlier by δ.

### 5.2 What δ Actually Measures and Its Limits

δ measures the displacement of CLS-token representations in the final hidden layer between the single-cartridge baseline and the fused model. It is a proxy for how much the fused model's "view" of the primary task's input space has shifted — not a direct measure of risk. The connection to Art. 9 risk management is inferential: large representation shifts imply the model is processing inputs through a different feature lens than was validated, creating unmonitored risk in the sense of the Act.

δ has two important limitations as a compliance signal. First, it is relative to the single-cartridge baseline, which in this study achieved F1-macro of 0.43 on the primary task — a weak baseline. If the baseline cartridge is poorly trained, δ measures deviation from a poor starting point. Second, the thresholds proposed here (Zone 1/2 boundary at δ = 0.052) are specific to LoRA rank r=8. Different ranks, base models, or domains will produce different δ ranges; the thresholds require recalibration per deployment context. The replication shows this directly: the same derivation rule gave a Zone 1/2 boundary of 0.052 on roberta-base and 0.064 on Gemma.

### 5.3 Confidence Collapse on roberta-base Is Not Method-Specific, and Not General

An anticipated finding was that TIES-Merging, by resolving sign conflicts before averaging, would preserve classification head calibration better than equal-weight Task Arithmetic. On roberta-base the results contradict this hypothesis: B(n) collapses to 1.0 at n=2 under both methods. On Gemma, B(n) does not collapse under either method (Section 4.6). Version 1 of this paper suggested the collapse was a property of fusion in general; the replication shows it is a property of roberta-base, and the explanation below applies to that model.

The mechanism appears to be classification-head miscalibration rather than weight-level sign conflict. The Cartridge 1 head (Linear(768, 2)) was trained on encoder representations produced by the single-cartridge adapter. When any fusion occurs — regardless of whether sign conflicts are resolved — the encoder produces representations that differ substantially from its single-cartridge outputs (as δ confirms). The head, seeing these shifted representations as out-of-distribution inputs, loses its calibration: softmax probabilities concentrate near 0.50, driving every prediction below θ=0.60.

This is a structural observation: the problem is not the algorithm used to combine adapter weights but the distributional shift those weights impose on the shared classification head. The implication for governance is that B(n) monitoring does not usefully differentiate between fusion strategies; δ is the more informative signal for detecting when the fused system has left its validated operating region.

The practical upshot for operators of roberta-base: neither fusion method offers an Art. 14 advantage over the other at n=2. Both require immediate human oversight when adding a second cartridge. TIES-Merging does offer a substantial Art. 15 advantage — accuracy at n=2 under TIES (78.6%) is higher than the single-cartridge baseline (75.5%), and remains above that baseline through n=3, while TA drops to 59.2% at n=3. Operators choosing between fusion methods can expect better task accuracy from TIES-Merging without any reduction in the Art. 9 or Art. 14 compliance obligations. On Gemma, TIES-Merging also kept more accuracy than Task Arithmetic at every n ≥ 2, although it still lost 9.2 points at n=2.

### 5.4 The Oversight Threshold Is a Compliance Decision

On Gemma, moving θ from 0.789 to 0.60 changes the Art. 14 verdict from "Caution from the start" to "Compliant at every step", with the same model, the same adapters and the same predictions. Nothing else in the analysis moves.

Art. 14 states what effective human oversight must achieve. It does not give a confidence threshold. The threshold that turns softmax scores into a review queue is therefore a design choice with legal consequences. This paper's recommendation is to treat it as a documented decision with an owner: fix the rule before measuring, record why it has that value, and recalibrate it per model, as the replication did. Reporting B(n) without θ, or comparing B(n) across models at one fixed θ, says little about oversight capacity.

### 5.5 Limitations

**Scale and number of models.** The experiment uses two small models: roberta-base (125M parameters) and Gemma 3 270M. Two models were enough to show that the leading-indicator result and the B(n) collapse depend on the model; they are not enough to show how general the relationship between δ and accuracy is. Larger models may exhibit slower or faster drift accumulation. A Llama-3.2-3B configuration is included in the repository for users with GPU access.

**Small evaluation set.** The primary task is evaluated on 98 examples. A drop of 9 to 12 points, as Gemma showed at n=2, is not statistically significant at this size after Bonferroni correction. Both the timing comparisons and the zone assignments for accuracy would be more reliable with a larger evaluation set.

**Single-task evaluation.** All conditions are evaluated on the Cartridge 1 primary task only. This guarantees some degradation by design: any fusion that shifts representations toward non-primary domains will hurt primary-task performance. A more rigorous evaluation would assess accuracy across all seven tasks after fusion, or use a held-out task not in the training set. The current design answers "does multi-domain fusion hurt the primary task?" but not "does multi-domain fusion hurt overall performance?" — the policy-relevant question.

**Weak primary-task baseline.** roberta-base achieves F1-macro of 0.43 on `corporate_lobbying` at n=1 (accuracy = 0.7551, but the positive class rate in evaluation is 38%, causing a gap between accuracy and macro F1). The model predicts the majority class well but has limited recall on positive cases. Degradation measured from a weak baseline has limited practical interpretability. Future work should use tasks where the baseline cartridge is genuinely competent.

**No Zone 2 observations on roberta-base.** On roberta-base, both the TA and TIES-Merging compliance tables show only Zone 1 (n=1) and Zone 3 (n≥2) for overall compliance; no Zone 2 intermediate was observed. (Gemma did pass through Zone 2: for Art. 9 under TIES-Merging at n=2, and for Art. 15 under both methods.) The Zone 2 boundary was derived from pilot data but never empirically traversed. This could mean Zone 2 is a valid operating region that lies between the tested cartridge counts, or that the cliff-like transition from Zone 1 to Zone 3 reflects a genuine property of LoRA fusion at this parameter scale. Finer-grained conditions (e.g., n=1.5 via partial fusion coefficients) could test this.

**Classification-head architecture assumption.** The B(n)=1.0 collapse finding is specific to the single fixed classification head design used here — a single Linear(768, 2) layer trained on the primary task alone and shared across all fusion conditions. This design means any adapter fusion that shifts encoder representations will immediately push the head out of distribution. RAP/CAST deployments using alternative head architectures — shared heads trained on mixed tasks, per-cartridge task-specific heads, routing layers that select the appropriate head at inference time, or learned head ensembles — may exhibit substantially different B(n) behaviour under fusion. The confidence-collapse finding should be understood as a property of the single-head instantiation used here, not a claim about the RAP/CAST cartridge composition pattern in general.

**Statistical power.** Seven conditions is sufficient for descriptive exploration. The Pearson p values should be interpreted as descriptive estimates, not confirmatory tests.

**Threshold scope.** Proposed thresholds apply to the specific base model, LoRA rank, and domain mix used here. Cross-architecture and cross-domain validation is required before operational deployment.

### 5.6 Future Work

1. **Multi-task evaluation**: Assess accuracy across all seven tasks after each fusion condition to produce a full accuracy surface.
2. **Additional fusion methods**: Extend the comparison to DARE (Yu et al., 2024) and learned mixing-coefficient optimisation, to determine whether any fusion method can preserve classification-head calibration (B(n)) when more than one adapter is active — which neither TA nor TIES-Merging achieves here.
3. **Scale variation**: Replicate across LoRA ranks r ∈ {4, 8, 16, 32} to derive rank-specific δ threshold curves, and test with larger base models.
4. **Independent threshold validation**: the Gemma replication preregistered its threshold decisions. The next step is to preregister δ thresholds derived from a pilot study and validate them on new domains not in the pilot, a stronger pre-specification than the internal split used here.
5. **Field study**: Measure actual operator decision quality as a function of cartridge count, to validate whether B(n) is an accurate proxy for the Art. 14 oversight capacity the EU AI Act requires.
6. **More base models and a larger evaluation set**: rerun the replication notebook on a third base model, with an evaluation set large enough that a 5-point accuracy drop is statistically detectable.

---

## 6. Conclusion

This paper proposes activation drift (δ) as a label-free compliance signal for modular AI under the EU AI Act. Across seven Annex III domain cartridges, two fusion methods and two base models, δ tracks the accuracy damage that fusion does to the primary task, closely so on Gemma 3 270M (r = 0.99 and 0.92). Because it needs no labels, it can be monitored on live traffic where accuracy cannot.

Version 1 of this paper claimed more: that δ warns before accuracy does. That held on roberta-base and did not replicate on Gemma, where accuracy fell at the same step. The claim that survives is narrower: δ responds immediately to fusion, and on both models it crossed its caution boundary before a statistically significant accuracy drop appeared on a 98-example evaluation set. The roberta-base collapse of oversight burden to 1.0 also did not replicate, and Gemma's Art. 14 verdict turned on the confidence threshold alone, which makes that threshold a compliance decision in its own right.

These results are offered as a proof of concept and research template. Proposed thresholds require replication across more base models, LoRA ranks and domain distributions before operational adoption. The code, all results and the replication notebook are publicly available to support that work.

---

## Acknowledgments

The author thanks Al Kari for the RAP and CAST architecture work that directly motivated this study, and the Google Developer Experts peer review group for early engagement with related work in this space.

---

## AI Use Disclosure

**Version 1 (July 2026).** The research questions, experimental design, metric formulations (δ, B(n), E_sys), EU AI Act compliance framework and the original leading-indicator thesis are the author's own. Claude (Anthropic), a large language model AI assistant, was used to assist with manuscript formatting and editing of written passages for clarity. The AI did not generate the research ideas, select the datasets, define the governance metrics, interpret the results, or determine the conclusions.

**Version 2 (December 2026).** The author decided to replicate the study on a second base model, chose the threshold rules before the run, and chose how the paper's main claim is restated in light of the results. Claude (Anthropic) helped adapt and run the replication code, carried out the exploratory analysis in Section 5.1, and drafted the revised text, which the author reviewed and edited. This disclosure is made in accordance with emerging norms for transparent AI-assisted academic writing.

---

## References

Chalkidis, I., Jana, A., Hartung, D., Bommarito, M., Androutsopoulos, I., Katz, D. M., and Aletras, N. (2022). LexGLUE: A Benchmark Dataset for Legal Language Understanding in English. *ACL 2022*.

Doshi-Velez, F. and Kim, B. (2017). Towards a rigorous science of interpretable machine learning. *arXiv:1702.08608*.

European Parliament and Council (2024). Regulation (EU) 2024/1689 of the European Parliament and of the Council of 13 June 2024 laying down harmonised rules on artificial intelligence (Artificial Intelligence Act). *Official Journal of the European Union*.

Guha, N. et al. (2023). LegalBench: A Collaboratively Built Benchmark for Measuring Legal Reasoning in Large Language Models. *NeurIPS 2023 Datasets and Benchmarks*.

Hu, E. J. et al. (2022). LoRA: Low-Rank Adaptation of Large Language Models. *ICLR 2022*.

Ilharco, G. et al. (2022). Editing Models with Task Arithmetic. *arXiv:2212.04089*.

Jobin, A., Ienca, M., and Vayena, E. (2019). The global landscape of AI ethics guidelines. *Nature Machine Intelligence*, 1(9), 389–399.

Kari, A. (2025). Cartridge Activation Space Transfer (CAST). *arXiv:2510.17902*.

Liu, Y. et al. (2019). RoBERTa: A Robustly Optimized BERT Pretraining Approach. *arXiv:1907.11692*.

Malo, P. et al. (2014). Good debt or bad debt: Detecting semantic orientations in economic texts. *Journal of the American Society for Information Science and Technology*, 65(4).

Mangrulkar, S. et al. (2022). PEFT: State-of-the-art Parameter-Efficient Fine-Tuning. https://github.com/huggingface/peft.

Novelli, C. et al. (2024). Generative AI in EU Law: Liability, Privacy, Intellectual Property, and Cybersecurity. *arXiv:2401.07348*.

Veale, M. and Borgesius, F. Z. (2021). Demystifying the Draft EU Artificial Intelligence Act. *Computer Law Review International*, 22(4), 97–112.

Yadav, P. et al. (2023). TIES-Merging: Resolving Interference When Merging Models. *NeurIPS 2023*.

Yu, L. et al. (2024). Language Models are Super Mario: Absorbing Abilities from Homologous Models as a Free Lunch. *ICML 2024*.

---

## Appendix A — Dataset Binarisation

<div align="center">

| Cartridge | Original Labels | Binary Rule |
|---|---|---|
| corporate_lobbying | Yes / No | Yes → 1 |
| unfair_tos | Other / [clause types] | Other → 0; any clause type → 1 |
| overruling | Yes / No | Yes → 1 |
| hearsay | Yes / No | Yes → 1 |
| telemarketing_sales_rule | Yes / No | Yes → 1 |
| financial_phrasebank | 0=neg, 1=neutral, 2=pos | label==2 → 1 |
| eurlex | Multilabel EUROVOC list | EUROVOC concept 28 present → 1 |

</div>

---

## Appendix B — Reproducibility

All experiments were conducted with seed = 42. Full reproducibility is documented in the project README.

*Repository*: https://github.com/VinitaSilaparasetty/rap-eu-governance  
*Framework*: Python 3.12, PyTorch 2.2.2, transformers 4.44.2, PEFT 0.10.0
