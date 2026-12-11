# Reading notes

Papers read, with how each relates to the studies here.

## Weichwald (MATH, Copenhagen Causality Lab)
- **Jørgensen, Gresele, Weichwald. *What is causal about causal models and representations?*** arXiv:2501.19335 (v3, Oct 2026). Interpreting actions as interventions; the "natural" interpretation is circular; impossibility result. Section 6.1.2 defines a causal representation by interventional validity and lists criteria for choosing between representations, including being *useful for a prespecified downstream task*; calls the choice between representations "a pressing question for future research". → A treatment decision is such a downstream task.
- **Rischel, Weichwald. *Compositional abstraction error and a category of causal models.*** UAI 2021 (PMLR 161). Errors of moving from fine- to coarse-grained variables should compose. → Study 02's raw → binned → score is a chain of abstractions; decision loss could be such an error.
- **Weichwald. *Pragmatism and Variable Transformations in Causal Modelling.*** ETH thesis 2019. When transforming variables preserves causal reasoning depends on the intervention set.
- To read: Reisach, Suárez, Weichwald et al., *The Case for Time in Causal DAGs* (relevant to CGM time series).

## Gabriel (Public Health, SMARTBiomed)
- **Hruza, Gabriel, Sjölander, Bhatt, Sachs. *Nonparametric bounds for evaluating the clinical utility of treatment rules.*** arXiv:2508.14653. Bounds on the expected outcome if a new rule were adopted, with unmeasured confounding; IV extensions. → The honest version of study 02's policy-value column.
- To read: one SMARTBiomed paper on CGM summaries / diabetes data (not yet found; search smartbiomed.dk publications).

## Background
- Hernán & Robins, *Causal Inference: What If*, part I (ch. 1–10) and ch. 12–13 (IPW, standardisation; reproduced in study 01).
- To read: Athey & Wager (2021) policy learning; Kennedy (2023) DR-learner, which study 02 uses in its simplest form.
