# Empirical Data Analysis: Proposed LIAR2 Pipeline and MV-SupGCN

## Scope and evidence

This analysis combines the saved LIAR2 split summaries and one recorded model run with the MV-SupGCN description supplied for this study. The architecture description is a conceptual reference, not a result reproduced from its paper. No matched MV-SupGCN experiment has been run on LIAR2, so the results below compare the implemented LIAR2 variants with one another; they do not establish that either method is superior.

## Dataset profile and label transformation

The dataset contains **22,962 fact-checked claims**: 18,369 train, 2,297 validation, and 2,296 test. The study maps the original six LIAR2 labels into False (pants-fire/false), Suspicious (barely-true/half-true), and True (mostly-true/true). The resulting totals are 9,636 False (41.96%), 7,312 Suspicious (31.84%), and 6,014 True (26.19%). This aggregation reduces label granularity, so three-class scores are not directly comparable to six-class benchmark results.

## Implemented pipeline versus supplied MV-SupGCN description

The current pipeline uses frozen `all-MiniLM-L6-v2` claim embeddings, a three-layer text MLP, a three-layer weighted GCN over claim relations, a metadata MLP residual, and a learned two-view gate. Relation edges are based on shared speaker, subject, or context fields within each split. LIAR2 does **not** contain retweets, user interactions, or propagation trees; this graph is metadata co-occurrence, not a social propagation graph. Training uses class-weighted cross-entropy plus sampled supervised contrastive loss over the mapped three-class labels; a separate self-contrastive term is not implemented.

As described in the supplied comparison, MV-SupGCN uses multiple graph views, feature-space KNN and semi-supervised similarity graphs, native dataset labels, soft-vote fusion, and combined cross-entropy/supervised-contrastive/self-contrastive objectives. These are method-level differences, not evidence that one architecture performs better. A valid numerical comparison requires both methods to use the same LIAR2 samples, label mapping, split protocol, metric definitions, and tuning budget.

## Latest supplied three-class model-performance report

| Model variant | Best validation macro-F1 | Test accuracy | Test macro-F1 |
|---|---:|---:|---:|
| Two-view no-graph MLP | 0.5293 | **0.5396** | **0.5316** |
| Two-view GCN | **0.5301** | 0.5283 | 0.5125 |
| Statement-only GCN | 0.4945 | 0.5013 | 0.4892 |
| Metadata-only GCN | 0.4633 | 0.5131 | 0.4750 |
| Majority-False baseline | — | 0.4194 | 0.1970 |

In this supplied report, the two-view GCN has the highest validation macro-F1 (0.5301), but the no-graph MLP has the highest test macro-F1 (0.5316) and leads all reported test metrics among the trained variants. Relative to the majority baseline, it improves accuracy by 12.02 percentage points and macro-F1 by 33.46 points. These are single-run results, and the small validation difference (0.0008) between the two-view GCN and no-graph MLP should not be overinterpreted.

The revised three-class hybrid's validation macro-F1 0.5476 and test macro-F1 0.5646 come from a separate run that is not included in this report. Because its training configuration changed and there is no matched hybrid result in the latest CSV, it should be reported separately, not ranked against these updated rows. Previously stored per-class scores and confusion matrices also refer to an earlier run; the supplied report does not include updated class-level metrics.

## Interpretation and next analysis steps

The latest summary supports a limited empirical statement: on the reported run, the two-view no-graph MLP has the strongest held-out aggregate metrics, while the two-view GCN slightly leads on validation macro-F1. It does not isolate the causal effect of graph message passing, metadata, or view fusion. The separate revised-hybrid diagnostics (mean metadata gate 0.575; text gate 0.425; branch macro-F1 0.531 metadata and 0.520 text) describe that hybrid run only and cannot explain the updated comparison.

The separate six-class experiment retains LIAR2's original labels and reports a modest hybrid macro-F1 lead over the no-graph MLP (0.2912 versus 0.2786), but lower macro OVR AUC (0.6874 versus 0.6984). The hybrid gate is strongly metadata-dominant (0.9386 metadata, 0.0614 text), and per-class performance is uneven. For a stronger comparison, rerun all variants with matched training conditions and multiple fixed seeds, report uncertainty and refreshed per-class results, and evaluate a verified MV-SupGCN baseline on identical data. Do not claim superiority, social-propagation modeling, or causal percentage gains until such experiments provide evidence.
