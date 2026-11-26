# LIAR2 six-class model analysis

## Evaluation design

This supplementary experiment retains the six original LIAR2 labels (pants-fire, false, barely-true, half-true, mostly-true, and true). All model variants use the official train/validation/test splits. Checkpoints are selected by validation macro-F1; the test split is reserved for final reporting. The majority baseline predicts the most frequent training label.

## Class distribution by split

```
             train  validation  test
class                               
pants-fire    2425         303   303
false         5284         661   660
barely-true   2882         361   360
half-true     2967         371   371
mostly-true   2743         343   343
true          2068         258   259
```

## Model comparison

| model | best_validation_macro_f1 | test_accuracy | test_macro_precision | test_macro_recall | test_macro_f1 | test_weighted_f1 | test_macro_ovr_roc_auc |
|---|---|---|---|---|---|---|---|
| hybrid_three_layer | 0.2817 | 0.3062 | 0.3041 | 0.2976 | 0.2912 | 0.311 | 0.6874 |
| two_view_no_graph_mlp | 0.28 | 0.2875 | 0.3125 | 0.3173 | 0.2786 | 0.2693 | 0.6984 |
| two_view_gcn | 0.1902 | 0.2334 | 0.2411 | 0.2676 | 0.191 | 0.1693 | 0.6729 |
| metadata_only_gcn | 0.1898 | 0.2417 | 0.2066 | 0.2415 | 0.1858 | 0.2127 | 0.6547 |
| statement_only_gcn | 0.1241 | 0.2875 | 0.0884 | 0.2024 | 0.1231 | 0.1747 | 0.6002 |
| majority_baseline_false | nan | 0.2875 | 0.0479 | 0.1667 | 0.0744 | 0.1284 | 0.5 |

## Hybrid per-class test scores

| class | precision | recall | f1_score | support |
|---|---|---|---|---|
| pants-fire | 0.4421 | 0.3399 | 0.3843 | 303 |
| false | 0.534 | 0.3924 | 0.4524 | 660 |
| barely-true | 0.2314 | 0.3722 | 0.2854 | 360 |
| half-true | 0.1758 | 0.1294 | 0.1491 | 371 |
| mostly-true | 0.2292 | 0.1924 | 0.2092 | 343 |
| true | 0.2123 | 0.3591 | 0.2669 | 259 |

## Contribution and interpretation

This experiment preserves the original six veracity labels and compares the three-layer gated text/metadata-relation model with text-only, metadata-only, two-view graph and no-graph variants on the same official splits. Per-view supervision, validation prediction coverage, gate weights, class-wise confusion, and per-class test probabilities make the hybrid's behavior inspectable. The single-seed comparison is descriptive and is not evidence of statistical significance or generalization. The hybrid has the strongest validation macro-F1 in this run (0.2817); its test macro-F1 is 0.2912 versus 0.2786 for the no-graph MLP, while its macro OVR AUC is 0.6874 versus 0.6984. The mean gate assigns 0.9386 to metadata and 0.0614 to text, so this is not balanced view fusion. Independent seeds and matched ablations are still required before attributing any difference to an individual component.

The per-class hybrid scores and branch/gate diagnostics should be read alongside the aggregate metrics because performance is uneven across labels. The CSV exports include per-example six-class probabilities for multiclass one-vs-rest ROC-AUC and calibration analyses, plus per-epoch validation confusion cells, prediction counts, branch scores, and gate summaries. No test-set metric was used for checkpoint selection. Repeated seeds and component-matched ablations remain necessary for significance or causal claims.
