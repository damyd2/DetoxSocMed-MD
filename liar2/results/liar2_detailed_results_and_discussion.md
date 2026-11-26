# Detailed Results and Discussion

## 1. Dataset and evaluation setup

The analysis uses the official LIAR2 train, validation, and test files: 18,369, 2,297, and 2,296 claims, respectively, for 22,962 claims overall. The reported experiment maps the original six veracity labels into three study-defined groups: False (pants-fire and false), Suspicious (barely-true and half-true), and True (mostly-true and true). The resulting counts are 9,636 False (41.96%), 7,312 Suspicious (31.84%), and 6,014 True (26.19%). The test split contains 963, 731, and 602 examples from these groups.

The three-class mapping is a coarser task than the original LIAR2 six-class task. Results should therefore be described as three-class LIAR2 results, not as six-class benchmark performance. The latest supplied performance report updates the four non-hybrid model variants; it does not contain a revised-hybrid row. The revised hybrid result comes from a separate run and is reported separately rather than ranked with the updated variants.

## 2. Overall model comparison

| Model | Best validation macro-F1 | Test accuracy | Test macro-precision | Test macro-recall | Test macro-F1 | Test weighted-F1 |
|---|---:|---:|---:|---:|---:|---:|
| Two-view no-graph MLP | 0.5293 | **0.5396** | **0.5460** | **0.5297** | **0.5316** | **0.5499** |
| Two-view GCN | **0.5301** | 0.5283 | 0.5314 | 0.5097 | 0.5125 | 0.5372 |
| Statement-only GCN | 0.4945 | 0.5013 | 0.4916 | 0.4916 | 0.4892 | 0.5056 |
| Metadata-only GCN | 0.4633 | 0.5131 | 0.5254 | 0.5186 | 0.4750 | 0.4942 |
| Majority-False baseline | — | 0.4194 | 0.1398 | 0.3333 | 0.1970 | 0.2479 |

In the updated four-model report, two-view GCN has the highest validation macro-F1 (0.5301), while the two-view no-graph MLP has the highest test macro-F1 (0.5316) and leads the other reported test metrics. The validation gap between those models is just 0.0008; their test macro-F1 difference is 0.0190. Since the report is one run, the ranking divergence is descriptive rather than evidence of statistical significance.

The no-graph MLP improves over the majority baseline by 12.02 percentage points in accuracy and 33.46 points in macro-F1. The revised hybrid's separate prior result (test macro-F1 0.5646) is not in this report and must not be ranked directly against these updated variants as a matched comparison.

## 3. Class-level results

The following per-class F1 values come from the earlier saved ablation artifacts, not from the latest overall-metrics report. That report has no per-class output; these older values should not be presented as the detailed breakdown of the updated metrics. Each class has a fixed test support of 963 False, 731 Suspicious, and 602 True claims.

| Model | False F1 | Suspicious F1 | True F1 |
|---|---:|---:|---:|
| Statement-only GCN | 0.6400 | 0.4234 | 0.4280 |
| Metadata-only GCN | 0.6307 | 0.3199 | 0.4300 |
| Two-view GCN | **0.6885** | 0.2857 | **0.4547** |
| Two-view no-graph MLP | 0.6793 | **0.4937** | 0.4538 |
| Revised three-layer hybrid | **0.7057** | 0.4465 | **0.5416** |

The revised hybrid has higher False and True F1 than the earlier variants in the table, but lower Suspicious F1 than the no-graph MLP (0.4937 versus 0.4465). As with aggregate scores, these cross-run class-level differences are descriptive and not controlled component comparisons. The metadata-only GCN has the highest False precision (0.8587) among the earlier variants, but False recall is only 0.4984; its True recall is higher (0.6096) while its Suspicious recall is low (0.2982).

### Revised hybrid per-class metrics

| Class | Precision | Recall | F1 | Support |
|---|---:|---:|---:|---:|
| False | 0.7982 | 0.6324 | 0.7057 | 963 |
| Suspicious | 0.4632 | 0.4309 | 0.4465 | 731 |
| True | 0.4619 | 0.6545 | 0.5416 | 602 |

False has the highest F1 (0.7057) and Suspicious the lowest (0.4465). The revised hybrid recalls 65.45% of True examples, but True precision is 0.4619, showing substantial remaining ambiguity.

### Confusion pattern for the earlier two-view no-graph MLP

Rows are actual classes; columns are predicted classes.

| Actual \ Predicted | False | Suspicious | True |
|---|---:|---:|---:|
| False | 573 | 295 | 95 |
| Suspicious | 101 | 431 | 199 |
| True | 50 | 289 | 263 |

The largest single off-diagonal count is False predicted as Suspicious (295), followed closely by True predicted as Suspicious (289), then Suspicious predicted as True (199). These counts alone do not show why any individual prediction was made.

### Revised hybrid confusion matrix

| Actual \ Predicted | False | Suspicious | True |
|---|---:|---:|---:|
| False | 609 | 194 | 160 |
| Suspicious | 117 | 315 | 299 |
| True | 37 | 171 | 394 |

The largest off-diagonal count is Suspicious predicted as True (299), followed by False predicted as Suspicious (194). The hybrid predicts all classes, but these confusions show that the classifier remains imperfect.

### Supplementary Suspicious-class error flow (provisional)

The separately supplied summary reports the following results for the 731 actual Suspicious test examples. The leakage percentages are shares of actual Suspicious examples; the prediction-pollution values are reproduced as supplied.

| Model | Suspicious recall | Leaked to False | Leaked to True | False-prediction pollution | True-prediction pollution |
|---|---:|---:|---:|---:|---:|
| Statement-only GCN | 38.71% | 171 (23.4%) | 277 (37.9%) | 20.2% | 37.7% |
| Metadata-only GCN | 16.28% | 113 (15.5%) | 499 (68.3%) | **14.9%** | 39.7% |
| Two-view GCN | **55.27%** | **116 (15.9%)** | **211 (28.9%)** | 15.4% | 39.8% |
| Two-view no-graph MLP | 52.67% | 112 (15.3%) | 234 (32.0%) | 15.2% | **37.3%** |

In this summary, two-view GCN has the best Suspicious recall (55.27%) and the fewest total Suspicious-to-neighbor errors (327/731, 44.7%). The no-graph MLP is second on recall (52.67%) and total leakage (346/731, 47.3%). Metadata-only GCN has the lowest Suspicious recall (16.28%); its largest error flow is to True (499, 68.3% of actual Suspicious examples). Thus, metadata-only GCN's low reported False-prediction pollution does not mean it recognizes Suspicious claims well. The no-graph MLP has the lowest reported True-prediction pollution, while metadata-only GCN has the lowest reported False-prediction pollution; their trade-offs are distinct from Suspicious recall. The pollution-rate formula and denominator were not supplied, which limits further interpretation.

This table is provisional: its recalls and leakage counts conflict with the currently saved confusion matrices for these model names. For example, the saved no-graph MLP matrix implies 431/731 = 58.96% Suspicious recall, not 52.67%. The supplied summary also omits the denominator/formula for prediction pollution. Reconcile the evaluation split, checkpoints, and metric definitions before treating these numbers as results from the same run.

## 4. Revised hybrid training behavior

The revised hybrid's best validation macro-F1 is 0.5476 at epoch 23 of 30. Test diagnostics show mean gate weights of 0.4250 for text and 0.5750 for metadata; text and metadata branch macro-F1 are 0.5198 and 0.5315, respectively. These diagnostics show coverage across classes and nonzero use of both views, but do not identify their causal contribution. Matched runs are required to isolate the effects of the revised loss weights, auxiliary branch supervision, and longer training patience.

## 5. Interpretation of the ablations

In the latest supplied four-variant report, the two-view no-graph MLP has higher test macro-F1 than the two-view GCN (0.5316 vs. 0.5125), statement-only GCN (0.4892), and metadata-only GCN (0.4750). Two-view GCN has the highest validation macro-F1 (0.5301), only 0.0008 above the MLP. The revised hybrid's test macro-F1 of 0.5646 comes from a separate run and is not part of this comparison. These observations do not isolate the effect of graph learning, metadata, contrastive loss, auxiliary supervision, or gating. Matched repeated-seed comparisons are needed.

LIAR2 contains claim-level metadata, not retweet or user-interaction networks. The graph in this experiment connects claims through shared speaker, subject, or context values. Therefore, these results assess a claim-metadata relation graph and must not be interpreted as evidence about social-media propagation.

## 6. Relationship to MV-SupGCN and limits of comparison

The MV-SupGCN description supplied for this project is useful as an architectural reference: it motivates multiple feature/graph views and describes a different graph construction, fusion rule, and loss composition. The proposed LIAR2 implementation instead uses frozen transformer embeddings, a text MLP, a metadata co-occurrence GCN/MLP branch, and learned gating. It uses weighted cross-entropy plus sampled supervised contrastive loss; it does not implement a separate self-contrastive term.

No matched MV-SupGCN run on LIAR2 is present in the saved outputs. Consequently, this study cannot claim that the proposed pipeline outperforms MV-SupGCN, and the draft's estimated percentage gains are not empirical findings. A fair numerical comparison requires both implementations to use the same LIAR2 examples, three-class mapping, train/validation/test protocol, tuning budget, and metric definitions. If the published method is evaluated on different datasets or native label spaces, its paper-reported scores are not directly comparable to these LIAR2 scores.

## 7. Reporting limitations and recommended follow-up

1. **One seed only:** report repeated fixed-seed results as mean ± standard deviation and, where appropriate, paired confidence intervals.
2. **Different AUC coverage:** the six-class experiment exports probabilities and reports multiclass OVR AUC; the three-class run does not currently report probability-based AUC.
3. **Coarse labels:** a separate six-class experiment is now available; keep its findings distinct from the study-defined three-class task.
4. **Hybrid comparability:** the revised hybrid avoids the earlier class collapse, but its separate run and changed training setup require matched, repeated-seed ablations before claiming causal improvement.
5. **Graph interpretation:** describe the current graph as metadata-based claim co-occurrence, not social propagation. To evaluate propagation claims, a dataset with user/interactions/retweet topology is needed.
6. **Baseline matching:** implement or obtain a verified MV-SupGCN baseline and evaluate it under an identical LIAR2 protocol before making comparative superiority claims.

### Overall conclusion

The latest four-variant report selects the no-graph MLP on test macro-F1 (0.5316), while the two-view GCN narrowly leads on validation macro-F1 (0.5301). The revised three-class hybrid's 0.5646 test macro-F1 and six-class experiment are from separate runs and should not be combined into a matched ranking. On six classes, the hybrid's macro-F1 lead over the no-graph MLP is modest (0.2912 vs. 0.2786), and its OVR AUC is lower (0.6874 vs. 0.6984). These single-run findings support further investigation of class-level behavior and view integration; they do not support causal, generalization, or superiority claims.
