# 4. Results and Discussion

## 4.1 Evaluation context

This section reports the latest supplied LIAR2 three-class comparison alongside separately saved hybrid and six-class experiments. The three-class evaluation uses the official train, validation, and test splits: 18,369, 2,297, and 2,296 records, respectively (22,962 claims in total). The original six LIAR2 veracity labels were aggregated into three study-defined classes: **False** (pants-fire and false), **Suspicious** (barely-true and half-true), and **True** (mostly-true and true). The test-set support is 963 False, 731 Suspicious, and 602 True examples.

The results are single-run and descriptive. The latest supplied report updates four non-hybrid variants; the revised hybrid's available result comes from a separate run with per-view classification supervision, a reduced contrastive-loss weight, and longer validation patience, and is not included in that report. Checkpoints were selected using validation macro-F1, not test performance. Accuracy is the fraction of correct predictions; macro precision, recall, and F1 give each class equal weight; weighted F1 weights each class by its support.

## 4.2 LIAR2 class distribution

| Study class | Train | Validation | Test | Total | Share of dataset |
|---|---:|---:|---:|---:|---:|
| False | 7,709 | 964 | 963 | 9,636 | 41.96% |
| Suspicious | 5,849 | 732 | 731 | 7,312 | 31.84% |
| True | 4,811 | 601 | 602 | 6,014 | 26.19% |
| **Total** | **18,369** | **2,297** | **2,296** | **22,962** | **100.00%** |

False is the largest mapped class, while True is the smallest. The distribution is not extremely imbalanced, but a majority-class classifier still obtains 41.94% test accuracy by predicting False for every record. This baseline demonstrates why accuracy alone is inadequate: it yields zero recall and F1 for Suspicious and True, despite its apparently nontrivial accuracy. The three-class transformation also merges distinctions in the original labels; conclusions therefore apply to the study-defined task and do not replace six-class LIAR2 evaluation.

## 4.3 Overall model results

The latest supplied `model_performance_report.csv` provides an updated comparison for four component variants and the majority baseline. This is the current comparison for those four variants; the revised three-layer hybrid was not included in that report.

| Model variant | Best validation macro-F1 | Test accuracy | Test macro-precision | Test macro-recall | Test macro-F1 | Test weighted-F1 |
|---|---:|---:|---:|---:|---:|---:|
| Two-view no-graph MLP | 0.5293 | **0.5396** | **0.5460** | **0.5297** | **0.5316** | **0.5499** |
| Two-view GCN | **0.5301** | 0.5283 | 0.5314 | 0.5097 | 0.5125 | 0.5372 |
| Statement-only GCN | 0.4945 | 0.5013 | 0.4916 | 0.4916 | 0.4892 | 0.5056 |
| Metadata-only GCN | 0.4633 | 0.5131 | 0.5254 | 0.5186 | 0.4750 | 0.4942 |
| Majority-False baseline | — | 0.4194 | 0.1398 | 0.3333 | 0.1970 | 0.2479 |

The two-view GCN has the highest validation macro-F1 (0.5301), but the no-graph MLP has the strongest test results among these four trained variants: it leads test accuracy, macro-precision, macro-recall, macro-F1, and weighted-F1. The validation macro-F1 difference between the GCN and MLP is only 0.0008, while their test macro-F1 differs by 0.0190 in favor of the MLP. This is a useful validation/test ranking divergence, not evidence that one model generalizes better across repeated samples; the report supplies one run.

Against the majority baseline, the no-graph MLP improves test accuracy by 12.02 percentage points and macro-F1 by 33.46 points. Two-view GCN also exceeds metadata-only GCN on test accuracy (0.5283 vs. 0.5131) and macro-F1 (0.5125 vs. 0.4750). More generally, the component variants do not establish a causal graph effect without matched training conditions, repeated seeds, and uncertainty estimates.

The revised three-layer hybrid was evaluated in a separate run and is not part of this supplied report. Its prior result (test macro-F1 0.5646) should be reported separately and must not be ranked against these updated rows as if all models were trained under identical conditions.

## 4.4 Class-level performance

### 4.4.1 Per-class F1 across variants

The following per-class scores are from the previously saved ablation artifacts, not the latest overall-metrics report above. The new report contains no class-level metrics or confusion matrices, so these rows should be treated as earlier-run diagnostics and not as the per-class breakdown of the updated scores.

| Model variant | False F1 | Suspicious F1 | True F1 |
|---|---:|---:|---:|
| Statement-only GCN | 0.6400 | 0.4234 | 0.4280 |
| Metadata-only GCN | 0.6307 | 0.3199 | 0.4300 |
| Two-view GCN | **0.6885** | 0.2857 | **0.4547** |
| Two-view no-graph MLP | 0.6793 | **0.4937** | 0.4538 |
| Revised three-layer hybrid | **0.7057** | 0.4465 | **0.5416** |

The revised hybrid improves on the older variants' per-class False and True F1 values, while its Suspicious F1 (0.4465) remains below the no-graph MLP's 0.4937. This uneven profile is why per-class scores should accompany the aggregate macro-F1. The earlier two-view GCN produced the highest False F1 among the original ablations (0.6885), with a lower Suspicious F1 (0.2857).

The metadata-only GCN's False precision was 0.8587, but its False recall was only 0.4984. In other words, its False predictions were often correct, but it detected only about half of actual False examples. Its True recall was 0.6096, while its Suspicious recall was 0.2982. Reporting only its high False precision or True recall would obscure this uneven class behavior.

### 4.4.2 Detailed scores for the validation-selected model

These are class-wise results from the earlier saved two-view no-graph MLP run. The latest supplied aggregate report does not include refreshed class-level metrics, so treat this table as historical diagnostics rather than as the class breakdown of the current aggregate row.

| Class | Precision | Recall | F1 | Test support |
|---|---:|---:|---:|---:|
| False | 0.7982 | 0.6324 | 0.7057 | 963 |
| Suspicious | 0.4632 | 0.4309 | 0.4465 | 731 |
| True | 0.4619 | 0.6545 | 0.5416 | 602 |

False has the highest F1 (0.7057), while Suspicious has the lowest (0.4465). Suspicious recall is 0.4309, and True precision is 0.4619; both indicate substantial remaining ambiguity. The values describe this test run and do not identify the linguistic cause of errors.

## 4.5 Confusion-matrix analysis

The following matrix is from an earlier saved run of the two-view no-graph MLP, not the latest overall-metrics report. It uses actual classes as rows and predicted classes as columns.

| Actual class \ Predicted class | False | Suspicious | True | Actual total |
|---|---:|---:|---:|---:|
| False | 573 | 295 | 95 | 963 |
| Suspicious | 101 | 431 | 199 | 731 |
| True | 50 | 289 | 263 | 602 |
| **Predicted total** | **724** | **1,015** | **557** | **2,296** |

The model correctly classified 1,267 of 2,296 test examples (55.18%). The largest single off-diagonal cell is False predicted as Suspicious (295); True predicted as Suspicious is close behind (289). The model therefore uses the middle class for many examples from both ends of the mapped scale. This is consistent with imperfect separation around the coarse class boundaries, but the confusion matrix alone cannot establish that the grouping is the cause. The matrix does show that a large portion of the True support is not recognized as True: 289 are assigned Suspicious and 50 False.

The revised hybrid confusion matrix is non-degenerate:

| Actual class \ Predicted class | False | Suspicious | True | Actual total |
|---|---:|---:|---:|---:|
| False | 609 | 194 | 160 | 963 |
| Suspicious | 117 | 315 | 299 | 731 |
| True | 37 | 171 | 394 | 602 |
| **Predicted total** | **763** | **680** | **853** | **2,296** |

It correctly classifies 1,318 of 2,296 examples (57.40%). The largest off-diagonal count is Suspicious predicted as True (299), followed by False predicted as Suspicious (194). Unlike the earlier failed run, this model predicts all three labels; the class confusions remain substantial.

### Supplementary Suspicious-class error-flow summary

The following diagnostic summary was supplied separately and focuses on the 731 actual Suspicious test claims. “Leaked to False/True” counts are shown with their reported share of the Suspicious support; prediction-pollution rates are reproduced as supplied.

| Model | Suspicious recall | Suspicious → False | Suspicious → True | False-prediction pollution | True-prediction pollution |
|---|---:|---:|---:|---:|---:|
| Statement-only GCN | 38.71% | 171 (23.4%) | 277 (37.9%) | 20.2% | 37.7% |
| Metadata-only GCN | 16.28% | 113 (15.5%) | 499 (68.3%) | **14.9%** | 39.7% |
| Two-view GCN | **55.27%** | **116 (15.9%)** | **211 (28.9%)** | 15.4% | 39.8% |
| Two-view no-graph MLP | 52.67% | 112 (15.3%) | 234 (32.0%) | 15.2% | **37.3%** |

On this summary, the two-view GCN best preserves the Suspicious class: it has the highest recall and the fewest total Suspicious claims routed to either neighboring class (327 of 731, or 44.7%). The no-graph MLP is close, with 52.67% recall and 346 leaks (47.3%). The metadata-only GCN has the weakest Suspicious recall (16.28%); most of its Suspicious errors go to True (499, or 68.3% of all actual Suspicious claims), suggesting a strong directional error toward the upper class in this summary. The statement-only GCN also leaks more Suspicious claims to True than to False.

The pollution columns show a trade-off rather than a single winner: metadata-only GCN has the lowest reported False-prediction pollution (14.9%), while the no-graph MLP has the lowest True-prediction pollution (37.3%). These are distinct from Suspicious recall; the supplied summary does not specify the pollution metrics' exact denominator or formula, so interpret them only as the reported rates.

**Data consistency note:** these supplied Suspicious recalls and leakage counts do not match the saved per-class metrics and confusion-matrix CSVs for the same model names. For example, the saved no-graph MLP confusion matrix has Suspicious recall 431/731 (58.96%), rather than 52.67%. Treat this table as provisional and do not merge it into the main model ranking until its split, checkpoint, and pollution-rate definitions are reconciled with the exported artifacts.

## 4.6 Training behavior and interpretation of the hybrid result

The revised hybrid training history spans 30 epochs, with the validation macro-F1 checkpoint selected at epoch 23 (0.5476). At that epoch, validation predictions cover all three classes. Test diagnostics also show coverage across all labels; mean gate weights are 0.4250 for text and 0.5750 for metadata. The separate branch macro-F1 values are 0.5198 (text) and 0.5315 (metadata).

These diagnostics indicate that the revised model learned a discriminative output and uses both views, with more average weight on metadata. They do not prove the relative causal contribution of each branch. The revised training configuration uses per-view classification supervision, lower contrastive-loss weight, and longer patience; matched ablations are needed to isolate the effect of those changes.

## 4.7 Discussion in relation to the proposed architecture

The revised three-class hybrid combines frozen transformer claim embeddings, text and metadata pathways, a weighted relation GCN, per-view classification supervision, and learned view gating. Its previously saved three-class result is validation macro-F1 0.5476 and test macro-F1 0.5646, but the latest supplied four-variant report does not include that hybrid run. In that updated report, the no-graph MLP leads the four trained variants on test macro-F1 (0.5316), while the two-view GCN narrowly leads validation macro-F1 (0.5301). Because the runs and training configurations are not matched, neither the hybrid's prior score nor the new variants' ranking isolates the effect of graph use, gating, auxiliary supervision, or loss changes.

The observed gap cannot be attributed solely to the graph, to the loss, or to the fusion gate because the ablation variants are not a fully factorial design that changes one factor at a time while holding all other conditions constant. A follow-up should compare matched variants that differ in exactly one component—for example, text MLP with and without metadata features; metadata MLP with and without graph propagation; and fusion with fixed versus learned weights—using identical splits, optimizer schedules, checkpoint rules, and multiple seeds. This design would allow a more defensible estimate of each component's incremental contribution.

The graph also requires careful interpretation. LIAR2 provides claim-level metadata such as speaker, subject, and context, but no user interaction, retweet tree, or social propagation network. The graph used here links claims that share metadata values; it is a claim co-occurrence graph, not a social-media propagation graph. Conclusions should be restricted to the utility of these metadata relations for LIAR2 claim classification. Testing propagation-based hypotheses requires a dataset that actually includes propagation observations.

The supplied MV-SupGCN description is an architectural reference rather than a baseline result in this experiment. No matched MV-SupGCN implementation or LIAR2 run is included in the saved outputs. Differences in domain, label space, graph construction, loss, and evaluation protocol prevent a direct performance comparison with paper-reported scores from other datasets. Accordingly, neither superiority over MV-SupGCN nor the proposed +1.0%, +1.5%, or +1.2% gains is supported by the evidence currently available.

## 4.8 Limitations and reporting requirements

1. **Single-seed evidence:** the tables report one saved run. Repeat training with several predeclared seeds and report mean and standard deviation; use paired intervals or tests only when the experimental design supports them.
2. **Six-class evidence is preliminary:** the supplementary six-class experiment saves per-example probabilities and reports multiclass OVR ROC-AUC; those probabilities do not replace repeated-seed evaluation or a three-class AUC analysis.
3. **Three-class aggregation:** the supplementary experiment now retains the original six-class labels, but conclusions about the six-class task should remain separate from the study-defined three-class task.
4. **No matched MV-SupGCN result:** implement or obtain a verified baseline and evaluate it on the same LIAR2 examples, label mapping, splits, metric definitions, and tuning budget before making superiority claims.
5. **No social propagation data:** report the current graph as metadata-based claim co-occurrence. Do not describe the current experiment as modeling retweet/user propagation.
6. **Hybrid comparability:** the revised hybrid avoids the earlier class collapse, but its changed training setup and separate run require matched, repeated-seed ablations before claiming a causal improvement.

## 4.9 Overall conclusion

The latest four-variant three-class report selects the no-graph MLP by test macro-F1 (0.5316), while the two-view GCN has the highest validation macro-F1 (0.5301). The previously saved revised hybrid result (test macro-F1 0.5646) and supplementary six-class result are separate runs and should not be combined into a matched ranking; on six classes the hybrid has a modest test macro-F1 edge over the no-graph MLP but a lower OVR ROC-AUC. Together, these single-run results motivate further study of view integration, metadata relations, and class-level error patterns. They do not establish statistical significance, generalization, a causal graph contribution, social-propagation effectiveness, or superiority over MV-SupGCN.

## 4.10 Supplementary experiment on the original six labels

To check whether the three-class aggregation hides class-level behavior, a separate experiment evaluates the same model family on LIAR2's original labels: pants-fire, false, barely-true, half-true, mostly-true, and true. It uses the official splits and validation macro-F1 for checkpoint selection; its test set is used only for final reporting. The experiment runner, complete metrics, and CSV artifacts are documented in [the six-class analysis report](six_class/liar2_six_class_analysis.md).

| Model variant | Best validation macro-F1 | Test accuracy | Test macro-F1 | Test weighted-F1 | Test macro OVR AUC |
|---|---:|---:|---:|---:|---:|
| Revised three-layer hybrid | **0.2817** | **0.3062** | **0.2912** | 0.3110 | 0.6874 |
| Two-view no-graph MLP | 0.2800 | 0.2875 | 0.2786 | 0.2693 | **0.6984** |
| Two-view GCN | 0.1902 | 0.2334 | 0.1910 | 0.1693 | 0.6729 |
| Metadata-only GCN | 0.1898 | 0.2417 | 0.1858 | 0.2127 | 0.6547 |
| Statement-only GCN | 0.1241 | 0.2875 | 0.1231 | 0.1747 | 0.6002 |
| Majority-False baseline | — | 0.2875 | 0.0744 | 0.1284 | 0.5000 |

The hybrid's test macro-F1 exceeds the no-graph MLP by 0.0126, and accuracy by 0.0187, but its macro OVR AUC is 0.0110 lower. Its mean gate assigns 0.9386 to metadata and 0.0614 to text; the metadata branch macro-F1 is 0.2651 versus 0.1696 for text. This metadata-heavy gate is an important diagnostic and cautions against describing the result as balanced multimodal fusion. Per-class F1 is highest for false (0.4524) and pants-fire (0.3843), while half-true is lowest (0.1491). These scores reveal uneven discrimination among the six labels.

The contribution is methodological and empirical rather than a claim of state-of-the-art performance: the analysis retains LIAR2's six labels, compares graph and non-graph variants on fixed official splits, reports per-class metrics and probability-based OVR AUC, and exposes gate and branch behavior. The hybrid has only a small macro-F1 advantage over the no-graph MLP, not the best AUC, and all results are single-seed. Repeated seeds, matched component ablations, and more balanced fusion diagnostics are needed before attributing the difference to the hybrid architecture.
