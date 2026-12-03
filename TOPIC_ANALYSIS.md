# LIAR2 Topic Analysis

Open the [Colab notebook](https://colab.research.google.com/github/damyd2/DetoxSocMed-MD/blob/main/LIAR2_Colab_Analysis.ipynb) to run the visual analysis and inspect all labeled statements.

## Dataset and labels

The notebook uses the official LIAR2 partitions: 18,369 training, 2,297 validation, and 2,296 test claims (22,962 total). It preserves the six original veracity labels and also maps them to **False**, **Suspicious**, and **True**:

| Original six-class labels | Mapped three-class label |
| --- | --- |
| pants-fire, false | False |
| barely-true, half-true | Suspicious |
| mostly-true, true | True |

## Topic grouping

Economics, Health, and Politics groups are assigned from existing semicolon-separated LIAR2 subject tags. A claim can belong to multiple groups. Claims without a matching subject tag remain in **Other**; topic membership counts therefore overlap and should not be summed as unique records.

The notebook includes topic counts by official split, original six-class and mapped three-class stacked distributions, frequent statement terms after stopword removal, contextual-field availability, and a searchable/downloadable table of all statements.

The semantic feature is the statement text. Contextual feature text combines available subject, speaker, speaker description, state/party information, context, and justification. Term frequencies are descriptive summaries, not model explanations or predictions.

## Reproduce locally

With the three split files under `data/raw`, run:

```bash
python scripts/analyze_liar2_topics.py
```

The script writes all labeled claims to `data/processed/liar2_topic_labeled_claims.csv` and aggregate CSV tables to `results/topic_analysis/`.
