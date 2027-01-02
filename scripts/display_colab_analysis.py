from pathlib import Path
import pandas as pd

from IPython.display import (
    display,
    Image,
    Markdown
)

PROJECT_NAME = "DetoxSocMed-MD"

ROOT = Path(__file__).resolve().parents[1]

RESULTS = ROOT / "results"

TABLES = RESULTS / "tables"
FIGURES = RESULTS / "figures"
DISCUSSION = RESULTS / "discussion"

display(Markdown(
    "# DetoxSocMed-MD"
))

display(Markdown(
    "## LIAR2 Research Analysis"
))

analyses = {
    "dataset_distribution.csv":
        "Dataset Distribution",

    "class_distribution.csv":
        "Three-Class Distribution",

    "balancing_contribution.csv":
        "Class Balancing Distribution",

    "balancing_summary.csv":
        "Class Imbalance Ratio",

    "class_weights.csv":
        "Training Class Weights",

    "representation_contribution.csv":
        "Semantic and Contextual Contribution",

    "graph_contribution.csv":
        "Relational Representation Contribution",

    "comparative_results.csv":
        "Comparative Model Performance",

    "statistical_results.csv":
        "Statistical Performance Analysis",

    "ablation_results.csv":
        "Ablation Analysis",

    "class_level_results.csv":
        "Class-Level Classification Performance",

    "performance_improvement.csv":
        "Percentage Performance Improvement",

    "multiple_dataset_results.csv":
        "Multiple-Dataset Evaluation"
}

for filename, title in analyses.items():

    display(Markdown(f"### {title}"))

    path = TABLES / filename

    if path.is_file():

        df = pd.read_csv(path)

        display(df.round(4))

    else:

        print(
            f"Analysis not generated: {filename}"
        )

display(Markdown(
    "## Research Figures"
))

for path in sorted(FIGURES.glob("*.png")):

    title = path.stem.replace("_", " ").title()

    display(Markdown(f"### {title}"))

    display(Image(
        filename=str(path),
        width=900
    ))

display(Markdown(
    "## Results and Discussion"
))

discussion = (
    DISCUSSION / "results_and_discussion.md"
)

if discussion.is_file():

    display(Markdown(
        discussion.read_text(encoding="utf-8")
    ))

else:

    print(
        "Results and discussion not generated."
    )

print("\nAnalysis display completed.")

