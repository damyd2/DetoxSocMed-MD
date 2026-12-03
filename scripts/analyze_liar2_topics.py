from collections import Counter
from pathlib import Path
import re

import pandas as pd


ROOT = Path(__file__).resolve().parents[1]
RAW_DIR = ROOT / "data" / "raw"
PROCESSED_DIR = ROOT / "data" / "processed"
OUTPUT_DIR = ROOT / "results" / "topic_analysis"
SPLITS = {
    "train": "train.csv",
    "validation": "validation.csv",
    "test": "test.csv",
}
LABEL_NAMES = {
    0: "pants-fire",
    1: "false",
    2: "barely-true",
    3: "half-true",
    4: "mostly-true",
    5: "true",
}
THREE_CLASS_MAP = {
    0: (0, "False"),
    1: (0, "False"),
    2: (1, "Suspicious"),
    3: (1, "Suspicious"),
    4: (2, "True"),
    5: (2, "True"),
}
TOPIC_TERMS = {
    "Economics": (
        "economy", "economic", "tax", "taxes", "jobs", "job", "workers",
        "worker", "income", "poverty", "budget", "federal budget", "state budget",
        "business", "businesses", "finance", "financial", "spending", "deficit",
        "debt", "unemployment", "trade", "wages", "housing", "minimum wage",
        "social security", "banking", "cost of living", "campaign finance",
    ),
    "Health": (
        "health", "health care", "healthcare", "public health", "medical",
        "medicare", "medicaid", "coronavirus", "covid", "vaccine", "vaccines",
        "abortion", "prescription", "drug", "drugs", "disease", "hospital",
        "insurance", "opioid", "mental health",
    ),
    "Politics": (
        "election", "elections", "candidate", "candidate biography", "campaign",
        "congress", "government", "president", "political", "politics", "vote",
        "voting", "foreign policy", "immigration", "senate", "house", "republican",
        "democrat", "party", "military", "gun", "guns", "gun control", "legal issues",
        "court", "courts", "supreme court", "police", "terrorism", "states",
        "policy", "leadership", "voting record", "government regulation",
    ),
}
TOPIC_ORDER = ["Economics", "Health", "Politics", "Other"]
STOP_WORDS = {
    "about", "above", "after", "again", "against", "all", "also", "am", "among",
    "and", "any", "are", "around", "because", "been", "before", "being", "below",
    "between", "both", "but", "can", "could", "did", "do", "does", "doing", "during",
    "each", "few", "for", "from", "further", "had", "has", "have", "having", "her",
    "here", "hers", "him", "his", "how", "into", "its", "itself", "just", "may", "might",
    "more", "most", "must", "not", "off", "once", "only", "other", "our", "out", "over",
    "own", "same", "said", "says", "should", "since", "some", "such", "than", "that",
    "the", "their", "them", "then", "there", "these", "they", "this", "those", "through",
    "too", "under", "until", "very", "was", "were", "what", "when", "where", "which",
    "while", "who", "whom", "why", "will", "with", "would", "you", "your", "yourself",
    "every", "many", "make", "made", "saying", "claim", "claims", "according", "people",
    "states", "state", "year", "years", "percent", "percentage", "percentages", "thing",
    "things", "one", "two", "three", "four", "five", "first", "last", "new", "now",
    "like", "well", "way", "time", "times", "much", "get", "got", "going", "know", "think",
}


def normalize_six_class_labels(labels: pd.Series) -> pd.Series:
    numeric = pd.to_numeric(labels, errors="coerce")
    if numeric.notna().all():
        normalized = numeric.astype(int)
    else:
        label_aliases = {
            "pants-fire": 0,
            "pants-on-fire": 0,
            "pants-on-fire!": 0,
            **{name: index for index, name in LABEL_NAMES.items()},
        }
        names = (
            labels.astype("string")
            .str.strip()
            .str.lower()
            .str.replace("_", "-", regex=False)
        )
        normalized = names.map(label_aliases)
    if normalized.isna().any() or not normalized.isin(LABEL_NAMES).all():
        bad = labels[normalized.isna() | ~normalized.isin(LABEL_NAMES)].unique().tolist()
        raise ValueError(f"Unrecognized LIAR2 labels: {bad}")
    return normalized.astype(int)


def classify_subjects(subject_value: object) -> tuple[list[str], list[str]]:
    tags = [
        tag.strip().lower()
        for tag in str(subject_value or "").split(";")
        if tag.strip() and tag.strip().lower() not in {"nan", "none"}
    ]
    topics = [
        topic
        for topic, phrases in TOPIC_TERMS.items()
        if any(
            tag == phrase or phrase in tag
            for tag in tags
            for phrase in phrases
        )
    ]
    return (topics or ["Other"], tags)


def build_context_text(row: pd.Series, context_columns: list[str]) -> str:
    values = []
    for column in context_columns:
        value = row.get(column)
        if pd.notna(value) and str(value).strip():
            values.append(f"{column.replace('_', ' ')}: {str(value).strip()}")
    return " | ".join(values)


def main() -> None:
    frames = []
    for split, filename in SPLITS.items():
        path = RAW_DIR / filename
        if not path.is_file():
            raise FileNotFoundError(f"Missing official LIAR2 split: {path}")
        frame = pd.read_csv(path)
        frame.columns = frame.columns.str.strip().str.lower()
        frame["split"] = split
        frames.append(frame)

    claims = pd.concat(frames, ignore_index=True)
    required = {"id", "label", "statement", "subject", "split"}
    missing = required.difference(claims.columns)
    if missing:
        raise ValueError(f"LIAR2 data is missing columns: {sorted(missing)}")

    claims["label_6"] = normalize_six_class_labels(claims["label"])
    claims["label_6_name"] = claims["label_6"].map(LABEL_NAMES)
    claims["label_3"] = claims["label_6"].map(
        {label: mapping[0] for label, mapping in THREE_CLASS_MAP.items()}
    )
    claims["label_3_name"] = claims["label_6"].map(
        {label: mapping[1] for label, mapping in THREE_CLASS_MAP.items()}
    )

    classified = claims["subject"].apply(classify_subjects)
    claims["topic_groups"] = classified.map(lambda item: "; ".join(item[0]))
    claims["subject_tags"] = classified.map(lambda item: "; ".join(item[1]))
    claims["semantic_feature_text"] = claims["statement"].fillna("").astype(str).str.strip()
    context_columns = [
        column for column in [
            "subject", "speaker", "speaker_description", "job_title",
            "speaker_job_title", "state_info", "party_affiliation", "party",
            "context", "justification",
        ] if column in claims.columns
    ]
    claims["contextual_feature_text"] = claims.apply(
        build_context_text,
        axis=1,
        context_columns=context_columns,
    )

    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    labeled_path = PROCESSED_DIR / "liar2_topic_labeled_claims.csv"
    claims.to_csv(labeled_path, index=False)

    topic_rows = []
    for _, row in claims.iterrows():
        for topic in row["topic_groups"].split("; "):
            topic_rows.append({"topic": topic, **row.to_dict()})
    topic_claims = pd.DataFrame(topic_rows)

    split_summary = (
        topic_claims.groupby(["topic", "split"], observed=True)
        .size()
        .unstack(fill_value=0)
        .reindex(index=TOPIC_ORDER, columns=list(SPLITS), fill_value=0)
    )
    topic_summary = split_summary.copy()
    topic_summary.insert(0, "unique_claims", topic_summary.sum(axis=1))
    topic_summary["share_of_all_claims_pct"] = (
        topic_summary["unique_claims"] / len(claims) * 100
    ).round(2)
    topic_summary["topic_membership_note"] = "Topics may overlap when subject tags span domains."
    topic_summary.to_csv(OUTPUT_DIR / "topic_summary.csv", index_label="topic")

    six_distribution = (
        topic_claims.groupby(["topic", "split", "label_6_name"], observed=True)
        .size()
        .rename("claims")
        .reset_index()
    )
    six_distribution["label_6_name"] = pd.Categorical(
        six_distribution["label_6_name"],
        categories=[LABEL_NAMES[i] for i in LABEL_NAMES],
        ordered=True,
    )
    six_distribution.sort_values(["topic", "split", "label_6_name"]).to_csv(
        OUTPUT_DIR / "topic_six_class_distribution.csv", index=False
    )

    three_distribution = (
        topic_claims.groupby(["topic", "split", "label_3_name"], observed=True)
        .size()
        .rename("claims")
        .reset_index()
    )
    three_distribution["label_3_name"] = pd.Categorical(
        three_distribution["label_3_name"],
        categories=["False", "Suspicious", "True"],
        ordered=True,
    )
    three_distribution.sort_values(["topic", "split", "label_3_name"]).to_csv(
        OUTPUT_DIR / "topic_three_class_distribution.csv", index=False
    )

    subject_rows = []
    for _, row in claims.iterrows():
        topics = row["topic_groups"].split("; ")
        tags = [tag.strip() for tag in row["subject_tags"].split(";") if tag.strip()]
        for topic in topics:
            for tag in tags:
                subject_rows.append({"topic": topic, "subject_tag": tag})
    subject_summary = (
        pd.DataFrame(subject_rows)
        .value_counts(["topic", "subject_tag"])
        .rename("claims")
        .reset_index()
        .sort_values(["topic", "claims", "subject_tag"], ascending=[True, False, True])
    )
    subject_summary.to_csv(OUTPUT_DIR / "topic_subject_tags.csv", index=False)

    stop_words = STOP_WORDS | set(LABEL_NAMES.values())
    term_rows = []
    for topic in TOPIC_ORDER:
        texts = topic_claims.loc[
            topic_claims["topic"] == topic, "semantic_feature_text"
        ]
        frequencies = Counter(
            token
            for text in texts
            for token in re.findall(r"[a-z]{3,}(?:['-][a-z]{2,})*", text.lower())
            if token not in stop_words
        )
        term_rows.extend(
            {"topic": topic, "term": term, "statement_frequency": count}
            for term, count in frequencies.most_common(30)
        )
    pd.DataFrame(term_rows).to_csv(OUTPUT_DIR / "topic_semantic_terms.csv", index=False)

    context_rows = []
    for topic in TOPIC_ORDER:
        subset = topic_claims.loc[topic_claims["topic"] == topic]
        for column in context_columns:
            present = subset[column].notna() & subset[column].astype(str).str.strip().ne("")
            context_rows.append({
                "topic": topic,
                "contextual_field": column,
                "claims_with_value": int(present.sum()),
                "claims_missing_value": int((~present).sum()),
                "availability_pct": round(float(present.mean() * 100), 2) if len(subset) else 0,
            })
    pd.DataFrame(context_rows).to_csv(OUTPUT_DIR / "topic_context_features.csv", index=False)

    print(f"Labeled records: {len(claims):,}; source splits: {len(SPLITS)}")
    print(f"Six-class labels: {claims['label_6_name'].nunique()}; mapped labels: {claims['label_3_name'].nunique()}")
    print("Topic summary (multi-topic assignments can overlap):")
    print(topic_summary.to_string())
    print(f"\nFull labeled statements: {labeled_path}")
    print(f"Topic tables and visual data: {OUTPUT_DIR}")


if __name__ == "__main__":
    main()