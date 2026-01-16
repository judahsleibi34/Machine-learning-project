import pandas as pd
from difflib import SequenceMatcher

from arabic_converter import DynamicArabiziConverter
from arabizi_converter import ArabiziConverter


def similarity(a: str, b: str) -> float:
    return SequenceMatcher(None, a.lower().strip(), b.lower().strip()).ratio()


def evaluate_arabic_to_arabizi(
    csv_path: str = "miss_translated_arabic_arabizi_cleaned_dataset.csv",
    arabic_col: str = "arabic_new",
    arabizi_col: str = "arabizi_new",
    max_rows: int | None = None,
):
    print("=" * 70)
    print("EVALUATING ARABIC → ARABIZI (DynamicArabiziConverter)")
    print("=" * 70)

    df = pd.read_csv(csv_path)

    if max_rows is not None:
        df = df.head(max_rows)

    df = df[[arabic_col, arabizi_col]].dropna()
    df = df[
        (df[arabic_col].astype(str).str.strip() != "")
        & (df[arabizi_col].astype(str).str.strip() != "")
    ]

    print(f"Rows used: {len(df):,}")

    converter = DynamicArabiziConverter(
        dialect="egyptian",
        vowel_mode="smart",
        al_style="assimilated",
        use_numbers=True,
        learning_mode=True,
    )

    for _, row in df.iterrows():
        converter.convert(str(row[arabic_col]), expected=str(row[arabizi_col]))

    converter.print_accuracy_report()
    converter.show_sample_comparisons(num_samples=15)

    report = converter.get_accuracy_report()
    return {
        "total": report["total_conversions"],
        "exact": report["exact_matches"],
        "partial": report["partial_matches"],
        "mismatches": report["mismatches"],
        "exact_acc": report["exact_accuracy"],
        "combined_acc": report["combined_accuracy"],
    }


def evaluate_arabizi_to_arabic(
    csv_path: str = "miss_translated_arabic_arabizi_cleaned_dataset.csv",
    arabic_col: str = "arabic_new",
    arabizi_col: str = "arabizi_new",
    max_rows: int | None = None,
    exact_threshold: float = 0.95,
    partial_threshold: float = 0.70,
):
    print("=" * 70)
    print("EVALUATING ARABIZI → ARABIC (ArabiziConverter)")
    print("=" * 70)

    df = pd.read_csv(csv_path)

    if max_rows is not None:
        df = df.head(max_rows)

    df = df[[arabic_col, arabizi_col]].dropna()
    df = df[
        (df[arabic_col].astype(str).str.strip() != "")
        & (df[arabizi_col].astype(str).str.strip() != "")
    ]

    print(f"Rows used: {len(df):,}")

    converter = ArabiziConverter(dialect="levantine")

    total = 0
    exact = 0
    partial = 0
    mismatches = 0
    history = []

    for _, row in df.iterrows():
        gold_ar = str(row[arabic_col]).strip()
        inp_az = str(row[arabizi_col]).strip()

        pred_ar = converter.arabizi_to_arabic(inp_az).strip()
        sim = similarity(pred_ar, gold_ar)
        total += 1

        if sim >= exact_threshold:
            exact += 1
            match_type = "exact"
        elif sim >= partial_threshold:
            partial += 1
            match_type = "partial"
        else:
            mismatches += 1
            match_type = "mismatch"

        if len(history) < 50:
            history.append(
                {
                    "arabizi": inp_az,
                    "gold_arabic": gold_ar,
                    "pred_arabic": pred_ar,
                    "similarity": sim,
                    "match_type": match_type,
                }
            )

    if total == 0:
        print("No rows to evaluate.")
        return {
            "total": 0,
            "exact": 0,
            "partial": 0,
            "mismatches": 0,
            "exact_acc": 0.0,
            "combined_acc": 0.0,
        }

    exact_acc = exact / total * 100
    combined_acc = (exact + partial) / total * 100

    print("\n" + "-" * 70)
    print(f"Total Conversions: {total}")
    print(f"Exact Matches: {exact}")
    print(f"Partial Matches: {partial}")
    print(f"Mismatches: {mismatches}")
    print("-" * 70)
    print(f"Exact Match Accuracy: {exact_acc:.2f}%")
    print(f"Combined Accuracy (Exact + Partial): {combined_acc:.2f}%")
    print("-" * 70)

    print("\nSAMPLE COMPARISONS")
    print("-" * 70)
    for i, h in enumerate(history[:15], 1):
        print(f"\n{i}. Arabizi: {h['arabizi']}")
        print(f"   Gold Arabic: {h['gold_arabic']}")
        print(f"   Pred Arabic: {h['pred_arabic']}")
        print(f"   Similarity: {h['similarity']:.2%} ({h['match_type']})")
    print("=" * 70)

    return {
        "total": total,
        "exact": exact,
        "partial": partial,
        "mismatches": mismatches,
        "exact_acc": round(exact_acc, 2),
        "combined_acc": round(combined_acc, 2),
    }


if __name__ == "__main__":
    ar2az_stats = evaluate_arabic_to_arabizi(
        csv_path="AUTO_FIXED_arabic_arabizi_dataset.csv",
        arabic_col="arabic_new",
        arabizi_col="arabizi_new",
        max_rows=None,
    )

    az2ar_stats = evaluate_arabizi_to_arabic(
        csv_path="AUTO_FIXED_arabic_arabizi_dataset.csv",
        arabic_col="arabic_new",
        arabizi_col="arabizi_new",
        max_rows=None,
    )

    print("\n" + "==" * 70)
    print("GLOBAL SUMMARY")
    print("==" * 70)
    print(
        f"Arabic → Arabizi: exact={ar2az_stats['exact_acc']:.2f}%  "
        f"combined={ar2az_stats['combined_acc']:.2f}%"
    )
    print(
        f"Arabizi → Arabic: exact={az2ar_stats['exact_acc']:.2f}%  "
        f"combined={az2ar_stats['combined_acc']:.2f}%"
    )

    overall_exact = (ar2az_stats["exact_acc"] + az2ar_stats["exact_acc"]) / 2
    overall_combined = (ar2az_stats["combined_acc"] + az2ar_stats["combined_acc"]) / 2

    print("-" * 70)
    print(f"Overall Exact Accuracy (avg of both directions): {overall_exact:.2f}%")
    print(
        f"Overall Combined Accuracy (Exact + Partial, avg of both): {overall_combined:.2f}%"
    )
    print("==" * 70)

