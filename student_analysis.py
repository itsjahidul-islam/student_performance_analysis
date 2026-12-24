import argparse

import matplotlib
import numpy as np
import pandas as pd

matplotlib.use("Agg")
import matplotlib.pyplot as plt

SUBJECTS = ["math", "science", "english"]


def make_data(path, n=150, seed=11):
    rng = np.random.default_rng(seed)
    hours = rng.uniform(0.5, 8, n).round(1)
    attend = rng.integers(55, 100, n)
    tutor = rng.choice(["yes", "no"], n, p=[0.3, 0.7])
    base = 25 + hours * 6 + attend * 0.25 + (tutor == "yes") * 5
    df = pd.DataFrame(
        {
            "student_id": [f"S{i:03d}" for i in range(1, n + 1)],
            "gender": rng.choice(["F", "M"], n),
            "study_hours": hours,
            "attendance": attend,
            "tutoring": tutor,
        }
    )
    for sub in SUBJECTS:
        df[sub] = (base + rng.normal(0, 8, n)).clip(5, 100).round(0)
    df.loc[[4, 40, 77], "attendance"] = np.nan  # 3 missing attendance
    df.loc[12, "math"] = 105  # impossible score
    df.to_csv(path, index=False)
    return len(df)


def grade(avg):
    bins = [0, 50, 60, 70, 80, 101]
    return pd.cut(avg, bins, labels=["F", "D", "C", "B", "A"], right=False)


def load_clean(path):
    df = pd.read_csv(path)
    bad = (df[SUBJECTS] > 100).sum().sum()
    df[SUBJECTS] = df[SUBJECTS].where(df[SUBJECTS] <= 100)
    missing = int(df["attendance"].isna().sum())
    df["attendance"] = df["attendance"].fillna(df["attendance"].median())
    df["average"] = df[SUBJECTS].mean(axis=1).round(1)
    df["grade"] = grade(df["average"])
    return df, int(bad), missing


def at_risk(df):
    return df[(df["average"] < 50) | (df["attendance"] < 70)]


def make_charts(df, folder="."):
    counts = df["grade"].value_counts().reindex(["A", "B", "C", "D", "F"])
    counts.plot(kind="bar", color="#2563eb", title="Students per grade")
    plt.ylabel("students")
    plt.tight_layout()
    plt.savefig(f"{folder}/grades.png", dpi=120)
    plt.close()

    plt.scatter(
        df["study_hours"], df["average"], alpha=0.6, color="#22c597"
    )
    slope, icpt = np.polyfit(df["study_hours"], df["average"], 1)
    xs = np.array([df["study_hours"].min(), df["study_hours"].max()])
    plt.plot(xs, slope * xs + icpt, color="#f77f45")
    plt.xlabel("study hours per day")
    plt.ylabel("average score")
    plt.title("More study, higher score?")
    plt.tight_layout()
    plt.savefig(f"{folder}/hours.png", dpi=120)
    plt.close()
    return slope


def main(argv=None):
    p = argparse.ArgumentParser(description="Student performance analysis")
    p.add_argument("csv")
    p.add_argument("--out", default="at_risk.csv")
    a = p.parse_args(argv)
    df, bad, missing = load_clean(a.csv)
    risk = at_risk(df)
    risk.to_csv(a.out, index=False)
    print(
        f"students: {len(df)} | fixed: {bad} bad score, {missing} missing"
    )
    print(f"class average: {df['average'].mean():.1f}")
    print(f"at risk: {len(risk)} students -> saved to {a.out}")


if __name__ == "__main__":
    main()
