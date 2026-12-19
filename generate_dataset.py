"""
generate_dataset.py
-------------------
Creates the synthetic dataset used by the GPA predictor project (AI-211, Fall 2026).

The dataset describes students of the 3rd semester (nine courses, 18 credit hours).
It is NOT real student data. It is generated from the simple model described in DATASET.md. Grades are relative: they depend on
how far a student's marks are from the class average of the course.

Usage
-----
    python generate_dataset.py                       # 500 students, seed 42 -> data/students_synthetic.csv
    python generate_dataset.py --n 1000 --seed 7 --out data/other.csv
"""

import argparse
import os

import numpy as np
import pandas as pd

SEED = 42

# (course code, title, credit hours) for the 3rd semester
SUBJECTS = [
    ("CS221",  "Digital Logic Design", 2),
    ("CS221L", "Digital Logic Design Lab", 1),
    ("CS213",  "Information & Communication Technologies", 2),
    ("CS214",  "Data Structures & Algorithms", 3),
    ("CS214L", "Data Structures & Algorithms Lab", 1),
    ("CS215",  "Discrete Mathematics", 2),
    ("ES205",  "Advanced Linear Algebra", 3),
    ("AI211",  "Artificial Intelligence & Machine Learning", 3),
    ("AI211L", "Artificial Intelligence & Machine Learning Lab", 1),
]
CODES = [s[0] for s in SUBJECTS]
CREDITS = {s[0]: s[2] for s in SUBJECTS}

# Relative grading: the grade depends on how far a student's total marks are from the class average
# of that course (difference = total marks - class average). Each pair is (smallest difference, grade).
# A student exactly at the class average gets B-; every step of 5 marks moves one grade up or down.
RELATIVE_CUTOFFS = [(19, "A"), (14, "A-"), (9, "B+"), (4, "B"), (-4, "B-"),
                    (-9, "C+"), (-14, "C"), (-19, "C-"), (-24, "D+"), (-29, "D")]   # below -29 is F

# Grade -> grade points on the 4.0 scale.
GRADE_POINTS = {"A": 4.00, "A-": 3.67, "B+": 3.33, "B": 3.00, "B-": 2.67,
                "C+": 2.33, "C": 2.00, "C-": 1.67, "D+": 1.33, "D": 1.00, "F": 0.00}

# Small shift in how high the marks are for each course (labs are usually scored higher,
# Discrete Mathematics lower). Added to the student's ability before noise is applied.
SUBJECT_EFFECT = {"CS221": -1, "CS221L": 5, "CS213": 3, "CS214": -2, "CS214L": 5,
                  "CS215": -4, "ES205": -3, "AI211": 0, "AI211L": 5}


def grade_from_difference(diff):
    """Return the letter grade for the difference (total marks - class average) using RELATIVE_CUTOFFS."""
    for cutoff, grade in RELATIVE_CUTOFFS:
        if diff >= cutoff:
            return grade
    return "F"


def make_synthetic(n=500, seed=SEED, batch_size=50):
    """Generate n synthetic students (in batches of batch_size) and return them as a DataFrame.

    Students are generated batch by batch, because a class average only makes sense for a group
    of students who took the same course together. For every batch:
      1. Each course gets a small batch-level shift (some classes score higher than others).
      2. For every student, draw an overall ability from a normal distribution (mean 71, sd 10).
      3. For every course, base level = ability + course effect + batch shift + small noise.
         Pre-finals and final-exam percentages are the base level plus separate noise (the final
         exam is noisier), clipped to 0-100.
      4. Pre-finals marks = 60% of the pre-finals percentage (out of 60). Final-exam marks = 40% of
         the final percentage (out of 40). Total = pre-finals + final, rounded to 1 decimal.
      5. The class average of each course is the mean of the batch's marks (one for pre-finals
         marks, one for total marks), rounded to 1 decimal.
      6. The grade is read from (total marks - class average) with grade_from_difference().
    Rows are shuffled at the end. Columns per course code C:
    C_pre, C_pre_avg, C_total, C_avg, C_credits, C_grade.
    """
    rng = np.random.default_rng(seed)
    n_batches = n // batch_size
    rows = []
    for _ in range(n_batches):
        shift = {code: rng.normal(0, 5) for code in CODES}
        batch = []
        for _ in range(batch_size):
            ability = rng.normal(71, 10)
            marks = {}
            for code, _title, _credits in SUBJECTS:
                base = ability + SUBJECT_EFFECT[code] + shift[code] + rng.normal(0, 6)
                pre_pct = float(np.clip(base + rng.normal(0, 5), 0, 100))
                final_pct = float(np.clip(base + rng.normal(0, 8), 0, 100))
                pre = 0.6 * pre_pct
                final = 0.4 * final_pct
                marks[code] = (round(pre, 1), round(pre + final, 1))
            batch.append(marks)
        avg_pre = {c: round(float(np.mean([m[c][0] for m in batch])), 1) for c in CODES}
        avg_total = {c: round(float(np.mean([m[c][1] for m in batch])), 1) for c in CODES}
        for marks in batch:
            row = {}
            for code, _title, credits in SUBJECTS:
                pre, total = marks[code]
                row[f"{code}_pre"] = pre
                row[f"{code}_pre_avg"] = avg_pre[code]
                row[f"{code}_total"] = total
                row[f"{code}_avg"] = avg_total[code]
                row[f"{code}_credits"] = credits
                row[f"{code}_grade"] = grade_from_difference(round(total - avg_total[code], 1))
            rows.append(row)
    frame = pd.DataFrame(rows)
    return frame.sample(frac=1, random_state=seed).reset_index(drop=True)


def compute_gpa(frame):
    """Credit-weighted GPA: sum(grade points x credit hours) / sum(credit hours)."""
    numerator = np.zeros(len(frame))
    denominator = np.zeros(len(frame))
    for code in CODES:
        points = frame[f"{code}_grade"].map(GRADE_POINTS).to_numpy()
        credits = frame[f"{code}_credits"].to_numpy()
        numerator += points * credits
        denominator += credits
    return numerator / denominator


def sanity_check(frame):
    """Print simple checks that the data behaves as intended."""
    gpa = compute_gpa(frame)
    mean_total = frame[[f"{c}_total" for c in CODES]].mean(axis=1)
    print(f"Rows: {len(frame)}, courses: {len(CODES)}, credit hours: {sum(CREDITS.values())}")
    print(f"GPA: mean {gpa.mean():.2f}, sd {gpa.std():.2f}, min {gpa.min():.2f}, max {gpa.max():.2f}")
    print(f"Correlation (mean total marks, GPA): {np.corrcoef(mean_total, gpa)[0, 1]:.3f}")
    # Within one class (same class average) a higher mark must never give a lower grade.
    ok = True
    diffs, points = [], []
    for code in CODES:
        pts = frame[f"{code}_grade"].map(GRADE_POINTS)
        for _, group in frame.assign(pts=pts).groupby(f"{code}_avg"):
            ordered = group.sort_values(f"{code}_total")["pts"].to_numpy()
            ok &= bool((np.diff(ordered) >= 0).all())
        diffs.append((frame[f"{code}_total"] - frame[f"{code}_avg"]).round(1))
        points.append(pts)
    diffs = pd.concat(diffs); points = pd.concat(points)
    print("Within a class, grades never decrease as marks increase:", ok)
    print(f"Share of grades equal to B- when a student is within 1 mark of the class average: "
          f"{(points[diffs.abs() <= 1] == GRADE_POINTS['B-']).mean():.2f}")
    print(f"Mean grade points when exactly at/near the class average (|difference| <= 1): "
          f"{points[diffs.abs() <= 1].mean():.2f}")
    print(f"Correlation (marks - class average, grade points): {np.corrcoef(diffs, points)[0, 1]:.3f}")
    groups = pd.qcut(mean_total, 5, labels=["lowest", "low", "middle", "high", "highest"])
    print("Mean GPA by average-marks group:")
    print(pd.Series(gpa).groupby(groups, observed=True).mean().round(2).to_string())


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Generate the synthetic GPA dataset.")
    parser.add_argument("--n", type=int, default=500, help="number of students")
    parser.add_argument("--seed", type=int, default=SEED, help="random seed")
    parser.add_argument("--out", default="data/students_synthetic.csv", help="output CSV path")
    args = parser.parse_args()

    data = make_synthetic(args.n, args.seed)
    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    data.to_csv(args.out, index=False)
    print(f"Saved {args.out}")
    sanity_check(data)
