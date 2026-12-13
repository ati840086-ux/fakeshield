"""Create a SYNTHETIC labelled dataset so the prototype runs end to end.

Replace data/profiles.csv with a real public dataset (e.g. the Kaggle
"Instagram fake spammer genuine accounts" data) once you download it.
Keep the same column names (see fakeshield/features.py) and `is_fake` (1/0).
"""
import numpy as np
import pandas as pd

rng = np.random.default_rng(42)


def make(n, fake):
    if not fake:
        d = {
            "has_profile_pic": rng.random(n) < 0.93,
            "username_digit_ratio": np.clip(rng.beta(1, 9, n), 0, 1),
            "fullname_words": rng.choice([1, 2, 3], n, p=[0.15, 0.65, 0.20]),
            "bio_length": rng.gamma(2.0, 25, n).astype(int),
            "has_external_url": rng.random(n) < 0.18,
            "is_private": rng.random(n) < 0.45,   # many genuine accounts are private
            "posts": rng.gamma(1.6, 40, n).astype(int),
            "followers": rng.lognormal(5.5, 1.1, n).astype(int),
            "following": rng.lognormal(5.3, 0.8, n).astype(int),
            "account_age_days": rng.gamma(3, 280, n).astype(int) + 30,
        }
    else:
        d = {
            "has_profile_pic": rng.random(n) < 0.50,
            "username_digit_ratio": np.clip(rng.beta(3, 5, n), 0, 1),
            "fullname_words": rng.choice([1, 2, 3], n, p=[0.45, 0.45, 0.10]),
            "bio_length": rng.gamma(1.2, 15, n).astype(int),
            "has_external_url": rng.random(n) < 0.35,
            "is_private": rng.random(n) < 0.20,
            "posts": rng.gamma(1.0, 12, n).astype(int),
            "followers": rng.lognormal(3.8, 1.4, n).astype(int),
            "following": rng.lognormal(6.6, 0.8, n).astype(int),
            "account_age_days": rng.gamma(1.5, 90, n).astype(int) + 2,
        }
    df = pd.DataFrame(d)
    df[["has_profile_pic", "has_external_url", "is_private"]] = df[
        ["has_profile_pic", "has_external_url", "is_private"]].astype(int)
    df["is_fake"] = int(fake)
    return df


if __name__ == "__main__":
    df = pd.concat([make(600, False), make(600, True)], ignore_index=True)
    df = df.sample(frac=1, random_state=1).reset_index(drop=True)
    df.to_csv("data/profiles.csv", index=False)
    print("Wrote data/profiles.csv", df.shape)
