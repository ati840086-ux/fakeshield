"""Feature definitions shared by training, the app and the tests."""
import pandas as pd

# The 11 features listed in the activity book (Week 12-14).
FEATURES = [
    "has_profile_pic",       # 1 = yes, 0 = no
    "username_digit_ratio",  # digits in username / username length (0-1)
    "fullname_words",        # words in the display name
    "bio_length",            # characters in the bio
    "has_external_url",      # 1 = yes, 0 = no
    "is_private",            # 1 = private, 0 = public
    "posts",
    "followers",
    "following",
    "follower_following_ratio",  # derived
    "account_age_days",
]

LABELS = {0: "Real", 1: "Fake"}

# Friendly names for the UI.
NICE = {
    "has_profile_pic": "Profile picture",
    "username_digit_ratio": "Digits in username",
    "fullname_words": "Words in full name",
    "bio_length": "Bio length",
    "has_external_url": "External link in bio",
    "is_private": "Private account",
    "posts": "Number of posts",
    "followers": "Followers",
    "following": "Following",
    "follower_following_ratio": "Follower/following ratio",
    "account_age_days": "Account age",
}


def add_ratio(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df["follower_following_ratio"] = df["followers"] / (df["following"] + 1)
    return df


def username_digit_ratio(username: str) -> float:
    return sum(c.isdigit() for c in username) / len(username) if username else 0.0
