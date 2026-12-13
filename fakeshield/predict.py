"""Load the model, score one profile and explain the result."""
import joblib
import pandas as pd

from .features import FEATURES, NICE, add_ratio


def load(path="models/fakeshield.joblib"):
    return joblib.load(path)


def _reasons(p: dict) -> list[str]:
    """Plain-language red flags (explainability requested in user testing)."""
    r = []
    if not p["has_profile_pic"]:
        r.append("No profile picture")
    if p["username_digit_ratio"] > 0.3:
        r.append("Username has many digits")
    if p["bio_length"] < 10:
        r.append("Empty or very short bio")
    if p["posts"] < 5:
        r.append("Very few posts")
    if p["following"] > 5 * max(p["followers"], 1) and p["following"] > 300:
        r.append("Follows far more accounts than follow it back")
    if p["account_age_days"] < 60:
        r.append("Very new account")
    if p["has_external_url"] and p["bio_length"] < 10:
        r.append("Has a link but almost no bio (common in spam accounts)")
    if p["followers"] < 10 and p["following"] > 200:
        r.append("Almost no followers but follows hundreds of accounts")
    if p["is_private"]:
        r.append("Account is private: this alone is NOT a sign of a fake account")
    return r

def predict(bundle: dict, profile: dict) -> dict:
    df = add_ratio(pd.DataFrame([profile]))[FEATURES]
    model = bundle["model"]
    risk = float(model.predict_proba(df)[0, 1])
    is_fake = risk >= bundle["threshold"]

    # Top model features, weighted by how far this profile is from a typical real one.
    imp = dict(zip(FEATURES, model.feature_importances_))
    med = bundle["medians"]
    row = df.iloc[0]
    dev = {f: imp[f] * abs(row[f] - med[f]) / (abs(med[f]) + 1) for f in FEATURES}
    top = sorted(dev, key=dev.get, reverse=True)[:3]
    return {
        "label": "Fake" if is_fake else "Real",
        "risk_score": round(risk * 100, 1),
        "reasons": _reasons(profile),
        "top_features": [NICE[f] for f in top],
    }
