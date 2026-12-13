import json, os, subprocess, sys
import pytest

ROOT = os.path.dirname(os.path.dirname(__file__))


@pytest.fixture(scope="session", autouse=True)
def trained():
    os.chdir(ROOT)
    subprocess.run([sys.executable, "data/generate_dataset.py"], check=True)
    subprocess.run([sys.executable, "-m", "fakeshield.train"], check=True, capture_output=True)


def test_metrics_reasonable():
    m = json.load(open("models/metrics.json"))
    assert m["accuracy"] > 0.85 and m["precision"] > 0.85


def test_obvious_cases():
    from fakeshield.predict import load, predict
    b = load()
    fake = dict(has_profile_pic=0, username_digit_ratio=0.6, fullname_words=1, bio_length=0,
                has_external_url=1, is_private=0, posts=1, followers=12, following=900, account_age_days=10)
    real = dict(has_profile_pic=1, username_digit_ratio=0.0, fullname_words=2, bio_length=80,
                has_external_url=0, is_private=0, posts=120, followers=400, following=300, account_age_days=1500)
    assert predict(b, fake)["label"] == "Fake"
    assert predict(b, real)["label"] == "Real"
