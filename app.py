"""FakeShield - Streamlit web app.  Run:  streamlit run app.py"""
import json
import os

import streamlit as st

from fakeshield.features import username_digit_ratio
from fakeshield.predict import load, predict
from fakeshield.tips import TEXT

st.set_page_config(page_title="FakeShield", page_icon="🛡️", layout="centered")

if not os.path.exists("models/fakeshield.joblib"):
    from fakeshield.train import main as train_model
    with st.spinner("Setting up the model for first use..."):
        train_model()

@st.cache_resource
def get_bundle():
    return load()


page = st.sidebar.radio("Menu", ["Check a profile", "Model results", "Report & safety tips"])

st.title("🛡️ FakeShield")
st.caption("Fake social media account detection - a Design Thinking prototype")

if page == "Check a profile":
    st.subheader("Enter profile details")
    username = st.text_input("Username", "john_doe")
    c1, c2 = st.columns(2)
    with c1:
        has_pic = st.selectbox("Profile picture?", ["Yes", "No"]) == "Yes"
        words = st.selectbox("Words in full name", [1, 2, 3, 4])
        has_url = st.selectbox("Link in bio?", ["No", "Yes"]) == "Yes"
        private = st.selectbox("Account type", ["Public", "Private"]) == "Private"
    with c2:
        bio = st.slider("Bio length (characters)", 0, 150, 40)
        posts = st.slider("Posts", 0, 1000, 20)
        age = st.slider("Account age (days)", 1, 3650, 200)
    followers = st.number_input("Followers", 0, 10_000_000, 150)
    following = st.number_input("Following", 0, 100_000, 300)

    if st.button("Analyse profile", type="primary"):
        profile = dict(
            has_profile_pic=int(has_pic), username_digit_ratio=username_digit_ratio(username),
            fullname_words=words, bio_length=bio, has_external_url=int(has_url),
            is_private=int(private), posts=posts, followers=followers,
            following=following, account_age_days=age,
        )
        res = predict(get_bundle(), profile)
        if res["label"] == "Fake":
            st.error(f"⚠️ Likely FAKE - risk score {res['risk_score']}%")
        else:
            st.success(f"✅ Likely REAL - risk score {res['risk_score']}%")
        st.progress(min(int(res["risk_score"]), 100))
        st.markdown("**Most influential features:** " + ", ".join(res["top_features"]))
        if res["reasons"]:
            st.markdown("**Red flags:**")
            for r in res["reasons"]:
                st.write("- " + r)
        else:
            st.write("No obvious red flags found.")
        st.info("This is a prediction, not proof. Private or anonymous accounts can be genuine.")

elif page == "Model results":
    m = json.load(open("models/metrics.json"))
    a, p, r = st.columns(3)
    a.metric("Accuracy", f"{m['accuracy']:.1%}")
    p.metric("Precision", f"{m['precision']:.1%}")
    r.metric("Recall", f"{m['recall']:.1%}")
    st.write("Confusion matrix [[real->real, real->fake], [fake->real, fake->fake]]:", m["confusion_matrix"])
    st.caption(f"Decision threshold {m['threshold']} | train {m['n_train']} / test {m['n_test']} profiles")

else:
    lang = st.selectbox("Language / भाषा / ಭಾಷೆ", list(TEXT), key="lang")
    st.subheader(TEXT[lang]["report"])
    st.markdown(TEXT[lang]["report_steps"])
    st.subheader(TEXT[lang]["tips"])
    st.markdown(TEXT[lang]["tips_list"])

with st.expander("How does this work?"):
    st.write("Enter details you can see on a profile. A machine-learning model "
             "compares them with patterns of real and fake accounts and gives a risk score.")