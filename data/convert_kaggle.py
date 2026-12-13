import pandas as pd

df = pd.concat([pd.read_csv("data/raw/train.csv"),
                pd.read_csv("data/raw/test.csv")], ignore_index=True)
print(df.columns.tolist())   # check these names match the ones below

out = pd.DataFrame({
    "has_profile_pic": df["profile pic"],
    "username_digit_ratio": df["nums/length username"],
    "fullname_words": df["fullname words"],
    "bio_length": df["description length"],
    "has_external_url": df["external URL"],
    "is_private": df["private"],
    "posts": df["#posts"],
    "followers": df["#followers"],
    "following": df["#follows"],
    "account_age_days": 365,   # this dataset has no account age
    "is_fake": df["fake"],
})
out = out.drop_duplicates().dropna()
out.to_csv("data/profiles.csv", index=False)
print(out["is_fake"].value_counts())