import pandas as pd



path = r"data\raw\BODMAS_GW\bodmas_metadata.csv"

df = pd.read_csv(path)

new_df = (
    df.groupby("family")
    .size()
    .reset_index(name="count")
    .sort_values(by="count", ascending=False)
    .reset_index(drop=True)
)

print(new_df.head())
new_df.to_csv("E:/Quang's directory/FPT curriculushit/9th Sem/AIP491/TRAMIF-Temporal-Reliability-Aware-Multi-view-Image-Fusion/data/manifests/bodmas_samples_count.csv")