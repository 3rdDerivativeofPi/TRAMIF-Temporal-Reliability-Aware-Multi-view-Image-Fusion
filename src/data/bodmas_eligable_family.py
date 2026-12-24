import pandas as pd

path = r"data\raw\BODMAS_GW\bodmas_metadata.csv"

df = pd.read_csv(path)
df = df.dropna(subset=["family"]).copy()

# Parse UTC timestamps and convert to year-month periods
df["month"] = (
    pd.to_datetime(df["timestamp"], utc=True)
    .dt.tz_convert(None)
    .dt.to_period("M")
)

# All 14 months from August 2019 through September 2020
target_months = pd.period_range("2019-08", "2020-09", freq="M")

# Keep rows in the window and select families present in every target month
window_df = df[df["month"].isin(target_months)]
month_counts = window_df.groupby("family")["month"].nunique()
eligible_families = month_counts[month_counts == len(target_months)].index

# Count samples per month for each eligible family, keep top 10 by total count
monthly_counts = (
    window_df[window_df["family"].isin(eligible_families)]
    .groupby(["family", "month"])
    .size()
    .unstack(fill_value=0)
    .reindex(columns=target_months, fill_value=0)
)
monthly_counts.columns = monthly_counts.columns.astype(str)
monthly_counts.columns.name = None
monthly_counts.insert(0, "count", monthly_counts.sum(axis=1))

new_df = (
    monthly_counts.sort_values(by="count", ascending=False)
    .head(10)
    .reset_index()
)
new_df.insert(0, "id", range(1, len(new_df) + 1))

print(f"Eligible families: {len(eligible_families)} (showing top {len(new_df)})")
print(new_df.to_string(index=False))

new_df.to_csv("E:/Quang's directory/FPT curriculushit/9th Sem/AIP491/TRAMIF-Temporal-Reliability-Aware-Multi-view-Image-Fusion/data/manifests/bodmas_eligable_family.csv")