import pandas as pd
from pathlib import Path

CSV_PATH = Path("data/nutrition.csv")
df = pd.read_csv(CSV_PATH)
df["name"] = df["name"].astype(str).str.strip()
df = df.set_index("name")

def get_nutrition(food):
    if food not in df.index:
        return None
    return df.loc[food].to_dict()
