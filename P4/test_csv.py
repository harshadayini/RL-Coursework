import pandas as pd
import numpy as np

df = pd.read_csv("/Users/harshadayiniakula/Downloads/car_dataset.csv")
cols = df.columns.tolist()
print("Columns:", cols)

# 1) Episode & transition counts
print("Episodes:", df["Play #"].nunique(), "Transitions:", len(df))

# 2) Returns per episode
returns = df.groupby("Play #")["Reward"].sum()
print("Return stats:\n", returns.describe())

# 3) Success rate (here define success as return ≥ -110)
success = (returns >= -110).sum()
print(f"Successful episodes: {success}/{len(returns)} "
      f"({100*success/len(returns):.1f}%)")
