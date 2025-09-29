import pandas as pd
from pathlib import Path

HERE = Path(__file__).resolve().parents[1]
IN = HERE / 'data' / 'heart_disease.csv'
OUT = HERE / 'data' / 'cleaned_heart.csv'
# try utf-8 then fallback
try:
    df = pd.read_csv(IN)
except Exception:
    df = pd.read_csv(IN, encoding='latin1')
if 'num' in df.columns and 'target' not in df.columns:
    df = df.rename(columns={'num':'target'})
# coerce target
if 'target' in df.columns:
    df['target'] = pd.to_numeric(df['target'], errors='coerce')
    df['target'] = (df['target'] > 0).astype(int)
num_cols = [c for c in df.select_dtypes(include=['number']).columns if c != 'target']
cat_cols = df.select_dtypes(include=['object','category']).columns
for c in num_cols:
    df[c] = df[c].fillna(df[c].median())
for c in cat_cols:
    df[c] = df[c].fillna(df[c].mode().iloc[0] if not df[c].mode().empty else '')
df.to_csv(OUT, index=False)
print('Saved cleaned data to', OUT)
