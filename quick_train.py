
import joblib
import pandas as pd
from pathlib import Path
from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier

WORK = Path(__file__).resolve().parents[1]
df = pd.read_csv(WORK / 'data' / 'cleaned_heart.csv')
X = df.drop(columns=['target'])
y = df['target']

num_cols = X.select_dtypes(include=['number']).columns.tolist()
cat_cols = X.select_dtypes(include=['object','category']).columns.tolist()

num_pipe = Pipeline([('imp', SimpleImputer(strategy='median')), ('sc', StandardScaler())])
cat_pipe = Pipeline([('imp', SimpleImputer(strategy='most_frequent')), ('ohe', OneHotEncoder(handle_unknown='ignore'))])
pre = ColumnTransformer([('num', num_pipe, num_cols), ('cat', cat_pipe, cat_cols)])

models = {
    'LogisticRegression': LogisticRegression(max_iter=500, solver='liblinear'),
    'DecisionTree': DecisionTreeClassifier(max_depth=5, random_state=42),
    'RandomForest': RandomForestClassifier(n_estimators=50, random_state=42)
}

out_dir = WORK / 'models'
out_dir.mkdir(parents=True, exist_ok=True)

for name, clf in models.items():
    pipe = Pipeline([('pre', pre), ('clf', clf)])
    pipe.fit(X, y)
    joblib.dump(pipe, out_dir / f'{name}.pkl')
    print('Saved', name, 'to', out_dir / f'{name}.pkl')
