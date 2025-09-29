\
import os, joblib
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path
from sklearn.model_selection import train_test_split, StratifiedKFold, RandomizedSearchCV, GridSearchCV
from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler, MinMaxScaler, OneHotEncoder
from sklearn.decomposition import PCA
from sklearn.feature_selection import SelectKBest, chi2, RFE
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.svm import SVC
from sklearn.cluster import KMeans, AgglomerativeClustering
from sklearn.metrics import (classification_report, confusion_matrix, roc_auc_score, roc_curve,
                             accuracy_score, precision_score, recall_score, f1_score)
from sklearn.inspection import permutation_importance
from scipy.cluster.hierarchy import dendrogram, linkage
import warnings
warnings.filterwarnings('ignore')

# Paths
WORK_DIR = Path(__file__).resolve().parents[1]
DATA = WORK_DIR / 'data' / 'cleaned_heart.csv'
OUT = WORK_DIR / 'outputs'
MODELS_DIR = WORK_DIR / 'models'
RESULTS_DIR = WORK_DIR / 'results'
for d in [OUT, MODELS_DIR, RESULTS_DIR]: d.mkdir(parents=True, exist_ok=True)

df = pd.read_csv(DATA)
print('Loaded cleaned data with shape', df.shape)
X = df.drop(columns=['target'])
y = df['target']

# Identify column types
num_cols = X.select_dtypes(include=['number']).columns.tolist()
cat_cols = X.select_dtypes(include=['object','category']).columns.tolist()

# Preprocessing pipelines
num_pipe = Pipeline([('impute', SimpleImputer(strategy='median')), ('scale', StandardScaler())])
cat_pipe = Pipeline([('impute', SimpleImputer(strategy='most_frequent')), ('ohe', OneHotEncoder(handle_unknown='ignore'))])
preprocessor = ColumnTransformer([('num', num_pipe, num_cols), ('cat', cat_pipe, cat_cols)])

# Train-test split
X_train, X_test, y_train, y_test = train_test_split(X, y, stratify=y, test_size=0.2, random_state=42)
print('Train/test sizes:', X_train.shape, X_test.shape)

# Fit preprocessor and transform
preprocessor.fit(X_train)
X_train_prep = preprocessor.transform(X_train)
X_test_prep = preprocessor.transform(X_test)

# Feature names after preprocessing (approx)
feature_names = []
feature_names += num_cols
if cat_cols:
    ohe = preprocessor.named_transformers_['cat'].named_steps['ohe']
    try:
        cat_names = ohe.get_feature_names_out(cat_cols).tolist()
    except:
        cat_names = cat_cols
    feature_names += cat_names

# ---------------- PCA ----------------
pca = PCA(n_components=0.95, random_state=42)
pca.fit(X_train_prep)
X_train_pca = pca.transform(X_train_prep)
X_test_pca = pca.transform(X_test_prep)
n_comp = pca.n_components_
print('PCA components chosen to explain 95% variance:', n_comp)
plt.figure(); plt.plot(np.cumsum(pca.explained_variance_ratio_)); plt.xlabel('n components'); plt.ylabel('cumulative var'); plt.grid(True)
plt.tight_layout(); plt.savefig(RESULTS_DIR / 'pca_cumvar.png'); plt.close()

# ---------------- Feature Selection ----------------
# RandomForest importance
rf_fs = RandomForestClassifier(n_estimators=200, random_state=42, n_jobs=-1)
rf_fs.fit(X_train_prep, y_train)
importances = rf_fs.feature_importances_
imp_df = pd.DataFrame({'feature': feature_names, 'importance': importances}).sort_values('importance', ascending=False)
imp_df.to_csv(RESULTS_DIR / 'rf_feature_importances.csv', index=False)

# RFE (select 8)
rfe_selector = RFE(estimator=RandomForestClassifier(n_estimators=100, random_state=42), n_features_to_select=min(8, X_train_prep.shape[1]), step=1)
rfe_selector.fit(X_train_prep, y_train)
rfe_features = [f for f, s in zip(feature_names, rfe_selector.get_support()) if s]
pd.Series(rfe_features).to_csv(RESULTS_DIR / 'rfe_features.csv', index=False)

# Chi2 (requires non-negative)
mms = MinMaxScaler()
X_train_mm = mms.fit_transform(X_train_prep)
chi2_sel = SelectKBest(score_func=chi2, k=min(8, X_train_mm.shape[1]))
chi2_sel.fit(np.abs(X_train_mm), y_train)
chi2_features = [f for f, s in zip(feature_names, chi2_sel.get_support()) if s]
pd.Series(chi2_features).to_csv(RESULTS_DIR / 'chi2_features.csv', index=False)

# ---------------- Supervised Models ----------------
models = {
    'LogisticRegression': LogisticRegression(max_iter=1000, solver='liblinear'),
    'DecisionTree': DecisionTreeClassifier(random_state=42),
    'RandomForest': RandomForestClassifier(n_estimators=200, random_state=42),
    'SVC': SVC(probability=True, random_state=42)
}

trained = {}
metrics = {}
for name, clf in models.items():
    pipe = Pipeline([('pre', preprocessor), ('clf', clf)])
    pipe.fit(X_train, y_train)
    y_pred = pipe.predict(X_test)
    y_proba = pipe.predict_proba(X_test)[:,1] if hasattr(pipe, 'predict_proba') else None
    acc = accuracy_score(y_test, y_pred)
    prec = precision_score(y_test, y_pred)
    rec = recall_score(y_test, y_pred)
    f1 = f1_score(y_test, y_pred)
    auc = roc_auc_score(y_test, y_proba) if y_proba is not None else None
    metrics[name] = {'accuracy': acc, 'precision': prec, 'recall': rec, 'f1': f1, 'roc_auc': auc}
    trained[name] = pipe
    # save each model
    joblib.dump(pipe, MODELS_DIR / f'{name}.pkl')
    # save classification report
    with open(RESULTS_DIR / f'{name}_report.txt', 'w') as fh:
        fh.write(classification_report(y_test, y_pred))
    # ROC plot
    if y_proba is not None:
        fpr, tpr, _ = roc_curve(y_test, y_proba)
        plt.figure(); plt.plot(fpr, tpr); plt.plot([0,1],[0,1],'--'); plt.title(f'ROC {name}'); plt.xlabel('FPR'); plt.ylabel('TPR')
        plt.tight_layout(); plt.savefig(RESULTS_DIR / f'{name}_roc.png'); plt.close()

pd.DataFrame(metrics).T.to_csv(RESULTS_DIR / 'supervised_metrics.csv')

# ---------------- Unsupervised: Clustering ----------------
X_all_prep = preprocessor.transform(X)
X_all_mm = MinMaxScaler().fit_transform(X_all_prep)
# KMeans elbow
inertias = []
ks = list(range(1,7))
for k in ks:
    km = KMeans(n_clusters=k, random_state=42, n_init=10)
    km.fit(X_all_mm)
    inertias.append(km.inertia_)
plt.figure(); plt.plot(ks, inertias, marker='o'); plt.xlabel('k'); plt.ylabel('inertia'); plt.title('Elbow'); plt.tight_layout(); plt.savefig(RESULTS_DIR / 'kmeans_elbow.png'); plt.close()
k_opt = 2
km = KMeans(n_clusters=k_opt, random_state=42, n_init=20)
labels_km = km.fit_predict(X_all_mm)
pd.crosstab(index=df['target'], columns=labels_km).to_csv(RESULTS_DIR / 'kmeans_vs_target.csv')

# Hierarchical (dendrogram on sample)
sample_idx = np.random.choice(range(X_all_mm.shape[0]), size=min(150, X_all_mm.shape[0]), replace=False)
Z = linkage(X_all_mm[sample_idx], method='ward')
plt.figure(figsize=(10,4)); dendrogram(Z); plt.title('Dendrogram sample'); plt.tight_layout(); plt.savefig(RESULTS_DIR / 'dendrogram.png'); plt.close()

# ---------------- Hyperparameter tuning (RandomForest example) ----------------
rf_pipe = Pipeline([('pre', preprocessor), ('clf', RandomForestClassifier(random_state=42))])
param_dist = {'clf__n_estimators':[50,100,200], 'clf__max_depth':[None,5,10,20], 'clf__min_samples_leaf':[1,2,4]}
rs = RandomizedSearchCV(rf_pipe, param_distributions=param_dist, n_iter=6, cv=StratifiedKFold(n_splits=4), scoring='roc_auc', n_jobs=-1, random_state=42, verbose=1)
rs.fit(X_train, y_train)
best = rs.best_estimator_
joblib.dump(best, MODELS_DIR / 'RandomForest_tuned.pkl')
y_pred = best.predict(X_test); y_proba = best.predict_proba(X_test)[:,1]
with open(RESULTS_DIR / 'rf_tuned_report.txt','w') as fh: fh.write(classification_report(y_test, y_pred))
pd.DataFrame({'fpr':roc_curve(y_test, y_proba)[0],'tpr':roc_curve(y_test, y_proba)[1]}).to_csv(RESULTS_DIR / 'rf_tuned_roc_curve.csv', index=False)

# ---------------- Permutation importance ----------------
try:
    perm = permutation_importance(best, X_test, y_test, n_repeats=10, random_state=42, n_jobs=-1)
    pd.DataFrame({'importance_mean': perm.importances_mean, 'importance_std': perm.importances_std}).to_csv(RESULTS_DIR / 'permutation_importance.csv', index=False)
except Exception as e:
    print('Permutation importance failed:', e)

print('All done. Models saved to', MODELS_DIR, 'Results in', RESULTS_DIR)
