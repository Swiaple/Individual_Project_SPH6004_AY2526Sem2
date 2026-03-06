import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import random
import os
from sklearn.model_selection import train_test_split
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LogisticRegression, SGDClassifier
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier, AdaBoostClassifier, GradientBoostingClassifier
from sklearn.svm import SVC
from sklearn.metrics import classification_report, roc_auc_score, roc_curve
import warnings

warnings.filterwarnings('ignore')

random_seed = 42
random.seed(random_seed)
np.random.seed(random_seed)
os.environ['PYTHONHASHSEED'] = str(random_seed)

print("Loading data...")
df = pd.read_csv('Assignment1_mimic dataset.csv')
target = 'icu_death_flag'

drop_cols = ['subject_id', 'hadm_id', 'stay_id', 'intime', 'outtime', 'deathtime',
             'los', 'hospital_expire_flag', 'first_careunit', 'last_careunit']
df = df.drop(columns=[c for c in drop_cols if c in df.columns])
df = df[df.isnull().mean()[df.isnull().mean() <= 0.4].index]

print("\n--- Data Splitting (60/20/20) ---")
X = df.drop(columns=[target])
y = df[target]

X_temp, X_test, y_temp, y_test = train_test_split(X, y, test_size=0.2, random_state=random_seed, stratify=y)
X_train, X_val, y_train, y_val = train_test_split(X_temp, y_temp, test_size=0.25, random_state=random_seed,
                                                  stratify=y_temp)

numeric_cols = X_train.select_dtypes(include=['int64', 'float64']).columns
categorical_cols = X_train.select_dtypes(include=['object']).columns

preprocessor = ColumnTransformer(transformers=[
    ('num', Pipeline([('imputer', SimpleImputer(strategy='median')), ('scaler', StandardScaler())]), numeric_cols),
    ('cat', Pipeline([('imputer', SimpleImputer(strategy='most_frequent')),
                      ('onehot', OneHotEncoder(handle_unknown='ignore', sparse_output=False))]), categorical_cols)
])

X_train_proc = preprocessor.fit_transform(X_train)
X_val_proc = preprocessor.transform(X_val)
X_test_proc = preprocessor.transform(X_test)
feature_names = list(numeric_cols) + list(
    preprocessor.named_transformers_['cat']['onehot'].get_feature_names_out(categorical_cols))

print("\n--- Feature Selection: L1 Regularization ---")
lasso = LogisticRegression(penalty='l1', solver='liblinear', C=0.01, class_weight='balanced', random_state=random_seed)
lasso.fit(X_train_proc, y_train)

mask = lasso.coef_[0] != 0
X_train_sel, X_val_sel, X_test_sel = X_train_proc[:, mask], X_val_proc[:, mask], X_test_proc[:, mask]
print(f"Features retained by L1: {X_train_sel.shape[1]}")

models = {
    'Linear Regression (SGD)': SGDClassifier(loss='squared_error', class_weight='balanced', max_iter=1000,
                                             random_state=random_seed),
    'Logistic Regression': LogisticRegression(class_weight='balanced', max_iter=1000, random_state=random_seed),
    'Decision Tree': DecisionTreeClassifier(class_weight='balanced', max_depth=10, random_state=random_seed),
    'Random Forest': RandomForestClassifier(n_estimators=200, max_depth=12, class_weight='balanced',
                                           random_state=random_seed, n_jobs=-1),
    'SVM': SVC(class_weight='balanced', probability=True, max_iter=1000, random_state=random_seed),
    'AdaBoost': AdaBoostClassifier(n_estimators=100, random_state=random_seed),
    'Gradient Boosting': GradientBoostingClassifier(n_estimators=100, random_state=random_seed)
}

print("\n--- Final Test Set Evaluation ---")
plt.figure(figsize=(10, 8))

for name, model in models.items():
    model.fit(X_train_sel, y_train)
    y_test_pred = model.predict(X_test_sel)

    if hasattr(model, "predict_proba"):
        y_test_scores = model.predict_proba(X_test_sel)[:, 1]
    else:
        y_test_scores = model.decision_function(X_test_sel)

    auc_score = roc_auc_score(y_test, y_test_scores)
    rep = classification_report(y_test, y_test_pred, output_dict=True)

    print(f"{name} -> AUC: {auc_score:.3f} | Acc: {rep['accuracy']:.3f} | Recall: {rep['1']['recall']:.3f}")

    fpr, tpr, _ = roc_curve(y_test, y_test_scores)
    plt.plot(fpr, tpr, lw=2, label=f'{name} (AUC = {auc_score:.3f})')

plt.plot([0, 1], [0, 1], 'k--', lw=2, alpha=0.5)
plt.title('ROC Curves (L1 Selected Features)', fontsize=14)
plt.legend(loc='lower right')
plt.savefig('roc_curves_baseline.png', dpi=300)
print("[Finished] ROC Curve saved as 'roc_curves_baseline.png'")
