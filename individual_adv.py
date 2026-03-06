import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import random
import os
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import RobustScaler, OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LogisticRegression, SGDClassifier
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier, AdaBoostClassifier, HistGradientBoostingClassifier
from sklearn.svm import SVC
from sklearn.metrics import classification_report, roc_auc_score, roc_curve, confusion_matrix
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

X = df.drop(columns=[target])
y = df[target]

X_temp, X_test, y_temp, y_test = train_test_split(X, y, test_size=0.2, random_state=random_seed, stratify=y)
X_train, X_val, y_train, y_val = train_test_split(X_temp, y_temp, test_size=0.25, random_state=random_seed, stratify=y_temp)

numeric_cols = X_train.select_dtypes(include=['int64', 'float64']).columns
categorical_cols = X_train.select_dtypes(include=['object']).columns

preprocessor = ColumnTransformer(transformers=[
    ('num', Pipeline([('imputer', SimpleImputer(strategy='median')), ('scaler', RobustScaler())]), numeric_cols),
    ('cat', Pipeline([('imputer', SimpleImputer(strategy='most_frequent')),
                      ('onehot', OneHotEncoder(handle_unknown='ignore', sparse_output=False))]), categorical_cols)
])

X_train_proc = preprocessor.fit_transform(X_train)
X_test_proc = preprocessor.transform(X_test)

cat_encoder = preprocessor.named_transformers_['cat'].named_steps['onehot']
cat_feature_names = cat_encoder.get_feature_names_out(categorical_cols)
feature_names = list(numeric_cols) + list(cat_feature_names)

print("\n--- Feature Selection: Elastic Net (L1 + L2) ---")
elastic_net = LogisticRegression(penalty='elasticnet', solver='saga', l1_ratio=0.5, C=0.1, class_weight='balanced',
                                 random_state=random_seed, max_iter=500)
elastic_net.fit(X_train_proc, y_train)

mask = elastic_net.coef_[0] != 0
X_train_sel, X_test_sel = X_train_proc[:, mask], X_test_proc[:, mask]
print(f"Features retained by Elastic Net: {X_train_sel.shape[1]}")

sample_weights_train = np.where(y_train == 1, len(y_train) / (2 * sum(y_train == 1)),
                                len(y_train) / (2 * sum(y_train == 0)))

models = {
    'Linear Reg (SGD)': SGDClassifier(loss='squared_error', class_weight='balanced', max_iter=1000,
                                      random_state=random_seed),
    'Logistic Regression': LogisticRegression(class_weight='balanced', max_iter=1000, random_state=random_seed),
    'Decision Tree': DecisionTreeClassifier(class_weight='balanced', max_depth=10, random_state=random_seed),
    'Random Forest': RandomForestClassifier(n_estimators=200, max_depth=12, class_weight='balanced',
                                           random_state=random_seed, n_jobs=-1),
    'SVM (Linear)': SVC(kernel='linear', class_weight='balanced', max_iter=1000, random_state=random_seed),
    'AdaBoost': AdaBoostClassifier(n_estimators=100, random_state=random_seed),
    'Gradient Boosting (Hist)': HistGradientBoostingClassifier(max_iter=200, learning_rate=0.05, l2_regularization=0.1,
                                                               random_state=random_seed)
}

print("\n--- Final Test Set Evaluation ---")
plt.figure(figsize=(12, 8))

for name, model in models.items():
    if name == 'Gradient Boosting (Hist)':
        model.fit(X_train_sel, y_train, sample_weight=sample_weights_train)
    else:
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
plt.title('Advanced Models ROC Curves (ElasticNet + RobustScaler)', fontsize=14)
plt.legend(loc='lower right')
plt.savefig('roc_curves_advanced.png', dpi=300)
print("[Finished] ROC Curve saved as 'roc_curves_advanced.png'")

print("\n=== 绘制特征图和热力图 ===")
coef_magnitudes = np.abs(elastic_net.coef_[0][mask])
feature_names_arr = np.array(feature_names)[mask]

top_15_indices = np.argsort(coef_magnitudes)[::-1][:15]
top_15_features = feature_names_arr[top_15_indices]
top_15_coefs = coef_magnitudes[top_15_indices]

plt.figure(figsize=(10, 6))
sns.barplot(x=top_15_coefs, y=top_15_features, palette='viridis')
plt.title('Top 15 Most Important Clinical Features (Elastic Net Selection)', fontsize=14)
plt.xlabel('Absolute Coefficient Value (Importance)', fontsize=12)
plt.ylabel('Clinical Variable', fontsize=12)
plt.tight_layout()
plt.savefig('feature_importance.png', dpi=300)
print("[Finished] Feature Importance chart saved as 'feature_importance.png'")

best_model = models['Gradient Boosting (Hist)']
y_test_pred_best = best_model.predict(X_test_sel)

cm = confusion_matrix(y_test, y_test_pred_best)
plt.figure(figsize=(7, 5))
sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', cbar=False,
            xticklabels=['Predicted Alive (0)', 'Predicted Death (1)'],
            yticklabels=['Actual Alive (0)', 'Actual Death (1)'],
            annot_kws={"size": 14})
plt.title('Confusion Matrix: HistGradientBoosting (Test Set)', fontsize=14)
plt.tight_layout()
plt.savefig('confusion_matrix.png', dpi=300)
print("[Finished] Confusion Matrix saved as 'confusion_matrix.png'")

print("\n所有实验与制图运行完毕")
