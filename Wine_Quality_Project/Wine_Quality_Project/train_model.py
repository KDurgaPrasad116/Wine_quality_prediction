import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.neighbors import KNeighborsClassifier
from sklearn.tree import DecisionTreeClassifier
from sklearn.naive_bayes import GaussianNB
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report
import pickle
import warnings
warnings.filterwarnings('ignore')

# ══════════════════════════════════════════════════════════════
# STEP 1: LOAD DATASET
# ══════════════════════════════════════════════════════════════
df = pd.read_csv("WineQT.csv")

print("=" * 55)
print("      WINE QUALITY PREDICTION — ML PROJECT")
print("=" * 55)
print(f"\n📊 Dataset Shape : {df.shape}")
print(f"   → {df.shape[0]} wine samples  |  {df.shape[1]} columns")

print("\n🍷 Original Quality Distribution:")
print(df['quality'].value_counts().sort_index().to_string())

# ══════════════════════════════════════════════════════════════
# STEP 2: CREATE BINARY TARGET
# ══════════════════════════════════════════════════════════════
# quality >= 6 → Good Wine (1)
# quality <  6 → Poor Wine (0)
df['quality_label'] = (df['quality'] >= 6).astype(int)

print("\n🎯 Binary Target (quality_label):")
print("   0 = Poor Wine  (quality 3–5)")
print("   1 = Good Wine  (quality 6–8)")
print(df['quality_label'].value_counts().to_string())

# ══════════════════════════════════════════════════════════════
# STEP 3: INDEPENDENT & DEPENDENT FEATURES
# ══════════════════════════════════════════════════════════════
FEATURES = [
    'fixed acidity',
    'volatile acidity',
    'citric acid',
    'residual sugar',
    'chlorides',
    'free sulfur dioxide',
    'total sulfur dioxide',
    'density',
    'pH',
    'sulphates',
    'alcohol'
]

X = df[FEATURES]
y = df['quality_label']

print(f"\n✅ Independent Features (X) : {len(FEATURES)}")
for f in FEATURES:
    print(f"   • {f}")
print(f"\n✅ Dependent Feature   (y)  : quality_label")
print(f"   Missing values: {X.isnull().sum().sum()}")

# ══════════════════════════════════════════════════════════════
# STEP 4: PROGRAM 1 — VISUALIZATION & OUTLIER DETECTION
# ══════════════════════════════════════════════════════════════
print("\n📊 Program 1: Visualization & Outlier Detection...")

# Histogram — Feature Distributions
df[FEATURES].hist(figsize=(15, 10), bins=25,
                  color='steelblue', edgecolor='white')
plt.suptitle("Feature Distributions — Wine Quality Dataset",
             fontsize=14, fontweight='bold')
plt.tight_layout()
plt.savefig("histogram.png", dpi=150, bbox_inches='tight')
print("   ✅ histogram.png saved")
plt.show()

# Boxplot — Outlier Detection for key numeric features
key_features = ['fixed acidity', 'volatile acidity',
                'alcohol', 'pH', 'sulphates', 'residual sugar']
fig, axes = plt.subplots(2, 3, figsize=(15, 8))
axes = axes.flatten()
for ax, col in zip(axes, key_features):
    sns.boxplot(y=df[col], ax=ax, color='#4C9BE8',
                flierprops=dict(marker='o', markerfacecolor='red',
                                markersize=4, alpha=0.5))
    ax.set_title(col, fontweight='bold', fontsize=11)
    ax.set_xlabel('')
plt.suptitle("Boxplot — Outlier Detection (Key Features)",
             fontsize=14, fontweight='bold')
plt.tight_layout()
plt.savefig("boxplot.png", dpi=150, bbox_inches='tight')
print("   ✅ boxplot.png saved")
plt.show()

# ══════════════════════════════════════════════════════════════
# STEP 5: PROGRAM 2 — CORRELATION ANALYSIS
# ══════════════════════════════════════════════════════════════
print("\n📊 Program 2: Correlation Analysis...")

corr_df = df[FEATURES + ['quality_label']]
corr    = corr_df.corr()

print("\nCorrelation with Target (quality_label):")
target_corr = corr['quality_label'].drop('quality_label').sort_values(ascending=False)
print(target_corr.to_string())

plt.figure(figsize=(13, 10))
mask = np.zeros_like(corr, dtype=bool)
mask[np.triu_indices_from(mask)] = True
sns.heatmap(corr, annot=True, fmt='.2f', cmap='coolwarm',
            mask=mask, linewidths=0.5,
            annot_kws={'size': 8})
plt.title("Correlation Heatmap — Wine Quality Dataset",
          fontsize=14, fontweight='bold')
plt.tight_layout()
plt.savefig("heatmap.png", dpi=150, bbox_inches='tight')
print("   ✅ heatmap.png saved")
plt.show()

# ══════════════════════════════════════════════════════════════
# STEP 6: TRAIN-TEST SPLIT
# ══════════════════════════════════════════════════════════════
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)
print(f"\n✂️  Train size : {X_train.shape[0]} samples")
print(f"   Test size  : {X_test.shape[0]} samples")

# ══════════════════════════════════════════════════════════════
# STEP 7: TRAIN 4 ML ALGORITHMS
# ══════════════════════════════════════════════════════════════
print("\n🤖 Training ML Algorithms...")

# KNN
knn = KNeighborsClassifier(n_neighbors=7)
knn.fit(X_train, y_train)
knn_acc = accuracy_score(y_test, knn.predict(X_test))
print(f"   KNN                 : {knn_acc:.4f}")

# Decision Tree
dt = DecisionTreeClassifier(max_depth=10, random_state=42)
dt.fit(X_train, y_train)
dt_acc = accuracy_score(y_test, dt.predict(X_test))
print(f"   Decision Tree       : {dt_acc:.4f}")

# Naive Bayes
nb = GaussianNB()
nb.fit(X_train, y_train)
nb_acc = accuracy_score(y_test, nb.predict(X_test))
print(f"   Naive Bayes         : {nb_acc:.4f}")

# Logistic Regression
lr = LogisticRegression(max_iter=1000, random_state=42)
lr.fit(X_train, y_train)
lr_acc = accuracy_score(y_test, lr.predict(X_test))
print(f"   Logistic Regression : {lr_acc:.4f}")

# ══════════════════════════════════════════════════════════════
# STEP 8: COMPARE RESULTS
# ══════════════════════════════════════════════════════════════
print("\n" + "=" * 47)
print("       ALGORITHM COMPARISON RESULTS")
print("=" * 47)
results = {
    'KNN'                 : knn_acc,
    'Decision Tree'       : dt_acc,
    'Naive Bayes'         : nb_acc,
    'Logistic Regression' : lr_acc
}
for name, acc in sorted(results.items(), key=lambda x: x[1], reverse=True):
    bar = '█' * int(acc * 30)
    print(f"  {name:<22} {acc:.4f}  {bar}")
print("=" * 47)

best_name = max(results, key=results.get)
best_acc  = results[best_name]
print(f"\n  ✅ Best Model: {best_name} ({best_acc:.4f})\n")

# ══════════════════════════════════════════════════════════════
# STEP 9: ACCURACY COMPARISON CHART
# ══════════════════════════════════════════════════════════════
sorted_pairs  = sorted(zip(results.values(), results.keys()), reverse=True)
accuracies_s  = [v * 100 for v, _ in sorted_pairs]
algorithms_s  = [k for _, k in sorted_pairs]
colors_list   = ['#27AE60' if a == max(accuracies_s) else '#2E75B6'
                 for a in accuracies_s]

fig, ax = plt.subplots(figsize=(9, 6))
bars = ax.bar(algorithms_s, accuracies_s, color=colors_list,
              width=0.55, edgecolor='white', linewidth=1.5, zorder=3)

ax.set_xlabel("Machine Learning Algorithm", fontsize=12, labelpad=10)
ax.set_ylabel("Accuracy (%)", fontsize=12, labelpad=10)
ax.set_title("Wine Quality Prediction — Algorithm Accuracy Comparison",
             fontsize=13, fontweight='bold', pad=15)
ax.set_ylim(0, 105)
ax.yaxis.grid(True, linestyle='--', alpha=0.6, zorder=0)
ax.set_axisbelow(True)

for bar, acc in zip(bars, accuracies_s):
    ax.text(bar.get_x() + bar.get_width() / 2,
            bar.get_height() + 1.0,
            f'{acc:.2f}%',
            ha='center', va='bottom',
            fontsize=11, fontweight='bold', color='#2D3748')

from matplotlib.patches import Patch
legend = [Patch(facecolor='#27AE60', label='Best Model'),
          Patch(facecolor='#2E75B6', label='Other Models')]
ax.legend(handles=legend, loc='lower right', fontsize=10)

plt.xticks(fontsize=10)
plt.tight_layout()
plt.savefig("accuracy_comparison.png", dpi=150, bbox_inches='tight')
print("✅ accuracy_comparison.png saved")
plt.show()

# ══════════════════════════════════════════════════════════════
# STEP 10: BEST MODEL REPORT
# ══════════════════════════════════════════════════════════════
best_model_map = {
    'KNN': knn, 'Decision Tree': dt,
    'Naive Bayes': nb, 'Logistic Regression': lr
}
best_model  = best_model_map[best_name]
y_pred_best = best_model.predict(X_test)

print(f"\n📋 Classification Report — {best_name}")
print(classification_report(y_test, y_pred_best,
      target_names=["Poor Wine (0)", "Good Wine (1)"]))

# ══════════════════════════════════════════════════════════════
# STEP 11: SAVE MODEL + FEATURES
# ══════════════════════════════════════════════════════════════
pickle.dump(best_model, open('model.pkl', 'wb'))
pickle.dump(FEATURES,   open('features.pkl', 'wb'))
print(f"✅ model.pkl saved  ({best_name})")
print("✅ features.pkl saved")
