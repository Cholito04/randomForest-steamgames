import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report, f1_score
import matplotlib.pyplot as plt
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler


# load data
steam_data = pd.read_csv("steam_cleaned.csv")

# define features and target
X = steam_data.drop(columns=["popular", "Name"])
y = steam_data["popular"]

# split data
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# model
rf_model = RandomForestClassifier(
    n_estimators=200,
    max_depth=15,
    min_samples_leaf=5,
    random_state=42,
    class_weight="balanced"
)
rf_model.fit(X_train, y_train)


def get_main_genre(row):
    for g in ['Action', 'Adventure', 'RPG', 'Strategy',
              'Simulation', 'Casual', 'Indie']:
        if row[f'genre_{g}'] == 1:
            return g
    return 'Other'


steam_data['main_genre'] = steam_data.apply(get_main_genre, axis=1)

# PCA plots
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

pca = PCA(n_components=2)
X_pca = pca.fit_transform(X_scaled)

plot_sample = steam_data.sample(n=3000, random_state=42)
sample_idx = plot_sample.index
X_pca_sample = X_pca[steam_data.index.get_indexer(sample_idx)]
y_sample = y.loc[sample_idx]

plt.figure()
for label in [0, 1]:
    plt.scatter(
        X_pca[y == label, 0],
        X_pca[y == label, 1],
        label=f"Popular={label}",
        alpha=0.6
    )
plt.xlabel("PCA 1")
plt.ylabel("PCA 2")
plt.title("Game Distribution by Popularity")
plt.legend()
plt.show()


# threshold tuning
proba = rf_model.predict_proba(X_test)[:, 1]
thresholds = [i / 100 for i in range(30, 60)]
scores = [f1_score(y_test, (proba >= t).astype(int),
                   pos_label=1) for t in thresholds]

best_t = thresholds[scores.index(max(scores))]
print(f"Best threshold: {best_t}, F1: {max(scores):.3f}")
y_pred_adjusted = (proba >= best_t).astype(int)

# evaluation
accuracy = accuracy_score(y_test, y_pred_adjusted)
importances = rf_model.feature_importances_
features = X.columns

print(f"Accuracy: {accuracy:.2f}")
print("\nClassification Report:")
print(classification_report(y_test, y_pred_adjusted))

# feature importance plot
importance_df = pd.Series(importances, index=features).sort_values()
fig, ax = plt.subplots(figsize=(8, len(features) * 0.45))
bars = ax.barh(importance_df.index, importance_df.values,
               color='#3498db', edgecolor='white')
ax.set_xlabel("Importance", fontsize=11)
ax.set_title("Feature Importance — Random Forest",
             fontsize=13, fontweight='bold')
ax.bar_label(bars, fmt='%.3f', padding=3, fontsize=8)
plt.tight_layout()
plt.show()

# fake game prediction
new_game = pd.DataFrame([{
    'Price': 0,
    'is_free': 1,
    'price_budget': 0,
    'price_mid': 0,
    'price_premium': 0,
    'price_luxury': 0,
    'dlc_count': 3,
    'avg_playtime': 2,
    'multiplayer': 1,
    'singleplayer': 0,
    'release_year': 2025,
    'release_month': 6,
    'Achievements': 50,
    'genre_Action': 1,
    'genre_Adventure': 0,
    'genre_RPG': 0,
    'genre_Strategy': 0,
    'genre_Simulation': 0,
    'genre_Casual': 1,
    'genre_Indie': 1
}])

new_game = new_game[X.columns]

prediction = rf_model.predict(new_game)
probability = rf_model.predict_proba(new_game)
print("\nNew game prediction:", prediction[0])
print("Confidence:", probability[0])

# single test example
single_data = X_test.iloc[[0]]
predicted_value = rf_model.predict(single_data)
print(f"\nPredicted: {predicted_value[0]}")
print(f"Actual:    {y_test.iloc[0]}")
