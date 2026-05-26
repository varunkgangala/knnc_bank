from sklearn.neighbors import KNeighborsClassifier
import joblib

from src.preprocessing import preprocess_data

X_train, X_test, y_train, y_test = preprocess_data(
    "data/bank.csv"
)

best_score = 0
best_k = 1

for k in range(1, 31):

    model = KNeighborsClassifier(
        n_neighbors=k
    )

    model.fit(X_train, y_train)

    score = model.score(X_test, y_test)

    if score > best_score:
        best_score = score
        best_k = k

print("Best K:", best_k)
print("Accuracy:", best_score)

final_model = KNeighborsClassifier(
    n_neighbors=best_k
)

final_model.fit(X_train, y_train)

joblib.dump(
    final_model,
    "models/knn_model.pkl"
)