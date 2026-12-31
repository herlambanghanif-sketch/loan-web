import joblib
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder

# Baca dataset
df = pd.read_csv("dataset/loan_data.csv")

X = df[
    [
        "gender",
        "married",
        "dependents",
        "applicant_income",
        "loan_amount",
        "credit_history",
    ]
]
y = df["loan_status"]

# Pisahkan kolom teks (kategorikal) dan angka (numerik)
cat_cols = ["gender", "married"]
num_cols = ["dependents", "applicant_income", "loan_amount", "credit_history"]

preprocessor = ColumnTransformer(
    transformers=[
        ("cat", OneHotEncoder(handle_unknown="ignore"), cat_cols),
        ("num", "passthrough", num_cols),
    ]
)

model = Pipeline(
    steps=[
        ("preprocessor", preprocessor),
        ("classifier", RandomForestClassifier(n_estimators=100, random_state=42)),
    ]
)

# Bagi data latih dan uji
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# Latih model
model.fit(X_train, y_train)

# Cek akurasi
y_pred = model.predict(X_test)
print(f"Akurasi model: {accuracy_score(y_test, y_pred) * 100:.2f}%")

# Simpan model baru (menimpa file lama)
joblib.dump(model, "models/loan_model.joblib")
print("Model berhasil disimpan ke models/loan_model.joblib")