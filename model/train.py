"""Train the placement model and save it with metadata."""
import json, datetime, joblib, numpy as np, pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, f1_score

FEATURES = ["cgpa", "internships", "projects", "communication", "certifications"]
rng = np.random.default_rng(42); n = 1500
df = pd.DataFrame({
    "cgpa": np.clip(rng.normal(7.2, 1.0, n), 4, 10).round(2),
    "internships": rng.poisson(1, n).clip(0, 5),
    "projects": rng.poisson(2, n).clip(0, 8),
    "communication": np.clip(rng.normal(6.5, 1.5, n), 1, 10).round(1),
    "certifications": rng.poisson(1.5, n).clip(0, 6),
})
score = (0.9 * (df.cgpa - 7) + 0.6 * df.internships + 0.3 * df.projects
         + 0.4 * (df.communication - 6) + 0.2 * df.certifications + rng.normal(0, 1, n))
df["placed"] = (score > 1.2).astype(int)

X_tr, X_te, y_tr, y_te = train_test_split(df[FEATURES], df["placed"], test_size=0.2, random_state=42, stratify=df["placed"])
model = Pipeline([("scale", StandardScaler()),
                  ("model", RandomForestClassifier(n_estimators=150, max_depth=6, random_state=42))]).fit(X_tr, y_tr)
pred = model.predict(X_te)

joblib.dump(model, "model/placement_model.joblib")
json.dump({"name": "placement_predictor", "version": "1.0.0", "features": FEATURES,
           "accuracy": round(accuracy_score(y_te, pred), 3), "f1": round(f1_score(y_te, pred), 3),
           "trained_at": datetime.datetime.now().isoformat(timespec="seconds")},
          open("model/metadata.json", "w"), indent=2)
print("✅ Model saved. Metrics:", round(accuracy_score(y_te, pred), 3), round(f1_score(y_te, pred), 3))
