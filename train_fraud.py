"""Passo 2: dados desbalanceados, onde a acurácia engana.

Dataset: Credit Card Fraud (OpenML id 1597), cerca de 285 mil transações reais
de cartões europeus (set/2013), anonimizadas via PCA. Só ~0,17% são fraude.
Pergunta: esta transação é fraude? (positivo = fraude)
O primeiro uso baixa ~150 MB para ~/scikit_learn_data (cache).
"""

import numpy as np
from sklearn.datasets import fetch_openml
from sklearn.dummy import DummyClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, confusion_matrix, precision_score, recall_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

# 1. Dados
data = fetch_openml(data_id=1597, as_frame=True, parser="auto")
X = data.data.to_numpy()
y = (data.target.astype(str).str.strip("'") == "1").astype(int).to_numpy()
print(f"Transações: {len(y):,} | fraudes: {y.sum()} ({y.mean():.2%})\n")

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.25, stratify=y, random_state=42
)


def report(name, pred):
    tn, fp, fn, tp = confusion_matrix(y_test, pred).ravel()
    print(f"--- {name} ---")
    print(f"  Acurácia: {accuracy_score(y_test, pred):.2%}")
    print(f"  Precisão: {precision_score(y_test, pred, zero_division=0):.1%}  "
          f"| Recall: {recall_score(y_test, pred):.1%}")
    print(f"  Fraudes pegas: {tp} de {tp + fn} | alarmes falsos: {fp}\n")


# 2. Linha de base boba: sempre diz "não é fraude".
dummy = DummyClassifier(strategy="most_frequent").fit(X_train, y_train)
report("Modelo 'nunca é fraude'", dummy.predict(X_test))

# 3. Regressão logística padrão.
model = make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000))
model.fit(X_train, y_train)
proba = model.predict_proba(X_test)[:, 1]
for t in (0.5, 0.1):
    report(f"Regressão logística, limiar {t}", (proba >= t).astype(int))

# 4. Mesma regressão, mas dando peso maior para a classe rara.
balanced = make_pipeline(
    StandardScaler(), LogisticRegression(max_iter=1000, class_weight="balanced")
)
balanced.fit(X_train, y_train)
report("Regressão logística com class_weight='balanced'", balanced.predict(X_test))
