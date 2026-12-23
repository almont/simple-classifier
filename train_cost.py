"""Passo 3: escolher o limiar pelo custo para o negócio, não pela métrica.

Mesmo dataset do passo 2 (Credit Card Fraud, OpenML 1597).
Custos de exemplo, ajuste para a realidade do negócio:
  - fraude que passa (falso negativo): R$ 500
  - alarme falso (falso positivo): R$ 10 (revisão + atrito com o cliente)
"""

import numpy as np
from sklearn.datasets import fetch_openml
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import confusion_matrix
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

COST_FN = 500  # fraude não detectada
COST_FP = 10   # alarme falso

data = fetch_openml(data_id=1597, as_frame=True, parser="auto")
X = data.data.to_numpy()
y = (data.target.astype(str).str.strip("'") == "1").astype(int).to_numpy()

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.25, stratify=y, random_state=42
)
model = make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000))
model.fit(X_train, y_train)
proba = model.predict_proba(X_test)[:, 1]

print(f"Custos: fraude perdida R$ {COST_FN} | alarme falso R$ {COST_FP}")
print(f"Sem modelo (nenhum alerta): R$ {y_test.sum() * COST_FN:,}\n")
print(f"{'Limiar':>7} {'Pegas':>6} {'Perdidas':>9} {'Alarmes':>8} "
      f"{'Precisão':>9} {'Recall':>7} {'Custo total':>13}")

results = []
for t in [0.9, 0.7, 0.5, 0.3, 0.2, 0.1, 0.05, 0.02, 0.01, 0.005, 0.001]:
    tn, fp, fn, tp = confusion_matrix(y_test, (proba >= t).astype(int)).ravel()
    cost = fn * COST_FN + fp * COST_FP
    results.append((cost, t))
    precision = tp / (tp + fp) if tp + fp else 0
    print(f"{t:>7} {tp:>6} {fn:>9} {fp:>8} {precision:>9.1%} "
          f"{tp / (tp + fn):>7.1%} {f'R$ {cost:,}':>13}")

best_cost, best_t = min(results)
print(f"\nMelhor limiar para estes custos: {best_t} (custo R$ {best_cost:,})")
