"""Passo 3: escolher o limiar pelo custo para o negócio, não pela métrica.

Mesmo dataset do passo 2 (Credit Card Fraud, OpenML 1597).
Custos de exemplo, ajuste para a realidade do negócio:
  - fraude que passa (falso negativo): R$ 500
  - alarme falso (falso positivo): R$ 10 (revisão + atrito com o cliente)

O limiar é escolhido num conjunto de validação separado; o teste só é usado
no fim, para medir o custo do limiar escolhido em casos nunca vistos.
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

# 50% treino, 25% validação (escolher o limiar), 25% teste (medir no fim).
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.25, stratify=y, random_state=42
)
X_train, X_val, y_train, y_val = train_test_split(
    X_train, y_train, test_size=1 / 3, stratify=y_train, random_state=42
)
model = make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000))
model.fit(X_train, y_train)

THRESHOLDS = [0.9, 0.7, 0.5, 0.3, 0.2, 0.1, 0.05, 0.02, 0.01, 0.005, 0.001]


def evaluate(name, X_part, y_part):
    """Imprime a tabela de custos por limiar e devolve {limiar: custo}."""
    proba = model.predict_proba(X_part)[:, 1]
    print(f"=== {name}: {len(y_part):,} transações, {y_part.sum()} fraudes ===")
    print(f"Sem modelo (nenhum alerta): R$ {y_part.sum() * COST_FN:,}")
    print(f"{'Limiar':>7} {'Pegas':>6} {'Perdidas':>9} {'Alarmes':>8} "
          f"{'Precisão':>9} {'Recall':>7} {'Custo total':>13}")
    costs = {}
    for t in THRESHOLDS:
        tn, fp, fn, tp = confusion_matrix(y_part, (proba >= t).astype(int)).ravel()
        costs[t] = fn * COST_FN + fp * COST_FP
        precision = tp / (tp + fp) if tp + fp else 0
        print(f"{t:>7} {tp:>6} {fn:>9} {fp:>8} {precision:>9.1%} "
              f"{tp / (tp + fn):>7.1%} {f'R$ {costs[t]:,}':>13}")
    print()
    return costs


print(f"Custos: fraude perdida R$ {COST_FN} | alarme falso R$ {COST_FP}\n")

# 1. Escolher o limiar olhando SÓ a validação.
val_costs = evaluate("Validação", X_val, y_val)
best_t = min(val_costs, key=val_costs.get)
print(f"Limiar escolhido na validação: {best_t} (custo R$ {val_costs[best_t]:,})\n")

# 2. Medir no teste, que não participou de nenhuma escolha.
test_costs = evaluate("Teste", X_test, y_test)
oracle_t = min(test_costs, key=test_costs.get)
print(f"Custo no teste com o limiar escolhido ({best_t}): R$ {test_costs[best_t]:,}")
print(f"Custo no teste com o limiar padrão (0.5):      R$ {test_costs[0.5]:,}")
print(f"(Melhor limiar 'olhando a resposta' no teste: {oracle_t}, "
      f"R$ {test_costs[oracle_t]:,}; não vale como estimativa)")
