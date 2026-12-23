"""Classificador simples em dados públicos + leitura de precisão e recall.

Dataset: Breast Cancer Wisconsin (UCI), 569 exames, 30 medidas de células.
Pergunta: este tumor é maligno? (positivo = maligno)
"""

from sklearn.datasets import load_breast_cancer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import confusion_matrix, precision_score, recall_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

# 1. Dados: no sklearn 0 = maligno, 1 = benigno. Invertemos para positivo = maligno.
data = load_breast_cancer()
X, y = data.data, 1 - data.target

# 2. Separar treino e teste: o teste simula "casos novos" que o modelo nunca viu.
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.25, stratify=y, random_state=42
)

# 3. Modelo simples: regressão logística (com padronização das medidas).
model = make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000))
model.fit(X_train, y_train)

# 4. Avaliar em vários limiares de decisão ("a partir de qual probabilidade alertamos?").
proba = model.predict_proba(X_test)[:, 1]
print(f"Casos de teste: {len(y_test)} | malignos reais: {y_test.sum()}\n")

for threshold in (0.5, 0.2, 0.9):
    pred = (proba >= threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_test, pred).ravel()
    print(f"--- Limiar {threshold:.1f} ---")
    print(f"  Alertas emitidos:           {tp + fp}")
    print(f"  Alertas corretos (VP):      {tp}")
    print(f"  Alarmes falsos (FP):        {fp}")
    print(f"  Malignos não detectados(FN): {fn}")
    print(f"  Precisão: {precision_score(y_test, pred):.1%}  "
          f"(dos alertas, quantos eram reais)")
    print(f"  Recall:   {recall_score(y_test, pred):.1%}  "
          f"(dos casos reais, quantos pegamos)\n")
