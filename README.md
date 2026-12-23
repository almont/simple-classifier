# simple-classifier

Três passos curtos para treinar um classificador em dados públicos e entender
precisão, recall e como escolher o limiar de decisão pelo custo para o negócio.

## Como rodar

Requer [uv](https://docs.astral.sh/uv/).

```bash
uv sync
uv run python train.py         # passo 1
uv run python train_fraud.py   # passo 2
uv run python train_cost.py    # passo 3
```

Os passos 2 e 3 baixam o dataset de fraude (~150 MB) na primeira execução e o
guardam em `~/scikit_learn_data`.

## Os passos

| Arquivo | Dados | O que mostra |
|---|---|---|
| `train.py` | Breast Cancer Wisconsin (UCI, já vem no scikit-learn) | Precisão e recall, e como o limiar troca uma pela outra |
| `train_fraud.py` | Credit Card Fraud (OpenML 1597), 0,17% de fraudes | Com eventos raros a acurácia engana: "nunca é fraude" acerta 99,83% |
| `train_cost.py` | O mesmo de fraude | Escolhe o limiar que minimiza o custo (fraude perdida R$ 500, alarme falso R$ 10) na validação e mede no teste |

Todos usam regressão logística. Os resultados se repetem a cada execução, porque
as divisões de dados usam `random_state` fixo.

## Em uma frase cada

- **Precisão:** quando o sistema dá um alerta, quantas vezes ele está certo?
- **Recall:** dos casos reais, quantos o sistema pegou?
- **Limiar:** a sensibilidade do alarme. A escolha certa depende de quanto custa
  cada tipo de erro, e não de uma métrica isolada.

## Resultado do passo 3

No conjunto de teste, o limiar escolhido na validação (0,02) custou R$ 9.790,
contra R$ 22.150 do limiar padrão (0,5) e R$ 61.500 sem modelo nenhum. Para
testar outros custos, mude `COST_FN` e `COST_FP` no topo de `train_cost.py`.
