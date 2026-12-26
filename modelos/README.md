# Treino e avaliação dos modelos

Classificação em normal, pré-diabetes e diabetes com 80% dos dados para treino e 20% para teste.

**Critério:** pré-diabetes com glicose em jejum de 100 a 125 mg/dL ou HbA1c de 5,7% a 6,4%; diabetes a partir de 126 mg/dL ou 6,5%, ou com diagnóstico anterior.

| Arquivo | O que faz |
| --- | --- |
| `treinar.py` | Treina os cinco modelos em 80% dos dados e prevê os 20% de teste |
| `comite.py` | Aprendizado em Comitê: Hard e Soft Voting com os cinco modelos |
| `avaliar.py` | Precision, recall, F1, matriz de confusão, ranking e gráficos |
| `explicar.py` | SHAP (ranking das variáveis) e LIME |
| `resultados_ada/` | **Resultados principais**, sem glicose e HbA1c nas entradas |
| `resultados_ada_vazamento/` | Cenário de comparação, com glicose e HbA1c nas entradas |
| `resultados/` | Rodada anterior, com o critério da OMS e validação cruzada repetida (código no commit `ae4549b`) |

As previsões por pessoa são geradas pelo treino e não estão no repositório.

## Resultados no teste (1.185 pessoas)

O Random Forest teve o maior F1 macro no teste, e o comitê com Soft Voting, o maior na validação cruzada do treino (0,483 contra 0,477). A diferença entre os dois no teste não é clara. Todos usam pesos por classe.

| Posição | Modelo | F1 macro | IC 95% | Recall pré-diabetes | Recall diabetes |
| --- | --- | --- | --- | --- | --- |
| 1 | Random Forest | 0,526 | 0,486 a 0,565 | 66% | 32% |
| 2 | Comitê (Soft Voting) | 0,521 | 0,483 a 0,560 | 62% | 38% |
| 3 | Comitê (Hard Voting) | 0,511 | 0,475 a 0,548 | 55% | 43% |
| 4 | XGBoost | 0,493 | 0,455 a 0,531 | 59% | 31% |
| 5 | SVM | 0,466 | 0,429 a 0,502 | 53% | 29% |
| 6 | Regressão Logística | 0,417 | 0,391 a 0,442 | 32% | 71% |
| 7 | Árvore de Decisão | 0,332 | 0,309 a 0,354 | 15% | 65% |

Random Forest por classe:

| Classe | Precision | Recall | F1 | Pessoas no teste |
| --- | --- | --- | --- | --- |
| Normal | 0,599 | 0,567 | 0,583 | 497 |
| Pré-diabetes | 0,618 | 0,659 | 0,638 | 616 |
| Diabetes | 0,404 | 0,319 | 0,357 | 72 |

![Matriz de confusão do Random Forest](resultados_ada/matriz_confusao.png)

### Aprendizado em Comitê

O comitê junta os cinco modelos com `VotingClassifier`, com um voto de peso igual para cada um e os mesmos hiperparâmetros dos modelos individuais.

- **Hard Voting:** vence a classe com mais votos. Houve empate em 65 das 1.185 pessoas; nesse caso, o scikit-learn escolhe a primeira classe na ordem normal, pré-diabetes, diabetes.
- **Soft Voting:** vence a classe com a maior média das probabilidades. As do SVM são calibradas só com os dados de treino.

| Classe | Hard: precision | Hard: recall | Hard: F1 | Soft: precision | Soft: recall | Soft: F1 |
| --- | --- | --- | --- | --- | --- | --- |
| Normal | 0,569 | 0,620 | 0,593 | 0,593 | 0,588 | 0,590 |
| Pré-diabetes | 0,621 | 0,547 | 0,582 | 0,623 | 0,619 | 0,621 |
| Diabetes | 0,307 | 0,431 | 0,358 | 0,333 | 0,375 | 0,353 |

Matrizes de confusão: [Hard Voting](resultados_ada/matriz_confusao_comite_hard.png) e [Soft Voting](resultados_ada/matriz_confusao_comite_soft.png).

### Limitações

Na validação cruzada do treino, o F1 macro do Random Forest foi 0,477. O valor do teste depende de uma única divisão e de só 72 pessoas com diabetes. Os modelos não servem para uso clínico.

## Por que glicose e HbA1c ficam fora das entradas

Elas definem a classe. Quando entram no modelo, ele só reaprende a regra: a Árvore de Decisão chega a F1 macro de 1,000, e o Random Forest e o XGBoost, a 0,995. Isso é vazamento do rótulo, e não desempenho.

## Como rodar

Baixe e prepare os dados, como explica o [README do dataset](../datasets/xangai-li-2026/README.md). Depois, nesta pasta:

```
pip install -r requirements.txt
python treinar.py
python treinar.py --modelos regressao_logistica random_forest xgboost --estrategia nenhuma smotenc
python comite.py
python avaliar.py
python explicar.py --modelo random_forest
```

Cenário com vazamento:

```
D=../datasets/xangai-li-2026/preparado/dados_ada_jejum_hba1c_com_glicemia.csv
python treinar.py --dados $D --saida resultados_ada_vazamento
python avaliar.py --saida resultados_ada_vazamento
python explicar.py --modelo xgboost --dados $D --saida resultados_ada_vazamento
```

O primeiro treino levou cerca de 7 minutos em 4 núcleos. Se parar, rode de novo: o que terminou não é refeito.

## Como ler

- **Divisão:** estratificada por classe, com semente fixa. Os hiperparâmetros são escolhidos por validação cruzada de 5 partes só no treino.
- **F1 macro:** média do F1 das três classes. Responder sempre a classe mais comum dá 0,228.
- **Intervalos de 95%:** bootstrap das pessoas do teste. Não incluem a variação de treinar com outra divisão.
- **Brier:** soma do erro quadrático das três probabilidades, de 0 a 2. Menor é melhor.
- **SVM:** a classe vem do próprio SVM, e as probabilidades, de uma calibração feita no treino.
