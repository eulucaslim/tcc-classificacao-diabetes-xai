# Treino e avaliação dos modelos

Classificação em normal, pré-diabetes e diabetes com 70% dos dados para treino e 30% para teste.

**Critério:** pré-diabetes com glicose em jejum de 100 a 125 mg/dL ou HbA1c de 5,7% a 6,4%; diabetes a partir de 126 mg/dL ou 6,5%, ou com diagnóstico anterior.

| Arquivo | O que faz |
| --- | --- |
| `treinar.py` | Treina os cinco modelos em 70% dos dados e prevê os 30% de teste |
| `comite.py` | Aprendizado em Comitê: Hard e Soft Voting com os cinco modelos |
| `avaliar.py` | Precision, recall, F1, matriz de confusão, ranking e gráficos |
| `explicar.py` | SHAP (ranking das variáveis) e LIME |
| `resultados_ada_70_30/` | **Resultados principais**, sem glicose e HbA1c nas entradas |
| `resultados_ada_70_30_vazamento/` | Cenário de comparação, com glicose e HbA1c nas entradas |
| `resultados_ada/` e `resultados_ada_vazamento/` | Rodada anterior, com 80% para treino e 20% para teste |
| `resultados/` | Primeira rodada, com o critério da OMS e validação cruzada repetida (código no commit `ae4549b`) |

As previsões por pessoa são geradas pelo treino e não estão no repositório.

## Resultados no teste (1.777 pessoas)

O treino usa 4.145 pessoas. O Random Forest teve o maior F1 macro no teste. Na validação cruzada do treino, o comitê com Hard Voting ficou um pouco à frente (0,484 contra 0,479), mas a diferença entre os dois no teste não é clara. Todos usam pesos por classe.

| Posição | Modelo | F1 macro | IC 95% | Recall pré-diabetes | Recall diabetes |
| --- | --- | --- | --- | --- | --- |
| 1 | Random Forest | 0,501 | 0,468 a 0,533 | 66% | 27% |
| 2 | Comitê (Hard Voting) | 0,488 | 0,458 a 0,517 | 57% | 31% |
| 3 | XGBoost | 0,473 | 0,443 a 0,502 | 60% | 22% |
| 4 | SVM | 0,464 | 0,435 a 0,493 | 55% | 27% |
| 5 | Comitê (Soft Voting) | 0,458 | 0,430 a 0,486 | 58% | 23% |
| 6 | Regressão Logística | 0,421 | 0,401 a 0,441 | 33% | 69% |
| 7 | Árvore de Decisão | 0,377 | 0,354 a 0,400 | 37% | 41% |

Random Forest por classe:

| Classe | Precision | Recall | F1 | Pessoas no teste |
| --- | --- | --- | --- | --- |
| Normal | 0,595 | 0,553 | 0,573 | 745 |
| Pré-diabetes | 0,610 | 0,658 | 0,633 | 924 |
| Diabetes | 0,333 | 0,269 | 0,297 | 108 |

![Matriz de confusão do Random Forest](resultados_ada_70_30/matriz_confusao.png)

Há uma matriz de confusão para cada modelo em `resultados_ada_70_30/`, e as métricas por classe de todos estão em [resumo.csv](resultados_ada_70_30/resumo.csv).

### Aprendizado em Comitê

O comitê junta os cinco modelos com `VotingClassifier`, com um voto de peso igual para cada um e os mesmos hiperparâmetros dos modelos individuais.

- **Hard Voting:** vence a classe com mais votos. Houve empate em 67 das 1.777 pessoas; nesse caso, o scikit-learn escolhe a primeira classe na ordem normal, pré-diabetes, diabetes.
- **Soft Voting:** vence a classe com a maior média das probabilidades. As do SVM são calibradas só com os dados de treino.

| Classe | Hard: precision | Hard: recall | Hard: F1 | Soft: precision | Soft: recall | Soft: F1 |
| --- | --- | --- | --- | --- | --- | --- |
| Normal | 0,573 | 0,599 | 0,585 | 0,560 | 0,564 | 0,562 |
| Pré-diabetes | 0,607 | 0,573 | 0,589 | 0,586 | 0,581 | 0,584 |
| Diabetes | 0,268 | 0,315 | 0,289 | 0,225 | 0,231 | 0,228 |

O Soft Voting ficou abaixo do Random Forest: diferença de F1 macro de -0,043, com intervalo de 95% de -0,068 a -0,017.

### O que mudou em relação a 80/20

| Modelo | F1 macro com 80/20 | F1 macro com 70/30 |
| --- | --- | --- |
| Random Forest | 0,526 | 0,501 |
| Comitê (Soft Voting) | 0,521 | 0,458 |
| Comitê (Hard Voting) | 0,511 | 0,488 |
| XGBoost | 0,493 | 0,473 |
| SVM | 0,466 | 0,464 |
| Regressão Logística | 0,417 | 0,421 |
| Árvore de Decisão | 0,332 | 0,377 |

As pessoas do teste não são as mesmas nas duas divisões, então a diferença mistura o efeito do treino menor com o do sorteio.

### Limitações

O valor do teste depende de uma única divisão e de só 108 pessoas com diabetes. Os modelos não servem para uso clínico.

## Por que glicose e HbA1c ficam fora das entradas

Elas definem a classe. Quando entram no modelo, ele só reaprende a regra: a Árvore de Decisão chega a F1 macro de 0,998, o XGBoost, a 0,998, e o Random Forest, a 0,997. Isso é vazamento do rótulo, e não desempenho.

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
python treinar.py --dados $D --saida resultados_ada_70_30_vazamento
python avaliar.py --saida resultados_ada_70_30_vazamento
python explicar.py --modelo xgboost --dados $D --saida resultados_ada_70_30_vazamento
```

O primeiro treino levou cerca de 7 minutos em 4 núcleos. Se parar, rode de novo: o que terminou não é refeito.

Para outra divisão, passe `--teste` a `treinar.py`, `comite.py` e `explicar.py`, sempre com outra pasta em `--saida`. `--teste 0.2` corresponde à rodada de 80/20.

## Como ler

- **Divisão:** estratificada por classe, com semente fixa. Os hiperparâmetros são escolhidos por validação cruzada de 5 partes só no treino.
- **F1 macro:** média do F1 das três classes. Responder sempre a classe mais comum dá 0,228.
- **Intervalos de 95%:** bootstrap das pessoas do teste. Não incluem a variação de treinar com outra divisão.
- **Brier:** soma do erro quadrático das três probabilidades, de 0 a 2. Menor é melhor.
- **SVM:** a classe vem do próprio SVM, e as probabilidades, de uma calibração feita no treino.
