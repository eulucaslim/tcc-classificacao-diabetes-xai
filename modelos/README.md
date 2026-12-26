# Treino e avaliação dos modelos

Resultados preliminares com o critério da OMS. Falta a orientadora confirmar o critério e a lista de variáveis.

| Arquivo | O que faz |
| --- | --- |
| `treinar.py` | Validação cruzada aninhada dos cinco modelos (5 partes x 3 repetições) |
| `avaliar.py` | Métricas, testes estatísticos e gráficos |
| `explicar.py` | SHAP e LIME do melhor modelo |
| `resultados/partes/` | Hiperparâmetros de cada divisão; as previsões por pessoa são geradas pelo treino e não estão no repositório |

## Como rodar

Primeiro baixe e prepare os dados, como explica o [README do dataset](../datasets/xangai-li-2026/README.md). Depois, nesta pasta:

```
pip install -r requirements.txt
python treinar.py
python treinar.py --modelos regressao_logistica xgboost --estrategia nenhuma smotenc
python avaliar.py
python explicar.py --modelo xgboost
```

O treino completo levou cerca de uma hora em 4 núcleos. Se parar, rode de novo: o que terminou não é refeito. Para testar antes, use `python treinar.py --rapido --saida teste`.

Para outro critério, gere os dados com `preparar_dados.py --criterio ada_completo` e use `--dados` e uma nova `--saida` nos comandos.

## Como ler

- **F1 macro:** média do F1 das três classes. Responder sempre "normal" dá 0,286.
- **Brier:** soma do erro quadrático das três probabilidades, de 0 a 2. Menor é melhor. Usar só a proporção das classes dá 0,397.
- **Intervalos de 95% e valores p:** corrigidos por Nadeau e Bengio, porque as divisões compartilham dados. Bonferroni em cada conjunto de comparações.
- **SVM:** a classe vem do próprio SVM e as probabilidades vêm de uma calibração feita no treino. Por isso o Brier dele não se compara diretamente ao dos outros modelos com pesos.

## Resultados preliminares

Com pesos por classe, média das 15 divisões:

| Modelo | F1 macro | Recall pré-diabetes | Recall diabetes |
| --- | --- | --- | --- |
| XGBoost | 0,481 | 34% | 34% |
| Random Forest | 0,478 | 34% | 35% |
| SVM | 0,444 | 29% | 44% |
| Regressão Logística | 0,426 | 31% | 58% |
| Árvore de Decisão | 0,371 | 40% | 50% |

Os números completos estão em [resumo.csv](resultados/resumo.csv). Os modelos ainda deixam de identificar boa parte dos casos de pré-diabetes e diabetes, e não servem para uso clínico.
