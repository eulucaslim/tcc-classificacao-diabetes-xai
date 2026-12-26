"""Calcula métricas, testes estatísticos e gráficos a partir de resultados/partes.

Uso: python avaliar.py [--saida pasta]

O melhor modelo é escolhido pelo F1 macro da validação cruzada no treino; o teste (20%)
serve só para medir. Os intervalos de 95% vêm de bootstrap das pessoas do teste.
"""
import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import LinearSegmentedColormap
from sklearn.metrics import (accuracy_score, average_precision_score,
                             balanced_accuracy_score, confusion_matrix,
                             precision_recall_fscore_support, roc_auc_score)

PASTA = Path(__file__).resolve().parent
CLASSES = ["Normal", "Pré-diabetes", "Diabetes"]
CHAVES = ["normal", "pre", "diabetes"]
NOMES = {"regressao_logistica": "Regressão Logística", "arvore_decisao": "Árvore de Decisão",
         "random_forest": "Random Forest", "svm": "SVM", "xgboost": "XGBoost",
         "comite_hard": "Comitê (Hard Voting)",
         "comite_soft": "Comitê (Soft Voting)"}
COMITES = ["comite_hard", "comite_soft"]
ESTRATEGIAS = {"nenhuma": "Sem correção", "pesos": "Pesos por classe", "smotenc": "SMOTENC"}
REFERENCIA = "regressao_logistica"
TINTA, CINZA = "#191919", "#666666"
CORES = ["#257de0", "#f47230", "#00b894"]  # normal, pré-diabetes, diabetes


def metricas(d):
    real, previsto = d["real"].to_numpy(), d["previsto"].to_numpy()
    pr, rc, f1, _ = precision_recall_fscore_support(real, previsto, labels=[0, 1, 2],
                                                    average=None, zero_division=0)
    m = {"f1_macro": f1.mean(), "acuracia_balanceada": balanced_accuracy_score(real, previsto),
         "auc_macro": np.nan, "brier": np.nan, "acuracia": accuracy_score(real, previsto)}
    for i, c in enumerate(CHAVES):
        m |= {f"recall_{c}": rc[i], f"precisao_{c}": pr[i], f"f1_{c}": f1[i]}
    p = d[["p_normal", "p_pre", "p_diabetes"]].to_numpy()
    if np.isnan(p).any():  # o Hard Voting só dá a classe, sem probabilidades
        return m
    p = p / p.sum(axis=1, keepdims=True)
    um = np.eye(3)[real]
    m["auc_macro"] = roc_auc_score(real, p, multi_class="ovr", average="macro")
    m["brier"] = ((p - um) ** 2).sum(axis=1).mean()  # soma nas 3 classes, de 0 a 2
    for i, c in enumerate(CHAVES):
        m[f"auc_pr_{c}"] = average_precision_score(um[:, i], p[:, i])
    return m


def f1_macro(real, previsto):
    """F1 macro rápido, a partir da matriz de confusão."""
    m = np.bincount(3 * real + previsto, minlength=9).reshape(3, 3)
    return (2 * np.diag(m) / np.maximum(m.sum(0) + m.sum(1), 1)).mean()


def bootstrap(previsoes, n=2000):
    """F1 macro de cada modelo em n reamostras das mesmas pessoas, mantendo as classes."""
    larga = previsoes.pivot(index="pessoa", columns=["modelo", "estrategia"], values="previsto")
    real = previsoes.drop_duplicates("pessoa").set_index("pessoa")["real"].loc[larga.index]
    real, rng = real.to_numpy(), np.random.default_rng(42)
    grupos = [np.flatnonzero(real == c) for c in range(3)]
    amostras = [np.concatenate([rng.choice(g, len(g)) for g in grupos]) for _ in range(n)]
    return pd.DataFrame({c: [f1_macro(real[i], larga[c].to_numpy()[i]) for i in amostras]
                         for c in larga.columns})


def resumir(previsoes, validacao, boot):
    linhas = []
    for (m, e), g in previsoes.groupby(["modelo", "estrategia"]):
        inf, sup = boot[(m, e)].quantile([0.025, 0.975])
        met = metricas(g)
        linhas.append({"modelo": m, "estrategia": e, **validacao[(m, e)],
                       "f1_macro": met.pop("f1_macro"), "f1_macro_ic_inf": inf,
                       "f1_macro_ic_sup": sup, **met})
    return pd.DataFrame(linhas).sort_values("f1_macro", ascending=False)


def comparar(resumo, boot, pares):
    """Diferença de F1 macro no teste, com intervalo de 95% por bootstrap pareado."""
    f1 = resumo.set_index(["modelo", "estrategia"])["f1_macro"]
    linhas = []
    for a, b in pares:
        inf, sup = (boot[a] - boot[b]).quantile([0.025, 0.975])
        linhas.append({"a": " / ".join(a), "b": " / ".join(b),
                       "diferenca_f1_macro": f1[a] - f1[b], "ic_inf": inf, "ic_sup": sup})
    return pd.DataFrame(linhas)


def limpar(ax):
    ax.spines[["top", "right", "left"]].set_visible(False)
    ax.spines["bottom"].set_color("#cccccc")
    ax.tick_params(length=0, colors=CINZA)


def grafico_f1(resumo, referencia, arquivo):
    d = resumo[resumo.estrategia == "pesos"].sort_values("f1_macro")
    fig, ax = plt.subplots(figsize=(7.5, 0.4 + 0.6 * len(d)))
    y = np.arange(len(d))
    ax.hlines(y, d.f1_macro_ic_inf, d.f1_macro_ic_sup, color=CORES[0], lw=2)
    ax.plot(d.f1_macro, y, "o", color=CORES[0], ms=9, mec="white", mew=2)
    for i, v in zip(y, d.f1_macro):
        ax.annotate(f"{v:.3f}".replace(".", ","), (v, i), xytext=(0, 9),
                    textcoords="offset points", ha="center", color=TINTA, fontsize=9)
    ax.axvline(referencia, color=CINZA, lw=1, ls="--")
    ax.annotate("Sempre a classe\nmais comum", (referencia, len(d) - 0.55), xytext=(4, 0),
                textcoords="offset points", color=CINZA, fontsize=8, va="center")
    ax.set_yticks(y, [NOMES[m] for m in d.modelo])
    ax.set_ylim(-0.5, len(d) - 0.3)
    ax.xaxis.set_major_formatter(lambda v, _: f"{v:.2f}".replace(".", ","))
    ax.set_xlabel("F1 macro no teste (20%) e intervalo de 95%", color=CINZA)
    limpar(ax)
    ax.tick_params(axis="y", labelcolor=TINTA)
    fig.savefig(arquivo, dpi=200, bbox_inches="tight")
    plt.close(fig)


def grafico_recall(resumo, arquivo):
    d = resumo[resumo.estrategia == "pesos"]
    fig, ax = plt.subplots(figsize=(1.5 * len(d), 3.6))
    for i, (c, nome) in enumerate(zip(CHAVES, CLASSES)):
        x = np.arange(len(d)) + (i - 1) * 0.27
        b = ax.bar(x, d[f"recall_{c}"], 0.25, color=CORES[i], label=nome)
        ax.bar_label(b, [f"{v:.0%}" for v in d[f"recall_{c}"]], fontsize=8, color=TINTA, padding=2)
    ax.set_xticks(range(len(d)), [NOMES[m].replace("Regressão ", "Regressão\n")
                                 .replace("Árvore de ", "Árvore de\n")
                                 .replace("Comitê ", "Comitê\n")
                                 for m in d.modelo])
    ax.set_yticks([])
    ax.set_ylabel("Recall (casos reais encontrados)", color=CINZA)
    ax.legend(frameon=False, ncols=3, loc="lower center", bbox_to_anchor=(0.5, 1), fontsize=9)
    limpar(ax)
    ax.tick_params(axis="x", labelcolor=TINTA)
    fig.savefig(arquivo, dpi=200, bbox_inches="tight")
    plt.close(fig)


def grafico_confusao(previsoes, modelo, arquivo):
    """Pessoas do teste e, entre parênteses, a porcentagem da classe real."""
    d = previsoes[(previsoes.modelo == modelo) & (previsoes.estrategia == "pesos")]
    n = confusion_matrix(d.real, d.previsto, labels=[0, 1, 2])
    m = n / n.sum(axis=1, keepdims=True)
    fig, ax = plt.subplots(figsize=(4.8, 4))
    ax.imshow(m, cmap=LinearSegmentedColormap.from_list("azul", ["#ffffff", "#84b9f3", "#0f4a96"]),
              vmin=0, vmax=1)
    for i in range(3):
        for j in range(3):
            ax.text(j, i, f"{n[i, j]}\n({m[i, j]:.0%})", ha="center", va="center", fontsize=12,
                    color="white" if m[i, j] > 0.6 else TINTA)
    ax.set_xticks(range(3), CLASSES)
    ax.set_yticks(range(3), CLASSES)
    ax.set_xlabel("Classe prevista", color=CINZA)
    ax.set_ylabel("Classe real", color=CINZA)
    ax.set_title(f"{NOMES[modelo]}: {len(d)} pessoas do teste", color=TINTA, fontsize=11)
    ax.tick_params(length=0)
    ax.spines[:].set_visible(False)
    fig.savefig(arquivo, dpi=200, bbox_inches="tight")
    plt.close(fig)


def matrizes_csv(previsoes, arquivo):
    """Contagens no teste, para todos os modelos."""
    linhas = []
    for (modelo, estrategia), g in previsoes.groupby(["modelo", "estrategia"]):
        m = confusion_matrix(g.real, g.previsto, labels=[0, 1, 2])
        for i, c in enumerate(CHAVES):
            linhas.append({"modelo": modelo, "estrategia": estrategia, "classe_real": c,
                           **{f"previsto_{k}": m[i, j] for j, k in enumerate(CHAVES)}})
    pd.DataFrame(linhas).to_csv(arquivo, index=False)


def main():
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--saida", type=Path, default=PASTA / "resultados_ada")
    saida = p.parse_args().saida
    partes = sorted((saida / "partes").glob("*.csv"))
    previsoes = pd.concat([pd.read_csv(f) for f in partes], ignore_index=True)
    validacao = {}
    for f in partes:
        j = json.loads(f.with_suffix(".json").read_text())
        validacao[(j["modelo"], j["estrategia"])] = {
            k: j[k] for k in ("f1_macro_validacao", "f1_macro_validacao_dp")}
    boot = bootstrap(previsoes)
    resumo = resumir(previsoes, validacao, boot)
    resumo.to_csv(saida / "resumo.csv", index=False, float_format="%.4f")

    com_pesos = resumo[resumo.estrategia == "pesos"]
    melhor = com_pesos.loc[com_pesos.f1_macro_validacao.idxmax(), "modelo"]
    pares = [((m, "pesos"), (REFERENCIA, "pesos")) for m in com_pesos.modelo if m != REFERENCIA]
    pares += [((melhor, "pesos"), (m, "pesos")) for m in com_pesos.modelo
              if m not in (melhor, REFERENCIA)]
    # Cada comitê contra os modelos individuais, sem repetir pares.
    pares += [((c, "pesos"), (m, "pesos")) for c in COMITES if c in set(com_pesos.modelo)
              for m in com_pesos.modelo if m not in COMITES + [REFERENCIA, melhor]
              and c != melhor]
    comparacao = comparar(resumo, boot, pares)
    comparacao.to_csv(saida / "comparacao_modelos.csv", index=False, float_format="%.4f")
    completos = [m for m, g in resumo.groupby("modelo") if len(g) == 3]
    pares = [((m, a), (m, b)) for m in completos
             for a, b in [("pesos", "nenhuma"), ("smotenc", "nenhuma"), ("pesos", "smotenc")]]
    if pares:
        desb = comparar(resumo, boot, pares)
        desb.to_csv(saida / "comparacao_desbalanceamento.csv", index=False, float_format="%.4f")
        print(desb.round(3).to_string(index=False))

    # Ranking dos modelos, com precision, recall e F1 por classe.
    colunas = ["f1_macro", "f1_macro_ic_inf", "f1_macro_ic_sup", "f1_macro_validacao"]
    colunas += [f"{m}_{c}" for c in CHAVES for m in ("precisao", "recall", "f1")]
    ranking = com_pesos[["modelo"] + colunas].copy()
    ranking.insert(0, "posicao", range(1, len(ranking) + 1))
    ranking.to_csv(saida / "ranking_modelos.csv", index=False, float_format="%.4f")

    # F1 macro de quem responde sempre a classe mais comum.
    maior = previsoes.drop_duplicates("pessoa")["real"].value_counts(normalize=True).max()
    referencia = 2 * maior / (1 + maior) / 3

    grafico_f1(resumo, referencia, saida / "f1_macro.png")
    grafico_recall(resumo, saida / "recall_por_classe.png")
    individuais = com_pesos[~com_pesos.modelo.isin(COMITES)]
    individual = individuais.loc[individuais.f1_macro_validacao.idxmax(), "modelo"]
    grafico_confusao(previsoes, individual, saida / "matriz_confusao.png")
    for m in COMITES:
        if m in set(com_pesos.modelo):
            grafico_confusao(previsoes, m, saida / f"matriz_confusao_{m}.png")
    matrizes_csv(previsoes, saida / "matrizes_confusao.csv")
    print(resumo.drop(columns=[c for c in resumo if c.startswith("auc_pr")])
          .round(3).T.to_string())
    print(comparacao.round(3).to_string(index=False))
    print(f"Melhor na validação: {melhor}. Sempre a classe mais comum: F1 {referencia:.3f}")


if __name__ == "__main__":
    main()
