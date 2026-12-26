"""Calcula métricas, testes estatísticos e gráficos a partir de resultados/partes.

Uso: python avaliar.py [--saida pasta]
"""
import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import LinearSegmentedColormap
from scipy import stats
from sklearn.metrics import (accuracy_score, average_precision_score,
                             balanced_accuracy_score, confusion_matrix,
                             precision_recall_fscore_support, roc_auc_score)

PASTA = Path(__file__).resolve().parent
CLASSES = ["Normal", "Pré-diabetes", "Diabetes"]
CHAVES = ["normal", "pre", "diabetes"]
NOMES = {"regressao_logistica": "Regressão Logística", "arvore_decisao": "Árvore de Decisão",
         "random_forest": "Random Forest", "svm": "SVM", "xgboost": "XGBoost"}
ESTRATEGIAS = {"nenhuma": "Sem correção", "pesos": "Pesos por classe", "smotenc": "SMOTENC"}
REFERENCIA = "regressao_logistica"
TINTA, CINZA = "#191919", "#666666"
CORES = ["#257de0", "#f47230", "#00b894"]  # normal, pré-diabetes, diabetes


def metricas(d):
    real, previsto = d["real"].to_numpy(), d["previsto"].to_numpy()
    p = d[["p_normal", "p_pre", "p_diabetes"]].to_numpy()
    p = p / p.sum(axis=1, keepdims=True)
    um = np.eye(3)[real]
    pr, rc, f1, _ = precision_recall_fscore_support(real, previsto, labels=[0, 1, 2],
                                                    average=None, zero_division=0)
    m = {"f1_macro": f1.mean(), "acuracia_balanceada": balanced_accuracy_score(real, previsto),
         "auc_macro": roc_auc_score(real, p, multi_class="ovr", average="macro"),
         "brier": ((p - um) ** 2).sum(axis=1).mean(),  # soma nas 3 classes, de 0 a 2
         "acuracia": accuracy_score(real, previsto)}
    for i, c in enumerate(CHAVES):
        m |= {f"recall_{c}": rc[i], f"precisao_{c}": pr[i], f"f1_{c}": f1[i],
              f"auc_pr_{c}": average_precision_score(um[:, i], p[:, i])}
    return m


def t_corrigido(dif, prop=1 / 4):
    """Nadeau e Bengio: prop = tamanho do teste / tamanho do treino."""
    ep = np.sqrt(dif.var(ddof=1) * (1 / len(dif) + prop))
    return ep, 2 * stats.t.sf(abs(dif.mean() / ep), len(dif) - 1)


def resumir(partes):
    linhas = []
    for (e, m), g in partes.groupby(["estrategia", "modelo"]):
        linha = {"modelo": m, "estrategia": e, "divisoes": len(g)}
        for c in g.columns[4:]:
            v = g[c].to_numpy()
            margem = stats.t.ppf(0.975, len(v) - 1) * t_corrigido(v)[0]
            linha |= {c: v.mean(), f"{c}_dp": v.std(ddof=1),
                      f"{c}_ic_inf": v.mean() - margem, f"{c}_ic_sup": v.mean() + margem}
        linhas.append(linha)
    return pd.DataFrame(linhas).sort_values("f1_macro", ascending=False)


def comparar(partes, pares):
    """pares: lista de ((modelo, estrategia), (modelo, estrategia)). Bonferroni no conjunto."""
    t = partes.set_index(["modelo", "estrategia", "repeticao", "parte"])["f1_macro"]
    linhas = []
    for a, b in pares:
        dif = (t[a] - t[b]).to_numpy()
        p = t_corrigido(dif)[1]
        linhas.append({"a": " / ".join(a), "b": " / ".join(b), "diferenca_f1_macro": dif.mean(),
                       "p": p, "p_bonferroni": min(1, p * len(pares))})
    return pd.DataFrame(linhas)


def limpar(ax):
    ax.spines[["top", "right", "left"]].set_visible(False)
    ax.spines["bottom"].set_color("#cccccc")
    ax.tick_params(length=0, colors=CINZA)


def grafico_f1(resumo, arquivo):
    d = resumo[resumo.estrategia == "pesos"].sort_values("f1_macro")
    fig, ax = plt.subplots(figsize=(7.5, 3.4))
    y = np.arange(len(d))
    ax.hlines(y, d.f1_macro_ic_inf, d.f1_macro_ic_sup, color=CORES[0], lw=2)
    ax.plot(d.f1_macro, y, "o", color=CORES[0], ms=9, mec="white", mew=2)
    for i, v in zip(y, d.f1_macro):
        ax.annotate(f"{v:.3f}".replace(".", ","), (v, i), xytext=(0, 9),
                    textcoords="offset points", ha="center", color=TINTA, fontsize=9)
    ax.axvline(0.286, color=CINZA, lw=1, ls="--")
    ax.text(0.289, len(d) - 0.55, 'Sempre "normal"', color=CINZA, fontsize=8, va="center")
    ax.set_yticks(y, [NOMES[m] for m in d.modelo])
    ax.set_ylim(-0.5, len(d) - 0.3)
    ax.xaxis.set_major_formatter(lambda v, _: f"{v:.2f}".replace(".", ","))
    ax.set_xlabel("F1 macro (média das 15 divisões e intervalo de 95%)", color=CINZA)
    limpar(ax)
    ax.tick_params(axis="y", labelcolor=TINTA)
    fig.savefig(arquivo, dpi=200, bbox_inches="tight")
    plt.close(fig)


def grafico_recall(resumo, arquivo):
    d = resumo[resumo.estrategia == "pesos"]
    fig, ax = plt.subplots(figsize=(7.5, 3.6))
    for i, (c, nome) in enumerate(zip(CHAVES, CLASSES)):
        x = np.arange(len(d)) + (i - 1) * 0.27
        b = ax.bar(x, d[f"recall_{c}"], 0.25, color=CORES[i], label=nome)
        ax.bar_label(b, [f"{v:.0%}" for v in d[f"recall_{c}"]], fontsize=8, color=TINTA, padding=2)
    ax.set_xticks(range(len(d)), [NOMES[m].replace("Regressão ", "Regressão\n").replace("Árvore de ", "Árvore de\n")
                                 for m in d.modelo])
    ax.set_yticks([])
    ax.set_ylabel("Recall (casos reais encontrados)", color=CINZA)
    ax.legend(frameon=False, ncols=3, loc="lower center", bbox_to_anchor=(0.5, 1), fontsize=9)
    limpar(ax)
    ax.tick_params(axis="x", labelcolor=TINTA)
    fig.savefig(arquivo, dpi=200, bbox_inches="tight")
    plt.close(fig)


def grafico_confusao(previsoes, modelo, arquivo):
    """Percentual por linha, somando as 3 repetições."""
    d = previsoes[(previsoes.modelo == modelo) & (previsoes.estrategia == "pesos")]
    m = confusion_matrix(d.real, d.previsto, normalize="true")
    fig, ax = plt.subplots(figsize=(4.8, 4))
    ax.imshow(m, cmap=LinearSegmentedColormap.from_list("azul", ["#ffffff", "#84b9f3", "#0f4a96"]),
              vmin=0, vmax=1)
    for i in range(3):
        for j in range(3):
            ax.text(j, i, f"{m[i, j]:.0%}", ha="center", va="center", fontsize=13,
                    color="white" if m[i, j] > 0.6 else TINTA)
    ax.set_xticks(range(3), CLASSES)
    ax.set_yticks(range(3), CLASSES)
    ax.set_xlabel("Classe prevista", color=CINZA)
    ax.set_ylabel("Classe real", color=CINZA)
    ax.set_title(f"{NOMES[modelo]}, com pesos por classe", color=TINTA, fontsize=11)
    ax.tick_params(length=0)
    ax.spines[:].set_visible(False)
    fig.savefig(arquivo, dpi=200, bbox_inches="tight")
    plt.close(fig)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--saida", type=Path, default=PASTA / "resultados")
    saida = p.parse_args().saida
    previsoes = pd.concat([pd.read_csv(f) for f in sorted((saida / "partes").glob("*.csv"))])
    chaves = ["modelo", "estrategia", "repeticao", "parte"]
    partes = pd.DataFrame([dict(zip(chaves, k)) | metricas(g)
                           for k, g in previsoes.groupby(chaves)])
    resumo = resumir(partes)
    partes.to_csv(saida / "metricas_por_divisao.csv", index=False, float_format="%.4f")
    resumo.to_csv(saida / "resumo.csv", index=False, float_format="%.4f")

    com_pesos = resumo[resumo.estrategia == "pesos"]
    outros = [m for m in com_pesos.modelo if m != REFERENCIA]
    modelos = comparar(partes, [((m, "pesos"), (REFERENCIA, "pesos")) for m in outros])
    modelos.to_csv(saida / "comparacao_modelos.csv", index=False, float_format="%.4f")
    completos = [m for m, g in partes.groupby("modelo") if g.estrategia.nunique() == 3]
    pares = [((m, e), (m, "nenhuma")) for m in completos for e in ("pesos", "smotenc")]
    pares += [((m, "pesos"), (m, "smotenc")) for m in completos]
    if pares:
        comparar(partes, pares).to_csv(saida / "comparacao_desbalanceamento.csv",
                                       index=False, float_format="%.4f")

    grafico_f1(resumo, saida / "f1_macro.png")
    grafico_recall(resumo, saida / "recall_por_classe.png")
    grafico_confusao(previsoes, com_pesos.iloc[0].modelo, saida / "matriz_confusao.png")
    print(resumo[["modelo", "estrategia", "divisoes", "f1_macro", "f1_macro_ic_inf",
                  "f1_macro_ic_sup", "acuracia_balanceada", "auc_macro", "brier", "acuracia",
                  "recall_normal", "recall_pre", "recall_diabetes", "precisao_pre",
                  "precisao_diabetes", "f1_pre", "f1_diabetes"]].round(3).to_string(index=False))
    print(modelos.round(4).to_string(index=False))


if __name__ == "__main__":
    main()
