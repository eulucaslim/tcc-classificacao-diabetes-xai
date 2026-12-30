"""Explica o melhor modelo com SHAP (global e local) e LIME (local).

Uso: python explicar.py --modelo xgboost [--estrategia pesos]

Treina de novo com os dados de treino, usando os hiperparâmetros já escolhidos por
treinar.py, e explica só as pessoas do teste. Para medir a estabilidade do
ranking, repete o SHAP com o modelo treinado em 5 subconjuntos do treino.
"""
import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import shap
from lime.lime_tabular import LimeTabularExplainer
from scipy.stats import spearmanr
from sklearn.model_selection import StratifiedKFold

from avaliar import CINZA, CLASSES, CORES, NOMES, TINTA, limpar
from treinar import CATEGORICAS, DADOS, SAIDA, SEMENTE, TESTE, carregar, criar_pipeline, dividir

ROTULOS = {
    "Gender": "Sexo", "Age": "Idade", "Height": "Altura", "BMI": "IMC", "waist1": "Cintura",
    "hip": "Quadril", "Fat": "Gordura corporal", "HR": "Frequência cardíaca",
    "Bpsys": "Pressão sistólica", "Bpdia": "Pressão diastólica", "FINS": "Insulina em jejum",
    "FCP": "Peptídeo C em jejum", "GGT": "Gama-GT", "ALP": "Fosfatase alcalina",
    "TBIL": "Bilirrubina total", "DBIL": "Bilirrubina direta", "TP": "Proteína total",
    "ALB": "Albumina", "HbsAg": "Hepatite B (HBsAg)", "CHOL": "Colesterol total",
    "TG": "Triglicerídeos", "HDL": "Colesterol HDL", "LDL": "Colesterol LDL", "BUN": "Ureia",
    "SCRE": "Creatinina", "SUA": "Ácido úrico", "UMAUCR": "Albumina/creatinina na urina",
    "WBC": "Leucócitos", "NEUTcount": "Neutrófilos", "LYMPHcount": "Linfócitos",
    "MONOcount": "Monócitos", "EOcount": "Eosinófilos", "BASOcount": "Basófilos",
    "RBC": "Hemácias", "HGB": "Hemoglobina", "MCV": "Volume corpuscular médio",
    "RDWCV": "RDW", "PLT": "Plaquetas", "MPV": "Volume plaquetário médio", "PDW": "PDW",
    "DMfamilyHistory": "Histórico familiar", "Smoking": "Tabagismo", "Drinking": "Álcool",
    "Tea": "Chá",
    "FPG": "Glicose em jejum", "HbA1c": "HbA1c"}


def valores_shap(modelo, Z_treino, Z):
    """Matriz pessoas x variáveis x classes."""
    if hasattr(modelo, "coef_"):
        v = shap.LinearExplainer(modelo, Z_treino).shap_values(Z)
    else:
        v = shap.TreeExplainer(modelo).shap_values(Z)
    v = np.stack(v, axis=-1) if isinstance(v, list) else np.asarray(v)
    assert v.shape == (*Z.shape, 3), v.shape
    return v


def grafico_global(tabela, titulo, arquivo, n=10):
    fig, eixos = plt.subplots(1, 3, figsize=(12, 3.9), sharex=True)  # mesma escala
    for i, (ax, classe) in enumerate(zip(eixos, CLASSES)):
        d = tabela[classe].sort_values().tail(n)
        ax.barh([ROTULOS.get(c, c) for c in d.index], d, 0.65, color=CORES[i])
        ax.set_title(classe, color=TINTA, fontsize=11, loc="left")
        limpar(ax)
        ax.tick_params(axis="y", labelcolor=TINTA)
        ax.xaxis.set_major_locator(plt.MaxNLocator(4))
        ax.xaxis.set_major_formatter(lambda v, _: f"{v:.2f}".replace(".", ","))
    fig.supxlabel("Média do valor absoluto do SHAP", color=CINZA, fontsize=10)
    fig.suptitle(titulo, color=TINTA, fontsize=12)
    fig.tight_layout()
    fig.savefig(arquivo, dpi=200)
    plt.close(fig)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--modelo", required=True)
    p.add_argument("--estrategia", default="pesos")
    p.add_argument("--dados", type=Path, default=DADOS)
    p.add_argument("--saida", type=Path, default=SAIDA)
    p.add_argument("--teste", type=float, default=TESTE, help="fração de teste")
    a = p.parse_args()

    X, y = carregar(a.dados)
    treino, teste = dividir(X, y, a.teste)
    arquivo = a.saida / "partes" / f"{a.modelo}__{a.estrategia}.json"
    inteiros = ("n_estimators", "max_depth", "min_samples_leaf", "min_child_weight")
    parametros = {f"modelo__{k}": int(v) if k in inteiros else v
                  for k, v in json.loads(arquivo.read_text())["parametros"].items()}

    def treinar(linhas):
        pipe, _ = criar_pipeline(a.modelo, a.estrategia, list(X.columns))
        pipe.set_params(**parametros).fit(X.iloc[linhas], y.iloc[linhas])
        preparo, modelo = pipe.named_steps["preparo"], pipe.named_steps["modelo"]
        Zt = preparo.transform(X.iloc[linhas]).astype(float)
        Z = preparo.transform(X.iloc[teste]).astype(float)
        return modelo, list(preparo.get_feature_names_out()), Zt, Z, valores_shap(modelo, Zt, Z)

    modelo, nomes, Zt, Z, v = treinar(treino)
    media = pd.DataFrame(np.abs(v).mean(axis=0), nomes, CLASSES)
    cv = StratifiedKFold(5, shuffle=True, random_state=SEMENTE)
    por_parte = [np.abs(treinar(treino[i])[4]).mean(axis=0)
                 for i, _ in cv.split(treino, y.iloc[treino])]

    proba = modelo.predict_proba(Z)
    previsto, real = proba.argmax(axis=1), y.iloc[teste].to_numpy()
    lime = LimeTabularExplainer(
        Zt, feature_names=nomes, class_names=CLASSES, random_state=SEMENTE,
        categorical_features=[nomes.index(c) for c in CATEGORICAS if c in nomes])

    def top_lime(i, k):
        e = lime.explain_instance(Z[i], modelo.predict_proba, labels=[k], num_features=5,
                                  num_samples=2000)
        return [(nomes[j], peso) for j, peso in e.as_map()[k]]

    # Concordância: quantas das 5 variáveis principais coincidem, em 100 pessoas.
    concordancia = []
    for i in np.random.default_rng(SEMENTE).choice(len(teste), 100, replace=False):
        k = previsto[i]
        s = {nomes[j] for j in np.argsort(-np.abs(v[i, :, k]))[:5]}
        concordancia.append(len(s & {n for n, _ in top_lime(i, k)}))

    # Um acerto por classe e dois erros de pré-diabetes: a pessoa mais "confiante" de cada.
    casos = []
    for rotulo, re, pr in [("Acerto: normal", 0, 0), ("Acerto: pré-diabetes", 1, 1),
                           ("Acerto: diabetes", 2, 2),
                           ("Erro: pré-diabetes previsto como normal", 1, 0),
                           ("Erro: pré-diabetes previsto como diabetes", 1, 2)]:
        mask = (real == re) & (previsto == pr)
        if not mask.any():
            continue
        i = np.flatnonzero(mask)[proba[mask, pr].argmax()]
        ordem = np.argsort(-np.abs(v[i, :, pr]))[:5]
        for tecnica, lista in [("SHAP", [(nomes[j], v[i, j, pr]) for j in ordem]),
                               ("LIME", top_lime(i, pr))]:
            for pos, (nome, peso) in enumerate(lista, 1):
                casos.append({"caso": rotulo, "linha": teste[i],
                              "prob_classe_prevista": proba[i, pr], "tecnica": tecnica,
                              "posicao": pos, "variavel": nome,
                              "valor": X.iloc[teste[i]][nome], "peso": peso})

    # Ranking: a importância total é a média das três classes.
    ranking = media.assign(Media=media.mean(axis=1)).sort_values("Media", ascending=False)
    ranking.insert(0, "posicao", range(1, len(ranking) + 1))
    ranking.insert(1, "descricao", [ROTULOS.get(c, c) for c in ranking.index])
    ranking.to_csv(a.saida / "shap_global.csv", index_label="variavel", float_format="%.4f")
    pd.DataFrame(casos).to_csv(a.saida / "casos_shap_lime.csv", index=False, float_format="%.4f")
    estab = {c: np.mean([spearmanr(por_parte[i][:, k], por_parte[j][:, k])[0]
                         for i in range(5) for j in range(i)])
             for k, c in enumerate(CLASSES)}
    (a.saida / "xai_qualidade.json").write_text(json.dumps({
        "modelo": a.modelo, "estrategia": a.estrategia,
        "estabilidade_ranking_shap_spearman": estab,
        "top5_em_comum_shap_lime_media": float(np.mean(concordancia)),
        "pessoas_comparadas": len(concordancia)}, indent=2, ensure_ascii=False))
    grafico_global(media, f"{NOMES[a.modelo]}: variáveis mais usadas para cada classe",
                   a.saida / "shap_global.png")
    print((a.saida / "xai_qualidade.json").read_text())
    print(ranking.head(12).round(3).to_string())


if __name__ == "__main__":
    main()
