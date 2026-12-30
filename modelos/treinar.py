"""Treina os modelos do TCC com 70% dos dados e testa nos 30% restantes.

Uso:
    python treinar.py                      # os cinco modelos, com pesos por classe
    python treinar.py --estrategia nenhuma smotenc --modelos regressao_logistica xgboost
    python treinar.py --rapido --saida teste    # só para ver se roda

Para outros dados (outro critério ou o cenário com glicemia), passe --dados e --saida.
Para outra divisão, passe --teste (0.2 reproduz a rodada de 80/20) e outra --saida, com
o mesmo --teste também em comite.py e explicar.py.

Divisão: 70% treino e 30% teste, estratificada por classe e com semente fixa. Os
hiperparâmetros são escolhidos por validação cruzada de 5 partes só no treino.
Imputação, padronização e SMOTENC ficam dentro do pipeline, então nunca veem o teste.

Cada treino terminado é gravado em <saida>/partes. Se a execução parar, rode de
novo: o que já terminou não é refeito.
"""
import argparse
import json
import os
import time
from pathlib import Path

# Um núcleo por processo e sem avisos repetidos de versões novas do scikit-learn.
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("PYTHONWARNINGS", "ignore::FutureWarning")

import numpy as np
import pandas as pd
from imblearn.over_sampling import SMOTENC
from imblearn.pipeline import Pipeline
from joblib import Parallel, delayed
from scipy.stats import loguniform, randint, uniform
from sklearn.calibration import CalibratedClassifierCV
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import RandomizedSearchCV, StratifiedKFold, train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier
from sklearn.utils.class_weight import compute_sample_weight
from xgboost import XGBClassifier

PASTA = Path(__file__).resolve().parent
DADOS = PASTA.parent / "datasets/xangai-li-2026/preparado/dados_ada_jejum_hba1c.csv"
CATEGORICAS = ["Gender", "HbsAg", "DMfamilyHistory", "Smoking", "Drinking", "Tea"]
SAIDA = PASTA / "resultados_ada_70_30"
SEMENTE = 42
TESTE = 0.3


class XGBComPesos(XGBClassifier):
    """XGBoost não tem class_weight para três classes; aqui o peso vai por pessoa."""

    def fit(self, X, y, **kwargs):
        kwargs["sample_weight"] = compute_sample_weight("balanced", y)
        return super().fit(X, y, **kwargs)


def criar_modelo(nome, pesos):
    """Devolve (classificador, espaço de busca)."""
    cw = "balanced" if pesos else None
    if nome == "regressao_logistica":
        return LogisticRegression(class_weight=cw, max_iter=3000), {
            "C": loguniform(1e-3, 1e2)}
    if nome == "arvore_decisao":
        return DecisionTreeClassifier(class_weight=cw, random_state=SEMENTE), {
            "max_depth": randint(2, 13), "min_samples_leaf": randint(5, 101)}
    if nome == "random_forest":
        return RandomForestClassifier(class_weight=cw, random_state=SEMENTE), {
            "n_estimators": randint(200, 501), "max_depth": randint(4, 21),
            "min_samples_leaf": randint(1, 21), "max_features": ["sqrt", 0.2, 0.4]}
    if nome == "svm":
        return SVC(class_weight=cw, kernel="rbf", cache_size=500), {
            "C": loguniform(1e-1, 1e2), "gamma": loguniform(1e-4, 1e-1)}
    if nome == "xgboost":
        classe = XGBComPesos if pesos else XGBClassifier
        return classe(tree_method="hist", n_jobs=1, random_state=SEMENTE), {
            "n_estimators": randint(100, 501), "learning_rate": loguniform(0.02, 0.2),
            "max_depth": randint(2, 7), "subsample": uniform(0.7, 0.3),
            "colsample_bytree": uniform(0.5, 0.5), "min_child_weight": randint(1, 11)}
    raise ValueError(nome)


MODELOS = ["regressao_logistica", "arvore_decisao", "random_forest", "svm", "xgboost"]
ESTRATEGIAS = ["pesos", "nenhuma", "smotenc"]


def criar_pipeline(nome, estrategia, colunas):
    numericas = [c for c in colunas if c not in CATEGORICAS]
    categoricas = [c for c in colunas if c in CATEGORICAS]
    preparo = ColumnTransformer([
        ("num", Pipeline([("imputar", SimpleImputer(strategy="median")),
                          ("padronizar", StandardScaler())]), numericas),
        ("cat", SimpleImputer(strategy="most_frequent"), categoricas),
    ], verbose_feature_names_out=False)
    modelo, espaco = criar_modelo(nome, estrategia == "pesos")
    passos = [("preparo", preparo)]
    if estrategia == "smotenc":
        indices = list(range(len(numericas), len(numericas) + len(categoricas)))
        passos.append(("smote", SMOTENC(categorical_features=indices, random_state=SEMENTE)))
    passos.append(("modelo", modelo))
    return Pipeline(passos), {f"modelo__{k}": v for k, v in espaco.items()}


def ajustar(nome, estrategia, X, y, semente, n_iter=20, n_jobs=1):
    pipeline, espaco = criar_pipeline(nome, estrategia, list(X.columns))
    busca = RandomizedSearchCV(
        pipeline, espaco, n_iter=n_iter, scoring="f1_macro", n_jobs=n_jobs,
        cv=StratifiedKFold(5, shuffle=True, random_state=semente),
        random_state=semente, error_score="raise")
    return busca.fit(X, y)


def probabilidades(nome, busca, X, y, X_teste):
    """O SVM não gera probabilidades; elas são calibradas só com o treino."""
    if nome != "svm":
        return busca.predict_proba(X_teste)
    calibrado = CalibratedClassifierCV(busca.best_estimator_, method="sigmoid",
                                       cv=5, ensemble=False)
    return calibrado.fit(X, y).predict_proba(X_teste)


def carregar(caminho):
    dados = pd.read_csv(caminho)
    return dados.drop(columns="classe"), dados["classe"]


def dividir(X, y, fracao_teste=TESTE):
    """Posições de treino e teste, iguais para todos os modelos."""
    return train_test_split(np.arange(len(y)), test_size=fracao_teste, stratify=y,
                            random_state=SEMENTE)


def treinar_e_testar(X, y, nome, estrategia, pasta, n_iter, fracao_teste):
    arquivo = pasta / f"{nome}__{estrategia}.csv"
    if arquivo.exists():
        return
    inicio = time.time()
    treino, teste = dividir(X, y, fracao_teste)
    Xt, yt = X.iloc[treino], y.iloc[treino]
    busca = ajustar(nome, estrategia, Xt, yt, SEMENTE, n_iter)
    proba = probabilidades(nome, busca, Xt, yt, X.iloc[teste])
    saida = pd.DataFrame({
        "modelo": nome, "estrategia": estrategia,
        "pessoa": teste, "real": y.iloc[teste].to_numpy(),
        "previsto": busca.predict(X.iloc[teste]),
        "p_normal": proba[:, 0], "p_pre": proba[:, 1], "p_diabetes": proba[:, 2]})
    parametros = {k.removeprefix("modelo__"): v for k, v in busca.best_params_.items()}
    arquivo.with_suffix(".json").write_text(json.dumps({
        "modelo": nome, "estrategia": estrategia, "parametros": parametros,
        "f1_macro_validacao": busca.best_score_,
        "f1_macro_validacao_dp": busca.cv_results_["std_test_score"][busca.best_index_],
    }, default=float, indent=1))
    saida.to_csv(arquivo, index=False, float_format="%.6f")
    print(f"{estrategia:8} {nome:20} {time.time() - inicio:6.0f} s", flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--modelos", nargs="+", default=MODELOS, choices=MODELOS)
    p.add_argument("--estrategia", nargs="+", default=["pesos"], choices=ESTRATEGIAS)
    p.add_argument("--dados", type=Path, default=DADOS)
    p.add_argument("--saida", type=Path, default=SAIDA)
    p.add_argument("--teste", type=float, default=TESTE, help="fração de teste")
    p.add_argument("--nucleos", type=int, default=-1)
    p.add_argument("--rapido", action="store_true")
    a = p.parse_args()

    X, y = carregar(a.dados)
    (a.saida / "partes").mkdir(parents=True, exist_ok=True)
    # Um treino por núcleo; dentro de cada treino, tudo roda em um núcleo só.
    Parallel(n_jobs=a.nucleos, batch_size=1, pre_dispatch="n_jobs")(
        delayed(treinar_e_testar)(X, y, nome, estrategia, a.saida / "partes",
                                  2 if a.rapido else 20, a.teste)
        for estrategia in a.estrategia for nome in a.modelos)


if __name__ == "__main__":
    main()
