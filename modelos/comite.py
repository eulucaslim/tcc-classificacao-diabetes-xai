"""Aprendizado em Comitê com os cinco modelos (VotingClassifier, Hard e Soft Voting).

Uso: python comite.py            # depois de python treinar.py

Usa a mesma divisão de treino e teste e os hiperparâmetros já escolhidos por treinar.py, com um
voto de peso igual por modelo:

- Hard Voting: cada modelo vota em uma classe e vence a mais votada. Em caso de
  empate, o scikit-learn escolhe a primeira classe na ordem normal, pré-diabetes,
  diabetes.
- Soft Voting: vence a classe com a maior média das probabilidades. As do SVM são
  calibradas por validação cruzada só com os dados de treino.
"""
import argparse
import json
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.calibration import CalibratedClassifierCV
from sklearn.ensemble import VotingClassifier
from sklearn.model_selection import StratifiedKFold, cross_val_score

from treinar import DADOS, MODELOS, SAIDA, SEMENTE, TESTE, carregar, criar_pipeline, dividir

INTEIROS = ("n_estimators", "max_depth", "min_samples_leaf", "min_child_weight")


def criar_comite(voto, colunas, partes, estrategia="pesos"):
    membros = []
    for nome in MODELOS:
        parametros = json.loads((partes / f"{nome}__{estrategia}.json").read_text())["parametros"]
        pipeline, _ = criar_pipeline(nome, estrategia, colunas)
        pipeline.set_params(**{f"modelo__{k}": int(v) if k in INTEIROS else v
                               for k, v in parametros.items()})
        if nome == "svm" and voto == "soft":
            pipeline = CalibratedClassifierCV(pipeline, method="sigmoid", cv=5, ensemble=False)
        membros.append((nome, pipeline))
    return VotingClassifier(membros, voting=voto)


def main():
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--dados", type=Path, default=DADOS)
    p.add_argument("--saida", type=Path, default=SAIDA)
    p.add_argument("--teste", type=float, default=TESTE, help="fração de teste")
    a = p.parse_args()

    warnings.filterwarnings("ignore", category=FutureWarning)
    X, y = carregar(a.dados)
    treino, teste = dividir(X, y, a.teste)
    Xt, yt, partes = X.iloc[treino], y.iloc[treino], a.saida / "partes"
    # As mesmas 5 partes usadas para ajustar os modelos individuais.
    cv = StratifiedKFold(5, shuffle=True, random_state=SEMENTE)
    for voto in ("hard", "soft"):
        nome = f"comite_{voto}"
        comite = criar_comite(voto, list(X.columns), partes)
        notas = cross_val_score(comite, Xt, yt, cv=cv, scoring="f1_macro", n_jobs=-1)
        comite.fit(Xt, yt)
        saida = pd.DataFrame({
            "modelo": nome, "estrategia": "pesos", "pessoa": teste,
            "real": y.iloc[teste].to_numpy(), "previsto": comite.predict(X.iloc[teste])})
        extra = {}
        if voto == "soft":
            proba = comite.predict_proba(X.iloc[teste])
            saida[["p_normal", "p_pre", "p_diabetes"]] = proba
        else:
            votos = comite.transform(X.iloc[teste]).astype(int)
            contagem = np.array([np.bincount(v, minlength=3) for v in votos])
            maximo = contagem.max(axis=1, keepdims=True)
            extra = {"empates_no_teste": int(((contagem == maximo).sum(axis=1) > 1).sum()),
                     "votos_unanimes_no_teste": int((maximo == len(MODELOS)).sum())}
        saida.to_csv(partes / f"{nome}__pesos.csv", index=False, float_format="%.6f")
        (partes / f"{nome}__pesos.json").write_text(json.dumps({
            "modelo": nome, "estrategia": "pesos", "parametros": {"voting": voto},
            "f1_macro_validacao": notas.mean(), "f1_macro_validacao_dp": notas.std(),
            **extra}, indent=1))
        print(nome, f"validação {notas.mean():.3f}", extra, flush=True)


if __name__ == "__main__":
    main()
