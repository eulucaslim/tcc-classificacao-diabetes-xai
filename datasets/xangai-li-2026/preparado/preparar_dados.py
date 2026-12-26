"""Prepara o dataset de Xangai (Li et al. 2026) para classificação em três classes.

Uso:
    python preparar_dados.py                   # critério do TCC (padrão)
    python preparar_dados.py --com-glicemia    # cenário com vazamento do rótulo
    python preparar_dados.py --criterio oms    # troca o critério

Critério do TCC (ada_jejum_hba1c): pré-diabetes com glicose em jejum de 100 a
125 mg/dL ou HbA1c de 5,7% a 6,4%; diabetes a partir de 126 mg/dL ou 6,5%, ou com
diagnóstico anterior de diabetes. A glicose de 2 horas não entra na definição.

Saídas, na pasta do script:
    dados_<criterio>.csv   variáveis de entrada + coluna "classe"
                           (0 = normal, 1 = pré-diabetes, 2 = diabetes)
    variaveis.csv          todas as colunas originais, com a decisão e o motivo

Valores ausentes continuam vazios de propósito: a imputação, a normalização e o
SMOTE devem ser ajustados só no treino de cada divisão da validação cruzada.
"""
import argparse
from pathlib import Path

import pandas as pd

PASTA = Path(__file__).resolve().parent
ENTRADA = PASTA.parent / "Dataset for diabetes research.csv"

# Limiares (pré-diabetes, diabetes). Glicose em mmol/L e HbA1c em %.
# A ADA equipara 100 mg/dL a 5,6 mmol/L e 126 mg/dL a 7,0 mmol/L.
# Uma pessoa recebe a classe mais grave entre os exames disponíveis.
CRITERIOS = {
    "oms": {"FPG": (6.1, 7.0), "PG2h": (7.8, 11.1)},
    "ada_glicose": {"FPG": (5.6, 7.0), "PG2h": (7.8, 11.1)},
    "ada_jejum_hba1c": {"FPG": (5.6, 7.0), "HbA1c": (5.7, 6.5)},
    "ada_completo": {"FPG": (5.6, 7.0), "PG2h": (7.8, 11.1), "HbA1c": (5.7, 6.5)},
}

# Só entra no modelo o que está nesta lista.
MANTIDAS = {
    "Gender": "Sexo (1 = homem, 0 = mulher; código original 1/2 convertido)",
    "Age": "Idade (anos)",
    "Height": "Altura (cm)",
    "BMI": "Índice de massa corporal (kg/m²)",
    "waist1": "Circunferência da cintura (cm)",
    "hip": "Circunferência do quadril (cm)",
    "Fat": "Gordura corporal (%)",
    "HR": "Frequência cardíaca (bpm)",
    "Bpsys": "Pressão sistólica (mmHg)",
    "Bpdia": "Pressão diastólica (mmHg)",
    "FINS": "Insulina em jejum",
    "FCP": "Peptídeo C em jejum",
    "ALT": "ALT, enzima do fígado",
    "AST": "AST, enzima do fígado",
    "GGT": "Gama-GT",
    "ALP": "Fosfatase alcalina",
    "TBIL": "Bilirrubina total",
    "DBIL": "Bilirrubina direta",
    "TP": "Proteína total",
    "ALB": "Albumina",
    "HbsAg": "Antígeno da hepatite B (1 = positivo)",
    "CHOL": "Colesterol total",
    "TG": "Triglicerídeos",
    "HDL": "Colesterol HDL",
    "LDL": "Colesterol LDL",
    "BUN": "Ureia (nitrogênio ureico)",
    "SCRE": "Creatinina no sangue",
    "SUA": "Ácido úrico",
    "UMAUCR": "Relação albumina/creatinina na urina",
    "WBC": "Leucócitos",
    "NEUTcount": "Neutrófilos (contagem)",
    "LYMPHcount": "Linfócitos (contagem)",
    "MONOcount": "Monócitos (contagem)",
    "EOcount": "Eosinófilos (contagem)",
    "BASOcount": "Basófilos (contagem)",
    "RBC": "Hemácias",
    "HGB": "Hemoglobina",
    "MCV": "Volume corpuscular médio",
    "RDWCV": "Variação do tamanho das hemácias (RDW-CV)",
    "PLT": "Plaquetas",
    "MPV": "Volume plaquetário médio",
    "PDW": "Variação do tamanho das plaquetas (PDW)",
    "DMfamilyHistory": "Histórico familiar de diabetes (1 = sim)",
    "Smoking": "Tabagismo (1 = não, 2 = às vezes, 3 = regular)",
    "Drinking": "Consumo de álcool (1 = não, 2 = às vezes, 3 = regular)",
    "Tea": "Consumo de chá (1 = não, 2 = às vezes, 3 = regular)",
}

EXCLUIDAS = {
    "Vazamento: define ou repete o diagnóstico":
        "FPG PG2h GLU DMhis DM DMnew3class PGclass3 PGclass6 FPGover7 P2PGover11 "
        "GAstudy DMhighrisk",
    "Vazamento: o valor 9 nunca aparece em pessoas da classe normal, e o "
    "dicionário não explica a coluna": "VAR00001",
    "Vazamento: calculada com a glicose": "HomaIR Homaβ ISIGutt",
    "Vazamento: mede a glicemia por outro caminho":
        "HbA1c HPLC A1cover6575 GA ThalussemiaHPLC",
    "Vazamento: vem do mesmo teste de sobrecarga de glicose": "INS2h CP2h",
    "Vazamento: complicação do diabetes ou exame feito por causa dele":
        "DN DR DRyd EyeDia DF MADPN TFDPN",
    "Risco de vazamento: conhecimento ou exame prévio sobre diabetes, com "
    "58% a 78% de respostas 'não sabe'":
        "Known OPD ToChilren DietExcise Compl Check GlucoseLev",
    "Identificação, filtro ou coluna vazia": "Data NO filter GAnum CDSMS",
    "Redundante: faixa de uma variável contínua":
        "Age3Group AgeGroup BMI4Class overweight obesity WGOCobBMI BMI25 WC9085 "
        "WC8580 WC9080 BP13085 WHO1999hbp Fat2Class Fat3Class ALTn TBILn TGdis "
        "DysHDLIDFNCEP JCDHDLdis CDSdyelip highCr HighUA HighUmALB ACR3degree "
        "HighACR Hb4per FIB4n Anemia ThalussemiaAND ThalussemiaOR GFR5lev "
        "GFR6levG5 EUGFRabACR012 EUGFR90UACR01 EUGFR60abACR012 UACRGFR Smoking2 "
        "Drinking2",
    "Redundante: calculada a partir de variáveis mantidas ou quase igual a uma delas":
        "Weight Waist2 WHR ASTALT IDBIL GLO AG FIB4 GFR UCRE UmALB LYMPH BASO EO "
        "MONO NEUT HCT MCH MCHC RDWSD PCT ALT.1",
    "Mais de 15% de valores ausentes ou 'não sabe'":
        "leg LC LCcount ALY ALYcount PLCR SmokingAge SmokingRange DrinkingAge "
        "Drink50g EscDrink EscDrinkM EscDrinkT EscDrinkR EscDrinkD EscDrinkO "
        "DrinkYears WeightLoss HypertenHis DyslipideHis Cancer Angina Arrhythmia "
        "PAD Hyper16 Hyper13 Blind CerebralHe CerebralIn TIA MI HF CAP Hypo14 RF "
        "Amputation",
    "Quase constante (menos de 2% de casos) ou já resumida em DMfamilyHistory":
        "HCVAb cataract FatherDM MotherDM BSDM ChildDM",
}


def carregar():
    df = pd.read_csv(ENTRADA, encoding="gb18030", low_memory=False)
    texto = {"Data", "EyeDia", "EscDrinkD"}
    for coluna in df.columns.difference(texto):
        df[coluna] = pd.to_numeric(df[coluna], errors="coerce")
    return df


def rotular(df, criterio):
    classe = pd.Series(0, index=df.index)
    for exame, (pre, diabetes) in CRITERIOS[criterio].items():
        classe = classe.mask((df[exame] >= pre) & (classe < 1), 1)
        classe = classe.mask(df[exame] >= diabetes, 2)
    return classe.mask(df["DMhis"] == 1, 2)


def limpar(x):
    """Apaga valores impossíveis e recodifica o sexo. Nenhuma linha é removida."""
    x = x.copy()
    x["ALT"] = x["ALT"].mask(x["ALT"] == 0)
    x["CHOL"] = x["CHOL"].mask(x["CHOL"] < x["HDL"])
    invertida = x["Bpsys"] <= x["Bpdia"]
    x[["Bpsys", "Bpdia"]] = x[["Bpsys", "Bpdia"]].mask(invertida)
    # O dicionário diz 0/1, mas o arquivo usa 1/2. Altura, hemoglobina e
    # tabagismo indicam que 1 = homem e 2 = mulher.
    x["Gender"] = x["Gender"].map({1: 1, 2: 0})
    return x


def tabela_variaveis(df):
    linhas = [(c, "mantida", "", d) for c, d in MANTIDAS.items()]
    for motivo, nomes in EXCLUIDAS.items():
        linhas += [(c, "excluída", motivo, "") for c in nomes.split()]
    tabela = pd.DataFrame(linhas, columns=["coluna", "decisao", "motivo", "descricao"])
    if sorted(tabela["coluna"]) != sorted(df.columns):
        diferenca = set(tabela["coluna"]) ^ set(df.columns)
        raise ValueError(f"Colunas repetidas ou sem decisão: {diferenca}")
    tabela["ausentes_pct"] = (
        tabela["coluna"].map(df.isna().mean() * 100).round(1)
    )
    return tabela


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--criterio", choices=CRITERIOS, default="ada_jejum_hba1c")
    parser.add_argument("--com-glicemia", action="store_true",
                        help="põe FPG e HbA1c nas entradas; elas definem o rótulo, "
                             "então o resultado não vale como desempenho do modelo")
    args = parser.parse_args()
    criterio = args.criterio

    df = carregar()
    classe = rotular(df, criterio)
    if criterio == "oms" and not (classe == df["PGclass3"]).all():
        raise ValueError("O critério da OMS não reproduziu o rótulo original.")

    tabela_variaveis(df).to_csv(
        PASTA / "variaveis.csv", index=False, encoding="utf-8-sig"
    )
    dados = limpar(df[list(MANTIDAS)])
    sufixo = ""
    if args.com_glicemia:
        dados = dados.assign(FPG=df["FPG"], HbA1c=df["HbA1c"])
        sufixo = "_com_glicemia"
    dados = dados.assign(classe=classe)
    saida = PASTA / f"dados_{criterio}{sufixo}.csv"
    dados.to_csv(saida, index=False)

    print(f"{saida.name}: {len(dados)} linhas, {dados.shape[1] - 1} variáveis")
    print(classe.value_counts().sort_index().to_dict())


if __name__ == "__main__":
    main()
