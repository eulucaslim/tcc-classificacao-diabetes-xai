# Dataset de Xangai (Li et al., 2026)

São 5.922 pessoas. Pelo critério do TCC, 2.484 são normais, 3.079 têm pré-diabetes e 359 têm diabetes.

| Classe | Glicose em jejum | HbA1c |
| --- | --- | --- |
| Pré-diabetes | 100 a 125 mg/dL (5,6 a 6,9 mmol/L) | 5,7% a 6,4% |
| Diabetes | 126 mg/dL ou mais (7,0 mmol/L) | 6,5% ou mais |

Basta um dos exames, e vale a classe mais grave. Decisões que mudam a contagem:

- **Diagnóstico anterior de diabetes** conta como diabetes. Só 3 pessoas mudam de classe por isso.
- **Glicose de 2 horas** não entra no critério. Se entrasse, 280 pessoas mudariam de classe.
- **HbA1c ausente** em 549 pessoas: a classe vem só da glicose em jejum. Delas, 310 ficaram como normais.
- **Corte de 5,6 mmol/L** para 100 mg/dL, como na ADA. Com 5,55, a conversão exata, 152 normais passariam a pré-diabetes.

Pelo rótulo original dos autores (OMS), seriam 4.444, 1.121 e 357.

Os dados não estão neste repositório. Para obtê-los:

1. Baixe `Dataset for diabetes research.csv` da fonte, no [Zenodo](https://zenodo.org/records/18270337) ou no [GitHub dos autores](https://github.com/Zhoushanshen/Diabetes-dataset), e salve nesta pasta com esse nome.
2. Na raiz do repositório, rode `python datasets/xangai-li-2026/preparado/preparar_dados.py`. O script gera `preparado/dados_ada_jejum_hba1c.csv`. Com `--com-glicemia`, gera a versão com glicose e HbA1c nas entradas, e com `--criterio oms`, a do rótulo original.

SHA-256 do arquivo original usado aqui: `fc7edd9f0d8a7adbcfe39f85d6d0a1b4b31c716f01eda13320509cc6d74080b7`

O arquivo [variaveis.csv](preparado/variaveis.csv) lista todas as colunas originais, quais foram mantidas (46) e por que as outras saíram. As que definem o diagnóstico, como a glicose em jejum, ficaram de fora do modelo.

## Fonte

LI, Jiandun et al. A bimodal dataset for diabetes research. *Scientific Data*, v. 13, art. 652, 2026. DOI: [10.1038/s41597-026-06923-y](https://doi.org/10.1038/s41597-026-06923-y). Dados sob licença CC BY 4.0.
