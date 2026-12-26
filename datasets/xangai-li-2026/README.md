# Dataset de Xangai (Li et al., 2026)

São 5.922 pessoas: 4.444 normais, 1.121 com pré-diabetes e 357 com diabetes, pelo critério da OMS.

Os dados não estão neste repositório. Para obtê-los:

1. Baixe `Dataset for diabetes research.csv` da fonte, no [Zenodo](https://zenodo.org/records/18270337) ou no [GitHub dos autores](https://github.com/Zhoushanshen/Diabetes-dataset), e salve nesta pasta com esse nome.
2. Na raiz do repositório, rode `python datasets/xangai-li-2026/preparado/preparar_dados.py`. O script gera `preparado/dados_oms.csv`.

SHA-256 do arquivo original usado aqui: `fc7edd9f0d8a7adbcfe39f85d6d0a1b4b31c716f01eda13320509cc6d74080b7`

O arquivo [variaveis.csv](preparado/variaveis.csv) lista todas as colunas originais, quais foram mantidas (46) e por que as outras saíram. As que definem o diagnóstico, como a glicose em jejum, ficaram de fora do modelo.

## Fonte

LI, Jiandun et al. A bimodal dataset for diabetes research. *Scientific Data*, v. 13, art. 652, 2026. DOI: [10.1038/s41597-026-06923-y](https://doi.org/10.1038/s41597-026-06923-y). Dados sob licença CC BY 4.0.
