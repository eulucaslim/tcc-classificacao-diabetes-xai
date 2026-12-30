# Classificação de diabetes, pré-diabetes e não diabetes com aprendizado de máquina interpretável

Material do meu Trabalho de Conclusão de Curso (TCC) em Engenharia de Software.

## Proposta

Investigar a classificação multiclasse de diabetes, pré-diabetes e não diabetes por meio de aprendizado de máquina interpretável, analisando em conjunto:

- o desempenho geral dos modelos e a identificação de cada classe;
- os efeitos do desbalanceamento dos dados;
- a contribuição de técnicas de interpretação para compreender as características associadas às previsões.

## Conteúdo

| Arquivo | Descrição |
| --- | --- |
| [latex/revisao-de-literatura.pdf](latex/revisao-de-literatura.pdf) | Revisão de literatura atual, com os artigos do fichamento e as referências ([fonte LaTeX](latex/revisao-de-literatura.tex)) |
| [modelos/](modelos/) | Código de treino, avaliação e explicação (SHAP e LIME), com os resultados preliminares |
| [datasets/xangai-li-2026/](datasets/xangai-li-2026/) | Preparação dos dados e instruções para baixar o dataset |
| [docs/revisao-de-literatura.md](docs/revisao-de-literatura.md) | Primeira versão da revisão de literatura |
| [docs/fichamento.md](docs/fichamento.md) | Fichamento de cinco artigos sobre aprendizado de máquina e diabetes |

## Situação atual

- [x] Fichamento dos primeiros artigos
- [x] Primeira versão da revisão de literatura
- [x] Fichamento integrado à revisão, em LaTeX
- [x] Escolha do conjunto de dados (Li et al., 2026)
- [x] Treinamento e avaliação preliminares de cinco modelos
- [x] Interpretação preliminar das previsões
- [x] Critério de pré-diabetes: jejum de 100 a 125 mg/dL ou HbA1c de 5,7% a 6,4%
- [x] Novo treino com divisão de 70% para treino e 30% para teste (substitui a rodada de 80% e 20%)
- [x] Aprendizado em Comitê (Hard e Soft Voting) com os cinco modelos
- [ ] Confirmação do critério e das variáveis com a orientação
- [ ] Resultados finais
- [ ] Texto final em LaTeX

**Os resultados são preliminares:** podem mudar se a orientação pedir ajustes no critério ou nas variáveis. O dataset não está incluído aqui; deve ser baixado da fonte.
