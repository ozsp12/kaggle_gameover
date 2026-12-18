# M5 · Previsões pontuais e probabilísticas

O treino termina em 22 de maio de 2016, após 1.941 dias. A avaliação abrange os 28 dias seguintes, de 23 de maio a 19 de junho. Os preços e o calendário do horizonte faziam parte das entradas disponíveis. As 30.490 séries por produto e loja formam 42.840 séries nos 12 níveis da hierarquia.

| Competição | Estimador registrado | Erro local | Erro do vencedor |
|---|---|---:|---:|
| [Accuracy](https://www.kaggle.com/competitions/m5-forecasting-accuracy) | LightGBM Poisson | 0,505859 | 0,520438 |
| [Uncertainty](https://www.kaggle.com/competitions/m5-forecasting-uncertainty) | Resíduos de calendário e binomial negativa | 0,143032 | 0,154200 |

**Accuracy.** O modelo global usa 94 origens semanais, 42 atributos e 320 árvores. O WRMSSE (*Weighted Root Mean Squared Scaled Error*) é a média dos erros escalonados dos 12 níveis, ponderados internamente pela receita. O melhor dos seis candidatos foi `bottomup`. O ajuste proporcional às margens diárias de um modelo de linguagem elevou o erro para 0,533909 (`hybrid`). O resultado favorável já estava presente no LightGBM original. A comparação abrange uma única janela e a melhor variante foi identificada após calcular os escores.

**Uncertainty.** As médias vêm de `bottomup`. Nos níveis 1 a 9, o modelo calibra os resíduos logarítmicos em 22 janelas históricas. Nos demais, uma binomial negativa estima a dispersão das contagens. O WSPL (*Weighted Scaled Pinball Loss*) corresponde à média das perdas de 12 níveis e nove quantis, com 10.795.680 previsões.

## Verificação e reprodução

Execute da raiz do repositório. A primeira linha usa apenas a biblioteca padrão e confere as tabelas de [resultados](../../assets/m5), as margens do modelo de linguagem e os hashes do código de previsão. As demais repetem o treino e a avaliação em uma pasta nova ou vazia com Python 3.12.

```bash
python src/m5/check.py
python -m pip install -r src/m5/requirements.txt
python src/m5/run.py --work ../m5-run
```

O executor preserva a disposição original em `m5/` e `comp/m5u/` dentro da pasta de trabalho. O teste só é aberto após a gravação das duas famílias de previsões. As 168 estimativas de linguagem são reutilizadas a partir de `llm_states.csv` e `llm_categories.csv`. Uma nova inferência pode alterar esses números. Os scripts `state_context.py` e `category_context.py` geram os resumos de treino usados nessa etapa.

Por padrão, `sources.py` obtém `m5.zip` e `winner.zip` do [arquivo M5 da Nixtla](https://github.com/Nixtla/m5-forecasts) e `scores.xlsx` dos [organizadores](https://github.com/Mcompetitions/M5-methods). Use `--archives DIRETORIO` para fornecer esses arquivos localmente. A opção `--cross-check` exige também `kaggle.zip` da [cópia de treino](https://www.kaggle.com/datasets/aryayadav0513/m5-forecasting-accuracy) e compara as fontes, testa perturbações nas vendas após três cortes e recalcula o WRMSSE com pesos reconstruídos em centavos. `--prepare-only` encerra após a preparação dos dados. Os hashes SHA-256 fixam as versões de entrada.

`summary.csv` e `levels.csv` incluem os candidatos, a referência estatística `ES_bu` e a equipe `YJ_STU`, identificada como YeonJun IN_STU no [Meta Kaggle](https://www.kaggle.com/datasets/kaggle/meta-kaggle). Em `summary.csv`, uma diferença negativa indica erro menor que o da equipe. `direct.csv` mede o erro das estimativas agregadas antes da reconciliação. `quantiles.csv` detalha as 108 parcelas do WSPL. `results.json` registra os escores privados dos vencedores, os identificadores das submissões e os hashes originais. A rotina de reconstrução admite diferença absoluta de até 10⁻⁸ nas métricas e informa separadamente a identidade dos arquivos binários.

**Referência.** Makridakis, S., Spiliotis, E. & Assimakopoulos, V. (2022). M5 accuracy competition: Results, findings, and conclusions. *International Journal of Forecasting*, 38(4), 1346–1364. [doi:10.1016/j.ijforecast.2021.11.013](https://doi.org/10.1016/j.ijforecast.2021.11.013).
