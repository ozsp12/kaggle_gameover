# March Machine Learning Mania · 2025 e 2026

O alvo é a vitória da equipe de menor identificador. O Brier é a média dos erros quadráticos entre as probabilidades e os desfechos binários. Cada edição reúne 63 jogos masculinos e 63 femininos após as preliminares.

## Verificação local

Da raiz do projeto, com Python 3.12, NumPy, pandas e SciPy, execute

```sh
python src/march/check.py
```

O verificador lê os [resultados da modalidade](../../assets/march), refaz a seleção das combinações, calcula as 252 previsões da rodada 5 (R5) e reproduz a pontuação e o bootstrap. A execução começa nos parâmetros ajustados e nas previsões salvas da rodada 4 (R4). Um novo treino completo das rodadas anteriores exige insumos adicionais.

| Edição | Brier R4 | Brier R5 | Campeão oficial | R5 supera a previsão pública no bootstrap |
|---|---:|---:|---:|---:|
| [2025](https://www.kaggle.com/competitions/march-machine-learning-mania-2025) | 0,117619 | 0,115759 | 0,104115 | 4,13% |
| [2026](https://www.kaggle.com/competitions/march-machine-learning-mania-2026) | 0,126180 | 0,123998 | 0,109745 | 4,48% |

## Seleção e variáveis

A validação temporal utilizou 629 partidas de 2019 e de 2021 a 2024. A etapa esportiva avaliou 231 configurações por divisão, registradas em [sport_validation.csv](../../assets/march/sport_validation.csv). A etapa seguinte comparou 752 combinações masculinas e 427 femininas em [selection.csv](../../assets/march/selection.csv). Entre as candidatas cuja perda logarítmica não excedia a da R4, escolhemos o menor Brier. Os resultados da validação estão sujeitos ao viés de seleção. Mantivemos os mesmos pesos nas duas edições e o limite de 2024 para os resultados de torneios usados no ajuste.

- **Masculino**. A combinação em logitos atribui 70% à correção por estilo de jogo e 30% à força estimada das cotações para chegar às semifinais. As cotações regionais de [2025](https://www.sportsbettingdime.com/news/college-basketball/final-four-odds-2025-march-madness-odds-reach-final-four-all-teams/) e [2026](https://www.sportsbettingdime.com/news/college-basketball/final-four-odds-march-madness-2026-odds-reach-final-four-all-teams/) antecedem as preliminares. Na ausência de preço, preservamos a força inicial da equipe.
- **Feminino**. Os pesos em logitos são 80% para o ajuste de confiança pela força esportiva e votação da Associated Press e 20% para a regressão logística regularizada sobre o grafo de jogos.

[model.py](model.py) aplica as regras aos parâmetros de `state.json`. As previsões de validação estão em `validation.csv.gz`. [fit.py](fit.py) contém as funções de ajuste usadas pelos candidatos selecionados. O cálculo de `fit_women` requer também scikit-learn. Para reconstruir as variáveis a partir da origem são necessários os resultados detalhados da temporada regular até o dia 132, as chaves e o histórico de torneios do Kaggle, as cotações e os perfis pré-torneio da R4. Estes insumos externos e os modelos anteriores completos ficam fora deste recorte.

## Incerteza e fontes

Em [games.csv](../../assets/march/games.csv), `core` e `aux` são as probabilidades dos dois componentes. A coluna `delta_public` representa a perda quadrática da R5 menos a perda da previsão pública do campeão em cada jogo. Essa diferença entra somente na análise posterior à seleção.

O bootstrap pareado sorteia, com reposição, 63 jogos de cada divisão em 200 mil réplicas por edição. O intervalo percentil de 95% para a diferença R5 menos R4 inclui zero nos dois anos. As frequências refletem a reponderação dos jogos observados, com previsões fixas e sem gerar novas chaves.

A saída pública de [Mohammad Odeh](https://www.kaggle.com/code/modeh7/final-solution-ncaa-2025?scriptVersionId=233128800) tem seis casas decimais e produz um Brier cerca de 1,52 × 10⁻⁸ abaixo do oficial. Em 2026, a previsão de [Harrison Horan](https://github.com/harrisonhoran/kaggle-march-mania-2026-1st-place/tree/c4db013f88cf14a036ed4881bbffb05845f5bcd1) reproduz a marca oficial à precisão numérica. Em [scores.json](../../assets/march/scores.json), `sha256` identifica o CSV completo de pares congelado na execução original e `public.sha256_data` a tabela original de comparação. O recorte publicado contém apenas os confrontos pontuados.
