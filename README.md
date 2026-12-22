# Kaggle Game Over

Em que condições um processo de modelagem assistido por um modelo de linguagem consegue igualar ou superar a pontuação vencedora de uma competição do Kaggle? Este repositório acompanha cinco rodadas em dez competições de previsão, classificação e otimização. Os experimentos combinam algoritmos estatísticos, redes neurais, programação matemática e busca combinatória.

O objetivo do experimento é investigar quanto da execução técnica de projetos complexos de ciência de dados pode ser delegado a um agente de IA. O pesquisador, embora tenha experiência em machine learning, formulou deliberadamente instruções em linguagem comum, como se fosse um usuário leigo, sem prescrever arquiteturas ou algoritmos. O agente escolheu os métodos, implementou o código, executou as avaliações e refinou as soluções conforme os pedidos de novas tentativas. Foram 36 avaliações registradas em cinco rodadas.

Exemplo de instrução que resume a proposta: “Procure dez grandes desafios do Kaggle, tente superar os vencedores, documente os métodos e apresente os resultados.”

**[Relatório executivo (PDF, 2 páginas)](docs/Kaggle_Game_Over_Short_Report.pdf)** · [Versão em Markdown](docs/Kaggle_Game_Over_Short_Report.md)

**Rodada 5 · 17 de dezembro de 2026**

A comparação com os campeões terminou com **três notas superiores, um empate e seis notas inferiores**. As seis tentativas da última rodada melhoraram em relação à quarta. Em Prime Paths, nosso custo ficou apenas 0,05987% acima do vencedor.

[Relatório em PNG](assets/Kaggle_rodada_5.png) · [Placar em CSV](assets/scoreboard.csv) · [Histórico das 36 avaliações](assets/attempts.csv) · [Código](src/) · [Resultados por modelo](assets/)

[Resumo do projeto](contexto/README.md) · [Protocolo das rodadas](contexto/SKILL.md) · [Pedido de parecer ao Claude](contexto/resumo_para_claude.md)

## Resultados

A comparação usa a última tentativa registrada em cada competição. A coluna R informa a rodada de origem da nota. As setas indicam a direção de melhora. A classificação usa a precisão disponível antes do arredondamento da tabela.

| Competição | Métrica | Campeão | Nosso resultado | R | Comparação |
|---|---|---:|---:|:---:|---|
| [M5 Accuracy](https://www.kaggle.com/competitions/m5-forecasting-accuracy) | ↓ WRMSSE | 0,520438 | **0,505859** | 1 | Melhor |
| [M5 Uncertainty](https://www.kaggle.com/competitions/m5-forecasting-uncertainty) | ↓ WSPL | 0,154200 | **0,143032** | 1 | Melhor |
| [Higgs Boson](https://www.kaggle.com/competitions/higgs-boson) | ↑ AMS | 3,805812 | **3,882502** | 2 | Melhor |
| [Santa’s Workshop Tour](https://www.kaggle.com/competitions/santa-workshop-tour-2019) | ↓ Custo | 68.888,043432 | **68.888,043432** | 2 | Empate |
| [Prime Paths](https://www.kaggle.com/competitions/traveling-santa-2018-prime-paths) | ↓ Distância penalizada | 1.513.747,36 | 1.514.653,67 | 5 | Pior |
| [Santa’s Stolen Sleigh](https://www.kaggle.com/competitions/santas-stolen-sleigh) | ↓ WRW | 12.384.507.107,55 | 12.399.628.213,94 | 5 | Pior |
| [Santa 2025](https://www.kaggle.com/competitions/santa-2025) | ↓ ∑ Lₙ²/n | 68,781235 | 69,688323 | 5 | Pior |
| [Jigsaw](https://www.kaggle.com/competitions/jigsaw-unintended-bias-in-toxicity-classification) | ↑ Bias AUC | 0,947349 | 0,929282 | 5 | Pior |
| [March Mania 2025](https://www.kaggle.com/competitions/march-machine-learning-mania-2025) | ↓ Brier | 0,104115 | 0,115759 | 5 | Pior |
| [March Mania 2026](https://www.kaggle.com/competitions/march-machine-learning-mania-2026) | ↓ Brier | 0,109745 | 0,123998 | 5 | Pior |

Os nomes das equipes, os identificadores das submissões e os valores de `PrivateScoreFullPrecision` estão no [placar consolidado](assets/scoreboard.csv), com referências do [Meta Kaggle](https://www.kaggle.com/datasets/kaggle/meta-kaggle). Os resultados do projeto são medições locais, sem classificação oficial no Kaggle.

<details>
<summary>Ver o relatório da rodada 5 e o bootstrap de March Mania</summary>

![Placar das dez competições, variações desde a rodada 4 e bootstrap pareado](assets/Kaggle_rodada_5.png)

</details>

## Como reproduzir a análise

Use Python 3.12. Na raiz do repositório, o primeiro comando confere os três CSVs consolidados contra o relatório original usando apenas a biblioteca padrão. Os seguintes instalam as dependências da auditoria e verificam os sete módulos sem baixar dados de competição.

~~~bash
python src/scoreboard.py
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python src/verify.py
~~~

Para reconstruir os CSVs, execute `python src/scoreboard.py --write`. O programa lê os campos de texto comprimidos do PNG e valida o SHA-256 do arquivo e de seis CSVs incorporados. O verificador compara os resultados locais com o placar, confere o [manifesto](assets/SHA256SUMS) e executa cada módulo em um processo separado.

### O que cada módulo verifica

Os links da primeira coluna abrem os métodos, os comandos de execução e as fontes de dados. A última coluna leva aos arquivos avaliados.

| Módulo | Verificação com os arquivos do Git | Resultados |
|---|---|---|
| [M5](src/m5/) | Erros de oito métodos e referências em 12 níveis e perdas de nove quantis. O executor de treino aceita arquivos externos. | [Previsões agregadas e perdas](assets/m5/) |
| [Higgs](src/higgs/) | Classes dos eventos e cálculo da significância a partir dos pesos agregados. | [Validação e decisões R1 e R2](assets/higgs/) |
| [Jigsaw](src/jigsaw/) | Seleção entre 539 candidatos, 97.320 previsões e componentes da métrica. | [Previsões e sensibilidade](assets/jigsaw/) |
| [March Mania](src/march/) | Seleção entre 1.179 combinações, 252 previsões a partir dos parâmetros ajustados, Brier e bootstrap. | [Jogos, parâmetros e intervalos](assets/march/) |
| [Workshop](src/workshop/) | Atribuições de 5.000 famílias e custo a partir dos totais diários. | [Duas alocações de mesmo custo](assets/workshop/) |
| [Prime Paths e Sleigh](src/routes/) | Integridade das duas soluções finais, identificadores e estrutura dos percursos. | [44 percursos e 20 planos de entrega](assets/routes/) |
| [Santa 2025](src/packing/) | Geometria, ausência de sobreposições e custo das 200 configurações. | [Coordenadas e custos por etapa](assets/packing/) |

Com os cinco arquivos abaixo na pasta local `data/`, execute `python src/verify.py --data data` para recalcular também as métricas de Higgs e Jigsaw a partir dos rótulos e as de Workshop e rotas a partir das instâncias completas. Cada módulo aceita seus arquivos separadamente.

- [CERN](https://opendata.cern.ch/record/328) — `atlas-higgs-challenge-2014-v2.csv.gz`
- [Jigsaw](https://www.kaggle.com/competitions/jigsaw-unintended-bias-in-toxicity-classification/data) — `test_private_expanded.csv`
- [Workshop](https://www.kaggle.com/competitions/santa-workshop-tour-2019/data) — `family_data.csv`
- [Prime Paths](https://www.kaggle.com/competitions/traveling-santa-2018-prime-paths/data) — `cities.csv`
- [Stolen Sleigh](https://www.kaggle.com/competitions/santas-stolen-sleigh/data) — `gifts.csv`

O retreino e as buscas completas têm requisitos próprios. M5 e Higgs incluem executores de treino. Jigsaw depende de representações e pesos anteriores. March Mania parte das previsões históricas e de parâmetros já estimados. Os módulos de otimização preservam as soluções finais e etapas selecionadas da busca. As dependências adicionais, inclusive C++17, estão documentadas nos módulos.

## Interpretação científica

**Unidade de análise.** Uma tentativa corresponde à avaliação de uma solução escolhida em uma competição e rodada. As tabelas de validação registram separadamente os candidatos avaliados durante a seleção. A [evolução do placar](assets/rounds.csv) separa novas tentativas de notas mantidas. Foram dez avaliações na R1, oito na R2 e seis em cada uma das três rodadas seguintes. Por exemplo, em March Mania 2025 a R3 obteve Brier de 0,112258 e a R5 obteve 0,115759. O placar mantém a R5, mesmo com erro maior.

**Seleção e generalização.** Em M5 Accuracy, o melhor dos seis candidatos foi identificado na própria janela de avaliação. O LightGBM sem ajuste do modelo de linguagem obteve WRMSSE de 0,505859. A versão híbrida integral obteve 0,533909. A vantagem observada nessa tarefa não pode ser atribuída ao ajuste do modelo de linguagem. Se o arquivo de previsão híbrida exportado for tomado como referência do projeto, o placar alternativo fica em **duas notas superiores, um empate e sete inferiores**. O relatório executivo apresenta ambas as interpretações. M5 Uncertainty reutiliza as médias da previsão pontual, o que torna os dois resultados dependentes.

Em Jigsaw e March Mania, as previsões da R5 foram fixadas antes do cálculo das notas finais. Os resultados das rodadas anteriores já eram conhecidos. No basquete, o bootstrap pareado reamostra os mesmos jogos para todos os modelos, com 200 mil réplicas por edição. A R5 superou as previsões públicas dos campeões em 4,13% das réplicas de 2025 e em 4,48% das de 2026. Os intervalos de 95% da diferença de Brier entre R5 e R4 incluem zero nos dois anos. Essas frequências são condicionais aos jogos observados.

**Otimização.** Para uma instância fixa, podemos avaliar sucessivas soluções viáveis pela própria função objetivo. O empate em Workshop ilustra que duas alocações distintas podem ter o mesmo custo. Nas demais buscas, a diferença em relação ao campeão mede o que falta para atingir uma referência conhecida. Ela não fornece um limite para o ótimo global.

## Registro das próximas rodadas

Para preservar a série histórica, registre a regra de seleção e os insumos antes da avaliação, identifique as saídas por SHA-256 e mantenha as regressões no histórico. Em tarefas preditivas, separe a validação do cálculo final. Em otimização, guarde a solução completa e a verificação independente das restrições. Os arquivos da rodada 5 constituem a referência imutável desta versão.

## Referências

1. Kaggle. [Meta Kaggle](https://www.kaggle.com/datasets/kaggle/meta-kaggle). Tabelas de competições, equipes e submissões.
2. Makridakis, S., Spiliotis, E. & Assimakopoulos, V. (2022). [M5 accuracy competition: Results, findings, and conclusions](https://doi.org/10.1016/j.ijforecast.2021.11.013). *International Journal of Forecasting*, 38(4), 1346–1364.
3. Brier, G. W. (1950). [Verification of forecasts expressed in terms of probability](https://doi.org/10.1175/1520-0493%281950%29078%3C0001%3AVOFEIT%3E2.0.CO%3B2). *Monthly Weather Review*, 78(1), 1–3.
4. Efron, B. & Tibshirani, R. J. (1993). [An Introduction to the Bootstrap](https://doi.org/10.1007/978-1-4899-4541-9). Chapman & Hall.
