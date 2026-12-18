# Jigsaw · classificação de toxicidade

O modelo da quinta rodada obteve **0,929282** em 97.320 comentários do teste privado publicado. A equipe campeã atingiu **0,947349**. A [métrica da competição](https://www.kaggle.com/competitions/jigsaw-unintended-bias-in-toxicity-classification/overview/evaluation) combina a área sob a curva ROC (AUC) global e três médias de potência de ordem −5, com peso de 25% para cada parcela. As médias agregam nove grupos de identidade, atribuindo influência maior aos grupos com AUC menor.

## Auditoria das previsões

Execute a partir da raiz com Python 3.11 ou superior. O primeiro comando verifica a integridade dos arquivos, a seleção e a composição aritmética das notas. O segundo recalcula as métricas com o [arquivo de dados do Kaggle](https://www.kaggle.com/competitions/jigsaw-unintended-bias-in-toxicity-classification/data). Obtenha `test_private_expanded.csv` conforme as regras da competição e informe o caminho do CSV ou do ZIP. Os dois comandos usam apenas a biblioteca padrão.

```bash
python src/jigsaw/check.py
python src/jigsaw/check.py --labels /caminho/test_private_expanded.csv
```

Os [resultados](../../assets/jigsaw) contêm os 539 candidatos em `validation.csv`, os IDs e previsões em `pred.csv.gz` e as notas, versões e hashes em `results.json`. O avaliador usa o limiar 0,5 para toxicidade e identidade, trata identidades ausentes como negativas e atribui meio ponto aos empates. As parcelas seguem a ordem global, subgrupo, positivos externos contra negativos do grupo (BPSN) e negativos externos contra positivos do grupo (BNSP).

| Amostra | Comentários | Nota R5 |
|---|---:|---:|
| Desenvolvimento, usado na seleção | 90.299 | 0,929671 |
| Reserva interna | 90.203 | 0,928698 |
| Teste completo | 97.320 | 0,929282 |
| Teste sem coincidências com o treino de 2019 | 95.652 | 0,928877 |
| Teste sem coincidências conhecidas de 2019 e 2018 | 95.651 | 0,928876 |

Em `overlap.csv`, cada índice começa em zero e aponta para uma previsão após o cabeçalho. As máscaras registram coincidências por texto normalizado. A fonte de 2018 foi usada na auditoria do [MiniLM da rodada 4](https://huggingface.co/navodPeiris/minilm-toxic-classifier/tree/4831179af569756699fdd6132a520dcdbfe07f03). O modelo preservou a previsão anterior nas 15 coincidências conhecidas do teste com essa fonte. A lista completa dos exemplos sintéticos desse classificador segue indisponível. Somente o teste completo entra no placar.

## Treino e seleção

O ajuste dos novos modelos usou 1.624.372 comentários. Aos modelos anteriores foram acrescentados uma rede recorrente bidirecional multitarefa, um modelo de pares de palavras, intervenções no vocabulário e inferência por segmentos. O combinador gerou previsões cruzadas em quatro blocos de desenvolvimento. O candidato selecionado combinou 30% de modelos lineares com objetivo suavizado, 50% de classificadores por pares e 20% de correção por árvores. O desenvolvimento foi consultado várias vezes. As notas das rodadas anteriores eram conhecidas.

O [manifesto de entradas](training/inputs.csv) identifica os arquivos intermediários por SHA-256. Os pesos, os textos, os rótulos e as matrizes históricas ficaram fora do repositório. **O retreino exige o cache das rodadas anteriores.** Com esse cache, use Linux, Python 3.12, as versões de `results.json` e g++ com C++17. A opção `--selection-only` usa também as representações da R5 já calculadas.

```bash
python src/jigsaw/training/run.py /caminho/cache /caminho/nova_execucao
python src/jigsaw/training/run.py --selection-only /caminho/cache /caminho/nova_selecao
```

Cada execução cria um diretório novo. Compare o SHA-256 de `r5/jigsaw/pred.csv` com `sha256.pred.csv` em `results.json`. O campo `freeze_sha256` identifica o manifesto da execução original, anterior à reorganização dos scripts. O intervalo pareado em `test.paired` usa funções de influência agrupadas por texto normalizado, condicionadas às previsões fixas. A incerteza de seleção e de retreino fica fora desse intervalo.
