# Higgs Boson Machine Learning Challenge

O [desafio do ATLAS](https://www.kaggle.com/competitions/higgs-boson) pede separar eventos de sinal e de fundo a partir de 30 observáveis. A métrica é a significância mediana aproximada (AMS). Para os eventos classificados como sinal, $s$ e $b$ somam os pesos de sinal verdadeiro e fundo, respectivamente.

$$
\mathrm{AMS}=\sqrt{2\left[(s+b+10)\log\left(1+\frac{s}{b+10}\right)-s\right]}.
$$

| Modelo | Fração selecionada entre os 550 mil candidatos | AMS em validação | AMS privada |
|---|---:|---:|---:|
| R1 · LightGBM e perceptron multicamadas | 14,90% | 3,740936 | 3,796568 |
| R2 · LightGBM e duas redes com simetrias cinemáticas | 15,12% | 3,853174 | 3,882502 |

Em R2, uma rede estima dez grupos de simulação inferidos dos pesos de treino e a outra estima duas classes. Ambas usam reflexões dos eixos e três estados de treinamento. Uma regressão logística regularizada combina os escores com o LightGBM da R1. O corte final combina a mediana de cinco máximos de AMS suavizada com o corte anterior, que recebe peso de 20%.

A seleção usou predições fora de cinco dobras estratificadas dos 250 mil eventos de treino. Os resultados de validação são internos. O ajuste da mistura e do corte reutilizou essas previsões. Na R1 a transformação quantílica também usou todos os atributos de treino antes das dobras. O resultado privado da R1 já era conhecido durante o desenho da R2. A nota final de cada rodada usa os 450 mil eventos `KaggleSet=v`, com `KaggleWeight`.

## Verificação

A partir da raiz, o primeiro comando usa apenas a biblioteca padrão. O segundo reavalia as classificações evento a evento com o arquivo [CERN Open Data, registro 328](https://opendata.cern.ch/record/328) em seu formato original.

```bash
python src/higgs/check.py
python src/higgs/check.py --data data/atlas-higgs-challenge-2014-v2.csv.gz
```

Em [assets/higgs](../../assets/higgs), `predictions.csv.gz` guarda as decisões de ambos os modelos. O intervalo de `EventId` é 350000–899999. Um valor 1 indica sinal. A ausência de um identificador significa fundo em ambas as rodadas. Essa representação preserva a AMS, mas omite a ordenação interna (`RankOrder`). `scores.json` contém os pesos somados, as notas privadas e os hashes dos CSVs originais. `validation.csv` compara seis candidatos pelo corte de cada rodada. A área sob a curva ROC e a AMS usam os pesos originais. A perda logarítmica usa pesos normalizados pela média em cada classe. `spec.json` registra a mistura e o corte da R2.

## Treino completo em CPU

```bash
python -m pip install -r src/higgs/requirements.txt
python src/higgs/run.py --data data/atlas-higgs-challenge-2014-v2.csv.gz --work work/higgs
```

Use Python 3.12 e um diretório de saída novo. `run.py` treina a R1, reutiliza as árvores para a R2 e verifica a inferência da primeira dobra. Em seguida grava as previsões e registra os hashes SHA-256 antes da avaliação privada. O comando produz os relatórios em `work/higgs/assets` e mantém os modelos em `work/higgs/r1` e `work/higgs/r2`. Os arquivos de modelo são locais e devem ser gerados pelo próprio treino. A aritmética de ponto flutuante pode variar entre processadores e versões das bibliotecas.

**Referência** · ATLAS Collaboration (2014). *Dataset from the ATLAS Higgs Boson Machine Learning Challenge 2014*. CERN Open Data Portal. [DOI 10.7483/OPENDATA.ATLAS.ZBP2.M5T8](https://doi.org/10.7483/OPENDATA.ATLAS.ZBP2.M5T8).
