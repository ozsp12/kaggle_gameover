# Santa’s Workshop Tour 2019

As 5.000 famílias devem receber um dia de visita entre 100 possibilidades, com 125 a 300 visitantes por dia. O custo combina uma penalidade por preferência e outra por variação de lotação. Para o vetor de lotações $n$, com $n_{101}=n_{100}$, a segunda parcela é

$$
A(n)=\sum_{d=1}^{100} \frac{n_d-125}{400}\,n_d^{0.5+|n_d-n_{d+1}|/50}.
$$

O [histórico](../../assets/workshop/trajectory.csv) registra o custo de 68.934,611451 na primeira rodada e a sequência de melhorias da segunda. A solução [selected.csv](../../assets/workshop/selected.csv) soma 62.868 de preferência e 6.020,043431948158 de ocupação. O total arredondado à precisão publicada coincide com o da submissão 13536446, de felixoneberlin.

## Verificação e busca

A primeira linha abaixo lê os totais diários e verifica a solução arquivada com a biblioteca padrão. Para as demais, obtenha [family_data.csv](https://www.kaggle.com/competitions/santa-workshop-tour-2019/data). O verificador recalcula as preferências e lotações a partir das famílias. O último comando requer NumPy e SciPy.

~~~bash
python src/workshop/check.py
python src/workshop/check.py --families data/family_data.csv
python src/workshop/solve.py data/family_data.csv nova_alocacao.csv
~~~

A execução original da R2 combinou relaxações lineares, busca inteira e geração de colunas. Preservamos as 262 colunas com peso positivo acima de 10⁻⁸ entre 7.058 padrões diários da relaxação final, além da [alocação anterior](../../assets/workshop/seed.csv), de custo 68.893,392503. Em [patterns.csv](../../assets/workshop/patterns.csv), cada linha informa o dia, o peso fracionário e as famílias flexíveis daquele padrão.

Para repetir a etapa final com um solver aberto, o programa combina os dias presentes nesses padrões e na alocação anterior. Isso deixa 124 famílias com mais de uma opção. A programação inteira mista escolhe as visitas e as lotações dentro de um raio de cinco pessoas em relação à alocação anterior. Variáveis de fluxo entre dias consecutivos contabilizam o custo exato das transições. Somente o espaço restrito é otimizado. A geração das colunas originais fica a montante deste recorte.

Com SciPy 1.17.0 e HiGHS, [replay.csv](../../assets/workshop/replay.csv) difere da alocação original em seis famílias. As lotações e os custos por dia são idênticos. A avaliação em aritmética decimal com 70 algarismos significativos confirma a igualdade. Soluções de mesmo custo podem mudar entre versões do solver. A certificação global é tema do [trabalho independente de J.-F. Puget](https://github.com/jfpuget/Kaggle_Santa_2019/blob/master/mip_026_proof.ipynb).
