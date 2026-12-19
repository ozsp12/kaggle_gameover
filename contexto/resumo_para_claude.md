# Kaggle Game Over
## Até que ponto um usuário precisa orientar tecnicamente um agente de IA?

**Resumo para avaliação científica · 18 de dezembro de 2026**  
[Repositório](https://github.com/ozsp12/kaggle_gameover) · [Versão analisada](https://github.com/ozsp12/kaggle_gameover/tree/3d39c97b7dc74935d44f6181f28e4254d01724735d197640e321898713a3801a) · [Relatório gráfico](https://github.com/ozsp12/kaggle_gameover/blob/3d39c97b7dc74935d44f6181f28e4254d01724735d197640e321898713a3801a/assets/Kaggle_rodada_5.png) · [Histórico das avaliações](https://github.com/ozsp12/kaggle_gameover/blob/3d39c97b7dc74935d44f6181f28e4254d01724735d197640e321898713a3801a/assets/attempts.csv)

### 1. O experimento

Um pesquisador com experiência em aprendizado de máquina formulou pedidos em linguagem comum, simulando a interação de um usuário leigo. O agente escolheu métodos, escreveu código, executou modelos, verificou restrições e organizou os resultados. O pesquisador definiu a meta de alcançar os campeões, solicitou novas tentativas, exigiu rigor científico e pediu análises específicas, entre elas o *bootstrap*. Essa distinção permite investigar quanto da execução técnica foi delegado e quais decisões permaneceram sob controle humano.

O estudo reúne dez competições escolhidas para o projeto, seis de previsão ou classificação e quatro de otimização. A dificuldade foi um critério qualitativo de escolha. Houve **36 avaliações em cinco rodadas**. Uma avaliação representa uma solução escolhida para determinada competição e rodada. Os candidatos internos da validação ficam fora dessa contagem.

### 2. O que foi observado

O projeto superou a pontuação vencedora em três competições, igualou uma e ficou abaixo em seis. As notas são locais. A referência é o campo `PrivateScoreFullPrecision` do [Meta Kaggle](https://www.kaggle.com/datasets/kaggle/meta-kaggle), com equipe e submissão identificadas no [placar](https://github.com/ozsp12/kaggle_gameover/blob/3d39c97b7dc74935d44f6181f28e4254d01724735d197640e321898713a3801a/assets/scoreboard.csv). As setas indicam a direção de melhora. A tabela arredonda apenas para exibição.

| Competição | Métrica | Campeão | Projeto | Origem | Resultado |
|---|---|---:|---:|:---:|---|
| [M5 Accuracy](https://www.kaggle.com/c/m5-forecasting-accuracy) | ↓ WRMSSE | 0,520438 | 0,505859 | R1 | Melhor |
| [M5 Uncertainty](https://www.kaggle.com/c/m5-forecasting-uncertainty) | ↓ WSPL | 0,154200 | 0,143032 | R1 | Melhor |
| [Higgs Boson](https://www.kaggle.com/c/higgs-boson) | ↑ AMS | 3,805812 | 3,882502 | R2 | Melhor |
| [Jigsaw](https://www.kaggle.com/c/jigsaw-unintended-bias-in-toxicity-classification) | ↑ Bias AUC | 0,947349 | 0,929282 | R5 | Pior |
| [March Mania 2025](https://www.kaggle.com/c/march-machine-learning-mania-2025) | ↓ Brier | 0,104115 | 0,115759 | R5 | Pior |
| [March Mania 2026](https://www.kaggle.com/c/march-machine-learning-mania-2026) | ↓ Brier | 0,109745 | 0,123998 | R5 | Pior |
| [Workshop Tour](https://www.kaggle.com/c/santa-workshop-tour-2019) | ↓ Custo | 68.888,043432 | 68.888,043432 | R2 | Empate |
| [Prime Paths](https://www.kaggle.com/c/traveling-santa-2018-prime-paths) | ↓ Distância penalizada | 1.513.747,36 | 1.514.653,67 | R5 | Pior |
| [Stolen Sleigh](https://www.kaggle.com/c/santas-stolen-sleigh) | ↓ Desgaste ponderado | 12.384.507.107,55 | 12.399.628.213,94 | R5 | Pior |
| [Santa 2025](https://www.kaggle.com/c/santa-2025) | ↓ Área normalizada | 68,781235 | 69,688323 | R5 | Pior |

O placar usa a última tentativa em cada prova. A [primeira rodada](https://github.com/ozsp12/kaggle_gameover/blob/3d39c97b7dc74935d44f6181f28e4254d01724735d197640e321898713a3801a/assets/rounds.csv) incluiu dez avaliações, a segunda oito e as demais seis cada. As provas que já haviam alcançado o objetivo conservaram a nota. O placar se estabilizou na segunda rodada, embora todas as seis notas reavaliadas tenham melhorado na quinta.

**A evolução depende do tipo de tarefa.** Das 26 comparações entre tentativas consecutivas da mesma prova, 24 melhoraram. Em otimização foram 13 de 13 e em previsão ou classificação, 11 de 13. As duas regressões ocorreram no March Mania 2025. Em otimização, é possível consultar o custo durante a busca e conservar a melhor solução viável. Em previsão, a seleção pode melhorar na validação e piorar em novos dados. As tentativas compartilham informações e as provas que atingiram a meta saíram da busca. Portanto, 24/26 é uma descrição da trajetória e não estima uma probabilidade de sucesso.

### 3. Quatro resultados que delimitam a interpretação

**[M5](https://github.com/ozsp12/kaggle_gameover/blob/3d39c97b7dc74935d44f6181f28e4254d01724735d197640e321898713a3801a/assets/m5/summary.csv).** Em Accuracy, a melhor de seis variantes foi identificada após a avaliação na mesma janela. O LightGBM sem ajuste do modelo de linguagem teve erro de 0,505859. O ajuste híbrido integral elevou o erro a 0,533909. Nesse caso, a vantagem veio do modelo que o agente implementou. Incorporar diretamente as previsões do modelo de linguagem aumentou o erro. A tarefa Uncertainty reutiliza as médias de Accuracy, o que torna as duas observações dependentes.

**[Jigsaw](https://github.com/ozsp12/kaggle_gameover/blob/3d39c97b7dc74935d44f6181f28e4254d01724735d197640e321898713a3801a/assets/jigsaw/results.json).** A pontuação subiu de 0,926042 para 0,929282 na quinta rodada. Após remover coincidências conhecidas com as duas bases de treino, a pontuação foi 0,928876 em 95.651 textos. O recorte mede sensibilidade à repetição e tem uma população diferente daquela usada no placar oficial.

**[March Mania](https://github.com/ozsp12/kaggle_gameover/blob/3d39c97b7dc74935d44f6181f28e4254d01724735d197640e321898713a3801a/assets/march/scores.json).** O *bootstrap* pareado utilizou 200 mil réplicas por edição, com reposição de 63 jogos masculinos e 63 femininos. A quinta rodada superou a previsão pública do campeão em 4,13% das réplicas de 2025 e 4,48% das de 2026. Nos dois anos, o intervalo de 95% para a diferença de Brier entre as rodadas 5 e 4 incluiu zero. As frequências são condicionais aos jogos observados e aos modelos fixados. Em 2025, as probabilidades públicas arredondadas reproduzem a nota oficial com diferença de aproximadamente 1,52 × 10⁻⁸.

**[Workshop](https://github.com/ozsp12/kaggle_gameover/blob/3d39c97b7dc74935d44f6181f28e4254d01724735d197640e321898713a3801a/src/workshop/README.md).** Duas alocações diferem na escolha do dia de seis famílias e preservam as mesmas lotações e custos diários. Essa equivalência explica como arquivos distintos podem produzir exatamente a mesma nota. A certificação de otimalidade global exige uma demonstração independente.

### 4. O que falta para sustentar um artigo

O material atual sustenta um estudo de caso sobre delegação técnica, seleção de soluções e reprodutibilidade. A hipótese de que qualquer pessoa sem formação técnica obteria o mesmo desempenho continua em aberto. O pesquisador conhecia os resultados das rodadas anteriores. O acesso a soluções históricas, a possível exposição do modelo a elas no pré-treino e a ausência de um orçamento uniforme limitam a interpretação causal.

**Pergunta proposta para a fase confirmatória.** Sob o mesmo orçamento, oferecer orientação técnica especializada ao agente melhora a solução final em relação a pedidos que descrevem apenas a tarefa e a métrica?

1. **Comparação pareada.** Sortear tarefas inéditas por categoria e dificuldade, com critérios públicos. Em sessões independentes, comparar instrução simples, orientação especializada e uma referência automatizada adequada à categoria. Manter fixos o modelo, as ferramentas, o tempo, o custo e os dados. Para estudar a experiência do usuário, recrutar iniciantes e especialistas reais em um desenho separado.
2. **Avaliação protegida.** Pré-registrar a hipótese, a unidade de análise, a diferença mínima relevante e a regra de parada. Em previsão, reservar rótulos em um avaliador externo e liberar a nota apenas após congelar as saídas. Em otimização, fixar o orçamento de consultas, registrar custo e tempo e validar a viabilidade em instâncias novas.
3. **Análise.** Estimar diferenças pareadas por tarefa, com repetições aninhadas e intervalos de incerteza. Planejar o número de tarefas pela precisão desejada. Relatar falhas e custos, incluindo tempo humano e intervenções. Separar os resultados por família e impedir que múltiplas sementes inflem o número de tarefas independentes.
4. **Reprodução.** Preservar prompts, mensagens de intervenção, versões, sementes, consumo, ambiente e registros de execução. Hoje, [o verificador](https://github.com/ozsp12/kaggle_gameover/blob/3d39c97b7dc74935d44f6181f28e4254d01724735d197640e321898713a3801a/src/verify.py) cobre sete módulos. O retreino de Jigsaw depende de arquivos intermediários, March Mania parte de parâmetros ajustados e as buscas de otimização preservam etapas selecionadas.

### 5. Pedido de parecer ao Claude

> Atue como parecerista de um artigo de aprendizado de máquina e interação humano–IA. Com base nos resultados e limitações acima, qual é a contribuição científica mais defensável do Kaggle Game Over? Avalie se o estudo atual já sustentaria um artigo de reprodutibilidade ou se exige uma coleta prospectiva. Qual seria sua principal razão para rejeitá-lo hoje?
>
> Compare a contribuição proposta com MLE-bench [1], as estratégias de busca de Toledo et al. [2] e ALE-Bench [3]. Proponha um experimento mínimo que isole o efeito da orientação humana do efeito de mais computação. Defina grupos de comparação, tarefa como unidade de análise ou uma alternativa justificada, desfecho primário, controle de contaminação, regra de parada e cálculo do tamanho amostral. Explique o que mudaria ao recrutar iniciantes reais.
>
> Priorize três mudanças executáveis, identifique quais análises podem ser feitas com os arquivos existentes e quais exigem novos dados. Sugira um título, dois veículos compatíveis e referências verificáveis. Diferencie evidências, conjecturas e recomendações. Indique quais arquivos conseguiu de fato consultar.

### Referências para posicionamento

1. Chan, J. S. et al. (2024). [MLE-bench: Evaluating Machine Learning Agents on Machine Learning Engineering](https://arxiv.org/abs/2410.07095). *arXiv:2410.07095*. Avaliação de agentes em 75 competições do Kaggle.
2. Toledo, E. et al. (2025). [AI Research Agents for Machine Learning: Search, Exploration, and Generalization in MLE-bench](https://arxiv.org/abs/2507.02554). *arXiv:2507.02554*. Estratégias de exploração e seleção de candidatos.
3. Imajuku, Y. et al. (2025). [ALE-Bench: A Benchmark for Long-Horizon Objective-Driven Algorithm Engineering](https://arxiv.org/abs/2506.09050). *arXiv:2506.09050*. Avaliação de agentes em problemas de otimização.
4. Kapoor, S. et al. (2024). [REFORMS: Consensus-based Recommendations for Machine-learning-based Science](https://doi.org/10.1126/sciadv.adk3452). *Science Advances*, 10, eadk3452. Recomendações de transparência e validade experimental.
