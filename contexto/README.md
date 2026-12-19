# Kaggle Game Over | Contexto do projeto

**Quanto da modelagem um pesquisador consegue delegar a um agente de inteligência artificial usando pedidos em linguagem comum?** O projeto acompanha as decisões de um agente que escreve código, executa modelos e compara os resultados locais com as pontuações vencedoras de dez competições do Kaggle.

O pesquisador tem experiência em aprendizado de máquina e simulou um usuário leigo. Deixou a escolha dos algoritmos a cargo do agente, mas decidiu quando insistir, exigiu rigor científico e solicitou análises específicas, como o *bootstrap*. O histórico permite estudar a divisão do trabalho nessa interação. Para estimar o desempenho de usuários iniciantes, seria preciso observá-los diretamente.

## Como retomar o trabalho

- Para conduzir uma rodada, auditar resultados ou atualizar a documentação, siga o [protocolo de execução](SKILL.md).
- Para solicitar uma avaliação científica externa, use o [resumo preparado para o Claude](resumo_para_claude.md). O documento de 18 de dezembro de 2026 registra as evidências e as perguntas para o revisor. O parecer permanece pendente.
- Para conferir números e métodos, consulte o [relatório completo](../README.md), o [código](../src/) e as [saídas dos modelos](../assets/).

## O que mudou em cinco rodadas

A seleção reuniu seis tarefas preditivas e quatro de otimização por critérios qualitativos de dificuldade. A amostra não estabelece uma classificação das dez provas mais difíceis do Kaggle. O [histórico](../assets/attempts.csv) contém 36 avaliações. Cada linha corresponde à solução escolhida para uma prova em uma rodada. O [placar](../assets/scoreboard.csv) usa a última nota de cada prova, inclusive quando houve regressão.

| Rodada | Novas avaliações | Notas mantidas | Superiores | Iguais | Inferiores |
|---|---:|---:|---:|---:|---:|
| 1 | 10 | 0 | 2 | 0 | 8 |
| 2 | 8 | 2 | 3 | 1 | 6 |
| 3 | 6 | 4 | 3 | 1 | 6 |
| 4 | 6 | 4 | 3 | 1 | 6 |
| 5 | 6 | 4 | 3 | 1 | 6 |

Na primeira rodada, M5 Accuracy e M5 Uncertainty superaram a referência. Na segunda, Higgs Boson também a superou e Workshop Tour empatou. As quatro notas foram mantidas nas rodadas seguintes. Da quarta para a quinta, todas as seis tentativas melhoraram sem alterar o [placar agregado](../assets/rounds.csv).

Em 26 comparações consecutivas por prova, houve 24 melhoras. As duas regressões ocorreram no March Mania 2025. A busca em otimização permite conservar a melhor solução viável, enquanto modelos preditivos podem perder desempenho fora da validação. Além disso, as provas saíram da busca ao alcançar a meta. Essas condições limitam o uso de 24/26 como evidência sobre tentativas futuras.

## O que merece investigação

**Quem fez a previsão?** Em [M5 Accuracy](../assets/m5/summary.csv), o LightGBM implementado pelo agente obteve erro de 0,505859. A variante com ajuste integral pelo modelo de linguagem obteve 0,533909, pior nessa métrica. A escolha entre seis variantes usou a janela avaliada, e M5 Uncertainty reutilizou as médias de Accuracy. O estudo futuro deve isolar a contribuição da automação, a da previsão direta e a da seleção de modelos.

**Quanto pesa a amostra de jogos?** No [March Mania](../assets/march/scores.json), a quinta rodada superou as previsões públicas dos campeões em 4,13% das reamostragens de 2025 e 4,48% das de 2026. Essas frequências dependem dos jogos observados e das previsões fixadas. O intervalo de 95% da diferença entre as rodadas 5 e 4 incluiu zero nas duas edições.

## Próximo experimento proposto

Comparar pedidos em linguagem comum e instruções técnicas em sessões independentes, com as mesmas tarefas, ferramentas e orçamento. Registrar antecipadamente os critérios de seleção, congelar as previsões antes de revelar os rótulos e publicar também as falhas. Usar novas tarefas para o teste confirmatório. No conjunto atual, tratar as cinco rodadas como estudo exploratório e documentar cada intervenção humana.
