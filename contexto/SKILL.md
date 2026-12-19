---
name: contexto
description: Conduzir o projeto Kaggle Game Over quando o usuário pedir uma nova rodada, auditoria do placar, comparação com campeões, bootstrap do March Mania, atualização de relatórios ou preparação de material para revisão científica pelo Claude.
---

# Kaggle Game Over

Leia [o contexto](README.md) e [a documentação técnica](../README.md). Execute os comandos na raiz do repositório. Identifique o commit de partida e a última rodada validada. Distingua três pedidos.

- **Auditoria ou resumo** — confira as evidências existentes sem treinar novamente ou criar uma rodada.
- **Nova rodada** — registre o desenho experimental, execute apenas as tarefas solicitadas e valide os resultados antes de atualizar o placar.
- **Parecer científico** — use a seção de revisão abaixo. Mantenha separados os resultados medidos, as hipóteses e as recomendações.

## 1. Verificar a referência

Com Python 3.12, em ambiente virtual ativo, execute os comandos necessários ao escopo.

```bash
python src/scoreboard.py
python -m pip install -r requirements.txt
python src/verify.py
```

O primeiro comando verifica os três CSVs da rodada 5 contra o PNG original. O último verifica o manifesto e os módulos disponíveis. Para recalcular as métricas que exigem dados externos, confira a lista de arquivos no README da raiz e execute `python src/verify.py --data data`. Informe quais verificações foram executadas, quais falharam e quais dependem de insumos ausentes. Conferir saídas arquivadas não demonstra que o treino foi reproduzido.

Preserve a rodada 5 como referência imutável. A opção `--write` de `src/scoreboard.py` reconstrói os CSVs históricos a partir do PNG. Nunca a use para incorporar uma rodada nova. Se houver divergência, localize a origem antes de consolidar os resultados afetados.

## 2. Registrar o plano antes de executar

Determine a rodada seguinte a partir do histórico. Se o pedido for tentar novamente as provas pendentes, selecione as que ficaram abaixo do campeão na última rodada validada. Documente as demais como notas mantidas. Para cada prova registre em `assets/rNN/plano.md`, substituindo NN pelo número com dois dígitos, os seguintes itens.

- Hipótese, mudança proposta, intervenção humana, versão do agente, ferramentas, sementes, limite de tempo ou custo e regra de parada.
- Identificação dos dados, licença, datas de corte, partições, métrica, sentido de melhora e critério de seleção de uma solução.
- Equipe vencedora, identificação da submissão e valor de `PrivateScoreFullPrecision` no [Meta Kaggle](https://www.kaggle.com/datasets/kaggle/meta-kaggle). Se faltar precisão ou equivalência de avaliação, marque a comparação como inconclusiva.

Mantenha scripts em `src/` e saídas versionadas por prova em `assets/rNN/<slug>/`. Registre comandos, dependências, tempos e hashes SHA-256. Não publique credenciais ou arquivos de redistribuição restrita.

## 3. Executar conforme o tipo de problema

**Previsão e classificação.** Separe treino, validação e teste. Verifique duplicatas, grupos e ordem temporal. Escolha a variante pela validação e registre o hash das previsões antes de abrir os rótulos finais. Se o conjunto já orientou decisões, classifique a análise como exploratória. Em M5, identifique o preditor efetivo, faça a comparação com e sem ajuste do modelo de linguagem e registre a dependência entre as duas provas. Em Jigsaw, separe o recorte sem duplicatas da população oficial.

**Otimização.** Preserve a solução completa. Use um verificador independente para conferir todas as restrições e recalcular o objetivo. Rejeite soluções inviáveis. Uma igualdade de pontuação com o campeão não certifica ótimo global. Para declarar otimalidade, apresente prova ou limite certificado coincidente.

**March Mania.** Alinhe ano, identificador, orientação das equipes e desfecho de cada jogo. Distinga previsões públicas, reconstruções e modelos próprios. Calcule o Brier médio por modelo. Para reproduzir a análise histórica, use 200 mil réplicas por edição, sorteando com reposição 63 jogos masculinos e 63 femininos. Use os mesmos índices para todos os modelos. Registre semente, empates, frequência de menor Brier e intervalo percentil de 95% da diferença pareada. Para avaliar o primeiro lugar entre vários modelos, compare todos na mesma réplica. Identifique resultados par a par separadamente. Explicite a dependência entre jogos e o caráter condicional das frequências.

## 4. Consolidar sem apagar regressões

1. Registre uma linha por prova e rodada efetivamente avaliada no histórico cumulativo versionado. Guarde candidatos internos e falhas em registro separado. Confirme unicidade da chave `(round, slug)`.
2. Compare os valores decimais antes de arredondar. Para referência positiva, calcule `100 × s × (projeto − campeão) / campeão`, com `s = +1` para maximizar e `s = −1` para minimizar. Valores positivos favorecem o projeto. Se a referência for zero, reporte a diferença orientada em unidades da métrica. Não agregue percentuais de métricas distintas.
3. Use a última tentativa válida por prova. Mostre a origem das notas mantidas e identifique falhas da rodada atual. Separe melhor nota histórica de última nota. Verifique se a soma das categorias, incluindo inconclusivas, cobre todas as provas.
4. Gere em `assets/rNN/` os arquivos `attempts.csv`, `rounds.csv`, `scoreboard.csv`, o PNG com links e o manifesto. Crie ou adapte um verificador para essa versão. Confira tabela, imagem e hashes contra as saídas por modelo. Preserve os verificadores históricos.
5. Atualize o resumo do projeto e os links da raiz apenas com resultados validados. Informe placar, mudanças desde a rodada anterior, incertezas, falhas e arquivos produzidos. Distinga avaliação local de colocação oficial.

## 5. Preparar revisão científica

Use [o pedido original de parecer](resumo_para_claude.md) como modelo histórico. Para uma revisão posterior, crie outro arquivo datado com links fixos para o commit avaliado, resultados, limitações e perguntas. Solicite ao revisor a afirmação científica sustentada, as objeções mais graves, os controles mínimos, um experimento confirmatório e critérios de publicação. Peça referências verificáveis e prioridades por impacto e custo.

Envie a consulta externa somente quando solicitado. Registre o parecer recebido em arquivo separado, com data e origem. Se não houver resposta, indique que o parecer está pendente. Para cada sugestão recebida, registre a decisão, a justificativa e a evidência necessária.

## Exemplo de uso

> Siga contexto/SKILL.md e audite a última rodada. Compare a última nota com a melhor de cada prova, identifique regressões e prepare três perguntas para o Claude. Preserve os resultados históricos.
