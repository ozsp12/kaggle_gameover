# Rotas de entrega e visitação

A quinta rodada partiu dos nossos percursos da quarta. Cada instância tem função objetivo conhecida e determinística. A seleção minimiza o custo sobre soluções completas e viáveis. As buscas usam podas heurísticas e os resultados não certificam otimalidade global.

| Instância | R4 | R5 | Campeão | Excesso de custo em R5 |
|---|---:|---:|---:|---:|
| [Prime Paths](https://www.kaggle.com/competitions/traveling-santa-2018-prime-paths) | 1.514.747,898384 | 1.514.653,674158 | 1.513.747,360631 | 0,059872% |
| [Stolen Sleigh](https://www.kaggle.com/competitions/santas-stolen-sleigh) | 12.400.811.071,24 | 12.399.628.213,94 | 12.384.507.107,55 | 0,122097% |

As notas de referência vêm da coluna `PrivateScoreFullPrecision` do [Meta Kaggle](https://www.kaggle.com/datasets/kaggle/meta-kaggle), submissões 9760367 e 2416479, respectivamente.

## Conferência

Execute a partir da raiz com Python 3.10 ou posterior. A primeira chamada verifica a estrutura, os identificadores e os hashes das duas soluções finais. A segunda recalcula os 64 custos com os arquivos oficiais disponíveis em [cities.csv](https://www.kaggle.com/competitions/traveling-santa-2018-prime-paths/data) e [gifts.csv](https://www.kaggle.com/competitions/santas-stolen-sleigh/data). É possível fornecer só uma das duas entradas.

```bash
python src/routes/check.py
python src/routes/check.py --all --cities data/cities.csv --gifts data/gifts.csv
```

Em Prime Paths, o percurso sai da cidade 0 e volta a ela após visitar as 197.769 cidades. Cada décimo trecho recebe 10% de acréscimo se o identificador da cidade de partida não for primo. A auditoria admite diferença absoluta inferior a 10⁻⁷.

Em Stolen Sleigh, cada presente paga a distância percorrida até sua entrega multiplicada pela massa. O trenó de 10 kg paga também o retorno ao Polo Norte. A auditoria usa arcos de círculo máximo com raio de 6.371 km, soma decimal para o limite de 1.000 kg por viagem e tolerância absoluta de 0,001 no custo. O resultado final distribui 100.000 presentes pelas 1.474 viagens.

## Reprodução de duas etapas

```bash
python src/routes/replay.py --cities data/cities.csv --gifts data/gifts.csv --output build/routes
```

O programa restaura os candidatos de entrada e compara o SHA-256 de cada saída ao registro da etapa. A opção `--cities` requer um compilador C++17 compatível com GCC, configurável com `--cxx`. A opção `--gifts` utiliza somente a biblioteca padrão do Python.

- **Prime Paths.** A passagem intermediária `ds2 → n1` reordena janelas de 55 cidades por busca em feixe, largura 96 e quatro ramificações. O arquivo `potentials.txt.gz` contém os potenciais de vértices calculados para a instância com [LKH](http://webhotel4.ruc.dk/~keld/research/LKH-3/), em ordem de identificador e multiplicados por 10.000. O candidato `n1.csv` precede o melhor percurso, `last`, obtido por recombinação de ciclos alternados em outras buscas.
- **Stolen Sleigh.** A etapa final conecta viagens de duas soluções quando elas compartilham presentes. Em cada componente desse grafo bipartido, os dois lados cobrem os mesmos presentes. O algoritmo troca de lado se o ganho atingir 0,00001. A sequência de combinações P com Q e depois R produz `sleigh.csv`.

O [arquivo de resultados](../../assets/routes/) contém as duas soluções finais em CSV comprimido, 44 registros de Prime Paths e 20 de Stolen Sleigh, incluindo os controles. As tabelas `*_runs.csv` identificam a variante e o hash do CSV descomprimido. Os arquivos JSON comprimidos registram apenas sucessores diferentes dos da solução final e, para o trenó, o primeiro presente de cada viagem. A ordem dos registros inclui ramificações paralelas. A reprodução cobre as etapas indicadas e a reavaliação de todos os candidatos arquivados. Repetir o histórico inteiro de buscas exigiria as demais implementações e os estados temporários.
