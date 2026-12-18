# Santa 2025 · Empacotamento de árvores

Na [competição Santa 2025](https://www.kaggle.com/competitions/santa-2025/overview/evaluation), cada instância reúne de 1 a 200 cópias de um polígono de 15 vértices. Cada árvore admite translação e rotação. Se $L_n$ é o maior entre a largura e a altura do conjunto, minimizamos $\sum_{n=1}^{200} L_n^2/n$ sob a restrição de que as árvores não se sobreponham. Como a função é aditiva e cada instância é independente, podemos selecionar a melhor configuração viável para cada $n$.

A rodada 5 partiu das nossas coordenadas da rodada 4 e reduziu o custo de **69,928493399173 para 69,688322723598**. O ganho excedeu $10^{-12}$ em 168 tamanhos e $10^{-4}$ em 142. O custo final está 1,3188% acima do [vencedor](https://www.kaggle.com/competitions/santa-2025/leaderboard). A busca heurística não certifica o ótimo global.

## Auditoria local

Execute da raiz com Python 3.10+, NumPy e Shapely 2. O teste dispensa dados externos.

```bash
python src/packing/check.py
```

O teste descompacta [final.csv.gz](../../assets/packing/final.csv.gz), confere o SHA-256 do CSV, os 20.100 identificadores e os limites das coordenadas. Depois reconstrói os polígonos nas escalas 1 e $10^{18}$, usa um índice espacial para verificar a separação e recalcula a nota. Aplicamos uma margem interna de $10^{-10}$. A menor distância observada foi de aproximadamente $8,13\times 10^{-10}$.

- [by_size.csv](../../assets/packing/by_size.csv) registra a parcela $L_n^2/n$ por etapa e o candidato selecionado. A coluna `start` representa a rodada 4.
- [by_stage.csv](../../assets/packing/by_stage.csv) distingue a nota isolada de cada arquivo (`score`) do melhor total disponível até aquela etapa (`cumulative_score`). As etapas reutilizaram candidatos anteriores. Os ganhos dependem da ordem de combinação.
- [report.json](../../assets/packing/report.json) guarda contagens, diferenças e hashes. Os campos `count`, `material` e `major` usam os limiares $10^{-12}$, $10^{-6}$ e $10^{-4}$, respectivamente.

## Busca e refinamento

Para a segunda conferência e novas buscas, use GNU Make, g++ com C++17, Linux e SciPy. O exemplo cria arquivos temporários fora do repositório.

```bash
make -C src/packing
work=$(mktemp -d)
gzip -dc assets/packing/final.csv.gz > "$work/final.csv"
src/packing/exact "$work/final.csv"
python src/packing/check.py --export "$work/start.txt"
src/packing/search seam "$work/seam.txt" 10 "$work/start.txt"
python src/packing/polish.py "$work/next.txt" 10 "$work/start.txt" "$work/seam.txt"
python src/packing/check.py "$work/next.txt"
make -C src/packing clean
```

`exact` percorre os 1.333.300 pares. Para interseções e contenções usa aritmética inteira de 128 bits após projetar os vértices numa grade de passo $10^{-11}$. A pontuação usa os vértices antes dessa projeção.

`search` recebe o modo, o destino, o orçamento em segundos e um ou mais arquivos de entrada com linhas `n x y graus`. Os modos `little` e `flank` exploram vizinhanças locais. `seam`, `strips` e `warp` transferem faixas entre tamanhos. `relay` reposiciona árvores e `extra` reflete ou gira grupos. O reparo aplica L-BFGS à penalidade por colisões. `polish.py` resolve aproximações lineares com região de confiança e correção geométrica (`last`). Na etapa `resample` reaplicamos `seam` antes de `polish.py --quick`.

O exemplo retoma a solução final. O histórico completo das populações intermediárias fica fora do repositório. O tempo de CPU ou de relógio, a ordem de execução e a precisão numérica afetam novas buscas. O teste reproduz o escore arquivado independentemente dessas escolhas.
