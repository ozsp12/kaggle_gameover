# Kaggle Game Over

![Kaggle Game Over — AI agent versus Kaggle competition winners](docs/cover.jpg)

## Can an AI agent beat Kaggle's competition winners?

> **The challenge (prompt, paraphrased):** "Find ten major Kaggle challenges, try to beat their winners and show me the results."

I work with machine learning, but for this experiment I deliberately used simple prompts, as if I were a novice. I let ChatGPT choose the algorithms, write the code, run the models and improve its solutions. The selected challenges span forecasting, classification and mathematical optimisation.

**10 challenges · 5 rounds · 36 evaluations**

## The results

**3 ahead of the historical winner · 1 tie · 6 behind**

![Kaggle Game Over: relative margins against historical winning scores for all ten competitions](docs/scorecard.png)

| Competition | Problem | Metric | Winning score | AI agent | Margin |
|---|---|---|---:|---:|---:|
| [M5 Accuracy](https://www.kaggle.com/c/m5-forecasting-accuracy) | Sales forecasting | WRMSSE ↓ | 0.520438 | 0.505859 | **+2.80%** |
| [M5 Uncertainty](https://www.kaggle.com/c/m5-forecasting-uncertainty) | Demand uncertainty | WSPL ↓ | 0.154200 | 0.143032 | **+7.24%** |
| [Higgs Boson](https://www.kaggle.com/c/higgs-boson) | Particle classification | AMS ↑ | 3.805812 | 3.882502 | **+2.02%** |
| [Jigsaw](https://www.kaggle.com/c/jigsaw-unintended-bias-in-toxicity-classification) | Toxicity and fairness | Bias AUC ↑ | 0.947349 | 0.929282 | -1.91% |
| [March Mania 2025](https://www.kaggle.com/c/march-machine-learning-mania-2025) | Basketball predictions | Brier ↓ | 0.104115 | 0.115759 | -11.18% |
| [March Mania 2026](https://www.kaggle.com/c/march-machine-learning-mania-2026) | Basketball predictions | Brier ↓ | 0.109745 | 0.123998 | -12.99% |
| [Stolen Sleigh](https://www.kaggle.com/c/santas-stolen-sleigh) | Delivery routing | WRW / 10⁹ ↓ | 12.384507 | 12.399628 | -0.12% |
| [Prime Paths](https://www.kaggle.com/c/traveling-santa-2018-prime-paths) | Travelling salesman | Distance / 10⁶ ↓ | 1.513747 | 1.514654 | -0.06% |
| [Workshop Tour](https://www.kaggle.com/c/santa-workshop-tour-2019) | Family scheduling | Total cost ↓ | 68,888.043 | 68,888.043 | **0.00%** |
| [Santa 2025](https://www.kaggle.com/c/santa-2025) | Geometric packing | Normalised area ↓ | 68.781235 | 69.688323 | -1.32% |

↓ Lower is better. ↑ Higher is better. A positive relative margin favours the agent. These are retrospective local comparisons with historical winning scores, not official Kaggle rankings. The M5 Accuracy result uses the best evaluated candidate; using its exported forecast changes the overall result to **2 ahead, 1 tie and 7 behind**.

## Explore the project

- **Research article (version 16):** [Agentic Capability in Machine Learning Competitions — PDF](docs/Kaggle_Game_Over_Article_v16.pdf) · [LaTeX source](docs/Kaggle_Game_Over_Article_v16.tex).
- **[Competition guide (PDF)](docs/Kaggle_Game_Over_Competitions_Techniques_and_Results.pdf)** — what each challenge asks, methods, metrics and results.
- [Executive report (PDF)](docs/Kaggle_Game_Over_Short_Report.pdf) — a two-page summary.
- [Technical documentation](docs/README.md) — methodology, experimental history, scientific observations, module checks and reproduction instructions.
- [Source code](src/) · [Experimental outputs](assets/) · [Scorecard (CSV)](docs/scorecard.csv)

## About the Author

**Dr. Osvaldo L. Santos-Pereira**<br>
<a href="mailto:olsp@if.ufrj.br">✉</a> **E-mail:** [olsp@if.ufrj.br](mailto:olsp@if.ufrj.br)<br>
<a href="https://ozsp12.github.io/">🌐</a> **Academic website:** [https://ozsp12.github.io/](https://ozsp12.github.io/)<br>
<a href="http://lattes.cnpq.br/6730251976463283">🎓</a> **Lattes CV:** [http://lattes.cnpq.br/6730251976463283](http://lattes.cnpq.br/6730251976463283)<br>
<a href="https://orcid.org/0000-0003-2231-517X"><img src="https://cdn.simpleicons.org/orcid/A6CE39" height="22" alt="ORCID" align="absmiddle"></a> **ORCID:** [https://orcid.org/0000-0003-2231-517X](https://orcid.org/0000-0003-2231-517X)<br>
<a href="https://scholar.google.com/citations?user=HIZp0X8AAAAJ&amp;hl=en"><img src="https://cdn.simpleicons.org/googlescholar/4285F4" height="22" alt="Google Scholar" align="absmiddle"></a> **Google Scholar:** [https://scholar.google.com/citations?user=HIZp0X8AAAAJ&hl=en](https://scholar.google.com/citations?user=HIZp0X8AAAAJ&hl=en)<br>
<a href="https://www.researchgate.net/profile/Osvaldo-Santos-Pereira"><img src="https://cdn.simpleicons.org/researchgate/00CCBB" height="22" alt="ResearchGate" align="absmiddle"></a> **ResearchGate:** [https://www.researchgate.net/profile/Osvaldo-Santos-Pereira](https://www.researchgate.net/profile/Osvaldo-Santos-Pereira)<br>
<a href="https://github.com/ozsp12"><img src="https://cdn.simpleicons.org/github/888888" height="22" alt="GitHub" align="absmiddle"></a> **GitHub:** [https://github.com/ozsp12](https://github.com/ozsp12)<br>
<a href="https://br.linkedin.com/in/ozsp12">in</a> **LinkedIn:** [https://br.linkedin.com/in/ozsp12](https://br.linkedin.com/in/ozsp12)<br>
<a href="https://substack.com/@olsp1982"><img src="https://cdn.simpleicons.org/substack/FF6719" height="22" alt="Substack" align="absmiddle"></a> **Substack:** [https://substack.com/@olsp1982](https://substack.com/@olsp1982)<br>
<a href="https://medium.com/@ozsp12"><img src="https://cdn.simpleicons.org/medium/888888" height="22" alt="Medium" align="absmiddle"></a> **Medium:** [https://medium.com/@ozsp12](https://medium.com/@ozsp12)<br>
<a href="https://www.youtube.com/@ozlsp12"><img src="https://cdn.simpleicons.org/youtube/FF0000" height="22" alt="YouTube" align="absmiddle"></a> **YouTube (Education):** [https://www.youtube.com/@ozlsp12](https://www.youtube.com/@ozlsp12)<br>
<a href="https://www.youtube.com/@olsp1982"><img src="https://cdn.simpleicons.org/youtube/FF0000" height="22" alt="YouTube" align="absmiddle"></a> **YouTube (Research):** [https://www.youtube.com/@olsp1982](https://www.youtube.com/@olsp1982)<br>
<a href="https://x.com/ozsp12"><img src="https://cdn.simpleicons.org/x/888888" height="22" alt="X" align="absmiddle"></a> **X:** [https://x.com/ozsp12](https://x.com/ozsp12)<br>
**SSRN:** [Author page](https://papers.ssrn.com/Sol3/Cf_Dev/AbsByAuth.cfm?per_id=7403100)
