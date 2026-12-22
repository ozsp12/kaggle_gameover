# Santa's Workshop Tour 2019

The 5,000 families must receive one of 100 visiting days with 125–300 visitors per day. The cost combines a preference penalty and a penalty for changes in attendance. For attendance vector $n$, with $n_{101}=n_{100}$, the second term is

$$
A(n)=\sum_{d=1}^{100} \frac{n_d-125}{400}\,n_d^{0.5+|n_d-n_{d+1}|/50}.
$$

The [history](../../assets/workshop/trajectory.csv) records the round-one cost of 68,934.611451 and the sequence of round-two improvements. [selected.csv](../../assets/workshop/selected.csv) totals 62,868 in preference cost and 6,020.043431948158 in attendance cost. The total rounded to published precision matches submission 13536446 by felixoneberlin.

## Verification and search

The first command below reads daily totals and verifies the archived solution with the standard library. For subsequent commands obtain [family_data.csv](https://www.kaggle.com/competitions/santa-workshop-tour-2019/data). The evaluator recalculates preferences and attendance from family records. The last command requires NumPy and SciPy.

~~~bash
python src/workshop/check.py
python src/workshop/check.py --families data/family_data.csv
python src/workshop/solve.py data/family_data.csv new_allocation.csv
~~~

The original R2 combined linear relaxations, integer search and column generation. We retained the 262 columns with positive weight above 10⁻⁸ among 7,058 daily patterns from the final relaxation, along with the [previous allocation](../../assets/workshop/seed.csv), costing 68,893.392503. In [patterns.csv](../../assets/workshop/patterns.csv), each row gives day, fractional weight and flexible families in that pattern.

To replay the final stage with an open solver, the program combines days present in those patterns and in the previous allocation. This leaves 124 families with more than one option. Mixed-integer programming chooses visits and attendance within a radius of five people relative to the previous allocation. Flow variables between consecutive days account for exact transition costs. Only the restricted space is optimised. Original column generation is upstream of this archive.

With SciPy 1.17.0 and HiGHS, [replay.csv](../../assets/workshop/replay.csv) differs from the original allocation for six families. Daily attendance and costs are identical. Decimal evaluation with 70 significant digits confirms equality. Equal-cost solutions may change across solver versions. Global certification is addressed by [J.-F. Puget's independent work](https://github.com/jfpuget/Kaggle_Santa_2019/blob/master/mip_026_proof.ipynb).
