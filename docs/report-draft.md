# Which sentence pair deserves the next vote?

*Preliminary working text for the ICML course report, pending [manual review](experiments/validation-v1-review.md). All empirical claims here concern validation. The [experiment summary](experiments/validation-v1.md) contains the tables and diagnostics. The [project plan](project-plan.md) tracks implementation and remaining decisions.*

## Abstract

A fixed annotation budget can buy five judgments on every sentence pair or more judgments on selected pairs. We ask whether a model that predicts human responses accurately can also identify which pairs would benefit most from another response. We fit a corpus-specific Dirichlet model and a constrained two-component mixture to 1,863 densely annotated natural language inference pairs. The mixture yields a closed-form expression for the expected improvement in the log score of a future judgment conditional on a fitted population distribution. Across 631 validation pairs, the mixture reduced log loss by 0.00855 nats per vote at equal depth. Using the same predictor to allocate the votes adaptively reduced loss by a further 0.00063 nats, with a premise bootstrap range spanning zero. A more flexible empirical prior improved prediction further. Simulations and comparisons with human judgments show why the quality of a forecast and the value of acting on it merit separate evaluation.

## 1. Motivation

Suppose a premise describes two people sitting at a restaurant. Does it follow that they are having dinner? Some readers might infer dinner from the setting. Others might point out that lunch is equally plausible. In natural language inference (NLI), readers label a hypothesis as entailed (E), neutral (N) or contradictory (C) given a premise. When several interpretations are plausible, a useful prediction describes how readers distribute their responses.

If five votes split $(3,2,0)$, the observed frequency of contradiction is zero. Even with a true contradiction probability of 5%, the chance of seeing none in five draws is $0.95^5 \approx 0.77$. A model can use patterns learned from other items to assign reasonable probability to a response the small panel missed. The practical question is whether that same knowledge helps decide where to buy an additional vote.

We distinguish two sources of uncertainty. Readers can disagree persistently even when we know their response probabilities well. We can also have little information about those probabilities. Additional annotation is particularly useful when it changes the forecast for another reader. We evaluate that change under a fixed budget, holding the scoring model constant when comparing purchase decisions.

## 2. Prior work and contribution

[ChaosNLI](https://aclanthology.org/2020.emnlp-main.734/) provides large panels for studying variation among readers. [Gruber et al.](https://aclanthology.org/2024.unimplicit-1.2/) examine how annotation depth affects the stability of inferred classes. Here the prediction target is a response from an additional reader. We allow item probabilities to vary continuously within each latent component.

[Chen et al.](https://jmlr.org/papers/v16/chen15a.html) investigate sequential assignment of a fixed labeling budget with a class-identification objective. We use log loss on future votes, so predicting both sides of a persistent split matters. We combine a [Dirichlet–multinomial mixture](https://doi.org/10.1371/journal.pone.0030126) with a same-item specialization of [expected predictive information gain](https://proceedings.mlr.press/v206/bickfordsmith23a.html). The project contribution is the NLI-motivated restriction on the component means and a direct test of how this model prices an additional judgment. The model family and the information criterion both have established precedents.

[Baumler, Sotnikova and Daumé III](https://aclanthology.org/2023.findings-acl.658/) also ask which examples should receive multiple annotations. Their active learner selects examples to improve a downstream classifier. Here the pool is fixed and each purchase updates only the forecast for the pair that received it. The comparison therefore isolates an annotation decision under a different prediction target.

## 3. Observations and modeling choices

We use 1,514 SNLI and 1,599 matched MNLI pairs. Inclusion required exactly three votes for the leading label in a separate five-person panel. We draw the observed and scoring votes from the 100 additional judgments on each included pair. The results concern similarly selected examples with dense training panels available. We group identical premises within corpus before splitting into 1,863 training, 631 validation and 619 reserved pairs.

For item $i$ in corpus $s$, let $p_i$ contain its three response probabilities. Given $p_i$, model individual judgments as independent categorical draws. This makes counts sufficient and permits replaying random orders from histograms. The model sees corpus identity and revealed votes. It cannot infer a reader's personal bias or the linguistic cause of disagreement from these counts.

### A single prior per corpus

Let $a_s$ be a vector of positive pseudocounts, with $A_s=\sum_k a_{sk}$. We use independent standard normal priors on its log entries. For a training panel,

$$
p_i\mid s\sim\operatorname{Dirichlet}(a_s),\qquad
c_i\mid p_i\sim\operatorname{Multinomial}(100,p_i).
$$

Given $n>0$ revealed votes with counts $y$, a fixed $a_s$ gives

$$
q_k(y)=\frac{a_{sk}+y_k}{A_s+n}
=\frac{A_s}{A_s+n}\frac{a_{sk}}{A_s}
 +\frac{n}{A_s+n}\frac{y_k}{n}.
$$

The concentration controls the pull toward typical responses in the corpus. Its effect fades as the panel grows. This useful baseline imposes a restriction. Once the mean $\mu_s=a_s/A_s$ is fixed, every off-diagonal covariance equals $-\mu_{sj}\mu_{sk}/(A_s+1)$. Only one free scale governs all three pairwise relationships.

### A constrained mixture

[Jiang and de Marneffe, Table 4](https://aclanthology.org/2022.tacl-1.78.pdf#page=9) found 291 E–N and 205 N–C patterns among 604 high-disagreement MNLI items, compared with 32 E–C and 76 three-way patterns. Their definition counts a category as present at 20 votes and restricts the leading category to fewer than 60. This suggests two common directions of disagreement involving neutral. It is evidence from the same benchmark, so we treat it as motivation for a testable modeling choice.

For each corpus draw $w_s\sim\operatorname{Beta}(2,2)$, set $\pi_s=(w_s,1-w_s)$ and draw independent $b_{sz},u_{sz}\sim\mathcal N(0,1)$ and $d_{sz}\sim\operatorname{HalfNormal}(1)$. Suppressing the indices on the right,

$$
\log a_{sz}=(b+t_zd,\ u,\ b-t_zd),\quad t_1=1,\quad t_2=-1.
$$

Draw $z_i\sim\operatorname{Categorical}(\pi_s)$, then $p_i\sim\operatorname{Dirichlet}(a_{s,z_i})$, followed by the same observation model. The E-to-C mean ratio is $\exp(2t_zd)$. Its direction fixes the component labels, while neutral can dominate either. The log scale ensures positivity and the Beta prior mildly discourages empty components. These choices constrain the shapes we can learn. The comparison with a single prior measures the combined effect of the priors and mixture structure.

The fit illustrates why neutral remains free. In SNLI the posterior mean component profiles are approximately $(.387,.483,.130)$ and $(.074,.484,.442)$. Neutral is most frequent in both. In MNLI the profiles are $(.626,.310,.064)$ and $(.146,.488,.366)$. The components describe item distributions. They do not establish that readers fall into two groups.

### A flexible diagnostic

After inspecting validation results, we added an empirical prior. Within each corpus we mix $\operatorname{Dirichlet}(c_j+0.5\mathbf 1)$ equally over training panels $j$. This keeps every response possible and places probability near the observed training patterns. It can also carry panel noise into the prior. The comparison probes whether two broad components discard useful structure. It remains exploratory.

## 4. Inference and decisions

Write $D(y;a)$ for the Dirichlet–multinomial mass. With $n=\sum_k y_k$ and $A=\sum_k a_k$,

$$
D(y;a)=\frac{n!}{\prod_k y_k!}\frac{\Gamma(A)}{\Gamma(A+n)}
\prod_k \frac{\Gamma(a_k+y_k)}{\Gamma(a_k)}.
$$

Conjugacy integrates out $p_i$. Summing over $z_i$ gives the training contribution $\log\sum_z\pi_{sz}D(c_i;a_{sz})$. We evaluate in log space, grouping duplicate histograms. This leaves 14 continuous parameters with a nonconjugate posterior. We fit them with [NUTS](https://jmlr.org/papers/v15/hoffman14a.html) in PyMC and use exact local updates conditional on the sampled population distribution.

We give each new pair the same fitted population prior. Its votes affect only its own prediction. For posterior draw $l$ and component $z$,

$$
r_{lz}(y)\propto \pi_{sz}^{(l)} D(y;a_{sz}^{(l)}),\qquad
\beta_{lz}=a_{sz}^{(l)}+y,\qquad B_{lz}=\sum_k\beta_{lz,k}.
$$

Normalize over **all draws and components jointly**. A prefix can favor both a component and a population draw. The marginal forecast is $q_a(y)=\sum_{l,z}r_{lz}\beta_{lz,a}/B_{lz}$. A purchased vote $X$ and future judgment $V$ share the same $p_i$, so their joint predictive mass is the second moment

$$
J_{ab}=\sum_{l,z}r_{lz}
\frac{\beta_{lz,a}(\beta_{lz,b}+\mathbf 1[a=b])}{B_{lz}(B_{lz}+1)}.
$$

The prediction after observing $X=a$ is $q_b(y+e_a)=J_{ab}/q_a(y)$. Under this model the expected reduction in future log loss is

$$
U(y)=\sum_{a,b}J_{ab}\log\frac{q_b(y+e_a)}{q_b(y)}
=\sum_{a,b}J_{ab}\log\frac{J_{ab}}{q_a(y)q_b(y)}
=I(X;V\mid y).
$$

For example, $\operatorname{Dirichlet}(1,1,1)$ and $\operatorname{Dirichlet}(10,10,10)$ both predict a uniform next vote. After an E vote their probabilities for E become $1/2$ and $11/31$. Their respective gains are 0.05889 and 0.00103 nats. Equal predictive entropy can therefore hide a 57-fold difference in expected value.

Only one of $N$ equally weighted forecasts changes with a purchase. Maximizing $U(y)/N$ gives a greedy, one-step policy. Optimizing the entire remaining sequence would be a different decision problem.

## 5. Evaluation and interpretation

A replay makes 20 votes purchasable per item and holds 80 aside for every policy. After one vote on each pair, the main budget allows another $4N$ purchases. With withheld counts $h_i$, we score $-\sum_i h_i^\top\log q_i/(80N)$. We average paired differences over 100 vote-order permutations. The 95% ranges below resample whole premises within corpus 1,000 times, recomputing the budget and allocation each time. Repeated copies share the original stream and tie priority within a replay. These ranges condition on the training fit and observed panels. The 80 withheld responses are positions in a finite panel. Extending the result to new readers requires comparable instructions and a stable reader population.

At five votes each, the mixture improves on the single prior by 0.00855 nats per vote. The interval for the change in loss is [−0.01079, −0.00647]. Its adaptive policy changes loss by −0.00063 [−0.00214, +0.00093]. This observed reduction of about 0.08% leaves the sign unresolved. We cannot infer how many annotations could be saved. The shared budget moves votes toward SNLI, improving its score while worsening MNLI. Separate corpus budgets preserve almost the same pooled score with small gains in both corpora.

The exploratory empirical predictor improves on the mixture at equal depth by 0.00323 nats. With the mixture predictor held fixed, the empirical policy changes loss by −0.00163 relative to equal allocation. Using the empirical predictor for both allocations gives −0.00149. Using the single-prior policy with the mixture predictor changes loss by −0.00109 relative to equal allocation. Its direct difference from the mixture policy is −0.00046 [−0.00206, +0.00115]. The empirical and single-prior policies also remain difficult to distinguish. See the [paired comparisons](experiments/validation-v1.md#prediction-and-allocation).

## 6. Why the distinction matters

Across chains, gain rankings were stable. On one synthetic training set with known parameters, the mean total variation distance between true and fitted two-vote distributions after four votes was 0.01175 and 0.00803 in the two populations. These results support the implementation under the assumed model. They leave open how well the model describes actual judgments.

In the training check we draw a population component and its parameters independently for each simulated item from the fitted predictive prior. This itemwise replication overproduces three-way splits compared with the observed panels. It checks the distribution used for new items. A joint replication sharing a population draw across the entire dataset would measure a different source of variation. Its estimated average benefit of a fifth vote is close to the measured benefit, yet it can rank individual histories incorrectly. For example, in MNLI it favors $(0,4,0)$ over $(1,3,0)$ by predicted gains of 0.0290 versus 0.0216. Averaging over distinct purchased and future judgments in the remaining panels gives 0.0170 versus 0.0209. The example is descriptive and refers to uniform four-vote histories.

[Work on experimental design under misspecification](https://proceedings.mlr.press/v300/callahan26a.html) motivates a controlled check. Switching the simulated population from the fitted mixture to the empirical prior roughly halves the main policy's estimated benefit. This shows sensitivity to the population assumed in the simulation. It cannot identify the cause of the discrepancy on human judgments.

**Conclusion for the validation draft.** Modeling response variation improved prediction on items selected for disagreement. The gain from using this particular model to redistribute annotations is smaller and uncertain. Equal depth is a credible baseline. We reserve claims about independent generalization until a separate held-out evaluation.
