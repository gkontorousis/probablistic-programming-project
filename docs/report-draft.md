# Which sentence pair deserves the next vote?

*Preliminary working text for the ICML course report, pending [manual review](experiments/validation-v1-review.md). All human-panel comparisons use validation data. The [experiment summary](experiments/validation-v1.md) contains the tables and diagnostics. The [project plan](project-plan.md) tracks implementation and remaining decisions.*

## Abstract

Repeated annotations reveal how readers disagree about a sentence pair. When annotation is costly, which pairs benefit most from another judgment? We use a small panel to predict how another reader will respond to a natural language inference (NLI) item in ChaosNLI. We fit a Bayesian mixture of Dirichlet distributions to capture recurring patterns of disagreement and use its joint prediction for two further responses to allocate annotations. On 631 validation pairs with five judgments each, the mixture reduced log loss by 1.12% relative to a single Dirichlet per corpus. Redistributing the same budget with the mixture reduced loss by a further 0.08%, with a 95% premise bootstrap interval spanning zero. The policy shifted judgments toward SNLI. Gains there nearly canceled losses on MNLI. The model closely estimated the mean benefit of a fifth judgment, yet some voting patterns changed rank when we measured that benefit on human panels.

## 1. Introduction

In natural language inference (NLI), readers decide whether a premise entails a hypothesis (E), leaves it open (neutral, N), or contradicts it (C). Suppose the premise describes two people sitting at a restaurant and the hypothesis says they are having dinner. Some readers may infer dinner from the setting. Others may consider lunch equally plausible. Disagreement of this kind can persist even in large panels ([Nie et al.](https://aclanthology.org/2020.emnlp-main.734/), [Jiang and de Marneffe](https://aclanthology.org/2022.tacl-1.78/)).

For a researcher interested in the distribution of judgments, a small panel poses two problems. First, the observed proportions can be misleading. If three readers choose E and two choose N, the empirical distribution assigns C probability zero. Even if 5% of readers would choose C, five independent judgments would miss it with probability $0.95^5\approx0.77$. Second, the split alone gives little indication of what a sixth judgment would teach us. An evenly divided panel may already describe a population of readers quite accurately.

We investigate both problems under a fixed annotation budget. We learn how response probabilities vary across pairs from the 100-judgment panels in ChaosNLI ([Nie et al.](https://aclanthology.org/2020.emnlp-main.734/)). For a new pair, we observe only a few judgments. We ask how accurately we can predict another reader's response, and whether those predictions can guide the allocation of the remaining judgments.

These questions require different information from the model. Prediction depends on the posterior mean of the response probabilities. Allocation depends on how much a new observation could change that mean. We derive a decision rule from the joint distribution of two future judgments and evaluate it by replaying human annotations. At equal annotation depth, a two-component mixture improves prediction over a single Dirichlet prior. With the predictor held fixed, the evidence for adaptive allocation is much weaker. We examine this discrepancy by comparing predicted and observed gains for individual voting patterns.

## 2. Related work

**Variation in NLI judgments.** [Nie et al.](https://aclanthology.org/2020.emnlp-main.734/) collected dense panels to investigate disagreement and compared models both on majority-label accuracy and on how well they reproduced human response distributions. [Gruber et al.](https://aclanthology.org/2024.unimplicit-1.2/) used a Bayesian mixture to infer latent classes on ChaosSNLI. By varying the number of pairs and judgments per pair, they examined the stability of the boundaries between classes. We take the set of pairs as given and ask where to collect additional judgments. In our model each pair has a continuous distribution over responses, including within a mixture component.

**Allocation under a fixed budget.** In crowd labeling, the value of an annotation depends on the decision it will inform. [Chen et al.](https://jmlr.org/papers/v16/chen15a.html) study how to allocate labels to identify a correct class. Our objective is to predict another judgment on a partially annotated pair. We therefore adapt the expected predictive information gain of [Bickford Smith et al.](https://proceedings.mlr.press/v206/bickfordsmith23a.html) to a setting in which each observation updates one pair. This yields an exact calculation conditional on the fitted prior and lets us check the predicted gain against the remaining judgments on that pair.

[Baumler, Sotnikova and Daumé III](https://aclanthology.org/2023.findings-acl.658/) also ask which examples should receive multiple annotations. Their active learner selects examples to improve a downstream classifier. Here the pool is fixed and each purchase updates only the forecast for the pair that received it. The comparison therefore isolates an annotation decision under a different prediction target.

## 3. Modeling variation in judgments

### Data and observation model

We use the 1,514 SNLI and 1,599 matched MNLI pairs in ChaosNLI ([Nie et al.](https://aclanthology.org/2020.emnlp-main.734/)). In a separate five-person panel, the leading label received exactly three votes on every selected pair. Using those five votes would fix the level of agreement in our equal-depth comparison. We therefore use only the 100 additional judgments collected per pair.

Of 2,627 distinct premises, 455 occur with multiple hypotheses. We split by premise within corpus (seed 42), assigning 1,863 pairs to training, 631 to validation and 619 to a reserved test set. The model observes corpus identity and vote counts. Excluding text features lets us measure how much can be learned from the distribution of votes across pairs alone.

Let $p_i=(p_{iE},p_{iN},p_{iC})$ be the response probabilities for pair $i$. The entries are nonnegative and sum to one. Given $p_i$, we assume independent votes with the same probabilities. For any counts $y$ with $n=\sum_k y_k$, each ordering has probability $\prod_k p_{ik}^{y_k}$. Permuting votes of the same label leaves the ordering unchanged. Dividing the $n!$ permutations by these repetitions gives the multinomial likelihood

$$
P(y\mid p_i)=M(y)\prod_k p_{ik}^{y_k},
\qquad M(y)=\frac{n!}{\prod_k y_k!}.
$$

Throughout, counts follow the order E, N, C. For $(3,2,0)$ there are $5!/(3!2!0!)=10$ orderings. Since each ordering has the same likelihood, counts retain all the information about $p_i$ in the sequence. We write $c_i$ for the full panel and $y$ for votes revealed so far. Counts alone cannot distinguish differing assumptions from annotation artifacts or reader-specific biases ([Jiang and de Marneffe](https://aclanthology.org/2022.tacl-1.78/)).

### A corpus-specific Dirichlet prior

Response frequencies can differ substantially even among pairs from the same corpus. To share information while allowing this variation, our baseline draws $p_i\mid s\sim\operatorname{Dir}(\alpha_s)$ for corpus $s$. We assign independent standard normal priors to the three entries of $\ln\alpha_s$. For the derivation, fix the positive vector $\alpha_s=\alpha$ and omit the item index. The Dirichlet density on the triangle of possible $p$ is ([Frigyik et al.](https://mayagupta.org/publications/FrigyikKapilaGuptaIntroToDirichlet.pdf))

$$
\begin{aligned}
f(p\mid\alpha)&=\frac{\prod_k p_k^{\alpha_k-1}}{\mathcal B(\alpha)},\\
\mathcal B(\alpha)&=\frac{\prod_k\Gamma(\alpha_k)}{\Gamma(A)},
\qquad A=\sum_k\alpha_k.
\end{aligned}
$$

Here $\mathcal B(\alpha)$ is the integral of the numerator over the triangle, so the density integrates to one. The gamma function extends factorials via $\Gamma(1)=1$ and $\Gamma(x+1)=x\Gamma(x)$ for $x>0$.

Bayes' rule gives the density after observing $y$,

$$
f(p\mid y,\alpha)=
\frac{P(y\mid p)f(p\mid\alpha)}{P(y\mid\alpha)}.
$$

The denominator averages the likelihood over the prior and is constant in $p$. Keeping only factors that depend on $p$ (denoted by $\propto$), the exponents add,

$$
f(p\mid y,\alpha)\propto\prod_k p_k^{y_k+\alpha_k-1}.
$$

This is again a Dirichlet density, with parameter $\alpha+y$. This property is called conjugacy and explains why we call $\alpha$ pseudocounts.

### Predictive moments

Prediction requires the mean of $p$. To assess the value of another judgment, we also need the expected products of pairs of probabilities. Both follow from one integral. Write $\mathbb{E}_\alpha$ for expectation when $p\sim\operatorname{Dir}(\alpha)$. Multiplying the density by $\prod_k p_k^{v_k}$ for nonnegative $v_k$ changes the exponents to those of a Dirichlet with parameter $\alpha+v$. Thus

$$
\mathbb{E}_\alpha\!\left[\prod_k p_k^{v_k}\right]
=\frac{\mathcal B(\alpha+v)}{\mathcal B(\alpha)}.
\tag{1}
$$

Let $e_j$ be the vector with one in position $j$ and zeros elsewhere, and let $\delta_{jk}$ equal one if $j=k$ and zero otherwise. For $v=e_j$, the gamma recurrence leaves a factor $\alpha_j$ in the numerator and $A$ in the denominator. For $v=e_j+e_k$, apply the recurrence again. When the labels coincide the second factor is $\alpha_j+1$. Hence

$$
\mathbb{E}_\alpha[p_j]=\frac{\alpha_j}{A}=\mu_j,\qquad
\mathbb{E}_\alpha[p_jp_k]=\frac{\alpha_j(\alpha_k+\delta_{jk})}{A(A+1)}.
\tag{2}
$$

The probability of a new vote for $k$ is the average of $p_k$ under its posterior. Substituting $\alpha+y$ into the first moment gives, for $n>0$,

$$
\begin{aligned}
q_k(y\mid\alpha)&=\frac{\alpha_k+y_k}{A+n}\\
&=\frac{A}{A+n}\mu_k+\frac{n}{A+n}\frac{y_k}{n}.
\end{aligned}
$$

Before any votes, $q_k(0\mid\alpha)=\mu_k$. As $n$ grows, the observed frequencies receive more weight. In the introductory example, suppose the prior has pseudocounts $(3,2,1)$. Adding the counts $(3,2,0)$ yields $(6,4,1)$ and assigns C probability $1/11$.

The concentration $A$ that pulls estimates toward the corpus mean also constrains how labels co-occur. For $j\ne k$, subtracting the product of the means from the second moment gives

$$
\operatorname{Cov}_\alpha(p_j,p_k)
=\frac{\alpha_j\alpha_k}{A(A+1)}-\mu_j\mu_k
=-\frac{\mu_j\mu_k}{A+1}.
$$

At a fixed mean, one scale controls every pairwise covariance. We next relax this restriction.

### A mixture for two patterns of disagreement

[Jiang and de Marneffe, Table 4](https://aclanthology.org/2022.tacl-1.78/) examine 604 high-disagreement MNLI items in ChaosNLI. With fewer than 60 votes for the leading class and at least 20 votes required to count a class as present, 291 items show E and N, 205 show N and C, 32 show E and C and 76 show all three. Neutral frequently participates in both common two-label patterns. This is descriptive evidence from the same benchmark, so it motivates a modeling assumption without independently validating it.

We model these two common patterns by allowing either E or C to be more frequent on average, leaving N free in both components. For each corpus $s$, draw $w_s\sim\mathrm{Beta}(2,2)$ and set $\pi_s=(w_s,1-w_s)$. This prior has density $6w_s(1-w_s)$ on $(0,1)$, mildly discouraging nearly empty components. For each corpus and component draw independent $b_{sz},u_{sz}\sim\mathcal N(0,1)$ and $d_{sz}\sim\mathrm{HalfNormal}(1)$, the absolute value of a standard normal draw. With $t_1=1$, $t_2=-1$ and subscripts suppressed on the right,

$$
\begin{aligned}
\ln\alpha_{sz}&=(b+t_zd, u, b-t_zd),\\
z_i\mid s&\sim\operatorname{Categorical}(\pi_s),\\
p_i\mid s,z_i&\sim\operatorname{Dir}(\alpha_{s z_i}).
\end{aligned}
$$

Exponentiating each entry keeps the pseudocounts positive. Dividing the E and C means cancels the total concentration, leaving $\alpha_E/\alpha_C=\exp(2t_zd)$. Thus component 1 favors E over C and component 2 reverses that ordering. The shared offset $b$ sets the scale of E and C. The separate parameter $u$ lets neutral dominate either component. The components describe pairs, so readers on one pair still share a single $p_i$.

To see what mixing adds, fix the population parameters and write $\mu_{zj}$ for the mean of $p_j$ in component $z$. The law of total covariance gives

$$
\begin{aligned}
\operatorname{Cov}(p_j,p_k)
&=\sum_z\pi_z\operatorname{Cov}(p_j,p_k\mid z)\\
&\quad+\operatorname{Cov}_{z}(\mu_{zj},\mu_{zk}).
\end{aligned}
$$

The first term averages covariances within components. The second captures variation in component means. It arises when we average the second moments in equation (2) across components and subtract the product of the overall means. This extra variation can change which labels tend to occur together. Our comparison with the baseline measures the combined effect of the mixture structure and its priors.

### An empirical prior for comparison

To assess how much structure two components miss, we also consider a prior with one component for each of the $M_s$ training pairs in corpus $s$,

$$
G_s^{\rm emp}=\frac{1}{M_s}\sum_{j:s_j=s}\operatorname{Dir}(c_j+\tfrac12\mathbf 1).
$$

Here $\mathbf 1=(1,1,1)$. By conjugacy, each term is the posterior from one 100-vote panel starting with half a count per label. This keeps every response possible while concentrating probability near observed splits. The prior can capture detail that two broad components miss but can also carry panel noise into prediction. We introduced this comparison after inspecting validation results and treat it as exploratory.

## 4. Bayesian inference

### Population inference from training panels

Averaging the multinomial likelihood over $p$ gives the probability of a count vector before seeing the pair. By equation (1) with $v=y$, this Dirichlet–multinomial mass ([Holmes et al.](https://doi.org/10.1371/journal.pone.0030126)) is

$$
D(y\mid\alpha)=M(y)\frac{\mathcal B(\alpha+y)}{\mathcal B(\alpha)}.
$$

Let $\theta$ collect the population parameters. Write $c$ for all training panels. Conditional on $\theta$, pairs are independent and each has one unknown component. The law of total probability sums over that component. Multiplying across pairs and applying Bayes' rule gives

$$
p(\theta\mid c)\propto p(\theta)
\prod_{i\in\mathrm{train}}\sum_z\pi_{s_i z}D(c_i\mid\alpha_{s_i z}).
$$

Here $s_i$ denotes pair $i$'s corpus. The count factors $M(c_i)$ are constant in $\theta$ and cancel in posterior ratios. For nonnegative integer $j$, repeated use of the gamma recurrence gives $\Gamma(x+j)/\Gamma(x)=\prod_{h=0}^{j-1}(x+h)$, with an empty product equal to one. We sum logs of these factors in the baseline and use log-gamma differences in the mixture. For log terms $x_z$ we use $\ln\sum_z e^{x_z}=m+\ln\sum_z e^{x_z-m}$ with $m=\max_z x_z$. Factoring out $e^m$ keeps the largest exponential at one.

Integrating out $p_i$ and summing over $z_i$ leaves $2(1+2\cdot3)=14$ continuous parameters, one weight and two triples per corpus. The mixture likelihood has no conjugate update for these parameters. PyMC's No-U-Turn Sampler (NUTS) uses gradients of the log posterior to explore it and adapts the trajectory length ([Hoffman and Gelman](https://jmlr.org/papers/v15/hoffman14a.html)).

### Posterior prediction for a new pair

We approximate the training posterior by $L$ equally weighted draws. Each new pair starts from the fitted prior for its corpus. We update the weights locally so that judgments on one validation pair leave all other forecasts unchanged. Before seeing $y$, draw $\ell$ and component $z$ have joint mass $\pi_{sz}^{(\ell)}/L$. Bayes' rule multiplies this by the probability of $y$ and divides by the sum over *all* draws and components. The common $1/L$ cancels,

$$
r_{\ell z}(y)=
\frac{\pi^{(\ell)}_{sz}D(y\mid\alpha^{(\ell)}_{sz})}
{\sum_{h,j}\pi^{(h)}_{sj}D(y\mid\alpha^{(h)}_{sj})}.
$$

Thus the votes can favor both a component and a draw. Within each term, set $\beta_{\ell z}=\alpha^{(\ell)}_{sz}+y$ and $B_{\ell z}=\sum_k\beta_{\ell z,k}$. Averaging the posterior means gives

$$
q_k(y)=\sum_{\ell,z}r_{\ell z}(y)\frac{\beta_{\ell z,k}}{B_{\ell z}}.
$$

For the empirical prior the sum runs over training pairs, each starting with weight $1/M_s$.

**Example.** Suppose a draw assigns weight $1/5$ to $(3,2,1)$ and $4/5$ to $(1,2,3)$. For $y=(3,2,0)$, both components have $A=6$. The first gives

$$
D(y\mid (3,2,1))=10\frac{(3\cdot4\cdot5)(2\cdot3)}{6\cdot7\cdot8\cdot9\cdot10}=\frac{5}{42}.
$$

Replacing $3\cdot4\cdot5$ by $1\cdot2\cdot3$ gives $1/84$ for the second. The data are ten times as likely under the first component. Multiplying the prior odds $1/4$ by ten gives posterior odds $10/4$. Dividing each part by the total $10+4$ gives weights $5/7$ and $2/7$. Averaging the two predictions gives $q_C=(5/7)(1/11)+(2/7)(3/11)=1/7$.

## 5. Adaptive annotation

Our objective is to minimize the average log loss on a future judgment for each pair. The model supplies two quantities for this decision. Under the model, the distribution $q$ determines the expected loss of the current forecast. The joint distribution of a requested judgment and a future judgment determines the expected change in loss.

### Log loss for a future judgment

For a future judgment $V=b$, a forecast $q$ incurs loss $-\log_2 q_b$ bits. We use $\ln$ for natural logs in fitting and $\log_2 x=\ln x/\ln 2$ for scores. For any label with $p_b>0$,

$$
-\log_2 q_b=-\log_2 p_b+\log_2(p_b/q_b).
$$

Multiply by the true probability $p_b$ and sum over labels to get

$$
\begin{aligned}
\mathbb{E}_p[-\log_2 q_V]&=H(p)+D_{\rm KL}(p\Vert q),\\
H(p)&=-\sum_b p_b\log_2 p_b,\\
D_{\rm KL}(p\Vert q)&=\sum_b p_b\log_2(p_b/q_b).
\end{aligned}
$$

Zero-mass terms contribute zero. Entropy $H$ measures the uncertainty that remains even with a perfect forecast. The Kullback–Leibler (KL) divergence measures the extra loss. It is nonnegative because $-\ln t\ge 1-t$ applied to $t=q_b/p_b$ gives $D_{\rm KL}\ge\sum_{b:p_b>0}(p_b-q_b)/\ln 2\ge 0$. Equality requires $q=p$. This is why log loss rewards accurate probabilities across all labels ([Gneiting and Raftery](https://doi.org/10.1198/016214506000001437)).

### Expected predictive information gain

Let $X$ be a newly requested vote and $V$ a separate future vote on the same pair. Given $p_i$, the probability of $X=a,V=b$ is $p_{ia}p_{ib}$ by independence. Averaging over the shared, uncertain $p_i$ can make the two votes dependent. Applying equation (2) within each updated component gives

$$
\begin{aligned}
J_{ab}&=P(X=a,V=b\mid y)=\mathbb{E}[p_{ia}p_{ib}\mid y]\\
&=\sum_{\ell,z}r_{\ell z}(y)
\frac{\beta_{\ell z,a}(\beta_{\ell z,b}+\delta_{ab})}
{B_{\ell z}(B_{\ell z}+1)}.
\end{aligned}
$$

Summing row $a$ gives $q_a(y)$ since $\sum_b p_{ib}=1$. Dividing by this marginal gives the conditional forecast $q_b(y+e_a)=J_{ab}/q_a(y)$. In the example, $J_{CC}=[(5/7)2+(2/7)12]/(11\cdot12)=17/462$. Seeing C raises the chance of another C from $1/7$ to $17/66$.

Subtracting the new loss from the old gives $\log_2[q_b(y+e_a)/q_b(y)]$. Its expectation over both votes is

$$
\begin{aligned}
U(y)&=\sum_{a,b}J_{ab}\log_2\frac{q_b(y+e_a)}{q_b(y)}\\
&=\sum_{a,b}J_{ab}\log_2\frac{J_{ab}}{q_a(y)q_b(y)}.
\end{aligned}
\tag{3}
$$

This is mutual information at the observed history $y$, defined as the KL divergence between the joint distribution and the product of its marginals. It is nonnegative under the fitted model. Gains measured on human panels can have either sign. If $p_i$ were known, $J_{ab}=q_aq_b$ and $U=0$ even for a perfectly even split.

**Same forecast, different decisions.** Consider two possible posteriors $\operatorname{Dir}(a,a,a)$ with $a=1$ or $10$. Both predict $1/3$ for each label. After observing any label, its probability rises to $d=(a+1)/(3a+1)$ and the other two each get $(1-d)/2$. Grouping equation (3) by whether $V$ agrees with $X$ gives

$$
U=d\log_2(3d)+(1-d)\log_2\!\left(3(1-d)/2\right).
$$

The gains are 0.08496 and 0.00149 bits respectively. A new vote can change the less concentrated posterior much more.

Our rule specializes predictive information gain ([Bickford Smith et al.](https://proceedings.mlr.press/v206/bickfordsmith23a.html)) to $N$ equally weighted pairs. Each annotation changes one forecast, so the expected reduction in mean loss is $U/N$. Choosing the largest eligible $U$ maximizes this one-step reduction. It need not optimize the entire budget.

### Alternative allocation criteria

We compare predictive information gain with two other ways of prioritizing uncertain pairs. Selecting the pair with the largest $H(q)$ prioritizes unpredictable judgments. Selecting the pair with the largest mutual information between $X$ and $p_i$ prioritizes learning the underlying response probabilities. Expanding the log ratio in mutual information gives the entropy of $X$ minus its average entropy given $p_i$. Since $X$ has probabilities $p_i$ conditional on $p_i$, the second criterion is $H(q)-\mathbb{E}[H(p_i)\mid y]$.

To compute the second term, consider one posterior component $\operatorname{Dir}(\beta)$ with $B=\sum_k\beta_k$. Set $v=t e_k$ in equation (1) to get

$$
F_k(t)=\mathbb{E}_\beta[p_k^t]=
\frac{\Gamma(\beta_k+t)\Gamma(B)}
{\Gamma(\beta_k)\Gamma(B+t)}.
$$

Differentiating $p_k^t$ at $t=1$ gives $p_k\ln p_k$. Since $p_k^t\ln p_k$ is bounded for $t$ near one, we can differentiate inside the expectation. Thus $F'_k(1)=\mathbb{E}_\beta[p_k\ln p_k]$. Using $F'=F(\ln F)'$ and the digamma function $\psi(x)=(\ln\Gamma(x))'$ gives

$$
\mathbb{E}_\beta[H(p)]=
\frac{\psi(B+1)-\sum_k(\beta_k/B)\psi(\beta_k+1)}{\ln 2}.
$$

We average this expression with weights $r_{\ell z}(y)$. Division by $\ln 2$ converts the natural logarithm to bits.

## 6. Experimental design

### Inference and computational checks

We ran four sequential NUTS chains per fit, each with 1,000 warmup and 1,000 retained draws (seed 47, target acceptance 0.95 for the single prior and 0.93 for the mixture). Neither fit produced a divergence, which would flag numerical trouble along a sampling trajectory. The statistic $\widehat R$ compares variation across and within chains and should be close to one. Bulk effective sample size estimates how many independent draws would give similar precision in the center of the distribution. Maximum rank $\widehat R$ was 1.0026 and 1.0039, respectively, with minimum bulk effective sample sizes of 2,735 and 1,877. Across chains, the smallest pairwise rank correlation of expected gains was 0.9964 when comparing histories of the same length within each corpus at depths 1, 4 and 9. Such agreement checks numerical stability. The fit to human judgments requires a separate evaluation.

Grouping identical training count vectors in the likelihood allowed the mixture to fit in 27.4 seconds locally. For allocation we cap the number of judgments on a pair at 20. Adding the number of unused slots to the three label counts gives four nonnegative integers summing to 20. Represent them by 20 marks separated into four groups by three dividers. Choosing the divider positions gives $\binom{23}{3}=1{,}771$ possible states per corpus. We precompute the predictive probabilities and priorities, verifying marginalization, symmetry and the one-vote update identity. Each annotation then requires a table lookup and an update to the priority queue.

To check whether the procedure recovers the joint probabilities that drive allocation, we simulated one training set from known mixture parameters and refit the model. For each four-vote history, we measured the total variation distance between the true and fitted two-vote distributions, $\tfrac12\sum_{a,b}|J_{ab}^{\rm true}-J_{ab}^{\rm fit}|$. The factor of one half counts probability moved from one outcome to another once. Averaging by the true probability of each history gave distances of 0.01175 and 0.00803 in the two populations.

### Replaying human annotations

We separate prediction from allocation in two comparisons. First, each predictor observes the same five judgments per pair. Second, we fix the mixture predictor and compare equal allocation with the policy that maximizes equation (3) at each step. The latter is our primary policy comparison.

For each pair we permute its 100 judgments, reserve 80 for scoring and make the other 20 available in order. Every policy sees one vote per pair and then requests $4N$ more, giving 3,155 votes across 631 validation pairs. An item can receive at most 20. The training panels are a fixed resource outside this budget. Within each replay, all policies share the order of available votes, the 80 withheld judgments and the tie-breaking priorities.

Let $h_{ik}$ count hidden votes for label $k$ on pair $i$. Each such vote receives the same final forecast $q_{ik}(y_i)$. Averaging over the $80N$ hidden votes gives

$$
\mathcal L=-\frac{1}{80N}\sum_i\sum_k h_{ik}\log_2 q_{ik}(y_i).
$$

The equal number of hidden votes gives each pair equal weight regardless of spending.

### Uncertainty in paired comparisons

In replay $r$, write $\Delta_r$ for the first condition's loss minus the second's. Negative differences favor the first. We average over 100 paired permutations (seeds 1000–1099). For independent permutations the variances of the differences add, so the variance of the mean is the variance of one difference divided by 100. The estimated Monte Carlo standard error is the sample standard deviation of $\Delta_r$ divided by $\sqrt{100}$, or 0.000450 bits for the primary comparison ([Morris et al.](https://doi.org/10.1002/sim.8086)).

To assess sensitivity to the sampled premises, we also resample the 526 premises with replacement within corpus 1,000 times, keeping each premise's hypotheses and replay streams together. We rerun allocation at five votes per pair in each pool because pairs compete for the budget. The 2.5th and 97.5th percentiles of the replay averages give the 95% bootstrap interval. A difference of zero denotes equal loss. These intervals condition on the training fit and observed panels.

## 7. Results

### Prediction at equal annotation depth

The two SNLI components assign almost identical probabilities to neutral. Their posterior mean response profiles in E, N, C order are $(.387,.483,.130)$ and $(.074,.484,.442)$. Neutral is the most frequent response in both. In MNLI the corresponding profiles are $(.626,.310,.064)$ and $(.146,.488,.366)$. The two SNLI profiles illustrate how different patterns of disagreement can share the same most frequent label.

**Table 1. Validation log loss in bits per withheld judgment.** The first two rows compare predictors at five votes each. The last two compare adaptive and equal allocation with the indicated predictor fixed. Negative differences favor the first condition. See the [paired comparisons](experiments/validation-v1.md#prediction-and-allocation) for more precise estimates.

| Comparison | First loss | Difference | 95% premise bootstrap interval |
|---|---:|---:|---:|
| Mixture vs. single | 1.090722 | −0.01233 | [−0.01557, −0.00933] |
| Empirical vs. mixture | 1.086057 | −0.00466 | [−0.00689, −0.00219] |
| Mixture policy vs. equal | 1.089811 | −0.00091 | [−0.00309, +0.00135] |
| Empirical policy vs. equal | 1.083913 | −0.00214 | [−0.00409, −0.00029] |

Comparisons involving the empirical prior are exploratory.

With five judgments per pair, the mixture reduced validation log loss from 1.103053 to 1.090722 bits per judgment (Table 1). The difference of $-0.01233$ bits amounts to a 1.12% reduction, and the entire bootstrap interval favors the mixture. The empirical prior reduced loss by a further 0.00466 bits. This exploratory result suggests that the training panels contain predictive information beyond the two broad patterns captured by the mixture.

### Allocation at a fixed budget

Using the mixture to allocate judgments as well as predict them reduced loss to 1.089811 bits. This additional gain was 0.08%. The policy outperformed equal allocation in 57 of 100 replays, and the bootstrap interval for the difference ranged from $-0.00309$ to $+0.00135$ bits. The data are compatible with a small benefit or a small cost.

**Allocation across corpora.** The small pooled difference obscures two larger changes in opposite directions. The policy assigned an average of 5.75 judgments to each SNLI pair. Relative to equal allocation, loss fell by 0.01565 bits on SNLI and rose by 0.01315 bits on MNLI. We repeated the comparison with a budget of $5N_s$ for each corpus of size $N_s$. Under this constraint, loss fell slightly in both corpora and the pooled difference was nearly unchanged ($-0.000884$ bits). The small pooled gain therefore persisted when the policy could only reallocate judgments within each corpus.

**Alternative policies.** Keeping the mixture predictor fixed, selecting the highest predictive entropy increased loss to 1.144019 bits. Acquiring information about the response probabilities gave 1.089111 bits. Even the single Dirichlet, the weaker predictor, produced a competitive allocation rule. Its loss was 1.089154 bits, a difference of $-0.00066$ from the mixture policy with a paired interval of $[-0.00297,+0.00166]$. The paired interval includes zero, so the weaker predictor could plausibly allocate judgments just as well. The empirical and single-prior policies also remain difficult to distinguish in a direct comparison (−0.00079 bits, 95% interval [−0.00262, +0.00101]).

## 8. Analysis of the allocation rule

A policy must rank pairs by the expected benefit of another response. An accurate estimate of the average benefit could conceal errors in this ranking. We first check the ranking on human judgments, then examine how sensitive the allocation results are to the assumed distribution of response probabilities.

### Predicted and observed gains from a fifth vote

Consider the decision after four judgments, one short of our equal allocation baseline. At this depth we can evaluate equation (3) directly by averaging over possible orders of each validation panel. Of the $\binom{100}{4}$ equally likely sets of four positions, $\prod_k\binom{c_{ik}}{y_k}$ yield counts $y$. Here $\binom{m}{j}=m!/[j!(m-j)!]$ counts unordered selections and is zero for $j>m$. Thus the probability of this history is

$$
\omega_i(y)=\frac{\prod_k\binom{c_{ik}}{y_k}}{\binom{100}{4}}.
$$

For a possible history, let $t_i=c_i-y$ be the remaining counts and $R=96$. The next vote has probability $t_{ia}/R$ of being $a$. Removing that position leaves $t_{ib}-\delta_{ab}$ votes for $b$ among $R-1$ positions. Multiplying these probabilities gives the weights for the average gain

$$
g_i(y)=\sum_{a,b}\frac{t_{ia}(t_{ib}-\delta_{ab})}{R(R-1)}
\log_2\frac{q_b(y+e_a)}{q_b(y)}.
$$

The minus sign reflects depletion of a fixed panel. The plus sign in $J_{ab}$ reflects learning about a shared probability. For example, after drawing one of 20 remaining C votes, the panel has 19 left, while the model adds one to the C pseudocount. Both calculations use the same model forecasts.

Starting with equally likely pairs within a corpus, Bayes' rule weights each pair by its probability of producing $y$. We therefore compare $U(y)$ with $\sum_i\omega_i(y)g_i(y)/\sum_i\omega_i(y)$ over possible panels. Only the evaluator sees full validation panels.

[Predicted and observed gains for each four-vote pattern in SNLI and MNLI (PDF)](../report/fifth-vote.pdf)

**Figure 1.** Predicted and observed gains from a fifth vote. Circle area indicates the frequency of the pattern in E, N, C order. The dashed line marks exact agreement. Gains are in millibits per future vote (1,000 millibits equal one bit).

Weighting each voting pattern by its probability under uniform sampling, we found close agreement between predicted and measured gains in both corpora (SNLI 0.0277 vs. 0.0272 bits, MNLI 0.0200 vs. 0.0205 bits). Figure 1 shows why the averages alone can be misleading. In MNLI the model favored four neutral responses over three neutral and one entailment response (0.0418 vs. 0.0312 bits). The panel estimates reversed this ordering (0.0245 vs. 0.0302 bits). In a choice between these histories, the model would have assigned the next judgment to the one with the smaller observed gain. This example is descriptive. Individual patterns can be rare, and histories reached by an adaptive policy may differ from those under uniform sampling.

### Disagreement in simulated panels

The constraint on the two components was motivated by the prevalence of E–N and N–C splits. Does the mixture reproduce the frequency with which all three labels receive substantial support? We simulated 1,000 datasets per corpus, each the size of its training set. For each pair independently we sampled from the fitted population distribution and generated 100 votes. Following the thresholds of [Jiang and de Marneffe](https://aclanthology.org/2022.tacl-1.78/), we measured the fraction of panels with at least 20 votes for each label among panels with fewer than 60 votes for the leading label.

In SNLI the observed share is 6.8%, while the mixture's median is 18.5% (central 95% of replications, 13.7–23.5%). In MNLI it is 13.3% against 20.5% (16.7–25.0%). Empirical-prior medians are 7.6% and 14.2%. That agreement is partly built in because the training panels define its components. The validation scores give a separate check on prediction.

### Sensitivity to the simulated population

To test whether the distribution generating judgments affects the apparent value of adaptive allocation ([Callahan and Catanach](https://proceedings.mlr.press/v300/callahan26a.html)), we varied the generator while keeping the mixture predictor fixed. We simulated 100 pools of 631 independent pairs under each prior, preserving the validation corpus sizes. For each pair we sampled a component, drew $p_i$ and generated 20 available votes. Given the revealed history, let $q^G$ denote the generator's prediction for the next judgment. Averaging the predictor's loss over that judgment gives $-\sum_k q^G_k\log_2 q_k$, even when the predictor and generator differ.

**Table 2. Policy loss minus equal allocation in bits per vote with the mixture predictor fixed.** Parentheses give paired Monte Carlo standard errors for simulated pools.

| Vote source | Mixture policy | Empirical policy |
|---|---:|---:|
| Mixture simulation | −0.005888 (0.000327) | −0.004277 (0.000302) |
| Empirical simulation | −0.002961 (0.000328) | −0.004536 (0.000285) |
| Human panels | −0.000911 | −0.002355 |
When the mixture generated judgments, its own policy improved most on equal allocation (Table 2). Switching to the empirical generator roughly halved that improvement and reversed the ordering of the policies. On human panels the mixture policy gained less than either simulation suggested. With the same mixture predictor, the empirical policy reduced loss by 0.00235 bits relative to equal allocation. The corresponding reduction was 0.00214 bits when both policies used the empirical predictor (Table 1).

## 9. Discussion

The advantage of the mixture at five judgments per pair is consistent with the observation that NLI disagreement follows recurring patterns ([Jiang and de Marneffe](https://aclanthology.org/2022.tacl-1.78/), [Gruber et al.](https://aclanthology.org/2024.unimplicit-1.2/)). The fitted SNLI components illustrate what a majority label can obscure. Both favor neutral, yet they assign quite different probabilities to the other responses. For a researcher estimating the distribution of judgments, those differences matter even when the most likely response stays the same ([Nie et al.](https://aclanthology.org/2020.emnlp-main.734/)).

Why did the improvement in prediction translate into so little evidence for reallocating judgments? The acquisition rule depends on the change in a forecast, so it is sensitive to the dependence between successive responses. In equation (3), two models can agree on the marginals $q$ and disagree on the joint probabilities $J$. The fifth-vote comparison illustrates how a ranking error can change which pair receives an annotation even when average gains look accurate. The simulations show that the estimated benefit also depends on the population used to evaluate the policy. They leave open whether the excess of three-way splits explains the small gain on human panels.

**Scope and limitations.** ChaosNLI selected pairs for disagreement in an earlier panel. Our results apply to similarly selected pairs with dense training panels available. Shared premises and repeat readers may induce dependencies absent from the simulations. The premise bootstrap preserves groups of hypotheses but omits variation from refitting, collecting new panels and selecting among models. We explored several policies on validation data without adjusting for multiple comparisons. The 619 reserved test pairs remain unscored.

**Implications for annotation.** At a budget of five judgments per pair, modeling the different ways readers disagree produced the clearest improvement. Equal allocation remains a reasonable default for the mixture predictor. When performance on each corpus matters, separate budgets warrant consideration because the pooled score can conceal a loss on one corpus. An independent comparison of the empirical and single-prior rules would help establish whether the additional complexity of a flexible allocation model is justified.
