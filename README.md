# Warehouse Flow Optimization

Forecast-driven slotting, deadline-aware dispatch, pick routing and truck loading for a
distribution centre — evaluated end-to-end on a discrete-event simulation, against
baselines that real warehouses actually use.

*[Türkçe açıklama aşağıda](#türkçe)*

---

## Results

Six weeks of simulated operation, five replications, measured against a baseline of ABC
slotting + earliest-due-date dispatch + S-shape routing + first-in-first-out loading —
what a competent warehouse already does.

| | Baseline | Optimised | Change |
|---|---|---|---|
| **Orders missing their truck** | 13.68% | **2.42%** | **−82%** |
| On-time rate | 0.8632 | 0.9758 | +11.3 pp |
| Walking distance per pick line | 8.16 m | 7.72 m | −5.4% |
| Mean tardiness | 1.24 h | 0.59 h | −53% |
| 95th-percentile tardiness | 8.80 h | 0.00 h | fewer than 5% of orders are late at all |

Picker headcount, shift length, loading crews, truck schedule and demand are identical in
both columns. The entire difference is which order gets picked next, what it is batched
with, where the stock sits, in what sequence the stops are visited, and what the loading
crew puts on the deck first.

Two things to hold alongside the headline. It is measured at 200 orders/day, a load where
the baseline is already past its knee: at lighter load the gap is real but smaller (see the
load sweep below). And the baseline's own five replications range from 71% to 94% on-time
depending on the congestion and truck-delay draw, while the optimised policy stays between
96.9% and 97.9%.

### Where the gain comes from

Each component was also run on its own, so the improvement can be attributed rather than
asserted. Intervals are 95% CIs on the *paired* difference — every scenario faced the
identical congestion, picker-skill and truck-delay realisation.

| Scenario | On-time Δ | 95% CI | Distance/line Δ | Misses |
|---|---|---|---|---|
| Slotting only (forecast × urgency) | +0.0005 | [−0.0004, +0.0014] | −0.3% | 13.63% |
| Dispatch only (triage) | **+0.100** | [+0.023, +0.178] | +2.7% | **3.64%** |
| Routing only (savings batching + 2-opt) | +0.022 | [−0.005, +0.050] | **−7.7%** | 11.44% |
| Loading only (triage on the deck) | +0.016 | [+0.013, +0.019] | 0.0% | 12.07% |
| **All four** | **+0.113** | [+0.036, +0.189] | −5.4% | **2.42%** |
| *(+ SLA-risk escalation in place of plain triage)* | *+0.104* | *[+0.034, +0.173]* | *−5.4%* | *3.33%* |

Five things worth reading off this table:

**Almost all the deadline benefit is one scheduling rule, and it is not machine learning.**
Triage alone takes misses from 13.68% to 3.64%, and it improved on the baseline in all five
replications. The interval is wide because the baseline's bad weeks (71% on-time in one
replication) gain enormously while its good weeks gain little. `dispatch_study` ranks the
rules directly (two replications, misses, relative to EDD):

| Rule | Misses | vs EDD |
|---|---|---|
| FIFO | 14.92% | +116% |
| **EDD** — the baseline | **6.90%** | — |
| Least slack | 9.79% | +42% |
| Least slack + ML pick-time estimate | 10.04% | +46% |
| **Triage** | **3.37%** | **−51%** |
| Triage + ML pick-time estimate | 3.42% | −50% |

Those two replications are the kinder draws, which is why EDD reads 6.9% here and 13.7% in
the five-replication table; the ordering is the same in both. EDD is not a strawman — it
is more than twice as good as FIFO. And least slack, the natural-looking next step, is a
*regression*. It minimises maximum lateness, whereas the KPI is the number of orders that
miss. Among orders due together it starts the longest one first, trading several small saves
for one large one, and it pushes big orders to the head of the queue where they fill a cart
alone and destroy batching. Triage is the online form of the Moore-Hodgson rule, the
classical answer for minimising late *counts*: stop letting orders that can no longer make
their deadline block the ones that still can.

**Loading order is a small lever with the tightest interval.** Applying the same triage
idea to the deck — load what can still make its truck first, quickest first — is worth
+1.6 points on its own, and it helped in every replication. It is a modest gain, but the
one the data is most certain about.

**The components trade against each other.** Triage *increases* walking distance by 2.7%,
because prioritising urgency breaks up batches: orders per tour fall from 6.4 to 4.5.
Routing hands that back. Neither component's number means much without the other's. Routing
on its own gives a firm 7.7% saving in walking distance, but its on-time interval crosses
zero, so no service-level gain can be claimed for it separately.

**Slotting is indistinguishable from no effect.** With a forecast that sees only the past,
the gain is +0.05 points, interval [−0.04, +0.14]. Earlier runs of this repository reported
+0.5 to +0.8 points for it. That was inflated by a leak, described under *Honest
evaluation* below.

### The two halves of shipping, measured separately

Every missed truck is attributed to the side that caused it: **picking** (the order was not
ready when the truck was loaded) or **loading** (it was ready on the staging lanes and the
crew never got to it). Misses per 100 orders:

| Scenario | Total | Picking-caused | Loading-caused |
|---|---|---|---|
| Baseline | 13.68 | 8.99 | 4.69 |
| Slotting only | 13.63 | 8.90 | 4.73 |
| Routing only | 11.44 | 7.17 | 4.28 |
| Loading only | 12.07 | 9.35 | 2.72 |
| Dispatch only (triage) | 3.64 | 0.70 | 2.94 |
| **All four** | **2.42** | **0.66** | **1.76** |
| *(+ SLA-risk escalation)* | *3.33* | *1.40* | *1.93* |

In the baseline two thirds of the misses are picking-caused. Triage removes 92% of those
(8.99 → 0.70), and then the picture inverts: in the best bundle 1.76 of the remaining 2.42
misses per 100 orders, **73%, are loading-caused**. That is the ceiling on everything
above — no amount of picking, batching or routing optimisation recovers a miss that the
crew caused. Triage also lowers loading-caused misses (4.69 → 2.94) although it never
touches the crew; why is not isolated here.

One caveat bounds how far this can be pushed. The loading side runs on constants I chose
(two loading teams, 14 s of set-up per order plus 0.05 s per unit, staging lanes for 300
orders), set by hand after the first version deadlocked, not measured on a real dock. The
crew uses 52% of its available window on average, so it is not saturated overall; the
misses come from the busiest departures, and their distribution has not been analysed.
"After fixing dispatch, loading dominates what is left" is therefore a result *conditional
on those constants*. How it moves with crew size has not been swept.

### What joins the two halves: wave release

An order is not released for picking until its truck is within `release_horizon_h` (24 h).
This is not decoration. Without it pickers run ahead on orders whose truck leaves tomorrow,
fill the staging lanes, and then block *themselves* out of the work for the vehicle actually
at the door — the simulation deadlocks outright, every picker queued behind a staging area
full of stock nobody can load yet. The horizon was swept: at 8 hours service collapses
because all the work bunches before each departure (53% on-time), and at 36 hours orders sit
on the lanes for 16 hours, which is using the dock as a warehouse.

### What did not work

Put plainly: at this point none of the three ML components has been shown to improve the
end-to-end outcome. The demand forecast (ML-1) beats the naive rules one day ahead, but the
only thing it feeds, slotting, is indistinguishable from no effect. The other two are below.
They are kept in the repository with the evidence rather than quietly dropped, and the
result is that the gains reported above come from scheduling and routing logic, not from
learned models. Whether a forecast that is scored at the slotting horizon would change that
is an open question (see *Limitations*).

**ML-2, pick-time prediction.** A linear regression fitted to observed tours (MAE 194.6 s)
beats gradient boosting (197.9 s) by 1.7%; boosting does beat the textbook formula handed
the simulator's exact constants (202.7 s) by 2.4%. Pick time really is close to linear in
lines, units and distance. Downstream it does not help: swapping the model's estimate into
triage moves misses from 3.37% to 3.42%, and into least-slack from 9.79% to 10.04%. No
better, and nominally slightly worse.

**ML-3, SLA-risk escalation.** The classifier is good at what it is asked offline:

| | Pooled AUC | Within-decision AUC | Average precision | Brier |
|---|---|---|---|---|
| Rank by slack | 0.824 | 0.803 | 0.372 | **0.080** |
| LightGBM | **0.891** | **0.891** | **0.440** | 0.117 |

It wins three of four metrics and loses on calibration. Yet using it to escalate orders
makes dispatch worse. In `dispatch_study` every threshold tried (0.2 to 0.8) gives 3.63–3.99%
misses against 3.37% for plain triage, and in the five-replication comparison the bundle
with escalation misses 3.33% against 2.42% without it: a paired difference of +0.9 points
in favour of *not* escalating, interval [+0.2, +1.6].

An earlier version of this README explained the failure by a weak top of the ranking
(average precision 0.07 against 0.25). That explanation does not survive the re-run: since
the loading stage and the leakage fix the model's average precision is *higher* than
slack's. What remains is a worse Brier score and a structural fact: the model was fitted
under one dispatch policy and is then used to change it. Whether either is the cause has
not been tested. What is established is the weaker claim — a classifier that wins the
offline ranking metrics did not make the policy better — which is why policies here are
judged end-to-end on the on-time rate and not on classifier metrics.

### Structural finding: when routing optimisation is worth anything

With a **single** cross aisle, a tour's cost is

```
total = 2 × Σ(y over stops)  +  (a one-dimensional traversal in x)
```

The first term is independent of the visiting order — every stop must be entered and
exited from the same end — and the second is already minimised by sorting on aisle, which
is exactly what S-shape does. **No routing heuristic can win.** Measured gain: 0.0%, not
approximately.

| Cross aisles | S-shape | NN + 2-opt | Gain |
|---|---|---|---|
| 1 | 820.3 m | 820.3 m | **0.0%** |
| 2 | 580.3 m | 515.2 m | 11.2% |
| **3** (this warehouse) | 456.3 m | 384.3 m | **15.8%** |
| 4 | 412.9 m | 323.5 m | 21.7% |

This determined the warehouse design rather than the other way round: real distribution
centres have front, middle and back cross aisles, and that is precisely why routing
heuristics pay off in them. The zero-gain case is pinned down by a test, because a
non-zero result there would mean the distance model was broken.

### Robustness

Under stress the models, the forecast and the slot assignment stay exactly as fitted under
normal conditions — nothing is refitted, which is what a deployed system faces.

| Condition | Baseline | Optimised | Δ on-time | 95% CI |
|---|---|---|---|---|
| Normal | 0.863 | 0.976 | +0.113 | [+0.036, +0.189] |
| Demand surge (+40%) | **0.000** | 0.939 | +0.939 | [+0.929, +0.949] |
| Heavy truck delays (×2.5) | 0.383 | 0.898 | +0.515 | [+0.337, +0.693] |
| Picker shortage (4 → 3) | **0.018** | 0.941 | +0.923 | [+0.893, +0.952] |

All four intervals exclude zero. Under a 40% demand surge or with one picker in four
missing, the baseline does not degrade gracefully — it **collapses**, to essentially zero
on-time with mean tardiness of 186 h (about eight days) and 167 h (about seven) respectively, while the
optimised policy keeps 94%. It is worth being exact about what that means: the optimised
policy holds up, but it does not hold the 95% line in any of the three stress conditions,
and under heavy truck delays it falls to 90%.

That is the practical argument for this work. Near capacity, the difference between a good
scheduling rule and a merely reasonable one is not a few points of service level; it is
whether the operation still functions when something goes wrong. Nothing was retuned for
these conditions: the same bundle that is worth 11 points on a normal six weeks is worth 92
to 94 points under a demand surge or a staffing shortage.

### The number a warehouse manager would ask for

Sweeping the arrival rate makes the same point in the form an operation can act on.
On-time rate, same four pickers throughout:

| Orders/day | Baseline | Optimised |
|---|---|---|
| 150 | 0.975 | 0.989 |
| 175 | 0.957 | 0.983 |
| 200 | 0.931 | 0.979 |
| 225 | 0.538 | 0.967 |
| 250 | 0.399 | 0.966 |
| 275 | **0.000** | 0.939 |

The baseline falls off a cliff between 200 and 225 orders/day. The optimised policy is
still at 94% at 275.

> **Holding a 95% service level, the baseline's highest swept load is 175 orders/day and
> the optimised policy's is 250 — 43% more throughput from the same building and the same
> headcount.** The sweep moves in steps of 25, so the true thresholds lie inside those
> steps and the real figure is somewhere between +25% and +57%.

Read the vertical gap and this is a service-level improvement; read the horizontal gap and
it is a capacity one. The second framing is the one that has a budget attached.

The gain also scales with load, which the headline alone hides. Misses fall from 2.5% to
1.1% at 150 orders/day (−55%), from 4.3% to 1.7% at 175 (−60%), and from 6.9% to 2.1% at
200 (−69%) — then the baseline tips over (46% misses at 225 against 3.3%). The −82% in the
headline table is the gain at a load where the baseline is already on its knee; it is not
what you would see at every load.

Two notes so the numbers can be reconciled. The sweep uses two replications per point
rather than five, and those two (replications 0 and 1) are the kinder draws: the baseline
reads 0.931 at 200 orders/day here against 0.863 for the five-replication mean in the
headline table. The ordering is unaffected. And the operating point used everywhere else,
200 orders/day, sits just beyond the baseline's own 95% ceiling (175 holds it, 200 does
not): the comparison is made where the baseline is struggling, not at a load where it
comfortably copes.

### Phase 3 deep-dive findings

Phase 3 added targeted diagnostic studies (`loading-study`, `slotting-study`, and
`ml3-study`, three replications each) to test the open hypotheses from Phase 1:

**1 · Loading bottleneck & cross-trained labor (`reports/loading_study.csv`).**
Sweeping `n_load_teams` from 1 to 4 at `staging_capacity_orders = 300` leaves `on_time_rate`
unchanged at **0.9067** (baseline: 5.85 picking + 3.49 loading misses per 100 orders) and
**0.9777** (optimised: 0.48 picking + 1.75 loading misses per 100 orders), while
`loader_utilisation` drops from 8.59% (1 team) to 2.15% (4 teams) and
`loading_window_used_pct` remains ~52.0%. Loading misses are therefore governed by the
per-truck loading window and serial dock service rate rather than team queuing. Enabling
**cross-training** (`cross_train=True`, 2 teams) so idle pickers assist overloaded trucks
raises optimised `on_time_rate` from **0.9777** to **0.9873** (**+0.96 pp**, 95% CI
`[+0.64 pp, +1.27 pp]`), halving loading misses from **1.75** to **0.76** per 100 orders
via **15.0** assists (**5.49** picker-hours over 6 weeks). Conversely, cutting
`staging_capacity_orders` below 200 triggers severe backpressure: **0.0%** on-time at
100–150 orders and **56.00%** at 200 (vs **97.77%** at 300).

**2 · Slotting horizon backtest & co-occurrence affinity (`reports/slotting_horizon_backtest.csv`, `reports/slotting_study.csv`).**
Scored over the actual **109-day** frozen slotting horizon, `lightgbm_frozen` achieves the
highest SKU rank correlation (**Spearman ρ = 0.9635**) and **91.25%** top-20% overlap
(WMAPE **0.1771**, MAE **404.21**, bias **−142.45**), outperforming `trailing_28d`
(ρ = 0.9339, 83.54% overlap, WMAPE 0.2576) and `trailing_56d` (ρ = 0.9459, 88.13%
overlap, WMAPE 0.2304), while `trailing_90d` is nearly tied on ranking (ρ = 0.9561,
90.42% overlap) with slightly lower WMAPE (**0.1669**) and bias (−56.92). Because both rank
high-volume SKUs similarly, urgency slotting adds negligible gain over ABC. **Affinity
slotting** (co-locating frequently co-ordered SKUs) does move travel:

| Evacuation policy | Slotting | On-time | Distance / line | Aisles / tour |
|---|---|---|---|---|
| Baseline (EDD + S-shape) | `abc` | 0.9067 | 8.27 m | 9.52 |
| Baseline (EDD + S-shape) | `affinity_0.7` | **0.9135** (+0.69 pp) | **8.03 m** (−0.23 m) | **7.38** |
| Optimised (Triage + 2-opt) | `abc` | 0.9777 | 7.79 m | 8.46 |
| Optimised (Triage + 2-opt) | `affinity_0.3` | **0.9782** (+0.05 pp) | **7.31 m** (−0.48 m) | **6.59** |
| Optimised (Triage + 2-opt) | `affinity_0.7` | 0.9780 (+0.03 pp) | **7.31 m** (−0.48 m) | **6.57** |

**3 · ML-3 probability calibration & on-policy retraining (`reports/ml3_study_offline.csv`, `reports/ml3_study_e2e.csv`).**
Retraining ML-3 on-policy (under triage) with richer queue-state features raises pooled
ROC-AUC from **0.8809** (`offpolicy_raw`) to **0.9582** (`onpolicy_raw`) and average
precision from **0.4140** to **0.5894** (`onpolicy_raw`) / **0.5329** (`onpolicy_isotonic`),
while isotonic calibration drops Brier score to **0.0230** (beating slack's **0.0260**
on-policy). Even after fixing both calibration and distribution shift, end-to-end
escalation still trails plain triage (**0.9777**, 2.23% missed): the best variant
(`onpolicy_isotonic@thr=0.50`) scores **0.9747** (2.53% missed, **−0.30 pp**, 95% CI
`[−0.66 pp, +0.05 pp]`), confirming that per-order risk escalation disrupts Moore-Hodgson
triage.

---

### Where the demand sits

![Warehouse heat map](docs/warehouse_heatmap.png)

Each rectangle is one rack column, coloured by the percentile rank of how often the SKU
stored there was picked. Raw pick counts follow a Zipf law and flatten a linear scale into
a single swatch, so the colour is on rank instead.

Three things are worth reading off it. The heat concentrates near the front cross aisle,
which is what a working slotting policy looks like. **The two layouts are almost the same:**
24.8% of picks fall within 20 m of the dock under both, and the mean walk to the dock is
28.05 m under ABC against 28.03 m under forecast × urgency. That is the picture behind the
slotting result in the ablation table — against a good ABC baseline, and with a forecast
that sees only the past, there is almost nothing to move. (Before the leakage fix this
dashboard showed 28.1 m against 27.9 m; the baseline did not move and only the
forecast-dependent side did, which is consistent with the leak accounting for the 0.2 m.) And the chilled zone — the
shaded band on the left, physically the closest storage to the dock — is mostly *cooler*
than the ambient aisles beside it. That is the exclusivity constraint biting: only cold SKUs may
use those slots, they face less competition for them (78% occupancy against 87% ambient),
and so the single best piece of real estate in the building is spent on moderately popular
chilled stock. Nothing in the model was told to do that; it fell out of a layout decision.

### What is optimized, where

![Optimization layers](docs/optimization_layers.png)

## What problem this solves

Getting a product out of the building is not one job. It is two decisions, made on
different time scales, from different data, by different people.

**1 · Placement — decided at goods-in, paid for over weeks.**
A pallet arrives. Does it go in a slot near the shipping ramp or far from it? A slot has
exactly one cost, its walking distance from the dock; a product has exactly one value,
how many times it will make someone walk that distance. The rule multiplies the two:

```
score = expected picks × (1 + β × same-day share)
```

and the highest-scoring product takes the nearest slot it is *permitted* to occupy —
permission being the chilled-zone and ground-level constraints. The expected picks come
from the demand forecast, so this is where the ML feeds the optimization. This is a
constrained assignment problem, and it is solved once a week.

**2 · Evacuation — decided when the vehicle is at the door, over in minutes.**
Which order is picked next, batched with what, routed how — and then, once it is standing
on the staging lanes, how does it actually get onto the truck? Three stages, each limited
by a different resource: pickers, staging capacity, and the loading crew against the time
left before departure. This is online scheduling.

### The two halves are measured separately

An order can miss its truck for two quite different reasons: it was **not picked in
time**, or it was **ready and the crew never got to it**. The simulation attributes every
miss to one side or the other, which turns an argument into a number — and that number
says which half is worth investing in. It also sets a ceiling: no amount of picking,
batching or routing optimisation can recover a miss caused by loading.

### What joins them: wave release

An order is not released for picking until its truck is within `release_horizon_h`. This
is not decoration. Without it pickers run ahead on orders whose truck leaves tomorrow,
fill the staging lanes, and then block *themselves* out of the work for the vehicle
actually at the door — the simulation deadlocks outright, every picker queued behind a
staging area full of stock nobody can load yet. The horizon was swept: at 8 hours service
collapses because all the work bunches before each departure, and at 36 hours orders sit
on the lanes for 16 hours, which is using the dock as a warehouse.

## Approach

Machine learning where a prediction is genuinely needed, classical optimization where the
decision has structure worth exploiting. Concretely:

| Half | Horizon | Decision | Method |
|---|---|---|---|
| **Placement** | weekly | which SKU goes in which slot | constrained assignment, weighted by forecast demand and urgency |
| **Evacuation** | minutes | which order is picked next, batched with what | due-date scheduling with triage |
| **Evacuation** | seconds | sequence of stops in a tour | nearest neighbour + 2-opt |
| **Evacuation** | at the door | what goes on the deck when it will not all fit | triage again — save what is still savable |

Reinforcement learning was considered and rejected. It photographs well and defends
badly: the state space here is enormous, the reward is sparse and delayed, and the
resulting policy is almost impossible to explain to the operations manager who has to
sign off on it. The methods above are auditable, and each one can be argued for on its
own terms.

## The data

The warehouse geometry is synthetic — no public dataset contains real slot layouts, and
nothing would be gained by pretending otherwise. The **demand** side is not invented: it
is calibrated from the [UCI Online Retail II](https://archive.ics.uci.edu/dataset/502/online+retail+ii)
dataset, roughly a million real invoice lines from a UK wholesaler over two years.

`python -m src.calibration.fit_parameters` downloads it, cleans it, and estimates:

| Parameter | Feeds |
|---|---|
| Popularity distribution across SKUs | how skewed demand is — the reason slotting matters at all |
| Lines per order | tour length, and therefore routing |
| Units per line | handling time |
| Weekday and month multipliers | the seasonality the forecast model has to learn |

Two patterns that came out of the real data and would not have been guessed:

- **Saturday nearly stops** (multiplier ≈ 0.32). This is a wholesaler, not a shop.
- **The peak is November, not December** (1.57 vs 1.16). It supplies retailers, so its own
  peak lands a month or two before theirs — stock has to reach the shelves *before*
  Christmas, not during it.

Cleaning is audited rather than assumed: every rule reports how many rows it removed, in
`reports/` and in notebook 1. Cancellations and exact duplicates dominate. Nothing is
dropped for being an outlier in demand — a huge wholesale order is exactly the kind of
event a warehouse has to survive.

If the download is unavailable the pipeline still runs on documented parametric defaults
and records `source: fallback`, so no report ever silently misrepresents where its numbers
came from.

## The simulation

A SimPy discrete-event model of a mid-size DC: 20 aisles × 24 bays × 2 rack faces ×
3 levels = 2,880 slots, 2,400 SKUs (about 83% occupancy, so slots are genuinely
contested), three cross aisles, four outbound trucks a day, four pickers on a 17-hour
shift, two loading teams and staging lanes for 300 orders.

**Deadlines are not invented numbers.** Each order is assigned to a departing truck, and

```
deadline = planned departure − staging buffer
```

Trucks then arrive early, on time or late from a right-skewed delay distribution and queue
for a limited number of dock doors. A late truck quietly relaxes its orders; an early one
tightens them; an order that misses its truck rolls to the next departure and is counted
late against the promise it was given.

### The operating point is deliberate

The warehouse runs at about 82% picker utilisation, and the baseline misses 13.7% of its
promises on average over five replications (5.8% to 29% depending on the draw). That is
chosen, not accidental. Well below it the gap between policies is small; above it the
queue tips over — the transition is sharp, as queueing systems near capacity always are,
and `reports/load_curve.csv` traces it. Real warehouses live on
exactly this cliff edge, which is why scheduling them well is worth anything at all.

It is also why the baseline's own results scatter so widely between replications: at this
load, whether a given six weeks goes well depends heavily on which congestion and truck
delay realisation it happened to draw.

### Two KPIs, kept separate

`on_time` asks whether an order left on the truck it was promised — the warehouse's own
performance, the part pickers control. `tardiness` measures lateness against the promised
departure *clock*, which includes the carrier's own delay. An order can be on time and
still carry tardiness, because it caught the right truck and that truck left the yard
late. Collapsing the two would either blame the warehouse for carrier delays or hide them.

## Honest evaluation

The single biggest risk in a simulation-based project is that the author's own generator
becomes a self-fulfilling prophecy. Five defences:

**Real calibration.** The demand distributions are estimated, not chosen.

**Hidden factors.** The simulator's timing uses instantaneous congestion, per-picker skill
and residual noise, none of which is ever exposed as a model feature. Irreducible error is
built in, so no model can score suspiciously well by rediscovering the generator.

**Mechanically tested leakage.** Rather than trusting the feature code to be
look-ahead-free, the test suite perturbs the target on one day and asserts that no feature
for that day moves. Another test asserts the simulator's true popularity parameter never
reaches the model.

This defence has a history worth stating. It originally covered the training features but
not the forecast that drives slotting, whose rows were read out of a frame built over the
*whole* history, so day t+50 carried the realised demand of day t+49. Slotting therefore
looked better than it was (+0.5 to +0.8 points). It was found on review, fixed by freezing
the history features at the cut-off (`build_horizon_features`), and now has its own tests.
The scenarios that do not use the forecast reproduce to four decimals across the fix
(baseline 0.8632, dispatch only 0.9636, routing only 0.8856), which isolates the change to
the forecast-dependent ones. One consequence remains: the ML-1 backtest measures
one-day-ahead accuracy (12.4% better than the best naive rule), not the multi-week frozen
forecast that slotting actually uses, and that forecast has not been scored separately.

**Baselines that are not strawmen.** ABC slotting on trailing demand, earliest-due-date
dispatch, and S-shape routing are what competent warehouses do. Beating a random layout
would prove nothing.

**Common random numbers.** Congestion, picker skill and truck delays are drawn before the
run from a stream that does not depend on the policy, and every scenario replays the same
draws. Run-to-run variation in the baseline is large — on-time rate swings between about
71% and 94% depending only on which congestion and delay realisation a replication drew.
Without pairing, that noise would swamp the effect entirely.

## Platform, Digital Twin & Phase 5 Extensions

Beyond the core simulation benchmark, the repository provides an integrated digital-twin
replay layer, bidirectional ERP/WMS interfaces, a REST API, container deployment, and
configurable Phase 5 operational extensions:

- **Offline 3D Replay Viewer (`src/replay/`, `app/viewer3d/viewer.html`) & v1 Contract
  (`docs/replay_contract.md`, `src/replay/contract.py`):** Captures 13 validated event
  types (`events.parquet`, `layout.json`, `run_meta.json`) from simulation runs and exports
  deterministic `replay.json` bundles plus self-contained offline Three.js HTML viewers
  (`replay.html`) with playback controls, picker/putaway/truck animation, and staging traces.
- **Bidirectional ERP / WMS Adapter (`src/erp/`) & Live ERP Upload (`app/erp_workflow.py`):**
  Maps warehouse master data (`storage_type`, `storage_bin`, `product`,
  `fixed_bin_assignment`, `resource`) and 7 document tables (`inbound_delivery`,
  `transport_unit`, `wave`, `outbound_delivery_order`, `odo_item`, `warehouse_order`,
  `warehouse_task`) between engine frames, event logs, and CSV imports with schema
  validation, `mapping.yaml` column aliasing, explicit `rejects.csv` reporting, and an
  interactive Live ERP Upload workflow.
- **REST API (`src/api/`) & Container Deployment (`Dockerfile`, `docker-compose.yml`):**
  Starlette/Uvicorn HTTP service exposing OpenAPI documentation (`/docs`) for simulation,
  replay, and ERP operations alongside containerized API + Streamlit dashboard services.
- **Interactive 11-Tab Streamlit Dashboard (`app/dashboard.py`, `app/whatif.py`):**
  Bilingual (EN/TR) executive and technical cockpit spanning Overview, Warehouse,
  Placement, Evacuation, Order Journey, Optimization Map, Putaway, What-If & ROI
  calculator, 3D Replay, Live ERP Upload, and Results.
- **Unified CLI & Parallel Runner (`src/cli.py`, `wfo`, `src/experiments/_parallel.py`):**
  Single entrypoint (`python -m src.cli <command>` or installed `wfo` script) with
  `--workers` `ProcessPoolExecutor` parallelism across experiment sweeps.
- **Phase 5 Operational Extensions:** Configurable engine and policy extensions for
  `or_opt` and `congestion_aware` routing (`src/policies/routing.py`), costed rolling
  re-slotting accounting for picker relocation effort (`src/policies/reslotting.py`),
  planned wave release schedules, multi-zone picking, shared putaway/picking labor pools,
  and reserve-to-pick-face replenishment.

### Phase 5 experimental results

**Routing heuristics across cross aisles (`reports/routing_benchmark.csv`, 300 tours/row, 2,880 slots).**
Or-opt sub-chain relocation and congestion-aware routing widen the gain over S-shape whenever cross aisles exist, while still tying at exact `0.0%` for a single cross aisle:

| Cross aisles | `s_shape` | `nn_2opt` (vs S-shape) | `nn_or_opt` (vs S-shape) | `congestion_aware` (vs S-shape) |
|---|---|---|---|---|
| 1 | 624.75 m | 624.75 m (0.00%) | 624.75 m (0.00%) | 624.75 m (0.00%) |
| 2 | 481.70 m | 426.93 m (−11.37%) | 424.87 m (−11.80%) | 423.92 m (−12.00%) |
| 3 | 360.87 m | 311.90 m (−13.57%) | 309.84 m (−14.14%) | 309.82 m (−14.15%) |
| 4 | 331.94 m | 269.52 m (−18.80%) | 267.09 m (−19.54%) | 266.96 m (−19.58%) |

**Costed rolling re-slotting (`reports/reslotting_study.csv`, 2,400 SKUs over 42 days).**
Under stationary long-run SKU popularity, re-slotting every week to chase trailing 14-day fluctuations chases sample noise: across budgets from 25 moves/week (`144` moves, `3.74 h` labor) to unconstrained (`2,912` moves, `73.33 h` labor), both pick travel (`+242.1 km` to `+855.4 km`) and total net hours worsen (`−62.22 h` to `−279.95 h`). Static slotting therefore wins unless true product-lifecycle regime shifts occur.

**Operational realism sweeps (`reports/operations_study.csv`, 3 CRN replications, 6 weeks).**
Adding dock-side waves, zone partitions, shared putaway labor, or forward-pick replenishment exposes real operational friction relative to the frictionless `baseline_opt` (`0.9777` on-time, `7.78 m/line`):

| Scenario | On-time | Δ vs `baseline_opt` (95% CI) | Dist / line | Key operational driver |
|---|---|---|---|---|
| `baseline_opt` | 0.9777 | — | 7.78 m | Continuous release, dedicated putaway |
| `planned_waves_4x` | 0.8902 | −8.75 pp [−9.08, −8.43] | 7.17 m | Batching rises (4.51/tour); wave queuing costs SL |
| `planned_waves_2x` | 0.8469 | −13.08 pp [−13.39, −12.76] | 7.09 m | Wider wave bunching drops dwell to 11.95 h |
| `zone_picking_2z` | 0.8783 | −9.94 pp [−10.76, −9.13] | 7.73 m | 5,874 consolidation handoffs + front-zone skew |
| `shared_labor` | 0.8964 | −8.13 pp [−9.98, −6.27] | 6.98 m | Pickers spend 907.6 h on inbound putaway |
| `replenishment` | 0.7106 | −26.71 pp [−28.45, −24.96] | 6.45 m | 13,153 forward-pick refills compete with picks |
| `realistic_combined` | 0.7712 | −20.65 pp [−22.84, −18.46] | 6.56 m | 4× waves + shared labor + 16,909 replenishments |

## Repository layout

```
config.py                    every tunable parameter, in one file
src/cli.py                   unified CLI entrypoint (`python -m src.cli` / `wfo`)
src/calibration/             download, clean and fit parameters from real data
src/simulation/              warehouse, catalog, orders, trucks, SimPy engine
src/features/                demand features (leakage-free by construction)
src/models/                  ML-1 demand, ML-2 pick time, ML-3 SLA risk
src/policies/                slotting, reslotting, dispatch, batching, routing
src/experiments/             comparison, ablation, Phase 1 & Phase 3 studies, parallel runner
src/replay/                  v1 event log contract, layout, track builder, 3D HTML & compare exporter
src/erp/                     WMS/ERP schema, bidirectional adapter, document builder, CSV I/O
src/reporting/               standalone offline HTML/Markdown/JSON executive report generator
src/api/                     Starlette/Uvicorn REST API with OpenAPI `/docs`
app/dashboard.py             11-tab Streamlit demo (Turkish and English, cold-start enabled)
app/cold_start.py            lightweight leakage-free fallback context without LightGBM cache
app/whatif.py                What-If simulation backend, ROI calculator, 3D replay helper
app/erp_workflow.py          Live ERP CSV upload, validation, and scenario execution workflow
app/viewer3d/viewer.html     self-contained offline 3D replay viewer (aisle heat & inspector)
app/viewer3d/compare_viewer.html  side-by-side synchronized dual-canvas 3D comparison viewer
app/theme.py                 palette, CSS, and the one place the building is drawn
app/svg_map.py               animated floor plan for the order journey
app/i18n.py                  TR/EN string table
docs/replay_contract.md      v1 replay and ERP interface specification
notebooks/                   calibration + EDA, then models + results
tests/                       geometry, optimality, leakage, simulation, replay, ERP, API tests
data/sample/                 committed extracts so the data is visible without running anything
reports/                     result tables, committed so the numbers can be checked
Dockerfile                   container image definition for API and dashboard services
docker-compose.yml           multi-service local stack definition
CHANGELOG.md                 release history from v0.1.0 through v1.0.0
```

## Running it

```bash
python -m venv .venv && .venv/Scripts/activate   # source .venv/bin/activate on Unix
pip install -r requirements.txt
```

Tested on Python 3.14 (numpy 2.5, pandas 3.1, lightgbm 4.7, simpy 4.1). Running the
notebooks additionally needs `pip install -r requirements-dev.txt`. Installing the package
(`pip install -e .`) also registers the `wfo` console script.

```bash
# Unified CLI (or replace `python -m src.cli` with `wfo`)
python -m src.cli calibrate                  # download + clean + calibrate (~2 min)
python -m src.cli generate                   # build all datasets (~5 s)
python -m src.cli evaluate                   # three models vs their baselines
python -m src.cli compare --workers 8        # scenario comparison + ablation
python -m src.cli dispatch-study --workers 8 # why the obvious dispatch upgrades fail
python -m src.cli stress-test --workers 8    # does the gain survive abnormal conditions
python -m src.cli load-curve --workers 8     # where the warehouse tips over
python -m src.cli loading-study --workers 8  # loading crew, cross-training & staging sweeps
python -m src.cli slotting-study --workers 8 # 109-day horizon backtest & affinity slotting
python -m src.cli ml3-study --workers 8      # ML-3 calibration & on-policy retraining study
python -m src.cli routing-reslotting-study --workers 8  # Or-opt routing & rolling re-slotting
python -m src.cli operations-study --workers 8          # waves, zones, shared labor & replenishment
python -m src.cli profile-study --workers 12            # proactive s,S, balanced zones & B2C vs B2B
python -m src.cli report --out reports/executive_report.html --lang en  # standalone HTML/MD/JSON report
python -m src.cli replay-export tests/fixtures/replay_mini --out ./out  # offline 3D HTML (add --compare DIR)
python -m src.cli erp-import tests/fixtures/replay_mini --out ./out     # validate ERP CSVs
python -m src.cli api --host 127.0.0.1 --port 8000                      # Starlette REST API
python -m src.cli dashboard                  # 11-tab interactive Streamlit app
pytest tests/                                # full test suite

# REST API & Docker
uvicorn src.api:app --reload                 # OpenAPI docs at http://127.0.0.1:8000/docs
docker compose up --build                    # containerized API + dashboard stack
```

Everything is seeded from `config.py`, so two people running these commands get identical
numbers.

## Limitations

Stated plainly, because a project that lists none has not looked:

- **Synthetic warehouse geometry & unmeasured loading constants.** No public dataset
  contains real warehouse slot layouts, so facility dimensions and physical truck-loading
  constants (two teams, 14 s set-up per order, 0.05 s per unit) are assumed rather than
  measured on a real dock; Phase 3's `loading-study` characterizes sensitivity across
  crew counts (1–4), cross-training, and staging limits (100–300).
- **Cross aisles cost no storage.** The middle cross aisle gives the picker the travel
  shortcut a real corridor would, without consuming the bays it would physically occupy.
  In the 3D replay (`docs/replay_contract.md`), the viewer opens a visual gap while
  simulation travel distances remain computed on the unmodified grid. Since routing gain is
  measured against S-shape *in the same layout*, the comparison is unaffected, though the
  absolute slot count is optimistic by roughly one bay-row per cross aisle.
- **Single-retailer demand calibration.** Demand is calibrated from one UK wholesaler's
  invoices (~25 lines per order); a consumer e-commerce fulfilment operation with 1–3 lines
  per order would behave differently.
- **Extended operational modes are opt-in.** Phase 1's core benchmark runs with single-deep
  bins, static initial slotting, dedicated putaway crew, and fixed wave horizon so published
  results remain directly comparable; rolling re-slotting (`src/policies/reslotting.py`),
  reserve replenishment, zone picking, planned wave schedules, and shared putaway labor are
  implemented in Phase 5 as configurable extensions rather than retroactive edits to the
  Phase 1 baseline numbers.

## Phase 6 (`v1.0.0`): Digital Twin v2, Executive Report & Bottleneck Remediation

Version `1.0.0` closes the operational bottlenecks exposed in Phase 5, adds a standalone
executive reporting engine, upgrades the offline 3D viewer, and adds zero-setup cold-start
mode plus AST/OpenAPI quality gates:

- **3D Digital Twin v2 (`app/viewer3d/viewer.html`, `app/viewer3d/compare_viewer.html`, `src/replay/export.py`):**
  Aisle heat-map floor overlay, interactive order/truck lifecycle inspector highlighting
  exact pick bins → staging → dock door paths, and a synchronized side-by-side dual-canvas
  Baseline vs Optimised comparison viewer (`--compare` flag and dashboard tab).
- **Standalone Executive Report (`src/reporting/executive.py`, `GET /reports/executive`):**
  Zero-dependency print-ready HTML (with pure inline SVG ablation & load-curve charts),
  Markdown, and JSON reports in English and Turkish, available via `python -m src.cli report`,
  the REST API, and one-click dashboard downloads.
- **Cold-Start Demo Mode (`app/cold_start.py`) & Quality Gates (`tests/test_phase6_quality_and_coldstart.py`):**
  Automatic leakage-free fallback context when no cached LightGBM bundle exists, plus AST,
  `__all__`, wildcard-import, notebook JSON, and OpenAPI 3.1 route-parity gates.

### Phase 6 experimental results (`reports/bottleneck_remediation.csv`, `reports/b2c_vs_b2b_study.csv`)

**Remediating Phase 5 bottlenecks (3 CRN replications, 6 weeks):**

| Scenario | On-time | Δ vs `baseline_opt` (95% CI) | Dist / line | Key finding |
|---|---|---|---|---|
| `baseline_opt` | 0.9777 | — | 7.78 m | Frictionless reference |
| `zone_contiguous_2z` | 0.8783 | −9.94 pp [−10.76, −9.13] | 7.73 m | Front-zone skew starves back zone |
| `zone_balanced_2z` | **0.9746** | −0.31 pp [−0.56, −0.06] | **6.76 m** | Recovers **+9.63 pp** & cuts walk **−1.02 m/line** |
| `replen_reactive` | 0.7106 | −26.71 pp [−28.45, −24.96] | 6.45 m | 13,153.3 inline stockouts block pickers |
| `replen_proactive_sS` | **0.8425** | −13.52 pp [−15.78, −11.26] | 6.76 m | **+13.19 pp** recovery; stockouts **−79%** (2,776.3) |
| `smart_ops_combined` | 0.8114 | −16.63 pp [−19.24, −14.01] | **5.37 m** | Lowest walk/line (−31.0% vs reference) |

**B2B wholesale vs B2C e-commerce profile comparison (3 paired replications, 4× wave pooling for B2C):**

| Profile | `baseline` on-time (dist/line, orders/tour) | `full_optimised` on-time (dist/line, orders/tour) | Takeaway |
|---|---|---|---|
| `B2B_wholesale` (~25 lines) | 0.9400 (9.46 m, 3.30) | **0.9847** (**8.80 m**, 2.30) | +4.47 pp on-time, −6.97% walk/line |
| `B2C_ecommerce` (1–4 lines) | 0.8996 (**8.08 m**, **18.83**) | 0.9044 (9.14 m, 7.87) | Aisle-overlap `batch_savings` exits early on tiny baskets (+13.1% walk) |

## Future work

Field measurement of dock set-up and loading service times on a live facility, and a
density-aware B2C batching policy that avoids early stopping on non-overlapping 1–2 line
e-commerce orders.

---

<a name="türkçe"></a>

## Türkçe

### Sonuçlar

Altı haftalık simüle operasyon, beş replikasyon. Karşılaştırma tabanı: ABC yerleştirme +
EDD sevkiyat + S-shape rota + ilk gelen ilk yüklenir (FIFO) yükleme — yani yetkin bir
deponun zaten yaptığı şey.

| | Baseline | Optimize | Değişim |
|---|---|---|---|
| **Kamyonunu kaçıran sipariş** | %13,68 | **%2,42** | **−%82** |
| Zamanında sevk oranı | 0,8632 | 0,9758 | +11,3 puan |
| Toplama satırı başına yürüme | 8,16 m | 7,72 m | −%5,4 |
| Ortalama gecikme | 1,24 sa | 0,59 sa | −%53 |
| p95 gecikme | 8,80 sa | 0,00 sa | siparişlerin %5'inden azı hiç geç kalıyor |

Toplayıcı sayısı, vardiya, yükleme ekipleri, tır programı ve talep iki sütunda da **aynı**.
Bütün fark; hangi siparişin sıradaki olduğu, neyle gruplandığı, stoğun nerede durduğu,
durakların hangi sırayla gezildiği ve yükleme ekibinin araca önce neyi koyduğu.

Manşetle birlikte akılda tutulması gereken iki şey var. Ölçüm günde 200 siparişte yapıldı;
baseline'ın zaten dizlerinin büküldüğü bir yük. Daha hafif yükte fark gerçek ama daha küçük
(aşağıdaki yük taramasına bakın). Ayrıca baseline'ın kendi beş replikasyonu, tıkanıklık ve
tır gecikmesi çekilişine göre %71 ile %94 arasında değişiyor; optimize politika ise %96,9 ile
%97,9 arasında kalıyor.

### Kazanç nereden geliyor

| Senaryo | Zamanında Δ | %95 GA | Mesafe/satır Δ | Kaçırma |
|---|---|---|---|---|
| Sadece yerleştirme (tahmin × aciliyet) | +0,0005 | [−0,0004, +0,0014] | −%0,3 | %13,63 |
| Sadece sevkiyat (triage) | **+0,100** | [+0,023, +0,178] | +%2,7 | **%3,64** |
| Sadece rota (tasarruf gruplama + 2-opt) | +0,022 | [−0,005, +0,050] | **−%7,7** | %11,44 |
| Sadece yükleme (araçta triage) | +0,016 | [+0,013, +0,019] | %0,0 | %12,07 |
| **Dördü birlikte** | **+0,113** | [+0,036, +0,189] | −%5,4 | **%2,42** |
| *(+ düz triage yerine SLA risk eskalasyonu)* | *+0,104* | *[+0,034, +0,173]* | *−%5,4* | *%3,33* |

Bu tablodan okunacak beş şey var:

**Teslim süresi kazancının neredeyse tamamı tek bir çizelgeleme kuralından geliyor ve o
kural makine öğrenmesi değil.** Triage tek başına kaçırmayı %13,68'den %3,64'e indiriyor ve
beş replikasyonun beşinde de baseline'ı geçiyor. Aralığın geniş olmasının sebebi şu:
baseline'ın kötü haftaları (bir replikasyonda %71) çok kazanıyor, iyi haftaları az.
`dispatch_study` kuralları doğrudan sıralıyor (iki replikasyon, kaçırma, EDD'ye göre):

| Kural | Kaçırma | EDD'ye göre |
|---|---|---|
| FIFO | %14,92 | +%116 |
| **EDD** — baseline | **%6,90** | — |
| Least slack | %9,79 | +%42 |
| Least slack + ML süre tahmini | %10,04 | +%46 |
| **Triage** | **%3,37** | **−%51** |
| Triage + ML süre tahmini | %3,42 | −%50 |

Bu iki replikasyon daha kolay çekilişler; EDD'nin burada %6,9, beş replikasyonluk tabloda
%13,7 okunmasının sebebi bu. Sıralama ikisinde de aynı. EDD bir korkuluk değil: FIFO'dan iki
kattan fazla iyi. Doğal görünen bir sonraki adım olan least-slack ise bir **gerileme**.
Sebebi şu: least-slack *maksimum gecikmeyi* azaltır, oysa KPI geç kalan sipariş **sayısı**.
Aynı anda teslim edilecek işler arasında en uzun olanı öne alır — birkaç küçük kurtarışı bir
büyüğüne feda eder — ve büyük siparişleri kuyruğun başına taşıyarak arabayı tek başına
doldurup gruplamayı bozar. Triage ise geç iş *sayısını* azaltmanın klasik cevabı olan
Moore-Hodgson kuralının çevrimiçi biçimi: artık teslim süresini tutturamayacak siparişlerin,
hâlâ tutturabilecek olanları engellemesine izin verme.

**Yükleme sırası küçük bir kaldıraç, ama aralığı en dar olanı.** Aynı triage fikrini araca
uygulamak — hâlâ kamyonunu yakalayabilecek olanı önce, içinde de en hızlı yüklenebileni
önce yüklemek — tek başına +1,6 puan değerinde ve her replikasyonda işe yaradı. Mütevazı
bir kazanç, ama verinin en emin olduğu kazanç.

**Bileşenler birbiriyle takas ilişkisinde.** Triage yürüme mesafesini %2,7 *artırıyor*,
çünkü aciliyeti önceliklendirmek grupları bozuyor: tur başına sipariş 6,4'ten 4,5'e iniyor.
Rota optimizasyonu bunu geri veriyor. Hiçbir bileşenin sayısı diğeri olmadan tek başına
anlamlı değil. Rota tek başına yürüme mesafesinde sağlam bir %7,7 tasarruf sağlıyor, ama
zamanında sevk aralığı sıfırı kesiyor; dolayısıyla ona tek başına bir servis seviyesi
kazancı atfedilemez.

**Yerleştirme, hiç etki yokluğundan ayırt edilemiyor.** Yalnızca geçmişi gören bir tahminle
kazanç +0,05 puan, aralık [−0,04, +0,14]. Bu reponun önceki koşuları bunun için +0,5 ile
+0,8 puan raporluyordu. Bu rakam bir sızıntıyla şişmişti; aşağıda *Dürüst değerlendirme*
altında anlatılıyor.

### Sevkiyatın iki yarısı ayrı ayrı ölçülüyor

Kaçırılan her kamyon, sebep olan tarafa yazılıyor: **toplama** (kamyon yüklendiğinde sipariş
hazır değildi) ya da **yükleme** (hazırlama alanında hazırdı ve ekip ona sıra getiremedi).
100 siparişte kaçırma:

| Senaryo | Toplam | Toplama kaynaklı | Yükleme kaynaklı |
|---|---|---|---|
| Baseline | 13,68 | 8,99 | 4,69 |
| Sadece yerleştirme | 13,63 | 8,90 | 4,73 |
| Sadece rota | 11,44 | 7,17 | 4,28 |
| Sadece yükleme | 12,07 | 9,35 | 2,72 |
| Sadece sevkiyat (triage) | 3,64 | 0,70 | 2,94 |
| **Dördü birlikte** | **2,42** | **0,66** | **1,76** |
| *(+ SLA risk eskalasyonu)* | *3,33* | *1,40* | *1,93* |

Baseline'da kaçırmaların üçte ikisi toplama kaynaklı. Triage bunların %92'sini ortadan
kaldırıyor (8,99 → 0,70) ve sonra tablo tersine dönüyor: en iyi pakette kalan 100'de 2,42
kaçırmanın 1,76'sı, yani **%73'ü yükleme kaynaklı**. Yukarıdaki her şeyin tavanı bu:
ekibin yol açtığı bir kaçırmayı hiçbir toplama, gruplama veya rota optimizasyonu geri
kazanamaz. Triage ekibe hiç dokunmadığı hâlde yükleme kaynaklı kaçırmaları da azaltıyor
(4,69 → 2,94); nedeni burada ayrıştırılmadı.

Bunun ne kadar ileri taşınabileceğini bir uyarı sınırlıyor. Yükleme tarafı benim seçtiğim
sabitlerle çalışıyor (iki yükleme ekibi, sipariş başına 14 sn hazırlık ve birim başına
0,05 sn, 300 siparişlik hazırlama şeritleri). Bunları ilk sürüm kilitlenince elle ayarladım;
gerçek bir rampadan ölçülmüş değiller. Ekip, mevcut pencerenin ortalama %52'sini kullanıyor;
yani genel olarak doymuş değil. Kaçırmalar en yoğun kalkışlardan geliyor ve bunların
dağılımı analiz edilmedi. "Sevkiyat düzelince geriye kalanda yükleme baskın" sonucu bu yüzden
*bu sabitlere bağlı* bir sonuç. Ekip büyüklüğüne göre nasıl değiştiği taranmadı.

### İki yarıyı birbirine bağlayan kural: dalga bırakma

Bir sipariş, kamyonu `release_horizon_h` (24 sa) saatten yakın olana kadar toplamaya
açılmaz. Bu süs değil: bu kural olmadan toplayıcılar yarın kalkacak kamyonun işini önden
toplar, hazırlama alanını doldurur ve **kendilerini** kapıdaki araca ait işten kilitler —
simülasyon tamamen kilitleniyor, her toplayıcı henüz yüklenemeyecek malla dolu bir alanın
arkasında kuyruğa giriyor. Pencere taranarak seçildi: 8 saatte iş teslim anına sıkışıp
servis çöküyor (%53 zamanında), 36 saatte ise siparişler alanda 16 saat bekliyor ki bu da
dock'u depo olarak kullanmak demek.

### İşe yaramayanlar

Açıkça söylemek gerekirse: şu an üç ML bileşeninin hiçbiri uçtan uca sonucu iyileştirdiği
gösterilmiş değil. Talep tahmini (ML-1) bir-gün-ilerisi doğrulukta naif kuralları geçiyor,
ama beslediği tek şey olan yerleştirme etki yokluğundan ayırt edilemiyor. Diğer ikisi
aşağıda. Sessizce düşürülmek yerine kanıtlarıyla repoda duruyorlar ve sonuç şu: yukarıda
raporlanan kazançlar öğrenilmiş modellerden değil, çizelgeleme ve rota mantığından geliyor.
Yerleştirme ufkunda puanlanan bir tahminin bunu değiştirip değiştirmeyeceği açık bir soru
(bkz. *Sınırlar*).

**ML-2 (toplama süresi):** Gözlenen turlara uydurulmuş doğrusal regresyon (MAE 194,6 sn)
gradient boosting'i (197,9 sn) %1,7 farkla geçiyor; boosting ise simülatörün tam sabitlerini
almış ders kitabı formülünü (202,7 sn) %2,4 farkla geçiyor. Toplama süresi gerçekten satır,
adet ve mesafede neredeyse doğrusal. Aşağı akışta işe yaramıyor: modelin tahminini triage'a
takmak kaçırmayı %3,37'den %3,42'ye, least-slack'e takmak %9,79'dan %10,04'e çıkarıyor.
Daha iyi değil, nominal olarak biraz daha kötü.

**ML-3 (SLA risk eskalasyonu):** Sınıflandırıcı çevrimdışı istenen şeyde iyi:

| | Havuzlanmış AUC | Karar-içi AUC | Average precision | Brier |
|---|---|---|---|---|
| Slack ile sıralama | 0,824 | 0,803 | 0,372 | **0,080** |
| LightGBM | **0,891** | **0,891** | **0,440** | 0,117 |

Dört metriğin üçünü kazanıyor, kalibrasyonda kaybediyor. Yine de siparişleri eskale etmek
için kullanmak sevkiyatı kötüleştiriyor. `dispatch_study`'de denenen her eşik (0,2–0,8)
düz triage'ın %3,37'sine karşı %3,63–3,99 kaçırma veriyor; beş replikasyonluk
karşılaştırmada eskalasyonlu paket %3,33, eskalasyonsuz paket %2,42 kaçırıyor: eskalasyon
*yapmamak* lehine eşleştirilmiş +0,9 puan fark, aralık [+0,2, +1,6].

Bu README'nin önceki sürümü başarısızlığı sıralamanın zayıf tepesiyle açıklıyordu (average
precision 0,07'ye karşı 0,25). Bu açıklama yeniden koşuyu atlatamıyor: yükleme aşaması ve
sızıntı düzeltmesinden sonra modelin average precision'ı slack'inkinden *yüksek*. Geriye
kalan, daha kötü bir Brier skoru ve yapısal bir gerçek: model tek bir sevkiyat politikası
altında eğitildi ve sonra o politikayı değiştirmek için kullanılıyor. İkisinden birinin
sebep olup olmadığı test edilmedi. Kanıtlanmış olan daha zayıf iddia: çevrimdışı sıralama
metriklerini kazanan bir sınıflandırıcı politikayı daha iyi yapmadı; politikaların burada
sınıflandırıcı metrikleriyle değil, uçtan uca zamanında sevk oranıyla yargılanmasının
sebebi de bu.

### Yapısal bulgu: rota optimizasyonu ne zaman değerli

Tek çapraz koridorda bir turun maliyeti şuna ayrışıyor:

```
toplam = 2 × Σ(durakların y'si)  +  (x ekseninde tek boyutlu tur)
```

İlk terim ziyaret sırasından **tamamen bağımsız** — her durağa aynı uçtan girilip aynı
uçtan çıkılır — ikincisi ise zaten koridora göre sıralamakla optimal çözülür, ki S-shape'in
yaptığı tam olarak budur. **Hiçbir rota sezgiseli kazanamaz.** Ölçülen kazanç: yaklaşık
değil, tam olarak %0,0.

| Çapraz koridor | S-shape | NN + 2-opt | Kazanç |
|---|---|---|---|
| 1 | 820,3 m | 820,3 m | **%0,0** |
| 2 | 580,3 m | 515,2 m | %11,2 |
| **3** (bu depo) | 456,3 m | 384,3 m | **%15,8** |
| 4 | 412,9 m | 323,5 m | %21,7 |

Bu bulgu depo tasarımını belirledi, tersi değil: gerçek dağıtım merkezlerinde ön, orta ve
arka çapraz koridorlar vardır ve rota sezgisellerinin orada işe yaramasının sebebi tam
olarak budur. Sıfır kazanç durumu bir testle sabitlendi, çünkü orada sıfırdan farklı bir
sonuç mesafe modelinin bozuk olduğu anlamına gelir.

### Dayanıklılık

Stres altında modeller, tahmin ve slot ataması **normal koşullarda eğitildiği gibi
kalıyor** — hiçbiri yeniden eğitilmiyor. Sahaya alınmış bir sistemin karşılaştığı durum da
budur.

| Koşul | Baseline | Optimize | Δ zamanında | %95 GA |
|---|---|---|---|---|
| Normal | 0,863 | 0,976 | +0,113 | [+0,036, +0,189] |
| Talep patlaması (+%40) | **0,000** | 0,939 | +0,939 | [+0,929, +0,949] |
| Ağır tır gecikmesi (×2,5) | 0,383 | 0,898 | +0,515 | [+0,337, +0,693] |
| Personel eksikliği (4 → 3) | **0,018** | 0,941 | +0,923 | [+0,893, +0,952] |

Dört aralığın dördü de sıfırı dışarıda bırakıyor. Talep %40 arttığında ya da toplayıcıların
dörtte biri eksildiğinde baseline kademeli bozulmuyor, **çöküyor** — zamanında sevk fiilen
sıfıra iniyor, ortalama gecikme sırasıyla 186 sa (yaklaşık sekiz gün) ve 167 sa (yaklaşık
yedi gün) — optimize politika ise %94'ü koruyor. Bunun tam olarak ne demek olduğunu
söylemekte fayda var: optimize politika ayakta kalıyor, ama üç stres koşulunun hiçbirinde
%95 çizgisini tutamıyor ve ağır tır gecikmesinde %90'a düşüyor.

Bu çalışmanın pratik gerekçesi budur. Kapasiteye yakın çalışırken iyi bir çizelgeleme
kuralıyla makul bir kural arasındaki fark birkaç puanlık servis seviyesi değil, bir şeyler
ters gittiğinde operasyonun ayakta kalıp kalmadığıdır. Bu koşullar için hiçbir şey yeniden
ayarlanmadı: normal bir altı haftada 11 puan değerinde olan aynı paket, talep patlamasında
ya da personel eksikliğinde 92 ile 94 puan değerinde.

### Bir depo müdürünün soracağı sayı

Sipariş geliş hızını taramak aynı noktayı operasyonun eyleme dökebileceği biçimde
gösteriyor. Zamanında sevk oranı, boyunca aynı dört toplayıcı:

| Sipariş/gün | Baseline | Optimize |
|---|---|---|
| 150 | 0,975 | 0,989 |
| 175 | 0,957 | 0,983 |
| 200 | 0,931 | 0,979 |
| 225 | 0,538 | 0,967 |
| 250 | 0,399 | 0,966 |
| 275 | **0,000** | 0,939 |

Baseline günde 200 ile 225 sipariş arasında uçurumdan düşüyor. Optimize politika 275'te
hâlâ %94'te.

> **%95 servis seviyesini koruyarak baseline'ın taranan en yüksek yükü günde 175 sipariş,
> optimize politikanınki 250 — aynı binadan ve aynı personelden %43 daha fazla
> kapasite.** Tarama 25'lik adımlarla ilerliyor; gerçek eşikler bu adımların içinde
> kalıyor, dolayısıyla gerçek rakam +%25 ile +%57 arasında bir yerde.

Dikey farkı okursanız bu bir servis seviyesi iyileştirmesi; yatay farkı okursanız bir
kapasite iyileştirmesi. Bütçesi olan çerçeve ikincisidir.

Kazanç yükle birlikte büyüyor ve manşet bunu gizliyor. Kaçırma günde 150 siparişte %2,5'ten
%1,1'e (−%55), 175'te %4,3'ten %1,7'ye (−%60), 200'de %6,9'dan %2,1'e (−%69) iniyor; sonra
baseline devriliyor (225'te %46 kaçırmaya karşı %3,3). Manşet tablodaki −%82, baseline'ın
zaten dizlerinin büküldüğü bir yükteki kazanç; her yükte göreceğiniz bir şey değil.

Sayıların birbiriyle uyuşması için iki not. Tarama nokta başına beş yerine iki replikasyon
kullanıyor ve bu ikisi (0 ve 1) daha kolay çekilişler: burada baseline 200 sipariş/günde
0,931 okunuyor, manşet tablodaki beş replikasyonluk ortalama ise 0,863. Sıralama bundan
etkilenmiyor. İkincisi, diğer her yerde kullanılan çalışma noktası olan günde 200 sipariş,
baseline'ın kendi %95 tavanının hemen ötesinde (175 tutuyor, 200 tutmuyor): karşılaştırma,
baseline'ın rahatça başa çıktığı bir yükte değil, zorlandığı bir yükte yapılıyor.

### Faz 3 derinlemesine bulgular

Faz 3, Faz 1'deki açık soruları test etmek için üç hedefli çalışma ekledi (`loading-study`,
`slotting-study` ve `ml3-study`; her noktada üç replikasyon):

**1 · Yükleme darboğazı ve çapraz eğitim (`reports/loading_study.csv`).**
`staging_capacity_orders = 300` iken `n_load_teams`'i 1'den 4'e taramak zamanında sevk
oranını değiştirmiyor: baseline **0,9067** (%9,33 kaçırma: 100 siparişte 5,85 toplama + 3,49
yükleme) ve optimize **0,9777** (%2,23 kaçırma: 0,48 toplama + 1,75 yükleme);
`loader_utilisation` %8,59'dan (1 ekip) %2,15'e (4 ekip) düşerken `loading_window_used_pct`
~%52,0 düzeyinde kalıyor. Yükleme kaçırmaları ekip kuyruğundan değil, kamyon başına sabit
yükleme penceresinden kaynaklanıyor. Toplayıcıların aşırı yüklü kamyonlara destek verdiği
**çapraz eğitim** (`cross_train=True`, 2 ekip) açıldığında optimize zamanında sevk oranı
**0,9777**'den **0,9873**'e çıkıyor (**+0,96 puan**, %95 GA `[+0,64, +1,27]` puan),
yükleme kaynaklı kaçırmalar 100 siparişte **1,75 → 0,76**'ya iniyor ve 6 haftada yalnızca
**15,0** destek (**5,49** toplayıcı-saat) harcanıyor. Buna karşılık `staging_capacity_orders`
200'ün altına düşürüldüğünde şiddetli geri basınç ve kilitlenme oluşuyor (100–150'de
**%0,0**, 200'de **%56,00**, 300'de **%97,77** zamanında sevk).

**2 · Yerleştirme ufku testi ve birliktelik (affinity) yerleştirmesi (`reports/slotting_horizon_backtest.csv`, `reports/slotting_study.csv`).**
Yerleştirmenin gerçekten tükettiği **109 günlük** dondurulmuş ufukta `lightgbm_frozen` en
yüksek SKU sıra korelasyonunu (**Spearman ρ = 0,9635**) ve **%91,25** ilk-%20 örtüşmesini
yakalıyor (WMAPE **0,1771**, MAE **404,21**, yanlılık **−142,45**); `trailing_28d`
(ρ = 0,9339, %83,54 örtüşme, WMAPE 0,2576) ve `trailing_56d`'yi (ρ = 0,9459, %88,13
örtüşme, WMAPE 0,2304) geçiyor, `trailing_90d` ise sıralamada çok yakın (ρ = 0,9561,
%90,42 örtüşme) ve WMAPE (**0,1669**) ile yanlılıkta (−56,92) biraz daha iyi. Yüksek
hacimli SKU'ları benzer sıraladıkları için aciliyet yerleştirmesi ABC'ye karşı belirgin fark
yaratmıyor. Sık birlikte sipariş edilen ürünleri aynı koridorlara toplayan **birliktelik
yerleştirmesi** ise yürümeyi gerçekten düşürüyor:

| Tahliye politikası | Yerleştirme | Zamanında sevk | Mesafe / satır | Koridor / tur |
|---|---|---|---|---|
| Baseline (EDD + S-shape) | `abc` | 0,9067 | 8,27 m | 9,52 |
| Baseline (EDD + S-shape) | `affinity_0.7` | **0,9135** (+0,69 puan) | **8,03 m** (−0,23 m) | **7,38** |
| Optimize (Triage + 2-opt) | `abc` | 0,9777 | 7,79 m | 8,46 |
| Optimize (Triage + 2-opt) | `affinity_0.3` | **0,9782** (+0,05 puan) | **7,31 m** (−0,48 m) | **6,59** |
| Optimize (Triage + 2-opt) | `affinity_0.7` | 0,9780 (+0,03 puan) | **7,31 m** (−0,48 m) | **6,57** |

**3 · ML-3 kalibrasyon ve politika-içi yeniden eğitim (`reports/ml3_study_offline.csv`, `reports/ml3_study_e2e.csv`).**
ML-3'ü politika-içi (triage altında) ve daha zengin kuyruk öznitelikleriyle yeniden eğitmek
çevrimdışı havuzlanmış ROC-AUC'yi **0,8809**'dan (`offpolicy_raw`) **0,9582**'ye
(`onpolicy_raw`), average precision'ı **0,4140**'tan **0,5894** (`onpolicy_raw`) /
**0,5329** (`onpolicy_isotonic`) düzeyine çıkarıyor; izotonik kalibrasyon Brier skorunu
**0,0230**'a düşürerek slack tabanını (**0,0260**) geçiyor. Buna rağmen uçtan uca
eskalasyon hâlâ düz triage'ı (**0,9777**, %2,23 kaçırma) geçemiyor: en iyi kalibreli
politika-içi varyant (`onpolicy_isotonic@thr=0.50`) **0,9747** (%2,53 kaçırma, triage'a
göre **−0,30 puan**, %95 GA `[−0,66, +0,05]` puan) elde ediyor.

### Problem: sevkiyat tek bir iş değil, iki ayrı problem

Bir ürünün depodan çıkması iki farklı kararın sonucudur; ikisi farklı zaman ölçeğinde,
farklı verilerle, farklı kişiler tarafından verilir.

**1 · Yerleştirme — mal girişinde verilir, haftalarca bedeli ödenir.**
Palet geldi: rampaya yakın bir göze mi konacak, uzağa mı? Bir raf gözünün tek bir maliyeti
vardır (dock'a yürüme mesafesi), bir ürünün tek bir değeri vardır (o mesafeyi kaç kez
yürüteceği). Kural bu ikisini çarpar:

```
skor = beklenen toplama sayısı × (1 + β × aynı-gün payı)
```

ve en yüksek skorlu ürün, kullanmasına **izin verilen** en yakın gözü alır — izin, soğuk
zincir ve zemin kat kısıtlarıdır. Beklenen toplama sayısı talep tahmininden gelir; yani
makine öğrenmesinin optimizasyonu beslediği yer burasıdır. Kısıtlı bir atama problemidir
ve haftada bir çözülür.

**2 · Tahliye — araç kapıdayken verilir, dakikalar içinde biter.**
Hangi sipariş önce toplanacak, neyle gruplanacak, hangi rotayla gezilecek — ve hazırlama
alanında bekleyen mal araca nasıl yüklenecek? Üç aşama, her biri farklı bir kaynakla
sınırlı: toplayıcılar, alan kapasitesi, ve kalkışa kalan süreye karşı yükleme ekibi.
Çevrimiçi bir çizelgeleme problemidir.

### İki yarı ayrı ayrı ölçülüyor

Bir sipariş kamyonunu iki farklı sebeple kaçırabilir: ya **zamanında toplanamamıştır**, ya
da **hazır olduğu hâlde ekip ona sıra getirememiştir**. Simülasyon her kaçırmayı bu iki
taraftan birine yazar; böylece tartışma bir sayıya dönüşür ve o sayı hangi yarıya yatırım
yapılacağını söyler. Aynı zamanda bir tavan koyar: yükleme kaynaklı bir kaçırmayı hiçbir
toplama, gruplama veya rota optimizasyonu geri kazanamaz.

### İkisini birbirine bağlayan kural: dalga bırakma

Bir sipariş, kamyonu `release_horizon_h` saatten yakın olana kadar toplamaya açılmaz. Bu
süs değil: bu kural olmadan toplayıcılar yarın kalkacak kamyonun işini önden toplar,
hazırlama alanını doldurur ve **kendilerini** kapıdaki araca ait işten kilitler —
simülasyon tamamen kilitleniyor, her toplayıcı henüz yüklenemeyecek malla dolu bir alanın
arkasında kuyruğa giriyor. Pencere taranarak seçildi: 8 saatte iş teslim anına sıkışıp
servis çöküyor, 36 saatte ise siparişler alanda 16 saat bekliyor ki bu da dock'u depo
olarak kullanmak demek.

### Yaklaşım

Gerçekten tahmin gereken yerde makine öğrenmesi, kararın yapısı olan yerde klasik
optimizasyon. Pekiştirmeli öğrenme değerlendirildi ve elendi: durum uzayı çok büyük, ödül
seyrek ve gecikmeli, ve ortaya çıkan politikayı onaylayacak operasyon müdürüne açıklamak
neredeyse imkânsız. Buradaki yöntemlerin her biri denetlenebilir ve tek tek savunulabilir.

### Veri

Depo geometrisi sentetik — gerçek raf yerleşimi içeren açık bir veri seti yok ve aksini
iddia etmenin bir faydası olmaz. Ama **talep tarafı uydurma değil**: yaklaşık bir milyon
gerçek fatura satırından (UCI Online Retail II, iki yıllık bir İngiliz toptancısı) kalibre
ediliyor — ürün popülerliğinin çarpıklığı, sipariş başına kalem sayısı, kalem başına adet,
ve mevsimsellik.

Gerçek veriden çıkan ve tahmin edilemeyecek iki örüntü:

- **Cumartesi neredeyse duruyor** (katsayı ≈ 0,32). Burası bir mağaza değil, toptancı.
- **Zirve Aralık değil Kasım** (1,57 / 1,16). Perakendeciye mal veriyor, dolayısıyla kendi
  zirvesi onlarınkinden bir-iki ay önce geliyor: mal Noel'de değil, Noel'den *önce* rafta
  olmalı.

Temizlik denetlenebilir: her kural kaç satır çıkardığını raporluyor. Talebi "aykırı" diye
hiçbir şey silinmiyor — devasa bir toptan siparişi, deponun tam da başa çıkmak zorunda
olduğu türden bir olay.

### Simülasyon

SimPy ile kesikli olay simülasyonu: 20 koridor × 24 göz × 3 kat = 2.880 slot, 2.400 SKU,
üç çapraz koridor, günde dört çıkış tırı, 17 saatlik vardiyada dört toplayıcı, iki yükleme ekibi ve
300 siparişlik hazırlama şeritleri.

**Teslim süreleri uydurma sayılar değil**, tır programından türetiliyor:
`son an = planlanan kalkış − hazırlık tamponu`. Tırlar sağa çarpık bir dağılımla erken,
zamanında veya geç geliyor ve sınırlı sayıda kapı için kuyruğa giriyor. Geciken tır kendi
siparişlerini rahatlatıyor, erken gelen sıkıştırıyor; kamyonunu kaçıran sipariş bir sonraki
sefere kayıyor ve **kendisine verilen söze göre** geç sayılıyor.

**Çalışma noktası bilinçli seçildi:** yaklaşık %82 toplayıcı doluluğu; baseline beş
replikasyon ortalamasında sözlerin %13,7'sini kaçırıyor (çekilişe göre %5,8 ile %29
arası). Bunun çok altında politikalar arasındaki fark küçük; hemen üstünde kuyruk çöküyor
(günde 225 siparişte baseline'ın kaçırması %46'ya çıkıyor). Gerçek depolar tam bu
uçurumun kenarında çalışır — çizelgelemenin değerli olmasının sebebi de budur.

**İki KPI ayrı tutuluyor.** `on_time`, siparişin *söz verilen kamyona* yetişip yetişmediği
— deponun kontrol ettiği kısım. `tardiness` ise vaat edilen kalkış saatine göre gecikme,
ki buna taşıyıcının kendi gecikmesi de dahil. Bir sipariş doğru kamyona yetişip yine de
gecikme taşıyabilir. İkisini birleştirmek ya depoyu taşıyıcının hatasıyla suçlar ya da
gecikmeyi gizler.

### Dürüst değerlendirme

Simülasyona dayalı bir projede en büyük risk, yazarın kendi üreticisinin kendi kendini
doğrulayan bir kehanete dönüşmesidir. Beş savunma:

- **Gerçek kalibrasyon** — talep dağılımları seçilmedi, tahmin edildi.
- **Gizli faktörler** — anlık tıkanıklık, toplayıcıya özgü hız ve artık gürültü hiçbir
  zaman model özniteliği olarak verilmiyor. İndirgenemez hata tasarımla korunuyor.
- **Mekanik sızıntı testi** — kodun doğruluğuna güvenmek yerine, bir günün hedef değeri
  bozuluyor ve o güne ait hiçbir özniteliğin değişmediği doğrulanıyor. Bu savunmanın
  anlatmaya değer bir geçmişi var: başta eğitim özniteliklerini kapsıyordu ama yerleştirmeyi
  süren tahmini değil; o tahminin satırları *bütün* geçmişten kurulmuş bir tablodan
  okunuyordu, yani t+50. gün, t+49. günün gerçekleşmiş talebini taşıyordu. Yerleştirme bu
  yüzden olduğundan iyi görünüyordu (+0,5 ile +0,8 puan). İncelemede bulundu, geçmiş
  öznitelikleri kesim anında dondurarak düzeltildi (`build_horizon_features`) ve artık
  kendi testleri var. Tahmini kullanmayan senaryolar düzeltme boyunca dört ondalığa kadar
  aynı çıkıyor (baseline 0,8632, sadece sevkiyat 0,9636, sadece rota 0,8856); bu da
  değişikliği tahmine bağlı senaryolara izole ediyor. Bir sonuç kalıyor: ML-1 geriye dönük
  testi bir-gün-ilerisi doğruluğu ölçüyor (en iyi naif kuraldan %12,4 iyi), yerleştirmenin
  gerçekten kullandığı çok haftalık dondurulmuş tahmini değil, ve o tahmin ayrıca
  puanlanmadı.
- **Korkuluk olmayan baseline** — ABC yerleştirme, EDD sevkiyat ve S-shape rota, yetkin
  depoların gerçekten kullandığı yöntemler. Rastgele bir yerleşimi yenmek hiçbir şey
  kanıtlamaz.
- **Ortak rastgele sayılar** — bütün senaryolar aynı tıkanıklık, beceri ve tır gecikmesi
  gerçekleşmesini görüyor. Baseline'ın koşudan koşuya oynaklığı büyük (%71–%94); eşleştirme
  olmasa bu gürültü etkiyi tamamen yutardı.

### Platform, Dijital İkiz ve Faz 5 Uzantıları

Çekirdek simülasyon kıyaslamasının ötesinde depo, uçtan uca bir dijital ikiz tekrar
oynatma katmanı, çift yönlü ERP/WMS arayüzleri, REST API, konteyner kurulumu ve
yapılandırılabilir Faz 5 operasyonel uzantıları içerir:

- **Çevrimdışı 3B Tekrar Oynatıcı (`src/replay/`, `app/viewer3d/viewer.html`) ve v1 Kontratı
  (`docs/replay_contract.md`, `src/replay/contract.py`):** Simülasyon koşularından 13
  doğrulanmış olay türünü (`events.parquet`, `layout.json`, `run_meta.json`) yakalar;
  deterministik `replay.json` paketleri ve tek dosyalık çevrimdışı Three.js HTML
  oynatıcıları (`replay.html`) üretir.
- **Çift Yönlü ERP / WMS Adaptörü (`src/erp/`) ve Canlı ERP Yükleme (`app/erp_workflow.py`):**
  Ana verileri (`storage_type`, `storage_bin`, `product`, `fixed_bin_assignment`,
  `resource`) ve 7 belge tablosunu (`inbound_delivery`, `transport_unit`, `wave`,
  `outbound_delivery_order`, `odo_item`, `warehouse_order`, `warehouse_task`) motor
  tabloları, olay günlüğü ve CSV içe/dışa aktarımları arasında şema doğrulama,
  `mapping.yaml` sütun eşleme ve açık `rejects.csv` raporlaması ile dönüştürür.
- **REST API (`src/api/`) ve Docker (`Dockerfile`, `docker-compose.yml`):** Simülasyon,
  3B tekrar ve ERP akışları için `/docs` altında OpenAPI dokümantasyonu sunan
  Starlette/Uvicorn servisi ve konteynerleştirilmiş API + dashboard kurulumu.
- **11 Sekmeli Etkileşimli Streamlit Paneli (`app/dashboard.py`, `app/whatif.py`):**
  Genel Bakış, Depo, Yerleştirme, Tahliye, Sipariş Yolculuğu, Optimizasyon Haritası,
  Mal Kabul, What-If & ROI hesaplayıcısı, 3B Tekrar Oynatıcı, Canlı ERP Yükleme ve
  Sonuçlar sekmelerini Türkçe ve İngilizce sunar.
- **Birleşik CLI ve Paralel Koşucu (`src/cli.py`, `wfo`, `src/experiments/_parallel.py`):**
  Tüm aşamaları `python -m src.cli <komut>` (veya `wfo`) üzerinden çalıştırır ve deney
  taramalarında `--workers` ile `ProcessPoolExecutor` paralelliği sağlar.
- **Faz 5 Operasyonel Uzantıları:** `or_opt` ve `congestion_aware` rota stratejileri
  (`src/policies/routing.py`), toplayıcı yer değiştirme emeğini hesaba katan maliyetli
  yuvarlanan yeniden yerleştirme (`src/policies/reslotting.py`), planlı dalga
  çizelgeleri, bölge (zone) toplama, paylaşımlı mal kabul/toplama iş gücü ve rezervden
  toplama yüzüne ikmal mekanizmaları.

#### Faz 5 deney bulguları

- **Çapraz koridor sayısına göre rota taraması (`reports/routing_benchmark.csv`, 300 tur/satır, 2.880 slot):**
  Tek çapraz koridorda tüm yöntemler yine tam `%0,00` (`624,75 m`) iken, 3 çapraz koridorda
  `s_shape` `360,87 m`, `nn_2opt` `311,90 m` (`−%13,57`), `nn_or_opt` `309,84 m` (`−%14,14`) ve
  `congestion_aware` `309,82 m` (`−%14,15`) seviyesine iner; 4 çapraz koridorda tasarruf
  `−%19,58`'e ulaşır.
- **Maliyetli yuvarlanan yeniden yerleştirme (`reports/reslotting_study.csv`, 2.400 SKU, 42 gün):**
  Durağan uzun dönemli SKU popülaritesi altında her hafta 14 günlük geçmiş pencereyle yer
  değiştirmek gürültüyü kovalar: haftalık `25` bütçede (`144` taşıma, `3,74` saat emek) net
  `−62,22` saat, sınırsız bütçede (`2.912` taşıma, `73,33` saat emek) ise `−279,95` saat
  kaybedilir. Yuvarlanan re-slotting yalnızca gerçek talep rejimi kaymalarında kârlıdır.
- **Operasyonel gerçekçilik taraması (`reports/operations_study.csv`, 3 CRN replikasyon, 6 hafta):**
  Sürtünmesiz `baseline_opt` (`0,9777` zamanında, `7,78 m/satır`) üzerine gerçek saha kısıtları
  eklendiğinde: `planned_waves_4x` `0,8902` (`−8,75 yp`), `planned_waves_2x` `0,8469` (`−13,08 yp`),
  `zone_picking_2z` `0,8783` (`−9,94 yp`, `5.874` konsolidasyon olayı), `shared_labor` `0,8964`
  (`−8,13 yp`, mal kabulde `907,6` saat), `replenishment` `0,7106` (`−26,71 yp`, `13.153` raf ikmali)
  ve `realistic_combined` `0,7712` (`−20,65 yp`) olur.

#### Faz 6 (`v1.0.0`): Dijital İkiz v2, Yönetici Raporu ve Darboğaz İyileştirmeleri

- **3B Dijital İkiz v2 (`app/viewer3d/viewer.html`, `compare_viewer.html`):** Koridor ısı haritası,
  sipariş/kamyon yaşam döngüsü denetçisi (raf → staging → rampa izi) ve senkron kameralı yan yana
  karşılaştırma oynatıcısı (`--compare`).
- **Otomatik Yönetici Raporu (`src/reporting/executive.py`, `GET /reports/executive`):** Gömülü SVG
  grafikli, çevrimdışı HTML / Markdown / JSON raporlar (EN/TR, CLI `report` ve dashboard indirme).
- **Hafif Cold-Start Modu (`app/cold_start.py`) ve Kalite Kapıları:** LightGBM önbelleği olmadan
  otomatik demo çalışması ve AST, `__all__`, notebook JSON ve OpenAPI rota eşliği testleri.
- **Darboğaz iyileştirme sonuçları (`reports/bottleneck_remediation.csv`):**
  Yük dengeli bölgeleme (`zone_balanced_2z`), bitişik bölmeye kıyasla zamanında sevkiyatı
  `0,8783 → 0,9746` (**+9,63 yp**) yükseltip satır başı yürümeyi `7,73 → 6,76 m`'ye indirdi.
  Proaktif `(s, S)` arka plan ikmali (`replen_proactive_sS`), reaktif ikmaldeki stok tükenmelerini
  `13.153,3 → 2.776,3` (**−%79**) azaltıp zamanında sevkiyatı `0,7106 → 0,8425` (**+13,19 yp**)
  seviyesine taşıdı.
- **B2B vs B2C profil kıyası (`reports/b2c_vs_b2b_study.csv`):**
  `B2B_wholesale` profilinde `full_optimised` zamanında sevkiyatı `0,9400 → 0,9847` (`+4,47 yp`)
  çıkarıp yürümeyi `−%6,97` kısaltırken, küçük sepetli `B2C_ecommerce` profilinde koridor çakışmalı
  `batch_savings` erken çıktığı için tur başı sipariş `18,83 → 7,87`'ye düştü ve yürüme `+%13,1` arttı.

### Sınırlar

- **Sentetik depo geometrisi ve ölçülmeyen yükleme sabitleri.** Gerçek raf gözü yerleşimi
  içeren açık bir veri seti olmadığı için tesis boyutları ve yükleme sabitleri (iki ekip,
  sipariş başına 14 sn hazırlık, birim başına 0,05 sn) sahadan ölçülmemiş, varsayılmıştır;
  Faz 3 `loading-study` çalışması ekip sayısına (1–4), çapraz eğitime ve staging
  kapasitesine (100–300) göre duyarlılığı açıkça ölçer.
- **Çapraz koridorlar depolama alanından yemiyor:** orta çapraz koridor 3B oynatıcıda
  görsel bir boşluk olarak açılırken (`docs/replay_contract.md`), simülasyon yürüme
  mesafeleri özgün ızgara üzerinde kalır. Rota kazancı *aynı yerleşimdeki* S-shape tabanına
  karşı ölçüldüğü için karşılaştırma etkilenmez; mutlak raf gözü sayısı çapraz koridor
  başına yaklaşık bir sıra iyimserdir.
- **Tek perakendeci kalibrasyonu:** talep tek bir İngiliz toptancının faturalarından
  kalibre edilmiştir (sipariş başına ~25 satır); 1–3 satırlı B2C e-ticaret operasyonu
  farklı davranacaktır.
- **Genişletilmiş operasyonel kipler isteğe bağlıdır:** Faz 1 ana kıyaslaması sonuçların
  birebir karşılaştırılabilir kalması için tek derinlikli gözler, dönem başı statik
  yerleştirme, ayrı mal kabul ekibi ve sabit dalga ufkuyla koşar; yuvarlanan yeniden
  yerleştirme (`src/policies/reslotting.py`), rezerv ikmali, bölge toplama, planlı dalga
  çizelgeleri ve paylaşımlı iş gücü Faz 5'te yapılandırılabilir uzantılar olarak eklenmiştir.

### Depo yapısı

Yukarıdaki [Repository layout](#repository-layout) ağacı tüm modülleri kapsar: çekirdek
simülasyon ve modeller (`src/calibration/`, `src/simulation/`, `src/features/`,
`src/models/`, `src/policies/`, `src/experiments/`), dijital ikiz ve entegrasyon katmanı
(`src/replay/`, `src/erp/`, `src/api/`, `src/cli.py`), arayüz (`app/`, `docs/`) ve
test/rapor artefaktları (`tests/`, `reports/`, `CHANGELOG.md`).

### Çalıştırma

Yukarıdaki [Running it](#running-it) bölümündeki `python -m src.cli` (veya `wfo`),
`uvicorn src.api:app --reload` ve `docker compose up --build` komutları geçerlidir. Her
şey `config.py`'daki tohumdan türediği için aynı komutları çalıştıran iki kişi birebir
aynı sayıları alır.

---

## License

MIT — see [LICENSE](LICENSE).
