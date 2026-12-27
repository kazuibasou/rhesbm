# rhesbm

`rhesbm` is a Python package for temporal hypergraphs: sequences of events, each of which is a time and a set of two or more nodes, such as a meeting and its participants or a paper and the institutions of its authors.
A relational hyperevent model (RHEM) models which set of nodes takes part in each event with statistics of the earlier events, such as repetition and triadic closure.
A relational hyperevent stochastic blockmodel (RHE-SBM) adds to it latent blocks of nodes, which are estimated from the events.
`rhesbm` fits both models, selects the number of blocks, compares the two models on later events, and shows how the estimated history effects change when the blocks are added.

If you use rhesbm, please cite the paper ([BibTeX](#citation)):

> Kazuki Nakajima. Relational Hyperevent Stochastic Blockmodels for Temporal Hypergraphs. [arXiv:2612.36675](https://arxiv.org/abs/2612.36675) (2026).

![Coefficients of the history statistics under the RHEM and the RHE-SBM](tutorials/figures/quickstart_coefficients.png)

Coefficients estimated in the synthetic data of the [Quickstart](#quickstart), the setting with blocks of the paper (four blocks, no triadic closure), per unit of each statistic. The RHEM estimates effects that the data do not have, such as triadic closure; the RHE-SBM gives estimates close to the true values (dashed lines). Bars: ±2 standard errors.

## Installation

```bash
pip install git+https://github.com/kazuibasou/rhesbm
```

`rhesbm` requires Python 3.10 or later and installs NumPy, SciPy, Numba, and threadpoolctl.
This installs the package only; the tutorials and the data in `data/` come with a clone of the repository (see [Tutorials](#tutorials)).
I tested it with Python 3.10 and 3.11 on macOS.
If `import rhesbm` fails, see [Troubleshooting](#troubleshooting).

## Quickstart

```python
import rhesbm

# Synthetic data in the setting of the paper: 300 nodes in four blocks, 10,000 events on 2,000 days, no triadic closure
events, true_blocks = rhesbm.simulate(seed=42)

# Units of 200 days; the events of the first two units only build up the history
periods = events.periods("200d", burn_in=2)

# The candidate half-lives of the paper (None: no decay), with two-step estimation only
result = rhesbm.analyze(events, periods, half_lives=["3mo", "6mo", "1y", "2y", "3y", "5y", "10y", None],
                        algorithms="two_step")
print(result.summary())
```

This takes about 10 seconds on one thread of an Apple M3 Ultra desktop (about 15 seconds at the first call, while the code is compiled).
Two-step estimation takes the blocks from the co-occurrences of the nodes and then fits the history effects; joint estimation chooses the blocks together with the history effects and takes longer.
Without `algorithms="two_step"`, `analyze()` also runs joint estimation, which takes about six minutes here; `n_jobs=10` runs its ten initializations at the same time in threads and shortens this to about one minute, with the same results.
To run several analyses at the same time, start them in separate processes, not in threads.
Part of the summary:

```text
Selection on the validation units (held-out log-likelihood per event)
  Half-life  3 mo -2.77153, 6 mo -2.75370, 1 y -2.74934*, 2 y -2.76137, 3 y -2.77582,
             5 y -2.79672, 10 y -2.81721, inf -2.83472
  K          two-step estimation  K* = 4   (best K 4, K_max 18; value at K*: -2.54241)
  Selected   RHE-SBM, two-step estimation, K* = 4, h* = 1 y

Test period: RHE-SBM (two-step, K = 4) minus RHEM, held-out log-likelihood per event
  all events    +0.2392 (SE 0.0206)  n = 1,000  z = 11.60  one-sided p = 2.2e-31, not corrected

Coefficients per standard deviation of each statistic (robust standard error)
                                    RHEM                RHE-SBM (K = 4)
    Triadic closure                 +0.397 (0.032)      +0.035 (0.031)
```

The analysis selects the true half-life (1 year) and the true number of blocks (4), and the RHE-SBM predicts the events of the test period better than the RHEM.
The data have no triadic closure, but the RHEM estimates a positive coefficient for it; with the blocks, the coefficient is close to zero.

## Your data

`rhesbm.read_events()` reads a CSV file with one event per row (left) or with one row per node of an event and a column that identifies the event (right):

```text
time,nodes                          meeting,time,person
2024-04-01T10:00,ana ben chen       m1,2024-04-01T10:00,ana
2024-04-01T14:00,ana dev            m1,2024-04-01T10:00,ben
                                    m1,2024-04-01T10:00,chen
```

```python
events = rhesbm.read_events("meetings.csv")   # or read_events("attendance.csv", event_col="meeting", nodes_col="person")
print(events)                                 # nodes, events, time span, and sizes of the events
print(events.periods("week"))                 # the weeks with events
periods = events.periods("week", burn_in=8)   # the first eight weeks only build up the history
result = rhesbm.analyze(events, periods, half_lives=["1h", "3h", "1d", "3d", "1w", "1mo", None])
```

- Time stamps are ISO 8601 dates or date-times, or numbers with `time_unit`, such as `time_unit="s"`. Time stamps with a time zone are converted to UTC; for local days and weeks, give local times without a time zone.
- With `event_col`, each cell holds one node, whose identifier can contain spaces, such as `Ana Lopez`. Without it, a cell holds the identifiers of the nodes separated by spaces, or by `sep`, such as `sep=";"`.
- You choose the unit of time and the number of burn-in units (`burn_in`), whose events only build up the history. The last unit is the test period, the two units before it are the validation period, and the units in between are the training period; the data thus need at least four units with events after the burn-in period. For other splits, give the boundaries: `events.periods([training_start, validation_1_start, validation_2_start, test_start, end])`.
- You also give the candidate half-lives, in roughly threefold steps, and None for no decay. If the selected half-life is the smallest or the largest finite candidate, a warning suggests values beyond it. `rhesbm.PAPER_HALF_LIVES` holds the candidates that the paper chose for each type of data.
- A node can take part in events from the time of its first event among the events that are kept, unless a node table (`nodes=`) gives another time; an event with a node that is not yet available according to the node table is left out.

[Tutorial 3](tutorials/3_your_own_data.ipynb) shows how to convert meetings, e-mails, and papers into this format and how to choose the periods.
If you work with an AI assistant (e.g., Claude Code), ask it to read [AGENTS.md](AGENTS.md) first; `help(rhesbm)` shows the same text.

## Is rhesbm right for your data?

- The models describe which nodes take part in each event, given its time and its size. They do not describe when events occur or how many nodes take part.
- All nodes of an event are treated alike: roles, such as the sender of an e-mail, and durations or weights of events are not used.
- Node attributes, such as the department of an employee, do not enter the models. You can compare them with the estimated blocks or fix the blocks at them (`rhesbm.RHESBM(..., labels={node: label})`).
- A node stays available until the end of the data, even after it leaves, such as an employee who leaves a company.
- The memory grows with the square of the number of nodes (about 4 GB for 8,000 nodes), and events with hundreds of nodes take much time and memory. The data of the paper have up to 3,021 nodes, and their largest event has 164 nodes.
- If the nodes are people, make sure that this use of the data is permitted, for example by their consent, by an ethics board, or by the terms of the source. The blocks are estimates that can change with the seed; do not use them to make decisions about individuals. `result.to_dict()` and `result.to_dataframe("blocks")` contain the identifiers of the nodes; remove them or replace them with pseudonyms before you share the results.

## Reading the results

- The test difference is the mean, over the events of the test period, of the held-out log-likelihood of the RHE-SBM minus that of the RHEM. A positive value means that the blocks improve the prediction of which nodes take part in later events.
- A model that cannot tell the observed set of nodes of an event from its controls (20 other sets of the same size, by default) has a held-out log-likelihood of −log 21 ≈ −3.04 per event, and the largest possible value is 0; the values depend on the number of controls. A test difference Δ means that the RHE-SBM gives the observed sets exp(Δ) times the probability that the RHEM gives them, as a geometric mean (+0.2392 above: about 1.27 times; +0.0038, the value of the paper for contact-high-school: about 1.004 times).
- K* = 1 means that no blocks were selected, and the RHEM is the selected model.
- The paper compares the coefficients of the two models only when the improvement on the test period is significant, and it reads their changes descriptively: a smaller absolute value of a coefficient with blocks is consistent with overlap between the patterns captured by the history statistic and by the blocks (Section 2.5 of the paper).
- The nodes of a block share their affinities to the nodes of every block; they need not take part in events mostly with each other.

<details>
<summary>The nine history statistics</summary>

| Statistic in the summary | Category | Description | Decay |
|---|---|---|---|
| Set repetition | Repetition | Decayed number of earlier events on exactly the node set | yes |
| Subset repetition, order 2 | Repetition | Sum of the prior degrees of the pairs in the set | no |
| Subset repetition, order 3 | Repetition | Sum of the prior degrees of the sets of three nodes in the set | no |
| Pair recency | Repetition | Mean over the pairs in the set of the decay weight of their last co-occurrence | yes |
| Subset repetition, order 1 | Activity | Sum of the prior degrees of the nodes in the set | no |
| Log degree | Activity | Mean over the nodes in the set of the logarithm of one plus the decayed prior degree | yes |
| Triadic closure | Structure | Sum over the pairs {v_i, v_j} in the set and the third nodes v of the smaller of the prior degrees of {v_i, v} and {v_j, v} | no |
| Degree assortativity, order 1 | Structure | Negative sum of the absolute differences between the prior degrees of the nodes in the set | no |
| Degree assortativity, order 2 | Structure | Negative sum of the absolute differences between the prior degrees of the pairs in the set | no |

The prior degree of a set of nodes is the number of earlier events that contain all of its nodes; with decay, the weight of an earlier event halves with every half-life of elapsed time (Section 2.4 of the paper).
The six statistics without decay enter the models as sign(y) log(1 + |y|), and the summary gives the coefficients per standard deviation of each statistic.

</details>

<details>
<summary>The functions and the result</summary>

- `rhesbm.read_events(source, *, nodes=None, time_col="time", nodes_col="nodes", event_col=None, sep=None, time_unit=None)` returns `Events`; `events.periods(unit, burn_in=...)` or `events.periods([boundaries])` returns `Periods`.
- `rhesbm.analyze(events, periods, half_lives, *, algorithms=("joint", "two_step"), K_max=None, n_controls=20, n_init=10, seed=42, n_jobs=1, verbose=True)` returns `Result`, with `.summary()`, `.to_dict()`, `.to_dataframe(name)` (name: `"validation"`, `"test"`, `"coefficients"`, or `"blocks"`), `.blocks`, `.coefficients`, `.test`, `.warnings`, and `.fits`.
- `rhesbm.RHEM(*, half_life=..., ...)`, `rhesbm.RHESBM(K, *, half_life=..., algorithm="two_step", ...)`, and `rhesbm.RHESBM(*, half_life=..., labels={node: label}, ...)` fit one model with `.fit(events, periods)`, which gives `.blocks_`, `.B_`, `.coefficients_`, `.standard_errors_`, and `.loglik_`; `rhesbm.compare(model, baseline)` compares two fitted models on the test period.
- `rhesbm.simulate(n_nodes=300, n_events=10000, K=4, *, seed=42, ...)` returns `(events, true_blocks)`.
- `rhesbm.PAPER_HALF_LIVES` holds the candidate half-lives of the paper for each type of data, and `rhesbm.STATISTICS` the nine statistics in the order of the coefficients.

</details>

## Tutorials

| Notebook | Contents | Run time (one thread of an Apple M3 Ultra desktop) |
|---|---|---|
| [1_quickstart](tutorials/1_quickstart.ipynb) | The Quickstart step by step, with the true blocks and coefficients and ten more synthetic data sets | 1.5 min |
| [2_contact_high_school](tutorials/2_contact_high_school.ipynb) | Face-to-face contacts in a high school, which you download from XGI-DATA, analyzed with two-step estimation only (`algorithms="two_step"`) | 1.5 min, 3 GB of memory |
| [3_your_own_data](tutorials/3_your_own_data.ipynb) | Preparing your events and choosing the periods, with institutions that coauthor papers in network science (in [data/](data)) | 2 min |

The notebooks are saved with their outputs and can be read on GitHub.
To run them, clone the repository, install `rhesbm` with the packages for the tutorials (JupyterLab, pandas, Matplotlib, and scikit-learn) in its folder, and start JupyterLab there:

```bash
git clone https://github.com/kazuibasou/rhesbm
cd rhesbm
pip install ".[tutorials]"
jupyter lab
```

Then open the notebooks in `tutorials/`.
They read files relative to that folder: Tutorial 2 reads the file that you download into `tutorials/downloads/`, and Tutorial 3 reads the data in `data/`.

## Reproducing the paper

`rhesbm` reimplements the method of the paper for applying it to new data.
The code and results of the paper, its network science and synthetic data sets, and the steps to obtain its other data sets are archived on Zenodo: https://doi.org/10.5281/zenodo.25497581.

## Citation

```bibtex
@article{nakajima2026rhesbm,
  author  = {Nakajima, Kazuki},
  title   = {Relational Hyperevent Stochastic Blockmodels for Temporal Hypergraphs},
  journal = {arXiv preprint arXiv:2612.36675},
  year    = {2026},
  doi     = {10.48550/arXiv.2612.36675}
}
```

## License

The code is released under the MIT License (see [LICENSE](LICENSE)).
The data in [data/](data), which I built from OpenAlex (CC0), are released under CC BY 4.0 (see [data/README.md](data/README.md)).

## Contact

Kazuki Nakajima (https://kazuibasou.github.io, nakajima@tmu.ac.jp)

## Troubleshooting

- **`import rhesbm` fails with "cannot cache function".** Numba saves the compiled code next to the package, or in your cache folder if that is not writable. If neither is writable, set the environment variable `NUMBA_CACHE_DIR` to a writable folder before importing `rhesbm`.
