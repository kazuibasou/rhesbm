# AGENTS.md

This file is for AI assistants that help a person apply rhesbm to their own data.
The installed package carries the same text: `python -c "import rhesbm; help(rhesbm)"`.
The notebooks in `tutorials/` of the repository (https://github.com/kazuibasou/rhesbm/tree/main/tutorials) show the steps with examples.

## Purpose

rhesbm fits the relational hyperevent model (RHEM) and the relational hyperevent stochastic blockmodel (RHE-SBM), which adds latent blocks of nodes to the RHEM, to events that each have a time stamp and a set of two or more nodes.
`analyze()` selects the half-life of the history statistics and the number of blocks on validation units, compares the two models on a later test period, and shows how the coefficients of the history statistics, such as triadic closure, change with blocks.
Paper: K. Nakajima, arXiv:2612.36675 (2026); `CITATION.cff` in the repository (https://github.com/kazuibasou/rhesbm) gives the citation.

## Rules

- Keep `n_controls` and `n_init` at their defaults (20 and 10, as in the paper). A first run with two-step estimation only, fewer half-lives, or a smaller `K_max` is fine; state such changes in the report.
- Models compared with `rhesbm.compare()` must be fitted with the same events, periods, `n_controls`, and `seed`; they then share the controls.
- Ask before downloading data. Do not upload or commit the person's data, or send it to web services.
- If the nodes are people, ask the person whether this use of the data is permitted (for example, by the consent of the people in the data, an ethics board, or the terms of the source), and leave the identifiers of the nodes out of reports.

## Ask the person first

1. What is a node, and what is an event? For e-mails: one message with its sender and all its recipients? Are there duplicate records of the same event?
2. How are the time stamps written (dates only, day or month first, time zone), and do they record when each event happened?
3. Which unit of time, which burn-in period, and which candidate half-lives (see "Units, periods, and half-lives")?
4. How long may the run take, and how many cores and how much memory does the computer have?

If the person leaves a choice to you, propose a value, show `print(periods)`, and state the choice as an assumption in your report.

## Recipe

```python
# pip install git+https://github.com/kazuibasou/rhesbm    (Python 3.10 or later)
import rhesbm

events = rhesbm.read_events(...)                    # see "Reading data"
print(events)                                       # counts, time span, sizes, example events, left-out events
print(events.periods(UNIT))                         # the units with events; choose BURN_IN from this table
periods = events.periods(UNIT, burn_in=BURN_IN)
print(periods)                                      # the periods; agree on them with the person
result = rhesbm.analyze(events, periods, half_lives=HALF_LIVES, algorithms="two_step")   # a first, fast run
print(result.summary())
```

UNIT, BURN_IN, and HALF_LIVES have no defaults.
Run both algorithms (the default of `analyze()`) after the first run, once the person accepts the expected run time; `n_jobs` shortens it (see "Run time and memory").

## Reading data

- One row per event, with the nodes in one cell: `read_events(path_or_table, time_col=..., nodes_col=..., sep=...)`. Look at the cells and pass `sep` (default: a space); identifiers cannot contain it, so names with spaces need another separator, such as `sep=";"`. In a DataFrame, a cell can also be a list.
- One row per node of an event: add `event_col=`, the column that identifies the event, such as a meeting or a message. Each cell is then one identifier, which can contain spaces, such as "Ana Lopez"; pass `sep` only if a cell holds several nodes. Without such a column, ask: grouping rows by time alone merges different events with the same time stamp.
- E-mails: one event per message with its sender and its recipients, for example a list of `(time, [sender, *recipients])` pairs. The paper's email-eu takes a sender and all the recipients that the sender e-mailed at the same second. The model does not keep who sent a message.
- XGI-DATA: `read_events("name.json")` reads the JSON file of a temporal hypergraph (hyperedge attribute "timestamp").
- Time stamps: ISO 8601 dates or date-times, datetime objects, or numbers with `time_unit` (for example "s", counted from 1970-01-01 UTC; also numbers in a CSV file, and seconds with a decimal fraction down to milliseconds).
- Other formats of time stamps: convert them with `pandas.to_datetime(..., format=...)` after asking whether the day or the month comes first.
- Time zones: time stamps with a time zone become UTC, and a day is then a UTC day; for local days, give local times without a time zone.
- A node table (`nodes=`, with a column "id" and optionally "available_from") sets when nodes become available (by default, at their first event among the events that are kept) and keeps their other columns in `events.node_attributes`. An event with a node that is not yet available according to the node table is left out. A node stays available until the end of the data.
- In `print(events)`, check the example events (are the nodes right?) and the sizes: events with many nodes, such as mailing lists, lengthen the run and enlarge the memory; ask whether to keep them.
- Also check the left-out events and the adjusted ones: a node listed twice in an event is kept once, and a missing node identifier, such as None or NaN in a list or an empty cell in a table with one row per node, is skipped.
- Events with the same time stamp do not enter each other's history.

## Units, periods, and half-lives

- The periods consist of whole units with events (units without events are skipped): burn-in (the first units; their events only build up the history), training, validation (two units; each is predicted by models fitted to the events before it), and test (the last unit).
- Calendar units ("hour", "day", "week", "month", "year"; UTC; weeks start on Monday) suit time stamps on a calendar.
- A length such as "30d" or "1y" is counted back from the end of the data: use it when the time stamps count time from an arbitrary origin (they then start near 1970-01-01 or 0001-01-01) or when the last calendar unit is incomplete.
- The unit is the length of a period, not the resolution of the time stamps.
- Other splits: `events.periods([training_start, validation_1_start, validation_2_start, test_start, end])`.
- The paper used a day for face-to-face contacts, a month for e-mails, a year for papers, and a year counted back from the last event for questions on Q&A sites. Its burn-in periods were 1 of 5 days (contact-high-school), 10 of 18 months (email-eu), and 20 of 25 years (network science data).
- In `print(periods)`, check that each validation unit and the test unit have enough events, and that the time stamps are precise enough for the unit.
- Check the column "with a new node", the share of the events with a node whose first event is in the period: a node new in the test period has no history before it and no estimated block.
- Check that the last units are neither cut short by the end of the records nor separated from the others by a long gap. For example, email-eu has 1,581 events after a gap of nine months, and the paper passes `end="2005-03-01"`, which leaves out the events at or after that time.
- Choose the unit and the periods before the run, never by the results on the test period.
- Half-lives: give candidates over the time scales of the data, for example in roughly threefold steps, and `None` for no decay, for example `["1h", "3h", "1d", "3d", "1w", "1mo", None]`. `rhesbm.PAPER_HALF_LIVES` has the candidates of the paper. If a warning says that h* is at the edge of the candidates or is the only finite one, run again with values beyond it.

## Run time and memory

- Many assistants stop a command after a few minutes. Run `analyze()` from a script in the background, write its output to a log file (the progress lines are written as they come), and save `str(result.summary())` to a text file and `result.to_dict()` to a JSON file at the end.
- To run several analyses at the same time, such as with other seeds, start them in separate processes; calls from several threads of one process run one after another. While an analysis runs, do not run other NumPy or SciPy linear algebra in other threads of the same process: with some BLAS libraries, such as OpenBLAS built with OpenMP, the results can then be wrong.
- If `import rhesbm` fails with "cannot cache function ... no locator available" (neither the folder of the package nor the user's cache folder is writable), set the environment variable `NUMBA_CACHE_DIR` to a writable folder before importing rhesbm.
- On one thread of an Apple M3 Ultra desktop, the synthetic data of the Quickstart (300 nodes, 10,000 events) take about 10 seconds with two-step estimation only and about six minutes with both algorithms.
- On one thread of the same computer, ns-institutions (268 nodes, 23,665 events) takes about two minutes with both algorithms (0.5 GB of memory), and contact-high-school (327 nodes, 172,035 events) about 1.5 minutes with two-step estimation only (3 GB).
- Joint estimation takes most of the time: each fit starts from `n_init` (10) initializations. `n_jobs` runs them at the same time in threads, with the same results and more memory; ask the person how many cores to use.
- With `n_jobs=10`, the Quickstart takes about one minute with both algorithms and ns-institutions about 20 seconds.
- With `n_jobs=14` and two runs at a time, the data sets of the paper with about 1,000 to 3,000 nodes (ns-papers, email-eu, and the two tags data sets; 130,000 to 560,000 events) took 30 minutes to two hours each with both algorithms and up to 8 GB of memory.
- K_max is the ceiling of the square root of the number of nodes available at the start of the last validation unit (17 for 268 nodes). A smaller `K_max` and fewer half-lives shorten a run. The data sets of the paper had up to 3,021 nodes and 558,272 events, and their largest event had 164 nodes; beyond these, run time and memory are untested.
- The memory grows with the square of the number of nodes (in the spectral initialization; about 4 GB for 8,000 nodes) and steeply with the size of the largest events (three events of 400 nodes among 6,000 small ones took about 2.7 GB). Ask before running data much larger than those of the paper.

## Reading the results

- h* is selected with one block, K* for each algorithm by the one-standard-error rule, and then the algorithm, all on the validation units. Do not switch to the other algorithm or to another seed because its test result is better.
- K* = 1: blocks did not improve the predictions on the validation units by more than one standard error (the one-standard-error rule), `result.test` is None, and the RHEM is the selected model. This does not show that the data have no group structure; the history statistics also capture repeated co-occurrence.
- `result.test.delta` is the mean over the test events of the difference, RHE-SBM minus RHEM, in the held-out log-likelihood of the observed set of nodes among itself and its controls. It depends on `n_controls`; it is not an accuracy.
- The p-value is one-sided and not corrected. With several analyses (data sets, subsets, units, seeds), report all of them and correct the p-values (the paper used Holm's method and the threshold 0.005). Agree on the threshold before the run.
- Event types: new (some pair of the event's nodes has not taken part together before), reactivated (every pair has, but some pair not within h* before the event), and recent (the other events).
- Coefficients are per standard deviation of each statistic.
- The paper compares the coefficients of the two models only when the improvement on the test period is significant, and it reads their changes descriptively: a smaller absolute coefficient with blocks is consistent with overlap between the statistic and the blocks, not evidence of a mechanism.
- Do not test a change with the two standard errors: both come from the same events and hold the blocks, h*, and the controls fixed.
- Blocks (`result.blocks`): arbitrary numbers, -1 for nodes without an event before the test period. Call them blocks, not groups or communities: the nodes of a block share their affinities to every block and need not take part in events mostly with each other. Comparisons with node attributes are descriptive.
- Block affinities (`result.fits["RHE-SBM"].B`, or `B_` of a single model): only differences between their entries are identified, and the entries on and above the diagonal average to zero. Compare entries, such as B_kk with B_kl, rather than reading their signs.
- K* and the blocks can change with the seed and with the order of the nodes (the order of the node table, or of the identifiers without one), which the sampling of the controls uses. For ns-institutions, two-step estimation selects K* = 6 with the paper's seed and node table, K* = 4 with five other seeds, and K* = 4 without the node table. Report the first run's result and the others as a check.
- As in the code of the paper, the controls of each validation unit and of the test period are drawn from the same random stream, started anew for each period; the controls of different periods are thus not independent.
- To fix the blocks at a node attribute, pass `labels` as {node: label} or a pandas Series indexed by node, such as `dict(zip(events.nodes, events.node_attributes["type"]))` (`events.node_attributes` follows `events.nodes`, whose order differs from that of the node table). Every node needs a label.
- Report how the events were built (and whether a node table was used), the unit and the periods, the candidate half-lives, the seed, the settings changed from the defaults, h*, K* for each algorithm, the selected algorithm, the test difference with its standard error, number of events, and one-sided p-value (and the correction), the event types, the coefficients, and the version of rhesbm.
