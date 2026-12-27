# Data: ns-institutions

The two files contain ns-institutions, one of the data sets of the paper: 23,665 papers in network science published from 2000 to 2024, and the 268 institutions that coauthored them.
Tutorial 3 uses them.

- `ns_institutions_events.csv`: one paper per row, in the order of time.
  - `time`: the publication date of the paper in OpenAlex.
  - `paper`: the OpenAlex ID of the paper.
  - `nodes`: the OpenAlex IDs of the node institutions that are the first affiliation of an author of the paper, separated by spaces (two or more per paper).
- `ns_institutions_nodes.csv`: one institution per row, with its OpenAlex ID (`id`), `name`, `country` (two-letter code), and `type`, from OpenAlex.

The data were built from the OpenAlex snapshot of 2026-03-30.
The set of network science papers consists of 227,139 papers.
The first affiliation of an author in a paper is the first institution in the list of affiliations that OpenAlex records for the author in that paper.
The nodes were chosen as follows:

- The candidates are the 13,395 institutions that are the first affiliation of an author in a paper of the set published before 2020.
- An institution receives one citation whenever a paper of the set published before 2020 cites another such paper in which the institution is the first affiliation of an author; a citation between two papers that share an author is not counted.
- The nodes are the 2% of the candidates that received the most citations: 268 institutions.

An event is a paper of the set published from 2000 to 2024 in which at least two node institutions are the first affiliation of an author.

The rows of the node file are in the order in which the paper numbered the nodes.

The publication date is the first day of a month for 26% of the papers (January 1 for 8%); for these papers, the exact day is probably not known.

The OpenAlex data are in the public domain (CC0); see J. Priem, H. Piwowar, and R. Orr, OpenAlex: A fully-open index of scholarly works, authors, venues, institutions, and concepts, arXiv:2205.01833 (2022).
These files are released under the Creative Commons Attribution 4.0 International License (CC BY 4.0, https://creativecommons.org/licenses/by/4.0/); please cite the paper when you use them.
The license covers the selection and arrangement of the data; the values from OpenAlex remain in the public domain.
