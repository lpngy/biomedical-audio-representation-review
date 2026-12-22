# Review materials (scoping review)

This folder contains the reproducible materials for the scoping review component of the manuscript
*"Audio Representation Methods for Biomedical Audio: A Scoping Review and Controlled Benchmark"*.

| File | Content |
|---|---|
| `search_log.md` | Search dates, databases, full Boolean search strings, records per database |
| `raw_exports/` | Raw per-database exports before deduplication (6 databases, 4305 records in total) |
| `records_identified_all_sources.csv` | Unique records after deduplication (2894) |
| `screening_triage_sheet.xlsx` | Title/abstract screening sheet (2894 records) with the automated keyword tier and the screening Decision column |
| `screening_decisions.csv` | Per-record title/abstract decisions (96 included, 2798 excluded) |
| `fulltext_decisions.csv` | Per-record full-text decisions for the 115 assessed reports (96 database + 19 citation chasing): 81 included, 34 excluded with reasons |
| `S4_evidence_table.csv` | Data-charting (evidence) table of the 81 included studies (English headers, with the reference number of each study) |
| `PRISMA-ScR_checklist.md` | Completed PRISMA-ScR checklist |

Notes: title/abstract screening was assisted by an automated keyword rule (the "Tier" and "Keyword reason"
columns are generated automatically); the final decisions and full-text exclusion reasons are given in the
two decision tables above. The 81 included studies comprise 68 from the database search and 13 from citation chasing.
