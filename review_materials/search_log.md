# Search Log (scoping review)

Search date: 11 December 2026. All counts are the numbers of records exported by each database.

| Database | Scope | Records | Export file (in `raw_exports/`) |
|---|---|---|---|
| Web of Science | English; 2015–2026 | 645 | `Web_of_Science_645.ris` |
| IEEE Xplore | English; 2015–2026 | 856 | `IEEE_Xplore_856_part1..9.ris` |
| CNKI | Chinese-language; 2015–2026 | 509 | `CNKI_509_part1.enw`, `CNKI_509_part2.enw` |
| PubMed | English; no lower date limit | 398 | `PubMed_398.csv` |
| OpenAlex | English; title/abstract; no lower date limit | 1657 | `OpenAlex_1657.csv` |
| arXiv | Preprints; no lower date limit | 240 | `arXiv_240.csv` |
| **Total identified** | | **4305** | |
| Duplicates removed | | 1411 | |
| Unique records screened | | 2894 | `records_identified_all_sources.csv` |

Screening and eligibility decisions:
- Title/abstract: `screening_triage_sheet.xlsx` (tiers) and `screening_decisions.csv` (96 included, 2798 excluded).
- Full text: `fulltext_decisions.csv` (115 assessed = 96 database + 19 citation chasing; 81 included, 34 excluded with reasons).
- Data charting of the 81 included studies: `S4_evidence_table.csv`.
Full Boolean search strings are reproduced in `PRISMA-ScR_checklist.md`.
