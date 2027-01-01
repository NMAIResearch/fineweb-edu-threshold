# Admission to FineWeb-Edu: tables and full rebuild pipeline

NMAI Research, ORCID [0009-0003-4213-7769](https://orcid.org/0009-0003-4213-7769) · Version 1.2 · 26 December 2026 · DOI [10.5281/zenodo.21740081](https://doi.org/10.5281/zenodo.21740081) (all versions).

Complete table definitions and full Hugging Face rebuild instructions summarised in [README.md](../README.md).

## The tables

| File | Row definition | Size |
|---|---|---|
| `pages_by_crawl.csv` | A crawl, with its exact numbers of pages in FineWeb, FineWeb-Edu-score-2 and FineWeb-Edu (Hugging Face data set viewer, read on 24 December 2026) | 5 KB |
| `older_crawls_scores.csv` | A crawl of 2013 to 2023, with the counts of its sampled file: pages, kept, kept below 3, at 3.0 or more, at 2.5 and one step on either side, and GPT-2 tokens | 8 KB |
| `older_crawls_lengths.csv` | A page of the 188,000-page length sample of those crawls: score, rounded score, and length in the classifier's own tokens without its two markers | 6.0 MB |
| `newer_crawls_strata.csv` | A crawl of 2024 or 2025 and a kind of row group (cut-only, kept-only, mixed), with its exact number of pages from the files' metadata | 2 KB |
| `newer_crawls_row_groups.csv` | A row group of up to 1,000 pages read from those crawls, with its file and its counts, as above, and how many scores are bfloat16 values and agree with each rounding rule | 5.2 MB |
| `newer_crawls_lengths.csv` | A page of the 30,720-page length sample of those crawls, with its file and row group, score, rounded score and length in the classifier's tokens | 2.4 MB |
| `classifier_tests.csv` | A page scored again by the classifier in float32 on a processor: the test, its group, the published score, the score of the first and of the last 510 tokens, and the length | 85 KB |
| `word_tests.csv` | One comparison of the word tests on the crawls of 2024 and 2025: pages per group, area under the ROC curve and its standard deviation across five folds | 0.2 KB |
| `score_counts.csv` | A score value in a crawl's sampled file, or in one kind of row group read from a crawl of 2024 or 2025, with the number of pages read at that score | 1.0 MB |
| `card_confusion_matrix.csv` | A rating by Llama-3-70B-Instruct in the classifier's model card (46,867 held-out pages), with the number of pages put in each class | 0.3 KB |

The tables hold numbers and the data set's own file and row-group addresses, no text of any page. The new tables take 14.6 MB together.

## The whole way again

These programs read Hugging Face and need numpy, pandas, pyarrow, huggingface_hub and tokenizers; the classifier tests also need torch and transformers, and the word tests scikit-learn. They keep their work in the folder named by `FINEWEB_EDU_WORK`, or in `./work`.

```
list_files.py          the files of FineWeb-Edu-score-2 at the commit read
read_footers.py        the metadata of the files of the crawls of 2024 and 2025
sample_new.py          the stratified samples of those crawls (seeded)
classifier_tests.py    the tie at full precision and the reading window, on the processor
word_tests_new.py      the word tests on the crawls of 2024 and 2025
make_tables.py         the tables above, from the work folder and the two frozen files
download_random.py     the seeded list and the download of the files of the crawls of 2013 to 2023
analyse_full.py        the two frozen files, from those downloads (uses token_lengths.py)
```

To draw the same samples, run `read_footers.py` for the eleven crawls CC-MAIN-2024-10 to CC-MAIN-2025-05 only, then `sample_new.py` for all 16: a crawl whose file metadata `read_footers.py` has saved is sampled in two stages (24 random files, then row groups), the other five across all files. The download for the older crawls is about 249 GB; the samples of the newer crawls read about 7 GB by byte ranges, most of it file metadata.
