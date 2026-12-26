# Admission to FineWeb-Edu

*Descriptive study · NMAI Research · ORCID 0009-0003-4213-7769 · Version 1.2 · 26 December 2026 · CC BY 4.0 · DOI 10.5281/zenodo.21740081 (all versions)*

AI disclosure: this work was produced through an AI-assisted workflow directed and reviewed by the author.

## Summary

An estimated 57% of the pages in FineWeb-Edu, a public collection of web pages for training language models, scored below 3 before rounding. The makers' rule keeps pages that score 3 or more for educational value, on a scale of 0 to 5. It rounds each score first, so a page with 2.6 counts as 3 and gets in. The results do not show that the filter is wrong or the collection poor.

Hugging Face made FineWeb-Edu from its larger collection FineWeb. It keeps 1.53 billion of FineWeb's 25.9 billion pages. Only 5.9% enters, while 94.1% is left out. A small model, the classifier, gives the scores. In 2024 the makers tested the rounded rule and found that a threshold of 3 gave the best average results. Still, the data set card's words, "a threshold of 3 (on a scale of 0 to 5)", leave out details that decide which pages get in.

By the makers' own table, the classifier's F1 for kept pages is 68%. F1 measures pages missed and wrongly kept. In 2024 the makers reported 82% for the split at 3, a figure close to the average over kept and cut pages.

The classifier reads only the first 510 tokens of a page, where a token is a word or a piece of one. Roughly 60% of admitted pages exceed that limit overall, rising to two in three across the 2024 and 2025 crawls. Which part of a page is read changes admission. In this paper's own test, scoring long kept pages on their last 510 tokens instead of their first would have cut 120 of 300. Among the 141 pages long enough for the two parts not to overlap, 74 would have been cut.

An estimated 38 million pages that score exactly 2.5 are cut, because rounding sends a tie to the even number, 2. Scoring runs in a coarse numeric format, leaving large numbers of pages landing on identical values. Scored again in the finer float32 format on a processor, 122 of 400 such pages came out above 2.5 and none on it.

Admission also depends on how a page is written. A study of May 2026 had a language model rewrite 100,000 FineWeb pages in the style of Wikipedia, with instructions to keep their information. Then 6% of pages that had scored 2 or less reached the threshold, though the authors call their figures approximate. In this paper's test, single-word counts could not tell pages just below the cut from pages just above it.

No update has been made to the data set since 11 July 2025. Overall page counts and the newest-crawl samples were read on 24 December 2026. Scores and page lengths for earlier crawls were drawn in August 2026.

## The filter

A compact BERT-style model, `HuggingFaceFW/fineweb-edu-classifier`, produces a single numerical score for each page. Its authors asked Llama-3-70B-Instruct to score the educational value of 460,000 pages from a single 2024 crawl (CC-MAIN-2024-10). The classifier was then trained to predict those scores. Sources disagree on the count: the data set card gives 500,000, the published ratings hold 467,424 rows, and the classifier's card counts 450,000 for training alone. Llama saw only the start of each page. The ratings card (June 2024) says the first 1,000 characters, while the first 100 published rows run up to 1,500.

On the makers' own held-out table, the classifier's F1 for kept pages is 68%. The model card, unchanged since 2024, reports 82% for the split at 3. Its table covers 46,867 held-out pages. Llama gave a score of 3 or higher to 4,339 held-out pages, and the classifier admits 2,679 of them (62%). Among the 3,513 pages the classifier admits, 834 (24%) received a score below 3 from Llama. The F1 for the far more numerous cut pages is 97%, and the average of the two is 83%. Neither the card nor the corpus paper says how the 82% was averaged. The training script computes only an F1 over the six classes.

Inside `src/run_edu_bert.py`, three statements control the precision format, truncate input text to the tokenizer ceiling and round each output:

```python
model = AutoModelForSequenceClassification.from_pretrained(args.model_name,
                                                           torch_dtype=torch.bfloat16)
inputs = tokenizer(batch[args.text_column], return_tensors="pt",
                   padding="longest", truncation=True).to(device)
batch["int_score"] = [int(round(max(0, min(score, 5)))) for score in logits]
```

Every page is published with its raw `score` and rounded `int_score` in two releases. FineWeb-Edu holds pages with an `int_score` of 3 or more, and FineWeb-Edu-score-2 holds those with 2 or more. Neither data set has changed since version 1.4.0 on 11 July 2025, which added six crawls from January to June 2025. The classifier's files have not changed since 17 November 2024.

## 1. Rounding moves the threshold to just above 2.5

An estimated 869 million of FineWeb-Edu's 1.53 billion pages scored between 2.5 and 3. Those pages make up 57.0% of the collection. The share is 57.2% in the 94 crawls of 2013 to 2023 and 55.8% in the 16 crawls of 2024 and 2025. Measured in tokens, they hold 56.0% of kept text in the older crawls and 54.4% in the newer ones.

| Pages of FineWeb-Edu-score-2 | 2013 to 2023 | 2024 and 2025 |
|---|---|---|
| Cut (`int_score` below 3) | 78.4% | 76.3% |
| Kept only by rounding (score above 2.5, below 3.0) | 12.4% | 13.2% |
| Score 3.0 or more | 9.2% | 10.5% |

Both columns are estimates, with each crawl weighted by its exact numbers of kept and cut pages (Method). The first comes from all 84,005,795 pages of one random file per crawl, drawn in August 2026. The second comes from 45,039,444 pages read across the newer crawls. Pages scoring under 1.5 are already excluded from FineWeb-Edu-score-2.

The real boundary sits just above 2.5 because the recommended rule, `int_score >= 3`, applies to the rounded score. A page scoring 2.6 counts as 3 and passes. The rounding step is documented in the 2024 corpus paper: "we rounded the model’s output scores to integers from 0 to 5. We then used fixed thresholds". The classifier's card also shows rounding in its example code and recommends `int_score >= 3`. The two data set cards, as read on 24 December 2026, omit it. Each refers to "setting a threshold of 3 (on a scale of 0 to 5)" and "filtering out samples with scores lower than 3". Taken at face value, that wording implies a boundary at 3.0.

Because Llama's ratings are whole numbers, rounding to the nearest integer is a natural way back to them. The makers' table gives the best case for rounding. Of the 3,025 held-out pages the classifier put in class 3, Llama had rated 2,199 (73%) at 3 or more. Because the table does not split class 3 at 3.0, it says nothing about pages between 2.5 and 3 alone.

## 2. The classifier reads only the start

About 60% of the pages in FineWeb-Edu are longer than the 510 tokens the classifier reads, and the classifier sees about 42% of the kept text. The model has 512 positions, two of them for markers, so the script cuts every text to fit. Long pages have become more common. Among kept pages, the share cut short rose from 58.4% in the crawls of 2013 to 2023 to 66.5% in those of 2024 and 2025. Between those two periods, their median length rose from 611 to 725 tokens. The share of text read stayed near 42%. Most unread text sits in the longest tenth of these pages.

| Pages of FineWeb-Edu-score-2 longer than 510 tokens | 2013 to 2023 | 2024 and 2025 |
|---|---|---|
| All pages | 54.3% | 60.3% |
| Kept | 58.4% | 66.5% |
| Kept only by rounding | 57.0% | 64.5% |
| Score 3.0 or more | 60.3% | 68.9% |

Lengths were counted with the classifier's own tokenizer on 188,000 pages of the older crawls (sample of August 2026) and 30,720 of the newer, each crawl weighted as in section 1.

Scoring the end of a long page instead of its start would have cut 120 of 300 kept pages (40%) from the crawls of 2024 and 2025. The classifier was run on 300 long kept and 300 long cut pages from those crawls, once on the first 510 tokens, as the filter does, and once on the last 510. On the last window, the kept pages' median score fell from 2.94 to 2.70. Among the 159 kept pages shorter than 1,020 tokens, where the two windows overlap, 46 would have been cut. Among the other 141, 74 (52%) would have been cut. Pages kept only by rounding fared worse than those at 3.0 or more, at 86 of 160 against 34 of 140. Keeping the higher of the two scores would have kept all 300 and let in 20 of the 300 cut pages (6.7%), 19 of them through their last window. Re-scoring the first window in float32 changed the published decision for only 1 of the 600 pages, so the differences come from the window.

Judging a page by its start is part of the design, because the opening also decided the ratings the classifier learned from.

## 3. A tie at 2.5 cuts an estimated 38 million pages

An estimated 38.3 million pages of FineWeb-Edu-score-2, or 0.55% of that release, score exactly 2.5 and are cut. Python's `round` sends an exact tie to the even neighbour, so 2.5 becomes 2. Rounded half up, those pages would have been kept and made up 2.4% of the kept pages.

All 45,039,444 scores inspected from the 2024 and 2025 crawls take exact bfloat16 values. Applying round-half-to-even recovers the published `int_score` for each one. Many pages share one value because the script runs the model in bfloat16, a format with few digits whose values between 2 and 4 lie 0.015625 apart. Pages do not spike at 2.5. In those crawls, an estimated 6.3 million pages sit at 2.5, compared with 6.4 million one step below and 6.2 million one step above.

Re-scoring a sample in the much finer float32 format removes the tie. Out of 400 pages originally recorded at exactly 2.5, none stayed on the boundary: 122 moved above 2.5 and 278 fell below. Neighbouring pages mostly kept their side. One step below 2.5, 150 of 150 stayed below; one step above, 142 of 150 stayed above. Because the second scoring ran on a processor rather than the makers' hardware, it cannot separate the number format from the hardware, and the difference works both ways. If the test's rates held in all crawls, about 12 million tied pages would pass at full precision, and about 2 million pages one step above 2.5 would be cut. Across 1,300 pages, published scores sat on average 0.003 above the float32 scores of the same text (standard deviation 0.007), which probably explains why fewer than half of the tied pages pass.

## 4. Word counts and writing style

Single-word counts did not detect the admission boundary on the crawls of 2024 and 2025. The test counts single words weighted by TF-IDF and learns from them by logistic regression under five-fold cross-validation. Results are measured as area under the ROC curve (AUC), where 0.5 is chance and 1.0 is perfect. Pages cut at exactly 2.5 against pages kept one step higher scored 0.495, and 0.486 with shuffled labels. Pages at 2.0 or less against pages at 4.0 or more scored 0.995, so the test does see a large difference. Comparing admitted pages under 3.0 with those at 3.0 or higher produced an AUC of 0.750, though the two bands span unequal score widths.

Writing style influences the classifier's output. An ACL 2026 study, first posted in May 2026, had Qwen 2.5 72B Instruct rewrite 100,000 FineWeb pages in the style of Wikipedia. The model was told to keep the information and change only the presentation. At a threshold of 3, the FineWeb-Edu classifier admitted 6% of the rewritten pages whose original had scored 2 or less. The abstract reports that the classifier would reverse its filtering decision for about 7% of evaluated documents. Its average score increased from 1.19 to 1.49, a smaller shift than the other two classifiers tested. The study does not test rounding or the 510-token limit. Its authors call their numbers an approximation, because rewriting by a model yields inaccuracies and noisy output.

In later collections, the makers changed two of the details measured here. For the November 2025 PDF collection FinePDFs-Edu, the authors trained fresh classifiers that read the opening 2,048 tokens. In documents exceeding 10,000 characters, those models score the final 2,048 tokens as well and retain whichever score is higher. Instead of a fixed threshold, FinePDFs-Edu keeps the best-scoring 10%, as does FineTranslations-Edu, the makers' translated pages of January 2026. The FinePDFs-Edu card says a threshold of 3 would have kept only about 2% of the PDFs.

## Over the years

The share of FineWeb pages that pass rose from 5.0% in the crawls of 2013 to 7.2% in those of 2024, with a Pearson r of 0.91 against the year over 110 crawls. As admitted pages grew longer, a greater proportion hit the truncation cap. Meanwhile, the share of kept pages that pass only by rounding stayed between 55.7% and 57.8% in every year.

Measured by page count, 94.1% of FineWeb is excluded from FineWeb-Edu. The data set card of July 2025 says the filter "removed 92% of the dataset, leaving us with 1.3T educational tokens" without stating the unit counted. Measured against FineWeb's 15 trillion tokens, 1.3 trillion would mean 91% removed. Both token totals come from the 2024 corpus paper, which counted 96 crawls rather than 110.

| Year | Crawls | Kept, % of FineWeb | Kept, scored below 3 | Kept, longer than 510 tokens |
|---|---|---|---|---|
| 2013 | 2 | 5.0% | 56.8% | 54.5% |
| 2014 | 8 | 5.2% | 56.3% | 55.6% |
| 2015 | 10 | 5.4% | 56.5% | 55.4% |
| 2016 | 9 | 5.5% | 56.7% | 54.4% |
| 2017 | 12 | 5.2% | 57.0% | 54.7% |
| 2018 | 12 | 5.5% | 57.8% | 56.9% |
| 2019 | 12 | 5.8% | 57.7% | 59.8% |
| 2020 | 9 | 5.9% | 57.6% | 58.8% |
| 2021 | 9 | 6.0% | 57.8% | 62.3% |
| 2022 | 6 | 6.3% | 57.4% | 64.0% |
| 2023 | 5 | 6.7% | 56.9% | 63.3% |
| 2024 | 10 | 7.2% | 55.9% | 66.1% |
| 2025 | 6 | 7.2% | 55.7% | 67.0% |

Figures in the third column come from complete page counts rather than samples. The last two columns are sample estimates, drawn for the older crawls from the August 2026 sample, with each crawl weighted by its number of kept pages.

## Scope and use

Applied to raw scores, "keep pages scoring 3 or more" would admit fewer than half as many pages. Among kept pages, 42.8% score 3.0 or more in the crawls of 2013 to 2023, and 44.2% in those of 2024 and 2025. Users who want only those pages can filter on `score >= 3.0`, though whether that filter trains a better model was not tested here. According to the authors, raising the cutoff above 3 improved knowledge and reasoning scores while noticeably reducing performance on HellaSwag and PIQA.

Publishing every page's score made this check of FineWeb-Edu possible. Because a threshold decides the text a model learns from, the details behind it are worth measuring. Without published scores, single decisions can be checked only by running the filter again, where the filter is public.

## Method

Page counts are exact for every crawl; scores and lengths come from weighted samples, and classifier tests from fixed-seed draws.

**Counts.** Page counts per crawl for FineWeb, FineWeb-Edu-score-2 and FineWeb-Edu come from the Hugging Face data set viewer, which reads file metadata. All three answers were complete rather than partial, and the crawls add up to each total. Group figures weight each crawl's sample shares by these exact counts, separately for kept and cut pages.

**Older crawls (2013 to 2023).** Pages here are shuffled; one file per crawl (94 in all) was drawn with a fixed seed in August 2026. Against the exact counts, each file's kept share lies within 1.1 points of its crawl's share, 0.16 points on average. Every score in those files was read, and 2,000 pages per crawl were tokenised. A check in this paper reproduces all 96 figures taken from these files.

**Newer crawls (2024 and 2025).** Files here group pages by `int_score`, so one file is not a fair sample. Each file stores row groups of up to 1,000 pages, classified by metadata into cut-only, kept-only and a few mixed groups with exact page counts. Scores were read for a random share of each kind, 45,067 row groups with 45,039,444 pages. Eleven crawls used two-stage sampling: 24 random files first, then row groups within them. The other five crawls were sampled across all files; in those five, kept pages counted from metadata equal FineWeb-Edu's count to the page. For lengths, 24 kept-only and 24 cut-only row groups per crawl were read with their text. From each of those row groups, 40 random pages were taken. For the tests, more pages were taken from the same row groups at the scores being compared.

**Tests.** The classifier ran in float32 on the processor under the published decision rule, on fixed-seed draws from the newer crawls' text samples. The word tests kept the settings of August 2026, with equal groups of 2,890 pages at the boundary. The rounding band used equal groups of 6,792 pages, and the control used 8,436.

**Uncertainty.** The 55.8% estimate has a 95% interval of 55.8% to 55.9%. The interval comes from 300 bootstrap draws of files and then of row groups within those files. The 57% estimate has no interval, because one file per older crawl cannot show how files vary. The 66.5% estimate carries a binomial interval of ±0.7 points, wider in truth because pages come in clusters. In the classifier tests, the 122 of 400 tied pages carry ±4.5 points. The 120 of 300 kept pages carry ±5.5 points. For the 20 of 300 cut pages, the interval is ±2.8 points.

## Limits

- **Conditions that would alter these findings.** A release that scores pages again at full precision or with a longer window would change sections 2 and 3 and could move the 57%. On these published scores, the true share depends only on the rounding rule, though a different sample could shift the 57% estimate.
- **Samples.** Page counts are complete. Scores and lengths come from samples whose intervals ignore part of the clustering.
- **Classifier tests.** The tests used float32 on a processor, on 2024 and 2025 pages only, rather than bfloat16 on the makers' hardware. They show where pages fall at full precision and do not show the totals a new run would produce.
- **Vocabulary and presentation.** The word tests count single words and miss order or style, to which the study shows the classifier responds. Those published results come directly from the study and were not replicated here.
- **Model quality.** No language model was trained on the collection, so nothing here says how these details affect models that learn from FineWeb-Edu. Pages below 1.5 are outside the data.

## Reproduction

```
reproduce.py           the figures of the text, from the enclosed tables, with Python alone
make_tables.py         those tables, from the work folder of the full path
list_files.py          the files of FineWeb-Edu-score-2 at the commit read
read_footers.py        file metadata of the crawls of 2024 and 2025
sample_new.py          the stratified samples of those crawls
classifier_tests.py    the tie at full precision and the reading window
word_tests_new.py      the word tests on the crawls of 2024 and 2025
download_random.py     the files of the crawls of 2013 to 2023
analyse_full.py        the frozen files of those crawls
```

From the same tables, `build_explorer.py` makes an interactive page at https://nmairesearch.github.io/fineweb-edu-threshold/ for the 6.95 billion pages of FineWeb-Edu-score-2. For any cutoff, rounding and choice of crawls, the page shows how many stay and go, how many stay only through rounding, and how long kept pages are. Under the filter's rule, 1.53 billion stay and 5.42 billion go.

The rounding rule can be checked by hand on any sampled FineWeb-Edu-score-2 file of 2013 to 2023:

```python
(np.round(np.clip(df.score, 0, 5)).astype(int) == df.int_score).all()   # True
(np.floor(np.clip(df.score, 0, 5) + 0.5).astype(int) == df.int_score).all()   # False
```

## Verification

Every source listed below was consulted on 24 December 2026 and archived with its retrieval time and digest. The 82% F1 figure, the 46,867-page table and the threshold test results come straight from the makers. Every share quoted from that table is simple arithmetic on its entries.

Counts, shares, lengths and test results were computed on 24 and 26 December 2026 by the scripts above; `reproduce.py` works out 172 of the text's figures again from the enclosed tables, and a further check compared every number of the text with the results and the saved sources. Code from the May 2026 study was not inspected. Checks on 24 December 2026 across two web searches, the makers' commit histories and their catalogue of models and data sets turned up no newer release of FineWeb-Edu or its classifier.

## Sources

All sources below were read on 24 December 2026; the dates in the table are those of the version or service read.

| Source | Used for | Date |
|---|---|---|
| Hugging Face, [FineWeb-Edu](https://huggingface.co/datasets/HuggingFaceFW/fineweb-edu) and [FineWeb-Edu-score-2](https://huggingface.co/datasets/HuggingFaceFW/fineweb-edu-score-2), cards and commit lists | Threshold wording, versions, the makers' tests | Version 1.4.0 of 11 July 2025 |
| Hugging Face, [fineweb-edu-classifier](https://huggingface.co/HuggingFaceFW/fineweb-edu-classifier), card, script and configuration | Model, F1, table of held-out pages, rounding, number format | Commit of 17 November 2024 |
| Hugging Face, [data set viewer, size service](https://datasets-server.huggingface.co/size?dataset=HuggingFaceFW/fineweb-edu) | Pages per crawl of FineWeb, FineWeb-Edu-score-2 and FineWeb-Edu | 24 December 2026 |
| Hugging Face, [fineweb-edu-llama3-annotations](https://huggingface.co/datasets/HuggingFaceFW/fineweb-edu-llama3-annotations), card and first 100 rows | Length of the rating prompt | June 2024 |
| Hugging Face, [the makers' data sets and models](https://huggingface.co/HuggingFaceFW) | Later collections and their dates; no newer classifier | 24 December 2026 |
| Hugging Face, [FinePDFs-Edu](https://huggingface.co/datasets/HuggingFaceFW/finepdfs-edu), card | Reading window and selection of the later collection | 11 November 2025 |
| Hugging Face, [FineTranslations-Edu](https://huggingface.co/datasets/HuggingFaceFW/finetranslations-edu), card | Selection of the top 10% | 8 January 2026 |
| [*The FineWeb Datasets*](https://arxiv.org/abs/2406.17557v2), arXiv:2406.17557, version 2 | Rounding, the rated crawl, the makers' threshold tests | 31 October 2024 |
| [*Is a Document Educational or Just Wikipedia-Style?*](https://aclanthology.org/2026.acl-short.10.pdf), ACL 2026, short paper 10; [preprint](https://arxiv.org/abs/2605.23721) | Rewriting in the style of Wikipedia | 21 May 2026 |
| NMAI Research, [version 1.1 of this paper](https://doi.org/10.5281/zenodo.21751942), frozen files | Scores and lengths of the crawls of 2013 to 2023 | 2 August 2026 |

### Related papers

Also by NMAI Research: [Electricity for Web Bots: Two Estimates](https://doi.org/10.5281/zenodo.20512703).

### Citation

> NMAI Research (26 December 2026). *Admission to FineWeb-Edu (v1.2).* Zenodo.  
> <https://doi.org/10.5281/zenodo.21740081>

The DOI above leads to the latest version of this record.

### Licence

[Creative Commons Attribution 4.0 International (CC BY 4.0)](https://creativecommons.org/licenses/by/4.0/)

## Changes in version 1.2

Version 1.2 revises version 1.1 of 2 August 2026, then titled *What actually admits a document to FineWeb-Edu*.

1. **All crawls.** Version 1.1 left out the 16 crawls of 2024 and 2025, whose files are grouped by score. Those crawls are now sampled to fit that layout, and page counts for all 110 crawls are complete.
2. **Additions.** Version 1.2 adds the tied pages at full precision, the last 510 tokens of long pages and the word tests on the newer crawls. It also adds the yearly series, the F1 of the kept pages, the May 2026 study and the makers' later collections.
3. **Truncation.** Version 1.1 counted two marker tokens per page as text, so it reported 58.2% where its sample gives 58.0%. Weighted by crawl as here, its sample gives 58.4%. Version 1.1 also said the share of text read was falling, but it is not.
4. **Withdrawn claims.** Version 1.2 drops:
   - the series of pages at one fixed score up to 2025;
   - "calibrated on 2013 text" (the ratings come from a crawl of 2024);
   - the claim that FineWeb-Edu is "the only widely used one that publishes its filter's per-document score inline";
   - "no locally detectable signal anywhere on its range";
   - the claim that the control "can see educational quality";
   - the claim that "a filter that does not publish its scores cannot be audited", since a public filter can be run again.
5. **Smaller corrections.** Version 1.1 called the model "at its weakest exactly where the threshold falls". Yet classes 4 and 5 score lower than class 3 in the model card's table. The six neighbouring word-test pairs from version 1.1, one of which spanned two steps rather than one, are left out.

### Earlier versions

Anthropic's Claude model assisted in producing version 1.1. OpenAI models contributed to resolving two of the errors listed above: GPT-6 assisted with correcting the error that counted marker tokens as text (point 3, September 2026), and GPT-6.1 Sol identified the pair spanning two steps (point 5, November 2026). Version 1.1 stays on Zenodo in a record of its own (DOI 10.5281/zenodo.21751942). Version 1.0 of 1 August 2026 also stays on Zenodo in its own record (DOI 10.5281/zenodo.21740082), with the same PDF file as version 1.1.

## AI assistance and interests

The author directed the work and approved this version for release.

| Model, maker | Harness | Work done | Its maker's interest |
|----|----|----|--------|
| Claude Opus 5.5 and 5.6, Anthropic | Claude Code 2.1.354 and 2.1.358 | Collection of the data, calculations, draft, wording check | Sells AI models; models trained on open collections such as this one compete with them |
| Gemini 4 Neon, Google | Antigravity 1.6.4 | Check of the facts against the sources, final wording | Sells AI models; models trained on open collections such as this one compete with them |
| GPT-6.3 Astra, OpenAI | Codex 0.180.0 | Check of the finished text against its evidence | Sells AI models; models trained on open collections such as this one compete with them |

These models are not neutral, and AI errors may survive review.
