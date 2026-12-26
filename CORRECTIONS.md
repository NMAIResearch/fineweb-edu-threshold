# Corrections

## Version 1.2, 26 December 2026

The list of the article, word for word, against version 1.1 of 2 August 2026:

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

From the article's note on earlier versions: Version 1.1 was made with the assistance of Claude, a model of Anthropic. Models of OpenAI helped to find two of the errors named above: GPT-6 the marker tokens (point 3, September 2026) and GPT-6.1 Sol the pair that spanned two steps (point 5, November 2026). Version 1.1 stays on Zenodo in a record of its own (DOI 10.5281/zenodo.21751942), and so does version 1.0 of 1 August 2026, whose PDF is the same file (DOI 10.5281/zenodo.21740082).

With version 1.2 these files left the repository: `verify_frozen.py`, `recompute_content_metrics.py`, `content_metrics.json`, `sync_public_summaries.py`, `build_tool.py`, `index.html`, `test_explorer.py`, `marginal_test.py`, `redteam_checks.py`, `by_dump.csv`, `corrected_by_dump.csv`, `redteam_check_a.csv` and `score_grid.csv`. `reproduce.py` and the CSV tables take their place; the sections below describe those files as they were at the time.

## Content-token correction, September 2026

This correction was made in the repository and the explorer before version 1.2. Version 1.2 carries it into the article and the Zenodo record.

The stored `bert_tokens` lengths include CLS and SEP. Comparing those lengths directly with a content budget counted special tokens as source text. `token_lengths.py` subtracts those tokens; `recompute_content_metrics.py` creates the canonical metrics and per-snapshot series from the unchanged frozen intermediates. `sync_public_summaries.py` generates the token-summary paragraph of the README and the dataset card. `build_tool.py` embeds the same metrics in the explorer.

`by_dump.csv` and `redteam_check_a.csv` preserve historical aggregates. The explorer takes truncation from `corrected_by_dump.csv`, retaining the score counts from `by_dump.csv`. It does not plot the fixed-score series to 2025: those aggregates lack the individual lengths needed for an exact correction, and the page texts were not kept. Version 1.2 withdraws the series. That series used capped, first-eligible rows within shards, which also limits representativeness.

The manuscript distinguishes provider-reported metrics from reproduced calculations. The published training script reports multiclass macro-F1 and does not reproduce the model card's binary headline. Historical content-classifier AUCs remain attributed to stored outputs; they are not evidence of equivalence or educational quality. The earlier capped-pool boundary-tokenisation statement could not be verified and is gone. No downstream model was evaluated.

Until version 1.2 `verify_frozen.py` checked the corrected counts, shares, medians and correlations of the 94 crawls of 2013 to 2023. It did not verify raw-shard sampling, historical AUCs or every upstream claim. `test_explorer.py` checked embedded numerical parity and rejected the historical series as an active chart. These checks were not an independent review.

OpenAI GPT-6 assisted this correction. OpenAI competes with model providers discussed in the research. The original analysis received assistance from Claude, made by Anthropic.

## Adjacent-score control, November 2026

Found 3 November 2026. The fixed-score control in `redteam_checks.py` added 0.015625 at every point. At 1.75 that skips 1.7578125, which `score_grid.csv` shows is an occupied score, so that pair spans two bfloat16 steps, not one; the other five are adjacent. The PDF of version 1.1 labels all six "one bfloat16 step apart". The script was changed to select the next bfloat16 value, but the corrected control was not run again. Version 1.2 leaves the six pairs out and has new word tests on the crawls of 2024 and 2025.

Found by GPT-6.1 Sol (OpenAI) in a review of this repository and checked against `score_grid.csv` by Claude Opus 5.5 (Anthropic). OpenAI and Anthropic compete with model providers discussed in the research.
