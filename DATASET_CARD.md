# Combined Daraz Product Reviews (Roman Urdu + English code-mixed)

Built for the NLP OEL "Multilingual Product Review Analyzer for Pakistani E-commerce".

File: `data/processed/daraz_reviews.csv` (20,469 rows, UTF-8)

## Sources

| Source value | Rows kept | Origin |
|---|---|---|
| `daraz_roman_urdu` | 3,856 | Kaggle, "Daraz Roman Urdu Reviews" (naveedhn). Sentiment and aspect keywords taken from the processed copy in the GitHub repo nimra16/Roman-Urdu-fake-review-detection, which matched the original file row by row on review text, product ID, customer ID, date and rating. |
| `daraz_code_mixed` | 16,613 | Kaggle, "Daraz Code Mixed Product Reviews" (yrrebeere). Mostly English with some Roman Urdu and a few Urdu script reviews. |

Citation requested by the repo authors if their code or data is used:
Mughal, N., Mujtaba, G., Mughal, M. H., Manaf, A., Kamangar, Z. (2025). Fake Reviews Detection on E-Commerce Websites Using Novel User Behavioral Features: An Experimental Study. ACM Transactions on Asian and Low-Resource Language Information Processing. https://doi.org/10.1145/3748493

Neither Kaggle page states a license.

## Columns

| Column | Meaning |
|---|---|
| `id` | Row ID (R00001 onward) |
| `source` | `daraz_roman_urdu` or `daraz_code_mixed` |
| `review_text` | Original review text, whitespace tidied only |
| `sentiment` | positive, negative or neutral. For `daraz_roman_urdu` this is the Sentiment column of the repo copy; for `daraz_code_mixed` it is the Sentiments column of the Kaggle file. How each was produced is not documented. |
| `lang_estimate` | english, roman_urdu, mixed_or_unclear or urdu_script. A word-list heuristic, not a hand label. |
| `split` | train, val or test (80/10/10, stratified by source and sentiment, seed 42) |
| `rating` | 1 to 5 stars, `daraz_roman_urdu` only |
| `sentiment_from_rating` | 1-2 negative, 3 neutral, 4-5 positive, `daraz_roman_urdu` only. Differs from `sentiment` in many rows. |
| `product_id` | Daraz product ID, `daraz_roman_urdu` only |
| `date` | Review date (2016-02 to 2020-01), `daraz_roman_urdu` only |
| `aspect_keywords` | Keywords per review separated by " \| ", `daraz_roman_urdu` only (191 rows empty). Noisy, includes some general words. |

## Cleaning

- Started with 20,913 reviews (3,923 + 16,990).
- Removed 43 rows whose identical text carried conflicting sentiment labels.
- Removed 401 repeated texts (case and spacing ignored), keeping the first.
- Dropped customer names and customer IDs.

## Not included

RUWV-NSR, RUSAD and the 17,898-sentence RUSAD variant were left out because their text is mostly general social media comments, not product reviews.

## Known limits

- Overall classes: positive 59.7%, negative 25.7%, neutral 14.6%.
- Language estimate overall: english 14,754, roman_urdu 4,814, mixed_or_unclear 840, urdu_script 61.
- About 81% of rows come from the code-mixed source, so the data is mostly English.
- No product name or category column.
