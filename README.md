\# SnackSearch



A from-scratch Bag-of-Words vector search engine built in Python using NumPy and Pandas—no external vector databases or LLM wrappers.



\## Features

\- \*\*Custom Tokenizer:\*\* Lowercase normalization, punctuation stripping, and regex stopword filtering.

\- \*\*Vector Encoding:\*\* Binary Bag-of-Words matrix constructed dynamically from the dataset vocabulary.

\- \*\*Fast Scoring:\*\* Dot-product similarity scoring via NumPy matrix multiplication (`matrix @ query\_vec`).



\## Usage

```bash

pip install numpy pandas

python snacks\_search.py

