# Python code similarity

A small website that finds Python programs solving the same task as a given program, and compares two
programs with each other.

* **Search the dataset.** Upload a Python file, or paste the code, and the site ranks 226,989 accepted
  solutions to 800 programming problems (Project CodeNet, Python800) by their similarity to it. Select a
  result to see both programs side by side, as written or normalized.
* **Compare two programs.** Upload or paste two programs to get their similarity, its components, and how it
  compares with pairs of benchmark programs that solve the same task or different tasks.

## How the similarity is computed

Each program is first normalized on its syntax tree: unused imports and helper functions are removed,
fast-input idioms are rewritten as `input()`, one-line helpers are inlined and constants are folded. The
similarity is then a weighted mean of four cosine similarities:

| Component | Weight |
|---|---:|
| Learned index (LSSI) over identifier-masked tokens, syntax-tree subtrees and literals | 1.00 |
| Raw tokens | 0.20 |
| Literals (strings and folded numbers) | 0.02 |
| API-aware tokens (library and built-in names kept, other names masked) | 0.01 |

LSSI is a linear map from these features to 128 numbers per program, trained with a supervised contrastive
loss on 400 of the 800 problems; the weights were chosen on 200 other problems. On 2,000 queries from the
remaining 200 problems, the first result solves the same task 97% of the time.

## How it is hosted

The site runs on Streamlit Community Cloud from this repository. The search index (`app_bundle.tar`, about
1.4 GB) is too large for the repository itself, so it is attached to the repository's latest GitHub release;
the app downloads it once when it starts (one or two minutes after a cold start). Another address can be
given with the `LEXSTRUCT_BUNDLE_URL` secret.

## Run it on your own computer

Python 3.12 or newer:

```bash
pip install -r requirements.txt
streamlit run streamlit_app.py -- --bundle path/to/app_bundle    # an unpacked app_bundle.tar
```

## Credits

Programs and problems come from [Project CodeNet](https://github.com/IBM/Project_CodeNet) (IBM Research),
Python800 benchmark.
