# Dataset

`Project_CodeNet_Python800.tar.gz` is the Python800 benchmark of IBM's Project CodeNet: 800 programming
problems with 300 accepted Python submissions each (240,000 programs). Unpack it here before running anything:

    tar -xzf Project_CodeNet_Python800.tar.gz      # creates Project_CodeNet_Python800/p00000 ... p00799

The two JSON files fix the evaluation set used throughout the project (seed 881):

* `memberships.json`: the 8,000 query programs and the 226,989 corpus programs that remain after cleaning
  (4,379 programs that Python 3 cannot read and 632 duplicates removed).
* `problem_splits.json`: 400 development, 200 validation and 200 test problems.

Source: Project CodeNet (Puri et al., 2021, arXiv:2105.12655), https://github.com/IBM/Project_CodeNet.
The dataset is shared under the Community Data License Agreement – Permissive, Version 2.0:
https://cdla.dev/permissive-2-0/
