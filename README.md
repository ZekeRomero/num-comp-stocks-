# Root finders for Black-Scholes implied volatility

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/ZekeRomero/num-comp-stocks-/blob/main/reproduce.ipynb)

## Overview

Implied volatility is the σ that makes the Black-Scholes formula return an option's
market price. The formula has no closed-form inverse, so σ has to be found with a
root finder, and the choice of method matters most exactly where traders care:
deep in or out of the money and close to expiry, where the price barely moves with σ
(vega is tiny) and the problem becomes badly conditioned. We take thousands of
contracts with a known σ, price them, and ask each method to recover σ: SciPy's
bisection, Newton, Brent and Ridders, our own Newton/bisection hybrid, and Jäckel's
"Let's Be Rational" (via py_vollib) as the state-of-the-art reference. For every
contract we record the error, the number of price evaluations and whether the method
failed, and we label each contract by how well posed it is in float64, so a failure
can be blamed on the method or on the problem. The results show that textbook Newton
is the only method that fails on solvable contracts, that a simple safeguard (our
hybrid) fixes every one of those failures while staying the cheapest general-purpose
method, and that the remaining errors come from the problem's conditioning, not from
the root finders.

## How it works and how to run it

The pipeline runs in 4 steps:

1. **Build the test grid** (`grid.py`). For each true σ in {0.1, 0.3, 0.6}, 11 expiries
   from 1 to 730 days and 41 strikes with log-moneyness ln(K/F) from -1 to 1, price the
   option with our pricer (`bs.py`). That gives 1,353 contracts per scheme. The `call`
   scheme uses a call at every strike; the `otm` scheme uses the out-of-the-money
   option (puts below the forward, calls above). Each contract is tagged:
   - `no_info`: the float64 price has no time value left, so no method can recover σ;
   - `ill_posed`: rounding the price to float64 alone moves σ by more than 1e-8;
   - `well_posed`: everything else.
2. **Check the pricer** (`check_quantlib.py`) against QuantLib's
   `AnalyticEuropeanEngine` on every contract.
3. **Run every solver on every contract** (`run_benchmark.py`, solvers in `methods.py`).
   Each method gets the target price and returns σ̂. A result is `ok` when
   |σ̂ − σ| ≤ 1e-6, and otherwise `inaccurate`, `not_converged` or `exception`.
   "ok %" is over every contract except `no_info`.
4. **Plot** (`plots.py`) heatmaps of error and evaluation count over strike × expiry.

**Easiest:** open [`reproduce.ipynb`](reproduce.ipynb) with the Colab badge above (it
clones the repo and installs what Colab lacks) or locally with
`jupyter notebook reproduce.ipynb`. It runs all four steps in under a minute and shows
every table and figure.

**From the command line**, in this order:

```
pip install -r requirements.txt
python check_quantlib.py               # step 2: pricer vs QuantLib
python run_benchmark.py --scheme call  # step 3: calls at every strike
python run_benchmark.py --scheme otm   # step 3: OTM option at every strike
python plots.py                        # step 4: heatmaps into results/figures/
```

Settings (all marked `GUESS` in the code and easy to change): S = 100, r = 3%, q = 0;
bracket [1e-4, 5] for the bracketing methods; Newton and the hybrid start at σ = 0.5;
tolerance 1e-12 on σ, at most 100 iterations.

## Files

| File | What it holds | Why it is there |
|---|---|---|
| `bs.py` | Black-Scholes price, vega and intrinsic value | The function every root finder inverts. Uses SciPy's `ndtr` for accurate tails. |
| `grid.py` | The test contracts and their posedness tags | Fixes the true σ, so errors can be measured exactly, and separates method failures from ill-conditioned problems. |
| `methods.py` | The six solvers, wrapped to count price and vega evaluations; our hybrid `newton_bisect` | Gives every method the same target and the same evaluation counter, so cost comparisons are fair. |
| `run_benchmark.py` | Runs every method on every contract, classifies outcomes, writes `results/<scheme>/results.csv` and `summary.csv` | The benchmark itself. |
| `check_quantlib.py` | Compares our prices and vegas with QuantLib on every contract | Shows the targets are correct, so any error is the solver's. |
| `plots.py` | Error and evaluation-count heatmaps | Shows where in strike × expiry each method fails or slows down. |
| `reproduce.ipynb` | Runs everything above and displays every result | One-click reproduction, also in Colab. |
| `requirements.txt` | Pinned package versions | Reproducible installs. |
| `results/<scheme>/summary.csv` | Per method and σ: ok %, failure counts, median evaluations, max error | The numbers in the table below, for all three σ. |
| `results/figures/` | The 12 heatmaps (2 metrics × 2 schemes × 3 σ) | Figures for the write-up. |

The per-contract `results.csv` files and `quantlib_check.csv` are not tracked; the
scripts regenerate them in a few seconds.

## Results

Headline numbers for true σ = 0.3. "Scored" counts every contract that is not `no_info`.

| scheme | method | scored | ok % | ok % well-posed | ok % ill-posed | median evals | max error when ok |
|---|---|---|---|---|---|---|---|
| otm | bisection | 425 | 100.0 | 100.0 | 100.0 | 45 | 4.2e-13 |
| otm | brent | 425 | 100.0 | 100.0 | 100.0 | 21 | 2.5e-13 |
| otm | lets_be_rational | 425 | 100.0 | 100.0 | 100.0 | n/a | 1.0e-13 |
| otm | newton | 425 | 86.4 | 100.0 | 47.3 | 10 | 4.2e-14 |
| otm | newton_bisect | 425 | 100.0 | 100.0 | 100.0 | 10 | 1.7e-13 |
| otm | ridders | 425 | 100.0 | 100.0 | 100.0 | 22 | 5.4e-13 |
| call | bisection | 355 | 96.6 | 100.0 | 84.4 | 45 | 7.3e-07 |
| call | brent | 355 | 96.6 | 100.0 | 84.4 | 19 | 4.5e-07 |
| call | lets_be_rational | 355 | 96.6 | 100.0 | 84.4 | n/a | 2.7e-07 |
| call | newton | 355 | 85.4 | 97.1 | 42.9 | 8 | 1.8e-07 |
| call | newton_bisect | 355 | 96.9 | 100.0 | 85.7 | 8 | 4.7e-07 |
| call | ridders | 355 | 96.6 | 100.0 | 84.4 | 20 | 6.5e-07 |

![Error heatmaps, otm scheme, σ = 0.3](results/figures/error_otm_sigma0.3.png)

# Why we see Newton Fail?
Newton looks at how steep the price changes with volatility at our current guess, then jump to where that slope says the answer is. For options that have a strike far away, the price barely changes when you change the volatility, so that slope is basically flat as its dividing by an almost zero slope gives a massive jump. Thats why we built a hybrid.

What they show:
- **Textbook Newton is the only method that fails on solvable contracts.** Its failures
  sit far from the strike and close to expiry, where vega is tiny and a Newton step
  overshoots or stalls. At σ = 0.6 it even fails 17% of well-posed OTM contracts.
- **Our hybrid fixes every one of those failures at Newton's cost.** `newton_bisect`
  takes a Newton step and bisects when the step leaves the bracket or fails to halve
  the previous step (the `rtsafe` rule from Numerical Recipes). It solves every scored
  OTM contract at every σ, with a median of 7 to 15 price evaluations, against 17 to 29
  for Brent, 20 to 28 for Ridders and 45 for bisection.
- **The remaining failures belong to the problem, not the methods.** On the `call`
  scheme every robust method, including Let's Be Rational, fails nearly the same set of
  ill-posed in-the-money contracts, and pricing those calls loses about 6 digits to
  cancellation (errors near 1e-7 instead of 1e-13). Inverting the out-of-the-money
  option instead (`otm` scheme) removes the problem for every method.
- **The targets are right.** Our pricer agrees with QuantLib to 1e-13 on all 2,706
  contracts.

Full tables for σ = 0.1, 0.3 and 0.6 are in `results/<scheme>/summary.csv` and in the notebook.
