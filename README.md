# Root finders for Black-Scholes implied volatility

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/ZekeRomero/num-comp-stocks-/blob/main/reproduce.ipynb)

**key Takeaway: textbook Newton fails on a quarter of our test options, always where the
price barely reacts to volatility. Our Newton/bisection hybrid solves every one of them
and costs about as little as Newton.**

![Headline figure](results/figures/headline.png)

## What we are doing and why

An option's price depends on how much the market expects the stock to move, its
volatility σ. Traders run this backwards: they see a price and need the σ that
produces it (the *implied volatility*). The Black-Scholes formula can't be rearranged
for σ, so a root finder has to guess σ and improve the guess step by step. We built
2,706 test options whose true σ we already know, priced them, and asked six root
finders to recover σ: SciPy's bisection, Newton, Brent and Ridders, our own
Newton/bisection hybrid, and Jäckel's "Let's Be Rational" (the method used in
industry, via py_vollib). Every method sees the same options and is graded by the same
rule: it passes if its answer is within 1e-6 of the true σ. We count how often each
method passes and how many price evaluations it needs. The results show that Newton,
the fastest textbook method, is the only one that fails on options that can be solved,
that a simple safeguard (our hybrid) fixes all of those failures while staying nearly
as cheap, and that the few cases every method misses are limits of floating-point
precision, not of the root finders.

## Results

| method | solved, OTM options | median evaluations | solved, calls at every strike | median evaluations |
|---|---|---|---|---|
| bisection | 100.0% | 45 | 96.8% | 45 |
| Brent | 100.0% | 21 | 96.7% | 19 |
| Ridders | 100.0% | 22 | 96.7% | 20 |
| Let's Be Rational | 100.0% | n/a | 96.9% | n/a |
| Newton | **74.8%** | 9 | **78.4%** | 7 |
| **our hybrid** | **100.0%** | **11** | **96.9%** | **8** |

All three true volatilities (0.1, 0.3, 0.6) pooled. "Solved" is out of every option
whose price still carries volatility information in float64 (1,207 OTM, 997 calls).
py_vollib does not report how many evaluations Let's Be Rational uses, so it is left
out of the cost comparison.

**Why Newton fails.** Newton looks at how steeply the price changes with volatility at
the current guess (that slope is called *vega*), then jumps to where that slope says
the answer is. For options with a strike far from the stock price, or close to expiry,
the price barely changes when volatility changes, so the slope is almost flat. Dividing
by an almost-zero slope gives a huge jump, and Newton lands somewhere useless and never
recovers. The right panel of the figure is the evidence: on the OTM options, every Newton failure is on an
option whose vega is below 1e-4, and for vega below 1e-6 Newton solves only 44%.

**Why the hybrid works.** It keeps an interval that is known to contain the answer.
Each step it tries a Newton jump, and if the jump leaves the interval or doesn't make
enough progress, it bisects the interval instead (the `rtsafe` rule from Numerical
Recipes). So it is as fast as Newton where Newton works, and as safe as bisection where
Newton doesn't.

**Why every method misses about 3% of the calls.** Pricing a deep in-the-money call
means subtracting two nearly equal numbers, which throws away about 6 of the 16
digits a computer keeps. The volatility information is gone before any root finder
starts, so all of them, Let's Be Rational included, miss nearly the same options. Pricing the
out-of-the-money option at each strike instead (a put below the stock price, a call
above) avoids the subtraction, and every safe method then solves 100%.

**The prices are right.** Our pricer agrees with QuantLib to 1e-13 on all 2,706
options, so any error is the root finder's.

Per-σ tables are in `results/<scheme>/summary.csv`, and heatmaps of error and cost over
strike × expiry for every method are in `results/figures/`.

## How to run it

**Easiest:** click the Colab badge at the top. The notebook
[`reproduce.ipynb`](reproduce.ipynb) clones the repo, installs what Colab lacks, and
reruns everything in under a minute. Locally: `jupyter notebook reproduce.ipynb`.

**From the command line**, in this order:

```
pip install -r requirements.txt
python check_quantlib.py               # 1. our pricer vs QuantLib
python run_benchmark.py --scheme otm   # 2. every method on every OTM option
python run_benchmark.py --scheme call  #    and on calls at every strike
python headline.py                     # 3. the headline figure
python plots.py                        # 4. per-method heatmaps
```

How the pipeline fits together:

1. `grid.py` builds the test options: true σ in {0.1, 0.3, 0.6}, 11 expiries from 1 to
   730 days, and 41 strikes from far below to far above the forward price, priced with
   `bs.py`. Each option is tagged `no_info` (float64 price has no volatility
   information left, so nobody can solve it; left out of the scores), `ill_posed`
   (rounding the price alone moves σ by more than 1e-8) or `well_posed`.
2. `run_benchmark.py` hands every option to every method in `methods.py` and records the
   answer, the error, the number of price evaluations and whether the method failed.
3. `headline.py` and `plots.py` turn those records into figures.

Settings, easy to change at the top of each file: stock price 100, interest rate 3%, no
dividends; search interval [1e-4, 5] for the bracketing methods; Newton and the hybrid
start at σ = 0.5; tolerance 1e-12 on σ, at most 100 iterations; pass mark 1e-6.

## Files

| File | What it holds | Why it is there |
|---|---|---|
| `bs.py` | Black-Scholes price, vega and intrinsic value | The function every root finder inverts. |
| `grid.py` | The 2,706 test options and their posedness tags | Fixes the true σ, so errors can be measured exactly, and separates method failures from impossible problems. |
| `methods.py` | The six root finders, including our hybrid `newton_bisect`, each wrapped to count price evaluations | Gives every method the same target and the same counter, so the comparison is fair. |
| `run_benchmark.py` | Runs every method on every option, grades each result, writes `results/<scheme>/results.csv` and `summary.csv` | The benchmark itself. |
| `check_quantlib.py` | Compares our prices and vegas with QuantLib on every option | Shows the targets are correct. |
| `headline.py` | The headline figure: reliability vs cost, and Newton's success by vega | The one picture that tells the story. |
| `plots.py` | Error and evaluation-count heatmaps per method | Shows where in strike × expiry each method struggles. |
| `reproduce.ipynb` | Runs everything above and explains each result | One-click reproduction, also in Colab. |
| `requirements.txt` | Pinned package versions | Reproducible installs. |
| `results/<scheme>/summary.csv` | Per method and σ: pass rate, failure counts, median evaluations, max error | Full numbers behind the table above. |
| `results/figures/` | `headline.png` and 12 heatmaps (error and cost × 2 schemes × 3 σ) | Figures for the write-up. |

The per-option `results.csv` files and `quantlib_check.csv` are not tracked; the
scripts regenerate them in a few seconds.
