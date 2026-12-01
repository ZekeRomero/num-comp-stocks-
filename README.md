# Root finders for Black-Scholes implied volatility

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/ZekeRomero/num-comp-stocks-/blob/main/reproduce.ipynb)

**Key takeaway: textbook Newton fails on a quarter of our test options, always where the
price barely reacts to volatility. Our Newton/bisection hybrid solves every one of them
and costs about as little as Newton.**

![Headline figure](results/figures/headline.png)

## What we did

An option's price depends on the stock's volatility σ. Traders see a price and need the σ
behind it (the *implied volatility*), but the Black-Scholes formula can't be solved for σ,
so a root finder has to guess and improve. We priced 2,706 test options with a known σ
and asked six root finders to recover it: SciPy's bisection, Newton, Brent and Ridders, our
Newton/bisection hybrid, and Let's Be Rational (the industry method, via py_vollib). A
method passes an option if its answer is within 1e-6 of the true σ. Options whose float64
price no longer carries any volatility information are not scored, since no method can
solve them.

## Results

| method | solved, OTM options | median evaluations | solved, calls at every strike | median evaluations |
|---|---|---|---|---|
| bisection | 100.0% | 45 | 96.8% | 45 |
| Brent | 100.0% | 21 | 96.7% | 19 |
| Ridders | 100.0% | 22 | 96.7% | 20 |
| Let's Be Rational | 100.0% | n/a | 96.9% | n/a |
| Newton | **74.8%** | 9 | **78.4%** | 7 |
| **our hybrid** | **100.0%** | **11** | **96.9%** | **8** |

All three true volatilities (0.1, 0.3, 0.6) are pooled: 1,207 scored OTM options and 997 calls.
"OTM" means the out-of-the-money option at each strike (a put below the forward price, a call above).

**Why Newton fails.** Newton jumps to where the slope of price against σ (*vega*) says the
answer is. Far from the strike or near expiry the price is almost flat in σ, so it divides
by an almost-zero slope, jumps somewhere useless and never recovers. In the figure, every
Newton failure on the OTM options has vega below 1e-4.

**Why the hybrid works.** It keeps an interval that must contain the answer. It takes the
Newton step when that step stays inside and makes enough progress, and bisects otherwise
(the `rtsafe` rule from Numerical Recipes). So it is as fast as Newton where Newton works
and as safe as bisection where it doesn't.

**Why every method misses about 3% of the calls.** A deep in-the-money call's price is
computed by subtracting two nearly equal numbers, which loses about 6 of float64's 16
digits. The volatility information is gone before any root finder starts. Using the OTM
option at each strike avoids this.

**The prices are right.** Our pricer agrees with QuantLib to 1e-13 on all 2,706 options.

### Does QuantLib get it right?

We ran QuantLib's three implied-volatility functions on the same options, once with
defaults and once with `accuracy = 1e-12` (the tolerance our own methods use).

![QuantLib outcome map](results/figures/quantlib.png)

| QuantLib function (OTM options) | solved, defaults | solved, accuracy 1e-12 | failures on options worth at least 1e-8 |
|---|---|---|---|
| `VanillaOption.impliedVolatility` | 23.7% | 67.2% | 0 |
| `blackFormulaImpliedStdDev` | 62.8% | 74.3% | 0 |
| `blackFormulaImpliedStdDevLiRS` | 57.3% | 60.5% | 25 (errors raised) |

- **On options a trader would actually quote, QuantLib is right.** At accuracy 1e-12, every
  failure except LiRS's is on an option worth less than 1e-8 (outside the dashed line). That's
  the same corner where Newton breaks.
- **The defaults are loose.** `VanillaOption.impliedVolatility` stops at accuracy 1e-4, so
  its answers are off by up to about 2.5e-5. That's fine for trading but fails a 1e-6 test.
- **In the cheap corner QuantLib returns wrong answers without warning,** even though our
  hybrid and Let's Be Rational solve those options. `blackFormulaImpliedStdDev` returns σ = 0
  for any price below about 7e-29. `VanillaOption.impliedVolatility` lands on the wrong σ
  because its pricing engine has about 1e-15 of rounding noise there, and its prices even go
  negative. LiRS raises "max iterations exceeded" on options worth up to 4e-6 when asked for
  1e-12 accuracy.
- **Why:** these functions measure error in absolute price. When vega is tiny, a tiny price
  error is a huge σ error.

[`quantlib_repro.py`](quantlib_repro.py) reproduces three of these cases using QuantLib only.

## How to run it

Click the Colab badge, or run `jupyter notebook reproduce.ipynb` locally. The notebook reruns
everything in under a minute. From the command line:

```
pip install -r requirements.txt
python check_quantlib.py   # our pricer vs QuantLib
python run_benchmark.py    # every method on every option
python headline.py         # the headline figure
python quantlib_study.py   # QuantLib's solvers on the same options
python quantlib_repro.py   # three QuantLib failures, QuantLib only
```

## Files

| File | What it does |
|---|---|
| `bs.py` | Black-Scholes price and vega |
| `grid.py` | The 2,706 test options, tagged by how much volatility information their price carries |
| `methods.py` | The six root finders, including our hybrid `newton_bisect` |
| `run_benchmark.py` | Runs every method on every option and grades it; writes `results/otm/` and `results/call/` |
| `check_quantlib.py` | Checks our prices and vegas against QuantLib |
| `headline.py` | Draws `results/figures/headline.png` |
| `quantlib_study.py` | Runs QuantLib's solvers; writes `results/quantlib/` and `results/figures/quantlib.png` |
| `quantlib_repro.py` | Three QuantLib failures in a standalone script |
| `reproduce.ipynb` | Runs all of the above and explains each result |

Each `results/*/summary.csv` has the numbers per method and σ. The per-option `results.csv`
files are regenerated by the scripts and not committed.

Settings: stock price 100, interest rate 3%, no dividends; true σ 0.1, 0.3 and 0.6; 11
expiries from 1 to 730 days; 41 strikes with ln(K/F) from -1 to 1; search interval [1e-4, 5];
Newton and the hybrid start at σ = 0.5; tolerance 1e-12; at most 100 iterations.
