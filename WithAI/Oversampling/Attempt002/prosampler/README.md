# prosampler (Perfect Reconstruction OverSampler)

Python library for the design of FIR up/down-sampling filter pairs for **perfect-reconstruction oversampling**. To understand the purpose, consider the following signal processing pipeline:

```
input -> zero-stuff by L -> filter by u -> nonlinear processing -> filter by d -> keep every L-th sample -> output
```

If we remove the nonlinear processing from this pipeline (i.e. replace it by the identity function), we would ideally like the output to be exactly equal to the input. The oversampling itself, i.e. the upsampling with subsequent downsampling including the anti-imaging and anti-aliasing filters `u` and `d`, should ideally be completely transparent. What we can practically achieve is that the output will be equal to the input up to floating point roundoff errors and a latency. This result is achieved iff the convolution product of the two filter kernels `h = u * d` is a Nyquist(L) filter: `h[L*latency + L*k] = delta[k]`. In words: The middle sample of `h` is 1 and the samples that are integer multiples of `L` away from the middle are 0. In a real setup, the processing could be a waveshaper, for example.

## Status

Early development (`0.1.0.dev0`); everything below is implemented and tested.

| Area | API |
|---|---|
| specification | `Spec`, `passband_from_hz` |
| two-kernel design | `design_pair` (spec- or length-driven, own `u` allowed), `design_partner` (null-space / KKT, grid / energy objective) |
| matched kernel `u = d = g` | `design_matched` (from scratch, multi-start; `L = 2` not recommended) |
| experimental | `optimise_joint`, `rebalance`, `tie` |
| analysis | `FilterPair.metrics()`, `compare()`, `prosampler.plots` (matplotlib optional) |
| checks | `nyquist_error`, `verify_roundtrip`, `reference_roundtrip` |

Important: a windowed-sinc `u` is itself (nearly) Nyquist(L), so `d = delta` is an exact partner. Exactness of the
roundtrip says nothing about filter quality; check `FilterPair.metrics()` / `info["meets_spec"]`.

Documentation: [usage guide](docs/usage.md), [theory and design notes](docs/theory.md).
Demo: [`demos/design_and_plot.py`](demos/design_and_plot.py) designs a pair from a few parameters (in Hz) and plots impulse,
step and magnitude responses; see [demos/README.md](demos/README.md).

Note: with a nonlinearity between the filters, a matched kernel changes the signal level at the nonlinearity
(`FilterPair.shaper_level`, `1/sqrt(L)`); compensate with `reference_roundtrip(..., compensate_levels=True)` or scalar
gains around the waveshaper (usage guide, section 3).

```python
import prosampler as ps
fp = ps.design_pair(L=4, passband=0.85, atten_db=60)
fp.verify()
print(ps.compare({"pair": fp, "matched": ps.design_matched(4, 0.85, 60)}))
```

## Conventions

* Filters run at the high rate (`L` times the base rate).
* Design specs are given as fractions of the original Nyquist frequency: `passband` (0.9 -> 19.8 kHz at 44.1 kHz) and the
  derived `stopband = 2 - passband`, the mirror image around the original Nyquist frequency (forced by the Nyquist
  condition). `passband_from_hz` converts from Hz.
* Numerical code (`freqz`, `band_energy_matrix`, frequency grids) uses rad per high-rate sample. The same edges in that
  unit are `Spec.passband_rad` and `Spec.stopband_rad`.
* `u` has DC gain `L`, `d` has DC gain 1.

## Install and test

```
pip install -e .[dev]
pytest
```
