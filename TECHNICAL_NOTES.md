# Technical notes

## 1. Exact arithmetic in the public island decoder

Each binary64 fault prior is read as an exact ratio. After common factors cancel,
every feasible history in an enumerated island has an integer weight. The decoder
sums the weights by logical class. The smallest class mask wins an exact tie.

Let *W* be the total class weight and *R* the sum over classes other than the winner.
The local risk is *R/W*. Summing the rival classes directly preserves positive mass
that could round to zero when the historical decoder subtracted two nearly equal
binary64 totals. The inclusive cutoff is the integer comparison `1000 * R <= W`
on every island. A shot that uses fallback is rejected.

The historical decoder has SHA-256 `cef3abedb0a6418860051dbb13f1777164d3ba243694f8114c5d874e7357a8b4`.
On the 397,920 hardware shots with a defined posterior, the integer calculation gave
zero discrepancies in logical prediction, zero-score status or acceptance.

## 2. Hardware comparator and dataset notes

Willow supplies correlated-matching predictions for the reinforcement-learning prior.
For Kunlun, a separate interpreter runs `ldpc==0.1.53` to reproduce BP+OSD-CS-7 on
the leakage-filtered records. The logical outcomes are reconstructed from the measurement
bits. The paired analysis uses the comparator prediction on each of those same rows.

| One-round Kunlun dataset | Reconstructed block failures | Count from the authors’ aggregate rate |
| --- | ---: | ---: |
| `[[18,4,4]]`, Z | 13,629 | 13,634 |
| `[[18,6,3]]`, X | 22,847 | 22,848 |

For one-round `[[18,4,4]]`, outward-rounded bounds on the joint syndrome and class masses
identify a unique maximum-likelihood class under the full product prior at each observed
syndrome. The island prediction differed from it on 443/41,173 accepted Z shots and
573/39,750 accepted X shots.

## 3. Conditional hypergeometric convolution and BB144 per-row timings

At 90% retention, each filter selects *m* shots per file that the other filter excludes.
Conditional on *t* failures among these *2m* shots, the Lee-only failure count has
a hypergeometric distribution under within-file exchangeability. Convolving the integer
weights across independent files gives the exact two-sided probabilities below, rounded
to three significant figures. The forced-gap scores on BB72 and BB144 are approximate.

| Dataset and predictor | Filter compared with Lee | Conditional *p* |
| --- | --- | ---: |
| Kunlun, BP+OSD-CS-7 | Full gap | 1.13 × 10⁻¹¹⁰⁴ |
| Willow, Google-RL | Full gap | 7.79 × 10⁻⁸⁹ |
| BB72, BP+LSD | Full gap | 7.99 × 10⁻¹¹ |
| BB144, BP+LSD | Full gap | 9.31 × 10⁻¹⁶ |
| BB144, Relay-BP | Full gap | 0.0726 |
| BB144, BP+LSD | Two-stage filter | 4.48 × 10⁻¹⁹ |
| BB144, Relay-BP | Two-stage filter | 0.00197 |

On BB144 the two-stage filter searches the least confident 888/4,440 rows under Lee’s
score. Both policies charge every row for Lee scoring and, when used, Relay-BP prediction.
They add the measured gap-search times for the 888 band rows or all 4,440 rows.
Dividing each total by 4,440 gives band and full times of 134.53 and 959.14 ms per
incoming shot for BP+LSD (7.13× speedup), and 148.17 and 972.72 ms for Relay-BP (6.56×).

## 4. Archived extracts and historical campaign sources

The [data manifest](data/manifest.json) records each extract’s fields and SHA-256,
along with the hashes of its source files. Large integers in the finite-model extracts
and binary64 priors in the hardware extract use hexadecimal representations.

The [campaign sources](src/full_campaigns/) preserve the original filenames and relative
paths referenced by historical checksums. Restoration recovers the original source
bytes, including indentation and line endings, and checks them against the archived hashes.
