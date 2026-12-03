# OV writes at the focal digit and L11H2 readback

The first duration digit is patched, in the same notes as the QK run. Each L10H3 weighted value contribution is computed with observed attention probabilities and the shared value projection, then projected through the H3 slice of the output matrix. The two name terms and other tokens together reconstruct the actual weighted value sum to <1e−6 max error. Passing the reconstructed sum through the graph reproduces the first L11H2 candidate key to <1e−5 max error; all interventions leave the second key exactly unchanged.

## Matched-amplitude writes

For each query from the same note, remove the measured two name terms and keep the rest of the weighted sum fixed. Then add back a single name's value at a common 0.10 attention equivalent. Recompute the real L10 post-attention RMSNorm, residual and MLP, and the L11 key pipeline. Read out score changes at the patched first digit with the untouched clean L11H2 query. Matrix rows = which name's value is written (owner/rival); columns = which name is queried (owner/rival). In A the rival is future-masked; its counterfactual insertion uses an unweighted mean of its subword values. In C both are visible, and the value within each name uses its observed within-span attention proportions.

| Language / condition | Write owner: query owner / rival | Write rival: query owner / rival | Mean diagonal advantage | Mean projected OV cosine |
|---|---:|---:|---:|---:|
| EN A | +0.209 / +0.003 | −0.071 / +0.223 | +0.250 | +0.471 |
| EN C | +0.212 / +0.020 | −0.110 / +0.184 | +0.243 | +0.473 |
| BG A | +0.236 / +0.110 | +0.044 / +0.214 | +0.148 | +0.426 |
| BG C | +0.252 / +0.103 | −0.029 / +0.194 | +0.186 | +0.598 |

The single-name writes still separate who is queried in C, and the receiver sees a useful matching advantage at equal write strength. The writer vectors are not orthogonal. Their overlap does not by itself establish help or harm; the recipient's key projection and query decide their effect.

## Real, observed-mass mixing

Each row makes the same write intervention in the original and the aligned name-swapped donor, then calculates the original clean recipient query's signed first-key change toward the correct assignment in the donor note. A positive first-key change is drug-assignment sensitivity, not a margin on the final token.

| Condition | English first key | Bulgarian first key |
|---|---:|---:|
| A clean | +0.513 | +0.253 |
| C clean | +0.041 | +0.011 |
| C drop closer rival's weighted value only | +0.250 | +0.145 |
| C drop true owner's weighted value only | −0.212 | −0.141 |
| C drop both name values | −0.001 | −0.005 |
| C keep only the two observed name terms | +0.052 | +0.012 |
| C additive prediction via two measured removals | +0.039 | +0.009 |

Dropping a value term here does **not** redistribute attention mass. Removing the rival restores roughly half of the A focal key effect (EN 49%, BG 58%); removing the owner produces a strong signal in the wrong direction. The two name terms alone approximate the C group mean despite making up only 44% (EN) / 36% (BG) of the average whole-head projected-output norm as a ratio. Relative to the clean per-arm signed first-key signal, the names-only prediction has r=.973 and MAE .026 EN; r=.882 and MAE .033 BG. The measured additivity approximation (keep non-name background) gives r=.997 and MAE .007 EN; r=.991 and MAE .005 BG. Thus the two weighted values explain most of this tested focal key effect, not the entire head output or the model’s full extraction behavior. The final RMS norms and the intervening MLP are not linear and were recomputed, not silently approximated by a new additive module.
