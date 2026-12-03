# Translation-matched suffix robustness

24 English and 24 Bulgarian notes. Bare exact correct on both queries: 3/24 EN and 5/24 BG. Matched phrase cells: 4 at +6, 4 at +13, 4 at +20.
Bare second-digit margins: EN median -0.425, 19/24 below zero; BG median -0.015, 14/24 below zero.

Each suffix outcome is paired to the bare outcome for the same note. Main behavioral endpoint requires exact greedy amount and unit for both queries. Forced margin is a separate endpoint, measured on the second-duration query.

## Length-balanced effects

Each length gets one-third weight, and phrases get equal weight within length. The interval shown resamples matched phrases within length and full design frames within cohort, jointly across languages. It is descriptive for this synthetic phrase/frame sample, not a population-wide confidence claim.

| Endpoint | English (crossed 95% interval) | Bulgarian | BG − EN |
|---|---:|---:|---:|
| second_margin_shift | -0.077 [-0.146, -0.009] | +0.065 [+0.016, +0.111] | +0.142 [+0.064, +0.217] |
| both_exact_gain | -1.7% [-13.2%, +6.6%] | +20.8% [+7.6%, +34.7%] | +22.6% [+7.6%, +40.3%] |
| second_exact_gain | -1.7% [-13.2%, +6.6%] | +22.2% [+10.4%, +35.1%] | +24.0% [+10.1%, +40.6%] |
| second_qk_shift | +0.055 [+0.005, +0.108] | +0.024 [-0.020, +0.066] | -0.031 [-0.082, +0.024] |

## Effects at each length

| Shift | Language | Mean second margin (positive/negative/zero phrase counts) | Net both-query exact gain (positive/negative/zero) |
|---:|---|---:|---:|
| 6 | en | -0.131 (0 / 4 / 0) | -1.0% (0 / 1 / 3) |
| 6 | bg | +0.017 (3 / 1 / 0) | +9.4% (4 / 0 / 0) |
| 6 | bg_minus_en | +0.149 (–) | +10.4% (–) |
| 13 | en | -0.087 (0 / 4 / 0) | -3.1% (1 / 3 / 0) |
| 13 | bg | +0.081 (3 / 1 / 0) | +26.0% (4 / 0 / 0) |
| 13 | bg_minus_en | +0.168 (–) | +29.2% (–) |
| 20 | en | -0.013 (2 / 2 / 0) | -1.0% (0 / 1 / 3) |
| 20 | bg | +0.097 (4 / 0 / 0) | +27.1% (4 / 0 / 0) |
| 20 | bg_minus_en | +0.109 (–) | +28.1% (–) |

## Secondary topic check (length-balanced)

Clinical and neutral are separately averaged across the three displacements. Each topic has only a few wordings; this is descriptive.

| Topic | EN second margin | BG second margin | EN exact gain | BG exact gain |
|---|---:|---:|---:|---:|
| clinical | -0.086 | +0.099 | -2.8% | +26.4% |
| neutral | -0.067 | +0.031 | -0.7% | +15.3% |

## Secondary cohort check (length-balanced)

| Cohort | EN second margin | BG second margin | EN exact gain | BG exact gain |
|---|---:|---:|---:|---:|
| fresh | +0.015 | +0.084 | +0.0% | +21.9% |
| original | -0.123 | +0.055 | -2.6% | +20.3% |

## Each translation pair

| Shift | Phrase ID | EN margin | BG margin | EN exact gain / loss | BG exact gain / loss |
|---:|---|---:|---:|---:|---:|
| 6 | c06_breath | -0.133 | +0.002 | 1 / 1 | 2 / 0 |
| 6 | c06_cough | -0.132 | +0.021 | 1 / 1 | 3 / 0 |
| 6 | n06_copy | -0.136 | -0.034 | 0 / 1 | 1 / 0 |
| 6 | n06_folder | -0.125 | +0.080 | 1 / 1 | 4 / 1 |
| 13 | c13_breath | -0.181 | +0.153 | 0 / 2 | 8 / 1 |
| 13 | c13_pulse | -0.029 | +0.165 | 0 / 1 | 11 / 0 |
| 13 | n13_copy | -0.134 | -0.027 | 0 / 1 | 3 / 0 |
| 13 | n13_entry | -0.003 | +0.035 | 1 / 0 | 4 / 0 |
| 20 | c20_conscious | -0.049 | +0.186 | 1 / 2 | 11 / 0 |
| 20 | c20_pulse | +0.006 | +0.067 | 1 / 1 | 4 / 0 |
| 20 | n20_archive | +0.029 | +0.077 | 1 / 1 | 6 / 1 |
| 20 | n20_folder | -0.036 | +0.056 | 1 / 1 | 7 / 1 |

## Direction and leave-one-wording-out

The two signs line up as BG positive and EN negative for 8/12 phrase pairs on margin, and 5/12 on both-query exact behavior.

| Language / contrast | Leave-one-phrase-out second-margin range | Leave-one-phrase-out exact range |
|---|---:|---:|
| en | -0.086 to -0.066 | -2.5% to -1.2% |
| bg | +0.055 to +0.077 | +18.6% to +22.3% |
| bg_minus_en | +0.124 to +0.156 | +20.1% to +24.4% |

Phrase-only and frame-only interval columns are supplied separately in bootstrap.csv. A matched translation controls broad intended meaning and token count, not word choice, absolute prompt geometry, token identities, or base-model language competence. No model was run by this analysis script.
