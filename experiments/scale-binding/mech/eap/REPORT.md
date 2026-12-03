# Gemma 3 1B clause-based query-swap discovery

The unrestricted gate qualified zero-shot original clause C in both languages (10/16 notes with both queries correct in each). For mechanistic discovery we switched the requested medication but left the clinical note, duration values and formatting fixed. We scored the margin of the originally requested digit over the alternate digit after a forced standalone space. This is a diagnostic conditional margin, not the unrestricted generation score. All 64 reciprocal arms were token-aligned, with no exclusions. Each language used 16 discovery arms from even frames and 16 held-out arms from odd frames. All 104 head outputs at every aligned position were screened.

| Language | Role | Top discovery head | Discovery signed EAP | Held-out signed EAP | Exact held-out mean shift | Up / down digit crosses |
|---|---|---|---:|---:|---:|---:|
| BG | Query name | L11H1 | +0.560 | +0.464 | +0.828 | 5 / 0 |
| BG | Post-query | L14H3 | +0.220 | +0.140 | +0.156 | 1 / 0 |
| BG | Answer cue | L17H2 | +1.822 | +0.929 | +0.875 | 5 / 0 |
| EN | Query name | L9H1 | +0.368 | +0.107 | +0.281 | 4 / 6 |
| EN | Post-query | L13H2 | +0.198 | +0.054 | +0.055 | 1 / 0 |
| EN | Answer cue | L17H2 | +1.354 | +0.243 | +0.188 | 2 / 6 |

L17H2 was the strongest discovery answer head in both languages. Its held-out mean first-order effect was about 58% of the mean total query-swap effect in each language, but it was not the largest EN answer head on the held-out frames (L14H1 +0.361). The finite L17H2 patch restored 0/8 both-query digit pairs in each language. The original clean paired digit baseline on those same frames was 5/8 BG and 3/8 EN; the switched baseline was 0/8 BG and 3/8 EN. Strong direction-averaged attribution and some finite individual rescues are not equivalent to recovering the paired clause-binding behavior.

Other answer-cue candidates recurring in both languages: L16H3 (+0.862/+0.491 BG and +0.627/+0.138 EN, discovery/held-out) and L14H1 (+0.557/+0.372 BG and +0.806/+0.361 EN). Both L11H1 and L9H1 had positive held-out effects at the queried name in both languages. These nodes are candidates for role-specific interventions, not a complete directed circuit.

Identical-prefix native KV caching was used for the diagnostic. Output-write deltas were zero before the change, as expected by causality. Native uncached candidate margin check discrepancy was no more than 0.125 (BF16). Exact self patches and exact-vs-attribution unpatched replay were identical. Negative mean-signed or high absolute effects are separately retained in ranks.csv, rather than mixed into the positive rescue shortlist.

## What the shortlisted heads read at the answer cue

In a held-out source-weight decomposition, L17H2's digit sources account for +0.931 of +0.932 projected units in BG and +0.223 of +0.227 in EN; this is weight redistribution over unchanged digit values. L16H3 has a different profile. In BG the query-name value term is +0.187, query-name weight term −0.012, and post-query combined term +0.116. In EN the query-name value term is only +0.029 and is offset by −0.040 from the weights; post-query contributes +0.047. L14H1 is dominated by changing attention allocation among other note tokens (+0.251 BG, +0.248 EN), not query-name values.

These terms use the symmetric product identity for the change in weighted value, projected through the corrupted endpoint gradient. They describe realized source contributions without ablating a source. The eager source replay versus SDPA candidate margins differ by at most 0.125 BF16 units; eager head mixtures reconstruct to 0.0152 max per component and the symmetric product arithmetic to 2.98e−8.
