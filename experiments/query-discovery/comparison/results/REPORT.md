# Exact L10H3 → L11H2 digit-key route

Each note is held fixed across the two queries. Isolate the L11H2 answer-space query from either prompt while preserving all other inputs. Independently remove L10H3’s true drug-name value contributions at both digit sites, with no renormalization. Transplant exactly the resulting two L11H2 digit keys into an otherwise clean run. Each transplant affects that head’s K path only (after the shared grouped-query projection), so other heads’ keys and this head’s values are unchanged. The two exact interventions form a 2×2.

For the Q-only effect, take the signed change in the requested-minus-rival logit margin at the answer space, averaged over both reciprocal directions. The full query shift is that same signed quantity from swapping the whole query. It is not the clean mean target margin. The Q×K interaction is the Q-swap effect with original keys minus the Q-swap effect after the L10H3 owner-write contribution to those keys is removed.

| Group | Full query | L11H2 Q-only: clean digit keys | L11H2 Q-only: owner write removed from digit keys | Interaction | L11H2 digit score-gap shift: clean → cut |
|---|---:|---:|---:|---:|---:|
| EN / A | +1.052 | +0.811 | +0.265 | +0.546 | +1.802 → +0.601 |
| EN / C | +0.323 | +0.177 | -0.115 | +0.291 | +0.288 → -0.113 |
| BG / A | +0.805 | +0.661 | +0.218 | +0.443 | +0.929 → +0.350 |
| BG / C | +0.429 | +0.299 | +0.050 | +0.249 | +0.287 → +0.059 |

Archival forced-margin replay agreed to 0 logits across 256 prompts. Identity patches matched logits bit-for-bit. Scope audits verified that the two digit keys and the answer-space Q were the only changed tensors at the patched L11 attention receivers. All values are forced-next-digit logit contrasts or attention score contrasts, not unrestricted greedy-generation accuracy. Frame bootstrap intervals in audit.json are descriptive across the eight template frames, not across unrelated notes.
