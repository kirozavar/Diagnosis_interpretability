# Gemma 3 1B query-swap attribution

Run only after native free-generation behavior establishes eligible strata. Each
--allow is cohort:language:condition:family:shot. Input and weights are the
same pinned native BF16 inputs as the behavioral run. Choose one qualified shot
per stratum rather than selecting on mechanistic results. Balance directions
and report both, splitting even vs odd template frames. First run --preflight
to audit shape, exact paired notes, token alignment, unchanged prompt outside
the queried drug, and excluded unequal-length query pairs. The real run
requires --gate-done PATH.

The metric is the clean queried duration digit minus the competing digit, with
an explicit standalone space token appended for both prompts. This diagnostic
is conditional on a common formatting token; it is not the unrestricted
number-and-unit exact-match score. No target choice changes in the margin
between original and corrupted forwards. In the clean and switched-query
prompt we record each native attention head's actual mixed value immediately
before its slice of o_proj. At the switched endpoint, first-order attribution
is gradient times the clean-minus-switched activation. The driver reports
all 104 layers-by-head outputs at every aligned token and signed/absolute
discovery ranks by role. This is node attribution, not sender→Q/K/V edge
attribution. A zero causal prefix is expected because the input intervention
does not change the clinical note before the query; it does not exclude
upstream note-writing heads from the binding circuit.

Exact validation patches the donor activation into one receiver head at
specified role positions on held-out frames. In addition to comparing the
native unrestricted candidate logits at the same forced-space prefix, we
require exact self-to-self patch identity and no activation change before
the first query token difference. This localizes an effect on conditioned
digit evidence, not proof of standalone ownership computation. Identifying
a writer, matcher, or copier requires separate fixed-query key or targeted
edge intervention.
