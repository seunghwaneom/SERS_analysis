# Band descriptor v2 characterization - addendum 1

This post-registration clarification accompanies the
[frozen 2026-10-13 characterization pre-registration](band-descriptor-v2-characterization.md).
It follows sections 5.1-5.3 of the supplied ChatGPT Pro review attributed to
2026-10-14. The pre-registration, registered Stage 1 and Stage 2 outputs, and
their operator scripts remain unchanged. No descriptor, scientific threshold,
acceptance criterion, or 4AB value is changed by this addendum.

## Stage 2 preprocessing range

Stage 2 is a **context-only raw synthetic pipeline**. Its synthetic raw records
contain only the selected-region context range: selected-region bounds expanded
by the frozen baseline context pad. The registered script runs the same staged
preprocessing functions, but despike and endpoint leveling operate on the range
actually present in those synthetic raw records, before context arPLS.

The source background was obtained from the real record through the declared
full-acquisition-range preprocessing and context baseline calculation. That
does not make the synthetic input full-acquisition-range data. Calling the
same functions establishes the processing path, not equality of the input
range with a real measurement. The registered Stage 2 results therefore do
not characterize the effect of despiking and endpoint leveling across a
synthetic full acquisition range.

For the primary `C(W_full, B_none)`, "arPLS only" means after the declared
preprocessing (despike, endpoint leveling, context arPLS); no additional
endpoint subtraction at the descriptor stage. It does not mean that arPLS was
the only operation applied to raw intensities.

## Registered RMSE reference and units

The registered Stage 2 summary used the imposed translation slope for every
descriptor, including area `A`: 1.5 cm-1/V in the translation scenario and zero
in the other scenarios. The same calculation was applied to OLS and WLS.

For `A`, the descriptor slope has native processed-intensity times cm-1/V
units. Comparing it with a translation slope in cm-1/V is a
**dimensionally invalid reference**, even when the numerical reference is
zero. The registered area RMSE must not be interpreted as an area estimation
error or as evidence of descriptor accuracy.

For position descriptors, disagreement with the imposed translation slope
describes their response relative to that imposed motion. In shape-change
scenarios, RMSE against zero is not automatically estimation error for the
descriptor's own noise-free value. Descriptor-matched references must preserve
the same definition, support, and regression method.

The separate correction report is located at
[`.omc/state/band-v2-20261013/stage2-correction`](../../.omc/state/band-v2-20261013/stage2-correction).
It separates `imposed_translation_slope`,
`clean_native_descriptor_slope`, and
`noise_free_pipeline_descriptor_slope`, rather than replacing the registered
outputs. Corrections and additional characterization remain descriptive; they
do not validate a vibrational-frequency shift, a mechanism, or total
uncertainty.

The reconstructed mask rule and strict descriptor-support policy are documented
in [the v2 protocol's mask section](band-descriptor-v2.md#mask-policy-and-descriptor-support).
The historical parent plan has no explicit serialized mask-policy field; a
new binding sidecar records the reconstruction without modifying that plan.
