# Technical corrections

- T-01 (2026-12-03): Cached teacher maps were assumed to follow image augmentation -> the exact wrapper attaches them after the flip without transforming their coordinates. Evidence: CPU audit.
- T-02 (2026-12-03): Equal grid sizes were treated as spatial correspondence -> field of view and source-to-teacher mapping must also agree.
- T-04 (2026-12-03): Lack of an explicit uncertainty label was read as no composition gradient -> the live gate/fusion path supplies a gradient; actual harmful competition remains unmeasured.
- T-05 (2026-12-03): Diverging acceptance and best-crop IoU was treated as proof of threshold gaming -> these metrics use different target sets; the constructed counterexample disproves necessity.
- T-06 (2026-12-03): Legacy denominator349 was implicitly reusable for development subsets -> use actual evaluated counts in the new evaluator; preserve legacy source and historical values.
- T-07 (2026-12-03): A zero auxiliary-head task gradient at initialization would imply a disconnected control -> identity fusion has a zero auxiliary block; inspect optimizer-step behavior before declaring a permanent disconnect.
- Proposal revision (2026-12-03, full method read plus design inference): U/A/G/L and U/A/S/G -> U/A/V/O. CAE v2 makes visible-only transfer a concrete competing explanation. This revises the experiment proposal, not a measured efficacy claim.
- Venue wording (2026-12-03): The historical README's "IEEE Q4 conference" label -> journal quartiles do not classify conference papers.
- Submission status (2026-12-03): Historical "never submitted" text -> owner reports FISAT rejection. No public reviewer correspondence is included.
