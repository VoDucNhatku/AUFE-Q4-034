# AUFE rescue source register

Date: 2026-12-03. Search scope is bounded and cannot prove absence of overlapping work. Search snippets only discover sources; they do not support method or result claims.

| ID | Primary source | Reading depth / locator | Supported consequence and limit |
|---|---|---|---|
| S-01 | [UNIC, ICCV2023](https://arxiv.org/abs/2309.12042) | Astra read full10-page main paper including references; no supplement. Root inspected Sections3.2-4.1, Figure2 and Table1. | Outside-view EMA targets already exist, Eq6. Published full-dataset metrics are not automatically comparable with the historical349-image subset. |
| S-02 | [CAE v2, arXiv2211.09799v1](https://arxiv.org/pdf/2211.09799v1) | Astra full11 pages; root checked Figure1 and Sections2.2-2.3 in extracted primary text. | CLIP targets indexed by absolute spatial positions and visible/masked allocation already exist. Visible supervision can be strong in its pretraining setting; this does not predict cropping performance. |
| S-03 | [MILAN, arXiv2208.06049v3](https://arxiv.org/pdf/2208.06049) | Root method-selected skim, Sections2.1-2.4 and Eq1, PDF pages2-4. Full16-page source not read. | Reconstructing spatial CLIP targets from masked inputs is established. Do not claim the generic target principle as new. |
| S-04 | [Official CLIP ViT-L/14 preprocessing](https://huggingface.co/openai/clip-vit-large-patch14/raw/main/preprocessor_config.json) | Prior same-day direct configuration read, plus legacy producer/consumer inspection. | Default center-cropping does not cover an entire non-square scene; stretching its grid to full-scene coordinates is inconsistent. This is not a measurement of old cache contents. |
| S-05 | Legacy source at1705612 and UNIC submodule d7ffa61 | loss_rank; TeacherDataset; teacher preprocessing; AUFEHeads; SmoothedValue.global_avg_true | Exact source behavior is tested by the portable audit; future all-token heads are not validated by these old-head tests. |
| S-06 | [CPU audit output](evidence/legacy-mechanisms.json) | Executed2026-12-03, PyTorch2.12.0+cpu | Constructed counterexamples and source hashes; no GPU efficacy, significance or historical causality. |
| S-07 | Local Claude/Codex skill inventory | SHA256 comparison of all54 active skills and122 active/support files; no differences | Suite already installed. This verifies file identity, not automatic execution or scientific quality. |
| S-08 | [Official released UNIC README](https://github.com/liuxiaoyu1104/UNIC) | Direct README retrieval | Identifies official data/pretrained-model entry points. Availability of their binary contents was not verified. |

## Access and scope limits

The publisher page for CLIPCropping, DOI10.1016/j.jvcir.2024.104316, and the CVF AesCrop2025 workshop PDF were discovered, but direct opens failed in the root tool. They remain unverified overlap candidates, not evidence that their methods coincide with ours. A newer OpenReview CAE-related PDF returned403; do not conflate it with the fully read2022 v1. Aesthetic-Guided Outward Image Cropping was not newly read.

Data archive contents, exact split composition and missing old checkpoints remain unresolved. Owner rejection is user-supplied context, not a public source whose correspondence should be published.

## Research operation audit

Deep lane selected before delegation. Initial shared ceiling:12 queries,12 source opens,120000 retained external-source characters; one Astra worker; local allocation includes21 fully read primary-paper pages, selected source ranges and governing documents.

Consumed: root6 query strings and Astra2, total8. Primary attempts: root3 web opens (MILAN success,2 failures) plus official README; Astra2 PDF attempts (one403, one success), total6. No further external retrieval was made after character accounting.

Root's three web results contain37073+34469+26567=98109 returned text characters; Astra's successful primary PDF extraction adds47191. This is **at least145300**, excluding the README and search-output overhead from the worker. The initial120000 character ceiling was exceeded; counts were not reset or disguised as free local reading. Subsequent work reused saved evidence. Runtime token/cost totals are not exposed. Long/truncated console results do not count as full reading.

The initial skill-directory inventory also included service-managed synced/trash files. That irrelevant inventory was corrected to54 active suite directories plus shared resources; no trash/synced content was installed.

Final independent protocol review found three concrete clarifications, which the coordinator applied before publication: evaluation must fail on missing/invalid records rather than silently shrink its denominator; teacher lattice centers/interpolation/edge masks must be explicit; paired image-bootstrap draws must be shared across arms and seeds. The practical+2pp decision rule applies to mean paired seed differences, separately from positivity in each pair. These are design checks, not model-performance evidence.
