# Public v4 release notes

This directory captures the actual v4 experimental logic and the negative final result relative to published v3. Read RESULTS_V4.md first.

- Models: original Qwen3.5-4B teacher, original Qwen3.5-0.8B student, prior v3 student, and the newly compiled v4 variant.
- The experiment targeted 18 previously audited factual associations, not whole-model knowledge transfer.
- The entire v4 split is inspectable: developmental inputs, the separately frozen final question file, predictions, scoring, and individual regressions.
- Only compact candidate weight patches are included; original pretrained weights and multi-GB exports are excluded.
- Raw student activation captures in v4_capture.npz can be regenerated from the pinned official original weights.
- Script copies are identical to the run except absolute host workspace prefixes were replaced with /example/work/. Change these to your local paths before running.
- Public-copy text/JSON hashes differ from the local pre-redaction versions; binary NPZ files are unchanged. The candidates.json records exact original patch hashes, though its artifact path was sanitized.
- Existing v3 code and receipts were not modified. The v4 patch should not replace v3 based on these results.
- Third-party licensing and dataset attributions are recorded in parent THIRD_PARTY_NOTICES.md.
