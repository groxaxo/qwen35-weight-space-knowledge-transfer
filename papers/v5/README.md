# V5 research paper

**Sparse Final-Layer Refinement for Bilingual Factual Recall: An Audited Qwen3.5-0.8B Case Study**

Facundo Vladimir Jagodnik · Independent Researcher · Auckland, New Zealand  
Research preprint, version 1.0 · 4 December 2026

## Read and inspect

- [Complete paper PDF](v5_paper.pdf)
- [arXiv source ZIP](v5_arxiv_source.zip)
- [Source-package hashes](SOURCE_PACKAGE_MANIFEST.json)
- [Main LaTeX source](main.tex) and [references](references.bib)
- [Experiment evidence, statistical audit and reproduction instructions](../../experiments/v5/README.md)
- [Submission metadata](submission_metadata.json) and [arXiv submission status](ARXIV_SUBMISSION.md)

The paper reports one V5 experiment and a retrospective CPU audit. The selected sparse patch scores 53/54 on new phrasings of 18 selected associations, compared with 8/54 for the original student. It preserves all 14 originally correct responses among 30 controls and gains one, while the small inherited language probe's perplexity increases by 1.47%. These claims are limited to the recorded cohort and protocol. The paper includes raw-output analysis, preservation tradeoffs, historical test reuse, explicit Spanish supervision, and the absence of matched ablations or fresh-process GPU replay. See the [complete experiment package](../../experiments/v5/README.md) for the source records.

**Publication status:** prepared for arXiv submission; sign-in required and not yet submitted. No arXiv identifier, DOI, journal acceptance, conference acceptance, or peer-review status is claimed. The confirmed author name and affiliation do not imply that final manuscript approval, an arXiv account session, or submission completion has been recorded. The current handoff state is maintained in [ARXIV_SUBMISSION.md](ARXIV_SUBMISSION.md).

## Build the paper

From the repository root:

```bash
sh papers/v5/build_paper.sh
python papers/v5/package_arxiv.py
python papers/v5/package_arxiv.py --check
```

The build script prefers Tectonic and retains its logs and bibliography intermediates. If Tectonic is unavailable, it uses PDFLaTeX, BibTeX, and two final PDFLaTeX passes. Install one of those TeX toolchains first. The script copies the completed `main.pdf` to `v5_paper.pdf`. Tectonic may need to retrieve standard TeX resources on its first run; the paper does not require model inference or dataset downloads to compile.

Run the source packager after the final manuscript build. It uses only the Python standard library and includes exactly twelve files: the main manuscript and four section files, the BibTeX source and compiled bibliography, three PDF figures, and two table fragments. The ZIP has fixed ordering, timestamps and permissions, and uses stored members so its bytes are deterministic for the same inputs. Its external manifest records every member hash and the archive hash. Generated paper PDFs, PNG previews, code, experimental data and logs are excluded.

`--check` verifies the existing ZIP and manifest without writing. The packager also checks that referenced figures/sections and cited bibliography entries are present and that the plain-text title and abstract still match `submission_metadata.json`. It does not compile, upload, choose a license, or establish arXiv acceptance. The arXiv-generated PDF must still be inspected during submission.

## Citation and rights

The repository's [CITATION.cff](../../CITATION.cff) identifies the human author and preferred research-preprint citation. It contains no invented identifier. Cite the version and repository URL until an actual public archive record is available.

No new paper license is granted by these packaging files. The existing repository code license and the distinct terms of models and third-party datasets remain applicable to those materials. A proposed arXiv nonexclusive distribution license is documented for the author's consideration, with the selection still unset. The source ZIP contains the manuscript's original analysis and figures, not the raw WikiText corpus or model weights. See [third-party attribution](../../experiments/v5/analysis/THIRD_PARTY_NOTES.md) and the manuscript's AI-assistance disclosure.
