# Third-party material and attribution

## Models
The upstream pretrained model weights, tokenizers, and official processor assets are by Qwen:
- https://huggingface.co/Qwen/Qwen3.5-4B (revision recorded in README)
- https://huggingface.co/Qwen/Qwen3.5-0.8B
Both model repositories identify Apache-2.0 licensing. The project does not redistribute full model weights. The retained official processor asset license is under official_processor_assets/LICENSE.

## Source methodologies
- Plato's Key (Stanford Hazy Research): https://hazyresearch.stanford.edu/blog/2026-11-25-platos-key
- Weight-Space Programming paper: https://arxiv.org/html/2611.26841v2
- Official Weight-Space Programming study: https://github.com/y3nk0/weight-space-programming-study
- ROME/CounterFact dataset provenance: https://rome.baulab.info/

The source code in this repository is an independent experimental adaptation; inclusion of method references does not imply endorsement by original authors.

## Factual dataset
The selected factual records were derived from the public CounterFact dataset. See data/MANIFEST.json for URL, pinned content hash, and selection rules. Publication of the facts here does not grant rights to other material at those sources.

## Generic-text preservation
Small WikiText-2 excerpts are present in data/generic_fit.jsonl, data/generic_validation.jsonl, and data/sealed/generic_test.jsonl. They come from Salesforce/WikiText and underlying Wikipedia-contributor articles. Attribution: Stephen Merity, Caiming Xiong, James Bradbury, and Richard Socher, and contributing Wikipedia authors. Source: https://huggingface.co/datasets/Salesforce/wikitext ; paper: https://arxiv.org/abs/1609.07843 . The pinned source metadata references CC BY-SA 3.0 and GFDL while source prose references CC BY-SA 4.0; see data/generic_manifest.json. These passages retain their source terms, and the Apache-2.0 project code license does not override their licensing or attribution requirements.

## Licensing boundary
LICENSE covers the independently authored project code; third-party assets and datasets retain their original terms. Refer to the source pages before redistributing complete models or data derivatives.
