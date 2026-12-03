# Third-party data provenance and notices for the V5 release

Reviewed 4 December 2026. This note records the notices actually found in the repository and upstream primary sources. It does not replace upstream licenses or assert a new license over third-party material.

## Ready-to-use V5 README notice

### Data attribution and third-party terms

The V5 factual cohort is derived from the `target_true` associations in **CounterFact**, released with Kevin Meng, David Bau, Alex Andonian and Yonatan Belinkov, *Locating and Editing Factual Associations in GPT* (NeurIPS 2022). The source is [the authors' official dataset](https://rome.baulab.info/data/dsets/counterfact.json); its original SHA-256 is `d017056125178a13728594e66a801357a8db9ed7973a7425554bb4271de9fc6f`. The selected labels were checked against the sources recorded in `runs/fact_audit.json`. Record IDs, original source metadata, aliases and historical exclusions are retained. V5 uses true/reference associations, rather than CounterFact's counterfactual replacement labels.

The [upstream ROME software repository](https://github.com/kmeng01/rome/blob/main/LICENSE) carries an MIT license, copyright Kevin Meng 2022. A separate license notice for the independently hosted CounterFact JSON was not identified in the inspected official download index or this experiment's factual-data manifest. The ROME software license is not represented here as a blanket license over every possible third-party text field. Structured data obtained from Wikidata is governed by [Wikidata's CC0 policy](https://www.wikidata.org/wiki/Wikidata:Copyright); that policy does not relicense prose on external websites linked from a record. Retain original provenance and notices when reusing dataset components.

The 64 raw-text training anchors, and the inherited validation/test language probes, contain **WikiText-2** excerpts collected from Wikipedia. Credit the dataset authors **Stephen Merity, Caiming Xiong, James Bradbury and Richard Socher**, and the **Wikipedia contributors** who wrote the source articles. The dataset is `Salesforce/wikitext`, configuration `wikitext-2-raw-v1`, pinned revision `b08601e04326c79dfdd32d625aee71d232d685c3`. The [pinned dataset card](https://huggingface.co/datasets/Salesforce/wikitext/raw/b08601e04326c79dfdd32d625aee71d232d685c3/README.md) lists **CC BY-SA 3.0 and GFDL** in its metadata, while its prose says **CC BY-SA 4.0**. The release preserves that upstream discrepancy and all corresponding notices: [CC BY-SA 3.0](https://creativecommons.org/licenses/by-sa/3.0/), [GFDL 1.3](https://www.gnu.org/licenses/fdl-1.3.html), and [CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/).

The fitting/probe builders selected paragraphs and stripped leading/trailing whitespace. The V5 copy of its 64 raw anchor strings is unchanged from `data/generic_fit.jsonl`. Their article titles, Wikipedia lookup links, source rows and text hashes are retained in the attribution sidecar; the inherited probes retain those fields in their original JSONL files. Keep the attribution, license references, and indication of transformations with redistributed excerpts. Third-party text retains its applicable upstream terms, including attribution/share-alike conditions; the project's Apache-2.0 license does not change those terms. Neither the dataset authors nor the source institutions are claimed to endorse this experiment.

## File-level packaging guidance

- Keep `data/generic_manifest.json` and `data/generic_fit_manifest.json` alongside or explicitly linked from the V5 release.
- Include the supplied `v5_wikitext_attribution.json` as an attribution sidecar for `training.json.raw_anchors`. It restores article-level provenance omitted by the V5 builder without altering the frozen training bytes. The sidecar's 64 texts were checked for exact equality with the original fitting rows.
- Keep the original V3 `data/generic_fit.jsonl`, `data/generic_validation.jsonl`, and `data/sealed/generic_test.jsonl` links discoverable. Their article links are lookup URLs, not historical Wikipedia revision permalinks; do not describe them as exact historical revision links.
- The paper itself can describe results, cite the datasets, and list factual labels without reproducing complete Wikipedia paragraphs or source biographies. Its arXiv TeX bundle does not need the raw corpora.
- Source-audit evidence notes in the project are summaries and references. A linked source's presence does not license wholesale copying of that source. For example, Te Ara's page states CC BY-NC 4.0 for text, UNESCO's Babylon description states CC BY-SA IGO 3.0, and the Russian Art Archive Network record retains its own notice. The present paper need only cite these sources and paraphrase the relevant factual association.
- No new model checkpoints are needed in the Git release. Existing source model licenses and immutable revision references remain applicable to any reconstructable patches/checkpoints.

## Primary sources inspected

1. ROME authors' project: <https://rome.baulab.info/>; download index: <https://rome.baulab.info/data/dsets/>.
2. ROME license: <https://github.com/kmeng01/rome/blob/main/LICENSE>. The file explicitly identifies MIT and copyright Kevin Meng 2022; this audit did not find a separate dataset-specific notice in the official download index.
3. Pinned WikiText card: <https://huggingface.co/datasets/Salesforce/wikitext/raw/b08601e04326c79dfdd32d625aee71d232d685c3/README.md>. Metadata lines 7-9 list CC BY-SA 3.0/GFDL; Licensing Information prose states CC BY-SA 4.0. The repository manifests accurately preserve both.
4. Wikidata copyright: <https://www.wikidata.org/wiki/Wikidata:Copyright>. Structured main/property/lexeme/entity-schema data is CC0; other namespaces have separate text terms.
5. Creative Commons summaries: <https://creativecommons.org/licenses/by-sa/3.0/> and <https://creativecommons.org/licenses/by-sa/4.0/>. Both describe redistribution/adaptation with attribution, license references, modification notices, and share-alike conditions.
6. Te Ara source/notice: <https://teara.govt.nz/en/biographies/4s5/sargeson-frank>.
7. UNESCO source/notice: <https://whc.unesco.org/en/list/278>.
8. Russian Art Archive Network source/notice: <https://russianartarchive.net/ru/catalogue/person/PMHNT>.

## Evidence boundaries

This review does not conclude that a new restriction applies to bare factual associations. It distinguishes underlying facts, dataset organization/templates, project-authored prompts, and third-party prose so that a software license is not mistakenly asserted to cover every included file. The existing WikiText notices make its distinct provenance explicit. The CounterFact dataset-specific notice remains an identified documentation gap, rather than an invented license claim.

