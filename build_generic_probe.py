#!/usr/bin/env python3
"""Create a small, deterministic preservation probe from pinned WikiText-2.

This is not the standard full WikiText perplexity benchmark. It selects 32
paragraphs per role and keeps the source split, row and article attribution.
"""
from pathlib import Path
import hashlib
import json
import re
import sys
import unicodedata
import urllib.parse
import urllib.request

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / ".deps"))
import pyarrow.parquet as pq

REVISION = "b08601e04326c79dfdd32d625aee71d232d685c3"
REPOSITORY = "Salesforce/wikitext"
CONFIG = "wikitext-2-raw-v1"


def sha_bytes(data):
    return hashlib.sha256(data).hexdigest()


def norm(text):
    return " ".join(unicodedata.normalize("NFKC", text).casefold().split())


def fetch(url, path):
    if path.exists():
        return path.read_bytes()
    with urllib.request.urlopen(url, timeout=60) as response:
        data = response.read()
    path.write_bytes(data)
    return data


def main():
    data_dir = ROOT / "data"
    source_dir = ROOT / "source" / "wikitext"
    source_dir.mkdir(parents=True, exist_ok=True)
    before = {str(p.relative_to(data_dir)): sha_bytes(p.read_bytes()) for p in data_dir.rglob("*") if p.is_file()}
    output_names = ["generic_validation.jsonl", "sealed/generic_test.jsonl", "generic_manifest.json"]
    if any((data_dir / name).exists() for name in output_names):
        raise FileExistsError("Refusing to replace an existing generic probe")
    facts_path = data_dir / "source_provenance.jsonl"
    subjects = [json.loads(line)["subject"] for line in facts_path.read_text().splitlines()]
    subject_pattern = re.compile(r"(?<!\w)(?:" + "|".join(re.escape(norm(s)) for s in sorted(subjects, key=len, reverse=True)) + r")(?!\w)")
    card_url = f"https://huggingface.co/datasets/{REPOSITORY}/raw/{REVISION}/README.md"
    card = fetch(card_url, source_dir / "README.md")
    source_files, selected, seen = {}, {}, set()
    for split, filename in [("train", "generic_validation.jsonl"), ("test", "sealed/generic_test.jsonl")]:
        remote_path = f"{CONFIG}/{split}-00000-of-00001.parquet"
        url = f"https://huggingface.co/datasets/{REPOSITORY}/resolve/{REVISION}/{remote_path}"
        local_path = source_dir / f"{split}.parquet"
        raw = fetch(url, local_path)
        rows = pq.read_table(local_path, columns=["text"])["text"].to_pylist()
        source_files[split] = {"url": url, "sha256": sha_bytes(raw), "bytes": len(raw), "rows": len(rows)}
        eligible, title, local_seen = [], None, set()
        excluded = {"short_or_heading": 0, "subject_mention": 0, "duplicate_text": 0}
        for i, original_text in enumerate(rows):
            text = original_text.strip()
            # A few table/equation fragments also look like '= title ='.
            # WikiText article headings additionally sit between blank rows.
            if (re.match(r"^=\s+[^=].*?\s+=$", text)
                    and (i == 0 or not rows[i - 1].strip())
                    and (i + 1 == len(rows) or not rows[i + 1].strip())):
                title = text.strip("= ")
            if len(text.split()) < 40 or text.startswith("="):
                excluded["short_or_heading"] += 1
                continue
            if subject_pattern.search(norm(text)):
                excluded["subject_mention"] += 1
                continue
            text_key = norm(text)
            if text_key in seen or text_key in local_seen:
                excluded["duplicate_text"] += 1
                continue
            assert title, "Paragraph missing source article heading"
            local_seen.add(text_key)
            eligible.append({
                "id": f"wikitext2_{split}_{i:05d}", "text": text,
                "word_count": len(text.split()), "source_split": split, "source_row": i,
                "source_article": title,
                "source_article_lookup_url": "https://en.wikipedia.org/w/index.php?search=" + urllib.parse.quote(title.replace(" @-@ ", "-").replace(" 's", "'s").replace(" ( ", " (").replace(" )", ")")),
                "source_text_sha256": sha_bytes(original_text.encode()), "text_sha256": sha_bytes(text.encode()),
            })
        result, selected_articles = [], set()
        for paragraph in eligible:
            if paragraph["source_article"] in selected_articles:
                continue
            result.append(paragraph)
            selected_articles.add(paragraph["source_article"])
            if len(result) == 32:
                break
        # If a split has fewer than 32 eligible articles, keep one per article
        # and fill the remainder in stable original source-row order.
        filled_repeated_articles = 0
        if len(result) < 32:
            selected_ids = {r["id"] for r in result}
            for paragraph in eligible:
                if paragraph["id"] in selected_ids:
                    continue
                result.append(paragraph)
                selected_ids.add(paragraph["id"])
                filled_repeated_articles += 1
                if len(result) == 32:
                    break
        assert len(result) == 32
        seen.update(norm(r["text"]) for r in result)
        encoded = "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in result).encode()
        output_path = data_dir / filename
        output_path.parent.mkdir(parents=True, exist_ok=True)
        output_path.write_bytes(encoded)
        selected[filename] = {
            "rows": len(result), "sha256": sha_bytes(encoded), "source_split": split,
            "source_rows": [r["source_row"] for r in result],
            "articles": sorted({r["source_article"] for r in result}),
            "distinct_articles": len({r["source_article"] for r in result}),
            "available_distinct_eligible_articles": len({r["source_article"] for r in eligible}),
            "filled_repeated_articles": filled_repeated_articles,
            "word_count_min": min(r["word_count"] for r in result),
            "word_count_max": max(r["word_count"] for r in result),
            "excluded_in_complete_source_scan": excluded,
        }
    for name, expected in before.items():
        assert sha_bytes((data_dir / name).read_bytes()) == expected, f"Original data changed: {name}"
    manifest = {
        "purpose": "Small generic-language preservation probe; not full WikiText-2 perplexity or general capability benchmark.",
        "repository": REPOSITORY, "config": CONFIG, "revision": REVISION,
        "dataset_url": f"https://huggingface.co/datasets/{REPOSITORY}",
        "card": {"url": card_url, "sha256": sha_bytes(card)},
        "license": {
            "card_metadata": ["cc-by-sa-3.0", "gfdl"],
            "card_licensing_prose": "Creative Commons Attribution-ShareAlike License (CC BY-SA 4.0)",
            "discrepancy_note": "The pinned source card metadata and licensing prose give different versions; both are preserved here without selecting a replacement license.",
            "license_urls": ["https://creativecommons.org/licenses/by-sa/3.0/", "https://www.gnu.org/licenses/fdl-1.3.html", "https://creativecommons.org/licenses/by-sa/4.0/"],
            "attribution": "WikiText dataset by Stephen Merity, Caiming Xiong, James Bradbury and Richard Socher; source prose by Wikipedia contributors. Each row preserves its article title and link. Text is stripped only of leading/trailing whitespace.",
        },
        "paper": "https://arxiv.org/abs/1609.07843",
        "selection": "From official train and test separately, take the first qualifying paragraph from each of the first 32 distinct eligible article titles in source-row order. Qualifying paragraphs have >=40 whitespace-delimited words and exclude headings, exact normalized subject-name mentions and duplicate normalized text. If fewer than 32 articles qualify, take one from every eligible article and fill the remaining slots with unused paragraphs in source-row order; record this fallback count.",
        "role_mapping": {"generic_validation": "official train split", "generic_test": "official test split"},
        "subject_exclusion": {"file": "source_provenance.jsonl", "sha256": sha_bytes(facts_path.read_bytes()), "subjects": len(subjects), "rule": "NFKC casefold whitespace-normalized full subject with word boundaries"},
        "cross_split_duplicate_paragraphs": 0,
        "subject_mentions_in_selected_paragraphs": 0,
        "source_files": source_files, "files": selected,
        "all_preexisting_data_hashes_unchanged": True,
        "original_manifest_sha256": before["MANIFEST.json"],
        "evaluation_note": "Use raw language-model token likelihood, not a chat template; freeze and report token truncation and the total number of predicted tokens. Paragraphs from the same article are correlated.",
    }
    (data_dir / "generic_manifest.json").write_text(json.dumps(manifest, indent=2, ensure_ascii=False) + "\n")
    print(json.dumps({"revision": REVISION, "files": selected, "preexisting_data_unchanged": True}, indent=2))


if __name__ == "__main__":
    main()
