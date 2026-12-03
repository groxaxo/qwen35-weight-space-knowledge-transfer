#!/usr/bin/env python3
"""Create or verify the deterministic, 12-file arXiv source archive.

Standard library only. No compilation, network, uploads, or license selection.
The external manifest records the archive and every included file's SHA-256.
Run build_paper.sh after manuscript changes and before creating the archive.
"""
from __future__ import annotations

import argparse
import hashlib
import io
import json
from pathlib import Path
import re
import stat
import sys
import zipfile

HERE = Path(__file__).resolve().parent
ARCHIVE = HERE / "v5_arxiv_source.zip"
MANIFEST = HERE / "SOURCE_PACKAGE_MANIFEST.json"
FILES = tuple(sorted((
    "main.tex", "method.tex", "results.tex", "discussion.tex", "appendices.tex",
    "references.bib", "main.bbl",
    "figures/outcomes.pdf", "figures/fact_matrix.pdf", "figures/optimization.pdf",
    "tables/control_rows.tex", "tables/fact_rows.tex",
)))
# ZIP timestamps have two-second resolution. Use one fixed publication-date value.
STAMP = (2026, 12, 4, 0, 0, 0)


def sha256(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def plain_metadata(tex: str) -> tuple[str, str]:
    title = re.search(r"pdftitle=\{([^}]+)\}", tex)
    abstract = re.search(r"\\begin\{abstract\}(.*?)\\end\{abstract\}", tex, re.S)
    if not title or not abstract:
        raise ValueError("Could not find the manuscript's PDF title and abstract")
    body = abstract.group(1).strip().replace(r"\%", "%").replace(r"\&", "&")
    body = re.sub(r"\s+", " ", body)
    if "\\" in body or "{" in body or "}" in body:
        raise ValueError("Abstract contains new TeX markup; update the plain-text metadata conversion")
    return title.group(1), body


def payloads() -> dict[str, bytes]:
    result = {}
    for name in FILES:
        path = HERE
        for component in Path(name).parts:
            path = path / component
            if path.is_symlink():
                raise ValueError(f"Symlinks are not allowed in the source bundle: {name}")
        if not path.is_file() or path.stat().st_size == 0:
            raise ValueError(f"Missing or empty source file: {name}. Run build_paper.sh first.")
        result[name] = path.read_bytes()
    if b"\\begin{thebibliography}" not in result["main.bbl"]:
        raise ValueError("main.bbl does not contain a compiled BibTeX bibliography")
    for name, data in result.items():
        if name.endswith(".pdf") and not data.startswith(b"%PDF-"):
            raise ValueError(f"Figure is not a PDF: {name}")
    tex = "\n".join(data.decode("utf-8") for name, data in result.items() if name.endswith(".tex"))
    for name in re.findall(r"\\input\{([^}]+)\}", tex):
        expected = name if name.endswith(".tex") else name + ".tex"
        if expected not in result:
            raise ValueError(f"An input is absent from the fixed source list: {expected}")
    for name in re.findall(r"\\includegraphics(?:\[[^\]]*\])?\{([^}]+)\}", tex):
        expected = name if Path(name).suffix else name + ".pdf"
        if expected not in result:
            raise ValueError(f"A figure is absent from the fixed source list: {expected}")
    citations = set()
    for group in re.findall(r"\\cite\w*\*?(?:\[[^\]]*\])*\{([^}]+)\}", tex):
        citations.update(x.strip() for x in group.split(","))
    bibliography = result["main.bbl"].decode("utf-8")
    bibitems = set(re.findall(r"\\bibitem(?:\[[\s\S]*?\])?\{([^}]+)\}", bibliography))
    if citations - bibitems:
        raise ValueError(f"Rebuild the bibliography; missing citation keys: {sorted(citations - bibitems)}")
    title, abstract = plain_metadata(result["main.tex"].decode("utf-8"))
    metadata = json.loads((HERE / "submission_metadata.json").read_text(encoding="utf-8"))
    if metadata["title"] != title or metadata["abstract"] != abstract:
        raise ValueError("submission_metadata.json title/abstract is stale; refresh it from main.tex")
    return result


def archive_bytes(files: dict[str, bytes]) -> bytes:
    stream = io.BytesIO()
    # Stored members avoid deflate-version variance while keeping this small bundle portable.
    with zipfile.ZipFile(stream, "w", compression=zipfile.ZIP_STORED) as archive:
        for name in FILES:
            info = zipfile.ZipInfo(name, date_time=STAMP)
            info.create_system = 3
            info.external_attr = (stat.S_IFREG | 0o644) << 16
            info.compress_type = zipfile.ZIP_STORED
            info.extra = b""
            info.comment = b""
            archive.writestr(info, files[name])
    return stream.getvalue()


def expected_manifest(files: dict[str, bytes], data: bytes) -> dict:
    return {
        "schema_version": 1,
        "archive": ARCHIVE.name,
        "archive_sha256": sha256(data),
        "archive_size_bytes": len(data),
        "file_count": len(FILES),
        "uncompressed_size_bytes": sum(len(x) for x in files.values()),
        "deterministic_settings": {"order": "lexicographic", "compression": "stored",
                                   "member_timestamp": "2026-12-04T00:00:00",
                                   "unix_file_mode": "0644"},
        "scope": "Manuscript build inputs only; no generated main PDF, logs, code, raw data, or model artifacts.",
        "arxiv_status": "Source package prepared; no submission or public identifier is implied.",
        "files": [{"path": name, "size_bytes": len(files[name]), "sha256": sha256(files[name])}
                  for name in FILES],
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true",
                        help="Verify the existing ZIP and manifest against current sources; write nothing.")
    args = parser.parse_args()
    try:
        files = payloads()
        data = archive_bytes(files)
        manifest = expected_manifest(files, data)
        if args.check:
            if ARCHIVE.read_bytes() != data:
                raise ValueError("The source ZIP differs from the deterministic current sources")
            current = json.loads(MANIFEST.read_text(encoding="utf-8"))
            if current != manifest:
                raise ValueError("The source-package manifest differs from current sources")
        else:
            archive_tmp = ARCHIVE.with_suffix(".zip.tmp")
            manifest_tmp = MANIFEST.with_suffix(".json.tmp")
            archive_tmp.write_bytes(data)
            manifest_tmp.write_text(json.dumps(manifest, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
            archive_tmp.replace(ARCHIVE)
            manifest_tmp.replace(MANIFEST)
        with zipfile.ZipFile(io.BytesIO(data)) as archive:
            if archive.namelist() != list(FILES) or archive.testzip() is not None:
                raise ValueError("ZIP member/CRC verification failed")
        print(json.dumps({"ok": True, "checked_existing": args.check,
                          "archive": ARCHIVE.name, "files": len(FILES),
                          "sha256": manifest["archive_sha256"], "size_bytes": len(data),
                          "uploaded": False}, indent=2))
        return 0
    except (OSError, ValueError, KeyError, UnicodeError, zipfile.BadZipFile) as error:
        print(json.dumps({"ok": False, "error": str(error)}), file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
