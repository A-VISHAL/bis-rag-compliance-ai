import argparse
import json
import re
from typing import Any, Dict, List

import pdfplumber

SUMMARY_MARKER_RE = re.compile(r"^SUMMARY\s+OF$", re.IGNORECASE)
HEADER_RE = re.compile(
    r"^(IS\s+\d+(?:\s*\(Part\s*[-\w]+\))?(?:\s+Part\s+\d+)?)\s*[:\-]\s*(\d{4})\s*(.*)$",
    re.IGNORECASE,
)
SECTION_RE = re.compile(r"^\d+\.\s+")
SCOPE_RE = re.compile(r"^1\.\s*Scope\s*[—–-]?\s*(.*)$", re.IGNORECASE)


def _finalize_standard(standard: Dict[str, Any], standards: List[Dict[str, Any]]) -> None:
    if not standard:
        return
    if not standard.get("standard_id"):
        return

    title = " ".join(standard.get("_title_lines", [])).strip()
    if title and not standard.get("title"):
        standard["title"] = title

    content = " ".join(standard.get("_content_lines", []))
    content = re.sub(r"\s+", " ", content).strip()
    standard["content"] = content

    standard.pop("_title_lines", None)
    standard.pop("_content_lines", None)

    standards.append(standard)


def parse_bis_pdf(pdf_path: str) -> List[Dict[str, Any]]:
    standards: List[Dict[str, Any]] = []
    current: Dict[str, Any] = {}
    collecting_title = False

    with pdfplumber.open(pdf_path) as pdf:
        print(f"Total pages: {len(pdf.pages)}")

        for page_index, page in enumerate(pdf.pages, start=1):
            text = page.extract_text() or ""
            if not text.strip():
                continue

            for raw_line in text.split("\n"):
                line = raw_line.strip()
                if not line:
                    continue

                if SUMMARY_MARKER_RE.match(line):
                    _finalize_standard(current, standards)
                    current = {
                        "standard_id": "",
                        "title": "",
                        "year": "",
                        "scope": "",
                        "content": "",
                        "page_start": page_index,
                        "_title_lines": [],
                        "_content_lines": [],
                    }
                    collecting_title = True
                    continue

                if not current:
                    continue

                if collecting_title and not current.get("standard_id"):
                    header_match = HEADER_RE.match(line)
                    if header_match:
                        current["standard_id"] = header_match.group(1).strip()
                        current["year"] = header_match.group(2).strip()
                        remainder = header_match.group(3).strip()
                        if remainder:
                            current["_title_lines"].append(remainder)
                        continue
                    continue

                if collecting_title:
                    if SECTION_RE.match(line):
                        collecting_title = False
                    elif line.startswith("(") and line.endswith(")"):
                        collecting_title = False
                        continue
                    else:
                        current["_title_lines"].append(line)
                        continue

                scope_match = SCOPE_RE.match(line)
                if scope_match and not current.get("scope"):
                    current["scope"] = scope_match.group(1).strip()

                current["_content_lines"].append(line)

    _finalize_standard(current, standards)
    return standards


def main() -> None:
    parser = argparse.ArgumentParser(description="Parse BIS SP-21 PDF into JSON standards")
    parser.add_argument("--input", default="data/bis_sp21.pdf", help="Input PDF path")
    parser.add_argument(
        "--output",
        default="data/standards_parsed.json",
        help="Output JSON path",
    )
    args = parser.parse_args()

    standards = parse_bis_pdf(args.input)
    print(f"\nParsed {len(standards)} standards")

    sample = standards[:3]
    if sample:
        print("\nFirst standards found:")
        for item in sample:
            print(
                f"  {item.get('standard_id', '')} ({item.get('year', '')}) - "
                f"{item.get('title', '')[:80]}"
            )

    with open(args.output, "w", encoding="utf-8") as f:
        json.dump(standards, f, indent=2, ensure_ascii=False)

    print(f"\nSaved parsed standards to {args.output}")


if __name__ == "__main__":
    main()
