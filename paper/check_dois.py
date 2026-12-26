#!/usr/bin/env python3
"""Inventory and test DOI links cited in the self-contained LaTeX bibliography."""
import argparse
import csv
import json
import re
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
from pathlib import Path
from urllib.error import HTTPError, URLError
from urllib.parse import quote, unquote, urlsplit
from urllib.request import Request, urlopen

HERE = Path(__file__).resolve().parent
DEFAULT_TEX = HERE / "Kaggle_Game_Over_Article_v16.tex"
ITEM = re.compile(r"\\bibitem(?:\[[^\]]*\])?\{([^{}]+)\}(.*?)(?=\\bibitem|\\end\{thebibliography\})", re.S)
DOI_LINK = re.compile(r"https?://(?:dx\.)?doi\.org/([^{}\s]+)", re.I)
HEADERS = {"User-Agent": "Kaggle-Game-Over-Reference-Audit/1.0"}
FIELDS = ["citation", "doi", "resolver_url", "status", "http_status",
          "final_url", "registry", "detail", "checked_at_utc"]


def inventory(tex):
    """Return one row per distinct cited DOI, or one no-DOI row per bibitem."""
    items = []
    for key, body in ITEM.findall(tex):
        # LaTeX escapes percent signs, including the Brier DOI's encoded brackets.
        found = dict.fromkeys(unquote(raw.replace(r"\%", "%"))
                              for raw in DOI_LINK.findall(body))
        items.extend((key, doi) for doi in found or [""])
    if not items:
        raise ValueError("No bibliography entries found")
    return items


def request(url, timeout, *, metadata=False):
    headers = {**HEADERS, "Accept": "application/json" if metadata else "text/html, */*;q=0.8"}
    try:
        with urlopen(Request(url, headers=headers), timeout=timeout) as response:
            data = json.load(response) if metadata else None
            return response.status, response.geturl(), "", data
    except HTTPError as exc:
        return exc.code, exc.geturl(), str(exc), None
    except (URLError, TimeoutError, OSError, ValueError) as exc:
        return None, url, str(exc), None


def registry_match(doi, timeout):
    token = quote(doi, safe="")
    for name, url in (
        ("Crossref", f"https://api.crossref.org/works/{token}"),
        ("DataCite", f"https://api.datacite.org/dois/{token}"),
    ):
        status, _, _, data = request(url, timeout, metadata=True)
        if status != 200 or not isinstance(data, dict):
            continue
        registered = (data.get("message", {}).get("DOI", "") if name == "Crossref"
                      else data.get("data", {}).get("attributes", {}).get("doi", ""))
        if registered.casefold() == doi.casefold():
            return name
    return ""


def audit(item, timeout=10, offline=False):
    key, doi = item
    url = "https://doi.org/" + quote(doi, safe="/:;()") if doi else ""
    row = dict.fromkeys(FIELDS, "")
    row.update(citation=key, doi=doi, resolver_url=url,
               checked_at_utc=datetime.now(timezone.utc).isoformat(timespec="seconds"))
    if not doi:
        row.update(status="no_doi_listed", detail="Bibliography entry has no DOI link")
    elif offline:
        row.update(status="not_checked", detail="Offline inventory only")
    else:
        status, final_url, detail, _ = request(url, timeout)
        row.update(http_status=status or "", final_url=final_url, detail=detail)
        if status is not None and 200 <= status < 300 and urlsplit(final_url).hostname not in {"doi.org", "dx.doi.org"}:
            row["status"] = "resolved"
        else:
            registry = registry_match(doi, timeout)
            if registry:
                row.update(status="registered_destination_unavailable", registry=registry)
            elif status == 404 and urlsplit(final_url).hostname in {"doi.org", "dx.doi.org"}:
                row["status"] = "resolver_not_found"
            else:
                row["status"] = "inconclusive"
    return row


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tex", type=Path, default=DEFAULT_TEX)
    parser.add_argument("--output", type=Path, default=HERE.parent / "build" / "doi_audit.csv")
    parser.add_argument("--offline", action="store_true")
    parser.add_argument("--timeout", type=float, default=10)
    args = parser.parse_args()
    if args.timeout <= 0:
        parser.error("--timeout must be positive")
    items = inventory(args.tex.read_text(encoding="utf-8"))
    with ThreadPoolExecutor(max_workers=4) as pool:
        rows = list(pool.map(lambda item: audit(item, args.timeout, args.offline), items))
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=FIELDS)
        writer.writeheader()
        writer.writerows(rows)
    counts = {status: sum(r["status"] == status for r in rows)
              for status in sorted({r["status"] for r in rows})}
    print(f"{len(set(k for k, _ in items))} bibliography entries; "
          f"{sum(bool(d) for _, d in items)} DOI links; {counts}")
    print(f"Report: {args.output}")
    return int(not args.offline and any(r["status"] in {
        "inconclusive", "resolver_not_found", "registered_destination_unavailable"
    } for r in rows))


if __name__ == "__main__":
    raise SystemExit(main())
