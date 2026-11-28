"""Download and parse free SEC filings from funds that tracked the NDX.

QQQ's annual schedules are useful anchors, but they leave long gaps in the
dot-com era.  Rydex's OTC Fund and the Morgan Stanley Nasdaq-100 Index Fund
filed semiannual or quarterly schedules with the SEC. ProFund VP NASDAQ-100
provides audited December stock schedules for 2007-2018. Their stock weights
closely track the index, so these filings provide independent observed anchors
without relying on a modern-symbol price service.

Raw filings remain in the local cache.  The checked/generated CSV contains only
the selected fund positions plus filing provenance.
"""

from __future__ import annotations

import argparse
import html
import os
import re
import time
from collections import defaultdict

import pandas as pd
import requests
from bs4 import BeautifulSoup

import config


SEC_HEADERS = {
    "User-Agent": os.environ.get(
        "SEC_USER_AGENT",
        "Testfol NDX reconstruction research contact@example.com",
    ),
    "Accept-Encoding": "gzip, deflate",
}
ALLOWED_FORMS = {"N-30D", "N-CSR", "N-CSRS", "N-Q"}
START_DATE = pd.Timestamp("2000-01-01")
# QQQ files quarterly NPORT holdings from 2019; before that its SEC schedules
# are annual, so these quarterly index-fund reports anchor the weights.
END_DATE = pd.Timestamp("2019-12-31")

FUND_SOURCES = {
    "SEC-RYDEX-NDX": {
        "cik": "0000899148",
        "fund_names": ("OTC FUND", "NASDAQ-100 FUND", "NASDAQ 100 FUND"),
    },
    "SEC-PROFUND-NDX": {
        "cik": "0001039803",
        "fund_names": ("ProFund VP NASDAQ-100",),
    },
    "SEC-MORGAN-NDX": {
        "cik": "0001137676",
        "fund_names": ("MORGAN STANLEY NASDAQ-100 INDEX FUND",),
    },
}

POSITION_COLUMNS = [
    "Date",
    "FilingDate",
    "FilingID",
    "AccessionNumber",
    "Form",
    "Source",
    "Ticker",
    "Company",
    "Title",
    "CUSIP",
    "LEI",
    "Shares",
    "Value",
    "PctValue",
]

_FOOTNOTE_ONLY = re.compile(r"[*\u2020\u2021#\u00a7\u00a4]+")
_DASH_ONLY = re.compile(r"[\u2014\u2013-]+")
_HEADER_CELL = re.compile(
    r"(?:market|shares|value|face|amount|\(unaudited\)|schedule of investments.*"
    r"|common stocks?.*|.*%.*|(?:january|february|march|april|may|june|july|august"
    r"|september|october|november|december) \d{1,2}, \d{4})",
    re.IGNORECASE,
)
_NAME_FIRST = re.compile(
    r"^(?P<name>.+?)\.{2,}\s+(?P<shares>[\d,]+)\s+\$?\s*"
    r"(?P<value>[\d,]+)(?:\s|$)"
)
_SHARES_FIRST = re.compile(
    r"^(?P<shares>[\d,]+)\s+(?P<name>.+?)\.{2,}\s+\$?\s*"
    r"(?P<value>[\d,]+)(?:\s|$)"
)
_NAME_COLUMNS = re.compile(
    r"^(?P<name>.*[A-Za-z].*?)\s+(?P<shares>[\d,]+)\s+\$?\s*"
    r"(?P<value>[\d,]+)(?:\s|$)"
)
_SHARES_COLUMNS = re.compile(
    r"^(?P<shares>[\d,]+)\s+(?P<name>.*[A-Za-z].*?)\s+\$?\s*"
    r"(?P<value>[\d,]+)(?:\s|$)"
)


def _request(url, *, as_json=False, attempts=3):
    last_error = None
    for attempt in range(attempts):
        try:
            response = requests.get(url, headers=SEC_HEADERS, timeout=60)
            response.raise_for_status()
            return response.json() if as_json else response.content
        except (requests.RequestException, ValueError) as exc:
            last_error = exc
            time.sleep(0.75 * (attempt + 1))
    raise RuntimeError(f"Unable to fetch SEC resource {url}: {last_error}")


def _filing_rows(payload):
    rows = []
    for index, form in enumerate(payload.get("form", [])):
        if form not in ALLOWED_FORMS:
            continue
        report_date = pd.to_datetime(
            payload.get("reportDate", [""])[index], errors="coerce"
        )
        if pd.isna(report_date) or not START_DATE <= report_date <= END_DATE:
            continue
        rows.append(
            {
                "Date": report_date.normalize(),
                "FilingDate": pd.to_datetime(
                    payload.get("filingDate", [""])[index], errors="coerce"
                ),
                "Form": form,
                "AccessionNumber": payload["accessionNumber"][index],
                "FilingID": payload["primaryDocument"][index],
            }
        )
    return rows


def discover_filings():
    """Return all candidate NDX index-fund filings from SEC submissions JSON."""
    filings = []
    for source, spec in FUND_SOURCES.items():
        cik = spec["cik"]
        root_url = f"https://data.sec.gov/submissions/CIK{cik}.json"
        root = _request(root_url, as_json=True)
        payloads = [root.get("filings", {}).get("recent", {})]
        for supplemental in root.get("filings", {}).get("files", []):
            name = supplemental.get("name")
            if not name:
                continue
            payloads.append(
                _request(
                    f"https://data.sec.gov/submissions/{name}", as_json=True
                )
            )
        for payload in payloads:
            for row in _filing_rows(payload):
                # Annual VP schedules cover the historical validation window up
                # to the beginning of QQQ quarterly N-PORT reports in 2019.
                if source == "SEC-PROFUND-NDX" and not (
                    row["Form"] == "N-CSR" and row["Date"].month == 12
                    and 2007 <= row["Date"].year < 2019
                ):
                    continue
                accession_path = row["AccessionNumber"].replace("-", "")
                row.update(
                    {
                        "Source": source,
                        "CIK": cik,
                        "URL": (
                            "https://www.sec.gov/Archives/edgar/data/"
                            f"{int(cik)}/{accession_path}/{row['FilingID']}"
                        ),
                    }
                )
                filings.append(row)
    return pd.DataFrame(filings).sort_values(
        ["Date", "Source", "FilingDate", "AccessionNumber"]
    )


def _visible_lines(raw):
    text = BeautifulSoup(raw, "lxml").get_text("\n")
    lines = []
    for value in text.splitlines():
        value = html.unescape(value).replace("\xa0", " ")
        value = re.sub(r"[ \t]+", " ", value).strip()
        if value:
            lines.append(value)
    return lines


def _normalize_fund_name(value):
    """Uppercase a fund heading without trademark marks or extra spaces.

    From late 2007 Rydex prints "NASDAQ-100 ® FUND", which never matched the
    plain names and silently rejected every later schedule.
    """
    value = re.sub(r"[\u00ae\u2122]|\(R\)", " ", str(value).upper())
    return re.sub(r"\s+", " ", value).strip()


def _fund_schedule_lines(lines, source, schedule_dates=None):
    if source != "SEC-RYDEX-NDX":
        return lines

    fund_names = FUND_SOURCES[source]["fund_names"]
    schedule_indexes = []
    for index, value in enumerate(lines):
        heading = " ".join(lines[index : index + 4]).upper()
        if value.upper().startswith("SCHEDULE OF INVESTMENTS") or (
            value.upper() == "SCHEDULE" and "SCHEDULE OF INVESTMENTS" in heading
        ):
            schedule_indexes.append(index)
    chunks = []
    for index in range(len(lines)):
        # Headings can be split across lines, e.g. "NASDAQ-100", "®", "FUND".
        heading_span = next(
            (
                span
                for span in (1, 2, 3)
                if _normalize_fund_name(" ".join(lines[index : index + span]))
                in fund_names
            ),
            None,
        )
        if heading_span is None:
            continue
        nearby_schedules = [
            candidate
            for candidate in schedule_indexes
            if abs(candidate - index) <= 8
        ]
        if not nearby_schedules:
            continue
        schedule_index = min(
            nearby_schedules, key=lambda candidate: abs(candidate - index)
        )
        if schedule_dates is not None:
            # A multi-fund accession can have a different report date from the
            # dated schedule of this particular series.
            first = min(index, schedule_index)
            last = max(index + heading_span, schedule_index + 1)
            header_lines = lines[first:last + 4] + lines[max(0, first - 2):first]
            # Narrative footnotes can cite earlier annual reports immediately
            # above the page heading. Only consider short heading cells.
            header = " ".join(line for line in header_lines if len(line) <= 80)
            date = re.search(
                r"(?:January|February|March|April|May|June|July|August|September|"
                r"October|November|December)\s+\d{1,2},\s+\d{4}", header, re.I
            )
            if date:
                schedule_dates.add(pd.Timestamp(date.group()))
        start = max(index + heading_span - 1, schedule_index) + 1
        end = next(
            (candidate for candidate in schedule_indexes if candidate >= start),
            min(len(lines), start + 600),
        )
        chunks.extend(lines[start:end])
    return chunks


def _clean_company(value):
    value = re.sub(r"\s+", " ", str(value)).strip(" -.$")
    value = re.sub(r"[*#\x86\u2020\u2021]+$", "", value).strip(" -.$")
    return value


def _number(value):
    value = str(value).strip().replace("$", "").replace(",", "")
    value = value.strip("() ")
    if not re.fullmatch(r"\d+(?:\.\d+)?", value):
        return None
    return float(value)


def _position(name, shares, value):
    name = _clean_company(name)
    shares = _number(shares)
    value = _number(value)
    if not name or not re.search(r"[A-Za-z]", name):
        return None
    if shares is None or value is None or shares <= 0 or value <= 0:
        return None
    implied_price = value / shares
    if not 0.001 <= implied_price <= 100000:
        return None
    return {"Company": name, "Title": name, "Shares": shares, "Value": value}


def _parse_fixed_width(lines):
    rows = []
    prefix_parts = []
    for line in lines:
        match = (
            _NAME_FIRST.match(line)
            or _SHARES_FIRST.match(line)
            or _NAME_COLUMNS.match(line)
            or _SHARES_COLUMNS.match(line)
        )
        if match:
            name = match.group("name")
            if prefix_parts:
                name = " ".join(prefix_parts[-3:] + [name])
            row = _position(name, match.group("shares"), match.group("value"))
            if row:
                rows.append(row)
            prefix_parts = []
        elif (
            re.search(r"[A-Za-z]", line)
            and not re.search(r"\d", line)
            and len(line) < 80
            and not re.search(
                r"SCHEDULE|COMMON STOCK|MARKET|SHARES|VALUE|FUND$",
                line,
                re.IGNORECASE,
            )
        ):
            prefix_parts.append(line)
        else:
            prefix_parts = []
    return rows


def _parse_token_rows(lines):
    """Parse HTML filings whose table cells became one visible line per cell."""
    rows = []
    index = 0
    while index < len(lines):
        line = lines[index]
        if not re.search(r"[A-Za-z]", line) or "%" in line:
            index += 1
            continue
        if re.search(
            r"SCHEDULE|INVESTMENTS|COMMON STOCK|MARKET|SHARES|VALUE|NOTE \d",
            line,
            re.IGNORECASE,
        ):
            index += 1
            continue
        name_parts = []
        consumed_to = None
        # Share-class issuers span several cells, e.g. "Alphabet, Inc.", "—",
        # "Class", "C", "*", then shares and value.
        for candidate in range(index, min(index + 8, len(lines))):
            if _FOOTNOTE_ONLY.fullmatch(lines[candidate]):
                # e.g. "*" (non-income producing) printed between the issuer
                # and its numbers; stopping here dropped every non-payer.
                continue
            if _DASH_ONLY.fullmatch(lines[candidate]):
                name_parts.append(lines[candidate])
                continue
            if _HEADER_CELL.fullmatch(lines[candidate]):
                # Page headers and sector subtotals are never part of a name.
                name_parts = []
                continue
            shares = _number(lines[candidate])
            if shares is None:
                if not re.search(r"[A-Za-z]", lines[candidate]):
                    break
                name_parts.append(lines[candidate])
                continue
            value_index = candidate + 1
            while value_index < len(lines) and lines[value_index] in {"$", "—"}:
                value_index += 1
            if value_index >= len(lines):
                break
            value = _number(lines[value_index])
            if value is None:
                break
            row = _position(" ".join(name_parts), shares, value)
            if row:
                rows.append(row)
                consumed_to = value_index
            break
        index = consumed_to + 1 if consumed_to is not None else index + 1
    return rows


def _parse_html_tables(raw, source):
    rows = []
    soup = BeautifulSoup(raw, "lxml")
    for table in soup.find_all("table"):
        table_text = _normalize_fund_name(table.get_text(" "))
        if source == "SEC-RYDEX-NDX" and not any(
            name in table_text for name in FUND_SOURCES[source]["fund_names"]
        ):
            # Rydex reports contain many unrelated index and sector funds.
            continue
        for tr in table.find_all("tr"):
            cells = [
                re.sub(r"\s+", " ", cell.get_text(" ")).strip()
                for cell in tr.find_all(["td", "th"])
            ]
            cells = [cell for cell in cells if cell and cell != "$" and cell != "—"]
            numeric = [(index, _number(cell)) for index, cell in enumerate(cells)]
            numeric = [(index, value) for index, value in numeric if value is not None]
            if len(numeric) < 2:
                continue
            first_index, shares = numeric[0]
            last_index, value = numeric[-1]
            if first_index >= last_index:
                continue
            name = " ".join(
                cell
                for cell in cells[first_index + 1 : last_index]
                if re.search(r"[A-Za-z]", cell)
            )
            row = _position(name, shares, value)
            if row:
                rows.append(row)
    return rows


def _positioned_stock_rows(raw):
    """Read the parallel columns of a single OTC Fund exhibit in print order."""
    if b"position: absolute" not in raw.lower():
        return []
    soup = BeautifulSoup(raw, "lxml")
    cells = defaultdict(list)
    for tag in soup.find_all("p", style=True):
        coords = re.search(r"top:\s*(\d+)px;\s*left:\s*(\d+)px", tag["style"])
        value = tag.get_text(" ", strip=True)
        if coords and value:
            top, left = map(int, coords.groups())
            cells[top].append((left, value))
    pages = [y for y, row in sorted(cells.items())
             if any(_normalize_fund_name(v) in FUND_SOURCES["SEC-RYDEX-NDX"]["fund_names"]
                    for _, v in row)]
    rows = []
    in_stocks = False
    column_break = None
    for page, end in zip(pages, pages[1:] + [float("inf")]):
        page_rows = [(y, sorted(c)) for y, c in sorted(cells.items()) if page <= y < end]
        share_headers = next(([x for x, v in c if v == "Shares"] for _, c in page_rows
                              if sum(v == "Shares" for _, v in c) == 2), None)
        if share_headers:
            first_left = min(x for x, _ in cells[page])
            column_break = first_left + share_headers[1] - share_headers[0]
        if column_break is None:
            continue
        for right in (False, True):
            name_parts = []
            for line_index, (_, row) in enumerate(page_rows):
                values = [v for x, v in row if (x >= column_break) == right and v != "$"]
                if not values:
                    continue
                name = values[0]
                if name.upper().startswith("COMMON STOCKS"):
                    in_stocks = True
                if name.upper().startswith("TOTAL COMMON STOCKS"):
                    total = sum(position["Value"] for position in rows)
                    printed = [
                        _number(cell) for _, line in page_rows[line_index:line_index + 3]
                        for x, cell in line if (x >= column_break) == right
                    ]
                    if total not in printed:
                        raise ValueError("OTC Fund common stocks do not reconcile to the printed total")
                    return rows
                if not in_stocks:
                    continue
                if len(values) >= 3 and _number(values[1]) and _number(values[2]):
                    position = _position(" ".join(name_parts + [name]), values[1], values[2])
                    if position:
                        rows.append(position)
                    name_parts = []
                elif (len(values) == 1 and re.search(r"[A-Za-z]", name)
                      and not _HEADER_CELL.fullmatch(name) and not name.startswith("Total ")):
                    name_parts.append(name)
                else:
                    name_parts = []
    return []


def _profund_stock_schedule(raw):
    """Read the VP Nasdaq-100 series only and reconcile it to its printed total."""
    from lxml import html as lxml_html

    def visible(node):
        return " ".join(node.text_content().split())

    root = lxml_html.fromstring(raw)
    cover = " ".join(" ".join(root.xpath("(//text())[position() <= 200]")).split())
    reporting_period = re.search(r"Date of reporting period:\s*(December 31, \d{4})", cover, re.I)
    labels = root.xpath('//*[contains(translate(text(), "abcdefghijklmnopqrstuvwxyz", '
                        '"ABCDEFGHIJKLMNOPQRSTUVWXYZ"), "VP NASDAQ-100")]')
    for label in labels:
        table = label.xpath("ancestor::table[1]")
        paragraph = label.xpath("ancestor::p[1]")
        heading_node = (table or paragraph or [label])[0]
        heading = visible(heading_node)
        if len(heading) > 140 or not re.search(r"\bProFund VP NASDAQ-100\b", heading, re.I):
            continue
        if "Schedule of Portfolio Investments" not in heading and (
            "Financial Statements" not in heading or ":: PROFUND VP NASDAQ-100 ::" not in heading.upper()
        ):
            continue
        header = heading + " " + " ".join(heading_node.xpath("following::text()[position() <= 40]"))
        date = re.search(r"Schedule of Portfolio Investments.*?(December\s+31,\s+\d{4})",
                         " ".join(header.split()), re.I)
        if date is None and "Schedule of Portfolio Investments" in header:
            date = reporting_period
        if date is None:
            continue
        rows = []
        for section in heading_node.xpath("following::table[position() <= 12]"):
            section_title = visible(section)[:140].upper()
            if "PROFUND VP " in section_title and "PROFUND VP NASDAQ-100" not in section_title:
                break
            for tr in section.xpath(".//tr"):
                cells = [visible(cell) for cell in tr.xpath("./td")]
                name = next((cell for cell in cells if cell), "")
                numbers = [number for cell in cells if (number := _number(cell)) is not None]
                if name.upper().startswith("TOTAL COMMON STOCKS"):
                    if not numbers:
                        next_cells = tr.xpath("following-sibling::tr[1]/td")
                        numbers = [number for cell in next_cells
                                   if (number := _number(visible(cell))) is not None]
                    if numbers and sum(row["Value"] for row in rows) == numbers[-1]:
                        return pd.Timestamp(date.group(1)), rows
                    return None, []
                if len(numbers) == 2:
                    issuer = re.sub(r"\s*\([^)]*\)\s*$", "", name)
                    if not issuer and name.startswith("("):
                        # A sector annotation can wrap below the issuer's name.
                        previous = tr.xpath("preceding-sibling::tr[1]/td[1]")
                        issuer = visible(previous[0]) if previous else ""
                    row = _position(issuer, *numbers)
                    if row:
                        rows.append(row)
    return None, []


def _parse_dated_filing(raw, source):
    if source == "SEC-PROFUND-NDX":
        return _profund_stock_schedule(raw)
    dates = set()
    positioned_rows = []
    if source == "SEC-RYDEX-NDX":
        # These submissions include separate exhibits for dozens of other funds.
        exhibit = None
        if b"<filename>otc.htm" in raw.lower():
            for document in re.finditer(br"<DOCUMENT>(.*?)</DOCUMENT>", raw, re.I | re.S):
                if re.search(br"<FILENAME>otc\.htm\s", document.group(1), re.I):
                    exhibit = document.group(1)
                    break
        if exhibit:
            raw = exhibit
        if exhibit or b"<title>otc_rtf</title>" in raw.lower():
            positioned_rows = _positioned_stock_rows(raw)
    lines = _fund_schedule_lines(_visible_lines(raw), source, dates)
    if len(dates) > 1:
        raise ValueError(f"Conflicting dates in {source} schedule: {sorted(dates)}")
    schedule_date = next(iter(dates), None)
    if source == "SEC-RYDEX-NDX" and not lines:
        return schedule_date, []
    html_rows = positioned_rows or _parse_html_tables(raw, source)
    if len(html_rows) >= 20:
        # Modern EDGAR HTML keeps shares, issuer and value in one <tr>.  Its
        # flattened visible text also exposes the following industry subtotal,
        # which made the token parser pair (market value, subtotal) as
        # (shares, value) and duplicate the issuer at a wildly wrong weight.
        # A complete table parse is structurally stronger, so do not blend the
        # lossy token stream into it.
        rows = html_rows
    else:
        rows = _parse_fixed_width(lines)
        rows.extend(_parse_token_rows(lines))
        rows.extend(html_rows)
    deduped = {}
    for row in rows:
        key = (
            re.sub(r"[^A-Z0-9]", "", row["Company"].upper()),
            row["Shares"],
            row["Value"],
        )
        deduped[key] = row
    return schedule_date, list(deduped.values())


def parse_filing(raw, source):
    """Parse stock-like rows from one cached SEC filing."""
    return _parse_dated_filing(raw, source)[1]


def _cache_path(filing):
    safe_accession = filing["AccessionNumber"].replace("-", "")
    safe_name = re.sub(r"[^A-Za-z0-9_.-]", "_", filing["FilingID"])
    return os.path.join(
        config.INDEX_FUND_CACHE_DIR,
        filing["Source"].replace("SEC-", "").lower(),
        f"{filing['Date'].date()}_{safe_accession}_{safe_name}",
    )


def _load_raw_filing(filing, refresh=False, *, full_submission=False):
    """Load a filing's primary document, or its complete submission text.

    Some shareholder reports put the schedule in an exhibit rather than the
    primary document; the complete submission contains every document.
    """
    path = _cache_path(filing)
    url = filing["URL"]
    if full_submission:
        accession = filing["AccessionNumber"]
        path = os.path.join(
            os.path.dirname(path),
            f"{filing['Date'].date()}_{accession.replace('-', '')}_full.txt",
        )
        url = f"{url.rsplit('/', 2)[0]}/{accession}.txt"
    if refresh or not os.path.exists(path):
        os.makedirs(os.path.dirname(path), exist_ok=True)
        raw = _request(url)
        with open(path, "wb") as handle:
            handle.write(raw)
        time.sleep(0.12)
    else:
        with open(path, "rb") as handle:
            raw = handle.read()
    return raw, path


def build_index_fund_positions(refresh=False):
    """Build the canonical parsed index-fund position cache."""
    filings = discover_filings()
    selected_rows = []
    manifest = []

    best = {}
    for (source, report_date), candidates in filings.groupby(["Source", "Date"], sort=True):
        parsed_candidates = []
        for filing in candidates.to_dict("records"):
            raw, path = _load_raw_filing(filing, refresh=refresh)
            date, positions = _parse_dated_filing(raw, source)
            parsed_candidates.append((date, filing, positions, path))
        if source != "SEC-PROFUND-NDX" and max(len(item[2]) for item in parsed_candidates) < 20:
            for filing in candidates.to_dict("records"):
                raw, path = _load_raw_filing(filing, refresh=refresh, full_submission=True)
                date, positions = _parse_dated_filing(raw, source)
                parsed_candidates.append((date, filing, positions, path))
        for date, filing, positions, path in parsed_candidates:
            key = (source, date if date is not None else report_date)
            if key not in best or len(positions) > len(best[key][1]):
                best[key] = (filing, positions, path)

    for (source, report_date), (filing, positions, cache_path) in sorted(best.items()):
        cache_path = os.path.relpath(cache_path, config.BASE_DIR)
        count = len(positions)
        if count < 20:
            manifest.append(
                {
                    "Date": report_date.date().isoformat(),
                    "Source": source,
                    "Form": filing["Form"],
                    "Positions": count,
                    "Status": "rejected-too-few-positions",
                    "AccessionNumber": filing["AccessionNumber"],
                    "FilingID": filing["FilingID"],
                    "URL": filing["URL"],
                    "CachePath": cache_path,
                }
            )
            continue
        for position in positions:
            position.update(
                {
                    "Date": report_date,
                    "FilingDate": filing["FilingDate"],
                    "FilingID": filing["FilingID"],
                    "AccessionNumber": filing["AccessionNumber"],
                    "Form": filing["Form"],
                    "Source": source,
                    "Ticker": "",
                    "CUSIP": "",
                    "LEI": "",
                    "PctValue": 0.0,
                }
            )
            selected_rows.append(position)
        manifest.append(
            {
                "Date": report_date.date().isoformat(),
                "Source": source,
                "Form": filing["Form"],
                "Positions": count,
                "Status": "selected",
                "AccessionNumber": filing["AccessionNumber"],
                "FilingID": filing["FilingID"],
                "URL": filing["URL"],
                "CachePath": cache_path,
            }
        )

    result = pd.DataFrame(selected_rows)
    if result.empty:
        raise ValueError("No SEC NDX index-fund positions were parsed")
    for column in POSITION_COLUMNS:
        if column not in result:
            result[column] = ""
    result = result[POSITION_COLUMNS].sort_values(
        ["Date", "Source", "Value"], ascending=[True, True, False]
    )
    result.to_csv(config.INDEX_FUND_POSITIONS_FILE, index=False)
    pd.DataFrame(manifest).to_csv(config.INDEX_FUND_MANIFEST_FILE, index=False)
    print(
        f"Saved {len(result):,} positions from {result['Date'].nunique()} "
        f"report dates to {config.INDEX_FUND_POSITIONS_FILE}"
    )
    return result


def load_index_fund_positions(refresh=False):
    if not refresh and os.path.exists(config.INDEX_FUND_POSITIONS_FILE):
        frame = pd.read_csv(
            config.INDEX_FUND_POSITIONS_FILE,
            parse_dates=["Date", "FilingDate"],
        )
        if not frame.empty:
            return frame
    return build_index_fund_positions(refresh=refresh)


def main():
    parser = argparse.ArgumentParser(
        description="Build free historical NDX index-fund holdings from SEC filings."
    )
    parser.add_argument("--refresh", action="store_true")
    args = parser.parse_args()
    build_index_fund_positions(refresh=args.refresh)


if __name__ == "__main__":
    main()
