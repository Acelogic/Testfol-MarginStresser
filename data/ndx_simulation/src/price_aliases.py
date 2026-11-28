"""Price-history columns for dated constituent symbols.

A constituent keeps its dated symbol for membership and audit purposes, but
its daily prices can live in another column:

* ``PRICE_HISTORY_ALIASES`` covers ticker-only renames of the same listed
  security (the modern Yahoo symbol holds the continuous history) and SEC
  schedule labels that are not the security's own trading symbol. Acquirers
  are deliberately absent: using MSFT for ATVI or AMD for XLNX before the
  acquisition would be a different security and would reintroduce
  survivorship bias.
* ``DATED_PRICE_HISTORY_ALIASES`` covers symbols that a different company
  took over later. Up to ``until`` the constituent's prices live in the
  aliased column; afterwards the symbol's own column (the later company)
  applies. Within the window the symbol's own column is never used.
"""

import pandas as pd

PRICE_HISTORY_ALIASES = {
    "AMWL": "APCC",  # American Power Conversion
    "ANDRX": "ADRX",  # Andrx Group
    "BBRY": "BB",
    "CHRWD": "CHRW",
    "CTRP": "TCOM",
    # Ericsson's ADR traded as ERICY until August 2006, then as ERIC.
    "ERICY": "ERIC",
    "ERTS": "EA",
    "FB": "META",
    "HANS": "MNST",
    "IACI": "IAC",
    "IACID": "IACI",
    "JDSUD": "JDSU",
    # Kmart Holding became Sears Holdings share for share (March 2005);
    # Yahoo's SHLD history starts with Kmart Holding's 2003 listing.
    "KMRT": "SHLD",
    "MCHPP": "MCHP",  # Microchip Technology
    "MERQE": "MERQ",
    "MOLXE": "MOLX",
    # Nextlink renamed itself XO Communications (NXLK -> XOXO) in October 2000.
    "NXLK": "XOXO",
    # NTL traded as NTLID for a month after its 2006 Telewest merger.
    "NTLID": "NTLI",
    "PCLN": "BKNG",
    "RIMM": "BB",
    "SLDC": "EXDS",  # Exodus Communications
    "SYMC": "GEN",
    # TMP Worldwide renamed itself Monster Worldwide in 2003 and moved to the
    # NYSE as MWW in 2008.
    "TMPW": "MWW",
    # USA Interactive became InterActiveCorp (IACI) in June 2003; Yahoo's
    # IACI history matches every 1999-2003 SEC price for USAI.
    "USAI": "IACI",
    "VRTSE": "VRTS",
    "WLTW": "WTW",
}

DATED_PRICE_HISTORY_ALIASES = {
    # Monster Worldwide was an NDX member as MNST until November 2008; Hansen
    # Natural took the symbol as Monster Beverage in January 2012.
    "MNST": ("2011-12-31", "MWW"),
    # SEC schedules label these 2000-2001 holdings with symbols that later
    # belonged to other companies (Abgenix, Networks Associates, PacifiCare,
    # XO Communications).
    "AGTX": ("2006-12-31", "ABGX"),
    "NET": ("2006-12-31", "NETA"),
    "TIVC": ("2006-12-31", "PHSY"),
    "ZM": ("2006-12-31", "XOXO"),
}


def price_history_alias(ticker, when):
    """Return ``(column, exclusive)`` holding ``ticker``'s prices on ``when``.

    ``exclusive`` is True for a dated alias: the symbol's own column belongs
    to another company then and must not be used. Returns ``(None, False)``
    when the symbol's own column applies.
    """
    dated = DATED_PRICE_HISTORY_ALIASES.get(ticker)
    if dated is not None and pd.Timestamp(when) <= pd.Timestamp(dated[0]):
        return dated[1], True
    return PRICE_HISTORY_ALIASES.get(ticker), False


def alias_targets():
    """Every column an alias can point at."""
    targets = set(PRICE_HISTORY_ALIASES.values())
    targets.update(column for _, column in DATED_PRICE_HISTORY_ALIASES.values())
    return targets


def relabel_dated_anchors(anchors):
    """Move SEC anchors of reused symbols to the column of the dated company."""
    if anchors.empty or not DATED_PRICE_HISTORY_ALIASES:
        return anchors
    anchors = anchors.copy()
    for ticker, (until, column) in DATED_PRICE_HISTORY_ALIASES.items():
        rows = anchors["Ticker"].eq(ticker) & (anchors["Date"] <= pd.Timestamp(until))
        anchors.loc[rows, "Ticker"] = column
    return anchors
