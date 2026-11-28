from pathlib import Path
import importlib.util
import sys


ROOT = Path(__file__).parents[1]
NDX_SRC = ROOT / "data" / "ndx_simulation" / "src"
sys.path.insert(0, str(NDX_SRC))

import official_index_data  # noqa: E402

SPEC = importlib.util.spec_from_file_location(
    "download_official_membership",
    ROOT / "data" / "ndx_simulation" / "scripts" / "download_official_membership.py",
)
download_official_membership = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(download_official_membership)


def test_pending_removal_marker_is_the_same_member():
    # Nasdaq lists a member that stopped trading but is not yet deleted as "$TICKER$".
    assert official_index_data.normalize_member_symbols(["AAPL", "$WBD$", "MSFT", ""]) == [
        "AAPL",
        "WBD",
        "MSFT",
    ]


def test_downloader_keeps_names_aligned_after_normalizing():
    tickers, names = download_official_membership.normalize_members(
        ["AAPL", "$ESRX$", "ESRX", "MSFT"],
        ["APPLE INC.", "EXPRESS SCRIPTS", "EXPRESS SCRIPTS", "MICROSOFT CORP"],
    )

    assert tickers == ["AAPL", "ESRX", "MSFT"]
    assert names == ["APPLE INC.", "EXPRESS SCRIPTS", "MICROSOFT CORP"]
