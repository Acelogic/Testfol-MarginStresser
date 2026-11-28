import pandas as pd
import config
import os

_cached_changes = None

def load_changes():
    """Loads and standardizes the changes CSVs (2007+ and pre-2007 deletions)."""
    if not os.path.exists(config.CHANGES_FILE):
        print(f"Warning: Changes file {config.CHANGES_FILE} not found.")
        return pd.DataFrame(columns=['Date', 'Added Ticker', 'Removed Ticker'])

    try:
        frames = [pd.read_csv(config.CHANGES_FILE)]
        pre2007 = getattr(config, "PRE2007_CHANGES_FILE", None)
        if pre2007 and os.path.exists(pre2007):
            frames.append(pd.read_csv(pre2007))
        df = pd.concat(frames, ignore_index=True)
        # Parse Dates (e.g. "December 18, 2023")
        df['Date'] = pd.to_datetime(df['Date'], format="mixed", errors='coerce')
        return df.sort_values('Date', kind='stable').reset_index(drop=True)
    except Exception as e:
        print(f"Error parse changes file: {e}")
        return pd.DataFrame(columns=['Date', 'Added Ticker', 'Removed Ticker'])


def _change_events(changes):
    """Yield ``(date, ticker, is_addition)`` in effective-date order."""
    for _, row in changes.sort_values('Date', kind='stable').iterrows():
        removed, added = row.get('Removed Ticker'), row.get('Added Ticker')
        if pd.notna(removed) and str(removed).strip():
            yield row['Date'], str(removed).strip(), False
        if pd.notna(added) and str(added).strip():
            yield row['Date'], str(added).strip(), True


def membership_after_changes(tickers, date, anchor_date, changes=None):
    """Move a roster observed at ``anchor_date`` to the index on ``date``.

    Pre-2003 rosters are inferred from SEC schedules that can be months away
    from an event, so a member acquired in between would otherwise stay in.
    A ticker whose latest change on or before ``date`` is a deletion is
    dropped; additions between a past anchor and ``date`` are appended, and
    additions between ``date`` and a future anchor are dropped. Returns
    ``(members, added)``.
    """
    if changes is None:
        changes = load_changes()
    date, anchor_date = pd.Timestamp(date), pd.Timestamp(anchor_date)
    members = list(dict.fromkeys(tickers))
    if changes is None or changes.empty:
        return members, []

    status = {}
    added = {}
    first_after = {}
    for when, ticker, is_addition in _change_events(changes):
        if when <= date:
            status[ticker] = is_addition
            if is_addition and when > anchor_date:
                added[ticker] = when
            elif not is_addition:
                added.pop(ticker, None)
        elif when <= anchor_date and ticker not in first_after:
            first_after[ticker] = is_addition
    not_yet_added = {ticker for ticker, is_addition in first_after.items() if is_addition}

    members = [
        ticker
        for ticker in members
        if status.get(ticker, True) and ticker not in not_yet_added
    ]
    present = set(members)
    new = [ticker for ticker in added if ticker not in present]
    return members + new, new

def get_changes_between(start_date, end_date):
    """
    Returns DataFrame of changes strictly AFTER start_date and up to (inclusive) end_date.
    start_date/end_date can be strings or Datetime.
    """
    global _cached_changes
    if _cached_changes is None:
        _cached_changes = load_changes()
    
    if _cached_changes.empty:
        return _cached_changes
        
    start_dt = pd.to_datetime(start_date)
    end_dt = pd.to_datetime(end_date)
    
    # Filter: Changes occurring WITHIN the holding period.
    # If change is on Start Date, we assume the Filing took care of it (or it's the rebal date).
    mask = (_cached_changes['Date'] > start_dt) & (_cached_changes['Date'] <= end_dt)
    return _cached_changes[mask]

def get_replacement_map(start_date, end_date):
    """
    Returns a dictionary mapping {RemovedTicker: AddedTicker} for the period.
    Useful for simple force-swap logic.
    """
    changes = get_changes_between(start_date, end_date)
    if changes.empty:
        return {}
        
    # We prioritize the LATEST change if multiple happen? 
    # Or just mapping.
    # Note: Added Ticker might be empty formatting! 
    # In CSV: "Added Ticker","Removed Ticker"
    # If "Added Ticker" is NaN, it's a deletion without direct replacement (or filler).
    
    replacements = {}
    for _, row in changes.iterrows():
        removed = row.get('Removed Ticker')
        added = row.get('Added Ticker')
        
        if pd.notna(removed) and pd.notna(added):
            replacements[removed] = added
            
    return replacements
