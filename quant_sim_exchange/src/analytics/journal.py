"""Aggregate recorded fills across the whole selection, independently of UI pagination."""

NS_PER_SECOND = 1_000_000_000


def summarize_fills(con, where: str, args: list) -> dict:
    aggregates = """COUNT(*) AS fills, MIN(ts_ns) AS first_fill_ns, MAX(ts_ns) AS last_fill_ns,
        COALESCE(SUM(CASE WHEN side='BUY' THEN qty ELSE 0 END),0) AS buy_qty,
        COALESCE(SUM(CASE WHEN side='SELL' THEN qty ELSE 0 END),0) AS sell_qty,
        COALESCE(SUM(CASE WHEN side='BUY' THEN notional_micro ELSE 0 END),0) AS buy_notional_micro,
        COALESCE(SUM(CASE WHEN side='SELL' THEN notional_micro ELSE 0 END),0) AS sell_notional_micro,
        COALESCE(SUM(CASE WHEN side='BUY' THEN fee_micro ELSE 0 END),0) AS buy_fee_micro,
        COALESCE(SUM(CASE WHEN side='SELL' THEN fee_micro ELSE 0 END),0) AS sell_fee_micro"""
    totals = dict(con.execute(f"SELECT {aggregates} FROM journal_events WHERE {where}", args).fetchone())
    by_symbol = [dict(row) for row in con.execute(
        f"SELECT symbol, {aggregates} FROM journal_events WHERE {where} GROUP BY symbol ORDER BY symbol", args)]
    by_account = [dict(row) for row in con.execute(
        f"SELECT account_id, {aggregates} FROM journal_events WHERE {where} GROUP BY account_id ORDER BY account_id", args)]
    span_ns = (totals["last_fill_ns"] or 0) - (totals["first_fill_ns"] or 0)
    bucket_seconds = max(1, span_ns // (80 * NS_PER_SECOND) + 1)
    bucket_ns = bucket_seconds * NS_PER_SECOND
    series = [dict(row) for row in con.execute(
        f"""SELECT (ts_ns / ?)*? AS bucket_start_ns, {aggregates} FROM journal_events
        WHERE {where} GROUP BY bucket_start_ns ORDER BY bucket_start_ns""", [bucket_ns, bucket_ns, *args])]
    for row in [totals, *by_symbol, *by_account, *series]:
        row["turnover_micro"] = row["buy_notional_micro"] + row["sell_notional_micro"]
        row["fee_micro"] = row["buy_fee_micro"] + row["sell_fee_micro"]
        row["buy_outflow_micro"] = row["buy_notional_micro"] + row["buy_fee_micro"]
        row["sell_inflow_micro"] = row["sell_notional_micro"] - row["sell_fee_micro"]
        row["net_cash_flow_micro"] = row["sell_inflow_micro"] - row["buy_outflow_micro"]
    cumulative = {"turnover_micro": 0, "fee_micro": 0, "net_cash_flow_micro": 0}
    for row in series:
        for field in cumulative:
            cumulative[field] += row[field]
            row[f"cumulative_{field}"] = cumulative[field]
    by_symbol.sort(key=lambda row: (-row["turnover_micro"], row["symbol"]))
    return {"totals": totals, "by_symbol": by_symbol, "by_account": by_account,
            "series": series, "bucket_seconds": bucket_seconds}
