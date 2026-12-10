"""Drift check: PSI per monitored feature, per week of the new batch, against the champion's
training window. Alert rule (from rules.yaml): ACT if the last `windows` weeks are all at or
above `psi_act` on any monitored feature; WARN for `psi_warn`; otherwise ok."""
import numpy as np
import pandas as pd


def psi(ref, cur, bins: int = 10) -> float:
    """Population stability index with quantile bins from the reference (Week 12 lab method)."""
    ref = pd.Series(ref).dropna().to_numpy(dtype=float)
    cur = pd.Series(cur).dropna().to_numpy(dtype=float)
    if len(ref) == 0 or len(cur) == 0:
        return float("nan")
    edges = np.unique(np.quantile(ref, np.linspace(0, 1, bins + 1)))
    if len(edges) < 2:
        edges = np.array([ref[0], ref[0]])
    edges[0], edges[-1] = -np.inf, np.inf
    r = np.histogram(ref, edges)[0] / len(ref)
    c = np.histogram(cur, edges)[0] / len(cur)
    r, c = np.clip(r, 1e-4, None), np.clip(c, 1e-4, None)
    return float(np.sum((c - r) * np.log(c / r)))


def weekly_psi(ref: pd.DataFrame, cur: pd.DataFrame, columns: list[str]) -> pd.DataFrame:
    """One row per week of `cur` (weeks start Monday), one column per feature."""
    week = cur["date"].dt.to_period("W-SUN").dt.start_time
    rows = []
    for w, g in cur.groupby(week):
        if len(g) < 200:  # a partial week at a month edge is too small to judge
            continue
        rows.append({"week": w.date().isoformat(), "rows": len(g),
                     **{c: round(psi(ref[c], g[c]), 4) for c in columns}})
    return pd.DataFrame(rows)


def alert(psi_history: list[float], warn: float, act: float, windows: int) -> str:
    last = psi_history[-windows:]
    if len(last) == windows and all(v >= act for v in last):
        return "ACT"
    if len(last) == windows and all(v >= warn for v in last):
        return "WARN"
    return "ok"


def add_engine_temp_excess(ref: pd.DataFrame, cur: pd.DataFrame):
    """Engine temperature minus what the outside temperature explains (line fitted on `ref`).
    Raw engine temperature rises every summer; the excess only moves if the engines change."""
    ok = ref[["ambient_temp_c", "max_engine_temp_c"]].dropna()
    slope, intercept = np.polyfit(ok["ambient_temp_c"], ok["max_engine_temp_c"], 1)
    out = []
    for df in (ref, cur):
        df = df.copy()
        df["engine_temp_excess_c"] = df["max_engine_temp_c"] - (intercept + slope * df["ambient_temp_c"])
        out.append(df)
    return out[0], out[1]


def drift_report(ref: pd.DataFrame, cur: pd.DataFrame, rules: dict) -> dict:
    a = rules["alert"]
    ref, cur = add_engine_temp_excess(ref, cur)
    table = weekly_psi(ref, cur, a["monitored_features"])
    per_feature = {c: alert(table[c].tolist(), a["psi_warn"], a["psi_act"], a["windows"])
                   for c in a["monitored_features"]} if len(table) else {}
    order = {"ok": 0, "WARN": 1, "ACT": 2}
    status = max(per_feature.values(), key=order.get, default="ok")
    worst = table[a["monitored_features"]].max().sort_values(ascending=False) if len(table) else pd.Series()
    return {"status": status,
            "triggered": {c: s for c, s in per_feature.items() if s != "ok"},
            "worst_psi": {c: float(v) for c, v in worst.head(5).items()},
            "weekly": table.to_dict(orient="records")}
