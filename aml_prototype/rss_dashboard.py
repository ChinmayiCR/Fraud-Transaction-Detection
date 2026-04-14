from __future__ import annotations

from dataclasses import dataclass
from datetime import UTC, datetime
import json
import math
import os
from pathlib import Path
import re
from typing import Any
from urllib.parse import urlencode
from urllib.request import Request, urlopen
import xml.etree.ElementTree as ET

import pandas as pd

from aml_prototype.graphsage import (
    compress_node_features,
    load_graphsage_checkpoint,
    score_component_subgraphs,
)


SEC_COMPANY_TICKERS_URL = "https://www.sec.gov/files/company_tickers.json"
SEC_BROWSE_EDGAR_URL = "https://www.sec.gov/cgi-bin/browse-edgar"
DEFAULT_MODEL_PATH = Path(__file__).resolve().parents[1] / "graphsage_elliptic2.pt"
ATOM_NS = {"atom": "http://www.w3.org/2005/Atom"}

DEFAULT_COMPANY_SYMBOLS = [
    "AAPL", "MSFT", "GOOGL", "AMZN", "META", "NVDA", "TSLA", "BRK-B", "JPM", "V",
    "UNH", "XOM", "LLY", "MA", "AVGO", "HD", "PG", "COST", "MRK", "ABBV",
    "PEP", "KO", "BAC", "ADBE", "CRM", "WMT", "NFLX", "AMD", "PFE", "TMO",
    "CSCO", "CVX", "MCD", "ABT", "DHR", "ACN", "INTC", "LIN", "CMCSA", "WFC",
    "ORCL", "TXN", "PM", "DIS", "AMGN", "VZ", "INTU", "CAT", "IBM", "GS",
    "QCOM", "RTX", "NOW", "NKE", "LOW", "BKNG", "UNP", "SPGI", "HON", "COP",
    "BLK", "AMAT", "BA", "MDT", "DE", "SYK", "GE", "ADI", "ISRG", "TJX",
    "PLD", "GILD", "MU", "LRCX", "CB", "MMC", "AXP", "ELV", "TMUS", "C",
    "VRTX", "REGN", "PGR", "SCHW", "SO", "PANW", "DUK", "ADP", "ETN", "FI",
    "MO", "EOG", "TGT", "CL", "MCO", "CI", "SNPS", "CDNS", "APH", "AON",
]

FORM_WEIGHTS = {
    "8-K": 0.95,
    "8-K/A": 0.88,
    "10-Q": 0.72,
    "10-Q/A": 0.78,
    "10-K": 0.68,
    "10-K/A": 0.75,
    "6-K": 0.70,
    "20-F": 0.70,
    "4": 0.82,
    "3": 0.62,
    "5": 0.62,
    "S-1": 0.84,
    "S-3": 0.73,
    "SC 13D": 0.88,
    "SC 13G": 0.64,
    "DEF 14A": 0.45,
}

KEYWORDS = [
    "acquisition",
    "agreement",
    "bankruptcy",
    "board",
    "control",
    "credit",
    "cyber",
    "debt",
    "director",
    "investigation",
    "litigation",
    "material",
    "merger",
    "officer",
    "restructuring",
    "restatement",
    "subpoena",
]

FORM_PATTERN = re.compile(
    r"\b(10-K/A|10-Q/A|8-K/A|10-K|10-Q|8-K|6-K|20-F|DEF 14A|SC 13D|SC 13G|S-1|S-3|13F-HR|4|3|5)\b",
    re.IGNORECASE,
)
ACCESSION_PATTERN = re.compile(r"(\d{10}-\d{2}-\d{6})")


@dataclass
class CompanyFeed:
    ticker: str
    cik: str
    company_name: str
    feed_url: str


def _http_get(url: str) -> bytes:
    user_agent = os.getenv("SEC_USER_AGENT", "FinHackRSSDashboard admin@example.com")
    request = Request(
        url,
        headers={
            "User-Agent": user_agent,
            "Accept": "application/atom+xml, application/xml, application/json, text/xml;q=0.9, */*;q=0.8",
        },
    )
    with urlopen(request, timeout=20) as response:
        return response.read()


def _normalize_symbol(symbol: str) -> str:
    return symbol.upper().replace(".", "-").strip()


def fetch_sec_company_mapping() -> dict[str, dict[str, Any]]:
    payload = json.loads(_http_get(SEC_COMPANY_TICKERS_URL).decode("utf-8"))
    mapping: dict[str, dict[str, Any]] = {}
    for _, item in payload.items():
        ticker = _normalize_symbol(str(item.get("ticker", "")))
        if not ticker:
            continue
        mapping[ticker] = {
            "ticker": ticker,
            "cik": str(item["cik_str"]).zfill(10),
            "company_name": str(item["title"]),
        }
    return mapping


def build_sec_company_feed_url(cik: str, count: int = 10) -> str:
    params = urlencode(
        {
            "action": "getcompany",
            "CIK": cik,
            "owner": "exclude",
            "count": count,
            "output": "atom",
        }
    )
    return f"{SEC_BROWSE_EDGAR_URL}?{params}"


def resolve_company_feeds(symbols: list[str] | None = None, limit: int = 100, count: int = 10) -> list[CompanyFeed]:
    wanted = symbols or DEFAULT_COMPANY_SYMBOLS
    mapping = fetch_sec_company_mapping()
    feeds: list[CompanyFeed] = []
    for symbol in wanted:
        normalized = _normalize_symbol(symbol)
        item = mapping.get(normalized)
        if item is None:
            continue
        feeds.append(
            CompanyFeed(
                ticker=item["ticker"],
                cik=item["cik"],
                company_name=item["company_name"],
                feed_url=build_sec_company_feed_url(item["cik"], count=count),
            )
        )
        if len(feeds) >= limit:
            break
    return feeds


def _first_text(element: ET.Element, path: str) -> str:
    node = element.find(path, ATOM_NS)
    if node is None or node.text is None:
        return ""
    return node.text.strip()


def _entry_link(element: ET.Element) -> str:
    for link in element.findall("atom:link", ATOM_NS):
        href = link.attrib.get("href")
        if href:
            return href
    return ""


def _parse_datetime(value: str) -> datetime:
    candidate = value.strip()
    if candidate.endswith("Z"):
        candidate = candidate[:-1] + "+00:00"
    return datetime.fromisoformat(candidate).astimezone(UTC)


def _extract_form_type(title: str, summary: str) -> str:
    combined = f"{title} {summary}"
    match = FORM_PATTERN.search(combined)
    return match.group(1).upper() if match else "OTHER"


def _extract_accession(text: str) -> str:
    match = ACCESSION_PATTERN.search(text)
    return match.group(1) if match else ""


def fetch_company_feed_entries(company: CompanyFeed, per_company_limit: int = 5) -> list[dict[str, Any]]:
    raw_xml = _http_get(company.feed_url)
    root = ET.fromstring(raw_xml)
    entries: list[dict[str, Any]] = []
    for element in root.findall("atom:entry", ATOM_NS)[:per_company_limit]:
        title = _first_text(element, "atom:title")
        summary = _first_text(element, "atom:summary")
        updated = _first_text(element, "atom:updated") or _first_text(element, "atom:published")
        if not updated:
            continue
        published_at = _parse_datetime(updated)
        link = _entry_link(element)
        accession = _extract_accession(f"{title} {summary} {link}")
        form_type = _extract_form_type(title, summary)
        filing_id = f"{company.ticker}-{accession or published_at.strftime('%Y%m%d%H%M%S')}-{len(entries) + 1}"
        entries.append(
            {
                "filing_id": filing_id,
                "ticker": company.ticker,
                "company_name": company.company_name,
                "cik": company.cik,
                "component_id": company.ticker,
                "feed_url": company.feed_url,
                "filing_title": title,
                "filing_summary": summary,
                "form_type": form_type,
                "accession": accession,
                "filing_url": link,
                "published_at": published_at,
                "published_date": published_at.date().isoformat(),
                "published_hour": int(published_at.hour),
                "published_weekday": int(published_at.weekday()),
            }
        )
    return entries


def collect_rss_transactions(
    symbols: list[str] | None = None,
    company_limit: int = 100,
    per_company_limit: int = 5,
) -> tuple[pd.DataFrame, list[CompanyFeed]]:
    feeds = resolve_company_feeds(symbols=symbols, limit=company_limit, count=max(per_company_limit, 5))
    records: list[dict[str, Any]] = []
    for company in feeds:
        try:
            records.extend(fetch_company_feed_entries(company, per_company_limit=per_company_limit))
        except Exception:
            continue
    frame = pd.DataFrame.from_records(records)
    if frame.empty:
        raise RuntimeError("No SEC RSS entries were returned for the selected companies.")
    frame = frame.sort_values(["ticker", "published_at", "filing_id"]).reset_index(drop=True)
    return frame, feeds


def _hash_token_feature(token: str, buckets: int = 12) -> int:
    return sum(ord(char) for char in token) % buckets


def _build_feature_frame(transactions: pd.DataFrame) -> pd.DataFrame:
    frame = transactions.copy()
    frame["published_at"] = pd.to_datetime(frame["published_at"], utc=True)
    frame["time_step"] = frame["published_at"].dt.dayofyear.astype(int)
    frame["title_len"] = frame["filing_title"].fillna("").str.len()
    frame["summary_len"] = frame["filing_summary"].fillna("").str.len()
    frame["title_digit_count"] = frame["filing_title"].fillna("").str.count(r"\d")
    frame["title_upper_ratio"] = frame["filing_title"].fillna("").apply(
        lambda value: sum(char.isupper() for char in value) / max(len(value), 1)
    )
    frame["is_after_hours"] = ((frame["published_hour"] < 8) | (frame["published_hour"] > 17)).astype(int)
    frame["is_weekend"] = (frame["published_weekday"] >= 5).astype(int)
    frame["form_weight"] = frame["form_type"].map(FORM_WEIGHTS).fillna(0.38)

    frame["sequence_index"] = frame.groupby("ticker").cumcount() + 1
    previous_ts = frame.groupby("ticker")["published_at"].shift(1)
    frame["days_since_previous"] = (
        (frame["published_at"] - previous_ts).dt.total_seconds().div(86400).fillna(30.0).clip(lower=0.0, upper=365.0)
    )
    frame["same_day_filings"] = frame.groupby(["ticker", "published_date"])["filing_id"].transform("count").astype(int)
    frame["same_form_filings"] = frame.groupby(["ticker", "form_type"])["filing_id"].transform("count").astype(int)
    frame["company_filing_count"] = frame.groupby("ticker")["filing_id"].transform("count").astype(int)

    lowered_title = frame["filing_title"].fillna("").str.lower()
    lowered_summary = frame["filing_summary"].fillna("").str.lower()
    combined_text = lowered_title + " " + lowered_summary
    for keyword in KEYWORDS:
        frame[f"kw_{keyword}"] = combined_text.str.contains(keyword, regex=False).astype(int)

    form_dummies = pd.get_dummies(frame["form_type"], prefix="form")
    frame = pd.concat([frame, form_dummies], axis=1)

    token_bucket_totals = {f"token_bucket_{idx}": [] for idx in range(12)}
    for text in combined_text.tolist():
        counts = [0] * 12
        for token in re.findall(r"[a-z]{3,}", text):
            counts[_hash_token_feature(token)] += 1
        for index, value in enumerate(counts):
            token_bucket_totals[f"token_bucket_{index}"].append(value)
    for column, values in token_bucket_totals.items():
        frame[column] = values

    keyword_columns = [column for column in frame.columns if column.startswith("kw_")]
    frame["keyword_intensity"] = frame[keyword_columns].sum(axis=1)
    frame["heuristic_event_risk"] = (
        0.42 * frame["form_weight"]
        + 0.18 * (frame["same_day_filings"].clip(upper=5) / 5.0)
        + 0.14 * (1.0 / frame["days_since_previous"].clip(lower=1.0))
        + 0.16 * (frame["keyword_intensity"].clip(upper=5) / 5.0)
        + 0.10 * frame["is_after_hours"]
    ).clip(0.0, 1.0)
    return frame


def build_company_component_graphs(transactions: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    feature_frame = _build_feature_frame(transactions)
    edges: list[dict[str, str]] = []
    for _, group in feature_frame.sort_values(["ticker", "published_at", "filing_id"]).groupby("ticker"):
        ordered = group["filing_id"].tolist()
        for left, right in zip(ordered, ordered[1:]):
            edges.append({"source": left, "target": right})
    edge_frame = pd.DataFrame(edges, columns=["source", "target"])
    components = (
        feature_frame.groupby(["component_id", "ticker", "company_name"], as_index=False)
        .agg(
            filing_count=("filing_id", "count"),
            last_filed_at=("published_at", "max"),
            avg_heuristic_risk=("heuristic_event_risk", "mean"),
            max_heuristic_risk=("heuristic_event_risk", "max"),
            latest_form_type=("form_type", "last"),
        )
    )
    components["label"] = 0
    return feature_frame, edge_frame, components[["component_id", "label"]], components


def _safe_float(value: Any) -> float:
    if value is None or (isinstance(value, float) and math.isnan(value)):
        return 0.0
    return float(value)


def _build_event_reason(row: pd.Series) -> str:
    reasons: list[str] = []
    form_type = str(row.get("form_type", "OTHER"))
    form_weight = _safe_float(row.get("form_weight", 0.0))
    if form_weight >= 0.85:
        reasons.append(f"{form_type} is treated as a high-impact filing type")
    elif form_weight >= 0.70:
        reasons.append(f"{form_type} carries elevated event weight")

    if int(row.get("same_day_filings", 0)) >= 3:
        reasons.append("multiple same-day filings increased event intensity")

    if _safe_float(row.get("days_since_previous", 999.0)) <= 2.0:
        reasons.append("filings arrived unusually close together")

    if int(row.get("keyword_intensity", 0)) >= 2:
        reasons.append("title and summary contained multiple risk keywords")
    elif int(row.get("keyword_intensity", 0)) == 1:
        reasons.append("text contained a notable risk keyword")

    if int(row.get("is_after_hours", 0)) == 1:
        reasons.append("filed outside normal market hours")

    if not reasons:
        reasons.append("composite event score was elevated versus peers")
    return "; ".join(reasons)


def _build_company_reason(row: pd.Series) -> str:
    reasons: list[str] = []
    if _safe_float(row.get("ai_illicit_probability", 0.0)) >= 0.65:
        reasons.append("company filing graph showed a high structural risk score")
    elif _safe_float(row.get("ai_illicit_probability", 0.0)) >= 0.35:
        reasons.append("company filing graph showed moderate structural risk")

    if _safe_float(row.get("max_heuristic_risk", 0.0)) >= 0.75:
        reasons.append("at least one filing produced a strong event-level alert")
    elif _safe_float(row.get("avg_heuristic_risk", 0.0)) >= 0.55:
        reasons.append("average filing severity stayed elevated across the feed window")

    if int(row.get("filing_count", 0)) >= 5:
        reasons.append("high filing volume increased monitoring priority")

    latest_form = str(row.get("latest_form_type", "OTHER"))
    if latest_form in {"8-K", "8-K/A", "SC 13D", "S-1"}:
        reasons.append(f"latest filing type {latest_form} is treated as high significance")

    if not reasons:
        reasons.append("rank was driven by blended AI and heuristic monitoring signals")
    return "; ".join(reasons)


def score_company_components(
    nodes: pd.DataFrame,
    edges: pd.DataFrame,
    connected_components: pd.DataFrame,
    model_path: str | Path = DEFAULT_MODEL_PATH,
) -> tuple[pd.DataFrame, str]:
    heuristic = (
        nodes.groupby("component_id", as_index=False)
        .agg(
            heuristic_probability=("heuristic_event_risk", "mean"),
            heuristic_peak=("heuristic_event_risk", "max"),
        )
    )
    heuristic["ai_illicit_probability"] = (
        0.65 * heuristic["heuristic_probability"] + 0.35 * heuristic["heuristic_peak"]
    ).clip(0.0, 1.0)
    heuristic["ai_flagged_suspicious"] = (heuristic["ai_illicit_probability"] >= 0.62).astype(int)
    heuristic["ai_risk_level"] = pd.cut(
        heuristic["ai_illicit_probability"],
        bins=[-0.001, 0.35, 0.65, 1.0],
        labels=["Low", "Medium", "High"],
    ).astype(str)
    heuristic["model_source"] = "heuristic_fallback"

    try:
        model, device, architecture = load_graphsage_checkpoint(model_path)
        features, node_ids, _ = compress_node_features(
            nodes=nodes,
            node_id_col="filing_id",
            node_comp_col="component_id",
            pca_dims=int(architecture["input_dim"]),
        )
        scores = score_component_subgraphs(
            model=model,
            device=device,
            nodes=nodes,
            edges=edges,
            connected_components=connected_components,
            features=features,
            node_ids=node_ids,
            node_id_col="filing_id",
            comp_col="component_id",
            node_comp_col="component_id",
            label_col="label",
        )
        scores["model_source"] = "graphsage_elliptic2.pt"
        return scores, "graphsage_live"
    except Exception:
        renamed = heuristic.rename(columns={"component_id": "component_id", "heuristic_probability": "baseline_probability"})
        return renamed, "heuristic_fallback"


def _build_company_relations(transactions: pd.DataFrame, company_scores: pd.DataFrame) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    score_lookup = {
        row["component_id"]: _safe_float(row["ai_illicit_probability"])
        for row in company_scores.to_dict(orient="records")
    }
    nodes = []
    for row in (
        transactions.groupby(["ticker", "company_name"], as_index=False)
        .agg(event_count=("filing_id", "count"), latest_form=("form_type", "last"))
        .to_dict(orient="records")
    ):
        nodes.append(
            {
                "id": row["ticker"],
                "label": row["ticker"],
                "company_name": row["company_name"],
                "event_count": int(row["event_count"]),
                "latest_form": row["latest_form"],
                "risk": round(score_lookup.get(row["ticker"], 0.0), 4),
            }
        )

    links: dict[tuple[str, str], dict[str, Any]] = {}
    related = transactions.groupby(["published_date", "form_type"])["ticker"].apply(lambda values: sorted(set(values))).reset_index()
    for row in related.itertuples(index=False):
        tickers = list(row.ticker)
        if len(tickers) < 2:
            continue
        for index, source in enumerate(tickers):
            for target in tickers[index + 1 :]:
                key = tuple(sorted((source, target)))
                item = links.setdefault(
                    key,
                    {
                        "source": key[0],
                        "target": key[1],
                        "shared_forms": set(),
                        "weight": 0,
                    },
                )
                item["shared_forms"].add(row.form_type)
                item["weight"] += 1

    ordered_links = sorted(links.values(), key=lambda item: item["weight"], reverse=True)[:160]
    serialized_links = [
        {
            "source": item["source"],
            "target": item["target"],
            "weight": item["weight"],
            "shared_forms": ", ".join(sorted(item["shared_forms"]))[:48],
        }
        for item in ordered_links
    ]
    return nodes, serialized_links


def build_dashboard_payload(
    symbols: list[str] | None = None,
    company_limit: int = 100,
    per_company_limit: int = 5,
) -> dict[str, Any]:
    transactions, feeds = collect_rss_transactions(
        symbols=symbols,
        company_limit=company_limit,
        per_company_limit=per_company_limit,
    )
    nodes, edges, connected_components, company_base = build_company_component_graphs(transactions)
    company_scores, model_status = score_company_components(nodes, edges, connected_components)
    merged = company_base.merge(company_scores, on="component_id", how="left")
    merged["ai_illicit_probability"] = merged["ai_illicit_probability"].fillna(merged["avg_heuristic_risk"]).clip(0.0, 1.0)
    merged["ai_flagged_suspicious"] = merged["ai_flagged_suspicious"].fillna(0).astype(int)
    merged["ai_risk_level"] = merged["ai_risk_level"].fillna("Low")
    merged["alert_score"] = (0.55 * merged["ai_illicit_probability"] + 0.45 * merged["max_heuristic_risk"]).clip(0.0, 1.0)
    merged["last_filed_at"] = pd.to_datetime(merged["last_filed_at"], utc=True).dt.strftime("%Y-%m-%dT%H:%M:%SZ")
    merged["risk_reason"] = merged.apply(_build_company_reason, axis=1)
    merged = merged.sort_values(["alert_score", "filing_count"], ascending=[False, False]).reset_index(drop=True)

    timeline = (
        nodes.groupby("published_date", as_index=False)
        .agg(
            filings=("filing_id", "count"),
            average_event_risk=("heuristic_event_risk", "mean"),
        )
        .sort_values("published_date")
    )
    graph_nodes, graph_links = _build_company_relations(transactions, merged)

    alerts = (
        nodes.sort_values(["heuristic_event_risk", "published_at"], ascending=[False, False])
        .head(25)[
            [
                "ticker",
                "company_name",
                "form_type",
                "published_date",
                "heuristic_event_risk",
                "filing_title",
                "filing_url",
            ]
        ]
        .rename(columns={"heuristic_event_risk": "event_risk"})
    )
    alerts["risk_reason"] = alerts.apply(_build_event_reason, axis=1)

    return {
        "generated_at": datetime.now(UTC).isoformat(),
        "source": {
            "type": "sec_rss_atom",
            "company_count_requested": int(company_limit),
            "company_count_resolved": int(len(feeds)),
            "company_count_with_data": int(transactions["ticker"].nunique()),
            "feed_entries_collected": int(len(transactions)),
            "per_company_limit": int(per_company_limit),
        },
        "model": {
            "status": model_status,
            "preferred_checkpoint": str(DEFAULT_MODEL_PATH.name),
            "notes": (
                "GraphSAGE component scoring is used when torch + torch_geometric are available; "
                "otherwise the dashboard falls back to a heuristic risk proxy."
            ),
        },
        "metrics": {
            "companies": int(transactions["ticker"].nunique()),
            "events": int(len(transactions)),
            "alerts": int((merged["alert_score"] >= 0.62).sum()),
            "peak_company_risk": round(_safe_float(merged["alert_score"].max()), 4),
        },
        "companies": merged[
            [
                "ticker",
                "company_name",
                "filing_count",
                "latest_form_type",
                "avg_heuristic_risk",
                "max_heuristic_risk",
                "ai_illicit_probability",
                "ai_risk_level",
                "alert_score",
                "last_filed_at",
                "risk_reason",
            ]
        ]
        .rename(columns={"last_filed_at": "last_filed_at_utc"})
        .to_dict(orient="records"),
        "alerts": alerts.to_dict(orient="records"),
        "timeline": timeline.to_dict(orient="records"),
        "graph": {
            "nodes": graph_nodes,
            "links": graph_links,
        },
    }
