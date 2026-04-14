from __future__ import annotations

from pathlib import Path
import sys

from flask import Flask, jsonify, request, send_from_directory

ROOT_DIR = Path(__file__).resolve().parents[1]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from aml_prototype.rss_dashboard import DEFAULT_COMPANY_SYMBOLS, build_dashboard_payload


app = Flask(__name__, static_folder=str(ROOT_DIR), static_url_path="")


@app.get("/")
def index():
    return send_from_directory(ROOT_DIR, "index.html")


@app.get("/app.js")
def frontend_script():
    return send_from_directory(ROOT_DIR, "app.js")


@app.get("/styles.css")
def frontend_styles():
    return send_from_directory(ROOT_DIR, "styles.css")


@app.get("/api/dashboard")
def dashboard():
    requested_companies = request.args.get("companies", "").strip()
    company_limit = min(max(int(request.args.get("limit", 100)), 1), 100)
    per_company_limit = min(max(int(request.args.get("per_company", 5)), 1), 10)
    symbols = None
    if requested_companies:
        symbols = [part.strip().upper() for part in requested_companies.split(",") if part.strip()]
    else:
        symbols = DEFAULT_COMPANY_SYMBOLS[:company_limit]

    try:
        payload = build_dashboard_payload(
            symbols=symbols,
            company_limit=company_limit,
            per_company_limit=per_company_limit,
        )
        return jsonify(payload)
    except Exception as exc:
        return (
            jsonify(
                {
                    "error": str(exc),
                    "hint": (
                        "SEC RSS ingestion needs outbound network access and a compliant SEC_USER_AGENT. "
                        "GraphSAGE live scoring also needs torch and torch_geometric installed."
                    ),
                }
            ),
            500,
        )


if __name__ == "__main__":
    app.run(debug=True, host="0.0.0.0", port=5050)
