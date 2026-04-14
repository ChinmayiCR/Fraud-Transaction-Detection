# SEC RSS transaction-style monitoring for 100 companies

This prototype helps a financial intelligence unit detect suspicious blockchain transaction networks rather than focusing on a single wallet. It is designed for hackathon delivery: practical, explainable, and easy to demo with either the Elliptic transaction dataset or a built-in synthetic laundering case.

## What it does

- Detects suspicious transaction networks using graph analytics, rule-based indicators, and a lightweight anomaly score.
- Highlights laundering-style behaviors such as:
  - unusual fund splitting
  - repeated movement across connected wallets
  - suspicious entry-and-exit flows
  - sudden structural change in transaction activity over time
- Produces an investigator-friendly dashboard with:
  - top suspicious nodes and network clusters
  - per-node risk explanations
  - time-step risk trends
  - a sample trace of possible laundering flows

## Why this matches the judging criteria

This prototype maps directly to the case objective:

- `Prototype detection tool`: implemented as a Python analytics pipeline plus a Streamlit dashboard
- `Dashboard or visualization`: network graph, top risk table, time trend charts, cluster drill-down
- `Methodology and business value`: documented in this README and reflected in model outputs
- `Sample case demonstration`: built-in synthetic laundering scenario
- `Recommendations for FIU use`: included below

## Reference alignment

This implementation takes inspiration from:

- The Elliptic transaction graph setup, where transactions form nodes and fund flows form edges.
- Gupta, Krishnamurthy, and Sadler, *Eclipse Attack Detection on a Blockchain Network as a Non-Parametric Change Detection Problem* ([arXiv:2404.00538](https://arxiv.org/abs/2404.00538)).

The paper is not an AML paper, but one idea transfers well to this problem: monitor an evolving blockchain graph and detect statistically unusual structural changes over time. In this prototype, we adapt that idea using a simple projection-and-shift score over time steps to flag abnormal transaction-network behavior.

This codebase now also includes lightweight GraphSAGE training paths for both the standard Elliptic transaction graph and Elliptic2 reduced subgraphs. The default workflow uses the standard Elliptic files and all available transaction nodes and edges.

## Dataset support

The app supports two modes:

1. `Synthetic demo mode`
   - No external download needed
   - Generates a small scenario with normal traffic plus suspicious splitting, layering, and exit behavior

2. `Elliptic dataset mode`
   - Expects the common CSV files from the Kaggle Elliptic transaction dataset in one folder:
     - `elliptic_txs_features.csv`
     - `elliptic_txs_edgelist.csv`
     - `elliptic_txs_classes.csv`

The Elliptic transaction graph is widely documented as having about 203,769 transaction nodes, 234,355 edges, 166 node features, and severe class imbalance, with only a small minority labelled illicit. That makes explainable ranking and graph investigation especially important.

3. `Elliptic GraphSAGE mode`
   - Expects:
     - `elliptic_txs_features.csv`
     - `elliptic_txs_edgelist.csv`
     - `elliptic_txs_classes.csv`
   - Trains a lightweight GraphSAGE classifier on labeled ego-graphs built from the real Elliptic transaction graph

4. `Elliptic2 reduced GraphSAGE mode`
   - Expects:
     - `nodes.csv`
     - `edges.csv`
     - `connected_components.csv`
   - Applies dataset reduction before training:
     - keep only labeled subgraph nodes and edges
     - undersample licit subgraphs to a configurable ratio
     - compress node features with PCA
     - train GraphSAGE on reduced component graphs

## Prototype design

### 1. Data ingestion

For Elliptic-style data:

- Each transaction is a node
- Each directed edge is a movement of value from one transaction to another
- The first feature column is treated as the transaction `time_step`
- Labels are mapped to `licit`, `illicit`, or `unknown`

### 2. Engineered risk indicators

The tool builds node-level and cluster-level indicators:

- `split_score`
  - Flags fan-out behavior where one node disperses value toward many downstream nodes
- `layering_score`
  - Flags repeated pass-through behavior across short chains and dense local neighborhoods
- `entry_exit_score`
  - Flags nodes that behave like suspicious entry points or fast cash-out exits
- `burst_score`
  - Flags local anomalies using a lightweight isolation model on graph features
- `change_score`
  - Flags time steps whose projected graph summary shifts sharply from recent history

### 3. Risk scoring

Each node receives:

- a composite `risk_score`
- a `risk_level`
- an explanation built from the strongest triggered indicators

### 4. Visualization

The dashboard shows:

- top suspicious transactions
- suspicious time steps
- a subgraph around selected high-risk nodes
- traceable paths from suspicious sources to suspicious exits

## Local setup for Linux

```bash
cd Fraud-Transactions-Detection
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

## Run the dashboard

```bash
cd Fraud-Transactions-Detection
streamlit run app.py
```

## Run the CLI analysis

Synthetic demo:

```bash
cd Fraud-Transactions-Detection
python3 run_analysis.py --mode synthetic
```

## Train the lightweight GraphSAGE model

The default training workflow uses the standard Elliptic transaction files with no dataset reduction.

Core Python dependencies:

```bash
cd Fraud-Transaction-Detection
source .venv/bin/activate
pip install torch torch_geometric
```

## Export a Power BI workbook

This export is designed for a government-style monitoring dashboard. It combines:

- real-time transaction monitoring fields
- rule-based risk controls
- AI-based GraphSAGE suspiciousness scores
- network case summaries for investigator review

## Vercel live RSS dashboard

This repo now includes a Vercel-ready dashboard that pulls live SEC Atom/RSS filing feeds for up to 100 companies, converts the feed entries into transaction-style graph events, and ranks company components with `graphsage_elliptic2.pt` when the PyTorch + PyG stack is available.

Files added for this flow:

- `api/dashboard.py` — Flask API endpoint for Vercel
- `aml_prototype/rss_dashboard.py` — SEC RSS ingestion, feature engineering, graph building, and GraphSAGE scoring
- `index.html`, `app.js`, `styles.css` — browser dashboard frontend
- `vercel.json` — Vercel route wiring

### How the RSS flow works

- Pull official SEC company metadata from `https://www.sec.gov/files/company_tickers.json`
- Build per-company EDGAR Atom feed URLs
- Ingest the latest filing entries for 100 tickers
- Convert each filing into a graph node with timing, filing-type, and text-derived risk features
- Build one graph component per company
- Score each company component with `graphsage_elliptic2.pt` when ML dependencies are installed
- Fall back to a heuristic risk proxy when serverless ML dependencies are unavailable

### Local run for the Vercel dashboard

```bash
cd Fraud-Transaction-Detection
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
export SEC_USER_AGENT="FinHackRSSDashboard your-email@example.com"
python3 api/dashboard.py
```

Then open [http://127.0.0.1:5000](http://127.0.0.1:5000).

This is now a one-command local dashboard because the Flask app serves both:

- `/` for the live frontend
- `/api/dashboard` for the SEC RSS + GraphSAGE-backed data API

### Deploy on Vercel

1. Import the repo into Vercel.
2. Set `SEC_USER_AGENT` as an environment variable with a real contact email, per SEC fair-access guidance.
3. Deploy the project.

Important deployment note:

- The dashboard is fully Vercel-ready for SEC RSS ingestion and visualization.
- Live GraphSAGE scoring on Vercel may require a custom deployment strategy because `torch` and `torch_geometric` are heavy serverless dependencies.
- The API already degrades safely to a heuristic scorer if those ML packages are not present, while still preferring `graphsage_elliptic2.pt` whenever available.


Workbook sheets:

- `Transactions`: row-level monitoring dataset for Power BI visuals
- `Risk_Summary`: headline KPIs
- `AI_Alerts`: top AI-driven alerts
- `Network_Cases`: suspicious network or case-level summaries
- `Data_Dictionary`: field descriptions and dataset caveats


Available modes:

- `labeled`: keep only labeled transactions
- `time`: keep only selected time steps
- `neighborhood`: keep illicit seed transactions and their neighbors
- `hybrid`: best demo mode, combining suspicious-neighborhood coverage with a smaller time slice

Then run the detector against the compact folder:

```bash
cd /Users/chinmayi/Documents/Playground/aml_blockchain_prototype
source .venv/bin/activate
python3 run_analysis.py --mode elliptic --data-dir /path/to/compact-elliptic
```

## Suggested presentation storyline

1. Problem
   - AI-assisted laundering uses many wallets, small transfers, and realistic activity to hide illicit flows.
2. Approach
   - Model the blockchain as a transaction graph.
   - Score suspicious network behaviors, not just isolated nodes.
   - Add time-based change detection to catch evolving laundering campaigns.
3. Demo
   - Show top suspicious nodes.
   - Open the network view.
   - Trace a suspicious split-layer-exit pattern.
4. Business value
   - Faster triage for analysts
   - Better explainability than black-box-only models
   - More realistic for FIU workflows because it surfaces networks and rationale
5. Future improvements
   - entity resolution across wallets and exchanges
   - better amount-aware features
   - graph neural networks or temporal graph learning
   - sanctions, mixer, and bridge enrichment
   - case-management integration

## Real-world FIU recommendations

- Combine this with off-chain intelligence such as exchange attribution, sanctions lists, and case history.
- Add investigator feedback loops so analyst confirmations improve future rankings.
- Move from node scoring to case scoring by clustering suspicious subnetworks into alert bundles.
- Track cross-chain flows, mixers, bridges, and stablecoin routes.
- Add stronger temporal graph models once labeled data and infrastructure are available.

## Files

- `app.py`: Streamlit dashboard
- `make_compact_elliptic.py`: compact subset builder for the Elliptic CSVs
- `run_analysis.py`: CLI runner
- `export_powerbi.py`: Power BI workbook generator using the Elliptic dataset and GraphSAGE
- `aml_prototype/data.py`: dataset loading and synthetic demo generation
- `aml_prototype/detector.py`: feature engineering, scoring, and explanations
- `aml_prototype/graphsage.py`: GraphSAGE training and inference pipeline
- `aml_prototype/reporting.py`: Power BI reporting and workbook export helpers
- `aml_prototype/visuals.py`: graph extraction and plotting helpers
- `train_graphsage.py`: GraphSAGE training entrypoint for Elliptic2 component data
