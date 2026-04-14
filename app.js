const metricsGrid = document.getElementById("metricsGrid");
const companiesTable = document.getElementById("companiesTable");
const alertsList = document.getElementById("alertsList");
const statusText = document.getElementById("statusText");
const updatedAt = document.getElementById("updatedAt");
const modelStatus = document.getElementById("modelStatus");
const limitInput = document.getElementById("limitInput");
const perCompanyInput = document.getElementById("perCompanyInput");
const refreshButton = document.getElementById("refreshButton");

function formatPct(value) {
  return `${(Number(value || 0) * 100).toFixed(1)}%`;
}

function formatDate(value) {
  if (!value) return "-";
  return new Date(value).toLocaleString();
}

function scoreClass(value) {
  const numeric = Number(value || 0);
  if (numeric >= 0.65) return "pill danger";
  if (numeric >= 0.35) return "pill warn";
  return "pill safe";
}

function renderMetrics(data) {
  const metrics = [
    { label: "Companies", value: data.metrics.companies },
    { label: "Feed Events", value: data.metrics.events },
    { label: "Active Alerts", value: data.metrics.alerts },
    { label: "Peak Risk", value: formatPct(data.metrics.peak_company_risk) },
  ];
  metricsGrid.innerHTML = metrics
    .map(
      (item) => `
        <article class="metric-card">
          <span>${item.label}</span>
          <strong>${item.value}</strong>
        </article>
      `,
    )
    .join("");
}

function renderCompanies(data) {
  companiesTable.innerHTML = data.companies
    .slice(0, 18)
    .map(
      (item) => `
        <tr>
          <td>${item.ticker}</td>
          <td>${item.company_name}</td>
          <td>${item.filing_count}</td>
          <td>${item.latest_form_type}</td>
          <td><span class="${scoreClass(item.ai_illicit_probability)}">${formatPct(item.ai_illicit_probability)}</span></td>
          <td>${formatPct(item.alert_score)}</td>
          <td>${item.risk_reason || "-"}</td>
        </tr>
      `,
    )
    .join("");
}

function renderAlerts(data) {
  alertsList.innerHTML = data.alerts
    .slice(0, 12)
    .map(
      (item) => `
        <a class="alert-card" href="${item.filing_url || "#"}" target="_blank" rel="noreferrer">
          <div class="alert-head">
            <strong>${item.ticker}</strong>
            <span class="${scoreClass(item.event_risk)}">${formatPct(item.event_risk)}</span>
          </div>
          <p>${item.filing_title}</p>
          <div class="alert-reason">${item.risk_reason || ""}</div>
          <div class="alert-meta">${item.form_type} • ${item.published_date}</div>
        </a>
      `,
    )
    .join("");
}

function renderTimeline(data) {
  const svg = document.getElementById("timelineChart");
  const points = data.timeline;
  if (!points.length) {
    svg.innerHTML = "";
    return;
  }
  const width = 640;
  const height = 220;
  const pad = 26;
  const maxY = Math.max(...points.map((point) => Number(point.average_event_risk || 0)), 0.01);
  const stepX = points.length > 1 ? (width - pad * 2) / (points.length - 1) : 0;
  const path = points
    .map((point, index) => {
      const x = pad + index * stepX;
      const y = height - pad - (Number(point.average_event_risk || 0) / maxY) * (height - pad * 2);
      return `${index === 0 ? "M" : "L"}${x},${y}`;
    })
    .join(" ");
  const area = `${path} L${width - pad},${height - pad} L${pad},${height - pad} Z`;
  svg.innerHTML = `
    <defs>
      <linearGradient id="timelineFill" x1="0" x2="0" y1="0" y2="1">
        <stop offset="0%" stop-color="rgba(255,111,97,0.55)" />
        <stop offset="100%" stop-color="rgba(255,111,97,0.04)" />
      </linearGradient>
    </defs>
    <rect x="0" y="0" width="${width}" height="${height}" rx="20" fill="transparent"></rect>
    <path d="${area}" fill="url(#timelineFill)"></path>
    <path d="${path}" fill="none" stroke="#ff6f61" stroke-width="4" stroke-linecap="round"></path>
  `;
}

function renderNetwork(data) {
  const svg = document.getElementById("networkChart");
  const nodes = data.graph.nodes.slice(0, 24);
  const index = new Map(nodes.map((node, idx) => [node.id, idx]));
  const links = data.graph.links.filter((link) => index.has(link.source) && index.has(link.target)).slice(0, 48);
  const width = 640;
  const height = 320;
  const cx = width / 2;
  const cy = height / 2;
  const radius = 110;

  const positioned = nodes.map((node, idx) => {
    const angle = (Math.PI * 2 * idx) / Math.max(nodes.length, 1);
    return {
      ...node,
      x: cx + Math.cos(angle) * (radius + (idx % 3) * 28),
      y: cy + Math.sin(angle) * (radius + (idx % 3) * 28),
    };
  });
  const coords = new Map(positioned.map((node) => [node.id, node]));

  const lines = links
    .map((link) => {
      const source = coords.get(link.source);
      const target = coords.get(link.target);
      return `<line x1="${source.x}" y1="${source.y}" x2="${target.x}" y2="${target.y}" stroke="rgba(255,255,255,0.16)" stroke-width="${Math.min(
        1 + link.weight,
        4,
      )}"></line>`;
    })
    .join("");

  const circles = positioned
    .map(
      (node) => `
        <g>
          <circle cx="${node.x}" cy="${node.y}" r="${10 + node.risk * 18}" fill="rgba(255,111,97,${0.25 + node.risk * 0.65})" stroke="#ffe9d6" stroke-width="1.5"></circle>
          <text x="${node.x}" y="${node.y + 4}" text-anchor="middle">${node.label}</text>
        </g>
      `,
    )
    .join("");

  svg.innerHTML = `${lines}${circles}`;
}

async function loadDashboard() {
  statusText.textContent = "Loading feed";
  const params = new URLSearchParams({
    limit: limitInput.value,
    per_company: perCompanyInput.value,
  });
  try {
    const response = await fetch(`/api/dashboard?${params.toString()}`);
    const data = await response.json();
    if (!response.ok) {
      throw new Error(data.error || "Dashboard request failed");
    }

    statusText.textContent = "Live";
    updatedAt.textContent = formatDate(data.generated_at);
    modelStatus.textContent = data.model.status;
    renderMetrics(data);
    renderCompanies(data);
    renderAlerts(data);
    renderTimeline(data);
    renderNetwork(data);
  } catch (error) {
    statusText.textContent = "Error";
    updatedAt.textContent = "-";
    modelStatus.textContent = "unavailable";
    alertsList.innerHTML = `<div class="empty-state">${error.message}</div>`;
    companiesTable.innerHTML = "";
    metricsGrid.innerHTML = "";
    document.getElementById("timelineChart").innerHTML = "";
    document.getElementById("networkChart").innerHTML = "";
  }
}

refreshButton.addEventListener("click", loadDashboard);
loadDashboard();
setInterval(loadDashboard, 300000);
