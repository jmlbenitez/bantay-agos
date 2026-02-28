"""
DPWH Flood Control Project Analyzer — Bantay Agos National Tracker
GenAI Demo (Output 2: POC) for AIM MDA205
Author: Javi Benitez | 3rd District, Negros Occidental

Chain: User Query → Data Filtering/Analysis (Classical ML) → GenAI Briefing (Claude)
"""

import streamlit as st
import pandas as pd
import numpy as np
import json
import re
from datetime import datetime

# ─────────────────────────────────────────────
# PAGE CONFIG
# ─────────────────────────────────────────────
st.set_page_config(
    page_title="Bantay Agos National Tracker",
    page_icon="🌊",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown("""
<style>
    .main-header {
        font-size: 1.8rem;
        font-weight: 700;
        color: #1a365d;
        margin-bottom: 0.1rem;
    }
    .sub-header {
        font-size: 0.95rem;
        color: #4a5568;
        margin-bottom: 1rem;
    }
    .chain-step {
        background: #edf2f7;
        border-radius: 8px;
        padding: 0.6rem 1rem;
        margin: 0.3rem 0;
        font-size: 0.85rem;
    }
    .data-context {
        background: #f0fff4;
        border-left: 3px solid #38a169;
        padding: 0.8rem 1rem;
        border-radius: 0 6px 6px 0;
        font-size: 0.85rem;
        margin: 0.5rem 0;
    }
</style>
""", unsafe_allow_html=True)


# ─────────────────────────────────────────────
# DATA LOADING & CLEANING
# ─────────────────────────────────────────────
@st.cache_data
def load_data():
    df = pd.read_csv("FLOOD_CONTROLin.csv")
    for col in ["ApprovedBudgetForContract", "ContractCost"]:
        df[col] = pd.to_numeric(df[col].astype(str).str.replace(",", ""), errors="coerce")
    df["StartDate_parsed"] = pd.to_datetime(df["StartDate"], format="mixed", errors="coerce")
    df["CompletionDate_parsed"] = pd.to_datetime(df["ActualCompletionDate"], format="mixed", errors="coerce")
    df["Duration_days"] = (df["CompletionDate_parsed"] - df["StartDate_parsed"]).dt.days
    df["CostVariance"] = df["ContractCost"] - df["ApprovedBudgetForContract"]
    df["CostVariancePct"] = (df["CostVariance"] / df["ApprovedBudgetForContract"] * 100).round(2)
    return df

df = load_data()


# ─────────────────────────────────────────────
# ANALYSIS ENGINE
# ─────────────────────────────────────────────
def compute_analysis(filtered_df):
    """Classical ML component: compute metrics and risk flags."""
    if len(filtered_df) == 0:
        return {"project_count": 0, "empty": True}

    a = {}
    a["empty"] = False
    a["project_count"] = len(filtered_df)
    a["total_budget"] = filtered_df["ApprovedBudgetForContract"].sum()
    a["total_cost"] = filtered_df["ContractCost"].sum()
    a["avg_budget"] = filtered_df["ApprovedBudgetForContract"].mean()
    a["median_budget"] = filtered_df["ApprovedBudgetForContract"].median()
    a["avg_cost_variance_pct"] = filtered_df["CostVariancePct"].mean()

    overruns = filtered_df[filtered_df["CostVariancePct"] > 0]
    a["overrun_count"] = len(overruns)
    a["overrun_pct"] = (len(overruns) / len(filtered_df) * 100) if len(filtered_df) > 0 else 0

    savings = filtered_df[filtered_df["CostVariancePct"] < -5]
    a["total_savings"] = abs(savings["CostVariance"].sum()) if len(savings) > 0 else 0

    valid_dur = filtered_df[filtered_df["Duration_days"].notna() & (filtered_df["Duration_days"] > 0)]
    a["avg_duration_days"] = valid_dur["Duration_days"].mean() if len(valid_dur) > 0 else None
    a["median_duration_days"] = valid_dur["Duration_days"].median() if len(valid_dur) > 0 else None
    a["long_project_count"] = len(valid_dur[valid_dur["Duration_days"] > 365]) if len(valid_dur) > 0 else 0

    contractor_counts = filtered_df["Contractor"].value_counts()
    a["unique_contractors"] = len(contractor_counts)
    a["top_contractor"] = contractor_counts.index[0] if len(contractor_counts) > 0 else "N/A"
    a["top_contractor_count"] = int(contractor_counts.iloc[0]) if len(contractor_counts) > 0 else 0
    a["top_contractor_share"] = (contractor_counts.iloc[0] / len(filtered_df) * 100) if len(contractor_counts) > 0 else 0
    a["top3_contractor_share"] = (contractor_counts.head(3).sum() / len(filtered_df) * 100) if len(contractor_counts) > 0 else 0
    a["top5_contractors"] = contractor_counts.head(5).to_dict()

    a["work_types"] = filtered_df["TypeOfWork"].value_counts().head(6).to_dict()
    a["funding_years"] = filtered_df["FundingYear"].value_counts().sort_index().to_dict()
    a["budget_by_year"] = filtered_df.groupby("FundingYear")["ApprovedBudgetForContract"].sum().to_dict()

    a["by_province"] = filtered_df["Province"].value_counts().head(10).to_dict()
    a["by_district"] = filtered_df["LegislativeDistrict"].value_counts().head(10).to_dict()
    a["by_municipality"] = filtered_df["Municipality"].value_counts().head(10).to_dict() if filtered_df["Municipality"].notna().any() else {}

    # Risk flags
    risks = []
    if a["top3_contractor_share"] > 60:
        risks.append({"level": "HIGH", "cat": "Contractor Concentration", "detail": f"Top 3 contractors hold {a['top3_contractor_share']:.0f}% of projects."})
    elif a["top3_contractor_share"] > 40:
        risks.append({"level": "MEDIUM", "cat": "Contractor Concentration", "detail": f"Top 3 contractors hold {a['top3_contractor_share']:.0f}% of projects."})
    if a["overrun_pct"] > 20:
        risks.append({"level": "HIGH", "cat": "Cost Overruns", "detail": f"{a['overrun_pct']:.0f}% of projects exceeded approved budget."})
    if a["long_project_count"] > 0 and len(valid_dur) > 0:
        pct_long = a["long_project_count"] / len(valid_dur) * 100
        if pct_long > 10:
            risks.append({"level": "MEDIUM", "cat": "Delayed Completion", "detail": f"{a['long_project_count']} projects ({pct_long:.0f}%) took over 1 year."})
    if a["unique_contractors"] < 5 and a["project_count"] > 20:
        risks.append({"level": "MEDIUM", "cat": "Limited Contractor Pool", "detail": f"Only {a['unique_contractors']} contractors for {a['project_count']} projects."})
    a["risks"] = risks
    return a


# ─────────────────────────────────────────────
# CHAT: QUERY PARSER
# ─────────────────────────────────────────────
def parse_query(query, df):
    """Parse natural language query into filters."""
    query_lower = query.lower()
    filtered = df.copy()
    filters_applied = []

    # Island
    for island in ["luzon", "visayas", "mindanao"]:
        if island in query_lower:
            filtered = filtered[filtered["MainIsland"].str.lower() == island]
            filters_applied.append(f"Island: {island.title()}")
            break

    # Province (check BEFORE region to avoid false matches like "negros occidental" hitting "region i")
    # But skip multi-word region names that contain province names (e.g. "cagayan valley" should be region, not province)
    multi_word_regions = {"cagayan valley", "davao region", "ilocos region", "bicol region"}
    is_region_phrase = any(rp in query_lower for rp in multi_word_regions)

    province_map = {p.lower(): p for p in df["Province"].unique()}
    province_matched = False
    if not is_region_phrase:
        for key, val in sorted(province_map.items(), key=lambda x: -len(x[0])):
            if key in query_lower:
                filtered = filtered[filtered["Province"] == val]
                filters_applied.append(f"Province: {val}")
                province_matched = True
                break

    # Region
    region_named = {
        "ncr": "National Capital Region", "national capital region": "National Capital Region",
        "car": "Cordillera Administrative Region", "cordillera": "Cordillera Administrative Region",
        "calabarzon": "Region IV-A", "mimaropa": "Region IV-B",
        "western visayas": "Region VI", "central visayas": "Region VII",
        "eastern visayas": "Region VIII", "zamboanga peninsula": "Region IX",
        "northern mindanao": "Region X", "davao region": "Region XI",
        "soccsksargen": "Region XII", "caraga": "Region XIII",
        "ilocos region": "Region I", "cagayan valley": "Region II",
        "central luzon": "Region III", "bicol region": "Region V",
    }
    for r in df["Region"].unique():
        region_named[r.lower()] = r

    # Short codes that are safe (won't false-match inside other words)
    safe_short_codes = {"ncr": "National Capital Region", "car": "Cordillera Administrative Region"}

    if not province_matched:
        matched_region = False
        # First try longer names (4+ chars)
        for key, val in sorted(region_named.items(), key=lambda x: -len(x[0])):
            if len(key) <= 3:
                continue
            if key in query_lower:
                filtered = filtered[filtered["Region"] == val]
                filters_applied.append(f"Region: {val}")
                matched_region = True
                break

        # Then try safe short codes with word boundary check
        if not matched_region:
            for code, region_val in safe_short_codes.items():
                if re.search(r'\b' + code + r'\b', query_lower):
                    filtered = filtered[filtered["Region"] == region_val]
                    filters_applied.append(f"Region: {region_val}")
                    matched_region = True
                    break

        # Finally try explicit "region X" patterns
        if not matched_region:
            region_pattern = re.search(r"region\s+(i{1,3}|iv|v|vi{1,3}|ix|x{1,3}|xi{1,3}|xiii)(?:-[ab])?\b", query_lower)
            if region_pattern:
                full = region_pattern.group(0)
                for r in df["Region"].unique():
                    if r.lower() == full:
                        filtered = filtered[filtered["Region"] == r]
                        filters_applied.append(f"Region: {r}")
                        break

    # District
    dist_patterns = [
        (r"(\d+)\s*(st|nd|rd|th)\s*district", None),
        (r"first\s*district", "1"), (r"second\s*district", "2"),
        (r"third\s*district", "3"), (r"fourth\s*district", "4"),
        (r"fifth\s*district", "5"), (r"sixth\s*district", "6"),
    ]
    for pattern, fixed_num in dist_patterns:
        match = re.search(pattern, query_lower)
        if match:
            num = fixed_num or match.group(1)
            ordinal = {"1": "FIRST", "2": "SECOND", "3": "THIRD", "4": "FOURTH", "5": "FIFTH", "6": "SIXTH"}.get(num, "")
            if ordinal:
                dist_match = filtered[filtered["LegislativeDistrict"].str.contains(ordinal, case=False, na=False)]
                if len(dist_match) > 0:
                    filtered = dist_match
                    filters_applied.append(f"District: {ordinal.title()}")
            break

    # Funding year
    year_match = re.findall(r"\b(201[89]|202[0-5])\b", query_lower)
    if year_match:
        years = [int(y) for y in year_match]
        if len(years) == 1:
            filtered = filtered[filtered["FundingYear"] == years[0]]
            filters_applied.append(f"FY: {years[0]}")
        else:
            filtered = filtered[(filtered["FundingYear"] >= min(years)) & (filtered["FundingYear"] <= max(years))]
            filters_applied.append(f"FY: {min(years)}-{max(years)}")

    # Budget
    budget_match = re.search(r"(?:budget|cost|over|above|more than|exceeding)\s*(?:php|₱)?\s*([\d,.]+)\s*(million|billion|m|b)?", query_lower)
    if budget_match:
        amount = float(budget_match.group(1).replace(",", ""))
        unit = (budget_match.group(2) or "").lower()
        if unit in ["billion", "b"]: amount *= 1e9
        elif unit in ["million", "m"]: amount *= 1e6
        filtered = filtered[filtered["ApprovedBudgetForContract"] >= amount]
        filters_applied.append(f"Budget >= PHP {amount:,.0f}")

    # Work type
    for kw, wt in {"flood mitigation": "Flood Mitigation", "revetment": "Revetment", "slope protection": "Slope Protection", "drainage": "Drainage", "dike": "Dike"}.items():
        if kw in query_lower:
            filtered = filtered[filtered["TypeOfWork"].str.contains(wt, case=False, na=False)]
            filters_applied.append(f"Type: {wt}")
            break

    filter_desc = " | ".join(filters_applied) if filters_applied else "Nationwide (no specific filters detected)"
    return filtered, filter_desc


# ─────────────────────────────────────────────
# GENAI: PROMPT & API
# ─────────────────────────────────────────────
def build_prompt(user_query, analysis, filter_desc):
    if analysis.get("empty"):
        return f"""The user asked: "{user_query}"
After filtering the DPWH Flood Control dataset, NO projects matched.
Filters applied: {filter_desc}
Respond helpfully: explain no projects found, suggest broader filters.
Dataset covers {len(df):,} projects, 84 provinces, FY 2018-2025. Under 200 words."""

    data_context = f"""FILTERS: {filter_desc}
PROJECTS: {analysis['project_count']:,}
TOTAL BUDGET: PHP {analysis['total_budget']:,.0f}
TOTAL COST: PHP {analysis['total_cost']:,.0f}
AVG BUDGET: PHP {analysis['avg_budget']:,.0f} | MEDIAN: PHP {analysis['median_budget']:,.0f}
COST VARIANCE (avg): {analysis['avg_cost_variance_pct']:.1f}%
OVER BUDGET: {analysis['overrun_count']} ({analysis['overrun_pct']:.0f}%)
SAVINGS: PHP {analysis['total_savings']:,.0f}
AVG DURATION: {f"{analysis['avg_duration_days']:.0f}d" if analysis['avg_duration_days'] else 'N/A'} | MEDIAN: {f"{analysis['median_duration_days']:.0f}d" if analysis['median_duration_days'] else 'N/A'}
OVER 1 YEAR: {analysis['long_project_count']}
CONTRACTORS: {analysis['unique_contractors']} unique
TOP: {analysis['top_contractor']} ({analysis['top_contractor_share']:.0f}%, {analysis['top_contractor_count']} projects)
TOP 3 SHARE: {analysis['top3_contractor_share']:.0f}%
TOP 5: {json.dumps(analysis['top5_contractors'])}
BY YEAR: {json.dumps(analysis['funding_years'])}
BUDGET/YEAR (M): {json.dumps({str(k): round(v/1e6,1) for k,v in analysis['budget_by_year'].items()})}
WORK TYPES: {json.dumps(analysis['work_types'])}
PROVINCES: {json.dumps(analysis['by_province'])}
DISTRICTS: {json.dumps(analysis['by_district'])}
MUNICIPALITIES: {json.dumps(analysis['by_municipality'])}
RISKS: {json.dumps([f"{r['level']}: {r['cat']} - {r['detail']}" for r in analysis['risks']]) if analysis['risks'] else 'None'}"""

    return f"""You are BantAI, an AI analyst for DPWH Flood Control data, supporting Philippine legislators, engineers, and LGU officials.

USER QUERY: "{user_query}"

DATA CONTEXT:
{data_context}

RULES:
1. Answer using ONLY data above. Do NOT invent figures.
2. Lead with the answer, then supporting detail.
3. Reference specific numbers.
4. Include 2-3 recommendations if relevant.
5. Under 400 words. Active voice. Professional but accessible.
6. Use **bold** for key figures, bullets for lists."""


def call_claude(prompt, api_key):
    import urllib.request
    payload = json.dumps({
        "model": "claude-sonnet-4-20250514",
        "max_tokens": 1000,
        "temperature": 0.3,
        "messages": [{"role": "user", "content": prompt}],
    })
    req = urllib.request.Request(
        "https://api.anthropic.com/v1/messages",
        data=payload.encode("utf-8"),
        headers={"Content-Type": "application/json", "x-api-key": api_key, "anthropic-version": "2023-06-01"},
        method="POST",
    )
    try:
        with urllib.request.urlopen(req, timeout=30) as resp:
            data = json.loads(resp.read().decode("utf-8"))
            return data["content"][0]["text"], None
    except Exception as e:
        return None, str(e)


def generate_fallback(analysis, filter_desc):
    if analysis.get("empty"):
        return (f"**No projects found** for: {filter_desc}.\n\nThe dataset covers {len(df):,} projects "
                f"across 84 provinces (FY 2018-2025). Try a broader query.")
    parts = [f"**{filter_desc}**\n"]
    parts.append(f"**{analysis['project_count']:,} projects** | Budget: **PHP {analysis['total_budget']/1e6:,.1f}M** | Cost: PHP {analysis['total_cost']/1e6:,.1f}M")
    parts.append(f"\n**Budget:** Avg variance {analysis['avg_cost_variance_pct']:.1f}%. {analysis['overrun_count']} projects ({analysis['overrun_pct']:.0f}%) over budget.")
    if analysis["avg_duration_days"]:
        parts.append(f"\n**Timelines:** Avg {analysis['avg_duration_days']:.0f} days (median {analysis['median_duration_days']:.0f}). {analysis['long_project_count']} projects over 1 year.")
    parts.append(f"\n**Contractors:** {analysis['unique_contractors']} unique. Top: {analysis['top_contractor'][:50]} ({analysis['top_contractor_share']:.0f}%). Top 3 share: {analysis['top3_contractor_share']:.0f}%.")
    if analysis["risks"]:
        parts.append("\n**Risk flags:**")
        for r in analysis["risks"]:
            icon = "🔴" if r["level"] == "HIGH" else "🟡"
            parts.append(f"- {icon} **{r['cat']}**: {r['detail']}")
    parts.append("\n**Recommendations:**")
    if analysis["top3_contractor_share"] > 40:
        parts.append("- Review procurement to encourage broader contractor participation.")
    if analysis["overrun_pct"] > 10:
        parts.append("- Strengthen budget estimation and contract oversight.")
    if analysis["long_project_count"] > 0:
        parts.append("- Investigate causes of projects exceeding 1-year timelines.")
    parts.append("- Cross-reference with flood hazard maps for coverage gap analysis.")
    return "\n".join(parts)


# ─────────────────────────────────────────────
# SIDEBAR
# ─────────────────────────────────────────────
with st.sidebar:
    st.markdown("### 🌊 Bantay Agos Tracker")
    st.markdown("**BantAI** | AIM MDA205")
    st.divider()

    # API key
    # API key: read from Streamlit Secrets first, fallback to manual input
    secrets_key = st.secrets.get("ANTHROPIC_API_KEY", "") if hasattr(st, "secrets") else ""
    if secrets_key:
        api_key = secrets_key
        st.success("API key loaded", icon="✅")
    else:
        api_key = st.text_input("Anthropic API Key", type="password", placeholder="sk-ant-...",
                                help="For live AI briefings. Leave blank for rule-based fallback.")
    st.divider()

    # Dashboard filters
    st.markdown("#### 📊 Dashboard Filters")
    islands = ["All"] + sorted(df["MainIsland"].unique().tolist())
    sel_island = st.selectbox("Island Group", islands)

    if sel_island != "All":
        region_opts = sorted(df[df["MainIsland"] == sel_island]["Region"].unique().tolist())
    else:
        region_opts = sorted(df["Region"].unique().tolist())
    sel_region = st.selectbox("Region", ["All"] + region_opts)

    if sel_region != "All":
        prov_opts = sorted(df[df["Region"] == sel_region]["Province"].unique().tolist())
    else:
        prov_opts = sorted(df["Province"].unique().tolist())
    sel_province = st.selectbox("Province", ["All"] + prov_opts)

    if sel_province != "All":
        dist_opts = sorted(df[df["Province"] == sel_province]["LegislativeDistrict"].unique().tolist())
        sel_district = st.selectbox("Legislative District", ["All"] + dist_opts)
    else:
        sel_district = "All"

    year_range = st.slider("Funding Year", int(df["FundingYear"].min()), int(df["FundingYear"].max()),
                           (int(df["FundingYear"].min()), int(df["FundingYear"].max())))

    st.divider()
    st.markdown("#### GenAI Chain")
    st.markdown("""
    <div style="display:flex;flex-direction:column;gap:4px;font-size:0.82rem;">
        <div style="background:#2563eb;color:white;padding:8px 12px;border-radius:8px;font-weight:600;">
            1. User Query <span style="opacity:0.8;font-weight:400;">— natural language input</span>
        </div>
        <div style="text-align:center;color:#94a3b8;font-size:0.7rem;">▼</div>
        <div style="background:#7c3aed;color:white;padding:8px 12px;border-radius:8px;font-weight:600;">
            2. Query Parser <span style="opacity:0.8;font-weight:400;">— extract filters (Classical ML)</span>
        </div>
        <div style="text-align:center;color:#94a3b8;font-size:0.7rem;">▼</div>
        <div style="background:#7c3aed;color:white;padding:8px 12px;border-radius:8px;font-weight:600;">
            3. Data Analysis <span style="opacity:0.8;font-weight:400;">— compute metrics &amp; risks</span>
        </div>
        <div style="text-align:center;color:#94a3b8;font-size:0.7rem;">▼</div>
        <div style="background:#059669;color:white;padding:8px 12px;border-radius:8px;font-weight:600;">
            4. Prompt Builder <span style="opacity:0.8;font-weight:400;">— ground in real data</span>
        </div>
        <div style="text-align:center;color:#94a3b8;font-size:0.7rem;">▼</div>
        <div style="background:#059669;color:white;padding:8px 12px;border-radius:8px;font-weight:600;">
            5. GenAI (Claude) <span style="opacity:0.8;font-weight:400;">— generate briefing</span>
        </div>
        <div style="text-align:center;color:#94a3b8;font-size:0.7rem;">▼</div>
        <div style="background:#dc2626;color:white;padding:8px 12px;border-radius:8px;font-weight:600;">
            6. Guardrails <span style="opacity:0.8;font-weight:400;">— validate output</span>
        </div>
    </div>
    <div style="display:flex;gap:6px;margin-top:10px;flex-wrap:wrap;font-size:0.7rem;">
        <span style="background:#2563eb;color:white;padding:2px 8px;border-radius:4px;">Input</span>
        <span style="background:#7c3aed;color:white;padding:2px 8px;border-radius:4px;">Classical ML</span>
        <span style="background:#059669;color:white;padding:2px 8px;border-radius:4px;">GenAI</span>
        <span style="background:#dc2626;color:white;padding:2px 8px;border-radius:4px;">Safety</span>
    </div>
    """, unsafe_allow_html=True)

    st.divider()
    st.caption(f"Dataset: {len(df):,} projects | 84 provinces | FY 2018-2025")
    st.caption(f"Total budget: PHP {df['ApprovedBudgetForContract'].sum()/1e9:.1f}B")
    st.caption("Model: Claude Sonnet 4 | Temp: 0.3")


# ─────────────────────────────────────────────
# APPLY DASHBOARD FILTERS
# ─────────────────────────────────────────────
filtered = df.copy()
area_parts = []
if sel_island != "All":
    filtered = filtered[filtered["MainIsland"] == sel_island]
    area_parts.append(sel_island)
if sel_region != "All":
    filtered = filtered[filtered["Region"] == sel_region]
    area_parts.append(sel_region)
if sel_province != "All":
    filtered = filtered[filtered["Province"] == sel_province]
    area_parts.append(sel_province)
if sel_district != "All":
    filtered = filtered[filtered["LegislativeDistrict"] == sel_district]
    area_parts.append(sel_district)
filtered = filtered[(filtered["FundingYear"] >= year_range[0]) & (filtered["FundingYear"] <= year_range[1])]
area_name = " > ".join(area_parts) if area_parts else "Nationwide"


# ─────────────────────────────────────────────
# MAIN
# ─────────────────────────────────────────────
st.markdown('<div class="main-header">🌊 Bantay Agos National Tracker</div>', unsafe_allow_html=True)
st.markdown('<div class="sub-header">Dashboard + BantAI Chat for disaster resilience oversight</div>', unsafe_allow_html=True)

if len(filtered) == 0:
    st.warning("No projects match the current filters. Adjust your selection.")
    st.stop()

analysis = compute_analysis(filtered)

# KPI row
st.markdown(f"**{area_name}** | {analysis['project_count']:,} projects | FY {year_range[0]}-{year_range[1]}")
k1, k2, k3, k4 = st.columns(4)
with k1: st.metric("Total Projects", f"{analysis['project_count']:,}")
with k2: st.metric("Total Budget", f"₱{analysis['total_budget']/1e9:.2f}B")
with k3: st.metric("Unique Contractors", f"{analysis['unique_contractors']}")
with k4: st.metric("Avg Duration", f"{analysis['avg_duration_days']:.0f}d" if analysis['avg_duration_days'] else "N/A")

# ─────────────────────────────────────────────
# TABS
# ─────────────────────────────────────────────
tab1, tab2, tab3, tab4, tab5 = st.tabs(["📊 Dashboard", "💬 BantAI", "⚠️ Risk Flags", "📋 Data", "🔧 GenAI Chain"])

# ─── TAB 1: DASHBOARD ───
with tab1:
    col_left, col_right = st.columns(2)

    with col_left:
        st.markdown("##### Budget by Funding Year")
        budget_yr = filtered.groupby("FundingYear")["ApprovedBudgetForContract"].sum().reset_index()
        budget_yr.columns = ["Year", "Budget"]
        budget_yr["Budget (Millions)"] = budget_yr["Budget"] / 1e6
        st.bar_chart(budget_yr.set_index("Year")["Budget (Millions)"])

        st.markdown("##### Projects by Work Type")
        wt = filtered["TypeOfWork"].value_counts().head(8).reset_index()
        wt.columns = ["Type", "Count"]
        wt["Type"] = wt["Type"].str.replace("Construction of ", "").str.replace("Rehabilitation / Major Repair of ", "Rehab: ")
        st.bar_chart(wt.set_index("Type")["Count"])

    with col_right:
        st.markdown("##### Top 10 Contractors")
        tc = filtered["Contractor"].value_counts().head(10).reset_index()
        tc.columns = ["Contractor", "Projects"]
        tc["Contractor"] = tc["Contractor"].str[:40]
        st.bar_chart(tc.set_index("Contractor")["Projects"])

        st.markdown("##### Cost Variance Distribution")
        cv = filtered[filtered["CostVariancePct"].notna() & (filtered["CostVariancePct"].abs() < 50)]
        if len(cv) > 0:
            counts, edges = np.histogram(cv["CostVariancePct"], bins=20)
            bin_labels = [f"{edges[i]:.0f}%" for i in range(len(counts))]
            st.bar_chart(pd.DataFrame({"Range": bin_labels, "Count": counts}).set_index("Range"))

    if sel_province != "All":
        st.markdown("##### Projects by Legislative District")
        ld = filtered["LegislativeDistrict"].value_counts().reset_index()
        ld.columns = ["District", "Count"]
        ld["District"] = ld["District"].str.replace(f"{sel_province} ", "").str[:35]
        st.bar_chart(ld.set_index("District")["Count"])
    elif sel_region != "All":
        st.markdown("##### Projects by Province")
        pp = filtered["Province"].value_counts().head(15).reset_index()
        pp.columns = ["Province", "Count"]
        st.bar_chart(pp.set_index("Province")["Count"])

# ─── TAB 2: AI CHAT ───
with tab2:
    st.markdown("##### 💬 BantAI: Ask questions about flood control projects")
    st.caption("Try: *\"Flood control in Negros Occidental 3rd district\"* or *\"Contractors in Region III\"* or *\"Drainage projects in Bulacan 2023\"*")

    # Chat history
    if "messages" not in st.session_state:
        st.session_state.messages = []

    for msg in st.session_state.messages:
        with st.chat_message(msg["role"]):
            st.markdown(msg["content"])
            if msg.get("data_ctx"):
                with st.expander("📊 Data context & prompt"):
                    st.markdown(f"**Filters:** {msg['data_ctx']['filters']}")
                    st.markdown(f"**Matched:** {msg['data_ctx']['count']:,} projects")
                    if msg['data_ctx'].get('prompt'):
                        st.code(msg['data_ctx']['prompt'], language="text")

    if user_input := st.chat_input("Ask about flood control projects..."):
        st.session_state.messages.append({"role": "user", "content": user_input, "data_ctx": None})
        with st.chat_message("user"):
            st.markdown(user_input)

        with st.chat_message("assistant"):
            with st.spinner("Analyzing..."):
                chat_filtered, filter_desc = parse_query(user_input, df)
                chat_analysis = compute_analysis(chat_filtered)

            st.markdown(
                f'<div class="data-context">🔍 <b>Detected:</b> {filter_desc} → '
                f'<b>{chat_analysis["project_count"]:,}</b> projects</div>',
                unsafe_allow_html=True,
            )

            prompt = build_prompt(user_input, chat_analysis, filter_desc)
            response_text = None
            used_ai = False

            if api_key:
                with st.spinner("Generating AI briefing..."):
                    result, error = call_claude(prompt, api_key)
                    if result:
                        response_text = result
                        used_ai = True
                    else:
                        st.warning(f"API error: {error}. Using rule-based analysis.")

            if not response_text:
                response_text = generate_fallback(chat_analysis, filter_desc)

            st.markdown(response_text)
            st.caption("🤖 Claude Sonnet 4" if used_ai else "📊 Rule-based analysis")

            data_ctx = {"filters": filter_desc, "count": chat_analysis["project_count"], "prompt": prompt if used_ai else None}

            with st.expander("📊 Data context & prompt"):
                st.markdown(f"**Filters:** {filter_desc}")
                st.markdown(f"**Matched:** {chat_analysis['project_count']:,}")
                if not chat_analysis.get("empty"):
                    c1, c2, c3 = st.columns(3)
                    with c1: st.metric("Budget", f"₱{chat_analysis['total_budget']/1e6:,.1f}M")
                    with c2: st.metric("Contractors", chat_analysis["unique_contractors"])
                    with c3: st.metric("Avg Duration", f"{chat_analysis['avg_duration_days']:.0f}d" if chat_analysis['avg_duration_days'] else "N/A")
                    if chat_analysis.get("top5_contractors"):
                        st.dataframe(pd.DataFrame(list(chat_analysis["top5_contractors"].items()), columns=["Contractor", "Projects"]), hide_index=True, use_container_width=True)
                st.markdown("**Prompt:**")
                st.code(prompt, language="text")

            st.session_state.messages.append({"role": "assistant", "content": response_text, "data_ctx": data_ctx})

# ─── TAB 3: RISK FLAGS ───
with tab3:
    st.markdown("##### ⚠️ Automated Risk Assessment")
    if analysis["risks"]:
        for r in analysis["risks"]:
            if r["level"] == "HIGH": st.error(f"**{r['cat']}** — {r['detail']}")
            else: st.warning(f"**{r['cat']}** — {r['detail']}")
    else:
        st.success("No significant risk flags for the current selection.")

    st.divider()
    st.markdown("##### Risk Framework (Output 1)")
    st.markdown("""
    | Risk | Likelihood | Impact | Mitigation |
    |------|-----------|--------|------------|
    | **Hallucination** | Medium | High | Data-grounded prompting, source attribution |
    | **Bias** | Low-Med | High | Consistent thresholds, no demographic inputs |
    | **Prompt Injection** | Low | Medium | Structured filters, input validation |
    | **Stale Data** | Medium | Medium | Data freshness display, version stamps |
    """)

# ─── TAB 4: DATA ───
with tab4:
    st.markdown(f"##### 📋 Filtered Data ({len(filtered):,} projects)")
    display_cols = ["Province", "LegislativeDistrict", "Municipality", "ProjectName", "TypeOfWork",
                    "FundingYear", "ApprovedBudgetForContract", "ContractCost", "CostVariancePct",
                    "Contractor", "StartDate", "ActualCompletionDate", "Duration_days"]
    display_df = filtered[display_cols].copy()
    display_df.columns = ["Province", "District", "Municipality", "Project", "Type", "FY",
                          "Budget (₱)", "Cost (₱)", "Var %", "Contractor", "Start", "End", "Days"]
    st.dataframe(display_df, use_container_width=True, height=500,
                 column_config={"Budget (₱)": st.column_config.NumberColumn(format="₱%,.0f"),
                                "Cost (₱)": st.column_config.NumberColumn(format="₱%,.0f"),
                                "Var %": st.column_config.NumberColumn(format="%.1f%%")})
    st.download_button("Download CSV", display_df.to_csv(index=False),
                       file_name=f"flood_control_{area_name.replace(' > ','_').replace(' ','_')}.csv", mime="text/csv")

# ─── TAB 5: GENAI CHAIN DOCS ───
with tab5:
    st.markdown("##### 🔧 GenAI Chain Documentation")
    st.markdown("""
    This app implements a **GenAI chain** with classical ML and generative AI components:

    **1. Input Layer**
    - **Dashboard:** Dropdown filters for island, region, province, district, year
    - **Chat:** Natural language query parsed into structured filters

    **2. Classical ML Component (Query Parser + Analyzer)**
    - Regex-based entity extraction (provinces, regions, years, budget thresholds, work types)
    - Statistical computation: budget totals, cost variance, duration analysis, contractor concentration
    - Rule-based risk flagging with configurable thresholds

    **3. GenAI Component (Claude Sonnet 4)**
    - Data-grounded prompt construction (all metrics injected as context)
    - Temperature: 0.3 (low, for factual consistency)
    - Max tokens: 1,000
    - Explicit no-hallucination instruction in system prompt

    **4. Guardrails**
    - Data grounding: model can only reference provided metrics
    - Output length cap: 400 words
    - Low temperature: reduces creative drift
    - Source attribution: all numbers traceable to dataset
    - Fallback: rule-based analysis if API unavailable

    **5. Evaluation Approach**
    - 3-5 test queries across different provinces, budget ranges, edge cases
    - Human evaluation rubric: relevance, accuracy, actionability, tone
    - Expandable prompt viewer for full transparency/reproducibility
    """)

    st.markdown("##### Test Examples for Output 2")
    st.markdown("""
    | # | Query | Tests |
    |---|-------|-------|
    | 1 | *"Negros Occidental 3rd district"* | Province + district filter, personal relevance |
    | 2 | *"Drainage projects in Bulacan 2023"* | Province + type + year, multi-filter |
    | 3 | *"Contractors in Region III"* | Region filter, contractor analysis |
    | 4 | *"Projects in Batanes"* | Small province, sparse data edge case |
    | 5 | *"Budget over 500 million in Visayas"* | Island + budget threshold filter |
    """)

# ─────────────────────────────────────────────
# FOOTER
# ─────────────────────────────────────────────
st.divider()
st.caption("**Bantay Agos National Tracker** | BantAI GenAI POC for AIM MDA205 | Verify AI outputs against source data before policy use.")
