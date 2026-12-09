# Bantay Agos National Tracker

A dashboard and AI analyst for Philippine flood control spending.

"Bantay Agos" means "watch the flow" in Filipino. The app lets anyone explore 9,855 DPWH flood control projects worth about ₱550 billion, then ask questions about them in plain language. An AI assistant called BantAI answers with a short briefing grounded in the data.

I built it as a proof of concept for my Generative AI course (MDA205) at the Asian Institute of Management, and as a working tool for my oversight role in the House Committee on Disaster Resilience.

## What it does

- **Dashboard.** Filter by island group, region, province, legislative district, and funding year. See budget by year, projects by type of work, top contractors, and how contract costs compare with approved budgets.
- **BantAI chat.** Ask a question such as "flood control in Negros Occidental 3rd district" or "drainage projects in Bulacan 2023". The app works out the filters, computes the figures, and writes a briefing.
- **Risk flags.** Automatic warnings for contractor concentration, cost overruns, long-running projects, and a thin contractor pool.
- **Data table.** Browse the filtered projects and download them as a CSV file.
- **Full transparency.** Every AI answer shows the filters it detected and the exact prompt sent to the model.

## The data

| | |
|---|---|
| Projects | 9,855 |
| Total approved budget | about ₱550 billion |
| Coverage | 84 provinces, 16 regions, 252 legislative districts |
| Funding years | 2018 to 2025 |
| Contractors | 2,409 |
| Types of work | 18 |

The dataset is `FLOOD_CONTROLin.csv`. Each row is one contract: location, district engineering office, project name, type of work, funding year, approved budget, contract cost, contractor, start date, completion date, and coordinates. 157 rows have no usable approved budget and are left out of budget totals.

## How it works

The app never lets the AI model compute or recall numbers. Code does the arithmetic, and the model only writes the summary.

1. **Query.** The user types a question.
2. **Parser.** Rules and pattern matching pull out the province, region, district, year, budget threshold, and type of work.
3. **Analysis.** pandas computes totals, cost variance, project duration, and contractor shares, then applies the risk thresholds.
4. **Prompt.** The computed figures go into a prompt that tells the model to use only those figures.
5. **Briefing.** Claude writes a response of up to 400 words at a low temperature (0.3).
6. **Fallback.** With no API key, or if the API call fails, the app produces a rule-based summary from the same figures.

### Risk thresholds

| Flag | Triggered when |
|---|---|
| Contractor concentration (high) | Top 3 contractors hold more than 60% of projects |
| Contractor concentration (medium) | Top 3 contractors hold more than 40% of projects |
| Cost overruns | More than 20% of projects cost more than their approved budget |
| Delayed completion | More than 10% of projects took over a year |
| Limited contractor pool | Fewer than 5 contractors across more than 20 projects |

## Run it yourself

You need Python 3.9 or later.

```bash
git clone https://github.com/jmlbenitez/bantay-agos.git
```

```bash
cd bantay-agos
```

```bash
pip install -r requirements.txt
```

```bash
streamlit run app.py
```

The app opens at `http://localhost:8501`.

### AI briefings (optional)

The dashboard, risk flags, and rule-based answers work without any key. For live AI briefings, supply an Anthropic API key in one of two ways:

- Paste it into the sidebar field when the app is running.
- Save it in `.streamlit/secrets.toml` as `ANTHROPIC_API_KEY = "your-key"`. Keep this file out of version control.

## Limitations

- **It is a proof of concept.** Verify every figure against source records before using it for policy or public statements.
- **A flag is not a finding.** The risk flags point to patterns worth a closer look. They do not establish wrongdoing by any contractor or office.
- **The data is a snapshot.** It does not update on its own, and it reflects contracts as recorded, not conditions on the ground.
- **The parser is simple.** It recognises place names, years, budgets, and work types. Complex or oddly phrased questions fall back to nationwide figures.

## Author

Javi Benitez, Representative of the 3rd District of Negros Occidental.
