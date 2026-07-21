# Resume Screening Agent

Ranks a folder of resumes against a job description and outputs a scored,
ordered shortlist with reasoning — built for the Rooman AI Challenge (24-Hour
AI Agent Challenge).

**What it does:** takes a job description + a folder of resumes, and produces
a ranked CSV/JSON of candidates with a relevance score, matched skills, and a
one-line summary for each.

## How it works (the pipeline)

```
Job description + resume files
        |
        v
Parse resumes (.txt / .pdf / .docx)  ->  parser.py
        |
        v
Extract structured fields (skills, experience, education) using Claude
        |
        v
Score relevance:
  60% TF-IDF cosine similarity (resume text vs JD text)
  40% skill overlap (extracted skills vs JD's key skills)
        |
        v
Rank candidates, write ranked_candidates.json / .csv
```

See `scoring_method.md` for the full reasoning behind the scoring formula.

## Setup

1. **Clone the repo and enter it:**
   ```bash
   git clone <your-repo-url>
   cd resume-screening-agent
   ```

2. **Install Python dependencies** (Python 3.10+ recommended):
   ```bash
   pip install -r requirements.txt
   ```

3. **Add your Claude API key:**
   ```bash
   cp .env.example .env
   ```
   Then open `.env` and paste your key from https://console.anthropic.com/settings/keys:
   ```
   ANTHROPIC_API_KEY=sk-ant-your-real-key-here
   ```

   No key yet? The agent still runs — see "Running without an API key" below.

## Running it

```bash
python resume_screener.py --jd sample_data/job_description.txt --resumes sample_data/resumes --out output/ranked_candidates
```

This will:
- Read the sample job description and all 10 sample resumes
- Call Claude to extract skills/experience/education from each resume
- Score and rank all candidates
- Print a ranked table to the terminal
- Save full results to `output/ranked_candidates.json` and `.csv`

### Running without an API key

If `ANTHROPIC_API_KEY` isn't set, the agent automatically falls back to a
simple rule-based extractor (regex-based skill/years/education guesses)
instead of erroring out. You can also force this explicitly:

```bash
python resume_screener.py --jd sample_data/job_description.txt --resumes sample_data/resumes --out output/ranked_candidates --no-llm
```

The rule-based mode is cruder (no real language understanding — see
`extractor.py`), but it means reviewers can see the pipeline run end-to-end
even without setting up billing.

### Using your own job description and resumes

```bash
python resume_screener.py --jd path/to/your_jd.txt --resumes path/to/your_resumes_folder --out output/my_run
```

Supported resume formats: `.txt`, `.pdf`, `.docx`.

## Project structure

```
resume-screening-agent/
├── resume_screener.py       # CLI entry point — runs the full pipeline
├── parser.py                # Reads .txt/.pdf/.docx resumes into plain text
├── extractor.py              # Claude-based (and rule-based fallback) field extraction
├── scorer.py                 # TF-IDF + skill-overlap scoring
├── scoring_method.md          # Explains the scoring formula and its limitations
├── requirements.txt
├── .env.example
├── sample_data/
│   ├── job_description.txt   # Sample Backend Python Developer JD
│   └── resumes/               # 10 sample resumes (mixed relevance, on purpose)
└── output/
    ├── ranked_candidates.json # Sample output from a real run
    └── ranked_candidates.csv
```

## Sample output

A real run against the 10 sample resumes (rule-based mode) ranked a senior
Python/Django/PostgreSQL backend candidate and a strong Python/Django/AWS
candidate at the top, a frontend-only developer near the bottom, and a
marketing manager (irrelevant to the JD) dead last — see
`output/ranked_candidates.csv` for the full run.

## Design choices & tradeoffs

- **Claude (Haiku model) for extraction, TF-IDF for similarity.** Using an
  LLM for open-ended structured extraction (skills/experience/education) and
  a classic statistical method for text similarity keeps the "why did this
  candidate score X" answer transparent and auditable — you're not relying
  on the LLM's opinion of relevance, just its ability to read facts off a
  page.
- **`claude-haiku-4-5-20251001`** was chosen over a larger model because
  resume field extraction is a straightforward reading task, not a reasoning
  task — Haiku is fast and cheap enough to run over a large resume batch.
- **Hardcoded JD skill list** (`scorer.py`) instead of having the LLM extract
  key skills from any JD dynamically. This was a scope cut for the 24-hour
  window — the sample JD's skills are hardcoded rather than generalized.
- **Rule-based fallback** exists so reviewers without an API key can still
  see the full pipeline execute, at the cost of much lower extraction quality.
- **What I'd improve with more time:**
  - Auto-extract JD key skills with the LLM instead of hardcoding them, so
    any job description works well, not just the sample one.
  - Normalize skill synonyms (e.g. "Postgres" == "PostgreSQL", "JS" ==
    "JavaScript") before scoring overlap.
  - Batch resumes into fewer/larger API calls to reduce latency and cost on
    large resume sets.
  - Add a small test suite (`pytest`) around `scorer.py` and `parser.py`.
  - Surface a short natural-language "why this rank" explanation per
    candidate generated by the LLM, not just the raw score breakdown.
