# Scoring Method

Each resume gets a **final score out of 100**, made of two parts:

## 1. TF-IDF Cosine Similarity (60% weight)
The full text of the resume and the full text of the job description are converted
into TF-IDF vectors (scikit-learn's `TfidfVectorizer`) and compared with cosine
similarity. This is a standard, well-understood NLP technique: it rewards resumes
whose vocabulary overlaps with the JD's vocabulary, weighting rarer/more distinctive
words more heavily than common ones. It runs entirely locally — no API calls, so it's
free, fast, and deterministic.

## 2. Skill Overlap (40% weight)
The LLM (Claude) reads the resume and extracts a clean list of skills actually
mentioned (`extractor.py`). We compare that list against a fixed set of key skills
pulled from the job description's "Required" and "Nice to Have" sections
(`JD_KEY_SKILLS` in `scorer.py`). The overlap fraction becomes a 0-100 score.

This gives a second, more *interpretable* signal on top of TF-IDF — you can see
exactly which required skills each candidate has, not just an opaque similarity number.

## Why blend both instead of using just one?
- TF-IDF alone can be fooled by resumes that repeat JD-like buzzwords without real
  substance, or miss good candidates who phrase things differently than the JD.
- Skill overlap alone ignores everything else in the resume (experience depth, context,
  seniority signals) and depends on a hardcoded skill list.
- Together, they balance a broad statistical signal with a narrow, checkable one.

## Known limitations
- `JD_KEY_SKILLS` in `scorer.py` is currently hardcoded from the sample JD. A more
  advanced version would have the LLM extract key skills from *any* JD automatically.
- TF-IDF has no real semantic understanding — "Postgres" and "PostgreSQL" are treated
  as different tokens unless normalized. Same with "ML" vs "Machine Learning".
- `total_years_experience` extraction (LLM or rule-based) is a best-effort estimate,
  not a guarantee — resumes rarely state total years explicitly.
- The 60/40 weighting is a judgment call, not a tuned value — with labeled data
  (e.g. actual hiring outcomes), these weights could be learned instead of guessed.
