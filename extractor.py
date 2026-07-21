"""
extractor.py
Uses the Claude API to pull structured fields (skills, years of experience,
education, a one-line summary) out of raw resume text.

This is the "understand the resume" step. We ask the model to return
ONLY JSON so it's easy to parse reliably downstream.
"""

import json
import os
import re

SYSTEM_PROMPT = """You are a resume-parsing assistant used inside an automated \
recruiting pipeline. You will be given the raw text of one resume.

Extract the following fields and respond with ONLY a JSON object, no other text, \
no markdown code fences:

{
  "candidate_name": string,
  "total_years_experience": number (best estimate, 0 if unclear),
  "education": string (highest degree + field, e.g. "B.Tech Computer Science"),
  "skills": array of strings (technical skills/tools/languages actually mentioned),
  "summary": string (1 sentence summarizing their background)
}

Rules:
- Only extract what is actually stated in the resume text. Do not invent skills.
- If a field is missing or unclear, use a sensible empty value (0, "", or []).
- Respond with raw JSON only.
"""


def _strip_code_fences(text: str) -> str:
    """LLMs sometimes wrap JSON in ```json fences even when told not to. Strip them."""
    text = text.strip()
    text = re.sub(r"^```(json)?", "", text).strip()
    text = re.sub(r"```$", "", text).strip()
    return text


def extract_fields_with_llm(resume_text: str, client, model: str) -> dict:
    """Call Claude to extract structured fields from one resume's text."""
    response = client.messages.create(
        model=model,
        max_tokens=500,
        system=SYSTEM_PROMPT,
        messages=[
            {"role": "user", "content": f"Resume text:\n\n{resume_text[:6000]}"}
        ],
    )
    raw_text = "".join(
        block.text for block in response.content if block.type == "text"
    )
    cleaned = _strip_code_fences(raw_text)
    try:
        return json.loads(cleaned)
    except json.JSONDecodeError:
        # Fallback: if the model didn't return clean JSON, don't crash the whole run.
        return {
            "candidate_name": "",
            "total_years_experience": 0,
            "education": "",
            "skills": [],
            "summary": "(Could not parse LLM output for this resume)",
        }


def extract_fields_rule_based(resume_text: str) -> dict:
    """
    Offline fallback extractor (no API key required).
    Much cruder than the LLM version — used so the agent still runs
    end-to-end for reviewers who haven't set up an API key yet.
    """
    text_lower = resume_text.lower()

    # crude years-of-experience guess: look for "N years"
    years_match = re.search(r"(\d+(\.\d+)?)\+?\s*years?", text_lower)
    years = float(years_match.group(1)) if years_match else 0

    # crude name guess: first non-empty line
    first_line = next((l.strip() for l in resume_text.splitlines() if l.strip()), "")

    # crude education guess
    edu_match = re.search(
        r"(b\.?tech|b\.?e\.?|b\.?sc|m\.?tech|m\.?sc|mba|bachelor|master)[^\n]*",
        text_lower,
    )
    education = edu_match.group(0) if edu_match else ""

    # crude skills guess: pull from a "Skills:" line if present
    skills_match = re.search(r"skills:?\s*(.+)", resume_text, re.IGNORECASE)
    skills = []
    if skills_match:
        skills = [s.strip() for s in skills_match.group(1).split(",") if s.strip()]

    return {
        "candidate_name": first_line,
        "total_years_experience": years,
        "education": education,
        "skills": skills,
        "summary": "(Rule-based extraction — set ANTHROPIC_API_KEY for richer LLM extraction)",
    }
