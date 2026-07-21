"""
resume_screener.py
Main entry point for the Resume Screening Agent.

Usage:
    python resume_screener.py --jd sample_data/job_description.txt \
        --resumes sample_data/resumes --out output/ranked_candidates

Flags:
    --jd        Path to the job description text file (required)
    --resumes   Path to a folder of resumes (.txt/.pdf/.docx) (required)
    --out       Output file path prefix, without extension (default: output/ranked_candidates)
    --no-llm    Skip the Claude API call and use a rule-based extractor instead
                (useful for offline testing / no API key)
    --model     Claude model to use (default: claude-haiku-4-5-20251001)
"""

import argparse
import csv
import json
import os
import sys

from dotenv import load_dotenv

from parser import load_resumes_from_folder
from extractor import extract_fields_with_llm, extract_fields_rule_based
from scorer import compute_score

load_dotenv()


def run(jd_path: str, resumes_folder: str, out_prefix: str, use_llm: bool, model: str):
    with open(jd_path, "r", encoding="utf-8") as f:
        jd_text = f.read()

    print(f"Loaded job description from {jd_path}")

    resumes = load_resumes_from_folder(resumes_folder)
    if not resumes:
        print(f"No supported resumes (.txt/.pdf/.docx) found in {resumes_folder}")
        sys.exit(1)
    print(f"Found {len(resumes)} resume(s) in {resumes_folder}\n")

    client = None
    if use_llm:
        try:
            import anthropic

            api_key = os.environ.get("ANTHROPIC_API_KEY")
            if not api_key:
                print("ANTHROPIC_API_KEY not set. Falling back to rule-based extraction.")
                print("(Set the key in a .env file to enable full LLM extraction.)\n")
                use_llm = False
            else:
                client = anthropic.Anthropic(api_key=api_key)
        except ImportError:
            print("anthropic package not installed. Falling back to rule-based extraction.\n")
            use_llm = False

    results = []
    for filename, resume_text in resumes.items():
        print(f"Processing {filename}...")

        if use_llm:
            fields = extract_fields_with_llm(resume_text, client, model)
        else:
            fields = extract_fields_rule_based(resume_text)

        score_breakdown = compute_score(jd_text, resume_text, fields.get("skills", []))

        results.append(
            {
                "filename": filename,
                "candidate_name": fields.get("candidate_name", ""),
                "final_score": score_breakdown["final_score"],
                "tfidf_similarity_score": score_breakdown["tfidf_similarity_score"],
                "skill_overlap_score": score_breakdown["skill_overlap_score"],
                "matched_jd_skills": ", ".join(score_breakdown["matched_jd_skills"]),
                "total_years_experience": fields.get("total_years_experience", 0),
                "education": fields.get("education", ""),
                "extracted_skills": ", ".join(fields.get("skills", [])),
                "summary": fields.get("summary", ""),
            }
        )

    results.sort(key=lambda r: r["final_score"], reverse=True)
    for rank, r in enumerate(results, start=1):
        r["rank"] = rank

    os.makedirs(os.path.dirname(out_prefix) or ".", exist_ok=True)

    json_path = f"{out_prefix}.json"
    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2)

    csv_path = f"{out_prefix}.csv"
    with open(csv_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(results[0].keys()))
        writer.writeheader()
        writer.writerows(results)

    print(f"\nSaved ranked results to:\n  {json_path}\n  {csv_path}\n")

    print("=" * 70)
    print(f"{'Rank':<5}{'Candidate':<20}{'Score':<8}{'Matched Skills'}")
    print("=" * 70)
    for r in results:
        name = r["candidate_name"] or r["filename"]
        print(f"{r['rank']:<5}{name[:18]:<20}{r['final_score']:<8}{r['matched_jd_skills']}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Resume Screening Agent")
    parser.add_argument("--jd", required=True, help="Path to job description .txt file")
    parser.add_argument("--resumes", required=True, help="Path to folder of resumes")
    parser.add_argument("--out", default="output/ranked_candidates", help="Output file prefix")
    parser.add_argument("--no-llm", action="store_true", help="Use rule-based extraction instead of Claude")
    parser.add_argument("--model", default="claude-haiku-4-5-20251001", help="Claude model to use")
    args = parser.parse_args()

    run(
        jd_path=args.jd,
        resumes_folder=args.resumes,
        out_prefix=args.out,
        use_llm=not args.no_llm,
        model=args.model,
    )
