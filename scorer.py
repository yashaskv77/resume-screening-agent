"""
scorer.py
Computes a relevance score for each resume against the job description.

Two signals are combined:
1. TF-IDF cosine similarity between the full resume text and the JD text.
   This is a classic, well-understood NLP similarity method — it rewards
   resumes whose overall vocabulary overlaps with the JD's vocabulary,
   weighted by how distinctive each term is.
2. Skill overlap: what fraction of the JD's key skill keywords appear in
   the candidate's LLM-extracted skills list. This adds an interpretable,
   checkable signal on top of the more "black box" TF-IDF number.

Final score = 60% TF-IDF similarity + 40% skill overlap, each scaled 0-100.
The weights are a design choice, explained in scoring_method.md.
"""

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

# Keywords pulled from the sample JD's "Required Skills" + "Nice to Have" sections.
# In a more advanced version, these would be extracted from the JD automatically
# with the LLM instead of hardcoded — see tradeoff notes.
JD_KEY_SKILLS = [
    "python", "rest api", "flask", "django", "sql", "postgresql", "mysql",
    "git", "ci/cd", "docker", "kubernetes", "aws", "pytest",
]


def tfidf_similarity(jd_text: str, resume_text: str) -> float:
    """Return cosine similarity (0-1) between JD text and one resume's text."""
    vectorizer = TfidfVectorizer(stop_words="english")
    tfidf_matrix = vectorizer.fit_transform([jd_text, resume_text])
    similarity = cosine_similarity(tfidf_matrix[0:1], tfidf_matrix[1:2])[0][0]
    return float(similarity)


def skill_overlap_score(extracted_skills: list) -> tuple[float, list]:
    """
    Return (overlap_fraction 0-1, matched_skills list) comparing the
    candidate's extracted skills against JD_KEY_SKILLS.
    """
    candidate_skills_lower = {s.lower() for s in extracted_skills}
    matched = [
        skill for skill in JD_KEY_SKILLS
        if any(skill in cand_skill or cand_skill in skill for cand_skill in candidate_skills_lower)
    ]
    fraction = len(matched) / len(JD_KEY_SKILLS) if JD_KEY_SKILLS else 0
    return fraction, matched


def compute_score(jd_text: str, resume_text: str, extracted_skills: list) -> dict:
    """Compute the final blended 0-100 score plus a breakdown for transparency."""
    tfidf_score = tfidf_similarity(jd_text, resume_text) * 100
    overlap_fraction, matched_skills = skill_overlap_score(extracted_skills)
    skill_score = overlap_fraction * 100

    final_score = round(0.6 * tfidf_score + 0.4 * skill_score, 1)

    return {
        "final_score": final_score,
        "tfidf_similarity_score": round(tfidf_score, 1),
        "skill_overlap_score": round(skill_score, 1),
        "matched_jd_skills": matched_skills,
    }
