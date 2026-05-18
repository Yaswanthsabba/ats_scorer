"""
ATS Resume Scorer — Improved
=============================
Scores resumes against a job description using four signals:

  1. TF-IDF cosine similarity   (broad keyword overlap)
  2. Skill match ratio          (JD skills found in resume)
  3. Experience relevance       (title + responsibility text vs JD)
  4. Seniority alignment        (JD level vs candidate level)

Final score = weighted average of all four, normalised to 0–100.

Usage
-----
  python ats_scorer.py --jd path/to/jd.txt --resumes path/to/master_resumes.jsonl
  python ats_scorer.py --jd path/to/jd.txt --resumes path/to/master_resumes.jsonl --top 20

Outputs
-------
  resume_scores.csv   — full ranked list
  top_N.csv           — top N candidates
"""

import json
import re
import sys
from pathlib import Path

import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

 
# CONFIG
 

INVALID_VALUES = {"", "unknown", "not provided", "none", "n/a"}

WEIGHTS = {
    "tfidf":      0.30,   # broad lexical overlap
    "skill":      0.40,   # exact skill coverage  ← most important for ATS
    "experience": 0.20,   # role/responsibility relevance
    "seniority":  0.10,   # level alignment
}

SENIORITY_MAP = {
    "intern": 0, "entry": 1, "junior": 1,
    "mid": 2, "intermediate": 2,
    "senior": 3, "lead": 4, "principal": 4,
    "manager": 4, "director": 5, "vp": 6, "c-level": 7,
}

OUTPUT_DIR = Path("output")

 
# HELPERS
 

def clean(value: str) -> str:
    return value.strip().lower()


def is_valid(value: str) -> bool:
    return clean(value) not in INVALID_VALUES


def safe_text(value) -> str:
    if isinstance(value, str) and is_valid(value):
        return value.strip()
    return ""

 
# SKILL EXTRACTION
 

def build_known_skills(resumes: list) -> set:
    """Collect every skill name seen across all resumes."""
    skills = set()
    for r in resumes:
        for category in r.get("skills", {}).get("technical", {}).values():
            if isinstance(category, list):
                for item in category:
                    if isinstance(item, dict):
                        s = safe_text(item.get("name", ""))
                        if s:
                            skills.add(s.lower())
    return skills


def extract_resume_skills(resume: dict) -> set:
    skills = set()
    for category in resume.get("skills", {}).get("technical", {}).values():
        if isinstance(category, list):
            for item in category:
                if isinstance(item, dict):
                    s = safe_text(item.get("name", ""))
                    if s:
                        skills.add(s.lower())
    return skills


def extract_jd_skills(jd_text: str, known_skills: set) -> set:
    """Find known skills mentioned in the JD using whole-word matching."""
    found = set()
    jd_lower = jd_text.lower()
    for skill in known_skills:
        if re.search(rf"\b{re.escape(skill)}\b", jd_lower):
            found.add(skill)
    return found

 
# TEXT BUILDERS
 

def build_resume_tfidf_text(resume: dict) -> str:
    """Rich text blob: summary + titles + skills + responsibilities + projects."""
    parts = []

    pi = resume.get("personal_info", {})
    parts.append(safe_text(pi.get("summary", "")))

    for exp in resume.get("experience", []):
        parts.append(safe_text(exp.get("title", "")))
        for resp in exp.get("responsibilities", []):
            parts.append(safe_text(resp))
        env = exp.get("technical_environment", {})
        for tech_list in env.values():
            if isinstance(tech_list, list):
                parts += [safe_text(t) for t in tech_list if isinstance(t, str)]

    for cat in resume.get("skills", {}).get("technical", {}).values():
        if isinstance(cat, list):
            for item in cat:
                if isinstance(item, dict):
                    parts.append(safe_text(item.get("name", "")))

    for proj in resume.get("projects", []):
        parts.append(safe_text(proj.get("name", "")))
        parts.append(safe_text(proj.get("description", "")))
        for tech in proj.get("technologies", []):
            if isinstance(tech, str):
                parts.append(safe_text(tech))

    for cert in resume.get("certifications", []):
        if isinstance(cert, dict):
            parts.append(safe_text(cert.get("name", "")))

    return " ".join(p for p in parts if p)


def build_experience_text(resume: dict) -> str:
    """Just titles + responsibilities — used for experience relevance signal."""
    parts = []
    for exp in resume.get("experience", []):
        parts.append(safe_text(exp.get("title", "")))
        for resp in exp.get("responsibilities", []):
            parts.append(safe_text(resp))
    return " ".join(p for p in parts if p)


# SENIORITY SIGNAL
 

def detect_jd_seniority(jd_text: str) -> int:
    """Infer the target seniority level from the JD text (0-7 scale)."""
    jd_lower = jd_text.lower()
    best = 1  # default: entry
    for label, level in SENIORITY_MAP.items():
        if re.search(rf"\b{re.escape(label)}\b", jd_lower):
            if level > best:
                best = level
    return best


def candidate_seniority(resume: dict) -> int:
    """Estimate candidate seniority from experience level tags."""
    levels = []
    for exp in resume.get("experience", []):
        lvl = exp.get("level", "").lower()
        if lvl in SENIORITY_MAP:
            levels.append(SENIORITY_MAP[lvl])
    return max(levels) if levels else 1


def seniority_score(candidate_lvl: int, jd_lvl: int) -> float:
    """
    Returns 1.0 if exact match, decays with distance.
    Being slightly under (1 level) is penalised less than being way over.
    """
    diff = candidate_lvl - jd_lvl
    if diff == 0:
        return 1.0
    elif diff == -1:   # slightly junior — common, minor penalty
        return 0.75
    elif diff == 1:    # slightly senior — good
        return 0.85
    else:
        return max(0.0, 1.0 - abs(diff) * 0.25)


 
# SCORING PIPELINE
 

def compute_tfidf_scores(corpus: list[str], jd_text: str) -> list[float]:
    """TF-IDF cosine similarity of each resume text vs JD."""
    docs = corpus + [jd_text]
    vectorizer = TfidfVectorizer(
        stop_words="english", # remove common eng words
        lowercase=True,
        token_pattern=r"(?u)\b[\w#+.]+\b", #\b \b is to count the words within as a whole
        ngram_range=(1, 2),     # bigrams capture "machine learning", "deep learning", etc.
        max_df=0.85,            # ignore very common terms across all resumes
        min_df=2,               # ignore ultra-rare noise
    )
    matrix = vectorizer.fit_transform(docs)
    jd_vec = matrix[-1]
    resume_matrix = matrix[:-1]
    return cosine_similarity(resume_matrix, jd_vec).flatten().tolist()


def compute_experience_scores(exp_texts: list[str], jd_text: str) -> list[float]:
    """Separate TF-IDF just on experience text — isolates role relevance."""
    if not any(exp_texts):
        return [0.0] * len(exp_texts)
    docs = exp_texts + [jd_text]
    vec = TfidfVectorizer(
        stop_words="english",
        lowercase=True,
        token_pattern=r"(?u)\b[\w#+.]+\b",
        ngram_range=(1, 2),
    )
    try:
        matrix = vec.fit_transform(docs)
        jd_vec = matrix[-1]
        return cosine_similarity(matrix[:-1], jd_vec).flatten().tolist()
    except ValueError:
        return [0.0] * len(exp_texts)


def skill_match_ratio(resume_skills: set, jd_skills: set) -> float:
    """Fraction of JD-required skills present in the resume."""
    if not jd_skills:
        return 0.0
    matched = resume_skills & jd_skills
    return len(matched) / len(jd_skills)


 
# MAIN
 

def main():

    jd_path = r"datasets\jd.txt"

    resume_path = r"datasets\master_resumes.jsonl"

    output_dir = "output"

    top_n = 10

    Path(output_dir).mkdir(parents=True, exist_ok=True)

    #   Output   
    all_path = OUTPUT_DIR / "resume_scores.csv"
    top_path = OUTPUT_DIR / f"top_{top_n}.csv"

    #   Load data     
    print(f"Loading resumes from {resume_path}...")
    resumes_raw = []
    with open(resume_path, encoding="utf-8") as f:
        for line in f:
            resumes_raw.append(json.loads(line))
    print(f"  → {len(resumes_raw)} records loaded")

    print(f"Loading job description from {jd_path}...")
    jd_text = Path(jd_path).read_text(encoding="utf-8").strip()
    if not jd_text:
        sys.exit("ERROR: Job description file is empty.")

    #   Build skill vocabulary      
    print("Building skill vocabulary...")
    known_skills = build_known_skills(resumes_raw)
    print(f"  → {len(known_skills)} unique skills found")

    jd_skills = extract_jd_skills(jd_text, known_skills)
    print(f"  → {len(jd_skills)} skills detected in JD: {sorted(jd_skills)[:10]}{'...' if len(jd_skills)>10 else ''}")

    jd_seniority = detect_jd_seniority(jd_text)
    print(f"  → JD target seniority level: {jd_seniority}")

    #   Process resumes  
    print("Processing resumes...")
    records = []
    for idx, resume in enumerate(resumes_raw):
        pi = resume.get("personal_info", {})
        name  = pi.get("name",  "").strip()
        email = pi.get("email", "").strip()
        phone = pi.get("phone", "").strip()

        if not is_valid(name):
            continue

        tfidf_text = build_resume_tfidf_text(resume)
        if not tfidf_text.strip():
            continue

        exp_text     = build_experience_text(resume)
        resume_skills = extract_resume_skills(resume)
        missing       = sorted(jd_skills - resume_skills)
        matched       = sorted(jd_skills & resume_skills)
        cand_level    = candidate_seniority(resume)

        records.append({
            "resume_id":      idx,
            "name":           name,
            "email":          email,
            "phone":          phone,
            "tfidf_text":     tfidf_text,
            "exp_text":       exp_text,
            "resume_skills":  resume_skills,
            "matched_skills": matched,
            "missing_skills": missing,
            "skill_ratio":    skill_match_ratio(resume_skills, jd_skills),
            "cand_level":     cand_level,
            "seniority_score": seniority_score(cand_level, jd_seniority),
        })

    print(f"  → {len(records)} valid resumes to score")

    #   Compute multi-signal scores       
    print("Computing TF-IDF similarity scores...")
    tfidf_scores = compute_tfidf_scores(
        [r["tfidf_text"] for r in records], jd_text
    )

    print("Computing experience relevance scores...")
    exp_scores = compute_experience_scores(
        [r["exp_text"] for r in records], jd_text
    )

    #   Assemble final scores     
    print("Assembling final weighted scores...")
    rows = []
    for i, rec in enumerate(records):
        tfidf_s  = float(tfidf_scores[i])
        skill_s  = rec["skill_ratio"]
        exp_s    = float(exp_scores[i])
        senior_s = rec["seniority_score"]

        final = (
            WEIGHTS["tfidf"]      * tfidf_s  +
            WEIGHTS["skill"]      * skill_s  +
            WEIGHTS["experience"] * exp_s    +
            WEIGHTS["seniority"]  * senior_s
        )

        rows.append({
            "resume_id":        rec["resume_id"],
            "name":             rec["name"],
            "email":            rec["email"],
            "phone":            rec["phone"],
            "final_score":      round(final * 100, 2),       # 0–100
            "skill_match_%":    round(skill_s * 100, 1),
            "tfidf_score":      round(tfidf_s, 4),
            "exp_score":        round(exp_s, 4),
            "seniority_score":  round(senior_s, 2),
            "matched_skills":   ", ".join(rec["matched_skills"]),
            "missing_skills":   ", ".join(rec["missing_skills"]),
            "skills_matched":   len(rec["matched_skills"]),
            "skills_missing":   len(rec["missing_skills"]),
        })

    df = pd.DataFrame(rows)

    #   De-duplicate & sort       
    df = (df
          .sort_values("final_score", ascending=False)
          .drop_duplicates(subset=["name", "email", "phone"], keep="first")
          .reset_index(drop=True))

    df.insert(0, "rank", df.index + 1)

    df.to_csv(all_path, index=False)
    df.head(top_n).to_csv(top_path, index=False)

    print("\n" + "="*60)
    print(f"  Scored {len(df)} unique candidates")
    print(f"  Output : {all_path}")
    print(f"  Top-{top_n} : {top_path}")
    print("="*60)
    print(f"\nTop {min(top_n, 10)} candidates:\n")
    display_cols = ["rank", "name", "final_score", "skill_match_%",
                    "skills_matched", "skills_missing", "missing_skills"]
    print(df.head(min(top_n, 10))[display_cols].to_string(index=False))
    print()


if __name__ == "__main__":
    main()