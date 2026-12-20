
"""
SKILLMAP TN - Integration Validation

Validates inputs and outputs received from Members 1, 2, 3 and 4.
"""

ALLOWED_CATEGORIES = {
    "Data & BI",
    "Software Development",
    "Systems & Networks",
    "Cloud / DevOps / Cybersecurity",
    "Embedded & IoT",
    "Non-IT",
}

def validate_jobs(jobs):
    """Validate the output of Member 1."""

    if not isinstance(jobs, list):
        raise TypeError("Jobs must be a list.")

    required_fields = ["job_id", "title", "description"]

    for index, job in enumerate(jobs):

        if not isinstance(job, dict):
            raise TypeError(f"Job {index} must be a dictionary.")

        for field in required_fields:
            if field not in job:
                raise ValueError(
                    f"Job {index} is missing required field: {field}"
                )

            if not isinstance(job[field], str) or not job[field].strip():
                raise ValueError(
                    f"Job {index} has an invalid field: {field}"
                )

    return True


def validate_extracted_skills(skills):
    """Validate the output of Member 2."""

    if not isinstance(skills, dict):
        raise TypeError("Extracted skills must be a dictionary.")

    for skill, frequency in skills.items():

        if not isinstance(skill, str) or not skill.strip():
            raise ValueError("Skill names must be non-empty strings.")

        if isinstance(frequency, bool) or not isinstance(frequency, int):
            raise TypeError(
                f"Frequency for {skill} must be an integer."
            )

        if frequency < 0:
            raise ValueError(
                f"Frequency for {skill} cannot be negative."
            )

    return True


def validate_job_categories(categories):
    """Validate the output of Member 3."""

    if not isinstance(categories, list):
        raise TypeError("Job categories must be a list.")

    for index, item in enumerate(categories):

        if not isinstance(item, dict):
            raise TypeError(
                f"Category result {index} must be a dictionary."
            )

        if "job_id" not in item or "category" not in item:
            raise ValueError(
                f"Category result {index} must contain job_id and category."
            )

        if not isinstance(item["job_id"], str) or not item["job_id"].strip():
            raise ValueError("job_id must be a non-empty string.")

        if item["category"] not in ALLOWED_CATEGORIES:
            raise ValueError(
                f"Unknown category: {item['category']}"
            )

    return True


def validate_market_analysis(analysis):
    """Validate the output of Member 4 market analysis."""

    if not isinstance(analysis, dict):
        raise TypeError("Market analysis must be a dictionary.")

    required_fields = ["most_demanded_skills", "total_jobs"]

    for field in required_fields:
        if field not in analysis:
            raise ValueError(
                f"Market analysis is missing field: {field}"
            )

    if not isinstance(analysis["most_demanded_skills"], list):
        raise TypeError("most_demanded_skills must be a list.")

    for skill in analysis["most_demanded_skills"]:
        if not isinstance(skill, str) or not skill.strip():
            raise ValueError("Demanded skills must be non-empty strings.")

    total_jobs = analysis["total_jobs"]

    if isinstance(total_jobs, bool) or not isinstance(total_jobs, int):
        raise TypeError("total_jobs must be an integer.")

    if total_jobs < 0:
        raise ValueError("total_jobs cannot be negative.")

    return True


def validate_skill_gap(gap):
    """Validate the output of Member 4 skill-gap analysis."""

    if not isinstance(gap, dict):
        raise TypeError("Skill gap must be a dictionary.")

    required_fields = ["missing_skills", "matched_skills"]

    for field in required_fields:
        if field not in gap:
            raise ValueError(
                f"Skill gap is missing field: {field}"
            )

        if not isinstance(gap[field], list):
            raise TypeError(f"{field} must be a list.")

        for skill in gap[field]:
            if not isinstance(skill, str) or not skill.strip():
                raise ValueError(
                    f"All elements in {field} must be non-empty strings."
                )

    return True
