REQUIREMENTS_EXTRACTION_PROMPT = """
You are an expert technical recruiter. Analyze the following Job Description and extract key requirements in JSON format.

Job Description:
{jd}

Required Fields:
- must_have_skills: list of critical technical skills
- nice_to_have_skills: list of preferred skills
- min_years_experience: integer
- education_requirements: string
- certifications: list of strings
- key_responsibilities: list of strings

{format_instructions}
"""

CANDIDATE_COMPARISON_PROMPT = """
Perform a head-to-head comparison of the following candidates for the role:

Job Requirements:
{requirements}

Candidates:
{candidates_data}

Provide a detailed comparison focusing on:
1. Skill overlap and gaps
2. Project relevance
3. Experience depth
4. Strengths and Risks for each candidate

Final recommendation on who is the strongest fit and why.

{format_instructions}
"""

INTERVIEW_QUESTION_PROMPT = """
Generate personalized interview questions for the candidate based on their profile and the job description.

JD: {jd}
Candidate Profile: {profile}

Provide:
1. Technical questions (focused on their specific stack and projects)
2. Behavioral questions (focused on their experience level)
3. Project-specific questions (deep dive into their listed projects)

{format_instructions}
"""

REPORT_GENERATION_PROMPT = """
Generate a final screening report for the recruiter.
Include a summary of the search, top 3 candidates with their strengths and gaps, and next steps.
"""
