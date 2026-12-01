
import os
import json

from pathlib import Path
from typing import List, Optional

from dotenv import load_dotenv
from groq import Groq

from pydantic import BaseModel, Field
from pypdf import PdfReader
from docx import Document
from pydantic import BaseModel, Field, field_validator

# ==========================================
# 1. CONFIGURATION
# ==========================================

load_dotenv()

API_KEY = os.getenv("GROQ_API_KEY")

MODEL = os.getenv(
    "GROQ_MODEL",
    "openai/gpt-oss-120b"
)

if not API_KEY:
    raise ValueError(
        "GROQ_API_KEY not found. Add it to your .env file."
    )

client = Groq(api_key=API_KEY)


# ==========================================
# 2. PYDANTIC SCHEMAS
# ==========================================

# ==========================================
# 2. PYDANTIC SCHEMAS
# ==========================================

from pydantic import BaseModel, Field
from typing import List, Optional


# Education details
class Education(BaseModel):

    degree: str

    institution: Optional[str] = None

    graduation_year: Optional[int] = None

    cgpa: Optional[str] = None


# Work experience details
class WorkExperience(BaseModel):

    title: str

    company: Optional[str] = None

    duration: Optional[str] = None

    responsibilities: List[str] = Field(default_factory=list)


# Project details
class Project(BaseModel):
    name: str
    description: Optional[str] = None
    technologies: List[str] = Field(default_factory=list)

    @field_validator("technologies", mode="before")
    @classmethod
    def handle_none_technologies(cls, value):
        if value is None:
            return []
        return value

# Job Description Schema
class JobDescription(BaseModel):

    job_title: str

    required_skills: List[str] = Field(default_factory=list)

    preferred_skills: List[str] = Field(default_factory=list)

    required_education: Optional[str] = None

    minimum_experience_years: Optional[float] = None

    maximum_experience_years: Optional[float] = None

    responsibilities: List[str] = Field(default_factory=list)


# Resume Schema
class Resume(BaseModel):

    candidate_name: Optional[str] = None

    email: Optional[str] = None

    skills: List[str] = Field(default_factory=list)

    education: List[Education] = Field(default_factory=list)

    experience_years: Optional[float] = None

    work_experience: List[WorkExperience] = Field(default_factory=list)

    projects: List[Project] = Field(default_factory=list)

    certifications: List[str] = Field(default_factory=list)


# Final Evaluation Schema
class ResumeEvaluation(BaseModel):

    match_score: float = Field(ge=0, le=100)

    verdict: str

    matching_skills: List[str] = Field(default_factory=list)

    missing_skills: List[str] = Field(default_factory=list)

    strengths: List[str] = Field(default_factory=list)

    weaknesses: List[str] = Field(default_factory=list)

    reasoning: str

    recommendations: List[str] = Field(default_factory=list)



# ==========================================
# 3. RESUME PARSER
# ==========================================

def extract_pdf_text(file_path):

    reader = PdfReader(file_path)

    text = ""

    for page in reader.pages:

        page_text = page.extract_text() or ""

        text += page_text + "\n"

    return text.strip()


def extract_docx_text(file_path):

    document = Document(file_path)

    text = ""

    # Extract paragraphs
    for paragraph in document.paragraphs:

        text += paragraph.text + "\n"

    # Extract tables
    for table in document.tables:

        for row in table.rows:

            for cell in row.cells:

                text += cell.text + " "

    return text.strip()


def extract_resume_text(file_path):

    path = Path(file_path)

    if not path.exists():

        raise FileNotFoundError("Resume file not found!")

    extension = path.suffix.lower()

    if extension == ".pdf":

        return extract_pdf_text(file_path)

    elif extension == ".docx":

        return extract_docx_text(file_path)

    else:

        raise ValueError(
            "Only PDF and DOCX files are supported!"
        )


# ==========================================
# 4. LLM FUNCTION
# ==========================================

def call_llm(prompt):

    response = client.chat.completions.create(

        model=MODEL,

        messages=[

            {
                "role": "system",

                "content": """
                You are an expert information extraction
                and resume evaluation assistant.

                Follow the user's instructions carefully.
                Never invent information.
                Return valid JSON only.
                """
            },

            {
                "role": "user",

                "content": prompt
            }

        ],

        response_format={"type": "json_object"},

        temperature=0
    )

    return response.choices[0].message.content


# ==========================================
# 5. EXTRACT JOB DESCRIPTION DETAILS
# ==========================================


def extract_jd_details(jd_text):

    prompt = f"""
    Extract structured information from this Job Description.

    Return JSON with these fields:

    job_title
    required_skills
    preferred_skills
    required_education
    minimum_experience_years
    maximum_experience_years
    responsibilities

    IMPORTANT EXPERIENCE RULES:

    If experience is mentioned as 0-1 years:
    minimum_experience_years = 0
    maximum_experience_years = 1

    If experience is mentioned as 2-4 years:
    minimum_experience_years = 2
    maximum_experience_years = 4

    Both experience values must be numbers, not strings.

    If only one experience value is mentioned,
    extract the available value appropriately.

    If experience is not mentioned, use null.

    Do not invent requirements.

    JOB DESCRIPTION:

    {jd_text}
    """

    result = call_llm(prompt)

    data = json.loads(result)

    jd = JobDescription.model_validate(data)

    return jd



# ==========================================
# 6. EXTRACT RESUME DETAILS
# ==========================================


def extract_resume_details(resume_text):

    prompt = f"""
    Extract structured candidate information
    from the following resume.

    Return JSON with these fields:

    candidate_name
    email
    skills
    education
    experience_years
    work_experience
    projects
    certifications

    EDUCATION must be a list of objects containing:
    degree, institution, graduation_year, cgpa.

    WORK_EXPERIENCE must be a list of objects containing:
    title, company, duration, responsibilities.

    PROJECTS must be a list of objects containing:
    name, description, technologies.

    IMPORTANT:

    - Extract only information present in the resume.
    - Do not invent skills or experience.
    - Use null for missing optional values.
    - Use [] for missing lists.
    - Return valid JSON only.

    RESUME:

    {resume_text}
    """

    result = call_llm(prompt)

    data = json.loads(result)

    resume = Resume.model_validate(data)

    return resume



# ==========================================
# 7. RESUME EVALUATION ENGINE
# ==========================================

def evaluate_resume(jd, resume):

    jd_data = jd.model_dump()

    resume_data = resume.model_dump()

    prompt = f"""
    You are an expert technical recruiter.

    Evaluate how suitable this candidate is
    for the given job description.

    JOB DESCRIPTION:

    {json.dumps(jd_data, indent=2)}

    CANDIDATE RESUME:

    {json.dumps(resume_data, indent=2)}

    Evaluate using these factors:

    1. Required technical skills.
    2. Preferred technical skills.
    3. Relevant work experience.
    4. Educational qualifications.
    5. Projects and practical experience.
    6. Job responsibilities alignment.

    IMPORTANT SCORING RULES:

    - Score must be between 0 and 100.
    - Required skills should receive more importance.
    - Do not reward unrelated skills.
    - Do not assume missing skills are present.
    - Missing resume information is not automatically
      proof that the candidate lacks a qualification.
    - Explain the score with evidence.
    - Do not consider age, gender, religion or other
      personal characteristics.
    - Do not make hiring decisions automatically.

    Return JSON with:

    match_score
    verdict
    matching_skills
    missing_skills
    strengths
    weaknesses
    reasoning
    recommendations
    """

    result = call_llm(prompt)

    evaluation = ResumeEvaluation.model_validate_json(result)

    return evaluation


# ==========================================
# 8. DISPLAY FINAL RESULT
# ==========================================

def display_result(jd, resume, evaluation):

    print("\n")
    print("=" * 55)

    print("          RESUME EVALUATION REPORT")

    print("=" * 55)

    print("\nCANDIDATE DETAILS")

    print("-------------------------")

    print("Name:", resume.candidate_name)

    print("Email:", resume.email)

    print("Job Role:", jd.job_title)

    print("\nFINAL MATCH SCORE")

    print("-------------------------")

    print(f"{evaluation.match_score}/100")

    print("Verdict:", evaluation.verdict)

    print("\nMATCHING SKILLS")

    print("-------------------------")

    for skill in evaluation.matching_skills:

        print("  +", skill)

    print("\nMISSING SKILLS")

    print("-------------------------")

    for skill in evaluation.missing_skills:

        print("  -", skill)

    print("\nSTRENGTHS")

    print("-------------------------")

    for strength in evaluation.strengths:

        print("  +", strength)

    print("\nWEAKNESSES")

    print("-------------------------")

    for weakness in evaluation.weaknesses:

        print("  -", weakness)

    print("\nREASONING")

    print("-------------------------")

    print(evaluation.reasoning)

    print("\nRECOMMENDATIONS")

    print("-------------------------")

    for recommendation in evaluation.recommendations:

        print("  *", recommendation)

    print("\n")

    print("=" * 55)

    print("             EVALUATION COMPLETED")

    print("=" * 55)


# ==========================================
# 9. MAIN FUNCTION
# ==========================================

def main():

    print("\n")
    print("=" * 55)

    print("           AI RESUME EVALUATOR")

    print("=" * 55)

    try:

        # STEP 1: Get Job Description

        print("\nEnter Job Description.")

        print("Type END when finished.\n")

        jd_lines = []

        while True:

            line = input()

            if line.strip().upper() == "END":

                break

            jd_lines.append(line)

        jd_text = "\n".join(jd_lines)

        if not jd_text.strip():

            raise ValueError(
                "Job Description cannot be empty!"
            )

        # STEP 2: Get Resume File

        resume_path = input(
            "\nEnter Resume PDF/DOCX file path: "
        ).strip().strip('"')

        # STEP 3: Extract Resume Text

        print("\n[1/5] Extracting Resume Text...")

        resume_text = extract_resume_text(resume_path)

        if not resume_text.strip():

            raise ValueError(
                "No text found in resume!"
            )

        print("Resume text extracted successfully!")

        # STEP 4: Extract JD Details

        print("\n[2/5] Extracting Job Description Details...")

        jd = extract_jd_details(jd_text)

        print("JD structured successfully!")

        # STEP 5: Extract Resume Details

        print("\n[3/5] Extracting Candidate Details...")

        resume = extract_resume_details(resume_text)

        print("Resume structured successfully!")

        # STEP 6: Evaluate Resume

        print("\n[4/5] Comparing JD and Resume...")

        evaluation = evaluate_resume(jd, resume)

        print("Evaluation completed!")

        # STEP 7: Display Result

        print("\n[5/5] Generating Final Report...")

        display_result(jd, resume, evaluation)

    except FileNotFoundError as error:

        print("\nERROR:", error)

    except ValueError as error:

        print("\nERROR:", error)

    except Exception as error:

        print("\nSomething went wrong:", error)


# ==========================================
# 10. APPLICATION ENTRY POINT
# ==========================================

if __name__ == "__main__":

    main()
