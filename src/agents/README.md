
# Member 5 — Agentic AI & LangGraph

## 1. Responsibilities

- Design and implement the agentic workflow using LangGraph.
- Integrate Python functions developed by Members 1, 2, 3 and 4.
- Coordinate the execution of the analysis workflow.
- Manage communication between workflow nodes through a shared state.
- Generate explanations and personalized career recommendations.
- Produce a structured career development roadmap based on market analysis and student skill gaps.
- Test and validate the complete workflow.

## 2. Main Deliverable

An integrated agentic workflow using LangGraph and deterministic Python analysis tools.

The workflow orchestrates the different project components and generates career recommendations based on actual job-market data and student skills.

## 3. Proposed Integration Contracts

The following interfaces are provisional and must be validated against the implementations delivered by Members 1–4.

| Member | Function | Input | Expected output |
|---|---|---|---|
| Member 1 | `get_job_data()` | None | List of job dictionaries |
| Member 2 | `extract_job_skills(jobs)` | Job dictionaries | Extracted skills and frequencies |
| Member 3 | `classify_jobs(jobs)` | Job dictionaries | Job IDs and predicted categories |
| Member 4 | `analyze_market(skills)` | Extracted skills | Market demand statistics |
| Member 4 | `calculate_skill_gap(student_skills, demanded_skills)` | Student skills and demanded skills | Missing and matched skills |

These contracts may be adjusted during integration.

## 4. Workflow Architecture

The proposed workflow consists of the following stages:

1. **Request Analysis**
   - Identify the student's target career role.

2. **Job Data Retrieval**
   - Retrieve job offers using Member 1's function.

3. **Skill Extraction**
   - Extract technical skills from job descriptions using Member 2's function.

4. **Job Classification**
   - Classify job offers using Member 3's function.

5. **Market Analysis**
   - Analyze demanded skills using Member 4's function.

6. **Skill Gap Analysis**
   - Compare student skills with market requirements.

7. **Career Advisor**
   - Generate personalized recommendations and learning actions based on the analysis results.

## 5. Technical Architecture

- **Orchestration:** LangGraph
- **Programming Language:** Python
- **Workflow State:** TypedDict
- **Analysis:** Deterministic Python functions
- **Testing:** Pytest

The LangGraph workflow coordinates the execution of Python tools.

Statistical calculations, skill frequencies, job classification and skill-gap results must come from the corresponding project functions.

The career advisor uses these verified results to generate explanations and recommendations.

An LLM may later be integrated to improve explanations and roadmap generation, without replacing deterministic calculations.

## 6. Development and Testing Strategy

- Develop and test the workflow independently using temporary mock functions.
- Define integration contracts with Members 1–4.
- Replace mock implementations with real project functions when available.
- Validate inputs and outputs between workflow nodes.
- Test individual nodes and the complete LangGraph workflow.
- Handle missing or invalid data.
- Verify that career recommendations are consistent with analysis results.

## 7. Current Development Status

- [x] Initial LangGraph workflow implemented.
- [x] Shared workflow state created.
- [x] Temporary Python tools implemented.
- [x] Career Advisor node implemented.
- [x] Career recommendations include priority and learning actions.
- [x] Basic workflow tests implemented.
- [ ] Integration with Member 1's real functions. *(available: `src.data_engineering.collector.get_job_data()` — not yet wired into `tools.py`)*
- [ ] Integration with Member 2's real functions.
- [ ] Integration with Member 3's real functions.
- [ ] Integration with Member 4's real functions.
- [ ] Complete workflow validation using real job-market data.
- [ ] Final personalized career roadmap.

**Current limitation:** The workflow currently uses mock job data and temporary analysis functions. Its outputs are for development and testing only, not real Tunisian job-market conclusions.
