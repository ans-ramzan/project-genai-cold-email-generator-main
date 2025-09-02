import os
from dotenv import load_dotenv
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_core.prompts import PromptTemplate
from langchain_core.output_parsers import JsonOutputParser
from langchain_core.exceptions import OutputParserException

load_dotenv()

class Chain:
    def __init__(self):
        self.llm = ChatGoogleGenerativeAI(
            temperature=0,
            google_api_key=os.getenv("GOOGLE_API_KEY"),
            model="gemini-1.5-flash"
        )

    def extract_jobs(self, cleaned_text):
        """Extract jobs from scraped text."""
        prompt_extract = PromptTemplate.from_template(
            """
            ### SCRAPED TEXT FROM WEBSITE:
            {page_data}
            ### INSTRUCTION:
            Extract job postings as JSON with keys:
            role, experience, skills (list), description.
            If a field is missing, use an empty string or [].
            ### VALID JSON:
            """
        )
        chain_extract = prompt_extract | self.llm
        res = chain_extract.invoke({"page_data": cleaned_text})
        try:
            json_parser = JsonOutputParser()
            jobs = json_parser.parse(res.content)
        except OutputParserException:
            raise OutputParserException("Unable to parse jobs.")
        return jobs if isinstance(jobs, list) else [jobs]

    def write_mail(self, job, links):
        """Generate cold email for a job."""
        role = job.get("role", "")
        description = job.get("description", "")
        skills = job.get("skills", [])

        prompt_email = PromptTemplate.from_template(
            """
            You are Ans Ramzan, a BDE at Ezitech (AI & Software Consulting company).
            Write a cold email for the following job:
            Role: {role}
            Description: {description}
            Skills: {skills}
            Include relevant portfolio links: {link_list}
            Do not include a preamble.
            """
        )
        chain_email = prompt_email | self.llm
        res = chain_email.invoke({
            "role": role,
            "description": description,
            "skills": skills,
            "link_list": links
        })
        return res.content
