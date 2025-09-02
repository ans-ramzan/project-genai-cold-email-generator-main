import streamlit as st
from langchain_community.document_loaders import WebBaseLoader

from chains import Chain
from portfolio import Portfolio
from utils import clean_text
from dotenv import load_dotenv

load_dotenv()

def create_streamlit_app(llm, portfolio):
    st.set_page_config(layout="wide", page_title="Cold Email Generator", page_icon="📧")
    st.title("📧 Cold Email Generator")

    url_input = st.text_input("Enter a job posting URL:")
    submit_button = st.button("Generate Cold Email")

    if submit_button:
        try:
            loader = WebBaseLoader([url_input])
            data = clean_text(loader.load().pop().page_content)

            portfolio.load_portfolio("my_portfolio.csv")
            jobs = llm.extract_jobs(data)

            for job in jobs:
                links = portfolio.query_links(job.get("skills", []))
                email = llm.write_mail(job, links)
                st.subheader(f"Email for {job.get('role', 'Unknown Role')}")
                st.code(email, language="markdown")

        except Exception as e:
            st.error(f"An error occurred: {e}")

if __name__ == "__main__":
    chain = Chain()
    portfolio = Portfolio()
    create_streamlit_app(chain, portfolio)






