from langchain_anthropic import ChatAnthropic
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_openai import ChatOpenAI
from dotenv import load_dotenv
import os
import pinecone
import re
from urllib3.exceptions import MaxRetryError
from fastapi import HTTPException
import urllib3

load_dotenv()

PINECONE_API_KEY = os.getenv("PINECONE_API_KEY")
ANTHROPIC_API_KEY = os.getenv("ANTHROPIC_API_KEY")
GOOGLE_API_KEY = os.getenv("GOOGLE_API_KEY")
OPENAI_API_KEY = os.getenv("OPENAI_API_KEY")
INDEX_NAME = "revology-rag-llm"
EMBEDDING_DIMENSION = 1536


def select_llm(model_name):
    """Select an LLM model based on user input"""
    models = {
        "OpenAI-GPT-4.o": ChatOpenAI(model_name="gpt-4o", temperature=0.3),
        "OpenAI-GPT-o1-mini": ChatOpenAI(model_name="o1-mini"),
        "OpenAI-GPT-4.o-mini": ChatOpenAI(model_name="gpt-4o-mini", temperature=0.3),
        "OpenAI-o1-preview": ChatOpenAI(model_name="o1-preview", temperature=1),
        "Claude-Sonnet-3.5": ChatAnthropic(model_name="claude-3-5-sonnet-20240620", temperature=0.3),
        "Google-Gemini-1.5-Flash": ChatGoogleGenerativeAI(model="gemini-1.5-flash", temperature=0.3),
        "Google-Gemini-1.5-Pro": ChatGoogleGenerativeAI(model="gemini-1.5-pro", temperature=0.3),

    }
    return models.get(model_name)


def setup_pinecone_index():
    """Set up Pinecone index"""
    try:
        pinecone_instance = pinecone.Pinecone(
            api_key=PINECONE_API_KEY, 
            environment='us-west4-gcp-free'
        )
        return pinecone_instance.Index(INDEX_NAME)
    except urllib3.exceptions.MaxRetryError as e:
        raise HTTPException(status_code=503, detail="Pinecone service is unavailable. Please try again.")
    except Exception as e:
        raise HTTPException(status_code=500, detail="Unexpected error during Pinecone setup")


def clean_query(query: str) -> str:
    query = re.sub(r"\s+", " ", query).strip()
    return query