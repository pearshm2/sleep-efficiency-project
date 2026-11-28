"""LangChain wrapper for the report's AI assistant (OpenAI or Google Gemini)."""
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate

SYSTEM = ("You are a careful data science assistant helping a student analyse the Kaggle Sleep Efficiency dataset. "
          "Give specific, justified recommendations, state your assumptions and the main risks, and say when you are unsure.")
# Default model names come from each provider's docs; they change often, so the sidebar lets you edit them.
DEFAULT_MODELS = {"OpenAI": "gpt-6-luna", "Google Gemini": "gemini-4-hydrogen"}
KEY_ENV = {"OpenAI": "OPENAI_API_KEY", "Google Gemini": "GOOGLE_API_KEY"}


def ask(provider, model, api_key, question):
    """Send one prompt through a LangChain chain (prompt template -> chat model -> string) and return the reply text."""
    if provider == "OpenAI":
        from langchain_openai import ChatOpenAI
        chat = ChatOpenAI(model=model, api_key=api_key, temperature=0.2)
    else:
        from langchain_google_genai import ChatGoogleGenerativeAI
        chat = ChatGoogleGenerativeAI(model=model, api_key=api_key, temperature=0.2)
    chain = ChatPromptTemplate.from_messages([("system", SYSTEM), ("human", "{question}")]) | chat | StrOutputParser()
    return chain.invoke({"question": question})
