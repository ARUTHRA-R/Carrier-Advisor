import streamlit as st
import os
import textract
from itertools import zip_longest
from langchain.prompts import PromptTemplate
from langchain.chains import LLMChain
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain.vectorstores import FAISS
from langchain.llms import HuggingFaceHub
import emoji
from langchain.utilities import SerpAPIWrapper

# --- GEMINI API Specific Imports ---
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_google_genai import GoogleGenerativeAIEmbeddings

# Set the Gemini API key
# IMPORTANT: Replace 'YOUR_GEMINI_API_KEY' with your actual key
GEMINI_API_KEY = "AIzaSyCg24mwtDmd1sVkOUPgi4ngdfBgZPi19HM"

# Define your directory containing PDF files here
pdf_dir = 'career_bot'
splitter = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=200)

if "pdf_texts" not in st.session_state:
    # --- RAG Setup with Gemini Embeddings ---
    temp_pdf_texts = []
    with st.spinner("Creating a Database..."):
        # 1. Text Extraction (Remains the same)
        for file in os.listdir(pdf_dir):
            if file.endswith('.pdf'):
                # Note: 'textract' may require external dependencies like 'tika' or 'pdftotext'
                try:
                    text = textract.process(os.path.join(pdf_dir, file)).decode('utf-8')
                    temp_pdf_texts.append(text)
                except Exception as e:
                    st.error(f"Could not process PDF file {file}: {e}")
                    continue
                    
        st.session_state["pdf_texts"] = temp_pdf_texts
        pdf_list = list(st.session_state["pdf_texts"])
        pdfDatabase = " ".join(pdf_list)
        chunks = splitter.split_text(pdfDatabase)
        
        # 2. Use Gemini Embeddings
        embeddings = GoogleGenerativeAIEmbeddings(model="models/embedding-001", google_api_key=GEMINI_API_KEY)
        
        if "vectors" not in st.session_state: 
            # 3. Create FAISS Vector Store
            vectors = FAISS.from_texts(chunks, embeddings)
            st.session_state["vectors"] = vectors
            
    st.success("Database creation completed!")

def get_response(history,user_message,temperature=0):
    print('called')
    DEFAULT_TEMPLATE = """The following is a friendly conversation between a human and an Career Advisor. The Advisor guides the user regaring jobs,interests and other domain selection decsions.
    It follows the previous conversation to do so

    Relevant pieces of previous conversation:
    {context},

    Useful information from career guidance books:
    {text}, 

    Useful information about career guidance from Web:
    {web_knowledge},

    Current conversation:
    Human: {input}
    Career Advisor:""" # Changed 'Finance Expert' to 'Career Advisor' for consistency

    PROMPT = PromptTemplate(
        input_variables=['context','input','text','web_knowledge'], template=DEFAULT_TEMPLATE
    )
    
    # RAG: Search local PDF database
    docs = st.session_state["vectors"].similarity_search(user_message)

    # Web Search Setup (SerpAPI remains the same)
    params = {
    "engine": "bing",
    "gl": "us",
    "hl": "en",
    }
    search = SerpAPIWrapper(params=params)
    web_knowledge=search.run(user_message)

    # --- Use Gemini Chat Model ---
    gemini_chat = ChatGoogleGenerativeAI(
        temperature=temperature, 
        model="gemini-2.5-flash", # Recommended fast and capable model
        google_api_key=GEMINI_API_KEY
    )

    conversation_with_summary = LLMChain(
        llm=gemini_chat, # Use the Gemini model instance
        prompt=PROMPT,
        verbose=False
    )
    
    # Predict with all components (History, RAG docs, Web Search)
    response = conversation_with_summary.predict(
        context=history,
        input=user_message,
        web_knowledge=web_knowledge,
        text = docs
    )
    return response

# Function to get conversation history
def get_history(history_list):
    # NOTE: The original history initialization was heavily focused on a "Mental Health Expert" role.
    # I have kept the structure but adjusted the role description to be a Career Advisor.
    history = 'input: I want you to act as a Career Advisor expert that knows about jobs, interests, and domain selection. Your job is to guide the user based on the context from career guidance books and web knowledge you have access to.\n'
    for message in history_list:
        if message['role']=='user':
            history = history+'input: '+message['content']+'\n'
        elif message['role']=='assistant':
            history = history+'output: '+message['content']+'\n'
    
    return history


# Streamlit UI
def get_text():
    input_text = st.sidebar.text_input("You: ", "Hello, how are you?", key="input")
    if st.sidebar.button('Send'):
        return input_text
    return None

if "past" not in st.session_state:
    st.session_state["past"] = []
if "generated" not in st.session_state:
    st.session_state["generated"] = []

# Main UI title and sidebar setup
st.title("Career Advisor Chatbot 🤖")
st.sidebar.header("Ask Your Career Question")

user_input = get_text()

if user_input:
    user_history = list(st.session_state["past"])
    bot_history = list(st.session_state["generated"])

    combined_history = []
    for user_msg, bot_msg in zip_longest(user_history, bot_history):
        if user_msg is not None:
            combined_history.append({'role': 'user', 'content': user_msg})
        if bot_msg is not None:
            combined_history.append({'role': 'assistant', 'content': bot_msg})

    formatted_history = get_history(combined_history)

    output = get_response(formatted_history,user_input)

    st.session_state.past.append(user_input)
    st.session_state.generated.append(output)

with st.expander("Chat History", expanded=True):
    if st.session_state["generated"]:
        for i in range(len(st.session_state["generated"])):
            # Display history in the main area for better visibility
            st.markdown(emoji.emojize(f":speech_balloon: **User**: {st.session_state['past'][i]}"))
            st.markdown(emoji.emojize(f":robot: **Advisor**: {st.session_state['generated'][i]}"))