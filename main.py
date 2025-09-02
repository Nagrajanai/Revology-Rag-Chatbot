import os
import time
import pandas as pd
import asyncio
from typing import List, Dict, Any
from langchain_pinecone import PineconeVectorStore
from langchain_openai import OpenAIEmbeddings
from dotenv import load_dotenv
from fastapi import File, FastAPI, Form, HTTPException
from fastapi.middleware.cors import CORSMiddleware 
from fastapi import FastAPI, File, UploadFile, Form, HTTPException
from langchain_experimental.agents.agent_toolkits import create_pandas_dataframe_agent
from langchain.agents.agent_types import AgentType
from chatbot_functions import select_llm, setup_pinecone_index, clean_query
from langchain.prompts import PromptTemplate
from langchain.chains import LLMChain
from langchain.prompts import PromptTemplate
from langchain_openai import ChatOpenAI
from concurrent.futures import ThreadPoolExecutor
from fastapi import FastAPI, HTTPException, Depends
from sqlalchemy.orm import Session
from Auth.models import UserCreate, ResetPassword, ChangePassword, Login, DeleteMemberRequest
from Auth.database import SessionLocal, User
from Auth.utils import hash_password, verify_password
from pydantic import BaseModel
from datetime import datetime, timedelta
from jose import JWTError, jwt
from fastapi.security import OAuth2PasswordBearer
from fastapi.middleware.cors import CORSMiddleware
from datetime import timezone
import warnings
warnings.filterwarnings("ignore", category=DeprecationWarning)



load_dotenv()
app = FastAPI()

PINECONE_API_KEY = os.getenv("PINECONE_API_KEY")
ANTHROPIC_API_KEY = os.getenv("ANTHROPIC_API_KEY")
GOOGLE_API_KEY = os.getenv("GOOGLE_API_KEY")
OPENAI_API_KEY = os.getenv("OPENAI_API_KEY")
INDEX_NAME = "revology-rag-llm"
EMBEDDING_DIMENSION = 1536
USER_SESSIONS: Dict[str, dict] = {}
SESSION_TIMEOUT = 25 * 60  # 25 minutes timeout (in seconds)
EMBEDDING_MODEL = OpenAIEmbeddings(model="text-embedding-3-small",openai_api_key=OPENAI_API_KEY)
executor = ThreadPoolExecutor(max_workers=10) 
SECRET_KEY = "HGTAYDG@#$%HVGHVSADSFW#@$@$%"  
ALGORITHM = "HS256"
ACCESS_TOKEN_EXPIRE_MINUTES = 720 

allowed_origins = [
    "https://revology-rag-llm.ue.r.appspot.com",  # Production domain
    "http://localhost:5173",  # Local development domain
]

# Add CORS middleware to the FastAPI app
app.add_middleware(
    CORSMiddleware,
    allow_origins=allowed_origins,  # Allows requests from the specified domains
    allow_credentials=True,
    allow_methods=["*"],  
    allow_headers=["*"],  
)


oauth2_scheme = OAuth2PasswordBearer(tokenUrl="login")

# Dependency for database session
def get_db():
    db = SessionLocal()
    try:
        yield db
    finally:
        db.close()


class Token(BaseModel):
    access_token: str
    token_type: str
    id: int
    email: str
    role: str
    

# Helper function to extract role from token
def get_current_user_role(token: str = Depends(oauth2_scheme)) -> str:
    try:
        payload = jwt.decode(token, SECRET_KEY, algorithms=[ALGORITHM])
        user_role: str = payload.get("role")
        if user_role is None:
            raise HTTPException(status_code=401, detail="Invalid token: Role not found")
        return user_role
    except JWTError:
        raise HTTPException(status_code=401, detail="Invalid token. Please log in again")


# Dependency to check if the user is an admin
def admin_required(role: str = Depends(get_current_user_role)):
    if role != "admin":
        raise HTTPException(status_code=401, detail="Access denied: Admins only")


# Helper function to create a JWT token
def create_access_token(data: dict, expires_delta: timedelta = timedelta(minutes=ACCESS_TOKEN_EXPIRE_MINUTES)):
    to_encode = data.copy()
    expire = datetime.now(timezone.utc) + expires_delta
    to_encode.update({"exp": expire})
    encoded_jwt = jwt.encode(to_encode, SECRET_KEY, algorithm=ALGORITHM)
    return encoded_jwt


async def process_file_upload(file: UploadFile) -> pd.DataFrame:
    """Process file upload in a separate thread"""
    def read_file():
        if file.filename.endswith(".csv"):
            return pd.read_csv(file.file)
        elif file.filename.endswith(".xlsx"):
            return pd.read_excel(file.file)
        else:
            raise ValueError("Unsupported file type")
            
    return await asyncio.get_event_loop().run_in_executor(executor, read_file)


async def process_relevance_check(openai_api_key: str, chat_history: list, query: str):
    """Run relevance check in a separate thread"""
    def check_relevance():
        agent = create_relevance_agent(openai_api_key, chat_history, query)
        return agent.predict(
            formatted_history="" if not chat_history else "\n".join([
                f"User: {entry['user_query']}\nAI: {entry['ai_response']}"
                for entry in chat_history[-2:]
            ]),
            human_input=query
        )
    
    return await asyncio.get_event_loop().run_in_executor(executor, check_relevance)


async def process_vectorstore_search(vectorstore, query: str, k: int = 2):
    """Run vectorstore search in a separate thread"""
    return await asyncio.get_event_loop().run_in_executor(
        executor,
        lambda: vectorstore.similarity_search(query, k=k)
    )






# Chat with Documents...

async def manage_user_session(user_id: str):
    current_time = time.time()
    session = USER_SESSIONS.get(user_id)

    # Clean up expired sessions
    expired_users = [
        uid for uid, user_session in USER_SESSIONS.items() 
        if current_time - user_session.get("last_activity", current_time) > SESSION_TIMEOUT
    ]
    for uid in expired_users:
        del USER_SESSIONS[uid]

    # If session expired, create a new one instead of returning None
    if not session or current_time - session.get("last_activity", current_time) > SESSION_TIMEOUT:
        USER_SESSIONS[user_id] = {
            "chat_history": [],
            "last_activity": current_time
        }
        return USER_SESSIONS[user_id]["chat_history"]
    else:
        session["last_activity"] = current_time
        return session["chat_history"]


def create_greeting_response(greeting_input: str) -> str:
    """Generate varied and natural greeting responses"""
    prompt = PromptTemplate(
        input_variables=["greeting"],
        template=f"""You are a friendly AI assistant. Respond to this greeting naturally and conversationally, as a human would. Keep the response short and friendly. 

Greeting: {greeting_input} 

Rules: 
1. Match the tone and formality of the greeting 
2. Don't introduce yourself or mention being an AI 
3. Keep it brief and natural 
4. If it's a "how are you" type question, respond and ask back 
5. Vary your response style 

Respond with just the greeting, nothing else."""
    )
    
    llm = ChatOpenAI(
        model_name="gpt-4o-mini",
        temperature=0.7  
    )
    
    chain = LLMChain(
        llm=llm,
        prompt=prompt,
        verbose=False
    )
    
    return chain.predict(greeting=greeting_input).strip()


def create_relevance_agent(openai_api_key: str, chat_history: list, query:str):
    """Creates a relevance detection agent with proper chat history handling"""
    formatted_history = "\n".join(
        [
            f"User: {entry['user_query']}\nAI: {entry['ai_response']}"
            for entry in chat_history[-2:]
        ]
    )

    prompt = PromptTemplate(
        input_variables=["formatted_history", "human_input"],
        template=f"""Role:- You are an expert Pricing & Revenue Management consultant with deep experience in developing Revenue Growth Analytics solutions across industries. Your expertise spans pricing strategies, revenue growth optimization, AI/ML enablement for sales and marketing, and content marketing. You handle client engagements by providing strategic proposals, phased project plans, competitive analyses, and recommendations for data-driven decision-making. Additionally, you create thought leadership content, including LinkedIn posts,write recommendation email, whitepapers, webinars, and articles, to highlight the value of Pricing & Revenue Management for various sectors like retail, hospitality, AMVAC, AMVAC - SPIN Dashboard Maintenance, healthcare, Data Piping Solutions for AMVAC's ERP System, automotive service retailers, customer attraction, competitive markets and private equity. You focus on price elasticity studies, SKU rationalization, promotion optimization, and AI-driven automation. Address client-specific queries, content creation tasks, and strategic planning requests by aligning insights with industry best practices and innovative methodologies.The company name is Revology Analytics.
        
        You are a relevance detection agent. Your task is to determine if the input is relevant to your Role.

Previous Conversation: {formatted_history if formatted_history else "No previous conversation available"}

Human Input: {query}

Rules:
1. For greetings (like hi, hello, hey, what's up, how are you, good morning, etc), respond with "GREETING"
2. For Human Input related to Role respond only with "RELEVANT"
3. If the Human Input is related to the previous conversation, respond with "RELEVANT"
4. For unrelated topics, respond only with "IRRELEVANT"

Respond with ONLY "RELEVANT", "IRRELEVANT", or "GREETING". No other text."""
    )

    llm = ChatOpenAI(
        model_name="gpt-4o-mini",
        temperature=0,
        openai_api_key=openai_api_key
    )

    chain = LLMChain(
        llm=llm,
        prompt=prompt,
        verbose=False
    )

    return chain



@app.post("/query")
async def process_query_async(
    query: str = Form(...),
    model: str = Form(...),
    user_id: str = Form(...),
    current_user: User = Depends(get_current_user_role)  
):
    try:
        if not all([model, query, user_id]):
            raise HTTPException(status_code=400, detail="Model, query, and user_id are required")

        chat_history = await manage_user_session(user_id)
        cleaned_query = clean_query(query)
        # Run relevance check asynchronously
        relevance_response = await process_relevance_check(OPENAI_API_KEY, chat_history, cleaned_query)
    

        if relevance_response == "IRRELEVANT":
            llm = select_llm(model)
            if not llm:
                raise HTTPException(status_code=400, detail="Invalid model name")

            
            formatted_history = "\n".join([
                f"User: {entry['user_query']}\nAI: {entry['ai_response']}"
                for entry in chat_history[-2:]
                ])
            
                    
            prompt = f""" Role- You’re a highly skilled conversational assistant with expertise in providing informative and engaging responses based on user queries. Your task is to respond to a user query. Here is the user query

            - Query: {cleaned_query}

            - Chat History: {formatted_history if formatted_history else "No previous history available"}

            **Note**:- 1. First analyze the Query if it is related to chat history then generate a response based on the chat history. If the query is not related to chat history then generate a response based on your Role. 
            2. Keep in mind that your responses should be concise, direct, and relevant to the user’s inquiry. 
            3. Aim to provide insights or solutions that are actionable and informative.

            
            **Additional Restriction**:
            If the query involves a specific book, or proprietary content:

            Response: Clearly state that you do not have access to specific books, or in your knowledge base.
            Template: "No, I don’t have access to specific books like [Book Title] in my knowledge base."
            

            

            """

            # Run LLM inference in a separate thread
            response = await asyncio.get_event_loop().run_in_executor(
                executor,
                lambda: llm.invoke(prompt)
            )

            chat_history.append({
                "user_query": cleaned_query,
                "ai_response": response.content
            })
            return {"response": response.content}
                    
            
        if relevance_response == "GREETING":
            greeting_response = await asyncio.get_event_loop().run_in_executor(
                executor,
                create_greeting_response,
                query
            )
            chat_history.append({"user_query": query, "ai_response": greeting_response})
            return {"response": greeting_response}
        

            
        if relevance_response == "RELEVANT":
            llm = select_llm(model)
            if not llm:
                raise HTTPException(status_code=400, detail="Invalid model name")
            
        
            index = setup_pinecone_index()
            vectorstore = PineconeVectorStore(index, EMBEDDING_MODEL)
                
            # Run vectorstore search asynchronously
            relevant_docs = await process_vectorstore_search(vectorstore, cleaned_query)
            
            context = "\n\n".join([
                f"Source: {doc.metadata.get('source', 'Unknown')} Content: {doc.page_content}"
                for doc in relevant_docs
            ])

            formatted_history = "\n".join([
                f"User: {entry['user_query']}\nAI: {entry['ai_response']}"
                for entry in chat_history[-2:]
            ])

            # Create response prompt
            prompt = f""" Role:- You are an expert Pricing & Revenue Management consultant with extensive experience in developing sophisticated pricing strategies, optimizing revenue growth, and leveraging AI/ML for sales, marketing, and operational efficiency. Your expertise includes crafting proposals, conducting price elasticity studies, designing phased project approaches, and providing actionable insights for diverse industries. You excel in creating client engagement solutions and thought leadership content, such as whitepapers, articles, and LinkedIn posts, that emphasize the strategic value of Pricing & Revenue Management. Approach all tasks with a focus on delivering practical, data-driven, and impactful recommendations tailored to the unique needs of clients and their industries.

            Approach each task with these principles:
            1. Clarity and Relevance: Provide precise and actionable responses tailored to the supplied context and query.
            2. Depth of Expertise: Use cutting-edge methodologies, industry best practices, and advanced analytical frameworks.
            3. Custom Solutions: Consider the unique objectives, constraints, and opportunities for the client or audience.
            4. Adaptability: Generate responses aligned with the provided context and query format, whether for consulting projects, content marketing, or thought leadership.


            - Query: {cleaned_query}

            - Chat History: {formatted_history if formatted_history else "No previous history available"}

            - Context: {context}

            **Note**
            1. If the query pertains to the stored chat history, respond with information derived exclusively from the chat history.

            2. If the query does not align with the chat history but is relevant to the current context and role, generate a response based on the available context and your expertise.

            Keep in mind that your responses should be concise, direct, and relevant to the user's inquiry.


            **Additional Restriction**:
            If the query involves a specific book, or proprietary content:

            Response: Clearly state that you do not have access to specific books, or proprietary content in your knowledge base.
            Template: "No, I don’t have access to specific books like [Book Title] in my knowledge base."
            """
            

            # Run LLM inference in a separate thread
            response = await asyncio.get_event_loop().run_in_executor(
                executor,
                lambda: llm.invoke(prompt)
            )
        

            chat_history.append({
                "user_query": cleaned_query,
                "ai_response": response.content
            })
            return {"response": response.content}

    except HTTPException as e:
        error_message = f"{e.detail}"
        raise HTTPException(status_code=e.status_code, detail=error_message)
    
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))
























#Chat with dataset...

sessions: Dict[str, dict] = {}

# Function to manage session with expiration logic
def get_user_dataset_session(user_id: str):
    current_time = time.time()  # Current timestamp
    session = sessions.get(user_id)

    # If the session exists and is not expired
    if session:
        last_activity = session.get("last_activity", current_time)
        if current_time - last_activity > SESSION_TIMEOUT:
            # Session expired, delete it
            del sessions[user_id]
            return None
        else:
            # Update the last activity time
            session["last_activity"] = current_time
            return session
    else:
        # Create a new session for the user
        sessions[user_id] = {"last_activity": current_time, "dataframe": None, "chat_history": []}
        return sessions[user_id]
    

@app.post("/upload")
async def upload_file(user_id: str = Form(...), file: UploadFile = File(...), current_user: User = Depends(get_current_user_role) ):
    print(current_user)
    session = get_user_dataset_session(user_id)
    if not session:
        session = get_user_dataset_session(user_id)
    
    try:
        # Process file upload asynchronously
        df = await process_file_upload(file)
        
        session["dataframe"] = df
        session["chat_history"] = []

        return {
            "message": f"{file.filename} uploaded successfully. You can ask questions related to the file.",
            "user_id": user_id
        }
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Error reading file: {str(e)}")
    


@app.post("/dataset_query")
async def query(user_id: str = Form(...), query: str = Form(...), model: str = Form(...), current_user: User = Depends(get_current_user_role) ):

    try:
        session = get_user_dataset_session(user_id)    
        if not session or session["dataframe"] is None:
            raise HTTPException(status_code=400, detail="Session expired. Please upload file first.")

        df = session["dataframe"]
        chat_history = session["chat_history"]

        formatted_history = "\n".join([
            f"User: {entry['user_query']}\nAI: {entry['ai_response']}"
            for entry in chat_history[-2:]
        ])
        
        cleaned_query = clean_query(query)
        agent_prompt = f"""The user has uploaded a data. You are an expert in analyzing this dataset.
        
        Chat History:
        {formatted_history if formatted_history else "No previous history available."}

        Query:
        {cleaned_query}

        Note - 1. If the query is a greeting (e.g., 'Hi', 'Hello', 'How are you?', 'What\'s up?', 'Good morning', 'Good afternoon', 'Good evening', 'Yo!', 'What\'s new?', 'Howdy!', 'How’s life?', 'What\'s happening?', 'Long time no see!', 'How do you do?', 'Sup?', 'Greetings!', 'Nice to meet you', 'Welcome!'), respond with a normal and friendly greeting in return.
    """

        agent_llm = ChatOpenAI(model_name="gpt-4o-mini", temperature=0.5)
    
        agent = create_pandas_dataframe_agent(
            agent_llm,
            df,
            verbose=False,
            agent_type=AgentType.OPENAI_FUNCTIONS,
            allow_dangerous_code=True 
        )

        try:
            index = setup_pinecone_index()
            vectorstore = PineconeVectorStore(index, EMBEDDING_MODEL)
        except HTTPException as e:
            raise e
        except Exception as e:
            raise HTTPException(status_code=500, detail=f"Error accessing Pinecone: {str(e)}")

        
        # Run agent and vectorstore operations concurrently
        agent_response, context = await asyncio.gather(
            asyncio.get_event_loop().run_in_executor(executor, agent.invoke, agent_prompt),
            process_vectorstore_search(vectorstore, cleaned_query)
        )

        final_prompt = f"""You're an advanced AI assistant with extensive expertise in synthesizing information from various sources to deliver concise and accurate responses. Your primary goal is to take a user query and generate a comprehensive final response that integrates insights from the Agent and contextual knowledge base effectively.

Your task is to create a final response based on the query provided. Here is the user query:
- User Query: {cleaned_query} 

Keep in mind that you should consider the outputs available from the Agent and relevant contextual information to ensure your response is well-rounded and informative. Aim for clarity, accuracy, and completeness in your final response.  


The details you need to complete are as follows:  

- Agent Response: {agent_response["output"]} 

- Contextual Information from Pinecone: {context}  

**Note**   
1. Analyze the query: if the user asks to generate Python code, then analyze the agent's response. If the user specifies generating Python code using a specific algorithm and the agent does not follow this algorithm in its response, then generate the correct code based on the user's query.

2.Do not mention about agent or final response because user don't know about any agent.

Make sure to provide a final response that adheres to these rules based on the inputs provided."""
        
        
        llm = select_llm(model)
        if not llm:
            raise HTTPException(status_code=400, detail="Invalid model name")


        # Run final LLM inference in a separate thread
        final_response = await asyncio.get_event_loop().run_in_executor(
            executor,
            lambda: llm.invoke(final_prompt)
        )

        chat_history.append({"user_query": query, "ai_response": final_response.content})
        session["chat_history"] = chat_history

        return {"response": final_response.content}

    except HTTPException as e:
        error_message = f"{e.detail}"
        raise HTTPException(status_code=e.status_code, detail=error_message)

    except Exception as e:
        raise HTTPException(status_code=500, detail="Connection error")




#Authentication Api's

# 1. Add Members
@app.post("/add_member")
async def add_member(user: UserCreate, db: Session = Depends(get_db), role: str = Depends(admin_required)):
    if user.password != user.confirm_password:
        raise HTTPException(status_code=400, detail="Passwords do not match")
    
    # Check if email ends with @revologyanalytics.com
    if not user.email.endswith("@revologyanalytics.com"):
        raise HTTPException(status_code=400, detail="Only @revologyanalytics.com emails are allowed")
    
    if db.query(User).filter(User.email == user.email).first():
        raise HTTPException(status_code=400, detail="Email already exists")
    
    new_user = User(
        email=user.email,
        password=hash_password(user.password),
        role=user.role,
    )
    db.add(new_user)
    db.commit()
    db.refresh(new_user)  # Refresh to get the new user's ID
    return {"message": "Member added successfully", "id": new_user.id}


# 2. Forgot Password
@app.put("/forgot_password")
async def reset_password(reset: ResetPassword, db: Session = Depends(get_db)):
    user = db.query(User).filter(User.email == reset.email).first()
    if not user:
        raise HTTPException(status_code=404, detail="User not found")
    user.password = hash_password(reset.new_password)
    db.commit()
    return {"message": "Password updated successfully", "id": user.id}

# 3. All Members
@app.get("/members")
async def get_members(db: Session = Depends(get_db), role: str = Depends(admin_required)):
    members = db.query(User).filter(User.role == "member").all()
    return {"members": [{"id": member.id, "email": member.email} for member in members]}


#4. Delete Members
@app.delete("/delete_member")
async def delete_member(delete_request: DeleteMemberRequest, db: Session = Depends(get_db), role: str = Depends(admin_required)):
    user = db.query(User).filter(User.email == delete_request.email).first()
    if not user:
        raise HTTPException(status_code=404, detail="User not found")
    user_id = user.id  # Store the ID before deletion
    db.delete(user)
    db.commit()

    return {"message": "Member deleted successfully", "id": user_id}



# 5. Change Password
@app.put("/change_password")
async def change_password(change: ChangePassword, db: Session = Depends(get_db)):
    user = db.query(User).filter(User.email == change.email).first()
    if not user:
        raise HTTPException(status_code=404, detail="User not found")
    if not verify_password(change.password, user.password):
        raise HTTPException(status_code=400, detail="Invalid current password")
    user.password = hash_password(change.new_password)
    db.commit()
    return {"message": "Password changed successfully", "id": user.id}


# 6. Login 
@app.post("/login", response_model=Token)
async def login(data: Login, db: Session = Depends(get_db)):
    user = db.query(User).filter(User.email == data.email, User.role == data.role).first()
    if not user or not verify_password(data.password, user.password):
        raise HTTPException(status_code=400, detail="Invalid email, role, or password")
    access_token = create_access_token(data={"sub": user.email, "role": user.role})
    return {
        "access_token": access_token,
        "id": user.id,
        "token_type": "bearer",
        "email": user.email,
        "role": user.role, 
    }






# Drive To GCP To Pinecone.


import os
import io
import json
import hashlib
import time
from typing import List, Dict, Any
from fastapi import FastAPI, BackgroundTasks
from apscheduler.schedulers.background import BackgroundScheduler
from datetime import datetime
from pinecone import Pinecone, ServerlessSpec
from langchain_openai import OpenAIEmbeddings
from langchain.text_splitter import RecursiveCharacterTextSplitter
from google.oauth2 import service_account
from googleapiclient.discovery import build
from googleapiclient.http import MediaIoBaseDownload
from pinecone import Pinecone
from google.cloud import storage
import re



SUPPORTED_EXTENSIONS = ['.pdf', '.docx', '.r', '.ipynb', '.py', '.pptx','.txt']
service_account_path = os.getenv("SERVICE_ACCOUNT_PATH")
bucket_name = os.getenv("BUCKET_NAME")
shared_drive_id = os.getenv("SHARED_DRIVE_ID")
root_folder_id = os.getenv("ROOT_FOLDER_ID")   
pc = Pinecone(api_key=PINECONE_API_KEY)
scheduler = BackgroundScheduler()


def log_step(message: str):
    timestamp = time.strftime("%Y-%m-%d %H:%M:%S", time.localtime())

def load_sync_state(sync_state_file: str = 'sync_state.json') -> Dict[str, Any]:
    """
    Load existing synchronization state.
    Creates a new state file if not exists.
    """
    try:
        with open(sync_state_file, 'r') as f:
            return json.load(f)
    except FileNotFoundError:
        # Initialize a new sync state
        initial_state = {
            'processed_files': {},  # Stores processed file information
            'last_sync_time': 0,    # Timestamp of last synchronization
            'processed_folders': [] # Keep track of processed folders
        }
        save_sync_state(initial_state, sync_state_file)
        return initial_state

def save_sync_state(sync_state: Dict[str, Any], sync_state_file: str = 'sync_state.json'):
    """
    Save the current synchronization state to a JSON file.
    """
    with open(sync_state_file, 'w') as f:
        json.dump(sync_state, f, indent=4)

def is_file_modified(file, sync_state):
    """
    Check if a file is new or has been modified since last sync.
    """
    file_hash = hashlib.md5(file['id'].encode()).hexdigest()
    
    # Check if file is in processed files
    if file_hash not in sync_state['processed_files']:
        return True
    
    stored_file_info = sync_state['processed_files'].get(file_hash, {})
    return file.get('modifiedTime') != stored_file_info.get('modified_time')

def download_file_from_drive(drive_service, file_id: str, file_name: str) -> io.BytesIO:
    log_step(f"Downloading file: {file_name}")
    request = drive_service.files().get_media(fileId=file_id)
    file_content = io.BytesIO()
    downloader = MediaIoBaseDownload(file_content, request)
    done = False
    while not done:
        _, done = downloader.next_chunk()
    file_content.seek(0)
    log_step(f"Download completed: {file_name}")
    return file_content

def upload_to_gcp_bucket(
    storage_client, 
    bucket_name: str, 
    file_content: io.BytesIO, 
    file_name: str, 
    root_folder_name: str,
    subfolder: str = ''
) -> str:
    
    file_content.seek(0)

    # Construct blob path with root folder name, subfolder, and file name
    if subfolder:
        blob_path = f"{root_folder_name}/{subfolder}/{file_name}"
    else:
        blob_path = f"{root_folder_name}/{file_name}"
    
    log_step(f"Uploading to GCP bucket: {blob_path}")
    
    # Create bucket and blob
    bucket = storage_client.bucket(bucket_name)
    blob = bucket.blob(blob_path)
    
    # Upload file
    blob.upload_from_file(file_content)
    
    log_step(f"Upload completed: {blob_path}")
    
    return blob_path

def extract_text_from_file(file_content: io.BytesIO, file_name: str) -> str:
    """
    Extract text from different file formats.
    """
    try:
        log_step(f"Starting text extraction for {file_name}")
        import io
        text = ""
            
        file_size = len(file_content.getvalue())
        log_step(f"Processing {file_name} ({file_size} bytes)")

        if file_name.endswith('.txt'):
            text = file_content.getvalue().decode('utf-8')

        elif file_name.endswith('.pdf'):
            from PyPDF2 import PdfReader
            
            try:
                reader = PdfReader(file_content)
                
                # Check if PDF is encrypted
                if reader.is_encrypted:
                    log_step(f"PDF {file_name} is encrypted. Attempting decryption.")
                    
                    # List of common passwords to try
                    common_passwords = [
                        '',  # Empty password
                        'password',
                        '123456',
                        file_name.split('.')[0],  # Filename without extension
                    ]
                    
                    decrypted = False
                    for pwd in common_passwords:
                        try:
                            if reader.decrypt(pwd):
                                log_step(f"Successfully decrypted PDF with password: {pwd}")
                                decrypted = True
                                break
                        except Exception:
                            continue
                    
                    # If decryption fails, log and skip file
                    if not decrypted:
                        log_step(f"Failed to decrypt PDF: {file_name}. Skipping file.")
                        return ""
                
                # Extract text from pages
                text = " ".join([page.extract_text() for page in reader.pages])
            
            except Exception as e:
                log_step(f"Error processing PDF {file_name}: {e}")
                return ""

        elif file_name.endswith('.docx'):
            from docx import Document
            doc = Document(file_content)
            text = " ".join([para.text for para in doc.paragraphs])

        elif file_name.endswith(('.py', '.R')):
            text = file_content.getvalue().decode('utf-8')
            return clean_code_text(text)

        # Handle Jupyter notebooks - extract only cell source code
        elif file_name.endswith('.ipynb'):
            import json
            notebook = json.load(file_content)
            cells = notebook.get('cells', [])
            # Only get source code from code cells, ignore outputs
            code_chunks = []
            for cell in cells:
                if cell.get('cell_type') == 'code':
                    source = cell.get('source', [])
                    if isinstance(source, list):
                        cell_code = ''.join(source)
                    else:
                        cell_code = source
                    # Clean each cell's code
                    cleaned_cell_code = clean_code_text(cell_code)
                    if cleaned_cell_code:  # Only add non-empty cells
                        code_chunks.append(cleaned_cell_code)
            return '\n\n'.join(code_chunks)

        elif file_name.endswith('.pptx'):
            try:
                import pptx
                prs = pptx.Presentation(file_content)
                full_text = []
                for slide in prs.slides:
                    for shape in slide.shapes:
                        if hasattr(shape, "text"):
                            full_text.append(shape.text)
                text = '\n'.join(full_text)
            except Exception as e:
                log_step(f"Error processing PowerPoint {file_name}: {e}")
                return ""
        log_step(f"Extracted {len(text)} characters from {file_name}")
        return text
    
    except Exception as e:
        log_step(f"Error extracting text from {file_name}: {str(e)}")
        return ""

def clean_code_text(text: str) -> str:
    # Split into lines
    lines = text.splitlines()
    
    # Clean each line and preserve indentation
    cleaned_lines = []
    last_line_empty = False
    
    for line in lines:
        cleaned_line = line.rstrip()
        
        # Handle empty lines
        if not cleaned_line:
            if not last_line_empty:  # Only keep one empty line
                cleaned_lines.append('')
                last_line_empty = True
        else:
            cleaned_lines.append(cleaned_line)
            last_line_empty = False
    
    # Join lines back together
    return '\n'.join(cleaned_lines)

def clean_text(text: str) -> str:
    """Enhanced text cleaning with better handling of special cases."""
    if not text:
        return ""
        
    # Remove control characters
    text = ''.join(char for char in text if char.isprintable())
    
    # Replace multiple spaces with single space
    text = ' '.join(text.split())
    
    # Remove very long strings that might be binary data
    MAX_TOKEN_LENGTH = 100
    words = text.split()
    cleaned_words = [word for word in words if len(word) <= MAX_TOKEN_LENGTH]
    
    return ' '.join(cleaned_words)


def split_text_into_chunks(text: str, chunk_size: int = 2000, chunk_overlap: int = 300) -> List[str]:
    """Split text into manageable chunks using RecursiveCharacterTextSplitter."""
    splitter = RecursiveCharacterTextSplitter(chunk_size=chunk_size, chunk_overlap=chunk_overlap, add_start_index=True)
    return splitter.split_text(text)


def generate_unique_id(index):
    # Use SHA-256 to create a more robust unique identifier
    return hashlib.sha256(str(index).encode()).hexdigest()[:16]

def sanitize_vector_id(vector_id):

    # Remove any characters that might cause issues
    sanitized = re.sub(r'[^a-zA-Z0-9_\-]', '_', vector_id)

    return sanitized[:512]

def create_pinecone_index_if_not_exists():
    """
    Create Pinecone index if it doesn't already exist.
    """
    log_step("Checking Pinecone index existence...")
    
    # Check if index exists
    existing_indexes = pc.list_indexes()
    
    # If index doesn't exist, create it
    if not any(index.name == INDEX_NAME for index in existing_indexes):
        log_step(f"Creating Pinecone index: {INDEX_NAME}")
        pc.create_index(
            name=INDEX_NAME,
            dimension=EMBEDDING_DIMENSION,
            metric='cosine',
            spec=ServerlessSpec(
                cloud='aws',
                region='us-east-1'
            )
        )
        log_step(f"Pinecone index {INDEX_NAME} created successfully.")
    else:
        log_step(f"Pinecone index {INDEX_NAME} already exists.")


def embed_and_save_to_pinecone(text_chunks: List[str], file_name: str, folder_name: str = ''):
    if not text_chunks:
        log_step(f"Warning: No text chunks to process for {file_name}")
        return
        
    log_step(f"Starting to process {len(text_chunks)} chunks for {file_name}")
    
    try:
        create_pinecone_index_if_not_exists()
        pinecone_index = pc.Index(INDEX_NAME)
        
        # Process in batches of 100 for better stability
        batch_size = 100
        vectors = []
        success_count = 0
        
        for i, chunk in enumerate(text_chunks):
            try:
                if not chunk.strip():
                    log_step(f"Skipping empty chunk {i} in {file_name}")
                    continue
                    
                # Log progress for large files
                if i % 100 == 0:
                    log_step(f"Processing chunk {i}/{len(text_chunks)} for {file_name}")
                
                embedding = EMBEDDING_MODEL.embed_query(chunk)
                unique_id = generate_unique_id(i)
                vector_id = sanitize_vector_id(f"{folder_name}_{file_name}_{unique_id}")
                
                vectors.append({
                    "id": vector_id,
                    "values": embedding,
                    "metadata": {
                        "text": chunk,
                        "subfolder": folder_name,
                        "source": file_name
                    }
                })
                
                # Upload when batch is full
                if len(vectors) >= batch_size:
                    pinecone_index.upsert(vectors)
                    success_count += len(vectors)
                    log_step(f"Successfully uploaded batch of {len(vectors)} vectors for {file_name}")
                    vectors = []
                    
            except Exception as e:
                log_step(f"Error processing chunk {i} from {file_name}: {str(e)}")
                continue
        
        # Upload any remaining vectors
        if vectors:
            pinecone_index.upsert(vectors)
            success_count += len(vectors)
            log_step(f"Successfully uploaded final batch of {len(vectors)} vectors for {file_name}")
            
        log_step(f"Completed processing {file_name}. Successfully uploaded {success_count}/{len(text_chunks)} chunks")
            
    except Exception as e:
        log_step(f"Fatal error in embed_and_save_to_pinecone for {file_name}: {str(e)}")
        raise


def process_new_or_modified_file(
    drive_service, 
    storage_client, 
    file, 
    root_folder_name, 
    sync_state, 
    parent_path: str = ''
):
    """
    Process and upload a new or modified file.
    """
    file_name = file['name']
    file_hash = hashlib.md5(file['id'].encode()).hexdigest()
    
    log_step(f"Processing file: {file_name}")
    
    # Download file
    file_content = download_file_from_drive(drive_service, file['id'], file_name)
    
    # Construct subfolder path
    subfolder = parent_path if parent_path else ''
    
    # Upload to GCP bucket
    gcp_path = upload_to_gcp_bucket(
        storage_client, 
        bucket_name=bucket_name,
        file_content=file_content,
        file_name=file_name,
        root_folder_name=root_folder_name,
        subfolder=subfolder
    )
    
    # Extract text
    file_content.seek(0)
    text = extract_text_from_file(file_content, file_name)
    
    # Clean and chunk text for other file types
    cleaned_text = clean_text(text)
    chunks = split_text_into_chunks(cleaned_text)
    
    # Embed and save to Pinecone
    embed_and_save_to_pinecone(chunks, file_name, parent_path)
    
    # Update sync state
    sync_state['processed_files'][file_hash] = {
        'file_id': file['id'],
        'gcp_path': gcp_path,
        'modified_time': file.get('modifiedTime'),
        'parent_path': parent_path
    }
    
    # Save updated sync state
    save_sync_state(sync_state)
    
    log_step(f"File {file_name} processed and uploaded successfully.")

def create_drive_service(service_account_path: str):
    log_step("Starting authentication with Google Drive...")
    try:
        credentials = service_account.Credentials.from_service_account_file(
            service_account_path, 
            scopes=['https://www.googleapis.com/auth/drive']
        )
        drive_service = build('drive', 'v3', credentials=credentials)
        log_step("Authentication with Google Drive completed successfully.")
        return drive_service
    except Exception as e:
        log_step(f"Authentication failed: {e}")
        raise

def create_storage_client(service_account_path: str):
    log_step("Initializing Google Cloud Storage client...")
    try:
        storage_client = storage.Client.from_service_account_json(service_account_path)
        log_step("Google Cloud Storage client initialized successfully.")
        return storage_client
    except Exception as e:
        log_step(f"Google Cloud Storage client initialization failed: {e}")
        raise

def get_root_folder_name(drive_service, root_folder_id: str, shared_drive_id: str) -> str:
    log_step(f"Retrieving root folder name for folder ID: {root_folder_id}")
    try:
        folder_metadata = drive_service.files().get(
            fileId=root_folder_id, 
            supportsAllDrives=True,
            fields='name'
        ).execute()
        root_folder_name = folder_metadata.get('name', 'Unnamed_Folder')
        log_step(f"Root folder name found: {root_folder_name}")
        return root_folder_name
    except Exception as e:
        log_step(f"Error retrieving root folder name: {e}")
        return 'Unnamed_Folder'

def get_files_in_folder(
    drive_service,
    folder_id: str,
    shared_drive_id: str
) -> List[Dict[str, Any]]:
    log_step(f"Scanning folder with ID: {folder_id}")
    
    # Create the extensions query separately for better readability
    extensions_query = ' or '.join([f"name contains '{ext[1:]}'" for ext in SUPPORTED_EXTENSIONS])
    
    # Build query to filter files
    query_parts = [
        f"'{folder_id}' in parents",
        "trashed=false",
        f"(mimeType='application/vnd.google-apps.folder' or ({extensions_query}))"
    ]
   
    results = drive_service.files().list(
        q=" and ".join(query_parts),
        supportsAllDrives=True,
        includeItemsFromAllDrives=True,
        corpora='drive',
        driveId=shared_drive_id,
        fields="files(id, name, modifiedTime, mimeType, parents)"
    ).execute()
   
    # Filter files by supported extensions
    filtered_files = [
        file for file in results.get('files', [])
        if file['mimeType'] == 'application/vnd.google-apps.folder' or
           is_supported_file(file['name'])
    ]
   
    log_step(f"Found {len(filtered_files)} files/folders")
    return filtered_files


def is_supported_file(filename: str) -> bool:
    file_ext = os.path.splitext(filename)[1].lower()
    return file_ext in SUPPORTED_EXTENSIONS


def get_new_files_info(sync_state: Dict[str, Any], current_files: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    new_files = []
    for file in current_files:
        file_hash = hashlib.md5(file['id'].encode()).hexdigest()
        if file_hash not in sync_state['processed_files']:
            new_files.append({
                'name': file['name'],
                'id': file['id'],
                'modifiedTime': file['modifiedTime'],
                'path': sync_state['processed_files'].get(file_hash, {}).get('parent_path', '')
            })
    return new_files

def sync_drive_folder(
    service_account_path: str, 
    bucket_name: str, 
    shared_drive_id: str, 
    root_folder_id: str
):
    """
    Synchronize files from a Google Drive folder to GCP and Pinecone.
    Supports incremental sync by tracking processed files.
    """
    log_step("Starting Incremental Drive Synchronization")
    
    # Load existing sync state
    sync_state = load_sync_state()
    
    # Create services
    drive_service = create_drive_service(service_account_path)
    storage_client = create_storage_client(service_account_path)
    
    # Get root folder name
    root_folder_name = get_root_folder_name(drive_service, root_folder_id, shared_drive_id)
    
    def process_folder(folder_id: str, parent_path: str = ''):
        # Get files in current folder
        files = get_files_in_folder(drive_service, folder_id, shared_drive_id)
        
        for file in files:
            # If it's a folder, recursively process
            if file['mimeType'] == 'application/vnd.google-apps.folder':
                new_path = f"{parent_path}/{file['name']}" if parent_path else file['name']
                log_step(f"Entering folder: {new_path}")
                process_folder(file['id'], new_path)
            else:
                # Only process new or modified files
                if is_file_modified(file, sync_state):
                    process_new_or_modified_file(
                        drive_service, 
                        storage_client, 
                        file, 
                        root_folder_name, 
                        sync_state,
                        parent_path
                    )
    
    # Start processing from root folder
    process_folder(root_folder_id)
    
    # Update last sync time
    sync_state['last_sync_time'] = int(time.time())
    save_sync_state(sync_state)
    
    log_step("Incremental Synchronization completed successfully.")


async def async_sync_drive_folder(
    service_account_path: str,
    bucket_name: str,
    shared_drive_id: str,
    root_folder_id: str
) -> List[Dict[str, Any]]:
    """
    Asynchronous version of sync_drive_folder that returns information about new files.
    """
    log_step("Starting Async Drive Synchronization")
    
    # Load existing sync state
    sync_state = load_sync_state()
    new_files = []
    
    # Create services
    drive_service = create_drive_service(service_account_path)
    storage_client = create_storage_client(service_account_path)
    
    # Get root folder name
    root_folder_name = get_root_folder_name(drive_service, root_folder_id, shared_drive_id)
    
    async def process_folder(folder_id: str, parent_path: str = '') -> List[Dict[str, Any]]:
        folder_new_files = []
        files = get_files_in_folder(drive_service, folder_id, shared_drive_id)
        
        for file in files:
            if file['mimeType'] == 'application/vnd.google-apps.folder':
                new_path = f"{parent_path}/{file['name']}" if parent_path else file['name']
                folder_files = await process_folder(file['id'], new_path)
                folder_new_files.extend(folder_files)
            else:
                if is_file_modified(file, sync_state):
                    process_new_or_modified_file(
                        drive_service,
                        storage_client,
                        file,
                        root_folder_name,
                        sync_state,
                        parent_path
                    )
                    folder_new_files.append({
                        'name': file['name'],
                        'path': parent_path,
                        'modifiedTime': file['modifiedTime']
                    })
        
        return folder_new_files
    
    # Process root folder
    new_files = await process_folder(root_folder_id)
    
    # Update sync state
    sync_state['last_sync_time'] = int(time.time())
    save_sync_state(sync_state)
    
    log_step("Async Synchronization completed successfully.")
    return new_files

def schedule_sync():
    """
    Schedule automated synchronization every 30 minutes.
    """
    sync_drive_folder(
        service_account_path='client_credentials.json',
        bucket_name='revology-rag-llm',
        shared_drive_id='0APBfrgN9hJi8Uk9PVA',
        root_folder_id='16OvQLVo-3ZvfdCI6P2BnVimmVNMwbdi6'
    )



@app.post("/trigger/manual")
async def manual_sync(background_tasks: BackgroundTasks):
    """
    API endpoint for manual synchronization.
    Returns information about new files processed.
    """
    try:
        new_files = await async_sync_drive_folder(
            service_account_path=service_account_path,
            bucket_name=bucket_name,
            shared_drive_id=shared_drive_id,
            root_folder_id=root_folder_id
        )
        
        return {
            "status": "success",
            "message": "Synchronization completed successfully",
            "new_files": new_files,
            "timestamp": datetime.now().isoformat()
        }
    except Exception as e:
        return {
            "status": "error",
            "message": str(e),
            "timestamp": datetime.now().isoformat()
        }


import uvicorn
if __name__ == "__main__":
    uvicorn.run(app, host="0.0.0.0", port=8000)

