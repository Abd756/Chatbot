from fastapi import FastAPI, HTTPException, Request
from fastapi.staticfiles import StaticFiles
from fastapi.responses import HTMLResponse, JSONResponse
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
import uuid
import os
from dotenv import load_dotenv
from langchain_google_genai import ChatGoogleGenerativeAI, GoogleGenerativeAIEmbeddings
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder
from langchain_core.runnables.history import RunnableWithMessageHistory
from langchain_core.chat_history import InMemoryChatMessageHistory
from langchain_community.vectorstores import Chroma
from langchain.chains import create_retrieval_chain
from langchain.chains.combine_documents import create_stuff_documents_chain

# Load environment variables
load_dotenv()
api_key = os.getenv('GOOGLE_API_KEY')

# Initialize FastAPI app
app = FastAPI(title="RAG Chatbot API", description="A RAG-powered chatbot with knowledge base")

# Add CORS middleware for frontend communication
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Initialize RAG components (same as your rag_chat.py)
llm = ChatGoogleGenerativeAI(model="gemini-1.5-pro", api_key=api_key)
embedding_model = GoogleGenerativeAIEmbeddings(model="models/embedding-001")

try:
    vectorstore = Chroma(
        persist_directory="./chroma_db",
        embedding_function=embedding_model
    )
    retriever = vectorstore.as_retriever(
        search_type="similarity",
        search_kwargs={"k": 3}
    )
except Exception as e:
    print(f"Warning: Could not load ChromaDB. Make sure to run injest.py first. Error: {e}")
    retriever = None

# RAG prompt template
rag_prompt = ChatPromptTemplate.from_messages([
    ("system", """You are a helpful assistant. Use the following context to answer questions accurately.
    
    Context: {context}
    
    If you can't find the answer in the context, say so clearly."""),
    MessagesPlaceholder(variable_name="chat_history"),
    ("user", "{input}")
])

# Create RAG chain
if retriever:
    question_answer_chain = create_stuff_documents_chain(llm, rag_prompt)
    rag_chain = create_retrieval_chain(retriever, question_answer_chain)
else:
    rag_chain = None

# Session storage
store = {}
def get_session_history(session_id: str):
    if session_id not in store:
        store[session_id] = InMemoryChatMessageHistory()
    return store[session_id]

# Wrap with message history
if rag_chain:
    conversational_rag_chain = RunnableWithMessageHistory(
        rag_chain,
        get_session_history,
        input_messages_key="input",
        history_messages_key="chat_history",
        output_messages_key="answer"
    )

# Pydantic models for API requests/responses
class ChatMessage(BaseModel):
    message: str
    session_id: str = None

class ChatResponse(BaseModel):
    response: str
    session_id: str

class SessionCreate(BaseModel):
    pass

# Mount static files (for serving HTML, CSS, JS)
app.mount("/static", StaticFiles(directory="static"), name="static")

# API Routes
@app.get("/", response_class=HTMLResponse)
async def read_root():
    """Serve the main HTML page"""
    try:
        with open("static/index.html", "r", encoding="utf-8") as f:
            return HTMLResponse(content=f.read())
    except FileNotFoundError:
        return HTMLResponse(content="<h1>Frontend not found. Please create static/index.html</h1>")

@app.post("/api/chat", response_model=ChatResponse)
async def chat_endpoint(chat_request: ChatMessage):
    """Main chat endpoint"""
    try:
        if not rag_chain or not conversational_rag_chain:
            raise HTTPException(status_code=500, detail="RAG system not initialized. Run injest.py first.")
        
        # Generate session ID if not provided
        if not chat_request.session_id:
            chat_request.session_id = str(uuid.uuid4())
        
        # Get response from RAG chain
        response = conversational_rag_chain.invoke(
            {"input": chat_request.message},
            config={"configurable": {"session_id": chat_request.session_id}}
        )
        
        return ChatResponse(
            response=response["answer"],
            session_id=chat_request.session_id
        )
    
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Error processing chat: {str(e)}")

@app.post("/api/new-session")
async def create_new_session():
    """Create a new chat session"""
    session_id = str(uuid.uuid4())
    return {"session_id": session_id}

@app.get("/api/sessions/{session_id}/history")
async def get_session_history_api(session_id: str):
    """Get chat history for a session"""
    if session_id in store:
        history = store[session_id]
        messages = []
        for msg in history.messages:
            messages.append({
                "type": msg.type,
                "content": msg.content
            })
        return {"session_id": session_id, "messages": messages}
    else:
        return {"session_id": session_id, "messages": []}

@app.delete("/api/sessions/{session_id}")
async def clear_session(session_id: str):
    """Clear a chat session"""
    if session_id in store:
        del store[session_id]
    return {"message": "Session cleared"}

@app.get("/api/health")
async def health_check():
    """Health check endpoint"""
    return {
        "status": "healthy",
        "rag_system": "initialized" if rag_chain else "not_initialized",
        "sessions_count": len(store)
    }

if __name__ == "__main__":
    import uvicorn
    print("🚀 Starting RAG Chatbot API...")
    print("📝 Make sure you've run 'python injest.py' first to create the knowledge base!")
    print("🌐 Access the app at: http://localhost:8000")
    uvicorn.run(app, host="127.0.0.1", port=8000)
