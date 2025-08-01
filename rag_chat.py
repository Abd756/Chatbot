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

# 1. Initialize the LLM
llm = ChatGoogleGenerativeAI(model="gemini-1.5-pro", api_key=api_key)

# 2. Initialize the same embedding model used in injest.py
embedding_model = GoogleGenerativeAIEmbeddings(model="models/embedding-001")

# 3. CONNECT TO CHROMADB - This is the key step!
vectorstore = Chroma(
    persist_directory="./chroma_db",  # Same directory as injest.py
    embedding_function=embedding_model  # Same embedding model
)

# 4. Create a retriever from the vector store
retriever = vectorstore.as_retriever(
    search_type="similarity",
    search_kwargs={"k": 3}  # Retrieve top 3 most relevant chunks
)

# 5. Create a prompt template that includes retrieved context
rag_prompt = ChatPromptTemplate.from_messages([
    ("system", """You are a helpful assistant. Use the following context to answer questions accurately.
    
    Context: {context}
    
    If you can't find the answer in the context, say so clearly."""),
    MessagesPlaceholder(variable_name="chat_history"),
    ("user", "{input}")
])

# 6. Create the RAG chain
# This combines document retrieval + generation
question_answer_chain = create_stuff_documents_chain(llm, rag_prompt)
rag_chain = create_retrieval_chain(retriever, question_answer_chain)

# 7. Add memory to the RAG chain
store = {}
def get_session_history(session_id: str):
    if session_id not in store:
        store[session_id] = InMemoryChatMessageHistory()
    return store[session_id]

# 8. Wrap with message history
conversational_rag_chain = RunnableWithMessageHistory(
    rag_chain,
    get_session_history,
    input_messages_key="input",
    history_messages_key="chat_history",
    output_messages_key="answer"
)

# 9. Test the RAG chatbot
session_id = "rag-session-1"

def chat_with_knowledge(question):
    response = conversational_rag_chain.invoke(
        {"input": question},
        config={"configurable": {"session_id": session_id}}
    )
    return response["answer"]

# Example usage
if __name__ == "__main__":
    print("🤖 RAG Chatbot with Knowledge Base")
    print("Ask questions about your knowledge.txt content!")
    print("Type 'quit' to exit\n")
    
    while True:
        user_input = input("You: ")
        if user_input.lower() == 'quit':
            break
            
        try:
            answer = chat_with_knowledge(user_input)
            print(f"Bot: {answer}\n")
        except Exception as e:
            print(f"Error: {e}\n")
