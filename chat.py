import os
from dotenv import load_dotenv
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder # <-- New Import
from langchain_core.runnables.history import RunnableWithMessageHistory # <-- New Import
from langchain_core.chat_history import InMemoryChatMessageHistory

# Load environment variables
load_dotenv() 
api_key = os.getenv('GOOGLE_API_KEY')

# Instantiate the chat model
llm = ChatGoogleGenerativeAI(model="gemini-1.5-pro", api_key=api_key)


# 1. Define a template with a history placeholder
#    - The `MessagesPlaceholder` is crucial for where the conversation history will go.
template = ChatPromptTemplate.from_messages([
    ("system", "You are a friendly and helpful programming assistant. Keep your answers concise."),
    MessagesPlaceholder(variable_name="history"), # <-- Placeholder for conversation history
    ("user", "{input}") 
])

# 2. Create the base chain
chain = template | llm

# 3. Create a simple in-memory store for session histories
store = {}
def get_session_history(session_id: str):
    if session_id not in store:
        store[session_id] = InMemoryChatMessageHistory()
    return store[session_id]

# 4. Wrap the chain with RunnableWithMessageHistory
with_message_history = RunnableWithMessageHistory(
    chain,
    get_session_history,
    input_messages_key="input",
    history_messages_key="history",
)

# 5. Simulate a multi-turn conversation
session_id = "my-unique-session-id"

# First turn: A question
response1 = with_message_history.invoke(
    {"input": "Hi, my name is Alice."},
    config={"configurable": {"session_id": session_id}},
)
print(response1.content)
# Expected output: "Hello Alice! How can I help you today?"

# Second turn: A question that requires memory
response2 = with_message_history.invoke(
    {"input": "What is my name?"},
    config={"configurable": {"session_id": session_id}},
)
print(response2.content)
# Expected output: "Your name is Alice."