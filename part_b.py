import sqlite3
from langchain_ollama import ChatOllama
from langchain.agents import create_agent
from langchain.tools import tool

conn = sqlite3.connect("agent_memory.db", check_same_thread=False)
cursor = conn.cursor()
cursor.execute("CREATE TABLE IF NOT EXISTS memory (info TEXT)")
conn.commit()

@tool
def save_to_memory(info: str) -> str:
    """Saves user information to the database. Use this when the user tells you their name, preferences, or personal details."""
    cursor.execute("INSERT INTO memory (info) VALUES (?)", (info,))
    conn.commit()
    return f"SUCCESS: Saved '{info}' to database."

@tool
def search_memory() -> str:
    """Retrieves all previously saved user information from the database."""
    cursor.execute("SELECT info FROM memory")
    results = cursor.fetchall()
    if results:
        return f"FOUND IN DATABASE: {', '.join([row[0] for row in results])}"
    return "No memories found in database."

llm = ChatOllama(model="llama3.2:3b")
agent = create_agent(
    model=llm,
    tools=[save_to_memory, search_memory],
    system_prompt="""You are a memory bot. You MUST follow these rules:
1. If the user tells you their name or personal details, you MUST immediately call the 'save_to_memory' tool.
2. If the user asks a question about themselves, you MUST call the 'search_memory' tool. 
3. After calling 'search_memory', you MUST reply by saying exactly: "Based on my database memory: " followed by the tool's output."""
)

if __name__ == "__main__":
    print("--- TESTING MEMORY AGENT ---")
    
    print("\nUser: My name is Alex and I love pizza.")
    response = agent.invoke({"messages": [{"role": "user", "content": "My name is Alex and I love pizza."}]})
    
    for msg in response["messages"]:
        if msg.type == "tool":
            print(f"  [Tool Output]: {msg.content}")
    print("Agent:", response["messages"][-1].content)

    print("\nUser: What is my name and what food do I like?")
    response2 = agent.invoke({"messages": [{"role": "user", "content": "What is my name and what food do I like?"}]})
    
    for msg in response2["messages"]:
        if msg.type == "tool":
            print(f"  [Tool Output]: {msg.content}")
    print("Agent:", response2["messages"][-1].content)