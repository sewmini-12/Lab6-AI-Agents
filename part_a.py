import pyautogui
import time
from langchain_ollama import ChatOllama  # <--- Changed to ChatOllama
from langchain.agents import create_agent
from langchain.tools import tool

@tool
def open_calculator(expression: str) -> str:
    """Opens Windows Calculator and types the math expression."""
    try:
        pyautogui.press('win')
        time.sleep(1)
        pyautogui.write('calculator')
        time.sleep(1)
        pyautogui.press('enter')
        time.sleep(2)
        pyautogui.write(expression)
        pyautogui.press('enter')
        return f"Successfully typed {expression} into the calculator."
    except Exception as e:
        return str(e)

llm = ChatOllama(model="llama3.2:3b")

agent = create_agent(
    model=llm,
    tools=[open_calculator],
    system_prompt="You are a helpful assistant. Use the calculator tool to perform math calculations when asked."
)

if __name__ == "__main__":
    print("Testing Calculator Agent...")
    response = agent.invoke({
        "messages": [{"role": "user", "content": "Calculate 7 * 4 using expression '7*4'"}]
    })
    print("\nFinal Answer:", response["messages"][-1].content)