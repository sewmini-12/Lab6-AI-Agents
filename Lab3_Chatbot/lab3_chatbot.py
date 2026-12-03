import ollama

print("Chatbot started! Type 'exit' to quit.")
while True:
    user_input = input("You: ")
    if user_input.lower() == 'exit': break
    response = ollama.chat(model='llama3.2:3b', messages=[{'role': 'user', 'content': user_input}])
    print(f"Bot: {response['message']['content']}")