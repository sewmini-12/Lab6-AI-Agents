import ollama

print("--- Zero Shot ---")
print(ollama.chat(model='llama3.2:3b', messages=[{'role': 'user', 'content': "Classify this sentiment: 'The food was amazing!'"}])['message']['content'])