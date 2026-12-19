import ollama

reply = ollama.chat(
    model="llama3.2",
    messages=[{"role": "user",
               "content": "In 2 simple sentences, what is a knowledge graph?"}],
)
print(reply["message"]["content"])