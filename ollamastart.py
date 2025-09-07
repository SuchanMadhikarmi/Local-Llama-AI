# import ollama

# response = ollama.list()


# res = ollama.chat(
#   model="llama3.2",
#   messages=[
#     {
#       "role": "user", "content": "write me down the lyrics of the song sicko mode by travis scott?"
#     }
#   ]
# )

# print(res["message"]["content"])


#Creating a an ollama model from llama3.2


import ollama

ollama.create(
    model="my-llama3.2",
    from_="llama3.2",
    system="You are a helpful assistant.",
    temperature=0.1
)
