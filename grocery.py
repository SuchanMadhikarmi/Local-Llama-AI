import ollama
import os

model  ="llama3.2"

input_file = "./data/grocery_list.txt"

output_file = "./data/categorized_grocery_list.txt"

#check if the input file exists
if not os.path.exists(input_file):
    raise FileNotFoundError(f"Input file '{input_file}' does not exist.")

#read the grocery list from the input file
with open(input_file, "r") as f:
    grocery_list = f.read().strip().split("\n")

#prompt for the model
prompt = f"Categorize the following grocery items into categories like fruits, vegetables, dairy, meats, grains, and others. Provide the output in the format 'Category: item1, item2, ...'.\n\nGrocery List:\n" + "\n".join(grocery_list)

#send the prompt to the model
response = ollama.chat(model=model, messages=[{"role": "user", "content": prompt}])

#extract the categorized list from the response
categorized_list = response["message"]["content"]

#write the categorized list to the output file
with open(output_file, "w") as f:
    f.write(categorized_list)

print("Grocery list categorized and saved to", output_file)

