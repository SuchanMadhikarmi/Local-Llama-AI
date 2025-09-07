import requests
import json

url = "http://localhost:11434/api/generate"

data = {
    "model": "llama3.2",
    "prompt": "what was the song runaway by kanye west about?",
    "stream": True   # <-- tell Ollama to stream tokens
}

with requests.post(url, json=data, stream=True) as response:
    if response.status_code == 200:
        for line in response.iter_lines():
            if line:
                decoded_line = line.decode("utf-8")
                try:
                    json_data = json.loads(decoded_line)
                    if "response" in json_data:
                        print(json_data["response"], end="", flush=True)
                except json.JSONDecodeError:
                    print(f"Failed to decode JSON: {decoded_line}")
    else:
        print(f"Error: {response.status_code} - {response.text}")
