import json
import ollama
from bert_score import score

def get_llama_response(prompt):
    """Calls your local Llama model via Ollama"""
    response = ollama.chat(
        model="llama3.2",
        messages=[{'role': 'user', 'content': prompt}]
    )
    return response['message']['content']

with open('quest.json', 'r') as f:
    dataset = json.load(f)

actual_outputs = []
for item in dataset:
    print(f"Llama is thinking about: {item['input']}")
    answer = get_llama_response(item['input'])
    actual_outputs.append(answer)

# calculate BERTScore exactly as before
references = [item['expected_output'] for item in dataset]
P, R, F1 = score(actual_outputs, references, lang="en")

# final report 
print("\n" + "="*50)
print("FINAL EVALUATION REPORT")
print("="*50)

#  F1 is a tensor. We convert it to a list of numbers for easier handling.
f1_scores = F1.tolist()

for i, row in enumerate(f1_scores):
    question = dataset[i]['input']
    expected = dataset[i]['expected_output']
    actual = actual_outputs[i]
    
    print(f"Q: {question}")
    print(f"Actual: {actual[:60]}...") # Print only the first 60 chars for brevity
    print(f"Score: {row:.4f}\n")
    print("-" * 20)

avg_score = sum(f1_scores) / len(f1_scores)
print(f"\nOVERALL BERSCORE: {avg_score:.4f}")

# for i, val in enumerate(dataset):
#     print(f"Q: {dataset[i]['input']} | Score: {val.item():.4f}\n")