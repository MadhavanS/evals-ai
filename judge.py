import ollama
import json

def get_judge_score(question, expected, actual):
    """Uses Llama to act as a Professor grading a student's answer"""
    
    prompt = f"""
    You are an expert grader. Compare the STUDENT ANSWER to the GROUND TRUTH for the given QUESTION.
    
    QUESTION: {question}
    GROUND TRUTH: {expected}
    STUDENT ANSWER: {actual}
    
    Grade the student on a scale of 1 to 5:
    1: Completely wrong or irrelevant.
    2: Mentions some correct terms but misses the point.
    3: Correct but missing key details or very poorly formatted.
    4: Mostly correct, slight inaccuracies or too much fluff.
    5: Perfect accuracy and matches the intent of the ground truth.

    Return ONLY a JSON object like this:
    {{"score": 5, "reasoning": "Explain your choice in one sentence"}}
    """
    response = ollama.chat(
        model="llama3.2",
        messages=[{'role': 'user', 'content': prompt, }],
        format="json"
    )
    return json.loads(response['message']['content'])

def get_conciseness_score(question, actual):
    prompt = f"""
    You are a Quality Assurance Judge. Rate the CONCISENESS of the STUDENT ANSWER.
    
    QUESTION: {question}
    STUDENT ANSWER: {actual}
    
    CRITERIA:
    - The answer should be direct and skip unnecessary fluff (like "Ooh, let me explain!").
    - It should provide the maximum information with minimum words.
    
    SCORING RUBRIC:
    5: Extremely concise. No wasted words.
    3: Correct, but contains conversational filler or redundant sentences.
    1: Very wordy. Takes a long time to get to the point.

    Return ONLY a JSON object:
    {{"conciseness_score": int, "explanation": "string"}}
    """

    response = ollama.chat(
        model='llama3.2', 
        messages=[{'role': 'user', 'content': prompt}],
        format='json'
    )
    return json.loads(response['message']['content'])

# --- Let's test it on your Photosynthesis result ---
test_q = "What is the process of photosynthesis?"
test_exp = "Plants use sunlight to turn CO2 and water into food."
test_act = "Photosynthesis is the process by which plants, algae, and some bacteria use sunlight, water and carbon dioxide to create oxygen and energy in the form of sugar."

result = get_judge_score(test_q, test_exp, test_act)
print(f"Judge Score: {result['score']}/5")
print(f"Reasoning: {result['reasoning']}")

conciseness_result = get_conciseness_score(test_q, test_act)
print(f"Conciseness Score: {conciseness_result['conciseness_score']}/5")
print(f"Explanation: {conciseness_result['explanation']}")
