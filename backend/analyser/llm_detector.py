import re
import requests # for the api call
import os
from dotenv import load_dotenv
load_dotenv()
HF_TOKEN = os.getenv("HF_API_KEY")


# For Strict structured output function: 
def build_prompts(email_text, urls):
    prompt = f"""
    You are a Cybersecurity analyst specializing in phishing detection.
    
    Analyze the following email for phishing indicators.
    
    Look for these signs:
    - Urgent requests / threat of account suspension
    - Credential harvesting / login links
    - Financial scams / billing updates
    - Suspicious links / shorteners / lookalike domains
    - Impersonation of trusted brands
    - Generic greetings (e.g. "Dear Customer")
    
    Email Content:
    {email_text}

    Extracted URLs:
    {urls}

    Risk Score Guidelines (Be Accurate):
    - 90-100: Definitive Phishing (clear password resets, account suspension warnings with links, urgent payment requests, or fake login portals).
    - 50-89: Highly Suspicious (generic brand alerts, urgent notifications, suspicious link combinations, or unverified sender info).
    - 20-49: Slightly Suspicious (mild urgency, generic greetings, marketing promotions, but no active threat links or harvesting).
    - 0-19: Safe (normal newsletter, personal message, work update, or friendly email with no calls to action or suspicious requests).

    Respond ONLY in this format:
    
    Risk score: <0-100>
    
    Indicators:
    - Indicators 1
    - Indicators 2
    - Indicators 3
    
    Explanations:
    Short explanation of why the email is suspicious or safe.
    """
    return prompt

API_URL = "https://router.huggingface.co/v1/chat/completions"
headers = {
    "Authorization": f"Bearer {HF_TOKEN}",
    "Content-Type": "application/json"
}

def query_llm(prompt):
    payload = {
        "model": "meta-llama/Llama-3.1-8B-Instruct",
        "messages": [
            {"role": "user", "content": prompt}
        ],
        "max_tokens": 300,
        "temperature": 0.2
    }

    try:
        response = requests.post(API_URL, headers=headers, json=payload)
        response.raise_for_status()
        data = response.json()
        if "choices" in data and len(data["choices"]) > 0:
            return data["choices"][0]["message"]["content"]
        else:
            print("API response format error:", data)
            return "Error: Unexpected API response format."
    except Exception as e:
        print("API request failed:", e)
        if 'response' in locals() and response is not None:
            try:
                print("Response content:", response.text)
            except Exception:
                pass
        return f"Error: Failed to query LLM. {e}"

def parse_risk_score(text):
    match = re.search(r"Risk\s*score\s*:\s*(\d+)", text, re.IGNORECASE)
    if match:
        return int(match.group(1))
    return 0

# Combining all three functions: 

def llm_score(email_text, urls):

    # it will build the prompt:
    prompt = build_prompts(email_text, urls)

    # now, we will send the prompt to llms:
    response_text = query_llm(prompt)

    # we will extract the risk score:
    score = parse_risk_score(response_text)

    return score, response_text