import requests
import os

def analyze_sentiment(text, api_token):
    api_url = "https://api-inference.huggingface.co/models/distilbert-base-uncased-finetuned-sst-2-english"
    headers = {"Authorization": f"Bearer {api_token}"}
    payload = {"inputs": text}
    try:
        response = requests.post(api_url, headers=headers, json=payload, timeout=10)
        response.raise_for_status()
        result = response.json()
        if isinstance(result, list) and len(result) > 0:
            print("Results:")
            for item in result[0]:
                label = item.get('label')
                score = item.get('score')
                print(f"  - {label}: {score:.3f}")
            return result[0]
        else:
            print("Unexpected response format:", result)
            return None
    except requests.exceptions.RequestException as e:
        print("Request failed:", e)
        return None

def main():
    api_token = os.getenv("HUGGINGFACE_API_TOKEN") or "YOUR_HUGGINGFACE_API_TOKEN"
    if api_token == "YOUR_HUGGINGFACE_API_TOKEN":
        print("Warning: Please set your Hugging Face API token in the code or as the HUGGINGFACE_API_TOKEN environment variable.")
    print("Hugging Face Sentiment Analysis")
    print("Type 'quit' to exit.\n")
    while True:
        user_text = input("Enter text for sentiment analysis: ")
        if user_text.strip().lower() == "quit":
            print("Exiting.")
            break
        if not user_text.strip():
            print("Please enter some text.")
            continue
        analyze_sentiment(user_text, api_token)
        print("-" * 40)

if __name__ == "__main__":
    main()