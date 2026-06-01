import json
from datetime import datetime
from llm.github_models import list_models, run_prompt


if __name__ == "__main__":
    # model ids: auto, claude-haiku-4.5, claude-sonnet-4.5, claude-sonnet-4.6,
    # gemini-2.5-pro, gemini-3-flash-preview, gemini-3.1-pro-preview, gemini-3.5-flash,
    # gpt-4.1, gpt-5-mini, gpt-5.2, gpt-5.2-codex, gpt-5.3-codex, gpt-5.4,
    # gpt-5.4-mini, raptor-mini-preview

    prompt = "What is retrieval-augmented generation in 3 sentences?"
    models = list_models()[0:]
    results = []
    for model in models:   
        for t in [0.0, 0.2,0.5,0.7, 0.9,1.0, 1.5]:
            print(f"Model: {model['id']} | Temp: {t}")
            try:
                response = run_prompt(
                    prompt,
                    model=model["id"],
                    system="You are a helpful assistant.",
                    temperature=t,
                    #max_tokens=512,
                )
                print("Response:", response)
                results.append({
                    "model_id": model["id"],
                    "model_name": model["name"],
                    "context_size": model["context_size"],
                    "capabilities": model["capabilities"],
                    "temperature": t,
                    "prompt": prompt,
                    "response": response,
                    "error": None,
                })
            except Exception as e:
                print(f"  ERROR: {e}")
                results.append({
                    "model_id": model["id"],
                    "model_name": model["name"],
                    "context_size": model["context_size"],
                    "capabilities": model["capabilities"],
                    "temperature": t,
                    "prompt": prompt,
                    "response": None,
                    "error": str(e),
                })
            print()

    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    output_file = f"results_{timestamp}.json"
    with open(output_file, "w") as f:
        json.dump(results, f, indent=2)

    print(f"Saved {len(results)} results to {output_file}")

