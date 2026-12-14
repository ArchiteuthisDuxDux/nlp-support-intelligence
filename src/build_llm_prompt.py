from retrieve_context import retrieve_context


def build_intent_prompt(
    query: str,
    top_k: int = 5,
) -> str:

    results = retrieve_context(
        query,
        top_k=top_k,
    )

    candidate_blocks = []

    for result in results:

        candidate_blocks.append(
            f"""
Candidate {result['rank']}
Intent: {result['intent']}
Similarity: {result['score']:.4f}

{result['text']}
""".strip()
        )

    candidates_text = "\n\n".join(
        candidate_blocks
    )

    prompt = f"""
You are an intent classification system for banking support requests.

Your task is to classify the user request into exactly one of the candidate intents below.

Use the representative requests as semantic examples.

If none of the candidate intents reasonably matches the user request, return "out_of_scope".

User request:
{query}

Candidate intents:

{candidates_text}

Return ONLY valid JSON in this format:

{{
  "intent": "<intent_name or out_of_scope>",
  "confidence": <number between 0 and 1>,
  "reason": "<short explanation>"
}}
""".strip()

    return prompt


if __name__ == "__main__":

    query = "Why is my card payment being declined?"

    prompt = build_intent_prompt(
        query,
        top_k=5,
    )

    print(prompt)