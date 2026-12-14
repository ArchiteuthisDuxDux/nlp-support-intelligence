"""Manual smoke check using the shared resolver and its optional 4-bit setting."""


def main():
    from llm_intent_resolver import resolve_intent_with_llm
    query = "Why is my card payment being declined?"
    print("Query:", query)
    print(resolve_intent_with_llm(query, top_k=5))


if __name__ == "__main__":
    main()
