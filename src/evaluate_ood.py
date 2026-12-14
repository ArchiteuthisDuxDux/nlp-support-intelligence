from predict_intent import predict_intent


ood_examples = [
    "My cat has been sick for three days",
    "What is the weather like tomorrow?",
    "How do I install Python?",
    "Who won the football match yesterday?",
    "Can you recommend a good movie?",
    "My laptop keeps overheating",
    "What is the capital of France?",
    "How many calories are in an apple?",
    "I need help writing my resume",
    "What time does the train leave?",
    "My internet connection is very slow",
    "How do I cook pasta?",
    "Explain quantum mechanics",
    "My phone screen is broken",
    "Where can I buy a new keyboard?",
    "What is machine learning?",
    "Can you translate this sentence into Spanish?",
    "My dog refuses to eat",
    "How do I reset Windows?",
    "What are the symptoms of flu?",
]


fallback_count = 0

for text in ood_examples:
    result = predict_intent(text)

    if result["fallback"]:
        fallback_count += 1

    print(
        f"{result['confidence']:.4f} | "
        f"{result['fallback']} | "
        f"{result['intent']} | "
        f"{text}"
    )


ood_recall = fallback_count / len(ood_examples)

print("\nOOD fallback recall:")
print(f"{ood_recall:.4f}")