"""Manual smoke check; importing this file does not run models."""


def main():
    from sentence_transformers import CrossEncoder
    
    
    MODEL_NAME = "cross-encoder/ms-marco-MiniLM-L-6-v2"
    
    
    model = CrossEncoder(MODEL_NAME)
    
    
    pairs = [
        [
            "Why was my card declined?",
            "My card payment was declined",
        ],
        [
            "Why was my card declined?",
            "How can I change my PIN?",
        ],
        [
            "Why was my card declined?",
            "When will my transfer arrive?",
        ],
    ]
    
    
    scores = model.predict(pairs)
    
    
    for pair, score in zip(pairs, scores):
        print(f"{score:.4f}")
        print("Query:    ", pair[0])
        print("Candidate:", pair[1])
        print()


if __name__ == "__main__":
    main()
