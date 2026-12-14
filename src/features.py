import pandas as pd

def build_text_features(texts):
    df = pd.DataFrame({"text": texts})

    df["char_len"] = df["text"].str.len()
    df["word_count"] = df["text"].str.split().str.len()

    df["digit_count"] = df["text"].str.count(r"\d")
    df["question_count"] = df["text"].str.count(r"\?")
    df["exclamation_count"] = df["text"].str.count(r"!")

    df["uppercase_cunt"] = df["text"].apply(
        lambda x: sum(1 for c in x if c.isupper())
    )

    df["contains_card"] = (
        df["text"]
        .str.lower()
        .str.contains(r"\bcard\b", regex = True)
        .astype(int)
    )

    df["contains_cash"] = (
        df["text"]
        .str.lower()
        .str.contains(r"\bcash\b", regex=True)
        .astype(int)
    )

    df["contains_payment"] = (
        df["text"]
        .str.lower()
        .str.contains(r"\bpayment\b", regex = True)
        .astype(int)
    )

    return df.drop(columns = ["text"])


if __name__ == "__main__":
    examples = [
        "Why was my card declined?",
        "I transferred 500 dollars yesterday!",
        "Where is my cash?"
    ]

    print(build_text_features(examples))