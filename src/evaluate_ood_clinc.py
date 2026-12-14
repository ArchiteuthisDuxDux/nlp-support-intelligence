from datasets import load_dataset

from predict_intent import predict_intent


dataset = load_dataset(
    "HYUKI5/clinc__clinc_oos",
    "plus",
)

intent_names = dataset["test"].features["intent"].names

OOS_ID = intent_names.index("oos")

print("OOS class id:", OOS_ID)


# Берём только реальные out-of-scope примеры
oos_samples = [
    row["text"]
    for row in dataset["test"]
    if row["intent"] == OOS_ID
]

print("Number of OOS test samples:", len(oos_samples))


fallback_count = 0
confidences = []


for i, text in enumerate(oos_samples, start=1):

    result = predict_intent(text)

    confidences.append(
        result["confidence"]
    )

    if result["fallback"]:
        fallback_count += 1

    if i <= 20:
        print(
            f"{result['confidence']:.4f} | "
            f"{result['fallback']} | "
            f"{result['intent']} | "
            f"{text}"
        )


ood_recall = (
    fallback_count
    / len(oos_samples)
)

mean_confidence = (
    sum(confidences)
    / len(confidences)
)


print("\nResults")
print(
    "OOD samples:",
    len(oos_samples)
)

print(
    "Fallback count:",
    fallback_count
)

print(
    "OOD fallback recall:",
    f"{ood_recall:.4f}"
)

print(
    "Mean OOD confidence:",
    f"{mean_confidence:.4f}"
)