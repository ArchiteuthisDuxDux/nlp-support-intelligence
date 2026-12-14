"""Train the existing DistilBERT on the original split and save its best epoch."""
import json

from pipeline_utils import ROOT, SPLIT_SEED, dataset_fingerprint, load_label_names, write_json

BATCH_SIZE = 32
EPOCHS = 5
LEARNING_RATE = 2e-5


def main():
    import torch
    from sklearn.metrics import accuracy_score, f1_score
    from torch.optim import AdamW
    from torch.utils.data import DataLoader
    from transformers import AutoModelForSequenceClassification, set_seed
    from prepare_transformer import (
        MODEL_NAME, train_dataset, val_dataset, tokenizer, texts, labels,
    )

    set_seed(SPLIT_SEED)
    names = load_label_names()
    model_dir = ROOT / "models" / "distilbert_banking77"
    model_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    train_loader = DataLoader(train_dataset, batch_size=BATCH_SIZE, shuffle=True)
    val_loader = DataLoader(val_dataset, batch_size=BATCH_SIZE, shuffle=False)
    model = AutoModelForSequenceClassification.from_pretrained(
        MODEL_NAME, num_labels=len(names),
        id2label=dict(enumerate(names)),
        label2id={name: idx for idx, name in enumerate(names)},
    ).to(device)
    optimizer = AdamW(model.parameters(), lr=LEARNING_RATE)
    best_f1 = -1.0
    history = []
    for epoch in range(1, EPOCHS + 1):
        model.train()
        total_loss = 0.0
        for batch in train_loader:
            batch = {key: value.to(device) for key, value in batch.items()}
            optimizer.zero_grad(set_to_none=True)
            loss = model(**batch).loss
            loss.backward()
            optimizer.step()
            total_loss += loss.item()
        model.eval()
        predictions, truths = [], []
        with torch.inference_mode():
            for batch in val_loader:
                truths.extend(batch.pop("labels").tolist())
                batch = {key: value.to(device) for key, value in batch.items()}
                predictions.extend(model(**batch).logits.argmax(dim=1).cpu().tolist())
        result = {
            "epoch": epoch, "train_loss": total_loss / len(train_loader),
            "accuracy": accuracy_score(truths, predictions),
            "macro_f1": f1_score(truths, predictions, average="macro"),
            "weighted_f1": f1_score(truths, predictions, average="weighted"),
        }
        history.append(result)
        print(json.dumps(result))
        if result["macro_f1"] > best_f1:
            best_f1 = result["macro_f1"]
            model.save_pretrained(model_dir)
            tokenizer.save_pretrained(model_dir)
            write_json(model_dir / "training_metadata.json", {
                "model_name": MODEL_NAME, "seed": SPLIT_SEED,
                "best_epoch": epoch, "max_epochs": EPOCHS,
                "learning_rate": LEARNING_RATE, "batch_size": BATCH_SIZE,
                "dataset_fingerprint": dataset_fingerprint(texts, labels),
                "split": "train_80_percent", "validation_metrics": result,
            })
        write_json(ROOT / "reports" / "transformer_validation_results.json", history)
    print("Saved best validation checkpoint:", model_dir)


if __name__ == "__main__":
    main()
