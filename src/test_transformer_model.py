"""Manual smoke check; importing this file does not run models."""


def main():
    import torch
    
    from transformers import AutoModelForSequenceClassification
    
    from prepare_transformer import train_dataset, MODEL_NAME
    
    
    NUM_LABELS = 77
    
    device = torch.device(
        "cuda" if torch.cuda.is_available() else "cpu"
    )
    
    print("Device:", device)
    
    model = AutoModelForSequenceClassification.from_pretrained(
        MODEL_NAME,
        num_labels=NUM_LABELS,
    )
    
    model.to(device)
    
    sample = train_dataset[0]
    
    batch = {
        key: value.unsqueeze(0).to(device)
        for key, value in sample.items()
    }
    
    with torch.no_grad():
        outputs = model(**batch)
    
    print("Loss:", outputs.loss.item())
    print("Logits shape:", outputs.logits.shape)


if __name__ == "__main__":
    main()
