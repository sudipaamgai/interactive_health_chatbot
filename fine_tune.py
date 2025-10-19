from transformers import BertTokenizerFast, BertForSequenceClassification, Trainer, TrainingArguments
from datasets import load_dataset
import json

 # Consistent label names
labels = ["Gastrologist", "Opthalmologist", "Dermatologist", "None"]

# Load dataset
dataset = load_dataset('csv', data_files={'train': 'data/medical_datasets.csv'})

# Tokenizer and encode symptoms
tokenizer = BertTokenizerFast.from_pretrained('bert-base-uncased')
def encode(example):
    return tokenizer(example['symptoms'], truncation=True, padding='max_length', max_length=128)

encoded_dataset = dataset['train'].map(encode, batched=True)

# Convert labels to IDs
def label_to_id(example):
    if example['label'] in labels:
        example['labels'] = labels.index(example['label'])
    else:
        example['labels'] = labels.index("None")
    return example

encoded_dataset = encoded_dataset.map(label_to_id)
encoded_dataset.set_format(type='torch', columns=['input_ids', 'attention_mask', 'labels'])

# Model
model = BertForSequenceClassification.from_pretrained('bert-base-uncased', num_labels=len(labels))

# Training arguments
training_args = TrainingArguments(
    output_dir='./models/fine-tuned-bert',
    num_train_epochs=3,
    per_device_train_batch_size=16,
    save_strategy='epoch',
    logging_dir='./logs',
    logging_steps=10
)

trainer = Trainer( 
    model=model,
    args=training_args,
    train_dataset=encoded_dataset,
    tokenizer=tokenizer
)

trainer.train()

# Save model and tokenizer
model.save_pretrained('./models/fine-tuned-bert')
tokenizer.save_pretrained('./models/fine-tuned-bert')

# Save label map
with open('./models/fine-tuned-bert/label_map.json', 'w') as f:
    json.dump(labels, f)
