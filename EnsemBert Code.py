import torch
from transformers import AutoTokenizer, AutoModelForTokenClassification
from transformers import pipeline
from collections import defaultdict
import numpy as np
from datasets import load_dataset
from sklearn.metrics import classification_report
from tqdm import tqdm


device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"Using device: {device}")


def load_bc5cdr():
    dataset = load_dataset("tner/bc5cdr")
    return dataset


def initialize_models():
  
    biobert_model_name = "dmis-lab/biobert-v1.1"
    biobert_tokenizer = AutoTokenizer.from_pretrained(biobert_model_name)
    biobert_model = AutoModelForTokenClassification.from_pretrained(biobert_model_name).to(device)
    

    scibert_model_name = "allenai/scibert_scivocab_uncased"
    scibert_tokenizer = AutoTokenizer.from_pretrained(scibert_model_name)
    scibert_model = AutoModelForTokenClassification.from_pretrained(scibert_model_name).to(device)
    
    return {
        'biobert': (biobert_tokenizer, biobert_model),
        'scibert': (scibert_tokenizer, scibert_model)
    }


def ensemble_predict(text, models, label_map):
    
    all_predictions = []
    
    for model_name, (tokenizer, model) in models.items():
        nlp = pipeline("ner", model=model, tokenizer=tokenizer, device=0 if torch.cuda.is_available() else -1)
        predictions = nlp(text)
        all_predictions.append(predictions)
    
 
    final_entities = []
    token_votes = defaultdict(lambda: defaultdict(int))
    
   
    for model_pred in all_predictions:
        for entity in model_pred:
            token = entity['word']
            label = entity['entity']
            start = entity['start']
            end = entity['end']
            
 
            token_id = f"{start}_{end}_{token}"
            token_votes[token_id]['token'] = token
            token_votes[token_id]['start'] = start
            token_votes[token_id]['end'] = end
            token_votes[token_id]['labels'][label] += 1
    
  
    for token_id, data in token_votes.items():
        labels = data['labels']
        if labels:
            winning_label = max(labels.items(), key=lambda x: x[1])[0]
            final_entities.append({
                'word': data['token'],
                'entity': winning_label,
                'start': data['start'],
                'end': data['end']
            })
    
    return final_entities


def evaluate_ensemble(dataset, models, label_map, sample_size=100):
    true_labels = []
    pred_labels = []
    

    eval_data = dataset['test'].select(range(sample_size))
    
    for example in tqdm(eval_data, desc="Evaluating"):
        text = example['tokens']
        true_entities = example['tags']
        

        pred_entities = ensemble_predict(text, models, label_map)
        
                true_labels.extend(true_entities)
        pred_labels.extend([label_map.get(ent['entity'], 0) for ent in pred_entities])
    

    print(classification_report(true_labels, pred_labels, target_names=list(label_map.keys())))


if __name__ == "__main__":
   
    label_map = {
        'B-Chemical': 1,
        'I-Chemical': 2,
        'B-Disease': 3,
        'I-Disease': 4,
        'O': 0
    }
    
    
    print("Loading BC5CDR dataset...")
    bc5cdr = load_bc5cdr()
    
    
    print("Initializing models...")
    models = initialize_models()
    
   
    example_text = "The patient was treated with aspirin for rheumatoid arthritis but developed peptic ulcers."
    
    
    print("Running ensemble prediction...")
    entities = ensemble_predict(example_text, models, label_map)
    print("\nPredicted entities:")
    for entity in entities:
        print(f"{entity['word']} -> {entity['entity']}")
    

    print("\nEvaluating ensemble model...")
    evaluate_ensemble(bc5cdr, models, label_map, sample_size=50)
