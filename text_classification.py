from datasets import load_dataset
from transformers import pipeline, AutoModelForSeq2SeqLM, AutoTokenizer
import numpy as np
from transformers.pipelines.pt_utils import KeyDataset
from sklearn.metrics import classification_report
from tqdm import tqdm
import random
from sentence_transformers import SentenceTransformer
from locals import SENTENCE_TRANSFORMERS, GOOGLE_T5_MODEL
from sklearn.linear_model import LogisticRegression
from sklearn.metrics.pairwise import cosine_similarity


dataset_name = "cornell-movie-review-data/rotten_tomatoes"


def evaluate_performance(y_true, y_pred, target_names=["Negative Review", "Positive Review"]):
    performance = classification_report(
        y_true=y_true,
        y_pred=y_pred,
        target_names=target_names
    )
    print(performance)



class TextClassificationRepresentationModel():

    # Load movie reviews dataset
    data = load_dataset(dataset_name)

    def task_specific(self):
        
        # Load Task specific Model
        specific_task_model = self._specific_task_model()

        label_map = {
            "negative": 0,
            # Questo valore radom e' necessario per mappare il modello pretrainato cardiffnlp/twitter-roberta-base-sentiment-latest che mi da 3 valori con il mio cornell-movie-review-data/rotten_tomatoes dataset che mi da 2 valori invece
            "neutral": random.randint(0, 1),
            "positive": 1
        }                                           
        y_pred = []

        print("Single matchup. Dataset vs Model")
        print(f"Dataset: {self.data["test"][0]} | Model: {specific_task_model(self.data["test"][0]["text"])}")

        # Predict movie reviews in datatest
        for output in tqdm(specific_task_model(KeyDataset(self.data["test"], "text")), total=len(self.data["test"])):

           y_pred.append(label_map[output["label"]])


        evaluate_performance(y_true=self.data["test"]["label"], y_pred=y_pred)

        

    def _specific_task_model(self):

        model_path = "cardiffnlp/twitter-roberta-base-sentiment-latest"

        return pipeline(
            model=model_path,
            tokenizer=model_path,
            return_all_scores=True
        )
    
    def embeddings(self):
        # Load Emebedding model
        embedding_model = SentenceTransformer(SENTENCE_TRANSFORMERS)
        print(f"Train in dataset: {self.data}")

        # Convert Text to Embeddings
        print('Convert data training')
        train_embeddings = embedding_model.encode(self.data['train']['text'], show_progress_bar=True)
        print('Convert data test')
        test_embeddings = embedding_model.encode(self.data['test']['text'], show_progress_bar=True)

        print(f"Train embedding shape: {train_embeddings.shape}. The first number is the number of element in the train embedding vector the second number is the dimension of each element")
        print(f"Test embedding shape: {test_embeddings.shape}. The first number is the number of element in the test embedding vector the second number is the dimension of each element")

        # Train a logistic regression on our training embeddings
        clf = LogisticRegression(random_state=42)
        clf.fit(train_embeddings, self.data['train']['label'])
        

        # Predict previously unseen instances
        y_pred = clf.predict(test_embeddings)
        evaluate_performance(y_true=self.data['test']['label'], y_pred=y_pred)


    def embeddings_with_custom_labels(self):

        # Load Emebedding model
        embedding_model = SentenceTransformer(SENTENCE_TRANSFORMERS)
        print(f"Train in dataset: {self.data}")

        # Convert Text to Embeddings
        print('Convert data training to embeddings')
        train_embeddings = embedding_model.encode(self.data['train']['text'], show_progress_bar=True)
        print('Convert data test to embeddings')
        test_embeddings = embedding_model.encode(self.data['test']['text'], show_progress_bar=True)

        print(f"Train embedding shape: {train_embeddings.shape}. The first number is the number of element in the train embedding vector the second number is the dimension of each element")
        print(f"Test embedding shape: {test_embeddings.shape}. The first number is the number of element in the test embedding vector the second number is the dimension of each element")

        # Create our custom embeddings for our custom labels. In this case our model will focus more on the extreme and will consider a review positive only if it's really positive
        target_names = ["A very negative rewiew", "A very positive review"]
        label_embeddings = embedding_model.encode(target_names)

        # Find the best matching label for each document
        sim_matrix = cosine_similarity(test_embeddings, label_embeddings)
        y_pred = np.argmax(sim_matrix, axis=1)

        evaluate_performance(self.data['test']['label'], y_pred)

class TextClassificationGenerativeModel():

    # Load movie reviews dataset
    data = load_dataset(dataset_name)

    def t5_model(self):
        tokenizer, model = self._get_t5_model()

        prompts = [
            (
                "Classify the sentiment of this movie review. "
                "Answer only with positive or negative.\n\n"
                f"Review: {review}"
            )
            for review in self.data["test"]
        ]

        inputs = tokenizer(
            prompts,
            padding=True,
            truncation=True,
            return_tensors="pt"
        )

        outputs = model.generate(
            **inputs,
            max_new_tokens=5
        )

        y_pred = [
            tokenizer.decode(
                output,
                skip_special_tokens=True
            )
            for output in outputs
        ]

        label_map = {
            "negative": 0,
            "positive": 1
        }

        y_pred_numeric = [
            label_map[p.lower()]
            for p in y_pred
        ]

        evaluate_performance(self.data["test"]["label"], y_pred_numeric)




    def _get_t5_model(self):

        model_name = "google/flan-t5-small"

        tokenizer = AutoTokenizer.from_pretrained(
            model_name,
            cache_dir="./models"
        )

        model = AutoModelForSeq2SeqLM.from_pretrained(
            model_name,
            cache_dir="./models"
        )

        return tokenizer, model



def main():
    # TextClassificationRepresentationModel().embeddings_with_custom_labels()
    TextClassificationGenerativeModel().t5_model()

if __name__  == '__main__':
    main()
