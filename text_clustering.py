from datasets import load_dataset
from sentence_transformers import SentenceTransformer
from umap import UMAP
from hdbscan import HDBSCAN
import numpy as np
from bertopic import BERTopic


class TextClustering():

    def __init__(self):
        self.titles = None
        self.abstracts = None
        self.embedding_model = None
        self.embeddings = None
        self.reduced_embeddings = None
        self.umap_model = None
        self.hdbscan_model = None
        self.clusters = None
        pass

        

    def get_abstracts(self):
        dataset = load_dataset("maartengr/arxiv_nlp")["train"]

        self.abstracts = dataset["Abstracts"][:100]
        self.titles = dataset["Titles"][:100]
        return dataset["Abstracts"]


    def embedded_datase(self):
        print("Start Emebdding")
        # titles = dataset["Titles"]

        print(f"Number of abstracts: {len(self.abstracts)}")
        embedding_model = SentenceTransformer("thenlper/gte-small")
        embeddings = embedding_model.encode(self.abstracts, show_progress_bar=True)

        print(f"Embedding shape: {embeddings.shape}")
        self.embeddings = embeddings
        self.embedding_model = embedding_model
        return embeddings
    
    def reduced_embedded_dataset(self):
        print("Start Reducing Embedded dataset")
        umap_model = UMAP(
            n_components=5, # reduce from 384 to 5 dimension 
            min_dist=0.0, # The minimum distance between new embedded points. THis is generally used for tighter cluster 
            metric='cosine', random_state=42
        )

        reduced_embeddings = umap_model.fit_transform(self.embeddings)
        print(f"Reduced Embedded Dataset: {reduced_embeddings.shape}") 
        self.reduced_embeddings = reduced_embeddings
        self.umap_model = umap_model
        return reduced_embeddings       

    def define_clusters(self):
        print("Start defining cluster")
        hdbscan_model = HDBSCAN(
            min_cluster_size=3,
            metric="euclidean",
            cluster_selection_method="eom").fit(self.reduced_embeddings)
        
        clusters = hdbscan_model.labels_

        print(f"How many cluster did we generate? {len(set(clusters))}")

        print("First 3 documents in cluster 0")
        cluster = 0
        for index in np.where(clusters==cluster)[0][:3]:
            print(self.abstracts[index][:300])
            print("... \n")

        self.hdbscan_model = hdbscan_model
        self.clusters = clusters
        return clusters


class TopicModeling():

    def __init__(self,  text_clustering: TextClustering):
        self.topic_model = None
        self.topic_info = None
        self.text_clustering: TextClustering = text_clustering 
        pass

    def modeling_c_tf_idf(self):
        print("Train our model with our previously defined models")
        topic_model = BERTopic(
            embedding_model= self.text_clustering.embedding_model,
            umap_model= self.text_clustering.umap_model,
            hdbscan_model=self.text_clustering.hdbscan_model,
            verbose=True
        ).fit(self.text_clustering.abstracts, self.text_clustering.embeddings)

        topic_info = topic_model.get_topic_info()
        print("Topic Info:")
        print(topic_info)
        self.topic_model = topic_model
        self.topic_info = topic_info
        return topic_info




if __name__ == '__main__':
    print("Start Text Clustering")
    text_clustering = TextClustering()
    text_clustering.get_abstracts()
    text_clustering.embedded_datase()
    text_clustering.reduced_embedded_dataset()
    text_clustering.define_clusters()

    print("Start Topic Modeling")
    topic_modeling = TopicModeling(text_clustering)
    topic_modeling.modeling_c_tf_idf()





