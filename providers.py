from transformers import AutoTokenizer, AutoModelForCausalLM, pipeline
from locals import HF_MODEL, SENTENCE_TRANSFORMERS
from sentence_transformers import SentenceTransformer


class Providers:
    def tokenizer(self):
        return AutoTokenizer.from_pretrained(HF_MODEL)

    def pretrained_llm_model(self):
        return AutoModelForCausalLM.from_pretrained(HF_MODEL, cache_dir="./models")

    def sentence_transfomers(self):
        return SentenceTransformer(SENTENCE_TRANSFORMERS)

    def llm_generator(self, tokenizer, model):
        return pipeline(
            "text-generation",
            model=model,
            tokenizer=tokenizer,
            return_full_text=False,
            max_new_tokens=500,
            do_sample=False,
        )
