from transformers import AutoModelForCausalLM, AutoTokenizer, pipeline


class Phi3mini:
    def __init__(self):
        tokenizer, generator, pipe = self._model_and_tokenizer()
        self.tokenizer = tokenizer
        self.generator = generator
        self.pipe = pipe

    def _model_and_tokenizer(self):

        model_name = "microsoft/Phi-3-mini-4k-instruct"
        tokenizer = AutoTokenizer.from_pretrained(model_name, cache_dir="./models")

        generator = AutoModelForCausalLM.from_pretrained(
            model_name, cache_dir="./models"
        )

        pipe = pipeline(
            "text-generation",
            model=generator,
            tokenizer=tokenizer,
            return_full_text=False,
            max_new_tokens=500,
            do_sample=False,
        )

        return tokenizer, generator, pipe
    
    def _text(self, outputs):
        return outputs[0]["generated_text"]
