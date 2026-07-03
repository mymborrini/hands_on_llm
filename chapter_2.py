from providers import Providers

providers = Providers()

def main():

    tokenizer = providers.tokenizer()
    model = providers.pretrained_llm_model()
    generator = providers.llm_generator(tokenizer=tokenizer, model=model)


    prompt = "Write an email apologizing to Sarah for the tragic gardening mishap. Explain how it happened"

    output = generator(prompt)

    print(output[0]['generated_text'])


def transformer_process():

    tokenizer = providers.tokenizer()
    model = providers.pretrained_llm_model()

    prompt = "The capital of France is"

    # Tokenize the input prompt
    input_ids = tokenizer(prompt, return_tensors="pt").input_ids
    print(f"Input ids: {input_ids[0:20]}" )

    # Get the output of the model before the lm_head, so the one the transformer blocks stream return
    model_output = model.model(input_ids)
    print(f"Model output: {model_output[0]}")

    # Get the output of the lm_head
    lm_head_output = model.lm_head(model_output[0])
    print(f"Lm Head full tensor: {lm_head_output}")

    output_token = lm_head_output[0, -1].argmax(-1)
    print(f"Lm Head tokenId: {output_token}")

    output = tokenizer.decode(output_token)
    print(f"Response: {output}")





if __name__ == '__main__':
    transformer_process()