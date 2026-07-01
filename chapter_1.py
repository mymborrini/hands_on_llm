from transformers import pipeline
from providers import Providers


providers = Providers()


def tokenizer_demo():

    prompt = "Write an email apologizing to Sarah for the tragic gardening mishap. Explain how it happened.<|assistant|>"

    # model = providers.pretrained_llm_model
    tokenizer = providers.tokenizer()

    input_ids = tokenizer(prompt, return_tensors="pt").input_ids

    print("input_ids")
    print(input_ids)

    for id in input_ids[0]:
        print(f"Id: {id} -> Token: {tokenizer.decode(id)}")

    # generation_output = model.generate(input_ids=input_ids, max_new_tokens=20)

    # print(tokenizer.decode(generation_output[0]))


def sentence_transformer_demo():

    # Load model
    model = providers.sentence_transfomers()

    vector = model.encode("Best movie ever")

    print(vector.shape)

    i = 0
    for v in vector:
        i += 1
        print(f"What's inside v:{v}")
        # Each v value is a number that represents the nural network of that point
        # What's inside v:-0.004445423372089863
        # What's inside v:0.04983317479491234
        # What's inside v:0.0018442801665514708
        # What's inside v:-0.01175924576818943
        if i > 20:
            break

    # (768,) which means that the embedding vector for this simple sentence contains 768 elements

    pass


def main(messages=[]):

    if len(messages) == 0:
        return

    model = providers.pretrained_llm_model()

    tokenizer = providers.tokenizer()

    generator = pipeline(
        "text-generation",
        model=model,
        tokenizer=tokenizer,
        return_full_text=False,
        max_new_tokens=500,
        do_sample=False,
    )

    output = generator(messages)
    print(output[0]["generated_text"])


if __name__ == "__main__":
    # main([{'role': 'user', 'content': 'Create a funny joke about chicken'}])
    tokenizer_demo()
    # sentence_transformer_demo()
    pass
