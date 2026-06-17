from transformers import AutoTokenizer, AutoModelForCausalLM, pipeline
from locals import HF_MODEL

def main(messages=[]):

    if len(messages) == 0:
        return
    
    model = AutoModelForCausalLM.from_pretrained(
        HF_MODEL,
        cache_dir="./models"
    )

    tokenizer = AutoTokenizer.from_pretrained(
        HF_MODEL
    )

    generator = pipeline(
        "text-generation",
        model=model,
        tokenizer=tokenizer,
        return_full_text=False,
        max_new_tokens=500,
        do_sample=False
    )

    output = generator(messages)
    print(output[0]["generated_text"])

if __name__ == '__main__':
    main([{
        'role': 'user',
        'content': 'Create a funny joke about chicken'
    }])