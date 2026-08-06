from models_and_tokenizers import Phi3mini
# from llama_cpp.llama import Llama


class PromptEngineering(Phi3mini):
    def __init__(self):
        super().__init__()

    def in_context_learning(self):

        prompts = {
            "Funny joke": self._funny_joke(),
            "One Shot": self._one_shot_prompt(),
        }

        for description, messages in prompts.items():
            chat_template = self.pipe.tokenizer.apply_chat_template(
                messages, tokenize=False
            )
            print(f"Chat Template {description} => {chat_template}")

            # Use a High temperature
            # output = self.pipe(messages, do_sample=True, temperature=1)

            # Use top_p
            # output = self.pipe(messages, do_sample=True, top_p=1)
            output = self.pipe(messages)

            print(f"Result {description} => {self._text(output)[0:30]}")

    def chain_prompting(self):
        # 1 Generate a product name
        # 2 Generate a product slogan using the product name
        # 3 Generate a sales pitch using the product slogan

        # Create name and slogan for a product
        product_prompt = [
            {
                "role": "user",
                "content": "Create a name and slogan for a chatbot that leverages LLMs",
            }
        ]

        product_outputs = self.pipe(product_prompt)
        product_description = self._text(product_outputs)
        print(product_description)

        # Based on a name and slogan for a product, generate a sales pitch
        sales_prompt = [
            {
                "role": "user",
                "content": f"Generate a very short sales pitch for the following product: '{product_description}'",
            }
        ]

        sales_outputs = self.pipe(sales_prompt)
        sales_pitch = self._text(sales_outputs)
        print(sales_pitch)

    def chain_of_thought(self):
        if self.generator == None and self.tokenizer == None:
            self._model_and_tokenizer()

        # Answering with chain-of-though (cot)
        cot_prompt = [
            {
                "role": "user",
                "content": "Roger has 5 tennis balls. He buys 2 more cans of tennis balls. Each can has 3 tennis balls. How many tennis balls does he have now?",
            },
            {
                "role": "assistant",
                "content": "Roger started with 5 balls. 2 cans of 3 tennis balls each is 6 tennis balls. 5 + 6 = 11. The answer is 11",
            },
            {
                "role": "user",
                "content": "The cafeteria had 23 apples. if they used 20 to make lunch and bought 6 more, how many apples do they have?",
            },
        ]

        # Generate the output
        cot_outputs = self.pipe(cot_prompt)
        print(f"Chain of thoughts logic: {self._text(cot_outputs)}")

        # We can do it in a similar way using the zeroshot chaing of thought approach
        zeroshot_cot_prompt = [
            {
                "role": "user",
                "content": "The cafeteria had 23 apples. if they used 20 to make lunch and bought 6 more, how many apples do they have? Let's think step by step",
            }
        ]

        zeroshot_cot_outputs = self.pipe(zeroshot_cot_prompt)
        print(f"Zero Shot Chain of thoughts logic: {self._text(zeroshot_cot_outputs)}")

    def self_consistency_tot(self):
        # Self consistency so more process will run in parallel and then the best answer is choose
        # Tree of thoughts, is the sum of self consistency and chaing of thoughts (tot)

        zero_shot__tot_prompt = [
            {
                "role": "user",
                "content": 'Imagine three different experts are answering this question. All experts will write down 1 step of their thinking, then share it with the group. THen all experts will go on to the next step etc. if any expert realizes they\'re wrong at any point then they leave. The question is: "The cafeteria had 23 apples. if they used 20 to make lunch and bought 6 more, how many apples do they have?" Make sure to discuss the result',
            }
        ]

        # Generate the output
        zero_shot_tot_output = self.pipe(zero_shot__tot_prompt)
        print(self._text(zero_shot_tot_output))

    def _funny_joke(self):
        return [{"role": "user", "content": "Create a funny joke about chikens"}]

    def _one_shot_prompt(self):
        return [
            {
                "role": "user",
                "content": 'A "Gigamaru" is a type of Japenese musical Instrument. An example of a sentance that uses the word Gigamaru is:',
            },
            {
                "role": "assistant",
                "content": "I have a gigamaru that my uncle gave me as a gift. I love to play it at home",
            },
            {
                "role": "user",
                "content": 'To "screeg" something is to swing a sword at it. An example of a sentance that uses the word screeg is:',
            },
        ]


class OutputVerification(Phi3mini):
    def __init__(self):
        super().__init__()

    def through_examples(self):

        zero_shot_prompt = [
            {
                "role": "user",
                "content": "Create a carachter profile for an RPG game in JSON format",
            }
        ]

        zero_shot_output = self.pipe(zero_shot_prompt)
        print(f"Zero shot output: {self._text(zero_shot_output)}")

        # What if we want only certain attributes -> Use one_shot_prompt

        one_shot_template = """
            Create a short characther profile for an RPG game. Make sure to only use this format:

            {
                "description": "A SHORT DESCRIPTION",
                "name": "THE CHARACTER NAME",
                "armor": "ONE PIECE OF ARMOR",
                "weapon": "ONE OR MORE WEAPONS"
            }
        """

        one_shot_prompt = [{"role": "user", "content": one_shot_template}]

        one_shot_output = self.pipe(one_shot_prompt)
        print(f"One shot output: {self._text(one_shot_output)}")


# Cannot install llama-cpp-python because of a windows problem
"""     def through_grammar(self):

        # Load phi3 gguf
        llm = Llama.from_pretrained(
            repo_id="microsoft/Phi-3-mini-4k-instruct-gguf",
            filename="*fp16.gguf",
            cache_dir="./models"
        )


        # Generate Output
        output = llm.create_chat_completion(
            messages=[
                {'role': 'user', 'content': 'Create a warrior for an RPG in JSON format.'}
            ],
            response_format={"type":"json_object"},
            temperature=0
        )

        print(output)
 """


if __name__ == "__main__":
    print("Prompt Engenireeing script started")
    OutputVerification().through_grammar()
    print("Prompt Engenireeing script finished")
