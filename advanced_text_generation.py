from langchain_community.llms import LlamaCpp
from langchain_core.prompts import PromptTemplate
from langchain_classic.chains import LLMChain
from langchain_classic.memory.buffer import ConversationBufferMemory
from langchain_classic.memory.buffer_window import ConversationBufferWindowMemory

class AdvancedTextGenerating():


    def __init__(self):
        self.llm = self.__llamacpp()
        self.basic_sentence = 'Hi! My name is Mattia. What is 1 + 1?'
        pass

    def run_without_template(self):
        output = self.llm.invoke(self.basic_sentence)
        # Output should be an empty string
        print(f"Response from the llm: {output}")

    def run_prompt_llm_single_link(self):
        template = """
            <s><|user|>{input_prompt}<|end|><|assistant|>
        """

        prompt = PromptTemplate(template = template, input_variables=["input_prompt"])
        basic_chain = prompt | self.llm
        output = basic_chain.invoke({
            "input_prompt": self.basic_sentence
        })
        print(f"Response from the llm: {output}")

    def run_chain_multiple_prompts(self):

        # ==============================================================
        #                  Story Generation Pipeline
        #
        #  +------------------+
        #  |     Summary      |
        #  +------------------+
        #           |
        #           | Prompt:
        #           | "Generate a title"
        #           v
        #  +------------------+
        #  |      Title       |
        #  +------------------+
        #           |
        #           | Prompt:
        #           | "Create the main character
        #           |  from this title"
        #           v
        #  +------------------+
        #  |    Character     |
        #  |   Description    |
        #  +------------------+
        #           |
        #           | Prompt:
        #           | "Write a story featuring
        #           |  this character"
        #           v
        #  +------------------+
        #  |      Story       |
        #  +------------------+
        #
        # Data flow:
        #
        # Summary
        #    ↓
        # Title
        #    ↓
        # Character Description
        #    ↓
        # Story
        # ==============================================================


        title_prompt = self._get_title_prompt()
        title = LLMChain(llm=self.llm, prompt=title_prompt, output_key="title")

        character_prompt = self._get_character_prompt()
        character = LLMChain(llm=self.llm, prompt=character_prompt, output_key="character")

        story_prompt = self._get_story_prompt()
        story = LLMChain(llm=self.llm, prompt=story_prompt, output_key="story")

        llm_chain = title | character | story

        summary = "a girl that lost her mother"

        output = llm_chain.invoke({"summary": summary})
        print(f"Response from llm run_chain_multiple_prompts: \n {output}")

    def run_memory_conversation_buffer(self):
        prompt = self._get_conversation_buffer_prompt()
        memory = ConversationBufferMemory(memory_key="chat_history")

        llm_chain = LLMChain(
            prompt=prompt,
            llm=self.llm,
            memory=memory
        )

        llm_chain.invoke({"input_prompt": self.basic_sentence})
        output = llm_chain.invoke({"input_prompt": "What is my name? Just answer with my name"})
        print(f"Response from llm run_memory_conversation_buffer: \n {output}")

    def run_windowed_conversation_buffer(self):
        prompt = self._get_conversation_buffer_prompt()

        # k = 2 so two question will be remembered
        memory = ConversationBufferWindowMemory(k=2, memory_key="chat_history")
        llm_chain = LLMChain(llm=self.llm, memory=memory, prompt=prompt)

        llm_chain.invoke({"input_prompt": 'Hi! My name is Mattia, I m 35 years old. What is 1 + 1?'})
        llm_chain.invoke({"input_prompt": "What is 3+3?"})

        # Check wheter the name is remmebered
        output_1 = llm_chain.invoke({"input_prompt": "What is the name of the person who asked how much was 1 + 1? Just answer with the name"})
        print(f"Response from run_windowed_conversation_buffer. Output 1: {output_1}")
        if "Mattia" in output_1["text"]:
            print('Response from run_windowed_conversation_buffer. The name is remembered')
        else:
            raise Exception("Response from run_windowed_conversation_buffer. The name is forgotten")

        output_2 = llm_chain.invoke({"input_prompt": "What is the age of the person who asked how much was 1 + 1? Just answer with the age"})
        print(f"Response from run_windowed_conversation_buffer. Output 2: {output_2}")
        if "35" not in output_2['text']:
            print('Response from run_windowed_conversation_buffer. The age is forgotten')
        else:
            raise Exception("Response from run_windowed_conversation_buffer. The age is remembered")

        

    def _get_conversation_buffer_prompt(self):
        template = """
                    <s><|user|>Current conversation: {chat_history} {input_prompt}<end><|assistant|> 
                """
        return PromptTemplate(template=template, input_variables=["input_prompt", "chat_history"])

    def _get_title_prompt(self):
        template = """
        <s><|user|>Create a title for a story about {summary}. Only return the title.<|end|><|assistant|>
        """
        return PromptTemplate(template=template, input_variables=["summary"])

    def _get_character_prompt(self):
        template = """
        <s><|user|>Describe the main character of the story about {summary} with the title {title}. Use only two senteces<|end|><|assistant|>
        """
        return PromptTemplate(template=template, input_variables=["summary", "title"])

    def _get_story_prompt(self):
        template = """
        <s><|user|>Create a story about {summary} with the title {title}. The main character is: {character}. Only return the story and cannot be longer than the paragraph.<|end|><|assistant|>
        """
        return PromptTemplate(template=template, input_variables=["summary", "title", "character"])



    def __llamacpp(self):

        return LlamaCpp(
            model_path='./phi3/Phi-3-mini-4k-instruct-fp16.gguf',
            max_tokens=500,
            n_ctx=2048,
            seed=42,
            verbose=False
        )


if __name__ == '__main__':
    print('Starting Advanced Text generating script')
    AdvancedTextGenerating().run_windowed_conversation_buffer()
    print('Ending Advanced Text generating script')