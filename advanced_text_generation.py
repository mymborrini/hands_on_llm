from langchain_community.llms import LlamaCpp
from langchain_core.prompts import PromptTemplate
from langchain_classic.chains import LLMChain
from langchain_classic.memory.buffer import ConversationBufferMemory
from langchain_classic.memory.buffer_window import ConversationBufferWindowMemory
from langchain_classic.memory.summary import ConversationSummaryMemory
from langchain_openai import ChatOpenAI
from langchain_community.tools.ddg_search.tool import DuckDuckGoSearchResults
from langchain_community.agent_toolkits.load_tools import load_tools
from langchain_core.tools import Tool
from langchain_classic.agents.agent import AgentExecutor
from langchain_classic.agents.react.agent import create_react_agent


class AdvancedTextGenerating:
    def __init__(self):
        self.llm = self.__llamacpp()
        self.basic_sentence = "Hi! My name is Mattia. What is 1 + 1?"
        pass

    def run_without_template(self):
        output = self.llm.invoke(self.basic_sentence)
        # Output should be an empty string
        print(f"Response from the llm: {output}")

    def run_prompt_llm_single_link(self):
        template = """
            <s><|user|>{input_prompt}<|end|><|assistant|>
        """

        prompt = PromptTemplate(template=template, input_variables=["input_prompt"])
        basic_chain = prompt | self.llm
        output = basic_chain.invoke({"input_prompt": self.basic_sentence})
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
        character = LLMChain(
            llm=self.llm, prompt=character_prompt, output_key="character"
        )

        story_prompt = self._get_story_prompt()
        story = LLMChain(llm=self.llm, prompt=story_prompt, output_key="story")

        llm_chain = title | character | story

        summary = "a girl that lost her mother"

        output = llm_chain.invoke({"summary": summary})
        print(f"Response from llm run_chain_multiple_prompts: \n {output}")

    def run_memory_conversation_buffer(self):
        prompt = self._get_conversation_buffer_prompt()
        memory = ConversationBufferMemory(memory_key="chat_history")

        llm_chain = LLMChain(prompt=prompt, llm=self.llm, memory=memory)

        llm_chain.invoke({"input_prompt": self.basic_sentence})
        output = llm_chain.invoke(
            {"input_prompt": "What is my name? Just answer with my name"}
        )
        print(f"Response from llm run_memory_conversation_buffer: \n {output}")

    def run_windowed_conversation_buffer(self):
        prompt = self._get_conversation_buffer_prompt()

        # k = 2 so two question will be remembered
        memory = ConversationBufferWindowMemory(k=2, memory_key="chat_history")
        llm_chain = LLMChain(llm=self.llm, memory=memory, prompt=prompt)

        llm_chain.invoke(
            {"input_prompt": "Hi! My name is Mattia, I m 35 years old. What is 1 + 1?"}
        )
        llm_chain.invoke({"input_prompt": "What is 3+3?"})

        # Check wheter the name is remmebered
        output_1 = llm_chain.invoke(
            {
                "input_prompt": "What is the name of the person who asked how much was 1 + 1? Just answer with the name"
            }
        )
        print(f"Response from run_windowed_conversation_buffer. Output 1: {output_1}")
        if "Mattia" in output_1["text"]:
            print(
                "Response from run_windowed_conversation_buffer. The name is remembered"
            )
        else:
            raise Exception(
                "Response from run_windowed_conversation_buffer. The name is forgotten"
            )

        output_2 = llm_chain.invoke(
            {
                "input_prompt": "What is the age of the person who asked how much was 1 + 1? Just answer with the age"
            }
        )
        print(f"Response from run_windowed_conversation_buffer. Output 2: {output_2}")
        if "35" not in output_2["text"]:
            print(
                "Response from run_windowed_conversation_buffer. The age is forgotten"
            )
        else:
            raise Exception(
                "Response from run_windowed_conversation_buffer. The age is remembered"
            )

    def run_conversation_summary(self):
        prompt = self._get_conversation_buffer_prompt()
        summary_prompt = self.get_summary_prompt_template()

        memory = ConversationSummaryMemory(
            llm=self.llm, memory_key="chat_history", prompt=summary_prompt
        )

        llm_chain = LLMChain(llm=self.llm, prompt=prompt, memory=memory)

        # Generate a conversation and ask for the name
        llm_chain.invoke(
            {"input_prompt": "Hi! My name is Mattia, I m 35 years old. What is 1 + 1?"}
        )
        output_1 = llm_chain.invoke(
            {"input_prompt": "What is the name of the user who asked 1 + 1?"}
        )
        print(f"Response from llm of run_conversation_summary. Output 1: {output_1}")

        # Check wheter it has summarized everything thus far
        output_2 = llm_chain.invoke(
            {"input_prompt": "What was the first question the user asked?"}
        )
        print(f"Response from llm of run_conversation_summary. Output 2: {output_2}")

        # Check what the summary is thus far
        memory_res = memory.load_memory_variables({})
        print(
            f"Response from llm of run_conversation_summary. Memory Response: {memory_res}"
        )

    def get_summary_prompt_template(self):
        pass

    def _get_conversation_buffer_prompt(self):
        template = """
                    <s><|user|>Current conversation: {chat_history} {input_prompt}<end><|assistant|> 
                """
        return PromptTemplate(
            template=template, input_variables=["input_prompt", "chat_history"]
        )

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
        return PromptTemplate(
            template=template, input_variables=["summary", "title", "character"]
        )

    def __llamacpp(self):

        return LlamaCpp(
            model_path="./phi3/Phi-3-mini-4k-instruct-fp16.gguf",
            max_tokens=500,
            n_ctx=2048,
            seed=42,
            verbose=False,
        )


class ReactInLangchain:
    def __init__(self):
        # Sinche is locally the api key can be whatever you want
        self.open_ai_api_key = "ollama"
        self.open_ai_base_url = "http://localhost:11434/v1"
        self.llm_model = "gpt-oss:20b"
        self.openai_llm = self.__get_openai_llm()

    def agent_executor(self):
        react_prompt = self._get_react_prompt()
        search = DuckDuckGoSearchResults()
        search_tool = Tool(
            name="duckduck", description="A web search engine", func=search.run
        )

        tools = load_tools(["llm-math"], llm=self.openai_llm)
        tools.append(search_tool)

        agent = create_react_agent(self.openai_llm, tools=tools, prompt=react_prompt)
        agent_executor = AgentExecutor(
            agent=agent, tools=tools, verbose=True, handle_parsing_errors=True
        )

        # What is the price of a Macbook pro
        output = agent_executor.invoke(
            {
                "input": "What is the current price of a MacBook Pro in USD? How much would it cost in EUR if the exchange rate is 0.85 EUR for 1 USD."
            }
        )

        print(f"Run agent_executor. Response: {output}")

    def _get_react_prompt(self):
        template = """
        Answering the following questios as best you can. You have access to the following tools: {tools}
        Use the following format:
        Question: the input question you must answer
        Thought: you should always think about to do
        Action: the action to take, should be one of [{tool_names}]
        Action Input: the input to the action
        Observation: the result of the action 
        ...(this Thought,Action,Action Input,Observation) can repeat N times
        Thought: I now know the final answer
        Final Answer: The final answer to the original input question

        Begin!

        Question: {input}
        Thought: {agent_scratchpad}
        """
        return PromptTemplate(
            template=template,
            input_variables=["tools", "tool_names", "input", "agent_scratchpad"],
        )

    def __get_openai_llm(self):
        return ChatOpenAI(
            api_key=self.open_ai_api_key,
            base_url=self.open_ai_base_url,
            model=self.llm_model,
            temperature=0.3,
            max_tokens=500,
        )


if __name__ == "__main__":
    print("Starting Advanced Text generating script")
    ReactInLangchain().agent_executor()
    print("Ending Advanced Text generating script")
