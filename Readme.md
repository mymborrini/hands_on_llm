# Hands on LLM

You required to use python version 3.12


## Ruff

    pip install ruff
    ruff check .
    ruff format .

## Activate pyvenv

    py -3.12 -m venv .venv

## Install llama-cpp-python

This library needs a cpp compiler so to do so on Windows:

0. Should not be necessary but in case of trouble *chocho install cmake make*
1. Download Visual Studio 2022 Build Tools
2. Install it with *Desktop development with C++* [ ] option, this will install
    - MSVC (cl.exe)
    - Windows SDK
    - CMake integration
    - Ninja
3. Instead of open a normal terminal open: *x64 Native Tools Command Prompt for VS 2022*
4. If you type *cl*, you should see something like *Microsoft (R) C/C++ Optimizing Compiler Version ...*
5. Go to the project directory *cd C:\Users\...\hands_on_llm*
6. Activate pyvenv .venv\Scripts\activate
7. pip install llama-cpp-python
8. pip install -r requirements

## Run OpenAi locally using ollama and gpt-oss:20b model

Pull Ollama Image

    docker run -d \
        --name ollama \
        -p 11434:11434 \
        -v ollama:/root/.ollama \
        -e OLLAMA_HOST=0.0.0.0:11434 \
        ollama/ollama \
        serve

Launch gpt-oss:20b model:

    docker exec -it ollama ollama pull gpt-oss:20b

Check all ollama installed model

    docker exec -it ollama ollama list



## Phi3 gguf locally

    mkdir phi3
    cd phi3
    wget  https://huggingface.co/microsoft/Phi-3-mini-4k-instruct-gguf/resolve/main/Phi-3-mini-4k-instruct-fp16.gguf

In this case we choose the quantized model with 16 bit

