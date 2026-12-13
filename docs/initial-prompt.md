# Objective
I want to build an LLM Integration Layer. This layer should support some basic providers and allow extensibility seamlessly. I want the LLM inferencing layer to act as an abstraction.

# Here are the things you should consider
- Engineering Problem - something we want to build
    - I want to connect to different LLM providers
    - I should be able to switch between different LLM providers
    - Groq, Ollama, OpenRouter, we can add more...
    - We are going build a simple inferencing layer

- Engineering Decision - how should we approach it?
    - I want to build an API
    - I want modular code (clear "separation of concerns")
    - I want some good level of abstraction.
    - I want extensibility
    - I want three simple layers - API layer, Inference layer and provider layer clearly separated.

- Small Implementation - let's actual build it
    - I want to use python with uv
    - I want to use FastAPI
    - I want to use API calling for different providers


# Additional Info:
I want you to plan out the project based on the following (break it into different stages):
 - Build the boilerplate (application init, setup, config, logging, etc., dependencies) should be for all the layers
 - Build the API layer (FastAPI) with the required number of endpoints.
 - Build each provider layer one stage at a time.
 - Each step should be self-contained, testable, and deployable. I would manually commit each stage implementation to github.

