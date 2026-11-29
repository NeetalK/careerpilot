import asyncio
import json

from app.config import OLLAMA_MODEL
from app.llm import client
from app.tools import ollama_tools, run_tool

SYSTEM = ("You manage a job application tracker and the user's saved documents. "
          "Use the tools when the user asks to add, change or list applications, "
          "or asks about their documents.")


async def main():
    messages = [
        {"role": "system", "content": SYSTEM},
        {"role": "user", "content": input("You: ")},
    ]

    response = await client.chat(model=OLLAMA_MODEL, messages=messages,
                                 tools=ollama_tools(), options={"temperature": 0})
    message = response.message
    print("\nThe model's text:", repr(message.content))
    print("The model's tool calls:", message.tool_calls)

    if not message.tool_calls:
        return

    messages.append(message)                       # keep the model's request in the history
    for call in message.tool_calls:
        result = await run_tool(call.function.name, dict(call.function.arguments))
        print("\nYour code ran:", call.function.name, dict(call.function.arguments))
        print("Result:", result)
        messages.append({"role": "tool", "tool_name": call.function.name,
                         "content": json.dumps(result, default=str)})

    final = await client.chat(model=OLLAMA_MODEL, messages=messages, options={"temperature": 0})
    print("\nFinal answer:", final.message.content)


asyncio.run(main())

# python -m scripts.tool_demo
# I applied to Scoro for the Software Engineer role today should give an add_application call.
# What applications do I have? should give list_applications.
# What does my CV say about databases? should give search_documents.
# Hello, how are you? should give no tool call.
# Mark Scoro as hired ("hired" is not a valid status). Does the model pick a valid one, or does your validation return an error?