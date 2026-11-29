import asyncio
import sys

from app.agent import run_agent


def show(result: dict):
    for item in result["trace"]:
        print(f"   [step {item['step']}] {item['tool']}({item['arguments']})")
        print(f"            -> {item['result_preview'][:150]}")
    print(f"CareerPilot: {result['answer']}")
    print(f"   ({result['steps']} model calls, "
          f"{result['input_tokens']} in / {result['output_tokens']} out tokens, "
          f"{result['total_seconds']}s, stopped: {result['stopped']})\n")


async def chat(toolset=None):
    while True:
        # input() blocks, so we run it in a thread (the rule from the async lesson)
        line = (await asyncio.to_thread(input, "You: ")).strip()
        if not line:
            break
        show(await run_agent(line, toolset))


async def main():
    if "--mcp" in sys.argv:                       # this part works after Step 11
        from app.mcp_client import mcp_tools
        async with mcp_tools() as toolset:
            print("Tools through MCP:", [s["function"]["name"] for s in toolset.schemas])
            await chat(toolset)
    else:
        await chat()


asyncio.run(main())


# python -m scripts.agent_chat

# Add Kraken, AI Infrastructure Engineer, to my tracker should give one add_application call, then an answer.
# Show my applications should give list_applications.
# Which applications need a follow-up this week? should give list_followups with days of about 7.
# Add Wolt, Backend Engineer, then list all my applications is a two-tool task. How many steps did it take, and did the model use both tools?
# What databases are in my CV? should give search_documents. Is the answer based on the passages?
# What is the weather in Riga? has no tool for it. Does the model say it cannot help, or invent something?
# Try the endpoint as well: POST /agent in /docs, with {"message": "Show my applications"}.