# test_mcp_direct.py
import asyncio
from langchain_mcp_adapters.client import MultiServerMCPClient

async def main():
    client =  MultiServerMCPClient({
        "datetime": {
            "command": "python3",
            "args": ["datetime_tools_server.py"],  # make sure path is correct
            "transport": "stdio",
        }
    })

    # 1) List tools
    tools = await client.get_tools()
    print("Tools discovered:")
    for t in tools:
        print(" -", getattr(t, "name", str(t)))

    # 2) Call by interface (LangChain-style): find tool and ainvoke it
    days_tool = next(t for t in tools if "days_until" in t.name)
    now_tool  = next(t for t in tools if "current_datetime" in t.name)

    out1 = await now_tool.ainvoke({})
    out2 = await days_tool.ainvoke({"date_str": "2026-12-31"})
    print("\ncurrent_datetime ->", out1)
    print("days_until(2026-12-31) ->", out2)

    if hasattr(client, "close"):
        await client.close()

asyncio.run(main())
