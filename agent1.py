from typing import Annotated
from typing_extensions import TypedDict

from dotenv import load_dotenv
from langchain.messages import ToolMessage
from langchain.tools import tool
from langchain_openai import ChatOpenAI
from langchain_core.messages import HumanMessage, SystemMessage, AIMessage
from langgraph.graph import StateGraph
from langgraph.graph.message import add_messages


load_dotenv()


# -- 0) State schema (StateGraph requires a type, not a dict)
class State(TypedDict, total=False):
    order: dict
    messages: Annotated[list, add_messages]


# -- 1) Define the tools
@tool
def cancel_order(order_id: str) -> str:
    """Cancel an order by its order ID. Use when the customer requests to cancel their order."""
    return f"Order {order_id} has been cancelled."

# -- 2) the brain
def call_model(state):
    msgs = state["messages"]
    order = state.get("order",{"order_id":"UNKNOWN"})

    prompt = (
        f'''
            You are an ecommerce support agent.
            ORDER ID: {order['order_id']}
            If the customer asks to cancel , call cancel_order(order_id)
            and then send a simple confirmation.
            Otherwise, just respond normally.
        '''
    )

    full = [SystemMessage(prompt)] + msgs

    #1st LLM Call

    first = ChatOpenAI(model='gpt-4o', temperature=0).invoke(full)
    out = [first]

    if getattr(first, "tool_calls", None):
        tc = first.tool_calls[0]
        result = cancel_order.invoke(tc["args"])
        out.append(ToolMessage(content=result, tool_call_id=tc["id"]))

        second = ChatOpenAI(model='gpt-4o', temperature=0).invoke(full + out)
        out.append(second)

    return {"messages":out}


# --3) write all in the state graph

def construct_graph():
    g = StateGraph(State)
    g.add_node("assistant", call_model)
    g.set_entry_point("assistant")
    g.set_finish_point("assistant")
    return g.compile()

if __name__ == "__main__":
    example_order = {"order_id":"A1231A"}
    convo = [HumanMessage(content="Please cancel my order A1231A")]

    graph = construct_graph()
    result = graph.invoke({"order": example_order, "messages": convo})

    for msg in result['messages']:
        print(f"{msg.type}: {msg.content}")