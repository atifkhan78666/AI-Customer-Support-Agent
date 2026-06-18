from langgraph.graph import StateGraph, END
from typing import TypedDict
from groq import Groq
import os
from dotenv import load_dotenv

load_dotenv()

client = Groq(api_key = os.getenv("GROQ_API_KEY"))

class SupportState(TypedDict):
    ticket: str
    knowledge: str
    category: str
    response: str

def classifier_node(state: SupportState):

    prompt = f"""
    Classify the ticket into one category only:

    Payment
    Refund
    Delivery
    Account
    Other

    Ticket:
    {state["ticket"]}

    Return only category name.
    """

    response = client.chat.completions.create(
    model="llama-3.1-8b-instant",
    messages=[
        {
            "role": "user",
            "content": prompt
        }
    ]
)

    return {
        "category": response.choices[0].message.content.strip()
    }

# def router(state: SupportState):
    # return state["category"]


def knowledge_node(state):
    category = state['category'].lower()

    file_name = f"knowledge/{category}.txt"
    try:
        with open(file_name, "r") as file:
            result = file.read()
    
    except:
        result = ("No knowledge found")

    return{
        "knowledge": result
    }



def answer_node(state):
    prompt = f"""
    Ticket:
    {state["ticket"]}

    Category:
    {state["category"]}

    Company Knowledge:
    {state["knowledge"]}

    Write a professional support response.
    """
    
    response = client.chat.completions.create(
        model = "llama-3.1-8b-instant",
        messages= [
            {
                "role": "user",
                "content": prompt
            }
        ]
    )

    return {
        "response": response.choices[0].message.content
        }


graph = StateGraph(SupportState)

graph.add_node("classifier", classifier_node)
graph.add_node("knowledge", knowledge_node)
graph.add_node("answer", answer_node)

graph.set_entry_point("classifier")


graph.add_edge("classifier","knowledge")
graph.add_edge("knowledge", "answer")
graph.add_edge("answer", END)

app = graph.compile()


while True:
    ticket = input("\n Enter query: ")

    if ticket.lower() == "exit":
        break
    
    result = app.invoke({
        "ticket": ticket
    })

    print("\nCategory:", result["category"])
    print("\nResponse:")
    print(result['response'])








