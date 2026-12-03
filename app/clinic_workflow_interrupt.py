from typing import TypedDict, Literal
from pydantic import BaseModel, Field
from langgraph.graph import StateGraph, START, END
from langchain_ollama import ChatOllama
from langsmith import traceable
import sys
from langgraph.graph import MessagesState
from langgraph.checkpoint.memory import InMemorySaver
from langchain_core.messages import HumanMessage, AIMessage
from agentic_rag import app_graph as qa_graph
from session2_classifier import app_graph as classifier_graph
from dotenv import load_dotenv
import sqlite3
from langgraph.checkpoint.sqlite import SqliteSaver
from langgraph.types import interrupt
from langgraph.types import Command

load_dotenv()

class WorkflowState(MessagesState):
    input_text: str      # what the user typed
    route: str           # "classify" or "answer", set by the route node
    route_reason: str    # why, set by the route node
    result: str          # what comes back from whichever agent ran
    classification: dict  # the classifier's verdict as data, set on the classify path
    

class Route(BaseModel):
    reason: str = Field(description="one short sentence saying why")
    route: Literal["classify", "answer"] = Field(
        description="classify if the input is a document to file, answer if it is a question about the documents"
    )
llm = ChatOllama(model="qwen3:8b", temperature=0, num_ctx=8192, client_kwargs={"timeout": 120})
router = llm.with_structured_output(Route)

@traceable(name="extract_input")
def extract(state: WorkflowState) -> dict:
    text = state["input_text"][:500]
    print(f"\nINPUT (first 500 chars): {text}")
    return {"input_text": text, "messages": [HumanMessage(content=text)]}

@traceable(name="route_input")
def route(state: WorkflowState) -> dict:
    history = state["messages"][:-1][-6:]
    history_text = "\n".join(f"{m.type}: {m.content}" for m in history) or "(no earlier turns)"
    prompt = (
        "You are routing input for a clinic document system. "
        "Ask one question first: is the writer handing over a record, or asking for information back? "
        "If they are handing over a record, a letter, referral, report or discharge summary written about a patient, route classify, even when it contains requests like 'please arrange'. "
        "If they expect an answer back, route answer. "
        "Examples: 'Pathology result: HbA1c 7.8%. Comment: above target range, GP review recommended.' -> classify. "
        "'Appointment confirmation: your appointment with Dr Lee is booked for Tuesday 10:30am. Please arrive 10 minutes early.' -> classify. "
        "'What follow-up was arranged for Mr Chen after his procedure?' -> answer. "
        "'What medication was prescribed at the last visit?' -> answer. "
        f"Conversation so far (use it only to understand references like her, him, or that referral; judge the new input itself):\n{history_text}\n\n"
        f"Input:\n{state['input_text']}"
    )
    
    try:
        decision = router.invoke(prompt)
    except Exception as e:
        return {
            "route": "error",
            "route_reason": f"Router failed twice: {type(e).__name__}",
            "result": "I could not route that input because the model call failed. Nothing was filed or answered.",
            "messages": [AIMessage(content="I could not route that input because the model call failed. Nothing was filed or answered.")],
        }
    return {"route": decision.route, "route_reason": decision.reason}        

@traceable(name="run_classifier")
def run_classifier(state: WorkflowState) -> dict:
    try: 
        out = classifier_graph.invoke({"document_text": state["input_text"]})
        text = str(out["classification"])
        return {"result": text, "classification": out["classification"], "messages": [AIMessage(content=text)]}
    except Exception as e:
        text = f"The classifier failed ({type(e).__name__}). Nothing was classified."
    return {"result": text, "messages": [AIMessage(content=text)]}

@traceable(name="run_qa")
def run_qa(state: WorkflowState) -> dict:
    history = state["messages"][:-1][-6:]
    context = "\n".join(f"{m.type}: {m.content}" for m in history)   
    try:
        out= qa_graph.invoke({
        "question": state["input_text"],
        "original_question": state["input_text"],
        "chunks": [],
        "answer": "",
        "loops": 0,
        "feedback": "",
        "check_loops": 0,
        "context": context,
    })
        text = out["answer"]
    except Exception as e:
        text = f"The Q&A agent failed ({type(e).__name__}). Nothing was answered."
    return {"result": text, "messages": [AIMessage(content=text)]}

@traceable(name="approval")
def approval(state: WorkflowState) -> dict:
    c = state["classification"]
    decision = interrupt({
        "action": "file_document",
        "doc_type": c["doc_type"],
        "urgency": c["urgency"],
        "confidence": c["confidence"],
        "reason": c["reason"],
        "input_preview": state["input_text"][:200],
    })
    if decision["action"] == "reject":
        text = (f"Not filed. A human rejected the proposed classification "
                f"({c['doc_type']}, {c['urgency']}).")
    elif decision["action"] == "edit":
        new_type = decision.get("doc_type") or c["doc_type"]
        new_urgency = decision.get("urgency") or c["urgency"]
        text = (f"Filed as {new_type}, {new_urgency}. "
                f"Edited by a human from the proposed {c['doc_type']}, {c['urgency']}.")
    else:
        text = f"Filed as {c['doc_type']}, {c['urgency']}. Approved by a human."
    return {"result": text, "messages": [AIMessage(content=text)]}

builder = StateGraph(WorkflowState)
builder.add_node("extract", extract)
builder.add_node("route", route)
builder.add_node("classify", run_classifier)
builder.add_node("answer", run_qa)
builder.add_node("approval", approval)

builder.add_edge(START, "extract")
builder.add_edge("extract", "route")
builder.add_conditional_edges("route", lambda state: state["route"], {"classify": "classify", "answer": "answer", "error": END})
builder.add_edge("classify", "approval")
builder.add_edge("approval", END)
builder.add_edge("answer", END)
conn = sqlite3.connect("clinic_state.db", check_same_thread=False)
workflow = builder.compile(checkpointer=SqliteSaver(conn))

if __name__ == "__main__":
    config = {"configurable": {"thread_id": "clinic-1"}}
    print("Clinic workflow. Type a document or a question. Type exit to stop.")
    while True:
        text = input(">> ")
        if not text.strip():
            print("Empty input: nothing to file or answer.\n")
            continue
        if text.strip().lower() == "exit" or text.strip().lower() == "quit":
            break
        # final = workflow.invoke({"input_text": text}, config=config)
        # print("RESULT:", final["result"])
        final = workflow.invoke({"input_text": text}, config=config)
        while "__interrupt__" in final:
            payload = final["__interrupt__"][0].value
            print("\nAPPROVAL NEEDED: file this document?")
            print(f"  Type: {payload['doc_type']}  Urgency: {payload['urgency']}  Confidence: {payload['confidence']}")
            print(f"  Reason: {payload['reason']}")
            print(f"  Document starts: {payload['input_preview']}")
            choice = input("  [a]pprove, [e]dit, or [r]eject: ").strip().lower()
            if choice.startswith("r"):
                decision = {"action": "reject"}
            elif choice.startswith("e"):
                new_type = input("  New doc_type (blank keeps proposed): ").strip()
                new_urgency = input("  New urgency (blank keeps proposed): ").strip()
                decision = {"action": "edit", "doc_type": new_type, "urgency": new_urgency}
            else:
                decision = {"action": "approve"}
            final = workflow.invoke(Command(resume=decision), config=config)
        print("RESULT:", final["result"])