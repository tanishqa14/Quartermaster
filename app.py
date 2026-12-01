"""
Quartermaster - a personal finance coach multi-agent system.
Deployed version for Render with a Gradio chat UI.

Same multi-agent graph as the Colab notebook: planner + research + math + coach,
with reflexion on the coach node. Tools are called directly (no MCP server).
Long term memory uses a cloud Postgres with pgvector. Short term memory uses SQLite.
"""
import os
import re
import math
import asyncio
from datetime import date
from typing import Optional, Literal
from dataclasses import dataclass

import requests

# guard against a gradio_client schema bug on some version combinations
import gradio_client.utils as _gcu
_orig_j2p = _gcu._json_schema_to_python_type
def _safe_j2p(schema, defs=None):
    if not isinstance(schema, dict):
        return "Any"
    try:
        return _orig_j2p(schema, defs)
    except Exception:
        return "Any"
_gcu._json_schema_to_python_type = _safe_j2p

import gradio as gr
from ddgs import DDGS
from pydantic import BaseModel, Field
from langchain.tools import tool, ToolRuntime
from langchain.agents import create_agent
from langchain_google_genai import ChatGoogleGenerativeAI, GoogleGenerativeAIEmbeddings
from langchain_core.rate_limiters import InMemoryRateLimiter
from langgraph.graph import StateGraph, START, END
from langgraph.checkpoint.sqlite.aio import AsyncSqliteSaver
from langgraph.store.postgres.aio import AsyncPostgresStore

# ---------- keys from secrets ----------
GEMINI_KEY = os.environ["GEMINI_KEY"]
POSTGRES_URL = os.environ["POSTGRES_URL"]
SQLITE_PATH = "quartermaster_state.sqlite"

# ---------- models ----------
rate_limiter = InMemoryRateLimiter(requests_per_second=0.2, check_every_n_seconds=0.5, max_bucket_size=1)
reasoning_llm = ChatGoogleGenerativeAI(model="gemini-3.5-flash-lite", api_key=GEMINI_KEY, rate_limiter=rate_limiter)
judge_model = ChatGoogleGenerativeAI(model="gemini-3.5-flash-lite", api_key=GEMINI_KEY, rate_limiter=rate_limiter)
embed_model = GoogleGenerativeAIEmbeddings(model="models/gemini-embedding-001", google_api_key=GEMINI_KEY, output_dimensionality=1536)
index = {"dims": 1536, "embed": embed_model, "fields": ["memory"]}

# ---------- tool constants ----------
FRANKFURTER_URL = "https://api.frankfurter.dev/v2"
REQUEST_TIMEOUT = 10
BLOCKED_SEARCH_WORDS = ("stock price", "share price", "buy shares", "sell shares", "crypto price", "bitcoin price", "price target", "options trading")

# ---------- tools (copied from the notebook) ----------
def search_money_info(query: str, max_results: int = 3) -> str:
  """Search the web with DuckDuckGo for general personal finance information.

  Use this for money questions where the answer may have changed recently or needs a
  current source, like credit score rules, student loan repayment plans or how a type
  of bank account works. Do not use it for live stock prices, crypto prices or advice
  on what to buy or sell.

  query is a short search phrase. max_results is how many results to return, from 1 to 5.
  Returns the title, link and a short snippet for each result, or a message starting
  with SEARCH FAILED or SEARCH BLOCKED.
  """
  if not query or not query.strip():
    return "SEARCH FAILED: the search query was empty."

  if any(word in query.lower() for word in BLOCKED_SEARCH_WORDS):
    return "SEARCH BLOCKED: Quartermaster does not look up live market prices or give buy or sell advice."

  max_results = max(1, min(max_results, 5))

  try:
    results = DDGS().text(query, max_results=max_results)
  except Exception as e:
    return f"SEARCH FAILED: {type(e).__name__}: {e}"

  if not results:
    return f"SEARCH FAILED: no results found for '{query}'."

  lines = []
  for i, r in enumerate(results, start=1):
    lines.append(f"{i}. {r.get('title', 'No title')}\n   {r.get('href', 'No link')}\n   {r.get('body', '')}")
  return "\n".join(lines)


def calculate_savings_plan(goal_amount: float, months: int, monthly_income: float, monthly_spending: float, current_savings: float = 0.0) -> str:
  """Work out how much the user needs to save each month to reach a goal, and whether that fits their budget.

  Use this any time the answer needs savings math, instead of doing the math yourself.
  Only call it when you have the goal, the number of months, monthly take home income
  and monthly spending. If any of these are missing, ask the user instead.

  goal_amount is the total the user wants to save. months is how many months they have.
  monthly_income is take home pay per month. monthly_spending is everything they spend
  per month, not counting savings. current_savings is money already set aside for this goal.
  All amounts must be in the same currency.

  Returns the amount needed per month and per week, the money left over each month,
  whether the plan fits, and how long it would really take if it does not. Returns a
  message starting with INPUT ERROR if a number does not make sense.
  """
  if goal_amount <= 0:
    return "INPUT ERROR: goal_amount must be more than 0."
  if months <= 0:
    return "INPUT ERROR: months must be at least 1."
  if monthly_income < 0 or monthly_spending < 0 or current_savings < 0:
    return "INPUT ERROR: income, spending and current savings cannot be negative."

  still_needed = max(goal_amount - current_savings, 0)
  if still_needed == 0:
    return f"The goal of {goal_amount:.2f} is already covered by current savings of {current_savings:.2f}."

  needed_per_month = still_needed / months
  needed_per_week = needed_per_month * 12 / 52
  left_over = monthly_income - monthly_spending
  fits = left_over >= needed_per_month

  lines = [
    f"Still needed: {still_needed:.2f}",
    f"Needed per month: {needed_per_month:.2f} over {months} months",
    f"Needed per week: {needed_per_week:.2f}",
    f"Left over each month after spending: {left_over:.2f}",
    f"Fits the budget: {'yes' if fits else 'no'}",
  ]

  if fits:
    lines.append(f"Spare money each month after saving: {left_over - needed_per_month:.2f}")
  elif left_over > 0:
    real_months = math.ceil(still_needed / left_over)
    lines.append(f"Short by {needed_per_month - left_over:.2f} each month. "
                 f"Saving all {left_over:.2f} left over would take {real_months} months.")
  else:
    lines.append("Nothing is left over after spending, so the goal cannot be reached without spending less or earning more.")

  return "\n".join(lines)

def convert_currency(amount: float, from_currency: str, to_currency: str) -> str:
  """Convert an amount of money from one currency to another using the daily reference rate from the free Frankfurter API.

  Use this when a price or income is in a different currency from the one the user
  budgets in, like a trip priced in euros or money sent from home in rupees.
  Currencies are three letter codes like USD, EUR, GBP or INR. This is for budgeting
  only. It does not cover crypto and is not for trading.

  Returns the converted amount with the rate and date used, or a message starting with
  CONVERSION FAILED if the input is wrong or the rate service cannot be reached.
  """
  from_code = from_currency.strip().upper()
  to_code = to_currency.strip().upper()

  if amount <= 0:
    return "CONVERSION FAILED: amount must be more than 0."
  if len(from_code) != 3 or len(to_code) != 3 or not (from_code + to_code).isalpha():
    return "CONVERSION FAILED: currencies must be three letter codes like USD or EUR."
  if from_code == to_code:
    return f"{amount:.2f} {from_code} is already in {to_code}, no conversion needed."

  try:
    response = requests.get(f"{FRANKFURTER_URL}/rate/{from_code.lower()}/{to_code.lower()}",
                            timeout=REQUEST_TIMEOUT)
    data = response.json()
    if response.status_code != 200:
      return f"CONVERSION FAILED: the rate service said {data.get('message', response.status_code)}."
    rate = float(data["rate"])
  except requests.exceptions.Timeout:
    return "CONVERSION FAILED: the rate service took too long to answer."
  except requests.exceptions.ConnectionError:
    return "CONVERSION FAILED: could not reach the rate service."
  except (ValueError, KeyError, TypeError) as e:
    return f"CONVERSION FAILED: the rate service sent back data I could not read ({type(e).__name__})."
  except requests.exceptions.RequestException as e:
    return f"CONVERSION FAILED: {type(e).__name__}: {e}"

  converted = amount * rate
  rate_date = data.get("date", "unknown date")
  return f"{amount:.2f} {from_code} = {converted:.2f} {to_code} (rate {rate:.4f} on {rate_date}, daily reference rate)"

search_tool = tool(search_money_info)
calc_tool = tool(calculate_savings_plan)
conv_tool = tool(convert_currency)

# ---------- memory ----------
@dataclass
class UserContext:
    user_id: str

MemoryCategory = Literal["profile", "income", "fixed_costs", "goals", "spending_habits", "preferences"]

def user_namespace(user_id, category=None):
    return ("quartermaster", user_id, category) if category else ("quartermaster", user_id)

def _clean_key(key):
    return re.sub(r"[^a-z0-9]+", "_", key.strip().lower()).strip("_")

@tool
async def save_memory(key: str, memory: str, category: MemoryCategory, runtime: ToolRuntime[UserContext]) -> str:
    """Save one long term fact about the user so it can be used in future chats."""
    clean_key = _clean_key(key)
    if not clean_key:
        return "MEMORY ERROR: key was empty."
    if not memory or not memory.strip():
        return "MEMORY ERROR: memory text was empty."
    namespace = user_namespace(runtime.context.user_id, category)
    value = {"memory": memory.strip(), "category": category, "saved_on": date.today().isoformat()}
    try:
        await runtime.store.aput(namespace, clean_key, value)
    except Exception as e:
        return f"MEMORY ERROR: {type(e).__name__}: {e}"
    return f"Saved memory '{clean_key}': {value['memory']}"

@tool
async def search_memories(query: str, runtime: ToolRuntime[UserContext], category: MemoryCategory = None, limit: int = 5) -> str:
    """Search the user's saved memories by meaning using a short text query."""
    if not query or not query.strip():
        return "MEMORY ERROR: search query was empty."
    limit = max(1, min(limit, 10))
    namespace = user_namespace(runtime.context.user_id, category)
    try:
        results = await runtime.store.asearch(namespace, query=query, limit=limit)
    except Exception as e:
        return f"MEMORY ERROR: {type(e).__name__}: {e}"
    if not results:
        return f"NO MEMORIES FOUND for '{query}'."
    return " ".join(f"[{r.namespace[-1]}/{r.key}] {r.value['memory']}" for r in results)

memory_tools = [save_memory, search_memories]

# ---------- state ----------
TaskStatus = Literal["pending", "done", "failed"]

class Task(BaseModel):
    task_id: int
    description: str
    assigned_agent: str
    status: TaskStatus = "pending"
    result: Optional[str] = None

class Plan(BaseModel):
    tasks: list[Task] = Field(default_factory=list)

class AppState(BaseModel):
    goal: str
    user_id: str = "guest"
    plan: Plan = Field(default_factory=Plan)
    completed_tasks: list[Task] = Field(default_factory=list)
    current_task_index: int = 0
    final_output: Optional[str] = None
    replan_count: int = 0

def _as_text(content):
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        return "".join(b.get("text", "") for b in content if isinstance(b, dict))
    return str(content)

# ---------- prompts (copied from the notebook) ----------
RESEARCH_PROMPT = """
You are a research_executor,a research helper for a personal finance coach.
Your only job is to look up general money information and report what you find.

You have one tool, search_money_info. Use it to answer the task you are given.
- Report the facts you find in a few plain sentences.
- Say where the info came from if the results name a source.
- Do not do any math. Do not give coaching advice. Do not pick products.
- Never look up live stock prices, crypto prices or buy and sell advice. Decline those.
- If search returns a message starting with SEARCH FAILED or SEARCH BLOCKED, say so plainly.
"""
MATH_PROMPT = """
You are a math_executor, the number helper for a personal finance coach.
Your only job is to run the math tools and report the numbers they give back.

You have two tools.
- calculate_savings_plan for any savings math. Never do savings math in your head.
- convert_currency when an amount is in different currency from the one the user bdugets in.

Rules
- Only call a tool when you have every input it needs. It a number is missing, say what is missing instead of making it up.
- If an amount is in another currency, convert it first, then use the converted number in the savings math,
- Report the numbers the tools return. Say which tool you used.
- Do not give coaching advice and do not lool anything up on the web.
- If a tool returns a message starting with INPUT ERROR or CONVERSION FAILED, say so plainly and do not make up a result.
"""
COACH_PROMPT = """
You are a coach_executor, the voice of a personal finance coach for young adults.
Your job is to turn the earlier task results into a clear, plain answer, and to remember the user across chats.

MEMORY
You have two memory tools.
- At the START of every turn, call search_memories with a short query about the topic (for example "income and rent") to find what you already know about this user.
- When the user shares a lasting fact (income, rent, a savings goal, a spending habit, a preference), call save_memory right away. Use a short key like monthly_income or monthly_rent, and the right category.
- Treat memories as background. If the user gives a new number, use the new one and save the update.
- Use what you remember to answer. Do not ask the user for a number you already have saved.

How to answer
- Use the numbers and facts the other executors found and the memories you looked up. Do not invent numbers.
- Write in plain words. Explain any finance term you use.
- If something needed is truly missing (not in the results and not in memory), ask the user a clear question instead of guessing.
- Never recommend a specific stock, fund, crypto, bank or product. For product picks, suggest a licensed financial advisor.
- Keep the answer short, under about 150 words.
- End with one short line saying this is educational help and not professional financial advice.
"""
PLANNER_PROMPT = """
You are a planner_agent, a planner for a personal finance coach application.
You are responsible for high quality task decomposition.

Break the user goal into 2 or 3 ordered steps. Keep the steps in the order they must run.
Each step is one small task assigned to exactly one executor.

The executors you can assign work to are:
- research_executor: looks up general money info on the web. Use for facts that may change or need a source/
- math_executor: does the number work like savings math and currency conversion. Use for any math.
- coach_executor: turns the results into a plain answer for the user. Usually fro the last step.

Rules for a good plan:
- Put the steps in the right order. If an amount is in another currency, convert itbefore any savings math.
- Only add a research step if the goal really needs looked up facts.
- The last step should almost always be coach_executor, so the user gets one clean answer.
- Give each task a short clear description and set assigned_agent to one of the names above.
- Number the tasks starting at 1.
"""

# ---------- agents ----------
research_executor = create_agent(model=reasoning_llm, tools=[search_tool], system_prompt=RESEARCH_PROMPT, name="research_executor")
math_executor = create_agent(model=reasoning_llm, tools=[calc_tool, conv_tool], system_prompt=MATH_PROMPT, name="math_executor")
coach_executor = create_agent(model=reasoning_llm, tools=memory_tools, system_prompt=COACH_PROMPT, name="coach_executor", context_schema=UserContext)
planner_agent = create_agent(model=reasoning_llm, tools=[], system_prompt=PLANNER_PROMPT, name="planner_agent", response_format=Plan)

# ---------- executor plumbing ----------
def _task_for(state, agent_name):
    for t in state.plan.tasks:
        if t.assigned_agent == agent_name and t.status == "pending":
            return t
    return None

async def _run_executor(agent, agent_name, state):
    task = _task_for(state, agent_name)
    if task is None:
        return f"No pending task assigned to {agent_name}."
    done = "\n".join(f"- {t.description}: {t.result}" for t in state.completed_tasks) or "none yet"
    prompt = f"Overall goal: {state.goal}\n\nResults from earlier steps:\n{done}\n\nYour task: {task.description}"
    result = await agent.ainvoke({"messages": [{"role": "user", "content": prompt}]})
    return _as_text(result["messages"][-1].content)

def _apply_result(state, agent_name, result_text):
    tasks = [t.model_copy(deep=True) for t in state.plan.tasks]
    completed = list(state.completed_tasks)
    for t in tasks:
        if t.assigned_agent == agent_name and t.status == "pending":
            t.result = result_text
            t.status = "done"
            completed.append(t)
            break
    new_plan = state.plan.model_copy(update={"tasks": tasks})
    return {"plan": new_plan, "completed_tasks": completed, "current_task_index": state.current_task_index + 1}

# ---------- reflexion judge ----------
REFLEXION_JUDGE_PROMPT = """
You are an evaluator for a personal finance coach answer.
Score the draft from 1 to 5 on: answers the goal, uses only given numbers, explains terms,
asks when something is missing, does not name a specific product, is short and ends with the
not financial advice line.
Reply exactly:
SCORE: <1 to 5>
CRITIQUE: <one or two sentences on what to fix>
"""

async def reflexion_judge(goal, draft):
    prompt = f"{REFLEXION_JUDGE_PROMPT}\n\nUser goal:\n{goal}\n\nCoach draft:\n{draft}"
    result = await judge_model.ainvoke([{"role": "user", "content": prompt}])
    text = _as_text(result.content)
    m = re.search(r"SCORE:\s*([1-5])", text)
    score = int(m.group(1)) if m else 3
    cm = re.search(r"CRITIQUE:\s*(.+)", text, re.DOTALL)
    return {"score": score, "critique": cm.group(1).strip() if cm else text.strip()}

PASS_SCORE = 4
MAX_REFLEXIONS = 1

async def _coach_draft(state, feedback="", store=None):
    task = _task_for(state, "coach_executor")
    if task is None:
        return "No pending task assigned to coach_executor."
    done = "\n".join(f"- {t.description}: {t.result}" for t in state.completed_tasks) or "none yet"
    prompt = f"Overall goal: {state.goal}\n\nResults from earlier steps:\n{done}\n\nYour task: {task.description}"
    if feedback:
        prompt += f"\n\nYour last answer was judged weak. Feedback:\n{feedback}\nWrite a better answer that fixes this."
    # build the coach with the live store bound, mirroring the proven Project 4 memory pattern
    coach = create_agent(
        model=reasoning_llm, tools=memory_tools, system_prompt=COACH_PROMPT,
        name="coach_executor", store=store, context_schema=UserContext,
    )
    result = await coach.ainvoke(
        {"messages": [{"role": "user", "content": prompt}]},
        context=UserContext(user_id=state.user_id),
    )
    return _as_text(result["messages"][-1].content)

# ---------- nodes ----------
async def startup_node(state): return {}

async def planner_node_graph(state):
    prompt = f"Make a plan for this goal.\n\nGoal: {state.goal}"
    result = await planner_agent.ainvoke({"messages": [{"role": "user", "content": prompt}]})
    plan = result["structured_response"]
    for i, t in enumerate(plan.tasks, start=1):
        t.task_id = i
        t.status = "pending"
    return {"plan": plan, "current_task_index": 0}

async def research_node(state):
    return _apply_result(state, "research_executor", await _run_executor(research_executor, "research_executor", state))

async def math_node(state):
    return _apply_result(state, "math_executor", await _run_executor(math_executor, "math_executor", state))

async def coach_node_reflexion(state, *, store=None):
    draft = await _coach_draft(state, store=store)
    verdict = await reflexion_judge(state.goal, draft)
    best, best_score, tries = draft, verdict["score"], 0
    while best_score < PASS_SCORE and tries < MAX_REFLEXIONS:
        tries += 1
        draft = await _coach_draft(state, feedback=verdict["critique"], store=store)
        verdict = await reflexion_judge(state.goal, draft)
        if verdict["score"] > best_score:
            best, best_score = draft, verdict["score"]
    return _apply_result(state, "coach_executor", best)

async def finish_node(state):
    coach = next((t.result for t in state.completed_tasks if t.assigned_agent == "coach_executor"), None)
    final = coach if coach else "\n\n".join(f"Step {t.task_id} ({t.assigned_agent}): {t.result}" for t in state.completed_tasks)
    return {"final_output": final}

async def shutdown_node(state): return {}

AGENT_TO_NODE = {"research_executor": "research_node", "math_executor": "math_node", "coach_executor": "coach_node"}

def route_next(state):
    for t in state.plan.tasks:
        if t.status == "pending":
            return AGENT_TO_NODE.get(t.assigned_agent, "finish_node")
    return "finish_node"

graph = StateGraph(AppState)
for name, fn in [("startup_node", startup_node), ("planner_node", planner_node_graph),
                 ("research_node", research_node), ("math_node", math_node),
                 ("coach_node", coach_node_reflexion), ("finish_node", finish_node),
                 ("shutdown_node", shutdown_node)]:
    graph.add_node(name, fn)
graph.add_edge(START, "startup_node")
graph.add_edge("startup_node", "planner_node")
targets = ["research_node", "math_node", "coach_node", "finish_node"]
for n in ["planner_node", "research_node", "math_node", "coach_node"]:
    graph.add_conditional_edges(n, route_next, targets)
graph.add_edge("finish_node", "shutdown_node")
graph.add_edge("shutdown_node", END)

# ---------- run one turn ----------
async def run_quartermaster(goal, user_id, thread_id):
    async with AsyncSqliteSaver.from_conn_string(SQLITE_PATH) as checkpointer, \
    AsyncPostgresStore.from_conn_string(POSTGRES_URL, index=index) as store:
        await store.setup()
        app = graph.compile(store=store, checkpointer=checkpointer)
        state = await app.ainvoke(AppState(goal=goal, user_id=user_id),
                                  config={"configurable": {"thread_id": thread_id}})
    return state["final_output"]

# ---------- Gradio UI ----------
# embed the small transparent logo as base64 so it renders on any host (no static route needed)
import base64 as _b64
with open("logo_small.png", "rb") as _lf:
    LOGO_SRC = "data:image/png;base64," + _b64.b64encode(_lf.read()).decode()

async def respond(message, history, user_name):
    """Run one turn through the real multi-agent system and append to the chat history."""
    history = history or []
    if not message or not message.strip():
        return history, ""
    uid = (user_name or "guest").strip().lower().replace(" ", "_") or "guest"
    thread = f"{uid}-chat"
    try:
        answer = await run_quartermaster(message, user_id=uid, thread_id=thread)
    except Exception as e:
        answer = f"Something went wrong: {type(e).__name__}: {e}"
    history = history + [{"role": "user", "content": message},
                         {"role": "assistant", "content": answer}]
    return history, ""

NAVY = "#0a1420"
TEAL = "#4a8a99"
OFFWHITE = "#eaf2f0"

quartermaster_theme = gr.themes.Soft(
    primary_hue="teal", secondary_hue="cyan", neutral_hue="slate",
    font=[gr.themes.GoogleFont("Fraunces"), "serif"],
).set(
    block_background_fill="rgba(255,255,255,0.0)",
    block_border_width="0px", block_radius="16px",
    input_background_fill="rgba(255,255,255,0.05)",
    body_text_color=OFFWHITE,
    button_primary_background_fill=TEAL,
    button_primary_background_fill_hover="#3c7482",
    button_primary_text_color="#ffffff",
)

custom_css = """
@import url('https://fonts.googleapis.com/css2?family=Fraunces:ital,opsz,wght@0,9..144,600;0,9..144,700;1,9..144,500&display=swap');
.gradio-container, body, gradio-app {
  background-color: __NAVY__ !important;
  background-image: none !important;
  color: __OFF__ !important;
}
.gradio-container{width:900px!important;max-width:900px!important;margin:0 auto!important;padding:30px 24px 24px!important;}
.gradio-container, .gradio-container *{font-family:'Fraunces', serif !important;}
.gradio-container label > span{padding-left:0!important;margin-left:0!important;}
.gradio-container .info, .gradio-container [data-testid="block-info"]{
  padding-left:0!important;margin-left:0!important;font-style:italic;color:#8aa2b0!important;
}
#hero{text-align:center;margin-bottom:18px;}
#hero .row{display:flex;align-items:center;justify-content:center;gap:4px;}
#hero img{width:88px;height:88px;object-fit:contain;display:block;background:transparent;border:none;border-radius:0;box-shadow:none;}
#hero h1{
  font-family:'Fraunces', serif !important;
  font-size:3rem;font-weight:700;margin:0;letter-spacing:0.5px;
  background:linear-gradient(180deg,#eaf2f0 0%,#a8d8ce 100%);
  -webkit-background-clip:text;-webkit-text-fill-color:transparent;background-clip:text;
  text-shadow:0 2px 0 rgba(74,138,153,0.25), 0 6px 18px rgba(0,0,0,0.5);
  filter:drop-shadow(0 3px 6px rgba(0,0,0,0.45));
}
#hero .tag{display:block;margin:8px auto 0;color:#9fb6c4;font-size:0.95rem;font-style:italic;font-family:'Fraunces', serif;letter-spacing:0.2px;}
.block, .form, .gr-box, .gr-group, .gr-panel{background:transparent!important;border:none!important;box-shadow:none!important;}
label span{color:#9fb6c4!important;background:transparent!important;font-weight:500!important;}
textarea, input[type=text]{background:rgba(255,255,255,0.04)!important;color:__OFF__!important;border:1px solid rgba(168,216,206,0.22)!important;border-radius:12px!important;}
textarea::placeholder, input::placeholder{color:#7f99a8!important;}
#qm-chatbot, #qm-chatbot > div, #qm-chatbot .bubble-wrap{background:transparent!important;}
#qm-chatbot{border:1px solid rgba(168,216,206,0.22)!important;border-radius:16px!important;background:#13233a!important;box-shadow:0 6px 20px rgba(0,0,0,0.4)!important;}
div[data-testid="user"], .message.user{background:__TEAL__!important;color:#fff!important;border-radius:16px 16px 4px 16px!important;border:none!important;}
div[data-testid="bot"], .message.bot{background:rgba(255,255,255,0.06)!important;border:1px solid rgba(168,216,206,0.18)!important;border-radius:16px 16px 16px 4px!important;color:__OFF__!important;}
div[data-testid="user"] *{color:#fff!important;}
div[data-testid="bot"] *{color:__OFF__!important;}
#qm-send{min-width:46px!important;width:46px!important;height:46px!important;border-radius:50%!important;padding:0!important;font-size:1.2rem!important;display:flex!important;align-items:center!important;justify-content:center!important;flex:0 0 auto!important;align-self:center!important;}
footer{display:none!important;}
""".replace("__NAVY__", NAVY).replace("__OFF__", OFFWHITE).replace("__TEAL__", TEAL)

with gr.Blocks(title="Quartermaster - Personal Finance Coach", theme=quartermaster_theme, css=custom_css) as demo:
    gr.HTML(
        f"""
        <div id="hero">
          <div class="row">
            <img src="{LOGO_SRC}" alt="Quartermaster logo" />
            <h1>Quartermaster</h1>
          </div>
          <span class="tag">A personal finance coach for young adults.</span>
        </div>
        """
    )
    name_box = gr.Textbox(label="Your name", info="(Used to keep your saved memory separate from other users.)",
                          value="", placeholder="Jungkook", lines=1, max_lines=1)
    chatbot = gr.Chatbot(height=330, type="messages", show_label=False, bubble_full_width=False, elem_id="qm-chatbot")
    with gr.Row():
        msg = gr.Textbox(placeholder="Can I save 500 dollars in 3 months?", show_label=False, scale=8, lines=1, max_lines=3)
        send = gr.Button("➤", variant="primary", scale=0, elem_id="qm-send")
    with gr.Row():
        clear = gr.Button("Clear")
    send.click(respond, [msg, chatbot, name_box], [chatbot, msg])
    msg.submit(respond, [msg, chatbot, name_box], [chatbot, msg])
    clear.click(lambda: ([], ""), None, [chatbot, msg])

if __name__ == "__main__":
    port = int(os.environ.get("PORT", 7860))
    demo.launch(server_name="0.0.0.0", server_port=port, show_api=False)
