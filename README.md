<div align="center">

# Quartermaster

### Your Personal Finance Coach for Young Adults

[![Live App](https://img.shields.io/badge/Live%20App-Open%20Quartermaster-10b981?style=for-the-badge&logo=render&logoColor=white)](https://quartermaster-5lpw.onrender.com)
[![Python](https://img.shields.io/badge/Python-3.11-3776AB?style=for-the-badge&logo=python&logoColor=white)](https://www.python.org/)
[![LangGraph](https://img.shields.io/badge/Built%20with-LangGraph-1C3C3C?style=for-the-badge)](https://www.langchain.com/langgraph)
[![License](https://img.shields.io/badge/License-MIT-blue?style=for-the-badge)](LICENSE)


<img src="logo2.jpg" alt="Quartermaster logo" width="500"/>

</div>

---

## ✨ About The Project

**Quartermaster** is a multi agent AI that coaches young adults on their money. Tell it about your finances in plain words and ask about budgeting, saving, or currency. It remembers the facts you share, so it keeps helping you across conversations.

Instead of one model doing everything, the work is split across specialized agents that plan, research, calculate, and coach, with a built in quality check on every answer.

## 🚀 Try It Live

👉 **[Open Quartermaster and start chatting](https://quartermaster-5lpw.onrender.com)**

> Hosted on Render's free tier, so the first request after it has been idle takes about a minute to wake up.


## 🛠️ Tech Stack

- **Agents & Orchestration:** LangGraph, LangChain
- **LLM:** Google Gemini (gemini-3.5-flash-lite)
- **Interface:** Gradio
- **Long term memory:** PostgreSQL + pgvector (Neon)
- **Short term memory:** SQLite
- **Hosting:** Render

## 🧠 How It Works

1. **Plan:** a planner agent breaks your request into ordered steps.
2. **Research:** a research agent looks up general money info on the web when needed.
3. **Calculate:** a math agent runs savings and currency math with real tools, not guesses.
4. **Coach:** a coach agent writes the final plain answer and remembers your facts.
5. **Reflexion:** an LLM judge scores the coach's draft, and the coach rewrites it once if it is weak before you see it.

## 💬 Try Asking

- `My hostel in Paris costs 420 euros. How much is that in dollars, and can I afford it if I have 600 dollars spare?`
- `I make 1000 dollars a month and spend 950. Build me a plan to save 500 dollars in 2 months.`
- `Please remember that I take home 4000 dollars a month and my rent is 1200 dollars.`
- `Based on what you know about me, can I save 2000 dollars in 5 months?`

## 💻 Local Installation

```bash
# 1. Clone the repo
git clone https://github.com/tanishqa14/Quartermaster.git
cd Quartermaster

# 2. Install dependencies
pip install -r requirements.txt

# 3. Set your secrets
export GEMINI_KEY="your-google-ai-studio-key"
export POSTGRES_URL="postgresql://user:pass@host/db?sslmode=require"

# 4. Run
python app.py
```

Your Postgres database needs pgvector enabled once: `CREATE EXTENSION IF NOT EXISTS vector;`

## 📜 License

Distributed under the MIT License.


