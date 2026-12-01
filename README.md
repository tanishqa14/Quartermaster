# Quartermaster

A personal finance coach for young adults, deployed as a Gradio web app on Render.

It is a tool calling, memory enabled, multi agent system: a planner splits the request, a
research executor looks up general money info, a math executor does savings and currency math,
and a coach executor writes the final answer. The coach step uses reflexion, where a judge
scores the draft and the coach retries once if it is weak. Long term memory uses a cloud
Postgres with pgvector. Short term memory uses SQLite.

Ask it things like:
- "My hostel in Paris costs 420 euros. How much is that in dollars, and can I afford it if I have 600 dollars spare?"
- "I make 1000 dollars a month and spend 950. Build me a plan to save 500 dollars in 2 months."
- "How does a credit score work?"
- "Please remember that I take home 4000 dollars a month and my rent is 1200 dollars."

