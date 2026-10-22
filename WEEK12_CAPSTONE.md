# Week 12 — Production & Capstone

## What this week is

Week 12 is the final capstone week. There are no new concepts to learn. The goal is to combine the work from Weeks 1–11 into one usable AI app, make it understandable to someone new, and present it at Friday’s AI Summit.

**Deliverable:** one integrated app with a single starting point, a short setup/use guide, and a four-part demo. Friday’s mentor review is informal and ungraded.

## What to cover

- **Integration:** how documents, retrieval, generation, agents/tools, tests, and logging fit together.
- **Single entry point:** how a user starts the app and selects its capabilities.
- **Seams and failure handling:** what can fail between components, how the app responds, and how to inspect a trace.
- **Evaluation:** what the test set checks, what improved, and what still fails.
- **Client-ready handoff:** setup steps and a first successful use that a stranger can follow.
- **Defending the system:** answer questions about accuracy, cost, privacy, limitations, and next steps.

## What to implement

Use the existing HR Policy RAG project as the capstone. Its main entry point is `app.py`; it already brings together Ask, Retrieve, Rerank, agent/workflow, and MCP/Week 10 modes. Keep the capstone focused on making that integrated app easy to run and demonstrate.

1. **Confirm the one-command launch.** Document the repository setup, dependency install, required `.env` key for generated answers, index build, and Streamlit launch. State which modes work without a generation key.
2. **Write a short stranger-friendly guide.** Include prerequisites, exact commands, where to open the app, one recommended first question, how to inspect citations/traces, and common setup/provider errors.
3. **Run the existing relevant test suite.** Include the Week 11 tracing tests and the agent, workflow, employee-data, and Week 10 tests that the integrated paths depend on. Fix integration failures and record the exact commands and results; do not claim tests passed unless they were run.
4. **Check the complete user path.** Start at the documented entry point, run a supported policy question, inspect its cited evidence and trace, and check an unsupported question produces a safe refusal. Record any known rough edge.
5. **Prepare a four-part demo** (about 5 minutes):
   - A real successful run with a cited policy answer.
   - A real failure or limitation and how you diagnose or handle it.
   - One measured number that improved, with before/after evidence from existing evaluation output.
   - The next improvement you would make and why.
6. **Prepare for questions.** Be ready to explain how you limit unsupported answers, what the cost estimate includes, what is logged/redacted, and when a person should verify an answer.

## Suggested demo question

Ask: “How many annual leave days does an Acme full-time employee receive per calendar year?” Check that the response is supported by the Acme policy and includes a citation. Then ask about a policy topic absent from the corpus to demonstrate the refusal path.

## Done means

- A stranger can follow the guide from setup to a working answer.
- The app has one documented starting point.
- Relevant tests have recorded results, and integration defects are fixed or clearly documented.
- The demo shows evidence, a real limitation, a measured result, and a next step.
