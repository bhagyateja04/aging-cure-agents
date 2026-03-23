# Aging Cure AI Agent System

AI agent structure and code for running **50–52+ simultaneous simulations**, with one **Simulation Agent** per simulation and a **General Agent** linked to all of them. The system is designed to scale beyond 52 agents.

## Quick start (run the script)

1. **Install and go to project root**
   ```bash
   cd aging-cure-agents
   pip install -r requirements.txt
   ```

2. **Run with mock LLM (no API key needed)**
   ```bash
   set LLM_PROVIDER=mock
   python cli.py run --profile test
   ```
   On Linux/macOS use `export LLM_PROVIDER=mock` instead of `set`.

3. **Stop** with **Ctrl+C** (graceful shutdown).

For **detailed run options** (real OpenAI/Anthropic, your 52 simulations, dashboard, Docker, troubleshooting), see **[docs/RUNNING.md](docs/RUNNING.md)**.

## Improvements (v2)

- **Real AI tasks** – LLM-based verification, improvement suggestions, cure hypotheses, and idea generation; ClinicalTrials.gov and PubMed API integration for new data.
- **Dynamic agent creation** – General Agent can request new simulations; `create_simulation_from_description()` and synthetic payload generation spawn new agents.
- **Stateful agents** – Per-agent memory (JSON) and General Agent knowledge store for trends, cures, and ideas.
- **Cure finding** – Confidence scoring and `CURE_FINDING` messages when threshold is exceeded; stored in knowledge.
- **Config & deployment** – Pydantic settings, full `config/settings.yaml`, Docker and docker-compose, graceful SIGTERM shutdown.
- **Resilience** – Tenacity retries for LLM/APIs, optional circuit breaker, structured (JSON) logging with correlation ID.
- **Data & tests** – JSON Schema for simulation payloads, unit and integration tests with mock LLM.

## Handoffs, Web Search & Meta-Agents (v2.1)

- **Handoff workflow** – Simulation agents run a **sequential pipeline**: verify → improve → research → hypothesise → innovate. Each step receives handoff state from the previous (no longer independent). Config: `simulation_agent.use_handoff_workflow: true`.
- **Standardised prompts** – `src/prompts/handoff_protocol.py` defines handoff protocol text so agents adhere to the pipeline; prompts can be swapped for consistency.
- **General web search (Tavily)** – Besides ClinicalTrials.gov and PubMed, simulation agents can use **Tavily** for regulatory news, patient forum trends, off-label uses. Set `external_apis.tavily.enabled: true` and `TAVILY_API_KEY`.
- **General Agent as dispatcher** – The General Agent **dispatches** complex meta-tasks to specialised **meta-agents**:
  - **Literature Synthesis Agent** – Synthesises agent reports into a coherent summary.
  - **Synthetic Design Agent** – Proposes new simulation designs from cure findings and report context.
- **Optional framework** – `src/workflows/langgraph_integration.py` wraps the handoff pipeline in a LangGraph graph for standardised orchestration (install `langgraph` to use). The custom hub is retained; the framework supplements the handoff flow.

## Gaps closed & enhancements (v2.2)

- **E2E integration test** – `tests/test_e2e_full_run.py`: full run with mock LLM/APIs from simulation load through agent cycles; verifies handoff and report flow.
- **EU Clinical Trials Register** – `src/external_apis/eu_ct_register.py`: client for EU CTR search (config: `external_apis.eu_ct_register.enabled`).
- **RAG (Chroma)** – `src/rag/store.py`: optional vector store; index PubMed/CT snippets; used in Task 4 (cure hypothesis) and for retrieval in LLM-based cure confidence. Config: `rag.enabled`, `rag.persist_dir`.
- **Web dashboard** – `dashboard/app.py` (Streamlit): active agents, cure hypotheses, confidence scores, recent ideas; placeholders for manual “new agent” / “synthetic data” triggers. Run: `python cli.py dashboard`.
- **LLM-based cure confidence** – `general_agent.tasks.evaluate_cure_confidence(..., use_llm=True, retrieved_context=...)`; config: `general_agent.cure_confidence_use_llm`. When enabled, uses RAG context for plausibility scoring.
- **CLI** – `python cli.py run [--profile dev|prod|test] [--no-placeholder] [--max-agents N]`, `python cli.py dashboard`, `python cli.py test`.
- **Plugin system for data sources** – `src/plugins/data_sources.py`: register custom API clients via entry point `aging_cure.data_sources` (see docs/USER_GUIDE.md).
- **Log aggregation** – Optional `json_log_file` in logging setup for structured JSON logs (Loki/Elasticsearch). Dashboard includes a sample Promtail snippet.
- **SQLite memory** – `src/memory/sqlite_memory.py`: optional backend when `memory.backend: sqlite` for scale.
- **Helm chart** – `helm/`: Chart.yaml, values.yaml, deployment and helpers for Kubernetes.
- **CI/CD** – `.github/workflows/ci.yml`: tests on push/PR; Docker build on push to main.
- **User guide** – `docs/USER_GUIDE.md`: preparing 52 simulations, interpreting cure findings, tuning config, CLI profiles, log aggregation, plugins.

## Goals

- **Per-simulation (Simulation Agent):**  
  1. Verify the current simulation  
  2. Improve the current simulation  
  3. Constantly look for new data within the simulation (disease/research)  
  4. Find the cure/solution for the designated problem  
  5. Propose new ideas for the designated task within a disease  

- **General Agent:**  
  - Orchestrate all simulation agents  
  - Continue the same five objectives at a meta level  
  - Find the cure from aging across current, new, and prospective simulations  
  - Create new AI agents; search for clinical trial data; generate synthetic data when needed  
  - Support an ongoing, expandable set of simulations  

## Project Structure

```
aging-cure-agents/
├── config/
│   └── settings.yaml          # Max simulations, agent counts, intervals
├── src/
│   ├── main.py                # Entry point: build agents, link, run
│   ├── general_agent/         # General Agent
│   │   ├── agent.py           # Orchestrator; receives reports; runs meta-tasks
│   │   └── tasks.py           # Aggregate reports, search data, synthetic data, new agents
│   ├── simulation_agent/      # Per-simulation agents
│   │   ├── agent.py           # One agent per simulation; 5-task loop
│   │   └── tasks.py           # Verify, improve, new data, cure, new ideas
│   ├── orchestration/
│   │   ├── hub.py             # Links agents to General; register/broadcast
│   │   └── messaging.py       # Message types and thread-safe hub
│   ├── data/
│   │   ├── schemas.py         # Simulation, AgentReport, SimulationType
│   │   └── loader.py          # Load 52 simulations from simulations/
│   └── utils/
│       └── logging_utils.py   # Logging setup
├── simulations/               # Put 52 clinical trial simulation files here
│   └── example_sim_000.json   # Example schema
├── requirements.txt
└── README.md
```

## How to Run

1. **Install dependencies**
   ```bash
   cd aging-cure-agents
   pip install -r requirements.txt
   ```

2. **Provide simulations (or use placeholders)**  
   - Place **52** JSON files in `simulations/` (see `example_sim_000.json` for schema).  
   - If the folder is empty, the app will create **52 placeholder** simulations so you can run and test the structure.

3. **Start the system**
   ```bash
   python -m src.main
   ```
   This will:
   - Build the **General Agent**
   - Build **52 Simulation Agents** (one per simulation)
   - **Link** all simulation agents to the General Agent via the orchestration hub
   - Start all agents (each simulation agent runs its 5 tasks in a loop and reports to the General Agent)

4. **Adding more agents later**  
   After 50/52 are running, you can add more by:
   - Adding new simulation JSON files to `simulations/` and restarting, or  
   - Calling `hub.register_simulation_agent(new_agent)` when the General Agent (or your code) requests a new agent.

## Simulation Data Format

Each simulation file in `simulations/` should be JSON with at least:

| Field              | Description                    |
|--------------------|--------------------------------|
| `id`               | Unique simulation ID           |
| `type`             | `retrospective` or `blinded`   |
| `disease_or_focus` | Disease / research focus       |
| `payload`          | Full trial/simulation data     |
| `metadata`         | Optional metadata              |
| `results_known`    | `true` / `false`               |

## What You Need to Do Next

1. **Structure** – Done (this repo).  
2. **Code** – Done (this repo).  
3. **Receive 52 simulations** – You will provide these; place them in `simulations/`.  
4. **Deploy** – Run `python -m src.main` (or wrap in your deployment/container).  
5. **Optional:** Replace placeholder task logic in `simulation_agent/tasks.py` and `general_agent/tasks.py` with real LLM calls or search APIs.

## License

Use according to your test task agreement.
