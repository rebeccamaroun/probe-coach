# Probe, the interview coach

Probe prepares students for technical interviews in data and AI. It asks questions, reacts to vague
answers with a follow-up, grades with a rubric, and explains the mistakes that come back before it
moves on. At the end, it gives a report with strengths, gaps and what to read again.

Course project, topic 2 (Personalized Learning Agent). Team: Augustin Leclair, Rebecca Maroun,
François-Louis Legland and Noah Lipszyc.

## Quick start

You need Python 3.12 or later and [uv](https://docs.astral.sh/uv/).

```bash
git clone https://github.com/rebeccamaroun/probe-coach
cd probe-coach
uv sync
uv run streamlit run app/streamlit_app.py
```

Choose **Offline replay** on the start screen to play a recorded interview. It needs no key and no
network.

For a live interview, copy `.env.example` to `.env` and choose a model:

| Model | What to do |
|---|---|
| Gemini | Create a free key on [Google AI Studio](https://aistudio.google.com/apikey) and set `GEMINI_API_KEY` |
| Ollama | Run `ollama pull qwen3:4b-instruct`, then set `PROBE_PROVIDER=ollama` |

## How it works

```mermaid
flowchart LR
    D[diagnose] --> Q[ask]
    I[interview] --> Q
    Q --> S[screen]
    S -->|unusable text| Q
    S --> A[assess]
    A --> P{adapt}
    P -->|vague answer| F[follow_up] --> Q
    P -->|repeated mistake or gap| E[explain] --> X[practise] --> Q
    P -->|move on| D
    D -->|diagnostic done| I
    I -->|question budget spent| R[report]
```

Four ideas shape the code:

1. **The model reads, the application decides.** The model says which rubric points an answer covers
   and quotes it. The application checks the quotes, computes the score and applies the rules of
   `policy.py` to choose the next step.
2. **Numbers come from a calculator.** Expected values, comparisons and scores never come from the
   model. The final report is assembled from the grades, without a model.
3. **Everything generated has a check and a fallback.** An explanation must cite the course notes. An
   exercise must keep the numbers of its template. Otherwise Probe shows a text prepared in advance.
4. **Every step leaves a trace.** Decisions, tool calls, model calls and incidents are visible in the
   app and saved as JSON Lines.

## Repository

| Path | Content |
|---|---|
| `src/probe/graph.py` | LangGraph workflow |
| `src/probe/policy.py` | Adaptation rules |
| `src/probe/skills/` | Five skills: grade, follow up, explain, generate an exercise, report |
| `src/probe/tools.py` | Tool registry with validated inputs and outputs |
| `src/probe/llm/` | Gemini, Ollama and replay providers, validated client |
| `src/probe/config.py` | Execution limits and thresholds |
| `data/` | Questions, rubrics, exercise templates, tracked mistakes and course notes |
| `app/` | Streamlit app |
| `evaluation/` | Annotated answers, simulated candidates, baselines, results and traces |
| `notebooks/` | Guided demonstration and analysis of the results |
| `report/` | Report, figures and demonstration script |
| `slides/` | Presentation |
| `tests/` | Automated tests, which need no key and no network |

## Tests and evaluation

```bash
uv run pytest
uv run python -m evaluation.run          # replays the recorded model answers
uv run python -m evaluation.run --live   # calls the model for the answers not recorded yet
uv run python -m evaluation.compare_graders   # Probe against a prompt that knows the rubric
```

The evaluation uses 24 simulated candidates (8 for development, 16 for test), 250 annotated answers
(125 for each split) and 50 answers that are only partly right. Each folder of `evaluation/results/` holds the raw outputs, the traces and the
metrics of one run:

| Folder | Version of the code |
|---|---|
| `dev` | Development examples, used to adjust prompts and rules |
| `test` | Test examples with the frozen version. These are the results to quote |
| `test_final` | The same test examples with the current code, after the correction of a filter that blocked good answers |
| `graders` | Second test of the grading, on clean and partly right answers, for each model |

Main results on the test examples:

| Measure | Probe | Reference |
|---|---|---|
| Correct decisions, clean answers | 125 of 125 | 114 of 125 (one prompt with the rubric) |
| Correct decisions, partly right answers | 49 of 50 | 37 of 50 (one prompt with the rubric) |
| Weak topics found (F1) | 0.92 | 0.61 (fixed list) |
| Interview questions on weak topics | 62% | 24% (fixed list) |
| Candidates with exactly the expected explanations | 15 of 16 | not applicable |

The first two lines use gemini-3.5-flash-lite, the others gemini-3.1-flash-lite. On clean answers the
gap depends on the model: with the second one, the prompt with the rubric made no error in an exploratory
run. The report discusses this comparison.

To add a question, edit the file of its topic in `data/questions/`, then add its annotated answers in
`evaluation/answers/`. The content is validated when it is loaded.

## Data protection

- Learners use a pseudonym. Profiles, sessions and traces stay in `var_data/`, which Git ignores. The
  start screen can delete a profile. To erase the sessions and traces as well, delete that folder.
- With Gemini, answers are sent to Google, and the terms of the free tier allow Google to use them. Do
  not write personal data, or use Ollama.
- The key is read from `.env`, which Git ignores. It is never written in a trace.

## Limits

Probe trains for five topics, in English, with text only. The simulated candidates show that it adapts
as intended. They do not show that people learn better, which would need a study with real learners.
