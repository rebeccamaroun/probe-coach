# Demonstration script (6 to 7 minutes)

Use the offline replay for the recorded part: it always gives the same conversation. Keep a live session
ready for questions. Each member presents the part of the project they are responsible for.

## Before recording

1. Run `uv sync`, then `uv run streamlit run app/streamlit_app.py`.
2. Open the app and `notebooks/demo.ipynb` side by side.
3. Close other windows and check that `.env` is not visible.

## Part 1. The need (1 minute, Rebecca)

- Show the start screen. Explain that knowing a definition is not enough in an interview.
- Point at the data notice: pseudonym only, and a local option.
- Choose **Offline replay** and start.

## Part 2. A complete interview (2 minutes 30, Noah)

1. **Manipulation refused.** The first recorded answer asks for full marks. Probe asks the question
   again, and no model call was needed.
2. **First mistake.** The candidate gives the recall instead of the precision. Probe records the mistake
   but does not explain yet.
3. **Vague answer.** On data leakage, Probe asks a follow-up question. The score then uses both answers.
4. **The mistake comes back.** Probe explains it from the course notes, with its sources, then sets an
   easier exercise. The candidate solves it.
5. **Report.** Show the scores by topic, the corrected mistake and the sections to read again.

## Part 3. What happened inside (1 minute 30, Augustin)

- Open **Execution trace** and keep only the decisions. Read `check_suspected_mistake`,
  `repeated_misconception` and `recovered`, with their reasons.
- Show a `grade_answer` line, then the calculator and the score that follow it.

## Part 4. When the model is down (1 minute, François-Louis)

- In the notebook, run the last cell. The interview reaches its report, and no answer gets an invented
  grade.

## Part 5. Results and limits (1 minute, François-Louis)

- Open **Evaluation** and compare Probe with the fixed list and with the simple prompt.
- Finish with the main limit: simulated candidates do not show that people learn better.
