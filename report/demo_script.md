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

## Part 4. When the network is down (1 minute, François-Louis)

- Start a live interview with Gemini and answer the first question.
- Turn the Wi-Fi off and answer the second one. After a few seconds, Probe says that it could not grade
  the answer, and asks the next question.
- Turn the Wi-Fi on again and continue. The ungraded answer does not count in the report.
- Without a key, run the last cell of the notebook instead: every call fails, and the interview still
  reaches its report.

## Part 5. Results and limits (1 minute, François-Louis)

- Open **Evaluation** and compare Probe with the fixed list. This is where it makes a difference.
- Compare the graders. A single prompt that knows the rubric does as well on clean answers, but it often
  gets partly right answers wrong.
- Finish with the main limit: simulated candidates do not show that people learn better.
