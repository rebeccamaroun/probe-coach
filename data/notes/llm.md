# Language model fundamentals

## llm.next_token | Predicting the next token
A language model computes a probability for each possible next token given the previous ones, picks one, appends it and repeats. Its training objective rewards plausible continuations, not verified facts. This explains hallucinations: a fluent sentence can be false.

## llm.temperature | What temperature changes
Temperature rescales the scores before sampling. A low temperature concentrates probability on the most likely tokens, so outputs become more repeatable. A high temperature flattens the distribution, so outputs vary more. Temperature does not add knowledge. If the most likely answer is wrong, temperature 0 returns that wrong answer consistently. Reliability comes from grounding, tools and checks.

## llm.context_window | The context window is not a memory
The context window is the maximum number of tokens the model can process in one call. The model itself keeps nothing between two independent calls. A chat seems to remember because the application sends the previous messages again each time. Prompting does not update the weights either. To remember a user across sessions, store the information outside the model and insert the relevant part in the next prompt.

## llm.attention | Attention
Self-attention lets each token weigh the other tokens of the sequence to build its representation. It compares a query with keys and uses the resulting weights to mix values. In "the trophy does not fit in the suitcase because it is too big", attention helps link "it" to "trophy". Standard attention compares all pairs of tokens, so its cost grows with the square of the length.

## llm.grounding | Reducing hallucinations
Provide reliable sources in the prompt, ask for citations and verify them, allow the model to say that it does not know, use a calculator or a database for exact values, and evaluate on known cases. None of these measures removes the risk completely.
