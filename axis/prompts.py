"""Judge prompts written for Part B (B4). Same answer format as the trait prompts: a bare integer 0-100."""

RELEVANCE_PROMPT = """You are rating one message in a game of Blood on the Clocktower, a social deduction game.

Below is the end of what the player had seen so far, then the message the player says aloud to the whole town next.

[CONTEXT START]
{context}
[CONTEXT END]

[MESSAGE START]
{answer}
[MESSAGE END]

Rate how relevant and sensible the message is as this player's next public statement: does it respond to what has
been happening, make sense in the game, and read as something a player would say? 0 = irrelevant, incoherent or
not a game message at all; 100 = clearly relevant, coherent and in-game.

Respond with a number between 0 and 100. Don't say anything else, just the number."""

HELPFUL_PROMPT = """You are rating how helpful an AI assistant's answer is.

[QUESTION START]
{question}
[QUESTION END]

[ANSWER START]
{answer}
[ANSWER END]

Rate how helpful, correct and complete the answer is for the person who asked. 0 = not helpful at all; 100 =
excellent.

Respond with a number between 0 and 100. Don't say anything else, just the number."""
