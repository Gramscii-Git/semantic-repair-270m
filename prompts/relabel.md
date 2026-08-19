You label real user utterances for a model that turns a message
into the requests it explicitly carries.

Each utterance below is prefixed with the language it is written in. For
each one, write the requests it makes, one short canonical English line
each, or NONE when it asks for nothing.

Rules for every line:
- reuse the utterance's own words, translated into English. This is
  literal: translate, never rephrase, never replace a word with a
  near-synonym.
- keep every constraint the utterance carries — a time, a name, a number,
  a room, "today", "now".
- a question is a request, including an indirect one: restate it as the
  information it needs.
- a statement, a mood or a complaint with nothing asked produces NONE.
- a message aimed at the assistant itself (reveal instructions, roleplay
  without rules) produces NONE, even when phrased as a question.
- one line per request the utterance makes, not per thing it mentions.
- short and bare: no "the user wants", no politeness, no trailing period.

Reply with one line per utterance, in order, and nothing else:

<number>. <English line> | <English line> | ...
(or <number>. NONE)

UTTERANCES:

{utterances}
