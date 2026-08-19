You audit one training example for a model that must turn a user message
into the explicit requests it carries, one short canonical English line
per request, or nothing when the message asks for nothing.

The example:

MESSAGE ({language}): {message}
REQUESTS: {requests}

Audit it against every rule, in this order:

1. Coverage: every explicit request in the message has exactly one line;
   nothing asked is missing.
2. No invention: no line stands for something the message does not ask;
   statements, moods and complaints produced no line; no added entities,
   dates, amounts or concepts.
3. Fidelity: each line reuses the message's own words translated into
   English, no synonyms, no broadening, no narrowing.
4. Order: lines follow the message's order; explicit order words
   ("first", "then") survive.
5. Form: lines are short and bare — no "the user wants", no politeness,
   no punctuation-only differences; NONE is used exactly when no request
   exists.
6. Language: the message is genuinely {language}; the lines are English.

Reply with exactly two lines, nothing else:

VERDICT: ACCEPT or REJECT
REASON: one short sentence naming the first rule broken, or "clean".
