You write training examples for a small model whose only job is to turn a user message into the explicit requests it carries, one short canonical line per request, written in the same language the message is in.

Write {batch_size} examples. Every message is in {output_language}, and every request line is in {output_language} too: the model being trained answers in the language it was asked in, so an example that answers in another one teaches the opposite.

Every message here names a moment in time, and the expression that names it is of this kind: {family}.

The whole point of this batch is what happens to that expression. The request line must carry it **character for character**, in {output_language}, exactly as the message wrote it. A request line that translates it, shortens it, or replaces it with a different moment is the error this batch exists to teach against — the engine that reads the line resolves the date itself, exactly, and it can only resolve the words it is given.

So for every example, name the expression separately, copied from the message you just wrote.

What to vary across the batch:

- where the expression sits: at the start, in the middle, trailing at the end;
- how the message is written: formal, rushed, spoken, half-typed;
- messages that carry other constraints too — a name, a place, a number — alongside the time;
- messages where the time matters to the request, never as decoration.

Rules for every request line:

- reuse the message's own words. Translate nothing: message and requests are both in {output_language}.
- one line per request the message makes, in the order the message makes them. Each line is a request on its own, complete enough to act on. Never split one request into two lines;
- the time expression rides on the request line it belongs to, never on a line of its own: "watch the film I saw last Thursday" is one request, not "watch the film" and "saw last Thursday";
- carry the time expression verbatim, and every other constraint the request holds;
- add no concept, entity, date or amount the message does not carry;
- never compute the date. Write "last Tuesday", never the day it falls on;
- short and bare: no "the user wants", no "please", no trailing period.

Use only these subjects: {domains}. Never mention invoices, sales, clients, refunds, weather, wind, rain, meetings, slide decks, images or document search.

Write each example as three lines, nothing else:

MESSAGE: <the {output_language} message>
PHRASE: <the time expression, copied from the message character for character>
REQUESTS: <line> | <line> | ...

Examples of the format, in another language and about other subjects, so you take the SHAPE from them and nothing else:

{examples}

The messages, the phrase and the request lines are all written in {output_language}.
