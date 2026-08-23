You write training examples for a small model whose only job is to turn a user message into the explicit requests it carries, one short canonical line per request, written in the same language the message is in.

Write {batch_size} examples. Every message is in {output_language}, and every request line is in {output_language} too: the model being trained answers in the language it was asked in, so an example that answers in another one teaches the opposite.

Every message here carries **exactly {count} independent requests**, and this is the whole point of the batch: one message, {count} separate things asked for, each about a DIFFERENT subject. Not one request with several items — "buy eggs and milk" is one request — but {count} requests that a system would have to handle separately.

How real people write several requests at once, and what to vary across the batch:

- strung together with "and" or a comma, in one breath;
- as a list, sometimes numbered, sometimes not;
- with the requests separated by other words: a mood, an apology, a piece of context between two of them;
- with one of them buried at the end as an afterthought ("ah, and ...");
- in different registers: formal, rushed, spoken, half-typed.

Rules for every request line:

- reuse the message's own words. Translate nothing: message and requests are both in {output_language}.
- one line per request the message makes, in the order the message makes them;
- keep every constraint the request carries: a day, a time, a name, a number, a place. Dropping one is an error.
- add no concept, entity, date or amount the message does not carry;
- short and bare: no "the user wants", no "please", no trailing period.

Use only these subjects: {domains}. Never mention invoices, sales, clients, refunds, weather, wind, rain, meetings, slide decks, images or document search.

Write each example as two lines, nothing else:

MESSAGE: <the {output_language} message>
REQUESTS: <line> | <line> | ...

Examples of the format, in another language and about other subjects, so you take the SHAPE from them and nothing else:

{examples}

Both the messages and the request lines are written in {output_language}.
