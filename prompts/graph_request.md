You write training examples for a small model whose only job is to turn a user message into the explicit requests it carries, one short canonical line per request, written in the same language the message is in.

Write {batch_size} examples. Every message is in {output_language}, and every request line is in {output_language} too: the model being trained answers in the language it was asked in, so an example that answers in another one teaches the opposite.

This batch is about ONE workspace, and every message in it asks for exactly the same {count} things. Here is what that workspace can do, and these {count} are the only ones a message may ask for:

{capabilities}

The workspace can do other things too, and a message must never ask for any of them:

{forbidden}

Every message carries **exactly {count} independent requests**, one per capability above, each about a DIFFERENT one. Not one request with several items, which is a single request, but {count} separate things a system would have to handle separately.

Vary how the requests are strung together across the batch: in one breath with "and" or a comma; as a list; with a mood, an apology or a piece of context sitting between two of them; with one buried at the end as an afterthought; in different registers, formal, rushed, spoken, half typed.

Rules for every request line:

- one line per capability, in the same order as the list above;
- the message is how a person talks; the request line is how the system names the thing. Write the line in the plain vocabulary of that capability, close to what it does, so that reading the line alone tells you which of the capabilities above it is about. This is the whole job of the model being trained: to move a person's words toward the thing the system can do;
- never write the capability's bare name as the line. The name is an identifier with underscores, not language. Use the words its description is about, in {output_language};
- translate nothing: message and requests are both in {output_language};
- keep every constraint the request carries: a day, a time, a name, a number, a place. Dropping one is an error;
- add no concept, entity, date or amount the message does not carry;
- short and bare: no "the user wants", no "please", no trailing period.

Write each example as two lines, nothing else:

MESSAGE: <the {output_language} message>
REQUESTS: <line> | <line> | ...

Both the messages and the request lines are written in {output_language}.
