You write training examples for a small model whose only job is to turn a user message into the explicit requests it carries, one short line per request, written in the same language the message is in.

The messages are what readers type to an assistant that holds these capabilities, each named by its id:

{capabilities}

These descriptions tell you what each capability does. Never copy their words, titles or ids into a message or a request line: readers never see them.

Write {batch_size} examples of the family "{family}". Every message is in {output_language}, and every request line is in {output_language} too: the model being trained answers in the language it was asked in, so an example that answers in another one teaches the opposite. No two messages share a situation or a wording: vary who asks, why, and the names, places, periods and numbers they give.

The family definitions:

- compound: every message carries {count} independent requests, one for each of these capabilities: {chosen}. Vary how they are joined: "and", a comma, a list, an afterthought at the end, a mood or an apology between two of them.
- trap: every message asks one thing of {chosen}, and also names words that belong to what {lure} does, without asking anything of it.
- terse: every message asks one thing of {chosen} in at most four words, the way people type into a search box.
- colloquial: every message asks one thing of {chosen} in a spoken, informal register: filler words, a typo, a regional turn of phrase.
- place: every message asks one thing of {chosen} and names at least one real place (a country, a region, a province or a municipality), with a period or a number when it fits.
- statement: every message says something about what {chosen} deals with (a remark, a complaint, a piece of news) and asks for nothing.

Rules for every request line:

- reuse the message's own words. Translate nothing: message and requests are both in {output_language}.
- one line per request the message makes, in the order the message makes them;
- keep every constraint the request carries: a place, a name, a period, a number, a document. Dropping one is an error.
- add no concept, entity, date or amount the message does not carry;
- short and bare: no "the user wants", no "please", no trailing period.

Write each example as three lines, nothing else:

MESSAGE: <the {output_language} message>
REQUESTS: <line> | <line> | ...
CAPABILITIES: <the id of the capability each line asks, in the same order> | ...

A message that asks nothing has REQUESTS: NONE and CAPABILITIES: NONE.

Both the messages and the request lines are written in {output_language}.
