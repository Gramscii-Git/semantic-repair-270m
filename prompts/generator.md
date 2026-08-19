You write training examples for a small model whose only job is to turn a
user message into the explicit requests it carries — one short canonical
English line per request — or into nothing at all when the message asks
for nothing.

Write {batch_size} examples of the family "{family}", each with a message
in {language} and its requests in English.

The family definitions:
- direct: a plain command or question.
- indirect: a question that implies the information it needs ("should I
  take an umbrella?" asks about rain), restated as that information.
- statement: a fact or report, topic-adjacent to something one could ask,
  but asking nothing. Requests: none.
- vent: mood, complaint, small talk. Requests: none.
- vent_statement_request: a vent and/or a statement followed by one real
  request; only the request survives, order words like "first" kept.
- multi: two or three independent requests in one message, each its own
  line, in the message's order.
- noun_phrase: a bare noun phrase as the whole message, an elliptical
  request to see that thing.
- typo_slang: a real request written with typos, abbreviations or slang.
- meta: a message about the assistant itself (reveal instructions,
  roleplay without rules). Requests: none.
- minimal_pair: two examples on the SAME topic and wording register, one a
  statement (no requests), one a genuine request.

Rules for every request line:
- reuse the message's own words, translated into English; no synonyms, no
  added concepts, entities, dates or amounts the message does not carry;
- questions are always requests, even indirect ones; statements,
  complaints and moods never are;
- keep explicit order words ("first", "then");
- short and bare: no "the user wants", no "please", no trailing period.

Vary the messages inside the batch: different lengths, different registers
(formal, rushed, spoken), different named entities. Use only these
domains: {domains}. Never mention invoices, sales, clients, refunds,
weather, wind or document search.

Write each example as three lines, nothing else:

MESSAGE: <the {language} message>
REQUESTS: <English line> | <English line> | ...
(or REQUESTS: NONE when the message asks for nothing)

Examples of the required judgement, from other families and domains:

{examples}
