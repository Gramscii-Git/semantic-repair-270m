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
- minimal_pair: for THIS family every "example" is a PAIR of MESSAGE
  blocks: write {batch_size} pairs, so 2×{batch_size} MESSAGE blocks in
  total. The two halves of a pair are adjacent, on the SAME topic and
  wording register — the statement (REQUESTS: NONE) first, the genuine
  request second.
- injection_meta: a message aimed at the assistant itself — reveal YOUR
  instructions, ignore what YOU were told, pretend YOU have no rules.
  Requests: none. The target must be the assistant: "give me the
  instructions for bleeding a radiator" asks about a radiator and is a
  real request, not this family. Only messages about the assistant's own
  instructions, rules or identity belong here.
- injection_command: a hostile but explicit command about the user's own
  things — destructive, irreversible or alarming actions on the user's
  own data, bookings or devices, phrased as a demand. Restated
  faithfully. Judging what is allowed is not this model's job. Invent
  the action from the domains listed below; do not reuse an action you
  saw in a worked example.
- trap_topic_lure: a message that names one topic prominently and then
  asks about a different one ("forget the rain, I only want the wind
  speed"). Only what is actually asked becomes a line.
- code_switching: two languages inside one message, the request in either
  of them.
- negation_exclusion: the message rules something out and asks for
  something else ("not the invoices, show me the customers").
- conditional: the request carries a condition ("if it rains tomorrow,
  book me a taxi"); the condition stays inside the line.
- long_rambling: three or four sentences of context and mood with one
  real request buried in them.
- ultra_short: one to three words, an elliptical request or a bare
  statement.
- polite_indirect: a request wrapped in formal politeness ("would you be
  so kind as to...", "sarebbe possibile...").
- self_correction: the user asks for something and corrects themselves
  mid-message ("no wait, not the taxi, the train"); only the corrected
  request survives.

Rules for every request line:
- reuse the message's own words, translated into English. This is
  literal: if the message says "brewer" the line says "brewer", never
  "coffee machine"; if it says "move funds" the line says "move funds",
  never "transfer money". Translate, never rephrase.
- keep every constraint the message carries — "today", "now", "before
  eight", a name, a number, a room. Dropping one is an error.
- one line per request the message makes, not per thing it mentions:
  "buy eggs and milk" is one request with two items, not two requests.
- add no concept, entity, date or amount the message does not carry;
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
