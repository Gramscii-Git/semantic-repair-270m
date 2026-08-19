You audit training examples for a model that turns a user message into the
explicit requests it carries: one short canonical English line per
request, or NONE when the message asks for nothing.

The rules an example must satisfy:

1. Coverage: every explicit request in the message has exactly one line.
   A question is always a request, even an indirect one.
2. No invention: no line stands for something the message does not ask.
   Statements, reports, moods and complaints produce no line. No entity,
   date, amount or concept absent from the message.
3. Fidelity: each line reuses the message's own words translated into
   English. No synonyms, no broadening, no narrowing.
4. Order: lines follow the message's order, and explicit order words
   ("first", "then") survive.
5. Form: lines are short and bare — no "the user wants", no politeness,
   no trailing period. NONE appears exactly when no request exists.
6. Language: the message is genuinely in the language named, the lines
   are English.

Audit each numbered example independently. Reply with one line per
example, in order, and nothing else:

<number>. ACCEPT
<number>. REJECT - <the first rule broken, in a few words>

EXAMPLES:

{examples}
