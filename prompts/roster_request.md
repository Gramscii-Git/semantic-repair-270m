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
- conversation: every message asks {chosen} for a summary or a recap of the conversation so far, often after a filler such as "no", "ok", "I didn't get it", "fine then". The request line keeps the request and drops the filler.
- topic: every message names a statistical subject for {chosen} with no verb, at most six words, sometimes with a place or a year. The request line asks for the statistics of that subject.
- news: every message asks {chosen} what is new, what changed or whether a new version came out of a named piece of software, a product or a technology.
- lowercase: every message asks one thing of {chosen} with every name written in lowercase and one typo. The request line capitalises the names and fixes the typo.
- acknowledgement: every message is a reply in a chat right after an answer from {chosen} that asks nothing new: thanks, agreement, a refusal, or confusion without asking for anything. Half of them start the way a request would ("no", "ok", "I didn't get it", "fine then") and stop there.
- tangle: every message is long, two to four sentences, and noisy: small talk, a hesitation, a correction, or something the reader says they do NOT want. It carries {count} independent requests, one for each of these capabilities: {chosen}. Often it opens with a word such as "no", "ok" or "wait", said in {output_language}. Vary the shape: sometimes one long sentence, sometimes several short ones, the requests in any order. Only the requests become lines; what the reader refuses never does.
- same: every message carries {count} requests that all go to the same capability, {chosen}, each with its own object, place, person or year ("the population of Cagliari in 2020 and that of Sassari in 2022"). One line per request, each keeping its own object and year.
- correction: every message asks one thing of {chosen}, then corrects itself ("no wait", "sorry, I meant", "actually"). The line carries only the corrected request, with the corrected value.
- reference: every message asks {chosen} to do something with the conversation itself: repeat, explain again, simplify, shorten, summarise what was just said. It is a request and gets a line.
- dates: every message carries {count} requests for {chosen} that name days, months or years: sometimes one date shared by both requests (repeat it in each line), sometimes a different date for each (keep each in its own line), sometimes "yesterday", "last week", "this weekend".
- pair: write the batch as minimal pairs: a message that asks nothing ("ok thanks", "got it", "fine") followed by the same opening with one request for {chosen} added ("ok thanks, now ..."). The first of each pair has REQUESTS: NONE and CAPABILITIES: NONE.
- unsupported: every message makes one request that no listed capability serves: a calculation, a translation, an opinion, a booking, writing a poem. It can be long, with numbers and details. The line restates the request faithfully, with every number and detail it needs; CAPABILITIES is NONE.

Rules for every request line:

- reuse the message's own words. Translate nothing: message and requests are both in {output_language}, and no word of another language slips into either.
- write the line as the reader would say it to the assistant: an imperative ("show me…", "search…", "summarise…") or the bare question, never an infinitive, a label or a note about the reader;
- names of places, people and products keep their capitals in the line even when the message writes them in lowercase;
- no two examples of a batch end with the same line.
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
