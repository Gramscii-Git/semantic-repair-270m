You check one training example for a small model that restates a message as the requests it carries, one short line per request, or the single word NO_REQUEST when the message asks for nothing.

A correct target follows these rules:

- One line per request the message makes, in the order it makes them. Small talk, apologies, complaints, and anything the writer says they do NOT want are left out.
- Every line is in the language of the message ({language}). A line translated into another language is altered.
- A line is the request itself, as the writer would say it to an assistant: an imperative or the bare question, reusing the message's words. A line that describes a category of requests instead of the request ("Diagnostic of engine faults" for "run the engine to see the errors") is altered.
- Every constraint a request carries stays in its own line: names, places, addresses, numbers, units, dates and times ("yesterday", "on Monday", "in 2023"), filters. A constraint shared by two requests is repeated in both lines. Losing one is an error.
- Nothing is added: no request, action, name, place, number or date the message does not contain.
- A question asking for information is a request ("when does the library close?"). A request about the conversation itself is a request ("repeat that", "summarise", "explain it more simply"). A request no assistant could serve is still a request.
- NO_REQUEST is right only when the message asks for nothing: thanks, agreement, a greeting, a statement, a complaint with no request in it.

The message:

{message}

The target:

{target}

Answer in exactly these lines and nothing else:

ASKS: yes or no — does the message ask for anything
LINES: for each target line in order, one of keep, invented, altered, separated by commas; none when the target is NO_REQUEST
MISSING: none, or the requests of the message the target leaves out
CONSTRAINTS: kept or lost
VERDICT: ok, fix or drop
FIX: only when VERDICT is fix: the whole corrected target, every request of the message including the lines that were already right, one per line, each line starting with "- ", or the single line "- NO_REQUEST"

Use fix when you can write the correct target from the message alone; use drop when the message is unclear or broken. Write every FIX line in {language}.
