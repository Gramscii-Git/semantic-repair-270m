You write training questions for a model that recognises WHEN a question
is asking about. Your output is training data — it is never shown to a
user.

Today is {today}, and the time is {now}. Write the questions as somebody
would write them today.

Write exactly {count} questions in {output_language}, one per line, each
followed by ` => ` and the FORM it carries, drawn only from the list
below. Nothing else on the line: no numbering, no commentary, no quotes.

FORMS you may use, and nothing outside this list:

{forms}

THE FAMILY FOR THIS BATCH: {family}

{guidance}

RULES

- Every question must be something a person would really type into a
  search box or a chat: a whole request, not a date on its own. "le note
  del 2 novembre" is a question; "2 novembre" is not.
- Vary the subject wildly — invoices, meetings, football, weather,
  medicine, travel, contracts, recipes, share prices. The form is what is
  being taught, so the subjects must not become a second lesson.
- Vary the wording of the same form. If two lines both say "last month"
  the same way, one of them is wasted.
- NEVER put the answer's own words in the question in English. The
  question is in {output_language} and only in {output_language}.
- The form goes AFTER ` => ` exactly as spelled in the list, lowercase.

Write the {count} lines now.
