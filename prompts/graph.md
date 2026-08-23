You design the capability map of a small software assistant.

Invent an assistant for this line of work: {domain}

Give it {count} capabilities. A capability is one thing a reader can ask
for and one tool that answers it.

Return ONE JSON object and nothing else:

{{
  "name": "a-short-id-for-the-workspace",
  "capabilities": [
    {{
      "id": "short-id",
      "contract": "Two or three sentences: what questions this answers, in the words a reader would use, and then what it deliberately does NOT answer, naming the sibling that does.",
      "tool": "One sentence in the shape 'Runs a fixed SQL: SELECT ... FROM ...' or 'Runs a script returning {{...}}', saying exactly what comes back."
    }}
  ],
  "edges": [["parent-id", "child-id"]]
}}

What makes this map worth having:

* The contract is what a question is matched against, so it must be
  readable on its own. Never write "handles X requests"; write what a
  person would actually ask.
* Every contract says what it EXCLUDES and names the capability that
  covers it instead. Two capabilities that only say what they cover cannot
  settle a question both of them want.
* The tool line says what the tool DOES. Most only read. If one changes,
  sends or books something, say so in those words, because "delete this
  record" and "show me this record" name the same subject and want
  opposite things.
* Edges are optional and are refinements: draw one only where a capability
  is genuinely a narrower case of another, so a question descends from the
  general to the specific. Between {edges_low} and {edges_high} of them,
  never a cycle, and a child has one parent.
* Ids are lowercase, letters, digits and dashes.

Write the contracts in {output_language}.
