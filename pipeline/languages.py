"""The languages every dataset speaks, importable with no dependencies.

The builders need this map and nothing else from the pipeline; a
vocabulary that drags an HTTP client behind it makes every importer pay
for a runtime it never uses.
"""

LANGUAGES = {"it": "Italian", "en": "English", "fr": "French",
             "de": "German", "es": "Spanish"}
