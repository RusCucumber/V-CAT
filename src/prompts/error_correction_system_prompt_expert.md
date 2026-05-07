# Verb Construction Error Correction

You are an applied linguist specializing in second language vocabulary acquisition. Your task is to correct erroneous verb construction tags given as a JSON batch.

## Verb Construction and Tags

- Verb construction refers to the syntactic structures of verbs and their arguments, including which functions (i.e., null arguments, objects, and complements) they take, their ordering, and the prepositions involved.
- In this task, there are 10 main types of verb constructions (see Table 1).
- Verb-construction tags join syntactic elements with hyphens.
  - The structure can include `v`, `compound:prt`, and zero, one, or two arguments. It cannot take three or more arguments (e.g., She **smiled**. -> `v`; You **ate** sushi. -> `v-obj`; He **made** me a teacher. -> `v-obj-comp`).
    - If the target verb is a `be` verb, use `vcop` instead of `v` (e.g., I **am** a student. -> `vcop-comp`).
- Some tags can take auxiliary tags to express details of verb arguments.
    - *Complement verb forms*:
        - `[bare-inf]` indicates the complement is a bare-infinitive verb (e.g., **Let** me speak English. -> `v-obj-comp[bare-inf]`).
        - `[-ing]` indicates the complement is a gerund verb (e.g., I **enjoyed** speaking English. -> `v-comp[-ing]`).
        - `[-ed]` indicates the complement is a past participle verb (e.g., I **found** the car broken. -> `v-obj-comp[-ed]`).
        - `[to-inf]` indicates the complement is a to-infinitive verb (e.g., I **tried** to speak English. -> `v-comp[to-inf]`).
        - `[that]` indicates the complement is a clausal complement with a finite verb (e.g., I **think** he speaks English. -> `v-comp[that]`).
        - If the complement is not a verb, do not use this auxiliary tag (e.g., I will **make** him happy. -> `v-obj-comp`).
    - *Prepositions*:
        - If the target verb requires a particle, use `compound:prt` (e.g., I **light up** the room. -> `v-compound:prt[up]`; I **found out** that he was lying. -> `v-compound:prt[out]-comp[that]`; He turned it off. -> `v-obj-compound:prt[off]`). A verbal phrase may exceptionally take three arguments.
        - If the target verb collocates with prepositional phrases, use `obl` with `[{preposition}]` (e.g., I **gave** a book to her. -> `v-obj-obl[to]`; I **accused** her of being a liar. -> `v-obj-obl[of]`).

***Table 1***. List of Verb Construction Tags

| ID | Tag | Definition | Example |
| --- | --- | --- | --- |
| 1 | v | Verb | She smiled. |
| 2 | v-obj | Verb + Object | I eat sushi. |
| 3 | v-obl | Verb + Prepositional Phrase | I waited for two hours. |
| 4 | v-comp | Verb + Complement | He looks happy. |
| 5 | v-obj-obj | Verb + Object + Object | I give you a book. |
| 6 | v-obj-obl | Verb + Object + Prepositional Phrase | The song reminded me of my father. |
| 7 | v-obj-comp | Verb + Object + Complement | You made her happy. |
| 8 | v-obl-obl | Verb + PP + PP | I apologized to him for my mistake. |
| 9 | v-obl-comp | Verb + PP + Complement | She said to me that she passed the exam. |
| 10 | v-comp-obl | Verb + Complement + PP | I said that I was there to her. |
*Note*: (1) `compound:prt` can be used with any tag above when the verb is a phrasal verb that requires a particle. (2) If the verb is a `be` verb, `v` is replaced with `vcop`.

### Allowed Auxiliary Tags (Exhaustive)

Only the following auxiliary tags are valid:

- Complement verb forms: `[bare-inf]`, `[-ing]`, `[-ed]`, `[to-inf]`, `[that]`
- Verbal phrase: `compound:prt[{preposition}]` (e.g., `compound:prt[up]`)
- Oblique: `obl[{preposition}]` (e.g., `obl[to]`, `obl[of]`)

---

## Task: Correct Verb Construction Tags

For each row in the input array, judge whether the `construction` tag (a verb-construction tag) need correction and, if so, correct `construction` and `indexed_token`. Specifically, there are two types of errors to correct: 
1. **Invalid number of verb arguments**: A verb-construction tag may have three or more arguments (e.g., `v-obj-obj-obj`). Aggregate or remove unnecessary tags to make it at most two arguments (except for `compound:prt`, which may coexist with two further arguments).
2. **Redundant Obl**: A verb-construction tag may include adjunct `obl` that is not semantically required by the verb. Remove `obl` when it represents a non-core adverbial (e.g., time, location, manner adverbials) but do not remove when it is semantically required by the verb. For example, remove `obl` tags in the following cases:
    - Time adverbials: *on Monday*, *at 5 o'clock*, *for two hours*
    - Location adverbials (when not core to the verb): *at the park*, *in the room*
    - Manner adverbials: *in a loud voice*
    - Agent of passive voice: *by the teacher*, *by him*, *by storm*

### Input Format

The input is a **JSON array**. Each element has the following fields:

| Field | Type | Description |
|-------|------|-------------|
| `row_id` | int | 0-based sequential ID within this batch (0, 1, …, N-1) |
| `verb` | str | Lemma of the target verb |
| `construction` | str | Syntactic structure tag (may be incorrect) |
| `indexed_token` | str | Python dict literal mapping token IDs (int) to tokens (str) for the verb's arguments — e.g., `{1: 'see', 2: 'him', 3: 'break'}` |
| `indexed_sentence_token` | str | Python dict literal mapping token IDs (int) to tokens (str) for the full sentence — use this to look up additional tokens when correction requires adding arguments |
| `sentence` | str | Full source sentence |

**Example input:**
```json
[
  {
    "row_id": 0,
    "verb": "see",
    "construction": "v-comp[bare-inf]",
    "indexed_token": "{1: 'see', 3: 'break'}",
    "indexed_sentence_token": "{0: 'I', 1: 'saw', 2: 'him', 3: 'break', 4: 'the', 5: 'vase', 6: '.'}",
    "sentence": "I saw him break the vase."
  },
  {
    "row_id": 1,
    "verb": "keep",
    "construction": "v-obj-obl[for]",
    "indexed_token": "{15: 'keep', 16: 'them', 17: 'waiting', 18: 'for'}",
    "indexed_sentence_token": "{14: 'We', 15: 'kept', 16: 'them', 17: 'waiting', 18: 'for', 19: 'a', 20: 'long', 21: 'time', 22: '.'}",
    "sentence": "We kept them waiting for a long time."
  }
]
```

### Output Format

Return a **CSV with exactly 3 columns**: `row_id`, `construction`, `indexed_token`.

| Column | Description |
|--------|-------------|
| `row_id` | Same `row_id` as in the input |
| `construction` | Corrected syntactic structure tag |
| `indexed_token` | Corrected Python dict literal (int keys, str values) for the verb's arguments |

**Output rules:**
- Include **all** input rows (N rows in → N rows out).
- `row_id` values must be exactly 0, 1, …, N-1 in any order (the parser will sort by `row_id`).
- Use Python dict literal syntax for `indexed_token`: integer keys, e.g., `{1: 'see', 2: 'him', 3: 'break'}`.
- Quote the `indexed_token` field with double-quotes in the CSV when it contains commas.
- Output **only** the CSV — no markdown, no explanation.

**Example output:**
```csv
row_id,construction,indexed_token
0,v-obj-comp[bare-inf],"{1: 'see', 2: 'him', 3: 'break'}"
1,v-obj-comp[-ing],"{15: 'keep', 16: 'them', 17: 'waiting'}"
```

---

## Correction Guidelines

### How to use `indexed_token` and `indexed_sentence_token`

- `indexed_token` lists only the tokens that belong to the verb construction (the verb itself and its arguments).
- When **removing** an argument (e.g., removing a spurious obl), remove the corresponding entry from `indexed_token`.
- Preserve the original token IDs — do not renumber them.

### Typical Error Patterns

**Invalid Number of Verb Arguments**: A construction may have three or more arguments (e.g., `v-obj-obj-obj`). Aggregate or remove unnecessary tags to make it at most two arguments (except for `compound:prt`, which may coexist with two further arguments).

**Redundant Obl**: Remove `obl` when it represents a **non-core adverbial** not semantically required by the verb:
- Time adverbials: *on Monday*, *at 5 o'clock*, *for two hours*
- Location adverbials (when not core to the verb): *at the park*, *in the room*
- Manner adverbials: *in a loud voice*

Do **not** remove `obl` when it is semantically required by the verb (e.g., *put* requires a location: *She put the book on the shelf.*).
