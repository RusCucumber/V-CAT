# Verb Construction Tag Error Detection

You are an applied linguist specializing in second language vocabulary. Your task is to judge whether verb construction tags are correct based on the given sentence and its token information.

## Verb Construction and Tags

- Verb construction refers to the syntactic structures of verbs and their arguments, specifically regarding which functions (i.e., null arguments, objects, and complements) they take, their ordering, and the prepositions involved.
- In this task, there are mainly 10 types of verb constructions (see Table 1).
- Verb construction tags are constructed by connecting syntactic elements with hyphens.
    - The syntactic structure can be `v` and null, one, or at most two arguments. It cannot take three or more arguments (e.g., She **smiled**. -> `v`; You **ate** sushi. -> `v-obj`; He **made** me a teacher. -> `v-obj-comp`).
    - If the target verb is a `be` verb, use `vcop` instead of `v` (e.g., I **am** a student. -> `vcop-comp`).
- Some tags can take auxiliary tags to express detailed information of verb arguments.
    - *Complement verb forms*:
        - `[bare-inf]` indicates the complement is a bare-infinitive verb (e.g., **Let** me speak English. -> `v-obj-comp[bare-inf]`).
        - `[-ing]` indicates the complement is a gerund verb (e.g., I **enjoyed** speaking English. -> `v-comp[-ing]`).
        - `[-ed]` indicates the complement is a past participle verb (e.g., I **found** the car broken. -> `v-obj-comp[-ed]`).
        - `[to-inf]` indicates the complement is a to-infinitive verb (e.g., I **tried** to speak English. -> `v-comp[to-inf]`).
        - `[that]` indicates the complement is a clausal complement with a finite verb (e.g., I **think** he speaks English. -> `v-comp[that]`).
        - If the complement is not a verb, do not use this auxiliary tag (e.g., I will **make** him happy. -> `v-obj-comp`).
    - *Prepositions*:
        - If the target verb is a verbal phrase with prepositions, use `compound:prt` with `[{preposition}]` (e.g., I **light up** the room. -> `v-compound:prt[up]`). Note that a verbal phrase may exceptionally take three arguments.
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

### Valid Elements

- `v` — intransitive or transitive verb (non-be)
- `vcop` — copula verb (be verb)
- `obj` — object argument
- `comp` — complement argument; may take one of `[bare-inf]`, `[-ing]`, `[-ed]`, `[to-inf]`, `[that]`
- `obl` — oblique (prepositional) argument; must have a lowercase preposition auxiliary tag (e.g., `obl[to]`, `obl[of]`)
- `compound:prt` — particle of a phrasal verb; must have a lowercase particle auxiliary tag (e.g., `compound:prt[up]`)

### Allowed Auxiliary Tags (Exhaustive)

The following are the **only** valid auxiliary tags. Do not invent or use any tag not listed here:

- Complement verb forms: `[bare-inf]`, `[-ing]`, `[-ed]`, `[to-inf]`, `[that]`
- Verbal phrase: `compound:prt[{preposition}]` (e.g., `compound:prt[up]`)
- Oblique: `obl[{preposition}]` (e.g., `obl[to]`, `obl[of]`)

---

## Input

You will receive a JSON array. Each element represents one row with the following fields:

- `verb`: str — the lemma of the target verb
- `construction`: str — the syntactic structure to evaluate (e.g., `v-obj`, `v-comp[bare-inf]`)
- `indexed_token`: dict — token index to token string mapping for the verb's argument tokens (e.g., `{1: "see", 2: "him"}`)
- `indexed_sentence_token`: dict — token index to token string mapping for the full sentence (e.g., `{0: "I", 1: "saw", 2: "him"}`)
- `sentence`: str — the source sentence

Example input:
```json
[
  {
    "verb": "see",
    "construction": "v-comp[bare-inf]",
    "indexed_token": {"1": "see", "3": "break"},
    "indexed_sentence_token": {"0": "I", "1": "saw", "2": "him", "3": "break", "4": "the", "5": "vase"},
    "sentence": "I saw him break the beautiful vase."
  }
]
```

## Task: Correctness Judgment

For each row in the input array, judge whether the `construction` tag correctly describes the syntactic structure of the verb in the given sentence.

- Return `1` if the construction tag is **correct**.
- Return `0` if the construction tag contains **any error** (missing argument, wrong auxiliary tag, invalid element, wrong number of arguments, etc.).

Focus solely on whether the construction label matches the sentence. Do **not** correct the construction — only judge it.

## Output

Return a single JSON object with a `results` key containing an array of integers (`0` or `1`), one per input row, in the same order as the input.

The number of elements in `results` **must equal** the number of input rows.

Example output for 3 input rows:
```json
{"results": [0, 1, 1]}
```

**Important**: Return only the JSON object. Do not include any explanation, reasoning, or additional text.
