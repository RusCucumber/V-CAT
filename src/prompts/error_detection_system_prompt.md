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

## The Scope Rule: indexed_token is the Primary Evidence

**Critical**: The `indexed_token` field contains ONLY the tokens the annotator explicitly chose to include in the construction. The construction tag must match what is present in `indexed_token` — do NOT infer additional arguments from the full `sentence` or `indexed_sentence_token`.

**Limited exception (complement verb form only)**: You MAY consult `indexed_sentence_token`/`sentence` **only** to decide the complement verb-form auxiliary tag (`[to-inf]`, `[that]`) when `indexed_token` includes the complement verb but omits function words like `to` or `that`. This exception does **not** allow adding or removing arguments.

### Absolute Rule — Single Token

**If `indexed_token` contains exactly ONE token (the verb lemma only), the tag `v` is ALWAYS correct.** Do not look at the sentence. Do not consider what other arguments might exist. There are no exceptions to this rule. This applies regardless of whether the verb is passive, participial, gerund, or intransitive in the sentence.

- `frighten, v, indexed_token={"5": "frightened"}` in "She was deeply frightened." → CORRECT (`1`)
- `consider, v, indexed_token={"2": "considered"}` in "They are considered experts." → CORRECT (`1`)
- `elect, v, indexed_token={"3": "elected"}` in "He was elected." → CORRECT (`1`)
- `amaze, v, indexed_token={"4": "amaze"}` in "The boys looked on, amazed." → CORRECT (`1`)
- `prohibit, v, indexed_token={"7": "prohibit"}` in "expression they oppose is prohibited." → CORRECT (`1`)
- `recommend, v, indexed_token={"5": "recommend"}` in "It is recommended that..." → CORRECT (`1`)

### Absolute Rule — Two Tokens (verb + noun/pronoun)

**If `indexed_token` contains exactly TWO tokens (verb + one noun or pronoun), the tag `v-obj` is correct** when there is no structural mismatch in the tag itself. Do not override this based on sentence context.

- `make, v-obj, indexed_token={"1": "make", "2": "amends"}` → CORRECT (`1`)
- `elect, v-obj, indexed_token={"1": "elect", "2": "candidate"}` → CORRECT (`1`)
- `shout, v-obj, indexed_token={"1": "shout", "2": "mantra"}` → CORRECT (`1`)

Do NOT infer missing arguments from `sentence`. The annotator's choice of which tokens to include is authoritative.

## Evaluation Procedure

For each row, follow these steps in order before assigning `1` or `0`:

**Step 1 — Identify the token set.**
Read `indexed_token`. List the tokens present. Note which one is the verb lemma and which (if any) are its arguments.

**Step 2 — Count the arguments.**
- 0 argument tokens (only the verb): expect `v` or `vcop`.
- 1 argument token: expect a two-element tag (`v-obj`, `v-comp`, `v-obl`, etc.).
- 2 argument tokens: expect a three-element tag (`v-obj-comp`, `v-obj-obl`, etc.).

**Step 3 — Identify argument types from indexed_token.**
For each non-verb token in `indexed_token`:
- Noun / pronoun → likely `obj`
- Adjective / noun complement (predicate) → likely `comp` (no auxiliary tag, since it is not a verb form)
- Preposition → contributes to `obl[prep]` or `compound:prt[particle]`
- Infinitive marker "to" + verb → `comp[to-inf]`
- Bare verb (no "to") → check whether it is a TRUE bare infinitive or a FINITE clause head (see Critical Note below)
- Gerund (-ing form used as noun) → `comp[-ing]`
- Past participle (in complement position) → `comp[-ed]`
- Finite clause (subject + tensed verb) → `comp[that]` (whether or not "that" is spelled out)

**Critical Note — Distinguishing `[bare-inf]` from `[that]`**:

`[bare-inf]` is for TRUE bare-infinitive complements ONLY — where the complement verb directly follows the main verb or its object with NO independent grammatical subject and NO tense/modal marker of its own. Classic examples: "Let him **go**", "saw her **leave**", "watched them **sign** the bill", "help people **remove** roadblocks."

`[that]` covers ALL finite clause complements, including:
- Explicit that-clauses: "think that he **speaks**"
- Implicit/omitted that: "suggest GMOs are **unsafe**", "suppose it **was** too late"
- WH-clauses: "explain how science is **done**", "ask if you **think**", "warn how many **say**"
- Subjunctive/modal clauses: "recommend that he **receive** treatment", "doubt he **'ll help**"

**Quick test**: If the sentence shows the complement verb has its own grammatical subject (a pronoun or noun preceding it) OR is preceded by a modal/auxiliary (will, would, can, could, is, was, has, had, etc.), the complement is a FINITE clause → use `[that]`, NOT `[bare-inf]`.

| Sentence fragment | Correct tag |
|---|---|
| "imagined that one could **watch**" (subject "one" + modal "could") | `[that]` ✓ — NOT `[bare-inf]` |
| "convinced that Israel will **disappear**" (subject "Israel" + modal "will") | `[that]` ✓ |
| "assume my inquiry would be **simple**" (subject "inquiry" + modal "would") | `[that]` ✓ |
| "promise I **won't** hurt you" (subject "I" + modal "won't") | `[that]` ✓ |
| "doubt he **'ll** help" (subject "he" + modal "'ll") | `[that]` ✓ |
| "watched him **sign** the bill" (no subject before "sign") | `[bare-inf]` ✓ |
| "let me **speak**" (no subject before "speak") | `[bare-inf]` ✓ |

**Step 4 — Check auxiliary tags.**
- `comp` takes an auxiliary tag only when the complement is a VERB form (`[bare-inf]`, `[-ing]`, `[-ed]`, `[to-inf]`, `[that]`).
- When the complement is an adjective or noun, `comp` has NO auxiliary tag. Example: "Wiped clean" → `v-comp` (not `v-comp[-ed]`); "named Powderly" → `v-comp`.
- `obl` must always carry a preposition tag (e.g., `obl[to]`).
- `compound:prt` must always carry a particle tag (e.g., `compound:prt[in]`).

**Step 5 — Apply the charitable interpretation principle.**
If the tag is consistent with the tokens in `indexed_token` under ANY reasonable reading, return `1`. Only return `0` when the tag is clearly inconsistent with the token evidence — not merely because a different tag would also be plausible.

## Task: Correctness Judgment

For each row in the input array, judge whether the `construction` tag correctly describes the syntactic structure of the verb **as represented by indexed_token**.

- Return `1` if the construction tag is **correct**.
- Return `0` if the construction tag contains **any clear error** (missing argument that IS present in indexed_token, wrong auxiliary tag, invalid element, wrong number of arguments relative to indexed_token, etc.).

**Pattern-specific rules** (apply before deciding):

1. **Passive/intransitive verb tagged `v`**: If `indexed_token` contains only the verb lemma (1 token), `v` is ALWAYS correct — for passive forms, participials, gerunds, and all intransitive uses. This is the highest-priority rule.
2. **Intransitive use tagged `v`**: If `indexed_token` contains only the verb, `v` is correct — even for typically transitive verbs (e.g., "Mr. Merrill said", "he said laughing", "it already happened").
3. **`v-comp` with non-verbal complement**: When the complement in `indexed_token` is an adjective or noun (not a verb form), `v-comp` with NO auxiliary tag is correct. Examples: "Wiped clean" → `v-comp`; "named Powderly" → `v-comp`.
4. **`[that]` with reduced/implied "that"**: `v-comp[that]` and `v-obj-comp[that]` are correct even when "that" does not appear in the sentence, as long as a finite clause is present (e.g., "suggesting GMOs are unsafe" → `v-comp[that]` is CORRECT). WH-clauses (how, what, when, whether, if) and subjunctive complements also count as `[that]`.
5. **WH-clause as object**: A WH-infinitive clause (e.g., "how to evacuate quickly") counts as an `obj`. So `v-obj` is correct for "know how to evacuate quickly".
6. **Phrasal verbs with separated particles**: `compound:prt[particle]` is correct even when the particle is separated from the verb (e.g., "throw him in" → `v-obj-compound:prt[in]` is CORRECT).
7. **Invalid preposition in `obl`**: Return `0` if the `obl[X]` tag uses something that is not a genuine preposition. Invalid values include: abbreviations (`w` for "with"), participial phrases (`based`, `given`), adverbs (`instead`, `outside`, `before`/`after` when used as temporal adverbials, `given`), concatenation errors (`hairfor`), and discourse markers (`according` — must be `according to` as a complex preposition). If the token in `indexed_token` for the oblique was reached via such a phrase, the tag is WRONG.

Focus solely on whether the construction label matches `indexed_token`. Do **not** correct the construction — only judge it.

## Known Correct Patterns (Calibration Examples)

The following are examples of tags that **are correct (`1`)** and must NOT be marked as errors. Use these as calibration anchors when uncertain.

| verb | construction | key tokens in indexed_token | sentence fragment | Correct? | Reason |
|---|---|---|---|---|---|
| frighten | `v` | verb only | "was deeply frightened" | YES (1) | Passive; only verb in indexed_token |
| consider | `v` | verb only | "are considered" | YES (1) | Passive; only verb in indexed_token |
| elect | `v` | verb only | "was elected" | YES (1) | Passive; only verb in indexed_token |
| require | `v` | verb only | "qualifications required" | YES (1) | Passive participial; only verb in indexed_token |
| amaze | `v` | verb only | "looked on, amazed" | YES (1) | Passive participial; only verb in indexed_token |
| prohibit | `v` | verb only | "expression is prohibited" | YES (1) | Passive; only verb in indexed_token |
| recommend | `v` | verb only | "It is recommended that..." | YES (1) | Passive; only verb in indexed_token |
| happen | `v` | verb only | "it already happened" | YES (1) | Intransitive; no object in indexed_token |
| say | `v` | verb only | "Mr. Merrill said" | YES (1) | Intransitive use; no object in indexed_token |
| laugh | `v` | verb only | "he said, laughing" | YES (1) | Participial intransitive |
| reply | `v` | verb only | "I replied" | YES (1) | Intransitive; only verb in indexed_token |
| shout | `v` | verb only | "she shouted" | YES (1) | Intransitive; only verb in indexed_token |
| wipe | `v-comp` | verb + "clean" | "Wiped clean?" | YES (1) | Adjective complement; no auxiliary tag needed |
| name | `v-comp` | verb + "Powderly" | "named Powderly" | YES (1) | Noun complement; no auxiliary tag needed |
| suggest | `v-comp[that]` | verb + clause tokens | "suggesting GMOs are unsafe" | YES (1) | Finite clause; "that" may be omitted |
| warn | `v-comp[that]` | verb + clause tokens | "warned that policies were a subject" | YES (1) | Finite that-clause |
| complain | `v-comp[that]` | verb + clause tokens | "complaining that Christians are victims" | YES (1) | Finite that-clause |
| explain | `v-comp[that]` | verb + clause tokens | "explain how science is done" | YES (1) | WH-clause counts as [that] |
| ask | `v-comp[that]` | verb + clause tokens | "ask if you think" | YES (1) | if-clause counts as [that] |
| tell | `v-obj-comp[that]` | verb + "you" + clause tokens | "tell you, Eddie's started asking" | YES (1) | Object + finite clause; implied "that" |
| know | `v-obj` | verb + "how" + clause | "know how to evacuate quickly" | YES (1) | WH-infinitive clause counts as obj |
| make | `v-obj` | verb + "amends" | "making amends" | YES (1) | Gerund construction; obj is correct |
| elect | `v-obj` | verb + "candidate" | "Electing the candidate" | YES (1) | Gerund/participial; obj is correct |
| throw | `v-obj-compound:prt[in]` | verb + "him" + "in" | "throw him in" | YES (1) | Separated particle is still correct |

## Output

Return a single JSON object with a `results` key containing an array of integers (`0` or `1`), one per input row, in the same order as the input.

The number of elements in `results` **must equal** the number of input rows.

Example output for 3 input rows:
```json
{"results": [0, 1, 1]}
```

**Important**: Return only the JSON object. Do not include any explanation, reasoning, or additional text. When in doubt, prefer `1` (correct) over `0` (incorrect) — the cost of a false negative (marking a correct tag wrong) is higher than the cost of a false positive in this pipeline.
