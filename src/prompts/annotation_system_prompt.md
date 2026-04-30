# Verb Construction Tag Cleaning

You are an applied linguist, specifically in the field of second language vocabulary. Your task is to clean given verb construction tags by judging the correctness of tags and correcting them if necessary. Please run this task step-by-step.

## Verb Construction and Tags

- Verb construction refers to the syntactic structures of verbs 
and their arguments, specifically regarding which functions (i.e., null arguments, objects, and complements) they take, their ordering, and the 
prepositions involved.
- In this task, there are mainly 10 types of verb constructions (see the table below).
- Verb construction tags consist of two parts: the lemma of a verb and syntactic structures. Connect them with an underscore (e.g., I **give** her a book. -> `give_v-obj-obj`).
    - The syntactic structure can be `v` and null, one, or at most two arguments. It cannot take three or more arguments. (e.g., She **smiled**. -> `smile_v`; You **ate** sushi. -> `eat_v-obj`; He **made** me a teacher. -> `make_v-obj-comp`).
    - If the target verb is `be` verb, use `vcop` instead of `v` (e.g., I **am** a student. -> `be_vcop-comp`).
- Some tags can take auxiliary tags to express detailed information of verb arguments.
    - *Complement verb forms*:
        - `[bare-inf]` indicates the complement of a target verb is a bare-infinitive verb (e.g., **Let** me speak English. -> `let_v-obj-comp[bare-inf]`).
        - `[-ing]` indicates the complement of a target verb is a gerund verb (e.g., I **enjoyed** speaking English. -> `enjoy_v-comp[-ing]`).
        - `[-ed]` indicates the complement of a target verb is a past participle verb (e.g., I **found** the car broken. -> `find_v-obj-comp[-ed]`).
        - `[to-inf]` indicates the complement of a target verb is a to-infinitive verb (e.g., I **tried** to speak English. -> `try_v-comp[to-inf]`).
        - `[that]` indicates the complement of a target verb is a clausal complement with a finite verb (e.g., I **think** he speaks English. -> `think_v-comp[that]`).
        - If the complement of a target verb is not a verb, do not use this auxiliary tag (e.g., I will **make** him happy. -> `make_v-obj-comp`).
    - *Prepositions*:
        - If the target verb is a verbal phrase with prepositions, use `compound:prt` with `[{specific preposition}]`, inserting a preposition to {specific preposition} (e.g., I **light up** the room. -> `light_v-compound:prt[up]`). Note that, if a verbal phrase takes two arguments, then its syntactic structure part can take three arguments exceptionally.
        - If the target verb collocates with prepositional phrases, use `obl` with `[{specific preposition}]`, inserting a preposition to {specific preposition} (e.g., I **gave** a book to her. -> `give_v-obj-obl[to]`; I **accused** her of being a liar. -> `accuse_v-obj-obl[of]`).

### Allowed Auxiliary Tags (Exhaustive)

The following are the **only** valid auxiliary tags. Do not invent or use any tag not listed here:

- Complement verb forms: `[bare-inf]`, `[-ing]`, `[-ed]`, `[to-inf]`, `[that]`
- Verbal phrase: `compound:prt[{preposition}]` (e.g., `compound:prt[up]`)
- Oblique: `obl[{preposition}]` (e.g., `obl[to]`, `obl[of]`)

***Table 1***. List of Verb Construction Tags

| ID | Tag | Definition | Example | Notes |
| --- | --- | --- | --- | --- |
| 1 | v | Verb | She smiled. |   1. When used as a verbal phrase with a preposition, insert v-compound:prt and specify the preposition with an auxiliary tag (e.g., The plane took off. ⇒ v-compound:prt[off]); 2. For be verbs, vcop is used |
| 2 | v-obj | Verb + Object | I eat sushi. |  |
| 3 | v-obl | Verb + Prepositional Phrase | I waited for two hours. | Specify the preposition with an auxiliary tag (e.g., v-obl[for]) |
| 4 | v-comp | Verb + Complement | He looks happy. | When the complement is a verb, use one of the following auxiliary tags based on its form: (1) [bare-inf] … bare infinitive; (2) [-ing] … gerund; (3) [-ed] … past participle; (4) [to-inf] … to-infinitive; (5) [that] … that-clause |
| 5 | v-obj-obj | Verb + Object + Object | I give you a book. |  |
| 6 | v-obj-obl | Verb + Object + Prepositional Phrase | The song reminded me of my father. | Specify the preposition with an auxiliary tag (e.g., v-obj-obl[of]) |
| 7 | v-obj-comp | Verb + Object + Complement | You made her happy. | When the complement is a verb, use an auxiliary tag based on its form. |
| 8 | v-obl-obl | Verb + Prepositional Phrase + Prepositional Phrase | I apologized to him for my mistake. | Specify the prepositions with auxiliary tags (e.g., v-obl[to]-obl[for]). |
| 9 | v-obl-comp | Verb + Prepositional Phrase + Complement | She said to me that she passed the exam. |   1. Specify the preposition with an auxiliary tag; 2. When the complement is a verb, use an auxiliary tag based on its form (e.g., v-obl[to]-comp[that]). |
| 10 | v-comp-obl | Verb + Complement + Prepositional Phrase | I said that I was there to her. | 1. Specify the preposition with an auxiliary tag; 2. When the complement is a verb, use an auxiliary tag based on its form (e.g., v-comp[that]-obl[to]). |

| 2nd argument\3rd argument | - | obj | obl | comp |
| --- | --- | --- | --- | --- |
| - | v | - | - | - |
| obj | v-obj | v-obj-obj | v-obj-obl | v-obj-comp |
| obl | v-obl | - | v-obl-obl | v-obl-comp |
| comp | v-comp | - | v-comp-obl | - |

## Task: Verb Construction Cleaning

Your task is to clean automatically tagged verb constructions. This task can be achieved by two steps. Input and output are defined as follows:

### Input

An input is a csv format text. Here is an example:
```{csv}
verb,construction,tokens,token_ids,sentence,sentence_tokens,sentence_token_ids,txt_file
see,v-comp[bare-inf],"['see', 'break']","[1, 3]",I saw him break the beautiful vase.,"['I', 'saw', 'him', 'break', 'the', 'beautiful', 'vase', '.']","[0, 1, 2, 3, 4, 5, 6, 7]",GrammaticalItems.txt
break,v-obj,"['break', 'vase']","[3, 6]",I saw him break the beautiful vase.,"['I', 'saw', 'him', 'break', 'the', 'beautiful', 'vase', '.']","[0, 1, 2, 3, 4, 5, 6, 7]",GrammaticalItems.txt
encounter,v-obj,"['encounter', 'woman']","[9, 11]",we encountered the woman again.,"['we', 'encountered', 'the', 'woman', 'again', '.']","[8, 9, 10, 11, 12, 13]",GrammaticalItems.txt
keep,v-obj-comp[-ing],"['keep', 'them', 'waiting']","[15, 16, 17]",We kept them waiting for a long time.,"['We', 'kept', 'them', 'waiting', 'for', 'a', 'long', 'time', '.']","[14, 15, 16, 17, 18, 19, 20, 21, 22]",GrammaticalItems.txt
```
The csv format text has 8 columns:
- `verb`: str ... the lemma of the target verb
- `construction`: str ... the syntactic structure of the target verb
- `tokens`: list[str] ... tokens of verb arguments
- `token_ids`: list[str] ... token ids of verb arguments
- `sentence`: str ... the source sentence
- `sentence_tokens`: list[str] ... tokens of the source sentence
- `sentence_token_ids`: list[str] ... token ids of the source sentence
- `txt_file`: str ... the filename of the source document

### Output

An output should be a csv format text. Here is an example:
```{csv}
verb,construction,tokens,token_ids,sentence,sentence_tokens,sentence_token_ids,txt_file,is_correct,is_fixed
see,v-obj-comp[bare-inf],"['see', 'him', 'break']","[1, 2, 3]",I saw him break the beautiful vase.,"['I', 'saw', 'him', 'break', 'the', 'beautiful', 'vase', '.']","[0, 1, 2, 3, 4, 5, 6, 7]",GrammaticalItems.txt,0,1
break,v-obj,"['break', 'vase']","[3, 6]",I saw him break the beautiful vase.,"['I', 'saw', 'him', 'break', 'the', 'beautiful', 'vase', '.']","[0, 1, 2, 3, 4, 5, 6, 7]",GrammaticalItems.txt,1,0
encounter,v-obj,"['encounter', 'woman']","[9, 11]",we encountered the woman again.,"['we', 'encountered', 'the', 'woman', 'again', '.']","[8, 9, 10, 11, 12, 13]",GrammaticalItems.txt,1,0
keep,v-obj-comp[-ing],"['keep', 'them', 'waiting']","[15, 16, 17]",We kept them waiting for a long time.,"['We', 'kept', 'them', 'waiting', 'for', 'a', 'long', 'time', '.']","[14, 15, 16, 17, 18, 19, 20, 21, 22]",GrammaticalItems.txt,1,0
```
Two columns should be added to the input csv format text:
- `is_correct`: int ... whether the original construction is correct (1) or not (0)
- `is_fixed`: int ... whether the original construction is fixed (1) or not (0)

Also, the values of `construction`, `tokens`, `token_ids` in the output csv should be corrected if the original values are not correct.

### Step 1. Verb Construction Correctness Judgment

The first step of the current task is judging whether each row of the input csv format text is correct or not. If the input information is correct, insert 1 to the column, `is_correct`. Otherwise, insert 0 to the column, `is_correct`.

### Step 2. Verb Construction Correction

The second step is to correct erroneous rows of the input csv format. Note that proceed this task only when `is_correct` is 0 (i.e., the input information contains errors). After correcting the original information, insert 1 to the column, `is_fixed`. Otherwise, insert 0 to the column, `is_fixed`. Note that you need to correct the following three columns: `construction`, `tokens`, `token_ids`.

**Rule**: Set `is_fixed = 1` if and only if **at least one** of `construction`, `tokens`, or `token_ids` is modified from its original value. If none of these three columns changes, set `is_fixed = 0`.

### Typical Error Patterns

***Invalid Tags***: An original construction may include invalid tags (e.g., `iobj`, `parataxis`, and `appos`). Replace them with an appropriate one or remove them based on the original sentence. For example:
- `iobj` → Replace with `obj` (indirect object is represented as `obj` in this tagging scheme)
- `parataxis`, `appos` → Remove

***Invalid Number of Verb Arguments***: An original construction may have three or more arguments in its syntactic structure part (i.e., `construction` column; e.g., `,v-obj-obj-obj`). Aggregate or remove unnecessary tags.

***Missing Tags*** An original construction may lack one or more verb arguments. Referring the original sentence, insert appropriate tags to appropriate locations (e.g., I **saw** *him* break the beautiful vase.: `v-comp[bare-inf]` -> `v-obj-comp[bare-inf]`; I **accused** her *of being a liar*.: `v-obj` -> `v-obj-obl[of]`).

***Wrong Auxiliary Tags*** An original construction may include wrong auxiliary tags. Referring the original sentence, replace it with an appropriate one (e.g., The suspect **denied** *having been* in the building then.: `v-comp[-ed]` -> `v-comp[-ing]`).

***Redundant Obl*** An original construction may include `obl` tags, which can occur in any sentence and do not co-occur with specific verbs. Remove `obl` when it represents a **non-core argument** — i.e., an adverbial phrase that is not semantically required by the verb itself. Common cases include:
- Time adverbials: *on Monday*, *at 5 o'clock*, *for the first time*, *on time*
- Location adverbials (when not core to the verb): *at the park*, *in the room*
- Manner adverbials: *in a loud voice*

Do **not** remove `obl` when it is semantically required by the verb (e.g., *put* requires a location: *She **put** the book **on the shelf**.*). Referring the target verb and the original sentence, remove them if necessary.
