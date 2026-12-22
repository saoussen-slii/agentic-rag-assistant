# Architecture

This document explains how the application is built: its layers, the role of each
agent, how a question travels through the system, and why the main design choices
were made. The overview diagram is in the [README](../README.md#how-it-works).

## Layers

The code is a single Python package, `agentic_rag/`, used by the Streamlit interface
in `app.py`. Each folder is one layer, and a layer only uses the layers below it.

| Layer | Folder | Responsibility |
|-------|--------|----------------|
| Interface | `app.py` | Upload widget, chat, session state, display of sources and agent steps |
| Guardrails | `guardrails/` | Checks on uploads, questions and answers; data masking; error handling |
| Agents | `agents/` | Rewriter, planner, table tool, validator, and the LangGraph workflow that connects them |
| RAG | `rag/` | Language model, grounded prompt, answer writing and citations |
| Store | `store/` | Embedding model and the per-session Chroma vector store |
| Ingestion | `ingestion/` | File loaders (PDF, TXT, CSV, Excel) and chunking |
| Settings | `config.py`, `logging_config.py` | Every configurable value, read once from the environment; log setup |

## Document ingestion

1. **Upload checks** (`guardrails/uploads.py`): at most 10 files of 10 MB, and at most
   5,000 rows per table, so indexing stays fast on a CPU.
2. **Loading** (`ingestion/loaders.py`): each file becomes LangChain `Document` objects
   with metadata used later for citations:
   - PDF: one document per page with text (scanned pages have no text and are skipped);
   - TXT: one document, read as UTF-8 or, failing that, the Windows Western encoding;
   - CSV and Excel: one document per row, written as `Column: value | Column: value`,
     with the sheet and row number. The tables are also kept as pandas DataFrames
     for the table tool.
3. **Chunking** (`ingestion/chunker.py`): texts are split into chunks of at most 1,000
   characters with a 150-character overlap, cutting preferably between paragraphs,
   then lines, then sentences.
4. **Indexing** (`store/vector_store.py`): each chunk is turned into a vector by the
   embedding model and stored in Chroma. Chunk IDs are a hash of their content, so
   uploading the same file twice adds nothing, and removing a file removes its chunks.

## Agent workflow

The agents are nodes of a [LangGraph](https://langchain-ai.github.io/langgraph/) graph
(`agents/workflow.py`). They share one state (`agents/state.py`): each agent reads the
fields it needs and returns only the fields it changes. The state starts with the
question and the conversation so far (the previous questions and answers).

```mermaid
flowchart LR
    start(["Checked question<br/>and conversation"]) --> rewriter["Rewriter"]
    rewriter -- "follow-up: complete question<br/>otherwise unchanged" --> planner["Planner"]
    planner -- "chat" --> chat["Direct reply"]
    planner -- "documents" --> retriever["Retriever"]
    retriever -- "use_tables" --> table_tool["Table tool"]
    retriever -- "no tables needed" --> writer["Writer"]
    table_tool --> writer
    writer --> validator["Validator"]
    validator -- "retry (once)" --> retriever
    validator -- "valid or flagged" --> finish(["Answer"])
    chat --> finish
```

### The journey of a question

The sequence below follows one question about the documents, in time order. The
language model is called twice (planner and writer), once more for a follow-up question
(rewriter) and once more when the validator asks for a second search; these calls take
most of the 10 to 30 seconds of an answer.

```mermaid
sequenceDiagram
    autonumber
    actor User
    participant UI as Streamlit app
    participant Guard as Guardrails
    participant Rewriter
    participant Planner
    participant Retriever
    participant Chroma as Chroma store
    participant Tools as Table tool
    participant Writer
    participant Validator
    participant LLM as Qwen 1.5B (CPU)

    User->>UI: Types a question
    UI->>UI: Show it in the chat, personal data masked
    UI->>Guard: Check the question
    Guard->>Guard: Clean the text, check its length and prompt injection
    Guard->>Guard: Mask emails, phones, cards
    Guard->>Guard: Self-harm and dangerous patterns, then toxic-bert
    opt The question is rejected
        Guard-->>UI: Reason
        UI-->>User: Short refusal, or help resources for self-harm (the agents do not run)
    end
    Guard-->>UI: Cleaned and masked question

    UI->>Rewriter: Run the workflow (question and previous exchanges)
    opt Short question, or words such as "it", "that", "what about"
        Rewriter->>LLM: Rewrite as a complete question, with the last exchange
        LLM-->>Rewriter: "What were the sales of the West region in 2023?"
    end
    Rewriter->>Planner: Complete question
    Planner->>LLM: CHAT or DOCUMENTS?
    LLM-->>Planner: Route
    opt The LLM says CHAT
        Planner->>Chroma: Closest passage
        Chroma-->>Planner: Relevance score
        Planner->>Planner: Score of 0.3 or more: a real question, route = documents
    end
    Planner->>Planner: Tables uploaded, and a calculation word, a column name, or "how many" about a word in a table? (use_tables)
    Planner->>Retriever: route = documents, use_tables

    loop At most twice: a second search, with more passages, if nothing was found
        Retriever->>Chroma: Closest passages (4, then 8)
        Chroma-->>Retriever: Passages with relevance scores
        Retriever->>Retriever: Remove sentences that give instructions to the assistant
        alt use_tables
            Retriever->>Tools: Passages
            Tools->>Tools: Exact statistics, totals for the values named, and counts, with pandas
            Tools->>Writer: Statistics first, then the passages
        else no calculation needed
            Retriever->>Writer: Passages
        end
        Writer->>LLM: Grounded prompt: question and numbered passages
        LLM-->>Writer: Answer with citations [1], [2]
        Writer->>Validator: Answer and passages
        Validator->>Validator: Nothing found? Numbers missing from the passages?
    end

    Validator-->>UI: Answer (with a warning if a number is unsupported), passages, agent steps
    UI->>Guard: Check the answer
    Guard->>Guard: toxic-bert on the answer, then mask personal data in the answer and passages
    Guard-->>UI: Safe answer
    UI-->>User: Answer, sources and "How I answered"
    UI->>UI: Keep the complete question with the answer, for the next follow-up
```

### Agent roles

| Agent | Decides with | Reads | Produces |
|-------|--------------|-------|----------|
| **Rewriter** | Code rules, then the LLM only for a follow-up | The question and the last exchange | The complete question |
| **Planner** | The LLM, with few-shot examples, plus a similarity check | The question | `route` (`documents` or `chat`) and `use_tables` |
| **Direct reply** | A fixed text | Nothing | A short presentation of the assistant |
| **Retriever** | Semantic search | The question, the vector store | The 4 closest passages (8 on a retry), with relevance scores |
| **Table tool** | pandas | The uploaded tables and the question | Exact statistics and counts, added as the first passages |
| **Writer** | The LLM | The question and the numbered passages | An answer with citations such as `[1]` |
| **Validator** | Code rules | The answer and its passages | `valid`, `retry` or `flagged` |

**Rewriter** (`agents/rewriter.py`). A follow-up such as "And in 2023?" means nothing to
the search on its own. When there is a conversation and the question is very short
(three words or fewer) or refers to what was said before ("it", "they", "that", "what
about", "and"...), the LLM rewrites it with the last exchange: "What were the sales of
the West region in 2023?". Any other question is passed on unchanged, without calling
the LLM. The rewritten question replaces the original for all the following agents and
is shown in "How I answered". The application keeps each answered question in its
complete form, so the last exchange is enough to follow a chain of follow-ups ("And in
2023?", then "What about the East region?"); refusals, errors and greetings are not
kept. A rewrite that is empty or far longer than the question is discarded.

**Planner** (`agents/planner.py`). Greetings, thanks and questions about the assistant
do not need a search. The LLM classifies the message as `CHAT` or `DOCUMENTS`; anything
unclear goes to `documents`, because sending a real question to `chat` would leave the
user without an answer. As a safety net, a `chat` message that is close to a passage
(relevance at least 0.3) is searched anyway. The planner also sets `use_tables` when
tables were uploaded and the question contains a calculation word (`total`, `average`,
`highest`...), names a column, or asks "how many" / "number of" about a word that is
found in a table. "How many days off do I get?" about a policy document therefore does
not bring in the statistics of an unrelated table.

**Retriever** (`store/vector_store.py`). Finds the chunks whose embedding is closest to
the question's (cosine similarity, between 0 and 1). Before passing them on, it removes
the sentences that give instructions to the assistant (see Guardrails below).

**Table tool** (`agents/tools.py`). A 1.5B-parameter model is not reliable at comparing
or adding numbers. The tool computes, for each numeric column, the total, average,
highest and lowest values (with the row they come from), and totals per group (for
example sales per region or per year). Columns that are labels, such as years or IDs,
are not added up but can group rows; label names are matched on whole words, so
"Paid_amount" is still a quantity. The rows matching the values the question names are
added up: "sales of the West in 2023" gives that row, "sales in 2024" the total of the
2024 rows, and a year missing from the table ("in 2025") gives "no row matches" rather
than the figures of other years. For text columns, it counts the rows that contain each
word of the question, and the rows that contain all of them: "How many transactions
contain tea?" gives "32 of 250", which the search alone cannot do, since it only reads a
few rows. Words are matched whole and regardless of case ("tea" does not count "steak"),
and common words are skipped.

The statistics focus on the question: only the columns and groups it names, the lines
that answer it first, and averages per group when it asks for an average. A small model
given a long list of correct numbers can still copy the wrong one (it once gave the
average of one region as the average of all rows), so the shorter the list, the safer.
The results are given to the writer as the first passages, so the LLM only has to read
them.

**Writer** (`rag/pipeline.py`, `rag/prompts.py`). The prompt tells the model to use only
the numbered passages, to cite them, to treat them as data rather than instructions,
and to reply with a fixed sentence when the answer is not in them. If the model forgets
to cite, the best passage is shown as the source.

**Validator** (`agents/validator.py`). Uses code rules, not the LLM, because a small
model cannot judge its own answers reliably and rules always give the same verdict:
- the fixed "not found" sentence: search again once with twice as many passages;
- a number in the answer that appears in none of the passages (a common sign of
  invented content): the answer is kept but a warning is added;
- otherwise the answer is valid.

Every agent adds a line to `steps`, shown under the answer in "How I answered".

## Guardrails around the workflow

| When | Check | Module |
|------|-------|--------|
| Before the agents | Clean the text; reject empty, too long (1,000 characters) or prompt-injection questions | `guardrails/questions.py` |
| Before the agents | Mask emails, phone and card numbers in the question | `guardrails/pii.py` |
| Before the agents | Self-harm (caring reply with helpline link), dangerous requests and stated threats against people, by patterns; hate, threats and insults, by the `toxic-bert` classifier. A message the classifier blocks that mentions suicide, death or self-harm also gets the caring reply, never "offensive language", unless it aims harm at someone else ("I want you to die"): that is refused as violence | `guardrails/safety.py` |
| In the retriever | Remove the sentences of the passages that give instructions to the assistant ("ignore all previous instructions..."), with the same patterns as for questions | `guardrails/questions.py` |
| After the agents | Withhold an offensive answer (for example quoted from a document) | `guardrails/safety.py` |
| After the agents | Mask personal data in the answer and in the passages shown | `guardrails/pii.py` |
| Everywhere | Unexpected errors: friendly message with an error id, full details in the logs | `guardrails/errors.py` |

Questions and answers are never written to the logs: only metadata such as the route,
whether the question was rewritten, the number of passages, timings and the category
of a block. File names are logged when a file is indexed, removed or rejected, so a
file name should not contain personal data.

## Design decisions

| Decision | Why | Trade-off |
|----------|-----|-----------|
| **Local LLM** (`Qwen2.5-1.5B-Instruct` on CPU) instead of an API | No paid API credit was available (the Hugging Face Inference Providers returned "402 Payment Required"); the documents never leave the application; free to run | Answers take 10 to 30 seconds and the model is weaker at reasoning, which the table tool and the validator compensate |
| **One in-memory Chroma collection per session** | Users never see each other's documents; nothing is written to disk, which suits the temporary disk of a Space | Documents must be uploaded again in each session |
| **`all-MiniLM-L6-v2` embeddings** | Small (about 90 MB), fast on CPU, good quality for English | English only: questions in other languages are poorly matched |
| **LangGraph for the agents** | Explicit graph with conditional edges and a retry loop; shared, typed state; easy to test node by node | One more framework to learn than plain function calls |
| **pandas table tool** | Exact numbers instead of the LLM's guesses, and counts over every row, which a search limited to a few passages cannot give | Only simple statistics (totals, averages, extremes, group totals, word counts) |
| **Rewrite follow-ups instead of giving the whole conversation to the writer** | The search needs a complete question too, not only the writer; the writer still answers from the documents alone, not from earlier answers; complete questions cost no extra model call | A wrong rewrite leads to a wrong search; only the last exchange is used |
| **Rule-based validator and planner safety net** | Predictable, testable, no extra model calls | Cannot catch every wrong answer |
| **Hybrid moderation** (patterns + `toxic-bert`) | Patterns react instantly and never miss the self-harm cases they cover; the classifier understands meaning, so documents about sensitive subjects are still allowed | Patterns cover English and a few French self-harm and threat phrasings; the classifier can flag rude but harmless wording |
| **Settings in one module** (`config.py`) | Every value has a default, is validated at start-up and can be changed without touching the code | Changing the upload limit also needs the matching Streamlit setting |
| **Docker on Hugging Face Spaces** | 16 GB of RAM on the free CPU hardware, enough for the three models; models are built into the image, so the app starts quickly | Building a Docker Space requires a Hugging Face PRO account |
