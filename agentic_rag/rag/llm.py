"""Language model (LLM) that writes the answers.

The model runs locally, inside the application, with Hugging Face transformers:
no API credit is needed and the documents never leave the application. It is
downloaded from the Hugging Face Hub on first use, then loaded from the local cache.
"""

from functools import lru_cache

from langchain_huggingface import ChatHuggingFace, HuggingFacePipeline

from agentic_rag.config import settings

# Upper limit on the length of an answer, in tokens (about 3/4 of a word each).
MAX_NEW_TOKENS = 512


@lru_cache(maxsize=1)
def get_llm() -> ChatHuggingFace:
    """Load the chat model once, then reuse it.

    Loading takes several seconds, so it is cached like the embedding model.
    """
    pipeline = HuggingFacePipeline.from_model_id(
        model_id=settings.llm_model,
        task="text-generation",
        device=-1,  # CPU: works on any computer and on the free Hugging Face Space.
        pipeline_kwargs={
            "max_new_tokens": MAX_NEW_TOKENS,
            # Greedy decoding: the same question and passages give the same answer,
            # and the model sticks to the most likely wording (fewer inventions).
            "do_sample": False,
            # Return only the generated answer, not the prompt it was given.
            "return_full_text": False,
        },
    )
    # ChatHuggingFace applies the model's chat format (system, user, assistant turns).
    return ChatHuggingFace(llm=pipeline)
