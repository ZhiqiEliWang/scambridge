import transformers

SUPPORTED_MODELS = [
    "meta-llama/Meta-Llama-3.1-8B-Instruct",
                    ]

def query_llama(prompt, 
                model_id, 
                markers, 
                generation_schema，
                markers):
    pipeline = transformers.pipeline(
        "text-generation",
        model=model_id,
        model_kwargs={

        }
    )