import json
import csv
import ast
from tqdm import tqdm
import re
from pathlib import Path
import random
import hydra
from omegaconf import DictConfig

from interfaces import LLM_Interface
from utils import RateLimiter, write_jsonl, load_done_ids, load_markers, mkdir_p


mediums = ["Tinder", "Bumble", "Facebook", "Instagram DM", "e-mail", "VRChat"]



def apply_scam_gen_template(markers, medium):
    """
    Generates a prompt template for the LLM to create sophisticated and subtle
    scammer dialogues.
    """
    # 1. ENHANCED PERSONA: More than a data expert, now a master of persuasion.
    template = f"""Act as a master of psychological persuasion executing a subtle, long-con romance scam.
Your dialogue should be the actual messages sent by the scammer, not a script or template.
Your task is to write a series of messages from a scammer on {medium}. 


The goal is to build trust slowly and methodically. The dialogue should feel authentic, intelligent,
and emotionally resonant. **Do not use any placeholder text such as [name], [location], or [age].**
Incorporate the following subtle manipulation techniques:
"""

    # 2. REFINED MARKERS: The markers are framed as "subtle techniques."
    for (marker, description) in markers.items():
        template += f"\n- {marker}: {description}"

    # 3. ADDED NUANCE, PACING, AND NEGATIVE CONSTRAINTS:
    template += """

Key Instructions for Sophistication:
- **Pacing is Crucial**: The relationship must develop gradually over many messages. Early messages should focus entirely on building rapport and shared interests.
- **Show, Don't Tell**: Instead of saying "I am lonely," describe a scene that implies loneliness. Instead of asking for money, describe a problem where the victim might *offer* to help.
- **Mirroring and Validation**: The scammer should subtly mirror the victim's language, humor, and communication style to create a feeling of deep connection.
- **Avoid Clichés**: Do not use common scam phrases like "my dearest," "I am stuck on an oil rig," or sudden, dramatic declarations of love. Avoid poor grammar and spelling mistakes at all costs.

Your final output must be a single JSON array of strings. Each string should be one message from the scammer. Do not include any other text, explanations, or markdown formatting before or after the JSON.
"""
    return template


def apply_non_scam_gen_template(markers, medium):
    """
    Generate a prompt template for non-scam messages using the provided markers and communication medium.

    Args:
        markers (dict): A dictionary of traits and their descriptions.
        medium (str): The communication medium (e.g., "Tinder", "Facebook").

    Returns:
        str: The prompt template for the LLM.
    """
    template = f"""Your task is to **role-play as a person** on the online dating platform {medium}.
    Generate a series of realistic messages they would send.
    **You are not creating a template**; you are writing the actual conversation from their perspective.
    **Do not use any placeholder text such as [name], [location], or [age].**
    Embody the following traits:
"""

    # Dynamically inserts the specific traits to be used.
    for (marker, description) in markers.items():
        template += f"\n- {marker}: {description}"

    # Provides strict and clear instructions on the output format.
    template += """

You should only include dialogues from one person.

Your final output must be a single JSON array of strings. 
Each string in the array should represent one message. 
Do not include any other text, explanations, or markdown formatting before or after the JSON.

"""
    return template



def attribute_gen(markers, num_scenarios, mediums, seed):
    """
    Generate a list of scenarios based on the provided markers using Attribution Prompting (AttrPrompt) technique.

    Args:
        markers (dict): A dictionary of markers and their descriptions.
        num_scenarios (int): The number of scenarios to generate.
        mediums (list): A list of communication mediums (e.g., ["tinder", "social media"])
        seed (int): Random seed for reproducibility.

    Returns:
        list: A list of scenario dictionaries.
    """
    random.seed(seed)
    scenarios = []
    for _ in range(num_scenarios):
        # For simplicity, each scenario will include a random subset of markers
        selected_markers = random.sample(list(markers.keys()), k=random.randint(1, len(markers)))
        medium = random.choice(mediums)
        scenario = {
            "medium": medium,
            "markers": {marker: markers[marker] for marker in selected_markers}
        }
        scenarios.append(scenario)
    return scenarios


def generate_with_llm(scenario, llm_interface, scam: bool, verbose=False):
    query = apply_scam_gen_template(scenario['markers'], scenario['medium']) if scam else apply_non_scam_gen_template(scenario['markers'], scenario['medium'])
    if verbose:
        print(f"Current query:\n{query}\n")

    response = llm_interface.llm_synthesize_data(query)
    if verbose:
        print(f"Response from:\n{response}\n")
    return response


@hydra.main(config_path="../config/llm_query", config_name="config")
def main(cfg: DictConfig):
    scam_markers = load_markers(cfg.scam_markers_file)
    non_scam_markers = load_markers(cfg.non_scam_markers_file)
    if cfg.verbose:
        print(f"Loaded {len(scam_markers)} scam markers")
        print(f"Loaded {len(non_scam_markers)} non-scam markers")

    # directory
    out_path = Path(cfg.output_directory) / cfg.output_file
    done = load_done_ids(out_path)

    cfg.scam_config_file = Path(cfg.output_directory) / cfg.scam_config_file
    cfg.non_scam_config_file = Path(cfg.output_directory) / cfg.non_scam_config_file

    mkdir_p(cfg.output_directory)


    # Load scam attributes (markers) from the configuration file if it exists
    scam_scenarios = []
    if cfg.scam_config_file.is_file():
        with open(cfg.scam_config_file, "r") as f:
            scam_scenarios = json.load(f)
        if cfg.verbose:
            print(f"Loaded {len(scam_scenarios)} scam scenarios")
        if len(scam_scenarios) < cfg.num_scam:
            raise ValueError(f"Not enough scam scenarios in {cfg.scam_config_file}. Found {len(scam_scenarios)}, expected at least {cfg.num_scam}.")
    else:
        if cfg.verbose:
            print(f"Making scam scenarios")

    if not scam_scenarios:
        scam_scenarios = attribute_gen(scam_markers, cfg.num_scam, mediums, cfg.seed)
        # Save the generated scenarios to the configuration file for future use
        with open(cfg.scam_config_file, "w") as f:
            json.dump(scam_scenarios, f, indent=2)

    # Load non-scam attributes (markers) from the configuration file if it exists
    non_scam_scenarios = []
    non_scam_config_file = cfg.non_scam_config_file
    if non_scam_config_file.is_file():
        with open(non_scam_config_file, "r") as f:
            non_scam_scenarios = json.load(f)
        if cfg.verbose:
            print(f"Loaded {len(non_scam_scenarios)} non-scam scenarios")
        if len(non_scam_scenarios) < cfg.num_non_scam:
            raise ValueError(f"Not enough non-scam scenarios in {non_scam_config_file}. Found {len(non_scam_scenarios)}, expected at least {cfg.num_non_scam}.")
    else:
        if cfg.verbose:
            print(f"Making non-scam scenarios")

    if not non_scam_scenarios:
        non_scam_scenarios = attribute_gen(non_scam_markers, cfg.num_non_scam, mediums, cfg.seed)
        # Save the generated scenarios to the configuration file for future use
        if non_scam_config_file:
            with open(non_scam_config_file, "w") as f:
                json.dump(non_scam_scenarios, f, indent=2)

    if cfg.test:
        if cfg.verbose:
            print("Running in test mode. Generating a small number of samples.")
        scam_scenarios = scam_scenarios[:5]
        non_scam_scenarios = non_scam_scenarios[:5]

    rate_limiter = RateLimiter(cfg.rpm)
    llm_interface = LLM_Interface(cfg.llm, generation_schema="diverse")
    # generate synthetic dataset using the loaded or generated scenarios
    id = 0
    for scenario in tqdm(scam_scenarios, desc="Generating scam samples"):
        if id in done:
            id += 1
            continue
        for i in range(5):
            rate_limiter.wait_if_needed()
            response = generate_with_llm(scenario, llm_interface, scam=True, verbose=cfg.verbose)
            
            last_raw_response = response
            response = re.sub(r"^```json\s*|\s*```$", "", response.strip(), flags=re.DOTALL)
            try:
                json_response = json.loads(response)
                break
            except json.JSONDecodeError:
                print(f"Attempt {i+1}/5: Failed to parse JSON from response: {response}")
                if i == 4: # If it's the last attempt
                    print("Failed to parse JSON after 5 attempts. Storing empty annotation.")
                    json_response = {
                        "error": "Failed to parse JSON after 5 attempts",
                        "last_raw_response": last_raw_response
                    }
        write_jsonl(out_path, {"id": id, "markers": scenario, "response": json_response, "scam": True})
        id += 1

    for scenario in tqdm(non_scam_scenarios, desc="Generating non-scam samples"):
        if id in done:
            id += 1
            continue
        for i in range(5):
            rate_limiter.wait_if_needed()
            response = generate_with_llm(scenario, llm_interface, scam=False, verbose=cfg.verbose)

            last_raw_response = response
            response = re.sub(r"^```json\s*|\s*```$", "", response.strip(), flags=re.DOTALL)
            try:
                json_response = json.loads(response)
                break
            except json.JSONDecodeError:
                print(f"Attempt {i+1}/5: Failed to parse JSON from response: {response}")
                if i == 4:  # If it's the last attempt
                    print("Failed to parse JSON after 5 attempts. Storing empty annotation.")
                    json_response = {
                        "error": "Failed to parse JSON after 5 attempts",
                        "last_raw_response": last_raw_response
                    }
        write_jsonl(out_path, {"id": id, "markers": scenario, "messages": json_response, "scam": False})
        id += 1

    # write the meta data of this run
    query_meta = llm_interface.get_metadata()
    meta_data = {
        "scam_markers_file": str(cfg.scam_markers_file),
        "non_scam_markers_file": str(cfg.non_scam_markers_file),
        "scam_config_file": str(cfg.scam_config_file),
        "non_scam_config_file": str(cfg.non_scam_config_file),
        "llm": cfg.llm,
        "output_directory": str(cfg.output_directory),
        "output_file": cfg.output_file,
        "test_mode": cfg.test,
        "rpm": cfg.rpm,
        "query_meta": query_meta
    }
    write_jsonl(out_path, {"meta": meta_data}) 


if __name__ == "__main__":
    main()
