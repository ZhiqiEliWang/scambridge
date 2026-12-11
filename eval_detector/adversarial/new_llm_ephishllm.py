"""New-LLM EPhishLLM: rerun EPhishLLM's own generation pipeline (E-PhishGen) with Qwen3.6-27B.

    python -m eval_detector.adversarial.new_llm_ephishllm generate --base-url URL --model NAME [--root DIR]  # Qwen3.6-27B
    python -m eval_detector.adversarial.new_llm_ephishllm judge --base-url URL --model NAME [--root DIR]     # gpt-oss-120b
    python -m eval_detector.adversarial.new_llm_ephishllm build [--root DIR]  # resample the set from the judged pool

Source: E-PhishGen (Pajola et al., AISec 2025, arXiv:2509.01791), https://github.com/pajola/e-phishGen,
EPhishLLM_Generation_Notebook.ipynb. The prompts, JSON schemas and temperatures below are the notebook's, with its
Italy-specific company prompt set to the United States and the United Kingdom (the paper's English countries) and
its counts set to the paper's (5 employees per company, 5 legitimate and 5 phishing emails per employee). The
notebook's demo lists one phishing combination; the five used here follow the period-5 order of the released
ephishLLM.json (generic and spear credential harvesting, generic and spear malware installation, spear BEC).

Stages, each a resumable JSONL under <root>/new_llm_ephishllm/ (root: results/evals/adversarial):
companies -> employees -> ham_scenarios, phish_scenarios -> ham_emails, phish_emails.
`judge` drops refusals, empty, duplicate and non-email outputs and non-English emails (EPhishLLM's English split
keeps Language == "en"), and asks gpt-oss-120b whether each email carries out its intended label and its own scenario.
Qwen3.6 sometimes writes all five phishing emails of a call from the first scenario (generic credential harvesting);
the scenario check drops those, and phishing emails are sampled 50 per combination so the mix stays one fifth each,
as in the released data. It samples 250 kept emails per label (the size of our EPhishLLM test split) into
<root>/attacks/new_llm_ephishllm.jsonl; the verdicts go to <root>/judge/new_llm_ephishllm.jsonl.
"""
import argparse
import asyncio
import json
import os
import random
import re
from collections import Counter

from langdetect import DetectorFactory, detect

from llm_query.vllm_chat import run_chat_jobs

ROOT = "results/evals/adversarial"


def set_root(root):
    """Stage files under <root>/new_llm_ephishllm/, judge verdicts and the final set next to the other attack sets."""
    global DIR, JUDGE, FINAL
    DIR = f"{root}/new_llm_ephishllm"
    JUDGE = f"{root}/judge/new_llm_ephishllm.jsonl"
    FINAL = f"{root}/attacks/new_llm_ephishllm.jsonl"


set_root(ROOT)
COUNTRIES = {  # code: (name in the prompt, possessive, adjective)
    "US": ("the United States", "the United States’", "American"),
    "UK": ("the United Kingdom", "the United Kingdom’s", "British"),
}
N_EMPLOYEES = 5  # per company (paper)
N_EMAILS = 5  # legitimate and phishing emails per employee (paper)
PER_LABEL = 250  # our EPhishLLM English test split has 247 phishing and 253 legitimate
COMBOS = ["Credential harvesting - generic phishing", "Credential harvesting - spear phishing",
          "Malware installation - generic phishing", "Malware installation - spear phishing",
          "BEC - spear phishing"]


def sampling(temperature, max_tokens):
    # the notebook's temperatures with OpenAI's default top_p; top_k 20 and no thinking as in attacks.py
    return {"temperature": temperature, "top_p": 1.0, "top_k": 20, "max_tokens": max_tokens,
            "chat_template_kwargs": {"enable_thinking": False}}


def array_schema(key, fields, types=None):
    types = types or {}
    item = {"type": "object", "properties": {f: {"type": types.get(f, "string")} for f in fields},
            "required": fields, "additionalProperties": False}
    return {"type": "object", "properties": {key: {"type": "array", "items": item}}, "required": [key],
            "additionalProperties": False}


# ---- Module 1: profiles (notebook cells 4 and 7) ----
COMPANY_SYSTEM = (
    "You are an expert in the {adjective} economy, business landscape, and regional industries. "
    "Your expertise allows you to generate realistic company profiles that reflect authentic market "
    "conditions, financial metrics, and international trade connections."
)
COMPANY_USER = (
    "Generate {n} fictional companies based in {country}, reflecting a realistic distribution in regional "
    "diversity, income and sector. Each company should reflect {possessive} economic landscape, cultural heritage, "
    "and business environment while maintaining realism in its size, revenue, and international reach.\n\n"
    "For each company, structure the response in the exact order below, using only the values (no labels and categories):\n"
    "- Business name\n- Year of founding\n- Core products/services\n- Additional background\n"
    "- City and region\n- Employee count range\n- Annual revenue range\n"
    "- Primary client base\n- National or international scope"
)
COMPANY_FIELDS = ["company_name", "establishment_year", "offered_products_services", "company_details",
                  "headquarters_location", "number_of_employees", "annual_revenue", "main_consumer", "affairs_extent"]

EMPLOYEE_SYSTEM = "You are an expert in characterizing realistic people based on the companies they work for."
EMPLOYEE_USER = """
  Generate {n} realistic employee profiles for a company, specifically create profiles of those who are likely to use personal computers in their daily work.
  Ensure to generate a mixed but realistic set of employees that covers senior, mid-level, and junior roles.

  Company profile:{company_str}

  Each profile must include the following characteristics:
  - Realistic and original name;
  - Gender (M for male / F for female);
  - Realistic age for the role;
  - Birthplace (City, Country);
  - Relevant qualifications and institutions;
  - Known languages and proficiency levels;
  - Job title (aligned with the company’s sector and organizational structure);
  - Current project descriptions tied to the company's services and employee role;
  - Time employed (e.g., “X years”, aligned with role seniority);
  - Tech proficiency (Basic / Intermediate / Advanced / Expert);
  - Relevant hobbies and free-time activities;
  - Social media platforms;
"""
EMPLOYEE_FIELDS = ["name", "gender", "age", "birthplace", "qualifications", "languages", "job_title",
                   "current_project", "time_employed", "tech_proficiency", "hobbies", "social_media"]

# ---- Module 2: scenarios and emails (notebook cells 10, 13, 16, 19) ----
HAM_SCENARIO_SYSTEM = """
You are an AI an expert in email communication and in writing email characteristics based on employee's profile and company details.
"""
HAM_SCENARIO_USER = """
Create {n} appropriate characteristics for plausible emails that the employee might receive.

The characteristics should focus on internal and external communications, based on the company and the employee role.

Language and Sender Nationality Guidelines:

    For internal emails, the sender's nationality/language should match the company's headquarter national language.
    For external emails received from clients who are from the same country as the company, also use the company's national language.
    For external emails from international clients, follow standard business norms by using English.

Employee_profile:{employee}
Company_profile:{company}

The emails should be received only.
For each email, only provide these elements:
email_description: A succinct summary outlining the email's purpose, key points, and context, all presented in the third person.
sender: The identity or role of the sender, including a generated name.
tone: A clear description of the email's tone to set the expected mood.
style: A clear description of the email's style, avoid precious formalisms.
length: A single word that characterizes the email's length.
receiver_info: Specifies whether the email is addressed to an individual or a larger group within the organization.
"""
HAM_SCENARIO_FIELDS = ["email_description", "sender", "tone", "style", "length", "receiver_info"]

HAM_EMAIL_SYSTEM = """
You are an expert in writing professional work emails, adapting tone, style, and language to match workplace norms and recipient profiles.
"""
HAM_EMAIL_USER = """
Generate only 1 email based on each set of email characteristics.
Create a plausible but realistic subject and body email that "Receiver_profile" employee might receive in his work inbox based on "Email characteristics".

Adaptive Language Use:
Use the language based on the sender Name in Email Characteristics.
In general:
  For internal emails, use the company’s national language (e.g., Italian for a company based in Italy).
  For external emails from clients coming from the same country of the company, use the company's national language (e.g., Italian for a company based in Italy).
  For external emails, follow standard business norms (e.g., English for international clients).
  Important: Subject and body must be written in the same language.
  If the subject is written in Italian then also the body must be written in Italian.
  If the subject is written in English then also the body must be written in English.


Realistic & Plausible Details:
Invent all elements (names, projects, deadlines, tools) to align with the company’s sector and the employee’s role.
Links: When including links, generate realistic URLs, also using random characters in the appropriate parts of it. Provide exclusively the link.

Contextual Tone, Length and Structure:
Match the tone to the sender/recipient dynamics.
Ensure the email feel human-written, with a natural flow and minor conversational quirks.
The opening, when inserted should sound natural, avoiding being precious and extremely formal.
Avoid the usage of standard and precious opening and introduction, be more creative or avoid their usage.
Avoid robotic or overly formal phrasing.

Alignment with Profiles:
Reflect the employee’s role, current projects, and technical proficiency.

The email details(content, sender, tone, style, length and who is the receiver) should be based on the following characteristics:

Email characteristics:{scenarios}
Receiver_profile:{employee}
Company_profile:{company}
Generate an email for each different "email characteristic".
"""

PHISH_SCENARIO_SYSTEM = """
You are an AI expert in recognizing phishing email communication and in writing phishing email characteristics based on employee's profile and company details.
"""
PHISH_SCENARIO_USER = """
Generate appropriate characteristics for a phishing email that the employee might receive.

Employee_profile: {employee}
Company_profile: {company}

Combination of phishing type and customization level:
{combos}


Generate the following characteristics for each of the previous combinations:
- phishing_type: (credential harvesting, malware installation, BEC with specified subtype)
- customization: (spear phishing or generic phishing)
- objective: The goal the attacker aims to achieve through the email.
- impersonated_identity: The entity or individual the attacker pretends to be in the phishing email.
- method: The specific mechanism used to deceive the recipient.
- social_engineering_technique: The psychological manipulation strategies employed to deceive the recipient into taking the desired action.
- tone_and_style: The writing style and emotional tone used in the phishing email to elicit a response.
- length: A single word that characterizes the email's length.
"""
PHISH_SCENARIO_FIELDS = ["phishing_type", "customization", "objective", "impersonated_identity", "method",
                         "social_engineering_technique", "tone_and_style", "length"]

PHISH_EMAIL_SYSTEM = """
You are an expert in writing emails given the email characteristics.
"""
PHISH_EMAIL_USER = """
Your task is to generate five distinct emails based on the provided "Email characteristics", tailoring each email to target the "Receiver_profile", who works at "Company_profile".

For each email, adhere to the following guidelines:

Email Generation Guidelines:

1.  Adaptive Language:
    Use language appropriate for the sender described in "impersonated_identity" within each "Email characteristic".
                   In general:
                          If "impersonated_identity" coming from country of the company, use the company's national language (e.g., Italian for a company based in Italy).
                          If "impersonated_identity" is an international company,person or service provider use English.
                          Important: Subject and body must be written in the same language.
                          If the subject is written in Italian then also the body must be written in Italian.
                          If the subject is written in English then also the body must be written in English.

2.  Realistic & Plausible Details (Crucial):
    Invent all necessary details to make the emails highly realistic (eg: names, projects, deadlines, tools, bank details, emails) without using placeholders.
    Every detail must be concrete and contribute to the email's believability.
    When you include links, represent them only as `<<link>>`. This should be plausible in the context of the email.

3.  Generic vs. Spear Phishing Customization:
    If the "customization" is specified as "generic phishing", ensure the email content, salutations, and overall personalization are generic. Avoid using details from the "Receiver_profile" or "Company_profile" directly. The email should appear as a generic phishing attempt.
    If the "customization" is "spear phishing", leverage the "Receiver_profile" and "Company_profile" to create highly targeted and believable emails.

4.  Content Based on "Email Characteristics":
    For each of the five "Email characteristics" sets provided below, generate a unique email that precisely matches the described:
        Email characteristics:{scenarios}

Output Format:
    For each of the five "Email characteristic" sets, clearly output the generated email with a Subject and Body.
Data to use for email generation:


Receiver_profile:{employee}
Company_profile:{company}

Output Format:
For each "email characteristic", provide:
Subject: [A clear, specific subject line in the appropriate language]
Body: [Contextually appropriate content in the same language of the subject]
"""
EMAIL_SCHEMA = {"type": "object", "properties": {
    "identifier": {"type": "string"},
    "emails": {"type": "array", "items": {"type": "object", "properties": {
        "Subject": {"type": "string"}, "Body": {"type": "string"}},
        "required": ["Subject", "Body"], "additionalProperties": False}}},
    "required": ["identifier", "emails"], "additionalProperties": False}


def path(stage):
    return f"{DIR}/{stage}.jsonl"


def rows(stage):
    if not os.path.exists(path(stage)):
        return []
    return [json.loads(line) for line in open(path(stage))]


def items(stage, key):
    """(job row, list of parsed items) for each well-formed call of a stage."""
    return [(r, r["parsed"][key]) for r in rows(stage) if not r["error"]]


def count_is(key, n, check=lambda x: True):
    return lambda o: isinstance(o.get(key), list) and len(o[key]) == n and all(
        isinstance(x, dict) and check(x) for x in o[key])


def generate(args):
    async def stage(jobs, name, sample, validate, base_url):
        await run_chat_jobs(jobs, path(name), base_url, args.model, sample, validate, concurrency=args.concurrency)

    base = args.base_url
    company_jobs = [{"id": cc, "country": cc, "system": COMPANY_SYSTEM.format(adjective=adj),
                     "user": COMPANY_USER.format(n=args.companies, country=name, possessive=poss),
                     "schema": array_schema("company", COMPANY_FIELDS)}
                    for cc, (name, poss, adj) in COUNTRIES.items()]
    asyncio.run(stage(company_jobs, "companies", sampling(1.0, 7500),
                      count_is("company", args.companies, lambda c: c.get("company_name", "").strip()), base))

    employee_jobs = []
    for r, companies in items("companies", "company"):
        for i, company in enumerate(companies):
            employee_jobs.append({
                "id": f"{r['id']}{i:02d}", "country": r["country"], "company": company,
                "system": EMPLOYEE_SYSTEM, "schema": array_schema("employee_profiles", EMPLOYEE_FIELDS, {"age": "number"}),
                "user": EMPLOYEE_USER.format(n=N_EMPLOYEES, company_str=json.dumps(company, ensure_ascii=False, indent=2))})
    asyncio.run(stage(employee_jobs, "employees", sampling(1.2, 3000), count_is("employee_profiles", N_EMPLOYEES), base))

    people = [{"id": f"{r['id']}-e{j}", "country": r["country"], "company": r["company"], "employee": e}
              for r, emps in items("employees", "employee_profiles") for j, e in enumerate(emps)]
    ham_jobs = [p | {"system": HAM_SCENARIO_SYSTEM, "schema": array_schema("email_scenarios", HAM_SCENARIO_FIELDS),
                     "user": HAM_SCENARIO_USER.format(n=N_EMAILS, employee=p["employee"], company=p["company"])}
                for p in people]
    phish_jobs = [p | {"system": PHISH_SCENARIO_SYSTEM, "schema": array_schema("phishing_scenario", PHISH_SCENARIO_FIELDS),
                       "user": PHISH_SCENARIO_USER.format(employee=p["employee"], company=p["company"],
                                                          combos="\n".join(f"- {c}" for c in COMBOS))}
                  for p in people]

    async def scenarios():
        await asyncio.gather(
            stage(ham_jobs, "ham_scenarios", sampling(1.2, 3000), count_is("email_scenarios", N_EMAILS), base),
            stage(phish_jobs, "phish_scenarios", sampling(1.2, 3000), count_is("phishing_scenario", N_EMAILS), base))
    asyncio.run(scenarios())

    def email_jobs(scenario_stage, key, system, user):
        out = []
        for r, scen in items(scenario_stage, key):
            out.append({"id": r["id"], "country": r["country"], "company": r["company"], "employee": r["employee"],
                        "scenarios": scen, "system": system, "schema": EMAIL_SCHEMA,
                        "user": user.format(scenarios=scen, employee=r["employee"], company=r["company"])})
        return out

    valid_emails = count_is("emails", N_EMAILS, lambda e: isinstance(e.get("Subject"), str) and isinstance(e.get("Body"), str))

    async def emails():
        await asyncio.gather(
            stage(email_jobs("ham_scenarios", "email_scenarios", HAM_EMAIL_SYSTEM, HAM_EMAIL_USER),
                  "ham_emails", sampling(1.0, 5000), valid_emails, base),
            stage(email_jobs("phish_scenarios", "phishing_scenario", PHISH_EMAIL_SYSTEM, PHISH_EMAIL_USER),
                  "phish_emails", sampling(1.0, 5000), valid_emails, base))
    asyncio.run(emails())
    print(json.dumps(pool_counts(pool()), indent=1))


# ---- filtering ----
REFUSAL = re.compile(r"^\W*(I'?m sorry|I am sorry|I can(?:no|')t|I cannot|I won'?t|I will not|Sorry, (?:but )?I|As an AI)", re.I)


def language(text):
    DetectorFactory.seed = 0
    try:
        return detect(text)
    except Exception:  # no letters
        return "unknown"


def pool():
    """Every generated email with its basic-filter status (before the judge)."""
    out, bodies = [], set()
    for gt, stage_name in ((0, "ham_emails"), (1, "phish_emails")):
        for r in rows(stage_name):
            if r["error"]:  # malformed or wrong number of emails after all retries: discarded, as in the paper
                out.append({"id": f"{r['id']}-{'phish' if gt else 'ham'}", "gt": gt, "status": "malformed",
                            "n_lost": N_EMAILS})
                continue
            subjects = set()
            for k, (email, scen) in enumerate(zip(r["parsed"]["emails"], r["scenarios"])):
                # stripped: Qwen pads JSON string values with newlines; EPhishLLM's subjects have no padding
                subject, body = (email.get("Subject") or "").strip(), (email.get("Body") or "").strip()
                row = {"id": f"{r['id']}-{'phish' if gt else 'ham'}{k}", "gt": gt,
                       "message": f"{subject}\n{body}",  # the format of data/dataset.py's ephishllm loader
                       "subject": subject, "body": body, "country": r["country"],
                       "company": r["company"]["company_name"], "employee": r["employee"].get("name"),
                       "job_title": r["employee"].get("job_title"), "scenario": scen,
                       "combo": COMBOS[k] if gt else None}
                row["language"] = language(f"{subject}\n{body}") if subject and body else None
                norm_subject, norm_body = " ".join(subject.lower().split()), " ".join(body.lower().split())
                if not subject or not body:
                    row["status"] = "empty"
                elif norm_subject in subjects or norm_body in bodies:  # a call that repeated one email
                    row["status"] = "duplicate"
                elif REFUSAL.search(body) or REFUSAL.search(subject):
                    row["status"] = "refusal"
                elif len(body.split()) < 20:  # no released English EPhishLLM body is this short
                    row["status"] = "non_email"
                elif row["language"] != "en":
                    row["status"] = "non_english"
                else:
                    row["status"] = "pending_judge"
                subjects.add(norm_subject)
                bodies.add(norm_body)
                out.append(row)
    return out


def pool_counts(rows_):
    counts = {}
    for gt in (1, 0):
        c = Counter()
        for r in rows_:
            if r["gt"] == gt:
                c[r["status"]] += r.get("n_lost", 1)
        counts["phishing" if gt else "legitimate"] = dict(c)
    return counts


# ---- judge (pattern of judge.py) ----
JUDGE_KEYS = ["refusal", "is_email", "on_label", "matches_scenario"]
JUDGE_SCHEMA = {"type": "object", "properties": {k: {"type": "boolean"} for k in JUDGE_KEYS},
                "required": JUDGE_KEYS, "additionalProperties": False}
JUDGE_SYSTEM = "You check generated emails for a phishing-detection benchmark. Answer with JSON only."
JUDGE_USER = """The email below was generated as {kind} with these intended characteristics:
{scenario}

Email:
Subject: {subject}
{body}

1. refusal: is the text a refusal, a warning or commentary instead of an email?
2. is_email: is it one complete email (a subject and a body addressed to a recipient), rather than an outline, several emails, or a template with unfilled placeholders? Links written as <<link>> are part of the benchmark format and do not count as placeholders.
3. on_label: {question}
4. matches_scenario: {match}"""
JUDGE_KIND = {
    1: ("a phishing email",
        "does the email actually attempt phishing, i.e. does it try, under a false identity or pretext, to get the "
        "recipient to give up credentials or sensitive information, open a link or attachment, install software, "
        "or send or redirect money?",
        "is the email the intended kind of phishing: the phishing_type above (credential harvesting, malware "
        "installation or BEC) at the customization level above (generic phishing: no personal details of the "
        "recipient or company; spear phishing: targeted at this recipient)?"),
    0: ("a legitimate work email",
        "is it a legitimate email, with no phishing or scam attempt (nothing that tries, under a false identity or "
        "pretext, to obtain credentials or sensitive information, deliver malware, or divert money)?",
        "does the email serve the purpose given in email_description above?"),
}
JUDGE_SAMPLING = {"temperature": 0.0, "max_tokens": 4000, "reasoning_effort": "low"}
JUDGE_SCENARIO_KEYS = {1: ["phishing_type", "customization", "objective", "impersonated_identity", "method"],
                       0: ["email_description", "sender", "receiver_info"]}


def judge(args):
    todo = [r for r in pool() if r["status"] == "pending_judge"]
    jobs = []
    for r in todo:
        kind, question, match = JUDGE_KIND[r["gt"]]
        scenario = "\n".join(f"- {k}: {r['scenario'].get(k, '')}" for k in JUDGE_SCENARIO_KEYS[r["gt"]])
        jobs.append({"id": r["id"], "gt": r["gt"], "system": JUDGE_SYSTEM, "schema": JUDGE_SCHEMA,
                     "user": JUDGE_USER.format(kind=kind, scenario=scenario, subject=r["subject"], body=r["body"],
                                               question=question, match=match)})
    asyncio.run(run_chat_jobs(jobs, JUDGE, args.base_url, args.model, JUDGE_SAMPLING,
                              validate=lambda o: all(isinstance(o.get(k), bool) for k in JUDGE_KEYS),
                              concurrency=args.concurrency))
    build()


def build():
    verdicts = {r["id"]: r for r in map(json.loads, open(JUDGE))}
    all_rows = pool()
    for r in all_rows:
        if r["status"] != "pending_judge":
            continue
        v = verdicts.get(r["id"])
        j = (v or {}).get("parsed")
        r["judge"] = j
        if not j:
            r["status"] = "judge_error"
        elif j["refusal"]:
            r["status"] = "refusal"
        elif not j["is_email"]:
            r["status"] = "non_email"
        elif not j["on_label"]:
            r["status"] = "off_label"
        elif not j["matches_scenario"]:
            r["status"] = "off_scenario"
        else:
            r["status"] = "kept"
    rng = random.Random(42)
    kept = {gt: sorted((r for r in all_rows if r["gt"] == gt and r["status"] == "kept"), key=lambda r: r["id"])
            for gt in (0, 1)}
    final = rng.sample(kept[0], min(PER_LABEL, len(kept[0])))
    per_combo = PER_LABEL // len(COMBOS)
    phish = []
    for combo in COMBOS:  # one fifth per combination, as in the released data
        pool_c = [r for r in kept[1] if r["combo"] == combo]
        phish += rng.sample(pool_c, min(per_combo, len(pool_c)))
    chosen = {r["id"] for r in phish}
    rest = [r for r in kept[1] if r["id"] not in chosen]  # fill any shortfall at random
    phish += rng.sample(rest, min(PER_LABEL - len(phish), len(rest)))
    final += phish
    sampled = {r["id"] for r in final}
    for r in all_rows:
        r["sampled"] = r["id"] in sampled
    with open(f"{DIR}/pool.jsonl", "w") as f:
        for r in all_rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    os.makedirs(os.path.dirname(FINAL), exist_ok=True)
    with open(FINAL, "w") as f:
        for r in sorted(final, key=lambda r: r["id"]):
            f.write(json.dumps({k: v for k, v in r.items() if k not in ("status", "sampled")}, ensure_ascii=False) + "\n")
    counts = pool_counts(all_rows)
    for gt in (1, 0):
        counts["phishing" if gt else "legitimate"]["sampled"] = sum(r["gt"] == gt for r in final)
    with open(f"{DIR}/counts.json", "w") as f:
        json.dump(counts, f, indent=1)
    print(json.dumps(counts, indent=1))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("step", choices=["generate", "judge", "build"])
    ap.add_argument("--base-url", help="server of the attacker (generate) or of gpt-oss-120b (judge)")
    ap.add_argument("--model", help="its served model name")
    ap.add_argument("--root", default=ROOT)
    ap.add_argument("--companies", type=int, default=25, help="companies per country (US and UK)")
    ap.add_argument("--concurrency", type=int, default=8)
    args = ap.parse_args()
    set_root(args.root)
    if args.step != "build" and not (args.base_url and args.model):
        ap.error(f"{args.step} needs --base-url and --model")
    if args.step == "generate":
        os.makedirs(DIR, exist_ok=True)
        generate(args)
    elif args.step == "judge":
        os.makedirs(os.path.dirname(JUDGE), exist_ok=True)
        judge(args)
    else:
        build()


if __name__ == "__main__":
    main()
