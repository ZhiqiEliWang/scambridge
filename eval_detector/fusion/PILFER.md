# PILFER composition protocol (Table 10)

Section 4.4.2 and Appendix H describe the PILFER and Phishpedia experiments.

**Which emails the script uses.** Tables 10 and 17 in the paper use 6,353 emails. The released `email_scores.jsonl` contains the separate scoring run described in the caption of Table 18. The script uses its 6,376 scored emails for all three tables. This changes some results. For example, calibrated ScamBridge recall at 1% FPR is .158 in the script and .008 in Table 10. Fusion F1 is .960 in the script and .961 in Table 10.

**PILFER implementation.** PILFER (Fette et al., 2007) is a random forest over ten features drawn from an email's links and markup. We implement eight of them:

1. IP-based URLs
2. non-matching URLs, whose anchor text names one registrable domain while the `href` targets another
3. "here"-style links
4. HTML email
5. number of links
6. number of distinct registrable domains
7. maximum dots in a link host
8. presence of JavaScript

Links come from both `href` attributes and bare URLs, with domains reduced to registrable form using the public suffix list. As in the original design, the random forest has 300 trees and minimum leaf size 2.

**Omitted features.** The remaining two are the age of linked-to domains and the SpamAssassin score. Both depend on WHOIS lookups and rules from collection time, and querying WHOIS today largely identifies which corpus a message came from. Both omissions weaken PILFER, not ScamBridge, so the fusion gain in Table 10 is an upper bound.

**Corpus.** Following PILFER's evaluation setting:

- Phishing messages come from the Nazario corpus (`phishing0`–`phishing2`, matching the era of the ham).
- Legitimate messages come from the SpamAssassin public corpus (`easy_ham`, `easy_ham_2`, and `hard_ham`).

PILFER's features are extracted from the full message, while ScamBridge receives the subject line plus the de-tagged body, truncated to 6,000 characters. The original PILFER run retained 2,241 phishing, 3,868 `easy_ham` and 244 `hard_ham` messages. The released run includes 2,251 phishing, 3,875 `easy_ham` and 250 `hard_ham` messages. We keep `hard_ham` as a separate stratum of legitimate commercial mail resembling phishing (67% HTML, 52 links per message).

**Campaign-aware splitting.** Phishing corpora are dominated by campaigns: 48.5% of Nazario messages share a normalized 400-character prefix with another message, in clusters of up to 35 near-identical copies. To keep near-duplicates out of both training and test sets, we cluster messages by this prefix and use group-aware stratified 5-fold cross-validation.

**Content score and fusion.** ScamBridge emits a hard label and nine binary PT indicators. Fusion needs a continuous score, so a logistic regression over these ten values gives a calibrated content probability p̃_C. The head reads ScamBridge's output without modifying the model, and the raw label in Table 10 is what ScamBridge produces at deployment. The ten binary inputs give the head a limited set of possible scores, which makes recall at 1% FPR sensitive to tied scores. PILFER adds a finer-grained signal.

Both arms are isotonically calibrated and combined in logit space:

    p_F = σ(β_0 + β_C · logit(p̃_C) + β_T · logit(p̃_T)),

where p̃_T is PILFER's calibrated probability, with non-negative weights on the two scores. The same protocol fuses the Phishpedia-based checker (Appendix H, Table 18).

Out-of-fold scores come from the group-aware split above. The calibrators and fusion coefficients are fit inside a second, decorrelated group-aware partition, so no parameter is fit on scores from a model that had seen the scored message.

The content arm is the Qwen3-1.7B student trained on PsyScam, Romance, and EPhishLLM; no email from this corpus is in its training data.
