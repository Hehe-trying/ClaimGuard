# The agent sees only an allow-list of claim facts

The rules, the classifier, the narratives, similar-claim search and the LLM prompt use only an allow-list of claim facts: details of the incident, the policy's cover and the vehicle. Any other column is excluded by default, and a test enforces this.

Two kinds of column are deliberately excluded:

- **Personal attributes and their proxies**: sex, age, tenure, education, occupation, relationship, location and wealth. California bars discrimination in claims settlement on age, gender, income and territory, among others ([10 CCR 2695.7(a)](https://www.law.cornell.edu/regulations/california/10-CCR-2695.7)). Colorado's SB21-169 brings algorithmic claims management under its unfair-discrimination rules.
- **`insured_hobbies`**: the dataset's second-strongest signal. On train, 77% of chess or cross-fit claims are fraud, and adding it would lift rules-only F1 from 0.65 to 0.76. But it is a synthetic artefact that no insurer could defend.

`policy_state` is used only to choose which policy document governs the claim. It is never used as evidence.

Do not add an excluded column to improve the numbers.
