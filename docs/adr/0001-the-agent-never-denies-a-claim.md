# The agent never denies a claim

Triage has three outcomes: APPROVE, REVIEW and ESCALATE_SIU. There is no REJECT, and an adjuster in REVIEW can only choose APPROVE or ESCALATE_SIU. In US claims practice, suspected fraud is referred to the SIU rather than denied. A denial needs "a reasonable investigation" and a written explanation of its basis ([NAIC Model #900](https://content.naic.org/sites/default/files/model-law-900.pdf) §4F, §4L). Automated, red-flag-based referrals are a normal input to the SIU ([10 CCR 2698.36(c)](https://www.law.cornell.edu/regulations/california/10-CCR-2698.36)). An automatic REJECT on a score would be an automatic denial with no investigation, which is exactly what those rules guard against.

## Considered Options

- Keep REJECT and explain it in a footnote. Rejected because the code would still model a denial.
- REFER_SIU or HIGH_RISK as the name of the top outcome. ESCALATE_SIU was chosen instead.
