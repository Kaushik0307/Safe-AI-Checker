# Reviewer examples

1. Download a reference document and open [Groundcheck](https://safe-ai-checker.vercel.app/).
2. Choose **Upload document** and select the reference file. Paste the paired answer file into **AI answer**, leaving the three sentences in order.
3. Keep **Automatic** mode and choose **Check claims**. Compare the claim cards with the key below. Open the source excerpts and choose **Locate in source** to highlight the evidence.

| Reference | Text to paste |
| --- | --- |
| [Excel incident register](incident-register.xlsx) | [Incident answer](incident-answer.txt) |
| [PDF résumé](sample-resume.pdf) | [Résumé answer](resume-answer.txt) |
| [PNG support agent guide](support-agent-guide.png) | [Support agent answer](support-agent-answer.txt) |

## Verdict key

| Reference | Claim | Expected verdict | Evidence |
| --- | --- | --- | --- |
| Excel | Expired SSL certificate | Insufficient evidence | The Root cause cell for INC-104 is blank. |
| Excel | P1 severity | Contradicted | Incident register, row 7 lists P0 for INC-108. |
| Excel | 30-minute resolution | Supported | Incident register, row 6 lists 30 minutes for INC-104. |
| PDF | Riverside campus | Supported | Page 1, Education lists Northbridge University Riverside. |
| PDF | Harbor campus | Contradicted | Page 1, the Education entry lists Riverside for the same university. |
| PDF | NGINX proficiency | Insufficient evidence | Technical Skills has no NGINX entry. |
| PNG | Ability to issue refunds | Contradicted | Practice project says the agent cannot issue refunds. |
| PNG | Threefold cost | Insufficient evidence | The guide gives no cost comparison. |
| PNG | Choosing a bounded agent | Supported | The section on bounded agents says they suit requests that need different evidence. |

**Insufficient evidence** means the reference did not establish the claim. Each example contains one contradicted claim, so each full answer has an overall verdict of **Contradicted**.

The assignment author supplied the original test cases. Codex prepared these fictional reference documents and adapted the claims for public review.
