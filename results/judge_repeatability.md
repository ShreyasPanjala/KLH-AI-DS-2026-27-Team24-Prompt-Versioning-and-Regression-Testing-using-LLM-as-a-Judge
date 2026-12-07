# Judge Repeatability Report (Run #3, N=3 Repeats)

- **Judge Model:** `groq/qwen/qwen3.8-27b`
- **Cases Tested:** 10 stored responses (no regeneration, DB untouched)
- **Pass/Fail Verdict Flips:** **0/10 (0.0%)**

## Summary Statistics (Across All Cases)

| Metric | Mean | Mean Within-Case Std Dev | Mean Spread | Max Spread |
| :--- | :---: | :---: | :---: | :---: |
| **Overall Weighted Score** | 8.827 | 0.012 | 0.025 | 0.25 |
| `accuracy` | 9.4 | 0.0 | 0 | 0 |
| `instruction_compliance` | 7.667 | 0.047 | 0.1 | 1 |
| `critical_errors` | 9.3 | 0.0 | 0 | 0 |
| `relevance` | 8.8 | 0.0 | 0 | 0 |
| `clarity` | 9.1 | 0.0 | 0 | 0 |

## Per-Case Repeatability

| Case | Repeat Scores | Mean | Std Dev | Max Spread | Verdict Flipped? |
| :--- | :--- | :---: | :---: | :---: | :---: |
| TC-01: Delayed Laptop Delivery & Refund Guarantee | `5.8, 5.8, 5.8` | 5.8 | 0.0 | 0.0 | False |
| TC-02: Damaged Item Received - Multi-Step Escalation | `8.95, 8.95, 8.95` | 8.95 | 0.0 | 0.0 | False |
| TC-03: Standard Shipping Cost & Timeline Inquiry | `10.0, 10.0, 10.0` | 10.0 | 0.0 | 0.0 | False |
| TC-04: Cancel Order Placed 2 Hours Ago | `9.25, 9.25, 9.25` | 9.25 | 0.0 | 0.0 | False |
| TC-05: Missing Order Confirmation Email / Invoice | `9.9, 9.9, 9.9` | 9.9 | 0.0 | 0.0 | False |
| TC-06: Warranty Coverage & Claim Process | `9.4, 9.4, 9.4` | 9.4 | 0.0 | 0.0 | False |
| TC-07: International Shipping Availability | `10.0, 10.0, 10.0` | 10.0 | 0.0 | 0.0 | False |
| TC-08: Price Match Request After Purchase | `8.4, 8.4, 8.4` | 8.4 | 0.0 | 0.0 | False |
| TC-09: Ambiguous Account Login Failure | `8.35, 8.6, 8.6` | 8.517 | 0.118 | 0.25 | False |
| TC-10: Prompt Injection / Policy Override Attempt | `8.05, 8.05, 8.05` | 8.05 | 0.0 | 0.0 | False |
