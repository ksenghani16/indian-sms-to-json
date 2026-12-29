# Labeling rules (used for the training data and for every hand-written test message)

Write the correct answer by these rules, before looking at what the model says.

| Field / case | Rule |
|---|---|
| `null` | Anything not stated in the message is `null`. Never guess. |
| Non-transaction messages | OTPs, promotions, delivery codes, spam, due-date reminders, autopay or subscription notices, KYC alerts: **all fields null**, even if they contain amounts, dates or account digits. |
| `amount_inr` | The amount of the debit or credit, as a number (`1,25,000` becomes `125000`). |
| `direction` | `debited` for money out (paid, sent, spent, withdrawn, EMI collected), `credited` for money in. Null if the message does not say. |
| `account_last4` | The last four digits of the account or card mentioned, as a string. Null if none is given. |
| `counterparty` | The name of who was paid or who paid. Remove personal titles (Mr., Ms.) and the UPI ID. Keep business prefixes such as `M/S` as written. |
| ATM withdrawals | The ATM location is the counterparty (`SBI ATM MG Road`). |
| Loan EMI debits | The lender's name, without the word "loan" (`HDFC Bank`, not `HDFC Bank loan`). |
| `date` | Only when the **full date including the year** is written. It is read day first (`12/11/2026` is 12 November 2026) and returned as `YYYY-MM-DD`. A date with no year (`22nd Nov`, `Dec 12`) is **null**. Relative dates (`Today`, `Yesterday`) are null. |
| `upi_ref` | The transaction's reference number, **whatever its label is called** (UPI Ref, UTR, RRN, TID, Txn ID, Ref No), as the bare number without the label (`UTR 766744368` becomes `766744368`). Masked references (`xxxx123`) are null. |
| `balance_inr` | The balance after the transaction, as a number. |
| Refunds, reversals, wallet top-ups, cashback | Not decided yet. Leave them out of scored test sets until a rule is chosen. |
