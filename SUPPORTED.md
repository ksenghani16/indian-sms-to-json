# What this tool works on (and what it does not)

Be specific when you describe this project. This page lists exactly which messages were tested, with the numbers, and what is **not** supported.
All scores are for the final model (v4: Qwen2.5-1.5B-Instruct + LoRA). Scores come from small test sets, so read them as evidence, not guarantees.

## Works well (tested the most): Indian bank and UPI SMS

**Fields returned:** `amount_inr`, `direction` (debited or credited), `account_last4`, `counterparty`, `date`, `upi_ref`, `balance_inr`. Any field not written in the message is `null`.

**Message styles it handled in tests**

| Style | Example (shortened) |
|---|---|
| UPI debit or credit with a reference | `Rs.499.00 debited from A/c XX1234 on 03-Nov-26 to SWIGGY. UPI Ref 409381772211.` |
| "Sent / received" wording | `Sent Rs.2301.00 From Federal Bank A/C *4252 To Yulu Bikes On 02/02/24 Ref 316791526256` |
| Salary and bank credits with a balance | `Rs.1,25,000 credited to A/c XX3012 on 01-Dec-26 ... Avl Bal Rs.2,40,115.75` |
| Hinglish | `Aapke A/c XX9087 mein Rs 2,500 credit hue 12/11/2026 ko. Ramesh Kumar.` |
| Card spends | `Rs 349 spent on your card ending 4410 at AMAZON on 5 Nov 2026` |
| ATM withdrawals and loan EMI debits | tested on the public set (the ATM location counts as the counterparty; for EMIs the lender's name) |
| Amounts | `Rs.`, `INR`, `₹` prefixes; lakh formatting (`1,25,000`); amounts with or without decimals |
| Dates | `03-Nov-26`, `12/11/2026`, `5 Nov 2026`, `Jan 27, 2022`, `20Jan24`, `2026-07-09`, read **day first** |

**Results:** 97.1% of 68 third-party synthetic SMS fully correct (40 transactions: 39 correct); 93% of 70 hand-written and real messages (base model: 10% and 20%).
The third-party set is synthetic and became a development set for v4, so treat 97.1% as optimistic.

## Works well: messages that are NOT transactions (it should return nothing)

One-time passwords, promotions and discount codes, delivery codes, spam and phishing, KYC alerts, due-date reminders, autopay or subscription notices, missed-call notices.
The correct answer is all `null`, even if the message mentions an amount, a date or an account number.

**Results:** 27 of 28 non-transaction messages correct on the public set; 18 of 20 on real SMS from a phone (both misses are debatable labels).

## Lightly tested (a handful of messages each): do not rely on it yet

| Type | Fields | Tested on |
|---|---|---|
| GST invoice, plain text | seller name and GSTIN, buyer GSTIN, invoice number and date, taxable value, CGST, SGST, IGST, total | 4 hand-written invoices |
| Address | house number, street, landmark, locality, city, state, pincode | 5 hand-written addresses |
| Job posting | title, company, location, experience range (years), salary range (LPA), skills | 5 hand-written posts |

These were all correct in the v3 hand-written check, but the samples are tiny, and no real invoice, address or job post at scale has been tested.

## Experimental: types the model never trained on

Electricity bills and train tickets. About **85% of 200 synthetic documents fully correct** (base model 77%).
Passenger names on tickets are missed in about 1 in 13 documents, and bill providers in about 1 in 25.

## Not supported or not tested

- **Images, scans, PDFs.** Text only. There is no OCR.
- **Indian-language scripts** (Devanagari, Tamil and so on). Only English and Hinglish written in Latin letters were used.
- **More than one transaction in one message.** The output is a single record.
- **Invoice line items.** Only the totals and header fields are extracted.
- **Refunds, reversals, wallet top-ups, cashback.** No labeling rule was chosen, so results are unreliable.
- **Foreign currency**, `mm/dd/yyyy` dates, and relative dates ("today", "yesterday"): not supported. Dates without a year return `null` by design.
- **Long documents.** Training used short messages (a few lines).
- **Real bank volumes.** Only 1 of the 20 real messages is an actual bank transaction.

## Known mistakes (real examples)

- An NEFT credit returned `NEFT` as the counterparty instead of the company's name.
- A payment where the bank's name was returned as the counterparty instead of the merchant.
- An autopay "Mandate Set" notice: fields were extracted although it is not a transaction.
- v4 got two direction phrasings wrong that v3 got right ("...ko bheje", "UPI payment of Rs 20 ... was successful").

## The "check against the message" option in the app

After the model answers, each value is checked against the text. A value is removed (set to `null`) if it is not written in the message: a date without its year, a number that does not appear, a name that does not appear.
On all saved results this removed only wrong values and never a correct one (it fixed 3 invented dates for v3 and changed nothing for v4 on the hand-written and public sets).
