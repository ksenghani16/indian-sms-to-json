"""
schemas.py - defines WHAT we want to extract from each document type.

A schema is a dict:  field_name -> short description of the expected value.
The schema is pasted INTO the prompt, so one model can handle many document
types. We keep some schemas out of training ("held-out") to test whether the
model really learned the skill of extraction instead of memorising templates.
"""
import json

SCHEMAS = {
    # ---------- schemas the model is TRAINED on ----------
    "upi_sms": {
        "amount_inr": "number or null",
        "direction": "one of: debited, credited, or null",
        "account_last4": "string or null",
        "counterparty": "string or null",
        "date": "date YYYY-MM-DD or null",
        "upi_ref": "string or null",
        "balance_inr": "number or null",
    },
    "gst_invoice": {
        "seller_name": "string or null",
        "seller_gstin": "string or null",
        "buyer_gstin": "string or null",
        "invoice_number": "string or null",
        "invoice_date": "date YYYY-MM-DD or null",
        "taxable_value": "number or null",
        "cgst": "number or null",
        "sgst": "number or null",
        "igst": "number or null",
        "total_amount": "number or null",
    },
    "address": {
        "house_no": "string or null",
        "street": "string or null",
        "landmark": "string or null",
        "locality": "string or null",
        "city": "string or null",
        "state": "string or null",
        "pincode": "string or null",
    },
    "job_posting": {
        "job_title": "string or null",
        "company": "string or null",
        "location": "string or null",
        "experience_min_years": "number or null",
        "experience_max_years": "number or null",
        "salary_min_lpa": "number or null",
        "salary_max_lpa": "number or null",
        "skills": "list of strings or null",
    },
    # ---------- HELD-OUT schemas: never used in training ----------
    "utility_bill": {
        "provider": "string or null",
        "consumer_number": "string or null",
        "units_consumed": "number or null",
        "amount_due": "number or null",
        "due_date": "date YYYY-MM-DD or null",
    },
    "train_ticket": {
        "pnr": "string or null",
        "passenger_name": "string or null",
        "from_station": "string or null",
        "to_station": "string or null",
        "travel_date": "date YYYY-MM-DD or null",
        "fare": "number or null",
    },
}

TRAIN_SCHEMAS = ["upi_sms", "gst_invoice", "address", "job_posting"]
HELDOUT_SCHEMAS = ["utility_bill", "train_ticket"]


def build_prompt(schema: dict, document: str) -> str:
    """The exact text the model sees. Training and testing MUST use this same function."""
    return (
        "Extract the fields below from the document. "
        "Use null for any field that is not stated in the document. "
        "Never guess or invent a value. Return only JSON.\n"
        "### Schema\n" + json.dumps(schema, ensure_ascii=False) + "\n"
        "### Document\n" + document + "\n"
        "### JSON\n"
    )
