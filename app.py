"""
app.py - web UI for the extractor.

    python app.py                         # real model: Qwen2.5-1.5B + your adapter in outputs/adapter
    python app.py --share                 # also create a public link (Colab); never paste real personal data then
    python app.py --fake                  # UI preview only, no model download (answers are NOT real)
"""
import argparse, json, os, re
import gradio as gr
from schemas import SCHEMAS, build_prompt
from metrics import parse_json
from grounding import ground, is_supported

DOC_TYPES = {
    "Bank / UPI SMS  (tested the most)": ("upi_sms", "main"),
    "GST invoice, plain text  (lightly tested)": ("gst_invoice", "light"),
    "Address  (lightly tested)": ("address", "light"),
    "Job posting  (lightly tested)": ("job_posting", "light"),
    "Electricity bill  (experimental: unseen type)": ("utility_bill", "experimental"),
    "Train ticket  (experimental: unseen type)": ("train_ticket", "experimental"),
}
LEVEL_NOTE = {
    "main": "",
    "light": "Lightly tested: only a handful of messages of this type were checked. Do not rely on it yet.",
    "experimental": "Experimental: the model never trained on this type. About 85% of synthetic test documents were fully correct; "
                    "names and providers are often missed.",
    "custom": "Custom schema: the model has never seen your fields; treat the answer as a rough guess.",
}
B, G, A, J, U, T = (list(DOC_TYPES)[i] for i in range(6))
EXAMPLES = [
    [B, "Rs.499.00 debited from A/c XX1234 on 03-Nov-26 to SWIGGY. UPI Ref 409381772211."],
    [B, "Rs.1,25,000 credited to A/c XX3012 on 01-Dec-26 by salary credit from TCS LTD. Avl Bal Rs.2,40,115.75"],
    [B, "Aapke A/c XX9087 mein Rs 2,500 credit hue 12/11/2026 ko. Ramesh Kumar. Bachi hui rashi Rs.18,400.50"],
    [B, "UPI txn alert: INR 1,00,000 sent to Mr. Anil Verma (anil.verma@oksbi) from A/c ending 5521. Ref: 327718905512. Not you? Call 1800-XXX-XXXX"],
    [B, "Rs 640 paid to Gupta general store on 22nd Nov from A/c XX7421"],
    [B, "Cash withdrawal of Rs.5000 at Kotak ATM Indiranagar using A/c XX2209 on 06/12/2026."],
    [B, "698141 is OTP for your Myntra login. Valid for 10 mins. Do not share it with anyone."],
    [B, "Hey, you've got Rs.800 OFF! Use code PINK800 only on Ajio. Hurry, ends tonight."],
    [G, "TAX INVOICE\nMehta Electricals\nGSTIN: 27ABCPM1234F1Z5\nInv No: ME/2026/0042  Date: 05-12-2026\nTaxable Value: 10,000.00\nCGST @9%: 900.00\nSGST @9%: 900.00\nTotal: 11,800.00"],
    [A, "B-203, Lake View Road, Opp. Govt School, Salt Lake, Kolkata, West Bengal 700091"],
    [J, "Wanted: Backend Developer at Zoho, Chennai. 3-5 yrs. CTC 8 to 14 LPA. Python / Django / SQL"],
    [U, "MSEDCL Electricity Bill. Consumer No 170012345678. Units: 245. Amount due Rs 2,310.50. Pay before 20/12/2026"],
    [T, "IRCTC E-ticket. PNR 4521896307. Passenger: Anita Rao. Pune Jn to Nagpur. Journey date 25-12-2026. Fare Rs 1,250"],
]


def make_predictor(a):
    if a.fake:
        def fake(schema, prompt):          # UI preview only
            amt = re.search(r"(?:Rs\.?|INR|₹)\s?([\d,]+(?:\.\d+)?)", prompt.split("### Document")[1])
            out = {k: None for k in schema}
            if "amount_inr" in out and amt: out["amount_inr"] = float(amt.group(1).replace(",", ""))
            return json.dumps(out)
        return fake
    from modeling import load_model, generate
    tok, model, device = load_model(a.model, a.adapter)
    return lambda schema, prompt: generate(tok, model, device, prompt)


def build_ui(predict, fake=False):
    def run_extract(doc_label, text, custom_schema, check):
        text = (text or "").strip()
        if not text:
            return "Paste a message first.", {}, []
        schema_name, level = DOC_TYPES[doc_label]
        schema = SCHEMAS[schema_name]
        notes = []
        if (custom_schema or "").strip():
            try:
                schema = json.loads(custom_schema); level = "custom"
                if not isinstance(schema, dict) or not all(isinstance(v, str) for v in schema.values()):
                    return "The custom schema must be a JSON object like {\"field\": \"string or null\"}.", {}, []
            except json.JSONDecodeError:
                return "The custom schema is not valid JSON.", {}, []
        if LEVEL_NOTE[level]: notes.append(LEVEL_NOTE[level])
        if re.search(r"[\u0900-\u0DFF]", text):
            notes.append("This text contains an Indian-language script. The model only saw English and Hinglish written in Latin letters, so results are unreliable.")
        if len(text) > 1500:
            notes.append("This is much longer than the messages the model was trained on, so results may be unreliable.")
        if fake:
            notes.append("FAKE MODEL: this is a UI preview, the answers are not real.")
        raw = predict(schema, build_prompt(schema, text))
        pred = parse_json(raw)
        if pred is None:
            return "\n\n".join(notes + ["The model did not return valid JSON:\n\n" + raw]), {}, []
        removed = {}
        clean = {k: pred.get(k) for k in schema}
        if check:
            clean, removed = ground(pred, schema, text)
        rows = []
        for k, desc in schema.items():
            v = clean[k]
            if k in removed:
                status = f"removed: the model said {removed[k]!r}, which is not written in the message"
            elif v is None:
                status = "not in the message (null)"
            elif desc.startswith("one of"):
                status = "inferred from the wording"
            elif is_supported(v, desc, text):
                status = "found in the message"
            else:
                status = "NOT found in the message: check this value"
            rows.append([k, "" if v is None else json.dumps(v, ensure_ascii=False), status])
        if removed:
            notes.append(f"{len(removed)} value(s) were removed because they are not written in the message.")
        return "\n\n".join("- " + n for n in notes) if notes else "No warnings.", clean, rows

    here = os.path.dirname(os.path.abspath(__file__))
    supported = open(os.path.join(here, "SUPPORTED.md"), encoding="utf-8").read() if os.path.exists(os.path.join(here, "SUPPORTED.md")) else "See SUPPORTED.md"
    with gr.Blocks(title="Indian Document Extractor") as demo:
        gr.Markdown("# Indian Document Extractor\nTurns a message into clean JSON. Best on **Indian bank and UPI SMS**; "
                    "see the second tab for exactly what it works on. Do not paste real personal data if you share this app.")
        with gr.Tabs():
            with gr.TabItem("Extract"):
                doc = gr.Dropdown(list(DOC_TYPES), value=B, label="Document type")
                text = gr.Textbox(label="Message text", lines=7, placeholder="Paste the message here (text only: no images or PDFs)")
                check = gr.Checkbox(value=True, label="Check each value against the message and remove anything that is not written in it (recommended)")
                with gr.Accordion("Advanced: custom schema (the model has not seen your fields)", open=False):
                    custom = gr.Textbox(label='JSON, e.g. {"customer_name": "string or null", "order_id": "string or null"}', lines=3)
                btn = gr.Button("Extract", variant="primary")
                warn = gr.Markdown()
                with gr.Row():
                    out_json = gr.JSON(label="Extracted JSON")
                    out_tab = gr.Dataframe(headers=["field", "value", "check"], label="Fields", interactive=False, wrap=True)
                btn.click(run_extract, [doc, text, custom, check], [warn, out_json, out_tab], api_name="extract")
                gr.Examples(examples=EXAMPLES, inputs=[doc, text], label="Examples (click one, then Extract)")
            with gr.TabItem("What it works on"):
                gr.Markdown(supported)
    return demo


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="Qwen/Qwen2.5-1.5B-Instruct")
    ap.add_argument("--adapter", default=os.environ.get("ADAPTER", "outputs/adapter"), help="local folder or Hugging Face repo id of the LoRA adapter")
    ap.add_argument("--share", action="store_true", help="create a public link (needed on Colab)")
    ap.add_argument("--fake", action="store_true", help="UI preview without a model")
    a = ap.parse_args()
    build_ui(make_predictor(a), fake=a.fake).launch(share=a.share)
