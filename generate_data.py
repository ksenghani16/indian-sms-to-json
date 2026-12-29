"""
generate_data.py - builds the synthetic dataset.

For every example we:
  1. invent fake values (names, amounts, dates ...)
  2. RANDOMLY LEAVE SOME FIELDS OUT of the document (their correct answer is null)
  3. write the remaining values into a document using a random template
  4. optionally add noise (typos, OCR errors, odd line breaks)

Missing fields matter: a model that never sees a missing date or account
number learns to invent one. Every field can be missing in this version.

Run:  python generate_data.py --n_train 3000
"""
import argparse, datetime, json, os, random, re
from faker import Faker
from schemas import SCHEMAS, TRAIN_SCHEMAS, HELDOUT_SCHEMAS, build_prompt
from noise import add_noise

# ---------------------------------------------------------------- pools
MERCHANTS = ["SWIGGY", "ZOMATO", "AMAZON PAY", "BIGBASKET", "IRCTC", "UBER INDIA",
             "RELIANCE SMART", "DMART", "APOLLO PHARMACY", "BOOKMYSHOW", "OLA CABS"]
CITY_STATE = [("Mumbai", "Maharashtra"), ("Pune", "Maharashtra"), ("New Delhi", "Delhi"),
              ("Bengaluru", "Karnataka"), ("Chennai", "Tamil Nadu"), ("Hyderabad", "Telangana"),
              ("Kolkata", "West Bengal"), ("Ahmedabad", "Gujarat"), ("Jaipur", "Rajasthan"),
              ("Lucknow", "Uttar Pradesh"), ("Kochi", "Kerala"), ("Nagpur", "Maharashtra")]
STREETS = ["MG Road", "Station Road", "Linking Road", "Gandhi Nagar Main Road", "12th Cross",
           "Temple Street", "Nehru Marg", "Park Avenue Road", "Residency Road", "Lake View Road"]
LOCALITIES = ["Andheri West", "Koramangala", "Kothrud", "Salt Lake", "Banjara Hills", "Adyar",
              "Vastrapur", "Malviya Nagar", "Gomti Nagar", "Indiranagar", "Dadar East", "Viman Nagar"]
LANDMARKS = ["Near Shiv Mandir", "Opp. City Mall", "Behind SBI Bank", "Near Ganesh Temple",
             "Next to Metro Station", "Near Hanuman Chowk", "Opp. Govt School"]
JOB_TITLES = ["Software Engineer", "Data Analyst", "Backend Developer", "QA Engineer",
              "DevOps Engineer", "Machine Learning Engineer", "Business Analyst", "UI Designer"]
SKILLS = ["Python", "Java", "SQL", "React", "AWS", "Docker", "Excel", "Tableau", "Kubernetes",
          "Node.js", "Django", "PyTorch", "Git", "Power BI"]
PROVIDERS = ["MSEDCL", "BESCOM", "Tata Power", "Adani Electricity", "TNEB", "BSES Rajdhani"]
STATIONS = ["Pune Jn", "Mumbai CSMT", "New Delhi", "Howrah Jn", "Chennai Central", "Nagpur",
            "Bhopal Jn", "Secunderabad Jn", "Jaipur", "Ahmedabad Jn", "Lucknow NR"]
STATE_CODES = ["27", "29", "07", "33", "36", "19", "24", "08", "09", "32"]
# Informal payees (v3). Deliberately NOT the words used in the hand-written probe messages
# (chai wala, tea stall, bhelpuri stall, flower seller, ...) so the test stays honest.
INFORMAL = ["kirana store", "sabzi wala", "dudh wala", "paan shop", "laundry wala",
            "mobile recharge shop", "tailor Imran", "auto driver"]
# v4: ATM and loan-EMI debits. Names deliberately differ from the third-party public test set.
ATM_NAMES = ["Axis Bank ATM Koramangala", "ICICI Bank ATM Baner", "PNB ATM Sector 21", "Canara Bank ATM Station Road",
             "Kotak ATM Indiranagar", "SBI ATM Gandhi Nagar", "HDFC Bank ATM Salt Lake", "BoB ATM Vastrapur"]
LENDERS = ["Bajaj Finance", "Tata Capital", "L&T Finance", "Axis Bank", "SBI", "Kotak Mahindra Bank", "IDFC First Bank", "HDFC Bank"]
UPI_TAILS = ["", "", "", " Not you? Call 1800-XXX-XXXX",
             " If not done by you, call 1800 123 4567 immediately.", " -Team SBI"]


# ---------------------------------------------------------------- helpers
def choose_drop(rng, probs, min_drop=0):
    """Pick which fields are MISSING from this document. probs = {field: chance}."""
    drop = {f for f, p in probs.items() if rng.random() < p}
    spare = [f for f in probs if f not in drop]
    rng.shuffle(spare)
    while len(drop) < min_drop and spare:
        drop.add(spare.pop())
    return drop


def link(drop, a, b):
    """Two fields that always appear together (e.g. min/max of a range)."""
    if a in drop or b in drop:
        drop.update([a, b])


def inr(x: float) -> str:
    """1234567.5 -> '12,34,567.50' (Indian digit grouping)."""
    whole, frac = f"{x:.2f}".split(".")
    if len(whole) > 3:
        head, tail, groups = whole[:-3], whole[-3:], []
        while len(head) > 2:
            groups.insert(0, head[-2:]); head = head[:-2]
        if head:
            groups.insert(0, head)
        whole = ",".join(groups + [tail])
    return f"{whole}.{frac}"


def money(rng, x: float) -> str:
    if float(x).is_integer() and rng.random() < 0.5:
        return str(int(x)) if rng.random() < 0.5 else inr(x)[:-3]
    return inr(x) if rng.random() < 0.5 else f"{x:.2f}"


def rand_amount(rng):
    x = rng.choice([rng.uniform(10, 999), rng.uniform(1000, 99999), rng.uniform(100000, 500000),
                    rng.uniform(500000, 9999999)])
    return float(round(x)) if rng.random() < 0.4 else round(x, 2)


def rand_date(rng):
    return datetime.date(2024, 1, 1) + datetime.timedelta(days=rng.randint(0, 1000))


def ordinal(n: int) -> str:
    return f"{n}{'th' if 10 <= n % 100 <= 20 else {1: 'st', 2: 'nd', 3: 'rd'}.get(n % 10, 'th')}"


def fmt_date(rng, d: datetime.date) -> str:
    style = rng.randint(0, 4)
    if style == 4:
        return f"{d.day} {d.strftime('%b %Y')}"
    return d.strftime(["%d-%b-%y", "%d/%m/%Y", "%d-%m-%Y", "%d-%m-%y"][style])


def gstin(rng) -> str:
    """Well-formed but FAKE GSTIN."""
    L, D = "ABCDEFGHJKLMNPRSTUVWXYZ", "0123456789"
    pan = "".join(rng.choice(L) for _ in range(5)) + "".join(rng.choice(D) for _ in range(4)) + rng.choice(L)
    return rng.choice(STATE_CODES) + pan + str(rng.randint(1, 9)) + "Z" + rng.choice(D + L)


def company(rng, fake):
    return f"{fake.last_name()} {rng.choice(['Traders', 'Enterprises', 'Industries', '& Sons', 'Solutions'])}"


def vpa_for(rng, name):
    words = [re.sub(r"[^a-z]", "", w.lower()) for w in name.split()]
    words = [w for w in words if w] or ["user"]
    return ".".join(words[:2]) + "@" + rng.choice(["oksbi", "okhdfcbank", "ybl", "paytm"])


def nulls(gold, drop):
    return {k: (None if k in drop else v) for k, v in gold.items()}


# ---------------------------------------------------- non-transaction messages (v3)
# OTPs, promotions, delivery codes, spam. The right answer is ALL null for any schema.
# Brands/services deliberately differ from the hand-written test messages.
NEG_SERVICES = ["Myntra", "Zepto", "Paytm", "PhonePe", "IRCTC", "Ola", "Flipkart", "Airtel",
                "Amazon", "LinkedIn", "Coursera", "Hotstar"]
NEG_BRANDS = ["Myntra", "Ajio", "Lenskart", "Pepperfry", "Domino's", "FirstCry", "MakeMyTrip", "Croma"]


def gen_non_transaction(rng):
    svc, brand = rng.choice(NEG_SERVICES), rng.choice(NEG_BRANDS)
    slug = re.sub(r"[^a-z]", "", brand.lower())
    otp = str(rng.randint(100000, 999999)) if rng.random() < 0.7 else str(rng.randint(1000, 9999))
    mins = rng.choice([5, 10, 15, 30])
    code = "".join(rng.choice("ABCDEFGHJKLMNPQRSTUVWXYZ") for _ in range(4)) + str(rng.choice([10, 15, 20, 25, 30, 50, 100]))
    fam = rng.randint(0, 7)
    due = rand_date(rng)
    due_s = rng.choice([due.strftime('%d-%b'), f"{due.day} {due.strftime('%b')}", fmt_date(rng, due)])
    amt = rng.randint(500, 99999); acct4 = f"{rng.randint(0, 9999):04d}"
    if fam == 0:       # one-time passwords
        return rng.choice([
            f"{otp} is your one time password for {svc}. It is valid for {mins} minutes. Never share it with anyone.",
            f"Use code {otp} to verify your {svc} login. Valid for {mins} mins. Do not disclose to anyone.",
            f"Dear user, the OTP for {svc} is {otp}. Do not share this with anyone. -{svc}",
            f"Your {svc} verification code is {otp}. Expires in {mins} minutes."])
    if fam == 1:       # promotions (some contain amounts: hard negatives)
        pct = rng.choice([10, 15, 20, 25, 30, 40, 50, 60]); off = rng.choice([100, 150, 200, 250, 300, 500, 750, 1000])
        minv = off * rng.choice([2, 3, 4, 5])
        return rng.choice([
            f"Mega sale at {brand}! Flat {pct}% off on all orders. Use code {code}. Offer ends tonight. T&C apply.",
            f"Get Rs.{off} OFF on orders above Rs.{minv} at {brand}. Use code {code}. Shop now: https://{slug}.in/offer",
            f"{brand}: Save up to {pct}% + Rs.{off} cashback this weekend only! Code: {code}",
            f"Hurry! {brand} End of Season Sale is live. Extra {pct}% off with {code}. Visit https://{slug}.in"])
    if fam == 2:       # delivery updates and codes
        order = str(rng.randint(10**9, 10**14))
        return rng.choice([
            f"Your {brand} order #{order} is out for delivery. Please share code {rng.randint(1000, 9999)} with the delivery partner.",
            f"Order {order} from {brand} has been shipped and will arrive by tomorrow. Track: https://{slug}.in/t/{code.lower()}",
            f"Delivery code {rng.randint(1000, 9999)} for your {brand} order {order}. Share it only after checking your items."])
    if fam == 3:       # spam / phishing
        amt = rng.choice([25000, 50000, 100000, 500000])
        return rng.choice([
            f"Congratulations! You have been selected to win Rs.{amt}. Click here to claim: http://claim-prize{rng.randint(1, 99)}.in",
            f"Dear customer, your KYC is pending. Update now to avoid account block: http://kyc-update{rng.randint(1, 99)}.co",
            f"You have won a gift voucher worth Rs.{rng.choice([500, 1000, 2000])}! Claim today: http://gift{rng.randint(1, 99)}.in/{code.lower()}"])
    if fam == 5:       # due-date reminders (an amount and a date, but no money moved)
        return rng.choice([
            f"Reminder: your loan instalment of Rs.{amt} falls due on {due_s}. Keep your account funded to avoid charges.",
            f"{svc}: bill of Rs.{amt} is payable by {due_s}. Pay now to avoid a late fee.",
            f"Your credit card payment of Rs.{amt} is due on {due_s}. Ignore this message if already paid."])
    if fam == 6:       # autopay / subscription notices
        return rng.choice([
            f"You have set up autopay of Rs.{amt} for {brand}, renewing every month. Manage it anytime in the app.",
            f"Autopay mandate created for {brand}: Rs.{amt} per month. Reply STOP to cancel.",
            f"Your {svc} subscription will renew on {due_s} at Rs.{amt}."])
    if fam == 7:       # security / KYC notices that mention account digits
        return rng.choice([
            f"Dear customer, KYC for A/c ending {acct4} is pending. Update now to avoid restrictions: http://kyc-{slug}.in",
            f"Your account {acct4} will be restricted soon. Complete verification at https://verify-{slug}.co",
            f"Security alert: a new device logged in to your A/c XX{acct4}. If this was not you, call 1800-XXX-XXXX."])
    return rng.choice([ # missed calls and notices
        f"You have a missed call from +91{rng.randint(7000000000, 9999999999)}. Call back to connect.",
        f"Thank you for shopping at {brand}. Rate your experience: https://{slug}.in/feedback",
        f"Your {svc} app has a new update. Open the app to continue."])


# ------------------------------------------------------------- generators
# Each returns (document_text, gold_json_dict, rendered_values)
# rendered_values = exact strings that appear in the document for PRESENT fields.

UPI_P = {"amount_inr": 0.06, "direction": 0.08, "account_last4": 0.25, "counterparty": 0.15,
         "date": 0.25, "upi_ref": 0.35, "balance_inr": 0.55}


def gen_upi_sms(rng, fake, min_drop=0):
    drop = choose_drop(rng, UPI_P, min_drop)
    has = lambda f: f not in drop
    kind = rng.choices(["normal", "atm", "emi"], weights=[84, 8, 8])[0]      # v4: ATM cash withdrawals, loan EMIs
    debited = True if kind != "normal" else rng.random() < 0.6
    direction = "debited" if debited else "credited"
    if kind != "normal":                       # these always state an amount and a direction; never a UPI ref
        drop.discard("amount_inr"); drop.discard("direction"); drop.add("upi_ref")
    amount = rand_amount(rng)
    if kind == "atm":                          # realistic sizes for cash withdrawals and EMIs
        amount = float(rng.choice([500, 1000, 2000, 2500, 5000, 10000, 15000, 20000, 25000, 40000]))
    elif kind == "emi":
        amount = float(rng.randint(10, 1500) * 100) if rng.random() < 0.7 else round(rng.uniform(1000, 150000), 2)
    amt_s = money(rng, amount)
    amt = (rng.choice(["Rs.", "Rs ", "Rs. ", "INR ", "₹"]) + amt_s) if has("amount_inr") else "Amount"
    last4 = f"{rng.randint(0, 9999):04d}"
    acct_fmt = rng.choice(["A/c XX{}", "A/c ending {}", "a/c *{}", "account {}", "A/c XXXX{}", "xx{}"])
    acct = acct_fmt.format(last4) if has("account_last4") else None
    person = kind == "normal" and ((not debited) or rng.random() < 0.3)
    if person:
        party = fake.name()
    elif kind == "atm":
        party = rng.choice(ATM_NAMES)                       # the ATM location counts as the counterparty
    elif kind == "emi":
        party = rng.choice(LENDERS)                         # lender name, without the word "loan"
    elif rng.random() < 0.10:
        party = f"M/S {fake.last_name().upper()} TRADERS"   # business prefix is kept as written
    else:
        party = rng.choice(MERCHANTS if rng.random() < 0.7 else INFORMAL)
    party_txt = party
    if person and rng.random() < 0.5:
        party_txt = rng.choice(["", "Mr. ", "Ms. "]) + f"{party} ({vpa_for(rng, party)})"
    if kind == "normal" and not person and rng.random() < 0.25:        # "VPA name@bank (NAME)" ordering
        party_txt = f"VPA {vpa_for(rng, party)} ({party})"
    d = rand_date(rng); d_s = fmt_date(rng, d)
    yearless = has("date") and rng.random() < 0.15
    if yearless:         # no year written -> the correct answer for date is null
        d_s = rng.choice([f"{ordinal(d.day)} {d.strftime('%b')}", f"{d.strftime('%b')} {d.day}",
                          d.strftime("%d-%b"), f"{d.day} {d.strftime('%B')}"])
    ref = str(rng.randint(10**11, 10**12 - 1))
    ref_lbl = rng.choice(["UPI Ref", "Ref No:", "Ref:", "UTR", "Txn ID", "ref: UTR", "ref: Ref",
                          "ref: Trans ID", "ref: txn id", "RRN", "TID:"])      # the answer is the bare number
    bal = float(rng.randint(100, 200000)) if rng.random() < 0.3 else round(rng.uniform(100, 200000), 2)
    bal_s = money(rng, bal)
    bal_lbl = rng.choice(["Avl Bal Rs.", "Bal: ", "Available balance INR ", "Balance: INR "])
    tail = rng.choice(UPI_TAILS)
    known = has("direction")

    style = rng.randint(0, 4)
    if kind == "atm":
        loc = f" at {party}" if has("counterparty") else " at an ATM"
        s = rng.choice([f"Cash withdrawal of {amt}{loc}", f"ATM WDL {amt}{loc}", f"{amt} withdrawn{loc}"])
        if acct: s += rng.choice([f" using {acct}", f" from {acct}"])
        if has("date"): s += f" on {d_s}"
        s += "."
        if has("balance_inr"): s += f" {bal_lbl}{bal_s}"
    elif kind == "emi":
        frm = f" from {acct}" if acct else ""
        s = rng.choice([f"Instalment of {amt} auto-debited{frm} for your {party} loan account",
                        f"{amt} paid{frm} as {party} loan EMI", f"{party} loan EMI {amt} collected{frm}"]) \
            if has("counterparty") else f"Loan EMI of {amt} auto-debited{frm}"
        if has("date"): s += f" on {d_s}"
        s += "."
        if has("balance_inr"): s += f" {bal_lbl}{bal_s}"
    elif style == 0:
        s = f"{amt} {direction} from {acct or 'your account'}" if known and debited else \
            f"{amt} {direction} to {acct or 'your account'}" if known else f"{amt} txn on {acct or 'your account'}"
        if has("date"): s += f" on {d_s}"
        if has("counterparty"):
            s += f" {'to' if debited else 'from'} {party_txt}" if known else f" with {party_txt}"
        s += "."
        if has("upi_ref"): s += f" {ref_lbl} {ref}."
        if has("balance_inr"): s += f" {bal_lbl}{bal_s}"
    elif style == 1:
        s = f"{acct or 'Your account'} {direction} for {amt}" if known else f"{acct or 'Your account'} txn for {amt}"
        if has("date"): s += f" on {d_s}"
        s += "."
        if has("counterparty"):
            s += f" {('Paid to' if debited else 'Received from') if known else 'Party:'} {party_txt}."
        if has("upi_ref"): s += f" {ref_lbl} {ref}"
        if has("balance_inr"): s += f" {bal_lbl}{bal_s}"
    elif style == 2:   # Hinglish
        a = acct or "account"
        if known:
            s = f"Aapke {a} {'se' if debited else 'mein'} {amt} {'debit' if debited else 'credit'} hue"
        else:
            s = f"Aapke {a} par {amt} ka transaction hua"
        if has("date"): s += f" {d_s} ko"
        s += "."
        if has("counterparty"): s += f" {party_txt}."
        if has("upi_ref"): s += f" {ref_lbl} {ref}."
        if has("balance_inr"): s += f" Bachi hui rashi {bal_lbl}{bal_s}"
    elif style == 3:   # "UPI txn alert" style
        verb = ("sent" if debited else "received") if known else "txn"
        s = f"UPI txn alert: {amt} {verb}"
        if has("counterparty"):
            s += f" {('to' if debited else 'from') if known else 'with'} {party_txt}"
        if acct:
            s += f" {('from' if debited else 'in') if known else 'on'} {acct}"
        if has("date"): s += f" on {d_s}"
        s += "."
        if has("upi_ref"): s += f" {ref_lbl} {ref}."
        if has("balance_inr"): s += f" {bal_lbl}{bal_s}"
    else:              # natural-language wording (v3)
        pp = lambda prep: f" {prep} {party_txt}" if has("counterparty") else ""
        if known and debited:
            opts = [f"Paid {amt}{pp('to')}", f"{amt} sent{pp('to')} successfully", f"You have transferred {amt}{pp('to')}"]
            if has("counterparty"): opts.append(f"Aapne {party_txt} ko {amt} transfer kiye")
        elif known:
            opts = [f"{amt} received{pp('from')}", f"You have received {amt}{pp('from')}"]
            if has("counterparty"): opts += [f"{party_txt} has sent you {amt}", f"{party_txt} se {amt} mile"]
        else:
            opts = [f"Payment of {amt}{pp('with')}"]
        s = rng.choice(opts)
        if acct: s += (f" {'from' if debited else 'in'} {acct}" if known else f" on {acct}")
        if has("date"): s += f" on {d_s}"
        s += "."
        if has("upi_ref"): s += f" {ref_lbl} {ref}."
        if has("balance_inr"): s += f" {bal_lbl}{bal_s}"
    doc = (s.rstrip() + tail).strip()

    gold = nulls({"amount_inr": amount, "direction": direction, "account_last4": last4,
                  "counterparty": party, "date": d.isoformat(), "upi_ref": ref,
                  "balance_inr": bal}, drop)
    if yearless:
        gold["date"] = None
    rendered = []
    for f, r in [("amount_inr", amt_s), ("account_last4", last4), ("counterparty", party),
                 ("date", d_s), ("upi_ref", ref), ("balance_inr", bal_s)]:
        if has(f) and not (f == "date" and yearless): rendered.append(r)
    return doc, gold, rendered


GST_P = {"seller_name": 0.10, "seller_gstin": 0.15, "buyer_gstin": 0.40, "invoice_number": 0.10,
         "invoice_date": 0.15, "taxable_value": 0.12, "cgst": 0.12, "sgst": 0.12,
         "igst": 0.12, "total_amount": 0.10}


def gen_gst_invoice(rng, fake, min_drop=0):
    intra = rng.random() < 0.5
    natural = {"igst"} if intra else {"cgst", "sgst"}     # the doc simply has no such line
    probs = {k: v for k, v in GST_P.items() if k not in natural}
    drop = choose_drop(rng, probs, min_drop) | natural
    has = lambda f: f not in drop
    seller = company(rng, fake); s_gstin = gstin(rng); b_gstin = gstin(rng)
    inv_no = f"{rng.choice(['INV', 'GST', 'TI'])}/{rng.choice([2024, 2025, 2026])}/{rng.randint(1, 9999):04d}"
    d = rand_date(rng); d_s = fmt_date(rng, d)
    taxable = round(rng.uniform(500, 500000), 2)
    rate = rng.choice([5, 12, 18, 28])
    if intra:
        cgst = sgst = round(taxable * rate / 200, 2); igst = 0.0
        total = round(taxable + cgst + sgst, 2)
    else:
        cgst = sgst = 0.0; igst = round(taxable * rate / 100, 2)
        total = round(taxable + igst, 2)
    t_s, c_s, s_s, i_s, tot_s = (money(rng, v) for v in (taxable, cgst, sgst, igst, total))

    lines = ["TAX INVOICE"]
    if has("seller_name"): lines.append(seller)
    if has("seller_gstin"): lines.append(f"GSTIN: {s_gstin}")
    meta = []
    if has("invoice_number"): meta.append(f"{rng.choice(['Invoice No', 'Inv No.', 'Bill No'])}: {inv_no}")
    if has("invoice_date"): meta.append(f"Date: {d_s}")
    if meta: lines.append("   ".join(meta))
    if has("buyer_gstin"): lines.append(f"Buyer GSTIN: {b_gstin}")
    if has("taxable_value"): lines.append(f"Taxable Value: {t_s}")
    if has("cgst"): lines.append(f"CGST @{rate/2:g}%: {c_s}")
    if has("sgst"): lines.append(f"SGST @{rate/2:g}%: {s_s}")
    if has("igst"): lines.append(f"IGST @{rate}%: {i_s}")
    if has("total_amount"):
        lines.append(f"{rng.choice(['Grand Total', 'Total Amount', 'Net Payable'])}: {tot_s}")
    gold = nulls({"seller_name": seller, "seller_gstin": s_gstin, "buyer_gstin": b_gstin,
                  "invoice_number": inv_no, "invoice_date": d.isoformat(), "taxable_value": taxable,
                  "cgst": cgst, "sgst": sgst, "igst": igst, "total_amount": total}, drop)
    rendered = [r for f, r in [("seller_name", seller), ("seller_gstin", s_gstin),
                               ("invoice_number", inv_no), ("invoice_date", d_s),
                               ("buyer_gstin", b_gstin), ("taxable_value", t_s), ("cgst", c_s),
                               ("sgst", s_s), ("igst", i_s), ("total_amount", tot_s)] if has(f)]
    return "\n".join(lines), gold, rendered


ADDR_P = {"house_no": 0.15, "street": 0.10, "landmark": 0.45, "locality": 0.10,
          "city": 0.05, "state": 0.20, "pincode": 0.20}


def gen_address(rng, fake, min_drop=0):
    drop = choose_drop(rng, ADDR_P, min_drop)
    has = lambda f: f not in drop
    house = rng.choice(["Flat ", "H.No. ", "Plot ", "B-", ""]) + str(rng.randint(1, 999))
    street = rng.choice(STREETS); landmark = rng.choice(LANDMARKS)
    locality = rng.choice(LOCALITIES); city, state = rng.choice(CITY_STATE)
    pin = str(rng.randint(100000, 899999))   # random, not necessarily a real pincode
    vals = [("house_no", house), ("street", street), ("landmark", landmark),
            ("locality", locality), ("city", city), ("state", state)]
    parts = [v for f, v in vals if has(f)]
    style = rng.randint(0, 2)
    if style == 0:
        doc = ", ".join(parts) + (f" - {pin}" if has("pincode") else "")
    elif style == 1:
        doc = "\n".join(parts) + (f"\nPin: {pin}" if has("pincode") else "")
    else:
        doc = ", ".join(parts) + (f" PIN {pin}" if has("pincode") else "")
    doc = doc.strip(" -,\n") or "Address: as per records"
    gold = nulls({"house_no": house, "street": street, "landmark": landmark, "locality": locality,
                  "city": city, "state": state, "pincode": pin}, drop)
    rendered = [v for f, v in vals + [("pincode", pin)] if has(f)]
    return doc, gold, rendered


JOB_P = {"job_title": 0.05, "company": 0.15, "location": 0.15, "experience_min_years": 0.20,
         "experience_max_years": 0.20, "salary_min_lpa": 0.40, "salary_max_lpa": 0.40, "skills": 0.20}


def gen_job_posting(rng, fake, min_drop=0):
    drop = choose_drop(rng, JOB_P, min_drop)
    link(drop, "experience_min_years", "experience_max_years")
    link(drop, "salary_min_lpa", "salary_max_lpa")
    has = lambda f: f not in drop
    title = rng.choice(JOB_TITLES); comp = company(rng, fake); city = rng.choice(CITY_STATE)[0]
    lo = rng.randint(0, 6); hi = lo + rng.randint(1, 4)
    s_lo = rng.randint(3, 20); s_hi = s_lo + rng.randint(2, 10)
    skills = rng.sample(SKILLS, rng.randint(2, 4))
    if rng.random() < 0.5:
        org = ", ".join(x for x in [comp if has("company") else "", city if has("location") else ""] if x)
        who = [x for x in [title if has("job_title") else "", org] if x]
        lines = ["Hiring: " + " | ".join(who) if who else "Job opening"]
        if has("experience_min_years"): lines.append(f"Experience: {lo}-{hi} years")
        if has("salary_min_lpa"): lines.append(f"Salary: {s_lo}-{s_hi} LPA")
        if has("skills"): lines.append("Skills: " + ", ".join(skills))
        doc = "\n".join(lines)
    else:
        subj = f"{comp} is" if has("company") else "We are"
        doc = f"{subj} looking for {'a ' + title if has('job_title') else 'candidates'}"
        if has("location"): doc += f" in {city}"
        doc += "."
        if has("experience_min_years"): doc += f" Candidates with {lo} to {hi} yrs experience can apply."
        if has("salary_min_lpa"): doc += f" CTC {s_lo} to {s_hi} LPA."
        if has("skills"): doc += " Must know " + " / ".join(skills) + "."
    gold = nulls({"job_title": title, "company": comp, "location": city, "experience_min_years": lo,
                  "experience_max_years": hi, "salary_min_lpa": s_lo, "salary_max_lpa": s_hi,
                  "skills": skills}, drop)
    rendered = [v for f, v in [("job_title", title), ("company", comp), ("location", city)] if has(f)]
    if has("skills"): rendered += skills
    return doc, gold, rendered


UTIL_P = {"provider": 0.10, "consumer_number": 0.15, "units_consumed": 0.25,
          "amount_due": 0.10, "due_date": 0.25}


def gen_utility_bill(rng, fake, min_drop=0):          # HELD-OUT schema
    drop = choose_drop(rng, UTIL_P, min_drop)
    has = lambda f: f not in drop
    prov = rng.choice(PROVIDERS); cons = str(rng.randint(10**11, 10**12 - 1))
    units = rng.randint(20, 900); amt = round(units * rng.uniform(4, 9), 2)
    d = rand_date(rng); d_s = fmt_date(rng, d); amt_s = money(rng, amt)
    if rng.random() < 0.5:
        lines = [f"{prov} ELECTRICITY BILL" if has("provider") else "ELECTRICITY BILL"]
        if has("consumer_number"): lines.append(f"Consumer No: {cons}")
        if has("units_consumed"): lines.append(f"Units Consumed: {units}")
        if has("amount_due"): lines.append(f"Amount Payable: Rs.{amt_s}")
        if has("due_date"): lines.append(f"Due Date: {d_s}")
        doc = "\n".join(lines)
    else:
        doc = "Dear customer, your " + (f"{prov} " if has("provider") else "") + "bill"
        if has("consumer_number"): doc += f" for consumer {cons}"
        if has("units_consumed"): doc += f" ({units} units)"
        doc += f" is Rs.{amt_s}" if has("amount_due") else " is ready"
        doc += "."
        if has("due_date"): doc += f" Please pay by {d_s}."
    gold = nulls({"provider": prov, "consumer_number": cons, "units_consumed": units,
                  "amount_due": amt, "due_date": d.isoformat()}, drop)
    rendered = [v for f, v in [("provider", prov), ("consumer_number", cons), ("units_consumed", str(units)),
                               ("amount_due", amt_s), ("due_date", d_s)] if has(f)]
    return doc, gold, rendered


TICKET_P = {"pnr": 0.10, "passenger_name": 0.15, "from_station": 0.12, "to_station": 0.12,
            "travel_date": 0.20, "fare": 0.20}


def gen_train_ticket(rng, fake, min_drop=0):          # HELD-OUT schema
    drop = choose_drop(rng, TICKET_P, min_drop)
    has = lambda f: f not in drop
    pnr = str(rng.randint(10**9, 10**10 - 1)); name = fake.name()
    a, b = rng.sample(STATIONS, 2); d = rand_date(rng); d_s = fmt_date(rng, d)
    fare = float(rng.randint(150, 4500)); fare_s = f"{fare:.2f}"
    both, only_a, only_b = has("from_station") and has("to_station"), has("from_station"), has("to_station")
    if rng.random() < 0.5:
        lines = []
        if has("pnr"): lines.append(f"PNR: {pnr}")
        if has("passenger_name"): lines.append(f"Passenger: {name}")
        if both: lines.append(f"{a} to {b}")
        elif only_a: lines.append(f"From: {a}")
        elif only_b: lines.append(f"To: {b}")
        if has("travel_date"): lines.append(f"DOJ: {d_s}")
        if has("fare"): lines.append(f"Total Fare: Rs {fare_s}")
        doc = "\n".join(lines) or "E-ticket"
    else:
        doc = "Booking confirmed!" + (f" PNR {pnr}." if has("pnr") else "")
        doc += f" {name if has('passenger_name') else 'Passenger'} travelling"
        doc += f" {a} -> {b}" if both else f" from {a}" if only_a else f" to {b}" if only_b else ""
        if has("travel_date"): doc += f" on {d_s}"
        doc += "."
        if has("fare"): doc += f" Fare paid Rs.{fare_s}"
    gold = nulls({"pnr": pnr, "passenger_name": name, "from_station": a, "to_station": b,
                  "travel_date": d.isoformat(), "fare": fare}, drop)
    rendered = [v for f, v in [("pnr", pnr), ("passenger_name", name), ("from_station", a),
                               ("to_station", b), ("travel_date", d_s), ("fare", fare_s)] if has(f)]
    return doc, gold, rendered


GENERATORS = {"upi_sms": gen_upi_sms, "gst_invoice": gen_gst_invoice, "address": gen_address,
              "job_posting": gen_job_posting, "utility_bill": gen_utility_bill,
              "train_ticket": gen_train_ticket}


# ---------------------------------------------------------------- dataset
def make_record(name, rng, fake, noise_level, min_drop=0):
    for _ in range(30):
        doc, gold, rendered = GENERATORS[name](rng, fake, min_drop)
        doc = add_noise(doc, noise_level, rendered, rng)
        # sanity check: every value we claim is in the text really is there
        if all(r in doc for r in rendered):
            break
    else:
        return None
    schema = SCHEMAS[name]
    assert list(schema) == list(gold), (name, list(schema), list(gold))
    return {"schema_name": name, "noise": noise_level, "document": doc, "gold": gold,
            "prompt": build_prompt(schema, doc), "completion": json.dumps(gold, ensure_ascii=False)}


def make_negative_record(name, rng, noise_level):
    """A message with nothing to extract: every field of the asked schema is null."""
    doc = add_noise(gen_non_transaction(rng), noise_level, [], rng)
    schema = SCHEMAS[name]; gold = {k: None for k in schema}
    return {"schema_name": name, "noise": noise_level, "document": doc, "gold": gold,
            "prompt": build_prompt(schema, doc), "completion": json.dumps(gold, ensure_ascii=False)}


def make_split(n, schema_names, seed, banned_docs=frozenset(), min_drop=0, neg_rate=0.0):
    rng = random.Random(seed); fake = Faker("en_IN"); fake.seed_instance(seed)
    records, seen = [], set()
    while len(records) < n:
        name = schema_names[len(records) % len(schema_names)]
        level = rng.choices([0, 1, 2], weights=[4, 4, 2])[0]
        if neg_rate and rng.random() < neg_rate:
            rec = make_negative_record(rng.choice(["upi_sms", "upi_sms", "gst_invoice", "address", "job_posting"]), rng, level)
        else:
            rec = make_record(name, rng, fake, level, min_drop)
        if rec is None or rec["document"] in seen or rec["document"] in banned_docs:
            continue
        seen.add(rec["document"]); records.append(rec)
    return records


def write_jsonl(path, rows):
    with open(path, "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--n_train", type=int, default=3000)
    ap.add_argument("--n_val", type=int, default=200)
    ap.add_argument("--n_test", type=int, default=200)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--neg_rate", type=float, default=0.12, help="share of training/validation docs that are non-transaction messages")
    ap.add_argument("--out", default="data")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)

    train = make_split(a.n_train, TRAIN_SCHEMAS, a.seed, neg_rate=a.neg_rate)
    train_docs = {r["document"] for r in train}
    val = make_split(a.n_val, TRAIN_SCHEMAS, a.seed + 1, train_docs, neg_rate=a.neg_rate)
    test_in = make_split(a.n_test, TRAIN_SCHEMAS, a.seed + 2, train_docs)
    test_held = make_split(a.n_test, HELDOUT_SCHEMAS, a.seed + 3)
    test_missing = make_split(a.n_test, TRAIN_SCHEMAS, a.seed + 4, train_docs, min_drop=2)
    test_negative = make_split(a.n_test, TRAIN_SCHEMAS, a.seed + 5, train_docs, neg_rate=1.0)

    only_sft = lambda rows: [{"prompt": r["prompt"], "completion": r["completion"]} for r in rows]
    write_jsonl(f"{a.out}/train_sft.jsonl", only_sft(train))   # used for training
    write_jsonl(f"{a.out}/val_sft.jsonl", only_sft(val))
    write_jsonl(f"{a.out}/train_full.jsonl", train)            # readable copy
    write_jsonl(f"{a.out}/test_in_schema.jsonl", test_in)      # same schemas as training
    write_jsonl(f"{a.out}/test_heldout.jsonl", test_held)      # NEW schemas never trained on
    write_jsonl(f"{a.out}/test_missing.jsonl", test_missing)   # >=2 fields missing per document
    write_jsonl(f"{a.out}/test_negative.jsonl", test_negative) # OTPs/promos: everything must be null
    vals = [v for r in train for v in r["gold"].values()]
    print(f"train={len(train)} val={len(val)} test_in={len(test_in)} "
          f"test_heldout={len(test_held)} test_missing={len(test_missing)} test_negative={len(test_negative)} -> {a.out}/")
    print(f"share of null fields in training data: {sum(v is None for v in vals) / len(vals):.1%}")
    print("\n--- sample document ---\n" + train[0]["document"] + "\n--- gold ---\n" + train[0]["completion"])
