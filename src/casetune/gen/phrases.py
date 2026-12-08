"""Sentence banks. `{field}` marks a labeled value; `{_name}` marks text that must NOT be extracted.

Each entry is (train wordings, unseen wordings). Distractors look like fields but are not.
"""

from __future__ import annotations

Bank = tuple[list[str], list[str]]

FACTS: dict[str, Bank] = {
    "client": (
        [
            "Patient: {client_name}",
            "Our client: {client_name}",
            "Client name: {client_name}",
            "RE: {client_name}",
            "Claimant: {client_name}",
        ],
        [
            "Name of injured party - {client_name}",
            "We represent {client_name} in this matter.",
            "Subject of this file: {client_name}",
        ],
    ),
    "defendant": (
        [
            "Your insured: {defendant_name}",
            "At-fault party: {defendant_name}",
            "Defendant: {defendant_name}",
            "Other driver / owner: {defendant_name}",
        ],
        [
            "Responsibility for the loss lies with {defendant_name}.",
            "Adverse party - {defendant_name}",
            "The policyholder in question is {defendant_name}.",
        ],
    ),
    "insurer": (
        [
            "Carrier: {insurer_name}",
            "{insurer_name} Claims Department",
            "Liability insurer: {insurer_name}",
            "Spoke with the adjuster at {insurer_name}.",
        ],
        [
            "Coverage is written through {insurer_name}.",
            "Correspondence from {insurer_name} follows.",
            "Insuring company - {insurer_name}",
        ],
    ),
    "claim": (
        [
            "Claim number: {claim_number}",
            "Claim #: {claim_number}",
            "Our claim no. {claim_number}",
            "Please reference claim {claim_number}.",
        ],
        [
            "File reference assigned by the carrier is {claim_number}.",
            "CLM REF {claim_number}",
            "Quote {claim_number} on all correspondence about this loss.",
        ],
    ),
    "incident_date": (
        [
            "Date of loss: {incident_date}",
            "Date of Incident: {incident_date}",
            "DOI: {incident_date}",
            "The collision happened on {incident_date}.",
        ],
        [
            "She reports the accident occurred {incident_date}.",
            "Loss date .... {incident_date}",
            "Injuries stem from the event of {incident_date}.",
        ],
    ),
    "description": (
        ["{incident_description}", "Narrative: {incident_description}", "Facts: {incident_description}"],
        ["Account of events - {incident_description}", "As we understand it, {incident_description}"],
    ),
    "service": (
        [
            "Date of service: {service_date}",
            "Seen on {service_date} for follow-up.",
            "DOS {service_date}",
            "The patient was treated on {service_date}.",
        ],
        [
            "Encounter date - {service_date}",
            "Attended clinic {service_date} as planned.",
            "{service_date}: patient presented and was examined.",
        ],
    ),
    "provider": (
        [
            "Provider: {provider_name}",
            "Treating facility: {provider_name}",
            "{provider_name}",
            "Records received from {provider_name}.",
        ],
        [
            "Care was rendered by {provider_name}.",
            "Rendering organization - {provider_name}",
            "Chart maintained at {provider_name}.",
        ],
    ),
    "billed": (
        [
            "Total charges: {billed_amount}",
            "Total billed to date: {billed_amount}",
            "{provider_name} charges total {billed_amount}.",
            "Amount billed: {billed_amount}",
        ],
        [
            "Sum of all line items .... {billed_amount}",
            "Our statement for services comes to {billed_amount}.",
            "Charges accrued with {provider_name} now stand at {billed_amount}.",
        ],
    ),
    "diagnosis": (
        ["Diagnosis: {diagnosis}", "Assessment: {diagnosis}", "Impression: {diagnosis}", "Dx: {diagnosis}"],
        [
            "Findings are consistent with {diagnosis}.",
            "Clinical conclusion - {diagnosis}",
            "The examination supports {diagnosis}.",
        ],
    ),
    "diagnosis_coded": (
        ["Diagnosis: {diagnosis} ({icd10_code})", "{icd10_code} - {diagnosis}", "Dx {icd10_code}: {diagnosis}"],
        ["{diagnosis}, coded {icd10_code}", "ICD entry {icd10_code} recorded for {diagnosis}."],
    ),
    "recommended": (
        [
            "Plan: recommend {recommended_procedure}.",
            "Recommendation: {recommended_procedure}",
            "Dr. advised {recommended_procedure}; patient to consider.",
        ],
        [
            "The next step we propose is {recommended_procedure}.",
            "Patient is a candidate for {recommended_procedure}.",
            "Awaiting authorization for {recommended_procedure}.",
        ],
    ),
    "performed": (
        [
            "Procedure performed: {performed_procedure}",
            "The patient underwent {performed_procedure}.",
            "Completed today: {performed_procedure}",
        ],
        ["{performed_procedure} was carried out without complication.", "Operative event - {performed_procedure}"],
    ),
    "limit": (
        [
            "Bodily injury limit: {policy_limit} per person / {_accident} per accident",
            "The policy provides {policy_limit} per person in bodily injury coverage.",
            "BI limit {policy_limit} per person.",
        ],
        [
            "Available liability coverage is capped at {policy_limit} for any one claimant.",
            "Per-claimant ceiling .... {policy_limit} (aggregate {_accident})",
        ],
    ),
    "lien": (
        [
            "Lien amount: {lien_amount}",
            "{lienholder_name} asserts a lien of {lien_amount}.",
            "Current lien balance claimed: {lien_amount}",
        ],
        [
            "We seek reimbursement of {lien_amount} from any recovery.",
            "{lienholder_name} has a recovery interest presently valued at {lien_amount}.",
        ],
    ),
    "lienholder": (
        ["Lienholder: {lienholder_name}", "{lienholder_name} Recovery Unit", "Health plan: {lienholder_name}"],
        ["Benefits were paid by {lienholder_name}.", "Reimbursement claimant - {lienholder_name}"],
    ),
    "demand": (
        [
            "We demand {demand_amount} in full settlement.",
            "Demand amount: {demand_amount}",
            "Sent demand package for {demand_amount} today.",
        ],
        [
            "Our client will resolve all claims upon payment of {demand_amount}.",
            "Opening figure put to the carrier: {demand_amount}",
        ],
    ),
    "offer": (
        [
            "We are prepared to offer {offer_amount}.",
            "Offer: {offer_amount}",
            "Adjuster offered {offer_amount} by phone.",
        ],
        ["The most we can extend at this time is {offer_amount}.", "Counter received from carrier - {offer_amount}"],
    ),
    "wages": (
        [
            "Lost wages: {lost_wages}",
            "Total lost earnings were {lost_wages}.",
            "Wage loss claim comes to {lost_wages}.",
        ],
        ["Income forfeited during the absence amounts to {lost_wages}.", "Earnings missed .... {lost_wages}"],
    ),
    "deadline": (
        [
            "Statute of limitations: {filing_deadline}",
            "SOL: {filing_deadline}",
            "Suit must be filed by {filing_deadline}.",
        ],
        ["Last day to commence an action is {filing_deadline}.", "Limitations period expires .... {filing_deadline}"],
    ),
    "prior": (
        [
            "Past history: {prior_condition} before this accident.",
            "Prior to the incident the patient had {prior_condition}.",
            "PMH (pre-accident): {prior_condition}",
        ],
        ["Old records, predating the loss, show {prior_condition}.", "Pre-existing: {prior_condition}"],
    ),
}

DESCRIPTIONS: dict[str, Bank] = {
    "rear_end": (
        [
            "{_client} was stopped at a light on {_a} when {_def} struck the vehicle from behind.",
            "{_def} failed to stop and rear-ended {_client} on {_a} near {_b}.",
        ],
        ["Traffic had halted on {_a}; {_def} did not, and ran into the back of {_client}'s car."],
    ),
    "left_turn": (
        [
            "{_def} turned left across the path of {_client} at {_a} and {_b}.",
            "While {_client} drove straight through {_a}, {_def} made a left turn into the car.",
        ],
        ["{_client} had the right of way on {_a} when {_def} swung left in front of them at {_b}."],
    ),
    "red_light": (
        [
            "{_def} ran a red light at {_a} and {_b} and struck {_client}'s vehicle.",
            "{_def} entered the intersection of {_a} and {_b} against the signal, hitting {_client}.",
        ],
        ["With a green signal, {_client} proceeded onto {_b} and was broadsided by {_def}."],
    ),
    "premises": (
        [
            "{_client} slipped on an unmarked wet floor at premises run by {_def} on {_a}.",
            "{_client} tripped over a broken step at a property on {_a} maintained by {_def}.",
        ],
        ["A loose handrail at {_def}'s building on {_a} gave way and {_client} fell down the stairs."],
    ),
}

DISTRACTORS: Bank = (
    [
        "Date of birth: {_birth}",
        "Date of this letter: {_letter}",
        "Next appointment: {_future}",
        "Property damage limit: {_pd}",
        "Amount paid to date: {_paid}",
        "Patient copay collected: {_copay}",
        "Vehicle repair estimate: {_repair}",
        "Medical records fee: {_fee}",
        "Our file opened {_letter}.",
        "Prior unrelated claim ref {_oldclaim} is closed.",
        "Balance due after adjustments: {_paid}",
        "Please respond by {_future}.",
    ],
    [
        "DOB .... {_birth}",
        "Printed {_letter}",
        "Return visit pencilled in for {_future}.",
        "Collision deductible on the policy: {_copay}",
        "Payments and adjustments .... {_paid}",
        "Copying charge for this chart: {_fee}",
        "Body shop quoted {_repair} for the bumper.",
        "An earlier matter, {_oldclaim}, has no bearing here.",
        "Reply requested no later than {_future}.",
    ],
)

FILLER: Bank = (
    [
        "This message may contain confidential information.",
        "Thank you for your attention to this matter.",
        "Please contact our office with any questions.",
        "Vital signs were within normal limits.",
        "Left a voicemail and will try again tomorrow.",
        "Authorization form enclosed for signature.",
        "The patient tolerated the visit well.",
        "Copies of the photographs are being collected.",
        "No further action needed at this time.",
        "Kindly confirm receipt of this fax.",
    ],
    [
        "Nothing herein waives any right or defense.",
        "Warm regards from our team.",
        "Gait was steady and mood was appropriate.",
        "Phone tag with the front desk again.",
        "Pages may be missing; call if so.",
        "The matter remains under review.",
        "Interpreter services were not required.",
        "Calendar has been updated accordingly.",
    ],
)

TITLES: dict[str, Bank] = {
    "police": (["POLICE CRASH REPORT", "Incident Report"], ["COLLISION INFORMATION EXCHANGE FORM"]),
    "clinical": (["Progress Note", "Emergency Department Record", "Office Visit"], ["Clinical Encounter Summary"]),
    "imaging": (["Radiology Report", "MRI Report"], ["Diagnostic Imaging Findings"]),
    "bill": (["Itemized Statement", "Billing Ledger"], ["Patient Account Summary"]),
    "coverage": (["Policy Limits Disclosure", "Coverage Letter"], ["Response to Request for Declarations"]),
    "lien": (["Notice of Lien", "Subrogation Notice"], ["Statement of Reimbursement Interest"]),
    "demand": (["Settlement Demand", "Demand Letter"], ["Proposal to Resolve Claim"]),
    "offer": (["Re: settlement", "Offer of settlement"], ["Following up on your package"]),
    "note": (["Case note", "Intake note", "File memo"], ["Quick update for the file"]),
    "call": (["Phone call with client", "Call log"], ["Spoke by telephone"]),
    "wage": (["Wage Verification", "Employer Statement"], ["Confirmation of Missed Work"]),
    "admin": (["Fax Cover Sheet", "Scheduling email", "HIPAA Authorization"], ["Transmittal Slip"]),
}
