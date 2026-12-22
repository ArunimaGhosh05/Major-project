
"""
Gemini-based root-cause diagnosis.
"""

import json
import os
import time

from google import genai
from google.genai import errors
from dotenv import load_dotenv

load_dotenv()

ALLOWED_CAUSES = {
    "covariate",
    "data_quality",
    "segment",
    "concept",
    "insufficient_evidence"
}

ALLOWED_ACTIONS = {
    "ignore",
    "investigate",
    "retrain"
}


def diagnose_with_llm(evidence):
    api_key = os.getenv("GEMINI_API_KEY")

    if not api_key:
        raise ValueError(
            "GEMINI_API_KEY is missing. Check your .env file."
        )

    client = genai.Client(api_key=api_key)

    prompt = f"""
You are diagnosing drift in a machine learning monitoring system.

Analyse ONLY the supplied monitoring evidence.

Possible causes:
- covariate: input feature distributions changed.
- data_quality: missing values or incorrect data scaling.
- segment: drift restricted to a particular customer segment.
- concept: the relationship between features and target changed.
- insufficient_evidence: the available evidence cannot distinguish a cause.

Strict rules:
1. Never invent evidence or measurements.
2. Feature distribution changes alone cannot distinguish
   covariate drift from segment drift.
3. Feature distribution changes alone cannot establish concept drift.
4. Missing-value evidence can support a data-quality diagnosis.
5. A concept diagnosis requires evidence about the target relationship,
   not merely a drop in model performance.
6. If the evidence cannot distinguish a cause, return
   insufficient_evidence.
7. Do not use information that is not in the supplied evidence.
8. Recommend ignore, investigate or retrain.
9. Retrain only when supplied performance evidence shows
   the configured AUC-drop threshold has been reached.

Evidence:
{json.dumps(evidence, indent=2, default=str)}

Return only valid JSON:

{{
    "possible_cause": "one allowed cause",
    "explanation": "brief explanation",
    "supporting_evidence": ["observed evidence"],
    "uncertainties": ["unresolved questions"],
    "recommended_action": "ignore, investigate or retrain"
}}
"""

    response = None

    for attempt in range(3):
        try:
            response = client.models.generate_content(
                model=os.getenv(
                    "GEMINI_MODEL",
                    "gemini-2.5-flash"
                ),
                contents=prompt,
                config={
                    "response_mime_type": "application/json"
                }
            )
            break

        except errors.ServerError:
            if attempt == 2:
                raise

            time.sleep(5 * (attempt + 1))

    if response is None or not response.text:
        raise ValueError("Gemini returned an empty response.")

    try:
        result = json.loads(response.text)
    except json.JSONDecodeError as exc:
        raise ValueError(
            "Gemini did not return valid JSON."
        ) from exc

    required_fields = {
        "possible_cause",
        "explanation",
        "supporting_evidence",
        "uncertainties",
        "recommended_action"
    }

    if not required_fields.issubset(result):
        raise ValueError(
            "Gemini response is missing required fields."
        )

    if result["possible_cause"] not in ALLOWED_CAUSES:
        raise ValueError("Gemini returned an invalid cause.")

    if result["recommended_action"] not in ALLOWED_ACTIONS:
        raise ValueError("Gemini returned an invalid action.")

    return result
