
"""
Gemini-based root-cause diagnosis.

Uses anonymized monitoring evidence only.
Does not access ground-truth injection metadata.
"""

import json
import os
import time

from google import genai
from google.genai import errors
from dotenv import load_dotenv

load_dotenv()

PROMPT_VERSION = "1.0"

DEFAULT_MODEL = "gemini-2.5-flash"

ALLOWED_CAUSES = {
    "covariate",
    "data_quality",
    "segment",
    "concept",
    "no_drift",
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

    model = os.getenv("GEMINI_MODEL", DEFAULT_MODEL)

    prompt = f"""
You are diagnosing drift in a machine learning monitoring system.

Analyse ONLY the supplied monitoring evidence.

Possible causes:
- covariate: input feature distributions changed.
- data_quality: missing values or incorrect data scaling.
- segment: drift restricted to a particular customer segment.
- concept: the relationship between features and target changed.
- no_drift: no meaningful drift evidence is detected.
- insufficient_evidence: drift evidence exists, but the available
  evidence cannot distinguish its cause.

Strict rules:
1. Never invent evidence or measurements.
2. Feature distribution changes alone cannot distinguish
   covariate drift from segment drift.
3. Feature distribution changes alone cannot establish concept drift.
4. Missing-value evidence can support a data-quality diagnosis.
5. A concept diagnosis requires evidence about the target relationship,
   not merely a drop in model performance.
6. If there is no meaningful drift evidence, return no_drift.
7. If drift is detected but its cause cannot be established,
   return insufficient_evidence.
8. Never infer a cause from feature names alone.
9. Do not use information outside the supplied evidence.
10. Recommend ignore, investigate or retrain.
11. Retrain only when supplied performance evidence shows
    the configured AUC-drop threshold has been reached.
12. If the evidence is ambiguous, prefer insufficient_evidence
    rather than guessing.

Evidence:
{json.dumps(evidence, indent=2, default=str)}

Return only valid JSON in this exact structure:

{{
    "possible_cause": "one allowed cause",
    "explanation": "brief explanation based only on supplied evidence",
    "supporting_evidence": ["observed evidence"],
    "uncertainties": ["unresolved questions"],
    "recommended_action": "ignore, investigate or retrain"
}}
"""

    response = None

    for attempt in range(3):
        try:
            response = client.models.generate_content(
                model=model,
                contents=prompt,
                config={
                    "response_mime_type": "application/json",
                    "temperature": 0.0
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

    if not isinstance(result, dict):
        raise ValueError("Gemini response must be a JSON object.")

    if not required_fields.issubset(result):
        raise ValueError(
            "Gemini response is missing required fields."
        )

    if result["possible_cause"] not in ALLOWED_CAUSES:
        raise ValueError("Gemini returned an invalid cause.")

    if result["recommended_action"] not in ALLOWED_ACTIONS:
        raise ValueError("Gemini returned an invalid action.")

    if not isinstance(result["supporting_evidence"], list):
        raise ValueError(
            "Supporting evidence must be a list."
        )

    if not isinstance(result["uncertainties"], list):
        raise ValueError(
            "Uncertainties must be a list."
        )

    if not isinstance(result["explanation"], str):
        raise ValueError(
            "Explanation must be a string."
        )

    return result
