import time
import io
from typing import Optional

from google import genai
from google.genai import types

from PIL import Image


RETRY_INTERVAL_SECONDS = 10


def send_with_retry(chat, content, max_retries: int = 10):
    """Send message to Gemini with linear backoff retry mechanism.
    
    Args:
        chat: A chat session object (from client.chats.create())
        content: Message content to send (text, list of parts, etc.)
        max_retries: Maximum number of retry attempts (default: 8)
        
    Returns:
        Response from the API
        
    Raises:
        Exception: If all retries are exhausted
    """
    for attempt in range(max_retries + 1):
        try:
            return chat.send_message(content)
        except Exception as e:
            if attempt == max_retries:
                print(f"\n❌ API call failed after {max_retries + 1} attempts: {e}")
                raise
            
            wait_time = (attempt + 1) * 5  # Linear backoff: 5s, 10s, 15s, ..., 40s
            print(f"\n⚠️ API call failed (attempt {attempt + 1}/{max_retries + 1}): {e}")
            print(f"Retrying in {wait_time}s...")
            time.sleep(wait_time)


def run_gemini(client: genai.Client, model_id: str, contents: list[str], include_thoughts: bool = True):
        # Simple retry mechanism for rate limits
        max_retries = 10
        for attempt in range(max_retries):
            try:
                # Build config kwargs conditionally to omit thinking_config when not requested
                config_kwargs = {
                    "temperature": 0.0,
                    # "max_output_tokens": 2048,
                }
                if include_thoughts:
                    config_kwargs["thinking_config"] = types.ThinkingConfig(include_thoughts=True)

                response = client.models.generate_content(
                    model=model_id,
                    contents=contents,
                    config=genai.types.GenerateContentConfig(**config_kwargs)
                )

                # Filter out thinking parts to return only clean text
                final_text = ""
                if response.candidates and response.candidates[0].content.parts:
                    for part in response.candidates[0].content.parts:
                        # Check checks for 'thought' attribute (True implies it's a reasoning block)
                        if not getattr(part, 'thought', False):
                            final_text += part.text
                
                return final_text if final_text else response.text
            except Exception as e:
                # Check for rate limit errors
                error_str = str(e).lower()
                if "429" in error_str or "quota" in error_str or "resource exhausted" in error_str or "unavailable" in error_str:
                    if attempt < max_retries - 1:
                        wait_time = RETRY_INTERVAL_SECONDS * (attempt + 1)
                        print(f"Rate limit hit. Retrying in {wait_time} seconds...")
                        time.sleep(wait_time)
                        continue
                raise e
        
        return "ERROR: Max retries exceeded"


def generate_with_retry(
    client: genai.Client,
    model_id: str,
    contents: list,
    temperature: float = 0.0,
    max_retries: int = 10,
    thinking_budget: Optional[int] = None,
    media_resolution: Optional[str] = "MEDIA_RESOLUTION_MEDIUM"):
    """Call generate_content with linear backoff retry mechanism.
    
    Args:
        client: A genai.Client instance
        model_id: Model identifier string
        contents: List of content parts to send
        temperature: Temperature for generation (default: 0.0)
        max_retries: Maximum number of retry attempts (default: 8)
        thinking_budget: Optional cap on model thinking tokens per call
        
    Returns:
        Response from the API (includes usage_metadata)
        
    Raises:
        Exception: If all retries are exhausted
    """
    for attempt in range(max_retries + 1):
        try:
            cfg_kwargs = {
                "temperature": temperature,
                "media_resolution":  media_resolution,
                "max_output_tokens": 4096,
                "safety_settings": [
                    types.SafetySetting(
                        category=types.HarmCategory.HARM_CATEGORY_HATE_SPEECH,
                        threshold=types.HarmBlockThreshold.BLOCK_NONE,
                    ),
                    types.SafetySetting(
                        category=types.HarmCategory.HARM_CATEGORY_HARASSMENT,
                        threshold=types.HarmBlockThreshold.BLOCK_NONE,
                    ),
                    types.SafetySetting(
                        category=types.HarmCategory.HARM_CATEGORY_SEXUALLY_EXPLICIT,
                        threshold=types.HarmBlockThreshold.BLOCK_NONE,
                    ),
                    types.SafetySetting(
                        category=types.HarmCategory.HARM_CATEGORY_DANGEROUS_CONTENT,
                        threshold=types.HarmBlockThreshold.BLOCK_NONE,
                    ),
                    types.SafetySetting(
                        category=types.HarmCategory.HARM_CATEGORY_CIVIC_INTEGRITY,
                        threshold=types.HarmBlockThreshold.BLOCK_NONE,
                    )
                ]
            }
            if thinking_budget is not None:
                cfg_kwargs["thinking_config"] = types.ThinkingConfig(
                    include_thoughts=True,
                    thinking_budget=max(0, int(thinking_budget)),
                )

            response = client.models.generate_content(
                model=model_id,
                contents=contents,
                config=types.GenerateContentConfig(**cfg_kwargs),
            )

            # Inspect the safety ratings before returning
            if response.candidates and response.candidates[0].safety_ratings:
                for rating in response.candidates[0].safety_ratings:
                    # This will tell you if a specific category is "HIGH" or "MEDIUM"
                    # even if you set it to BLOCK_NONE
                    print(f"DEBUG: Category {rating.category} is {rating.probability}")
            return response
        except Exception as e:
            if attempt == max_retries:
                print(f"\n❌ API call failed after {max_retries + 1} attempts: {e}")
                raise
            
            wait_time = (attempt + 1) * 5  # Linear backoff: 5s, 10s, 15s, ..., 40s
            print(f"\n⚠️ API call failed (attempt {attempt + 1}/{max_retries + 1}): {e}")
            print(f"Retrying in {wait_time}s...")
            time.sleep(wait_time)


def pil_to_jpeg_part(img: Image.Image, *, max_width: int = 768, quality: int = 85) -> types.Part:
    """Downscale + encode PIL image to JPEG bytes, return Gemini Part."""
    if max_width and img.width > max_width:
        new_h = int(img.height * (max_width / img.width))
        img = img.resize((max_width, new_h))
    buf = io.BytesIO()
    img.save(buf, format="JPEG", quality=quality, optimize=True)
    return types.Part.from_bytes(data=buf.getvalue(), mime_type="image/jpeg")
